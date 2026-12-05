"""Synthetic inputs of the market concept's tests (#1212): the frame's board, Team-Nave late,
pair and card blocks, the Team-Nave store table, both lag files and our odds logs, all written
from one description of each race, plus the Harville model the cross-pool cases price from.

Nothing here calls the code under test: the tests work every expected value out from these
descriptions, by hand or from first principles.

- `Board` is one source's Win and Place board of a race at a grid point (stamp, availability,
  prices per horse number, scratches, the four pool totals); `PairBoard` its Quinella and Bracket
  Quinella pairs; `Snapshot` one timed Team-Nave snapshot of a kind (combination -> (odds,
  odds_hi)).
- `Race` holds the JRA-VAN boards (`jv`), the Team-Nave late boards (`tn`), the pair boards
  (`pairs`) per grid point and the Team-Nave kinds' snapshots (`kinds`: WIDE, UMATAN, SANFUKU).
  A grid point a race leaves out has no row (`has_<block>` 0).
- `write_world(data, races)` writes, per year of the races: the spine (with its build record), the
  card block's `bracket`, `board_<cp>` and `pairs_<cp>` for every cp of `checkpoints.GRID`,
  `pairs/pairs_board`; from 2020 (Team-Nave's first year) `tn_late_<cp>` for the grid's Team-Nave
  points and the store table `teamnave_odds/<KIND>/<YYYY>` (one row group per race day, a pad race
  outside the spine in each file); and both lag files. Before 2020 no Team-Nave file exists, as in
  the real frame.
- `log_rows(race)` / `write_logs(data, races)`: our compacted odds logs
  (`processed/jra/odds_timeseries/<day>.parquet`, `logger.compact.DAY_SCHEMA`) holding exactly
  the race's JRA-VAN boards and pair boards, one capture per distinct board stamp, fetched at the
  board's availability.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from itertools import combinations, permutations
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.countries.japan.frame.checkpoints import GRID, MINUTES
from horsetrack.countries.japan.logger.compact import DAY_SCHEMA
from horsetrack.countries.japan.teamnave.tables import SCHEMA as TN_SCHEMA

# isort: split
# (its own block: the sibling helper module)
import feature_store_synth as syn
from feature_store_synth import TOKYO, Starter

UTC = pa.timestamp("us", tz="UTC")
TN_FIRST_DAY = date(2020, 9, 26)  # docs/feature-spec.md 1.2 and 2.1
TN_FIRST_YEAR = 2020
TN_POINTS = tuple(cp for cp in GRID if cp in MINUTES and MINUTES[cp] <= 15)  # t15, t10, t5..t1
KINDS = ("WIDE", "UMATAN", "SANFUKU")  # Wide, Exacta, Trio
POOLS = {  # the board's pool key -> (log pool name, board block column)
    "win": ("WIN", "win_pool_yen"),
    "place": ("PLACE", "place_pool_yen"),
    "bracket": ("BRACKET_QUINELLA", "bracket_pool_yen"),
    "quinella": ("QUINELLA", "quinella_pool_yen"),
}
JV_LAG = {"lag_s": 20, "post_close_min": 1, "note": "synthetic"}
TN_LAG = {"lag_s": 20.0, "adverse_lag_s": 40.0, "note": "synthetic"}
TN_LAG_S = 20.0
POOL_TOTAL = "__pool__"


@dataclass(frozen=True)
class Board:
    stamp: datetime
    avail: datetime
    win: tuple[float | None, ...]
    place_lo: tuple[float | None, ...]
    place_hi: tuple[float | None, ...]
    scratched: frozenset[int] = frozenset()
    pools: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PairBoard:
    stamp: datetime
    avail: datetime
    quinella: Mapping[tuple[int, int], float]
    bracket: Mapping[tuple[int, int], float]


@dataclass(frozen=True)
class Snapshot:
    stamp: datetime
    odds: Mapping[str, tuple[float, float | None]]


@dataclass
class Race:
    race_id: str
    post: str  # JST HH:MM
    n: int  # runners, horse numbers 1..n
    number: int  # makes the horse ids unique
    jv: dict[str, Board] = field(default_factory=dict)
    tn: dict[str, Board] = field(default_factory=dict)
    pairs: dict[str, PairBoard] = field(default_factory=dict)
    kinds: dict[str, tuple[Snapshot, ...]] = field(default_factory=dict)
    brackets: tuple[int, ...] | None = None  # per horse number; None: the horse number

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def post_utc(self) -> datetime:
        hh, mm = (int(x) for x in self.post.split(":"))
        return datetime.combine(self.day, time(hh, mm), TOKYO).astimezone(timezone.utc)

    def at(self, minutes: float) -> datetime:
        """`minutes` from the post (negative: before it), UTC."""
        return self.post_utc + timedelta(minutes=minutes)

    def jst(self, day_offset: int, hh: int, mm: int) -> datetime:
        when = datetime.combine(self.day + timedelta(days=day_offset), time(hh, mm), TOKYO)
        return when.astimezone(timezone.utc)

    def decision(self, decision: str) -> datetime:
        return self.post_utc - timedelta(minutes={"T-3": 3, "T-10": 10}[decision])

    def horse_id(self, h: int) -> str:
        return f"{self.day.year}{self.number:02d}{h:04d}"

    def key(self, h: int) -> tuple[str, str]:
        return (self.race_id, self.horse_id(h))

    def keys(self) -> list[tuple[str, str]]:
        return [self.key(h) for h in range(1, self.n + 1)]

    def starters(self) -> list[Starter]:
        return [Starter(self.race_id, self.horse_id(h), h, self.post) for h in range(1, self.n + 1)]

    def bracket(self, h: int) -> int:
        return h if self.brackets is None else self.brackets[h - 1]


def checkpoint_time(race: Race, cp: str, stamp: datetime) -> datetime:
    """When a board at `cp` is read (`checkpoints.checkpoint_utc`): post - k min at t<k>, 00:00
    JST of the race date at eve, 09:00 JST at morning, the stamp itself at open."""
    if cp in MINUTES:
        return race.post_utc - timedelta(minutes=MINUTES[cp])
    if cp == "open":
        return stamp
    return race.jst(0, 9 if cp == "morning" else 0, 0)


# ---------------------------------------------------------------------------------------------
# The Harville model
# ---------------------------------------------------------------------------------------------


def harville_orders(p: Sequence[float], k: int) -> dict[tuple[int, ...], float]:
    """Each ordered k-tuple of distinct horse numbers (1-based) with its Harville probability:
    the product of p_i / (1 - the strengths already placed)."""
    out = {}
    for order in permutations(range(1, len(p) + 1), k):
        prob, left = 1.0, 1.0
        for h in order:
            prob *= p[h - 1] / left
            left -= p[h - 1]
        out[order] = prob
    return out


def top_k(p: Sequence[float], k: int) -> list[float]:
    """P(horse h finishes in the first k), h = 1..n."""
    out = [0.0] * len(p)
    for order, prob in harville_orders(p, k).items():
        for h in order:
            out[h - 1] += prob
    return out


def exacta(p: Sequence[float]) -> dict[tuple[int, int], float]:
    return {(a, b): prob for (a, b), prob in harville_orders(p, 2).items()}


def quinella(p: Sequence[float]) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for (a, b), prob in harville_orders(p, 2).items():
        pair = (min(a, b), max(a, b))
        out[pair] = out.get(pair, 0.0) + prob
    return out


def wide(p: Sequence[float]) -> dict[tuple[int, int], float]:
    """P(both horses of the pair finish in the first three)."""
    out = {pair: 0.0 for pair in combinations(range(1, len(p) + 1), 2)}
    for order, prob in harville_orders(p, 3).items():
        for pair in combinations(sorted(order), 2):
            out[pair] += prob
    return out


def trio(p: Sequence[float]) -> dict[tuple[int, int, int], float]:
    out: dict[tuple[int, int, int], float] = {}
    for order, prob in harville_orders(p, 3).items():
        key = tuple(sorted(order))
        out[key] = out.get(key, 0.0) + prob  # type: ignore[index]
    return out  # type: ignore[return-value]


def bracket_quinella(p: Sequence[float], brackets: Sequence[int]) -> dict[tuple[int, int], float]:
    """P(the first two horses come from brackets x <= y): the Quinella pairs summed by bracket."""
    out: dict[tuple[int, int], float] = {}
    for (a, b), prob in quinella(p).items():
        x, y = sorted((brackets[a - 1], brackets[b - 1]))
        out[(x, y)] = out.get((x, y), 0.0) + prob
    return out


# ---------------------------------------------------------------------------------------------
# The frame blocks
# ---------------------------------------------------------------------------------------------


def _runners(races: Sequence[Race], year: int) -> list[tuple[Race, int]]:
    """The year's spine rows as (race, horse number), in the spine's order."""
    rows = [(r, h) for r in races if r.day.year == year for h in range(1, r.n + 1)]
    return sorted(rows, key=lambda x: (x[0].race_id, x[1], x[0].horse_id(x[1])))


def _keys(rows: list[tuple[Race, int]]) -> dict[str, pa.Array]:
    return {
        "race_id": pa.array([r.race_id for r, _ in rows], pa.string()),
        "horse_id": pa.array([r.horse_id(h) for r, h in rows], pa.string()),
    }


def _write(data: Path, panel: str, block: str, year: int, columns: dict[str, pa.Array]) -> Path:
    path = syn.frame_path(data, panel, block, f"{year}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return path


def _price(board: Board, prices: tuple[float | None, ...], h: int) -> float | None:
    return None if h in board.scratched else prices[h - 1]


def write_board(data: Path, year: int, cp: str, rows: list[tuple[Race, int]]) -> None:
    name = f"board_{cp}"
    got = [(r, h, r.jv.get(cp)) for r, h in rows]
    cols = _keys(rows)

    def put(suffix: str, values: list, kind: pa.DataType) -> None:
        cols[f"{name}_{suffix}"] = pa.array(values, kind)

    put("stamp_utc", [b.stamp if b else None for _, _, b in got], UTC)
    put(
        "age_s",
        [
            (checkpoint_time(r, cp, b.stamp) - b.stamp).total_seconds() if b else None
            for r, _, b in got
        ],
        pa.float64(),
    )
    put("win_odds", [_price(b, b.win, h) if b else None for _, h, b in got], pa.float32())
    put("place_lo", [_price(b, b.place_lo, h) if b else None for _, h, b in got], pa.float32())
    put("place_hi", [_price(b, b.place_hi, h) if b else None for _, h, b in got], pa.float32())
    put("scratched", [(h in b.scratched) if b else None for _, h, b in got], pa.bool_())
    for pool, (_, column) in POOLS.items():
        put(column, [b.pools.get(pool) if b else None for _, _, b in got], pa.float64())
    put("avail_utc", [b.avail if b else None for _, _, b in got], UTC)
    cols[f"has_{name}"] = pa.array([1 if b else 0 for _, _, b in got], pa.int8())
    _write(data, "runners", name, year, cols)


def write_tn_late(data: Path, year: int, cp: str, rows: list[tuple[Race, int]]) -> None:
    name = f"tn_late_{cp}"
    got = [(r, h, r.tn.get(cp)) for r, h in rows]
    cols = _keys(rows)

    def put(suffix: str, values: list, kind: pa.DataType) -> None:
        cols[f"{name}_{suffix}"] = pa.array(values, kind)

    def age(r: Race, b: Board | None) -> float | None:
        return (checkpoint_time(r, cp, b.stamp) - b.stamp).total_seconds() if b else None

    put("stamp_utc", [b.stamp if b else None for _, _, b in got], UTC)
    put("age_s", [age(r, b) for r, _, b in got], pa.float64())
    put("win_odds", [_price(b, b.win, h) if b else None for _, h, b in got], pa.float64())
    put("place_lo", [_price(b, b.place_lo, h) if b else None for _, h, b in got], pa.float64())
    put("place_hi", [_price(b, b.place_hi, h) if b else None for _, h, b in got], pa.float64())
    put("scratched", [(h in b.scratched) if b else None for _, h, b in got], pa.bool_())
    put("prev_stamp_utc", [None for _ in got], UTC)
    put("prev_win_odds", [None for _ in got], pa.float64())
    put("n_snapshots_10m", [1 if b else None for _, _, b in got], pa.int32())
    put("post_close", [False if b else None for _, _, b in got], pa.bool_())
    put("avail_utc", [b.avail if b else None for _, _, b in got], UTC)
    put("win_avail_utc", [b.avail if b else None for _, _, b in got], UTC)
    put("place_stamp_utc", [b.stamp if b else None for _, _, b in got], UTC)
    put("place_age_s", [age(r, b) for r, _, b in got], pa.float64())
    put("place_avail_utc", [b.avail if b else None for _, _, b in got], UTC)
    cols[f"has_{name}"] = pa.array([1 if b else 0 for _, _, b in got], pa.int8())
    _write(data, "runners", name, year, cols)


def _shares(race: Race, pb: PairBoard) -> dict[int, tuple[float, float, float]]:
    """Per horse: its qn share, shortest Quinella pair and bracket share (as `pairs_<cp>`)."""
    qn_total = sum(1.0 / o for o in pb.quinella.values())
    bq_total = sum(1.0 / o for o in pb.bracket.values())
    out = {}
    for h in range(1, race.n + 1):
        held = [o for pair, o in pb.quinella.items() if h in pair]
        b = race.bracket(h)
        legs = [o for pair, o in pb.bracket.items() if b in pair]
        out[h] = (
            sum(1.0 / o for o in held) / qn_total,
            min(held) if held else float("nan"),
            sum(1.0 / o for o in legs) / bq_total,
        )
    return out


def _ranks(values: dict[int, float]) -> dict[int, int]:
    return {h: 1 + sum(1 for w in values.values() if w > v + 1e-12) for h, v in values.items()}


def write_pairs_summary(data: Path, year: int, cp: str, rows: list[tuple[Race, int]]) -> None:
    name = f"pairs_{cp}"
    shares = {r.race_id: _shares(r, r.pairs[cp]) for r, _ in rows if cp in r.pairs}
    qn_rank = {rid: _ranks({h: v[0] for h, v in s.items()}) for rid, s in shares.items()}
    bq_rank = {rid: _ranks({h: v[2] for h, v in s.items()}) for rid, s in shares.items()}

    def pick(r: Race, h: int, i: int) -> float | None:
        return shares[r.race_id][h][i] if r.race_id in shares else None

    cols = _keys(rows)
    cols[f"qn_{cp}_share"] = pa.array([pick(r, h, 0) for r, h in rows], pa.float64())
    cols[f"qn_{cp}_rank"] = pa.array(
        [qn_rank[r.race_id][h] if r.race_id in shares else None for r, h in rows], pa.int64()
    )
    cols[f"qn_{cp}_min_odds"] = pa.array([pick(r, h, 1) for r, h in rows], pa.float64())
    cols[f"bq_{cp}_share"] = pa.array([pick(r, h, 2) for r, h in rows], pa.float64())
    cols[f"bq_{cp}_rank"] = pa.array(
        [bq_rank[r.race_id][h] if r.race_id in shares else None for r, h in rows], pa.int64()
    )
    cols[f"{name}_avail_utc"] = pa.array(
        [r.pairs[cp].avail if cp in r.pairs else None for r, _ in rows], UTC
    )
    cols[f"has_{name}"] = pa.array([1 if cp in r.pairs else 0 for r, _ in rows], pa.int8())
    _write(data, "runners", name, year, cols)


def write_pairs_board(data: Path, year: int, races: Sequence[Race]) -> None:
    rows = []
    for r in races:
        if r.day.year != year:
            continue
        for cp, pb in r.pairs.items():
            jv = r.jv.get(cp)
            age = (checkpoint_time(r, cp, pb.stamp) - pb.stamp).total_seconds()
            for pool, prices, key in (
                ("QUINELLA", pb.quinella, "quinella"),
                ("BRACKET_QUINELLA", pb.bracket, "bracket"),
            ):
                for (a, b), odds in prices.items():
                    rows.append(
                        {
                            "race_id": r.race_id,
                            "pool": pool,
                            "pair": f"{a},{b}",
                            "checkpoint": cp,
                            "stamp_utc": pb.stamp,
                            "avail_utc": pb.avail,
                            "age_s": age,
                            "odds": odds,
                            "pool_yen": jv.pools.get(key) if jv else None,
                        }
                    )
    rows.sort(key=lambda x: (x["race_id"], x["pool"], x["pair"], x["checkpoint"]))
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("pool", pa.string()),
            ("pair", pa.string()),
            ("checkpoint", pa.string()),
            ("stamp_utc", UTC),
            ("avail_utc", UTC),
            ("age_s", pa.float64()),
            ("odds", pa.float64()),
            ("pool_yen", pa.float64()),
        ]
    )
    path = syn.frame_path(data, "pairs", "pairs_board", f"{year}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def write_card(data: Path, year: int, rows: list[tuple[Race, int]]) -> None:
    cols = _keys(rows)
    cols["bracket"] = pa.array([r.bracket(h) for r, h in rows], pa.int64())
    cols["has_card"] = pa.array([1 for _ in rows], pa.int8())
    _write(data, "runners", "card", year, cols)


# ---------------------------------------------------------------------------------------------
# The Team-Nave store table and the lag files
# ---------------------------------------------------------------------------------------------


def tn_path(data: Path, kind: str, year: int) -> Path:
    return data / "processed" / "teamnave" / "teamnave_odds" / kind / f"{year}.parquet"


def _pad(kind: str, year: int) -> tuple[str, date, list[dict]]:
    """A race outside the spine, so no file is empty (Team-Nave holds races the tests leave out)."""
    day = {2020: date(2020, 10, 3), 2021: date(2021, 10, 2)}.get(year, date(year, 11, 1))
    race_id = f"jra:{day.isoformat()}:NAK:12"
    combination = "1-2-3" if kind == "SANFUKU" else "1-2"
    stamp = datetime.combine(day, time(15, 30), TOKYO).astimezone(timezone.utc)
    hi = 12.0 if kind == "WIDE" else None
    return race_id, day, [{"stamp": stamp, "combination": combination, "odds": 10.0, "hi": hi}]


def write_kinds(data: Path, year: int, races: Sequence[Race]) -> None:
    for kind in KINDS:
        rows = []
        for r in races:
            if r.day.year != year:
                continue
            for seq, snap in enumerate(r.kinds.get(kind, ())):
                for combination, (odds, hi) in snap.odds.items():
                    rows.append(
                        _tn_row(r.race_id, r.day, kind, seq, snap.stamp, combination, odds, hi)
                    )
        race_id, day, pads = _pad(kind, year)
        for x in pads:
            rows.append(
                _tn_row(race_id, day, kind, 0, x["stamp"], x["combination"], x["odds"], x["hi"])
            )
        rows.sort(key=lambda x: (x["race_date"], x["race_id"], x["seq"]))
        path = tn_path(data, kind, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(path, TN_SCHEMA) as writer:
            for day_ in sorted({x["race_date"] for x in rows}):
                part = pa.Table.from_pylist([x for x in rows if x["race_date"] == day_], TN_SCHEMA)
                writer.write_table(part, row_group_size=part.num_rows)


def _tn_row(
    race_id: str,
    day: date,
    kind: str,
    seq: int,
    stamp: datetime,
    combination: str,
    odds: float,
    hi: float | None,
) -> dict:
    jst = stamp.astimezone(TOKYO)
    return {
        "race_id": race_id,
        "race_date": day,
        "kind": kind,
        "seq": seq,
        "stamp_label": jst.strftime("%Y%m%d%H%M"),
        "stamp_utc": stamp,
        "combination": combination,
        "odds": odds,
        "odds_hi": hi,
        "scratched": False,
        "is_holdout_day": False,
    }


def write_lags(data: Path) -> None:
    reports = data / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "jravan-board-lag.json").write_text(json.dumps(JV_LAG), encoding="utf-8")
    (reports / "teamnave-board-lag.json").write_text(json.dumps(TN_LAG), encoding="utf-8")


def write_world(data: Path, races: Sequence[Race]) -> None:
    starters = [s for r in races for s in r.starters()]
    for year in sorted({r.day.year for r in races}):
        spine = syn.write_spine(data, year, starters)
        syn.write_record(data, "spine", year, spine)
        rows = _runners(races, year)
        write_card(data, year, rows)
        for cp in GRID:
            write_board(data, year, cp, rows)
            write_pairs_summary(data, year, cp, rows)
        write_pairs_board(data, year, races)
        if year >= TN_FIRST_YEAR:
            for cp in TN_POINTS:
                write_tn_late(data, year, cp, rows)
            write_kinds(data, year, races)
    write_lags(data)


# ---------------------------------------------------------------------------------------------
# Our odds logs
# ---------------------------------------------------------------------------------------------


def log_rows(race: Race) -> list[dict]:
    """The race's JRA-VAN boards and pair boards as our logs: one capture per distinct board
    stamp, every row of it fetched at the board's availability."""
    captures: dict[datetime, tuple[Board, PairBoard | None]] = {}
    for cp, board in race.jv.items():
        pairs = race.pairs.get(cp)
        assert pairs is None or (pairs.stamp, pairs.avail) == (board.stamp, board.avail)
        captures.setdefault(board.stamp, (board, pairs))
    venue, number = race.race_id.split(":")[2], int(race.race_id.split(":")[3])
    rows = []
    for stamp in sorted(captures):
        board, pairs = captures[stamp]

        def base(pool: str, combination: str, board: Board = board) -> dict:
            return {
                "race_id": race.race_id,
                "venue": venue,
                "race_no": number,
                "pool": pool,
                "combination": combination,
                "snapshot_utc": board.stamp,
                "fetched_utc": board.avail,
                "post_utc": race.post_utc,
                "minutes_to_post": (race.post_utc - board.avail).total_seconds() / 60,
                "odds": None,
                "odds_hi": None,
                "investment": None,
                "status_raw": None,
                "is_final_capture": False,
                "dividend": None,
                "is_refund": None,
                "is_final_state": False,
            }

        for h in range(1, race.n + 1):
            if h in board.scratched:
                rows.append(base("WIN", str(h)) | {"status_raw": "SCR"})
                rows.append(base("PLACE", str(h)) | {"status_raw": "SCR"})
                continue
            rows.append(base("WIN", str(h)) | {"odds": board.win[h - 1]})
            rows.append(
                base("PLACE", str(h))
                | {"odds": board.place_lo[h - 1], "odds_hi": board.place_hi[h - 1]}
            )
        if pairs is not None:
            for (a, b), odds in pairs.quinella.items():
                rows.append(base("QUINELLA", f"{a},{b}") | {"odds": odds})
            for (x, y), odds in pairs.bracket.items():
                rows.append(base("BRACKET_QUINELLA", f"{x},{y}") | {"odds": odds})
        for pool, (name, _) in POOLS.items():
            if pool in board.pools:
                rows.append(base(name, POOL_TOTAL) | {"investment": board.pools[pool]})
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return rows


def log_path(data: Path, day: date) -> Path:
    return data / "processed" / "jra" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def write_logs(data: Path, races: Sequence[Race]) -> None:
    for day in sorted({r.day for r in races}):
        rows = [x for r in races if r.day == day for x in log_rows(r)]
        path = log_path(data, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=DAY_SCHEMA), path)
