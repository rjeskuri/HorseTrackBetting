"""Synthetic inputs of the market concept's tests (#1212, docs/feature-spec.md 2.1 as amended
2026-12-06): one description of each race, the official boards each carrier carries, written as
every input the concept may read.

Nothing here calls the code under test. The block writers apply the frame's own selection rule
(docs/specs/board-at-t.md, "The grid blocks at a fixed decision (#1258)") to the description, so
the blocks hold what the real frame would build from the same carriers; the tests work every
expected value out from the descriptions by hand or from first principles.

- `Page`: one pool's official board of a race at one stamp (a whole minute): combination ->
  (odds, odds_hi), odds None for an unpriced combination; the runners it names scratched; for our
  logs, its first fetch (None: a log without fetch times). Combinations are written "h" (WIN,
  PLACE), "a,b" (QUINELLA, BRACKET_QUINELLA, QUINELLA_PLACE sorted, FORECAST in order) and
  "a,b,c" (TRIO sorted).
- `Race`: `jv` (the JRA-VAN carrier: WIN, PLACE, QUINELLA, BRACKET_QUINELLA pages), `tn` (the
  Team-Nave carrier: WIN, PLACE, QUINELLA_PLACE, FORECAST, TRIO pages), `log` (our logs: any pool).
- `write_world(data, races, held=...)` writes, per year of the races:
  - the spine (with its build record) and the card block's `bracket`;
  - the JRA-VAN grid blocks under #1258's rule 2: `board_<cp>` for every cp of
    `checkpoints.CHECKPOINTS` (rule 2's columns: the Win board's stamp, age and availability,
    the Place board's own) and `pairs/pairs_board` (every checkpoint, each pool's own board). At
    cp's fixed decision time (post - k min at t<k>, 00:00 JST of the race date at eve, 09:00 JST
    at morning) each pool's board is its latest priced page out by then (stamp + that pool's
    `LAGS`), not post-close; open is each pool's first page. No pool total is written anywhere
    (no `_pool_yen` column, no `pool_yen` in pairs_board): the concept never reads one;
  - from 2020 (Team-Nave's first year): `tn_late_t<k>` for every k of `tn_late.KS` (rule 3, the
    same selection with the logger's lags), and the store table `teamnave_odds/<KIND>/<YYYY>` for
    TAN, FUKU, WIDE, UMATAN and SANFUKU (one row group per race day, a pad race outside the spine
    in each file, a held day's rows flagged `is_holdout_day`). A page may be stamped at any time
    (as the real table holds the exotic pools' boards from the day before): its row's `race_date`
    is the race's, its `stamp_utc` the page's;
  - the logger lag model `reports/logger-board-lag.json` (#1257), a lag per pool (`LAGS`). Neither
    Team-Nave's own lag file nor #791's JRA-VAN lag file is written.
- `write_logs(data, races)`: our compacted logs (`processed/jra/odds_timeseries/<day>.parquet`,
  `logger.compact.DAY_SCHEMA`), one row per combination of each logged page, its page clock
  (`source_update_utc`) the stamp and `fetched_utc` its first fetch, and a `__pool__` row per page
  carrying an investment (which the concept never reads). `write_unreadable_log(data, day)` puts
  bytes no parquet reader accepts at a day's log path.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from itertools import combinations, permutations
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.countries.japan.frame.blocks.tn_late import KS
from horsetrack.countries.japan.frame.checkpoints import CHECKPOINTS, MINUTES
from horsetrack.countries.japan.logger.compact import DAY_SCHEMA
from horsetrack.countries.japan.teamnave.tables import SCHEMA as TN_SCHEMA

# isort: split
# (its own block: the sibling helper module)
import feature_store_synth as syn
from feature_store_synth import TOKYO, Starter

UTC = pa.timestamp("us", tz="UTC")
TN_FIRST_DAY = date(2020, 9, 26)  # docs/feature-spec.md 1.2 and 2.1
TN_FIRST_YEAR = 2020
# The logger lag model's seconds per pool (#1257): Win and Place apart, so a reader that lags
# Place by Win's lag (or by one lag for every pool) picks other boards.
LAGS = {
    "WIN": 20,
    "PLACE": 80,
    "QUINELLA": 30,
    "BRACKET_QUINELLA": 30,
    "QUINELLA_PLACE": 40,
    "FORECAST": 40,
    "TRIO": 40,
}
POST_CLOSE_MIN = 1
POOL_TOTAL = "__pool__"
TN_KINDS = {  # Team-Nave's kind -> the official pool it carries
    "TAN": "WIN",
    "FUKU": "PLACE",
    "WIDE": "QUINELLA_PLACE",
    "UMATAN": "FORECAST",
    "SANFUKU": "TRIO",
}
PAIR_POOLS = ("QUINELLA", "BRACKET_QUINELLA")


@dataclass(frozen=True)
class Page:
    pool: str
    stamp: datetime
    odds: Mapping[str, tuple[float | None, float | None]]
    scratched: frozenset[str] = frozenset()
    fetched: datetime | None = None  # our logs only

    def priced(self) -> bool:
        return any(o is not None for c, (o, _) in self.odds.items() if c not in self.scratched)

    def price(self, combination: str) -> float | None:
        if combination in self.scratched:
            return None
        return self.odds.get(combination, (None, None))[0]

    def high(self, combination: str) -> float | None:
        if combination in self.scratched:
            return None
        return self.odds.get(combination, (None, None))[1]

    def names(self, combination: str) -> bool:
        return combination in self.odds or combination in self.scratched


@dataclass
class Race:
    race_id: str
    post: str  # JST HH:MM
    n: int  # runners, horse numbers 1..n
    number: int  # makes the horse ids unique
    jv: list[Page] = field(default_factory=list)
    tn: list[Page] = field(default_factory=list)
    log: list[Page] = field(default_factory=list)
    brackets: tuple[int, ...] | None = None  # per horse number; None: the horse number

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def post_utc(self) -> datetime:
        hh, mm = (int(x) for x in self.post.split(":"))
        return datetime.combine(self.day, time(hh, mm), TOKYO).astimezone(timezone.utc)

    def t(self, minutes: float) -> datetime:
        """`minutes` before the post, UTC (T-minutes)."""
        return self.post_utc - timedelta(minutes=minutes)

    def jst(self, day_offset: int, hh: int, mm: int) -> datetime:
        when = datetime.combine(self.day + timedelta(days=day_offset), time(hh, mm), TOKYO)
        return when.astimezone(timezone.utc)

    def decision(self, decision: str) -> datetime:
        return self.t({"T-3": 3, "T-10": 10}[decision])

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


# ---------------------------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------------------------


def runner_page(
    pool: str,
    stamp: datetime,
    odds: Sequence[float | None],
    high: Sequence[float | None] | None = None,
    *,
    scratched: Iterable[int] = (),
    absent: Iterable[int] = (),
    fetched: datetime | None = None,
) -> Page:
    """A WIN or PLACE page, horse h priced `odds[h - 1]` (Place's high end `high[h - 1]`); the
    `scratched` horses named SCR without a price, the `absent` ones not on the page at all."""
    gone, out = {str(h) for h in scratched}, {str(h) for h in absent}
    prices = {
        str(h): (None if str(h) in gone else o, None if high is None else high[h - 1])
        for h, o in enumerate(odds, start=1)
        if str(h) not in out
    }
    return Page(pool, stamp, prices, frozenset(gone), fetched)


def combo_page(
    pool: str,
    stamp: datetime,
    odds: Mapping[tuple[int, ...], float],
    high: Mapping[tuple[int, ...], float] | None = None,
    *,
    fetched: datetime | None = None,
) -> Page:
    prices = {
        ",".join(str(h) for h in legs): (o, None if high is None else high[legs])
        for legs, o in odds.items()
    }
    return Page(pool, stamp, prices, frozenset(), fetched)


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


def exacta(p: Sequence[float]) -> dict[tuple[int, ...], float]:
    return dict(harville_orders(p, 2))


def quinella(p: Sequence[float]) -> dict[tuple[int, ...], float]:
    out: dict[tuple[int, ...], float] = {}
    for (a, b), prob in harville_orders(p, 2).items():
        pair = (min(a, b), max(a, b))
        out[pair] = out.get(pair, 0.0) + prob
    return out


def wide(p: Sequence[float]) -> dict[tuple[int, ...], float]:
    """P(both horses of the pair finish in the first three)."""
    pairs = combinations(range(1, len(p) + 1), 2)
    out: dict[tuple[int, ...], float] = dict.fromkeys(pairs, 0.0)
    for order, prob in harville_orders(p, 3).items():
        for pair in combinations(sorted(order), 2):
            out[pair] += prob
    return out


def trio(p: Sequence[float]) -> dict[tuple[int, ...], float]:
    out: dict[tuple[int, ...], float] = {}
    for order, prob in harville_orders(p, 3).items():
        key = tuple(sorted(order))
        out[key] = out.get(key, 0.0) + prob
    return out


def bracket_quinella(p: Sequence[float], brackets: Sequence[int]) -> dict[tuple[int, ...], float]:
    """P(the first two horses come from brackets x <= y): the Quinella pairs summed by bracket."""
    out: dict[tuple[int, ...], float] = {}
    for (a, b), prob in quinella(p).items():
        x, y = sorted((brackets[a - 1], brackets[b - 1]))
        out[(x, y)] = out.get((x, y), 0.0) + prob
    return out


# ---------------------------------------------------------------------------------------------
# The frame's selection rule (#1258), applied to a carrier's pages
# ---------------------------------------------------------------------------------------------


def lag(pool: str) -> timedelta:
    return timedelta(seconds=LAGS[pool])


def decision_at(race: Race, cp: str) -> datetime | None:
    """A checkpoint's fixed decision time; None at open (each pool's first page)."""
    if cp in MINUTES:
        return race.t(MINUTES[cp])
    if cp == "open":
        return None
    return race.jst(0, 9 if cp == "morning" else 0, 0)


def _usable(page: Page, race: Race) -> bool:
    """Priced and not post-close (stamped at least POST_CLOSE_MIN before the post)."""
    return page.priced() and page.stamp <= race.t(POST_CLOSE_MIN)


def chosen(pages: Sequence[Page], race: Race, pool: str, at: datetime | None) -> Page | None:
    """The page of `pool` a grid block holds at decision `at`: the latest usable page out by
    `at` (stamp + the pool's lag); at open (`at` None) the first usable page."""
    usable = [p for p in pages if p.pool == pool and _usable(p, race)]
    if at is None:
        return min(usable, key=lambda p: p.stamp, default=None)
    out = [p for p in usable if p.stamp + lag(pool) <= at]
    return max(out, key=lambda p: p.stamp, default=None)


def age_at(at: datetime | None, page: Page | None) -> float | None:
    if page is None:
        return None
    return 0.0 if at is None else (at - page.stamp).total_seconds()


def avail(page: Page | None) -> datetime | None:
    return None if page is None else page.stamp + lag(page.pool)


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


def _latest(*times: datetime | None) -> datetime | None:
    known = [t for t in times if t is not None]
    return max(known) if known else None


def _runner_columns(
    name: str,
    rows: list[tuple[Race, int]],
    pages: dict[str, tuple[datetime | None, Page | None, Page | None]],
    odds: pa.DataType,
) -> dict[str, pa.Array]:
    """Rule 2's runner columns of a Win/Place block: per race (decision, Win page, Place page)."""
    cols = _keys(rows)
    got = [(r, h, *pages[r.race_id]) for r, h in rows]

    def put(suffix: str, values: list, kind: pa.DataType) -> None:
        cols[f"{name}_{suffix}"] = pa.array(values, kind)

    def on(win: Page | None, place: Page | None, h: int) -> bool:
        return any(p is not None and p.names(str(h)) for p in (win, place))

    def gone(win: Page | None, place: Page | None, h: int) -> bool:
        return any(p is not None and str(h) in p.scratched for p in (win, place))

    put("stamp_utc", [(w or pl).stamp if (w or pl) else None for _, _, _, w, pl in got], UTC)
    put("age_s", [age_at(at, w or pl) for _, _, at, w, pl in got], pa.float64())
    put("win_odds", [w.price(str(h)) if w else None for _, h, _, w, _ in got], odds)
    put("place_lo", [pl.price(str(h)) if pl else None for _, h, _, _, pl in got], odds)
    put("place_hi", [pl.high(str(h)) if pl else None for _, h, _, _, pl in got], odds)
    scratched = [gone(w, pl, h) if on(w, pl, h) else None for _, h, _, w, pl in got]
    put("scratched", scratched, pa.bool_())
    put("avail_utc", [_latest(avail(w), avail(pl)) for _, _, _, w, pl in got], UTC)
    put("win_avail_utc", [avail(w) for _, _, _, w, _ in got], UTC)
    put("place_stamp_utc", [pl.stamp if pl else None for _, _, _, _, pl in got], UTC)
    put("place_age_s", [age_at(at, pl) for _, _, at, _, pl in got], pa.float64())
    put("place_avail_utc", [avail(pl) for _, _, _, _, pl in got], UTC)
    cols[f"has_{name}"] = pa.array([1 if on(w, pl, h) else 0 for _, h, _, w, pl in got], pa.int8())
    return cols


def write_board(data: Path, year: int, cp: str, rows: list[tuple[Race, int]]) -> None:
    """`board_<cp>` under rule 2, from the JRA-VAN pages (no pool total columns)."""
    pages = {}
    for r, _ in rows:
        at = decision_at(r, cp)
        pages[r.race_id] = (at, chosen(r.jv, r, "WIN", at), chosen(r.jv, r, "PLACE", at))
    cols = _runner_columns(f"board_{cp}", rows, pages, pa.float32())
    _write(data, "runners", f"board_{cp}", year, cols)


def write_tn_late(data: Path, year: int, k: int, rows: list[tuple[Race, int]]) -> None:
    """`tn_late_t<k>` under rule 3, from the Team-Nave pages."""
    name = f"tn_late_t{k}"
    pages = {}
    for r, _ in rows:
        at = r.t(k)
        pages[r.race_id] = (at, chosen(r.tn, r, "WIN", at), chosen(r.tn, r, "PLACE", at))
    cols = _runner_columns(name, rows, pages, pa.float64())

    def previous(r: Race) -> Page | None:
        at, win, _ = pages[r.race_id]
        if win is None:
            return None
        older = [
            p
            for p in r.tn
            if p.pool == "WIN"
            and _usable(p, r)
            and p.stamp + lag("WIN") <= at
            and p.stamp <= win.stamp - timedelta(minutes=1)
        ]
        return max(older, key=lambda p: p.stamp, default=None)

    def recent(r: Race) -> int | None:
        at, win, _ = pages[r.race_id]
        if win is None:
            return None
        return sum(
            1
            for p in r.tn
            if p.pool == "WIN"
            and _usable(p, r)
            and p.stamp + lag("WIN") <= at
            and at - timedelta(minutes=10) < p.stamp <= at
        )

    prev = [(previous(r), h) for r, h in rows]
    cols[f"{name}_prev_stamp_utc"] = pa.array([p.stamp if p else None for p, _ in prev], UTC)
    cols[f"{name}_prev_win_odds"] = pa.array(
        [p.price(str(h)) if p else None for p, h in prev], pa.float64()
    )
    cols[f"{name}_n_snapshots_10m"] = pa.array([recent(r) for r, _ in rows], pa.int32())
    cols[f"{name}_post_close"] = pa.array(
        [False if pages[r.race_id][1] else None for r, _ in rows], pa.bool_()
    )
    _write(data, "runners", name, year, cols)


def write_pairs_board(data: Path, year: int, races: Sequence[Race]) -> None:
    """`pairs/pairs_board` under rule 2 at every checkpoint (no pool_yen, no labels)."""
    rows = []
    for r in races:
        if r.day.year != year:
            continue
        for cp in CHECKPOINTS:
            at = decision_at(r, cp)
            for pool in PAIR_POOLS:
                page = chosen(r.jv, r, pool, at)
                if page is None:
                    continue
                for pair, (odds, _) in page.odds.items():
                    rows.append(
                        {
                            "race_id": r.race_id,
                            "pool": pool,
                            "pair": pair,
                            "checkpoint": cp,
                            "stamp_utc": page.stamp,
                            "avail_utc": avail(page),
                            "age_s": age_at(at, page),
                            "odds": odds,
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
# The Team-Nave store table and the lag file
# ---------------------------------------------------------------------------------------------


def tn_path(data: Path, kind: str, year: int) -> Path:
    return data / "processed" / "teamnave" / "teamnave_odds" / kind / f"{year}.parquet"


def _tn_rows(race_id: str, day: date, kind: str, pages: Sequence[Page], held: bool) -> list[dict]:
    rows = []
    for seq, page in enumerate(sorted(pages, key=lambda p: p.stamp)):
        jst = page.stamp.astimezone(TOKYO)
        names = sorted({*page.odds, *page.scratched})
        for combination in names:
            odds, hi = page.odds.get(combination, (None, None))
            gone = combination in page.scratched
            rows.append(
                {
                    "race_id": race_id,
                    "race_date": day,
                    "kind": kind,
                    "seq": seq,
                    "stamp_label": jst.strftime("%Y%m%d%H%M"),
                    "stamp_utc": page.stamp,
                    "combination": combination.replace(",", "-"),
                    "odds": None if gone else odds,
                    "odds_hi": None if gone else hi,
                    "scratched": gone,
                    "is_holdout_day": held,
                }
            )
    return rows


def _pad(kind: str, year: int) -> list[dict]:
    """A race outside the spine, so no file is empty (Team-Nave holds races the tests leave out)."""
    day = {2020: date(2020, 10, 3), 2021: date(2021, 10, 2)}.get(year, date(year, 11, 1))
    stamp = datetime.combine(day, time(15, 30), TOKYO).astimezone(timezone.utc)
    combination = {"TAN": "1", "FUKU": "1", "SANFUKU": "1,2,3"}.get(kind, "1,2")
    hi = 12.0 if kind in ("FUKU", "WIDE") else None
    page = Page(TN_KINDS[kind], stamp, {combination: (10.0, hi)})
    return _tn_rows(f"jra:{day.isoformat()}:NAK:12", day, kind, [page], held=False)


def write_teamnave(data: Path, year: int, races: Sequence[Race], held: frozenset[date]) -> None:
    for kind, pool in TN_KINDS.items():
        rows = []
        for r in races:
            if r.day.year == year:
                pages = [p for p in r.tn if p.pool == pool]
                rows += _tn_rows(r.race_id, r.day, kind, pages, r.day in held)
        rows += _pad(kind, year)
        rows.sort(key=lambda x: (x["race_date"], x["race_id"], x["seq"], x["combination"]))
        path = tn_path(data, kind, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(path, TN_SCHEMA) as writer:
            for day_ in sorted({x["race_date"] for x in rows}):
                part = pa.Table.from_pylist([x for x in rows if x["race_date"] == day_], TN_SCHEMA)
                writer.write_table(part, row_group_size=part.num_rows)


def lag_path(data: Path) -> Path:
    return data / "reports" / "logger-board-lag.json"


def write_lag(data: Path) -> None:
    pools = {pool: {"lag_s": s, "post_close_min": POST_CLOSE_MIN} for pool, s in LAGS.items()}
    body = {
        "lag_s": LAGS["WIN"],
        "post_close_min": POST_CLOSE_MIN,
        "statistic": "synthetic",
        "pools": pools,
    }
    path = lag_path(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def write_world(data: Path, races: Sequence[Race], held: Iterable[date] = ()) -> None:
    gone = frozenset(held)
    starters = [s for r in races for s in r.starters()]
    for year in sorted({r.day.year for r in races}):
        spine = syn.write_spine(data, year, starters)
        syn.write_record(data, "spine", year, spine)
        rows = _runners(races, year)
        write_card(data, year, rows)
        for cp in CHECKPOINTS:
            write_board(data, year, cp, rows)
        write_pairs_board(data, year, races)
        if year >= TN_FIRST_YEAR:
            for k in KS:
                write_tn_late(data, year, k, rows)
            write_teamnave(data, year, races, gone)
    write_lag(data)


# ---------------------------------------------------------------------------------------------
# Our odds logs
# ---------------------------------------------------------------------------------------------


def log_rows(race: Race) -> list[dict]:
    """The race's logged pages: one row per combination, fetched at the page's first fetch."""
    venue, number = race.race_id.split(":")[2], int(race.race_id.split(":")[3])
    rows = []
    for page in race.log:
        taken = page.fetched if page.fetched is not None else page.stamp + timedelta(seconds=30)

        def base(combination: str, page: Page = page, taken: datetime = taken) -> dict:
            return {
                "race_id": race.race_id,
                "venue": venue,
                "race_no": number,
                "pool": page.pool,
                "combination": combination,
                "snapshot_utc": taken,
                "fetched_utc": page.fetched,
                "source_update_utc": page.stamp,
                "post_utc": race.post_utc,
                "minutes_to_post": (race.post_utc - taken).total_seconds() / 60,
                "odds": None,
                "odds_hi": None,
                "investment": None,
                "status_raw": None,
                "is_final_capture": False,
                "dividend": None,
                "is_refund": None,
                "is_final_state": False,
            }

        for combination in sorted({*page.odds, *page.scratched}):
            if combination in page.scratched:
                rows.append(base(combination) | {"status_raw": "SCR"})
                continue
            odds, hi = page.odds[combination]
            rows.append(base(combination) | {"odds": odds, "odds_hi": hi})
        rows.append(base(POOL_TOTAL) | {"investment": 1.0e6 + 1.0e4 * len(rows)})
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return rows


def log_path(data: Path, day: date) -> Path:
    return data / "processed" / "jra" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def write_logs(data: Path, races: Sequence[Race]) -> None:
    for day in sorted({r.day for r in races if r.log}):
        rows = [x for r in races if r.day == day for x in log_rows(r)]
        path = log_path(data, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=DAY_SCHEMA), path)


def write_unreadable_log(data: Path, day: date) -> Path:
    path = log_path(data, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"a held day's log: never opened\n")
    return path
