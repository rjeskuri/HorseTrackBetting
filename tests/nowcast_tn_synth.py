"""Synthetic Team-Nave races for tests/test_nowcast_tn.py (#1135): board series, frames built by
hand in the shape `frame.load.load_frame` returns, `teamnave_odds` long rows, and a world written
to a data dir and built into real frame files.

Nothing here imports `horsetrack.countries.japan.models.v0.nowcast_tn` (the module under test).
Every price is made up (D21). A race is a list of timed Win snapshots, oldest first, each at an
offset in minutes before the post (its stamp is post - offset); the Place board is derived from
the Win board on the same snapshots.

- `frame_of(races)`: the frame rows of the races as `load_frame` gives them (spine, the card's
  race_class and surface, y_price's y_final_win_odds, and the twelve `tn_late_t<k>` blocks), the
  blocks worked out here by #1130's published rule (the pool's latest timed snapshot stamped at or
  before post - k, its predecessor, the 10-minute count, age_s). These frames are inputs: the
  expected features are derived from their columns, never from this rule.
- `tn_rows(race)`: the race's `teamnave_odds` rows (Win TAN and Place FUKU, `PRE-LAST-ODDS` and
  `LAST-ODDS` label snapshots with a null stamp and wild prices) in `teamnave.tables.SCHEMA`.
- `write_world(root, races, lag=...)` and `build_world(years)`: the jravan store (races, runners,
  final_odds, pool_votes, dividends), the `teamnave_odds` store and the lag file under `root`, then
  `build_year` of the spine, card, y_price, y_result and tn_late blocks.
- `write_offsets(root, races)`: #1050's and #1091's out-of-fold T-6 exports for the races' runners,
  synthetic, in those modules' published layouts (the owner's 2026-12-04 offset, if the spec takes
  one).
"""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.jravan.odds import FINAL_ODDS_SCHEMA
from horsetrack.countries.japan.jravan.votes import POOL_VOTES_SCHEMA
from horsetrack.countries.japan.teamnave.tables import SCHEMA as TN_SCHEMA

COUNTRY = "japan"
TOKYO = ZoneInfo("Asia/Tokyo")
UTC = timezone.utc
TN_KS = (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)  # #1130's blocks, restated
TN_NAMES = tuple(f"tn_late_t{k}" for k in TN_KS)
WINDOW_MIN = 10  # #1130's n_snapshots_10m window
SUFFIX_TYPES = {  # #1130's columns of tn_late_t<k>, restated
    "stamp_utc": pa.timestamp("us", tz="UTC"),
    "age_s": pa.float64(),
    "win_odds": pa.float64(),
    "place_lo": pa.float64(),
    "place_hi": pa.float64(),
    "scratched": pa.bool_(),
    "prev_stamp_utc": pa.timestamp("us", tz="UTC"),
    "prev_win_odds": pa.float64(),
    "n_snapshots_10m": pa.int32(),
    "post_close": pa.bool_(),
    "avail_utc": pa.timestamp("us", tz="UTC"),
}
LABELS = ("PRE-LAST-ODDS", "LAST-ODDS")
LABEL_WIN = 900.0  # + horse_no: a label snapshot's price, never on a board
LAG = BoardLag(lag_s=45, post_close_min=3)
WORLD_BLOCKS = ("spine", "card", "y_price", "y_result", *TN_NAMES)
WORLD_GROUPS = ("card", "y_price", "y_result", *TN_NAMES)
VENUES = ("TOK", "NAK", "HAN", "KYO", "CHU", "NII")


# ---------------------------------------------------------------------------------------------
# A race: its card, its spine runners and its timed snapshots
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshot:
    """One timed snapshot of a pool: `offset` minutes before the post; `win` maps each runner on
    the board to its Win odds (None: on the board, unpriced); `scratched` runners are on the board,
    scratched (odds null)."""

    offset: float
    win: Mapping[int, float | None]
    scratched: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Race:
    race_id: str  # jra:<YYYY-MM-DD>:<VENUE>:<NN>
    post: str  # post_time_local, JST "HH:MM"
    race_class: str | None
    surface: str | None
    horses: tuple[int, ...]  # the spine's horse numbers (board runners and runners on no board)
    snaps: tuple[Snapshot, ...]  # timed Win (and Place) snapshots, oldest first
    final: Mapping[int, float | None]  # the final Win odds (None: no final price)
    labels: bool = True

    def __post_init__(self) -> None:
        offsets = [s.offset for s in self.snaps]
        assert offsets == sorted(offsets, reverse=True), (self.race_id, "oldest first")

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def venue(self) -> str:
        return self.race_id.split(":")[2]

    @property
    def race_no(self) -> int:
        return int(self.race_id.split(":")[3])

    @property
    def meeting(self) -> str:
        return self.race_id.rsplit(":", 1)[0]

    @property
    def post_utc(self) -> datetime:
        hour, minute = (int(p) for p in self.post.split(":"))
        local = datetime(self.day.year, self.day.month, self.day.day, hour, minute, tzinfo=TOKYO)
        return local.astimezone(UTC)

    def stamp(self, offset: float) -> datetime:
        return self.post_utc - timedelta(minutes=offset)

    def horse_id(self, h: int) -> str:
        return f"{self.day:%Y%m%d}{self.venue}{self.race_no:02d}{h:02d}"

    @property
    def card(self) -> dict[str, str | None]:
        return {"race_class": self.race_class, "surface": self.surface}

    def on_board(self) -> set[int]:
        return {h for s in self.snaps for h in s.win}


def seed_of(race_id: str) -> int:
    return zlib.crc32(race_id.encode("ascii")) % 997


def win_price(race_id: str, h: int, offset: float, scale: float = 1.0) -> float:
    """A runner's made-up Win odds `offset` minutes before the post: a curved drift and a wobble
    that differ by race and runner, rounded to 0.1 as the boards show them."""
    seed = seed_of(race_id)
    base = 1.7 * 1.33 ** (h - 1) * (1.0 + 0.03 * (seed % 7))
    phase = (((h * 7 + seed * 3) % 11) - 5) / 5.0
    t = max(0.0, 1.0 - offset / 30.0)
    drift = 0.35 * scale * phase * t * t + 0.06 * math.sin(0.9 * offset + 1.3 * h + seed)
    return round(max(1.1, base * math.exp(drift)), 1)


def place_prices(win: float) -> tuple[float, float]:
    lo = round(1.0 + (win - 1.0) / 3.2, 1)
    return lo, round(lo * 1.4 + 0.1, 1)


def series(
    race_id: str,
    post: str,
    *,
    race_class: str | None,
    surface: str | None,
    runners: int,
    offsets: Sequence[float],
    scratch: Mapping[int, float] | None = None,
    late: Mapping[int, float] | None = None,
    no_final: Iterable[int] = (),
    extra: Iterable[int] = (),
    scale: float = 1.0,
    poison: float = 0.0,
    labels: bool = True,
) -> Race:
    """A generated race: runners 1..`runners` on every snapshot at `offsets`; `scratch` h -> at:
    scratched on the snapshots at offset <= at (and no final price); `late` h -> at: unpriced
    (on the board, odds null) on the snapshots at offset > at; `no_final`: no final price;
    `extra`: spine runners on no board; `poison`: ln of the factor on every final price."""
    scratch, late = dict(scratch or {}), dict(late or {})
    snaps = []
    for offset in offsets:
        out = frozenset(h for h, at in scratch.items() if offset <= at)
        win = {}
        for h in range(1, runners + 1):
            if h in out or (h in late and offset > late[h]):
                win[h] = None
            else:
                win[h] = win_price(race_id, h, offset, scale)
        snaps.append(Snapshot(float(offset), win, out))
    final: dict[int, float | None] = {}
    seed = seed_of(race_id)
    for h in range(1, runners + 1):
        if h in scratch or h in set(no_final):
            final[h] = None
            continue
        value = win_price(race_id, h, 0.0, scale) * math.exp(0.05 * math.cos(h + seed))
        final[h] = round(max(1.1, value), 1) * math.exp(poison)
    horses = tuple(sorted({*range(1, runners + 1), *extra}))
    return Race(race_id, post, race_class, surface, horses, tuple(snaps), final, labels)


# ---------------------------------------------------------------------------------------------
# #1130's blocks worked out from the snapshots (hand frames only)
# ---------------------------------------------------------------------------------------------


def pick(race: Race, k: int) -> int | None:
    """The index of the latest timed snapshot stamped at or before post - k (ties: the later)."""
    eligible = [i for i, s in enumerate(race.snaps) if s.offset >= k]
    return eligible[-1] if eligible else None


def block_values(race: Race, h: int, k: int, lag: BoardLag = LAG) -> dict | None:
    """Runner h's tn_late_t<k> values (None: has_ 0, every value null)."""
    i = pick(race, k)
    if i is None or h not in race.snaps[i].win:
        return None
    snap = race.snaps[i]
    scratched = h in snap.scratched
    odds = snap.win[h]
    prev = race.snaps[i - 1] if i > 0 else None
    prev_odds = None
    if prev is not None and h in prev.win and h not in prev.scratched:
        prev_odds = prev.win[h]
    lo_hi = (None, None) if odds is None or scratched else place_prices(odds)
    n10 = sum(1 for s in race.snaps if k <= s.offset < k + WINDOW_MIN)
    return {
        "stamp_utc": race.stamp(snap.offset),
        "age_s": (snap.offset - k) * 60.0,
        "win_odds": None if scratched else odds,
        "place_lo": lo_hi[0],
        "place_hi": lo_hi[1],
        "scratched": scratched,
        "prev_stamp_utc": None if prev is None else race.stamp(prev.offset),
        "prev_win_odds": prev_odds,
        "n_snapshots_10m": n10,
        "post_close": snap.offset < lag.post_close_min,
        "avail_utc": race.stamp(snap.offset) + timedelta(seconds=lag.lag_s),
    }


def frame_records(races: Sequence[Race], lag: BoardLag = LAG) -> list[dict]:
    """One dict per spine runner (race_id, horse_no order) with every frame column."""
    rows = []
    for race in sorted(races, key=lambda r: r.race_id):
        for h in race.horses:
            row = {
                "race_id": race.race_id,
                "horse_id": race.horse_id(h),
                "race_date": race.day,
                "venue": race.venue,
                "race_no": race.race_no,
                "horse_no": h,
                "post_utc": race.post_utc,
                "era_pre_reform": 0,
                "race_class": race.race_class,
                "surface": race.surface,
                "y_final_win_odds": race.final.get(h),
            }
            for k in TN_KS:
                values = block_values(race, h, k, lag)
                for suffix in SUFFIX_TYPES:
                    row[f"tn_late_t{k}_{suffix}"] = None if values is None else values[suffix]
                row[f"has_tn_late_t{k}"] = 0 if values is None else 1
            rows.append(row)
    return rows


def frame_schema() -> pa.Schema:
    fields = [
        ("race_id", pa.string()),
        ("horse_id", pa.string()),
        ("race_date", pa.date32()),
        ("venue", pa.string()),
        ("race_no", pa.int64()),
        ("horse_no", pa.int64()),
        ("post_utc", pa.timestamp("us", tz="UTC")),
        ("era_pre_reform", pa.int8()),
        ("race_class", pa.string()),
        ("surface", pa.string()),
        ("y_final_win_odds", pa.float64()),
    ]
    for k in TN_KS:
        fields += [(f"tn_late_t{k}_{s}", kind) for s, kind in SUFFIX_TYPES.items()]
        fields.append((f"has_tn_late_t{k}", pa.int8()))
    return pa.schema(fields)


def frame_from_records(rows: list[dict]) -> pd.DataFrame:
    """The rows as `load_frame` returns a frame: an Arrow table of the blocks' types, to pandas,
    the spine's race_no and horse_no nullable integers as the spine file keeps them."""
    frame = pa.Table.from_pylist(rows, schema=frame_schema()).to_pandas()
    return frame.astype({"race_no": "Int64", "horse_no": "Int64"})


def frame_of(races: Sequence[Race], lag: BoardLag = LAG) -> pd.DataFrame:
    return frame_from_records(frame_records(races, lag))


# ---------------------------------------------------------------------------------------------
# The race's teamnave_odds rows
# ---------------------------------------------------------------------------------------------


def stamp_label(when: datetime) -> str:
    return when.astimezone(TOKYO).strftime("%Y%m%d%H%M")


def tn_rows(race: Race, *, held: bool = False) -> list[dict]:
    """The race's TAN and FUKU rows in `teamnave.tables.SCHEMA`, label snapshots included."""
    out = []

    def row(kind, seq, label, stamp, h, odds, hi, scr) -> dict:
        return {
            "race_id": race.race_id,
            "race_date": race.day,
            "kind": kind,
            "seq": seq,
            "stamp_label": label,
            "stamp_utc": stamp,
            "combination": str(h),
            "odds": odds,
            "odds_hi": hi,
            "scratched": scr,
            "is_holdout_day": held,
        }

    for kind in ("TAN", "FUKU"):
        for seq, snap in enumerate(race.snaps):
            when = race.stamp(snap.offset)
            for h in sorted(snap.win):
                scr = h in snap.scratched
                odds = snap.win[h]
                if kind == "TAN":
                    price, hi = (None, None) if scr else (odds, None)
                else:
                    price, hi = (None, None) if scr or odds is None else place_prices(odds)
                out.append(row(kind, seq, stamp_label(when), when, h, price, hi, scr))
        if race.labels:
            board = sorted(race.on_board() or race.horses)  # no timed snapshot: labels only
            for i, label in enumerate(LABELS):
                for h in board:
                    price = LABEL_WIN + h + i
                    hi = None if kind == "TAN" else price + 0.5
                    out.append(row(kind, len(race.snaps) + i, label, None, h, price, hi, False))
    return out


def tn_frame(race: Race) -> pd.DataFrame:
    """The race's teamnave_odds rows as a DataFrame (the live function's input)."""
    return pa.Table.from_pylist(tn_rows(race), schema=TN_SCHEMA).to_pandas()


# ---------------------------------------------------------------------------------------------
# The world: jravan and teamnave stores under a data dir, built into frame files
# ---------------------------------------------------------------------------------------------


def _write_days(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    """`rows` with one row group per race day, days ascending."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    days = sorted({r["race_date"] for r in rows})
    with pq.ParquetWriter(path, schema, compression="none", use_dictionary=False) as writer:
        for day in days:
            part = table.filter(ds.field("race_date") == pa.scalar(day, pa.date32()))
            writer.write_table(part, row_group_size=part.num_rows)


def finish_order(race: Race) -> list[int]:
    priced = [h for h in race.horses if race.final.get(h) is not None]
    return sorted(priced, key=lambda h: (race.final[h], h))


def jravan_rows(races: Sequence[Race]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {k: [] for k in ("races", "runners", "odds", "votes", "paid")}
    for race in sorted(races, key=lambda r: r.race_id):
        common = {
            "jurisdiction": "jra",
            "race_id": race.race_id,
            "meeting_id": race.meeting,
            "race_date": race.day,
            "venue": race.venue,
            "race_no": race.race_no,
        }
        order = finish_order(race)
        out["races"].append(
            {
                **common,
                "season": str(race.day.year),
                "race_class": race.race_class,
                "surface": race.surface,
                "distance_m": 3000 if race.surface == "jump" else 1600,
                "post_time_local": race.post,
                "field_size": len(order),
                "status": "run",
            }
        )
        for h in race.horses:
            out["runners"].append(
                {
                    **common,
                    "season": str(race.day.year),
                    "horse_id": race.horse_id(h),
                    "horse_no": h,
                    "finish_pos": order.index(h) + 1 if h in order else None,
                    "win_odds": race.final.get(h),
                    "is_scratched": h not in order,
                    "bracket": (h + 1) // 2,
                }
            )
        base = {k: common[k] for k in ("jurisdiction", "race_id", "race_date", "venue", "race_no")}
        for h in order:
            odds = race.final[h]
            lo, hi = place_prices(min(odds, 500.0))
            out["odds"].append(
                {**base, "pool": "WIN", "combination": str(h), "odds": odds, "data_kubun": "4"}
            )
            out["odds"].append(
                {
                    **base,
                    "pool": "PLACE",
                    "combination": str(h),
                    "odds": lo,
                    "odds_hi": hi,
                    "data_kubun": "4",
                }
            )
            out["votes"].append(
                {**base, "pool": "WIN", "combination": str(h), "votes": 1000 * h, "data_kubun": "4"}
            )
        if order:
            out["paid"].append(
                {
                    "jurisdiction": "jra",
                    "race_id": race.race_id,
                    "pool": "WIN",
                    "combination": str(order[0]),
                    "dividend": float(round(race.final[order[0]] * 100)),
                    "is_refund": False,
                }
            )
    return out


def write_jravan(root: Path, races: Sequence[Race]) -> None:
    folder = root / "processed" / "jravan"
    rows = jravan_rows(races)
    _write_days(folder / "races.parquet", rows["races"], arrow_schema("races"))
    _write_days(folder / "runners.parquet", rows["runners"], arrow_schema("runners"))
    _write_days(folder / "final_odds.parquet", rows["odds"], FINAL_ODDS_SCHEMA)
    _write_days(folder / "pool_votes.parquet", rows["votes"], POOL_VOTES_SCHEMA)
    table = pa.Table.from_pylist(rows["paid"], schema=arrow_schema("dividends"))
    pq.write_table(table, folder / "dividends.parquet")


def tn_path(root: Path, kind: str, year: int) -> Path:
    return root / "processed" / "teamnave" / "teamnave_odds" / kind / f"{year}.parquet"


def write_teamnave(root: Path, races: Sequence[Race]) -> None:
    """Each kind and year's file, one row group per race day, as the store builder writes it."""
    rows = [r for race in races for r in tn_rows(race)]
    for kind in ("TAN", "FUKU"):
        mine = [r for r in rows if r["kind"] == kind]
        for year in sorted({r["race_date"].year for r in mine}):
            part = [r for r in mine if r["race_date"].year == year]
            part.sort(key=lambda r: (r["race_date"], r["race_id"]))
            path = tn_path(root, kind, year)
            path.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetWriter(path, TN_SCHEMA) as writer:
                for day in sorted({r["race_date"] for r in part}):
                    table = pa.Table.from_pylist(
                        [r for r in part if r["race_date"] == day], schema=TN_SCHEMA
                    )
                    writer.write_table(table, row_group_size=table.num_rows)


def write_lag(root: Path, lag: BoardLag = LAG) -> None:
    path = root / "reports" / "jravan-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_world(root: Path, races: Sequence[Race], lag: BoardLag = LAG) -> None:
    write_jravan(root, races)
    write_teamnave(root, races)
    write_lag(root, lag)


def build_world(years: Iterable[int]) -> None:
    """The spine, card, y_price, y_result and tn_late blocks of each year (data dir from env)."""
    from horsetrack.countries.japan.frame.build import build_year

    for year in sorted(set(years)):
        build_year(year, blocks=list(WORLD_BLOCKS))


def load_world(years: Iterable[int]) -> pd.DataFrame:
    from horsetrack.countries.japan.frame.load import load_frame

    return load_frame(sorted(set(years)), groups=list(WORLD_GROUPS))


# ---------------------------------------------------------------------------------------------
# #1050's and #1091's out-of-fold T-6 exports (synthetic), the offset the owner named
# ---------------------------------------------------------------------------------------------


def _quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def write_offsets(root: Path, races: Sequence[Race]) -> None:
    """Every flat runner priced on some snapshot, in each #1050 and #1091 variant's export:
    race_id, horse_id, horse_no, fold, train_end, y_hat, ln_q_proj_t6v1 (v2: ln_q_proj_t6v2 and
    half_life), with each module's manifest. train_end is the walk-forward rule's for the
    runner's quarter (the first race day of the quarter here less 7 days, at most the day before
    the quarter)."""
    from horsetrack.countries.japan.models.v0 import nowcast_t6, nowcast_t6_v2

    flat = [r for r in races if r.surface != "jump"]
    first_day: dict[date, date] = {}
    for race in flat:
        q = _quarter_start(race.day)
        first_day[q] = min(first_day.get(q, race.day), race.day)
    rows = []
    for race in sorted(flat, key=lambda r: r.race_id):
        priced = {}
        for snap in race.snaps:
            for h, odds in snap.win.items():
                if odds is not None and h not in snap.scratched:
                    priced[h] = odds  # the latest price the series shows by T-0
        six = pick(race, 6)
        if six is not None:
            priced.update(
                {h: o for h, o in race.snaps[six].win.items() if o is not None}
            )  # the T-6 price where there is one
        if not priced:
            continue
        q = _quarter_start(race.day)
        end = min(first_day[q] - timedelta(days=7), q - timedelta(days=1))
        seed = seed_of(race.race_id)
        y_hat = {h: 0.03 * math.sin(h + seed) for h in priced}
        x = {h: -(math.log(o) + y_hat[h]) for h, o in priced.items()}
        top = max(x.values())
        total = sum(math.exp(v - top) for v in x.values())
        for h in sorted(priced):
            rows.append(
                {
                    "race_id": race.race_id,
                    "horse_id": race.horse_id(h),
                    "horse_no": h,
                    "fold": f"{q.year}-Q{(q.month - 1) // 3 + 1}",
                    "train_end": end,
                    "y_hat": y_hat[h],
                    "ln_q": x[h] - top - math.log(total),
                }
            )
    for module, column, extra in (
        (nowcast_t6, "ln_q_proj_t6v1", False),
        (nowcast_t6_v2, "ln_q_proj_t6v2", True),
    ):
        folder = root / "features" / COUNTRY / module.exports_dir().name
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {
            "family_id": module.FAMILY_ID,
            "ticket": module.TICKET,
            "spec_hash": "synthetic",
            "column": column,
            "variants": {},
        }
        for variant in module.VARIANTS:
            columns = {
                "race_id": pa.array([r["race_id"] for r in rows], pa.string()),
                "horse_id": pa.array([r["horse_id"] for r in rows], pa.string()),
                "horse_no": pa.array([r["horse_no"] for r in rows], pa.int64()),
                "fold": pa.array([r["fold"] for r in rows], pa.string()),
                "train_end": pa.array([r["train_end"] for r in rows], pa.date32()),
                "y_hat": pa.array([r["y_hat"] for r in rows], pa.float64()),
                column: pa.array([r["ln_q"] for r in rows], pa.float64()),
            }
            if extra:
                columns["half_life"] = pa.array([math.nan] * len(rows), pa.float64())
            path = folder / f"{variant}.parquet"
            pq.write_table(pa.table(columns), path)
            manifest["variants"][variant] = {"path": str(path), "rows": len(rows)}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# The holdout stand-in
# ---------------------------------------------------------------------------------------------


def stand_in(monkeypatch: pytest.MonkeyPatch, held: Iterable[date], *modules) -> list[date]:
    """Make exactly `held` the holdout days for the store reader (looked up at call time) and for
    each module in `modules` that imported `is_holdout_day` by name; the days asked are recorded.
    Like the real one, it takes a race day as a `date` (a datetime or Timestamp is a TypeError)."""
    held = frozenset(held)
    asked: list[date] = []

    def is_holdout_day(country: str, day: date) -> bool:
        if not isinstance(day, date) or isinstance(day, datetime):
            raise TypeError(f"day must be a date, got {day!r}")
        asked.append(day)
        return country == COUNTRY and day in held

    monkeypatch.setattr(holdout_module, "is_holdout_day", is_holdout_day)
    for module in modules:
        monkeypatch.setattr(module, "is_holdout_day", is_holdout_day, raising=False)
    return asked


def with_final(race: Race, factor: Mapping[int, float]) -> Race:
    """The race with each final price multiplied by `factor[h]` (1 where absent)."""
    final = {
        h: None if o is None else round(o * factor.get(h, 1.0), 1) for h, o in race.final.items()
    }
    return replace(race, final=final)
