"""Synthetic Team-Nave races for tests/test_nowcast_tn.py (#1135): board series, frames built by
hand in the shape `frame.load.load_frame` returns, `teamnave_odds` long rows, and a world written
to a data dir and built into real frame files by the registered (rule 2, #1147) blocks.

Nothing here imports `horsetrack.countries.japan.models.v0.nowcast_tn` (the module under test).
Every price is made up (D21). A race is a list of timed Win snapshots, oldest first, each at an
offset in minutes before the post; a snapshot's stamp is post - offset floored to the minute (a
Team-Nave stamp label is minute-resolution), so two snapshots in one minute are two polls of one
board. The Place board is derived from the Win board on the same snapshots.

- `frame_of(races, lag)`: the frame rows of the races as `load_frame` gives them (spine, the card's
  race_class and surface, y_price's y_final_win_odds, and the twelve `tn_late_t<k>` blocks with
  rule 2's fifteen columns), the blocks worked out here by #1147's published rule 2 (per board
  stamp the last poll's prices; the latest priced board stamped at or before post - k; `prev_*`
  the latest priced board stamped at or before its stamp less a minute; the distinct priced
  boards stamped in (post - k - 10 min, post - k]; availabilities stamp + lag_s). These frames are
  inputs: the expected features are derived from their columns, never from this rule.
- `tn_rows(race)`: the race's `teamnave_odds` rows (Win TAN and Place FUKU, `PRE-LAST-ODDS` and
  `LAST-ODDS` label snapshots with a null stamp and wild prices) in `teamnave.tables.SCHEMA`.
- `write_world(root, races, lag=...)` and `build_world(years)`: the jravan store (races, runners,
  final_odds, pool_votes, dividends), the `teamnave_odds` store and Team-Nave's lag file
  (`reports/teamnave-board-lag.json`, read by `teamnave.parity.load_lag()`) under `root`, then
  `build_year` of the spine, card, y_price, y_result and tn_late blocks.
- `offsets_frame(races, ...)` and `write_offsets(root, races, ...)`: #1091's out-of-fold T-6
  export (`ln_q_proj_t6v2`, every variant's values different) for the races' flat runners.
- `write_stack(root, races, ...)`: the incumbent stack's out-of-fold T-6 member export
  (`features/japan/members/stack_c4_v2-t6.parquet`) with a made-up p per runner.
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
from horsetrack.countries.japan.jravan.odds import FINAL_ODDS_SCHEMA
from horsetrack.countries.japan.jravan.votes import POOL_VOTES_SCHEMA
from horsetrack.countries.japan.teamnave.parity import TeamNaveLag
from horsetrack.countries.japan.teamnave.tables import SCHEMA as TN_SCHEMA

COUNTRY = "japan"
TOKYO = ZoneInfo("Asia/Tokyo")
UTC = timezone.utc
TN_KS = (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)  # #1130's blocks, restated
TN_NAMES = tuple(f"tn_late_t{k}" for k in TN_KS)
WINDOW_MIN = 10  # #1130's n_snapshots_10m window
SUFFIX_TYPES = {  # rule 2's columns of tn_late_t<k> (#1147), restated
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
    "win_avail_utc": pa.timestamp("us", tz="UTC"),
    "place_stamp_utc": pa.timestamp("us", tz="UTC"),
    "place_age_s": pa.float64(),
    "place_avail_utc": pa.timestamp("us", tz="UTC"),
}
LABELS = ("PRE-LAST-ODDS", "LAST-ODDS")
LABEL_WIN = 900.0  # + horse_no: a label snapshot's price, never on a board
LAG = TeamNaveLag(lag_s=45.0, adverse_lag_s=70.0)  # made up
WORLD_BLOCKS = ("spine", "card", "y_price", "y_result", *TN_NAMES)
WORLD_GROUPS = ("card", "y_price", "y_result", *TN_NAMES)
OFFSET_COLUMN = "ln_q_proj_t6v2"
STACK_NAME = "stack_c4_v2-t6"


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
        """The snapshot's stamp: post - offset, floored to the minute (a Team-Nave stamp label)."""
        exact = self.post_utc - timedelta(minutes=offset)
        return exact.replace(second=0, microsecond=0)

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


def with_final(race: Race, factor: Mapping[int, float]) -> Race:
    """The race with each final price multiplied by `factor[h]` (1 where absent)."""
    final = {
        h: None if o is None else round(o * factor.get(h, 1.0), 1) for h, o in race.final.items()
    }
    return replace(race, final=final)


def with_late_prices(race: Race, before: float, factor: Mapping[int, float]) -> Race:
    """The race with every Win price on the snapshots at offset < `before` multiplied by
    `factor[h]` (1 where absent), rounded to 0.1 and at least 1.1."""
    snaps = []
    for snap in race.snaps:
        if snap.offset >= before:
            snaps.append(snap)
            continue
        win = {
            h: None if o is None else round(max(1.1, o * factor.get(h, 1.0)), 1)
            for h, o in snap.win.items()
        }
        snaps.append(replace(snap, win=win))
    return replace(race, snaps=tuple(snaps))


def with_board_at(race: Race, offset: float, factor: Mapping[int, float]) -> Race:
    """The race with one more snapshot at `offset` minutes before the post, on a stamp no snapshot
    has yet: the next older snapshot's runners and scratches, each Win price times `factor[h]` (1
    where absent), rounded to 0.1 and at least 1.1."""
    older = [s for s in race.snaps if s.offset > offset]
    assert older, (race.race_id, "no older snapshot")
    assert all(race.stamp(s.offset) != race.stamp(offset) for s in race.snaps), race.race_id
    base = older[-1]
    win = {
        h: None if o is None else round(max(1.1, o * factor.get(h, 1.0)), 1)
        for h, o in base.win.items()
    }
    snaps = sorted([*race.snaps, Snapshot(float(offset), win, base.scratched)],
                   key=lambda s: -s.offset)  # fmt: skip
    return replace(race, snaps=tuple(snaps))


# ---------------------------------------------------------------------------------------------
# Rule 2's blocks worked out from the snapshots (hand frames only)
# ---------------------------------------------------------------------------------------------


def boards(race: Race) -> list[tuple[datetime, Snapshot]]:
    """The race's boards, oldest first: per stamp (the minute) its last poll; only boards with a
    price (a runner priced and not scratched)."""
    by_stamp: dict[datetime, Snapshot] = {}
    for snap in race.snaps:  # oldest first: a later poll of a stamp replaces the earlier
        by_stamp[race.stamp(snap.offset)] = snap
    priced = []
    for when in sorted(by_stamp):
        snap = by_stamp[when]
        if any(o is not None and h not in snap.scratched for h, o in snap.win.items()):
            priced.append((when, snap))
    return priced


def latest(race: Race, cutoff: datetime) -> tuple[datetime, Snapshot] | None:
    """The latest priced board stamped at or before `cutoff` (None without one)."""
    found = [b for b in boards(race) if b[0] <= cutoff]
    return found[-1] if found else None


def block_values(race: Race, h: int, k: int, lag: TeamNaveLag = LAG) -> dict | None:
    """Runner h's tn_late_t<k> values (None: has_ 0, every value null)."""
    cutoff = race.post_utc - timedelta(minutes=k)
    picked = latest(race, cutoff)
    if picked is None or h not in picked[1].win:
        return None
    when, snap = picked
    scratched = h in snap.scratched
    odds = snap.win[h]
    prev = latest(race, when - timedelta(minutes=1))
    prev_odds = None
    if prev is not None and h in prev[1].win and h not in prev[1].scratched:
        prev_odds = prev[1].win[h]
    lo_hi = (None, None) if odds is None or scratched else place_prices(odds)
    window = [b for b in boards(race) if cutoff - timedelta(minutes=WINDOW_MIN) < b[0] <= cutoff]
    shift = timedelta(seconds=lag.lag_s)
    age = (cutoff - when).total_seconds()
    return {
        "stamp_utc": when,
        "age_s": age,
        "win_odds": None if scratched else odds,
        "place_lo": lo_hi[0],
        "place_hi": lo_hi[1],
        "scratched": scratched,
        "prev_stamp_utc": None if prev is None else prev[0],
        "prev_win_odds": prev_odds,
        "n_snapshots_10m": len(window),
        "post_close": when + shift >= race.post_utc,
        "avail_utc": when + shift,
        "win_avail_utc": when + shift,
        "place_stamp_utc": when,
        "place_age_s": age,
        "place_avail_utc": when + shift,
    }


def frame_records(races: Sequence[Race], lag: TeamNaveLag = LAG) -> list[dict]:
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


def frame_of(races: Sequence[Race], lag: TeamNaveLag = LAG) -> pd.DataFrame:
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


def win_dividend(race: Race) -> float | None:
    """The winner's Win dividend per 100 yen (the world's dividends row)."""
    order = finish_order(race)
    return float(round(race.final[order[0]] * 100)) if order else None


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
                    "dividend": win_dividend(race),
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


def write_tn_lag(root: Path, lag: TeamNaveLag = LAG) -> None:
    """Team-Nave's calibrated lag file (#1147), where `teamnave.parity.load_lag()` reads it."""
    path = root / "reports" / "teamnave-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "adverse_lag_s": lag.adverse_lag_s, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_world(root: Path, races: Sequence[Race], lag: TeamNaveLag = LAG) -> None:
    write_jravan(root, races)
    write_teamnave(root, races)
    write_tn_lag(root, lag)


def build_world(years: Iterable[int], blocks: Sequence[str] = WORLD_BLOCKS) -> None:
    """The named blocks of each year (data dir from env)."""
    from horsetrack.countries.japan.frame.build import build_year

    for year in sorted(set(years)):
        build_year(year, blocks=list(blocks))


def load_world(years: Iterable[int]) -> pd.DataFrame:
    from horsetrack.countries.japan.frame.load import load_frame

    return load_frame(sorted(set(years)), groups=list(WORLD_GROUPS))


# ---------------------------------------------------------------------------------------------
# #1091's out-of-fold T-6 export (the offset) and the stack's T-6 member export (the policy's p)
# ---------------------------------------------------------------------------------------------


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def quarter_label(day: date) -> str:
    q = quarter_start(day)
    return f"{q.year}-Q{(q.month - 1) // 3 + 1}"


def train_end_of(races: Sequence[Race], day: date) -> date:
    """A walk-forward train_end for `day`'s quarter: the quarter's first race day among `races`
    less 7 days, at most the day before the quarter."""
    q = quarter_start(day)
    first = min(r.day for r in races if quarter_start(r.day) == q)
    return min(first - timedelta(days=7), q - timedelta(days=1))


def _priced_somewhere(race: Race) -> dict[int, float]:
    """Each runner priced on some snapshot: its T-6 board price where it has one, else the
    latest price the series shows."""
    priced: dict[int, float] = {}
    for snap in race.snaps:
        for h, odds in snap.win.items():
            if odds is not None and h not in snap.scratched:
                priced[h] = odds
    six = latest(race, race.post_utc - timedelta(minutes=6))
    if six is not None:
        priced.update({h: o for h, o in six[1].win.items() if o is not None})
    return priced


def offsets_frame(
    races: Sequence[Race],
    variant_index: int = 1,
    *,
    skip: Iterable[tuple[str, int]] = (),
    in_sample: Iterable[str] = (),
    flat_only: bool = True,
) -> pd.DataFrame:
    """#1091's export rows for the races' runners priced on some snapshot (flat races only unless
    `flat_only` is False): race_id, horse_id, horse_no, fold, train_end, y_hat, ln_q_proj_t6v2,
    half_life. Each variant index gives other values. `skip`: (race_id, horse_no) left out;
    `in_sample`: race_ids whose rows carry train_end = the race day (in-sample)."""
    skip, in_sample = set(skip), set(in_sample)
    rows = []
    for race in sorted(races, key=lambda r: r.race_id):
        if flat_only and race.surface == "jump":
            continue
        priced = _priced_somewhere(race)
        if not priced:
            continue
        seed = seed_of(race.race_id)
        y_hat = {h: 0.03 * math.sin(h + seed) + 0.04 * variant_index * math.cos(h) for h in priced}
        x = {h: -(math.log(o) + y_hat[h]) for h, o in priced.items()}
        top = max(x.values())
        total = sum(math.exp(v - top) for v in x.values())
        end = race.day if race.race_id in in_sample else train_end_of(races, race.day)
        for h in sorted(priced):
            if (race.race_id, h) in skip:
                continue
            rows.append(
                {
                    "race_id": race.race_id,
                    "horse_id": race.horse_id(h),
                    "horse_no": h,
                    "fold": quarter_label(race.day),
                    "train_end": end,
                    "y_hat": y_hat[h],
                    OFFSET_COLUMN: x[h] - top - math.log(total),
                    "half_life": math.nan,
                }
            )
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("horse_id", pa.string()),
            ("horse_no", pa.int64()),
            ("fold", pa.string()),
            ("train_end", pa.date32()),
            ("y_hat", pa.float64()),
            (OFFSET_COLUMN, pa.float64()),
            ("half_life", pa.float64()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema).to_pandas()


def offsets_dir(root: Path) -> Path:
    return root / "features" / COUNTRY / "nowcast_t6_v2"


def write_offsets(
    root: Path, races: Sequence[Race], *, skip: Iterable[tuple[str, int]] = ()
) -> dict[str, pd.DataFrame]:
    """Every #1091 variant's export (`nowcast_t6_v2.VARIANTS`, each with its own values) and the
    manifest, under the data dir; variant -> its rows."""
    from horsetrack.countries.japan.models.v0 import nowcast_t6_v2

    folder = offsets_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "family_id": nowcast_t6_v2.FAMILY_ID,
        "ticket": nowcast_t6_v2.TICKET,
        "spec_hash": "synthetic",
        "column": OFFSET_COLUMN,
        "variants": {},
    }
    out = {}
    skip = tuple(skip)
    for i, variant in enumerate(nowcast_t6_v2.VARIANTS):
        frame = offsets_frame(races, i + 1, skip=skip)
        path = folder / f"{variant}.parquet"
        table = pa.Table.from_pandas(frame, preserve_index=False)
        pq.write_table(table, path)
        manifest["variants"][variant] = {"path": str(path), "rows": len(frame)}
        out[variant] = frame
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def stack_path(root: Path) -> Path:
    return root / "features" / COUNTRY / "members" / f"{STACK_NAME}.parquet"


def stack_ratio(race: Race, h: int) -> float:
    """p x (the runner's T-6 price, else its final) of the made-up stack p: in [0.75, 1.65]."""
    return 0.75 + 0.9 * (((h * 37 + seed_of(race.race_id) * 11) % 97) / 96.0)


def stack_frame(
    races: Sequence[Race],
    *,
    busy: Iterable[date] = (),
    in_sample: Iterable[str] = (),
) -> pd.DataFrame:
    """The stack's T-6 member rows: each flat runner with a final price, p = ratio / its T-6
    Team-Nave price (else its final), the ratio `stack_ratio`'s, or 1.6 on a `busy` day;
    member_fold its quarter, member_train_end that quarter's train_end (the race day for a race
    in `in_sample`)."""
    busy, in_sample = set(busy), set(in_sample)
    rows = []
    for race in sorted(races, key=lambda r: r.race_id):
        if race.surface == "jump":
            continue
        six = latest(race, race.post_utc - timedelta(minutes=6))
        for h in race.horses:
            final = race.final.get(h)
            if final is None:
                continue
            ref = six[1].win.get(h) if six is not None else None
            ref = final if ref is None else ref
            ratio = 1.6 if race.day in busy else stack_ratio(race, h)
            p = min(0.97, ratio / ref)
            end = race.day if race.race_id in in_sample else train_end_of(races, race.day)
            rows.append(
                {
                    "race_id": race.race_id,
                    "horse_id": race.horse_id(h),
                    "horse_no": h,
                    "member": STACK_NAME,
                    "p": p,
                    "logp": math.log(p),
                    "member_fold": quarter_label(race.day),
                    "member_train_end": end,
                }
            )
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("horse_id", pa.string()),
            ("horse_no", pa.int64()),
            ("member", pa.string()),
            ("p", pa.float64()),
            ("logp", pa.float64()),
            ("member_fold", pa.string()),
            ("member_train_end", pa.date32()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema).to_pandas()


def write_stack(root: Path, frame: pd.DataFrame) -> None:
    path = stack_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)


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
