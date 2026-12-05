"""Synthetic frame blocks for the form and speed-figure tests (#1214).

Nothing here calls the code under test; every expected value in the tests is worked out from the
fixtures, by hand or from first principles. Files go where the frame keeps them,
`<data>/processed/japan/frame/<panel>/<block>/<YYYY>.parquet`, in the block's columns and types:

- `Entry` is one runner of a race, `Race` one race of the long block `runs` (any jurisdiction:
  "jra", "nar" or "overseas"), its entries in finish order (a scratched entry has no finish).
  `runs_rows(races)` gives rows of `runs.SCHEMA`: field_size = the entries not scratched,
  running_positions `[corner1, corner1]` (none without a corner), avail_utc 00:00 JST of the day
  after race_date (the horse_runs rule). `write_runs(data, races)` writes them per race year,
  sorted by (horse_id, race_date, race_id) as the block is.
- `field(...)` builds a five-runner race around one test horse; `background(...)` one race a day in
  a cell (six timed runners at a fixed structure), so a speed-figure par exists for the cell.
- `write_card`, `write_runner_extra`, `write_mining`, `write_y_result` write the runners blocks
  `card`, `runner_extra`, `mining_dm`/`mining_tm` and `y_result` from dict rows (a column a row does
  not name is null).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA

TOKYO = ZoneInfo("Asia/Tokyo")
FRAME = Path("processed") / "japan" / "frame"
UTC = pa.timestamp("us", tz="UTC")
S, I64, F64, I8 = pa.string(), pa.int64(), pa.float64(), pa.int8()
KEY_FIELDS = [("race_id", S), ("horse_id", S)]

CARD_SCHEMA = pa.schema(
    [
        *KEY_FIELDS,
        ("race_name", S), ("race_class", S), ("race_class_raw", S), ("weight_type", S),
        ("distance_m", I64), ("surface", S), ("course_config", S), ("rail_setting", S),
        ("prize", I64), ("post_time_local", S), ("season", S), ("field_size", I64),
        ("race_status", S), ("horse_name", S), ("brand_raw", S), ("bracket", I64), ("draw", I64),
        ("sex", S), ("age", I64), ("jockey_key", S), ("jockey_code", S), ("jockey_name", S),
        ("trainer_key", S), ("trainer_code", S), ("trainer_name", S), ("actual_wt_kg", F64),
        ("actual_wt_lb", I64), ("rating", I64), ("gear_raw", S), ("is_scratched", pa.bool_()),
        ("card_avail_utc", UTC), ("has_card", I8),
    ]
)  # fmt: skip
_EXTRA = (
    "horse_mark_code", "breed_code", "coat_color_code", "trainer_region_code", "trainer_code",
    "trainer_name", "owner_code", "owner_name", "silks", "prev_carried_kg", "blinkers_code",
    "jockey_code", "jockey_name", "prev_jockey_code", "prev_jockey_name", "apprentice_code",
    "prev_apprentice_code",
)  # fmt: skip
RUNNER_EXTRA_SCHEMA = pa.schema(
    [
        *KEY_FIELDS,
        *((f"runner_extra_{c}", F64 if c == "prev_carried_kg" else S) for c in _EXTRA),
        ("runner_extra_avail_utc", UTC),
        ("has_runner_extra", I8),
    ]
)
Y_RESULT_SCHEMA = pa.schema(
    [
        *KEY_FIELDS,
        ("y_finish_pos", I64), ("y_placing_raw", S), ("y_placing_code", S),
        ("y_dead_heat", pa.bool_()), ("y_lbw_raw", S), ("y_lbw_lengths", F64),
        ("y_running_positions", pa.list_(pa.int32())), ("y_finish_time_s", F64),
        ("y_last_3f_s", F64), ("y_win_odds", F64), ("y_win_fav_rank", I64),
        ("y_race_finish_time_s", F64), ("y_split_times_s", pa.list_(F64)),
        ("y_result_published_utc", UTC), ("y_has_result", I8),
    ]
)  # fmt: skip


def mining_schema(kind: str) -> pa.Schema:
    p = f"mining_{kind}_"
    return pa.schema(
        [
            *KEY_FIELDS,
            (p + "value", F64),
            (p + "error_plus_s", F64),
            (p + "error_minus_s", F64),
            (p + "rank", I64),
            (p + "avail_utc", UTC),
            (f"has_mining_{kind}", I8),
        ]
    )


def jst(day: date, hhmm: str = "00:00") -> datetime:
    """`hhmm` on the JST wall clock of `day`, in UTC."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    return datetime.combine(day, time(hh, mm), TOKYO).astimezone(timezone.utc)


def known_from(day: date) -> datetime:
    """00:00 JST of the day after `day`: when a run of `day` becomes known."""
    return jst(day + timedelta(days=1))


@dataclass(frozen=True)
class Entry:
    """A runner; `rx` = (blinkers_code, apprentice_code) of its runner_extra row (None: no row)."""

    horse_id: str
    time: float | None = None
    l3f: float | None = None
    corner1: int | None = None
    lbw: float | None = None
    odds: float | None = None
    fav: int | None = None
    jockey: str | None = None
    trainer: str | None = None
    wt: float | None = None
    scratched: bool = False
    rx: tuple[str, str] | None = None


@dataclass(frozen=True)
class Race:
    day: date
    jurisdiction: str
    venue: str
    race_no: int
    surface: str
    distance: int
    race_class: str | None
    entries: tuple[Entry, ...]  # in finish order; scratched entries have no finish
    going: str = "GOOD"

    @property
    def race_id(self) -> str:
        return f"{self.jurisdiction}:{self.day.isoformat()}:{self.venue}:{self.race_no:02d}"


def runs_rows(races: Iterable[Race]) -> list[dict]:
    rows = []
    for race in races:
        starters = [e for e in race.entries if not e.scratched]
        place = 0
        for number, e in enumerate(race.entries, start=1):
            if not e.scratched:
                place += 1
            rows.append(
                {
                    "horse_id": e.horse_id,
                    "race_id": race.race_id,
                    "race_date": race.day,
                    "jurisdiction": race.jurisdiction,
                    "venue": race.venue,
                    "race_no": race.race_no,
                    "distance_m": race.distance,
                    "surface": race.surface,
                    "going": race.going,
                    "race_class": race.race_class,
                    "field_size": len(starters),
                    "horse_no": number,
                    "jockey_code": e.jockey,
                    "trainer_code": e.trainer,
                    "actual_wt_kg": e.wt,
                    "is_scratched": e.scratched,
                    "finish_pos": None if e.scratched or e.time is None else place,
                    "lbw_lengths": None if e.scratched else e.lbw,
                    "running_positions": None if e.corner1 is None else [e.corner1, e.corner1],
                    "finish_time_s": None if e.scratched else e.time,
                    "last_3f_s": None if e.scratched else e.l3f,
                    "win_odds": e.odds,
                    "win_fav_rank": e.fav,
                    "avail_utc": known_from(race.day),
                }
            )
    return rows


def table(rows: Sequence[dict], schema: pa.Schema) -> pa.Table:
    columns = {f.name: pa.array([r.get(f.name) for r in rows], type=f.type) for f in schema}
    return pa.table(columns, schema=schema)


def runs_frame(races: Iterable[Race]) -> pd.DataFrame:
    """The races' runs as the block's reader gives them (pandas from the arrow table)."""
    return table(runs_rows(races), RUNS_SCHEMA).to_pandas()


def frame_path(data: Path, *parts: str) -> Path:
    return data / FRAME / Path(*parts)


def _write(path: Path, rows: Sequence[dict], schema: pa.Schema) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table(rows, schema), path)
    return path


def write_runs(data: Path, races: Iterable[Race], years: Iterable[int] = ()) -> list[Path]:
    """The runs files of the races' years (and of `years`, empty when no race falls in one)."""
    rows = runs_rows(races)
    out = []
    for year in sorted({r["race_date"].year for r in rows} | set(years)):
        mine = sorted(
            (r for r in rows if r["race_date"].year == year),
            key=lambda r: (r["horse_id"], r["race_date"], r["race_id"]),
        )
        out.append(_write(frame_path(data, "long", "runs", f"{year}.parquet"), mine, RUNS_SCHEMA))
    return out


def _by_year(rows: Sequence[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in rows:
        out.setdefault(int(r["race_id"].split(":")[1][:4]), []).append(r)
    return out


def write_runners_block(data: Path, block: str, rows: Sequence[dict], schema: pa.Schema) -> None:
    for year, mine in _by_year(rows).items():
        _write(frame_path(data, "runners", block, f"{year}.parquet"), mine, schema)


def write_card(data: Path, rows: Sequence[dict]) -> None:
    write_runners_block(data, "card", rows, CARD_SCHEMA)


def write_runner_extra(data: Path, rows: Sequence[dict]) -> None:
    write_runners_block(data, "runner_extra", rows, RUNNER_EXTRA_SCHEMA)


def write_mining(data: Path, kind: str, rows: Sequence[dict]) -> None:
    write_runners_block(data, f"mining_{kind}", rows, mining_schema(kind))


def write_y_result(data: Path, rows: Sequence[dict]) -> None:
    write_runners_block(data, "y_result", rows, Y_RESULT_SCHEMA)


def runner_extra_row(race_id: str, horse_id: str, blinkers: str, apprentice: str) -> dict:
    day = date.fromisoformat(race_id.split(":")[1])
    return {
        "race_id": race_id,
        "horse_id": horse_id,
        "runner_extra_blinkers_code": blinkers,
        "runner_extra_apprentice_code": apprentice,
        "runner_extra_avail_utc": jst(day),
        "has_runner_extra": 1,
    }


def past_runner_extra(races: Iterable[Race]) -> list[dict]:
    """The runner_extra rows of the JRA entries that carry one (`Entry.rx`)."""
    return [
        runner_extra_row(race.race_id, e.horse_id, *e.rx)
        for race in races
        if race.jurisdiction == "jra"
        for e in race.entries
        if e.rx is not None
    ]


def mining_row(
    kind: str, race_id: str, horse_id: str, found: tuple[float, int, datetime] | None
) -> dict:
    """A runner's mining row: (value, rank, created) or None (no row: has 0, all null)."""
    p = f"mining_{kind}_"
    row = {"race_id": race_id, "horse_id": horse_id, f"has_mining_{kind}": 0}
    if found is not None:
        value, rank, created = found
        row.update({p + "value": value, p + "rank": rank, p + "avail_utc": created})
        row[f"has_mining_{kind}"] = 1
    return row


def field(
    day: date,
    jurisdiction: str,
    venue: str,
    race_no: int,
    surface: str,
    distance: int,
    race_class: str | None,
    times: Sequence[float],
    me: Entry,
    slot: int,
    *,
    seq: int,
    l3f: Sequence[float] | None = None,
    corners: Sequence[int] | None = None,
) -> Race:
    """A five-runner race, `times` in finish order, `me` at `slot` (its time `times[slot]`).

    JRA races carry last-3F (`l3f` per slot, default 34.0 + 0.2 * slot, so the rank is the slot's),
    first-corner positions (`corners` per slot; default: `me.corner1` for `me`, the other positions
    in slot order for the fillers), win odds and favourite ranks (the fillers take the ranks `me`
    does not, in slot order, odds 2.0 x rank). NAR and overseas races carry none of the three.
    Beaten lengths: `me.lbw` when given, else 0.5 x slot; fillers 0.5 x slot.
    Filler horse ids: `1998<seq:04d><slot:02d>`.
    """
    jra = jurisdiction == "jra"
    n = len(times)
    if jra and l3f is None:
        l3f = [34.0 + 0.2 * s for s in range(n)]
    if jra and corners is None:
        mine = me.corner1 if me.corner1 is not None else slot + 1
        rest = iter(p for p in range(1, n + 1) if p != mine)
        corners = [mine if s == slot else next(rest) for s in range(n)]
    favs = None
    if jra:
        mine_fav = me.fav if me.fav is not None else slot + 1
        rest_fav = iter(r for r in range(1, n + 1) if r != mine_fav)
        favs = [mine_fav if s == slot else next(rest_fav) for s in range(n)]
    entries = []
    for s in range(n):
        common = {
            "time": times[s],
            "l3f": l3f[s] if jra else None,
            "corner1": corners[s] if jra else None,
        }
        if s == slot:
            entries.append(
                Entry(
                    me.horse_id,
                    lbw=me.lbw if me.lbw is not None else 0.5 * s,
                    odds=me.odds if jra else None,
                    fav=favs[s] if jra else None,
                    jockey=me.jockey,
                    trainer=me.trainer,
                    wt=me.wt,
                    rx=me.rx if jra else None,
                    **common,
                )
            )
        else:
            entries.append(
                Entry(
                    f"1998{seq:04d}{s:02d}",
                    lbw=0.5 * s,
                    odds=2.0 * favs[s] if jra else None,
                    fav=favs[s] if jra else None,
                    jockey=f"0{seq % 9 + 1}9{s:02d}",
                    trainer=f"0{seq % 9 + 1}8{s:02d}",
                    wt=55.0,
                    **common,
                )
            )
    return Race(day, jurisdiction, venue, race_no, surface, distance, race_class, tuple(entries))


def background(
    cell: tuple[str, str, str, int, float, float | None],
    start: date,
    end: date,
    *,
    tag: int,
    race_no: int = 12,
) -> list[Race]:
    """One race a day from `start` to `end` in `cell` = (jurisdiction, venue, surface, distance,
    winner's time, winner's last-3F or None): six runners at time + 0.3 x place (as many as the
    speed-figure tests assume clear a par's minimum weight); horse ids `1997<tag>0000<place>`."""
    jurisdiction, venue, surface, distance, base, l3f = cell
    jra = jurisdiction == "jra"
    out = []
    day = start
    while day <= end:
        entries = tuple(
            Entry(
                f"1997{tag:01d}0000{k:01d}",
                time=round(base + 0.3 * k, 6),
                l3f=None if l3f is None else round(l3f + 0.2 * k, 6),
                corner1=k + 1 if jra else None,
                lbw=1.0 * k,
                odds=2.0 + 2 * k if jra else None,
                fav=k + 1 if jra else None,
                wt=55.0,
            )
            for k in range(6)
        )
        out.append(
            Race(
                day, jurisdiction, venue, race_no, surface, distance, "C1" if jra else None, entries
            )
        )
        day += timedelta(days=1)
    return out
