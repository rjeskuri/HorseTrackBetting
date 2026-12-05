"""Ticket #1197: the frame block `jv_workouts`, each runner's last JRA-VAN workouts known before
its race, as raw facts, with counts over 14 and 28 days.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds a `runners` block `jv_workouts` (module
  `frame/blocks/workouts.py`), rule `avail`, sources `("jravan",)`, first year at or before
  2003, holding exactly the spine's rows. It reads `processed/jravan/workouts.parquet` (the
  #229 table: `race_date` is the workout date) through the store reader, so a workout on a
  holdout day is never read, not one byte of its row group.
- A workout counts for a runner when its publication, (workout_date + 1 day) 00:00 Asia/Tokyo
  (`handicap.workouts_jravan.published_at`, owner decision on #229), is at or before 00:00
  Asia/Tokyo of the race date: a workout on the day before the race counts, one on race day or
  later never does. The history reaches back before the build year (a January race sees
  December, a horse back from a layoff its workout of the previous spring) and before
  FRAME_START (the frame's first race sees its late-September workout).
- Of the counting workouts of the runner's horse, newest first by (workout_date, workout_time),
  slots k = 1, 2, 3 each hold `jv_workouts_<k>_date` (date32, workout_date), `_days_before`
  (int64, race_date - workout_date in days), `_time` (string, workout_time), `_centre`,
  `_course` (string), `_furlongs` (int64), `_split_first_s`, `_split_mid_s`,
  `_final_furlong_s` (float64), all carried as stored (a null stays null); a slot past the
  horse's counting workouts is all null. `effort` and `partner` (empty in every year) are not
  carried.
- `jv_workouts_n_14d`, `jv_workouts_n_28d` (int64) count the counting workouts with
  1 <= days_before <= 14 and 1 <= days_before <= 28 (both ends inclusive), 0 when none.
- `has_workouts` (int8) is 1 when the horse has a counting workout, else 0 with every slot
  column null and both counts 0. The flag is named as the ticket names it, not
  `has_jv_workouts`: frame check requires every feature of `has_<block>` 0 rows to be null,
  which the ticket's "counts 0 when none" would break.
- `jv_workouts_avail_utc` (timestamp[us, UTC]) is 00:00 Asia/Tokyo of race_date on every row
  (the latest publication a counting workout can have), so the counts, 0 included, are known at
  any decision time on race day.
- The dictionary (`Block.columns()`) is exactly the file's columns, in its order, with the dtype
  written, keys first; each slot column names its `jravan/workouts.<column>` source.
- frame check passes on the built files; frame.md, golden.md's module index and the committed
  data dictionary (docs/specs/frame-dictionary.md) document the block.

All data is synthetic, written under tmp_path (HORSETRACK_DATA_DIR points there, no JRDB file in
it). Expected values are worked out from the workout list with zoneinfo, never by the code under
test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.check import check_frame
from horsetrack.countries.japan.frame.dictionary import dictionary
from horsetrack.countries.japan.frame.spec import FRAME_START, block_file, frame_dir

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

REPO = Path(__file__).resolve().parents[4]
KEYS = ("race_id", "horse_id")
BLOCK, FLAG, AVAIL = "jv_workouts", "has_workouts", "jv_workouts_avail_utc"
N14, N28 = "jv_workouts_n_14d", "jv_workouts_n_28d"
K = 3
UTC = timezone.utc
TOKYO = ZoneInfo("Asia/Tokyo")
# slot field -> (stored column, dtype)
FIELDS = {
    "date": ("workout_date", "date32"),
    "days_before": (None, "int64"),
    "time": ("workout_time", "string"),
    "centre": ("centre", "string"),
    "course": ("course", "string"),
    "furlongs": ("furlongs", "int64"),
    "split_first_s": ("split_first_s", "float64"),
    "split_mid_s": ("split_mid_s", "float64"),
    "final_furlong_s": ("final_furlong_s", "float64"),
}
SLOT_COLUMNS = tuple(f"jv_workouts_{k}_{f}" for k in range(1, K + 1) for f in FIELDS)
BLOCK_COLUMNS = (*SLOT_COLUMNS, N14, N28, AVAIL, FLAG)
# #1206: coverage per centre and course, and the reason a runner has no counting workout
CENTRES, COURSES = ("miho", "ritto"), ("hill", "wood")
COVERED = tuple(f"jv_workouts_covered_{c}_{k}" for c in CENTRES for k in COURSES)
MISSING = "jv_workouts_missing"
COVERAGE_COLUMNS = (*COVERED, MISSING)
REASONS = ("no_horse_id", "not_covered", "before_window", "no_workout")

# The #229 table's schema, restated (handicap.workouts_jravan.STORED_SCHEMA).
WORKOUTS_SCHEMA = pa.schema(
    [
        ("horse_id", pa.string()),
        ("race_date", pa.date32()),
        ("workout_date", pa.date32()),
        ("workout_time", pa.string()),
        ("centre", pa.string()),
        ("course", pa.string()),
        ("furlongs", pa.int64()),
        ("split_first_s", pa.float64()),
        ("split_mid_s", pa.float64()),
        ("final_furlong_s", pa.float64()),
        ("effort", pa.string()),
        ("partner", pa.string()),
    ]
)

# HA the leakage horse (workouts on every side of its race, a held day, the count boundaries; it
# runs again in 2021); HB two races, one in January reading December; HC no workout ever; HD one
# workout with a null split; HE back from a layoff of ~300 days; HF only a workout after its
# race; HG the frame's first race day, its workouts before FRAME_START; HX works, never runs.
HA, HB, HC, HD = "2016100001", "2016100002", "2016100003", "2016100004"
HE, HF, HG, HX = "2016100005", "2016100006", "2001100007", "2016100099"
HELD = frozenset({date(2020, 6, 7)})  # a workout day made a holdout day
PAD_DAY = date(2021, 12, 28)  # long rows at the end of the file, past the footer's tail read


@dataclass(frozen=True)
class Workout:
    horse_id: str | None
    day: date
    time: str
    centre: str
    course: str
    furlongs: int | None
    first: float | None
    mid: float | None
    final: float | None


W = Workout
WORKOUTS = (
    # HA around its race of 2020-06-14 (D), and its race of 2021-03-06
    W(HA, date(2020, 5, 16), "06:00", "miho", "hill", 4, 54.1, 39.0, 12.9),  # D-29: neither
    W(HA, date(2020, 5, 17), "06:10", "miho", "wood", 6, 84.2, 38.5, 12.1),  # D-28: 28d
    W(HA, date(2020, 5, 30), "06:20", "ritto", "hill", 4, 53.3, 38.8, 12.6),  # D-15: 28d
    W(HA, date(2020, 5, 31), "06:30", "ritto", "wood", 5, 68.0, 38.1, 11.9),  # D-14: both
    W(HA, date(2020, 6, 7), "07:00", "miho", "hill", 4, 52.0, 37.7, 12.2),  # held: never
    W(HA, date(2020, 6, 10), "06:30", "miho", "wood", 6, 83.5, 38.9, 12.4),  # D-4: slot 3
    W(HA, date(2020, 6, 10), "08:15", "miho", "hill", 4, 51.8, 37.5, 12.0),  # D-4: slot 2
    W(HA, date(2020, 6, 13), "07:10", "other", "hill", 4, 55.5, 40.2, 13.1),  # D-1: slot 1
    W(HA, date(2020, 6, 14), "06:00", "miho", "wood", 5, 66.6, 37.9, 11.8),  # race day
    W(HA, date(2020, 6, 15), "06:40", "miho", "hill", 4, 50.9, 36.8, 12.3),  # D+1
    W(HA, date(2021, 2, 20), "07:30", "ritto", "wood", 6, 82.0, 37.0, 11.7),
    W(HA, date(2021, 3, 6), "06:05", "ritto", "hill", 4, 52.5, 38.0, 12.5),  # race day
    # HB: 2020-06-14 and 2021-01-05
    W(HB, date(2020, 6, 1), "06:00", "ritto", "hill", 4, 53.9, 39.1, 12.8),
    W(HB, date(2020, 6, 11), "06:45", "ritto", "wood", 6, 85.0, 39.5, 12.7),
    W(HB, date(2020, 6, 11), "06:15", "ritto", "hill", 4, 52.2, 38.2, 12.4),
    W(HB, date(2020, 12, 20), "06:50", "ritto", "hill", 4, 53.0, 38.6, 12.5),
    W(HB, date(2020, 12, 29), "07:05", "ritto", "wood", 5, 67.2, 38.0, 12.0),
    W(HB, date(2021, 1, 4), "06:35", "ritto", "hill", 4, 51.5, 37.4, 12.1),
    W(HB, date(2021, 1, 5), "06:00", "ritto", "hill", 4, 50.0, 36.0, 11.5),  # race day
    W(HD, date(2020, 12, 30), "08:00", "miho", "wood", 6, 86.1, None, 12.6),
    W(HE, date(2020, 5, 10), "06:00", "other", "wood", 5, 70.3, 40.0, 13.4),
    W(HF, date(2021, 1, 6), "06:00", "miho", "hill", 4, 52.8, 38.4, 12.6),  # after its race
    W(HG, date(2003, 9, 28), "06:00", "miho", "hill", 4, 56.0, 40.5, 13.2),  # before FRAME_START
    W(HG, date(2003, 10, 4), "06:10", "miho", "wood", 5, 69.9, 39.9, 12.9),
    W(HX, date(2020, 6, 12), "06:00", "miho", "hill", 4, 49.9, 36.5, 12.0),
    W(None, date(2020, 6, 12), "06:05", "miho", "hill", 4, 53.1, 38.7, 12.7),  # no horse_id
)

RACES = (
    Race("jra:2003-10-05:NAK:01", "10:10"),
    Race("jra:2020-06-14:TOK:05", "12:15"),
    Race("jra:2021-01-05:NAK:03", "11:00"),
    Race("jra:2021-03-06:NAK:07", "13:00"),
)
RUNNERS = (
    Runner("jra:2003-10-05:NAK:01", HG, 1),
    Runner("jra:2020-06-14:TOK:05", HA, 1),
    Runner("jra:2020-06-14:TOK:05", HB, 2),
    Runner("jra:2020-06-14:TOK:05", HC, 3),
    Runner("jra:2021-01-05:NAK:03", HB, 1),
    Runner("jra:2021-01-05:NAK:03", HC, 2),
    Runner("jra:2021-01-05:NAK:03", HD, 3),
    Runner("jra:2021-01-05:NAK:03", HF, 4),
    Runner("jra:2021-03-06:NAK:07", HE, 1),
    Runner("jra:2021-03-06:NAK:07", HA, 2),
)
YEARS = (2003, 2020, 2021)


def midnight(day: date) -> datetime:
    """00:00 Asia/Tokyo of `day`, in UTC."""
    return datetime(day.year, day.month, day.day, tzinfo=TOKYO).astimezone(UTC)


def published(day: date) -> datetime:
    """When a workout of `day` counts (#229): the end of its training day, Asia/Tokyo."""
    return midnight(day + timedelta(days=1))


def counting(horse_id: str, race_day: date) -> list[Workout]:
    """The horse's workouts known by 00:00 JST of the race date, never a held day's, newest
    first."""
    cutoff = midnight(race_day)
    known = [
        w
        for w in WORKOUTS
        if w.horse_id == horse_id and w.day not in HELD and published(w.day) <= cutoff
    ]
    return sorted(known, key=lambda w: (w.day, w.time), reverse=True)


def expected(horse_id: str, race_day: date) -> dict:
    known = counting(horse_id, race_day)
    out: dict = {}
    for k in range(1, K + 1):
        w = known[k - 1] if k <= len(known) else None
        values = {
            "date": w and w.day,
            "days_before": w and (race_day - w.day).days,
            "time": w and w.time,
            "centre": w and w.centre,
            "course": w and w.course,
            "furlongs": w and w.furlongs,
            "split_first_s": w and w.first,
            "split_mid_s": w and w.mid,
            "final_furlong_s": w and w.final,
        }
        out |= {f"jv_workouts_{k}_{f}": v for f, v in values.items()}
    days = [(race_day - w.day).days for w in known]
    out[N14] = sum(1 <= d <= 14 for d in days)
    out[N28] = sum(1 <= d <= 28 for d in days)
    out[AVAIL] = midnight(race_day)
    out[FLAG] = 1 if known else 0
    return out


def workout_row(w: Workout, **override) -> dict:
    return {
        "horse_id": w.horse_id,
        "race_date": w.day,
        "workout_date": w.day,
        "workout_time": w.time,
        "centre": w.centre,
        "course": w.course,
        "furlongs": w.furlongs,
        "split_first_s": w.first,
        "split_mid_s": w.mid,
        "final_furlong_s": w.final,
        "effort": None,
        "partner": None,
    } | override


def pad_rows() -> list[dict]:
    """A padding day of long rows (horses that never run), so the reader's footer read does not
    reach the row groups of the days before it."""
    base = W("PAD", PAD_DAY, "06:00", "miho", "hill", 4, 50.0, 37.0, 12.0)
    return [
        workout_row(base, horse_id=f"PAD{i:07d}", centre=f"{i:04d}" + "C" * fs.PAD_CHARS)
        for i in range(fs.PAD_ROWS)
    ]


# ---- fixtures and helpers ------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, HELD)
    folder = fs.write_store(root, RACES, RUNNERS)
    rows = [workout_row(w) for w in WORKOUTS] + pad_rows()
    fs._write_days(folder / "workouts.parquet", rows, WORKOUTS_SCHEMA)
    return root


def block_of():
    registry = frame_blocks.registry()
    assert BLOCK in registry, f"no frame block {BLOCK!r}: the blocks are {list(registry)}"
    return registry[BLOCK]


def built(year: int) -> list[dict]:
    """Build the block for `year` and read its file back as rows (times in UTC)."""
    build_year(year, blocks=[BLOCK])
    return fs.plain_rows(pq.read_table(frame_dir() / block_file(block_of(), year)))


def spine_keys(year: int) -> list[tuple]:
    return [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(RACES, RUNNERS, year)]


def by_runner(rows: list[dict]) -> dict[tuple, dict]:
    return {(r["race_id"], r["horse_id"]): {c: r.get(c) for c in BLOCK_COLUMNS} for r in rows}


def all_built() -> dict[tuple, dict]:
    got: dict[tuple, dict] = {}
    for year in YEARS:
        rows = built(year)
        assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys(year), year
        got |= by_runner(rows)
    return got


def slots(run: dict, field: str) -> list:
    return [run[f"jv_workouts_{k}_{field}"] for k in range(1, K + 1)]


def arrow_name(kind: pa.DataType) -> str:
    """A file's Arrow type in the dictionary's spelling (string, int64, date32, ...)."""
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    if getattr(pa.types, "is_string_view", lambda _: False)(kind):
        return "string"
    if pa.types.is_floating(kind):
        return f"float{kind.bit_width}"
    if pa.types.is_date32(kind):
        return "date32"
    if pa.types.is_timestamp(kind):
        return f"timestamp[{kind.unit}, {kind.tz}]" if kind.tz else f"timestamp[{kind.unit}]"
    return str(kind)


def declared_name(dtype: str) -> str:
    """A declared dtype in the same spelling (aliases folded; a timestamp's tz kept verbatim)."""
    text = dtype.strip()
    if text.lower().startswith("timestamp[") and text.endswith("]") and "," in text:
        unit, tz = text[len("timestamp[") : -1].split(",", 1)
        return f"timestamp[{unit.strip().lower()}, {tz.strip()}]"
    text = text.lower()
    folds = (("large_string", "string"), ("double", "float64"), ("date32[day]", "date32"))
    for alias, name in folds:
        text = text.replace(alias, name)
    return text


# ---------------------------------------------------------------------------------------------
# The declaration and the dictionary
# ---------------------------------------------------------------------------------------------


def test_the_block_is_declared_and_its_dictionary_is_the_file(data: Path) -> None:
    block = block_of()
    assert block.panel == "runners" and block.rule == "avail"
    assert tuple(block.sources) == ("jravan",)
    assert block.first_year <= FRAME_START.year
    declared = block.columns()
    names = [c.name for c in declared]
    assert names[:2] == list(KEYS)
    every = {*KEYS, *BLOCK_COLUMNS, *COVERAGE_COLUMNS}
    assert set(names) == every, sorted(set(names) ^ every)
    kinds = {c.name: c.kind for c in declared}
    assert kinds[FLAG] == "has" and kinds[AVAIL] == "avail"
    assert all(kinds[c] == "feature" for c in (*SLOT_COLUMNS, N14, N28, *COVERAGE_COLUMNS))
    by_name = {c.name: c for c in declared}
    for k in range(1, K + 1):
        for field, (stored, dtype) in FIELDS.items():
            column = by_name[f"jv_workouts_{k}_{field}"]
            assert declared_name(column.dtype) == dtype, (column.name, column.dtype)
            if stored is not None:
                assert f"jravan/workouts.{stored}" in column.source, (column.name, column.source)
    for name in (N14, N28):
        assert declared_name(by_name[name].dtype) == "int64"
    assert declared_name(by_name[AVAIL].dtype) == "timestamp[us, UTC]"
    assert declared_name(by_name[FLAG].dtype) == "int8"
    for name in COVERED:
        assert declared_name(by_name[name].dtype) == "int8", (name, by_name[name].dtype)
    assert declared_name(by_name[MISSING].dtype) == "string", by_name[MISSING].dtype
    assert all(c.source.strip() and c.rule.strip() for c in declared)
    # the frame's data dictionary carries every column, under the block
    table = dictionary(frame_blocks.registry())
    mine = table.loc[table["block"] == BLOCK, "column"].tolist()
    assert mine == names

    # the file: exactly the declared columns, in order, with the dtype written
    rows = built(2021)
    schema = pq.read_schema(frame_dir() / block_file(block, 2021))
    assert schema.names == names == list(rows[0])
    for column in declared:
        got = arrow_name(schema.field(column.name).type)
        assert declared_name(column.dtype) == got, (column.name, column.dtype, got)


# ---------------------------------------------------------------------------------------------
# The slots and the counts
# ---------------------------------------------------------------------------------------------


def test_the_last_three_workouts_newest_first_and_the_counts(data: Path) -> None:
    got = all_built()
    assert len(got) == len(RUNNERS)
    for race_id, horse_id in got:
        want = expected(horse_id, fs.day_of(race_id))
        assert got[(race_id, horse_id)] == want, (race_id, horse_id)

    # HA on 2020-06-14, by hand: D-1, then the two of D-4 (the later time first); the held day
    # D-7 nowhere; 14 days counts D-14, 28 days counts D-28, D-29 in neither
    ha = got[("jra:2020-06-14:TOK:05", HA)]
    assert slots(ha, "date") == [date(2020, 6, 13), date(2020, 6, 10), date(2020, 6, 10)]
    assert slots(ha, "time") == ["07:10", "08:15", "06:30"]
    assert slots(ha, "days_before") == [1, 4, 4]
    assert slots(ha, "centre") == ["other", "miho", "miho"]
    assert slots(ha, "course") == ["hill", "hill", "wood"]
    assert slots(ha, "furlongs") == [4, 4, 6]
    assert slots(ha, "split_first_s") == [55.5, 51.8, 83.5]
    assert slots(ha, "split_mid_s") == [40.2, 37.5, 38.9]
    assert slots(ha, "final_furlong_s") == [13.1, 12.0, 12.4]
    assert (ha[N14], ha[N28], ha[FLAG]) == (4, 6, 1)
    # the same horse in 2021: its race-day and D+1 workouts of June are history now
    ha21 = got[("jra:2021-03-06:NAK:07", HA)]
    assert slots(ha21, "date") == [date(2021, 2, 20), date(2020, 6, 15), date(2020, 6, 14)]
    assert ha21["jv_workouts_1_days_before"] == 14
    assert (ha21[N14], ha21[N28]) == (1, 1)
    # January reads December: HB on 2021-01-05
    hb = got[("jra:2021-01-05:NAK:03", HB)]
    assert slots(hb, "date") == [date(2021, 1, 4), date(2020, 12, 29), date(2020, 12, 20)]
    assert slots(hb, "days_before") == [1, 7, 16]
    assert (hb[N14], hb[N28]) == (2, 3)
    # fewer than three: later slots null, a null split carried as null
    hd = got[("jra:2021-01-05:NAK:03", HD)]
    assert hd["jv_workouts_1_date"] == date(2020, 12, 30) and hd["jv_workouts_1_days_before"] == 6
    assert hd["jv_workouts_1_split_mid_s"] is None and hd["jv_workouts_1_split_first_s"] == 86.1
    assert all(hd[f"jv_workouts_{k}_{f}"] is None for k in (2, 3) for f in FIELDS)
    # a layoff: the previous spring's workout, counted in no window
    he = got[("jra:2021-03-06:NAK:07", HE)]
    assert he["jv_workouts_1_date"] == date(2020, 5, 10)
    assert he["jv_workouts_1_days_before"] == (date(2021, 3, 6) - date(2020, 5, 10)).days
    assert (he[N14], he[N28], he[FLAG]) == (0, 0, 1)
    # the frame's first race day sees its workouts from before FRAME_START
    hg = got[("jra:2003-10-05:NAK:01", HG)]
    assert slots(hg, "date") == [date(2003, 10, 4), date(2003, 9, 28), None]
    assert (hg[N14], hg[N28]) == (2, 2)


def test_no_workout_gives_has_zero_counts_zero_and_null_slots(data: Path) -> None:
    got = all_built()
    none = [
        got[("jra:2020-06-14:TOK:05", HC)],  # never worked
        got[("jra:2021-01-05:NAK:03", HC)],
        got[("jra:2021-01-05:NAK:03", HF)],  # worked only after its race
    ]
    for run in none:
        assert run[FLAG] == 0, run
        assert (run[N14], run[N28]) == (0, 0), run  # 0, not null
        assert all(run[c] is None for c in SLOT_COLUMNS), run
    for (race_id, _), run in got.items():
        assert (run[FLAG] == 1) == (run["jv_workouts_1_date"] is not None), run
        # the avail is set on every row, flag 0 included, so the counts are known at t
        assert run[AVAIL] == midnight(fs.day_of(race_id)), run
    assert {run[FLAG] for run in got.values()} == {0, 1}


# ---------------------------------------------------------------------------------------------
# DoD: no workout dated or available after the decision time reaches a row
# ---------------------------------------------------------------------------------------------


def test_no_workout_on_or_after_race_day_or_published_after_the_decision_time(data: Path) -> None:
    got = all_built()
    posts = {r.race_id: fs.post_utc_of(r.day, r.post) for r in RACES}
    for (race_id, horse_id), run in got.items():
        race_day = fs.day_of(race_id)
        assert run[AVAIL] < posts[race_id], (race_id, run[AVAIL])
        for day in slots(run, "date"):
            if day is None:
                continue
            assert day < race_day, (race_id, horse_id, day)
            assert published(day) <= run[AVAIL] < posts[race_id], (race_id, horse_id, day)
        # every workout of the horse on race day or after is in no slot and no count
        late = [w for w in WORKOUTS if w.horse_id == horse_id and w.day >= race_day]
        seen = set(zip(slots(run, "date"), slots(run, "time"), strict=True))
        assert not seen & {(w.day, w.time) for w in late}, (race_id, horse_id)
    # by hand: HA's race-day workout (06:00, before the 12:15 post) and its D+1 one are out, the
    # D-1 one is in; HB's race-day workout of 2021-01-05 is out
    ha = got[("jra:2020-06-14:TOK:05", HA)]
    assert date(2020, 6, 14) not in slots(ha, "date") and date(2020, 6, 15) not in slots(ha, "date")
    assert ha["jv_workouts_1_date"] == date(2020, 6, 13)
    assert ha[AVAIL] == datetime(2020, 6, 13, 15, 0, tzinfo=UTC)  # 2020-06-14 00:00 JST
    assert got[("jra:2021-01-05:NAK:03", HB)]["jv_workouts_1_date"] == date(2021, 1, 4)
    assert got[("jra:2021-01-05:NAK:03", HF)][FLAG] == 0


# ---------------------------------------------------------------------------------------------
# Holdout days
# ---------------------------------------------------------------------------------------------


def test_a_holdout_day_workout_is_never_read(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = fs.ByteSpy(monkeypatch, data / "processed" / "jravan")
    got: dict[tuple, dict] = {}
    for year in (2020, 2021):  # 2021 reads 2020's history, where the held day is
        got |= by_runner(built(year))
        layout, touched = spy.groups_read("workouts.parquet")
        held_groups = {g for g, days in enumerate(layout.days) if days & HELD}
        assert held_groups, "the fixture's held day has no row group"
        assert not touched & held_groups, (year, sorted(touched & held_groups))
        spy.opened.clear()
    for run in got.values():
        assert not set(slots(run, "date")) & HELD, run
    # HA's held D-7 workout would make 5 in 14 days
    assert got[("jra:2020-06-14:TOK:05", HA)][N14] == 4


# ---------------------------------------------------------------------------------------------
# frame check and the docs
# ---------------------------------------------------------------------------------------------


def test_frame_check_passes_on_the_built_block(data: Path) -> None:
    for year in YEARS:
        built(year)
    registry = frame_blocks.registry()
    result = check_frame(list(YEARS), blocks={"spine": registry["spine"], BLOCK: block_of()})
    assert list(result.failures) == []
    assert any(f"/{BLOCK}/" in f for f in result.files), result.files


def test_the_block_is_documented() -> None:
    frame_md = (REPO / "docs" / "specs" / "frame.md").read_text(encoding="utf-8")
    assert f"`{BLOCK}`" in frame_md and "blocks/workouts.py" in frame_md
    golden = (REPO / "docs" / "golden.md").read_text(encoding="utf-8").splitlines()
    assert any("workouts.py" in line and "#1197" in line for line in golden), (
        "golden.md's module index has no entry for blocks/workouts.py (#1197)"
    )
    doc = (REPO / "docs" / "specs" / "frame-dictionary.md").read_text(encoding="utf-8")
    head = f"### `{BLOCK}`"
    assert head in doc, f"{head} is not in docs/specs/frame-dictionary.md"
    section = doc.split(head, 1)[1].split("\n### ", 1)[0]
    missing = [c for c in (*KEYS, *BLOCK_COLUMNS, *COVERAGE_COLUMNS) if f"`{c}`" not in section]
    assert not missing, missing


# ---------------------------------------------------------------------------------------------
# #1206: coverage per centre and course, and the missing reason
#
# A centre-course's coverage start is the earliest stored workout_date of that centre and
# course anywhere in the source (any horse, every year, holdout days dropped), derived from the
# data at build time; `jv_workouts_covered_<centre>_<course>` (int8) is 1 when that start is
# before race_date (a workout counts the day after it), else 0 (0 too when the source has no
# row of it), the same for every runner of a race date. `jv_workouts_missing` (string) is null
# when has_workouts is 1, else the first of: no_horse_id (null horse_id), not_covered (no
# centre-course covered), before_window (a stored workout dated before 1 January of the
# previous year, none counting), no_workout. Counts and slots stay as #1197 pinned them.
# ---------------------------------------------------------------------------------------------

# The coverage store: every start is set by a horse that never runs (NX*), in a year no build
# reads as history, so neither a spine-only nor a read-window-only scan finds it:
#   miho hill  2005-03-10 (NX1)       ritto hill 2008-06-01 (NX3)
#   miho wood  2012-04-20 (NX2; its 2010-07-04 workout is on a holdout day)
#   ritto wood 2016-09-11 (NX4)
# The spine horses work only at "other" or after a start, so they move no start.
C1, C2, C3, C5, C6 = "2004200001", "2004200002", "2004200003", "2004200005", "2004200006"
NX1, NX2, NX3, NX4 = "2004200091", "2004200092", "2004200093", "2004200094"
COV_HELD = frozenset({date(2010, 7, 4)})
COV_WORKOUTS = (
    W(NX1, date(2005, 3, 10), "06:00", "miho", "hill", 4, 53.0, 38.0, 12.4),
    W(NX1, date(2005, 6, 1), "06:00", "miho", "hill", 4, 52.6, 38.1, 12.3),
    W(NX2, date(2010, 7, 4), "06:00", "miho", "wood", 6, 84.0, 38.6, 12.2),  # held
    W(NX2, date(2012, 4, 20), "06:00", "miho", "wood", 6, 83.4, 38.4, 12.1),
    W(NX3, date(2008, 6, 1), "06:00", "ritto", "hill", 4, 52.9, 38.3, 12.5),
    W(NX4, date(2016, 9, 11), "06:00", "ritto", "wood", 5, 67.5, 38.2, 11.9),
    W(C1, date(2005, 1, 20), "06:00", "other", "hill", 4, 54.0, 39.0, 12.8),
    W(C3, date(2003, 11, 1), "06:00", "other", "hill", 4, 54.4, 39.2, 12.9),
    W(C3, date(2005, 3, 12), "06:00", "other", "wood", 5, 69.0, 39.0, 12.7),  # after R3
    W(C5, date(2003, 12, 1), "06:00", "other", "hill", 4, 54.2, 39.1, 12.8),
    W(C5, date(2005, 3, 1), "06:00", "other", "wood", 5, 68.8, 38.9, 12.6),
    W(C6, date(2005, 3, 12), "06:00", "miho", "hill", 4, 53.5, 38.5, 12.5),  # after R3
)
R1, R2, R3 = "jra:2005-02-06:TOK:01", "jra:2005-03-10:TOK:02", "jra:2005-03-11:NAK:03"
R4, R5, R6 = "jra:2008-06-01:TOK:04", "jra:2008-06-02:TOK:05", "jra:2011-05-15:NAK:06"
R7, R8 = "jra:2012-04-21:NAK:07", "jra:2016-09-12:TOK:08"
COV_RACES = tuple(Race(r, "12:00") for r in (R1, R2, R3, R4, R5, R6, R7, R8))
COV_RUNNERS = (
    Runner(R1, C1, 1),
    Runner(R1, C2, 2),
    Runner(R1, C3, 3),
    Runner(R2, C2, 1),
    Runner(R3, C2, 1),
    Runner(R3, C3, 2),
    Runner(R3, C5, 3),
    Runner(R3, C6, 4),
    Runner(R4, C2, 1),
    Runner(R5, C2, 1),
    Runner(R5, C3, 2),
    Runner(R6, C2, 1),
    Runner(R7, C2, 1),
    Runner(R8, C1, 1),
    Runner(R8, C2, 2),
)
COV_YEARS = (2005, 2008, 2011, 2012, 2016)

# race -> covered (miho hill, miho wood, ritto hill, ritto wood), worked out from the list above
COV_EXPECTED = {
    R1: (0, 0, 0, 0),  # before every start
    R2: (0, 0, 0, 0),  # miho hill's start day: its workout counts from the next day
    R3: (1, 0, 0, 0),  # the day after
    R4: (1, 0, 0, 0),  # ritto hill's start day
    R5: (1, 0, 1, 0),  # both hills, no wood
    R6: (1, 0, 1, 0),  # after the held miho wood workout, before the real start
    R7: (1, 1, 1, 0),  # miho wood from the day after its start; ritto wood later
    R8: (1, 1, 1, 1),  # every start before
}
# (race, horse) -> (has_workouts, missing reason)
MISSING_EXPECTED = {
    (R1, C1): (1, None),  # a counting workout: no reason, though nothing is covered
    (R1, C2): (0, "not_covered"),
    (R1, C3): (0, "not_covered"),  # history before the window, but nothing covered comes first
    (R2, C2): (0, "not_covered"),
    (R3, C2): (0, "no_workout"),
    (R3, C3): (0, "before_window"),  # 2003-11-01 before 2004-01-01; 2005-03-12 after the race
    (R3, C5): (1, None),  # history before the window and a counting workout
    (R3, C6): (0, "no_workout"),  # in the window but after the race, nothing older
    (R4, C2): (0, "no_workout"),  # one centre-course covered is enough
    (R5, C2): (0, "no_workout"),
    (R5, C3): (0, "before_window"),  # both workouts before 2007-01-01
    (R6, C2): (0, "no_workout"),
    (R7, C2): (0, "no_workout"),
    (R8, C1): (0, "before_window"),
    (R8, C2): (0, "no_workout"),
}


@pytest.fixture
def coverage_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, COV_HELD)
    folder = fs.write_store(root, COV_RACES, COV_RUNNERS)
    rows = [workout_row(w) for w in COV_WORKOUTS]
    fs._write_days(folder / "workouts.parquet", rows, WORKOUTS_SCHEMA)
    return root


def with_coverage(rows: list[dict]) -> dict[tuple, dict]:
    """The built rows by runner, every column; the #1206 columns must be there."""
    out: dict[tuple, dict] = {}
    for r in rows:
        absent = [c for c in COVERAGE_COLUMNS if c not in r]
        assert not absent, f"the built jv_workouts has no {absent}"
        out[(r["race_id"], r["horse_id"])] = r
    return out


def covered_of(run: dict) -> tuple:
    return tuple(run[c] for c in COVERED)


def built_years(years: tuple[int, ...]) -> dict[tuple, dict]:
    got: dict[tuple, dict] = {}
    for year in years:
        got |= with_coverage(built(year))
    return got


def assert_missing_rule(run: dict) -> None:
    """has_workouts 1 has no reason; 0 has exactly one reason, counts 0 and slots null."""
    if run[FLAG] == 1:
        assert run[MISSING] is None, run
    else:
        assert run[MISSING] in REASONS, run
        assert (run[N14], run[N28]) == (0, 0), run
        assert all(run[c] is None for c in SLOT_COLUMNS), run


def test_coverage_per_centre_and_course_from_the_whole_source(coverage_data: Path) -> None:
    got = built_years(COV_YEARS)
    assert set(got) == {(r.race_id, r.horse_id) for r in COV_RUNNERS}
    for (race_id, horse_id), run in got.items():
        assert covered_of(run) == COV_EXPECTED[race_id], (race_id, horse_id, covered_of(run))
    # the same on every runner of a race date, whether or not the horse works
    r3 = {got[(R3, h)][MISSING] for h in (C2, C3, C5, C6)}
    assert r3 == {"no_workout", "before_window", None}
    assert {covered_of(got[(R3, h)]) for h in (C2, C3, C5, C6)} == {(1, 0, 0, 0)}


def test_the_missing_reason_first_match_wins(coverage_data: Path) -> None:
    got = built_years(COV_YEARS)
    for key, (has, reason) in MISSING_EXPECTED.items():
        run = got[key]
        assert (run[FLAG], run[MISSING]) == (has, reason), (key, run[FLAG], run[MISSING])
        assert_missing_rule(run)  # a reason keeps #1197's 0 counts and null slots
    # a horse with history and a counting workout keeps it in slot 1
    assert got[(R3, C5)]["jv_workouts_1_date"] == date(2005, 3, 1)
    assert got[(R1, C1)]["jv_workouts_1_date"] == date(2005, 1, 20)


def test_a_runner_without_horse_id_reads_no_horse_id(coverage_data: Path) -> None:
    # the spine drops a null horse_id, so the block is built directly on a spine holding two
    spine = frame_blocks.registry()["spine"].build(2005, None)
    unnamed = spine.loc[spine["race_id"].isin([R1, R3])].drop_duplicates("race_id")
    unnamed = unnamed.assign(horse_id=None)
    full = pd.concat([spine, unnamed], ignore_index=True)
    table = block_of().build(2005, full.copy())
    if not isinstance(table, pa.Table):
        table = pa.Table.from_pandas(table, preserve_index=False)
    rows = table.to_pylist()
    assert len(rows) == len(full)
    absent = [c for c in COVERAGE_COLUMNS if c not in table.column_names]
    assert not absent, f"the built jv_workouts has no {absent}"
    nameless = {r["race_id"]: r for r in rows if r["horse_id"] is None}
    assert set(nameless) == {R1, R3}
    for race_id, run in nameless.items():
        assert (run[FLAG], run[MISSING]) == (0, "no_horse_id"), (race_id, run[MISSING])
        assert_missing_rule(run)
        # coverage is the race date's, not the horse's
        assert covered_of(run) == COV_EXPECTED[race_id], (race_id, covered_of(run))
    named = {(r["race_id"], r["horse_id"]): r for r in rows if r["horse_id"] is not None}
    for key, run in named.items():
        assert (run[FLAG], run[MISSING]) == MISSING_EXPECTED[key], key


def test_coverage_and_missing_reason_in_the_1197_store(data: Path) -> None:
    # #1197's store: miho hill from 2003-09-28, miho wood from 2003-10-04 (HG), ritto hill from
    # 2020-05-30, ritto wood from 2020-05-31 (HA); a figure fixed in code fits only one store
    got = built_years(YEARS)
    want = {
        ("jra:2003-10-05:NAK:01", HG): ((1, 1, 0, 0), None),
        ("jra:2020-06-14:TOK:05", HA): ((1, 1, 1, 1), None),
        ("jra:2020-06-14:TOK:05", HB): ((1, 1, 1, 1), None),
        ("jra:2020-06-14:TOK:05", HC): ((1, 1, 1, 1), "no_workout"),
        ("jra:2021-01-05:NAK:03", HB): ((1, 1, 1, 1), None),
        ("jra:2021-01-05:NAK:03", HC): ((1, 1, 1, 1), "no_workout"),
        ("jra:2021-01-05:NAK:03", HD): ((1, 1, 1, 1), None),
        ("jra:2021-01-05:NAK:03", HF): ((1, 1, 1, 1), "no_workout"),
        ("jra:2021-03-06:NAK:07", HE): ((1, 1, 1, 1), None),
        ("jra:2021-03-06:NAK:07", HA): ((1, 1, 1, 1), None),
    }
    assert set(got) == set(want)
    for key, (covered, reason) in want.items():
        run = got[key]
        assert (covered_of(run), run[MISSING]) == (covered, reason), (key, run)
        assert_missing_rule(run)
        # the #1197 columns unchanged
        assert {c: run[c] for c in BLOCK_COLUMNS} == expected(key[1], fs.day_of(key[0])), key
