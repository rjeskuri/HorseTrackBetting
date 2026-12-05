"""The JRA-VAN workouts block (#1197): `jv_workouts`, each spine runner's last workouts known
before its race, as raw facts, with counts over 14 and 28 days, from the jravan `workouts` table
(#229, `handicap/workouts_jravan.py`; its `race_date` is the workout date).

A workout counts for a runner when its publication, (workout_date + 1 day) 00:00 Asia/Tokyo
(`handicap.workouts_jravan.published_at`, the owner on #229), is at or before 00:00 Asia/Tokyo of
the race date: both are local midnights, so a workout counts exactly when workout_date is before
race_date (the day before counts, race day never). The history read is the race year and the
previous calendar year (`spec.read_year` twice, holdout days dropped, their row groups unread, only
the spine's horses and the columns carried): a workout dated before 1 January of the previous year
is never seen.

- `jv_workouts_<k>_*`, k = 1..3: the k-th newest counting workout by (workout_date,
  workout_time): its `date` (date32), `days_before` (int64, race_date - workout_date), `time`,
  `centre`, `course` (string), `furlongs` (int64), `split_first_s`, `split_mid_s`,
  `final_furlong_s` (float64), as stored (a null stays null); all null past the horse's counting
  workouts. `effort` and `partner`, empty in every year, are not carried.
- `jv_workouts_n_14d`, `jv_workouts_n_28d` (int64): the counting workouts with 1 <= days_before
  <= 14 and <= 28, 0 when none.
- `jv_workouts_avail_utc` (timestamp[us, UTC]): 00:00 Asia/Tokyo of race_date on every row, the
  latest publication a counting workout can have.
- `has_workouts` (int8): 1 when the horse has a counting workout, else 0 with every slot null and
  both counts 0 (named apart from `has_jv_workouts`, whose frame check would require null counts).
- `jv_workouts_covered_<centre>_<course>` (int8, #1206), centre miho or ritto, course hill or
  wood: 1 when the source covers that centre and course at the race date, else 0. A
  centre-course's coverage start is the earliest stored workout_date of it anywhere in the
  source (every year, any horse, holdout days dropped), derived from the data at build time (no
  date is fixed in code, D21) and scanned once per process; it is covered when the start is
  before race_date (its first workout counts the day after), 0 when the source has none of it.
- `jv_workouts_missing` (string, #1206): null when `has_workouts` is 1, else the first of
  `no_horse_id` (the runner has no horse_id), `not_covered` (no centre-course covered),
  `before_window` (the horse has a stored workout dated before 1 January of the previous year,
  outside the read, none counting) and `no_workout` (covered, none stored before the race).
  Coverage is the race date's, kept apart from the observed counts and slots.

The JRDB workouts (`jrdb_cha`, `blocks/jrdb.py`) are a separate block; both are kept.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from horsetrack.core import paths
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year
from horsetrack.countries.japan.models.v0.store import read_store_table

BLOCK = "jv_workouts"
TABLE = "workouts"
SLOTS = 3
WINDOWS = (14, 28)
FLAG = "has_workouts"
AVAIL = f"{BLOCK}_avail_utc"
TOKYO = "Asia/Tokyo"
# slot field -> (stored column or None, declared dtype, arrow type)
FIELDS = {
    "date": ("workout_date", "date32", pa.date32()),
    "days_before": (None, "int64", pa.int64()),
    "time": ("workout_time", "string", pa.string()),
    "centre": ("centre", "string", pa.string()),
    "course": ("course", "string", pa.string()),
    "furlongs": ("furlongs", "int64", pa.int64()),
    "split_first_s": ("split_first_s", "float64", pa.float64()),
    "split_mid_s": ("split_mid_s", "float64", pa.float64()),
    "final_furlong_s": ("final_furlong_s", "float64", pa.float64()),
}
_STORED = [s for s, _, _ in FIELDS.values() if s is not None]
_RULE = (
    "jravan workouts: a workout counts from (workout_date + 1 day) 00:00 JST "
    "(handicap.workouts_jravan.published_at, #229), so only workouts dated before race_date; the "
    "block is known from 00:00 JST of race_date"
)
_HISTORY = "the race year and the previous calendar year"
CENTRES = ("miho", "ritto")
COURSES = ("hill", "wood")
COVERED = {(c, k): f"{BLOCK}_covered_{c}_{k}" for c in CENTRES for k in COURSES}
MISSING = f"{BLOCK}_missing"
REASONS = ("no_horse_id", "not_covered", "before_window", "no_workout")
_COVERAGE = (
    "the earliest stored workout_date of the centre and course in the whole source (every year, "
    "holdout days dropped), derived at build time"
)
_EPOCH = date(1970, 1, 1)
# (file, mtime_ns, size) -> each centre-course's coverage start, in days since the epoch
_STARTS: dict[tuple[str, int, int], dict[tuple[str, str], int]] = {}
_DAY_BITS = 20  # a horse's code above the day number in the sort key (days < 2**20)


def _columns() -> list[Column]:
    out = [Column(k, "key", "string", f"spine (jravan/runners.{k})", _RULE) for k in KEYS]
    for k in range(1, SLOTS + 1):
        for field, (stored, dtype, _) in FIELDS.items():
            source = (
                f"jravan/{TABLE}.{stored}"
                if stored is not None
                else f"spine race_date - jravan/{TABLE}.workout_date, in days"
            )
            out.append(
                Column(
                    f"{BLOCK}_{k}_{field}",
                    "feature",
                    dtype,
                    f"{source} (the {_ordinal(k)} newest counting workout)",
                    _RULE,
                    note=f"null when the horse has fewer than {k} counting workouts ({_HISTORY})",
                )
            )
    for days in WINDOWS:
        out.append(
            Column(
                f"{BLOCK}_n_{days}d",
                "feature",
                "int64",
                f"jravan/{TABLE}.workout_date (count of 1 <= days_before <= {days})",
                _RULE,
                note="0 when none",
            )
        )
    out += [
        Column(AVAIL, "avail", "timestamp[us, UTC]", "spine race_date (00:00 JST)", _RULE),
        Column(
            FLAG,
            "has",
            "int8",
            f"jravan/{TABLE}",
            _RULE,
            note=f"1 when the horse has a counting workout ({_HISTORY}), else 0",
        ),
    ]
    for (centre, course), name in COVERED.items():
        out.append(
            Column(
                name,
                "feature",
                "int8",
                f"jravan/{TABLE}.workout_date ({centre} {course}: {_COVERAGE})",
                _RULE,
                note="1 when the coverage start is before race_date, else 0 (0 with no rows)",
            )
        )
    out.append(
        Column(
            MISSING,
            "feature",
            "string",
            f"jravan/{TABLE} (coverage, the horse's stored workouts) and spine horse_id",
            _RULE,
            note=(
                f"null when {FLAG} is 1, else the first of {', '.join(REASONS)} (before_window: "
                "a stored workout before 1 January of the previous year)"
            ),
        )
    )
    return out


def _ordinal(k: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(k, f"{k}th")


def _schema() -> pa.Schema:
    fields = [pa.field(k, pa.string()) for k in KEYS]
    for k in range(1, SLOTS + 1):
        fields += [pa.field(f"{BLOCK}_{k}_{f}", kind) for f, (_, _, kind) in FIELDS.items()]
    fields += [pa.field(f"{BLOCK}_n_{d}d", pa.int64()) for d in WINDOWS]
    fields += [pa.field(AVAIL, pa.timestamp("us", tz="UTC")), pa.field(FLAG, pa.int8())]
    fields += [pa.field(name, pa.int8()) for name in COVERED.values()]
    fields += [pa.field(MISSING, pa.string())]
    return pa.schema(fields)


def _history(year: int, horses: pa.Array) -> pa.Table:
    """The spine horses' stored workouts of `year - 1` and `year`, holdout days dropped."""
    start = date(year - 1, 1, 1)
    wanted = ds.field("horse_id").isin(horses)
    parts = [
        read_year(
            TABLE,
            columns=["horse_id", *_STORED],
            year=y,
            source="jravan",
            where=wanted,
            start=start,
        )
        for y in (year - 1, year)
    ]
    return pa.concat_tables(parts)


def _coverage_starts() -> dict[tuple[str, str], int]:
    """Each centre-course's earliest stored workout day (days since the epoch) over the whole
    source, holdout days dropped (their row groups unread), three columns read: the same for every
    build year, so scanned once per process and file version."""
    path = paths.data_dir() / "processed" / "jravan" / f"{TABLE}.parquet"
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _STARTS:
        read = read_store_table(
            TABLE,
            columns=["centre", "course", "workout_date"],
            start=date.min,
            end=date.max,
            touches_price=False,
            source="jravan",
        )
        grouped = read.group_by(["centre", "course"]).aggregate([("workout_date", "min")])
        del read
        starts = {}
        for row in grouped.to_pylist():
            pair, first = (row["centre"], row["course"]), row["workout_date_min"]
            if pair in COVERED and first is not None:
                starts[pair] = (first - _EPOCH).days
        _STARTS.clear()  # one store at a time
        _STARTS[key] = starts
    return _STARTS[key]


def _before_window(year: int, horses: pa.Array) -> pa.Array:
    """Of `horses`, those with a stored workout dated before 1 January of `year - 1` (the read
    window's start), holdout days dropped; only horse_id is read, for these horses."""
    if len(horses) == 0:
        return horses
    read = read_store_table(
        TABLE,
        columns=["horse_id"],
        start=date.min,
        end=date(year - 2, 12, 31),
        touches_price=False,
        where=ds.field("horse_id").isin(horses),
        source="jravan",
    )
    return pc.unique(read["horse_id"].combine_chunks().drop_null())


def _build(year: int, spine: pd.DataFrame) -> pa.Table:
    n = len(spine)
    horse_ids = pa.array(spine["horse_id"].to_numpy(dtype=object), pa.string())
    horses = pc.unique(horse_ids.drop_null())
    read = _history(year, horses)
    count("rows_read", read.num_rows)

    # the workouts sorted by (horse, workout_date, workout_time), a null time the day's earliest;
    # ties broken on the other facts
    keyed = (
        read.append_column("_code", pc.index_in(read["horse_id"], value_set=horses))
        .append_column("_day", pc.cast(read["workout_date"], pa.int32()))
        .append_column("_time", pc.fill_null(read["workout_time"], ""))
    )
    keyed = keyed.filter(pc.and_(pc.is_valid(keyed["_code"]), pc.is_valid(keyed["_day"])))
    order = pc.sort_indices(
        keyed,
        sort_keys=[
            ("_code", "ascending"),
            ("_day", "ascending"),
            ("_time", "ascending"),
            ("centre", "ascending"),
            ("course", "ascending"),
            ("furlongs", "ascending"),
        ],
    )
    work = keyed.take(order)
    del keyed, read
    w_code = np.asarray(work["_code"].to_numpy(), dtype=np.int64)
    w_day = np.asarray(work["_day"].to_numpy(), dtype=np.int64)
    key = (w_code << _DAY_BITS) + w_day

    # each runner: its horse's code and race day; the workouts before race day end at `upto`
    r_code = pc.fill_null(pc.index_in(horse_ids, value_set=horses), -1)
    r_code = np.asarray(r_code.to_numpy(), dtype=np.int64)
    race_day = pd.to_datetime(spine["race_date"]).to_numpy().astype("datetime64[D]")
    r_day = race_day.astype(np.int64)
    known = r_code >= 0
    r_key = (np.where(known, r_code, 0) << _DAY_BITS) + r_day
    first = np.searchsorted(key, np.where(known, r_code, 0) << _DAY_BITS, side="left")
    upto = np.searchsorted(key, r_key, side="left")
    before = np.where(known, upto - first, 0)

    out: dict[str, pa.Array] = {
        "race_id": pa.array(spine["race_id"].to_numpy(dtype=object), pa.string()),
        "horse_id": horse_ids,
    }
    for k in range(1, SLOTS + 1):
        has_k = before >= k
        at = np.where(has_k, upto - k, 0)
        taken = work.take(pa.array(at, pa.int64(), mask=~has_k))
        for field, (stored, _, kind) in FIELDS.items():
            if stored is None:
                gap = r_day - (w_day[at] if len(w_day) else 0)
                values = pa.array(gap, pa.int64(), mask=~has_k)
            else:
                values = taken[stored].combine_chunks().cast(kind)
            out[f"{BLOCK}_{k}_{field}"] = values
    for window in WINDOWS:
        since = np.searchsorted(key, r_key - window, side="left")
        out[f"{BLOCK}_n_{window}d"] = pa.array(np.where(known, upto - since, 0), pa.int64())
    # 00:00 Asia/Tokyo of race_date as a naive UTC clock, then tagged UTC
    local = pd.Series(race_day).dt.tz_localize(TOKYO)
    midnight = local.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    naive = pa.array(midnight.astype("datetime64[us]"), pa.timestamp("us"))
    out[AVAIL] = naive.cast(pa.timestamp("us", tz="UTC"))
    has = before > 0
    out[FLAG] = pa.array(has.astype(np.int8), pa.int8())
    starts = _coverage_starts()
    covered_any = np.zeros(n, dtype=bool)
    for pair, name in COVERED.items():
        covered = r_day > starts[pair] if pair in starts else np.zeros(n, dtype=bool)
        covered_any |= covered
        out[name] = pa.array(covered.astype(np.int8), pa.int8())
    # the reason a runner has no counting workout, the first that holds
    asked = horse_ids.filter(pa.array(known & ~has & covered_any))
    earlier = _before_window(year, pc.unique(asked))
    in_earlier = pc.fill_null(pc.is_in(horse_ids, value_set=earlier), False)
    before_read = np.asarray(in_earlier.to_numpy(zero_copy_only=False), dtype=bool)
    reason = np.select(
        [has, ~known, ~covered_any, before_read],
        [None, "no_horse_id", "not_covered", "before_window"],
        default="no_workout",
    )
    out[MISSING] = pa.array(reason, pa.string())
    count("runners_with_workouts", int(has.sum()))
    count("runners", n)
    return pa.table(out, schema=_schema())


BLOCKS = (
    Block(
        name=BLOCK,
        panel="runners",
        rule="avail",
        sources=("jravan",),
        build=_build,
        columns=_columns,
    ),
)
