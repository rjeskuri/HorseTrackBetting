"""The concept `workouts` (#1237; docs/feature-spec.md 1.1 to 1.5 and 2.4): volume and recency of
the JRA-VAN workouts, their times against a walk-forward par, JRDB's training evaluations one-hot,
and the preparation against the trainer's decayed pattern.

Inputs: the JRA-VAN workouts (the #229 table `processed/jravan/workouts.parquet`, read year by year
through `spec.read_year`, holdout days dropped in the scan, column-scoped); the frame block
`jv_workouts` (#1197) for its coverage columns `jv_workouts_covered_<centre>_<course>` and
`jv_workouts_missing` (#1206), whose rules this module follows; the runners block `card`
(`trainer_code`, `is_scratched`); the blocks `jrdb_cyb` and `jrdb_cha`.

A workout counts for a race when it is dated before the race date (the block's rule: published at
00:00 JST of the day after it), so no race-day field enters and T-3 equals T-10. As in the block,
a row's history is read from 1 January of the year before its race.

- `wk_n_14d`, `wk_n_28d`, `wk_n_56d`: the counting workouts with 1 <= days_before <= N. A window
  is observed when the source covers its first day (the earliest coverage start over the four
  centre-courses, `blocks.workouts._coverage_starts`, is on or before race_date - N): an observed
  window without a workout is 0, an unobserved one NaN `source_not_yet_existing`.
- `wk_days_since_last`: race_date minus the newest counting workout's date.
- `wk_courses_covered`: the exposure, the sum of the block's four covered columns (0 to 4).
- `wk_ff_vs_par_*`, `wk_time_vs_par_*`: `final_furlong_s` and `split_first_s` minus the par, in
  seconds (negative: faster). The par of a workout for a race on day d is the mean time of every
  stored workout dated before d of the same centre, course (hill, wood) and season of the year
  (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov, by the workout's month), and for the overall time the same
  number of furlongs; the times are summed in integer tenths, so a par is exact and independent of
  the read's order. The table has no track-condition column, so no condition enters. Latest: the
  newest counting workout; best: the fastest over the last `RECENT_DAYS`; trend: over the same
  window, the newest valued workout minus the mean of the earlier ones (negative: getting faster),
  `structurally_undefined` with fewer than two.
- `wk_n_28d_vs_trainer`, `wk_ff_vs_par_vs_trainer`: `wk_n_28d` (and `wk_ff_vs_par_best`) minus the
  trainer's (card `trainer_code`) decayed mean of the same feature over his non-scratched runners of
  the `TRAINER_LOOKBACK_DAYS` before the race day (earlier race days only), each at its own race,
  weighted 0.5 ** (days / `TRAINER_HALF_LIFE_DAYS`); a runner without a value never counts.
- `ONE_HOT`: JRDB's CYB training evaluation and CHA effort, 1.0 for the printed code, 0.0 for the
  others; availability and reasons as the `jrdb` concept's (`jrdb_<fam>_avail_utc` at or before the
  decision time).

Missing values (spec 1.2), first match: the row is not in the block `build_failure`; an unset
horse_id (JV-Data's all zeros) or none `history_absent`; the source does not cover the window or
the race date `source_not_yet_existing`; the block's `before_window` (a workout before the read)
`history_absent` for the features of the newest workout (the counts stay observed, 0); a covered
window without a workout `observed_absence`; a workout without the time `not_published`, without a
par yet `source_not_yet_existing`.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import horsetrack.core.eval.holdout as holdout
from horsetrack.countries.japan.features import jrdb
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.frame.blocks.card import BLOCKS as CARD_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import UNSET_HORSE_ID
from horsetrack.countries.japan.frame.blocks.workouts import BLOCKS as JV_BLOCKS
from horsetrack.countries.japan.frame.blocks.workouts import COVERED as JV_COVERED
from horsetrack.countries.japan.frame.blocks.workouts import MISSING as JV_MISSING
from horsetrack.countries.japan.frame.blocks.workouts import TABLE, _coverage_starts
from horsetrack.countries.japan.frame.spec import KEYS, add_input, block_file, frame_dir, read_year

NAME = "workouts"
COUNTRY = "japan"
WINDOWS = (14, 28, 56)
RECENT_DAYS = 28  # the window of best and trend
TRAINER_HALF_LIFE_DAYS = 180.0
TRAINER_LOOKBACK_DAYS = 730
ROW_COLUMNS = (*KEYS, "race_date", "post_utc")
JV_BLOCK = JV_BLOCKS[0]
CARD_BLOCK = next(b for b in CARD_BLOCKS if b.name == "card")
CENTRE_CODE = {"miho": 0, "ritto": 1}
COURSE_CODE = {"hill": 0, "wood": 1}
ONE_HOT: dict[str, dict[str, str]] = {
    "jrdb_cyb_training_eval": {c: f"wk_cyb_training_eval_{c}" for c in ("1", "2", "3")},
    "jrdb_cha_effort": {c: f"wk_cha_effort_{c}" for c in ("all_out", "strong", "easy", "other")},
}
_CHA_SINCE = date(
    1900, 1, 1
)  # CHA: no coverage start is declared; an unprinted row is not_published
_DAY_BITS = 20  # a group or horse code above the day number in a sort key (days < 2**20)
_REF_DAY = (date(2000, 1, 1) - date(1970, 1, 1)).days  # the decay's reference (any fixed day)
U, A, NP = Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT, Reason.NOT_PUBLISHED
NE, NY, OA = Reason.SOURCE_NOT_YET_EXISTING, Reason.NOT_YET_AVAILABLE, Reason.OBSERVED_ABSENCE
BF = Reason.BUILD_FAILURE

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_JV_IN = ("jravan:workouts", "frame:spine", "frame:jv_workouts")
_TRAINER_IN = (*_JV_IN, "frame:card")
_RULE = (
    "jravan workouts: a workout counts only when dated before race_date (published (workout_date "
    "+ 1 day) 00:00 JST, the jv_workouts rule); no race-day field, so T-3 equals T-10; holdout "
    "days are dropped in the scan"
)
_ERA = (
    "JRA-VAN workouts from each centre-course's coverage start (the earliest stored workout, "
    "jv_workouts_covered_*); no track condition in the table"
)
_SECONDS = "none: seconds against par (spec 1.3, signed differences kept in their units)"
_PAR = (
    "the par: the mean time of every stored workout dated before the race date of the same "
    "centre, course and season (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov), the overall time also of the "
    "same furlongs (walk-forward only)"
)
_COUNT_REASONS = frozenset({A, NE})
_WORKOUT_REASONS = frozenset({A, NE, OA, NP, BF})


def _feature(
    name: str,
    formula: str,
    reasons: frozenset[Reason],
    *,
    inputs: tuple[str, ...] = _JV_IN,
    availability: str = _RULE,
    transform: str = _SECONDS,
    era_note: str = _ERA,
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=inputs,
        availability=availability,
        reasons=reasons,
        transform=transform,
        era_note=era_note,
    )


def _features() -> tuple[Feature, ...]:
    out = [
        _feature(
            f"wk_n_{n}d",
            f"the counting workouts with 1 <= days_before <= {n}, any centre and course; 0 in an "
            "observed window without one",
            _COUNT_REASONS,
            transform="none: a count",
        )
        for n in WINDOWS
    ]
    out.append(
        _feature(
            "wk_days_since_last",
            "race_date minus the newest counting workout's date, in days",
            _WORKOUT_REASONS,
            transform="none: days",
        )
    )
    out.append(
        _feature(
            "wk_courses_covered",
            "the exposure: how many of miho and ritto x hill and wood the source covers at the "
            "race date (the sum of jv_workouts_covered_*)",
            frozenset({BF}),
            inputs=("frame:spine", "frame:jv_workouts"),
            transform="none: a count 0 to 4",
        )
    )
    for stem, column in (("ff", "final_furlong_s"), ("time", "split_first_s")):
        out += [
            _feature(
                f"wk_{stem}_vs_par_latest",
                f"{column} of the newest counting workout minus its par; {_PAR}",
                _WORKOUT_REASONS,
            ),
            _feature(
                f"wk_{stem}_vs_par_best",
                f"the fastest {column} minus par over the counting workouts of the last "
                f"{RECENT_DAYS} days; {_PAR}",
                _WORKOUT_REASONS,
            ),
            _feature(
                f"wk_{stem}_vs_par_trend",
                f"over the counting workouts of the last {RECENT_DAYS} days with a value, the "
                f"newest {column} minus par less the mean of the earlier ones (negative: getting "
                f"faster); structurally_undefined with fewer than two; {_PAR}",
                _WORKOUT_REASONS | {U},
            ),
        ]
    decay = (
        f"the trainer's (card trainer_code) mean over his non-scratched runners of the "
        f"{TRAINER_LOOKBACK_DAYS} days before the race day (earlier race days only), each at its "
        f"own race, weighted 0.5 ** (days / {TRAINER_HALF_LIFE_DAYS:g}) (TRAINER_HALF_LIFE_DAYS); "
        "a runner without a value never counts; no earlier runner with one: "
        "structurally_undefined"
    )
    out += [
        _feature(
            "wk_n_28d_vs_trainer",
            f"wk_n_28d minus {decay}",
            _COUNT_REASONS | {U, BF},
            inputs=_TRAINER_IN,
            transform="none: workouts against the trainer's pattern",
        ),
        _feature(
            "wk_ff_vs_par_vs_trainer",
            f"wk_ff_vs_par_best minus {decay}",
            _WORKOUT_REASONS | {U},
            inputs=_TRAINER_IN,
        ),
    ]
    for column, codes in ONE_HOT.items():
        fam = column.split("_")[1]
        for code, name in codes.items():
            out.append(
                _feature(
                    name,
                    f"1 where {column} is {code!r}, 0 where it is another code (one-hot, spec "
                    "1.3); not_published where the family did not print the runner or the item "
                    "is blank",
                    frozenset({NP, NY, NE, BF}),
                    inputs=("frame:spine", f"frame:jrdb_{fam}"),
                    availability=(
                        f"jrdb_{fam}_avail_utc at or before the decision time, post_utc minus 3 or "
                        "10 minutes (00:00 JST of the race day without a post time), else "
                        "not_yet_available"
                    ),
                    transform="none: 0 or 1",
                    era_note=f"JRDB {fam.upper()} (the jrdb_{fam} block's coverage)",
                )
            )
    return tuple(out)


FEATURES = _features()

# ---------------------------------------------------------------------------------------------
# The par
# ---------------------------------------------------------------------------------------------


def _days(values: object) -> np.ndarray:
    """Dates as days since the epoch (int64)."""
    return pd.to_datetime(pd.Series(values)).to_numpy().astype("datetime64[D]").astype(np.int64)


def _years(day: np.ndarray) -> np.ndarray:
    return day.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970


def _jan_first(year: np.ndarray) -> np.ndarray:
    return (year - 1970).astype("datetime64[Y]").astype("datetime64[D]").astype(np.int64)


def _groups(
    centre: object, course: object, furlongs: object, day: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each workout's par group: final furlong (centre x course x season) and overall time (also
    furlongs); -1 for a centre or course outside the four centre-courses."""
    c = pd.Series(centre, dtype=object).map(CENTRE_CODE).to_numpy(dtype=float)
    k = pd.Series(course, dtype=object).map(COURSE_CODE).to_numpy(dtype=float)
    month = day.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64) % 12 + 1
    season = (month % 12) // 3
    ok = ~np.isnan(c) & ~np.isnan(k)
    g_ff = np.where(ok, (np.nan_to_num(c) * 2 + np.nan_to_num(k)) * 4 + season, -1)
    f = pd.to_numeric(pd.Series(furlongs)).to_numpy(dtype=float, na_value=np.nan)
    f_code = np.where(np.isnan(f), 0, np.clip(np.nan_to_num(f), 0, 126) + 1)
    g_t = np.where(ok, g_ff * 128 + f_code, -1)
    return g_ff.astype(np.int64), g_t.astype(np.int64)


@dataclass(frozen=True)
class _Par:
    """A walk-forward par: per group, the cumulative sum of the times (integer tenths) and their
    count over the days, so the par of a group on day d takes only the days before d."""

    key: np.ndarray  # (group << _DAY_BITS) + day, ascending
    total: np.ndarray  # inclusive cumulative sum within the group, tenths
    count: np.ndarray

    @classmethod
    def fit(cls, group: np.ndarray, day: np.ndarray, total: np.ndarray, count: np.ndarray) -> _Par:
        frame = pd.DataFrame({"g": group, "day": day, "total": total, "count": count})
        frame = frame[frame["g"] >= 0]
        if frame.empty:
            empty = np.zeros(0, dtype=np.int64)
            return cls(empty, empty, empty)
        frame = frame.groupby(["g", "day"], sort=True).sum().reset_index()
        cumulative = frame.groupby("g")[["total", "count"]].cumsum()
        key = (frame["g"].to_numpy(dtype=np.int64) << _DAY_BITS) + frame["day"].to_numpy(np.int64)
        return cls(
            key,
            cumulative["total"].to_numpy(dtype=np.int64),
            cumulative["count"].to_numpy(dtype=np.int64),
        )

    def at(self, group: np.ndarray, day: np.ndarray) -> np.ndarray:
        """The par in seconds of `group` for a race on `day` (NaN with no earlier workout)."""
        out = np.full(len(group), np.nan)
        if len(self.key) == 0 or len(group) == 0:
            return out
        g = np.maximum(group, 0)
        idx = np.searchsorted(self.key, (g << _DAY_BITS) + day, side="left")
        start = np.searchsorted(self.key, g << _DAY_BITS, side="left")
        prev = np.maximum(idx - 1, 0)
        seen = (group >= 0) & (idx > start)
        n = np.where(seen, self.count[prev], 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            par = np.where(n > 0, self.total[prev] / np.maximum(n, 1) / 10.0, np.nan)
        return np.where(seen, par, out)


_PAR_COLUMNS = ["workout_date", "centre", "course", "furlongs", "final_furlong_s", "split_first_s"]


def _tenths(values: pa.ChunkedArray) -> pa.ChunkedArray:
    return pc.cast(pc.round(pc.multiply(values, 10.0)), pa.int64())


def _daily(read: pa.Table) -> pd.DataFrame:
    """A year's workouts summed per (centre, course, furlongs, day), times in integer tenths."""
    table = pa.table(
        {
            "centre": read["centre"],
            "course": read["course"],
            "furlongs": read["furlongs"],
            "day": pc.cast(read["workout_date"], pa.int32()),
            "ff": _tenths(read["final_furlong_s"]),
            "t": _tenths(read["split_first_s"]),
        }
    )
    aggregates = [("ff", "sum"), ("ff", "count"), ("t", "sum"), ("t", "count")]
    return table.group_by(["centre", "course", "furlongs", "day"]).aggregate(aggregates).to_pandas()


@dataclass(frozen=True)
class _Workouts:
    """The rows' horses' workouts sorted by (horse, day, time, ...) and the two pars."""

    code: np.ndarray
    day: np.ndarray
    ff: np.ndarray
    time: np.ndarray
    g_ff: np.ndarray
    g_t: np.ndarray
    par_ff: _Par
    par_t: _Par


def _read_workouts(
    horses: pa.Array, horse_from: int, last_year: int, first: int | None
) -> _Workouts:
    """Every year from the first covered one (`first`) or `horse_from` to `last_year`: the par's
    daily sums from all horses, and from `horse_from` on the workouts of `horses`."""
    start = horse_from if first is None else min(first, horse_from)
    daily, own = [], []
    for year in range(start, last_year + 1):
        mine = year >= horse_from and len(horses) > 0
        columns = [*_PAR_COLUMNS, *(("horse_id", "workout_time") if mine else ())]
        read = read_year(TABLE, columns=columns, year=year, source="jravan", start=date.min)
        if first is not None and year >= first:
            daily.append(_daily(read))
        if mine:
            keep = pc.fill_null(pc.is_in(read["horse_id"], value_set=horses), False)
            own.append(read.filter(keep))
        del read
    sums = pd.concat(daily, ignore_index=True) if daily else None
    if sums is None or sums.empty:
        empty = _Par.fit(*(np.zeros(0, dtype=np.int64),) * 4)
        par_ff = par_t = empty
    else:
        day = sums["day"].to_numpy(dtype=np.int64)
        g_ff, g_t = _groups(sums["centre"], sums["course"], sums["furlongs"], day)
        sums_of = ("ff_sum", "ff_count", "t_sum", "t_count")
        number = {c: sums[c].fillna(0).to_numpy(dtype=np.int64) for c in sums_of}
        par_ff = _Par.fit(g_ff, day, number["ff_sum"], number["ff_count"])
        par_t = _Par.fit(g_t, day, number["t_sum"], number["t_count"])
    columns = ["horse_id", "workout_time", *_PAR_COLUMNS]
    if own:
        table = pa.concat_tables(own).select(columns)
    else:
        schema = pa.schema(
            [
                ("horse_id", pa.string()),
                ("workout_time", pa.string()),
                ("workout_date", pa.date32()),
                ("centre", pa.string()),
                ("course", pa.string()),
                ("furlongs", pa.int64()),
                ("final_furlong_s", pa.float64()),
                ("split_first_s", pa.float64()),
            ]
        )
        table = schema.empty_table()
    keyed = table.append_column("_code", pc.index_in(table["horse_id"], value_set=horses))
    keyed = keyed.append_column("_time", pc.fill_null(keyed["workout_time"], ""))
    keyed = keyed.filter(pc.and_(pc.is_valid(keyed["_code"]), pc.is_valid(keyed["workout_date"])))
    order = pc.sort_indices(
        keyed,
        sort_keys=[
            ("_code", "ascending"),
            ("workout_date", "ascending"),
            ("_time", "ascending"),
            ("centre", "ascending"),
            ("course", "ascending"),
            ("furlongs", "ascending"),
        ],
    )
    work = keyed.take(order).to_pandas()
    day = _days(work["workout_date"]) if len(work) else np.zeros(0, dtype=np.int64)
    g_ff, g_t = _groups(work["centre"], work["course"], work["furlongs"], day)
    return _Workouts(
        code=work["_code"].to_numpy(dtype=np.int64),
        day=day,
        ff=pd.to_numeric(work["final_furlong_s"]).to_numpy(dtype=float, na_value=np.nan),
        time=pd.to_numeric(work["split_first_s"]).to_numpy(dtype=float, na_value=np.nan),
        g_ff=g_ff,
        g_t=g_t,
        par_ff=par_ff,
        par_t=par_t,
    )


# ---------------------------------------------------------------------------------------------
# Per runner: volume, recency and times against par
# ---------------------------------------------------------------------------------------------


@dataclass
class _Vs:
    """A time against par per runner: latest, best and trend, each with its reason (None where
    the value is present or the reason is the runner's)."""

    latest: np.ndarray
    latest_why: np.ndarray
    best: np.ndarray
    best_why: np.ndarray
    trend: np.ndarray
    valued: np.ndarray  # the workouts of the window with a value


def _against_par(
    x: np.ndarray, group: np.ndarray, par: _Par, w: np.ndarray, race_day: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Workouts `w` against their par for races on `race_day`, with the reason of a NaN."""
    par_at = par.at(group[w], race_day)
    value = x[w] - par_at
    why = np.where(np.isnan(x[w]), NP.value, np.where(np.isnan(par_at), NE.value, None))
    return value, np.where(np.isnan(value), why, None)


def _vs_par(
    x: np.ndarray,
    group: np.ndarray,
    par: _Par,
    r_day: np.ndarray,
    has: np.ndarray,
    upto: np.ndarray,
    rep: np.ndarray,
    pair_w: np.ndarray,
    newest_pair: np.ndarray,
) -> _Vs:
    n = len(r_day)
    latest = np.full(n, np.nan)
    latest_why = np.full(n, None, dtype=object)
    rows = np.flatnonzero(has)
    value, why = _against_par(x, group, par, upto[rows] - 1, r_day[rows])
    latest[rows], latest_why[rows] = value, why
    # the recent window: best, trend and the reason when none has a value
    value, why = _against_par(x, group, par, pair_w, r_day[rep])
    best = np.full(n, np.nan)
    np.fmin.at(best, rep, value)
    best_why = np.full(n, None, dtype=object)
    in_window = newest_pair >= 0
    best_why[in_window] = why[newest_pair[in_window]]
    ok = ~np.isnan(value)
    r, v = rep[ok], value[ok]
    valued = np.bincount(r, minlength=n)
    total = np.bincount(r, weights=v, minlength=n)
    newest = np.full(n, np.nan)
    if len(r):
        last = np.append(r[1:] != r[:-1], True)
        newest[r[last]] = v[last]  # each row's pairs run oldest first
    with np.errstate(invalid="ignore", divide="ignore"):
        trend = np.where(valued >= 2, newest - (total - newest) / (valued - 1), np.nan)
    return _Vs(latest, latest_why, best, best_why, trend, valued)


@dataclass
class _Prep:
    """The JRA-VAN values per runner (NaN where not observed), before the block's reasons."""

    counts: dict[int, np.ndarray]
    covered: dict[int, np.ndarray]  # each window observed
    has: np.ndarray  # a counting workout within the read
    days_since: np.ndarray
    in_window: np.ndarray  # workouts of the recent window
    ff: _Vs
    time: _Vs


def _prep(r_code: np.ndarray, r_day: np.ndarray, w: _Workouts, first_start: int | None) -> _Prep:
    """Volume, recency and times against par of the runners (horse code, -1 unknown; race day)."""
    n = len(r_day)
    known = r_code >= 0
    code = np.where(known, r_code, 0)
    key = (w.code << _DAY_BITS) + w.day
    base = code << _DAY_BITS

    def at(day: np.ndarray) -> np.ndarray:
        return np.searchsorted(key, base + day, side="left")

    start = _jan_first(_years(r_day) - 1)  # the block's read: 1 January of the year before
    upto, first = at(r_day), at(start)
    has = known & (upto > first)
    counts, covered = {}, {}
    for window in (*WINDOWS, RECENT_DAYS):
        observed = (
            known
            & (first_start is not None)
            & ((first_start if first_start is not None else 0) <= r_day - window)
        )
        covered[window] = observed
        counts[window] = np.where(observed, upto - at(r_day - window), np.nan).astype(float)
    latest_day = w.day[np.maximum(upto - 1, 0)] if len(w.day) else np.zeros(n, dtype=np.int64)
    days_since = np.where(has, r_day - latest_day, np.nan).astype(float)
    # every (runner, workout of its recent window) pair, oldest first per runner
    lo = at(r_day - RECENT_DAYS)
    size = np.where(known & covered[RECENT_DAYS], upto - lo, 0)
    rep = np.repeat(np.arange(n), size)
    offsets = np.arange(len(rep)) - np.repeat(np.cumsum(size) - size, size)
    pair_w = np.repeat(lo, size) + offsets
    newest_pair = np.where(size > 0, np.cumsum(size) - 1, -1)
    common = (r_day, has, upto, rep, pair_w, newest_pair)
    return _Prep(
        counts=counts,
        covered=covered,
        has=has,
        days_since=days_since,
        in_window=size,
        ff=_vs_par(w.ff, w.g_ff, w.par_ff, *common),
        time=_vs_par(w.time, w.g_t, w.par_t, *common),
    )


# ---------------------------------------------------------------------------------------------
# The frame blocks
# ---------------------------------------------------------------------------------------------


def _block_rows(block: object, years: list[int], columns: list[str], *, required: bool) -> list:
    """`columns` of `block`'s files of `years` as pandas frames (a missing optional file: none)."""
    from horsetrack.countries.japan.features import form as form_feat

    name = block.name  # type: ignore[attr-defined]
    overlay = form_feat.get_live_block_overlay(name)
    frames = []
    for year in years:
        path = frame_dir() / block_file(block, year)  # type: ignore[arg-type]
        if not path.is_file():
            if required and overlay is None:
                build = f"horsetrack japan frame build --year {year} --block {name}"
                raise FileNotFoundError(f"{path} is missing: `{build}`")
            continue
        add_input(path)
        names = set(pq.read_schema(path).names)
        frames.append(pq.read_table(path, columns=[c for c in columns if c in names]).to_pandas())
    if overlay is not None and not overlay.empty:
        ov = overlay.copy()
        ov_years = ov["race_id"].astype(str).str.split(":").str[1].str[:4]
        ov = ov.loc[ov_years.isin({str(y) for y in years})].copy()
        if not ov.empty:
            for col_req in columns:
                if col_req not in ov.columns:
                    ov[col_req] = np.nan
            frames.append(ov[columns])
    return frames


def _aligned(frames: list, keys: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The frames' `columns` aligned to `keys` (missing rows: null)."""
    if not frames:
        return keys.reindex(columns=[*KEYS, *columns])
    found = pd.concat(frames, ignore_index=True).astype({k: str for k in KEYS})
    found = found.reindex(columns=[*KEYS, *columns]).drop_duplicates(list(KEYS), keep="last")
    return keys.merge(found, on=list(KEYS), how="left")


def _one_hot(rows: pd.DataFrame, decision: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The ONE_HOT features of `rows`, per family read as the `jrdb` concept reads it."""
    n = len(rows)
    out = {
        name: (np.full(n, np.nan), np.full(n, None, dtype=object))
        for codes in ONE_HOT.values()
        for name in codes.values()
    }
    years = _years(_days(rows["race_date"]))
    for year in sorted(set(years.tolist())):
        where = np.flatnonzero(years == year)
        sp = jrdb._spine(rows.iloc[where], decision)
        for fam in ("cyb", "cha"):
            columns = [c for c in ONE_HOT if c.startswith(f"jrdb_{fam}_")]
            since = jrdb.COVERAGE.get(fam, _CHA_SINCE)
            src = jrdb._source(fam, year, columns, sp.index, sp.at, sp.day, frozenset(), since)
            for column in columns:
                item = jrdb._item(src, column)
                code = jrdb._code(item)
                for value, name in ONE_HOT[column].items():
                    hot = (code == value).fillna(False).to_numpy(dtype=bool).astype(float)
                    out[name][0][where] = np.where(item.ok, hot, np.nan)
                    out[name][1][where] = item.reason
    return out


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _trainer_mean(
    t_code: np.ndarray,
    t_day: np.ndarray,
    t_value: np.ndarray,
    q_code: np.ndarray,
    q_day: np.ndarray,
) -> np.ndarray:
    """Per query (trainer, day), the decayed mean of the trainer's values of the
    TRAINER_LOOKBACK_DAYS before the day (NaN with none). The runners are summed per trainer in
    their order, so a query's sum is the same whichever other trainers are in the build."""
    out = np.full(len(q_code), np.nan)
    if len(t_code) == 0 or len(q_code) == 0:
        return out
    order = np.lexsort((t_day, t_code))
    code, day, value = t_code[order], t_day[order], t_value[order]
    weight = np.exp2((day - _REF_DAY) / TRAINER_HALF_LIFE_DAYS)
    frame = pd.DataFrame({"code": code, "w": weight, "wv": weight * value})
    cumulative = frame.groupby("code")[["w", "wv"]].cumsum()
    cw, cwv = cumulative["w"].to_numpy(), cumulative["wv"].to_numpy()
    key = (code << _DAY_BITS) + day
    q = np.maximum(q_code, 0) << _DAY_BITS
    start = np.searchsorted(key, q, side="left")
    hi = np.searchsorted(key, q + q_day, side="left")
    lo = np.searchsorted(key, q + q_day - TRAINER_LOOKBACK_DAYS, side="left")

    def upto(k: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.where(k > start, c[np.maximum(k - 1, 0)], 0.0)

    mass = upto(hi, cw) - upto(lo, cw)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (upto(hi, cwv) - upto(lo, cwv)) / mass
    return np.where((q_code >= 0) & (hi > lo), mean, out)


def _with(values: np.ndarray, reasons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    return values, np.where(np.isnan(values), reasons, None).astype(object)


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The workout features of `rows` (keys, race_date, post_utc) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the workouts rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    keys = rows.loc[:, list(KEYS)].astype(str).reset_index(drop=True)
    horse = rows["horse_id"]
    unset = (horse.isna() | horse.astype(str).str.contains(UNSET_HORSE_ID, regex=True)).to_numpy(
        dtype=bool
    )
    r_day = _days(rows["race_date"])
    years = sorted(set(_years(r_day).tolist())) or [last_year]
    min_year = years[0]

    # the block: coverage and the reason a runner has no counting workout
    jv_columns = [*JV_COVERED.values(), JV_MISSING]
    jv = _aligned(
        _block_rows(JV_BLOCK, years, [*KEYS, *jv_columns], required=True), keys, jv_columns
    )
    in_block = jv[list(JV_COVERED.values())].notna().all(axis=1).to_numpy(dtype=bool)
    courses = jv[list(JV_COVERED.values())].apply(pd.to_numeric).sum(axis=1).to_numpy(float)
    why_missing = jv[JV_MISSING].astype(object).where(jv[JV_MISSING].notna(), None).to_numpy()

    # the trainers: the card of the rows' years and the two before
    card_columns = ["trainer_code", "is_scratched"]
    card_years = list(range(min_year - 2, max(years) + 1))
    card_frames = [
        f
        for y in card_years
        for f in _block_rows(CARD_BLOCK, [y], [*KEYS, *card_columns], required=y in years)
    ]
    card = (
        pd.concat(card_frames, ignore_index=True).astype({k: str for k in KEYS})
        if card_frames
        else pd.DataFrame(columns=[*KEYS, *card_columns])
    )
    card = card.drop_duplicates(list(KEYS))
    own = keys.merge(card, on=list(KEYS), how="left")
    trainer = own["trainer_code"].astype(object).where(own["trainer_code"].notna(), None)
    wanted = {t for t in trainer.tolist() if t is not None}
    scratched = card["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    earlier = card.loc[~scratched & card["trainer_code"].isin(wanted)].copy()
    earlier_day = _days(earlier["race_id"].str.split(":").str[1])
    keep = (earlier_day < (r_day.max() if n else 0)) & (
        earlier_day >= _jan_first(np.array(min_year - 2))
    )
    keep &= earlier["horse_id"].notna().to_numpy(dtype=bool)
    held = {
        d
        for d in set(earlier_day[keep].tolist())
        if holdout.is_holdout_day(COUNTRY, date.fromordinal(date(1970, 1, 1).toordinal() + d))
    }
    keep &= ~np.isin(earlier_day, list(held))
    earlier, earlier_day = earlier.loc[keep].reset_index(drop=True), earlier_day[keep]

    # the runners: the rows, then the trainers' other runners
    taken = pd.MultiIndex.from_frame(keys)
    extra = ~pd.MultiIndex.from_frame(earlier[list(KEYS)]).isin(taken)
    all_horse = pd.concat([horse.astype(object), earlier.loc[extra, "horse_id"]], ignore_index=True)
    all_day = np.concatenate([r_day, earlier_day[extra]])
    all_unset = np.concatenate(
        [unset, earlier.loc[extra, "horse_id"].str.contains(UNSET_HORSE_ID, regex=True)]
    ).astype(bool)
    set_ids = all_horse[~all_unset].astype(str)
    horses = pc.unique(pa.array(sorted(set(set_ids)), pa.string()))
    all_code = np.full(len(all_horse), -1, dtype=np.int64)
    found = pc.index_in(pa.array(set_ids.tolist(), pa.string()), value_set=horses)
    all_code[~all_unset] = np.asarray(pc.fill_null(found, -1).to_numpy(), dtype=np.int64)

    starts = _coverage_starts()
    first_start = min(starts.values()) if starts else None
    first_year = int(_years(np.array([first_start]))[0]) if first_start is not None else None
    horse_from = int(_years(np.array([all_day.min()]))[0]) - 1 if len(all_day) else min_year - 1
    work = _read_workouts(horses, horse_from, max(years), first_year)
    prep = _prep(all_code, all_day, work, first_start)

    # the trainers' decayed patterns over the runners of earlier days
    runner_trainer = pd.concat(
        [trainer, earlier.loc[extra, "trainer_code"].astype(object)], ignore_index=True
    )
    eligible = np.concatenate(
        [
            ~own["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
            & trainer.notna().to_numpy(dtype=bool),
            np.ones(int(extra.sum()), dtype=bool),
        ]
    )
    t_codes = pd.factorize(runner_trainer)[0].astype(np.int64)
    eligible &= t_codes >= 0

    def vs_trainer(values: np.ndarray) -> np.ndarray:
        ok = eligible & ~np.isnan(values)
        mean = _trainer_mean(t_codes[ok], all_day[ok], values[ok], t_codes[:n], r_day)
        return values[:n] - mean

    n28 = prep.counts[28][:n]
    ff_best = prep.ff.best[:n]
    n28_t = vs_trainer(prep.counts[28])
    ff_t = vs_trainer(prep.ff.best)

    # the reasons
    absent = unset | (why_missing == "no_horse_id")
    base = np.select(
        [~in_block, absent, why_missing == "not_covered", why_missing == "before_window"],
        [BF.value, A.value, NE.value, A.value],
        OA.value,
    ).astype(object)

    def count_why(window: int) -> np.ndarray:
        return np.select([absent, ~prep.covered[window][:n]], [A.value, NE.value], NE.value)

    def latest_why(vs: _Vs) -> np.ndarray:
        return np.where(prep.has[:n] & ~absent, vs.latest_why[:n], base)

    window = prep.in_window[:n]
    window_why = np.select(
        [absent, ~prep.covered[RECENT_DAYS][:n], window == 0],
        [A.value, NE.value, OA.value],
        NE.value,
    ).astype(object)

    def best_why(vs: _Vs) -> np.ndarray:
        return np.where((window > 0) & ~absent, vs.best_why[:n], window_why)

    def trend_why(vs: _Vs) -> np.ndarray:
        return np.where(vs.valued[:n] == 1, U.value, best_why(vs))

    def trainer_why(own_value: np.ndarray, own_why: np.ndarray) -> np.ndarray:
        no_trainer = trainer.isna().to_numpy(dtype=bool)
        return np.select([np.isnan(own_value), no_trainer], [own_why, A.value], U.value).astype(
            object
        )

    def mask(values: np.ndarray) -> np.ndarray:
        return np.where(absent, np.nan, values)

    columns: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for w in WINDOWS:
        columns[f"wk_n_{w}d"] = _with(mask(prep.counts[w][:n]), count_why(w))
    columns["wk_days_since_last"] = _with(mask(prep.days_since[:n]), base)
    columns["wk_courses_covered"] = _with(
        np.where(in_block, courses, np.nan), np.full(n, BF.value, dtype=object)
    )
    for stem, vs in (("ff", prep.ff), ("time", prep.time)):
        columns[f"wk_{stem}_vs_par_latest"] = _with(mask(vs.latest[:n]), latest_why(vs))
        columns[f"wk_{stem}_vs_par_best"] = _with(mask(vs.best[:n]), best_why(vs))
        columns[f"wk_{stem}_vs_par_trend"] = _with(mask(vs.trend[:n]), trend_why(vs))
    columns["wk_n_28d_vs_trainer"] = _with(
        mask(n28_t), trainer_why(mask(n28), columns["wk_n_28d"][1])
    )
    columns["wk_ff_vs_par_vs_trainer"] = _with(
        mask(ff_t), trainer_why(mask(ff_best), columns["wk_ff_vs_par_best"][1])
    )
    columns.update(_one_hot(rows, decision))
    return pd.DataFrame(
        {
            "race_id": keys["race_id"],
            "horse_id": keys["horse_id"],
            **{
                c: column
                for name, (values, reasons) in columns.items()
                for c, column in ((name, values), (name + REASON_SUFFIX, reasons))
            },
        }
    )


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the workouts
    dated before the race day and the frame blocks read."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the workouts live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: chosen by the missing-value study, wave 2
# (#1240, docs/experiments/missing-values-wave2-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
