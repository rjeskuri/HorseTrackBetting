"""Ticket #1237: the concept `workouts` (docs/feature-spec.md 2.4; rules 1.1 to 1.5).

Contract pinned here (the coder follows it):

- `features.workouts` declares `NAME = "workouts"`, `CONCEPT` (a `registry.Concept`, registered
  in `registry.default_registry()`), `TRAINER_HALF_LIFE_DAYS` (the decay of the trainer's
  pattern: an earlier runner weighs 0.5 ** (days from its race_date to the row's race_date /
  TRAINER_HALF_LIFE_DAYS)) and `ONE_HOT`, a dict {frame column: {code: feature name}} of the JRDB
  training evaluations one-hot encoded (spec 1.3), at least `jrdb_cyb_training_eval` and
  `jrdb_cha_effort`, each with two codes or more. History builder `history(year, decision,
  spine)`, live builder `live({"card": <the day's spine rows>}, decision)`, one function as in the
  sibling concepts.
- Inputs: the JRA-VAN workouts (the #229 table `processed/jravan/workouts.parquet`, read through
  the store reader, holdout days dropped) and the frame block `jv_workouts` (#1197, its coverage
  columns `jv_workouts_covered_<centre>_<course>` and `jv_workouts_missing`, #1206); the frame
  blocks `jrdb_cyb` and `jrdb_cha`; for the trainer the runners block `card` (`trainer_code`)
  and/or the long block `runs` (`trainer_code`), both written here, consistent.
- A workout counts for a race when it is dated before the race date (the block's rule): one on
  race day or later never does. No race-day field enters, so T-3 equals T-10.
- Features (float64):
  - `wk_n_14d`, `wk_n_28d`, `wk_n_56d`: the counting workouts with 1 <= days_before <= N (both
    ends inclusive, as the block's counts), any centre and course.
  - `wk_days_since_last`: race_date minus the newest counting workout's date, in days.
  - `wk_courses_covered`: the exposure, how many of the four centre-courses (miho, ritto x hill,
    wood) the source covers at the race date (the block's covered columns), 0 to 4.
  - `wk_ff_vs_par_latest` / `_best` / `_trend` and `wk_time_vs_par_latest` / `_best` / `_trend`:
    the final furlong (`final_furlong_s`) and the overall time (`split_first_s`) minus a par in
    seconds (negative: faster than par). The par is fitted walk-forward only (no workout dated on
    or after the race date ever enters a race's par) and per course (a wood workout never moves a
    hill par). Latest: the newest counting workout; best: the fastest (most negative) of the
    recent workouts; trend: negative when the recent workouts get faster against par, positive
    when slower, NaN `structurally_undefined` with fewer than two.
  - `wk_n_28d_vs_trainer`: `wk_n_28d` minus the trainer's decayed mean of `wk_n_28d` over his
    runners of earlier race days (each at its own race); `wk_ff_vs_par_vs_trainer`: the same for
    `wk_ff_vs_par_best`. A runner of a later day never counts; an earlier runner whose own value
    is missing never counts as zero; no earlier runner with a value: NaN with a declared reason.
  - One-hot (`ONE_HOT`): 1.0 for the printed code's feature, 0.0 for the other codes of the
    column; NaN `not_published` where the family did not print the runner (`has_jrdb_<fam>` 0)
    or the item is blank; NaN `not_yet_available` where `jrdb_<fam>_avail_utc` is after the
    decision time.
- Missing values (spec 1.2): a covered window with no workout is an observed 0 (the counts are
  0.0 with no reason; the time features NaN `observed_absence` or `structurally_undefined`); a
  window the source does not cover (`jv_workouts_missing` not_covered) is NaN
  `source_not_yet_existing`, never 0; an unset horse_id (JV-Data's all zeros) is NaN
  `history_absent` for every JRA-VAN feature, never 0.

Gaps the ticket leaves open and these tests do not pin: the par's season grouping and its
estimator (the background here is constant per course, so any location estimator within the
course gives it), the windows of best and trend (every test horse's recent workouts sit within 14
days), and the counts of a `before_window` horse (0 or NaN `history_absent`). The JRA-VAN table
has no track-condition column, so no condition grouping is tested.

Data: synthetic, under tmp (HORSETRACK_DATA_DIR there); the jv_workouts block is built from the
synthetic table by the merged block code (#1197, #1206). Every expected value is worked out by
hand from the rows written here, with `TRAINER_HALF_LIFE_DAYS` and `ONE_HOT` read from the module.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA
from horsetrack.countries.japan.frame.blocks.workouts import BLOCKS as JV_BLOCKS
from horsetrack.countries.japan.frame.spec import block_file, frame_dir

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import workouts
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from form_synth import CARD_SCHEMA, jst, known_from, table, write_runners_block

# The decision times this module pins (#1290 adds BET to the store's; this module pins that BET
# equals T-3 for workouts, the rest is test_feature_bet_decision.py's).
DECISIONS = ("T-3", "T-10")
BET = "BET"
WK = "workouts"
N14, N28, N56 = "wk_n_14d", "wk_n_28d", "wk_n_56d"
DAYS = "wk_days_since_last"
COVERED = "wk_courses_covered"
FF_LATEST, FF_BEST, FF_TREND = "wk_ff_vs_par_latest", "wk_ff_vs_par_best", "wk_ff_vs_par_trend"
T_LATEST, T_BEST, T_TREND = (
    "wk_time_vs_par_latest",
    "wk_time_vs_par_best",
    "wk_time_vs_par_trend",
)
N28_T, FF_T = "wk_n_28d_vs_trainer", "wk_ff_vs_par_vs_trainer"
COUNTS = (N14, N28, N56)
VS_PAR = (FF_LATEST, FF_BEST, FF_TREND, T_LATEST, T_BEST, T_TREND)
TRENDS = (FF_TREND, T_TREND)
TRAINER = (N28_T, FF_T)
JV_FEATURES = (*COUNTS, DAYS, *VS_PAR, *TRAINER)  # built from JRA-VAN workouts
FEATURES = (*COUNTS, DAYS, COVERED, *VS_PAR, *TRAINER)

UNDEF, ABSENT = Reason.STRUCTURALLY_UNDEFINED.value, Reason.HISTORY_ABSENT.value
NOT_PUB, NOT_YET = Reason.NOT_PUBLISHED.value, Reason.NOT_YET_AVAILABLE.value
NOT_EXIST, OBSERVED = Reason.SOURCE_NOT_YET_EXISTING.value, Reason.OBSERVED_ABSENCE.value
TOL = 0.1  # vs-par values: the test horses' own workouts may enter a par of ~40+ background ones

# ---------------------------------------------------------------------------------------------
# The races
# ---------------------------------------------------------------------------------------------

DX = date(2018, 5, 13)  # before any coverage
DY = date(2018, 6, 24)  # 23 days after the earliest coverage start (HW_DAY, miho hill)
D0B, D0A = date(2019, 11, 3), date(2020, 3, 1)  # trainer T's earlier runners
D1 = date(2020, 6, 14)  # the main race day
D3 = date(2020, 7, 5)  # trainer T's runner after D1
D2 = date(2020, 8, 2)
D4 = date(2020, 9, 6)  # trainer T's runner after all of them
RX = "jra:2018-05-13:TOK:05"
RY = "jra:2018-06-24:TOK:05"
R0B, R0A = "jra:2019-11-03:TOK:05", "jra:2020-03-01:NAK:05"
R1, R3, R2, R4 = (
    "jra:2020-06-14:TOK:05",
    "jra:2020-07-05:FKS:05",
    "jra:2020-08-02:NII:05",
    "jra:2020-09-06:NAK:05",
)
HA, HB, HC, HD, HW, HE = (f"20171000{n:02d}" for n in (1, 2, 3, 4, 5, 6))
HL, HQ, HP1, HP2, HX, HY = (f"20172000{n:02d}" for n in (1, 2, 3, 4, 5, 6))
HU = "0000000000"  # JV-Data's unset horse_id
T, U, V, Y = "01001", "01002", "01003", "01004"  # trainer codes
YEARS = (2018, 2019, 2020)


@dataclass(frozen=True)
class Runner:
    race_id: str
    horse_id: str
    horse_no: int
    post: str
    trainer: str

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def key(self) -> tuple[str, str]:
        return (self.race_id, self.horse_id)

    @property
    def starter(self) -> syn.Starter:
        return syn.Starter(self.race_id, self.horse_id, self.horse_no, self.post)


RUNNERS = (
    Runner(RX, HX, 1, "12:15", V),  # 2018: no centre-course covered yet
    Runner(RY, HY, 1, "12:15", Y),  # 14 days observed, 28 and 56 not yet
    Runner(R0B, HP2, 1, "12:15", T),  # 8 workouts in its 28 days
    Runner(R0A, HP1, 1, "12:15", T),  # 2 workouts in its 28 days (one more at 40 days)
    Runner(R1, HA, 1, "12:15", T),  # the volume horse; T's pattern from HP2 and HP1 only
    Runner(R1, HB, 2, "12:15", U),  # wood, getting faster
    Runner(R1, HC, 3, "12:15", U),  # hill, getting slower
    Runner(R1, HD, 4, "12:15", U),  # covered, never worked: an observed zero
    Runner(R1, HW, 5, "12:15", U),  # one workout two years back (before the block's window)
    Runner(R1, HU, 6, "12:15", U),  # unset horse_id
    Runner(R3, HL, 1, "12:30", T),  # T's runner after D1: never in D1's pattern
    Runner(R2, HE, 1, "12:30", V),  # one workout; V's only earlier runner is HX (unobserved)
    Runner(R4, HQ, 1, "12:30", T),  # T's pattern from HP2, HP1, HA and HL
)
BY_KEY = {r.key: r for r in RUNNERS}

# ---------------------------------------------------------------------------------------------
# The workouts (the #229 table)
# ---------------------------------------------------------------------------------------------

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
# the background's times per course: (final furlong, overall, furlongs, 3-furlong split); every
# background workout of a course has exactly these, so its par is these whatever the estimator
PAR = {"hill": (13.0, 54.0, 4, 39.0), "wood": (12.0, 84.0, 6, 38.0)}
PAIRS = (("miho", "hill"), ("miho", "wood"), ("ritto", "hill"), ("ritto", "wood"))
BG_START, BG_END = date(2019, 1, 1), date(2020, 12, 31)


@dataclass(frozen=True)
class W:
    horse_id: str
    day: date
    centre: str
    course: str
    final: float
    overall: float
    time: str = "06:00"

    def row(self) -> dict:
        _, _, furlongs, mid = PAR[self.course]
        return {
            "horse_id": self.horse_id,
            "race_date": self.day,
            "workout_date": self.day,
            "workout_time": self.time,
            "centre": self.centre,
            "course": self.course,
            "furlongs": furlongs,
            "split_first_s": self.overall,
            "split_mid_s": mid,
            "final_furlong_s": self.final,
            "effort": None,
            "partner": None,
        }


def ago(day: date, n: int) -> date:
    return day - timedelta(days=n)


def days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def at_par(horse: str, day: date, centre: str, course: str, time: str = "06:00") -> W:
    final, overall, _, _ = PAR[course]
    return W(horse, day, centre, course, final, overall, time)


def background() -> list[W]:
    """One workout a day per centre-course at the course's par times, 2019 and 2020."""
    return [
        at_par(f"19900000{i:02d}", day, centre, course)
        for day in days(BG_START, BG_END)
        for i, (centre, course) in enumerate(PAIRS, start=1)
    ]


def extremes(start: date, end: date, courses: Iterable[str], tag: int) -> list[W]:
    """Ten very slow workouts a day per centre of `courses`, by horses that never run."""
    return [
        W(f"1991{tag}{j:05d}", day, centre, course, 20.0, 99.0, f"07:{j:02d}")
        for day in days(start, end)
        for centre, course in PAIRS
        if course in courses
        for j in range(10)
    ]


HA_W = (
    W(HA, ago(D1, 65), "miho", "hill", 12.9, 53.9),  # outside 56 days
    W(HA, ago(D1, 56), "miho", "hill", 12.8, 53.8),  # 56: the boundary counts
    W(HA, ago(D1, 25), "miho", "hill", 12.6, 53.4),
    W(HA, ago(D1, 14), "miho", "hill", 12.7, 53.6),  # 14: the boundary counts
    W(HA, ago(D1, 11), "miho", "hill", 12.0, 52.0),  # the best: -1.0 / -2.0
    W(HA, ago(D1, 4), "miho", "hill", 12.4, 53.0),  # the latest: -0.6 / -1.0
    W(HA, D1, "miho", "hill", 11.0, 50.0),  # race day: never
    W(HA, D1 + timedelta(days=3), "miho", "hill", 11.0, 50.0),  # after: never
)
HB_W = (  # miho wood, faster each time: -0.1, -0.4, -0.8 / -0.2, -1.0, -2.0
    W(HB, ago(D1, 13), "miho", "wood", 11.9, 83.8),
    W(HB, ago(D1, 9), "miho", "wood", 11.6, 83.0),
    W(HB, ago(D1, 5), "miho", "wood", 11.2, 82.0),
)
HC_W = (  # ritto hill, slower each time: -0.8, -0.5, -0.1 / -1.6, -1.0, -0.2
    W(HC, ago(D1, 13), "ritto", "hill", 12.2, 52.4),
    W(HC, ago(D1, 9), "ritto", "hill", 12.5, 53.0),
    W(HC, ago(D1, 5), "ritto", "hill", 12.9, 53.8),
)
HW_DAY = date(2018, 6, 1)  # before 1 January of the year before D1: the block's before_window
HW_W = (W(HW, HW_DAY, "miho", "hill", 13.0, 54.0),)  # also miho hill's coverage start
HE_W = (W(HE, ago(D2, 13), "miho", "hill", 12.5, 53.0),)  # -0.5 / -1.0
HY_W = (at_par(HY, ago(DY, 10), "miho", "hill"),)  # after miho hill's coverage start
HP2_W = tuple(at_par(HP2, ago(D0B, n), "ritto", "wood") for n in (27, 24, 21, 17, 14, 10, 7, 3))
HP1_W = tuple(at_par(HP1, ago(D0A, n), "ritto", "hill") for n in (40, 14, 7))
HL_W = (
    *(at_par(HL, ago(D3, n), "ritto", "hill") for n in range(10, 1, -1)),
    W(HL, ago(D3, 1), "ritto", "hill", 12.0, 53.0),  # its best and latest: -1.0 / -1.0
)
HQ_W = tuple(at_par(HQ, ago(D4, n), "ritto", "hill") for n in (17, 10, 3))
HORSES_W = (*HA_W, *HB_W, *HC_W, *HW_W, *HE_W, *HY_W, *HP2_W, *HP1_W, *HL_W, *HQ_W)


def all_workouts() -> list[W]:
    return [*background(), *HORSES_W]


def n_window(horse: str, race_day: date, window: int, ws: Sequence[W] = HORSES_W) -> int:
    """The horse's workouts with 1 <= race_day - workout_date <= window, by hand."""
    return sum(1 for w in ws if w.horse_id == horse and 1 <= (race_day - w.day).days <= window)


# ---------------------------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------------------------

JV = JV_BLOCKS[0]
CYB_TEXT = (
    "training_type", "course_kind", "training_distance", "training_focus", "training_volume",
    "fitness_change", "training_comment", "training_eval",
)  # fmt: skip
CYB_NUMBERS = (
    "course_slope", "course_wood", "course_dirt", "course_turf", "course_pool", "course_jump",
    "course_poly", "workout_index", "fitness_index", "week_before_workout_index",
    "week_before_course",
)  # fmt: skip
CHA_TEXT = ("centre", "course", "effort", "partner")
CHA_NUMBERS = ("split_first_s", "split_mid_s", "final_furlong_s")
UTC = pa.timestamp("us", tz="UTC")

# What JRDB printed, per (family, horse): "first" / "second" (the first or second code of every
# ONE_HOT column of the family), "blank" (printed, the items empty), "late" (the second code,
# stamped after post), absent: not printed.
JRDB = {
    ("cyb", HA): "first",
    ("cyb", HB): "second",
    ("cha", HA): "first",
    ("cha", HB): "blank",
    ("cha", HC): "late",
}


def write_raw(data: Path, ws: Iterable[W]) -> None:
    rows = sorted(
        (w.row() for w in ws), key=lambda r: (r["race_date"], r["horse_id"], r["workout_time"])
    )
    path = data / "processed" / "jravan" / "workouts.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=WORKOUTS_SCHEMA), path)


def spine_rows(year: int) -> list[Runner]:
    order = syn.spine_order(r.starter for r in RUNNERS if r.day.year == year)
    return [BY_KEY[s.key] for s in order]


def write_jv_block(data: Path, year: int) -> None:
    spine = pq.read_table(syn.frame_path(data, "runners", "spine", f"{year}.parquet")).to_pandas()
    built = JV.build(year, spine)
    path = frame_dir() / block_file(JV, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(built if isinstance(built, pa.Table) else pa.Table.from_pandas(built), path)


def write_card_and_runs(data: Path) -> None:
    card = [
        {
            "race_id": r.race_id,
            "horse_id": r.horse_id,
            "post_time_local": r.post,
            "draw": r.horse_no,
            "trainer_key": r.trainer,
            "trainer_code": r.trainer,
            "is_scratched": False,
            "card_avail_utc": jst(ago(r.day, 1), "18:00"),
            "has_card": 1,
        }
        for r in RUNNERS
    ]
    write_runners_block(data, "card", card, CARD_SCHEMA)
    for year in YEARS:
        rows = sorted(
            (
                {
                    "horse_id": r.horse_id,
                    "race_id": r.race_id,
                    "race_date": r.day,
                    "jurisdiction": "jra",
                    "venue": r.race_id.split(":")[2],
                    "race_no": int(r.race_id.split(":")[3]),
                    "field_size": sum(1 for o in RUNNERS if o.race_id == r.race_id),
                    "horse_no": r.horse_no,
                    "trainer_code": r.trainer,
                    "is_scratched": False,
                    "finish_pos": r.horse_no,
                    "avail_utc": known_from(r.day),
                }
                for r in RUNNERS
                if r.day.year == year
            ),
            key=lambda row: (row["horse_id"], row["race_date"], row["race_id"]),
        )
        path = syn.frame_path(data, "long", "runs", f"{year}.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table(rows, RUNS_SCHEMA), path)


def one_hot_columns(fam: str) -> list[str]:
    return [c for c in workouts.ONE_HOT if c.startswith(f"jrdb_{fam}_")]


def code_of(column: str, plan: str | None) -> str | None:
    codes = list(workouts.ONE_HOT[column])
    return {"first": codes[0], "second": codes[1], "late": codes[1]}.get(plan or "")


def write_jrdb(data: Path) -> None:
    for year in YEARS:
        rows = spine_rows(year)
        keys = {
            "race_id": pa.array([r.race_id for r in rows], pa.string()),
            "horse_id": pa.array([r.horse_id for r in rows], pa.string()),
        }
        for fam, text, numbers in (("cyb", CYB_TEXT, CYB_NUMBERS), ("cha", CHA_TEXT, CHA_NUMBERS)):
            plans = [JRDB.get((fam, r.horse_id)) for r in rows]
            coded = one_hot_columns(fam)
            names = list(dict.fromkeys([*(f"jrdb_{fam}_{t}" for t in text), *coded]))
            columns = dict(keys)
            for name in names:
                values = [code_of(name, p) if name in coded else None for p in plans]
                columns[name] = pa.array(values, pa.string())
            for n in numbers:
                columns[f"jrdb_{fam}_{n}"] = pa.array([None] * len(rows), pa.float64())
            if fam == "cha":
                columns["jrdb_cha_workout_date"] = pa.array(
                    [
                        None if p is None else ago(r.day, 3)
                        for r, p in zip(rows, plans, strict=True)
                    ],
                    pa.date32(),
                )
                columns["jrdb_cha_furlongs"] = pa.array([None] * len(rows), pa.int64())

            def stamp(r: Runner, p: str | None, fam: str = fam) -> object:
                if p is None:
                    return None
                if p == "late":
                    return jst(r.day, r.post) + timedelta(minutes=30)
                return jst(ago(r.day, 1), "20:00") if fam == "cha" else jst(r.day, "00:00")

            columns[f"jrdb_{fam}_avail_utc"] = pa.array(
                [stamp(r, p) for r, p in zip(rows, plans, strict=True)], UTC
            )
            columns[f"has_jrdb_{fam}"] = pa.array([0 if p is None else 1 for p in plans], pa.int8())
            path = syn.frame_path(data, "runners", f"jrdb_{fam}", f"{year}.parquet")
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), path)


def write_frame(data: Path, ws: Iterable[W]) -> None:
    write_raw(data, ws)
    for year in YEARS:
        syn.write_spine(data, year, [r.starter for r in RUNNERS])
        write_jv_block(data, year)
    write_card_and_runs(data)
    write_jrdb(data)


# ---------------------------------------------------------------------------------------------
# Expected values, by hand
# ---------------------------------------------------------------------------------------------


def trainer_mean(today: date, earlier: Sequence[tuple[date, float]]) -> float:
    hl = workouts.TRAINER_HALF_LIFE_DAYS
    w = [0.5 ** ((today - day).days / hl) for day, _ in earlier]
    return sum(wi * x for wi, (_, x) in zip(w, earlier, strict=True)) / sum(w)


def n28_at(horse: str, race_day: date, ws: Sequence[W] = HORSES_W) -> float:
    return float(n_window(horse, race_day, 28, ws))


def ha_vs_trainer() -> float:
    return n28_at(HA, D1) - trainer_mean(D1, [(D0B, n28_at(HP2, D0B)), (D0A, n28_at(HP1, D0A))])


def hq_vs_trainer(ws: Sequence[W] = HORSES_W) -> float:
    earlier = [
        (D0B, n28_at(HP2, D0B, ws)),
        (D0A, n28_at(HP1, D0A, ws)),
        (D1, n28_at(HA, D1, ws)),
        (D3, n28_at(HL, D3, ws)),
    ]
    return n28_at(HQ, D4, ws) - trainer_mean(D4, earlier)


@dataclass(frozen=True)
class Miss:
    """A missing value; `reasons` None leaves the (declared) reason unpinned."""

    reasons: frozenset[str] | None = None


@dataclass(frozen=True)
class Near:
    value: float
    tol: float = TOL


def miss(*reasons: str) -> Miss:
    return Miss(frozenset(reasons) if reasons else None)


def assert_row(row: dict, want: dict, where: object) -> None:
    for name, value_want in want.items():
        value, reason = row[name], row[name + "__reason"]
        if isinstance(value_want, Miss):
            assert syn.isnull(value), (where, name, value)
            assert not syn.isnull(reason), (where, name, "a missing value needs a reason")
            if value_want.reasons is not None:
                assert reason in value_want.reasons, (where, name, reason, value_want.reasons)
        else:
            assert not syn.isnull(value), (where, name, reason)
            assert syn.isnull(reason), (where, name, reason)
            if isinstance(value_want, Near):
                assert float(value) == pytest.approx(value_want.value, abs=value_want.tol), (
                    where,
                    name,
                    value,
                )
            else:
                assert float(value) == pytest.approx(value_want, abs=1e-9), (where, name, value)


def declared() -> list[str]:
    return [f.name for f in workouts.CONCEPT.features]


def same(a: object, b: object) -> bool:
    return (syn.isnull(a) and syn.isnull(b)) or a == b


def close(a: object, b: object) -> bool:
    if syn.isnull(a) or syn.isnull(b):
        return syn.isnull(a) and syn.isnull(b)
    return abs(float(a) - float(b)) <= 1e-9  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterable[Path]:
    """The frame written once and `workouts` built for 2018 and 2020 at T-3 and T-10."""
    root = (tmp_path_factory.mktemp("workouts") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, set())
        write_frame(root, all_workouts())
        for year in (2018, 2020):
            for decision in DECISIONS:
                build_concept(WK, decision, year)
        yield root


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of the frame for a test that changes it or the holdout."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    syn.stand_in(monkeypatch, set())
    write_frame(root, all_workouts())
    return root


def store(data: Path, decision: str, year: int = 2020) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, WK, decision, year))


def card_of(data: Path, day: date) -> pd.DataFrame:
    spine = pq.read_table(syn.frame_path(data, "runners", "spine", f"{day.year}.parquet"))
    return spine.filter(pc.equal(spine["race_date"], day)).to_pandas()


# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_workouts_with_its_features_and_reasons() -> None:
    reg = default_registry()
    assert workouts.NAME == WK and reg.concept(WK) is workouts.CONCEPT
    assert {"debut", "form", "body_weight", WK} <= set(reg.concepts())
    features = {f.name: f for f in workouts.CONCEPT.features}
    assert set(FEATURES) <= set(features), sorted(features)
    assert callable(workouts.CONCEPT.history) and callable(workouts.CONCEPT.live)
    for name in (*COUNTS, DAYS, *VS_PAR):
        f = features[name]
        assert {Reason.SOURCE_NOT_YET_EXISTING, Reason.HISTORY_ABSENT} <= f.reasons, name
        assert any("workouts" in i for i in f.inputs), (name, f.inputs)
    for name in (DAYS, *VS_PAR):
        assert {Reason.OBSERVED_ABSENCE, Reason.STRUCTURALLY_UNDEFINED} & features[name].reasons
    for name in TRENDS:
        assert Reason.STRUCTURALLY_UNDEFINED in features[name].reasons, name
    for name in TRAINER:
        assert any("workouts" in i for i in features[name].inputs), (name, features[name].inputs)
    assert 30 <= workouts.TRAINER_HALF_LIFE_DAYS <= 730


def test_the_jrdb_training_evaluations_are_declared_one_hot() -> None:
    features = {f.name: f for f in workouts.CONCEPT.features}
    assert {"jrdb_cyb_training_eval", "jrdb_cha_effort"} <= set(workouts.ONE_HOT)
    seen: set[str] = set()
    for column, codes in workouts.ONE_HOT.items():
        fam = column.split("_")[1]
        assert column.startswith(("jrdb_cyb_", "jrdb_cha_")), column
        assert len(codes) >= 2, (column, codes)
        for code, name in codes.items():
            assert isinstance(code, str) and code.strip(), (column, code)
            assert name in features and name not in seen, (column, code, name)
            seen.add(name)
            f = features[name]
            assert {Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE} <= f.reasons, name
            assert any(f"jrdb_{fam}" in i for i in f.inputs), (name, f.inputs)


# ---------------------------------------------------------------------------------------------
# Volume, recency and exposure
# ---------------------------------------------------------------------------------------------


def test_the_fixture_days_are_where_the_tests_say() -> None:
    assert [n_window(HA, D1, k) for k in (14, 28, 56)] == [3, 4, 5]
    assert [n_window(HB, D1, k) for k in (14, 28, 56)] == [3, 3, 3]
    assert (n28_at(HP2, D0B), n28_at(HP1, D0A), n28_at(HL, D3), n28_at(HQ, D4)) == (8, 2, 10, 3)
    # the trainer's pattern is decayed: T's earlier runners differ, so the decayed mean is not
    # the plain one at any half-life the registry test allows
    assert abs(ha_vs_trainer() - (4.0 - 5.0)) > 1e-3


@pytest.mark.parametrize("decision", DECISIONS)
def test_counts_and_days_since_count_only_workouts_dated_before_the_race_day(
    built: Path, decision: str
) -> None:
    rows = store(built, decision)
    assert set(rows) == {r.key for r in RUNNERS if r.day.year == 2020}
    want = {
        # 65 out, 56 and 14 on the boundaries in, race day and later never
        (R1, HA): {N14: 3.0, N28: 4.0, N56: 5.0, DAYS: 4.0, COVERED: 4.0},
        (R1, HB): {N14: 3.0, N28: 3.0, N56: 3.0, DAYS: 5.0, COVERED: 4.0},
        (R1, HC): {N14: 3.0, N28: 3.0, N56: 3.0, DAYS: 5.0, COVERED: 4.0},
        (R2, HE): {N14: 1.0, N28: 1.0, N56: 1.0, DAYS: 13.0, COVERED: 4.0},
        (R3, HL): {N14: 10.0, N28: 10.0, N56: 10.0, DAYS: 1.0, COVERED: 4.0},
        (R0A, HP1): {N14: 2.0, N28: 2.0, N56: 3.0, DAYS: 7.0, COVERED: 4.0},
    }
    for k, w in want.items():
        assert_row(rows[k], w, (decision, k))


@pytest.mark.parametrize("decision", DECISIONS)
def test_a_covered_window_without_a_workout_is_an_observed_zero(built: Path, decision: str) -> None:
    row = store(built, decision)[(R1, HD)]
    either = (OBSERVED, UNDEF)
    want = {
        N14: 0.0,
        N28: 0.0,
        N56: 0.0,
        COVERED: 4.0,
        DAYS: miss(*either),
        **{name: miss(*either) for name in VS_PAR},
    }
    assert_row(row, want, (decision, "HD"))


@pytest.mark.parametrize("decision", DECISIONS)
def test_an_unobserved_window_is_never_a_zero(built: Path, decision: str) -> None:
    # before any coverage: no centre-course covered, so nothing is a zero
    rx = store(built, decision, 2018)[(RX, HX)]
    want = {
        COVERED: 0.0,
        **{name: miss(NOT_EXIST) for name in (*COUNTS, DAYS, *VS_PAR)},
        **{name: miss() for name in TRAINER},
    }
    assert_row(rx, want, (decision, "RX"))
    rows = store(built, decision)
    # an unset horse_id: the block reads it as a horse without workouts; it is no observation
    assert_row(rows[(R1, HU)], {n: miss(ABSENT) for n in JV_FEATURES}, (decision, "HU"))
    # a horse whose only workout is two years back (the block's before_window): its 56 days are
    # covered, so a count is 0 or history_absent; days since is the true gap or history_absent
    hw = rows[(R1, HW)]
    for name in COUNTS:
        if syn.isnull(hw[name]):
            assert hw[name + "__reason"] == ABSENT, (decision, name, hw[name + "__reason"])
        else:
            assert float(hw[name]) == 0.0, (decision, name, hw[name])
    if syn.isnull(hw[DAYS]):
        assert hw[DAYS + "__reason"] == ABSENT, (decision, hw[DAYS + "__reason"])
    else:
        assert float(hw[DAYS]) == float((D1 - HW_DAY).days), (decision, hw[DAYS])


@pytest.mark.parametrize("decision", DECISIONS)
def test_a_window_is_observed_only_once_coverage_reaches_its_first_day(
    built: Path, decision: str
) -> None:
    # HY races 23 days after the earliest coverage start (HW_DAY, miho hill; the other three
    # centre-courses start in 2019): the block covers its race date and its 14 days are
    # observed, but its 28 and 56 days reach back before any coverage: unobserved, never 0
    assert min(w.day for w in all_workouts()) == HW_DAY
    assert 14 <= (DY - HW_DAY).days < 28
    assert n_window(HY, DY, 14) == 1  # its workout 10 days back
    row = store(built, decision, 2018)[(RY, HY)]
    want = {
        N14: 1.0,
        N28: miss(NOT_EXIST),
        N56: miss(NOT_EXIST),
        DAYS: 10.0,
        COVERED: 1.0,
    }
    assert_row(row, want, (decision, "HY"))


# ---------------------------------------------------------------------------------------------
# Times against par
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_latest_and_best_are_seconds_against_the_courses_par(built: Path, decision: str) -> None:
    rows = store(built, decision)
    want = {
        (R1, HA): {
            FF_LATEST: Near(-0.6),
            FF_BEST: Near(-1.0),
            T_LATEST: Near(-1.0),
            T_BEST: Near(-2.0),
        },
        (R1, HB): {  # wood: against the wood par (12.0 / 84.0), not the hill one
            FF_LATEST: Near(-0.8),
            FF_BEST: Near(-0.8),
            T_LATEST: Near(-2.0),
            T_BEST: Near(-2.0),
        },
        (R1, HC): {
            FF_LATEST: Near(-0.1),
            FF_BEST: Near(-0.8),
            T_LATEST: Near(-0.2),
            T_BEST: Near(-1.6),
        },
        (R2, HE): {
            FF_LATEST: Near(-0.5),
            FF_BEST: Near(-0.5),
            T_LATEST: Near(-1.0),
            T_BEST: Near(-1.0),
        },
        (R3, HL): {FF_LATEST: Near(-1.0), T_LATEST: Near(-1.0)},
    }
    for k, w in want.items():
        assert_row(rows[k], w, (decision, k))


@pytest.mark.parametrize("decision", DECISIONS)
def test_the_trend_follows_the_direction_of_the_last_workouts(built: Path, decision: str) -> None:
    rows = store(built, decision)
    for name in TRENDS:
        faster, slower = rows[(R1, HB)], rows[(R1, HC)]
        assert syn.isnull(faster[name + "__reason"]) and float(faster[name]) < 0, (name, faster)
        assert syn.isnull(slower[name + "__reason"]) and float(slower[name]) > 0, (name, slower)
    assert_row(rows[(R2, HE)], {n: miss(UNDEF) for n in TRENDS}, (decision, "HE: one workout"))


def test_pars_are_fitted_walk_forward_only(data: Path) -> None:
    """Very slow workouts dated on and after D1 (race day included) and five more workouts of
    trainer T's later runner HL change nothing of D1's rows; the later rows they reach move."""
    build_concept(WK, "T-10", 2020)
    before = store(data, "T-10")
    hl_more = [
        at_par(HL, day, "ritto", "hill") for day in days(date(2020, 6, 20), date(2020, 6, 24))
    ]
    extra = [*extremes(D1, date(2020, 7, 19), ("hill", "wood"), 1), *hl_more]
    write_frame(data, [*all_workouts(), *extra])
    build_concept(WK, "T-10", 2020)
    after = store(data, "T-10")
    for k in (r.key for r in RUNNERS if r.race_id in (R0A, R1)):
        for name in declared():
            for column in (name, name + "__reason"):
                a, b = before[k][column], after[k][column]
                assert same(a, b), (k, column, a, b)
    # the controls: a later race's par takes the slow workouts in, T's later pattern takes HL's
    assert abs(float(after[(R2, HE)][FF_LATEST]) - float(before[(R2, HE)][FF_LATEST])) > 0.5
    assert after[(R3, HL)][N28] == pytest.approx(15.0)
    ws = [*HORSES_W, *hl_more]
    assert before[(R4, HQ)][N28_T] == pytest.approx(hq_vs_trainer(), abs=1e-9)
    assert after[(R4, HQ)][N28_T] == pytest.approx(hq_vs_trainer(ws), abs=1e-9)


def test_a_wood_workout_never_moves_a_hill_par(data: Path) -> None:
    build_concept(WK, "T-10", 2020)
    before = store(data, "T-10")
    write_frame(data, [*all_workouts(), *extremes(date(2020, 5, 1), ago(D1, 1), ("wood",), 2)])
    build_concept(WK, "T-10", 2020)
    after = store(data, "T-10")
    for horse in (HA, HC):  # hill only
        for name in VS_PAR:
            a, b = before[(R1, horse)][name], after[(R1, horse)][name]
            assert close(a, b), (horse, name, a, b)
    # the control: the wood horse's par takes them in
    shift = float(after[(R1, HB)][FF_LATEST]) - float(before[(R1, HB)][FF_LATEST])
    assert abs(shift) > 0.5, shift


# ---------------------------------------------------------------------------------------------
# Trainer-relative
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_the_preparation_against_the_trainers_decayed_pattern_of_earlier_runners(
    built: Path, decision: str
) -> None:
    rows = store(built, decision)
    # HA: T's earlier runners HP2 (8 workouts in 28 days) and HP1 (2), decayed; HL (D3) later
    # and HQ (D4) never count. All of T's earlier workouts sit at par (best 0.0).
    assert_row(rows[(R1, HA)], {N28_T: ha_vs_trainer(), FF_T: Near(-1.0)}, (decision, "HA"))
    # HQ: HP2, HP1, HA (4, best -1.0) and HL (10, best -1.0), each at its own race
    hl_share = trainer_mean(D4, [(D0B, 0.0), (D0A, 0.0), (D1, -1.0), (D3, -1.0)])
    assert_row(
        rows[(R4, HQ)], {N28_T: hq_vs_trainer(), FF_T: Near(0.0 - hl_share)}, (decision, "HQ")
    )
    # U has no earlier runner; V's only one (HX, 2018) was never observed: no value, never 0
    for k in ((R1, HB), (R1, HC), (R1, HD), (R2, HE)):
        assert_row(rows[k], {N28_T: miss(), FF_T: miss()}, (decision, k))


# ---------------------------------------------------------------------------------------------
# JRDB training evaluations
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_jrdb_training_evaluations_are_one_hot_with_their_reasons(
    built: Path, decision: str
) -> None:
    rows = store(built, decision)
    for column, codes in workouts.ONE_HOT.items():
        fam = column.split("_")[1]
        order = list(codes)
        for horse in (HA, HB, HC, HD):
            plan = JRDB.get((fam, horse))
            row = rows[(R1, horse)]
            if plan in ("first", "second"):
                printed = order[0] if plan == "first" else order[1]
                want = {name: 1.0 if code == printed else 0.0 for code, name in codes.items()}
            elif plan == "late":
                want = {name: miss(NOT_YET) for name in codes.values()}
            else:  # not printed, or printed blank
                want = {name: miss(NOT_PUB) for name in codes.values()}
            assert_row(row, want, (decision, column, horse, plan))


# ---------------------------------------------------------------------------------------------
# Decision times, holdout, store and live
# ---------------------------------------------------------------------------------------------


def test_t3_equals_t10_with_no_race_day_field(built: Path) -> None:
    for year in (2018, 2020):
        t3, t10 = store(built, "T-3", year), store(built, "T-10", year)
        assert set(t3) == set(t10)
        for k in t3:
            for name in declared():
                for column in (name, name + "__reason"):
                    assert same(t3[k][column], t10[k][column]), (year, k, column)


def test_the_betting_decision_equals_t3_with_no_race_day_field(
    built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1290: a decision-identical family holds at BET (post_utc - 66 s) what it holds at T-3."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(built))
    syn.stand_in(monkeypatch, set())
    for year in (2018, 2020):
        build_concept(WK, BET, year)
        t3, bet = store(built, "T-3", year), store(built, BET, year)
        assert set(bet) == set(t3)
        for k in t3:
            for name in declared():
                for column in (name, name + "__reason"):
                    assert same(bet[k][column], t3[k][column]), (year, k, column)


def test_a_held_workout_day_never_counts(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held = ago(D1, 4)  # HA's latest workout
    syn.stand_in(monkeypatch, {held})
    write_frame(data, all_workouts())  # the block as built with the day held
    build_concept(WK, "T-3", 2020)
    row = store(data, "T-3")[(R1, HA)]
    want = {
        N14: 2.0,
        N28: 3.0,
        N56: 4.0,
        DAYS: 11.0,
        FF_LATEST: Near(-1.0),
        T_LATEST: Near(-2.0),
    }
    assert_row(row, want, "HA with its D-4 day held")


def test_the_store_file_holds_floats(built: Path) -> None:
    schema = pq.read_schema(syn.store_path(built, WK, "T-3", 2020))
    for name in declared():
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)


@pytest.mark.parametrize(
    ("day", "decision"), [(D1, "T-3"), (D1, "T-10"), (D2, "T-3"), (D2, "T-10")]
)
def test_the_workouts_live_builder_agrees_with_history(
    built: Path, day: date, decision: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(built))
    syn.stand_in(monkeypatch, set())
    report = parity(WK, day, {"card": card_of(built, day)}, decision=decision)
    assert report.status == "parity", report


def test_workouts_live_rows_are_the_days_card_with_its_values(
    built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(built))
    syn.stand_in(monkeypatch, set())
    live = workouts.CONCEPT.live({"card": card_of(built, D1)}, "T-3")
    got = sorted(zip(live["race_id"].astype(str), live["horse_id"].astype(str), strict=True))
    assert got == sorted(r.key for r in RUNNERS if r.day == D1)
    by = syn.by_key(live)
    assert_row(by[(R1, HA)], {N14: 3.0, N28: 4.0, N56: 5.0, DAYS: 4.0}, "live HA")
    assert_row(by[(R1, HD)], {N14: 0.0, N28: 0.0, N56: 0.0}, "live HD")
    assert_row(by[(R1, HU)], {n: miss(ABSENT) for n in COUNTS}, "live HU")
