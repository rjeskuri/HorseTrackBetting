"""Ticket #1143 (epic #1136): the stack's members scored from about 2009, trained from the first
JRA-VAN board (2003-10-04) with the era term beside today's 2014-06-07 start, compared on the races
both predict, and the stack's warm-up in quarters (D9 as amended 2026-12-04, #1142; D10 as amended).

Contract pinned here (the coder implements what these tests call), in the new module
`horsetrack.countries.japan.research.member_backfill` (`mb()` below):

- `mb.FULL_ERA_START == frame.spec.FRAME_START == date(2003, 10, 4)` and
  `mb.REFORM_START == date(2014, 6, 7)` (D10: the first race day under the reformed takeout).
- `mb.backfill(frame, spec, *, train_start, registry, out_dir, n_boot=1000) -> Backfill` scores a
  mining family's members (`research.mining`'s harness frame; `spec` its `MiningSpec`: candidate
  features, checkpoints, fdr_q, k grid, seed, member stem, ridge) out of fold with the training
  window starting at `train_start`:
  - refuses with ValueError, before any fit, record or file, a `train_start` before
    FULL_ERA_START and a frame whose era_pre_reform disagrees with its race day (True on or after
    REFORM_START, False before it);
  - the folds are `core.eval.folds.walk_forward`'s (config/folds.yaml: quarters, min_train 22,
    expanding, the 1-week embargo) on the race days on or after `train_start`, whatever earlier
    rows the frame holds: the first scored quarter is the first quarter start at least 22 quarters
    after `train_start` (2009-07-01 from 2003-10-04, 2020-01-01 from 2014-06-07), and every later
    quarter is scored, `spec.discovery_end` notwithstanding;
  - a fold reads only rows on or after `train_start` and on or before its train_end, for its fit
    and for its choice of features (Ruling: the selection is rerun inside each fold's training
    window; the family's 2003-2019 discovery saw the 2009-2019 test quarters and is not reused);
  - the fit is the mining confirmation's: u = ln_q_final + beta . x on the fold's features plus
    era_pre_reform x ln_q_final when a fitted row is pre-reform, predicted with ln_q_proj in place
    of ln_q_final, p the softmax within race: the era term scales the price of a test row before
    REFORM_START and never of one on or after it;
  - a race with a used feature or ln_q_proj missing on a runner is left out of the fit (training)
    or the prediction (scored), never filled; each scored race not predicted is one row of
    `Backfill.missing` (member, member_fold, race_id, reason naming the missing column);
  - writes each member, real and placebo at each checkpoint, to
    `$HORSETRACK_DATA_DIR/features/japan/members/<name>.parquet` with name
    `mb.member_name(spec, run, checkpoint, *, train_start)`, ending `-t<k>`, distinct per start
    and run and never mining's `<stem>-t<k>` / `<stem>-placebo-t<k>` (today's members are kept),
    in `models.stacking.join_members`'s long format plus `member_train_start`: race_id, horse_id,
    member, logp, p, member_fold (the fold's test start, ISO), member_train_end (its train_end),
    member_train_start (`train_start`); `Backfill.members` maps each name to its path;
  - freezes its spec, which names `train_start`, on `Backfill.family` and appends its records
    there; runs of several starts share one registry.
- `mb.compare_overlap(backfill, incumbent, *, frame) -> Overlap`: two members' exports compared on
  exactly the races both predict (Ruling: D9(c)'s "measures at least as well" is the mean per-race
  log loss at the winner, -ln(p_winner / sum of p over the race's starters), on those races; the
  backfill is used when its mean is at most the incumbent's). `Overlap.races` (the paired race
  ids), `only_backfill` and `only_incumbent` (races left out, counted), `logloss_backfill`,
  `logloss_incumbent` and `use_backfill`.
- `mb.stack_windows(level2)`: per fold of a `stacking.Level2`, `test_start`, `quarters` (scheme
  quarters from the quarter of the first joined training day with a member present to the fold's
  test start; 0 without one) and `eligible` (`quarters >= stack_min_train` of
  `core.eval.folds.load_country_warmups("japan")`). Ruling: counted from the first prediction's
  quarter, as D9's own example counts it (members from 2020-Q1, the stack from 2022-Q1).

Every value is synthetic (D21); data directories, registries and configs are temporary.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import config as core_config
from horsetrack.core import paths
from horsetrack.core.eval.folds import load_country_scheme, load_country_warmups, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.frame.spec import FRAME_START
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research.mining import MiningSpec

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
import mining_discovery_support as S  # noqa: E402


def mb():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import member_backfill as module

    return module


TICKET = 1143
FULL_START = date(2003, 10, 4)  # D9(c): the first JRA-VAN board
REFORM_START = date(2014, 6, 7)  # D10: the first race day under the reformed takeout
MID_START = date(2005, 4, 2)  # any other race day: the start is the argument's
STARTS = (FULL_START, MID_START, REFORM_START)
CP = 6
STEM = "bf1143"
NAMES = ("feat_up", "feat_down", "noise_a")
FEATURES = (
    S.Feature("feat_up", beta=0.9),
    S.Feature("feat_down", beta=-0.9),
    S.Feature("noise_a"),
)
PRE_SLOPE = 1.8  # the favourite-longshot bend before the reform: the era term's to absorb
RACES = 6
SEED = 1143
N_BOOT = 50
EXPORT = ("race_id", "horse_id", "member", "logp", "p", "member_fold", "member_train_end")
PROVENANCE = (*EXPORT, "member_train_start")
SPEC = MiningSpec(
    family_id="japan-mining-1143-backfill",
    ticket=TICKET,
    features=NAMES,
    checkpoints=(CP,),
    k_grid=(1.25, 1.5),
    seed=SEED,
    member=STEM,
)

# one meeting a day, six races each. The full era trains on these alone until 2009-07-01.
TRAINING_DAYS = [
    date(2003, 10, 4),
    date(2004, 2, 7),
    date(2004, 6, 5),
    date(2004, 10, 2),
    date(2005, 1, 8),
    MID_START,
    date(2005, 9, 3),
    date(2006, 3, 4),
    date(2006, 10, 7),
    date(2007, 5, 5),
    date(2007, 11, 3),
    date(2008, 4, 5),
    date(2008, 9, 6),
    date(2009, 1, 10),
    date(2009, 6, 20),  # 2009-Q2: 22 quarters after 2003-Q4, yet inside 22 quarters of 2003-10-04
]
SCORED_DAYS = [
    date(2009, 7, 4),  # the full era's first scored quarter
    date(2010, 1, 9),  # NO_NOWCAST_DAY
    date(2010, 8, 7),
    date(2010, 11, 6),  # 2010-Q4: 22 quarters after 2005-Q2, inside 22 quarters of 2005-04-02
    date(2011, 1, 8),  # MID_START's first scored quarter
    date(2011, 10, 8),
    date(2012, 10, 6),
    date(2013, 7, 6),
    date(2014, 5, 31),  # 2014-Q2 before the reform ...
    REFORM_START,  # ... and on it: one fold, both eras
    date(2015, 8, 1),  # GAP_DAY
    date(2016, 11, 5),  # LATE_SIGNAL_DAYS from here to 2019-11-02
    date(2016, 12, 10),
    date(2017, 1, 7),
    date(2017, 5, 6),
    date(2017, 7, 1),
    date(2017, 9, 2),
    date(2018, 2, 3),
    date(2018, 5, 5),
    date(2018, 8, 4),
    date(2018, 11, 3),
    date(2019, 1, 12),
    date(2019, 4, 6),
    date(2019, 7, 6),
    date(2019, 9, 7),
    date(2019, 11, 2),  # 2019-Q4: 22 quarters after 2014-Q2, inside 22 quarters of 2014-06-07
    date(2020, 1, 5),
    date(2020, 2, 16),
    date(2020, 4, 5),
    date(2020, 5, 17),
    date(2020, 7, 5),
]
DAYS = [*TRAINING_DAYS, *SCORED_DAYS]
SOURCELESS_DAYS = (date(2006, 3, 4), date(2007, 5, 5))  # every candidate feature missing
NO_NOWCAST_DAY = date(2010, 1, 9)  # ln_q_proj missing on every row: no nowcast for 2010-Q1
GAP_DAY = date(2015, 8, 1)  # its third race's first runner lacks every candidate feature
LATE_SIGNAL_DAYS = [d for d in DAYS if date(2016, 11, 5) <= d <= date(2019, 11, 2)]
assert DAYS == sorted(set(DAYS))


# --------------------------------------------------------------------------- calendar (own)


def quarter_start(d: date) -> date:
    return date(d.year, 3 * ((d.month - 1) // 3) + 1, 1)


def quarter_index(d: date) -> int:
    return d.year * 4 + (d.month - 1) // 3


def from_index(i: int) -> date:
    return date(i // 4, 3 * (i % 4) + 1, 1)


def first_scored_quarter(start: date, warmup: int = 22) -> date:
    """The first quarter start on or after `start` plus `warmup` quarters: core.eval.folds'
    documented rule, a start after its quarter's first day counted from that day."""
    months = start.month - 1 + 3 * warmup
    shifted = date(start.year + months // 12, months % 12 + 1, start.day)
    q = quarter_start(shifted)
    return q if q == shifted else from_index(quarter_index(q) + 1)


assert first_scored_quarter(FULL_START) == date(2009, 7, 1)
assert first_scored_quarter(MID_START) == date(2011, 1, 1)
assert first_scored_quarter(REFORM_START) == date(2020, 1, 1)  # today's first scored quarter


def train_ends(start: date) -> dict[str, date]:
    """Each scored quarter's train_end under folds.yaml, from the race days alone: the earlier of
    its first race day less the 7-day embargo and the day before it starts."""
    out: dict[str, date] = {}
    for d in DAYS:
        if d >= first_scored_quarter(start):
            q = quarter_start(d)
            out.setdefault(q.isoformat(), min(d - timedelta(days=7), q - timedelta(days=1)))
    return out


# --------------------------------------------------------------------------- the world


def make_world() -> pd.DataFrame:
    frame = S.make_frame(
        seed=SEED,
        days=DAYS,
        features=FEATURES,
        checkpoints=(CP,),
        pre_slope=PRE_SLOPE,
        races_per_meeting=RACES,
    )
    day = day_of_rows(frame)
    for d in SOURCELESS_DAYS:
        frame.loc[day == d, list(NAMES)] = np.nan
    frame.loc[day == NO_NOWCAST_DAY, "ln_q_proj"] = np.nan
    gap = gap_race(frame)
    frame.loc[frame["horse_id"].astype(str) == f"{gap}-H00", list(NAMES)] = np.nan
    return frame


def day_of_rows(frame: pd.DataFrame) -> np.ndarray:
    return np.array([pd.Timestamp(d).date() for d in frame["race_date"]], dtype=object)


def race_day_map(frame: pd.DataFrame) -> dict[str, date]:
    return {
        str(r): pd.Timestamp(d).date()
        for r, d in zip(frame["race_id"], frame["race_date"], strict=True)
    }


def races_on(frame: pd.DataFrame, day: date) -> set[str]:
    return {r for r, d in race_day_map(frame).items() if d == day}


def gap_race(frame: pd.DataFrame) -> str:
    return sorted(races_on(frame, GAP_DAY))[2]


def _set_winner(out: pd.DataFrame, at: np.ndarray, winner: int) -> None:
    won = np.arange(len(at)) == winner
    q = np.exp(out["ln_q_final"].to_numpy(dtype=float)[at])
    out.loc[out.index[at], "won"] = won
    out.loc[out.index[at], "win_dividend"] = np.where(won, np.floor(80.0 / q / 10.0) * 10.0, np.nan)


def rewin(frame: pd.DataFrame, days, how: str, seed: int = 7) -> pd.DataFrame:
    """A copy where every race on `days` is won by another runner: a random one (`how`
    "random") or the one with the most noise_a (`how` "noise_a")."""
    out = frame.copy()
    rng = np.random.default_rng(seed)
    day = day_of_rows(out)
    hit = np.isin(day, np.array(list(days), dtype=object))
    codes = pd.factorize(out["race_id"].astype(str).to_numpy())[0]
    for code in np.unique(codes[hit]):
        at = np.flatnonzero(codes == code)
        current = int(np.flatnonzero(out["won"].to_numpy(dtype=bool)[at])[0])
        if how == "random":
            new = int(rng.integers(len(at) - 1))
            new += new >= current
        else:
            new = int(np.argmax(out["noise_a"].to_numpy(dtype=float)[at]))
        _set_winner(out, at, new)
    return out


# --------------------------------------------------------------------------- runs


@dataclass(frozen=True)
class Run:
    result: object
    name: str  # the real member at T-6
    preds: pd.DataFrame  # its export, as read back
    registry: Registry
    data_dir: Path


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


def backfill(root: Path, frame: pd.DataFrame, start: date, *, registry=None) -> Run:
    data_dir = root / "data"
    if registry is None:
        registry = Registry(root / "registry.jsonl", holdout_log=root / "holdout.jsonl")
    module = mb()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        result = module.backfill(
            frame,
            SPEC,
            train_start=start,
            registry=registry,
            out_dir=data_dir / "reports",
            n_boot=N_BOOT,
        )
    name = module.member_name(SPEC, "real", CP, train_start=start)
    preds = pd.read_parquet(result.members[name])
    return Run(result, name, preds, registry, data_dir)


INCUMBENT = pd.DataFrame(
    {
        "race_id": ["incumbent-R00"],
        "horse_id": ["incumbent-R00-H00"],
        "member": [f"{STEM}-t{CP}"],
        "logp": [math.log(0.5)],
        "p": [0.5],
        "member_fold": ["2020-01-01"],
        "member_train_end": [pd.Timestamp(2019, 12, 29)],
    }
)


@dataclass(frozen=True)
class Base:
    runs: dict
    incumbent: Path
    incumbent_bytes: bytes


@pytest.fixture(scope="module")
def world() -> pd.DataFrame:
    return make_world()


@pytest.fixture(scope="module")
def base(world, tmp_path_factory) -> Base:
    """The three starts on the world, one registry and one data directory, today's member
    `<stem>-t6` already there."""
    root = tmp_path_factory.mktemp("t1143-base")
    registry = Registry(root / "registry.jsonl", holdout_log=root / "holdout.jsonl")
    incumbent = members_dir(root / "data") / f"{STEM}-t{CP}.parquet"
    incumbent.parent.mkdir(parents=True)
    INCUMBENT.to_parquet(incumbent, index=False)
    before = incumbent.read_bytes()
    runs = {start: backfill(root, world, start, registry=registry) for start in STARTS}
    return Base(runs, incumbent, before)


@pytest.fixture(scope="module")
def before_reform_moved(world, tmp_path_factory) -> dict:
    """Every race before 2014-06-07 won by another runner."""
    frame = rewin(world, [d for d in DAYS if d < REFORM_START], "random")
    root = tmp_path_factory.mktemp("t1143-before-reform")
    return {s: backfill(root / s.isoformat(), frame, s) for s in (FULL_START, REFORM_START)}


@pytest.fixture(scope="module")
def start_day_moved(world, tmp_path_factory) -> Run:
    """Every race on 2014-06-07 itself won by another runner."""
    frame = rewin(world, [REFORM_START], "random")
    return backfill(tmp_path_factory.mktemp("t1143-start-day"), frame, REFORM_START)


@pytest.fixture(scope="module")
def late_signal(world, tmp_path_factory) -> tuple[pd.DataFrame, Run]:
    """noise_a made a strong signal from 2016-11-05 to 2019-11-02: each race won by its most."""
    frame = rewin(world, LATE_SIGNAL_DAYS, "noise_a")
    return frame, backfill(tmp_path_factory.mktemp("t1143-late"), frame, FULL_START)


@pytest.fixture(scope="module")
def sourceless_dropped(world, tmp_path_factory) -> Run:
    """The world without the races whose source is missing in the training years."""
    keep = ~np.isin(day_of_rows(world), np.array(SOURCELESS_DAYS, dtype=object))
    frame = world.loc[keep].reset_index(drop=True)
    return backfill(tmp_path_factory.mktemp("t1143-dropped"), frame, FULL_START)


# --------------------------------------------------------------------------- comparisons


def logps(preds: pd.DataFrame, fold: str | None = None) -> dict[tuple[str, str], float]:
    rows = preds if fold is None else preds.loc[preds["member_fold"].astype(str) == fold]
    return {
        (str(r), str(h)): float(v)
        for r, h, v in zip(rows["race_id"], rows["horse_id"], rows["logp"], strict=True)
    }


def assert_same(a: pd.DataFrame, b: pd.DataFrame, fold: str | None = None) -> None:
    x, y = logps(a, fold), logps(b, fold)
    assert x, f"no prediction to compare in fold {fold}"
    assert x.keys() == y.keys(), f"fold {fold}: the runs predict different rows"
    worst = max(abs(x[k] - y[k]) for k in x)
    assert worst <= 1e-9, f"fold {fold}: logp moved by {worst}"


def assert_moved(a: pd.DataFrame, b: pd.DataFrame, fold: str) -> None:
    x, y = logps(a, fold), logps(b, fold)
    assert x and x.keys() == y.keys(), f"fold {fold}: the runs predict different rows"
    assert max(abs(x[k] - y[k]) for k in x) > 1e-6, f"fold {fold}: no prediction moved"


def labels(preds: pd.DataFrame) -> set[str]:
    return set(preds["member_fold"].astype(str))


def as_day(value) -> date:
    return pd.Timestamp(value).date()


# =========================================================================== 1. the training window


@pytest.mark.parametrize("start", STARTS, ids=str)
def test_the_training_window_starts_at_the_configured_date(base, world, start):
    module = mb()
    assert module.FULL_ERA_START == FRAME_START == date(2003, 10, 4)
    assert module.REFORM_START == date(2014, 6, 7)

    first = first_scored_quarter(start)
    # premise: the frame races in the quarter before, which a calendar from the frame's first day
    # (2003-10-04) or from the start's quarter would have scored
    assert any(quarter_start(d) == from_index(quarter_index(first) - 1) for d in DAYS)
    preds = base.runs[start].preds
    days = race_day_map(world)
    assert min(days[str(r)] for r in preds["race_id"]) >= first
    expected = {quarter_start(d).isoformat() for d in DAYS if d >= first and d != NO_NOWCAST_DAY}
    assert labels(preds) == expected


def test_rows_before_the_configured_start_train_nothing(base, before_reform_moved):
    # every race before 2014-06-07 won by another runner: the 2014 start predicts as before
    assert_same(base.runs[REFORM_START].preds, before_reform_moved[REFORM_START].preds)
    # premise: the moved races are training rows of the 2003 start, whose predictions move
    assert_moved(base.runs[FULL_START].preds, before_reform_moved[FULL_START].preds, "2020-01-01")


def test_the_configured_start_day_itself_trains(base, start_day_moved):
    assert_moved(base.runs[REFORM_START].preds, start_day_moved.preds, "2020-01-01")


def test_a_fold_selects_and_fits_on_its_own_training_window_only(base, late_signal):
    """No fold reads past its train_end, for its fit or its choice of features: noise_a, made a
    strong signal from 2016-11-05, changes nothing scored by a fold trained before then."""
    frame, late = late_signal
    # premise: on the later folds' windows noise_a is a signal any screen keeps (own fit)
    window = frame.loc[day_of_rows(frame) <= date(2019, 12, 29)]
    complete = window.groupby("race_id")[list(NAMES)].transform(lambda s: s.notna().all())
    window = window.loc[complete.all(axis=1).to_numpy()]
    assert S.reference_p(window, "noise_a", CP, era=True) < 0.005

    full = base.runs[FULL_START].preds
    early = [f for f, end in train_ends(FULL_START).items() if end < LATE_SIGNAL_DAYS[0]]
    early = [f for f in early if f in labels(full)]
    assert len(early) >= 8, early  # premise: the 2009-Q3 to 2016-Q4 folds
    for fold in early:
        assert_same(full, late.preds, fold)
    assert_moved(full, late.preds, "2020-01-01")


# =========================================================================== 2. the era term


def price_coefficient(rows: pd.DataFrame, frame: pd.DataFrame) -> tuple[float, float]:
    """Within-race least squares of logp - ln_q_proj on ln_q_proj and the candidate features over
    `rows`: the coefficient on ln_q_proj (0 where the price enters at slope 1, the era term where
    it scales it) and the largest residual (0 for the linear index the harness fits)."""
    where = {
        (str(r), str(h)): i
        for i, (r, h) in enumerate(zip(frame["race_id"], frame["horse_id"], strict=True))
    }
    at = np.array(
        [where[(str(r), str(h))] for r, h in zip(rows["race_id"], rows["horse_id"], strict=True)]
    )
    sub = frame.iloc[at]
    proj = sub["ln_q_proj"].to_numpy(dtype=float)
    y = rows["logp"].to_numpy(dtype=float) - proj
    x = np.column_stack([proj, *(sub[f].to_numpy(dtype=float) for f in NAMES)])
    codes = pd.factorize(rows["race_id"].astype(str).to_numpy())[0]
    counts = np.bincount(codes)

    def demean(v: np.ndarray) -> np.ndarray:
        return v - (np.bincount(codes, weights=v) / counts)[codes]

    yd = demean(y)
    xd = np.column_stack([demean(c) for c in x.T])
    coef, *_ = np.linalg.lstsq(xd, yd, rcond=None)
    return float(coef[0]), float(np.abs(yd - xd @ coef).max())


@pytest.mark.parametrize("start", [FULL_START, REFORM_START], ids=str)
def test_the_era_term_is_fitted_before_the_reform_and_zero_after_it(base, world, start):
    preds = base.runs[start].preds
    days = race_day_map(world)
    pre = np.array([days[str(r)] < REFORM_START for r in preds["race_id"]])
    folds = preds["member_fold"].astype(str).to_numpy()
    groups = {}
    for fold in sorted(set(folds)):
        for era in (True, False):
            rows = preds.loc[(folds == fold) & (pre == era)]
            if len(rows):
                groups[(fold, era)] = price_coefficient(rows, world)

    if start == FULL_START:
        assert sum(era for _, era in groups) >= 7  # 2009-Q3 to 2014-Q2 score pre-reform races
        # 2014-Q2: one fold, one fit, races on both sides of 2014-06-07
        assert ("2014-04-01", True) in groups and ("2014-04-01", False) in groups
    else:
        assert not any(era for _, era in groups)
    for (fold, era), (coef, residual) in groups.items():
        assert residual < 1e-7, f"{fold}: not u = a ln_q_proj + b . x (residual {residual})"
        if era:
            assert coef > 0.3, f"{fold}: no era term on its pre-reform races ({coef})"
        else:
            assert abs(coef) < 1e-6, f"{fold}: the era term reaches a post-reform race ({coef})"


def _flip(frame: pd.DataFrame, day: date, value: bool) -> pd.DataFrame:
    out = frame.copy()
    out.loc[day_of_rows(out) == day, "era_pre_reform"] = value
    return out


REFUSALS = {
    "era flag on the reform day": (lambda f: _flip(f, REFORM_START, True), FULL_START),
    "era flag off before the reform": (lambda f: _flip(f, date(2014, 5, 31), False), FULL_START),
    "a start before the first JRA-VAN board": (lambda f: f, date(2003, 9, 27)),
}


@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_a_wrong_era_flag_or_start_is_refused_before_anything(world, tmp_path, case):
    change, start = REFUSALS[case]
    frame = change(world)
    data_dir = tmp_path / "data"
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    module = mb()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        with pytest.raises(ValueError):
            module.backfill(
                frame,
                SPEC,
                train_start=start,
                registry=registry,
                out_dir=data_dir / "reports",
                n_boot=N_BOOT,
            )
    assert not members_dir(data_dir).exists()
    assert not registry.path.exists() or registry.path.read_bytes() == b""


# =========================================================================== 3. provenance


@pytest.mark.parametrize("start", STARTS, ids=str)
def test_exports_carry_their_provenance(base, world, start):
    run = base.runs[start]
    path = members_dir(run.data_dir) / f"{run.name}.parquet"
    assert path.is_file() and Path(run.result.members[run.name]).resolve() == path.resolve()
    preds = run.preds
    assert set(PROVENANCE) <= set(preds.columns)
    assert set(preds["member"].astype(str)) == {run.name}

    days = race_day_map(world)
    row_days = [days[str(r)] for r in preds["race_id"]]
    quarters = [quarter_start(d).isoformat() for d in row_days]
    assert list(preds["member_fold"].astype(str)) == quarters
    ends = train_ends(start)
    trained_to = [as_day(v) for v in preds["member_train_end"]]
    assert trained_to == [ends[q] for q in quarters]
    assert all(end < day for end, day in zip(trained_to, row_days, strict=True))
    assert {as_day(v) for v in preds["member_train_start"]} == {start}

    p = preds["p"].to_numpy(dtype=float)
    logp = preds["logp"].to_numpy(dtype=float)
    assert np.isfinite(logp).all() and np.allclose(logp, np.log(p), atol=1e-12)
    sums = pd.Series(p).groupby(preds["race_id"].astype(str).to_numpy()).sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-9)

    # the stack takes them as they are
    level1 = world.loc[:, ["race_id", "horse_id", "race_date"]].astype(
        {"race_id": str, "horse_id": str}
    )
    folds = walk_forward(level1["race_date"], scheme=load_country_scheme("japan"))
    joined = preds.astype({"race_id": str, "horse_id": str})
    level2 = stacking.join_members(level1, folds, joined, members=[run.name])
    assert len(level2.frame) == len(preds)
    stacking.check_level2(level2, min_seasons=0)

    # the run is on the record, its frozen spec naming its start
    frozen = run.registry.frozen_spec(run.result.family)
    assert frozen is not None and start.isoformat() in json.dumps(frozen)
    assert run.registry.records(run.result.family)


def test_each_start_is_a_member_of_its_own_and_today_s_are_kept(base):
    module = mb()
    names = {
        (start, run): module.member_name(SPEC, run, CP, train_start=start)
        for start in STARTS
        for run in ("real", "placebo")
    }
    assert len(set(names.values())) == len(names)
    assert all(name.endswith(f"-t{CP}") for name in names.values())
    assert not set(names.values()) & {f"{STEM}-t{CP}", f"{STEM}-placebo-t{CP}"}
    for start in STARTS:
        written = set(base.runs[start].result.members)
        assert {names[(start, "real")], names[(start, "placebo")]} <= written
    assert base.incumbent.read_bytes() == base.incumbent_bytes


# =========================================================================== 4. the overlap


def own_logloss(preds: pd.DataFrame, races, frame: pd.DataFrame) -> float:
    """Mean over `races` of -ln(p of the winner / p summed over the race's starters)."""
    won = {
        (str(r), str(h)): bool(w)
        for r, h, w in zip(frame["race_id"], frame["horse_id"], frame["won"], strict=True)
    }
    starter = {
        (str(r), str(h)): bool(s)
        for r, h, s in zip(frame["race_id"], frame["horse_id"], frame["starter"], strict=True)
    }
    total: dict[str, float] = {}
    winner: dict[str, float] = {}
    for r, h, p in zip(preds["race_id"], preds["horse_id"], preds["p"], strict=True):
        key = (str(r), str(h))
        if str(r) in races and starter[key]:
            total[str(r)] = total.get(str(r), 0.0) + float(p)
            if won[key]:
                winner[str(r)] = float(p)
    return float(np.mean([-math.log(winner[r] / total[r]) for r in races]))


PAIRED = ("X07", "X02", "X11", "X04", "X09", "X00")
ONLY_BACKFILL = ("X05", "X10")
ONLY_INCUMBENT = ("X01", "X08", "X03")
OVERLAP_CASES = {
    # (backfill's winner p on the paired races, the incumbent's, the backfill's on its own races,
    # the incumbent's on its own, use_backfill); counting the unpaired races reverses each verdict
    "backfill better": (
        [0.50, 0.45, 0.55, 0.40, 0.60, 0.52],
        [0.30, 0.35, 0.25, 0.30, 0.20, 0.33],
        [0.002, 0.001],
        [0.95, 0.90, 0.97],
        True,
    ),
    "incumbent better": (
        [0.25, 0.30, 0.20, 0.28, 0.22, 0.26],
        [0.60, 0.55, 0.65, 0.50, 0.70, 0.58],
        [0.95, 0.97],
        [0.001, 0.002, 0.003],
        False,
    ),
    "a tie is at least as well": (
        [0.40, 0.35, 0.45, 0.30, 0.50, 0.42],
        [0.40, 0.35, 0.45, 0.30, 0.50, 0.42],
        [0.001, 0.002],
        [0.99, 0.98, 0.97],
        True,
    ),
}


def _winner(race: str) -> int:
    return int(race[1:]) % 4


def overlap_export(member: str, winner_p: dict[str, float]) -> pd.DataFrame:
    rows = []
    for race, pw in winner_p.items():
        for h in range(4):
            p = pw if h == _winner(race) else (1.0 - pw) / 3.0
            rows.append(
                {
                    "race_id": race,
                    "horse_id": f"{race}-H{h}",
                    "member": member,
                    "logp": math.log(p),
                    "p": p,
                    "member_fold": "2020-01-01",
                    "member_train_end": pd.Timestamp(2019, 12, 29),
                    "member_train_start": pd.Timestamp(2003, 10, 4),
                }
            )
    return pd.DataFrame(rows)


def overlap_frame() -> pd.DataFrame:
    rows = []
    for race in sorted({*PAIRED, *ONLY_BACKFILL, *ONLY_INCUMBENT}):
        for h in range(4):
            rows.append(
                {
                    "race_id": race,
                    "horse_id": f"{race}-H{h}",
                    "race_date": date(2020, 1, 5),
                    "meeting_id": "M-2020-01-05",
                    "checkpoint": CP,
                    "won": h == _winner(race),
                    "starter": True,
                    "ln_q_final": math.log(0.25),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("case", list(OVERLAP_CASES), ids=list(OVERLAP_CASES))
def test_the_overlap_comparison_pairs_the_same_races(case):
    paired_b, paired_i, own_b, own_i, use = OVERLAP_CASES[case]
    backfill_p = dict(zip(PAIRED, paired_b, strict=True)) | dict(
        zip(ONLY_BACKFILL, own_b, strict=True)
    )
    incumbent_p = dict(zip(PAIRED, paired_i, strict=True)) | dict(
        zip(ONLY_INCUMBENT, own_i, strict=True)
    )
    backfill_x = overlap_export(f"{STEM}-backfill-t{CP}", backfill_p)
    incumbent_x = overlap_export(f"{STEM}-t{CP}", incumbent_p)
    frame = overlap_frame()

    paired = set(PAIRED)
    mean_b = own_logloss(backfill_x, paired, frame)
    mean_i = own_logloss(incumbent_x, paired, frame)
    # premise: over every race each predicts, the verdict would be the other one
    whole = own_logloss(backfill_x, set(backfill_p), frame) <= own_logloss(
        incumbent_x, set(incumbent_p), frame
    )
    assert whole != use and (mean_b <= mean_i) == use

    out = mb().compare_overlap(backfill_x, incumbent_x, frame=frame)
    assert sorted(str(r) for r in out.races) == sorted(paired)
    assert out.only_backfill == len(ONLY_BACKFILL)
    assert out.only_incumbent == len(ONLY_INCUMBENT)
    assert out.logloss_backfill == pytest.approx(mean_b, abs=1e-9)
    assert out.logloss_incumbent == pytest.approx(mean_i, abs=1e-9)
    assert bool(out.use_backfill) is use


def test_the_two_starts_overlap_on_the_races_both_predict(base, world):
    full, reform = base.runs[FULL_START].preds, base.runs[REFORM_START].preds
    full_races = set(full["race_id"].astype(str))
    reform_races = set(reform["race_id"].astype(str))
    both = full_races & reform_races
    assert both and full_races - reform_races  # premise: 2020 shared, 2009-2019 the 2003 start's

    out = mb().compare_overlap(full, reform, frame=world)
    assert sorted(str(r) for r in out.races) == sorted(both)
    assert out.only_backfill == len(full_races - reform_races)
    assert out.only_incumbent == len(reform_races - full_races)
    mean_full = own_logloss(full, both, world)
    mean_reform = own_logloss(reform, both, world)
    assert out.logloss_backfill == pytest.approx(mean_full, abs=1e-9)
    assert out.logloss_incumbent == pytest.approx(mean_reform, abs=1e-9)
    assert bool(out.use_backfill) is (mean_full <= mean_reform)


# =========================================================================== 5. missing sources


def test_a_scored_race_without_its_source_is_missing_never_filled(base, world):
    run = base.runs[FULL_START]
    days = race_day_map(world)
    no_nowcast = races_on(world, NO_NOWCAST_DAY)
    gap = gap_race(world)
    gone = no_nowcast | {gap}
    scored = {r for r, d in days.items() if d >= first_scored_quarter(FULL_START)}
    assert len(no_nowcast) == RACES and gone <= scored  # premise

    preds = run.preds
    predicted = set(preds["race_id"].astype(str))
    assert predicted == scored - gone  # no row at all for a race without its source
    assert np.isfinite(preds["logp"].to_numpy(dtype=float)).all()
    assert np.isfinite(preds["p"].to_numpy(dtype=float)).all()
    runners = world.groupby(world["race_id"].astype(str)).size()
    rows = preds.groupby(preds["race_id"].astype(str)).size()
    assert (rows == runners.reindex(rows.index)).all()  # a predicted race is predicted whole

    missing = run.result.missing
    mine = missing.loc[missing["member"].astype(str) == run.name]
    assert sorted(mine["race_id"].astype(str)) == sorted(gone)
    reasons = dict(zip(mine["race_id"].astype(str), mine["reason"].astype(str), strict=True))
    folds = dict(zip(mine["race_id"].astype(str), mine["member_fold"].astype(str), strict=True))
    for race in no_nowcast:
        assert "ln_q_proj" in reasons[race]
    assert any(name in reasons[gap] for name in NAMES), reasons[gap]
    assert all(folds[r] == quarter_start(days[r]).isoformat() for r in gone)

    # the 2014 start scores none of those quarters: none of its races is missing
    reform = base.runs[REFORM_START]
    theirs = reform.result.missing
    assert not (theirs["member"].astype(str) == reform.name).any()


def test_a_training_race_without_its_source_trains_nothing(base, world, sourceless_dropped):
    """Races whose every candidate feature is missing (2006-03-04, 2007-05-05: training years of
    the 2003 start) are left out of every fit and every selection, as if they never ran: never
    filled with zero or the crowd."""
    day = day_of_rows(world)
    hit = np.isin(day, np.array(SOURCELESS_DAYS, dtype=object))
    assert world.loc[hit, list(NAMES)].isna().all().all()  # premise
    assert world.loc[hit, "won"].any()  # premise: they have outcomes a fill would fit
    assert_same(base.runs[FULL_START].preds, sourceless_dropped.preds)


# =========================================================================== the stack's warm-up


STACK_DAYS = [
    date(y, m, 4)
    for y in range(2003, 2023)
    for m in range(1, 13)
    if FULL_START <= date(y, m, 4) <= date(2022, 12, 4)
]
STACK_MEMBER = f"{STEM}-t{CP}"


def stack_level2(first_prediction: date) -> stacking.Level2:
    """One race a month from 2003-10-04, three runners; a member predicting every race from
    `first_prediction`, each out of its quarter's fold."""
    frame = pd.DataFrame(
        [
            {"race_id": f"S-{d.isoformat()}", "horse_id": f"S-{d.isoformat()}-H{h}", "race_date": d}
            for d in STACK_DAYS
            for h in range(3)
        ]
    )
    folds = walk_forward(frame["race_date"], scheme=load_country_scheme("japan"))
    member = frame.loc[[d >= first_prediction for d in frame["race_date"]]]
    preds = pd.DataFrame(
        {
            "race_id": member["race_id"].to_numpy(),
            "horse_id": member["horse_id"].to_numpy(),
            "member": STACK_MEMBER,
            "logp": math.log(1 / 3),
            "p": 1 / 3,
            "member_fold": [quarter_start(d).isoformat() for d in member["race_date"]],
            "member_train_end": [
                pd.Timestamp(quarter_start(d) - timedelta(days=10)) for d in member["race_date"]
            ],
        }
    )
    return stacking.join_members(frame, folds, preds, members=[STACK_MEMBER])


@pytest.fixture
def config_cache():
    core_config.load_country_yaml.cache_clear()
    yield
    core_config.load_country_yaml.cache_clear()


def warmups_config(root: Path, monkeypatch: pytest.MonkeyPatch, stack_min_train: int) -> None:
    """A copy of countries/ under `root` whose japan folds.yaml holds `stack_min_train`, read in
    place of the committed one."""
    real = Path(core_config._COUNTRIES)
    shutil.copytree(real / "japan" / "config", root / "japan" / "config")
    path = root / "japan" / "config" / "folds.yaml"
    text = path.read_text(encoding="utf-8")
    changed = text.replace("stack_min_train: 8", f"stack_min_train: {stack_min_train}")
    assert changed != text  # premise
    path.write_text(changed, encoding="utf-8")
    core_config.load_country_yaml.cache_clear()
    monkeypatch.setattr(core_config, "_COUNTRIES", root)


STACK_CASES = [
    # (first member prediction, stack_min_train, the first eligible stack fold)
    (date(2009, 7, 4), 8, date(2011, 7, 1)),
    (date(2010, 1, 4), 8, date(2012, 1, 1)),
    (date(2020, 1, 4), 8, date(2022, 1, 1)),  # D9's own example: members from 2020-Q1
    (date(2009, 7, 4), 4, date(2010, 7, 1)),
]


@pytest.mark.parametrize(("first", "warmup", "eligible_from"), STACK_CASES, ids=str)
def test_the_stack_is_eligible_after_stack_min_train_quarters_of_member_predictions(
    tmp_path, monkeypatch, config_cache, first, warmup, eligible_from
):
    if warmup != 8:
        warmups_config(tmp_path, monkeypatch, warmup)
    assert load_country_warmups("japan").stack_min_train == warmup  # premise
    level2 = stack_level2(first)

    windows = mb().stack_windows(level2)
    assert [w.test_start for w in windows] == [f.test_start for f in level2.folds]
    for w in windows:
        trains = first < w.test_start  # the first prediction is before the fold's train_end
        quarters = quarter_index(w.test_start) - quarter_index(first) if trains else 0
        assert w.quarters == quarters, w
        assert bool(w.eligible) is (quarters >= warmup), w
    assert min(w.test_start for w in windows if w.eligible) == eligible_from
