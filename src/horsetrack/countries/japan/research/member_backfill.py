"""The stack's members scored from about 2009 (#1143, epic #1136; D9 as amended 2026-12-04).

D9(c) lets a member's training start at the first JRA-VAN board, FULL_ERA_START (2003-10-04),
with the takeout reform as an era term (D10), as a counted variant beside today's start: this
module runs a mining family (`research.mining`'s harness frame and `MiningSpec`) walk-forward from
any `train_start`, compares two members on the races both predict, and counts the stack's warm-up
in quarters of member predictions.

`backfill(frame, spec, *, train_start, registry, out_dir, n_boot)`:

- refuses (ValueError, before any fit, record or file) a `train_start` before FULL_ERA_START, a
  frame whose era_pre_reform disagrees with its race day (True before REFORM_START, False on and
  after it), a missing column or value, a repeated (race_id, horse_id, checkpoint), a holdout day
  (`core.eval.holdout.is_holdout_day`), no race day on or after `train_start` or a bad k grid; an
  `out_dir` inside the repository is `LicensedOutputInRepo`;
- drops every row before `train_start`, so nothing earlier is read, and scores every
  `core.eval.folds.walk_forward` fold (config/folds.yaml) of the race days left: the first scored
  quarter is the first quarter start at least `min_train` quarters after `train_start` (2009-07-01
  from 2003-10-04, 2020-01-01 from 2014-06-07), `spec.discovery_end` notwithstanding;
- per fold, reruns the discovery screen (`mining`'s conditional logit of each standardised
  candidate beside the offset ln_q_final, era_pre_reform x ln_q_final when a fitted row is
  pre-reform, Benjamini-Hochberg at `spec.fdr_q` over every (feature, checkpoint)) on the fold's
  training starters only, i.e. the rows from `train_start` to its train_end; the family's
  2003-2019 discovery saw the later test quarters and is never reused. A fold where no feature
  survives at a checkpoint predicts nothing there (its races are `missing`);
- per checkpoint, run ("real" on the fold's survivors; "placebo" on the same survivors shuffled
  within race with `spec.seed`, as the confirmation's placebo) and fold, fits mining's
  confirmation model, u = ln_q_final + beta . x (+ era_pre_reform x ln_q_final when a fitted row
  is pre-reform) at `spec.ridge`, on the training starters, and predicts the test rows (every
  decision row) with ln_q_proj in place of ln_q_final, p the softmax within race: the era term
  scales a test row's price before REFORM_START and never on or after it;
- leaves a race whose runner lacks a used feature or ln_q_proj out of the fit (training) or the
  prediction (scored), never filled; each scored race not predicted is one row of
  `Backfill.missing` (member, run, checkpoint, member_fold, race_id, reason naming the column or
  why the fold predicts nothing);
- writes each member to `features/japan/members/<member_name(...)>.parquet` under the data
  directory, in `models.stacking.join_members`'s long format plus `member_train_start`; today's
  members (`<stem>-t<k>`, `<stem>-placebo-t<k>`) are never written;
- freezes its spec (`backfill_spec`, naming `train_start`) on `family_name(spec, train_start)`,
  `<family_id>-from<YYYYMMDD>-confirmation`, read by `leaderboard_backfill` as mining rows, and
  appends one record per (run, checkpoint, k) there (bets as the confirmation's: Win 100 yen at
  p / exp(ln_q_proj) >= k under the family's race-day cap, #1162: the frozen body's
  `research_day_cap_yen`, betting.yaml's when it is first frozen, none as committed; the meeting
  bootstrap with `n_boot` replicates), a
  member that predicts no race being failed at every k; writes the private report (JRA-VAN, D21)
  through `write_report`.

`compare_overlap(backfill, incumbent, *, frame)`: two members' exports compared on exactly the
races both predict: the mean per-race winner log loss (`core.eval.scoring.per_race_log_loss`, p
renormalised over the starters, a dead heat's co-winners at 1/k each) of each; the backfill is
used (D9(c), "measures at least as well") when its mean is at most the incumbent's. The owner's
comment on #1143 (2026-12-05) asks the gain from more history apart from the gain of more scored
quarters: `Overlap.by_fold` is the same comparison per common fold (the backfill's member_fold of
each paired race), with the mean per-race gain (incumbent's loss less the backfill's, positive
when the longer history predicts better) and its standard error over the fold's races.

`stack_windows(level2)`: per fold of a `models.stacking.Level2`, the scheme units (quarters) from
the unit of the first joined training day with a member present to the fold's test start (0
without one) and whether they reach `warmups.stack_min_train` (D9(a)); counted from the first
prediction's quarter, as D9's own example counts it (members from 2020-Q1, the stack from 2022-Q1).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core import env, paths
from horsetrack.core.eval import scoring
from horsetrack.core.eval.fdr import benjamini_hochberg, shuffle_within_race
from horsetrack.core.eval.folds import (
    _MONTHS_PER_UNIT,
    load_country_scheme,
    load_country_warmups,
    walk_forward,
)
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.frame.spec import FRAME_START
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research.mining import ERA, STARTER, MiningSpec

COUNTRY = "japan"
TICKET = 1143
FULL_ERA_START = FRAME_START  # D9(c): the first JRA-VAN board, 2003-10-04
REFORM_START = date(2014, 6, 7)  # D10: the first race day under the reformed takeout
RUNS = mining.RUNS
EXPORT = (*mining.EXPORT, "member_train_start")
MISSING = ("member", "run", "checkpoint", "member_fold", "race_id", "reason")
NO_SURVIVOR = "no feature survives the fold's screen"
METHOD = (
    "per walk_forward fold of config/folds.yaml on the race days from train_start: the discovery "
    "screen (conditional logit of each standardised candidate beside the offset ln_q_final, + "
    "era_pre_reform x ln_q_final when pre-reform rows are fitted; meeting-clustered p; "
    "Benjamini-Hochberg at fdr_q over every (feature, checkpoint)) on the fold's training "
    "starters, then u = ln_q_final + beta . x on the checkpoint's survivors (standardised on the "
    "training rows; + era_pre_reform x ln_q_final when pre-reform rows are fitted) at the ridge, "
    "fitted on the fold's training starters, its test rows predicted with ln_q_proj in place of "
    "ln_q_final, p the softmax within race; a race lacking a used feature or ln_q_proj is left "
    "out, never filled"
)
PLACEBO = "the fold's survivors shuffled within race (seed), the same fit"


@dataclass(frozen=True)
class Backfill:
    """A backfill run: its registry family, start, member files by name, the scored races it
    could not predict (`MISSING`), the table (one row per run x checkpoint x k, the
    confirmation's columns), the per-fold screen (fold, checkpoint, feature, status, p, coef,
    survivor) and the private report."""

    family: str
    train_start: date
    members: dict[str, Path]
    missing: pd.DataFrame
    table: pd.DataFrame
    selections: pd.DataFrame
    report: Path


@dataclass(frozen=True)
class Overlap:
    """Two members on the races both predict (`races`, sorted), the races only one predicts
    (counted), each one's mean per-race winner log loss there, whether the backfill is used, and
    per common fold (`BY_FOLD`) the same comparison."""

    races: list[str]
    only_backfill: int
    only_incumbent: int
    logloss_backfill: float
    logloss_incumbent: float
    use_backfill: bool
    by_fold: pd.DataFrame


@dataclass(frozen=True)
class StackWindow:
    """A stack fold's warm-up: the scheme units of member predictions before its test start."""

    test_start: date
    first_prediction: date | None
    quarters: int
    eligible: bool


# --------------------------------------------------------------------------- names


def _tag(train_start: date) -> str:
    return f"from{train_start:%Y%m%d}"


def member_name(spec: MiningSpec, run: str, checkpoint: int, *, train_start: date) -> str:
    """`<member>-from<YYYYMMDD>-t<k>` and `<member>-from<YYYYMMDD>-placebo-t<k>` (with no
    `spec.member`, `<family_id>-from<YYYYMMDD>-<run>-t<k>`): one name per start and run, never
    the confirmation's `<member>-t<k>`."""
    if run not in RUNS:
        raise ValueError(f"run must be one of {RUNS}, got {run!r}")
    tag = _tag(train_start)
    if spec.member is None:
        return f"{spec.family_id}-{tag}-{run}-t{int(checkpoint)}"
    return f"{spec.member}-{tag}{'' if run == 'real' else f'-{run}'}-t{int(checkpoint)}"


def family_name(spec: MiningSpec, train_start: date) -> str:
    """The run's registry family, `<family_id>-from<YYYYMMDD>-confirmation`."""
    return f"{spec.family_id}-{_tag(train_start)}-{mining.CONFIRMATION}"


# --------------------------------------------------------------------------- refusals


def _check_start(train_start) -> date:
    if isinstance(train_start, datetime) or not isinstance(train_start, date):
        raise ValueError(f"train_start must be a date, got {train_start!r}")
    if train_start < FULL_ERA_START:
        raise ValueError(
            f"train_start {train_start} is before the first JRA-VAN board {FULL_ERA_START}"
        )
    return train_start


def _refuse(frame: pd.DataFrame, spec: MiningSpec, train_start: date, out_dir: Path) -> np.ndarray:
    """Every refusal before anything is fitted, frozen or written; the rows' race days."""
    _check_start(train_start)
    missing = [c for c in (*mining.CONFIRM_REQUIRED, *spec.features) if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame lacks the columns {missing}")
    if not spec.features or len(set(spec.features)) < len(spec.features):
        raise ValueError(f"the spec's features are empty or repeat one: {list(spec.features)}")
    if not spec.checkpoints or len(set(spec.checkpoints)) < len(spec.checkpoints):
        raise ValueError(f"the spec's checkpoints are empty or repeat one: {spec.checkpoints}")
    ks = [float(k) for k in spec.k_grid]
    if not ks or len(set(ks)) < len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
        raise ValueError(f"the k grid must be distinct positive numbers, got {spec.k_grid}")
    for column in ("won", ERA, STARTER):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; every row needs it")
    if frame.duplicated(["race_id", "horse_id", "checkpoint"]).any():
        raise ValueError("the frame repeats a (race_id, horse_id, checkpoint)")
    days = mining._row_days(frame["race_date"])
    expected = days < np.datetime64(REFORM_START, "D")
    wrong = frame[ERA].to_numpy(dtype=bool) != expected
    if wrong.any():
        first = pd.Timestamp(days[np.flatnonzero(wrong)[0]]).date()
        raise ValueError(
            f"era_pre_reform disagrees with the race day on {int(wrong.sum())} rows (first "
            f"{first}): it is True before {REFORM_START} and False on and after it (D10)"
        )
    unique = [pd.Timestamp(d).date() for d in np.unique(days)]
    held = [d for d in unique if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")
    if not any(d >= train_start for d in unique):
        raise ValueError(f"no race day on or after train_start {train_start}")
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{out_dir} is inside the repository and the report is built on {mining.SOURCES}"
        )
    return days


# --------------------------------------------------------------------------- the spec


def backfill_spec(
    spec: MiningSpec, *, train_start: date, n_boot: int = 1000, record: Mapping | None = None
) -> dict:
    """The run's pre-registered spec (plain JSON), frozen on `family_name(spec, train_start)`;
    `record` is its day-cap record (`day_cap.cap_record`), betting.yaml's research cap without."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    scheme = dataclasses.asdict(load_country_scheme(COUNTRY))
    return {
        "ticket": TICKET,
        "stage": "backfill",
        "family_id": spec.family_id,
        "family_ticket": int(spec.ticket),
        "train_start": train_start.isoformat(),
        "era": {"term": "era_pre_reform x ln_q_final", "reform_start": REFORM_START.isoformat()},
        "features": list(spec.features),
        "checkpoints": [int(c) for c in spec.checkpoints],
        "fdr_q": float(spec.fdr_q),
        "k_grid": [float(k) for k in spec.k_grid],
        "seed": int(spec.seed),
        "ridge": float(spec.ridge),
        "member": spec.member,
        "members": {
            run: [member_name(spec, run, c, train_start=train_start) for c in spec.checkpoints]
            for run in RUNS
        },
        "method": METHOD,
        "placebo": PLACEBO,
        "folds": scheme | {"scored": "every walk_forward fold of the race days from train_start"},
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": n_boot,
            "seed": int(spec.seed),
        },
        "bets": mining.BETS,
        "selection": "predicted_final@T-<checkpoint>",
        "comparators": dict(mining.COMPARATORS),
    } | (day_cap.cap_record() if record is None else dict(record))


# --------------------------------------------------------------------------- folds and screen


@dataclass(frozen=True)
class _Fold:
    name: str
    train_end: date
    train_days: np.ndarray
    test_days: np.ndarray


def _folds(days: np.ndarray) -> list[_Fold]:
    """Every walk-forward fold of the race days (config/folds.yaml)."""
    unique = np.unique(days)
    folds = walk_forward(pd.Series(unique), scheme=load_country_scheme(COUNTRY))
    return [
        _Fold(f.test_start.isoformat(), f.train_end, unique[f.train_idx], unique[f.test_idx])
        for f in folds
    ]


def _lean(sub: pd.DataFrame, spec: MiningSpec) -> pd.DataFrame:
    """The starter rows of a checkpoint with what the screen reads, race and meeting as integer
    codes (the same groups as the ids, factorised once rather than per fold and feature)."""
    starter = mining.starters(sub)
    rows = sub.loc[starter]
    return pd.DataFrame(
        {
            "race_id": pd.factorize(rows["race_id"].to_numpy())[0],
            "meeting_id": pd.factorize(rows["meeting_id"].to_numpy())[0],
            "won": rows["won"].to_numpy(dtype=bool),
            "ln_q_final": rows["ln_q_final"].to_numpy(dtype=float),
            ERA: rows[ERA].to_numpy(dtype=bool),
            **{f: rows[f].to_numpy() for f in spec.features},
        }
    )


def _screen(leans: dict[int, tuple[pd.DataFrame, np.ndarray]], spec: MiningSpec, fold: _Fold):
    """The discovery screen on the fold's training starters (`_lean` rows and their days): one
    row per (checkpoint, feature), BH over all of them."""
    rows = []
    for cp, (lean, days) in leans.items():
        train = lean.loc[np.isin(days, fold.train_days)]
        for feature in spec.features:
            row = {"fold": fold.name, "checkpoint": int(cp), "feature": feature}
            try:
                fit = mining._fit_one(train, feature)
                row |= {"status": "scored", "p": fit["p"], "coef": fit["coef"], "error": ""}
            except Exception as exc:  # a failed screen fit is no survivor; the run goes on
                error = f"{type(exc).__name__}: {exc}"
                row |= {"status": "failed", "p": math.nan, "coef": math.nan, "error": error}
            rows.append(row)
        del train
    table = pd.DataFrame(rows)
    table["survivor"] = benjamini_hochberg(table["p"].to_numpy(dtype=float), spec.fdr_q)
    return table


# --------------------------------------------------------------------------- one member


def _incomplete(codes: np.ndarray, ok: np.ndarray, n: int) -> np.ndarray:
    """Per race code, whether a row of it is not ok."""
    return np.bincount(codes, weights=~ok, minlength=n) > 0


def _member(
    sub: pd.DataFrame,
    days: np.ndarray,
    folds: list[_Fold],
    survivors: dict[tuple[str, int], list[str]],
    checkpoint: int,
    name: str,
    run: str,
    *,
    ridge: float,
    train_start: date,
) -> tuple[pd.DataFrame | None, np.ndarray, list[dict], list[str]]:
    """The member's out-of-fold rows (EXPORT), their positions in `sub`, the scored races it
    could not predict and one note per fold."""
    race = sub["race_id"].to_numpy()
    codes, uniques = pd.factorize(race)
    n_races = len(uniques)
    won = sub["won"].to_numpy(dtype=bool)
    era = sub[ERA].to_numpy(dtype=bool)
    ln_q = sub["ln_q_final"].to_numpy(dtype=float)
    ln_proj = sub["ln_q_proj"].to_numpy(dtype=float)
    starter = mining.starters(sub)
    horse = sub["horse_id"].to_numpy()
    start_ns = np.datetime64(train_start, "ns")
    parts, positions, missing, notes = [], [], [], []
    for fold in folds:
        scored = np.isin(days, fold.test_days)
        if not scored.any():
            continue
        scored_races = np.unique(codes[scored])
        features = survivors.get((fold.name, checkpoint), [])

        def lost(races: np.ndarray, reason: str, fold: _Fold = fold) -> None:
            missing.extend(
                {
                    "member": name,
                    "run": run,
                    "checkpoint": int(checkpoint),
                    "member_fold": fold.name,
                    "race_id": uniques[c],
                    "reason": reason,
                }
                for c in races
            )

        if not features:
            lost(scored_races, NO_SURVIVOR)
            notes.append(f"{fold.name}: {NO_SURVIVOR}")
            continue
        x = sub[features].to_numpy(dtype=float)
        has_x = np.isfinite(x).all(axis=1)
        gaps = {
            f: _incomplete(codes, np.isfinite(x[:, i]), n_races) for i, f in enumerate(features)
        }
        gaps["ln_q_proj"] = _incomplete(codes, np.isfinite(ln_proj), n_races)
        bad = [c for c in scored_races if any(g[c] for g in gaps.values())]
        for c in bad:
            columns = [f for f, g in gaps.items() if g[c]]
            lost(np.array([c]), f"missing on a runner: {', '.join(columns)}")
        test = scored & ~_incomplete(codes, has_x & np.isfinite(ln_proj), n_races)[codes]
        if not test.any():
            notes.append(f"{fold.name}: no race to predict")
            continue
        train = np.isin(days, fold.train_days) & mining._fit_rows(
            codes, has_x & np.isfinite(ln_q), starter
        )
        try:
            mean, std, beta, gamma = mining._fit_fold(x, codes, won, ln_q, era, train, ridge=ridge)
        except Exception as exc:  # a failed fit predicts nothing; the run goes on
            reason = f"fit failed, {type(exc).__name__}: {exc}"
            lost(np.unique(codes[test]), reason)
            notes.append(f"{fold.name}: {reason}")
            continue
        u = ln_proj[test] * (1.0 + gamma * era[test]) + ((x[test] - mean) / std) @ beta
        logp = mining._log_softmax(u, codes[test])
        at = np.flatnonzero(test)
        parts.append(
            pd.DataFrame(
                {
                    "race_id": race[test],
                    "horse_id": horse[test],
                    "member": name,
                    "logp": logp,
                    "p": np.exp(logp),
                    "member_fold": fold.name,
                    "member_train_end": np.full(len(at), np.datetime64(fold.train_end, "ns")),
                    "member_train_start": np.full(len(at), start_ns),
                }
            )
        )
        positions.append(at)
        notes.append(f"{fold.name}: {len(np.unique(codes[test]))} races on {', '.join(features)}")
    if not parts:
        return None, np.array([], dtype=int), missing, notes
    return pd.concat(parts, ignore_index=True), np.concatenate(positions), missing, notes


def _scored_rows(sub: pd.DataFrame, preds: pd.DataFrame, at: np.ndarray) -> pd.DataFrame:
    """The predicted rows with what the bets and the gain read (as the confirmation's)."""
    picked = sub.iloc[at]
    return pd.DataFrame(
        {
            "race_id": preds["race_id"].to_numpy(),
            "horse_id": preds["horse_id"].to_numpy(),
            "meeting_id": picked["meeting_id"].to_numpy(),
            "p": preds["p"].to_numpy(dtype=float),
            "won": picked["won"].to_numpy(dtype=bool),
            "ln_q_final": picked["ln_q_final"].to_numpy(dtype=float),
            "ln_q_proj": picked["ln_q_proj"].to_numpy(dtype=float),
            "win_dividend": picked["win_dividend"].to_numpy(dtype=float),
            STARTER: mining.starters(picked),
            **{c: picked[c].array for c in mining.CAP_ORDER if c in picked.columns},
        }
    )


def _table_rows(
    rows: pd.DataFrame | None,
    spec: MiningSpec,
    base: dict,
    notes: list[str],
    *,
    n_boot: int,
    level: float,
    checkpoint: int,
    cap_yen: int | None,
) -> list[dict]:
    """One table row per k: the confirmation's figures, failed at every k without a row."""
    folds = "; ".join(notes)
    if rows is None:
        failed = base | mining._NO_BET | mining.NO_CAP
        failed |= {"log_loss_gain": math.nan, "n_races": 0, "status": "failed", "folds": folds}
        error = "the member predicts no race"
        return [failed | {"k": float(k), "error": error} for k in spec.k_grid]
    scored = base | {"n_races": int(rows["race_id"].nunique()), "folds": folds}
    try:
        gain = mining._gain(rows)
    except Exception:  # a diagnostic: NaN when the final price cannot score the races
        gain = math.nan
    out = []
    for k in spec.k_grid:
        row = scored | {"k": float(k), "log_loss_gain": gain}
        try:
            row |= mining._settle(
                rows,
                float(k),
                n_boot=n_boot,
                level=level,
                seed=spec.seed,
                checkpoint=checkpoint,
                cap_yen=cap_yen,
            )
            row |= {"status": "scored", "error": ""}
        except Exception as exc:  # a k that cannot be settled is a failed record
            error = f"{type(exc).__name__}: {exc}"
            row |= dict(mining._NO_BET) | mining.NO_CAP | {"status": "failed", "error": error}
        out.append(row)
    return out


# --------------------------------------------------------------------------- records, report


def _records(
    table: pd.DataFrame,
    spec: MiningSpec,
    *,
    family: str,
    spec_hash: str,
    train_start: date,
    sha: str,
    level: float,
    sources: tuple[str, ...],
    cap_yen: int | None,
):
    tested = len(spec.features) * len(spec.checkpoints)
    for row in table.itertuples(index=False):
        cp = int(row.checkpoint)
        params = {
            "run": str(row.run),
            "checkpoint": cp,
            "k": float(row.k),
            "member": str(row.member),
            "train_start": train_start.isoformat(),
            "selection": f"predicted_final@T-{cp}",
            "pool": mining.POOL,
            "stake_yen": int(mining.STAKE),
            "ci_level": level,
            "variants_searched": tested,
            "spec_hash": spec_hash,
        } | mining.cap_params(row._asdict(), cap_yen=cap_yen)
        if row.run == "placebo":
            params["shuffle_seed"] = int(spec.seed)
        metrics: list[FoldMetric] = []
        notes = {"folds": str(row.folds)} if row.folds else {}
        if row.status == "failed":
            notes["error"] = str(row.error)
        if row.status == "scored":
            n_bets, n_races = int(row.n_bets), int(row.n_races)
            fold = mining.WALK_FORWARD
            if math.isfinite(row.log_loss_gain):
                metrics.append(
                    FoldMetric(fold, "log_loss_gain", float(row.log_loss_gain), None, None, n_races)
                )
            metrics.append(FoldMetric(fold, "n_bets", float(n_bets), None, None, n_bets))
            if n_bets > 0:
                metrics += [
                    FoldMetric(
                        fold,
                        "return_per_100",
                        float(row.return_per_100),
                        float(row.ci_lo),
                        float(row.ci_hi),
                        n_bets,
                    ),
                    FoldMetric(fold, "n_meetings", float(row.n_meetings), None, None, n_bets),
                    mining.refund_metric(fold, row),
                ]
        yield RunRecord(
            hypothesis_id=f"P{TICKET}",
            family_id=family,
            variant=mining._variant(row),
            ticket=TICKET,
            git_sha=sha,
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=sources,
            fold_scheme=f"walk_forward:from-{train_start.isoformat()}",
            components={"harness": "research/member_backfill.py", "family": spec.family_id},
            params=params,
            metrics=tuple(metrics),
            status=str(row.status),
            notes=notes or None,
        )


def _report(
    spec: MiningSpec,
    family: str,
    train_start: date,
    table: pd.DataFrame,
    selections: pd.DataFrame,
    missing: pd.DataFrame,
    ids: list[str],
    cap_yen: int | None,
) -> str:
    fmt = mining._fmt
    lines = [
        f"# Member backfill: {spec.family_id} from {train_start} (#{TICKET})",
        "",
        f"- family: {family}",
        f"- method: {METHOD}",
        f"- placebo: {PLACEBO}, seed {spec.seed}",
        f"- bets: {mining.BETS}; k grid {', '.join(f'{float(k):g}' for k in spec.k_grid)}",
        f"- day cap: {day_cap.cap_text(cap_yen)}, as the family is frozen (D19)",
        f"- registry runs: {len(ids)}, failed {int((table['status'] == 'failed').sum())}",
        "",
        "| run | T-k | k | member | status | races | bets | return per ¥100 | lo | hi | LL gain |",
        "|" + "---|" * 11,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.run} | {int(r.checkpoint)} | {float(r.k):g} | {r.member} | {r.status} | "
            f"{int(r.n_races)} | {int(r.n_bets)} | {fmt(r.return_per_100)} | {fmt(r.ci_lo)} | "
            f"{fmt(r.ci_hi)} | {fmt(r.log_loss_gain)} |"
        )
    lines += ["", "## Survivors per fold", ""]
    kept = selections.loc[selections["survivor"].to_numpy(dtype=bool)]
    for (fold, cp), group in selections.groupby(["fold", "checkpoint"], sort=True):
        names = kept.loc[(kept["fold"] == fold) & (kept["checkpoint"] == cp), "feature"]
        failed = int((group["status"] == "failed").sum())
        lines.append(
            f"- {fold} T-{int(cp)}: {', '.join(names) or 'none'}"
            + (f" ({failed} failed screen fits)" if failed else "")
        )
    lines += ["", "## Scored races not predicted", ""]
    if missing.empty:
        lines.append("None.")
    else:
        counts = missing.groupby(["member", "reason"]).size()
        lines += [f"- {m}: {n} races, {reason}" for (m, reason), n in counts.items()]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the run


def backfill(
    frame: pd.DataFrame,
    spec: MiningSpec,
    *,
    train_start: date,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
    sources: Sequence[str] = mining.SOURCES,
) -> Backfill:
    """`spec`'s members out of fold, trained from `train_start` (see the module docstring)."""
    out_dir = Path(out_dir)
    sources = tuple(sources)
    days_all = _refuse(frame, spec, train_start, out_dir)
    family = family_name(spec, train_start)
    record = day_cap.cap_record(registry.frozen_spec(family))
    body = backfill_spec(spec, train_start=train_start, n_boot=n_boot, record=record)
    spec_hash, cap_yen = registry.freeze_family(family, body), day_cap.frozen_cap(body)
    members_dir = paths.data_dir() / "features" / COUNTRY / "members"
    level = mining._ci_level()

    keep = days_all >= np.datetime64(train_start, "D")  # nothing before the start is read
    columns = list(dict.fromkeys((*mining.CONFIRM_REQUIRED, *spec.features)))
    columns += [c for c in day_cap.SPINE if c in frame.columns and c not in columns]
    data = frame.loc[keep, columns].reset_index(drop=True)
    days = days_all[keep]
    folds = _folds(days)
    subs: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}
    for cp in spec.checkpoints:
        at = data["checkpoint"].to_numpy() == cp
        subs[int(cp)] = (data.loc[at].reset_index(drop=True), days[at])
    del data

    leans = {
        cp: (_lean(sub, spec), days_cp[mining.starters(sub)]) for cp, (sub, days_cp) in subs.items()
    }
    screens = [_screen(leans, spec, fold) for fold in folds]
    del leans
    selections = pd.concat(screens, ignore_index=True) if screens else pd.DataFrame()
    survivors: dict[tuple[str, int], list[str]] = {}
    for s in screens:
        for r in s.loc[s["survivor"]].itertuples(index=False):
            survivors.setdefault((r.fold, int(r.checkpoint)), []).append(str(r.feature))

    rows: list[dict] = []
    members: dict[str, Path] = {}
    missing: list[dict] = []
    for cp, (sub, cp_days) in subs.items():
        for run in RUNS:
            name = member_name(spec, run, cp, train_start=train_start)
            data = (
                shuffle_within_race(sub, list(spec.features), seed=spec.seed)
                if run == "placebo"
                else sub
            )
            preds, at, lost, notes = _member(
                data,
                cp_days,
                folds,
                survivors,
                cp,
                name,
                run,
                ridge=float(spec.ridge),
                train_start=train_start,
            )
            missing += lost
            scored = None
            if preds is not None:
                path = mining._write_member(preds[list(EXPORT)], members_dir / f"{name}.parquet")
                members[name] = path
                scored = _scored_rows(data, preds, at)
            base = {"run": run, "checkpoint": int(cp), "member": name}
            rows += _table_rows(
                scored,
                spec,
                base,
                notes,
                n_boot=n_boot,
                level=level,
                checkpoint=cp,
                cap_yen=cap_yen,
            )
            del data
    order = ["run", "checkpoint", "k", "member", "n_bets", "n_refunds", "return_per_100", "ci_lo"]
    order += ["ci_hi", "log_loss_gain", "n_meetings", "n_races", "status", "error", "folds"]
    order += list(mining.CAP_FIGURES)
    table = pd.DataFrame(rows, columns=order)
    missing_table = pd.DataFrame(missing, columns=list(MISSING))

    records = list(
        _records(
            table,
            spec,
            family=family,
            spec_hash=spec_hash,
            train_start=train_start,
            sha=mining._commit(),
            level=level,
            sources=sources,
            cap_yen=cap_yen,
        )
    )
    ids = mining._append_all(registry, records)
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{family}-{stamp}.md",
        _report(spec, family, train_start, table, selections, missing_table, ids, cap_yen),
        sources=sources,
    )
    return Backfill(
        family=family,
        train_start=train_start,
        members=members,
        missing=missing_table,
        table=table,
        selections=selections,
        report=report,
    )


# --------------------------------------------------------------------------- the overlap


BY_FOLD = ("member_fold", "races", "logloss_backfill", "logloss_incumbent", "gain", "gain_se")


def _keys(values) -> np.ndarray:
    """Race or horse ids as plain Python strings (object: pandas 3 merges no Arrow-backed key)."""
    return np.array([str(v) for v in values], dtype=object)


def _losses(preds: pd.DataFrame, races: set[str], outcomes: pd.DataFrame) -> pd.Series:
    """Per race of `races`, the winner log loss of `preds` (p renormalised over the starters)."""
    race = _keys(preds["race_id"])
    # a set lookup per row: np.isin on object arrays compares every row with every race
    at = np.fromiter((r in races for r in race), dtype=bool, count=len(race))
    rows = pd.DataFrame(
        {
            "race_id": race[at],
            "horse_id": _keys(preds["horse_id"].to_numpy()[at]),
            "p": preds["p"].to_numpy(dtype=float)[at],
        }
    )
    joined = rows.merge(outcomes, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    if joined["won"].isna().any():
        raise ValueError("a predicted runner is not in the frame")
    index = pd.RangeIndex(len(joined))
    result = scoring.per_race_log_loss(
        pd.Series(joined["p"].to_numpy(dtype=float), index=index),
        pd.Series(joined["won"].to_numpy(dtype=bool), index=index),
        pd.Series(joined["race_id"].to_numpy(dtype=object), index=index),
        pd.Series(~joined[STARTER].to_numpy(dtype=bool), index=index),
    )
    return result.per_race


def compare_overlap(backfill: pd.DataFrame, incumbent: pd.DataFrame, *, frame: pd.DataFrame):
    """Two members' exports on exactly the races both predict (see the module docstring)."""
    mine = set(_keys(backfill["race_id"]))
    theirs = set(_keys(incumbent["race_id"]))
    both = mine & theirs
    outcomes = pd.DataFrame(
        {
            "race_id": _keys(frame["race_id"]),
            "horse_id": _keys(frame["horse_id"]),
            "won": frame["won"].to_numpy(dtype=bool),
            STARTER: mining.starters(frame),
        }
    ).drop_duplicates(["race_id", "horse_id"])
    by_fold = pd.DataFrame(columns=list(BY_FOLD))
    if both:
        loss_b = _losses(backfill, both, outcomes)
        loss_i = _losses(incumbent, both, outcomes)
        mean_b, mean_i = float(loss_b.mean()), float(loss_i.mean())
        use = bool(mean_b <= mean_i)
        by_fold = _by_fold(backfill, loss_b, loss_i)
    else:
        mean_b = mean_i = math.nan
        use = False
    return Overlap(
        races=sorted(both),
        only_backfill=len(mine - theirs),
        only_incumbent=len(theirs - mine),
        logloss_backfill=mean_b,
        logloss_incumbent=mean_i,
        use_backfill=use,
        by_fold=by_fold,
    )


def _by_fold(backfill: pd.DataFrame, loss_b: pd.Series, loss_i: pd.Series) -> pd.DataFrame:
    """The comparison per fold of the paired races (the backfill's member_fold), `BY_FOLD`."""
    folds = pd.Series(
        backfill["member_fold"].astype(str).to_numpy(dtype=object),
        index=_keys(backfill["race_id"]),
    )
    folds = folds[~folds.index.duplicated()]
    races = loss_b.index.intersection(loss_i.index)
    paired = pd.DataFrame(
        {
            "member_fold": folds.reindex(races).to_numpy(dtype=object),
            "b": loss_b.reindex(races).to_numpy(dtype=float),
            "i": loss_i.reindex(races).to_numpy(dtype=float),
        }
    )
    paired["gain"] = paired["i"] - paired["b"]
    rows = []
    for fold, group in paired.groupby("member_fold", sort=True):
        n = len(group)
        se = float(group["gain"].std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        rows.append(
            {
                "member_fold": str(fold),
                "races": n,
                "logloss_backfill": float(group["b"].mean()),
                "logloss_incumbent": float(group["i"].mean()),
                "gain": float(group["gain"].mean()),
                "gain_se": se,
            }
        )
    return pd.DataFrame(rows, columns=list(BY_FOLD))


# --------------------------------------------------------------------------- the stack's warm-up


def _unit_index(d: date, months: int, anchor_month: int) -> int:
    """The scheme unit holding `d`, as a running number."""
    return (d.year * 12 + d.month - anchor_month) // months


def stack_windows(level2: stacking.Level2) -> list[StackWindow]:
    """Per fold of `level2`, its warm-up in scheme units against `stack_min_train` (D9(a))."""
    scheme = load_country_scheme(COUNTRY)
    if scheme.unit not in _MONTHS_PER_UNIT:
        raise ValueError(f"the stack's warm-up is counted in months, not {scheme.unit}s")
    months = _MONTHS_PER_UNIT[scheme.unit]
    need = load_country_warmups(COUNTRY).stack_min_train
    present = stacking._present_rows(level2)
    days = pd.to_datetime(level2.frame["race_date"]).dt.date.to_numpy()
    out = []
    for fold in level2.folds:
        idx = np.asarray(fold.train_idx, dtype=int)
        idx = idx[present[idx]]
        first = min(days[idx]) if len(idx) else None
        quarters = 0
        if first is not None:
            quarters = _unit_index(fold.test_start, months, scheme.anchor_month) - _unit_index(
                first, months, scheme.anchor_month
            )
        out.append(
            StackWindow(
                test_start=fold.test_start,
                first_prediction=first,
                quarters=int(quarters),
                eligible=bool(quarters >= need),
            )
        )
    return out
