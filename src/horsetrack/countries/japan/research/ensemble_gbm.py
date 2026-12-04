"""Gradient-boosting all-feature variants as ensemble members (#813; epic #790).

One big model on every frozen feature of the member families (board flow, #810, and market form,
#811, now: `feature_union`; each later group enters as a new variant), scikit-learn's
`HistGradientBoostingClassifier` on won (LightGBM is not a dependency), walk-forward, beside the
mining harness (`research/mining.py`), whose frame, folds, bets and records it shares.

The input frame is `mining.confirm`'s: one row per race x horse x checkpoint with race_id,
horse_id, race_date, meeting_id, checkpoint, won, ln_q_final, ln_q_proj, win_dividend (per ¥100,
null when the horse lost), era_pre_reform, starter and the feature columns. A missing feature value
is the model's to handle (the histogram trees route NaN); a race where a runner lacks its price is
left out of that fit (ln_q_final) or prediction (ln_q_proj). #1067: a runner on the T-k field
scratched after T-k (`starter` False) is predicted with its race but never fitted, validated or
binned (the fit reads the starters, a race with a late scratch staying in it); a bet on it is a
refund (`mining.win_bets`), counted in the table's n_refunds.

Two forms, each over the frozen grid max_depth x learning_rate at `max_iter` iterations:

- "input": ln q is a column of X beside era_pre_reform and the raw features;
- "offset": ln q enters as an offset. The binary model logit P(won) = logit(q) + f(x) is fitted
  without per-row offsets, which scikit-learn's trees do not take, by weighting each loser by
  q / (1 - q) (a winner by 1): that weighted log loss is minimised at the same f(x) as the
  offset model's, whatever the spread of q at x. f's inputs are era_pre_reform and the features.

`run(frame, spec, *, registry, out_dir, n_boot)`:

- refuses, before any fit, record or file: a missing column, a missing won or era_pre_reform
  value, a repeated (race_id, horse_id, checkpoint), no race day after `scored_after`, a holdout
  day, an empty or repeated grid or k grid (ValueError); an `out_dir` inside the repository
  (`LicensedOutputInRepo`); and another spec frozen on `spec.family_id` (`FamilyAlreadyFrozen`,
  from freezing `family_spec(spec)` there first);
- per checkpoint, run ("real", or "placebo" on the features shuffled within race with
  `spec.seed`), variant and `core.eval.folds.walk_forward` fold of config/folds.yaml whose test
  window starts after `scored_after`: fits on the fold's training rows only, early-stopped on an
  inner chronological split of them (the latest `VALIDATION_SHARE` of their race days validate,
  passed as X_val; never scikit-learn's random split), and predicts the fold's test rows with
  ln_q_proj in place of ln_q_final, p the softmax of the logits within race. The early-stopped
  model predicts: the validation days are not refitted;
- writes each member's out-of-fold rows to `features/japan/members/<member>.parquet` under the
  data directory in `models.stacking.join_members`'s format, `gbm_<variant>_v1-t<k>` and its
  placebo `gbm_<variant>_v1-placebo-t<k>`;
- per k, bets Win ¥100 on every horse with p / exp(ln_q_proj) >= k (`mining.win_bets`), settled
  at win_dividend with the meeting bootstrap (D7), beside the log-loss gain over the final price;
- appends one record per (variant, run, checkpoint, k) to `spec.family_id`, read as leaderboard
  rows by `leaderboard_backfill`, and writes the private report through `write_report` (the
  frame is built on JRA-VAN boards, D21).

`joined_frame(flow, form)` is the real input: the outer join on (race_id, horse_id, checkpoint)
of the board-flow harness frame (`money_flow.harness_frame`) and the market-form mining frame
(`market_form_run.build_frame`), each family's features its own (NaN where it lacks the row),
the prices and `starter` from the form side where it has the row, else the flow side, and one
meeting id per meeting (the flow side's 'date:venue' mapped to the form side's store id through
the races both carry). A repeated key, a won or race day the two disagree on, or a holdout day is
a ValueError. The command `horsetrack japan ensemble-gbm freeze|run` freezes `family_spec` and
runs the family on the real frame from the master frame's first day (`FRAME`).

v2 (#1025, `FAMILY_V2`): `v2_spec(*, base, packs, **grid)` is a `GbmSpecV2` whose variants are v1's
grid on v1's inputs (`base`) plus `rule_features.RULE_COLUMNS`, the rules-only input (ln q, era and
the rule columns) at the pack design (the grid's first max_depth and last learning rate) per form,
and each of the owner's `PACKS` as (with, without) pairs at that design, frozen in the spec's
`packs`. A variant reads its own `features` and derives its `terms` (the year trend, each rule
column times the year from the reform, era_pre_reform left out, or the recency weights chosen
walk-forward, `_Recency`); its members are `gbm_<variant>_v2-t<k>` and
`gbm_<variant>_v2-placebo-t<k>`, and a column NaN on every row at a checkpoint is named in its
records' notes (`missing_inputs`) unless `nan_by_design` names it there. v1's
spec, names and records do not change. `real_v2_frame` adds `rule_features`' columns and the board
moves to the joined frame; `ensemble-gbm freeze|run --v2` builds it and freezes and runs it, and
both refuse (a failed record for `run`) while `unbuilt_columns` names a pack column (#1125).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from sklearn.ensemble import HistGradientBoostingClassifier

from horsetrack.core import env, paths
from horsetrack.core.eval.fdr import shuffle_within_race
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import (
    FamilyAlreadyFrozen,
    FoldMetric,
    RecordRefused,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START
from horsetrack.countries.japan.research import (
    market_form,
    market_form_run,
    mining,
    money_flow,
    rule_features,
)

FAMILY = "japan-ensemble-gbm-v1"
TICKET = 813
COUNTRY = mining.COUNTRY
SOURCES = mining.SOURCES
FORMS = ("input", "offset")
MAX_DEPTHS = (3, 6)
LEARNING_RATES = (0.05, 0.1)
MAX_ITER = 300
VALIDATION_SHARE = 0.1  # the latest tenth of a fold's training race days validate (at least one)
N_ITER_NO_CHANGE = 10  # scikit-learn's default patience, on the validation loss
RUNS = mining.RUNS
ERA = mining.ERA
REQUIRED = mining.CONFIRM_REQUIRED
EXPORT = mining.EXPORT
FOLD = mining.WALK_FORWARD
_Q_MAX = 1.0 - 1e-9  # q below 1, so a loser's weight q / (1 - q) stays finite
METHOD = {
    "model": (
        "sklearn HistGradientBoostingClassifier on won, X the raw feature values and "
        "era_pre_reform (missing values routed by the trees), scoring 'loss', other parameters "
        "at their defaults"
    ),
    "input": "ln_q_final a column of X",
    "offset": (
        "ln q an offset: logit P(won) = logit(q_final) + f(x), fitted by weighting each loser "
        "by q / (1 - q) and each winner by 1; predicted as ln_q_proj + f(x)"
    ),
    "folds": (
        "walk_forward folds of config/folds.yaml whose test window starts after scored_after; "
        "each fits on its training rows only"
    ),
    "tuning": (
        f"early stopping (n_iter_no_change {N_ITER_NO_CHANGE}) on X_val, the latest "
        f"{VALIDATION_SHARE:g} of the fold's training race days (at least one); the early-stopped "
        "model predicts, without a refit"
    ),
    "predict": "the fold's test rows with ln_q_proj in place of ln_q_final, p the softmax in race",
}
PLACEBO = "the same pipeline on the features shuffled within race (seed)"
FRAME = (
    "joined_frame: the outer join on (race_id, horse_id, checkpoint) of money_flow.real_frame "
    "(every FEATURE_COLUMNS, the full-era fold nowcasts) and market_form_run.load_frame, both "
    "from the master frame's FRAME_START (the capture panel's first day) to the run's last day; "
    "each family's features its own, NaN where it lacks the starter; ln_q_final, ln_q_proj and "
    "win_dividend from the form side where it has the row, else the flow side; one meeting id "
    "per meeting (the bootstrap cluster) whichever side the row came from"
)

# #1025: v2, the rule findings and the late path as inputs, and the owner's packs (2026-12-01)
FAMILY_V2 = "japan-ensemble-gbm-v2"
TICKET_V2 = 1025
RULE_COLUMNS = rule_features.RULE_COLUMNS
HALF_LIVES = (2.0, 4.0)  # seasons (years); the recency pack picks one walk-forward
RATIO_COLUMNS = ("ratio_t11", "ratio_t6", "ratio_change")
MOVE_COLUMNS = ("move_observed", "move_projected", "move_unexpected")
RACE_TYPE_COLUMNS = ("class_code", "surface_code", "distance_band", "field_band")
PACK_COLUMNS = {
    "price_ratio": RATIO_COLUMNS,
    "move": MOVE_COLUMNS,
    "timing": rule_features.TIMING_COLUMNS,
    "d_hat": ("d_hat",),
    "race_type": (*RACE_TYPE_COLUMNS, *RATIO_COLUMNS, *MOVE_COLUMNS),
    "era_term": (),
    "recency": (),
    "effect_x_year": (),
    "sales": rule_features.SALES_COLUMNS,
    "trajectory": rule_features.TRAJECTORY_COLUMNS,
}
PACKS = tuple(PACK_COLUMNS)
PACK_INPUTS = {
    "price_ratio": (
        "the out-of-fold stack_c4_v2 ratio ln(p / q_proj) at T-11 (ratio_t11) and T-6 (ratio_t6, "
        "NaN at T-11) and its change (ratio_change, NaN at T-11)"
    ),
    "move": (
        "the T-11 to T-6 move (NaN at T-11): observed (ln q of the T-6 board less the T-11 "
        "board's), projected (ln_q_proj's) and unexpected (observed less an earlier-fold "
        "forecast, #1068's protocol)"
    ),
    "timing": (
        "rule_features.timing_features: each pool's board age at the decision, minutes since the "
        "Win board last changed, its changes in (T-11, T-6] (NaN at T-11), the post's JST hour "
        "and the race's number on the card"
    ),
    "d_hat": "#1050's forecast of the remaining move at T-6 (ln_q_proj_t6v1 less ln q at T-6)",
    "race_type": (
        "race class, surface, distance band and field band as codes known at T-k, beside the "
        "ratio and move columns they cross (the trees cross them); its pair drops the codes only"
    ),
    "era_term": "the year as a continuous trend beside era_pre_reform; its pair drops both",
    "recency": (
        "training rows weighted 0.5 ** (age / h), age in years from the fold's train_end, h in "
        "half_lives chosen per fold by the lower summed out-of-fold log loss of the earlier folds "
        "(the first fold takes the first)"
    ),
    "effect_x_year": (
        "each rule column times (year - the 2014-06-07 reform) beside the year trend; its pair is "
        "the era term alone"
    ),
    "sales": (
        "rule_features.sales_features: the Win and Place pool totals at the decision (the "
        "history's pool investments), the Win pool's growth since T-11, T-6 and over 5 minutes "
        "and the runner's share of that new money"
    ),
    "trajectory": (
        "rule_features.trajectory_features: velocity, acceleration, minutes since a price change, "
        "their ranks, the board's entropy change, inflow concentration and its favourite and "
        "long-shot shares, rising runners, the pool's velocity; on board stamps, NaN without a "
        "window's capture"
    ),
}
# NaN at T-11 by design (PACK_INPUTS): the T-6 ratio, its change and the T-11 to T-6 moves
T6_ONLY_COLUMNS = (*RATIO_COLUMNS[1:], *MOVE_COLUMNS)


def nan_by_design(checkpoint: int) -> frozenset[str]:
    """The v2 columns NaN on every row at T-`checkpoint` by design (PACK_INPUTS' T-6-only columns
    and `rule_features.nan_by_design`): never a missing input."""
    k = int(checkpoint)
    t6_only = T6_ONLY_COLUMNS if k > 6 else ()
    return frozenset((*rule_features.nan_by_design(k), *t6_only))


def unbuilt_columns(frame: pd.DataFrame) -> list[str]:
    """The pack columns (PACK_COLUMNS) the v2 build left NaN on every row at a checkpoint where
    they are not NaN by design, in PACK_COLUMNS' order."""
    columns = list(dict.fromkeys(c for cols in PACK_COLUMNS.values() for c in cols))
    unbuilt: set[str] = set()
    for k, rows in frame.groupby("checkpoint", sort=True):
        design = nan_by_design(int(k))
        unbuilt |= {
            c for c in columns if c not in design and (c not in rows or rows[c].isna().all())
        }
    return [c for c in columns if c in unbuilt]


TERMS = {
    "year": "the race day's year as a continuous trend (year + (day of year - 1) / 365.25)",
    "no_era": "era_pre_reform left out of X",
    "rules_x_year": "each rule column times (year - the reform's fractional year)",
    "recency": PACK_INPUTS["recency"],
}
FRAME_V2 = (
    f"{FRAME}; plus, from the capture panel (load_captures) and the board_t11 / board_t6 Win "
    "prices of each year, rule_features' rule, trajectory, sales and timing columns at each "
    "checkpoint, and each pack's other columns from its input where the build has it; a column "
    "the build lacks is NaN, named as a missing input in the frame report and in each record of "
    "a variant that reads it"
)
GRID_FIELDS = ("checkpoints", "max_depths", "learning_rates", "max_iter", "k_grid", "seed")


@dataclass(frozen=True, kw_only=True)
class GbmSpec:
    """The family's pre-registered spec: the features, the grid and the bets."""

    features: tuple[str, ...]
    family_id: str = FAMILY
    ticket: int = TICKET
    checkpoints: tuple[int, ...] = (11, 6)
    scored_after: date = date(2019, 12, 31)
    forms: tuple[str, ...] = FORMS
    max_depths: tuple[int, ...] = MAX_DEPTHS
    learning_rates: tuple[float, ...] = LEARNING_RATES
    max_iter: int = MAX_ITER
    k_grid: tuple[float, ...] = (1.1, 1.25, 1.5, 2.0)
    seed: int = TICKET


@dataclass(frozen=True, kw_only=True)
class GbmSpecV2(GbmSpec):
    """#1025's spec: v1's grid on v1's inputs (`base`) plus the rule and late-path columns, the
    rules-only input and the owner's `packs`; `features` is every column a variant reads."""

    family_id: str = FAMILY_V2
    ticket: int = TICKET_V2
    seed: int = TICKET_V2
    base: tuple[str, ...] = ()
    packs: tuple[str, ...] = ()
    half_lives: tuple[float, ...] = HALF_LIVES


@dataclass(frozen=True)
class Variant:
    """One grid point; `name` is file-safe, e.g. 'offset_d6_lr0p05'. A v2 variant also names the
    feature columns it reads (`features`, beside ln q and era_pre_reform), the terms it derives
    (`terms`) and a `label` prefixing its name."""

    form: str
    max_depth: int
    learning_rate: float
    features: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    label: str = ""
    version: int = 1

    @property
    def name(self) -> str:
        rate = f"{float(self.learning_rate):g}".replace(".", "p").replace("-", "m")
        core = f"{self.form}_d{int(self.max_depth)}_lr{rate}"
        return f"{self.label}_{core}" if self.label else core


@dataclass(frozen=True)
class GbmRun:
    """One row per (variant, run, checkpoint, k), the member files by member, the report."""

    table: pd.DataFrame
    members: dict[str, Path]
    report: Path


def feature_union() -> tuple[str, ...]:
    """The frozen features of every member family available now, in order, each once: the board
    flow (#810, `money_flow.FEATURE_COLUMNS`) and the market form (#811, `market_form.FEATURES`)."""
    return tuple(dict.fromkeys((*money_flow.FEATURE_COLUMNS, *market_form.FEATURES)))


def variants(spec: GbmSpec) -> list[Variant]:
    """One variant per grid point, form x max_depth x learning_rate (v2: `_v2_variants`)."""
    if isinstance(spec, GbmSpecV2):
        return _v2_variants(spec)
    return [
        Variant(str(form), int(depth), float(rate))
        for form in spec.forms
        for depth in spec.max_depths
        for rate in spec.learning_rates
    ]


def member_name(variant: Variant, run: str, checkpoint: int) -> str:
    """`gbm_<variant>_v1-t<k>`, its placebo `gbm_<variant>_v1-placebo-t<k>` (v2: `_v2`)."""
    tail = "" if run == "real" else f"-{run}"
    return f"gbm_{variant.name}_v{int(variant.version)}{tail}-t{int(checkpoint)}"


def v2_spec(
    *, base: tuple[str, ...] | None = None, packs: tuple[str, ...] | None = None, **overrides
) -> GbmSpecV2:
    """#1025's spec: `base` v1's inputs (default `feature_union()`), `packs` the owner's packs
    (default every one of PACKS), `overrides` v1's grid fields (GRID_FIELDS)."""
    base = tuple(feature_union() if base is None else base)
    packs = PACKS if packs is None else tuple(packs)
    unknown = [p for p in packs if p not in PACK_COLUMNS]
    if unknown or len(set(packs)) < len(packs):
        raise ValueError(f"unknown or repeated packs {list(packs)}; the packs are {list(PACKS)}")
    bad = [name for name in overrides if name not in GRID_FIELDS]
    if bad:
        raise ValueError(f"v2_spec overrides only {list(GRID_FIELDS)}, got {bad}")
    added = [c for p in PACKS if p in packs for c in PACK_COLUMNS[p]]
    features = tuple(dict.fromkeys((*base, *RULE_COLUMNS, *added)))
    return GbmSpecV2(features=features, base=base, packs=packs, **overrides)


def _pack_variants(spec: GbmSpecV2, pack: str, form: str) -> list[tuple[Variant, Variant]]:
    """The pack's (with, without) pairs at the pack design of `form`: the first max_depth and the
    last learning_rate of the grid."""
    depth, rate = int(spec.max_depths[0]), float(spec.learning_rates[-1])
    full = tuple(dict.fromkeys((*spec.base, *RULE_COLUMNS)))

    def make(label: str, features=full, terms=()) -> Variant:
        return Variant(form, depth, rate, tuple(features), tuple(terms), label, 2)

    grid = make("")
    if pack == "era_term":
        return [(make("era_term", terms=("year",)), make("no_era", terms=("no_era",)))]
    if pack == "effect_x_year":
        with_ = make("effect_x_year", terms=("year", "rules_x_year"))
        return [(with_, make("era_term", terms=("year",)))]
    if pack == "recency":
        return [(make("recency", terms=("recency",)), grid)]
    if pack == "race_type":
        ratio_move = (*full, *RATIO_COLUMNS, *MOVE_COLUMNS)
        return [
            (
                make("race_type", (*ratio_move, *RACE_TYPE_COLUMNS)),
                make("ratio_move", ratio_move),
            )
        ]
    return [(make(pack, (*full, *PACK_COLUMNS[pack])), grid)]


def _v2_variants(spec: GbmSpecV2) -> list[Variant]:
    """v1's grid on base plus the rule columns, the rules-only input at the pack design of each
    form, then each pack's variants (with and without), each once, in that order."""
    full = tuple(dict.fromkeys((*spec.base, *RULE_COLUMNS)))
    found = [
        Variant(str(form), int(depth), float(rate), full, (), "", 2)
        for form in spec.forms
        for depth in spec.max_depths
        for rate in spec.learning_rates
    ]
    depth, rate = int(spec.max_depths[0]), float(spec.learning_rates[-1])
    found += [Variant(str(form), depth, rate, RULE_COLUMNS, (), "rules", 2) for form in spec.forms]
    for pack in spec.packs:
        for form in spec.forms:
            for pair in _pack_variants(spec, pack, str(form)):
                found += list(pair)
    return list({v.name: v for v in found}.values())


def _pack_pairs(spec: GbmSpecV2) -> dict:
    return {
        pack: {
            "columns": list(PACK_COLUMNS[pack]),
            "inputs": PACK_INPUTS[pack],
            "pairs": [
                [a.name, b.name]
                for form in spec.forms
                for a, b in _pack_variants(spec, pack, str(form))
            ],
        }
        for pack in spec.packs
    }


def _ci_level() -> float:
    return mining._ci_level()


def family_spec(spec: GbmSpec) -> dict:
    """The pre-registered spec (plain JSON), frozen on `spec.family_id` before any fit."""
    body = _v1_body(spec)
    if not isinstance(spec, GbmSpecV2):
        return body
    return body | {
        "base": list(spec.base),
        "rule_columns": list(RULE_COLUMNS),
        "rules": (
            "rule_features.rule_indicators on the observed T-k Win board: E15's co-placer, L7's "
            "entropy quintile with config/avoidance_price.yaml's cut points, L3's tails, the "
            "favourite's odds and chance, the 5-minute late change and C1's drift"
        ),
        "variant_inputs": {
            v.name: {"features": list(v.features), "terms": list(v.terms)} for v in variants(spec)
        },
        "pack_design": {
            "max_depth": int(spec.max_depths[0]),
            "learning_rate": float(spec.learning_rates[-1]),
        },
        "packs": _pack_pairs(spec),
        "terms": dict(TERMS),
        "half_lives": [float(h) for h in spec.half_lives],
        "missing_inputs": (
            "a variant column that is NaN on every row at a checkpoint, and not NaN there by "
            "design (nan_by_design), is a missing input, named in the record's notes; the variant "
            "still runs and is recorded. freeze and run refuse while a pack column is one"
        ),
        "member": "gbm_<variant>_v2-t<checkpoint>, placebo gbm_<variant>_v2-placebo-t<checkpoint>",
        "frame": FRAME_V2,
    }


def _v1_body(spec: GbmSpec) -> dict:
    return {
        "ticket": int(spec.ticket),
        "features": list(spec.features),
        "checkpoints": [int(c) for c in spec.checkpoints],
        "scored_after": spec.scored_after.isoformat(),
        "grid": {
            "forms": list(spec.forms),
            "max_depths": [int(d) for d in spec.max_depths],
            "learning_rates": [float(r) for r in spec.learning_rates],
            "max_iter": int(spec.max_iter),
        },
        "variants": [v.name for v in variants(spec)],
        "k_grid": [float(k) for k in spec.k_grid],
        "seed": int(spec.seed),
        "method": dict(METHOD),
        "placebo": PLACEBO,
        "folds": dataclasses.asdict(load_country_scheme(COUNTRY)),
        "bootstrap": {
            "unit": "meeting",
            "level": _ci_level(),
            "sided": "one-sided",
            "seed": int(spec.seed),
        },
        "bets": mining.BETS,
        "selection": "predicted_final@T-<checkpoint>",
        "member": "gbm_<variant>_v1-t<checkpoint>, placebo gbm_<variant>_v1-placebo-t<checkpoint>",
        "frame": FRAME,
    }


# --------------------------------------------------------------------------- refusals


def _refuse(frame: pd.DataFrame, spec: GbmSpec, out_dir: Path, n_boot: int) -> None:
    """ValueError for a frame or spec that cannot run; LicensedOutputInRepo for an out_dir inside
    the repository. Nothing has been fitted, frozen or written."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    missing = [c for c in (*REQUIRED, *spec.features) if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame lacks the columns {missing}")
    for label, values in (
        ("features", spec.features),
        ("checkpoints", spec.checkpoints),
        ("forms", spec.forms),
        ("max_depths", spec.max_depths),
        ("learning_rates", spec.learning_rates),
    ):
        if not values or len(set(values)) < len(values):
            raise ValueError(f"the spec's {label} are empty or repeat one: {list(values)}")
    unknown = [f for f in spec.forms if f not in FORMS]
    if unknown:
        raise ValueError(f"unknown forms {unknown}; the forms are {list(FORMS)}")
    if set(spec.features) & set(REQUIRED):
        raise ValueError("a feature is one of the frame's key, label or price columns")
    ks = [float(k) for k in spec.k_grid]
    if not ks or len(set(ks)) < len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
        raise ValueError(f"the k grid must be distinct positive numbers, got {spec.k_grid}")
    if isinstance(spec.max_iter, bool) or not isinstance(spec.max_iter, int) or spec.max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {spec.max_iter!r}")
    for column in ("won", ERA, mining.STARTER):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; every row needs it")
    if frame.duplicated(["race_id", "horse_id", "checkpoint"]).any():
        raise ValueError("the frame repeats a (race_id, horse_id, checkpoint)")
    days = sorted({mining._as_day(v) for v in pd.unique(frame["race_date"])})
    if not days or days[-1] <= spec.scored_after:
        raise ValueError(f"no race day after scored_after {spec.scored_after}: nothing to score")
    held = [d for d in days if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{out_dir} is inside the repository and the report is built on {SOURCES}"
        )


# --------------------------------------------------------------------------- the fits


def _scored_folds(days: np.ndarray, after: date) -> list[mining._Fold]:
    """The walk-forward folds (config/folds.yaml) of the race days whose test window starts
    after `after`, each with its training and test days."""
    unique = np.unique(days)
    folds = walk_forward(pd.Series(unique), scheme=load_country_scheme(COUNTRY))
    return [
        mining._Fold(f.test_start.isoformat(), f.train_end, unique[f.train_idx], unique[f.test_idx])
        for f in folds
        if f.test_start > after
    ]


def _inner_split(days: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The training rows split by race day: the earlier days fit, the latest `VALIDATION_SHARE`
    of them (at least one) validate."""
    unique = np.unique(days[train])
    if len(unique) < 2:
        raise ValueError(f"{len(unique)} training race day(s): no inner split")
    n_val = min(len(unique) - 1, max(1, round(VALIDATION_SHARE * len(unique))))
    val = train & np.isin(days, unique[-n_val:])
    return train & ~val, val


def _weights(won: np.ndarray, ln_q: np.ndarray) -> np.ndarray:
    """The offset form's weights: 1 for a winner, q / (1 - q) for a loser."""
    q = np.minimum(np.exp(ln_q), _Q_MAX)
    return np.where(won, 1.0, q / (1.0 - q))


def _design(form: str, ln_q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """X: ln q as the first column in the input form, then era_pre_reform and the features."""
    return np.column_stack([ln_q, x]) if form == "input" else x


_REFORM_YEAR = PRICE_ERA_START.year + (PRICE_ERA_START.timetuple().tm_yday - 1) / 365.25


def _year(days: np.ndarray) -> np.ndarray:
    """Each row's race day as a continuous year (TERMS['year'])."""
    stamps = pd.DatetimeIndex(days.astype("datetime64[ns]"))
    return (stamps.year + (stamps.dayofyear - 1) / 365.25).to_numpy(dtype=np.float32)


def _matrix(sub: pd.DataFrame, features: list[str], days: np.ndarray, variant: Variant):
    """X beside ln q: era_pre_reform (unless the variant drops it), the features, then the terms
    the variant derives (the year trend, each rule column times the year from the reform)."""
    columns = [] if "no_era" in variant.terms else [sub[ERA].to_numpy(dtype=np.float32)]
    columns.append(sub[features].to_numpy(dtype=np.float32))
    if "year" in variant.terms or "rules_x_year" in variant.terms:
        year = _year(days)
        if "year" in variant.terms:
            columns.append(year)
        if "rules_x_year" in variant.terms:
            since = year - np.float32(_REFORM_YEAR)
            columns += [sub[c].to_numpy(dtype=np.float32) * since for c in RULE_COLUMNS]
    return np.column_stack(columns)


class _Recency:
    """The recency pack: per fold, one fit per half-life with each training row weighted
    0.5 ** (age / h), age in years from the fold's train_end; the fold's prediction is the
    half-life with the lower summed out-of-fold log loss over the earlier folds (the first fold
    takes the first half-life)."""

    def __init__(self, spec: GbmSpec, days: np.ndarray, won: np.ndarray) -> None:
        self.half_lives = tuple(float(h) for h in getattr(spec, "half_lives", HALF_LIVES))
        self.days, self.won = days, won
        self.loss = dict.fromkeys(self.half_lives, 0.0)

    def fold(self, fold, fit_predict, race: np.ndarray, test: np.ndarray):
        end = np.datetime64(fold.train_end, "D")
        age = (end - self.days).astype("timedelta64[D]").astype(float) / 365.25
        chosen = min(self.half_lives, key=lambda h: (self.loss[h], self.half_lives.index(h)))
        out = {}
        for h in self.half_lives:
            u, n_iter = fit_predict(np.power(0.5, np.maximum(age, 0.0) / h))
            out[h] = (mining._log_softmax(u, race[test]), n_iter)
        for h, (logp, _) in out.items():
            winners = self.won[test]
            self.loss[h] += float(-logp[winners].sum()) if winners.any() else 0.0
        return out[chosen][0], out[chosen][1], chosen


def _fit_predict(
    variant: Variant,
    spec: GbmSpec,
    x: np.ndarray,
    won: np.ndarray,
    ln_q: np.ndarray,
    ln_proj: np.ndarray,
    fit: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    rows_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """The test rows' logits from a model fitted on `fit`, early-stopped on `val`, and its
    iteration count; `rows_weight` (the recency pack's) multiplies each row's weight."""
    model = HistGradientBoostingClassifier(
        max_depth=variant.max_depth,
        learning_rate=variant.learning_rate,
        max_iter=spec.max_iter,
        early_stopping=True,
        n_iter_no_change=N_ITER_NO_CHANGE,
        random_state=spec.seed,
    )
    offset = variant.form == "offset"

    def weight(rows: np.ndarray) -> np.ndarray | None:
        w = _weights(won[rows], ln_q[rows]) if offset else None
        if rows_weight is not None:
            w = rows_weight[rows] if w is None else w * rows_weight[rows]
        return w

    model.fit(
        _design(variant.form, ln_q[fit], x[fit]),
        won[fit],
        sample_weight=weight(fit),
        X_val=_design(variant.form, ln_q[val], x[val]),
        y_val=won[val],
        sample_weight_val=weight(val),
    )
    raw = np.asarray(model.decision_function(_design(variant.form, ln_proj[test], x[test])))
    raw = raw.astype(float).ravel()
    return (raw + ln_proj[test] if offset else raw), int(model.n_iter_)


def _member(
    sub: pd.DataFrame,
    features: list[str],
    days: np.ndarray,
    folds: list[mining._Fold],
    variant: Variant,
    spec: GbmSpec,
    name: str,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """The member's out-of-fold rows (EXPORT), their positions in `sub` and one note per fold."""
    x = _matrix(sub, features, days, variant)
    race = sub["race_id"].to_numpy()
    codes = pd.factorize(race)[0]
    won = sub["won"].to_numpy(dtype=bool)
    ln_q = sub["ln_q_final"].to_numpy(dtype=float)
    ln_proj = sub["ln_q_proj"].to_numpy(dtype=float)
    # the starters fit and validate (a late scratch is not in X, nor in the binning; #1067), every
    # decision row is predicted
    fit_ok = mining._fit_rows(codes, np.isfinite(ln_q), mining.starters(sub))
    predict_ok = mining._complete(codes, np.isfinite(ln_proj))
    parts, positions, notes = [], [], []
    recency = _Recency(spec, days, won) if "recency" in variant.terms else None
    for fold in folds:
        test = np.isin(days, fold.test_days) & predict_ok
        if not test.any():
            notes.append(f"{fold.name}: no race to predict")
            continue
        try:
            fit, val = _inner_split(days, np.isin(days, fold.train_days) & fit_ok)
            fit_predict = functools.partial(
                _fit_predict, variant, spec, x, won, ln_q, ln_proj, fit, val, test
            )
            if recency is None:
                u, n_iter = fit_predict()
                logp = mining._log_softmax(u, race[test])
            else:
                logp, n_iter, chosen = recency.fold(fold, fit_predict, race, test)
                notes.append(f"{fold.name}: half-life {chosen:g}")
        except Exception as exc:  # a failed fit predicts nothing; the run goes on
            notes.append(f"{fold.name}: failed, {type(exc).__name__}: {exc}")
            continue
        at = np.flatnonzero(test)
        parts.append(
            pd.DataFrame(
                {
                    "race_id": race[test],
                    "horse_id": sub["horse_id"].to_numpy()[test],
                    "member": name,
                    "logp": logp,
                    "p": np.exp(logp),
                    "member_fold": fold.name,
                    "member_train_end": np.full(len(at), np.datetime64(fold.train_end, "ns")),
                }
            )
        )
        positions.append(at)
        notes.append(f"{fold.name}: {len(np.unique(codes[test]))} races, {n_iter} iterations")
    if not parts:
        raise ValueError(f"the member predicts no race ({'; '.join(notes) or 'no scored fold'})")
    return pd.concat(parts, ignore_index=True), np.concatenate(positions), notes


def _member_rows(
    sub: pd.DataFrame,
    days: np.ndarray,
    features: list[str],
    folds: list[mining._Fold],
    spec: GbmSpec,
    variant: Variant,
    run: str,
    checkpoint: int,
    *,
    members_dir: Path,
    n_boot: int,
    level: float,
) -> tuple[list[dict], Path | None]:
    """One variant and run at one checkpoint: its table rows, one per k, and its member file
    (None when the member could not predict). `sub` is already shuffled for the placebo."""
    name = member_name(variant, run, checkpoint)
    base = {
        "variant": variant.name,
        "form": variant.form,
        "max_depth": int(variant.max_depth),
        "learning_rate": float(variant.learning_rate),
        "run": run,
        "checkpoint": int(checkpoint),
        "member": name,
        # v2: a column NaN on every row here, not by design, is a missing input (record's notes)
        "missing_inputs": (
            "; ".join(
                c
                for c in features
                if sub[c].isna().all() and c not in nan_by_design(int(checkpoint))
            )
            if variant.version > 1
            else ""
        ),
    }
    try:
        preds, at, notes = _member(sub, features, days, folds, variant, spec, name)
    except Exception as exc:  # a member that cannot predict is failed at every k; the run goes on
        failed = base | mining._NO_BET | {"log_loss_gain": math.nan, "n_races": 0}
        reason = f"{type(exc).__name__}: {exc}"
        return [
            failed | {"k": float(k), "status": "failed", "error": reason, "folds": ""}
            for k in spec.k_grid
        ], None
    path = mining._write_member(preds[list(EXPORT)], members_dir / f"{name}.parquet")
    picked = sub.iloc[at]
    rows = pd.DataFrame(
        {
            "race_id": preds["race_id"].to_numpy(),
            "horse_id": preds["horse_id"].to_numpy(),
            "meeting_id": picked["meeting_id"].to_numpy(),
            "p": preds["p"].to_numpy(dtype=float),
            "won": picked["won"].to_numpy(dtype=bool),
            "ln_q_final": picked["ln_q_final"].to_numpy(dtype=float),
            "ln_q_proj": picked["ln_q_proj"].to_numpy(dtype=float),
            "win_dividend": picked["win_dividend"].to_numpy(dtype=float),
            mining.STARTER: mining.starters(picked),
        }
    )
    scored = base | {"n_races": int(rows["race_id"].nunique()), "folds": "; ".join(notes)}
    try:
        gain = mining._gain(rows)
    except Exception:  # a diagnostic: NaN when the final price cannot score the races
        gain = math.nan
    out = []
    for k in spec.k_grid:
        row = scored | {"k": float(k), "log_loss_gain": gain}
        try:
            row |= mining._settle(rows, float(k), n_boot=n_boot, level=level, seed=spec.seed)
            row |= {"status": "scored", "error": ""}
        except Exception as exc:  # a k that cannot be settled is a failed record
            row |= dict(mining._NO_BET)
            row |= {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        out.append(row)
    return out, path


# --------------------------------------------------------------------------- records, report


def _variant_id(row) -> str:
    return f"{row.variant}|{row.run}@T-{int(row.checkpoint)}|k{float(row.k)!r}"


def _records(
    table: pd.DataFrame, spec: GbmSpec, *, spec_hash: str, sha: str, level: float, n_boot: int
):
    searched = len(variants(spec)) * len(spec.checkpoints) * len(spec.k_grid)
    for row in table.itertuples(index=False):
        cp = int(row.checkpoint)
        params = {
            "form": str(row.form),
            "max_depth": int(row.max_depth),
            "learning_rate": float(row.learning_rate),
            "max_iter": int(spec.max_iter),
            "run": str(row.run),
            "checkpoint": cp,
            "k": float(row.k),
            "member": str(row.member),
            "selection": f"predicted_final@T-{cp}",
            "pool": mining.POOL,
            "stake_yen": int(mining.STAKE),
            "ci_level": level,
            "n_boot": int(n_boot),
            "variants_searched": searched,
            "spec_hash": spec_hash,
        }
        if row.run == "placebo":
            params["shuffle_seed"] = int(spec.seed)
        if isinstance(spec, GbmSpecV2):
            params["variant"] = str(row.variant)
        metrics: list[FoldMetric] = []
        notes = {"folds": str(row.folds)} if row.folds else {}
        if row.status == "failed":
            notes["error"] = str(row.error)
        if row.missing_inputs:
            notes["missing_inputs"] = str(row.missing_inputs)
        if row.status == "scored":
            n_bets, n_races = int(row.n_bets), int(row.n_races)
            if math.isfinite(row.log_loss_gain):
                metrics.append(
                    FoldMetric(FOLD, "log_loss_gain", float(row.log_loss_gain), None, None, n_races)
                )
            metrics.append(FoldMetric(FOLD, "n_bets", float(n_bets), None, None, n_bets))
            if n_bets > 0:
                metrics += [
                    FoldMetric(
                        FOLD,
                        "return_per_100",
                        float(row.return_per_100),
                        float(row.ci_lo),
                        float(row.ci_hi),
                        n_bets,
                    ),
                    FoldMetric(FOLD, "n_meetings", float(row.n_meetings), None, None, n_bets),
                    mining.refund_metric(FOLD, row),
                ]
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant=_variant_id(row),
            ticket=spec.ticket,
            git_sha=sha,
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=SOURCES,
            fold_scheme=f"walk_forward:after-{spec.scored_after.isoformat()}",
            components={"harness": "research/ensemble_gbm.py", "model": "HistGradientBoosting"},
            params=params,
            metrics=tuple(metrics),
            status=str(row.status),
            notes=notes or None,
        )


def _report(spec: GbmSpec, table: pd.DataFrame, folds: list[mining._Fold], ids) -> str:
    fmt = mining._fmt
    lines = [
        f"# Gradient-boosting members: {spec.family_id} (#{spec.ticket})",
        "",
        *(f"- {key}: {text}" for key, text in METHOD.items()),
        f"- placebo: {PLACEBO}, seed {spec.seed}",
        f"- features ({len(spec.features)}): {', '.join(spec.features)}",
        f"- grid: forms {', '.join(spec.forms)}; max_depth "
        f"{', '.join(str(d) for d in spec.max_depths)}; learning_rate "
        f"{', '.join(f'{r:g}' for r in spec.learning_rates)}; max_iter {spec.max_iter}",
        f"- bets: {mining.BETS}; k grid {', '.join(f'{float(k):g}' for k in spec.k_grid)}",
        f"- scored folds: {', '.join(f'{f.name} (trained to {f.train_end})' for f in folds)}",
        f"- registry runs: {len(ids)}, failed {int((table['status'] == 'failed').sum())}",
        "",
        "| member | k | status | bets | refunds | return per ¥100 | lo | hi | LL gain |",
        "|" + "---|" * 9,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.member} | {float(r.k):g} | {r.status} | {int(r.n_bets)} | {int(r.n_refunds)} | "
            f"{fmt(r.return_per_100)} | {fmt(r.ci_lo)} | {fmt(r.ci_hi)} | {fmt(r.log_loss_gain)} |"
        )
    members = table.drop_duplicates(["member"])
    lines += ["", "## Members", ""]
    lines += [
        f"- {r.member}: {r.folds or '-'}"
        + (f"; {r.error}" if r.status == "failed" else "")
        + (f"; missing inputs: {r.missing_inputs}" if r.missing_inputs else "")
        for r in members.itertuples(index=False)
    ]
    if isinstance(spec, GbmSpecV2):
        lines += ["", "## Packs (with, without)", ""]
        lines += [
            f"- {pack}: " + ", ".join(f"{a} vs {b}" for a, b in body["pairs"])
            for pack, body in _pack_pairs(spec).items()
        ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the run


def run(
    frame: pd.DataFrame,
    spec: GbmSpec,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
) -> GbmRun:
    """Every variant of `spec` on `frame` (see the module docstring)."""
    out_dir = Path(out_dir)
    _refuse(frame, spec, out_dir, n_boot)
    body = family_spec(spec)
    registry.freeze_family(spec.family_id, body)
    spec_hash = _spec_hash(body)
    members_dir = paths.data_dir() / "features" / COUNTRY / "members"
    level = _ci_level()

    days = mining._row_days(frame["race_date"])
    folds = _scored_folds(days, spec.scored_after)
    features = list(spec.features)
    columns = list(dict.fromkeys((*REQUIRED, *features)))
    rows: list[dict] = []
    members: dict[str, Path] = {}
    for cp in spec.checkpoints:
        at = frame["checkpoint"].to_numpy() == cp
        real = frame.loc[at, columns].reset_index(drop=True)
        for run_name in RUNS:
            if run_name == "placebo":
                sub = shuffle_within_race(real, features, seed=spec.seed)
            else:
                sub = real
            for variant in variants(spec):
                made, path = _member_rows(
                    sub,
                    days[at],
                    list(variant.features) if variant.features else features,
                    folds,
                    spec,
                    variant,
                    run_name,
                    cp,
                    members_dir=members_dir,
                    n_boot=n_boot,
                    level=level,
                )
                rows += made
                if path is not None:
                    members[member_name(variant, run_name, cp)] = path
            del sub
        del real
    order = ["variant", "form", "max_depth", "learning_rate", "run", "checkpoint", "k", "member"]
    order += ["n_bets", "n_refunds", "return_per_100", "ci_lo", "ci_hi", "log_loss_gain"]
    order += ["n_meetings", "n_races", "status", "error", "folds", "missing_inputs"]
    table = pd.DataFrame(rows, columns=order)

    records = list(
        _records(table, spec, spec_hash=spec_hash, sha=mining._commit(), level=level, n_boot=n_boot)
    )
    ids = mining._append_all(registry, records)
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, table, folds, ids),
        sources=SOURCES,
    )
    return GbmRun(table=table, members=members, report=report)


# --------------------------------------------------------------------------- the joined frame

KEY = ["race_id", "horse_id", "checkpoint"]
_SHARED = (
    "race_date",
    "meeting_id",
    "won",
    "ln_q_final",
    "ln_q_proj",
    "win_dividend",
    ERA,
    mining.STARTER,
)


def _side(frame: pd.DataFrame, features: tuple[str, ...], name: str) -> pd.DataFrame:
    """One family's frame with plain keys (str, str, int64), race_date a day (datetime64), won
    and era_pre_reform bool; ValueError for a missing column or value or a repeated key."""
    missing = [c for c in (*REQUIRED, *features) if c not in frame.columns]
    if missing:
        raise ValueError(f"the {name} frame lacks the columns {missing}")
    out = frame.loc[:, list(dict.fromkeys((*REQUIRED, *features)))].reset_index(drop=True)
    plain = ("race_id", "horse_id", "checkpoint", "race_date", "meeting_id", "won", ERA)
    for column in (*plain, mining.STARTER):
        if out[column].isna().any():
            raise ValueError(f"the {name} frame has missing {column} values")
    out = out.assign(
        race_id=out["race_id"].astype(str),
        horse_id=out["horse_id"].astype(str),
        checkpoint=out["checkpoint"].astype("int64"),
        race_date=mining._row_days(out["race_date"]).astype("datetime64[ns]"),
        meeting_id=out["meeting_id"].astype(str),
        won=out["won"].astype(bool),
        **{ERA: out[ERA].astype(bool), mining.STARTER: out[mining.STARTER].astype(bool)},
    )
    if out.duplicated(KEY).any():
        raise ValueError(f"the {name} frame repeats a (race_id, horse_id, checkpoint)")
    return out


def _meeting_map(flow: pd.DataFrame, form: pd.DataFrame) -> dict[str, str]:
    """Each flow meeting id to the form meeting id of the races both frames carry; ValueError
    when that would split or merge a meeting."""
    shared = np.intersect1d(flow["race_id"].unique(), form["race_id"].unique())
    pairs = (
        flow.loc[flow["race_id"].isin(shared), ["race_id", "meeting_id"]]
        .drop_duplicates()
        .merge(
            form.loc[form["race_id"].isin(shared), ["race_id", "meeting_id"]].drop_duplicates(),
            on="race_id",
            suffixes=("_flow", "_form"),
        )[["meeting_id_flow", "meeting_id_form"]]
        .drop_duplicates()
    )
    if pairs["meeting_id_flow"].duplicated().any() or pairs["meeting_id_form"].duplicated().any():
        raise ValueError("the two frames group the shared races into different meetings")
    return dict(zip(pairs["meeting_id_flow"], pairs["meeting_id_form"], strict=True))


def _join(flow: pd.DataFrame, form: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """`joined_frame` and its counts (rows on both sides, flow only, form only; flow meetings
    without a shared race, which keep their own id)."""
    flow_features, form_features = tuple(money_flow.FEATURE_COLUMNS), tuple(market_form.FEATURES)
    if set(flow_features) & set(form_features) or set(feature_union()) & set(REQUIRED):
        raise ValueError("the two families' features overlap each other or the frame's columns")
    flow = _side(flow, flow_features, "flow")
    form = _side(form, form_features, "form")
    days = np.unique(np.concatenate([flow["race_date"].unique(), form["race_date"].unique()]))
    held = [d for d in (pd.Timestamp(v).date() for v in days) if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frames (first {held[0]}): refused")
    mapping = _meeting_map(flow, form)
    mapped = flow["meeting_id"].map(mapping)
    unmapped = int(flow.loc[mapped.isna(), "meeting_id"].nunique())
    flow = flow.assign(meeting_id=mapped.where(mapped.notna(), flow["meeting_id"]).astype(str))

    merged = flow.merge(
        form,
        on=KEY,
        how="outer",
        suffixes=("_flow", "_form"),
        indicator="_side",
        validate="one_to_one",
    )
    side = merged.pop("_side").astype(str).to_numpy()
    both, has_form = side == "both", side != "left_only"
    for fact in ("won", "race_date"):
        a, b = merged[f"{fact}_flow"].to_numpy()[both], merged[f"{fact}_form"].to_numpy()[both]
        if (a != b).any():
            raise ValueError(f"the two frames disagree on {fact} for {int((a != b).sum())} rows")
    columns = {}
    for name in _SHARED:
        from_form, from_flow = merged.pop(f"{name}_form"), merged.pop(f"{name}_flow")
        columns[name] = from_form.where(has_form, from_flow)
    out = merged.assign(
        race_date=pd.to_datetime(columns["race_date"]),
        meeting_id=columns["meeting_id"].astype(str),
        won=columns["won"].astype(bool),
        ln_q_final=columns["ln_q_final"].astype("float64"),
        ln_q_proj=columns["ln_q_proj"].astype("float64"),
        win_dividend=columns["win_dividend"].astype("float64"),
        **{ERA: columns[ERA].astype(bool), mining.STARTER: columns[mining.STARTER].astype(bool)},
    )
    out = out.loc[:, [*REQUIRED, *feature_union()]]
    out = out.sort_values(KEY, kind="stable").reset_index(drop=True)
    counts = {
        "rows": len(out),
        "rows_both": int(both.sum()),
        "rows_flow_only": int((side == "left_only").sum()),
        "rows_form_only": int((side == "right_only").sum()),
        "flow_meetings_without_shared_race": unmapped,
    }
    return out, counts


def joined_frame(flow: pd.DataFrame, form: pd.DataFrame) -> pd.DataFrame:
    """The run's input from the board-flow and market-form frames (module docstring)."""
    return _join(flow, form)[0]


def real_joined_frame(*, end: date, rebuild: bool = False, echo=print) -> tuple[pd.DataFrame, dict]:
    """The joined frame of the real flow and form frames from FRAME_START to `end` (FRAME), and
    its counts."""
    from horsetrack.countries.japan.frame.spec import FRAME_START

    def within(frame: pd.DataFrame) -> pd.DataFrame:
        days = mining._row_days(frame["race_date"])
        keep = (days >= np.datetime64(FRAME_START, "D")) & (days <= np.datetime64(end, "D"))
        return frame.loc[keep].reset_index(drop=True)

    flow = money_flow.real_frame(
        money_flow._years(FRAME_START.year, end.year), nowcasts=money_flow._nowcasts(), echo=echo
    )
    flow = within(flow)
    form, form_counts = market_form_run.load_frame(end=end, rebuild=rebuild)
    form = within(form)
    echo(f"flow {len(flow)} rows, form {len(form)} rows")
    frame, counts = _join(flow, form)
    return frame, counts | {"form_frame": form_counts}


_CAPTURE_COLUMNS = (
    "race_id",
    "horse_no",
    "stamp_utc",
    "horse_id",
    "min_to_post",
    "win_odds",
    "place_lo",
    "scratched",
    "win_pool_yen",
    "place_pool_yen",
    "quinella_pool_yen",
    "bracket_pool_yen",
)
_BOARD_COLUMNS = tuple(f"board_t{k}_win_odds" for k in money_flow.CHECKPOINTS)


def _v2_year(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    """One year's v2 capture and board columns, keyed (race_id, horse_id, checkpoint)."""
    from horsetrack.countries.japan.frame.blocks.captures import load_captures
    from horsetrack.countries.japan.frame.load import load_frame

    rows = load_frame([year], columns=list(_BOARD_COLUMNS))
    rows = rows.loc[rows["horse_no"].notna() & rows["horse_id"].notna()].reset_index(drop=True)
    spine = rule_features._plain(rows)
    boards = pd.concat(
        [
            pd.DataFrame(
                {
                    "race_id": spine["race_id"],
                    "horse_id": spine["horse_id"],
                    "horse_no": spine["horse_no"].astype("int64"),
                    "checkpoint": np.int64(k),
                    "win_odds": pd.to_numeric(spine[f"board_t{k}_win_odds"]).astype("float64"),
                }
            )
            for k in money_flow.CHECKPOINTS
        ],
        ignore_index=True,
    )
    proj = frame.loc[:, KEY + ["ln_q_proj"]]
    boards = boards.merge(proj, on=KEY, how="inner", validate="one_to_one")
    captures = load_captures([year], columns=list(dict.fromkeys(_CAPTURE_COLUMNS)))
    races_read = set(frame["race_id"])  # development races of the run only (no holdout day)
    captures = captures.loc[
        captures["horse_id"].notna() & captures["race_id"].astype(str).isin(races_read)
    ].reset_index(drop=True)
    races = spine[["race_id", "post_utc", "race_no"]]
    parts = []
    for k in money_flow.CHECKPOINTS:
        made = rule_features.rule_indicators(boards, checkpoint=k, captures=captures)
        for more in (
            rule_features.trajectory_features(captures, checkpoint=k),
            rule_features.sales_features(captures, checkpoint=k),
            rule_features.timing_features(captures, checkpoint=k, races=races),
        ):
            made = made.merge(more.drop(columns=["horse_no"]), on=KEY, how="left")
        parts.append(made.drop(columns=["horse_no"]))
    out = pd.concat(parts, ignore_index=True)
    # the move from T-11 to T-6, observed on the boards and projected, on the T-6 rows only
    q = rule_features._plain(boards)
    odds = q["win_odds"].to_numpy(dtype=float)
    q = q.assign(ln_q=money_flow._ln_normalised(odds, [q["race_id"], q["checkpoint"]]))
    wide = q.pivot_table(
        index=["race_id", "horse_id"], columns="checkpoint", values=["ln_q", "ln_q_proj"]
    )
    moves = (
        pd.DataFrame(
            {
                "move_observed": wide[("ln_q", 6)] - wide[("ln_q", 11)],
                "move_projected": wide[("ln_q_proj", 6)] - wide[("ln_q_proj", 11)],
            }
        )
        .reset_index()
        .assign(checkpoint=np.int64(6))
    )
    out = out.astype({"race_id": object, "horse_id": object})
    return out.merge(moves.astype({"race_id": object, "horse_id": object}), on=KEY, how="left")


def real_v2_frame(*, end: date, rebuild: bool = False, echo=print) -> tuple[pd.DataFrame, dict]:
    """v1's joined frame with every v2 column (FRAME_V2): rule_features' columns and the board
    moves a year at a time; a column the build has no input for is NaN, named in the counts."""
    frame, counts = real_joined_frame(end=end, rebuild=rebuild, echo=echo)
    frame = frame.astype({"race_id": object, "horse_id": object})
    years = sorted(int(y) for y in pd.to_datetime(frame["race_date"]).dt.year.unique())
    extra = []
    for year in years:
        part = _v2_year(frame, year)
        echo(f"{year}: {len(part)} v2 rows")
        extra.append(part)
    added = pd.concat(extra, ignore_index=True) if extra else pd.DataFrame(columns=KEY)
    built = [c for c in added.columns if c not in KEY]
    added = added.astype(dict.fromkeys(built, "float32"))
    frame = frame.merge(added, on=KEY, how="left", validate="one_to_one")
    features = v2_spec().features
    missing = [c for c in features if c not in frame.columns]
    frame = frame.assign(**{c: np.float32(np.nan) for c in missing})
    empty = [c for c in features if frame[c].isna().all()]
    return frame, counts | {"v2_rows": len(added), "v2_inputs_missing": missing, "v2_empty": empty}


# --------------------------------------------------------------------------- the command


def _out_dir() -> Path:
    return paths.reports_dir() / "mining"


def _failed(
    registry: Registry, stage: str, error: str, *, family: str = FAMILY, ticket: int = TICKET
) -> None:
    """One failed record on `family` for a run that failed outside `run`'s own records."""
    record = RunRecord(
        hypothesis_id=f"P{ticket}",
        family_id=family,
        variant=f"run:{stage}",
        ticket=ticket,
        git_sha=mining._commit(),
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=SOURCES,
        fold_scheme="none",
        components={"harness": "research/ensemble_gbm.py"},
        params={"stage": stage},
        metrics=(),
        status="failed",
        notes={"error": error},
    )
    try:
        registry.append(record)
    except RecordRefused:  # the same failure at the same commit is already recorded
        pass


def _frame_report(counts: dict, *, family: str = FAMILY, ticket: int = TICKET) -> str:
    frame = FRAME_V2 if family == FAMILY_V2 else FRAME
    lines = [f"# Joined frame: {family} (#{ticket})", "", f"- frame: {frame}", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(counts.items())]
    return "\n".join(lines) + "\n"


ensemble_gbm_app = typer.Typer(
    no_args_is_help=True, help="#813: gradient-boosting all-feature members (#1025: --v2)."
)
_V2_HELP = "#1025's v2 family (the rule findings, the late path and the owner's packs)."


def _spec(v2: bool) -> GbmSpec:
    return v2_spec() if v2 else GbmSpec(features=feature_union())


def _unbuilt_refusal(frame: pd.DataFrame) -> str | None:
    """Why v2 must not freeze or run on `frame`: the pack columns it leaves unbuilt (#1125 wires
    the price ratios, the unexpected move, d-hat and the race-type codes), else None."""
    unbuilt = unbuilt_columns(frame)
    if not unbuilt:
        return None
    return (
        f"{FAMILY_V2}'s pack inputs are not built (NaN on every row at a checkpoint, not by "
        f"design; #1125): {', '.join(unbuilt)}"
    )


@ensemble_gbm_app.command("freeze")
def freeze_command(
    v2: bool = typer.Option(False, "--v2", help=_V2_HELP),
    end: str = typer.Option("", help="--v2: the build's last race day (YYYY-MM-DD); default today"),
    rebuild: bool = typer.Option(False, help="--v2: rebuild the cached market-form frame."),
) -> None:
    """Freeze the family's spec (irreversible; again is a no-op). Fits nothing; v2 first builds
    its frame and refuses while a pack column is unbuilt."""
    spec = _spec(v2)
    if v2:
        last = date.fromisoformat(end) if end else date.today()
        frame, _ = real_v2_frame(end=last, rebuild=rebuild, echo=typer.echo)
        if (refusal := _unbuilt_refusal(frame)) is not None:
            typer.echo(f"refused: {refusal}", err=True)
            raise typer.Exit(1)
    try:
        spec_hash = default_registry(COUNTRY).freeze_family(spec.family_id, family_spec(spec))
    except FamilyAlreadyFrozen as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {spec.family_id} {spec_hash}")


@ensemble_gbm_app.command("run")
def run_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates."),
    rebuild: bool = typer.Option(False, help="Rebuild the cached market-form frame."),
    v2: bool = typer.Option(False, "--v2", help=_V2_HELP),
) -> None:
    """Build the joined frame (v2: with the rule, late-path and pack columns), run every variant
    (members, registry records, private report) and write the committed registry summary of the
    family."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    spec = _spec(v2)
    family, ticket = spec.family_id, int(spec.ticket)
    registry = default_registry(COUNTRY)
    out_dir = _out_dir()
    stage = "frame"
    try:
        last = date.fromisoformat(end) if end else date.today()
        build = real_v2_frame if v2 else real_joined_frame
        frame, counts = build(end=last, rebuild=rebuild, echo=typer.echo)
        report = _frame_report(counts, family=family, ticket=ticket)
        write_report(out_dir / f"{family}-frame.md", report, sources=SOURCES)
        refusal = _unbuilt_refusal(frame) if v2 else None
        if refusal is not None:
            _failed(registry, "inputs", refusal, family=family, ticket=ticket)
            typer.echo(f"refused: {refusal}", err=True)
            raise typer.Exit(1)
        stage = "run"
        result = run(frame, spec, registry=registry, out_dir=out_dir, n_boot=n_boot)
    except (FamilyAlreadyFrozen, LicensedOutputInRepo) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    except typer.Exit:  # the unbuilt-input refusal, already recorded
        raise
    except Exception as exc:
        _failed(registry, stage, f"{type(exc).__name__}: {exc}", family=family, ticket=ticket)
        raise
    write_committed_summary(registry, families=(family,))
    table = result.table
    out = {
        "records": len(table),
        "failed": int((table["status"] == "failed").sum()),
        "members": {name: str(path) for name, path in result.members.items()},
        "report": str(result.report),
    }
    typer.echo(json.dumps(out, indent=2, sort_keys=True))
