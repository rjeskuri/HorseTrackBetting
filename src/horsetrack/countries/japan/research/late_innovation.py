"""Separate the forecastable late move from winner information at T-6 (#1070, Astra's test 3;
epic #1022's shared protocol of #1068-#1073). The family `japan-late-innovation-v1`.

Astra: predicting where the crowd will move does not establish that the eventual price is wrong.
The hypothesis: a predictable late price move and residual winner information are different
signals, and separating them improves the stack's T-6 view or its bets. The null, the starting
point: neither #1050's forecast of the remaining move nor the unexpected part of the earlier move
adds winner information beyond the final price.

The rows are long, one per race x horse x checkpoint (T-11 the watch, T-6 the decision) with the
frozen incumbent's out-of-fold stack p (#1045's flat member `stack_c4_v2_flat_r100q0-t<k>`),
ln_q_proj (at T-6 #1050's out-of-fold `ln_q_proj_t6v1`, at T-11 #794's fold nowcast), the Win
board's win_odds, final_odds, member_fold, won, win_dividend, starter and the auxiliary forecast's
feature columns. `innovation_table` gives one row per runner on both boards: ln_q_board6 (the
normalised T-6 board), ln_q_proj6, d_hat = ln_q_proj6 - ln_q_board6 (#1050's forecast of the
remaining move), observed (the T-11 -> T-6 board move), r6 = ln p6 - ln_q_proj6 and the realised
remaining move d = ln_q_final - ln_q_board6, a training target and a scoring column only: no stage
or forecast reads d, ln_q_final or final_odds (`decision_columns`).

The unexpected move is observed less its forecast: the T-11 board shifted by a linear index of the
features (read on the T-11 row, a missing value at the training mean) and renormalised over the
race, the index fitted within race (race-demeaned least squares) on earlier folds' runners only,
on race days at most the fold's start less the protocol's embargo (`config/folds.yaml`). Inside an
outer split (`cross_fit_unexpected`) each training fold's rows are forecast from the folds before
it, so no forecast reads its own race, the outer test fold or a later one; the first fold has none.

The stage (`fit_stage`, `models.meta.fit_meta`'s offset form) is a conditional logit with
ln_q_proj6 the offset and r6 (the incumbent), plus (a) d_hat, (b) the unexpected move or (c) both
(`ADDITIONS`), fitted per stack fold on the earlier folds' complete rows (`oof_stage`); every stage
trains and predicts on the same rows, so an addition differs from the incumbent only by its terms.
Beside them: each addition's placebo (its column(s) permuted within race, seeded per race), one
nested selector (per fold the addition with the best earlier-folds winner information), one
combined C4 (both additions and the forecast part of the earlier move, `expected`) and the owner's
era and recency variants (2026-12-01; `ERA_VARIANTS`) against the same design without them.

Scoring: winner information beyond the final price (`winner_information`, the per-race log-loss
gain of p at ln q_final, meeting-bootstrap bounds) and the settled return of Win bets at
p_stage / q_proj6 >= the stage's walk-forward k, capped at the ¥30,000 race day. Forecast accuracy
(d_hat against d, the move forecast against the observed move, each beside the no-move forecast)
is a separate metric. `run` refuses (`FamilyNotFrozen`) before it reads the rows unless the family
is frozen with exactly `family_spec(spec)`; drops every holdout day's rows (the holdout is never
opened); appends one licensed record per variant (a variant it cannot score a failed one) and
writes the private report through `write_report`. `horsetrack japan late-innovation freeze|run`.
Nothing here places or sizes a bet.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import ensemble, mining
from horsetrack.countries.japan.research import market_form as mf
from horsetrack.countries.japan.research import move_interaction as mi
from horsetrack.countries.japan.research import watch_confirm as wc

COUNTRY = "japan"
TICKET = 1070
FAMILY = "japan-late-innovation-v1"
ADDITIONS = ("d_hat", "unexpected", "both")
TERMS = {
    "incumbent": ("r6",),
    "d_hat": ("r6", "d_hat"),
    "unexpected": ("r6", "unexpected"),
    "both": ("r6", "d_hat", "unexpected"),
    "c4": ("r6", "d_hat", "unexpected", "expected"),
}
STAGE_COLUMNS = ("r6", "d_hat", "unexpected", "expected")  # every stage's rows have all four
TARGETS = {"d_hat": ("d",), "unexpected": ("observed",), "both": ("d", "observed")}
ERA_VARIANTS = ("era_term", "recency", "effect_x_year")
WATCH, CONFIRM = wc.WATCH, wc.CONFIRM
CHECKPOINTS = (WATCH, CONFIRM)
STAGE_RIDGE = mi.STAGE_RIDGE
HALF_LIVES = mi.HALF_LIVES
REFORM_TERM = mi.REFORM_TERM
INCUMBENT = mi.INCUMBENT
NOWCAST = "hgb-d5-lr0.1"  # #1050's best variant, its `ln_q_proj_t6v1` export
FEATURES = ("ln_q_proj11", *mf.FEATURES)  # the move forecast's, read on the T-11 row
REALISED = ("d", "ln_q_final", "final_odds")  # targets and scoring columns, never inputs
CORE = (
    "race_id",
    "horse_id",
    "meeting_id",
    "race_date",
    "checkpoint",
    "p",
    "ln_q_proj",
    "win_odds",
    "final_odds",
    "member_fold",
    "won",
    "win_dividend",
    mining.STARTER,
    *day_cap.SPINE,
)
STAKE, POOL, FOLD = wc.STAKE, wc.POOL, wc.FOLD
FOLD_SCHEME = "walk_forward:stack-folds"
SELECTION = f"predicted_final@T-{CONFIRM}"
EXPLORED = 0  # nothing of this family was read before the freeze
ROLE_KIND = {
    "addition": "rule",
    "selector": "rule",
    "c4": "rule",
    "era": "rule",
    "placebo": "comparator",
    "incumbent": "comparator",
}
HYPOTHESIS = (
    "a predictable late price move and residual winner information are different signals: "
    "#1050's forecast d_hat of the remaining T-6 -> final move, the unexpected part of the "
    "T-11 -> T-6 move, or both, added to the incumbent stage (ln q_proj6 offset + r6) improve its "
    "out-of-fold winner information beyond the final price or its settled return; the null, the "
    "starting point: neither adds anything, forecasting the crowd's move is not knowing the winner"
)
EVIDENCE_AGAINST = (
    "each addition's out-of-fold log-loss gain at ln q_final and return per 100 yen over the "
    "incumbent on the same races, with an interval narrow enough to exclude a useful gain, and no "
    "better than its placebo; a wide interval is unresolved"
)

FamilyNotFrozen = wc.FamilyNotFrozen


# --------------------------------------------------------------------------- the spec


@dataclass(frozen=True, kw_only=True)
class LateSpec:
    """The family's pre-registered choices."""

    family_id: str = FAMILY
    ticket: int = TICKET
    additions: tuple[str, ...] = ADDITIONS
    features: tuple[str, ...] = FEATURES
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    n_boot: int = 1000
    seed: int = TICKET
    ridge: float = STAGE_RIDGE
    half_lives: tuple[float, ...] = HALF_LIVES
    embargo_days: int = field(default_factory=mi._embargo_days)
    incumbent: str = INCUMBENT
    nowcast: str = NOWCAST
    sources: tuple[str, ...] = ("jravan", "jrdb")

    def __post_init__(self) -> None:
        additions = tuple(str(a) for a in self.additions)
        if (
            not additions
            or len(set(additions)) != len(additions)
            or set(additions) - set(ADDITIONS)
        ):
            raise ValueError(f"additions must be distinct, at least one, of {ADDITIONS}")
        object.__setattr__(self, "additions", tuple(a for a in ADDITIONS if a in additions))
        features = tuple(str(f) for f in self.features)
        if not features or len(set(features)) != len(features):
            raise ValueError(f"features must be distinct column names, at least one: {features}")
        if set(features) & {*REALISED, *STAGE_COLUMNS, "observed", "ln_q_board6"}:
            raise ValueError(f"a feature names a realised or derived column: {features}")
        object.__setattr__(self, "features", features)
        for name in ("k_grid", "half_lives"):
            values = tuple(float(v) for v in getattr(self, name))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be distinct numbers, at least one: {values}")
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f"{name} must be finite and positive: {values}")
            object.__setattr__(self, name, values)
        for name in ("n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        embargo = self.embargo_days
        if isinstance(embargo, bool) or not isinstance(embargo, int) or embargo < 0:
            raise ValueError(f"embargo_days must be a non-negative integer, got {embargo!r}")
        if not math.isfinite(float(self.ridge)) or float(self.ridge) < 0:
            raise ValueError("ridge must be finite and non-negative")
        object.__setattr__(self, "sources", tuple(str(s) for s in self.sources))


def late_spec(**overrides) -> LateSpec:
    """The family's default spec; `overrides` replace its fields."""
    return LateSpec(**overrides)


def counted_variants(spec: LateSpec) -> int:
    """The protocol's count: N additions, N placebos, the incumbent, one nested selector and one
    combined C4 (the era variants counted apart)."""
    return 2 * len(spec.additions) + 3


def _era_base(spec: LateSpec) -> str:
    """The addition the era variants extend: both, else the last addition of the spec."""
    return spec.additions[-1]


def decision_columns(spec: LateSpec) -> tuple[str, ...]:
    """Every table column a stage or the auxiliary forecast may read at T-6."""
    board = ("ln_q_board11", "ln_q_board6", "ln_q_proj11", "ln_q_proj6", "observed", "expected")
    return tuple(dict.fromkeys((*board, "d_hat", "r6", "unexpected", *spec.features)))


def family_spec(spec: LateSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    counted = counted_variants(spec)
    base = _era_base(spec)
    level = mining._ci_level()
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "evidence_against": EVIDENCE_AGAINST,
        "incumbent": {
            "member": f"features/japan/members/{spec.incumbent}-t<k>.parquet (flat only, #1065)",
            "projection": f"features/japan/nowcast_t6/{spec.nowcast}.parquet ln_q_proj_t6v1 "
            "(#1050, out of fold): ln_q_proj6, the offset of every stage",
            "stage": "conditional logit, offset ln q_proj6 (coefficient 1) + b_r r6",
        },
        "columns": {
            "ln_q_board6": "ln of 1/win_odds at T-6 normalised over the race's priced runners",
            "d_hat": "ln_q_proj6 - ln_q_board6, #1050's forecast of the remaining move",
            "observed": "ln_q_board6 - ln_q_board11, the T-11 -> T-6 board move",
            "r6": "ln p6 - ln_q_proj6, the incumbent's T-6 view",
            "d": "ln_q_final - ln_q_board6, the realised remaining move: a target and a scoring "
            "column only, never a decision-time input",
        },
        "decision_columns": list(decision_columns(spec)),
        "unexpected": "observed less its forecast: ln_q_board11 + x'b renormalised over the race, "
        "less ln_q_board11; b by race-demeaned least squares on the features (read on the T-11 "
        "row, a missing value at the training mean) over earlier folds' runners on race days at "
        "most the fold's start less the embargo; inside an outer split each training fold from "
        "the folds before it (cross-fitted, never its own race); none in the first fold",
        "expected": "observed - unexpected, the forecast part of the earlier move (C4 only)",
        "features": list(spec.features),
        "embargo_days": spec.embargo_days,
        "additions": list(spec.additions),
        "terms": {a: list(TERMS[a]) for a in ("incumbent", *spec.additions, "c4")},
        "stage": f"models.meta.fit_meta, form offset, ridge {spec.ridge:g} on every term, per "
        "stack fold on the earlier folds' starters of the complete races (every stage column "
        "finite, the same rows for every stage); p_stage over the field, NaN in the first fold",
        "placebo": "per addition, the addition's column(s) permuted among the race's runners "
        "(one permutation per race from seed and race_id), then the same stage",
        "selector": "per stack fold the addition with the best winner information over its "
        "earlier folds' common races (the first on a tie); its p in that fold",
        "c4": "the combined stage: r6 + d_hat + unexpected + expected",
        "era_variants": {
            "base": f"addition|{base}",
            "era_term": "the base + ln_q_proj6 x post_reform (race_date >= "
            f"{mi.REFORM.isoformat()}) + ln_q_proj6 x year (seasons since the reform); a fold "
            "whose training rows lie on one side of the reform drops post_reform",
            "recency": "the base with each training race weighted 0.5 ** (age / h), h of "
            "half_lives picked per fold by the earlier folds' out-of-fold log-likelihood per race",
            "effect_x_year": "the base + each added term x year",
            "pairing": "each against its base on the races both predict",
        },
        "scoring": {
            "winner_information": "per race ln(p_w / sum p) - ln q_final_w over the starters "
            "(q_final renormalised over them), its mean and meeting-bootstrap bounds",
            "forecast_accuracy": "per addition, apart from winner information: RMSE of d_hat "
            "against d (every development runner with both finite) and of the move forecast "
            "against the observed move (every runner with a forecast), each beside the no-move "
            "forecast's RMSE on the same runners",
            "bets": f"Win {int(STAKE)} yen at p_stage / q_proj6 >= k, k each stage's walk-forward "
            "pick (k_grid, n_min, mean) over its earlier folds, settled at win_dividend, a runner "
            "scratched after T-6 refunded",
            "day_cap": f"betting.day_cap.cap_bets at {day_cap.CAP_YEN} yen per race day, decided "
            "at post - 6, a race's tickets by the higher ratio",
            "common_races": "the races every addition, the incumbent and C4 predict; every "
            "counted variant is scored there (a placebo or the selector without a p abstains), an "
            "era variant on the common races it predicts",
            "pairings": "variant less against on the races both predict: the winner information "
            "(meeting bootstrap) and the return per 100 yen (member_filter.paired_gain): each "
            "addition, the selector and C4 against the incumbent, each addition against its "
            "placebo, each era variant against its base",
        },
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "ridge": spec.ridge,
        "half_lives": list(spec.half_lives),
        "bootstrap": {
            "unit": "meeting",
            "level": level,
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "report": "private, write_report: counts, forecast accuracy, every variant, pairings, "
        "the stages' coefficients per fold, the picks, winner information by year",
        "variants": {
            "counted": counted,
            "counted_rule": "2N + 3: the N additions, their N placebos, the incumbent, the "
            "selector, C4",
            "era": len(ERA_VARIANTS),
            "run": counted + len(ERA_VARIANTS),
            "exploratory": EXPLORED,
        },
        "selection": SELECTION,
        "holdout": "is_holdout_day days are dropped before any read; LockedHoldout never opened",
        "flat_only": True,
        "sources": list(spec.sources),
        "seed": spec.seed,
        "leaderboard": f"one Win row per variant '{spec.family_id}/<variant>', withheld (D21); "
        "one descriptive row per return pairing '<variant>/vs:<against>'",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: LateSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: LateSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan "
            "late-innovation freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the table


def _ln_share(board: pd.DataFrame, column: str) -> np.ndarray:
    """ln of 1/`column` normalised over each race's priced rows; NaN where unpriced."""
    inverse = 1.0 / board[column].to_numpy(dtype=float)
    ok = np.isfinite(inverse) & (inverse > 0)
    if not len(board):
        return np.zeros(0)
    race = pd.factorize(board["race_id"].astype(str).to_numpy(dtype=object))[0]
    total = np.bincount(race, weights=np.where(ok, inverse, 0.0), minlength=race.max() + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, np.log(np.where(ok, inverse, 1.0) / total[race]), np.nan)


def innovation_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per runner on both boards (module docstring): the T-6 row's keys and outcome
    columns, the T-11 row's other columns (the features), the boards, the projections, d_hat,
    observed, r6, ln_q_final and d."""
    cp = rows["checkpoint"].to_numpy()
    t11, t6 = rows.loc[cp == WATCH], rows.loc[cp == CONFIRM]
    keys = ("race_id", "horse_id")
    carried = [c for c in CORE if c in rows.columns and c not in ("checkpoint", "p", "ln_q_proj")]
    carried = [c for c in carried if c not in ("win_odds", "final_odds", *keys)]
    features = [c for c in rows.columns if c not in CORE and "final" not in c.lower()]
    left = pd.DataFrame(
        {
            **{k: t11[k].astype(str).to_numpy(dtype=object) for k in keys},
            "ln_q_board11": _ln_share(t11, "win_odds"),
            "ln_q_proj11": t11["ln_q_proj"].to_numpy(dtype=float),
            **{f: t11[f].to_numpy() for f in features},
        }
    )
    right = pd.DataFrame(
        {
            **{k: t6[k].astype(str).to_numpy(dtype=object) for k in keys},
            **{c: t6[c].to_numpy() for c in carried},
            "ln_q_board6": _ln_share(t6, "win_odds"),
            "ln_q_proj6": t6["ln_q_proj"].to_numpy(dtype=float),
            "_p6": t6["p"].to_numpy(dtype=float),
            "ln_q_final": _ln_share(t6, "final_odds"),
        }
    )
    out = right.merge(left, on=list(keys), how="inner", validate="one_to_one")
    board6, lnq6 = out["ln_q_board6"].to_numpy(float), out["ln_q_proj6"].to_numpy(float)
    out["d_hat"] = lnq6 - board6
    out["observed"] = board6 - out["ln_q_board11"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["r6"] = np.log(out.pop("_p6").to_numpy(dtype=float)) - lnq6
    out["d"] = out["ln_q_final"].to_numpy(dtype=float) - board6
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- the move forecast


def _race_mean(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Each row's race mean of `values` (rows x columns) over the rows given."""
    n = codes.max() + 1 if len(codes) else 0
    size = np.bincount(codes, minlength=n).astype(float)
    if values.ndim == 1:
        return (np.bincount(codes, weights=values, minlength=n) / size)[codes]
    sums = np.column_stack([np.bincount(codes, weights=v, minlength=n) for v in values.T])
    return (sums / size[:, None])[codes] if values.shape[1] else values


def _forecast(table: pd.DataFrame, features: Sequence[str], embargo_days: int) -> np.ndarray:
    """Per fold (member_fold, ISO order) the forecast of the observed move: ln_q_board11 + x'b
    renormalised over the race's rows, less ln_q_board11, b fitted within race on the training
    window's runners (`move_interaction._train_rows`); NaN in the first fold."""
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    days = mi._race_days(table)
    x = table[list(features)].to_numpy(dtype=float)
    y = table["observed"].to_numpy(dtype=float)
    s11 = table["ln_q_board11"].to_numpy(dtype=float)
    race = pd.factorize(table["race_id"].astype(str).to_numpy(dtype=object))[0]
    out = np.full(len(table), np.nan)
    for fold in sorted(set(folds)):
        train = mi._train_rows(folds, days, fold, embargo_days) & np.isfinite(y) & np.isfinite(s11)
        test = (folds == fold) & np.isfinite(s11)
        if not train.any() or not test.any():
            continue
        seen = np.isfinite(x[train])
        count = seen.sum(axis=0)
        mean = np.where(
            count > 0, np.where(seen, x[train], 0.0).sum(axis=0) / np.maximum(count, 1), 0.0
        )
        xt = np.where(np.isfinite(x[train]), x[train], mean)
        codes = pd.factorize(race[train])[0]
        xd, yd = xt - _race_mean(xt, codes), y[train] - _race_mean(y[train], codes)
        coef = np.linalg.lstsq(xd, yd, rcond=None)[0] if xd.size else np.zeros(x.shape[1])
        index = s11[test] + np.where(np.isfinite(x[test]), x[test], mean) @ coef
        codes = pd.factorize(race[test])[0]
        top = pd.Series(index).groupby(codes).transform("max").to_numpy()
        lse = top + np.log(np.bincount(codes, weights=np.exp(index - top))[codes])
        out[test] = index - lse - s11[test]
    return out


def _with_unexpected(table: pd.DataFrame, features: Sequence[str], embargo_days) -> pd.DataFrame:
    """`table` with `expected` (the walk-forward move forecast) and `unexpected`. A fold's
    forecast reads only rows of earlier folds on days at most its start less the embargo, all
    inside any outer split whose test fold is later, so it equals `cross_fit_unexpected`'s."""
    embargo = mi._embargo_days() if embargo_days is None else int(embargo_days)
    expected = _forecast(table, features, embargo)
    return table.assign(
        expected=expected, unexpected=table["observed"].to_numpy(dtype=float) - expected
    )


def cross_fit_unexpected(
    table: pd.DataFrame,
    *,
    test_fold: str,
    features: Sequence[str],
    embargo_days: int | None = None,
) -> pd.DataFrame:
    """The unexpected move of one outer split: its training rows (`split` "train", earlier folds
    on days at most `test_fold`'s start less the embargo) and `test_fold`'s rows ("test"), each
    forecast inside the split from the folds before its own (module docstring)."""
    embargo = mi._embargo_days() if embargo_days is None else int(embargo_days)
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    train = mi._train_rows(folds, mi._race_days(table), str(test_fold), embargo)
    test = folds == str(test_fold)
    sub = table.loc[train | test].reset_index(drop=True)
    sub = _with_unexpected(sub, features, embargo)
    split = np.where(
        sub["member_fold"].astype(str).to_numpy(dtype=object) == str(test_fold), "test", "train"
    )
    return pd.DataFrame(
        {
            "race_id": sub["race_id"].astype(str).to_numpy(dtype=object),
            "horse_id": sub["horse_id"].astype(str).to_numpy(dtype=object),
            "member_fold": sub["member_fold"].astype(str).to_numpy(dtype=object),
            "split": split,
            "observed": sub["observed"].to_numpy(dtype=float),
            "expected": sub["expected"].to_numpy(dtype=float),
            "unexpected": sub["unexpected"].to_numpy(dtype=float),
        }
    )


# --------------------------------------------------------------------------- the stage


def _stage_frame(
    table: pd.DataFrame, addition: str, extra: Sequence[str] = ()
) -> tuple[pd.DataFrame, list[str]]:
    if addition not in TERMS:
        raise ValueError(f"addition must be one of {tuple(TERMS)}, got {addition!r}")
    terms = list(TERMS[addition])
    columns = {t: table[t].to_numpy(dtype=float) for t in terms}
    for name in extra:
        columns[name] = mi._extra(table, name, columns)
        terms.append(name)
    frame = pd.DataFrame(
        {
            "race_id": table["race_id"].astype(str).to_numpy(dtype=object),
            "won": table["won"].to_numpy(dtype=int),
            meta.Q: table["ln_q_proj6"].to_numpy(dtype=float),
            **{t: columns[t] for t in terms},
        }
    )
    return frame, terms


def fit_stage(
    table: pd.DataFrame,
    *,
    addition: str,
    extra: Sequence[str] = (),
    ridge: float = STAGE_RIDGE,
    weights: np.ndarray | None = None,
) -> meta.MetaFit:
    """The conditional-logit stage on `table`'s starters: ln_q_proj6 the offset, the addition's
    terms (`TERMS`; "incumbent" r6 alone) plus `extra` era terms; `weights` one per row or None."""
    frame, terms = _stage_frame(table, addition, extra)
    keep = mining.starters(table)
    return meta.fit_meta(
        frame.loc[keep],
        mi._meta_spec(terms, ridge),
        weights=None if weights is None else np.asarray(weights, dtype=float)[keep],
    )


def _oof(
    table: pd.DataFrame,
    addition: str,
    *,
    extra: Sequence[str] = (),
    ridge: float = STAGE_RIDGE,
    half_life: float | None = None,
    embargo_days: int | None = None,
) -> tuple[np.ndarray, list[mi._FoldFit]]:
    """`oof_stage`'s p and each fold's fit (or its error) on a table with the stage columns."""
    frame, terms = _stage_frame(table, addition, extra)
    values = np.column_stack(
        [table[list(STAGE_COLUMNS)].to_numpy(dtype=float), frame[terms + [meta.Q]].to_numpy(float)]
    )
    complete = mi._complete_races(frame["race_id"].to_numpy(), np.isfinite(values).all(axis=1))
    starter = mining.starters(table)
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    days = mi._race_days(table)
    embargo = mi._embargo_days() if embargo_days is None else embargo_days
    post = None if REFORM_TERM not in terms else mi._years(table) >= 0
    p = np.full(len(table), np.nan)
    fits: list[mi._FoldFit] = []
    for i, fold in enumerate(sorted(set(folds))):
        test = (folds == fold) & complete
        if i == 0 or not test.any():
            continue
        train = mi._train_rows(folds, days, fold, embargo) & complete & starter
        end = (
            None if days is None or not train.any() else str(pd.Timestamp(days[train].max()).date())
        )
        dropped = ()
        if post is not None and train.any() and len(np.unique(post[train])) < 2:
            dropped = (REFORM_TERM,)
        spec = mi._meta_spec([t for t in terms if t not in dropped], ridge)
        try:
            if not train.any():
                raise ValueError("no earlier race to fit on")
            weights = None if half_life is None else mi._recency(table.loc[train], fold, half_life)
            fit = meta.fit_meta(frame.loc[train], spec, weights=weights)
            p[test] = fit.predict(frame.loc[test], np.exp(frame[meta.Q].to_numpy(float)[test]))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            fits.append(mi._FoldFit(fold, {}, {}, 0, end, f"{type(exc).__name__}: {exc}", dropped))
            continue
        fits.append(
            mi._FoldFit(
                fold, fit.coef.to_dict(), fit.se.to_dict(), fit.n_races, end, dropped=dropped
            )
        )
    return p, fits


def oof_stage(
    table: pd.DataFrame,
    *,
    addition: str,
    features: Sequence[str],
    extra: Sequence[str] = (),
    ridge: float = STAGE_RIDGE,
    half_life: float | None = None,
    embargo_days: int | None = None,
) -> np.ndarray:
    """Per member_fold the stage fitted on the earlier folds' rows (each row's unexpected move
    cross-fitted inside that split) predicting that fold's rows: p_stage per `table` row, each
    scored race summing to 1, NaN in the first fold and where the stage cannot predict."""
    table = _with_unexpected(table, features, embargo_days)
    return _oof(
        table, addition, extra=extra, ridge=ridge, half_life=half_life, embargo_days=embargo_days
    )[0]


# --------------------------------------------------------------------------- the scoring


def _per_race(table: pd.DataFrame, p) -> pd.Series:
    """Per race (every starter with a finite positive p and ln_q_final, one winner) the log-loss
    gain ln(p_w / sum p) - ln q_final_w, p and q_final renormalised over the starters."""
    p = np.asarray(p, dtype=float)
    keep = mining.starters(table)
    race = table["race_id"].astype(str).to_numpy(dtype=object)[keep]
    p, won = p[keep], table["won"].to_numpy(dtype=float)[keep]
    q = np.exp(table["ln_q_final"].to_numpy(dtype=float)[keep])
    frame = pd.DataFrame({"race": race, "p": p, "q": q, "won": won})
    frame["ok"] = np.isfinite(p) & (p > 0) & np.isfinite(q) & (q > 0)
    grouped = frame.groupby("race", sort=True)
    ok = grouped["ok"].all() & (grouped["won"].sum() == 1)
    frame = frame.loc[frame["race"].map(ok).to_numpy(dtype=bool)]
    if frame.empty:
        return pd.Series(dtype=float)
    sums = frame.groupby("race", sort=True)[["p", "q"]].sum()
    win = frame.loc[frame["won"] == 1].set_index("race")
    return np.log(win["p"] / sums["p"]).sort_index() - np.log(win["q"] / sums["q"]).sort_index()


def winner_information(table: pd.DataFrame, p) -> float:
    """Winner information beyond the final price: the mean per race of ln(p_w / sum p) -
    ln q_final_w (races with a finite p for every starter); NaN without one."""
    gains = _per_race(table, p)
    return float(gains.mean()) if len(gains) else math.nan


def _permuted(table: pd.DataFrame, columns: Sequence[str], seed: int) -> pd.DataFrame:
    """`columns` permuted among each race's rows, one permutation per race from `seed` and the
    race id alone (the same race permutes the same way whatever other races are present)."""
    keys = pd.DataFrame(
        {
            "race": table["race_id"].astype(str).to_numpy(dtype=object),
            "horse": table["horse_id"].astype(str).to_numpy(dtype=object),
        }
    )
    salt = hashlib.sha256(str(seed).encode("ascii")).hexdigest()[:16]
    noise = pd.util.hash_pandas_object(keys, index=False, hash_key=salt).to_numpy()
    by_horse = keys.assign(_i=np.arange(len(keys))).sort_values(["race", "horse"], kind="mergesort")
    by_noise = keys.assign(_i=np.arange(len(keys)), _n=noise).sort_values(
        ["race", "_n", "horse"], kind="mergesort"
    )
    source, target = by_horse["_i"].to_numpy(), by_noise["_i"].to_numpy()
    out = table.copy()
    for c in columns:
        values = table[c].to_numpy(dtype=float)
        moved = np.empty_like(values)
        moved[target] = values[source]
        out[c] = moved
    return out


# --------------------------------------------------------------------------- the variants


@dataclass(eq=False)
class _Variant:
    variant: str
    role: str
    params: dict
    p: np.ndarray
    fits: list = field(default_factory=list)


def _stage_variant(table, variant, role, addition, spec, params, *, extra=(), recency=False):
    if recency:
        p, fits, picks = _recency_p(table, addition, spec)
        params = params | {"half_life_picks": picks}
    else:
        p, fits = _oof(
            table, addition, extra=extra, ridge=spec.ridge, embargo_days=spec.embargo_days
        )
    if REFORM_TERM in extra:
        params = params | mi._reform_params(fits)
    return _Variant(variant, role, params, p, fits)


def _recency_p(table, addition, spec) -> tuple[np.ndarray, list, dict]:
    """Per fold the half-life with the best out-of-fold log-likelihood per race over the earlier
    folds (none, so no p, without an earlier scored fold)."""
    runs = {
        h: _oof(table, addition, ridge=spec.ridge, half_life=h, embargo_days=spec.embargo_days)
        for h in spec.half_lives
    }
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    winner = table["won"].to_numpy(dtype=bool) & mining.starters(table)
    scored = np.logical_and.reduce([np.isfinite(p) for p, _ in runs.values()])
    order = sorted(set(folds))
    ll = {h: {} for h in runs}
    for fold in order:
        at = (folds == fold) & scored & winner
        n = len(pd.unique(table["race_id"].to_numpy()[at]))
        for h, (p, _) in runs.items():
            ll[h][fold] = (float(np.log(p[at]).sum()), n)
    p = np.full(len(table), np.nan)
    picks: dict[str, float | None] = {}
    fits: list = []
    for i, fold in enumerate(order):
        races = sum(ll[spec.half_lives[0]][f][1] for f in order[:i])
        if not races:
            picks[fold] = None
            continue
        score = {h: sum(ll[h][f][0] for f in order[:i]) / races for h in runs}
        best = max(spec.half_lives, key=lambda h: (score[h], -spec.half_lives.index(h)))
        picks[fold] = best
        p[folds == fold] = runs[best][0][folds == fold]
        fits += [f for f in runs[best][1] if f.fold == fold]
    return p, fits, picks


def _describe(addition: str) -> str:
    added = {
        "incumbent": "",
        "d_hat": " + d_hat (#1050's forecast of the remaining move)",
        "unexpected": " + the unexpected T-11 -> T-6 move",
        "both": " + d_hat + the unexpected T-11 -> T-6 move",
        "c4": " + d_hat + the unexpected move + its forecast part (combined C4)",
    }[addition]
    return (
        f"conditional logit ln q_proj6 (#1050) offset + r6{added}, fitted on earlier folds; "
        "Win ¥100 at T-6 at p_stage / q_proj6 >= its walk-forward k"
    )


def _variants(table: pd.DataFrame, spec: LateSpec) -> list[_Variant]:
    """Every variant's out-of-fold p over `table` (with the stage columns)."""
    out = [_stage_variant(table, "incumbent", "incumbent", "incumbent", spec, {
        "description": "the incumbent: " + _describe("incumbent")})]  # fmt: skip
    additions = []
    for addition in spec.additions:
        params = {"addition": addition, "description": _describe(addition)}
        v = _stage_variant(table, f"addition|{addition}", "addition", addition, spec, params)
        out.append(v)
        additions.append(v)
    for addition in spec.additions:
        shuffled = [t for t in TERMS[addition] if t != "r6"]
        fake = _permuted(table, shuffled, spec.seed)
        params = {
            "addition": addition,
            "permuted": shuffled,
            "description": "placebo (the addition permuted within race): " + _describe(addition),
        }
        out.append(_stage_variant(fake, f"placebo|{addition}", "placebo", addition, spec, params))
    out.append(_Variant("selector", "selector", {"candidates": [v.variant for v in additions]},
                        np.full(len(table), np.nan)))  # fmt: skip
    out.append(_stage_variant(table, "c4", "c4", "c4", spec, {"description": _describe("c4")}))
    base = _era_base(spec)
    effect = tuple(f"{t}:year" for t in TERMS[base] if t != "r6")
    how = {
        "era_term": dict(extra=(REFORM_TERM, "ln_q_proj6:year")),
        "recency": dict(recency=True),
        "effect_x_year": dict(extra=effect),
    }
    text = {
        "era_term": ", + ln q_proj6 x post-reform and x year",
        "recency": ", training races weighted by recency (half-life walk-forward)",
        "effect_x_year": ", + " + ", ".join(e.replace(":", " x ") for e in effect),
    }
    for era in ERA_VARIANTS:
        params = {
            "era": era,
            "base": f"addition|{base}",
            "addition": base,
            "description": f"{era}: " + _describe(base) + text[era],
        }
        out.append(_stage_variant(table, f"era|{era}", "era", base, spec, params, **how[era]))
    return out


def _select(selector: _Variant, additions: list[_Variant], table, common_rows, spec) -> None:
    """The nested selector's p: per fold the addition with the best mean per-race winner
    information over the earlier folds' common races (the first on a tie)."""
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    gains = {}
    for v in additions:
        per = _per_race(table.loc[common_rows], v.p[common_rows])
        fold_of = table.loc[common_rows].groupby("race_id")["member_fold"].first().astype(str)
        gains[v.variant] = pd.DataFrame({"g": per, "fold": fold_of.reindex(per.index)})
    picks: dict[str, str | None] = {}
    for fold in sorted(set(folds)):
        best, best_score = None, -math.inf
        for v in additions:
            earlier = gains[v.variant].loc[gains[v.variant]["fold"] < fold, "g"]
            if len(earlier) and float(earlier.mean()) > best_score:
                best, best_score = v, float(earlier.mean())
        picks[fold] = None if best is None else best.variant
        if best is not None:
            selector.p[folds == fold] = best.p[folds == fold]
    selector.params |= {
        "selector_picks": picks,
        "description": "nested selector: per stack fold the addition with the best winner "
        "information over its earlier folds' common races; its p_stage and walk-forward k bets",
    }


# --------------------------------------------------------------------------- scoring a variant


@dataclass(eq=False)
class _Scored:
    variant: _Variant
    scored: np.ndarray  # over races: the races it is scored on (a finite p for the field)
    per_race: pd.Series
    kept: pd.DataFrame
    summary: dict
    error: str = ""
    pairings: list[tuple[str, dict]] = field(default_factory=list)


def _interval(values: pd.Series, meetings: pd.Series, spec, level) -> tuple[float, float, float]:
    interval = paired_bootstrap(values, meetings, n_boot=spec.n_boot, level=level, seed=spec.seed)
    return interval.mean, interval.lo, interval.hi


def _score(v: _Variant, scope: np.ndarray, table, races: mi._Races, meetings, spec, level):
    """`v` on the races of `scope` it predicts: winner information and the capped Win bets."""
    empty = table.iloc[0:0].assign(stake=0.0, payout=0.0)
    none = dict(mining._NO_BET) | mining.NO_CAP
    try:
        row_race = races.at(table)
        rows = scope[row_race] & np.isfinite(v.p) if len(table) else np.zeros(0, dtype=bool)
        per = _per_race(table.loc[rows], v.p[rows])
        if per.empty:
            return _Scored(v, races.mask([]), per, empty, none, "no race to score")
        scored = races.mask(per.index)
        gain, lo, hi = _interval(per, meetings, spec, level)
        elig = table.loc[scored[row_race]].assign(p=v.p[scored[row_race]])
        elig = elig.assign(ln_q_proj=elig["ln_q_proj6"])
        picks = mi._wf(elig, spec)
        k = wc._fold_k(elig["member_fold"], picks)
        ratio = wc._ratio(elig)
        chosen = elig.loc[ratio >= k]
        bets = wc._bets(chosen)
        capped = day_cap.cap_bets(
            bets, checkpoint=CONFIRM, ratio=wc._ratio(chosen), cap_yen=day_cap.CAP_YEN
        )
        kept = capped.bets.reset_index(drop=True)
        summary = wc._settle(kept, n_boot=spec.n_boot, level=level, seed=spec.seed)
        summary |= mining.cap_figures(bets, capped)
    except Exception as exc:  # a variant that cannot be scored is a failed record
        return _Scored(
            v, races.mask([]), pd.Series(dtype=float), empty, none, f"{type(exc).__name__}: {exc}"
        )
    summary |= {
        "log_loss_gain": gain,
        "log_loss_lo": lo,
        "log_loss_hi": hi,
        "races_scored": int(scored.sum()),
        "races_bet": int(kept["race_id"].nunique()) if len(kept) else 0,
    }
    v.params = v.params | {"k_picks": wc._picks_param(picks)}
    return _Scored(v, scored, per, kept, summary)


def _pair(a: _Scored, b: _Scored, races, meetings, spec, level) -> dict:
    """a less b on the races both are scored on: the winner information (meeting bootstrap) and
    the return per 100 yen (member_filter.paired_gain on the capped bets there)."""
    out = dict.fromkeys(
        ("gain", "gain_lo", "gain_hi", "return_gain", "return_lo", "return_hi"), math.nan
    ) | {"races": 0}
    if a.error or b.error:
        return out
    both = a.per_race.index.intersection(b.per_race.index)
    if not len(both):
        return out
    diff = a.per_race.reindex(both) - b.per_race.reindex(both)
    out["gain"], out["gain_lo"], out["gain_hi"] = _interval(diff, meetings, spec, level)
    out["races"] = len(both)
    shared = races.mask(both)
    sides = [mi._Scored(None, shared, s.kept, {}) for s in (a, b)]
    money, _ = mi._pair(sides[0], sides[1], races, spec, level)
    out["return_gain"], out["return_lo"], out["return_hi"] = (
        math.nan if x is None else x for x in (money.gain, money.lo, money.hi)
    )
    return out


def _pairs(spec: LateSpec, variants: list[_Variant]) -> list[tuple[str, str]]:
    out = []
    for v in variants:
        if v.role in ("addition", "selector", "c4"):
            out.append((v.variant, "incumbent"))
    for addition in spec.additions:
        out.append((f"addition|{addition}", f"placebo|{addition}"))
    out += [(v.variant, v.params["base"]) for v in variants if v.role == "era"]
    return out


def _accuracy(table: pd.DataFrame, spec: LateSpec) -> pd.DataFrame:
    """Per addition x target it uses (`TARGETS`): n, the forecast's RMSE and the no-move RMSE."""
    forecasts = {"d": ("d_hat", "d"), "observed": ("expected", "observed")}
    rows = []
    for addition in spec.additions:
        for target in TARGETS[addition]:
            guess, truth = (table[c].to_numpy(dtype=float) for c in forecasts[target])
            ok = np.isfinite(guess) & np.isfinite(truth)
            n = int(ok.sum())
            rmse = float(np.sqrt(np.mean((guess[ok] - truth[ok]) ** 2))) if n else math.nan
            zero = float(np.sqrt(np.mean(truth[ok] ** 2))) if n else math.nan
            rows.append(
                {"addition": addition, "target": target, "n": n, "rmse": rmse, "rmse_zero": zero}
            )
    return pd.DataFrame(rows, columns=["addition", "target", "n", "rmse", "rmse_zero"])


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class LateResult:
    """One row per variant (`table`), the pairings, the forecast accuracy, the report and the
    run's counts."""

    table: pd.DataFrame
    pairings: pd.DataFrame
    forecast_accuracy: pd.DataFrame
    report: Path
    counts: dict[str, int]


def run(rows, *, spec: LateSpec, registry: Registry, out_dir: Path | str) -> LateResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)  # before the rows are read
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    try:
        return _run(rows, spec, registry, out_dir, spec_hash)
    except Exception as exc:
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _run(rows, spec, registry, out_dir, spec_hash) -> LateResult:
    dev, held = wc._development(rows)
    dev = dev.loc[np.isin(dev["checkpoint"].to_numpy(), CHECKPOINTS)].reset_index(drop=True)
    level = mining._ci_level()
    full = _with_unexpected(innovation_table(dev), spec.features, spec.embargo_days)
    accuracy = _accuracy(full, spec)
    need = np.isfinite(full[["ln_q_proj6", "r6", "d_hat", "observed"]].to_numpy(dtype=float))
    race_ids = full["race_id"].astype(str).to_numpy(dtype=object)
    table = full.loc[mi._complete_races(race_ids, need.all(axis=1))].reset_index(drop=True)
    races = mi._Races(table)
    meetings = pd.Series(races.meeting, index=races.ids)
    variants = _variants(table, spec)
    by_name = {v.variant: v for v in variants}
    defining = [v for v in variants if v.role in ("addition", "incumbent", "c4")]
    row_race = races.at(table)
    common = np.ones(len(races.ids), dtype=bool)
    for v in defining:
        common &= races.mask(_per_race(table, v.p).index)
    _select(by_name["selector"], [v for v in variants if v.role == "addition"], table,
            common[row_race], spec)  # fmt: skip
    scored = {v.variant: _score(v, common, table, races, meetings, spec, level) for v in variants}
    pair_rows = []
    for variant, against in _pairs(spec, variants):
        result = _pair(scored[variant], scored[against], races, meetings, spec, level)
        scored[variant].pairings.append((against, result))
        pair_rows.append({"variant": variant, "against": against} | result)
    pairings = pd.DataFrame(
        pair_rows,
        columns=["variant", "against", "gain", "gain_lo", "gain_hi", "races", "return_gain",
                 "return_lo", "return_hi"],
    )  # fmt: skip
    sha = mining._commit()
    records = [_record(s, accuracy, spec, spec_hash, sha, level) for s in scored.values()]
    ids = mining._append_all(registry, records)
    table_out = _table(scored)
    counts = {
        "holdout days dropped": held,
        "runners on both boards": len(full),
        "complete races": len(races.ids),
        "common races": int(common.sum()),
        "folds": len(set(races.fold)),
        "variants": len(scored),
        "variants counted (2N + 3)": counted_variants(spec),
        "variants failed": int((table_out["status"] == "failed").sum()),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, spec_hash, scored, pairings, accuracy, full, counts),
        sources=spec.sources,
    )
    return LateResult(table_out, pairings, accuracy, report, counts)


def _record(s: _Scored, accuracy, spec, spec_hash, sha, level) -> RunRecord:
    v, summary = s.variant, s.summary
    n = int(summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if not s.error:
        races = int(summary["races_scored"])
        metrics.append(
            FoldMetric(
                FOLD,
                "log_loss_gain",
                float(summary["log_loss_gain"]),
                mi._clean(summary["log_loss_lo"]),
                mi._clean(summary["log_loss_hi"]),
                races,
            )
        )
    if n > 0:
        metrics += [
            FoldMetric(
                FOLD,
                "return_per_100",
                float(summary["return_per_100"]),
                mi._clean(summary["ci_lo"]),
                mi._clean(summary["ci_hi"]),
                n,
            ),
            FoldMetric(FOLD, "n_meetings", float(summary["n_meetings"]), None, None, n),
            FoldMetric(FOLD, "n_refunds", float(summary["n_refunds"]), None, None, n),
        ]
    if v.role == "addition":
        for row in accuracy.loc[accuracy["addition"] == v.params["addition"]].itertuples():
            if math.isfinite(float(row.rmse)):
                metrics.append(
                    FoldMetric(
                        FOLD, f"forecast_rmse:{row.target}", float(row.rmse), None, None, int(row.n)
                    )
                )
                metrics.append(
                    FoldMetric(
                        FOLD,
                        f"forecast_rmse_zero:{row.target}",
                        float(row.rmse_zero),
                        None,
                        None,
                        int(row.n),
                    )
                )
    pairings = []
    for against, r in s.pairings:
        pairings.append(
            {
                "against": against,
                "rule": f"{v.variant} less {against} per ¥100 on the {r['races']} races both "
                "predict (capped bets, one meeting bootstrap)",
            }
        )
        if math.isfinite(r["return_gain"]):
            metrics.append(
                FoldMetric(
                    FOLD,
                    f"gain_per_100:{against}",
                    float(r["return_gain"]),
                    mi._clean(r["return_lo"]),
                    mi._clean(r["return_hi"]),
                    int(r["races"]),
                )
            )
        if math.isfinite(r["gain"]):
            metrics.append(
                FoldMetric(
                    FOLD,
                    f"log_loss_gain:{against}",
                    float(r["gain"]),
                    mi._clean(r["gain_lo"]),
                    mi._clean(r["gain_hi"]),
                    int(r["races"]),
                )
            )
    params = (
        {
            "role": v.role,
            "rule": v.variant.split("|")[0],
            "checkpoint": CONFIRM,
            "kind": ROLE_KIND[v.role],
            "selection": SELECTION,
            "pool": POOL,
            "stake_yen": int(STAKE),
            "ci_level": level,
            "incumbent_member": spec.incumbent,
            "nowcast": spec.nowcast,
            "exploratory_variants": EXPLORED,
            "spec_hash": spec_hash,
            "races_scored": int(summary.get("races_scored", 0)),
            "races_bet": int(summary.get("races_bet", 0)),
            "pairings": pairings,
        }
        | v.params
        | mining.cap_params(summary, cap_yen=day_cap.CAP_YEN)
    )
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=v.variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=spec.sources,
        fold_scheme=FOLD_SCHEME,
        components={
            "harness": "research/late_innovation.py",
            "projection": "models/v0/nowcast_t6.py",
            "stage": "models/meta.py",
        },
        params=mi._clean(params),
        metrics=tuple(metrics),
        status="failed" if s.error else "scored",
        notes={"error": s.error} if s.error else None,
    )


def _failed(registry: Registry, spec: LateSpec, spec_hash: str, error: str) -> None:
    """One failed record for a run that broke after the freeze check."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    registry.append(
        RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant="run",
            ticket=spec.ticket,
            git_sha=mining._commit(),
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=spec.sources,
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/late_innovation.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def _table(scored: dict[str, _Scored]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variant": name,
                "role": s.variant.role,
                "status": "failed" if s.error else "scored",
                **s.summary,
                "error": s.error,
            }
            for name, s in scored.items()
        ]
    )


# --------------------------------------------------------------------------- the report

_fmt = mining._fmt


def _report(spec, spec_hash, scored, pairings, accuracy, full, counts) -> str:
    lines = [
        f"# Late innovation: {spec.family_id} (#{spec.ticket})",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- incumbent member: {spec.incumbent} (flat); projection #1050 {spec.nowcast}; spec hash "
        f"{spec_hash}; seed {spec.seed}; n_boot {spec.n_boot}",
        *(f"- {name}: {value}" for name, value in counts.items()),
        "",
        "## Forecast accuracy (apart from winner information)",
        "",
        "| addition | target | runners | RMSE | no-move RMSE |",
        "|---|---|---|---|---|",
        *(
            f"| {r.addition} | {r.target} | {r.n} | {_fmt(r.rmse)} | {_fmt(r.rmse_zero)} |"
            for r in accuracy.itertuples()
        ),
        "",
        "## The move forecast per fold (unexpected = observed - expected)",
        "",
        "| fold | runners | var observed | var unexpected |",
        "|---|---|---|---|",
    ]
    folds = full["member_fold"].astype(str).to_numpy(dtype=object)
    for fold in sorted(set(folds)):
        at = folds == fold
        obs, unx = full["observed"].to_numpy(float)[at], full["unexpected"].to_numpy(float)[at]
        lines.append(
            f"| {fold} | {int(at.sum())} | {_fmt(float(np.nanvar(obs)))} | "
            f"{_fmt(float(np.nanvar(unx)) if np.isfinite(unx).any() else math.nan)} |"
        )
    lines += [
        "",
        "## Every variant (winner information on its scored races; bets capped at the race day)",
        "",
        "| variant | role | status | races | log-loss gain | lo | hi | bets | meetings | return | "
        "lo | hi | uncapped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in scored.items():
        m = s.summary
        lines.append(
            f"| {name} | {s.variant.role} | {'failed' if s.error else 'scored'} | "
            f"{m.get('races_scored', 0)} | {_fmt(m.get('log_loss_gain'))} | "
            f"{_fmt(m.get('log_loss_lo'))} | {_fmt(m.get('log_loss_hi'))} | {int(m['n_bets'])} | "
            f"{int(m['n_meetings'])} | {_fmt(m['return_per_100'])} | {_fmt(m['ci_lo'])} | "
            f"{_fmt(m['ci_hi'])} | {_fmt(m['return_per_100_uncapped'])} |"
        )
    lines += [
        "",
        "## Pairings (variant less against on the races both predict; one-sided bounds)",
        "",
        "| variant | against | races | log-loss gain | lo | hi | return gain | lo | hi |",
        "|---|---|---|---|---|---|---|---|---|",
        *(
            f"| {r.variant} | {r.against} | {r.races} | {_fmt(r.gain)} | {_fmt(r.gain_lo)} | "
            f"{_fmt(r.gain_hi)} | {_fmt(r.return_gain)} | {_fmt(r.return_lo)} | "
            f"{_fmt(r.return_hi)} |"
            for r in pairings.itertuples()
        ),
        "",
        "## The stages' coefficients (each fold's fit on its earlier folds)",
        "",
    ]
    for name, s in scored.items():
        for f in s.variant.fits:
            if f.error:
                lines.append(f"- {name} {f.fold}: {f.error}")
                continue
            terms = ", ".join(f"{t} {_fmt(c)} (se {_fmt(f.se.get(t))})" for t, c in f.coef.items())
            left_out = f"; left out (constant): {', '.join(f.dropped)}" if f.dropped else ""
            lines.append(
                f"- {name} {f.fold} ({f.n_races} races, to {f.train_end}): {terms}{left_out}"
            )
        if "reform_contrast" in s.variant.params:
            lines.append(f"- {name} reform contrast: {s.variant.params['reform_contrast']}")
    lines += ["", "## Picks per fold (k, the selector's, the half-life)", ""]
    for name, s in scored.items():
        for key in ("k_picks", "selector_picks", "half_life_picks"):
            picks = s.variant.params.get(key)
            if picks:
                lines.append(
                    f"- {name} {key}: " + ", ".join(f"{f}: {_fmt(k)}" for f, k in picks.items())
                )
    lines += ["", "## Winner information by year (mean per-race log-loss gain, races)", ""]
    years = full.groupby(full["race_id"].astype(str))["race_date"].first()
    years = pd.to_datetime(pd.Series(years.to_numpy(), index=years.index)).dt.year
    for name, s in scored.items():
        if s.per_race.empty:
            continue
        by = s.per_race.groupby(years.reindex(s.per_race.index).to_numpy())
        lines.append(f"- {name}: " + ", ".join(f"{y}: {_fmt(g.mean())} ({len(g)})" for y, g in by))
    failed = [(n, s.error) for n, s in scored.items() if s.error]
    if failed:
        lines += ["", "## Failed variants", ""] + [f"- {n}: {e}" for n, e in failed]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the inputs


def real_rows(spec: LateSpec, end: date | None = None) -> pd.DataFrame:
    """The run's rows on the local store: the incumbent's flat member at T-11 and T-6 (refitted
    when missing), #811's mining frame (#794's fold nowcast ln_q_proj, outcomes, starters, the
    form features, ln_q_final), #1050's out-of-fold ln_q_proj_t6v1 as the T-6 ln_q_proj and the
    master frame's boards and spine."""
    from horsetrack.countries.japan.models.v0 import nowcast_t6
    from horsetrack.countries.japan.research import market_form_run

    folder = ensemble._members_dir()
    files = {cp: folder / f"{spec.incumbent}-t{cp}.parquet" for cp in CHECKPOINTS}
    if not all(p.exists() for p in files.values()):
        mi._write_incumbent(end)
    members = pd.concat(
        [
            pd.read_parquet(path, columns=["race_id", "horse_id", "p", "member_fold"]).assign(
                checkpoint=cp
            )
            for cp, path in files.items()
        ],
        ignore_index=True,
    ).astype({"race_id": object, "horse_id": object})
    races = set(members["race_id"].astype(str))
    frame, _ = market_form_run.load_frame(end=end or date.today())
    form = [f for f in spec.features if f in frame.columns]
    wanted = ["race_id", "horse_id", "race_date", "meeting_id", "checkpoint", "won",
              "win_dividend", "ln_q_proj", "ln_q_final", mining.STARTER, *form]  # fmt: skip
    frame = frame.loc[frame["race_id"].astype(str).isin(races), wanted]
    frame = frame.astype({"race_id": object, "horse_id": object})
    rows = frame.merge(
        members, on=["race_id", "horse_id", "checkpoint"], how="inner", validate="one_to_one"
    )
    del frame
    proj = pd.read_parquet(
        nowcast_t6.export_path(spec.nowcast), columns=["race_id", "horse_id", nowcast_t6.EXPORT]
    ).astype({"race_id": object, "horse_id": object})
    proj = proj.drop_duplicates(["race_id", "horse_id"], keep="last")
    rows = rows.merge(proj, on=["race_id", "horse_id"], how="left", validate="many_to_one")
    at6 = rows["checkpoint"].to_numpy() == CONFIRM
    rows["ln_q_proj"] = np.where(
        at6, rows[nowcast_t6.EXPORT].to_numpy(float), rows["ln_q_proj"].to_numpy(float)
    )
    rows = rows.drop(columns=[nowcast_t6.EXPORT])
    final = np.exp(-rows.pop("ln_q_final").to_numpy(dtype=float))  # odds up to a race's scale
    years = sorted({mining._as_day(v).year for v in pd.unique(rows["race_date"])})
    board = mi._board(years, races)
    rows = rows.merge(board, on=["race_id", "horse_id"], how="left", validate="many_to_one")
    cp = rows["checkpoint"].to_numpy()
    odds = np.where(
        cp == WATCH,
        rows["board_t11_win_odds"].to_numpy(float),
        rows["board_t6_win_odds"].to_numpy(float),
    )
    rows = rows.drop(columns=["board_t11_win_odds", "board_t6_win_odds"])
    return rows.assign(win_odds=odds, final_odds=final)  # innovation_table adds ln_q_proj11


# --------------------------------------------------------------------------- the command

late_innovation_app = typer.Typer(
    no_args_is_help=True,
    help="#1070: the forecastable late move against residual winner information at T-6.",
)


@late_innovation_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    spec = late_spec()
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@late_innovation_app.command("run")
def run_command(
    end: str = typer.Option(
        "", help="Last race day of the mining frame (YYYY-MM-DD); default today."
    ),
) -> None:
    """Score every addition, placebo, the incumbent, the selector, C4 and the era variants,
    record one run per variant and write the private report; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = late_spec()
    try:
        _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    rows = real_rows(spec, date.fromisoformat(end) if end else None)
    result = run(
        rows, spec=spec, registry=registry, out_dir=paths.reports_dir() / "late-innovation"
    )
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
