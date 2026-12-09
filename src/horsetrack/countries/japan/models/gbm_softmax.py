"""LightGBM with a within-race softmax objective over a free market offset (#1305, epic #1185).

The margin of row i is m_i = b * ln q_i + F(x_i), F the trees' raw score and b the offset
coefficient: the in-fold calibration fit, `condlogit` on ln q alone. b * ln q enters as the
`init_score` and ln q is also a feature (`LN_Q`, last in the feature list), so the trees can bend
the market where the data says so. P(i wins) = exp(m_i) / sum over i's race of exp(m_j).

The objective is the conditional logit's negative log-likelihood, races treated as in
`models.condlogit`: a dead heat with k co-winners counts each at y = 1/k, so every race carries one
unit, and the gradient is g = p - y. The hessian is the diagonal p (1 - p), floored at
`HESSIAN_FLOOR` so a longshot's row never has a vanishing curvature; the LightGBM defaults add a
`min_sum_hessian_in_leaf` floor, so a leaf of longshots cannot take a huge step. Rows need not be
grouped by race.

A race with no winner is dropped from the objective, as `condlogit` drops it: its rows get zero
gradient and zero hessian, so they move no leaf value (they still count in `min_data_in_leaf`).

The top-3 down-weighted Plackett-Luce objective (#1307):
-ln P_1 - w_2 ln P_{2|1} - w_3 ln P_{3|1,2}, each P a softmax of the margin over the runners not
placed at an earlier stage, w_1 = 1 and (w_2, w_3) = `PL_STAGE_WEIGHTS`. `finish` is the
finishing position (NaN unknown); the set of stage s is every runner without a position below s,
the target the runners at position s (a dead heat of k counts each at 1/k, as above), and a stage
with no such runner is dropped. The gradient is the sum over stages of w_s (p_s - y_s) on the
stage's set, the hessian the diagonal sum of w_s p_s (1 - p_s), floored at `HESSIAN_FLOOR`. A race
without a winner moves nothing. With w_2 = w_3 = 0, or only the winner known, it is the softmax
objective exactly. `fit_gbm_plackett_luce` boosts on it, the offset b the condlogit fit on ln q of
the winners.

Missing values: off by default, a NaN feature is refused, since the declared fills (fold mean plus
flag) are applied upstream; `native_nan=True` is the variant that hands NaN to LightGBM.

`predict` returns p, the race-centred margin over the market f = (m - ln q) - its race mean, and
u = ln q + f (p = softmax(u) within the race). `fit_rounds` picks the boosting rounds on inner
chronological folds of the training rows only and refits there at that fixed count: no early
stopping on a scored set.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.studies.training_span import inner_folds

HESSIAN_FLOOR = 1e-6
LN_Q = "ln_q"
PL_STAGE_WEIGHTS = (0.5, 0.25)  # the declared w_2, w_3 of the top-3 Plackett-Luce objective

DEFAULT_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 50,
    "min_sum_hessian_in_leaf": 1.0,
    "seed": 0,
}
# Fixed by the module: the objective is the custom one, and the fit is reproducible.
_FIXED_PARAMS: dict[str, Any] = {
    "objective": "none",
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
}


# ---------------------------------------------------------------------------------------------
# The objective
# ---------------------------------------------------------------------------------------------


def _codes(race_id) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(np.asarray(race_id))
    return codes, len(uniques)


def _softmax(score: np.ndarray, codes: np.ndarray, n_races: int) -> np.ndarray:
    top = np.full(n_races, -np.inf)
    np.maximum.at(top, codes, score)
    e = np.exp(score - top[codes])
    return e / np.bincount(codes, weights=e, minlength=n_races)[codes]


def race_softmax(score, race_id) -> np.ndarray:
    """exp(score_i) / sum over i's race of exp(score_j); rows need not be grouped by race."""
    score = np.asarray(score, dtype=float)
    codes, n_races = _codes(race_id)
    return _softmax(score, codes, n_races)


def race_gradients(
    score, won, race_id, *, hessian_floor: float = HESSIAN_FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    """The objective's gradient and hessian at the full margin `score`: g = p - y and
    h = max(p (1 - p), hessian_floor), y = 1/k on each of a race's k winners. A race with no
    winner gets g = h = 0."""
    codes, n_races = _codes(race_id)
    return _gradients(
        np.asarray(score, dtype=float), np.asarray(won, dtype=bool), codes, n_races, hessian_floor
    )


def _gradients(
    score: np.ndarray, won: np.ndarray, codes: np.ndarray, n_races: int, hessian_floor: float
) -> tuple[np.ndarray, np.ndarray]:
    p = _softmax(score, codes, n_races)
    k = np.bincount(codes, weights=won.astype(float), minlength=n_races)[codes]
    scored = k > 0
    y = np.where(won, 1.0 / np.where(scored, k, 1.0), 0.0)
    g = np.where(scored, p - y, 0.0)
    h = np.where(scored, np.maximum(p * (1.0 - p), hessian_floor), 0.0)
    return g, h


def _pl_terms(
    score: np.ndarray,
    finish: np.ndarray,
    codes: np.ndarray,
    n_races: int,
    stage_weights: Sequence[float],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """The top-3 loss, its gradient, the unfloored hessian diagonal and a mask of the rows of
    races with a winner (module docstring)."""
    loss = 0.0
    g = np.zeros(len(score))
    h = np.zeros(len(score))
    has_winner = np.bincount(codes, weights=(finish == 1).astype(float), minlength=n_races) > 0
    for stage, weight in zip((1, 2, 3), (1.0, *stage_weights), strict=True):
        if weight == 0.0:
            continue
        rows = np.flatnonzero(~(finish < stage) & has_winner[codes])
        target = finish[rows] == stage
        k = np.bincount(codes[rows], weights=target.astype(float), minlength=n_races)
        keep = k[codes[rows]] > 0
        rows, target = rows[keep], target[keep]
        if not len(rows):
            continue
        c = codes[rows]
        p = _softmax(score[rows], c, n_races)
        y = np.where(target, 1.0 / k[c], 0.0)
        loss -= weight * float((y[target] * np.log(p[target])).sum())
        g[rows] += weight * (p - y)
        h[rows] += weight * p * (1.0 - p)
    return loss, g, h, has_winner[codes]


def _pl_inputs(score, finish, race_id) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    score, finish = np.asarray(score, dtype=float), np.asarray(finish, dtype=float)
    if not (len(score) == len(finish) == len(race_id)):
        raise ValueError("score, finish and race_id must have one entry per row")
    codes, n_races = _codes(race_id)
    return score, finish, codes, n_races


def pl_top3_loss(score, finish, race_id, *, stage_weights=PL_STAGE_WEIGHTS) -> float:
    """The sum over races of -ln P_1 - w_2 ln P_{2|1} - w_3 ln P_{3|1,2} (module docstring)."""
    score, finish, codes, n_races = _pl_inputs(score, finish, race_id)
    return _pl_terms(score, finish, codes, n_races, tuple(stage_weights))[0]


def pl_top3_gradients(
    score,
    finish,
    race_id,
    *,
    stage_weights=PL_STAGE_WEIGHTS,
    hessian_floor: float = HESSIAN_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """The top-3 objective's gradient and floored hessian diagonal at `score`; a race without a
    winner gets g = h = 0 (module docstring)."""
    score, finish, codes, n_races = _pl_inputs(score, finish, race_id)
    _, g, h, scored = _pl_terms(score, finish, codes, n_races, tuple(stage_weights))
    return g, np.where(scored, np.maximum(h, hessian_floor), 0.0)


# ---------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GBMPrediction:
    """p the within-race probability, f the race-centred margin over ln q, u = ln q + f."""

    p: np.ndarray
    f: np.ndarray
    u: np.ndarray


def _design(X: pd.DataFrame, columns: Sequence[str], ln_q, native_nan: bool) -> np.ndarray:
    values = X[list(columns)].to_numpy(dtype=float)
    ln_q = np.asarray(ln_q, dtype=float)
    if len(ln_q) != len(values):
        raise ValueError(f"ln_q has {len(ln_q)} rows, X has {len(values)}")
    if not np.all(np.isfinite(ln_q)):
        raise ValueError("ln_q must be finite on every row")
    if not native_nan and np.isnan(values).any():
        bad = [c for c, col in zip(columns, values.T, strict=True) if np.isnan(col).any()]
        raise ValueError(
            f"missing values in {bad}: apply the declared fills, or fit with native_nan=True"
        )
    return np.column_stack([values, ln_q])


@dataclass(frozen=True, eq=False)
class GBMSoftmax:
    """The fitted booster, the offset coefficient b, the features (then LN_Q) and the NaN mode."""

    booster: lgb.Booster
    offset_coef: float
    features: tuple[str, ...]
    native_nan: bool = False

    def _margin(self, X: pd.DataFrame, ln_q, num_iteration: int | None = None) -> np.ndarray:
        design = _design(X, self.features[:-1], ln_q, self.native_nan)
        if num_iteration == 0 or self.booster.num_trees() == 0:
            raw = np.zeros(len(design))
        else:
            raw = self.booster.predict(design, raw_score=True, num_iteration=num_iteration)
        return self.offset_coef * design[:, -1] + raw

    def _prediction(self, margin: np.ndarray, race_id, ln_q) -> GBMPrediction:
        ln_q = np.asarray(ln_q, dtype=float)
        codes, n_races = _codes(race_id)
        d = margin - ln_q
        f = d - (np.bincount(codes, weights=d, minlength=n_races) / np.bincount(codes))[codes]
        u = ln_q + f
        return GBMPrediction(p=_softmax(u, codes, n_races), f=f, u=u)

    def predict(self, X: pd.DataFrame, race_id, ln_q) -> GBMPrediction:
        return self._prediction(self._margin(X, ln_q), race_id, ln_q)

    def save(self, path) -> None:
        """One JSON file: the booster's model string, the offset coefficient, the features and
        the NaN mode."""
        state = {
            "offset_coef": self.offset_coef,
            "features": list(self.features),
            "native_nan": self.native_nan,
            "booster": self.booster.model_to_string(),
        }
        Path(path).write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, path) -> GBMSoftmax:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            booster=lgb.Booster(model_str=state["booster"]),
            offset_coef=float(state["offset_coef"]),
            features=tuple(state["features"]),
            native_nan=bool(state["native_nan"]),
        )


def fit_gbm_softmax(
    X: pd.DataFrame,
    race_id,
    won,
    ln_q,
    *,
    num_boost_round: int,
    params: Mapping[str, Any] | None = None,
    native_nan: bool = False,
) -> GBMSoftmax:
    """Boost `num_boost_round` trees on the within-race softmax objective over b * ln q, b the
    in-sample condlogit fit on ln q alone. `params` override `DEFAULT_PARAMS`."""
    if num_boost_round < 0:
        raise ValueError(f"num_boost_round must be at least 0, got {num_boost_round}")
    columns = tuple(X.columns)
    if LN_Q in columns:
        raise ValueError(f"{LN_Q!r} is added by the model; it cannot be a column of X")
    design = _design(X, columns, ln_q, native_nan)
    race_id = np.asarray(race_id)
    won = np.asarray(won, dtype=bool)
    if not (len(race_id) == len(won) == len(design)):
        raise ValueError("X, race_id, won and ln_q must have one entry per row")
    codes, n_races = _codes(race_id)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        return _gradients(preds, won, codes, n_races, HESSIAN_FLOOR)

    return _boost(design, columns, race_id, won, objective, num_boost_round, params, native_nan)


def fit_gbm_plackett_luce(
    X: pd.DataFrame,
    race_id,
    finish,
    ln_q,
    *,
    num_boost_round: int,
    params: Mapping[str, Any] | None = None,
    native_nan: bool = True,
    stage_weights: Sequence[float] = PL_STAGE_WEIGHTS,
) -> GBMSoftmax:
    """`fit_gbm_softmax` on the top-3 down-weighted Plackett-Luce objective (module docstring):
    `finish` one finishing position per row (NaN unknown), b the condlogit fit on ln q of the
    winners (finish == 1), NaN handed to LightGBM by default."""
    if num_boost_round < 0:
        raise ValueError(f"num_boost_round must be at least 0, got {num_boost_round}")
    columns = tuple(X.columns)
    if LN_Q in columns:
        raise ValueError(f"{LN_Q!r} is added by the model; it cannot be a column of X")
    design = _design(X, columns, ln_q, native_nan)
    race_id = np.asarray(race_id)
    finish = np.asarray(finish, dtype=float)
    if not (len(race_id) == len(finish) == len(design)):
        raise ValueError("X, race_id, finish and ln_q must have one entry per row")
    codes, n_races = _codes(race_id)
    weights = tuple(float(w) for w in stage_weights)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        _, g, h, scored = _pl_terms(preds, finish, codes, n_races, weights)
        return g, np.where(scored, np.maximum(h, HESSIAN_FLOOR), 0.0)

    return _boost(
        design, columns, race_id, finish == 1, objective, num_boost_round, params, native_nan
    )


def _boost(
    design: np.ndarray,
    columns: tuple[str, ...],
    race_id: np.ndarray,
    won: np.ndarray,
    objective: Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]],
    num_boost_round: int,
    params: Mapping[str, Any] | None,
    native_nan: bool,
) -> GBMSoftmax:
    """Boost `num_boost_round` trees on `objective` over b * ln q, b the condlogit fit on ln q of
    the `won` rows."""
    ln_q = design[:, -1]
    b = float(fit_conditional_logit(ln_q[:, None], race_id, won).coef[0])

    merged = {**DEFAULT_PARAMS, **(params or {}), **_FIXED_PARAMS}
    # Generic names: LightGBM refuses some characters in feature names; ours stay in `features`.
    names = [f"f{j}" for j in range(design.shape[1])]
    dataset = lgb.Dataset(
        design, init_score=b * ln_q, feature_name=names, params=merged, free_raw_data=False
    )
    booster = lgb.Booster(params=merged, train_set=dataset)
    for _ in range(num_boost_round):
        booster.update(fobj=objective)
    return GBMSoftmax(
        booster=booster, offset_coef=b, features=(*columns, LN_Q), native_nan=native_nan
    )


# ---------------------------------------------------------------------------------------------
# The rounds
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RoundsFit:
    """The test predictions, the chosen rounds, the inner CV loss per grid value and the refit."""

    p: np.ndarray
    rounds: int
    cv_loss: dict[int, float]
    model: GBMSoftmax


def _winner_loss_sum(p: np.ndarray, race_id, won: np.ndarray) -> tuple[float, int]:
    """The sum over races with a winner of -sum over winners of (1/k) ln p, and their count."""
    codes, n_races = _codes(race_id)
    k = np.bincount(codes, weights=won.astype(float), minlength=n_races)
    terms = np.where(won, -np.log(np.where(won, p, 1.0)) / np.where(won, k[codes], 1.0), 0.0)
    return float(terms.sum()), int((k > 0).sum())


def fit_rounds(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    features: Sequence[str],
    rounds_grid: Sequence[int],
    inner_splits: int,
    embargo_days: int,
    params: Mapping[str, Any] | None = None,
    native_nan: bool = False,
) -> RoundsFit:
    """Pick the rounds from `rounds_grid` by the pooled winner log loss over the inner
    chronological folds of `train` (`training_span.inner_folds`), refit on all of `train` at that
    count and predict `test`. `test` is read only by that final predict. Ties go to fewer rounds."""
    grid = sorted({int(r) for r in rounds_grid})
    if not grid or grid[0] < 0:
        raise ValueError(f"rounds_grid must hold counts of at least 0, got {list(rounds_grid)}")
    features = list(features)
    totals = dict.fromkeys(grid, 0.0)
    n_races = 0
    for fit_rows, val_rows in inner_folds(
        train["race_date"], n_splits=inner_splits, embargo_days=embargo_days
    ):
        inner, val = train.iloc[fit_rows], train.iloc[val_rows]
        model = fit_gbm_softmax(
            inner[features],
            inner["race_id"].to_numpy(),
            inner["won"].to_numpy(),
            np.log(inner["q"].to_numpy(dtype=float)),
            num_boost_round=grid[-1],
            params=params,
            native_nan=native_nan,
        )
        ln_q = np.log(val["q"].to_numpy(dtype=float))
        race_id, won = val["race_id"].to_numpy(), val["won"].to_numpy(dtype=bool)
        for r in grid:
            margin = model._margin(val[features], ln_q, num_iteration=r)
            p = model._prediction(margin, race_id, ln_q).p
            loss, races = _winner_loss_sum(p, race_id, won)
            totals[r] += loss
        n_races += races
    if n_races == 0:
        raise ValueError("the inner validation folds hold no race with a winner")
    cv_loss = {r: totals[r] / n_races for r in grid}
    rounds = min(grid, key=lambda r: (cv_loss[r], r))

    model = fit_gbm_softmax(
        train[features],
        train["race_id"].to_numpy(),
        train["won"].to_numpy(),
        np.log(train["q"].to_numpy(dtype=float)),
        num_boost_round=rounds,
        params=params,
        native_nan=native_nan,
    )
    p = model.predict(test[features], test["race_id"].to_numpy(), np.log(test["q"].to_numpy(float)))
    return RoundsFit(p=p.p, rounds=rounds, cv_loss=cv_loss, model=model)
