"""The final-odds forecast (#1293, epic #1185): D1 (A)'s price half, a residual on the random walk.

The random walk (#1135's winner) says the final Win share is the share on the board at d. The
forecast models the residual y = ln q_final - ln q_d, so predicting 0 is exactly the board.

- `LATE_TIER_START` (2020-09-26): the late tier (and every Team-Nave-only feature) exists from this
  race date; before it the store holds it as `source_not_yet_existing`, never a value.
- `ln_final_share(final_odds, race_id)`: per runner ln q_final, q_final = (1/O) / sum (1/O) over the
  race's runners priced at the close (a finite O > 0); a runner without such a price gets NaN.
- `ln_share_at_d(frame, decision)`: the Win ln share on the board out by d: `win_ln_share_t10` at
  T-10, `win_ln_share_t3` at T-3; at BET (post - 66 s) `win_ln_share_t5 + win_phase_t5_d` where both
  are finite (the late tier), else `win_ln_share_t2` (before 2020-09-26 JRA-VAN's carried last
  board), else NaN. Not renormalised: a scratch after d is information after d.
- `after_d(feature, decision)`: whether a store feature names a grid point `t<k>` (a whole
  `_`-separated token) whose k minutes before post fall after d (`features.store.decision_offset`).
- `log_score(y, mu, sigma)`: the Gaussian log density of y under N(mu, sigma^2).
- `fit_residual(model, train, test, ...)` -> `ResidualFit`: the predicted residual on `test`.
  "ridge": a linear ridge with an unpenalised intercept. Each numeric feature takes its declared
  fill (`fills`, `features.registry.Fill` values; fold mean by default: fold_mean, median, race_mean
  (the race's present mean in the frame transformed, else the training median) or native_nan) and,
  except native_nan, a missing flag; a value column is centred and scaled by its present training
  values, so a missing value sits at the fill and a column held by few rows (the late tier) is
  learned from them alone and shrinks in proportion to them; flags and one-hot levels of a
  categorical (string) feature are centred, not scaled, so a rare one shrinks with its rarity. The
  `late_features` columns and everything built from them take the penalty times `late_factor`.
  "gbm": LightGBM L2 regression on the raw features (native NaN, categoricals native), `params`
  over `GBM_DEFAULTS`; the grid holds boosting rounds. The grid value is chosen by the pooled
  inner-CV squared error on `training_span.inner_folds` of the fitting rows (every transform fitted
  on the inner training rows), then refitted on all of them. The fitting rows are `train`'s rows
  with a finite residual; `target="win"` keeps its winners only (`won`, dead heats' co-winners each)
  and still predicts every test row: E[ln q_final | the runner wins, info at d] - ln q_d. `sigma`
  is the root mean squared training error of the refit over the fitting rows, as the random walk's
  sd is the root mean square of y over them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.features.store import decision_offset
from horsetrack.countries.japan.studies.training_span import inner_folds

LATE_TIER_START = date(2020, 9, 26)
DECISIONS = ("T-10", "T-3", "BET")
MODELS = ("ridge", "gbm")
TARGETS = ("share", "win")
GBM_DEFAULTS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 50,
    "seed": 0,
}
_GBM_FIXED = {
    "objective": "regression",
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
}
_GRID_POINT = re.compile(r"t([0-9]+)")
_CHUNK = 20_000  # rows per design chunk of the ridge
_TOP = 15  # features listed by weight per fit


# ---------------------------------------------------------------------------------------------
# The target, the board at d and the score
# ---------------------------------------------------------------------------------------------


def ln_final_share(final_odds: Any, race_id: Any) -> np.ndarray:
    """ln q_final per runner, renormalised over its race's runners priced at the close."""
    odds = np.asarray(final_odds, dtype=float)
    priced = np.isfinite(odds) & (odds > 0)
    inv = np.where(priced, 1.0 / np.where(priced, odds, 1.0), 0.0)
    codes = pd.factorize(np.asarray(race_id, dtype=object))[0]
    total = np.bincount(codes, weights=inv)[codes]
    out = np.full(len(odds), np.nan)
    out[priced] = np.log(inv[priced] / total[priced])
    return out


def _column(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy(dtype=float)


def ln_share_at_d(frame: pd.DataFrame, decision: str) -> np.ndarray:
    """The random walk's level: the Win ln share on the board out by d (module docstring)."""
    if decision == "T-10":
        return _column(frame, "win_ln_share_t10")
    if decision == "T-3":
        return _column(frame, "win_ln_share_t3")
    if decision == "BET":
        late = _column(frame, "win_ln_share_t5") + _column(frame, "win_phase_t5_d")
        return np.where(np.isfinite(late), late, _column(frame, "win_ln_share_t2"))
    raise ValueError(f"no decision {decision!r}: the decisions are {DECISIONS}")


def after_d(feature: str, decision: str) -> bool:
    """Whether `feature` needs a board after d at `decision` (module docstring)."""
    if decision not in DECISIONS:
        raise ValueError(f"no decision {decision!r}: the decisions are {DECISIONS}")
    offset = decision_offset(decision).total_seconds()
    points = (_GRID_POINT.fullmatch(token) for token in feature.split("_"))
    return any(int(m.group(1)) * 60 < offset for m in points if m)


def log_score(y: Any, mu: Any, sigma: Any) -> np.ndarray:
    """The Gaussian log density of y under N(mu, sigma^2); higher is better."""
    y, mu, sigma = (np.asarray(v, dtype=float) for v in (y, mu, sigma))
    return -0.5 * np.log(2.0 * np.pi) - np.log(sigma) - 0.5 * ((y - mu) / sigma) ** 2


# ---------------------------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Inputs:
    """One frame's inputs: numeric values (float32), categorical codes against the fitting rows'
    levels (-1: missing or unseen) and, for race_mean columns, the race's present mean per row."""

    values: np.ndarray
    codes: np.ndarray
    race_mean: np.ndarray


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series.dtype)  # bool included; strings are categorical


def _matrix(frame: pd.DataFrame, columns: Sequence[str], rows: np.ndarray | None) -> np.ndarray:
    n = len(frame) if rows is None else len(rows)
    out = np.empty((n, len(columns)), dtype=np.float32)
    for j, c in enumerate(columns):
        values = frame[c].to_numpy(dtype=np.float32, na_value=np.nan)
        out[:, j] = values if rows is None else values[rows]
    return out


def _race_means(frame: pd.DataFrame, columns: Sequence[str], rows: np.ndarray | None) -> np.ndarray:
    """Per row (of `rows`) the mean of its race's present values in `frame`, NaN when none."""
    n = len(frame) if rows is None else len(rows)
    out = np.empty((n, len(columns)), dtype=np.float32)
    if not columns:
        return out
    codes = pd.factorize(np.asarray(frame["race_id"], dtype=object))[0]
    picked = codes if rows is None else codes[rows]
    for j, c in enumerate(columns):
        x = frame[c].to_numpy(dtype=float, na_value=np.nan)
        present = np.isfinite(x)
        sums = np.bincount(codes, weights=np.where(present, x, 0.0))
        counts = np.bincount(codes, weights=present.astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = (sums / counts)[picked]
    return out


def _inputs(
    frame: pd.DataFrame,
    rows: np.ndarray | None,
    numeric: Sequence[str],
    categorical: Sequence[str],
    levels: Mapping[str, np.ndarray],
    race_mean: Sequence[str],
) -> _Inputs:
    n = len(frame) if rows is None else len(rows)
    codes = np.empty((n, len(categorical)), dtype=np.int32)
    for j, c in enumerate(categorical):
        values = np.asarray(frame[c].astype(object), dtype=object)
        all_codes = pd.Categorical(values, categories=levels[c]).codes
        codes[:, j] = all_codes if rows is None else all_codes[rows]
    return _Inputs(
        values=_matrix(frame, numeric, rows),
        codes=codes,
        race_mean=_race_means(frame, race_mean, rows),
    )


def _levels(frame: pd.DataFrame, rows: np.ndarray, categorical: Sequence[str]) -> dict:
    out = {}
    for c in categorical:
        values = pd.Series(np.asarray(frame[c].astype(object), dtype=object)[rows]).dropna()
        out[c] = np.array(sorted({str(v) for v in values}), dtype=object)
    return out


# ---------------------------------------------------------------------------------------------
# The ridge
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Design:
    """The ridge's design, every statistic from one set of fitting rows (module docstring)."""

    keep: np.ndarray  # numeric positions kept as value columns
    center: np.ndarray
    scale: np.ndarray
    fill: np.ndarray  # the fill per kept column, in raw units
    race_pos: np.ndarray  # positions among `keep` filled by their race mean
    race_src: np.ndarray  # those columns' positions in `_Inputs.race_mean`
    flag_pos: np.ndarray  # numeric positions with a missing flag
    flag_center: np.ndarray
    dummies: tuple[tuple[int, np.ndarray, np.ndarray], ...]  # (cat position, levels, centres)
    sources: tuple[str, ...]  # the feature each design column is built from (intercept: "")

    def __call__(self, x: _Inputs, rows: np.ndarray) -> np.ndarray:
        block = x.values[rows]
        values = block[:, self.keep].astype(np.float64)
        missing = np.isnan(values)
        fill = np.broadcast_to(self.fill, values.shape).copy()
        if len(self.race_pos):
            race = x.race_mean[rows][:, self.race_src].astype(np.float64)
            fill[:, self.race_pos] = np.where(np.isnan(race), fill[:, self.race_pos], race)
        parts = [
            np.ones((len(rows), 1)),
            (np.where(missing, fill, values) - self.center) / self.scale,
            np.isnan(block[:, self.flag_pos]) - self.flag_center,
        ]
        for pos, levels, centres in self.dummies:
            codes = x.codes[rows, pos]
            parts.append((codes[:, None] == np.arange(len(levels))) - centres)
        return np.hstack(parts)


def _design(
    x: _Inputs,
    rows: np.ndarray,
    numeric: Sequence[str],
    categorical: Sequence[str],
    levels: Mapping[str, np.ndarray],
    fills: Sequence[Fill],
    race_cols: Sequence[str],
) -> _Design:
    """The design's statistics from the inputs' `rows` (module docstring)."""
    p = len(numeric)
    count, total, square, missing = np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p)
    for start in range(0, len(rows), _CHUNK):
        chunk = x.values[rows[start : start + _CHUNK]].astype(np.float64)
        absent = np.isnan(chunk)
        chunk = np.where(absent, 0.0, chunk)
        count += (~absent).sum(axis=0)
        missing += absent.sum(axis=0)
        total += chunk.sum(axis=0)
        square += (chunk**2).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        sd = np.sqrt(np.maximum(square / count - mean**2, 0.0))
    keep = np.flatnonzero((count >= 2) & (sd > 1e-12 * np.maximum(1.0, np.abs(mean))))
    fill = mean[keep].copy()
    race_pos, race_src = [], []
    for k, j in enumerate(keep):
        if fills[j] in (Fill.MEDIAN, Fill.RACE_MEAN):
            column = x.values[rows, j]
            fill[k] = float(np.median(column[~np.isnan(column)]))
        if fills[j] is Fill.RACE_MEAN:
            race_pos.append(k)
            race_src.append(list(race_cols).index(numeric[j]))
    share = missing / max(len(rows), 1)
    flagged = np.array([f is not Fill.NATIVE_NAN for f in fills], dtype=bool)
    flag_pos = np.flatnonzero(flagged & (share > 0) & (share < 1))
    dummies, dummy_sources = [], []
    for pos, c in enumerate(categorical):
        codes = x.codes[rows, pos]
        freq = np.bincount(codes[codes >= 0], minlength=len(levels[c])) / max(len(rows), 1)
        if len(levels[c]):
            dummies.append((pos, levels[c], freq))
            dummy_sources += [c] * len(levels[c])
    sources = (
        "",
        *(numeric[j] for j in keep),
        *(numeric[j] for j in flag_pos),
        *dummy_sources,
    )
    return _Design(
        keep=keep,
        center=mean[keep],
        scale=sd[keep],
        fill=fill,
        race_pos=np.array(race_pos, dtype=int),
        race_src=np.array(race_src, dtype=int),
        flag_pos=flag_pos,
        flag_center=share[flag_pos],
        dummies=tuple(dummies),
        sources=sources,
    )


def _gram(design: _Design, x: _Inputs, y: np.ndarray, rows: np.ndarray):
    m = len(design.sources)
    gram, cross, yy = np.zeros((m, m)), np.zeros(m), 0.0
    for start in range(0, len(rows), _CHUNK):
        part = rows[start : start + _CHUNK]
        d = design(x, part)
        gram += d.T @ d
        cross += d.T @ y[part]
        yy += float(y[part] @ y[part])
    return gram, cross, yy


def _solve(gram: np.ndarray, cross: np.ndarray, penalty: np.ndarray, ridge: float) -> np.ndarray:
    return np.linalg.solve(gram + np.diag(ridge * penalty), cross)


def _penalty(design: _Design, late: set[str], late_factor: float) -> np.ndarray:
    return np.array(
        [0.0 if s == "" else (late_factor if s in late else 1.0) for s in design.sources]
    )


def _predict(design: _Design, x: _Inputs, rows: np.ndarray, coef: np.ndarray) -> np.ndarray:
    out = np.empty((len(rows), *coef.shape[1:]))
    for start in range(0, len(rows), _CHUNK):
        out[start : start + _CHUNK] = design(x, rows[start : start + _CHUNK]) @ coef
    return out


def _weights(sources: Sequence[str], values: np.ndarray) -> tuple[tuple[str, float], ...]:
    """The largest per-feature weights (the sum over the feature's design columns)."""
    totals: dict[str, float] = {}
    for s, v in zip(sources, values, strict=True):
        if s:
            totals[s] = totals.get(s, 0.0) + float(v)
    ranked = sorted(totals.items(), key=lambda kv: -kv[1])[:_TOP]
    return tuple((k, float(v)) for k, v in ranked)


# ---------------------------------------------------------------------------------------------
# The GBM
# ---------------------------------------------------------------------------------------------


def _gbm_matrix(x: _Inputs, rows: np.ndarray | None = None) -> np.ndarray:
    values = x.values if rows is None else x.values[rows]
    codes = x.codes if rows is None else x.codes[rows]
    if not codes.shape[1]:
        return values
    return np.hstack([values, np.where(codes >= 0, codes, np.nan).astype(np.float32)])


def _boost(
    matrix: np.ndarray, y: np.ndarray, params: dict, rounds: int, categorical: list[int]
) -> lgb.Booster:
    dataset = lgb.Dataset(
        matrix,
        label=y,
        params=params,
        categorical_feature=categorical or "auto",
        free_raw_data=True,
    )
    return lgb.train(params, dataset, num_boost_round=rounds)


# ---------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ResidualFit:
    """The predicted residual per test row, the predictive sd of the residual (training rows
    only), the inner-CV loss per grid value and the chosen value, the fitting rows' count and the
    largest per-feature weights (ridge: |standardised coefficient|; gbm: split gain)."""

    residual: np.ndarray
    sigma: float
    cv_loss: dict
    choice: float | int
    n_fit: int = 0
    top: tuple[tuple[str, float], ...] = field(default_factory=tuple)


def _fills(numeric: Sequence[str], fills: Mapping[str, str] | None) -> list[Fill]:
    out = []
    for c in numeric:
        fill = Fill((fills or {}).get(c, Fill.FOLD_MEAN.value))
        if fill is Fill.NEUTRAL:
            raise ValueError(f"{c!r}: the neutral fill is not on this model's menu")
        out.append(fill)
    return out


def fit_residual(
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    features: Sequence[str],
    grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
    late_features: Sequence[str] = (),
    late_factor: float = 1.0,
    params: Mapping[str, Any] | None = None,
    target: str = "share",
    fills: Mapping[str, str] | None = None,
) -> ResidualFit:
    """The residual on the random walk predicted on `test`, fitted on `train` (module docstring)."""
    if model not in MODELS:
        raise ValueError(f"no model {model!r}: the models are {MODELS}")
    if target not in TARGETS:
        raise ValueError(f"no target {target!r}: the targets are {TARGETS}")
    if not len(grid):
        raise ValueError("the grid is empty")
    features = list(features)
    late = set(late_features)
    if late - set(features):
        raise ValueError(f"late features {sorted(late - set(features))} are not features")
    if not late_factor > 0:
        raise ValueError(f"late_factor must be positive, got {late_factor!r}")
    y_all = _column(train, "ln_final_share") - _column(train, "ln_share_d")
    ok = np.isfinite(y_all)
    if target == "win":
        ok &= train["won"].fillna(False).to_numpy(dtype=bool)
    rows = np.flatnonzero(ok)
    if not len(rows):
        raise ValueError("no training row with a finite residual")
    y = y_all[rows]
    numeric = [c for c in features if _is_numeric(train[c])]
    categorical = [c for c in features if c not in numeric]
    fill = _fills(numeric, fills)
    race_cols = [c for c, f in zip(numeric, fill, strict=True) if f is Fill.RACE_MEAN]
    levels = _levels(train, rows, categorical)
    xs = _inputs(train, rows, numeric, categorical, levels, race_cols)
    xt = _inputs(test, None, numeric, categorical, levels, race_cols)
    days = train["race_date"].iloc[rows].reset_index(drop=True)
    splits = inner_folds(days, n_splits=inner_splits, embargo_days=embargo_days)
    if model == "ridge":
        return _fit_ridge(
            xs,
            y,
            xt,
            splits,
            numeric,
            categorical,
            levels,
            fill,
            race_cols,
            late,
            late_factor,
            grid,
        )
    return _fit_gbm(xs, y, xt, splits, numeric, categorical, params, grid)


def _fit_ridge(
    xs, y, xt, splits, numeric, categorical, levels, fill, race_cols, late, factor, grid
):
    ridges = sorted({float(r) for r in grid}, reverse=True)  # ties go to the stronger penalty
    if ridges[-1] <= 0:
        raise ValueError(f"the ridge grid must hold positive penalties, got {list(grid)}")
    sse, n = np.zeros(len(ridges)), 0
    for inner, valid in splits:
        design = _design(xs, inner, numeric, categorical, levels, fill, race_cols)
        gram, cross, _ = _gram(design, xs, y, inner)
        penalty = _penalty(design, late, factor)
        coef = np.column_stack([_solve(gram, cross, penalty, r) for r in ridges])
        errors = y[valid][:, None] - _predict(design, xs, valid, coef)
        sse += (errors**2).sum(axis=0)
        n += len(valid)
    cv_loss = {r: float(s / n) for r, s in zip(ridges, sse, strict=True)}
    choice = min(cv_loss, key=cv_loss.get)
    every = np.arange(len(y))
    design = _design(xs, every, numeric, categorical, levels, fill, race_cols)
    gram, cross, yy = _gram(design, xs, y, every)
    coef = _solve(gram, cross, _penalty(design, late, factor), choice)
    mse = max((yy - 2.0 * coef @ cross + coef @ gram @ coef) / len(y), np.finfo(float).tiny)
    residual = _predict(design, xt, np.arange(len(xt.values)), coef)
    return ResidualFit(
        residual=residual,
        sigma=float(np.sqrt(mse)),
        cv_loss=cv_loss,
        choice=choice,
        n_fit=len(y),
        top=_weights(design.sources, np.abs(coef)),
    )


def _fit_gbm(xs, y, xt, splits, numeric, categorical, params, grid):
    rounds = sorted({int(r) for r in grid})  # ties go to fewer rounds
    if rounds[0] < 1:
        raise ValueError(f"the rounds grid must hold counts of at least 1, got {list(grid)}")
    merged = {**GBM_DEFAULTS, **(params or {}), **_GBM_FIXED}
    cats = list(range(len(numeric), len(numeric) + len(categorical)))
    sse, n = dict.fromkeys(rounds, 0.0), 0
    for inner, valid in splits:
        booster = _boost(_gbm_matrix(xs, inner), y[inner], merged, rounds[-1], cats)
        held = _gbm_matrix(xs, valid)
        for r in rounds:
            sse[r] += float(((y[valid] - booster.predict(held, num_iteration=r)) ** 2).sum())
        n += len(valid)
        del booster, held
    cv_loss = {r: sse[r] / n for r in rounds}
    choice = min(cv_loss, key=cv_loss.get)
    booster = _boost(_gbm_matrix(xs), y, merged, choice, cats)
    fitted = booster.predict(_gbm_matrix(xs))
    mse = max(float(np.mean((y - fitted) ** 2)), np.finfo(float).tiny)
    gain = booster.feature_importance(importance_type="gain")
    return ResidualFit(
        residual=np.asarray(booster.predict(_gbm_matrix(xt)), dtype=float),
        sigma=float(np.sqrt(mse)),
        cv_loss=cv_loss,
        choice=choice,
        n_fit=len(y),
        top=_weights([*numeric, *categorical], np.asarray(gain, dtype=float)),
    )
