"""Dedicated Place model (#1342, epic #1185): residual binary models on the 13-concept store
with exact per-race sum-to-K_r intercept normalization, compared paired against q_place, the
JRA stake-back-share post-race D5 dividend baseline, and #1307's Plackett-Luce P(top K_r).

Frozen family (`FAMILY_ID`, `japan-place-model-v3`), BET (primary) and T-3:
1. `place_ridge`: penalized logistic ridge on offset `b_hat * logit(q_place)` + 13-concept store,
   followed by unique per-race intercept shift `c_r` solving `sum_{i in r} sigma(c_r + m_i) = K_r`.
2. `place_gbm`: shallow LightGBM binary residual (`native_nan=True`, `rounds_grid` up to `600`,
   inner chronological CV) on offset `b_hat * logit(q_place)`, followed by exact sum-to-`K_r`.
3. `pl_top_k`: #1307's winning Plackett-Luce `P(top K_r)` (`p_top3` for 8+ runners, `p_top2` for
   5-7, no refit).
4. `blend_place_gbm_pl`: one-weight logit blend of `place_gbm` and `pl_top_k` (weight `w in [0, 1]`
   fitted strictly on earlier quarters' OOF rows), followed by exact sum-to-`K_r`.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.training_span import _days, inner_folds

VALID_DECISIONS = ("BET", "T-3", "T-10")

TICKET = 1342
FAMILY_ID = "japan-place-model-v3"
HYPOTHESIS_ID = "E1342"
ALL = wr.ALL
PLACE_PAYOUT_RATE = 0.80  # config/jra.yaml PLACE takeout 0.20 since 2014-06-07
_PROB_EPS = 1e-6

PLACE_RIDGE = "place_ridge"
PLACE_GBM = "place_gbm"
PL_TOP_K = "pl_top_k"
BLEND_GBM_PL = "blend_place_gbm_pl"
MEMBERS = (PLACE_RIDGE, PLACE_GBM, PL_TOP_K, BLEND_GBM_PL)
REFERENCES = ("q_place", "post_race_d5", "pl_top_k")

EXPORT_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "quarter",
    "k_places",
    "place_lo_d",
    "q_place",
    "p_place",
)

GBM_FIXED = {
    "objective": "binary",
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
}


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


def model_dir(decision: str) -> Path:
    """Export directory for OOF Place probabilities at `decision`."""
    return paths.data_dir() / "features" / "japan" / "models" / "place_model" / decision


def quarter_labels(race_date: Any) -> np.ndarray:
    """Quarter strings ('YYYYQn') aligned to `race_date`."""
    stamps = pd.DatetimeIndex(_days(race_date))
    return np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])


def places_paid_for_field(n_priced: int) -> int:
    """JRA Place rules: 3 for 8+ priced runners, 2 for 5-7, 0 (excluded) for <=4."""
    if n_priced >= 8:
        return 3
    if n_priced >= 5:
        return 2
    return 0


def logit(p: Any) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(arr / (1.0 - arr))


def sigmoid(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.where(
        arr >= 0,
        1.0 / (1.0 + np.exp(-np.clip(arr, -500, 500))),
        np.exp(np.clip(arr, -500, 500)) / (1.0 + np.exp(np.clip(arr, -500, 500))),
    )


# ---------------------------------------------------------------------------------------------
# Per-race sum-to-K_r solver, q_place anchor, and JRA stake-back-share post-race D5 baseline
# ---------------------------------------------------------------------------------------------


def _waterfill_scale(shares: np.ndarray, target_sum: float, cap: float = 1.0 - 1e-4) -> np.ndarray:
    """Scale nonnegative `shares` (sum=1) proportionally to sum to `target_sum` while staying
    strictly in (0, cap]. Equals exact `target_sum * shares` whenever max <= cap."""
    s = np.asarray(shares, dtype=float)
    n = len(s)
    if n == 0 or target_sum <= 0 or target_sum >= n * cap:
        return np.full(n, np.nan)
    scaled = target_sum * s
    if np.all(scaled <= cap) and np.all(scaled > 0):
        return scaled
    # Monotone bisection on multiplier alpha >= 0 solving sum(min(cap, alpha * s)) = target_sum
    s_pos = np.maximum(s, 1e-12)
    lo, hi = 0.0, float(cap / s_pos.min())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = float(np.minimum(cap, mid * s_pos).sum())
        if val < target_sum:
            lo = mid
        else:
            hi = mid
    return np.minimum(cap, 0.5 * (lo + hi) * s_pos)


def anchor_q_place(place_lo: Any, race_id: Any) -> tuple[np.ndarray, np.ndarray]:
    """Proportional de-vig of Place odds lower bounds per race, summing to K_r (3 for 8+, 2 for
    5-7, excluded/NaN with K=0 for <=4). Preserves within-race rank order."""
    lo = np.asarray(place_lo, dtype=float)
    rids = np.asarray(race_id, dtype=object)
    codes, uniques = pd.factorize(rids)
    n = len(lo)
    q_out = np.full(n, np.nan)
    k_out = np.zeros(n, dtype=int)

    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.cumsum(counts)[:-1]
    groups = np.split(order, starts) if len(uniques) > 1 else [order]
    for idx in groups:
        if len(idx) == 0:
            continue
        vals = lo[idx]
        ok = np.isfinite(vals) & (vals >= 1.0)
        n_ok = int(ok.sum())
        k = places_paid_for_field(n_ok)
        k_out[idx] = k
        if k == 0:
            continue
        inv = 1.0 / vals[ok]
        shares = inv / inv.sum()
        q_out[idx[ok]] = _waterfill_scale(shares, float(k))
    return q_out, k_out


def anchor_q_place_from_ln_share(
    place_ln_share: Any, race_id: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Proportional de-vig directly from the market store's `place_ln_share_d`."""
    ln_s = np.asarray(place_ln_share, dtype=float)
    rids = np.asarray(race_id, dtype=object)
    codes, uniques = pd.factorize(rids)
    n = len(ln_s)
    q_out = np.full(n, np.nan)
    k_out = np.zeros(n, dtype=int)

    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.cumsum(counts)[:-1]
    groups = np.split(order, starts) if len(uniques) > 1 else [order]
    for idx in groups:
        if len(idx) == 0:
            continue
        vals = ln_s[idx]
        ok = np.isfinite(vals)
        n_ok = int(ok.sum())
        k = places_paid_for_field(n_ok)
        k_out[idx] = k
        if k == 0:
            continue
        v = vals[ok]
        w = np.exp(v - v.max())
        shares = w / w.sum()
        q_out[idx[ok]] = _waterfill_scale(shares, float(k))
    return q_out, k_out


def solve_race_sum_constraint(margins: Any, *, target_sum: float) -> np.ndarray:
    """Solve unique per-race intercept shift c_r such that sum_i sigmoid(c_r + m_i) = target_sum.

    Uses safeguarded Newton-Raphson; strictly preserves within-race rank order and keeps every
    probability in (0, 1).
    """
    m = np.asarray(margins, dtype=float)
    n = len(m)
    if n == 0 or not (0.0 < target_sum < float(n)):
        return np.full(n, np.nan)
    ok = np.isfinite(m)
    if not ok.all():
        out = np.full(n, np.nan)
        n_ok = int(ok.sum())
        if 0.0 < target_sum < float(n_ok):
            out[ok] = solve_race_sum_constraint(m[ok], target_sum=target_sum)
        return out

    # Bracket [lo, hi] guaranteeing g(lo) < target_sum < g(hi)
    p_bar = target_sum / float(n)
    c0 = math.log(p_bar / (1.0 - p_bar))
    lo = float(c0 - m.max() - 1.0)
    hi = float(c0 - m.min() + 1.0)
    while float(sigmoid(lo + m).sum()) >= target_sum:
        lo -= 10.0
    while float(sigmoid(hi + m).sum()) <= target_sum:
        hi += 10.0

    c = 0.5 * (lo + hi)
    for _ in range(60):
        p = sigmoid(c + m)
        diff = float(p.sum()) - target_sum
        if abs(diff) < 1e-12:
            return p
        if diff < 0.0:
            lo = c
        else:
            hi = c
        deriv = float(np.sum(p * (1.0 - p)))
        if deriv > 1e-14:
            cand = c - diff / deriv
            if lo < cand < hi:
                c = cand
                continue
        c = 0.5 * (lo + hi)
    return sigmoid(c + m)


def normalize_by_race(margins: Any, race_id: Any, k_places: Any) -> np.ndarray:
    """Apply `solve_race_sum_constraint` per race using each race's K_r."""
    m = np.asarray(margins, dtype=float)
    rids = np.asarray(race_id, dtype=object)
    ks = np.asarray(k_places, dtype=int)
    out = np.full(len(m), np.nan)
    codes, uniques = pd.factorize(rids)
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.cumsum(counts)[:-1]
    groups = np.split(order, starts) if len(uniques) > 1 else [order]
    for idx in groups:
        if len(idx) == 0:
            continue
        k = int(ks[idx[0]])
        if k <= 0:
            continue
        out[idx] = solve_race_sum_constraint(m[idx], target_sum=float(k))
    return out


def recover_placer_shares_from_dividends(
    dividends: Any,
    *,
    rate: float = PLACE_PAYOUT_RATE,
    unit: float = 100.0,
    detruncate_yen: float = 0.0,
) -> np.ndarray:
    """Exact inversion of JRA's `stake_back_share` payout rule on the P placers' final dividends.

    Under `d_i = (D_i / unit) = rate * (1 + L / (P * s_i))` with `L = 1 - sum_S s_j`:
    `a_i = 1 / (P * (d_i / rate - 1))`, `L = 1 / (1 + sum_S a_j)`, `s_i = L * a_i`.
    """
    divs = np.asarray(dividends, dtype=float)
    p_count = len(divs)
    if p_count == 0 or not np.all(np.isfinite(divs)):
        return np.full(p_count, np.nan)
    d = (divs + float(detruncate_yen)) / float(unit)
    # Guard against floor-bound dividends where d <= rate (impossible under JRA min 1.1 > 0.8)
    excess = np.maximum(d / float(rate) - 1.0, 1e-6)
    a = 1.0 / (float(p_count) * excess)
    lost = 1.0 / (1.0 + float(a.sum()))
    return lost * a


def post_race_place_baseline(
    *,
    final_place_lo: Any,
    place_dividend: Any = None,
    placed: Any = None,
    race_id: Any,
    rate: float = PLACE_PAYOUT_RATE,
    unit: float = 100.0,
) -> np.ndarray:
    """Post-race D5 baseline from the closing Place board (`final_place_lo`) uniformly across all
    runners in a race (+0.05 half-step detruncation on the 0.1 display grid, no outcome-conditioned
    dividend substitution on placers only), normalized to sum to K_r via exact per-race sum-to-K_r
    logit shift."""
    del place_dividend, placed, unit
    lo = np.asarray(final_place_lo, dtype=float)
    rids = np.asarray(race_id, dtype=object)

    n = len(lo)
    out = np.full(n, np.nan)
    codes, uniques = pd.factorize(rids)
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.cumsum(counts)[:-1]
    groups = np.split(order, starts) if len(uniques) > 1 else [order]
    for idx in groups:
        if len(idx) == 0:
            continue
        lo_r = lo[idx]
        ok = np.isfinite(lo_r) & (lo_r >= 1.0)
        k = places_paid_for_field(int(ok.sum()))
        if k == 0:
            continue
        eff_odds = lo_r + 0.05  # half-step detruncation on 0.1 display grid
        raw_p = np.where(
            ok & np.isfinite(eff_odds) & (eff_odds > 0), float(rate) / eff_odds, np.nan
        )
        valid = np.isfinite(raw_p)
        if int(valid.sum()) <= k:
            continue
        margins = np.log(np.clip(raw_p[valid], _PROB_EPS, 1.0 - _PROB_EPS))
        margins = margins - np.log(1.0 - np.clip(raw_p[valid], _PROB_EPS, 1.0 - _PROB_EPS))
        out[idx[valid]] = solve_race_sum_constraint(margins, target_sum=float(k))
    return out


# ---------------------------------------------------------------------------------------------
# Binary logistic ridge, binary LightGBM residual, and OOF blend weight
# ---------------------------------------------------------------------------------------------


def _binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _fit_offset_slope(y: np.ndarray, logit_q: np.ndarray) -> tuple[float, float]:
    """Fit intercept a and slope b in P(placed) = sigmoid(a + b * logit(q_place))."""

    def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        z = a + b * logit_q
        p = sigmoid(z)
        loss = _binary_log_loss(y, p) + 1e-6 * (a * a + (b - 1.0) ** 2)
        diff = (p - y) / len(y)
        ga = float(diff.sum()) + 2e-6 * a
        gb = float(np.dot(diff, logit_q)) + 2e-6 * (b - 1.0)
        return loss, np.array([ga, gb])

    res = minimize(obj, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _fit_binary_ridge_coef(
    x: np.ndarray, y: np.ndarray, offset: np.ndarray, penalties: np.ndarray
) -> np.ndarray:
    """L2-penalised binary logistic regression with fixed `offset` and per-column `penalties`
    (column 0 intercept is unpenalised)."""
    n = len(y)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = offset + x @ w
        p = sigmoid(z)
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
        reg = 0.5 / n * float(np.dot(penalties, w * w))
        grad = (x.T @ (p - y)) / n + (penalties * w) / n
        return nll + reg, grad

    res = minimize(
        obj,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-9},
    )
    return res.x


def fit_place_ridge(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    features: Sequence[str],
    late_features: Sequence[str],
    ridge_grid: Sequence[float],
    late_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit penalized logistic ridge on offset b_hat * logit(q_place) + standardized numeric
    features + missing flags, then apply exact per-race sum-to-K_r normalization."""
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(train[c].dtype)]
    late_set = set(late_features)
    y_tr = train["placed"].to_numpy(dtype=float)
    lq_tr = logit(train["q_place"].to_numpy(dtype=float))
    lq_te = logit(test["q_place"].to_numpy(dtype=float))

    def build_design(
        fit_df: pd.DataFrame, apply_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        raw_fit = fit_df[num_cols].to_numpy(dtype=float, na_value=np.nan)
        raw_app = apply_df[num_cols].to_numpy(dtype=float, na_value=np.nan)
        cols_tr = [np.ones((len(fit_df), 1))]
        cols_te = [np.ones((len(apply_df), 1))]
        names = [""]
        for j, name in enumerate(num_cols):
            v = raw_fit[:, j]
            ok = np.isfinite(v)
            if ok.sum() < 2:
                continue
            mu = float(v[ok].mean())
            sd = float(v[ok].std())
            if sd <= 1e-12:
                continue
            va = raw_app[:, j]
            cols_tr.append(((np.where(ok, v, mu) - mu) / sd)[:, None])
            cols_te.append(((np.where(np.isfinite(va), va, mu) - mu) / sd)[:, None])
            names.append(name)
            miss_rate = float((~ok).mean())
            if 0.0 < miss_rate < 1.0:
                cols_tr.append(((~ok).astype(float) - miss_rate)[:, None])
                cols_te.append(((~np.isfinite(va)).astype(float) - miss_rate)[:, None])
                names.append(name)
        return np.hstack(cols_tr), np.hstack(cols_te), names

    days = train["race_date"].reset_index(drop=True)
    splits = inner_folds(days, n_splits=inner_splits, embargo_days=embargo_days)
    pairs = [
        (float(r), float(lr))
        for r in sorted({float(v) for v in ridge_grid}, reverse=True)
        for lr in sorted({float(v) for v in late_grid}, reverse=True)
        if lr >= r
    ]
    if not pairs:
        pairs = [(float(ridge_grid[0]), float(late_grid[0]))]

    losses = dict.fromkeys(pairs, 0.0)
    n_val = 0
    for inner, valid in splits:
        df_in = train.iloc[inner]
        df_va = train.iloc[valid]
        a_in, b_in = _fit_offset_slope(y_tr[inner], lq_tr[inner])
        off_in = a_in + b_in * lq_tr[inner]
        off_va = a_in + b_in * lq_tr[valid]
        x_in, x_va, col_names = build_design(df_in, df_va)
        is_late = np.array([c in late_set for c in col_names], dtype=bool)
        for r, lr in pairs:
            pen = np.where(is_late, lr, r)
            pen[0] = 0.0
            w = _fit_binary_ridge_coef(x_in, y_tr[inner], off_in, pen)
            margins = off_va + x_va @ w
            p_va = normalize_by_race(
                margins, df_va["race_id"].to_numpy(), df_va["k_places"].to_numpy()
            )
            losses[(r, lr)] += _binary_log_loss(y_tr[valid], p_va) * len(valid)
        n_val += len(valid)

    best_r, best_lr = min(pairs, key=lambda k: losses[k] / max(n_val, 1))
    a_all, b_all = _fit_offset_slope(y_tr, lq_tr)
    off_tr = a_all + b_all * lq_tr
    off_te = a_all + b_all * lq_te
    x_tr, x_te, col_names = build_design(train, test)
    is_late = np.array([c in late_set for c in col_names], dtype=bool)
    pen = np.where(is_late, best_lr, best_r)
    pen[0] = 0.0
    w = _fit_binary_ridge_coef(x_tr, y_tr, off_tr, pen)
    margins_te = off_te + x_te @ w
    p_te = normalize_by_race(margins_te, test["race_id"].to_numpy(), test["k_places"].to_numpy())
    return p_te, {
        "ridge": best_r,
        "late_ridge": best_lr,
        "offset_a": round(a_all, 4),
        "offset_b": round(b_all, 4),
        "n_fit": len(train),
    }


def _gbm_matrix(frame: pd.DataFrame, features: Sequence[str], lq: np.ndarray) -> np.ndarray:
    cols = [lq[:, None]]
    for c in features:
        s = frame[c]
        if pd.api.types.is_numeric_dtype(s.dtype):
            cols.append(s.to_numpy(dtype=np.float32, na_value=np.nan)[:, None])
        else:
            codes = (
                s.cat.codes.to_numpy(dtype=np.float32)
                if isinstance(s.dtype, pd.CategoricalDtype)
                else pd.Categorical(s).codes.astype(np.float32)
            )
            cols.append(np.where(codes < 0, np.nan, codes)[:, None])
    return np.hstack(cols).astype(np.float32)


def fit_place_gbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    features: Sequence[str],
    rounds_grid: Sequence[int],
    gbm_params: Mapping[str, Any],
    inner_splits: int,
    embargo_days: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shallow LightGBM binary residual (`native_nan=True`) on offset `b_hat * logit(q_place)`,
    rounds chosen by inner chronological CV, then exact per-race sum-to-K_r normalization."""
    import lightgbm as lgb

    rounds = sorted({int(r) for r in rounds_grid})
    y_tr = train["placed"].to_numpy(dtype=float)
    lq_tr = logit(train["q_place"].to_numpy(dtype=float))
    lq_te = logit(test["q_place"].to_numpy(dtype=float))
    x_tr_all = _gbm_matrix(train, features, lq_tr)
    x_te_all = _gbm_matrix(test, features, lq_te)
    params = {**gbm_params, **GBM_FIXED}

    days = train["race_date"].reset_index(drop=True)
    splits = inner_folds(days, n_splits=inner_splits, embargo_days=embargo_days)
    losses = dict.fromkeys(rounds, 0.0)
    n_val = 0
    for inner, valid in splits:
        a_in, b_in = _fit_offset_slope(y_tr[inner], lq_tr[inner])
        off_in = a_in + b_in * lq_tr[inner]
        off_va = a_in + b_in * lq_tr[valid]
        ds_in = lgb.Dataset(
            x_tr_all[inner], label=y_tr[inner], init_score=off_in, free_raw_data=False
        )
        booster = lgb.train(params, ds_in, num_boost_round=rounds[-1])
        df_va = train.iloc[valid]
        rids_va = df_va["race_id"].to_numpy()
        ks_va = df_va["k_places"].to_numpy()
        for r in rounds:
            raw = booster.predict(x_tr_all[valid], num_iteration=r, raw_score=True)
            p_va = normalize_by_race(off_va + raw, rids_va, ks_va)
            losses[r] += _binary_log_loss(y_tr[valid], p_va) * len(valid)
        n_val += len(valid)
        del booster, ds_in

    best_rounds = min(rounds, key=lambda r: (losses[r] / max(n_val, 1), r))
    a_all, b_all = _fit_offset_slope(y_tr, lq_tr)
    off_tr = a_all + b_all * lq_tr
    off_te = a_all + b_all * lq_te
    ds_all = lgb.Dataset(x_tr_all, label=y_tr, init_score=off_tr, free_raw_data=False)
    booster = lgb.train(params, ds_all, num_boost_round=best_rounds)
    raw_te = booster.predict(x_te_all, raw_score=True)
    p_te = normalize_by_race(
        off_te + raw_te, test["race_id"].to_numpy(), test["k_places"].to_numpy()
    )
    return p_te, {
        "rounds": int(best_rounds),
        "offset_a": round(a_all, 4),
        "offset_b": round(b_all, 4),
        "n_fit": len(train),
    }


def fit_place_blend_weight(oof: pd.DataFrame, quarter: str) -> float:
    """Fit 1-weight w in [0, 1] for `c_r + w*logit(p_gbm) + (1-w)*logit(p_pl)` strictly on
    earlier quarters (`< quarter`), minimizing normalized binary log loss."""
    prior = oof[oof["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no earlier OOF rows before {quarter}")
    ok = (
        np.isfinite(prior["p_gbm"].to_numpy(dtype=float))
        & np.isfinite(prior["p_pl"].to_numpy(dtype=float))
        & (prior["k_places"].to_numpy(dtype=int) > 0)
    )
    sub = prior.loc[ok]
    if sub.empty:
        raise ValueError(f"no valid earlier OOF rows before {quarter}")
    lg = logit(sub["p_gbm"].to_numpy(dtype=float))
    lp = logit(sub["p_pl"].to_numpy(dtype=float))
    y = sub["placed"].to_numpy(dtype=float)
    rids = sub["race_id"].to_numpy()
    ks = sub["k_places"].to_numpy(dtype=int)

    # Coarse grid + golden-section refinement on [0, 1] (1D smooth objective, fast & exact)
    grid = np.linspace(0.0, 1.0, 21)
    best_w, best_loss = 0.5, float("inf")
    for w in grid:
        p = normalize_by_race(w * lg + (1.0 - w) * lp, rids, ks)
        loss = _binary_log_loss(y, p)
        if loss < best_loss:
            best_loss = loss
            best_w = float(w)
    lo = max(0.0, best_w - 0.05)
    hi = min(1.0, best_w + 0.05)
    for _ in range(12):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        l1 = _binary_log_loss(y, normalize_by_race(m1 * lg + (1.0 - m1) * lp, rids, ks))
        l2 = _binary_log_loss(y, normalize_by_race(m2 * lg + (1.0 - m2) * lp, rids, ks))
        if l1 <= l2:
            hi = m2
        else:
            lo = m1
    return float(0.5 * (lo + hi))


# ---------------------------------------------------------------------------------------------
# Spec, scoring, calibration by band, and study orchestration
# ---------------------------------------------------------------------------------------------


def build_spec(
    *,
    decisions: Sequence[str],
    features: Sequence[str],
    late_features: Sequence[str],
    quarters: Sequence[str],
    embargo_days: int,
    ridge_grid: Sequence[float],
    late_grid: Sequence[float],
    rounds_grid: Sequence[int],
    gbm_params: Mapping[str, Any],
    inner_splits: int,
    odds_edges: Sequence[float],
    bootstrap: Mapping[str, Any],
    payout_rate: float,
    pl_ordering_ref: Mapping[str, Any],
) -> dict[str, Any]:
    decisions = list(decisions)
    if not decisions or any(d not in VALID_DECISIONS for d in decisions):
        raise ValueError(f"decisions must be subset of {VALID_DECISIONS}, got {decisions}")
    quarters = sorted(set(str(q) for q in quarters))
    if len(quarters) < 2:
        raise ValueError("need at least 2 quarters (burn-in + scored)")
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": decisions,
        "primary_decision": decisions[0],
        "members": list(MEMBERS),
        "references": list(REFERENCES),
        "variant_count": len(MEMBERS) * len(decisions),
        "quarters": quarters,
        "burn_in": quarters[0],
        "scored_quarters": quarters[1:],
        "embargo_days": int(embargo_days),
        "features": list(features),
        "late_features": list(late_features),
        "ridge_grid": [float(v) for v in ridge_grid],
        "late_grid": [float(v) for v in late_grid],
        "rounds_grid": [int(v) for v in rounds_grid],
        "gbm_params": dict(gbm_params),
        "inner_splits": int(inner_splits),
        "odds_edges": [float(e) for e in odds_edges],
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "payout_rate": float(payout_rate),
        "pl_ordering_ref": dict(pl_ordering_ref),
    }


@dataclass(frozen=True)
class PlaceStudyResult:
    predictions: pd.DataFrame
    comparison: pd.DataFrame
    calibration: pd.DataFrame
    fits: pd.DataFrame
    artifacts: pd.DataFrame
    variant_count: int


def _prepare_frame(frame: pd.DataFrame, *, payout_rate: float) -> pd.DataFrame:
    df = frame.copy()
    if "starter" in df.columns:
        df = df[df["starter"].fillna(True).to_numpy(dtype=bool)].copy()
    if "place_ln_share_d" in df.columns and df["place_ln_share_d"].notna().any():
        q_place, k_arr = anchor_q_place_from_ln_share(df["place_ln_share_d"], df["race_id"])
    else:
        q_place, k_arr = anchor_q_place(df["place_lo_d"], df["race_id"])
    df["q_place"] = q_place
    df["k_places"] = k_arr
    # Keep eligible Place races (k_places in {2, 3}, finite q_place)
    df = df[(df["k_places"] > 0) & np.isfinite(df["q_place"])].copy()
    df["q_post_d5"] = post_race_place_baseline(
        final_place_lo=df["final_place_lo"].to_numpy(dtype=float),
        place_dividend=df["place_dividend"].to_numpy(dtype=float),
        placed=df["placed"].to_numpy(dtype=bool),
        race_id=df["race_id"].to_numpy(),
        rate=payout_rate,
    )
    pl_top_k = np.where(
        df["k_places"].to_numpy(dtype=int) == 3,
        df["pl_p_top3"].to_numpy(dtype=float),
        df["pl_p_top2"].to_numpy(dtype=float),
    )
    df["p_pl_top_k"] = normalize_by_race(
        logit(pl_top_k), df["race_id"].to_numpy(), df["k_places"].to_numpy()
    )
    df = df.sort_values(["race_date", "race_id", "horse_id"], kind="stable").reset_index(drop=True)
    return df


def _fit_fold_job(
    member: str, decision: str, fold: Any, df: pd.DataFrame, spec: Mapping[str, Any]
) -> tuple[str, str, str, pd.DataFrame, dict[str, Any]]:
    from horsetrack.countries.japan.models import final_odds as fm

    t0 = time.monotonic()
    train = df.iloc[fold.train_idx]
    test = df.iloc[fold.test_idx]
    feats = [c for c in spec["features"] if not fm.after_d(c, decision)]
    late = [c for c in spec["late_features"] if c in feats]
    if member == PLACE_RIDGE:
        p, info = fit_place_ridge(
            train,
            test,
            features=feats,
            late_features=late,
            ridge_grid=spec["ridge_grid"],
            late_grid=spec["late_grid"],
            inner_splits=int(spec["inner_splits"]),
            embargo_days=int(spec["embargo_days"]),
        )
    else:
        p, info = fit_place_gbm(
            train,
            test,
            features=feats,
            rounds_grid=spec["rounds_grid"],
            gbm_params=spec["gbm_params"],
            inner_splits=int(spec["inner_splits"]),
            embargo_days=int(spec["embargo_days"]),
        )
    pred = pd.DataFrame(
        {
            "race_id": test["race_id"].to_numpy(),
            "horse_id": test["horse_id"].to_numpy(),
            f"p_{member}": p,
        }
    )
    fit_info = {
        "decision": decision,
        "member": member,
        "quarter": fold.quarter,
        "train_end": fold.train_end.isoformat(),
        **info,
        "seconds": round(time.monotonic() - t0, 2),
    }
    return decision, member, fold.quarter, pred, fit_info


def _race_loss_series(df: pd.DataFrame, p_col: str) -> tuple[pd.Series, pd.Series]:
    """Per-race mean binary log loss and per-race mean Brier score. Any race containing a
    non-finite prediction returns NaN for the whole race so paired comparisons stay strictly
    matched over identical starter sets."""
    y = df["placed"].to_numpy(dtype=float)
    raw_p = df[p_col].to_numpy(dtype=float)
    ok = np.isfinite(raw_p) & np.isfinite(y)
    p = np.where(ok, np.clip(raw_p, 1e-12, 1.0 - 1e-12), np.nan)
    ll = np.where(ok, -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)), np.nan)
    brier = np.where(ok, (y - p) ** 2, np.nan)
    tmp = pd.DataFrame({"race_id": df["race_id"].to_numpy(), "ll": ll, "brier": brier})
    g = tmp.groupby("race_id", sort=False).agg(
        ll=("ll", lambda s: float(s.mean()) if not s.isna().any() else np.nan),
        brier=("brier", lambda s: float(s.mean()) if not s.isna().any() else np.nan),
    )
    return g["ll"], g["brier"]


def _calibration_by_band(df: pd.DataFrame, edges: Sequence[float]) -> pd.DataFrame:
    odds = df["place_lo_d"].to_numpy(dtype=float)
    e = np.asarray(edges, dtype=float)
    bands = np.searchsorted(e, np.where(np.isfinite(odds), odds, np.inf), side="left")
    rows: list[dict[str, Any]] = []
    series_map = [("q_place", "q_place"), ("q_post_d5", "post_race_d5")] + [
        (f"p_{m}", m) for m in MEMBERS
    ]
    for col, label in series_map:
        p = df[col].to_numpy(dtype=float)
        y = df["placed"].to_numpy(dtype=float)
        for b in range(len(edges) + 1):
            m = (bands == b) & np.isfinite(p)
            n = int(m.sum())
            if n == 0:
                continue
            rows.append(
                {
                    "member": label,
                    "band": b,
                    "n_runners": n,
                    "mean_pred": float(p[m].mean()),
                    "mean_placed": float(y[m].mean()),
                    "diff": float(y[m].mean() - p[m].mean()),
                }
            )
    return pd.DataFrame(rows)


_FORK_CTX: dict[str, Any] = {}


def _fork_worker(task: tuple[str, str, Any]):
    d, m, fold = task
    d_o, m_o, q_o, pred, info = _fit_fold_job(
        m, d, fold, _FORK_CTX["prepared"][d], _FORK_CTX["spec"]
    )
    print(f"[#1342] {d_o} {m_o} {q_o} ({info['seconds']}s)", file=sys.stderr, flush=True)
    return d_o, m_o, q_o, pred, info


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> PlaceStudyResult:
    frozen = registry.frozen_spec(spec["family_id"])
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {spec['family_id']!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    decisions = list(spec["decisions"])
    quarters = list(spec["quarters"])
    scored_qs = [str(q) for q in spec["scored_quarters"]]
    scored_set = set(scored_qs)
    payout = float(spec["payout_rate"])
    boot = spec["bootstrap"]

    prepared: dict[str, pd.DataFrame] = {
        d: _prepare_frame(frames[d], payout_rate=payout) for d in decisions
    }

    from horsetrack.countries.japan.studies import final_odds as fs

    jobs: list[tuple[str, str, Any]] = []
    for d in decisions:
        folds = fs.outer_folds(
            prepared[d]["race_date"], quarters=quarters, embargo_days=int(spec["embargo_days"])
        )
        for member in (PLACE_RIDGE, PLACE_GBM):
            for fold in folds:
                jobs.append((d, member, fold))

    say(f"#1342: running {len(jobs)} Place fold fits with workers={workers}")
    by_dec_member: dict[tuple[str, str], list[pd.DataFrame]] = {}
    fit_rows: list[dict[str, Any]] = []
    if int(workers) > 1 and os.environ.get("HORSETRACK_MP_FORK") == "1" and sys.platform == "linux":
        _FORK_CTX["prepared"] = prepared
        _FORK_CTX["spec"] = spec
        by_key: dict[tuple[str, str, str], tuple[pd.DataFrame, dict[str, Any]]] = {}
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=int(workers), maxtasksperchild=1) as pool:
                for d_o, m_o, q_o, pred, info in pool.imap_unordered(_fork_worker, jobs):
                    by_key[(d_o, m_o, q_o)] = (pred, info)
        finally:
            _FORK_CTX.clear()
        for d, m, fold in jobs:
            pred, info = by_key[(d, m, fold.quarter)]
            by_dec_member.setdefault((d, m), []).append(pred)
            fit_rows.append(info)
    elif int(workers) > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = [
                pool.submit(_fit_fold_job, m, d, fold, prepared[d], spec) for d, m, fold in jobs
            ]
            for fut in futs:
                d, m, q, pred, info = fut.result()
                by_dec_member.setdefault((d, m), []).append(pred)
                fit_rows.append(info)
                say(f"[#1342] {d} {m} {q} ({info['seconds']}s)")
    else:
        for d, m, fold in jobs:
            d_o, m_o, q_o, pred, info = _fit_fold_job(m, d, fold, prepared[d], spec)
            by_dec_member.setdefault((d_o, m_o), []).append(pred)
            fit_rows.append(info)
            say(f"[#1342] {d_o} {m_o} {q_o} ({info['seconds']}s)")

    pred_parts: list[pd.DataFrame] = []
    comp_rows: list[dict[str, Any]] = []
    cal_parts: list[pd.DataFrame] = []
    artifact_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    for d in decisions:
        df = prepared[d]
        df["quarter"] = quarter_labels(df["race_date"])
        sub = df[df["quarter"].isin(quarters)].copy()
        for m in (PLACE_RIDGE, PLACE_GBM):
            m_df = pd.concat(by_dec_member[(d, m)], ignore_index=True)
            sub = sub.merge(m_df, on=["race_id", "horse_id"], how="left", validate="one_to_one")
        # Fit 1-weight logit blend strictly on earlier quarters
        blend_in = pd.DataFrame(
            {
                "quarter": sub["quarter"],
                "race_id": sub["race_id"],
                "k_places": sub["k_places"],
                "placed": sub["placed"],
                "p_gbm": sub[f"p_{PLACE_GBM}"],
                "p_pl": sub[f"p_{PL_TOP_K}"],
            }
        )
        p_blend = np.full(len(sub), np.nan)
        for q in quarters:
            mask = (sub["quarter"] == q).to_numpy()
            if q == spec["burn_in"]:
                continue
            w = fit_place_blend_weight(blend_in, q)
            lg = logit(sub.loc[mask, f"p_{PLACE_GBM}"].to_numpy(dtype=float))
            lp = logit(sub.loc[mask, f"p_{PL_TOP_K}"].to_numpy(dtype=float))
            p_blend[mask] = normalize_by_race(
                w * lg + (1.0 - w) * lp,
                sub.loc[mask, "race_id"].to_numpy(),
                sub.loc[mask, "k_places"].to_numpy(dtype=int),
            )
            fit_rows.append(
                {
                    "decision": d,
                    "member": BLEND_GBM_PL,
                    "quarter": q,
                    "blend_weight_gbm": round(w, 4),
                }
            )
        sub[f"p_{BLEND_GBM_PL}"] = p_blend
        sub["decision"] = d
        scored = sub[sub["quarter"].isin(scored_set)].reset_index(drop=True)
        pred_parts.append(scored)

        # Calibration by Place odds band
        cal = _calibration_by_band(scored, spec["odds_edges"])
        cal.insert(0, "decision", d)
        cal_parts.append(cal)

        # Paired comparisons on scored quarters against q_place, post_race_d5, pl_top_k
        ref_cols = {"q_place": "q_place", "post_race_d5": "q_post_d5", "pl_top_k": f"p_{PL_TOP_K}"}
        meeting = scored.groupby("race_id", sort=False)["meeting_id"].first()
        race_q = scored.groupby("race_id", sort=False)["quarter"].first()

        ref_losses = {rname: _race_loss_series(scored, rcol) for rname, rcol in ref_cols.items()}
        for member in MEMBERS:
            m_ll, m_br = _race_loss_series(scored, f"p_{member}")
            for rname, (r_ll, r_br) in ref_losses.items():
                gain_ll = (r_ll - m_ll).dropna()
                gain_br = (r_br - m_br).reindex(gain_ll.index).dropna()
                common = gain_ll.index.intersection(gain_br.index)
                gain_ll = gain_ll.reindex(common)
                gain_br = gain_br.reindex(common)
                rq = race_q.reindex(common).to_numpy()
                for period in (ALL, *scored_qs):
                    s_ll = gain_ll if period == ALL else gain_ll[rq == period]
                    s_br = gain_br if period == ALL else gain_br[rq == period]
                    row: dict[str, Any] = {
                        "decision": d,
                        "member": member,
                        "reference": rname,
                        "period": period,
                        "races": len(s_ll),
                        "meetings": int(meeting.reindex(s_ll.index).nunique()),
                    }
                    if len(s_ll):
                        iv = paired_bootstrap(
                            s_ll,
                            meeting,
                            n_boot=int(boot["n_boot"]),
                            level=float(boot["level"]),
                            seed=int(boot["seed"]),
                        )
                        row |= {
                            "gain": float(s_ll.mean()),
                            "lo": iv.lo,
                            "hi": iv.hi,
                            "brier_gain": float(s_br.mean()),
                        }
                    else:
                        row |= {
                            "gain": np.nan,
                            "lo": np.nan,
                            "hi": np.nan,
                            "brier_gain": np.nan,
                        }
                    comp_rows.append(row)

            # Export per-quarter OOF P(placed) for #1343 and #1346
            stem = f"{spec['family_id']}-{spec_hash[:16]}"
            for q in scored_qs:
                q_df = scored[scored["quarter"] == q]
                if q_df.empty:
                    continue
                folder = model_dir(d) / stem / q
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{member}-predictions.parquet"
                out_df = q_df[
                    [
                        "race_id",
                        "horse_id",
                        "race_date",
                        "quarter",
                        "k_places",
                        "place_lo_d",
                        "q_place",
                    ]
                ].copy()
                out_df["p_place"] = q_df[f"p_{member}"].to_numpy(dtype=float)
                out_df.to_parquet(path, index=False)
                artifact_rows.append(
                    {
                        "decision": d,
                        "member": member,
                        "quarter": q,
                        "rows": len(out_df),
                        "path": str(path),
                    }
                )

        # Registry records per member x decision (primary reference = q_place)
        comp_tmp = pd.DataFrame(comp_rows)
        for member in MEMBERS:
            m_rows = comp_tmp[
                (comp_tmp["decision"] == d)
                & (comp_tmp["member"] == member)
                & (comp_tmp["reference"] == "q_place")
            ]
            f_metrics: list[FoldMetric] = []
            for _, r in m_rows.iterrows():
                n_races = int(r["races"])
                val = float(r["gain"])
                if n_races == 0 or not np.isfinite(val):
                    continue
                fold_name = "development" if r["period"] == ALL else str(r["period"])
                lo = float(r["lo"]) if np.isfinite(r["lo"]) else None
                hi = float(r["hi"]) if np.isfinite(r["hi"]) else None
                f_metrics.append(
                    FoldMetric(
                        fold=fold_name,
                        metric="place_log_loss_gain",
                        value=val,
                        lo=lo,
                        hi=hi,
                        n=n_races,
                    )
                )
            records.append(
                RunRecord(
                    hypothesis_id=str(spec["hypothesis_id"]),
                    family_id=str(spec["family_id"]),
                    variant=f"{member}:{d}",
                    ticket=int(spec["ticket"]),
                    git_sha=git_sha,
                    data_builds=dict(data_builds or {}),
                    sources=tuple(sources),
                    fold_scheme=f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}",
                    components={"model": "place_model", "member": member},
                    params={"decision": d, "member": member},
                    metrics=tuple(f_metrics),
                    status="scored",
                )
            )

    registry.append_many(records)
    return PlaceStudyResult(
        predictions=pd.concat(pred_parts, ignore_index=True),
        comparison=pd.DataFrame(comp_rows),
        calibration=pd.concat(cal_parts, ignore_index=True),
        fits=pd.DataFrame(fit_rows),
        artifacts=pd.DataFrame(artifact_rows),
        variant_count=int(spec["variant_count"]),
    )
