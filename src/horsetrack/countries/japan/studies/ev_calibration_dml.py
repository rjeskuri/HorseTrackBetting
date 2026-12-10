"""Per-pool OOF EV post-calibration and cross-fitted DML confidence attribution (#1359, epic #1185).

Locked 4-pool candidate universe (owner decision 2026-12-10):
- `WIN` (80.0% payout rate, natural `T-3` horizon)
- `PLACE` (80.0% payout rate, natural `BET` horizon)
- `BRACKET_QUINELLA` (枠連, 77.5% payout rate, natural `T-3` horizon, `¥1,000` capacity dilution)
- `QUINELLA` (馬連, 77.5% payout rate, natural `BET` horizon)
(`WIDE`, `TRIO`, and `FORECAST` are strictly excluded.)

Components:
1. Per-pool strictly prior-quarter (`< quarter_k`) Empirical-Bayes shrunk Monotone PAV
   (Pool-Adjacent-Violators isotonic) post-calibrator mapping raw predicted `EV` to realized OOF
   gross return per ¥1 staked (`EV_cal`), bounded on thin tails and eliminating multi-combination
   winner's-curse over-optimism across pools.
2. Chronological 2-way cross-fitted Neyman-orthogonal Double/Debiased Machine Learning (DML) across
   the 13 feature concepts net of nonlinear market `ln q_d` controls (with 7-day D9 embargo and
   meeting-clustered influence-function standard errors), yielding causal per-runner and per-ticket
   orthogonal-alpha confidence scores `conf_dml`.
3. Per-quarter causal post-calibrated candidate parquet export (`EV_cal`, `SD_ticket`, `conf_dml`)
   under `$HORSETRACK_DATA_DIR/features/japan/models/ev_calibration_dml/{BET,T-3}/` and frozen
   45-variant family (`5 targets x 3 modes {raw_ev, cal_ev, cal_ev_dml} x 3 margins {0.04, 0.08,
   0.12}`) jointly tested with Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from arch.bootstrap import StepM

from horsetrack.core.eval import snooping
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1359
FAMILY_ID = "japan-ev-calibration-dml-v1"
HYPOTHESIS_ID = "E1359"
STAKE = wr.STAKE

LOCKED_POOLS = lft.LOCKED_POOLS
MULTIPOOL = lft.MULTIPOOL
TARGETS = (*LOCKED_POOLS, MULTIPOOL)
NATURAL_DECISION: dict[str, str] = {
    "WIN": "T-3",
    "BRACKET_QUINELLA": "T-3",
    "PLACE": "BET",
    "QUINELLA": "BET",
}

RAW_EV = "raw_ev"
CAL_EV = "cal_ev"
CAL_EV_DML = "cal_ev_dml"
MODES = (RAW_EV, CAL_EV, CAL_EV_DML)

DEFAULT_MARGINS = (0.04, 0.08, 0.12)
DEFAULT_PRIOR_WEIGHT = 50.0
DEFAULT_EMBARGO_DAYS = 7
DEFAULT_RIDGE_ALPHA = 100.0
MIN_EV_CAL = 0.05
MAX_EV_CAL = 1.75
BLOCK_SIZE = 5
STEPM_FWER = 0.05

FIXED_EV_EDGES = (
    0.65,
    0.75,
    0.82,
    0.88,
    0.94,
    0.98,
    1.01,
    1.04,
    1.07,
    1.10,
    1.13,
    1.17,
    1.22,
    1.30,
    1.45,
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class PoolEVCalibrator:
    pool: str
    quarter: str
    base_return: float
    knot_x: np.ndarray
    knot_y: np.ndarray

    def predict(self, ev_raw: Any) -> np.ndarray:
        arr = np.asarray(ev_raw, dtype=float)
        out = np.full(arr.shape, np.nan, dtype=float)
        ok = np.isfinite(arr)
        if not ok.any():
            return out
        if len(self.knot_x) == 0:
            out[ok] = np.clip(self.base_return, MIN_EV_CAL, MAX_EV_CAL)
            return out
        if len(self.knot_x) == 1:
            out[ok] = np.clip(float(self.knot_y[0]), MIN_EV_CAL, MAX_EV_CAL)
            return out
        interp_v = np.interp(arr[ok], self.knot_x, self.knot_y)
        out[ok] = np.clip(interp_v, MIN_EV_CAL, MAX_EV_CAL)
        return out


@dataclass(frozen=True)
class _ConceptHalfModel:
    cols: tuple[str, ...]
    means: np.ndarray
    stds: np.ndarray
    miss_cols: tuple[int, ...]
    w_dir: np.ndarray
    nuis_mean: np.ndarray
    nuis_std: np.ndarray
    gamma_w: np.ndarray


@dataclass(frozen=True)
class CrossFittedDMLModel:
    quarter: str
    attribution: pd.DataFrame
    concept_weights: dict[str, float]
    half_models: dict[str, tuple[_ConceptHalfModel, _ConceptHalfModel]]
    alpha_scale: float

    def score_runners(self, df: pd.DataFrame) -> np.ndarray:
        """Compute causal standardized orthogonal-alpha confidence `conf_dml` per priced runner."""
        n = len(df)
        if n == 0 or not self.half_models:
            return np.zeros(n, dtype=float)
        ln_q = pd.to_numeric(df["ln_q"], errors="coerce").to_numpy(dtype=float)
        priced = np.isfinite(ln_q)
        if not priced.any():
            return np.full(n, np.nan, dtype=float)
        sub = df.loc[priced]
        w_raw = _market_nuisance_matrix(sub)
        rids = sub["race_id"].astype(str).to_numpy()
        total = np.zeros(int(priced.sum()), dtype=float)
        active_any = False

        for concept, wt in self.concept_weights.items():
            if wt <= 0.0 or concept not in self.half_models:
                continue
            hm1, hm2 = self.half_models[concept]
            d1 = _eval_concept_half(sub, w_raw, hm1)
            d2 = _eval_concept_half(sub, w_raw, hm2)
            d_avg = _center_within_race(0.5 * (d1 + d2), rids)
            total += float(wt) * d_avg
            active_any = True

        out = np.full(n, np.nan, dtype=float)
        if not active_any or self.alpha_scale <= 1e-12:
            out[priced] = 0.0
            return out
        out[priced] = np.clip(total / float(self.alpha_scale), -5.0, 5.0)
        return out


@dataclass(frozen=True)
class EVCalibrationDMLResult:
    returns: pd.DataFrame
    calibration_diagnostics: pd.DataFrame
    dml_attribution: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    variant_count: int


def pav_isotonic(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted Pool-Adjacent-Violators (PAV) monotone non-decreasing isotonic regression."""
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=float)
    # Blocks stored as [weighted_sum, weight, start_idx, end_idx]
    blocks: list[list[float]] = []
    for i in range(n):
        wi = max(float(weights[i]), 1e-12)
        yi = float(y[i])
        blocks.append([wi * yi, wi, float(i), float(i)])
        while len(blocks) >= 2:
            b_prev = blocks[-2]
            b_curr = blocks[-1]
            if (b_prev[0] / b_prev[1]) <= (b_curr[0] / b_curr[1]) + 1e-15:
                break
            b_prev[0] += b_curr[0]
            b_prev[1] += b_curr[1]
            b_prev[3] = b_curr[3]
            blocks.pop()
    out = np.empty(n, dtype=float)
    for w_sum, w_tot, s_i, e_i in blocks:
        out[int(s_i) : int(e_i) + 1] = w_sum / w_tot
    return out


def fit_pool_ev_calibrator_oof(
    df: pd.DataFrame,
    *,
    quarter: str,
    pool: str,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> PoolEVCalibrator:
    """Fit an Empirical-Bayes shrunk Monotone PAV EV post-calibrator for `pool` strictly on
    quarters `< quarter`."""
    lft.validate_locked_pools(df)
    prior = df[(df["quarter"].astype(str) < str(quarter)) & (df["pool"].astype(str) == str(pool))]
    default_base = float(lft.POOL_RATES[str(pool)])
    if prior.empty:
        return PoolEVCalibrator(
            pool=str(pool),
            quarter=str(quarter),
            base_return=default_base,
            knot_x=np.array([0.80, 1.20], dtype=float),
            knot_y=np.array([default_base, default_base], dtype=float),
        )

    not_j = (
        ~prior["is_jump"].fillna(False).to_numpy(bool)
        if "is_jump" in prior.columns
        else np.ones(len(prior), dtype=bool)
    )
    not_f = (
        ~prior["floor_bound"].fillna(False).to_numpy(bool)
        if "floor_bound" in prior.columns
        else np.ones(len(prior), dtype=bool)
    )
    st = prior["starter"].to_numpy(bool)
    ref = (
        prior["refunded"].fillna(False).to_numpy(bool)
        if "refunded" in prior.columns
        else np.zeros(len(prior), dtype=bool)
    )
    ev_arr = prior["ev"].to_numpy(dtype=float)
    elig = not_j & not_f & st & (~ref) & np.isfinite(ev_arr) & (ev_arr > 0.0)
    sub = prior.loc[elig].reset_index(drop=True)
    if len(sub) < 20:
        return PoolEVCalibrator(
            pool=str(pool),
            quarter=str(quarter),
            base_return=default_base,
            knot_x=np.array([0.80, 1.20], dtype=float),
            knot_y=np.array([default_base, default_base], dtype=float),
        )

    x = sub["ev"].to_numpy(dtype=float)
    y = lft.settle_locked_tickets(sub, stake=100.0) / 100.0
    mu_base = float(np.clip(np.mean(y), 0.50, 0.95))

    q_edges = np.quantile(x, np.linspace(0.05, 0.95, 15))
    inner_edges = np.unique(np.concatenate([q_edges, np.asarray(FIXED_EV_EDGES, dtype=float)]))
    bins = np.searchsorted(inner_edges, x, side="right")

    w0 = max(float(prior_weight), 1.0)
    bx_list: list[float] = []
    by_list: list[float] = []
    bw_list: list[float] = []
    for b in range(len(inner_edges) + 1):
        m = bins == b
        nb = int(m.sum())
        if nb == 0:
            continue
        xb = float(np.mean(x[m]))
        yb = float(np.mean(y[m]))
        # Empirical-Bayes shrinkage toward prior-quarter pool base return on thin bins
        y_eb = (nb * yb + w0 * mu_base) / (nb + w0)
        bx_list.append(xb)
        by_list.append(float(np.clip(y_eb, MIN_EV_CAL, MAX_EV_CAL)))
        bw_list.append(float(nb))

    bx = np.asarray(bx_list, dtype=float)
    by = np.asarray(by_list, dtype=float)
    bw = np.asarray(bw_list, dtype=float)
    order = np.argsort(bx, kind="mergesort")
    bx, by, bw = bx[order], by[order], bw[order]
    g_hat = np.clip(pav_isotonic(by, bw), MIN_EV_CAL, MAX_EV_CAL)

    return PoolEVCalibrator(
        pool=str(pool),
        quarter=str(quarter),
        base_return=mu_base,
        knot_x=bx,
        knot_y=g_hat,
    )


def _center_within_race(vals: np.ndarray, race_ids: np.ndarray) -> np.ndarray:
    if len(vals) == 0:
        return vals
    s = pd.Series(vals)
    means = s.groupby(race_ids, sort=False).transform("mean").to_numpy(dtype=float)
    return vals - means


def _market_nuisance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Nonlinear market log-share & race-entropy nuisance basis `W(ln_q)`."""
    ln_q = pd.to_numeric(df["ln_q"], errors="coerce").to_numpy(dtype=float)
    ln_q_clean = np.clip(np.nan_to_num(ln_q, nan=-2.5), -12.0, 0.0)
    q_d = np.exp(ln_q_clean)
    rids = df["race_id"].astype(str).to_numpy()
    s_ln = pd.Series(ln_q_clean)
    ln_mean = s_ln.groupby(rids, sort=False).transform("mean").to_numpy(dtype=float)
    ln_c = ln_q_clean - ln_mean
    cnt = s_ln.groupby(rids, sort=False).transform("count").to_numpy(dtype=float)
    inv_n = 1.0 / np.maximum(cnt, 1.0)
    ent = (
        pd.Series(-q_d * ln_q_clean)
        .groupby(rids, sort=False)
        .transform("sum")
        .to_numpy(dtype=float)
    )
    return np.column_stack(
        [
            ln_q_clean,
            np.square(ln_q_clean),
            np.power(ln_q_clean, 3),
            q_d,
            ln_c,
            np.square(ln_c),
            inv_n,
            ent,
        ]
    )


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge `(X^T X + alpha I)^{-1} X^T y`."""
    p = x.shape[1]
    if p == 0 or len(x) == 0:
        return np.zeros(p, dtype=float)
    xtx = x.T @ x
    xtx.flat[:: p + 1] += float(alpha)
    xty = x.T @ y
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def _standardize_fit(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.mean(mat, axis=0)
    stds = np.std(mat, axis=0)
    stds = np.where(stds > 1e-8, stds, 1.0)
    return (mat - means) / stds, means, stds


def _build_concept_design_fit(
    df: pd.DataFrame, cols: Sequence[str]
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, np.ndarray, tuple[int, ...]]:
    kept_cols: list[str] = []
    raw_cols: list[np.ndarray] = []
    for c in cols:
        if c not in df.columns or c in ("ln_q", "q_d"):
            continue
        arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(arr).sum() < 10:
            continue
        kept_cols.append(c)
        raw_cols.append(arr)
    if not kept_cols:
        return (
            np.zeros((len(df), 0), dtype=float),
            (),
            np.zeros(0, dtype=float),
            np.ones(0, dtype=float),
            (),
        )
    means = np.empty(len(kept_cols), dtype=float)
    stds = np.empty(len(kept_cols), dtype=float)
    z_parts: list[np.ndarray] = []
    miss_parts: list[np.ndarray] = []
    miss_idxs: list[int] = []
    for j, arr in enumerate(raw_cols):
        fin = np.isfinite(arr)
        m_j = float(np.mean(arr[fin])) if fin.any() else 0.0
        s_j = float(np.std(arr[fin])) if fin.sum() >= 2 else 1.0
        if not np.isfinite(s_j) or s_j <= 1e-8:
            s_j = 1.0
        means[j] = m_j
        stds[j] = s_j
        zj = np.where(fin, np.clip((arr - m_j) / s_j, -8.0, 8.0), 0.0)
        z_parts.append(zj)
        miss = (~fin).astype(float)
        if 0.005 < float(miss.mean()) < 0.995:
            miss_idxs.append(j)
            miss_parts.append(miss)
    x_mat = np.column_stack([*z_parts, *miss_parts])
    return x_mat, tuple(kept_cols), means, stds, tuple(miss_idxs)


def _apply_concept_design(
    df: pd.DataFrame,
    cols: tuple[str, ...],
    means: np.ndarray,
    stds: np.ndarray,
    miss_cols: tuple[int, ...],
) -> np.ndarray:
    if not cols:
        return np.zeros((len(df), 0), dtype=float)
    z_parts: list[np.ndarray] = []
    raw_fin: list[np.ndarray] = []
    for j, c in enumerate(cols):
        arr = (
            pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            if c in df.columns
            else np.full(len(df), np.nan, dtype=float)
        )
        fin = np.isfinite(arr)
        raw_fin.append(fin)
        z_parts.append(np.where(fin, np.clip((arr - means[j]) / stds[j], -8.0, 8.0), 0.0))
    miss_parts = [(~raw_fin[j]).astype(float) for j in miss_cols]
    return np.column_stack([*z_parts, *miss_parts])


def _eval_concept_half(df: pd.DataFrame, w_raw: np.ndarray, hm: _ConceptHalfModel) -> np.ndarray:
    if not hm.cols or len(hm.w_dir) == 0:
        return np.zeros(len(df), dtype=float)
    x_mat = _apply_concept_design(df, hm.cols, hm.means, hm.stds, hm.miss_cols)
    d_pred = x_mat @ hm.w_dir
    w_std = (w_raw - hm.nuis_mean) / hm.nuis_std
    w_aug = np.column_stack([np.ones(len(df), dtype=float), w_std])
    return d_pred - (w_aug @ hm.gamma_w)


def fit_cross_fitted_dml_oof(
    runners_df: pd.DataFrame,
    *,
    quarter: str,
    concept_columns: Mapping[str, Sequence[str]],
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
) -> CrossFittedDMLModel:
    """Fit 2-way chronologically cross-fitted Neyman-orthogonal DML attribution and runner
    confidence weights strictly on prior folds `< quarter` (with calendar `embargo_days` gap)."""
    q_start = pd.Period(str(quarter), freq="Q").start_time
    cutoff = q_start - pd.Timedelta(days=int(embargo_days))

    r_dates = pd.to_datetime(runners_df["race_date"])
    ln_q_all = pd.to_numeric(runners_df["ln_q"], errors="coerce").to_numpy(dtype=float)
    st_mask = (
        runners_df["starter"].fillna(True).to_numpy(dtype=bool)
        if "starter" in runners_df.columns
        else np.ones(len(runners_df), dtype=bool)
    )
    elig = (
        (runners_df["quarter"].astype(str) < str(quarter)).to_numpy(dtype=bool)
        & (r_dates <= cutoff).to_numpy(dtype=bool)
        & np.isfinite(ln_q_all)
        & st_mask
    )
    train = runners_df.loc[elig].copy()
    if len(train) < 40:
        empty_attr = pd.DataFrame(
            [
                {
                    "quarter": str(quarter),
                    "concept": str(c),
                    "theta": 0.0,
                    "se_cluster": np.nan,
                    "t_stat": 0.0,
                    "partial_r2": 0.0,
                    "consensus_weight": 0.0,
                    "n_features": 0,
                }
                for c in concept_columns
            ]
        )
        return CrossFittedDMLModel(
            quarter=str(quarter),
            attribution=empty_attr,
            concept_weights={str(c): 0.0 for c in concept_columns},
            half_models={},
            alpha_scale=1.0,
        )

    train["race_date_ts"] = pd.to_datetime(train["race_date"])
    train = train.sort_values(
        ["race_date_ts", "race_id", "horse_id"], kind="mergesort"
    ).reset_index(drop=True)

    u_dates = np.sort(train["race_date_ts"].unique())
    if len(u_dates) >= 2:
        mid_dt = u_dates[len(u_dates) // 2]
        f1 = (train["race_date_ts"] < mid_dt).to_numpy(dtype=bool)
        if not f1.any() or f1.all():
            f1 = np.arange(len(train)) < (len(train) // 2)
    else:
        f1 = np.arange(len(train)) < (len(train) // 2)
    f2 = ~f1

    fin = pd.to_numeric(train["finish_pos"], errors="coerce").to_numpy(dtype=float)
    y_raw = (
        1.0 * (fin == 1).astype(float)
        + 0.5 * (fin == 2).astype(float)
        + 0.25 * (fin == 3).astype(float)
    )
    rids = train["race_id"].astype(str).to_numpy()
    meetings = train["meeting_id"].astype(str).to_numpy()
    w_all = _market_nuisance_matrix(train)

    # Cross-fit outcome residual y_tilde = Y - m_hat(W), centered within race
    y_tilde = np.zeros(len(train), dtype=float)
    y_in_res: dict[int, np.ndarray] = {}
    w_stats: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx_a, mask_a, mask_b in ((1, f1, f2), (2, f2, f1)):
        wa_std, m_w, s_w = _standardize_fit(w_all[mask_a])
        wa_aug = np.column_stack([np.ones(int(mask_a.sum()), dtype=float), wa_std])
        beta_y = _fit_ridge(wa_aug, y_raw[mask_a], alpha=1.0)
        y_in_res[idx_a] = _center_within_race(y_raw[mask_a] - (wa_aug @ beta_y), rids[mask_a])
        wb_std = (w_all[mask_b] - m_w) / s_w
        wb_aug = np.column_stack([np.ones(int(mask_b.sum()), dtype=float), wb_std])
        y_tilde[mask_b] = y_raw[mask_b] - (wb_aug @ beta_y)
        w_stats[idx_a] = (wa_aug, m_w, s_w)
    y_tilde = _center_within_race(y_tilde, rids)
    y_ss = float(np.sum(np.square(y_tilde)))

    m_codes, m_uniques = pd.factorize(meetings, sort=True)
    n_clusters = len(m_uniques)

    attr_rows: list[dict[str, Any]] = []
    half_models: dict[str, tuple[_ConceptHalfModel, _ConceptHalfModel]] = {}
    oof_d_by_c: dict[str, np.ndarray] = {}

    for concept_raw, cols in concept_columns.items():
        concept = str(concept_raw)
        d_tilde = np.zeros(len(train), dtype=float)
        hms: list[_ConceptHalfModel] = []
        n_feat = 0

        for idx_a, mask_a, mask_b in ((1, f1, f2), (2, f2, f1)):
            df_a = train.loc[mask_a]
            df_b = train.loc[mask_b]
            xa, k_cols, c_means, c_stds, m_idxs = _build_concept_design_fit(df_a, cols)
            n_feat = max(n_feat, len(k_cols))
            wa_aug, m_w, s_w = w_stats[idx_a]
            if xa.shape[1] == 0:
                hms.append(
                    _ConceptHalfModel(
                        cols=(),
                        means=np.zeros(0),
                        stds=np.ones(0),
                        miss_cols=(),
                        w_dir=np.zeros(0),
                        nuis_mean=m_w,
                        nuis_std=s_w,
                        gamma_w=np.zeros(wa_aug.shape[1]),
                    )
                )
                continue

            # Partial W out of X_g inside fold_a before fitting concept direction w_dir
            b_wx = _fit_ridge(wa_aug, xa, alpha=1.0)
            xa_perp = xa - (wa_aug @ b_wx)
            w_dir = _fit_ridge(xa_perp, y_in_res[idx_a], alpha=float(ridge_alpha))
            da_in = xa @ w_dir
            gamma_w = _fit_ridge(wa_aug, da_in, alpha=1.0)

            hm = _ConceptHalfModel(
                cols=k_cols,
                means=c_means,
                stds=c_stds,
                miss_cols=m_idxs,
                w_dir=w_dir,
                nuis_mean=m_w,
                nuis_std=s_w,
                gamma_w=gamma_w,
            )
            hms.append(hm)
            d_tilde[mask_b] = _eval_concept_half(df_b, w_all[mask_b], hm)

        d_tilde = _center_within_race(d_tilde, rids)
        oof_d_by_c[concept] = d_tilde
        if len(hms) == 2 and (hms[0].cols or hms[1].cols):
            half_models[concept] = (hms[0], hms[1])

        denom = float(np.sum(np.square(d_tilde)))
        if denom <= 1e-12 or y_ss <= 1e-12:
            attr_rows.append(
                {
                    "quarter": str(quarter),
                    "concept": concept,
                    "theta": 0.0,
                    "se_cluster": np.nan,
                    "t_stat": 0.0,
                    "partial_r2": 0.0,
                    "consensus_weight": 0.0,
                    "n_features": n_feat,
                }
            )
            continue

        num = float(np.sum(d_tilde * y_tilde))
        theta = num / denom
        psi = d_tilde * (y_tilde - theta * d_tilde)
        c_sums = np.bincount(m_codes, weights=psi, minlength=n_clusters)
        dof_scale = float(n_clusters) / max(float(n_clusters - 1), 1.0)
        var_theta = dof_scale * float(np.sum(np.square(c_sums))) / (denom * denom)
        se_c = float(np.sqrt(max(var_theta, 1e-24)))
        t_stat = float(theta / se_c) if se_c > 0.0 else 0.0
        p_r2 = float((num * num) / (denom * y_ss)) if theta > 0.0 else 0.0
        t_excess = max(0.0, t_stat - 1.0)
        wt = max(0.0, theta) * (t_excess * t_excess) / (1.0 + t_excess * t_excess)

        attr_rows.append(
            {
                "quarter": str(quarter),
                "concept": concept,
                "theta": float(theta),
                "se_cluster": se_c,
                "t_stat": t_stat,
                "partial_r2": p_r2,
                "consensus_weight": float(wt),
                "n_features": int(n_feat),
            }
        )

    # Fallback on tiny synthetic folds if every concept had 0 < t_stat <= 1.0
    if attr_rows and all(r["consensus_weight"] <= 0.0 for r in attr_rows):
        for r in attr_rows:
            if r["theta"] > 0.0 and r["t_stat"] > 0.0:
                ts = float(r["t_stat"])
                r["consensus_weight"] = float(r["theta"]) * (ts * ts) / (1.0 + ts * ts)

    c_weights = {str(r["concept"]): float(r["consensus_weight"]) for r in attr_rows}
    alpha_oof = np.zeros(len(train), dtype=float)
    for c_name, wt in c_weights.items():
        if wt > 0.0 and c_name in oof_d_by_c:
            alpha_oof += wt * oof_d_by_c[c_name]
    a_sd = float(np.std(alpha_oof))
    scale = a_sd if np.isfinite(a_sd) and a_sd > 1e-12 else 1.0

    return CrossFittedDMLModel(
        quarter=str(quarter),
        attribution=pd.DataFrame(attr_rows),
        concept_weights=c_weights,
        half_models=half_models,
        alpha_scale=scale,
    )


def attach_ticket_dml_confidence(
    candidates: pd.DataFrame,
    runners_scored: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate per-runner causal `conf_dml` onto single-horse (`WIN`, `PLACE`), pair (`QUINELLA`),
    and active bracket (`BRACKET_QUINELLA`, softmax-`u`-weighted across active ticket horses)."""
    out = candidates.copy()
    if out.empty or runners_scored.empty:
        out["conf_dml"] = 0.0
        return out

    u_raw = (
        pd.to_numeric(runners_scored["u"], errors="coerce").to_numpy(dtype=float)
        if "u" in runners_scored.columns
        else pd.to_numeric(runners_scored["ln_q"], errors="coerce").to_numpy(dtype=float)
    )
    u_clean = np.nan_to_num(u_raw, nan=0.0)
    r_max = (
        pd.Series(u_clean)
        .groupby(runners_scored["race_id"].astype(str).to_numpy(), sort=False)
        .transform("max")
        .to_numpy(dtype=float)
    )
    w_u = np.exp(np.clip(u_clean - r_max, -20.0, 0.0))

    conf_map: dict[tuple[str, str], tuple[float, float]] = {}
    for rid, hid, c_val, wu in zip(
        runners_scored["race_id"].astype(str),
        runners_scored["horse_id"].astype(str),
        runners_scored["conf_dml"].to_numpy(dtype=float),
        w_u,
        strict=True,
    ):
        if np.isfinite(c_val):
            conf_map[(rid, hid)] = (float(c_val), float(wu))

    t_conf = np.zeros(len(out), dtype=float)
    for idx, (rid, pool, h_str) in enumerate(
        zip(
            out["race_id"].astype(str),
            out["pool"].astype(str),
            out["horse_ids"].astype(str),
            strict=True,
        )
    ):
        if not h_str:
            continue
        entries = [conf_map[(rid, h)] for h in h_str.split("|") if (rid, h) in conf_map]
        if not entries:
            continue
        if pool == "BRACKET_QUINELLA" and len(entries) >= 2:
            w_sum = sum(e[1] for e in entries)
            t_conf[idx] = (
                sum(e[0] * e[1] for e in entries) / w_sum
                if w_sum > 0.0
                else float(np.mean([e[0] for e in entries]))
            )
        else:
            t_conf[idx] = float(np.mean([e[0] for e in entries]))
    out["conf_dml"] = t_conf
    return out


def _select_top1_mode(
    df: pd.DataFrame,
    *,
    mode: str,
    margin: float,
) -> pd.DataFrame:
    if df.empty:
        return df.iloc[:0].copy()
    not_j = (
        ~df["is_jump"].fillna(False).to_numpy(bool)
        if "is_jump" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    not_f = (
        ~df["floor_bound"].fillna(False).to_numpy(bool)
        if "floor_bound" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    ev_col = "ev_raw" if mode == RAW_EV else "ev_cal"
    ev_v = df[ev_col].to_numpy(dtype=float)
    sd_v = df["sd_ticket"].to_numpy(dtype=float)
    ok = (
        not_j
        & not_f
        & np.isfinite(ev_v)
        & (ev_v >= 1.0 + float(margin))
        & np.isfinite(sd_v)
        & (sd_v > 0.0)
    )
    if mode == CAL_EV_DML:
        ok &= df["conf_dml"].to_numpy(dtype=float) > 0.0
    if not ok.any():
        return df.iloc[:0].copy()
    sub = df.loc[ok].reset_index(drop=True).copy()
    sub["_sharpe"] = (sub[ev_col].to_numpy(float) - 1.0) / sub["sd_ticket"].to_numpy(float)
    sub = sub.sort_values(
        ["race_id", "_sharpe", ev_col, "pool", "ticket_key"],
        ascending=[True, False, False, True, True],
        kind="mergesort",
    )
    return (
        sub.drop_duplicates(["race_id"], keep="first")
        .drop(columns=["_sharpe"])
        .reset_index(drop=True)
    )


def select_calibrated_tickets(
    calibrated_by_decision: Mapping[str, pd.DataFrame],
    *,
    target: str,
    mode: str,
    margin: float,
    scored_quarters: Sequence[str],
) -> pd.DataFrame:
    q_set = {str(q) for q in scored_quarters}
    if target in LOCKED_POOLS:
        dec = NATURAL_DECISION[target]
        src = calibrated_by_decision[dec]
        sub = src[(src["quarter"].astype(str).isin(q_set)) & (src["pool"].astype(str) == target)]
        return _select_top1_mode(sub, mode=mode, margin=margin)
    if target == MULTIPOOL:
        t3 = calibrated_by_decision["T-3"]
        p1 = _select_top1_mode(
            t3[
                t3["quarter"].astype(str).isin(q_set)
                & t3["pool"].astype(str).isin(lft.T3_PASS_POOLS)
            ],
            mode=mode,
            margin=margin,
        )
        bet = calibrated_by_decision["BET"]
        p2 = _select_top1_mode(
            bet[
                bet["quarter"].astype(str).isin(q_set)
                & bet["pool"].astype(str).isin(lft.BET_PASS_POOLS)
            ],
            mode=mode,
            margin=margin,
        )
        return pd.concat([p1, p2], ignore_index=True)
    raise ValueError(f"unknown target {target!r}")


def _calibration_diagnostics(
    calibrated_by_decision: Mapping[str, pd.DataFrame],
    *,
    scored_quarters: Sequence[str],
) -> pd.DataFrame:
    q_set = {str(q) for q in scored_quarters}
    rows: list[dict[str, Any]] = []
    edges = np.array([0.70, 0.85, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25], dtype=float)

    for dec in ("T-3", "BET"):
        df = calibrated_by_decision[dec]
        df_s = df[df["quarter"].astype(str).isin(q_set)]
        not_j = (
            ~df_s["is_jump"].fillna(False).to_numpy(bool)
            if "is_jump" in df_s.columns
            else np.ones(len(df_s), dtype=bool)
        )
        not_f = (
            ~df_s["floor_bound"].fillna(False).to_numpy(bool)
            if "floor_bound" in df_s.columns
            else np.ones(len(df_s), dtype=bool)
        )
        for pool in LOCKED_POOLS:
            sub = df_s[
                not_j
                & not_f
                & (df_s["pool"].astype(str) == pool)
                & df_s["starter"].to_numpy(bool)
                & (~df_s["refunded"].fillna(False).to_numpy(bool))
                & np.isfinite(df_s["ev_raw"].to_numpy(float))
                & np.isfinite(df_s["ev_cal"].to_numpy(float))
            ].reset_index(drop=True)
            if sub.empty:
                continue
            y = lft.settle_locked_tickets(sub, stake=100.0) / 100.0
            raw = sub["ev_raw"].to_numpy(float)
            cal = sub["ev_cal"].to_numpy(float)

            bins_r = np.searchsorted(edges, raw, side="right")
            bins_c = np.searchsorted(edges, cal, side="right")
            ece_raw, ece_cal = 0.0, 0.0
            n_tot = float(len(sub))
            for b in range(len(edges) + 1):
                mr_b = bins_r == b
                if mr_b.any():
                    ece_raw += (float(mr_b.sum()) / n_tot) * abs(
                        float(np.mean(raw[mr_b]) - np.mean(y[mr_b]))
                    )
                mc_b = bins_c == b
                if mc_b.any():
                    ece_cal += (float(mc_b.sum()) / n_tot) * abs(
                        float(np.mean(cal[mc_b]) - np.mean(y[mc_b]))
                    )

            ov_r = raw >= 1.05
            ov_c = cal >= 1.05
            rows.append(
                {
                    "decision": dec,
                    "pool": pool,
                    "n_candidates": len(sub),
                    "ece_raw": ece_raw,
                    "ece_cal": ece_cal,
                    "mse_raw": float(np.mean(np.square(y - raw))),
                    "mse_cal": float(np.mean(np.square(y - cal))),
                    "n_raw_ge_105": int(ov_r.sum()),
                    "mean_pred_raw_ge_105": float(np.mean(raw[ov_r])) if ov_r.any() else np.nan,
                    "realized_raw_ge_105": float(np.mean(y[ov_r])) if ov_r.any() else np.nan,
                    "n_cal_ge_105": int(ov_c.sum()),
                    "mean_pred_cal_ge_105": float(np.mean(cal[ov_c])) if ov_c.any() else np.nan,
                    "realized_cal_ge_105": float(np.mean(y[ov_c])) if ov_c.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def variant_name(target: str, mode: str, margin: float) -> str:
    return f"{target}:{mode}:m{margin:.2f}"


def all_variant_specs(
    *,
    pools: Sequence[str] = LOCKED_POOLS,
    margins: Sequence[float] = DEFAULT_MARGINS,
) -> list[tuple[str, str, float]]:
    targets = [*[str(p) for p in pools], MULTIPOOL]
    return [(t, mode, float(m)) for t in targets for mode in MODES for m in margins]


def record_params(
    spec: Mapping[str, Any],
    *,
    target: str,
    mode: str,
    margin: float,
) -> dict[str, Any]:
    rate = float(lft.POOL_RATES[target])
    horizon = "T-3_then_BET" if target == MULTIPOOL else NATURAL_DECISION[target]
    return {
        "pool": str(target),
        "mode": str(mode),
        "horizon": horizon,
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": str(target),
            "rule": (
                f"flat ¥{STAKE:.0f} {target} ({mode} at {horizon}) "
                f"when EV >= {1.0 + float(margin):.2f}"
            ),
            "selection": "decision_time",
            "payout_rate": rate,
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def build_spec(
    *,
    quarters: Sequence[str],
    pools: Sequence[str] = LOCKED_POOLS,
    margins: Sequence[float] = DEFAULT_MARGINS,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    concept_columns: Mapping[str, Sequence[str]],
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if len(quarters) < 2:
        raise ValueError("quarters must include at least 1 burn-in quarter and 1 scored quarter")
    v_specs = all_variant_specs(pools=pools, margins=margins)
    rules = [variant_name(t, mode, m) for t, mode, m in v_specs]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3", "BET"],
        "quarters": [str(q) for q in quarters],
        "burn_in_quarter": str(quarters[0]),
        "scored_quarters": [str(q) for q in quarters[1:]],
        "pools": [str(p) for p in pools],
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "modes": list(MODES),
        "margins": [float(m) for m in margins],
        "prior_weight": float(prior_weight),
        "embargo_days": int(embargo_days),
        "ridge_alpha": float(ridge_alpha),
        "concept_columns": {str(k): [str(c) for c in v] for k, v in concept_columns.items()},
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "upstream_ref": dict(upstream_ref),
        "variants": {r: {} for r in rules},
        "inference": {
            "family": {
                "rules": rules,
                "block_size": BLOCK_SIZE,
                "stepm_fwer": STEPM_FWER,
            }
        },
    }


def _export_calibrated_quarter(
    df_q: pd.DataFrame,
    *,
    export_root: Path,
    decision: str,
    stem: str,
    quarter: str,
) -> Path:
    out_df = pd.DataFrame(
        {
            "race_id": df_q["race_id"].astype(str),
            "race_date": pd.to_datetime(df_q["race_date"]),
            "quarter": str(quarter),
            "train_end_quarter": lft.prev_quarter(str(quarter)),
            "meeting_id": df_q["meeting_id"].astype(str),
            "pool": df_q["pool"].astype(str),
            "ticket_key": df_q["ticket_key"].astype(str),
            "horse_ids": df_q["horse_ids"].astype(str),
            "q_pool_d": df_q["q_pool_d"].to_numpy(dtype=float),
            "ev_raw": df_q["ev_raw"].to_numpy(dtype=float),
            "ev_cal": df_q["ev_cal"].to_numpy(dtype=float),
            "sd_ticket": df_q["sd_ticket"].to_numpy(dtype=float),
            "conf_dml": df_q["conf_dml"].to_numpy(dtype=float),
            "delta_ln_q": (
                df_q["delta_ln_q"].to_numpy(dtype=float)
                if "delta_ln_q" in df_q.columns
                else np.full(len(df_q), np.nan, dtype=float)
            ),
            "v_hat": (
                df_q["v_hat"].to_numpy(dtype=float)
                if "v_hat" in df_q.columns
                else np.full(len(df_q), np.nan, dtype=float)
            ),
        }
    )
    lft.validate_locked_pools(out_df)
    mr.verify_causal_inputs(out_df)
    dest = (
        Path(export_root)
        / str(decision)
        / str(stem)
        / str(quarter)
        / "calibrated-candidates.parquet"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(dest, index=False)
    return dest


def run_family_spa_stepm(
    benchmark: pd.Series,
    losses_df: pd.DataFrame,
    *,
    clusters: pd.Series,
    order: pd.Series,
    block_size: int,
    n_boot: int,
    seed: int,
    level: float,
    registry: Registry,
    family_id: str,
) -> tuple[snooping.SPAResult, snooping.StepMResult]:
    """Run Hansen's SPA and Romano-Wolf StepM across `losses_df`, handling zero-bet (`0` cluster
    loss variance) rules cleanly without `0/0` studentization warnings while penalizing for the
    full searched `family_size`."""
    fam_size = snooping._check_family(losses_df, registry, family_id)
    bench_cl_all, cl_df = snooping._cluster_series(benchmark, losses_df, clusters, order)
    n_clusters = len(cl_df)
    diff_arr = cl_df.to_numpy(dtype=float) - bench_cl_all[:, None]
    non_const = np.ptp(diff_arr, axis=0) > (
        8.0 * np.finfo(float).eps * np.maximum(np.abs(diff_arr).max(axis=0), 1.0)
    )
    if bool(non_const.all()):
        spa_res = snooping.spa(
            benchmark,
            losses_df,
            clusters=clusters,
            order=order,
            block_size=block_size,
            n_boot=n_boot,
            seed=seed,
            registry=registry,
            family_id=family_id,
        )
        stepm_res = snooping.stepm(
            benchmark,
            losses_df,
            clusters=clusters,
            order=order,
            block_size=block_size,
            n_boot=n_boot,
            seed=seed,
            level=level,
            registry=registry,
            family_id=family_id,
        )
        return spa_res, stepm_res

    active_cols = [c for c, ok in zip(losses_df.columns, non_const, strict=True) if ok]
    if not active_cols:
        return (
            snooping.SPAResult(
                pvalue=1.0,
                pvalue_lower=1.0,
                pvalue_upper=1.0,
                n_rules=0,
                family_size=fam_size,
                n_clusters=n_clusters,
            ),
            snooping.StepMResult(superior=[], family_size=fam_size, n_clusters=n_clusters),
        )

    act_losses = losses_df[active_cols]
    rel_losses = act_losses.sub(benchmark.reindex(act_losses.index), axis=0)
    spa_res = snooping.spa_vs_break_even(
        100.0 - rel_losses,
        clusters=clusters,
        order=order,
        block_size=block_size,
        n_boot=n_boot,
        seed=seed,
        variants_searched=fam_size,
    )
    eff_level = 1.0 - (1.0 - float(level)) ** (len(active_cols) / float(fam_size))
    bench_cl, act_cl = snooping._cluster_series(benchmark, act_losses, clusters, order)
    sm = StepM(
        bench_cl,
        act_cl,
        size=eff_level,
        block_size=int(block_size),
        reps=int(n_boot),
        bootstrap="stationary",
        seed=int(seed),
    )
    sm.compute()
    stepm_res = snooping.StepMResult(
        superior=[str(name) for name in sm.superior_models],
        family_size=fam_size,
        n_clusters=len(act_cl),
    )
    return spa_res, stepm_res


def score_study(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    runners_by_decision: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    export_root: Path,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> EVCalibrationDMLResult:
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    stem = f"{fam_id}-{spec_hash[:16]}"
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    pools = [str(p) for p in spec["pools"]]
    margins = [float(m) for m in spec["margins"]]
    prior_w = float(spec["prior_weight"])
    embargo_days = int(spec["embargo_days"])
    ridge_alpha = float(spec["ridge_alpha"])
    concept_cols = {str(k): list(v) for k, v in spec["concept_columns"].items()}
    boot = spec["bootstrap"]

    t3_sub = candidates_by_decision["T-3"]
    t3_sub = t3_sub[t3_sub["quarter"].astype(str).isin(quarters)].reset_index(drop=True)
    bet_sub = candidates_by_decision["BET"]
    bet_sub = bet_sub[bet_sub["quarter"].astype(str).isin(quarters)].reset_index(drop=True)
    aligned = lft.attach_late_flow_moves(t3_sub, bet_sub)

    calibrated_by_d: dict[str, pd.DataFrame] = {}
    dml_attr_parts: list[pd.DataFrame] = []

    for dec in ("T-3", "BET"):
        say(f"[#1359] fitting OOF PAV EV calibrators & cross-fitted DML at {dec}")
        c_df = aligned[dec].copy()
        c_df["ev_raw"] = c_df["ev"].to_numpy(dtype=float)
        r_df = runners_by_decision[dec]
        q_parts: list[pd.DataFrame] = []

        for q in scored_quarters:
            say(f"[#1359] {dec} quarter {q}: fitting strictly on < {q}")
            dml_fit = fit_cross_fitted_dml_oof(
                r_df,
                quarter=q,
                concept_columns=concept_cols,
                embargo_days=embargo_days,
                ridge_alpha=ridge_alpha,
            )
            dml_attr_parts.append(dml_fit.attribution.assign(decision=dec))

            r_q = r_df[r_df["quarter"].astype(str) == q].reset_index(drop=True).copy()
            r_q["conf_dml"] = dml_fit.score_runners(r_q)

            cq = c_df[c_df["quarter"].astype(str) == q].reset_index(drop=True).copy()
            ev_cal = np.full(len(cq), np.nan, dtype=float)
            p_arr = cq["pool"].astype(str).to_numpy()
            for pool in pools:
                pm = p_arr == pool
                if not pm.any():
                    continue
                cal_fit = fit_pool_ev_calibrator_oof(
                    c_df, quarter=q, pool=pool, prior_weight=prior_w
                )
                ev_cal[pm] = cal_fit.predict(cq.loc[pm, "ev_raw"].to_numpy(dtype=float))
            cq["ev_cal"] = ev_cal
            cq = attach_ticket_dml_confidence(cq, r_q)
            _export_calibrated_quarter(
                cq, export_root=export_root, decision=dec, stem=stem, quarter=q
            )
            q_parts.append(cq)

        calibrated_by_d[dec] = (
            pd.concat(q_parts, ignore_index=True) if q_parts else c_df.iloc[:0].copy()
        )

    scored_meta = pd.concat(
        [
            calibrated_by_d["T-3"][["race_id", "meeting_id", "race_date"]],
            calibrated_by_d["BET"][["race_id", "meeting_id", "race_date"]],
        ],
        ignore_index=True,
    ).drop_duplicates("race_id")
    all_rids = pd.Index(scored_meta["race_id"].astype(str).unique())
    total_races = len(all_rids)

    ret_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    per_variant_race_loss: dict[str, pd.Series] = {}

    for target, mode, m in all_variant_specs(pools=pools, margins=margins):
        v_name = variant_name(target, mode, m)
        say(f"[#1359] scoring {v_name}")
        picked = select_calibrated_tickets(
            calibrated_by_d,
            target=target,
            mode=mode,
            margin=m,
            scored_quarters=scored_quarters,
        )
        summ = lft.summarise_tickets(picked, total_races=total_races, boot=boot)
        ret_rows.append({"pool": target, "mode": mode, "margin": m, "variant": v_name, **summ})

        if picked.empty:
            per_variant_race_loss[v_name] = pd.Series(0.0, index=all_rids)
        else:
            rec_arr = lft.settle_locked_tickets(picked, stake=STAKE)
            loss_s = (
                pd.Series(float(STAKE) - rec_arr)
                .groupby(picked["race_id"].astype(str).to_numpy(), sort=False)
                .sum()
            )
            per_variant_race_loss[v_name] = loss_s.reindex(all_rids).fillna(0.0)

        f_metrics: list[FoldMetric] = []
        if summ["n_bets"] > 0 and np.isfinite(summ["return_per_100"]):
            f_metrics.append(
                FoldMetric(
                    fold="development",
                    metric="return_per_100",
                    value=float(summ["return_per_100"]),
                    lo=float(summ["lo"]) if np.isfinite(summ["lo"]) else None,
                    hi=float(summ["hi"]) if np.isfinite(summ["hi"]) else None,
                    n=int(summ["n_bets"]),
                )
            )
            if int(summ["n_meetings"]) > 0:
                f_metrics.append(
                    FoldMetric(
                        fold="development",
                        metric="n_meetings",
                        value=float(summ["n_meetings"]),
                        lo=None,
                        hi=None,
                        n=int(summ["n_meetings"]),
                    )
                )

        records.append(
            RunRecord(
                hypothesis_id=str(spec["hypothesis_id"]),
                family_id=fam_id,
                variant=v_name,
                ticket=int(spec["ticket"]),
                git_sha=git_sha,
                data_builds=dict(data_builds or {}),
                sources=tuple(sources),
                fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                components={"model": "ev_calibration_dml", "pool": target, "mode": mode},
                params=record_params(spec, target=target, mode=mode, margin=m),
                metrics=tuple(f_metrics),
                status="scored",
            )
        )

    registry.append_many(records)

    clusters = scored_meta.set_index("race_id")["meeting_id"].reindex(all_rids)
    order = pd.to_datetime(scored_meta.set_index("race_id")["race_date"]).reindex(all_rids)
    losses_df = pd.DataFrame(
        {v: s.to_numpy(dtype=float) for v, s in per_variant_race_loss.items()},
        index=all_rids,
    )
    benchmark = pd.Series(0.0, index=all_rids)
    eff_block = min(BLOCK_SIZE, max(1, int(clusters.nunique()) // 2))
    spa_res, stepm_res = run_family_spa_stepm(
        benchmark,
        losses_df,
        clusters=clusters,
        order=order,
        block_size=eff_block,
        n_boot=int(boot["n_boot"]),
        seed=int(boot["seed"]),
        level=STEPM_FWER,
        registry=registry,
        family_id=fam_id,
    )
    cal_diag = _calibration_diagnostics(calibrated_by_d, scored_quarters=scored_quarters)
    dml_attr = pd.concat(dml_attr_parts, ignore_index=True) if dml_attr_parts else pd.DataFrame()

    return EVCalibrationDMLResult(
        returns=pd.DataFrame(ret_rows),
        calibration_diagnostics=cal_diag,
        dml_attribution=dml_attr,
        spa=spa_res,
        stepm=stepm_res,
        variant_count=registry.family_size(fam_id),
    )
