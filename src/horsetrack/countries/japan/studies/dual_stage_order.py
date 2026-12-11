"""Dual-stage full-store ordering ensemble with intraday track bias and pairwise synergy (#1368).

Addresses five structural bottlenecks of `#1307` (`japan-gbm-blend-pl-v1`):
1. Retains the out-of-fold multi-family convex blend (`blend_3fam`: penalized conditional-logit
   linear model + `max_depth=4` ExtraTrees LightGBM + `max_depth=3` listwise Plackett-Luce
   LightGBM) fitted strictly on quarters `< k` (`fit_simplex_blend_oof`), eliminating `#1307`'s
   simplest-first selection drop of linear shrinkage and `debut_x` crosses.
2. Unlocks the full causal 13-concept Japan feature store (`609+` columns) plus strictly causal
   same-day `(race_date, venue, surface)` rail & running-style track-bias features
   (`compute_intraday_track_bias`, requiring `post_earlier + 30 min <= decision_min(r)`).
3. Exposes explicit race-regime headers (`is_handicap`, `is_filly_only`, `fine_class_code`,
   `rno_norm`, `field_size_norm`, and `regime x ln_q` interactions) directly to tree splits and
   penalized conditional logit.
4. Decouples Stage-1 Win propensity (`u_1`) from Stage-2/3 Co-Finisher propensity (`u_2`, `u_3`)
   via a dedicated conditional Stage-2/3 co-finisher booster (`gbm_cofinish_depth4`) combined
   out-of-fold on quarters `< k`.
5. Fits a 6-feature conditional pairwise pace/draw interaction kernel `psi_{ij}` strictly on `< k`
   top-2 outcomes (`both_early_duel`, `lone_speed_x_stalker`, `draw_proximity`,
   `inside_pair_x_rail_bias`, `same_bracket`, `same_connections`), producing exact normalized
   runner (`p_1`, `p_top2`, `p_top3`) and unordered pair (`p_top2`, `p_top3`, `psi_pair`)
   distributions in `O(N^2)` per race.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm.basic import LightGBMError
from scipy.optimize import minimize

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.models import gbm_softmax as gbm
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.studies import gbm_blend_pl as bp
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.missing_values_run import drop_ineligible
from horsetrack.countries.japan.studies.training_span import _days, inner_folds

TICKET = 1368
FAMILY_ID = "japan-dual-stage-order-v1"
HYPOTHESIS_ID = "E1368"
ALL = wr.ALL

ELASTIC_CONDLOGIT = "elastic_condlogit"
GBM_DEPTH4_ET = "gbm_depth4_et"
GBM_PL_DEPTH3 = "gbm_pl_depth3"
GBM_COFINISH_DEPTH4 = "gbm_cofinish_depth4"
BLEND_3FAM = "blend_3fam"

STAGE1_JOBS = (ELASTIC_CONDLOGIT, GBM_DEPTH4_ET, GBM_PL_DEPTH3)
JOBS = (*STAGE1_JOBS, GBM_COFINISH_DEPTH4)
WIN_MEMBERS = (*STAGE1_JOBS, BLEND_3FAM)

ORDER_BLEND_DISCOUNTED = "order_blend_3fam_discounted"
ORDER_DUAL_PLAIN = "order_dual_stage_plain"
ORDER_DUAL_SYNERGY = "order_dual_stage_synergy"
ORDERINGS = (ORDER_BLEND_DISCOUNTED, ORDER_DUAL_PLAIN, ORDER_DUAL_SYNERGY)

SYNERGY_FEATURES = (
    "both_early_duel",
    "lone_speed_x_stalker",
    "draw_proximity",
    "inside_pair_x_rail_bias",
    "same_bracket",
    "same_connections",
)

REGIME_COLUMNS = (
    "is_handicap",
    "is_filly_only",
    "fine_class_code",
    "is_graded_g1_g3",
    "is_listed_or_op",
    "rno_norm",
    "is_r12_final",
    "field_size_norm",
)
INTRADAY_COLUMNS = (
    "intraday_prior_races",
    "intraday_draw_bias",
    "intraday_front_bias",
    "intraday_draw_ae",
    "intraday_front_ae",
)

DECISION_LAG_MINUTES: dict[str, float] = {
    "BET": 1.1,
    "T-3": 3.0,
    "T-10": 10.0,
}
DEFAULT_BUFFER_MINUTES = 30.0
DEFAULT_PRIOR_RACES_WEIGHT = 3.0
DEFAULT_SYNERGY_RIDGE = 50.0
DEFAULT_ROUNDS_GRID = (0, 25, 50, 100, 200, 400, 600)
DEFAULT_RIDGE_GRID = (50.0, 500.0, 5000.0)
DEFAULT_LATE_MULTIPLIER = 10.0
DEFAULT_QUARTERS = (
    "2021Q1",
    "2021Q2",
    "2021Q3",
    "2021Q4",
    "2022Q1",
    "2022Q2",
    "2022Q3",
    "2022Q4",
    "2023Q1",
    "2023Q2",
    "2023Q3",
    "2023Q4",
    "2024Q1",
    "2024Q2",
    "2024Q3",
    "2024Q4",
    "2025Q1",
    "2025Q2",
    "2025Q3",
    "2025Q4",
    "2026Q1",
    "2026Q2",
    "2026Q3",
)
FIT_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError, LightGBMError)

DEFAULT_GBM_CONFIGS: dict[str, dict[str, Any]] = {
    "depth4_et": {
        "learning_rate": 0.07,
        "max_depth": 4,
        "num_leaves": 15,
        "extra_trees": True,
        "feature_fraction": 0.35,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 300,
        "min_sum_hessian_in_leaf": 2.0,
        "lambda_l2": 40.0,
        "max_bin": 63,
        "num_threads": 1,
        "seed": 1368,
    },
    "pl_depth3": {
        "learning_rate": 0.08,
        "max_depth": 3,
        "num_leaves": 8,
        "feature_fraction": 0.45,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 250,
        "min_sum_hessian_in_leaf": 2.0,
        "lambda_l2": 30.0,
        "max_bin": 63,
        "num_threads": 1,
        "seed": 13680,
    },
    "cofinish_depth4": {
        "learning_rate": 0.07,
        "max_depth": 4,
        "num_leaves": 15,
        "extra_trees": True,
        "feature_fraction": 0.35,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 300,
        "min_sum_hessian_in_leaf": 2.0,
        "lambda_l2": 40.0,
        "max_bin": 63,
        "num_threads": 1,
        "seed": 13681,
    },
}


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for `japan-dual-stage-order-v1`."""


@dataclass(frozen=True)
class DualStageResult:
    comparison: pd.DataFrame
    blend_weights: pd.DataFrame
    stage_params: pd.DataFrame
    fits: pd.DataFrame
    failures: dict[str, str]
    chosen_win_member: str
    chosen_ordering: str
    export_dirs: dict[str, Path]
    variant_count: int


def model_dir(decision: str, *, root: Path | None = None) -> Path:
    base = (
        (paths.data_dir() / "features" / "japan" / "models" / "dual_stage_order")
        if root is None
        else Path(root)
    )
    return base / str(decision)


# ---------------------------------------------------------------------------------------------
# 1. Strictly causal same-day (race_date, venue, surface) track bias
# ---------------------------------------------------------------------------------------------


def _parse_post_minutes(df: pd.DataFrame) -> np.ndarray:
    if "post_minutes" in df.columns:
        pm = pd.to_numeric(df["post_minutes"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(pm).all():
            return pm
    else:
        pm = np.full(len(df), np.nan, dtype=float)

    if "post_time_local" in df.columns:
        raw = df["post_time_local"]
        if pd.api.types.is_numeric_dtype(raw.dtype):
            num = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
            # Some stores hold minutes of day directly as numeric, or HHMM
            hhmm_mask = np.isfinite(num) & (num >= 900.0) & ((num % 100) < 60) & (num > 1440.0)
            parsed = np.where(hhmm_mask, np.floor(num / 100.0) * 60.0 + (num % 100.0), num)
            pm = np.where(np.isfinite(pm), pm, parsed)
        else:
            s_col = raw.fillna("").astype(str)
            parts = s_col.str.extract(r"(\d{1,2}):(\d{2})")
            hh = pd.to_numeric(parts[0], errors="coerce").to_numpy(dtype=float)
            mm = pd.to_numeric(parts[1], errors="coerce").to_numpy(dtype=float)
            parsed = hh * 60.0 + mm
            pm = np.where(np.isfinite(pm), pm, parsed)

    rno = (
        pd.to_numeric(df["race_no"], errors="coerce").fillna(6.0).to_numpy(dtype=float)
        if "race_no" in df.columns
        else np.full(len(df), 6.0, dtype=float)
    )
    fallback = 580.0 + rno * 35.0
    return np.where(np.isfinite(pm), pm, fallback)


def compute_intraday_track_bias(
    df: pd.DataFrame,
    *,
    decision: str,
    buffer_minutes: float = DEFAULT_BUFFER_MINUTES,
    prior_races_weight: float = DEFAULT_PRIOR_RACES_WEIGHT,
) -> pd.DataFrame:
    """Compute strictly causal same-day `(race_date, venue, surface)` rail and front-runner
    track-bias features for each runner row.

    An earlier race `e` on the exact same `(race_date, venue, surface)` contributes to race `r`
    if and only if `post_minutes(e) + buffer_minutes <= post_minutes(r) - decision_lag(decision)`.
    """
    n = len(df)
    if n == 0:
        return pd.DataFrame(
            {c: np.zeros(0, dtype=float) for c in INTRADAY_COLUMNS},
            index=df.index,
        )
    if decision not in DECISION_LAG_MINUTES:
        raise ValueError(
            f"unknown decision {decision!r}; expected one of {tuple(DECISION_LAG_MINUTES)}"
        )
    lag_min = float(DECISION_LAG_MINUTES[decision])
    buf_min = float(buffer_minutes)
    w_prior = max(float(prior_races_weight), 1e-6)

    rids = df["race_id"].astype(str).to_numpy()
    days = pd.to_datetime(df["race_date"]).dt.strftime("%Y-%m-%d").to_numpy()
    venues = (
        df["venue"].astype(str).to_numpy()
        if "venue" in df.columns
        else np.array([rid.split(":")[2] if rid.count(":") >= 2 else "UNK" for rid in rids])
    )
    if "surface" in df.columns:
        s_low = df["surface"].fillna("").astype(str).str.lower()
        is_turf = (
            s_low.str.contains("turf", regex=False) | s_low.str.contains("芝", regex=False)
        ).to_numpy(dtype=bool)
        is_dirt = (
            s_low.str.contains("dirt", regex=False) | s_low.str.contains("ダ", regex=False)
        ).to_numpy(dtype=bool)
        surfs = np.where(is_turf, "turf", np.where(is_dirt, "dirt", "other"))
    else:
        surfs = np.full(n, "turf", dtype=object)
    post_m = _parse_post_minutes(df)

    if "draw_rel" in df.columns:
        d_rel = pd.to_numeric(df["draw_rel"], errors="coerce").to_numpy(dtype=float)
    elif "draw" in df.columns and "field_size" in df.columns:
        dr = pd.to_numeric(df["draw"], errors="coerce").to_numpy(dtype=float)
        fs = np.maximum(
            2.0, pd.to_numeric(df["field_size"], errors="coerce").fillna(12.0).to_numpy(float)
        )
        d_rel = (dr - 1.0) / (fs - 1.0)
    else:
        d_rel = np.full(n, 0.5, dtype=float)
    d_rel = np.clip(np.where(np.isfinite(d_rel), d_rel, 0.5), 0.0, 1.0)

    early = (
        pd.to_numeric(df["style_early_pct"], errors="coerce").to_numpy(dtype=float)
        if "style_early_pct" in df.columns
        else np.full(n, 0.5, dtype=float)
    )
    early = np.clip(np.where(np.isfinite(early), early, 0.5), 0.0, 1.0)

    if "q" in df.columns:
        q_raw = pd.to_numeric(df["q"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    elif "odds_d" in df.columns:
        od = pd.to_numeric(df["odds_d"], errors="coerce").to_numpy(dtype=float)
        q_raw = np.where(np.isfinite(od) & (od > 0.0), 1.0 / od, 0.0)
    else:
        q_raw = np.ones(n, dtype=float)

    won_arr = (
        df["won"].fillna(False).to_numpy(dtype=bool)
        if "won" in df.columns
        else np.zeros(n, dtype=bool)
    )
    fin_arr = (
        pd.to_numeric(df["finish"], errors="coerce").to_numpy(dtype=float)
        if "finish" in df.columns
        else np.where(won_arr, 1.0, np.nan)
    )

    # Sort indices by race_id to process each race once in O(N)
    order = np.argsort(rids, kind="mergesort")
    r_sorted = rids[order]
    starts = np.r_[0, np.flatnonzero(r_sorted[1:] != r_sorted[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    n_races = len(starts)

    z_inside_all = np.zeros(n, dtype=float)
    z_front_all = np.zeros(n, dtype=float)
    race_b_draw = np.zeros(n_races, dtype=float)
    race_b_front = np.zeros(n_races, dtype=float)
    race_has_res = np.zeros(n_races, dtype=bool)
    race_post = np.zeros(n_races, dtype=float)
    race_track_key: list[tuple[str, str, str]] = []

    for r_i in range(n_races):
        idx = order[starts[r_i] : ends[r_i]]
        zi = 0.5 - d_rel[idx]
        zi = zi - float(np.mean(zi))
        zf = early[idx] - float(np.mean(early[idx]))
        z_inside_all[idx] = zi
        z_front_all[idx] = zf

        race_post[r_i] = float(post_m[idx[0]])
        race_track_key.append((str(days[idx[0]]), str(venues[idx[0]]), str(surfs[idx[0]])))

        q_r = np.maximum(q_raw[idx], 0.0)
        q_sum = float(q_r.sum())
        q_r = (q_r / q_sum) if q_sum > 0.0 else np.full(len(idx), 1.0 / len(idx))

        w_r = won_arr[idx] | (fin_arr[idx] == 1.0)
        w_cnt = float(w_r.sum())
        if w_cnt > 0.0:
            y_win = w_r.astype(float) / w_cnt
            t2_r = np.isfinite(fin_arr[idx]) & (fin_arr[idx] <= 2.0)
            t2_cnt = float(t2_r.sum())
            y_t2 = (t2_r.astype(float) / t2_cnt) if t2_cnt > 0.0 else y_win
            y_comp = 0.65 * y_win + 0.35 * y_t2
            exc = y_comp - q_r
            race_b_draw[r_i] = float(np.sum(exc * zi))
            race_b_front[r_i] = float(np.sum(exc * zf))
            race_has_res[r_i] = True

    # Group races by (day, venue, surface)
    by_track: dict[tuple[str, str, str], list[int]] = {}
    for r_i, t_key in enumerate(race_track_key):
        if t_key[2] in ("turf", "dirt"):
            by_track.setdefault(t_key, []).append(r_i)

    prior_cnt_out = np.zeros(n, dtype=float)
    draw_bias_out = np.zeros(n, dtype=float)
    front_bias_out = np.zeros(n, dtype=float)

    for _t_key, r_list in by_track.items():
        if len(r_list) <= 1:
            continue
        r_sorted_track = sorted(r_list, key=lambda i: (race_post[i], str(r_sorted[starts[i]])))
        for pos_t, r_curr in enumerate(r_sorted_track):
            dec_min = race_post[r_curr] - lag_min
            m_elig = 0
            s_draw = 0.0
            s_front = 0.0
            for prev_pos in range(pos_t):
                r_prev = r_sorted_track[prev_pos]
                if race_has_res[r_prev] and (race_post[r_prev] + buf_min <= dec_min + 1e-9):
                    m_elig += 1
                    s_draw += race_b_draw[r_prev]
                    s_front += race_b_front[r_prev]
            if m_elig > 0:
                idx_c = order[starts[r_curr] : ends[r_curr]]
                prior_cnt_out[idx_c] = float(m_elig)
                draw_bias_out[idx_c] = s_draw / (float(m_elig) + w_prior)
                front_bias_out[idx_c] = s_front / (float(m_elig) + w_prior)

    return pd.DataFrame(
        {
            "intraday_prior_races": prior_cnt_out,
            "intraday_draw_bias": draw_bias_out,
            "intraday_front_bias": front_bias_out,
            "intraday_draw_ae": draw_bias_out * z_inside_all,
            "intraday_front_ae": front_bias_out * z_front_all,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------------------------
# 2. Explicit race-regime context features
# ---------------------------------------------------------------------------------------------


def build_regime_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct pre-race regime features (`REGIME_COLUMNS`) so trees and linear models can split
    on handicap, filly/mare-only, fine class, race slot `R01..R12`, and field size."""
    n = len(df)
    if n == 0:
        return pd.DataFrame({c: np.zeros(0, dtype=float) for c in REGIME_COLUMNS}, index=df.index)

    wt = (
        df["weight_type"].astype(str).str.lower().to_numpy()
        if "weight_type" in df.columns
        else np.full(n, "set", dtype=object)
    )
    is_hcap = np.array(["handicap" in str(x) or "ハンデ" in str(x) for x in wt], dtype=float)

    if "sex_female" in df.columns:
        is_fem = pd.to_numeric(df["sex_female"], errors="coerce").fillna(0.0).to_numpy(float) >= 0.5
    elif "sex" in df.columns:
        sx = df["sex"].astype(str).str.lower()
        is_fem = sx.isin({"f", "牝", "female", "filly", "mare"}).to_numpy(bool)
    else:
        is_fem = np.zeros(n, dtype=bool)
    fem_share = (
        pd.Series(is_fem.astype(float), index=df.index)
        .groupby(df["race_id"].astype(str), sort=False)
        .transform("mean")
        .to_numpy(dtype=float)
    )
    is_filly_only = (fem_share >= 0.99).astype(float)

    rc = (
        df["race_class"].astype(str).str.upper().str.strip().to_numpy()
        if "race_class" in df.columns
        else np.full(n, "C1", dtype=object)
    )
    code_map = {
        "DEBUT": 0.0,
        "NEW": 0.0,
        "MAIDEN": 1.0,
        "C1": 2.0,
        "1WIN": 2.0,
        "C2": 3.0,
        "2WIN": 3.0,
        "C3": 4.0,
        "3WIN": 4.0,
        "OP": 5.0,
        "OPEN": 5.0,
        "L": 5.0,
        "LISTED": 5.0,
        "G3": 6.0,
        "G2": 7.0,
        "G1_G3": 7.0,
        "G1": 8.0,
    }
    fine_code = np.array([code_map.get(str(x), 2.0) for x in rc], dtype=float)
    is_g1_g3 = np.isin(rc, ["G1", "G2", "G3", "G1_G3"]).astype(float)
    is_l_op = np.isin(rc, ["L", "LISTED", "OP", "OPEN"]).astype(float)

    rno = (
        pd.to_numeric(df["race_no"], errors="coerce").fillna(6.5).to_numpy(dtype=float)
        if "race_no" in df.columns
        else np.full(n, 6.5, dtype=float)
    )
    rno_norm = np.clip((rno - 6.5) / 5.5, -1.5, 1.5)
    is_r12 = (rno >= 12.0).astype(float)

    if "field_size" in df.columns:
        fs = pd.to_numeric(df["field_size"], errors="coerce").fillna(14.0).to_numpy(dtype=float)
    else:
        fs = (
            pd.Series(1.0, index=df.index)
            .groupby(df["race_id"].astype(str), sort=False)
            .transform("sum")
            .to_numpy(dtype=float)
        )
    fs_norm = np.clip((fs - 14.0) / 4.0, -2.5, 2.0)

    return pd.DataFrame(
        {
            "is_handicap": is_hcap,
            "is_filly_only": is_filly_only,
            "fine_class_code": fine_code,
            "is_graded_g1_g3": is_g1_g3,
            "is_listed_or_op": is_l_op,
            "rno_norm": rno_norm,
            "is_r12_final": is_r12,
            "field_size_norm": fs_norm,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------------------------
# 3. 3-family Stage-1 simplex OOF combiner & Stage-2/3 + pairwise synergy math
# ---------------------------------------------------------------------------------------------


def _prepare_grouped_races(
    race_id: np.ndarray,
    won: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return `(order, starts, sizes, y_norm, n_valid_races)` on races with >= 1 winner."""
    order = np.argsort(race_id, kind="mergesort")
    r_s = race_id[order]
    w_s = won[order].astype(float)
    starts = np.r_[0, np.flatnonzero(r_s[1:] != r_s[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(r_s)])
    w_sums = np.add.reduceat(w_s, starts)
    valid_r = w_sums > 0.0
    if not valid_r.any():
        raise ValueError("no race with a positive target in conditional-logit sample")
    if not valid_r.all():
        keep_mask = np.repeat(valid_r, sizes)
        order = order[keep_mask]
        r_s = race_id[order]
        w_s = won[order].astype(float)
        starts = np.r_[0, np.flatnonzero(r_s[1:] != r_s[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(r_s)])
        w_sums = np.add.reduceat(w_s, starts)
    y_norm = np.where(w_s > 0.0, w_s / np.repeat(w_sums, sizes), 0.0)
    return order, starts, sizes, y_norm, len(starts)


def _race_softmax_grouped(
    u: np.ndarray, starts: np.ndarray, sizes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    top = np.maximum.reduceat(u, starts)
    top_rep = np.repeat(top, sizes)
    e = np.exp(u - top_rep)
    denom = np.add.reduceat(e, starts)
    lse = top + np.log(denom)
    p = e / np.repeat(denom, sizes)
    return p, np.repeat(lse, sizes)


def fit_simplex_blend_oof(
    oof: pd.DataFrame,
    quarter: str,
    *,
    margin_cols: Sequence[str] = STAGE1_JOBS,
) -> tuple[np.ndarray, float]:
    """Fit convex simplex weights `w in Delta^M` (`w >= 0`, `sum w == 1`) and market slope `b > 0`
    for `u = b * ln_q + sum_m w_m * f_m` strictly on quarters `< quarter`."""
    prior = oof[oof["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no out-of-fold rows before {quarter}: nothing to fit on")

    cols = list(margin_cols)
    m_cnt = len(cols)
    if m_cnt == 0:
        raise ValueError("margin_cols must not be empty")

    ln_q_all = pd.to_numeric(prior["ln_q"], errors="coerce").to_numpy(dtype=float)
    f_all = np.column_stack(
        [pd.to_numeric(prior[c], errors="coerce").fillna(0.0).to_numpy(dtype=float) for c in cols]
    )
    ok = np.isfinite(ln_q_all) & np.all(np.isfinite(f_all), axis=1)
    if not ok.any():
        raise ValueError(f"no finite OOF margins before {quarter}")

    rids = prior["race_id"].astype(str).to_numpy()[ok]
    won = prior["won"].to_numpy(dtype=bool)[ok]
    ln_q = ln_q_all[ok]
    f_mat = f_all[ok]

    order, starts, sizes, y_norm, n_races = _prepare_grouped_races(rids, won)
    ln_q_g = ln_q[order]
    f_g = f_mat[order]
    inv_n = 1.0 / float(n_races)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(theta[0])
        w = theta[1:]
        u = b * ln_q_g + (f_g @ w)
        p, lse_rep = _race_softmax_grouped(u, starts, sizes)
        nll = -float(np.sum(y_norm * (u - lse_rep))) * inv_n
        diff = (p - y_norm) * inv_n
        gb = float(np.dot(diff, ln_q_g))
        gw = f_g.T @ diff
        return nll, np.r_[gb, gw]

    x0 = np.r_[1.0, np.full(m_cnt, 1.0 / float(m_cnt))]
    bounds = [(0.05, 5.0), *[(0.0, 1.0) for _ in range(m_cnt)]]
    constraints = [
        {
            "type": "eq",
            "fun": lambda t: float(np.sum(t[1:]) - 1.0),
            "jac": lambda t: np.r_[0.0, np.ones(m_cnt)],
        }
    ]
    res = minimize(
        _loss_and_grad,
        x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": 150},
    )
    b_hat = float(np.clip(res.x[0], 0.05, 5.0))
    w_hat = np.clip(res.x[1:], 0.0, 1.0)
    w_sum = float(w_hat.sum())
    w_hat = (w_hat / w_sum) if w_sum > 1e-12 else np.full(m_cnt, 1.0 / float(m_cnt))
    return w_hat, b_hat


def _pair_feature_tensor(
    early: np.ndarray,
    draw_rel: np.ndarray,
    draw_bias: np.ndarray,
    bracket: np.ndarray,
    trainer: np.ndarray,
) -> np.ndarray:
    """Build symmetric `(N, N, 6)` pairwise pace/draw/connection feature tensor for one race."""
    n = len(early)
    z = np.zeros((n, n, len(SYNERGY_FEATURES)), dtype=float)
    if n < 2:
        return z
    e = np.clip(np.where(np.isfinite(early), early, 0.5), 0.0, 1.0)
    d = np.clip(np.where(np.isfinite(draw_rel), draw_rel, 0.5), 0.0, 1.0)
    db = np.where(np.isfinite(draw_bias), draw_bias, 0.0)

    lead_ex = np.maximum(0.0, e - 0.50)
    z[:, :, 0] = lead_ex[:, None] * lead_ex[None, :]

    press = np.maximum(0.0, e - 0.55)
    tot_press = float(np.sum(press))
    other_press = np.maximum(0.0, tot_press - press[:, None] - press[None, :])
    z[:, :, 1] = np.abs(e[:, None] - e[None, :]) * np.exp(-2.0 * other_press)

    z[:, :, 2] = -np.abs(d[:, None] - d[None, :])
    z[:, :, 3] = (0.5 - 0.5 * (d[:, None] + d[None, :])) * (0.5 * (db[:, None] + db[None, :]))
    b_num = pd.to_numeric(pd.Series(bracket), errors="coerce").fillna(-1.0).to_numpy(dtype=float)
    b_ok = np.isfinite(b_num) & (b_num > 0.0)
    z[:, :, 4] = ((b_num[:, None] == b_num[None, :]) & b_ok[:, None] & b_ok[None, :]).astype(float)
    t_str = np.array(["" if x is None else str(x).strip() for x in trainer], dtype=str)
    t_ok = ~np.isin(np.char.lower(t_str), ["", "nan", "none", "<na>"])
    z[:, :, 5] = ((t_str[:, None] == t_str[None, :]) & t_ok[:, None] & t_ok[None, :]).astype(float)
    return z


def _race_dual_probs_arrays(
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form `O(N^2)` dual-stage + synergy probabilities for one race (`N >= 2`).

    Returns `(p1, p_run_top2, p_run_top3, idx_i, idx_j, p_pair_top2, p_pair_top3)`.
    """
    n = len(u1)
    u1_c = u1 - float(np.max(u1))
    e1 = np.exp(u1_c)
    p1 = e1 / float(np.sum(e1))

    idx_i, idx_j = np.triu_indices(n, k=1)
    if n == 2:
        p_run_top2 = np.ones(2, dtype=float)
        p_run_top3 = np.ones(2, dtype=float)
        p_pair_top2 = np.ones(1, dtype=float)
        p_pair_top3 = np.ones(1, dtype=float)
        return p1, p_run_top2, p_run_top3, idx_i, idx_j, p_pair_top2, p_pair_top3

    psi_c = np.clip(psi, -4.0, 4.0)
    logits_2 = u2[None, :] + psi_c
    np.fill_diagonal(logits_2, -np.inf)
    row_max = np.max(logits_2, axis=1, keepdims=True)
    e2 = np.exp(logits_2 - row_max)
    np.fill_diagonal(e2, 0.0)
    p2_given_1 = e2 / np.sum(e2, axis=1, keepdims=True)
    p12 = p1[:, None] * p2_given_1

    p2_marg = np.sum(p12, axis=0)
    p_run_top2 = p1 + p2_marg
    p_pair_top2 = p12[idx_i, idx_j] + p12[idx_j, idx_i]

    # Exact closed-form O(N^2) Stage-3 marginal & pair top-3 probabilities
    w3 = np.exp(u3 - float(np.max(u3)))
    w3_tot = float(np.sum(w3))
    denom_ij = np.maximum(w3_tot - w3[:, None] - w3[None, :], 1e-300)
    q_mat = p12 / denom_ij
    np.fill_diagonal(q_mat, 0.0)

    r_sum = np.sum(q_mat, axis=1)
    c_sum = np.sum(q_mat, axis=0)
    tot_q = float(np.sum(r_sum))
    p3_marg = w3 * np.maximum(0.0, tot_q - r_sum - c_sum)
    p_run_top3 = p_run_top2 + p3_marg

    if n == 3:
        p_pair_top3 = np.ones(len(idx_i), dtype=float)
    else:
        q_ij = q_mat[idx_i, idx_j]
        q_ji = q_mat[idx_j, idx_i]
        term_j3 = w3[idx_j] * ((r_sum[idx_i] - q_ij) + (c_sum[idx_i] - q_ji))
        term_i3 = w3[idx_i] * ((r_sum[idx_j] - q_ji) + (c_sum[idx_j] - q_ij))
        p_pair_top3 = p_pair_top2 + term_j3 + term_i3

    return p1, p_run_top2, p_run_top3, idx_i, idx_j, p_pair_top2, p_pair_top3


def dual_stage_race_probabilities(
    race_df: pd.DataFrame,
    *,
    u1: Sequence[float] | np.ndarray,
    u2: Sequence[float] | np.ndarray,
    u3: Sequence[float] | np.ndarray | None = None,
    theta_psi: Sequence[float] | np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact normalized runner `(p_1, p_top2, p_top3)` and unordered pair
    `(p_top2, p_top3, psi_pair)` tables for a single race DataFrame."""
    n = len(race_df)
    u1_a = np.asarray(u1, dtype=float)
    u2_a = np.asarray(u2, dtype=float)
    u3_a = u2_a if u3 is None else np.asarray(u3, dtype=float)
    if not (len(u1_a) == len(u2_a) == len(u3_a) == n):
        raise ValueError("u1, u2, u3, and race_df must have equal length")
    if n < 2:
        raise ValueError("dual_stage_race_probabilities requires at least 2 runners")

    early = (
        pd.to_numeric(race_df["style_early_pct"], errors="coerce").fillna(0.5).to_numpy(float)
        if "style_early_pct" in race_df.columns
        else np.full(n, 0.5, dtype=float)
    )
    d_rel = (
        pd.to_numeric(race_df["draw_rel"], errors="coerce").fillna(0.5).to_numpy(float)
        if "draw_rel" in race_df.columns
        else np.full(n, 0.5, dtype=float)
    )
    d_bias = (
        pd.to_numeric(race_df["intraday_draw_bias"], errors="coerce").fillna(0.0).to_numpy(float)
        if "intraday_draw_bias" in race_df.columns
        else np.full(n, 0.0, dtype=float)
    )
    brk = (
        pd.to_numeric(race_df["bracket"], errors="coerce").fillna(-1).to_numpy(int)
        if "bracket" in race_df.columns
        else np.arange(n, dtype=int)
    )
    trn = (
        race_df["trainer_code"].astype(str).to_numpy()
        if "trainer_code" in race_df.columns
        else np.array([f"t{i}" for i in range(n)], dtype=object)
    )

    if theta_psi is not None:
        th = np.asarray(theta_psi, dtype=float)
        if th.shape != (len(SYNERGY_FEATURES),):
            raise ValueError(
                f"theta_psi must have shape ({len(SYNERGY_FEATURES)},); got {th.shape}"
            )
        z_ten = _pair_feature_tensor(early, d_rel, d_bias, brk, trn)
        psi = np.tensordot(z_ten, th, axes=([2], [0]))
    else:
        psi = np.zeros((n, n), dtype=float)

    p1, p_r2, p_r3, idx_i, idx_j, p_p2, p_p3 = _race_dual_probs_arrays(u1_a, u2_a, u3_a, psi)
    rids = race_df["race_id"].astype(str).to_numpy()
    hids = race_df["horse_id"].astype(str).to_numpy()
    hnos = (
        pd.to_numeric(race_df["horse_no"], errors="coerce").fillna(0).to_numpy(int)
        if "horse_no" in race_df.columns
        else np.arange(1, n + 1, dtype=int)
    )

    runner_out = pd.DataFrame(
        {
            "race_id": rids,
            "horse_id": hids,
            "u": u1_a,
            "u_1": u1_a,
            "u_2": u2_a,
            "p_1": p1,
            "p_top2": p_r2,
            "p_top3": p_r3,
        },
        index=race_df.index,
    )
    pair_out = pd.DataFrame(
        {
            "race_id": np.full(len(idx_i), str(rids[0]), dtype=object),
            "horse_id_i": hids[idx_i],
            "horse_id_j": hids[idx_j],
            "horse_no_i": hnos[idx_i],
            "horse_no_j": hnos[idx_j],
            "p_top2": p_p2,
            "p_top3": p_p3,
            "psi_pair": psi[idx_i, idx_j],
        }
    )
    return runner_out, pair_out


def fit_stage23_combiner_oof(
    oof: pd.DataFrame,
    quarter: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `(b_2, w_win_2, w_cofin_2)` and `(b_3, w_win_3, w_cofin_3)` strictly on `< quarter`."""
    prior = oof[oof["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no out-of-fold rows before {quarter}")
    rids = prior["race_id"].astype(str).to_numpy()
    fin = pd.to_numeric(prior["finish"], errors="coerce").to_numpy(dtype=float)
    ln_q = pd.to_numeric(prior["ln_q"], errors="coerce").to_numpy(dtype=float)
    f_w = pd.to_numeric(prior["f_blend3"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    f_c = pd.to_numeric(prior["f_cofinish"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    coefs: list[np.ndarray] = []
    for stage in (2, 3):
        in_set = (~(fin < float(stage))) & np.isfinite(ln_q)
        if int(in_set.sum()) >= 20:
            r_in = rids[in_set]
            y_in = fin[in_set] == float(stage)
            rc_codes, _ = pd.factorize(r_in, sort=False)
            cnt_r = np.bincount(rc_codes)
            win_r = np.bincount(rc_codes, weights=y_in.astype(float))
            valid_race = (cnt_r >= 2) & (win_r >= 1.0)
            keep_sub = valid_race[rc_codes]
            idx_in = np.flatnonzero(in_set)[keep_sub]
        else:
            idx_in = np.empty(0, dtype=int)
        if len(idx_in) < 20 or int((fin[idx_in] == float(stage)).sum()) < 5:
            coefs.append(np.array([0.85, 0.50, 0.50], dtype=float))
            continue
        x_s = np.column_stack([ln_q[idx_in], f_w[idx_in], f_c[idx_in]])
        try:
            fit = fit_conditional_logit(
                x_s,
                rids[idx_in],
                fin[idx_in] == float(stage),
                ridge=np.array([1.0, 10.0, 10.0], dtype=float),
            )
            coefs.append(np.asarray(fit.coef, dtype=float))
        except FIT_ERRORS:
            coefs.append(np.array([0.85, 0.50, 0.50], dtype=float))
    return coefs[0], coefs[1]


def fit_synergy_theta_oof(
    oof: pd.DataFrame,
    quarter: str,
    *,
    u2_prior: np.ndarray,
    ridge: float = DEFAULT_SYNERGY_RIDGE,
) -> np.ndarray:
    """Fit 6-parameter pairwise synergy vector `theta_psi` strictly on `< quarter` Stage-2
    conditional outcomes `P(2nd = j | 1st = i*)` with offset `u2_j`."""
    mask_p = (oof["quarter"].astype(str) < str(quarter)).to_numpy(bool)
    if not mask_p.any():
        return np.zeros(len(SYNERGY_FEATURES), dtype=float)

    sub = oof.loc[mask_p]
    u2_sub = np.asarray(u2_prior, dtype=float)
    rids = sub["race_id"].astype(str).to_numpy()
    fin = pd.to_numeric(sub["finish"], errors="coerce").to_numpy(dtype=float)
    early = (
        pd.to_numeric(sub["style_early_pct"], errors="coerce").fillna(0.5).to_numpy(float)
        if "style_early_pct" in sub.columns
        else np.full(len(sub), 0.5, dtype=float)
    )
    d_rel = (
        pd.to_numeric(sub["draw_rel"], errors="coerce").fillna(0.5).to_numpy(float)
        if "draw_rel" in sub.columns
        else np.full(len(sub), 0.5, dtype=float)
    )
    d_bias = (
        pd.to_numeric(sub["intraday_draw_bias"], errors="coerce").fillna(0.0).to_numpy(float)
        if "intraday_draw_bias" in sub.columns
        else np.full(len(sub), 0.0, dtype=float)
    )
    brk = (
        pd.to_numeric(sub["bracket"], errors="coerce").fillna(-1).to_numpy(int)
        if "bracket" in sub.columns
        else np.zeros(len(sub), dtype=int)
    )
    trn = (
        sub["trainer_code"].astype(str).to_numpy()
        if "trainer_code" in sub.columns
        else np.array([str(i) for i in range(len(sub))], dtype=object)
    )

    order = np.argsort(rids, kind="mergesort")
    r_s = rids[order]
    starts = np.r_[0, np.flatnonzero(r_s[1:] != r_s[:-1]) + 1]
    ends = np.r_[starts[1:], len(r_s)]

    z_chunks: list[np.ndarray] = []
    rid_chunks: list[np.ndarray] = []
    won_chunks: list[np.ndarray] = []
    off_chunks: list[np.ndarray] = []

    for s_i, e_i in zip(starts, ends, strict=True):
        if e_i - s_i < 3:
            continue
        idx = order[s_i:e_i]
        f_r = fin[idx]
        w_pos = np.flatnonzero(f_r == 1.0)
        s2_pos = np.flatnonzero(f_r == 2.0)
        if len(w_pos) != 1 or len(s2_pos) == 0:
            continue
        wi = int(w_pos[0])
        rem = np.array([k for k in range(len(idx)) if k != wi], dtype=int)
        z_ten = _pair_feature_tensor(early[idx], d_rel[idx], d_bias[idx], brk[idx], trn[idx])
        z_row = z_ten[wi, rem, :]
        z_chunks.append(z_row)
        rid_chunks.append(np.full(len(rem), str(rids[idx[0]]), dtype=object))
        won_chunks.append(f_r[rem] == 2.0)
        off_chunks.append(u2_sub[idx[rem]])

    if len(z_chunks) < 5:
        return np.zeros(len(SYNERGY_FEATURES), dtype=float)

    x_mat = np.vstack(z_chunks)
    r_vec = np.concatenate(rid_chunks)
    w_vec = np.concatenate(won_chunks)
    o_vec = np.concatenate(off_chunks)
    try:
        fit = fit_conditional_logit(x_mat, r_vec, w_vec, offset=o_vec, ridge=float(ridge))
        return np.clip(np.asarray(fit.coef, dtype=float), -2.5, 2.5)
    except FIT_ERRORS:
        return np.zeros(len(SYNERGY_FEATURES), dtype=float)


# ---------------------------------------------------------------------------------------------
# 4. Base fold fitters (elastic_condlogit via L-BFGS-B, depth4 ExtraTrees, PL depth3, Co-Finish)
# ---------------------------------------------------------------------------------------------


def _encode_base_column_pair(tr_s: pd.Series, te_s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Convert numeric or string/categorical feature column pair `(train, test)` to `float32`
    strictly using `train`'s sorted vocabulary for non-numeric codes (`unseen/null -> NaN`)."""
    if pd.api.types.is_numeric_dtype(tr_s.dtype) or pd.api.types.is_bool_dtype(tr_s.dtype):
        return (
            pd.to_numeric(tr_s, errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(te_s, errors="coerce").to_numpy(dtype=np.float32),
        )
    tr_num = pd.to_numeric(tr_s, errors="coerce")
    if (
        int(tr_num.notna().sum()) >= int(0.8 * max(1, int(tr_s.notna().sum())))
        and int(tr_num.notna().sum()) > 0
    ):
        return (
            tr_num.to_numpy(dtype=np.float32),
            pd.to_numeric(te_s, errors="coerce").to_numpy(dtype=np.float32),
        )
    valid_tr = tr_s.dropna().astype(str)
    vocab = {val: float(idx) for idx, val in enumerate(sorted(set(valid_tr)))}
    if not vocab:
        return (
            np.full(len(tr_s), np.nan, dtype=np.float32),
            np.full(len(te_s), np.nan, dtype=np.float32),
        )
    tr_mapped = pd.to_numeric(tr_s.astype("object").map(vocab), errors="coerce").to_numpy(
        dtype=np.float32
    )
    te_mapped = pd.to_numeric(te_s.astype("object").map(vocab), errors="coerce").to_numpy(
        dtype=np.float32
    )
    return tr_mapped, te_mapped


def _build_full_feature_pair(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    base_features: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Assemble base store columns (encoding string codes strictly on `train`) + causal intraday
    bias + regime context + available `debut_x` interactions as aligned `float32` DataFrames."""
    tr_cols: dict[str, np.ndarray] = {}
    te_cols: dict[str, np.ndarray] = {}
    used_cols: list[str] = []

    for c in base_features:
        if c == gbm.LN_Q or c not in train.columns:
            continue
        te_series = test[c] if c in test.columns else pd.Series(np.nan, index=test.index)
        tr_arr, te_arr = _encode_base_column_pair(train[c], te_series)
        tr_cols[c] = tr_arr
        te_cols[c] = te_arr
        used_cols.append(c)

    for c in INTRADAY_COLUMNS:
        if c in train.columns and c not in used_cols:
            tr_cols[c] = pd.to_numeric(train[c], errors="coerce").to_numpy(dtype=np.float32)
            te_cols[c] = (
                pd.to_numeric(test[c], errors="coerce").to_numpy(dtype=np.float32)
                if c in test.columns
                else np.zeros(len(test), dtype=np.float32)
            )
            used_cols.append(c)

    tr_reg = build_regime_context_features(train)
    te_reg = build_regime_context_features(test)
    for c in REGIME_COLUMNS:
        if c not in used_cols:
            tr_cols[c] = tr_reg[c].to_numpy(dtype=np.float32)
            te_cols[c] = te_reg[c].to_numpy(dtype=np.float32)
            used_cols.append(c)

    if "is_debut" in train.columns and "career_starts" in train.columns:
        avail_cross = [c for c in bp.DEBUT_CROSSED if c in tr_cols]
        if avail_cross:
            tr_deb_in = pd.DataFrame(
                {
                    "is_debut": tr_cols.get(
                        "is_debut",
                        pd.to_numeric(train["is_debut"], errors="coerce").to_numpy(np.float32),
                    ),
                    "career_starts": tr_cols.get(
                        "career_starts",
                        pd.to_numeric(train["career_starts"], errors="coerce").to_numpy(np.float32),
                    ),
                    **{
                        c: np.nan_to_num(
                            tr_cols[c],
                            nan=float(np.nanmean(tr_cols[c]))
                            if np.isfinite(tr_cols[c]).any()
                            else 0.0,
                        )
                        for c in avail_cross
                    },
                },
                index=train.index,
            )
            te_deb_in = pd.DataFrame(
                {
                    "is_debut": te_cols.get(
                        "is_debut",
                        pd.to_numeric(test["is_debut"], errors="coerce").to_numpy(np.float32),
                    ),
                    "career_starts": te_cols.get(
                        "career_starts",
                        pd.to_numeric(test["career_starts"], errors="coerce").to_numpy(np.float32),
                    ),
                    **{
                        c: np.nan_to_num(
                            te_cols[c],
                            nan=float(np.nanmean(tr_cols[c]))
                            if np.isfinite(tr_cols[c]).any()
                            else 0.0,
                        )
                        for c in avail_cross
                    },
                },
                index=test.index,
            )
            tr_deb = bp.debut_interactions(tr_deb_in, crossed=avail_cross)
            te_deb = bp.debut_interactions(te_deb_in, crossed=avail_cross)
            for c in tr_deb.columns:
                if c not in used_cols:
                    tr_cols[c] = tr_deb[c].to_numpy(dtype=np.float32)
                    te_cols[c] = te_deb[c].to_numpy(dtype=np.float32)
                    used_cols.append(c)

    if not used_cols:
        raise ValueError("no feature columns found in study frame")
    return (
        pd.DataFrame(tr_cols, index=train.index),
        pd.DataFrame(te_cols, index=test.index),
        used_cols,
    )


def _prepare_linear_design(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    ln_q_train: np.ndarray,
    ln_q_test: np.ndarray,
    *,
    late_set: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize `train_x` (fold-mean fill + missing flag where train has NaNs + regime x ln_q
    crosses), returning `(X_train, X_test, is_late_col)` with `ln_q` in column 0."""
    tr_raw = train_x.to_numpy(dtype=np.float32)
    te_raw = test_x.to_numpy(dtype=np.float32)
    cols = list(train_x.columns)

    tr_list: list[np.ndarray] = [ln_q_train.astype(np.float32)[:, None]]
    te_list: list[np.ndarray] = [ln_q_test.astype(np.float32)[:, None]]
    late_flags: list[bool] = [False]

    tr_nan = np.isnan(tr_raw)
    cnt = np.maximum(1, (~tr_nan).sum(axis=0))
    means = np.where((~tr_nan).any(axis=0), np.nansum(tr_raw, axis=0) / cnt, 0.0).astype(np.float32)
    tr_filled = np.where(tr_nan, means[None, :], tr_raw)
    te_nan = np.isnan(te_raw)
    te_filled = np.where(te_nan, means[None, :], te_raw)

    stds = np.std(tr_filled, axis=0, dtype=np.float64).astype(np.float32)
    stds = np.where((~np.isfinite(stds)) | (stds < 1e-6), 1.0, stds).astype(np.float32)
    tr_z = np.clip((tr_filled - means[None, :]) / stds[None, :], -8.0, 8.0)
    te_z = np.clip((te_filled - means[None, :]) / stds[None, :], -8.0, 8.0)

    tr_list.append(tr_z)
    te_list.append(te_z)
    late_flags.extend([c in late_set for c in cols])

    # Missingness flags for columns with >= 5 missing rows in train
    has_miss = np.flatnonzero(tr_nan.sum(axis=0) >= 5)
    if len(has_miss) > 0:
        tr_m = tr_nan[:, has_miss].astype(np.float32)
        te_m = te_nan[:, has_miss].astype(np.float32)
        tr_list.append(tr_m)
        te_list.append(te_m)
        late_flags.extend([cols[j] in late_set for j in has_miss])

    # Regime x ln_q linear crosses
    ln_q_tr_c = (ln_q_train - float(np.mean(ln_q_train))).astype(np.float32)
    ln_q_te_c = (ln_q_test - float(np.mean(ln_q_train))).astype(np.float32)
    cross_targets = [
        c
        for c in ("is_handicap", "is_filly_only", "is_graded_g1_g3", "rno_norm", "field_size_norm")
        if c in train_x.columns
    ]
    if cross_targets:
        c_idx = [cols.index(c) for c in cross_targets]
        tr_cx = tr_z[:, c_idx] * ln_q_tr_c[:, None]
        te_cx = te_z[:, c_idx] * ln_q_te_c[:, None]
        tr_list.append(tr_cx)
        te_list.append(te_cx)
        late_flags.extend([False] * len(c_idx))

    return (
        np.hstack(tr_list),
        np.hstack(te_list),
        np.asarray(late_flags, dtype=bool),
    )


def _fit_lbfgs_condlogit(
    x_mat: np.ndarray,
    race_id: np.ndarray,
    won: np.ndarray,
    penalty: np.ndarray,
) -> np.ndarray:
    """Fast `O(N * K)` L-BFGS-B solver for L2-penalized within-race conditional logit on wide
    matrices (`K ~ 600..1300`) without allocating a dense `K x K` Hessian."""
    order, starts, sizes, y_norm, n_races = _prepare_grouped_races(race_id, won)
    x_g = x_mat[order]
    pen = np.asarray(penalty, dtype=np.float64)
    inv_n = 1.0 / float(n_races)

    def _obj_grad(coef: np.ndarray) -> tuple[float, np.ndarray]:
        u = (x_g @ coef.astype(np.float32)).astype(np.float64)
        p, lse_rep = _race_softmax_grouped(u, starts, sizes)
        nll = -float(np.sum(y_norm * (u - lse_rep))) * inv_n
        reg = 0.5 * float(np.dot(pen, coef * coef)) * inv_n
        diff = ((p - y_norm) * inv_n).astype(np.float32)
        grad = (x_g.T @ diff).astype(np.float64) + (pen * coef) * inv_n
        return nll + reg, grad

    k = x_mat.shape[1]
    c0 = np.zeros(k, dtype=np.float64)
    c0[0] = 1.0
    res = minimize(
        _obj_grad,
        c0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 120, "ftol": 1e-9, "gtol": 1e-6},
    )
    if not np.all(np.isfinite(res.x)):
        raise RuntimeError("L-BFGS-B conditional logit produced non-finite coefficients")
    return res.x.astype(np.float64)


def _predict_from_margin(
    margin: np.ndarray, race_id: np.ndarray, ln_q: np.ndarray
) -> dict[str, np.ndarray]:
    codes, n_r = gbm._codes(race_id)
    d = margin - ln_q
    f = d - (np.bincount(codes, weights=d, minlength=n_r) / np.bincount(codes))[codes]
    u = ln_q + f
    p = gbm._softmax(u, codes, n_r)
    return {"p": p, "f": f, "u": u}


def _adaptive_gbm_params(base: Mapping[str, Any], n_rows: int) -> dict[str, Any]:
    out = dict(base)
    leaf_cap = max(5, n_rows // 15)
    out["min_data_in_leaf"] = int(min(int(out.get("min_data_in_leaf", 200)), leaf_cap))
    if n_rows < 1000:
        out["min_sum_hessian_in_leaf"] = min(float(out.get("min_sum_hessian_in_leaf", 1.0)), 0.2)
    env_thr = os.environ.get("HORSETRACK_GBM_THREADS", "").strip()
    if env_thr.isdigit() and int(env_thr) >= 1:
        out["num_threads"] = int(env_thr)
    return out


def _stack_cofinish_frame(
    df: pd.DataFrame, x_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build conditional Stage-2 (`~(finish < 2)`) and Stage-3 (`~(finish < 3)`) choice sets."""
    fin = pd.to_numeric(df["finish"], errors="coerce").to_numpy(dtype=float)
    rids = df["race_id"].astype(str).to_numpy()
    q_arr = wr.market_q(df)
    dates = df["race_date"].to_numpy()

    meta_parts: list[pd.DataFrame] = []
    x_parts: list[pd.DataFrame] = []
    for stage in (2, 3):
        in_set = ~(fin < float(stage))
        if not in_set.any():
            continue
        r_sub = rids[in_set]
        t_sub = fin[in_set] == float(stage)
        codes, n_r = gbm._codes(r_sub)
        cnt_r = np.bincount(codes, minlength=n_r)
        win_r = np.bincount(codes, weights=t_sub.astype(float), minlength=n_r)
        keep = (cnt_r[codes] >= 2) & (win_r[codes] > 0.0)
        if not keep.any():
            continue
        idx_keep = np.flatnonzero(in_set)[keep]
        q_s = q_arr[idx_keep]
        r_s = np.array([f"{r}:s{stage}" for r in rids[idx_keep]], dtype=object)
        c_s, nr_s = gbm._codes(r_s)
        q_norm = q_s / np.bincount(c_s, weights=q_s, minlength=nr_s)[c_s]
        meta_parts.append(
            pd.DataFrame(
                {
                    "race_id": r_s,
                    "race_date": dates[idx_keep],
                    "won": (fin[idx_keep] == float(stage)),
                    "q": q_norm,
                }
            )
        )
        x_parts.append(x_df.iloc[idx_keep].reset_index(drop=True))
    if not meta_parts:
        raise ValueError("no valid Stage-2/3 races in training fold for gbm_cofinish_depth4")
    meta = pd.concat(meta_parts, ignore_index=True)
    x_cat = pd.concat(x_parts, ignore_index=True)
    order = np.argsort(_days(meta["race_date"]), kind="mergesort")
    return meta.iloc[order].reset_index(drop=True), x_cat.iloc[order].reset_index(drop=True)


def fit_job(
    job: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    spec: Mapping[str, Any],
    decision: str,
) -> dict[str, Any]:
    """Fit one `(quarter, job)` base model on `train` and return `test` OOF predictions."""
    base_feats = list(spec["features_by_decision"][decision])
    tr_x, te_x, feat_cols = _build_full_feature_pair(train, test, base_features=base_feats)

    ln_q_tr = np.log(wr.market_q(train))
    ln_q_te = np.log(wr.market_q(test))
    rid_tr = train["race_id"].astype(str).to_numpy()
    rid_te = test["race_id"].astype(str).to_numpy()
    won_tr = train["won"].to_numpy(dtype=bool)
    inner_k = int(spec["inner_splits"])
    embargo = int(spec["embargo_days"])

    if job == ELASTIC_CONDLOGIT:
        late_set = set(spec.get("late_features", ()))
        x_tr, x_te, is_late = _prepare_linear_design(
            tr_x, te_x, ln_q_tr, ln_q_te, late_set=late_set
        )
        r_grid = [float(r) for r in spec["ridge_grid"]]
        late_mult = float(spec.get("late_multiplier", DEFAULT_LATE_MULTIPLIER))
        best_r = r_grid[0]
        best_loss = np.inf
        splits = list(inner_folds(train["race_date"], n_splits=inner_k, embargo_days=embargo))
        for r_val in r_grid:
            pen = np.where(is_late, r_val * late_mult, r_val)
            pen[0] = 0.0
            tot_loss = 0.0
            tot_races = 0
            for fit_idx, val_idx in splits:
                c_in = _fit_lbfgs_condlogit(x_tr[fit_idx], rid_tr[fit_idx], won_tr[fit_idx], pen)
                m_val = (x_tr[val_idx] @ c_in.astype(np.float32)).astype(np.float64)
                p_val = _predict_from_margin(m_val, rid_tr[val_idx], ln_q_tr[val_idx])["p"]
                l_sum, n_r = gbm._winner_loss_sum(p_val, rid_tr[val_idx], won_tr[val_idx])
                tot_loss += l_sum
                tot_races += n_r
            avg_l = tot_loss / max(1, tot_races)
            if avg_l < best_loss:
                best_loss = avg_l
                best_r = r_val
        pen_full = np.where(is_late, best_r * late_mult, best_r)
        pen_full[0] = 0.0
        coef = _fit_lbfgs_condlogit(x_tr, rid_tr, won_tr, pen_full)
        margin_te = (x_te @ coef.astype(np.float32)).astype(np.float64)
        return {
            "pred": _predict_from_margin(margin_te, rid_te, ln_q_te),
            "meta": {"ridge": best_r, "n_cols": int(x_tr.shape[1])},
        }

    rounds_grid = [int(r) for r in spec["rounds_grid"]]
    configs = spec["gbm_configs"]

    if job == GBM_DEPTH4_ET:
        params = _adaptive_gbm_params(configs["depth4_et"], len(train))
        tr_gbm = pd.concat(
            [
                pd.DataFrame(
                    {
                        "race_id": rid_tr,
                        "race_date": train["race_date"].to_numpy(),
                        "won": won_tr,
                        "q": wr.market_q(train),
                    },
                    index=train.index,
                ),
                tr_x,
            ],
            axis=1,
        )
        te_gbm = pd.concat(
            [
                pd.DataFrame(
                    {
                        "race_id": rid_te,
                        "race_date": test["race_date"].to_numpy(),
                        "won": test["won"].to_numpy(dtype=bool),
                        "q": wr.market_q(test),
                    },
                    index=test.index,
                ),
                te_x,
            ],
            axis=1,
        )
        rf = gbm.fit_rounds(
            tr_gbm,
            te_gbm,
            features=feat_cols,
            rounds_grid=rounds_grid,
            inner_splits=inner_k,
            embargo_days=embargo,
            params=params,
            native_nan=True,
        )
        pr = rf.model.predict(te_x, rid_te, ln_q_te)
        return {
            "pred": {"p": pr.p, "f": pr.f, "u": pr.u},
            "meta": {"rounds": int(rf.rounds), "n_cols": len(feat_cols)},
        }

    if job == GBM_PL_DEPTH3:
        params = _adaptive_gbm_params(configs["pl_depth3"], len(train))
        fin_tr = pd.to_numeric(train["finish"], errors="coerce").to_numpy(dtype=float)
        pl_weights = tuple(float(w) for w in spec.get("pl_stage_weights", gbm.PL_STAGE_WEIGHTS))
        grid_sorted = sorted({int(r) for r in rounds_grid})
        totals = dict.fromkeys(grid_sorted, 0.0)
        n_val_races = 0
        for fit_idx, val_idx in inner_folds(
            train["race_date"], n_splits=inner_k, embargo_days=embargo
        ):
            m_in = gbm.fit_gbm_plackett_luce(
                tr_x.iloc[fit_idx],
                rid_tr[fit_idx],
                fin_tr[fit_idx],
                ln_q_tr[fit_idx],
                num_boost_round=grid_sorted[-1],
                params=params,
                native_nan=True,
                stage_weights=pl_weights,
            )
            r_v = rid_tr[val_idx]
            f_v = fin_tr[val_idx]
            lq_v = ln_q_tr[val_idx]
            x_v = tr_x.iloc[val_idx]
            n_r_v = int(len(np.unique(r_v[f_v == 1.0])))
            for r_cnt in grid_sorted:
                sc = m_in._margin(x_v, lq_v, num_iteration=r_cnt)
                totals[r_cnt] += gbm.pl_top3_loss(sc, f_v, r_v, stage_weights=pl_weights)
            n_val_races += max(1, n_r_v)
        best_rounds = min(grid_sorted, key=lambda r: (totals[r] / max(1, n_val_races), r))
        model_pl = gbm.fit_gbm_plackett_luce(
            tr_x,
            rid_tr,
            fin_tr,
            ln_q_tr,
            num_boost_round=best_rounds,
            params=params,
            native_nan=True,
            stage_weights=pl_weights,
        )
        pr = model_pl.predict(te_x, rid_te, ln_q_te)
        return {
            "pred": {"p": pr.p, "f": pr.f, "u": pr.u},
            "meta": {"rounds": int(best_rounds), "n_cols": len(feat_cols)},
        }

    if job == GBM_COFINISH_DEPTH4:
        meta_st, x_st = _stack_cofinish_frame(train, tr_x)
        params = _adaptive_gbm_params(configs["cofinish_depth4"], len(meta_st))
        tr_cf = pd.concat([meta_st, x_st], axis=1)
        te_cf = pd.concat(
            [
                pd.DataFrame(
                    {
                        "race_id": rid_te,
                        "race_date": test["race_date"].to_numpy(),
                        "won": test["won"].to_numpy(dtype=bool),
                        "q": wr.market_q(test),
                    },
                    index=test.index,
                ),
                te_x,
            ],
            axis=1,
        )
        rf = gbm.fit_rounds(
            tr_cf,
            te_cf,
            features=feat_cols,
            rounds_grid=rounds_grid,
            inner_splits=inner_k,
            embargo_days=embargo,
            params=params,
            native_nan=True,
        )
        pr = rf.model.predict(te_x, rid_te, ln_q_te)
        return {
            "pred": {"p": pr.p, "f": pr.f, "u": pr.u},
            "meta": {"rounds": int(rf.rounds), "n_cols": len(feat_cols)},
        }

    raise ValueError(f"unknown job: {job!r}")


# ---------------------------------------------------------------------------------------------
# 5. Batch probability evaluation, log-loss scoring, spec & score_study
# ---------------------------------------------------------------------------------------------


def _batch_dual_probabilities(
    rows: pd.DataFrame,
    *,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    theta_psi: np.ndarray | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact normalized runner and pair tables over all races in `rows` using vectorized
    per-race `O(N^2)` matrix blocks."""
    n = len(rows)
    rids = rows["race_id"].astype(str).to_numpy()
    hids = rows["horse_id"].astype(str).to_numpy()
    hnos = (
        pd.to_numeric(rows["horse_no"], errors="coerce").fillna(0).to_numpy(int)
        if "horse_no" in rows.columns
        else np.zeros(n, dtype=int)
    )
    early = (
        pd.to_numeric(rows["style_early_pct"], errors="coerce").fillna(0.5).to_numpy(float)
        if "style_early_pct" in rows.columns
        else np.full(n, 0.5, dtype=float)
    )
    d_rel = (
        pd.to_numeric(rows["draw_rel"], errors="coerce").fillna(0.5).to_numpy(float)
        if "draw_rel" in rows.columns
        else np.full(n, 0.5, dtype=float)
    )
    d_bias = (
        pd.to_numeric(rows["intraday_draw_bias"], errors="coerce").fillna(0.0).to_numpy(float)
        if "intraday_draw_bias" in rows.columns
        else np.full(n, 0.0, dtype=float)
    )
    brk = (
        pd.to_numeric(rows["bracket"], errors="coerce").fillna(-1).to_numpy(int)
        if "bracket" in rows.columns
        else np.zeros(n, dtype=int)
    )
    trn = (
        rows["trainer_code"].astype(str).to_numpy()
        if "trainer_code" in rows.columns
        else np.array([str(i) for i in range(n)], dtype=object)
    )

    order = np.argsort(rids, kind="mergesort")
    r_s = rids[order]
    starts = np.r_[0, np.flatnonzero(r_s[1:] != r_s[:-1]) + 1]
    ends = np.r_[starts[1:], n]

    p1_out = np.full(n, np.nan, dtype=float)
    pr2_out = np.full(n, np.nan, dtype=float)
    pr3_out = np.full(n, np.nan, dtype=float)

    pr_rid: list[np.ndarray] = []
    pr_hi: list[np.ndarray] = []
    pr_hj: list[np.ndarray] = []
    pr_ni: list[np.ndarray] = []
    pr_nj: list[np.ndarray] = []
    pr_p2: list[np.ndarray] = []
    pr_p3: list[np.ndarray] = []
    pr_psi: list[np.ndarray] = []

    th = None if theta_psi is None else np.asarray(theta_psi, dtype=float)

    for s_i, e_i in zip(starts, ends, strict=True):
        idx = order[s_i:e_i]
        nr = len(idx)
        if nr < 2:
            continue
        if not (np.all(np.isfinite(u1[idx])) and np.all(np.isfinite(u2[idx]))):
            continue
        if th is not None:
            z_ten = _pair_feature_tensor(early[idx], d_rel[idx], d_bias[idx], brk[idx], trn[idx])
            psi_r = np.tensordot(z_ten, th, axes=([2], [0]))
        else:
            psi_r = np.zeros((nr, nr), dtype=float)
        p1, pr2, pr3, ii, ij, pp2, pp3 = _race_dual_probs_arrays(u1[idx], u2[idx], u3[idx], psi_r)
        p1_out[idx] = p1
        pr2_out[idx] = pr2
        pr3_out[idx] = pr3

        h_r = hids[idx]
        no_r = hnos[idx] if np.any(hnos[idx] > 0) else np.arange(1, nr + 1, dtype=int)
        # Canonical ordering by horse_no when distinct, else local index
        swap = (no_r[ii] > no_r[ij]) & (no_r[ii] > 0) & (no_r[ij] > 0)
        fi = np.where(swap, ij, ii)
        fj = np.where(swap, ii, ij)
        pr_rid.append(np.full(len(ii), str(rids[idx[0]]), dtype=object))
        pr_hi.append(h_r[fi])
        pr_hj.append(h_r[fj])
        pr_ni.append(no_r[fi])
        pr_nj.append(no_r[fj])
        pr_p2.append(pp2)
        pr_p3.append(pp3)
        pr_psi.append(psi_r[fi, fj])

    runner_df = pd.DataFrame(
        {
            "race_id": rids,
            "horse_id": hids,
            "u": u1,
            "u_1": u1,
            "u_2": u2,
            "u_3": u3,
            "p_1": p1_out,
            "p_top2": pr2_out,
            "p_top3": pr3_out,
        },
        index=rows.index,
    )
    if pr_rid:
        pair_df = pd.DataFrame(
            {
                "race_id": np.concatenate(pr_rid),
                "horse_id_i": np.concatenate(pr_hi),
                "horse_id_j": np.concatenate(pr_hj),
                "horse_no_i": np.concatenate(pr_ni),
                "horse_no_j": np.concatenate(pr_nj),
                "p_top2": np.concatenate(pr_p2),
                "p_top3": np.concatenate(pr_p3),
                "psi_pair": np.concatenate(pr_psi),
            }
        )
    else:
        pair_df = pd.DataFrame(
            columns=[
                "race_id",
                "horse_id_i",
                "horse_id_j",
                "horse_no_i",
                "horse_no_j",
                "p_top2",
                "p_top3",
                "psi_pair",
            ]
        )
    return runner_df, pair_df


def _per_race_win_logloss(rows: pd.DataFrame, p_win: np.ndarray) -> pd.Series:
    rids = rows["race_id"].astype(str).to_numpy()
    won = rows["won"].to_numpy(dtype=bool)
    ok = np.isfinite(p_win) & (p_win > 0.0)
    p_safe = np.clip(np.where(ok, p_win, 1.0), 1e-12, 1.0)
    w_ok = won & ok
    if not w_ok.any():
        return pd.Series(dtype=float)
    s = pd.Series(-np.log(p_safe[w_ok]), index=rids[w_ok])
    return s.groupby(level=0, sort=False).mean()


def _per_race_top2_pair_logloss(rows: pd.DataFrame, pair_df: pd.DataFrame) -> pd.Series:
    """Exact unordered `{1st, 2nd}` pair log loss `-ln P({1st, 2nd})` on races with unique
    `1st` and `2nd` finishers (`91%` of playbook bets are `枠連` and `馬連` top-2 pair pools)."""
    if pair_df.empty:
        return pd.Series(dtype=float)
    fin = pd.to_numeric(rows["finish"], errors="coerce").to_numpy(dtype=float)

    w1 = rows.loc[fin == 1.0, ["race_id", "horse_id"]]
    w2 = rows.loc[fin == 2.0, ["race_id", "horse_id"]]
    c1 = w1.groupby("race_id", sort=False)["horse_id"].agg(["count", "first"])
    c2 = w2.groupby("race_id", sort=False)["horse_id"].agg(["count", "first"])
    valid = pd.merge(
        c1[c1["count"] == 1],
        c2[c2["count"] == 1],
        left_index=True,
        right_index=True,
        suffixes=("_1", "_2"),
    )
    if valid.empty:
        return pd.Series(dtype=float)

    target_set = {
        (str(rid), str(row["first_1"]), str(row["first_2"])) for rid, row in valid.iterrows()
    } | {(str(rid), str(row["first_2"]), str(row["first_1"])) for rid, row in valid.iterrows()}
    p_r = pair_df["race_id"].astype(str).to_numpy()
    p_i = pair_df["horse_id_i"].astype(str).to_numpy()
    p_j = pair_df["horse_id_j"].astype(str).to_numpy()
    p_v = pd.to_numeric(pair_df["p_top2"], errors="coerce").to_numpy(dtype=float)

    hit_rids: list[str] = []
    hit_ll: list[float] = []
    for rid_k, hi_k, hj_k, pv_k in zip(p_r, p_i, p_j, p_v, strict=True):
        if (rid_k, hi_k, hj_k) in target_set and np.isfinite(pv_k) and pv_k > 0.0:
            hit_rids.append(rid_k)
            hit_ll.append(-float(np.log(max(pv_k, 1e-12))))
    if not hit_rids:
        return pd.Series(dtype=float)
    return pd.Series(hit_ll, index=hit_rids).groupby(level=0, sort=False).mean()


def build_spec(
    *,
    quarters: Sequence[str] = DEFAULT_QUARTERS,
    decisions: Sequence[str] = ("BET", "T-3"),
    primary_decision: str = "BET",
    features_by_decision: Mapping[str, Sequence[str]],
    late_features: Sequence[str] = (),
    rounds_grid: Sequence[int] = DEFAULT_ROUNDS_GRID,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    late_multiplier: float = DEFAULT_LATE_MULTIPLIER,
    gbm_configs: Mapping[str, Mapping[str, Any]] = DEFAULT_GBM_CONFIGS,
    pl_stage_weights: Sequence[float] = gbm.PL_STAGE_WEIGHTS,
    synergy_ridge: float = DEFAULT_SYNERGY_RIDGE,
    buffer_minutes: float = DEFAULT_BUFFER_MINUTES,
    prior_races_weight: float = DEFAULT_PRIOR_RACES_WEIGHT,
    embargo_days: int = 7,
    inner_splits: int = 2,
    model_start: str = "2003-01-01",
    bootstrap: Mapping[str, Any] | None = None,
    upstream_ref: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    qs = [str(q) for q in quarters]
    if len(qs) < 2:
        raise ValueError(
            "dual-stage ordering study requires >= 2 quarters (1 burn-in + >= 1 scored)"
        )
    decs = [str(d) for d in decisions]
    if primary_decision not in decs:
        raise ValueError(f"primary_decision {primary_decision!r} must be in decisions {decs}")
    boot = dict(bootstrap or {"n_boot": 10000, "level": 0.95, "seed": TICKET})
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "quarters": qs,
        "burn_in": qs[0],
        "decisions": decs,
        "primary_decision": str(primary_decision),
        "features_by_decision": {str(d): [str(c) for c in features_by_decision[d]] for d in decs},
        "late_features": [str(c) for c in late_features],
        "intraday_bias": {
            "buffer_minutes": float(buffer_minutes),
            "prior_races_weight": float(prior_races_weight),
            "columns": list(INTRADAY_COLUMNS),
        },
        "regime_columns": list(REGIME_COLUMNS),
        "win_members": list(WIN_MEMBERS),
        "orderings": list(ORDERINGS),
        "synergy_features": list(SYNERGY_FEATURES),
        "synergy_ridge": float(synergy_ridge),
        "rounds_grid": [int(r) for r in rounds_grid],
        "ridge_grid": [float(r) for r in ridge_grid],
        "late_multiplier": float(late_multiplier),
        "gbm_configs": {str(k): dict(v) for k, v in gbm_configs.items()},
        "pl_stage_weights": [float(w) for w in pl_stage_weights],
        "embargo_days": int(embargo_days),
        "inner_splits": int(inner_splits),
        "model_start": str(model_start),
        "bootstrap": boot,
        "upstream_ref": dict(upstream_ref or {}),
        "selection_rule": (
            "highest paired gain vs market baseline at primary_decision across all scored quarters "
            "(no simplest-first discard of OOF blends)"
        ),
    }


_FORK_CTX: dict[str, Any] = {}


def _fork_worker(task: tuple[str, str]) -> tuple[str, str, dict[str, Any] | str, float]:
    quarter, job = task
    ctx = _FORK_CTX
    kept: pd.DataFrame = ctx["kept"]
    day: np.ndarray = ctx["day"]
    q_labels: np.ndarray = ctx["q_labels"]
    first_day: np.datetime64 = ctx["first_day"]
    spec: Mapping[str, Any] = ctx["spec"]
    decision: str = ctx["decision"]

    t0 = time.perf_counter()
    _, cutoff = wr._quarter_bounds(quarter, int(spec["embargo_days"]))
    try:
        tr_mask = (day <= np.datetime64(cutoff, "D")) & (day >= first_day)
        train = kept.loc[tr_mask]
        if train.empty:
            raise ValueError(f"no training rows in [{first_day}, {cutoff}]")
        test = kept.loc[q_labels == quarter]
        res: dict[str, Any] | str = fit_job(job, train, test, spec=spec, decision=decision)
    except FIT_ERRORS as exc:
        res = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - t0
    status = "failed" if isinstance(res, str) else "fitted"
    print(
        f"[#1368] {decision} {quarter} {job}: {status} ({elapsed:.1f}s)",
        file=sys.stderr,
        flush=True,
    )
    return quarter, job, res, elapsed


def _run_job_sync(
    task: tuple[str, str],
    *,
    kept: pd.DataFrame,
    day: np.ndarray,
    q_labels: np.ndarray,
    first_day: np.datetime64,
    spec: Mapping[str, Any],
    decision: str,
    say: Callable[[str], None],
) -> tuple[str, str, dict[str, Any] | str, float]:
    q_k, job_k = task
    t0 = time.perf_counter()
    _, cutoff = wr._quarter_bounds(q_k, int(spec["embargo_days"]))
    try:
        tr_m = (day <= np.datetime64(cutoff, "D")) & (day >= first_day)
        tr_sub = kept.loc[tr_m]
        if tr_sub.empty:
            raise ValueError(f"no training rows up to {cutoff}")
        res_k: dict[str, Any] | str = fit_job(
            job_k, tr_sub, kept.loc[q_labels == q_k], spec=spec, decision=decision
        )
    except FIT_ERRORS as exc:
        res_k = f"{type(exc).__name__}: {exc}"
    sec = time.perf_counter() - t0
    st_lbl = "failed" if isinstance(res_k, str) else "fitted"
    say(f"[#1368] {decision} {q_k} {job_k}: {st_lbl} ({sec:.1f}s)")
    return q_k, job_k, res_k, sec


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    data_builds: Mapping[str, str] | None = None,
    export_root: Path | None = None,
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> DualStageResult:
    """Score the frozen `japan-dual-stage-order-v1` family across `decisions x quarters`, append
    one `RunRecord` per `(member/ordering, decision)`, and export per-quarter parquets outside
    the repository."""
    fam_id = str(spec["family_id"])
    frozen_hash = registry.frozen_spec_hash(fam_id)
    expected_hash = _spec_hash(dict(spec))
    if frozen_hash != expected_hash:
        raise SpecNotFrozen(
            f"family {fam_id!r} must be frozen under {expected_hash}, got {frozen_hash!r}"
        )

    say = (lambda msg: print(msg, file=sys.stderr, flush=True)) if log is None else log
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = quarters[1:]
    boot = spec["bootstrap"]
    sources = tuple(spec.get("sources", ("jravan", "jrdb", "teamnave")))

    comp_rows: list[dict[str, Any]] = []
    blend_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    records: list[RunRecord] = []
    export_dirs: dict[str, Path] = {}

    for decision in spec["decisions"]:
        dec = str(decision)
        raw_df = frames[dec]
        kept, _ = drop_ineligible(raw_df, "q")
        kept = kept.reset_index(drop=True)
        # Attach strictly causal same-day track-bias columns
        bias_df = compute_intraday_track_bias(
            kept,
            decision=dec,
            buffer_minutes=float(spec["intraday_bias"]["buffer_minutes"]),
            prior_races_weight=float(spec["intraday_bias"]["prior_races_weight"]),
        )
        for col in INTRADAY_COLUMNS:
            kept[col] = bias_df[col].to_numpy(dtype=np.float32)

        day = _days(kept["race_date"])
        q_labels = wr._quarters(kept["race_date"])
        first_day = np.datetime64(str(spec["model_start"]), "D")
        active_qs = [q for q in quarters if (q_labels == q).any()]
        tasks = [(q, j) for q in active_qs for j in JOBS]

        if int(workers) > 1 and sys.platform == "linux":
            _FORK_CTX.update(
                {
                    "kept": kept,
                    "day": day,
                    "q_labels": q_labels,
                    "first_day": first_day,
                    "spec": spec,
                    "decision": dec,
                }
            )
            try:
                mp_ctx = mp.get_context("fork")
                ran = []
                wave = max(int(workers) * 2, 1)
                for w_start in range(0, len(tasks), wave):
                    chunk = tasks[w_start : w_start + wave]
                    with ProcessPoolExecutor(
                        max_workers=min(int(workers), len(chunk)),
                        mp_context=mp_ctx,
                    ) as pool_ex:
                        ran.extend(pool_ex.map(_fork_worker, chunk))
            finally:
                _FORK_CTX.clear()
        else:
            if int(workers) > 1:
                with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                    ran = list(
                        ex.map(
                            lambda t, _k=kept, _d=day, _ql=q_labels, _fd=first_day, _dec=dec: (
                                _run_job_sync(
                                    t,
                                    kept=_k,
                                    day=_d,
                                    q_labels=_ql,
                                    first_day=_fd,
                                    spec=spec,
                                    decision=_dec,
                                    say=say,
                                )
                            ),
                            tasks,
                        )
                    )
            else:
                ran = [
                    _run_job_sync(
                        t,
                        kept=kept,
                        day=day,
                        q_labels=q_labels,
                        first_day=first_day,
                        spec=spec,
                        decision=dec,
                        say=say,
                    )
                    for t in tasks
                ]

        job_results = {(q_k, j_k): (res_k, sec_k) for q_k, j_k, res_k, sec_k in ran}
        sub_mask = np.isin(q_labels, active_qs)
        rows = kept.loc[sub_mask].copy().reset_index(drop=True)
        rows["quarter"] = q_labels[sub_mask]
        ln_q_rows = np.log(wr.market_q(rows))
        rows["ln_q"] = ln_q_rows

        preds: dict[str, dict[str, np.ndarray]] = {}
        for j_name in JOBS:
            p_arr = np.full(len(rows), np.nan, dtype=float)
            f_arr = np.full(len(rows), np.nan, dtype=float)
            u_arr = np.full(len(rows), np.nan, dtype=float)
            failed_j = False
            for q_k in active_qs:
                got, sec = job_results[(q_k, j_name)]
                fit_rows.append(
                    {
                        "decision": dec,
                        "quarter": q_k,
                        "job": j_name,
                        "seconds": round(float(sec), 2),
                        "status": "failed" if isinstance(got, str) else "ok",
                        "detail": got if isinstance(got, str) else json.dumps(got["meta"]),
                    }
                )
                if isinstance(got, str):
                    failures[f"{j_name}:{dec}:{q_k}"] = got
                    failed_j = True
                else:
                    qm = rows["quarter"].to_numpy() == q_k
                    p_arr[qm] = got["pred"]["p"]
                    f_arr[qm] = got["pred"]["f"]
                    u_arr[qm] = got["pred"]["u"]
            if not failed_j:
                preds[j_name] = {"p": p_arr, "f": f_arr, "u": u_arr}

        # Build 3-family OOF simplex blend (`blend_3fam`) strictly `< q`
        if all(m in preds for m in STAGE1_JOBS):
            oof_s1 = pd.DataFrame(
                {
                    "quarter": rows["quarter"].to_numpy(),
                    "race_id": rows["race_id"].astype(str).to_numpy(),
                    "won": rows["won"].to_numpy(dtype=bool),
                    "ln_q": ln_q_rows,
                    **{m: preds[m]["f"] for m in STAGE1_JOBS},
                }
            )
            p_b = np.full(len(rows), np.nan, dtype=float)
            f_b = np.full(len(rows), np.nan, dtype=float)
            u_b = np.full(len(rows), np.nan, dtype=float)
            # Runner agreement score = negative cross-family SD of race-centered margins
            f_stack = np.column_stack([preds[m]["f"] for m in STAGE1_JOBS])
            agree_raw = -np.nanstd(f_stack, axis=1)
            agree_score = np.where(np.isfinite(agree_raw), agree_raw, 0.0)

            for q_k in active_qs[1:]:
                w_vec, b_hat = fit_simplex_blend_oof(oof_s1, q_k, margin_cols=STAGE1_JOBS)
                qm = rows["quarter"].to_numpy() == q_k
                m_q = b_hat * ln_q_rows[qm] + (f_stack[qm] @ w_vec)
                pr_q = _predict_from_margin(
                    m_q, rows["race_id"].astype(str).to_numpy()[qm], ln_q_rows[qm]
                )
                p_b[qm] = pr_q["p"]
                f_b[qm] = pr_q["f"]
                u_b[qm] = pr_q["u"]
                blend_rows.append(
                    {
                        "decision": dec,
                        "quarter": q_k,
                        "b": round(b_hat, 4),
                        **{
                            f"w_{m}": round(float(w_vec[idx]), 4)
                            for idx, m in enumerate(STAGE1_JOBS)
                        },
                    }
                )
            # Populate burn-in quarter active_qs[0] with equal-weight margin for `< active_qs[1]`
            q0_m = rows["quarter"].to_numpy() == active_qs[0]
            if q0_m.any():
                w_eq = np.full(len(STAGE1_JOBS), 1.0 / len(STAGE1_JOBS))
                pr_0 = _predict_from_margin(
                    ln_q_rows[q0_m] + (f_stack[q0_m] @ w_eq),
                    rows["race_id"].astype(str).to_numpy()[q0_m],
                    ln_q_rows[q0_m],
                )
                p_b[q0_m] = pr_0["p"]
                f_b[q0_m] = pr_0["f"]
                u_b[q0_m] = pr_0["u"]
            preds[BLEND_3FAM] = {"p": p_b, "f": f_b, "u": u_b}
        else:
            agree_score = np.zeros(len(rows), dtype=float)
            failures[f"{BLEND_3FAM}:{dec}"] = "missing Stage-1 component"

        # Prepare export root for this decision
        fam_dir = model_dir(dec, root=export_root) / f"{fam_id}-{expected_hash[:16]}"
        export_dirs[dec] = fam_dir
        for q_k in scored_quarters:
            (fam_dir / q_k).mkdir(parents=True, exist_ok=True)

        # Export Win member predictions & score paired win_ll vs market q_d
        scored_mask = rows["quarter"].isin(scored_quarters).to_numpy(bool)
        rows_sc = rows.loc[scored_mask].reset_index(drop=True)
        mkt_q_sc = wr.market_q(rows_sc)
        mkt_win_ll = _per_race_win_logloss(rows_sc, mkt_q_sc)
        race_meta = (
            rows_sc[["race_id", "meeting_id", "quarter"]]
            .drop_duplicates("race_id")
            .set_index("race_id")
        )

        for m_name in WIN_MEMBERS:
            if m_name not in preds:
                records.append(
                    RunRecord(
                        hypothesis_id=str(spec["hypothesis_id"]),
                        family_id=fam_id,
                        variant=f"{m_name}:{dec}",
                        ticket=int(spec["ticket"]),
                        git_sha=git_sha,
                        data_builds=dict(data_builds or {}),
                        sources=sources,
                        fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                        components={"member": m_name, "kind": "win_member"},
                        params={"decision": dec, "member": m_name, "pool": "WIN"},
                        metrics=(),
                        status="failed",
                        notes={"error": failures.get(f"{m_name}:{dec}", "component failed")},
                    )
                )
                continue

            p_sc = preds[m_name]["p"][scored_mask]
            mem_ll = _per_race_win_logloss(rows_sc, p_sc)
            common_r = mkt_win_ll.index.intersection(mem_ll.index)
            diff_s = mkt_win_ll.reindex(common_r) - mem_ll.reindex(common_r)
            clust_s = race_meta.loc[common_r, "meeting_id"]
            ci = paired_bootstrap(
                diff_s,
                clust_s,
                n_boot=int(boot["n_boot"]),
                level=float(boot["level"]),
                seed=int(boot["seed"]),
            )
            comp_rows.append(
                {
                    "member": m_name,
                    "decision": dec,
                    "reference": "market_board",
                    "metric": "win_ll",
                    "period": ALL,
                    "races": len(common_r),
                    "meetings": int(clust_s.nunique()),
                    "gain": float(ci.mean),
                    "lo": float(ci.lo),
                    "hi": float(ci.hi),
                }
            )
            f_metrics: list[FoldMetric] = [
                FoldMetric(
                    fold=ALL,
                    metric="win_ll_gain",
                    value=float(ci.mean),
                    lo=float(ci.lo),
                    hi=float(ci.hi),
                    n=len(common_r),
                ),
            ]
            for q_k in scored_quarters:
                qm_full = rows["quarter"].to_numpy() == q_k
                if qm_full.any():
                    pd.DataFrame(
                        {
                            "race_id": rows.loc[qm_full, "race_id"].astype(str).to_numpy(),
                            "horse_id": rows.loc[qm_full, "horse_id"].astype(str).to_numpy(),
                            "p": preds[m_name]["p"][qm_full],
                            "f": preds[m_name]["f"][qm_full],
                            "u": preds[m_name]["u"][qm_full],
                        }
                    ).to_parquet(fam_dir / q_k / f"{m_name}-predictions.parquet", index=False)
                q_rids = race_meta.index[race_meta["quarter"] == q_k].intersection(common_r)
                if len(q_rids) > 0:
                    f_metrics.append(
                        FoldMetric(
                            fold=q_k,
                            metric="win_ll_gain",
                            value=float(diff_s.reindex(q_rids).mean()),
                            lo=None,
                            hi=None,
                            n=len(q_rids),
                        )
                    )
            records.append(
                RunRecord(
                    hypothesis_id=str(spec["hypothesis_id"]),
                    family_id=fam_id,
                    variant=f"{m_name}:{dec}",
                    ticket=int(spec["ticket"]),
                    git_sha=git_sha,
                    data_builds=dict(data_builds or {}),
                    sources=sources,
                    fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                    components={"member": m_name, "kind": "win_member"},
                    params={"decision": dec, "member": m_name, "pool": "WIN"},
                    metrics=tuple(f_metrics),
                    status="scored",
                )
            )

        # Build & score the 3 orderings (`order_blend_3fam_discounted`, `order_dual_stage_plain`,
        # `order_dual_stage_synergy`) strictly `< q`
        mkt_pair_ll: pd.Series | None = None
        rows_oof = rows.copy()
        if BLEND_3FAM in preds:
            rows_oof["f_blend3"] = preds[BLEND_3FAM]["f"]
            rows_oof["u"] = preds[BLEND_3FAM]["u"]
            _, mkt_pairs_sc = _batch_dual_probabilities(
                rows_sc,
                u1=np.log(mkt_q_sc),
                u2=np.log(mkt_q_sc),
                u3=np.log(mkt_q_sc),
                theta_psi=None,
            )
            mkt_pair_ll = _per_race_top2_pair_logloss(rows_sc, mkt_pairs_sc)
        if GBM_COFINISH_DEPTH4 in preds:
            rows_oof["f_cofinish"] = preds[GBM_COFINISH_DEPTH4]["f"]

        if True:
            for ord_name in ORDERINGS:
                needs_cofin = ord_name != ORDER_BLEND_DISCOUNTED
                missing_dep: str | None = None
                if BLEND_3FAM not in preds:
                    missing_dep = failures.get(f"{BLEND_3FAM}:{dec}", f"{BLEND_3FAM} unavailable")
                elif needs_cofin and GBM_COFINISH_DEPTH4 not in preds:
                    missing_dep = failures.get(
                        f"{GBM_COFINISH_DEPTH4}:{dec}", f"{GBM_COFINISH_DEPTH4} unavailable"
                    )
                if missing_dep is not None or mkt_pair_ll is None:
                    records.append(
                        RunRecord(
                            hypothesis_id=str(spec["hypothesis_id"]),
                            family_id=fam_id,
                            variant=f"{ord_name}:{dec}",
                            ticket=int(spec["ticket"]),
                            git_sha=git_sha,
                            data_builds=dict(data_builds or {}),
                            sources=sources,
                            fold_scheme=(
                                f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}"
                            ),
                            components={"ordering": ord_name, "kind": "dual_stage_ordering"},
                            params={"decision": dec, "ordering": ord_name, "pool": "QUINELLA"},
                            metrics=(),
                            status="failed",
                            notes={"error": missing_dep or "upstream ordering component failed"},
                        )
                    )
                    continue
                pair_sc_parts: list[pd.DataFrame] = []
                for q_k in active_qs[1:]:
                    qm = rows_oof["quarter"].to_numpy() == q_k
                    if not qm.any():
                        continue
                    sub_q = rows_oof.loc[qm].reset_index(drop=True)
                    u1_q = preds[BLEND_3FAM]["u"][qm]

                    if ord_name == ORDER_BLEND_DISCOUNTED:
                        g2, g3 = bp.fit_stage_discounts(
                            rows_oof[["quarter", "race_id", "finish", "u"]], q_k
                        )
                        ln_p1_q = np.log(gbm.race_softmax(u1_q, sub_q["race_id"].to_numpy()))
                        u2_q = float(g2) * ln_p1_q
                        u3_q = float(g3) * ln_p1_q
                        theta_q: np.ndarray | None = None
                        stage_json = {
                            "ordering": ord_name,
                            "quarter": q_k,
                            "gammas": [float(g2), float(g3)],
                        }
                    else:
                        c2, c3 = fit_stage23_combiner_oof(rows_oof, q_k)
                        u2_all = (
                            c2[0] * rows_oof["ln_q"].to_numpy(float)
                            + c2[1] * rows_oof["f_blend3"].to_numpy(float)
                            + c2[2] * rows_oof["f_cofinish"].to_numpy(float)
                        )
                        u3_all = (
                            c3[0] * rows_oof["ln_q"].to_numpy(float)
                            + c3[1] * rows_oof["f_blend3"].to_numpy(float)
                            + c3[2] * rows_oof["f_cofinish"].to_numpy(float)
                        )
                        u2_q = u2_all[qm]
                        u3_q = u3_all[qm]
                        if ord_name == ORDER_DUAL_SYNERGY:
                            prior_m = (rows_oof["quarter"].astype(str) < str(q_k)).to_numpy(bool)
                            theta_q = fit_synergy_theta_oof(
                                rows_oof,
                                q_k,
                                u2_prior=u2_all[prior_m],
                                ridge=float(spec["synergy_ridge"]),
                            )
                        else:
                            theta_q = None
                        stage_json = {
                            "ordering": ord_name,
                            "quarter": q_k,
                            "gammas": [float(c2[0]), float(c3[0])],
                            "stage2_coef": [float(x) for x in c2],
                            "stage3_coef": [float(x) for x in c3],
                            "theta_psi": [float(x) for x in theta_q]
                            if theta_q is not None
                            else [0.0] * len(SYNERGY_FEATURES),
                            "synergy_features": list(SYNERGY_FEATURES),
                        }
                        if ord_name == ORDER_DUAL_SYNERGY:
                            stage_rows.append(
                                {
                                    "decision": dec,
                                    "quarter": q_k,
                                    "b2": round(float(c2[0]), 4),
                                    "w2_win": round(float(c2[1]), 4),
                                    "w2_cofin": round(float(c2[2]), 4),
                                    **{
                                        f"psi_{fn}": round(float(theta_q[idx]), 4)
                                        for idx, fn in enumerate(SYNERGY_FEATURES)
                                    },
                                }
                            )

                    run_q, pair_q = _batch_dual_probabilities(
                        sub_q, u1=u1_q, u2=u2_q, u3=u3_q, theta_psi=theta_q
                    )
                    run_q["agree_score"] = agree_score[qm]
                    run_q["intraday_draw_ae"] = sub_q["intraday_draw_ae"].to_numpy(float)
                    run_q["intraday_front_ae"] = sub_q["intraday_front_ae"].to_numpy(float)

                    if q_k in scored_quarters:
                        q_dir = fam_dir / q_k
                        run_q.to_parquet(q_dir / f"{ord_name}-top3.parquet", index=False)
                        pair_q.to_parquet(q_dir / f"{ord_name}-pairs.parquet", index=False)
                        (q_dir / f"{ord_name}-stages.json").write_text(
                            json.dumps(stage_json, indent=2), encoding="utf-8"
                        )
                        pair_sc_parts.append(pair_q)

                pair_sc_all = (
                    pd.concat(pair_sc_parts, ignore_index=True) if pair_sc_parts else pd.DataFrame()
                )
                ord_pair_ll = _per_race_top2_pair_logloss(rows_sc, pair_sc_all)
                comm_p = mkt_pair_ll.index.intersection(ord_pair_ll.index)
                diff_p = mkt_pair_ll.reindex(comm_p) - ord_pair_ll.reindex(comm_p)
                clust_p = race_meta.loc[comm_p, "meeting_id"]
                ci_p = paired_bootstrap(
                    diff_p,
                    clust_p,
                    n_boot=int(boot["n_boot"]),
                    level=float(boot["level"]),
                    seed=int(boot["seed"]),
                )
                comp_rows.append(
                    {
                        "member": ord_name,
                        "decision": dec,
                        "reference": "market_board",
                        "metric": "top2_pair_ll",
                        "period": ALL,
                        "races": len(comm_p),
                        "meetings": int(clust_p.nunique()),
                        "gain": float(ci_p.mean),
                        "lo": float(ci_p.lo),
                        "hi": float(ci_p.hi),
                    }
                )
                ord_metrics = [
                    FoldMetric(
                        fold=ALL,
                        metric="top2_pair_ll_gain",
                        value=float(ci_p.mean),
                        lo=float(ci_p.lo),
                        hi=float(ci_p.hi),
                        n=len(comm_p),
                    ),
                ]
                for q_k in scored_quarters:
                    q_r = race_meta.index[race_meta["quarter"] == q_k].intersection(comm_p)
                    if len(q_r) > 0:
                        ord_metrics.append(
                            FoldMetric(
                                fold=q_k,
                                metric="top2_pair_ll_gain",
                                value=float(diff_p.reindex(q_r).mean()),
                                lo=None,
                                hi=None,
                                n=len(q_r),
                            )
                        )
                records.append(
                    RunRecord(
                        hypothesis_id=str(spec["hypothesis_id"]),
                        family_id=fam_id,
                        variant=f"{ord_name}:{dec}",
                        ticket=int(spec["ticket"]),
                        git_sha=git_sha,
                        data_builds=dict(data_builds or {}),
                        sources=sources,
                        fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                        components={"ordering": ord_name, "kind": "dual_stage_ordering"},
                        params={"decision": dec, "ordering": ord_name, "pool": "QUINELLA"},
                        metrics=tuple(ord_metrics),
                        status="scored",
                    )
                )

    registry.append_many(records)
    comp_df = pd.DataFrame(comp_rows)
    prim = str(spec["primary_decision"])
    win_sub = comp_df[(comp_df["decision"] == prim) & (comp_df["metric"] == "win_ll")]
    chosen_win = (
        str(win_sub.sort_values(["gain", "member"], ascending=[False, True]).iloc[0]["member"])
        if not win_sub.empty
        else BLEND_3FAM
    )
    ord_sub = comp_df[(comp_df["decision"] == prim) & (comp_df["metric"] == "top2_pair_ll")]
    chosen_ord = (
        str(ord_sub.sort_values(["gain", "member"], ascending=[False, True]).iloc[0]["member"])
        if not ord_sub.empty
        else ORDER_DUAL_SYNERGY
    )
    return DualStageResult(
        comparison=comp_df,
        blend_weights=pd.DataFrame(blend_rows),
        stage_params=pd.DataFrame(stage_rows),
        fits=pd.DataFrame(fit_rows),
        failures=failures,
        chosen_win_member=chosen_win,
        chosen_ordering=chosen_ord,
        export_dirs=export_dirs,
        variant_count=registry.family_size(fam_id),
    )
