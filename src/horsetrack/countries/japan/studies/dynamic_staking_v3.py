"""Dynamic concave-impact covariance staking v3 & 0a-upgraded Exacta/Trio portfolio validation
(#1372, epic #1185).

Implements the 3-Model Frontier Council (GPT-6 Astra, Claude Fable 5.2, Gemini) pre-live study:
1. Exact `0a` (`dual_stage_order`) ordered `FORECAST` (`p12[i, j]`) & unordered `TRIO` (`p_trio`)
   combination probabilities from `(u_1, u_2, u_3, psi_{ij})`, preserving `u_1 != u_2` `裏`
   reversal asymmetry and exact runner/pair marginals.
2. Pool-specific fine `PLACE` expected-dividend bands (`<1.8x, 1.8–3.2x, 3.2–6.5x, >=6.5x`) using
   true causal `E[D | hit] = ev_raw / p_hit` (avoiding `E[D^2|hit]/E[D|hit]` variance inflation),
   plus pre-frozen `#1345` odds bands for `FORECAST` and `TRIO`.
3. Strictly `< q` with 7-day embargo (`race_date <= quarter_start(q) - 7d`) meeting-clustered
   inverse-variance WLS + DerSimonian–Laird Empirical-Bayes per-pool `kappa_lcb(q, pool)`.
4. 6-pool (`WIN, PLACE, BRACKET_QUINELLA, QUINELLA, FORECAST, TRIO`) `0a` top-3 state payoff
   covariance `Sigma_race` + guaranteed-PSD two-component epistemic covariance `Omega_ep`
   (`rho_race = 0.25`).
5. Greedy marginal concave-covariance utility selection (`Delta U_k > 0`, replacing chalk-biased
   `1/SD` pre-truncation) + cyclic `¥100`-grid coordinate ascent in `[100, 10_000]`.
6. 6-pool variable-stake `S_pool` own-stake dilution settlement (with 5% dividend haircut and
   half-depth stress modes), chronological 3-venue Saturday outlay & peak intraday funding `F_d`,
   paired meeting contrasts (`Delta_{5-4}`, `Delta_{6-4}`, `Delta_{6-5}`), and D7 meeting
   bootstrap + Hansen SPA & Romano-Wolf StepM (`FWER = 0.05`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval import snooping
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import Registry, _spec_hash
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc

TICKET = 1372
FAMILY_ID = "japan-dynamic-staking-v3"
HYPOTHESIS_ID = "E1372_V3"

CORE_4_POOLS: tuple[str, ...] = ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")
FIVE_POOLS: tuple[str, ...] = (*CORE_4_POOLS, "FORECAST")
SIX_POOLS: tuple[str, ...] = (*CORE_4_POOLS, "FORECAST", "TRIO")

V3_POOL_RATES: dict[str, float] = {
    "WIN": 0.80,
    "PLACE": 0.80,
    "BRACKET_QUINELLA": 0.775,
    "QUINELLA": 0.775,
    "FORECAST": 0.75,
    "TRIO": 0.75,
}

MIN_STAKE_YEN = 100
STAKE_STEP_YEN = 100
DEFAULT_MAX_STAKE_YEN = 10_000
FLAT_COMP_STAKE_YEN = 1_000
RISK_SCALES_YEN: tuple[float, ...] = (120_000.0, 200_000.0, 300_000.0)
DEFAULT_MAX_TICKETS = 6
DEFAULT_EMBARGO_DAYS = 7
DEFAULT_MIN_KAPPA_MEETINGS = 50
DEFAULT_FALLBACK_KAPPA = 0.50
KAPPA_MIN = 0.25
KAPPA_MAX = 1.25
DEFAULT_RHO_RACE = 0.25
BLOCK_SIZE = 5
STEPM_FWER = 0.05
_SWEEP_MAX = 16
_HALF_DIV_STEP = 0.5 * ee.DIVIDEND_STEP

PLACE_FINE_BANDS: tuple[str, ...] = ("pl_lt1.8x", "pl_1.8_3.2x", "pl_3.2_6.5x", "pl_ge6.5x")
CORE_ODDS_BANDS: tuple[str, ...] = ("lt6x", "6_15x", "15_30x", "ge30x")
FORECAST_ODDS_BANDS: tuple[str, ...] = (
    "fc_lt8x",
    "fc_8_18x",
    "fc_18_35x",
    "fc_35_75x",
    "fc_75_150x",
    "fc_150_350x",
    "fc_ge350x",
)
TRIO_ODDS_BANDS: tuple[str, ...] = (
    "tr_lt12x",
    "tr_12_30x",
    "tr_30_70x",
    "tr_70_160x",
    "tr_160_350x",
    "tr_350_800x",
    "tr_ge800x",
)

POOL_SHORTLIST_CAPS: dict[str, int] = {
    "WIN": 6,
    "PLACE": 6,
    "BRACKET_QUINELLA": 8,
    "QUINELLA": 12,
    "FORECAST": 24,
    "TRIO": 32,
}


class SpecNotFrozen(RuntimeError):
    """The registry does not hold this frozen spec for `japan-dynamic-staking-v3`."""


@dataclass(frozen=True)
class DualStageOrderingCard:
    u1: np.ndarray
    u2: np.ndarray
    u3: np.ndarray
    psi: np.ndarray
    horse_ids: tuple[str, ...]
    horse_nos: np.ndarray
    brackets: np.ndarray
    k_places: int = 3


@dataclass(frozen=True)
class V3VariantSpec:
    name: str
    horizon_mode: str  # "t3_unified" or "two_pass_t3_bet"
    pools: tuple[str, ...]
    place_fine_bands: bool
    kappa_mode: str  # "fixed_0.5" or "expanding_eb"
    risk_scale_yen: float  # 0.0 for flat_1000
    max_win_dutch: int
    max_waku_dutch: int
    max_place_dutch: int = 1
    max_quinella_dutch: int = 1
    max_forecast_wheel: int = 0
    max_trio_wheel: int = 0
    max_tickets: int = DEFAULT_MAX_TICKETS
    max_stake_yen: int = DEFAULT_MAX_STAKE_YEN


@dataclass(frozen=True)
class DynamicStakingV3Result:
    returns: pd.DataFrame
    contrasts: pd.DataFrame
    stress_tests: pd.DataFrame
    funding_profile: pd.DataFrame
    kappa_schedule: pd.DataFrame
    exotic_logloss: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


# ---------------------------------------------------------------------------------------------
# 1. Exact 0a ordered Exacta (`p12`) & unordered Trio (`p_trio`) + `u_3` algebraic recovery
# ---------------------------------------------------------------------------------------------


def recover_u3_from_stages(
    u1: Sequence[float] | np.ndarray,
    u2: Sequence[float] | np.ndarray,
    f_blend3: Sequence[float] | np.ndarray,
    *,
    stage2_coef: Sequence[float],
    stage3_coef: Sequence[float],
) -> np.ndarray:
    """Recover exact `u_3` from `(u_1, u_2, f_blend3)` and `stage2_coef`/`stage3_coef`.

    In `dual_stage_order`, `u_1 = ln_q + f_blend3`, `u_2 = b2*ln_q + w2_w*f_blend3 + w2_c*f_cof`,
    and `u_3 = b3*ln_q + w3_w*f_blend3 + w3_c*f_cof`. Falls back to `u_2` if `|w2_c| < 1e-6`.
    """
    u1_a = np.asarray(u1, dtype=float)
    u2_a = np.asarray(u2, dtype=float)
    f_a = np.asarray(f_blend3, dtype=float)
    if len(stage2_coef) < 3 or len(stage3_coef) < 3:
        return u2_a.copy()
    b2, w2_w, w2_c = float(stage2_coef[0]), float(stage2_coef[1]), float(stage2_coef[2])
    b3, w3_w, w3_c = float(stage3_coef[0]), float(stage3_coef[1]), float(stage3_coef[2])
    if abs(w2_c) < 1e-6 or not np.all(np.isfinite(f_a)):
        return u2_a.copy()
    ln_q = u1_a - f_a
    f_cof = (u2_a - b2 * ln_q - w2_w * f_a) / w2_c
    u3 = b3 * ln_q + w3_w * f_a + w3_c * f_cof
    return np.where(np.isfinite(u3), u3, u2_a)


def _dual_stage_p1_p12(
    u1: np.ndarray,
    u2: np.ndarray,
    psi: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(u1)
    e1 = np.exp(u1 - float(np.max(u1)))
    p1 = e1 / float(np.sum(e1))
    psi_c = (
        np.clip(np.asarray(psi, dtype=float), -4.0, 4.0)
        if psi is not None and np.asarray(psi).shape == (n, n)
        else np.zeros((n, n), dtype=float)
    )
    logits_2 = u2[None, :] + psi_c
    np.fill_diagonal(logits_2, -np.inf)
    row_max = np.max(logits_2, axis=1, keepdims=True)
    e2 = np.exp(logits_2 - row_max)
    np.fill_diagonal(e2, 0.0)
    p2_given_1 = e2 / np.sum(e2, axis=1, keepdims=True)
    p12 = p1[:, None] * p2_given_1
    return p1, p12


def dual_exacta_probs_race(
    u1: Any,
    u2: Any,
    psi: Any,
    horse_nos: Sequence[int],
) -> dict[str, float]:
    """Exact `0a` ordered top-2 (`i 1st, j 2nd`, `i != j`) Exacta probabilities."""
    u1_a = np.asarray(u1, dtype=float)
    u2_a = np.asarray(u2, dtype=float)
    nos = np.asarray(horse_nos, dtype=int)
    n = len(u1_a)
    if n < 3 or len(u2_a) != n or len(nos) != n:
        return {}
    if not (np.all(np.isfinite(u1_a)) and np.all(np.isfinite(u2_a))):
        return {}
    _, p12 = _dual_stage_p1_p12(u1_a, u2_a, psi)
    out: dict[str, float] = {}
    for i in range(n):
        ni = int(nos[i])
        row = p12[i]
        for j in range(n):
            if i != j:
                out[f"{ni},{int(nos[j])}"] = float(row[j])
    return out


def dual_trio_probs_race(
    u1: Any,
    u2: Any,
    u3: Any,
    psi: Any,
    horse_nos: Sequence[int],
) -> dict[str, float]:
    """Exact `0a` unordered top-3 (`a < b < c`) Trio probabilities."""
    u1_a = np.asarray(u1, dtype=float)
    u2_a = np.asarray(u2, dtype=float)
    u3_a = np.asarray(u3, dtype=float)
    nos = np.asarray(horse_nos, dtype=int)
    n = len(u1_a)
    if n < 4 or len(u2_a) != n or len(u3_a) != n or len(nos) != n:
        return {}
    if not (np.all(np.isfinite(u1_a)) and np.all(np.isfinite(u2_a)) and np.all(np.isfinite(u3_a))):
        return {}
    _, p12 = _dual_stage_p1_p12(u1_a, u2_a, psi)
    w3 = np.exp(u3_a - float(np.max(u3_a)))
    w3_tot = float(np.sum(w3))
    denom_ij = np.maximum(w3_tot - w3[:, None] - w3[None, :], 1e-300)
    q_mat = p12 / denom_ij
    np.fill_diagonal(q_mat, 0.0)
    q_sym = q_mat + q_mat.T

    out: dict[str, float] = {}
    for i in range(n - 2):
        ni = int(nos[i])
        wi = float(w3[i])
        for j in range(i + 1, n - 1):
            nj = int(nos[j])
            wj = float(w3[j])
            q_ij = float(q_sym[i, j])
            for k in range(j + 1, n):
                nk = int(nos[k])
                prob = float(w3[k]) * q_ij + wj * float(q_sym[i, k]) + wi * float(q_sym[j, k])
                a, b, c = sorted((ni, nj, nk))
                out[f"{a},{b},{c}"] = prob
    return out


# ---------------------------------------------------------------------------------------------
# 2. Pool-specific fine PLACE expected-dividend bands & causal E[D | hit]
# ---------------------------------------------------------------------------------------------


def compute_place_expected_dividend(
    ev_raw: Any,
    p_hit: Any,
    *,
    fallback_odds: Any = None,
) -> np.ndarray:
    """Return true causal conditional expected dividend `E[D | hit] = ev_raw / p_hit`,
    never `(sd_ticket^2 + ev_raw^2) / ev_raw = E[D^2 | hit] / E[D | hit]`."""
    ev_a = np.asarray(ev_raw, dtype=float)
    p_a = np.asarray(p_hit, dtype=float)
    fb = (
        np.asarray(fallback_odds, dtype=float)
        if fallback_odds is not None
        else np.full_like(ev_a, 2.0, dtype=float)
    )
    ok = np.isfinite(ev_a) & (ev_a > 0.0) & np.isfinite(p_a) & (p_a > 1e-6)
    out = np.where(ok, ev_a / np.maximum(p_a, 1e-6), fb)
    return np.clip(out, 1.0, 999.9)


def pool_odds_bands(pool: str, *, place_fine: bool = True) -> tuple[str, ...]:
    p = str(pool)
    if p == "PLACE" and place_fine:
        return PLACE_FINE_BANDS
    if p == "FORECAST":
        return FORECAST_ODDS_BANDS
    if p == "TRIO":
        return TRIO_ODDS_BANDS
    return CORE_ODDS_BANDS


def classify_v3_odds_band(pool: str, odds: float, *, place_fine: bool = True) -> str:
    val = float(odds) if np.isfinite(odds) else 10.0
    p = str(pool)
    if p == "PLACE" and place_fine:
        if val < 1.8:
            return "pl_lt1.8x"
        if val < 3.2:
            return "pl_1.8_3.2x"
        if val < 6.5:
            return "pl_3.2_6.5x"
        return "pl_ge6.5x"
    if p == "FORECAST":
        edges = ee.EXACTA_ODDS_EDGES
        for idx, edge in enumerate(edges):
            if val < edge:
                return FORECAST_ODDS_BANDS[idx]
        return FORECAST_ODDS_BANDS[-1]
    if p == "TRIO":
        edges = ee.TRIO_ODDS_EDGES
        for idx, edge in enumerate(edges):
            if val < edge:
                return TRIO_ODDS_BANDS[idx]
        return TRIO_ODDS_BANDS[-1]
    return rmc.classify_odds_band(val)


def quarter_start_date(quarter: str) -> date:
    q = str(quarter).strip()
    year = int(q[:4])
    q_num = int(q[-1])
    month = 1 + 3 * (q_num - 1)
    return date(year, month, 1)


def embargo_cutoff_date(quarter: str, embargo_days: int = DEFAULT_EMBARGO_DAYS) -> date:
    return quarter_start_date(quarter) - timedelta(days=int(embargo_days))


# ---------------------------------------------------------------------------------------------
# 3. Strictly `< q` + 7-day embargo DerSimonian-Laird meeting-clustered EB per-pool `kappa_lcb`
# ---------------------------------------------------------------------------------------------


def fit_expanding_eb_pool_kappa(
    df: pd.DataFrame,
    *,
    target_quarter: str,
    pools: Sequence[str] = CORE_4_POOLS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    min_meetings: int = DEFAULT_MIN_KAPPA_MEETINGS,
    fallback_kappa: float = DEFAULT_FALLBACK_KAPPA,
) -> dict[str, float]:
    """Fit strictly `< target_quarter` (with `embargo_days` gap) meeting-clustered inverse-variance
    WLS optimism regression + DerSimonian–Laird Empirical-Bayes per-pool `kappa_lcb`."""
    pool_list = [str(p) for p in pools]
    default_map = {p: float(fallback_kappa) for p in pool_list}
    if df.empty or "race_date" not in df.columns:
        return default_map

    cut_iso = embargo_cutoff_date(target_quarter, embargo_days=embargo_days).isoformat()
    rd_str = df["race_date"].astype(str).str.slice(0, 10).to_numpy()
    q_col = df["quarter"].astype(str).to_numpy() if "quarter" in df.columns else None

    ev = pd.to_numeric(df["ev_meta_post"], errors="coerce").to_numpy(dtype=float)
    se = pd.to_numeric(df["se_meta_est"], errors="coerce").to_numpy(dtype=float)
    dml = (
        pd.to_numeric(df["conf_dml"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "conf_dml" in df.columns
        else np.ones(len(df), dtype=float)
    )
    st = (
        df["starter"].fillna(True).to_numpy(dtype=bool)
        if "starter" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    rf = (
        df["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    nj = (
        ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    nf = (
        ~df["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in df.columns
        else np.ones(len(df), dtype=bool)
    )

    mask = (
        (rd_str <= cut_iso)
        & st
        & (~rf)
        & nj
        & nf
        & np.isfinite(ev)
        & (ev > 1.0)
        & np.isfinite(se)
        & (se > 1e-6)
        & (dml > 0.0)
    )
    if q_col is not None:
        mask &= q_col < str(target_quarter)
    if not mask.any():
        return default_map

    sub = df.loc[mask].reset_index(drop=True)
    meetings = (
        sub["race_date"].astype(str).str.slice(0, 10) + ":" + sub["venue"].astype(str)
        if "venue" in sub.columns
        else sub["race_date"].astype(str).str.slice(0, 10)
    )
    if int(meetings.nunique()) < int(min_meetings):
        return default_map

    hit = sub["hit"].fillna(False).to_numpy(dtype=bool)
    div_col = "dividend_yen" if "dividend_yen" in sub.columns else "dividend"
    div = pd.to_numeric(sub[div_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = np.where(hit, div / 100.0, 0.0)
    e_sub = pd.to_numeric(sub["ev_meta_post"], errors="coerce").to_numpy(dtype=float)
    s_sub = pd.to_numeric(sub["se_meta_est"], errors="coerce").to_numpy(dtype=float)
    o_sub = (
        np.maximum(
            1.1, pd.to_numeric(sub["odds_eff_d"], errors="coerce").fillna(4.0).to_numpy(float)
        )
        if "odds_eff_d" in sub.columns
        else np.full(len(sub), 4.0, dtype=float)
    )
    # Mild race-ticket count weighting so 300-combo exotic grids do not drown 1-ticket pools
    if "race_id" in sub.columns:
        r_cnt = (
            sub.groupby(["race_id", "pool"], sort=False)["pool"]
            .transform("count")
            .to_numpy(dtype=float)
        )
    else:
        r_cnt = np.ones(len(sub), dtype=float)
    w = 1.0 / (np.maximum(o_sub - 1.0, 0.5) * np.sqrt(np.maximum(r_cnt, 1.0)))
    d_opt = e_sub - y

    denom_all = float(np.sum(w * np.square(s_sub)))
    if denom_all <= 1e-12:
        return default_map
    k_all = float(np.sum(w * s_sub * d_opt) / denom_all)

    m_codes, _ = pd.factorize(meetings.to_numpy(), sort=False)
    n_m_tot = int(m_codes.max()) + 1 if len(m_codes) else 0
    p_arr = sub["pool"].astype(str).to_numpy()

    k_hat: dict[str, float] = {}
    v_hat: dict[str, float] = {}
    for p in pool_list:
        pm = p_arr == p
        if not pm.any():
            continue
        n_mp = len(np.unique(m_codes[pm]))
        if n_mp < max(15, int(min_meetings) // 3):
            continue
        wp = w[pm]
        sp = s_sub[pm]
        dp = d_opt[pm]
        a_p = float(np.sum(wp * np.square(sp)))
        if a_p <= 1e-12:
            continue
        kp = float(np.sum(wp * sp * dp) / a_p)
        psi_i = wp * sp * (dp - kp * sp)
        m_sums = np.bincount(m_codes[pm], weights=psi_i, minlength=n_m_tot)
        vp = float(np.sum(np.square(m_sums)) / (a_p * a_p))
        k_hat[p] = kp
        v_hat[p] = max(vp, 1e-4)

    if len(k_hat) <= 1:
        k_clip = float(np.clip(k_all, KAPPA_MIN, KAPPA_MAX))
        return {p: float(np.clip(k_hat.get(p, k_clip), KAPPA_MIN, KAPPA_MAX)) for p in pool_list}

    # DerSimonian-Laird between-pool heterogeneity tau^2 floored at structural prior SD 0.30 (0.09)
    inv_v = np.array([1.0 / v_hat[p] for p in k_hat], dtype=float)
    ks = np.array([k_hat[p] for p in k_hat], dtype=float)
    sum_iv = float(np.sum(inv_v))
    k_fe = float(np.sum(inv_v * ks) / sum_iv)
    q_stat = float(np.sum(inv_v * np.square(ks - k_fe)))
    c_dl = sum_iv - float(np.sum(np.square(inv_v))) / sum_iv
    tau_dl_sq = max(0.0, (q_stat - float(len(k_hat) - 1)) / max(c_dl, 1e-9))
    omega_sq = max(tau_dl_sq, 0.09)

    out: dict[str, float] = {}
    k_prior = float(np.clip(k_fe if np.isfinite(k_fe) else k_all, KAPPA_MIN, KAPPA_MAX))
    for p in pool_list:
        if p not in k_hat:
            out[p] = k_prior
            continue
        shrink = omega_sq / (omega_sq + v_hat[p])
        kp_eb = k_prior + shrink * (k_hat[p] - k_prior)
        out[p] = float(np.clip(kp_eb, KAPPA_MIN, KAPPA_MAX))
    return out


# ---------------------------------------------------------------------------------------------
# 4. 6-pool versioned 2D monotone ridge meta-calibrator (for fine-band PLACE + FORECAST + TRIO)
# ---------------------------------------------------------------------------------------------


def _build_v3_pool_2d_design(
    df: pd.DataFrame,
    *,
    pool: str,
    place_fine: bool = True,
    cont_stats: rmc._ContDesignStats | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build smooth monotone 2D `(EV_raw, pool_odds_band)` + fine-regime ridge design for any of
    the 6 pools without mutating frozen `#1370` `ODDS_BANDS`."""
    n = len(df)
    bands = pool_odds_bands(pool, place_fine=place_fine)
    ev_c = np.clip(df["ev_raw"].to_numpy(dtype=float), 0.05, 3.50) - 1.0
    hinges = [rmc._softplus(ev_c - (knot - 1.0)) for knot in rmc.HINGE_KNOTS]

    b_col = df["v3_odds_band"].astype(str).to_numpy()
    cols_list: list[np.ndarray] = []
    lam_list: list[float] = []
    is_band_int: list[bool] = []
    monotone_idx: list[int] = []

    for b_name in bands:
        ind = (b_col == b_name).astype(float)
        cols_list.append(ind)
        lam_list.append(rmc.DEFAULT_LAMBDA_BAND_INT)
        is_band_int.append(True)

        monotone_idx.append(len(cols_list))
        cols_list.append(ind * ev_c)
        lam_list.append(rmc.DEFAULT_LAMBDA_SLOPE)
        is_band_int.append(False)

        for h_vec in hinges:
            monotone_idx.append(len(cols_list))
            cols_list.append(ind * h_vec)
            lam_list.append(rmc.DEFAULT_LAMBDA_HINGE)
            is_band_int.append(False)

    for col_name, levels in (
        ("sub_regime", rmc.SUB_REGIMES),
        ("fine_class", rmc.FINE_CLASSES),
        ("weight_type", rmc.WEIGHT_TYPES),
        ("rno_band", rmc.RNO_BANDS),
        ("venue_tier", rmc.VENUE_TIERS),
        ("field_band", rmc.FIELD_BANDS),
    ):
        vals = df[col_name].astype(str).to_numpy() if col_name in df.columns else np.full(n, "")
        for lvl in levels:
            cols_list.append((vals == lvl).astype(float))
            lam_list.append(rmc.DEFAULT_LAMBDA_REGIME)
            is_band_int.append(False)

    filly = (
        pd.to_numeric(df["is_filly_only"], errors="coerce").fillna(0.0).to_numpy(float) > 0.5
        if "is_filly_only" in df.columns
        else np.zeros(n, dtype=bool)
    )
    cols_list.append((~filly).astype(float))
    lam_list.append(rmc.DEFAULT_LAMBDA_REGIME)
    is_band_int.append(False)
    cols_list.append(filly.astype(float))
    lam_list.append(rmc.DEFAULT_LAMBDA_REGIME)
    is_band_int.append(False)

    if cont_stats is not None and len(cont_stats.cont_cols) > 0:
        for j, cname in enumerate(cont_stats.cont_cols):
            if not cont_stats.active[j] or cname not in df.columns:
                cols_list.append(np.zeros(n, dtype=float))
            else:
                raw_v = pd.to_numeric(df[cname], errors="coerce").to_numpy(dtype=float)
                z_v = np.where(
                    np.isfinite(raw_v),
                    np.clip((raw_v - cont_stats.means[j]) / cont_stats.stds[j], -4.0, 4.0),
                    0.0,
                )
                cols_list.append(z_v)
            lam_list.append(rmc.DEFAULT_LAMBDA_CONT)
            is_band_int.append(False)

    return (
        np.column_stack(cols_list) if cols_list else np.zeros((n, 0), dtype=float),
        np.asarray(lam_list, dtype=float),
        np.asarray(is_band_int, dtype=bool),
        monotone_idx,
    )


def fit_v3_pool_meta_calibrator_oof(
    df_pool: pd.DataFrame,
    *,
    pool: str,
    quarters: Sequence[str],
    place_fine: bool = True,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
) -> pd.DataFrame:
    """Fit strictly `< q` (with `embargo_days` gap) 2D monotone ridge meta-calibrator for `pool`."""
    p = str(pool)
    if p not in V3_POOL_RATES:
        raise ValueError(f"unsupported v3 pool: {p!r}")
    work = df_pool.copy().reset_index(drop=True)
    if work.empty:
        work["ev_meta_post"] = np.zeros(0, dtype=float)
        work["se_meta_est"] = np.zeros(0, dtype=float)
        return work

    odds_eff = np.maximum(
        1.05, pd.to_numeric(work["odds_eff_d"], errors="coerce").fillna(4.0).to_numpy(dtype=float)
    )
    work["odds_eff_d"] = odds_eff
    work["v3_odds_band"] = [
        classify_v3_odds_band(p, float(o), place_fine=place_fine) for o in odds_eff
    ]
    if "payout_rate_boost" not in work.columns:
        pr = (
            pd.to_numeric(work["payout_rate_race"], errors="coerce")
            .fillna(V3_POOL_RATES[p])
            .to_numpy(dtype=float)
            if "payout_rate_race" in work.columns
            else np.full(len(work), V3_POOL_RATES[p], dtype=float)
        )
        work["payout_rate_boost"] = pr - float(V3_POOL_RATES[p])

    cont_cols = (
        "flow_align",
        "agree_score",
        "payout_rate_boost",
        "intraday_draw_ae",
        "intraday_front_ae",
        "kappa_pair_oof",
    )
    for c in cont_cols:
        if c not in work.columns:
            work[c] = 0.0

    q_col = work["quarter"].astype(str).to_numpy()
    rd_str = work["race_date"].astype(str).str.slice(0, 10).to_numpy()
    dml_pos = pd.to_numeric(work["conf_dml"], errors="coerce").fillna(0.0).to_numpy(float) > 0.0
    st = (
        work["starter"].fillna(True).to_numpy(bool)
        if "starter" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    rf = (
        work["refunded"].fillna(False).to_numpy(bool)
        if "refunded" in work.columns
        else np.zeros(len(work), dtype=bool)
    )
    nj = (
        ~work["is_jump"].fillna(False).to_numpy(bool)
        if "is_jump" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    nf = (
        ~work["floor_bound"].fillna(False).to_numpy(bool)
        if "floor_bound" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    ev_raw_arr = pd.to_numeric(work["ev_raw"], errors="coerce").to_numpy(dtype=float)
    base_elig = st & (~rf) & nj & nf & np.isfinite(ev_raw_arr) & (ev_raw_arr > 0.0)

    max_ev_post = 2.00 if p in ("FORECAST", "TRIO") else rmc.MAX_EV_POST
    base_rate = float(V3_POOL_RATES[p])
    ev_post = np.full(len(work), np.nan, dtype=float)
    se_est = np.full(len(work), np.nan, dtype=float)

    for q_k in [str(q) for q in quarters]:
        cur_m = q_col == q_k
        if not cur_m.any():
            continue
        cut_iso = embargo_cutoff_date(q_k, embargo_days=embargo_days).isoformat()
        tr_m = (q_col < q_k) & (rd_str <= cut_iso) & base_elig & dml_pos
        if int(tr_m.sum()) < rmc.MIN_TRAIN_ROWS:
            tr_m = (q_col < q_k) & (rd_str <= cut_iso) & base_elig

        cur_df = work.loc[cur_m]
        sig_cur = np.clip(
            np.nan_to_num(
                pd.to_numeric(cur_df["sigma_drift"], errors="coerce").to_numpy(float), nan=0.0
            ),
            0.0,
            2.0,
        )
        drift_var = np.square(sig_cur)

        if int(tr_m.sum()) < rmc.MIN_TRAIN_ROWS:
            ev_post[cur_m] = base_rate
            se_est[cur_m] = np.sqrt(0.0625 + drift_var)
            continue

        prior_df = work.loc[tr_m]
        hit_p = prior_df["hit"].fillna(False).to_numpy(dtype=bool)
        div_col = "dividend_yen" if "dividend_yen" in prior_df.columns else "dividend"
        div_p = pd.to_numeric(prior_df[div_col], errors="coerce").fillna(0.0).to_numpy(float)
        y = np.where(hit_p, div_p / 100.0, 0.0)
        odds_p = np.maximum(prior_df["odds_eff_d"].to_numpy(dtype=float), 1.1)
        w = 1.0 / np.maximum(odds_p - 1.0, 0.5)
        mu_pool = float(np.clip(np.sum(w * y) / max(float(np.sum(w)), 1e-12), 0.50, 0.95))

        c_means = np.zeros(len(cont_cols), dtype=float)
        c_stds = np.ones(len(cont_cols), dtype=float)
        c_act = np.zeros(len(cont_cols), dtype=bool)
        for j, cname in enumerate(cont_cols):
            rv = pd.to_numeric(prior_df[cname], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(rv)
            if int(ok.sum()) >= 25:
                sd_v = float(np.std(rv[ok]))
                if sd_v > 1e-8:
                    c_means[j] = float(np.mean(rv[ok]))
                    c_stds[j] = sd_v
                    c_act[j] = True
        c_stats = rmc._ContDesignStats(cont_cols, c_means, c_stds, c_act)

        x_tr, lam, is_band_int, mono_idx = _build_v3_pool_2d_design(
            prior_df, pool=p, place_fine=place_fine, cont_stats=c_stats
        )
        theta0 = np.where(is_band_int, mu_pool, 0.0)
        wx = x_tr * w[:, None]
        xtwx = x_tr.T @ wx
        h_mat = xtwx + np.diag(lam)
        g_vec = x_tr.T @ (w * y) + lam * theta0
        theta = rmc._solve_monotone_ridge(h_mat, g_vec, mono_idx)

        resid = y - (x_tr @ theta)
        try:
            h_inv = np.linalg.solve(h_mat, np.eye(h_mat.shape[0], dtype=float))
        except np.linalg.LinAlgError:
            h_inv = np.linalg.pinv(h_mat)
        df_eff = float(np.trace(h_inv @ xtwx))
        sigma_resid_sq = float(
            np.clip(np.sum(w * np.square(resid)) / max(float(len(y)) - df_eff, 1.0), 0.25, 36.0)
        )

        x_cur, _, _, _ = _build_v3_pool_2d_design(
            cur_df, pool=p, place_fine=place_fine, cont_stats=c_stats
        )
        ev_pred = x_cur @ theta
        ev_cur_raw = pd.to_numeric(cur_df["ev_raw"], errors="coerce").to_numpy(dtype=float)
        ev_post[cur_m] = np.where(
            np.isfinite(ev_cur_raw), np.clip(ev_pred, rmc.MIN_EV_POST, max_ev_post), np.nan
        )
        lev = np.einsum("ij,jk,ik->i", x_cur, h_inv, x_cur)
        se_est[cur_m] = np.sqrt(
            np.maximum(sigma_resid_sq * np.maximum(lev, 1e-8) + drift_var, 1e-6)
        )

    work["ev_meta_post"] = ev_post
    work["se_meta_est"] = se_est
    return work


# ---------------------------------------------------------------------------------------------
# 5. 6-pool `0a` state payoff covariance, two-component PSD `Omega_ep`, solver & settlement
# ---------------------------------------------------------------------------------------------


def _ticket_tokens_6pool(pool: str, ticket_key: str, horse_ids: str) -> list[str]:
    p = str(pool)
    key = str(ticket_key).strip()
    h_raw = str(horse_ids or "").strip()
    if p == "BRACKET_QUINELLA":
        parts = [x.strip() for x in key.split(",") if x.strip()]
        if len(parts) == 2:
            return [f"B:{parts[0]}", f"B:{parts[1]}"]
    if h_raw and h_raw.lower() not in {"nan", "none"}:
        toks = [f"H:{x.strip()}" for x in h_raw.split("|") if x.strip()]
        if toks:
            return toks
    parts = [x.strip() for x in key.split(",") if x.strip()]
    if parts:
        return [f"H:{x}" for x in parts]
    return [f"T:{p}:{key}"]


def two_component_epistemic_cov(
    tickets: pd.DataFrame,
    se: np.ndarray,
    *,
    rho_race: float = DEFAULT_RHO_RACE,
) -> np.ndarray:
    """Guaranteed-PSD two-component epistemic covariance across all 6 pools:
    `Omega_ep = (se se^T) * ((1 - rho_race) * (V V^T) + rho_race * 1 1^T)`."""
    m = len(tickets)
    if m == 0:
        return np.zeros((0, 0), dtype=float)
    s = np.clip(np.nan_to_num(np.asarray(se, dtype=float), nan=0.05), 1e-4, 2.5)
    rho = float(np.clip(rho_race, 0.0, 0.95))

    pools = tickets["pool"].astype(str).to_numpy()
    keys = tickets["ticket_key"].astype(str).to_numpy()
    hids = (
        tickets["horse_ids"].fillna("").astype(str).to_numpy()
        if "horse_ids" in tickets.columns
        else np.full(m, "", dtype=object)
    )
    tok_lists: list[list[str]] = []
    vocab: dict[str, int] = {}
    for i in range(m):
        toks = _ticket_tokens_6pool(str(pools[i]), str(keys[i]), str(hids[i]))
        tok_lists.append(toks)
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)

    v_mat = np.zeros((m, max(len(vocab), 1)), dtype=float)
    for i, toks in enumerate(tok_lists):
        for t in toks:
            v_mat[i, vocab[t]] += 1.0
        nrm = float(np.linalg.norm(v_mat[i]))
        if nrm > 0.0:
            v_mat[i] /= nrm

    corr_tok = np.clip(v_mat @ v_mat.T, 0.0, 1.0)
    corr = (1.0 - rho) * corr_tok + rho * np.ones((m, m), dtype=float)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(s, s) * corr
    return 0.5 * (cov + cov.T)


def six_pool_ticket_covariance_race(
    tickets: pd.DataFrame,
    *,
    ord_card: DualStageOrderingCard | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact intra-race payoff covariance `Sigma_race` over all `0a` ordered top-3 states
    `(i_1, i_2, i_3)` across `WIN, PLACE, BRACKET_QUINELLA, QUINELLA, FORECAST, TRIO`."""
    m = len(tickets)
    if m == 0:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float)
    sd_arr = np.maximum(
        1e-4, pd.to_numeric(tickets["sd_ticket"], errors="coerce").fillna(2.0).to_numpy(dtype=float)
    )
    if ord_card is None or len(ord_card.u1) < 2:
        cov_fb = np.diag(np.square(sd_arr))
        return cov_fb, np.eye(m, dtype=float)

    n = len(ord_card.u1)
    hnos = np.asarray(ord_card.horse_nos, dtype=int)
    brks = np.asarray(ord_card.brackets, dtype=int)
    _, p12 = _dual_stage_p1_p12(
        np.asarray(ord_card.u1, dtype=float),
        np.asarray(ord_card.u2, dtype=float),
        ord_card.psi,
    )

    if n == 2:
        i1_s = np.array([0, 1], dtype=int)
        i2_s = np.array([1, 0], dtype=int)
        i3_s = np.array([-1, -1], dtype=int)
        pi = np.array([p12[0, 1], p12[1, 0]], dtype=float)
    else:
        u3_a = np.asarray(ord_card.u3, dtype=float)
        w3 = np.exp(u3_a - float(np.max(u3_a)))
        w3_tot = float(np.sum(w3))
        idx_n = np.arange(n, dtype=int)
        g1, g2, g3 = np.meshgrid(idx_n, idx_n, idx_n, indexing="ij")
        valid = (g1 != g2) & (g1 != g3) & (g2 != g3)
        i1_s = g1[valid]
        i2_s = g2[valid]
        i3_s = g3[valid]
        denom = np.maximum(w3_tot - w3[i1_s] - w3[i2_s], 1e-300)
        pi = p12[i1_s, i2_s] * (w3[i3_s] / denom)

    pi_sum = float(np.sum(pi))
    if pi_sum > 0.0:
        pi = pi / pi_sum

    h1_ord = hnos[i1_s]
    h2_ord = hnos[i2_s]
    h3_ord = np.where(i3_s >= 0, hnos[np.maximum(i3_s, 0)], -1)
    sb1 = np.minimum(brks[i1_s], brks[i2_s])
    sb2 = np.maximum(brks[i1_s], brks[i2_s])
    sh1 = np.minimum(h1_ord, h2_ord)
    sh2 = np.maximum(h1_ord, h2_ord)
    if n >= 3:
        trio_sorted = np.sort(np.column_stack([h1_ord, h2_ord, h3_ord]), axis=1)
        st1, st2, st3 = trio_sorted[:, 0], trio_sorted[:, 1], trio_sorted[:, 2]
    else:
        st1 = st2 = st3 = np.full(len(pi), -1, dtype=int)

    hid_to_idx = {str(h): idx for idx, h in enumerate(ord_card.horse_ids)}
    hno_to_idx = {int(h): idx for idx, h in enumerate(hnos)}

    hit_mat = np.zeros((m, len(pi)), dtype=float)
    pools_arr = tickets["pool"].astype(str).to_numpy()
    keys_arr = tickets["ticket_key"].astype(str).to_numpy()
    k_pl = int(ord_card.k_places)

    for t_i in range(m):
        pool = str(pools_arr[t_i])
        t_key = str(keys_arr[t_i]).strip()
        if pool in ("WIN", "PLACE"):
            r_idx = hid_to_idx.get(t_key, -1)
            if r_idx < 0 and t_key.isdigit():
                r_idx = hno_to_idx.get(int(t_key), -1)
            if r_idx >= 0:
                if pool == "WIN":
                    hit_mat[t_i] = (i1_s == r_idx).astype(float)
                elif k_pl >= 3 and n >= 3:
                    hit_mat[t_i] = ((i1_s == r_idx) | (i2_s == r_idx) | (i3_s == r_idx)).astype(
                        float
                    )
                elif k_pl >= 2:
                    hit_mat[t_i] = ((i1_s == r_idx) | (i2_s == r_idx)).astype(float)
        elif pool == "BRACKET_QUINELLA":
            parts = t_key.split(",")
            if len(parts) == 2:
                b1, b2 = sorted((int(parts[0]), int(parts[1])))
                hit_mat[t_i] = ((sb1 == b1) & (sb2 == b2)).astype(float)
        elif pool == "QUINELLA":
            parts = t_key.split(",")
            if len(parts) == 2:
                a, b = sorted((int(parts[0]), int(parts[1])))
                hit_mat[t_i] = ((sh1 == a) & (sh2 == b)).astype(float)
        elif pool == "FORECAST":
            parts = t_key.split(",")
            if len(parts) == 2:
                a, b = int(parts[0]), int(parts[1])
                hit_mat[t_i] = ((h1_ord == a) & (h2_ord == b)).astype(float)
        elif pool == "TRIO" and n >= 3:
            parts = t_key.split(",")
            if len(parts) == 3:
                a, b, c = sorted((int(parts[0]), int(parts[1]), int(parts[2])))
                hit_mat[t_i] = ((st1 == a) & (st2 == b) & (st3 == c)).astype(float)

    p_hit = hit_mat @ pi
    c_mult = np.where(
        (p_hit > 1e-12) & (p_hit < 1.0 - 1e-12),
        sd_arr / np.sqrt(np.maximum(p_hit * (1.0 - p_hit), 1e-18)),
        0.0,
    )
    pay_mat = hit_mat * c_mult[:, None]
    mean_pay = pay_mat @ pi
    centered = pay_mat - mean_pay[:, None]
    cov = (centered * pi[None, :]) @ centered.T
    cov = 0.5 * (cov + cov.T)

    deg = ~((p_hit > 1e-12) & (p_hit < 1.0 - 1e-12))
    if deg.any():
        for idx_d in np.flatnonzero(deg):
            cov[idx_d, idx_d] = float(sd_arr[idx_d]) ** 2

    d_sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = d_sd[:, None] * d_sd[None, :]
    corr = np.divide(cov, denom, out=np.eye(m, dtype=float), where=denom > 0.0)
    np.fill_diagonal(corr, 1.0)
    return cov, np.clip(corr, -1.0, 1.0)


def _extract_v3_payout_rates(df: pd.DataFrame, pools: np.ndarray) -> np.ndarray:
    base = np.array([float(V3_POOL_RATES.get(str(p), 0.775)) for p in pools], dtype=float)
    if "payout_rate_race" not in df.columns:
        return base
    raw = pd.to_numeric(df["payout_rate_race"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(raw) & (raw > 0.0) & (raw <= 1.0), raw, base)


def solve_race_stakes_v3(
    cands: pd.DataFrame,
    *,
    prior_tickets: pd.DataFrame | None = None,
    ord_card: DualStageOrderingCard | None = None,
    risk_scale_yen: float = 200_000.0,
    flat_1000: bool = False,
    max_stake_yen: int = DEFAULT_MAX_STAKE_YEN,
    kappa_by_pool: Mapping[str, float] | float = 0.50,
    pool_caps: Mapping[str, int] | None = None,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    rho_race: float = DEFAULT_RHO_RACE,
    precomputed_cov: np.ndarray | None = None,
) -> np.ndarray:
    """Solve race stakes on `{0, 100, ..., max_stake_yen}` using standalone concave-Kelly utility
    shortlisting + greedy forward marginal concave-covariance utility selection (`Delta U_k > 0`)
    + cyclic coordinate ascent."""
    m = len(cands)
    if m == 0:
        return np.zeros(0, dtype=int)

    pools_all = cands["pool"].astype(str).to_numpy()
    keys_all = cands["ticket_key"].astype(str).to_numpy()
    ev_arr = pd.to_numeric(cands["ev_meta_post"], errors="coerce").to_numpy(dtype=float)
    se_arr = np.clip(
        np.nan_to_num(
            pd.to_numeric(cands["se_meta_est"], errors="coerce").to_numpy(dtype=float), nan=0.10
        ),
        1e-4,
        2.5,
    )
    if isinstance(kappa_by_pool, Mapping):
        kap_arr = np.array([float(kappa_by_pool.get(str(p), 0.50)) for p in pools_all], dtype=float)
    else:
        kap_arr = np.full(m, float(kappa_by_pool), dtype=float)
    r_lcb = ev_arr - kap_arr * se_arr

    sd_arr = pd.to_numeric(cands["sd_ticket"], errors="coerce").to_numpy(dtype=float)
    dml_arr = (
        pd.to_numeric(cands["conf_dml"], errors="coerce").to_numpy(dtype=float)
        if "conf_dml" in cands.columns
        else np.ones(m, dtype=float)
    )
    not_j = (
        ~cands["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in cands.columns
        else np.ones(m, dtype=bool)
    )
    not_f = (
        ~cands["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in cands.columns
        else np.ones(m, dtype=bool)
    )

    caps_map = (
        {str(k): max(0, int(v)) for k, v in pool_caps.items()}
        if pool_caps is not None
        else {"WIN": 1, "BRACKET_QUINELLA": 2, "PLACE": 1, "QUINELLA": 1}
    )
    allowed_Mask = np.array([caps_map.get(str(p), 0) > 0 for p in pools_all], dtype=bool)

    eligible = (
        allowed_Mask
        & not_j
        & not_f
        & np.isfinite(r_lcb)
        & (r_lcb > 1.0)
        & np.isfinite(dml_arr)
        & (dml_arr > 0.0)
        & np.isfinite(sd_arr)
        & (sd_arr > 0.0)
    )
    if not eligible.any():
        return np.zeros(m, dtype=int)

    prior_active = (
        prior_tickets[
            pd.to_numeric(prior_tickets["stake_yen"], errors="coerce").to_numpy(float) > 0.0
        ].reset_index(drop=True)
        if prior_tickets is not None and not prior_tickets.empty
        else None
    )
    n_p = 0 if prior_active is None or prior_active.empty else len(prior_active)
    rem_slots = max(0, int(max_tickets) - n_p)
    if rem_slots == 0:
        return np.zeros(m, dtype=int)

    used_by_pool: dict[str, int] = {}
    if prior_active is not None and n_p > 0:
        for p_pr in prior_active["pool"].astype(str):
            used_by_pool[p_pr] = used_by_pool.get(p_pr, 0) + 1

    tau_eff = 120_000.0 if flat_1000 or risk_scale_yen <= 0.0 else float(risk_scale_yen)
    cap_int = int(max_stake_yen)
    grid_pos = (
        np.array([float(FLAT_COMP_STAKE_YEN)], dtype=float)
        if flat_1000
        else np.arange(MIN_STAKE_YEN, cap_int + STAKE_STEP_YEN, STAKE_STEP_YEN, dtype=float)
    )

    v_hat_all = (
        np.maximum(
            100_000.0,
            pd.to_numeric(cands["v_hat_pool"], errors="coerce")
            .fillna(40_000_000.0)
            .to_numpy(float),
        )
        if "v_hat_pool" in cands.columns
        else np.full(m, 40_000_000.0, dtype=float)
    )
    odds_all = (
        np.maximum(
            1.1, pd.to_numeric(cands["odds_eff_d"], errors="coerce").fillna(4.0).to_numpy(float)
        )
        if "odds_eff_d" in cands.columns
        else np.full(m, 4.0, dtype=float)
    )
    rates_all = _extract_v3_payout_rates(cands, pools_all)
    k_pl_val = int(ord_card.k_places) if ord_card is not None and ord_card.k_places >= 1 else 3
    if "k_places" in cands.columns:
        k_pl_all = np.maximum(
            1, pd.to_numeric(cands["k_places"], errors="coerce").fillna(k_pl_val).to_numpy(int)
        )
    else:
        k_pl_all = np.full(m, k_pl_val, dtype=int)

    div_k_all = np.where(pools_all == "PLACE", k_pl_all.astype(float), 1.0)
    w_all = (rates_all / div_k_all) * v_hat_all / odds_all
    var_diag = np.square(sd_arr) + np.square(se_arr)

    # Standalone optimal concave-Kelly utility shortlist (NOT chalk-biased 1/SD!)
    solo_u = np.full(m, -np.inf, dtype=float)
    for i in np.flatnonzero(eligible):
        imp = np.minimum((1.0 + grid_pos / v_hat_all[i]) / (1.0 + grid_pos / w_all[i]), 1.0)
        u_vec = grid_pos * (r_lcb[i] * imp - 1.0) - (0.5 / tau_eff) * var_diag[i] * np.square(
            grid_pos
        )
        solo_u[i] = float(np.max(u_vec))

    # Deduplicate and retain shortlist per pool
    elig_pos = [i for i in np.flatnonzero(eligible).tolist() if solo_u[i] > -1e-9]
    if not elig_pos:
        return np.zeros(m, dtype=int)
    elig_pos.sort(key=lambda i: (-solo_u[i], -r_lcb[i], str(pools_all[i]), str(keys_all[i])))
    short_idx: list[int] = []
    short_counts: dict[str, int] = {}
    seen_pk: set[tuple[str, str]] = set()
    for i in elig_pos:
        p_i = str(pools_all[i])
        pk = (p_i, str(keys_all[i]))
        if pk in seen_pk:
            continue
        rem_pool = max(0, caps_map.get(p_i, 0) - used_by_pool.get(p_i, 0))
        if rem_pool == 0:
            continue
        lim_p = max(rem_pool, POOL_SHORTLIST_CAPS.get(p_i, 8))
        if short_counts.get(p_i, 0) >= lim_p:
            continue
        seen_pk.add(pk)
        short_counts[p_i] = short_counts.get(p_i, 0) + 1
        short_idx.append(i)

    if not short_idx:
        return np.zeros(m, dtype=int)

    cand_idx = np.asarray(short_idx, dtype=int)
    m_s = len(cand_idx)
    sub_df = cands.iloc[cand_idx].reset_index(drop=True)
    pools_s = pools_all[cand_idx]
    v_hat_s = v_hat_all[cand_idx]
    w_s = w_all[cand_idx]
    r_s = r_lcb[cand_idx]
    se_s = se_arr[cand_idx]

    cov_cols = [c for c in ("pool", "ticket_key", "sd_ticket", "horse_ids") if c in sub_df.columns]
    if prior_active is not None and n_p > 0:
        p_cols = [
            c for c in ("pool", "ticket_key", "sd_ticket", "horse_ids") if c in prior_active.columns
        ]
        combined_t = pd.concat([prior_active[p_cols], sub_df[cov_cols]], ignore_index=True)
        se_prior = np.clip(
            np.nan_to_num(
                pd.to_numeric(prior_active.get("se_meta_est", 0.05), errors="coerce").to_numpy(
                    float
                )
                if "se_meta_est" in prior_active.columns
                else np.full(n_p, 0.05),
                nan=0.05,
            ),
            1e-4,
            2.5,
        )
        prior_pools = prior_active["pool"].astype(str).to_numpy()
    else:
        combined_t = sub_df[cov_cols].copy()
        se_prior = np.empty(0, dtype=float)
        prior_pools = np.empty(0, dtype=object)

    if precomputed_cov is not None:
        prior_keep = (
            np.flatnonzero(
                pd.to_numeric(prior_tickets["stake_yen"], errors="coerce").to_numpy(float) > 0.0
            )
            if prior_tickets is not None and not prior_tickets.empty
            else np.empty(0, dtype=int)
        )
        n_p_raw = 0 if prior_tickets is None else len(prior_tickets)
        sel_full = np.concatenate([prior_keep, n_p_raw + cand_idx])
        cov = precomputed_cov[np.ix_(sel_full, sel_full)].copy()
    else:
        cov, _ = six_pool_ticket_covariance_race(combined_t, ord_card=ord_card)

    se_full = np.concatenate([se_prior, se_s])
    omega_ep = two_component_epistemic_cov(combined_t, se_full, rho_race=rho_race)
    omega = cov + omega_ep

    s_full = np.zeros(n_p + m_s, dtype=float)
    if prior_active is not None and n_p > 0:
        s_full[:n_p] = pd.to_numeric(prior_active["stake_yen"], errors="coerce").to_numpy(float)

    prior_pool_sum: dict[str, float] = {}
    for j_p in range(n_p):
        pp = str(prior_pools[j_p])
        prior_pool_sum[pp] = prior_pool_sum.get(pp, 0.0) + float(s_full[j_p])

    same_pool_map: dict[str, list[int]] = {}
    for k in range(m_s):
        same_pool_map.setdefault(str(pools_s[k]), []).append(k)

    inv_2tau = 0.5 / tau_eff
    grid_full = (
        np.array([0.0, float(FLAT_COMP_STAKE_YEN)], dtype=float)
        if flat_1000
        else np.arange(0, cap_int + STAKE_STEP_YEN, STAKE_STEP_YEN, dtype=float)
    )
    grid_pos_sq = np.square(grid_pos)
    grid_full_sq = np.square(grid_full)

    def _pool_gain_vec(idx_k: int, cand_grid: np.ndarray) -> np.ndarray:
        p_k = str(pools_s[idx_k])
        siblings = same_pool_map[p_k]
        s_other = prior_pool_sum.get(p_k, 0.0)
        for j in siblings:
            if j != idx_k:
                s_other += float(s_full[n_p + j])
        s_pool_vec = s_other + cand_grid
        imp_k = np.minimum(
            (1.0 + s_pool_vec / v_hat_s[idx_k]) / (1.0 + cand_grid / w_s[idx_k]), 1.0
        )
        total_gain = cand_grid * (r_s[idx_k] * imp_k - 1.0)
        for j in siblings:
            if j == idx_k:
                continue
            s_j = float(s_full[n_p + j])
            if s_j <= 0.0:
                continue
            imp_j = np.minimum((1.0 + s_pool_vec / v_hat_s[j]) / (1.0 + s_j / w_s[j]), 1.0)
            total_gain = total_gain + s_j * (r_s[j] * imp_j - 1.0)
        return total_gain

    def _coordinate_ascent(active_list: list[int]) -> None:
        if flat_1000 or not active_list:
            return
        for _sw in range(_SWEEP_MAX):
            changed = False
            for idx_k in active_list:
                pos_f = n_p + idx_k
                old_s = float(s_full[pos_f])
                g_vec = _pool_gain_vec(idx_k, grid_full)
                cross_k = float(np.dot(omega[pos_f, :], s_full) - omega[pos_f, pos_f] * old_s)
                pen_vec = inv_2tau * (
                    omega[pos_f, pos_f] * grid_full_sq + (2.0 * cross_k) * grid_full
                )
                new_s = float(grid_full[int(np.argmax(g_vec - pen_vec))])
                if new_s != old_s:
                    s_full[pos_f] = new_s
                    changed = True
            if not changed:
                break

    # Greedy forward marginal concave-covariance utility selection
    active_set: list[int] = []
    while len(active_set) < rem_slots:
        best_k = -1
        best_du = 0.0
        best_s = 0.0
        for idx_k in range(m_s):
            if idx_k in active_set or s_full[n_p + idx_k] > 0.0:
                continue
            p_k = str(pools_s[idx_k])
            if used_by_pool.get(p_k, 0) >= caps_map.get(p_k, 0):
                continue
            pos_f = n_p + idx_k
            g0 = float(_pool_gain_vec(idx_k, np.zeros(1, dtype=float))[0])
            g_pos = _pool_gain_vec(idx_k, grid_pos)
            cross_k = float(np.dot(omega[pos_f, :], s_full))
            pen_pos = inv_2tau * (omega[pos_f, pos_f] * grid_pos_sq + (2.0 * cross_k) * grid_pos)
            du_vec = (g_pos - g0) - pen_pos
            arg = int(np.argmax(du_vec))
            du = float(du_vec[arg])
            if du > best_du + 1e-12:
                best_du = du
                best_k = idx_k
                best_s = float(grid_pos[arg])
        if best_k < 0:
            break
        active_set.append(best_k)
        p_best = str(pools_s[best_k])
        used_by_pool[p_best] = used_by_pool.get(p_best, 0) + 1
        s_full[n_p + best_k] = best_s
        _coordinate_ascent(active_set)
        # Drop any leg driven to 0 during joint re-optimization
        kept_now: list[int] = []
        for idx_a in active_set:
            if s_full[n_p + idx_a] > 0.0:
                kept_now.append(idx_a)
            else:
                pa = str(pools_s[idx_a])
                used_by_pool[pa] = max(0, used_by_pool.get(pa, 1) - 1)
        if len(kept_now) < len(active_set):
            active_set = kept_now
            break

    stakes_out = np.zeros(m, dtype=int)
    for idx_k in range(m_s):
        stakes_out[cand_idx[idx_k]] = int(round(s_full[n_p + idx_k]))
    return stakes_out


def settle_dynamic_tickets_v3(
    tickets: pd.DataFrame,
    *,
    stake_yen: float | None = None,
    max_stake_yen: int = DEFAULT_MAX_STAKE_YEN,
    dividend_haircut: float = 0.0,
    depth_scale: float = 1.0,
    enforce_max_stake: bool = True,
) -> np.ndarray:
    """Settle variable-stake tickets across all 6 pools (`WIN, PLACE, BRACKET_QUINELLA, QUINELLA,
    FORECAST, TRIO`) with exact `payout_rate_race`, multi-ticket `S_pool` dilution, `PLACE` `K_r`
    co-placer surplus sharing, and optional stress tests (`dividend_haircut`, `depth_scale`)."""
    if tickets.empty:
        return np.zeros(0, dtype=float)
    bad = sorted(set(tickets["pool"].astype(str).unique()) - set(SIX_POOLS))
    if bad:
        raise ValueError(f"unsupported pool(s) in settle_dynamic_tickets_v3: {bad}")

    if stake_yen is not None:
        stakes = np.full(len(tickets), float(stake_yen), dtype=float)
    else:
        stakes = pd.to_numeric(tickets["stake_yen"], errors="coerce").to_numpy(dtype=float)

    ds2._validate_stake_grid(
        stakes, max_stake_yen=int(max_stake_yen), enforce_max=enforce_max_stake
    )
    out = np.zeros(len(tickets), dtype=float)
    pos_mask = stakes > 0.0
    if not pos_mask.any():
        return out

    starter = (
        tickets["starter"].fillna(True).to_numpy(dtype=bool)
        if "starter" in tickets.columns
        else np.ones(len(tickets), dtype=bool)
    )
    refunded = (
        tickets["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in tickets.columns
        else np.zeros(len(tickets), dtype=bool)
    )
    is_refund = (~starter) | refunded
    out[pos_mask & is_refund] = stakes[pos_mask & is_refund]

    active = pos_mask & (~is_refund)
    if not active.any():
        return out

    hit = tickets["hit"].fillna(False).to_numpy(dtype=bool)
    div_col = "dividend_yen" if "dividend_yen" in tickets.columns else "dividend"
    div = pd.to_numeric(tickets[div_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pool_col = (
        "pool_total_yen"
        if "pool_total_yen" in tickets.columns
        else ("pool_yen" if "pool_yen" in tickets.columns else None)
    )
    v_raw = (
        pd.to_numeric(tickets[pool_col], errors="coerce").to_numpy(dtype=float)
        if pool_col is not None
        else np.full(len(tickets), np.nan, dtype=float)
    )
    if "v_hat_pool" in tickets.columns:
        vh = pd.to_numeric(tickets["v_hat_pool"], errors="coerce").to_numpy(dtype=float)
        v_raw = np.where(np.isfinite(v_raw) & (v_raw > 0.0), v_raw, vh)
    v_tot = v_raw * float(depth_scale)

    rids = tickets["race_id"].astype(str).to_numpy()
    pools = tickets["pool"].astype(str).to_numpy()
    rates = _extract_v3_payout_rates(tickets, pools)

    act_df = pd.DataFrame(
        {"rid": rids[active], "pool": pools[active], "s": stakes[active], "hit": hit[active]}
    )
    s_pool_ser = act_df.groupby(["rid", "pool"], sort=False)["s"].sum()
    s_hit_ser = act_df[act_df["hit"]].groupby(["rid", "pool"], sort=False)["s"].sum()

    s_pool_arr = np.zeros(len(tickets), dtype=float)
    s_hit_arr = np.zeros(len(tickets), dtype=float)
    for i in np.flatnonzero(active):
        key = (str(rids[i]), str(pools[i]))
        s_pool_arr[i] = float(s_pool_ser.get(key, stakes[i]))
        s_hit_arr[i] = float(s_hit_ser.get(key, 0.0))

    win_act = active & hit & (div > 0.0)
    if not win_act.any():
        return out

    haircut_mult = max(0.0, 1.0 - float(dividend_haircut))

    single_pools = ("WIN", "BRACKET_QUINELLA", "QUINELLA", "FORECAST", "TRIO")
    for p_single in single_pools:
        pm = win_act & (pools == p_single)
        if not pm.any():
            continue
        for idx_i in np.flatnonzero(pm):
            s_val = float(stakes[idx_i])
            r_val = float(rates[idx_i])
            d_hist = float(div[idx_i])
            v_val = float(v_tot[idx_i])
            if np.isfinite(v_val) and v_val > 0.0:
                n_eff = max(1.0, float(s_pool_arr[idx_i]) / s_val)
                adj = float(
                    ee.adjust_realized_dividend(
                        np.array([d_hist + _HALF_DIV_STEP]),
                        np.array([v_val]),
                        stake=s_val,
                        n_combinations=np.array([n_eff]),
                        payout_rate=r_val,
                    )[0]
                )
                d_eff = min(adj, d_hist)
            else:
                d_eff = d_hist
            out[idx_i] = (s_val / 100.0) * d_eff * haircut_mult

    pl_m = win_act & (pools == "PLACE")
    if pl_m.any():
        k_arr = (
            np.maximum(
                1, pd.to_numeric(tickets["k_places"], errors="coerce").fillna(3).to_numpy(int)
            )
            if "k_places" in tickets.columns
            else np.full(len(tickets), 3, dtype=int)
        )
        for idx_i in np.flatnonzero(pl_m):
            s_i = float(stakes[idx_i])
            d_i = float(div[idx_i])
            v_i = float(v_tot[idx_i])
            if not (np.isfinite(v_i) and v_i > 0.0):
                out[idx_i] = (s_i / 100.0) * d_i * haircut_mult
                continue
            r_pl = float(rates[idx_i])
            k_i = float(k_arr[idx_i])
            d_mid = d_i + _HALF_DIV_STEP
            s_pl = max(s_i, float(s_pool_arr[idx_i]))
            s_pl_hit = max(s_i, float(s_hit_arr[idx_i]))
            denom = k_i * (d_mid / 100.0 - r_pl) + k_i * r_pl
            w_i = (r_pl * v_i) / max(denom, 1e-6)
            w_hit_est = min(k_i * w_i, 0.92 * v_i)
            surplus_new = r_pl * max(0.0, (v_i + s_pl) - (w_hit_est + s_pl_hit))
            raw_div = 100.0 * (r_pl + surplus_new / max(k_i * (w_i + s_i), 1.0))
            floored = float(np.floor(raw_div / ee.DIVIDEND_STEP + 1e-9) * ee.DIVIDEND_STEP)
            d_eff = min(max(floored, min(ee.MIN_DIVIDEND, d_i)), d_i)
            out[idx_i] = (s_i / 100.0) * d_eff * haircut_mult

    return out


# ---------------------------------------------------------------------------------------------
# 6. Chronological race-day outlay, peak intraday cash funding `F_d` & pre-registered v3 family
# ---------------------------------------------------------------------------------------------


def compute_race_day_funding_profile(
    tickets: pd.DataFrame,
    *,
    settlement_lag_minutes: int = 15,
) -> pd.DataFrame:
    """Replay chronological race days across all active venues to measure daily outlay `O_d`,
    net P&L `P_d`, and peak intraday cash required `F_d` accounting for `settlement_lag_minutes`."""
    cols = [
        "race_date",
        "n_venues",
        "n_races",
        "n_tickets",
        "outlay_yen",
        "gross_yen",
        "net_yen",
        "peak_funding_yen",
    ]
    if tickets.empty:
        return pd.DataFrame(columns=cols)

    pos = tickets[pd.to_numeric(tickets["stake_yen"], errors="coerce").fillna(0.0) > 0.0].copy()
    if pos.empty:
        return pd.DataFrame(columns=cols)

    pos["day_str"] = pos["race_date"].astype(str).str.slice(0, 10)
    has_post = "post_utc" in pos.columns and pos["post_utc"].notna().any()
    if has_post:
        pos["post_ts"] = pd.to_datetime(pos["post_utc"], utc=True, errors="coerce")
    else:
        rno = (
            pd.to_numeric(pos["race_no"], errors="coerce").fillna(1).to_numpy(int)
            if "race_no" in pos.columns
            else np.ones(len(pos), dtype=int)
        )
        base_ts = pd.to_datetime(pos["day_str"] + "T00:50:00Z", utc=True)
        pos["post_ts"] = base_ts + pd.to_timedelta((rno - 1) * 30, unit="m")

    lag_td = pd.Timedelta(minutes=int(settlement_lag_minutes))
    rows: list[dict[str, Any]] = []

    for day_str, grp in pos.groupby("day_str", sort=True):
        stakes = pd.to_numeric(grp["stake_yen"], errors="coerce").to_numpy(dtype=float)
        gross = pd.to_numeric(grp["gross_return_yen"], errors="coerce").fillna(0.0).to_numpy(float)
        posts = grp["post_ts"].to_numpy()
        # Events: (timestamp, kind_order, cash_outflow_delta)
        # At decision (post - 2 min): cash outflow +stake; at post + lag: cash inflow -gross
        events: list[tuple[pd.Timestamp, int, float]] = []
        for s_i, g_i, t_i in zip(stakes, gross, posts, strict=True):
            ts = pd.Timestamp(t_i)
            events.append((ts - pd.Timedelta(minutes=2), 0, float(s_i)))
            if g_i > 0.0:
                events.append((ts + lag_td, 1, -float(g_i)))
        events.sort(key=lambda x: (x[0], x[1]))
        cum_out = 0.0
        peak_f = 0.0
        for _ts, _ord, delta in events:
            cum_out += delta
            if cum_out > peak_f:
                peak_f = cum_out

        n_v = int(grp["venue"].astype(str).nunique()) if "venue" in grp.columns else 1
        n_r = int(grp["race_id"].astype(str).nunique()) if "race_id" in grp.columns else len(grp)
        outlay = float(np.sum(stakes))
        gross_sum = float(np.sum(gross))
        rows.append(
            {
                "race_date": str(day_str),
                "n_venues": n_v,
                "n_races": n_r,
                "n_tickets": int(len(grp)),
                "outlay_yen": outlay,
                "gross_yen": gross_sum,
                "net_yen": gross_sum - outlay,
                "peak_funding_yen": max(peak_f, 0.0),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def all_v3_variant_specs() -> list[V3VariantSpec]:
    """Return the pre-registered 22-variant `japan-dynamic-staking-v3` family:
    - 2 two-pass (`T-3 -> BET`) 4-pool controls (`w2b2` & `w1b2`, `k=0.5`, `tau=200k`)
    - 1 D19 `flat_1000` unified `T-3` 4-pool comparator (`w1b2`, `k=0.5`)
    - 12 unified `T-3` 4-pool/5-pool/6-pool core grid:
        `{4p_t3, 5p_fc, 6p_fctrio} x {fixed_0.5, expanding_eb} x {tau=120k, tau=200k}` (`w1b2`)
    - 3 aggressive `tau=300k` rows (`4p_t3`, `5p_fc`, `6p_fctrio` at `expanding_eb`, `w1b2`)
    - 2 `w2b2` dutching ablations (`4p_t3` at `fixed_0.5` & `expanding_eb`, `tau=200k`)
    - 2 fine-band `PLACE` `E[D|hit]` upgrades (`4p_t3_fine_pl` at `fixed_0.5` & `expanding_eb`).
    """
    specs: list[V3VariantSpec] = [
        V3VariantSpec(
            name="ctrl_2pass:4p:w2b2:k0.5:tau200k",
            horizon_mode="two_pass_t3_bet",
            pools=CORE_4_POOLS,
            place_fine_bands=False,
            kappa_mode="fixed_0.5",
            risk_scale_yen=200_000.0,
            max_win_dutch=2,
            max_waku_dutch=2,
        ),
        V3VariantSpec(
            name="ctrl_2pass:4p:w1b2:k0.5:tau200k",
            horizon_mode="two_pass_t3_bet",
            pools=CORE_4_POOLS,
            place_fine_bands=False,
            kappa_mode="fixed_0.5",
            risk_scale_yen=200_000.0,
            max_win_dutch=1,
            max_waku_dutch=2,
        ),
        V3VariantSpec(
            name="flat_1000:t3:4p:w1b2:k0.5",
            horizon_mode="t3_unified",
            pools=CORE_4_POOLS,
            place_fine_bands=False,
            kappa_mode="fixed_0.5",
            risk_scale_yen=0.0,
            max_win_dutch=1,
            max_waku_dutch=2,
        ),
    ]

    pool_tiers = (
        ("4p", CORE_4_POOLS, 0, 0),
        ("5p_fc", FIVE_POOLS, 4, 0),
        ("6p_fctrio", SIX_POOLS, 4, 4),
    )
    for p_tag, p_tup, fc_cap, tr_cap in pool_tiers:
        for k_mode, k_tag in (("fixed_0.5", "k0.5"), ("expanding_eb", "keb")):
            for tau in (120_000.0, 200_000.0):
                specs.append(
                    V3VariantSpec(
                        name=f"t3:{p_tag}:w1b2:{k_tag}:tau{int(tau // 1000)}k",
                        horizon_mode="t3_unified",
                        pools=p_tup,
                        place_fine_bands=False,
                        kappa_mode=k_mode,
                        risk_scale_yen=tau,
                        max_win_dutch=1,
                        max_waku_dutch=2,
                        max_forecast_wheel=fc_cap,
                        max_trio_wheel=tr_cap,
                    )
                )

    for p_tag, p_tup, fc_cap, tr_cap in pool_tiers:
        specs.append(
            V3VariantSpec(
                name=f"t3:{p_tag}:w1b2:keb:tau300k",
                horizon_mode="t3_unified",
                pools=p_tup,
                place_fine_bands=False,
                kappa_mode="expanding_eb",
                risk_scale_yen=300_000.0,
                max_win_dutch=1,
                max_waku_dutch=2,
                max_forecast_wheel=fc_cap,
                max_trio_wheel=tr_cap,
            )
        )

    for k_mode, k_tag in (("fixed_0.5", "k0.5"), ("expanding_eb", "keb")):
        specs.append(
            V3VariantSpec(
                name=f"t3:4p:w2b2:{k_tag}:tau200k",
                horizon_mode="t3_unified",
                pools=CORE_4_POOLS,
                place_fine_bands=False,
                kappa_mode=k_mode,
                risk_scale_yen=200_000.0,
                max_win_dutch=2,
                max_waku_dutch=2,
            )
        )
        specs.append(
            V3VariantSpec(
                name=f"t3:4p_fine_pl:w1b2:{k_tag}:tau200k",
                horizon_mode="t3_unified",
                pools=CORE_4_POOLS,
                place_fine_bands=True,
                kappa_mode=k_mode,
                risk_scale_yen=200_000.0,
                max_win_dutch=1,
                max_waku_dutch=2,
            )
        )
    return specs


def build_v3_spec(
    *,
    quarters: Sequence[str],
    bootstrap: Mapping[str, Any] | None = None,
    upstream_ref: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    qs = [str(q) for q in quarters]
    if not qs:
        raise ValueError("quarters must be non-empty")
    variants = all_v3_variant_specs()
    boot = dict(bootstrap or {"n_boot": 10_000, "level": 0.95, "seed": TICKET})
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "quarters": qs,
        "pools": list(SIX_POOLS),
        "min_stake_yen": MIN_STAKE_YEN,
        "stake_step_yen": STAKE_STEP_YEN,
        "max_stake_yen": DEFAULT_MAX_STAKE_YEN,
        "max_tickets": DEFAULT_MAX_TICKETS,
        "risk_scales_yen": list(RISK_SCALES_YEN),
        "embargo_days": DEFAULT_EMBARGO_DAYS,
        "rho_race": DEFAULT_RHO_RACE,
        "variants": [v.name for v in variants],
        "variant_count": len(variants),
        "bootstrap": boot,
        "upstream_ref": dict(upstream_ref or {}),
    }


def require_frozen_v3_spec(registry: Registry, spec: Mapping[str, Any]) -> str:
    expected = _spec_hash(dict(spec))
    frozen = registry.frozen_spec_hash(FAMILY_ID)
    if frozen is None:
        raise SpecNotFrozen(
            f"{FAMILY_ID!r} is not frozen in {registry.path}; freeze before scoring"
        )
    if frozen != expected:
        raise SpecNotFrozen(f"{FAMILY_ID!r} spec hash {expected[:16]} != frozen {frozen[:16]}")
    return expected


def summarise_v3_tickets(
    selected: pd.DataFrame,
    *,
    all_meetings: pd.Index,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = TICKET,
) -> tuple[dict[str, Any], pd.Series]:
    """Summarize meeting-clustered ROI, net Yen P&L, daily Sharpe, MaxDD, and 3-venue Saturday
    (`n_venues >= 3` or `n_races >= 30`) outlay & peak intraday funding `F_d`."""
    net_by_m = pd.Series(0.0, index=all_meetings, dtype=float)
    if selected.empty:
        return (
            {
                "n_bets": 0,
                "n_races": 0,
                "n_days": 0,
                "staked_yen": 0.0,
                "gross_yen": 0.0,
                "net_yen": 0.0,
                "return_per_100": np.nan,
                "ci_lo": np.nan,
                "ci_hi": np.nan,
                "net_per_meeting_yen": 0.0,
                "net_ci_lo_yen": 0.0,
                "net_ci_hi_yen": 0.0,
                "daily_sharpe": 0.0,
                "max_drawdown_yen": 0.0,
                "sat3v_p50_outlay_yen": 0.0,
                "sat3v_p90_outlay_yen": 0.0,
                "sat3v_p99_outlay_yen": 0.0,
                "sat3v_p95_funding_yen": 0.0,
                "sat3v_p99_funding_yen": 0.0,
                "log_growth_250k": 0.0,
                "log_growth_500k": 0.0,
                "log_growth_1m": 0.0,
            },
            net_by_m,
        )

    pos = selected[selected["stake_yen"] > 0.0].copy()
    staked = float(pos["stake_yen"].sum())
    gross = float(pos["gross_return_yen"].sum())
    net = gross - staked
    roi = 100.0 * gross / staked if staked > 0.0 else np.nan

    m_keys = pos["race_date"].astype(str).str.slice(0, 10) + ":" + pos["venue"].astype(str)
    pos["m_key"] = m_keys
    pos["net_row"] = pos["gross_return_yen"] - pos["stake_yen"]
    m_grp = pos.groupby("m_key", sort=False).agg(
        staked=("stake_yen", "sum"),
        gross=("gross_return_yen", "sum"),
        net=("net_row", "sum"),
    )
    net_by_m.loc[m_grp.index.intersection(net_by_m.index)] = m_grp["net"]

    # Meeting bootstrap on ratio ROI (per ¥100) and per-meeting net Yen
    rng = np.random.default_rng(int(seed))
    s_vec = m_grp["staked"].to_numpy(dtype=float)
    g_vec = m_grp["gross"].to_numpy(dtype=float)
    k_m = len(s_vec)
    if k_m >= 2 and staked > 0.0:
        idx_b = rng.integers(0, k_m, size=(int(n_boot), k_m))
        sb = s_vec[idx_b].sum(axis=1)
        gb = g_vec[idx_b].sum(axis=1)
        rois = np.where(sb > 0.0, 100.0 * gb / np.maximum(sb, 1.0), 100.0)
        alpha = (1.0 - float(level)) / 2.0
        ci_lo = float(np.quantile(rois, alpha))
        ci_hi = float(np.quantile(rois, 1.0 - alpha))
    else:
        ci_lo, ci_hi = float(roi), float(roi)

    if len(net_by_m) >= 2:
        m_iv = paired_bootstrap(
            net_by_m,
            pd.Series(net_by_m.index, index=net_by_m.index),
            n_boot=int(n_boot),
            level=float(level),
            seed=int(seed) + 17,
        )
        net_est, net_lo, net_hi = m_iv.mean, m_iv.lo, m_iv.hi
    else:
        net_est = float(net_by_m.mean()) if len(net_by_m) else 0.0
        net_lo = net_hi = net_est

    day_prof = compute_race_day_funding_profile(pos)
    d_nets = day_prof["net_yen"].to_numpy(dtype=float)
    d_sd = float(np.std(d_nets, ddof=1)) if len(d_nets) >= 2 else 0.0
    d_sh = float(np.mean(d_nets) / d_sd) if d_sd > 1e-9 else 0.0
    cum_pnl = np.cumsum(d_nets)
    running_peak = np.maximum.accumulate(np.concatenate([[0.0], cum_pnl]))[1:]
    max_dd = float(np.max(np.maximum(0.0, running_peak - cum_pnl))) if len(cum_pnl) else 0.0

    sat3 = day_prof[(day_prof["n_venues"] >= 3) | (day_prof["n_races"] >= 30)]
    ref_prof = sat3 if len(sat3) >= 5 else day_prof
    out_arr = ref_prof["outlay_yen"].to_numpy(dtype=float)
    fun_arr = ref_prof["peak_funding_yen"].to_numpy(dtype=float)

    def _lg(bankroll: float) -> float:
        ratios = np.maximum(1.0 + d_nets / float(bankroll), 0.05)
        return float(np.sum(np.log(ratios)))

    return (
        {
            "n_bets": int(len(pos)),
            "n_races": int(pos["race_id"].nunique()),
            "n_days": int(len(day_prof)),
            "staked_yen": staked,
            "gross_yen": gross,
            "net_yen": net,
            "return_per_100": roi,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "net_per_meeting_yen": float(net_est),
            "net_ci_lo_yen": float(net_lo),
            "net_ci_hi_yen": float(net_hi),
            "daily_sharpe": d_sh,
            "max_drawdown_yen": max_dd,
            "sat3v_p50_outlay_yen": float(np.quantile(out_arr, 0.50)) if len(out_arr) else 0.0,
            "sat3v_p90_outlay_yen": float(np.quantile(out_arr, 0.90)) if len(out_arr) else 0.0,
            "sat3v_p99_outlay_yen": float(np.quantile(out_arr, 0.99)) if len(out_arr) else 0.0,
            "sat3v_p95_funding_yen": float(np.quantile(fun_arr, 0.95)) if len(fun_arr) else 0.0,
            "sat3v_p99_funding_yen": float(np.quantile(fun_arr, 0.99)) if len(fun_arr) else 0.0,
            "log_growth_250k": _lg(250_000.0),
            "log_growth_500k": _lg(500_000.0),
            "log_growth_1m": _lg(1_000_000.0),
        },
        net_by_m,
    )


def compute_paired_portfolio_contrasts(
    net_matrix: pd.DataFrame,
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = TICKET,
) -> pd.DataFrame:
    """Compute paired meeting-bootstrap incremental Yen P&L contrasts (`Delta_{5-4}`,
    `Delta_{6-4}`, `Delta_{6-5}`, `T-3 vs 2-pass`, `w1b2 vs w2b2`, `keb vs k0.5`, `fine_pl`)."""
    pairs = [
        ("5p_vs_4p_k0.5_tau200k", "t3:5p_fc:w1b2:k0.5:tau200k", "t3:4p:w1b2:k0.5:tau200k"),
        ("6p_vs_4p_k0.5_tau200k", "t3:6p_fctrio:w1b2:k0.5:tau200k", "t3:4p:w1b2:k0.5:tau200k"),
        ("6p_vs_5p_k0.5_tau200k", "t3:6p_fctrio:w1b2:k0.5:tau200k", "t3:5p_fc:w1b2:k0.5:tau200k"),
        ("5p_vs_4p_keb_tau200k", "t3:5p_fc:w1b2:keb:tau200k", "t3:4p:w1b2:keb:tau200k"),
        ("6p_vs_4p_keb_tau200k", "t3:6p_fctrio:w1b2:keb:tau200k", "t3:4p:w1b2:keb:tau200k"),
        ("6p_vs_5p_keb_tau200k", "t3:6p_fctrio:w1b2:keb:tau200k", "t3:5p_fc:w1b2:keb:tau200k"),
        ("t3_vs_2pass_w1b2_tau200k", "t3:4p:w1b2:k0.5:tau200k", "ctrl_2pass:4p:w1b2:k0.5:tau200k"),
        ("w1b2_vs_w2b2_t3_k0.5", "t3:4p:w1b2:k0.5:tau200k", "t3:4p:w2b2:k0.5:tau200k"),
        ("keb_vs_k0.5_4p_t3", "t3:4p:w1b2:keb:tau200k", "t3:4p:w1b2:k0.5:tau200k"),
        ("fine_pl_vs_base_4p_t3_keb", "t3:4p_fine_pl:w1b2:keb:tau200k", "t3:4p:w1b2:keb:tau200k"),
    ]
    clusters = pd.Series(net_matrix.index, index=net_matrix.index)
    rows: list[dict[str, Any]] = []
    for idx, (label, cand, ctrl) in enumerate(pairs):
        if cand not in net_matrix.columns or ctrl not in net_matrix.columns:
            continue
        diff_ser = (net_matrix[cand] - net_matrix[ctrl]).astype(float)
        iv = paired_bootstrap(
            diff_ser, clusters, n_boot=int(n_boot), level=float(level), seed=int(seed) + 101 + idx
        )
        rows.append(
            {
                "contrast": label,
                "candidate": cand,
                "control": ctrl,
                "total_delta_yen": float(diff_ser.sum()),
                "delta_per_meeting_yen": float(iv.mean),
                "ci_lo_yen": float(iv.lo),
                "ci_hi_yen": float(iv.hi),
                "ci_lo_gt_0": bool(iv.lo > 0.0),
            }
        )
    return pd.DataFrame(rows)
