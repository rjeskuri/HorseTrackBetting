"""Upgraded Wide (`QUINELLA_PLACE`) & Trio (`TRIO`) top-3 tensor, 0b-style closing-odds drift,
7-pool `Sigma_race` concave-impact solver & settlement, and bankroll-constrained Kelly scaling
(`japan-wide-trio-v4`, #1372 / epic #1185).

Implements:
1. `upgraded_top3_wide_and_trio_probs`: enhances `0a` (`dual_stage_order`) Stage-3 conditional
   logits with `#1342` dedicated Place-model log-odds residuals (`place_eta`) and 3-way pairwise
   synergy `0.5 * (psi[i1, i3] + psi[i2, i3])` (`psi_3_scale`), preserving exact `p_1`, `p_12`,
   `sum(trio) == 1.0`, and `sum(wide) == 3.0`.
2. `price_wide_race_0a`: range-aware `2 / (odds_lo + odds_hi)` `q_pool_wide` waterfilled to `3.0`
   plus JRA `wide_money` + `stake_back_share_dividend` co-placer expected dividend and conditional
   dividend SD weighted by `0a+Place` conditional 3rd-finisher probabilities.
3. `fit_band_blend_alphas_oof` & `fit_exotic_drift_ridge_oof` / `predict_exotic_drift_oof`:
   strictly `< target_quarter` (with 7-day embargo) per-odds-band probability blend weights and
   `0b`-style closing-share drift ridge regression (`T-10 -> T-3` momentum + cross-pool smart-money
   gap + `WIDE` range spread).
4. `seven_pool_ticket_covariance_race`, `solve_race_stakes_v4`, and `settle_dynamic_tickets_v4`:
   extends `v3` (`WIN, PLACE, BRACKET_QUINELLA, QUINELLA, FORECAST, TRIO`) with `QUINELLA_PLACE`
   (`WIDE`) exact top-3 state covariance and 3-winner co-placer own-stake surplus-sharing dilution.
5. `derive_bankroll_scaled_params`: exact proportional `(tau_yen, max_stake_yen)` scaling on the
   `¥100` JRA stake grid for bounded race-day PAT deposits (e.g. `¥40,000` Saturday live test).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from horsetrack.core.eval import snooping
from horsetrack.core.pricing import stake_back_share_dividend
from horsetrack.countries.japan.models import nowcast as nc
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import wide_quinella as wq

TICKET = 1372
FAMILY_ID = "japan-wide-trio-v4"
HYPOTHESIS_ID = "E1372"

WIDE_POOL = "QUINELLA_PLACE"
TRIO_POOL = "TRIO"

CORE_4_POOLS: tuple[str, ...] = ds3.CORE_4_POOLS
FIVE_POOLS_WIDE: tuple[str, ...] = (*CORE_4_POOLS, WIDE_POOL)
FIVE_POOLS_TRIO: tuple[str, ...] = (*CORE_4_POOLS, TRIO_POOL)
SIX_POOLS_WIDE_TRIO: tuple[str, ...] = (*CORE_4_POOLS, WIDE_POOL, TRIO_POOL)
SEVEN_POOLS: tuple[str, ...] = (
    "WIN",
    "PLACE",
    "BRACKET_QUINELLA",
    "QUINELLA",
    "QUINELLA_PLACE",
    "FORECAST",
    "TRIO",
)

V4_POOL_RATES: dict[str, float] = {
    **ds3.V3_POOL_RATES,
    WIDE_POOL: 0.775,
}

WIDE_ODDS_EDGES: tuple[float, ...] = (4.0, 8.0, 16.0, 35.0)
WIDE_ODDS_BANDS: tuple[str, ...] = (
    "wd_lt4x",
    "wd_4_8x",
    "wd_8_16x",
    "wd_16_35x",
    "wd_ge35x",
)
TRIO_ODDS_BANDS: tuple[str, ...] = ds3.TRIO_ODDS_BANDS

V4_POOL_SHORTLIST_CAPS: dict[str, int] = {
    **ds3.POOL_SHORTLIST_CAPS,
    WIDE_POOL: 16,
}

_PROB_EPS = 1e-6


@dataclass(frozen=True)
class V4VariantSpec:
    name: str
    pools: tuple[str, ...]
    risk_scale_yen: float
    max_stake_yen: int
    max_win_dutch: int = 2
    max_waku_dutch: int = 2
    max_place_dutch: int = 1
    max_quinella_dutch: int = 1
    max_wide_wheel: int = 0
    max_trio_wheel: int = 0
    max_tickets: int = 6
    skip_early_dirt_maiden: bool = False
    trim_mode: str = (
        "none"  # "none" | "domain_structural" | "causal_eb_ucb100" | "causal_eb_mean98"
    )


@dataclass(frozen=True)
class WideTrioV4Result:
    returns: pd.DataFrame
    contrasts: pd.DataFrame
    funding_profile: pd.DataFrame
    pool_band_roi: pd.DataFrame
    cell_confidence_audit: pd.DataFrame
    gate1_logloss: pd.DataFrame
    stage3_tuning: pd.DataFrame
    kappa_schedule: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


# ---------------------------------------------------------------------------------------------
# 1. Upgraded 0a + #1342 Place-anchored + 3-way psi top-3 tensor for WIDE & TRIO
# ---------------------------------------------------------------------------------------------


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(pc / (1.0 - pc))


def _base_top3_tensor(
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    psi: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute base `0a` `(p1, p12, pi_base)` ordered top-3 probability tensor."""
    n = len(u1)
    p1, p12 = ds3._dual_stage_p1_p12(u1, u2, psi)
    if n < 3:
        return p1, p12, np.zeros((n, n, n), dtype=float)
    eye = np.eye(n, dtype=bool)
    invalid = eye[:, :, None] | eye[:, None, :] | eye[None, :, :]
    logits3 = np.broadcast_to(u3[None, None, :], (n, n, n)).copy()
    logits3[invalid] = -np.inf
    m3 = np.max(logits3, axis=2, keepdims=True)
    m3 = np.where(np.isfinite(m3), m3, 0.0)
    e3 = np.exp(logits3 - m3)
    e3[invalid] = 0.0
    s3 = np.sum(e3, axis=2, keepdims=True)
    p3_g12 = np.divide(e3, s3, out=np.zeros_like(e3), where=s3 > 0.0)
    pi = p12[:, :, None] * p3_g12
    return p1, p12, pi


def upgraded_top3_symmetric_tensor(
    u1: Sequence[float] | np.ndarray,
    u2: Sequence[float] | np.ndarray,
    u3: Sequence[float] | np.ndarray,
    psi: np.ndarray | None,
    *,
    p_place: Sequence[float] | np.ndarray | None = None,
    place_eta: float = 0.0,
    psi_3_scale: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pi_ordered, sym_top3)` of shape `(n, n, n)` where `pi_ordered[i1, i2, i3]` is the
    ordered top-3 probability and `sym_top3[a, b, c]` is the unordered top-3 probability summing to
    1.0 over `a < b < c`."""
    u1_a = np.asarray(u1, dtype=float)
    u2_a = np.asarray(u2, dtype=float)
    u3_a = np.asarray(u3, dtype=float)
    n = len(u1_a)
    if n < 3:
        z = np.zeros((n, n, n), dtype=float)
        return z, z

    p1, p12, pi0 = _base_top3_tensor(u1_a, u2_a, u3_a, psi)
    psi_c = (
        np.clip(np.asarray(psi, dtype=float), -4.0, 4.0)
        if psi is not None and np.asarray(psi).shape == (n, n)
        else np.zeros((n, n), dtype=float)
    )

    u3_eff = u3_a.copy()
    eta = float(place_eta)
    if p_place is not None and abs(eta) > 1e-12:
        pp_raw = np.asarray(p_place, dtype=float)
        if len(pp_raw) == n and np.all(np.isfinite(pp_raw)) and float(np.sum(pp_raw)) > 0.0:
            # Base 0a runner top-3 marginal sums to 3.0
            p_top3_0 = p1 + np.sum(p12, axis=0) + np.sum(pi0, axis=(0, 1))
            pp_shares = np.maximum(pp_raw, 1e-6)
            pp_shares = pp_shares / float(np.sum(pp_shares))
            pp_norm = wq._waterfill(pp_shares, 3.0)
            if np.all(np.isfinite(pp_norm)):
                delta_pl = _logit(pp_norm) - _logit(p_top3_0)
                delta_pl = np.clip(delta_pl - float(np.mean(delta_pl)), -2.5, 2.5)
                u3_eff = u3_eff + eta * delta_pl

    g_psi = float(psi_3_scale)
    if abs(eta) <= 1e-12 and abs(g_psi) <= 1e-12:
        pi = pi0
    else:
        eye = np.eye(n, dtype=bool)
        invalid = eye[:, :, None] | eye[:, None, :] | eye[None, :, :]
        logits3 = u3_eff[None, None, :] + g_psi * 0.5 * (psi_c[:, None, :] + psi_c[None, :, :])
        logits3 = np.array(logits3, dtype=float, copy=True)
        logits3[invalid] = -np.inf
        m3 = np.max(logits3, axis=2, keepdims=True)
        m3 = np.where(np.isfinite(m3), m3, 0.0)
        e3 = np.exp(logits3 - m3)
        e3[invalid] = 0.0
        s3 = np.sum(e3, axis=2, keepdims=True)
        p3_g12 = np.divide(e3, s3, out=np.zeros_like(e3), where=s3 > 0.0)
        pi = p12[:, :, None] * p3_g12

    pi_tot = float(np.sum(pi))
    if pi_tot > 0.0:
        pi = pi / pi_tot

    sym = (
        pi
        + pi.transpose(0, 2, 1)
        + pi.transpose(1, 0, 2)
        + pi.transpose(1, 2, 0)
        + pi.transpose(2, 0, 1)
        + pi.transpose(2, 1, 0)
    )
    return pi, sym


def upgraded_top3_wide_and_trio_probs(
    u1: Sequence[float] | np.ndarray,
    u2: Sequence[float] | np.ndarray,
    u3: Sequence[float] | np.ndarray,
    psi: np.ndarray | None,
    *,
    p_place: Sequence[float] | np.ndarray | None = None,
    place_eta: float = 0.0,
    psi_3_scale: float = 0.0,
    horse_nos: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute exact `TRIO` (`sum == 1.0`) and `QUINELLA_PLACE` (`WIDE`, `sum == 3.0`) combination
    probabilities from upgraded `0a + #1342 Place + 3-way psi` top-3 tensor.

    When `horse_nos` is omitted, keys are 0-based index tuples `(i, j, k)` / `(i, j)` with
    `i < j < k` / `i < j`. When `horse_nos` is supplied, also populates `"trio_str"` (`"a,b,c"`)
    and `"wide_str"` (`"a,b"`).
    """
    n = len(u1)
    pi, sym = upgraded_top3_symmetric_tensor(
        u1,
        u2,
        u3,
        psi,
        p_place=p_place,
        place_eta=place_eta,
        psi_3_scale=psi_3_scale,
    )
    trio_idx: dict[tuple[int, int, int], float] = {}
    wide_idx: dict[tuple[int, int], float] = {}
    if n >= 3:
        pair_mat = np.sum(sym, axis=2)
        for i in range(n):
            for j in range(i + 1, n):
                wide_idx[(i, j)] = float(pair_mat[i, j])
                for k in range(j + 1, n):
                    trio_idx[(i, j, k)] = float(sym[i, j, k])

    out: dict[str, Any] = {
        "trio": trio_idx,
        "wide": wide_idx,
        "pi": pi,
        "sym_top3": sym,
    }
    if horse_nos is not None and len(horse_nos) == n:
        nos = [int(x) for x in horse_nos]
        trio_str: dict[str, float] = {}
        wide_str: dict[str, float] = {}
        for (i, j), p_w in wide_idx.items():
            a, b = sorted((nos[i], nos[j]))
            wide_str[f"{a},{b}"] = p_w
        for (i, j, k), p_t in trio_idx.items():
            a, b, c = sorted((nos[i], nos[j], nos[k]))
            trio_str[f"{a},{b},{c}"] = p_t
        out["trio_str"] = trio_str
        out["wide_str"] = wide_str
    return out


# ---------------------------------------------------------------------------------------------
# 2. Range-aware WIDE pool anchor & exact 0a+Place co-placer expected dividend
# ---------------------------------------------------------------------------------------------


def anchor_wide_range_q_pool(
    odds_lo: Sequence[float] | np.ndarray,
    odds_hi: Sequence[float] | np.ndarray | None = None,
    *,
    target_sum: float = 3.0,
) -> np.ndarray:
    """Range-aware de-vig of displayed `WIDE` `[odds_lo, odds_hi]` board summing to `target_sum`
    (`3.0`). Uses harmonic midpoint `2 / (odds_lo + odds_hi)` so `(Favorite, Longshot)` pairs with
    compressed `odds_lo` and wide `odds_hi` are not systematically over-weighted relative to
    `(Midshot, Midshot)` pairs."""
    lo = np.asarray(odds_lo, dtype=float)
    if odds_hi is None:
        hi = lo.copy()
    else:
        hi_raw = np.asarray(odds_hi, dtype=float)
        hi = np.where(np.isfinite(hi_raw) & (hi_raw >= lo), hi_raw, lo)
    out = np.full(len(lo), np.nan, dtype=float)
    ok = np.isfinite(lo) & (lo >= 1.0)
    if not ok.any():
        return out
    mid_o = 0.5 * (lo[ok] + hi[ok])
    inv = 1.0 / np.maximum(mid_o, 1.0)
    shares = inv / float(np.sum(inv))
    if len(shares) <= int(round(target_sum)):
        out[ok] = np.clip(shares * target_sum, 1e-4, 1.0 - 1e-4)
    else:
        out[ok] = wq._waterfill(shares, float(target_sum))
    return out


def price_wide_race_0a(
    *,
    combinations: Sequence[str],
    odds_lo: Sequence[float] | np.ndarray,
    odds_hi: Sequence[float] | np.ndarray | None,
    u1: Sequence[float] | np.ndarray,
    u2: Sequence[float] | np.ndarray,
    u3: Sequence[float] | np.ndarray,
    psi: np.ndarray | None,
    horse_nos: Sequence[int],
    p_place: Sequence[float] | np.ndarray | None = None,
    place_eta: float = 0.0,
    psi_3_scale: float = 0.0,
    payout_rate: float = 0.775,
    target_sum: float = 3.0,
) -> pd.DataFrame:
    """Price all `WIDE` pairs in a race using range-aware `q_pool_wide` and JRA `wide_money` +
    `stake_back_share_dividend` co-placer expected dividend weighted by upgraded `0a+Place`
    conditional 3rd-finisher probabilities."""
    lo_a = np.asarray(odds_lo, dtype=float)
    hi_a = (
        np.where(np.isfinite(odds_hi) & (np.asarray(odds_hi, dtype=float) >= lo_a), odds_hi, lo_a)
        if odds_hi is not None
        else lo_a.copy()
    )
    hi_a = np.asarray(hi_a, dtype=float)
    m = len(combinations)

    parsed: list[tuple[int, int]] = []
    norm_keys: list[str] = []
    board_runners: set[int] = set()
    for c_raw in combinations:
        parts = str(c_raw).replace("-", ",").split(",")
        a, b = sorted((int(parts[0]), int(parts[1])))
        parsed.append((a, b))
        norm_keys.append(f"{a},{b}")
        board_runners.add(a)
        board_runners.add(b)

    hnos_all = [int(x) for x in horse_nos]
    u1_all = np.asarray(u1, dtype=float)
    u2_all = np.asarray(u2, dtype=float)
    u3_all = np.asarray(u3, dtype=float)
    pp_all = np.asarray(p_place, dtype=float) if p_place is not None else None
    psi_all = (
        np.asarray(psi, dtype=float)
        if psi is not None and np.asarray(psi).shape == (len(hnos_all), len(hnos_all))
        else np.zeros((len(hnos_all), len(hnos_all)), dtype=float)
    )

    keep_pos = [
        idx
        for idx, h in enumerate(hnos_all)
        if h in board_runners
        and np.isfinite(u1_all[idx])
        and np.isfinite(u2_all[idx])
        and np.isfinite(u3_all[idx])
    ]
    act_nos = [hnos_all[idx] for idx in keep_pos]
    hno_to_pos = {h: pos for pos, h in enumerate(act_nos)}

    u1_s = u1_all[keep_pos]
    u2_s = u2_all[keep_pos]
    u3_s = u3_all[keep_pos]
    psi_s = psi_all[np.ix_(keep_pos, keep_pos)] if keep_pos else np.zeros((0, 0), dtype=float)
    pp_s = pp_all[keep_pos] if pp_all is not None and len(pp_all) == len(hnos_all) else None

    q_pool_w = anchor_wide_range_q_pool(lo_a, hi_a, target_sum=target_sum)
    q_pool_lo_only = anchor_wide_range_q_pool(lo_a, lo_a, target_sum=target_sum)

    # Recover relative pair money shares: exact JRA wide_money fixed point when board overround is
    # physical (sum in [0.70, 1.30]), else range-aware harmonic inverse shares
    ok_lo = np.isfinite(lo_a) & (lo_a > float(payout_rate))
    pair_shares = np.full(m, np.nan, dtype=float)
    if ok_lo.all() and len(board_runners) >= 3:
        raw_m = nc.wide_money(lo_a, norm_keys, float(payout_rate))
        if np.all(np.isfinite(raw_m)) and np.all(raw_m > 0.0):
            s_tot = float(np.sum(raw_m))
            if 0.70 <= s_tot <= 1.30:
                pair_shares = raw_m / s_tot
    if not np.all(np.isfinite(pair_shares)):
        inv_mid = np.where(ok_lo, 2.0 / np.maximum(lo_a + hi_a, 2.0), np.nan)
        s_inv = float(np.nansum(inv_mid))
        if s_inv > 0.0:
            pair_shares = inv_mid / s_inv

    exp_odds = np.full(m, np.nan, dtype=float)
    sd_cond = np.full(m, np.nan, dtype=float)
    p_order_w = np.full(m, np.nan, dtype=float)

    n_act = len(act_nos)
    if n_act >= 3:
        upg = upgraded_top3_wide_and_trio_probs(
            u1_s,
            u2_s,
            u3_s,
            psi_s,
            p_place=pp_s,
            place_eta=place_eta,
            psi_3_scale=psi_3_scale,
            horse_nos=act_nos,
        )
        sym = upg["sym_top3"]
        wide_str = upg["wide_str"]

        share_mat = np.zeros((n_act, n_act), dtype=float)
        for idx_c, (a, b) in enumerate(parsed):
            if (
                a in hno_to_pos
                and b in hno_to_pos
                and np.isfinite(pair_shares[idx_c])
                and pair_shares[idx_c] > 0.0
            ):
                ia, ib = hno_to_pos[a], hno_to_pos[b]
                share_mat[ia, ib] = float(pair_shares[idx_c])
                share_mat[ib, ia] = float(pair_shares[idx_c])

        # Exact JRA affine co-placer pricing across [odds_lo, odds_hi]:
        # D(a, b | k) = alpha_ab - beta_ab * (m_ak + m_bk) is strictly affine in T_k = m_ak + m_bk,
        # hitting odds_lo at T_max and odds_hi at T_min. When hi is unavailable (hi == lo), falls
        # back to stake_back_share_dividend on physical wide_money shares.
        for idx_c, (a, b) in enumerate(parsed):
            key = norm_keys[idx_c]
            p_order_w[idx_c] = float(wide_str.get(key, np.nan))
            if a not in hno_to_pos or b not in hno_to_pos:
                continue
            ia, ib = sorted((hno_to_pos[a], hno_to_pos[b]))
            s_ab = float(share_mat[ia, ib])
            if not (np.isfinite(s_ab) and s_ab > 0.0):
                continue
            cond_w = sym[ia, ib, :].copy()
            cond_w[ia] = 0.0
            cond_w[ib] = 0.0
            tot_w = float(np.sum(cond_w))
            if tot_w <= 0.0:
                continue
            pk_vec = cond_w / tot_w

            lo_i = float(lo_a[idx_c])
            hi_i = max(lo_i, float(hi_a[idx_c]))
            other_ks = [k for k in range(n_act) if k not in (ia, ib)]
            if not other_ks:
                continue
            t_vals = np.array(
                [float(share_mat[ia, k] + share_mat[ib, k]) for k in other_ks], dtype=float
            )
            t_min = float(np.min(t_vals))
            t_max = float(np.max(t_vals))

            mean_d = 0.0
            mean_d2 = 0.0
            if hi_i > lo_i + 1e-6 and t_max > t_min + 1e-12:
                span_t = t_max - t_min
                span_o = hi_i - lo_i
                for pos_k, k in enumerate(other_ks):
                    pk = float(pk_vec[k])
                    if pk <= 0.0:
                        continue
                    w_k = (t_max - float(t_vals[pos_k])) / span_t
                    raw_o = lo_i + w_k * span_o
                    d_dec = max(1.1, math.floor(raw_o * 10.0 + 1e-9) / 10.0)
                    mean_d += pk * d_dec
                    mean_d2 += pk * (d_dec * d_dec)
            else:
                for k in other_ks:
                    pk = float(pk_vec[k])
                    if pk <= 0.0:
                        continue
                    div_yen = stake_back_share_dividend(
                        s_ab,
                        [float(share_mat[ia, k]), float(share_mat[ib, k])],
                        rate=float(payout_rate),
                        unit=100.0,
                        dividend_step=10.0,
                        min_dividend=110.0,
                    )
                    d_dec = max(lo_i, float(div_yen) / 100.0)
                    mean_d += pk * d_dec
                    mean_d2 += pk * (d_dec * d_dec)
            exp_odds[idx_c] = mean_d
            sd_cond[idx_c] = math.sqrt(max(mean_d2 - mean_d * mean_d, 0.0))

    # Fallback expected odds to geometric midpoint if wide_money degeneracy occurs on any pair
    mid_fb = np.sqrt(np.maximum(lo_a, 1.1) * np.maximum(hi_a, 1.1))
    exp_odds = np.where(np.isfinite(exp_odds) & (exp_odds > 0.0), exp_odds, mid_fb)
    sd_cond = np.where(np.isfinite(sd_cond), sd_cond, 0.25 * np.maximum(hi_a - lo_a, 0.0))
    spread_ln = np.log(np.maximum(hi_a, 1.05) / np.maximum(lo_a, 1.05))

    return pd.DataFrame(
        {
            "ticket_key": norm_keys,
            "odds_lo": lo_a,
            "odds_hi": hi_a,
            "q_pool_wide": q_pool_w,
            "q_pool_lo_only": q_pool_lo_only,
            "p_order_wide": p_order_w,
            "exp_odds_struct": exp_odds,
            "sd_cond_odds": sd_cond,
            "spread_ln": spread_ln,
        }
    )


# ---------------------------------------------------------------------------------------------
# 3. Pool odds bands, per-band `< q` probability blend, & `0b`-style closing-share drift ridge
# ---------------------------------------------------------------------------------------------


def pool_v4_odds_bands(pool: str, *, place_fine: bool = True) -> tuple[str, ...]:
    p = str(pool)
    if p == WIDE_POOL:
        return WIDE_ODDS_BANDS
    return ds3.pool_odds_bands(p, place_fine=place_fine)


def classify_v4_odds_band(pool: str, odds: float, *, place_fine: bool = True) -> str:
    val = float(odds) if np.isfinite(odds) else 10.0
    p = str(pool)
    if p == WIDE_POOL:
        for idx, edge in enumerate(WIDE_ODDS_EDGES):
            if val < edge:
                return WIDE_ODDS_BANDS[idx]
        return WIDE_ODDS_BANDS[-1]
    return ds3.classify_v3_odds_band(p, val, place_fine=place_fine)


def _classify_v4_odds_bands_vec(pool: str, odds_arr: np.ndarray) -> np.ndarray:
    p = str(pool)
    vals = np.where(np.isfinite(odds_arr), odds_arr, 10.0)
    if p == WIDE_POOL:
        idx = np.searchsorted(np.asarray(WIDE_ODDS_EDGES, dtype=float), vals, side="right")
        return np.asarray(WIDE_ODDS_BANDS, dtype=object)[idx]
    if p == TRIO_POOL:
        idx = np.searchsorted(np.asarray(ee.TRIO_ODDS_EDGES, dtype=float), vals, side="right")
        return np.asarray(ds3.TRIO_ODDS_BANDS, dtype=object)[idx]
    return np.array([classify_v4_odds_band(p, float(v)) for v in vals], dtype=object)


def fit_band_blend_alphas_oof(
    df: pd.DataFrame,
    *,
    target_quarter: str,
    pool: str,
    target_sum: float = 1.0,
    embargo_days: int = ds3.DEFAULT_EMBARGO_DAYS,
    prior_strength: float = 25.0,
) -> dict[str, float]:
    """Fit per-odds-band probability blend weights `alpha_b in [0, 1]` strictly `< target_quarter`
    with `embargo_days` gap (zero target-quarter leakage), shrunk toward `< target_quarter`
    global `alpha_0`."""
    p_name = str(pool)
    bands = pool_v4_odds_bands(p_name)
    default_out = {b: 0.50 for b in bands}
    if df.empty:
        return default_out

    cut_iso = ds3.embargo_cutoff_date(str(target_quarter), embargo_days=embargo_days).isoformat()
    q_col = df["quarter"].astype(str).to_numpy()
    rd_col = df["race_date"].astype(str).str.slice(0, 10).to_numpy()
    p_col = df["pool"].astype(str).to_numpy() if "pool" in df.columns else np.full(len(df), p_name)

    qp_all = pd.to_numeric(df["q_pool"], errors="coerce").to_numpy(dtype=float)
    po_all = pd.to_numeric(df["p_order"], errors="coerce").to_numpy(dtype=float)

    mask = (
        (p_col == p_name)
        & (q_col < str(target_quarter))
        & (rd_col <= cut_iso)
        & np.isfinite(qp_all)
        & (qp_all > 0.0)
        & np.isfinite(po_all)
        & (po_all > 0.0)
    )
    if not mask.any():
        return default_out

    sub = df.loc[mask].reset_index(drop=True)
    qp = np.clip(sub["q_pool"].to_numpy(dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    po = np.clip(sub["p_order"].to_numpy(dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    hit = sub["hit"].fillna(False).to_numpy(dtype=bool)
    if not hit.any():
        return default_out

    odds_col = "odds_d" if "odds_d" in sub.columns else "odds_eff_d"
    odds_v = (
        pd.to_numeric(sub[odds_col], errors="coerce").fillna(10.0).to_numpy(dtype=float)
        if odds_col in sub.columns
        else float(V4_POOL_RATES.get(p_name, 0.75)) / np.maximum(qp, 1e-3)
    )
    band_arr = _classify_v4_odds_bands_vec(p_name, odds_v)
    codes, uniques = pd.factorize(sub["race_id"].astype(str).to_numpy(), sort=False)
    n_races = len(uniques)

    is_multi = float(target_sum) > 1.0 + 1e-6
    if not is_multi:
        ln_qp = np.log(qp)
        ln_po = np.log(po)
        hit_idx = np.flatnonzero(hit)
        hit_codes = codes[hit_idx]

        def _global_obj(a: float) -> float:
            s = a * ln_qp + (1.0 - a) * ln_po
            mx = np.full(n_races, -np.inf, dtype=float)
            np.maximum.at(mx, codes, s)
            sh = s - mx[codes]
            denom = np.bincount(codes, weights=np.exp(sh), minlength=n_races)
            ll = -(sh[hit_idx] - np.log(np.maximum(denom[hit_codes], 1e-12)))
            return float(np.sum(ll))

        res_g = minimize_scalar(_global_obj, bounds=(0.0, 1.0), method="bounded")
        alpha_g = float(np.clip(res_g.x, 0.0, 1.0))

        # Coordinate polish per band with L2 shrinkage toward alpha_g
        out_b: dict[str, float] = {}
        for b in bands:
            bm = band_arr == b
            n_bh = int(np.sum(hit & bm))
            if n_bh < 5:
                out_b[b] = alpha_g
                continue
            a_vec_base = np.full(len(sub), alpha_g, dtype=float)

            def _band_obj(ab: float, _bm: np.ndarray = bm, _base: np.ndarray = a_vec_base) -> float:
                av = np.where(_bm, ab, _base)
                s = av * ln_qp + (1.0 - av) * ln_po
                mx = np.full(n_races, -np.inf, dtype=float)
                np.maximum.at(mx, codes, s)
                sh = s - mx[codes]
                denom = np.bincount(codes, weights=np.exp(sh), minlength=n_races)
                ll = -float(np.sum(sh[hit_idx] - np.log(np.maximum(denom[hit_codes], 1e-12))))
                return ll + float(prior_strength) * ((ab - alpha_g) ** 2)

            rb = minimize_scalar(_band_obj, bounds=(0.0, 1.0), method="bounded")
            out_b[b] = float(np.clip(rb.x, 0.0, 1.0))
        return out_b

    # Multi-winner (`WIDE`, target_sum == 3.0): fast logit binary cross-entropy + per-band shrinkage
    l_qp = _logit(qp)
    l_po = _logit(po)
    y_f = hit.astype(float)

    def _bce_multi(a_vec: np.ndarray) -> float:
        z = a_vec * l_qp + (1.0 - a_vec) * l_po
        p_sig = wq._sigmoid(z)
        # Fast proportional race sum calibration to target_sum
        r_sum = np.bincount(codes, weights=p_sig, minlength=n_races)
        scale = float(target_sum) / np.maximum(r_sum[codes], 1e-9)
        p_cal = np.clip(p_sig * scale, 1e-9, 1.0 - 1e-9)
        return float(-np.sum(y_f * np.log(p_cal) + (1.0 - y_f) * np.log(1.0 - p_cal)))

    res_gm = minimize_scalar(
        lambda a: _bce_multi(np.full(len(sub), float(a), dtype=float)),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    alpha_gm = float(np.clip(res_gm.x, 0.0, 1.0))

    out_m: dict[str, float] = {}
    for b in bands:
        bm = band_arr == b
        if int(np.sum(hit & bm)) < 10:
            out_m[b] = alpha_gm
            continue
        z_qp_b = l_qp[bm]
        z_po_b = l_po[bm]
        y_b = y_f[bm]

        def _band_bce(
            ab: float,
            _zqp: np.ndarray = z_qp_b,
            _zpo: np.ndarray = z_po_b,
            _yb: np.ndarray = y_b,
        ) -> float:
            pb = np.clip(wq._sigmoid(ab * _zqp + (1.0 - ab) * _zpo), 1e-9, 1.0 - 1e-9)
            ll = -float(np.sum(_yb * np.log(pb) + (1.0 - _yb) * np.log(1.0 - pb)))
            return ll + float(prior_strength) * ((ab - alpha_gm) ** 2)

        rb = minimize_scalar(_band_bce, bounds=(0.0, 1.0), method="bounded")
        out_m[b] = float(np.clip(rb.x, 0.0, 1.0))
    return out_m


def blend_band_probabilities(
    q_pool: Sequence[float] | np.ndarray,
    p_order: Sequence[float] | np.ndarray,
    race_id: Sequence[str] | np.ndarray,
    odds_d: Sequence[float] | np.ndarray,
    *,
    alphas_by_band: Mapping[str, float],
    pool: str,
    target_sum: float = 1.0,
) -> np.ndarray:
    """Apply band-specific `alpha_b` probability blend and normalize per race to `target_sum`
    (`1.0` softmax for `TRIO`, `3.0` exact logistic intercept shift for `QUINELLA_PLACE`)."""
    qp = np.clip(np.asarray(q_pool, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    po = np.clip(np.asarray(p_order, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    bands = _classify_v4_odds_bands_vec(str(pool), np.asarray(odds_d, dtype=float))
    a_arr = np.array([float(alphas_by_band.get(str(b), 0.50)) for b in bands], dtype=float)

    out = np.full(len(qp), np.nan, dtype=float)
    is_multi = float(target_sum) > 1.0 + 1e-6

    if not is_multi:
        scores = a_arr * np.log(qp) + (1.0 - a_arr) * np.log(po)
        for idx in wq._race_groups(race_id):
            if len(idx) == 0:
                continue
            s = scores[idx]
            ok = np.isfinite(s)
            if not ok.any():
                continue
            w = np.exp(s[ok] - float(np.max(s[ok])))
            out[idx[ok]] = w / float(np.sum(w))
        return out

    l_scores = a_arr * _logit(qp) + (1.0 - a_arr) * _logit(po)
    for idx in wq._race_groups(race_id):
        if len(idx) == 0:
            continue
        ls = l_scores[idx]
        ok = np.isfinite(ls)
        if not ok.any():
            continue
        n_ok = int(np.sum(ok))
        if n_ok <= int(round(target_sum)):
            p_raw = wq._sigmoid(ls[ok])
            out[idx[ok]] = np.clip(
                p_raw * (target_sum / max(float(np.sum(p_raw)), 1e-9)), 1e-4, 0.999
            )
        else:
            out[idx[ok]] = wq._solve_sum_constraint(ls[ok], float(target_sum))
    return out


def _exotic_drift_design(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    ln_qd = np.clip(
        np.nan_to_num(pd.to_numeric(df["ln_q_d"], errors="coerce").to_numpy(float), nan=-4.0),
        -12.0,
        0.0,
    )
    mom = (
        np.clip(
            np.nan_to_num(
                pd.to_numeric(df["delta_ln_q_t10_t3"], errors="coerce").to_numpy(float), nan=0.0
            ),
            -1.5,
            1.5,
        )
        if "delta_ln_q_t10_t3" in df.columns
        else np.zeros(n, dtype=float)
    )
    xp_gap = (
        np.clip(
            np.nan_to_num(pd.to_numeric(df["xp_gap_d"], errors="coerce").to_numpy(float), nan=0.0),
            -2.5,
            2.5,
        )
        if "xp_gap_d" in df.columns
        else np.zeros(n, dtype=float)
    )
    spread = (
        np.clip(
            np.nan_to_num(pd.to_numeric(df["spread_ln"], errors="coerce").to_numpy(float), nan=0.0),
            0.0,
            2.5,
        )
        if "spread_ln" in df.columns
        else np.zeros(n, dtype=float)
    )
    fsize = (
        np.clip(
            (
                np.nan_to_num(
                    pd.to_numeric(df["field_size"], errors="coerce").to_numpy(float), nan=14.0
                )
                - 14.0
            )
            / 4.0,
            -2.5,
            1.5,
        )
        if "field_size" in df.columns
        else np.zeros(n, dtype=float)
    )
    return np.column_stack(
        [
            np.ones(n, dtype=float),
            (ln_qd + 4.0) / 2.5,
            mom,
            xp_gap,
            spread,
            fsize,
        ]
    )


def fit_exotic_drift_ridge_oof(
    df: pd.DataFrame,
    *,
    target_quarter: str,
    pool: str,
    embargo_days: int = ds3.DEFAULT_EMBARGO_DAYS,
    lam: float = 200.0,
) -> np.ndarray:
    """Fit `0b`-style closing log-share drift ridge (`ln_q_final - ln_q_d`) strictly
    `< target_quarter` with `embargo_days` gap."""
    p_name = str(pool)
    n_feat = 6
    if df.empty or "ln_q_final" not in df.columns or "ln_q_d" not in df.columns:
        return np.zeros(n_feat, dtype=float)

    cut_iso = ds3.embargo_cutoff_date(str(target_quarter), embargo_days=embargo_days).isoformat()
    q_col = df["quarter"].astype(str).to_numpy()
    rd_col = df["race_date"].astype(str).str.slice(0, 10).to_numpy()
    p_col = df["pool"].astype(str).to_numpy() if "pool" in df.columns else np.full(len(df), p_name)
    ln_qd = pd.to_numeric(df["ln_q_d"], errors="coerce").to_numpy(dtype=float)
    ln_qf = pd.to_numeric(df["ln_q_final"], errors="coerce").to_numpy(dtype=float)

    tr_m = (
        (p_col == p_name)
        & (q_col < str(target_quarter))
        & (rd_col <= cut_iso)
        & np.isfinite(ln_qd)
        & np.isfinite(ln_qf)
    )
    if int(np.sum(tr_m)) < 50:
        return np.zeros(n_feat, dtype=float)

    sub = df.loc[tr_m]
    x_tr = _exotic_drift_design(sub)
    y_tr = np.clip(ln_qf[tr_m] - ln_qd[tr_m], -1.25, 1.25)
    pen = np.diag([10.0, float(lam), float(lam), float(lam), float(lam), float(lam)])
    h_mat = x_tr.T @ x_tr + pen
    g_vec = x_tr.T @ y_tr
    try:
        beta = np.linalg.solve(h_mat, g_vec)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(h_mat) @ g_vec
    return np.asarray(beta, dtype=float)


def predict_exotic_drift_oof(
    df: pd.DataFrame,
    *,
    target_quarter: str,
    pool: str,
    embargo_days: int = ds3.DEFAULT_EMBARGO_DAYS,
    lam: float = 200.0,
) -> np.ndarray:
    """Predict `E[ln_q_final - ln_q_d | X_{T-3}]` strictly `< target_quarter`."""
    if df.empty:
        return np.zeros(0, dtype=float)
    beta = fit_exotic_drift_ridge_oof(
        df,
        target_quarter=target_quarter,
        pool=pool,
        embargo_days=embargo_days,
        lam=lam,
    )
    x_all = _exotic_drift_design(df)
    return np.clip(x_all @ beta, -0.45, 0.45)


def apply_nowcast_share_shift(
    q_pool: Sequence[float] | np.ndarray,
    pred_delta_ln_q: Sequence[float] | np.ndarray,
    race_id: Sequence[str] | np.ndarray,
    *,
    target_sum: float = 1.0,
) -> np.ndarray:
    """Shift `q_pool` by predicted closing log-share drift and re-normalize per race to
    `target_sum` (`1.0` for `TRIO`, `3.0` waterfill for `WIDE`)."""
    qp = np.asarray(q_pool, dtype=float)
    dl = np.nan_to_num(np.asarray(pred_delta_ln_q, dtype=float), nan=0.0)
    raw = np.maximum(qp, 1e-9) * np.exp(np.clip(dl, -0.45, 0.45))
    out = np.full(len(qp), np.nan, dtype=float)
    is_multi = float(target_sum) > 1.0 + 1e-6
    for idx in wq._race_groups(race_id):
        if len(idx) == 0:
            continue
        ok = np.isfinite(qp[idx]) & (qp[idx] > 0.0)
        if not ok.any():
            continue
        r_sub = raw[idx[ok]]
        shares = r_sub / max(float(np.sum(r_sub)), 1e-12)
        if not is_multi:
            out[idx[ok]] = shares
        elif len(shares) <= int(round(target_sum)):
            out[idx[ok]] = np.clip(shares * target_sum, 1e-4, 0.999)
        else:
            out[idx[ok]] = wq._waterfill(shares, float(target_sum))
    return out


# ---------------------------------------------------------------------------------------------
# 4. 7-pool versioned 2D monotone ridge meta-calibrator, `Sigma_race`, solver & settlement
# ---------------------------------------------------------------------------------------------


def _build_v4_pool_2d_design(
    df: pd.DataFrame,
    *,
    pool: str,
    place_fine: bool = True,
    cont_stats: rmc._ContDesignStats | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    n = len(df)
    bands = pool_v4_odds_bands(pool, place_fine=place_fine)
    ev_c = np.clip(df["ev_raw"].to_numpy(dtype=float), 0.05, 3.50) - 1.0
    hinges = [rmc._softplus(ev_c - (knot - 1.0)) for knot in rmc.HINGE_KNOTS]

    b_col = df["v4_odds_band"].astype(str).to_numpy()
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


def fit_v4_pool_meta_calibrator_oof(
    df_pool: pd.DataFrame,
    *,
    pool: str,
    quarters: Sequence[str],
    place_fine: bool = True,
    embargo_days: int = ds3.DEFAULT_EMBARGO_DAYS,
) -> pd.DataFrame:
    """Fit strictly `< q` (with `embargo_days` gap) 2D monotone ridge meta-calibrator for any of
    the 7 pools (including `QUINELLA_PLACE` and upgraded `TRIO`)."""
    p = str(pool)
    if p not in V4_POOL_RATES:
        raise ValueError(f"unsupported v4 pool: {p!r}")
    work = df_pool.copy().reset_index(drop=True)
    if work.empty:
        work["ev_meta_post"] = np.zeros(0, dtype=float)
        work["se_meta_est"] = np.zeros(0, dtype=float)
        return work

    odds_eff = np.maximum(
        1.05, pd.to_numeric(work["odds_eff_d"], errors="coerce").fillna(4.0).to_numpy(dtype=float)
    )
    work["odds_eff_d"] = odds_eff
    work["v4_odds_band"] = _classify_v4_odds_bands_vec(p, odds_eff)
    if "payout_rate_boost" not in work.columns:
        pr = (
            pd.to_numeric(work["payout_rate_race"], errors="coerce")
            .fillna(V4_POOL_RATES[p])
            .to_numpy(dtype=float)
            if "payout_rate_race" in work.columns
            else np.full(len(work), V4_POOL_RATES[p], dtype=float)
        )
        work["payout_rate_boost"] = pr - float(V4_POOL_RATES[p])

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
    base_rate = float(V4_POOL_RATES[p])
    ev_post = np.full(len(work), np.nan, dtype=float)
    se_est = np.full(len(work), np.nan, dtype=float)

    for q_k in [str(q) for q in quarters]:
        cur_m = q_col == q_k
        if not cur_m.any():
            continue
        cut_iso = ds3.embargo_cutoff_date(q_k, embargo_days=embargo_days).isoformat()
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
        mu_pool = base_rate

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

        x_tr, lam, is_band_int, mono_idx = _build_v4_pool_2d_design(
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

        x_cur, _, _, _ = _build_v4_pool_2d_design(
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


def fit_v4_pool_meta_calibrator_frozen_entry(
    df_pool: pd.DataFrame,
    *,
    pool: str,
    place_fine: bool = True,
) -> dict[str, Any]:
    """Fit full-development (`<= 2026-11-30`) `v4_2d_hinge_0ab` 2D smooth-monotone meta-calibrator
    weights for `pool` (e.g. `TRIO`) in the frozen `regime_meta_calibrator.json` schema."""
    p = str(pool)
    if p not in V4_POOL_RATES:
        raise ValueError(f"unsupported v4 pool: {p!r}")
    base_rate = float(V4_POOL_RATES[p])
    bands = pool_v4_odds_bands(p, place_fine=place_fine)
    cont_cols = (
        "flow_align",
        "agree_score",
        "payout_rate_boost",
        "intraday_draw_ae",
        "intraday_front_ae",
        "kappa_pair_oof",
    )
    work = df_pool.copy().reset_index(drop=True)
    if work.empty:
        return {
            "architecture": "v4_2d_hinge_0ab",
            "n_train": 0,
            "fitted": False,
            "mu_pool": base_rate,
            "sigma_resid_sq": 0.25,
            "odds_bands": list(bands),
            "cont_cols": list(cont_cols),
        }

    odds_eff = np.maximum(
        1.05, pd.to_numeric(work["odds_eff_d"], errors="coerce").fillna(4.0).to_numpy(dtype=float)
    )
    work["odds_eff_d"] = odds_eff
    work["v4_odds_band"] = _classify_v4_odds_bands_vec(p, odds_eff)
    if "payout_rate_boost" not in work.columns:
        pr = (
            pd.to_numeric(work["payout_rate_race"], errors="coerce")
            .fillna(base_rate)
            .to_numpy(dtype=float)
            if "payout_rate_race" in work.columns
            else np.full(len(work), base_rate, dtype=float)
        )
        work["payout_rate_boost"] = pr - base_rate
    for c in cont_cols:
        if c not in work.columns:
            work[c] = 0.0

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
    tr_m = base_elig & dml_pos
    if int(tr_m.sum()) < rmc.MIN_TRAIN_ROWS:
        tr_m = base_elig
    prior_df = work.loc[tr_m].reset_index(drop=True)
    if len(prior_df) < rmc.MIN_TRAIN_ROWS:
        return {
            "architecture": "v4_2d_hinge_0ab",
            "n_train": int(len(prior_df)),
            "fitted": False,
            "mu_pool": base_rate,
            "sigma_resid_sq": 0.25,
            "odds_bands": list(bands),
            "cont_cols": list(cont_cols),
        }

    hit_p = prior_df["hit"].fillna(False).to_numpy(dtype=bool)
    div_col = "dividend_yen" if "dividend_yen" in prior_df.columns else "dividend"
    div_p = pd.to_numeric(prior_df[div_col], errors="coerce").fillna(0.0).to_numpy(float)
    y = np.where(hit_p, div_p / 100.0, 0.0)
    odds_p = np.maximum(prior_df["odds_eff_d"].to_numpy(dtype=float), 1.1)
    w = 1.0 / np.maximum(odds_p - 1.0, 0.5)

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

    x_tr, lam, is_band_int, mono_idx = _build_v4_pool_2d_design(
        prior_df, pool=p, place_fine=place_fine, cont_stats=c_stats
    )
    theta0 = np.where(is_band_int, base_rate, 0.0)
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
    return {
        "architecture": "v4_2d_hinge_0ab",
        "place_fine": bool(place_fine),
        "n_train": int(len(prior_df)),
        "fitted": True,
        "mu_pool": base_rate,
        "sigma_resid_sq": round(sigma_resid_sq, 8),
        "hinge_knots": list(rmc.HINGE_KNOTS),
        "softplus_tau": float(rmc.SOFTPLUS_TAU),
        "odds_bands": list(bands),
        "cont_cols": list(cont_cols),
        "cont_means": [round(float(v), 8) for v in c_means],
        "cont_stds": [round(float(v), 8) for v in c_stds],
        "cont_active": [bool(v) for v in c_act],
        "theta": [round(float(v), 8) for v in theta],
        "h_inv": [[round(float(x), 10) for x in row] for row in h_inv],
        "h_inv_diag": [round(float(v), 10) for v in np.diag(h_inv)],
    }


def seven_pool_ticket_covariance_race(
    tickets: pd.DataFrame,
    *,
    ord_card: ds3.DualStageOrderingCard | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact intra-race payoff covariance `Sigma_race` over all `0a` ordered top-3 states
    `(i_1, i_2, i_3)` across all 7 pools (`WIN, PLACE, BRACKET_QUINELLA, QUINELLA, QUINELLA_PLACE,
    FORECAST, TRIO`)."""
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
    _, p12 = ds3._dual_stage_p1_p12(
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
        elif pool == WIDE_POOL and n >= 3:
            parts = t_key.split(",")
            if len(parts) == 2:
                a, b = sorted((int(parts[0]), int(parts[1])))
                in_a = (h1_ord == a) | (h2_ord == a) | (h3_ord == a)
                in_b = (h1_ord == b) | (h2_ord == b) | (h3_ord == b)
                hit_mat[t_i] = (in_a & in_b).astype(float)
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


def _extract_v4_payout_rates(df: pd.DataFrame, pools: np.ndarray) -> np.ndarray:
    base = np.array([float(V4_POOL_RATES.get(str(p), 0.775)) for p in pools], dtype=float)
    if "payout_rate_race" not in df.columns:
        return base
    raw = pd.to_numeric(df["payout_rate_race"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(raw) & (raw > 0.0) & (raw <= 1.0), raw, base)


def solve_race_stakes_v4(
    cands: pd.DataFrame,
    *,
    ord_card: ds3.DualStageOrderingCard | None = None,
    prior_tickets: pd.DataFrame | None = None,
    risk_scale_yen: float = 200_000.0,
    flat_1000: bool = False,
    max_stake_yen: int = ds3.DEFAULT_MAX_STAKE_YEN,
    kappa_by_pool: Mapping[str, float] | float = 0.50,
    pool_caps: Mapping[str, int] | None = None,
    max_tickets: int = ds3.DEFAULT_MAX_TICKETS,
    rho_race: float = ds3.DEFAULT_RHO_RACE,
    precomputed_cov: np.ndarray | None = None,
) -> np.ndarray:
    """7-pool concave-impact covariance solver supporting `QUINELLA_PLACE` (`WIDE`) 3-winner
    dilution alongside `WIN, PLACE, BRACKET_QUINELLA, QUINELLA, FORECAST, TRIO`, plus optional
    Pass-2 conditioning on locked Pass-1 `prior_tickets` (`WIN`, `BRACKET_QUINELLA`, `TRIO`)."""
    m = len(cands)
    if m == 0:
        return np.zeros(0, dtype=int)

    prior_df: pd.DataFrame | None = None
    prior_count_by_pool: dict[str, int] = {}
    prior_stake_by_pool: dict[str, float] = {}
    if (
        prior_tickets is not None
        and not prior_tickets.empty
        and "stake_yen" in prior_tickets.columns
    ):
        p_stakes = pd.to_numeric(prior_tickets["stake_yen"], errors="coerce").fillna(0.0)
        p_sub = prior_tickets.loc[p_stakes > 0.0].copy().reset_index(drop=True)
        if not p_sub.empty:
            prior_df = p_sub
            for p_row_pool, p_row_s in zip(
                p_sub["pool"].astype(str),
                pd.to_numeric(p_sub["stake_yen"], errors="coerce").fillna(0.0),
                strict=True,
            ):
                prior_count_by_pool[p_row_pool] = prior_count_by_pool.get(p_row_pool, 0) + 1
                prior_stake_by_pool[p_row_pool] = prior_stake_by_pool.get(p_row_pool, 0.0) + float(
                    p_row_s
                )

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
        else {"WIN": 2, "BRACKET_QUINELLA": 2, "PLACE": 1, "QUINELLA": 1}
    )
    allowed_mask = np.array(
        [caps_map.get(str(p), 0) - prior_count_by_pool.get(str(p), 0) > 0 for p in pools_all],
        dtype=bool,
    )

    eligible = (
        allowed_mask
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

    n_prior = 0 if prior_df is None else len(prior_df)
    rem_slots = max(0, int(max_tickets) - n_prior)
    if rem_slots == 0:
        return np.zeros(m, dtype=int)

    tau_eff = 120_000.0 if flat_1000 or risk_scale_yen <= 0.0 else float(risk_scale_yen)
    cap_int = int(max_stake_yen)
    grid_pos = (
        np.array([float(ds3.FLAT_COMP_STAKE_YEN)], dtype=float)
        if flat_1000
        else np.arange(
            ds3.MIN_STAKE_YEN, cap_int + ds3.STAKE_STEP_YEN, ds3.STAKE_STEP_YEN, dtype=float
        )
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
    rates_all = _extract_v4_payout_rates(cands, pools_all)
    k_pl_val = int(ord_card.k_places) if ord_card is not None and ord_card.k_places >= 1 else 3
    if "k_places" in cands.columns:
        k_pl_all = np.maximum(
            1, pd.to_numeric(cands["k_places"], errors="coerce").fillna(k_pl_val).to_numpy(int)
        )
    else:
        k_pl_all = np.full(m, k_pl_val, dtype=int)

    div_k_all = np.where(
        pools_all == "PLACE",
        k_pl_all.astype(float),
        np.where(pools_all == WIDE_POOL, 3.0, 1.0),
    )
    w_all = (rates_all / div_k_all) * v_hat_all / odds_all
    var_diag = np.square(sd_arr) + np.square(se_arr)

    solo_u = np.full(m, -np.inf, dtype=float)
    for i in np.flatnonzero(eligible):
        imp = np.minimum((1.0 + grid_pos / v_hat_all[i]) / (1.0 + grid_pos / w_all[i]), 1.0)
        u_vec = grid_pos * (r_lcb[i] * imp - 1.0) - (0.5 / tau_eff) * var_diag[i] * np.square(
            grid_pos
        )
        solo_u[i] = float(np.max(u_vec))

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
        rem_pool = caps_map.get(p_i, 0) - prior_count_by_pool.get(p_i, 0)
        if rem_pool <= 0:
            continue
        lim_p = max(rem_pool, V4_POOL_SHORTLIST_CAPS.get(p_i, 8))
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
    prior_cross_vec = np.zeros(m_s, dtype=float)
    if prior_df is not None and precomputed_cov is not None:
        raise ValueError(
            "solve_race_stakes_v4 cannot combine precomputed_cov with non-empty prior_tickets; "
            "pass precomputed_cov=None so joint cross-covariance is computed"
        )
    if prior_df is not None and precomputed_cov is None:
        p_cov = pd.DataFrame(
            {
                "pool": prior_df["pool"].astype(str),
                "ticket_key": prior_df["ticket_key"].astype(str),
                "sd_ticket": pd.to_numeric(
                    prior_df["sd_ticket"] if "sd_ticket" in prior_df.columns else 2.0,
                    errors="coerce",
                ).fillna(2.0),
                "horse_ids": (
                    prior_df["horse_ids"].astype(str)
                    if "horse_ids" in prior_df.columns
                    else pd.Series("", index=prior_df.index)
                ),
            }
        )
        se_prior = np.clip(
            np.nan_to_num(
                pd.to_numeric(
                    prior_df["se_meta_est"] if "se_meta_est" in prior_df.columns else 0.05,
                    errors="coerce",
                ).to_numpy(dtype=float),
                nan=0.05,
            ),
            1e-4,
            2.5,
        )
        s_prior = (
            pd.to_numeric(prior_df["stake_yen"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
        comb_cov_df = pd.concat([sub_df[cov_cols], p_cov[cov_cols]], ignore_index=True)
        cov_all, _ = seven_pool_ticket_covariance_race(comb_cov_df, ord_card=ord_card)
        omega_ep_all = ds3.two_component_epistemic_cov(
            comb_cov_df, np.concatenate([se_s, se_prior]), rho_race=rho_race
        )
        omega_all = cov_all + omega_ep_all
        omega = omega_all[:m_s, :m_s].copy()
        prior_cross_vec = omega_all[:m_s, m_s:] @ s_prior
    else:
        if precomputed_cov is not None:
            cov = precomputed_cov[np.ix_(cand_idx, cand_idx)].copy()
        else:
            cov, _ = seven_pool_ticket_covariance_race(sub_df[cov_cols], ord_card=ord_card)
        omega_ep = ds3.two_component_epistemic_cov(sub_df[cov_cols], se_s, rho_race=rho_race)
        omega = cov + omega_ep

    s_full = np.zeros(m_s, dtype=float)
    same_pool_map: dict[str, list[int]] = {}
    for k in range(m_s):
        same_pool_map.setdefault(str(pools_s[k]), []).append(k)

    inv_2tau = 0.5 / tau_eff
    grid_full = (
        np.array([0.0, float(ds3.FLAT_COMP_STAKE_YEN)], dtype=float)
        if flat_1000
        else np.arange(0, cap_int + ds3.STAKE_STEP_YEN, ds3.STAKE_STEP_YEN, dtype=float)
    )
    grid_pos_sq = np.square(grid_pos)
    grid_full_sq = np.square(grid_full)

    def _pool_gain_vec(idx_k: int, cand_grid: np.ndarray) -> np.ndarray:
        p_k = str(pools_s[idx_k])
        siblings = same_pool_map[p_k]
        s_other = float(prior_stake_by_pool.get(p_k, 0.0))
        for j in siblings:
            if j != idx_k:
                s_other += float(s_full[j])
        s_pool_vec = s_other + cand_grid
        imp_k = np.minimum(
            (1.0 + s_pool_vec / v_hat_s[idx_k]) / (1.0 + cand_grid / w_s[idx_k]), 1.0
        )
        total_gain = cand_grid * (r_s[idx_k] * imp_k - 1.0)
        for j in siblings:
            if j == idx_k:
                continue
            s_j = float(s_full[j])
            if s_j <= 0.0:
                continue
            imp_j = np.minimum((1.0 + s_pool_vec / v_hat_s[j]) / (1.0 + s_j / w_s[j]), 1.0)
            total_gain = total_gain + s_j * (r_s[j] * imp_j - 1.0)
        return total_gain

    def _coordinate_ascent(active_list: list[int]) -> None:
        if flat_1000 or not active_list:
            return
        for _sw in range(ds3._SWEEP_MAX):
            changed = False
            for idx_k in active_list:
                old_s = float(s_full[idx_k])
                g_vec = _pool_gain_vec(idx_k, grid_full)
                cross_k = float(
                    np.dot(omega[idx_k, :], s_full)
                    - omega[idx_k, idx_k] * old_s
                    + prior_cross_vec[idx_k]
                )
                pen_vec = inv_2tau * (
                    omega[idx_k, idx_k] * grid_full_sq + (2.0 * cross_k) * grid_full
                )
                new_s = float(grid_full[int(np.argmax(g_vec - pen_vec))])
                if new_s != old_s:
                    s_full[idx_k] = new_s
                    changed = True
            if not changed:
                break

    used_by_pool: dict[str, int] = dict(prior_count_by_pool)
    active_set: list[int] = []
    while len(active_set) < rem_slots:
        best_k = -1
        best_du = 0.0
        best_s = 0.0
        for idx_k in range(m_s):
            if idx_k in active_set or s_full[idx_k] > 0.0:
                continue
            p_k = str(pools_s[idx_k])
            if used_by_pool.get(p_k, 0) >= caps_map.get(p_k, 0):
                continue
            g0 = float(_pool_gain_vec(idx_k, np.zeros(1, dtype=float))[0])
            g_pos = _pool_gain_vec(idx_k, grid_pos)
            cross_k = float(np.dot(omega[idx_k, :], s_full) + prior_cross_vec[idx_k])
            pen_pos = inv_2tau * (omega[idx_k, idx_k] * grid_pos_sq + (2.0 * cross_k) * grid_pos)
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
        s_full[best_k] = best_s
        _coordinate_ascent(active_set)
        kept_now: list[int] = []
        for idx_a in active_set:
            if s_full[idx_a] > 0.0:
                kept_now.append(idx_a)
            else:
                pa = str(pools_s[idx_a])
                used_by_pool[pa] = max(prior_count_by_pool.get(pa, 0), used_by_pool.get(pa, 1) - 1)
        if len(kept_now) < len(active_set):
            active_set = kept_now
            break

    stakes_out = np.zeros(m, dtype=int)
    for idx_k in range(m_s):
        stakes_out[cand_idx[idx_k]] = int(round(s_full[idx_k]))
    return stakes_out


def settle_dynamic_tickets_v4(
    tickets: pd.DataFrame,
    *,
    stake_yen: float | None = None,
    max_stake_yen: int = ds3.DEFAULT_MAX_STAKE_YEN,
    dividend_haircut: float = 0.0,
    depth_scale: float = 1.0,
    enforce_max_stake: bool = True,
) -> np.ndarray:
    """Settle variable-stake tickets across all 7 pools (`WIN, PLACE, BRACKET_QUINELLA, QUINELLA,
    QUINELLA_PLACE, FORECAST, TRIO`), applying JRA 3-winner co-placer surplus-sharing own-stake
    dilution to `QUINELLA_PLACE` (`WIDE`) and `K_r`-winner dilution to `PLACE`."""
    if tickets.empty:
        return np.zeros(0, dtype=float)
    bad = sorted(set(tickets["pool"].astype(str).unique()) - set(SEVEN_POOLS))
    if bad:
        raise ValueError(f"unsupported pool(s) in settle_dynamic_tickets_v4: {bad}")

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
    rates = _extract_v4_payout_rates(tickets, pools)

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
                        np.array([d_hist + ds3._HALF_DIV_STEP]),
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

    # Multi-winner surplus-sharing dilution (`PLACE` with k_places, `QUINELLA_PLACE` with k=3)
    multi_m = win_act & np.isin(pools, ["PLACE", WIDE_POOL])
    if multi_m.any():
        k_pl_col = (
            np.maximum(
                1, pd.to_numeric(tickets["k_places"], errors="coerce").fillna(3).to_numpy(int)
            )
            if "k_places" in tickets.columns
            else np.full(len(tickets), 3, dtype=int)
        )
        for idx_i in np.flatnonzero(multi_m):
            s_i = float(stakes[idx_i])
            d_i = float(div[idx_i])
            v_i = float(v_tot[idx_i])
            if not (np.isfinite(v_i) and v_i > 0.0):
                out[idx_i] = (s_i / 100.0) * d_i * haircut_mult
                continue
            r_m = float(rates[idx_i])
            k_i = 3.0 if str(pools[idx_i]) == WIDE_POOL else float(k_pl_col[idx_i])
            d_mid = d_i + ds3._HALF_DIV_STEP
            s_pl = max(s_i, float(s_pool_arr[idx_i]))
            s_pl_hit = max(s_i, float(s_hit_arr[idx_i]))
            denom = k_i * (d_mid / 100.0 - r_m) + k_i * r_m
            w_i = (r_m * v_i) / max(denom, 1e-6)
            w_hit_est = min(k_i * w_i, 0.92 * v_i)
            surplus_new = r_m * max(0.0, (v_i + s_pl) - (w_hit_est + s_pl_hit))
            raw_div = 100.0 * (r_m + surplus_new / max(k_i * (w_i + s_i), 1.0))
            floored = float(np.floor(raw_div / ee.DIVIDEND_STEP + 1e-9) * ee.DIVIDEND_STEP)
            d_eff = min(max(floored, min(ee.MIN_DIVIDEND, d_i)), d_i)
            out[idx_i] = (s_i / 100.0) * d_eff * haircut_mult

    return out


# ---------------------------------------------------------------------------------------------
# 5. Proportional bankroll scaling & pre-registered v4 variant family
# ---------------------------------------------------------------------------------------------


def derive_bankroll_scaled_params(
    *,
    deposit_yen: float,
    ref_tau_yen: float = 200_000.0,
    ref_max_stake_yen: int = 10_000,
    ref_funding_quantile_yen: float = 83_429.0,
    tail_safety_factor: float = 0.83429,
) -> dict[str, Any]:
    """Scale `(tau_yen, max_stake_yen)` proportionally on JRA's `¥100` stake grid so peak intraday
    3-venue Saturday PAT cash requirement `F_d` stays within `deposit_yen` with zero starvation.

    At `ref_tau_yen = 200,000` and `ref_max_stake_yen = 10,000`, `p99(F_d) = ¥83,429` and the
    4.75-year worst-case 3-venue Saturday `max(F_d)` ratio is captured by `tail_safety_factor`
    (`0.83429`), yielding `scale_factor = 0.40` -> `(tau_yen = ¥80,000, max_stake_yen = ¥4,000)`
    for `deposit_yen = ¥40,000`.
    """
    dep = max(float(deposit_yen), 1_000.0)
    raw_scale = (dep * float(tail_safety_factor)) / max(float(ref_funding_quantile_yen), 1.0)
    scale = float(np.clip(raw_scale, 0.05, 5.0))
    tau_scaled = float(round((float(ref_tau_yen) * scale) / 5_000.0) * 5_000.0)
    tau_scaled = max(10_000.0, tau_scaled)
    cap_scaled = int(round((float(ref_max_stake_yen) * scale) / 100.0)) * 100
    cap_scaled = max(int(ds3.MIN_STAKE_YEN), cap_scaled)
    return {
        "deposit_yen": dep,
        "scale_factor": round(tau_scaled / float(ref_tau_yen), 4),
        "tau_yen": tau_scaled,
        "max_stake_yen": cap_scaled,
    }


DOMAIN_STRUCTURAL_POOL_SUBREGIME_TRIM: frozenset[tuple[str, str]] = frozenset(
    {
        ("QUINELLA", "newcomer_0start:dirt"),
        ("QUINELLA", "newcomer_0start:turf"),
        ("QUINELLA", "maiden_high_debut:turf"),
        ("BRACKET_QUINELLA", "allowance_conditions:dirt"),
        ("WIN", "open_graded:turf"),
        ("BRACKET_QUINELLA", "open_graded:turf"),
    }
)
DOMAIN_STRUCTURAL_TRIO_POOL_SUBREGIME_TRIM: frozenset[tuple[str, str]] = (
    DOMAIN_STRUCTURAL_POOL_SUBREGIME_TRIM | frozenset({("TRIO", "open_graded:turf")})
)
DOMAIN_STRUCTURAL_TRIO_POOL_ODDS_TRIM: frozenset[tuple[str, str]] = frozenset(
    {
        ("TRIO", "tr_12_30x"),
        ("TRIO", "tr_160_350x"),
    }
)


def _norm_cdf_approx(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def compute_cell_cluster_stats(
    tickets_df: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    min_bets: int = 50,
    min_meetings: int = 20,
    eb_prior_staked_yen: float = 300_000.0,
    eb_prior_roi: float = 1.03,
) -> pd.DataFrame:
    """Compute meeting-clustered realized ROI, cluster sandwich SE, Empirical-Bayes shrunk ROI,
    one-sided `UCB80`, and `prob_below_100_pct` across `group_cols` cells."""
    cols_out = [
        *group_cols,
        "n_bets",
        "n_meetings",
        "staked_yen",
        "gross_yen",
        "net_yen",
        "roi_pct",
        "se_roi_pct",
        "ci90_lo_pct",
        "ci90_hi_pct",
        "ucb80_roi_pct",
        "eb_roi_pct",
        "prob_below_100_pct",
    ]
    if tickets_df.empty or not all(c in tickets_df.columns for c in group_cols):
        return pd.DataFrame(columns=cols_out)

    work = tickets_df[
        pd.to_numeric(tickets_df["stake_yen"], errors="coerce").fillna(0.0) > 0.0
    ].copy()
    if work.empty:
        return pd.DataFrame(columns=cols_out)

    work["m_key"] = work["race_date"].astype(str).str.slice(0, 10) + ":" + work["venue"].astype(str)
    rows: list[dict[str, Any]] = []
    for key_vals, grp in work.groupby(list(group_cols), sort=True):
        n_b = int(len(grp))
        if n_b < int(min_bets):
            continue
        m_agg = grp.groupby("m_key", sort=False).agg(
            s=("stake_yen", "sum"),
            g=("gross_return_yen", "sum"),
        )
        n_m = int(len(m_agg))
        if n_m < int(min_meetings):
            continue
        s_vec = m_agg["s"].to_numpy(dtype=float)
        g_vec = m_agg["g"].to_numpy(dtype=float)
        s_tot = float(np.sum(s_vec))
        g_tot = float(np.sum(g_vec))
        if s_tot <= 0.0:
            continue
        r_hat = g_tot / s_tot
        # Delta-method cluster-robust variance of ratio R = sum(g_m) / sum(s_m)
        resid_m = g_vec - r_hat * s_vec
        dof_mult = float(n_m) / max(float(n_m - 1), 1.0)
        se_r = math.sqrt(max(dof_mult * float(np.sum(np.square(resid_m))), 1e-12)) / s_tot
        se_r = max(se_r, 0.015)

        ucb80 = r_hat + 0.84162123 * se_r
        eb_r = (g_tot + float(eb_prior_staked_yen) * float(eb_prior_roi)) / (
            s_tot + float(eb_prior_staked_yen)
        )
        z_below = (1.0 - r_hat) / se_r
        p_below = 100.0 * _norm_cdf_approx(z_below)

        key_tup = key_vals if isinstance(key_vals, tuple) else (key_vals,)
        rec: dict[str, Any] = {
            col_n: str(val) for col_n, val in zip(group_cols, key_tup, strict=True)
        }
        rec.update(
            {
                "n_bets": n_b,
                "n_meetings": n_m,
                "staked_yen": s_tot,
                "gross_yen": g_tot,
                "net_yen": g_tot - s_tot,
                "roi_pct": round(100.0 * r_hat, 2),
                "se_roi_pct": round(100.0 * se_r, 2),
                "ci90_lo_pct": round(100.0 * (r_hat - 1.64485 * se_r), 2),
                "ci90_hi_pct": round(100.0 * (r_hat + 1.64485 * se_r), 2),
                "ucb80_roi_pct": round(100.0 * ucb80, 2),
                "eb_roi_pct": round(100.0 * eb_r, 2),
                "prob_below_100_pct": round(p_below, 1),
            }
        )
        rows.append(rec)
    return pd.DataFrame(rows, columns=cols_out)


def fit_embargoed_trim_rule_oof(
    history_df: pd.DataFrame,
    *,
    target_quarter: str,
    trim_mode: str,
    embargo_days: int = ds3.DEFAULT_EMBARGO_DAYS,
) -> dict[str, Any]:
    """Derive strictly `< target_quarter` (with `embargo_days` gap) loss-avoidance cell
    exclusions for `trim_mode` (`"none"`, `"domain_structural"`, `"causal_eb_ucb100"`,
    `"causal_eb_mean98"`)."""
    mode = str(trim_mode)
    empty_rule: dict[str, Any] = {
        "pool_subregime": set(),
        "rno_band_subregime": set(),
        "pool_odds_band": set(),
        "skip_r12_dirt_maiden": False,
    }
    if mode == "none":
        return empty_rule
    if mode == "domain_structural":
        return {
            "pool_subregime": set(DOMAIN_STRUCTURAL_POOL_SUBREGIME_TRIM),
            "rno_band_subregime": set(),
            "pool_odds_band": set(),
            "skip_r12_dirt_maiden": True,
        }
    if mode == "domain_structural_trio":
        return {
            "pool_subregime": set(DOMAIN_STRUCTURAL_TRIO_POOL_SUBREGIME_TRIM),
            "rno_band_subregime": set(),
            "pool_odds_band": set(DOMAIN_STRUCTURAL_TRIO_POOL_ODDS_TRIM),
            "skip_r12_dirt_maiden": True,
        }
    if history_df.empty:
        return empty_rule

    cut_iso = ds3.embargo_cutoff_date(str(target_quarter), embargo_days=embargo_days).isoformat()
    q_col = history_df["quarter"].astype(str).to_numpy()
    rd_col = history_df["race_date"].astype(str).str.slice(0, 10).to_numpy()
    pri = history_df[(q_col < str(target_quarter)) & (rd_col <= cut_iso)]
    if pri.empty:
        return empty_rule

    ps_stats = compute_cell_cluster_stats(
        pri, group_cols=("pool", "sub_regime"), min_bets=75, min_meetings=25
    )
    rs_stats = compute_cell_cluster_stats(
        pri, group_cols=("rno_band", "sub_regime"), min_bets=100, min_meetings=30
    )
    pb_stats = compute_cell_cluster_stats(
        pri, group_cols=("pool", "v4_odds_band"), min_bets=80, min_meetings=25
    )

    if mode == "causal_eb_ucb100":
        ps_bad = {
            (str(r["pool"]), str(r["sub_regime"]))
            for _, r in ps_stats.iterrows()
            if float(r["ucb80_roi_pct"]) < 100.0
        }
        rs_bad = {
            (str(r["rno_band"]), str(r["sub_regime"]))
            for _, r in rs_stats.iterrows()
            if float(r["ucb80_roi_pct"]) < 100.0
        }
        pb_bad = {
            (str(r["pool"]), str(r["v4_odds_band"]))
            for _, r in pb_stats.iterrows()
            if float(r["ucb80_roi_pct"]) < 100.0
        }
    elif mode == "causal_eb_mean98":
        ps_bad = {
            (str(r["pool"]), str(r["sub_regime"]))
            for _, r in ps_stats.iterrows()
            if float(r["eb_roi_pct"]) < 98.5 and float(r["roi_pct"]) < 98.0
        }
        rs_bad = {
            (str(r["rno_band"]), str(r["sub_regime"]))
            for _, r in rs_stats.iterrows()
            if float(r["eb_roi_pct"]) < 98.5 and float(r["roi_pct"]) < 98.0
        }
        pb_bad = {
            (str(r["pool"]), str(r["v4_odds_band"]))
            for _, r in pb_stats.iterrows()
            if float(r["eb_roi_pct"]) < 98.5 and float(r["roi_pct"]) < 98.0
        }
    else:
        return empty_rule

    return {
        "pool_subregime": ps_bad,
        "rno_band_subregime": rs_bad,
        "pool_odds_band": pb_bad,
        "skip_r12_dirt_maiden": False,
    }


def filter_race_candidates_by_trim_rule(
    rdf: pd.DataFrame,
    rule: Mapping[str, Any] | None,
    *,
    is_r12_dirt_maiden: bool = False,
) -> pd.DataFrame:
    """Drop candidate rows belonging to causally trimmed `(pool, sub_regime)`,
    `(rno_band, sub_regime)`, or `(pool, v4_odds_band)` cells prior to `solve_race_stakes_v4`
    so capital reallocates cleanly to remaining positive-edge pools in the race."""
    if rdf.empty or not rule:
        return rdf
    if bool(rule.get("skip_r12_dirt_maiden", False)) and is_r12_dirt_maiden:
        return rdf.iloc[0:0]

    ps_bad: set[tuple[str, str]] = rule.get("pool_subregime") or set()
    rs_bad: set[tuple[str, str]] = rule.get("rno_band_subregime") or set()
    pb_bad: set[tuple[str, str]] = rule.get("pool_odds_band") or set()
    if not ps_bad and not rs_bad and not pb_bad:
        return rdf

    sub_r = str(rdf["sub_regime"].iloc[0]) if "sub_regime" in rdf.columns else ""
    rno_b = str(rdf["rno_band"].iloc[0]) if "rno_band" in rdf.columns else ""
    if rs_bad and (rno_b, sub_r) in rs_bad:
        return rdf.iloc[0:0]

    pools = rdf["pool"].astype(str).tolist()
    obands = (
        rdf["v4_odds_band"].astype(str).tolist()
        if "v4_odds_band" in rdf.columns
        else [""] * len(rdf)
    )
    keep = [
        ((p, sub_r) not in ps_bad) and ((p, ob) not in pb_bad)
        for p, ob in zip(pools, obands, strict=True)
    ]
    if all(keep):
        return rdf
    if not any(keep):
        return rdf.iloc[0:0]
    return rdf.loc[np.asarray(keep, dtype=bool)].reset_index(drop=True)


def build_full_cell_confidence_audit(tickets_df: pd.DataFrame) -> pd.DataFrame:
    """Build full development-era (`<= 2026-11-30`) statistical confidence audit across
    `(pool, sub_regime)`, `(rno_band, sub_regime)`, and `(pool, v4_odds_band)` cells to distinguish
    statistically confident `< 100%` ROI drags (`TRIM_CONFIDENT`) from low-sample noise."""
    parts: list[pd.DataFrame] = []
    for axis_name, gcols, min_b in (
        ("pool_x_sub_regime", ("pool", "sub_regime"), 50),
        ("rno_band_x_sub_regime", ("rno_band", "sub_regime"), 80),
        ("pool_x_odds_band", ("pool", "v4_odds_band"), 50),
    ):
        st = compute_cell_cluster_stats(
            tickets_df, group_cols=gcols, min_bets=min_b, min_meetings=15
        )
        if st.empty:
            continue
        st["axis"] = axis_name
        st["cell"] = st[gcols[0]].astype(str) + " x " + st[gcols[1]].astype(str)
        actions: list[str] = []
        for _, r in st.iterrows():
            roi = float(r["roi_pct"])
            ucb80 = float(r["ucb80_roi_pct"])
            eb = float(r["eb_roi_pct"])
            nb = int(r["n_bets"])
            if roi >= 100.0:
                actions.append("KEEP_PROFITABLE")
            elif ucb80 < 100.0 and nb >= 75:
                actions.append("TRIM_HIGH_CONF")
            elif eb < 98.5 and roi < 98.0 and nb >= 60:
                actions.append("TRIM_MODERATE")
            else:
                actions.append("NOISY_UNDER_100")
        st["verdict"] = actions
        parts.append(
            st[
                [
                    "axis",
                    "cell",
                    "n_bets",
                    "n_meetings",
                    "staked_yen",
                    "net_yen",
                    "roi_pct",
                    "se_roi_pct",
                    "ci90_lo_pct",
                    "ci90_hi_pct",
                    "ucb80_roi_pct",
                    "eb_roi_pct",
                    "prob_below_100_pct",
                    "verdict",
                ]
            ]
        )
    if not parts:
        return pd.DataFrame()
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["axis", "roi_pct"], ascending=[True, True])
        .reset_index(drop=True)
    )


def build_v4_variants() -> tuple[V4VariantSpec, ...]:
    """Pre-registered `japan-wide-trio-v4` variant grid (`22` policies):
    - Standalone upgraded pools (`2`): `only_wide`, `only_trio_v2`
    - Full-scale `tau=200k, cap=10k` untrimmed (`7`) + causal fat-trimmed (`4`)
    - Tomorrow's `¥40,000` deposit `tau=80k, cap=4k` untrimmed (`5`) + causal fat-trimmed (`4`).
    """
    return (
        # Standalone upgraded pools (for direct standalone ROI & odds-band tables)
        V4VariantSpec(
            "only_wide:keb:tau200k",
            (WIDE_POOL,),
            200_000.0,
            10_000,
            max_win_dutch=0,
            max_waku_dutch=0,
            max_place_dutch=0,
            max_quinella_dutch=0,
            max_wide_wheel=2,
            max_trio_wheel=0,
        ),
        V4VariantSpec(
            "only_trio_v2:keb:tau200k",
            (TRIO_POOL,),
            200_000.0,
            10_000,
            max_win_dutch=0,
            max_waku_dutch=0,
            max_place_dutch=0,
            max_quinella_dutch=0,
            max_wide_wheel=0,
            max_trio_wheel=3,
        ),
        # Full-scale tau=200k, max_stake=10,000 untrimmed portfolio comparison
        V4VariantSpec("4p:w2b2:keb:tau200k", CORE_4_POOLS, 200_000.0, 10_000),
        V4VariantSpec(
            "4p_skip_r12_dmdn:keb:tau200k",
            CORE_4_POOLS,
            200_000.0,
            10_000,
            skip_early_dirt_maiden=True,
        ),
        V4VariantSpec(
            "5p_wide_w1:keb:tau200k",
            FIVE_POOLS_WIDE,
            200_000.0,
            10_000,
            max_wide_wheel=1,
            max_tickets=7,
        ),
        V4VariantSpec(
            "5p_wide_w2:keb:tau200k",
            FIVE_POOLS_WIDE,
            200_000.0,
            10_000,
            max_wide_wheel=2,
            max_tickets=7,
        ),
        V4VariantSpec(
            "5p_trio_v2_t2:keb:tau200k",
            FIVE_POOLS_TRIO,
            200_000.0,
            10_000,
            max_trio_wheel=2,
            max_tickets=7,
        ),
        V4VariantSpec(
            "5p_trio_v2_t4:keb:tau200k",
            FIVE_POOLS_TRIO,
            200_000.0,
            10_000,
            max_trio_wheel=4,
            max_tickets=8,
        ),
        V4VariantSpec(
            "6p_wide_trio_v2:keb:tau200k",
            SIX_POOLS_WIDE_TRIO,
            200_000.0,
            10_000,
            max_wide_wheel=2,
            max_trio_wheel=3,
            max_tickets=8,
        ),
        # Full-scale tau=200k causal fat-trimmed portfolios
        V4VariantSpec(
            "4p:trim_domain:keb:tau200k",
            CORE_4_POOLS,
            200_000.0,
            10_000,
            trim_mode="domain_structural",
        ),
        V4VariantSpec(
            "4p:trim_ucb100:keb:tau200k",
            CORE_4_POOLS,
            200_000.0,
            10_000,
            trim_mode="causal_eb_ucb100",
        ),
        V4VariantSpec(
            "4p:trim_eb98:keb:tau200k",
            CORE_4_POOLS,
            200_000.0,
            10_000,
            trim_mode="causal_eb_mean98",
        ),
        V4VariantSpec(
            "6p_wide_trio_v2:trim_ucb100:keb:tau200k",
            SIX_POOLS_WIDE_TRIO,
            200_000.0,
            10_000,
            max_wide_wheel=2,
            max_trio_wheel=3,
            max_tickets=8,
            trim_mode="causal_eb_ucb100",
        ),
        # Tomorrow's ¥40,000 Saturday PAT deposit scale (tau=80,000, max_stake=4,000) untrimmed
        V4VariantSpec("4p:w2b2:keb:tau80k_cap4k", CORE_4_POOLS, 80_000.0, 4_000),
        V4VariantSpec(
            "5p_wide_w2:keb:tau80k_cap4k",
            FIVE_POOLS_WIDE,
            80_000.0,
            4_000,
            max_wide_wheel=2,
            max_tickets=7,
        ),
        V4VariantSpec(
            "5p_trio_v2_t2:keb:tau80k_cap4k",
            FIVE_POOLS_TRIO,
            80_000.0,
            4_000,
            max_trio_wheel=2,
            max_tickets=7,
        ),
        V4VariantSpec(
            "5p_trio_v2_t4:keb:tau80k_cap4k",
            FIVE_POOLS_TRIO,
            80_000.0,
            4_000,
            max_trio_wheel=4,
            max_tickets=8,
        ),
        V4VariantSpec(
            "6p_wide_trio_v2:keb:tau80k_cap4k",
            SIX_POOLS_WIDE_TRIO,
            80_000.0,
            4_000,
            max_wide_wheel=2,
            max_trio_wheel=3,
            max_tickets=8,
        ),
        # Tomorrow's ¥40,000 Saturday PAT deposit scale causal fat-trimmed portfolios
        V4VariantSpec(
            "4p:trim_domain:keb:tau80k_cap4k",
            CORE_4_POOLS,
            80_000.0,
            4_000,
            trim_mode="domain_structural",
        ),
        V4VariantSpec(
            "4p:trim_ucb100:keb:tau80k_cap4k",
            CORE_4_POOLS,
            80_000.0,
            4_000,
            trim_mode="causal_eb_ucb100",
        ),
        V4VariantSpec(
            "4p:trim_eb98:keb:tau80k_cap4k",
            CORE_4_POOLS,
            80_000.0,
            4_000,
            trim_mode="causal_eb_mean98",
        ),
        V4VariantSpec(
            "6p_wide_trio_v2:trim_ucb100:keb:tau80k_cap4k",
            SIX_POOLS_WIDE_TRIO,
            80_000.0,
            4_000,
            max_wide_wheel=2,
            max_trio_wheel=3,
            max_tickets=8,
            trim_mode="causal_eb_ucb100",
        ),
    )


def build_v4_spec(
    *,
    quarters: Sequence[str],
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
) -> dict[str, Any]:
    qs = sorted(set(str(q) for q in quarters))
    variants = build_v4_variants()
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3"],
        "primary_decision": "T-3",
        "pools": list(SIX_POOLS_WIDE_TRIO),
        "quarters": qs,
        "scored_quarters": qs,
        "min_stake_yen": ds3.MIN_STAKE_YEN,
        "stake_step_yen": ds3.STAKE_STEP_YEN,
        "embargo_days": ds3.DEFAULT_EMBARGO_DAYS,
        "rho_race": ds3.DEFAULT_RHO_RACE,
        "variants": [v.name for v in variants],
        "variant_count": len(variants),
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "stepm_fwer": ds3.STEPM_FWER,
        "block_size": ds3.BLOCK_SIZE,
        "upstream_ref": dict(upstream_ref),
    }
