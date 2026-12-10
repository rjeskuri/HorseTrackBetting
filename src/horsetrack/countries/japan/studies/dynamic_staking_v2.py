"""Dynamic concave-impact covariance staking v2 with 2x Bracket wheeling and ¥10k vs ¥20k caps
(#1371, epic #1185).

Locked 4-pool candidate universe (owner decision 2026-12-10):
- `WIN` (80.0% base payout rate, Pass 1 `T-3`, up to `max_win_dutch = 2` overlays)
- `BRACKET_QUINELLA` (枠連, 77.5% base payout rate, Pass 1 `T-3`, up to `max_waku_dutch in {1, 2}`)
- `PLACE` (80.0% base payout rate, Pass 2 `BET`, `K_r` co-placer surplus-sharing impact)
- `QUINELLA` (馬連, 77.5% base payout rate, Pass 2 `BET`)
(`WIDE`, `TRIO`, and `FORECAST` are strictly excluded and fail closed.)

Key upgrades over `#1365` (`dynamic_staking.py`):
1. Unified `R_lcb = ev_meta_post - kappa_lcb * se_meta_est > 1.0` & `conf_dml > 0` gating
   consuming `#1370`'s continuous 2D `(EV_raw, odds_band)` + fine-regime Empirical-Bayes posterior
   `(ev_meta_post, se_meta_est)` directly — eliminating `#1365`'s `ev_cal >= 1.03` step-PAV
   pre-cliff and separate 10-cell binary veto so low-variance `< 6x` `WIN` overlays with
   `1.0 < R_lcb < 1.03` receive real stakes (`>= ¥100`).
2. `2x BRACKET_QUINELLA` wheeling & `2x WIN` dutching under joint same-pool own-stake dilution
   `S_pool = sum_{j in pool} s_j` at each race's exact `payout_rate_race` (`takeout.race_takeout`),
   plus exact intra-race payoff covariance `Sigma_race` and shared-anchor epistemic covariance
   `Omega_ep` (so overlapping brackets `(1,2)` & `(1,3)` carry positive shared-anchor epistemic
   covariance while disjoint brackets `(1,2)` & `(3,4)` enjoy full diversification).
3. Configurable `¥100`-anchored integer stake grid supporting both `max_stake_yen = 10_000` and
   `20_000` (`MIN_STAKE_YEN = 100`, `STAKE_STEP_YEN = 100`, `MAX_STAKE_CAPS_YEN`).
4. Frozen 12-variant family evaluated with exact 4-pool `payout_rate_race` + multi-ticket `S_pool`
   settlement (`settle_dynamic_tickets_v2`), D7 meeting bootstrap, 3-venue Saturday race-day
   outlay/drawdown profile, and joint Hansen SPA / Romano-Wolf StepM (`FWER = 0.05`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval import snooping
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1371
FAMILY_ID = "japan-dynamic-staking-v2"
HYPOTHESIS_ID = "E1371"

MIN_STAKE_YEN = 100
STAKE_STEP_YEN = 100
MAX_STAKE_CAPS_YEN = (10_000, 20_000)
MAX_STAKE_YEN = 20_000
FLAT_COMP_STAKE_YEN = 1_000

LOCKED_POOLS = lft.LOCKED_POOLS
MULTIPOOL = lft.MULTIPOOL
T3_PASS_POOLS = lft.T3_PASS_POOLS
BET_PASS_POOLS = lft.BET_PASS_POOLS

POLICY_FLAT_1000 = "flat_1000"
POLICY_CONCAVE_KELLY_MODERATE = "concave_kelly_moderate"
POLICY_CONCAVE_KELLY_AGGRESSIVE = "concave_kelly_aggressive"
POLICIES = (
    POLICY_FLAT_1000,
    POLICY_CONCAVE_KELLY_MODERATE,
    POLICY_CONCAVE_KELLY_AGGRESSIVE,
)

DEFAULT_KAPPA_LCBS = (0.0, 0.5)
DEFAULT_MAX_TICKETS = 6
DEFAULT_MAX_WIN_DUTCH = 2
DEFAULT_MAX_WAKU_DUTCH = 2
MODERATE_RISK_SCALE_YEN = 120_000.0
AGGRESSIVE_RISK_SCALE_YEN = 300_000.0

BLOCK_SIZE = 5
STEPM_FWER = 0.05
_HALF_DIV_STEP = 0.5 * ee.DIVIDEND_STEP
_SWEEP_MAX = 16


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class VariantSpec:
    name: str
    policy: str
    max_stake_yen: int
    max_win_dutch: int
    max_waku_dutch: int
    kappa_lcb: float


@dataclass(frozen=True)
class DynamicStakingV2Result:
    returns: pd.DataFrame
    race_day_profile: pd.DataFrame
    pool_band_profile: pd.DataFrame
    subregime_allocation: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


def variant_name(
    policy: str,
    *,
    max_stake_yen: int = 10_000,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    max_waku_dutch: int = DEFAULT_MAX_WAKU_DUTCH,
    kappa_lcb: float = 0.0,
) -> str:
    if policy == POLICY_FLAT_1000:
        return f"{policy}:w{int(max_win_dutch)}b{int(max_waku_dutch)}:k{float(kappa_lcb):.1f}"
    return (
        f"{policy}:cap{int(max_stake_yen)}"
        f":w{int(max_win_dutch)}b{int(max_waku_dutch)}:k{float(kappa_lcb):.1f}"
    )


def all_variant_specs() -> list[VariantSpec]:
    """Return the exact frozen 12-variant #1371 family:
    - 2 D19 flat comparators: `flat_1000:w2b2:k{0.0,0.5}`
    - 4 moderate concave-Kelly rules: `concave_kelly_moderate:cap{10000,20000}:w2b2:k{0.0,0.5}`
    - 4 aggressive concave-Kelly rules: `concave_kelly_aggressive:cap{10000,20000}:w2b2:k{0.0,0.5}`
    - 2 1x-WAKU ablation rules: `concave_kelly_aggressive:cap{10000,20000}:w2b1:k0.0`.
    """
    specs: list[VariantSpec] = []
    for kap in (0.0, 0.5):
        specs.append(
            VariantSpec(
                name=variant_name(
                    POLICY_FLAT_1000,
                    max_stake_yen=10_000,
                    max_win_dutch=2,
                    max_waku_dutch=2,
                    kappa_lcb=kap,
                ),
                policy=POLICY_FLAT_1000,
                max_stake_yen=10_000,
                max_win_dutch=2,
                max_waku_dutch=2,
                kappa_lcb=kap,
            )
        )
    for pol in (POLICY_CONCAVE_KELLY_MODERATE, POLICY_CONCAVE_KELLY_AGGRESSIVE):
        for cap in MAX_STAKE_CAPS_YEN:
            for kap in (0.0, 0.5):
                specs.append(
                    VariantSpec(
                        name=variant_name(
                            pol, max_stake_yen=cap, max_win_dutch=2, max_waku_dutch=2, kappa_lcb=kap
                        ),
                        policy=pol,
                        max_stake_yen=int(cap),
                        max_win_dutch=2,
                        max_waku_dutch=2,
                        kappa_lcb=kap,
                    )
                )
    for cap in MAX_STAKE_CAPS_YEN:
        specs.append(
            VariantSpec(
                name=variant_name(
                    POLICY_CONCAVE_KELLY_AGGRESSIVE,
                    max_stake_yen=cap,
                    max_win_dutch=2,
                    max_waku_dutch=1,
                    kappa_lcb=0.0,
                ),
                policy=POLICY_CONCAVE_KELLY_AGGRESSIVE,
                max_stake_yen=int(cap),
                max_win_dutch=2,
                max_waku_dutch=1,
                kappa_lcb=0.0,
            )
        )
    return specs


def _validate_stake_grid(
    stakes: np.ndarray,
    *,
    max_stake_yen: int = MAX_STAKE_YEN,
    enforce_max: bool = True,
) -> None:
    bad_fin = ~np.isfinite(stakes) | (stakes < 0.0)
    if bad_fin.any():
        raise ValueError(f"stake_yen must be finite and >= 0; got {stakes[bad_fin][:5]}")
    pos = stakes > 0.0
    if not pos.any():
        return
    s_pos = stakes[pos]
    rem = np.abs(s_pos - np.round(s_pos / STAKE_STEP_YEN) * STAKE_STEP_YEN)
    if (rem > 1e-6).any() or (s_pos < float(MIN_STAKE_YEN) - 1e-6).any():
        raise ValueError(
            f"positive stake_yen must be integer multiples of ¥{STAKE_STEP_YEN} >= ¥{MIN_STAKE_YEN}"
        )
    if enforce_max and (s_pos > float(max_stake_yen) + 1e-6).any():
        raise ValueError(
            f"stake_yen exceeds max ¥{int(max_stake_yen)}: max={float(s_pos.max()):.1f}"
        )


def _extract_payout_rates(df: pd.DataFrame, pools: np.ndarray) -> np.ndarray:
    """Resolve exact per-row `payout_rate_race` with fallback to `lft.POOL_RATES[pool]`."""
    base = np.array([float(lft.POOL_RATES[str(p)]) for p in pools], dtype=float)
    if "payout_rate_race" not in df.columns:
        return base
    raw = pd.to_numeric(df["payout_rate_race"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(raw) & (raw > 0.0) & (raw <= 1.0), raw, base)


def settle_dynamic_tickets_v2(
    tickets: pd.DataFrame,
    *,
    stake_yen: float | None = None,
    max_stake_yen: int = MAX_STAKE_YEN,
    single_ticket_prior: bool = False,
    enforce_max_stake: bool = True,
) -> np.ndarray:
    """Settle variable-stake (`¥100` to `max_stake_yen`, up to `¥20,000`) tickets at real JRA-VAN
    dividends with exact per-race `payout_rate_race` (supporting JRA takeout-boost races) and
    multi-ticket same-pool `S_pool = sum_{j in pool} s_j` own-stake dilution across all 4 locked
    pools (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`).

    - Refunds (`~starter | refunded`) return exact `stake_yen` and do NOT inflate active `S_pool`.
    - Single-winner pools (`WIN`, `BRACKET_QUINELLA`, `QUINELLA`): delegates to
      `ee.adjust_realized_dividend` per `(pool, stake_yen, payout_rate_race)` group using `S_pool`
      and unbiased pre-floor midpoint `div + ¥5` capped at historical `div`.
    - Co-placer `PLACE` (`K_r` co-placers sharing surplus): applies exact JRA `K_r` surplus-sharing
      dilution using exact `payout_rate_race`, total active `S_place`, and winning `S_place_hit`,
      floored to `¥10` steps with `¥110` Plus-10 minimum and capped at historical `div`.
    """
    if tickets.empty:
        return np.zeros(0, dtype=float)
    lft.validate_locked_pools(tickets)

    if stake_yen is not None:
        stakes = np.full(len(tickets), float(stake_yen), dtype=float)
    elif "stake_yen" in tickets.columns:
        stakes = pd.to_numeric(tickets["stake_yen"], errors="coerce").to_numpy(dtype=float)
    else:
        raise ValueError("tickets must carry 'stake_yen' when stake_yen is not passed")

    _validate_stake_grid(stakes, max_stake_yen=int(max_stake_yen), enforce_max=enforce_max_stake)
    out = np.zeros(len(tickets), dtype=float)
    pos_mask = stakes > 0.0
    if not pos_mask.any():
        return out

    starter = tickets["starter"].to_numpy(dtype=bool)
    refunded = (
        tickets["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in tickets.columns
        else np.zeros(len(tickets), dtype=bool)
    )
    is_ref = (~starter) | refunded
    ref_pos = pos_mask & is_ref
    out[ref_pos] = stakes[ref_pos]

    active_mask = pos_mask & (~is_ref)
    if not active_mask.any():
        return out

    rids_all = tickets["race_id"].astype(str).to_numpy()
    pools_all = tickets["pool"].astype(str).to_numpy()
    hits_all = tickets["hit"].to_numpy(dtype=bool)

    pool_stake_tot: dict[tuple[str, str], float] = {}
    place_hit_tot: dict[str, float] = {}
    if not single_ticket_prior:
        for idx_a in np.flatnonzero(active_mask):
            key_rp = (str(rids_all[idx_a]), str(pools_all[idx_a]))
            s_a = float(stakes[idx_a])
            pool_stake_tot[key_rp] = pool_stake_tot.get(key_rp, 0.0) + s_a
            if key_rp[1] == "PLACE" and hits_all[idx_a]:
                place_hit_tot[key_rp[0]] = place_hit_tot.get(key_rp[0], 0.0) + s_a

    active_hit = active_mask & hits_all
    if not active_hit.any():
        return out

    hit_idx = np.flatnonzero(active_hit)
    div = pd.to_numeric(tickets["dividend"], errors="coerce").to_numpy(dtype=float)[hit_idx]
    bad_d = (~np.isfinite(div)) | (div <= 0.0)
    if bad_d.any():
        raise ValueError(f"{int(bad_d.sum())} backed winning ticket(s) without positive dividend")

    p_yen = (
        pd.to_numeric(tickets["pool_yen"], errors="coerce").to_numpy(dtype=float)[hit_idx]
        if "pool_yen" in tickets.columns
        else np.full(len(hit_idx), np.nan, dtype=float)
    )
    for fb_col in ("v_hat_pool", "v_hat"):
        if fb_col in tickets.columns:
            vh = pd.to_numeric(tickets[fb_col], errors="coerce").to_numpy(dtype=float)[hit_idx]
            p_yen = np.where(np.isfinite(p_yen) & (p_yen > 0.0), p_yen, vh)
    bad_p = (~np.isfinite(p_yen)) | (p_yen <= 0.0)
    if bad_p.any():
        raise ValueError(
            f"{int(bad_p.sum())} winning ticket(s) lack positive pool_yen / v_hat_pool"
        )

    s_hit = stakes[hit_idx]
    pools_hit = pools_all[hit_idx]
    rids_hit = rids_all[hit_idx]
    rates_hit = _extract_payout_rates(tickets.iloc[hit_idx], pools_hit)
    k_places_hit = (
        np.maximum(
            1,
            pd.to_numeric(tickets["k_places"], errors="coerce")
            .fillna(3)
            .to_numpy(dtype=int)[hit_idx],
        )
        if "k_places" in tickets.columns
        else np.full(len(hit_idx), 3, dtype=int)
    )

    if single_ticket_prior:
        s_pool_hit = s_hit.copy()
        s_place_win = s_hit.copy()
    else:
        s_pool_hit = np.array(
            [
                max(float(s_i), pool_stake_tot.get((str(r_i), str(p_i)), float(s_i)))
                for r_i, p_i, s_i in zip(rids_hit, pools_hit, s_hit, strict=True)
            ],
            dtype=float,
        )
        s_place_win = np.array(
            [
                max(float(s_i), place_hit_tot.get(str(r_i), float(s_i)))
                for r_i, s_i in zip(rids_hit, s_hit, strict=True)
            ],
            dtype=float,
        )

    div_adj = div.copy()
    # 1. Single-winner pools with exact per-race payout_rate_race & joint S_pool
    for pool_sw in ("WIN", "BRACKET_QUINELLA", "QUINELLA"):
        m_sw = pools_hit == pool_sw
        if not m_sw.any():
            continue
        sw_positions = np.flatnonzero(m_sw)
        r_round = np.round(rates_hit[sw_positions], 6)
        s_sub = s_hit[sw_positions]
        pairs_sr = sorted({(float(sv), float(rv)) for sv, rv in zip(s_sub, r_round, strict=True)})
        for s_u, r_u in pairs_sr:
            sub_pos = sw_positions[(s_sub == s_u) & (r_round == r_u)]
            n_comb_eff = np.maximum(1.0, s_pool_hit[sub_pos] / s_u)
            adj_sub = ee.adjust_realized_dividend(
                div[sub_pos] + _HALF_DIV_STEP,
                p_yen[sub_pos],
                stake=s_u,
                n_combinations=n_comb_eff,
                payout_rate=r_u,
            )
            div_adj[sub_pos] = np.minimum(adj_sub, div[sub_pos])

    # 2. Co-placer PLACE pool with exact per-race payout_rate_race & K_r surplus-sharing
    m_pl = pools_hit == "PLACE"
    if m_pl.any():
        pl_pos = np.flatnonzero(m_pl)
        r_pl = rates_hit[pl_pos]
        d_orig = div[pl_pos]
        d_mid = d_orig + _HALF_DIV_STEP
        k_arr = k_places_hit[pl_pos].astype(float)
        v_pl = p_yen[pl_pos]
        s_pl = s_hit[pl_pos]
        o_mid = np.maximum(d_mid / 100.0, 1.1)
        w_pl = (r_pl / k_arr) * v_pl / o_mid
        new_surplus = (o_mid - 1.0) * w_pl + (
            r_pl * s_pool_hit[pl_pos] - s_place_win[pl_pos]
        ) / k_arr
        raw_div_pl = 100.0 * (1.0 + np.maximum(new_surplus, 0.0) / (w_pl + s_pl))
        floored_pl = np.floor(raw_div_pl / ee.DIVIDEND_STEP + 1e-9) * ee.DIVIDEND_STEP
        div_adj[pl_pos] = np.minimum(
            np.maximum(floored_pl, np.minimum(ee.MIN_DIVIDEND, d_orig)),
            d_orig,
        )

    out[hit_idx] = div_adj * (s_hit / 100.0)
    return out


def _fallback_ticket_covariance(tickets: pd.DataFrame) -> np.ndarray:
    """Conservative PSD payoff covariance fallback when a race ordering card is absent."""
    sd_arr = tickets["sd_ticket"].to_numpy(dtype=float)
    pools = tickets["pool"].astype(str).to_numpy()
    m = len(sd_arr)
    if m == 0:
        return np.zeros((0, 0), dtype=float)
    corr = np.full((m, m), 0.50, dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            if pools[i] == "WIN" and pools[j] == "WIN":
                corr[i, j] = corr[j, i] = -0.15
            elif pools[i] == "BRACKET_QUINELLA" and pools[j] == "BRACKET_QUINELLA":
                corr[i, j] = corr[j, i] = -0.10
    np.fill_diagonal(corr, 1.0)
    vals, vecs = np.linalg.eigh(corr)
    if float(vals.min()) < 1e-6:
        corr = (vecs * np.maximum(vals, 1e-6)) @ vecs.T
        d_inv = 1.0 / np.sqrt(np.maximum(np.diag(corr), 1e-12))
        corr = corr * np.outer(d_inv, d_inv)
        np.fill_diagonal(corr, 1.0)
    return corr * np.outer(sd_arr, sd_arr)


def _ticket_anchor_tokens(pool: str, ticket_key: str, horse_ids: str) -> frozenset[str]:
    """Extract normalized anchor entities for shared-anchor epistemic covariance.

    - `BRACKET_QUINELLA`: its bracket pair `{B:<b1>, B:<b2>}` so `(1,2)` and `(1,3)` share
      bracket `1` (`cosine = 0.5`) while disjoint `(1,2)` and `(3,4)` have `0.0` overlap.
    - `QUINELLA`, `WIN`, `PLACE`: runner IDs `{H:<id>}` (falling back to `ticket_key`).
    """
    p = str(pool)
    tk = str(ticket_key).strip()
    h_raw = str(horse_ids).strip() if horse_ids is not None else ""
    if p == "BRACKET_QUINELLA":
        parts = [x.strip() for x in tk.split(",") if x.strip()]
        if parts:
            return frozenset(f"B:{x}" for x in parts)
        return frozenset({f"B:{tk}"})
    if h_raw and h_raw.lower() != "nan":
        hs = [h.strip() for h in h_raw.split("|") if h.strip()]
        if hs:
            return frozenset(f"H:{h}" for h in hs)
    if p == "QUINELLA":
        parts = [x.strip() for x in tk.split(",") if x.strip()]
        if parts:
            return frozenset(f"Q:{x}" for x in parts)
    return frozenset({f"H:{tk}"})


def _shared_anchor_epistemic_cov(
    tickets: pd.DataFrame,
    se_full: np.ndarray,
) -> np.ndarray:
    """Build PSD shared-anchor epistemic covariance `Omega_ep = (se se^T) * (V V^T)` where each
    ticket `i` has unit-norm exposure `v_{i,a} = 1 / sqrt(|A_i|)` over its anchor set `A_i`.

    Guarantees `Omega_ep` is PSD for any ticket set, with exact diagonal `se_i^2`, off-diagonal
    `+0.5 * se_i * se_j` for overlapping bracket pairs `(1,2)` & `(1,3)`, and `0.0` for disjoint
    bracket pairs `(1,2)` & `(3,4)`.
    """
    m = len(se_full)
    if m == 0:
        return np.zeros((0, 0), dtype=float)
    pools = tickets["pool"].astype(str).to_numpy()
    keys = tickets["ticket_key"].astype(str).to_numpy()
    hids = (
        tickets["horse_ids"].fillna("").astype(str).to_numpy()
        if "horse_ids" in tickets.columns
        else np.full(m, "", dtype=object)
    )
    anchor_sets = [_ticket_anchor_tokens(pools[i], keys[i], hids[i]) for i in range(m)]
    vocab: dict[str, int] = {}
    for aset in anchor_sets:
        for tok in aset:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    v_mat = np.zeros((m, max(len(vocab), 1)), dtype=float)
    for i, aset in enumerate(anchor_sets):
        if not aset:
            continue
        w_tok = 1.0 / np.sqrt(float(len(aset)))
        for tok in aset:
            v_mat[i, vocab[tok]] = w_tok
    corr_ep = v_mat @ v_mat.T
    np.fill_diagonal(corr_ep, 1.0)
    return corr_ep * np.outer(se_full, se_full)


def _extract_se(df: pd.DataFrame) -> np.ndarray:
    m = len(df)
    if "se_meta_est" in df.columns:
        se = pd.to_numeric(df["se_meta_est"], errors="coerce").fillna(0.04).to_numpy(dtype=float)
    elif "se_est" in df.columns:
        se = pd.to_numeric(df["se_est"], errors="coerce").fillna(0.04).to_numpy(dtype=float)
    else:
        se = np.full(m, 0.04, dtype=float)
    return np.where(np.isfinite(se) & (se >= 0.0), se, 0.04)


def _extract_ev_and_se(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "ev_meta_post" in df.columns:
        ev = pd.to_numeric(df["ev_meta_post"], errors="coerce").to_numpy(dtype=float)
    elif "ev_post" in df.columns:
        ev = pd.to_numeric(df["ev_post"], errors="coerce").to_numpy(dtype=float)
    else:
        ev = pd.to_numeric(df["ev_cal"], errors="coerce").to_numpy(dtype=float)
    return ev, _extract_se(df)


def solve_race_stakes_v2(
    cands: pd.DataFrame,
    *,
    prior_tickets: pd.DataFrame | None = None,
    ord_card: cp.RaceOrderingCard | None = None,
    precomputed_cov: np.ndarray | None = None,
    policy: str = POLICY_CONCAVE_KELLY_MODERATE,
    kappa_lcb: float = 0.0,
    max_stake_yen: int = MAX_STAKE_YEN,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    max_waku_dutch: int = DEFAULT_MAX_WAKU_DUTCH,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
) -> np.ndarray:
    """Solve on-the-fly integer stakes `s in {0, 100, ..., max_stake_yen}^m` for one race pass
    (`T-3` or `BET`), holding any committed `prior_tickets` (`s_{T-3}`) strictly fixed.

    - Unified LCB gate: `R_lcb = ev_meta_post - kappa_lcb * se_meta_est > 1.0`, `conf_dml > 0`,
      non-jump, non-floor (no `1.03` step-PAV pre-cliff, no binary cell veto).
    - Per-pool candidate caps: up to `max_win_dutch` on `WIN`, `max_waku_dutch` on
      `BRACKET_QUINELLA`, `1` on `PLACE`, `1` on `QUINELLA`.
    - Exact joint same-pool dilution `S_pool = sum_{j in pool} s_j` at per-race
      `payout_rate_race` inside the objective, plus `Omega = Sigma_race + Omega_ep`
      (top-3 Plackett-Luce outcome covariance + shared-anchor epistemic covariance).
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown staking policy: {policy!r}")
    cap_int = int(max_stake_yen)
    if cap_int < MIN_STAKE_YEN or cap_int % STAKE_STEP_YEN != 0:
        raise ValueError(
            f"max_stake_yen must be a multiple of ¥{STAKE_STEP_YEN} >= ¥{MIN_STAKE_YEN}, "
            f"got {max_stake_yen}"
        )
    m = len(cands)
    if m == 0:
        return np.zeros(0, dtype=int)
    lft.validate_locked_pools(cands)
    if prior_tickets is not None and not prior_tickets.empty:
        lft.validate_locked_pools(prior_tickets)

    has_ev_col = any(col in cands.columns for col in ("ev_meta_post", "ev_post", "ev_cal"))
    if has_ev_col:
        ev_base, se_arr = _extract_ev_and_se(cands)
        r_lcb = ev_base - float(kappa_lcb) * se_arr
    elif "r_lcb" in cands.columns:
        r_lcb = pd.to_numeric(cands["r_lcb"], errors="coerce").to_numpy(dtype=float)
        se_arr = _extract_se(cands)
    else:
        ev_base, se_arr = _extract_ev_and_se(cands)
        r_lcb = ev_base - float(kappa_lcb) * se_arr

    dml_arr = (
        pd.to_numeric(cands["conf_dml"], errors="coerce").to_numpy(dtype=float)
        if "conf_dml" in cands.columns
        else np.ones(m, dtype=float)
    )
    sd_arr = pd.to_numeric(cands["sd_ticket"], errors="coerce").to_numpy(dtype=float)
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

    eligible = (
        not_j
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

    # Enforce per-pool caps (`max_win_dutch`, `max_waku_dutch`, 1 PLACE, 1 QUINELLA)
    # ranked by decision-time LCB Sharpe `(r_lcb - 1) / sd_ticket`.
    pool_caps = {
        "WIN": max(0, int(max_win_dutch)),
        "BRACKET_QUINELLA": max(0, int(max_waku_dutch)),
        "PLACE": 1,
        "QUINELLA": 1,
    }
    used_by_pool: dict[str, int] = {p: 0 for p in LOCKED_POOLS}
    if prior_active is not None and n_p > 0:
        for p_pr in prior_active["pool"].astype(str):
            used_by_pool[p_pr] = used_by_pool.get(p_pr, 0) + 1

    pools_all = cands["pool"].astype(str).to_numpy()
    keys_all = cands["ticket_key"].astype(str).to_numpy()
    elig_idx = np.flatnonzero(eligible)
    sort_keys = sorted(
        elig_idx.tolist(),
        key=lambda i: (
            -((r_lcb[i] - 1.0) / sd_arr[i]),
            -r_lcb[i],
            str(pools_all[i]),
            str(keys_all[i]),
        ),
    )
    kept_idx: list[int] = []
    seen_pk: set[tuple[str, str]] = set()
    for i in sort_keys:
        if len(kept_idx) >= rem_slots:
            break
        p_i = str(pools_all[i])
        pk = (p_i, str(keys_all[i]))
        if pk in seen_pk:
            continue
        if used_by_pool.get(p_i, 0) >= pool_caps.get(p_i, 1):
            continue
        used_by_pool[p_i] = used_by_pool.get(p_i, 0) + 1
        seen_pk.add(pk)
        kept_idx.append(i)

    if not kept_idx:
        return np.zeros(m, dtype=int)

    active_cand_idx = np.asarray(kept_idx, dtype=int)
    m_act = len(active_cand_idx)
    act_df = cands.iloc[active_cand_idx].reset_index(drop=True)

    # Effective decision-time crowd backing w_i using exact per-race payout_rate_race
    pools_act = act_df["pool"].astype(str).to_numpy()
    v_hat_act = np.maximum(
        100_000.0,
        pd.to_numeric(act_df["v_hat_pool"], errors="coerce")
        .fillna(50_000_000.0)
        .to_numpy(dtype=float)
        if "v_hat_pool" in act_df.columns
        else np.full(m_act, 50_000_000.0, dtype=float),
    )
    odds_act = np.maximum(
        1.1,
        pd.to_numeric(act_df["odds_eff_d"], errors="coerce").fillna(4.0).to_numpy(dtype=float)
        if "odds_eff_d" in act_df.columns
        else np.full(m_act, 4.0, dtype=float),
    )
    rates_act = _extract_payout_rates(act_df, pools_act)
    if "k_places" in act_df.columns:
        k_pl_act = np.maximum(
            1,
            pd.to_numeric(act_df["k_places"], errors="coerce").fillna(3).to_numpy(dtype=int),
        )
    elif ord_card is not None and ord_card.k_places >= 1:
        k_pl_act = np.full(m_act, int(ord_card.k_places), dtype=int)
    else:
        k_pl_act = np.full(m_act, 3, dtype=int)

    w_act = np.empty(m_act, dtype=float)
    for idx_k in range(m_act):
        p_k = str(pools_act[idx_k])
        div_k = float(k_pl_act[idx_k]) if p_k == "PLACE" else 1.0
        w_act[idx_k] = (rates_act[idx_k] / div_k) * v_hat_act[idx_k] / odds_act[idx_k]

    r_act = r_lcb[active_cand_idx]
    se_act = se_arr[active_cand_idx]

    # Build joint total return covariance Omega = Sigma_race + Omega_ep over [prior; active_cands]
    cov_cols = [c for c in ("pool", "ticket_key", "sd_ticket", "horse_ids") if c in act_df.columns]
    act_sub = act_df[cov_cols].copy()
    if prior_active is not None and n_p > 0:
        p_cols = [
            c for c in ("pool", "ticket_key", "sd_ticket", "horse_ids") if c in prior_active.columns
        ]
        combined_t = pd.concat([prior_active[p_cols], act_sub], ignore_index=True)
    else:
        combined_t = act_sub

    if precomputed_cov is not None:
        prior_keep = (
            np.flatnonzero(
                pd.to_numeric(prior_tickets["stake_yen"], errors="coerce").to_numpy(float) > 0.0
            )
            if prior_tickets is not None and not prior_tickets.empty
            else np.empty(0, dtype=int)
        )
        n_p_raw = 0 if prior_tickets is None else len(prior_tickets)
        sel_full = np.concatenate([prior_keep, n_p_raw + active_cand_idx])
        cov = precomputed_cov[np.ix_(sel_full, sel_full)].copy()
    else:
        if ord_card is not None:
            cov, _ = cp.ticket_covariance_race(
                combined_t[["pool", "ticket_key", "sd_ticket"]],
                u=ord_card.u,
                gammas=ord_card.gammas,
                horse_ids=ord_card.horse_ids,
                horse_nos=ord_card.horse_nos,
                brackets=ord_card.brackets,
                k_places=ord_card.k_places,
            )
        else:
            cov = _fallback_ticket_covariance(combined_t)

    if prior_active is not None and n_p > 0:
        se_prior = _extract_se(prior_active)
        prior_pools = prior_active["pool"].astype(str).to_numpy()
    else:
        se_prior = np.empty(0, dtype=float)
        prior_pools = np.empty(0, dtype=object)

    se_full = np.concatenate([se_prior, se_act])
    omega_ep = _shared_anchor_epistemic_cov(combined_t, se_full)
    omega = cov + omega_ep

    s_full = np.zeros(n_p + m_act, dtype=float)
    if prior_active is not None and n_p > 0:
        s_full[:n_p] = pd.to_numeric(prior_active["stake_yen"], errors="coerce").to_numpy(float)

    # Pre-index same-pool active siblings and committed prior stakes per pool
    prior_pool_sum: dict[str, float] = {}
    for j_p in range(n_p):
        pp = str(prior_pools[j_p])
        prior_pool_sum[pp] = prior_pool_sum.get(pp, 0.0) + float(s_full[j_p])

    same_pool_map: dict[str, list[int]] = {}
    for idx_k in range(m_act):
        pk = str(pools_act[idx_k])
        same_pool_map.setdefault(pk, []).append(idx_k)

    def _pool_gain_vec(idx_k: int, cand_grid: np.ndarray) -> np.ndarray:
        """Vectorized expected net gain across all active tickets in `pools_act[idx_k]` as
        ticket `idx_k` sweeps `cand_grid`, accounting for joint same-pool dilution `S_pool`."""
        p_k = str(pools_act[idx_k])
        siblings = same_pool_map[p_k]
        s_other = prior_pool_sum.get(p_k, 0.0)
        for j in siblings:
            if j != idx_k:
                s_other += float(s_full[n_p + j])
        s_pool_vec = s_other + cand_grid
        imp_k = np.minimum(
            (1.0 + s_pool_vec / v_hat_act[idx_k]) / (1.0 + cand_grid / w_act[idx_k]), 1.0
        )
        total_gain = cand_grid * (r_act[idx_k] * imp_k - 1.0)
        for j in siblings:
            if j == idx_k:
                continue
            s_j = float(s_full[n_p + j])
            if s_j <= 0.0:
                continue
            imp_j = np.minimum((1.0 + s_pool_vec / v_hat_act[j]) / (1.0 + s_j / w_act[j]), 1.0)
            total_gain = total_gain + s_j * (r_act[j] * imp_j - 1.0)
        return total_gain

    # D19 flat-¥1,000 comparator on positive concave-covariance marginal utility candidates
    if policy == POLICY_FLAT_1000:
        s_unit = float(FLAT_COMP_STAKE_YEN)
        tau_flat = float(moderate_risk_scale_yen)
        grid_01 = np.array([0.0, s_unit], dtype=float)
        for idx_k in range(m_act):
            pos_f = n_p + idx_k
            g01 = _pool_gain_vec(idx_k, grid_01)
            dg = float(g01[1] - g01[0])
            cross_1k = float(np.dot(omega[pos_f, :], s_full))
            pen_1k = (0.5 / tau_flat) * (
                omega[pos_f, pos_f] * (s_unit * s_unit) + 2.0 * s_unit * cross_1k
            )
            if dg - pen_1k > 0.0:
                s_full[pos_f] = s_unit
        stakes_out = np.zeros(m, dtype=int)
        for idx_k in range(m_act):
            stakes_out[active_cand_idx[idx_k]] = int(round(s_full[n_p + idx_k]))
        return stakes_out

    # Exact cyclic ¥100-grid coordinate ascent over `{0, 100, ..., max_stake_yen}`
    tau = (
        float(moderate_risk_scale_yen)
        if policy == POLICY_CONCAVE_KELLY_MODERATE
        else float(aggressive_risk_scale_yen)
    )
    inv_2tau = 0.5 / tau
    grid = np.arange(0, cap_int + STAKE_STEP_YEN, STAKE_STEP_YEN, dtype=float)
    grid_sq = grid * grid

    for _sweep in range(_SWEEP_MAX):
        changed = False
        for idx_k in range(m_act):
            pos_f = n_p + idx_k
            old_s = float(s_full[pos_f])
            gain_vec = _pool_gain_vec(idx_k, grid)
            cross_k = float(np.dot(omega[pos_f, :], s_full) - omega[pos_f, pos_f] * old_s)
            pen_vec = inv_2tau * (omega[pos_f, pos_f] * grid_sq + (2.0 * cross_k) * grid)
            obj_vec = gain_vec - pen_vec
            new_s = float(grid[int(np.argmax(obj_vec))])
            if new_s != old_s:
                s_full[pos_f] = new_s
                changed = True
        if not changed:
            break

    stakes_out = np.zeros(m, dtype=int)
    for idx_k in range(m_act):
        stakes_out[active_cand_idx[idx_k]] = int(round(s_full[n_p + idx_k]))
    return stakes_out


def _prepare_pass_candidates(
    df: pd.DataFrame,
    *,
    scored_quarters: set[str],
    allowed_pools: Sequence[str],
    max_per_pool: Mapping[str, int],
) -> pd.DataFrame:
    """Causally filter and retain top-ranked eligible candidates per `(race_id, pool)` for one
    pass without any `1.03` step-PAV cliff or binary cell veto."""
    if df.empty:
        return df.iloc[:0].copy()
    lft.validate_locked_pools(df)
    mr.verify_causal_inputs(df)

    not_j = (
        ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    not_f = (
        ~df["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    ev_p, _ = _extract_ev_and_se(df)
    sd_t = pd.to_numeric(df["sd_ticket"], errors="coerce").to_numpy(dtype=float)
    dml = pd.to_numeric(df["conf_dml"], errors="coerce").to_numpy(dtype=float)
    in_q = df["quarter"].astype(str).isin(scored_quarters).to_numpy(dtype=bool)
    in_p = df["pool"].astype(str).isin(set(allowed_pools)).to_numpy(dtype=bool)

    ok = (
        in_q
        & in_p
        & not_j
        & not_f
        & np.isfinite(ev_p)
        & (ev_p > 1.0)
        & np.isfinite(sd_t)
        & (sd_t > 0.0)
        & np.isfinite(dml)
        & (dml > 0.0)
    )
    if not ok.any():
        return df.iloc[:0].copy()

    sub = df.loc[ok].copy().reset_index(drop=True)
    ev_sub, _ = _extract_ev_and_se(sub)
    sub["_sharpe"] = (ev_sub - 1.0) / sub["sd_ticket"].to_numpy(dtype=float)
    sub["_ev_sort"] = ev_sub
    sub = sub.sort_values(
        ["race_id", "pool", "_sharpe", "_ev_sort", "ticket_key"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    ).drop_duplicates(["race_id", "pool", "ticket_key"], keep="first")

    ranks = sub.groupby(["race_id", "pool"], sort=False).cumcount().to_numpy(dtype=int)
    caps = np.array([int(max_per_pool.get(str(p), 2)) for p in sub["pool"]], dtype=int)
    out = sub.loc[ranks < caps].drop(columns=["_sharpe", "_ev_sort"]).reset_index(drop=True)

    if "odds_eff_d" not in out.columns:
        ev_r = pd.to_numeric(out["ev_raw"], errors="coerce").to_numpy(dtype=float)
        sd_s = out["sd_ticket"].to_numpy(dtype=float)
        out["odds_eff_d"] = np.maximum(
            1.1, (np.square(sd_s) + np.square(ev_r)) / np.maximum(ev_r, 0.05)
        )
    if "odds_band" not in out.columns:
        out["odds_band"] = [rmc.classify_odds_band(o) for o in out["odds_eff_d"]]
    return out


def _precompute_race_pass_tables(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    ord_lookup: Mapping[str, Mapping[str, cp.RaceOrderingCard]],
    *,
    scored_quarters: Sequence[str],
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    max_waku_dutch: int = DEFAULT_MAX_WAKU_DUTCH,
) -> tuple[
    list[str],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    pd.Index,
]:
    """Pre-group causal `T-3` (`WIN`, `BRACKET_QUINELLA` using `T-3` cards ONLY) and `BET`
    (`PLACE`, `QUINELLA`) candidate pools and precompute `Sigma_race` once for all 12 variants."""
    q_set = {str(q) for q in scored_quarters}
    # Retain a small headroom above per-pool cap so tightening kappa_lcb can promote the next
    # candidate when an earlier high-SE candidate drops below R_lcb = 1.0.
    t3_caps = {
        "WIN": max(4, int(max_win_dutch) + 2),
        "BRACKET_QUINELLA": max(4, int(max_waku_dutch) + 2),
    }
    bet_caps = {"PLACE": 3, "QUINELLA": 3}

    t3_pass = _prepare_pass_candidates(
        candidates_by_decision["T-3"],
        scored_quarters=q_set,
        allowed_pools=T3_PASS_POOLS,
        max_per_pool=t3_caps,
    )
    bet_pass = _prepare_pass_candidates(
        candidates_by_decision["BET"],
        scored_quarters=q_set,
        allowed_pools=BET_PASS_POOLS,
        max_per_pool=bet_caps,
    )

    t3_by_r: dict[str, pd.DataFrame] = (
        {
            str(rid): grp.reset_index(drop=True)
            for rid, grp in t3_pass.groupby("race_id", sort=False)
        }
        if not t3_pass.empty
        else {}
    )
    bet_by_r: dict[str, pd.DataFrame] = (
        {
            str(rid): grp.reset_index(drop=True)
            for rid, grp in bet_pass.groupby("race_id", sort=False)
        }
        if not bet_pass.empty
        else {}
    )

    active_rids = sorted(set(t3_by_r) | set(bet_by_r))
    t3_cards = ord_lookup.get("T-3", {})
    bet_cards = ord_lookup.get("BET", {})

    t3_cov_map: dict[str, np.ndarray] = {}
    bet_cov_map: dict[str, np.ndarray] = {}
    for rid in active_rids:
        g_t3 = t3_by_r.get(rid)
        if g_t3 is not None and not g_t3.empty:
            c_t3 = t3_cards.get(rid)
            if c_t3 is not None:
                cov_1, _ = cp.ticket_covariance_race(
                    g_t3[["pool", "ticket_key", "sd_ticket"]],
                    u=c_t3.u,
                    gammas=c_t3.gammas,
                    horse_ids=c_t3.horse_ids,
                    horse_nos=c_t3.horse_nos,
                    brackets=c_t3.brackets,
                    k_places=c_t3.k_places,
                )
            else:
                cov_1 = _fallback_ticket_covariance(g_t3)
            t3_cov_map[rid] = cov_1

        g_bet = bet_by_r.get(rid)
        if g_bet is not None and not g_bet.empty:
            comb = (
                pd.concat(
                    [
                        g_t3[["pool", "ticket_key", "sd_ticket"]],
                        g_bet[["pool", "ticket_key", "sd_ticket"]],
                    ],
                    ignore_index=True,
                )
                if g_t3 is not None and not g_t3.empty
                else g_bet[["pool", "ticket_key", "sd_ticket"]]
            )
            c_bet = bet_cards.get(rid) or t3_cards.get(rid)
            if c_bet is not None:
                cov_2, _ = cp.ticket_covariance_race(
                    comb,
                    u=c_bet.u,
                    gammas=c_bet.gammas,
                    horse_ids=c_bet.horse_ids,
                    horse_nos=c_bet.horse_nos,
                    brackets=c_bet.brackets,
                    k_places=c_bet.k_places,
                )
            else:
                cov_2 = _fallback_ticket_covariance(comb)
            bet_cov_map[rid] = cov_2

    template_cols = t3_pass.columns if not t3_pass.empty else candidates_by_decision["T-3"].columns
    return active_rids, t3_by_r, bet_by_r, t3_cov_map, bet_cov_map, template_cols


def _route_from_precomputed(
    active_rids: Sequence[str],
    t3_by_r: Mapping[str, pd.DataFrame],
    bet_by_r: Mapping[str, pd.DataFrame],
    t3_cov_map: Mapping[str, np.ndarray],
    bet_cov_map: Mapping[str, np.ndarray],
    ord_lookup: Mapping[str, Mapping[str, cp.RaceOrderingCard]],
    *,
    policy: str,
    kappa_lcb: float,
    max_stake_yen: int = MAX_STAKE_YEN,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    max_waku_dutch: int = DEFAULT_MAX_WAKU_DUTCH,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
    template_cols: pd.Index,
) -> pd.DataFrame:
    t3_cards = ord_lookup.get("T-3", {})
    bet_cards = ord_lookup.get("BET", {})
    chosen_chunks: list[pd.DataFrame] = []

    for rid in active_rids:
        g_t3 = t3_by_r.get(rid)
        committed_t3: pd.DataFrame | None = None
        if g_t3 is not None and not g_t3.empty:
            s_t3 = solve_race_stakes_v2(
                g_t3,
                prior_tickets=None,
                ord_card=t3_cards.get(rid),
                precomputed_cov=t3_cov_map.get(rid),
                policy=policy,
                kappa_lcb=kappa_lcb,
                max_stake_yen=max_stake_yen,
                max_tickets=max_tickets,
                max_win_dutch=max_win_dutch,
                max_waku_dutch=max_waku_dutch,
                moderate_risk_scale_yen=moderate_risk_scale_yen,
                aggressive_risk_scale_yen=aggressive_risk_scale_yen,
            )
            t3_with_s = g_t3.copy()
            t3_with_s["stake_yen"] = s_t3.astype(float)
            t3_with_s["pass_horizon"] = "T-3"
            committed_t3 = t3_with_s
            pos_t3 = s_t3 > 0
            if pos_t3.any():
                chosen_chunks.append(t3_with_s.loc[pos_t3].copy())

        g_bet = bet_by_r.get(rid)
        if g_bet is not None and not g_bet.empty:
            s_bet = solve_race_stakes_v2(
                g_bet,
                prior_tickets=committed_t3,
                ord_card=bet_cards.get(rid) or t3_cards.get(rid),
                precomputed_cov=bet_cov_map.get(rid),
                policy=policy,
                kappa_lcb=kappa_lcb,
                max_stake_yen=max_stake_yen,
                max_tickets=max_tickets,
                max_win_dutch=max_win_dutch,
                max_waku_dutch=max_waku_dutch,
                moderate_risk_scale_yen=moderate_risk_scale_yen,
                aggressive_risk_scale_yen=aggressive_risk_scale_yen,
            )
            pos_bet = s_bet > 0
            if pos_bet.any():
                bet_sel = g_bet.loc[pos_bet].copy()
                bet_sel["stake_yen"] = s_bet[pos_bet].astype(float)
                bet_sel["pass_horizon"] = "BET"
                chosen_chunks.append(bet_sel)

    if not chosen_chunks:
        return pd.DataFrame(columns=[*template_cols, "stake_yen", "pass_horizon"])
    out = pd.concat(chosen_chunks, ignore_index=True)
    return out.sort_values(
        ["race_date", "race_id", "pass_horizon", "pool", "ticket_key"],
        kind="mergesort",
    ).reset_index(drop=True)


def route_and_size_dynamic_v2(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    ord_lookup: Mapping[str, Mapping[str, cp.RaceOrderingCard]],
    *,
    policy: str,
    kappa_lcb: float,
    scored_quarters: Sequence[str],
    max_stake_yen: int = MAX_STAKE_YEN,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    max_waku_dutch: int = DEFAULT_MAX_WAKU_DUTCH,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
) -> pd.DataFrame:
    """Causally route and size stakes on `T-3` (`WIN`, `BRACKET_QUINELLA`) strictly first, then
    `BET` (`PLACE`, `QUINELLA`) holding committed `T-3` stakes fixed."""
    active_rids, t3_by_r, bet_by_r, t3_cov_map, bet_cov_map, template_cols = (
        _precompute_race_pass_tables(
            candidates_by_decision,
            ord_lookup,
            scored_quarters=scored_quarters,
            max_win_dutch=max_win_dutch,
            max_waku_dutch=max_waku_dutch,
        )
    )
    return _route_from_precomputed(
        active_rids,
        t3_by_r,
        bet_by_r,
        t3_cov_map,
        bet_cov_map,
        ord_lookup,
        policy=policy,
        kappa_lcb=kappa_lcb,
        max_stake_yen=max_stake_yen,
        max_tickets=max_tickets,
        max_win_dutch=max_win_dutch,
        max_waku_dutch=max_waku_dutch,
        moderate_risk_scale_yen=moderate_risk_scale_yen,
        aggressive_risk_scale_yen=aggressive_risk_scale_yen,
        template_cols=template_cols,
    )


def _summarise_dynamic_staking_v2(
    picked: pd.DataFrame,
    *,
    max_stake_yen: int,
    total_races: int,
    boot: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    n_bets = len(picked)
    if n_bets == 0:
        empty_ret = {
            "n_bets": 0,
            "n_races": 0,
            "n_multi_races": 0,
            "n_days": 0,
            "n_meetings": 0,
            "n_refunds": 0,
            "skip_rate": 1.0 if total_races > 0 else np.nan,
            "staked_yen": 0.0,
            "received_yen": 0.0,
            "total_net_profit_yen": 0.0,
            "return_per_100": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "mean_daily_net_profit_yen": np.nan,
            "median_daily_stake_yen": np.nan,
            "daily_pnl_sharpe": np.nan,
            "pct_profitable_days": np.nan,
            "max_daily_loss_yen": np.nan,
            "max_drawdown_yen": np.nan,
            "mean_stake_yen": np.nan,
            "p10_stake_yen": np.nan,
            "p50_stake_yen": np.nan,
            "p90_stake_yen": np.nan,
            "max_stake_yen_realized": np.nan,
        }
        empty_day = {
            "n_days": 0,
            "mean_tickets_per_day": 0.0,
            "rescued_win_bets": 0,
            "rescued_win_share": 0.0,
            "n_2x_win_races": 0,
            "n_2x_waku_races": 0,
            "p50_daily_outlay_yen": 0.0,
            "p90_daily_outlay_yen": 0.0,
            "p99_daily_outlay_yen": 0.0,
            "max_daily_outlay_yen": 0.0,
            "mean_daily_net_profit_yen": np.nan,
            "max_drawdown_yen": 0.0,
        }
        return empty_ret, empty_day, np.zeros(0, dtype=float)

    rec = settle_dynamic_tickets_v2(picked, max_stake_yen=int(max_stake_yen))
    st = picked["stake_yen"].to_numpy(dtype=float)
    starter = picked["starter"].to_numpy(dtype=bool)
    refunded = (
        picked["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in picked.columns
        else np.zeros(n_bets, dtype=bool)
    )
    is_ref = (~starter) | refunded

    staked_tot = float(st.sum())
    rec_tot = float(rec.sum())
    net_tot = rec_tot - staked_tot
    ret_100 = 100.0 * rec_tot / staked_tot

    r_counts = picked.groupby("race_id", sort=False).size()
    n_races_bet = len(r_counts)
    n_multi = int((r_counts >= 2).sum())
    n_meetings = int(picked["meeting_id"].nunique())

    m_codes, m_uniques = pd.factorize(picked["meeting_id"].astype(str).to_numpy(), sort=True)
    n_m = len(m_uniques)
    if n_m >= 2:
        reps = wr.ratio_bootstrap(
            np.bincount(m_codes, weights=rec, minlength=n_m),
            np.bincount(m_codes, weights=st, minlength=n_m),
            n_boot=int(boot["n_boot"]),
            seed=int(boot["seed"]),
        )
        level = float(boot["level"])
        lo = float(np.quantile(reps, 1.0 - level))
        hi = float(np.quantile(reps, level))
    else:
        lo, hi = np.nan, np.nan

    day_key = pd.to_datetime(picked["race_date"]).dt.date
    day_df = (
        pd.DataFrame({"day": day_key, "st": st, "net": rec - st, "cnt": 1.0})
        .groupby("day", sort=True)
        .sum()
    )
    n_days = len(day_df)
    daily_net = day_df["net"].to_numpy(dtype=float)
    daily_st = day_df["st"].to_numpy(dtype=float)
    daily_cnt = day_df["cnt"].to_numpy(dtype=float)
    mean_d_net = float(np.mean(daily_net))
    med_d_st = float(np.median(daily_st))
    if n_days >= 2:
        sd_d = float(np.std(daily_net, ddof=1))
        d_sharpe = mean_d_net / sd_d if sd_d > 1e-9 else np.nan
    else:
        d_sharpe = np.nan
    pct_prof = float(np.mean(daily_net > 0.0))
    max_d_loss = float(np.min(np.minimum(daily_net, 0.0)))
    cum_pnl = np.concatenate([[0.0], np.cumsum(daily_net)])
    running_peak = np.maximum.accumulate(cum_pnl)
    max_dd = float(np.max(running_peak - cum_pnl))

    # 3-venue Saturday race-day profile metrics
    ev_m, _ = _extract_ev_and_se(picked)
    pools_s = picked["pool"].astype(str).to_numpy()
    bands_s = (
        picked["odds_band"].astype(str).to_numpy()
        if "odds_band" in picked.columns
        else np.array([rmc.classify_odds_band(o) for o in picked["odds_eff_d"]], dtype=object)
    )
    rescued_win_mask = (pools_s == "WIN") & (bands_s == "lt6x") & (ev_m < 1.03)
    n_rescued_win = int(rescued_win_mask.sum())
    n_win_tot = int((pools_s == "WIN").sum())
    win_per_r = picked[pools_s == "WIN"].groupby("race_id").size()
    waku_per_r = picked[pools_s == "BRACKET_QUINELLA"].groupby("race_id").size()

    p50_out, p90_out, p99_out = np.quantile(daily_st, [0.50, 0.90, 0.99])
    q10, q50, q90 = np.quantile(st, [0.10, 0.50, 0.90])

    ret_summary = {
        "n_bets": n_bets,
        "n_races": n_races_bet,
        "n_multi_races": n_multi,
        "n_days": n_days,
        "n_meetings": n_meetings,
        "n_refunds": int(is_ref.sum()),
        "skip_rate": float(1.0 - n_races_bet / total_races) if total_races > 0 else np.nan,
        "staked_yen": staked_tot,
        "received_yen": rec_tot,
        "total_net_profit_yen": net_tot,
        "return_per_100": ret_100,
        "lo": lo,
        "hi": hi,
        "mean_daily_net_profit_yen": mean_d_net,
        "median_daily_stake_yen": med_d_st,
        "daily_pnl_sharpe": d_sharpe,
        "pct_profitable_days": pct_prof,
        "max_daily_loss_yen": max_d_loss,
        "max_drawdown_yen": max_dd,
        "mean_stake_yen": float(np.mean(st)),
        "p10_stake_yen": float(q10),
        "p50_stake_yen": float(q50),
        "p90_stake_yen": float(q90),
        "max_stake_yen_realized": float(np.max(st)),
    }
    day_profile = {
        "n_days": n_days,
        "mean_tickets_per_day": float(np.mean(daily_cnt)),
        "rescued_win_bets": n_rescued_win,
        "rescued_win_share": float(n_rescued_win / n_win_tot) if n_win_tot > 0 else 0.0,
        "n_2x_win_races": int((win_per_r >= 2).sum()) if not win_per_r.empty else 0,
        "n_2x_waku_races": int((waku_per_r >= 2).sum()) if not waku_per_r.empty else 0,
        "p50_daily_outlay_yen": float(p50_out),
        "p90_daily_outlay_yen": float(p90_out),
        "p99_daily_outlay_yen": float(p99_out),
        "max_daily_outlay_yen": float(np.max(daily_st)),
        "mean_daily_net_profit_yen": mean_d_net,
        "max_drawdown_yen": max_dd,
    }
    return ret_summary, day_profile, rec


def _compute_profiles(
    selected_by_variant: Mapping[str, pd.DataFrame],
    candidates_by_decision: Mapping[str, pd.DataFrame],
    *,
    recommended: Mapping[str, Any],
    scored_quarters: Sequence[str],
    v_specs: Sequence[VariantSpec],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    v_cap_map = {vs.name: vs.max_stake_yen for vs in v_specs}
    rec_v = str(recommended["variant"])
    target_vs = list(
        dict.fromkeys(
            [
                rec_v,
                variant_name(POLICY_FLAT_1000, max_stake_yen=10_000, kappa_lcb=0.0),
                variant_name(POLICY_CONCAVE_KELLY_MODERATE, max_stake_yen=10_000, kappa_lcb=0.0),
                variant_name(POLICY_CONCAVE_KELLY_AGGRESSIVE, max_stake_yen=20_000, kappa_lcb=0.0),
                variant_name(
                    POLICY_CONCAVE_KELLY_AGGRESSIVE,
                    max_stake_yen=20_000,
                    max_waku_dutch=1,
                    kappa_lcb=0.0,
                ),
            ]
        )
    )

    pb_rows: list[dict[str, Any]] = []
    for v in target_vs:
        df_v = selected_by_variant.get(v)
        if df_v is None or df_v.empty:
            continue
        work = df_v.copy()
        work["_rec"] = settle_dynamic_tickets_v2(
            work, max_stake_yen=v_cap_map.get(v, MAX_STAKE_YEN)
        )
        if "odds_band" not in work.columns:
            work["odds_band"] = [rmc.classify_odds_band(o) for o in work["odds_eff_d"]]
        for (pool, band), grp in work.groupby(["pool", "odds_band"], sort=True):
            st_s = float(grp["stake_yen"].sum())
            rc_s = float(grp["_rec"].sum())
            pb_rows.append(
                {
                    "variant": str(v),
                    "pool": str(pool),
                    "odds_band": str(band),
                    "n_bets": len(grp),
                    "mean_stake_yen": float(grp["stake_yen"].mean()),
                    "max_stake_yen": float(grp["stake_yen"].max()),
                    "staked_yen": st_s,
                    "received_yen": rc_s,
                    "net_profit_yen": rc_s - st_s,
                    "return_per_100": 100.0 * rc_s / st_s if st_s > 0 else np.nan,
                }
            )

    q_set = {str(q) for q in scored_quarters}
    rec_df = selected_by_variant.get(rec_v)
    rec_settled = pd.DataFrame()
    if rec_df is not None and not rec_df.empty:
        rec_settled = rec_df.copy()
        rec_settled["_rec"] = settle_dynamic_tickets_v2(
            rec_settled, max_stake_yen=v_cap_map.get(rec_v, MAX_STAKE_YEN)
        )

    sub_rows: list[dict[str, Any]] = []
    natural_parts = []
    for dec, allowed in (("T-3", T3_PASS_POOLS), ("BET", BET_PASS_POOLS)):
        d_df = candidates_by_decision[dec]
        if d_df.empty:
            continue
        m_nat = d_df["quarter"].astype(str).isin(q_set) & d_df["pool"].astype(str).isin(
            set(allowed)
        )
        if m_nat.any():
            natural_parts.append(d_df.loc[m_nat])
    if natural_parts:
        nat = pd.concat(natural_parts, ignore_index=True)
        if "sub_regime" not in nat.columns:
            nat["sub_regime"] = "all"
        for (pool, s_reg), grp_all in nat.groupby(["pool", "sub_regime"], sort=True):
            if not rec_settled.empty and "sub_regime" in rec_settled.columns:
                g_sel = rec_settled[
                    (rec_settled["pool"].astype(str) == str(pool))
                    & (rec_settled["sub_regime"].astype(str) == str(s_reg))
                ]
            else:
                g_sel = pd.DataFrame()
            st_s = float(g_sel["stake_yen"].sum()) if not g_sel.empty else 0.0
            rc_s = float(g_sel["_rec"].sum()) if not g_sel.empty else 0.0
            sub_rows.append(
                {
                    "recommended_variant": rec_v,
                    "pool": str(pool),
                    "sub_regime": str(s_reg),
                    "n_candidates": len(grp_all),
                    "n_backed_bets": len(g_sel),
                    "mean_stake_yen": float(g_sel["stake_yen"].mean()) if not g_sel.empty else 0.0,
                    "staked_yen": st_s,
                    "received_yen": rc_s,
                    "net_profit_yen": rc_s - st_s,
                    "return_per_100": 100.0 * rc_s / st_s if st_s > 0 else np.nan,
                }
            )

    return pd.DataFrame(pb_rows), pd.DataFrame(sub_rows)


def record_params(spec: Mapping[str, Any], *, v_spec: VariantSpec) -> dict[str, Any]:
    return {
        "pool": MULTIPOOL,
        "policy": str(v_spec.policy),
        "max_stake_yen": int(v_spec.max_stake_yen),
        "max_win_dutch": int(v_spec.max_win_dutch),
        "max_waku_dutch": int(v_spec.max_waku_dutch),
        "kappa_lcb": float(v_spec.kappa_lcb),
        "min_stake_yen": int(spec["min_stake_yen"]),
        "horizon": "T-3_then_BET",
        "leaderboard": {
            "kind": "model",
            "pool": MULTIPOOL,
            "rule": (
                f"dynamic v2 ¥{int(spec['min_stake_yen'])}-¥{int(v_spec.max_stake_yen)} "
                f"locked-4-pool {v_spec.policy} (T-3_then_BET, w{v_spec.max_win_dutch}"
                f"b{v_spec.max_waku_dutch}, kappa_lcb={float(v_spec.kappa_lcb):.1f})"
            ),
            "selection": "decision_time",
            "payout_rate": float(lft.POOL_RATES[MULTIPOOL]),
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def build_spec(
    *,
    quarters: Sequence[str],
    scored_quarters: Sequence[str] | None = None,
    pools: Sequence[str] = LOCKED_POOLS,
    min_stake_yen: int = MIN_STAKE_YEN,
    stake_step_yen: int = STAKE_STEP_YEN,
    max_stake_caps_yen: Sequence[int] = MAX_STAKE_CAPS_YEN,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any] | None = None,
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if not quarters:
        raise ValueError("quarters must be non-empty")
    bad_pools = sorted(set(str(p) for p in pools) - set(LOCKED_POOLS))
    if bad_pools:
        raise ValueError(f"pools outside locked pools {LOCKED_POOLS}: {bad_pools}")
    qs = [str(q) for q in quarters]
    sc_qs = qs if scored_quarters is None else [str(q) for q in scored_quarters]
    if not sc_qs:
        raise ValueError("scored_quarters must be non-empty")
    v_specs = all_variant_specs()
    rules = [vs.name for vs in v_specs]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3", "BET"],
        "quarters": qs,
        "scored_quarters": sc_qs,
        "pools": [str(p) for p in pools],
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "policies": list(POLICIES),
        "min_stake_yen": int(min_stake_yen),
        "stake_step_yen": int(stake_step_yen),
        "max_stake_caps_yen": [int(c) for c in max_stake_caps_yen],
        "max_tickets": int(max_tickets),
        "max_win_dutch": int(max_win_dutch),
        "max_waku_dutch_options": [1, 2],
        "moderate_risk_scale_yen": float(moderate_risk_scale_yen),
        "aggressive_risk_scale_yen": float(aggressive_risk_scale_yen),
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "upstream_ref": dict(upstream_ref or {}),
        "variants": {
            vs.name: {
                "policy": vs.policy,
                "max_stake_yen": vs.max_stake_yen,
                "max_win_dutch": vs.max_win_dutch,
                "max_waku_dutch": vs.max_waku_dutch,
                "kappa_lcb": vs.kappa_lcb,
            }
            for vs in v_specs
        },
        "inference": {
            "family": {
                "rules": rules,
                "block_size": BLOCK_SIZE,
                "stepm_fwer": STEPM_FWER,
            }
        },
    }


def _choose_recommended(returns_df: pd.DataFrame) -> dict[str, Any]:
    fallback = {
        "variant": variant_name(POLICY_CONCAVE_KELLY_MODERATE, max_stake_yen=10_000, kappa_lcb=0.5),
        "policy": POLICY_CONCAVE_KELLY_MODERATE,
        "max_stake_yen": 10_000,
        "max_win_dutch": 2,
        "max_waku_dutch": 2,
        "kappa_lcb": 0.5,
    }
    if returns_df.empty:
        return fallback
    valid = returns_df[
        (returns_df["n_bets"] > 0) & np.isfinite(returns_df["return_per_100"].to_numpy(float))
    ].copy()
    if valid.empty:
        return fallback
    guarded = valid[valid["n_meetings"] >= 50]
    if not guarded.empty:
        valid = guarded

    is_dyn = valid["policy"].astype(str) != POLICY_FLAT_1000
    prof_dyn = valid[is_dyn & (valid["return_per_100"].to_numpy(float) > 100.0)]
    pool_df = prof_dyn if not prof_dyn.empty else valid

    d_net = pool_df["mean_daily_net_profit_yen"].fillna(-1e12).to_numpy(float)
    d_sh = np.maximum(pool_df["daily_pnl_sharpe"].fillna(0.01).to_numpy(float), 0.01)
    is_prof = pool_df["return_per_100"].to_numpy(float) > 100.0
    pool_df = pool_df.copy()
    pool_df["_growth_score"] = np.where(is_prof, d_net * d_sh, -1e15)
    pool_df["_lo_sort"] = pool_df["lo"].fillna(-np.inf)

    best = pool_df.sort_values(
        ["_growth_score", "_lo_sort", "return_per_100", "variant"],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).iloc[0]
    return {
        "variant": str(best["variant"]),
        "policy": str(best["policy"]),
        "max_stake_yen": int(best["max_stake_yen"]),
        "max_win_dutch": int(best["max_win_dutch"]),
        "max_waku_dutch": int(best["max_waku_dutch"]),
        "kappa_lcb": float(best["kappa_lcb"]),
    }


def score_study(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    ordering_by_decision: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> DynamicStakingV2Result:
    """Score the frozen 12-variant #1371 family with unified `R_lcb > 1.0` gating, `2x WIN`
    dutching, `1x/2x BRACKET_QUINELLA` wheeling, `¥10k/¥20k` caps, exact 4-pool `payout_rate_race`
    + `S_pool` settlement, D7 meeting bootstrap, 3-venue race-day profile, and SPA/StepM."""
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    max_tickets = int(spec["max_tickets"])
    max_win_dutch = int(spec["max_win_dutch"])
    mod_scale = float(spec["moderate_risk_scale_yen"])
    agg_scale = float(spec["aggressive_risk_scale_yen"])
    boot = spec["bootstrap"]

    for dec in ("T-3", "BET"):
        if dec not in candidates_by_decision:
            raise ValueError(f"candidates_by_decision missing required decision {dec!r}")
        lft.validate_locked_pools(candidates_by_decision[dec])
        mr.verify_causal_inputs(candidates_by_decision[dec])

    raw_t3 = candidates_by_decision["T-3"]
    raw_bet = candidates_by_decision["BET"]
    scored_meta = pd.concat(
        [
            raw_t3.loc[
                raw_t3["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
            raw_bet.loc[
                raw_bet["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
        ],
        ignore_index=True,
    ).drop_duplicates("race_id")
    all_rids = pd.Index(scored_meta["race_id"].astype(str).unique())
    total_races = len(all_rids)

    ord_lookup = cp.precompute_race_ordering_lookup(ordering_by_decision)
    say("[#1371] precomputing causal per-race T-3 and BET Sigma_race covariance tables")
    active_rids, t3_by_r, bet_by_r, t3_cov_map, bet_cov_map, template_cols = (
        _precompute_race_pass_tables(
            candidates_by_decision,
            ord_lookup,
            scored_quarters=scored_quarters,
            max_win_dutch=max_win_dutch,
            max_waku_dutch=DEFAULT_MAX_WAKU_DUTCH,
        )
    )

    v_specs = all_variant_specs()
    ret_rows: list[dict[str, Any]] = []
    day_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    per_variant_race_loss: dict[str, pd.Series] = {}
    selected_by_v: dict[str, pd.DataFrame] = {}

    for vs in v_specs:
        say(f"[#1371] solving & settling dynamic v2 stakes for {vs.name}")
        picked = _route_from_precomputed(
            active_rids,
            t3_by_r,
            bet_by_r,
            t3_cov_map,
            bet_cov_map,
            ord_lookup,
            policy=vs.policy,
            kappa_lcb=vs.kappa_lcb,
            max_stake_yen=vs.max_stake_yen,
            max_tickets=max_tickets,
            max_win_dutch=vs.max_win_dutch,
            max_waku_dutch=vs.max_waku_dutch,
            moderate_risk_scale_yen=mod_scale,
            aggressive_risk_scale_yen=agg_scale,
            template_cols=template_cols,
        )
        selected_by_v[vs.name] = picked
        summ, day_prof, rec_arr = _summarise_dynamic_staking_v2(
            picked, max_stake_yen=vs.max_stake_yen, total_races=total_races, boot=boot
        )
        ret_rows.append(
            {
                "policy": vs.policy,
                "max_stake_yen": vs.max_stake_yen,
                "max_win_dutch": vs.max_win_dutch,
                "max_waku_dutch": vs.max_waku_dutch,
                "kappa_lcb": vs.kappa_lcb,
                "variant": vs.name,
                **summ,
            }
        )
        day_rows.append(
            {
                "variant": vs.name,
                "policy": vs.policy,
                "max_stake_yen": vs.max_stake_yen,
                "max_waku_dutch": vs.max_waku_dutch,
                "kappa_lcb": vs.kappa_lcb,
                **day_prof,
            }
        )

        if picked.empty:
            per_variant_race_loss[vs.name] = pd.Series(0.0, index=all_rids)
        else:
            st_arr = picked["stake_yen"].to_numpy(dtype=float)
            loss_s = (
                pd.Series(st_arr - rec_arr)
                .groupby(picked["race_id"].astype(str).to_numpy(), sort=False)
                .sum()
            )
            per_variant_race_loss[vs.name] = loss_s.reindex(all_rids).fillna(0.0)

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
                variant=vs.name,
                ticket=int(spec["ticket"]),
                git_sha=git_sha,
                data_builds=dict(data_builds or {}),
                sources=tuple(sources),
                fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                components={
                    "model": "dynamic_staking_v2",
                    "policy": vs.policy,
                },
                params=record_params(spec, v_spec=vs),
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
    spa_res, stepm_res = ecd.run_family_spa_stepm(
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

    ret_df = pd.DataFrame(ret_rows)
    day_df = pd.DataFrame(day_rows)
    rec_choice = _choose_recommended(ret_df)
    pool_band_prof, sub_alloc = _compute_profiles(
        selected_by_v,
        candidates_by_decision,
        recommended=rec_choice,
        scored_quarters=scored_quarters,
        v_specs=v_specs,
    )

    return DynamicStakingV2Result(
        returns=ret_df,
        race_day_profile=day_df,
        pool_band_profile=pool_band_prof,
        subregime_allocation=sub_alloc,
        spa=spa_res,
        stepm=stepm_res,
        recommended=rec_choice,
        selected_by_variant=selected_by_v,
        variant_count=registry.family_size(fam_id),
    )
