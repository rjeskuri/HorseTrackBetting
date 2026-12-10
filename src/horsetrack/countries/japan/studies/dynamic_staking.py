"""Dynamic real-time concave-impact LCB covariance staking (#1365, epic #1185).

Locked 4-pool candidate universe (owner decision 2026-12-10):
- `WIN` (80.0% payout rate, Pass 1 `T-3`, within-pool dutching up to 2 overlays)
- `BRACKET_QUINELLA` (枠連, 77.5% payout rate, Pass 1 `T-3`)
- `PLACE` (80.0% payout rate, Pass 2 `BET`, `K_r` co-placer surplus-sharing impact)
- `QUINELLA` (馬連, 77.5% payout rate, Pass 2 `BET`)
(`WIDE`, `TRIO`, and `FORECAST` are strictly excluded.)

Owner-specified dynamic ticket stake grid (2026-12-10):
- `s_i == 0` when skipped, or `s_i in {¥100, ¥200, ..., ¥10,000}` (`MIN_STAKE_YEN = 100`,
  `MAX_STAKE_YEN = 10_000`, `STAKE_STEP_YEN = 100`).

Mathematical formulation:
1. Top-candidate strictly prior-quarter (`< q`) Empirical-Bayes calibration
   (`prepare_playable_shortlist_oof`):
   Fits `(pool, sub_regime)` shrunk return `top_cell_shrunk_ret_oof` and `(pool, conviction_tier)`
   posterior expected gross return & epistemic standard error `(ev_top_post, se_top_est)` strictly
   on `< q` top-ranked playable candidates per `(race_id, pool)` (eliminating unpicked longshot-tail
   pollution) with zero test-fold peeking.
2. On-the-fly concave pari-mutuel own-stake price-impact & covariance stake solver
   (`solve_race_stakes_yen`):
   Only allocates capital where `top_cell_shrunk_ret_oof > 100.0`, `conf_dml > 0`, and lower
   confidence bound `R_lcb = ev_top_post - kappa_lcb * se_top_est > 1.0`. Maximizes
       sum_i s_i * (R_lcb_i / (1 + s_i / w_i) - 1) - (1 / (2 * tau)) * s_full^T Omega s_full
   over `s_i in {0, 100, ..., 10000}`, where `w_i = (payout_rate_i / K_i) * V_hat_i / max(O_i, 1.1)`
   is combination `i`'s decision-time crowd pool backing and `Omega = Sigma_race + diag(se_est^2)`
   combines exact top-3 Plackett-Luce outcome covariance with epistemic estimation variance. Solved
   causally at `T-3` first, then at `BET` holding committed `s_{T-3}` fixed.
3. Frozen compact 12-variant family (`4 policies x 3 LCB levels kappa_lcb in {0.0, 0.5, 1.0}`):
   Settled with exact stake-dependent own-stake pool dilution (`settle_dynamic_tickets`) across all
   4 pools, evaluated on both capital-weighted ROI (`return_per_100` with D7 meeting bootstrap CI)
   and daily Yen P&L (`total_net_profit_yen`, `mean_daily_net_profit_yen`, `daily_pnl_sharpe`,
   `max_drawdown_yen`, stake quantiles), and jointly tested via Hansen's SPA & Romano-Wolf StepM on
   meeting net Yen loss vs break-even (`0` Yen, `block_size = 5`, `FWER = 0.05`).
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
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1365
FAMILY_ID = "japan-dynamic-staking-v1"
HYPOTHESIS_ID = "E1365"

MIN_STAKE_YEN = 100
MAX_STAKE_YEN = 10_000
STAKE_STEP_YEN = 100
FLAT_COMP_STAKE_YEN = 1_000
STAKE_GRID_YEN = np.arange(0, MAX_STAKE_YEN + STAKE_STEP_YEN, STAKE_STEP_YEN, dtype=float)

LOCKED_POOLS = lft.LOCKED_POOLS
MULTIPOOL = lft.MULTIPOOL
T3_PASS_POOLS = lft.T3_PASS_POOLS
BET_PASS_POOLS = lft.BET_PASS_POOLS

POLICY_FLAT_1000 = "flat_1000"
POLICY_TIERED_CONVICTION = "tiered_conviction"
POLICY_CONCAVE_KELLY_MODERATE = "concave_kelly_moderate"
POLICY_CONCAVE_KELLY_AGGRESSIVE = "concave_kelly_aggressive"
POLICIES = (
    POLICY_FLAT_1000,
    POLICY_TIERED_CONVICTION,
    POLICY_CONCAVE_KELLY_MODERATE,
    POLICY_CONCAVE_KELLY_AGGRESSIVE,
)

DEFAULT_KAPPA_LCBS = (0.0, 0.5, 1.0)
DEFAULT_BASE_MARGIN = 0.03
DEFAULT_MAX_TICKETS = 4
DEFAULT_MAX_WIN_DUTCH = 2
MODERATE_RISK_SCALE_YEN = 120_000.0
AGGRESSIVE_RISK_SCALE_YEN = 300_000.0

DEFAULT_CELL_PRIOR_WEIGHT = 35.0
DEFAULT_CELL_PRIOR_MEAN = 100.5
DEFAULT_POST_PRIOR_WEIGHT = 40.0
DEFAULT_BASE_SE_PRECISION = 900.0

TIER_BASE_STAKES_YEN = {
    sd.TIER_NEG_DML: 0,
    sd.TIER_LOW: 600,
    sd.TIER_MEDIUM: 2_500,
    sd.TIER_HIGH: 5_000,
}

BLOCK_SIZE = 5
STEPM_FWER = 0.05
_HALF_DIV_STEP = 0.5 * ee.DIVIDEND_STEP


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class DynamicStakingResult:
    returns: pd.DataFrame
    conviction_stake_profile: pd.DataFrame
    subregime_allocation: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    shortlist_by_decision: dict[str, pd.DataFrame]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


def variant_name(policy: str, kappa_lcb: float) -> str:
    return f"{policy}:k{float(kappa_lcb):.1f}"


def all_variant_specs(
    *,
    policies: Sequence[str] = POLICIES,
    kappa_lcbs: Sequence[float] = DEFAULT_KAPPA_LCBS,
) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for pol in policies:
        if pol not in POLICIES:
            raise ValueError(f"unknown staking policy: {pol!r}")
        for kap in kappa_lcbs:
            out.append((str(pol), float(kap)))
    return out


def _validate_stake_grid(
    stakes: np.ndarray,
    *,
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
    if enforce_max and (s_pos > float(MAX_STAKE_YEN) + 1e-6).any():
        raise ValueError(f"stake_yen exceeds max ¥{MAX_STAKE_YEN}: max={float(s_pos.max()):.1f}")


def settle_dynamic_tickets(
    tickets: pd.DataFrame,
    *,
    stake_yen: float | None = None,
    single_ticket_prior: bool = False,
    enforce_max_stake: bool = True,
) -> np.ndarray:
    """Settle variable-stake (`¥100` to `¥10,000`) tickets at real JRA-VAN dividends with exact
    stake-dependent own-stake pool dilution across all 4 locked pools (`WIN`, `PLACE`,
    `BRACKET_QUINELLA`, `QUINELLA`).

    - Single-winner pools (`WIN`, `BRACKET_QUINELLA`, `QUINELLA`): delegates to
      `ee.adjust_realized_dividend` using total same-(race, pool) active stake `S_pool` and
      unbiased pre-floor midpoint `div + 5.0` capped at historical `div` (avoiding spurious `-¥10`
      double-flooring on deep pools while charging full tote dilution whenever dilution >= `¥5`).
    - Co-placer `PLACE` (`複勝`, `K_r` placing horses sharing surplus): applies exact JRA `K_r`
      surplus-sharing dilution `(div_mid/100 - 1) * W_i + (r * S_place - S_place_hit) / K_r` over
      `W_i + s_i`, floored to `¥10` steps with `¥110` Plus-10 minimum and capped at `div`.
    - Refunds (`~starter | refunded`) return exact `stake_yen`.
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

    _validate_stake_grid(stakes, enforce_max=enforce_max_stake)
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

    # Total active stake S_pool (and winning Place stake S_place_hit) per (race_id, pool)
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
    # 1. Single-winner pools: exact ee.adjust_realized_dividend per (pool, stake_yen) group
    for pool_sw in ("WIN", "BRACKET_QUINELLA", "QUINELLA"):
        m_sw = pools_hit == pool_sw
        if not m_sw.any():
            continue
        rate = float(lft.POOL_RATES[pool_sw])
        sw_positions = np.flatnonzero(m_sw)
        for s_unique in np.unique(s_hit[sw_positions]):
            sub_pos = sw_positions[s_hit[sw_positions] == s_unique]
            n_comb_eff = np.maximum(1.0, s_pool_hit[sub_pos] / float(s_unique))
            adj_sub = ee.adjust_realized_dividend(
                div[sub_pos] + _HALF_DIV_STEP,
                p_yen[sub_pos],
                stake=float(s_unique),
                n_combinations=n_comb_eff,
                payout_rate=rate,
            )
            div_adj[sub_pos] = np.minimum(adj_sub, div[sub_pos])

    # 2. Co-placer PLACE pool: exact JRA K_r surplus-sharing dilution
    m_pl = pools_hit == "PLACE"
    if m_pl.any():
        pl_pos = np.flatnonzero(m_pl)
        r_pl = float(lft.POOL_RATES["PLACE"])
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


def prepare_playable_shortlist_oof(
    df: pd.DataFrame,
    *,
    decision: str,
    quarters: Sequence[str],
    base_margin: float = DEFAULT_BASE_MARGIN,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    cell_prior_weight: float = DEFAULT_CELL_PRIOR_WEIGHT,
    cell_prior_mean: float = DEFAULT_CELL_PRIOR_MEAN,
    post_prior_weight: float = DEFAULT_POST_PRIOR_WEIGHT,
    base_se_precision: float = DEFAULT_BASE_SE_PRECISION,
) -> pd.DataFrame:
    """Select the playable top-candidate shortlist per `(race_id, pool)` (up to `max_win_dutch`
    WIN overlays and top-1 `{BRACKET_QUINELLA, PLACE, QUINELLA}` clearing
    `ev_cal >= 1 + base_margin` and `conf_dml > 0`), and fit strictly prior-quarter (`< q`)
    Empirical-Bayes `(pool, sub_regime)` shrunk return `top_cell_shrunk_ret_oof` plus
    `(pool, conviction_tier)` posterior `(ev_top_post, se_top_est)` on those playable top
    candidates alone."""
    if df.empty:
        return df.copy()
    lft.validate_locked_pools(df)
    mr.verify_causal_inputs(df)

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
    ev_cal = pd.to_numeric(df["ev_cal"], errors="coerce").to_numpy(dtype=float)
    sd_t = pd.to_numeric(df["sd_ticket"], errors="coerce").to_numpy(dtype=float)
    dml = pd.to_numeric(df["conf_dml"], errors="coerce").to_numpy(dtype=float)

    ok = (
        not_j
        & not_f
        & np.isfinite(ev_cal)
        & (ev_cal >= 1.0 + float(base_margin))
        & np.isfinite(sd_t)
        & (sd_t > 0.0)
        & np.isfinite(dml)
        & (dml > 0.0)
    )
    if not ok.any():
        out_empty = df.iloc[:0].copy()
        out_empty["top_cell_shrunk_ret_oof"] = pd.Series(dtype=float)
        out_empty["ev_top_post"] = pd.Series(dtype=float)
        out_empty["se_top_est"] = pd.Series(dtype=float)
        return out_empty

    sub = df.loc[ok].copy().reset_index(drop=True)
    sub["_sharpe"] = (sub["ev_cal"].to_numpy(float) - 1.0) / sub["sd_ticket"].to_numpy(float)
    sub = sub.sort_values(
        ["race_id", "pool", "_sharpe", "ev_cal", "ticket_key"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    ).drop_duplicates(["race_id", "pool", "ticket_key"], keep="first")
    rank_in_pool = sub.groupby(["race_id", "pool"], sort=False).cumcount().to_numpy(dtype=int)
    is_win = sub["pool"].astype(str).to_numpy() == "WIN"
    keep_rank = np.where(is_win, rank_in_pool < int(max_win_dutch), rank_in_pool < 1)
    short = sub.loc[keep_rank].drop(columns=["_sharpe"]).reset_index(drop=True)
    if short.empty:
        short["top_cell_shrunk_ret_oof"] = pd.Series(dtype=float)
        short["ev_top_post"] = pd.Series(dtype=float)
        short["se_top_est"] = pd.Series(dtype=float)
        return short

    # Ensure odds_eff_d, v_hat_pool, conviction_tier, and sub_regime exist
    if "odds_eff_d" not in short.columns:
        ev_r = pd.to_numeric(short["ev_raw"], errors="coerce").to_numpy(float)
        sd_s = short["sd_ticket"].to_numpy(float)
        short["odds_eff_d"] = np.maximum(
            1.1, (np.square(sd_s) + np.square(ev_r)) / np.maximum(ev_r, 0.05)
        )
    if "v_hat_pool" not in short.columns:
        fb_map = {
            "WIN": 180_000_000.0,
            "PLACE": 150_000_000.0,
            "QUINELLA": 60_000_000.0,
            "BRACKET_QUINELLA": 10_000_000.0,
        }
        short["v_hat_pool"] = np.array([fb_map[str(p)] for p in short["pool"]], dtype=float)
    if "conviction_tier" not in short.columns:
        short["conviction_tier"] = sd.TIER_MEDIUM
    if "sub_regime" not in short.columns:
        ct = (
            short["class_tier"].astype(str)
            if "class_tier" in short.columns
            else pd.Series("allowance_conditions", index=short.index)
        )
        sf = (
            short["surface"].astype(str)
            if "surface" in short.columns
            else pd.Series("turf", index=short.index)
        )
        short["sub_regime"] = ct + ":" + sf

    has_outcomes = ("hit" in short.columns) and ("dividend" in short.columns)
    if not has_outcomes:
        short["top_cell_shrunk_ret_oof"] = (
            pd.to_numeric(short["cell_shrunk_ret_oof"], errors="coerce")
            .fillna(cell_prior_mean)
            .to_numpy(float)
            if "cell_shrunk_ret_oof" in short.columns
            else np.full(len(short), float(cell_prior_mean), dtype=float)
        )
        short["ev_top_post"] = (
            pd.to_numeric(short["ev_post"], errors="coerce").fillna(short["ev_cal"]).to_numpy(float)
            if "ev_post" in short.columns
            else short["ev_cal"].to_numpy(float)
        )
        short["se_top_est"] = (
            pd.to_numeric(short["se_est"], errors="coerce").fillna(0.05).to_numpy(float)
            if "se_est" in short.columns
            else short["sd_ticket"].to_numpy(float) / np.sqrt(float(base_se_precision))
        )
        return short

    st_ok = (
        short["starter"].to_numpy(bool)
        if "starter" in short.columns
        else np.ones(len(short), dtype=bool)
    )
    rf_ok = (
        ~short["refunded"].fillna(False).to_numpy(bool)
        if "refunded" in short.columns
        else np.ones(len(short), dtype=bool)
    )
    active_settled = st_ok & rf_ok
    gross_1 = np.zeros(len(short), dtype=float)
    if active_settled.any():
        gross_1[active_settled] = (
            settle_dynamic_tickets(
                short.loc[active_settled],
                stake_yen=100.0,
                single_ticket_prior=True,
            )
            / 100.0
        )

    q_col = short["quarter"].astype(str).to_numpy()
    p_col = short["pool"].astype(str).to_numpy()
    sr_col = short["sub_regime"].astype(str).to_numpy()
    tr_col = short["conviction_tier"].astype(str).to_numpy()
    ev_c_col = short["ev_cal"].to_numpy(float)
    sd_col = short["sd_ticket"].to_numpy(float)

    top_cell_ret = np.full(len(short), float(cell_prior_mean), dtype=float)
    ev_top_post = ev_c_col.copy()
    se_top_est = sd_col / np.sqrt(float(base_se_precision))

    ordered_qs = sorted({str(q) for q in quarters} | set(q_col.tolist()))
    for q in ordered_qs:
        cur_q = q_col == q
        if not cur_q.any():
            continue
        pri_q = (q_col < q) & active_settled

        for pool in LOCKED_POOLS:
            cur_p = cur_q & (p_col == pool)
            if not cur_p.any():
                continue
            pri_p = pri_q & (p_col == pool)

            # 1. Top-candidate (pool, sub_regime) Empirical-Bayes shrunk return (< q only)
            for s_reg in np.unique(sr_col[cur_p]):
                m_cur_sr = cur_p & (sr_col == s_reg)
                m_pri_sr = pri_p & (sr_col == s_reg)
                n_sr = int(m_pri_sr.sum())
                if n_sr > 0:
                    mean_100 = 100.0 * float(np.mean(gross_1[m_pri_sr]))
                    top_cell_ret[m_cur_sr] = (
                        n_sr * mean_100 + float(cell_prior_weight) * float(cell_prior_mean)
                    ) / (n_sr + float(cell_prior_weight))
                else:
                    top_cell_ret[m_cur_sr] = float(cell_prior_mean)

            # 2. Top-candidate (pool, conviction_tier) Empirical-Bayes EV posterior & epistemic SE
            for t_lbl in np.unique(tr_col[cur_p]):
                m_cur_t = cur_p & (tr_col == t_lbl)
                m_pri_t = pri_p & (tr_col == t_lbl)
                n_t = int(m_pri_t.sum())
                if n_t > 0:
                    sum_g = float(np.sum(gross_1[m_pri_t]))
                    sum_e = float(np.sum(ev_c_col[m_pri_t]))
                    eta = float(
                        np.clip(
                            (sum_g + float(post_prior_weight)) / (sum_e + float(post_prior_weight)),
                            0.50,
                            1.35,
                        )
                    )
                else:
                    eta = 1.0
                ev_top_post[m_cur_t] = np.clip(ev_c_col[m_cur_t] * eta, 0.05, 1.85)
                se_top_est[m_cur_t] = sd_col[m_cur_t] / np.sqrt(
                    float(base_se_precision) + 2.0 * float(n_t)
                )

    short["top_cell_shrunk_ret_oof"] = top_cell_ret
    short["ev_top_post"] = ev_top_post
    short["se_top_est"] = se_top_est
    return short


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
    np.fill_diagonal(corr, 1.0)
    vals, vecs = np.linalg.eigh(corr)
    if float(vals.min()) < 1e-6:
        corr = (vecs * np.maximum(vals, 1e-6)) @ vecs.T
        d_inv = 1.0 / np.sqrt(np.maximum(np.diag(corr), 1e-12))
        corr = corr * np.outer(d_inv, d_inv)
        np.fill_diagonal(corr, 1.0)
    return corr * np.outer(sd_arr, sd_arr)


def solve_race_stakes_yen(
    cands: pd.DataFrame,
    *,
    prior_tickets: pd.DataFrame | None = None,
    ord_card: cp.RaceOrderingCard | None = None,
    precomputed_cov: np.ndarray | None = None,
    policy: str = POLICY_CONCAVE_KELLY_MODERATE,
    kappa_lcb: float = 0.0,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
) -> np.ndarray:
    """Solve on-the-fly ticket stakes `s in {0, 100, 200, ..., 10000}^m` for one race pass (`T-3`
    or `BET`), holding any committed `prior_tickets` (`s_{T-3}`) strictly fixed."""
    if policy not in POLICIES:
        raise ValueError(f"unknown staking policy: {policy!r}")
    m = len(cands)
    if m == 0:
        return np.zeros(0, dtype=int)
    lft.validate_locked_pools(cands)

    # Extract LCB gross expected return R_lcb, epistemic SE, proven-cell OOF return, and pool depth
    se_arr = (
        pd.to_numeric(cands["se_top_est"], errors="coerce").fillna(0.04).to_numpy(float)
        if "se_top_est" in cands.columns
        else (
            pd.to_numeric(cands["se_est"], errors="coerce").fillna(0.04).to_numpy(float)
            if "se_est" in cands.columns
            else np.full(m, 0.04, dtype=float)
        )
    )
    if "r_lcb" in cands.columns:
        r_lcb = pd.to_numeric(cands["r_lcb"], errors="coerce").to_numpy(float)
    else:
        ev_col = "ev_top_post" if "ev_top_post" in cands.columns else "ev_post"
        ev_base = (
            pd.to_numeric(cands[ev_col], errors="coerce").to_numpy(float)
            if ev_col in cands.columns
            else pd.to_numeric(cands["ev_cal"], errors="coerce").to_numpy(float)
        )
        r_lcb = ev_base - float(kappa_lcb) * se_arr

    cell_col = (
        "top_cell_shrunk_ret_oof"
        if "top_cell_shrunk_ret_oof" in cands.columns
        else "cell_shrunk_ret_oof"
    )
    cell_ret = (
        pd.to_numeric(cands[cell_col], errors="coerce").to_numpy(float)
        if cell_col in cands.columns
        else np.full(m, float(DEFAULT_CELL_PRIOR_MEAN), dtype=float)
    )
    dml_arr = (
        pd.to_numeric(cands["conf_dml"], errors="coerce").to_numpy(float)
        if "conf_dml" in cands.columns
        else np.ones(m, dtype=float)
    )
    sd_arr = pd.to_numeric(cands["sd_ticket"], errors="coerce").to_numpy(float)
    not_j = (
        ~cands["is_jump"].fillna(False).to_numpy(bool)
        if "is_jump" in cands.columns
        else np.ones(m, dtype=bool)
    )
    not_f = (
        ~cands["floor_bound"].fillna(False).to_numpy(bool)
        if "floor_bound" in cands.columns
        else np.ones(m, dtype=bool)
    )

    eligible = (
        not_j
        & not_f
        & np.isfinite(r_lcb)
        & (r_lcb > 1.0)
        & np.isfinite(cell_ret)
        & (cell_ret > 100.0)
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

    elig_idx = np.flatnonzero(eligible)
    sharpe_elig = (r_lcb[elig_idx] - 1.0) / sd_arr[elig_idx]
    order_within_elig = np.argsort(-sharpe_elig, kind="mergesort")
    active_cand_idx = elig_idx[order_within_elig[:rem_slots]]
    m_act = len(active_cand_idx)

    # Effective decision-time crowd backing w_i on each candidate combination
    pools_act = cands["pool"].astype(str).to_numpy()[active_cand_idx]
    v_hat_act = np.maximum(
        100_000.0,
        pd.to_numeric(cands["v_hat_pool"], errors="coerce")
        .fillna(50_000_000.0)
        .to_numpy(float)[active_cand_idx],
    )
    odds_act = np.maximum(
        1.1,
        pd.to_numeric(cands["odds_eff_d"], errors="coerce")
        .fillna(4.0)
        .to_numpy(float)[active_cand_idx],
    )
    if ord_card is not None and ord_card.k_places >= 1:
        k_pl_card = int(ord_card.k_places)
    elif "k_places" in cands.columns:
        k_pl_card = int(max(1, pd.to_numeric(cands["k_places"], errors="coerce").fillna(3).iloc[0]))
    else:
        k_pl_card = 3

    w_act = np.empty(m_act, dtype=float)
    for idx_k in range(m_act):
        p_k = str(pools_act[idx_k])
        rate_k = float(lft.POOL_RATES[p_k])
        div_k = float(k_pl_card) if p_k == "PLACE" else 1.0
        w_act[idx_k] = (rate_k / div_k) * v_hat_act[idx_k] / odds_act[idx_k]

    r_act = r_lcb[active_cand_idx]
    se_act = se_arr[active_cand_idx]

    # Deterministic tiered conviction policy capped by positive marginal concave price impact
    if policy == POLICY_TIERED_CONVICTION:
        tiers_act = (
            cands["conviction_tier"].astype(str).to_numpy()[active_cand_idx]
            if "conviction_tier" in cands.columns
            else np.full(m_act, sd.TIER_MEDIUM, dtype=object)
        )
        prior_pools = (
            set(prior_active["pool"].astype(str).tolist())
            if prior_active is not None and n_p > 0
            else set()
        )
        n_distinct_pools = len(prior_pools | set(pools_act.tolist()))
        boost = 1.4 if n_distinct_pools >= 2 else 1.0

        stakes_out = np.zeros(m, dtype=int)
        for idx_k in range(m_act):
            base_s = float(TIER_BASE_STAKES_YEN.get(str(tiers_act[idx_k]), 2_000))
            if base_s <= 0.0:
                continue
            target_s = int(
                min(
                    MAX_STAKE_YEN,
                    max(MIN_STAKE_YEN, round((base_s * boost) / STAKE_STEP_YEN) * STAKE_STEP_YEN),
                )
            )
            gain_curve = STAKE_GRID_YEN * (
                r_act[idx_k] / (1.0 + STAKE_GRID_YEN / w_act[idx_k]) - 1.0
            )
            cap_s = int(STAKE_GRID_YEN[int(np.argmax(gain_curve))])
            s_final = min(target_s, cap_s)
            stakes_out[active_cand_idx[idx_k]] = s_final if s_final >= MIN_STAKE_YEN else 0
        return stakes_out

    # Build joint total return covariance Omega = Sigma_race + diag(se^2) over [prior; active_cands]
    act_sub = cands.iloc[active_cand_idx][["pool", "ticket_key", "sd_ticket"]].reset_index(
        drop=True
    )
    if precomputed_cov is not None:
        # precomputed_cov is indexed over [prior_tickets (all passed); cands (all m)]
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
        combined_t = (
            pd.concat(
                [prior_active[["pool", "ticket_key", "sd_ticket"]], act_sub],
                ignore_index=True,
            )
            if prior_active is not None and n_p > 0
            else act_sub
        )
        if ord_card is not None:
            cov, _ = cp.ticket_covariance_race(
                combined_t,
                u=ord_card.u,
                gammas=ord_card.gammas,
                horse_ids=ord_card.horse_ids,
                horse_nos=ord_card.horse_nos,
                brackets=ord_card.brackets,
                k_places=ord_card.k_places,
            )
        else:
            cov = _fallback_ticket_covariance(combined_t)

    se_prior = (
        (
            pd.to_numeric(prior_active["se_top_est"], errors="coerce").fillna(0.04).to_numpy(float)
            if "se_top_est" in prior_active.columns
            else (
                pd.to_numeric(prior_active["se_est"], errors="coerce").fillna(0.04).to_numpy(float)
                if "se_est" in prior_active.columns
                else np.full(n_p, 0.04, dtype=float)
            )
        )
        if prior_active is not None and n_p > 0
        else np.empty(0, dtype=float)
    )
    se_full = np.concatenate([se_prior, se_act])
    omega = cov + np.diag(np.square(se_full))

    s_full = np.zeros(n_p + m_act, dtype=float)
    if prior_active is not None and n_p > 0:
        s_full[:n_p] = pd.to_numeric(prior_active["stake_yen"], errors="coerce").to_numpy(float)

    # D19 flat-¥1,000 comparator on positive concave-covariance marginal utility candidates
    if policy == POLICY_FLAT_1000:
        s_unit = float(FLAT_COMP_STAKE_YEN)
        tau_flat = float(moderate_risk_scale_yen)
        for idx_k in range(m_act):
            pos_f = n_p + idx_k
            gain_1k = s_unit * (r_act[idx_k] / (1.0 + s_unit / w_act[idx_k]) - 1.0)
            cross_1k = float(np.dot(omega[pos_f, :], s_full))
            pen_1k = (0.5 / tau_flat) * (
                omega[pos_f, pos_f] * (s_unit * s_unit) + 2.0 * s_unit * cross_1k
            )
            if gain_1k - pen_1k > 0.0:
                s_full[pos_f] = s_unit
        stakes_out = np.zeros(m, dtype=int)
        for idx_k in range(m_act):
            stakes_out[active_cand_idx[idx_k]] = int(round(s_full[n_p + idx_k]))
        return stakes_out

    # Exact cyclic ¥100-grid coordinate ascent for concave_kelly_moderate / concave_kelly_aggressive
    tau = (
        float(moderate_risk_scale_yen)
        if policy == POLICY_CONCAVE_KELLY_MODERATE
        else float(aggressive_risk_scale_yen)
    )
    inv_2tau = 0.5 / tau
    grid_sq = STAKE_GRID_YEN * STAKE_GRID_YEN
    gain_mat = STAKE_GRID_YEN[None, :] * (
        r_act[:, None] / (1.0 + STAKE_GRID_YEN[None, :] / w_act[:, None]) - 1.0
    )

    for _sweep in range(12):
        changed = False
        for idx_k in range(m_act):
            pos_f = n_p + idx_k
            old_s = s_full[pos_f]
            cross_k = float(np.dot(omega[pos_f, :], s_full) - omega[pos_f, pos_f] * old_s)
            pen_vec = inv_2tau * (omega[pos_f, pos_f] * grid_sq + (2.0 * cross_k) * STAKE_GRID_YEN)
            obj_vec = gain_mat[idx_k] - pen_vec
            new_s = float(STAKE_GRID_YEN[int(np.argmax(obj_vec))])
            if new_s != old_s:
                s_full[pos_f] = new_s
                changed = True
        if not changed:
            break

    stakes_out = np.zeros(m, dtype=int)
    for idx_k in range(m_act):
        stakes_out[active_cand_idx[idx_k]] = int(round(s_full[n_p + idx_k]))
    return stakes_out


def _precompute_race_pass_tables(
    shortlist_by_decision: Mapping[str, pd.DataFrame],
    ord_lookup: Mapping[str, Mapping[str, cp.RaceOrderingCard]],
    *,
    scored_quarters: Sequence[str],
) -> tuple[
    list[str],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Pre-group per-race `T-3` (`WIN`, `BRACKET_QUINELLA`) and `BET` (`PLACE`, `QUINELLA`)
    playable shortlists and precompute causal `T-3` (using `T-3` cards ONLY) and `BET` `Sigma_race`
    matrices once across all 12 staking variants."""
    q_set = {str(q) for q in scored_quarters}
    t3_df = shortlist_by_decision["T-3"]
    bet_df = shortlist_by_decision["BET"]
    lft.validate_locked_pools(t3_df)
    lft.validate_locked_pools(bet_df)
    mr.verify_causal_inputs(t3_df)
    mr.verify_causal_inputs(bet_df)

    t3_pass = t3_df[
        t3_df["quarter"].astype(str).isin(q_set)
        & t3_df["pool"].astype(str).isin(set(T3_PASS_POOLS))
    ].reset_index(drop=True)
    bet_pass = bet_df[
        bet_df["quarter"].astype(str).isin(q_set)
        & bet_df["pool"].astype(str).isin(set(BET_PASS_POOLS))
    ].reset_index(drop=True)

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

    return active_rids, t3_by_r, bet_by_r, t3_cov_map, bet_cov_map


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
    max_tickets: int = DEFAULT_MAX_TICKETS,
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
            s_t3 = solve_race_stakes_yen(
                g_t3,
                prior_tickets=None,
                ord_card=t3_cards.get(rid),
                precomputed_cov=t3_cov_map.get(rid),
                policy=policy,
                kappa_lcb=kappa_lcb,
                max_tickets=max_tickets,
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
            s_bet = solve_race_stakes_yen(
                g_bet,
                prior_tickets=committed_t3,
                ord_card=bet_cards.get(rid) or t3_cards.get(rid),
                precomputed_cov=bet_cov_map.get(rid),
                policy=policy,
                kappa_lcb=kappa_lcb,
                max_tickets=max_tickets,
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
        empty = pd.DataFrame(columns=[*template_cols, "stake_yen", "pass_horizon"])
        return empty
    out = pd.concat(chosen_chunks, ignore_index=True)
    return out.sort_values(
        ["race_date", "race_id", "pass_horizon", "pool", "ticket_key"],
        kind="mergesort",
    ).reset_index(drop=True)


def route_and_size_dynamic(
    shortlist_by_decision: Mapping[str, pd.DataFrame],
    ord_lookup: Mapping[str, Mapping[str, cp.RaceOrderingCard]],
    *,
    policy: str,
    kappa_lcb: float,
    scored_quarters: Sequence[str],
    max_tickets: int = DEFAULT_MAX_TICKETS,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
) -> pd.DataFrame:
    """Causally route and size `¥100–¥10,000` stakes on `T-3` (`WIN`, `BRACKET_QUINELLA`) then
    `BET` (`PLACE`, `QUINELLA`) holding committed `T-3` stakes fixed."""
    active_rids, t3_by_r, bet_by_r, t3_cov_map, bet_cov_map = _precompute_race_pass_tables(
        shortlist_by_decision,
        ord_lookup,
        scored_quarters=scored_quarters,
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
        max_tickets=max_tickets,
        moderate_risk_scale_yen=moderate_risk_scale_yen,
        aggressive_risk_scale_yen=aggressive_risk_scale_yen,
        template_cols=shortlist_by_decision["BET"].columns,
    )


def _summarise_dynamic_staking(
    picked: pd.DataFrame,
    *,
    total_races: int,
    boot: Mapping[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    n_bets = len(picked)
    if n_bets == 0:
        return (
            {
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
            },
            np.zeros(0, dtype=float),
        )

    rec = settle_dynamic_tickets(picked)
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

    # Daily Yen P&L diagnostics across chronological active race days
    day_key = pd.to_datetime(picked["race_date"]).dt.date
    day_df = (
        pd.DataFrame({"day": day_key, "st": st, "net": rec - st}).groupby("day", sort=True).sum()
    )
    n_days = len(day_df)
    daily_net = day_df["net"].to_numpy(dtype=float)
    daily_st = day_df["st"].to_numpy(dtype=float)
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

    q10, q50, q90 = np.quantile(st, [0.10, 0.50, 0.90])
    return (
        {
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
        },
        rec,
    )


def _compute_conviction_and_subregime_profiles(
    selected_by_variant: Mapping[str, pd.DataFrame],
    shortlist_by_decision: Mapping[str, pd.DataFrame],
    *,
    recommended_variant: str,
    scored_quarters: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    conv_rows: list[dict[str, Any]] = []
    target_vs = list(
        dict.fromkeys(
            [
                recommended_variant,
                variant_name(POLICY_FLAT_1000, 0.5),
                variant_name(POLICY_CONCAVE_KELLY_MODERATE, 0.5),
                variant_name(POLICY_CONCAVE_KELLY_AGGRESSIVE, 0.5),
            ]
        )
    )
    for v in target_vs:
        df_v = selected_by_variant.get(v)
        if df_v is None or df_v.empty:
            continue
        work = df_v.copy()
        work["_rec"] = settle_dynamic_tickets(work)
        for (pool, tier), grp in work.groupby(["pool", "conviction_tier"], sort=True):
            st_s = float(grp["stake_yen"].sum())
            rc_s = float(grp["_rec"].sum())
            conv_rows.append(
                {
                    "variant": str(v),
                    "pool": str(pool),
                    "conviction_tier": str(tier),
                    "n_bets": len(grp),
                    "mean_stake_yen": float(grp["stake_yen"].mean()),
                    "max_stake_yen": float(grp["stake_yen"].max()),
                    "staked_yen": st_s,
                    "received_yen": rc_s,
                    "net_profit_yen": rc_s - st_s,
                    "return_per_100": 100.0 * rc_s / st_s if st_s > 0 else np.nan,
                }
            )

    # Sub-regime allocation table for recommended variant vs total playable shortlist candidates
    q_set = {str(q) for q in scored_quarters}
    natural_short = pd.concat(
        [
            shortlist_by_decision["T-3"][
                shortlist_by_decision["T-3"]["quarter"].astype(str).isin(q_set)
                & shortlist_by_decision["T-3"]["pool"].astype(str).isin(set(T3_PASS_POOLS))
            ],
            shortlist_by_decision["BET"][
                shortlist_by_decision["BET"]["quarter"].astype(str).isin(q_set)
                & shortlist_by_decision["BET"]["pool"].astype(str).isin(set(BET_PASS_POOLS))
            ],
        ],
        ignore_index=True,
    )
    rec_df = selected_by_variant.get(recommended_variant)
    rec_settled = pd.DataFrame()
    if rec_df is not None and not rec_df.empty:
        rec_settled = rec_df.copy()
        rec_settled["_rec"] = settle_dynamic_tickets(rec_settled)

    sub_rows: list[dict[str, Any]] = []
    if not natural_short.empty:
        for (pool, s_reg), grp_all in natural_short.groupby(["pool", "sub_regime"], sort=True):
            if not rec_settled.empty:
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
                    "recommended_variant": recommended_variant,
                    "pool": str(pool),
                    "sub_regime": str(s_reg),
                    "n_shortlist_overlays": len(grp_all),
                    "mean_top_cell_oof_ret": float(grp_all["top_cell_shrunk_ret_oof"].mean()),
                    "n_backed_bets": len(g_sel),
                    "mean_stake_yen": float(g_sel["stake_yen"].mean()) if not g_sel.empty else 0.0,
                    "staked_yen": st_s,
                    "received_yen": rc_s,
                    "net_profit_yen": rc_s - st_s,
                    "return_per_100": 100.0 * rc_s / st_s if st_s > 0 else np.nan,
                }
            )

    return pd.DataFrame(conv_rows), pd.DataFrame(sub_rows)


def record_params(
    spec: Mapping[str, Any],
    *,
    policy: str,
    kappa_lcb: float,
) -> dict[str, Any]:
    return {
        "pool": MULTIPOOL,
        "policy": str(policy),
        "kappa_lcb": float(kappa_lcb),
        "min_stake_yen": int(spec["min_stake_yen"]),
        "max_stake_yen": int(spec["max_stake_yen"]),
        "horizon": "T-3_then_BET",
        "leaderboard": {
            "kind": "model",
            "pool": MULTIPOOL,
            "rule": (
                f"dynamic ¥{int(spec['min_stake_yen'])}-¥{int(spec['max_stake_yen'])} "
                f"locked-4-pool {policy} (T-3_then_BET, kappa_lcb={float(kappa_lcb):.1f})"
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
    pools: Sequence[str] = LOCKED_POOLS,
    policies: Sequence[str] = POLICIES,
    kappa_lcbs: Sequence[float] = DEFAULT_KAPPA_LCBS,
    min_stake_yen: int = MIN_STAKE_YEN,
    max_stake_yen: int = MAX_STAKE_YEN,
    stake_step_yen: int = STAKE_STEP_YEN,
    base_margin: float = DEFAULT_BASE_MARGIN,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    max_win_dutch: int = DEFAULT_MAX_WIN_DUTCH,
    moderate_risk_scale_yen: float = MODERATE_RISK_SCALE_YEN,
    aggressive_risk_scale_yen: float = AGGRESSIVE_RISK_SCALE_YEN,
    cell_prior_weight: float = DEFAULT_CELL_PRIOR_WEIGHT,
    cell_prior_mean: float = DEFAULT_CELL_PRIOR_MEAN,
    post_prior_weight: float = DEFAULT_POST_PRIOR_WEIGHT,
    base_se_precision: float = DEFAULT_BASE_SE_PRECISION,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if not quarters:
        raise ValueError("quarters must be non-empty")
    v_specs = all_variant_specs(policies=policies, kappa_lcbs=kappa_lcbs)
    rules = [variant_name(pol, kap) for pol, kap in v_specs]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3", "BET"],
        "quarters": [str(q) for q in quarters],
        "scored_quarters": [str(q) for q in quarters],
        "pools": [str(p) for p in pools],
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "policies": [str(p) for p in policies],
        "kappa_lcbs": [float(k) for k in kappa_lcbs],
        "min_stake_yen": int(min_stake_yen),
        "max_stake_yen": int(max_stake_yen),
        "stake_step_yen": int(stake_step_yen),
        "base_margin": float(base_margin),
        "max_tickets": int(max_tickets),
        "max_win_dutch": int(max_win_dutch),
        "moderate_risk_scale_yen": float(moderate_risk_scale_yen),
        "aggressive_risk_scale_yen": float(aggressive_risk_scale_yen),
        "cell_prior_weight": float(cell_prior_weight),
        "cell_prior_mean": float(cell_prior_mean),
        "post_prior_weight": float(post_prior_weight),
        "base_se_precision": float(base_se_precision),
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


def _choose_recommended(returns_df: pd.DataFrame) -> dict[str, Any]:
    fallback = {
        "variant": variant_name(POLICY_CONCAVE_KELLY_MODERATE, 0.5),
        "policy": POLICY_CONCAVE_KELLY_MODERATE,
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

    # Prefer dynamic policies when profitable; rank by risk-adjusted daily Yen growth
    # (mean_daily_net_profit_yen * max(daily_pnl_sharpe, 0.01)), then D7 lower bound `lo`.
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
) -> DynamicStakingResult:
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    policies = [str(p) for p in spec["policies"]]
    kappa_lcbs = [float(k) for k in spec["kappa_lcbs"]]
    base_margin = float(spec["base_margin"])
    max_tickets = int(spec["max_tickets"])
    max_win_dutch = int(spec["max_win_dutch"])
    mod_scale = float(spec["moderate_risk_scale_yen"])
    agg_scale = float(spec["aggressive_risk_scale_yen"])
    cell_pw = float(spec["cell_prior_weight"])
    cell_pm = float(spec["cell_prior_mean"])
    post_pw = float(spec["post_prior_weight"])
    base_se_prec = float(spec["base_se_precision"])
    boot = spec["bootstrap"]

    # Universe denominator across all scored development races before shortlist filtering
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

    shortlists: dict[str, pd.DataFrame] = {}
    for dec in ("T-3", "BET"):
        say(f"[#1365] building top-candidate OOF proven-cell & posterior shortlist at {dec}")
        shortlists[dec] = prepare_playable_shortlist_oof(
            candidates_by_decision[dec],
            decision=dec,
            quarters=quarters,
            base_margin=base_margin,
            max_win_dutch=max_win_dutch,
            cell_prior_weight=cell_pw,
            cell_prior_mean=cell_pm,
            post_prior_weight=post_pw,
            base_se_precision=base_se_prec,
        )

    ord_lookup = cp.precompute_race_ordering_lookup(ordering_by_decision)
    say("[#1365] precomputing causal per-race T-3 and BET Sigma_race covariance tables")
    active_rids, t3_by_r, bet_by_r, t3_cov_map, bet_cov_map = _precompute_race_pass_tables(
        shortlists,
        ord_lookup,
        scored_quarters=scored_quarters,
    )

    ret_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    per_variant_race_loss: dict[str, pd.Series] = {}
    selected_by_v: dict[str, pd.DataFrame] = {}

    for pol, kap in all_variant_specs(policies=policies, kappa_lcbs=kappa_lcbs):
        v_name = variant_name(pol, kap)
        say(f"[#1365] solving & settling dynamic stakes for {v_name}")
        picked = _route_from_precomputed(
            active_rids,
            t3_by_r,
            bet_by_r,
            t3_cov_map,
            bet_cov_map,
            ord_lookup,
            policy=pol,
            kappa_lcb=kap,
            max_tickets=max_tickets,
            moderate_risk_scale_yen=mod_scale,
            aggressive_risk_scale_yen=agg_scale,
            template_cols=shortlists["BET"].columns,
        )
        selected_by_v[v_name] = picked
        summ, rec_arr = _summarise_dynamic_staking(picked, total_races=total_races, boot=boot)
        ret_rows.append(
            {
                "policy": pol,
                "kappa_lcb": kap,
                "variant": v_name,
                **summ,
            }
        )

        if picked.empty:
            per_variant_race_loss[v_name] = pd.Series(0.0, index=all_rids)
        else:
            st_arr = picked["stake_yen"].to_numpy(dtype=float)
            loss_s = (
                pd.Series(st_arr - rec_arr)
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
                components={
                    "model": "dynamic_staking",
                    "policy": pol,
                },
                params=record_params(spec, policy=pol, kappa_lcb=kap),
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
    rec_choice = _choose_recommended(ret_df)
    conv_prof, sub_alloc = _compute_conviction_and_subregime_profiles(
        selected_by_v,
        shortlists,
        recommended_variant=str(rec_choice["variant"]),
        scored_quarters=scored_quarters,
    )

    return DynamicStakingResult(
        returns=ret_df,
        conviction_stake_profile=conv_prof,
        subregime_allocation=sub_alloc,
        spa=spa_res,
        stepm=stepm_res,
        recommended=rec_choice,
        shortlist_by_decision=shortlists,
        selected_by_variant=selected_by_v,
        variant_count=registry.family_size(fam_id),
    )
