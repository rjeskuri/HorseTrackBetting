"""Conviction tiers, sub-regime OOF gating, and within-pool Sigma_race dutching (#1364, epic #1185).

Locked 4-pool candidate universe (owner decision 2026-12-10):
- `WIN` (80.0% payout rate, Pass 1 `T-3`)
- `BRACKET_QUINELLA` (枠連, 77.5% payout rate, Pass 1 `T-3`, `¥1,000` capacity dilution)
- `PLACE` (80.0% payout rate, Pass 2 `BET`)
- `QUINELLA` (馬連, 77.5% payout rate, Pass 2 `BET`)
(`WIDE`, `TRIO`, and `FORECAST` are strictly excluded.)

Components:
1. Continuous conviction grading (`conf_dml`, `#1307` Ridge-vs-GBM OOF margin agreement
   `agree_score`, and `#1358` horizon-matched flow alignment `flow_align`) fitted strictly on prior
   quarters `< k`, partitioning tickets into `neg_dml`, `low`, `medium`, and `high` conviction
   tiers and fitting Empirical-Bayes posterior expected return & estimation SE `(ev_post, se_est)`.
2. Granular `Newcomer (新馬)` vs `Maiden (未勝利)` x debut-share x surface sub-regime decomposition
   (`newcomer_0start:{turf,dirt}`, `maiden_high_debut:{turf,dirt}`,
   `maiden_experienced:{turf,dirt}`, `allowance_conditions:{turf,dirt}`, `open_graded:{turf,dirt}`)
   with strictly prior-quarter (`< k`) Empirical-Bayes shrunk OOF cell return `cell_shrunk_ret_oof`
   so `oof_proven_cells` causally gates out chronic `< 100` cells without test-fold peeking.
3. Generalized within-pool multi-betting ("dutching" up to 3 tickets per pool under exact top-3
   Plackett-Luce `Sigma_race` covariance, capturing negative cross-ticket covariance for mutually
   exclusive `WIN` overlays and exact multi-ticket pool dilution at settlement) across a compact
   12-variant family (`2 cell gates x 3 within-pool modes x 2 margins m in {0.03, 0.06}`).
4. Enriched causal OOF candidate export (`EXPORT_COLUMNS`, zero outcome columns) feeding `#1365`'s
   dynamic `¥100–¥10,000` concave-impact covariance staking optimizer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval import snooping
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1364
FAMILY_ID = "japan-subregime-dutching-v1"
HYPOTHESIS_ID = "E1364"
STAKE = wr.STAKE
CAPACITY_STAKE_YEN = lft.WAKU_CAPACITY_STAKE

LOCKED_POOLS = lft.LOCKED_POOLS
MULTIPOOL = lft.MULTIPOOL
T3_PASS_POOLS = lft.T3_PASS_POOLS
BET_PASS_POOLS = lft.BET_PASS_POOLS

ALL_FLAT = "all_flat"
OOF_PROVEN_CELLS = "oof_proven_cells"
CELL_GATES = (ALL_FLAT, OOF_PROVEN_CELLS)

MAX1_PER_POOL = "max1_per_pool"
DUTCH_WIN3_OTHER1 = "dutch_win3_other1"
DUTCH_ALL_UP_TO3 = "dutch_all_up_to3"
POOL_MODES = (MAX1_PER_POOL, DUTCH_WIN3_OTHER1, DUTCH_ALL_UP_TO3)

DEFAULT_MARGINS = (0.03, 0.06)
DEFAULT_LAMBDA_VAR = 0.0004
DEFAULT_UTILITY_MARGIN_RATIO = 0.75
DEFAULT_MAX_TICKETS = 4
DEFAULT_CELL_PRIOR_WEIGHT = 50.0
DEFAULT_CELL_PRIOR_MEAN = 100.5
DEFAULT_POST_PRIOR_WEIGHT = 60.0
BLOCK_SIZE = 5
STEPM_FWER = 0.05

TIER_NEG_DML = "neg_dml"
TIER_LOW = "low"
TIER_MEDIUM = "medium"
TIER_HIGH = "high"
CONVICTION_TIERS = (TIER_NEG_DML, TIER_LOW, TIER_MEDIUM, TIER_HIGH)

EXPORT_COLUMNS = (
    "race_id",
    "race_date",
    "quarter",
    "train_end_quarter",
    "meeting_id",
    "class_tier",
    "surface",
    "sub_regime",
    "pool",
    "ticket_key",
    "horse_ids",
    "q_pool_d",
    "odds_eff_d",
    "v_hat_pool",
    "ev_raw",
    "ev_cal",
    "ev_post",
    "se_est",
    "sd_ticket",
    "conf_dml",
    "agree_score",
    "flow_align",
    "conviction_score",
    "conviction_tier",
    "cell_shrunk_ret_oof",
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class SubregimeDutchingResult:
    returns: pd.DataFrame
    conviction_diagnostics: pd.DataFrame
    subregime_diagnostics: pd.DataFrame
    dutching_mix: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    enriched_by_decision: dict[str, pd.DataFrame]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


def classify_sub_regime(race_class: object, surface: object, debut_share: float) -> str:
    """Classify a flat JRA race at decision time into fine class x experience x surface cells."""
    s_raw = str(race_class or "").strip().lower()
    tokens = set(s_raw.split())
    surf_raw = str(surface or "").strip().lower()
    surf = "turf" if ("turf" in surf_raw or "芝" in surf_raw) else "dirt"
    d_sh = float(debut_share) if debut_share is not None and np.isfinite(debut_share) else 0.0

    if any(k in s_raw for k in ("new", "debut", "新馬", "メイクデビュー")) or (
        any(k in s_raw for k in ("maiden", "未勝利")) and d_sh >= 0.999
    ):
        return f"newcomer_0start:{surf}"
    if any(k in s_raw for k in ("maiden", "未勝利")):
        return f"maiden_high_debut:{surf}" if d_sh > 0.0 else f"maiden_experienced:{surf}"
    if "l" in tokens or any(
        k in s_raw for k in ("open", "g1", "g2", "g3", "listed", "op", "オープン", "重賞")
    ):
        return f"open_graded:{surf}"
    return f"allowance_conditions:{surf}"


def _zscore_with_prior(
    vals: np.ndarray,
    prior_vals: np.ndarray,
) -> np.ndarray:
    fin_p = prior_vals[np.isfinite(prior_vals)]
    if len(fin_p) >= 10:
        mu = float(np.mean(fin_p))
        sd_v = float(np.std(fin_p, ddof=1))
        if not np.isfinite(sd_v) or sd_v < 1e-6:
            sd_v = 1.0
    else:
        mu, sd_v = 0.0, 1.0
    z = np.where(np.isfinite(vals), (vals - mu) / sd_v, 0.0)
    return np.clip(z, -4.0, 4.0)


def settle_dutching_tickets(
    tickets: pd.DataFrame,
    *,
    stake: float = STAKE,
    capacity_stake: float = CAPACITY_STAKE_YEN,
    single_ticket_prior: bool = False,
) -> np.ndarray:
    """Settle routed playbook/dutching tickets at real JRA-VAN dividends, applying `¥1,000`
    capacity dilution on `BRACKET_QUINELLA` (with `n_combinations = 1` when `single_ticket_prior`
    is True for single-ticket OOF calibration targets, else exact per-race active WAKU count),
    matching `#1358`–`#1360` without double-flooring deep `WIN`/`PLACE`/`QUINELLA` dividends."""
    if tickets.empty:
        return np.zeros(0, dtype=float)
    lft.validate_locked_pools(tickets)
    st_val = float(stake)
    starter = tickets["starter"].to_numpy(dtype=bool)
    refunded = (
        tickets["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in tickets.columns
        else np.zeros(len(tickets), dtype=bool)
    )
    is_ref = (~starter) | refunded
    out = np.where(is_ref, st_val, 0.0)

    active_mask = ~is_ref
    rids_all = tickets["race_id"].astype(str).to_numpy()
    pools_all = tickets["pool"].astype(str).to_numpy()
    waku_counts: dict[str, int] = {}
    if not single_ticket_prior:
        is_act_waku = active_mask & (pools_all == "BRACKET_QUINELLA")
        for rid in rids_all[is_act_waku]:
            r_s = str(rid)
            waku_counts[r_s] = waku_counts.get(r_s, 0) + 1

    active_hit = active_mask & tickets["hit"].to_numpy(dtype=bool)
    if not active_hit.any():
        return out
    div = tickets["dividend"].to_numpy(dtype=float)[active_hit].copy()
    bad = (~np.isfinite(div)) | (div <= 0.0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} backed winning ticket(s) without a positive dividend")

    hit_rids = rids_all[active_hit]
    hit_pools = pools_all[active_hit]
    waku_hit = hit_pools == "BRACKET_QUINELLA"
    if waku_hit.any():
        p_yen = (
            tickets["pool_yen"].to_numpy(dtype=float)[active_hit][waku_hit]
            if "pool_yen" in tickets.columns
            else np.full(int(waku_hit.sum()), np.nan, dtype=float)
        )
        for fb_col in ("v_hat_pool", "v_hat"):
            if fb_col in tickets.columns:
                vh = tickets[fb_col].to_numpy(dtype=float)[active_hit][waku_hit]
                p_yen = np.where(np.isfinite(p_yen) & (p_yen > 0.0), p_yen, vh)
        bad_w = (~np.isfinite(p_yen)) | (p_yen <= 0.0)
        if bad_w.any():
            raise ValueError(
                f"{int(bad_w.sum())} winning WAKU ticket(s) lack positive pool_yen/v_hat_pool"
            )
        if single_ticket_prior:
            n_c = np.ones(int(waku_hit.sum()), dtype=float)
        else:
            n_c = np.array(
                [max(1, waku_counts.get(str(r), 1)) for r in hit_rids[waku_hit]],
                dtype=float,
            )
        div[waku_hit] = ee.adjust_realized_dividend(
            div[waku_hit],
            p_yen,
            stake=float(capacity_stake),
            n_combinations=n_c,
            payout_rate=lft.POOL_RATES["BRACKET_QUINELLA"],
        )

    out[active_hit] = div * (st_val / 100.0)
    return out


def enrich_candidates_oof(
    df: pd.DataFrame,
    *,
    decision: str,
    quarters: Sequence[str],
    cell_prior_weight: float = DEFAULT_CELL_PRIOR_WEIGHT,
    cell_prior_mean: float = DEFAULT_CELL_PRIOR_MEAN,
    post_prior_weight: float = DEFAULT_POST_PRIOR_WEIGHT,
) -> pd.DataFrame:
    """Attach strictly prior-quarter (`< q`) continuous `conviction_score`, `conviction_tier`,
    Empirical-Bayes posterior `(ev_post, se_est)`, and `(pool, sub_regime)` shrunk return
    `cell_shrunk_ret_oof` with zero look-ahead."""
    if df.empty:
        return df.copy()
    lft.validate_locked_pools(df)
    mr.verify_causal_inputs(df)

    work = df.copy().reset_index(drop=True)
    d_sign = -1.0 if str(decision) == "T-3" else 1.0
    raw_dlnq = (
        pd.to_numeric(work["delta_ln_q"], errors="coerce").to_numpy(dtype=float)
        if "delta_ln_q" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    work["flow_align"] = np.where(np.isfinite(raw_dlnq), d_sign * raw_dlnq, 0.0)
    if "agree_score" not in work.columns:
        work["agree_score"] = 0.0
    else:
        ag = pd.to_numeric(work["agree_score"], errors="coerce").to_numpy(dtype=float)
        work["agree_score"] = np.where(np.isfinite(ag), ag, 0.0)

    ev_raw_arr = pd.to_numeric(work["ev_raw"], errors="coerce").to_numpy(dtype=float)
    sd_arr = pd.to_numeric(work["sd_ticket"], errors="coerce").to_numpy(dtype=float)
    if "odds_eff_d" not in work.columns:
        work["odds_eff_d"] = np.maximum(
            1.1,
            (np.square(sd_arr) + np.square(ev_raw_arr)) / np.maximum(ev_raw_arr, 0.05),
        )
    if "v_hat_pool" not in work.columns:
        vh = (
            pd.to_numeric(work["v_hat"], errors="coerce").to_numpy(dtype=float)
            if "v_hat" in work.columns
            else np.full(len(work), np.nan, dtype=float)
        )
        default_v = {
            "WIN": 180_000_000.0,
            "PLACE": 150_000_000.0,
            "QUINELLA": 60_000_000.0,
            "BRACKET_QUINELLA": 10_000_000.0,
        }
        fb_v = np.array([default_v[str(p)] for p in work["pool"]], dtype=float)
        work["v_hat_pool"] = np.where(np.isfinite(vh) & (vh > 0.0), vh, fb_v)

    not_j = (
        ~work["is_jump"].fillna(False).to_numpy(bool)
        if "is_jump" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    not_f = (
        ~work["floor_bound"].fillna(False).to_numpy(bool)
        if "floor_bound" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    active_settled = (
        not_j
        & not_f
        & work["starter"].to_numpy(bool)
        & (~work["refunded"].fillna(False).to_numpy(bool))
    )
    # Single-ticket realized return per ¥1 staked on prior rows (only read on `< q` slices!)
    work["_gross_1"] = 0.0
    if active_settled.any():
        act_sub = work.loc[active_settled]
        work.loc[active_settled, "_gross_1"] = (
            settle_dutching_tickets(act_sub, stake=100.0, single_ticket_prior=True) / 100.0
        )

    conv_score = np.zeros(len(work), dtype=float)
    conv_tier = np.full(len(work), TIER_NEG_DML, dtype=object)
    ev_post = work["ev_cal"].to_numpy(dtype=float).copy()
    se_est = sd_arr / np.sqrt(float(post_prior_weight))
    cell_ret = np.full(len(work), float(cell_prior_mean), dtype=float)

    q_col = work["quarter"].astype(str).to_numpy()
    p_col = work["pool"].astype(str).to_numpy()
    sr_col = work["sub_regime"].astype(str).to_numpy()
    dml_col = pd.to_numeric(work["conf_dml"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ag_col = work["agree_score"].to_numpy(dtype=float)
    fl_col = work["flow_align"].to_numpy(dtype=float)
    ev_cal_col = work["ev_cal"].to_numpy(dtype=float)
    gross_col = work["_gross_1"].to_numpy(dtype=float)

    ordered_qs = sorted({str(q) for q in quarters})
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

            z_dml_cur = _zscore_with_prior(dml_col[cur_p], dml_col[pri_p])
            z_ag_cur = _zscore_with_prior(ag_col[cur_p], ag_col[pri_p])
            z_fl_cur = _zscore_with_prior(fl_col[cur_p], fl_col[pri_p])
            sc_cur = 0.50 * z_dml_cur + 0.30 * z_ag_cur + 0.20 * z_fl_cur
            conv_score[cur_p] = sc_cur

            if pri_p.any():
                z_dml_pri = _zscore_with_prior(dml_col[pri_p], dml_col[pri_p])
                z_ag_pri = _zscore_with_prior(ag_col[pri_p], ag_col[pri_p])
                z_fl_pri = _zscore_with_prior(fl_col[pri_p], fl_col[pri_p])
                sc_pri = 0.50 * z_dml_pri + 0.30 * z_ag_pri + 0.20 * z_fl_pri
                pos_pri = dml_col[pri_p] > 0.0
                if int(pos_pri.sum()) >= 6:
                    c_lo, c_hi = (
                        float(np.quantile(sc_pri[pos_pri], 1.0 / 3.0)),
                        float(np.quantile(sc_pri[pos_pri], 2.0 / 3.0)),
                    )
                else:
                    c_lo, c_hi = -0.25, 0.50
            else:
                sc_pri = np.zeros(0, dtype=float)
                c_lo, c_hi = -0.25, 0.50

            dml_cur = dml_col[cur_p]
            tiers_cur = np.where(
                dml_cur <= 0.0,
                TIER_NEG_DML,
                np.where(sc_cur < c_lo, TIER_LOW, np.where(sc_cur < c_hi, TIER_MEDIUM, TIER_HIGH)),
            )
            conv_tier[cur_p] = tiers_cur

            # Fit prior-quarter Empirical-Bayes multiplier & se_est per conviction tier
            if pri_p.any():
                dml_pri = dml_col[pri_p]
                tiers_pri = np.where(
                    dml_pri <= 0.0,
                    TIER_NEG_DML,
                    np.where(
                        sc_pri < c_lo,
                        TIER_LOW,
                        np.where(sc_pri < c_hi, TIER_MEDIUM, TIER_HIGH),
                    ),
                )
                ov_pri = ev_cal_col[pri_p] >= 0.95
            else:
                tiers_pri = np.empty(0, dtype=object)
                ov_pri = np.zeros(0, dtype=bool)

            cur_indices = np.flatnonzero(cur_p)
            for t_label in CONVICTION_TIERS:
                m_t_cur = tiers_cur == t_label
                if not m_t_cur.any():
                    continue
                if pri_p.any():
                    m_t_pri = (tiers_pri == t_label) & ov_pri
                    n_t = int(m_t_pri.sum())
                else:
                    m_t_pri = np.zeros(0, dtype=bool)
                    n_t = 0
                if n_t > 0:
                    sum_g = float(np.sum(gross_col[pri_p][m_t_pri]))
                    sum_e = float(np.sum(ev_cal_col[pri_p][m_t_pri]))
                    eta = float(
                        np.clip(
                            (sum_g + float(post_prior_weight)) / (sum_e + float(post_prior_weight)),
                            0.55,
                            1.35,
                        )
                    )
                else:
                    eta = 1.0
                n_eff = min(float(n_t), 400.0)
                idx_t = cur_indices[m_t_cur]
                ev_post[idx_t] = np.clip(ev_cal_col[idx_t] * eta, 0.05, 1.85)
                se_est[idx_t] = sd_arr[idx_t] / np.sqrt(n_eff + float(post_prior_weight))

            # Fit prior-quarter EB shrunk return per (pool, sub_regime) on DML+ overlays
            pri_ov_dml = pri_p & (ev_cal_col >= 1.00) & (dml_col > 0.0)
            for s_reg in np.unique(sr_col[cur_p]):
                m_sr_cur = cur_p & (sr_col == s_reg)
                m_sr_pri = pri_ov_dml & (sr_col == s_reg)
                n_sr = int(m_sr_pri.sum())
                if n_sr > 0:
                    mean_sr = 100.0 * float(np.mean(gross_col[m_sr_pri]))
                    shrunk = (
                        n_sr * mean_sr + float(cell_prior_weight) * float(cell_prior_mean)
                    ) / (n_sr + float(cell_prior_weight))
                else:
                    shrunk = float(cell_prior_mean)
                cell_ret[m_sr_cur] = shrunk

    work["conviction_score"] = conv_score
    work["conviction_tier"] = conv_tier
    work["ev_post"] = ev_post
    work["se_est"] = se_est
    work["cell_shrunk_ret_oof"] = cell_ret
    return work.drop(columns=["_gross_1"])


def _max_per_pool_map(pool_mode: str) -> dict[str, int]:
    if pool_mode == MAX1_PER_POOL:
        return {p: 1 for p in LOCKED_POOLS}
    if pool_mode == DUTCH_WIN3_OTHER1:
        return {"WIN": 3, "PLACE": 1, "BRACKET_QUINELLA": 1, "QUINELLA": 1}
    if pool_mode == DUTCH_ALL_UP_TO3:
        return {p: 3 for p in LOCKED_POOLS}
    raise ValueError(f"unknown pool_mode: {pool_mode!r}")


def _greedy_covariance_race_dutching(
    pass_cands: pd.DataFrame,
    *,
    prior_tickets: pd.DataFrame | None,
    ord_card: cp.RaceOrderingCard | None,
    max_per_pool: Mapping[str, int],
    max_total_tickets: int,
    lambda_var: float,
    min_utility: float,
    horizon_label: str,
) -> pd.DataFrame:
    """Greedily select tickets in one race under exact `Sigma_race`, allowing up to
    `max_per_pool[pool]` distinct tickets within the same pool (e.g. dutching 2-3 mutually
    exclusive `WIN` runners when `cov_ab < 0`)."""
    if pass_cands.empty:
        return pass_cands.iloc[:0].copy()
    n_prior = 0 if prior_tickets is None or prior_tickets.empty else len(prior_tickets)
    if n_prior >= max_total_tickets:
        return pass_cands.iloc[:0].copy()

    pool_counts: dict[str, int] = {}
    used_keys: set[tuple[str, str]] = set()
    if n_prior > 0 and prior_tickets is not None:
        for pl, tk in zip(
            prior_tickets["pool"].astype(str),
            prior_tickets["ticket_key"].astype(str),
            strict=True,
        ):
            pool_counts[pl] = pool_counts.get(pl, 0) + 1
            used_keys.add((pl, tk))

    # Keep top candidates per pool (deduplicated by (pool, ticket_key))
    ordered = pass_cands.sort_values(
        ["pool", "_sharpe", "ev_post", "ticket_key"],
        ascending=[True, False, False, True],
        kind="mergesort",
    ).drop_duplicates(["pool", "ticket_key"], keep="first")

    kept_parts: list[pd.DataFrame] = []
    for pl, grp in ordered.groupby("pool", sort=False):
        rem_cap = int(max_per_pool.get(str(pl), 1)) - pool_counts.get(str(pl), 0)
        if rem_cap <= 0:
            continue
        if used_keys:
            mask_new = [
                (str(p_v), str(k_v)) not in used_keys
                for p_v, k_v in zip(grp["pool"], grp["ticket_key"], strict=True)
            ]
            g_clean = grp.loc[mask_new]
        else:
            g_clean = grp
        if not g_clean.empty:
            kept_parts.append(g_clean.head(max(rem_cap * 2, 3)))
    if not kept_parts:
        return pass_cands.iloc[:0].copy()
    cands = pd.concat(kept_parts, ignore_index=True)

    combined = (
        pd.concat(
            [
                prior_tickets[["pool", "ticket_key", "sd_ticket"]],
                cands[["pool", "ticket_key", "sd_ticket"]],
            ],
            ignore_index=True,
        )
        if n_prior > 0 and prior_tickets is not None
        else cands[["pool", "ticket_key", "sd_ticket"]].reset_index(drop=True)
    )

    if ord_card is not None:
        cov, _ = cp.ticket_covariance_race(
            combined,
            u=ord_card.u,
            gammas=ord_card.gammas,
            horse_ids=ord_card.horse_ids,
            horse_nos=ord_card.horse_nos,
            brackets=ord_card.brackets,
            k_places=ord_card.k_places,
        )
    else:
        sds = combined["sd_ticket"].to_numpy(dtype=float)
        cov = np.outer(sds, sds)

    sel_global: list[int] = list(range(n_prior))
    picked_local: list[int] = []
    ev_cands = cands["ev_post"].to_numpy(dtype=float)
    sd_cands = cands["sd_ticket"].to_numpy(dtype=float)
    pool_cands = cands["pool"].astype(str).tolist()
    key_cands = cands["ticket_key"].astype(str).tolist()

    while len(sel_global) < max_total_tickets:
        best_choice: tuple[float, float, float, str, str, int] | None = None
        for loc_i in range(len(cands)):
            pl_i = pool_cands[loc_i]
            tk_i = key_cands[loc_i]
            if (
                loc_i in picked_local
                or (pl_i, tk_i) in used_keys
                or pool_counts.get(pl_i, 0) >= int(max_per_pool.get(pl_i, 1))
            ):
                continue
            g_i = n_prior + loc_i
            cross_cov = sum(float(cov[g_i, s_j]) for s_j in sel_global)
            delta_var = float(cov[g_i, g_i]) + 2.0 * cross_cov
            util = (float(ev_cands[loc_i]) - 1.0) - float(lambda_var) * delta_var
            if util + 1e-12 < float(min_utility):
                continue
            u_sharpe = util / float(sd_cands[loc_i])
            cand_key = (
                -u_sharpe,
                -util,
                -float(ev_cands[loc_i]),
                pl_i,
                tk_i,
                loc_i,
            )
            if best_choice is None or cand_key < best_choice:
                best_choice = cand_key

        if best_choice is None:
            break
        chosen_loc = best_choice[5]
        picked_local.append(chosen_loc)
        sel_global.append(n_prior + chosen_loc)
        c_pl = pool_cands[chosen_loc]
        pool_counts[c_pl] = pool_counts.get(c_pl, 0) + 1
        used_keys.add((c_pl, key_cands[chosen_loc]))

    if not picked_local:
        return cands.iloc[:0].copy()
    out = cands.iloc[picked_local].copy()
    out["pass_horizon"] = horizon_label
    return out


def _eligible_enriched(
    df: pd.DataFrame,
    *,
    scored_quarters: set[str],
    pools: Sequence[str],
    cell_gate: str,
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
    ev_p = df["ev_post"].to_numpy(dtype=float)
    sd_v = df["sd_ticket"].to_numpy(dtype=float)
    dml_v = df["conf_dml"].to_numpy(dtype=float)
    ok = (
        df["quarter"].astype(str).isin(scored_quarters).to_numpy(bool)
        & df["pool"].astype(str).isin(set(pools)).to_numpy(bool)
        & not_j
        & not_f
        & np.isfinite(ev_p)
        & (ev_p >= 1.0 + float(margin))
        & np.isfinite(sd_v)
        & (sd_v > 0.0)
        & (dml_v > 0.0)
    )
    if cell_gate == OOF_PROVEN_CELLS:
        ok &= df["cell_shrunk_ret_oof"].to_numpy(dtype=float) > 100.0
    elif cell_gate != ALL_FLAT:
        raise ValueError(f"unknown cell_gate: {cell_gate!r}")
    if not ok.any():
        return df.iloc[:0].copy()
    sub = df.loc[ok].reset_index(drop=True).copy()
    sub["_sharpe"] = (sub["ev_post"].to_numpy(float) - 1.0) / sub["sd_ticket"].to_numpy(float)
    return sub


def route_subregime_dutching(
    enriched_by_decision: Mapping[str, pd.DataFrame],
    ordering_lookup: Mapping[str, Mapping[str, cp.RaceOrderingCard]],
    *,
    cell_gate: str,
    pool_mode: str,
    margin: float,
    scored_quarters: Sequence[str],
    lambda_var: float = DEFAULT_LAMBDA_VAR,
    utility_margin_ratio: float = DEFAULT_UTILITY_MARGIN_RATIO,
    max_tickets: int = DEFAULT_MAX_TICKETS,
) -> pd.DataFrame:
    """Route tickets across `scored_quarters` on the causal `T-3 -> BET` clock under `cell_gate`
    and within-pool multi-betting mode `pool_mode`."""
    t3_all = enriched_by_decision["T-3"]
    bet_all = enriched_by_decision["BET"]
    lft.validate_locked_pools(t3_all)
    lft.validate_locked_pools(bet_all)
    mr.verify_causal_inputs(t3_all)
    mr.verify_causal_inputs(bet_all)

    q_set = {str(q) for q in scored_quarters}
    min_u = float(utility_margin_ratio) * float(margin)
    per_pool_cap = _max_per_pool_map(pool_mode)
    eff_max = 3 if pool_mode == MAX1_PER_POOL else int(max_tickets)
    t3_cap = min(2 if pool_mode == MAX1_PER_POOL else 3, eff_max)

    t3_elig = _eligible_enriched(
        t3_all, scored_quarters=q_set, pools=T3_PASS_POOLS, cell_gate=cell_gate, margin=margin
    )
    t3_cards = ordering_lookup.get("T-3", {})
    p1_parts: list[pd.DataFrame] = []
    for rid_raw, grp in t3_elig.groupby("race_id", sort=False):
        rid = str(rid_raw)
        sel1 = _greedy_covariance_race_dutching(
            grp,
            prior_tickets=None,
            ord_card=t3_cards.get(rid),
            max_per_pool=per_pool_cap,
            max_total_tickets=t3_cap,
            lambda_var=lambda_var,
            min_utility=min_u,
            horizon_label="T-3",
        )
        if not sel1.empty:
            p1_parts.append(sel1.drop(columns=["_sharpe"], errors="ignore"))
    p1 = pd.concat(p1_parts, ignore_index=True) if p1_parts else t3_elig.iloc[:0].copy()
    p1_by_rid = (
        {str(r): grp for r, grp in p1.groupby("race_id", sort=False)} if not p1.empty else {}
    )

    bet_elig = _eligible_enriched(
        bet_all, scored_quarters=q_set, pools=BET_PASS_POOLS, cell_gate=cell_gate, margin=margin
    )
    bet_cards = ordering_lookup.get("BET", {})
    p2_parts: list[pd.DataFrame] = []
    for rid_raw, grp in bet_elig.groupby("race_id", sort=False):
        rid = str(rid_raw)
        sel2 = _greedy_covariance_race_dutching(
            grp,
            prior_tickets=p1_by_rid.get(rid),
            ord_card=bet_cards.get(rid),
            max_per_pool=per_pool_cap,
            max_total_tickets=eff_max,
            lambda_var=lambda_var,
            min_utility=min_u,
            horizon_label="BET",
        )
        if not sel2.empty:
            p2_parts.append(sel2.drop(columns=["_sharpe"], errors="ignore"))
    p2 = pd.concat(p2_parts, ignore_index=True) if p2_parts else bet_elig.iloc[:0].copy()
    return pd.concat([p1, p2], ignore_index=True)


def export_enriched_oof(
    enriched_by_decision: Mapping[str, pd.DataFrame],
    *,
    quarters: Sequence[str],
    export_root: Path,
    stem: str,
) -> list[Path]:
    """Export strictly causal per-quarter enriched candidates (`EXPORT_COLUMNS`, zero outcome
    columns) outside the repository for `#1365`'s dynamic `¥100–¥10,000` staking study."""
    export_root = paths.outside_repo(Path(export_root), what="export_root")
    written: list[Path] = []
    for dec in ("T-3", "BET"):
        df_d = enriched_by_decision[dec]
        lft.validate_locked_pools(df_d)
        mr.verify_causal_inputs(df_d)
        for q in quarters:
            sub = df_d[df_d["quarter"].astype(str) == str(q)].reset_index(drop=True)
            out_q = sub[list(EXPORT_COLUMNS)].copy()
            mr.verify_causal_inputs(out_q)
            dest = export_root / dec / str(stem) / str(q) / "enriched-candidates.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            out_q.to_parquet(dest, index=False)
            written.append(dest)
    return written


def _summarise_dutching(
    picked: pd.DataFrame,
    *,
    total_races: int,
    boot: Mapping[str, Any],
) -> dict[str, Any]:
    n_bets = len(picked)
    if n_bets == 0:
        return {
            "n_bets": 0,
            "n_races": 0,
            "n_multi_races": 0,
            "n_same_pool_dutch_races": 0,
            "avg_tickets_per_active_race": np.nan,
            "n_meetings": 0,
            "n_refunds": 0,
            "skip_rate": 1.0 if total_races > 0 else np.nan,
            "staked": 0.0,
            "received": 0.0,
            "return_per_100": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "sd_per_bet": np.nan,
        }
    rec = settle_dutching_tickets(picked, stake=STAKE)
    st = np.full(n_bets, float(STAKE), dtype=float)
    starter = picked["starter"].to_numpy(dtype=bool)
    refunded = (
        picked["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in picked.columns
        else np.zeros(n_bets, dtype=bool)
    )
    is_ref = (~starter) | refunded
    active = ~is_ref

    staked_tot = float(st.sum())
    rec_tot = float(rec.sum())
    ret_100 = 100.0 * rec_tot / staked_tot
    r_counts = picked.groupby("race_id", sort=False).size()
    rp_max = picked.groupby(["race_id", "pool"], sort=False).size().groupby("race_id").max()
    n_races_bet = len(r_counts)
    n_multi = int((r_counts >= 2).sum())
    n_dutch = int((rp_max >= 2).sum())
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

    sd_bet = float(np.std(rec[active] / st[active], ddof=1)) if int(active.sum()) >= 2 else np.nan
    return {
        "n_bets": n_bets,
        "n_races": n_races_bet,
        "n_multi_races": n_multi,
        "n_same_pool_dutch_races": n_dutch,
        "avg_tickets_per_active_race": float(n_bets / n_races_bet),
        "n_meetings": n_meetings,
        "n_refunds": int(is_ref.sum()),
        "skip_rate": float(1.0 - n_races_bet / total_races) if total_races > 0 else np.nan,
        "staked": staked_tot,
        "received": rec_tot,
        "return_per_100": ret_100,
        "lo": lo,
        "hi": hi,
        "sd_per_bet": sd_bet,
    }


def _conviction_and_subregime_diagnostics(
    enriched_by_decision: Mapping[str, pd.DataFrame],
    *,
    scored_quarters: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Diagnostic tables on top-1-per-(race, pool) `EV_cal >= 1.03` overlays across conviction
    tiers (`neg_dml`, `low`, `medium`, `high`) and across fine `(pool, sub_regime)` cells."""
    q_set = {str(q) for q in scored_quarters}
    conv_rows: list[dict[str, Any]] = []
    sub_rows: list[dict[str, Any]] = []

    natural_dec = {
        "WIN": "T-3",
        "BRACKET_QUINELLA": "T-3",
        "PLACE": "BET",
        "QUINELLA": "BET",
    }
    for pool, dec in natural_dec.items():
        df = enriched_by_decision[dec]
        sd_d = pd.to_numeric(df["sd_ticket"], errors="coerce").to_numpy(float)
        ev_d = pd.to_numeric(df["ev_cal"], errors="coerce").to_numpy(float)
        sub = df[
            df["quarter"].astype(str).isin(q_set)
            & (df["pool"].astype(str) == pool)
            & (~df["is_jump"].fillna(False).to_numpy(bool))
            & (~df["floor_bound"].fillna(False).to_numpy(bool))
            & np.isfinite(ev_d)
            & (ev_d >= 1.03)
            & np.isfinite(sd_d)
            & (sd_d > 0.0)
        ].copy()
        if sub.empty:
            continue
        sub["_sh"] = (sub["ev_cal"].to_numpy(float) - 1.0) / sub["sd_ticket"].to_numpy(float)
        top1 = (
            sub.sort_values(
                ["race_id", "_sh", "ev_cal", "ticket_key"],
                ascending=[True, False, False, True],
                kind="mergesort",
            )
            .drop_duplicates("race_id", keep="first")
            .reset_index(drop=True)
        )
        top1["_rec"] = settle_dutching_tickets(top1, stake=100.0)

        for t_label in CONVICTION_TIERS:
            g_t = top1[top1["conviction_tier"].astype(str) == t_label]
            if g_t.empty:
                continue
            conv_rows.append(
                {
                    "decision": dec,
                    "pool": pool,
                    "conviction_tier": t_label,
                    "n_bets": len(g_t),
                    "n_meetings": int(g_t["meeting_id"].nunique()),
                    "mean_ev_cal": float(g_t["ev_cal"].mean()),
                    "mean_ev_post": float(g_t["ev_post"].mean()),
                    "mean_conf_dml": float(g_t["conf_dml"].mean()),
                    "return_per_100": float(g_t["_rec"].mean()),
                }
            )

        dml_pos = top1[top1["conf_dml"].to_numpy(float) > 0.0]
        for s_reg, g_sr in dml_pos.groupby("sub_regime", sort=True):
            sub_rows.append(
                {
                    "decision": dec,
                    "pool": pool,
                    "sub_regime": str(s_reg),
                    "n_bets": len(g_sr),
                    "n_meetings": int(g_sr["meeting_id"].nunique()),
                    "mean_oof_cell_shrunk": float(g_sr["cell_shrunk_ret_oof"].mean()),
                    "pct_quarters_proven": float(
                        (g_sr["cell_shrunk_ret_oof"].to_numpy(float) > 100.0).mean()
                    ),
                    "return_per_100": float(g_sr["_rec"].mean()),
                }
            )

    return pd.DataFrame(conv_rows), pd.DataFrame(sub_rows)


def _compute_dutching_mix(
    selected_by_variant: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for v_name, picked in selected_by_variant.items():
        if picked.empty:
            continue
        with_rec = picked.copy()
        with_rec["_rec"] = settle_dutching_tickets(with_rec, stake=100.0)
        pat_map = (
            with_rec.groupby("race_id", sort=False)["pool"]
            .apply(
                lambda s: "+".join(
                    f"{cnt}x{pl}" if cnt >= 2 else pl
                    for pl, cnt in sorted(s.astype(str).value_counts().items())
                )
            )
            .to_dict()
        )
        with_rec["dutch_pattern"] = with_rec["race_id"].astype(str).map(pat_map)
        tot_r = int(with_rec["race_id"].nunique())
        for pat, grp in with_rec.groupby("dutch_pattern", sort=True):
            n_r = int(grp["race_id"].nunique())
            rows.append(
                {
                    "variant": v_name,
                    "dutch_pattern": str(pat),
                    "has_within_pool_dutch": "x" in str(pat),
                    "active_race_share": float(n_r / max(tot_r, 1)),
                    "n_races": n_r,
                    "n_bets": len(grp),
                    "return_per_100": float(grp["_rec"].mean()),
                }
            )
    return pd.DataFrame(rows)


def variant_name(cell_gate: str, pool_mode: str, margin: float) -> str:
    return f"{cell_gate}:{pool_mode}:m{margin:.2f}"


def all_variant_specs(
    *,
    margins: Sequence[float] = DEFAULT_MARGINS,
) -> list[tuple[str, str, float]]:
    return [(str(cg), str(pm), float(m)) for cg in CELL_GATES for pm in POOL_MODES for m in margins]


def record_params(
    spec: Mapping[str, Any],
    *,
    cell_gate: str,
    pool_mode: str,
    margin: float,
) -> dict[str, Any]:
    return {
        "pool": MULTIPOOL,
        "cell_gate": str(cell_gate),
        "pool_mode": str(pool_mode),
        "horizon": "T-3_then_BET",
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": MULTIPOOL,
            "rule": (
                f"flat ¥{STAKE:.0f} locked-4-pool {cell_gate} {pool_mode} (T-3_then_BET) "
                f"when EV_post >= {1.0 + float(margin):.2f}"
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
    margins: Sequence[float] = DEFAULT_MARGINS,
    lambda_var: float = DEFAULT_LAMBDA_VAR,
    utility_margin_ratio: float = DEFAULT_UTILITY_MARGIN_RATIO,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    cell_prior_weight: float = DEFAULT_CELL_PRIOR_WEIGHT,
    cell_prior_mean: float = DEFAULT_CELL_PRIOR_MEAN,
    post_prior_weight: float = DEFAULT_POST_PRIOR_WEIGHT,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if not quarters:
        raise ValueError("quarters must be non-empty")
    v_specs = all_variant_specs(margins=margins)
    rules = [variant_name(cg, pm, m) for cg, pm, m in v_specs]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3", "BET"],
        "quarters": [str(q) for q in quarters],
        "scored_quarters": [str(q) for q in quarters],
        "pools": [str(p) for p in pools],
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "cell_gates": list(CELL_GATES),
        "pool_modes": list(POOL_MODES),
        "margins": [float(m) for m in margins],
        "lambda_var": float(lambda_var),
        "utility_margin_ratio": float(utility_margin_ratio),
        "max_tickets": int(max_tickets),
        "cell_prior_weight": float(cell_prior_weight),
        "cell_prior_mean": float(cell_prior_mean),
        "post_prior_weight": float(post_prior_weight),
        "capacity_stake_yen": float(CAPACITY_STAKE_YEN),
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
        "variant": variant_name(OOF_PROVEN_CELLS, DUTCH_WIN3_OTHER1, 0.03),
        "cell_gate": OOF_PROVEN_CELLS,
        "pool_mode": DUTCH_WIN3_OTHER1,
        "margin": 0.03,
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
    valid["_lo_sort"] = valid["lo"].fillna(-np.inf)
    best = valid.sort_values(
        ["_lo_sort", "return_per_100", "variant"],
        ascending=[False, False, True],
        kind="mergesort",
    ).iloc[0]
    return {
        "variant": str(best["variant"]),
        "cell_gate": str(best["cell_gate"]),
        "pool_mode": str(best["pool_mode"]),
        "margin": float(best["margin"]),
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
) -> SubregimeDutchingResult:
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    margins = [float(m) for m in spec["margins"]]
    lambda_var = float(spec["lambda_var"])
    util_ratio = float(spec["utility_margin_ratio"])
    max_tickets = int(spec["max_tickets"])
    cell_pw = float(spec["cell_prior_weight"])
    cell_pm = float(spec.get("cell_prior_mean", DEFAULT_CELL_PRIOR_MEAN))
    post_pw = float(spec["post_prior_weight"])
    boot = spec["bootstrap"]

    enriched: dict[str, pd.DataFrame] = {}
    for dec in ("T-3", "BET"):
        say(f"[#1364] enriching OOF conviction & sub-regime priors at {dec}")
        enriched[dec] = enrich_candidates_oof(
            candidates_by_decision[dec],
            decision=dec,
            quarters=quarters,
            cell_prior_weight=cell_pw,
            cell_prior_mean=cell_pm,
            post_prior_weight=post_pw,
        )

    ord_lookup = cp.precompute_race_ordering_lookup(ordering_by_decision)
    t3_in = enriched["T-3"]
    bet_in = enriched["BET"]

    scored_meta = pd.concat(
        [
            t3_in.loc[
                t3_in["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
            bet_in.loc[
                bet_in["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
        ],
        ignore_index=True,
    ).drop_duplicates("race_id")
    all_rids = pd.Index(scored_meta["race_id"].astype(str).unique())
    total_races = len(all_rids)

    ret_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    per_variant_race_loss: dict[str, pd.Series] = {}
    selected_by_v: dict[str, pd.DataFrame] = {}

    for cg, pm, m in all_variant_specs(margins=margins):
        v_name = variant_name(cg, pm, m)
        say(f"[#1364] routing & scoring {v_name}")
        picked = route_subregime_dutching(
            enriched,
            ord_lookup,
            cell_gate=cg,
            pool_mode=pm,
            margin=m,
            scored_quarters=scored_quarters,
            lambda_var=lambda_var,
            utility_margin_ratio=util_ratio,
            max_tickets=max_tickets,
        )
        selected_by_v[v_name] = picked
        summ = _summarise_dutching(picked, total_races=total_races, boot=boot)
        ret_rows.append(
            {
                "cell_gate": cg,
                "pool_mode": pm,
                "margin": m,
                "variant": v_name,
                **summ,
            }
        )

        if picked.empty:
            per_variant_race_loss[v_name] = pd.Series(0.0, index=all_rids)
        else:
            rec_arr = settle_dutching_tickets(picked, stake=STAKE)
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
                components={
                    "model": "subregime_dutching",
                    "cell_gate": cg,
                    "pool_mode": pm,
                },
                params=record_params(spec, cell_gate=cg, pool_mode=pm, margin=m),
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
    conv_diag, sub_diag = _conviction_and_subregime_diagnostics(
        enriched, scored_quarters=scored_quarters
    )
    dutch_mix = _compute_dutching_mix(selected_by_v)
    ret_df = pd.DataFrame(ret_rows)
    rec_choice = _choose_recommended(ret_df)

    return SubregimeDutchingResult(
        returns=ret_df,
        conviction_diagnostics=conv_diag,
        subregime_diagnostics=sub_diag,
        dutching_mix=dutch_mix,
        spa=spa_res,
        stepm=stepm_res,
        recommended=rec_choice,
        enriched_by_decision=enriched,
        selected_by_variant=selected_by_v,
        variant_count=registry.family_size(fam_id),
    )
