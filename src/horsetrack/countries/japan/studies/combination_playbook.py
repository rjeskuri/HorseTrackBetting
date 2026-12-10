"""Multi-pool combination & confidence-stacking router with exact Sigma_race (#1360, epic #1185).

Locked 4-pool candidate universe (owner decision 2026-12-10):
- `WIN` (80.0% payout rate, Pass 1 `T-3`)
- `BRACKET_QUINELLA` (枠連, 77.5% payout rate, Pass 1 `T-3`, `¥1,000` own-stake capacity dilution)
- `PLACE` (80.0% payout rate, Pass 2 `BET`)
- `QUINELLA` (馬連, 77.5% payout rate, Pass 2 `BET`)
(`WIDE`, `TRIO`, and `FORECAST` are strictly excluded.)

Components:
1. Exact intra-race top-3 ordered state-space ticket payoff covariance `Sigma_race` from `#1307`'s
   decision-time Plackett-Luce runner strengths `(u, gamma_2, gamma_3)` and active card
   `(horse_id, horse_no, bracket, k_places)` across `WIN`, `PLACE`, `BRACKET_QUINELLA`, and
   `QUINELLA` — capturing exact horse-in-bracket and horse-in-pair overlap.
2. Compact frozen 12-variant combination family (`4 modes x 3 post-calibrated margins m in
   {0.04, 0.08, 0.12}` over `2021Q4..2026Q3`):
   - `either_or_best1`: causal `T-3 -> BET`, at most 1 ticket/race across the locked pools.
   - `two_pass_uncorrelated`: causal `T-3` (`WIN`, `BRACKET_QUINELLA`) -> `BET` (`PLACE`,
     `QUINELLA`), adding a second ticket only when exact ticket correlation `rho_ab <= 0.25`.
   - `two_pass_confidence_stack`: causal `T-3 -> BET` allowing multi-pool combinations (up to 3
     tickets/race across distinct pools, e.g. `WIN + BRACKET_QUINELLA`, `PLACE + BRACKET_QUINELLA`,
     `WIN + PLACE + BRACKET_QUINELLA`) when candidates clear `EV_cal >= 1 + m`, `conf_dml > 0`, and
     covariance-penalized marginal utility `(EV_cal - 1) - lambda_var * delta_var >= 0.75 * m`.
   - `single_horizon_bet_stack`: same confidence-stacking rule evaluated strictly at `BET` alone.
3. Settled at real JRA-VAN dividends (including refunds and `¥1,000` capacity dilution on
   `BRACKET_QUINELLA`), jointly tested via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`,
   `FWER = 0.05`), with race-regime combination diagnostics (`Win only`, `Bracket only`,
   `Place only`, `Win+Bracket`, `Place+Bracket`, etc.).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval import snooping
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import place_money as plm
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1360
FAMILY_ID = "japan-combination-playbook-v1"
HYPOTHESIS_ID = "E1360"
STAKE = wr.STAKE

LOCKED_POOLS = lft.LOCKED_POOLS
MULTIPOOL = lft.MULTIPOOL
T3_PASS_POOLS = lft.T3_PASS_POOLS
BET_PASS_POOLS = lft.BET_PASS_POOLS

EITHER_OR_BEST1 = "either_or_best1"
TWO_PASS_UNCORRELATED = "two_pass_uncorrelated"
TWO_PASS_CONFIDENCE_STACK = "two_pass_confidence_stack"
SINGLE_HORIZON_BET_STACK = "single_horizon_bet_stack"
MODES = (
    EITHER_OR_BEST1,
    TWO_PASS_UNCORRELATED,
    TWO_PASS_CONFIDENCE_STACK,
    SINGLE_HORIZON_BET_STACK,
)

DEFAULT_MARGINS = (0.04, 0.08, 0.12)
DEFAULT_MAX_CORR = 0.25
DEFAULT_LAMBDA_VAR = 0.0004
DEFAULT_UTILITY_MARGIN_RATIO = 0.75
DEFAULT_MAX_TICKETS = 3
BLOCK_SIZE = 5
STEPM_FWER = 0.05


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class RaceOrderingCard:
    u: np.ndarray
    gammas: tuple[float, float]
    horse_ids: tuple[str, ...]
    horse_nos: np.ndarray
    brackets: np.ndarray
    k_places: int


@dataclass(frozen=True)
class CombinationPlaybookResult:
    returns: pd.DataFrame
    combination_mix: pd.DataFrame
    regime_mix: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


def precompute_race_ordering_lookup(
    ordering_by_decision: Mapping[str, pd.DataFrame],
) -> dict[str, dict[str, RaceOrderingCard]]:
    """Build `{decision: {race_id: RaceOrderingCard}}` for fast `O(1)` race lookup."""
    out: dict[str, dict[str, RaceOrderingCard]] = {}
    for dec, df in ordering_by_decision.items():
        dec_map: dict[str, RaceOrderingCard] = {}
        if df.empty:
            out[str(dec)] = dec_map
            continue
        sub = df[np.isfinite(pd.to_numeric(df["u"], errors="coerce").to_numpy(float))].copy()
        sub["race_id"] = sub["race_id"].astype(str)
        sub["horse_id"] = sub["horse_id"].astype(str)
        sub["hno_i"] = pd.to_numeric(sub["horse_no"], errors="coerce").fillna(0).astype(int)
        sub["brk_i"] = pd.to_numeric(sub["bracket"], errors="coerce").fillna(0).astype(int)
        sub = sub.sort_values(["race_id", "hno_i", "horse_id"], kind="mergesort")

        for rid, grp in sub.groupby("race_id", sort=False):
            if len(grp) < 2:
                continue
            g2 = float(grp["gamma_2"].iloc[0]) if "gamma_2" in grp.columns else 1.0
            g3 = float(grp["gamma_3"].iloc[0]) if "gamma_3" in grp.columns else 1.0
            k_pl = (
                int(grp["k_places"].iloc[0])
                if "k_places" in grp.columns and pd.notna(grp["k_places"].iloc[0])
                else (3 if len(grp) >= 8 else (2 if len(grp) >= 5 else 0))
            )
            dec_map[str(rid)] = RaceOrderingCard(
                u=grp["u"].to_numpy(dtype=float),
                gammas=(g2, g3),
                horse_ids=tuple(grp["horse_id"].tolist()),
                horse_nos=grp["hno_i"].to_numpy(dtype=int),
                brackets=grp["brk_i"].to_numpy(dtype=int),
                k_places=k_pl,
            )
        out[str(dec)] = dec_map
    return out


def ticket_covariance_race(
    tickets: pd.DataFrame,
    *,
    u: Sequence[float] | np.ndarray,
    gammas: tuple[float, float] = (1.0, 1.0),
    horse_ids: Sequence[str],
    horse_nos: Sequence[int] | np.ndarray,
    brackets: Sequence[int] | np.ndarray,
    k_places: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact `(cov, corr)` across candidate `WIN`, `PLACE`, `BRACKET_QUINELLA`, and
    `QUINELLA` tickets over all ordered top-3 Plackett-Luce states `(i_1, i_2, i_3)`."""
    lft.validate_locked_pools(tickets)
    m = len(tickets)
    if m == 0:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float)

    u_arr = np.asarray(u, dtype=float)
    hnos = np.asarray(horse_nos, dtype=int)
    brks = np.asarray(brackets, dtype=int)
    n = len(u_arr)
    sd_arr = tickets["sd_ticket"].to_numpy(dtype=float)

    if n < 2:
        cov_fb = np.outer(sd_arr, sd_arr)
        return cov_fb, np.ones((m, m), dtype=float)

    p1, p2, p3 = plm._ordering_stages(u_arr, gammas)
    if n == 2:
        # Only 2 runners: 2 ordered pairs (0, 1) and (1, 0)
        i1_s = np.array([0, 1], dtype=int)
        i2_s = np.array([1, 0], dtype=int)
        i3_s = np.array([-1, -1], dtype=int)
        pi = np.array([p1[0] * p2[0, 1], p1[1] * p2[1, 0]], dtype=float)
    else:
        p_tensor = p1[:, None, None] * p2[:, :, None] * p3
        idx_n = np.arange(n, dtype=int)
        g1, g2, g3 = np.meshgrid(idx_n, idx_n, idx_n, indexing="ij")
        valid = (g1 != g2) & (g1 != g3) & (g2 != g3)
        i1_s = g1[valid]
        i2_s = g2[valid]
        i3_s = g3[valid]
        pi = p_tensor[valid]

    pi_sum = float(pi.sum())
    if pi_sum > 0.0:
        pi = pi / pi_sum

    sb1 = np.minimum(brks[i1_s], brks[i2_s])
    sb2 = np.maximum(brks[i1_s], brks[i2_s])
    sh1 = np.minimum(hnos[i1_s], hnos[i2_s])
    sh2 = np.maximum(hnos[i1_s], hnos[i2_s])
    hid_to_idx = {str(h): idx for idx, h in enumerate(horse_ids)}

    k_states = len(pi)
    hit_mat = np.zeros((m, k_states), dtype=float)
    pools_arr = tickets["pool"].astype(str).to_numpy()
    keys_arr = tickets["ticket_key"].astype(str).to_numpy()

    for t_i in range(m):
        pool = pools_arr[t_i]
        t_key = keys_arr[t_i]
        if pool == "WIN":
            r_idx = hid_to_idx.get(t_key, -1)
            if r_idx >= 0:
                hit_mat[t_i] = (i1_s == r_idx).astype(float)
        elif pool == "PLACE":
            r_idx = hid_to_idx.get(t_key, -1)
            if r_idx >= 0:
                if k_places >= 3 and n >= 3:
                    hit_mat[t_i] = ((i1_s == r_idx) | (i2_s == r_idx) | (i3_s == r_idx)).astype(
                        float
                    )
                elif k_places >= 2:
                    hit_mat[t_i] = ((i1_s == r_idx) | (i2_s == r_idx)).astype(float)
        elif pool == "BRACKET_QUINELLA":
            parts = t_key.split(",")
            b1, b2 = sorted((int(parts[0]), int(parts[1])))
            hit_mat[t_i] = ((sb1 == b1) & (sb2 == b2)).astype(float)
        elif pool == "QUINELLA":
            parts = t_key.split(",")
            h1, h2 = sorted((int(parts[0]), int(parts[1])))
            hit_mat[t_i] = ((sh1 == h1) & (sh2 == h2)).astype(float)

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

    # For any degenerate 0-hit-prob row, preserve diagonal sd_ticket^2 so variance is never zeroed
    deg = ~((p_hit > 1e-12) & (p_hit < 1.0 - 1e-12))
    if deg.any():
        for idx_d in np.flatnonzero(deg):
            cov[idx_d, idx_d] = float(sd_arr[idx_d]) ** 2

    d_sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = d_sd[:, None] * d_sd[None, :]
    corr = np.divide(cov, denom, out=np.eye(m, dtype=float), where=denom > 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    return cov, corr


def _eligible_candidates(
    df: pd.DataFrame,
    *,
    scored_quarters: set[str],
    pools: Sequence[str],
    margin: float,
    require_dml: bool,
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
    ev = df["ev_cal"].to_numpy(dtype=float)
    sd = df["sd_ticket"].to_numpy(dtype=float)
    in_q = df["quarter"].astype(str).isin(scored_quarters).to_numpy(bool)
    in_p = df["pool"].astype(str).isin(set(pools)).to_numpy(bool)
    ok = (
        in_q
        & in_p
        & not_j
        & not_f
        & np.isfinite(ev)
        & (ev >= 1.0 + float(margin))
        & np.isfinite(sd)
        & (sd > 0.0)
    )
    if require_dml:
        ok &= df["conf_dml"].to_numpy(dtype=float) > 0.0
    if not ok.any():
        return df.iloc[:0].copy()
    sub = df.loc[ok].reset_index(drop=True).copy()
    sub["_sharpe"] = (sub["ev_cal"].to_numpy(float) - 1.0) / sub["sd_ticket"].to_numpy(float)
    return sub


def _top1_per_key(sub: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    if sub.empty:
        return sub.copy()
    ordered = sub.sort_values(
        [*group_cols, "_sharpe", "ev_cal", "pool", "ticket_key"],
        ascending=[*([True] * len(group_cols)), False, False, True, True],
        kind="mergesort",
    )
    return ordered.drop_duplicates(list(group_cols), keep="first").reset_index(drop=True)


def _greedy_covariance_race(
    pass_cands: pd.DataFrame,
    *,
    prior_tickets: pd.DataFrame | None,
    ord_card: RaceOrderingCard | None,
    max_total_tickets: int,
    lambda_var: float,
    min_utility: float,
    horizon_label: str,
) -> pd.DataFrame:
    """Greedily select tickets in one race across distinct pools under exact intra-race `Sigma_race`
    marginal variance penalty `(ev_cal - 1) - lambda_var * delta_var >= min_utility`."""
    if pass_cands.empty:
        return pass_cands.iloc[:0].copy()
    # Keep best candidate per pool within this pass
    cands = _top1_per_key(pass_cands, ("pool",))
    n_prior = 0 if prior_tickets is None or prior_tickets.empty else len(prior_tickets)
    if n_prior >= max_total_tickets:
        return cands.iloc[:0].copy()

    used_pools = (
        set(prior_tickets["pool"].astype(str).tolist())
        if n_prior > 0 and prior_tickets is not None
        else set()
    )
    cands = cands[~cands["pool"].astype(str).isin(used_pools)].reset_index(drop=True)
    if cands.empty:
        return cands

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
        cov, _ = ticket_covariance_race(
            combined,
            u=ord_card.u,
            gammas=ord_card.gammas,
            horse_ids=ord_card.horse_ids,
            horse_nos=ord_card.horse_nos,
            brackets=ord_card.brackets,
            k_places=ord_card.k_places,
        )
    else:
        # Conservative upper-bound fallback when ordering card is absent: perfect correlation
        sds = combined["sd_ticket"].to_numpy(dtype=float)
        cov = np.outer(sds, sds)

    sel_global: list[int] = list(range(n_prior))
    picked_local: list[int] = []
    ev_cands = cands["ev_cal"].to_numpy(dtype=float)
    sd_cands = cands["sd_ticket"].to_numpy(dtype=float)
    pool_cands = cands["pool"].astype(str).tolist()
    key_cands = cands["ticket_key"].astype(str).tolist()

    while len(sel_global) < max_total_tickets:
        best_choice: tuple[float, float, float, str, str, int] | None = None
        for loc_i in range(len(cands)):
            if loc_i in picked_local or pool_cands[loc_i] in used_pools:
                continue
            g_i = n_prior + loc_i
            cross_cov = sum(float(cov[g_i, s_j]) for s_j in sel_global)
            delta_var = float(cov[g_i, g_i]) + 2.0 * cross_cov
            util = (float(ev_cands[loc_i]) - 1.0) - float(lambda_var) * delta_var
            if util + 1e-12 < float(min_utility):
                continue
            u_sharpe = util / float(sd_cands[loc_i])
            # Sort key: highest u_sharpe, util, ev_cal, then lowest pool, ticket_key, loc_i
            cand_key = (
                -u_sharpe,
                -util,
                -float(ev_cands[loc_i]),
                pool_cands[loc_i],
                key_cands[loc_i],
                loc_i,
            )
            if best_choice is None or cand_key < best_choice:
                best_choice = cand_key

        if best_choice is None:
            break
        chosen_loc = best_choice[5]
        picked_local.append(chosen_loc)
        sel_global.append(n_prior + chosen_loc)
        used_pools.add(pool_cands[chosen_loc])

    if not picked_local:
        return cands.iloc[:0].copy()
    out = cands.iloc[picked_local].copy()
    out["pass_horizon"] = horizon_label
    return out


def route_playbook_tickets(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    ordering_lookup: Mapping[str, Mapping[str, RaceOrderingCard]],
    *,
    mode: str,
    margin: float,
    scored_quarters: Sequence[str],
    max_corr: float = DEFAULT_MAX_CORR,
    lambda_var: float = DEFAULT_LAMBDA_VAR,
    utility_margin_ratio: float = DEFAULT_UTILITY_MARGIN_RATIO,
    max_tickets: int = DEFAULT_MAX_TICKETS,
) -> pd.DataFrame:
    """Route tickets across `scored_quarters` under causal `T-3 -> BET` (`mode` in `MODES`)."""
    t3_all = candidates_by_decision["T-3"]
    bet_all = candidates_by_decision["BET"]
    lft.validate_locked_pools(t3_all)
    lft.validate_locked_pools(bet_all)
    mr.verify_causal_inputs(t3_all)
    mr.verify_causal_inputs(bet_all)

    q_set = {str(q) for q in scored_quarters}
    min_u = float(utility_margin_ratio) * float(margin)

    if mode == EITHER_OR_BEST1:
        t3_elig = _eligible_candidates(
            t3_all, scored_quarters=q_set, pools=T3_PASS_POOLS, margin=margin, require_dml=False
        )
        p1 = _top1_per_key(t3_elig, ("race_id",)).drop(columns=["_sharpe"], errors="ignore")
        p1["pass_horizon"] = "T-3"
        committed_rids = set(p1["race_id"].astype(str).tolist())

        bet_elig = _eligible_candidates(
            bet_all, scored_quarters=q_set, pools=LOCKED_POOLS, margin=margin, require_dml=False
        )
        bet_rem = bet_elig[~bet_elig["race_id"].astype(str).isin(committed_rids)]
        p2 = _top1_per_key(bet_rem, ("race_id",)).drop(columns=["_sharpe"], errors="ignore")
        p2["pass_horizon"] = "BET"
        return pd.concat([p1, p2], ignore_index=True)

    if mode == TWO_PASS_UNCORRELATED:
        t3_elig = _eligible_candidates(
            t3_all, scored_quarters=q_set, pools=T3_PASS_POOLS, margin=margin, require_dml=False
        )
        p1 = _top1_per_key(t3_elig, ("race_id",)).drop(columns=["_sharpe"], errors="ignore")
        p1["pass_horizon"] = "T-3"
        p1_by_rid = {str(r): grp for r, grp in p1.groupby("race_id", sort=False)}

        bet_elig = _eligible_candidates(
            bet_all, scored_quarters=q_set, pools=BET_PASS_POOLS, margin=margin, require_dml=False
        )
        if bet_elig.empty:
            return p1.reset_index(drop=True)

        bet_cards = ordering_lookup.get("BET", {})
        p2_parts: list[pd.DataFrame] = []
        for rid_raw, grp in bet_elig.groupby("race_id", sort=False):
            rid = str(rid_raw)
            prior = p1_by_rid.get(rid)
            if prior is None or prior.empty:
                best_b = _top1_per_key(grp, ("race_id",)).drop(columns=["_sharpe"], errors="ignore")
                best_b["pass_horizon"] = "BET"
                p2_parts.append(best_b)
                continue
            card = bet_cards.get(rid)
            if card is None:
                continue
            comb = pd.concat(
                [
                    prior[["pool", "ticket_key", "sd_ticket"]],
                    grp[["pool", "ticket_key", "sd_ticket"]],
                ],
                ignore_index=True,
            )
            _, corr = ticket_covariance_race(
                comb,
                u=card.u,
                gammas=card.gammas,
                horse_ids=card.horse_ids,
                horse_nos=card.horse_nos,
                brackets=card.brackets,
                k_places=card.k_places,
            )
            rho_to_p1 = corr[0, 1:]
            ok_corr = rho_to_p1 <= float(max_corr)
            if not ok_corr.any():
                continue
            kept = grp.iloc[np.flatnonzero(ok_corr)]
            best_b = _top1_per_key(kept, ("race_id",)).drop(columns=["_sharpe"], errors="ignore")
            best_b["pass_horizon"] = "BET"
            p2_parts.append(best_b)

        p2 = pd.concat(p2_parts, ignore_index=True) if p2_parts else p1.iloc[:0].copy()
        return pd.concat([p1, p2], ignore_index=True)

    if mode == TWO_PASS_CONFIDENCE_STACK:
        t3_elig = _eligible_candidates(
            t3_all, scored_quarters=q_set, pools=T3_PASS_POOLS, margin=margin, require_dml=True
        )
        t3_cards = ordering_lookup.get("T-3", {})
        p1_parts: list[pd.DataFrame] = []
        for rid_raw, grp in t3_elig.groupby("race_id", sort=False):
            rid = str(rid_raw)
            sel1 = _greedy_covariance_race(
                grp,
                prior_tickets=None,
                ord_card=t3_cards.get(rid),
                max_total_tickets=min(2, int(max_tickets)),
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

        bet_elig = _eligible_candidates(
            bet_all, scored_quarters=q_set, pools=BET_PASS_POOLS, margin=margin, require_dml=True
        )
        bet_cards = ordering_lookup.get("BET", {})
        p2_parts = []
        for rid_raw, grp in bet_elig.groupby("race_id", sort=False):
            rid = str(rid_raw)
            sel2 = _greedy_covariance_race(
                grp,
                prior_tickets=p1_by_rid.get(rid),
                ord_card=bet_cards.get(rid),
                max_total_tickets=int(max_tickets),
                lambda_var=lambda_var,
                min_utility=min_u,
                horizon_label="BET",
            )
            if not sel2.empty:
                p2_parts.append(sel2.drop(columns=["_sharpe"], errors="ignore"))
        p2 = pd.concat(p2_parts, ignore_index=True) if p2_parts else bet_elig.iloc[:0].copy()
        return pd.concat([p1, p2], ignore_index=True)

    if mode == SINGLE_HORIZON_BET_STACK:
        bet_elig = _eligible_candidates(
            bet_all, scored_quarters=q_set, pools=LOCKED_POOLS, margin=margin, require_dml=True
        )
        bet_cards = ordering_lookup.get("BET", {})
        parts: list[pd.DataFrame] = []
        for rid_raw, grp in bet_elig.groupby("race_id", sort=False):
            rid = str(rid_raw)
            sel = _greedy_covariance_race(
                grp,
                prior_tickets=None,
                ord_card=bet_cards.get(rid),
                max_total_tickets=int(max_tickets),
                lambda_var=lambda_var,
                min_utility=min_u,
                horizon_label="BET",
            )
            if not sel.empty:
                parts.append(sel.drop(columns=["_sharpe"], errors="ignore"))
        return pd.concat(parts, ignore_index=True) if parts else bet_elig.iloc[:0].copy()

    raise ValueError(f"unknown combination mode: {mode!r}")


def settle_playbook_tickets(tickets: pd.DataFrame, *, stake: float = STAKE) -> np.ndarray:
    """Settle routed playbook tickets at real JRA-VAN dividends, accounting for the exact count of
    active `BRACKET_QUINELLA` combinations per race in `adjust_realized_dividend`."""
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

    is_active_waku = (~is_ref) & (tickets["pool"].astype(str).to_numpy() == "BRACKET_QUINELLA")
    n_waku_map: dict[str, int] = {}
    if is_active_waku.any():
        for rid in tickets.loc[is_active_waku, "race_id"].astype(str):
            n_waku_map[rid] = n_waku_map.get(rid, 0) + 1

    active_hit = (~is_ref) & tickets["hit"].to_numpy(dtype=bool)
    if not active_hit.any():
        return out
    div = tickets["dividend"].to_numpy(dtype=float)[active_hit]
    bad = (~np.isfinite(div)) | (div <= 0.0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} backed winning ticket(s) without a positive dividend")

    pools_hit = tickets["pool"].astype(str).to_numpy()[active_hit]
    waku_hit = pools_hit == "BRACKET_QUINELLA"
    if waku_hit.any():
        p_yen = (
            tickets["pool_yen"].to_numpy(dtype=float)[active_hit][waku_hit]
            if "pool_yen" in tickets.columns
            else np.full(int(waku_hit.sum()), np.nan, dtype=float)
        )
        if "v_hat" in tickets.columns:
            vh = tickets["v_hat"].to_numpy(dtype=float)[active_hit][waku_hit]
            p_yen = np.where(np.isfinite(p_yen) & (p_yen > 0.0), p_yen, vh)
        bad_p = (~np.isfinite(p_yen)) | (p_yen <= 0.0)
        if bad_p.any():
            raise ValueError(
                f"{int(bad_p.sum())} winning WAKU ticket(s) lack positive pool_yen/v_hat"
            )
        hit_rids = tickets["race_id"].astype(str).to_numpy()[active_hit][waku_hit]
        n_c = np.array([max(1, n_waku_map.get(str(r), 1)) for r in hit_rids], dtype=float)
        div = div.copy()
        div[waku_hit] = ee.adjust_realized_dividend(
            div[waku_hit],
            p_yen,
            stake=lft.WAKU_CAPACITY_STAKE,
            n_combinations=n_c,
            payout_rate=lft.POOL_RATES["BRACKET_QUINELLA"],
        )
    out[active_hit] = div * (st_val / 100.0)
    return out


def _summarise_playbook(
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
    rec = settle_playbook_tickets(picked, stake=STAKE)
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

    sd_bet = float(np.std(rec[active] / st[active], ddof=1)) if int(active.sum()) >= 2 else np.nan
    return {
        "n_bets": n_bets,
        "n_races": n_races_bet,
        "n_multi_races": n_multi,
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


def _compute_combination_and_regime_mix(
    selected_by_variant: Mapping[str, pd.DataFrame],
    *,
    boot: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mix_rows: list[dict[str, Any]] = []
    reg_rows: list[dict[str, Any]] = []

    for v_name, picked in selected_by_variant.items():
        if picked.empty:
            continue
        with_rec = picked.copy()
        with_rec["_rec"] = settle_playbook_tickets(with_rec, stake=STAKE)
        with_rec["_st"] = float(STAKE)
        race_pat = (
            with_rec.groupby("race_id", sort=False)["pool"]
            .apply(lambda s: "+".join(sorted(s.astype(str).tolist())))
            .to_dict()
        )
        with_rec["combo_pattern"] = with_rec["race_id"].astype(str).map(race_pat)
        tot_active_races = int(with_rec["race_id"].nunique())

        for pat, grp in with_rec.groupby("combo_pattern", sort=True):
            n_r = int(grp["race_id"].nunique())
            summ = _summarise_playbook(grp, total_races=tot_active_races, boot=boot)
            mix_rows.append(
                {
                    "variant": v_name,
                    "combo_pattern": str(pat),
                    "is_stacked": "+" in str(pat),
                    "active_race_share": float(n_r / max(tot_active_races, 1)),
                    **summ,
                }
            )

        if "class_tier" in with_rec.columns:
            for (tier, pat), grp in with_rec.groupby(["class_tier", "combo_pattern"], sort=True):
                reg_rows.append(
                    {
                        "variant": v_name,
                        "class_tier": str(tier),
                        "combo_pattern": str(pat),
                        "n_races": int(grp["race_id"].nunique()),
                        "n_bets": len(grp),
                        "return_per_100": float(100.0 * grp["_rec"].sum() / grp["_st"].sum()),
                    }
                )

    return pd.DataFrame(mix_rows), pd.DataFrame(reg_rows)


def variant_name(mode: str, margin: float) -> str:
    return f"{mode}:m{margin:.2f}"


def all_variant_specs(
    *,
    margins: Sequence[float] = DEFAULT_MARGINS,
) -> list[tuple[str, float]]:
    return [(str(mode), float(m)) for mode in MODES for m in margins]


def record_params(
    spec: Mapping[str, Any],
    *,
    mode: str,
    margin: float,
) -> dict[str, Any]:
    horizon = "BET" if mode == SINGLE_HORIZON_BET_STACK else "T-3_then_BET"
    return {
        "pool": MULTIPOOL,
        "mode": str(mode),
        "horizon": horizon,
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": MULTIPOOL,
            "rule": (
                f"flat ¥{STAKE:.0f} locked-4-pool {mode} ({horizon}) "
                f"when EV_cal >= {1.0 + float(margin):.2f}"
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
    max_corr: float = DEFAULT_MAX_CORR,
    lambda_var: float = DEFAULT_LAMBDA_VAR,
    utility_margin_ratio: float = DEFAULT_UTILITY_MARGIN_RATIO,
    max_tickets: int = DEFAULT_MAX_TICKETS,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if not quarters:
        raise ValueError("quarters must be non-empty")
    v_specs = all_variant_specs(margins=margins)
    rules = [variant_name(mode, m) for mode, m in v_specs]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3", "BET"],
        "quarters": [str(q) for q in quarters],
        "scored_quarters": [str(q) for q in quarters],
        "pools": [str(p) for p in pools],
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "modes": list(MODES),
        "margins": [float(m) for m in margins],
        "max_corr": float(max_corr),
        "lambda_var": float(lambda_var),
        "utility_margin_ratio": float(utility_margin_ratio),
        "max_tickets": int(max_tickets),
        "waku_capacity_stake_yen": float(lft.WAKU_CAPACITY_STAKE),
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
    if returns_df.empty:
        return {
            "variant": variant_name(TWO_PASS_CONFIDENCE_STACK, 0.04),
            "mode": TWO_PASS_CONFIDENCE_STACK,
            "margin": 0.04,
        }
    valid = returns_df[
        (returns_df["n_bets"] > 0) & np.isfinite(returns_df["return_per_100"].to_numpy(float))
    ].copy()
    if valid.empty:
        return {
            "variant": variant_name(TWO_PASS_CONFIDENCE_STACK, 0.04),
            "mode": TWO_PASS_CONFIDENCE_STACK,
            "margin": 0.04,
        }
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
        "mode": str(best["mode"]),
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
) -> CombinationPlaybookResult:
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    margins = [float(m) for m in spec["margins"]]
    max_corr = float(spec["max_corr"])
    lambda_var = float(spec["lambda_var"])
    util_ratio = float(spec["utility_margin_ratio"])
    max_tickets = int(spec["max_tickets"])
    boot = spec["bootstrap"]

    t3_in = candidates_by_decision["T-3"]
    bet_in = candidates_by_decision["BET"]
    lft.validate_locked_pools(t3_in)
    lft.validate_locked_pools(bet_in)
    mr.verify_causal_inputs(t3_in)
    mr.verify_causal_inputs(bet_in)

    ord_lookup = precompute_race_ordering_lookup(ordering_by_decision)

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

    for mode, m in all_variant_specs(margins=margins):
        v_name = variant_name(mode, m)
        say(f"[#1360] routing & scoring {v_name}")
        picked = route_playbook_tickets(
            candidates_by_decision,
            ord_lookup,
            mode=mode,
            margin=m,
            scored_quarters=scored_quarters,
            max_corr=max_corr,
            lambda_var=lambda_var,
            utility_margin_ratio=util_ratio,
            max_tickets=max_tickets,
        )
        selected_by_v[v_name] = picked
        summ = _summarise_playbook(picked, total_races=total_races, boot=boot)
        ret_rows.append({"mode": mode, "margin": m, "variant": v_name, **summ})

        if picked.empty:
            per_variant_race_loss[v_name] = pd.Series(0.0, index=all_rids)
        else:
            rec_arr = settle_playbook_tickets(picked, stake=STAKE)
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
                components={"model": "combination_playbook", "mode": mode},
                params=record_params(spec, mode=mode, margin=m),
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
    combo_mix, reg_mix = _compute_combination_and_regime_mix(selected_by_v, boot=boot)
    ret_df = pd.DataFrame(ret_rows)
    rec_choice = _choose_recommended(ret_df)

    return CombinationPlaybookResult(
        returns=ret_df,
        combination_mix=combo_mix,
        regime_mix=reg_mix,
        spa=spa_res,
        stepm=stepm_res,
        recommended=rec_choice,
        selected_by_variant=selected_by_v,
        variant_count=registry.family_size(fam_id),
    )
