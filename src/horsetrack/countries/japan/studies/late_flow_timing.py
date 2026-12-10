"""T-3 vs BET adverse-selection, late-flow gate & Bracket Quinella OOF export (#1358, epic #1185).

Locked low/moderate-variance candidate pool set (owner decision 2026-12-10):
- `WIN` (80.0% payout rate)
- `PLACE` (80.0% payout rate)
- `BRACKET_QUINELLA` (枠連, 77.5% payout rate, 9+ declared starters, priced & settled with explicit
  ¥1,000 own-stake capacity dilution)
- `QUINELLA` (馬連, 77.5% payout rate)
(`WIDE`, `TRIO`, and `FORECAST` are excluded.)

Evaluates:
1. Causal out-of-fold per-quarter `BRACKET_QUINELLA` candidate export
   (`train_end_quarter < quarter`) with active decision-time bracket-horse membership lists
   (`horse_ids`, pipe-delimited).
2. `T-3 -> BET` implied-share drift `delta_ln_q = ln q_BET - ln q_T3` (strictly observable at `BET`,
   never used at `T-3`), adverse-selection tercile diagnostics, and prior-quarter (`< quarter_k`)
   adverse-flow veto cutpoints.
3. Frozen 42-variant timing family across `m in {0.05, 0.10, 0.12}`:
   - Single-pool (`4 pools x 3 policies {t3_commit, bet_plain, bet_flow_veto} x 3 margins = 36`)
   - Causal two-pass portfolio (`T-3` pass on `WIN` + `BRACKET_QUINELLA` -> `BET` pass on `PLACE` +
     `QUINELLA`, with and without `BET` flow veto: `2 x 3 = 6`), jointly tested via Hansen's SPA and
     Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval import snooping
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1358
FAMILY_ID = "japan-late-flow-timing-v1"
HYPOTHESIS_ID = "E1358"
STAKE = wr.STAKE
WAKU_CAPACITY_STAKE = 1000.0

LOCKED_POOLS = ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")
MULTIPOOL = "MULTIPOOL"
T3_PASS_POOLS = ("WIN", "BRACKET_QUINELLA")
BET_PASS_POOLS = ("PLACE", "QUINELLA")

POOL_RATES: dict[str, float] = {
    "WIN": 0.80,
    "PLACE": 0.80,
    "BRACKET_QUINELLA": 0.775,
    "QUINELLA": 0.775,
    MULTIPOOL: 0.7875,
}

T3_COMMIT = "t3_commit"
BET_PLAIN = "bet_plain"
BET_FLOW_VETO = "bet_flow_veto"
SINGLE_POOL_POLICIES = (T3_COMMIT, BET_PLAIN, BET_FLOW_VETO)

NATURAL_TWO_PASS = "natural_two_pass"
NATURAL_TWO_PASS_VETO = "natural_two_pass_veto"
PORTFOLIO_POLICIES = (NATURAL_TWO_PASS, NATURAL_TWO_PASS_VETO)

DEFAULT_MARGINS = (0.05, 0.10, 0.12)
DEFAULT_VETO_QUANTILE = 0.25
BLOCK_SIZE = 5
STEPM_FWER = 0.05


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class LateFlowTimingResult:
    returns: pd.DataFrame
    flow_diagnostics: pd.DataFrame
    cutpoints: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    variant_count: int


def prev_quarter(q: str) -> str:
    y, qn = int(str(q)[:4]), int(str(q)[5])
    return f"{y - 1}Q4" if qn == 1 else f"{y}Q{qn - 1}"


def validate_locked_pools(df: pd.DataFrame) -> None:
    """Fail closed if any candidate row carries a pool outside `LOCKED_POOLS`."""
    if "pool" not in df.columns:
        raise ValueError("candidates require a 'pool' column")
    seen = set(df["pool"].astype(str).unique().tolist())
    disallowed = sorted(seen - set(LOCKED_POOLS))
    if disallowed:
        raise ValueError(
            f"candidates contain pools outside locked pools {LOCKED_POOLS}: {disallowed}"
        )


def export_bracket_quinella_oof(
    waku_by_decision: Mapping[str, pd.DataFrame],
    *,
    quarters: Sequence[str],
    export_quarters: Sequence[str],
    export_root: Path,
    stem: str,
    prior_weight: float = ee.DEFAULT_PRIOR_WEIGHT,
    depth_quantile: float = ee.DEFAULT_DEPTH_QUANTILE,
    capacity_stake: float = WAKU_CAPACITY_STAKE,
) -> list[Path]:
    """Fit strictly prior-quarter (`< q`) OOF `alpha`, p25 `V_hat(class_tier)`, and `kappa_b` on
    eligible flat non-floor `BRACKET_QUINELLA` boards, and export per-quarter OOF candidate parquets
    carrying `train_end_quarter < quarter`, `EV_cap1000`, `SD_ticket`, and `horse_ids`."""
    qs = [str(q) for q in quarters]
    exp_qs = [str(q) for q in export_quarters]
    rate = float(POOL_RATES["BRACKET_QUINELLA"])
    written: list[Path] = []

    for dec, raw in waku_by_decision.items():
        sub_raw = raw[raw["quarter"].astype(str).isin(qs)].reset_index(drop=True)
        df = sub_raw.loc[ee._eligible_race_mask(sub_raw)].reset_index(drop=True).copy()
        if df.empty:
            continue
        df["q_pool"] = ee.anchor_q_single_winner(df["odds_d"], df["race_id"])

        p_blend = np.full(len(df), np.nan, dtype=float)
        v_hat = np.full(len(df), np.nan, dtype=float)
        q_arr = df["quarter"].astype(str).to_numpy()
        cls_arr = df["class_tier"].astype(str).to_numpy()

        for q in qs[1:]:
            alpha_q = ee.fit_exotic_blend_alpha(df, q)
            v_map = ee.fit_pool_depth_oof(df, q, quantile=depth_quantile)
            qm = q_arr == q
            if qm.any():
                sub_q = df.loc[qm]
                p_blend[qm] = ee.blend_single_winner_probs(
                    sub_q["q_pool"], sub_q["p_order"], sub_q["race_id"], alpha=alpha_q
                )
                g_def = v_map["__global__"]
                v_hat[qm] = np.array([v_map.get(c, g_def) for c in cls_arr[qm]], dtype=float)

        df["p_blend"] = p_blend
        df["v_hat"] = v_hat
        df["kappa_b"] = ee.calibrate_exotic_kappa_oof(
            df, edges=ee.BRACKET_ODDS_EDGES, prior_weight=prior_weight
        )
        df["expected_odds_pre"] = np.clip(
            df["kappa_b"].to_numpy(float) * df["odds_d"].to_numpy(float),
            ee.MIN_ODDS,
            ee.MAX_ODDS,
        )
        df["expected_odds_cap1000"] = ee.after_stake_odds(
            df["v_hat"].to_numpy(float),
            df["expected_odds_pre"].to_numpy(float),
            stake=float(capacity_stake),
            n_combinations=1,
            payout_rate=rate,
        )
        p_arr = df["p_blend"].to_numpy(float)
        o_cap = df["expected_odds_cap1000"].to_numpy(float)
        df["ev"] = p_arr * o_cap
        df["sd_ticket"] = np.sqrt(np.maximum(p_arr * (1.0 - p_arr), 0.0)) * o_cap

        for q in exp_qs:
            q_df = df[df["quarter"].astype(str) == q].reset_index(drop=True).copy()
            # Export priced live combinations with finite OOF predictions
            ok = (
                np.isfinite(q_df["odds_d"].to_numpy(float))
                & np.isfinite(q_df["ev"].to_numpy(float))
                & np.isfinite(q_df["sd_ticket"].to_numpy(float))
                & (q_df["sd_ticket"].to_numpy(float) > 0.0)
            )
            q_df = q_df.loc[ok].reset_index(drop=True)
            out_df = pd.DataFrame(
                {
                    "race_id": q_df["race_id"].astype(str),
                    "combination": q_df["combination"].astype(str),
                    "race_date": pd.to_datetime(q_df["race_date"]),
                    "quarter": q,
                    "train_end_quarter": prev_quarter(q),
                    "class_tier": q_df["class_tier"].astype(str),
                    "pool": "BRACKET_QUINELLA",
                    "odds_d": q_df["odds_d"].to_numpy(float),
                    "q_pool": q_df["q_pool"].to_numpy(float),
                    "p_order": q_df["p_order"].to_numpy(float),
                    "p_blend": q_df["p_blend"].to_numpy(float),
                    "v_hat": q_df["v_hat"].to_numpy(float),
                    "kappa_b": q_df["kappa_b"].to_numpy(float),
                    "expected_odds_pre": q_df["expected_odds_pre"].to_numpy(float),
                    "expected_odds_cap1000": q_df["expected_odds_cap1000"].to_numpy(float),
                    "ev": q_df["ev"].to_numpy(float),
                    "sd_ticket": q_df["sd_ticket"].to_numpy(float),
                    "horse_ids": q_df["horse_ids"].astype(str)
                    if "horse_ids" in q_df.columns
                    else "",
                }
            )
            mr.verify_causal_inputs(out_df)
            dest = Path(export_root) / str(dec) / stem / q / "bracket-candidates.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(dest, index=False)
            written.append(dest)
    return written


def attach_late_flow_moves(t3_df: pd.DataFrame, bet_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Attach `delta_ln_q = ln(q_BET) - ln(q_T3)` ONLY to `BET` rows; `T-3` stays strictly blind to
    every `BET` column."""
    validate_locked_pools(t3_df)
    validate_locked_pools(bet_df)
    mr.verify_causal_inputs(t3_df)
    mr.verify_causal_inputs(bet_df)

    t3_clean = t3_df.reset_index(drop=True).copy()
    bet_out = bet_df.reset_index(drop=True).copy()

    t3_lookup = (
        t3_clean[["race_id", "pool", "ticket_key", "q_pool_d"]]
        .drop_duplicates(["race_id", "pool", "ticket_key"], keep="last")
        .rename(columns={"q_pool_d": "_q_t3"})
    )
    bet_out = bet_out.merge(t3_lookup, on=["race_id", "pool", "ticket_key"], how="left")
    q_bet = pd.to_numeric(bet_out["q_pool_d"], errors="coerce").to_numpy(dtype=float)
    q_t3 = pd.to_numeric(bet_out["_q_t3"], errors="coerce").to_numpy(dtype=float)
    both_ok = np.isfinite(q_bet) & (q_bet > 0.0) & np.isfinite(q_t3) & (q_t3 > 0.0)
    bet_out["delta_ln_q"] = np.where(
        both_ok,
        np.log(np.where(both_ok, q_bet, 1.0)) - np.log(np.where(both_ok, q_t3, 1.0)),
        np.nan,
    )
    bet_out = bet_out.drop(columns=["_q_t3"])
    return {"T-3": t3_clean, "BET": bet_out}


def fit_adverse_flow_cutpoints(
    bet_df: pd.DataFrame,
    quarter: str,
    *,
    veto_quantile: float = DEFAULT_VETO_QUANTILE,
) -> dict[str, float]:
    """Fit per-pool adverse-flow cutpoints `quantile(delta_ln_q, veto_quantile)` strictly on
    prior quarters `< quarter` among eligible positive-edge candidates (`ev >= 1.0`)."""
    prior = bet_df[bet_df["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no earlier rows before {quarter}")
    not_jump = (
        ~prior["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in prior.columns
        else np.ones(len(prior), dtype=bool)
    )
    not_floor = (
        ~prior["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in prior.columns
        else np.ones(len(prior), dtype=bool)
    )
    ev = prior["ev"].to_numpy(dtype=float)
    dlq = prior["delta_ln_q"].to_numpy(dtype=float)
    elig = not_jump & not_floor & np.isfinite(ev) & (ev >= 1.0) & np.isfinite(dlq)
    sub = prior.loc[elig]

    out: dict[str, float] = {}
    q_val = float(veto_quantile)
    for pool in LOCKED_POOLS:
        vals = sub.loc[sub["pool"].astype(str) == pool, "delta_ln_q"].to_numpy(dtype=float)
        out[pool] = float(np.quantile(vals, q_val)) if len(vals) >= 10 else -np.inf
    return out


def _top1_by_group(df: pd.DataFrame, *, group_cols: Sequence[str], margin: float) -> pd.DataFrame:
    """Vectorized top-1 `(ev - 1) / sd_ticket` selection per `group_cols` clearing `ev >= 1 + m`."""
    if df.empty:
        return df.iloc[:0].copy()
    not_jump = (
        ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    not_floor = (
        ~df["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    ev = df["ev"].to_numpy(dtype=float)
    sd = df["sd_ticket"].to_numpy(dtype=float)
    ok = (
        not_jump
        & not_floor
        & np.isfinite(ev)
        & (ev >= 1.0 + float(margin))
        & np.isfinite(sd)
        & (sd > 0.0)
    )
    if not ok.any():
        return df.iloc[:0].copy()
    sub = df.loc[ok].reset_index(drop=True).copy()
    sub["_sharpe"] = (sub["ev"].to_numpy(float) - 1.0) / sub["sd_ticket"].to_numpy(float)
    sort_cols = [*group_cols, "_sharpe", "ev", "pool", "ticket_key"]
    asc = [*([True] * len(group_cols)), False, False, True, True]
    sub = sub.sort_values(sort_cols, ascending=asc, kind="mergesort")
    picked = sub.drop_duplicates(list(group_cols), keep="first").drop(columns=["_sharpe"])
    return picked.reset_index(drop=True)


def select_policy_tickets(
    aligned_by_decision: Mapping[str, pd.DataFrame],
    *,
    policy: str,
    pool: str,
    margin: float,
    scored_quarters: Sequence[str],
    cutpoints_by_quarter: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    """Select tickets across `scored_quarters` for `(policy, pool, margin)`.
    - `t3_commit` reads ONLY `aligned_by_decision["T-3"]`.
    - `bet_plain` reads `aligned_by_decision["BET"]`.
    - `bet_flow_veto` vetoes `BET` candidates whose `delta_ln_q < cutpoint[quarter][pool]`.
    - `natural_two_pass` / `natural_two_pass_veto` selects at most 1 `T-3` ticket across
      `("WIN", "BRACKET_QUINELLA")` and at most 1 `BET` ticket across `("PLACE", "QUINELLA")`."""
    q_set = {str(q) for q in scored_quarters}
    if cutpoints_by_quarter is None and policy in (BET_FLOW_VETO, NATURAL_TWO_PASS_VETO):
        bet_all = aligned_by_decision["BET"]
        cutpoints_by_quarter = {
            str(q): fit_adverse_flow_cutpoints(bet_all, str(q)) for q in scored_quarters
        }

    if policy == T3_COMMIT:
        t3 = aligned_by_decision["T-3"]
        sub = t3[(t3["quarter"].astype(str).isin(q_set)) & (t3["pool"].astype(str) == pool)]
        return _top1_by_group(sub, group_cols=("race_id",), margin=margin)

    if policy == BET_PLAIN:
        bet = aligned_by_decision["BET"]
        sub = bet[(bet["quarter"].astype(str).isin(q_set)) & (bet["pool"].astype(str) == pool)]
        return _top1_by_group(sub, group_cols=("race_id",), margin=margin)

    if policy == BET_FLOW_VETO:
        bet = aligned_by_decision["BET"]
        sub = bet[
            (bet["quarter"].astype(str).isin(q_set)) & (bet["pool"].astype(str) == pool)
        ].copy()
        if sub.empty:
            return sub
        assert cutpoints_by_quarter is not None
        cuts = np.array(
            [float(cutpoints_by_quarter[str(q)][pool]) for q in sub["quarter"]], dtype=float
        )
        dlq = sub["delta_ln_q"].to_numpy(dtype=float)
        keep = (~np.isfinite(dlq)) | (dlq >= cuts)
        return _top1_by_group(sub.loc[keep], group_cols=("race_id",), margin=margin)

    if policy in (NATURAL_TWO_PASS, NATURAL_TWO_PASS_VETO):
        if pool != MULTIPOOL:
            raise ValueError(f"{policy} requires pool={MULTIPOOL!r}, got {pool!r}")
        t3 = aligned_by_decision["T-3"]
        t3_sub = t3[
            t3["quarter"].astype(str).isin(q_set) & t3["pool"].astype(str).isin(T3_PASS_POOLS)
        ]
        pass1 = _top1_by_group(t3_sub, group_cols=("race_id",), margin=margin)

        bet = aligned_by_decision["BET"]
        bet_sub = bet[
            bet["quarter"].astype(str).isin(q_set) & bet["pool"].astype(str).isin(BET_PASS_POOLS)
        ].copy()
        if policy == NATURAL_TWO_PASS_VETO and not bet_sub.empty:
            assert cutpoints_by_quarter is not None
            cuts = np.array(
                [
                    float(cutpoints_by_quarter[str(q)][str(p)])
                    for q, p in zip(bet_sub["quarter"], bet_sub["pool"], strict=True)
                ],
                dtype=float,
            )
            dlq = bet_sub["delta_ln_q"].to_numpy(dtype=float)
            bet_sub = bet_sub.loc[(~np.isfinite(dlq)) | (dlq >= cuts)]
        pass2 = _top1_by_group(bet_sub, group_cols=("race_id",), margin=margin)
        return pd.concat([pass1, pass2], ignore_index=True)

    raise ValueError(f"unknown timing policy: {policy!r}")


def settle_locked_tickets(tickets: pd.DataFrame, *, stake: float = STAKE) -> np.ndarray:
    """Settle `LOCKED_POOLS` tickets at real JRA-VAN dividends, applying JRA non-starter/pool
    refunds and `¥1,000` own-stake dividend dilution on `BRACKET_QUINELLA`."""
    if tickets.empty:
        return np.zeros(0, dtype=float)
    st_val = float(stake)
    starter = tickets["starter"].to_numpy(dtype=bool)
    refunded = (
        tickets["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in tickets.columns
        else np.zeros(len(tickets), dtype=bool)
    )
    is_ref = (~starter) | refunded
    out = np.where(is_ref, st_val, 0.0)

    active_hit = (~is_ref) & tickets["hit"].to_numpy(dtype=bool)
    if not active_hit.any():
        return out
    div = tickets["dividend"].to_numpy(dtype=float)[active_hit]
    bad = (~np.isfinite(div)) | (div <= 0.0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} backed winning ticket(s) without a positive dividend")
    pools_hit = tickets["pool"].astype(str).to_numpy()[active_hit]
    is_waku = pools_hit == "BRACKET_QUINELLA"
    if is_waku.any():
        if "pool_yen" not in tickets.columns and "v_hat" not in tickets.columns:
            raise ValueError(
                "winning BRACKET_QUINELLA tickets require pool_yen or v_hat for capacity dilution"
            )
        p_yen = (
            tickets["pool_yen"].to_numpy(dtype=float)[active_hit][is_waku]
            if "pool_yen" in tickets.columns
            else np.full(int(is_waku.sum()), np.nan, dtype=float)
        )
        if "v_hat" in tickets.columns:
            vh = tickets["v_hat"].to_numpy(dtype=float)[active_hit][is_waku]
            p_yen = np.where(np.isfinite(p_yen) & (p_yen > 0.0), p_yen, vh)
        bad_p = (~np.isfinite(p_yen)) | (p_yen <= 0.0)
        if bad_p.any():
            raise ValueError(
                f"{int(bad_p.sum())} winning WAKU ticket(s) lack positive pool_yen/v_hat"
            )
        div = div.copy()
        div[is_waku] = ee.adjust_realized_dividend(
            div[is_waku],
            p_yen,
            stake=WAKU_CAPACITY_STAKE,
            n_combinations=1,
            payout_rate=POOL_RATES["BRACKET_QUINELLA"],
        )
    out[active_hit] = div * (st_val / 100.0)
    return out


def summarise_tickets(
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
    rec = settle_locked_tickets(picked, stake=STAKE)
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
    n_races_bet = int(picked["race_id"].nunique())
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


def variant_name(pool: str, policy: str, margin: float) -> str:
    return f"{pool}:{policy}:m{margin:.2f}"


def all_variant_specs(
    *,
    pools: Sequence[str] = LOCKED_POOLS,
    margins: Sequence[float] = DEFAULT_MARGINS,
) -> list[tuple[str, str, float]]:
    out: list[tuple[str, str, float]] = []
    for p in pools:
        for pol in SINGLE_POOL_POLICIES:
            for m in margins:
                out.append((str(p), str(pol), float(m)))
    for pol in PORTFOLIO_POLICIES:
        for m in margins:
            out.append((MULTIPOOL, str(pol), float(m)))
    return out


def record_params(
    spec: Mapping[str, Any],
    *,
    pool: str,
    policy: str,
    margin: float,
) -> dict[str, Any]:
    rate = float(POOL_RATES[pool])
    horizon = "T-3" if policy == T3_COMMIT else ("T-3_then_BET" if pool == MULTIPOOL else "BET")
    return {
        "pool": str(pool),
        "policy": str(policy),
        "horizon": horizon,
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": str(pool),
            "rule": (f"flat ¥{STAKE:.0f} {pool} ({policy}) when EV >= {1.0 + float(margin):.2f}"),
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
    veto_quantile: float = DEFAULT_VETO_QUANTILE,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if len(quarters) < 2:
        raise ValueError("quarters must include at least 1 burn-in quarter and 1 scored quarter")
    v_specs = all_variant_specs(pools=pools, margins=margins)
    rules = [variant_name(p, pol, m) for p, pol, m in v_specs]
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
        "single_pool_policies": list(SINGLE_POOL_POLICIES),
        "portfolio_policies": list(PORTFOLIO_POLICIES),
        "margins": [float(m) for m in margins],
        "veto_quantile": float(veto_quantile),
        "waku_capacity_stake_yen": float(WAKU_CAPACITY_STAKE),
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


def _compute_flow_diagnostics(
    aligned: Mapping[str, pd.DataFrame],
    *,
    scored_quarters: Sequence[str],
    total_races: int,
    boot: Mapping[str, Any],
) -> pd.DataFrame:
    """Decompose `T-3` top-1 overlays (`ev >= 1.05`) by:
    1. `T-3_to_BET`: subsequent `T-3 -> BET` flow tercile (`delta_ln_q`, observable at `BET`).
    2. `T-10_to_T-3`: pre-decision `T-10 -> T-3` flow tercile (`delta_ln_q_pre_t3`, observable at
       `T-3` when present on `aligned["T-3"]`).
    Tercile cutpoints are always fitted strictly on `< quarter_k`."""
    t3_all = aligned["T-3"]
    bet_all = aligned["BET"]
    dlq_map = bet_all[["race_id", "pool", "ticket_key", "delta_ln_q"]].drop_duplicates(
        ["race_id", "pool", "ticket_key"], keep="last"
    )
    rows: list[dict[str, Any]] = []
    for pool in LOCKED_POOLS:
        bucket_frames: dict[str, list[pd.DataFrame]] = {
            "faded_bottom_tercile": [],
            "neutral_mid_tercile": [],
            "confirmed_top_tercile": [],
        }
        for q in scored_quarters:
            not_j = (
                ~bet_all["is_jump"].fillna(False).to_numpy(bool)
                if "is_jump" in bet_all.columns
                else np.ones(len(bet_all), dtype=bool)
            )
            not_f = (
                ~bet_all["floor_bound"].fillna(False).to_numpy(bool)
                if "floor_bound" in bet_all.columns
                else np.ones(len(bet_all), dtype=bool)
            )
            prior = bet_all[
                not_j
                & not_f
                & (bet_all["quarter"].astype(str) < str(q))
                & (bet_all["pool"].astype(str) == pool)
                & (bet_all["ev"].to_numpy(float) >= 1.0)
            ]
            p_vals = prior["delta_ln_q"].dropna().to_numpy(dtype=float)
            c1, c2 = (
                (float(np.quantile(p_vals, 1.0 / 3.0)), float(np.quantile(p_vals, 2.0 / 3.0)))
                if len(p_vals) >= 12
                else (-0.02, 0.02)
            )
            t3_q = _top1_by_group(
                t3_all[
                    (t3_all["quarter"].astype(str) == str(q)) & (t3_all["pool"].astype(str) == pool)
                ],
                group_cols=("race_id",),
                margin=0.05,
            )
            if t3_q.empty:
                continue
            joined = t3_q.merge(dlq_map, on=["race_id", "pool", "ticket_key"], how="left")
            d_arr = joined["delta_ln_q"].to_numpy(dtype=float)
            ok_d = np.isfinite(d_arr)
            bucket_frames["faded_bottom_tercile"].append(joined.loc[ok_d & (d_arr <= c1)])
            bucket_frames["neutral_mid_tercile"].append(
                joined.loc[ok_d & (d_arr > c1) & (d_arr <= c2)]
            )
            bucket_frames["confirmed_top_tercile"].append(joined.loc[ok_d & (d_arr > c2)])

        for b_name, parts in bucket_frames.items():
            b_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            summ = summarise_tickets(b_df, total_races=total_races, boot=boot)
            rows.append({"horizon": "T-3_to_BET", "pool": pool, "flow_tercile": b_name, **summ})

    if "delta_ln_q_pre_t3" in t3_all.columns:
        for pool in LOCKED_POOLS:
            pre_frames: dict[str, list[pd.DataFrame]] = {
                "faded_bottom_tercile": [],
                "neutral_mid_tercile": [],
                "confirmed_top_tercile": [],
            }
            for q in scored_quarters:
                not_j = (
                    ~t3_all["is_jump"].fillna(False).to_numpy(bool)
                    if "is_jump" in t3_all.columns
                    else np.ones(len(t3_all), dtype=bool)
                )
                not_f = (
                    ~t3_all["floor_bound"].fillna(False).to_numpy(bool)
                    if "floor_bound" in t3_all.columns
                    else np.ones(len(t3_all), dtype=bool)
                )
                prior_t3 = t3_all[
                    not_j
                    & not_f
                    & (t3_all["quarter"].astype(str) < str(q))
                    & (t3_all["pool"].astype(str) == pool)
                    & (t3_all["ev"].to_numpy(float) >= 1.0)
                ]
                pv = prior_t3["delta_ln_q_pre_t3"].dropna().to_numpy(dtype=float)
                c1, c2 = (
                    (float(np.quantile(pv, 1.0 / 3.0)), float(np.quantile(pv, 2.0 / 3.0)))
                    if len(pv) >= 12
                    else (-0.02, 0.02)
                )
                t3_q = _top1_by_group(
                    t3_all[
                        (t3_all["quarter"].astype(str) == str(q))
                        & (t3_all["pool"].astype(str) == pool)
                    ],
                    group_cols=("race_id",),
                    margin=0.05,
                )
                if t3_q.empty:
                    continue
                d_pre = t3_q["delta_ln_q_pre_t3"].to_numpy(dtype=float)
                ok_p = np.isfinite(d_pre)
                pre_frames["faded_bottom_tercile"].append(t3_q.loc[ok_p & (d_pre <= c1)])
                pre_frames["neutral_mid_tercile"].append(
                    t3_q.loc[ok_p & (d_pre > c1) & (d_pre <= c2)]
                )
                pre_frames["confirmed_top_tercile"].append(t3_q.loc[ok_p & (d_pre > c2)])
            for b_name, parts in pre_frames.items():
                b_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                summ = summarise_tickets(b_df, total_races=total_races, boot=boot)
                rows.append(
                    {"horizon": "T-10_to_T-3", "pool": pool, "flow_tercile": b_name, **summ}
                )
    return pd.DataFrame(rows)


def score_study(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> LateFlowTimingResult:
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    pools = [str(p) for p in spec["pools"]]
    margins = [float(m) for m in spec["margins"]]
    veto_q = float(spec["veto_quantile"])
    boot = spec["bootstrap"]

    t3_in = candidates_by_decision["T-3"]
    bet_in = candidates_by_decision["BET"]
    t3_sub = t3_in[t3_in["quarter"].astype(str).isin(quarters)].reset_index(drop=True)
    bet_sub = bet_in[bet_in["quarter"].astype(str).isin(quarters)].reset_index(drop=True)
    aligned = attach_late_flow_moves(t3_sub, bet_sub)

    cutpoints_by_q: dict[str, dict[str, float]] = {}
    cut_rows: list[dict[str, Any]] = []
    for q in scored_quarters:
        c_map = fit_adverse_flow_cutpoints(aligned["BET"], q, veto_quantile=veto_q)
        cutpoints_by_q[q] = c_map
        for p_name, c_val in c_map.items():
            cut_rows.append({"quarter": q, "pool": p_name, "veto_cut_delta_ln_q": c_val})

    # Scored race universe across T-3 and BET
    scored_meta = pd.concat(
        [
            aligned["T-3"].loc[
                aligned["T-3"]["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
            aligned["BET"].loc[
                aligned["BET"]["quarter"].astype(str).isin(scored_quarters),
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

    for pool, pol, m in all_variant_specs(pools=pools, margins=margins):
        v_name = variant_name(pool, pol, m)
        say(f"[#1358] scoring {v_name}")
        picked = select_policy_tickets(
            aligned,
            policy=pol,
            pool=pool,
            margin=m,
            scored_quarters=scored_quarters,
            cutpoints_by_quarter=cutpoints_by_q,
        )
        summ = summarise_tickets(picked, total_races=total_races, boot=boot)
        ret_rows.append({"pool": pool, "policy": pol, "margin": m, "variant": v_name, **summ})

        if picked.empty:
            per_variant_race_loss[v_name] = pd.Series(0.0, index=all_rids)
        else:
            rec_arr = settle_locked_tickets(picked, stake=STAKE)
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
                components={"model": "late_flow_timing", "pool": pool, "policy": pol},
                params=record_params(spec, pool=pool, policy=pol, margin=m),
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
    spa_res = snooping.spa(
        benchmark,
        losses_df,
        clusters=clusters,
        order=order,
        block_size=eff_block,
        n_boot=int(boot["n_boot"]),
        seed=int(boot["seed"]),
        registry=registry,
        family_id=fam_id,
    )
    stepm_res = snooping.stepm(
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
    flow_diag = _compute_flow_diagnostics(
        aligned, scored_quarters=scored_quarters, total_races=total_races, boot=boot
    )

    return LateFlowTimingResult(
        returns=pd.DataFrame(ret_rows),
        flow_diagnostics=flow_diag,
        cutpoints=pd.DataFrame(cut_rows),
        spa=spa_res,
        stepm=stepm_res,
        variant_count=registry.family_size(fam_id),
    )
