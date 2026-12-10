"""Exacta, Trio and Bracket Quinella pool-blended ordering & pool-depth capacity study (#1345).

Evaluates the three Team-Nave historical single-winner exotic pools at BET (primary) and T-3:
- `FORECAST` (Exacta / 馬単, 25.0% takeout -> 0.75 payout rate): ordered top-2 `(i 1st, j 2nd)`.
- `TRIO` (Trio / 三連複, 25.0% takeout -> 0.75 payout rate): unordered top-3 `{i, j, k}`.
- `BRACKET_QUINELLA` (枠連, 22.5% takeout -> 0.775 payout rate, sold with 9+ starters):
  unordered top-2 brackets `(b_1, b_2)` with `b_1 <= b_2`.
(Trifecta `TIERCE` / 三連単 has no pre-off historical boards in Team-Nave or JRA-VAN 0B41/0B42.)

Protocol (D5, D7, D16, D17, D19, D21):
1. Multi-class combination probability `P_blend = softmax(alpha * ln q_pool + (1 - alpha) * ln P)`
   from #1307's Plackett-Luce ordering (`ordering_stages` / `unordered_top3_tensor`), `alpha` fitted
   strictly on earlier quarters (`< quarter_k`), scored first on paired per-race log loss against
   closing `LAST-ODDS` (`post_race_d5`, uniform over races with `LAST-ODDS`), `q_pool` & `p_order`.
2. Prior-quarter (`< quarter_k`) empirical-Bayes conditional drift multiplier `kappa_b` by odds band
   and conservative 25th-percentile pool depth `V_hat(pool, class_tier)`.
3. Own-stake price impact (`research.exacta_impact.own_impact`): post-stake decimal odds & realized
   settled dividends reflect adding our own flat stake `s in {100, 1000}` yen across `n` selected
   combinations in that race+pool; tickets count only when post-impact `EV >= 1 + m`.
4. Joint family multiple-testing control via Hansen's SPA & Romano-Wolf StepM (`core.eval.snooping`,
   stationary bootstrap over meeting clusters, `block_size = 5`) plus D7 95% meeting bootstrap.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from horsetrack.core.eval import snooping
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import wide_quinella as wq
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1345
FAMILY_ID = "japan-exacta-exotics-v1"
HYPOTHESIS_ID = "E1345"
ALL = wr.ALL
STAKE = wr.STAKE  # 100.0 yen unit for standardized return_per_100 reporting
MIN_ODDS = 1.1
MAX_ODDS = 99999.9
MIN_DIVIDEND = 110.0
DIVIDEND_STEP = 10.0
_EPS = 1e-9
_PROB_EPS = 1e-12

FORECAST = "FORECAST"
TRIO = "TRIO"
BRACKET_QUINELLA = "BRACKET_QUINELLA"
POOLS = (FORECAST, TRIO, BRACKET_QUINELLA)

POOL_RATES: dict[str, float] = {
    FORECAST: 0.75,
    TRIO: 0.75,
    BRACKET_QUINELLA: 0.775,
}
CAPACITY_STAKES = (100.0, 1000.0)
DEFAULT_MARGINS = (0.05, 0.10, 0.15, 0.25)
ALL_EV = "all_ev"
TOP1_SHARPE = "top1_sharpe"
SELECTION_MODES = (ALL_EV, TOP1_SHARPE)

EXACTA_ODDS_EDGES = (8.0, 18.0, 35.0, 75.0, 150.0, 350.0)
TRIO_ODDS_EDGES = (12.0, 30.0, 70.0, 160.0, 350.0, 800.0)
BRACKET_ODDS_EDGES = (4.0, 9.0, 18.0, 35.0, 75.0, 160.0)
POOL_ODDS_EDGES: dict[str, tuple[float, ...]] = {
    FORECAST: EXACTA_ODDS_EDGES,
    TRIO: TRIO_ODDS_EDGES,
    BRACKET_QUINELLA: BRACKET_ODDS_EDGES,
}

DEFAULT_PRIOR_WEIGHT = 30.0
DEFAULT_DEPTH_QUANTILE = 0.25
BLOCK_SIZE = 5
STEPM_FWER = 0.05


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class ExoticsStudyResult:
    logloss: pd.DataFrame
    alphas: pd.DataFrame
    depths: pd.DataFrame
    returns: pd.DataFrame
    no_impact_diagnostic: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    variant_count: int


# ---------------------------------------------------------------------------------------------
# Plackett-Luce exact combination probabilities for Exacta, Trio and Bracket Quinella
# ---------------------------------------------------------------------------------------------


def pl_exacta_probs_race(
    u: Any,
    horse_nos: Sequence[int],
    *,
    gammas: Sequence[float] = (1.0, 1.0),
) -> dict[str, float]:
    """Ordered top-2 (`i 1st, j 2nd`, `i != j`) probabilities from `(u, gammas)`."""
    u_a = np.asarray(u, dtype=float)
    nos = np.asarray(horse_nos, dtype=int)
    if len(u_a) != len(nos) or len(u_a) < 3 or not np.all(np.isfinite(u_a)):
        return {}
    p1, p2, _ = wq.ordering_stages(u_a, gammas=gammas)
    mat = p1[:, None] * p2  # diagonal is 0.0
    n = len(nos)
    out: dict[str, float] = {}
    for i in range(n):
        ni = int(nos[i])
        row = mat[i]
        for j in range(n):
            if i != j:
                out[f"{ni},{int(nos[j])}"] = float(row[j])
    return out


def pl_trio_probs_race(
    u: Any,
    horse_nos: Sequence[int],
    *,
    gammas: Sequence[float] = (1.0, 1.0),
) -> dict[str, float]:
    """Unordered top-3 (`a < b < c`) probabilities from `(u, gammas)`."""
    u_a = np.asarray(u, dtype=float)
    nos = np.asarray(horse_nos, dtype=int)
    if len(u_a) != len(nos) or len(u_a) < 4 or not np.all(np.isfinite(u_a)):
        return {}
    sym3 = wq.unordered_top3_tensor(u_a, gammas=gammas)
    n = len(nos)
    out: dict[str, float] = {}
    for i in range(n - 2):
        ni = int(nos[i])
        for j in range(i + 1, n - 1):
            nj = int(nos[j])
            for k in range(j + 1, n):
                nk = int(nos[k])
                a, b, c = sorted((ni, nj, nk))
                out[f"{a},{b},{c}"] = float(sym3[i, j, k])
    return out


def pl_bracket_probs_race(
    u: Any,
    brackets: Sequence[int],
    *,
    gammas: Sequence[float] = (1.0, 1.0),
    min_runners: int = 9,
) -> dict[str, float]:
    """Unordered bracket-quinella (`1 <= b1 <= b2 <= 8`) probabilities from `(u, gammas)`.
    JRA sells Bracket Quinella only with 9+ declared starters (`config/jra.yaml`); same-bracket
    `(b, b)` is sold iff bracket `b` holds >= 2 starters."""
    u_a = np.asarray(u, dtype=float)
    brk = np.asarray(brackets, dtype=int)
    if len(u_a) != len(brk) or len(u_a) < max(3, int(min_runners)) or not np.all(np.isfinite(u_a)):
        return {}
    if np.any((brk < 1) | (brk > 8)):
        return {}
    p1, p2, _ = wq.ordering_stages(u_a, gammas=gammas)
    pair_ordered = p1[:, None] * p2  # n x n with zero diagonal
    one_hot = np.zeros((len(u_a), 8), dtype=float)
    one_hot[np.arange(len(u_a)), brk - 1] = 1.0
    counts = one_hot.sum(axis=0).astype(int)
    b_mat = one_hot.T @ pair_ordered @ one_hot  # 8 x 8 exact bracket ordered sums
    out: dict[str, float] = {}
    for b1 in range(8):
        if counts[b1] < 1:
            continue
        if counts[b1] >= 2:
            out[f"{b1 + 1},{b1 + 1}"] = float(b_mat[b1, b1])
        for b2 in range(b1 + 1, 8):
            if counts[b2] >= 1:
                out[f"{b1 + 1},{b2 + 1}"] = float(b_mat[b1, b2] + b_mat[b2, b1])
    return out


# ---------------------------------------------------------------------------------------------
# Pool-depth capacity & own-stake impact (`research.exacta_impact.own_impact` vectorized)
# ---------------------------------------------------------------------------------------------


def after_stake_odds(
    pool_yen: Any,
    odds: Any,
    *,
    stake: float,
    n_combinations: Any = 1,
    payout_rate: float = 0.75,
    floor_grid: bool = True,
) -> np.ndarray:
    """Post-stake decimal odds after adding `stake` yen across `n_combinations` combinations
    (including this combination): `(V + n*s)/V * W/(W + s) * O`, with `W = payout_rate * V / O`."""
    o_arr = np.asarray(odds, dtype=float)
    s = float(stake)
    if s < 0.0:
        raise ValueError(f"stake must be >= 0, got {stake}")
    if s == 0.0:
        return o_arr.copy()
    v_arr = np.broadcast_to(np.asarray(pool_yen, dtype=float), o_arr.shape)
    n_arr = np.broadcast_to(np.asarray(n_combinations, dtype=float), o_arr.shape)
    r = float(payout_rate)
    out = np.full(o_arr.shape, np.nan, dtype=float)
    ok = np.isfinite(o_arr) & (o_arr > 0.0) & np.isfinite(v_arr) & (v_arr > 0.0) & (n_arr >= 1.0)
    if not ok.any():
        return out
    v = v_arr[ok]
    o = o_arr[ok]
    n_c = n_arr[ok]
    w = r * v / o
    raw = o * ((v + n_c * s) / v) * (w / (w + s))
    if floor_grid:
        floored = np.floor(raw * 10.0 + _EPS) / 10.0
        out[ok] = np.minimum(np.maximum(floored, np.minimum(MIN_ODDS, o)), o)
    else:
        out[ok] = raw
    return out


def adjust_realized_dividend(
    dividend_yen: Any,
    pool_yen: Any,
    *,
    stake: float,
    n_combinations: Any = 1,
    payout_rate: float = 0.75,
) -> np.ndarray:
    """Realized JRA dividend per ¥100 after our own flat `stake` yen across `n_combinations`
    tickets dilutes the pool, floored to ¥10 steps with ¥110 Plus-10 minimum."""
    div = np.asarray(dividend_yen, dtype=float)
    s = float(stake)
    if s <= 0.0:
        return div.copy()
    v_arr = np.broadcast_to(np.asarray(pool_yen, dtype=float), div.shape)
    n_arr = np.broadcast_to(np.asarray(n_combinations, dtype=float), div.shape)
    r = float(payout_rate)
    out = div.copy()
    ok = np.isfinite(div) & (div > 0.0) & np.isfinite(v_arr) & (v_arr > 0.0) & (n_arr >= 1.0)
    if not ok.any():
        return out
    d = div[ok]
    v = v_arr[ok]
    n_c = n_arr[ok]
    o_real = d / 100.0
    w_real = r * v / o_real
    raw_div = d * ((v + n_c * s) / v) * (w_real / (w_real + s))
    floored = np.floor(raw_div / DIVIDEND_STEP + _EPS) * DIVIDEND_STEP
    out[ok] = np.minimum(np.maximum(floored, np.minimum(MIN_DIVIDEND, d)), d)
    return out


# ---------------------------------------------------------------------------------------------
# Vectorized single-winner de-vig, pool blend, and strictly prior-quarter OOF fits
# ---------------------------------------------------------------------------------------------


def anchor_q_single_winner(odds: Any, race_id: Any) -> np.ndarray:
    """Proportional de-vig `q_c = (1 / O_c) / sum_{c'} (1 / O_{c'})` summing to 1 per race."""
    o = np.asarray(odds, dtype=float)
    out = np.full(len(o), np.nan, dtype=float)
    ok = np.isfinite(o) & (o > 0.0)
    if not ok.any():
        return out
    codes, uniques = pd.factorize(np.asarray(race_id, dtype=object), sort=False)
    inv = np.where(ok, 1.0 / np.where(ok, o, 1.0), 0.0)
    denom = np.bincount(codes, weights=inv, minlength=len(uniques))
    valid = ok & (denom[codes] > 0.0)
    out[valid] = inv[valid] / denom[codes[valid]]
    return out


def post_race_d5_probs(df: pd.DataFrame) -> np.ndarray:
    """Closing `LAST-ODDS` de-vigged baseline (`NaN` for races without `LAST-ODDS`; never falls back
    to decision-time `odds_d` and never conditions on outcome)."""
    return anchor_q_single_winner(df["final_odds"].to_numpy(dtype=float), df["race_id"].to_numpy())


def blend_single_winner_probs(
    q_pool: Any,
    p_order: Any,
    race_id: Any,
    *,
    alpha: float,
) -> np.ndarray:
    """Mass-conserving within-race pool/ordering log-linear blend in O(N) vectorized time.
    Live zero-vote combinations (`q_pool` NaN, `p_order > 0`) keep their normalized `p_order` mass
    `1 - M_r`, while priced rows split `M_r` via `softmax(a * ln q_pool + (1 - a) * ln p_order)`."""
    qp = np.asarray(q_pool, dtype=float)
    po = np.asarray(p_order, dtype=float)
    out = np.full(len(qp), np.nan, dtype=float)
    live = np.isfinite(po) & (po > 0.0)
    if not live.any():
        return out
    a = float(alpha)
    codes, uniques = pd.factorize(np.asarray(race_id, dtype=object), sort=False)
    n_races = len(uniques)
    total_po = np.bincount(codes, weights=np.where(live, po, 0.0), minlength=n_races)
    has_po = live & (total_po[codes] > 0.0)
    po_norm = np.zeros(len(po), dtype=float)
    po_norm[has_po] = po[has_po] / total_po[codes[has_po]]

    ok = has_po & np.isfinite(qp) & (qp > 0.0)
    unpriced_live = has_po & (~ok)
    out[unpriced_live] = po_norm[unpriced_live]
    if not ok.any():
        return out

    priced_mass = np.bincount(codes, weights=np.where(ok, po_norm, 0.0), minlength=n_races)
    ln_qp = np.log(np.clip(np.where(ok, qp, 1.0), _PROB_EPS, 1.0))
    ln_po = np.log(np.clip(np.where(ok, po_norm, 1.0), _PROB_EPS, 1.0))
    score = np.where(ok, a * ln_qp + (1.0 - a) * ln_po, -np.inf)
    mx = np.full(n_races, -np.inf, dtype=float)
    np.maximum.at(mx, codes[ok], score[ok])
    w = np.zeros(len(qp), dtype=float)
    w[ok] = np.exp(score[ok] - mx[codes[ok]])
    denom = np.bincount(codes, weights=w, minlength=n_races)
    valid = ok & (denom[codes] > 0.0)
    out[valid] = priced_mass[codes[valid]] * (w[valid] / denom[codes[valid]])
    return out


def fit_exotic_blend_alpha(df: pd.DataFrame, quarter: str) -> float:
    """Fit `alpha in [0, 1]` minimizing multi-class winner log loss strictly on `< quarter`."""
    prior = df[df["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no earlier rows before {quarter}")
    qp = prior["q_pool"].to_numpy(dtype=float)
    po = prior["p_order"].to_numpy(dtype=float)
    hit = prior["hit"].to_numpy(dtype=bool)
    ok = np.isfinite(qp) & (qp > 0.0) & np.isfinite(po) & (po > 0.0)
    if not (ok & hit).any():
        return 0.5
    sub_rids = prior["race_id"].to_numpy()[ok]
    codes, uniques = pd.factorize(sub_rids, sort=False)
    n_races = len(uniques)
    ln_qp = np.log(np.clip(qp[ok], _PROB_EPS, 1.0))
    ln_po = np.log(np.clip(po[ok], _PROB_EPS, 1.0))
    hit_ok = hit[ok]
    hit_idx = np.flatnonzero(hit_ok)
    if len(hit_idx) == 0:
        return 0.5
    hit_codes = codes[hit_idx]

    def obj(a: float) -> float:
        s = a * ln_qp + (1.0 - a) * ln_po
        mx = np.full(n_races, -np.inf, dtype=float)
        np.maximum.at(mx, codes, s)
        shifted = s - mx[codes]
        denom = np.bincount(codes, weights=np.exp(shifted), minlength=n_races)
        ll = -(shifted[hit_idx] - np.log(np.maximum(denom[hit_codes], _PROB_EPS)))
        return float(np.mean(ll))

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    return float(np.clip(res.x, 0.0, 1.0))


def fit_pool_depth_oof(
    df: pd.DataFrame,
    quarter: str,
    *,
    quantile: float = DEFAULT_DEPTH_QUANTILE,
) -> dict[str, float]:
    """Fit conservative `quantile` (default p25) pool size `V_hat` per `class_tier` (plus
    `__global__` fallback) strictly on quarters `< quarter`."""
    prior = df[df["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no earlier rows before {quarter}")
    races = (
        prior[["race_id", "class_tier", "pool_yen"]]
        .drop_duplicates("race_id")
        .dropna(subset=["pool_yen"])
    )
    races = races[races["pool_yen"] > 0.0]
    if races.empty:
        return {"__global__": 20_000_000.0}
    q = float(quantile)
    global_v = float(np.quantile(races["pool_yen"].to_numpy(dtype=float), q))
    out: dict[str, float] = {"__global__": global_v}
    for cls, g in races.groupby("class_tier", sort=True):
        vals = g["pool_yen"].to_numpy(dtype=float)
        out[str(cls)] = float(np.quantile(vals, q)) if len(vals) >= 5 else global_v
    return out


def _odds_band(odds: Any, edges: Sequence[float]) -> np.ndarray:
    """Band index in `0..len(edges)` matching `win_forecast_price.odds_band` without LightGBM."""
    arr = np.asarray(odds, dtype=float)
    e = np.asarray(edges, dtype=float)
    return np.searchsorted(e, np.where(np.isfinite(arr), arr, np.inf), side="left")


def calibrate_exotic_kappa_oof(
    df: pd.DataFrame,
    *,
    edges: Sequence[float],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> np.ndarray:
    """Empirical-Bayes OOF conditional payout drift `kappa_b = E[(div/100) / odds_d | hit, band b]`
    fitted strictly on earlier quarters `< q` (`NaN` on the earliest burn-in quarter)."""
    q_col = df["quarter"].astype(str).to_numpy()
    quarters = sorted(pd.unique(q_col))
    odds_d = df["odds_d"].to_numpy(dtype=float)
    div = df["dividend"].to_numpy(dtype=float)
    hit = df["hit"].to_numpy(dtype=bool)
    starter = df["starter"].to_numpy(dtype=bool)
    refunded = (
        df["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    bands = _odds_band(odds_d, edges)
    n_bands = len(edges) + 1
    paid_hit = (
        hit
        & starter
        & (~refunded)
        & np.isfinite(div)
        & (div > 0.0)
        & np.isfinite(odds_d)
        & (odds_d > 0.0)
    )
    ratio = np.where(paid_hit, (div / 100.0) / np.where(paid_hit, odds_d, 1.0), np.nan)

    out = np.full(len(df), np.nan, dtype=float)
    w0 = float(prior_weight)
    for q in quarters[1:]:
        prior_paid = (q_col < q) & paid_hit
        cur = q_col == q
        if not prior_paid.any():
            out[cur] = 1.0
            continue
        g_mean = float(np.mean(ratio[prior_paid]))
        p_bands = bands[prior_paid]
        p_rat = ratio[prior_paid]
        counts = np.bincount(p_bands, minlength=n_bands).astype(float)
        sums = np.bincount(p_bands, weights=p_rat, minlength=n_bands)
        k_band = (sums + w0 * g_mean) / (counts + w0)
        cur_ok = cur & np.isfinite(odds_d) & (odds_d > 0.0)
        out[cur_ok] = k_band[bands[cur_ok]]
    return out


# ---------------------------------------------------------------------------------------------
# Vectorized ticket selection, settlement & SPA/StepM family scoring
# ---------------------------------------------------------------------------------------------


def _eligible_race_mask(df: pd.DataFrame) -> np.ndarray:
    """Exclude jump races and floor-bound exotic boards (any priced combination `<= 1.1`)."""
    not_jump = (
        ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    o = df["odds_d"].to_numpy(dtype=float)
    codes, uniques = pd.factorize(df["race_id"].to_numpy(), sort=False)
    n_r = len(uniques)
    ok_o = np.isfinite(o) & (o > 0.0)
    at_floor = ok_o & (o <= MIN_ODDS + 1e-9)
    n_priced = np.bincount(codes, weights=ok_o.astype(int), minlength=n_r)
    n_floor = np.bincount(codes, weights=at_floor.astype(int), minlength=n_r)
    good_race = (n_priced >= 2) & (n_floor == 0)
    return not_jump & good_race[codes]


def select_exotic_stakes(
    df: pd.DataFrame,
    *,
    race_codes: np.ndarray,
    n_races: int,
    elig_mask: np.ndarray,
    capacity_stake: float,
    payout_rate: float,
    margin: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(unit_stakes, n_selected_per_row)` in O(N) vectorized NumPy time.
    - `all_ev`: every ticket clearing standalone post-impact `EV_cap(s, 1) >= 1 + margin`.
    - `top1_sharpe`: at most 1 ticket/race with highest `(EV_cap(s, 1) - 1) / SD_ticket` clearing
      `1 + margin` (ties broken deterministically on `EV_cap`, `combination`)."""
    p = df["p_blend"].to_numpy(dtype=float)
    o_pre = df["expected_odds_pre"].to_numpy(dtype=float)
    v_hat = df["v_hat"].to_numpy(dtype=float)
    thresh = 1.0 + float(margin)
    base_ok = (
        elig_mask
        & np.isfinite(p)
        & (p > 0.0)
        & np.isfinite(o_pre)
        & (o_pre > 0.0)
        & np.isfinite(v_hat)
        & (v_hat > 0.0)
    )
    n = len(df)
    if not base_ok.any():
        return np.zeros(n, dtype=float), np.zeros(n, dtype=int)

    if mode == TOP1_SHARPE:
        o_cap = after_stake_odds(
            v_hat, o_pre, stake=capacity_stake, n_combinations=1, payout_rate=payout_rate
        )
        ev_cap = p * o_cap
        sd_cap = np.sqrt(np.maximum(p * (1.0 - p), 0.0)) * o_cap
        cand = (
            base_ok
            & np.isfinite(ev_cap)
            & (ev_cap >= thresh)
            & np.isfinite(sd_cap)
            & (sd_cap > 0.0)
        )
        if not cand.any():
            return np.zeros(n, dtype=float), np.zeros(n, dtype=int)
        cand_idx = np.flatnonzero(cand)
        sharpe = (ev_cap[cand_idx] - 1.0) / sd_cap[cand_idx]
        combos = df["combination"].astype(str).to_numpy()[cand_idx]
        # Deterministic sort: race_code asc, -sharpe asc, -ev asc, combination asc
        order = np.lexsort((combos, -ev_cap[cand_idx], -sharpe, race_codes[cand_idx]))
        sorted_idx = cand_idx[order]
        sorted_rc = race_codes[sorted_idx]
        first_in_race = np.concatenate(([True], sorted_rc[1:] != sorted_rc[:-1]))
        chosen = sorted_idx[first_in_race]
        stakes = np.zeros(n, dtype=float)
        n_sel = np.zeros(n, dtype=int)
        stakes[chosen] = STAKE
        n_sel[chosen] = 1
        return stakes, n_sel

    if mode == ALL_EV:
        o_cap1 = after_stake_odds(
            v_hat, o_pre, stake=capacity_stake, n_combinations=1, payout_rate=payout_rate
        )
        sel = base_ok & np.isfinite(o_cap1) & ((p * o_cap1) >= thresh)
        if not sel.any():
            return np.zeros(n, dtype=float), np.zeros(n, dtype=int)
        counts_final = np.bincount(race_codes, weights=sel.astype(int), minlength=n_races)
        stakes = np.where(sel, STAKE, 0.0)
        return stakes, np.where(sel, counts_final[race_codes], 0)

    raise ValueError(f"unknown selection mode: {mode!r}")


def exotic_receipts(
    df: pd.DataFrame,
    stake: np.ndarray,
    *,
    n_selected: np.ndarray | None = None,
    capacity_stake: float = 0.0,
    payout_rate: float = 0.75,
) -> np.ndarray:
    """Realized receipts per ¥100 unit stake (`stake`), applying JRA non-starter/combination
    refunds and own-stake dividend dilution over live (non-refunded) backed tickets."""
    _ = n_selected
    st_amt = np.asarray(stake, dtype=float)
    bet = st_amt > 0.0
    out = np.zeros(len(df), dtype=float)
    if not bet.any():
        return out
    starter = df["starter"].to_numpy(dtype=bool)
    refunded = (
        df["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    is_ref = bet & ((~starter) | refunded)
    out[is_ref] = st_amt[is_ref]

    live_bet = bet & (~is_ref)
    active_hit = live_bet & df["hit"].to_numpy(dtype=bool)
    if active_hit.any():
        div = df["dividend"].to_numpy(dtype=float)[active_hit]
        bad_div = (~np.isfinite(div)) | (div <= 0.0)
        if bad_div.any():
            raise ValueError(
                f"{int(bad_div.sum())} backed winning ticket(s) without a positive dividend"
            )
        if capacity_stake > 0.0 and "pool_yen" in df.columns:
            p_yen = df["pool_yen"].to_numpy(dtype=float)[active_hit]
            r_codes, r_uniques = pd.factorize(df["race_id"].to_numpy(), sort=False)
            live_counts = np.bincount(
                r_codes, weights=live_bet.astype(int), minlength=len(r_uniques)
            )
            n_c = np.maximum(live_counts[r_codes[active_hit]], 1)
            div = adjust_realized_dividend(
                div, p_yen, stake=capacity_stake, n_combinations=n_c, payout_rate=payout_rate
            )
        out[active_hit] = div * (st_amt[active_hit] / 100.0)
    return out


def summarise_exotic_bets(
    df: pd.DataFrame,
    stake: np.ndarray,
    *,
    n_selected: np.ndarray | None = None,
    capacity_stake: float,
    payout_rate: float,
    total_races: int,
    boot: Mapping[str, Any],
) -> dict[str, Any]:
    """Meeting-clustered bootstrap return summary excluding refunded tickets from `sd_per_bet`."""
    st = np.asarray(stake, dtype=float)
    bet_mask = st > 0.0
    n_bets = int(bet_mask.sum())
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
            "unadjusted_return_per_100": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "sd_per_bet": np.nan,
        }
    rec_adj = exotic_receipts(
        df, st, n_selected=n_selected, capacity_stake=capacity_stake, payout_rate=payout_rate
    )
    rec_raw = exotic_receipts(
        df, st, n_selected=n_selected, capacity_stake=0.0, payout_rate=payout_rate
    )

    sub_df = df.loc[bet_mask]
    st_sub = st[bet_mask]
    adj_sub = rec_adj[bet_mask]
    raw_sub = rec_raw[bet_mask]

    starter = sub_df["starter"].to_numpy(dtype=bool)
    refunded = (
        sub_df["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in sub_df.columns
        else np.zeros(len(sub_df), dtype=bool)
    )
    is_ref = (~starter) | refunded
    n_refunds = int(is_ref.sum())
    active = ~is_ref

    staked_total = float(st_sub.sum())
    rec_total = float(adj_sub.sum())
    raw_total = float(raw_sub.sum())
    ret_100 = 100.0 * rec_total / staked_total
    raw_100 = 100.0 * raw_total / staked_total
    n_races_bet = int(sub_df["race_id"].nunique())
    n_meetings = int(sub_df["meeting_id"].nunique())

    # Ratio bootstrap over meetings matching `win_return.summarise`
    m_codes, m_uniques = pd.factorize(sub_df["meeting_id"].to_numpy(), sort=True)
    n_m = len(m_uniques)
    m_staked = np.bincount(m_codes, weights=st_sub, minlength=n_m)
    m_rec = np.bincount(m_codes, weights=adj_sub, minlength=n_m)
    if n_m >= 2:
        rng = np.random.default_rng(int(boot["seed"]))
        draws = rng.integers(0, n_m, size=(int(boot["n_boot"]), n_m))
        b_st = m_staked[draws].sum(axis=1)
        b_rc = m_rec[draws].sum(axis=1)
        valid = b_st > 0.0
        ratios = 100.0 * b_rc[valid] / b_st[valid]
        alpha_tail = 1.0 - float(boot["level"])
        lo = float(np.quantile(ratios, alpha_tail))
        hi = float(np.quantile(ratios, 1.0 - alpha_tail))
    else:
        lo, hi = np.nan, np.nan

    if int(active.sum()) >= 2:
        sd_bet = float(np.std(adj_sub[active] / st_sub[active], ddof=1))
    else:
        sd_bet = np.nan

    return {
        "n_bets": n_bets,
        "n_races": n_races_bet,
        "n_meetings": n_meetings,
        "n_refunds": n_refunds,
        "skip_rate": float(1.0 - n_races_bet / total_races) if total_races > 0 else np.nan,
        "staked": staked_total,
        "received": rec_total,
        "return_per_100": ret_100,
        "unadjusted_return_per_100": raw_100,
        "lo": lo,
        "hi": hi,
        "sd_per_bet": sd_bet,
    }


def variant_name(pool: str, mode: str, capacity_stake: float, margin: float, decision: str) -> str:
    return f"{pool}:{mode}:cap{int(capacity_stake)}:m{margin:.2f}:{decision}"


def record_params(
    spec: Mapping[str, Any],
    *,
    decision: str,
    pool: str,
    mode: str,
    capacity_stake: float,
    margin: float,
) -> dict[str, Any]:
    rate = float(POOL_RATES[pool])
    return {
        "decision": decision,
        "pool": pool,
        "selection_mode": mode,
        "capacity_stake_yen": float(capacity_stake),
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": pool,
            "rule": (
                f"flat ¥{STAKE:.0f} {pool} ({mode}, cap ¥{int(capacity_stake)}) "
                f"when EV >= {1.0 + float(margin):.2f} at {decision}"
            ),
            "selection": "decision_time",
            "payout_rate": rate,
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def build_spec(
    *,
    decisions: Sequence[str],
    quarters: Sequence[str],
    pools: Sequence[str] = POOLS,
    capacity_stakes: Sequence[float] = CAPACITY_STAKES,
    margins: Sequence[float] = DEFAULT_MARGINS,
    selection_modes: Sequence[str] = SELECTION_MODES,
    bootstrap: Mapping[str, Any],
    pl_ordering_ref: Mapping[str, Any],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    depth_quantile: float = DEFAULT_DEPTH_QUANTILE,
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    if len(quarters) < 2:
        raise ValueError("quarters must include at least 1 burn-in quarter and 1 scored quarter")
    rules = [
        variant_name(p, mode, float(cs), float(m), d)
        for d in decisions
        for p in pools
        for mode in selection_modes
        for cs in capacity_stakes
        for m in margins
    ]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "primary_decision": "BET",
        "decisions": list(decisions),
        "quarters": list(quarters),
        "burn_in_quarter": str(quarters[0]),
        "scored_quarters": list(quarters[1:]),
        "pools": list(pools),
        "pool_rates": {p: POOL_RATES[p] for p in pools},
        "odds_edges": {p: list(POOL_ODDS_EDGES[p]) for p in pools},
        "capacity_stakes": [float(s) for s in capacity_stakes],
        "margins": [float(m) for m in margins],
        "selection_modes": list(selection_modes),
        "prior_weight": float(prior_weight),
        "depth_quantile": float(depth_quantile),
        "bootstrap": dict(bootstrap),
        "pl_ordering_ref": dict(pl_ordering_ref),
        "tierce_note": (
            "TIERCE (trifecta) excluded: no pre-off historical boards in Team-Nave or "
            "JRA-VAN 0B41/0B42."
        ),
        "variants": {r: {} for r in rules},
        "inference": {
            "family": {
                "rules": rules,
                "block_size": BLOCK_SIZE,
                "stepm_fwer": STEPM_FWER,
            }
        },
    }


def _race_multiclass_logloss(df: pd.DataFrame, prob_col: str) -> pd.Series:
    """Per-race winner log loss `-ln P(winning combination)` over active paid hits."""
    p = df[prob_col].to_numpy(dtype=float)
    hit = df["hit"].to_numpy(dtype=bool) & df["starter"].to_numpy(dtype=bool)
    ok = hit & np.isfinite(p) & (p > 0.0)
    if not ok.any():
        return pd.Series(dtype=float)
    loss = -np.log(np.clip(p[ok], _PROB_EPS, 1.0))
    rids = df["race_id"].to_numpy()[ok]
    return pd.Series(loss).groupby(rids, sort=False).mean()


def score_study(
    data_by_decision: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> ExoticsStudyResult:
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    decisions = list(spec["decisions"])
    quarters = list(spec["quarters"])
    scored_quarters = list(spec["scored_quarters"])
    pools = list(spec["pools"])
    cap_stakes = [float(s) for s in spec["capacity_stakes"]]
    margins = [float(m) for m in spec["margins"]]
    modes = list(spec["selection_modes"])
    boot = spec["bootstrap"]
    prior_w = float(spec["prior_weight"])
    depth_q = float(spec["depth_quantile"])

    ll_rows: list[dict[str, Any]] = []
    alpha_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    ret_rows: list[dict[str, Any]] = []
    no_imp_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    # Per-race net loss per ¥100 unit across all scored races for joint SPA & StepM
    race_meta_parts: list[pd.DataFrame] = []
    per_variant_race_loss: dict[str, pd.Series] = {}

    for d in decisions:
        for pool in pools:
            say(f"[#1345] scoring {pool} at {d}")
            raw = data_by_decision[d][pool]
            sub_raw = raw[raw["quarter"].astype(str).isin(quarters)].reset_index(drop=True)
            df = sub_raw.loc[_eligible_race_mask(sub_raw)].reset_index(drop=True).copy()
            rate = float(POOL_RATES[pool])
            edges = POOL_ODDS_EDGES[pool]

            df["q_pool"] = anchor_q_single_winner(df["odds_d"], df["race_id"])
            df["q_d5"] = post_race_d5_probs(df)

            # Fit alpha and conservative pool depth strictly on prior quarters `< q`
            p_blend = np.full(len(df), np.nan, dtype=float)
            v_hat = np.full(len(df), np.nan, dtype=float)
            q_arr = df["quarter"].astype(str).to_numpy()
            cls_arr = df["class_tier"].astype(str).to_numpy()
            for q in scored_quarters:
                alpha_q = fit_exotic_blend_alpha(df, q)
                alpha_rows.append({"decision": d, "pool": pool, "quarter": q, "alpha": alpha_q})
                v_map = fit_pool_depth_oof(df, q, quantile=depth_q)
                for k_cls, v_val in sorted(v_map.items()):
                    depth_rows.append(
                        {
                            "decision": d,
                            "pool": pool,
                            "quarter": q,
                            "class_tier": k_cls,
                            "v_hat_yen": v_val,
                        }
                    )
                qm = q_arr == q
                if qm.any():
                    sub_q = df.loc[qm]
                    p_blend[qm] = blend_single_winner_probs(
                        sub_q["q_pool"], sub_q["p_order"], sub_q["race_id"], alpha=alpha_q
                    )
                    g_def = v_map["__global__"]
                    v_hat[qm] = np.array([v_map.get(c, g_def) for c in cls_arr[qm]], dtype=float)

            df["p_blend"] = p_blend
            df["v_hat"] = v_hat
            df["kappa_b"] = calibrate_exotic_kappa_oof(df, edges=edges, prior_weight=prior_w)
            df["expected_odds_pre"] = np.clip(
                df["kappa_b"].to_numpy(float) * df["odds_d"].to_numpy(float), MIN_ODDS, MAX_ODDS
            )

            scored_df = df[df["quarter"].astype(str).isin(scored_quarters)].reset_index(drop=True)
            elig = np.ones(len(scored_df), dtype=bool)
            elig_df = scored_df
            r_meta = elig_df[["race_id", "meeting_id", "race_date"]].drop_duplicates("race_id")
            race_meta_parts.append(r_meta)
            m_map = r_meta.set_index("race_id")["meeting_id"]
            total_elig_races = len(r_meta)

            # 1. Paired multi-class log-loss vs closing D5, q_pool and p_order
            loss_bl = _race_multiclass_logloss(elig_df, "p_blend")
            for ref_name, ref_col in (
                ("post_race_d5", "q_d5"),
                ("q_pool", "q_pool"),
                ("p_order", "p_order"),
            ):
                loss_ref = _race_multiclass_logloss(elig_df, ref_col)
                common = loss_bl.index.intersection(loss_ref.index)
                diff = (loss_ref.reindex(common) - loss_bl.reindex(common)).dropna()
                m_sub = m_map.reindex(diff.index)
                if len(diff) >= 2 and int(m_sub.nunique()) >= 2:
                    iv = paired_bootstrap(
                        diff,
                        m_sub,
                        n_boot=int(boot["n_boot"]),
                        level=float(boot["level"]),
                        seed=int(boot["seed"]),
                    )
                    gain, lo, hi = float(diff.mean()), float(iv.lo), float(iv.hi)
                else:
                    gain = float(diff.mean()) if len(diff) else np.nan
                    lo, hi = np.nan, np.nan
                ll_rows.append(
                    {
                        "decision": d,
                        "pool": pool,
                        "reference": ref_name,
                        "races": int(len(diff)),
                        "meetings": int(m_sub.nunique()),
                        "gain": gain,
                        "lo": lo,
                        "hi": hi,
                    }
                )

            # 2. Vectorized money rows across selection_modes x capacity_stakes x margins
            r_codes, r_uniques = pd.factorize(scored_df["race_id"].to_numpy(), sort=False)
            n_r = len(r_uniques)

            # Unadjusted (stake=0) diagnostic at primary margins for TOP1_SHARPE & ALL_EV
            for mode in modes:
                for m in margins:
                    st0, ns0 = select_exotic_stakes(
                        scored_df,
                        race_codes=r_codes,
                        n_races=n_r,
                        elig_mask=elig,
                        capacity_stake=0.0,
                        payout_rate=rate,
                        margin=m,
                        mode=mode,
                    )
                    s0 = summarise_exotic_bets(
                        scored_df,
                        st0,
                        n_selected=ns0,
                        capacity_stake=0.0,
                        payout_rate=rate,
                        total_races=total_elig_races,
                        boot=boot,
                    )
                    no_imp_rows.append(
                        {"decision": d, "pool": pool, "mode": mode, "margin": m, **s0}
                    )

            for mode in modes:
                for cs in cap_stakes:
                    for m in margins:
                        v_name = variant_name(pool, mode, cs, m, d)
                        st_arr, ns_arr = select_exotic_stakes(
                            scored_df,
                            race_codes=r_codes,
                            n_races=n_r,
                            elig_mask=elig,
                            capacity_stake=cs,
                            payout_rate=rate,
                            margin=m,
                            mode=mode,
                        )
                        summ = summarise_exotic_bets(
                            scored_df,
                            st_arr,
                            n_selected=ns_arr,
                            capacity_stake=cs,
                            payout_rate=rate,
                            total_races=total_elig_races,
                            boot=boot,
                        )
                        ret_rows.append(
                            {
                                "decision": d,
                                "pool": pool,
                                "mode": mode,
                                "capacity_stake_yen": cs,
                                "margin": m,
                                "variant": v_name,
                                **summ,
                            }
                        )
                        rec_arr = exotic_receipts(
                            scored_df,
                            st_arr,
                            n_selected=ns_arr,
                            capacity_stake=cs,
                            payout_rate=rate,
                        )
                        net_loss_by_r = np.bincount(
                            r_codes, weights=(st_arr - rec_arr), minlength=n_r
                        )
                        per_variant_race_loss[v_name] = pd.Series(net_loss_by_r, index=r_uniques)

                        f_metrics: list[FoldMetric] = []
                        if summ["n_bets"] > 0 and np.isfinite(summ["return_per_100"]):
                            f_metrics.append(
                                FoldMetric(
                                    fold="development",
                                    metric="return_per_100",
                                    value=float(summ["return_per_100"]),
                                    lo=(float(summ["lo"]) if np.isfinite(summ["lo"]) else None),
                                    hi=(float(summ["hi"]) if np.isfinite(summ["hi"]) else None),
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
                                    "model": "exacta_exotics_blend",
                                    "pool": pool,
                                    "mode": mode,
                                },
                                params=record_params(
                                    spec,
                                    decision=d,
                                    pool=pool,
                                    mode=mode,
                                    capacity_stake=cs,
                                    margin=m,
                                ),
                                metrics=tuple(f_metrics),
                                status="scored",
                            )
                        )

    registry.append_many(records)

    # 3. Hansen's SPA and Romano-Wolf StepM over meeting clusters against break-even (0 net loss)
    all_meta = pd.concat(race_meta_parts, ignore_index=True).drop_duplicates("race_id")
    all_rids = pd.Index(all_meta["race_id"].astype(str).unique())
    clusters = all_meta.set_index("race_id")["meeting_id"].reindex(all_rids)
    order = pd.to_datetime(all_meta.set_index("race_id")["race_date"]).reindex(all_rids)
    losses_df = pd.DataFrame(
        {
            v: s.reindex(all_rids).fillna(0.0).to_numpy(dtype=float)
            for v, s in per_variant_race_loss.items()
        },
        index=all_rids,
    )
    benchmark = pd.Series(0.0, index=all_rids)
    n_clusters = int(clusters.nunique())
    eff_block = min(BLOCK_SIZE, max(1, n_clusters // 2))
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

    return ExoticsStudyResult(
        logloss=pd.DataFrame(ll_rows),
        alphas=pd.DataFrame(alpha_rows),
        depths=pd.DataFrame(depth_rows),
        returns=pd.DataFrame(ret_rows),
        no_impact_diagnostic=pd.DataFrame(no_imp_rows),
        spa=spa_res,
        stepm=stepm_res,
        variant_count=registry.family_size(fam_id),
    )
