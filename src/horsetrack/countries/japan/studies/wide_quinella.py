"""Wide and Quinella pair probability and co-placer pricing study (#1344, epic #1185).

Builds pool-blended pair probabilities from #1307's GBM-strength finishing-order backbone blended
with each pool's own board at BET (primary) and T-3, judged against each pool's own final
dividends (D5):

1. Pool-blended pair probability:
   - Quinella (`target_sum == 1`): `ln P_pair(i, j) = c_r + alpha * ln q_pool(i, j) + (1 - alpha)
     * ln P_order(i, j) (+ beta * pace_compat)`, softmax-normalized to sum to 1.
   - Wide (`target_sum > 1`): `logit P_pair(i, j) = c_r + alpha * logit q_pool(i, j) + (1 - alpha)
     * logit P_order(i, j) (+ beta * pace_compat)`, intercept-shifted so every pair probability
     stays in `(0, 1)` and sums to the paid-pair count (3 for 3 paid places).
2. Odds-only expected dividend & uncertainty per pair:
   - Quinella: displayed combination odds `O_quinella(i, j)` x prior-fold empirical `kappa_b`.
   - Wide: implied pair shares `s_hat_{ij}` recovered from displayed lower-bound `lo_{ij}` via JRA's
     `stake_back_share` inversion (`models.nowcast.wide_money`), expected dividend summed over
     third placer `k` weighted by #1307's `P(k places | i, j place)` using
     `core.pricing.stake_back_share_dividend`, multiplied by prior-fold empirical `kappa_b`.
3. Excludes jump races and floor-bound pools (`core.pricing.floor_bound`).
4. Scores paired pair log loss against each pool's own final prices (D5 primary) and `P_order`
   (secondary), evaluates flat ¥100 at `EV >= 1 + m` (`m in {0.00, 0.04, 0.08, 0.12, 0.18}`),
   reports meeting-clustered CI, per-bet SD, skip rate, approximate bets for +5% edge, and
   exports OOF `(p_pair, ev, sd_ticket)` per quarter at BET and T-3 for #1346.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.pricing import floor_bound, stake_back_share_dividend
from horsetrack.countries.japan.models import nowcast as nc
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.training_span import _days

TICKET = 1344
FAMILY_ID = "japan-wide-quinella-v3"
HYPOTHESIS_ID = "E1344"
ALL = wr.ALL
STAKE = wr.STAKE

QUINELLA = "QUINELLA"
WIDE = "QUINELLA_PLACE"
POOLS = (QUINELLA, WIDE)
POOL_RATES = {QUINELLA: 0.775, WIDE: 0.775}  # config/jra.yaml post-2014-06-07
MIN_FLOOR_ODDS = 1.1
_PROB_EPS = 1e-6
DEFAULT_PRIOR_WEIGHT = 20.0
DEFAULT_MARGINS = (0.00, 0.04, 0.08, 0.12, 0.18)

VARIANTS = ("blend", "blend_pace")
EXPORT_COLUMNS = (
    "race_id",
    "horse_id_i",
    "horse_id_j",
    "horse_no_i",
    "horse_no_j",
    "race_date",
    "quarter",
    "pool",
    "odds_lo_d",
    "q_pool",
    "p_order",
    "p_pair",
    "expected_odds_struct",
    "kappa_b",
    "ev",
    "sd_ticket",
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


def model_dir(decision: str) -> Path:
    """Export directory for OOF pair probabilities & EV at `decision`."""
    return paths.data_dir() / "features" / "japan" / "models" / "wide_quinella" / decision


def quarter_labels(race_date: Any) -> np.ndarray:
    stamps = pd.DatetimeIndex(_days(race_date))
    return np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -500.0, 500.0)
    return np.where(xc >= 0.0, 1.0 / (1.0 + np.exp(-xc)), np.exp(xc) / (1.0 + np.exp(xc)))


def _solve_sum_constraint(margins: np.ndarray, target_sum: float) -> np.ndarray:
    """Solve unique c_r such that sum_k sigmoid(c_r + m_k) = target_sum in (0, n)."""
    m = np.asarray(margins, dtype=float)
    n = len(m)
    if n == 0 or not (0.0 < target_sum < float(n)):
        return np.full(n, np.nan)
    p_bar = target_sum / float(n)
    c0 = math.log(p_bar / (1.0 - p_bar))
    lo = float(c0 - m.max() - 1.0)
    hi = float(c0 - m.min() + 1.0)
    while float(_sigmoid(lo + m).sum()) >= target_sum:
        lo -= 10.0
    while float(_sigmoid(hi + m).sum()) <= target_sum:
        hi += 10.0
    c = 0.5 * (lo + hi)
    for _ in range(60):
        p = _sigmoid(c + m)
        diff = float(p.sum()) - target_sum
        if abs(diff) < 1e-12:
            return p
        if diff < 0.0:
            lo = c
        else:
            hi = c
        deriv = float(np.sum(p * (1.0 - p)))
        if deriv > 1e-14:
            cand = c - diff / deriv
            if lo < cand < hi:
                c = cand
                continue
        c = 0.5 * (lo + hi)
    return _sigmoid(c + m)


def _waterfill(shares: np.ndarray, target_sum: float, cap: float = 1.0 - 1e-4) -> np.ndarray:
    s = np.asarray(shares, dtype=float)
    n = len(s)
    if n == 0 or target_sum <= 0 or target_sum >= n * cap:
        return np.full(n, np.nan)
    scaled = target_sum * s
    if np.all(scaled <= cap) and np.all(scaled > 0):
        return scaled
    s_pos = np.maximum(s, 1e-12)
    lo, hi = 0.0, float(cap / s_pos.min())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.minimum(cap, mid * s_pos).sum()) < target_sum:
            lo = mid
        else:
            hi = mid
    return np.minimum(cap, 0.5 * (lo + hi) * s_pos)


def _race_groups(race_id: Any) -> list[np.ndarray]:
    codes, uniques = pd.factorize(np.asarray(race_id, dtype=object))
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.cumsum(counts)[:-1]
    return np.split(order, starts) if len(uniques) > 1 else [order]


# ---------------------------------------------------------------------------------------------
# Discounted-stage Plackett-Luce ordering helpers (matching #1307)
# ---------------------------------------------------------------------------------------------


def ordering_stages(
    u: Any, *, gammas: Sequence[float] = (1.0, 1.0)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p1, p2, p3) of one race under discounted-stage Plackett-Luce (#1307)."""
    u_a = np.asarray(u, dtype=float)
    n = len(u_a)
    p1 = np.exp(u_a - u_a.max())
    p1 = p1 / p1.sum()
    g2, g3 = float(gammas[0]), float(gammas[1])
    ln_p1 = np.log(np.clip(p1, 1e-30, 1.0))
    a2 = np.exp(g2 * (ln_p1 - ln_p1.max()))
    a3 = np.exp(g3 * (ln_p1 - ln_p1.max()))
    eye = np.eye(n, dtype=bool)
    w2 = np.where(eye, 0.0, a2[None, :])
    s2 = w2.sum(axis=-1, keepdims=True)
    p2 = np.divide(w2, s2, out=np.zeros_like(w2), where=s2 > 0)
    taken = eye[:, None, :] | eye[None, :, :]
    w3 = np.where(taken | eye[:, :, None], 0.0, np.broadcast_to(a3, (n, n, n)))
    s3 = w3.sum(axis=-1, keepdims=True)
    p3 = np.divide(w3, s3, out=np.zeros_like(w3), where=s3 > 0)
    return p1, p2, p3


def unordered_top3_tensor(u: Any, *, gammas: Sequence[float] = (1.0, 1.0)) -> np.ndarray:
    """Symmetric 3D tensor S[i, j, k] = P({1st, 2nd, 3rd} = {i, j, k}) for distinct (i, j, k)."""
    p1, p2, p3 = ordering_stages(u, gammas=gammas)
    t = p1[:, None, None] * p2[:, :, None] * p3
    return (
        t
        + t.transpose(0, 2, 1)
        + t.transpose(1, 0, 2)
        + t.transpose(1, 2, 0)
        + t.transpose(2, 0, 1)
        + t.transpose(2, 1, 0)
    )


def pl_pair_probs_race(
    u: Any, *, gammas: Sequence[float] = (1.0, 1.0)
) -> dict[tuple[int, int], tuple[float, float]]:
    """Map (i, j) with i < j to (P(both in top 2), P(both in top 3))."""
    p1, p2, _ = ordering_stages(u, gammas=gammas)
    n = len(p1)
    f2 = p1[:, None] * p2
    top2 = f2 + f2.T
    if n >= 3:
        s3 = unordered_top3_tensor(u, gammas=gammas)
        # S[i, j, k] is unordered set prob; sum over k != i, j gives P(i and j in top 3)
        top3 = s3.sum(axis=2)
    else:
        top3 = top2
    return {
        (i, j): (float(top2[i, j]), float(top3[i, j])) for i in range(n) for j in range(i + 1, n)
    }


def third_placer_probs_given_pair(
    u: Any, *, i: int, j: int, gammas: Sequence[float] = (1.0, 1.0)
) -> np.ndarray:
    """Conditional P(k places | i, j place) across k in 0..n-1 (0 at k in {i, j})."""
    s3 = unordered_top3_tensor(u, gammas=gammas)
    raw = s3[i, j, :].copy()
    raw[i] = 0.0
    raw[j] = 0.0
    total = float(raw.sum())
    if total <= 0.0:
        return np.zeros_like(raw)
    return raw / total


# ---------------------------------------------------------------------------------------------
# Pool anchor q_pool, pair probability blending, and Wide implied-share co-placer pricing
# ---------------------------------------------------------------------------------------------


def anchor_q_pool(odds_lo: Any, race_id: Any, *, pool: str, paid_pairs: Any) -> np.ndarray:
    """Proportional de-vig of displayed pair odds per race:
    - Quinella: (1/O) normalized to sum to 1.0.
    - Wide: proportional de-vig of Wide `lo` odds normalized to `paid_pairs` (3.0) in (0, 1)."""
    lo = np.asarray(odds_lo, dtype=float)
    pp = np.asarray(paid_pairs, dtype=float)
    out = np.full(len(lo), np.nan)
    for idx in _race_groups(race_id):
        if len(idx) == 0:
            continue
        vals = lo[idx]
        ok = np.isfinite(vals) & (vals >= 1.0)
        if not ok.any():
            continue
        inv = 1.0 / vals[ok]
        shares = inv / inv.sum()
        target = 1.0 if pool == QUINELLA else float(pp[idx[0]])
        out[idx[ok]] = shares if target == 1.0 else _waterfill(shares, target)
    return out


def blend_pair_probabilities(
    q_pool: Any,
    p_order: Any,
    race_id: Any,
    *,
    alpha: float,
    target_sum: Any,
    pace_compat: Any | None = None,
    beta: float = 0.0,
) -> np.ndarray:
    """Pool-blended pair probability normalized per race to sum to `target_sum`:
    - `target_sum == 1` (Quinella): log-linear blend `alpha * ln q_pool + (1 - alpha) * ln P_order
      (+ beta * pace_compat)` followed by softmax.
    - `target_sum > 1` (Wide): log-odds blend `alpha * logit q_pool + (1 - alpha) * logit P_order
      (+ beta * pace_compat)` via per-race logistic intercept shift so every P stays in (0, 1)."""
    qp = np.clip(np.asarray(q_pool, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    po = np.clip(np.asarray(p_order, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    ts = np.asarray(target_sum, dtype=float)
    m = float(alpha) * np.log(qp) + (1.0 - float(alpha)) * np.log(po)
    if pace_compat is not None and beta != 0.0:
        pc = np.nan_to_num(np.asarray(pace_compat, dtype=float), nan=0.0)
        m = m + float(beta) * pc

    out = np.full(len(m), np.nan)
    for idx in _race_groups(race_id):
        if len(idx) == 0:
            continue
        ok = np.isfinite(m[idx])
        if not ok.any():
            continue
        target = float(ts[idx[0]])
        vals = m[idx[ok]]
        if abs(target - 1.0) < 1e-12:
            w = np.exp(vals - vals.max())
            out[idx[ok]] = w / w.sum()
        else:
            # Convert log-probability blend into log-odds scale for exact sum-to-M_r constraint
            logit_qp = np.log(qp[idx[ok]] / (1.0 - qp[idx[ok]]))
            logit_po = np.log(po[idx[ok]] / (1.0 - po[idx[ok]]))
            lm = float(alpha) * logit_qp + (1.0 - float(alpha)) * logit_po
            if pace_compat is not None and beta != 0.0:
                pc = np.nan_to_num(np.asarray(pace_compat, dtype=float)[idx[ok]], nan=0.0)
                lm = lm + float(beta) * pc
            out[idx[ok]] = _solve_sum_constraint(lm, target)
    return out


def _pair_log_loss(hit: np.ndarray, p: np.ndarray, *, is_multi: bool) -> float:
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    if is_multi:
        return float(-np.mean(hit * np.log(pc) + (1.0 - hit) * np.log(1.0 - pc)))
    # Single-winner pool (Quinella): negative log likelihood of winning pair(s)
    w = hit > 0.5
    if not w.any():
        return float("inf")
    return float(-np.mean(np.log(pc[w])))


def fit_pool_blend_alpha(
    oof: pd.DataFrame, quarter: str, *, target_sum: Any, with_pace: bool = False
) -> float | tuple[float, float]:
    """Fit blend weight alpha in [0, 1] (and optional beta on pace_compat) strictly on earlier
    quarters (`< quarter`)."""
    prior_mask = (oof["quarter"].astype(str) < str(quarter)).to_numpy()
    if not prior_mask.any():
        raise ValueError(f"no earlier OOF rows before {quarter}")
    sub = oof.loc[prior_mask]
    ts = np.asarray(target_sum, dtype=float)[prior_mask]
    ok = np.isfinite(sub["q_pool"].to_numpy(dtype=float)) & np.isfinite(
        sub["p_order"].to_numpy(dtype=float)
    )
    sub = sub.loc[ok]
    ts = ts[ok]
    if sub.empty:
        raise ValueError(f"no valid earlier OOF rows before {quarter}")

    qp = sub["q_pool"].to_numpy(dtype=float)
    po = sub["p_order"].to_numpy(dtype=float)
    rids = sub["race_id"].to_numpy()
    hit = sub["hit"].to_numpy(dtype=float)
    is_multi = bool(np.any(ts > 1.0 + 1e-9))

    def eval_loss(a: float, b: float = 0.0) -> float:
        pc = sub["pace_compat"].to_numpy(dtype=float) if with_pace else None
        p = blend_pair_probabilities(qp, po, rids, alpha=a, target_sum=ts, pace_compat=pc, beta=b)
        return _pair_log_loss(hit, p, is_multi=is_multi)

    # 1D grid + golden-section refinement on alpha in [0, 1]
    best_a, best_l = 0.5, float("inf")
    for a in np.linspace(0.0, 1.0, 21):
        loss = eval_loss(float(a))
        if loss < best_l:
            best_l, best_a = loss, float(a)
    lo, hi = max(0.0, best_a - 0.05), min(1.0, best_a + 0.05)
    for _ in range(10):
        m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if eval_loss(m1) <= eval_loss(m2):
            hi = m2
        else:
            lo = m1
    alpha = float(0.5 * (lo + hi))
    if not with_pace:
        return alpha

    # Optional 1D search on pace_compat beta in [-0.5, 0.5]
    best_b, best_lb = 0.0, eval_loss(alpha, 0.0)
    for b in np.linspace(-0.5, 0.5, 21):
        loss = eval_loss(alpha, float(b))
        if loss < best_lb:
            best_lb, best_b = loss, float(b)
    return alpha, float(best_b)


def recover_wide_pair_shares(
    lo: Any, hi: Any, combinations: Sequence[str], *, rate: float = POOL_RATES[WIDE]
) -> np.ndarray:
    """Recover implied Wide pair pool shares `s_hat_{ij}` summing to 1 from displayed lower-bound
    `lo` using JRA's `stake_back_share` inversion (`models.nowcast.wide_money`), odds-only.
    (`hi` is accepted for interface parity with ranged boards.)"""
    del hi
    lo_a = np.asarray(lo, dtype=float)
    ok = np.isfinite(lo_a) & (lo_a > float(rate))
    if not ok.any():
        return np.full(len(lo_a), np.nan)
    if ok.all():
        raw = nc.wide_money(lo_a, list(combinations), float(rate))
        if np.all(np.isfinite(raw)) and np.all(raw > 0):
            total = float(raw.sum())
            if total > 0:
                return raw / total
    # Fallback when a pair is unpriced or wide_money fails: proportional 1/lo shares
    out = np.full(len(lo_a), np.nan)
    inv = 1.0 / lo_a[ok]
    out[ok] = inv / inv.sum()
    return out


def wide_expected_dividend_race(
    pair_shares: Any,
    combinations: Sequence[str],
    *,
    u: Any,
    horse_nos: Sequence[int] | None = None,
    gammas: Sequence[float] = (1.0, 1.0),
    rate: float = POOL_RATES[WIDE],
    unit: float = 100.0,
    dividend_step: float = 10.0,
    min_dividend: float = 110.0,
) -> tuple[np.ndarray, np.ndarray]:
    """For every pair `(i, j)` in a race, compute exact structural expected Wide dividend (in
    decimal odds = yen / unit) and conditional dividend SD given `(i, j)` place, by summing
    `core.pricing.stake_back_share_dividend` over every possible third placer `k` weighted by
    #1307's `P(k places | i, j place)`.

    When `horse_nos` is given (one integer per entry of `u`), `u` is sliced strictly to the
    active runners priced in `combinations`, preventing runner-index misalignment or phantom
    zero-share third placers when a runner is scratched or absent from the Wide board.
    """
    shares = np.asarray(pair_shares, dtype=float)
    u_raw = np.asarray(u, dtype=float)

    # Parse 'a,b' into sorted pairs and collect active runners present on the Wide board
    parsed: list[tuple[int, int]] = []
    runners_set: set[int] = set()
    for text in combinations:
        a_s, b_s = str(text).split(",")
        a, b = sorted((int(a_s), int(b_s)))
        parsed.append((a, b))
        runners_set.add(a)
        runners_set.add(b)
    runner_list = sorted(runners_set)

    if horse_nos is not None:
        hno_arr = [int(h) for h in horse_nos]
        if len(hno_arr) != len(u_raw):
            raise ValueError(f"horse_nos length {len(hno_arr)} != u length {len(u_raw)}")
        u_by_hno = {h: float(val) for h, val in zip(hno_arr, u_raw, strict=True)}
        active_runners = [h for h in runner_list if h in u_by_hno and np.isfinite(u_by_hno[h])]
        u_a = np.array([u_by_hno[h] for h in active_runners], dtype=float)
        idx_map = {h: pos for pos, h in enumerate(active_runners)}
    else:
        if len(runner_list) != len(u_raw):
            raise ValueError(
                f"runner_list size {len(runner_list)} != u length {len(u_raw)}; "
                "pass horse_nos explicitly when scratched/missing runners exist"
            )
        u_a = u_raw
        idx_map = {h: pos for pos, h in enumerate(runner_list)}

    n = len(u_a)
    exp_div = np.full(len(parsed), np.nan)
    sd_div = np.full(len(parsed), np.nan)
    if n < 3:
        return exp_div, sd_div
    s3 = unordered_top3_tensor(u_a, gammas=gammas)

    share_lookup: dict[tuple[int, int], float] = {}
    for k_idx, (a, b) in enumerate(parsed):
        if a in idx_map and b in idx_map and np.isfinite(shares[k_idx]) and shares[k_idx] > 0:
            ia, ib = sorted((idx_map[a], idx_map[b]))
            share_lookup[(ia, ib)] = float(shares[k_idx])

    for p_idx, (a, b) in enumerate(parsed):
        if a not in idx_map or b not in idx_map:
            continue
        ia, ib = sorted((idx_map[a], idx_map[b]))
        s_ab = share_lookup.get((ia, ib), np.nan)
        if not (np.isfinite(s_ab) and s_ab > 0):
            continue
        cond_w = s3[ia, ib, :].copy()
        cond_w[ia] = 0.0
        cond_w[ib] = 0.0
        total_w = float(cond_w.sum())
        if total_w <= 0.0:
            continue
        probs_k = cond_w / total_w

        mean_d = 0.0
        mean_d2 = 0.0
        for k in range(n):
            pk = float(probs_k[k])
            if pk <= 0.0 or k in (ia, ib):
                continue
            s_ak = share_lookup.get((min(ia, k), max(ia, k)), 0.0)
            s_bk = share_lookup.get((min(ib, k), max(ib, k)), 0.0)
            div_yen = stake_back_share_dividend(
                s_ab,
                [s_ak, s_bk],
                rate=float(rate),
                unit=float(unit),
                dividend_step=float(dividend_step),
                min_dividend=float(min_dividend),
            )
            d_dec = div_yen / float(unit)
            mean_d += pk * d_dec
            mean_d2 += pk * (d_dec**2)
        exp_div[p_idx] = mean_d
        sd_div[p_idx] = math.sqrt(max(mean_d2 - mean_d**2, 0.0))
    return exp_div, sd_div


def calibrate_pair_kappa_oof(
    oof: pd.DataFrame,
    *,
    edges: Sequence[float],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> np.ndarray:
    """Out-of-fold empirical conditional payout multiplier
    `kappa_b = E[(dividend / 100) / expected_odds_struct | hit, odds band b]`
    fitted strictly on earlier quarters (`< quarter_k`) only."""
    q_col = oof["quarter"].astype(str).to_numpy()
    quarters = sorted(pd.unique(q_col))
    e = np.asarray(edges, dtype=float)
    n_bands = len(edges) + 1
    out = np.full(len(oof), np.nan)

    struct_all = oof["expected_odds_struct"].to_numpy(dtype=float)
    div_all = oof["dividend"].to_numpy(dtype=float)
    hit_all = oof["hit"].to_numpy(dtype=bool)
    bands_all = np.searchsorted(
        e, np.where(np.isfinite(struct_all), struct_all, np.inf), side="left"
    )

    for q in quarters:
        prior = q_col < q
        curr = q_col == q
        if not prior.any():
            continue
        ok_w = (
            prior
            & hit_all
            & np.isfinite(struct_all)
            & (struct_all > 0)
            & np.isfinite(div_all)
            & (div_all > 0)
        )
        if not ok_w.any():
            continue
        ratios = (div_all[ok_w] / 100.0) / struct_all[ok_w]
        kappa_g = float(np.mean(ratios))
        b_w = bands_all[ok_w]
        by_b: dict[int, float] = {}
        for b in range(n_bands):
            m = b_w == b
            nb = int(m.sum())
            by_b[b] = (
                kappa_g
                if nb == 0
                else float(
                    (float(ratios[m].sum()) + float(prior_weight) * kappa_g)
                    / (nb + float(prior_weight))
                )
            )
        curr_idx = np.flatnonzero(curr & np.isfinite(struct_all) & (struct_all > 0))
        out[curr_idx] = np.array([by_b.get(int(bands_all[i]), kappa_g) for i in curr_idx])
    return out


# ---------------------------------------------------------------------------------------------
# Spec, scoring, money evaluation, and study orchestration
# ---------------------------------------------------------------------------------------------


def build_spec(
    *,
    decisions: Sequence[str],
    pools: Sequence[str] = POOLS,
    quarters: Sequence[str],
    margins: Sequence[float] = DEFAULT_MARGINS,
    odds_edges: Sequence[float],
    bootstrap: Mapping[str, Any],
    ordering_ref: Mapping[str, Any],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> dict[str, Any]:
    quarters = sorted(set(str(q) for q in quarters))
    if len(quarters) < 2:
        raise ValueError("need at least 2 quarters (burn-in + scored)")
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": list(decisions),
        "primary_decision": list(decisions)[0],
        "pools": list(pools),
        "variants": list(VARIANTS),
        "margins": [float(m) for m in margins],
        "variant_count": len(decisions) * len(pools) * len(VARIANTS) * len(margins),
        "quarters": quarters,
        "burn_in": quarters[0],
        "scored_quarters": quarters[1:],
        "odds_edges": [float(e) for e in odds_edges],
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "stake": float(STAKE),
        "prior_weight": float(prior_weight),
        "ordering_ref": dict(ordering_ref),
    }


@dataclass(frozen=True)
class WideQuinellaResult:
    predictions: pd.DataFrame
    comparison: pd.DataFrame
    returns: pd.DataFrame
    fits: pd.DataFrame
    artifacts: pd.DataFrame
    variant_count: int


def _filter_eligible_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude jump races and floor-bound pools (`core.pricing.floor_bound(..., 1.1)`)."""
    keep = ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
    sub = df.loc[keep].copy()
    if sub.empty:
        return sub
    # Drop races where any priced odds hits the minimum 1.1 floor
    bad_races: set[str] = set()
    for rid, g in sub.groupby("race_id", sort=False):
        if floor_bound(g["odds_lo_d"].to_numpy(dtype=float), MIN_FLOOR_ODDS):
            bad_races.add(str(rid))
    if bad_races:
        sub = sub[~sub["race_id"].astype(str).isin(bad_races)].copy()
    return sub.reset_index(drop=True)


def _post_race_d5_pair_probs(df: pd.DataFrame, *, pool: str, paid_pairs: np.ndarray) -> np.ndarray:
    """Post-race D5 baseline from each pool's closing (`final_odds_lo`) board uniformly across
    every pair in a race (grid midpoint `+ 0.05`, no selective dividend swap on Wide winners, and
    missing closing odds stay NaN rather than falling back to decision-time odds)."""
    lo = df["final_odds_lo"].to_numpy(dtype=float)
    eff = np.where(np.isfinite(lo) & (lo > 0.0), lo + 0.05, np.nan)
    return anchor_q_pool(eff, df["race_id"].to_numpy(), pool=pool, paid_pairs=paid_pairs)


def record_params(
    spec: Mapping[str, Any], *, decision: str, pool: str, variant: str, margin: float
) -> dict[str, Any]:
    """Canonical RunRecord `params` (including `leaderboard`) shared by scored and failed records
    so `Registry.family_size` stays stable across retries."""
    rate = float(spec.get("pool_rates", POOL_RATES)[pool])
    return {
        "decision": str(decision),
        "pool": str(pool),
        "variant": str(variant),
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": str(pool),
            "rule": (
                f"flat ¥{float(spec['stake']):.0f} {pool} when "
                f"EV >= {1.0 + float(margin):.2f} using {variant}"
            ),
            "selection": "decision_time",
            "payout_rate": rate,
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def _pair_receipts(df: pd.DataFrame, stake: np.ndarray) -> np.ndarray:
    bet = stake > 0
    starter = df["starter_pair"].to_numpy(dtype=bool)
    hit = df["hit"].to_numpy(dtype=bool)
    div = df["dividend"].to_numpy(dtype=float)
    unpaid = bet & starter & hit & ~np.isfinite(div)
    if unpaid.any():
        raise ValueError(f"{int(unpaid.sum())} backed winning pair(s) without a dividend")
    paid = np.where(hit & starter & bet, stake / 100.0 * np.nan_to_num(div), 0.0)
    return np.where(bet, np.where(starter, paid, stake), 0.0)


def _money_row(
    df: pd.DataFrame, stake: np.ndarray, *, boot: Mapping[str, Any], total_races: int
) -> dict[str, Any]:
    got = _pair_receipts(df, stake)
    bet = stake > 0
    n_bets = int(bet.sum())
    bet_races = int(pd.unique(df["race_id"].to_numpy()[bet]).size) if n_bets else 0
    bet_meetings = int(pd.unique(df["meeting_id"].to_numpy()[bet]).size) if n_bets else 0
    skip_rate = 1.0 - (bet_races / max(total_races, 1))
    out: dict[str, Any] = {
        "n_bets": n_bets,
        "n_races": bet_races,
        "n_meetings": bet_meetings,
        "skip_rate": float(skip_rate),
        "staked": float(stake[bet].sum()) if n_bets else 0.0,
        "received": float(got[bet].sum()) if n_bets else 0.0,
        "return_per_100": np.nan,
        "lo": np.nan,
        "hi": np.nan,
        "sd_per_bet": np.nan,
        "bets_for_5pct_power": np.nan,
    }
    if n_bets == 0:
        return out
    unit_ret = got[bet] / stake[bet]
    sd_bet = float(np.std(unit_ret, ddof=1)) if n_bets > 1 else np.nan
    out["return_per_100"] = 100.0 * out["received"] / out["staked"]
    out["sd_per_bet"] = sd_bet
    if np.isfinite(sd_bet) and sd_bet > 0:
        # Sample size for 80% power on a one-sided 95% test of a +5% edge:
        # ((z_0.95 + z_0.80) * sd / 0.05)^2
        z_power = 1.6448536269514722 + 0.8416212335729143
        out["bets_for_5pct_power"] = float((z_power * sd_bet / 0.05) ** 2)
    codes = pd.factorize(df["meeting_id"].to_numpy()[bet])[0]
    reps = wr.ratio_bootstrap(
        np.bincount(codes, weights=got[bet]),
        np.bincount(codes, weights=stake[bet]),
        n_boot=int(boot["n_boot"]),
        seed=int(boot["seed"]),
    )
    level = float(boot["level"])
    out["lo"] = float(np.quantile(reps, 1.0 - level))
    out["hi"] = float(np.quantile(reps, level))
    return out


def _race_pair_loss(df: pd.DataFrame, p_col: str, *, is_multi: bool) -> pd.Series:
    hit = df["hit"].to_numpy(dtype=float)
    p = np.clip(df[p_col].to_numpy(dtype=float), 1e-12, 1.0 - 1e-12)
    if is_multi:
        loss = -(hit * np.log(p) + (1.0 - hit) * np.log(1.0 - p))
        tmp = pd.DataFrame({"race_id": df["race_id"].to_numpy(), "loss": loss})
        return tmp.groupby("race_id", sort=False)["loss"].mean()
    w = hit > 0.5
    tmp = pd.DataFrame({"race_id": df["race_id"].to_numpy()[w], "loss": -np.log(p[w])})
    return tmp.groupby("race_id", sort=False)["loss"].mean()


def score_study(
    data: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> WideQuinellaResult:
    frozen = registry.frozen_spec(spec["family_id"])
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {spec['family_id']!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    decisions = list(spec["decisions"])
    pools = list(spec["pools"])
    quarters = list(spec["quarters"])
    scored_qs = [str(q) for q in spec["scored_quarters"]]
    scored_set = set(scored_qs)
    boot = spec["bootstrap"]
    edges = tuple(float(e) for e in spec["odds_edges"])
    margins = tuple(float(m) for m in spec["margins"])

    pred_parts: list[pd.DataFrame] = []
    comp_rows: list[dict[str, Any]] = []
    ret_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    artifact_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    for d in decisions:
        runners_df = data[d]["runners"]
        runners_by_race = {
            str(rid): g.sort_values("horse_no")
            for rid, g in runners_df.groupby("race_id", sort=False)
        }
        for pool in pools:
            say(f"[#1344] scoring {d} {pool}")
            df = _filter_eligible_pairs(data[d][pool])
            df["quarter"] = quarter_labels(df["race_date"])
            df = df[df["quarter"].isin(quarters)].reset_index(drop=True)
            is_multi = pool == WIDE
            paid_pairs = np.full(len(df), 3.0 if is_multi else 1.0)
            rate = POOL_RATES[pool]

            df["pool"] = pool
            df["q_pool"] = anchor_q_pool(
                df["odds_lo_d"], df["race_id"], pool=pool, paid_pairs=paid_pairs
            )
            df["q_post_d5"] = _post_race_d5_pair_probs(df, pool=pool, paid_pairs=paid_pairs)

            # Compute structural expected dividend & conditional dividend SD
            if pool == QUINELLA:
                df["expected_odds_struct"] = df["odds_lo_d"].to_numpy(dtype=float)
                df["div_cond_sd"] = 0.0
            else:
                exp_d = np.full(len(df), np.nan)
                sd_d = np.full(len(df), np.nan)
                for idx in _race_groups(df["race_id"].to_numpy()):
                    rid = str(df["race_id"].iloc[idx[0]])
                    r_df = runners_by_race.get(rid)
                    if r_df is None or len(r_df) < 3:
                        continue
                    combos = [
                        f"{int(a)},{int(b)}"
                        for a, b in zip(
                            df["horse_no_i"].iloc[idx], df["horse_no_j"].iloc[idx], strict=True
                        )
                    ]
                    shares = recover_wide_pair_shares(
                        df["odds_lo_d"].iloc[idx].to_numpy(dtype=float),
                        df["odds_hi_d"].iloc[idx].to_numpy(dtype=float),
                        combos,
                        rate=rate,
                    )
                    gammas_race = (
                        (float(r_df["gamma_2"].iloc[0]), float(r_df["gamma_3"].iloc[0]))
                        if "gamma_2" in r_df.columns and "gamma_3" in r_df.columns
                        else (1.0, 1.0)
                    )
                    ed, sdd = wide_expected_dividend_race(
                        shares,
                        combos,
                        u=r_df["u"].to_numpy(dtype=float),
                        horse_nos=r_df["horse_no"].to_numpy(dtype=int),
                        gammas=gammas_race,
                        rate=rate,
                    )
                    exp_d[idx] = ed
                    sd_d[idx] = sdd
                df["expected_odds_struct"] = exp_d
                df["div_cond_sd"] = sd_d

            # OOF empirical conditional payout multiplier kappa_b strictly on earlier quarters
            df["kappa_b"] = calibrate_pair_kappa_oof(
                df, edges=edges, prior_weight=float(spec["prior_weight"])
            )

            # Fit alpha (and optional beta on pace_compat) strictly on earlier quarters
            for variant in VARIANTS:
                with_pace = variant == "blend_pace"
                if with_pace and "pace_compat" not in df.columns:
                    raise KeyError(
                        "variant 'blend_pace' requires a decision-time 'pace_compat' column"
                    )
                p_col = f"p_{variant}"
                p_out = np.full(len(df), np.nan)
                for q in quarters:
                    if q == spec["burn_in"]:
                        continue
                    m = (df["quarter"] == q).to_numpy()
                    if with_pace:
                        alpha, beta = fit_pool_blend_alpha(
                            df, q, target_sum=paid_pairs, with_pace=True
                        )  # type: ignore[misc]
                    else:
                        alpha = float(
                            fit_pool_blend_alpha(df, q, target_sum=paid_pairs, with_pace=False)
                        )
                        beta = 0.0
                    p_out[m] = blend_pair_probabilities(
                        df.loc[m, "q_pool"],
                        df.loc[m, "p_order"],
                        df.loc[m, "race_id"],
                        alpha=alpha,
                        target_sum=paid_pairs[m],
                        pace_compat=df.loc[m, "pace_compat"] if with_pace else None,
                        beta=beta,
                    )
                    fit_rows.append(
                        {
                            "decision": d,
                            "pool": pool,
                            "variant": variant,
                            "quarter": q,
                            "alpha": round(alpha, 4),
                            "beta": round(beta, 4),
                        }
                    )
                df[p_col] = p_out

            scored = df[df["quarter"].isin(scored_set)].reset_index(drop=True)
            # Primary exported pair prob = "blend"
            p_primary = scored["p_blend"].to_numpy(dtype=float)
            e_div_cal = scored["kappa_b"].to_numpy(dtype=float) * scored[
                "expected_odds_struct"
            ].to_numpy(dtype=float)
            sd_div_cal = scored["kappa_b"].to_numpy(dtype=float) * scored["div_cond_sd"].to_numpy(
                dtype=float
            )
            ev_primary = p_primary * e_div_cal
            # Exact ticket SD incorporating both hit/miss variance and conditional dividend SD:
            # E[R^2] = p * (E[D]^2 + SD[D]^2), Var(R) = E[R^2] - (p * E[D])^2
            p_clip = np.clip(p_primary, 0.0, 1.0)
            var_ticket = p_clip * (e_div_cal**2 + sd_div_cal**2) - (p_clip * e_div_cal) ** 2
            sd_ticket = np.where(
                np.isfinite(var_ticket), np.sqrt(np.maximum(var_ticket, 0.0)), np.nan
            )

            scored["p_pair"] = p_primary
            scored["ev"] = ev_primary
            scored["sd_ticket"] = sd_ticket
            scored["decision"] = d
            pred_parts.append(scored)

            # Paired pair log loss vs D5 final-price baseline (primary) and P_order (secondary)
            meeting = scored.groupby("race_id", sort=False)["meeting_id"].first()
            race_q = scored.groupby("race_id", sort=False)["quarter"].first()
            ref_losses = {
                "post_race_d5": _race_pair_loss(scored, "q_post_d5", is_multi=is_multi),
                "q_pool": _race_pair_loss(scored, "q_pool", is_multi=is_multi),
                "p_order": _race_pair_loss(scored, "p_order", is_multi=is_multi),
            }
            for variant in VARIANTS:
                m_loss = _race_pair_loss(scored, f"p_{variant}", is_multi=is_multi)
                for rname, r_loss in ref_losses.items():
                    gain = (r_loss - m_loss).dropna()
                    rq = race_q.reindex(gain.index).to_numpy()
                    for period in (ALL, *scored_qs):
                        sub_g = gain if period == ALL else gain[rq == period]
                        row: dict[str, Any] = {
                            "decision": d,
                            "pool": pool,
                            "variant": variant,
                            "reference": rname,
                            "period": period,
                            "races": len(sub_g),
                            "meetings": int(meeting.reindex(sub_g.index).nunique()),
                        }
                        if len(sub_g):
                            iv = paired_bootstrap(
                                sub_g,
                                meeting,
                                n_boot=int(boot["n_boot"]),
                                level=float(boot["level"]),
                                seed=int(boot["seed"]),
                            )
                            row |= {"gain": float(sub_g.mean()), "lo": iv.lo, "hi": iv.hi}
                        else:
                            row |= {"gain": np.nan, "lo": np.nan, "hi": np.nan}
                        comp_rows.append(row)

            # Money rows across margin grid for each variant
            total_races = int(scored["race_id"].nunique())
            for variant in VARIANTS:
                ev_v = scored[f"p_{variant}"].to_numpy(dtype=float) * e_div_cal
                for margin in margins:
                    st = np.where(np.isfinite(ev_v) & (ev_v >= 1.0 + margin), STAKE, 0.0)
                    mr = _money_row(scored, st, boot=boot, total_races=total_races)
                    ret_rows.append(
                        {
                            "decision": d,
                            "pool": pool,
                            "variant": variant,
                            "margin": margin,
                            "period": ALL,
                            **mr,
                        }
                    )
                    # Record registry entry for this (decision, pool, variant, margin)
                    f_metrics: list[FoldMetric] = []
                    n_b = int(mr["n_bets"])
                    val = float(mr["return_per_100"])
                    if n_b > 0 and np.isfinite(val):
                        lo_v = float(mr["lo"]) if np.isfinite(mr["lo"]) else None
                        hi_v = float(mr["hi"]) if np.isfinite(mr["hi"]) else None
                        f_metrics.append(
                            FoldMetric(
                                fold="development",
                                metric="return_per_100",
                                value=val,
                                lo=lo_v,
                                hi=hi_v,
                                n=n_b,
                            )
                        )
                        n_m = int(mr.get("n_meetings", 0))
                        if n_m > 0:
                            f_metrics.append(
                                FoldMetric("development", "n_meetings", float(n_m), None, None, n_m)
                            )
                    records.append(
                        RunRecord(
                            hypothesis_id=str(spec["hypothesis_id"]),
                            family_id=str(spec["family_id"]),
                            variant=f"{pool}:{variant}:m{margin:.2f}:{d}",
                            ticket=int(spec["ticket"]),
                            git_sha=git_sha,
                            data_builds=dict(data_builds or {}),
                            sources=tuple(sources),
                            fold_scheme=f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}",
                            components={"model": "wide_quinella", "pool": pool, "variant": variant},
                            params=record_params(
                                spec, decision=d, pool=pool, variant=variant, margin=margin
                            ),
                            metrics=tuple(f_metrics),
                            status="scored",
                        )
                    )

            # Export per-quarter OOF (p_pair, ev, sd_ticket) for #1346
            stem = f"{spec['family_id']}-{spec_hash[:16]}"
            for q in scored_qs:
                q_df = scored[scored["quarter"] == q]
                if q_df.empty:
                    continue
                folder = model_dir(d) / stem / q
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{pool.lower()}-pairs.parquet"
                q_df[list(EXPORT_COLUMNS)].to_parquet(path, index=False)
                artifact_rows.append(
                    {
                        "decision": d,
                        "pool": pool,
                        "quarter": q,
                        "rows": len(q_df),
                        "path": str(path),
                    }
                )

    registry.append_many(records)
    return WideQuinellaResult(
        predictions=pd.concat(pred_parts, ignore_index=True),
        comparison=pd.DataFrame(comp_rows),
        returns=pd.DataFrame(ret_rows),
        fits=pd.DataFrame(fit_rows),
        artifacts=pd.DataFrame(artifact_rows),
        variant_count=registry.family_size(str(spec["family_id"])),
    )
