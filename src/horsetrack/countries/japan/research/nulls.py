"""The evaluation protocol v2's nulls for a Win policy's return per ¥100 (#1141, epic #1136).

Every Win policy of the protocol-2 reruns is reported against two nulls, beside its within-race
shuffled-p placebo (`watch_confirm.shuffled_p`, a descriptive row):

- `placebo_full_null(rows, policy, *, seeds)`: the policy rerun end to end, every fitting and
  selection step it makes (a walk-forward k, a selector's pick) included, on each seed's full-model
  placebo (`watch_confirm.placebo_full`: the residual ln(p / q_proj) permuted within race, one
  permutation at T-11 and T-6), and settled: one row per seed.
- `odds_matched_null(bets, candidates, *, seeds, edges)`: per seed, `odds_matched_draw`'s random
  Win bets with the policy's own mix of stack fold x Win odds band (`member_fold`, the band of
  `win_odds` under `edges`), drawn from the candidate runners of each cell uniformly without
  replacement, settled at win_dividend (`mining.win_payout`: a late scratch refunded). It asks
  whether the policy beats picking at random at the same prices in the same quarters.

Each takes at least `MIN_SEEDS` distinct seeds, no seed twice, and returns the columns `COLUMNS`
(seed, n_bets, return_per_100; NaN without a bet). Pure: no I/O, no registry.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import watch_confirm as wc

MIN_SEEDS = 20
COLUMNS = ["seed", "n_bets", "return_per_100"]


def check_seeds(seeds: Iterable[int]) -> tuple[int, ...]:
    """`seeds` as ints: at least `MIN_SEEDS` of them, every one distinct, else ValueError."""
    out = tuple(int(s) for s in seeds)
    if len(set(out)) != len(out):
        raise ValueError(f"a null's seeds must be distinct: {out}")
    if len(out) < MIN_SEEDS:
        raise ValueError(f"a null takes at least {MIN_SEEDS} seeds, got {len(out)}")
    return out


def _frame(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS).astype({"seed": int, "n_bets": int})


def placebo_full_null(
    rows: pd.DataFrame,
    policy: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    seeds: Iterable[int],
) -> pd.DataFrame:
    """Per seed, `policy` (rows -> bets with stake and payout, its own selection steps inside) on
    `watch_confirm.placebo_full(rows, seed=seed)`, settled: n_bets and 100 x paid / staked."""
    out = []
    for seed in check_seeds(seeds):
        bets = policy(wc.placebo_full(rows, seed=seed))
        out.append((seed, len(bets), mining.per_100(bets)))
    return _frame(out)


def odds_bands(odds, edges: Sequence[float]) -> np.ndarray:
    """Each Win price's band: the first i with odds <= edges[i], else len(edges); -1 for a price
    that cannot be read (NaN), which no band holds."""
    values = np.asarray(odds, dtype=float)
    bands = np.searchsorted(np.asarray(edges, dtype=float), values, side="left")
    return np.where(np.isfinite(values), bands, -1)


def _cells(frame: pd.DataFrame, edges: Sequence[float]) -> list[tuple[str, int]]:
    """Each row's (member_fold, Win odds band)."""
    folds = frame["member_fold"].astype(str).to_numpy(dtype=object).tolist()
    return list(zip(folds, odds_bands(frame["win_odds"], edges).tolist(), strict=True))


def odds_matched_draw(
    bets: pd.DataFrame, candidates: pd.DataFrame, *, seed: int, edges: Sequence[float]
) -> pd.DataFrame:
    """Random candidates with `bets`' mix of (member_fold, Win odds band): per cell, in sorted
    cell order, as many as the bets hold there, uniformly without replacement among that cell's
    candidates (numpy default_rng(seed)). A bet or candidate without a Win price is in no cell (a
    bet of none is not matched); a cell with fewer candidates than bets is a ValueError."""
    edges = tuple(float(e) for e in edges)
    if list(edges) != sorted(edges) or len(set(edges)) != len(edges):
        raise ValueError(f"edges must be increasing: {edges}")
    want = Counter(cell for cell in _cells(bets, edges) if cell[1] >= 0)
    have: dict[tuple[str, int], list[int]] = {}
    for i, cell in enumerate(_cells(candidates, edges)):
        have.setdefault(cell, []).append(i)
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for cell in sorted(want):
        pool = np.asarray(have.get(cell, []), dtype=int)
        n = want[cell]
        if len(pool) < n:
            raise ValueError(f"cell {cell} has {len(pool)} candidates for {n} bets")
        picked += pool[rng.choice(len(pool), size=n, replace=False)].tolist()
    return candidates.iloc[sorted(picked)].reset_index(drop=True)


def odds_matched_null(
    bets: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    seeds: Iterable[int],
    edges: Sequence[float],
) -> pd.DataFrame:
    """Per seed, `odds_matched_draw`'s runners as flat Win bets settled at win_dividend
    (`mining.win_payout`): n_bets and the mean return per 100 yen (NaN without a bet)."""
    out = []
    for seed in check_seeds(seeds):
        drawn = odds_matched_draw(bets, candidates, seed=seed, edges=edges)
        paid = mining.win_payout(drawn)[0] if len(drawn) else np.array([])
        out.append((seed, len(drawn), float(paid.mean()) if len(paid) else math.nan))
    return _frame(out)
