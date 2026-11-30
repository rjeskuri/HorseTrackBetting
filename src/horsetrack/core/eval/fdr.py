"""Benjamini-Hochberg FDR and a within-race shuffle placebo (#806).

D17 (amended 2026-11-27, epic #447): the multiple-testing policy is the shrinkage of the ranking and
the variants searched beside every row; SPA, StepM and FDR are reported diagnostics only. So the
mask ``benjamini_hochberg`` returns is a reported screen: it gates no row, adopts nothing and
removes nothing from the leaderboard or the registry.

``shuffle_within_race`` is the placebo for such a screen: it breaks the link between the named
columns and the rest of each race while keeping every race's own values.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def benjamini_hochberg(pvalues: Sequence[float], q: float) -> np.ndarray:
    """The step-up procedure at level ``q``, as a boolean mask in input order.

    Rejects every p-value up to the largest rank k, in ascending order, with
    ``p_(k) <= k / m * q``. A NaN p-value is never rejected and does not count toward ``m``.
    """
    p = np.asarray(pvalues, dtype=float)
    mask = np.zeros(p.shape, dtype=bool)
    valid = np.flatnonzero(~np.isnan(p))
    m = valid.size
    if m == 0:
        return mask
    order = valid[np.argsort(p[valid], kind="stable")]
    sorted_p = p[order]
    ranks = np.arange(1, m + 1)
    passing = np.flatnonzero(sorted_p <= ranks * q / m)
    if passing.size:
        mask[order[: passing[-1] + 1]] = True
    return mask


def shuffle_within_race(
    frame: pd.DataFrame, columns: Sequence[str], *, race_col: str = "race_id", seed: int
) -> pd.DataFrame:
    """A copy of ``frame`` with ``columns`` permuted jointly among each race's rows.

    One permutation per race is applied to all the named columns, so they move together; every
    other column, the index and the row order are kept. Races are visited in sorted order, so the
    result is deterministic for a ``seed``.
    """
    columns = list(columns)
    out = frame.copy(deep=True)
    rng = np.random.default_rng(seed)
    values = {column: frame[column].to_numpy() for column in columns}
    shuffled = {column: values[column].copy() for column in columns}
    for positions in frame.groupby(race_col, sort=True).indices.values():
        permuted = positions[rng.permutation(len(positions))]
        for column in columns:
            shuffled[column][positions] = values[column][permuted]
    for column in columns:
        out[column] = shuffled[column]
    return out
