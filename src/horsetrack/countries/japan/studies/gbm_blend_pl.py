"""The ridge + GBM margin blend, the debut interactions and the finishing-order backbone (#1307).

The pure helpers of #1307's study (epic #1185). Quarter labels are #1294's ("2021Q1", ...), ordered
as strings; "earlier" means a label sorting before.

- `fit_blend_weight(oof, quarter)`: the w in [0, 1] of u = b ln q + w f_ridge + (1 - w) f_gbm for
  `quarter`, the conditional-logit maximum likelihood (b free) on the out-of-fold rows of the
  quarters before it only; when the free optimum leaves [0, 1], w is the nearer bound (the
  profile likelihood in w is concave). b is the caller's to refit at that w.
- `fit_stage_discounts(oof, quarter)`: (gamma_2, gamma_3), the maximum likelihood discounts of
  P(2nd = j | 1st) ∝ p_j^gamma_2 and P(3rd = k | 1st, 2nd) ∝ p_k^gamma_3 over the runners not yet
  placed (p the within-race softmax of u), on the rows of the quarters before `quarter` only:
  each a one-column conditional logit on ln p over the stage's set.
- `LOW_STARTS`, `DEBUT_CROSSED`, `debut_interactions(frame)`: is_debut and the low-starts
  indicator (not a debut, career_starts <= LOW_STARTS) crossed with the precocity, workout and
  pedigree columns, so the 13-concept ridge carries the debut signal inside the one model.
- `ordering_stages(u, gammas)`, `top3_probabilities(u, race_id, gammas)`,
  `pair_probabilities(u, race_id, gammas)`: the discounted-stage Plackett-Luce ordering of one
  race, each runner's P(1st), P(top 2), P(top 3) and each pair's P(both in the top 2 / top 3).
  gammas (1, 1) is the plain Plackett-Luce ordering of u.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.models.gbm_softmax import race_softmax

# Runners with 1 to LOW_STARTS career starts (and the ones with none that are not debuts) are the
# low-starts group: the form columns are thin there, so the precocity and pedigree priors carry it.
LOW_STARTS = 3
DEBUT_CROSSED = (
    # precocity
    "sire_debut_ae",
    "sire_first3_ae",
    # workouts
    "wk_ff_vs_par_latest",
    "wk_ff_vs_par_best",
    "wk_n_28d",
    "wk_cyb_training_eval_1",
    # pedigree
    "sire_ae",
    "dam_sire_ae",
    "dam_produce_ae",
    "sale_price_rel",
)


def _earlier(oof: pd.DataFrame, quarter: str) -> pd.DataFrame:
    rows = oof[oof["quarter"].astype(str) < str(quarter)]
    if rows.empty:
        raise ValueError(f"no out-of-fold rows before {quarter}: nothing to fit on")
    return rows


# ---------------------------------------------------------------------------------------------
# The blend weight and the stage discounts
# ---------------------------------------------------------------------------------------------


def fit_blend_weight(oof: pd.DataFrame, quarter: str) -> float:
    """The blend weight w for `quarter` from the earlier quarters' out-of-fold rows (module
    docstring). `oof` columns: quarter, race_id, won, ln_q, f_ridge, f_gbm."""
    rows = _earlier(oof, quarter)
    race_id = rows["race_id"].to_numpy()
    won = rows["won"].to_numpy(dtype=bool)
    ln_q = rows["ln_q"].to_numpy(dtype=float)
    f_ridge = rows["f_ridge"].to_numpy(dtype=float)
    f_gbm = rows["f_gbm"].to_numpy(dtype=float)
    # u = b ln q + f_gbm + w (f_ridge - f_gbm): a conditional logit at offset f_gbm.
    free = fit_conditional_logit(
        np.column_stack([ln_q, f_ridge - f_gbm]), race_id, won, offset=f_gbm
    )
    w = float(free.coef[1])
    return min(max(w, 0.0), 1.0)


def fit_stage_discounts(oof: pd.DataFrame, quarter: str) -> tuple[float, float]:
    """(gamma_2, gamma_3) for `quarter` from the earlier quarters' rows (module docstring).
    `oof` columns: quarter, race_id, finish (NaN unknown), u."""
    rows = _earlier(oof, quarter)
    race_id = rows["race_id"].to_numpy()
    finish = rows["finish"].to_numpy(dtype=float)
    ln_p = np.log(race_softmax(rows["u"].to_numpy(dtype=float), race_id))
    gammas = []
    for stage in (2, 3):
        in_set = ~(finish < stage)
        fit = fit_conditional_logit(ln_p[in_set][:, None], race_id[in_set], finish[in_set] == stage)
        gammas.append(float(fit.coef[0]))
    return gammas[0], gammas[1]


# ---------------------------------------------------------------------------------------------
# Debut and low-starts interactions
# ---------------------------------------------------------------------------------------------


def debut_interactions(frame: pd.DataFrame, *, crossed: Sequence[str] = DEBUT_CROSSED):
    """is_debut x c and low_starts x c for each c in `crossed`, on `frame`'s index."""
    debut = frame["is_debut"].to_numpy(dtype=float)
    starts = frame["career_starts"].to_numpy(dtype=float)
    low = ((debut == 0) & (starts <= LOW_STARTS)).astype(float)
    columns = {}
    for c in crossed:
        columns[f"is_debut_x_{c}"] = debut * frame[c].to_numpy(dtype=float)
    for c in crossed:
        columns[f"low_starts_x_{c}"] = low * frame[c].to_numpy(dtype=float)
    return pd.DataFrame(columns, index=frame.index)


# ---------------------------------------------------------------------------------------------
# The finishing order
# ---------------------------------------------------------------------------------------------


def _normalise(weights: np.ndarray) -> np.ndarray:
    total = weights.sum(axis=-1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def ordering_stages(u, *, gammas: Sequence[float] = (1.0, 1.0)):
    """(p1, p2, p3) of one race (module docstring): p1[i] = P(1st = i), p2[i, j] =
    P(2nd = j | 1st = i), p3[i, j, k] = P(3rd = k | 1st = i, 2nd = j)."""
    u = np.asarray(u, dtype=float)
    n = len(u)
    p1 = np.exp(u - u.max())
    p1 = p1 / p1.sum()
    g2, g3 = (float(g) for g in gammas)
    # p1^gamma, scaled by its maximum (the ratios are what count); p1 > 0 everywhere.
    a2 = np.exp(g2 * (np.log(p1) - np.log(p1).max()))
    a3 = np.exp(g3 * (np.log(p1) - np.log(p1).max()))
    eye = np.eye(n, dtype=bool)
    p2 = _normalise(np.where(eye, 0.0, a2[None, :]))
    taken = eye[:, None, :] | eye[None, :, :]  # k == i or k == j
    p3 = np.where(taken, 0.0, np.broadcast_to(a3, (n, n, n)))
    p3 = _normalise(np.where(eye[:, :, None], 0.0, p3))
    return p1, p2, p3


def _triples(u: np.ndarray, gammas) -> np.ndarray:
    p1, p2, p3 = ordering_stages(u, gammas=gammas)
    return p1[:, None, None] * p2[:, :, None] * p3


def _races(race_id) -> list[np.ndarray]:
    codes, uniques = pd.factorize(np.asarray(race_id))
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes, minlength=len(uniques)))[:-1]
    return np.split(order, bounds)


def top3_probabilities(u, race_id, *, gammas: Sequence[float] = (1.0, 1.0)) -> pd.DataFrame:
    """P(1st), P(top 2), P(top 3) of each row, in input order (module docstring)."""
    u = np.asarray(u, dtype=float)
    out = np.zeros((len(u), 3))
    for rows in _races(race_id):
        t = _triples(u[rows], gammas)
        first = t.sum(axis=(1, 2))
        second = t.sum(axis=(0, 2))
        third = t.sum(axis=(0, 1))
        if len(rows) < 3:  # no third place: the stages that exist
            p1, p2, _ = ordering_stages(u[rows], gammas=gammas)
            first, second, third = p1, p1 @ p2, np.zeros(len(rows))
        out[rows, 0] = first
        out[rows, 1] = first + second
        out[rows, 2] = first + second + third
    return pd.DataFrame(out, columns=["p_first", "p_top2", "p_top3"])


def pair_probabilities(u, race_id, *, gammas: Sequence[float] = (1.0, 1.0)) -> pd.DataFrame:
    """One row per unordered pair of a race's runners: race_id, i, j (input positions, i < j),
    P(both in the top 2), P(both in the top 3) (module docstring)."""
    u = np.asarray(u, dtype=float)
    labels = np.asarray(race_id)
    parts = []
    for rows in _races(race_id):
        rows = np.sort(rows)
        n = len(rows)
        if n < 2:
            continue
        p1, p2, _ = ordering_stages(u[rows], gammas=gammas)
        first_two = p1[:, None] * p2
        top2 = first_two + first_two.T
        if n >= 3:
            t = _triples(u[rows], gammas)
            a, b, c = t.sum(axis=2), t.sum(axis=1), t.sum(axis=0)
            top3 = a + a.T + b + b.T + c + c.T
        else:
            top3 = top2
        i, j = np.triu_indices(n, k=1)
        parts.append(
            pd.DataFrame(
                {
                    "race_id": labels[rows[i]],
                    "i": rows[i],
                    "j": rows[j],
                    "p_top2": top2[i, j],
                    "p_top3": top3[i, j],
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=["race_id", "i", "j", "p_top2", "p_top3"])
    return pd.concat(parts, ignore_index=True)
