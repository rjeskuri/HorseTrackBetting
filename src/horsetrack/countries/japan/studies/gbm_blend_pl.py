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
  gammas (1, 1) is the plain Plackett-Luce ordering of u. `top3_log_loss` scores an ordering on
  the races whose first three places are known.

The study, one frozen family (`FAMILY_ID`, `japan-gbm-blend-pl-v1`):

- `build_spec(anchor, previous)`: the pre-registered spec, plain JSON, on #1338's 13-concept
  store, decisions (BET primary, T-3), quarters (2021Q1-2026Q3, the first the burn-in of w and
  the gammas) and protocol: `MEMBERS` (the Win variants: the 13-concept ridge, with the debut
  interactions, the linear top-3 Plackett-Luce, #1338's depth3 and depth3_native_nan up to 600
  rounds, the LightGBM top-3 Plackett-Luce, the two blends) and `ORDERINGS`, each rule in `MODEL`
  and the texts below.
- `fit_job(job, train, test, ...)`: one fold of one `JOBS` entry.
- `score_study(frames, spec=, previous_spec=, registry=, git_sha=)`: refused (`SpecNotFrozen`)
  unless the registry holds `spec`, the anchor and #1338's family frozen under its hashes; per
  decision every member per quarter, the blends, the paired comparisons against the anchor and
  #1338's chosen member (Win: winner log loss; orderings: top-3 Plackett-Luce log loss), the
  frozen selection, every quarter's exports, one registry record per member and ordering x
  decision (failures included) and the money rows (`MONEY`).

The real run on the feature store is `studies.gbm_blend_pl_run`.
"""

from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.models import gbm_softmax as gbm
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.models.gbm_softmax import PL_STAGE_WEIGHTS, race_softmax
from horsetrack.countries.japan.studies import gbm_challenger as gc
from horsetrack.countries.japan.studies import gbm_challenger_wave3 as gw
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.training_span import _days, inner_folds

ALL = wr.ALL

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


def top3_log_loss(u, finish, race_id, *, gammas=(1.0, 1.0)) -> pd.Series:
    """Per race, -ln P(the first three in the order they finished) under the discounted-stage
    ordering of u (`ordering_stages`); gammas a pair, or one (gamma_2, gamma_3) per row. Only the
    races where places 1, 2 and 3 are each held by exactly one row, indexed by race label."""
    u, finish = np.asarray(u, dtype=float), np.asarray(finish, dtype=float)
    g = np.broadcast_to(np.asarray(gammas, dtype=float), (len(u), 2))
    codes, uniques = pd.factorize(np.asarray(race_id))
    n = len(uniques)
    log_p = np.log(race_softmax(u, codes))
    total = np.zeros(n)
    ok = np.ones(n, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for stage, gamma in ((1, np.ones(len(u))), (2, g[:, 0]), (3, g[:, 1])):
            target = finish == stage
            ok &= np.bincount(codes, weights=target.astype(float), minlength=n) == 1
            rows = np.flatnonzero(~(finish < stage))
            a = gamma * log_p
            top = np.full(n, -np.inf)
            np.maximum.at(top, codes[rows], a[rows])
            e = np.exp(a[rows] - top[codes[rows]])
            lse = top + np.log(np.bincount(codes[rows], weights=e, minlength=n))
            chosen = np.bincount(codes[target], weights=a[target], minlength=n)
            total += lse - chosen
    return pd.Series(total[ok], index=uniques[ok])


# =============================================================================================
# The study (one frozen family, `FAMILY_ID`)
# =============================================================================================
#
# Members (`MEMBERS`, the Win variants, simplest first) per decision, each fitted per quarter on
# the kept rows from model_start to embargo_days before it, scored paired against #1328's anchor
# and #1338's chosen member on winner log loss; the orderings (`ORDERINGS`) scored the same way on
# the top-3 Plackett-Luce log loss. The first quarter is the burn-in of the blend weight and the
# stage discounts: every comparison reads the later quarters, the exports cover all of them.

TICKET = 1307
FAMILY_ID = "japan-gbm-blend-pl-v1"
HYPOTHESIS_ID = "E1307"
ANCHOR = "anchor"
PREVIOUS = "previous"
ROUNDS_GRID = (0, 25, 50, 100, 200, 400, 600)
CONFIG = "depth3"
RIDGE, RIDGE_DEBUT, PL_LINEAR = "ridge13", "ridge13_debut", "pl_linear"
GBM, GBM_NAN, PL_GBM = "depth3", "depth3_native_nan", "pl_gbm_native_nan"
BLEND, BLEND_NAN = "blend_depth3", "blend_depth3_native_nan"
CHOSEN = "chosen"
DEBUT_FAMILY = "debut_x"
MEMBERS = (
    {"name": RIDGE, "kind": "ridge"},
    {"name": RIDGE_DEBUT, "kind": "ridge_debut"},
    {"name": PL_LINEAR, "kind": "ridge_pl"},
    {"name": GBM, "kind": "gbm", "config": CONFIG, "native_nan": False},
    {"name": GBM_NAN, "kind": "gbm", "config": CONFIG, "native_nan": True},
    {"name": PL_GBM, "kind": "gbm_pl", "config": CONFIG, "native_nan": True},
    {"name": BLEND, "kind": "blend", "ridge": RIDGE, "gbm": GBM},
    {"name": BLEND_NAN, "kind": "blend", "ridge": RIDGE, "gbm": GBM_NAN},
)
ORDERINGS = (
    {"name": "order_pl_gbm_native_nan", "source": PL_GBM, "stages": "plain"},
    {"name": "order_pl_linear", "source": PL_LINEAR, "stages": "plain"},
    {"name": "order_chosen_plain", "source": CHOSEN, "stages": "plain"},
    {"name": "order_chosen_discounted", "source": CHOSEN, "stages": "discounted"},
)
# One fold job fits these members together (pl_linear reuses ridge13's ridge pair).
JOBS = {
    RIDGE: (RIDGE, PL_LINEAR),
    RIDGE_DEBUT: (RIDGE_DEBUT,),
    GBM: (GBM,),
    GBM_NAN: (GBM_NAN,),
    PL_GBM: (PL_GBM,),
}
COPIED = (
    "decisions",
    "quarters",
    "embargo_days",
    "inner_splits",
    "families",
    "fills",
    "neutral",
    "late",
    "eligibility",
    "policy",
    "settlement",
    "stake",
    "payout_rate",
    "price_columns",
    "bootstrap",
    "odds_edges",
    "null_seeds",
    "primary_decision",
    "model_start",
)

MODEL = {
    RIDGE: "#1294's ridge conditional logit (win_return.fit_win_model, the anchor's pipeline: "
    "a ln q_d + c era ln q_d free, every family's columns at the decision's declared fill with "
    "flags, standardised, ridge and late ridge from the anchor's grids by pooled inner "
    "chronological CV) on the 13-concept store, refitted per fold",
    RIDGE_DEBUT: "ridge13 plus the debut_x family: is_debut x c and low_starts x c for c in "
    "debut.crossed (low_starts = not is_debut and career_starts <= debut.low_starts; is_debut "
    "and career_starts missing count as 0 and not low), c filled by its training-fold mean before "
    "crossing, the products entered as plain columns (no flag)",
    PL_LINEAR: "the 13-concept linear top-3 down-weighted Plackett-Luce comparator: ridge13's "
    "pipeline and the fold's ridge pair from ridge13, the likelihood -ln P_1 - w_2 ln P_2|1 - "
    "w_3 ln P_3|1,2 (pl_stage_weights) as a stacked conditional logit with race weights "
    "(1, w_2, w_3) at mean 1; its Win p is P_1",
    GBM: "#1338's depth3 member (gbm_challenger.fit_fold) with rounds_grid extended to 600",
    GBM_NAN: "#1338's depth3_native_nan member with rounds_grid extended to 600",
    PL_GBM: "LightGBM on the top-3 down-weighted Plackett-Luce objective "
    "(gbm_softmax.fit_gbm_plackett_luce, pl_stage_weights, analytic gradient, floored diagonal "
    "hessian), native NaN, config depth3, b the condlogit on ln q_d of the winners; rounds from "
    "rounds_grid by the pooled per-race objective over the inner chronological folds, ties to "
    "fewer, refitted at that count; its Win p is P_1",
    "blend": "u = b ln q_d + w f_ridge13 + (1 - w) f_gbm, f the components' out-of-fold "
    "race-centred margins; for quarter k, w in [0, 1] and then b are the conditional-logit "
    "maximum likelihood on the out-of-fold rows of the quarters before k only (fit_blend_weight); "
    "the burn-in quarter has none",
}
COMPARISON = (
    "Win: paired per-race winner log loss of each member against two references on the same kept "
    "races at each decision, the quarters after the burn-in: ANCHOR, #1328's exported "
    "out-of-fold p of the frozen anchor, and PREVIOUS, the out-of-fold p of the member #1338's "
    "frozen rule chose (read off its private comparison table, its export); gain = the "
    "reference's -(1/k) sum ln p over a race's k winners minus the member's, per quarter and "
    "overall, one-sided bounds at the bootstrap level with whole meetings resampled (D7); "
    "calibration by odds band, reporting only"
)
ORDER_COMPARISON = (
    "orderings: paired per-race top-3 Plackett-Luce log loss, -ln P(1st) - ln P(2nd | 1st) - "
    "ln P(3rd | 1st, 2nd) at the ordering's discounts, on the races where places 1, 2 and 3 are "
    "each held by exactly one kept row; the references' orderings are plain Plackett-Luce "
    "(gammas 1) of their p; same periods and bounds as Win. order_chosen_* read the u of the Win "
    "member the selection rule chose at the primary decision (the same member at every "
    "decision): plain, and with (gamma_2, gamma_3) for quarter k fitted on the out-of-fold rows "
    "of the quarters before k only (fit_stage_discounts)"
)
SELECTION = gc.SELECTION + " (the ANCHOR rows, Win members)"
MONEY = (
    "#1294's money protocol unchanged, at the primary decision over the quarters after the "
    "burn-in, for the chosen Win member (outcome-conditional, #1336) and for depth3_native_nan "
    "(pre-declared); a flat stake where p x O_board(d) >= 1, real dividends, the matched "
    "market-only bettor per null seed and cash"
)
EXPORT = (
    "per decision and quarter (the burn-in included where defined) under model_dir(decision)/"
    "<family>-<spec hash[:16]>/<quarter>/: every working Win member's model JSON and out-of-fold "
    "p, f, u (<member>-predictions.parquet); every ordering's per-runner u, P(1st), P(top 2), "
    "P(top 3) (<ordering>-top3.parquet), every pair's P(both in the top 2 / top 3) "
    "(<ordering>-pairs.parquet) and its stage parameters (<ordering>-stages.json)"
)


class SpecNotFrozen(gc.SpecNotFrozen):
    """The registry does not hold this spec frozen, or the anchor or #1338's family frozen under
    the spec's hashes."""


def build_spec(
    anchor: Mapping[str, Any], previous: Mapping[str, Any], *, rounds_grid=ROUNDS_GRID
) -> dict:
    """The pre-registered spec, plain JSON: #1338's store, decisions, quarters, folds and
    protocol keys (`COPIED`), the anchor's ridge grids, #1338's depth3 config, `MEMBERS`,
    `ORDERINGS` and the rules above. An anchor not of #1328's family, a previous spec not of
    #1338's or frozen against another anchor, or a crossed column outside the store is a
    ValueError."""
    if anchor.get("family_id") != wr.FAMILY_ID:
        raise ValueError(f"the anchor must be {wr.FAMILY_ID}, got {anchor.get('family_id')!r}")
    if previous.get("family_id") != gw.FAMILY_ID:
        raise ValueError(f"the previous family must be {gw.FAMILY_ID}")
    if previous["anchor"]["spec_hash"] != _spec_hash(dict(anchor)):
        raise ValueError("the previous family was frozen against another anchor spec")
    stored = {c for columns in previous["families"].values() for c in columns}
    absent = sorted({*DEBUT_CROSSED, "is_debut", "career_starts"} - stored)
    if absent:
        raise ValueError(f"the debut crossing reads columns outside the store: {absent}")
    members = [dict(m) for m in MEMBERS]
    spec = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "anchor": dict(previous["anchor"]),
        "previous": {
            "family_id": previous["family_id"],
            "spec_hash": _spec_hash(dict(previous)),
            "members": gc.member_names(previous),
        },
        **{key: previous[key] for key in COPIED},
        "ridge_grid": list(anchor["ridge_grid"]),
        "late_grid": list(anchor["late_grid"]),
        "configs": {CONFIG: dict(previous["configs"][CONFIG])},
        "rounds_grid": gc._grid(rounds_grid),
        "members": members,
        "orderings": [dict(o) for o in ORDERINGS],
        "burn_in": previous["quarters"][0],
        "pl_stage_weights": list(PL_STAGE_WEIGHTS),
        "debut": {
            "family": DEBUT_FAMILY,
            "low_starts": LOW_STARTS,
            "crossed": list(DEBUT_CROSSED),
        },
        "model": MODEL,
        "comparison": COMPARISON,
        "ordering_comparison": ORDER_COMPARISON,
        "selection": SELECTION,
        "wins": gc.WINS,
        "money": MONEY,
        "export": EXPORT,
        "variants": (len(MEMBERS) + len(ORDERINGS)) * len(previous["decisions"]) + 2,
    }
    return json.loads(json.dumps(spec))


def require_frozen(registry: Registry, spec: Mapping) -> None:
    if spec.get("family_id") != FAMILY_ID or registry.frozen_spec(FAMILY_ID) != spec:
        raise SpecNotFrozen(f"freeze {FAMILY_ID} with this spec before scoring")
    for key, family in (("anchor", wr.FAMILY_ID), ("previous", gw.FAMILY_ID)):
        named = spec[key]
        if named["family_id"] != family:
            raise SpecNotFrozen(f"the {key} must be {family}, the spec names {named['family_id']}")
        if registry.frozen_spec_hash(family) != named["spec_hash"]:
            raise SpecNotFrozen(f"{family} is not frozen with {named['spec_hash'][:16]}")


def previous_predictions(spec: Mapping, decision: str, previous_spec: Mapping) -> pd.DataFrame:
    """#1338's out-of-fold quarter, race_id, horse_id, p at `decision` of the member its frozen
    rule chose, read off its private comparison table (`comparison_path`) and its export."""
    named = spec["previous"]
    stem = f"{named['family_id']}-{named['spec_hash'][:16]}"
    table = pd.read_parquet(comparison_path(stem))
    chosen = gc.select(table[table["reference"] == gw.ANCHOR], previous_spec).member
    if chosen is None:
        raise ValueError(f"#1338's frozen rule chose no member in {stem}")
    root = gc.model_dir(decision) / stem
    parts = []
    for quarter in spec["quarters"]:
        path = root / quarter / f"{chosen}-predictions.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"#1338's {decision} export for {quarter} is missing: {path}")
        parts.append(
            pd.read_parquet(path, columns=["race_id", "horse_id", "p"]).assign(quarter=quarter)
        )
    out = pd.concat(parts, ignore_index=True)[["quarter", *gc.KEYS, "p"]]
    if out.duplicated(gc.KEYS).any():
        raise ValueError(f"#1338's {decision} export holds a runner twice")
    return out


def comparison_path(stem: str) -> Path:
    """#1338's private comparison table, under `<reports dir>/gbm-challenger/`."""
    return paths.reports_dir() / "gbm-challenger" / f"{stem}-comparison.parquet"


# ---------------------------------------------------------------------------------------------
# The fold fits
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Fit:
    """One member's fold: p, f, u on the test rows, its model state (JSON) and its fit facts."""

    p: np.ndarray
    f: np.ndarray
    u: np.ndarray
    state: dict
    info: dict


def _win_fit(fitted: wr.WinModel, test: pd.DataFrame, member: str, **extra) -> _Fit:
    pred = fitted.predict(test)
    state = fitted.state() | {"family_id": FAMILY_ID, "member": member, **extra}
    info = {"ridge": fitted.ridge, "late_ridge": fitted.late_ridge, "train_rows": fitted.train_rows}
    return _Fit(p=pred.p, f=pred.f, u=pred.u, state=state, info=info)


def _with_debut(
    train: pd.DataFrame, test: pd.DataFrame, spec: Mapping, decision: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """`train` and `test` with the debut_x columns (MODEL[RIDGE_DEBUT]) and the spec that adds
    them as a family at native_nan (they hold no NaN), plus the crossing's fill state."""
    crossed = list(spec["debut"]["crossed"])
    fill = ms.fit_fill(train, crossed, Fill.FOLD_MEAN)

    def crossing(frame: pd.DataFrame) -> pd.DataFrame:
        base = fill.transform(frame)[crossed]
        base["is_debut"] = frame["is_debut"].astype(float).fillna(0.0)
        base["career_starts"] = frame["career_starts"].astype(float)
        return debut_interactions(base, crossed=crossed)

    x_train, x_test = crossing(train), crossing(test)
    names = list(x_train.columns)
    family = spec["debut"]["family"]
    view = dict(spec) | {
        "families": {**spec["families"], family: names},
        "fills": {**spec["fills"], decision: {**spec["fills"][decision], family: "native_nan"}},
    }
    state = wr._fill_state(fill, family)
    return pd.concat([train, x_train], axis=1), pd.concat([test, x_test], axis=1), view, state


def _fit_pl_linear(
    train: pd.DataFrame, test: pd.DataFrame, ridge: wr.WinModel, spec: Mapping, decision: str
) -> wr.WinModel:
    """MODEL[PL_LINEAR] on `train`, at ridge13's ridge pair."""
    pipe = wr._pipeline(train, spec, decision, True)
    _, X = wr._design(pipe, train)
    finish = train["finish"].to_numpy(dtype=float)
    codes, _ = pd.factorize(train["race_id"].to_numpy())
    parts = []
    for stage, weight in zip((1, 2, 3), (1.0, *spec["pl_stage_weights"]), strict=True):
        rows = np.flatnonzero(~(finish < stage))
        parts.append((rows, codes[rows] * 3 + stage - 1, finish[rows] == stage, weight))
    rows = np.concatenate([p[0] for p in parts])
    fit = fit_conditional_logit(
        X[rows],
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
        ridge=wr._penalty(pipe, spec["late"], ridge.ridge or 0.0, ridge.late_ridge or 0.0),
        weights=np.concatenate([np.full(len(p[0]), p[3]) for p in parts]),
    )
    coef = np.asarray(fit.coef, dtype=float)
    shift = 1 + int(pipe.era)
    return dataclasses.replace(
        ridge,
        name=PL_LINEAR,
        fills=pipe.fills,
        names=pipe.names,
        center=pipe.center,
        scale=pipe.scale,
        a=float(coef[0]),
        era=float(coef[1]) if pipe.era else None,
        coef=tuple(float(c) for c in coef[shift:]),
        cv_loss={},
    )


def _pl_rounds(
    fit_rows: pd.DataFrame,
    names: Sequence[str],
    finish: np.ndarray,
    spec: Mapping,
    params: Mapping,
) -> tuple[int, dict[int, float]]:
    """The rounds of MODEL[PL_GBM]: the grid value with the lowest pooled per-race objective over
    the inner chronological folds of the training rows, ties to fewer."""
    grid = list(spec["rounds_grid"])
    weights = tuple(spec["pl_stage_weights"])
    totals = dict.fromkeys(grid, 0.0)
    races = 0
    for inner, valid in inner_folds(
        fit_rows["race_date"],
        n_splits=int(spec["inner_splits"]),
        embargo_days=int(spec["embargo_days"]),
    ):
        a, v = fit_rows.iloc[inner], fit_rows.iloc[valid]
        model = gbm.fit_gbm_plackett_luce(
            a[list(names)],
            a["race_id"].to_numpy(),
            finish[inner],
            np.log(a["q"].to_numpy(dtype=float)),
            num_boost_round=grid[-1],
            params=params,
            native_nan=True,
            stage_weights=weights,
        )
        ln_q = np.log(v["q"].to_numpy(dtype=float))
        race_id = v["race_id"].to_numpy()
        for r in grid:
            margin = model._margin(v[list(names)], ln_q, num_iteration=r)
            u = model._prediction(margin, race_id, ln_q).u
            totals[r] += gbm.pl_top3_loss(u, finish[valid], race_id, stage_weights=weights)
        races += int(pd.Series(finish[valid] == 1).groupby(race_id).any().sum())
    if races == 0:
        raise ValueError("the inner validation folds hold no race with a winner")
    cv_loss = {r: totals[r] / races for r in grid}
    return min(grid, key=lambda r: (cv_loss[r], r)), cv_loss


def _fit_pl_gbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    spec: Mapping,
    decision: str,
    train_end: date,
    builds,
    sources,
) -> _Fit:
    chosen = gc._member(spec, PL_GBM)
    params = dict(spec["configs"][chosen["config"]])
    states = gc._fill_states(train, spec, decision, True)
    fit_rows, names = gc._design(states, train)
    finish = train["finish"].to_numpy(dtype=float)
    rounds, cv_loss = _pl_rounds(fit_rows, names, finish, spec, params)
    fitted = gbm.fit_gbm_plackett_luce(
        fit_rows[list(names)],
        fit_rows["race_id"].to_numpy(),
        finish,
        np.log(fit_rows["q"].to_numpy(dtype=float)),
        num_boost_round=rounds,
        params=params,
        native_nan=True,
        stage_weights=tuple(spec["pl_stage_weights"]),
    )
    days = _days(train["race_date"])
    model = gc.ChallengerModel(
        member=PL_GBM,
        config=chosen["config"],
        params=params,
        decision=decision,
        fills=states,
        names=names,
        gbm=gc._detached(fitted),
        rounds=rounds,
        cv_loss=cv_loss,
        train_start=pd.Timestamp(days.min()).date(),
        train_end=train_end,
        last_train_day=pd.Timestamp(days.max()).date(),
        train_rows=len(train),
        train_races=int(train["race_id"].nunique()),
        sources=dict(builds),
        licensed=tuple(sources),
    )
    pred = model.predict(test)
    state = model.state() | {"family_id": FAMILY_ID, "model": MODEL[PL_GBM]}
    info = {"rounds": rounds, "cv_loss": cv_loss, "train_rows": len(train)}
    return _Fit(p=pred.p, f=pred.f, u=pred.u, state=state, info=info)


def fit_job(
    job: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    spec: Mapping,
    decision: str,
    train_end: date,
    builds: Mapping[str, str] | None = None,
    sources: Sequence[str] = (),
) -> dict[str, _Fit]:
    """One fold job (`JOBS`): its members' fits on `train`, predicted on `test` only."""
    builds = dict(builds or {})
    kwargs = {"spec": spec, "decision": decision, "train_end": train_end}
    if job in (RIDGE, RIDGE_DEBUT):
        extra: dict = {}
        tr, te, view = train, test, spec
        if job == RIDGE_DEBUT:
            tr, te, view, crossing = _with_debut(train, test, spec, decision)
            extra = {"debut_crossing": crossing, "model": MODEL[RIDGE_DEBUT]}
        ridge = wr.fit_win_model(
            tr,
            name=wr.MAIN_MODEL,
            sources=builds,
            licensed=tuple(sources),
            **(kwargs | {"spec": view}),
        )
        out = {job: _win_fit(ridge, te, job, **(extra or {"model": MODEL[RIDGE]}))}
        if job == RIDGE:
            linear = _fit_pl_linear(train, test, ridge, spec, decision)
            out[PL_LINEAR] = _win_fit(linear, test, PL_LINEAR, model=MODEL[PL_LINEAR])
        return out
    if job == PL_GBM:
        return {PL_GBM: _fit_pl_gbm(train, test, builds=builds, sources=sources, **kwargs)}
    fold = gc.fit_fold(train, test, member=job, sources=builds, licensed=sources, **kwargs)
    state = fold.model.state() | {"family_id": FAMILY_ID, "model": MODEL[job]}
    info = {"rounds": fold.rounds, "cv_loss": fold.cv_loss, "train_rows": fold.model.train_rows}
    return {job: _Fit(p=fold.p, f=fold.f, u=fold.u, state=state, info=info)}


# ---------------------------------------------------------------------------------------------
# Scoring one decision
# ---------------------------------------------------------------------------------------------


@dataclass
class _Scored:
    """One decision's rows (kept races of every quarter with one, `quarter` and `finish` beside
    #1294's frame columns), per working member its p, f, u aligned with them and its fold states,
    the failed members' errors, and the blends' (w, b) per quarter."""

    rows: pd.DataFrame
    pred: dict[str, dict[str, np.ndarray]]
    states: dict[str, dict[str, dict]]
    failed: dict[str, dict[str, str]]
    blend: list[dict] = field(default_factory=list)


def _blend(scored: _Scored, member: Mapping, quarters: Sequence[str], decision: str) -> None:
    """MODEL["blend"] for `member` on the quarters after the first (in place)."""
    rows = scored.rows
    ridge, gbm_ = scored.pred[member["ridge"]], scored.pred[member["gbm"]]
    label = rows["quarter"].to_numpy()
    race_id = rows["race_id"].to_numpy()
    won = rows["won"].to_numpy(dtype=bool)
    ln_q = np.log(wr.market_q(rows))
    oof = pd.DataFrame(
        {
            "quarter": label,
            "race_id": race_id,
            "won": won,
            "ln_q": ln_q,
            "f_ridge": ridge["f"],
            "f_gbm": gbm_["f"],
        }
    )
    p, f, u = (np.full(len(rows), np.nan) for _ in range(3))
    states = {}
    for quarter in quarters[1:]:
        w = fit_blend_weight(oof, quarter)
        offset = w * ridge["f"] + (1.0 - w) * gbm_["f"]
        before = label < quarter
        b = float(
            fit_conditional_logit(
                ln_q[before][:, None], race_id[before], won[before], offset=offset[before]
            ).coef[0]
        )
        mask = label == quarter
        margin = b * ln_q[mask] + offset[mask]
        codes, n = gbm._codes(race_id[mask])
        d = margin - ln_q[mask]
        f[mask] = d - (np.bincount(codes, weights=d, minlength=n) / np.bincount(codes))[codes]
        u[mask] = ln_q[mask] + f[mask]
        p[mask] = gbm._softmax(u[mask], codes, n)
        states[quarter] = {
            "member": member["name"],
            "family_id": FAMILY_ID,
            "model": MODEL["blend"],
            "decision": decision,
            "ridge": member["ridge"],
            "gbm": member["gbm"],
            "w": w,
            "b": b,
            "fitted_on": sorted({q for q in label[before]}),
        }
        scored.blend.append(
            {"member": member["name"], "decision": decision, "quarter": quarter, "w": w, "b": b}
        )
    scored.pred[member["name"]] = {"p": p, "f": f, "u": u}
    scored.states[member["name"]] = states


_FORK_CTX: dict[str, Any] = {}


def _fork_run_job(task: tuple[str, str]) -> tuple[str, str, dict | str, float]:
    quarter, job = task
    ctx = _FORK_CTX
    kept = ctx["kept"]
    day = ctx["day"]
    label = ctx["label"]
    first = ctx["first"]
    spec = ctx["spec"]
    decision = ctx["decision"]
    builds = ctx["builds"]
    sources = ctx["sources"]
    start = time.perf_counter()
    _, cutoff = wr._quarter_bounds(quarter, spec["embargo_days"])
    try:
        train = kept[(day <= np.datetime64(cutoff, "D")) & (day >= first)]
        if train.empty:
            raise ValueError(f"no training row from {first} to {cutoff}")
        got: dict | str = fit_job(
            job,
            train,
            kept[label == quarter],
            spec=spec,
            decision=decision,
            train_end=cutoff,
            builds=builds,
            sources=sources,
        )
    except gc.FIT_ERRORS as exc:
        got = f"{type(exc).__name__}: {exc}"
    seconds = time.perf_counter() - start
    state = "failed" if isinstance(got, str) else "fitted"
    print(f"{decision} {quarter} {job}: {state} ({seconds:.0f}s)", file=sys.stderr, flush=True)
    return quarter, job, got, seconds


def _score_decision(
    kept: pd.DataFrame,
    decision: str,
    *,
    spec: Mapping,
    builds: Mapping[str, str],
    sources: Sequence[str],
    failures: dict[str, str],
    fits: list[dict],
    say: Callable[[str], None],
    workers: int,
) -> _Scored:
    day = _days(kept["race_date"])
    label = wr._quarters(kept["race_date"])
    first = np.datetime64(spec["model_start"], "D")
    quarters = []
    for quarter in spec["quarters"]:
        if (label == quarter).any():
            quarters.append(quarter)
        else:
            failures[f"*:{decision}:{quarter}"] = "no kept race in the quarter"

    def run(quarter: str, job: str) -> tuple[str, str, dict | str, float]:
        start = time.perf_counter()
        _, cutoff = wr._quarter_bounds(quarter, spec["embargo_days"])
        try:
            train = kept[(day <= np.datetime64(cutoff, "D")) & (day >= first)]
            if train.empty:
                raise ValueError(f"no training row from {first} to {cutoff}")
            got: dict | str = fit_job(
                job,
                train,
                kept[label == quarter],
                spec=spec,
                decision=decision,
                train_end=cutoff,
                builds=builds,
                sources=sources,
            )
        except gc.FIT_ERRORS as exc:
            got = f"{type(exc).__name__}: {exc}"
        seconds = time.perf_counter() - start
        state = "failed" if isinstance(got, str) else "fitted"
        say(f"{decision} {quarter} {job}: {state} ({seconds:.0f}s)")
        return quarter, job, got, seconds

    jobs = [(q, j) for q in quarters for j in JOBS]
    if int(workers) > 1 and os.environ.get("HORSETRACK_MP_FORK") == "1" and sys.platform == "linux":
        _FORK_CTX.update(
            {
                "kept": kept,
                "day": day,
                "label": label,
                "first": first,
                "spec": spec,
                "decision": decision,
                "builds": builds,
                "sources": sources,
            }
        )
        try:
            mp_ctx = mp.get_context("fork")
            with mp_ctx.Pool(processes=int(workers), maxtasksperchild=1) as pool:
                ran = list(pool.imap_unordered(_fork_run_job, jobs))
        finally:
            _FORK_CTX.clear()
        results = {(q, j): (got, s) for q, j, got, s in ran}
    else:
        results = {(q, j): (got, s) for q, j, got, s in gc._run_jobs(jobs, run, workers)}
    rows = pd.concat(
        [kept.loc[label == q, [*wr.FRAME_COLUMNS, "finish"]].assign(quarter=q) for q in quarters],
        ignore_index=True,
    )
    scored = _Scored(rows=rows, pred={}, states={}, failed={})
    for job, members in JOBS.items():
        for member in members:
            errors = {q: got for q in quarters if isinstance(got := results[(q, job)][0], str)}
            if errors:
                scored.failed[member] = errors
                failures |= {f"{member}:{decision}:{q}": e for q, e in errors.items()}
                continue
            folds = [results[(q, job)][0][member] for q in quarters]
            scored.pred[member] = {k: np.concatenate([getattr(x, k) for x in folds]) for k in "pfu"}
            scored.states[member] = {q: x.state for q, x in zip(quarters, folds, strict=True)}
            for quarter, x in zip(quarters, folds, strict=True):
                fits.append(
                    {"member": member, "decision": decision, "quarter": quarter}
                    | {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in x.info.items()}
                    | {"seconds": round(results[(quarter, job)][1], 1)}
                )
    for member in spec["members"]:
        if member["kind"] != "blend":
            continue
        broken = [c for c in (member["ridge"], member["gbm"]) if c in scored.failed]
        if broken:
            scored.failed[member["name"]] = {"*": f"component failed: {broken}"}
            failures[f"{member['name']}:{decision}:*"] = f"component failed: {broken}"
            continue
        try:
            _blend(scored, member, quarters, decision)
        except gc.FIT_ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
            scored.failed[member["name"]] = {"*": error}
            failures[f"{member['name']}:{decision}:*"] = error
    return scored


# ---------------------------------------------------------------------------------------------
# Comparisons, orderings, exports
# ---------------------------------------------------------------------------------------------


def _paired(rows: pd.DataFrame, gain: pd.Series, spec: Mapping) -> pd.DataFrame:
    """Per period ("all", then each scored quarter): races, meetings, the mean per-race gain and
    its meeting-clustered bounds (`gbm_challenger.paired_log_loss` on a given gain)."""
    gain = gain.dropna()
    meeting = gc._per_race(rows, "meeting_id")
    quarter = gc._per_race(rows, "quarter").reindex(gain.index).to_numpy()
    boot = wr._boot(spec)
    out = []
    for period in (ALL, *spec["quarters"]):
        sub = gain if period == ALL else gain[quarter == period]
        row = {"period": period, "races": len(sub)}
        row["meetings"] = int(meeting.reindex(sub.index).nunique())
        if len(sub):
            iv = paired_bootstrap(sub, meeting, **boot)
            row |= {"gain": float(sub.mean()), "lo": iv.lo, "hi": iv.hi}
        else:
            row |= {"gain": np.nan, "lo": np.nan, "hi": np.nan}
        out.append(row)
    return pd.DataFrame(out, columns=["period", "races", "meetings", "gain", "lo", "hi"])


def _scored_view(spec: Mapping) -> dict:
    """The spec over the quarters after the burn-in: what every comparison and the money row
    read."""
    return dict(spec) | {"quarters": [q for q in spec["quarters"] if q != spec["burn_in"]]}


def _gammas(rows: pd.DataFrame, u: np.ndarray, stages: str) -> tuple[np.ndarray, dict]:
    """Per row (gamma_2, gamma_3): 1 for a plain ordering; for a discounted one, fitted per
    quarter on the earlier quarters' rows (NaN on the burn-in)."""
    label = rows["quarter"].to_numpy()
    out = np.ones((len(rows), 2))
    if stages == "plain":
        return out, {q: (1.0, 1.0) for q in pd.unique(label)}
    oof = pd.DataFrame(
        {"quarter": label, "race_id": rows["race_id"].to_numpy(), "finish": rows["finish"], "u": u}
    )
    fitted = {}
    for quarter in pd.unique(label):
        mask = label == quarter
        try:
            fitted[quarter] = fit_stage_discounts(oof, quarter)
        except ValueError:
            out[mask] = np.nan
            continue
        out[mask] = fitted[quarter]
    return out, fitted


def _export_quarter(
    folder: Path,
    rows: pd.DataFrame,
    *,
    member_pred: Mapping[str, Mapping[str, np.ndarray]],
    member_states: Mapping[str, dict],
    orderings: Mapping[str, tuple[np.ndarray, tuple[float, float], str]],
    sources: Sequence[str],
) -> list[dict]:
    """One quarter's files (EXPORT); `rows` the quarter's rows, the arrays aligned with them."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = {"race_id": rows["race_id"].to_numpy(), "horse_id": rows["horse_id"].to_numpy()}
    out = []
    for member, pred in member_pred.items():
        text = json.dumps(member_states[member], indent=1, sort_keys=True, allow_nan=False)
        path = write_report(folder / f"{member}.json", text + "\n", sources=tuple(sources))
        table = folder / f"{member}-predictions.parquet"
        pd.DataFrame({**keys, **{k: np.asarray(pred[k], dtype=float) for k in "pfu"}}).to_parquet(
            table, index=False
        )
        out.append({"name": member, "path": str(path), "predictions_path": str(table)})
    for name, (u, gammas, source) in orderings.items():
        runners = top3_probabilities(u, keys["race_id"], gammas=gammas)
        pd.DataFrame({**keys, "u": u, **{c: runners[c].to_numpy() for c in runners}}).to_parquet(
            folder / f"{name}-top3.parquet", index=False
        )
        pairs = pair_probabilities(u, keys["race_id"], gammas=gammas)
        i, j = pairs["i"].to_numpy(dtype=int), pairs["j"].to_numpy(dtype=int)
        pd.DataFrame(
            {
                "race_id": pairs["race_id"].to_numpy(),
                "horse_id_i": keys["horse_id"][i],
                "horse_id_j": keys["horse_id"][j],
                "p_top2": pairs["p_top2"].to_numpy(dtype=float),
                "p_top3": pairs["p_top3"].to_numpy(dtype=float),
            }
        ).to_parquet(folder / f"{name}-pairs.parquet", index=False)
        stages = {"ordering": name, "source": source, "gammas": [float(g) for g in gammas]}
        path = write_report(
            folder / f"{name}-stages.json",
            json.dumps(stages, indent=1, sort_keys=True) + "\n",
            sources=tuple(sources),
        )
        out.append(
            {
                "name": name,
                "path": str(path),
                "predictions_path": str(folder / f"{name}-top3.parquet"),
            }
        )
    return out


def _components(spec: Mapping) -> dict[str, str]:
    anchor = spec["anchor"]
    return {"model": "gbm_blend_pl", "anchor": f"{anchor['family_id']}:{anchor['model']}"}


def _record(
    spec: Mapping,
    name: str,
    decision: str,
    params: dict,
    *,
    git_sha: str,
    sources: Sequence[str],
    data_builds: Mapping[str, str] | None,
    metrics: tuple = (),
    status: str = "scored",
    notes: dict[str, str] | None = None,
) -> RunRecord:
    """One member or ordering x decision: the same identity whether scored or failed."""
    return RunRecord(
        hypothesis_id=spec["hypothesis_id"],
        family_id=spec["family_id"],
        variant=f"{name}:{decision}",
        ticket=int(spec["ticket"]),
        git_sha=git_sha,
        data_builds=dict(data_builds or {}),
        sources=tuple(sources),
        fold_scheme=wr.fold_scheme(_scored_view(spec)),
        components=_components(spec),
        params=params | {"decision": decision},
        metrics=metrics,
        status=status,
        notes=notes,
    )


def variant_params(spec: Mapping, name: str) -> dict:
    """A member's or an ordering's params (the record identity)."""
    for member in spec["members"]:
        if member["name"] == name:
            out = {"member": name, "kind": member["kind"]}
            if "config" in member:
                out |= {"lightgbm": dict(spec["configs"][member["config"]])}
                out |= {
                    "rounds_grid": list(spec["rounds_grid"]),
                    "native_nan": member["native_nan"],
                }
            if member["kind"] == "blend":
                out |= {"ridge": member["ridge"], "gbm": member["gbm"]}
            return out
    for ordering in spec["orderings"]:
        if ordering["name"] == name:
            return {"ordering": name, "source": ordering["source"], "stages": ordering["stages"]}
    raise ValueError(f"no member or ordering {name!r} in the spec")


def _metrics(table: pd.DataFrame, prefix: str) -> list[FoldMetric]:
    out = []
    for row in table.itertuples():
        fold = "development" if row.period == ALL else str(row.period)
        name = f"{prefix}_vs_{row.reference}"
        metric = gc._metric(fold, name, row.gain, row.lo, row.hi, row.races)
        if metric is not None:
            out.append(metric)
    return out


@dataclass(frozen=True, eq=False)
class BlendResult:
    comparison: pd.DataFrame
    calibration: pd.DataFrame
    fits: pd.DataFrame
    blend: pd.DataFrame
    gammas: pd.DataFrame
    artifacts: pd.DataFrame
    selection: gc.Selection
    money: dict[str, gc.MoneyRow]
    variant_count: int
    failures: dict[str, str] = field(default_factory=dict)


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: dict,
    previous_spec: Mapping,
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> BlendResult:
    """Score every member and ordering of the frozen `spec` on `frames` (one study frame per
    decision, with `finish`), export, and record each member and ordering x decision (failures
    included) and the money rows. Refused (`SpecNotFrozen`) unless the registry holds `spec`,
    the anchor and #1338's family (`previous_spec`) frozen under the spec's hashes."""
    require_frozen(registry, spec)
    if _spec_hash(dict(previous_spec)) != spec["previous"]["spec_hash"]:
        raise SpecNotFrozen("previous_spec is not the spec #1338 was frozen with")
    absent = [d for d in spec["decisions"] if d not in frames]
    if absent:
        raise ValueError(f"no study frame for the decisions {absent}")
    say = log or (lambda message: None)
    builds = dict(data_builds or {})
    sources = tuple(sources)
    view = _scored_view(spec)
    spec_hash = registry.frozen_spec_hash(FAMILY_ID) or ""
    references = {
        d: {
            ANCHOR: gc.anchor_predictions(spec, d),
            PREVIOUS: previous_predictions(spec, d, previous_spec),
        }
        for d in spec["decisions"]
    }
    failures: dict[str, str] = {}
    fits: list[dict] = []
    scored: dict[str, _Scored] = {}
    comparison, calibration = [], []
    for decision in spec["decisions"]:
        kept = gc._kept(frames[decision], spec, decision)
        if "finish" not in kept.columns:
            raise ValueError(f"the {decision} frame has no finish column")
        scored[decision] = got = _score_decision(
            kept,
            decision,
            spec=spec,
            builds=builds,
            sources=sources,
            failures=failures,
            fits=fits,
            say=say,
            workers=workers,
        )
        del kept
        mask = got.rows["quarter"].to_numpy() != spec["burn_in"]
        rows = got.rows[mask].reset_index(drop=True)
        for reference, table in references[decision].items():
            ref_p = gc._anchor_p(rows, table)
            base = {"member": reference, "decision": decision}
            calibration.append(
                gc.calibration_by_band(rows, ref_p, edges=spec["odds_edges"]).assign(**base)
            )
            ref_ll = wr.winner_log_loss(rows, ref_p)
            for member, pred in got.pred.items():
                gain = ref_ll - wr.winner_log_loss(rows, pred["p"][mask])
                comparison.append(
                    _paired(rows, gain, view).assign(
                        member=member, decision=decision, reference=reference, metric="win_ll"
                    )
                )
        for member, pred in got.pred.items():
            base = {"member": member, "decision": decision}
            calibration.append(
                gc.calibration_by_band(rows, pred["p"][mask], edges=spec["odds_edges"]).assign(
                    **base
                )
            )
        say(f"{decision}: {len(rows)} scored rows, {len(got.pred)} members scored")
    columns = [
        "member",
        "decision",
        "reference",
        "metric",
        "period",
        "races",
        "meetings",
        "gain",
        "lo",
        "hi",
    ]
    win = (
        pd.concat(comparison, ignore_index=True)[columns]
        if comparison
        else pd.DataFrame(columns=columns)
    )
    selection = gc.select(win[(win["reference"] == ANCHOR)], spec)
    say(f"chosen: {selection.member}")

    # the orderings and the exports
    order_rows, gamma_rows, artifacts = [], [], []
    for decision in spec["decisions"]:
        got = scored[decision]
        mask = got.rows["quarter"].to_numpy() != spec["burn_in"]
        rows = got.rows[mask].reset_index(drop=True)
        finish = rows["finish"].to_numpy(dtype=float)
        ordering_u: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
        for ordering in spec["orderings"]:
            source = selection.member if ordering["source"] == CHOSEN else ordering["source"]
            if source is None or source not in got.pred:
                failures[f"{ordering['name']}:{decision}"] = f"source {ordering['source']} has no p"
                continue
            u = got.pred[source]["u"]
            gammas, fitted = _gammas(got.rows, u, ordering["stages"])
            ordering_u[ordering["name"]] = (u, gammas, source)
            gamma_rows += [
                {
                    "ordering": ordering["name"],
                    "decision": decision,
                    "quarter": q,
                    "gamma_2": g[0],
                    "gamma_3": g[1],
                }
                for q, g in fitted.items()
            ]
            loss = top3_log_loss(u[mask], finish, rows["race_id"].to_numpy(), gammas=gammas[mask])
            for reference, table in references[decision].items():
                ref_u = np.log(gc._anchor_p(rows, table))
                gain = top3_log_loss(ref_u, finish, rows["race_id"].to_numpy()) - loss
                gain = gain.reindex(loss.index)
                order_rows.append(
                    _paired(rows, gain, view).assign(
                        member=ordering["name"],
                        decision=decision,
                        reference=reference,
                        metric="top3_ll",
                    )
                )
        root = gc.model_dir(decision) / f"{FAMILY_ID}-{spec_hash[:16]}"
        label = got.rows["quarter"].to_numpy()
        for quarter in pd.unique(label):
            m = label == quarter
            member_pred = {
                k: {c: v[c][m] for c in "pfu"}
                for k, v in got.pred.items()
                if quarter in got.states[k]
            }
            orderings = {
                name: (u[m], tuple(float(x) for x in gammas[m][0]), source)
                for name, (u, gammas, source) in ordering_u.items()
                if np.isfinite(gammas[m]).all()
            }
            files = _export_quarter(
                root / quarter,
                got.rows[m],
                member_pred=member_pred,
                member_states={k: got.states[k][quarter] for k in member_pred},
                orderings=orderings,
                sources=sources,
            )
            artifacts += [f | {"decision": decision, "quarter": quarter} for f in files]
        say(f"{decision}: exported {len(pd.unique(label))} quarters")
    comparison_table = (
        pd.concat([win, *order_rows], ignore_index=True)[columns] if order_rows else win
    )

    keep = {"git_sha": git_sha, "sources": sources, "data_builds": builds}
    records = []
    names = [m["name"] for m in spec["members"]] + [o["name"] for o in spec["orderings"]]
    for decision in spec["decisions"]:
        for name in names:
            params = variant_params(spec, name)
            notes = {"quarters": json.dumps(view["quarters"]), "burn_in": spec["burn_in"]}
            errors = scored[decision].failed.get(name) or (
                {"*": failures[f"{name}:{decision}"]} if f"{name}:{decision}" in failures else None
            )
            if errors is not None:
                notes["error"] = json.dumps(errors, sort_keys=True)
                records.append(
                    _record(spec, name, decision, params, status="failed", notes=notes, **keep)
                )
                continue
            mine = comparison_table[
                (comparison_table["member"] == name) & (comparison_table["decision"] == decision)
            ]
            prefix = "top3_ll_gain" if name in {o["name"] for o in spec["orderings"]} else "ll_gain"
            metrics = tuple(_metrics(mine, prefix))
            records.append(
                _record(spec, name, decision, params, metrics=metrics, notes=notes, **keep)
            )
    money: dict[str, gc.MoneyRow] = {}
    primary = scored[spec["primary_decision"]]
    mask = primary.rows["quarter"].to_numpy() != spec["burn_in"]
    rows = primary.rows[mask].reset_index(drop=True)
    for member, declared in ((GBM_NAN, True), (selection.member, False)):
        if member is None or member in money or member not in primary.pred:
            continue
        money[member] = gc.money_row(rows, primary.pred[member]["p"][mask], spec=view)
        record = gc.money_record(view, member, money[member], **keep)
        record = dataclasses.replace(
            record, components=_components(spec), outcome_conditional=not declared
        )
        records.append(record)
    registry.append_many(records)
    return BlendResult(
        comparison=comparison_table,
        calibration=pd.concat(calibration, ignore_index=True),
        fits=pd.DataFrame(fits),
        blend=pd.DataFrame([b for s in scored.values() for b in s.blend]),
        gammas=pd.DataFrame(gamma_rows),
        artifacts=pd.DataFrame(artifacts),
        selection=selection,
        money=money,
        variant_count=registry.family_size(FAMILY_ID),
        failures=failures,
    )
