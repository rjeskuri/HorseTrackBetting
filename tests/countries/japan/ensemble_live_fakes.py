"""The ensemble's live fit and its reference maths for #814's tests (test_ensemble_live.py and
test_shadow_feed.py's display-only test).

The live fit is the JSON `research.ensemble.fit_live` writes and `models.v0.loader` loads into
`EnsembleEntry.fit`: "fit_id", "members" (the stems), "provisional", "checkpoints" {"11": stack,
"6": stack} with each stack `_fit_dict`'s shape ("spec": `dataclasses.asdict(MetaSpec)`, "coef"
{term: value}, ...), and "member_fits" {stem: {"11": member, "6": member} | null}. fit_live writes
every member fit null today; #814 reads a member's live fit in this shape, mirroring the mining
harness's fold fit (`research.mining._fit_fold`: mean, std, beta, the era term's coefficient):

    {"features": [column, ...], "mean": [...], "std": [...], "beta": [...], "era": number}

`reference_p` is the tests' own reading of it, never the code under test's: on the runners of
`q_proj` (horse -> the projected Win chance, normalised here), with ln q = ln of q_proj
normalised and every live race day post-reform (era_pre_reform 0, D10 as amended):

- member m at checkpoint k: logp_m = log softmax over the runners of
  ln q + sum_j beta_j (x_j - mean_j) / std_j (the era term times 0);
- the stack at k (offset form, models.meta): u = ln q + sum_m coef[m] logp_m
  + sum_{m, z in segment_cols} coef["m:z"] logp_m z (z = 0 live) + coef["ln_q_final^2"] (ln q)^2
  when quadratic; p = softmax of u over the runners.

Every value is made up.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from horsetrack.countries.japan.models.meta import MetaSpec
from horsetrack.countries.japan.research.market_form import FEATURES as FORM_COLUMNS
from horsetrack.countries.japan.research.money_flow import FEATURE_COLUMNS as BOARD_COLUMNS

BOARD, FORM = "board_flow_v1", "form_ae_v1"
MEMBERS = (BOARD, FORM)
ERA = "era_pre_reform"
Q2 = "ln_q_final^2"
CHECKPOINTS = (11, 6)
# features each member's fit reads: finite on a race with a card and a moving board
BOARD_FEATURES = ("win_flow_stock_15", "win_slope_30", "win_shortenings")
FORM_FEATURES = ("jockey_ae_365", "trainer_ae_90", "weight_vs_standard_kg")
INPUT_COLUMNS = (*BOARD_COLUMNS, *FORM_COLUMNS)


def member_fit(features: Sequence[str], seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(features)
    return {
        "features": list(features),
        "mean": [float(v) for v in rng.normal(0.0, 0.3, n)],
        "std": [float(v) for v in rng.uniform(0.5, 2.0, n)],
        "beta": [float(v) for v in rng.normal(0.0, 0.6, n)],
        "era": float(rng.normal(0.0, 0.2)),  # times era_pre_reform: 0 on a live day
    }


def stack_fit(seed: int, *, quadratic: bool, era: bool) -> dict:
    """One checkpoint's stack in `_fit_dict`'s shape."""
    rng = np.random.default_rng(seed)
    spec = MetaSpec(
        list(MEMBERS),
        quadratic=quadratic,
        segment_cols=[ERA] if era else [],
        form="offset",
        ridge=1.0,
    )
    names = [name for name, _, _ in spec.terms()]
    coef = {}
    for name in names:
        if name in MEMBERS:
            coef[name] = float(rng.uniform(0.4, 1.4))
        elif name == Q2:
            coef[name] = float(rng.uniform(-0.15, 0.15))
        else:  # a member x era interaction: live days are post-reform
            coef[name] = float(rng.normal(0.0, 0.8))
    return {
        "spec": dataclasses.asdict(spec),
        "coef": coef,
        "se": dict.fromkeys(names, 0.1),
        "loglik": -1234.5,
        "n_races": 500,
        "train_from": "1987-01-04",
        "train_to": "2025-12-28",
    }


def live_fit(
    seed: int = 1,
    *,
    quadratic: bool = False,
    era: bool = True,
    member_fits: bool = True,
    fit_id: str = "abc123def456",
) -> dict:
    """A live fit file's JSON; `member_fits=False` is fit_live's output today (each member null)."""
    fits = None
    if member_fits:
        fits = {
            BOARD: {str(k): member_fit(BOARD_FEATURES, seed * 100 + k) for k in CHECKPOINTS},
            FORM: {str(k): member_fit(FORM_FEATURES, seed * 100 + 50 + k) for k in CHECKPOINTS},
        }
    return {
        "model": "ensemble_c4",
        "family_id": "japan-ensemble-c4-v1",
        "member": "stack_c4_v1",
        "members": list(MEMBERS),
        "input_groups": {BOARD: "board", FORM: "form"},
        "provisional": True,
        "ridge": 1.0,
        "quadratic": quadratic,
        "predict_price": "ln_q_proj",
        "checkpoints": {
            str(k): stack_fit(seed * 10 + k, quadratic=quadratic, era=era) for k in CHECKPOINTS
        },
        "member_fits": fits if fits is not None else dict.fromkeys(MEMBERS),
        "fit_id": fit_id,
    }


def synthetic_inputs(horses: Sequence[int], checkpoint: int, seed: int) -> pd.DataFrame:
    """A member-inputs frame: horse_no, checkpoint and every board and form column, made up."""
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(
        {
            "horse_no": np.asarray(list(horses), dtype="int64"),
            "checkpoint": np.full(len(horses), int(checkpoint), dtype="int64"),
        }
    )
    values = {c: rng.normal(0.0, 1.0, len(horses)) for c in INPUT_COLUMNS}
    return pd.concat([out, pd.DataFrame(values)], axis=1)


def _log_softmax(u: np.ndarray) -> np.ndarray:
    top = u.max()
    return u - top - np.log(np.exp(u - top).sum())


def reference_p(inputs: pd.DataFrame, fit: dict, q_proj: Mapping[int, float]) -> dict[int, float]:
    """The ensemble's P(win) over the runners of `q_proj` (module docstring)."""
    k = str(int(inputs["checkpoint"].iloc[0]))
    horses = sorted(int(h) for h in q_proj)
    rows = inputs.set_index("horse_no").loc[horses]
    q = np.array([float(q_proj[h]) for h in horses])
    ln_q = np.log(q / q.sum())
    logp = {}
    for member, by_checkpoint in fit["member_fits"].items():
        m = by_checkpoint[k]
        x = rows[list(m["features"])].to_numpy(dtype=float)
        z = (x - np.asarray(m["mean"])) / np.asarray(m["std"])
        logp[member] = _log_softmax(ln_q + z @ np.asarray(m["beta"]))
    stack = fit["checkpoints"][k]
    spec, coef = stack["spec"], stack["coef"]
    era_now = 0.0
    u = ln_q.copy()
    for member in spec["members"]:
        u = u + coef[member] * logp[member]
        for col in spec["segment_cols"]:
            u = u + coef[f"{member}:{col}"] * logp[member] * era_now
    if spec["quadratic"]:
        u = u + coef[Q2] * ln_q**2
    p = np.exp(_log_softmax(u))
    return dict(zip(horses, p.tolist(), strict=True))
