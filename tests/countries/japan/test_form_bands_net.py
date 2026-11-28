"""#474: form's band weight net of group intercepts and a group-split ln p_cal (#218 follow-up).

Module under test: `horsetrack.countries.japan.studies.form_bands_net` (new; #218's
`studies.form_bands` and its frozen builders stay untouched). Contract pinned here:

Constants
- `TICKET == 474`; `BOOTSTRAP_SEED == form_bands.BOOTSTRAP_SEED` (218, #218's seed).
- `FAMILY_ID` (str): not one of #218's ids and not starting with "japan-form-bands-t2-win".
- `VARIANTS == ("CB", "FB", "ZB", "CR", "FR", "ZR")`; `CONTROL == {"FB": "CB", "ZB": "CB",
  "FR": "CR", "ZR": "CR"}`. A variant splits by one group set: B the five T-2 odds bands
  (groups "band1".."band5"), R the four favourite-rank groups ("rank1".."rank4"), as
  `form_bands.assign_groups` assigns them. C is the control, Fx the control plus b_g on ln h, Zx
  the control plus b_g on ln h centred within race and group:

      control  u_i = sum_g 1[i in g] (c_g + a_g ln p_cal_i)
      F        u_i = control + sum_g 1[i in g] b_g ln h_i
      Z        u_i = control + sum_g 1[i in g] b_g (ln h_i - mean of ln h over i's race and group)

  P(i wins) = softmax of u within the race; unpenalised conditional-logit MLE
  (`models.condlogit.fit_conditional_logit`). Only differences of the c_g are identified (every
  runner is in exactly one group); the normalisation is the coder's, the tests read differences.

The fit and the score
- `fit_net(rows, variant) -> NetFit`: rows with race_id, won, p_cal, h, band, rank_group. `NetFit`
  has `c`, `a` (dict: every group of the variant's set -> float), `b` (the same keys for F and Z,
  `{}` for a control) and `n_races` (int), and can be built as
  `NetFit(c=..., a=..., b=..., n_races=...)` (any further field has a default). A group with no
  runner in `rows` is a ValueError.
- `score_races(rows, variant, fit) -> pd.DataFrame`: as `form_bands.score_races` (rows plus
  meeting_id and scratched; scratched rows removed, p_cal renormalised over the starters, h not
  renormalised, the centring of ln h over the race's starters in the group; D6 log loss, a dead
  heat at 1/k): race_id, meeting_id, ll_v0, ll_variant, gain = ll_v0 - ll_variant.
- `walk_forward_net(rows, folds, variant)`: as `form_bands.walk_forward_meld` (fold k fitted on
  the starters of folds < k up to folds[k].train_end, scores fold k; unpriced and void races
  dropped and counted): `.per_race` (score_races' columns plus fold) and `.fits` (fold -> NetFit).

The spec
- `build_spec(n_boot, data=None) -> dict`, deterministic, `family_id == FAMILY_ID`, `variants` a
  dict keyed by VARIANTS, `control_of == CONTROL`, `inference.family.rules` the four F/Z variants
  (the controls are its references), and #218's v3 `bands`, `rank_groups`, `walk_forward`,
  `inputs`, `inference.per_variant` and family `tests`, `fwe`, `bootstrap`, `n_boot`, `seed`;
  `data` as passed.

The run
- `run_family(rows, folds, *, registry, out_dir, n_boot) -> dict`: rows as
  `form_bands.run_family`'s (no group columns). Refuses holdout-day rows and an in-repo out_dir
  before anything is written; freezes `build_spec(n_boot, None)` under FAMILY_ID before any append;
  one record per variant (a variant that cannot be fitted is a `failed` record), sources with
  `jravan`, `params["leaderboard"]["kind"] == "member"`; each scored record has the development
  metric `delta_ll_vs_v0` (value the mean gain, lo the one-sided 95% bound) and each scored F/Z
  record also `delta_ll_vs_control` (the gain over its control on their common races, lo its
  one-sided 95% bound), D7's meeting bootstrap with BOOTSTRAP_SEED. SPA and StepM (5% FWE) over the
  F/Z variants against their controls. The report goes through `write_report` under out_dir.
  The result holds family_id, spec_hash, report_path, records_appended, variants (name ->
  {status; when scored gain, lower, ci95, n_races, n_meetings; for F/Z also gain_vs_control,
  lower_vs_control, ci95_vs_control}), spa ({pvalue, n_rules}) and stepm ({superior}).

Rulings assumed here (reversible implementation choices):
- Ruling: ln h is centred over the race's starters in the group (a scratched row is out of the
  race's softmax, so out of its group's mean); a lone runner in its group centres to 0.
- Ruling: the family test benchmarks each F/Z variant against its own control (the per-race loss
  difference), not against v0.

Data: synthetic and in memory; expected values from the stated formulas,
`models.condlogit.fit_conditional_logit` on columns built here and
`core.eval.bootstrap.paired_bootstrap`, never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import FoldScheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.leaderboard import rows_from_registry
from horsetrack.core.eval.registry import FamilyAlreadyFrozen, Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_withheld
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.studies import form_bands as fb
from horsetrack.countries.japan.studies import form_bands_net as fbn

VARIANTS = ("CB", "FB", "ZB", "CR", "FR", "ZR")
CONTROL = {"FB": "CB", "ZB": "CB", "FR": "CR", "ZR": "CR"}
FORM = tuple(CONTROL)
SET_OF = {v: "band" if v[1] == "B" else "rank" for v in VARIANTS}
FORM_OF = {v: {"C": None, "F": "raw", "Z": "centred"}[v[0]] for v in VARIANTS}
GROUPS = {"band": [f"band{j}" for j in range(1, 6)], "rank": [f"rank{j}" for j in range(1, 5)]}
COLUMN = {"band": "band", "rank": "rank_group"}
BAND_EDGES = (3.0, 7.0, 15.0, 50.0)
# two-month folds: each fit holds enough longshot winners for every group's intercept
BIMONTHLY = FoldScheme(
    unit="month", test_length=2, step=2, min_train=0, window="expanding", embargo_days=7,
    anchor_month=1,
)  # fmt: skip
N_BOOT = 200
COEF_TOL = 1e-5


# ---------------------------------------------------------------- references (first principles)


def ref_band(odds: float) -> int:
    return 1 + sum(odds >= edge for edge in BAND_EDGES)


def ref_rank_group(rank: int) -> int:
    return 1 if rank == 1 else 2 if rank <= 3 else 3 if rank <= 6 else 4


def ref_ranks(odds) -> list[int]:
    return [1 + sum(other < mine for other in odds) for mine in odds]


def membership(rows: pd.DataFrame, kind: str) -> dict[str, np.ndarray]:
    values = rows[COLUMN[kind]].to_numpy()
    return {g: values == j for j, g in enumerate(GROUPS[kind], start=1)}


def centred_ln_h(rows: pd.DataFrame, kind: str) -> np.ndarray:
    ln_h = pd.Series(np.log(rows["h"].to_numpy(dtype=float)))
    keys = [rows["race_id"].to_numpy(), rows[COLUMN[kind]].to_numpy()]
    return (ln_h - ln_h.groupby(keys).transform("mean")).to_numpy()


def form_values(rows: pd.DataFrame, variant: str) -> np.ndarray | None:
    form = FORM_OF[variant]
    if form is None:
        return None
    if form == "raw":
        return np.log(rows["h"].to_numpy(dtype=float))
    return centred_ln_h(rows, SET_OF[variant])


def ref_fit(rows: pd.DataFrame, variant: str) -> dict:
    """The reference fit: group intercepts with the first group as reference (c = 0 there), a
    slope on ln p_cal per group and, for F/Z, a form coefficient per group."""
    kind = SET_OF[variant]
    groups = GROUPS[kind]
    inside = membership(rows, kind)
    ln_p = np.log(rows["p_cal"].to_numpy(dtype=float))
    cols = [inside[g].astype(float) for g in groups[1:]]
    cols += [np.where(inside[g], ln_p, 0.0) for g in groups]
    form = form_values(rows, variant)
    if form is not None:
        cols += [np.where(inside[g], form, 0.0) for g in groups]
    fit = fit_conditional_logit(
        np.column_stack(cols), rows["race_id"].to_numpy(), rows["won"].to_numpy(dtype=bool)
    )
    coef, se = list(fit.coef), list(fit.se)
    n = len(groups)
    out = {
        "c": {groups[0]: 0.0, **dict(zip(groups[1:], coef[: n - 1], strict=True))},
        "a": dict(zip(groups, coef[n - 1 : 2 * n - 1], strict=True)),
        "b": dict(zip(groups, coef[2 * n - 1 :], strict=True)) if form is not None else {},
        "se_c": {groups[0]: 0.0, **dict(zip(groups[1:], se[: n - 1], strict=True))},
        "se_a": dict(zip(groups, se[n - 1 : 2 * n - 1], strict=True)),
        "se_b": dict(zip(groups, se[2 * n - 1 :], strict=True)) if form is not None else {},
    }
    return out


def ref_utility(rows: pd.DataFrame, variant: str, coef: dict) -> np.ndarray:
    """u over `rows` (already the starters), p_cal renormalised within race."""
    kind = SET_OF[variant]
    race = rows["race_id"].to_numpy()
    p_cal = rows["p_cal"].to_numpy(dtype=float)
    p_cal = p_cal / pd.Series(p_cal).groupby(race).transform("sum").to_numpy()
    form = form_values(rows, variant)
    u = np.zeros(len(rows))
    for g, inside in membership(rows, kind).items():
        term = coef["c"][g] + coef["a"][g] * np.log(p_cal)
        if form is not None:
            term = term + coef["b"][g] * form
        u = np.where(inside, term, u)
    return u


def ref_scores(rows: pd.DataFrame, variant: str, coef: dict) -> pd.DataFrame:
    rows = rows[~rows["scratched"].astype(bool)].reset_index(drop=True)
    race = rows["race_id"].to_numpy()
    p_cal = rows["p_cal"].to_numpy(dtype=float)
    p_cal = p_cal / pd.Series(p_cal).groupby(race).transform("sum").to_numpy()
    e = np.exp(ref_utility(rows, variant, coef))
    p = e / pd.Series(e).groupby(race).transform("sum").to_numpy()
    won = rows["won"].to_numpy(dtype=bool)
    frame = pd.DataFrame(
        {
            "race_id": race[won],
            "meeting_id": rows["meeting_id"].to_numpy()[won],
            "ll_v0": -np.log(p_cal[won]),
            "ll_variant": -np.log(p[won]),
        }
    )
    out = frame.groupby(["race_id", "meeting_id"], as_index=False, sort=True).mean()
    return out.assign(gain=out["ll_v0"] - out["ll_variant"])


def ref_train(rows: pd.DataFrame, folds, k: int) -> pd.DataFrame:
    dates = pd.to_datetime(rows["race_date"])
    return rows[(rows["fold"] < k) & (dates <= pd.Timestamp(folds[k].train_end))]


def ref_walk_forward(rows: pd.DataFrame, folds, variant: str) -> pd.DataFrame:
    parts = []
    for k in sorted(int(f) for f in rows["fold"].unique()):
        train = ref_train(rows, folds, k)
        if train.empty:
            continue
        parts.append(ref_scores(rows[rows["fold"] == k], variant, ref_fit(train, variant)))
    return pd.concat(parts, ignore_index=True).sort_values("race_id").reset_index(drop=True)


def identified(fit) -> dict:
    """The identified quantities of a fit: c minus its first group's c, a and b."""
    c = dict(fit.c if hasattr(fit, "c") else fit["c"])
    a = dict(fit.a if hasattr(fit, "a") else fit["a"])
    b = dict(fit.b if hasattr(fit, "b") else fit["b"])
    first = sorted(c)[0]
    return {"c": {g: v - c[first] for g, v in c.items()}, "a": a, "b": b}


def assert_same_fit(got, want: dict, tol: float = COEF_TOL) -> None:
    g, w = identified(got), identified(want)
    for part in ("c", "a", "b"):
        assert set(g[part]) == set(w[part]), part
        for name, value in w[part].items():
            assert g[part][name] == pytest.approx(value, abs=tol), (part, name)


# ---------------------------------------------------------------- synthetic races


def synthetic_races(
    seed: int,
    *,
    weeks: int = 17,
    meetings: int = 3,
    races: int = 10,
    kind: str = "band",
    c: dict[int, float] | None = None,
    a: dict[int, float] | None = None,
    b: dict[int, float] | None = None,
    bz: dict[int, float] | None = None,
    max_odds: float = 999.9,
    start: date = date(2025, 1, 1),
) -> pd.DataFrame:
    """Races whose winners are drawn from p ∝ exp(c_g + a_g ln p_cal + b_g ln h + bz_g centred
    ln h) by the runner's group g of set `kind`, the groups read from a T-2 board that is a noisy
    copy of the market. Unset entries: c 0, a 1, b 0, bz 0."""
    rng = np.random.default_rng(seed)
    c, a, b, bz = c or {}, a or {}, b or {}, bz or {}
    out = []
    for week in range(weeks):
        day = start + timedelta(weeks=week)
        for m in range(meetings):
            meeting = f"{day.isoformat()}:V{m}"
            for r in range(races):
                n = int(rng.integers(8, 15))
                s = rng.normal(0.0, 1.3, n)
                p_cal = np.exp(s) / np.exp(s).sum()
                s_t2 = s + rng.normal(0.0, 0.15, n)
                p_t2 = np.exp(s_t2) / np.exp(s_t2).sum()
                odds = np.clip(np.round(0.8 / p_t2, 1), 1.0, max_odds)
                s_h = 0.6 * s + rng.normal(0.0, 0.8, n)
                h = np.exp(s_h) / np.exp(s_h).sum()
                bands = np.array([ref_band(o) for o in odds])
                groups = np.array([ref_rank_group(k) for k in ref_ranks(list(odds))])
                g = bands if kind == "band" else groups
                ln_h = np.log(h)
                means = {j: ln_h[g == j].mean() for j in set(g.tolist())}
                z = ln_h - np.array([means[j] for j in g])
                u = np.array(
                    [
                        c.get(j, 0.0)
                        + a.get(j, 1.0) * math.log(p_cal[i])
                        + b.get(j, 0.0) * ln_h[i]
                        + bz.get(j, 0.0) * z[i]
                        for i, j in enumerate(g.tolist())
                    ]
                )
                p = np.exp(u - u.max())
                winner = rng.choice(n, p=p / p.sum())
                for i in range(n):
                    out.append(
                        {
                            "race_id": f"{meeting}:{r + 1:02d}",
                            "meeting_id": meeting,
                            "race_date": day,
                            "horse_no": i + 1,
                            "won": i == winner,
                            "scratched": False,
                            "p_cal": float(p_cal[i]),
                            "h": float(h[i]),
                            "win_odds_t2": float(odds[i]),
                            "band": int(bands[i]),
                            "rank_group": int(groups[i]),
                        }
                    )
    return pd.DataFrame(out)


def with_folds(rows: pd.DataFrame, scheme: FoldScheme = BIMONTHLY):
    folds = walk_forward(rows["race_date"].tolist(), scheme=scheme)
    fold = np.full(len(rows), -1)
    for k, f in enumerate(folds):
        fold[f.test_idx] = k
    assert (fold >= 0).all()
    return rows.assign(fold=fold), folds


# Planted group effects: an intercept and a market slope per group that differ from v0's
BAND_C = {1: 0.0, 2: 0.5, 3: -0.3, 4: 0.4, 5: 0.2}
BAND_A = {1: 1.8, 2: 0.9, 3: 1.1, 4: 0.5, 5: 1.0}
RANK_C = {1: 0.0, 2: -0.6, 3: 0.5, 4: 1.0}
RANK_A = {1: 0.4, 2: 1.6, 3: 0.7, 4: 1.2}
BAND_B = {1: -0.4, 2: 0.0, 3: 0.3, 4: 0.0, 5: 0.0}  # on ln h
RANK_BZ = {1: 0.9, 2: 0.0, 3: 0.0, 4: -0.5}  # on ln h centred within race and group


@pytest.fixture(scope="module")
def big_band_control():
    """6000 races, band set: planted c_g and a_g only (the control is the true model)."""
    return synthetic_races(4, weeks=100, races=20, kind="band", c=BAND_C, a=BAND_A)


@pytest.fixture(scope="module")
def big_band():
    """6000 races, band set: planted c_g and a_g, form b_g on ln h in two bands."""
    return synthetic_races(5, weeks=100, races=20, kind="band", c=BAND_C, a=BAND_A, b=BAND_B)


@pytest.fixture(scope="module")
def big_rank_control():
    """6000 races, rank set: planted c_g and a_g only."""
    return synthetic_races(8, weeks=100, races=20, kind="rank", c=RANK_C, a=RANK_A)


@pytest.fixture(scope="module")
def big_rank():
    """6000 races, rank set: planted c_g and a_g, form b_g on centred ln h in two rank groups."""
    return synthetic_races(6, weeks=100, races=20, kind="rank", c=RANK_C, a=RANK_A, bz=RANK_BZ)


@pytest.fixture(scope="module")
def big_intercepts_only():
    """6000 races, band set: group intercepts only, form has no effect (the confound)."""
    return synthetic_races(7, weeks=100, races=20, kind="band", c={1: 0.0, 2: 0.6, 3: 0.6,
                                                                  4: -0.5, 5: -0.8})  # fmt: skip


def within(value: float, plant: float, se: float, k: float = 4.0) -> bool:
    return abs(value - plant) <= k * se


# ---------------------------------------------------------------- 1. constants and variants


def test_constants_name_a_new_family_with_218s_seed():
    assert fbn.TICKET == 474
    assert fbn.BOOTSTRAP_SEED == fb.BOOTSTRAP_SEED == 218
    assert tuple(fbn.VARIANTS) == VARIANTS
    assert dict(fbn.CONTROL) == CONTROL
    assert isinstance(fbn.FAMILY_ID, str) and fbn.FAMILY_ID.strip()
    assert fbn.FAMILY_ID not in {fb.FAMILY_ID_V1, fb.FAMILY_ID_V2, fb.FAMILY_ID}
    assert not fbn.FAMILY_ID.startswith("japan-form-bands-t2-win")


# ---------------------------------------------------------------- 2. the group-split design


RECOVERY = [
    # variant, frame, planted c, planted a, planted b (None for a control)
    ("CB", "big_band_control", BAND_C, BAND_A, None),
    ("FB", "big_band", BAND_C, BAND_A, BAND_B),
    ("CR", "big_rank_control", RANK_C, RANK_A, None),
    ("ZR", "big_rank", RANK_C, RANK_A, RANK_BZ),
]


@pytest.mark.parametrize(("variant", "fixture"), [(v, f) for v, f, *_ in RECOVERY])
def test_the_net_fit_is_the_group_split_conditional_logit(variant, fixture, request):
    rows = request.getfixturevalue(fixture)
    fit = fbn.fit_net(rows, variant)
    want = ref_fit(rows, variant)
    assert_same_fit(fit, want)
    groups = set(GROUPS[SET_OF[variant]])
    assert set(fit.c) == set(fit.a) == groups
    assert set(fit.b) == (set() if FORM_OF[variant] is None else groups)
    assert fit.n_races == rows["race_id"].nunique()


@pytest.mark.parametrize(("variant", "fixture", "plant_c", "plant_a", "plant_b"), RECOVERY)
def test_the_group_split_design_recovers_planted_group_intercepts_and_slopes(
    variant, fixture, plant_c, plant_a, plant_b, request
):
    """The ticket's named test: planted c_g (as differences from group 1) and a_g on ln p_cal,
    and for F/Z the planted b_g, each within four standard errors of the fit."""
    rows = request.getfixturevalue(fixture)
    names = GROUPS[SET_OF[variant]]
    fit = identified(fbn.fit_net(rows, variant))
    se = ref_fit(rows, variant)
    for j, g in enumerate(names, start=1):
        assert within(fit["c"][g], plant_c[j] - plant_c[1], max(se["se_c"][g], 1e-9)), ("c", g)
        assert within(fit["a"][g], plant_a[j], se["se_a"][g]), ("a", g)
        if plant_b is not None:
            assert within(fit["b"][g], plant_b[j], se["se_b"][g]), ("b", g)
    # the plant is visible: v0's single slope (a_g = 1 everywhere) is rejected in two groups
    off_v0 = [g for g in names if abs(fit["a"][g] - 1.0) > 4 * se["se_a"][g]]
    assert len(off_v0) >= 2, fit["a"]
    if plant_b is not None:  # and a planted form coefficient is told apart from 0
        planted = [names[j - 1] for j, value in plant_b.items() if value != 0.0]
        assert any(abs(fit["b"][g]) > 4 * se["se_b"][g] for g in planted), fit["b"]


def test_with_intercepts_only_form_nets_to_zero_but_218s_masked_b_does_not(big_intercepts_only):
    """Form has no effect; the bands differ only by an intercept. #218's BA puts the intercept
    on its masked ln h (b_g far from 0); the net design's b_g stay near 0."""
    rows = big_intercepts_only
    net = fbn.fit_net(rows, "FB")
    se = ref_fit(rows, "FB")["se_b"]
    for g in GROUPS["band"]:
        assert within(net.b[g], 0.0, se[g]), g
    masked = fb.fit_meld(rows, "BA")
    far = [g for g in GROUPS["band"] if abs(masked.b[g]) > 4 * masked.se[g]]
    assert len(far) >= 2, masked.b


def test_a_group_with_no_runner_cannot_be_fitted():
    rows = synthetic_races(3, weeks=8, max_odds=45.0)  # no runner in band 5
    with pytest.raises(ValueError):
        fbn.fit_net(rows, "FB")
    with pytest.raises(ValueError):
        fbn.fit_net(rows, "CB")
    fit = fbn.fit_net(rows, "CR")  # the rank set has every group
    assert set(fit.a) == set(GROUPS["rank"])


# ---------------------------------------------------------------- 3. scoring


def test_score_races_by_hand_centred_form_dead_heat_and_scratched_runner():
    rows = pd.DataFrame(
        {
            "race_id": ["S"] * 4 + ["D"] * 3,
            "meeting_id": ["M1"] * 4 + ["M2"] * 3,
            "won": [False, True, False, False, True, True, False],
            "scratched": [False, False, False, True, False, False, False],
            "p_cal": [0.40, 0.30, 0.10, 0.20, 0.5, 0.3, 0.2],
            "h": [0.30, 0.40, 0.20, 0.10, 0.2, 0.5, 0.3],
            "band": [2, 2, 4, 2, 1, 2, 2],
            "rank_group": [1, 2, 3, 2, 1, 2, 3],
        }
    )
    c = {"band1": 0.1, "band2": 0.4, "band3": 0.0, "band4": -0.2, "band5": 0.0}
    a = {"band1": 1.2, "band2": 0.9, "band3": 1.0, "band4": 0.7, "band5": 1.0}
    b = {"band1": 0.3, "band2": -0.5, "band3": 0.0, "band4": 0.8, "band5": 0.0}
    fit = fbn.NetFit(c=c, a=a, b=b, n_races=0)
    got = fbn.score_races(rows, "ZB", fit).set_index("race_id")
    ctrl = fbn.score_races(rows, "CB", fbn.NetFit(c=c, a=a, b={}, n_races=0)).set_index("race_id")

    # race S: the scratched band-2 runner leaves the race and its group's mean
    p_cal = np.array([0.4, 0.3, 0.1]) / 0.8
    mean2 = (math.log(0.3) + math.log(0.4)) / 2
    z = np.array([math.log(0.3) - mean2, math.log(0.4) - mean2, 0.0])  # band 4 alone: 0
    base = np.array([0.4 + 0.9 * math.log(p_cal[0]), 0.4 + 0.9 * math.log(p_cal[1]),
                     -0.2 + 0.7 * math.log(p_cal[2])])  # fmt: skip
    u = base + np.array([-0.5, -0.5, 0.8]) * z
    p = np.exp(u) / np.exp(u).sum()
    pc = np.exp(base) / np.exp(base).sum()
    assert got.loc["S", "ll_v0"] == pytest.approx(-math.log(0.3 / 0.8))
    assert got.loc["S", "ll_variant"] == pytest.approx(-math.log(p[1]))
    assert ctrl.loc["S", "ll_variant"] == pytest.approx(-math.log(pc[1]))
    # race D: a dead heat between runners 1 and 2, each at weight 1/2
    mean2 = (math.log(0.5) + math.log(0.3)) / 2
    z = np.array([0.0, math.log(0.5) - mean2, math.log(0.3) - mean2])
    base = np.array([0.1 + 1.2 * math.log(0.5), 0.4 + 0.9 * math.log(0.3),
                     0.4 + 0.9 * math.log(0.2)])  # fmt: skip
    u = base + np.array([0.3, -0.5, -0.5]) * z
    p = np.exp(u) / np.exp(u).sum()
    assert got.loc["D", "ll_v0"] == pytest.approx(-(math.log(0.5) + math.log(0.3)) / 2)
    assert got.loc["D", "ll_variant"] == pytest.approx(-(math.log(p[0]) + math.log(p[1])) / 2)
    for rid in ("S", "D"):
        assert got.loc[rid, "gain"] == pytest.approx(
            got.loc[rid, "ll_v0"] - got.loc[rid, "ll_variant"]
        )
    assert got.loc["D", "meeting_id"] == "M2"


# ---------------------------------------------------------------- 4. walk-forward


@pytest.fixture(scope="module")
def folded():
    return with_folds(synthetic_races(21, weeks=35, races=12, c=BAND_C, a=BAND_A, b={1: -0.4}))


@pytest.mark.parametrize("variant", ["FB", "ZR", "CB"])
def test_each_fold_is_fitted_on_earlier_folds_only_and_scored_with_its_fit(folded, variant):
    rows, folds = folded
    assert len(folds) == 4
    run = fbn.walk_forward_net(rows, folds, variant)
    assert sorted(run.fits) == [1, 2, 3]
    for k in (1, 2, 3):
        assert_same_fit(run.fits[k], ref_fit(ref_train(rows, folds, k), variant))
    want = ref_walk_forward(rows, folds, variant).set_index("race_id")
    got = run.per_race.set_index("race_id").sort_index()
    assert list(got.index) == list(want.index)
    assert set(got["fold"]) == {1, 2, 3}
    np.testing.assert_allclose(got["ll_v0"], want["ll_v0"], rtol=1e-9)
    np.testing.assert_allclose(got["ll_variant"], want["ll_variant"], rtol=1e-6)
    np.testing.assert_allclose(got["gain"], got["ll_v0"] - got["ll_variant"], atol=1e-12)


# ---------------------------------------------------------------- 5. the spec


def test_the_spec_is_deterministic_and_keeps_218s_data_folds_scoring_and_inference():
    spec = fbn.build_spec(N_BOOT)
    again = fbn.build_spec(N_BOOT)
    assert json.dumps(spec, sort_keys=True) == json.dumps(again, sort_keys=True)
    assert spec["family_id"] == fbn.FAMILY_ID
    assert spec["ticket"] == 474
    assert set(spec["variants"]) == set(VARIANTS)
    assert spec["control_of"] == CONTROL
    v3 = fb.build_spec_v3(N_BOOT)
    for key in ("bands", "rank_groups", "walk_forward", "inputs"):
        assert spec[key] == v3[key], key
    assert spec["inference"]["per_variant"] == v3["inference"]["per_variant"]
    family, v3_family = spec["inference"]["family"], v3["inference"]["family"]
    for key in ("tests", "fwe", "bootstrap", "n_boot", "seed"):
        assert family[key] == v3_family[key], key
    assert sorted(family["rules"]) == sorted(FORM)
    assert "jravan" in spec["sources"]
    # n_boot and data enter the spec (a different run is a different spec)
    assert fbn.build_spec(N_BOOT + 1)["inference"]["per_variant"]["n_boot"] == N_BOOT + 1
    assert fbn.build_spec(N_BOOT, {"rows": "x"})["data"] == {"rows": "x"}


# ---------------------------------------------------------------- 6. the run and its governance


def run_rows(seed: int, **kwargs) -> tuple[pd.DataFrame, list]:
    rows, folds = with_folds(synthetic_races(seed, **kwargs))
    return rows.drop(columns=["band", "rank_group"]), folds


def reference_rows(seed: int, **kwargs) -> pd.DataFrame:
    return with_folds(synthetic_races(seed, **kwargs))[0]


def tmp_registry(base: Path) -> Registry:
    return Registry(base / "registry" / "japan.jsonl", holdout_log=base / "holdout_log.jsonl")


def registry_lines(registry: Registry) -> list[dict]:
    return [json.loads(line) for line in registry.path.read_text().splitlines()]


def run(base: Path, rows, folds) -> tuple[dict, Registry]:
    registry = tmp_registry(base)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(base / "data"))
        result = fbn.run_family(rows, folds, registry=registry, out_dir=base / "out",
                                n_boot=N_BOOT)  # fmt: skip
    return result, registry


# group effects only, no form effect: the controls gain over v0, form gains nothing over them
NOISE = dict(seed=2, weeks=35, races=12, kind="band", c=BAND_C, a=BAND_A)
# the same group effects plus form in band 1
PLANTED = dict(seed=1, weeks=35, races=12, kind="band", c=BAND_C, a=BAND_A, b={1: -1.2, 2: -0.8})


def _rows(params: dict):
    params = dict(params)
    return params.pop("seed"), params


@pytest.fixture(scope="module")
def noise_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("noise")
    seed, kw = _rows(NOISE)
    rows, folds = run_rows(seed, **kw)
    result, registry = run(base, rows, folds)
    return result, registry, rows, folds, base


@pytest.fixture(scope="module")
def planted_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("planted")
    seed, kw = _rows(PLANTED)
    rows, folds = run_rows(seed, **kw)
    result, registry = run(base, rows, folds)
    return result, registry


def dev_metric(record, name: str):
    hits = [m for m in record.metrics if m.fold == "development" and m.metric == name]
    assert len(hits) == 1, (record.variant, name, [m.metric for m in record.metrics])
    return hits[0]


def test_the_run_freezes_the_spec_first_and_records_every_variant(noise_run):
    result, registry, _, _, base = noise_run
    lines = registry_lines(registry)
    assert lines[0]["kind"] == "freeze" and lines[0]["family_id"] == fbn.FAMILY_ID
    assert [line["kind"] for line in lines[1:]] == ["run"] * len(VARIANTS)
    spec = fbn.build_spec(N_BOOT, None)
    want = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert registry.frozen_spec_hash(fbn.FAMILY_ID) == want == result["spec_hash"]
    assert result["family_id"] == fbn.FAMILY_ID
    assert result["records_appended"] == len(VARIANTS)
    records = registry.records(fbn.FAMILY_ID)
    assert sorted(r.variant for r in records) == sorted(VARIANTS)
    assert registry.family_size(fbn.FAMILY_ID) == len(VARIANTS)
    for r in records:
        assert r.ticket == 474
        assert "jravan" in r.sources and is_withheld(r.sources)
        assert r.status == "scored"
    for earlier in (fb.FAMILY_ID_V1, fb.FAMILY_ID_V2, fb.FAMILY_ID):
        assert registry.frozen_spec_hash(earlier) is None and registry.records(earlier) == []
    report = Path(result["report_path"])
    assert report.is_file() and report.resolve().parent == (base / "out").resolve()
    assert all(v in report.read_text() for v in VARIANTS)


def test_each_record_holds_its_gain_over_v0_and_over_its_control_with_one_sided_bounds(noise_run):
    result, registry, _, folds, _ = noise_run
    seed, kw = _rows(NOISE)
    groups = reference_rows(seed, **kw)
    per = {v: ref_walk_forward(groups, folds, v) for v in ("CB", "FB", "CR", "ZR")}
    records = {r.variant: r for r in registry.records(fbn.FAMILY_ID)}

    def boot(frame: pd.DataFrame, level: float):
        return paired_bootstrap(
            frame.set_index("race_id")["gain"], frame.set_index("race_id")["meeting_id"],
            n_boot=N_BOOT, level=level, seed=218,
        )  # fmt: skip

    for variant in ("CB", "FB", "CR", "ZR"):
        got = result["variants"][variant]
        want = per[variant]
        assert got["status"] == "scored"
        assert got["gain"] == pytest.approx(want["gain"].mean(), abs=1e-6), variant
        assert got["n_races"] == len(want)
        assert got["n_meetings"] == want["meeting_id"].nunique()
        assert got["lower"] == pytest.approx(boot(want, 0.95).lo, abs=1e-6), variant
        m = dev_metric(records[variant], "delta_ll_vs_v0")
        assert m.value == pytest.approx(got["gain"], abs=1e-9)
        assert m.lo == pytest.approx(got["lower"], abs=1e-9)
    for variant in ("FB", "ZR"):
        control = per[CONTROL[variant]].set_index("race_id")
        mine = per[variant].set_index("race_id")
        common = sorted(set(control.index) & set(mine.index))
        vs = pd.DataFrame(
            {
                "race_id": common,
                "meeting_id": mine.loc[common, "meeting_id"].to_numpy(),
                "gain": (
                    control.loc[common, "ll_variant"] - mine.loc[common, "ll_variant"]
                ).to_numpy(),
            }
        )
        got = result["variants"][variant]
        assert got["gain_vs_control"] == pytest.approx(vs["gain"].mean(), abs=1e-6), variant
        assert got["lower_vs_control"] == pytest.approx(boot(vs, 0.95).lo, abs=1e-6), variant
        two = boot(vs, 0.975)
        assert tuple(got["ci95_vs_control"]) == pytest.approx((two.lo, two.hi), abs=1e-6)
        m = dev_metric(records[variant], "delta_ll_vs_control")
        assert m.value == pytest.approx(got["gain_vs_control"], abs=1e-9)
        assert m.lo == pytest.approx(got["lower_vs_control"], abs=1e-9)
    for control in ("CB", "CR"):  # a control has no gain over itself
        assert not [m for m in records[control].metrics if m.metric == "delta_ll_vs_control"]


def test_group_effects_alone_are_credited_to_the_control_not_to_form(noise_run):
    result = noise_run[0]
    variants = result["variants"]
    # the planted band intercepts and slopes: the band control beats v0
    assert variants["CB"]["lower"] > 0
    # form adds nothing once the group effects are held: no F/Z variant clears its control
    for variant in FORM:
        assert variants[variant]["lower_vs_control"] < 0, variant
    assert result["spa"]["n_rules"] == len(FORM)
    assert 0.0 <= result["spa"]["pvalue"] <= 1.0
    assert result["stepm"]["superior"] == []


def test_a_planted_form_effect_is_found_net_of_the_controls(planted_run):
    result = planted_run[0]
    variants = result["variants"]
    assert variants["FB"]["lower_vs_control"] > 0
    assert result["spa"]["pvalue"] < 0.05
    assert result["spa"]["n_rules"] == len(FORM)
    superior = set(result["stepm"]["superior"])
    assert "FB" in superior
    assert superior <= set(FORM)  # the controls are references, not rules


def test_the_records_are_leaderboard_member_rows(noise_run):
    registry = noise_run[1]
    rows = [r for r in rows_from_registry(registry) if r.family_id == fbn.FAMILY_ID]
    assert {r.option_id.split("/", 1)[1].split("[")[0] for r in rows} == set(VARIANTS)
    assert all(r.kind == "member" for r in rows)
    assert all(r.licensed for r in rows)
    assert all(r.variants_searched == len(VARIANTS) for r in rows)


def test_a_variant_that_cannot_be_fitted_is_a_failed_record(tmp_path):
    rows, folds = run_rows(3, weeks=35, races=12, max_odds=45.0)  # no runner in band 5
    result, registry = run(tmp_path, rows, folds)
    records = {r.variant: r for r in registry.records(fbn.FAMILY_ID)}
    assert set(records) == set(VARIANTS)
    for variant in ("CB", "FB", "ZB"):
        assert records[variant].status == "failed", variant
        assert result["variants"][variant]["status"] == "failed", variant
    for variant in ("CR", "FR", "ZR"):
        assert records[variant].status == "scored", variant
    assert result["spa"]["n_rules"] == 2


def test_a_family_frozen_with_another_spec_refuses_the_run(tmp_path):
    rows, folds = run_rows(2, weeks=10)
    registry = tmp_registry(tmp_path)
    registry.freeze_family(fbn.FAMILY_ID, {"not": "this pre-registration"})
    with pytest.raises(FamilyAlreadyFrozen):
        fbn.run_family(rows, folds, registry=registry, out_dir=tmp_path / "out", n_boot=N_BOOT)
    assert registry.records(fbn.FAMILY_ID) == []
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_a_report_inside_the_repository_is_refused(tmp_path):
    rows, folds = run_rows(2, weeks=10)
    inside = env.repo_root() / "docs" / "experiments" / "t474-must-not-exist"
    assert not inside.exists()
    registry = tmp_registry(tmp_path)
    with pytest.raises((LicensedOutputInRepo, paths.DataDirInsideRepo)):
        fbn.run_family(rows, folds, registry=registry, out_dir=inside, n_boot=N_BOOT)
    assert not inside.exists()
    assert registry.records() == []


def test_rows_on_a_holdout_day_are_refused_before_anything_is_written(tmp_path):
    rows, folds = run_rows(2, weeks=10)
    day = date(2026, 11, 28)
    while not is_holdout_day("japan", day):
        day += timedelta(days=1)
    last = rows["race_id"].iloc[-1]
    rows.loc[rows["race_id"] == last, "race_date"] = day
    registry = tmp_registry(tmp_path)
    with pytest.raises(ValueError):
        fbn.run_family(rows, folds, registry=registry, out_dir=tmp_path / "out", n_boot=N_BOOT)
    assert registry.records() == []
    assert registry.frozen_spec_hash(fbn.FAMILY_ID) is None
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())
