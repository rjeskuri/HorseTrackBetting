"""The pure helpers of #1307's study: the one-weight margin blend, the discounted-stage ordering,
the debut/low-starts interactions and the top-3 finishing-order export (ticket #1307, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.gbm_blend_pl`, a new module). Quarter
labels are #1294's ("2021Q1", ...), ordered as strings; "earlier" means a label sorting before.

- `fit_blend_weight(oof, quarter) -> float`: the w in [0, 1] of u = b ln q + w f_ridge +
  (1 - w) f_gbm for `quarter`, chosen by winner log loss on the out-of-fold rows of quarters
  before `quarter` only (inner chronological folds; how b is set is the implementation's).
  `oof` columns: quarter, race_id, won (bool), ln_q, f_ridge, f_gbm. No earlier rows: ValueError.
- `fit_stage_discounts(oof, quarter) -> tuple[float, float]`: (gamma_2, gamma_3), the maximum
  likelihood discounts of P(2nd = j | 1st) ∝ p_j^gamma_2 and P(3rd = k | 1st, 2nd) ∝ p_k^gamma_3
  over the remaining runners, p = the within-race softmax of u, fitted on the rows of quarters
  before `quarter` only. `oof` columns: quarter, race_id, finish (1, 2, 3, ...; NaN unknown), u.
  No earlier rows: ValueError.
- `LOW_STARTS` (int >= 1), `DEBUT_CROSSED` (the precocity, workout and pedigree columns crossed)
  and `debut_interactions(frame, *, crossed=DEBUT_CROSSED) -> DataFrame` on frame's index with
  exactly the columns f"is_debut_x_{c}" = is_debut * c and f"low_starts_x_{c}" = low * c for c in
  `crossed`, low = 1 when is_debut == 0 and career_starts <= LOW_STARTS, else 0.
- `ordering_stages(u, *, gammas=(1.0, 1.0)) -> (p1, p2, p3)` for one race of n runners: p1 (n,)
  the softmax of u; p2 (n, n), p2[i, j] = P(2nd = j | 1st = i) ∝ p1_j^gamma_2 over j != i (0 on
  the diagonal); p3 (n, n, n), p3[i, j, k] = P(3rd = k | i, j) ∝ p1_k^gamma_3 over k not in {i, j}
  (0 elsewhere). gammas (1, 1) is the plain Plackett-Luce ordering of the scores u (the GBM PL
  model's u).
- `top3_probabilities(u, race_id, *, gammas=(1.0, 1.0)) -> DataFrame`: one row per input row, in
  input order, columns p_first, p_top2, p_top3 (P(runner finishes 1st / in the first 2 / 3)).
- `pair_probabilities(u, race_id, *, gammas=(1.0, 1.0)) -> DataFrame`: one row per unordered pair
  of runners of a race, columns race_id, i, j (positions of the two rows in the input, i < j),
  p_top2, p_top3 (P(i and j both in the first 2 / both in the first 3)).

References are the generating process of each synthetic case and `finish_orders.triples` (the
enumerated discounted Harville model); never the code under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import numpy as np
import pandas as pd
import pytest
from finish_orders import triples

from horsetrack.countries.japan.studies import missing_values_wave2 as w2
from horsetrack.countries.japan.studies.gbm_blend_pl import (
    DEBUT_CROSSED,
    LOW_STARTS,
    debut_interactions,
    fit_blend_weight,
    fit_stage_discounts,
    ordering_stages,
    pair_probabilities,
    top3_probabilities,
)

QUARTERS = ("2021Q1", "2021Q2", "2021Q3", "2021Q4")


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


# ---------------------------------------------------------------------------------------------
# The blend weight w: earlier out-of-fold rows only
# ---------------------------------------------------------------------------------------------


def blend_oof(seed, *, ridge_noise, gbm_noise, ridge_signal=1.0, gbm_signal=1.0, races=400):
    """Per quarter `races` races; the winner drawn from softmax(ln q + s); f_ridge =
    ridge_signal * s + noise, f_gbm = gbm_signal * s + noise."""
    rng = np.random.default_rng(seed)
    frames = []
    for quarter in QUARTERS:
        for r in range(races):
            k = int(rng.integers(6, 11))
            ln_q = np.log(softmax(rng.normal(0.0, 1.0, size=k)))
            s = rng.normal(0.0, 1.0, size=k)
            won = np.zeros(k, dtype=bool)
            won[rng.choice(k, p=softmax(ln_q + s))] = True
            frames.append(
                pd.DataFrame(
                    {
                        "quarter": quarter,
                        "race_id": f"{quarter}-R{r}",
                        "won": won,
                        "ln_q": ln_q,
                        "f_ridge": ridge_signal * s + rng.normal(0.0, ridge_noise, size=k),
                        "f_gbm": gbm_signal * s + rng.normal(0.0, gbm_noise, size=k),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def ridge_carries_it():
    return blend_oof(21, ridge_noise=0.1, gbm_noise=1.0, gbm_signal=0.0)


@pytest.mark.parametrize(
    ("kwargs", "low", "high"),
    [
        ({"ridge_noise": 0.1, "gbm_noise": 1.0, "gbm_signal": 0.0}, 0.8, 1.0),  # ridge only
        ({"ridge_noise": 1.0, "gbm_noise": 0.1, "ridge_signal": 0.0}, 0.0, 0.2),  # GBM only
        ({"ridge_noise": 1.0, "gbm_noise": 1.0}, 0.2, 0.8),  # equal: a real mix
    ],
)
def test_blend_weight_follows_the_component_that_carries_the_signal(kwargs, low, high):
    w = fit_blend_weight(blend_oof(22, **kwargs), "2021Q3")
    assert 0.0 <= w <= 1.0
    assert low <= w <= high


def test_blend_weight_ignores_the_quarter_and_later_rows():
    oof = ridge_carries_it()
    w = fit_blend_weight(oof, "2021Q3")
    later = oof["quarter"] >= "2021Q3"
    swapped = oof.copy()
    swapped.loc[later, ["f_ridge", "f_gbm"]] = oof.loc[later, ["f_gbm", "f_ridge"]].to_numpy()
    assert fit_blend_weight(swapped, "2021Q3") == pytest.approx(w, abs=1e-12)
    assert fit_blend_weight(oof[~later], "2021Q3") == pytest.approx(w, abs=1e-12)
    # the earlier rows do move it: the same swap on them hands the weight to the other margin
    earlier = ~later
    flipped = oof.copy()
    flipped.loc[earlier, ["f_ridge", "f_gbm"]] = oof.loc[earlier, ["f_gbm", "f_ridge"]].to_numpy()
    assert w >= 0.8
    assert fit_blend_weight(flipped, "2021Q3") <= 0.2


def test_blend_weight_of_each_quarter_reads_only_its_own_past():
    """Quarter 2's weight reads quarter 1 only: flipping quarter 2's rows moves quarter 4's weight
    (it reads quarters 1-3) but not quarter 2's."""
    oof = ridge_carries_it()
    q2 = oof["quarter"] == "2021Q2"
    flipped = oof.copy()
    flipped.loc[q2, ["f_ridge", "f_gbm"]] = oof.loc[q2, ["f_gbm", "f_ridge"]].to_numpy()
    assert fit_blend_weight(flipped, "2021Q2") == pytest.approx(
        fit_blend_weight(oof, "2021Q2"), abs=1e-12
    )
    assert abs(fit_blend_weight(flipped, "2021Q4") - fit_blend_weight(oof, "2021Q4")) >= 0.1


def test_blend_weight_needs_an_earlier_quarter():
    with pytest.raises(ValueError):
        fit_blend_weight(ridge_carries_it(), "2021Q1")


# ---------------------------------------------------------------------------------------------
# The stage discounts (gamma_2, gamma_3): earlier out-of-fold rows only
# ---------------------------------------------------------------------------------------------


def ordered_oof(seed, gammas_by_quarter, races=500):
    """Per quarter `races` races: u ~ N(0, 1.2); the winner drawn from p = softmax(u), 2nd from
    p^gamma_2 and 3rd from p^gamma_3 over the rest; the others finish 4, 5, ... at random."""
    rng = np.random.default_rng(seed)
    frames = []
    for quarter, (g2, g3) in zip(QUARTERS, gammas_by_quarter, strict=True):
        for r in range(races):
            k = int(rng.integers(7, 15))
            u = rng.normal(0.0, 1.2, size=k)
            p = softmax(u)
            finish = np.zeros(k)
            rest = list(range(k))
            for stage, gamma in ((1, 1.0), (2, g2), (3, g3)):
                w = p[rest] ** gamma
                pick = rest[rng.choice(len(rest), p=w / w.sum())]
                finish[pick] = stage
                rest.remove(pick)
            finish[rng.permutation(rest)] = np.arange(4, k + 1)
            frames.append(
                pd.DataFrame(
                    {"quarter": quarter, "race_id": f"{quarter}-R{r}", "finish": finish, "u": u}
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_stage_discounts_recover_the_generating_ones():
    oof = ordered_oof(31, [(0.8, 0.6)] * 4)
    g2, g3 = fit_stage_discounts(oof, "2021Q3")
    assert g2 == pytest.approx(0.8, abs=0.15)
    assert g3 == pytest.approx(0.6, abs=0.15)


def test_stage_discounts_ignore_the_quarter_and_later_rows():
    base = ordered_oof(32, [(0.8, 0.6), (0.8, 0.6), (0.8, 0.6), (0.8, 0.6)])
    later_changed = ordered_oof(32, [(0.8, 0.6), (0.8, 0.6), (1.6, 1.4), (1.6, 1.4)])
    got = fit_stage_discounts(base, "2021Q3")
    assert fit_stage_discounts(later_changed, "2021Q3") == pytest.approx(got, abs=1e-12)
    assert fit_stage_discounts(base[base["quarter"] < "2021Q3"], "2021Q3") == pytest.approx(
        got, abs=1e-12
    )
    # the earlier rows do move them
    earlier_changed = ordered_oof(32, [(1.6, 1.4), (1.6, 1.4), (0.8, 0.6), (0.8, 0.6)])
    g2, g3 = fit_stage_discounts(earlier_changed, "2021Q3")
    assert g2 == pytest.approx(1.6, abs=0.25)
    assert g3 == pytest.approx(1.4, abs=0.25)


def test_stage_discounts_use_only_the_first_three_places():
    """Shuffling who finished 4th and below leaves the discounts as they are."""
    oof = ordered_oof(33, [(0.8, 0.6)] * 4, races=300)
    rng = np.random.default_rng(0)
    shuffled = oof.copy()
    for _, rows in shuffled.groupby("race_id").groups.items():
        rows = np.asarray(rows)
        tail = rows[shuffled.loc[rows, "finish"].to_numpy() > 3]
        shuffled.loc[tail, "finish"] = rng.permutation(shuffled.loc[tail, "finish"].to_numpy())
    unknown = oof.copy()
    unknown.loc[unknown["finish"] > 3, "finish"] = np.nan
    got = fit_stage_discounts(oof, "2021Q4")
    assert fit_stage_discounts(shuffled, "2021Q4") == pytest.approx(got, rel=1e-9)
    assert fit_stage_discounts(unknown, "2021Q4") == pytest.approx(got, rel=1e-9)


def test_stage_discounts_need_an_earlier_quarter():
    with pytest.raises(ValueError):
        fit_stage_discounts(ordered_oof(34, [(1.0, 1.0)] * 4, races=20), "2021Q1")


# ---------------------------------------------------------------------------------------------
# Debut and low-starts interactions
# ---------------------------------------------------------------------------------------------

PRECOCITY = ("sire_debut_ae", "sire_first3_ae")


def test_the_crossed_columns_are_precocity_workout_and_pedigree():
    crossed = set(DEBUT_CROSSED)
    assert set(PRECOCITY) <= crossed
    assert crossed & set(w2.FAMILIES["workouts"])
    assert crossed & (set(w2.FAMILIES["pedigree"]) - set(PRECOCITY))
    assert not crossed & {"is_debut", "career_starts"}
    assert isinstance(LOW_STARTS, int) and LOW_STARTS >= 1


def debut_frame(seed, n_races=12, crossed=DEBUT_CROSSED):
    """Races mixing debutants, low-starts runners and experienced ones; the crossed columns
    random per runner."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        k = int(rng.integers(8, 15))
        kind = rng.permutation(np.resize(np.array(["debut", "low", "seasoned"]), k))
        starts = np.where(
            kind == "debut",
            0,
            np.where(
                kind == "low",
                rng.integers(1, LOW_STARTS + 1, size=k),
                rng.integers(LOW_STARTS + 1, LOW_STARTS + 30, size=k),
            ),
        )
        frame = pd.DataFrame(
            {
                "race_id": f"R{r}",
                "is_debut": (kind == "debut").astype(float),
                "career_starts": starts.astype(float),
            }
        )
        for c in crossed:
            frame[c] = rng.normal(0.0, 1.0, size=k)
        rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    return frame.set_index(pd.Index(np.arange(len(frame)) * 3 + 7))  # not a RangeIndex


def test_debut_interactions_are_the_products_and_vary_within_each_race():
    frame = debut_frame(41)
    out = debut_interactions(frame)
    assert out.index.equals(frame.index)
    names = [f"is_debut_x_{c}" for c in DEBUT_CROSSED] + [
        f"low_starts_x_{c}" for c in DEBUT_CROSSED
    ]
    assert set(out.columns) == set(names)
    low = ((frame["is_debut"] == 0) & (frame["career_starts"] <= LOW_STARTS)).astype(float)
    for c in DEBUT_CROSSED:
        np.testing.assert_allclose(out[f"is_debut_x_{c}"], frame["is_debut"] * frame[c])
        np.testing.assert_allclose(out[f"low_starts_x_{c}"], low * frame[c])
    spread = out.groupby(frame["race_id"]).std()
    assert (spread > 0).all().all()  # a race-level constant cancels in a conditional logit


@pytest.mark.parametrize(
    ("is_debut", "starts", "debut_x", "low_x"),
    [
        (1.0, 0.0, 2.0, 0.0),  # a debutant
        (0.0, 1.0, 0.0, 2.0),  # one start
        (0.0, float(LOW_STARTS), 0.0, 2.0),  # the edge of low starts
        (0.0, float(LOW_STARTS + 1), 0.0, 0.0),  # just past it
        (0.0, 0.0, 0.0, 2.0),  # no JRA start but run elsewhere: not a debut
    ],
)
def test_debut_and_low_starts_indicators(is_debut, starts, debut_x, low_x):
    frame = pd.DataFrame(
        {
            "race_id": ["R0", "R0"],
            "is_debut": [is_debut, 0.0],
            "career_starts": [starts, 40.0],
            "sire_debut_ae": [2.0, 5.0],
        }
    )
    out = debut_interactions(frame, crossed=["sire_debut_ae"])
    assert out["is_debut_x_sire_debut_ae"].tolist() == [debut_x, 0.0]
    assert out["low_starts_x_sire_debut_ae"].tolist() == [low_x, 0.0]


# ---------------------------------------------------------------------------------------------
# Top-3 finishing-order probabilities
# ---------------------------------------------------------------------------------------------

GAMMAS = [(1.0, 1.0), (0.8, 0.6), (1.3, 0.7)]


@pytest.mark.parametrize("gammas", GAMMAS)
@pytest.mark.parametrize("n", [3, 8, 18])
def test_each_stage_sums_to_one_and_matches_the_enumerated_model(gammas, n):
    u = np.random.default_rng(n).normal(0.0, 1.5, size=n)
    p1, p2, p3 = ordering_stages(u, gammas=gammas)
    assert p1.shape == (n,) and p2.shape == (n, n) and p3.shape == (n, n, n)
    np.testing.assert_allclose(p1.sum(), 1.0, atol=1e-12)  # over winners
    np.testing.assert_allclose(p2.sum(axis=1), 1.0, atol=1e-12)  # over 2nd given the winner
    assert np.all(np.diag(p2) == 0.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                assert np.all(p3[i, j] == 0.0)
                continue
            np.testing.assert_allclose(p3[i, j].sum(), 1.0, atol=1e-12)  # 3rd given i, j
            assert p3[i, j, i] == 0.0 and p3[i, j, j] == 0.0
    np.testing.assert_allclose(p1, softmax(u), atol=1e-12)
    ref = triples(dict(enumerate(softmax(u))), gammas)
    got = {
        (i, j, k): p1[i] * p2[i, j] * p3[i, j, k]
        for i in range(n)
        for j in range(n)
        for k in range(n)
        if len({i, j, k}) == 3
    }
    keys = sorted(ref)
    np.testing.assert_allclose([got[t] for t in keys], [ref[t] for t in keys], atol=1e-12)


def race_field(seed, sizes=(3, 5, 9, 16)):
    rng = np.random.default_rng(seed)
    race_id = np.repeat([f"R{k}" for k in range(len(sizes))], sizes)
    u = rng.normal(0.0, 1.5, size=len(race_id))
    order = rng.permutation(len(race_id))  # rows interleaved across races
    return u[order], race_id[order]


def reference_marginals(u, race_id, gammas):
    """P(1st), P(top 2), P(top 3) per row and P(both in top 2 / top 3) per pair, summed from the
    enumerated triples."""
    first, top2, top3 = (np.zeros(len(u)) for _ in range(3))
    pairs = {}
    for r in pd.unique(race_id):
        rows = np.flatnonzero(race_id == r)
        for (a, b, c), pr in triples(dict(enumerate(softmax(u[rows]))), gammas).items():
            i, j, k = rows[a], rows[b], rows[c]
            first[i] += pr
            top2[[i, j]] += pr
            top3[[i, j, k]] += pr
            for x, y, in_top2 in ((i, j, True), (i, k, False), (j, k, False)):
                key = (min(x, y), max(x, y))
                p2, p3 = pairs.get(key, (0.0, 0.0))
                pairs[key] = (p2 + (pr if in_top2 else 0.0), p3 + pr)
    return first, top2, top3, pairs


@pytest.mark.parametrize("gammas", GAMMAS)
def test_runner_marginals_are_the_ordering_models_and_sum_to_k(gammas):
    u, race_id = race_field(51)
    out = top3_probabilities(u, race_id, gammas=gammas)
    assert len(out) == len(u)
    first, top2, top3, _ = reference_marginals(u, race_id, gammas)
    np.testing.assert_allclose(out["p_first"], first, atol=1e-10)
    np.testing.assert_allclose(out["p_top2"], top2, atol=1e-10)
    np.testing.assert_allclose(out["p_top3"], top3, atol=1e-10)
    sums = out.groupby(race_id).sum()
    np.testing.assert_allclose(sums["p_first"], 1.0, atol=1e-10)
    np.testing.assert_allclose(sums["p_top2"], 2.0, atol=1e-10)
    np.testing.assert_allclose(sums["p_top3"], 3.0, atol=1e-10)
    assert np.all(out["p_first"] <= out["p_top2"]) and np.all(out["p_top2"] <= out["p_top3"])
    np.testing.assert_allclose(out["p_top3"][race_id == "R0"], 1.0, atol=1e-12)  # 3 runners


@pytest.mark.parametrize("gammas", GAMMAS)
def test_pair_probabilities_are_consistent_with_the_runner_marginals(gammas):
    u, race_id = race_field(52)
    pairs = pair_probabilities(u, race_id, gammas=gammas)
    runners = top3_probabilities(u, race_id, gammas=gammas)
    _, _, _, ref = reference_marginals(u, race_id, gammas)
    assert np.all(pairs["i"] < pairs["j"])
    assert len(pairs) == len(ref)
    table = pairs[["i", "j", "p_top2", "p_top3"]].to_numpy()
    keyed = {(int(i), int(j)): (a, b) for i, j, a, b in table}
    assert set(keyed) == set(ref)
    np.testing.assert_allclose(
        [keyed[k] for k in sorted(ref)], [ref[k] for k in sorted(ref)], atol=1e-10
    )
    assert (pairs["race_id"].to_numpy() == race_id[pairs["i"].to_numpy().astype(int)]).all()
    by_race = pairs.groupby("race_id")[["p_top2", "p_top3"]].sum()
    np.testing.assert_allclose(by_race["p_top2"], 1.0, atol=1e-10)  # one pair fills the top 2
    np.testing.assert_allclose(by_race["p_top3"], 3.0, atol=1e-10)  # three pairs in the top 3
    # each runner's pairs add up to its own marginal: sum_j P(i, j in top 2) = P(i in top 2),
    # sum_j P(i, j in top 3) = 2 P(i in top 3)
    long = pd.concat(
        [
            pairs[["i", "p_top2", "p_top3"]].rename(columns={"i": "row"}),
            pairs[["j", "p_top2", "p_top3"]].rename(columns={"j": "row"}),
        ]
    )
    per_row = long.groupby("row")[["p_top2", "p_top3"]].sum().sort_index()
    np.testing.assert_allclose(per_row["p_top2"], runners["p_top2"].to_numpy(), atol=1e-10)
    np.testing.assert_allclose(per_row["p_top3"], 2 * runners["p_top3"].to_numpy(), atol=1e-10)
