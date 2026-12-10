"""The top-3 down-weighted Plackett-Luce objective in `gbm_softmax` (ticket #1307, epic #1185).

Contract pinned here (added to `horsetrack.countries.japan.models.gbm_softmax`; the conventions
of `race_gradients` hold: flat arrays, `race_id` one label per row, rows need not be grouped):

- `PL_STAGE_WEIGHTS == (0.5, 0.25)`: the declared w_2, w_3 (w_1 is 1).
- `finish`: one float per row, the finishing position (1, 2, 3, ...); NaN when unknown. Stage s
  (s = 1, 2, 3) is the runner with finish == s, chosen among the runners of the race not chosen at
  an earlier stage (runners with an unknown or later position stay in every remaining set). A
  stage with no such runner is dropped; a race with no winner contributes nothing (g = h = 0).
- `pl_top3_loss(score, finish, race_id, *, stage_weights=PL_STAGE_WEIGHTS) -> float`: the sum
  over races of -ln P_1 - w_2 ln P_{2|1} - w_3 ln P_{3|1,2}, each P a softmax of `score` over the
  remaining set.
- `pl_top3_gradients(score, finish, race_id, *, stage_weights=PL_STAGE_WEIGHTS,
  hessian_floor=HESSIAN_FLOOR) -> (g, h)`: g the analytic gradient of that loss; h the
  diagonal of its Hessian, sum over stages of w_s p_s (1 - p_s) over the runners still in the
  stage's set, floored at `hessian_floor` (0 on rows of a race without a winner).
- `fit_gbm_plackett_luce(X, race_id, finish, ln_q, *, num_boost_round, params=None,
  native_nan=True, stage_weights=PL_STAGE_WEIGHTS) -> GBMSoftmax`: as `fit_gbm_softmax`, with
  the offset b the condlogit fit on ln q of the winners (finish == 1) and the objective above.

References are first principles (a loop over races) and the existing softmax objective
(`race_softmax`, `race_gradients`, `fit_gbm_softmax`); never the code under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.models.gbm_softmax import (
    PL_STAGE_WEIGHTS,
    fit_gbm_plackett_luce,
    fit_gbm_softmax,
    pl_top3_gradients,
    pl_top3_loss,
    race_gradients,
    race_softmax,
)

FAST = {"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 20, "seed": 0}


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def loss_by_loop(score, finish, race_id, weights):
    """-ln P_1 - w_2 ln P_{2|1} - w_3 ln P_{3|1,2}, race by race, from the definition."""
    score, finish = np.asarray(score, float), np.asarray(finish, float)
    race_id = np.asarray(race_id)
    total = 0.0
    stage_w = (1.0, *weights)
    for r in pd.unique(race_id):
        rows = np.flatnonzero(race_id == r)
        if not np.any(finish[rows] == 1):
            continue
        remaining = list(rows)
        for s, w in zip((1, 2, 3), stage_w, strict=True):
            chosen = [i for i in remaining if finish[i] == s]
            if not chosen:
                continue
            p = softmax(score[remaining])
            total -= w * np.log(p[remaining.index(chosen[0])])
            remaining.remove(chosen[0])
    return total


def field(seed, n_races, sizes=(5, 10), *, unknown=0.0):
    """Races with random scores and a full finishing order; `unknown` of the places below 3rd
    set to NaN; rows interleaved across races."""
    rng = np.random.default_rng(seed)
    n = rng.integers(sizes[0], sizes[1] + 1, size=n_races)
    race_id = np.repeat(np.char.add("R", np.arange(n_races).astype(str)), n)
    finish = np.concatenate([rng.permutation(k) + 1.0 for k in n])
    finish = np.where((finish > 3) & (rng.random(len(finish)) < unknown), np.nan, finish)
    score = rng.normal(0.0, 1.0, size=len(race_id))
    rows = rng.permutation(len(race_id))
    return score[rows], finish[rows], race_id[rows]


def test_declared_stage_weights():
    assert tuple(PL_STAGE_WEIGHTS) == (0.5, 0.25)


# ---------------------------------------------------------------------------------------------
# The loss, its gradient and its Hessian diagonal
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weights", [(0.5, 0.25), (1.0, 1.0), (0.2, 0.7)])
def test_loss_is_the_down_weighted_top3_plackett_luce_likelihood(weights):
    score, finish, race_id = field(1, 30, unknown=0.3)
    got = pl_top3_loss(score, finish, race_id, stage_weights=weights)
    assert got == pytest.approx(loss_by_loop(score, finish, race_id, weights), rel=1e-10)


def test_the_default_weights_are_the_declared_ones():
    score, finish, race_id = field(2, 20)
    assert pl_top3_loss(score, finish, race_id) == pytest.approx(
        loss_by_loop(score, finish, race_id, (0.5, 0.25)), rel=1e-10
    )


@pytest.mark.parametrize("weights", [(0.5, 0.25), (0.9, 0.1)])
def test_gradient_matches_a_finite_difference_of_the_loss(weights):
    score, finish, race_id = field(3, 6, sizes=(4, 7), unknown=0.5)
    g, _ = pl_top3_gradients(score, finish, race_id, stage_weights=weights)
    eps = 1e-6
    numeric = np.empty_like(score)
    for i in range(len(score)):
        up, down = score.copy(), score.copy()
        up[i] += eps
        down[i] -= eps
        loss_up = loss_by_loop(up, finish, race_id, weights)
        numeric[i] = (loss_up - loss_by_loop(down, finish, race_id, weights)) / (2 * eps)
    np.testing.assert_allclose(g, numeric, atol=1e-6)


def test_hessian_diagonal_is_the_analytic_one_floored_and_positive():
    """Where above the floor, h is d g_i / d score_i (a finite difference of the gradient
    computed from the loss); everywhere h >= the floor > 0."""
    score, finish, race_id = field(4, 5, sizes=(4, 6))
    score = score * 3.0  # spread, so some longshots sit on the floor
    floor = 1e-3
    _, h = pl_top3_gradients(score, finish, race_id, hessian_floor=floor)
    assert np.all(h >= floor)
    eps = 1e-4

    def grad_i(s, i):
        up, down = s.copy(), s.copy()
        up[i] += eps
        down[i] -= eps
        return (
            loss_by_loop(up, finish, race_id, PL_STAGE_WEIGHTS)
            - loss_by_loop(down, finish, race_id, PL_STAGE_WEIGHTS)
        ) / (2 * eps)

    exact = np.empty_like(score)
    for i in range(len(score)):
        up, down = score.copy(), score.copy()
        up[i] += eps
        down[i] -= eps
        exact[i] = (grad_i(up, i) - grad_i(down, i)) / (2 * eps)
    np.testing.assert_allclose(h, np.maximum(exact, floor), atol=1e-4)
    assert np.any(exact < floor) and np.any(exact > floor)  # the case is the one claimed


def test_a_race_without_a_winner_moves_nothing():
    score, finish, race_id = field(5, 4)
    finish = np.where(race_id == "R2", np.nan, finish)
    g, h = pl_top3_gradients(score, finish, race_id)
    assert np.all(g[race_id == "R2"] == 0.0) and np.all(h[race_id == "R2"] == 0.0)
    assert np.all(h[race_id != "R2"] > 0.0)
    kept = race_id != "R2"
    assert pl_top3_loss(score, finish, race_id) == pytest.approx(
        pl_top3_loss(score[kept], finish[kept], race_id[kept]), rel=1e-12
    )


# ---------------------------------------------------------------------------------------------
# Winner only: the conditional-logit softmax objective
# ---------------------------------------------------------------------------------------------


def softmax_loss(score, won, race_id):
    p = race_softmax(score, race_id)
    return float(-np.log(p[won]).sum())


def test_with_zero_stage_weights_it_is_the_softmax_objective_exactly():
    score, finish, race_id = field(6, 25)
    won = finish == 1
    g, h = pl_top3_gradients(score, finish, race_id, stage_weights=(0.0, 0.0))
    g0, h0 = race_gradients(score, won, race_id)
    np.testing.assert_allclose(g, g0, atol=1e-12)
    np.testing.assert_allclose(h, h0, atol=1e-12)
    assert pl_top3_loss(score, finish, race_id, stage_weights=(0.0, 0.0)) == pytest.approx(
        softmax_loss(score, won, race_id), rel=1e-12
    )


def test_a_race_with_only_a_winner_known_is_the_softmax_objective_under_the_declared_weights():
    score, finish, race_id = field(7, 25)
    won = finish == 1
    only_winner = np.where(won, 1.0, np.nan)
    g, h = pl_top3_gradients(score, only_winner, race_id)
    g0, h0 = race_gradients(score, won, race_id)
    np.testing.assert_allclose(g, g0, atol=1e-12)
    np.testing.assert_allclose(h, h0, atol=1e-12)
    # and the full order is not: the later stages do move the gradient
    g_full, _ = pl_top3_gradients(score, finish, race_id)
    assert np.max(np.abs(g_full - g0)) > 1e-3


# ---------------------------------------------------------------------------------------------
# The LightGBM fit
# ---------------------------------------------------------------------------------------------


def ordered_races(seed, n_races, *, place_beta=1.5):
    """The winner drawn from softmax(ln q); 2nd and 3rd drawn from softmax(place_beta * x) of
    the rest, so x carries the places' signal but not the winner's."""
    rng = np.random.default_rng(seed)
    n = rng.integers(8, 13, size=n_races)
    frames = []
    for r, k in enumerate(n):
        q = softmax(rng.normal(0.0, 1.0, size=k))
        x = rng.normal(0.0, 1.0, size=k)
        z = rng.normal(0.0, 1.0, size=k)
        finish = np.full(k, np.nan)
        rest = list(range(k))
        first = rng.choice(k, p=q)
        finish[first] = 1
        rest.remove(first)
        for s in (2, 3):
            pick = rest[rng.choice(len(rest), p=softmax(place_beta * x[rest]))]
            finish[pick] = s
            rest.remove(pick)
        frames.append(pd.DataFrame({"race_id": f"R{r}", "q": q, "x": x, "z": z, "finish": finish}))
    return pd.concat(frames, ignore_index=True)


def _fit_pl(frame, rounds, weights=PL_STAGE_WEIGHTS, native_nan=True):
    return fit_gbm_plackett_luce(
        frame[["x", "z"]],
        frame["race_id"].to_numpy(),
        frame["finish"].to_numpy(),
        np.log(frame["q"].to_numpy()),
        num_boost_round=rounds,
        params=FAST,
        native_nan=native_nan,
        stage_weights=weights,
    )


def _predict(model, frame):
    return model.predict(frame[["x", "z"]], frame["race_id"].to_numpy(), np.log(frame["q"]))


def test_offset_is_the_winner_condlogit_fit_on_ln_q():
    frame = ordered_races(11, 150)
    model = _fit_pl(frame, 0)
    b = fit_conditional_logit(
        np.log(frame["q"].to_numpy())[:, None],
        frame["race_id"].to_numpy(),
        frame["finish"].to_numpy() == 1,
    ).coef[0]
    assert model.offset_coef == pytest.approx(b, rel=1e-8)


def test_with_zero_stage_weights_the_fit_is_the_softmax_fit():
    frame = ordered_races(12, 200)
    pl = _fit_pl(frame, 30, weights=(0.0, 0.0))
    sm = fit_gbm_softmax(
        frame[["x", "z"]],
        frame["race_id"].to_numpy(),
        frame["finish"].to_numpy() == 1,
        np.log(frame["q"].to_numpy()),
        num_boost_round=30,
        params=FAST,
        native_nan=True,
    )
    np.testing.assert_allclose(_predict(pl, frame).p, _predict(sm, frame).p, atol=1e-8)


def test_the_places_signal_is_learnt_only_with_the_stage_weights():
    """x drives 2nd and 3rd only: the declared top-3 fit lowers the top-3 loss on held-out races
    below the winner-only fit and its margin over the market rises with x."""
    train, test = ordered_races(13, 500), ordered_races(14, 300)
    pl, sm = _fit_pl(train, 60), _fit_pl(train, 60, weights=(0.0, 0.0))
    race, finish = test["race_id"].to_numpy(), test["finish"].to_numpy()
    loss_pl = loss_by_loop(_predict(pl, test).u, finish, race, PL_STAGE_WEIGHTS)
    loss_sm = loss_by_loop(_predict(sm, test).u, finish, race, PL_STAGE_WEIGHTS)
    assert loss_pl < loss_sm
    assert np.corrcoef(_predict(pl, test).f, test["x"])[0, 1] > 0.3


def test_native_nan_is_the_default():
    frame = ordered_races(15, 120)
    frame.loc[frame.index % 7 == 0, "x"] = np.nan
    model = fit_gbm_plackett_luce(
        frame[["x", "z"]],
        frame["race_id"].to_numpy(),
        frame["finish"].to_numpy(),
        np.log(frame["q"].to_numpy()),
        num_boost_round=5,
        params=FAST,
    )
    assert model.native_nan is True
    p = _predict(model, frame).p
    np.testing.assert_allclose(
        pd.Series(p).groupby(frame["race_id"]).sum().to_numpy(), 1.0, atol=1e-12
    )
