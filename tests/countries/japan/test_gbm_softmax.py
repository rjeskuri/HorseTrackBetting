"""LightGBM, a within-race softmax objective over a free market offset (ticket #1305, epic #1185).

Contract pinned here (`horsetrack.countries.japan.models.gbm_softmax`); the conventions follow
`models.condlogit` (flat arrays, `race_id` one label per row, rows need not be grouped by race,
`won` a bool per row, a dead heat with k co-winners counts each at 1/k):

- `HESSIAN_FLOOR: float` (> 0) and `LN_Q = "ln_q"`, the name ln q takes in the feature list.
- `race_softmax(score, race_id) -> np.ndarray`: exp(score_i) / sum over i's race of exp(score_j).
- `race_gradients(score, won, race_id, *, hessian_floor=HESSIAN_FLOOR) -> (g, h)`: the custom
  objective at the full margin `score` (init_score plus the trees' raw score):
  p = race_softmax(score), y = 1/k on each of a race's k winners else 0, g = p - y,
  h = max(p (1 - p), hessian_floor).
- `fit_gbm_softmax(X, race_id, won, ln_q, *, num_boost_round, params=None, native_nan=False)
  -> GBMSoftmax`. `X` is a DataFrame of feature columns; `ln_q` one float per row. The offset
  coefficient b is the in-sample `fit_conditional_logit(ln_q[:, None], race_id, won).coef[0]`,
  b * ln_q is the init_score and ln q is also a feature, last in the feature list. `params`
  overrides the module's LightGBM defaults (which include a `min_sum_hessian_in_leaf` floor).
  `native_nan=False` (the default) refuses a missing feature value with ValueError: the declared
  fills (fold mean plus flag) are applied upstream; `native_nan=True` hands NaN to LightGBM.
- `GBMSoftmax`: `.booster` (a `lightgbm.Booster`), `.offset_coef: float`,
  `.features: tuple[str, ...]` (X's columns in order, then LN_Q), `.native_nan: bool`;
  `.predict(X, race_id, ln_q) -> GBMPrediction(p, f, u)`; `.save(path)` and the classmethod
  `GBMSoftmax.load(path)`, `path` a single path the module owns.
- `GBMPrediction`: with m = offset_coef * ln_q + the trees' raw score, f is m - ln_q centred to
  mean 0 within each race (the race-centred margin over the market), u = ln_q + f and
  p = race_softmax(u) (equal to race_softmax(m): centring shifts a race by a constant).
- `fit_rounds(train, test, *, features, rounds_grid, inner_splits, embargo_days, params=None,
  native_nan=False) -> RoundsFit(p, rounds, cv_loss, model)`. Frames carry `race_id`,
  `race_date`, `won`, `q` and the `features` columns, as in `studies.missing_values.fit_design`.
  The rounds are picked from `rounds_grid` by the pooled winner log loss on
  `training_span.inner_folds(train["race_date"], ...)` of `train` only (`cv_loss` maps each grid
  value to it), then the model is refitted on all of `train` at exactly that count (`model`), and
  `p` is `model.predict` on `test`.

Expected values come from first principles or from `condlogit` (the reference), never from the
module under test. All data is synthetic, every RNG seeded, and the data small enough to run in
seconds.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.models.gbm_softmax import (
    HESSIAN_FLOOR,
    LN_Q,
    GBMSoftmax,
    fit_gbm_softmax,
    fit_rounds,
    race_gradients,
    race_softmax,
)

FAST = {"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 20, "seed": 0}


# ---------------------------------------------------------------------------------------------
# Synthetic races and first-principles references
# ---------------------------------------------------------------------------------------------


def softmax_by_loop(score, race_id):
    """The within-race softmax, one race at a time."""
    score, race_id = np.asarray(score, float), np.asarray(race_id)
    out = np.empty_like(score)
    for r in np.unique(race_id):
        rows = race_id == r
        e = np.exp(score[rows] - score[rows].max())
        out[rows] = e / e.sum()
    return out


def races(seed, n_races, *, market_b=1.0, beta=0.0, races_per_day=6, sizes=(8, 12)):
    """Synthetic races: a market q per race, a signal x and a noise column z; the winner drawn
    from softmax(market_b * ln q + beta * x). Rows are grouped by race, races ordered by day."""
    rng = np.random.default_rng(seed)
    n = rng.integers(sizes[0], sizes[1] + 1, size=n_races)
    race = np.repeat(np.arange(n_races), n)
    q = softmax_by_loop(rng.normal(0.0, 1.0, size=len(race)), race)
    x = rng.normal(0.0, 1.0, size=len(race))
    z = rng.normal(0.0, 1.0, size=len(race))
    p_true = softmax_by_loop(market_b * np.log(q) + beta * x, race)
    won = np.zeros(len(race), dtype=bool)
    starts = np.r_[0, np.cumsum(n)[:-1]]
    for s, k in zip(starts, n, strict=True):
        won[s + rng.choice(k, p=p_true[s : s + k])] = True
    day = np.datetime64("2020-01-04") + (race // races_per_day) * 7
    return pd.DataFrame(
        {
            "race_id": np.char.add("R", race.astype(str)),
            "race_date": pd.to_datetime(day),
            "won": won,
            "q": q,
            "x": x,
            "z": z,
        }
    )


def fit(frame, *, num_boost_round, params=FAST, native_nan=False, columns=("x", "z")):
    return fit_gbm_softmax(
        frame[list(columns)],
        frame["race_id"].to_numpy(),
        frame["won"].to_numpy(),
        np.log(frame["q"].to_numpy()),
        num_boost_round=num_boost_round,
        params=params,
        native_nan=native_nan,
    )


def predict(model, frame, columns=("x", "z")):
    return model.predict(frame[list(columns)], frame["race_id"].to_numpy(), np.log(frame["q"]))


def race_sums(values, race_id):
    return pd.Series(np.asarray(values, float)).groupby(np.asarray(race_id)).sum().to_numpy()


def winner_loss(p, frame):
    """Mean over races of -sum over winners of (1/k) ln p."""
    won = frame["won"].to_numpy(bool)
    k = frame.groupby("race_id")["won"].transform("sum").to_numpy(float)
    terms = np.where(won, -np.log(np.where(won, p, 1.0)) / np.where(won, k, 1.0), 0.0)
    return float(race_sums(terms, frame["race_id"]).mean())


# ---------------------------------------------------------------------------------------------
# The objective
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("b", [0.7, 1.0, 1.3])
def test_objective_at_the_market_offset_is_the_market_softmax_gradient(b):
    """Zero trees: the score is b ln q alone, so g = softmax(b ln q) - y and h = p(1-p), floored."""
    frame = races(1, 40)
    rows = np.random.default_rng(2).permutation(len(frame))  # races interleaved
    frame = frame.iloc[rows].reset_index(drop=True)
    race_id, won = frame["race_id"].to_numpy(), frame["won"].to_numpy()
    score = b * np.log(frame["q"].to_numpy())

    g, h = race_gradients(score, won, race_id)

    p = softmax_by_loop(score, race_id)
    np.testing.assert_allclose(race_softmax(score, race_id), p, atol=1e-12)
    np.testing.assert_allclose(g, p - won.astype(float), atol=1e-12)
    np.testing.assert_allclose(h, np.maximum(p * (1 - p), HESSIAN_FLOOR), atol=1e-12)


def test_the_hessian_floor_binds_on_longshots_only():
    race_id = np.array(["a"] * 4)
    score = np.array([4.0, 0.0, -3.0, -8.0])
    won = np.array([False, True, False, False])
    p = softmax_by_loop(score, race_id)
    floor = 0.01
    assert p[3] * (1 - p[3]) < floor < p[1] * (1 - p[1])  # the case is the one claimed

    g, h = race_gradients(score, won, race_id, hessian_floor=floor)

    np.testing.assert_allclose(h, np.maximum(p * (1 - p), floor), atol=1e-12)
    assert h[3] == pytest.approx(floor)
    assert h[0] == pytest.approx(p[0] * (1 - p[0]))
    np.testing.assert_allclose(g, p - won, atol=1e-12)


@pytest.mark.parametrize("k", [2, 3])
def test_dead_heat_targets_are_one_over_k_and_gradients_sum_to_zero(k):
    """A k-way dead heat: y = 1/k on each co-winner; every race's gradients sum to 0."""
    rng = np.random.default_rng(10 + k)
    race_id = np.repeat(["heat", "solo", "other"], [7, 5, 6])
    won = np.zeros(len(race_id), dtype=bool)
    won[:k] = True  # the dead heat
    won[7] = True
    won[12] = True
    score = rng.normal(0.0, 1.0, size=len(race_id))
    rows = rng.permutation(len(race_id))  # races interleaved
    race_id, won, score = race_id[rows], won[rows], score[rows]

    g, h = race_gradients(score, won, race_id)

    p = softmax_by_loop(score, race_id)
    y = np.where(won, np.where(race_id == "heat", 1.0 / k, 1.0), 0.0)
    np.testing.assert_allclose(g, p - y, atol=1e-12)
    np.testing.assert_allclose(race_sums(g, race_id), 0.0, atol=1e-12)
    assert np.all(h > 0)


# ---------------------------------------------------------------------------------------------
# The fit and the predictions
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("market_b", [0.6, 1.4])
def test_zero_trees_reproduce_the_calibrated_market(market_b):
    """num_boost_round=0: p = softmax(b ln q), b the condlogit fit on ln q alone."""
    frame = races(3, 300, market_b=market_b)
    lnq = np.log(frame["q"].to_numpy())
    race_id, won = frame["race_id"].to_numpy(), frame["won"].to_numpy()
    b = fit_conditional_logit(lnq[:, None], race_id, won).coef[0]
    assert abs(b - 1.0) > 0.15  # the calibration differs from the raw market

    model = fit(frame, num_boost_round=0)
    pred = predict(model, frame)

    assert model.offset_coef == pytest.approx(b, rel=1e-6)
    assert model.booster.num_trees() == 0
    np.testing.assert_allclose(pred.p, softmax_by_loop(b * lnq, race_id), atol=1e-9)
    d = (b - 1.0) * lnq
    f = d - pd.Series(d).groupby(race_id).transform("mean").to_numpy()
    np.testing.assert_allclose(pred.f, f, atol=1e-9)
    np.testing.assert_allclose(pred.u, lnq + f, atol=1e-9)


def test_one_linear_signal_matches_condlogit():
    """Races won by softmax(ln q + 0.8 x): the GBM's p on new races lands close to condlogit's
    fit of [ln q, x], far closer than the market is, and scores as well."""
    train, test = races(4, 1500, beta=0.8), races(5, 400, beta=0.8)
    cols = np.c_[np.log(train["q"]), train["x"]]
    cl = fit_conditional_logit(cols, train["race_id"], train["won"].to_numpy())
    p_cl = softmax_by_loop(np.c_[np.log(test["q"]), test["x"]] @ cl.coef, test["race_id"])
    p_market = softmax_by_loop(np.log(test["q"].to_numpy()), test["race_id"])

    stumps = {"learning_rate": 0.1, "max_depth": 1, "num_leaves": 2, "min_data_in_leaf": 50}
    model = fit(train, num_boost_round=200, params=stumps)  # additive, as the signal is
    p = predict(model, test).p

    gap_cl = np.abs(p - p_cl).mean()
    gap_market = np.abs(p_market - p_cl).mean()
    assert gap_cl < 0.3 * gap_market
    assert winner_loss(p, test) < winner_loss(p_market, test)
    assert winner_loss(p, test) < winner_loss(p_cl, test) + 0.02


def test_each_race_sums_to_one_whatever_the_row_order():
    """Training and predicting on rows with the races interleaved: every race's p sums to 1, a
    permutation of the rows permutes p, and the fit does not depend on the training row order."""
    train, test = races(6, 300, beta=0.8), races(7, 80, beta=0.8)
    shuffled = train.sample(frac=1.0, random_state=0).reset_index(drop=True)
    rows = np.random.default_rng(8).permutation(len(test))
    mixed = test.iloc[rows].reset_index(drop=True)

    model = fit(shuffled, num_boost_round=40)
    pred = predict(model, mixed)

    np.testing.assert_allclose(race_sums(pred.p, mixed["race_id"]), 1.0, atol=1e-12)
    np.testing.assert_allclose(race_sums(pred.f, mixed["race_id"]), 0.0, atol=1e-9)
    np.testing.assert_allclose(pred.p, softmax_by_loop(pred.u, mixed["race_id"]), atol=1e-12)
    np.testing.assert_allclose(predict(model, test).p[rows], pred.p, atol=1e-12)
    sorted_fit = predict(fit(train, num_boost_round=40), mixed).p
    np.testing.assert_allclose(sorted_fit, pred.p, atol=1e-6)


def test_fit_with_dead_heats_keeps_one_unit_per_race():
    frame = races(9, 200, beta=0.8)
    first = frame.groupby("race_id").head(2).index[:40]  # 20 races with a dead heat
    frame.loc[first, "won"] = True
    model = fit(frame, num_boost_round=20)
    p = predict(model, frame).p
    np.testing.assert_allclose(race_sums(p, frame["race_id"]), 1.0, atol=1e-12)


def test_predictions_survive_a_save_and_reload(tmp_path):
    train, test = races(11, 200, beta=0.8), races(12, 40, beta=0.8)
    model = fit(train, num_boost_round=30)
    before = predict(model, test)
    path = tmp_path / "gbm_model"

    model.save(path)
    loaded = GBMSoftmax.load(path)
    after = predict(loaded, test)

    assert loaded.offset_coef == model.offset_coef
    assert tuple(loaded.features) == ("x", "z", LN_Q)
    assert loaded.native_nan is False
    assert loaded.booster.num_trees() == 30
    np.testing.assert_allclose(after.p, before.p, atol=1e-12)
    np.testing.assert_allclose(after.f, before.f, atol=1e-12)
    np.testing.assert_allclose(after.u, before.u, atol=1e-12)
    assert np.abs(before.f).max() > 1e-3  # the trees moved p off the market


def test_features_need_declared_fills_unless_native_nan(tmp_path):
    """Off by default: a missing value is refused. The native-NaN variant fits it, predicts
    proper probabilities and keeps the flag through a save and reload."""
    frame = races(13, 200, beta=0.8)
    frame.loc[frame.index[::7], "x"] = np.nan

    with pytest.raises(ValueError):
        fit(frame, num_boost_round=5)

    model = fit(frame, num_boost_round=20, native_nan=True)
    p = predict(model, frame).p
    assert model.native_nan is True
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(race_sums(p, frame["race_id"]), 1.0, atol=1e-12)
    model.save(tmp_path / "nan_model")
    reloaded = GBMSoftmax.load(tmp_path / "nan_model")
    assert reloaded.native_nan is True
    np.testing.assert_allclose(predict(reloaded, frame).p, p, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# The rounds helper
# ---------------------------------------------------------------------------------------------


def outer_split(seed, n_races, beta):
    frame = races(seed, n_races, beta=beta)
    cut = frame["race_date"].quantile(0.75)
    return frame[frame["race_date"] <= cut].copy(), frame[frame["race_date"] > cut].copy()


def rounds(train, test, grid=(0, 10, 40, 120)):
    return fit_rounds(
        train,
        test,
        features=("x", "z"),
        rounds_grid=grid,
        inner_splits=2,
        embargo_days=7,
        params=FAST,
    )


def test_rounds_helper_never_sees_the_outer_test_rows():
    """Reversing the outer test rows' outcomes and signal changes nothing the helper chose: the
    rounds and the inner CV losses come from `train` alone, and the refit is at that count."""
    train, test = outer_split(14, 600, beta=0.8)
    flipped = test.copy()
    flipped["x"] = -flipped["x"]
    winners = flipped.groupby("race_id")["x"].transform("max") == flipped["x"]
    flipped["won"] = winners.to_numpy()  # the outer rows now reward the other direction

    a, b = rounds(train, test), rounds(train, flipped)

    assert a.rounds == b.rounds
    assert set(a.cv_loss) == {0, 10, 40, 120}
    for r in a.cv_loss:
        assert a.cv_loss[r] == pytest.approx(b.cv_loss[r], rel=1e-9)
    assert a.rounds in (10, 40, 120)  # a real signal: some trees beat the market
    assert a.cv_loss[a.rounds] == min(a.cv_loss.values())
    assert a.model.booster.num_trees() == a.rounds
    np.testing.assert_allclose(a.p, predict(a.model, test).p, atol=1e-12)
    np.testing.assert_allclose(b.p, predict(b.model, flipped).p, atol=1e-12)


def test_rounds_helper_keeps_the_market_when_the_features_are_noise():
    """No signal: every tree overfits the inner folds, so the helper picks zero rounds."""
    train, test = outer_split(15, 400, beta=0.0)
    fit_ = fit_rounds(
        train,
        test,
        features=("x", "z"),
        rounds_grid=(0, 200),
        inner_splits=2,
        embargo_days=7,
        params={**FAST, "learning_rate": 0.3, "num_leaves": 31, "min_data_in_leaf": 5},
    )
    assert fit_.rounds == 0
    assert fit_.cv_loss[200] > fit_.cv_loss[0]
    assert fit_.model.booster.num_trees() == 0
