"""The final-odds forecast (#1293, epic #1185): D1 (A)'s price half, a residual on the random walk.

Contract pinned here (`horsetrack.countries.japan.models.final_odds`, a new module):

- `LATE_TIER_START == date(2020, 9, 26)`: the late tier (and every Team-Nave-only feature) exists
  from this race date; before it the store holds it as `source_not_yet_existing`, never a value.
- `ln_final_share(final_odds, race_id) -> np.ndarray`: per runner ln q_final, q_final = (1/O) /
  sum (1/O) over the race's runners priced at the close (a finite O > 0); a runner without such a
  price gets NaN and is not in its race's sum. Rows need not be grouped by race.
- `ln_share_at_d(frame, decision) -> np.ndarray`: the random walk's level, the Win ln share on the
  board out by the instant d. At "T-10" `win_ln_share_t10`, at "T-3" `win_ln_share_t3` (the grid
  point is d itself). At "BET" (d = post - 66 s; t1 comes after d) `win_ln_share_t5 +
  win_phase_t5_d` where both are finite (the late tier: exactly the board out by d), else
  `win_ln_share_t2` (before 2020-09-26 the latest level out by d, JRA-VAN's carried last board),
  NaN when that is missing too. `win_ln_share_t1` is never read. Another decision is a ValueError.
- `after_d(feature, decision) -> bool`: whether a store feature needs a board after d, i.e. names a
  grid point `t<k>` (a whole `_`-separated token) whose k minutes before post fall after d (d: 10
  min at T-10, 3 min at T-3, 66 s at BET). Such a feature is `not_yet_available` on every row and
  is never an input. Another decision is a ValueError.
- `log_score(y, mu, sigma) -> np.ndarray`: the Gaussian log density of y under N(mu, sigma^2),
  higher is better (the predictive of a forecast of the winner's ln final share).
- `fit_residual(model, train, test, *, features, grid, inner_splits, embargo_days,
  late_features=(), late_factor=1.0, params=None, target="share") -> ResidualFit`.
  Frames carry race_id, race_date, won, ln_share_d, ln_final_share and the `features` columns
  (NaN allowed). The target is the residual on the random walk, y = ln_final_share - ln_share_d,
  so a model predicting 0 is exactly the board. `model` "ridge": a linear ridge on the features
  (the penalty per grid value; the `late_features` columns, defined only from LATE_TIER_START, and
  every column built from them, a missing flag included, take that penalty times `late_factor`,
  so an infinite factor is the model without them; nothing about them is synthesised for earlier
  rows: their slope is learned from the rows that hold them);
  "gbm": LightGBM regression on the raw features with native NaN (`params` overrides its
  parameters; the grid holds boosting rounds). The grid value is chosen by the pooled inner-CV
  squared error on chronological inner folds of `train` only (`cv_loss` maps each grid value to
  it; `choice` its minimum), then the model is refitted on all of `train`. `target="win"` fits
  (and cross-validates, and sizes sigma) on `train`'s winners only (`won`; a dead heat's co-winners
  are each winners) and still predicts every test row: E[ln q_final | the runner wins, info at d].
  `ResidualFit.residual` is the predicted residual per test row (test order), `sigma` (> 0) the
  predictive standard deviation of the residual, from training rows only.

Expected values come from first principles (hand arithmetic, scipy's normal density); all data is
synthetic (`final_odds_synth`), every RNG seeded, every LightGBM fit tiny.

On a machine whose Python lacks libgomp (LightGBM's OpenMP runtime), run with LD_LIBRARY_PATH
pointing at a directory holding `libgomp.so.1` (e.g. a link to the copy in scikit-learn's wheel,
`.venv/lib/python3.14/site-packages/scikit_learn.libs/`), as #1305 did.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from horsetrack.countries.japan.models import final_odds as fm

from final_odds_synth import residual_world, split

GBM = {"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 50, "seed": 0}
GRIDS = {"ridge": [1e-3, 1e9], "gbm": [2, 60]}  # the less regularised value first
TRAIN_END, Q1_FROM, Q1_TO = "2020-12-25", "2021-01-01", "2021-03-31"


def _fit(model, train, test, *, features=("x_signal", "x_noise"), grid=None, **kw):
    return fm.fit_residual(
        model,
        train,
        test,
        features=list(features),
        grid=list(GRIDS[model] if grid is None else grid),
        inner_splits=2,
        embargo_days=7,
        params=GBM if model == "gbm" else None,
        **kw,
    )


def _mse(test: pd.DataFrame, residual: np.ndarray) -> float:
    y = (test["ln_final_share"] - test["ln_share_d"]).to_numpy()
    return float(np.mean((y - residual) ** 2))


@pytest.fixture(scope="module")
def signal():
    return split(residual_world(11, gamma=0.0), TRAIN_END, Q1_FROM, Q1_TO)


@pytest.fixture(scope="module")
def noise():
    return split(residual_world(12, beta=0.0, gamma=0.0), TRAIN_END, Q1_FROM, Q1_TO)


# ---------------------------------------------------------------------------------------------
# The target and the random walk's level
# ---------------------------------------------------------------------------------------------


def test_constants_name_the_late_tier_start():
    assert fm.LATE_TIER_START == date(2020, 9, 26)


def test_ln_final_share_renormalises_over_the_runners_priced_at_the_close():
    # Rows interleave two races. Race A: odds 2, 4, 4 -> 1/O = .5, .25, .25 (sum 1). Race B: a
    # runner scratched after d (no final price) and one with a zero price drop out of the sum:
    # 1/3 and 1/6 -> shares 2/3 and 1/3.
    race = ["A", "B", "A", "B", "A", "B", "B"]
    odds = [2.0, 3.0, 4.0, np.nan, 4.0, 6.0, 0.0]
    got = fm.ln_final_share(np.array(odds), np.array(race))
    want = np.log([0.5, 2 / 3, 0.25, np.nan, 0.25, 1 / 3, np.nan])
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)
    # Halving every price of race A leaves its shares unchanged: only relative prices count.
    halved = np.where(np.array(race) == "A", np.array(odds) / 2, np.array(odds))
    np.testing.assert_allclose(
        fm.ln_final_share(halved, np.array(race)), want, rtol=1e-12, equal_nan=True
    )


def _boards() -> pd.DataFrame:
    # r0: the late tier exists (t5 + phase = the board out by d), t1 holds a leak;
    # r1: before 2020-09-26 (no phase): t2, the carried last board;
    # r2: no t5 level, so no late sum: t2; r3: nothing out by d at BET.
    return pd.DataFrame(
        {
            "win_ln_share_t10": [-1.00, -2.20, -0.70, -3.00],
            "win_ln_share_t5": [-1.20, -2.10, np.nan, np.nan],
            "win_ln_share_t3": [-1.30, -2.05, -0.80, -3.10],
            "win_ln_share_t2": [-1.25, -2.00, -0.90, np.nan],
            "win_ln_share_t1": [-0.10, -0.20, -0.30, -0.40],
            "win_phase_t5_d": [-0.15, np.nan, 0.30, 0.25],
        }
    )


@pytest.mark.parametrize(
    "decision, want",
    [
        ("T-10", [-1.00, -2.20, -0.70, -3.00]),
        ("T-3", [-1.30, -2.05, -0.80, -3.10]),
        ("BET", [-1.35, -2.00, -0.90, np.nan]),
    ],
)
def test_ln_share_at_d_is_the_board_out_by_d(decision, want):
    np.testing.assert_allclose(
        fm.ln_share_at_d(_boards(), decision), want, rtol=1e-12, equal_nan=True
    )


def test_ln_share_at_d_never_reads_a_board_after_d():
    boards = _boards()
    moved = boards.assign(win_ln_share_t1=boards["win_ln_share_t1"] + 5.0)
    for decision in ("T-10", "T-3", "BET"):
        np.testing.assert_array_equal(
            fm.ln_share_at_d(moved, decision), fm.ln_share_at_d(boards, decision)
        )
    with pytest.raises(ValueError):
        fm.ln_share_at_d(boards, "T-5")


@pytest.mark.parametrize(
    "decision, after, available",
    [
        (
            "BET",
            ["win_ln_share_t1", "win_rank_t1", "win_move_t2_t1", "place_ln_share_t1"],
            [
                "win_ln_share_t2",
                "win_ln_share_t10",
                "win_ln_share_t15",
                "win_phase_t5_d",
                "win_move_t5_t3",
                "win_rank_change_t5_d",
                "win_velocity_5m",
                "win_late_share",
                "xp_quinella_gap_change_t5",
                "xp_wide_gap_t15",
                "win_board_age_s",
                "jrdb_kyi_idm",
            ],
        ),
        (
            "T-3",
            ["win_ln_share_t2", "win_move_t3_t2", "win_ln_share_t1", "place_rank_t2"],
            [
                "win_ln_share_t3",
                "win_move_t5_t3",
                "win_phase_t5_d",
                "win_ln_share_t10",
                "xp_place_lo_gap_t15",
            ],
        ),
        (
            "T-10",
            [
                "win_ln_share_t5",
                "win_phase_t5_d",
                "win_move_t5_t3",
                "win_rank_change_t5_d",
                "win_move_t10_t5",
                "xp_place_lo_gap_change_t5",
                "place_ln_share_t1",
            ],
            [
                "win_ln_share_t10",
                "win_phase_t20_t10",
                "win_ln_share_t15",
                "win_velocity_10m",
                "xp_place_lo_gap_t15",
                "win_ln_share_open",
                "form_figure_decayed",
            ],
        ),
    ],
)
def test_after_d_names_every_feature_that_needs_a_board_after_d(decision, after, available):
    assert [f for f in after if not fm.after_d(f, decision)] == []
    assert [f for f in available if fm.after_d(f, decision)] == []


def test_after_d_refuses_an_unknown_decision():
    with pytest.raises(ValueError):
        fm.after_d("win_ln_share_t1", "T-1")


@pytest.mark.parametrize("sigma", [0.2, 0.5, 1.5])
def test_log_score_is_the_gaussian_log_density(sigma):
    y = np.array([-2.0, -1.0, -0.5, 0.3])
    mu = np.array([-1.8, -1.4, -0.5, 0.0])
    np.testing.assert_allclose(fm.log_score(y, mu, sigma), norm.logpdf(y, mu, sigma), rtol=1e-12)


# ---------------------------------------------------------------------------------------------
# The fits against the random walk
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_a_planted_signal_beats_the_random_walk_out_of_sample(model, signal):
    train, test = signal
    fit = _fit(model, train, test)
    assert len(fit.residual) == len(test)
    assert np.isfinite(fit.residual).all()  # rows missing x_noise are forecast too
    rw = _mse(test, np.zeros(len(test)))  # the random walk: residual 0
    assert _mse(test, fit.residual) < 0.5 * rw
    assert np.isfinite(fit.sigma) and fit.sigma > 0


@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_on_pure_noise_a_model_stays_near_the_random_walk(model, noise):
    train, test = noise
    fit = _fit(model, train, test)
    assert np.isfinite(fit.residual).all()
    assert _mse(test, fit.residual) <= 1.05 * _mse(test, np.zeros(len(test)))


@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_inner_cv_picks_its_minimum_and_never_reads_the_test_rows(model, signal):
    train, test = signal
    fit = _fit(model, train, test)
    assert {float(k) for k in fit.cv_loss} == {float(g) for g in GRIDS[model]}
    assert float(fit.choice) == float(min(fit.cv_loss, key=fit.cv_loss.get))
    # On a strong signal the less regularised grid value validates better.
    assert float(fit.choice) == float(GRIDS[model][0] if model == "ridge" else GRIDS[model][1])
    # Every outcome of the test rows moves: the fit cannot change.
    rng = np.random.default_rng(3)
    moved = test.assign(
        ln_final_share=test["ln_final_share"] + rng.normal(0, 3, len(test)),
        won=rng.permutation(test["won"].to_numpy()),
    )
    again = _fit(model, train, moved)
    np.testing.assert_allclose(again.residual, fit.residual, rtol=1e-12, atol=1e-12)
    assert again.cv_loss == pytest.approx(fit.cv_loss, rel=1e-12)
    assert again.sigma == pytest.approx(fit.sigma, rel=1e-12)


# ---------------------------------------------------------------------------------------------
# The conditional-on-winning target
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_the_win_target_is_fitted_on_winners_only(model, signal):
    train, test = signal
    fit = _fit(model, train, test, target="win")
    assert len(fit.residual) == len(test)
    assert np.isfinite(fit.residual).all()  # losers of the test rows are forecast too
    rng = np.random.default_rng(4)
    losers = ~train["won"].to_numpy()
    moved = train.copy()
    moved.loc[losers, "ln_final_share"] += rng.normal(0, 3, losers.sum())
    moved.loc[losers, "x_signal"] = rng.normal(0, 3, losers.sum())
    again = _fit(model, moved, test, target="win")
    np.testing.assert_allclose(again.residual, fit.residual, rtol=1e-12, atol=1e-12)
    assert again.sigma == pytest.approx(fit.sigma, rel=1e-12)
    # Control: a winner's outcome does reach the fit.
    winners = np.flatnonzero(train["won"].to_numpy())
    shifted = train.copy()
    shifted.loc[winners[:40], "ln_final_share"] += 5.0
    assert np.abs(_fit(model, shifted, test, target="win").residual - fit.residual).max() > 1e-6


def test_a_dead_heat_s_co_winners_are_each_winners_of_the_win_target(signal):
    train, test = signal
    race = train["race_id"].iloc[0]
    rows = np.flatnonzero((train["race_id"] == race).to_numpy())
    winner = next(i for i in rows if train["won"].iloc[i])
    loser = next(i for i in rows if not train["won"].iloc[i])
    heat = train.copy()
    heat.loc[loser, "won"] = True  # a dead heat: the loser becomes a co-winner
    base = _fit("ridge", heat, test, target="win", grid=[1e-3]).residual
    for co_winner in (winner, loser):  # each co-winner's outcome reaches the fit
        moved = heat.copy()
        moved.loc[co_winner, "ln_final_share"] += 5.0
        again = _fit("ridge", moved, test, target="win", grid=[1e-3]).residual
        assert np.abs(again - base).max() > 1e-6, co_winner


# ---------------------------------------------------------------------------------------------
# The late tier: recent-only coefficients, shrunk
# ---------------------------------------------------------------------------------------------


def _late_slope(train, test, features, **kw) -> float:
    """d(residual)/d(late_move) on the 2021Q1 rows, the fit held fixed."""
    a = _fit("ridge", train, test, features=features, grid=[1e-3], **kw).residual
    b = _fit(
        "ridge",
        train,
        test.assign(late_move=test["late_move"] + 1.0),
        features=features,
        grid=[1e-3],
        **kw,
    ).residual
    return float(np.mean(b - a))


def test_the_late_coefficient_is_learned_from_the_recent_rows_only():
    # Before 2020-09-26 the residual sits 1.0 higher and late_move is absent; from then on
    # late_move ~ N(2, 1) carries a slope of 0.5. Treating the absent values as a "no move" 0
    # would make late_move an era indicator and bend its slope (to about 0.12 here); learned from
    # the recent rows alone, the slope is the planted 0.5.
    world = residual_world(21, gamma=0.5, era_shift=1.0, late_mean=2.0)
    train, test = split(world, TRAIN_END, Q1_FROM, Q1_TO)
    assert train["late_move"].isna().any() and test["late_move"].notna().all()
    slope = _late_slope(train, test, ["x_signal", "late_move"], late_features=["late_move"])
    assert slope == pytest.approx(0.5, abs=0.1)


def test_late_factor_shrinks_the_late_tier_and_only_it():
    world = residual_world(22, gamma=0.5)
    train, test = split(world, TRAIN_END, Q1_FROM, Q1_TO)
    features = ["x_signal", "x_noise", "late_move"]
    slopes = [
        _late_slope(train, test, features, late_features=["late_move"], late_factor=f)
        for f in (1.0, 1e3, 1e6, 1e12)
    ]
    assert slopes[0] == pytest.approx(0.5, abs=0.1)
    assert all(abs(b) <= abs(a) + 1e-9 for a, b in zip(slopes, slopes[1:], strict=False))
    assert abs(slopes[-1]) < 0.02
    # At an infinite late penalty the model is the model without the late tier.
    without = _fit("ridge", train, test, features=["x_signal", "x_noise"], grid=[1e-3]).residual
    shrunk = _fit(
        "ridge",
        train,
        test,
        features=features,
        grid=[1e-3],
        late_features=["late_move"],
        late_factor=1e12,
    ).residual
    free = _fit(
        "ridge", train, test, features=features, grid=[1e-3], late_features=["late_move"]
    ).residual
    np.testing.assert_allclose(shrunk, without, atol=0.01)
    assert np.mean(np.abs(free - without)) > 0.2


def test_an_unknown_model_or_target_is_refused(signal):
    train, test = signal
    with pytest.raises(ValueError):
        _fit("ridge", train, test, target="place")
    with pytest.raises(ValueError):
        fm.fit_residual(
            "softmax",
            train,
            test,
            features=["x_signal"],
            grid=[1.0],
            inner_splits=2,
            embargo_days=7,
        )
