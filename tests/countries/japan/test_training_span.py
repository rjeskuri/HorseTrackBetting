"""The training-span study on a basic conditional logit (#1216; docs/feature-spec.md 1.2-1.4).

Contract pinned here (`horsetrack.countries.japan.studies.training_span`, a new module):

Constants: `ERA_START = date(2014, 6, 7)`; `SPANS = ("from_2003", "from_2014")`;
`SPAN_STARTS = {"from_2003": date(2003, 1, 1), "from_2014": ERA_START}`; `FAMILY_ID` (str);
`TICKET = 1216`; `FEATURES` (tuple of str, containing "debut"); `SpecNotFrozen` (an exception).

Frames are one row per runner with race_id, race_date (datetime64, one day per race), meeting_id,
won (bool; a dead heat has several winners), win_odds (the final Win odds) and the feature columns
named in `features`. A race's market is q = (1/O) / sum over the race of 1/O.

- `build_features(runs) -> pd.DataFrame`: runs has race_id, race_date, horse_id, finish (1 is the
  winner), won and win_odds. Returns one row per input row on runs' index with at least the
  `FEATURES` columns (float; NaN allowed where a value is undefined, e.g. a debut's last run).
  `debut` is 1.0 when the horse has no row with an earlier race_date, else 0.0. Every feature of a
  race reads only the horse's strictly earlier races: the race's own outcome and later races never
  change it, and at least one feature changes with the horse's earlier finishes.
- `plan_folds(race_date, *, scheme, first_test) -> list[SpanFold]`: race_date a Series (one per row,
  any order); scheme a `core.eval.folds.FoldScheme`; first_test a date. The `walk_forward` folds of
  race_date whose test window starts on or after first_test. `SpanFold` has `test_start` (date),
  `test_idx` (positions into race_date, sorted) and `train_idx` (dict span -> sorted positions):
  both spans get every row at least `scheme.embargo_days` before the window's first scored day and
  on or after the span's start (`SPAN_STARTS`). Both spans share the fold's one `test_idx`.
- `inner_folds(race_date, *, n_splits, embargo_days) -> list[(train_pos, valid_pos)]`: the inner
  chronological CV: n_splits validation blocks, disjoint and in date order, each contiguous in date
  (every row whose day lies inside a block's day range is in the block, so days are never split),
  the last one holding the latest day; each block's training rows are every row at least
  embargo_days before the block's first day (expanding), never empty.
- `fit_span(train, *, span, features, ridge_grid, inner_splits, embargo_days) -> SpanModel`: the
  within-race conditional logit u = ln q + f(x), ln q an offset at coefficient 1 (never a fitted
  column). span "from_2003" adds the column `era_x_ln_q` = era * ln q, where era flags the
  pre-reform races: 1 when race_date < ERA_START, else 0. So a post-reform race is predicted in the
  same form by both spans (ln q at 1 plus f(x)), and the old market's own slope, 1 +
  coefficients["era_x_ln_q"], stays in the pre-reform rows. "from_2014" has no era column and
  refuses (ValueError) a training row before ERA_START. Features are standardised on the
  training rows (NaN ignored, then filled; a row with missing values is still predicted). The
  penalty is the grid value with the lowest inner-CV loss (`inner_folds` on the training rows).
  `SpanModel` has `span`, `columns` (tuple of the fitted column names: every feature,
  `era_x_ln_q` iff from_2003, never `ln_q`), `coefficients` (dict column -> coefficient per raw,
  unstandardised unit), `ridge` (the chosen grid value), `cv_loss` (dict grid value -> mean inner
  validation winner log loss), `center` and `scale` (dict feature -> the training rows' mean and
  standard deviation) and `predict(frame) -> np.ndarray` (one probability per row in frame's
  order, summing to 1 within each race, depending on a race's own rows only).
- `race_losses(pred) -> pd.DataFrame`: pred has race_id, race_date, meeting_id, won, q, p_from_2003,
  p_from_2014. Indexed by race_id, one row per race, with meeting_id, quarter ("2015Q1") and
  ll_market, ll_from_2003, ll_from_2014: the winner log loss -(1/k) sum ln p over the race's k
  winners.
- `paired_table(losses, *, n_boot, level, seed) -> pd.DataFrame`: one row per comparison (model,
  baseline) in (from_2003, market), (from_2014, market), (from_2003, from_2014) and per period
  ("all" and each quarter), with columns model, baseline, period, races, meetings, gain (the mean
  over the period's races of ll_baseline - ll_model: positive when the model is better) and lo, hi
  (from `core.eval.bootstrap.paired_bootstrap` on those per-race gains over meeting_id).
- `verdict(table) -> str`: reads the (from_2003, from_2014, "all") row: "from_2003" when lo > 0,
  "from_2014" when hi < 0, else "no difference".
- `return_table(pred, *, min_edge, n_boot, level, seed) -> pd.DataFrame`: the secondary read. One
  row per span (column model), with bets, return_per_100, lo, hi. The frozen rule: a flat ¥100 on
  every runner with p_<span> * win_odds >= min_edge, paid 100 * win_odds when it wins, else 0;
  return_per_100 is the mean over the bets; lo, hi are `paired_bootstrap` on the per-bet returns
  (indexed by pred's row labels) over meeting_id. No bet: bets 0, return_per_100 and lo, hi NaN.
- `build_spec(*, features, folds, first_test, ridge_grid, inner_splits, bootstrap, min_edge)`: the
  pre-registered spec, plain JSON: the arguments under their own names (features and ridge_grid as
  lists, folds the FoldScheme mapping, first_test an ISO date) plus family_id, ticket, era_start
  ("2014-06-07") and spans ({"from_2003": "2003-01-01", "from_2014": "2014-06-07"}).
- `score_study(frame, *, spec, registry, git_sha) -> StudyResult`: refuses with `SpecNotFrozen`,
  before reading any outcome or appending anything, unless `registry.frozen_spec(FAMILY_ID)` equals
  spec. Then plans the folds, fits both spans per fold and scores them on the fold's test races.
  StudyResult has `predictions` (one row per test runner on frame's index: race_id, race_date,
  meeting_id, won, win_odds, q, fold (the fold's test_start, ISO), p_from_2003, p_from_2014),
  `losses` (`race_losses`), `table` (`paired_table` with spec's bootstrap), `returns`
  (`return_table` with spec's min_edge and bootstrap) and `verdict`. It appends exactly one
  registry record per fold x span whose params hold "span" and "fold" (the ISO test_start), each
  with a FoldMetric "gain_vs_market": the mean over the fold's races of ll_market - ll_<span>, n the
  fold's races. It writes no file but the registry.

Not pinned: the form features beyond `debut`, missing-value flags, the CV loss's pooling, record
fields beyond those named, the real run (store reads, reports). Expected values come from planted
synthetic worlds, hand computation or the shared `paired_bootstrap` call.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import FoldScheme
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import training_span as ts

from training_span_synth import ERA, make_world, market_q, weekend_days, within_race_slope

SCHEME = {
    "unit": "quarter",
    "test_length": 1,
    "step": 1,
    "min_train": 4,
    "window": "expanding",
    "embargo_days": 7,
    "anchor_month": 1,
}
GRID = [0.01, 1e8]
BOOT = {"n_boot": 200, "level": 0.95, "seed": 7}
FEATS = ("x_signal", "x_noise")


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _fit(train, span, grid=GRID):
    return ts.fit_span(
        train, span=span, features=FEATS, ridge_grid=grid, inner_splits=2, embargo_days=7
    )


def _days(values) -> np.ndarray:
    return pd.to_datetime(pd.Series(values)).dt.normalize().to_numpy().astype("datetime64[D]")


# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------


def test_constants_name_the_two_spans_and_the_reform_date():
    assert ts.ERA_START == date(2014, 6, 7)
    assert tuple(ts.SPANS) == ("from_2003", "from_2014")
    assert ts.SPAN_STARTS == {"from_2003": date(2003, 1, 1), "from_2014": date(2014, 6, 7)}
    assert ts.TICKET == 1216
    assert "debut" in ts.FEATURES


# ---------------------------------------------------------------------------------------------
# Folds: both spans scored on one test set, each trained on its own span, embargo kept
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "first_test, starts",
    [
        (
            date(2015, 1, 1),
            [date(2015, 1, 1), date(2015, 4, 1), date(2015, 7, 1), date(2015, 10, 1)],
        ),
        (date(2015, 7, 1), [date(2015, 7, 1), date(2015, 10, 1)]),
    ],
)
def test_plan_folds_share_test_rows_and_train_each_span_on_its_own_years(first_test, starts):
    rng = np.random.default_rng(3)
    days = weekend_days(date(2002, 10, 1), date(2002, 12, 31)) + weekend_days(
        date(2012, 1, 1), date(2015, 12, 31)
    )
    dates = pd.Series(pd.to_datetime([d.isoformat() for d in days for _ in range(2)]))
    dates = dates.iloc[rng.permutation(len(dates))]
    dates.index = 5000 + rng.permutation(len(dates))  # labels are not positions
    day = _days(dates)

    folds = ts.plan_folds(dates, scheme=FoldScheme(**SCHEME), first_test=first_test)

    assert [f.test_start for f in folds] == starts
    for fold in folds:
        start = np.datetime64(fold.test_start, "D")
        end = np.datetime64((pd.Timestamp(fold.test_start) + pd.DateOffset(months=3)).date(), "D")
        expected_test = np.flatnonzero((day >= start) & (day < end))
        assert np.array_equal(np.sort(fold.test_idx), expected_test)
        cut = day[expected_test].min() - np.timedelta64(7, "D")
        for span, first in ts.SPAN_STARTS.items():
            expected = np.flatnonzero((day <= cut) & (day >= np.datetime64(first, "D")))
            assert np.array_equal(np.sort(fold.train_idx[span]), expected), span
            assert not set(day[fold.train_idx[span]]) & set(day[fold.test_idx])  # no shared day
        old = day[fold.train_idx["from_2003"]]
        assert (old < np.datetime64(ERA, "D")).any()  # the long span reaches back before 2014
        assert (old >= np.datetime64("2003-01-01")).all()  # 2002 rows are in neither span
        assert (day[fold.train_idx["from_2014"]] >= np.datetime64(ERA, "D")).all()


@pytest.mark.parametrize("n_splits", [2, 3, 4])
def test_inner_folds_are_chronological_contiguous_and_embargoed(n_splits):
    rng = np.random.default_rng(n_splits)
    days = weekend_days(date(2013, 1, 1), date(2014, 12, 31))
    dates = pd.Series(pd.to_datetime([d.isoformat() for d in days for _ in range(3)]))
    dates = dates.iloc[rng.permutation(len(dates))].reset_index(drop=True)
    day = _days(dates)

    splits = ts.inner_folds(dates, n_splits=n_splits, embargo_days=7)

    assert len(splits) == n_splits
    previous_end = None
    for train, valid in splits:
        valid = np.asarray(valid)
        lo, hi = day[valid].min(), day[valid].max()
        assert np.array_equal(np.sort(valid), np.flatnonzero((day >= lo) & (day <= hi)))
        expected_train = np.flatnonzero(day <= lo - np.timedelta64(7, "D"))
        assert len(expected_train) > 0
        assert np.array_equal(np.sort(np.asarray(train)), expected_train)
        if previous_end is not None:
            assert lo > previous_end
        previous_end = hi
    assert previous_end == day.max()


# ---------------------------------------------------------------------------------------------
# The fit: offset fixed at 1, era x ln q only on the long span, recovered slope change
# ---------------------------------------------------------------------------------------------

SLOPE_WORLDS = [  # (beta_pre, coef per raw unit of x_signal); beta_post is 1 in both
    (1.6, 0.25),
    (0.7, -0.3),
]


@pytest.fixture(scope="module", params=SLOPE_WORLDS, ids=["steeper-before", "flatter-before"])
def slope_case(request):
    beta_pre, coef = request.param
    kwargs = dict(beta_pre=beta_pre, coef_pre=coef, coef_post=coef, x_mean=1.0, x_sd=2.0)
    world = make_world(11, **kwargs)
    fresh = make_world(12, start=date(2013, 1, 1), end=date(2016, 6, 30), **kwargs)
    post = world[world["race_date"] >= pd.Timestamp(ERA)]
    return {
        "beta_pre": beta_pre,
        "coef": coef,
        "m03": _fit(world, "from_2003"),
        "m14": _fit(post, "from_2014"),
        "fresh": fresh,
    }


def test_columns_carry_the_era_term_on_the_long_span_only(slope_case):
    m03, m14 = slope_case["m03"], slope_case["m14"]
    assert m03.span == "from_2003" and m14.span == "from_2014"
    assert "era_x_ln_q" in m03.columns
    assert "era_x_ln_q" not in m14.columns
    for model in (m03, m14):
        assert "ln_q" not in model.columns
        assert set(FEATS) <= set(model.columns)
        assert set(model.coefficients) == set(model.columns)


def test_era_term_recovers_the_planted_slope_change_and_feature_effect(slope_case):
    m03 = slope_case["m03"]
    assert m03.coefficients["era_x_ln_q"] == pytest.approx(slope_case["beta_pre"] - 1.0, abs=0.12)
    assert m03.coefficients["x_signal"] == pytest.approx(slope_case["coef"], abs=0.06)
    assert m03.coefficients["x_noise"] == pytest.approx(0.0, abs=0.06)


def test_offset_enters_at_one_so_post_reform_races_keep_the_market_slope(slope_case):
    """ln p - ln q has no within-race slope on ln q unless the era term supplies one, and it does
    so only on pre-reform rows: a fitted ln q column, or an era flag on post-reform rows, would
    show the planted old-market slope change on the post-reform races too."""
    fresh = slope_case["fresh"]
    lnq = np.log(market_q(fresh["win_odds"], fresh["race_id"]).to_numpy())
    race = fresh["race_id"].to_numpy()
    post = (fresh["race_date"] >= pd.Timestamp(ERA)).to_numpy()
    p14 = slope_case["m14"].predict(fresh[post])
    p03 = slope_case["m03"].predict(fresh)
    change = slope_case["beta_pre"] - 1.0
    assert within_race_slope(np.log(p14) - lnq[post], lnq[post], race[post]) == pytest.approx(
        0.0, abs=0.1
    )
    assert within_race_slope(np.log(p03[post]) - lnq[post], lnq[post], race[post]) == pytest.approx(
        0.0, abs=0.1
    )
    assert within_race_slope(
        np.log(p03[~post]) - lnq[~post], lnq[~post], race[~post]
    ) == pytest.approx(change, abs=0.12)


def _one_race(day: str) -> pd.DataFrame:
    q = np.array([0.3, 0.2, 0.15, 0.1, 0.1, 0.08, 0.04, 0.03])
    return pd.DataFrame(
        {
            "race_id": "solo",
            "race_date": pd.Timestamp(day),
            "meeting_id": "solo-m",
            "won": [False, True] + [False] * 6,
            "win_odds": 0.8 / q,
            "x_signal": [3.0, -1.0, 0.5, 2.0, -2.5, 1.0, 0.0, 4.0],
            "x_noise": 0.0,
        }
    )


def _softmax(u: np.ndarray) -> np.ndarray:
    e = np.exp(u - u.max())
    return e / e.sum()


def test_era_flags_races_before_2014_06_07_in_the_long_span_predictions(slope_case):
    m03, m14 = slope_case["m03"], slope_case["m14"]
    p = {
        d: m03.predict(_one_race(d))
        for d in ("2010-03-06", "2014-06-06", "2014-06-07", "2016-05-01")
    }
    np.testing.assert_allclose(p["2014-06-06"], p["2010-03-06"], rtol=1e-12)  # era on
    np.testing.assert_allclose(p["2014-06-07"], p["2016-05-01"], rtol=1e-12)  # era off
    assert np.abs(p["2014-06-07"] - p["2014-06-06"]).max() > 1e-3
    # Per raw unit, a race's centring is a constant that cancels within the race: a post-reform
    # race is ln q + f(x); a pre-reform one adds era_x_ln_q * ln q.
    race = _one_race("2016-05-01")
    lnq = np.log(market_q(race["win_odds"], race["race_id"]).to_numpy())
    c = m03.coefficients
    fx = sum(c[f] * race[f].to_numpy() for f in FEATS)
    np.testing.assert_allclose(p["2016-05-01"], _softmax(lnq + fx), rtol=1e-8)
    np.testing.assert_allclose(
        p["2010-03-06"], _softmax((1.0 + c["era_x_ln_q"]) * lnq + fx), rtol=1e-8
    )
    for probs in p.values():
        assert probs.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(
        m14.predict(_one_race("2014-06-07")), m14.predict(_one_race("2016-05-01")), rtol=1e-12
    )


def test_short_span_refuses_a_pre_reform_training_row():
    world = make_world(5, start=date(2014, 5, 1), end=date(2015, 6, 30), coef_post=0.3)
    with pytest.raises(ValueError):
        _fit(world, "from_2014")  # holds races of 2014-05 and 2014-06-01


# ---------------------------------------------------------------------------------------------
# Learned transforms from training rows only; the penalty from inner CV on a frozen grid
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("x_mean, x_sd", [(3.0, 2.0), (-5.0, 0.5)])
def test_standardisation_reads_training_rows_and_missing_rows_are_still_predicted(x_mean, x_sd):
    world = make_world(
        21,
        start=date(2014, 6, 7),
        end=date(2016, 6, 30),
        coef_post=0.4 / x_sd,
        x_mean=x_mean,
        x_sd=x_sd,
    )
    rng = np.random.default_rng(22)
    world.loc[rng.random(len(world)) < 0.1, "x_signal"] = np.nan
    cut = pd.Timestamp("2016-01-01")
    train, test = world[world["race_date"] < cut], world[world["race_date"] >= cut].copy()

    model = _fit(train, "from_2014")

    assert model.center["x_signal"] == pytest.approx(np.nanmean(train["x_signal"]), rel=1e-9)
    assert model.scale["x_signal"] == pytest.approx(np.nanstd(train["x_signal"]), rel=0.02)
    assert model.center["x_noise"] == pytest.approx(train["x_noise"].mean(), rel=1e-9, abs=1e-12)

    races = test["race_id"].unique()
    keep = test["race_id"].isin(races[:20]).to_numpy()
    shifted = test.copy()
    shifted.loc[~keep, "x_signal"] = shifted.loc[~keep, "x_signal"] * 50 + 1000  # other races
    blank = races[0]
    for frame in (test, shifted):
        frame.loc[frame["race_id"] == blank, list(FEATS)] = np.nan
    p_test, p_shifted = model.predict(test), model.predict(shifted)
    np.testing.assert_allclose(p_test[keep], p_shifted[keep], rtol=1e-10)
    np.testing.assert_allclose(model.predict(test[keep]), p_test[keep], rtol=1e-10)
    assert np.isfinite(p_test).all()
    sums = pd.Series(p_test).groupby(test["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, rtol=1e-9)


@pytest.mark.parametrize("grid", [[0.5, 1e9], [1e9, 0.5], [1e9, 3.0, 1e4]])
def test_penalty_is_the_inner_cv_minimum_on_the_frozen_grid(grid):
    world = make_world(31, start=date(2014, 6, 7), end=date(2015, 12, 31), coef_post=1.0)
    model = _fit(world, "from_2014", grid=grid)
    assert set(model.cv_loss) == set(grid)
    assert model.ridge in grid
    assert model.ridge == min(grid, key=lambda r: model.cv_loss[r])
    assert model.ridge == min(grid)  # a strong planted effect: the near-zero fit loses
    assert model.cv_loss[min(grid)] < model.cv_loss[1e9]


# ---------------------------------------------------------------------------------------------
# The metric: per-race winner log loss, paired, meeting-clustered, by quarter; the verdict
# ---------------------------------------------------------------------------------------------


def _hand_pred() -> pd.DataFrame:
    rows = [  # race, date, meeting, q, p_from_2003, p_from_2014, won
        ("a", "2015-01-10", "m1", 0.5, 0.6, 0.4, False),
        ("a", "2015-01-10", "m1", 0.3, 0.3, 0.4, True),
        ("a", "2015-01-10", "m1", 0.2, 0.1, 0.2, False),
        ("b", "2015-02-14", "m2", 0.1, 0.25, 0.1, True),  # a dead heat
        ("b", "2015-02-14", "m2", 0.2, 0.25, 0.1, False),
        ("b", "2015-02-14", "m2", 0.3, 0.25, 0.4, True),
        ("b", "2015-02-14", "m2", 0.4, 0.25, 0.4, False),
        ("c", "2015-04-11", "m3", 0.7, 0.9, 0.5, False),
        ("c", "2015-04-11", "m3", 0.3, 0.1, 0.5, True),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["race_id", "race_date", "meeting_id", "q", "p_from_2003", "p_from_2014", "won"],
    )
    frame["race_date"] = pd.to_datetime(frame["race_date"])
    frame["win_odds"] = 0.8 / frame["q"]
    frame.index = [40, 7, 13, 99, 2, 61, 5, 18, 30]
    return frame.iloc[[3, 0, 8, 1, 5, 2, 7, 4, 6]]  # rows not grouped by race


def test_race_losses_average_a_dead_heat_and_label_quarters():
    losses = ts.race_losses(_hand_pred())
    ln = math.log
    expected = {
        "a": ("m1", "2015Q1", -ln(0.3), -ln(0.3), -ln(0.4)),
        "b": ("m2", "2015Q1", -(ln(0.1) + ln(0.3)) / 2, -ln(0.25), -(ln(0.1) + ln(0.4)) / 2),
        "c": ("m3", "2015Q2", -ln(0.3), -ln(0.1), -ln(0.5)),
    }
    assert sorted(losses.index) == ["a", "b", "c"]
    for race, (meeting, quarter, market, long, short) in expected.items():
        row = losses.loc[race]
        assert row["meeting_id"] == meeting and row["quarter"] == quarter
        assert row["ll_market"] == pytest.approx(market, rel=1e-12)
        assert row["ll_from_2003"] == pytest.approx(long, rel=1e-12)
        assert row["ll_from_2014"] == pytest.approx(short, rel=1e-12)


def _hand_losses(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 48
    ids = [f"r{i:03d}" for i in rng.permutation(n)]
    return pd.DataFrame(
        {
            "meeting_id": [f"m{i % 11}" for i in range(n)],
            "quarter": ["2015Q1" if i < 30 else "2015Q2" for i in range(n)],
            "ll_market": rng.uniform(1.0, 3.0, n),
            "ll_from_2003": rng.uniform(0.9, 3.1, n),
            "ll_from_2014": rng.uniform(0.8, 2.9, n),
        },
        index=pd.Index(ids, name="race_id"),
    )


@pytest.mark.parametrize("seed", [1, 2])
def test_paired_table_gains_and_meeting_clustered_bounds(seed):
    losses = _hand_losses(seed)
    table = ts.paired_table(losses, **BOOT)
    pairs = [("from_2003", "market"), ("from_2014", "market"), ("from_2003", "from_2014")]
    periods = ["all", "2015Q1", "2015Q2"]
    assert len(table) == len(pairs) * len(periods)
    for model, baseline in pairs:
        for period in periods:
            rows = table[
                (table["model"] == model)
                & (table["baseline"] == baseline)
                & (table["period"] == period)
            ]
            assert len(rows) == 1
            row = rows.iloc[0]
            sub = losses if period == "all" else losses[losses["quarter"] == period]
            gain = sub[f"ll_{baseline}"] - sub[f"ll_{model}"]
            iv = paired_bootstrap(gain, sub["meeting_id"], **BOOT)
            assert row["races"] == len(sub)
            assert row["meetings"] == sub["meeting_id"].nunique()
            assert row["gain"] == pytest.approx(gain.mean(), rel=1e-12)
            assert row["lo"] == pytest.approx(iv.lo, rel=1e-12)
            assert row["hi"] == pytest.approx(iv.hi, rel=1e-12)


def _verdict_table(lo: float, hi: float) -> pd.DataFrame:
    rows = [  # decoys first: other comparisons and periods point the other way
        ("from_2003", "market", "all", -0.5, -0.4),
        ("from_2014", "market", "all", 0.4, 0.5),
        ("from_2003", "from_2014", "2015Q1", -hi - 1, -lo - 1),
        ("from_2003", "from_2014", "all", lo, hi),
        ("from_2003", "from_2014", "2015Q2", hi + 1, hi + 2),
    ]
    table = pd.DataFrame(rows, columns=["model", "baseline", "period", "lo", "hi"])
    table["gain"] = (table["lo"] + table["hi"]) / 2
    table["races"], table["meetings"] = 100, 20
    return table


@pytest.mark.parametrize(
    "lo, hi, expected",
    [
        (0.01, 0.03, "from_2003"),
        (1e-6, 0.2, "from_2003"),
        (-0.03, -0.001, "from_2014"),
        (-0.3, -1e-6, "from_2014"),
        (-0.01, 0.02, "no difference"),
        (0.0, 0.02, "no difference"),
        (-0.02, 0.0, "no difference"),
    ],
)
def test_verdict_picks_the_span_whose_interval_excludes_zero(lo, hi, expected):
    assert ts.verdict(_verdict_table(lo, hi)) == expected


# ---------------------------------------------------------------------------------------------
# The secondary read: return per ¥100 at the final price on the frozen flat rule
# ---------------------------------------------------------------------------------------------


def _return_pred() -> pd.DataFrame:
    rows = [  # race, meeting, win_odds, p_from_2003, p_from_2014, won
        ("a", "m1", 2.0, 0.60, 0.40, True),
        ("a", "m1", 4.0, 0.30, 0.35, False),
        ("a", "m1", 8.0, 0.10, 0.25, False),
        ("b", "m1", 3.0, 0.30, 0.50, False),
        ("b", "m1", 5.0, 0.30, 0.20, True),
        ("b", "m1", 2.5, 0.40, 0.30, False),
        ("c", "m2", 10.0, 0.15, 0.05, True),
        ("c", "m2", 1.5, 0.85, 0.95, False),
        ("d", "m3", 6.0, 0.25, 0.10, True),
        ("d", "m3", 1.8, 0.75, 0.90, False),
    ]
    frame = pd.DataFrame(
        rows, columns=["race_id", "meeting_id", "win_odds", "p_from_2003", "p_from_2014", "won"]
    )
    frame["race_date"] = pd.Timestamp("2015-03-07")
    frame["q"] = market_q(frame["win_odds"], frame["race_id"])
    frame.index = 700 + np.arange(len(frame))[::-1]
    return frame


@pytest.mark.parametrize("min_edge", [1.1, 1.3, 1.45])  # no edge sits on a threshold
def test_return_table_flat_rule_at_the_final_price(min_edge):
    pred = _return_pred()
    table = ts.return_table(pred, min_edge=min_edge, **BOOT).set_index("model")
    assert set(table.index) == set(ts.SPANS)
    for span in ts.SPANS:
        edge = pred[f"p_{span}"] * pred["win_odds"]
        bets = pred[edge >= min_edge]
        paid = pd.Series(np.where(bets["won"], 100.0 * bets["win_odds"], 0.0), index=bets.index)
        row = table.loc[span]
        assert row["bets"] == len(bets) > 0
        assert row["return_per_100"] == pytest.approx(paid.mean(), rel=1e-12)
        iv = paired_bootstrap(paid, bets["meeting_id"], **BOOT)
        assert row["lo"] == pytest.approx(iv.lo, rel=1e-12)
        assert row["hi"] == pytest.approx(iv.hi, rel=1e-12)


def test_return_table_without_a_bet_reports_none():
    table = ts.return_table(_return_pred(), min_edge=50.0, **BOOT).set_index("model")
    for span in ts.SPANS:
        assert table.loc[span, "bets"] == 0
        assert math.isnan(table.loc[span, "return_per_100"])


# ---------------------------------------------------------------------------------------------
# Features: debut exactly, and every feature reads the horse's earlier races only
# ---------------------------------------------------------------------------------------------

HAND_DATES = {"r1": "2014-01-05", "r2": "2014-02-02", "r3": "2014-03-02", "r4": "2014-04-06"}
BASE_ORDER = {"r1": "ABC", "r2": "ADB", "r3": "CAED", "r4": "EBA"}
HAND_DEBUT = {"r1": "ABC", "r2": "D", "r3": "E", "r4": ""}


def _hand_runs(order: dict, odds_scale: float = 1.0) -> pd.DataFrame:
    rows = []
    for race, horses in order.items():
        for place, horse in enumerate(horses, start=1):
            rows.append(
                {
                    "race_id": race,
                    "race_date": pd.Timestamp(HAND_DATES[race]),
                    "horse_id": horse,
                    "finish": float(place),
                    "won": place == 1,
                    "win_odds": odds_scale * (1.5 + 2.0 * place),
                    "label": f"{race}:{horse}",
                }
            )
    frame = pd.DataFrame(rows).set_index("label")
    return frame.sample(frac=1.0, random_state=4)  # rows in no particular order


def test_build_features_flags_debuts_and_reads_earlier_races_only():
    base = _hand_runs(BASE_ORDER)
    features = ts.build_features(base)
    assert set(features.index) == set(base.index)
    assert set(ts.FEATURES) <= set(features.columns)
    for label in base.index:
        race, horse = label.split(":")
        assert features.loc[label, "debut"] == (1.0 if horse in HAND_DEBUT[race] else 0.0), label

    cols = list(ts.FEATURES)
    later = _hand_runs({**BASE_ORDER, "r3": "DEAC", "r4": "AEB"}, odds_scale=3.0)
    later.loc[later["race_id"].isin(["r1", "r2"]), "win_odds"] = base["win_odds"]
    upto_r3 = [label for label in base.index if not label.startswith("r4")]
    pd.testing.assert_frame_equal(
        ts.build_features(later).loc[upto_r3, cols], features.loc[upto_r3, cols]
    )

    earlier = _hand_runs({**BASE_ORDER, "r1": "CBA", "r2": "DBA"})
    changed = ts.build_features(earlier)
    pd.testing.assert_frame_equal(
        changed.loc[["r1:A", "r1:B", "r1:C"], cols], features.loc[["r1:A", "r1:B", "r1:C"], cols]
    )
    a_row = changed.loc["r3:A", cols].to_numpy(dtype=float)
    a_base = features.loc["r3:A", cols].to_numpy(dtype=float)
    assert not np.allclose(a_row, a_base, equal_nan=True)  # A's earlier wins became losses


# ---------------------------------------------------------------------------------------------
# The study: frozen spec, one scored test set for both spans, records per fold x span
# ---------------------------------------------------------------------------------------------


def _spec(**changes) -> dict:
    args = dict(
        features=list(FEATS),
        folds=SCHEME,
        first_test="2015-01-01",
        ridge_grid=[0.1, 1e6],
        inner_splits=2,
        bootstrap=BOOT,
        min_edge=1.2,
    )
    args.update(changes)
    return ts.build_spec(**args)


def test_build_spec_is_plain_json_and_names_everything_it_freezes(tmp_path):
    spec = _spec()
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == ts.FAMILY_ID
    assert spec["ticket"] == 1216
    assert spec["era_start"] == "2014-06-07"
    assert spec["spans"] == {"from_2003": "2003-01-01", "from_2014": "2014-06-07"}
    assert spec["features"] == list(FEATS)
    assert spec["folds"] == SCHEME
    assert spec["first_test"] == "2015-01-01"
    assert spec["ridge_grid"] == [0.1, 1e6]
    assert spec["inner_splits"] == 2
    assert spec["bootstrap"] == BOOT
    assert spec["min_edge"] == 1.2
    assert _spec() == spec
    for change in (
        {"ridge_grid": [1.0, 1e6]},
        {"first_test": "2015-04-01"},
        {"min_edge": 1.5},
        {"features": ["x_signal"]},
    ):
        assert _spec(**change) != spec
    registry = _registry(tmp_path)
    first = registry.freeze_family(ts.FAMILY_ID, spec)
    assert registry.freeze_family(ts.FAMILY_ID, _spec()) == first


def _study_world() -> pd.DataFrame:
    """x_signal helps one way before the reform and the other way after it: pooling the eras
    hurts, so the short span must win on the later races."""
    world = make_world(41, coef_pre=-0.5, coef_post=0.5, x_sd=2.0)
    test_races = world.loc[world["race_date"] >= pd.Timestamp("2015-01-01"), "race_id"].unique()
    world.loc[world["race_id"] == test_races[3], list(FEATS)] = np.nan  # a whole race missing
    partial = np.flatnonzero((world["race_id"] == test_races[40]).to_numpy())[:3]
    world.iloc[partial, world.columns.get_loc("x_signal")] = np.nan  # part of a field missing
    rng = np.random.default_rng(42)
    train_rows = (world["race_date"] < pd.Timestamp("2015-01-01")).to_numpy()
    world.loc[train_rows & (rng.random(len(world)) < 0.05), "x_noise"] = np.nan
    return world.drop(columns=["q_true"])


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    frame = _study_world()
    spec = _spec()
    registry = _registry(tmp_path_factory.mktemp("study"))
    registry.freeze_family(ts.FAMILY_ID, spec)
    result = ts.score_study(frame, spec=spec, registry=registry, git_sha="0" * 40)
    return {"frame": frame, "spec": spec, "registry": registry, "result": result}


FOLD_STARTS = ["2015-01-01", "2015-04-01", "2015-07-01", "2015-10-01"]


def test_both_spans_are_scored_on_the_same_later_races_none_dropped(study):
    frame, result = study["frame"], study["result"]
    pred, losses = result.predictions, result.losses
    test_rows = frame.index[frame["race_date"] >= pd.Timestamp("2015-01-01")]
    assert set(pred.index) == set(test_rows)
    assert sorted(pred["fold"].unique()) == FOLD_STARTS
    np.testing.assert_allclose(
        pred["q"].to_numpy(), market_q(pred["win_odds"], pred["race_id"]).to_numpy(), rtol=1e-9
    )
    for span in ts.SPANS:
        p = pred[f"p_{span}"]
        assert np.isfinite(p).all() and (p > 0).all()
        sums = p.groupby(pred["race_id"].to_numpy()).sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0, rtol=1e-9)
    test_races = set(frame.loc[test_rows, "race_id"])
    assert set(losses.index) == test_races
    for col in ("ll_market", "ll_from_2003", "ll_from_2014"):
        assert np.isfinite(losses[col].to_numpy(dtype=float)).all(), col
    assert sorted(losses["quarter"].unique()) == ["2015Q1", "2015Q2", "2015Q3", "2015Q4"]


def test_the_era_world_verdict_is_the_short_span(study):
    result = study["result"]
    table = result.table
    head = table[
        (table["model"] == "from_2003")
        & (table["baseline"] == "from_2014")
        & (table["period"] == "all")
    ].iloc[0]
    assert head["hi"] < 0
    assert result.verdict == "from_2014"
    short = table[
        (table["model"] == "from_2014")
        & (table["baseline"] == "market")
        & (table["period"] == "all")
    ].iloc[0]
    assert short["lo"] > 0  # the post-reform effect is real and the short span finds it
    assert set(table["period"]) == {"all", "2015Q1", "2015Q2", "2015Q3", "2015Q4"}
    expected = ts.paired_table(result.losses, **BOOT)
    pd.testing.assert_frame_equal(
        table.sort_values(["model", "baseline", "period"]).reset_index(drop=True),
        expected.sort_values(["model", "baseline", "period"]).reset_index(drop=True),
    )


def test_returns_follow_the_frozen_rule(study):
    result = study["result"]
    expected = ts.return_table(result.predictions, min_edge=study["spec"]["min_edge"], **BOOT)
    pd.testing.assert_frame_equal(
        result.returns.set_index("model").sort_index(), expected.set_index("model").sort_index()
    )


def test_one_registry_record_per_fold_and_span(study):
    result, registry = study["result"], study["registry"]
    runs = [r for r in registry.records(ts.FAMILY_ID) if "fold" in r.params]
    keys = sorted((r.params["fold"], r.params["span"]) for r in runs)
    assert keys == sorted((f, s) for f in FOLD_STARTS for s in ts.SPANS)
    pred, losses = result.predictions, result.losses
    for run in runs:
        assert run.ticket == 1216
        races = pred.loc[pred["fold"] == run.params["fold"], "race_id"].unique()
        gain = losses.loc[races, "ll_market"] - losses.loc[races, f"ll_{run.params['span']}"]
        metric = [m for m in run.metrics if m.metric == "gain_vs_market"]
        assert len(metric) == 1
        assert metric[0].value == pytest.approx(gain.mean(), rel=1e-9)
        assert metric[0].n == len(races)


@pytest.mark.parametrize("flip_from", FOLD_STARTS)
def test_predictions_never_read_the_test_outcomes(study, tmp_path, flip_from):
    # Every winner on or after one fold's test_start moves seat. That fold and every earlier one
    # must predict exactly as before (none may read its own or a later fold's outcomes); a later
    # fold trains on the moved winners, so it must change (the outcomes do reach the fit).
    frame = study["frame"].copy()
    test = np.flatnonzero((frame["race_date"] >= pd.Timestamp(flip_from)).to_numpy())
    won = frame["won"].to_numpy().copy()
    won[test] = np.roll(won[test].reshape(-1, 8), 1, axis=1).ravel()  # each winner moves seat
    assert (won != frame["won"].to_numpy()).any()
    frame["won"] = won
    registry = _registry(tmp_path)
    registry.freeze_family(ts.FAMILY_ID, study["spec"])
    flipped = ts.score_study(frame, spec=study["spec"], registry=registry, git_sha="0" * 40)
    base = study["result"].predictions
    assert set(flipped.predictions.index) == set(base.index)
    for fold in FOLD_STARTS:
        rows = base.index[base["fold"] == fold]
        assert len(rows) > 0
        for span in ts.SPANS:
            new = flipped.predictions.loc[rows, f"p_{span}"].to_numpy()
            old = base.loc[rows, f"p_{span}"].to_numpy()
            if fold <= flip_from:
                np.testing.assert_allclose(new, old, rtol=1e-10, err_msg=f"{fold} {span}")
            else:
                assert np.abs(new - old).max() > 1e-6, (fold, span)


def test_scoring_refuses_an_unfrozen_or_changed_spec(tmp_path):
    frame = make_world(51, start=date(2014, 1, 1), end=date(2015, 6, 30))
    spec = _spec()
    registry = _registry(tmp_path)
    with pytest.raises(ts.SpecNotFrozen):
        ts.score_study(frame, spec=spec, registry=registry, git_sha="0" * 40)
    assert registry.records() == []
    registry.freeze_family(ts.FAMILY_ID, spec)
    with pytest.raises(ts.SpecNotFrozen):
        ts.score_study(frame, spec=_spec(min_edge=2.0), registry=registry, git_sha="0" * 40)
    assert registry.records() == []
