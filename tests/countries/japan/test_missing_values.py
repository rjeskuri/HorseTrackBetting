"""The missing-value study: the fill per family, chosen by test (#1215; docs/feature-spec.md 1.2).

Contract pinned here (`horsetrack.countries.japan.studies.missing_values`, a new module):

Constants: `FAMILY_ID` (str); `TICKET = 1215`; `FLAG_SUFFIX` (str: a filled column `c` gets the
flag column `c + FLAG_SUFFIX`); `BASELINES == ("market", "calibration", "flags")` (spec 1.2 step 4:
market only p = q, a fitted market calibration, market plus the family's missingness flags; the
fourth baseline, market plus the family's values and flags, is each menu fill);
`DEV_QUARTERS` (the pre-registered development quarters, "YYYYQn", sorted, spanning the
2014-06-07 reform, the Team-Nave start 2020-09-26 and recent years, before the holdout of
2026-11-28); `SpecNotFrozen` (an exception). The menu options are `features.registry.Fill`.

- `fit_fill(train, columns, method, *, neutral=None)` -> an object with `transform(frame)`: the
  fill's statistic is fitted on `train`'s rows only; `transform` returns a new frame on `frame`'s
  index with each column filled and, for every method but NATIVE_NAN, its flag column (true
  exactly where the value was missing). FOLD_MEAN: the training mean; MEDIAN: the training
  median; RACE_MEAN: the mean of the present values of the runner's race in `frame` (`race_id`),
  the training median when the whole race is missing; NEUTRAL: `neutral[column]` (a column
  without one is refused, ValueError or KeyError); NATIVE_NAN: values untouched, NaN kept. The
  inputs are never modified. A method outside the menu is a ValueError.
- `coverage_panel(frame, columns, *, by)`: one row per value of `frame[by]` and feature, columns
  `by`, feature, rows, missing, missing_share, races, whole_race (races of the group whose every
  runner misses the feature), partial_race (races where some but not all miss it).
- `outer_folds(race_date, *, quarters, embargo_days)` -> one fold per quarter with `quarter`,
  `test_idx` (positions of the rows inside the quarter) and `train_idx` (positions of every row at
  least `embargo_days` before the quarter's first day: expanding, never a day of or after the
  quarter), so races and days are never split.
- `race_losses(pred, variants)`: pred one row per runner with race_id, race_date, meeting_id, won,
  q, missing (bool) and `p_<v>` per variant. Indexed by race_id: meeting_id, quarter ("2015Q1"),
  missing (any runner of the race missing), ll_market and `ll_<v>`: the winner log loss
  -(1/k) sum ln p over the race's k winners (a dead heat averaged). A variant without a finite
  probability for a runner is refused (ValueError): no variant gains by dropping races.
- `paired_table(losses, variants, *, n_boot, level, seed)`: one row per variant x period ("all"
  and each quarter) x subset ("all", "with_missing", "without_missing"), columns variant, period,
  subset, races, meetings, gain (mean over the rows' races of ll_market - ll_<v>), lo, hi
  (`core.eval.bootstrap.paired_bootstrap` of those per-race gains over meeting_id).
- `choose_fill(losses, order, *, n_boot, level, seed) -> str`: `order` lists the variants simplest
  first; the best is the lowest mean ll; the choice is the first variant of `order` that the best
  does not clearly beat (paired, meeting-clustered): within uncertainty the simpler wins.
- `build_spec(*, families, menu, neutral, quarters, decision, penalty_grid, inner_splits,
  embargo_days, bootstrap)`: the pre-registered spec, plain JSON, holding the arguments under their
  own names plus family_id and ticket. `menu[family]` lists the family's fills (Fill values) in
  simplicity order. A fill outside the menu, "neutral" in a family's menu without neutral values,
  or a decision other than T-10 / T-3 is a ValueError.
- `score_study(frame, *, spec, registry, git_sha)` -> StudyResult: refused (`SpecNotFrozen`) before
  anything is read or appended unless `registry.frozen_spec(FAMILY_ID) == spec`. frame: one row
  per runner with race_id, race_date, meeting_id, won, q (the as-of market) and every family's
  columns. Per family and quarter, every variant (BASELINES and the family's menu) is fitted on
  the quarter's outer training rows (every learned transform inside them) and scored on every
  race of the quarter. `losses[family]` is the family's `race_losses` (missing: the race misses a
  value of the family), `table` the families' `paired_table`s with a `family` column, `chosen`
  maps each family to `choose_fill(losses[family], menu[family], ...)`. One registry record per
  family x variant x quarter (params family, variant, quarter), with FoldMetric "gain_vs_market"
  (the quarter's mean ll_market - ll_<v>, n its races).

#1240 (wave 2): `build_spec` also takes `family_id`, `hypothesis_id` and `ticket`, defaulting to
`FAMILY_ID`, `HYPOTHESIS_ID` and `TICKET` (a spec built without them is unchanged); `score_study`
is refused unless `registry.frozen_spec(spec["family_id"]) == spec`, and its records carry the
spec's family_id, hypothesis_id and ticket.

Expected values come from hand computation, planted synthetic worlds or the shared
`paired_bootstrap` call; never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import math
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.studies import missing_values as ms

from missing_values_synth import FAMILIES, FIELD, hand_winner_loss, make_world, quarter_of

BOOT = {"n_boot": 200, "level": 0.95, "seed": 11}
FLAGGED = (Fill.FOLD_MEAN, Fill.MEDIAN, Fill.RACE_MEAN, Fill.NEUTRAL)


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _quarter_bounds(label: str) -> tuple[date, date]:
    year, q = int(label[:4]), int(label[5])
    start = date(year, 3 * (q - 1) + 1, 1)
    nxt = date(year + 1, 1, 1) if q == 4 else date(year, 3 * q + 1, 1)
    return start, date.fromordinal(nxt.toordinal() - 1)


# ---------------------------------------------------------------------------------------------
# The fill menu: statistics from the training rows only, flags exactly on the missing cells
# ---------------------------------------------------------------------------------------------

NAN = np.nan
TRAIN = pd.DataFrame(
    {
        "race_id": ["t1"] * 4 + ["t2"] * 4,
        "x": [1.0, 2.0, 3.0, 100.0, NAN, 4.0, NAN, 6.0],  # mean 116/6, median 3.5
        "y": [NAN, 2.0, 2.0, 2.0, 8.0, 2.0, 2.0, 2.0],  # mean 20/7, median 2
    },
    index=[7, 3, 5, 1, 8, 2, 6, 4],
)
# The test rows sit far from the training values: a statistic that reads them shows at once.
TEST = pd.DataFrame(
    {
        "race_id": ["s1", "s1", "s1", "s2", "s2"],
        "x": [1000.0, NAN, 3000.0, NAN, NAN],  # s2 misses x in the whole race
        "y": [5.0, NAN, 9.0, NAN, 7.0],
    },
    index=[10, 20, 30, 40, 50],
)
X_MISSING = [False, True, False, True, True]
Y_MISSING = [False, True, False, True, False]
EXPECTED = {
    Fill.FOLD_MEAN: {
        "x": [1000.0, 116 / 6, 3000.0, 116 / 6, 116 / 6],
        "y": [5.0, 20 / 7, 9.0, 20 / 7, 7.0],
    },
    Fill.MEDIAN: {"x": [1000.0, 3.5, 3000.0, 3.5, 3.5], "y": [5.0, 2.0, 9.0, 2.0, 7.0]},
    Fill.RACE_MEAN: {  # the race's present mean; s2's x falls back to the training median
        "x": [1000.0, 2000.0, 3000.0, 3.5, 3.5],
        "y": [5.0, 7.0, 9.0, 7.0, 7.0],
    },
    Fill.NEUTRAL: {"x": [1000.0, 0.0, 3000.0, 0.0, 0.0], "y": [5.0, -1.0, 9.0, -1.0, 7.0]},
}
NEUTRAL = {"x": 0.0, "y": -1.0}


@pytest.mark.parametrize("method", FLAGGED, ids=lambda m: m.value)
def test_fill_reads_training_rows_only_and_flags_the_missing_cells(method):
    train, test = TRAIN.copy(), TEST.copy()
    fitted = ms.fit_fill(train, ["x", "y"], method, neutral=NEUTRAL)
    out = fitted.transform(test)
    assert list(out.index) == list(TEST.index)
    for col, missing in (("x", X_MISSING), ("y", Y_MISSING)):
        np.testing.assert_allclose(out[col].to_numpy(dtype=float), EXPECTED[method][col])
        flag = out[col + ms.FLAG_SUFFIX].astype(bool).tolist()
        assert flag == missing, (method, col)
    pd.testing.assert_frame_equal(train, TRAIN)  # store NaN never overwritten in the inputs
    pd.testing.assert_frame_equal(test, TEST)


def test_native_nan_leaves_every_value_and_nan_untouched():
    test = TEST.copy()
    out = ms.fit_fill(TRAIN.copy(), ["x", "y"], Fill.NATIVE_NAN).transform(test)
    for col in ("x", "y"):
        np.testing.assert_array_equal(out[col].to_numpy(dtype=float), TEST[col].to_numpy())
    pd.testing.assert_frame_equal(test, TEST)


def test_a_fitted_fill_keeps_its_training_statistic_on_another_frame():
    fitted = ms.fit_fill(TRAIN, ["x"], Fill.FOLD_MEAN)
    other = pd.DataFrame({"race_id": ["u1", "u1"], "x": [NAN, -500.0], "y": [1.0, 1.0]})
    np.testing.assert_allclose(fitted.transform(other)["x"].to_numpy(), [116 / 6, -500.0])


def test_neutral_needs_a_neutral_value_and_the_menu_is_closed():
    with pytest.raises((ValueError, KeyError)):
        ms.fit_fill(TRAIN, ["x", "y"], Fill.NEUTRAL, neutral={"x": 0.0}).transform(TEST)
    with pytest.raises(ValueError):
        ms.fit_fill(TRAIN, ["x"], "zero")


# ---------------------------------------------------------------------------------------------
# Coverage panel
# ---------------------------------------------------------------------------------------------

COVER = pd.DataFrame(
    {
        "race_id": ["A", "A", "A", "B", "B", "C", "C"],
        "year": [2019, 2019, 2019, 2019, 2019, 2020, 2020],
        "class": ["G1", "G1", "G1", "C1", "C1", "G1", "G1"],
        "x": [1.0, NAN, 3.0, NAN, NAN, 5.0, 6.0],  # A partial, B whole race, C complete
        "y": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, NAN],  # only C partial
    }
)


def _cell(panel, by, value, feature):
    rows = panel[(panel[by] == value) & (panel["feature"] == feature)]
    assert len(rows) == 1, (by, value, feature)
    return rows.iloc[0]


@pytest.mark.parametrize(
    "by, value, feature, rows, missing, races, whole, partial",
    [
        ("year", 2019, "x", 5, 3, 2, 1, 1),
        ("year", 2020, "x", 2, 0, 1, 0, 0),
        ("year", 2019, "y", 5, 0, 2, 0, 0),
        ("year", 2020, "y", 2, 1, 1, 0, 1),
        ("class", "G1", "x", 5, 1, 2, 0, 1),
        ("class", "C1", "x", 2, 2, 1, 1, 0),
        ("class", "G1", "y", 5, 1, 2, 0, 1),
    ],
)
def test_coverage_panel_counts_missing_and_splits_whole_race_from_partial(
    by, value, feature, rows, missing, races, whole, partial
):
    panel = ms.coverage_panel(COVER, ["x", "y"], by=by)
    cell = _cell(panel, by, value, feature)
    assert cell["rows"] == rows
    assert cell["missing"] == missing
    assert cell["missing_share"] == pytest.approx(missing / rows)
    assert cell["races"] == races
    assert cell["whole_race"] == whole
    assert cell["partial_race"] == partial
    assert len(panel) == 2 * COVER[by].nunique()


# ---------------------------------------------------------------------------------------------
# Quarters and outer folds
# ---------------------------------------------------------------------------------------------


def test_development_quarters_span_the_reform_team_nave_and_recent_years():
    quarters = list(ms.DEV_QUARTERS)
    assert quarters and all(re.fullmatch(r"\d{4}Q[1-4]", q) for q in quarters)
    assert quarters == sorted(set(quarters))
    bounds = [_quarter_bounds(q) for q in quarters]
    for pivot in (date(2014, 6, 7), date(2020, 9, 26)):
        assert any(end < pivot for _, end in bounds), pivot
        assert any(start >= pivot for start, _ in bounds), pivot
    assert max(start.year for start, _ in bounds) >= 2024
    assert all(end < date(2026, 11, 28) for _, end in bounds)  # never a holdout-era quarter


@pytest.mark.parametrize("quarters", [["2014Q2", "2014Q3", "2015Q1"], ["2015Q3"]])
def test_outer_folds_keep_races_and_days_whole_with_the_embargo(quarters):
    world = make_world(3, start=date(2013, 10, 1), end=date(2015, 12, 31), races=1)
    world = world.sample(frac=1.0, random_state=5)  # positions, not race order
    race_date = world["race_date"].reset_index(drop=True)
    race_id = world["race_id"].to_numpy()
    day = race_date.dt.normalize().to_numpy().astype("datetime64[D]")
    folds = ms.outer_folds(race_date, quarters=quarters, embargo_days=7)
    assert [f.quarter for f in folds] == quarters
    for fold in folds:
        start, end = _quarter_bounds(fold.quarter)
        lo, hi = np.datetime64(start, "D"), np.datetime64(end, "D")
        inside = np.flatnonzero((day >= lo) & (day <= hi))
        assert sorted(np.asarray(fold.test_idx).tolist()) == inside.tolist()
        train = np.asarray(fold.train_idx)
        assert len(train) > 0
        first_test_day = day[inside].min()
        assert (day[train] <= first_test_day - np.timedelta64(7, "D")).all()
        must = np.flatnonzero(day <= lo - np.timedelta64(7, "D"))
        assert set(must.tolist()) <= set(train.tolist())  # expanding
        assert not set(race_id[train]) & set(race_id[inside])
        assert not set(day[train].tolist()) & set(day[inside].tolist())


# ---------------------------------------------------------------------------------------------
# Scoring: winner log loss per race, paired against the market, clustered by meeting
# ---------------------------------------------------------------------------------------------


def _hand_pred() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": ["R1"] * 3 + ["R2"] * 3 + ["R3"] * 2,
            "race_date": pd.to_datetime(["2015-01-03"] * 6 + ["2015-04-04"] * 2),
            "meeting_id": ["M1"] * 6 + ["M2"] * 2,
            "won": [True, False, False, True, True, False, False, True],  # R2 a dead heat
            "q": [0.5, 0.3, 0.2, 0.25, 0.25, 0.5, 0.4, 0.6],
            "missing": [False, False, False, True, False, False, False, False],
            "p_a": [0.6, 0.2, 0.2, 0.2, 0.4, 0.4, 0.5, 0.5],
            "p_b": [0.3, 0.3, 0.4, 0.1, 0.1, 0.8, 0.9, 0.1],
        },
        index=[11, 12, 13, 21, 22, 23, 31, 32],
    )


def test_race_losses_average_a_dead_heat_and_mark_races_with_missing_values():
    losses = ms.race_losses(_hand_pred(), ["a", "b"])
    assert sorted(losses.index) == ["R1", "R2", "R3"]
    expected = {
        "ll_market": [-math.log(0.5), -math.log(0.25), -math.log(0.6)],
        "ll_a": [-math.log(0.6), -(math.log(0.2) + math.log(0.4)) / 2, -math.log(0.5)],
        "ll_b": [-math.log(0.3), -math.log(0.1), -math.log(0.1)],
    }
    for col, values in expected.items():
        np.testing.assert_allclose(losses.loc[["R1", "R2", "R3"], col].to_numpy(), values)
    assert losses.loc[["R1", "R2", "R3"], "quarter"].tolist() == ["2015Q1", "2015Q1", "2015Q2"]
    assert losses.loc[["R1", "R2", "R3"], "meeting_id"].tolist() == ["M1", "M1", "M2"]
    assert losses.loc[["R1", "R2", "R3"], "missing"].astype(bool).tolist() == [False, True, False]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_variant_that_would_drop_a_race_is_refused(bad):
    pred = _hand_pred()
    pred.loc[22, "p_b"] = bad
    with pytest.raises(ValueError):
        ms.race_losses(pred, ["a", "b"])


def _hand_losses(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 160
    base = rng.gamma(4.0, 0.5, n)
    frame = pd.DataFrame(
        {
            "meeting_id": [f"m{i // 4}" for i in range(n)],
            "quarter": ["2015Q1"] * (n // 2) + ["2015Q2"] * (n // 2),
            "missing": rng.random(n) < 0.4,
            "ll_market": base,
            "ll_a": base - 0.05 + rng.normal(0.0, 0.2, n),
            "ll_b": base + 0.02 + rng.normal(0.0, 0.3, n),
        },
        index=pd.Index([f"r{i:03d}" for i in range(n)], name="race_id"),
    )
    return frame


@pytest.mark.parametrize("seed", [1, 2])
def test_paired_table_by_variant_period_and_missing_subset(seed):
    losses = _hand_losses(seed)
    table = ms.paired_table(losses, ["a", "b"], **BOOT)
    subsets = {
        "all": np.ones(len(losses), dtype=bool),
        "with_missing": losses["missing"].to_numpy(),
        "without_missing": ~losses["missing"].to_numpy(),
    }
    seen = 0
    for variant in ("a", "b"):
        for period in ("all", "2015Q1", "2015Q2"):
            in_period = (
                np.ones(len(losses), bool)
                if period == "all"
                else (losses["quarter"] == period).to_numpy()
            )
            for subset, mask in subsets.items():
                sub = losses[in_period & mask]
                diff = sub["ll_market"] - sub[f"ll_{variant}"]
                iv = paired_bootstrap(diff, sub["meeting_id"], **BOOT)
                row = table[
                    (table["variant"] == variant)
                    & (table["period"] == period)
                    & (table["subset"] == subset)
                ]
                assert len(row) == 1, (variant, period, subset)
                row = row.iloc[0]
                assert row["races"] == len(sub)
                assert row["meetings"] == sub["meeting_id"].nunique()
                assert row["gain"] == pytest.approx(diff.mean(), rel=1e-12)
                assert row["lo"] == pytest.approx(iv.lo, rel=1e-12)
                assert row["hi"] == pytest.approx(iv.hi, rel=1e-12)
                seen += 1
    assert len(table) == seen == 18


# ---------------------------------------------------------------------------------------------
# Selection: within uncertainty the simpler treatment wins
# ---------------------------------------------------------------------------------------------


def _choice_world(case: str) -> pd.DataFrame:
    rng = np.random.default_rng(1215)
    n = 240
    base = rng.gamma(4.0, 0.5, n)

    def noise(sd):
        e = rng.normal(0.0, sd, n)
        return e - e.mean()

    if case == "tie":  # b best by a hair, well inside the noise
        cols = {"a": base, "b": base - 0.004 + noise(0.15)}
    elif case == "clear":  # c, the most complex, clearly best
        cols = {"a": base, "b": base - 0.003 + noise(0.15), "c": base - 0.25 + noise(0.02)}
    else:  # "middle": a clearly worse, b and c tied with c best by a hair
        cols = {"a": base + 0.25 + noise(0.02), "b": base, "c": base - 0.003 + noise(0.15)}
    frame = pd.DataFrame(
        {"meeting_id": [f"m{i // 4}" for i in range(n)]},
        index=pd.Index([f"r{i:03d}" for i in range(n)], name="race_id"),
    )
    for name, values in cols.items():
        frame[f"ll_{name}"] = values
    frame["ll_market"] = base + 0.1
    return frame


def _clearly_beats(losses, best, other) -> bool:
    diff = losses[f"ll_{other}"] - losses[f"ll_{best}"]
    return paired_bootstrap(diff, losses["meeting_id"], **BOOT).lo > 0


@pytest.mark.parametrize(
    "case, order, expected",
    [
        ("tie", ["a", "b"], "a"),
        ("tie", ["b", "a"], "b"),
        ("clear", ["a", "b", "c"], "c"),
        ("middle", ["a", "b", "c"], "b"),
        ("middle", ["c", "b", "a"], "c"),
    ],
)
def test_choose_fill_takes_the_simplest_the_best_does_not_clearly_beat(case, order, expected):
    losses = _choice_world(case)
    best = min(order, key=lambda v: losses[f"ll_{v}"].mean())
    # the cases are what they say: grounded on the shared bootstrap, not the chooser
    for v in order[: order.index(expected) + 1]:
        beaten = _clearly_beats(losses, best, v)
        assert beaten == (v != expected), (case, v)
    assert ms.choose_fill(losses, order, **BOOT) == expected


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------

MENU = {
    "alpha": ["fold_mean", "median", "race_mean", "neutral", "native_nan"],
    "beta": ["median", "fold_mean", "race_mean", "native_nan"],
}
QUARTERS = ["2015Q2", "2015Q4"]


def _spec(**changes) -> dict:
    args = dict(
        families=FAMILIES,
        menu=MENU,
        neutral={"alpha": {"a1": 0.0, "a2": 0.0}},
        quarters=QUARTERS,
        decision="T-10",
        penalty_grid=[0.1, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )
    args.update(changes)
    return ms.build_spec(**args)


def test_build_spec_is_plain_json_and_names_what_it_freezes(tmp_path):
    spec = _spec()
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == ms.FAMILY_ID
    assert spec["ticket"] == 1215 == ms.TICKET
    assert spec["families"] == FAMILIES
    assert spec["menu"] == MENU
    assert spec["neutral"] == {"alpha": {"a1": 0.0, "a2": 0.0}}
    assert spec["quarters"] == QUARTERS
    assert spec["decision"] == "T-10"
    assert spec["penalty_grid"] == [0.1, 100.0]
    assert spec["inner_splits"] == 2
    assert spec["embargo_days"] == 7
    assert spec["bootstrap"] == BOOT
    assert _spec() == spec
    for change in (
        {"penalty_grid": [1.0, 100.0]},
        {"menu": {**MENU, "beta": ["fold_mean", "median", "race_mean", "native_nan"]}},
        {"quarters": ["2015Q2"]},
        {"neutral": {"alpha": {"a1": 1.0, "a2": 0.0}}},
    ):
        assert _spec(**change) != spec
    registry = _registry(tmp_path)
    first = registry.freeze_family(ms.FAMILY_ID, spec)
    assert registry.freeze_family(ms.FAMILY_ID, _spec()) == first


@pytest.mark.parametrize(
    "change",
    [
        {"menu": {**MENU, "beta": ["median", "zero"]}},
        {"menu": {**MENU, "beta": ["median", "neutral"]}},  # beta has no neutral values
        {"decision": "T-7"},
    ],
)
def test_build_spec_refuses_a_fill_outside_the_menu_a_neutral_without_values_or_a_bad_decision(
    change,
):
    with pytest.raises(ValueError):
        _spec(**change)


def test_baselines_are_the_three_named_in_the_spec():
    assert ms.BASELINES == ("market", "calibration", "flags")


# ---------------------------------------------------------------------------------------------
# The study: frozen first, every variant on every race, records per family x variant x quarter
# ---------------------------------------------------------------------------------------------


def _variants(family: str) -> list[str]:
    return [*ms.BASELINES, *MENU[family]]


def _test_rows(frame: pd.DataFrame) -> pd.DataFrame:
    quarter = frame["race_date"].map(quarter_of)
    return frame[quarter.isin(QUARTERS).to_numpy()]


@pytest.fixture(scope="module")
def world():
    return make_world(1215)


@pytest.fixture(scope="module")
def study(world, tmp_path_factory):
    spec = _spec()
    registry = _registry(tmp_path_factory.mktemp("missing-values"))
    registry.freeze_family(ms.FAMILY_ID, spec)
    result = ms.score_study(world, spec=spec, registry=registry, git_sha="0" * 40)
    return {"spec": spec, "registry": registry, "result": result}


def test_every_variant_scores_every_test_race_none_dropped(world, study):
    result = study["result"]
    test = _test_rows(world)
    races = set(test["race_id"])
    market = hand_winner_loss(test, "q")
    assert set(result.losses) == set(FAMILIES)
    for family, columns in FAMILIES.items():
        losses = result.losses[family]
        assert set(losses.index) == races, family
        for variant in _variants(family):
            values = losses[f"ll_{variant}"].to_numpy(dtype=float)
            assert np.isfinite(values).all(), (family, variant)
        np.testing.assert_allclose(
            losses.loc[market.index, "ll_market"].to_numpy(), market.to_numpy(), rtol=1e-9
        )
        missing = test[columns].isna().any(axis=1).groupby(test["race_id"].to_numpy()).any()
        assert losses.loc[missing.index, "missing"].astype(bool).tolist() == missing.tolist(), (
            family
        )
        assert sorted(losses["quarter"].unique()) == QUARTERS
    assert "ll_neutral" not in result.losses["beta"].columns  # not on beta's menu


def test_a_planted_signal_and_informative_missingness_are_found(study):
    table = study["result"].table

    def head(family, variant):
        row = table[
            (table["family"] == family)
            & (table["variant"] == variant)
            & (table["period"] == "all")
            & (table["subset"] == "all")
        ]
        assert len(row) == 1, (family, variant)
        return row.iloc[0]

    for fill in MENU["alpha"]:
        assert head("alpha", fill)["lo"] > 0, fill  # a1 carries the effect, whatever the fill
    assert head("beta", "flags")["lo"] > 0  # a missing b1 marks a weaker runner
    assert set(table["subset"]) == {"all", "with_missing", "without_missing"}
    assert set(table["period"]) == {"all", *QUARTERS}


def test_table_and_choice_follow_the_frozen_rules(study):
    result = study["result"]
    assert set(result.chosen) == set(FAMILIES)
    for family in FAMILIES:
        sub = result.table[result.table["family"] == family].drop(columns="family")
        variants = sorted(set(sub["variant"]))
        assert set(_variants(family)) - {"market"} <= set(variants)
        expected = ms.paired_table(result.losses[family], variants, **BOOT)
        keys = ["variant", "period", "subset"]
        pd.testing.assert_frame_equal(
            sub.sort_values(keys).reset_index(drop=True)[list(expected.columns)],
            expected.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
        )
        assert result.chosen[family] in MENU[family]
        assert result.chosen[family] == ms.choose_fill(result.losses[family], MENU[family], **BOOT)


def test_one_registry_record_per_family_variant_and_quarter(study):
    result, registry = study["result"], study["registry"]
    runs = [r for r in registry.records(ms.FAMILY_ID) if "quarter" in r.params]
    keys = sorted((r.params["family"], r.params["variant"], r.params["quarter"]) for r in runs)
    expected = sorted((f, v, q) for f in FAMILIES for v in _variants(f) for q in QUARTERS)
    assert keys == expected
    for run in runs:
        assert run.ticket == 1215
        assert run.status == "scored"
        losses = result.losses[run.params["family"]]
        sub = losses[losses["quarter"] == run.params["quarter"]]
        gain = sub["ll_market"] - sub[f"ll_{run.params['variant']}"]
        metric = [m for m in run.metrics if m.metric == "gain_vs_market"]
        assert len(metric) == 1
        assert metric[0].value == pytest.approx(gain.mean(), rel=1e-9, abs=1e-12)
        assert metric[0].n == len(sub)


def test_a_later_quarter_never_reaches_an_earlier_one(world, study, tmp_path):
    # Every winner of 2015Q4 moves seat and every present a1 there shifts by 3. A fill, penalty or
    # calibration fitted on more than the outer training rows would move 2015Q2's losses; the
    # fitted variants of 2015Q4 itself must change (the perturbation does reach the scoring).
    frame = world.copy()
    late = (frame["race_date"].map(quarter_of) == "2015Q4").to_numpy()
    won = frame["won"].to_numpy().copy()
    won[late] = np.roll(won[late].reshape(-1, FIELD), 1, axis=1).ravel()
    frame["won"] = won
    frame.loc[late & frame["a1"].notna().to_numpy(), "a1"] += 3.0
    registry = _registry(tmp_path)
    registry.freeze_family(ms.FAMILY_ID, study["spec"])
    moved = ms.score_study(frame, spec=study["spec"], registry=registry, git_sha="0" * 40)
    for family in FAMILIES:
        base, new = study["result"].losses[family], moved.losses[family]
        early = base.index[base["quarter"] == "2015Q2"]
        later = base.index[base["quarter"] == "2015Q4"]
        for variant in _variants(family):
            col = f"ll_{variant}"
            np.testing.assert_allclose(
                new.loc[early, col].to_numpy(), base.loc[early, col].to_numpy(), rtol=1e-10
            )
        assert np.abs(new.loc[later, "ll_fold_mean"] - base.loc[later, "ll_fold_mean"]).max() > 0


def test_scoring_refuses_an_unfrozen_or_changed_spec(world, tmp_path):
    spec = _spec()
    registry = _registry(tmp_path)
    with pytest.raises(ms.SpecNotFrozen):
        ms.score_study(world, spec=spec, registry=registry, git_sha="0" * 40)
    assert registry.records() == []
    registry.freeze_family(ms.FAMILY_ID, spec)
    with pytest.raises(ms.SpecNotFrozen):
        ms.score_study(world, spec=_spec(penalty_grid=[1.0]), registry=registry, git_sha="0" * 40)
    assert registry.records() == []


# ---------------------------------------------------------------------------------------------
# #1240: the study's identity (family, hypothesis, ticket) comes from the spec
# ---------------------------------------------------------------------------------------------

IDS = ("family_id", "hypothesis_id", "ticket")


def test_build_spec_takes_the_study_identity_defaulting_to_wave_one():
    plain = _spec()
    assert plain["family_id"] == ms.FAMILY_ID == "japan-missing-values-v1"
    assert plain["hypothesis_id"] == ms.HYPOTHESIS_ID == "E1215"
    assert plain["ticket"] == ms.TICKET == 1215
    named = _spec(family_id=ms.FAMILY_ID, hypothesis_id=ms.HYPOTHESIS_ID, ticket=ms.TICKET)
    assert named == plain
    other = _spec(family_id="probe-missing-values-v9", hypothesis_id="E9999", ticket=9999)
    assert json.loads(json.dumps(other)) == other
    assert (other["family_id"], other["hypothesis_id"], other["ticket"]) == (
        "probe-missing-values-v9",
        "E9999",
        9999,
    )
    assert {k: v for k, v in other.items() if k not in IDS} == {
        k: v for k, v in plain.items() if k not in IDS
    }


def test_score_study_gates_and_records_under_the_spec_s_own_family(world, tmp_path):
    spec = _spec(
        families={"beta": ["b1"]},
        menu={"beta": MENU["beta"]},
        neutral={},
        quarters=["2015Q4"],
        family_id="probe-missing-values-v9",
        hypothesis_id="E9999",
        ticket=9999,
    )
    registry = _registry(tmp_path)
    registry.freeze_family(ms.FAMILY_ID, spec)  # frozen, but under wave 1's family
    with pytest.raises(ms.SpecNotFrozen):
        ms.score_study(world, spec=spec, registry=registry, git_sha="0" * 40)
    assert registry.records() == []
    registry.freeze_family("probe-missing-values-v9", spec)
    ms.score_study(world, spec=spec, registry=registry, git_sha="0" * 40)
    runs = registry.records()
    assert runs
    assert registry.records(ms.FAMILY_ID) == []
    assert {(r.family_id, r.hypothesis_id, r.ticket) for r in runs} == {
        ("probe-missing-values-v9", "E9999", 9999)
    }
    keys = sorted((r.params["family"], r.params["variant"], r.params["quarter"]) for r in runs)
    assert keys == sorted(("beta", v, "2015Q4") for v in _variants("beta"))
