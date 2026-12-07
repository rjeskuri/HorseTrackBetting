"""The final-odds forecast study (#1293): scored against the random walk per quarter, frozen.

Contract pinned here (`horsetrack.countries.japan.studies.final_odds`, a new module; the forecast
itself is `models.final_odds`, pinned in test_final_odds_forecast.py):

Constants: `FAMILY_ID` (str); `HYPOTHESIS_ID == "E1293"`; `TICKET == 1293`; `NULL ==
"random_walk"` (final = the board at d, #1135's winner); `VARIANTS == ("ridge", "gbm",
"ridge_win", "gbm_win")` (the owner's frozen family: ridge and GBM residuals on the share target,
the same two on the conditional-on-winning target); `SpecNotFrozen` (an exception).

- `study_quarters(last_day) -> list[str]`: the return study's (#1294) fold rule: every complete
  quarter ("YYYYQn") from 2021Q1 (the late tier defined) whose last day is on or before `last_day`.
- `outer_folds(race_date, *, quarters, embargo_days)` -> one fold per quarter with `quarter`,
  `test_idx` (the quarter's rows), `train_end` (a date: the quarter's first day - embargo_days) and
  `train_idx` (every row dated on or before train_end: expanding from the first row, 2003 in the
  real run; the embargo days are in neither).
- `build_spec(*, decision, features, late_features, quarters, embargo_days, penalty_grid,
  late_factor, rounds_grid, gbm_params, inner_splits, bootstrap)` -> plain JSON holding every
  argument under its own name plus family_id, hypothesis_id, ticket, `variants` (list(VARIANTS))
  and `null` (NULL). Refused (ValueError): a decision other than T-10, T-3, BET; a feature that
  `models.final_odds.after_d` places after d at the decision; a late feature outside `features`;
  an empty penalty or rounds grid.
- `score_study(frame, *, spec, registry, git_sha, sources=(), data_builds=None, log=None)` ->
  StudyResult. Refused (`SpecNotFrozen`) before anything is fitted or appended unless
  `registry.frozen_spec(spec["family_id"]) == spec`. `frame`: one row per runner with race_id,
  horse_id, race_date, meeting_id (race_date x venue), won, ln_share_d, ln_final_share and the
  spec's features. Per quarter, every variant is `models.final_odds.fit_residual` on the fold's
  training rows with the spec's grids (ridge: penalty_grid, late_features x late_factor; gbm:
  rounds_grid, gbm_params; the _win variants with target "win").
  `predictions`: one row per runner of every scored quarter: race_id, horse_id, race_date,
  meeting_id, quarter, train_end, won, ln_share_d, ln_final_share, `forecast_<v>` per variant
  (the forecast ln final share: ln_share_d + the predicted residual; a _win variant's is
  E[ln q_final | the runner wins]), `sigma_<v>` per _win variant and `sigma_random_walk_win`
  (the random walk's predictive sd for the winner: sqrt of the mean of (ln_final_share -
  ln_share_d)^2 over the fold's training winners).
  `table` is `quarter_table(predictions, **spec["bootstrap"])`. One registry record per variant
  (VARIANTS and NULL) x quarter, params["variant"] and params["quarter"], carrying `sources`; a
  scored variant's record has the FoldMetric "gain_vs_random_walk" (its quarter's table gain, lo,
  hi, n). A quarter that cannot be fitted (no test or training row) gets a "failed" record per
  variant with notes["error"], and the other quarters are scored.
- `quarter_table(pred, *, n_boot, level, seed)`: one row per variant x period ("all", then each
  `quarter`): variant, period, metric, n, meetings, gain, lo, hi. Share variants: metric
  "sq_error", over the rows with a finite ln_final_share, per-runner gain (ln_final_share -
  ln_share_d)^2 - (ln_final_share - forecast_v)^2. _win variants: metric "log_score", over the
  winners (dead heats: each co-winner), per-winner gain log_score(y; forecast_v, sigma_v) -
  log_score(y; ln_share_d, sigma_random_walk_win), y = ln_final_share. Positive gain: the variant
  beats the random walk. gain is the mean, lo and hi `core.eval.bootstrap.paired_bootstrap` of the
  per-row gains clustered by meeting_id (D7: meetings, one-sided).
- `export_folds(pred, *, decision, sources, out_dir=None) -> list[Path]`: one parquet per quarter
  at `<out_dir>/<decision>/<quarter>.parquet`, out_dir by default
  `$HORSETRACK_DATA_DIR/features/japan/models/final_odds` (#1294's betting price); columns
  `EXPORT_COLUMNS`: race_id, horse_id, race_date, quarter, train_end, ln_share_d, every
  `forecast_<v>`, every `sigma_<v>` and sigma_random_walk_win, and no outcome (won,
  ln_final_share). Refused (`LicensedOutputInRepo` or `paths.DataDirInsideRepo`), nothing
  written, when a source is withheld and the path is inside the repository.
  `load_fold(decision, quarter, *, out_dir=None)` reads one back.

All data is synthetic (`final_odds_synth`), every RNG seeded; HORSETRACK_DATA_DIR points at
tmp_path. LightGBM needs libgomp: see test_final_odds_forecast.py.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from horsetrack.core import env, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import final_odds as fs

from final_odds_synth import FEATURES, LATE, board_world

BOOT = {"n_boot": 200, "level": 0.95, "seed": 7}
GBM = {"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 50, "seed": 0}
QUARTERS = ["2021Q1", "2021Q2"]
TRAIN_END = {"2021Q1": "2020-12-25", "2021Q2": "2021-03-25"}
SHARE = ("ridge", "gbm")
WIN = ("ridge_win", "gbm_win")
FORECASTS = [f"forecast_{v}" for v in (*SHARE, *WIN)]
SIGMAS = [f"sigma_{v}" for v in WIN] + ["sigma_random_walk_win"]
KEY = ["race_id", "horse_id"]


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _spec(**over) -> dict:
    args = dict(
        decision="BET",
        features=list(FEATURES),
        late_features=list(LATE),
        quarters=list(QUARTERS),
        embargo_days=7,
        penalty_grid=[1.0, 1e4],
        late_factor=10.0,
        rounds_grid=[5, 40],
        gbm_params=dict(GBM),
        inner_splits=2,
        bootstrap=dict(BOOT),
    )
    return fs.build_spec(**(args | over))


def _score(frame, spec, path):
    registry = _registry(path)
    registry.freeze_family(spec["family_id"], spec)
    result = fs.score_study(
        frame, spec=spec, registry=registry, git_sha="0" * 40, sources=("jravan",)
    )
    return result, registry


@pytest.fixture(scope="module")
def world():
    return board_world(31)


@pytest.fixture(scope="module")
def study(world, tmp_path_factory):
    path = tmp_path_factory.mktemp("study")
    spec = _spec()
    result, registry = _score(world, spec, path)
    return {"spec": spec, "result": result, "registry": registry}


def _keyed(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.set_index(KEY).sort_index()


# ---------------------------------------------------------------------------------------------
# Constants, quarters and folds
# ---------------------------------------------------------------------------------------------


def test_constants_name_the_frozen_family():
    assert fs.TICKET == 1293
    assert fs.HYPOTHESIS_ID == "E1293"
    assert fs.NULL == "random_walk"
    assert tuple(fs.VARIANTS) == ("ridge", "gbm", "ridge_win", "gbm_win")
    assert isinstance(fs.FAMILY_ID, str) and fs.FAMILY_ID


def _quarters(first: str, last: str) -> list[str]:
    out, y, q = [], int(first[:4]), int(first[5])
    while f"{y}Q{q}" <= last:
        out.append(f"{y}Q{q}")
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


@pytest.mark.parametrize(
    "last_day, last",
    [
        (date(2021, 3, 30), None),
        (date(2021, 3, 31), "2021Q1"),
        (date(2026, 9, 29), "2026Q2"),
        (date(2026, 9, 30), "2026Q3"),
        (date(2026, 12, 7), "2026Q3"),
    ],
)
def test_study_quarters_are_the_complete_quarters_from_2021q1(last_day, last):
    want = [] if last is None else _quarters("2021Q1", last)
    assert fs.study_quarters(last_day) == want


def test_outer_folds_test_each_quarter_on_expanding_training_rows_before_the_embargo():
    days = pd.to_datetime(
        [
            "2020-06-06",
            "2020-12-25",
            "2020-12-26",
            "2021-01-02",
            "2021-03-25",
            "2021-03-27",
            "2021-04-03",
            "2021-06-26",
            "2021-07-03",
        ]
    )
    folds = fs.outer_folds(pd.Series(days), quarters=QUARTERS, embargo_days=7)
    assert [f.quarter for f in folds] == QUARTERS
    q1, q2 = folds
    assert pd.Timestamp(q1.train_end) == pd.Timestamp("2020-12-25")
    assert pd.Timestamp(q2.train_end) == pd.Timestamp("2021-03-25")
    assert sorted(q1.train_idx.tolist()) == [0, 1]  # 2020-12-26 sits in the embargo
    assert sorted(q1.test_idx.tolist()) == [3, 4, 5]
    assert sorted(q2.train_idx.tolist()) == [0, 1, 2, 3, 4]  # 2021-03-27: the embargo
    assert sorted(q2.test_idx.tolist()) == [6, 7]


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def test_build_spec_is_plain_json_and_names_what_it_freezes(tmp_path):
    spec = _spec()
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == fs.FAMILY_ID
    assert spec["hypothesis_id"] == "E1293" and spec["ticket"] == 1293
    assert spec["variants"] == list(fs.VARIANTS) and spec["null"] == "random_walk"
    assert spec["decision"] == "BET"
    assert spec["features"] == FEATURES and spec["late_features"] == LATE
    assert spec["quarters"] == QUARTERS and spec["embargo_days"] == 7
    assert spec["penalty_grid"] == [1.0, 1e4] and spec["rounds_grid"] == [5, 40]
    assert spec["late_factor"] == 10.0 and spec["inner_splits"] == 2
    assert spec["gbm_params"] == GBM and spec["bootstrap"] == BOOT
    registry = _registry(tmp_path)
    registry.freeze_family(spec["family_id"], spec)
    assert registry.frozen_spec(spec["family_id"]) == spec


@pytest.mark.parametrize(
    "over",
    [
        {"decision": "T-5"},
        {"features": [*FEATURES, "win_ln_share_t1"]},  # after d at BET
        {"decision": "T-3", "features": [*FEATURES, "win_ln_share_t2"]},
        {"decision": "T-10", "features": [*FEATURES, "win_phase_t5_d"]},
        {"late_features": ["late_move", "not_a_feature"]},
        {"penalty_grid": []},
        {"rounds_grid": []},
    ],
)
def test_build_spec_refuses_a_bad_decision_a_feature_after_d_or_a_stray_late_feature(over):
    with pytest.raises(ValueError):
        _spec(**over)


def test_build_spec_keeps_the_late_tier_at_bet():
    spec = _spec(features=[*FEATURES, "win_phase_t5_d", "win_ln_share_t2"])
    assert {"win_phase_t5_d", "win_ln_share_t2"} <= set(spec["features"])


# ---------------------------------------------------------------------------------------------
# The metric: per runner against the random walk, meeting-clustered
# ---------------------------------------------------------------------------------------------


def _pred(seed: int) -> pd.DataFrame:
    """Two quarters, three meetings each, two races per meeting, four runners per race; one
    runner without a final price, one dead heat. ridge and ridge_win are good, gbm and gbm_win
    bad; the random walk's winner sd differs by quarter."""
    rng = np.random.default_rng(seed)
    rows = []
    for quarter, day in (("2021Q1", "2021-02-06"), ("2021Q2", "2021-05-08")):
        for m in range(3):
            meeting = f"{day}:V{m}"
            for r in range(2):
                race = f"{quarter}-{m}-{r}"
                for h in range(4):
                    won = h == 0 or (race == "2021Q2-1-0" and h == 1)
                    rows.append(
                        {
                            "race_id": race,
                            "horse_id": f"{race}-h{h}",
                            "race_date": pd.Timestamp(day),
                            "meeting_id": meeting,
                            "quarter": quarter,
                            "won": won,
                        }
                    )
    pred = pd.DataFrame(rows)
    n = len(pred)
    d = rng.normal(-2.0, 0.5, n)
    y = d + rng.normal(0.0, 0.4, n)
    y[3] = np.nan  # a loser scratched after d: no final price
    pred["ln_share_d"] = d
    pred["ln_final_share"] = y
    pred["forecast_ridge"] = np.where(np.isnan(y), d, y) + rng.normal(0.0, 0.1, n)
    pred["forecast_gbm"] = d + rng.normal(0.0, 0.6, n)
    pred["forecast_ridge_win"] = np.where(np.isnan(y), d, y) + rng.normal(0.0, 0.1, n)
    pred["forecast_gbm_win"] = d - 0.8
    pred["sigma_ridge_win"] = 0.15
    pred["sigma_gbm_win"] = 0.3
    pred["sigma_random_walk_win"] = np.where(pred["quarter"] == "2021Q1", 0.45, 0.5)
    pred["train_end"] = pd.Timestamp("2020-12-25")
    return pred


def _expected(pred: pd.DataFrame, variant: str, period: str) -> dict:
    in_period = np.ones(len(pred), bool) if period == "all" else (pred["quarter"] == period)
    y, d = pred["ln_final_share"].to_numpy(), pred["ln_share_d"].to_numpy()
    f = pred[f"forecast_{variant}"].to_numpy()
    if variant in SHARE:
        keep = np.asarray(in_period) & np.isfinite(y)
        gain = (y - d) ** 2 - (y - f) ** 2
        metric = "sq_error"
    else:
        keep = np.asarray(in_period) & pred["won"].to_numpy() & np.isfinite(y)
        s_v = pred[f"sigma_{variant}"].to_numpy()
        s_rw = pred["sigma_random_walk_win"].to_numpy()
        gain = norm.logpdf(y, f, s_v) - norm.logpdf(y, d, s_rw)
        metric = "log_score"
    gain, meeting = gain[keep], pred["meeting_id"].to_numpy()[keep]
    iv = paired_bootstrap(pd.Series(gain), pd.Series(meeting), **BOOT)
    return {
        "metric": metric,
        "n": int(keep.sum()),
        "meetings": len(set(meeting)),
        "gain": float(gain.mean()),
        "lo": iv.lo,
        "hi": iv.hi,
    }


def test_quarter_table_scores_each_variant_per_runner_against_the_random_walk():
    pred = _pred(41)
    table = fs.quarter_table(pred, **BOOT)
    periods = ["all", "2021Q1", "2021Q2"]
    keys = sorted(zip(table["variant"], table["period"], strict=True))
    assert keys == sorted((v, p) for v in fs.VARIANTS for p in periods)
    rows = table.set_index(["variant", "period"])
    for v in fs.VARIANTS:
        for p in periods:
            want, got = _expected(pred, v, p), rows.loc[(v, p)]
            assert got["metric"] == want["metric"], (v, p)
            assert int(got["n"]) == want["n"], (v, p)
            assert int(got["meetings"]) == want["meetings"], (v, p)
            for col in ("gain", "lo", "hi"):
                assert float(got[col]) == pytest.approx(want[col], rel=1e-9, abs=1e-12), (v, p, col)
    # The sign convention: positive is better than the random walk.
    assert (rows.loc["ridge", "gain"] > 0).all() and (rows.loc["ridge_win", "gain"] > 0).all()
    assert (rows.loc["gbm", "gain"] < 0).all() and (rows.loc["gbm_win", "gain"] < 0).all()
    # The runner without a final price is not scored; both co-winners of the dead heat are.
    assert int(rows.loc[("ridge", "2021Q1"), "n"]) == 23
    assert int(rows.loc[("ridge_win", "2021Q2"), "n"]) == 7


# ---------------------------------------------------------------------------------------------
# Pre-registration
# ---------------------------------------------------------------------------------------------


def test_scoring_refuses_an_unfrozen_or_changed_spec(world, tmp_path):
    spec = _spec()
    registry = _registry(tmp_path)
    with pytest.raises(fs.SpecNotFrozen):
        fs.score_study(world, spec=spec, registry=registry, git_sha="0" * 40)
    assert registry.records() == []
    registry.freeze_family(spec["family_id"], spec)
    with pytest.raises(fs.SpecNotFrozen):
        fs.score_study(world, spec=_spec(late_factor=100.0), registry=registry, git_sha="0" * 40)
    assert registry.records() == []


# ---------------------------------------------------------------------------------------------
# The scored study
# ---------------------------------------------------------------------------------------------


def test_every_runner_of_every_quarter_is_forecast_by_every_variant(world, study):
    pred = study["result"].predictions
    in_quarters = world[(world["race_date"] >= "2021-01-01") & (world["race_date"] <= "2021-06-30")]
    assert sorted(map(tuple, pred[KEY].to_numpy())) == sorted(
        map(tuple, in_quarters[KEY].to_numpy())
    )
    assert np.isfinite(pred[FORECASTS + SIGMAS].to_numpy(dtype=float)).all()
    assert (pred[SIGMAS].to_numpy(dtype=float) > 0).all()
    for quarter in QUARTERS:
        rows = pred[pred["quarter"] == quarter]
        assert len(rows) > 0
        assert (pd.to_datetime(rows["train_end"]) == pd.Timestamp(TRAIN_END[quarter])).all()
        assert rows["race_date"].between(*_bounds(quarter)).all()


def _bounds(quarter: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Period(quarter, freq="Q").start_time
    return start, pd.Period(quarter, freq="Q").end_time


def test_the_random_walk_winner_sd_comes_from_the_fold_s_training_winners(world, study):
    pred = study["result"].predictions
    y = world["ln_final_share"] - world["ln_share_d"]
    for quarter in QUARTERS:
        train = (world["race_date"] <= pd.Timestamp(TRAIN_END[quarter])) & world["won"]
        want = float(np.sqrt(np.mean(y[train] ** 2)))
        got = pred.loc[pred["quarter"] == quarter, "sigma_random_walk_win"].to_numpy(dtype=float)
        np.testing.assert_allclose(got, want, rtol=1e-9)


def test_a_planted_signal_beats_the_random_walk_in_every_quarter(study):
    table = study["result"].table.set_index(["variant", "period"])
    for v in fs.VARIANTS:
        for quarter in QUARTERS:
            assert table.loc[(v, quarter), "gain"] > 0, (v, quarter)
    for v in SHARE:
        assert table.loc[(v, "all"), "lo"] > 0, v


def test_one_registry_record_per_variant_and_quarter_with_its_gain(study):
    pred, registry, spec = study["result"].predictions, study["registry"], study["spec"]
    records = registry.records(spec["family_id"])
    keys = sorted((r.params["variant"], r.params["quarter"]) for r in records)
    assert keys == sorted((v, q) for v in (fs.NULL, *fs.VARIANTS) for q in QUARTERS)
    for r in records:
        assert r.status == "scored"
        assert r.ticket == 1293 and r.hypothesis_id == "E1293"
        assert r.sources == ("jravan",)
        if r.params["variant"] == fs.NULL:
            continue
        rows = pred[pred["quarter"] == r.params["quarter"]].reset_index(drop=True)
        want = _expected(rows, r.params["variant"], "all")
        metric = [m for m in r.metrics if m.metric == "gain_vs_random_walk"]
        assert len(metric) == 1, r.params
        assert metric[0].fold == r.params["quarter"]
        assert metric[0].value == pytest.approx(want["gain"], rel=1e-9, abs=1e-12)
        assert metric[0].n == want["n"]


def test_outcomes_after_a_fold_s_cutoff_never_reach_its_forecasts(world, study, tmp_path):
    # From the first embargo day of 2021Q1 on, every final share is shuffled within its race,
    # every winner moves seat and the Q2 runners' features move. 2021Q1 (trained to 2020-12-25)
    # must forecast exactly as before; 2021Q2 trains on the moved rows, so it must change.
    frame = world.copy()
    later = np.flatnonzero((frame["race_date"] >= pd.Timestamp("2020-12-26")).to_numpy())
    for col in ("ln_final_share", "won"):
        values = frame[col].to_numpy().copy()
        values[later] = np.roll(values[later].reshape(-1, 8), 3, axis=1).ravel()
        frame[col] = values
    q2 = (frame["race_date"] >= pd.Timestamp("2021-04-01")).to_numpy()
    frame.loc[q2, "x_signal"] = frame.loc[q2, "x_signal"] * -1.0
    assert (frame["ln_final_share"] != world["ln_final_share"]).any()
    moved, _ = _score(frame, study["spec"], tmp_path)
    base, again = _keyed(study["result"].predictions), _keyed(moved.predictions)
    assert again.index.equals(base.index)
    q1 = base["quarter"] == "2021Q1"
    for col in FORECASTS + SIGMAS:
        np.testing.assert_allclose(
            again.loc[q1, col].to_numpy(dtype=float),
            base.loc[q1, col].to_numpy(dtype=float),
            rtol=1e-9,
            err_msg=col,
        )
    for col in FORECASTS:
        diff = np.abs(again.loc[~q1, col].to_numpy(dtype=float) - base.loc[~q1, col].to_numpy())
        assert diff.max() > 1e-6, col


def test_a_quarter_that_cannot_be_fitted_is_recorded_failed_and_the_rest_scored(world, tmp_path):
    spec = _spec(quarters=["2021Q2", "2021Q3"])  # the world ends 2021-06-30: no 2021Q3 row
    result, registry = _score(world, spec, tmp_path)
    records = registry.records(spec["family_id"])
    keys = sorted((r.params["variant"], r.params["quarter"]) for r in records)
    assert keys == sorted((v, q) for v in (fs.NULL, *fs.VARIANTS) for q in spec["quarters"])
    for r in records:
        if r.params["quarter"] == "2021Q3":
            assert r.status == "failed" and r.notes and r.notes.get("error"), r.params
        else:
            assert r.status == "scored", r.params
    assert set(result.predictions["quarter"]) == {"2021Q2"}


# ---------------------------------------------------------------------------------------------
# The per-fold export for the return study (#1294)
# ---------------------------------------------------------------------------------------------


def test_export_writes_one_file_per_fold_under_the_data_dir_and_reloads(study, tmp_path):
    pred = study["result"].predictions
    written = fs.export_folds(pred, decision="BET", sources=("jravan", "teamnave"))
    folder = tmp_path / "data" / "features" / "japan" / "models" / "final_odds" / "BET"
    assert all(p.is_file() for p in written)
    assert sorted(p.resolve() for p in written) == sorted(
        (folder / f"{q}.parquet").resolve() for q in QUARTERS
    )
    for quarter in QUARTERS:
        got = fs.load_fold("BET", quarter)
        columns = set(got.columns)
        assert set(fs.EXPORT_COLUMNS) == columns
        need = {"race_id", "horse_id", "race_date", "quarter", "train_end", "ln_share_d"}
        assert need | set(FORECASTS) | set(SIGMAS) <= columns
        assert not columns & {"won", "ln_final_share", "finish_pos", "final_odds"}
        want = pred[pred["quarter"] == quarter]
        got, want = _keyed(got), _keyed(want)
        assert got.index.equals(want.index)
        for col in ["ln_share_d", *FORECASTS, *SIGMAS]:
            np.testing.assert_allclose(
                got[col].to_numpy(dtype=float), want[col].to_numpy(dtype=float), rtol=1e-12
            )
        assert (pd.to_datetime(got["train_end"]) == pd.Timestamp(TRAIN_END[quarter])).all()
        assert (got["quarter"] == quarter).all()


def test_export_to_another_dir_keeps_the_decision_folder(study, tmp_path):
    pred = study["result"].predictions
    out = tmp_path / "elsewhere"
    written = fs.export_folds(pred, decision="T-3", sources=("jravan",), out_dir=out)
    assert all(p.is_file() for p in written)
    assert sorted(p.resolve() for p in written) == sorted(
        (out / "T-3" / f"{q}.parquet").resolve() for q in QUARTERS
    )
    back = fs.load_fold("T-3", "2021Q2", out_dir=out)
    assert len(back) == int((pred["quarter"] == "2021Q2").sum())


def test_export_of_a_licensed_forecast_into_the_repository_is_refused(study):
    target = env.repo_root() / ".final-odds-export-test"
    assert not target.exists()
    try:
        with pytest.raises((LicensedOutputInRepo, paths.DataDirInsideRepo)):
            fs.export_folds(
                study["result"].predictions, decision="BET", sources=("jravan",), out_dir=target
            )
        assert not target.exists() or not any(target.rglob("*.parquet"))
    finally:
        shutil.rmtree(target, ignore_errors=True)
