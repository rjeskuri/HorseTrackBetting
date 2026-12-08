"""The real run of the final-odds forecast study on the feature store (#1293).

Contract pinned here (`horsetrack.countries.japan.studies.final_odds_run`, a new module; the
machinery is `studies.final_odds`, pinned in test_final_odds_study.py):

- `study_spec(decision="BET")`: `final_odds.build_spec` with the run's frozen choices: the
  decision (BET by default, the benchmark: post - 66 s on the latest board out then; T-10 and T-3
  stay decisions, each its own frozen family, so `family_id` differs per decision and BET's is
  `final_odds.FAMILY_ID`); `features`: the whole store, i.e. features of every concept of the
  feature registry, every market feature available at the decision among them (levels, ranks,
  moves and phases at every checkpoint up to d, the late tier, the cross-pool features) and none
  that `models.final_odds.after_d` places after d; `late_features`: exactly the market features
  of `features` that carry `Reason.SOURCE_NOT_YET_EXISTING` (the late tier and the Team-Nave-only
  pools, recent-only from 2020-09-26); `quarters`: the return study's folds,
  `final_odds.study_quarters` at the frozen data end, 2021Q1 to 2026Q3; `embargo_days` 7 (D9,
  config/folds.yaml). Deterministic: two calls give equal specs.
- `run_study(*, out_dir, registry, spec=None, load=None, log=None)` -> an outcome with
  `spec_hash` (the registry's frozen hash), `report_path` and `export_paths`. An `out_dir` inside
  the repository is refused before anything is read. Otherwise the spec is frozen
  (`registry.freeze_family(spec["family_id"], spec)`) before `load(spec)` (the study frame,
  `final_odds.score_study`'s columns; None: the store read) is called; the study is scored (one
  record per variant x quarter), the private report written through `write_report` under
  `out_dir`, and every fold's forecast exported (`final_odds.export_folds`, default folder:
  `$HORSETRACK_DATA_DIR/features/japan/models/final_odds/<decision>/<quarter>.parquet`). A
  failure after the freeze appends failed records (the error in notes["error"]) and re-raises.

Not pinned: the store read behind the default `load`, the report's text, the public report and
the ledger row (the reviewer's). LightGBM needs libgomp: see test_final_odds_forecast.py.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

from datetime import date

import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.models import final_odds as fm
from horsetrack.countries.japan.studies import final_odds as fs
from horsetrack.countries.japan.studies import final_odds_run as run

from final_odds_synth import FEATURES, LATE, board_world

BOOT = {"n_boot": 100, "level": 0.95, "seed": 5}
GBM = {"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 50, "seed": 0}
COLUMNS = [
    "race_id",
    "horse_id",
    "race_date",
    "meeting_id",
    "won",
    "ln_share_d",
    "ln_final_share",
    *FEATURES,
]


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _small_spec() -> dict:
    return fs.build_spec(
        decision="BET",
        features=list(FEATURES),
        late_features=list(LATE),
        quarters=["2021Q1"],
        embargo_days=7,
        penalty_grid=[1.0, 1e4],
        late_factor=10.0,
        rounds_grid=[5, 20],
        gbm_params=dict(GBM),
        inner_splits=2,
        bootstrap=dict(BOOT),
    )


def _quarters(first: str, last: str) -> list[str]:
    out, y, q = [], int(first[:4]), int(first[5])
    while f"{y}Q{q}" <= last:
        out.append(f"{y}Q{q}")
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


# ---------------------------------------------------------------------------------------------
# The frozen spec
# ---------------------------------------------------------------------------------------------


def test_study_spec_at_bet_reads_the_whole_store_up_to_d_with_the_late_tier():
    spec = run.study_spec()
    registry = default_registry()
    features = spec["features"]
    assert spec["decision"] == "BET"
    assert spec["family_id"] == fs.FAMILY_ID
    assert spec["ticket"] == 1293
    assert len(features) == len(set(features))
    assert [f for f in features if fm.after_d(f, "BET")] == []
    known = {f.name for c in registry.concepts() for f in registry.concept(c).features}
    assert set(features) <= known
    for concept in registry.concepts():
        own = {f.name for f in registry.concept(concept).features}
        assert own & set(features), concept
    market = registry.concept("market").features
    available = {f.name for f in market if not fm.after_d(f.name, "BET")}
    assert available <= set(features)
    assert {"win_ln_share_t2", "win_ln_share_open", "win_ln_share_t10"} <= set(features)
    recent = {f.name for f in market if Reason.SOURCE_NOT_YET_EXISTING in f.reasons}
    assert set(spec["late_features"]) == recent & set(features)
    assert {"win_phase_t5_d", "win_move_t5_t3", "win_rank_change_t5_d"} <= set(
        spec["late_features"]
    )
    assert spec["quarters"] == _quarters("2021Q1", "2026Q3")
    assert spec["quarters"] == fs.study_quarters(date(2026, 11, 27))
    assert spec["embargo_days"] == 7
    assert run.study_spec() == spec


def test_each_decision_is_its_own_family_with_no_feature_after_its_d():
    specs = {d: run.study_spec(d) for d in ("T-10", "T-3", "BET")}
    assert len({s["family_id"] for s in specs.values()}) == 3
    for decision, spec in specs.items():
        assert spec["decision"] == decision
        assert [f for f in spec["features"] if fm.after_d(f, decision)] == [], decision
        assert set(spec["late_features"]) <= set(spec["features"]), decision
    assert "win_phase_t5_d" not in specs["T-10"]["features"]
    assert "win_ln_share_t3" in specs["T-3"]["features"]
    assert "win_ln_share_t2" not in specs["T-3"]["features"]


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


def test_run_freezes_before_reading_scores_reports_and_exports_every_fold(tmp_path):
    registry = _registry(tmp_path)
    spec = _small_spec()
    world = board_world(51, start=date(2020, 3, 1), end=date(2021, 3, 31))
    calls = []

    def load(handed):
        assert registry.frozen_spec(spec["family_id"]) == spec  # frozen before any read
        assert registry.records() == []
        calls.append(handed)
        return world[COLUMNS]

    out = tmp_path / "reports"
    outcome = run.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(spec["family_id"])
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    records = registry.records(spec["family_id"])
    keys = sorted((r.params["variant"], r.params["quarter"]) for r in records)
    assert keys == sorted((v, "2021Q1") for v in (fs.NULL, *fs.VARIANTS))
    folder = paths.data_dir() / "features" / "japan" / "models" / "final_odds" / "BET"
    assert [p.resolve() for p in outcome.export_paths] == [(folder / "2021Q1.parquet").resolve()]
    back = fs.load_fold("BET", "2021Q1")
    in_q1 = world[(world["race_date"] >= "2021-01-01") & (world["race_date"] <= "2021-03-31")]
    assert len(back) == len(in_q1)


def test_a_report_dir_inside_the_repository_is_refused_before_any_read(tmp_path):
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        run.run_study(
            out_dir=env.repo_root() / "docs",
            registry=_registry(tmp_path),
            spec=_small_spec(),
            load=load,
        )
    assert calls == []


def test_a_failed_read_after_the_freeze_is_recorded_and_raised(tmp_path):
    registry = _registry(tmp_path)
    spec = _small_spec()

    def load(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        run.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=load)
    assert registry.frozen_spec(spec["family_id"]) == spec
    records = registry.records(spec["family_id"])
    assert records
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
