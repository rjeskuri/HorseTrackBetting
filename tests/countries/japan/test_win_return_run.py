"""The real run of the first Win return study (ticket #1294, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.win_return_run`, a new module; the
machinery is `studies.win_return`, pinned in test_win_return.py and test_win_return_study.py):

- `study_spec()`: `win_return.build_spec` with the run's frozen choices, stable call to call:
  the decisions BET (the betting-time decision, #1290) and T-3 (the challenger); the families
  (concept -> columns) covering wave 1 (`missing_values_run.FAMILIES`) and wave 2
  (`missing_values_wave2.FAMILIES`), each column a declared feature of its concept; per decision
  each concept's declared fill (`Concept.fill_at(decision).value`); the late tier (#1291) as a
  non-empty subset of the market family whose features are #1291's (their era note names it,
  `source_not_yet_existing` before 2020-09-26); D9's embargo (`config/folds.yaml`); the scored
  quarters every complete development quarter from 2021Q1 (each ends before the holdout's start,
  `config/holdout.yaml`, and the next quarter does not). build_spec keeps its arguments under
  their own names.
- `run_study(*, out_dir, registry, spec=None, load=None, log=None) -> RunOutcome` (spec None:
  `study_spec()`; load None: the store read, not pinned here). `load(spec)` returns the study
  frames by decision (the `score_study` input). An `out_dir` inside the repository is refused
  before anything is frozen or read. Otherwise the spec is frozen with
  `registry.freeze_family(FAMILY_ID, spec)` before `load(spec)` is called; the run scores
  (`win_return.score_study`: one record per variant, the fold models exported under
  `win_return.model_dir(decision)`) and writes the private report through
  `core.eval.reports.write_report` under `out_dir` (`RunOutcome.report_path`; `spec_hash` the
  frozen hash). A failure after the freeze appends one failed record per variant, with the same
  variant identity (params, components, fold scheme, sources) a scored run gives it and the error
  in notes["error"], and re-raises, so a later successful rerun adds no variant. The holdout is
  never opened.

Not pinned: the store read behind the default `load`, the report's text, the public experiment
report and the ledger row.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
from datetime import date, timedelta

import pytest

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.studies import missing_values_run as wave1
from horsetrack.countries.japan.studies import missing_values_wave2 as wave2
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies import win_return_run as run

import win_return_synth as synth

BOOT = {"n_boot": 100, "level": 0.95, "seed": 5}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _small_spec() -> dict:
    return wr.build_spec(
        families={"alpha": ["x_signal", "x_noise", "late_move"]},
        fills={"BET": {"alpha": "fold_mean"}},
        late=["late_move"],
        decisions=["BET"],
        quarters=["2021Q1", "2021Q2"],
        ridge_grid=[1.0, 100.0],
        late_grid=[1.0, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
        odds_edges=[3.0, 10.0, 30.0],
        null_seeds=[11, 12],
    )


@pytest.fixture(scope="module")
def frames():
    return {"BET": synth.frames()["BET"]}


def _variant(record) -> tuple:
    return tuple(record.params[k] for k in ("model", "decision", "price", "rule"))


def _complete_quarters(first: str, before: date) -> list[str]:
    out, year, q = [], int(first[:4]), int(first[-1])
    while True:
        end = date(year + (q == 4), 1 if q == 4 else 3 * q + 1, 1) - timedelta(days=1)
        if end >= before:
            return out
        out.append(f"{year}Q{q}")
        year, q = (year + 1, 1) if q == 4 else (year, q + 1)


def test_study_spec_freezes_the_filed_study():
    spec = run.study_spec()
    assert run.study_spec() == spec
    assert json.loads(json.dumps(spec)) == spec
    assert (spec["family_id"], spec["ticket"]) == (wr.FAMILY_ID, 1294)
    assert set(spec["decisions"]) == {"BET", "T-3"}
    assert {wr.MAIN_MODEL, wr.RECENT_MODEL, wr.MARKET, wr.CALIBRATED} <= set(spec["models"])
    assert set(spec["prices"]) == {wr.BOARD, wr.CEILING}
    assert len(spec["rules"]) == 1
    assert spec["variants"] == len(spec["models"]) * 2 * 2 * 1 == len(wr.variant_keys(spec))
    assert (spec["betting_row"]["model"], spec["betting_row"]["decision"]) == (wr.MAIN_MODEL, "BET")
    assert spec["betting_row"]["price"] == wr.BOARD

    features = default_registry()
    assert set(wave1.FAMILIES) | set(wave2.FAMILIES) <= set(spec["families"])
    for concept, columns in spec["families"].items():
        own = {f.name for f in features.concept(concept).features}
        assert columns and set(columns) <= own, concept
        for decision in spec["decisions"]:
            declared = features.concept(concept).fill_at(decision)
            assert spec["fills"][decision][concept] == declared.value, (concept, decision)
    late = spec["late"]
    assert late and set(late) <= set(spec["families"]["market"])
    for name in late:
        feature = features.feature(name)
        assert Reason.SOURCE_NOT_YET_EXISTING in feature.reasons, name
        assert "#1291" in feature.era_note, name

    assert spec["embargo_days"] == load_country_scheme("japan").embargo_days
    start = load_country_yaml("japan", "holdout")["holdout"]["start"]
    start = start if isinstance(start, date) else date.fromisoformat(str(start))
    assert spec["quarters"] == _complete_quarters("2021Q1", start)


def test_run_freezes_before_reading_then_scores_every_variant_and_writes_the_private_report(
    tmp_path, frames
):
    registry = _registry(tmp_path)
    spec = _small_spec()
    calls = []

    def load(handed):
        assert registry.frozen_spec(wr.FAMILY_ID) == spec  # frozen before any read
        assert registry.records() == []  # nothing scored yet
        calls.append(handed)
        return {d: f.copy() for d, f in frames.items()}

    out = tmp_path / "reports"
    outcome = run.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(wr.FAMILY_ID)
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    records = registry.records(wr.FAMILY_ID)
    assert sorted(_variant(r) for r in records) == sorted(tuple(k) for k in wr.variant_keys(spec))
    assert registry.family_size(wr.FAMILY_ID) == spec["variants"]
    assert all(r.holdout_open is None for r in registry.records())
    models = tmp_path / "data" / "features" / "japan" / "models" / "condlogit" / "BET"
    assert models.is_dir() and any(models.rglob("*"))  # the fold models, out of the tree


def test_a_report_dir_inside_the_repository_is_refused_before_anything_is_frozen_or_read(
    tmp_path,
):
    registry = _registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        run.run_study(
            out_dir=env.repo_root() / "docs", registry=registry, spec=_small_spec(), load=load
        )
    assert calls == []
    assert registry.frozen_spec(wr.FAMILY_ID) is None
    assert registry.records() == []


def test_a_failed_read_records_every_variant_failed_and_a_rerun_adds_no_variant(tmp_path, frames):
    registry = _registry(tmp_path)
    spec = _small_spec()

    def broken(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        run.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=broken)
    assert registry.frozen_spec(wr.FAMILY_ID) == spec
    records = registry.records(wr.FAMILY_ID)
    assert sorted(_variant(r) for r in records) == sorted(tuple(k) for k in wr.variant_keys(spec))
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
    assert registry.family_size(wr.FAMILY_ID) == spec["variants"]

    run.run_study(
        out_dir=tmp_path / "reports",
        registry=registry,
        spec=spec,
        load=lambda handed: {d: f.copy() for d, f in frames.items()},
    )
    assert registry.family_size(wr.FAMILY_ID) == spec["variants"]  # failures counted once
    scored = [r for r in registry.records(wr.FAMILY_ID) if r.status == "scored"]
    assert sorted(_variant(r) for r in scored) == sorted(tuple(k) for k in wr.variant_keys(spec))
