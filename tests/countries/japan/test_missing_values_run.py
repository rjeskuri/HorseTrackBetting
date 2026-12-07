"""The real run of the missing-value study (#1215; docs/feature-spec.md 1.2 step 7).

Contract pinned here (`horsetrack.countries.japan.studies.missing_values_run`, a new module):

- `study_spec()`: `missing_values.build_spec` with the run's frozen choices: the families
  "market", "jrdb" and "form", each a non-empty list of that concept's own features (feature
  registry), the quarters `missing_values.DEV_QUARTERS`, the decision "T-10", every family's menu
  of Fill values (neutral only where the family has neutral values).
- `run_study(*, out_dir, registry, spec=None, load=None, log=None)` (spec None: `study_spec()`;
  load None: the store read) -> an outcome with `spec_hash` (the registry's frozen hash),
  `report_path` and `chosen` (family -> fill). `out_dir` inside the repository is refused before
  anything is read. Otherwise it freezes `spec` with `registry.freeze_family(FAMILY_ID, spec)`
  before `load(spec)` (the study frame: one row per runner, `missing_values.score_study`'s
  columns) is called, scores it (one record per family x variant x quarter) and writes the
  private report through `core.eval.reports.write_report` under `out_dir`. A failure after the
  freeze appends failed records (each family named in params, the error in notes["error"]) and
  re-raises.

#1240: `study_spec()` stays byte-identical to the spec the #1215 run froze (its registry hash).

Not pinned: the store read behind the default `load`, the report's text, the committed summary.
"""

from __future__ import annotations  # noqa: I001

from datetime import date

import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features.registry import Fill, default_registry
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run

from missing_values_synth import make_world

BOOT = {"n_boot": 100, "level": 0.95, "seed": 5}
FILLS = {f.value for f in Fill}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _small_spec() -> dict:
    return ms.build_spec(
        families={"alpha": ["a1", "a2"]},
        menu={"alpha": ["fold_mean", "median", "native_nan"]},
        neutral={},
        quarters=["2015Q4"],
        decision="T-10",
        penalty_grid=[0.1, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )


def test_study_spec_freezes_the_wave_one_families_at_t10_on_the_dev_quarters():
    spec = run.study_spec()
    features = default_registry()
    assert set(spec["families"]) == {"market", "jrdb", "form"}
    for family, columns in spec["families"].items():
        own = {f.name for f in features.concept(family).features}
        assert columns and set(columns) <= own, family
        menu = spec["menu"][family]
        assert menu and set(menu) <= FILLS, family
        if "neutral" in menu:
            assert spec["neutral"][family], family
    assert spec["quarters"] == list(ms.DEV_QUARTERS)
    assert spec["decision"] == "T-10"
    assert spec["family_id"] == ms.FAMILY_ID
    assert run.study_spec() == spec


def test_run_freezes_before_reading_records_every_variant_and_writes_the_private_report(
    tmp_path,
):
    registry = _registry(tmp_path)
    spec = _small_spec()
    world = make_world(7, start=date(2015, 1, 1), end=date(2015, 12, 31))
    calls = []

    def load(handed):
        assert registry.frozen_spec(ms.FAMILY_ID) == spec  # frozen before any read
        assert registry.records() == []  # nothing scored yet
        calls.append(handed)
        return world[["race_id", "race_date", "meeting_id", "won", "q", "a1", "a2"]]

    out = tmp_path / "reports"
    outcome = run.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(ms.FAMILY_ID)
    assert set(outcome.chosen) == {"alpha"}
    assert outcome.chosen["alpha"] in spec["menu"]["alpha"]
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    runs = [r for r in registry.records(ms.FAMILY_ID) if "quarter" in r.params]
    keys = sorted((r.params["family"], r.params["variant"], r.params["quarter"]) for r in runs)
    variants = [*ms.BASELINES, *spec["menu"]["alpha"]]
    assert keys == sorted(("alpha", v, "2015Q4") for v in variants)


def test_a_report_dir_inside_the_repository_is_refused_before_any_read(tmp_path):
    registry = _registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        run.run_study(
            out_dir=env.repo_root() / "docs",
            registry=registry,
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
    assert registry.frozen_spec(ms.FAMILY_ID) == spec
    records = registry.records(ms.FAMILY_ID)
    assert records
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in r.notes.get("error", "") for r in records)
    assert {r.params.get("family") for r in records} == {"alpha"}


# The hash the #1215 run froze for `japan-missing-values-v1` in the real run registry (read from
# the private registry on 2026-12-07). #1240 generalises the machinery; wave 1's spec must not
# move by a byte, or its frozen family no longer matches what scored it.
V1_FROZEN_HASH = "4cf67dfe5c9e2713b1eecc358f24bc675b6fe4346a3105b17715be4bf8d8414b"


def test_wave_one_spec_is_byte_identical_to_the_frozen_run(tmp_path):
    spec = run.study_spec()
    assert (spec["family_id"], spec["hypothesis_id"], spec["ticket"]) == (
        "japan-missing-values-v1",
        "E1215",
        1215,
    )
    assert _registry(tmp_path).freeze_family(ms.FAMILY_ID, spec) == V1_FROZEN_HASH
