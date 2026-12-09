"""The real run of the LightGBM challenger rerun with wave 3's concepts (ticket #1338, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.gbm_challenger_wave3_run`, a new module,
imported as `gwr`; the machinery is `studies.gbm_challenger_wave3` (`gw`), pinned in
test_gbm_challenger_wave3.py). The owner's decisions of 2026-12-09 govern:

- `CONFIGS`, `ROUNDS_GRID`, `NATIVE_NAN`: #1306's members unchanged (`gbm_challenger_run`'s).
- `study_spec()`: `gw.build_spec` against #1328's anchor as `win_return_run` freezes it
  (`japan-win-return-v3`, spec sha256 `ANCHOR_HASH`) and #1306's family as `gbm_challenger_run`
  froze it (`japan-gbm-challenger-v1`, spec sha256 `V1_HASH`), on the full 13-concept store: the
  anchor's wave 1+2 families, wave 3's (`missing_values_wave3.FAMILIES`: course_draw, going,
  field_relative) and jrdb_joa and debut (`missing_values_wave3.CHECKED`, their pre-registered
  handful), every concept at the fill it declares at each decision (`Concept.fill_at`; course_draw
  keeps fold_mean, #1339); decisions BET and T-3, BET primary; the native-NaN twin beside the
  filled members; stable call to call; it no longer says wave 3 is left out.
- #1306's frozen spec is unchanged: `gbm_challenger_run.study_spec()` still hashes to `V1_HASH`
  (keep everything: the v1 family stays reproducible).
- `run_study(*, out_dir, registry, spec=None, load=None, log=None, workers=1) -> RunOutcome(
  spec_hash, report_path, failed)`: an `out_dir` inside the repository is refused before anything
  is frozen or read; otherwise the spec is frozen under `gw.FAMILY_ID` before `load(spec)` is
  called, scored (`gw.score_study`) and the private report written through `write_report` under
  `out_dir`. A failure after the freeze appends one failed record per member x decision and
  re-raises, so a later rerun adds no variant. The anchor's and #1306's freezes are never touched
  and the holdout is never opened.

The anchor's and #1306's exports are written by hand; the anchor is an oracle here, so no money row.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json

import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features.registry import default_registry as feature_registry
from horsetrack.countries.japan.studies import gbm_challenger as gc
from horsetrack.countries.japan.studies import gbm_challenger_run as gcr
from horsetrack.countries.japan.studies import gbm_challenger_wave3 as gw
from horsetrack.countries.japan.studies import gbm_challenger_wave3_run as gwr
from horsetrack.countries.japan.studies import missing_values_wave3 as mv3
from horsetrack.countries.japan.studies import win_return_run as wrr

import gbm_challenger_synth as gs
import gbm_challenger_wave3_synth as g3

# The hashes the registry froze #1328's anchor and #1306's family under (docs/ledger.md, the
# experiment reports win-return-japan.md and gbm-challenger-japan.md).
ANCHOR_HASH = "7943ca0d4de27be564705751bef50f8ad32d86a170c349298024bf2961164eca"
V1_HASH = "e8f8dcafb0e1be662e789ccaf3094cc661ef6cdb2e503b62e5f24760d1dc42b2"
WAVE3 = ("course_draw", "going", "field_relative")
FAST = {"learning_rate": 0.2, "min_data_in_leaf": 40, "num_threads": 1, "seed": 0}
EXPORTED = "p7"


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


@pytest.fixture(scope="module")
def world():
    return {"BET": g3.world()["BET"]}


# ---------------------------------------------------------------------------------------------
# The frozen spec
# ---------------------------------------------------------------------------------------------


def test_1306s_frozen_spec_is_unchanged():
    assert gc.FAMILY_ID == g3.V1_FAMILY and gc.TICKET == 1306
    assert _spec_hash(gcr.study_spec()) == V1_HASH


def test_study_spec_is_v2_on_the_13_concept_store_against_1328s_anchor_and_1306s_family(tmp_path):
    spec = gwr.study_spec()
    assert gwr.study_spec() == spec
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == gw.FAMILY_ID == g3.V2_FAMILY
    assert spec["ticket"] == 1338

    anchor = wrr.study_spec()
    assert spec["anchor"]["family_id"] == g3.ANCHOR_FAMILY
    assert spec["anchor"]["spec_hash"] == ANCHOR_HASH == gs.frozen_hash(g3.ANCHOR_FAMILY, anchor)
    assert spec["previous"]["family_id"] == g3.V1_FAMILY
    assert spec["previous"]["spec_hash"] == V1_HASH
    assert spec["previous"]["members"] == [m["name"] for m in gcr.study_spec()["members"]]

    features = feature_registry()
    concepts = set(features.concepts())
    assert len(concepts) == 13
    families = spec["families"]
    assert set(families) == concepts
    for family, columns in wrr.FAMILIES.items():
        assert families[family] == columns, family
    for family in WAVE3:
        assert families[family] == mv3.FAMILIES[family], family
    for family in ("jrdb_joa", "debut"):
        assert families[family] == mv3.CHECKED[family], family
    for decision in ("BET", "T-3"):
        assert set(spec["fills"][decision]) == concepts
        for family in concepts:
            want = features.concept(family).fill_at(decision).value
            assert spec["fills"][decision][family] == want, (decision, family)
        assert spec["fills"][decision]["course_draw"] == "fold_mean"
    assert spec["late"] == anchor["late"]
    assert "wave_3" not in spec.get("not_in_this_run", {})

    assert spec["decisions"] == ["BET", "T-3"] and spec["primary_decision"] == "BET"
    assert spec["configs"] == gcr.CONFIGS == gwr.CONFIGS
    assert sorted(spec["rounds_grid"]) == sorted(gcr.ROUNDS_GRID) == sorted(gwr.ROUNDS_GRID)
    assert gwr.NATIVE_NAN == gcr.NATIVE_NAN
    native = [m for m in spec["members"] if m["native_nan"]]
    assert [m["config"] for m in native] == [gcr.NATIVE_NAN]
    filled = [m["config"] for m in spec["members"] if not m["native_nan"]]
    assert filled == list(gcr.CONFIGS)
    assert spec["variants"] == len(spec["members"]) * 2
    registry = gs.registry(tmp_path / "frozen")
    registry.freeze_family(gw.FAMILY_ID, spec)
    assert registry.frozen_spec(gw.FAMILY_ID) == spec


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


def _small():
    anchor = gs.anchor_spec(decisions=["BET"], quarters=["2021Q1"])
    previous = gc.build_spec(
        anchor, configs={EXPORTED: {**FAST, "num_leaves": 7}}, rounds_grid=[0, 4], native_nan="p7"
    )
    spec = gw.build_spec(
        anchor,
        previous,
        added=g3.ADDED,
        added_fills={"BET": g3.ADDED_FILLS["BET"]},
        configs={"leaves7": {**FAST, "num_leaves": 7}},
        rounds_grid=[0, 4],
        native_nan="leaves7",
    )
    return anchor, previous, spec


def _ready(tmp_path, world):
    """A registry holding the anchor and #1306 frozen, and both exports under the data dir."""
    anchor, previous, spec = _small()
    registry = gs.registry(tmp_path)
    anchor_hash = registry.freeze_family(g3.ANCHOR_FAMILY, anchor)
    previous_hash = registry.freeze_family(g3.V1_FAMILY, previous)
    gs.write_anchor(tmp_path / "data", anchor, anchor_hash, world, gs.strong_anchor_p)
    g3.write_previous(tmp_path / "data", previous, previous_hash, world, EXPORTED)
    return registry, anchor, previous, spec


def _pairs(records) -> list[tuple[str, str]]:
    return sorted((r.params["member"], r.params["decision"]) for r in records)


def _all_pairs(spec) -> list[tuple[str, str]]:
    return sorted((m["name"], d) for m in spec["members"] for d in spec["decisions"])


def test_run_freezes_before_reading_then_scores_every_member_and_writes_the_private_report(
    tmp_path, world
):
    registry, anchor, previous, spec = _ready(tmp_path, world)
    calls = []

    def load(handed):
        assert registry.frozen_spec(gw.FAMILY_ID) == spec  # frozen before any read
        assert registry.records(gw.FAMILY_ID) == []
        calls.append(handed)
        return {d: f.copy() for d, f in world.items()}

    out = tmp_path / "reports"
    outcome = gwr.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(gw.FAMILY_ID)
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    records = registry.records(gw.FAMILY_ID)
    assert _pairs(records) == _all_pairs(spec)  # the oracle anchor: no money row
    assert all(r.status == "scored" for r in records)
    assert registry.family_size(gw.FAMILY_ID) == spec["variants"]
    assert registry.frozen_spec(g3.ANCHOR_FAMILY) == anchor  # the freezes untouched
    assert registry.frozen_spec(g3.V1_FAMILY) == previous
    assert registry.records(g3.V1_FAMILY) == []
    assert all(r.holdout_open is None for r in registry.records())


def test_a_report_dir_inside_the_repository_is_refused_before_anything_is_frozen_or_read(
    tmp_path,
):
    _, _, spec = _small()
    registry = gs.registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        gwr.run_study(out_dir=env.repo_root() / "docs", registry=registry, spec=spec, load=load)
    assert calls == []
    assert registry.frozen_spec(gw.FAMILY_ID) is None
    assert registry.records() == []


def test_a_failed_read_records_every_member_failed_and_a_rerun_adds_no_variant(tmp_path, world):
    registry, _, _, spec = _ready(tmp_path, world)

    def broken(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        gwr.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=broken)
    records = registry.records(gw.FAMILY_ID)
    assert _pairs(records) == _all_pairs(spec)
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)

    gwr.run_study(
        out_dir=tmp_path / "reports",
        registry=registry,
        spec=spec,
        load=lambda handed: {d: f.copy() for d, f in world.items()},
    )
    assert registry.family_size(gw.FAMILY_ID) == spec["variants"]  # failures counted once
    scored = [r for r in registry.records(gw.FAMILY_ID) if r.status == "scored"]
    assert _pairs(scored) == _all_pairs(spec)
