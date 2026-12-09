"""The real run of the LightGBM challenger (ticket #1306, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.gbm_challenger_run`, a new module,
imported as `gcr`; the machinery is `studies.gbm_challenger`, pinned in test_gbm_challenger.py):

- `CONFIGS` (the frozen LightGBM configs, simplest first), `ROUNDS_GRID`, `NATIVE_NAN` (the
  config whose native-NaN twin is the counted extra variant).
- `study_spec()`: `gbm_challenger.build_spec(win_return_run.study_spec(), configs=CONFIGS,
  rounds_grid=ROUNDS_GRID, native_nan=NATIVE_NAN)`, run metadata allowed on top, stable call to
  call: at most four configs, against #1294's frozen anchor (its spec as `win_return_run` freezes
  it, so the anchor hash is the one the registry holds for `win_return.FAMILY_ID`), with its
  decisions BET and T-3, its quarters, folds, fills, late tier and eligibility.
- `run_study(*, out_dir, registry, spec=None, load=None, log=None) -> RunOutcome(spec_hash,
  report_path, failed)` (spec None: `study_spec()`; load None: the store read, not pinned here).
  An `out_dir` inside the repository is refused before anything is frozen or read. Otherwise the
  spec is frozen with `registry.freeze_family(gbm_challenger.FAMILY_ID, spec)` before
  `load(spec)` is called; the run scores (`gbm_challenger.score_study`) and writes the private
  report through `core.eval.reports.write_report` under `out_dir`. A failure after the freeze
  appends one failed record per member x decision, with the identity a scored run gives it and
  the error in notes["error"], and re-raises, so a later successful rerun adds no variant. The
  anchor's own freeze is never touched and the holdout is never opened.

The anchor's artifacts are written by hand (`gbm_challenger_synth`); the anchor here is an oracle,
so the challenger loses and no money row is added.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json

import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import gbm_challenger as gc
from horsetrack.countries.japan.studies import gbm_challenger_run as gcr
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies import win_return_run as wrr

import gbm_challenger_synth as gs

FAST = {"learning_rate": 0.2, "min_data_in_leaf": 40, "num_threads": 1, "seed": 0}
SAME_AS_ANCHOR = (
    "decisions",
    "quarters",
    "embargo_days",
    "inner_splits",
    "families",
    "fills",
    "late",
    "eligibility",
    "settlement",
    "bootstrap",
    "odds_edges",
    "null_seeds",
)


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


@pytest.fixture(scope="module")
def world():
    return {"BET": gs.world()["BET"]}


def _small():
    anchor = gs.anchor_spec(decisions=["BET"], quarters=["2021Q1"])
    spec = gc.build_spec(
        anchor,
        configs={"leaves7": {**FAST, "num_leaves": 7}},
        rounds_grid=[0, 4],
        native_nan="leaves7",
    )
    return anchor, spec


def _ready(tmp_path, world):
    """A registry holding the anchor frozen, and the anchor's export under the data dir."""
    anchor, spec = _small()
    registry = gs.registry(tmp_path)
    anchor_hash = registry.freeze_family(wr.FAMILY_ID, anchor)
    gs.write_anchor(tmp_path / "data", anchor, anchor_hash, world, gs.strong_anchor_p)
    return registry, anchor, spec


def _pairs(records) -> list[tuple[str, str]]:
    return sorted((r.params["member"], r.params["decision"]) for r in records)


def _all_pairs(spec) -> list[tuple[str, str]]:
    return sorted((m["name"], d) for m in spec["members"] for d in spec["decisions"])


def test_study_spec_freezes_at_most_four_configs_against_the_frozen_1294_anchor(tmp_path):
    spec = gcr.study_spec()
    assert gcr.study_spec() == spec
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == gc.FAMILY_ID
    assert 1 <= len(spec["configs"]) <= 4
    assert list(spec["configs"]) == list(gcr.CONFIGS)
    assert gcr.NATIVE_NAN in spec["configs"]
    anchor = wrr.study_spec()
    assert spec["anchor"]["family_id"] == wr.FAMILY_ID
    assert spec["anchor"]["spec_hash"] == gs.frozen_hash(wr.FAMILY_ID, anchor)
    for key in SAME_AS_ANCHOR:
        assert spec[key] == anchor[key], key
    assert spec["decisions"] == ["BET", "T-3"]
    members = spec["members"]
    assert len(members) == len(spec["configs"]) + 1
    assert sum(bool(m["native_nan"]) for m in members) == 1
    assert spec["variants"] == len(members) * 2
    registry = gs.registry(tmp_path / "frozen")
    registry.freeze_family(gc.FAMILY_ID, spec)
    assert registry.frozen_spec(gc.FAMILY_ID) == spec


def test_run_freezes_before_reading_then_scores_every_member_and_writes_the_private_report(
    tmp_path, world
):
    registry, anchor, spec = _ready(tmp_path, world)
    calls = []

    def load(handed):
        assert registry.frozen_spec(gc.FAMILY_ID) == spec  # frozen before any read
        assert registry.records(gc.FAMILY_ID) == []  # nothing scored yet
        calls.append(handed)
        return {d: f.copy() for d, f in world.items()}

    out = tmp_path / "reports"
    outcome = gcr.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(gc.FAMILY_ID)
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    records = registry.records(gc.FAMILY_ID)
    assert _pairs(records) == _all_pairs(spec)  # the oracle anchor: no money row
    assert all(r.status == "scored" for r in records)
    assert registry.family_size(gc.FAMILY_ID) == spec["variants"]
    assert registry.frozen_spec(wr.FAMILY_ID) == anchor  # the anchor's freeze untouched
    assert all(r.holdout_open is None for r in registry.records())


def test_a_report_dir_inside_the_repository_is_refused_before_anything_is_frozen_or_read(
    tmp_path,
):
    _, spec = _small()
    registry = gs.registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        gcr.run_study(out_dir=env.repo_root() / "docs", registry=registry, spec=spec, load=load)
    assert calls == []
    assert registry.frozen_spec(gc.FAMILY_ID) is None
    assert registry.records() == []


def test_a_failed_read_records_every_member_failed_and_a_rerun_adds_no_variant(tmp_path, world):
    registry, _, spec = _ready(tmp_path, world)

    def broken(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        gcr.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=broken)
    assert registry.frozen_spec(gc.FAMILY_ID) == spec
    records = registry.records(gc.FAMILY_ID)
    assert _pairs(records) == _all_pairs(spec)
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
    assert registry.family_size(gc.FAMILY_ID) == spec["variants"]

    gcr.run_study(
        out_dir=tmp_path / "reports",
        registry=registry,
        spec=spec,
        load=lambda handed: {d: f.copy() for d, f in world.items()},
    )
    assert registry.family_size(gc.FAMILY_ID) == spec["variants"]  # failures counted once
    scored = [r for r in registry.records(gc.FAMILY_ID) if r.status == "scored"]
    assert _pairs(scored) == _all_pairs(spec)


def _tree(root) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_the_command_runs_the_study_and_prints_its_outcome_but_commits_no_registry_summary(
    tmp_path, monkeypatch
):
    """The family's money record exists only when the chosen member wins, so its committed
    summary (rows, their absence, the money variant's label) would sign the selection's outcome,
    which D21 bars from the public repo: `japan gbm-challenger` writes nothing under
    `summary_dir("japan")` (no family file, the index untouched) and still runs and prints."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    root = tmp_path / "repo"
    summary = root / "docs" / "experiments" / "registry" / "japan"
    summary.mkdir(parents=True)
    (summary / "README.md").write_text(
        "# Experiment registry index\n\n- [japan-other-v1](japan-other-v1.md)\n", "utf-8"
    )
    (summary / "japan-other-v1.md").write_text("# japan-other-v1\n", "utf-8")
    monkeypatch.setattr("horsetrack.core.env.repo_root", lambda: root)
    before = _tree(root)

    _, spec = _small()
    report = tmp_path / "reports" / "gbm-challenger" / "synthetic.md"
    calls = []

    def fake_run_study(*, out_dir, registry, workers=1, **_):
        """The run's registry effect: the spec frozen and one licensed record per member x
        decision in the command's registry; no store read, no fit."""
        calls.append((out_dir, workers))
        spec_hash = registry.freeze_family(gc.FAMILY_ID, spec)
        registry.append_many(
            gc.member_record(
                spec,
                member,
                decision,
                git_sha="0" * 40,
                sources=gcr.SOURCES,
                data_builds={},
                status="failed",
                notes={"error": "synthetic"},
            )
            for decision in spec["decisions"]
            for member in gc.member_names(spec)
        )
        assert registry.records(gc.FAMILY_ID)  # a summary writer would have rows to write
        return gcr.RunOutcome(spec_hash=spec_hash, report_path=report, failed=3)

    monkeypatch.setattr(gcr, "run_study", fake_run_study)
    out = tmp_path / "reports"
    result = CliRunner().invoke(
        app, ["japan", "gbm-challenger", "--out", str(out), "--workers", "3"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [(out, 3)]  # the study still runs, with the command's options
    printed = json.loads(result.stdout)
    assert printed == {
        "family_id": gc.FAMILY_ID,
        "spec_hash": gs.frozen_hash(gc.FAMILY_ID, spec),
        "report_path": str(report),
        "failures": 3,
    }
    assert not (summary / f"{gc.FAMILY_ID}.md").exists()
    assert _tree(root) == before  # no family file, the index untouched, nothing else written
