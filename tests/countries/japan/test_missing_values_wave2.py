"""Wave 2 of the missing-value study (#1240; docs/feature-spec.md 1.2 steps 1-7).

The #1215 protocol, run on the wave-2 families (connections, workouts, body_weight, pedigree,
attributes), one family at a time against the fixed base (stage 1), then the assembled policy of
all eight families jointly (stage 2). Contract pinned here
(`horsetrack.countries.japan.studies.missing_values_wave2`, a new module, reusing
`studies.missing_values` (ms) and `studies.missing_values_run` (run)):

- `FAMILY_ID == "japan-missing-values-v2"`, `HYPOTHESIS_ID == "E1240"`, `TICKET == 1240`.
- `build_spec(*, fixed, families, menu, neutral, quarters, decision, penalty_grid, inner_splits,
  embargo_days, bootstrap)`: `ms.build_spec` of the staged families under this module's
  family_id, hypothesis_id and ticket, plus the joint stage's fixed part, so the joint procedure
  is frozen with the rest. `fixed` maps each fixed (wave-1) family to `{"columns": [...], "fill":
  <Fill value>}`, plus `"neutral": {column: value}` when its fill is "neutral". Plain JSON. A fixed
  fill outside the menu, a fixed neutral fill without a value per column, or a fixed family that
  is also staged is a ValueError.
- `study_spec()`: the real spec. Staged families exactly the five wave-2 concepts, each a handful
  (1 to 8, distinct) of that concept's declared features; menu fold_mean, median, race_mean, then
  "neutral" only for a family with a natural neutral (and then a neutral value for every one of
  its columns), then native_nan; quarters `ms.DEV_QUARTERS` from 2013Q1 on (owner, #1236: the
  connections priors were tuned on rides before 2013-01-01); decision, model, baselines, penalty
  grid, inner splits, embargo, bootstrap (seed 1215) and choice rule equal to wave 1's
  `run.study_spec()`. Fixed: wave 1's `run.FAMILIES`, each with the fill its Concept declares
  (`default_registry().concept(name).fill`).
- Stage 1 is `ms.score_study` on that spec: refused unless frozen under `FAMILY_ID`; records carry
  the wave-2 family, hypothesis and ticket.
- `score_joint(frame, *, spec, chosen, registry, git_sha, sources=(), data_builds=None, log=None)`:
  refused (`ms.SpecNotFrozen`) unless `registry.frozen_spec(FAMILY_ID) == spec`; `chosen` must map
  every staged family, and only those, to a fill on its menu (else ValueError); both checks before
  any record. One within-race conditional logit with every family's columns (fixed families with
  their fixed fill, staged ones with `chosen`) at the market offset, fitted per quarter on the
  outer training rows under the frozen protocol. Returns an object with `losses` (indexed by
  race_id: quarter, meeting_id, ll_market, ll_joint; every race of every scored quarter) and
  `table` (`ms.paired_table(losses, ["joint"], ...)` at the spec's bootstrap). One registry record
  per quarter (params stage "joint", quarter): scored with FoldMetric "gain_vs_market" (the
  quarter's mean ll_market - ll_joint, n its races), or failed with notes["error"].
- `run_study(*, out_dir, registry, spec=None, load=None, log=None)`: as wave 1's `run.run_study`:
  `out_dir` inside the repository refused before any read; freezes `FAMILY_ID` before the one
  `load(spec)`; stage 1, then the joint stage; `chosen` is stage 1's choice (the joint changes no
  fill); the private report through `write_report` under `out_dir`; a failure after the freeze
  appends failed records and re-raises; the holdout is never opened.

Expected values come from the planted synthetic world (`missing_values_synth`: a1 carries an
effect, a missing b1 marks a weaker runner), hand winner losses, the shared `paired_bootstrap`,
the real run registry's declarations and wave 1's frozen spec; never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
from datetime import date

import numpy as np
import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval import holdout
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features.registry import Fill, default_registry
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run
from horsetrack.countries.japan.studies import missing_values_wave2 as w2

from missing_values_synth import FIELD, hand_winner_loss, make_world, quarter_of

WAVE_TWO = {"connections", "workouts", "body_weight", "pedigree", "attributes"}
WAVE_ONE = ("market", "jrdb", "form")
FLAGGED = ["fold_mean", "median", "race_mean"]
BOOT = {"n_boot": 200, "level": 0.95, "seed": 11}
SCORED = ["2015Q2", "2015Q4"]
EMPTY = "2016Q2"  # after the synthetic world ends: no test row
BETA_MENU = ["fold_mean", "median", "race_mean", "native_nan"]
COLUMNS = ["race_id", "race_date", "meeting_id", "won", "q", "a1", "a2", "b1"]
GIT = "0" * 40


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _quarter_start(label: str) -> date:
    return date(int(label[:4]), 3 * (int(label[5]) - 1) + 1, 1)


def _args(**changes) -> dict:
    args = dict(
        fixed={"alpha": {"columns": ["a1", "a2"], "fill": "fold_mean"}},
        families={"beta": ["b1"]},
        menu={"beta": BETA_MENU},
        neutral={},
        quarters=[*SCORED, EMPTY],
        decision="T-10",
        penalty_grid=[0.1, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )
    args.update(changes)
    return args


def _spec(**changes) -> dict:
    return w2.build_spec(**_args(**changes))


def _joint_records(registry: Registry) -> list:
    return [r for r in registry.records(w2.FAMILY_ID) if r.params.get("stage") == "joint"]


def _stage_one_records(registry: Registry) -> list:
    return [
        r
        for r in registry.records(w2.FAMILY_ID)
        if r.params.get("stage") != "joint" and "quarter" in r.params
    ]


# ---------------------------------------------------------------------------------------------
# The identity and the real spec
# ---------------------------------------------------------------------------------------------


def test_wave_two_is_its_own_family_hypothesis_and_ticket():
    assert w2.FAMILY_ID == "japan-missing-values-v2" != ms.FAMILY_ID
    assert w2.HYPOTHESIS_ID == "E1240"
    assert w2.TICKET == 1240


def test_study_spec_pre_registers_the_wave_two_families_on_the_frozen_protocol():
    spec = w2.study_spec()
    v1 = run.study_spec()
    features = default_registry()
    assert json.loads(json.dumps(spec)) == spec
    assert (spec["family_id"], spec["hypothesis_id"], spec["ticket"]) == (
        "japan-missing-values-v2",
        "E1240",
        1240,
    )
    assert set(spec["families"]) == WAVE_TWO
    for family, columns in spec["families"].items():
        own = {f.name for f in features.concept(family).features}
        assert 1 <= len(columns) <= 8, family
        assert len(set(columns)) == len(columns), family
        assert set(columns) <= own, (family, sorted(set(columns) - own))
        menu = spec["menu"][family]
        assert menu in ([*FLAGGED, "native_nan"], [*FLAGGED, "neutral", "native_nan"]), family
        if "neutral" in menu:
            assert set(spec["neutral"][family]) == set(columns), family
        else:
            assert not spec["neutral"].get(family), family
    # Owner (#1236): every scored quarter on or after 2013-Q1; the set is exactly that filter.
    expected = [q for q in ms.DEV_QUARTERS if _quarter_start(q) >= date(2013, 1, 1)]
    assert spec["quarters"] == expected
    assert expected and "2008Q2" not in expected and "2011Q1" not in expected
    assert all(_quarter_start(q) >= date(2013, 1, 1) for q in spec["quarters"])
    # Everything else as #1215 froze it.
    for key in ("decision", "model", "baselines", "penalty_grid", "inner_splits", "choice"):
        assert spec[key] == v1[key], key
    assert spec["decision"] == "T-10"
    assert spec["embargo_days"] == load_country_scheme("japan").embargo_days == v1["embargo_days"]
    assert spec["bootstrap"] == run.bootstrap_settings() == v1["bootstrap"]
    assert spec["bootstrap"]["seed"] == 1215
    assert w2.study_spec() == spec


def test_study_spec_freezes_the_joint_policy_of_wave_one_s_declared_fills():
    spec = w2.study_spec()
    features = default_registry()
    fixed = {}
    for family in WAVE_ONE:
        fill = features.concept(family).fill
        assert isinstance(fill, Fill), family
        fixed[family] = {"columns": list(run.FAMILIES[family]), "fill": fill.value}
        if fill is Fill.NEUTRAL:
            fixed[family]["neutral"] = dict(run.NEUTRAL[family])
    built = w2.build_spec(
        fixed=fixed,
        families=spec["families"],
        menu=spec["menu"],
        neutral=spec["neutral"],
        quarters=spec["quarters"],
        decision=spec["decision"],
        penalty_grid=spec["penalty_grid"],
        inner_splits=spec["inner_splits"],
        embargo_days=spec["embargo_days"],
        bootstrap=spec["bootstrap"],
    )
    assert {k: spec[k] for k in built} == built


@pytest.mark.parametrize("name", sorted(WAVE_TWO))
def test_each_wave_two_concept_declares_a_fill_from_its_frozen_menu(name):
    # Red until the real run: the fill comes from it and is not pinned, only that it is on the
    # family's pre-registered menu.
    fill = default_registry().concept(name).fill
    assert isinstance(fill, Fill), (name, fill)
    assert fill.value in w2.study_spec()["menu"][name]


# ---------------------------------------------------------------------------------------------
# build_spec: the joint policy is part of what is frozen
# ---------------------------------------------------------------------------------------------


def test_build_spec_freezes_the_fixed_policy_under_the_wave_two_identity(tmp_path):
    spec = _spec()
    assert json.loads(json.dumps(spec)) == spec
    assert (spec["family_id"], spec["hypothesis_id"], spec["ticket"]) == (
        w2.FAMILY_ID,
        w2.HYPOTHESIS_ID,
        w2.TICKET,
    )
    assert spec["families"] == {"beta": ["b1"]}
    assert spec["menu"] == {"beta": BETA_MENU}
    assert spec["quarters"] == [*SCORED, EMPTY]
    assert spec["bootstrap"] == BOOT
    assert _spec() == spec
    for fixed in (
        {"alpha": {"columns": ["a1", "a2"], "fill": "median"}},
        {"alpha": {"columns": ["a1"], "fill": "fold_mean"}},
        {"alpha": {"columns": ["a1", "a2"], "fill": "neutral", "neutral": {"a1": 0.0, "a2": 0.0}}},
    ):
        assert _spec(fixed=fixed) != spec, fixed
    registry = _registry(tmp_path)
    first = registry.freeze_family(w2.FAMILY_ID, spec)
    assert registry.freeze_family(w2.FAMILY_ID, _spec()) == first


@pytest.mark.parametrize(
    "fixed",
    [
        {"alpha": {"columns": ["a1", "a2"], "fill": "zero"}},
        {"alpha": {"columns": ["a1", "a2"], "fill": "neutral"}},
        {"alpha": {"columns": ["a1", "a2"], "fill": "neutral", "neutral": {"a1": 0.0}}},
        {"beta": {"columns": ["b1"], "fill": "median"}},  # beta is staged, not fixed
    ],
    ids=["off-menu", "neutral-without-values", "neutral-missing-a-column", "staged-and-fixed"],
)
def test_build_spec_refuses_a_bad_fixed_policy(fixed):
    with pytest.raises(ValueError):
        _spec(fixed=fixed)


# ---------------------------------------------------------------------------------------------
# Stage 1 and the joint stage on a planted world
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    return make_world(1240)[COLUMNS]


@pytest.fixture(scope="module")
def stage_one(world, tmp_path_factory):
    spec = _spec()
    registry = _registry(tmp_path_factory.mktemp("stage-one"))
    registry.freeze_family(w2.FAMILY_ID, spec)
    result = ms.score_study(world, spec=spec, registry=registry, git_sha=GIT)
    return {"spec": spec, "registry": registry, "result": result}


def _joint(world, tmp_path_factory, fill: str) -> dict:
    spec = _spec()
    registry = _registry(tmp_path_factory.mktemp(f"joint-{fill}"))
    registry.freeze_family(w2.FAMILY_ID, spec)
    result = w2.score_joint(world, spec=spec, chosen={"beta": fill}, registry=registry, git_sha=GIT)
    return {"spec": spec, "registry": registry, "result": result}


@pytest.fixture(scope="module")
def joint(world, tmp_path_factory):
    return _joint(world, tmp_path_factory, "fold_mean")


@pytest.fixture(scope="module")
def joint_native(world, tmp_path_factory):
    return _joint(world, tmp_path_factory, "native_nan")


def test_stage_one_is_gated_and_recorded_under_the_wave_two_family(world, stage_one, tmp_path):
    registry = stage_one["registry"]
    runs = _stage_one_records(registry)
    assert {(r.family_id, r.hypothesis_id, r.ticket) for r in runs} == {
        ("japan-missing-values-v2", "E1240", 1240)
    }
    keys = sorted((r.params["family"], r.params["variant"], r.params["quarter"]) for r in runs)
    variants = [*ms.BASELINES, *BETA_MENU]
    assert keys == sorted(("beta", v, q) for v in variants for q in [*SCORED, EMPTY])
    assert {r.status for r in runs if r.params["quarter"] == EMPTY} == {"failed"}
    assert set(stage_one["result"].chosen) == {"beta"}
    assert stage_one["result"].chosen["beta"] in BETA_MENU
    other = _registry(tmp_path)
    other.freeze_family(ms.FAMILY_ID, stage_one["spec"])  # frozen under wave 1's family only
    with pytest.raises(ms.SpecNotFrozen):
        ms.score_study(world, spec=stage_one["spec"], registry=other, git_sha=GIT)
    assert other.records() == []


def test_the_joint_model_scores_every_race_of_each_scored_quarter(world, joint):
    losses = joint["result"].losses
    test = world[world["race_date"].map(quarter_of).isin(SCORED).to_numpy()]
    assert set(losses.index) == set(test["race_id"])
    assert sorted(losses["quarter"].unique()) == SCORED
    market = hand_winner_loss(test, "q")
    np.testing.assert_allclose(
        losses.loc[market.index, "ll_market"].to_numpy(), market.to_numpy(), rtol=1e-9
    )
    assert np.isfinite(losses["ll_joint"].to_numpy(dtype=float)).all()


def _clearly_better(losses_worse, losses_better, meetings) -> bool:
    diff = losses_worse - losses_better
    return paired_bootstrap(diff, meetings, **BOOT).lo > 0


def test_the_joint_model_holds_every_family_each_with_its_fill(joint, joint_native, stage_one):
    fold, native = joint["result"].losses, joint_native["result"].losses
    races = fold.index
    meetings = fold["meeting_id"]
    # Fixed alpha (a1 carries the effect) and staged beta (a missing b1 marks a weaker runner,
    # seen only through fold_mean's flags) in one model: it beats the market ...
    assert _clearly_better(fold["ll_market"], fold["ll_joint"], meetings)
    # ... beats beta alone with the same fill (so alpha is in it) ...
    beta_alone = stage_one["result"].losses["beta"].loc[races, "ll_fold_mean"]
    assert _clearly_better(beta_alone, fold["ll_joint"], meetings)
    # ... and beats the same policy with beta's chosen fill native_nan (no flag: beta's signal is
    # lost), so the chosen fill is the one used.
    assert set(native.index) == set(races)
    assert _clearly_better(native.loc[races, "ll_joint"], fold["ll_joint"], meetings)


def test_the_joint_table_and_one_record_per_quarter(joint):
    result, registry = joint["result"], joint["registry"]
    expected = ms.paired_table(result.losses, ["joint"], **BOOT)
    keys = ["variant", "period", "subset"]
    table = result.table[list(expected.columns)].sort_values(keys).reset_index(drop=True)
    np.testing.assert_array_equal(
        table[keys].to_numpy(), expected.sort_values(keys).reset_index(drop=True)[keys].to_numpy()
    )
    np.testing.assert_allclose(
        table[["races", "meetings", "gain", "lo", "hi"]].to_numpy(dtype=float),
        expected.sort_values(keys)
        .reset_index(drop=True)[["races", "meetings", "gain", "lo", "hi"]]
        .to_numpy(dtype=float),
        rtol=1e-9,
        equal_nan=True,
    )
    runs = _joint_records(registry)
    assert sorted(r.params["quarter"] for r in runs) == sorted([*SCORED, EMPTY])
    for r in runs:
        assert (r.family_id, r.hypothesis_id, r.ticket) == (
            "japan-missing-values-v2",
            "E1240",
            1240,
        )
        if r.params["quarter"] == EMPTY:
            assert r.status == "failed"
            assert r.notes and r.notes.get("error")
            continue
        assert r.status == "scored"
        sub = result.losses[result.losses["quarter"] == r.params["quarter"]]
        metric = [m for m in r.metrics if m.metric == "gain_vs_market"]
        assert len(metric) == 1
        gain = (sub["ll_market"] - sub["ll_joint"]).mean()
        assert metric[0].value == pytest.approx(gain, rel=1e-9, abs=1e-12)
        assert metric[0].n == len(sub)


@pytest.mark.parametrize(
    "chosen",
    [{}, {"beta": "neutral"}, {"beta": "zero"}, {"beta": "median", "alpha": "median"}],
    ids=["missing-family", "off-the-family-menu", "off-the-fill-menu", "a-fixed-family"],
)
def test_the_joint_refuses_a_choice_that_is_not_a_staged_fill(world, tmp_path, chosen):
    spec = _spec()
    registry = _registry(tmp_path)
    registry.freeze_family(w2.FAMILY_ID, spec)
    with pytest.raises(ValueError):
        w2.score_joint(world, spec=spec, chosen=chosen, registry=registry, git_sha=GIT)
    assert registry.records() == []


def test_the_joint_refuses_an_unfrozen_spec_or_one_frozen_under_wave_one(world, tmp_path):
    spec = _spec()
    registry = _registry(tmp_path)
    with pytest.raises(ms.SpecNotFrozen):
        w2.score_joint(world, spec=spec, chosen={"beta": "median"}, registry=registry, git_sha=GIT)
    registry.freeze_family(ms.FAMILY_ID, spec)
    with pytest.raises(ms.SpecNotFrozen):
        w2.score_joint(world, spec=spec, chosen={"beta": "median"}, registry=registry, git_sha=GIT)
    registry.freeze_family(w2.FAMILY_ID, _spec(penalty_grid=[1.0]))
    with pytest.raises(ms.SpecNotFrozen):
        w2.score_joint(world, spec=spec, chosen={"beta": "median"}, registry=registry, git_sha=GIT)
    assert registry.records() == []


def test_a_later_quarter_never_reaches_an_earlier_one_in_the_joint(world, joint, tmp_path):
    # Every winner of 2015Q4 moves seat and every present a1 there shifts by 3: a fill, penalty
    # or standardiser fitted beyond the outer training rows would move 2015Q2's joint losses.
    frame = world.copy()
    late = (frame["race_date"].map(quarter_of) == "2015Q4").to_numpy()
    won = frame["won"].to_numpy().copy()
    won[late] = np.roll(won[late].reshape(-1, FIELD), 1, axis=1).ravel()
    frame["won"] = won
    frame.loc[late & frame["a1"].notna().to_numpy(), "a1"] += 3.0
    registry = _registry(tmp_path)
    registry.freeze_family(w2.FAMILY_ID, joint["spec"])
    moved = w2.score_joint(
        frame, spec=joint["spec"], chosen={"beta": "fold_mean"}, registry=registry, git_sha=GIT
    ).losses
    base = joint["result"].losses
    early = base.index[base["quarter"] == "2015Q2"]
    later = base.index[base["quarter"] == "2015Q4"]
    np.testing.assert_allclose(
        moved.loc[early, "ll_joint"].to_numpy(), base.loc[early, "ll_joint"].to_numpy(), rtol=1e-10
    )
    assert np.abs(moved.loc[later, "ll_joint"] - base.loc[later, "ll_joint"]).max() > 0


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


def test_run_freezes_first_scores_both_stages_and_keeps_stage_one_s_choice(
    world, stage_one, tmp_path, monkeypatch
):
    def no_holdout(*args, **kwargs):
        raise AssertionError("the study opened the holdout")

    monkeypatch.setattr(holdout.LockedHoldout, "open", no_holdout)
    registry = _registry(tmp_path)
    spec = _spec()
    calls = []

    def load(handed):
        assert registry.frozen_spec(w2.FAMILY_ID) == spec  # frozen before any read
        assert registry.frozen_spec(ms.FAMILY_ID) is None  # never under wave 1's family
        assert registry.records() == []
        calls.append(handed)
        return world

    out = tmp_path / "reports"
    outcome = w2.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(w2.FAMILY_ID)
    assert outcome.chosen == stage_one["result"].chosen  # the joint stage changes no fill
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    assert registry.records(ms.FAMILY_ID) == []
    assert {(r.hypothesis_id, r.ticket) for r in registry.records()} == {("E1240", 1240)}
    keys = sorted(
        (r.params["family"], r.params["variant"], r.params["quarter"])
        for r in _stage_one_records(registry)
    )
    variants = [*ms.BASELINES, *BETA_MENU]
    assert keys == sorted(("beta", v, q) for v in variants for q in [*SCORED, EMPTY])
    joint = sorted(r.params["quarter"] for r in _joint_records(registry))
    assert joint == sorted([*SCORED, EMPTY])


def test_a_report_dir_inside_the_repository_is_refused_before_any_read(tmp_path):
    registry = _registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        w2.run_study(out_dir=env.repo_root() / "docs", registry=registry, spec=_spec(), load=load)
    assert calls == []
    assert registry.frozen_spec(w2.FAMILY_ID) is None


def test_a_failed_read_after_the_freeze_is_recorded_and_raised(tmp_path):
    registry = _registry(tmp_path)
    spec = _spec()

    def load(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        w2.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=load)
    assert registry.frozen_spec(w2.FAMILY_ID) == spec
    records = registry.records(w2.FAMILY_ID)
    assert records
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
    assert "beta" in {r.params.get("family") for r in records}
    assert {(r.hypothesis_id, r.ticket) for r in records} == {("E1240", 1240)}
    assert registry.records(ms.FAMILY_ID) == []
