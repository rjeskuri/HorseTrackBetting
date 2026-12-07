"""The missing-value study at T-3, the placer's decision time (#1272; feature-spec 1.2 steps 1-7).

#1215 (`japan-missing-values-v1`) and its wave 2 #1240 (`japan-missing-values-v2`) chose each
concept's fill at T-10. This ticket reruns the same frozen protocol at T-3 for every concept whose
T-3 store differs from its T-10 store. Contract pinned here
(`horsetrack.countries.japan.studies.missing_values_t3`, a new module, reusing
`studies.missing_values` (ms), `studies.missing_values_run` (run) and
`studies.missing_values_wave2` (w2)):

- `TICKET == 1272`, `HYPOTHESIS_ID == "E1272"`, `DECISION == "T-3"`, `WAVE_ONE_ID ==
  "japan-missing-values-t3-v1"`, `WAVE_TWO_ID == "japan-missing-values-t3-v2"`.
- `wave_one_spec()` is `run.study_spec()` and `wave_two_spec()` is `w2.study_spec()`, each changed
  only in family_id, hypothesis_id, ticket and decision ("T-3"), plus one added key "scope" (a
  non-blank description of the pre-registered scope rule).
- `store_difference(t10, t3, columns)`: one row per column (in the order given), joined on the
  runner keys (race_id, horse_id); columns "column", "matched" (rows at both decisions),
  "only_t10", "only_t3" (rows at one decision only), "value_differs" (both present, unequal),
  "missing_differs" (missing at exactly one decision) and "reason_differs" (when both frames hold
  `<column>__reason`: the reasons differ). `in_scope(table)`: any difference at all.
- `run_study(*, out_dir, registry, specs=None, load=None, compare=None, declared=None, log=None)`:
  `specs` is `(wave_one, wave_two)` (None: the two real specs), each under its T-3 family id, else
  ValueError before anything is frozen; `out_dir` inside the repository refused before any read;
  both specs frozen before `compare` or `load` is called. `compare(family, columns)` returns that
  family's `store_difference` table, called once for every wave-one family and every wave-two
  staged family; a family is in scope when `in_scope(table)`. `load(spec)` reads the study frame
  at T-3. Stage 1 (`ms.score_study`'s per-family protocol) scores only in-scope families, under
  the T-3 family id of the wave that stages them; the joint stage records one record per quarter
  under `WAVE_TWO_ID`, each in-scope family at its T-3 choice and every other family at its
  declared T-10 fill (`declared`: family -> fill; None: the feature registry's concepts). The
  outcome carries `scope` (family -> bool) and `fills` (family -> {"T-10": ..., "T-3": ...}); the
  private report goes through `write_report` under `out_dir/missing-values/`. A failure after the
  freeze is recorded (status failed) and re-raised. The holdout is never opened.

Expected values come from the planted synthetic world (`missing_values_synth`), hand-built store
frames, wave 1's and wave 2's own frozen specs and #1215's unchanged machinery (`ms.score_study`
on the same frozen specs in a separate registry); never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval import holdout
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run
from horsetrack.countries.japan.studies import missing_values_t3 as t3
from horsetrack.countries.japan.studies import missing_values_wave2 as w2

from missing_values_synth import make_world

W1_ID = "japan-missing-values-t3-v1"
W2_ID = "japan-missing-values-t3-v2"
IDENTITY = ("family_id", "hypothesis_id", "ticket", "decision")
BOOT = {"n_boot": 200, "level": 0.95, "seed": 11}
SCORED = ["2015Q2", "2015Q4"]
ALPHA_MENU = ["fold_mean", "median", "native_nan"]
BETA_MENU = ["fold_mean", "median", "race_mean", "native_nan"]
COLUMNS = ["race_id", "race_date", "meeting_id", "won", "q", "a1", "a2", "b1"]
# The T-10 fills the synthetic families "declare"; both differ from what the planted world makes
# stage 1 choose at T-3 (checked in `ground`), so a run that keeps T-10 everywhere fails.
DECLARED = {"alpha": "median", "beta": "native_nan"}
SCOPE = "synthetic: the families whose T-3 store differs from their T-10 store"
GIT = "0" * 40


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


# ---------------------------------------------------------------------------------------------
# The identity and the real specs
# ---------------------------------------------------------------------------------------------


def test_the_t3_study_is_its_own_ticket_hypothesis_decision_and_families():
    assert t3.TICKET == 1272
    assert t3.HYPOTHESIS_ID == "E1272"
    assert t3.DECISION == "T-3"
    assert t3.WAVE_ONE_ID == W1_ID
    assert t3.WAVE_TWO_ID == W2_ID
    taken = {ms.FAMILY_ID, w2.FAMILY_ID}
    assert len({W1_ID, W2_ID} | taken) == 4


@pytest.mark.parametrize(
    ("build", "base", "family_id"),
    [
        (lambda: t3.wave_one_spec(), run.study_spec, W1_ID),
        (lambda: t3.wave_two_spec(), w2.study_spec, W2_ID),
    ],
    ids=["wave-one-equals-1215", "wave-two-equals-1240"],
)
def test_the_t3_spec_equals_the_frozen_spec_except_the_decision_time(build, base, family_id):
    spec, frozen = build(), base()
    assert json.loads(json.dumps(spec)) == spec
    assert set(spec) == set(frozen) | {"scope"}
    # Key by key: a drift in quarters, menu, neutral, families, fixed, penalty grid, inner splits,
    # embargo, bootstrap, choice, model, sources or data rules fails here.
    for key in frozen:
        if key in IDENTITY:
            continue
        assert spec[key] == frozen[key], key
    assert (spec["family_id"], spec["hypothesis_id"], spec["ticket"], spec["decision"]) == (
        family_id,
        "E1272",
        1272,
        "T-3",
    )
    assert frozen["decision"] == "T-10"
    assert isinstance(spec["scope"], str) and spec["scope"].strip()
    assert build() == spec


# ---------------------------------------------------------------------------------------------
# store_difference: which concepts differ between the T-10 and the T-3 store
# ---------------------------------------------------------------------------------------------

DIFF_COUNTS = (
    "matched",
    "only_t10",
    "only_t3",
    "value_differs",
    "missing_differs",
    "reason_differs",
)


def _store(*, reasons: bool = True) -> pd.DataFrame:
    # h1 runs in both races with different values, so a join on horse_id alone mismatches.
    frame = pd.DataFrame(
        {
            "race_id": ["r1", "r1", "r1", "r2", "r2", "r2"],
            "horse_id": ["h1", "h2", "h3", "h1", "h2", "h4"],
            "race_date": pd.to_datetime(["2015-05-02"] * 3 + ["2015-05-03"] * 3),
            "x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
            "y": [0.5, np.nan, np.nan, 1.5, 2.5, 3.5],
        }
    )
    if reasons:
        frame["x__reason"] = [None, None, "not_published", None, None, None]
        frame["y__reason"] = [None, "history_absent", "not_yet_available", None, None, None]
    return frame


def _at(frame: pd.DataFrame, race: str, horse: str) -> pd.Series:
    return (frame["race_id"] == race) & (frame["horse_id"] == horse)


def _set(frame, race, horse, column, value):
    frame.loc[_at(frame, race, horse), column] = value
    return frame


def _shuffled(f):
    return f.sample(frac=1.0, random_state=3).reset_index(drop=True)


def _changed_once(f):
    return _set(f, "r2", "h1", "x", 4.5)


def _changed_twice(f):
    return _set(_set(f, "r2", "h1", "x", 4.5), "r1", "h2", "x", 9.0)


def _missing_at_t3(f):
    return _set(_set(f, "r1", "h2", "x", np.nan), "r1", "h2", "x__reason", "not_yet_available")


def _present_at_t3(f):
    return _set(_set(f, "r1", "h3", "x", 3.0), "r1", "h3", "x__reason", None)


def _reason_only(f):
    return _set(f, "r1", "h3", "y__reason", "not_published")


def _dropped(f):
    return f[~_at(f, "r2", "h4")].reset_index(drop=True)


def _added(f):
    extra = f.iloc[[0]].assign(race_id="r3", horse_id="h9")
    return pd.concat([f, extra], ignore_index=True)


# (mutation of the T-3 copy, the counts pinned per column over ZERO (None: not pinned), in scope)
ZERO = {"only_t10": 0, "only_t3": 0, "value_differs": 0, "missing_differs": 0, "reason_differs": 0}
ROWS_T10 = {"matched": 5, "only_t10": 1}
ROWS_T3 = {"matched": 6, "only_t3": 1}
CASES = {
    "identical": (lambda f: f, {"x": {"matched": 6}, "y": {"matched": 6}}, False),
    "shuffled-rows": (_shuffled, {"x": {"matched": 6}, "y": {"matched": 6}}, False),
    "one-changed-value": (_changed_once, {"x": {"value_differs": 1}, "y": {}}, True),
    "two-changed-values": (_changed_twice, {"x": {"value_differs": 2}, "y": {}}, True),
    "missing-at-t3-only": (
        _missing_at_t3,
        {"x": {"missing_differs": 1, "reason_differs": None}, "y": {}},
        True,
    ),
    "missing-at-t10-only": (
        _present_at_t3,
        {"x": {"missing_differs": 1, "reason_differs": None}, "y": {}},
        True,
    ),
    "reason-only": (_reason_only, {"x": {}, "y": {"reason_differs": 1}}, True),
    "row-only-at-t10": (_dropped, {"x": ROWS_T10, "y": ROWS_T10}, True),
    "row-only-at-t3": (_added, {"x": ROWS_T3, "y": ROWS_T3}, True),
}


@pytest.mark.parametrize("case", list(CASES))
def test_store_difference_counts_each_kind_of_difference_per_column(case):
    mutate, pinned, scoped = CASES[case]
    t10 = _store()
    table = t3.store_difference(t10, mutate(_store()), ["x", "y"])
    assert list(table["column"]) == ["x", "y"]
    assert set(DIFF_COUNTS) <= set(table.columns)
    rows = table.set_index("column")
    for column in ("x", "y"):
        # every count not named is 0: a column the mutation leaves alone differs nowhere
        expected = {k: v for k, v in (ZERO | pinned[column]).items() if v is not None}
        for count, value in expected.items():
            assert int(rows.loc[column, count]) == value, (case, column, count)
    assert t3.in_scope(table) == scoped


def test_identical_stores_with_missing_values_and_no_reason_columns_differ_nowhere():
    # Both NaN at the same runners is no difference (NaN != NaN must not count).
    t10, same = _store(reasons=False), _store(reasons=False)
    table = t3.store_difference(t10, same, ["y"])
    row = table.set_index("column").loc["y"]
    assert (int(row["matched"]), int(row["value_differs"]), int(row["missing_differs"])) == (
        6,
        0,
        0,
    )
    assert not t3.in_scope(table)
    changed = _set(_store(reasons=False), "r2", "h4", "y", 7.0)
    assert t3.in_scope(t3.store_difference(t10, changed, ["y"]))


# ---------------------------------------------------------------------------------------------
# The run on a planted world: scope, stage 1 per in-scope family, the joint, the fills
# ---------------------------------------------------------------------------------------------


def _identity(spec: dict, family_id: str) -> dict:
    return spec | {"family_id": family_id, "hypothesis_id": "E1272", "ticket": 1272, "scope": SCOPE}


def _common() -> dict:
    return dict(
        neutral={},
        quarters=SCORED,
        decision="T-3",
        penalty_grid=[0.1, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )


def _wave_one() -> dict:
    spec = ms.build_spec(families={"alpha": ["a1", "a2"]}, menu={"alpha": ALPHA_MENU}, **_common())
    return _identity(spec, W1_ID)


def _wave_two() -> dict:
    spec = w2.build_spec(
        fixed={"alpha": {"columns": ["a1", "a2"], "fill": DECLARED["alpha"]}},
        families={"beta": ["b1"]},
        menu={"beta": BETA_MENU},
        **_common(),
    )
    return _identity(spec, W2_ID)


def _store_of(columns) -> pd.DataFrame:
    frame = pd.DataFrame({"race_id": ["r1", "r1", "r2"], "horse_id": ["h1", "h2", "h1"]})
    for i, c in enumerate(columns):
        frame[c] = [1.0 + i, 2.0 + i, 3.0 + i]
    return frame


@pytest.fixture(scope="module")
def world():
    return make_world(1272)[COLUMNS]


@pytest.fixture(scope="module")
def ground(world, tmp_path_factory):
    """Each family's T-3 choice by #1215's machinery on the same frozen spec (not the module)."""
    chosen = {}
    for spec, family in ((_wave_one(), "alpha"), (_wave_two(), "beta")):
        registry = _registry(tmp_path_factory.mktemp(f"ground-{family}"))
        registry.freeze_family(spec["family_id"], spec)
        chosen[family] = ms.score_study(world, spec=spec, registry=registry, git_sha=GIT).chosen[
            family
        ]
    # The test's power: the T-3 choice differs from the declared T-10 fill for both families.
    assert chosen["alpha"] != DECLARED["alpha"] and chosen["beta"] != DECLARED["beta"]
    return chosen


def _run(world, tmp_path_factory, in_scope: set[str]) -> dict:
    base = tmp_path_factory.mktemp("run-" + "-".join(sorted(in_scope)))
    registry = _registry(base)
    specs = (_wave_one(), _wave_two())
    compared, loaded = [], []

    def frozen_first():
        assert registry.frozen_spec(W1_ID) == specs[0]  # both frozen before any read
        assert registry.frozen_spec(W2_ID) == specs[1]
        assert registry.records() == []

    def compare(family, columns):
        frozen_first()
        compared.append((family, list(columns)))
        t10 = _store_of(columns)
        later = t10.copy()
        if family in in_scope:
            later.loc[0, columns[0]] += 0.5
        return t3.store_difference(t10, later, list(columns))

    def load(handed):
        frozen_first()
        loaded.append(handed)
        return world

    def no_holdout(*args, **kwargs):
        raise AssertionError("the study opened the holdout")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(base / "data"))
        mp.setattr(holdout.LockedHoldout, "open", no_holdout)
        outcome = t3.run_study(
            out_dir=base / "reports",
            registry=registry,
            specs=specs,
            load=load,
            compare=compare,
            declared=dict(DECLARED),
        )
    return {
        "registry": registry,
        "specs": specs,
        "outcome": outcome,
        "compared": compared,
        "loaded": loaded,
        "out": base / "reports",
    }


@pytest.fixture(scope="module")
def alpha_run(world, tmp_path_factory):
    # The expected real case: only the wave-one family (market's analogue) differs at T-3.
    return _run(world, tmp_path_factory, {"alpha"})


@pytest.fixture(scope="module")
def beta_run(world, tmp_path_factory):
    return _run(world, tmp_path_factory, {"beta"})


def _stage_one(registry: Registry, family_id: str) -> list:
    return [
        r
        for r in registry.records(family_id)
        if r.params.get("stage") != "joint" and "quarter" in r.params
    ]


def _joint(registry: Registry) -> list:
    return [r for r in registry.records(W2_ID) if r.params.get("stage") == "joint"]


def _keys(records) -> list:
    return sorted((r.params["family"], r.params["variant"], r.params["quarter"]) for r in records)


def test_the_run_compares_every_family_once_after_freezing_and_reads_at_t3(alpha_run):
    assert sorted(alpha_run["compared"]) == [("alpha", ["a1", "a2"]), ("beta", ["b1"])]
    assert alpha_run["loaded"]
    assert all(handed["decision"] == "T-3" for handed in alpha_run["loaded"])
    registry = alpha_run["registry"]
    assert registry.frozen_spec(W1_ID) == alpha_run["specs"][0]
    assert registry.frozen_spec(W2_ID) == alpha_run["specs"][1]
    assert registry.frozen_spec(ms.FAMILY_ID) is None
    assert registry.frozen_spec(w2.FAMILY_ID) is None
    assert {(r.hypothesis_id, r.ticket) for r in registry.records()} == {("E1272", 1272)}
    assert {r.family_id for r in registry.records()} <= {W1_ID, W2_ID}


@pytest.mark.parametrize(
    ("fixture", "family", "family_id", "menu", "other_id"),
    [
        ("alpha_run", "alpha", W1_ID, ALPHA_MENU, W2_ID),
        ("beta_run", "beta", W2_ID, BETA_MENU, W1_ID),
    ],
    ids=["wave-one-family-in-scope", "wave-two-family-in-scope"],
)
def test_stage_one_scores_only_the_in_scope_family_under_its_t3_wave(
    request, fixture, family, family_id, menu, other_id
):
    result = request.getfixturevalue(fixture)
    registry = result["registry"]
    variants = [*ms.BASELINES, *menu]
    assert _keys(_stage_one(registry, family_id)) == sorted(
        (family, v, q) for v in variants for q in SCORED
    )
    assert _stage_one(registry, other_id) == []  # the out-of-scope family is not scored
    assert {r.status for r in _stage_one(registry, family_id)} == {"scored"}
    scope = {"alpha": family == "alpha", "beta": family == "beta"}
    assert result["outcome"].scope == scope


@pytest.mark.parametrize(
    ("fixture", "t3_family"),
    [("alpha_run", "alpha"), ("beta_run", "beta")],
    ids=["alpha-in-scope", "beta-in-scope"],
)
def test_fills_per_decision_time_and_the_joint_policy(request, ground, fixture, t3_family):
    result = request.getfixturevalue(fixture)
    at_t3 = {f: (ground[f] if f == t3_family else DECLARED[f]) for f in ("alpha", "beta")}
    assert result["outcome"].fills == {
        f: {"T-10": DECLARED[f], "T-3": at_t3[f]} for f in ("alpha", "beta")
    }
    joint = _joint(result["registry"])
    assert sorted(r.params["quarter"] for r in joint) == SCORED
    for r in joint:
        assert (r.family_id, r.hypothesis_id, r.ticket) == (W2_ID, "E1272", 1272)
        assert r.status == "scored"
        assert json.loads(r.components["fill"]) == at_t3
        metric = [m for m in r.metrics if m.metric == "gain_vs_market"]
        assert len(metric) == 1 and metric[0].n > 0
    assert _joint(result["registry"]) and not [
        r for r in result["registry"].records(W1_ID) if r.params.get("stage") == "joint"
    ]


def test_the_private_report_is_written_under_out_dir(alpha_run):
    path = alpha_run["outcome"].report_path
    assert path.is_file()
    assert (alpha_run["out"] / "missing-values").resolve() in path.resolve().parents


# ---------------------------------------------------------------------------------------------
# Refusals and failures
# ---------------------------------------------------------------------------------------------


def _never(*args, **kwargs):
    raise AssertionError("called after a refusal")


def test_a_report_dir_inside_the_repository_is_refused_before_any_read(tmp_path):
    registry = _registry(tmp_path)
    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        t3.run_study(
            out_dir=env.repo_root() / "docs",
            registry=registry,
            specs=(_wave_one(), _wave_two()),
            load=_never,
            compare=_never,
            declared=dict(DECLARED),
        )
    assert registry.frozen_spec(W1_ID) is None
    assert registry.frozen_spec(W2_ID) is None


@pytest.mark.parametrize(
    "specs",
    [
        lambda: (_wave_one() | {"family_id": ms.FAMILY_ID}, _wave_two()),
        lambda: (_wave_one(), _wave_two() | {"family_id": w2.FAMILY_ID}),
        lambda: (_wave_two(), _wave_one()),
    ],
    ids=["wave-one-under-1215", "wave-two-under-1240", "swapped"],
)
def test_specs_not_under_their_t3_family_are_refused_before_freezing(tmp_path, specs):
    registry = _registry(tmp_path)
    with pytest.raises(ValueError):
        t3.run_study(
            out_dir=tmp_path / "reports",
            registry=registry,
            specs=specs(),
            load=_never,
            compare=_never,
            declared=dict(DECLARED),
        )
    for family_id in (W1_ID, W2_ID, ms.FAMILY_ID, w2.FAMILY_ID):
        assert registry.frozen_spec(family_id) is None
    assert registry.records() == []


@pytest.mark.parametrize("failing", ["load", "compare"])
def test_a_failure_after_the_freeze_is_recorded_and_raised(tmp_path, world, failing):
    registry = _registry(tmp_path)
    specs = (_wave_one(), _wave_two())

    def compare(family, columns):
        if failing == "compare":
            raise RuntimeError("synthetic store missing")
        return _all_in_scope(family, columns)

    def load(handed):
        if failing == "load":
            raise RuntimeError("synthetic store missing")
        return world

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        t3.run_study(
            out_dir=tmp_path / "reports",
            registry=registry,
            specs=specs,
            load=load,
            compare=compare,
            declared=dict(DECLARED),
        )
    assert registry.frozen_spec(W1_ID) == specs[0]
    assert registry.frozen_spec(W2_ID) == specs[1]
    records = registry.records()
    assert records
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
    assert {r.family_id for r in records} <= {W1_ID, W2_ID}
    assert {(r.hypothesis_id, r.ticket) for r in records} == {("E1272", 1272)}


def _all_in_scope(family, columns):
    t10 = _store_of(columns)
    later = t10.copy()
    later.loc[0, columns[0]] += 0.5
    return t3.store_difference(t10, later, list(columns))
