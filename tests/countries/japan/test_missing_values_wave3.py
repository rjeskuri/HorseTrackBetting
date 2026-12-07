"""Wave 3 of the missing-value study (#1278; docs/feature-spec.md 1.2, owner 2026-12-07).

Each wave-3 family (course_draw #1275, going #1276, field_relative #1277; weather #1283 not yet
landed) is scored by its MARGINAL gain on top of the assembled wave 1+2 policy with a free
coefficient on ln q, with its declared fill (fold mean plus flag); #1215's frozen choice rule runs
on the family's fill menu only as a check and never changes a declared fill; then all families
jointly. Contract pinned here (`horsetrack.countries.japan.studies.missing_values_wave3`, a new
module, reusing `studies.missing_values` (ms), `missing_values_run` (run) and
`missing_values_wave2` (w2)):

- `FAMILY_ID == "japan-missing-values-v3"`, `HYPOTHESIS_ID == "E1278"`, `TICKET == 1278`.
- `build_spec(*, base, families, checked, menu, quarters, decision, penalty_grid, inner_splits,
  embargo_days, bootstrap)` -> plain-JSON dict carrying family_id, hypothesis_id, ticket and every
  argument under its own name. `base` maps each base family to `{"columns": [...], "fill": <Fill
  value>}` (plus `"neutral": {column: value}` for a neutral fill); `families` (scored marginally,
  then jointly) and `checked` (the check only: jrdb_joa and debut, comment from #1287) map a
  family to `{"columns": [...], "fill": <declared Fill value>}`. `menu` maps every family of
  `families` and `checked`, and only those, to its fills. ValueError for: a fill that is not a
  Fill, a neutral base fill without a value per column, a family named twice across base /
  families / checked, a menu not covering exactly families + checked, a declared fill off its
  menu, a decision other than T-10 / T-3.
- `study_spec()`: the real spec. Base: the eight wave 1+2 families (`run.FAMILIES` and
  `w2.FAMILIES`, their columns as those modules froze them), each with the fill its Concept
  declares at the decision (`default_registry().concept(name).fill_at(decision)`, read when the
  spec is built). Families: course_draw, going, field_relative (no weather), each a distinct
  subset of its concept's features, with the concept's declared fill (fold_mean). Checked:
  jrdb_joa and debut, likewise. Menu per family: fold_mean, median, race_mean, native_nan.
  Quarters, decision (T-10), penalty grid, inner splits, embargo, bootstrap (seed 1215) and choice
  rule equal to #1240's `w2.study_spec()`.
- The model everywhere is one within-race conditional logit; the BASE holds ln q under a free
  coefficient (b x ln q) and every base family's columns with its declared fill, fitted per
  quarter on the outer training rows (ridge by inner CV on the frozen grid).
- `score_marginal(frame, *, spec, registry, git_sha, sources=(), data_builds=None, log=None)`:
  per family of `spec["families"]`, base + the family's columns (declared fill) against the base.
  Returns `.losses` {family: DataFrame indexed by race_id with quarter, meeting_id, missing (any
  of the family's columns missing in the race), ll_market, ll_base, ll_with} and `.table` (rows
  family x period ("all" and each scored quarter) x subset (all, with_missing, without_missing):
  races, meetings, gain = mean(ll_base - ll_with), lo, hi, the bounds from
  `paired_bootstrap(gain, meeting_id, **spec["bootstrap"])`). One record per family x quarter
  (params stage "marginal", family, quarter; components["fill"] the declared fill): scored with
  FoldMetric "gain_vs_base" (the quarter's mean ll_base - ll_with, n its races), or failed with
  notes["error"].
- `score_check(frame, *, spec, registry, git_sha, ...)`: per family of families + checked, every
  fill of its menu on the same base. Returns `.losses` {family: DataFrame indexed by race_id with
  quarter, meeting_id, ll_market, ll_base and ll_<fill> per menu fill}, `.chosen` {family: the
  pick of `ms.choose_fill(losses, menu, **bootstrap)`} and `.declared` {family: the spec's fill},
  never altered by the pick. One record per family x fill x quarter (params stage "check",
  family, variant, quarter).
- `score_joint(frame, *, spec, registry, git_sha, ...)`: base + every family of
  `spec["families"]` (declared fills) in one model per quarter. Returns `.losses` (indexed by
  race_id: quarter, meeting_id, missing, ll_market, ll_base, ll_joint) and `.table` (rows against
  ("base", "market") x period x subset: races, meetings, gain, lo, hi). One record per quarter
  (params stage "joint", quarter) with FoldMetrics "gain_vs_base" and "gain_vs_market".
- All three are refused (`ms.SpecNotFrozen`) before any record unless
  `registry.frozen_spec(FAMILY_ID) == spec`.
- `run_study(*, out_dir, registry, spec=None, load=None, log=None)`: `out_dir` inside the
  repository refused before any freeze or read; freezes `FAMILY_ID` before the one `load(spec)`;
  marginal, check, joint; the private report through `write_report` under `out_dir`; returns
  `.spec_hash`, `.report_path`, `.declared` (the spec's fills, unchanged by the check) and
  `.check` (the check's picks); a failure after the freeze appends failed records and re-raises;
  the holdout is never opened.

Expected values come from a planted synthetic world (`missing_values_synth`, with the market
tilted so that the truth is TILT x ln q: a1 carries an effect, a missing b1 marks a weaker runner,
and the echo columns repeat a base column), hand winner losses, the shared `paired_bootstrap` and
`ms.choose_fill`, the real feature registry and #1240's frozen spec; never from the module under
test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import copy
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval import holdout
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features import connections, jrdb
from horsetrack.countries.japan.features.registry import Fill, default_registry
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run
from horsetrack.countries.japan.studies import missing_values_wave2 as w2
from horsetrack.countries.japan.studies import missing_values_wave3 as w3

from missing_values_synth import FIELD, hand_winner_loss, make_world, quarter_of

WAVE_ONE_TWO = (
    "market",
    "jrdb",
    "form",
    "connections",
    "workouts",
    "body_weight",
    "pedigree",
    "attributes",
)
WAVE_THREE = {"course_draw", "going", "field_relative"}
CHECKED = {"jrdb_joa", "debut"}
MENU = ["fold_mean", "median", "race_mean", "native_nan"]
BOOT = {"n_boot": 200, "level": 0.95, "seed": 11}
SCORED = ["2015Q2", "2015Q4"]
EMPTY = "2016Q2"  # after the synthetic world ends: no test row
GIT = "0" * 40
TILT = 1.6  # the truth is TILT x ln q: a free coefficient on ln q beats the offset alone
# Negligible next to the offset-only base's miss of the tilt (about 0.015 nats a race on this
# world) and to beta's marginal gain (about 0.3).
NEGLIGIBLE = 0.002
FAMILIES = {
    "beta": {"columns": ["b1"], "fill": "fold_mean"},  # its flags carry a planted effect
    "echo_alpha": {"columns": ["a1_copy"], "fill": "fold_mean"},  # repeats base alpha's a1
    "echo_market": {"columns": ["ln_q_copy"], "fill": "fold_mean"},  # repeats b x ln q
}
CHECKED_SYNTH = {"delta": {"columns": ["b1_copy"], "fill": "native_nan"}}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _args(**changes) -> dict:
    args = dict(
        base={"alpha": {"columns": ["a1", "a2"], "fill": "fold_mean"}},
        families=FAMILIES,
        checked=CHECKED_SYNTH,
        menu={family: list(MENU) for family in [*FAMILIES, *CHECKED_SYNTH]},
        quarters=[*SCORED, EMPTY],
        decision="T-10",
        penalty_grid=[0.1, 1.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )
    args.update(changes)
    return args


def _spec(**changes) -> dict:
    return w3.build_spec(**_args(**changes))


def _frozen(path, spec: dict) -> Registry:
    registry = _registry(path)
    registry.freeze_family(w3.FAMILY_ID, spec)
    return registry


def _stage(registry: Registry, stage: str) -> list:
    return [r for r in registry.records(w3.FAMILY_ID) if r.params.get("stage") == stage]


def _clearly_positive(gain: pd.Series, meetings: pd.Series) -> bool:
    return paired_bootstrap(gain, meetings, **BOOT).lo > 0


def _tilted_world(seed: int) -> pd.DataFrame:
    """`make_world` with q replaced by softmax(ln q / TILT) per race, so the winners follow
    TILT x ln q + the planted effects; the echo columns copy a1, b1 and the new ln q."""
    frame = make_world(seed)
    codes = pd.factorize(frame["race_id"])[0]
    e = np.exp(np.log(frame["q"].to_numpy(dtype=float)) / TILT)
    frame["q"] = e / np.bincount(codes, weights=e)[codes]
    frame["ln_q_copy"] = np.log(frame["q"].to_numpy(dtype=float))
    frame["a1_copy"] = frame["a1"]
    frame["b1_copy"] = frame["b1"]
    return frame


# ---------------------------------------------------------------------------------------------
# The identity and the real spec
# ---------------------------------------------------------------------------------------------


def test_wave_three_is_its_own_family_hypothesis_and_ticket():
    assert w3.FAMILY_ID == "japan-missing-values-v3"
    assert w3.FAMILY_ID not in (ms.FAMILY_ID, w2.FAMILY_ID)
    assert w3.HYPOTHESIS_ID == "E1278"
    assert w3.TICKET == 1278


def test_study_spec_reuses_wave_two_s_frozen_protocol():
    spec = w3.study_spec()
    v2 = w2.study_spec()
    assert json.loads(json.dumps(spec)) == spec
    assert (spec["family_id"], spec["hypothesis_id"], spec["ticket"]) == (
        "japan-missing-values-v3",
        "E1278",
        1278,
    )
    for key in (
        "quarters",
        "decision",
        "penalty_grid",
        "inner_splits",
        "embargo_days",
        "bootstrap",
        "choice",
    ):
        assert spec[key] == v2[key], key
    assert spec["decision"] == "T-10"
    assert spec["bootstrap"] == run.bootstrap_settings()
    assert spec["bootstrap"]["seed"] == 1215
    assert w3.study_spec() == spec


def test_study_spec_bases_on_the_eight_wave_one_two_families_with_their_declared_fills():
    spec = w3.study_spec()
    features = default_registry()
    columns = {**run.FAMILIES, **w2.FAMILIES}
    neutral = {**run.NEUTRAL, **w2.NEUTRAL}
    assert set(spec["base"]) == set(WAVE_ONE_TWO)
    for family in WAVE_ONE_TWO:
        fill = features.concept(family).fill_at(spec["decision"])
        assert isinstance(fill, Fill), family
        assert spec["base"][family]["columns"] == list(columns[family]), family
        assert spec["base"][family]["fill"] == fill.value, family
        if fill is Fill.NEUTRAL:
            assert spec["base"][family]["neutral"] == dict(neutral[family]), family
    # jrdb declares race_mean at T-10 and fold_mean at T-3: the spec's decision picks it.
    assert spec["base"]["jrdb"]["fill"] == features.concept("jrdb").fill_at("T-10").value


def test_study_spec_reads_the_base_fills_from_the_concepts_when_built(monkeypatch):
    # A concept that declared another fill would change the base: the fill is read, not copied.
    monkeypatch.setattr(
        connections, "CONCEPT", dataclasses.replace(connections.CONCEPT, fill=Fill.MEDIAN)
    )
    monkeypatch.setattr(
        jrdb,
        "CONCEPT",
        dataclasses.replace(jrdb.CONCEPT, fill=Fill.NATIVE_NAN, fill_by_decision={}),
    )
    spec = w3.study_spec()
    assert spec["base"]["connections"]["fill"] == "median"
    assert spec["base"]["jrdb"]["fill"] == "native_nan"


def test_study_spec_scores_the_landed_wave_three_families_and_checks_jrdb_joa_and_debut():
    spec = w3.study_spec()
    features = default_registry()
    assert set(spec["families"]) == WAVE_THREE  # weather (#1283) not landed
    assert set(spec["checked"]) == CHECKED
    assert set(spec["menu"]) == WAVE_THREE | CHECKED
    taken = {c for p in spec["base"].values() for c in p["columns"]}
    for family, policy in {**spec["families"], **spec["checked"]}.items():
        concept = features.concept(family)
        own = {f.name for f in concept.features}
        cols = policy["columns"]
        assert cols and len(set(cols)) == len(cols), family
        assert set(cols) <= own, (family, sorted(set(cols) - own))
        assert not set(cols) & taken, family
        assert policy["fill"] == concept.fill_at(spec["decision"]).value == "fold_mean", family
        assert spec["menu"][family] == MENU, family


# ---------------------------------------------------------------------------------------------
# build_spec
# ---------------------------------------------------------------------------------------------


def test_build_spec_freezes_base_families_checked_and_menu_under_the_wave_three_identity(tmp_path):
    spec = _spec()
    assert json.loads(json.dumps(spec)) == spec
    assert (spec["family_id"], spec["hypothesis_id"], spec["ticket"]) == (
        w3.FAMILY_ID,
        w3.HYPOTHESIS_ID,
        w3.TICKET,
    )
    assert spec["base"] == {"alpha": {"columns": ["a1", "a2"], "fill": "fold_mean"}}
    assert spec["families"] == FAMILIES
    assert spec["checked"] == CHECKED_SYNTH
    assert spec["quarters"] == [*SCORED, EMPTY]
    assert (spec["decision"], spec["inner_splits"], spec["embargo_days"]) == ("T-10", 2, 7)
    assert spec["penalty_grid"] == [0.1, 1.0]
    assert spec["bootstrap"] == BOOT
    assert _spec() == spec
    for change in (
        {"base": {"alpha": {"columns": ["a1", "a2"], "fill": "median"}}},
        {"families": {**FAMILIES, "beta": {"columns": ["b1"], "fill": "median"}}},
        {"checked": {"delta": {"columns": ["b1_copy"], "fill": "fold_mean"}}},
    ):
        assert _spec(**change) != spec, change
    registry = _registry(tmp_path)
    first = registry.freeze_family(w3.FAMILY_ID, spec)
    assert registry.freeze_family(w3.FAMILY_ID, _spec()) == first


@pytest.mark.parametrize(
    "change",
    [
        {"base": {"alpha": {"columns": ["a1", "a2"], "fill": "zero"}}},
        {"base": {"alpha": {"columns": ["a1", "a2"], "fill": "neutral"}}},
        {"base": {"alpha": {"columns": ["a1", "a2"], "fill": "neutral", "neutral": {"a1": 0.0}}}},
        {"base": {"beta": {"columns": ["b1"], "fill": "fold_mean"}}},
        {"checked": {"beta": {"columns": ["b1"], "fill": "fold_mean"}}},
        {"menu": {family: list(MENU) for family in FAMILIES}},
        {"menu": {**{f: list(MENU) for f in [*FAMILIES, *CHECKED_SYNTH]}, "beta": ["median"]}},
        {"decision": "T-5"},
    ],
    ids=[
        "base-off-fill",
        "base-neutral-without-values",
        "base-neutral-missing-a-column",
        "base-and-family",
        "family-and-checked",
        "menu-misses-a-checked-family",
        "declared-fill-off-menu",
        "bad-decision",
    ],
)
def test_build_spec_refuses_a_bad_spec(change):
    with pytest.raises(ValueError):
        _spec(**change)


# ---------------------------------------------------------------------------------------------
# The marginal stage on the planted world
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    return _tilted_world(1278)


@pytest.fixture(scope="module")
def marginal(world, tmp_path_factory):
    spec = _spec()
    registry = _frozen(tmp_path_factory.mktemp("marginal"), spec)
    result = w3.score_marginal(world, spec=spec, registry=registry, git_sha=GIT)
    return {"spec": spec, "registry": registry, "result": result}


def _overall(losses: pd.DataFrame) -> tuple[float, float]:
    gain = losses["ll_base"] - losses["ll_with"]
    return float(gain.mean()), paired_bootstrap(gain, losses["meeting_id"], **BOOT).lo


def test_marginal_scores_every_race_of_each_scored_quarter_against_one_base(world, marginal):
    losses = marginal["result"].losses
    assert set(losses) == set(FAMILIES)
    test = world[world["race_date"].map(quarter_of).isin(SCORED).to_numpy()]
    market = hand_winner_loss(test, "q")
    base = None
    for family, frame in losses.items():
        assert set(frame.index) == set(test["race_id"]), family
        assert sorted(frame["quarter"].unique()) == SCORED, family
        np.testing.assert_allclose(
            frame.loc[market.index, "ll_market"].to_numpy(), market.to_numpy(), rtol=1e-9
        )
        assert np.isfinite(frame[["ll_base", "ll_with"]].to_numpy(dtype=float)).all(), family
        if base is None:
            base = frame["ll_base"]
        # One base for every family.
        np.testing.assert_allclose(
            frame.loc[base.index, "ll_base"].to_numpy(), base.to_numpy(), rtol=1e-10
        )
    missing = test["b1"].isna().groupby(test["race_id"].to_numpy()).any()
    beta = losses["beta"]
    np.testing.assert_array_equal(
        beta.loc[missing.index, "missing"].to_numpy(dtype=bool), missing.to_numpy()
    )
    assert not losses["echo_market"]["missing"].any()


def test_a_family_that_carries_a_signal_gains_over_the_base(marginal):
    beta = marginal["result"].losses["beta"]
    gain, lo = _overall(beta)
    assert lo > 0
    assert gain > 50 * NEGLIGIBLE


@pytest.mark.parametrize("family", ["echo_alpha", "echo_market"])
def test_a_family_that_only_repeats_a_base_column_gains_nothing_over_the_base(marginal, family):
    # echo_alpha repeats base alpha's a1, echo_market repeats the base's free b x ln q: neither
    # adds anything to the base, though each gains clearly against the bare market. A base
    # without alpha, or with ln q only as an offset at 1, would credit them with a clear gain.
    frame = marginal["result"].losses[family]
    gain, _ = _overall(frame)
    assert abs(gain) < NEGLIGIBLE
    assert _clearly_positive(frame["ll_market"] - frame["ll_with"], frame["meeting_id"])
    beta_gain, _ = _overall(marginal["result"].losses["beta"])
    assert abs(gain) < beta_gain / 100


def test_the_world_carries_the_tilt_the_base_must_absorb(world, tmp_path):
    # Control for echo_market: through #1215's own study (ln q at the offset), the calibration
    # baseline and ln q filled as a feature both clearly beat the market on this world.
    spec = ms.build_spec(
        families={"echo_market": ["ln_q_copy"]},
        menu={"echo_market": ["fold_mean"]},
        neutral={},
        quarters=SCORED,
        decision="T-10",
        penalty_grid=[0.1, 1.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
    )
    registry = _registry(tmp_path)
    registry.freeze_family(ms.FAMILY_ID, spec)
    losses = ms.score_study(world, spec=spec, registry=registry, git_sha=GIT).losses["echo_market"]
    gain = losses["ll_market"] - losses["ll_fold_mean"]
    assert _clearly_positive(gain, losses["meeting_id"])
    assert gain.mean() > 3 * NEGLIGIBLE


@pytest.mark.parametrize(
    ("base_fill", "gains"), [("native_nan", True), ("fold_mean", False)], ids=["no-flag", "flag"]
)
def test_the_base_uses_each_base_family_s_declared_fill(world, tmp_path, base_fill, gains):
    # beta in the base with native_nan loses its flags, so a family repeating b1 with fold mean
    # plus flag gains over it; with beta's fold mean in the base the same family adds nothing.
    spec = _spec(
        base={
            "alpha": {"columns": ["a1", "a2"], "fill": "fold_mean"},
            "beta": {"columns": ["b1"], "fill": base_fill},
        },
        families={"echo_beta": {"columns": ["b1_copy"], "fill": "fold_mean"}},
        checked={},
        menu={"echo_beta": list(MENU)},
        quarters=SCORED,
    )
    registry = _frozen(tmp_path, spec)
    result = w3.score_marginal(world, spec=spec, registry=registry, git_sha=GIT)
    gain, lo = _overall(result.losses["echo_beta"])
    if gains:
        assert lo > 0 and gain > 50 * NEGLIGIBLE
    else:
        assert abs(gain) < NEGLIGIBLE


def test_the_marginal_table_and_one_record_per_family_and_quarter(marginal):
    result, registry = marginal["result"], marginal["registry"]
    table = result.table
    for family, frame in result.losses.items():
        gain_all = frame["ll_base"] - frame["ll_with"]
        missing = frame["missing"].to_numpy(dtype=bool)
        for period in ["all", *SCORED]:
            in_period = (
                np.ones(len(frame), bool)
                if period == "all"
                else (frame["quarter"] == period).to_numpy()
            )
            for subset, mask in (
                ("all", in_period),
                ("with_missing", in_period & missing),
                ("without_missing", in_period & ~missing),
            ):
                row = table[
                    (table["family"] == family)
                    & (table["period"] == period)
                    & (table["subset"] == subset)
                ]
                assert len(row) == 1, (family, period, subset)
                row = row.iloc[0]
                assert row["races"] == int(mask.sum())
                if not mask.any():
                    assert np.isnan(row["gain"])
                    continue
                gain = gain_all[mask]
                iv = paired_bootstrap(gain, frame["meeting_id"][mask], **BOOT)
                assert row["meetings"] == frame["meeting_id"][mask].nunique()
                assert row["gain"] == pytest.approx(float(gain.mean()), rel=1e-9, abs=1e-12)
                assert row["lo"] == pytest.approx(iv.lo, rel=1e-9, abs=1e-12)
                assert row["hi"] == pytest.approx(iv.hi, rel=1e-9, abs=1e-12)
    runs = _stage(registry, "marginal")
    keys = sorted((r.params["family"], r.params["quarter"]) for r in runs)
    assert keys == sorted((f, q) for f in FAMILIES for q in [*SCORED, EMPTY])
    for r in runs:
        assert (r.family_id, r.hypothesis_id, r.ticket) == (
            "japan-missing-values-v3",
            "E1278",
            1278,
        )
        assert r.components["fill"] == FAMILIES[r.params["family"]]["fill"]
        if r.params["quarter"] == EMPTY:
            assert r.status == "failed" and r.notes and r.notes.get("error")
            continue
        assert r.status == "scored"
        frame = result.losses[r.params["family"]]
        sub = frame[frame["quarter"] == r.params["quarter"]]
        metric = [m for m in r.metrics if m.metric == "gain_vs_base"]
        assert len(metric) == 1
        expected = (sub["ll_base"] - sub["ll_with"]).mean()
        assert metric[0].value == pytest.approx(expected, rel=1e-9, abs=1e-12)
        assert metric[0].n == len(sub)


def test_a_later_quarter_never_reaches_an_earlier_one_in_the_marginal(world, tmp_path):
    # Every winner of 2015Q4 moves seat and every present a1 and b1 there shifts by 3: a fill,
    # penalty or standardiser fitted beyond the outer training rows would move 2015Q2's losses.
    spec = _spec(families={"beta": FAMILIES["beta"]}, checked={}, menu={"beta": list(MENU)})
    base = w3.score_marginal(
        world, spec=spec, registry=_frozen(tmp_path / "a", spec), git_sha=GIT
    ).losses["beta"]
    frame = world.copy()
    late = (frame["race_date"].map(quarter_of) == "2015Q4").to_numpy()
    won = frame["won"].to_numpy().copy()
    won[late] = np.roll(won[late].reshape(-1, FIELD), 1, axis=1).ravel()
    frame["won"] = won
    for column in ("a1", "b1"):
        frame.loc[late & frame[column].notna().to_numpy(), column] += 3.0
    moved = w3.score_marginal(
        frame, spec=spec, registry=_frozen(tmp_path / "b", spec), git_sha=GIT
    ).losses["beta"]
    early = base.index[base["quarter"] == "2015Q2"]
    later = base.index[base["quarter"] == "2015Q4"]
    for column in ("ll_base", "ll_with"):
        np.testing.assert_allclose(
            moved.loc[early, column].to_numpy(), base.loc[early, column].to_numpy(), rtol=1e-10
        )
    assert np.abs(moved.loc[later, "ll_with"] - base.loc[later, "ll_with"]).max() > 0


# ---------------------------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def check(world, tmp_path_factory):
    spec = _spec()
    before = copy.deepcopy(spec)
    registry = _frozen(tmp_path_factory.mktemp("check"), spec)
    result = w3.score_check(world, spec=spec, registry=registry, git_sha=GIT)
    return {"spec": spec, "before": before, "registry": registry, "result": result}


def test_the_check_runs_the_frozen_rule_on_every_family_s_menu(check, marginal):
    result = check["result"]
    families = {**FAMILIES, **CHECKED_SYNTH}
    assert set(result.losses) == set(result.chosen) == set(families)
    for family, frame in result.losses.items():
        for fill in MENU:
            assert np.isfinite(frame[f"ll_{fill}"].to_numpy(dtype=float)).all(), (family, fill)
        assert result.chosen[family] == ms.choose_fill(frame, MENU, **BOOT), family
    # The check's base and its declared-fill variant are the marginal stage's models.
    for family in FAMILIES:
        frame, scored = result.losses[family], marginal["result"].losses[family]
        np.testing.assert_allclose(
            frame.loc[scored.index, "ll_base"].to_numpy(), scored["ll_base"].to_numpy(), rtol=1e-9
        )
        np.testing.assert_allclose(
            frame.loc[scored.index, "ll_fold_mean"].to_numpy(),
            scored["ll_with"].to_numpy(),
            rtol=1e-9,
        )
    runs = _stage(check["registry"], "check")
    keys = sorted((r.params["family"], r.params["variant"], r.params["quarter"]) for r in runs)
    assert keys == sorted((f, v, q) for f in families for v in MENU for q in [*SCORED, EMPTY])
    assert {r.status for r in runs if r.params["quarter"] == EMPTY} == {"failed"}
    assert {r.status for r in runs if r.params["quarter"] != EMPTY} == {"scored"}


def test_the_check_never_changes_a_declared_fill(check):
    # delta declares native_nan, but its missingness carries the planted effect: the frozen rule
    # picks a flagged fill. The pick is reported; the declared fill stays.
    result = check["result"]
    assert result.chosen["delta"] != "native_nan"
    assert result.declared == {
        family: policy["fill"] for family, policy in {**FAMILIES, **CHECKED_SYNTH}.items()
    }
    assert result.declared["delta"] == "native_nan"
    assert check["spec"] == check["before"]
    assert check["registry"].frozen_spec(w3.FAMILY_ID) == check["before"]


# ---------------------------------------------------------------------------------------------
# The joint stage
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def joint(world, tmp_path_factory):
    spec = _spec()
    registry = _frozen(tmp_path_factory.mktemp("joint"), spec)
    result = w3.score_joint(world, spec=spec, registry=registry, git_sha=GIT)
    return {"spec": spec, "registry": registry, "result": result}


def test_the_joint_beats_the_base_and_the_market_and_shares_the_base(world, joint, marginal):
    losses = joint["result"].losses
    test = world[world["race_date"].map(quarter_of).isin(SCORED).to_numpy()]
    assert set(losses.index) == set(test["race_id"])
    assert sorted(losses["quarter"].unique()) == SCORED
    meetings = losses["meeting_id"]
    assert _clearly_positive(losses["ll_base"] - losses["ll_joint"], meetings)
    assert _clearly_positive(losses["ll_market"] - losses["ll_joint"], meetings)
    base = marginal["result"].losses["beta"]["ll_base"]
    np.testing.assert_allclose(
        losses.loc[base.index, "ll_base"].to_numpy(), base.to_numpy(), rtol=1e-9
    )


def test_the_joint_table_and_one_record_per_quarter(joint):
    result, registry = joint["result"], joint["registry"]
    losses, table = result.losses, result.table
    for against in ("base", "market"):
        gain_all = losses[f"ll_{against}"] - losses["ll_joint"]
        for period in ["all", *SCORED]:
            keep = (
                np.ones(len(losses), bool)
                if period == "all"
                else (losses["quarter"] == period).to_numpy()
            )
            row = table[
                (table["against"] == against)
                & (table["period"] == period)
                & (table["subset"] == "all")
            ]
            assert len(row) == 1, (against, period)
            row = row.iloc[0]
            gain = gain_all[keep]
            iv = paired_bootstrap(gain, losses["meeting_id"][keep], **BOOT)
            assert row["races"] == int(keep.sum())
            assert row["gain"] == pytest.approx(float(gain.mean()), rel=1e-9, abs=1e-12)
            assert row["lo"] == pytest.approx(iv.lo, rel=1e-9, abs=1e-12)
            assert row["hi"] == pytest.approx(iv.hi, rel=1e-9, abs=1e-12)
    runs = _stage(registry, "joint")
    assert sorted(r.params["quarter"] for r in runs) == sorted([*SCORED, EMPTY])
    for r in runs:
        assert (r.family_id, r.hypothesis_id, r.ticket) == (
            "japan-missing-values-v3",
            "E1278",
            1278,
        )
        if r.params["quarter"] == EMPTY:
            assert r.status == "failed" and r.notes and r.notes.get("error")
            continue
        sub = losses[losses["quarter"] == r.params["quarter"]]
        metrics = {m.metric: m for m in r.metrics}
        for against in ("base", "market"):
            m = metrics[f"gain_vs_{against}"]
            expected = (sub[f"ll_{against}"] - sub["ll_joint"]).mean()
            assert m.value == pytest.approx(expected, rel=1e-9, abs=1e-12)
            assert m.n == len(sub)


# ---------------------------------------------------------------------------------------------
# The gate and the run
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["score_marginal", "score_check", "score_joint"])
def test_every_stage_refuses_a_spec_not_frozen_under_wave_three(world, tmp_path, stage):
    score = getattr(w3, stage)
    spec = _spec()
    registry = _registry(tmp_path)
    with pytest.raises(ms.SpecNotFrozen):
        score(world, spec=spec, registry=registry, git_sha=GIT)
    registry.freeze_family(w2.FAMILY_ID, spec)
    with pytest.raises(ms.SpecNotFrozen):
        score(world, spec=spec, registry=registry, git_sha=GIT)
    registry.freeze_family(w3.FAMILY_ID, _spec(penalty_grid=[1.0]))
    with pytest.raises(ms.SpecNotFrozen):
        score(world, spec=spec, registry=registry, git_sha=GIT)
    assert registry.records() == []


def test_run_freezes_first_and_keeps_every_declared_fill(world, tmp_path, monkeypatch):
    def no_holdout(*args, **kwargs):
        raise AssertionError("the study opened the holdout")

    monkeypatch.setattr(holdout.LockedHoldout, "open", no_holdout)
    # delta is scored here, declared native_nan; the check prefers a flagged fill.
    families = {"delta": {"columns": ["b1_copy"], "fill": "native_nan"}}
    spec = _spec(
        families=families,
        checked={"gamma": {"columns": ["a2"], "fill": "fold_mean"}},
        base={"alpha": {"columns": ["a1"], "fill": "fold_mean"}},
        menu={"delta": list(MENU), "gamma": list(MENU)},
    )
    registry = _registry(tmp_path)
    calls = []

    def load(handed):
        assert registry.frozen_spec(w3.FAMILY_ID) == spec  # frozen before any read
        assert registry.records() == []
        calls.append(handed)
        return world

    out = tmp_path / "reports"
    outcome = w3.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(w3.FAMILY_ID)
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    assert outcome.declared == {"delta": "native_nan", "gamma": "fold_mean"}
    assert outcome.check["delta"] != "native_nan"
    assert set(outcome.check) == {"delta", "gamma"}
    assert {(r.hypothesis_id, r.ticket) for r in registry.records()} == {("E1278", 1278)}
    assert registry.records(w2.FAMILY_ID) == [] and registry.records(ms.FAMILY_ID) == []
    stages = {r.params.get("stage") for r in registry.records(w3.FAMILY_ID)}
    assert {"marginal", "check", "joint"} <= stages
    marginal = _stage(registry, "marginal")
    assert {r.params["family"] for r in marginal} == {"delta"}
    assert {r.components["fill"] for r in marginal} == {"native_nan"}
    # Scored with its declared native_nan (no flag), delta's planted signal is lost: no clear
    # gain; switched to the check's flagged pick it would gain clearly.
    scored = [r for r in marginal if r.status == "scored"]
    assert scored
    values = [m.value for r in scored for m in r.metrics if m.metric == "gain_vs_base"]
    assert len(values) == len(SCORED)
    assert max(values) < 10 * NEGLIGIBLE


def test_a_report_dir_inside_the_repository_is_refused_before_any_read(tmp_path):
    registry = _registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        w3.run_study(out_dir=env.repo_root() / "docs", registry=registry, spec=_spec(), load=load)
    assert calls == []
    assert registry.frozen_spec(w3.FAMILY_ID) is None


def test_a_failed_read_after_the_freeze_is_recorded_and_raised(tmp_path):
    registry = _registry(tmp_path)
    spec = _spec()

    def load(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        w3.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=load)
    assert registry.frozen_spec(w3.FAMILY_ID) == spec
    records = registry.records(w3.FAMILY_ID)
    assert records
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
    assert {(r.hypothesis_id, r.ticket) for r in records} == {("E1278", 1278)}
