"""Ticket #799: #716 re-run as frozen v2 families on #713 v2's per-fold projected boards.

Contract pinned here for `horsetrack.countries.japan.research.member_filter` (v1's contract,
test_member_filter.py and test_member_filter_run.py, is unchanged):

- `family_specs(*, family_prefix=FAMILY_PREFIX, checkpoints=CHECKPOINTS, fold_scheme=FOLD_SCHEME,
  ticket=TICKET) -> {family_id: spec}`, as #713's: the defaults are v1's (`family_specs() ==
  {f: family_spec(f) for f in FAMILIES}`, hash the v1 spec hash pinned below). With the v2
  keywords (`family_prefix="japan-716-member-filter-v2"`, `checkpoints=(11, 6)`,
  `fold_scheme="walk_forward:quarter:expanding:embargo7"`, `ticket=799`) it gives one family per
  v1 family, `japan-716-member-filter-v2-<member>-<n8|x435|l82|e131|n1>`, each naming its own id,
  its member, the fold scheme, the checkpoints [11, 6], the ticket 799, the K grid and the nowcast
  variant its per-fold fits come from (`reform` or `full-era`).
- `run_study(*, races, predictions, provenance, registry, out_dir, seed, n_boot, nowcast_for=...,
  checkpoints=(11, 6), family_prefix=..., fold_scheme=..., ticket=799)`, with no `nowcast`:
  - refuses with `FamilyNotFrozen` before it reads a race or asks `nowcast_for` anything unless
    every v2 family is frozen with its v2 spec (v1's freezes do not count, nor a v2 family frozen
    with another spec); v2 freezes do not let a default (v1) run through;
  - refuses (ValueError) a member with predictions and no out-of-fold declaration, as v1 does,
    before it reads a race or asks `nowcast_for`; a refusal appends no record and writes no file;
  - projects each race's T-11 and T-6 boards with `nowcast_for(race.race_date)`, its own fold's
    fit; the rule picks on that projection and the crowd's q is read on it;
  - scores only the races `nowcast_for` answers for (a race before 2020-Q1 or in a fold without a
    fit raises KeyError: not scored) and never a holdout day's race (`is_holdout_day`, checked
    before the fold is asked; `LockedHoldout.open` is never called);
  - `.rows`: one per combination x k for k in (11, 6), every one (unmeasured ones with a note),
    family the v2 family of the combination's v1 family, selection `predicted_final@T-k`, totals
    and gain as v1 defines them;
  - appends one record per (v2 family, k): variant and params['selection'] `predicted_final@T-k`,
    fold scheme, ticket 799, params['rules'] naming each combination of the family,
    params['member_provenance'] the member's declaration, and the fit id of every fold that
    projected a race on the record (components, params or data_builds); the v1 records stay.

The races, folds and boards are #798's (predicted_final_v2_support.py); the members' predictions
and the filter's reference maths are member_filter_v2_support.py, which checks at import that one
shared fold, swapped folds, q on the observed board or the unscored races each give other totals.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

import member_filter_v2_support as M
import predicted_final_v2_support as S
from horsetrack.core.eval import holdout
from horsetrack.core.eval.registry import Registry, _spec_hash
from horsetrack.countries.japan.research import member_filter as mf
from horsetrack.countries.japan.research import predicted_final as pf

REPO_ROOT = Path(__file__).resolve().parents[4]
# The v1 spec hash at the merge base of #799 (main 15dff68): the defaults must reproduce it.
V1_SPEC_HASH = "7d8f31449837ac1b4e549a017286ed201cc532d190f5fcd7756d82375bdc07a6"
N_V1_FAMILIES = 25  # 5 members x 5 #713 families


class Forbidden(AssertionError):
    pass


def frozen_v2_registry(root: Path) -> Registry:
    registry = M.temp_registry(root)
    for family_id, spec in mf.family_specs(**M.V2).items():
        registry.freeze_family(family_id, spec)
    return registry


def freeze_v1(registry: Registry) -> None:
    for family_id in mf.FAMILIES:
        registry.freeze_family(family_id, mf.family_spec(family_id))


def run_v2(registry, out_dir, *, races, nowcast_for, preds=None, prov=None):
    return mf.run_study(
        races=races,
        predictions=M.predictions() if preds is None else preds,
        provenance=M.provenances() if prov is None else prov,
        nowcast_for=nowcast_for,
        registry=registry,
        out_dir=out_dir,
        seed=M.SEED,
        n_boot=M.N_BOOT,
        **M.V2,
    )


def run_v1(registry, out_dir, races=None):
    return mf.run_study(
        races=[S.make_race(n, boards_at=S.V1_BOARDS_AT) for n in S.SCORED]
        if races is None
        else races,
        predictions=M.predictions(),
        provenance=M.provenances(),
        nowcast=S.v1_nowcast(),
        registry=registry,
        out_dir=out_dir,
        seed=M.SEED,
        n_boot=M.N_BOOT,
    )


def values(spec) -> list:
    """Every value in a JSON tree, containers included."""
    out = [spec]
    if isinstance(spec, dict):
        for v in spec.values():
            out += values(v)
    elif isinstance(spec, list):
        for v in spec:
            out += values(v)
    return out


def rows_by_key(rows) -> dict[tuple[str, str, float, int], dict]:
    out = {}
    for row in rows:
        key = (row["rule_id"], row["member_id"], float(row["k"]), int(row["checkpoint_min"]))
        assert key not in out, f"{key} is two rows"
        out[key] = row
    return out


def on_record(r) -> str:
    return json.dumps(
        {"c": r.components, "p": r.params, "b": r.data_builds}, default=str, sort_keys=True
    )


@dataclass
class StudyRun:
    result: object
    registry: Registry
    root: Path
    out_dir: Path
    spy: S.NowcastSpy
    opened: list


@pytest.fixture(scope="module")
def v2_study(tmp_path_factory) -> StudyRun:
    root = tmp_path_factory.mktemp("member-filter-v2").resolve()
    out_dir = root / "data" / "reports"
    opened: list = []

    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the study reads development days only")

    spy = S.NowcastSpy(S.fold_nowcasts())
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(M.DATA_VAR, str(root / "data"))
        mp.setattr(holdout.LockedHoldout, "open", no_open)
        registry = frozen_v2_registry(root)
        result = run_v2(registry, out_dir, races=S.study_races(), nowcast_for=spy)
    return StudyRun(result, registry, root, out_dir, spy, opened)


@pytest.fixture(scope="module")
def rows(v2_study) -> dict:
    return rows_by_key(v2_study.result.rows)


# --------------------------------------------------------------------------- v1 is untouched


def test_defaults_reproduce_the_v1_spec_hash(tmp_path, monkeypatch):
    assert mf.FAMILY_PREFIX == M.V1_PREFIX
    assert mf.FOLD_SCHEME == M.V1_FOLD_SCHEME
    assert tuple(mf.CHECKPOINTS) == M.V1_CHECKPOINTS
    assert mf.TICKET == M.V1_TICKET
    assert tuple(mf.K_GRID) == M.K_GRID
    assert len(mf.FAMILIES) == N_V1_FAMILIES
    assert mf.spec_hash() == V1_SPEC_HASH, "the v1 spec moved"

    defaults = mf.family_specs()
    assert defaults == {f: mf.family_spec(f) for f in mf.FAMILIES}
    assert _spec_hash(defaults) == V1_SPEC_HASH
    assert mf.family_specs(**M.V1) == defaults, "v1's values spelled out are the defaults"

    v2 = mf.family_specs(**M.V2)
    assert set(v2) == {M.v2_family_of(f) for f in mf.FAMILIES}
    assert json.loads(json.dumps(v2)) == v2, "a v2 spec is plain JSON"
    assert _spec_hash(v2) != V1_SPEC_HASH
    v1_text = json.dumps(defaults)
    assert M.V2_FOLD_SCHEME not in v1_text
    texts = set()
    for v1_id in mf.FAMILIES:
        v2_id = M.v2_family_of(v1_id)
        spec = v2[v2_id]
        text = json.dumps(spec)
        texts.add(json.dumps(spec, sort_keys=True))
        member_id = mf.COMBINATIONS[mf.FAMILIES[v1_id][0]].member_id
        assert spec != defaults[v1_id]
        assert v2_id in values(spec), f"{v2_id}'s spec does not name its family"
        assert member_id in values(spec), f"{v2_id}'s spec does not name its member"
        assert M.V2_FOLD_SCHEME in text, f"{v2_id}'s spec does not name its fold scheme"
        assert [11, 6] in values(spec), f"{v2_id}'s spec does not name the checkpoints T-11, T-6"
        assert M.V2_TICKET in values(spec), f"{v2_id}'s spec does not name ticket 799"
        assert list(M.K_GRID) in values(spec), f"{v2_id}'s spec does not name the K grid"
        assert any(v in text for v in S.NOWCAST_VARIANTS), f"{v2_id} names no nowcast variant"
    assert len(texts) == N_V1_FAMILIES

    # a default run still writes v1's records: v1's families, checkpoints, fold scheme, ticket
    monkeypatch.setenv(M.DATA_VAR, str(tmp_path / "data"))
    registry = M.temp_registry(tmp_path)
    freeze_v1(registry)
    run_v1(registry, tmp_path / "data" / "reports")
    records = registry.records()
    assert sorted((r.family_id, r.variant) for r in records) == sorted(
        (f, M.label(k)) for f in mf.FAMILIES for k in M.V1_CHECKPOINTS
    )
    for r in records:
        assert r.fold_scheme == M.V1_FOLD_SCHEME and r.ticket == M.V1_TICKET
        assert r.params["selection"] == r.variant


def test_the_v1_records_are_unchanged_by_a_v2_run(tmp_path, monkeypatch):
    monkeypatch.setenv(M.DATA_VAR, str(tmp_path / "data"))
    out_dir = tmp_path / "data" / "reports"
    registry = M.temp_registry(tmp_path)
    freeze_v1(registry)
    run_v1(registry, out_dir)
    before = registry.records()
    assert {r.family_id for r in before} == set(mf.FAMILIES)
    v1_hashes = {f: registry.frozen_spec_hash(f) for f in mf.FAMILIES}

    for family_id, spec in mf.family_specs(**M.V2).items():
        registry.freeze_family(family_id, spec)
    run_v2(registry, out_dir, races=S.study_races(), nowcast_for=S.fold_nowcasts().nowcast_for)
    after = registry.records()
    assert after[: len(before)] == before, "a v1 record changed or moved"
    added = after[len(before) :]
    assert {r.family_id for r in added} == {M.v2_family_of(f) for f in mf.FAMILIES}
    assert not {r.family_id for r in added} & set(mf.FAMILIES), "the v2 run wrote a v1 record"
    assert {f: registry.frozen_spec_hash(f) for f in mf.FAMILIES} == v1_hashes
    assert mf.spec_hash() == V1_SPEC_HASH


# --------------------------------------------------------------------------- walk-forward


def test_q_is_read_on_the_folds_projected_board(rows):
    """Every rule x member x k x checkpoint of the reference members equals the reference with each
    race picked and filtered on its own fold's projection; the support module has checked that
    q on one shared fold, on swapped folds or on the observed board gives other totals."""
    assert not M.same_table(M.ref_table(q_on="observed"), M.RIGHT)
    assert not M.same_table(M.ref_table(q_on=dict.fromkeys(S.SCORED, "2020Q1")), M.RIGHT)
    checked = 0
    for (rule, lab, k, ck), expected in M.RIGHT.items():
        row = rows[(rule, M.member(lab), k, ck)]
        got = (
            row["n_bets"],
            row["n_tickets"],
            row["n_meetings"],
            row["staked_yen"],
            row["returned_yen"],
            row["gain"],
        )
        assert M.same(got, expected), (rule, lab, k, ck, got, expected)
        if expected[0]:
            assert row["return_per_100"] == pytest.approx(100.0 * expected[4] / expected[3])
            checked += 1
        else:
            assert row["return_per_100"] is None and row["gain"] is None, (rule, lab, k, ck)
    assert checked >= 12


def test_only_walk_forward_test_races_are_scored(v2_study, rows):
    """PRE (before 2020-Q1), Q3 (a fold without a fit) and HELD (a holdout day a fitted fold
    covers) pay 99,990 yen on every combination and both members rate their every runner far
    above the crowd: scoring any one moves the totals."""
    assert v2_study.opened == []
    assert holdout.is_holdout_day("japan", S.HELD_DAY) and S.CARD["PRE"][0] < date(2020, 1, 1)
    leaked = {**S.FOLD_ASSIGN, "PRE": "2020Q1", "Q3": "2020Q2", "HELD": "2026Q4"}
    everything = (*S.SCORED, *S.UNSCORED)
    for name in S.UNSCORED:
        one = {**S.FOLD_ASSIGN, name: leaked[name]}
        moved = M.ref_table(picks_on=one, q_on=one, races=everything)
        assert not M.same_table(moved, M.RIGHT), name
    for (rule, lab, k, ck), expected in M.RIGHT.items():
        row = rows[(rule, M.member(lab), k, ck)]
        assert row["n_bets"] == expected[0], (rule, lab, k, ck)
        assert row["returned_yen"] == pytest.approx(expected[4]), (rule, lab, k, ck)
        assert row["returned_yen"] < S.PLANTED, (rule, lab, k, ck)

    scored_days = {S.CARD[n][0] for n in S.SCORED}
    asked = set(v2_study.spy.asked)
    assert scored_days <= asked, "a scored race's own date was not asked of nowcast_for"
    assert asked <= {day for day, *_ in S.CARD.values()}, "nowcast_for was asked another date"
    assert S.HELD_DAY not in asked, "the holdout day's fold was asked: its race was read"
    for r in v2_study.registry.records():
        assert r.holdout_open is None
        assert S.fit_id("2026Q4") not in on_record(r), "the holdout race was projected"


# --------------------------------------------------------------------------- rows and records


def test_every_combination_and_checkpoint_is_a_v2_row(rows):
    expected = {
        (c.rule_id, c.member_id, float(c.k), ck)
        for c in mf.COMBINATIONS.values()
        for ck in M.V2_CHECKPOINTS
    }
    assert set(rows) == expected
    for (rule, m, k, ck), row in rows.items():
        cid = mf.combination_id(rule, m, k)
        assert row["combination_id"] == cid
        assert row["family_id"] == M.v2_family_of(mf.COMBINATIONS[cid].family_id)
        assert row["selection"] == f"predicted_final@T-{ck}"

    # #715's member is registered unavailable, #92's and #93's have no predictions in this run,
    # and a #713 rule no projected board reads stays unmeasured under every member
    absent = {M.member("C"), M.member("J"), *(m for m, v in mf.MEMBERS.items() if v.ticket == 93)}
    unmeasured_rule = next(r for r, rule in pf.RULES.items() if rule.unmeasured)
    picked = [key for key in rows if key[1] in absent or key[0] == unmeasured_rule]
    assert len(picked) > 3 * len(pf.RULES) * len(M.K_GRID)
    for key in picked:
        row = rows[key]
        assert row["return_per_100"] is None and row["gain"] is None, key
        assert row["n_bets"] == 0, key
        assert isinstance(row["note"], str) and row["note"].strip(), key


def test_one_record_per_v2_family_and_checkpoint(v2_study):
    records = v2_study.registry.records()
    assert sorted((r.family_id, r.variant) for r in records) == sorted(
        (M.v2_family_of(f), M.label(k)) for f in mf.FAMILIES for k in M.V2_CHECKPOINTS
    ), "one record per (v2 family, checkpoint), and no v1 record"
    v1_of = {M.v2_family_of(f): f for f in mf.FAMILIES}
    declared = M.provenances()
    seen = set()
    for r in records:
        assert r.params["selection"] == r.variant
        assert r.fold_scheme == M.V2_FOLD_SCHEME
        assert r.ticket == M.V2_TICKET
        assert "jravan" in {s.lower().replace("-", "") for s in r.sources}
        assert set(r.params["rules"]) == set(mf.FAMILIES[v1_of[r.family_id]]), r.family_id
        text = on_record(r)
        for fold in ("2020Q1", "2020Q2", "2020Q4"):
            assert S.fit_id(fold) in text, f"{fold}'s fit is not on {r.family_id}'s record"
        member_id = r.params["member_id"]
        if member_id in declared:
            assert r.params.get("member_provenance") == declared[member_id], r.family_id
            seen.add(member_id)
    assert seen == set(declared)
    for family_id, spec in mf.family_specs(**M.V2).items():
        assert v2_study.registry.frozen_spec_hash(family_id) == _spec_hash(spec)
    path = Path(v2_study.result.report_path).resolve()
    assert path.is_file() and path.is_relative_to(v2_study.out_dir.resolve())
    assert not path.is_relative_to(REPO_ROOT)


# --------------------------------------------------------------------------- refusals


def _assert_refused(registry, out_dir, error, **kwargs) -> None:
    read: list = []
    asked: list = []

    def races():
        read.append(True)
        yield from S.study_races()

    def nowcast_for(race_date):
        asked.append(race_date)
        raise AssertionError("nowcast_for was asked before the run's checks")

    with pytest.raises(error):
        run_v2(registry, out_dir, races=races(), nowcast_for=nowcast_for, **kwargs)
    assert read == [], "a race was read before the run's checks"
    assert asked == [], "nowcast_for was asked before the run's checks"
    assert registry.records() == []
    assert M.files_under(out_dir) == []


def test_v2_refuses_before_its_families_are_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv(M.DATA_VAR, str(tmp_path / "data"))
    specs = mf.family_specs(**M.V2)
    v2_ids = sorted(specs)
    first, rest = v2_ids[0], v2_ids[1:]
    v1_of_first = next(f for f in mf.FAMILIES if M.v2_family_of(f) == first)

    def freeze_rest(registry):
        for family_id in rest:
            registry.freeze_family(family_id, specs[family_id])

    cases = {
        "nothing-frozen": [],
        "only-v1-frozen": [freeze_v1],
        "one-v2-family-missing": [freeze_v1, freeze_rest],
        "a-v2-family-frozen-with-its-v1-spec": [
            freeze_rest,
            lambda reg: reg.freeze_family(first, mf.family_spec(v1_of_first)),
        ],
        "a-v2-family-frozen-with-another-spec": [
            freeze_rest,
            lambda reg: reg.freeze_family(first, {"not": "the spec", "ticket": 799}),
        ],
    }
    for name, steps in cases.items():
        root = tmp_path / name
        registry = M.temp_registry(root)
        for step in steps:
            step(registry)
        _assert_refused(registry, root / "data" / "reports", mf.FamilyNotFrozen)

    # v1's own check is unchanged: every v2 family frozen does not let a default run through
    registry = frozen_v2_registry(tmp_path / "v2-only")
    read: list = []

    def v1_races():
        read.append(True)
        yield from (S.make_race(n, boards_at=S.V1_BOARDS_AT) for n in S.SCORED)

    with pytest.raises(mf.FamilyNotFrozen):
        run_v1(registry, tmp_path / "v2-only" / "data" / "reports", races=v1_races())
    assert read == [] and registry.records() == []


BAD = {
    "no declaration": None,
    "in-sample": {"out_of_fold": False},
    "final-board inputs": {"final_board_inputs": True},
    "out_of_fold not declared": {"out_of_fold": M.DROP},
    "no fit id": {"fit_id": M.DROP},
    "an empty fit id": {"fit_id": "  "},
}


@pytest.mark.parametrize("lab", ["A", "B"])
@pytest.mark.parametrize("what", sorted(BAD))
def test_a_member_without_oof_provenance_is_refused(tmp_path, monkeypatch, lab, what):
    monkeypatch.setenv(M.DATA_VAR, str(tmp_path / "data"))
    registry = frozen_v2_registry(tmp_path)
    prov = M.provenances()
    if BAD[what] is None:
        del prov[M.member(lab)]
    else:
        prov[M.member(lab)] = M.declaration(lab, **BAD[what])
    _assert_refused(registry, tmp_path / "data" / "reports", ValueError, prov=prov)
