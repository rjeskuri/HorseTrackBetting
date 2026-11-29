"""Ticket #798: #713 re-run as frozen v2 families on per-fold nowcasts at T-11 and T-6.

Contract pinned here for `horsetrack.countries.japan.research.predicted_final` (v1's contract,
tests/countries/japan/research/test_predicted_final.py, is unchanged):

- `selection_label(k)` also accepts 11 and 6 (`predicted_final@T-11`, `predicted_final@T-6`),
  still accepts 10, 5 and 2, and raises ValueError for any other k.
- `family_specs(*, family_prefix=FAMILY_PREFIX, checkpoints=CHECKPOINTS, fold_scheme=FOLD_SCHEME,
  ticket=TICKET) -> {family_id: spec}`: the plain-JSON spec of every family of that version. The
  defaults are v1's: `family_specs() == {f: family_spec(f) for f in FAMILIES}`, so its hash is
  the v1 spec hash pinned below. With the v2 keywords (`family_prefix=
  "japan-713-predicted-final-v2"`, `checkpoints=(11, 6)`, `fold_scheme=
  "walk_forward:quarter:expanding:embargo7"`, `ticket=798`) it gives one family per v1 family,
  `japan-713-predicted-final-v2-<n8|x435|l82|e131|n1>`, each naming the same rules as its v1
  family, the fold scheme, the checkpoints [11, 6], the ticket 798 and the nowcast variant its
  per-fold fits come from (`reform` or `full-era`, models.v0.nowcast_folds.VARIANTS).
- `run_study(*, races, registry, out_dir, seed, n_boot, nowcast_for=..., checkpoints=(11, 6),
  family_prefix=..., fold_scheme=..., ticket=798)`, with no `nowcast`:
  - refuses with `FamilyNotFrozen` before it reads a race or asks `nowcast_for` anything unless
    every v2 family is frozen in `registry` with its v2 spec (v1's freezes do not count, nor a v2
    family frozen with another spec); a refusal appends no record and writes no file. The v1
    families' check is unchanged: v2 freezes do not let a default run through;
  - projects each race's T-11 and T-6 boards with `nowcast_for(race.race_date)`, its own fold's
    fit (`FoldNowcasts.nowcast_for`), never one shared nowcast;
  - scores only the races `nowcast_for` answers for: a race outside every fitted fold (before
    2020-Q1, or in a fold without a fit: KeyError) is not scored, nor a holdout day's race even
    when a fold covers it (`is_holdout_day`; `LockedHoldout.open` is never called);
  - `.rows`: one per (rule, k) for k in (11, 6), selection `predicted_final@T-k`, the family the
    v2 family of the rule's v1 family, totals as v1 defines them;
  - `.accuracy`: v1's table with each race's T-k prices projected by its own fold's fit;
  - appends one record per (v2 family, k): variant and params['selection'] `predicted_final@T-k`,
    fold_scheme `walk_forward:quarter:expanding:embargo7`, ticket 798, and the fit id of every
    fold that projected a race on the record (components, params or data_builds).

The folds' fits are made up (predicted_final_v2_support.py) and held in a real
`FoldNowcasts`; every expected total and accuracy cell is recomputed there from first principles,
and the walk-forward test first checks that one shared nowcast, or the folds swapped, would give
other totals.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predicted_final_v2_support as S
from horsetrack.core.eval import holdout
from horsetrack.core.eval.registry import Registry, _spec_hash
from horsetrack.countries.japan.research import predicted_final as pf

REPO_ROOT = Path(__file__).resolve().parents[4]
# The v1 spec hash at the merge base of #798 (main 46fde62): the defaults must reproduce it.
V1_SPEC_HASH = "7b43d73c72ff7485fafe1d74af4e23025df46d106fa26c3848980e01a3e987d1"
V1_FAMILIES = tuple(f"{S.V1_PREFIX}-{s}" for s in S.V1_SUFFIXES)


class Forbidden(AssertionError):
    pass


def frozen_v2_registry(root: Path) -> Registry:
    registry = S.temp_registry(root)
    for family_id, spec in pf.family_specs(**S.V2).items():
        registry.freeze_family(family_id, spec)
    return registry


def run_v2(registry: Registry, out_dir: Path, *, races, nowcast_for):
    return pf.run_study(
        races=races,
        nowcast_for=nowcast_for,
        registry=registry,
        out_dir=out_dir,
        seed=S.SEED,
        n_boot=S.N_BOOT,
        **S.V2,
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


def rows_by_key(rows) -> dict[tuple[str, int], dict]:
    out = {}
    for row in rows:
        key = (row["rule_id"], int(row["checkpoint_min"]))
        assert key not in out, f"{key} is two rows"
        out[key] = row
    return out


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
    root = tmp_path_factory.mktemp("predicted-final-v2").resolve()
    out_dir = root / "data" / "reports"
    opened: list = []

    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the study reads development days only")

    spy = S.NowcastSpy(S.fold_nowcasts())
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(S.DATA_VAR, str(root / "data"))
        mp.setattr(holdout.LockedHoldout, "open", no_open)
        registry = frozen_v2_registry(root)
        result = run_v2(registry, out_dir, races=S.study_races(), nowcast_for=spy)
    return StudyRun(result, registry, root, out_dir, spy, opened)


# --------------------------------------------------------------------------- v1 is untouched


def test_defaults_reproduce_the_v1_spec_hash(tmp_path, monkeypatch):
    assert pf.FAMILY_PREFIX == S.V1_PREFIX
    assert pf.FOLD_SCHEME == S.V1_FOLD_SCHEME
    assert tuple(pf.CHECKPOINTS) == S.V1_CHECKPOINTS
    assert pf.TICKET == S.V1_TICKET
    assert tuple(pf.FAMILIES) == V1_FAMILIES
    assert pf.spec_hash() == V1_SPEC_HASH, "the v1 spec moved"

    defaults = pf.family_specs()
    assert defaults == {f: pf.family_spec(f) for f in pf.FAMILIES}
    assert _spec_hash(defaults) == V1_SPEC_HASH
    assert pf.family_specs(**S.V1) == defaults, "v1's values spelled out are the defaults"

    v2 = pf.family_specs(**S.V2)
    assert set(v2) == {S.v2_family_of(f) for f in V1_FAMILIES}
    assert json.loads(json.dumps(v2)) == v2, "a v2 spec is plain JSON"
    assert _spec_hash(v2) != V1_SPEC_HASH
    v1_text = json.dumps(defaults)
    assert S.V2_FOLD_SCHEME not in v1_text
    assert not any(v in v1_text for v in S.NOWCAST_VARIANTS)
    texts = set()
    for v1_id in V1_FAMILIES:
        v2_id = S.v2_family_of(v1_id)
        spec = v2[v2_id]
        text = json.dumps(spec)
        texts.add(json.dumps(spec, sort_keys=True))
        assert spec != defaults[v1_id]
        assert v2_id in values(spec), f"{v2_id}'s spec does not name its family"
        missing = [r for r in pf.FAMILIES[v1_id] if json.dumps(r)[1:-1] not in text]
        assert not missing, f"{v2_id}'s spec does not name {missing[:3]}"
        assert S.V2_FOLD_SCHEME in text, f"{v2_id}'s spec does not name its fold scheme"
        assert [11, 6] in values(spec), f"{v2_id}'s spec does not name the checkpoints T-11, T-6"
        assert S.V2_TICKET in values(spec), f"{v2_id}'s spec does not name ticket 798"
        assert any(v in text for v in S.NOWCAST_VARIANTS), f"{v2_id} names no nowcast variant"
    assert len(texts) == len(V1_FAMILIES)

    # a default run still writes v1's records: v1's families, checkpoints, fold scheme, ticket
    monkeypatch.setenv(S.DATA_VAR, str(tmp_path / "data"))
    registry = S.temp_registry(tmp_path)
    for family_id in pf.FAMILIES:
        registry.freeze_family(family_id, pf.family_spec(family_id))
    pf.run_study(
        races=[S.make_race(n, boards_at=S.V1_BOARDS_AT) for n in S.SCORED],
        nowcast=S.v1_nowcast(),
        registry=registry,
        out_dir=tmp_path / "data" / "reports",
        seed=S.SEED,
        n_boot=S.N_BOOT,
    )
    records = registry.records()
    assert sorted((r.family_id, r.variant) for r in records) == sorted(
        (f, S.label(k)) for f in V1_FAMILIES for k in S.V1_CHECKPOINTS
    )
    for r in records:
        assert r.fold_scheme == S.V1_FOLD_SCHEME and r.ticket == S.V1_TICKET
        assert r.params["selection"] == r.variant


# --------------------------------------------------------------------------- the labels


def test_checkpoints_t11_and_t6_label_rows(request):
    for k in (11, 6, 10, 5, 2):
        assert pf.selection_label(k) == f"predicted_final@T-{k}"
    for k in (0, 1, 3, 4, 7, 8, 12, 15, 30):
        with pytest.raises(ValueError):
            pf.selection_label(k)

    v2_study = request.getfixturevalue("v2_study")
    family_of = {r: S.v2_family_of(f) for f, members in pf.FAMILIES.items() for r in members}
    rows = rows_by_key(v2_study.result.rows)
    assert set(rows) == {(r, k) for r in pf.RULES for k in S.V2_CHECKPOINTS}
    for (rule, k), row in rows.items():
        assert row["selection"] == f"predicted_final@T-{k}", (rule, k)
        assert row["family_id"] == family_of[rule], (rule, k)

    records = v2_study.registry.records()
    assert sorted((r.family_id, r.variant) for r in records) == sorted(
        (S.v2_family_of(f), S.label(k)) for f in V1_FAMILIES for k in S.V2_CHECKPOINTS
    ), "one record per (v2 family, checkpoint), and no v1 record"
    for r in records:
        assert r.params["selection"] == r.variant
        assert r.fold_scheme == S.V2_FOLD_SCHEME
        assert r.ticket == S.V2_TICKET
        assert r.holdout_open is None
        assert "jravan" in {s.lower().replace("-", "") for s in r.sources}
    specs = pf.family_specs(**S.V2)
    for family_id, spec in specs.items():
        assert v2_study.registry.frozen_spec_hash(family_id) == _spec_hash(spec)
    path = Path(v2_study.result.report_path).resolve()
    assert path.is_file() and path.is_relative_to(v2_study.out_dir.resolve())
    assert not path.is_relative_to(REPO_ROOT)


# --------------------------------------------------------------------------- walk-forward


def assert_accuracy(table: pd.DataFrame, expected: dict) -> None:
    got = {}
    for r in table.to_dict("records"):
        band = r["band"]
        if isinstance(band, (int, np.integer)) and not isinstance(band, bool):
            key = (int(r["checkpoint_min"]), str(r["pool"]), int(band))
            assert key not in got, f"{key} is two rows"
            got[key] = r
    assert set(got) == set(expected)
    for key, (n, err, rw) in expected.items():
        assert int(got[key]["n"]) == n, key
        assert got[key]["log_error"] == pytest.approx(err, abs=1e-9), key
        assert got[key]["log_error_rw"] == pytest.approx(rw, abs=1e-9), key


def test_each_race_is_projected_with_its_folds_nowcast(v2_study):
    right = S.ref_totals(S.FOLD_ASSIGN)
    # the totals tell the folds apart: one shared fit, or the folds swapped, gives other totals
    for fold in ("2020Q1", "2020Q2", "2020Q4"):
        assert S.ref_totals(dict.fromkeys(S.SCORED, fold)) != right, fold
    swapped = {**S.FOLD_ASSIGN, "A1": "2020Q2", "A2": "2020Q2", "B1": "2020Q1"}
    assert S.ref_totals(swapped) != right
    assert S.ref_accuracy(dict.fromkeys(S.SCORED, "2020Q1")) != S.ref_accuracy(S.FOLD_ASSIGN)

    rows = rows_by_key(v2_study.result.rows)
    for (rule, k), (n_bets, n_tickets, n_meetings, staked, returned) in right.items():
        row = rows[(rule, k)]
        got = (row["n_bets"], row["n_tickets"], row["n_meetings"])
        assert got == (n_bets, n_tickets, n_meetings), (rule, k)
        assert row["staked_yen"] == pytest.approx(staked), (rule, k)
        assert row["returned_yen"] == pytest.approx(returned), (rule, k)
        assert row["return_per_100"] == pytest.approx(100.0 * returned / staked, rel=1e-9)
        if n_meetings >= 2:
            lo, hi, value = row["ci_lo"], row["ci_hi"], row["return_per_100"]
            assert lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)
            assert lo <= value + 1e-9 and value <= hi + 1e-9, (rule, k, lo, value, hi)

    # PRE (before 2020-Q1), Q3 (a fold without a fit) and HELD (a holdout day a fitted fold
    # covers) carry 99,990-yen dividends on A1's boards: scoring any one moves the totals above
    assert v2_study.opened == []
    assert holdout.is_holdout_day("japan", S.HELD_DAY) and S.CARD["PRE"][0] < date(2020, 1, 1)
    leaked = {**S.FOLD_ASSIGN, "PRE": "2020Q1", "Q3": "2020Q2"}
    assert S.ref_totals(leaked, races=(*S.SCORED, *S.UNSCORED)) != right
    assert rows[(S.FAV, 11)]["n_bets"] == rows[(S.FAV, 6)]["n_bets"] == len(S.SCORED)

    assert_accuracy(v2_study.result.accuracy, S.ref_accuracy(S.FOLD_ASSIGN))

    scored_days = {S.CARD[n][0] for n in S.SCORED}
    asked = set(v2_study.spy.asked)
    assert scored_days <= asked, "a scored race's own date was not asked of nowcast_for"
    assert asked <= {day for day, *_ in S.CARD.values()}, "nowcast_for was asked another date"

    for r in v2_study.registry.records():
        provenance = json.dumps(
            {"c": r.components, "p": r.params, "b": r.data_builds}, default=str, sort_keys=True
        )
        for fold in ("2020Q1", "2020Q2", "2020Q4"):
            assert S.fit_id(fold) in provenance, f"{fold}'s fit is not on {r.family_id}'s record"


# --------------------------------------------------------------------------- pre-registration


def test_v2_refuses_before_its_families_are_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv(S.DATA_VAR, str(tmp_path / "data"))
    specs = pf.family_specs(**S.V2)
    v2_ids = sorted(specs)
    assert v2_ids == sorted(S.v2_family_of(f) for f in V1_FAMILIES)
    first, rest = v2_ids[0], v2_ids[1:]
    v1_of_first = next(f for f in V1_FAMILIES if S.v2_family_of(f) == first)

    def freeze_v1(registry):
        for family_id in pf.FAMILIES:
            registry.freeze_family(family_id, pf.family_spec(family_id))

    def freeze_rest(registry):
        for family_id in rest:
            registry.freeze_family(family_id, specs[family_id])

    cases = {
        "nothing-frozen": [],
        "only-v1-frozen": [freeze_v1],
        "one-v2-family-missing": [freeze_v1, freeze_rest],
        "a-v2-family-frozen-with-its-v1-spec": [
            freeze_rest,
            lambda reg: reg.freeze_family(first, pf.family_spec(v1_of_first)),
        ],
        "a-v2-family-frozen-with-another-spec": [
            freeze_rest,
            lambda reg: reg.freeze_family(first, {"not": "the spec", "ticket": 798}),
        ],
    }
    for name, steps in cases.items():
        root = tmp_path / name
        registry = S.temp_registry(root)
        for step in steps:
            step(registry)
        read: list = []
        asked: list = []

        def races(read=read):
            read.append(True)
            yield from S.study_races()

        def nowcast_for(race_date, asked=asked):
            asked.append(race_date)
            raise AssertionError("nowcast_for was asked before the freeze was checked")

        out_dir = root / "data" / "reports"
        with pytest.raises(pf.FamilyNotFrozen):
            run_v2(registry, out_dir, races=races(), nowcast_for=nowcast_for)
        assert read == [], f"{name}: a race was read before the freeze was checked"
        assert asked == [], f"{name}: nowcast_for was asked before the freeze was checked"
        assert registry.records() == [], name
        assert S.files_under(out_dir) == [], name

    # v1's own check is unchanged: every v2 family frozen does not let a default run through
    registry = frozen_v2_registry(tmp_path / "v2-only")
    read: list = []

    def v1_races():
        read.append(True)
        yield from (S.make_race(n, boards_at=S.V1_BOARDS_AT) for n in S.SCORED)

    with pytest.raises(pf.FamilyNotFrozen):
        pf.run_study(
            races=v1_races(),
            nowcast=S.v1_nowcast(),
            registry=registry,
            out_dir=tmp_path / "v2-only" / "data" / "reports",
            seed=S.SEED,
            n_boot=S.N_BOOT,
        )
    assert read == [] and registry.records() == []
