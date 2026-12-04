"""Ticket #1026: the stack keeps races a member does not cover, `research/ensemble.py`.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.ensemble``:

- ``EnsembleSpec.absent``: "drop" (the default) or "zero", passed to ``stacking.join_members`` by
  ``stack`` and ``fit_live``; any other value is a ValueError.
- ``spec_body(spec)``: the key "absent" enters the body only when it is not "drop", so v1's and
  v2's frozen bodies are byte for byte what they froze (the golden hashes below, sha256 of the
  sorted, compact JSON of ``spec_body`` on main before #1026, the registry's own spec hash).
- ``fit_live`` writes the mode into the live fit's JSON as the top-level key "absent" when it is
  "zero" (what ``board.ensemble_live.ensemble_p`` reads); with "drop" the key is absent or "drop".

All data is synthetic (``ensemble_support``); registries are temp files and the data directory a
temp directory.
"""

from __future__ import annotations  # noqa: I001 (ensemble_support sorts as third-party)

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import ensemble_support as S
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research import ensemble as E

GOLDEN_BODY_HASH = {
    "v1 default": "1f327e1cd3ca8c23ec938663b7e8e90d0237162260e0685663ff907b7c356f04",
    "v1, one grid point": "eb33dba43d9ea543f1886965a4ba816337d19449d21f526876ccbf95ca633263",
    "v2 default": "630130a24d87344446efe68e0b8be30c930893efdaf61b03a6fa632a7ec43a0d",
}
SPECS = {
    "v1 default": {},
    "v1, one grid point": {"ridge": (1.0,), "quadratic": (False,)},
    "v2 default": E.V2,
}


def body_hash(body: dict) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_v1_spec_body_is_unchanged_with_the_default() -> None:
    for name, overrides in SPECS.items():
        default = E.ensemble_spec(**overrides)
        assert default.absent == "drop", name
        spelt = E.ensemble_spec(**overrides, absent="drop")
        for spec in (default, spelt):
            body = E.spec_body(spec)
            assert "absent" not in body, name
            assert body_hash(body) == GOLDEN_BODY_HASH[name], name


@pytest.mark.parametrize("name", list(SPECS))
def test_absent_is_in_the_spec_body_when_zero(name: str, tmp_path: Path) -> None:
    overrides = SPECS[name]
    default = E.spec_body(E.ensemble_spec(**overrides))
    zero = E.spec_body(E.ensemble_spec(**overrides, absent="zero"))
    # pre-registered: the mode is in the frozen body, and nothing else moves
    assert zero.get("absent") == "zero"
    assert {k: v for k, v in zero.items() if k != "absent"} == default
    assert body_hash(zero) != GOLDEN_BODY_HASH[name]
    # with #1051's flag too, each key only when set
    both = E.spec_body(E.ensemble_spec(**overrides, absent="zero"), flat_only=True)
    assert both.get("absent") == "zero" and both.get("flat_only") is True
    assert {k: v for k, v in both.items() if k not in ("absent", "flat_only")} == default
    # the registry freezes it as written
    registry = new_registry(tmp_path)
    spec_hash = registry.freeze_family("test-1026-zero", zero)
    assert spec_hash == body_hash(zero)
    assert registry.frozen_spec("test-1026-zero").get("absent") == "zero"
    # an unknown mode is refused at the spec
    for bad in ("fill", "Zero", "", None):
        with pytest.raises(ValueError):
            E.ensemble_spec(**overrides, absent=bad)


# --------------------------------------------------------------------------- the runs

GAP_RACES = ("-R02", "-R05")  # the form member covers no runner of these races at any checkpoint


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the stack never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


@pytest.fixture(scope="module")
def gapped() -> S.World:
    world = S.make_world(seed=1026, beta_board=1.0, beta_form=0.8)
    members = world.members
    gap = members["race_id"].str.endswith(GAP_RACES) & members["member"].str.startswith(S.FORM)
    return S.World(frame=world.frame, members=members.loc[~gap].reset_index(drop=True))


def gap_race_ids(world: S.World) -> set[str]:
    races = world.frame["race_id"].astype(str)
    return set(races.loc[races.str.endswith(GAP_RACES)])


def one_point(**overrides):
    return E.ensemble_spec(ridge=(1.0,), quadratic=(False,), **overrides)


def run(root: Path, world: S.World, spec, what: str):
    data_dir = root / "data"
    files = S.write_members(world.members, root / "inputs")
    registry = new_registry(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        if what == "stack":
            E.stack(files, frame=world.frame, spec=spec, registry=registry, out_dir=data_dir / "r")
            exports = {
                cp: S.read_export(data_dir / "features" / "japan" / "members", f"{S.STACK}-t{cp}")
                for cp in S.CHECKPOINTS
            }
            return registry, exports
        E.fit_live(files, frame=world.frame, spec=spec, registry=registry)
        pointer = data_dir / "models" / "japan" / "v0" / "current.json"
        entry = json.loads(pointer.read_text(encoding="utf-8"))["ensemble"]
        fit = json.loads((pointer.parent / Path(entry["fit"]).name).read_text(encoding="utf-8"))
        return registry, fit


def test_a_zero_stack_scores_the_races_a_member_does_not_cover(tmp_path, gapped) -> None:
    gaps = gap_race_ids(gapped)
    scored = set(
        gapped.frame.loc[
            pd.to_datetime(gapped.frame["race_date"]) >= pd.Timestamp(S.SCORED_FROM), "race_id"
        ].astype(str)
    )
    assert gaps & scored, "premise: some uncovered races fall in the scored folds"

    drop_registry, drop = run(tmp_path / "drop", gapped, one_point(), "stack")
    zero_registry, zero = run(tmp_path / "zero", gapped, one_point(absent="zero"), "stack")
    assert "absent" not in drop_registry.frozen_spec(S.FAMILY)
    assert zero_registry.frozen_spec(S.FAMILY).get("absent") == "zero"
    for cp in S.CHECKPOINTS:
        drop_races = set(drop[cp]["race_id"].astype(str))
        zero_races = set(zero[cp]["race_id"].astype(str))
        assert drop_races and not drop_races & gaps, cp
        # the zero stack scores the covered races and the uncovered scored ones as well
        assert drop_races <= zero_races, cp
        assert gaps & scored <= zero_races, cp
        # each scored race's p sums to one, the uncovered ones included
        sums = zero[cp].groupby("race_id")["p"].sum()
        assert ((sums - 1.0).abs() < 1e-9).all(), cp


def test_fit_live_records_the_absent_mode(tmp_path, gapped) -> None:
    _, drop = run(tmp_path / "drop", gapped, one_point(), "live")
    zero_registry, zero = run(tmp_path / "zero", gapped, one_point(absent="zero"), "live")
    assert drop.get("absent", "drop") == "drop"
    assert zero.get("absent") == "zero"
    assert zero_registry.frozen_spec(S.FAMILY).get("absent") == "zero"
    races = gapped.frame["race_id"].nunique()
    for cp in map(str, S.CHECKPOINTS):
        # the zero fit trains on every development race, the drop fit on the covered ones only
        assert drop["checkpoints"][cp]["n_races"] == races - len(gap_race_ids(gapped))
        assert zero["checkpoints"][cp]["n_races"] == races
