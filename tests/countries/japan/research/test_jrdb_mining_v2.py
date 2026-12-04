"""Ticket #1042: `japan-mining-jrdb-v2`, #823's survivors confirmed with a fixed ridge.

v1's confirmation (81 survivors per checkpoint, unpenalised) is recorded as failed; v2 reuses v1's
saved discovery (no new discovery) and fits its confirmation at ``RIDGE_V2``. Contract pinned
here, in ``horsetrack.countries.japan.research.jrdb_mining``:

- ``FAMILY_V2 == "japan-mining-jrdb-v2"``, ``MEMBER_V2 == "jrdb_v2"``, ``TICKET_V2 == 1042``,
  ``RIDGE_V2 == 10.0``; ``mining_spec_v2(**overrides)``: v1's spec (features, checkpoints,
  discovery_end, k grid) with family FAMILY_V2, ticket and seed 1042, member MEMBER_V2 and ridge
  RIDGE_V2.
- ``confirm(frame, spec, discovery, ...)`` names the members by the spec: ``jrdb_v2-t<k>`` and
  ``jrdb_v2-placebo-t<k>`` for the v2 spec (v1's stay ``jrdb_v1-...``).
- v1's ``mining_spec()`` (ridge 0.0) and ``frame_spec()`` are unchanged: their hashes below were
  computed from the code before the change.
- ``horsetrack japan mining jrdb freeze --v2`` freezes ``japan-mining-jrdb-v2-confirmation`` on
  v1's saved discovery; ``confirm --v2 --last-year Y`` runs the v2 confirmation on v1's frame
  construction (the frozen ``japan-mining-jrdb-v1-frame``) and writes the committed summary of
  the v1 families and the v2 confirmation; without a frozen v2 spec it is refused
  (``mining.FamilyNotFrozen``) before any member file. Without ``--v2`` both commands are v1's.

The frame is #808's synthetic harness frame with its planted features renamed to JRDB feature
names; the data directory, the registry and the summary writer are the test's. Every value is
made up (D21).
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import json
from pathlib import Path

import pandas as pd
import pytest

import mining_confirm_support as C
from day_cap_support import legacy_body, legacy_hash
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry, _spec_hash, is_licensed_record
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as flow

V1 = "japan-mining-jrdb-v1"
V2 = "japan-mining-jrdb-v2"
V1_STAGES = ("discovery", "placebo-discovery", "confirmation", "frame")
N_BOOT = 200
# planted synthetic features under JRDB feature names (made-up values)
RENAME = {"feat_up": "kyi_idm", "feat_down": "base_odds_gap", "noise_a": "kka_jra_1st"}
SURVIVORS = [
    ("kyi_idm", 11, 1),
    ("kyi_idm", 6, 1),
    ("base_odds_gap", 11, -1),
    ("base_odds_gap", 6, -1),
]
# _spec_hash before #1042 of v1's confirmation_spec on hand_discovery() (n_boot 1000), and of
# frame_spec()
V1_CONFIRMATION_HASH = "617cdf39a6ca877a53c76e285228864701ef2cc2715735f295f20d5b2ff5bf41"
V1_FRAME_HASH = "0ac51c8508aeaa753258673df911b32be80d56ffc5350a204978405c8f4391f9"


def _module():
    from horsetrack.countries.japan.research import jrdb_mining

    return jrdb_mining


def hand_discovery() -> mining.Discovery:
    return mining.Discovery(
        survivors=[
            mining.Survivor("kyi_idm", 11, 1),
            mining.Survivor("base_odds_gap", 6, -1),
            mining.Survivor("kka_jra_1st", 11, -1),
        ],
        tested=162,
        placebo_survivors=0,
        table=pd.DataFrame(),
    )


def synthetic_discovery() -> mining.Discovery:
    return mining.Discovery(
        survivors=[mining.Survivor(f, c, s) for f, c, s in SURVIVORS],
        tested=6,
        placebo_survivors=0,
        table=pd.DataFrame(),
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return C.make_frame().rename(columns=RENAME)


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def _members(data_dir: Path) -> list[str]:
    folder = data_dir / "features" / "japan" / "members"
    return sorted(p.stem for p in folder.glob("*.parquet")) if folder.exists() else []


def _names(stem: str) -> list[str]:
    return sorted(f"{stem}{run}-t{k}" for run in ("", "-placebo") for k in (11, 6))


# --------------------------------------------------------------------------- the specs


def test_v1_keeps_ridge_zero_and_its_frozen_hashes():
    """v1's spec has ridge 0.0, and its confirmation body (less the research cap it records since
    #1162) and frame spec hash as before #1042."""
    module = _module()
    spec = module.mining_spec()
    assert spec.ridge == 0.0
    assert (spec.family_id, spec.member, spec.ticket, spec.seed) == (V1, "jrdb_v1", 823, 823)
    body = mining.confirmation_spec(spec, hand_discovery())
    assert body["ridge"] == 0.0
    assert legacy_hash(body) == V1_CONFIRMATION_HASH
    assert _spec_hash(module.frame_spec()) == V1_FRAME_HASH


def test_the_v2_spec_is_v1s_with_its_own_family_member_and_ridge():
    module = _module()
    assert module.FAMILY_V2 == V2
    assert module.MEMBER_V2 == "jrdb_v2"
    assert module.TICKET_V2 == 1042
    assert module.RIDGE_V2 == 10.0
    v1, v2 = module.mining_spec(), module.mining_spec_v2()
    assert isinstance(v2, mining.MiningSpec)
    assert (v2.family_id, v2.member, v2.ticket, v2.seed, v2.ridge) == (
        V2,
        "jrdb_v2",
        1042,
        1042,
        10.0,
    )
    assert tuple(v2.features) == tuple(v1.features) == tuple(module.FEATURES)
    assert tuple(v2.checkpoints) == tuple(v1.checkpoints) == (11, 6)
    assert v2.discovery_end == v1.discovery_end
    assert tuple(v2.k_grid) == tuple(v1.k_grid)
    assert v2.fdr_q == v1.fdr_q
    other = module.mining_spec_v2(seed=5, k_grid=(1.5,))
    assert (other.seed, other.k_grid, other.ridge, other.family_id) == (5, (1.5,), 10.0, V2)


def test_the_v2_confirmation_spec_differs_from_v1s_only_by_ticket_seed_member_and_ridge():
    """On the same (v1) discovery, v2's confirmation body is v1's with ticket and seed 1042,
    member jrdb_v2 and ridge 10.0 (the bootstrap's seed following the spec's)."""
    module = _module()
    d = hand_discovery()
    v1 = mining.confirmation_spec(module.mining_spec(), d)
    v2 = mining.confirmation_spec(module.mining_spec_v2(), d)
    changed = {k for k in v1.keys() | v2.keys() if v1.get(k) != v2.get(k)}
    assert changed == {"ticket", "seed", "member", "ridge", "bootstrap"}
    assert (v2["ticket"], v2["seed"], v2["member"], v2["ridge"]) == (1042, 1042, "jrdb_v2", 10.0)
    assert v2["bootstrap"] == v1["bootstrap"] | {"seed": 1042}
    assert v2["survivors"] == v1["survivors"]


# --------------------------------------------------------------------------- the family's confirm


def test_confirm_names_the_v2_members_and_records_them_licensed(frame, tmp_path, monkeypatch):
    """The family's confirm on the v2 spec writes jrdb_v2-t<k> and jrdb_v2-placebo-t<k> only,
    its records in japan-mining-jrdb-v2-confirmation, each naming JRDB and licensed."""
    module = _module()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    spec = module.mining_spec_v2(features=tuple(RENAME.values()))
    d = synthetic_discovery()
    registry.freeze_family(f"{V2}-confirmation", mining.confirmation_spec(spec, d, n_boot=N_BOOT))
    result = module.confirm(
        frame, spec, d, registry=registry, out_dir=data_dir / "reports" / "mining", n_boot=N_BOOT
    )
    assert sorted(set(result.table["member"])) == _names("jrdb_v2")
    assert sorted(result.members) == _names("jrdb_v2")
    assert _members(data_dir) == _names("jrdb_v2")
    assert (result.table["status"] == "scored").all(), result.table[["member", "error"]]
    records = [r for r in registry.records() if r.family_id == f"{V2}-confirmation"]
    assert {r.params["member"] for r in records} == set(_names("jrdb_v2"))
    assert len(records) == 4 * len(spec.k_grid)
    for record in records:
        assert any("jrdb" in str(s).lower() for s in record.sources), record.sources
        assert is_licensed_record(record)
        assert record.ticket == 1042
    assert not [r for r in registry.records() if r.family_id == f"{V1}-confirmation"]


# --------------------------------------------------------------------------- the command


class Cli:
    """The jrdb command on a temp data directory, a temp registry, the synthetic frame in place
    of real_frame and a recorder in place of the committed summary writer."""

    def __init__(self, tmp_path: Path, monkeypatch, frame: pd.DataFrame):
        from typer.testing import CliRunner

        from horsetrack.countries.japan.studies import ability

        module = _module()
        self.data_dir = tmp_path / "data"
        monkeypatch.setenv(paths.DATA_DIR_VAR, str(self.data_dir))
        _forbid_holdout(monkeypatch)
        self.registry = Registry(
            tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl"
        )
        self.frames: list[dict] = []
        self.summaries: list[set[str]] = []

        def fake_frame(years, *, nowcasts=None, echo=print, keep=None):
            self.frames.append({"years": list(years), "keep": None if keep is None else list(keep)})
            return frame.copy()

        def fake_summary(registry, families=()):
            assert registry is self.registry
            self.summaries.append(set(families))

        monkeypatch.setattr(module, "default_registry", lambda country="japan": self.registry)
        monkeypatch.setattr(module, "real_frame", fake_frame)
        monkeypatch.setattr(flow, "_nowcasts", lambda: None)
        monkeypatch.setattr(ability, "write_committed_summary", fake_summary)
        # v1's saved discovery, in discover_command's format
        path = module._discovery_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "family_id": V1,
            "survivors": [{"feature": f, "checkpoint": c, "sign": s} for f, c, s in SURVIVORS],
            "tested": 6,
            "placebo_survivors": 0,
            "table": [],
        }
        path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
        self.discovery = flow.load_discovery(path)
        self.runner = CliRunner()

    def __call__(self, *args: str):
        from horsetrack.cli import app

        return self.runner.invoke(app, ["japan", "mining", "jrdb", *args])

    def records(self, family: str) -> list:
        return [r for r in self.registry.records() if r.family_id == family]


def test_freeze_v2_freezes_the_v2_confirmation_on_v1s_discovery(frame, tmp_path, monkeypatch):
    """freeze --v2 freezes japan-mining-jrdb-v2-confirmation (ridge 10.0, member jrdb_v2, ticket
    1042) on v1's saved discovery and leaves v1's confirmation alone; freeze without --v2 still
    freezes v1's (ridge 0.0) and leaves v2's hash where it was."""
    module = _module()
    cli = Cli(tmp_path, monkeypatch, frame)
    out = cli("freeze", "--v2", "--n-boot", str(N_BOOT))
    assert out.exit_code == 0, out.output
    v2_body = cli.registry.frozen_spec(f"{V2}-confirmation")
    assert v2_body is not None, "v2 confirmation not frozen"
    assert (v2_body["ridge"], v2_body["member"], v2_body["ticket"], v2_body["seed"]) == (
        10.0,
        "jrdb_v2",
        1042,
        1042,
    )
    assert v2_body["features"] == list(module.FEATURES)
    assert {(s["feature"], s["checkpoint"], s["sign"]) for s in v2_body["survivors"]} == set(
        SURVIVORS
    )
    assert v2_body["bootstrap"]["n_boot"] == N_BOOT
    assert cli.registry.frozen_spec_hash(f"{V1}-confirmation") is None
    v2_hash = cli.registry.frozen_spec_hash(f"{V2}-confirmation")

    out = cli("freeze", "--n-boot", str(N_BOOT))
    assert out.exit_code == 0, out.output
    v1_body = cli.registry.frozen_spec(f"{V1}-confirmation")
    assert v1_body is not None
    assert (v1_body["ridge"], v1_body["member"], v1_body["ticket"]) == (0.0, "jrdb_v1", 823)
    assert cli.registry.frozen_spec_hash(f"{V1}-confirmation") == _spec_hash(
        mining.confirmation_spec(module.mining_spec(), cli.discovery, n_boot=N_BOOT)
    )
    assert cli.registry.frozen_spec_hash(f"{V2}-confirmation") == v2_hash


def test_confirm_runs_v1s_confirmation_frozen_before_1162(frame, tmp_path, monkeypatch):
    """#1162: v1's confirmation as frozen before (its body without research_day_cap_yen) still
    passes the command's frozen check, and its records are capped at 30,000 yen under it."""
    module = _module()
    cli = Cli(tmp_path, monkeypatch, frame)
    body = legacy_body(mining.confirmation_spec(module.mining_spec(), cli.discovery, n_boot=N_BOOT))
    cli.registry.freeze_family(f"{V1}-confirmation", body)
    out = cli("confirm", "--last-year", "2020", "--n-boot", str(N_BOOT))
    assert out.exit_code == 0, (out.output, out.exception)
    records = cli.records(f"{V1}-confirmation")
    assert records and {r.params["day_cap"] for r in records} == {30_000}
    assert {r.params["spec_hash"] for r in records} == {_spec_hash(body)}


def test_confirm_v2_runs_on_v1s_frame_and_writes_the_v2_summary(frame, tmp_path, monkeypatch):
    """confirm --v2 runs the v2 confirmation on v1's frame construction (v1's frame family frozen,
    no v2 frame family, the survivors' features kept): the jrdb_v2 members, records in the v2
    confirmation family and the committed summary of v1's families and v2's confirmation. Then
    v1's freeze and confirm still give the jrdb_v1 members and v1's summary."""
    module = _module()
    cli = Cli(tmp_path, monkeypatch, frame)
    assert cli("freeze", "--v2", "--n-boot", str(N_BOOT)).exit_code == 0
    out = cli("confirm", "--v2", "--last-year", "2020", "--n-boot", str(N_BOOT))
    assert out.exit_code == 0, (out.output, out.exception)

    assert _members(cli.data_dir) == _names("jrdb_v2")
    records = cli.records(f"{V2}-confirmation")
    assert {r.params["member"] for r in records} == set(_names("jrdb_v2"))
    assert len(records) == 4 * len(module.mining_spec_v2().k_grid)
    assert {r.status for r in records} == {"scored"}
    assert all(r.ticket == 1042 for r in records)
    assert {r.params["day_cap"] for r in records} == {None}, "#1162: frozen now, no research cap"
    assert not cli.records(f"{V1}-confirmation")

    assert cli.registry.frozen_spec_hash(f"{V1}-frame") == _spec_hash(module.frame_spec())
    assert cli.registry.frozen_spec_hash(f"{V2}-frame") is None
    assert len(cli.frames) == 1
    assert set(cli.frames[0]["keep"]) == {"kyi_idm", "base_odds_gap"}
    assert cli.frames[0]["years"][-1] == 2020

    assert len(cli.summaries) == 1
    assert cli.summaries[0] >= {f"{V1}-{s}" for s in V1_STAGES} | {f"{V2}-confirmation"}

    assert cli("freeze", "--n-boot", str(N_BOOT)).exit_code == 0
    out = cli("confirm", "--last-year", "2020", "--n-boot", str(N_BOOT))
    assert out.exit_code == 0, (out.output, out.exception)
    assert _members(cli.data_dir) == sorted(_names("jrdb_v1") + _names("jrdb_v2"))
    assert {r.params["member"] for r in cli.records(f"{V1}-confirmation")} == set(_names("jrdb_v1"))
    assert len(cli.records(f"{V2}-confirmation")) == len(records), "v1's run adds no v2 record"
    assert cli.summaries[1] == {f"{V1}-{s}" for s in V1_STAGES}


def test_confirm_v2_without_a_frozen_v2_spec_is_refused(frame, tmp_path, monkeypatch):
    """With only v1's confirmation frozen, confirm --v2 raises FamilyNotFrozen before any member
    file or confirmation record."""
    cli = Cli(tmp_path, monkeypatch, frame)
    assert cli("freeze", "--n-boot", str(N_BOOT)).exit_code == 0  # v1's only
    out = cli("confirm", "--v2", "--last-year", "2020", "--n-boot", str(N_BOOT))
    assert out.exit_code != 0
    assert isinstance(out.exception, mining.FamilyNotFrozen), (out.output, out.exception)
    assert _members(cli.data_dir) == []
    assert not cli.records(f"{V2}-confirmation")
    assert not cli.records(f"{V1}-confirmation")
    assert not cli.summaries
