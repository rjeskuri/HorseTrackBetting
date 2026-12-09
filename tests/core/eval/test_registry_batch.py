"""Ticket #1031 (review round 1): a batch of runs appended under one lock and one read.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.core.eval.registry``:

- ``Registry.append_many(records) -> list[str]`` takes a list of ``RunRecord`` and returns, in
  order, the run ids ``append`` returns for the same records appended one at a time. The file it
  leaves is byte for byte the file those appends leave (with the clock held still), so
  ``verify()``, ``records()``, ``family_size`` and every run id are what one-by-one appends give.
- It reads and verifies the chain already in the file once, whatever the batch size: at most one
  ``_parse``, and at most one ``_open_line`` per line already in the file plus one per new line.
- All or nothing: whatever ``append`` refuses for a record, given the records before it in the
  file and in the batch (a broken rule, a run already in the registry or earlier in the batch, a
  family whose summary file is taken, an unknown ``holdout_open``, a non-``RunRecord``), the
  batch raises as ``append`` would (``RecordRefused``; ``TypeError`` allowed for a non-record)
  and the file is left byte for byte unchanged. A tampered file raises ``RegistryTampered`` and is
  left as it was.
- An empty batch returns ``[]`` and adds nothing.

Every path is under ``tmp_path``; every value is synthetic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from horsetrack.core.eval import registry as registry_module
from horsetrack.core.eval.registry import (
    FoldMetric,
    RecordRefused,
    Registry,
    RegistryTampered,
    RunRecord,
)

GIT_SHA = "1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d"
BUILD = hashlib.sha256(b"synthetic batch build").hexdigest()
FAMILIES = ("F-alpha", "F-beta", "F-gamma")
BASE_FAMILY = "F-base"
STILL = datetime(2026, 12, 1, 9, 30, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- helpers


class _StillClock(datetime):
    """``datetime`` whose ``now`` is fixed, so two files written at different moments compare."""

    @classmethod
    def now(cls, tz=None):  # noqa: D102
        return STILL if tz is not None else STILL.replace(tzinfo=None)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "guard-data"))


@pytest.fixture
def still_clock(monkeypatch):
    monkeypatch.setattr(registry_module, "datetime", _StillClock)


def canonical(value) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def expected_run_id(record: RunRecord) -> str:
    """The run id derived here: sha256 of the record's canonical JSON, no ``notes`` key when
    they are None (#74's id rule) and no ``outcome_conditional`` key when it is False (#1336)."""
    data = asdict(record)
    if data["notes"] is None:
        del data["notes"]
    if data["outcome_conditional"] is False:
        del data["outcome_conditional"]
    return hashlib.sha256(canonical(data).encode("ascii")).hexdigest()


def make_record(i: int, **overrides) -> RunRecord:
    """The i-th synthetic run: its family, variant, params, metrics and status vary with i."""
    fields = {
        "hypothesis_id": f"E{100 + i % 4}",
        "family_id": FAMILIES[i % len(FAMILIES)],
        "variant": f"cell-{i}",
        "ticket": 1031,
        "git_sha": GIT_SHA,
        "data_builds": {"ledgers": f"{BUILD}@r{i % 2}"},
        "sources": ("JRA-VAN",) if i % 5 == 3 else ("netkeiba",),
        "fold_scheme": "quarters-split-0.5",
        "components": {"stat": "meeting-clustered"},
        "params": {"option_id": f"opt-{i % 3}", "cell": f"venue:v{i}", "n_tested": 7 + i},
        "metrics": (
            FoldMetric(
                fold="discovery",
                metric="return_per_100",
                value=80.0 + 1.5 * i,
                lo=70.0 + i,
                hi=95.0 + 2 * i,
                n=30 + i,
            ),
        ),
        "status": "failed" if i % 7 == 6 else "scored",
        "notes": {"why": f"note {i}"} if i % 4 == 1 else None,
    }
    fields.update(overrides)
    return RunRecord(**fields)


def batch_of(n: int, start: int = 0) -> list[RunRecord]:
    return [make_record(i) for i in range(start, start + n)]


def open_registry(tmp_path: Path, name: str) -> Registry:
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    return Registry(folder / "japan.jsonl", holdout_log=folder / "holdout_log.jsonl")


def seed(registry: Registry, n_runs: int) -> None:
    """A freeze and ``n_runs`` runs of another family, appended one at a time."""
    if n_runs == 0:
        return
    registry.freeze_family(FAMILIES[0], {"columns": ["venue"], "min_races": 30})
    for i in range(n_runs - 1):
        registry.append(make_record(1000 + i, family_id=BASE_FAMILY))


def line_count(path: Path) -> int:
    return path.read_bytes().count(b"\n") if path.exists() else 0


def file_bytes(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


# --------------------------------------------------------------------------- the same chain


@pytest.mark.parametrize(
    ("n_base", "n_batch"),
    [(0, 1), (0, 7), (4, 1), (4, 23), (3, 0)],
    ids=["empty-file-one", "empty-file-seven", "seeded-one", "seeded-23", "seeded-empty-batch"],
)
def test_a_batch_writes_the_chain_one_by_one_appends_write(tmp_path, still_clock, n_base, n_batch):
    sequential, batched = open_registry(tmp_path, "sequential"), open_registry(tmp_path, "batched")
    for registry in (sequential, batched):
        seed(registry, n_base)
    assert file_bytes(sequential.path) == file_bytes(batched.path)
    before = line_count(batched.path)
    records = batch_of(n_batch, start=n_base)

    one_by_one = [sequential.append(r) for r in records]
    ids = batched.append_many(records)

    assert list(ids) == one_by_one == [expected_run_id(r) for r in records]
    assert batched.path.read_bytes() == sequential.path.read_bytes()
    assert line_count(batched.path) == before + n_batch
    batched.verify()
    assert batched.records() == sequential.records()
    assert batched.records()[len(batched.records()) - n_batch :] == records
    for family in (*FAMILIES, BASE_FAMILY):
        assert batched.family_size(family) == sequential.family_size(family), family


def test_a_batch_on_the_real_clock_verifies_and_reads_back(tmp_path):
    registry = open_registry(tmp_path, "clock")
    seed(registry, 6)
    records = batch_of(12, start=50)

    ids = registry.append_many(records)

    registry.verify()
    assert list(ids) == [expected_run_id(r) for r in records]
    assert registry.records()[-12:] == records
    assert len(set(ids)) == 12
    # a later single append still links to the batch's last line
    registry.append(make_record(99))
    registry.verify()


# --------------------------------------------------------------------------- one read


@pytest.mark.parametrize("n_batch", [2, 40])
def test_a_batch_reads_and_verifies_the_existing_chain_once(tmp_path, monkeypatch, n_batch):
    registry = open_registry(tmp_path, "once")
    seed(registry, 30)
    existing = line_count(registry.path)
    assert existing == 30

    calls = {"parse": 0, "open_line": 0}
    real_parse, real_open_line = registry_module._parse, registry_module._open_line

    def counting_parse(data):
        calls["parse"] += 1
        return real_parse(data)

    def counting_open_line(raw, number):
        calls["open_line"] += 1
        return real_open_line(raw, number)

    monkeypatch.setattr(registry_module, "_parse", counting_parse)
    monkeypatch.setattr(registry_module, "_open_line", counting_open_line)

    # premise: the counters see a single append verify every existing line
    registry.append(make_record(500))
    assert calls["parse"] >= 1 and calls["open_line"] >= existing
    calls.update(parse=0, open_line=0)
    existing += 1

    registry.append_many(batch_of(n_batch, start=600))

    assert calls["parse"] <= 1, calls
    assert calls["open_line"] <= existing + n_batch, (calls, existing, n_batch)
    registry.verify()
    assert line_count(registry.path) == existing + n_batch


# --------------------------------------------------------------------------- all or nothing


def _bad(case: str, batch: list[RunRecord], held: RunRecord):
    if case == "hypothesis-id":
        return replace(batch[0], variant="bad-hypothesis", hypothesis_id="X1")
    if case == "status":
        return replace(batch[0], variant="bad-status", status="maybe")
    if case == "blank-family":
        return replace(batch[0], variant="blank-family", family_id=" ")
    if case == "readme-family":
        return replace(batch[0], variant="readme-family", family_id="README")
    if case == "already-in-registry":
        return held
    if case == "twice-in-batch":
        return batch[2]
    if case == "family-file-taken":  # the summary file of BASE_FAMILY, already in the file
        return replace(batch[0], variant="taken", family_id=BASE_FAMILY.lower())
    if case == "family-file-taken-in-batch":  # "f-alpha" shares F-alpha's file, in the batch
        return replace(batch[0], variant="taken-in-batch", family_id=FAMILIES[0].lower())
    if case == "unknown-holdout-open":
        return replace(batch[0], variant="holdout", holdout_open="ab" * 32)
    if case == "not-a-record":
        return asdict(batch[0])
    raise AssertionError(case)


CASES = [
    "hypothesis-id",
    "status",
    "blank-family",
    "readme-family",
    "already-in-registry",
    "twice-in-batch",
    "family-file-taken",
    "family-file-taken-in-batch",
    "unknown-holdout-open",
    "not-a-record",
]


@pytest.mark.parametrize("position", ["first", "middle", "last"])
@pytest.mark.parametrize("case", CASES)
def test_a_batch_with_a_refused_record_writes_nothing(tmp_path, case, position):
    batch = batch_of(9, start=200)
    sequential, batched = open_registry(tmp_path, "sequential"), open_registry(tmp_path, "batched")
    for registry in (sequential, batched):
        seed(registry, 5)
    held = batched.records(BASE_FAMILY)[0]
    bad = _bad(case, batch, held)
    at = {"first": 0, "middle": 4, "last": len(batch)}[position]
    records = [*batch[:at], bad, *batch[at:]]
    expected = (TypeError, RecordRefused) if case == "not-a-record" else RecordRefused

    # premise: appended one at a time, some record of this batch is refused
    with pytest.raises(expected):
        for record in records:
            sequential.append(record)

    before = batched.path.read_bytes()
    with pytest.raises(expected):
        batched.append_many(records)
    assert batched.path.read_bytes() == before
    batched.verify()
    assert len(batched.records()) == 4


def test_a_batch_on_a_tampered_file_is_refused_and_writes_nothing(tmp_path):
    registry = open_registry(tmp_path, "tampered")
    seed(registry, 6)
    data = registry.path.read_bytes()
    second = data.index(b"\n") + 1
    pos = data.index(b'"variant":"', second) + len('"variant":"')
    tampered = data[:pos] + bytes([data[pos] ^ 0x01]) + data[pos + 1 :]
    registry.path.write_bytes(tampered)

    with pytest.raises(RegistryTampered):
        registry.append_many(batch_of(3, start=300))
    assert registry.path.read_bytes() == tampered
