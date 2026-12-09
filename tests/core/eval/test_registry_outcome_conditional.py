"""Ticket #1336: a run whose existence depends on a licensed outcome stays out of the committed
registry summary.

Contract pinned here (the coder implements what these tests call):

- ``RunRecord`` gets a last field ``outcome_conditional: bool = False``. An unmarked record's line
  holds no ``outcome_conditional`` key, so its line and run id are those it had before #1336, and
  it reads back unmarked. A marked record round-trips through the registry with its mark.
  ``Registry.append`` refuses a mark that is not a bool (``RecordRefused``, nothing written).
- ``registry.is_outcome_conditional(record) -> bool``: True for a marked record and for the one
  listed legacy case, a ``japan-gbm-challenger-v1`` record whose params carry a ``leaderboard``
  block (#1306's money row, appended unmarked; the registry is append-only). The v1 member
  records (no block) are not conditional, and a later version is conditional only by its mark.
- ``write_summary`` leaves outcome-conditional records out entirely: every file it writes is
  byte-identical with or without them, and a family made only of them gets no file and no index
  line. It reads ``records()`` only, so a records-only view (``studies.ability._Families``,
  ``research.pool_depth._Records``) gets the same withholding.

Every record is synthetic. Expected values are written out here, or built by hand from the
record's fields (the pre-#1336 line), never by the code under test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from horsetrack.core.eval import registry as registry_module
from horsetrack.core.eval.registry import (
    FoldMetric,
    RecordRefused,
    Registry,
    RunRecord,
    write_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_COUNTRIES = REPO_ROOT / "src" / "horsetrack" / "countries"
GIT_SHA = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c"
BUILD_HASH = hashlib.sha256(b"synthetic build").hexdigest()

V1 = "japan-gbm-challenger-v1"
V2 = "japan-gbm-challenger-v2"
PUBLIC_FAMILY = "japan-public-rule-v1"
LICENSED = ("jravan", "jrdb", "teamnave")  # the sources #1306's real run recorded
FOLDS = 'quarters:{"embargo_days": 7, "quarters": ["2021Q1", "2021Q2"]}'
CHALLENGER_COMPONENTS = {
    "model": "gbm_softmax",
    "anchor": "japan-win-return-v3:condlogit_from_2003",
}
MONEY_BLOCK = {
    "kind": "model",
    "pool": "WIN",
    "rule": "flat ¥100 Win when p x O >= 1 at board_at_d, p from leaves15",
    "selection": "decision_time",
    "payout_rate": 0.8,
    "ci_level": 0.95,
    "n_unit": "bets",
}
# The fields a record's line held before #1336, in the order the dataclass declared them.
PRE_1336_FIELDS = (
    "hypothesis_id",
    "family_id",
    "variant",
    "ticket",
    "git_sha",
    "data_builds",
    "sources",
    "fold_scheme",
    "components",
    "params",
    "metrics",
    "status",
    "holdout_open",
    "owner_signoff",
    "notes",
)


# --------------------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No test reads the real data directory or changes a real holdout log."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "guard-data"))

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in REAL_COUNTRIES.glob("*/holdout_log.jsonl")}

    before = snapshot()
    yield
    assert snapshot() == before, "a test wrote to a real holdout_log.jsonl"


def fold(name: str, metric: str, value: float, lo=None, hi=None, n: int = 0) -> FoldMetric:
    return FoldMetric(fold=name, metric=metric, value=value, lo=lo, hi=hi, n=n)


def dev(metric: str, value: float, lo=None, hi=None, n: int = 0) -> FoldMetric:
    return fold("development", metric, value, lo, hi, n)


def make_record(**overrides) -> RunRecord:
    """A public run of an ordinary family."""
    fields = {
        "hypothesis_id": "E900",
        "family_id": PUBLIC_FAMILY,
        "variant": "fav-T2",
        "ticket": 900,
        "git_sha": GIT_SHA,
        "data_builds": {"results": BUILD_HASH},
        "sources": ("netkeiba",),
        "fold_scheme": "walk-forward-6",
        "components": {"model": "logit-1.0"},
        "params": {"minutes": 2},
        "metrics": (dev("return_per_100", 82.4, 78.1, 86.7, 4210),),
        "status": "scored",
    }
    fields.update(overrides)
    return RunRecord(**fields)


def member(variant: str = "leaves15:BET", *, family: str = V1, sources=LICENSED, **overrides):
    """A challenger member x decision record, shaped as ``gbm_challenger.member_record`` makes it
    (no leaderboard block)."""
    name, decision = variant.split(":")
    fields = {
        "hypothesis_id": "E1306",
        "family_id": family,
        "variant": variant,
        "ticket": 1306,
        "git_sha": GIT_SHA,
        "data_builds": {"store_market": "market/BET/2019-2021@synthetic"},
        "sources": tuple(sources),
        "fold_scheme": FOLDS,
        "components": dict(CHALLENGER_COMPONENTS),
        "params": {
            "member": name,
            "config": "leaves15",
            "native_nan": name.endswith("_native_nan"),
            "decision": decision,
            "rounds_grid": [0, 4, 12],
        },
        "metrics": (dev("ll_gain_vs_anchor", 0.0123, 0.0042, 0.0204, 3120),),
        "status": "scored",
        "notes": {"quarters": '["2021Q1", "2021Q2"]'},
    }
    fields.update(overrides)
    return RunRecord(**fields)


def money(name: str = "leaves15", *, family: str = V1, sources=LICENSED, **overrides) -> RunRecord:
    """A challenger money record, shaped as ``gbm_challenger.money_record`` made #1306's: the
    chosen member named in its variant and params, #1294's leaderboard block."""
    fields = {
        "hypothesis_id": "E1306",
        "family_id": family,
        "variant": f"{name}:BET:board_at_d:p_x_odds_ge_1",
        "ticket": 1306,
        "git_sha": GIT_SHA,
        "data_builds": {"store_market": "market/BET/2019-2021@synthetic"},
        "sources": tuple(sources),
        "fold_scheme": FOLDS,
        "components": dict(CHALLENGER_COMPONENTS),
        "params": {
            "member": name,
            "decision": "BET",
            "price": "board_at_d",
            "rule": "p_x_odds_ge_1",
            "leaderboard": dict(MONEY_BLOCK),
        },
        "metrics": (
            dev("return_per_100", 104.37, 98.21, 110.9, 2210),
            dev("n_meetings", 312.0, None, None, 312),
            fold("2021Q1", "return_per_100", 101.5, 92.0, 111.0, 1090),
        ),
        "status": "scored",
        "notes": {"quarters": '["2021Q1", "2021Q2"]', "n_bets": "2210"},
    }
    fields.update(overrides)
    return RunRecord(**fields)


def open_registry(root: Path) -> Registry:
    root.mkdir(parents=True, exist_ok=True)
    return Registry(root / "registry.jsonl", holdout_log=root / "holdout_log.jsonl")


def filled(root: Path, records: list[RunRecord]) -> Registry:
    reg = open_registry(root)
    for record in records:
        reg.append(record)
    return reg


def is_conditional(record: RunRecord) -> bool:
    return registry_module.is_outcome_conditional(record)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def line_before_1336(record: RunRecord) -> dict:
    """The record's line data as the registry wrote it before #1336, built by hand from the
    record's fields: ``notes`` left out when None, no other optional key."""
    data = {}
    for name in PRE_1336_FIELDS:
        value = getattr(record, name)
        if name == "sources":
            value = list(value)
        elif name == "metrics":
            value = [
                {
                    "fold": m.fold,
                    "metric": m.metric,
                    "value": m.value,
                    "lo": m.lo,
                    "hi": m.hi,
                    "n": m.n,
                }
                for m in value
            ]
        elif name == "notes" and value is None:
            continue
        data[name] = value
    return data


class RecordsOnly:
    """A records-only view of a registry, as the study helpers hand ``write_summary``."""

    def __init__(self, records: list[RunRecord]) -> None:
        self._records = list(records)

    def records(self, family_id: str | None = None) -> list[RunRecord]:
        return [r for r in self._records if family_id is None or r.family_id == family_id]


def summary_dir_in(tmp_path: Path, name: str) -> Path:
    out = tmp_path / "docs" / "experiments" / "registry" / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def written(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


# --------------------------------------------------------------------------- the mark


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: make_record(), id="an ordinary record"),
        pytest.param(lambda: money(), id="the v1 money record, unmarked as #1306 appended it"),
        pytest.param(lambda: make_record(notes=None, status="failed", metrics=()), id="no notes"),
    ],
)
def test_an_unmarked_record_keeps_the_line_and_id_it_had_before_the_mark(tmp_path, build):
    record = build()
    reg = open_registry(tmp_path / "reg")
    run_id = reg.append(record)

    data = line_before_1336(record)
    assert run_id == hashlib.sha256(canonical(data).encode("ascii")).hexdigest()
    (line,) = reg.path.read_bytes().splitlines()
    entry = json.loads(line)
    assert entry["run_id"] == run_id
    assert "outcome_conditional" not in entry["record"]
    assert entry["record"] == data

    (back,) = Registry(reg.path, holdout_log=reg.holdout_log).records()
    assert back == record
    assert back.outcome_conditional is False


def test_a_marked_record_round_trips_with_its_mark(tmp_path):
    reg = open_registry(tmp_path / "reg")
    plain = make_record(variant="chosen-after-scoring")
    marked = make_record(variant="chosen-after-scoring", outcome_conditional=True)
    assert plain.outcome_conditional is False
    marked_id = reg.append(marked)
    plain_id = reg.append(plain)  # the unmarked twin is another run, not a duplicate
    assert marked_id != plain_id

    fresh = Registry(reg.path, holdout_log=reg.holdout_log)
    fresh.verify()
    assert fresh.records() == [marked, plain]
    assert [r.outcome_conditional for r in fresh.records()] == [True, False]


@pytest.mark.parametrize("value", [1, 0, "true", "False", None, 1.0])
def test_a_mark_that_is_not_a_bool_is_refused(tmp_path, value):
    reg = open_registry(tmp_path / "reg")
    with pytest.raises(RecordRefused):
        reg.append(make_record(outcome_conditional=value))
    assert reg.records() == []
    assert not reg.path.exists() or reg.path.read_bytes() == b""


CONDITIONAL_CASES = [
    ("an ordinary public record", lambda: make_record(), False),
    (
        "an ordinary record with a leaderboard block",
        lambda: make_record(params={"leaderboard": dict(MONEY_BLOCK)}),
        False,
    ),
    ("an ordinary record, marked", lambda: make_record(outcome_conditional=True), True),
    (
        "an ordinary record, explicitly unmarked",
        lambda: make_record(outcome_conditional=False),
        False,
    ),
    ("#1306's v1 money record, unmarked as appended", lambda: money(), True),
    ("the v1 money record on public sources", lambda: money(sources=("netkeiba",)), True),
    ("the v1 money record naming another member", lambda: money("leaves7_native_nan"), True),
    ("a failed v1 record with a block", lambda: money(status="failed", metrics=()), True),
    ("a v1 member record", lambda: member(), False),
    ("a failed v1 member record", lambda: member(status="failed", metrics=()), False),
    ("a v1 member record, marked", lambda: member(outcome_conditional=True), True),
    ("a later version's money-shaped record, unmarked", lambda: money(family=V2), False),
    (
        "a later version's money record, marked",
        lambda: money(family=V2, outcome_conditional=True),
        True,
    ),
    ("a family id that only starts with v1's", lambda: money(family=V1 + "0"), False),
]


@pytest.mark.parametrize(
    ("build", "expected"),
    [pytest.param(build, expected, id=label) for label, build, expected in CONDITIONAL_CASES],
)
def test_is_outcome_conditional(tmp_path, build, expected):
    record = build()
    assert is_conditional(record) is expected
    reg = open_registry(tmp_path / "reg")
    reg.append(record)
    (back,) = reg.records()
    assert back == record
    assert is_conditional(back) is expected


# --------------------------------------------------------------------------- the summary


def base_records() -> list[RunRecord]:
    """A public family (a scored and a failed run), #1306's two member records (licensed, one
    failed) and a licensed family of its own."""
    return [
        make_record(variant="fav-T2"),
        member("leaves15:BET"),
        make_record(variant="fav-T10", params={"minutes": 10}, status="failed", metrics=()),
        member("leaves15_native_nan:BET", status="failed", metrics=()),
        make_record(
            family_id="japan-licensed-study-v1",
            variant="jrdb-form",
            sources=LICENSED,
            metrics=(dev("log_loss", 0.2871, 0.2850, 0.2893, 51000),),
        ),
    ]


BASES = {
    "public and licensed families": base_records,
    "an empty registry": lambda: [],
}

CONDITIONAL_SETS = {
    "the v1 money record as #1306 appended it (unmarked, licensed)": lambda: [money()],
    "the v1 money record on public sources": lambda: [money(sources=("netkeiba",))],
    "a marked public run in a public family": lambda: [
        make_record(
            variant="kept-only-if-it-won",
            params={"minutes": 5},
            outcome_conditional=True,
            metrics=(dev("return_per_100", 97.1, 90.2, 104.0, 1800),),
        )
    ],
    "a marked licensed money record of a later challenger version": lambda: [
        money(family=V2, outcome_conditional=True)
    ],
    "a family made only of marked runs": lambda: [
        make_record(
            family_id="japan-conditional-only-v1",
            variant="only-if-it-won",
            outcome_conditional=True,
        ),
        make_record(
            family_id="japan-conditional-only-v1",
            variant="also-only-if-it-won",
            status="failed",
            metrics=(),
            outcome_conditional=True,
        ),
    ],
}


@pytest.mark.parametrize("base", list(BASES))
@pytest.mark.parametrize("label", list(CONDITIONAL_SETS))
def test_the_summary_is_byte_identical_with_or_without_conditional_records(tmp_path, base, label):
    plain = BASES[base]()
    conditional = CONDITIONAL_SETS[label]()
    without = filled(tmp_path / "without", plain)
    held = filled(tmp_path / "with", plain[:2] + conditional + plain[2:])
    assert len(held.records()) == len(plain) + len(conditional)  # nothing dropped from the record

    out_without = summary_dir_in(tmp_path, "without")
    out_with = summary_dir_in(tmp_path, "with")
    out_view = summary_dir_in(tmp_path, "view")
    write_summary(without, out_without)
    write_summary(held, out_with)
    write_summary(RecordsOnly(held.records()), out_view)  # how the study helpers call it

    expected = written(out_without)
    assert "README.md" in expected
    assert written(out_with) == expected
    assert written(out_view) == expected

    files = written(out_with)
    text = "\n".join(data.decode("utf-8") for data in files.values())
    for record in conditional:
        assert record.variant not in text
    readme = files["README.md"].decode("utf-8")
    for family in {r.family_id for r in conditional} - {r.family_id for r in plain}:
        assert f"{family}.md" not in files
        assert family not in readme
