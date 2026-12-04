"""Ticket #1023: a plan family's settled tickets as its private bet ledger, `research/plans_run.py`.

Contract pinned here:

- ``plans_run.run_study(..., ledger=None)``: given ``ledger``, a callable, run_study hands it the
  settled tickets as DataFrame(s) holding ``bet_ledger.LEDGER_COLUMNS``, one row per ticket (it
  may be called more than once; the ledger is the concatenation). Its rows, its report's figures
  and its records are the same as without ``ledger``.
- ``horsetrack japan plans-run ledger --family <family_id>`` recomputes the frozen family's bets
  on ``run_history``'s inputs (the same local store #816's ``run`` reads) and writes the ledger
  with ``bet_ledger.write_ledger`` at its default path,
  ``$HORSETRACK_DATA_DIR/reports/ledgers/<family_id>-<spec_hash[:12]>.parquet``, the spec hash
  that of ``family_spec()``. It appends no registry record (the registry's files are unchanged)
  and refuses (non-zero exit, no ledger, no record) an unfrozen or unknown family.
- A ledger row: family_id, option_id the family's leaderboard option id ``<family_id>/<variant>``
  (the record's variant, placebo twins included), race_id, race_date and meeting_id of the race,
  checkpoint the record's ``checkpoint_min``, pool the plan's pool code, combination the ticket's
  numbers, stake 100 yen, paid the race's dividend for that combination (the stake on a refund,
  else 0), placebo the record's.
- Per variant and checkpoint the ledger's totals are the record's: stake and paid sum to
  staked_yen and returned_yen, 100 x paid / stake is return_per_100 (the leaderboard row's
  too), its races n_bets, its meetings n_meetings, its rows n_tickets; a variant without a bet
  has no row.
- Neither frozen plan family's spec changes (their spec hashes are pinned below: v2's is the one
  frozen in the japan registry).

Inputs are ``plans_run_support``'s synthetic races written to disk by
``test_plans_run_inputs.write_history``; the expected totals of the plain variants are also that
module's first-principles reference ``P.RIGHT``. The holdout is never opened.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plans_run_support as P
import pytest
import test_plans_run_inputs as store  # #816's synthetic store: write_history, invoke
from day_cap_support import legacy_body, legacy_hash

from horsetrack.core.eval import holdout
from horsetrack.core.eval.registry import _spec_hash, default_registry
from horsetrack.countries.japan.betting.plans import PLAN_GRID
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

LEDGER = ["japan", "plans-run", "ledger", "--family", P.FAMILY]
UNKNOWN = ["japan", "plans-run", "ledger", "--family", "japan-plans-v9-unknown"]
V1_SPEC_HASH = "313e40a354cdb779a4643e68144c9c4cce1764fa081a7f0dc20fa9a566982f2e"
V2_SPEC_HASH = "1574d11c6532183a1c1a5a53822d45ed1991853ae6831c094888887e4cba9c62"
COLUMNS = (
    "family_id",
    "option_id",
    "race_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "pool",
    "combination",
    "stake",
    "paid",
    "placebo",
)
SCORED_IDS = {P.race_id(n): n for n in P.SCORED}


def plans_run():
    from horsetrack.countries.japan.research import plans_run as module

    return module


def bet_ledger():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import bet_ledger as module

    return module


class Forbidden(AssertionError):
    pass


def k_of(value) -> float | None:
    return None if value is None else float(value)


def record_key(record) -> tuple:
    p = record.params
    return (p["pool"], p["cover_n"], k_of(p["k"]), int(p["checkpoint_min"]), bool(p["placebo"]))


def metrics_of(record) -> dict[str, object]:
    return {m.metric: m for m in record.metrics}


def files_of(folder: Path) -> dict[str, bytes]:
    if not folder.exists():
        return {}
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def numbers(combination) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in re.findall(r"\d+", str(combination))))


@dataclass
class Ledgered:
    data: Path
    unfrozen: object
    unfrozen_files: dict
    unfrozen_records: list
    ran: object
    registry_before: dict
    ledger: object
    registry_after: dict
    unknown: object
    ledger_files: dict
    path: Path
    records: list
    board: list
    opened: list


@pytest.fixture(scope="module")
def ledgered(tmp_path_factory) -> Ledgered:
    root = tmp_path_factory.mktemp("plans-ledger").resolve()
    data = root / "data"
    data.mkdir()
    opened: list = []

    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the ledger reads development days only")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.DATA_VAR, str(data))
        mp.setattr(holdout.LockedHoldout, "open", no_open)
        store.write_history()
        ledgers = data / "reports" / "ledgers"
        unfrozen = store.invoke(LEDGER)
        unfrozen_files = files_of(ledgers)
        unfrozen_records = default_registry("japan").records(P.FAMILY)
        frozen = store.invoke(store.FREEZE)
        assert frozen.exit_code == 0, store.why(frozen)
        ran = store.invoke(store.RUN)
        assert ran.exit_code == 0, store.why(ran)
        registry_before = files_of(data / "registry")
        ledger = store.invoke(LEDGER)
        registry_after = files_of(data / "registry")
        unknown = store.invoke(UNKNOWN)
        registry = default_registry("japan")
        records = registry.records(P.FAMILY)
        board = [r for r in legacy_rows(registry) if r.family_id == P.FAMILY]
        ledger_files = files_of(ledgers)
        path = ledgers / f"{P.FAMILY}-{_spec_hash(plans_run().family_spec())[:12]}.parquet"
    return Ledgered(
        data,
        unfrozen,
        unfrozen_files,
        unfrozen_records,
        ran,
        registry_before,
        ledger,
        registry_after,
        unknown,
        ledger_files,
        path,
        records,
        board,
        opened,
    )


def check_totals(frame: pd.DataFrame, family: str, rows_by_variant: dict[str, dict]) -> int:
    """Per variant: the ledger's rows are the variant's bets with its totals; returns how many
    variants bet."""
    options = set(frame["option_id"].astype(str))
    expected_options = {f"{family}/{v}" for v in rows_by_variant}
    assert options <= expected_options, sorted(options - expected_options)[:5]
    measured = 0
    for variant, want in rows_by_variant.items():
        mine = frame.loc[frame["option_id"].astype(str) == f"{family}/{variant}"]
        if not want["n_bets"]:
            assert mine.empty, f"{variant} has no bet but {len(mine)} ledger rows"
            continue
        measured += 1
        staked, paid = float(mine["stake"].sum()), float(mine["paid"].sum())
        assert staked == pytest.approx(want["staked_yen"]), variant
        assert paid == pytest.approx(want["returned_yen"]), variant
        assert 100.0 * paid / staked == pytest.approx(want["return_per_100"]), variant
        assert mine["race_id"].nunique() == want["n_bets"], variant
        assert mine["meeting_id"].nunique() == want["n_meetings"], variant
        assert len(mine) == want["n_tickets"], variant
        assert set(mine["checkpoint"].astype(int)) == {int(want["checkpoint_min"])}, variant
        assert set(mine["placebo"].astype(bool)) == {bool(want["placebo"])}, variant
        assert set(mine["pool"].astype(str)) == {str(want["pool"])}, variant
    return measured


def check_tickets(frame: pd.DataFrame, family: str) -> None:
    """Each row is one ticket of a scored race at 100 yen, paid the race's dividend for it."""
    assert (frame["family_id"].astype(str) == family).all()
    assert set(frame["race_id"].astype(str)) <= set(SCORED_IDS), "an unscored race was bet"
    assert (frame["stake"].astype(float) == 100.0).all()
    for r in frame.to_dict("records"):
        name = SCORED_IDS[str(r["race_id"])]
        assert pd.Timestamp(r["race_date"]).date() == P.CARD[name][0]
        assert str(r["meeting_id"]) == P.meeting_id(name)
        dividend = sum(
            d
            for pool, text, d, refund in P.paid_rows(name)
            if pool == r["pool"] and numbers(text) == numbers(r["combination"]) and not refund
        )
        assert float(r["paid"]) == pytest.approx(dividend), r


def test_ledger_totals_equal_the_recorded_return_per_variant(ledgered):
    assert ledgered.ledger.exit_code == 0, store.why(ledgered.ledger)
    assert ledgered.opened == [], "LockedHoldout.open was called"
    assert ledgered.path.is_file(), sorted(ledgered.ledger_files)
    frame = bet_ledger().read_ledgers([ledgered.path])
    assert list(frame.columns) == list(COLUMNS)
    check_tickets(frame, P.FAMILY)

    records = ledgered.records
    assert len(records) == 2 * len(PLAN_GRID) * len(P.CHECKPOINTS)
    by_variant = {}
    for record in records:
        m = metrics_of(record)
        p = record.params
        scored = "return_per_100" in m
        by_variant[record.variant] = {
            "n_bets": m["return_per_100"].n if scored else 0,
            "staked_yen": m["staked_yen"].value if scored else 0.0,
            "returned_yen": m["returned_yen"].value if scored else 0.0,
            "return_per_100": m["return_per_100"].value if scored else None,
            "n_meetings": int(m["n_meetings"].value) if scored else 0,
            "n_tickets": int(m["n_tickets"].value) if scored else 0,
            "checkpoint_min": p["checkpoint_min"],
            "placebo": p["placebo"],
            "pool": p["pool"],
        }
    measured = check_totals(frame, P.FAMILY, by_variant)
    assert measured >= 0.9 * len(P.RIGHT), measured
    assert frame["placebo"].astype(bool).any(), "the placebo twins' bets are in the ledger"

    # the leaderboard's option ids, and their returns; the plain variants as the reference has them
    plain_rows = {r.option_id: r for r in ledgered.board if not r.descriptive}
    for record in records:
        option = f"{P.FAMILY}/{record.variant}"
        assert option in plain_rows, option
        mine = frame.loc[frame["option_id"].astype(str) == option]
        if mine.empty:
            assert plain_rows[option].return_per_100 is None, option
            continue
        got = 100.0 * float(mine["paid"].sum()) / float(mine["stake"].sum())
        assert got == pytest.approx(plain_rows[option].return_per_100), option
        pool, cover_n, k, ck, placebo = record_key(record)
        if placebo:
            continue
        n_bets, n_tickets, n_meetings, staked, returned = P.RIGHT[(pool, cover_n, k, ck)]
        assert (mine["race_id"].nunique(), len(mine), mine["meeting_id"].nunique()) == (
            n_bets,
            n_tickets,
            n_meetings,
        ), option
        assert float(mine["stake"].sum()) == pytest.approx(staked), option
        assert float(mine["paid"].sum()) == pytest.approx(returned), option


def test_the_ledger_command_appends_no_record_and_changes_no_frozen_spec(ledgered):
    assert ledgered.ledger.exit_code == 0, store.why(ledgered.ledger)
    assert ledgered.registry_before, "the run wrote no registry"
    assert ledgered.registry_after == ledgered.registry_before, "the ledger changed the registry"
    assert list(ledgered.ledger_files) == [ledgered.path.name], sorted(ledgered.ledger_files)
    assert ledgered.path.resolve().is_relative_to(ledgered.data)

    pr = plans_run()
    assert legacy_hash(pr.family_spec()) == V1_SPEC_HASH, "the frozen v1 spec changed"
    assert legacy_hash(pr.family_spec(**pr.V2)) == V2_SPEC_HASH, "the frozen v2 spec changed"
    assert ledgered.path.name == f"{P.FAMILY}-{_spec_hash(pr.family_spec())[:12]}.parquet"


def test_a_family_frozen_before_1162_runs_and_is_recomputed_under_its_own_spec(
    tmp_path, monkeypatch
):
    """#1162: v1 as frozen before (its body without research_day_cap_yen) still passes `plans-run
    run`'s frozen check, its records capped at 30,000 yen, and `ledger` accepts it too and writes
    its tickets under that spec's hash."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(P.DATA_VAR, str(data))

    def no_open(*args, **kwargs):
        raise Forbidden("LockedHoldout.open was called: the run reads development days only")

    monkeypatch.setattr(holdout.LockedHoldout, "open", no_open)
    store.write_history()
    body = legacy_body(plans_run().family_spec())
    assert _spec_hash(body) == V1_SPEC_HASH
    default_registry("japan").freeze_family(P.FAMILY, body)

    ran = store.invoke(store.RUN)
    assert ran.exit_code == 0, store.why(ran)
    records = default_registry("japan").records(P.FAMILY)
    assert len(records) == 2 * len(PLAN_GRID) * len(P.CHECKPOINTS)
    assert {r.params["day_cap"] for r in records} == {30_000}
    out = store.invoke(LEDGER)
    assert out.exit_code == 0, store.why(out)
    ledgers = files_of(data / "reports" / "ledgers")
    assert list(ledgers) == [f"{P.FAMILY}-{V1_SPEC_HASH[:12]}.parquet"]


def test_the_ledger_command_refuses_an_unfrozen_or_unknown_family(ledgered):
    assert ledgered.unfrozen.exit_code != 0, "the ledger went ahead before the family was frozen"
    assert ledgered.unfrozen_files == {}, "a ledger was written before the freeze"
    assert ledgered.unfrozen_records == [], "a record was appended before the freeze"
    assert ledgered.unknown.exit_code != 0, "an unknown family was accepted"
    # the same command once frozen runs: the refusal was the freeze
    assert ledgered.ledger.exit_code == 0, store.why(ledgered.ledger)


def test_run_study_hands_its_settled_tickets_to_a_ledger_and_records_the_same(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    pr = plans_run()
    runs = {}
    handed: list[pd.DataFrame] = []
    for name, extra in (("plain", {}), ("ledgered", {"ledger": handed.append})):
        registry = P.temp_registry(tmp_path / name)
        registry.freeze_family(pr.FAMILY, pr.family_spec())
        result = pr.run_study(
            races=P.study_races(),
            oof_p=P.oof_frame(),
            nowcast_for=P.fold_nowcasts().nowcast_for,
            ordering_for=P.ordering_folds().for_date,
            registry=registry,
            out_dir=tmp_path / "data" / "reports" / name,
            seed=P.SEED,
            n_boot=P.N_BOOT,
            **extra,
        )
        records = sorted(
            (r.variant, repr(r.params), repr(r.metrics), r.status) for r in registry.records()
        )
        runs[name] = (result, records)

    plain, ledgered = runs["plain"], runs["ledgered"]
    assert ledgered[0].rows == plain[0].rows, "a ledger changed the result rows"
    assert ledgered[1] == plain[1], "a ledger changed the records"
    assert handed, "run_study handed no ticket to the ledger"
    frame = pd.concat(handed, ignore_index=True)
    assert set(COLUMNS) <= set(frame.columns), sorted(set(COLUMNS) - set(frame.columns))
    check_tickets(frame, pr.FAMILY)
    rows = {row["variant"]: row for row in plain[0].rows}
    assert check_totals(frame, pr.FAMILY, rows) >= 0.9 * len(P.RIGHT)

    # the handed tickets are a ledger as bet_ledger writes it
    path = bet_ledger().write_ledger(
        frame, family_id=pr.FAMILY, spec_hash=_spec_hash(pr.family_spec())
    )
    back = bet_ledger().read_ledgers([path])
    assert len(back) == len(frame)
    assert float(back["paid"].sum()) == pytest.approx(float(frame["paid"].sum()))
