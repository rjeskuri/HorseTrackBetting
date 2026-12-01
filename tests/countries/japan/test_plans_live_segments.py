"""Ticket #1033, review round 1: a segment plan family's rows keep their segment, on the leaderboard
(`research/leaderboard_backfill.py`) and on /best (`board/plans_live.py`).

`japan-plans-seg-debut-maiden-v1` (`research.plans_run.SEGMENTS["debut_maiden"]`) is scored on
the debut and maiden races only, from the segment stack's p. Its family id starts with
`japan-plans-`, so the plan adapter and /best both read it. Contract pinned here:

- `leaderboard_backfill.legacy_rows(registry)`: every row of a segment plan family states its race
  type. Its `segment` is not "all" and names the segment ("debut_maiden"), so the run must carry the
  segment to its records (for example params["segment"]). The format of the label is the coder's
  choice. Rows of a plan family without a segment (v1, v2) keep segment "all". The segment family
  loses no row: it has as many rows as v2 run on the same grid.
- `plans_live.race_plan(race, rows=..., ...)`: a segment family's row is a candidate only for a
  race whose `research.race_types.segment_labels` (its card's race_class and surface, the board)
  match the segment, here debut_maiden "yes" (a DEBUT or MAIDEN race). Every other race never
  gets it, however it ranks: a C1, graded or open race, or one whose class is not known. Such a race
  takes the best all-race row, or has no plan when only segment rows are eligible. A debut or
  maiden race takes the segment row when it ranks first and buys on the board.

The segment rows come from the real path: `plans_run.run_study` for the segment family and for v2
on `plans_run_support`'s synthetic races and stacks (the same world as
research/test_ensemble_segments.py), then `legacy_rows`. Whatever label the coder gives the rows
reaches `race_plan` unchanged. For /best those rows get a shrunk return and counts above the
thresholds (`dataclasses.replace`); the build would set these. The race, board, live fits and
member inputs are `best_bets_fakes`' (as test_plans_live.py). The pointer has the all-race
"ensemble" entry and a "debut_maiden" segment entry with the same steered fit, so p, and with it
the expected tickets worked out by hand, is the same whichever entry a race reads. Every value is
made up (D21).
"""

from __future__ import annotations

import dataclasses
import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.leaderboard import LeaderboardRow
from horsetrack.core.eval.registry import RunRecord
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.models.v0.loader import EnsembleEntry
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

# isort: split
import best_bets_fakes as fx
import ensemble_live_fakes as elf
from decision_fakes import shipped_primary_min
from shadow_fakes import FakeWin

UTC = timezone.utc
RESEARCH_TESTS = Path(__file__).resolve().parent / "research"  # plans_run_support's folder
SEG_PLANS = "japan-plans-seg-debut-maiden-v1"
SEG_STACK = "stack_seg_debut_maiden_v1"
V2_PLANS = "japan-plans-v2"
NAME = "debut_maiden"
SEGMENT = (("debut_maiden", "yes"),)


class _Module:
    """`plans_live`, imported at first use."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("horsetrack.countries.japan.board.plans_live"), name)


pl = _Module()


def plans_run():
    from horsetrack.countries.japan.research import plans_run as module

    return module


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


# =========================================================================== the plan runs
#
# plans_run_support's races with their card's class, as in research/test_ensemble_segments.py:
# A1, B1 and B2 are maiden or debut races, A2 and C1 class races. The segment stack's p is the
# reference's decoy numbers. The all-race v2 stack's p is the reference's stack numbers.

SEG_CLASS = {
    "A1": "MAIDEN",
    "A2": "C1",
    "B1": "DEBUT",
    "B2": "MAIDEN",
    "C1": "G3",
    "PRE": "MAIDEN",
    "NOORD": "DEBUT",
    "NOFIT": "MAIDEN",
    "HELD": "MAIDEN",
}
NO_SEG_P = frozenset({("B2", 11)})


def plan_races(P) -> list:
    order = ("PRE", "A1", "HELD", "A2", "NOORD", "B1", "B2", "NOFIT", "C1")
    return [dataclasses.replace(P.make_race(n), race_class=SEG_CLASS[n]) for n in order]


def plan_oof(P, against: str) -> pd.DataFrame:
    rows = []
    for name in P.CARD:
        for row in P.oof_rows(name):
            stem, ck = row["member"].rsplit("-t", 1)
            ck = int(ck)
            if stem == P.STACK:  # the reference's stack numbers: the all-race stack
                rows.append({**row, "member": f"{against}-t{ck}"})
            elif name != "C1" and (name, ck) not in NO_SEG_P:  # the decoy numbers
                rows.append({**row, "member": f"{SEG_STACK}-t{ck}"})
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = pd.to_datetime(frame["member_train_end"]).astype("datetime64[ns]")
    return frame


@dataclasses.dataclass(frozen=True)
class Board:
    rows: list[LeaderboardRow]  # legacy_rows of the registry holding both runs
    records: dict[str, list[RunRecord]]  # family -> its records


@pytest.fixture(scope="module")
def board(tmp_path_factory) -> Board:
    """The segment family and v2, each frozen and run on the same races, then backfilled."""
    root = tmp_path_factory.mktemp("plans-seg-rows").resolve()

    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the plan runs never open it")

    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(RESEARCH_TESTS))
        P = importlib.import_module("plans_run_support")
        mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
        mp.setattr(holdout_module.LockedHoldout, "open", never)
        pr = plans_run()
        seg = pr.SEGMENTS[NAME]
        assert seg["family_id"] == SEG_PLANS and seg["stack"] == SEG_STACK
        assert pr.V2["family_id"] == V2_PLANS
        oof = plan_oof(P, seg["against"])
        assert seg["against"] == pr.V2["stack"], "premise: v2 reads the stack the family pairs with"
        registry = P.temp_registry(root / "reg")
        for names in (seg, pr.V2):
            registry.freeze_family(names["family_id"], pr.family_spec(**names))
            pr.run_study(
                races=plan_races(P),
                oof_p=oof,
                nowcast_for=P.fold_nowcasts().nowcast_for,
                ordering_for=P.ordering_folds().for_date,
                registry=registry,
                out_dir=root / "data" / "reports" / names["family_id"],
                seed=P.SEED,
                n_boot=P.N_BOOT,
                **names,
            )
        rows = legacy_rows(registry)
        records = {f: registry.records(f) for f in (SEG_PLANS, V2_PLANS)}
    return Board(rows, records)


# =========================================================================== the leaderboard


def test_segment_plan_rows_carry_their_segment_on_the_leaderboard(board):
    """Every leaderboard row of japan-plans-seg-debut-maiden-v1 (rule, placebo comparator and
    descriptive pairing rows alike) states the debut and maiden segment, never "all". The v2 rows
    from the same registry keep "all". The segment family has as many rows as v2 on the same grid,
    and each of its records is on the board."""
    seg = [r for r in board.rows if r.family_id == SEG_PLANS]
    v2 = [r for r in board.rows if r.family_id == V2_PLANS]
    assert board.records[SEG_PLANS] and board.records[V2_PLANS], "premise: both families ran"
    assert v2, "premise: v2's records give rows"
    assert len(seg) == len(v2), (len(seg), len(v2))
    kinds = {(r.kind, r.descriptive) for r in seg}
    assert {("rule", False), ("comparator", False)} <= kinds, kinds
    assert any(r.descriptive for r in seg), "premise: the cover pairings give descriptive rows"
    wrong = sorted({r.segment for r in seg if r.segment == "all" or NAME not in r.segment})
    assert not wrong, f"segment rows labelled {wrong}, not the {NAME} segment"
    assert {r.segment for r in v2} == {"all"}, "a plan family without a segment is 'all'"
    for record in board.records[SEG_PLANS]:
        option = f"{SEG_PLANS}/{record.variant}"
        assert any(r.option_id.startswith(option) for r in seg), f"{option} has no row"


# =========================================================================== /best

POST = datetime(2025, 11, 29, 3, 25, tzinfo=UTC)
RACE_ID = "jra:2025-11-29:NAK:07"
WIN = {1: 3.2, 2: 4.5, 3: 6.0, 4: 8.5, 5: 11.0, 6: 15.0, 7: 22.0, 8: 30.0, 9: 45.0, 10: 80.0}
BRACKETS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 7, 9: 8, 10: 8}
NAMES = {h: f"Synthetic Runner {chr(64 + h)}" for h in WIN}
_Q = fx.normalised_inverse(WIN)
QUIN = {c: round(max(1.0, 0.775 / v), 1) for c, v in fx.harville_pairs(_Q).items()}
BRACKET = {c: round(max(1.0, 0.775 / v), 1) for c, v in fx.bracket_pairs(_Q, BRACKETS).items()}
STRONG = {9: 1.3}  # horse 9 at ~3.5 x its crowd chance (test_plans_live.py's "strong")

# the race's card class: (whether it is in the debut and maiden segment)
CLASSES = {
    "a maiden race": ("MAIDEN", True),
    "a debut race": ("DEBUT", True),
    "a class 1 race": ("C1", False),
    "a graded race": ("G1", False),
    "an open race": ("OP", False),
    "a race whose class is not known": (None, False),
}
ALL_TOP = ("WIN", None, 2.0)  # the all-race leaderboard's top row
SEG_TOP = ("QUINELLA", None, 1.25)  # the segment row, ranked above every all-race row


def race_board() -> RaceBoard:
    at = POST - timedelta(minutes=12)
    return RaceBoard(
        race_id=RACE_ID,
        post_utc=POST,
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(WIN),
        place={},
        wide={},
        totals={},
        scratched=frozenset(),
        quinella=dict(QUIN),
        bracket=dict(BRACKET),
    )


def card(race_class: str | None) -> pf.RaceInput:
    return pf.RaceInput(
        race_id=RACE_ID,
        race_date=POST.date(),
        meeting_id=RACE_ID.rsplit(":", 1)[0],
        race_class=race_class,
        surface="turf",
        boards={},
        final=None,
        paid=pd.DataFrame(columns=["race_id", "pool", "combination", "dividend", "is_refund"]),
        brackets=dict(BRACKETS),
    )


def models() -> ShadowModels:
    segment = EnsembleEntry(
        members=tuple(elf.MEMBERS),
        provisional=True,
        fit=fx.steered_fit("steered-seg-1033"),
        segment=SEGMENT,
    )
    return ShadowModels(
        win=FakeWin(),
        ordering=fx.HARVILLE,
        nowcast=fx.make_nowcast(),
        ids={"win": "win-a1", "ordering": fx.HARVILLE.fit_id, "nowcast": fx.FIT_ID},
        ensemble=fx.ensemble_entry(),
        ensemble_segments={NAME: segment},
    )


def at(checkpoint: int | str) -> datetime:
    if checkpoint == 11:
        return POST - timedelta(minutes=15)
    if checkpoint == 6:
        return POST - timedelta(minutes=4)
    return POST - timedelta(minutes=shipped_primary_min()) + timedelta(seconds=30)


def by_hand(pool: str, cover_n, k, checkpoint: int) -> set:
    p = fx.reference_p(fx.steered_inputs(WIN, checkpoint, STRONG), fx.steered_fit(), WIN)
    return fx.ref_tickets(
        pool, cover_n, k, p, win=WIN, quinella=QUIN, bracket=BRACKET, brackets=BRACKETS
    )


def all_race_rows(checkpoint: int) -> list[LeaderboardRow]:
    """WIN k2 > Quinella k1.25 > WIN k1.1, upside only, of v1's family (segment 'all')."""
    return [
        fx.plan_row("WIN", None, 2.0, 150.0, checkpoint=checkpoint, n=412, meetings=57),
        fx.plan_row("QUINELLA", None, 1.25, 120.0, checkpoint=checkpoint, variants=300),
        fx.plan_row("WIN", None, 1.1, 105.0, checkpoint=checkpoint, n=100, meetings=20),
    ]


def segment_row(board: Board, checkpoint: int) -> LeaderboardRow:
    """The segment family's Quinella k1.25 upside-only row at T-k, from the backfill, given a
    shrunk return above every all-race row and counts above /best's thresholds."""
    pool, _, k = SEG_TOP
    variant = f"{pool}|cover-|k{k:g}@T-{checkpoint}"
    found = [
        r
        for r in board.rows
        if r.family_id == SEG_PLANS
        and r.kind == "rule"
        and not r.descriptive
        and r.option_id.startswith(f"{SEG_PLANS}/{variant}")
    ]
    assert len(found) == 1, [r.option_id for r in found]
    return dataclasses.replace(
        found[0],
        status="scored",
        return_per_100=320.0,
        ci_lo=250.0,
        ci_hi=390.0,
        ci_level=0.95,
        n=480,
        n_unit="races",
        n_meetings=64,
        shrunk_per_100=300.0,
    )


def plan_of(race_class, rows, when, checkpoint) -> dict:
    return pl.race_plan(
        card(race_class),
        rows=list(rows),
        board=race_board(),
        models=models(),
        now=at(when),
        inputs=fx.steered_inputs(WIN, checkpoint, STRONG),
        names=dict(NAMES),
    )


def _premises() -> None:
    for ck in (11, 6):
        assert by_hand(*ALL_TOP, ck), "premise: the all-race top row buys"
        assert by_hand(*SEG_TOP, ck), "premise: the segment row buys"
        assert by_hand(*ALL_TOP, ck) != by_hand(*SEG_TOP, ck), "premise: the plans differ"


CHECKPOINT_CASES = (  # (when, the rows' checkpoint)
    (11, 11),
    (6, 6),
    ("final", 6),
)


def test_a_segment_plan_row_is_the_plan_only_for_a_race_in_its_segment(board):
    """The segment family's row ranks first at T-11, T-6 and the final checkpoint. A debut or
    maiden race takes it as its plan. Any other race (class 1, graded, open, class not known) never
    does. It takes the all-race top row, or, when only segment rows are eligible, it has no plan
    and gives a reason."""
    _premises()
    wrong = []
    for case, (race_class, in_segment) in CLASSES.items():
        for when, ck in CHECKPOINT_CASES:
            where = f"{case} at {when}"
            seg = segment_row(board, ck)
            rows = [seg, *all_race_rows(ck), *fx.plan_distractors(ck)]
            got = plan_of(race_class, rows, when, ck)
            assert got["reason"] is None and got["plan"] is not None, (where, got)
            plan = got["plan"]
            if in_segment:
                want_row, (pool, cover_n, k) = seg, SEG_TOP
            else:
                want_row = next(r for r in rows if r.option_id == fx.plan_option(*ALL_TOP, ck))
                pool, cover_n, k = ALL_TOP
            tickets = {(t["pool"], t["combination"]) for t in plan["tickets"]}
            if (
                plan["option_id"] != want_row.option_id
                or plan["family_id"] != want_row.family_id
                or (plan["pool"], plan["cover_n"], plan["k"]) != (pool, cover_n, k)
                or tickets != by_hand(pool, cover_n, k, ck)
            ):
                wrong.append(f"{where}: {plan['option_id']}, want {want_row.option_id}")

            # only the segment's rows eligible
            alone = plan_of(race_class, [seg, *fx.plan_distractors(ck)], when, ck)
            if in_segment:
                if alone["plan"] is None or alone["plan"]["option_id"] != seg.option_id:
                    wrong.append(f"{where}, segment rows only: {alone}, want {seg.option_id}")
            elif alone["plan"] is not None:
                wrong.append(f"{where}, segment rows only: {alone['plan']['option_id']}, not none")
            elif not (isinstance(alone["reason"], str) and alone["reason"].strip()):
                wrong.append(f"{where}, segment rows only: no plan and no reason")
    assert not wrong, "\n".join(wrong)
