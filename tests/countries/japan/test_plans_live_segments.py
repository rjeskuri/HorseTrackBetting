"""Ticket #1033, review round 1: a segment plan family's rows keep their segment, on the leaderboard
(`research/leaderboard_backfill.py`) and on /best (`board/plans_live.py`).

`japan-plans-seg-debut-maiden-v1` was scored on the debut and maiden races only, from the segment
stack's p. Its family id starts with `japan-plans-`, so the plan adapter and /best both read it.
Contract pinned here:

- `leaderboard_backfill.legacy_rows(registry)`: every row of a segment plan family states its race
  type. Its `segment` is not "all" and names the segment ("debut_maiden"), read from the record's
  params["segment"]. Rows of a plan family without a segment (v2) keep segment "all". The segment
  family loses no row: it has as many rows as v2 on the same grid.
- `plans_live.race_plan(race, rows=..., ...)`: a segment family's row is a candidate only for a
  race whose `research.race_types.segment_labels` (its card's race_class and surface, the board)
  match the segment, here debut_maiden "yes" (a DEBUT or MAIDEN race). Every other race never
  gets it, however it ranks: a C1, graded or open race, or one whose class is not known. Such a race
  takes the best all-race row, or has no plan when only segment rows are eligible. A debut or
  maiden race takes the segment row when it ranks first and buys on the board.

#1227 archived the writer (`research.plans_run`); its records stay in the registry, so the rows
come from hand-made records shaped as it wrote them (one per variant x checkpoint: params
selection, kind, rule, pool, ci_level, the segment family's params["segment"], a cover variant's
params["pairing"]; development 'return_per_100', 'n_meetings', 'gain_per_100'), then
`legacy_rows`. Whatever label the adapter gives the rows reaches `race_plan` unchanged. For /best
those rows get a shrunk return and counts above the thresholds (`dataclasses.replace`); the build
would set these. The race, board, live fits and member inputs are `best_bets_fakes`' (as
test_plans_live.py). The pointer has the all-race "ensemble" entry and a "debut_maiden" segment
entry with the same steered fit, so p, and with it the expected tickets worked out by hand, is the
same whichever entry a race reads. Every value is made up (D21).
"""

from __future__ import annotations

import dataclasses
import importlib
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.leaderboard import LeaderboardRow
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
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
SEG_PLANS = "japan-plans-seg-debut-maiden-v1"
V2_PLANS = "japan-plans-v2"
NAME = "debut_maiden"
SEGMENT = (("debut_maiden", "yes"),)


class _Module:
    """`plans_live`, imported at first use."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("horsetrack.countries.japan.board.plans_live"), name)


pl = _Module()


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


# =========================================================================== the plan records
#
# One grid for both families: (pool, cover_n, k) at T-11 and T-6, the cover variant paired with
# its upside-only twin, each rule's placebo a comparator, and one variant with no bet.

GRID = (("WIN", None, 2.0), ("QUINELLA", None, 1.25), ("QUINELLA", 2, 1.25), ("WIN", None, 1.1))
NO_BET = ("WIN", None, 1.1)
CHECKPOINTS = (11, 6)


def _variant(pool, cover_n, k, checkpoint, *, placebo=False) -> str:
    n = "-" if cover_n is None else str(cover_n)
    name = f"{pool}|cover{n}|k{k:g}@T-{checkpoint}"
    return f"placebo:{name}" if placebo else name


def _dev(metric: str, value: float, lo=None, hi=None, n: int = 0) -> FoldMetric:
    return FoldMetric(fold="development", metric=metric, value=value, lo=lo, hi=hi, n=n)


def _plan_record(family, segment, spec, checkpoint, *, placebo, serial) -> RunRecord:
    pool, cover_n, k = spec
    params = {
        "selection": f"predicted_final@T-{checkpoint}",
        "kind": "comparator" if placebo else "rule",
        "rule": f"{pool}: cover {cover_n}, upside k {k}; 100 yen a ticket",
        "pool": pool,
        "ci_level": 0.95,
    }
    if segment is not None:
        params["segment"] = dict(segment)
    metrics = []
    if spec != NO_BET:
        ret = 90.0 + 3.5 * serial
        metrics += [_dev("return_per_100", ret, ret - 30.0, ret + 31.5, 120 + serial)]
        metrics += [_dev("n_meetings", float(20 + serial), n=120 + serial)]
    if cover_n is not None:
        params["pairing"] = {"rule": f"cover {cover_n} + upside vs upside only"}
        metrics += [_dev("gain_per_100", 4.25, -6.0, 14.5, 80)]
    return RunRecord(
        hypothesis_id=f"E{serial}",
        family_id=family,
        variant=_variant(pool, cover_n, k, checkpoint, placebo=placebo),
        ticket=1033 if segment is not None else 816,
        git_sha="0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c",
        data_builds={"results": "a" * 64},
        sources=("jravan", "jra"),
        fold_scheme="walk_forward:quarter:expanding:embargo7",
        components={"plan": "synthetic"},
        params=params,
        metrics=tuple(metrics),
        status="scored" if metrics else "failed",
    )


@dataclasses.dataclass(frozen=True)
class Board:
    rows: list[LeaderboardRow]  # legacy_rows of the registry holding both runs
    records: dict[str, list[RunRecord]]  # family -> its records


@pytest.fixture(scope="module")
def board(tmp_path_factory) -> Board:
    """The segment family and v2, each run on the same grid, then backfilled."""
    root = tmp_path_factory.mktemp("plans-seg-rows").resolve()
    (root / "reg").mkdir()
    registry = Registry(root / "reg" / "japan.jsonl", holdout_log=root / "holdout_log.jsonl")
    serial = 0
    for family, segment in ((SEG_PLANS, SEGMENT), (V2_PLANS, None)):
        for checkpoint in CHECKPOINTS:
            for spec in GRID:
                for placebo in (False, True):
                    serial += 1
                    rec = _plan_record(
                        family, segment, spec, checkpoint, placebo=placebo, serial=serial
                    )
                    registry.append(rec)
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
