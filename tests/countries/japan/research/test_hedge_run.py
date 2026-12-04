"""Ticket #1029: the same-race hedge family, pre-registered and scored (`research/hedge_run.py`).

Contract pinned here, in ``horsetrack.countries.japan.research.hedge_run``:

Constants
- ``FAMILY == "japan-hedge-same-race-v1"``, ``TICKET == 1029``, ``CHECKPOINTS == (11, 6)``, an
  exception class ``FamilyNotFrozen``.

The day metrics
- ``day_metrics(bets, *, stake_yen, cap_yen, ...) -> DayMetrics`` (further keywords, for the
  bootstrap's seed and replicates, have defaults). ``bets`` is a DataFrame, one candidate ticket a
  row, with at least ``race_date`` (a ``datetime.date``), ``post_time`` (the race's post, a UTC
  timestamp), ``meeting_id`` and ``paid_per_100`` (what 100 yen on the ticket returns at the final
  dividends: the dividend per 100 yen, 100 on a refund, 0 when it does not pay); other columns are
  ignored. Every ticket stakes ``stake_yen`` and returns ``paid_per_100 * stake_yen / 100``.
- The cap: each race day (every venue together) takes its tickets in post-time order, a stable
  sort (tickets of one race keep their order in ``bets``); a ticket that would take the day's
  stake past ``cap_yen`` is skipped and counted, one that brings it exactly to the cap is placed.
- The intra-day drawdown is over settlement steps, not tickets (review of PR #1076): a day's
  placed tickets that share a post time settle together and form one step, their P&L summed (a
  race's cover and upside, and two venues' races posted at the same time, are one step); the
  steps run in post-time order, the running peak of the day's P&L starting at 0. A ticket the cap
  skipped is in no step. The cap itself stays ticket by ticket, as above.
- ``DayMetrics`` holds:
  - ``days``: a DataFrame, one row per race day with a ticket, in date order, columns
    ``race_date``, ``staked_yen``, ``returned_yen``, ``pnl_yen`` (returned less staked),
    ``n_tickets`` (placed), ``n_skipped`` and ``drawdown_yen`` (that day's intra-day drawdown);
  - ``n_tickets``, ``n_skipped``, ``staked_yen``, ``returned_yen`` over every day;
  - ``return_per_100``: 100 x returned / staked of the placed tickets (None when none is placed);
    ``ci_lo``, ``ci_hi``: D7's one-sided meeting bootstrap of that ratio over the placed
    tickets' meetings (``predicted_final._bootstrap``), None under two meetings; ``n_meetings``;
  - ``pnl_sd_yen``: the sample SD (ddof 1) of the daily P&L, None under two days;
  - ``max_drawdown_yen``: the largest fall of the cumulative daily P&L in date order from its
    running peak, the peak starting at 0 before the first day; a positive number of yen, 0.0 when
    it never falls;
  - ``worst_day_yen``: the lowest daily P&L (signed), None without a day;
  - ``median_intraday_drawdown_yen``, ``worst_intraday_drawdown_yen``: the median
    (``statistics.median``) and the largest of the days' drawdowns, a day's drawdown being the
    largest fall of its cumulative P&L over its settlement steps in post-time order from its
    running peak, the peak starting at 0; None without a day.

The pre-registration
- ``family_spec(stack: str) -> dict``: plain JSON, the same on every call, naming the stack (the
  member stem: its export's members ``<stem>-t11`` and ``<stem>-t6``; another stack is another
  spec) and listing every ``betting.hedge.HEDGE_GRID`` variant as a mapping with "upside_pool" and
  "k". The flat stake and the played day cap are not in it: betting.yaml is read at every run, and
  changing them does not change the spec. It records "research_day_cap_yen" (#1162), betting.yaml's
  at the freeze (committed null: no cap).
- ``freeze(registry)``: reads ``$HORSETRACK_DATA_DIR/models/japan/v0/current.json``'s "ensemble"
  entry and its live fit file's "member" (the stack) and freezes ``FAMILY`` with
  ``family_spec(<that member>)``.

The run
- ``run_study(*, races, stack, nowcast_for, ordering_for, registry, out_dir, seed, n_boot)``, as
  #1028's ``coplacer_refine.run_study`` takes them: ``races`` #798's ``predicted_final.RaceInput``s;
  ``stack`` the members' export (``plans_run.load_stack``'s shape), of which only the frozen spec's
  stack rows ``<stem>-t<k>`` at T-k are read, whatever the pointer says by run time;
  ``nowcast_for(race_date)`` and ``ordering_for(race_date)`` the race's own fold's fits. It
  refuses with ``FamilyNotFrozen`` before it reads a race or asks either lookup unless ``FAMILY``
  is frozen with exactly ``family_spec(<the stack its frozen spec names>)``; refuses an
  ``out_dir`` inside the repository (``LicensedOutputInRepo``) before anything is recorded; drops
  a holdout day's race before asking its fold (``LockedHoldout.open`` is never called). It reads
  the flat stake from betting.yaml (``bets.log.load_limits``) at every call; its day cap is the
  frozen spec's "research_day_cap_yen" (null: none, no ticket skipped). A family frozen before
  #1162, its body without that key, is accepted as it was built and keeps its rule: betting.yaml's
  ``day_cap_yen`` at every call.
- A race is scored at checkpoint k when its fold has a nowcast and an ordering fit (a KeyError
  from either lookup: not scored), it has a PLACE dividends row, a T-k board and stack p (finite,
  positive) for a runner on that board. No record bets anywhere else.
- On a scored race at k: the T-k board projected with the fold's nowcast
  (``predicted_final.project_board``); ``drawn`` the runners priced plus scratched on the T-k
  board; ``p`` the stack's p of the runners on it. The model's chances: Quinella
  ``plans.model_chances("QUINELLA", p, ordering, starters=drawn, brackets=race.brackets)``, Wide
  ``hedge.wide_chances(p, ordering, starters=drawn)``. The crowd's: Quinella
  ``plans.crowd_chances("QUINELLA", projected, ordering)`` (the projected Quinella board), Wide
  ``hedge.wide_chances(q, ordering, starters=drawn)``, q the projected Win board's normalised
  1/odds. Each spec's plan is ``hedge.build_hedge(spec, board=projected, model=..., crowd=...,
  starters=<the runners priced on the T-k board>)``.
- Records, one per (variant, checkpoint), ``params`` holding "role", "upside_pool", "k",
  "checkpoint_min", "selection" (``predicted_final@T-k``), the "stake_yen" read and the "cap_yen"
  used (None without a cap):
  - role "hedge", one per HEDGE_GRID spec: each plan's cover then its upside;
  - role "cover", one per checkpoint ("upside_pool" and "k" None): the cover alone. Every measured
    hedge at k bets exactly the scored races where E15 fires, so these are its races too;
  - role "upside", one per Quinella and Wide spec: the upside alone on those races (a race whose
    plan has no upside: no bet);
  - role "placebo", one per Quinella and Wide spec: the hedge with the model's chances taken from
    ``plans_run._shuffled(p, seed=seed, race_id=race.race_id, k=k)`` (#816's within-race shuffle),
    the crowd's unchanged, on the same races;
  - the Forecast specs: the "hedge" record only, unmeasured (no projected exacta board until
    #833): no ticket, no "return_per_100" metric, the reason in ``params["note"]``.
- Every ticket's paid_per_100 at the race's final dividends as #713 settles them
  (``spread_scan._settle``: a paying row's dividend, 100 on an is_refund row, else 0). Each
  measured record's tickets go through ``day_metrics`` at the flat stake and the cap, each with
  its race's post time (the boards' ``post_utc``) and meeting, a race's tickets in its plan's
  order: the cover's (ascending horse number) and then the upside's (ascending combination).
- Each record's development metrics: "return_per_100" (lo, hi its bounds), "n_meetings",
  "n_tickets", "n_skipped", "staked_yen", "returned_yen", "n_days", "pnl_sd_yen",
  "max_drawdown_yen", "worst_day_yen", "median_intraday_drawdown_yen" and
  "worst_intraday_drawdown_yen", the DayMetrics' values (a None left out).
- Rows (``leaderboard_backfill.legacy_rows``): each record one return row
  ``<family>/<variant>``: kind "rule" for a hedge, "comparator" for the cover, upside and placebo
  records; selection ``predicted_final@T-k``; withheld; not descriptive; measured at the record's
  return per 100 yen, unmeasured (with the record's note) for the Forecast hedges. Each measured
  record also gives one descriptive row ``<family>/<variant>/<name>`` per day metric name in
  ("pnl_sd_yen", "max_drawdown_yen", "worst_day_yen", "median_intraday_drawdown_yen",
  "worst_intraday_drawdown_yen"), its value as the row's figure.
- The ledger, through #1023's ``research/bet_ledger.py``:
  ``$HORSETRACK_DATA_DIR/reports/ledgers/<family>-<frozen spec_hash[:12]>.parquet``, one row per
  placed ticket of every measured record: option_id ``<family>/<variant>``, checkpoint k, pool
  "PLACE" for a cover ticket and the upside pool for an upside one, combination "h" or "a,b",
  stake the flat stake, paid its return in yen, placebo True on the placebo's tickets.
- A private report under ``out_dir`` through ``write_report``.
- ``horsetrack japan hedge`` has the commands freeze and run.
- #1065, flat only (review of PR #1076): ``run_history(*, registry, out_dir, seed, n_boot)`` reads
  the frozen stack's export from ``$HORSETRACK_DATA_DIR/features/japan/members/<stem>-t<k>.parquet``
  through ``plans_run.load_stack``, as flat only as the stack the pointer named at ``freeze``: a
  live fit of a flat family (``japan-ensemble-c4-v2-flat``, its export marked flat by
  ``ensemble.write_export``) is read and scored, never refused; a race on surface "jump" is not
  scored and every record of the run carries the number left out under a key naming jumps (as
  ``plans_run`` notes it); an export not as flat as the frozen stack, though the pointer has
  moved to it since, is refused (``plans_run.StackExportMismatch``, one failed record, nothing
  scored); a live fit that is not flat still reads its export that is not flat (marked or not).
  The other inputs of ``run_history`` (the lag file, the nowcast and ordering folds, the day
  files and their races) are stubbed with this module's synthetic ones.

All data is synthetic (``hedge_run_support``, whose reference re-derives every ticket and day
metric and checks at import that each wrong reading gives another table); registries are temp
files and the data directory a temp directory.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import json
import math
import re
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import hedge_run_support as H
from day_cap_support import KEY, legacy_fixture, research_config
from horsetrack.core.eval import holdout
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry, _spec_hash, is_licensed_record
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.research import bet_ledger
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

REPO_ROOT = Path(__file__).resolve().parents[4]
BETTING_YAML = REPO_ROOT / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
LEDGER = bet_ledger.LEDGER_COLUMNS
UTC = timezone.utc
METRICS = (
    "n_tickets",
    "n_skipped",
    "staked_yen",
    "returned_yen",
    "n_days",
    "n_meetings",
    *H.DAY_ROWS,
)


def hr():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import hedge_run as module

    return module


class Forbidden(AssertionError):
    pass


# --------------------------------------------------------------------------- the day metrics


def ticket(day: date, hhmm: str, venue: str, paid: float, no: int = 1) -> dict:
    hours, minutes = (int(x) for x in hhmm.split(":"))
    return {
        "race_date": day,
        "post_time": pd.Timestamp(
            datetime(day.year, day.month, day.day, hours, minutes, tzinfo=UTC)
        ),
        "meeting_id": f"jra:{day.isoformat()}:{venue}",
        "race_id": f"jra:{day.isoformat()}:{venue}:{no:02d}",
        "paid_per_100": float(paid),
    }


def frame(rows: list[Mapping]) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "race_date": [r["race_date"] for r in rows],
            "post_time": pd.to_datetime([r["post_time"] for r in rows], utc=True),
            "meeting_id": [str(r["meeting_id"]) for r in rows],
            "race_id": [str(r["race_id"]) for r in rows],
            "paid_per_100": [float(r["paid_per_100"]) for r in rows],
            "pool": ["PLACE"] * len(rows),  # ignored
        }
    )
    return out


def days_of(got) -> list[dict]:
    days = got.days
    return [
        {
            "race_date": pd.Timestamp(d).date(),
            "staked_yen": float(s),
            "returned_yen": float(r),
            "pnl_yen": float(p),
            "n_tickets": int(n),
            "n_skipped": int(k),
            "drawdown_yen": float(dd),
        }
        for d, s, r, p, n, k, dd in zip(
            days["race_date"],
            days["staked_yen"],
            days["returned_yen"],
            days["pnl_yen"],
            days["n_tickets"],
            days["n_skipped"],
            days["drawdown_yen"],
            strict=True,
        )
    ]


def same_metrics(got, want: H.RefMetrics, where) -> None:
    """Every DayMetrics field against the written-out reference."""
    assert days_of(got) == [
        {**d, **{k: pytest.approx(v) for k, v in d.items() if isinstance(v, float)}}
        for d in want.days
    ], where
    assert int(got.n_tickets) == len(want.placed), where
    assert int(got.n_skipped) == len(want.skipped), where
    assert float(got.staked_yen) == pytest.approx(want.staked_yen), where
    assert float(got.returned_yen) == pytest.approx(want.returned_yen), where
    assert int(got.n_meetings) == want.n_meetings, where
    for name in ("return_per_100", "pnl_sd_yen", "worst_day_yen", *H.DAY_ROWS[3:]):
        value, ref = getattr(got, name), getattr(want, name)
        if ref is None:
            assert value is None, (where, name, value)
        else:
            assert value == pytest.approx(ref, rel=1e-9, abs=1e-6), (where, name, value, ref)
    assert float(got.max_drawdown_yen) == pytest.approx(want.max_drawdown_yen), where
    if want.n_meetings >= 2:
        lo, hi = min(want.meeting_ratios.values()), max(want.meeting_ratios.values())
        assert got.ci_lo is not None and got.ci_hi is not None, where
        assert lo - 1e-9 <= got.ci_lo <= got.ci_hi <= hi + 1e-9, (where, got.ci_lo, got.ci_hi)
    else:
        assert got.ci_lo is None and got.ci_hi is None, where


def test_day_metrics_match_hand_values():
    """Daily P&L of +2,000, -5,000 and +1,000 gives a max drawdown of 5,000 and a worst day of
    -5,000; tickets returning -1,000, -1,000, +3,000, -1,000 at four post times within a day give
    an intra-day drawdown of 2,000 (handed over in another order, where they would give 3,000);
    the drawdown runs from 0 before the first day. The intra-day drawdown steps once per post
    time, not per ticket: one race whose cover pays 300 and 100 while its two upside tickets lose
    falls 0 (ticket by ticket, 2,000), a race netting -1,500 falls 1,500 (2,000), two venues'
    races at one post are one step, and a ticket the cap skips is in no step. Then a seeded table
    of days, venues (two sharing posts), payouts and stakes against the written-out reference."""
    module = hr()
    d1, d2, d3 = date(2020, 2, 15), date(2020, 2, 16), date(2020, 2, 22)
    rows = [
        ticket(d3, "02:00", "TOK", 200.0),  # +1,000
        ticket(d2, "01:15", "HAN", 0.0),
        ticket(d2, "01:00", "NAK", 0.0),
        ticket(d1, "01:30", "NAK", 300.0),  # +2,000
        ticket(d2, "01:00", "NAK", 0.0),
        ticket(d2, "01:45", "HAN", 0.0),
        ticket(d2, "01:30", "NAK", 0.0),  # day 2: five losing tickets, -5,000
    ]
    got = module.day_metrics(frame(rows), stake_yen=1000, cap_yen=30000)
    assert [d["pnl_yen"] for d in days_of(got)] == [2000.0, -5000.0, 1000.0]
    assert [d["staked_yen"] for d in days_of(got)] == [1000.0, 5000.0, 1000.0]
    assert [d["returned_yen"] for d in days_of(got)] == [3000.0, 0.0, 2000.0]
    assert [d["race_date"] for d in days_of(got)] == [d1, d2, d3]
    assert got.max_drawdown_yen == pytest.approx(5000.0)
    assert got.worst_day_yen == pytest.approx(-5000.0)
    assert got.pnl_sd_yen == pytest.approx(statistics.stdev([2000.0, -5000.0, 1000.0]))
    assert got.return_per_100 == pytest.approx(100.0 * 5000.0 / 7000.0)
    assert (got.n_tickets, got.n_skipped, got.n_meetings) == (7, 0, 4)
    assert got.worst_intraday_drawdown_yen == pytest.approx(5000.0)
    assert got.median_intraday_drawdown_yen == pytest.approx(0.0)
    same_metrics(got, H.ref_day_metrics(rows, 1000, 30000), "hand")

    # one day: -1,000, -1,000, +3,000, -1,000 by post time, handed over +3,000 first
    day = date(2020, 3, 1)
    within = [
        ticket(day, "02:00", "NAK", 400.0, 3),
        ticket(day, "01:00", "NAK", 0.0, 1),
        ticket(day, "01:30", "HAN", 0.0, 2),
        ticket(day, "02:30", "HAN", 0.0, 4),
    ]
    got = module.day_metrics(frame(within), stake_yen=1000, cap_yen=30000)
    assert [d["drawdown_yen"] for d in days_of(got)] == [2000.0]
    assert got.worst_intraday_drawdown_yen == pytest.approx(2000.0)
    assert got.median_intraday_drawdown_yen == pytest.approx(2000.0)
    assert got.pnl_sd_yen is None and got.worst_day_yen == pytest.approx(0.0)
    same_metrics(got, H.ref_day_metrics(within, 1000, 30000), "four posts")

    # one race settles at once: its cover pays 300 and 100, its two upside tickets lose; the
    # hedge's own offset is no fall (ticket by ticket: +2,000, 0, -1,000, -1,000 falls 2,000)
    race = [
        ticket(day, "01:00", "NAK", 300.0, 1),
        ticket(day, "01:00", "NAK", 100.0, 1),
        ticket(day, "01:00", "NAK", 0.0, 1),
        ticket(day, "01:00", "NAK", 0.0, 1),
    ]
    got = module.day_metrics(frame(race), stake_yen=1000, cap_yen=30000)
    assert [(d["pnl_yen"], d["drawdown_yen"]) for d in days_of(got)] == [(0.0, 0.0)]
    assert got.worst_intraday_drawdown_yen == pytest.approx(0.0)
    assert got.median_intraday_drawdown_yen == pytest.approx(0.0)
    assert got.max_drawdown_yen == pytest.approx(0.0)
    same_metrics(got, H.ref_day_metrics(race, 1000, 30000), "one race, net 0")

    # one race netting -1,500 (cover 150 and 0, an upside lost) falls 1,500, not 2,000
    race = [
        ticket(day, "01:00", "NAK", 150.0, 1),
        ticket(day, "01:00", "NAK", 0.0, 1),
        ticket(day, "01:00", "NAK", 0.0, 1),
    ]
    got = module.day_metrics(frame(race), stake_yen=1000, cap_yen=30000)
    assert [(d["pnl_yen"], d["drawdown_yen"]) for d in days_of(got)] == [(-1500.0, 1500.0)]
    assert got.worst_intraday_drawdown_yen == pytest.approx(1500.0)
    assert got.median_intraday_drawdown_yen == pytest.approx(1500.0)
    assert got.max_drawdown_yen == pytest.approx(1500.0)
    assert got.worst_day_yen == pytest.approx(-1500.0)
    same_metrics(got, H.ref_day_metrics(race, 1000, 30000), "one race, net -1,500")

    # two venues' races posted at 01:00 settle together (+2,000 and -2,000: one step of 0), then
    # -1,000 at 01:30: the day falls 1,000 (by ticket 3,000; by venue and post 2,000 or 3,000)
    both = [
        ticket(day, "01:30", "NAK", 0.0, 2),
        ticket(day, "01:00", "NAK", 300.0, 1),
        ticket(day, "01:00", "HAN", 0.0, 1),
        ticket(day, "01:00", "HAN", 0.0, 1),
    ]
    got = module.day_metrics(frame(both), stake_yen=1000, cap_yen=30000)
    assert [(d["pnl_yen"], d["drawdown_yen"]) for d in days_of(got)] == [(-1000.0, 1000.0)]
    assert got.worst_intraday_drawdown_yen == pytest.approx(1000.0)
    same_metrics(got, H.ref_day_metrics(both, 1000, 30000), "two venues, one post")

    # the cap is ticket by ticket and a skipped ticket is in no step: at 4,000 a day, 01:00 +2,000;
    # 01:30's tickets -1,000, -1,000, +1,000 (the cap reached) and a fourth skipped; 02:00 skipped.
    # Steps +2,000 and -1,000 fall 1,000 (by ticket 2,000; the skipped one in its step 2,000)
    capped = [
        ticket(day, "02:00", "NAK", 0.0, 2),
        ticket(day, "01:30", "HAN", 0.0, 1),
        ticket(day, "01:30", "HAN", 0.0, 1),
        ticket(day, "01:30", "HAN", 200.0, 1),
        ticket(day, "01:30", "HAN", 0.0, 1),
        ticket(day, "01:00", "NAK", 300.0, 1),
    ]
    got = module.day_metrics(frame(capped), stake_yen=1000, cap_yen=4000)
    assert (got.n_tickets, got.n_skipped) == (4, 2)
    assert days_of(got) == [
        {
            "race_date": day,
            "staked_yen": 4000.0,
            "returned_yen": 5000.0,
            "pnl_yen": 1000.0,
            "n_tickets": 4,
            "n_skipped": 2,
            "drawdown_yen": 1000.0,
        }
    ]
    assert got.worst_intraday_drawdown_yen == pytest.approx(1000.0)
    assert got.max_drawdown_yen == pytest.approx(0.0)
    same_metrics(got, H.ref_day_metrics(capped, 1000, 4000), "skipped in no step")

    # the cumulative drawdown starts from 0: -1,000, -2,000, +500 falls 3,000, not 2,000
    rows = [
        ticket(d1, "01:00", "NAK", 0.0),
        ticket(d2, "01:00", "NAK", 0.0),
        ticket(d2, "01:30", "NAK", 0.0),
        ticket(d3, "01:00", "NAK", 150.0),
    ]
    got = module.day_metrics(frame(rows), stake_yen=1000, cap_yen=30000)
    assert got.max_drawdown_yen == pytest.approx(3000.0)
    assert got.worst_day_yen == pytest.approx(-2000.0)
    # one meeting: a return and no bootstrap
    one = [ticket(d1, "01:00", "NAK", 0.0, 1), ticket(d1, "01:30", "NAK", 250.0, 2)]
    got = module.day_metrics(frame(one), stake_yen=1000, cap_yen=30000)
    assert got.return_per_100 == pytest.approx(125.0) and got.n_meetings == 1
    assert got.ci_lo is None and got.ci_hi is None, "one meeting has no bootstrap"

    # a seeded table: days, venues and posts in any order (TOK's and HAN's posts coincide), several
    # tickets a race, refunds and dividends, binding caps
    rng = np.random.default_rng(1029)
    limits = ((1000, 30000), (1000, 5000), (300, 1500), (500, 2400), (200, 1000), (100, 30000))
    capped = 0
    for case in range(60):
        stake, cap = limits[case % len(limits)]
        rows = []
        for d in range(int(rng.integers(1, 7))):
            day = date(2021, 1, 2) + timedelta(days=7 * d + int(rng.integers(0, 2)))
            for v, venue in enumerate(("TOK", "KYO", "HAN")[: int(rng.integers(1, 4))]):
                for no in range(1, int(rng.integers(2, 9))):
                    hhmm = f"{1 + no // 2:02d}:{10 * (v % 2) + 30 * (no % 2):02d}"
                    for _ in range(int(rng.integers(1, 4))):
                        paid = float(rng.choice((0.0, 0.0, 0.0, 100.0, 140.0, 310.0, 1260.0)))
                        rows.append(ticket(day, hhmm, venue, paid, no))
        order = rng.permutation(len(rows))
        rows = [rows[i] for i in order]
        want = H.ref_day_metrics(rows, stake, cap)
        capped += bool(want.skipped)
        got = module.day_metrics(frame(rows), stake_yen=stake, cap_yen=cap)
        same_metrics(got, want, (case, stake, cap))
    assert capped >= 20, capped


def test_the_cap_skips_tickets_past_it_in_post_time_order():
    """35 tickets at 1,000 yen in one day across two venues whose posts interleave: 30 are
    placed and 5 skipped, the 5 latest by post time (the 30th brings the day exactly to 30,000);
    a race's two tickets keep their order when the cap falls between them; the next day starts
    afresh; a cap that is not a whole number of stakes places what fits."""
    module = hr()
    day, next_day = date(2020, 2, 15), date(2020, 2, 16)
    races = []  # (post, venue, number): A at 01:00, 01:30, ...; B at 01:15, 01:45, ...
    for j in range(18):
        venue = "A" if j % 2 == 0 else "B"
        start = datetime(2020, 2, 15, 1, 0) + timedelta(minutes=15 * j)
        races.append((start.strftime("%H:%M"), venue, j // 2 + 1))
    paid: dict[tuple[int, int], float] = {(0, 0): 250.0, (15, 0): 300.0, (15, 1): 700.0}
    paid.update({(16, 0): 1000.0, (16, 1): 1000.0, (17, 0): 1000.0, (17, 1): 1000.0})
    tickets = {}
    for j, (hhmm, venue, no) in enumerate(races):
        n = 1 if j == 0 else 2
        tickets[j] = [ticket(day, hhmm, venue, paid.get((j, i), 0.0), no) for i in range(n)]
    assert sum(len(t) for t in tickets.values()) == 35
    # handed over by venue, races in reverse, each race's tickets in their own order
    rows = [t for j in sorted(tickets, key=lambda j: (j % 2, -j)) for t in tickets[j]]
    rows += [ticket(next_day, "01:00", "A", 0.0), ticket(next_day, "01:30", "A", 150.0)]
    rows += [ticket(next_day, "01:15", "B", 0.0), ticket(next_day, "01:45", "B", 0.0)]

    got = module.day_metrics(frame(rows), stake_yen=1000, cap_yen=30000)
    first, second = days_of(got)
    assert (first["n_tickets"], first["n_skipped"]) == (30, 5), first
    assert first["staked_yen"] == 30000.0
    # placed: race 0's (250) and race 15's first ticket (300); skipped: its second and the rest
    assert first["returned_yen"] == pytest.approx(2500.0 + 3000.0), first
    assert (second["n_tickets"], second["n_skipped"], second["staked_yen"]) == (4, 0, 4000.0)
    assert second["returned_yen"] == pytest.approx(1500.0)
    assert (got.n_tickets, got.n_skipped) == (34, 5)
    same_metrics(got, H.ref_day_metrics(rows, 1000, 30000), "35 tickets")

    # 2,500 yen a day at 1,000 a ticket: two tickets a day, the earliest two
    got = module.day_metrics(frame(rows), stake_yen=1000, cap_yen=2500)
    first, second = days_of(got)
    assert (first["n_tickets"], first["n_skipped"], first["staked_yen"]) == (2, 33, 2000.0)
    assert first["returned_yen"] == pytest.approx(2500.0)
    assert (second["n_tickets"], second["n_skipped"]) == (2, 2)
    assert second["returned_yen"] == pytest.approx(0.0), "01:00 and 01:15 placed, not 01:30"
    same_metrics(got, H.ref_day_metrics(rows, 1000, 2500), "2,500 cap")


# --------------------------------------------------------------------------- the runs


@dataclass
class Run:
    registry: Registry
    data: Path
    out_dir: Path
    records: list
    rows: dict  # option_id -> LeaderboardRow of the family
    ledger: pd.DataFrame
    ledger_path: Path
    option_of: dict  # (role, pool, k, checkpoint) -> option_id
    nowcasts: H.Spy | None = None
    orderings: H.Spy | None = None
    opened: list | None = None


def record_key(record) -> tuple:
    p = record.params
    pool = p.get("upside_pool")
    return (str(p["role"]), None if pool is None else str(pool), H.kkey(p.get("k")),
            int(p["checkpoint_min"]))  # fmt: skip


def collect(registry: Registry, data: Path, out_dir: Path) -> Run:
    records = [r for r in registry.records(H.FAMILY) if "role" in r.params]
    rows = {r.option_id: r for r in legacy_rows(registry) if r.family_id == H.FAMILY}
    spec_hash = registry.frozen_spec_hash(H.FAMILY)
    path = data / "reports" / "ledgers" / f"{H.FAMILY}-{spec_hash[:12]}.parquet"
    ledger = pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=list(LEDGER))
    option_of = {}
    for r in records:
        key = record_key(r)
        assert key not in option_of, f"{key} is two records"
        option_of[key] = f"{H.FAMILY}/{r.variant}"
    return Run(registry, data, out_dir, records, rows, ledger, path, option_of)


def ledger_of(run: Run, key: tuple) -> set[tuple]:
    """(race name, pool, combination, stake, paid) of a record's ledger rows."""
    rows = run.ledger.loc[run.ledger["option_id"].astype(str).to_numpy() == run.option_of[key]]
    out = set()
    for rid, pool, combo, stake, paid in zip(
        rows["race_id"].astype(str),
        rows["pool"].astype(str),
        rows["combination"].astype(str),
        rows["stake"].astype(float),
        rows["paid"].astype(float),
        strict=True,
    ):
        out.add((H.NAME_OF[rid], pool, combo, float(stake), round(float(paid), 6)))
    assert len(out) == len(rows), f"{key}: a ticket in the ledger twice"
    return out


def want_ledger(placed, stake: float) -> set[tuple]:
    return {(n, p, c, s, round(v, 6)) for n, p, c, s, v in H.ledger_set(placed, stake)}


def races_of(tickets: set[tuple]) -> set[str]:
    return {t[0] for t in tickets}


def _forbid_holdout(mp, opened: list) -> None:
    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the run reads development days only")

    mp.setattr(holdout.LockedHoldout, "open", no_open)


def run_main(root: Path, *, nowcasts=None, orderings=None, names=H.STUDY_ORDER, spec=None) -> Run:
    module = hr()
    data = root / "data"
    out_dir = data / "reports" / "hedge"
    registry = H.temp_registry(root)
    registry.freeze_family(H.FAMILY, spec if spec is not None else module.family_spec(H.STACK))
    module.run_study(
        races=H.study_races(names),
        stack=H.stack_frame(),
        nowcast_for=nowcasts or H.fold_nowcasts().nowcast_for,
        ordering_for=orderings or H.ordering_folds().for_date,
        registry=registry,
        out_dir=out_dir,
        seed=H.SEED,
        n_boot=H.N_BOOT,
    )
    return collect(registry, data, out_dir)


@pytest.fixture(scope="module")
def study(tmp_path_factory) -> Run:
    root = tmp_path_factory.mktemp("hedge-run").resolve()
    nowcasts = H.Spy(H.fold_nowcasts().nowcast_for)
    orderings = H.Spy(H.ordering_folds().for_date)
    opened: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(H.DATA_VAR, str(root / "data"))
        _forbid_holdout(mp, opened)
        run = run_main(root, nowcasts=nowcasts, orderings=orderings)
    run.nowcasts, run.orderings, run.opened = nowcasts, orderings, opened
    return run


# --------------------------------------------------------------------------- stake and cap


def check_limits(run: Run, stake: int, cap: int | None, right) -> None:
    """Every ticket at the flat stake, no day past `cap` (None: nothing skipped), both on every
    record, and each measured record's tickets and counts as the reference `right` places them."""
    ledger = run.ledger
    assert len(ledger), "the ledger is empty"
    assert (ledger["stake"].astype(float) == float(stake)).all(), "a ticket off the flat stake"
    per_day = ledger.groupby(
        [ledger["option_id"].astype(str), pd.to_datetime(ledger["race_date"]).dt.date]
    )["stake"].sum()
    if cap is not None:
        assert (per_day <= cap).all(), per_day[per_day > cap]
    for record in run.records:
        assert record.params["stake_yen"] == stake, record.variant
        assert "cap_yen" in record.params and record.params["cap_yen"] == cap, record.variant
    for key in H.MEASURED_KEYS:
        assert ledger_of(run, key) == want_ledger(right[key].placed, stake), key
    measured = {record_key(r): r for r in run.records}
    for key in H.MEASURED_KEYS:
        metrics = {m.metric: m.value for m in measured[key].metrics if m.fold == "development"}
        assert metrics["n_skipped"] == len(right[key].metrics.skipped), key
        assert metrics["n_tickets"] == len(right[key].placed), key


def skipped_of(right) -> int:
    return sum(len(e.metrics.skipped) for e in right.values())


def most_staked(right) -> float:
    return max(d["staked_yen"] for e in right.values() for d in e.metrics.days)


def test_a_new_family_has_no_cap_and_reads_the_stake_at_every_run(study, tmp_path, monkeypatch):
    """#1162: a family frozen now records no research cap. Under the committed betting.yaml, and
    again after betting.yaml moved (a 3,000 yen flat stake, its played cap still 30,000 and a
    research cap of 5,000 written after the freeze), no ticket is skipped though a day stakes far
    past 30,000 yen; the stake is read at every run and the spec does not move with it."""
    module = hr()
    committed = yaml.safe_load(BETTING_YAML.read_text(encoding="utf-8"))
    assert (committed["flat_stake_yen"], committed["day_cap_yen"]) == H.OWNER
    spec = module.family_spec(H.STACK)
    assert KEY in spec and spec[KEY] is None, "a family frozen now records no research cap"

    assert skipped_of(H.RIGHT) == 0, "premise: at the owner's stake no day reaches 30,000"
    check_limits(study, H.OWNER[0], None, H.RIGHT)

    stake, played = 3000, H.OWNER[1]
    right = H.expected((stake, math.inf))
    assert most_staked(right) > played and skipped_of(H.expected((stake, played))) > 0, "premise"
    monkeypatch.setenv(H.DATA_VAR, str(tmp_path / "data"))
    with research_config(tmp_path / "moved", None, flat_stake_yen=stake, day_cap_yen=1500):
        assert module.family_spec(H.STACK) == spec, "the spec moved with betting.yaml"
    with research_config(tmp_path / "countries", 5000, flat_stake_yen=stake):
        run = run_main(tmp_path, spec=spec)
    check_limits(run, stake, None, right)


@pytest.mark.parametrize("limits", (H.PATCHED, (3000, 30000)), ids=("300-1500", "3000-30000"))
def test_a_family_frozen_before_1162_is_capped_at_betting_yamls_day_cap(
    limits, tmp_path, monkeypatch
):
    """The body frozen before #1162 (built at main) still passes the run's frozen check and keeps
    its rule: betting.yaml's flat stake and day cap read at the run, a ticket past the cap skipped
    in post-time order across venues, a race's cover before its upside. A research cap in
    betting.yaml moves nothing."""
    stake, cap = limits
    right = H.expected(limits)
    assert skipped_of(right) > 0, "premise: the cap binds"
    monkeypatch.setenv(H.DATA_VAR, str(tmp_path / "data"))
    with research_config(tmp_path / "countries", 5000, flat_stake_yen=stake, day_cap_yen=cap):
        run = run_main(tmp_path, spec=legacy_fixture("hedge"))
    check_limits(run, stake, cap, right)


def test_a_family_frozen_with_a_research_cap_keeps_it(tmp_path, monkeypatch):
    """Frozen while betting.yaml's research cap was 5,000 yen, the family runs capped at 5,000
    under the committed betting.yaml (research cap null, played cap 30,000)."""
    module = hr()
    with research_config(tmp_path / "countries", 5000):
        spec = module.family_spec(H.STACK)
    assert spec.get(KEY) == 5000, "the freeze records betting.yaml's research cap"
    stake = H.OWNER[0]
    right = H.expected((stake, 5000))
    assert skipped_of(right) > 0, "premise: the cap binds"
    monkeypatch.setenv(H.DATA_VAR, str(tmp_path / "data"))
    check_limits(run_main(tmp_path, spec=spec), stake, 5000, right)


# --------------------------------------------------------------------------- the comparators


def test_cover_and_upside_comparators_are_on_the_same_races(study):
    """Every measured hedge at T-k, its cover alone, its upside alone and its placebo bet on the
    hedge's races: the scored races where E15 fires on the projected board (never D1, whose pairs
    around the favourite rate above k but whose favourite is over 1.5; never a race without a
    Place row, or without the stack's p at T-k, or unscored). Race by race the hedge's tickets are
    the cover's plus the upside's, the cover is #798's E15 rule on the same projection, and with
    the cap idle at the owner's limits the hedge's stake and return are the two comparators' sums.
    """
    stake = float(H.OWNER[0])
    for ck in H.CHECKPOINTS:
        fires = {n for n in H.SCORED if H.scored(n, ck) and H.e15_fires(n, ck)}
        assert "D1" not in fires and fires, ck
        cover = ledger_of(study, ("cover", None, None, ck))
        assert cover == want_ledger(H.RIGHT[("cover", None, None, ck)].placed, stake), ck
        assert races_of(cover) == fires, (ck, sorted(races_of(cover)), sorted(fires))
        for name in sorted(fires):
            projected = H.projected(name, ck)
            e15 = pf.select(H.E15_RULE, projected, race=H.make_race(name))
            mine = {(p, c) for n, p, c, _, _ in cover if n == name}
            assert mine == {("PLACE", ",".join(map(str, c))) for c in e15.combinations}, name
        for pool, k in H.MEASURED:
            key = H.kkey(k)
            hedge = ledger_of(study, ("hedge", pool, key, ck))
            upside = ledger_of(study, ("upside", pool, key, ck))
            placebo = ledger_of(study, ("placebo", pool, key, ck))
            where = (pool, k, ck)
            assert hedge == want_ledger(H.RIGHT[("hedge", pool, key, ck)].placed, stake), where
            assert upside == want_ledger(H.RIGHT[("upside", pool, key, ck)].placed, stake), where
            assert races_of(hedge) == fires and races_of(placebo) == fires, where
            assert races_of(upside) <= fires and races_of(upside), where
            assert hedge == cover | upside and not cover & upside, where
            assert {t for t in placebo if t[1] == "PLACE"} == cover, where
            assert {t[1] for t in upside} == {pool}, where
            for side in (hedge, upside, placebo):
                assert not races_of(side) & {"D1", "NP", *H.UNSCORED}, where
                if ck == 6:
                    assert "NOP" not in races_of(side), where
            staked = sum(t[3] for t in hedge)
            assert staked == sum(t[3] for t in cover) + sum(t[3] for t in upside), where
            back = sum(t[4] for t in hedge)
            assert back == pytest.approx(sum(t[4] for t in cover) + sum(t[4] for t in upside))


def test_the_placebo_shuffles_the_stack_within_race(study):
    """Each measured hedge's placebo twin (a comparator) is the hedge with the stack's p permuted
    among the runners of each race by #816's seeded within-race shuffle, the crowd unchanged: its
    tickets are the reference's on every race; its cover is the hedge's; its upside differs from
    the hedge's for some k and checkpoint in each pool; its tickets are flagged placebo."""
    stake = float(H.OWNER[0])
    moved = {H.QUINELLA: 0, H.WIDE: 0}
    for pool, k in H.MEASURED:
        for ck in H.CHECKPOINTS:
            key = ("placebo", pool, H.kkey(k), ck)
            option = study.option_of[key]
            row = study.rows[option]
            assert row.kind == "comparator" and not row.descriptive, option
            mine = ledger_of(study, key)
            assert mine == want_ledger(H.RIGHT[key].placed, stake), key
            flagged = study.ledger.loc[study.ledger["option_id"].astype(str).to_numpy() == option]
            assert flagged["placebo"].astype(bool).all() and len(flagged), option
            moved[pool] += mine != ledger_of(study, ("hedge", pool, H.kkey(k), ck))
    assert all(v >= 4 for v in moved.values()), moved
    others = study.ledger.loc[
        ~study.ledger["option_id"]
        .astype(str)
        .isin(sorted(study.option_of[k] for k in H.MEASURED_KEYS if k[0] == "placebo"))
        .to_numpy()
    ]
    assert not others["placebo"].astype(bool).any(), "a real record's ticket flagged placebo"


# --------------------------------------------------------------------------- records and rows


def test_every_variant_comparator_and_placebo_is_a_record_and_a_row(study):
    """One licensed record per hedge spec x checkpoint, per cover checkpoint and per measured
    spec's upside and placebo x checkpoint (58), each one return row with its kind, selection and
    the return per 100 yen its ledger tickets give; every measured record's day metrics are the
    reference's, recorded and shown as descriptive rows; the return's bounds sit within its
    meetings' returns."""
    got = [record_key(r) for r in study.records]
    assert len(got) == len(set(got)) == 58, len(got)
    assert set(got) == set(H.KEYS)
    variants = [(r.family_id, r.variant) for r in study.records]
    assert len(variants) == len(set(variants))
    by_key = {record_key(r): r for r in study.records}
    for key in H.KEYS:
        record = by_key[key]
        role, pool, k, ck = key
        option = study.option_of[key]
        assert record.ticket == H.TICKET and is_licensed_record(record), option
        assert record.params["selection"] == H.label(ck), option
        row = study.rows[option]
        assert row.kind == ("rule" if role == "hedge" else "comparator"), (option, row.kind)
        assert row.selection == H.label(ck) and row.withheld and not row.descriptive, option
        if pool == H.FORECAST:
            continue
        want = H.RIGHT[key]
        mine = study.ledger.loc[study.ledger["option_id"].astype(str).to_numpy() == option]
        assert len(mine) == len(want.placed), option
        ratio = 100.0 * mine["paid"].astype(float).sum() / mine["stake"].astype(float).sum()
        assert row.return_per_100 == pytest.approx(ratio, abs=1e-9), option
        assert row.return_per_100 == pytest.approx(want.metrics.return_per_100, abs=1e-9), option
        lo, hi = (
            min(want.metrics.meeting_ratios.values()),
            max(want.metrics.meeting_ratios.values()),
        )
        assert row.ci_lo is not None and row.ci_hi is not None, option
        assert lo - 1e-9 <= row.ci_lo <= row.ci_hi <= hi + 1e-9, (option, row.ci_lo, row.ci_hi)
        recorded = {m.metric: m for m in record.metrics if m.fold == "development"}
        ret = recorded["return_per_100"]
        assert ret.value == pytest.approx(want.metrics.return_per_100, abs=1e-9), option
        assert (ret.lo, ret.hi) == (pytest.approx(row.ci_lo), pytest.approx(row.ci_hi)), option
        for name in METRICS:
            value = want.metrics.metric(name)
            assert name in recorded, (option, name)
            assert recorded[name].value == pytest.approx(value, abs=1e-6), (option, name, value)
        for name in H.DAY_ROWS:
            shown = study.rows.get(f"{option}/{name}")
            assert shown is not None and shown.descriptive, (option, name)
            assert shown.return_per_100 == pytest.approx(want.metrics.metric(name), abs=1e-6), (
                option,
                name,
            )
    assert sum(1 for e in H.RIGHT.values() if e.metrics.max_drawdown_yen > 0) >= 20

    # the ledger: #1023's columns, one row per placed ticket, every row under a record's option
    ledger = study.ledger
    assert study.ledger_path.is_file(), study.ledger_path
    assert tuple(ledger.columns) == LEDGER
    assert (ledger["family_id"].astype(str) == H.FAMILY).all()
    assert set(ledger["option_id"].astype(str)) <= set(study.option_of.values())
    for rid, meeting, day, ck, option in zip(
        ledger["race_id"],
        ledger["meeting_id"],
        ledger["race_date"],
        ledger["checkpoint"],
        ledger["option_id"],
        strict=True,
    ):
        name = H.NAME_OF[str(rid)]
        assert str(meeting) == H.meeting_id(name) and pd.Timestamp(day).date() == H.RACES[name].day
        key = next(k for k, o in study.option_of.items() if o == str(option))
        assert int(ck) == key[3], option


def test_forecast_variants_are_unmeasured_rows(study):
    """The exacta (FORECAST) hedges are pre-registered and recorded at each checkpoint but never
    bet: no projected exacta board until #833. Each is an unmeasured row naming #833, with no
    return metric, no ticket, no upside or placebo record; the frozen spec lists them."""
    module = hr()
    listed = set()
    todo = [module.family_spec(H.STACK)]
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            if {"upside_pool", "k"} <= set(node):
                listed.add((node["upside_pool"], H.kkey(node["k"])))
            todo += list(node.values())
        elif isinstance(node, list):
            todo += node
    assert listed == {(p, H.kkey(k)) for p, k in H.SPECS}, listed

    forecast = [r for r in study.records if r.params.get("upside_pool") == H.FORECAST]
    assert sorted(record_key(r) for r in forecast) == sorted(
        ("hedge", H.FORECAST, H.kkey(k), ck) for k in H.KS for ck in H.CHECKPOINTS
    )
    for record in forecast:
        option = f"{H.FAMILY}/{record.variant}"
        assert "#833" in str(record.params.get("note")), record.params
        assert not any(m.metric == "return_per_100" for m in record.metrics), record.variant
        row = study.rows[option]
        assert row.return_per_100 is None and "#833" in (row.note or ""), (option, row.note)
        assert row.kind == "rule" and row.selection == H.label(record.params["checkpoint_min"])
        assert not (study.ledger["option_id"].astype(str) == option).any(), option
    assert not (study.ledger["pool"].astype(str) == H.FORECAST).any()


# --------------------------------------------------------------------------- pre-registration


CASES = ("nothing-frozen", "frozen-with-another-spec", "the-spec-under-another-family")


@pytest.mark.parametrize("case", (*CASES, "holdout-day"))
def test_run_refuses_before_freeze_and_drops_holdout_days(case, tmp_path, monkeypatch, request):
    """`run_study` refuses with FamilyNotFrozen before it reads a race or asks a fold unless
    FAMILY is frozen with its spec; nothing is recorded or written. In the run, a holdout day's
    race (dividends planted to move every total) is dropped before its fold is asked, the holdout
    is never opened, and no ledger row or record reads it."""
    module = hr()
    if case == "holdout-day":
        study = request.getfixturevalue("study")
        held = H.RACES["HELD"].day
        assert study.opened == [], "LockedHoldout.open was called"
        assert held not in study.nowcasts.asked and held not in study.orderings.asked
        scored_days = {H.RACES[n].day for n in H.SCORED}
        assert scored_days <= set(study.nowcasts.asked), "a scored race's fold was not asked"
        days = set(pd.to_datetime(study.ledger["race_date"]).dt.date)
        assert days and not any(is_holdout_day("japan", d) for d in days)
        bet = set(study.ledger["race_id"].astype(str))
        assert not bet & {H.race_id(n) for n in H.UNSCORED}, "an unscored race was bet"
        return

    data = tmp_path / "data"
    monkeypatch.setenv(H.DATA_VAR, str(data))
    registry = H.temp_registry(tmp_path)
    if case == "frozen-with-another-spec":
        registry.freeze_family(H.FAMILY, {"family_id": H.FAMILY, "not": "the spec"})
    elif case == "the-spec-under-another-family":
        registry.freeze_family("japan-hedge-same-race-v0", module.family_spec(H.STACK))
    read: list = []

    def races():
        read.append(True)
        yield from H.study_races()

    nowcasts = H.Spy(H.fold_nowcasts().nowcast_for)
    orderings = H.Spy(H.ordering_folds().for_date)
    with pytest.raises(module.FamilyNotFrozen):
        module.run_study(
            races=races(),
            stack=H.stack_frame(),
            nowcast_for=nowcasts,
            ordering_for=orderings,
            registry=registry,
            out_dir=data / "reports" / "hedge",
            seed=H.SEED,
            n_boot=H.N_BOOT,
        )
    assert read == [], "a race was read before the freeze was checked"
    assert nowcasts.asked == [] and orderings.asked == [], "a fold was asked before the check"
    assert registry.records(H.FAMILY) == []
    assert H.files_under(data) == [], "a file was written before the freeze was checked"


def test_freeze_names_the_stack_the_pointer_names(tmp_path, monkeypatch):
    """The spec is plain JSON, the same on every call, and names its stack (another stack is
    another spec). `freeze` freezes FAMILY on the stack whose live fit current.json's "ensemble"
    entry names; once frozen the family runs on that stack's p even after the pointer moves to
    another stack (a rerun on a later stack is a new family)."""
    module = hr()
    spec = module.family_spec(H.STACK)
    assert json.loads(json.dumps(spec)) == spec and spec == module.family_spec(H.STACK)
    assert H.STACK in json.dumps(spec) and module.family_spec(H.OTHER_STACK) != spec

    data = tmp_path / "data"
    monkeypatch.setenv(H.DATA_VAR, str(data))
    H.write_pointer(data, stack=H.STACK, family=H.STACK_FAMILY, fit_id="aaaaaaaaaaaa")
    registry = H.temp_registry(tmp_path)
    module.freeze(registry)
    assert registry.frozen_spec_hash(H.FAMILY) == _spec_hash(spec)

    H.write_pointer(data, stack=H.OTHER_STACK, family=H.OTHER_FAMILY, fit_id="bbbbbbbbbbbb")
    module.run_study(
        races=H.study_races(H.POINTER_RACES),
        stack=H.stack_frame(),
        nowcast_for=H.fold_nowcasts().nowcast_for,
        ordering_for=H.ordering_folds().for_date,
        registry=registry,
        out_dir=data / "reports" / "hedge",
        seed=H.SEED,
        n_boot=H.N_BOOT,
    )
    run = collect(registry, data, data / "reports" / "hedge")
    want = H.expected(H.OWNER, names=H.POINTER_RACES)
    stake = float(H.OWNER[0])
    for key in H.MEASURED_KEYS:
        assert ledger_of(run, key) == want_ledger(want[key].placed, stake), key


def test_the_report_is_private(study, tmp_path, monkeypatch):
    """The run writes its report under out_dir; an out_dir inside the repository is refused
    (LicensedOutputInRepo) with nothing recorded and nothing created there."""
    assert H.files_under(study.out_dir), "the run wrote no report"
    module = hr()
    monkeypatch.setenv(H.DATA_VAR, str(tmp_path / "data"))
    registry = H.temp_registry(tmp_path)
    registry.freeze_family(H.FAMILY, module.family_spec(H.STACK))
    target = REPO_ROOT / "hedge-reports-must-not-exist"
    with pytest.raises(LicensedOutputInRepo):
        module.run_study(
            races=H.study_races(H.POINTER_RACES),
            stack=H.stack_frame(),
            nowcast_for=H.fold_nowcasts().nowcast_for,
            ordering_for=H.ordering_folds().for_date,
            registry=registry,
            out_dir=target,
            seed=H.SEED,
            n_boot=H.N_BOOT,
        )
    assert not target.exists()
    assert registry.records(H.FAMILY) == []


def test_the_commands_are_registered():
    """`horsetrack japan hedge` has freeze and run."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    result = CliRunner().invoke(app, ["japan", "hedge", "--help"])
    assert result.exit_code == 0, result.output
    # Typer colours the help under CI (GITHUB_ACTIONS, FORCE_COLOR): read it without the escapes.
    plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.output)
    names = set(re.findall(r"(?m)^\W*([a-z][a-z0-9-]*)\s", plain))
    assert {"freeze", "run"} <= names, plain


# --------------------------------------------------------------------------- #1065: flat only


def _stub_history_inputs(mp, data: Path, races: list) -> None:
    """`run_history`'s inputs other than the stack's export, which it reads from disk: no lag file,
    this module's nowcast and ordering folds, and one day file per race (never opened: #798's
    reader is stubbed to give that race)."""
    from horsetrack.countries.japan.board import snapshot
    from horsetrack.countries.japan.models.v0 import nowcast_folds
    from horsetrack.countries.japan.research import plans_run
    from horsetrack.countries.japan.research import predicted_final_inputs as pfi

    by_file = {
        data / "processed" / "jravan" / "odds_timeseries" / f"{race.race_id}.parquet": race
        for race in races
    }
    mp.setattr(snapshot, "load_board_lag", lambda *a, **k: None)
    mp.setattr(nowcast_folds, "load_folds", lambda *a, **k: H.fold_nowcasts())
    mp.setattr(plans_run, "load_ordering_folds", lambda *a, **k: (H.ordering_folds(), "synthetic"))
    mp.setattr(pfi, "v2_day_files", lambda *a, **k: (list(by_file), 0))
    mp.setattr(plans_run, "race_inputs", lambda path, *a, **k: iter([by_file[Path(path)]]))


def _jump_counts(record) -> set[int]:
    """Every whole number the record carries under a key naming jumps ("jump" in the key, any
    case): in its params, notes, components or data_builds, or a metric's name."""
    found: set[int] = set()

    def take(value) -> None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if np.isfinite(number) and number == int(number):
            found.add(int(number))

    for mapping in (record.params, record.notes, record.components, record.data_builds):
        for key, value in (mapping or {}).items():
            if "jump" in str(key).lower():
                take(value)
    for m in record.metrics:
        if "jump" in str(m.metric).lower():
            take(m.value)
    return found


@dataclass
class History:
    run: Run | None  # None when run_history raised
    error: BaseException | None  # what run_history raised, None when it ran
    records: list  # every record of FAMILY, a failed 'run' one included
    opened: list


def _history(root: Path, *, flat: bool | None, races: list, export_names) -> History:
    """`freeze` on the live fit the pointer names (flat or not; None: not flat, its export
    unmarked), then `run_history` on the export written from disk."""
    from horsetrack.core.eval.registry import default_registry

    data = root / "data"
    out_dir = data / "reports" / "hedge"
    opened: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(H.DATA_VAR, str(data))
        _forbid_holdout(mp, opened)
        registry = default_registry("japan")
        H.write_live_fit(data, registry, flat_only=bool(flat), fit_id="1065aaaaaaaa")
        H.write_stack_export(data, flat_only=flat, names=export_names)
        hr().freeze(registry)
        _stub_history_inputs(mp, data, races)
        error = None
        try:
            hr().run_history(registry=registry, out_dir=out_dir, seed=H.SEED, n_boot=H.N_BOOT)
        except Exception as exc:  # recorded for the tests to name
            error = exc
        run = None if error is not None else collect(registry, data, out_dir)
    return History(run, error, registry.records(H.FAMILY), opened)


@pytest.fixture(scope="module")
def flat_history(tmp_path_factory) -> History:
    """The run of record after `ensemble stack --v2` and `fit-live --v2` (flat only by default):
    the pointer names `japan-ensemble-c4-v2-flat`'s live fit of stack_c4_v2, whose export is marked
    flat; two of the races handed in are jump races the export has p for."""
    root = tmp_path_factory.mktemp("hedge-flat").resolve()
    return _history(root, flat=True, races=H.flat_races(), export_names=H.FLAT_RACES)


def _same_ledger(run: Run, names, *, leave_out=()) -> None:
    want = H.expected(H.OWNER, names=names)
    stake = float(H.OWNER[0])
    assert any(want[key].placed for key in H.MEASURED_KEYS), "premise: the reference bets"
    for key in H.MEASURED_KEYS:
        got = {t for t in ledger_of(run, key) if t[0] not in leave_out}
        assert got == want_ledger(want[key].placed, stake), key
        record = next(r for r in run.records if record_key(r) == key)
        assert record.status == "scored" or not want[key].placed, (key, record.status)


def test_run_reads_the_flat_stack_the_pointer_names(flat_history):
    """With the pointer on a flat family's live fit and its export marked flat, as `ensemble stack`
    and `fit-live` leave them by default, `freeze` then `run_history` read that export and score:
    no StackExportMismatch, no failed 'run' record, one record per variant and checkpoint, every
    flat race's tickets as the reference places them (the owner's limits never bind the cap, so
    each race's tickets stand alone)."""
    h = flat_history
    assert h.error is None, f"run_history on the flat stack the pointer names raised {h.error!r}"
    assert not [r.params for r in h.records if "role" not in r.params], "a failed 'run' record"
    assert len(h.run.records) == len(H.KEYS)
    assert h.opened == []
    _same_ledger(h.run, H.FLAT_KEPT, leave_out=H.JUMP_RACES)
    frozen = h.run.registry.frozen_spec(H.FAMILY)  # #1162: the default freeze, no research cap
    assert KEY in frozen and frozen[KEY] is None
    for record in h.run.records:
        assert "cap_yen" in record.params and record.params["cap_yen"] is None, record.variant


def test_a_flat_run_scores_no_jump_race_and_counts_them(flat_history):
    """A flat hedge bets no race on surface "jump", though the export has the stack's p for it,
    and every record of the run carries the jump races it left out (2: per race, or 4: per race
    and checkpoint) under a key naming jumps, as plans_run's flat families note them."""
    h = flat_history
    assert h.error is None, f"run_history on the flat stack the pointer names raised {h.error!r}"
    jump_ids = {H.race_id(n) for n in H.JUMP_RACES}
    bet = set(h.run.ledger["race_id"].astype(str))
    assert bet and not bet & jump_ids, sorted(bet & jump_ids)
    assert h.run.records
    n = len(H.JUMP_RACES)
    for record in h.run.records:
        assert _jump_counts(record) & {n, 2 * n}, (record.variant, record.params, record.notes)


def test_a_flat_hedge_refuses_a_stack_fitted_on_jump_races(tmp_path, monkeypatch):
    """Frozen on the flat stack the pointer named, the hedge never reads a stack fitted on jump
    races: after `ensemble stack --v2 --no-flat-only` and `fit-live --v2 --no-flat-only` (the
    pointer and the export both moved to v2 as frozen, not flat), the run is refused with
    StackExportMismatch, one failed record and nothing scored or in the ledger."""
    from horsetrack.core.eval.registry import default_registry
    from horsetrack.countries.japan.research import plans_run

    data = tmp_path / "data"
    out_dir = data / "reports" / "hedge"
    monkeypatch.setenv(H.DATA_VAR, str(data))
    _forbid_holdout(monkeypatch, [])
    registry = default_registry("japan")
    H.write_live_fit(data, registry, flat_only=True, fit_id="1065bbbbbbbb")
    H.write_stack_export(data, flat_only=True, names=H.POINTER_RACES)
    hr().freeze(registry)
    H.write_live_fit(data, registry, flat_only=False, fit_id="1065cccccccc")
    H.write_stack_export(data, flat_only=False, names=H.POINTER_RACES)
    _stub_history_inputs(monkeypatch, data, [H.make_race(n) for n in H.POINTER_RACES])
    with pytest.raises(plans_run.StackExportMismatch):
        hr().run_history(registry=registry, out_dir=out_dir, seed=H.SEED, n_boot=H.N_BOOT)
    records = registry.records(H.FAMILY)
    assert records and all(r.status == "failed" for r in records), [r.status for r in records]
    assert not [r for r in records if "role" in r.params], "a variant was recorded"
    ledgers = data / "reports" / "ledgers"
    assert H.files_under(ledgers) == [] and H.files_under(out_dir) == []


@pytest.mark.parametrize("mark", ("not-flat", "unmarked"))
def test_a_live_stack_that_is_not_flat_still_runs(mark, tmp_path):
    """No regression for a stack that is not flat: the pointer on `japan-ensemble-c4-v2`'s live fit
    (`--no-flat-only`) and its export marked not flat, or unmarked (written before #1065), are
    read and scored as the reference places the tickets."""
    flat = False if mark == "not-flat" else None
    races = [H.make_race(n) for n in H.POINTER_RACES]
    h = _history(tmp_path.resolve(), flat=flat, races=races, export_names=H.POINTER_RACES)
    assert h.error is None, f"run_history on a stack that is not flat raised {h.error!r}"
    assert not [r.params for r in h.records if "role" not in r.params], "a failed 'run' record"
    assert len(h.run.records) == len(H.KEYS)
    _same_ledger(h.run, H.POINTER_RACES)
