"""Ticket #1030: the day-level hedge, E15 beside the strongest upside (`research/hedge_day.py`).

Contract pinned here, in ``horsetrack.countries.japan.research.hedge_day``:

Constants
- ``FAMILY == "japan-hedge-day-v1"``, ``TICKET == 1030``, ``CHECKPOINTS == (11, 6)``,
  ``KS == (1.25, 1.5, 2.0)``, an exception class ``FamilyNotFrozen``.
- The variants: every pool of ``betting.plans.PLAN_GRID`` (WIN, PLACE, QUINELLA,
  BRACKET_QUINELLA) x k in KS x checkpoint in CHECKPOINTS (24). Variant (pool, k, T-c) pairs the
  upside-only plan (pool, None, k) at T-c with plain E15 (``coplacer_refine.PLAIN``) at T-c.

The day portfolio
- ``day_portfolio(cover, upside, *, stake_yen, cap_yen) -> pd.DataFrame``. ``cover`` (E15's
  tickets) and ``upside`` (one upside source's) are DataFrames, one candidate ticket a row, with
  at least ``race_id``, ``race_date`` (a ``datetime.date``), ``post_time`` (the race's post, a UTC
  timestamp), ``meeting_id`` and ``paid_per_100`` (what 100 yen on the ticket returns at the final
  dividends); other columns are ignored. A ticket without a post time is a ValueError.
- Three sides, each through ``hedge_run.day_metrics`` at the flat ``stake_yen`` under the race-day
  ``cap_yen``: "portfolio" (the cover's and the upside's tickets together), "upside" (the upside's
  alone) and "cover" (the cover's alone). Each race day's tickets in post-time order across
  venues; tickets sharing a post time (a race's E15 and upside) the cover's first, then the
  upside's, each in its own order; a ticket that would take the day past the cap is skipped and
  counted, one that brings it exactly to the cap is placed.
- The frame: one row per race day on which either source has a ticket (the union, in date order;
  the comparators are on the same days as the portfolio), columns ``race_date`` and, for side in
  ("portfolio", "upside", "cover"), ``<side>_staked_yen``, ``<side>_returned_yen``,
  ``<side>_pnl_yen`` (returned less staked), ``<side>_n_tickets`` (placed) and
  ``<side>_n_skipped``. A side without a ticket on a day has 0 in every column that day.

The comparison
- ``compare_days(days, *, seed, n_boot)`` on ``day_portfolio``'s frame (it reads
  ``portfolio_pnl_yen`` and ``upside_pnl_yen``), returning an object with:
  - ``n_days``: the frame's rows;
  - ``diff_per_day_yen``: the mean over the days of the per-day difference portfolio P&L less
    upside P&L (yen; a day where one side has no ticket counts its 0);
  - ``ci_lo``, ``ci_hi``: a race-day bootstrap of that mean (days resampled with replacement,
    seeded: the same seed gives the same bounds), each within the per-day differences' range;
    equal to the difference when every day's difference is the same; None under two days;
  - ``sd_ratio``: the sample SD (ddof 1) of the portfolio's daily P&L over the sample SD of the
    upside's, both over the same days (zeros included); None under two days or when the upside's
    SD is 0.

The pre-registration
- ``freeze(registry)``: reads ``$HORSETRACK_DATA_DIR/models/japan/v0/current.json``'s "ensemble"
  entry and its live fit (its "member" the stack, its "family_id" flat only by
  ``hedge_run.live_flat_only``) and freezes ``FAMILY`` on the E15 source
  ``coplacer_refine.FAMILY`` and the upside source, the plan family of ``plans_run.FAMILIES`` on
  that stack and as flat as that fit (stack_c4_v2 and a flat fit: ``japan-plans-v2-flat``). It
  refuses (a ValueError or RuntimeError, nothing frozen) when either source family is not frozen
  in the registry. Once frozen, the family reads the sources named at freeze, wherever the
  pointer moves.
- D19 as amended 2026-12-05 (#1162): the frozen spec body records "research_day_cap_yen",
  betting.yaml's at the freeze (``day_cap.cap_record``; committed null: no cap).

The run
- ``run_study(*, registry, out_dir, post_times, seed, n_boot)``. ``post_times`` is the seam for
  the races' post times (the ledgers carry none): a callable taking an iterable of race_id
  strings and returning a mapping race_id -> post time (UTC). It refuses with
  ``FamilyNotFrozen`` before it reads anything (no ledger, no post time, no record, no file)
  unless ``FAMILY`` is frozen with its spec.
- It reads only the two frozen sources' ledgers, each at
  ``bet_ledger.ledger_path(<family>, <its frozen spec hash>)`` under
  ``$HORSETRACK_DATA_DIR/reports/ledgers``: no other file there (another hash of the same family,
  a family not frozen, a frozen family the pointer names after the freeze) and no re-scoring
  (no settlement, projection or plan scoring is called). Of the E15 ledger only option
  ``<coplacer family>/<coplacer_refine.variant_id(PLAIN, c)>``; of the plan ledger only option
  ``<plan family>/<plans_run.variant_id(PlanSpec(pool, None, k), c)>``; placebo twins and other
  variants are never read. Each ticket's paid_per_100 is 100 x paid / stake of its ledger row.
- A source ticket whose race has no post time: the run raises (ValueError or KeyError) and no
  record is scored (a failed record is appended). A missing source ledger likewise.
- It reads betting.yaml's flat stake (``bets.log.load_limits``) at every run. Its race-day cap is
  the frozen spec's "research_day_cap_yen" (``day_cap.frozen_cap``; null: no cap, nothing
  skipped): betting.yaml's research cap moved after the freeze and its played ``day_cap_yen``
  never move the run's cap.
- Records, one per variant x role, ``params`` holding "role" ("portfolio", "upside", "cover"),
  "upside_pool", "k", "checkpoint_min", "stake_yen" and "cap_yen" (None without a cap).
  Development metrics
  (fold "development"): "return_per_100" (a failed record has none: an upside source with no
  ticket), "n_days", "staked_yen", "returned_yen", "n_tickets", "n_skipped", "pnl_sd_yen" (the
  sample SD of the daily P&L over the variant's days, zeros included; absent under two days) and
  "max_drawdown_yen" (the largest fall of the cumulative daily P&L from its running peak, the
  peak from 0); the portfolio's also "diff_per_day_yen" (``ci_lo``/``ci_hi`` as lo/hi) and
  "sd_ratio" (absent when None), as ``compare_days`` gives them. Status "scored" with a return,
  else "failed".
- Rows (``leaderboard_backfill.legacy_rows``): each record one row ``<family>/<variant>``, kind
  "rule" for the portfolio and "comparator" for the upside and the cover, not descriptive, its
  return per 100 yen (None for a failed record); each scored record also the descriptive rows
  ``<family>/<variant>/pnl_sd_yen`` and ``<family>/<variant>/max_drawdown_yen``.
- A private report under ``out_dir`` through ``write_report``.
- ``horsetrack japan hedge-day`` has the commands freeze and run; ``run`` before ``freeze`` stops
  with a message (exit code not 0), writing nothing.

Every bet, dividend and race is synthetic; registries are temp files and the data directory a
temp directory.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import json
import math
import random
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, _spec_hash
from horsetrack.countries.japan.betting.plans import PLAN_GRID, PlanSpec
from horsetrack.countries.japan.research import bet_ledger, coplacer_refine, plans_run
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

from day_cap_support import KEY, research_config

DATA_VAR = paths.DATA_DIR_VAR
UTC = timezone.utc
FAMILY = "japan-hedge-day-v1"
COVER_FAMILY = "japan-coplacer-refine-v1"
UPSIDE_FAMILY = "japan-plans-v2-flat"  # the plan family on the pointer's stack (v2, flat)
STACK = "stack_c4_v2"
STACK_FAMILY = "japan-ensemble-c4-v2-flat"
LATER_STACK, LATER_FAMILY = "stack_c4_v1", "japan-ensemble-c4-v1-flat"  # the pointer, later
LATER_PLANS = "japan-plans-v1-provisional-flat"  # frozen, the later pointer's: never read
NOT_FLAT_PLANS = "japan-plans-v2"  # frozen, the same stack but not flat: never read
UNFROZEN_PLANS = "japan-plans-v1-provisional"  # a ledger on disk, never frozen: never read
CHECKPOINTS = (11, 6)
KS = (1.25, 1.5, 2.0)
POOLS = ("WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA")
LEDGER_KS = (1.1, 1.25, 1.5, 2.0)  # the plan ledger's upside-only k (1.1 is no variant here)
VARIANTS = tuple((pool, k, ck) for pool in POOLS for k in KS for ck in CHECKPOINTS)
SIDES = ("portfolio", "upside", "cover")
KIND = {"portfolio": "rule", "upside": "comparator", "cover": "comparator"}
PATCHED = (500, 2000)  # the flat stake and the research cap at the freeze: four tickets a day
PLAYED_CAP = 30000  # betting.yaml's played day_cap_yen in every copy: never the run's cap
LEDGER_STAKE = 100.0  # both source families stake 100 yen a ticket
PLANTED = 99_990.0  # every decoy ticket's paid: reading one moves every total
SEED, N_BOOT = 20261202, 200
EMPTY = ("BRACKET_QUINELLA", 2.0, 6)  # the upside source never bets: a failed upside record
DAY_COLUMNS = ("staked_yen", "returned_yen", "pnl_yen", "n_tickets", "n_skipped")

assert {s.pool for s in PLAN_GRID if s.cover_n is None} == set(POOLS)
assert set(KS) < {s.k for s in PLAN_GRID if s.cover_n is None} == set(LEDGER_KS)


def hd():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import hedge_day as module

    return module


class Forbidden(AssertionError):
    pass


# --------------------------------------------------------------------------- the races


@dataclass(frozen=True)
class Race:
    day: date
    venue: str
    no: int
    post: str  # HH:MM UTC


D1, D2, D3, D4 = date(2021, 5, 1), date(2021, 5, 2), date(2021, 5, 8), date(2021, 5, 9)
# race-id order (venue, then number) is not post-time order on D1 and D4
RACES = {
    "B1": Race(D1, "06", 1, "00:45"),
    "A1": Race(D1, "05", 1, "01:00"),
    "B2": Race(D1, "06", 2, "01:15"),
    "A2": Race(D1, "05", 2, "01:30"),
    "A3": Race(D1, "05", 3, "02:05"),
    "C1": Race(D2, "05", 1, "02:00"),
    "C2": Race(D2, "05", 2, "02:35"),
    "E1": Race(D3, "09", 1, "01:00"),
    "E2": Race(D3, "09", 2, "01:30"),
    "E3": Race(D3, "09", 3, "02:00"),
    "F1": Race(D4, "09", 1, "02:00"),
    "G1": Race(D4, "08", 1, "02:20"),
    "G2": Race(D4, "08", 2, "01:40"),
}


def race_id(name: str) -> str:
    r = RACES[name]
    return f"jra:{r.day.isoformat()}:{r.venue}:{r.no:02d}"


def meeting_id(name: str) -> str:
    r = RACES[name]
    return f"jra:{r.day.isoformat()}:{r.venue}"


def post_of(name: str) -> pd.Timestamp:
    r = RACES[name]
    hours, minutes = (int(x) for x in r.post.split(":"))
    return pd.Timestamp(datetime(r.day.year, r.day.month, r.day.day, hours, minutes, tzinfo=UTC))


NAME_OF = {race_id(n): n for n in RACES}
POSTS = {race_id(n): post_of(n) for n in RACES}


def tickets_frame(rows: Iterable[tuple[str, str, float]], pool: str = "PLACE") -> pd.DataFrame:
    """Candidate tickets (race name, combination, paid per 100 yen) in the given order."""
    rows = list(rows)
    return pd.DataFrame(
        {
            "race_id": [race_id(n) for n, _, _ in rows],
            "race_date": [RACES[n].day for n, _, _ in rows],
            "post_time": pd.to_datetime([post_of(n) for n, _, _ in rows], utc=True),
            "meeting_id": [meeting_id(n) for n, _, _ in rows],
            "pool": [pool] * len(rows),
            "combination": [c for _, c, _ in rows],
            "paid_per_100": [float(p) for _, _, p in rows],
        }
    )


# --------------------------------------------------------------------------- the hand days
#
# D1 (cap binding): B1 00:45 an upside "3,4" paying 0; A1 01:00 E15 "2" (130) and "3" (0) and an
# upside "1,2" (900); B2 01:15 E15 "4" (110); A2 01:30 an upside "1,5" (2,500). D2: E15 only, C1
# "2" (150) and "3" (120). D3: upside only, E1 "3,4" and "3,6", both 0. The rows are handed over
# out of order. At 1,000 yen and a 3,000 cap the portfolio places B1's upside and A1's two E15
# tickets (returned 1,300); the upside first at A1 would return 10,300, every E15 ticket before
# any upside 2,400, race-id order 10,300, no cap 36,400.

HAND_COVER = [("C1", "3", 120.0), ("B2", "4", 110.0), ("A1", "2", 130.0), ("A1", "3", 0.0),
              ("C1", "2", 150.0)]  # fmt: skip
HAND_UPSIDE = [("E1", "3,6", 0.0), ("A2", "1,5", 2500.0), ("A1", "1,2", 900.0),
               ("B1", "3,4", 0.0), ("E1", "3,4", 0.0)]  # fmt: skip

# (stake, cap) -> side -> per day (staked, returned, pnl, n_tickets, n_skipped), D1, D2, D3
HAND = {
    (1000, 3000): {
        "portfolio": [(3000, 1300, -1700, 3, 3), (2000, 2700, 700, 2, 0), (2000, 0, -2000, 2, 0)],
        "upside": [(3000, 34000, 31000, 3, 0), (0, 0, 0, 0, 0), (2000, 0, -2000, 2, 0)],
        "cover": [(3000, 2400, -600, 3, 0), (2000, 2700, 700, 2, 0), (0, 0, 0, 0, 0)],
    },
    (500, 2000): {
        "portfolio": [(2000, 5150, 3150, 4, 2), (1000, 1350, 350, 2, 0), (1000, 0, -1000, 2, 0)],
        "upside": [(1500, 17000, 15500, 3, 0), (0, 0, 0, 0, 0), (1000, 0, -1000, 2, 0)],
        "cover": [(1500, 1200, -300, 3, 0), (1000, 1350, 350, 2, 0), (0, 0, 0, 0, 0)],
    },
}


def day_rows(frame: pd.DataFrame) -> list[dict]:
    """The day frame as plain values: race_date and every side's columns."""
    out = []
    for i in range(len(frame)):
        row = {"race_date": pd.Timestamp(frame["race_date"].iloc[i]).date()}
        for side in SIDES:
            for col in DAY_COLUMNS:
                row[f"{side}_{col}"] = float(frame[f"{side}_{col}"].iloc[i])
        out.append(row)
    return out


def hand_rows(limits: tuple[int, int]) -> list[dict]:
    want = HAND[limits]
    out = []
    for i, day in enumerate((D1, D2, D3)):
        row: dict = {"race_date": day}
        for side in SIDES:
            for col, value in zip(DAY_COLUMNS, want[side][i], strict=True):
                row[f"{side}_{col}"] = float(value)
        out.append(row)
    return out


# --------------------------------------------------------------------------- the world
#
# The E15 ledger (coplacer family): plain E15 at T-11 and T-6 (they differ), other variants and a
# placebo twin planted. The plan ledger (v2 flat): every upside-only plan (pool, None, k) of
# LEDGER_KS at T-11 and T-6 drawn from a seeded generator (BRACKET_QUINELLA at k 2 and T-6 never
# bets), cover + upside plans and placebo twins planted. Decoy ledgers: the same families under
# other hashes, the frozen non-flat v2 family, the frozen family the pointer names after the
# freeze, a family never frozen and a file that is not parquet at all.

E15 = {
    11: [("A2", "4", 0.0), ("A2", "6", 160.0), ("A3", "1", 110.0), ("A3", "2", 0.0),
         ("B1", "2", 130.0), ("B1", "3", 0.0), ("C1", "3", 150.0), ("C1", "5", 120.0),
         ("E2", "2", 0.0), ("E2", "7", 0.0)],
    6: [("A3", "1", 110.0), ("A3", "2", 0.0), ("B1", "2", 130.0), ("B1", "4", 0.0),
        ("C2", "3", 200.0), ("C2", "4", 0.0), ("E2", "2", 0.0), ("E2", "7", 0.0)],
}  # fmt: skip
PAYS = (0.0, 0.0, 0.0, 0.0, 130.0, 260.0, 540.0, 1210.0, 3080.0)


def _ordered(rows: Iterable[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    """Ledger order: by race_id, then combination (single digits: text order is number order)."""
    return sorted(rows, key=lambda t: (race_id(t[0]), t[1]))


def upside_tickets(pool: str, k: float, ck: int) -> list[tuple[str, str, float]]:
    if (pool, k, ck) == EMPTY:
        return []
    rng = random.Random(f"hedge-day|{pool}|{k:g}|{ck}")
    names = rng.sample(sorted(RACES), rng.randint(3, 7))
    rows = []
    for name in names:
        if pool in ("WIN", "PLACE"):
            combos = {str(h) for h in rng.sample(range(1, 10), rng.randint(1, 2))}
        else:
            combos, want = set(), rng.randint(1, 2)
            while len(combos) < want:
                a, b = sorted(rng.sample(range(1, 9), 2))
                combos.add(f"{a},{b}")
        rows += [(name, c, rng.choice(PAYS)) for c in sorted(combos)]
    return _ordered(rows)


UPSIDE = {
    (p, k, ck): upside_tickets(p, k, ck) for p in POOLS for k in LEDGER_KS for ck in CHECKPOINTS
}
assert all(rows == _ordered(rows) for rows in E15.values()), "E15's rows are not in ledger order"


def cover_option(ck: int, *, family: str = COVER_FAMILY) -> str:
    return f"{family}/{coplacer_refine.variant_id(coplacer_refine.PLAIN, ck)}"


def upside_option(pool: str, k: float, ck: int, *, family: str = UPSIDE_FAMILY) -> str:
    return f"{family}/{plans_run.variant_id(PlanSpec(pool, None, k), ck)}"


def ledger_frame(family: str, entries: Iterable[tuple[str, int, str, list, bool, float | None]]):
    """`LEDGER_COLUMNS` rows: per (option, checkpoint, pool, tickets, placebo, planted)."""
    rows = []
    for option, ck, pool, tickets, placebo, planted in entries:
        for name, combo, paid in tickets:
            value = planted if planted is not None else paid * LEDGER_STAKE / 100.0
            rows.append((family, option, race_id(name), RACES[name].day, meeting_id(name), ck,
                         pool, combo, LEDGER_STAKE, value, placebo))  # fmt: skip
    return pd.DataFrame(rows, columns=list(bet_ledger.LEDGER_COLUMNS))


def cover_ledger(*, family: str = COVER_FAMILY, planted: float | None = None) -> pd.DataFrame:
    entries = []
    for ck in CHECKPOINTS:
        entries.append((cover_option(ck, family=family), ck, "PLACE", E15[ck], False, planted))
        # other co-placer variants and a placebo twin, planted: never E15
        other = coplacer_refine.CoplacerSpec(1.6, (2, 3), None)
        name = f"{family}/{coplacer_refine.variant_id(other, ck)}"
        entries.append((name, ck, "PLACE", E15[ck], False, PLANTED))
        twin = coplacer_refine.CoplacerSpec(1.5, (2, 3), 1.1)
        name = f"{family}/{coplacer_refine.variant_id(twin, ck, placebo=True)}"
        entries.append((name, ck, "PLACE", E15[ck], True, PLANTED))
    return ledger_frame(family, entries)


def plan_ledger(family: str, *, planted: float | None = None) -> pd.DataFrame:
    entries = []
    for (pool, k, ck), tickets in UPSIDE.items():
        if not tickets:
            continue
        entries.append((upside_option(pool, k, ck, family=family), ck, pool, tickets, False,
                        planted))  # fmt: skip
        twin = f"{family}/{plans_run.variant_id(PlanSpec(pool, None, k), ck, placebo=True)}"
        entries.append((twin, ck, pool, tickets, True, PLANTED))
        n = 2 if pool in ("QUINELLA", "BRACKET_QUINELLA") else 1
        plan = f"{family}/{plans_run.variant_id(PlanSpec(pool, n, k), ck)}"
        entries.append((plan, ck, pool, tickets, False, PLANTED))
    # the empty variant's twin and cover + upside plan bet: only the upside-only plan has none
    pool, k, ck = EMPTY
    some = UPSIDE[(pool, 1.5, ck)]
    twin = f"{family}/{plans_run.variant_id(PlanSpec(pool, None, k), ck, placebo=True)}"
    entries.append((twin, ck, pool, some, True, PLANTED))
    plan = f"{family}/{plans_run.variant_id(PlanSpec(pool, 2, k), ck)}"
    entries.append((plan, ck, pool, some, False, PLANTED))
    return ledger_frame(family, entries)


# --------------------------------------------------------------------------- the reference


@dataclass
class Side:
    days: dict[date, list[float]]  # day -> [staked, returned, n_tickets, n_skipped]


def ref_side(tickets: list[tuple[str, str, float]], stake: float, cap: float) -> Side:
    """Each race day's tickets in post-time order (a stable sort of the hand-over order), a ticket
    past the cap skipped."""
    order = sorted(range(len(tickets)), key=lambda i: (RACES[tickets[i][0]].day,
                                                       post_of(tickets[i][0])))  # fmt: skip
    days: dict[date, list[float]] = {}
    for i in order:
        name, _, paid = tickets[i]
        acc = days.setdefault(RACES[name].day, [0.0, 0.0, 0, 0])
        if acc[0] + stake > cap:
            acc[3] += 1
            continue
        acc[0] += stake
        acc[1] += paid * stake / 100.0
        acc[2] += 1
    return Side(days)


def drawdown(steps: Iterable[float]) -> float:
    peak = total = worst = 0.0
    for step in steps:
        total += step
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return worst


@dataclass
class Want:
    days: list[date]
    sides: dict[str, dict] = field(default_factory=dict)  # side -> metric -> value
    pnl: dict[str, list[float]] = field(default_factory=dict)
    diff: list[float] = field(default_factory=list)


def ref_variant(cover, upside, stake: float, cap: float) -> Want:
    """The three sides of a variant on the union of its days (zeros where a side has none)."""
    sides = {"portfolio": ref_side(cover + upside, stake, cap),
             "upside": ref_side(upside, stake, cap),
             "cover": ref_side(cover, stake, cap)}  # fmt: skip
    days = sorted(set(sides["upside"].days) | set(sides["cover"].days))
    assert days == sorted(sides["portfolio"].days)
    want = Want(days)
    for name, side in sides.items():
        rows = [side.days.get(d, [0.0, 0.0, 0, 0]) for d in days]
        pnl = [r[1] - r[0] for r in rows]
        staked, returned = sum(r[0] for r in rows), sum(r[1] for r in rows)
        want.pnl[name] = pnl
        want.sides[name] = {
            "return_per_100": 100.0 * returned / staked if staked else None,
            "n_days": float(len(days)),
            "staked_yen": staked,
            "returned_yen": returned,
            "n_tickets": float(sum(r[2] for r in rows)),
            "n_skipped": float(sum(r[3] for r in rows)),
            "pnl_sd_yen": statistics.stdev(pnl) if len(pnl) >= 2 else None,
            "max_drawdown_yen": drawdown(pnl),
        }
    want.diff = [a - b for a, b in zip(want.pnl["portfolio"], want.pnl["upside"], strict=True)]
    up_sd = want.sides["upside"]["pnl_sd_yen"]
    want.sides["portfolio"]["diff_per_day_yen"] = statistics.fmean(want.diff)
    want.sides["portfolio"]["sd_ratio"] = (
        want.sides["portfolio"]["pnl_sd_yen"] / up_sd if up_sd else None
    )
    return want


def expected(stake: float, cap: float) -> dict[tuple, Want]:
    return {(p, k, ck): ref_variant(E15[ck], UPSIDE[(p, k, ck)], stake, cap)
            for p, k, ck in VARIANTS}  # fmt: skip


RIGHT = expected(*PATCHED)


def skipped(want: dict[tuple, Want]) -> float:
    """Every side's skipped tickets over every variant."""
    return sum(w.sides[s]["n_skipped"] for w in want.values() for s in SIDES)


def _check_world() -> None:
    """The world tells the readings apart."""
    stake, cap = PATCHED
    assert E15[11] != E15[6]
    assert all(UPSIDE[v] for v in UPSIDE if v != EMPTY) and not UPSIDE[EMPTY]
    # the cap binds on some portfolio, and post-time order (not race-id order), the cover first
    # at a shared post time (not the upside first) and the cap each move some portfolio
    skipped = [v for v, w in RIGHT.items() if w.sides["portfolio"]["n_skipped"] > 0]
    assert len(skipped) >= 6, skipped
    by_race, upside_first, no_cap = {}, {}, {}
    for p, k, ck in VARIANTS:
        cover, upside = E15[ck], UPSIDE[(p, k, ck)]
        # race-id order: each day's tickets by race id, then the cap
        by_race[(p, k, ck)] = _returned(
            sorted(cover + upside, key=lambda t: (RACES[t[0]].day, race_id(t[0]))), stake, cap
        )
        upside_first[(p, k, ck)] = _total(ref_side(upside + cover, stake, cap))
        no_cap[(p, k, ck)] = _total(ref_side(cover + upside, stake, 10**9))
    right = {v: RIGHT[v].sides["portfolio"]["returned_yen"] for v in VARIANTS}
    assert sum(by_race[v] != right[v] for v in VARIANTS) >= 3
    assert sum(upside_first[v] != right[v] for v in VARIANTS) >= 3
    assert sum(no_cap[v] != right[v] for v in VARIANTS) >= 6
    # upside-only days (D4: E15 never bets there) and E15-only days, on which the upside alone
    # counts 0: its SD over the variant's days differs from its SD over its own days
    assert any(D4 in RIGHT[v].days for v in VARIANTS)
    moved = 0
    for v, w in RIGHT.items():
        own = [x for x, d in zip(w.pnl["upside"], w.days, strict=True)
               if d in ref_side(UPSIDE[v], stake, cap).days]  # fmt: skip
        if len(own) >= 2 and len(own) < len(w.days):
            moved += statistics.stdev(own) != pytest.approx(w.sides["upside"]["pnl_sd_yen"])
    assert moved >= 6, moved
    # the per-day differences vary on most variants (a constant would not tell bounds apart)
    assert sum(len(set(w.diff)) >= 2 for w in RIGHT.values()) >= 20


def _returned(tickets, stake: float, cap: float) -> float:
    """The return of `tickets` capped per day in the order given."""
    days: dict[date, list[float]] = {}
    for name, _, paid in tickets:
        acc = days.setdefault(RACES[name].day, [0.0, 0.0])
        if acc[0] + stake > cap:
            continue
        acc[0] += stake
        acc[1] += paid * stake / 100.0
    return sum(v[1] for v in days.values())


def _total(side: Side) -> float:
    return sum(v[1] for v in side.days.values())


_check_world()


# --------------------------------------------------------------------------- building a world


def temp_registry(root: Path) -> Registry:
    return Registry(root / "registry" / "japan.jsonl", holdout_log=root / "holdout_log.jsonl")


def files_under(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.exists() else []


def write_pointer(data: Path, *, stack: str, family: str, fit_id: str) -> Path:
    """current.json's "ensemble" entry naming the live fit `ensemble-<fit_id>.json` of `family`,
    whose member (the stack) is `stack`."""
    folder = data / "models" / "japan" / "v0"
    folder.mkdir(parents=True, exist_ok=True)
    fit = {"model": "ensemble_c4", "family_id": family, "member": stack,
           "members": ["board_flow_v1", "form_ae_v1"], "provisional": True, "fit_id": fit_id,
           "checkpoints": {}}  # fmt: skip
    (folder / f"ensemble-{fit_id}.json").write_text(json.dumps(fit), encoding="utf-8")
    pointer = folder / "current.json"
    current = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    current["ensemble"] = {"members": ["board_flow_v1", "form_ae_v1"],
                           "fit": f"ensemble-{fit_id}.json", "provisional": True}  # fmt: skip
    pointer.write_text(json.dumps(current), encoding="utf-8")
    return pointer


def plan_spec(family: str) -> dict:
    return plans_run.family_spec(**plans_run.FAMILIES[family])


@dataclass
class World:
    root: Path
    data: Path
    registry: Registry
    ledgers: Path
    cover_path: Path
    upside_path: Path


def build_world(
    root: Path,
    *,
    freeze_cover: bool = True,
    freeze_upside: bool = True,
    freeze_hedge: bool = True,
) -> World:
    """The sources frozen, their ledgers and the decoys written, the pointer on v2 flat and, with
    `freeze_hedge`, FAMILY frozen and the pointer then moved to another stack. The data dir
    variable must point at `root / "data"`."""
    data = root / "data"
    registry = temp_registry(root)
    ledgers = data / "reports" / "ledgers"
    cover_hash = coplacer_refine.family_spec(STACK)
    cover_hash = (
        registry.freeze_family(COVER_FAMILY, cover_hash) if freeze_cover else _spec_hash(cover_hash)
    )
    spec = plan_spec(UPSIDE_FAMILY)
    upside_hash = registry.freeze_family(UPSIDE_FAMILY, spec) if freeze_upside else _spec_hash(spec)
    not_flat = registry.freeze_family(NOT_FLAT_PLANS, plan_spec(NOT_FLAT_PLANS))
    later = registry.freeze_family(LATER_PLANS, plan_spec(LATER_PLANS))
    unfrozen = _spec_hash(plan_spec(UNFROZEN_PLANS))

    write = bet_ledger.write_ledger
    cover_path = write(cover_ledger(), family_id=COVER_FAMILY, spec_hash=cover_hash)
    upside_path = write(plan_ledger(UPSIDE_FAMILY), family_id=UPSIDE_FAMILY, spec_hash=upside_hash)
    # decoys: the same families under other hashes, other plan families, a file that is no parquet
    write(cover_ledger(planted=PLANTED), family_id=COVER_FAMILY, spec_hash="f" * 64)
    write(plan_ledger(UPSIDE_FAMILY, planted=PLANTED), family_id=UPSIDE_FAMILY, spec_hash="e" * 64)
    for family, digest in ((NOT_FLAT_PLANS, not_flat), (LATER_PLANS, later),
                           (UNFROZEN_PLANS, unfrozen)):  # fmt: skip
        write(plan_ledger(family, planted=PLANTED), family_id=family, spec_hash=digest)
    (ledgers / f"{COVER_FAMILY}-garbage.parquet").write_bytes(b"not a parquet file")
    (ledgers / f"{UPSIDE_FAMILY}-garbage.parquet").write_bytes(b"not a parquet file")

    write_pointer(data, stack=STACK, family=STACK_FAMILY, fit_id="aaaaaaaaaaaa")
    if freeze_hedge:
        hd().freeze(registry)
        write_pointer(data, stack=LATER_STACK, family=LATER_FAMILY, fit_id="bbbbbbbbbbbb")
    return World(root, data, registry, ledgers, cover_path, upside_path)


def config(root: Path, research: int | None, *, stake: int = PATCHED[0]):
    """The configs copied under `root` (a new folder) and read inside the block: japan's
    betting.yaml at flat stake `stake`, research cap `research` (None: null) and the played cap
    PLAYED_CAP."""
    return research_config(root, research, flat_stake_yen=stake, day_cap_yen=PLAYED_CAP)


class PostTimes:
    """The post-time seam: race_id -> UTC post, the asked race ids kept."""

    def __init__(self, missing: Iterable[str] = ()) -> None:
        self.asked: list[str] = []
        self.missing = {race_id(n) for n in missing}

    def __call__(self, race_ids) -> dict[str, pd.Timestamp]:
        wanted = [str(r) for r in race_ids]
        self.asked += wanted
        return {r: POSTS[r] for r in wanted if r in POSTS and r not in self.missing}


def _forbid_rescoring(mp: pytest.MonkeyPatch) -> None:
    """Nothing settles, projects or scores a plan: the run reads ledgers."""
    from horsetrack.countries.japan.research import hedge_run, spread_scan
    from horsetrack.countries.japan.research import predicted_final as pf

    def forbidden(*args, **kwargs):
        raise Forbidden("a source was re-scored: the day hedge reads the frozen ledgers only")

    for module, name in (
        (spread_scan, "_settle"),
        (pf, "project_board"),
        (plans_run, "_score"),
        (plans_run, "run_study"),
        (plans_run, "run_history"),
        (plans_run, "write_family_ledger"),
        (plans_run, "load_stack"),
        (coplacer_refine, "_score"),
        (coplacer_refine, "run_study"),
        (coplacer_refine, "run_history"),
        (hedge_run, "run_study"),
        (hedge_run, "_score"),
    ):
        mp.setattr(module, name, forbidden)


def _spy_reads(mp: pytest.MonkeyPatch) -> list[str]:
    """Every path pyarrow's parquet reader is asked for (pandas' reader goes through it too)."""
    read: list[str] = []
    real = pq.read_table

    def spy(source, *args, **kwargs):
        if isinstance(source, (str, Path)):
            read.append(str(Path(source).resolve()))
        return real(source, *args, **kwargs)

    mp.setattr(pq, "read_table", spy)
    return read


@dataclass
class Run:
    world: World
    out_dir: Path
    records: list
    rows: dict
    read: list[str]
    posts: PostTimes


def _key(record) -> tuple:
    p = record.params
    return (str(p["role"]), str(p["upside_pool"]), float(p["k"]), int(p["checkpoint_min"]))


def _metrics(record) -> dict:
    return {m.metric: m for m in record.metrics if m.fold == "development"}


@pytest.fixture(scope="module")
def world_run(tmp_path_factory) -> Run:
    root = tmp_path_factory.mktemp("hedge-day").resolve()
    with pytest.MonkeyPatch.context() as mp, config(root / "countries", PATCHED[1]):
        mp.setenv(DATA_VAR, str(root / "data"))
        world = build_world(root)
        _forbid_rescoring(mp)
        read = _spy_reads(mp)
        posts = PostTimes()
        out_dir = world.data / "reports" / "hedge-day"
        hd().run_study(registry=world.registry, out_dir=out_dir, post_times=posts, seed=SEED,
                       n_boot=N_BOOT)  # fmt: skip
        records = world.registry.records(FAMILY)
        rows = {r.option_id: r for r in legacy_rows(world.registry) if r.family_id == FAMILY}
    return Run(world, out_dir, records, rows, read, posts)


def by_key(run: Run) -> dict[tuple, object]:
    out = {}
    for record in run.records:
        key = _key(record)
        assert key not in out, f"{key} is two records"
        out[key] = record
    return out


# --------------------------------------------------------------------------- the tests


def test_a_day_combines_e15_and_upside_bets_in_post_time_order_under_the_cap(
    request, tmp_path, monkeypatch
):
    """`day_portfolio` puts E15's tickets and the upside's on each race day in post-time order
    across venues (a shared post time: E15's first) at the flat stake, skipping a ticket past the
    cap: the hand values at two stakes and caps, whatever order the rows come in. In the run,
    each variant's portfolio is plain E15 at its checkpoint with its upside-only plan, at
    betting.yaml's flat stake and the frozen spec's research cap (here 500 yen and 2,000 a day,
    so the cap binds; betting.yaml's played 30,000 would not), the reference's tickets, skips and
    returns; a ticket whose race has no post time stops the run with nothing scored."""
    module = hd()
    cover, upside = tickets_frame(HAND_COVER), tickets_frame(HAND_UPSIDE, pool="QUINELLA")
    for limits in HAND:
        stake, cap = limits
        got = module.day_portfolio(cover, upside, stake_yen=stake, cap_yen=cap)
        assert day_rows(got) == hand_rows(limits), limits
        # the order the rows come in does not matter: post time does
        again = module.day_portfolio(
            cover.iloc[::-1].reset_index(drop=True),
            upside.sample(frac=1.0, random_state=3).reset_index(drop=True),
            stake_yen=stake,
            cap_yen=cap,
        )
        assert day_rows(again) == hand_rows(limits), limits
    no_post = cover.copy()
    no_post.loc[1, "post_time"] = pd.NaT
    with pytest.raises(ValueError):
        module.day_portfolio(no_post, upside, stake_yen=1000, cap_yen=3000)

    # the run: every variant's portfolio at betting.yaml's stake and the frozen research cap
    world_run = request.getfixturevalue("world_run")
    records = by_key(world_run)
    stake, cap = PATCHED
    assert skipped(expected(stake, PLAYED_CAP)) == 0 < skipped(RIGHT), "premise"
    held = world_run.world.registry.frozen_spec(FAMILY)
    assert held.get(KEY, "no key") == cap, "the freeze records betting.yaml's research cap"
    for variant in VARIANTS:
        record = records[("portfolio", *variant)]
        assert record.params["stake_yen"] == stake and record.params["cap_yen"] == cap, variant
        want = RIGHT[variant].sides["portfolio"]
        got = _metrics(record)
        for name in ("staked_yen", "returned_yen", "n_tickets", "n_skipped"):
            assert got[name].value == pytest.approx(want[name], abs=1e-6), (variant, name)
        assert got["return_per_100"].value == pytest.approx(want["return_per_100"]), variant
        assert record.status == "scored", variant
    assert sum(_metrics(r)["n_skipped"].value > 0 for k, r in records.items()
               if k[0] == "portfolio") >= 6  # fmt: skip

    # a source ticket's race without a post time: the run stops, nothing scored
    monkeypatch.setenv(DATA_VAR, str(tmp_path / "data"))
    with config(tmp_path / "countries", cap, stake=stake):
        world = build_world(tmp_path)
        with pytest.raises((ValueError, KeyError)):
            module.run_study(registry=world.registry, out_dir=tmp_path / "data" / "out",
                             post_times=PostTimes(missing=("A3",)), seed=SEED,
                             n_boot=N_BOOT)  # fmt: skip
    statuses = [r.status for r in world.registry.records(FAMILY)]
    assert "scored" not in statuses and "failed" in statuses, statuses


@pytest.mark.parametrize(
    ("at_freeze", "at_run"),
    ((PATCHED[1], None), (None, PATCHED[1])),
    ids=("frozen-2000-run-null", "frozen-null-run-2000"),
)
def test_the_run_takes_its_cap_from_the_frozen_spec(at_freeze, at_run, tmp_path, monkeypatch):
    """#1162: the freeze records betting.yaml's research cap in FAMILY's spec body, and the run
    caps at the frozen body's, whatever betting.yaml's research cap says by then and never at
    its played day_cap_yen (30,000): frozen at 2,000 and run under
    null, the capped reference; frozen under null (the committed default) and run under 2,000,
    no cap (cap_yen None, nothing skipped, the uncapped reference)."""
    module = hd()
    stake = PATCHED[0]
    want = expected(stake, math.inf if at_freeze is None else at_freeze)
    moved = expected(stake, math.inf if at_run is None else at_run)
    assert skipped(want) != skipped(moved), "premise: the two caps score differently"
    monkeypatch.setenv(DATA_VAR, str(tmp_path / "data"))
    with config(tmp_path / "at-freeze", at_freeze):
        world = build_world(tmp_path)
    assert world.registry.frozen_spec(FAMILY).get(KEY, "no key") == at_freeze
    with config(tmp_path / "at-run", at_run):
        module.run_study(registry=world.registry, out_dir=tmp_path / "data" / "out",
                         post_times=PostTimes(), seed=SEED, n_boot=N_BOOT)  # fmt: skip
    records = {_key(r): r for r in world.registry.records(FAMILY)}
    assert len(records) == len(VARIANTS) * len(SIDES), len(records)
    for variant in VARIANTS:
        for side in SIDES:
            record, expect = records[(side, *variant)], want[variant].sides[side]
            assert record.params["stake_yen"] == stake, (variant, side)
            assert record.params["cap_yen"] == at_freeze, (variant, side, record.params)
            if expect["return_per_100"] is None:
                assert record.status == "failed", (variant, side)
                continue
            got = _metrics(record)
            for name in ("staked_yen", "returned_yen", "n_tickets", "n_skipped"):
                assert got[name].value == pytest.approx(expect[name], abs=1e-6), (variant, name)


def test_upside_only_and_e15_only_days_are_the_comparators_on_the_same_days(request):
    """The upside alone and E15 alone are measured on the portfolio's days: the union of the days
    either source bets, a side without a ticket on a day counting 0 there. In the run every
    variant is three records (portfolio, upside alone, E15 alone) with the same days, the
    reference's totals, returns, daily P&L SD over those days and max drawdown; each record is a
    row (the portfolio ranked as the rule, the comparators as comparators, the SD and the
    drawdown descriptive rows), the upside source that never bets a failed record and an
    unmeasured row."""
    module = hd()
    cover, upside = tickets_frame(HAND_COVER), tickets_frame(HAND_UPSIDE, pool="QUINELLA")
    got = day_rows(module.day_portfolio(cover, upside, stake_yen=1000, cap_yen=3000))
    assert [r["race_date"] for r in got] == [D1, D2, D3]
    assert got[1]["upside_n_tickets"] == 0 and got[1]["upside_pnl_yen"] == 0.0  # E15 only
    assert got[2]["cover_n_tickets"] == 0 and got[2]["cover_pnl_yen"] == 0.0  # upside only
    # an E15-only frame: the same days, the upside zero on each
    only = day_rows(module.day_portfolio(cover, upside.iloc[0:0], stake_yen=1000, cap_yen=3000))
    assert [r["race_date"] for r in only] == [D1, D2]
    assert all(r["upside_staked_yen"] == 0.0 and r["upside_n_tickets"] == 0 for r in only)
    assert [r["portfolio_pnl_yen"] for r in only] == [r["cover_pnl_yen"] for r in only]

    world_run = request.getfixturevalue("world_run")
    records = by_key(world_run)
    want_keys = {(side, *v) for side in SIDES for v in VARIANTS}
    assert set(records) == want_keys, sorted(set(records) ^ want_keys)
    assert len({r.variant for r in world_run.records}) == len(world_run.records)
    for variant in VARIANTS:
        want = RIGHT[variant]
        for side in SIDES:
            record = records[(side, *variant)]
            option = f"{FAMILY}/{record.variant}"
            row = world_run.rows.get(option)
            assert row is not None and not row.descriptive, option
            assert row.kind == KIND[side], (option, row.kind)
            expect = want.sides[side]
            if expect["return_per_100"] is None:
                assert variant == EMPTY and side == "upside", (variant, side)
                assert record.status == "failed", option
                assert "return_per_100" not in _metrics(record), option
                assert row.return_per_100 is None, option
                continue
            got = _metrics(record)
            assert record.status == "scored", option
            assert got["n_days"].value == len(want.days), (option, got["n_days"].value)
            for name in ("staked_yen", "returned_yen", "n_tickets", "n_skipped",
                         "max_drawdown_yen"):  # fmt: skip
                assert got[name].value == pytest.approx(expect[name], abs=1e-6), (option, name)
            assert got["return_per_100"].value == pytest.approx(expect["return_per_100"])
            assert row.return_per_100 == pytest.approx(expect["return_per_100"]), option
            assert got["pnl_sd_yen"].value == pytest.approx(expect["pnl_sd_yen"]), option
            for name in ("pnl_sd_yen", "max_drawdown_yen"):
                shown = world_run.rows.get(f"{option}/{name}")
                assert shown is not None and shown.descriptive, (option, name)
                assert shown.return_per_100 == pytest.approx(expect[name], abs=1e-6), (option, name)
    assert EMPTY in VARIANTS and records[("upside", *EMPTY)].status == "failed"


def test_the_per_day_difference_and_sd_ratio_match_hand_values(request):
    """Three synthetic days, at 1,000 yen and a 3,000 cap: the portfolio's daily P&L is -1,700,
    700 and -2,000, the upside alone's 31,000, 0 and -2,000. The per-day difference is their mean
    gap, -10,666.67 yen a day (an E15-only day counts the upside's 0), its race-day bootstrap
    bounds within the days' gaps (seeded), and the SD ratio 1,479.86 / 18,502.25 = 0.0800. A
    constant gap is its own bounds; a frame under two days has neither. In the run, every
    variant's portfolio record carries the reference's difference and ratio."""
    module = hd()
    cover, upside = tickets_frame(HAND_COVER), tickets_frame(HAND_UPSIDE, pool="QUINELLA")
    days = module.day_portfolio(cover, upside, stake_yen=1000, cap_yen=3000)
    port, up = [-1700.0, 700.0, -2000.0], [31000.0, 0.0, -2000.0]
    assert [float(x) for x in days["portfolio_pnl_yen"]] == port
    assert [float(x) for x in days["upside_pnl_yen"]] == up
    got = module.compare_days(days, seed=SEED, n_boot=N_BOOT)
    gaps = [-32700.0, 700.0, 0.0]
    assert got.n_days == 3
    assert got.diff_per_day_yen == pytest.approx(-32000.0 / 3)
    assert got.diff_per_day_yen == pytest.approx(statistics.fmean(gaps))
    assert got.sd_ratio == pytest.approx(statistics.stdev(port) / statistics.stdev(up))
    assert got.sd_ratio == pytest.approx(0.0799829582627667)
    assert got.ci_lo is not None and got.ci_hi is not None
    assert min(gaps) - 1e-9 <= got.ci_lo <= got.ci_hi <= max(gaps) + 1e-9, (got.ci_lo, got.ci_hi)
    assert got.ci_lo < got.ci_hi, "the bootstrap does not resample the days"
    same = module.compare_days(days, seed=SEED, n_boot=N_BOOT)
    assert (same.ci_lo, same.ci_hi) == (got.ci_lo, got.ci_hi), "the bootstrap is not seeded"

    # at 500 yen and a 2,000 cap the same tickets give other gaps
    days = module.day_portfolio(cover, upside, stake_yen=500, cap_yen=2000)
    got = module.compare_days(days, seed=SEED, n_boot=N_BOOT)
    port, up = [3150.0, 350.0, -1000.0], [15500.0, 0.0, -1000.0]
    assert got.diff_per_day_yen == pytest.approx(statistics.fmean([-12350.0, 350.0, 0.0]))
    assert got.sd_ratio == pytest.approx(statistics.stdev(port) / statistics.stdev(up))

    # a constant gap is its own bounds; one day has no bounds and no ratio
    flat = pd.DataFrame({"race_date": [D1, D2, D3, D4],
                         "portfolio_pnl_yen": [900.0, -100.0, 2400.0, 50.0],
                         "upside_pnl_yen": [400.0, -600.0, 1900.0, -450.0]})  # fmt: skip
    got = module.compare_days(flat, seed=SEED, n_boot=N_BOOT)
    assert got.diff_per_day_yen == pytest.approx(500.0)
    assert got.ci_lo == pytest.approx(500.0) and got.ci_hi == pytest.approx(500.0)
    assert got.sd_ratio == pytest.approx(1.0)
    one = module.compare_days(flat.iloc[:1], seed=SEED, n_boot=N_BOOT)
    assert one.n_days == 1 and one.diff_per_day_yen == pytest.approx(500.0)
    assert one.ci_lo is None and one.ci_hi is None and one.sd_ratio is None

    records = by_key(request.getfixturevalue("world_run"))
    for variant in VARIANTS:
        want = RIGHT[variant]
        got = _metrics(records[("portfolio", *variant)])
        expect = want.sides["portfolio"]
        diff = got["diff_per_day_yen"]
        assert diff.value == pytest.approx(expect["diff_per_day_yen"], abs=1e-6), variant
        if len(want.days) >= 2:
            assert diff.lo is not None and diff.hi is not None, variant
            assert min(want.diff) - 1e-6 <= diff.lo <= diff.hi <= max(want.diff) + 1e-6, variant
        if expect["sd_ratio"] is None:
            assert "sd_ratio" not in got, variant
        else:
            assert got["sd_ratio"].value == pytest.approx(expect["sd_ratio"]), variant
    assert sum(RIGHT[v].sides["portfolio"]["sd_ratio"] is not None for v in VARIANTS) >= 20


def test_only_ledgers_of_frozen_families_are_read(request, tmp_path, monkeypatch):
    """The run reads the E15 ledger and the plan ledger at their frozen spec hashes, the plan
    family the pointer named at freeze (v2 flat), and nothing else: not the same families under
    other hashes, not the frozen non-flat v2 family, not the frozen family the pointer names
    since, not a family never frozen, not a file that is no parquet (each planted to move every
    total), not another variant or a placebo twin of either family; nothing is re-scored. The
    freeze refuses while either source family is not frozen; a missing source ledger stops the
    run with nothing scored. The report is private, under out_dir."""
    module = hd()
    world_run = request.getfixturevalue("world_run")
    world = world_run.world
    allowed = {str(world.cover_path.resolve()), str(world.upside_path.resolve())}
    ledgers = str(world.ledgers.resolve())
    read = {p for p in world_run.read if p.startswith(ledgers)}
    assert read <= allowed, sorted(read - allowed)
    # the planted decoys would move every total: the run's equal the reference's
    records = by_key(world_run)
    for variant in VARIANTS:
        for side in SIDES:
            want = RIGHT[variant].sides[side]
            got = _metrics(records[(side, *variant)])
            if want["return_per_100"] is None:
                continue
            assert got["returned_yen"].value == pytest.approx(want["returned_yen"]), variant
    asked = set(world_run.posts.asked)
    assert asked and asked <= set(POSTS), "post times asked for races in no ledger"
    assert files_under(world_run.out_dir), "the run wrote no report under out_dir"

    # the freeze needs both sources frozen; the pointer's own flatness picks the plan family
    for case in ("cover", "upside"):
        root = tmp_path / case
        monkeypatch.setenv(DATA_VAR, str(root / "data"))
        world = build_world(root, freeze_cover=case != "cover",
                            freeze_upside=case != "upside", freeze_hedge=False)  # fmt: skip
        with pytest.raises((ValueError, RuntimeError)):
            module.freeze(world.registry)
        assert world.registry.frozen_spec_hash(FAMILY) is None, case

    # a source ledger missing at run time: nothing scored, a failed record
    root = tmp_path / "missing"
    monkeypatch.setenv(DATA_VAR, str(root / "data"))
    world = build_world(root)
    world.upside_path.unlink()
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        module.run_study(registry=world.registry, out_dir=root / "data" / "out",
                         post_times=PostTimes(), seed=SEED, n_boot=N_BOOT)  # fmt: skip
    statuses = [r.status for r in world.registry.records(FAMILY)]
    assert "scored" not in statuses and "failed" in statuses, statuses


@pytest.mark.parametrize("case", ("nothing-frozen", "frozen-with-another-spec", "command"))
def test_run_refuses_before_freeze(case, tmp_path, monkeypatch):
    """`run_study` refuses with FamilyNotFrozen unless FAMILY is frozen with its spec, before it
    reads a ledger or asks a post time: no record, no file. `horsetrack japan hedge-day run`
    before `freeze` stops with a message, writing nothing; the group has freeze and run."""
    module = hd()
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    if case == "command":
        from typer.testing import CliRunner

        from horsetrack.cli import app

        runner = CliRunner()
        shown = runner.invoke(app, ["japan", "hedge-day", "--help"])
        assert shown.exit_code == 0, shown.output
        plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", shown.output)
        assert {"freeze", "run"} <= set(re.findall(r"(?m)^\W*([a-z][a-z0-9-]*)\s", plain)), plain
        result = runner.invoke(app, ["japan", "hedge-day", "run"])
        assert result.exit_code != 0, result.output
        assert isinstance(result.exception, SystemExit), repr(result.exception)
        written = [p for p in files_under(data) if "registry" not in p.relative_to(data).parts]
        assert written == [], written
        registry = data / "registry" / "japan.jsonl"
        if registry.exists():
            held = Registry(registry, holdout_log=tmp_path / "holdout_log.jsonl")
            assert held.records(FAMILY) == []
        return

    world = build_world(tmp_path, freeze_hedge=False)
    if case == "frozen-with-another-spec":
        world.registry.freeze_family(FAMILY, {"family_id": FAMILY, "not": "the spec"})
    before = files_under(data)
    posts = PostTimes()
    read: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        read = _spy_reads(mp)

        def no_read(*args, **kwargs):
            raise Forbidden("a ledger was read before the freeze was checked")

        mp.setattr(bet_ledger, "read_ledgers", no_read)
        mp.setattr(pd, "read_parquet", no_read)
        with pytest.raises(module.FamilyNotFrozen):
            module.run_study(registry=world.registry, out_dir=data / "reports" / "hedge-day",
                             post_times=posts, seed=SEED, n_boot=N_BOOT)  # fmt: skip
    assert posts.asked == [], "a post time was asked before the freeze was checked"
    assert read == [], "a ledger was read before the freeze was checked"
    assert world.registry.records(FAMILY) == []
    assert files_under(data) == before, "a file was written before the freeze was checked"
