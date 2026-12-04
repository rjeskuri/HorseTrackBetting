"""Ticket #1029: the same-race hedge, E15's Place cover plus an upside around the favourite.

Contract pinned here, in ``horsetrack.countries.japan.betting.hedge`` (pure: no I/O, nothing sizes
or places a stake):

Pools and the grid
- ``QUINELLA == "QUINELLA"``, ``WIDE == "QUINELLA_PLACE"`` (the Wide pool's code in jra.yaml,
  ``board.snapshot.WIDE`` and ``shadow_values.model_probabilities``' key) and
  ``FORECAST == "FORECAST"``; ``UPSIDE_POOLS == (QUINELLA, WIDE, FORECAST)``;
  ``KS == (1.1, 1.25, 1.5, 2.0)``.
- ``HedgeSpec(upside_pool: str, k: float)``, a frozen dataclass; ``HEDGE_GRID``: the 12 HedgeSpecs
  UPSIDE_POOLS x KS, each once.

The plan
- ``HedgePlan``: a frozen dataclass with ``cover: TicketSet`` and ``upside: TicketSet | None``,
  ``TicketSet`` being ``betting.formations.TicketSet`` whose combinations are tuples of ints in
  ascending order.
- ``build_hedge(spec, *, board, model, crowd, starters) -> HedgePlan | None``:
  - ``board`` a ``RaceBoard`` (the projected board); only ``board.win`` is read. Its runners are
    ranked by ascending Win price, ties to the lower horse number (as ``predicted_final._e15``).
  - E15 fires when at least three runners are priced and the favourite (rank 1) is at or under
    1.5. When it does not fire: None, whatever the chances. When it fires the plan is never None.
  - The cover: Place on ranks 2 and 3, ``TicketSet("PLACE", ((a,), (b,)))`` with a < b: exactly
    the tickets #798's rule ``e15:PLACE:ranks2-3:fav-le1.5`` buys on the same board.
  - The upside: ``model`` and ``crowd`` map pool -> {combination: chance} as ``plans.build_plan``
    takes them; only ``model[spec.upside_pool]`` and ``crowd[spec.upside_pool]`` are read (a pool
    missing from either gives no upside). A combination is bought when it holds the favourite and
    one other horse of ``starters`` (the horse numbers that run), both chances hold it, and model
    >= k x crowd. Quinella and Wide combinations are the ascending pair (a, b); Forecast's are
    ordered (first, second): (fav, x) and (x, fav) are each read and bought on their own chances.
    ``upside`` is ``TicketSet(spec.upside_pool, <bought combinations ascending>)``, or None when
    nothing qualifies: the plan is then the cover alone, ``HedgePlan(cover, None)``.
- ``wide_chances(p, ordering, *, starters) -> dict[tuple[int, int], float]``: the Wide chances of
  ``shadow_values.model_probabilities(p, ordering, starters=starters)`` with their "a,b" keys as
  (a, b) tuples, a < b: P(a and b both finish in the first three) under the ordering fit's
  discounted Harville finishes on ``p`` renormalised; ``starters`` the runners at the start of
  sales (Wide is sold from four). Empty without an ordering fit, with fewer than three runners in
  ``p`` or when Wide is not sold for ``starters``.

`betting.plans` is untouched: ``PLAN_GRID``, ``POOLS``, ``KS`` and ``COVER_NS`` keep their values,
and the plan families frozen on them (#816's v1 and #835's v2) keep their spec hashes.

Every expected value is derived here from the inputs (``ref_hedge``, ``ref_wide``); boards and
chances are made up.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import itertools
import math
import sys
from collections.abc import Iterator, Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.betting.formations import TicketSet
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.models.v0.shadow_values import model_probabilities
from horsetrack.countries.japan.research import predicted_final as pf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from day_cap_support import legacy_hash  # noqa: E402

QUINELLA, WIDE, FORECAST, PLACE = "QUINELLA", "QUINELLA_PLACE", "FORECAST", "PLACE"
UPSIDE_POOLS = (QUINELLA, WIDE, FORECAST)
KS = (1.1, 1.25, 1.5, 2.0)
E15_RULE = "e15:PLACE:ranks2-3:fav-le1.5"
# #816's and #835's frozen plan families (docs/experiments/ensemble-c4-v2-japan.md names v2's)
PLANS_V1_HASH = "313e40a354cdb779a4643e68144c9c4cce1764fa081a7f0dc20fa9a566982f2e"
PLANS_V2_HASH = "1574d11c6532183a1c1a5a53822d45ed1991853ae6831c094888887e4cba9c62"


def hedge():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.betting import hedge as module

    return module


def board(win: Mapping[int, float], scratched=()) -> RaceBoard:
    at = datetime(2020, 2, 15, 3, 0, tzinfo=timezone.utc)
    return RaceBoard(
        race_id="jra:2020-02-15:NAK:07",
        post_utc=at + timedelta(minutes=11),
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(win),
        place={},
        wide={},
        totals={},
        scratched=frozenset(scratched),
    )


def race_for(b: RaceBoard):
    return pf.RaceInput(
        race_id=b.race_id,
        race_date=date(2020, 2, 15),
        meeting_id="jra:2020-02-15:NAK",
        race_class="MAIDEN",
        surface="turf",
        boards={11: b},
        final=None,
        paid=pd.DataFrame(columns=["race_id", "pool", "combination", "dividend", "is_refund"]),
    )


def plan_of(spec_pool: str, k: float, win, model=None, crowd=None, starters=None, scratched=()):
    module = hedge()
    b = board(win, scratched)
    return module.build_hedge(
        module.HedgeSpec(spec_pool, k),
        board=b,
        model=model or {},
        crowd=crowd or {},
        starters=sorted(win) if starters is None else starters,
    )


def shown(plan) -> tuple | None:
    """A plan as (cover combinations, upside pool, upside combinations); None for no plan."""
    if plan is None:
        return None
    cover = plan.cover
    assert isinstance(cover, TicketSet) and cover.pool == PLACE, cover
    up = plan.upside
    if up is not None:
        assert isinstance(up, TicketSet), up
        assert len(up.combinations) > 0, "an empty upside is None"
    return (
        tuple(tuple(int(h) for h in c) for c in cover.combinations),
        None if up is None else up.pool,
        None if up is None else tuple(tuple(int(h) for h in c) for c in up.combinations),
    )


# --------------------------------------------------------------------------- the reference


def ranked(win: Mapping[int, float]) -> list[int]:
    return sorted(win, key=lambda h: (win[h], h))


def ref_hedge(pool: str, k: float, win, model, crowd, starters) -> tuple | None:
    """The hedge written out from the contract (the module docstring)."""
    order = ranked(win)
    if len(order) < 3 or win[order[0]] > 1.5:
        return None
    fav = order[0]
    cover = tuple(sorted(((order[1],), (order[2],))))
    mine, theirs = model.get(pool), crowd.get(pool)
    bought = []
    if mine is not None and theirs is not None:
        for combo, m in mine.items():
            combo = tuple(int(h) for h in combo)
            if len(combo) != 2 or fav not in combo or combo[0] == combo[1]:
                continue
            other = combo[1] if combo[0] == fav else combo[0]
            if other not in starters or fav not in starters or combo not in theirs:
                continue
            if pool != FORECAST and combo != tuple(sorted(combo)):
                continue
            if m >= k * theirs[combo]:
                bought.append(combo)
    upside = tuple(sorted(set(bought))) or None
    return cover, None if upside is None else pool, upside


# --------------------------------------------------------------------------- the grid


def test_the_hedge_grid_is_three_upside_pools_by_four_ks():
    """HEDGE_GRID holds the 12 specs {QUINELLA, WIDE, FORECAST} x k in {1.1, 1.25, 1.5, 2.0}."""
    module = hedge()
    assert (module.QUINELLA, module.WIDE, module.FORECAST) == (QUINELLA, WIDE, FORECAST)
    assert tuple(module.UPSIDE_POOLS) == UPSIDE_POOLS
    assert tuple(module.KS) == KS
    grid = list(module.HEDGE_GRID)
    keys = [(s.upside_pool, round(float(s.k), 6)) for s in grid]
    assert len(keys) == 12 and len(set(keys)) == 12, keys
    assert set(keys) == {(p, k) for p in UPSIDE_POOLS for k in KS}
    assert module.HedgeSpec(QUINELLA, 1.25) in grid


# --------------------------------------------------------------------------- the hedge


def test_hedge_is_e15_cover_plus_favourite_pairs_above_k_times_the_crowd():
    """The ticket's hand example: Win board {1: 1.3, 2: 4.0, 3: 6.0, 4: 9.0, 5: 15.0}, model
    Quinella {(1,2): .30, (1,3): .10, (1,4): .08, (1,5): .02}, crowd {(1,2): .25, (1,3): .12,
    (1,4): .05, (1,5): .03}: at k 1.25 the cover is Place on 2 and 3 and the upside (1, 4). Then
    every k, the same chances as Wide, pairs without the favourite or with a non-starter, other
    favourites, and a seeded table of boards and chances against the written-out reference."""
    module = hedge()
    win = {1: 1.3, 2: 4.0, 3: 6.0, 4: 9.0, 5: 15.0}
    model = {(1, 2): 0.30, (1, 3): 0.10, (1, 4): 0.08, (1, 5): 0.02}
    crowd = {(1, 2): 0.25, (1, 3): 0.12, (1, 4): 0.05, (1, 5): 0.03}

    got = plan_of(QUINELLA, 1.25, win, {QUINELLA: model}, {QUINELLA: crowd})
    assert isinstance(got, module.HedgePlan), got
    assert got.cover == TicketSet(PLACE, ((2,), (3,)))
    assert got.upside == TicketSet(QUINELLA, ((1, 4),))

    # every k: model / crowd is 1.2 for (1,2), 0.83 for (1,3), 1.6 for (1,4), 0.67 for (1,5)
    want = {1.1: ((1, 2), (1, 4)), 1.25: ((1, 4),), 1.5: ((1, 4),), 2.0: None}
    for k, upside in want.items():
        for pool in (QUINELLA, WIDE):
            plan = plan_of(pool, k, win, {pool: model}, {pool: crowd})
            assert shown(plan) == (((2,), (3,)), None if upside is None else pool, upside), (
                pool,
                k,
            )
    # E15 fires but nothing beats the crowd: the cover alone, not no plan
    assert shown(plan_of(QUINELLA, 2.0, win, {QUINELLA: model}, {QUINELLA: crowd})) == (
        ((2,), (3,)),
        None,
        None,
    )

    # only the spec's pool is read: Wide chances that would buy (1,2) and (1,5) do not move a
    # Quinella hedge, and a pool missing from either side buys nothing
    decoy_m = {(1, 2): 0.9, (1, 5): 0.9, (1, 4): 0.01}
    decoy_c = {(1, 2): 0.1, (1, 5): 0.1, (1, 4): 0.5}
    both_m, both_c = {QUINELLA: model, WIDE: decoy_m}, {QUINELLA: crowd, WIDE: decoy_c}
    assert plan_of(QUINELLA, 1.25, win, both_m, both_c).upside == TicketSet(QUINELLA, ((1, 4),))
    assert plan_of(WIDE, 1.25, win, both_m, both_c).upside == TicketSet(WIDE, ((1, 2), (1, 5)))
    assert plan_of(QUINELLA, 1.1, win, {QUINELLA: model}, {}).upside is None
    assert plan_of(QUINELLA, 1.1, win, {}, {QUINELLA: crowd}).upside is None

    # a pair without the favourite, a pair whose other horse does not run, a pair the crowd does
    # not price: never bought however far above the crowd
    m = {**model, (2, 3): 0.40, (1, 6): 0.20, (1, 5): 0.9}
    c = {**crowd, (2, 3): 0.01, (1, 6): 0.01}
    c.pop((1, 5))
    assert plan_of(QUINELLA, 1.1, win, {QUINELLA: m}, {QUINELLA: c}).upside == TicketSet(
        QUINELLA, ((1, 2), (1, 4))
    )

    # the favourite is the shortest price, not horse 1; ties go to the lower number
    v = {1: 6.0, 2: 9.0, 3: 1.4, 4: 4.0, 5: 15.0}
    mv = {(1, 3): 0.10, (2, 3): 0.30, (3, 4): 0.30, (3, 5): 0.05, (1, 2): 0.9}
    cv = {(1, 3): 0.05, (2, 3): 0.10, (3, 4): 0.29, (3, 5): 0.01, (1, 2): 0.1}
    assert shown(plan_of(QUINELLA, 1.25, v, {QUINELLA: mv}, {QUINELLA: cv})) == (
        ((1,), (4,)),
        QUINELLA,
        ((1, 3), (2, 3), (3, 5)),
    )
    tie = {4: 1.4, 2: 1.4, 9: 3.0, 6: 5.0}
    mt = {(2, 4): 0.5, (2, 9): 0.2, (4, 9): 0.2, (2, 6): 0.01}
    ct = {(2, 4): 0.1, (2, 9): 0.1, (4, 9): 0.1, (2, 6): 0.1}
    assert shown(plan_of(WIDE, 1.5, tie, {WIDE: mt}, {WIDE: ct})) == (
        ((4,), (9,)),
        WIDE,
        ((2, 4), (2, 9)),
    )

    # a seeded table: every spec of the grid on boards and chances that change the answer
    checked = bought = cover_only = 0
    for win, model, crowd, starters in _cases():
        for spec in module.HEDGE_GRID:
            want = ref_hedge(spec.upside_pool, spec.k, win, model, crowd, starters)
            got = shown(
                module.build_hedge(
                    spec, board=board(win), model=model, crowd=crowd, starters=starters
                )
            )
            assert got == want, (spec, win, want, got)
            checked += want is not None
            bought += want is not None and want[2] is not None
            cover_only += want is not None and want[2] is None
    assert checked >= 300 and bought >= 150 and cover_only >= 100, (checked, bought, cover_only)


def _cases() -> Iterator[tuple]:
    """Seeded boards (ties, unpriced numbers, favourites around 1.5) with chances for each pool:
    some pairs hold the favourite and some do not, some name a non-starter, some pools are
    missing on one side; no model / crowd ratio sits within 1e-6 of a k."""
    rng = np.random.default_rng(1029)
    prices = (1.1, 1.2, 1.3, 1.4, 1.45, 1.5, 1.5, 1.55, 1.7, 2.5, 3.0, 3.0, 4.5, 7.0, 12.0, 30.0)
    for _ in range(120):
        n = int(rng.integers(3, 11))
        numbers = sorted(rng.choice(np.arange(1, 17), size=n, replace=False).tolist())
        win = {int(h): float(rng.choice(prices)) for h in numbers}
        win[min(win, key=lambda h: (win[h], h))] = float(rng.choice((1.2, 1.3, 1.4, 1.5, 1.6)))
        extra = int(rng.choice([h for h in range(1, 19) if h not in win]))
        horses = [*win, extra]
        model: dict[str, dict] = {}
        crowd: dict[str, dict] = {}
        for pool in UPSIDE_POOLS:
            combos = list(itertools.permutations(horses, 2))
            if pool != FORECAST:
                combos = [c for c in combos if c[0] < c[1]]
            keep = rng.random(len(combos)) < 0.6
            m, c = {}, {}
            for combo, kept in zip(combos, keep, strict=True):
                if not kept:
                    continue
                crowd_p = float(rng.uniform(0.01, 0.3))
                ratio = float(rng.choice((0.6, 0.95, 1.05, 1.17, 1.3, 1.42, 1.6, 1.9, 2.2, 3.0)))
                assert all(abs(ratio - k) > 1e-6 for k in KS)
                m[combo] = crowd_p * ratio
                if rng.random() < 0.9:
                    c[combo] = crowd_p
            side = rng.random()
            if side > 0.1:
                model[pool] = m
            if side < 0.9:
                crowd[pool] = c
        starters = sorted(win)
        yield win, model, crowd, starters


def _boards() -> Iterator[RaceBoard]:
    """Hand-built edge boards, then seeded ones: favourites at, just over and far over 1.5,
    fields of 0 to 12, ties at every rank, unpriced numbers."""
    yield board({1: 1.4, 2: 3.5, 3: 5.0, 4: 8.0, 5: 20.0})
    yield board({1: 1.5, 2: 3.5, 3: 5.0})  # exactly 1.5, exactly three priced
    yield board({1: 1.51, 2: 3.5, 3: 5.0, 4: 6.0})
    yield board({1: 1.2, 2: 4.0})  # two runners
    yield board({1: 1.2, 2: 4.0}, scratched={3, 4, 5})  # three drawn, two priced
    yield board({1: 1.2})
    yield board({})
    yield board({1: 1.4, 2: 1.4, 3: 5.0, 4: 7.0})
    yield board({1: 1.3, 2: 4.0, 3: 4.0, 4: 6.0})
    yield board({1: 6.0, 2: 4.0, 3: 1.3, 4: 4.0, 5: 4.0})
    yield board({2: 1.45, 5: 6.0, 7: 3.2, 9: 11.0}, scratched={1, 3})
    yield board({3: 1.1, 8: 2.5, 11: 2.5}, scratched={1, 2})
    rng = np.random.default_rng(713)
    prices = (1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.0, 4.5, 4.5, 7.0, 12.0, 30.0)
    for _ in range(300):
        n = int(rng.integers(0, 13))
        numbers = sorted(rng.choice(np.arange(1, 17), size=n, replace=False).tolist())
        yield board({int(h): float(rng.choice(prices)) for h in numbers})


def test_no_hedge_when_e15_does_not_fire():
    """The cover rule is E15: on every board the hedge is None exactly when #798's rule
    `e15:PLACE:ranks2-3:fav-le1.5` buys nothing (a favourite over 1.5, fewer than three runners
    priced), whatever the chances; otherwise its cover is that rule's tickets."""
    module = hedge()
    fired = idle = 0
    for b in _boards():
        e15 = pf.select(E15_RULE, b, race=race_for(b))
        # every pair around every horse rates far above the crowd: only E15 can stop the hedge
        horses = sorted(b.win)
        pairs = {c: 0.5 for c in itertools.combinations(horses, 2)}
        ordered = {c: 0.5 for c in itertools.permutations(horses, 2)}
        model = {QUINELLA: pairs, WIDE: pairs, FORECAST: ordered}
        low = {
            QUINELLA: dict.fromkeys(pairs, 0.01),
            WIDE: dict.fromkeys(pairs, 0.01),
            FORECAST: dict.fromkeys(ordered, 0.01),
        }
        for spec in module.HEDGE_GRID:
            plan = module.build_hedge(spec, board=b, model=model, crowd=low, starters=horses)
            if e15 is None:
                assert plan is None, (b.win, spec, plan)
            else:
                assert plan is not None and plan.cover == e15, (b.win, spec, e15, plan)
                assert plan.upside is not None and plan.upside.pool == spec.upside_pool
        fired, idle = fired + (e15 is not None), idle + (e15 is None)
    assert fired >= 60 and idle >= 60, (fired, idle)

    # the hand edges, with chances that would buy every pair around the favourite
    m = {QUINELLA: {(1, 2): 0.9, (1, 3): 0.9}}
    c = {QUINELLA: {(1, 2): 0.1, (1, 3): 0.1}}
    assert plan_of(QUINELLA, 1.1, {1: 1.51, 2: 3.5, 3: 5.0, 4: 6.0}, m, c) is None
    assert plan_of(QUINELLA, 1.1, {1: 1.6, 2: 1.7, 3: 5.0}, m, c) is None
    assert plan_of(QUINELLA, 1.1, {1: 1.2, 2: 4.0}, m, c, scratched={3}) is None
    assert plan_of(QUINELLA, 1.1, {}, m, c) is None
    at = plan_of(QUINELLA, 1.1, {1: 1.5, 2: 3.5, 3: 5.0}, m, c)
    assert shown(at) == (((2,), (3,)), QUINELLA, ((1, 2), (1, 3))), "1.5 itself fires"


def test_forecast_upside_takes_both_orders_around_the_favourite():
    """Forecast (exacta) combinations are ordered: (fav, x) and (x, fav) are each bought on their
    own model and crowd chances, kept in finishing order, never folded into one pair; ordered
    pairs without the favourite are never bought."""
    assert hedge().FORECAST == FORECAST
    win = {1: 1.3, 2: 4.0, 3: 6.0, 4: 9.0, 5: 15.0}
    model = {
        (1, 2): 0.20, (2, 1): 0.06, (1, 3): 0.05, (3, 1): 0.032, (1, 4): 0.021, (4, 1): 0.025,
        (2, 3): 0.5, (3, 2): 0.5,
    }  # fmt: skip
    crowd = {
        (1, 2): 0.15, (2, 1): 0.05, (1, 3): 0.06, (3, 1): 0.02, (1, 4): 0.01, (4, 1): 0.024,
        (2, 3): 0.1, (3, 2): 0.1,
    }  # fmt: skip
    # model / crowd: (1,2) 1.33, (2,1) 1.2, (1,3) 0.83, (3,1) 1.6, (1,4) 2.1, (4,1) 1.04
    want = {
        1.1: ((1, 2), (1, 4), (2, 1), (3, 1)),
        1.25: ((1, 2), (1, 4), (3, 1)),
        1.5: ((1, 4), (3, 1)),
        2.0: ((1, 4),),
    }
    for k, combos in want.items():
        plan = plan_of(FORECAST, k, win, {FORECAST: model}, {FORECAST: crowd})
        assert plan.cover == TicketSet(PLACE, ((2,), (3,))), k
        assert plan.upside == TicketSet(FORECAST, combos), (k, plan.upside)
    # (x, fav) and (fav, x) read their own chances: swapping one side's orders moves the picks
    swapped = {(b, a): v for (a, b), v in crowd.items()}
    plan = plan_of(FORECAST, 1.25, win, {FORECAST: model}, {FORECAST: swapped})
    ref = ref_hedge(FORECAST, 1.25, win, {FORECAST: model}, {FORECAST: swapped}, sorted(win))
    assert shown(plan) == ref and ref[2] != want[1.25], (shown(plan), ref)
    # a favourite that is not horse 1: both orders around it
    v = {1: 5.0, 2: 1.2, 3: 3.0, 4: 8.0}
    mv = {(2, 1): 0.32, (1, 2): 0.1, (2, 3): 0.05, (3, 2): 0.2, (1, 3): 0.9}
    cv = {(2, 1): 0.2, (1, 2): 0.05, (2, 3): 0.06, (3, 2): 0.1, (1, 3): 0.01}
    assert plan_of(FORECAST, 1.5, v, {FORECAST: mv}, {FORECAST: cv}).upside == TicketSet(
        FORECAST, ((1, 2), (2, 1), (3, 2))
    )


# --------------------------------------------------------------------------- Wide chances


def ref_wide(p: Mapping[int, float], lambdas: tuple[float, float], places: int) -> dict:
    """P(a and b both in the first `places`) by summing the discounted Harville ordered finishes
    written out: P(i, j, k) = p_i * w2_j / (W2 - w2_i) * w3_k / (W3 - w3_i - w3_j), w = p^lambda."""
    horses = sorted(p)
    total = math.fsum(p.values())
    q = {h: p[h] / total for h in horses}
    w2 = {h: q[h] ** lambdas[0] for h in horses}
    w3 = {h: q[h] ** lambdas[1] for h in horses}
    s2, s3 = math.fsum(w2.values()), math.fsum(w3.values())
    out = {pair: 0.0 for pair in itertools.combinations(horses, 2)}
    for i, j, k in itertools.permutations(horses, 3):
        prob = q[i] * w2[j] / (s2 - w2[i]) * w3[k] / (s3 - w3[i] - w3[j])
        top = (i, j, k)[:places]
        for a, b in itertools.combinations(sorted(top), 2):
            out[(a, b)] += prob
    return out


def test_wide_chances_come_from_the_ordering_on_the_win_chances():
    """`wide_chances(p, ordering, starters=n)` is P(both in the first three) from the ordering
    fit's discounted Harville finishes on p renormalised, keyed by the ascending pair, and is
    `shadow_values.model_probabilities`' Wide entry; nothing without an ordering, with under three
    runners, or when Wide is not sold for the starters at the start of sales."""
    module = hedge()
    rng = np.random.default_rng(1029)
    fits = (
        OrderingFit("discounted_harville", (1.0, 1.0), "plain", 100),
        OrderingFit("discounted_harville", (0.70, 0.55), "flat", 100),
        OrderingFit("discounted_harville", (1.35, 0.80), "steep", 100),
    )
    checked = 0
    for n in (3, 4, 5, 7, 9, 12):
        numbers = sorted(rng.choice(np.arange(1, 19), size=n, replace=False).tolist())
        raw = {int(h): float(v) for h, v in zip(numbers, rng.gamma(1.5, 1.0, n), strict=True)}
        for fit in fits:
            got = module.wide_chances(raw, fit, starters=max(n, 4))
            want = ref_wide(raw, fit.lambdas, 3)
            assert set(got) == set(want), (n, fit.fit_id)
            for pair, value in want.items():
                assert isinstance(pair, tuple) and pair[0] < pair[1]
                assert got[pair] == pytest.approx(value, rel=1e-9, abs=1e-12), (n, fit, pair)
            assert math.fsum(got.values()) == pytest.approx(3.0, rel=1e-9), "three pairs place"
            shadow = model_probabilities(raw, fit, starters=max(n, 4))[WIDE]
            assert {tuple(int(h) for h in k.split(",")): v for k, v in shadow.items()} == (
                pytest.approx(got)
            )
            checked += 1
    assert checked == 18
    # the fits differ: the ordering is read, not a fixed Harville
    p = {1: 0.5, 2: 0.2, 3: 0.15, 4: 0.1, 5: 0.05}
    a = module.wide_chances(p, fits[0], starters=5)
    b = module.wide_chances(p, fits[2], starters=5)
    assert abs(a[(1, 2)] - b[(1, 2)]) > 1e-3, (a[(1, 2)], b[(1, 2)])
    # renormalised: a scaled p gives the same chances
    scaled = module.wide_chances({h: 7.0 * v for h, v in p.items()}, fits[1], starters=5)
    assert scaled == pytest.approx(module.wide_chances(p, fits[1], starters=5))
    # Wide is sold from four at the start of sales: three priced of five drawn is sold, and
    # then every pair of the three places
    three = {2: 0.6, 5: 0.3, 9: 0.1}
    assert module.wide_chances(three, fits[0], starters=3) == {}
    sold = module.wide_chances(three, fits[0], starters=5)
    assert sold == pytest.approx({(2, 5): 1.0, (2, 9): 1.0, (5, 9): 1.0})
    assert module.wide_chances({1: 0.7, 2: 0.3}, fits[0], starters=6) == {}
    assert module.wide_chances(p, None, starters=5) == {}


# --------------------------------------------------------------------------- the plan families


def test_plan_grid_and_pools_are_unchanged():
    """With the hedge loaded and every spec built, #815's grid and pools hold their values and
    the plan families frozen on them keep their spec hashes (#1162: a new body less its
    research_day_cap_yen record): the hedge adds no plan."""
    module = hedge()
    win = {1: 1.3, 2: 4.0, 3: 6.0, 4: 9.0, 5: 15.0}
    m = {QUINELLA: {(1, 2): 0.5}, WIDE: {(1, 2): 0.5}, FORECAST: {(1, 2): 0.5, (2, 1): 0.5}}
    c = {QUINELLA: {(1, 2): 0.1}, WIDE: {(1, 2): 0.1}, FORECAST: {(1, 2): 0.1, (2, 1): 0.1}}
    for spec in module.HEDGE_GRID:
        assert module.build_hedge(spec, board=board(win), model=m, crowd=c, starters=sorted(win))
    from horsetrack.countries.japan.research import plans_run

    assert plans.POOLS == ("WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA")
    assert plans.KS == (None, 1.1, 1.25, 1.5, 2.0)
    assert plans.COVER_NS == {
        "WIN": (None, 1, 2),
        "PLACE": (None, 1, 2),
        "QUINELLA": (None, 2, 3, 4),
        "BRACKET_QUINELLA": (None, 2, 3, 4),
    }
    want = tuple(
        plans.PlanSpec(pool, n, k)
        for pool, ns in (
            ("WIN", (None, 1, 2)),
            ("PLACE", (None, 1, 2)),
            ("QUINELLA", (None, 2, 3, 4)),
            ("BRACKET_QUINELLA", (None, 2, 3, 4)),
        )
        for n in ns
        for k in (None, 1.1, 1.25, 1.5, 2.0)
        if (n, k) != (None, None)
    )
    assert plans.PLAN_GRID == want and len(want) == 66
    assert not any(isinstance(s, plans.PlanSpec) for s in module.HEDGE_GRID)
    assert legacy_hash(plans_run.family_spec()) == PLANS_V1_HASH
    assert legacy_hash(plans_run.family_spec(**plans_run.V2)) == PLANS_V2_HASH
