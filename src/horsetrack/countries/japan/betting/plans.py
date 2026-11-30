"""Cover and upside plans from model and crowd chances (ticket #815, epic #790).

A plan is one race's ticket set in one pool (WIN, PLACE, QUINELLA, BRACKET_QUINELLA): the cover,
the box of the top ``cover_n`` runners by model Win chance (singles for Win and Place, their
pairs for Quinella, the brackets of their pairs for Bracket quinella), plus the upside, every
combination whose model chance is at least ``k`` x its crowd chance. Combinations are tuples as
in ``betting.formations``: ``(h,)``, ``(a, b)`` a < b, brackets ``(x, y)`` x <= y.

``PLAN_GRID`` is the pre-registered grid of (pool, cover_n, k). Chances come from
``model_chances`` (the stacked Win vector through ``shadow_values.model_probabilities``) and
``crowd_chances`` (the projected board). Pure: no I/O. Nothing here names, sizes or places a
stake (D19).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from horsetrack.countries.japan.betting.formations import Combo, TicketSet
from horsetrack.countries.japan.board.snapshot import PLACE, WIN, RaceBoard
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.models.v0.shadow_values import (
    BRACKET_QUINELLA,
    QUINELLA,
    model_probabilities,
)

POOLS = (WIN, PLACE, QUINELLA, BRACKET_QUINELLA)
COVER_NS: dict[str, tuple[int | None, ...]] = {
    WIN: (None, 1, 2),
    PLACE: (None, 1, 2),
    QUINELLA: (None, 2, 3, 4),
    BRACKET_QUINELLA: (None, 2, 3, 4),
}
KS: tuple[float | None, ...] = (None, 1.1, 1.25, 1.5, 2.0)

Chances = dict[Combo, float]


@dataclass(frozen=True)
class PlanSpec:
    """One plan of the grid: the pool, the cover's size (None: no cover) and the upside's k
    (None: no upside)."""

    pool: str
    cover_n: int | None
    k: float | None


PLAN_GRID: tuple[PlanSpec, ...] = tuple(
    PlanSpec(pool, n, k)
    for pool in POOLS
    for n in COVER_NS[pool]
    for k in KS
    if (n, k) != (None, None)
)


def _check_pool(pool: str) -> None:
    if pool not in POOLS:
        raise ValueError(f"{pool!r} is not a plan pool ({', '.join(POOLS)})")


def _canon(combo: Iterable[int]) -> Combo:
    return tuple(sorted(int(h) for h in combo))


def _valid(pool: str, combo: Combo, starters: frozenset[int], runners: Mapping[int, int]) -> bool:
    """Whether ``combo`` can be bought with these runners: every horse runs, every bracket holds
    a runner, and ``(x, x)`` two of them."""
    if pool != BRACKET_QUINELLA:
        return len(set(combo)) == len(combo) and starters.issuperset(combo)
    x, y = combo
    return runners.get(x, 0) >= (2 if x == y else 1) and runners.get(y, 0) >= 1


def build_plan(
    spec: PlanSpec,
    *,
    model: Mapping[str, Mapping[Combo, float]],
    crowd: Mapping[str, Mapping[Combo, float]],
    starters: Iterable[int],
    brackets: Mapping[int, int],
) -> TicketSet | None:
    """The cover plus the upside of ``spec``, each combination once and sorted; None when empty.

    ``starters`` are the horse numbers that run (scratched runners left out) and ``brackets``
    maps horse -> bracket. The cover ranks the starters by ``model[WIN]``, ties to the lower
    horse number; starters without a model Win chance are not ranked. A combination in
    ``model[pool]`` is upside when it is in ``crowd[pool]`` too and model >= k x crowd.
    """
    pool = spec.pool
    _check_pool(pool)
    if spec.cover_n is not None and spec.cover_n < 1:
        raise ValueError(f"cover_n must be None or at least 1, got {spec.cover_n!r}")
    if spec.k is not None and not spec.k > 0:
        raise ValueError(f"k must be None or positive, got {spec.k!r}")
    running = frozenset(int(h) for h in starters)
    runners: dict[int, int] = {}
    for h in running:
        if h in brackets:
            runners[brackets[h]] = runners.get(brackets[h], 0) + 1

    chosen: set[Combo] = set()
    if spec.cover_n is not None:
        win = {int(c[0]): v for c, v in model[WIN].items()}
        ranked = sorted((h for h in running if h in win), key=lambda h: (-win[h], h))
        top = ranked[: spec.cover_n]
        if pool in (WIN, PLACE):
            chosen.update((h,) for h in top)
        elif pool == QUINELLA:
            chosen.update(itertools.combinations(sorted(top), 2))
        else:
            chosen.update(
                _canon((brackets[a], brackets[b]))
                for a, b in itertools.combinations(top, 2)
                if a in brackets and b in brackets
            )
    if spec.k is not None:
        theirs = {_canon(c): v for c, v in crowd.get(pool, {}).items()}
        for c, v in model.get(pool, {}).items():
            key = _canon(c)
            if key in theirs and v >= spec.k * theirs[key]:
                chosen.add(key)

    combos = sorted(c for c in chosen if _valid(pool, c, running, runners))
    return TicketSet(pool, tuple(combos)) if combos else None


def _normalised_inverse(odds: Mapping[Combo, float]) -> Chances:
    total = math.fsum(1.0 / o for o in odds.values())
    return {c: (1.0 / o) / total for c, o in odds.items()}


def crowd_chances(pool: str, projected_board: RaceBoard, ordering: OrderingFit | None) -> Chances:
    """The crowd's chance of each combination on the projected board.

    Win, Quinella and Bracket quinella: the pool's own 1/odds normalised to sum 1. Place: the
    ordering on the Win q (normalised 1/Win odds) of the runners still priced, the places paid
    for the field at the start of sales (priced plus scratched: JRA fixes the places then, as
    ``model_chances`` takes them); the board's Place range never enters. No ordering, or under
    three runners priced: no Place chances.
    """
    _check_pool(pool)
    board = projected_board
    if pool == QUINELLA:
        return _normalised_inverse(board.quinella)
    if pool == BRACKET_QUINELLA:
        return _normalised_inverse(board.bracket)
    q = _normalised_inverse({(h,): o for h, o in board.win.items()})
    if pool == WIN:
        return q
    drawn = len(set(board.win) | set(board.scratched))
    every = model_probabilities({c[0]: v for c, v in q.items()}, ordering, starters=drawn)
    return {(int(h),): v for h, v in every.get(PLACE, {}).items()}


def model_chances(
    pool: str,
    p: Mapping[int, float],
    ordering: OrderingFit | None,
    *,
    starters: int,
    brackets: Mapping[int, int],
) -> Chances:
    """The pool's entry of ``shadow_values.model_probabilities`` with its text keys as tuples.

    ``starters`` is the runners at the start of sales (it fixes the places Place pays), not the
    horse numbers ``build_plan`` takes.
    """
    _check_pool(pool)
    every = model_probabilities(p, ordering, brackets=brackets, starters=starters)
    return {tuple(int(h) for h in text.split(",")): v for text, v in every.get(pool, {}).items()}
