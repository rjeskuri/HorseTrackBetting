"""The same-race hedge: E15's Place cover plus an upside around the favourite (#1029, epic #1022).

The cover is E15, #798's rule `e15:PLACE:ranks2-3:fav-le1.5`: the board's runners ranked by
ascending Win price (ties to the lower horse number); when at least three are priced and the
favourite is at or under 1.5, Place on ranks 2 and 3. The upside, in one pool of
``UPSIDE_POOLS``, is every pair holding the favourite and another starter whose model chance is at
least k x the crowd's: Quinella and Wide pairs ascending, Forecast (exacta) pairs in finishing
order, (fav, x) and (x, fav) each on its own chances. ``HEDGE_GRID`` is the pre-registered grid.

Chances are keyed as ``betting.plans`` keys them; ``wide_chances`` gives the Wide ones from
``shadow_values.model_probabilities``. Pure: no I/O. Nothing here names, sizes or places a stake
(D19); ``betting.plans``' grid and pools are not touched.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from horsetrack.countries.japan.betting.formations import Combo, TicketSet
from horsetrack.countries.japan.board.snapshot import PLACE, WIDE, RaceBoard
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.models.v0.shadow_values import (
    FORECAST,
    QUINELLA,
    model_probabilities,
)

UPSIDE_POOLS = (QUINELLA, WIDE, FORECAST)
KS = (1.1, 1.25, 1.5, 2.0)
E15_FAV_MAX = 1.5  # #83's step 2, as predicted_final._e15: behind a favourite at or under 1.5


@dataclass(frozen=True)
class HedgeSpec:
    """One hedge of the grid: the upside's pool and its k (model >= k x crowd)."""

    upside_pool: str
    k: float


HEDGE_GRID: tuple[HedgeSpec, ...] = tuple(HedgeSpec(pool, k) for pool in UPSIDE_POOLS for k in KS)


@dataclass(frozen=True)
class HedgePlan:
    """One race's hedge: E15's Place cover and the upside (None when nothing qualifies)."""

    cover: TicketSet
    upside: TicketSet | None


def e15(win: Mapping[int, float]) -> tuple[int, tuple[int, int]] | None:
    """(favourite, (rank 2, rank 3)) when E15 fires on the Win prices `win`, else None."""
    ranked = sorted(win, key=lambda h: (win[h], h))
    if len(ranked) < 3 or win[ranked[0]] > E15_FAV_MAX:
        return None
    return int(ranked[0]), (int(ranked[1]), int(ranked[2]))


def build_hedge(
    spec: HedgeSpec,
    *,
    board: RaceBoard,
    model: Mapping[str, Mapping[Combo, float]],
    crowd: Mapping[str, Mapping[Combo, float]],
    starters: Iterable[int],
) -> HedgePlan | None:
    """The hedge `spec` buys on `board` (module docstring); None when E15 does not fire.

    Only ``board.win`` and the spec's pool of `model` and `crowd` are read; `starters` are the
    horse numbers that run. A pair is bought when both chances hold it and model >= k x crowd.
    """
    if spec.upside_pool not in UPSIDE_POOLS:
        raise ValueError(f"{spec.upside_pool!r} is not an upside pool ({', '.join(UPSIDE_POOLS)})")
    fired = e15(board.win)
    if fired is None:
        return None
    fav, (second, third) = fired
    cover = TicketSet(PLACE, tuple(sorted(((second,), (third,)))))
    mine, theirs = model.get(spec.upside_pool), crowd.get(spec.upside_pool)
    running = {int(h) for h in starters}
    bought: list[Combo] = []
    if mine is not None and theirs is not None and fav in running:
        for other in sorted(running - {fav}):
            if spec.upside_pool == FORECAST:
                combos: tuple[Combo, ...] = ((fav, other), (other, fav))
            else:
                combos = (tuple(sorted((fav, other))),)
            for combo in combos:
                m, c = mine.get(combo), theirs.get(combo)
                if m is not None and c is not None and m >= spec.k * c:
                    bought.append(combo)
    upside = TicketSet(spec.upside_pool, tuple(sorted(bought))) if bought else None
    return HedgePlan(cover, upside)


def wide_chances(
    p: Mapping[int, float], ordering: OrderingFit | None, *, starters: int
) -> dict[Combo, float]:
    """P(a and b both in the first three) keyed (a, b), a < b: the Wide entry of
    ``shadow_values.model_probabilities(p, ordering, starters=starters)``, `starters` the runners
    at the start of sales. Empty without an ordering fit, under three runners in `p`, or when Wide
    is not sold for `starters`."""
    every = model_probabilities(p, ordering, starters=starters)
    return {tuple(int(h) for h in text.split(",")): v for text, v in every.get(WIDE, {}).items()}
