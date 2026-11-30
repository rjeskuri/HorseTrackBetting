"""Cover and upside plans from model and crowd chances (ticket #815, epic #790).

Contract pinned here, module ``horsetrack.countries.japan.betting.plans``:

- Pools are the jra.yaml codes ``WIN``, ``PLACE``, ``QUINELLA`` and ``BRACKET_QUINELLA``; any
  other pool is a ValueError from ``build_plan``.
- A combination is a tuple, as in ``betting.formations``: ``(h,)`` for Win and Place, ``(a, b)``
  with a < b for Quinella, ``(x, y)`` with x <= y (brackets) for Bracket quinella.
- Chances are ``{Combo: float}`` per pool. ``build_plan``'s ``model`` and ``crowd`` are
  ``{pool: {Combo: chance}}``; ``model`` holds ``WIN`` (the cover ranks horses by it, whatever
  the plan's pool) and the plan's pool, ``crowd`` the plan's pool.
- ``PlanSpec(pool, cover_n, k)``: a frozen dataclass with exactly those fields.
- ``build_plan(spec, *, model, crowd, starters, brackets) -> TicketSet | None``:
  - ``starters`` is the horse numbers that run (scratched runners left out); ``brackets`` maps
    horse -> bracket. A combination holding a horse not in ``starters``, or a bracket with no
    runner among them (and ``(x, x)`` unless bracket x has two runners among them), never
    appears, whatever the chances say.
  - Cover: the top ``cover_n`` starters by model Win chance; singles for Win and Place, the box
    of their pairs for Quinella, and for Bracket quinella the brackets of each of those pairs
    ({bracket(a), bracket(b)} for every pair a, b of the top horses, so ``(x, x)`` only when two
    top horses share bracket x).
  - Upside: every combination of the pool, in both ``model`` and ``crowd``, whose model chance
    is at least k x its crowd chance (equality counts).
  - The plan is ``betting.formations.TicketSet(spec.pool, combinations)``: cover plus upside,
    each combination once, sorted ascending. An empty plan is None.
- ``PLAN_GRID``: every (pool, cover_n, k) of the four pools, cover_n None, 1, 2 for Win and
  Place and None, 2, 3, 4 for Quinella and Bracket quinella, k None, 1.1, 1.25, 1.5, 2, without
  (None, None): 66 PlanSpecs, no two alike.
- ``crowd_chances(pool, projected_board, ordering) -> {Combo: float}`` on a ``RaceBoard``: Win,
  Quinella and bracket from the pool's own 1/odds normalised to sum 1; Place from the ordering
  fit on the Win q (normalised 1/Win odds), places paid for the board's runners, never from
  the board's Place range.
- ``model_chances(pool, p, ordering, *, starters, brackets) -> {Combo: float}``: the pool's
  entry of ``shadow_values.model_probabilities(p, ordering, brackets=brackets,
  starters=starters)`` with the text keys read as tuples. ``starters`` here is that function's:
  the number of runners at the start of sales.
- Nothing names, sizes or places a stake (D19).

Every expected plan is written out by hand; the chances are synthetic and inline.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import dataclasses
import itertools
import math
from datetime import datetime, timedelta, timezone

import pytest

from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.betting.formations import TicketSet
from horsetrack.countries.japan.betting.plans import (
    PLAN_GRID,
    PlanSpec,
    build_plan,
    crowd_chances,
    model_chances,
)
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.models.v0 import shadow_values as sv
from horsetrack.countries.japan.models.v0.ordering import OrderingFit

WIN, PLACE, QUINELLA, BRACKET = "WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA"
POOLS = (WIN, PLACE, QUINELLA, BRACKET)
KS = (None, 1.1, 1.25, 1.5, 2.0)
COVERS = {
    WIN: (None, 1, 2),
    PLACE: (None, 1, 2),
    QUINELLA: (None, 2, 3, 4),
    BRACKET: (None, 2, 3, 4),
}
REL = 1e-9


def singles(chances: dict[int, float]) -> dict[tuple[int, ...], float]:
    return {(h,): v for h, v in chances.items()}


def plan(pool, cover_n, k, race, starters=None):
    return build_plan(
        PlanSpec(pool, cover_n, k),
        model=race["model"],
        crowd=race["crowd"],
        starters=race["starters"] if starters is None else starters,
        brackets=race["brackets"],
    )


def combos(result) -> set:
    return set() if result is None else set(result.combinations)


def jra_draw(sizes: tuple[int, ...]) -> dict[int, int]:
    """Horse -> bracket from the number of horses each bracket takes, in number order."""
    out, horse = {}, 1
    for bracket, size in enumerate(sizes, start=1):
        for _ in range(size):
            out[horse] = bracket
            horse += 1
    return out


def bracket_pairs(brackets: dict[int, int], horses) -> list[tuple[int, int]]:
    """Every bracket pair the horses can fill: (x, y) x < y, and (x, x) with two runners in x."""
    return sorted(
        {tuple(sorted((brackets[a], brackets[b]))) for a, b in itertools.combinations(horses, 2)}
    )


# ---------------------------------------------------------------------------------------------
# A designed race: 10 runners, brackets 1-6 one horse each, 7 = {7, 8}, 8 = {9, 10}
# ---------------------------------------------------------------------------------------------

HORSES = tuple(range(1, 11))
DRAW = jra_draw((1, 1, 1, 1, 1, 1, 2, 2))
MODEL_WIN = {
    1: 0.20,
    2: 0.16,
    3: 0.13,
    4: 0.11,
    5: 0.09,
    6: 0.08,
    7: 0.07,
    8: 0.06,
    9: 0.055,
    10: 0.045,
}
# model / crowd: the upside combinations sit at graded ratios, every other one under 1.1
WIN_RATIO = {5: 2.25, 6: 1.6, 7: 1.3, 8: 1.15}
MODEL_PLACE = {
    1: 0.40,
    2: 0.36,
    3: 0.55,
    4: 0.30,
    5: 0.25,
    6: 0.22,
    7: 0.20,
    8: 0.18,
    9: 0.33,
    10: 0.21,
}
PLACE_RATIO = {9: 2.1, 4: 1.7, 10: 1.35, 6: 1.2}
QUINELLA_RATIO = {(5, 6): 2.4, (5, 7): 1.7, (6, 7): 1.3, (8, 9): 1.15}
BRACKET_RATIO = {(5, 6): 2.4, (5, 7): 1.7, (6, 8): 1.3, (7, 8): 1.15}
BASE_RATIO = 0.85


def _pair_chances(pairs) -> dict[tuple[int, int], float]:
    """Arbitrary positive pair chances, different per pair (the plan reads only the ratios)."""
    return {pair: 0.004 + 0.001 * (3 * pair[0] + pair[1]) for pair in pairs}


def _crowd_of(model: dict, ratio: dict) -> dict:
    return {c: v / ratio.get(c, BASE_RATIO) for c, v in model.items()}


def designed_race() -> dict:
    q_model = _pair_chances(itertools.combinations(HORSES, 2))
    b_model = _pair_chances(bracket_pairs(DRAW, HORSES))
    model = {
        WIN: singles(MODEL_WIN),
        PLACE: singles(MODEL_PLACE),
        QUINELLA: q_model,
        BRACKET: b_model,
    }
    crowd = {
        WIN: _crowd_of(model[WIN], {(h,): r for h, r in WIN_RATIO.items()}),
        PLACE: _crowd_of(model[PLACE], {(h,): r for h, r in PLACE_RATIO.items()}),
        QUINELLA: _crowd_of(q_model, QUINELLA_RATIO),
        BRACKET: _crowd_of(b_model, BRACKET_RATIO),
    }
    return {"model": model, "crowd": crowd, "starters": HORSES, "brackets": DRAW}


def _pairs_of(horses) -> set:
    return set(itertools.combinations(sorted(horses), 2))


# the designed race's cover by (pool, cover_n) and upside by (pool, k), written out by hand
COVER = {
    (WIN, None): set(),
    (WIN, 1): {(1,)},
    (WIN, 2): {(1,), (2,)},
    (PLACE, None): set(),
    (PLACE, 1): {(1,)},  # Place's cover ranks by model Win chance: horse 1, not Place's top, 3
    (PLACE, 2): {(1,), (2,)},
    (QUINELLA, None): set(),
    (QUINELLA, 2): {(1, 2)},
    (QUINELLA, 3): {(1, 2), (1, 3), (2, 3)},
    (QUINELLA, 4): {(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)},
    (BRACKET, None): set(),
    (BRACKET, 2): {(1, 2)},
    (BRACKET, 3): {(1, 2), (1, 3), (2, 3)},
    (BRACKET, 4): {(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)},
}
UPSIDE = {
    (WIN, None): set(),
    (WIN, 2.0): {(5,)},
    (WIN, 1.5): {(5,), (6,)},
    (WIN, 1.25): {(5,), (6,), (7,)},
    (WIN, 1.1): {(5,), (6,), (7,), (8,)},
    (PLACE, None): set(),
    (PLACE, 2.0): {(9,)},
    (PLACE, 1.5): {(9,), (4,)},
    (PLACE, 1.25): {(9,), (4,), (10,)},
    (PLACE, 1.1): {(9,), (4,), (10,), (6,)},
    (QUINELLA, None): set(),
    (QUINELLA, 2.0): {(5, 6)},
    (QUINELLA, 1.5): {(5, 6), (5, 7)},
    (QUINELLA, 1.25): {(5, 6), (5, 7), (6, 7)},
    (QUINELLA, 1.1): {(5, 6), (5, 7), (6, 7), (8, 9)},
    (BRACKET, None): set(),
    (BRACKET, 2.0): {(5, 6)},
    (BRACKET, 1.5): {(5, 6), (5, 7)},
    (BRACKET, 1.25): {(5, 6), (5, 7), (6, 8)},
    (BRACKET, 1.1): {(5, 6), (5, 7), (6, 8), (7, 8)},
}
VARIANTS = [
    (pool, n, k) for pool in POOLS for n in COVERS[pool] for k in KS if (n, k) != (None, None)
]


# ---------------------------------------------------------------------------------------------
# The ticket's named tests
# ---------------------------------------------------------------------------------------------


def test_win_cover_plus_upside_matches_hand_example():
    p = {1: 0.30, 2: 0.25, 3: 0.20, 4: 0.15, 5: 0.10}
    crowd = {1: 0.35, 2: 0.20, 3: 0.25, 4: 0.10, 5: 0.10}
    race = {
        "model": {WIN: singles(p)},
        "crowd": {WIN: singles(crowd)},
        "starters": (1, 2, 3, 4, 5),
        "brackets": {h: h for h in p},
    }

    got = plan(WIN, 1, 1.25, race)

    # cover: horse 1, the model's top; upside: 2 (.25 = 1.25 x .20) and 4 (.15 >= .125)
    assert isinstance(got, TicketSet)
    assert got == TicketSet(WIN, ((1,), (2,), (4,)))
    # the cover's size and k move the answer
    assert combos(plan(WIN, 2, 1.25, race)) == {(1,), (2,), (4,)}
    assert combos(plan(WIN, 1, 2.0, race)) == {(1,)}
    assert combos(plan(WIN, None, 1.1, race)) == {(2,), (4,)}
    assert combos(plan(WIN, 2, None, race)) == {(1,), (2,)}


def test_quinella_cover_is_the_box_of_the_model_top_n():
    p = {1: 0.30, 2: 0.25, 3: 0.20, 4: 0.15, 5: 0.10}
    race = {
        "model": {WIN: singles(p), QUINELLA: _pair_chances(_pairs_of(p))},
        "crowd": {QUINELLA: _pair_chances(_pairs_of(p))},
        "starters": tuple(p),
        "brackets": {h: h for h in p},
    }
    assert plan(QUINELLA, 3, None, race) == TicketSet(QUINELLA, ((1, 2), (1, 3), (2, 3)))

    # the top horses by model Win chance, not by number
    shuffled = {1: 0.05, 2: 0.22, 3: 0.08, 4: 0.12, 5: 0.25, 6: 0.18, 7: 0.10}
    race["model"][WIN] = singles(shuffled)
    race["starters"] = tuple(shuffled)
    want = {
        2: {(2, 5)},
        3: {(2, 5), (2, 6), (5, 6)},
        4: {(2, 4), (2, 5), (2, 6), (4, 5), (4, 6), (5, 6)},
    }
    for n, pairs in want.items():
        got = plan(QUINELLA, n, None, race)
        assert got.pool == QUINELLA
        assert got.combinations == tuple(sorted(pairs)), n


def test_bracket_cover_boxes_the_brackets_of_the_top_horses():
    """Brackets 1-6 one horse each, 7 = {7, 8}, 8 = {9, 10}."""
    cases = [  # (model Win top horses, best first), cover_n, the bracket pairs
        ((2, 5, 9), 3, {(2, 5), (2, 8), (5, 8)}),
        ((7, 8, 3), 3, {(3, 7), (7, 7)}),  # 7 and 8 share bracket 7
        ((9, 10), 2, {(8, 8)}),
        ((1, 7, 9, 10), 4, {(1, 7), (1, 8), (7, 8), (8, 8)}),
        ((6, 4), 2, {(4, 6)}),
    ]
    for top, n, want in cases:
        win = {h: 0.01 * h for h in HORSES}  # the rest, all under every top horse
        for rank, h in enumerate(top):
            win[h] = 0.5 - 0.05 * rank
        race = {
            "model": {WIN: singles(win), BRACKET: _pair_chances(bracket_pairs(DRAW, HORSES))},
            "crowd": {BRACKET: _pair_chances(bracket_pairs(DRAW, HORSES))},
            "starters": HORSES,
            "brackets": DRAW,
        }

        got = plan(BRACKET, n, None, race)

        assert got == TicketSet(BRACKET, tuple(sorted(want))), (top, n)


def test_upside_only_and_cover_only_variants():
    """Crowd at 0.9 x the model everywhere: every combination is upside at k 1.1 and none at
    1.25. Cover-only takes the cover alone however many combinations would be upside."""
    race = designed_race()
    race["crowd"] = {pool: {c: 0.9 * v for c, v in m.items()} for pool, m in race["model"].items()}
    every = {pool: set(race["model"][pool]) for pool in POOLS}
    assert len(every[BRACKET]) == 28 + 2  # (7, 7) and (8, 8) besides the distinct pairs

    for pool in POOLS:
        assert combos(plan(pool, None, 1.1, race)) == every[pool], pool
        assert plan(pool, None, 1.25, race) is None, pool
        assert plan(pool, None, 2.0, race) is None, pool
        for n in COVERS[pool][1:]:
            assert combos(plan(pool, n, None, race)) == COVER[(pool, n)], (pool, n)
            assert combos(plan(pool, n, 1.25, race)) == COVER[(pool, n)], (pool, n)
            assert combos(plan(pool, n, 1.1, race)) == every[pool], (pool, n)


def test_each_ticket_appears_once():
    # horses 1 and 2 are both the cover and upside (ratios 4/3 and 1.5)
    p = {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}
    crowd = {1: 0.3, 2: 0.2, 3: 0.3, 4: 0.2}
    q_model = {(1, 2): 0.30, (1, 3): 0.20, (1, 4): 0.10, (2, 3): 0.15, (2, 4): 0.10, (3, 4): 0.15}
    q_crowd = {(1, 2): 0.20, (1, 3): 0.25, (1, 4): 0.15, (2, 3): 0.15, (2, 4): 0.15, (3, 4): 0.10}
    race = {
        "model": {WIN: singles(p), PLACE: singles(p), QUINELLA: q_model},
        "crowd": {WIN: singles(crowd), PLACE: singles(crowd), QUINELLA: q_crowd},
        "starters": (1, 2, 3, 4),
        "brackets": {h: h for h in p},
    }
    for pool in (WIN, PLACE):
        got = plan(pool, 2, 1.1, race)
        assert got.combinations == ((1,), (2,)), pool
        assert got.n_tickets == 2

    # cover top 3 box: 1-2, 1-3, 2-3; upside at 1.1: 1-2 (1.5) and 3-4 (1.5)
    got = plan(QUINELLA, 3, 1.1, race)
    assert got.combinations == ((1, 2), (1, 3), (2, 3), (3, 4))
    assert got.n_tickets == 4

    for pool, n, k in VARIANTS:
        got = plan(pool, n, k, designed_race())
        if got is not None:
            assert len(set(got.combinations)) == len(got.combinations), (pool, n, k)
            assert list(got.combinations) == sorted(got.combinations), (pool, n, k)


def test_scratched_runners_never_appear():
    """Horse 1 (the model's top) and 5 (upside at every k, and alone in bracket 5) are scratched;
    the chances still carry them, as a stale board or an unrefreshed model would."""
    race = designed_race()
    running = tuple(h for h in HORSES if h not in (1, 5))

    for pool, n, k in VARIANTS:
        got = plan(pool, n, k, race, starters=running)
        for combo in combos(got):
            if pool == BRACKET:  # brackets 1 and 5 have no runner left
                assert not {1, 5} & set(combo), (pool, n, k, combo)
            else:
                assert not {1, 5} & set(combo), (pool, n, k, combo)

    # the cover moves down to the best runners left
    assert combos(plan(WIN, 1, None, race, starters=running)) == {(2,)}
    assert combos(plan(WIN, 2, None, race, starters=running)) == {(2,), (3,)}
    assert combos(plan(PLACE, 1, None, race, starters=running)) == {(2,)}
    assert combos(plan(QUINELLA, 2, None, race, starters=running)) == {(2, 3)}
    assert combos(plan(QUINELLA, 3, None, race, starters=running)) == {(2, 3), (2, 4), (3, 4)}
    assert combos(plan(BRACKET, 3, None, race, starters=running)) == {(2, 3), (2, 4), (3, 4)}
    # 5 was Win's only upside at k 2: nothing is left
    assert plan(WIN, None, 2.0, race, starters=running) is None
    assert combos(plan(WIN, None, 1.5, race, starters=running)) == {(6,)}
    assert combos(plan(QUINELLA, None, 1.25, race, starters=running)) == {(6, 7)}
    assert combos(plan(BRACKET, None, 1.1, race, starters=running)) == {(6, 8), (7, 8)}


# ---------------------------------------------------------------------------------------------
# The definition of done, broad
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("pool", "cover_n", "k"), VARIANTS)
def test_every_grid_variant_gives_its_hand_built_plan(pool, cover_n, k):
    got = plan(pool, cover_n, k, designed_race())

    want = COVER[(pool, cover_n)] | UPSIDE[(pool, k)]
    assert got == TicketSet(pool, tuple(sorted(want)))


def test_every_grid_variant_is_distinct():
    assert len(PLAN_GRID) == len(VARIANTS) == 66
    specs = [(s.pool, s.cover_n, s.k) for s in PLAN_GRID]
    assert len(set(specs)) == len(specs)
    assert set(specs) == set(VARIANTS)
    assert all(isinstance(s, PlanSpec) for s in PLAN_GRID)
    assert not any(s.cover_n is None and s.k is None for s in PLAN_GRID)
    for pool in POOLS:
        assert {s.cover_n for s in PLAN_GRID if s.pool == pool} == set(COVERS[pool]), pool
        assert {s.k for s in PLAN_GRID if s.pool == pool} == set(KS), pool

    # on the designed race every variant buys a different ticket set
    race = designed_race()
    bought = {}
    for s in PLAN_GRID:
        got = build_plan(
            s,
            model=race["model"],
            crowd=race["crowd"],
            starters=race["starters"],
            brackets=race["brackets"],
        )
        assert got is not None, s
        bought.setdefault((got.pool, got.combinations), []).append(s)
    assert len(bought) == len(PLAN_GRID), [v for v in bought.values() if len(v) > 1]


def test_upside_is_at_least_k_times_the_crowd():
    """Exact binary fractions, so model = k x crowd is equal however it is computed."""
    crowd = {1: 0.25, 2: 0.125, 3: 0.375, 4: 0.0625}
    for k in (1.25, 1.5, 2.0):
        at = {h: k * c for h, c in crowd.items()}
        below = {h: k * c - 1e-6 for h, c in crowd.items()}
        race = {
            "model": {WIN: singles(at)},
            "crowd": {WIN: singles(crowd)},
            "starters": (1, 2, 3, 4),
            "brackets": {h: h for h in crowd},
        }
        assert combos(plan(WIN, None, k, race)) == {(1,), (2,), (3,), (4,)}, k
        race["model"] = {WIN: singles(below)}
        assert plan(WIN, None, k, race) is None, k


def test_a_combination_without_a_crowd_chance_is_never_upside():
    race = designed_race()
    del race["crowd"][QUINELLA][(5, 6)]
    del race["crowd"][WIN][(5,)]

    assert combos(plan(QUINELLA, None, 2.0, race)) == set()
    assert combos(plan(QUINELLA, None, 1.5, race)) == {(5, 7)}
    assert combos(plan(WIN, None, 1.5, race)) == {(6,)}


def test_empty_brackets_never_appear():
    """Bracket 3's only horse and horse 8 (bracket 7 = {7, 8}) are scratched: no 3-x ticket and
    no 7-7, though the stale chances rate them highly; 8-8 (9 and 10 both run) stays."""
    race = designed_race()
    for pair in ((3, 5), (1, 3), (7, 7), (8, 8), (3, 7)):
        race["crowd"][BRACKET][pair] = race["model"][BRACKET][pair] / 3.0
    running = tuple(h for h in HORSES if h not in (3, 8))

    for n in COVERS[BRACKET]:
        for k in KS:
            if (n, k) == (None, None):
                continue
            got = combos(plan(BRACKET, n, k, race, starters=running))
            assert not any(3 in pair for pair in got), (n, k, got)
            assert (7, 7) not in got, (n, k, got)
    assert combos(plan(BRACKET, None, 2.0, race, starters=running)) == {(5, 6), (8, 8)}

    # a cover whose two best horses shared a bracket, one of them scratched
    win = dict(MODEL_WIN)
    win.update({9: 0.5, 10: 0.45})
    race["model"][WIN] = singles(win)
    assert combos(plan(BRACKET, 2, None, race)) == {(8, 8)}
    no_10 = tuple(h for h in HORSES if h != 10)
    assert combos(plan(BRACKET, 2, None, race, starters=no_10)) == {(1, 8)}


def test_other_pools_are_refused():
    race = designed_race()
    for pool in ("TRIO", "QUINELLA_PLACE", "FORECAST", "TIERCE", "WIN5"):
        with pytest.raises(ValueError):
            build_plan(
                PlanSpec(pool, None, 1.5),
                model=race["model"],
                crowd=race["crowd"],
                starters=race["starters"],
                brackets=race["brackets"],
            )


def test_nothing_places_or_sizes_a_bet():
    assert [f.name for f in dataclasses.fields(PlanSpec)] == ["pool", "cover_n", "k"]
    spec = PlanSpec(WIN, 1, 1.25)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.k = 2.0  # type: ignore[misc]
    got = plan(QUINELLA, 3, 1.1, designed_race())
    assert type(got) is TicketSet
    assert [f.name for f in dataclasses.fields(got)] == ["pool", "combinations"]
    words = ("stake", "wager", "kelly", "amount", "budget", "yen", "place_bet", "bet_size")
    public = [name.lower() for name in dir(plans) if not name.startswith("_")]
    assert not [n for n in public if any(w in n for w in words)], public


# ---------------------------------------------------------------------------------------------
# Chances
# ---------------------------------------------------------------------------------------------

AT = datetime(2026, 11, 28, 5, 0, tzinfo=timezone.utc)


def race_board(win, *, quinella=None, bracket=None, place=None) -> RaceBoard:
    return RaceBoard(
        race_id="jra:2026-11-28:TOK:11",
        post_utc=AT + timedelta(minutes=10),
        at_utc=AT,
        capture_utc=AT,
        final=False,
        win=win,
        place=place if place is not None else {h: (1.1 + 0.2 * h, 1.5 + 0.4 * h) for h in win},
        wide={},
        totals={},
        scratched=frozenset(),
        quinella=quinella or {},
        bracket=bracket or {},
    )


def normalised_inverse(odds: dict) -> dict:
    total = math.fsum(1.0 / o for o in odds.values())
    return {c: (1.0 / o) / total for c, o in odds.items()}


def ordered_three(q: dict[int, float], lambdas) -> dict[tuple[int, int, int], float]:
    """Discounted Harville, every ordered first three, written out per stage."""
    total = sum(q.values())
    q = {h: v / total for h, v in q.items()}
    l2, l3 = lambdas
    out = {}
    for i in q:
        second = sum(q[h] ** l2 for h in q if h != i)
        for j in q:
            if j == i:
                continue
            third = sum(q[h] ** l3 for h in q if h not in (i, j))
            for k in q:
                if k not in (i, j):
                    out[(i, j, k)] = q[i] * q[j] ** l2 / second * q[k] ** l3 / third
    return out


def place_reference(q, lambdas, places) -> dict[tuple[int], float]:
    out = dict.fromkeys(((h,) for h in q), 0.0)
    for order, prob in ordered_three(q, lambdas).items():
        for h in order[:places]:
            out[(h,)] += prob
    return out


def assert_close(got: dict, want: dict, where) -> None:
    assert set(got) == set(want), (where, sorted(set(got) ^ set(want)))
    for c, v in want.items():
        assert math.isclose(got[c], v, rel_tol=REL, abs_tol=1e-12), (where, c, got[c], v)


BOARDS = {
    "8 runners": {
        "win": {1: 3.2, 2: 4.5, 3: 6.1, 4: 8.0, 5: 12.5, 6: 18.0, 7: 25.0, 8: 40.0},
        "quinella": {(1, 2): 7.5, (1, 3): 11.0, (2, 3): 15.2, (1, 4): 20.1, (3, 8): 140.0},
        "bracket": {(1, 2): 6.8, (2, 2): 30.0, (1, 4): 18.3, (3, 4): 42.0},
        "places": 3,
    },
    "6 runners": {
        "win": {2: 2.1, 3: 5.4, 4: 7.7, 6: 9.9, 9: 15.0, 11: 30.5},
        "quinella": {(2, 3): 4.4, (2, 11): 50.0, (3, 9): 33.0, (4, 6): 21.7},
        "bracket": {(1, 3): 5.0, (3, 3): 12.0, (5, 6): 70.0},
        "places": 2,
    },
}


@pytest.mark.parametrize("name", list(BOARDS))
def test_crowd_chances_are_each_pools_normalised_inverse_odds(name):
    spec = BOARDS[name]
    board = race_board(spec["win"], quinella=spec["quinella"], bracket=spec["bracket"])
    ordering = OrderingFit("discounted_harville", (0.85, 0.7), "plans-test", 100)

    assert_close(
        crowd_chances(WIN, board, ordering), singles(normalised_inverse(spec["win"])), (name, WIN)
    )
    assert_close(
        crowd_chances(QUINELLA, board, ordering), normalised_inverse(spec["quinella"]), name
    )
    assert_close(crowd_chances(BRACKET, board, ordering), normalised_inverse(spec["bracket"]), name)


@pytest.mark.parametrize("name", list(BOARDS))
def test_crowd_place_is_the_ordering_on_the_win_q(name):
    spec = BOARDS[name]
    q = normalised_inverse(spec["win"])
    for lambdas in ((0.85, 0.7), (1.0, 1.0), (0.5, 0.3)):
        ordering = OrderingFit("discounted_harville", lambdas, "plans-test", 100)
        want = place_reference(q, lambdas, spec["places"])
        board = race_board(spec["win"])
        assert_close(crowd_chances(PLACE, board, ordering), want, (name, lambdas))
        # the board's Place range never enters
        other_range = {h: (5.0 + h, 9.0 + 2 * h) for h in spec["win"]}
        other = race_board(spec["win"], place=other_range)
        assert_close(crowd_chances(PLACE, other, ordering), want, (name, lambdas, "range"))
        assert math.isclose(math.fsum(want.values()), spec["places"], rel_tol=REL)


P_MODEL = {1: 0.27, 2: 0.04, 3: 0.19, 4: 0.11, 5: 0.08, 6: 0.15, 7: 0.03, 8: 0.06, 9: 0.07}
DRAW_9 = jra_draw((1, 1, 1, 1, 1, 1, 1, 2))


@pytest.mark.parametrize("lambdas", [(0.85, 0.7), (1.0, 1.0), (1.2, 0.5)])
def test_model_chances_are_model_probabilities_by_pool(lambdas):
    ordering = OrderingFit("discounted_harville", lambdas, "plans-test", 100)
    every = sv.model_probabilities(P_MODEL, ordering, brackets=DRAW_9, starters=9)

    for pool in POOLS:
        got = model_chances(pool, P_MODEL, ordering, starters=9, brackets=DRAW_9)
        want = {tuple(int(h) for h in text.split(",")): v for text, v in every[pool].items()}
        assert_close(got, want, (pool, lambdas))

    # independently: Win is p renormalised, Quinella the first two either way round
    total = sum(P_MODEL.values())
    win = model_chances(WIN, P_MODEL, ordering, starters=9, brackets=DRAW_9)
    assert_close(win, {(h,): v / total for h, v in P_MODEL.items()}, (WIN, lambdas))
    quinella: dict[tuple[int, int], float] = {}
    for (i, j, _), prob in ordered_three(P_MODEL, lambdas).items():
        key = (min(i, j), max(i, j))
        quinella[key] = quinella.get(key, 0.0) + prob
    got = model_chances(QUINELLA, P_MODEL, ordering, starters=9, brackets=DRAW_9)
    assert_close(got, quinella, (QUINELLA, lambdas))
    place = model_chances(PLACE, P_MODEL, ordering, starters=9, brackets=DRAW_9)
    assert_close(place, place_reference(P_MODEL, lambdas, 3), (PLACE, lambdas))


def test_model_place_takes_the_places_from_the_starters_at_the_start_of_sales():
    """Seven running from eight drawn: Place still pays three; seven drawn: two."""
    ordering = OrderingFit("discounted_harville", (0.85, 0.7), "plans-test", 100)
    p = {h: P_MODEL[h] for h in (1, 3, 4, 5, 6, 8, 9)}
    brackets = {h: DRAW_9[h] for h in p}

    eight = model_chances(PLACE, p, ordering, starters=8, brackets=brackets)
    seven = model_chances(PLACE, p, ordering, starters=7, brackets=brackets)

    assert_close(eight, place_reference(p, (0.85, 0.7), 3), "8 drawn")
    assert_close(seven, place_reference(p, (0.85, 0.7), 2), "7 drawn")


# ---------------------------------------------------------------------------------------------
# Crowd Place on a board with scratched runners: places from the field at the start of sales
# ---------------------------------------------------------------------------------------------

DRAWN_WIN = {
    1: 3.2, 2: 4.5, 3: 6.1, 4: 8.0, 5: 12.5, 6: 18.0, 7: 25.0, 8: 40.0, 9: 55.0, 10: 70.0
}  # fmt: skip


def scratched_board(drawn: int, scratched: frozenset[int]) -> RaceBoard:
    """Horses 1..drawn at the start of sales, ``scratched`` out: priced runners are the rest."""
    win = {h: DRAWN_WIN[h] for h in range(1, drawn + 1) if h not in scratched}
    return dataclasses.replace(race_board(win), scratched=frozenset(scratched))


# (drawn, scratched, places Place pays): JRA fixes the places at the start of sales
SCRATCH_CASES = {
    "8 drawn, 1 out": (8, frozenset({5}), 3),
    "8 drawn, 2 out": (8, frozenset({2, 7}), 3),
    "10 drawn, 3 out": (10, frozenset({1, 4, 9}), 3),
    "5 drawn, 1 out": (5, frozenset({3}), 2),
    "6 drawn, 2 out": (6, frozenset({1, 6}), 2),
}


@pytest.mark.parametrize("name", list(SCRATCH_CASES))
def test_crowd_place_takes_the_places_from_the_field_at_the_start_of_sales(name):
    drawn, out, places = SCRATCH_CASES[name]
    board = scratched_board(drawn, out)
    q = normalised_inverse(board.win)
    for lambdas in ((0.85, 0.7), (1.0, 1.0)):
        ordering = OrderingFit("discounted_harville", lambdas, "plans-test", 100)
        got = crowd_chances(PLACE, board, ordering)
        assert_close(got, place_reference(q, lambdas, places), (name, lambdas))
        assert math.isclose(math.fsum(got.values()), places, rel_tol=REL), (name, lambdas)
        assert not set(c[0] for c in got) & out, name


@pytest.mark.parametrize("name", ["8 drawn, 1 out", "10 drawn, 3 out", "5 drawn, 1 out"])
def test_place_upside_buys_nothing_when_the_model_is_the_crowd_on_a_scratched_board(name):
    """Model = the crowd's own Win q, Place chances from the same field size: no k > 1 upside."""
    drawn, out, _ = SCRATCH_CASES[name]
    board = scratched_board(drawn, out)
    brackets = {h: h for h in board.win}
    ordering = OrderingFit("discounted_harville", (0.85, 0.7), "plans-test", 100)
    q = normalised_inverse(board.win)
    model = {
        WIN: model_chances(WIN, q, ordering, starters=drawn, brackets=brackets),
        PLACE: model_chances(PLACE, q, ordering, starters=drawn, brackets=brackets),
    }
    crowd = {PLACE: crowd_chances(PLACE, board, ordering)}
    assert set(crowd[PLACE]) == set(model[PLACE]), name

    def upside(k):
        spec = PlanSpec(PLACE, None, k)
        return build_plan(spec, model=model, crowd=crowd, starters=board.win, brackets=brackets)

    for k in (1.1, 1.25, 1.5, 2.0):
        assert upside(k) is None, (name, k, upside(k))
    # equality counts: at k = 1 every runner is upside
    assert combos(upside(1.0)) == {(h,) for h in board.win}, name
