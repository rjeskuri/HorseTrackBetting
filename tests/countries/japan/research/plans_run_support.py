"""Synthetic inputs and reference maths for #816's tests (test_plans_run.py).

The plan family `japan-plans-v1-provisional` scored per walk-forward fold: each race x checkpoint
(T-11, T-6) reads its fold's nowcast (the projected final board), its fold's ordering fit and the
stack's out-of-fold p (`stack_c4_v1-t<k>`) of that race at that checkpoint, builds every
`betting.plans.PLAN_GRID` plan and settles 100 yen per ticket at the race's final dividends.

Nothing here imports `research.plans_run`. Of `research.predicted_final` only the `RaceInput`
dataclass is used (to hold the races). The reference re-derives every plan from the run's inputs:
the race's T-k Win, Quinella and bracket boards projected with its own fold's synthetic nowcast
(the ladder projection written out as `ref_project`: exp(ln odds + mu(pool, k, band)), floored at
1 and rounded to two decimals), the crowd's and the model's chances through #815's landed plan
maths (`betting.plans.crowd_chances`, `model_chances`, with the fold's ordering fit), the plans
through `build_plan`, and the settlement written out here (`ref_settle`: a paying row's dividend
per 100 yen, a refund row the 100 yen back, else 0).

`_check_reference` asserts at import that the fixture tells the readings apart: one shared fold's
nowcast, swapped nowcasts, the observed (unprojected) boards, one shared or swapped ordering, the
other checkpoint's p, another member's p, B2 scored at T-11 (the stack has no T-11 p for it) and
any unscored race scored each give another table; that the cover pairing on the races both plans
bet differs from the plain difference of the two rows; and that no model / crowd ratio sits on a
k of the grid. Every price, dividend, fit and prediction is made up (D21).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from bisect import bisect_right
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone
from functools import cache

import numpy as np
import pandas as pd
import predicted_final_v2_support as S

from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.betting.plans import PLAN_GRID, PlanSpec
from horsetrack.countries.japan.board.snapshot import DecisionGrid, RaceBoard
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.nowcast_folds import FoldFit, FoldNowcasts
from horsetrack.countries.japan.models.v0.ordering import OrderingFit, OrderingFolds

UTC = timezone.utc
DATA_VAR = S.DATA_VAR
FAMILY = "japan-plans-v1-provisional"
TICKET = 816
CHECKPOINTS = (11, 6)
STACK = "stack_c4_v1"
DECOY = "board_flow_v1"  # another member's rows in the same file: never the plan's model
PROVISIONAL = "provisional: board and form members"
SEED, N_BOOT = 20261130, 60
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
QUINELLA, BRACKET = "QUINELLA", "BRACKET_QUINELLA"
PLAN_POOLS = (WIN, PLACE, QUINELLA, BRACKET)
STAKE = 100.0
PLANTED = 99_990.0  # every dividend of an unscored race: scoring one moves every total


def label(k: int) -> str:
    return f"predicted_final@T-{k}"


def key_of(spec: PlanSpec, ck: int) -> tuple:
    return (spec.pool, spec.cover_n, None if spec.k is None else float(spec.k), ck)


# --------------------------------------------------------------------------- folds and fits

BANDS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # band = cut points at or below the odds: 0..6
# mu(fold, pool, k, band) = FOLD_SIGN[fold] * DIRECTION[pool][band] * FOLD_BASE[k]: the bands
# move against each other, so each fold reorders the crowd's chances its own way.
DIRECTION = {
    WIN: (0.5, 1.0, -1.0, 0.5, 1.0, -0.5, 0.0),
    PLACE: (-0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0),
    WIDE: (0.5,) * 7,
    QUINELLA: (0.0, 0.0, 0.8, -0.6, 0.5, -0.7, 0.6),
    BRACKET: (0.0, 0.7, -0.8, 0.6, -0.5, 0.4, 0.0),
}
FOLD_BASE = {11: 0.40, 6: 0.20}
# (test_start, test_end, train_end) of each synthetic quarter
FOLD_WINDOWS = {
    "2020Q1": (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 24)),
    "2020Q2": (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 24)),
    "2020Q3": (date(2020, 7, 1), date(2020, 9, 30), date(2020, 6, 23)),
    "2020Q4": (date(2020, 10, 1), date(2020, 12, 31), date(2020, 9, 23)),
    "2021Q1": (date(2021, 1, 1), date(2021, 3, 31), date(2020, 12, 24)),
    "2026Q4": (date(2026, 10, 1), date(2026, 12, 31), date(2026, 9, 23)),
}
# the nowcast's sign per fold; 2021Q1's nowcast fit failed (no entry)
FOLD_SIGN = {"2020Q1": 1.0, "2020Q2": -1.0, "2020Q3": 0.5, "2020Q4": -0.6, "2026Q4": 0.8}
# the ordering fit's (lambda2, lambda3) per fold; 2020Q3 has no ordering fit (no entry)
LAMBDAS = {
    "2020Q1": (0.70, 0.55),
    "2020Q2": (1.00, 1.00),
    "2020Q4": (1.35, 0.80),
    "2021Q1": (1.10, 0.90),
    "2026Q4": (0.85, 0.65),
}
SCORED_FOLDS = ("2020Q1", "2020Q2", "2020Q4")


def nowcast_fit_id(fold: str) -> str:
    return f"synthetic-nowcast-{fold}"


def ordering_fit_id(fold: str) -> str:
    return f"synthetic-ordering-{fold}"


def make_nowcast(sign: float, fit: str) -> NowcastV0:
    taus = tuple(sorted(FOLD_BASE, reverse=True))
    grid = DecisionGrid(minutes=taus, primary=min(taus))
    cells = {
        (pool, tau, band): DriftCell(
            pool, tau, band, 40, sign * DIRECTION[pool][band] * FOLD_BASE[tau], 0.3
        )
        for pool in DIRECTION
        for tau in taus
        for band in range(len(BANDS) + 1)
    }
    sigma0 = {(pool, tau): 0.3 for pool in DIRECTION for tau in taus}
    return NowcastV0(BANDS, grid, 50.0, ("2019-12-01",), sigma0, cells, fit)


def fold_nowcasts() -> FoldNowcasts:
    """A real FoldNowcasts of the synthetic quarters; 2021Q1's fit failed."""
    folds = []
    for fold, (start, end, train_end) in FOLD_WINDOWS.items():
        sign = FOLD_SIGN.get(fold)
        model = None if sign is None else make_nowcast(sign, nowcast_fit_id(fold))
        error = "ValueError: synthetic fold without a fit" if model is None else None
        folds.append(FoldFit(fold, start, end, train_end, (), (), model, {}, error))
    return FoldNowcasts("full-era", tuple(folds))


def ordering_fit(fold: str) -> OrderingFit:
    return OrderingFit("discounted_harville", LAMBDAS[fold], ordering_fit_id(fold), 500)


def ordering_folds() -> OrderingFolds:
    """A real OrderingFolds of the synthetic quarters that have an ordering fit."""
    windows = tuple(
        (start, end, fold) for fold, (start, end, _) in FOLD_WINDOWS.items() if fold in LAMBDAS
    )
    return OrderingFolds(windows, {fold: ordering_fit(fold) for _, _, fold in windows})


class Spy:
    """A per-date lookup that records each date it is asked for."""

    def __init__(self, lookup: Callable) -> None:
        self.lookup = lookup
        self.asked: list[date] = []

    def __call__(self, race_date):
        self.asked.append(S.as_day(race_date))
        return self.lookup(race_date)


# --------------------------------------------------------------------------- the races

# name: (race day, venue, race no, runners, generator seed)
CARD = {
    "A1": (date(2020, 2, 15), "NAK", 1, 10, 11),  # 2020Q1
    "A2": (date(2020, 3, 21), "NAK", 2, 11, 12),  # 2020Q1, another meeting
    "B1": (date(2020, 5, 16), "TOK", 1, 9, 13),  # 2020Q2
    "B2": (date(2020, 5, 16), "TOK", 2, 10, 14),  # 2020Q2, B1's meeting; no stack p at T-11
    "C1": (date(2020, 11, 7), "KYO", 3, 12, 15),  # 2020Q4
    "PRE": (date(2019, 11, 2), "TOK", 1, 10, 16),  # before every fold
    "NOORD": (date(2020, 8, 8), "NII", 1, 10, 17),  # 2020Q3: a nowcast fit, no ordering fit
    "NOFIT": (date(2021, 2, 13), "KOK", 1, 10, 18),  # 2021Q1: an ordering fit, no nowcast fit
    "HELD": (S.HELD_DAY, "TOK", 1, 10, 19),  # a holdout day inside 2026Q4 (both fits exist)
}
SCORED = ("A1", "A2", "B1", "B2", "C1")
UNSCORED = ("PRE", "NOORD", "NOFIT", "HELD")
NO_STACK_P = {("B2", 11)}  # the stack has no out-of-fold p for B2 at T-11: not scored there


def fold_of(day: date) -> str | None:
    for fold, (start, end, _) in FOLD_WINDOWS.items():
        if start <= day <= end:
            return fold
    return None


def both_fits(day: date) -> str | None:
    """The fold of `day` when it has a nowcast and an ordering fit, else None."""
    fold = fold_of(day)
    return fold if fold in FOLD_SIGN and fold in LAMBDAS else None


FOLD_OF = {name: both_fits(CARD[name][0]) for name in SCORED}
assert [FOLD_OF[n] for n in SCORED] == ["2020Q1", "2020Q1", "2020Q2", "2020Q2", "2020Q4"]
assert both_fits(CARD["HELD"][0]) == "2026Q4"  # only the holdout rule drops it


def race_id(name: str) -> str:
    day, venue, no, _, _ = CARD[name]
    return f"jra:{day.isoformat()}:{venue}:{no:02d}"


def meeting_id(name: str) -> str:
    day, venue, *_ = CARD[name]
    return f"jra:{day.isoformat()}:{venue}"


def post_of(name: str) -> datetime:
    day, _, no, _, _ = CARD[name]
    return datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC) + timedelta(minutes=30 * no)


def jra_draw(n: int) -> dict[int, int]:
    """Horse -> bracket as JRA draws n runners: eight brackets, the last ones doubled."""
    sizes = [1] * 8
    for i in range(n - 8):
        sizes[7 - i] += 1
    out, horse = {}, 1
    for bracket, size in enumerate(sizes, start=1):
        for _ in range(size):
            out[horse] = bracket
            horse += 1
    return out


def _harville(w: Mapping[int, float]) -> dict[tuple[int, int], float]:
    return {
        (a, b): w[a] * w[b] / (1 - w[a]) + w[b] * w[a] / (1 - w[b])
        for a, b in itertools.combinations(sorted(w), 2)
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


@dataclasses.dataclass(frozen=True)
class World:
    """One race's synthetic markets and model."""

    horses: tuple[int, ...]
    brackets: dict[int, int]
    win: dict[int, dict[int, float]]  # checkpoint -> horse -> Win odds
    quinella: dict[int, dict[tuple[int, int], float]]
    bracket: dict[int, dict[tuple[int, int], float]]
    stack: dict[int, dict[int, float]]  # checkpoint -> horse -> the stack's p
    decoy: dict[int, dict[int, float]]  # checkpoint -> horse -> another member's p
    finish: tuple[int, int, int]


def make_world(seed: int, n: int, *, uniform_p: bool = False) -> World:
    rng = np.random.default_rng(seed)
    horses = tuple(range(1, n + 1))
    draw = jra_draw(n)
    w11 = _softmax(rng.normal(0.0, 0.9, n))
    w6 = _softmax(np.log(w11) + rng.normal(0.0, 0.12, n))
    win, quinella, bracket, stack, decoy = {}, {}, {}, {}, {}
    for ck, w in ((11, w11), (6, w6)):
        chance = dict(zip(horses, w.tolist(), strict=True))
        win[ck] = {h: max(1.1, round(0.8 / chance[h], 1)) for h in horses}
        pairs = _harville(chance)
        quinella[ck] = {
            pair: max(1.1, round(0.775 / v * math.exp(rng.normal(0.0, 0.15)), 1))
            for pair, v in pairs.items()
        }
        by_bracket: dict[tuple[int, int], float] = {}
        for (a, b), v in pairs.items():
            key = tuple(sorted((draw[a], draw[b])))
            by_bracket[key] = by_bracket.get(key, 0.0) + v
        bracket[ck] = {
            key: max(1.1, round(0.775 / v * math.exp(rng.normal(0.0, 0.15)), 1))
            for key, v in sorted(by_bracket.items())
        }
        tilt = rng.normal(0.0, 0.45, n)
        p = np.full(n, 1.0 / n) if uniform_p else _softmax(np.log(w) + tilt)
        stack[ck] = dict(zip(horses, p.tolist(), strict=True))
        decoy[ck] = dict(zip(horses, _softmax(rng.normal(0.0, 1.0, n)).tolist(), strict=True))
    order = rng.choice(n, size=3, replace=False, p=w6)
    finish = tuple(int(horses[i]) for i in order)
    return World(horses, draw, win, quinella, bracket, stack, decoy, finish)


WORLDS = {name: make_world(seed, n) for name, (_, _, _, n, seed) in CARD.items()}


def _yen(per_100: float) -> float:
    return float(10 * round(per_100 / 10))


def paid_rows(name: str, world: World | None = None) -> list[tuple[str, str, float, bool]]:
    """(pool, combination text, dividend per 100 yen, is_refund) of the race's paying rows."""
    w = WORLDS[name] if world is None else world
    w1, w2, w3 = w.finish
    fin = w.win[6]
    a, b = sorted((w1, w2))
    x, y = sorted((w.brackets[w1], w.brackets[w2]))
    rows = [
        (WIN, str(w1), _yen(fin[w1] * 100)),
        *((PLACE, str(h), _yen((1 + (fin[h] - 1) / 4) * 100)) for h in (w1, w2, w3)),
        (QUINELLA, f"{a},{b}", _yen(w.quinella[6][(a, b)] * 100)),
        (BRACKET, f"{x},{y}", _yen(w.bracket[6][(x, y)] * 100)),
        ("FORECAST", f"{w1},{w2}", _yen(fin[w1] * fin[w2] * 80)),
    ]
    if name in UNSCORED:
        rows = [(p, c, PLANTED) for p, c, _ in rows]
    return [(p, c, d, False) for p, c, d in rows]


def paid_frame(rid: str, rows: list[tuple[str, str, float, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": [rid] * len(rows),
            "pool": [p for p, _, _, _ in rows],
            "combination": [c for _, c, _, _ in rows],
            "dividend": [float(d) for _, _, d, _ in rows],
            "is_refund": [bool(r) for _, _, _, r in rows],
        }
    )


def make_board(rid: str, post: datetime, at_k: int, world: World, ck: int, *, final=False):
    at = post - timedelta(minutes=at_k)
    return RaceBoard(
        race_id=rid,
        post_utc=post,
        at_utc=at,
        capture_utc=at,
        final=final,
        win=dict(world.win[ck]),
        place={},
        wide={},
        totals={WIN: 12_000_000.0, QUINELLA: 9_000_000.0, BRACKET: 2_000_000.0},
        scratched=frozenset(),
        quinella=dict(world.quinella[ck]),
        bracket=dict(world.bracket[ck]),
    )


def make_race(name: str, *, world: World | None = None, rows=None):
    from horsetrack.countries.japan.research import predicted_final as pf

    w = WORLDS[name] if world is None else world
    day, *_ = CARD[name]
    rid, post = race_id(name), post_of(name)
    return pf.RaceInput(
        race_id=rid,
        race_date=day,
        meeting_id=meeting_id(name),
        race_class="MAIDEN",
        surface="turf",
        boards={ck: make_board(rid, post, ck, w, ck) for ck in CHECKPOINTS},
        final=make_board(rid, post, 0, w, 6, final=True),
        paid=paid_frame(rid, paid_rows(name, w) if rows is None else rows),
        brackets=dict(w.brackets),
    )


def study_races() -> list:
    return [make_race(n) for n in ("PRE", "A1", "HELD", "A2", "NOORD", "B1", "B2", "NOFIT", "C1")]


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def oof_rows(name: str, world: World | None = None, *, skip=frozenset()) -> list[dict]:
    """The race's rows of the members' export (the stack's and the decoy's), with horse_no."""
    w = WORLDS[name] if world is None else world
    day = CARD[name][0]
    start = quarter_start(day)
    train_end = pd.Timestamp(start - timedelta(days=30))
    out = []
    for stem, by_ck in ((STACK, w.stack), (DECOY, w.decoy)):
        for ck in CHECKPOINTS:
            if stem == STACK and (name, ck) in skip:
                continue
            for h, p in by_ck[ck].items():
                out.append(
                    {
                        "race_id": race_id(name),
                        "horse_id": f"{race_id(name)}-H{h:02d}",
                        "horse_no": int(h),
                        "member": f"{stem}-t{ck}",
                        "logp": math.log(p),
                        "p": float(p),
                        "member_fold": start.isoformat(),
                        "member_train_end": train_end,
                    }
                )
    return out


def oof_frame(names=tuple(CARD), worlds: Mapping[str, World] | None = None) -> pd.DataFrame:
    rows = []
    for name in names:
        world = None if worlds is None else worlds[name]
        rows += oof_rows(name, world, skip=NO_STACK_P)
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = pd.to_datetime(frame["member_train_end"]).astype("datetime64[ns]")
    return frame


# --------------------------------------------------------------------------- reference maths


def ref_band(odds: float) -> int:
    return bisect_right(BANDS, odds)


def ref_project(fold: str, pool: str, odds: float, k: int) -> float:
    """The ladder projection of a T-k price under the fold's fit (grid cell k exactly)."""
    mu = FOLD_SIGN[fold] * DIRECTION[pool][ref_band(odds)] * FOLD_BASE[k]
    return round(max(1.0, math.exp(math.log(odds) + mu)), 2)


def ref_board(name: str, ck: int, fold: str | None, world: World | None = None) -> RaceBoard:
    """The race's T-ck board projected with `fold`'s nowcast; the observed board for None."""
    w = WORLDS[name] if world is None else world
    board = make_board(race_id(name), post_of(name), ck, w, ck)
    if fold is None:
        return board
    return dataclasses.replace(
        board,
        win={h: ref_project(fold, WIN, o, ck) for h, o in board.win.items()},
        quinella={c: ref_project(fold, QUINELLA, o, ck) for c, o in board.quinella.items()},
        bracket={c: ref_project(fold, BRACKET, o, ck) for c, o in board.bracket.items()},
        final=False,
    )


@cache
def ref_plans(
    name: str, ck: int, nowcast: str | None, ordering: str, p_from: tuple[str, str, int]
) -> dict[PlanSpec, tuple]:
    """Every PLAN_GRID plan of race `name` at T-ck: the board projected with `nowcast`'s fit,
    `ordering`'s fit for both chances, and the model p of `p_from` = (member stem, race, ck)."""
    w = WORLDS[name]
    stem, p_race, p_ck = p_from
    source = WORLDS[p_race]
    p = dict((source.stack if stem == STACK else source.decoy)[p_ck])
    fit = ordering_fit(ordering)
    board = ref_board(name, ck, nowcast)
    n = len(w.horses)
    model = {
        pool: plans.model_chances(pool, p, fit, starters=n, brackets=w.brackets)
        for pool in PLAN_POOLS
    }
    crowd = {pool: plans.crowd_chances(pool, board, fit) for pool in PLAN_POOLS}
    out = {}
    for spec in PLAN_GRID:
        got = plans.build_plan(
            spec, model=model, crowd=crowd, starters=w.horses, brackets=w.brackets
        )
        out[spec] = () if got is None else tuple(tuple(int(h) for h in c) for c in got.combinations)
    return out


def ref_ratios(name: str, ck: int) -> list[float]:
    """Every model / crowd ratio the upside compares with k under the right reading."""
    w = WORLDS[name]
    fold = FOLD_OF[name]
    fit = ordering_fit(fold)
    board = ref_board(name, ck, fold)
    out = []
    for pool in PLAN_POOLS:
        model = plans.model_chances(
            pool, w.stack[ck], fit, starters=len(w.horses), brackets=w.brackets
        )
        crowd = plans.crowd_chances(pool, board, fit)
        out += [model[c] / crowd[c] for c in model.keys() & crowd.keys() if crowd[c] > 0]
    return out


def ref_settle(rows, pool: str, combos) -> tuple[float, float]:
    """(staked, returned) of 100 yen on each combination at the race's dividend rows."""
    paying: dict[tuple[int, ...], float] = {}
    refunds: set[tuple[int, ...]] = set()
    for p, text, dividend, refund in rows:
        if p != pool:
            continue
        combo = tuple(sorted(int(x) for x in text.split(",")))
        if refund:
            refunds.add(combo)
        else:
            paying[combo] = paying.get(combo, 0.0) + float(dividend)
    returned = 0.0
    for c in combos:
        key = tuple(sorted(c))
        returned += STAKE if key in refunds else paying.get(key, 0.0) * STAKE / 100.0
    return STAKE * len(combos), returned


OWN = "own"


def reading(
    *,
    nowcast_on: Mapping[str, str | None] | None = None,
    ordering_on: Mapping[str, str] | None = None,
    p_on: Callable[[str, int], tuple[str, str, int] | None] | None = None,
    races=SCORED,
    folds: Mapping[str, str] | None = None,
):
    """The per-race-checkpoint inputs of one reading of the run; the right one by default."""
    folds = {**FOLD_OF, **(folds or {})}
    nowcast_on = folds if nowcast_on is None else {**folds, **nowcast_on}
    ordering_on = folds if ordering_on is None else {**folds, **ordering_on}

    def own_p(name: str, ck: int):
        return None if (name, ck) in NO_STACK_P else (STACK, name, ck)

    p_on = own_p if p_on is None else p_on
    out = {}
    for name in races:
        for ck in CHECKPOINTS:
            source = p_on(name, ck)
            if source is None:
                continue
            out[(name, ck)] = (nowcast_on[name], ordering_on[name], source)
    return out


def ref_table(inputs=None) -> dict[tuple, tuple]:
    """(pool, cover_n, k, ck) -> (n_bets, n_tickets, n_meetings, staked, returned)."""
    inputs = reading() if inputs is None else inputs
    acc: dict[tuple, list] = {key_of(spec, ck): [0, 0, set(), 0.0, 0.0] for spec in PLAN_GRID
                              for ck in CHECKPOINTS}  # fmt: skip
    for (name, ck), (nowcast, ordering, p_from) in inputs.items():
        made = ref_plans(name, ck, nowcast, ordering, p_from)
        rows = paid_rows(name)
        for spec, combos in made.items():
            if not combos:
                continue
            staked, returned = ref_settle(rows, spec.pool, combos)
            a = acc[key_of(spec, ck)]
            a[0] += 1
            a[1] += len(combos)
            a[2].add(meeting_id(name))
            a[3] += staked
            a[4] += returned
    return {key: (a[0], a[1], len(a[2]), a[3], a[4]) for key, a in acc.items()}


def pairing_keys() -> list[tuple]:
    """(pool, cover_n, k, ck) of every cover + upside plan: each is paired with (pool, None, k)."""
    return [
        key_of(spec, ck)
        for spec in PLAN_GRID
        if spec.cover_n is not None and spec.k is not None
        for ck in CHECKPOINTS
    ]


def ref_pairings(inputs=None, *, same_races: bool = True) -> dict[tuple, tuple]:
    """(pool, cover_n, k, ck) -> (n_races, gain): cover + upside's return per 100 less
    upside-only's, both on the races where upside-only bet (both plans bet on each of them).
    `same_races=False` is the wrong reading: each plan on every race it bet (the rows' own)."""
    inputs = reading() if inputs is None else inputs
    out = {}
    for pool, n, k, ck in pairing_keys():
        cover, upside = PlanSpec(pool, n, k), PlanSpec(pool, None, k)
        races = a_staked = a_returned = b_staked = b_returned = 0
        for (name, at), (nowcast, ordering, p_from) in inputs.items():
            if at != ck:
                continue
            made = ref_plans(name, ck, nowcast, ordering, p_from)
            rows = paid_rows(name)
            both = bool(made[upside])
            if same_races and not both:
                continue
            races += both
            if made[cover]:
                s, r = ref_settle(rows, pool, made[cover])
                a_staked, a_returned = a_staked + s, a_returned + r
            if made[upside]:
                s, r = ref_settle(rows, pool, made[upside])
                b_staked, b_returned = b_staked + s, b_returned + r
        gain = None
        if a_staked > 0 and b_staked > 0:
            gain = 100.0 * a_returned / a_staked - 100.0 * b_returned / b_staked
        out[(pool, n, k, ck)] = (races, gain)
    return out


def same(a, b, tol: float = 1e-9) -> bool:
    return all(
        (x is None and y is None)
        or (x is not None and y is not None and abs(x - y) <= tol * max(1.0, abs(y)))
        for x, y in zip(a, b, strict=True)
    )


def same_table(a: Mapping, b: Mapping) -> bool:
    return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)


RIGHT = ref_table()
RIGHT_PAIRS = ref_pairings()


def _swap(mapping: Mapping[str, str], a: str, b: str) -> dict[str, str]:
    return {name: (b if fold == a else a if fold == b else fold) for name, fold in mapping.items()}


def _check_reference() -> None:
    measured = [key for key, v in RIGHT.items() if v[0]]
    assert len(measured) >= 0.9 * len(RIGHT), "most variants must bet somewhere"
    for pool in PLAN_POOLS:
        upside = [v for (p, n, k, _), v in RIGHT.items() if p == pool and n is None]
        assert len({v[1] for v in upside}) >= 3, f"k does not move {pool}'s upside"
    assert any(RIGHT[(p, n, k, 11)] != RIGHT[(p, n, k, 6)] for p, n, k, _ in RIGHT)

    # no ratio sits on a k of the grid: a rounding of the same maths picks the same tickets
    ks = sorted({float(s.k) for s in PLAN_GRID if s.k is not None})
    gaps = [abs(r / k - 1.0) for name in SCORED for ck in CHECKPOINTS for r in
            ref_ratios(name, ck) for k in ks]  # fmt: skip
    assert min(gaps) > 1e-6, min(gaps)

    def differs(inputs) -> bool:
        return not same_table(ref_table(inputs), RIGHT)

    # the nowcast: one shared fold, swapped folds, no projection
    for fold in SCORED_FOLDS:
        assert differs(reading(nowcast_on=dict.fromkeys(SCORED, fold))), f"nowcast {fold}"
    assert differs(reading(nowcast_on=_swap(FOLD_OF, "2020Q1", "2020Q2")))
    assert differs(reading(nowcast_on=dict.fromkeys(SCORED, None))), "the observed boards"
    # the ordering: one shared fold's, swapped
    for fold in SCORED_FOLDS:
        assert differs(reading(ordering_on=dict.fromkeys(SCORED, fold))), f"ordering {fold}"
    assert differs(reading(ordering_on=_swap(FOLD_OF, "2020Q1", "2020Q4")))
    # the model p: the other checkpoint's, another member's, B2 at T-11 from its T-6 p
    other = {11: 6, 6: 11}
    assert differs(reading(p_on=lambda n, ck: (STACK, n, other[ck]))), "the other checkpoint's p"
    decoy = reading(p_on=lambda n, ck: None if (n, ck) in NO_STACK_P else (DECOY, n, ck))
    assert differs(decoy), "the decoy member's p"
    assert differs(reading(p_on=lambda n, ck: (STACK, n, 6 if (n, ck) in NO_STACK_P else ck)))
    # the pairing on the races both plans bet differs from the rows' own difference
    loose = ref_pairings(same_races=False)
    assert any(not same(RIGHT_PAIRS[key], loose[key]) for key in RIGHT_PAIRS)
    assert sum(1 for v in RIGHT_PAIRS.values() if v[1] is not None) >= 20


_check_reference()


def leaked_table(name: str) -> dict:
    """The table with the unscored race `name` scored too (its own fold's fits, or 2020Q1's)."""
    fold = both_fits(CARD[name][0]) or "2020Q1"
    inputs = reading(races=(*SCORED, name), folds={name: fold})
    return ref_table(inputs)


# --------------------------------------------------------------------------- registries


def temp_registry(root):
    return S.temp_registry(root)


def files_under(folder):
    return S.files_under(folder)
