"""Synthetic inputs and reference maths for #1028's tests (test_coplacer_refine.py).

The co-placer refinement family: E15 (Place on the projected Win ranks 2-3 behind a favourite at or
under 1.5) over a grid of favourite thresholds, rank sets and a stack filter k, at T-11 and T-6 on
#798's races, each projected by its own fold's nowcast; and the 10am family, the grid with k None
on JRDB's 10am board.

Nothing here imports `research.coplacer_refine`. Of `research.predicted_final` only the
`RaceInput` dataclass is used (to hold the races) and, in `_check_reference`, #798's landed
projector (`project_board`) to confirm the written-out ladder below is the same maths. The
reference re-derives every pick from the inputs: the T-k Win board projected with the race's own
fold's synthetic nowcast (`ref_project`: exp(ln odds + mu(k, band)), floored at 1 and rounded to two
decimals), the Win ranks by ascending projected price (ties to the lower horse number), the Place
chances through #815's landed maths (`betting.plans.model_chances` of the stack's p and
`plans.crowd_chances` on the projection, both with the fold's ordering fit, the places for the
field at the start of sales), and the settlement written out (`ref_paid`: a paying Place row's
dividend per 100 yen, a refund row the 100 yen back, else nothing; a race without a Place row is no
bet).

`_check_reference` asserts at import that the fixture tells the readings apart: one shared fold's
nowcast, the observed (unprojected) boards, one shared ordering, the other checkpoint's p and
another stack's p each give another table; k moves the filtered picks; no model / crowd ratio sits
on a k of the grid; the pairing on plain E15's races differs from the rows' plain difference and
from the races both bet; and on the 10am races the final prices would select otherwise. Every
price, dividend, fit and prediction is made up (D21).
"""

from __future__ import annotations

import itertools
import json
import math
from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import predicted_final_v2_support as S

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.board.snapshot import DecisionGrid, RaceBoard
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.nowcast_folds import FoldFit, FoldNowcasts
from horsetrack.countries.japan.models.v0.ordering import OrderingFit, OrderingFolds

UTC = timezone.utc
JST = ZoneInfo("Asia/Tokyo")
DATA_VAR = S.DATA_VAR
FAMILY = "japan-coplacer-refine-v1"
FAMILY_10AM = "japan-coplacer-refine-10am-v1"
TICKET = 1028
CHECKPOINTS = (11, 6)
STACK = "stack_c4_v2"  # the stack whose live fit the pointer names at freeze
STACK_FAMILY = "japan-ensemble-c4-v2"
OTHER_STACK = "stack_c4_v9"  # another stack's rows in the same export, and a later pointer's
OTHER_FAMILY = "japan-ensemble-c4-v9"
SEED, N_BOOT = 1028, 60
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
STAKE = 100.0
PLANTED = 99_990.0  # every dividend of an unscored race: scoring one moves every total
E15_RULE = "e15:PLACE:ranks2-3:fav-le1.5"

FAV_MAXES = (1.3, 1.4, 1.5, 1.6, 1.8, 2.0)
RANK_SETS = ((2, 3), (2, 3, 4), (2,), (3,))
KS = (None, 1.0, 1.1, 1.25)
GRID_KEYS = tuple((f, r, k) for f in FAV_MAXES for r in RANK_SETS for k in KS)
PLAIN = (1.5, (2, 3), None)
FILTERED = tuple(key for key in GRID_KEYS if key[2] is not None)
UNFILTERED = tuple(key for key in GRID_KEYS if key[2] is None)
assert len(GRID_KEYS) == 96 and len(FILTERED) == 72 and len(UNFILTERED) == 24


def label(k: int) -> str:
    return f"predicted_final@T-{k}"


def key_of(fav_max, ranks, k) -> tuple:
    """A variant's identity, normalised: (fav_max, ranks as a tuple of ints, k or None)."""
    return (
        round(float(fav_max), 6),
        tuple(int(r) for r in ranks),
        None if k is None else round(float(k), 6),
    )


def unfiltered(key: tuple) -> tuple:
    return (key[0], key[1], None)


# --------------------------------------------------------------------------- folds and fits

BANDS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # band = cut points at or below the odds: 0..6
# mu(fold, pool, k, band) = FOLD_SIGN[fold] * DIRECTION[pool][band] * FOLD_BASE[k]: the favourite
# band (under 2.0) and the 2-5 band lengthen under a positive sign while 5-10 shortens, so a
# runner at 4.8 and one at 5.3 swap places under one fold and not under another.
DIRECTION = {
    WIN: (0.5, 0.6, -0.6, 0.3, 0.5, 0.0, 0.0),
    PLACE: (0.2,) * 7,
    WIDE: (0.2,) * 7,
}
FOLD_BASE = {11: 0.20, 6: 0.10}
# (test_start, test_end, train_end) of each synthetic quarter
FOLD_WINDOWS = {
    "2020Q1": (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 24)),
    "2020Q2": (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 24)),
    "2020Q3": (date(2020, 7, 1), date(2020, 9, 30), date(2020, 6, 23)),
    "2020Q4": (date(2020, 10, 1), date(2020, 12, 31), date(2020, 9, 23)),
    "2026Q4": (date(2026, 10, 1), date(2026, 12, 31), date(2026, 9, 23)),
}
# the nowcast's sign per fold; 2020Q3's nowcast fit failed (no entry: nowcast_for raises KeyError)
FOLD_SIGN = {"2020Q1": 1.0, "2020Q2": -1.0, "2020Q4": 0.5, "2026Q4": 0.8}
# the ordering fit's (lambda2, lambda3) per fold: every quarter has one
LAMBDAS = {
    "2020Q1": (0.70, 0.55),
    "2020Q2": (1.00, 1.00),
    "2020Q3": (0.90, 0.80),
    "2020Q4": (1.35, 0.80),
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


def fold_nowcast(fold: str) -> NowcastV0:
    return make_nowcast(FOLD_SIGN[fold], nowcast_fit_id(fold))


def fold_nowcasts() -> FoldNowcasts:
    """A real FoldNowcasts of the synthetic quarters; 2020Q3's fit failed."""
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
    windows = tuple((start, end, fold) for fold, (start, end, _) in FOLD_WINDOWS.items())
    return OrderingFolds(windows, {fold: ordering_fit(fold) for _, _, fold in windows})


class Spy:
    """A per-date lookup that records each date it is asked for."""

    def __init__(self, lookup: Callable) -> None:
        self.lookup = lookup
        self.asked: list[date] = []

    def __call__(self, race_date):
        self.asked.append(S.as_day(race_date))
        return self.lookup(race_date)


def fold_of(day: date) -> str | None:
    for fold, (start, end, _) in FOLD_WINDOWS.items():
        if start <= day <= end:
            return fold
    return None


# --------------------------------------------------------------------------- the races


@dataclass(frozen=True)
class Race:
    """One synthetic development race: its Win boards at T-11 and T-6 (observed), the runners
    scratched before T-11 (still drawn: Place pays for the field at the start of sales), its Place
    dividends per 100 yen by horse and the horses whose Place tickets are refunded."""

    day: date
    venue: str
    no: int
    win: Mapping[int, Mapping[int, float]]
    place_pays: Mapping[int, float]
    refunds: frozenset[int] = frozenset()
    scratched: frozenset[int] = frozenset()
    uniform_at: frozenset[int] = frozenset()  # checkpoints where the stack's p is the same for all
    has_place: bool = True


def _same(board: Mapping[int, float]) -> dict[int, dict[int, float]]:
    return {11: dict(board), 6: dict(board)}


_UNSCORED_BOARD = {1: 1.20, 2: 3.0, 3: 4.0, 4: 5.5, 5: 9.0, 6: 14.0, 7: 25.0, 8: 50.0}
_PLANTED_PAYS = {h: PLANTED for h in (2, 3, 4)}

RACES: dict[str, Race] = {
    # 2020Q1 (sign +1): the projection lengthens the favourite and swaps 4.8 and 5.3
    "A1": Race(
        date(2020, 2, 15),
        "NAK",
        1,
        {
            11: {
                1: 4.8,
                2: 1.25,
                3: 5.3,
                4: 3.2,
                5: 8.0,
                6: 12.0,
                7: 18.0,
                8: 30.0,
                9: 60.0,
                10: 95.0,
            },
            6: {
                1: 4.6,
                2: 1.30,
                3: 5.4,
                4: 3.4,
                5: 8.5,
                6: 11.0,
                7: 19.0,
                8: 32.0,
                9: 55.0,
                10: 99.0,
            },
        },  # fmt: skip
        {4: 170.0, 2: 110.0, 1: 290.0},
    ),
    # five drawn, two scratched before T-11: three priced, Place still pays two places
    "T3": Race(
        date(2020, 2, 15),
        "NAK",
        2,
        {11: {1: 3.5, 2: 1.30, 3: 4.5}, 6: {1: 3.6, 2: 1.35, 3: 4.4}},
        {1: 190.0, 2: 110.0},
        refunds=frozenset({4, 5}),
        scratched=frozenset({4, 5}),
    ),
    # horse 4 (rank 3 at both checkpoints) is scratched after T-6: its Place ticket is refunded
    "RF": Race(
        date(2020, 2, 15),
        "NAK",
        3,
        {
            11: {1: 5.5, 2: 2.8, 3: 1.40, 4: 3.9, 5: 11.0, 6: 16.0, 7: 26.0, 8: 45.0, 9: 80.0},
            6: {1: 5.6, 2: 2.9, 3: 1.40, 4: 4.0, 5: 10.5, 6: 17.0, 7: 24.0, 8: 48.0, 9: 85.0},
        },
        {1: 420.0, 2: 160.0, 3: 110.0},
        refunds=frozenset({4}),
    ),
    "A2": Race(
        date(2020, 3, 21),
        "NAK",
        2,
        {
            11: {1: 2.6, 2: 6.5, 3: 1.36, 4: 4.4, 5: 9.0, 6: 14.0, 7: 21.0, 8: 40.0, 9: 75.0},
            6: {1: 2.7, 2: 6.0, 3: 1.45, 4: 4.2, 5: 9.5, 6: 13.0, 7: 23.0, 8: 38.0, 9: 70.0},
        },
        {1: 230.0, 3: 110.0, 5: 350.0},
    ),
    "A3": Race(
        date(2020, 3, 21),
        "NAK",
        3,
        {
            11: {1: 10.5, 2: 9.5, 3: 12.5, 4: 1.60, 5: 13.5, 6: 16.0, 7: 19.0, 8: 25.0},
            6: {1: 11.0, 2: 10.0, 3: 12.0, 4: 1.70, 5: 13.0, 6: 15.0, 7: 18.0, 8: 24.0},
        },
        {2: 330.0, 4: 110.0, 6: 610.0},
        uniform_at=frozenset({6}),  # a flat field behind the favourite: equal p rates it higher
    ),
    # 2020Q2 (sign -1): the projection shortens the favourite
    "B1": Race(
        date(2020, 5, 16),
        "TOK",
        1,
        {
            11: {
                1: 1.50,
                2: 5.2,
                3: 4.7,
                4: 3.6,
                5: 9.0,
                6: 13.0,
                7: 19.0,
                8: 28.0,
                9: 52.0,
                10: 90.0,
            },
            6: {
                1: 1.55,
                2: 5.1,
                3: 4.9,
                4: 3.5,
                5: 9.5,
                6: 12.5,
                7: 20.0,
                8: 29.0,
                9: 50.0,
                10: 88.0,
            },
        },  # fmt: skip
        {3: 240.0, 1: 110.0, 2: 300.0},
    ),
    # the stack's p at T-11 is the same for every runner: a within-race shuffle changes nothing
    "B2": Race(
        date(2020, 5, 16),
        "TOK",
        2,
        {
            11: {1: 12.0, 2: 1.95, 3: 13.0, 4: 14.0, 5: 16.0, 6: 18.0, 7: 22.0, 8: 26.0},
            6: {1: 12.5, 2: 1.40, 3: 12.0, 4: 15.0, 5: 15.5, 6: 19.0, 7: 21.0, 8: 28.0},
        },
        {1: 380.0, 5: 450.0, 3: 360.0},
        uniform_at=frozenset({11}),
    ),
    # a heavy favourite everywhere, but no Place dividend row: no bet
    "NP": Race(
        date(2020, 5, 16),
        "TOK",
        3,
        _same({1: 1.30, 2: 3.0, 3: 4.2, 4: 6.5, 5: 11.0, 6: 19.0, 7: 33.0, 8: 60.0}),
        {},
        has_place=False,
    ),
    # 2020Q4 (sign 0.5)
    "C1": Race(
        date(2020, 11, 7),
        "KYO",
        3,
        {
            11: {
                1: 3.8,
                2: 4.1,
                3: 1.30,
                4: 7.5,
                5: 2.9,
                6: 12.0,
                7: 15.0,
                8: 22.0,
                9: 30.0,
                10: 45.0,
                11: 70.0,
                12: 120.0,
            },
            6: {
                1: 3.9,
                2: 4.0,
                3: 1.15,
                4: 7.0,
                5: 3.0,
                6: 12.5,
                7: 14.0,
                8: 24.0,
                9: 31.0,
                10: 47.0,
                11: 66.0,
                12: 115.0,
            },
        },  # fmt: skip
        {5: 160.0, 3: 110.0, 2: 330.0},
    ),
    # no favourite at or under 2.0: no variant bets
    "D1": Race(
        date(2020, 11, 7),
        "KYO",
        4,
        {
            11: {1: 2.4, 2: 3.1, 3: 4.0, 4: 6.0, 5: 9.0, 6: 15.0, 7: 28.0, 8: 55.0},
            6: {1: 2.1, 2: 3.3, 3: 4.2, 4: 6.2, 5: 8.5, 6: 16.0, 7: 26.0, 8: 58.0},
        },
        {1: 120.0, 2: 150.0, 3: 200.0},
    ),
    # five runners, two places
    "C2": Race(
        date(2020, 11, 8),
        "KYO",
        1,
        {
            11: {1: 1.45, 2: 3.4, 3: 6.0, 4: 9.0, 5: 15.0},
            6: {1: 1.42, 2: 3.6, 3: 5.6, 4: 9.5, 5: 14.0},
        },
        {2: 150.0, 1: 110.0},
    ),
    # unscored: before every fold, in the fold whose nowcast failed, and on a holdout day
    "PRE": Race(date(2019, 11, 2), "TOK", 1, _same(_UNSCORED_BOARD), _PLANTED_PAYS),
    "Q3R": Race(date(2020, 8, 8), "NII", 1, _same(_UNSCORED_BOARD), _PLANTED_PAYS),
    "HELD": Race(S.HELD_DAY, "TOK", 1, _same(_UNSCORED_BOARD), _PLANTED_PAYS),
}
SCORED = ("A1", "T3", "RF", "A2", "A3", "B1", "B2", "NP", "C1", "D1", "C2")
UNSCORED = ("PRE", "Q3R", "HELD")
STUDY_ORDER = ("PRE", "A1", "T3", "HELD", "RF", "A2", "A3", "Q3R", "B1", "B2", "NP", "C1", "D1",
               "C2")  # fmt: skip
# (race, checkpoint) where the stack's p is the same for every runner
UNIFORM = tuple((n, ck) for n in SCORED for ck in CHECKPOINTS if ck in RACES[n].uniform_at)
assert UNIFORM == (("A3", 6), ("B2", 11)), UNIFORM
FOLD_OF = {name: fold_of(RACES[name].day) for name in SCORED}
assert all(FOLD_OF[n] in SCORED_FOLDS for n in SCORED), FOLD_OF
assert fold_of(RACES["PRE"].day) is None and fold_of(RACES["Q3R"].day) == "2020Q3"
assert fold_of(RACES["HELD"].day) == "2026Q4" and is_holdout_day("japan", RACES["HELD"].day)
assert not any(is_holdout_day("japan", RACES[n].day) for n in SCORED)


def race_id(name: str) -> str:
    r = RACES[name]
    return f"jra:{r.day.isoformat()}:{r.venue}:{r.no:02d}"


def meeting_id(name: str) -> str:
    r = RACES[name]
    return f"jra:{r.day.isoformat()}:{r.venue}"


NAME_OF = {race_id(n): n for n in RACES}


def post_of(name: str) -> datetime:
    r = RACES[name]
    return datetime(r.day.year, r.day.month, r.day.day, 1, 0, tzinfo=UTC) + timedelta(
        minutes=30 * r.no
    )


def drawn(name: str) -> tuple[int, ...]:
    r = RACES[name]
    return tuple(sorted(set(r.win[11]) | set(r.scratched)))


def brackets_of(name: str) -> dict[int, int]:
    return {h: (h + 1) // 2 for h in drawn(name)}


def make_board(name: str, ck: int, win: Mapping[int, float] | None = None) -> RaceBoard:
    """The race's observed board at T-ck (or `win` in its place): Win prices only."""
    r = RACES[name]
    post = post_of(name)
    at = post - timedelta(minutes=ck)
    return RaceBoard(
        race_id=race_id(name),
        post_utc=post,
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(r.win[ck] if win is None else win),
        place={},
        wide={},
        totals={WIN: 12_000_000.0, PLACE: 5_000_000.0},
        scratched=frozenset(r.scratched),
    )


def paid_rows(name: str) -> list[tuple[str, str, float, bool]]:
    """(pool, combination, dividend per 100 yen, is_refund) of the race's dividends rows."""
    r = RACES[name]
    rows = []
    if r.place_pays or not r.has_place:
        winner = min(r.win[6], key=lambda h: (r.win[6][h], h))
        rows.append((WIN, str(winner), 250.0, False))
    if r.has_place:
        rows += [(PLACE, str(h), float(d), False) for h, d in r.place_pays.items()]
        rows += [(PLACE, str(h), 100.0, True) for h in sorted(r.refunds)]
    return rows


def paid_frame(name: str) -> pd.DataFrame:
    rows = paid_rows(name)
    return pd.DataFrame(
        {
            "race_id": [race_id(name)] * len(rows),
            "pool": [p for p, _, _, _ in rows],
            "combination": [c for _, c, _, _ in rows],
            "dividend": [float(d) for _, _, d, _ in rows],
            "is_refund": [bool(x) for _, _, _, x in rows],
        }
    )


def make_race(name: str):
    from horsetrack.countries.japan.research import predicted_final as pf

    r = RACES[name]
    return pf.RaceInput(
        race_id=race_id(name),
        race_date=r.day,
        meeting_id=meeting_id(name),
        race_class="MAIDEN",
        surface="turf",
        boards={ck: make_board(name, ck) for ck in CHECKPOINTS},
        final=None,
        paid=paid_frame(name),
        brackets=brackets_of(name),
    )


def study_races(names=STUDY_ORDER) -> list:
    return [make_race(n) for n in names]


# --------------------------------------------------------------------------- the stack's p


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _stack_p() -> dict[str, dict[str, dict[int, dict[int, float]]]]:
    """stem -> race -> checkpoint -> horse -> p, for the priced runners of every race."""
    out: dict[str, dict[str, dict[int, dict[int, float]]]] = {STACK: {}, OTHER_STACK: {}}
    for i, name in enumerate(RACES):
        r = RACES[name]
        for ck in CHECKPOINTS:
            horses = sorted(r.win[ck])
            n = len(horses)
            inv = np.array([1.0 / r.win[ck][h] for h in horses])
            q = inv / inv.sum()
            rng = np.random.default_rng([1028, i, ck])
            tilt = rng.normal(0.0, 0.8, n)
            p = np.full(n, 1.0 / n) if ck in r.uniform_at else _softmax(np.log(q) + tilt)
            other = _softmax(rng.normal(0.0, 1.0, n))
            out[STACK].setdefault(name, {})[ck] = dict(zip(horses, p.tolist(), strict=True))
            out[OTHER_STACK].setdefault(name, {})[ck] = dict(
                zip(horses, other.tolist(), strict=True)
            )
    return out


STACK_P = _stack_p()


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def stack_frame(names=tuple(RACES), stems=(STACK, OTHER_STACK)) -> pd.DataFrame:
    """The members' export (`plans_run.load_stack`'s shape) of both stacks: race_id, horse_id,
    horse_no, member ('<stem>-t<k>'), logp, p, member_fold, member_train_end."""
    rows = []
    for name in names:
        start = quarter_start(RACES[name].day)
        train_end = pd.Timestamp(start - timedelta(days=30))
        for stem in stems:
            for ck in CHECKPOINTS:
                for h, p in STACK_P[stem][name][ck].items():
                    rows.append(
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
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = pd.to_datetime(frame["member_train_end"]).astype("datetime64[ns]")
    return frame


# --------------------------------------------------------------------------- reference maths


def ref_band(odds: float) -> int:
    return bisect_right(BANDS, odds)


def ref_project(fold: str, odds: float, k: int) -> float:
    """The ladder projection of a T-k Win price under the fold's fit (grid cell k exactly)."""
    mu = FOLD_SIGN[fold] * DIRECTION[WIN][ref_band(odds)] * FOLD_BASE[k]
    return round(max(1.0, math.exp(math.log(odds) + mu)), 2)


def ref_win(name: str, ck: int, fold: str | None) -> dict[int, float]:
    """The race's T-ck Win board projected with `fold`'s nowcast; the observed one for None."""
    board = RACES[name].win[ck]
    if fold is None:
        return dict(board)
    return {h: ref_project(fold, o, ck) for h, o in board.items()}


def ranked(win: Mapping[int, float]) -> list[int]:
    return sorted(win, key=lambda h: (win[h], h))


def ref_pick(
    key: tuple,
    win: Mapping[int, float],
    model: Mapping[tuple, float] | None = None,
    crowd: Mapping[tuple, float] | None = None,
) -> frozenset[int]:
    """The horses `key` = (fav_max, ranks, k) buys Place on (empty: no bet): the projected Win
    ranks (ties to the lower horse number); fires when the favourite is at or under fav_max and
    every rank is priced; with k, a runner stays when model >= k x crowd (both present)."""
    fav_max, ranks, k = key
    order = ranked(win)
    if not order or win[order[0]] > fav_max or max(ranks) > len(order):
        return frozenset()
    chosen = [order[r - 1] for r in ranks]
    if k is not None:
        model, crowd = model or {}, crowd or {}
        chosen = [
            h for h in chosen if (h,) in model and (h,) in crowd and model[(h,)] >= k * crowd[(h,)]
        ]
    return frozenset(chosen)


@cache
def ref_chances(name: str, ck: int, nowcast: str | None, ordering: str, p_from: tuple) -> tuple:
    """(model, crowd) Place chances of race `name` at T-ck: the board projected with `nowcast`'s
    fit, `ordering`'s fit for both, the model p of `p_from` = (stem, race, ck)."""
    stem, p_race, p_ck = p_from
    fit = ordering_fit(ordering)
    board = make_board(name, ck, ref_win(name, ck, nowcast))
    crowd = plans.crowd_chances(PLACE, board, fit)
    p = {h: v for h, v in STACK_P[stem][p_race][p_ck].items() if h in board.win}
    model = plans.model_chances(
        PLACE, p, fit, starters=len(drawn(name)), brackets=brackets_of(name)
    )
    return model, crowd


def reading(
    *,
    nowcast_on: Mapping[str, str | None] | None = None,
    ordering_on: Mapping[str, str] | None = None,
    p_on: Callable[[str, int], tuple] | None = None,
    races=SCORED,
) -> dict[tuple[str, int], tuple]:
    """Per (race, checkpoint) the inputs of one reading of the run; the right one by default:
    each race's own fold's nowcast and ordering, the frozen stack's p of that race and k."""
    nowcast_on = {**FOLD_OF, **(nowcast_on or {})}
    ordering_on = {**FOLD_OF, **(ordering_on or {})}
    p_on = p_on or (lambda name, ck: (STACK, name, ck))
    return {
        (name, ck): (nowcast_on[name], ordering_on[name], p_on(name, ck))
        for name in races
        for ck in CHECKPOINTS
    }


def ref_picks(inputs=None, keys=GRID_KEYS) -> dict[tuple, dict[str, frozenset[int]]]:
    """(key, ck) -> {race: horses bought} over the races with a Place dividend row."""
    inputs = reading() if inputs is None else inputs
    out: dict[tuple, dict[str, frozenset[int]]] = {
        (key, ck): {} for key in keys for ck in CHECKPOINTS
    }
    for (name, ck), (nowcast, ordering, p_from) in inputs.items():
        if not RACES[name].has_place:
            continue
        win = ref_win(name, ck, nowcast)
        model, crowd = ref_chances(name, ck, nowcast, ordering, p_from)
        for key in keys:
            got = ref_pick(key, win, model, crowd)
            if got:
                out[(key, ck)][name] = got
    return out


def ref_paid(name: str, horse: int) -> float:
    """What 100 yen on Place `horse` returns: 100 back on a refund, the dividend when it paid."""
    r = RACES[name]
    if horse in r.refunds:
        return STAKE
    return float(r.place_pays.get(horse, 0.0)) * STAKE / 100.0


def ref_totals(picks: Mapping[str, frozenset[int]]) -> tuple[int, int, float, float, int]:
    """(races bet, tickets, staked, returned, meetings) of one variant's picks."""
    tickets = sum(len(h) for h in picks.values())
    returned = sum(ref_paid(n, h) for n, hs in picks.items() for h in hs)
    return len(picks), tickets, STAKE * tickets, returned, len({meeting_id(n) for n in picks})


def ref_return(picks: Mapping[str, frozenset[int]]) -> float | None:
    _, _, staked, returned, _ = ref_totals(picks)
    return 100.0 * returned / staked if staked > 0 else None


def ref_gain(
    table: Mapping[tuple, Mapping[str, frozenset[int]]], key: tuple, ck: int, *, on: str = "plain"
) -> float | None:
    """The variant's return per 100 yen less plain E15's on the same races. `on`: "plain" (the
    races plain E15 bet: the variant's bets among them, plain E15's on all of them; the contract),
    "both" (the races both bet) or "own" (each on its own races: the rows' plain difference)."""
    mine, base = table[(key, ck)], table[(PLAIN, ck)]
    if on == "plain":
        races = set(base)
    elif on == "both":
        races = set(base) & set(mine)
    else:
        races = None
    a = {n: h for n, h in mine.items() if races is None or n in races}
    b = {n: h for n, h in base.items() if races is None or n in races}
    ra, rb = ref_return(a), ref_return(b)
    return None if ra is None or rb is None else ra - rb


RIGHT = ref_picks()


def _differs(inputs, keys=GRID_KEYS) -> bool:
    return ref_picks(inputs, keys) != {k: v for k, v in RIGHT.items() if k[0] in keys}


def placebo_possible(name: str, ck: int, key: tuple, picks: frozenset[int]) -> bool:
    """Whether a within-race shuffle of the stack's p can make filtered `key` buy `picks` at T-ck.

    The Place chances are symmetric in the runners' labels (the discounted Harville ordering on
    the renormalised p), so permuting p among a race's runners permutes their model Place
    chances: a runner given another's p gets that runner's chance. `picks` is possible when some
    injective assignment of the race's own model chances to the variant's ranked runners keeps
    exactly `picks` (model >= k x crowd, within a relative 1e-9 either way)."""
    fav_max, ranks, k = key
    fold = FOLD_OF[name]
    win = ref_win(name, ck, fold)
    candidates = sorted(ref_pick((fav_max, ranks, None), win))
    if not candidates:
        return not picks
    if not picks <= set(candidates):
        return False
    model, crowd = ref_chances(name, ck, fold, fold, (STACK, name, ck))
    chances = [model.get((h,), 0.0) for h in sorted(win)]
    for chosen in itertools.permutations(range(len(chances)), len(candidates)):
        ok = True
        for h, i in zip(candidates, chosen, strict=True):
            c = crowd.get((h,))
            if c is None:
                ok = h not in picks
            elif h in picks:
                ok = chances[i] >= k * c * (1 - 1e-9)
            else:
                ok = chances[i] < k * c * (1 + 1e-9)
            if not ok:
                break
        if ok:
            return True
    return False


def _check_reference() -> None:
    from horsetrack.countries.japan.research import predicted_final as pf

    # the written-out ladder is #798's projector on every scored board
    for name in SCORED:
        for ck in CHECKPOINTS:
            got = pf.project_board(
                make_board(name, ck), nowcast=fold_nowcast(FOLD_OF[name]), checkpoint_min=ck
            )
            assert got.win == ref_win(name, ck, FOLD_OF[name]), (name, ck, got.win)

    # most variants bet somewhere; (1.3, ...) never at T-11 (a failure row), at T-6 once
    measured = [key for key, picks in RIGHT.items() if picks]
    assert len(measured) >= 0.75 * len(RIGHT), len(measured)
    for ranks in RANK_SETS:
        assert not RIGHT[((1.3, ranks, None), 11)], ranks
        assert RIGHT[((1.3, ranks, None), 6)], ranks
    # every rank set and threshold moves the picks; k moves the filtered picks
    plain11 = RIGHT[(PLAIN, 11)]
    for key in UNFILTERED:
        if key != PLAIN and key[0] <= 1.5:
            assert any(RIGHT[(key, ck)] != RIGHT[(PLAIN, ck)] for ck in CHECKPOINTS), key
    assert plain11 and RIGHT[((2.0, (2, 3), None), 11)] != plain11
    for f in FAV_MAXES:
        for ranks in RANK_SETS:
            if f == 1.3:
                continue
            tables = [
                tuple(sorted(RIGHT[((f, ranks, k), ck)].items())) for k in KS for ck in CHECKPOINTS
            ]
            assert len(set(tables)) >= 3, (f, ranks)
    for k in KS[1:]:
        assert any(RIGHT[((1.5, (2, 3), k), ck)] != RIGHT[(PLAIN, ck)] for ck in CHECKPOINTS), k
        kept = [h for ck in CHECKPOINTS for h in RIGHT[((2.0, (2, 3, 4), k), ck)].values()]
        assert sum(len(h) for h in kept) >= 3, k
    # no model / crowd ratio sits on a k of the grid
    for name in SCORED:
        for ck in CHECKPOINTS:
            model, crowd = ref_chances(name, ck, FOLD_OF[name], FOLD_OF[name], (STACK, name, ck))
            for c in model.keys() & crowd.keys():
                for k in KS[1:]:
                    assert abs(model[c] / (k * crowd[c]) - 1.0) > 1e-6, (name, ck, c, k)

    # the nowcast: one shared fold's, the observed boards
    for fold in SCORED_FOLDS:
        assert _differs(reading(nowcast_on=dict.fromkeys(SCORED, fold)), UNFILTERED), fold
    assert _differs(reading(nowcast_on=dict.fromkeys(SCORED, None)), UNFILTERED), "observed"
    # the ordering: one shared fold's (filtered picks only)
    for fold in SCORED_FOLDS:
        assert _differs(reading(ordering_on=dict.fromkeys(SCORED, fold)), FILTERED), fold
    # the p: the other checkpoint's, another stack's
    other = {11: 6, 6: 11}
    assert _differs(reading(p_on=lambda n, ck: (STACK, n, other[ck])), FILTERED)
    assert _differs(reading(p_on=lambda n, ck: (OTHER_STACK, n, ck)), FILTERED)
    for name in POINTER_RACES:
        sub = reading(races=(name,))
        moved = reading(races=(name,), p_on=lambda n, ck: (OTHER_STACK, n, ck))
        assert ref_picks(sub, FILTERED) != ref_picks(moved, FILTERED), name

    # the pairing on plain E15's races differs from the races both bet and from the rows' own
    on_both = on_own = 0
    for key in GRID_KEYS:
        for ck in CHECKPOINTS:
            right = ref_gain(RIGHT, key, ck)
            on_both += right != ref_gain(RIGHT, key, ck, on="both")
            on_own += right != ref_gain(RIGHT, key, ck, on="own")
    assert on_both >= 10 and on_own >= 10, (on_both, on_own)
    assert sum(1 for key in GRID_KEYS for ck in CHECKPOINTS if ref_gain(RIGHT, key, ck)) >= 40

    # the placebo: where the stack's p is uniform the filter keeps something and a within-race
    # shuffle cannot move it, while the other checkpoint's p does; the real picks are possible
    kept = [RIGHT[(key, ck)].get(n) for n, ck in UNIFORM for key in FILTERED]
    assert sum(1 for x in kept if x) >= 4, kept
    moved = ref_picks(reading(p_on=lambda n, ck: (STACK, n, other[ck])), FILTERED)
    for n, ck in UNIFORM:
        assert any(moved[(key, ck)].get(n) != RIGHT[(key, ck)].get(n) for key in FILTERED), (n, ck)
    for name in SCORED:
        for ck in CHECKPOINTS:
            for key in FILTERED:
                picks = RIGHT[(key, ck)].get(name, frozenset())
                assert placebo_possible(name, ck, key, picks), (name, ck, key, picks)


POINTER_RACES = ("A1", "B1", "C2")  # the pointer test's small run


# --------------------------------------------------------------------------- registries, pointer


def temp_registry(root: Path):
    return S.temp_registry(root)


def files_under(folder: Path) -> list[Path]:
    return S.files_under(folder)


def write_pointer(data: Path, *, stack: str, family: str, fit_id: str) -> Path:
    """`models/japan/v0/current.json` under `data` with an "ensemble" entry naming the live fit
    file `ensemble-<fit_id>.json` of `family`, whose member (the stack) is `stack`."""
    folder = data / "models" / "japan" / "v0"
    folder.mkdir(parents=True, exist_ok=True)
    fit = {
        "model": "ensemble_c4",
        "family_id": family,
        "member": stack,
        "members": ["board_flow_v1", "form_ae_v1"],
        "provisional": True,
        "fit_id": fit_id,
        "checkpoints": {},
    }
    (folder / f"ensemble-{fit_id}.json").write_text(json.dumps(fit), encoding="utf-8")
    pointer = folder / "current.json"
    current = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    current["ensemble"] = {
        "members": ["board_flow_v1", "form_ae_v1"],
        "fit": f"ensemble-{fit_id}.json",
        "provisional": True,
    }
    pointer.write_text(json.dumps(current), encoding="utf-8")
    return pointer


# --------------------------------------------------------------------------- the 10am family


@dataclass(frozen=True)
class TenAm:
    """One race of the 10am study: its post (JST), JRDB's 10am Win figures (None: no figure), the
    final Win prices (never to be read for the selection), its Place dividends and refunds."""

    day: date
    venue: str
    no: int
    post: str
    win10: Mapping[int, float | None]
    win_final: Mapping[int, float]
    place_pays: Mapping[int, float]
    refunds: frozenset[int] = frozenset()
    scratched: frozenset[int] = frozenset()
    has_place: bool = True
    held: bool = False


def _tail(n: int, start: int) -> dict[int, float]:
    prices = (9.5, 14.0, 21.0, 33.0, 48.0, 75.0, 110.0)
    return {start + i: prices[i] for i in range(n)}


TEN_AM: dict[str, TenAm] = {
    "J1": TenAm(
        date(2025, 6, 1), "TOK", 9, "14:25",
        {1: 4.2, 2: 1.25, 3: 6.0, 4: 3.1, **_tail(6, 5)},
        {1: 1.4, 2: 3.0, 3: 2.6, 4: 5.5, **_tail(6, 5)},
        {4: 150.0, 1: 210.0, 6: 480.0},
    ),
    "J2": TenAm(
        date(2025, 6, 1), "TOK", 10, "15:00",
        {1: 1.35, 2: 5.5, 3: 3.3, 4: 8.0, 5: 4.4, **_tail(5, 6)},
        {1: 2.2, 2: 1.9, 3: 6.5, 4: 3.4, 5: 7.0, **_tail(5, 6)},
        {3: 140.0, 5: 190.0, 1: 110.0},
    ),
    "J3": TenAm(
        date(2025, 6, 1), "TOK", 11, "15:40",
        {1: 7.0, 2: 3.6, 3: 1.45, 4: 2.9, **_tail(6, 5)},
        {1: 1.3, 2: 6.0, 3: 3.5, 4: 2.4, **_tail(6, 5)},
        {2: 230.0, 3: 110.0, 7: 610.0},
    ),
    "J4": TenAm(
        date(2025, 6, 8), "KYO", 9, "14:25",
        {1: 3.4, 2: 1.55, 3: 5.0, 4: 2.7, 5: 8.5, **_tail(5, 6)},
        {1: 1.45, 2: 4.0, 3: 2.2, 4: 6.0, 5: 3.9, **_tail(5, 6)},
        {4: 170.0, 1: 200.0, 3: 260.0},
    ),
    "J5": TenAm(
        date(2025, 6, 8), "KYO", 10, "15:00",
        {1: 1.70, 2: 2.6, 3: 4.1, 4: 6.4, **_tail(6, 5)},
        {1: 3.6, 2: 1.35, 3: 2.5, 4: 5.0, **_tail(6, 5)},
        {2: 130.0, 3: 180.0, 4: 300.0},
    ),
    # horse 3 has no 10am figure: the ranks skip it
    "J6": TenAm(
        date(2025, 6, 8), "KYO", 11, "15:40",
        {1: 2.4, 2: 3.7, 3: None, 4: 1.90, 5: 5.2, **_tail(5, 6)},
        {1: 4.5, 2: 2.0, 3: 1.5, 4: 3.1, 5: 6.0, **_tail(5, 6)},
        {1: 160.0, 2: 220.0, 5: 390.0},
    ),
    # no favourite at or under 2.0 at 10am (the final one is)
    "J7": TenAm(
        date(2025, 6, 15), "TOK", 10, "15:00",
        {1: 2.3, 2: 3.2, 3: 4.6, 4: 6.8, **_tail(6, 5)},
        {1: 1.3, 2: 3.8, 3: 4.0, 4: 7.0, **_tail(6, 5)},
        {1: 110.0, 2: 170.0, 3: 210.0},
    ),
    # a favourite at exactly 1.30
    "J8": TenAm(
        date(2025, 6, 15), "TOK", 11, "15:40",
        {1: 5.8, 2: 3.9, 3: 2.8, 4: 1.30, **_tail(6, 5)},
        {1: 2.1, 2: 1.6, 3: 4.9, 4: 3.3, **_tail(6, 5)},
        {3: 150.0, 4: 110.0, 2: 200.0},
    ),
    # rank 3 at 10am (horse 2) is scratched later: its Place ticket is refunded
    "JRF": TenAm(
        date(2025, 6, 15), "TOK", 9, "14:25",
        {1: 1.40, 2: 3.5, 3: 2.6, 4: 5.9, **_tail(6, 5)},
        {1: 3.0, 2: 1.8, 3: 4.2, 4: 2.5, **_tail(6, 5)},
        {1: 120.0, 3: 160.0, 5: 330.0},
        refunds=frozenset({2}),
        scratched=frozenset({2}),
    ),
    # a heavy favourite at 10am, but no Place dividend row: no bet
    "JNP": TenAm(
        date(2025, 6, 15), "TOK", 12, "16:10",
        {1: 1.20, 2: 3.4, 3: 4.8, 4: 7.5, **_tail(6, 5)},
        {1: 1.25, 2: 3.4, 3: 4.8, 4: 7.5, **_tail(6, 5)},
        {},
        has_place=False,
    ),
    # posted at 09:55: decided before any 10am release, so it has no board whatever its figures
    "JEARLY": TenAm(
        date(2025, 6, 8), "KYO", 1, "09:55",
        {1: 4.0, 2: 1.25, 3: 2.9, 4: 6.0, **_tail(6, 5)},
        {1: 4.0, 2: 1.25, 3: 2.9, 4: 6.0, **_tail(6, 5)},
        {3: 140.0, 1: 230.0, 4: 310.0},
    ),
    # a holdout day: never read
    "JHELD": TenAm(
        S.HELD_DAY, "NAK", 11, "15:40",
        {1: 1.10, 2: 3.0, 3: 4.0, 4: 5.5, **_tail(6, 5)},
        {1: 1.10, 2: 3.0, 3: 4.0, 4: 5.5, **_tail(6, 5)},
        {2: PLANTED, 3: PLANTED, 4: PLANTED},
        held=True,
    ),
}  # fmt: skip
TEN_AM_DEV = tuple(n for n, r in TEN_AM.items() if not r.held)
# races whose post is at or before 10:00: their decision time is before any 10am release
TEN_AM_UNRELEASED = tuple(n for n in TEN_AM_DEV if TEN_AM[n].post <= "10:00")
assert TEN_AM_UNRELEASED == ("JEARLY",), TEN_AM_UNRELEASED


def ten_am_race_id(name: str) -> str:
    r = TEN_AM[name]
    return f"jra:{r.day.isoformat()}:{r.venue}:{r.no:02d}"


def ten_am_meeting(name: str) -> str:
    r = TEN_AM[name]
    return f"jra:{r.day.isoformat()}:{r.venue}"


TEN_AM_NAME_OF = {ten_am_race_id(n): n for n in TEN_AM}


def jst(day: date, hhmm: str) -> pd.Timestamp:
    hours, minutes = (int(x) for x in hhmm.split(":"))
    return pd.Timestamp(
        datetime(day.year, day.month, day.day, hours, minutes, tzinfo=JST)
    ).tz_convert("UTC")


def place_figure(win: float) -> float:
    return round(1.0 + (win - 1.0) / 4.0, 1)


def ten_am_data(*, final: str = "keep") -> dict[str, pd.DataFrame]:
    """The 10am study's input, shaped as `studies.jrdb_board.read_development()` returns it plus
    the final prices a wrong reader could take: "races" (board_vs_final.RACE_COLUMNS), "runners"
    (race_id, race_date, horse_no, horse_id, is_scratched and the final Win odds `win_odds`),
    "jrdb_post_race" (race_id, race_date, horse_no, horse_id, SED's 10am figures
    `sed_win_odds_10am` and `sed_place_odds_10am`, and SED's final `sed_win_odds` and
    `sed_place_odds_low`) and "dividends" (the PLACE rows: race_id, pool, combination, dividend,
    is_refund). `final`: "keep"; "drop" (every final-price column removed); "scramble" (every
    final price rewritten: horse 1 the favourite at 1.05, every Place figure at the floor)."""
    races, runners, post, dividends = [], [], [], []
    for name, r in TEN_AM.items():
        rid = ten_am_race_id(name)
        post_utc = jst(r.day, r.post)
        races.append(
            {
                "race_id": rid,
                "race_date": r.day,
                "meeting_id": ten_am_meeting(name),
                "status": "run",
                "post_time_local": r.post,
                "going": "good",
                "going_raw": "良",
                "finish_time_s": 96.5,
                "split_times_s": [12.1, 11.4, 11.9],
                "result_published_utc": post_utc + pd.Timedelta(minutes=20),
                "result_unpublished_utc": pd.NaT,
            }
        )
        for h in sorted(r.win_final):
            ten, fin = r.win10.get(h), r.win_final[h]
            if final == "scramble":
                fin = 1.0 + 0.05 * h
            runners.append(
                {
                    "race_id": rid,
                    "race_date": r.day,
                    "horse_no": h,
                    "horse_id": f"horse-{rid}-{h:02d}",
                    "is_scratched": h in r.scratched,
                    "win_odds": fin,
                }
            )
            post.append(
                {
                    "race_id": rid,
                    "race_date": r.day,
                    "horse_no": h,
                    "horse_id": f"horse-{rid}-{h:02d}",
                    "sed_win_odds_10am": ten,
                    "sed_place_odds_10am": None if ten is None else place_figure(ten),
                    "sed_win_odds": fin,
                    "sed_place_odds_low": 1.0 if final == "scramble" else place_figure(fin),
                }
            )
        if r.has_place:
            for h, d in r.place_pays.items():
                dividends.append((rid, PLACE, str(h), float(d), False))
            for h in sorted(r.refunds):
                dividends.append((rid, PLACE, str(h), 100.0, True))
    frames = {
        "races": pd.DataFrame(races),
        "runners": pd.DataFrame(runners),
        "jrdb_post_race": pd.DataFrame(post),
        "dividends": pd.DataFrame(
            dividends, columns=["race_id", "pool", "combination", "dividend", "is_refund"]
        ),
    }
    frames["races"]["result_published_utc"] = pd.to_datetime(
        frames["races"]["result_published_utc"], utc=True
    )
    frames["races"]["result_unpublished_utc"] = pd.to_datetime(
        frames["races"]["result_unpublished_utc"], utc=True
    )
    for name in ("runners", "jrdb_post_race"):
        frames[name]["horse_no"] = frames[name]["horse_no"].astype("int64")
    for column in (
        "sed_win_odds_10am",
        "sed_place_odds_10am",
        "sed_win_odds",
        "sed_place_odds_low",
    ):
        frames["jrdb_post_race"][column] = frames["jrdb_post_race"][column].astype(float)
    if final == "drop":
        frames["jrdb_post_race"] = frames["jrdb_post_race"].drop(
            columns=["sed_win_odds", "sed_place_odds_low"]
        )
        frames["runners"] = frames["runners"].drop(columns=["win_odds"])
    return frames


TEN_AM_KEYS = UNFILTERED  # the grid with k None


def ten_am_paid(name: str, horse: int) -> float:
    r = TEN_AM[name]
    if horse in r.refunds:
        return STAKE
    return float(r.place_pays.get(horse, 0.0)) * STAKE / 100.0


def ten_am_picks(price: str = "win10") -> dict[tuple, dict[str, frozenset[int]]]:
    """key -> {race: horses bought} on each development race's board `price` ("win10" the 10am
    board, "win_final" the final prices a wrong reader would take), the races with a Place row
    whose 10am board is released by their decision time."""
    out: dict[tuple, dict[str, frozenset[int]]] = {key: {} for key in TEN_AM_KEYS}
    for name in TEN_AM_DEV:
        r = TEN_AM[name]
        if not r.has_place or name in TEN_AM_UNRELEASED:
            continue
        board = {h: o for h, o in getattr(r, price).items() if o is not None}
        for key in TEN_AM_KEYS:
            got = ref_pick(key, board)
            if got:
                out[key][name] = got
    return out


TEN_AM_RIGHT = ten_am_picks()


def ten_am_return(picks: Mapping[str, frozenset[int]]) -> float | None:
    staked = STAKE * sum(len(h) for h in picks.values())
    returned = sum(ten_am_paid(n, h) for n, hs in picks.items() for h in hs)
    return 100.0 * returned / staked if staked > 0 else None


def _check_ten_am() -> None:
    from horsetrack.countries.japan.studies import jrdb_board

    # no tie among the four shortest 10am prices, and Place is sold: #84's ranks and these agree
    for name, r in TEN_AM.items():
        priced = sorted(o for o in r.win10.values() if o is not None)
        assert len(set(priced[:5])) == 5 and len(priced) >= 8, name
    # the fixture's frames are what #84's reader and decision times read
    data = ten_am_data()
    t = jrdb_board.decision_times(data["races"], 2)
    assert len(t) == len(TEN_AM) and t.notna().all(), t
    import duckdb

    keys = ["race_id", "race_date", "horse_no", "horse_id", "sed_win_odds_10am",
            "sed_place_odds_10am"]  # fmt: skip
    for lag in (0, 10, 240):  # whatever release lag the spec freezes, the same races have boards
        con = duckdb.connect(":memory:")
        try:
            con.register("jrdb_post_race", jrdb_board._arrow(data["jrdb_post_race"][keys]))
            board = jrdb_board.board_10am(
                con,
                list(t.index),
                rules={"release_lag_min": lag, "tz": "Asia/Tokyo"},
                decision_utc=t,
            )
        finally:
            con.close()
        win = board.loc[board["pool"].astype(str) == WIN]
        assert set(win["race_id"].astype(str)) == {
            ten_am_race_id(n) for n in TEN_AM if n not in TEN_AM_UNRELEASED
        }, lag
        assert len(win) == sum(
            1
            for n, r in TEN_AM.items()
            if n not in TEN_AM_UNRELEASED
            for o in r.win10.values()
            if o is not None
        ), lag
    # the early race would be bet by a reader that ignores its decision time
    early = {h: o for h, o in TEN_AM["JEARLY"].win10.items() if o is not None}
    assert ref_pick(PLAIN, early), "JEARLY qualifies on its 10am figures"
    # selection on the 10am board differs from the final prices' in every race with a pick
    final = ten_am_picks("win_final")
    assert final != TEN_AM_RIGHT
    for name in TEN_AM_DEV:
        if TEN_AM[name].has_place and name not in TEN_AM_UNRELEASED:
            assert any(TEN_AM_RIGHT[k].get(name) != final[k].get(name) for k in TEN_AM_KEYS), name
    bets = sum(1 for picks in TEN_AM_RIGHT.values() if picks)
    assert bets >= 20, bets
    assert not TEN_AM_RIGHT[(1.3, (2, 3), None)].keys() - {"J1", "J8"}


_check_reference()
_check_ten_am()
