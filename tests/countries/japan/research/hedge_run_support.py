"""Synthetic inputs and reference maths for #1029's run tests (test_hedge_run.py).

The same-race hedge family: E15's Place cover (ranks 2 and 3 behind a favourite at or under 1.5 on
the projected Win board) plus an upside of Quinella or Wide pairs around the favourite whose model
chance is at least k x the crowd's, at T-11 and T-6 on #798's races, each projected by its own
fold's nowcast; beside it the cover alone, the upside alone and a placebo (the stack's p shuffled
within the race), every ticket at betting.yaml's flat stake under its race-day cap in post-time
order.

Nothing here imports `research.hedge_run` or `betting.hedge`. Landed code only fills in maths that
is not under test: #798's projector (`predicted_final.project_board`), #815's chances
(`plans.model_chances`, `plans.crowd_chances`), #506's ordered finishes
(`shadow_values.model_probabilities`, whose Wide entry the reference reads directly) and #816's
within-race shuffle (`plans_run._shuffled`). The hedge, the settlement, the post-time order, the
cap and every day metric are written out here (`ref_plan`, `ref_paid`, `ref_tickets`,
`ref_day_metrics`).

`_check_reference` asserts at import that the fixture tells the readings apart: the cap never
binds at the owner's limits and binds at the patched ones, where post-time order across venues,
race-number order and the cover-first order within a race each place other tickets; every k
moves some upside; some race fires E15 with no upside (the cover alone); a race without E15 has
pairs above k (the upside alone must not bet it); the placebo and another stack move the picks;
no model / crowd ratio sits on a k; the intra-day drawdown stepped ticket by ticket, instead of
by settlement step (the placed tickets of one post time summed), moves the median or the worst on
most records and on every hedge. Every price, dividend, fit and prediction is made up (D21).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from functools import cache

import coplacer_refine_support as C
import numpy as np
import pandas as pd
import predicted_final_v2_support as S

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.models.v0.nowcast import NowcastV0
from horsetrack.countries.japan.models.v0.nowcast_folds import FoldFit, FoldNowcasts
from horsetrack.countries.japan.models.v0.ordering import OrderingFit, OrderingFolds
from horsetrack.countries.japan.models.v0.shadow_values import model_probabilities

UTC = timezone.utc
DATA_VAR = C.DATA_VAR
FAMILY = "japan-hedge-same-race-v1"
TICKET = 1029
CHECKPOINTS = (11, 6)
STACK, STACK_FAMILY = C.STACK, C.STACK_FAMILY  # the stack the pointer names at freeze
OTHER_STACK, OTHER_FAMILY = C.OTHER_STACK, C.OTHER_FAMILY  # another stack, a later pointer's
SEED, N_BOOT = 1029, 60
WIN, PLACE, QUINELLA, WIDE, FORECAST = "WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "FORECAST"
KS = (1.1, 1.25, 1.5, 2.0)
SPECS = tuple((pool, k) for pool in (QUINELLA, WIDE, FORECAST) for k in KS)
MEASURED = tuple(s for s in SPECS if s[0] != FORECAST)
UNMEASURED = tuple(s for s in SPECS if s[0] == FORECAST)
OWNER = (1000, 30000)  # (flat_stake_yen, day_cap_yen) as committed in betting.yaml (#453)
PATCHED = (300, 1500)  # a stand-in betting.yaml: five tickets a day
PLANTED = 99_990.0  # every dividend of an unscored race: scoring one moves every total
E15_RULE = "e15:PLACE:ranks2-3:fav-le1.5"
DAY_ROWS = (
    "pnl_sd_yen",
    "max_drawdown_yen",
    "worst_day_yen",
    "median_intraday_drawdown_yen",
    "worst_intraday_drawdown_yen",
)
ROLES = ("hedge", "cover", "upside", "placebo")


def label(k: int) -> str:
    return f"predicted_final@T-{k}"


def kkey(k) -> float | None:
    return None if k is None else round(float(k), 6)


def keys() -> tuple[tuple, ...]:
    """Every record's (role, upside_pool, k, checkpoint): a hedge per spec, the cover once, the
    upside alone and the placebo per measured spec, at each checkpoint."""
    out = []
    for ck in CHECKPOINTS:
        out += [("hedge", pool, kkey(k), ck) for pool, k in SPECS]
        out.append(("cover", None, None, ck))
        out += [("upside", pool, kkey(k), ck) for pool, k in MEASURED]
        out += [("placebo", pool, kkey(k), ck) for pool, k in MEASURED]
    return tuple(out)


KEYS = keys()
MEASURED_KEYS = tuple(key for key in KEYS if key[1] != FORECAST)
assert len(KEYS) == 58 and len(MEASURED_KEYS) == 50


# --------------------------------------------------------------------------- folds and fits

# (test_start, test_end, train_end) of each synthetic quarter
FOLD_WINDOWS = {
    "2020Q1": (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 24)),
    "2020Q2": (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 24)),
    "2020Q3": (date(2020, 7, 1), date(2020, 9, 30), date(2020, 6, 23)),
    "2020Q4": (date(2020, 10, 1), date(2020, 12, 31), date(2020, 9, 23)),
    "2021Q1": (date(2021, 1, 1), date(2021, 3, 31), date(2020, 12, 24)),
    "2026Q4": (date(2026, 10, 1), date(2026, 12, 31), date(2026, 9, 23)),
}
# the nowcast's sign per fold (coplacer_refine_support's ladder); 2020Q3's fit failed
NOWCAST_SIGN = {"2020Q1": 1.0, "2020Q2": -1.0, "2020Q4": 0.5, "2021Q1": 0.7, "2026Q4": 0.8}
# the ordering fit's (lambda2, lambda3) per fold; 2020Q4 has no ordering fit
LAMBDAS = {
    "2020Q1": (0.70, 0.55),
    "2020Q2": (1.00, 1.00),
    "2020Q3": (0.90, 0.80),
    "2021Q1": (1.35, 0.80),
    "2026Q4": (0.85, 0.65),
}
SCORED_FOLDS = ("2020Q1", "2020Q2", "2021Q1")


def fold_of(day: date) -> str | None:
    for fold, (start, end, _) in FOLD_WINDOWS.items():
        if start <= day <= end:
            return fold
    return None


def fold_nowcast(fold: str) -> NowcastV0:
    return C.make_nowcast(NOWCAST_SIGN[fold], f"synthetic-nowcast-{fold}")


def fold_nowcasts() -> FoldNowcasts:
    folds = []
    for fold, (start, end, train_end) in FOLD_WINDOWS.items():
        model = fold_nowcast(fold) if fold in NOWCAST_SIGN else None
        error = None if model is not None else "ValueError: synthetic fold without a fit"
        folds.append(FoldFit(fold, start, end, train_end, (), (), model, {}, error))
    return FoldNowcasts("full-era", tuple(folds))


def ordering_fit(fold: str) -> OrderingFit:
    return OrderingFit("discounted_harville", LAMBDAS[fold], f"synthetic-ordering-{fold}", 500)


def ordering_folds() -> OrderingFolds:
    windows = tuple(
        (start, end, fold) for fold, (start, end, _) in FOLD_WINDOWS.items() if fold in LAMBDAS
    )
    return OrderingFolds(windows, {fold: ordering_fit(fold) for _, _, fold in windows})


Spy = C.Spy


# --------------------------------------------------------------------------- the races


@dataclass(frozen=True)
class Race:
    """One synthetic race: its post (UTC), Win boards at T-11 and T-6, its first three and final
    dividends per 100 yen (Place by horse, the Quinella pair's, Wide by pair), the runners
    scratched before T-11 (drawn, unpriced), a runner scratched after T-6 (`refunded`: every
    ticket naming it is refunded), and the checkpoints with stack rows."""

    day: date
    venue: str
    no: int
    post: str
    win: Mapping[int, Mapping[int, float]]
    finish: tuple[int, int, int]
    place: Mapping[int, float]
    quinella: float
    wide: Mapping[tuple[int, int], float]
    scratched: frozenset[int] = frozenset()
    refunded: frozenset[int] = frozenset()
    has_place: bool = True
    p_at: tuple[int, ...] = CHECKPOINTS
    planted: bool = False


def _near(board: Mapping[int, float], factor: Mapping[int, float]) -> dict[int, float]:
    return {h: round(o * factor.get(h, 1.0), 2) for h, o in board.items()}


def _unscored(day: date, venue: str, no: int, post: str) -> Race:
    board = {1: 1.20, 2: 3.0, 3: 4.0, 4: 5.5, 5: 9.0, 6: 14.0, 7: 25.0, 8: 50.0}
    return Race(
        day,
        venue,
        no,
        post,
        {11: board, 6: board},
        (1, 2, 3),
        dict.fromkeys((1, 2, 3), PLANTED),
        PLANTED,
        dict.fromkeys(((1, 2), (1, 3), (2, 3)), PLANTED),
        planted=True,
    )


_N1 = {1: 4.6, 2: 1.25, 3: 5.4, 4: 3.2, 5: 9.0, 6: 14.0, 7: 25.0}
_H1 = {1: 1.30, 2: 3.6, 3: 4.8, 4: 7.0, 5: 11.0, 6: 19.0}
_N2 = {1: 8.0, 2: 3.9, 3: 1.20, 4: 5.2, 5: 4.7, 6: 16.0, 7: 30.0, 8: 45.0}
_H2 = {1: 2.9, 2: 1.33, 3: 6.5, 4: 4.1, 5: 10.0, 6: 21.0, 7: 33.0}
_RF = {1: 5.5, 2: 2.8, 3: 1.30, 4: 3.9, 5: 11.0, 6: 16.0, 7: 26.0, 8: 45.0}
_A1 = {1: 4.8, 2: 1.25, 3: 5.3, 4: 3.2, 5: 8.0, 6: 12.0, 7: 18.0, 8: 30.0, 9: 60.0, 10: 95.0}
_D1 = {1: 1.70, 2: 3.1, 3: 4.0, 4: 6.0, 5: 9.0, 6: 15.0, 7: 28.0, 8: 55.0}
_NP = {1: 1.20, 2: 3.0, 3: 4.2, 4: 6.5, 5: 11.0, 6: 19.0, 7: 33.0}
_B1 = {1: 1.50, 2: 5.2, 3: 4.7, 4: 3.6, 5: 9.0, 6: 13.0, 7: 19.0, 8: 28.0, 9: 52.0}
_B2 = {1: 12.0, 2: 1.60, 3: 13.0, 4: 4.0, 5: 6.0, 6: 18.0, 7: 22.0, 8: 26.0}
_NOP = {1: 1.30, 2: 3.3, 3: 4.4, 4: 7.0, 5: 12.0, 6: 20.0, 7: 40.0}
_C1 = {1: 3.8, 2: 4.1, 3: 1.30, 4: 7.5, 5: 2.9, 6: 12.0, 7: 15.0, 8: 22.0, 9: 30.0, 10: 45.0,
       11: 70.0, 12: 120.0}  # fmt: skip
_C2 = {1: 1.35, 2: 3.4, 3: 6.0, 4: 9.0, 5: 15.0}

RACES: dict[str, Race] = {
    # 2020-02-15, 2020Q1 (the projection lengthens favourites): two venues whose posts interleave
    "N1": Race(
        date(2020, 2, 15), "NAK", 1, "01:30",
        {11: _N1, 6: _near(_N1, {1: 0.96, 2: 1.04, 3: 1.04, 4: 1.06})},
        (2, 4, 1), {2: 110.0, 4: 160.0}, 380.0, {(2, 4): 150.0, (1, 2): 210.0, (1, 4): 520.0},
    ),
    "H1": Race(
        date(2020, 2, 15), "HAN", 1, "02:00",
        {11: _H1, 6: _near(_H1, {1: 1.02, 2: 0.95, 3: 1.05})},
        (3, 1, 5), {3: 190.0, 1: 110.0}, 620.0, {(1, 3): 230.0, (3, 5): 1210.0, (1, 5): 480.0},
    ),
    "N2": Race(
        date(2020, 2, 15), "NAK", 2, "02:30",
        {11: _N2, 6: _near(_N2, {2: 1.05, 4: 0.92, 5: 1.06})},
        (3, 5, 2), {3: 110.0, 5: 170.0, 2: 140.0}, 450.0,
        {(3, 5): 190.0, (2, 3): 160.0, (2, 5): 390.0},
    ),
    "H2": Race(
        date(2020, 2, 15), "HAN", 2, "03:00",
        {11: _H2, 6: _near(_H2, {1: 1.04, 4: 0.95})},
        (4, 2, 7), {4: 230.0, 2: 120.0}, 760.0, {(2, 4): 280.0, (4, 7): 2100.0, (2, 7): 1150.0},
    ),
    # horse 4 is scratched after T-6: its Place, Quinella and Wide tickets are refunded
    "RF": Race(
        date(2020, 2, 15), "NAK", 3, "03:30",
        {11: _RF, 6: _near(_RF, {2: 1.04, 4: 1.03})},
        (3, 2, 1), {3: 110.0, 2: 160.0, 1: 420.0}, 330.0,
        {(2, 3): 140.0, (1, 3): 260.0, (1, 2): 690.0},
        refunded=frozenset({4}),
    ),
    # 2020-03-21, 2020Q1
    "A1": Race(
        date(2020, 3, 21), "NAK", 5, "04:10",
        {11: _A1, 6: _near(_A1, {1: 0.96, 2: 1.04, 3: 1.02, 4: 1.06})},
        (4, 2, 1), {4: 170.0, 2: 110.0, 1: 290.0}, 410.0,
        {(2, 4): 160.0, (1, 4): 480.0, (1, 2): 230.0},
    ),
    # no favourite at or under 1.5 on either projection: no E15, so no hedge and no comparator
    "D1": Race(
        date(2020, 3, 21), "NAK", 6, "04:45",
        {11: _D1, 6: _near(_D1, {1: 1.03, 2: 0.97})},
        (1, 3, 2), {1: 120.0, 3: 200.0, 2: 150.0}, 520.0,
        {(1, 3): 210.0, (1, 2): 170.0, (2, 3): 330.0},
    ),
    # a heavy favourite, Quinella and Wide dividends, but no Place dividend row: no bet
    "NP": Race(
        date(2020, 3, 21), "NAK", 7, "05:20",
        {11: _NP, 6: _NP},
        (1, 2, 3), {}, 300.0, {(1, 2): 140.0, (1, 3): 170.0, (2, 3): 400.0},
        has_place=False,
    ),
    # 2020-05-16, 2020Q2 (the projection shortens favourites)
    "B1": Race(
        date(2020, 5, 16), "TOK", 1, "01:20",
        {11: _B1, 6: _near(_B1, {1: 1.033, 3: 1.04, 4: 0.97})},
        (3, 1, 4), {3: 240.0, 1: 110.0, 4: 190.0}, 560.0,
        {(1, 3): 200.0, (3, 4): 640.0, (1, 4): 250.0},
    ),
    # E15 on the T-11 projection only
    "B2": Race(
        date(2020, 5, 16), "TOK", 2, "01:50",
        {11: _B2, 6: _near(_B2, {2: 1.0125, 4: 1.05})},
        (2, 4, 5), {2: 120.0, 4: 180.0, 5: 260.0}, 470.0,
        {(2, 4): 190.0, (2, 5): 300.0, (4, 5): 880.0},
    ),
    # the stack has no row at T-6: not scored there by any record
    "NOP": Race(
        date(2020, 5, 16), "TOK", 3, "02:25",
        {11: _NOP, 6: _near(_NOP, {2: 1.03})},
        (1, 3, 2), {1: 110.0, 3: 180.0}, 480.0, {(1, 3): 170.0, (1, 2): 150.0, (2, 3): 420.0},
        p_at=(11,),
    ),
    # 2021-02-13, 2021Q1: two venues, posts apart
    "C1": Race(
        date(2021, 2, 13), "KYO", 9, "05:35",
        {11: _C1, 6: _near(_C1, {3: 1.02, 5: 1.03, 2: 0.97})},
        (5, 3, 2), {5: 160.0, 3: 110.0, 2: 330.0}, 390.0,
        {(3, 5): 150.0, (2, 5): 640.0, (2, 3): 410.0},
    ),
    "C2": Race(
        date(2021, 2, 13), "TOK", 11, "06:25",
        {11: _C2, 6: _near(_C2, {1: 1.02, 2: 0.97})},
        (2, 1, 3), {2: 150.0, 1: 110.0}, 290.0, {(1, 2): 130.0, (2, 3): 480.0, (1, 3): 230.0},
    ),
    # not scored: before every fold, the fold whose nowcast failed, a fold with no ordering fit,
    # and a holdout day inside a fitted fold
    "PRE": _unscored(date(2019, 11, 2), "TOK", 1, "01:30"),
    "Q3R": _unscored(date(2020, 8, 8), "NII", 1, "01:30"),
    "NOORD": _unscored(date(2020, 11, 7), "KYO", 1, "01:30"),
    "HELD": _unscored(S.HELD_DAY, "TOK", 1, "01:30"),
}  # fmt: skip
SCORED = ("N1", "H1", "N2", "H2", "RF", "A1", "D1", "NP", "B1", "B2", "NOP", "C1", "C2")
UNSCORED = ("PRE", "Q3R", "NOORD", "HELD")
assert set(SCORED) | set(UNSCORED) == set(RACES)
# the order the run is handed the races: not post-time order within any day
STUDY_ORDER = ("PRE", "H1", "H2", "N1", "N2", "RF", "HELD", "NP", "D1", "A1", "Q3R", "B2", "NOP",
               "B1", "NOORD", "C2", "C1")  # fmt: skip
assert sorted(STUDY_ORDER) == sorted(RACES)
POINTER_RACES = ("N1", "B1", "C2")  # the pointer test's small run
FOLD_OF = {name: fold_of(r.day) for name, r in RACES.items()}
assert all(FOLD_OF[n] in SCORED_FOLDS for n in SCORED), FOLD_OF
assert FOLD_OF["PRE"] is None and FOLD_OF["Q3R"] == "2020Q3" and FOLD_OF["NOORD"] == "2020Q4"
assert FOLD_OF["HELD"] == "2026Q4" and is_holdout_day("japan", RACES["HELD"].day)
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
    hours, minutes = (int(x) for x in r.post.split(":"))
    return datetime(r.day.year, r.day.month, r.day.day, hours, minutes, tzinfo=UTC)


def drawn(name: str) -> tuple[int, ...]:
    r = RACES[name]
    return tuple(sorted(set(r.win[11]) | set(r.scratched)))


def brackets_of(name: str) -> dict[int, int]:
    return {h: (h + 1) // 2 for h in drawn(name)}


def _harville_pairs(q: Mapping[int, float]) -> dict[tuple[int, int], float]:
    return {
        (a, b): q[a] * q[b] / (1 - q[a]) + q[b] * q[a] / (1 - q[b])
        for a, b in itertools.combinations(sorted(q), 2)
    }


@cache
def quinella_board(name: str, ck: int) -> dict[tuple[int, int], float]:
    """The race's observed Quinella prices at T-ck: Harville on the Win board's q, a seeded
    lognormal error and a 22.5% takeout (the v0 nowcast has no Quinella cell: never projected)."""
    win = RACES[name].win[ck]
    inv = {h: 1.0 / o for h, o in win.items()}
    total = math.fsum(inv.values())
    q = {h: v / total for h, v in inv.items()}
    rng = np.random.default_rng([1029, list(RACES).index(name), ck])
    out = {}
    for pair, chance in _harville_pairs(q).items():
        out[pair] = max(1.0, round(0.775 / (chance * math.exp(rng.normal(0.0, 0.25))), 1))
    return out


def make_board(name: str, ck: int) -> RaceBoard:
    r = RACES[name]
    post = post_of(name)
    at = post - timedelta(minutes=ck)
    return RaceBoard(
        race_id=race_id(name),
        post_utc=post,
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(r.win[ck]),
        place={},
        wide={},
        totals={WIN: 12_000_000.0, PLACE: 5_000_000.0},
        scratched=frozenset(r.scratched),
        quinella=dict(quinella_board(name, ck)),
    )


def paid_rows(name: str) -> list[tuple[str, str, float, bool]]:
    """(pool, combination, dividend per 100 yen, is_refund) of the race's dividends rows."""
    r = RACES[name]
    a, b, _ = r.finish
    rows = [(WIN, str(a), 250.0, False)]
    if r.has_place:
        rows += [(PLACE, str(h), float(d), False) for h, d in r.place.items()]
    pair = tuple(sorted((a, b)))
    rows.append((QUINELLA, f"{pair[0]},{pair[1]}", float(r.quinella), False))
    rows += [(WIDE, f"{x},{y}", float(d), False) for (x, y), d in r.wide.items()]
    for h in sorted(r.refunded):
        if r.has_place:
            rows.append((PLACE, str(h), 100.0, True))
        for other in drawn(name):
            if other != h:
                x, y = sorted((h, other))
                rows += [(QUINELLA, f"{x},{y}", 100.0, True), (WIDE, f"{x},{y}", 100.0, True)]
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


def study_races(names: Iterable[str] = STUDY_ORDER) -> list:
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
            inv = np.array([1.0 / r.win[ck][h] for h in horses])
            q = inv / inv.sum()
            rng = np.random.default_rng([2029, i, ck])
            p = _softmax(np.log(q) + rng.normal(0.0, 0.6, len(horses)))
            other = _softmax(np.log(q) + rng.normal(0.0, 0.9, len(horses)))
            out[STACK].setdefault(name, {})[ck] = dict(zip(horses, p.tolist(), strict=True))
            out[OTHER_STACK].setdefault(name, {})[ck] = dict(
                zip(horses, other.tolist(), strict=True)
            )
    return out


STACK_P = _stack_p()


def stack_frame(names: Iterable[str] = tuple(RACES), stems=(STACK, OTHER_STACK)) -> pd.DataFrame:
    """The members' export (`plans_run.load_stack`'s shape) of both stacks: race_id, horse_id,
    horse_no, member ('<stem>-t<k>'), logp, p, member_fold, member_train_end; a race's rows only
    at its `p_at` checkpoints."""
    rows = []
    for name in names:
        start = C.quarter_start(RACES[name].day)
        train_end = pd.Timestamp(start - timedelta(days=30))
        for stem in stems:
            for ck in RACES[name].p_at:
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


# --------------------------------------------------------------------------- reference: the hedge


@cache
def projected(name: str, ck: int) -> RaceBoard:
    from horsetrack.countries.japan.research import predicted_final as pf

    return pf.project_board(
        make_board(name, ck), nowcast=fold_nowcast(FOLD_OF[name]), checkpoint_min=ck
    )


def ranked(win: Mapping[int, float]) -> list[int]:
    return sorted(win, key=lambda h: (win[h], h))


def e15_fires(name: str, ck: int) -> bool:
    win = projected(name, ck).win
    order = ranked(win)
    return len(order) >= 3 and win[order[0]] <= 1.5


def _wide(p: Mapping[int, float], fit: OrderingFit, starters: int) -> dict:
    every = model_probabilities(p, fit, starters=starters)
    return {tuple(int(h) for h in k.split(",")): v for k, v in every.get(WIDE, {}).items()}


def model_p(name: str, ck: int, stem: str = STACK, shuffled: bool = False) -> dict[int, float]:
    from horsetrack.countries.japan.research import plans_run

    board = make_board(name, ck)
    p = {h: v for h, v in STACK_P[stem][name][ck].items() if h in board.win}
    if shuffled:
        p = plans_run._shuffled(p, seed=SEED, race_id=race_id(name), k=ck)
    return p


@cache
def chances(name: str, ck: int, stem: str = STACK, shuffled: bool = False) -> tuple[dict, dict]:
    """(model, crowd) pool -> {pair: chance} at T-ck: the model's from the stack's p, the crowd's
    from the projected Quinella board and the projected Win q, both with the fold's ordering fit
    and the places of the field at the start of sales."""
    fit = ordering_fit(FOLD_OF[name])
    proj = projected(name, ck)
    starters = len(drawn(name))
    p = model_p(name, ck, stem, shuffled)
    model = {
        QUINELLA: plans.model_chances(
            QUINELLA, p, fit, starters=starters, brackets=brackets_of(name)
        ),
        WIDE: _wide(p, fit, starters),
    }
    inv = {h: 1.0 / o for h, o in proj.win.items()}
    total = math.fsum(inv.values())
    q = {h: v / total for h, v in inv.items()}
    crowd = {QUINELLA: plans.crowd_chances(QUINELLA, proj, fit), WIDE: _wide(q, fit, starters)}
    return model, crowd


def scored(name: str, ck: int) -> bool:
    """Whether the race is scored at T-ck: a fold with a nowcast and an ordering fit, a Place
    dividend row, stack rows at ck, not a holdout day."""
    r = RACES[name]
    fold = FOLD_OF[name]
    return (
        name in SCORED
        and fold in NOWCAST_SIGN
        and fold in LAMBDAS
        and r.has_place
        and ck in r.p_at
        and not is_holdout_day("japan", r.day)
    )


def ref_plan(
    name: str, ck: int, pool: str, k: float, *, stem: str = STACK, shuffled: bool = False
) -> tuple[list[tuple], list[tuple]] | None:
    """(cover combinations, upside combinations) of the hedge on the race at T-ck; None without
    E15. The cover ascending; the upside the favourite's pairs (ascending) at model >= k x crowd."""
    win = projected(name, ck).win
    order = ranked(win)
    if len(order) < 3 or win[order[0]] > 1.5:
        return None
    fav = order[0]
    cover = sorted([(order[1],), (order[2],)])
    model, crowd = chances(name, ck, stem, shuffled)
    runners = set(make_board(name, ck).win)
    upside = []
    for other in sorted(runners - {fav}):
        pair = tuple(sorted((fav, other)))
        m, c = model[pool].get(pair), crowd[pool].get(pair)
        if m is not None and c is not None and m >= k * c:
            upside.append(pair)
    return cover, sorted(upside)


def ref_paid(name: str, pool: str, combo: tuple[int, ...]) -> float:
    """What 100 yen on the ticket returns: 100 on a refund, the dividend when it pays, else 0."""
    r = RACES[name]
    if set(combo) & set(r.refunded):
        return 100.0
    if pool == PLACE:
        return float(r.place.get(combo[0], 0.0))
    pair = tuple(sorted(combo))
    if pool == QUINELLA:
        return float(r.quinella) if pair == tuple(sorted(r.finish[:2])) else 0.0
    return float(r.wide.get(pair, 0.0))


@dataclass(frozen=True)
class Ticket:
    name: str
    pool: str
    combo: tuple[int, ...]
    paid_per_100: float

    @property
    def race_date(self) -> date:
        return RACES[self.name].day

    @property
    def post_time(self) -> pd.Timestamp:
        return pd.Timestamp(post_of(self.name))

    @property
    def meeting_id(self) -> str:
        return meeting_id(self.name)

    @property
    def combination(self) -> str:
        return ",".join(str(h) for h in self.combo)


def ref_tickets(
    key: tuple, *, names: Iterable[str] = SCORED, stem: str = STACK, upside_first: bool = False
) -> list[Ticket]:
    """A record's candidate tickets, races in post-time order, within a race the cover's
    (ascending) then the upside's (ascending); `upside_first` the wrong order within a race."""
    role, pool, k, ck = key
    out: list[Ticket] = []
    races = sorted((n for n in names if scored(n, ck)), key=lambda n: (RACES[n].day, post_of(n)))
    for name in races:
        any_pool = pool if pool is not None else QUINELLA
        any_k = k if k is not None else KS[0]
        plan = ref_plan(name, ck, any_pool, any_k, stem=stem, shuffled=role == "placebo")
        if plan is None:
            continue
        cover, upside = plan
        legs: list[tuple[str, tuple]] = []
        if role in ("hedge", "cover", "placebo"):
            legs += [(PLACE, c) for c in cover]
        if role in ("hedge", "upside", "placebo"):
            ups = [(pool, c) for c in upside]
            legs = (ups + legs) if upside_first else (legs + ups)
        out += [Ticket(name, p, c, ref_paid(name, p, c)) for p, c in legs]
    return out


# --------------------------------------------------------------------------- reference: the days


def drawdown(steps: Iterable[float]) -> float:
    """The largest fall of the running sum of `steps` from its running peak, the peak from 0."""
    peak = total = worst = 0.0
    for step in steps:
        total += step
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return worst


@dataclass
class RefMetrics:
    placed: list[int]  # indices of the placed tickets, in post-time order
    skipped: list[int]
    days: list[dict] = field(default_factory=list)  # in date order
    staked_yen: float = 0.0
    returned_yen: float = 0.0
    return_per_100: float | None = None
    n_meetings: int = 0
    meeting_ratios: dict[str, float] = field(default_factory=dict)
    pnl_sd_yen: float | None = None
    max_drawdown_yen: float = 0.0
    worst_day_yen: float | None = None
    median_intraday_drawdown_yen: float | None = None
    worst_intraday_drawdown_yen: float | None = None

    def metric(self, name: str):
        if name == "n_tickets":
            return len(self.placed)
        if name == "n_skipped":
            return len(self.skipped)
        if name == "n_days":
            return len(self.days)
        return getattr(self, name)


ORDERS = {
    "post": lambda row: (row["race_date"], row["post_time"]),
    # the wrong readings: by race id (venue, then race number), by race number across venues
    "race_id": lambda row: (row["race_date"], row["race_id"]),
    "number": lambda row: (row["race_date"], row["race_id"][-2:], row["race_id"]),
}


def settlement_steps(placed: list[tuple]) -> list[float]:
    """A day's settlement steps: its placed tickets' (post_time, P&L) summed per post time (every
    ticket of a race, and every venue's race at that post, settles at once), in post-time order."""
    by_post: dict = {}
    for post, pnl in placed:
        by_post[post] = by_post.get(post, 0.0) + pnl
    return [by_post[post] for post in sorted(by_post)]


STEPS = {
    "settlement": settlement_steps,
    # the wrong reading: one step per placed ticket, in the order placed
    "ticket": lambda placed: [pnl for _, pnl in placed],
}


def ref_day_metrics(
    rows: list[Mapping],
    stake: float,
    cap: float,
    *,
    order: str = "post",
    steps: str = "settlement",
) -> RefMetrics:
    """The day metrics written out: `rows` (race_date, post_time, meeting_id, paid_per_100) in the
    order given; per day in post-time order (stable), a ticket that would take the day's stake
    past the cap is skipped (the cap is ticket by ticket); then the totals, the daily P&L's sample
    SD, the drawdown of the cumulative daily P&L from 0, the worst day, and the intra-day
    drawdowns' median and worst, a day's drawdown taken over its settlement steps (the placed
    tickets of one post time summed, `settlement_steps`), never ticket by ticket."""
    sort = ORDERS[order]
    out = RefMetrics([], [])
    per_day: dict[date, dict] = {}
    per_meeting: dict[str, list[float]] = {}
    for i in sorted(range(len(rows)), key=lambda i: sort(rows[i])):
        row = rows[i]
        day = per_day.setdefault(
            row["race_date"], {"staked": 0.0, "returned": 0.0, "placed": [], "skipped": 0}
        )
        if day["staked"] + stake > cap:
            day["skipped"] += 1
            out.skipped.append(i)
            continue
        back = float(row["paid_per_100"]) * stake / 100.0
        day["staked"] += stake
        day["returned"] += back
        day["placed"].append((pd.Timestamp(row["post_time"]), back - stake))
        acc = per_meeting.setdefault(row["meeting_id"], [0.0, 0.0])
        acc[0], acc[1] = acc[0] + stake, acc[1] + back
        out.placed.append(i)
    for d in sorted(per_day):
        v = per_day[d]
        out.days.append(
            {
                "race_date": d,
                "staked_yen": v["staked"],
                "returned_yen": v["returned"],
                "pnl_yen": v["returned"] - v["staked"],
                "n_tickets": len(v["placed"]),
                "n_skipped": v["skipped"],
                "drawdown_yen": drawdown(STEPS[steps](v["placed"])),
            }
        )
    out.staked_yen = math.fsum(d["staked_yen"] for d in out.days)
    out.returned_yen = math.fsum(d["returned_yen"] for d in out.days)
    out.return_per_100 = 100.0 * out.returned_yen / out.staked_yen if out.staked_yen else None
    out.n_meetings = len(per_meeting)
    out.meeting_ratios = {m: 100.0 * b / s for m, (s, b) in per_meeting.items()}
    pnl = [d["pnl_yen"] for d in out.days]
    out.pnl_sd_yen = statistics.stdev(pnl) if len(pnl) >= 2 else None
    out.max_drawdown_yen = drawdown(pnl)
    out.worst_day_yen = min(pnl) if pnl else None
    intra = [d["drawdown_yen"] for d in out.days]
    out.median_intraday_drawdown_yen = statistics.median(intra) if intra else None
    out.worst_intraday_drawdown_yen = max(intra) if intra else None
    return out


def ticket_rows(tickets: list[Ticket]) -> list[dict]:
    return [
        {
            "race_date": t.race_date,
            "post_time": t.post_time,
            "meeting_id": t.meeting_id,
            "race_id": race_id(t.name),
            "paid_per_100": t.paid_per_100,
        }
        for t in tickets
    ]


@dataclass(frozen=True)
class Expected:
    """One record's reference: its candidate tickets, the placed ones and the day metrics."""

    tickets: list[Ticket]
    placed: list[Ticket]
    metrics: RefMetrics


def expected(
    limits: tuple[int, int],
    *,
    names: Iterable[str] = SCORED,
    stem: str = STACK,
    upside_first: bool = False,
    order: str = "post",
    steps: str = "settlement",
) -> dict[tuple, Expected]:
    """key -> Expected for every measured record at `limits` = (flat stake, day cap); the
    keywords give the wrong readings the fixture tells apart."""
    stake, cap = limits
    out = {}
    for key in MEASURED_KEYS:
        tickets = ref_tickets(key, names=names, stem=stem, upside_first=upside_first)
        metrics = ref_day_metrics(ticket_rows(tickets), stake, cap, order=order, steps=steps)
        out[key] = Expected(tickets, [tickets[i] for i in metrics.placed], metrics)
    return out


def ledger_set(placed: Iterable[Ticket], stake: float) -> set[tuple]:
    """(race name, pool, combination text, stake, paid yen) of placed tickets."""
    return {
        (t.name, t.pool, t.combination, float(stake), t.paid_per_100 * stake / 100.0)
        for t in placed
    }


RIGHT = expected(OWNER)
PATCHED_RIGHT = expected(PATCHED)


# --------------------------------------------------------------------------- the check


def _check_reference() -> None:
    # E15 fires on most scored races, on B2 at T-11 only, never on D1
    for ck in CHECKPOINTS:
        fired = [n for n in SCORED if scored(n, ck) and e15_fires(n, ck)]
        assert len(fired) >= 8, (ck, fired)
        assert not e15_fires("D1", ck)
    assert e15_fires("B2", 11) and not e15_fires("B2", 6)
    assert e15_fires("NP", 11) and e15_fires("NP", 6) and not scored("NP", 11)
    assert e15_fires("NOP", 6) and not scored("NOP", 6) and scored("NOP", 11)

    # D1 has pairs around its favourite above k: the upside alone must still not bet it
    d1 = 0
    for pool, k in MEASURED:
        for ck in CHECKPOINTS:
            win = projected("D1", ck).win
            fav = ranked(win)[0]
            model, crowd = chances("D1", ck)
            d1 += sum(
                1
                for pair, m in model[pool].items()
                if fav in pair and pair in crowd[pool] and m >= k * crowd[pool][pair]
            )
    assert d1 >= 4, d1

    # every measured upside bets somewhere; each k moves some upside; the cover alone happens
    for pool in (QUINELLA, WIDE):
        for ck in CHECKPOINTS:
            tables = []
            for k in KS:
                ups = [t for t in RIGHT[("upside", pool, kkey(k), ck)].tickets]
                assert ups, (pool, k, ck)
                tables.append(tuple((t.name, t.combo) for t in ups))
            assert len(set(tables)) >= 3, (pool, ck)
    cover_only = sum(
        1
        for pool, k in MEASURED
        for ck in CHECKPOINTS
        for n in SCORED
        if scored(n, ck) and (plan := ref_plan(n, ck, pool, k)) is not None and not plan[1]
    )
    assert cover_only >= 10, cover_only
    # some upside ticket pays in each pool
    for pool in (QUINELLA, WIDE):
        paying = [
            t
            for (role, p, _, _), e in RIGHT.items()
            if role == "upside" and p == pool
            for t in e.tickets
            if t.paid_per_100 > 100
        ]
        assert paying, pool
    # RF's refunded runner is in its cover
    assert any(
        (4,) in ref_plan("RF", ck, QUINELLA, 1.1)[0] for ck in CHECKPOINTS if e15_fires("RF", ck)
    )

    # no model / crowd ratio sits on a k (real, shuffled and the other stack's p)
    for name in SCORED:
        for ck in CHECKPOINTS:
            if not scored(name, ck):
                continue
            for stem, shuffled in ((STACK, False), (STACK, True), (OTHER_STACK, False)):
                model, crowd = chances(name, ck, stem, shuffled)
                for pool in (QUINELLA, WIDE):
                    for pair in model[pool].keys() & crowd[pool].keys():
                        for k in KS:
                            ratio = model[pool][pair] / (k * crowd[pool][pair])
                            assert abs(ratio - 1.0) > 1e-6, (name, ck, pool, pair, k)

    # the placebo moves the upside in each pool; another stack moves the pointer races' picks
    for pool in (QUINELLA, WIDE):
        moved = sum(
            1
            for k in KS
            for ck in CHECKPOINTS
            if RIGHT[("placebo", pool, kkey(k), ck)].tickets
            != RIGHT[("hedge", pool, kkey(k), ck)].tickets
        )
        assert moved >= 4, (pool, moved)
    mine = expected(OWNER, names=POINTER_RACES)
    other = expected(OWNER, names=POINTER_RACES, stem=OTHER_STACK)
    assert sum(mine[k].tickets != other[k].tickets for k in mine) >= 6

    # at the owner's limits the cap never binds; at the patched ones it binds, and post-time
    # order across venues, race-number order and the cover-first order each place otherwise
    for key, e in RIGHT.items():
        assert not e.metrics.skipped, key
        for d in e.metrics.days:
            assert d["staked_yen"] <= OWNER[1] * 0.9, (key, d)
    assert sum(1 for e in PATCHED_RIGHT.values() if e.metrics.skipped) >= 20
    stake = PATCHED[0]
    by_id = expected(PATCHED, order="race_id")
    by_no = expected(PATCHED, order="number")
    up_first = expected(PATCHED, upside_first=True)
    for wrong in (by_id, by_no, up_first):
        differs = sum(
            ledger_set(wrong[k].placed, stake) != ledger_set(PATCHED_RIGHT[k].placed, stake)
            for k in MEASURED_KEYS
        )
        assert differs >= 5, differs
    # every measured record has two days or more and two meetings or more
    for key, e in RIGHT.items():
        if e.tickets:
            assert e.metrics.n_meetings >= 2 and len(e.metrics.days) >= 2, key

    # the intra-day drawdown runs over settlement steps (a post time's tickets summed): stepping
    # ticket by ticket gives another median or worst on most records and on every hedge
    by_ticket = expected(OWNER, steps="ticket")

    def intra(m: RefMetrics) -> tuple:
        return m.median_intraday_drawdown_yen, m.worst_intraday_drawdown_yen

    differs = {k for k in MEASURED_KEYS if intra(by_ticket[k].metrics) != intra(RIGHT[k].metrics)}
    assert len(differs) >= 30, len(differs)
    assert {k for k in MEASURED_KEYS if k[0] == "hedge"} <= differs


_check_reference()


# --------------------------------------------------------------------------- registries, pointer


def temp_registry(root):
    return C.temp_registry(root)


def files_under(folder):
    return C.files_under(folder)


def write_pointer(data, *, stack: str, family: str, fit_id: str):
    return C.write_pointer(data, stack=stack, family=family, fit_id=fit_id)


# --------------------------------------------------------------------------- #1065, stack on disk
#
# Since #1065, `ensemble stack --v2` and `fit-live --v2` are flat only by default: the family
# `japan-ensemble-c4-v2-flat` (`ensemble.flat_family`, frozen with "flat_only": true) fits on no
# jump race, keeps the member stem STACK, marks its export flat (`ensemble.write_export`) and is the
# family of the live fit the pointer names. `--no-flat-only` runs `japan-ensemble-c4-v2` as v2 froze
# it. The hedge's run of record reads the export from disk (`plans_run.load_stack`).

FLAT_FAMILY = f"{STACK_FAMILY}-flat"
FLAT_RACES = ("N1", "H1", "B1", "A1", "C2")  # the flat run's races, handed in this order
JUMP_RACES = ("H1", "A1")  # surface "jump", with the stack's p in the export
FLAT_KEPT = tuple(n for n in FLAT_RACES if n not in JUMP_RACES)
assert FLAT_KEPT == POINTER_RACES
# the jump races would be bet: leaving them out moves the ledger
assert all(any(e.placed for e in expected(OWNER, names=(n,)).values()) for n in JUMP_RACES)


def write_live_fit(data, registry, *, flat_only: bool, fit_id: str):
    """current.json's "ensemble" entry naming a live fit of v2's stack STACK as `ensemble fit-live
    --v2` leaves it: `japan-ensemble-c4-v2-flat` (frozen in `registry` with "flat_only": true) when
    `flat_only`, else `japan-ensemble-c4-v2` as v2 froze it; the fit file names the family, the
    member STACK and the family's spec hash."""
    from horsetrack.countries.japan.research import ensemble

    spec = ensemble.ensemble_spec(**ensemble.V2)
    spec = ensemble.flat_family(spec) if flat_only else spec
    assert spec.family_id == (FLAT_FAMILY if flat_only else STACK_FAMILY) and spec.stack == STACK
    body = ensemble.spec_body(spec, flat_only=flat_only)
    spec_hash = registry.freeze_family(spec.family_id, body)
    pointer = write_pointer(data, stack=STACK, family=spec.family_id, fit_id=fit_id)
    path = pointer.parent / f"ensemble-{fit_id}.json"
    fit = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**fit, "spec_hash": spec_hash}), encoding="utf-8")
    return pointer


def write_stack_export(data, *, flat_only: bool | None, names: Iterable[str]) -> None:
    """STACK's export as `ensemble stack --v2` writes it, `features/japan/members/<STACK>-t<k>
    .parquet` (the export's columns, no horse_no): marked by `japan-ensemble-c4-v2-flat` as flat
    when `flat_only`, by `japan-ensemble-c4-v2` as not flat when False, unmarked (written before
    #1065) when None; and the store's runners (`processed/jravan/runners.parquet`) it is numbered
    from."""
    from horsetrack.countries.japan.research import ensemble

    names = tuple(names)
    frame = stack_frame(names, stems=(STACK,))
    folder = data / "features" / "japan" / "members"
    folder.mkdir(parents=True, exist_ok=True)
    for ck in CHECKPOINTS:
        member = f"{STACK}-t{ck}"
        rows = frame.loc[frame["member"] == member, list(ensemble.EXPORT)].reset_index(drop=True)
        path = folder / f"{member}.parquet"
        if flat_only is None:
            rows.to_parquet(path, index=False)
        else:
            family = FLAT_FAMILY if flat_only else STACK_FAMILY
            ensemble.write_export(rows, path, family_id=family, flat_only=flat_only)
    runners = [
        {"race_id": race_id(n), "horse_id": f"{race_id(n)}-H{h:02d}", "horse_no": int(h)}
        for n in names
        for h in drawn(n)
    ]
    store = data / "processed" / "jravan"
    store.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(runners).astype({"horse_no": "int64"})
    table.to_parquet(store / "runners.parquet", index=False)


def flat_races(names: Iterable[str] = FLAT_RACES, jumps: Iterable[str] = JUMP_RACES) -> list:
    """The races as #798's reader gives them, the `jumps` on surface "jump"."""
    from horsetrack.countries.japan.research import ensemble

    jumps = set(jumps)
    return [
        dataclasses.replace(make_race(n), surface=ensemble.JUMP) if n in jumps else make_race(n)
        for n in names
    ]
