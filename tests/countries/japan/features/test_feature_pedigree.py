"""Ticket #1239: the concept `pedigree` (docs/feature-spec.md 2.6, 1.5) in the feature store.

Contract pinned here (the coder follows it):

- `features.pedigree` declares `NAME = "pedigree"` and `CONCEPT` (a `registry.Concept`), registered
  in `registry.default_registry()` after `form`; history builder `history(year, decision, spine)`
  and live builder `live({"card": <the day's spine rows>}, decision)`, one function as in `debut`
  and `form`. Module constants: `HALF_LIFE_DAYS` (a start weighs w = 0.5 ** (days from its race
  date to the row's race date / HALF_LIFE_DAYS)), `PRIOR_STARTS` (K, the shrinkage prior strength,
  in weighted starts), `THIN_STARTS` (the level rule below), `FIRST_RUNS = 3`, `DISTANCE_BOUNDS =
  (1300, 1899, 2100, 2700)` (form's bands: a distance's band is the number of bounds it exceeds)
  and `GOING_GROUPS` (going -> group: GOOD alone; GOOD TO YIELDING, SOFT and HEAVY one group).
- A start is a non-scratched JRA row (jurisdiction "jra") of the frame's long block `runs` known at
  the decision time (avail_utc at or before post_utc minus 3 or 10 minutes, so never a run of the
  row's own race day), holdout days dropped in the scan. It is a win when finish_pos is 1 and a
  top 3 when finish_pos <= 3; its market probability q = (1 / win_odds) / (the sum of 1 / win_odds
  over its race's non-scratched rows with a price); a start without a price has no q.
- Each horse's sire, dam, dam sire and the lineage ids of its sire and dam sire come from the
  frame's `pedigree` block (has_pedigree 0: none), its birth date and breeder code from
  `horse_static` (horse_birth_date, horse_breeder_code; has_horse_static 0: none).
- Tables, each over the starts S that count for the row's runner:
  - `sire`: the starts of the sire's offspring in the current race's cell;
  - `dam_sire`: the starts of the horses with the runner's dam sire, in the cell;
  - `sire_debut` / `sire_first3`: the sire's offspring's starts that were that horse's first run /
    among its first FIRST_RUNS runs (its runs counted in any jurisdiction, holdout days dropped);
  - `dam_produce`, `dam_debut`, `dam_first3`: the same three over the dam's earlier foals (birth
    date before the runner's): all their starts, their first runs, their first 3 runs;
  - `breeder`: the starts of the other horses with the runner's breeder code.
  Leave-one-out: no start of the runner itself (its current race or any earlier run) ever counts
  in its tables. The cell is (surface, distance band, going group) of the current race, from
  `card` (surface, distance_m) and `card_going` (going), each counted only once its avail stamp
  (card_avail_utc, card_going_avail_utc) is at or before the decision time; a past start's cell
  comes from its own runs row.
- Per table, with W = sum w, Y = sum w*win, T3 = sum w*top3 over S, and Yp = sum w*win, Ep = sum
  w*q over its starts with a price; m_win and m_top3 are the population's rates: the same weighted
  rates over every horse's starts of the table's kind (the cell's for `sire` and `dam_sire`, every
  debut start or first-3 start for the precocity tables, every start for `dam_produce` and
  `breeder`), the runner's own included, known at the decision time:
  - `<table>_win_rate` = (Y + K m_win) / (W + K), `<table>_top3_rate` = (T3 + K m_top3) / (W + K);
  - `<table>_ae` = (Yp + K m_win) / (Ep + K m_win): actual over market-expected wins, pulled to 1;
    a start without a price counts in the rates and the exposure, never in A/E;
  - `<table>_starts` = the number of starts in S (the exposure, a raw count).
  So a table without a start reads the population (m_win, m_top3, 1.0) with exposure 0.
- The population floor (#1296, the rule #1275 adopts in course_draw): a population holding fewer
  than THIN_STARTS counted starts (raw, the runner's own included) is thin, and its shrinkage
  target m_win, m_top3 is then the global JRA rate (every JRA start known at the decision time,
  the "all" population) instead of its own; one of THIN_STARTS or more keeps its own rates.
- The level rule (`sire` and `dam_sire`): a parent with fewer than THIN_STARTS starts in the cell
  takes its line's win, top-3 and A/E values in that cell (the line: every horse whose parent in
  the same role carries the parent's lineage id, the parent's own offspring included, the runner
  excluded); `<table>_starts` stays the parent's own count. A parent without a lineage id keeps its
  own values however thin.
- `sale_price_rel` = ln(sale_price_yen / the median price of its sale): the sale the runner's `sale`
  row names (sale_code, sale_date), counted only when its sale_avail_utc is at or before the
  decision time; the median (numpy's: the mean of the middle two for an even count) over the
  distinct horses carrying that sale on a sale row of a race day on or before the row's race day,
  the runner included.
- Every value is a float64; a missing one is NaN with one of its declared reasons:
  - an unset horse_id (all zeros), a horse without a pedigree row, or a null parent id: every table
    of that parent `history_absent`; the dam tables also without the runner's birth date, `breeder`
    without its breeder code;
  - `sire_*` / `dam_sire_*` when the current race's cell cannot be formed: `not_published` without a
    card_going going, `not_yet_available` while card_going_avail_utc is after the decision time;
  - `sale_price_rel`: `observed_absence` without a sale on the row (never sold at a market),
    `not_yet_available` while sale_avail_utc is after the decision time, `history_absent` for an
    unset horse_id.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there), built by `pedigree_synth`. Every
JRA race has four starters, all priced but one designated start, and every race's runners are at
the same career run number (horses run in cohorts of four), so every population rate is exactly
m_win = 1/4 and m_top3 = 3/4 at any decision time, with or without held days; every other value is
worked out from the races below (`Oracle` applies the contract above to the fixture; the anchors
test lists the starts by hand). THIN_STARTS shapes the fixture: the sire S1 has exactly
THIN_STARTS counted starts in X1's cell, the sire S2 one fewer in X2's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import pedigree
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.read import read_features
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from form_synth import Race, jst
from pedigree_synth import UNSET, Event, Horse, Sale, day_rows, runners, write_world

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
MINUTES = {"T-3": 3, "T-10": 10}
PEDIGREE = "pedigree"
TABLES = (
    "sire", "dam_sire", "sire_debut", "sire_first3", "dam_produce", "dam_debut", "dam_first3",
    "breeder",
)  # fmt: skip
CELL_TABLES = ("sire", "dam_sire")
STATS = ("win_rate", "top3_rate", "ae", "starts")
TABLE_FEATURES = [f"{t}_{s}" for t in TABLES for s in STATS]
CELL_FEATURES = [f"{t}_{s}" for t in CELL_TABLES for s in STATS]
ALL_FEATURES = [*TABLE_FEATURES, "sale_price_rel"]
ABSENT, NOT_PUB = Reason.HISTORY_ABSENT.value, Reason.NOT_PUBLISHED.value
NOT_YET, OBSERVED = Reason.NOT_YET_AVAILABLE.value, Reason.OBSERVED_ABSENCE.value
M_WIN, M_TOP3 = 0.25, 0.75  # every population rate of this fixture (see the docstring)
GROUP = {"GOOD": "good", "GOOD TO YIELDING": "off", "SOFT": "off", "HEAVY": "off"}
BOUNDS = (1300, 1899, 2100, 2700)

# ---------------------------------------------------------------------------------------------
# The world
# ---------------------------------------------------------------------------------------------

SAT, SUN = date(2004, 6, 5), date(2004, 6, 6)
ODDS = (2.5, 5.0, 7.5, 15.0)  # 1/odds sums to 0.8, so q is 1/2, 1/4, 1/6 and 1/12
Q = {2.5: 0.5, 5.0: 0.25, 7.5: 1 / 6, 15.0: 1 / 12}
TURF, DIRT = "turf", "dirt"
CA = (TURF, 1600, "GOOD")  # cell (turf, band 1, good): X1's
CA_1800 = (TURF, 1800, "GOOD")  # the same cell
CB = (DIRT, 1600, "GOOD")  # (dirt, band 1, good): X7's
CB_1400 = (DIRT, 1400, "GOOD")  # the same cell
CC = (TURF, 2400, "GOOD")  # (turf, band 3, good): X8's
CD = (TURF, 1600, "SOFT")  # (turf, band 1, off): X9's
CD_HEAVY = (TURF, 1600, "HEAVY")  # the same cell
C_2000 = (TURF, 2000, "GOOD")  # (turf, band 2, good): no tested row's

S1, S2, S3, S4, S5, S6, S7, S8, S9 = (f"S00{n}" for n in range(1, 10))  # sires
DS1, DS2, DS3, DS4 = "DS01", "DS02", "DS03", "DS04"  # dam sires
M1, M2, M3 = "M001", "M002", "M003"  # dams
L1, L9 = "LIN01", "LIN09"  # lineages
BR1, BR2, BR3, BR4, BR5 = "BR001", "BR002", "BR003", "BR004", "BR005"

X1, X2, X3, X4, X6, X7, X8, X9, X10, X11, X12 = (
    f"20010000{n:02d}" for n in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12)
)
X5 = UNSET
F1, F2, F3 = "2001100001", "2001100002", "2001100003"  # M1's foals besides X1
G1, G2, G5, G6, LATE = "2001200001", "2001200002", "2001200005", "2001200006", "2001200009"
Q4H, CXH, CYH = "2001300001", "2001300002", "2001300003"  # S1's offspring
S6A, S6B, S3A, Y2 = "2001400001", "2001400002", "2001400003", "2001400004"

SALE_A = ("HOSN-A", date(2002, 10, 15))
SALE_B = ("HOSN-B", date(2002, 7, 1))
VENUES = ("TOK", "NAK", "KYO", "HSN", "SAP", "HAK", "FKS", "NII", "CKY", "KOK")


def d(y: int, m: int, day: int) -> date:
    return date(y, m, day)


@dataclass(frozen=True)
class Leg:
    """One race of a cohort: the horse of interest finishes `place` (1-4) at `odds` (None: no
    price); the three fillers take the other places and prices in order."""

    day: date
    course: tuple[str, int, str]
    place: int
    odds: float | None
    at: tuple[str, int] | None = None  # (venue, race_no); None: the next free one of the day
    post: str = "12:00"
    going_published: bool = True
    going_lead_min: int = 60


class _Ids:
    def __init__(self) -> None:
        self.used: set[tuple[date, str, int]] = set()
        self.count: dict[date, int] = {}

    def take(self, day: date, at: tuple[str, int] | None) -> tuple[str, int]:
        if at is not None:
            assert (day, *at) not in self.used, (day, at)
            self.used.add((day, *at))
            return at
        while True:
            n = self.count.get(day, 0)
            self.count[day] = n + 1
            found = (VENUES[n // 12], n % 12 + 1)
            if (day, *found) not in self.used:
                self.used.add((day, *found))
                return found


@dataclass(frozen=True)
class World:
    horses: dict[str, Horse]
    events: tuple[Event, ...]

    def event(self, race_id: str) -> Event:
        return next(ev for ev in self.events if ev.race_id == race_id)


def cohort(ids: _Ids, cid: int, horse: str, legs: list[Leg]) -> list[Event]:
    """The horse and three fillers of its own (ids `1999<cid:04d><k:02d>`) in every leg."""
    fillers = [f"1999{cid:04d}{k:02d}" for k in (1, 2, 3)]
    out = []
    for leg in legs:
        order = list(fillers)
        order.insert(leg.place - 1, horse)
        rest = iter([o for o in ODDS if o != leg.odds][:3])
        odds = [leg.odds if h == horse else next(rest) for h in order]
        surface, distance, going = leg.course
        venue, no = ids.take(leg.day, leg.at)
        race = Race(leg.day, "jra", venue, no, surface, distance, "C1", runners(order, odds),
                    going=going)  # fmt: skip
        out.append(
            Event(
                race,
                post=leg.post,
                going_published=leg.going_published,
                going_lead_min=leg.going_lead_min,
            )  # fmt: skip
        )
    return out


def main_legs(count: int, start: date, other: tuple[str, int, str]) -> list[list[Leg]]:
    """Cohorts' legs holding `count` starts in CA, three per cohort; a last cohort's other legs in
    `other`. Places and prices rotate; days step 21 days a cohort, 35 days a leg."""
    out = []
    i = 0
    while count > 0:
        k = min(3, count)
        out.append(
            [
                Leg(
                    start + timedelta(days=21 * i + 35 * j),
                    CA if j < k else other,
                    1 + (i + j) % 4,
                    ODDS[(i + 2 * j + 1) % 4],
                )  # fmt: skip
                for j in range(3)
            ]
        )
        count -= k
        i += 1
    return out


F1_LEGS = [Leg(d(2002, 6, 8), CA, 1, 5.0), Leg(d(2002, 7, 13), CB, 3, 7.5),
           Leg(d(2002, 9, 7), CC, 2, 2.5), Leg(d(2003, 1, 18), CA, 1, 15.0)]  # fmt: skip
F2_LEGS = [Leg(d(2003, 7, 5), CA, 4, 2.5), Leg(d(2003, 8, 9), CA, 1, 5.0),
           Leg(d(2003, 10, 4), CB, 2, 7.5)]  # fmt: skip
F3_LEGS = [Leg(d(2004, 5, 15), CA, 1, 2.5)]
G1_LEGS = [Leg(d(2003, 4, 12), CA, 1, 7.5), Leg(d(2003, 5, 24), CB, 4, 2.5),
           Leg(d(2003, 7, 19), CA, 2, 5.0)]  # fmt: skip
G5_LEGS = [Leg(d(2003, 9, 13), CA, 3, 15.0)]
X1_LEGS = [Leg(d(2004, 2, 14), CA, 1, 15.0), Leg(d(2004, 3, 20), CA, 1, 5.0),
           Leg(SAT, CA, 2, 2.5, at=("TOK", 5), post="12:30")]  # fmt: skip
Q4H_LEGS = [
    Leg(d(2003, 2, 8), CA, 1, None),  # S1's priceless start, a win
    Leg(d(2003, 3, 15), CB, 2, 5.0),
    Leg(d(2003, 5, 3), CA_1800, 3, 2.5),
    Leg(d(2003, 6, 14), CA, 1, 7.5),
]  # fmt: skip  (its 4th run: never a first-3 start)
CXH_LEGS = [Leg(d(2003, 4, 19), CB_1400, 1, 5.0), Leg(d(2003, 6, 7), CC, 2, 7.5),
            Leg(d(2003, 8, 16), CD, 1, 15.0)]  # fmt: skip
CYH_LEGS = [Leg(d(2003, 5, 17), C_2000, 1, 2.5), Leg(d(2003, 7, 26), CD_HEAVY, 3, 5.0),
            Leg(d(2003, 9, 20), CB, 4, 15.0)]  # fmt: skip
HELD = (d(2003, 6, 14), d(2003, 8, 9))  # Q4H's 4th run (S1, CA) and F2's 2nd run


@cache
def build_world() -> World:
    """The fixture's horses and races (shaped by pedigree.THIN_STARTS, read here)."""
    thin = pedigree.THIN_STARTS
    ids = _Ids()
    horses: dict[str, Horse] = {}
    events: list[Event] = []
    cid = iter(range(1, 10_000))

    def add(horse: Horse, legs: list[Leg]) -> None:
        horses[horse.horse_id] = horse
        events.extend(cohort(ids, next(cid), horse.horse_id, legs))

    def s1(hid: str, first: date, **kw: object) -> Horse:
        # S1's offspring: line L9, the dam sire DS3 of line L1, a dam of their own
        return Horse(hid, sire=S1, sire_line=L9, dam=f"D{hid}", dam_sire=DS3, dam_sire_line=L1,
                     born=first - timedelta(days=730), **kw)  # type: ignore[arg-type]  # fmt: skip

    # S1: exactly THIN_STARTS counted starts in CA at X1's row (Q4H 3, X6 1, the rest generated)
    add(s1(Q4H, Q4H_LEGS[0].day), Q4H_LEGS)
    for i, legs in enumerate(main_legs(thin - 4, d(2003, 1, 5), CC)):
        add(s1(f"20005{i:05d}", legs[0].day), legs)
    add(s1(CXH, CXH_LEGS[0].day), CXH_LEGS)
    add(s1(CYH, CYH_LEGS[0].day), CYH_LEGS)
    add(
        s1(X6, d(2004, 5, 22)),
        [Leg(d(2004, 5, 22), CA, 4, 15.0), Leg(SAT, CA, 1, 7.5, at=("NAK", 2), post="10:40")],
    )
    sat_debuts = {
        X7: Leg(SAT, CB, 1, 7.5, at=("TOK", 7), post="14:00"),
        X8: Leg(SAT, CC, 2, 2.5, at=("TOK", 8), post="14:40"),
        X9: Leg(SAT, CD, 1, 15.0, at=("KYO", 9), post="15:20"),
        X10: Leg(SAT, CA, 2, 5.0, at=("KYO", 10), post="15:55", going_published=False),
        X12: Leg(SAT, CA, 1, 2.5, at=("TOK", 11), post="15:40", going_lead_min=5),
        X11: Leg(SUN, CA, 3, 7.5, at=("TOK", 3), post="11:10"),
    }
    for hid, leg in sat_debuts.items():
        add(s1(hid, leg.day), [leg])
    # S6, S1's line mate (L9)
    add(Horse(S6A, sire=S6, sire_line=L9, born=d(2001, 3, 1)),
        [Leg(d(2003, 4, 5), CA, 1, 15.0), Leg(d(2003, 5, 10), CA, 2, 2.5),
         Leg(d(2003, 6, 21), CB, 1, 7.5)])  # fmt: skip
    add(Horse(S6B, sire=S6, sire_line=L9, born=d(2001, 4, 1)),
        [Leg(d(2003, 8, 2), CC, 1, 5.0), Leg(d(2003, 9, 27), CD, 2, 2.5),
         Leg(d(2003, 11, 15), CA, 4, 7.5)])  # fmt: skip
    # S2 (line L1): one start fewer than THIN_STARTS in CA; S3 its line mate; Y2 by the dam
    # sire DS2 (line L1), X2's
    for i, legs in enumerate(main_legs(thin - 1, d(2003, 2, 2), CB)):
        add(Horse(f"20006{i:05d}", sire=S2, sire_line=L1, dam=f"D6{i:04d}",
                  born=legs[0].day - timedelta(days=730)), legs)  # fmt: skip
    add(Horse(S3A, sire=S3, sire_line=L1, born=d(2001, 2, 1)),
        [Leg(d(2003, 3, 8), CA, 1, 5.0), Leg(d(2003, 4, 26), CA, 1, 7.5),
         Leg(d(2003, 6, 28), CA, 2, 2.5)])  # fmt: skip
    add(Horse(Y2, sire=S5, dam="D_Y2", dam_sire=DS2, dam_sire_line=L1, born=d(2001, 5, 5)),
        [Leg(d(2003, 10, 18), CA, 2, 5.0)])  # fmt: skip
    # M1's foals (dam sire DS1, no line): F1 and F2 before X1, F3 after
    m1 = {"dam": M1, "dam_sire": DS1}
    add(Horse(F1, sire=S7, born=d(1999, 4, 1), breeder=BR4, **m1), F1_LEGS)  # type: ignore[arg-type]
    add(Horse(F2, sire=S8, born=d(2000, 3, 20), breeder=BR4, **m1), F2_LEGS)  # type: ignore[arg-type]
    add(Horse(F3, sire=S9, born=d(2002, 4, 1), breeder=BR4, **m1), F3_LEGS)  # type: ignore[arg-type]
    add(Horse(X1, sire=S1, sire_line=L9, born=d(2001, 3, 10), breeder=BR1,
              sale=Sale(SALE_B[0], SALE_B[1], 4_000_000), **m1), X1_LEGS)  # type: ignore[arg-type]  # fmt: skip
    # BR1's other horses and the sales
    add(Horse(G1, sire="SG01", born=d(2000, 5, 1), breeder=BR1,
              sale=Sale(SALE_A[0], SALE_A[1], 1_000_000)), G1_LEGS)  # fmt: skip
    add(Horse(G5, sire="SG05", born=d(2000, 2, 2), breeder=BR1,
              sale=Sale(SALE_A[0], SALE_A[1], 3_000_000)), G5_LEGS)  # fmt: skip
    add(
        Horse(
            G6,
            sire="SG06",
            born=d(2000, 4, 4),
            breeder=BR4,
            sale=Sale(SALE_B[0], SALE_B[1], 500_000),
        ),
        [Leg(d(2003, 11, 8), CC, 2, 5.0)],
    )
    add(Horse(LATE, sire="SG09", born=d(2002, 1, 1), breeder=BR5,
              sale=Sale(SALE_A[0], SALE_A[1], 100_000_000)),
        [Leg(d(2004, 9, 4), CA, 1, 15.0, at=("NAK", 4))])  # fmt: skip
    # SAT's debut runners besides S1's
    add(Horse(X2, sire=S2, sire_line=L1, dam=M2, dam_sire=DS2, dam_sire_line=L1,
              born=d(2002, 2, 20), breeder=BR2,
              sale=Sale("HOSN-C", d(2004, 6, 4), 5_000_000, avail=jst(SAT, "23:00"), force=True)),
        [Leg(SAT, CA, 3, 5.0, at=("TOK", 6), post="13:10")])  # fmt: skip
    horses[X3] = Horse(X3, sire=S4, dam=M3, dam_sire=DS4, born=d(2002, 3, 15), breeder=BR3)
    horses[G2] = Horse(G2, sire="SG02", born=d(2002, 3, 3), breeder=BR5,
                       sale=Sale(SALE_A[0], SALE_A[1], 8_000_000))  # fmt: skip
    horses[X4] = Horse(X4, pedigree=False, static=False)
    horses[X5] = Horse(X5, pedigree=False, static=False)
    venue, no = ids.take(SAT, ("TOK", 1))
    first = Race(SAT, "jra", venue, no, *CA[:2], "DEBUT",
                 runners([X3, G2, X4, X5], [5.0, 2.5, 7.5, 15.0]), going=CA[2])  # fmt: skip
    events.append(Event(first, post="10:05"))
    return World(horses, tuple(events))


R_X1 = "jra:2004-06-05:TOK:05"  # 12:30, CA: X1 (its 3rd run)
R_X6 = "jra:2004-06-05:NAK:02"  # 10:40, CA: X6 (its 2nd run, a win)
R_FIRST = "jra:2004-06-05:TOK:01"  # 10:05, CA: X3, G2, X4, X5 (all debuts)
R_X2 = "jra:2004-06-05:TOK:06"  # 13:10, CA: X2 (debut)
R_X7, R_X8 = "jra:2004-06-05:TOK:07", "jra:2004-06-05:TOK:08"  # CB, CC debuts
R_X9, R_X10 = "jra:2004-06-05:KYO:09", "jra:2004-06-05:KYO:10"  # CD; CA without a going
R_X12 = "jra:2004-06-05:TOK:11"  # 15:40, CA, its going published 5 min before the post
R_X11 = "jra:2004-06-06:TOK:03"  # SUN 11:10, CA: X11 (debut)
R_LATE = "jra:2004-09-04:NAK:04"

# ---------------------------------------------------------------------------------------------
# The contract, applied to the fixture
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Miss:
    reason: str


@dataclass(frozen=True)
class Start:
    day: date
    win: int
    top3: int
    q: float | None


def band(distance: int) -> int:
    return sum(distance > b for b in BOUNDS)


def cell(race: Race) -> tuple[str, int, str]:
    return (race.surface, band(race.distance), GROUP[race.going])


CELL_A = (CA[0], band(CA[1]), GROUP[CA[2]])  # X1's cell: (turf, 1, good)


def start_of(ev: Event, horse: str) -> Start:
    starters = ev.starters()
    place = [e.horse_id for e in starters].index(horse) + 1
    odds = starters[place - 1].odds
    priced = [e.odds for e in starters if e.odds is not None]
    q = None if odds is None else (1 / odds) / sum(1 / o for o in priced)
    return Start(ev.day, int(place == 1), int(place <= 3), q)


def hand(leg: Leg) -> Start:
    """A leg's start worked out by hand: its place and its price's q."""
    return Start(leg.day, int(leg.place == 1), int(leg.place <= 3),
                 None if leg.odds is None else Q[leg.odds])  # fmt: skip


def values(starts: list[Start], today: date) -> dict[str, float]:
    k = pedigree.PRIOR_STARTS

    def w(s: Start) -> float:
        return 0.5 ** ((today - s.day).days / pedigree.HALF_LIFE_DAYS)

    weight = sum(w(s) for s in starts)
    wins = sum(w(s) * s.win for s in starts)
    top3 = sum(w(s) * s.top3 for s in starts)
    priced_wins = sum(w(s) * s.win for s in starts if s.q is not None)
    expected = sum(w(s) * s.q for s in starts if s.q is not None)
    return {
        "win_rate": (wins + k * M_WIN) / (weight + k),
        "top3_rate": (top3 + k * M_TOP3) / (weight + k),
        "ae": (priced_wins + k * M_WIN) / (expected + k * M_WIN),
        "starts": float(len(starts)),
    }


def prefixed(table: str, vals: dict[str, float]) -> dict[str, float]:
    return {f"{table}_{s}": vals[s] for s in STATS}


class Oracle:
    """The contract above applied to a world, with `held` days dropped."""

    def __init__(self, world: World, held: tuple[date, ...] = ()) -> None:
        self.world = world
        self.held = frozenset(held)
        runs: dict[str, list[tuple[date, str]]] = {}
        for ev in world.events:
            if ev.day not in self.held:
                for e in ev.starters():
                    runs.setdefault(e.horse_id, []).append((ev.day, ev.race_id))
        self.order = {h: [r for _, r in sorted(v)] for h, v in runs.items()}

    def members(self, attr: str, value: object) -> set[str]:
        return {h.horse_id for h in self.world.horses.values()
                if h.pedigree and getattr(h, attr) == value}  # fmt: skip

    def starts(
        self,
        members: set[str],
        today: date,
        *,
        exclude: str,
        course: tuple[str, int, str] | None = None,
        which: str = "all",
    ) -> list[Start]:
        out = []
        for ev in self.world.events:
            if not ev.jra or ev.day >= today or ev.day in self.held:
                continue
            if course is not None and cell(ev.race) != course:
                continue
            for e in ev.starters():
                if e.horse_id == exclude or e.horse_id not in members:
                    continue
                k = self.order[e.horse_id].index(ev.race_id)
                if (which == "debut" and k != 0) or (which == "first3" and k >= 3):
                    continue
                out.append(start_of(ev, e.horse_id))
        return out

    def cell_table(
        self, horse: Horse, role: str, line_attr: str, today: date, course: tuple
    ) -> tuple[dict[str, float], list[Start], list[Start] | None]:
        own = self.starts(self.members(role, getattr(horse, role)), today,
                          exclude=horse.horse_id, course=course)  # fmt: skip
        line = getattr(horse, line_attr)
        used = None
        if len(own) < pedigree.THIN_STARTS and line is not None:
            used = self.starts(self.members(line_attr, line), today, exclude=horse.horse_id,
                               course=course)  # fmt: skip
        vals = values(own if used is None else used, today)
        vals["starts"] = float(len(own))
        return vals, own, used

    def sale(self, ev: Event, horse_id: str, at: object) -> float | Miss:
        if horse_id == UNSET:
            return Miss(ABSENT)
        h = self.world.horses.get(horse_id)
        if h is None or h.sale is None or not h.sale.on_row(ev.day):
            return Miss(OBSERVED)
        s = h.sale
        if s.avail_utc > at:
            return Miss(NOT_YET)
        prices = {}
        for other in self.world.events:
            if not other.jra or other.day > ev.day or other.day in self.held:
                continue
            for e in other.race.entries:
                o = self.world.horses.get(e.horse_id)
                if o is None or o.sale is None or not o.sale.on_row(other.day):
                    continue
                if (o.sale.code, o.sale.day) == (s.code, s.day):
                    prices[o.horse_id] = o.sale.price
        return math.log(s.price / float(np.median(list(prices.values()))))

    def row(self, ev: Event, horse_id: str, decision: str) -> dict[str, float | Miss]:
        today = ev.day
        at = ev.post_utc - timedelta(minutes=MINUTES[decision])
        h = self.world.horses.get(horse_id)
        ped = horse_id != UNSET and h is not None and h.pedigree
        out: dict[str, float | Miss] = {}

        def miss(table: str, reason: str) -> None:
            out.update({f"{table}_{s}": Miss(reason) for s in STATS})

        reason = None
        if not ev.going_published:
            reason = NOT_PUB
        elif ev.going_avail_utc > at:
            reason = NOT_YET
        for role, line_attr in (("sire", "sire_line"), ("dam_sire", "dam_sire_line")):
            if not ped or getattr(h, role) is None:
                miss(role, ABSENT)
            elif reason is not None:
                miss(role, reason)
            else:
                vals, _, _ = self.cell_table(h, role, line_attr, today, cell(ev.race))
                out.update(prefixed(role, vals))
        if ped and h.sire is not None:
            sons = self.members("sire", h.sire)
            for which in ("debut", "first3"):
                got = self.starts(sons, today, exclude=horse_id, which=which)
                out.update(prefixed(f"sire_{which}", values(got, today)))
        else:
            miss("sire_debut", ABSENT)
            miss("sire_first3", ABSENT)
        if ped and h.dam is not None and h.static and h.born is not None:
            foals = {x.horse_id for x in self.world.horses.values()
                     if x.pedigree and x.dam == h.dam and x.static and x.born is not None
                     and x.born < h.born}  # fmt: skip
            for table, which in (("dam_produce", "all"), ("dam_debut", "debut"),
                                 ("dam_first3", "first3")):  # fmt: skip
                got = self.starts(foals, today, exclude=horse_id, which=which)
                out.update(prefixed(table, values(got, today)))
        else:
            for table in ("dam_produce", "dam_debut", "dam_first3"):
                miss(table, ABSENT)
        if horse_id != UNSET and h is not None and h.static and h.breeder is not None:
            bred = {x.horse_id for x in self.world.horses.values()
                    if x.static and x.breeder == h.breeder}  # fmt: skip
            out.update(prefixed("breeder", values(self.starts(bred, today, exclude=horse_id),
                                                  today)))  # fmt: skip
        else:
            miss("breeder", ABSENT)
        out["sale_price_rel"] = self.sale(ev, horse_id, at)
        return out


def assert_row(row: dict, expected: dict, where: object) -> None:
    for name, want in expected.items():
        value, reason = row[name], row[name + "__reason"]
        if isinstance(want, Miss):
            assert syn.isnull(value), (where, name, value)
            assert reason == want.reason, (where, name, reason, want.reason)
        else:
            assert not syn.isnull(value), (where, name, reason)
            assert float(value) == pytest.approx(want, rel=1e-9, abs=1e-12), (
                where, name, value, want,
            )  # fmt: skip
            assert syn.isnull(reason), (where, name, reason)


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    data: Path
    world: World


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    """The world written once and `pedigree` built for 2004 at T-3 and T-10."""
    root = (tmp_path_factory.mktemp("pedigree") / "data").resolve()
    root.mkdir()
    world = build_world()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write_world(root, world.horses, world.events)
        for decision in DECISIONS:
            build_concept(PEDIGREE, decision, 2004)
        yield Built(root, world)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of the world's frame for a test that changes it."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    world = build_world()
    write_world(root, world.horses, world.events)
    return root


def store(data: Path, decision: str) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, PEDIGREE, decision, 2004))


# ---------------------------------------------------------------------------------------------
# The registry and the fixture
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_pedigree_after_form() -> None:
    reg = default_registry()
    names = list(reg.concepts())
    assert "form" in names and PEDIGREE in names, names
    assert names.index(PEDIGREE) > names.index("form"), names
    assert pedigree.NAME == PEDIGREE and reg.concept(PEDIGREE) is pedigree.CONCEPT
    assert callable(pedigree.CONCEPT.history) and callable(pedigree.CONCEPT.live)
    declared = {f.name: f for f in pedigree.CONCEPT.features}
    missing = [n for n in ALL_FEATURES if n not in declared]
    assert not missing, missing
    absent, cell_reasons = Reason.HISTORY_ABSENT, {Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE}
    for name in TABLE_FEATURES:
        f = declared[name]
        assert absent in f.reasons, name
        assert any("runs" in i for i in f.inputs), (name, f.inputs)
        if not name.startswith("breeder"):
            assert any("pedigree" in i for i in f.inputs), (name, f.inputs)
    for name in CELL_FEATURES:
        assert cell_reasons <= declared[name].reasons, name
        assert any("card_going" in i for i in declared[name].inputs), declared[name].inputs
    for table in ("dam_produce", "dam_debut", "dam_first3", "breeder"):
        assert any("horse_static" in i for i in declared[f"{table}_starts"].inputs), table
    sale = declared["sale_price_rel"]
    assert {Reason.OBSERVED_ABSENCE, Reason.NOT_YET_AVAILABLE, absent} <= sale.reasons
    assert any("sale" in i for i in sale.inputs), sale.inputs
    # the module constants the expectations are worked out with
    assert 0 < pedigree.HALF_LIFE_DAYS <= 3650
    assert 0 < pedigree.PRIOR_STARTS <= 200
    assert isinstance(pedigree.THIN_STARTS, int) and 6 <= pedigree.THIN_STARTS <= 50
    assert pedigree.FIRST_RUNS == 3
    assert tuple(pedigree.DISTANCE_BOUNDS) == BOUNDS
    groups = pedigree.GOING_GROUPS
    assert groups["GOOD TO YIELDING"] == groups["SOFT"] == groups["HEAVY"] != groups["GOOD"]


def test_the_fixture_has_the_shape_the_expectations_rely_on() -> None:
    world, oracle = build_world(), Oracle(build_world())
    for ev in world.events:
        starters = ev.starters()
        assert len(starters) == 4, ev.race_id
        assert len({oracle.order[e.horse_id].index(ev.race_id) for e in starters}) == 1, ev.race_id
        priced = [e for e in starters if e.odds is not None]
        q4h_first = ev.day == Q4H_LEGS[0].day and Q4H in {e.horse_id for e in starters}
        assert len(priced) == (3 if q4h_first else 4), ev.race_id
    x1 = world.horses[X1]
    _, own, used = oracle.cell_table(x1, "sire", "sire_line", SAT, cell(world.event(R_X1).race))
    assert len(own) == pedigree.THIN_STARTS and used is None
    _, own, used = oracle.cell_table(world.horses[X2], "sire", "sire_line", SAT, cell(
        world.event(R_X2).race))  # fmt: skip
    assert len(own) == pedigree.THIN_STARTS - 1 and used is not None
    assert world.event(R_X1).race.going == "GOOD" and world.event(R_X9).race.going == "SOFT"


# ---------------------------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_every_row_follows_the_contract_at_both_decision_times(built: Built, decision: str) -> None:
    rows = store(built.data, decision)
    world = built.world
    expected_keys = {
        (ev.race_id, e.horse_id) for ev in world.events if ev.day.year == 2004
        for e in ev.race.entries
    }  # fmt: skip
    assert set(rows) == expected_keys
    oracle = Oracle(world)
    for (race_id, horse_id), row in rows.items():
        expected = oracle.row(world.event(race_id), horse_id, decision)
        assert_row(row, expected, (decision, race_id, horse_id))


def test_hand_worked_anchors(built: Built) -> None:
    late, early = store(built.data, "T-3"), store(built.data, "T-10")
    for rows in (late, early):
        # X3: a sire, dam sire, dam and breeder with no start: the population, exposure 0
        x3 = {f"{t}_{s}": v for t in TABLES
              for s, v in zip(STATS, (M_WIN, M_TOP3, 1.0, 0.0), strict=True)}  # fmt: skip
        assert_row(rows[(R_FIRST, X3)], {**x3, "sale_price_rel": Miss(OBSERVED)}, "X3")
        # X4: no pedigree and no horse_static row; X5: the unset horse_id
        assert_row(rows[(R_FIRST, X4)],
                   {**{n: Miss(ABSENT) for n in TABLE_FEATURES},
                    "sale_price_rel": Miss(OBSERVED)}, "X4")  # fmt: skip
        assert_row(rows[(R_FIRST, X5)], {n: Miss(ABSENT) for n in ALL_FEATURES}, "X5")
        # X1's dam's earlier foals F1 (four runs) and F2 (three runs); F3 is younger
        x1 = rows[(R_X1, X1)]
        f1, f2 = [hand(leg) for leg in F1_LEGS], [hand(leg) for leg in F2_LEGS]
        assert_row(x1, prefixed("dam_produce", values(f1 + f2, SAT)), "X1 produce")
        assert_row(x1, prefixed("dam_debut", values([f1[0], f2[0]], SAT)), "X1 dam debut")
        assert_row(x1, prefixed("dam_first3", values(f1[:3] + f2, SAT)), "X1 dam first3")
        # X1's breeder BR1's other horses: G1 (three runs) and G5 (one)
        bred = [hand(leg) for leg in G1_LEGS + G5_LEGS]
        assert_row(x1, prefixed("breeder", values(bred, SAT)), "X1 breeder")
        # the sales: G2 8M at SALE_A, whose lots by SAT are G1 1M, G5 3M and G2 (LATE, 100M,
        # first races in September); X1 4M at SALE_B with G6 0.5M; X2's sale not known yet
        assert_row(rows[(R_FIRST, G2)], {"sale_price_rel": math.log(8 / 3)}, "G2 sale")
        assert_row(x1, {"sale_price_rel": math.log(4 / 2.25)}, "X1 sale")
        assert_row(rows[(R_X2, X2)], {"sale_price_rel": Miss(NOT_YET)}, "X2 sale")
        assert_row(rows[(R_LATE, LATE)], {"sale_price_rel": math.log(100 / 5.5)}, "LATE sale")
        # X10's race has no card_going row: no cell
        assert_row(rows[(R_X10, X10)], {n: Miss(NOT_PUB) for n in CELL_FEATURES}, "X10")
    # X12's going is published 5 minutes before its post: after T-10, before T-3
    assert_row(early[(R_X12, X12)], {n: Miss(NOT_YET) for n in CELL_FEATURES}, "X12 T-10")
    assert not any(syn.isnull(late[(R_X12, X12)][n]) for n in CELL_FEATURES)


def test_leave_one_out_the_runners_own_starts_never_count(built: Built) -> None:
    rows, world, oracle = store(built.data, "T-3"), built.world, Oracle(built.world)
    x1 = rows[(R_X1, X1)]
    others = oracle.starts(oracle.members("sire", S1), SAT, exclude=X1, course=CELL_A)
    own = [hand(leg) for leg in X1_LEGS[:2]]  # X1's two CA wins before SAT
    assert x1["sire_starts"] == pedigree.THIN_STARTS
    assert_row(x1, prefixed("sire", values(others, SAT)), "X1 sire")
    assert x1["sire_win_rate"] != pytest.approx(values(others + own, SAT)["win_rate"])
    assert x1["breeder_starts"] == 4.0  # G1 and G5, never X1 itself
    # no result of SAT counts on SAT (X6 won its CA race at 10:40, before X1's 12:30)
    assert rows[(R_X12, X12)]["sire_starts"] == pedigree.THIN_STARTS + 2  # X1's two count
    # SUN sees SAT's CA starts of S1's offspring: X1, X6, X10 and X12
    x11 = rows[(R_X11, X11)]
    assert x11["sire_starts"] == pedigree.THIN_STARTS + 2 + 4
    sun = oracle.starts(oracle.members("sire", S1), SUN, exclude=X11, course=CELL_A)
    assert_row(x11, prefixed("sire", values(sun, SUN)), "X11 sire")
    assert world.event(R_X6).race.entries[0].horse_id == X6


def test_the_level_rule_takes_the_line_below_thin_starts(built: Built) -> None:
    rows, world, oracle = store(built.data, "T-3"), built.world, Oracle(built.world)
    # X1: S1 at exactly THIN_STARTS keeps its own values, not its line L9's
    x1, ca = rows[(R_X1, X1)], cell(world.event(R_X1).race)
    line9 = oracle.starts(oracle.members("sire_line", L9), SAT, exclude=X1, course=ca)
    assert x1["sire_win_rate"] != pytest.approx(values(line9, SAT)["win_rate"])
    # X2: S2 one start short takes L1's values (S2's and S3's offspring), its own count kept
    x2 = rows[(R_X2, X2)]
    own2 = oracle.starts(oracle.members("sire", S2), SAT, exclude=X2, course=ca)
    line1 = oracle.starts(oracle.members("sire_line", L1), SAT, exclude=X2, course=ca)
    assert len(own2) == pedigree.THIN_STARTS - 1
    assert_row(x2, {**prefixed("sire", values(line1, SAT)), "sire_starts": float(len(own2))}, "X2")
    assert x2["sire_win_rate"] != pytest.approx(values(own2, SAT)["win_rate"])
    # X2's dam sire DS2 (one start, Y2's) takes the dam-sire line L1: horses whose dam sire is of
    # L1 (S1's offspring by DS3, Y2), not the horses whose sire is
    dam_line = oracle.starts(oracle.members("dam_sire_line", L1), SAT, exclude=X2, course=ca)
    assert_row(x2, {**prefixed("dam_sire", values(dam_line, SAT)), "dam_sire_starts": 1.0}, "X2")
    assert x2["dam_sire_win_rate"] != pytest.approx(values(line1, SAT)["win_rate"])
    # X1's dam sire DS1 has no line: its own five starts (F1 2, F2 2, F3 1; F3 younger counts)
    ds1 = [hand(F1_LEGS[0]), hand(F1_LEGS[3]), hand(F2_LEGS[0]), hand(F2_LEGS[1]),
           hand(F3_LEGS[0])]  # fmt: skip
    assert_row(x1, prefixed("dam_sire", values(ds1, SAT)), "X1 dam sire")


def test_the_current_race_picks_the_cell(built: Built) -> None:
    rows, world, oracle = store(built.data, "T-3"), built.world, Oracle(built.world)
    seen = {}
    for race_id, horse, want_starts in ((R_X7, X7, 3.0), (R_X8, X8, None), (R_X9, X9, 2.0)):
        ev = world.event(race_id)
        vals, own, _ = oracle.cell_table(world.horses[horse], "sire", "sire_line", SAT,
                                         cell(ev.race))  # fmt: skip
        assert_row(rows[(race_id, horse)], prefixed("sire", vals), horse)
        if want_starts is not None:  # CB: Q4H, CXH (1400 m), CYH; CD: CXH (SOFT), CYH (HEAVY)
            assert rows[(race_id, horse)]["sire_starts"] == want_starts
        seen[horse] = rows[(race_id, horse)]["sire_win_rate"]
    seen[X1] = rows[(R_X1, X1)]["sire_win_rate"]
    assert len({round(v, 12) for v in seen.values()}) == 4, seen


def test_ae_is_against_the_normalised_final_price_and_skips_a_start_without_one(
    built: Built,
) -> None:
    x1 = store(built.data, "T-3")[(R_X1, X1)]
    oracle = Oracle(built.world)
    others = oracle.starts(oracle.members("sire", S1), SAT, exclude=X1, course=CELL_A)
    priceless = [s for s in others if s.q is None]
    assert len(priceless) == 1 and priceless[0].win == 1  # Q4H's first run
    want = values(others, SAT)
    assert x1["sire_ae"] == pytest.approx(want["ae"], rel=1e-9)
    assert x1["sire_win_rate"] == pytest.approx(want["win_rate"], rel=1e-9)
    # the wrong readings give other values: the priceless win in A/E's actual wins, the start
    # dropped altogether, or q as 1/odds without normalising over the field
    k, h = pedigree.PRIOR_STARTS, pedigree.HALF_LIFE_DAYS
    ws = [(0.5 ** ((SAT - s.day).days / h), s) for s in others]
    with_priceless = (sum(w * s.win for w, s in ws) + k * M_WIN) / (
        sum(w * s.q for w, s in ws if s.q is not None) + k * M_WIN
    )
    raw_q = (sum(w * s.win for w, s in ws if s.q is not None) + k * M_WIN) / (
        sum(w * s.q * 0.8 for w, s in ws if s.q is not None) + k * M_WIN
    )
    dropped = values([s for s in others if s.q is not None], SAT)["win_rate"]
    for wrong in (with_priceless, raw_q):
        assert x1["sire_ae"] != pytest.approx(wrong, rel=1e-6)
    assert x1["sire_win_rate"] != pytest.approx(dropped, rel=1e-6)


def test_precocity_counts_the_offsprings_debut_and_first_three_runs(built: Built) -> None:
    x1 = store(built.data, "T-3")[(R_X1, X1)]
    oracle = Oracle(built.world)
    sons = oracle.members("sire", S1)
    debut = oracle.starts(sons, SAT, exclude=X1, which="debut")
    first3 = oracle.starts(sons, SAT, exclude=X1, which="first3")
    assert_row(x1, prefixed("sire_debut", values(debut, SAT)), "X1 sire debut")
    assert_row(x1, prefixed("sire_first3", values(first3, SAT)), "X1 sire first3")
    q4h = [s for s in first3 if s.day in {leg.day for leg in Q4H_LEGS}]
    assert sorted(s.day for s in q4h) == [leg.day for leg in Q4H_LEGS[:3]]  # not its 4th run
    # the debut and first-3 tables ignore the cell: CXH's debut was on dirt, CYH's at 2000 m
    assert {CXH_LEGS[0].day, CYH_LEGS[0].day} <= {s.day for s in debut}


# ---------------------------------------------------------------------------------------------
# Availability (the definition of done's tests)
# ---------------------------------------------------------------------------------------------


def test_pedigree_is_the_same_at_t3_and_t10_but_for_a_going_published_in_between(
    built: Built,
) -> None:
    late, early = store(built.data, "T-3"), store(built.data, "T-10")
    assert set(late) == set(early)
    differs = []
    for k in late:
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = late[k][column], early[k][column]
                if not ((syn.isnull(a) and syn.isnull(b)) or a == b):
                    differs.append((k, column))
    want = [((R_X12, X12), c) for n in CELL_FEATURES for c in (n, n + "__reason")]
    assert sorted(differs) == sorted(want)


def altered(ev: Event) -> Event:
    """`ev` with its finish order reversed and its prices rotated."""
    entries = list(reversed(ev.race.entries))
    odds = [e.odds for e in ev.race.entries]
    entries = [replace(e, time=95.0 + 0.2 * k, odds=odds[(k + 1) % len(odds)])
               for k, e in enumerate(entries)]  # fmt: skip
    return replace(ev, race=replace(ev.race, entries=tuple(entries)))


def test_no_result_of_the_race_day_or_later_is_ever_used(data: Path) -> None:
    world = build_world()
    build_concept(PEDIGREE, "T-3", 2004)
    before = store(data, "T-3")
    # every race on SAT or later changes, and S1's offspring and X1's siblings run again later
    events = [altered(ev) if ev.day >= SAT else ev for ev in world.events]
    later = [
        Race(d(2004, 7, 3), "jra", "HSN", 11, *CA[:2], "C1",
             runners([F1, "1998000001", "1998000002", "1998000003"], list(ODDS)), going="GOOD"),
        Race(d(2004, 6, 19), "jra", "HSN", 10, *CA[:2], "C1",
             runners([Q4H, CXH, "1998000004", "1998000005"], list(ODDS)), going="GOOD"),
        Race(d(2004, 6, 12), "jra", "HSN", 9, *CA[:2], "C1",
             runners([F3, "1998000006", "1998000007", "1998000008"], list(ODDS)), going="GOOD"),
    ]  # fmt: skip
    changed = World(world.horses, tuple(events) + tuple(Event(r) for r in later))
    write_world(data, changed.horses, changed.events)
    build_concept(PEDIGREE, "T-3", 2004)
    after = store(data, "T-3")
    for k, row in before.items():
        if syn.day_of_key(k) != SAT:
            continue
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], after[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column, a, b)
    # the change is seen the next day: SUN's X11 reads SAT's new results
    x11 = Oracle(changed).row(changed.event(R_X11), X11, "T-3")
    assert_row(after[(R_X11, X11)], x11, "X11 after")
    assert after[(R_X11, X11)]["sire_win_rate"] != pytest.approx(
        before[(R_X11, X11)]["sire_win_rate"]
    )


def test_holdout_days_runs_are_dropped(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    syn.stand_in(monkeypatch, set(HELD))
    build_concept(PEDIGREE, "T-3", 2004)
    rows = store(data, "T-3")
    world = build_world()
    oracle = Oracle(world, held=HELD)
    x1 = rows[(R_X1, X1)]
    # Q4H's held CA win leaves S1 one start short: X1 now reads its line L9
    assert x1["sire_starts"] == pedigree.THIN_STARTS - 1
    line9 = oracle.starts(oracle.members("sire_line", L9), SAT, exclude=X1, course=CELL_A)
    assert_row(x1, {**prefixed("sire", values(line9, SAT)),
                    "sire_starts": float(pedigree.THIN_STARTS - 1)}, "X1 held")  # fmt: skip
    # F2's held win leaves the produce record
    f1, f2 = [hand(leg) for leg in F1_LEGS], [hand(leg) for leg in F2_LEGS]
    assert_row(x1, prefixed("dam_produce", values(f1 + [f2[0], f2[2]], SAT)), "X1 produce held")
    for key, row in rows.items():
        if syn.day_of_key(key) in (SAT, SUN):
            assert_row(row, oracle.row(world.event(key[0]), key[1], "T-3"), ("held", key))


# ---------------------------------------------------------------------------------------------
# The store, the read API and the live builder
# ---------------------------------------------------------------------------------------------


def test_the_store_file_holds_floats_and_the_read_api_returns_it(built: Built) -> None:
    path = syn.store_path(built.data, PEDIGREE, "T-3", 2004)
    schema = pq.read_schema(path)
    for name in ALL_FEATURES:
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)
    stored = syn.by_key(pq.read_table(path).to_pandas())
    read = syn.by_key(read_features(PEDIGREE, "T-3", years=[2004]))
    assert set(read) == set(stored)
    for k, row in stored.items():
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], read[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column)


@pytest.mark.parametrize(("day", "decision"), [(SAT, "T-3"), (SAT, "T-10"), (SUN, "T-3")])
def test_the_pedigree_live_builder_agrees_with_history(
    built: Built, day: date, decision: str
) -> None:
    card = day_rows(built.data, day).to_pandas()
    report = parity(PEDIGREE, day, {"card": card}, decision=decision)
    assert report.status == "parity", report
    live = pedigree.CONCEPT.live({"card": card}, decision)
    got = sorted(zip(live["race_id"].astype(str), live["horse_id"].astype(str), strict=True))
    assert got == sorted(zip(card["race_id"].astype(str), card["horse_id"].astype(str),
                             strict=True))  # fmt: skip


# ---------------------------------------------------------------------------------------------
# The population floor (#1296): a thin population's shrinkage target is the global JRA rate
# ---------------------------------------------------------------------------------------------

# Three dirt cells no base-world race uses, each with one race on SAT holding Z0 (a sire and dam
# sire without a start: exposure 0) and Z1 (by the sire and dam sire of the cell's earlier
# winner). CE holds one earlier start, a single-starter win (its own rates 1.0 and 1.0); CF holds
# THIN_STARTS - 1 starts and CG THIN_STARTS, from two-starter races the winner takes at 2.5 (rates
# about 1/2 and 1), so the cells' own rates are far from the global JRA rates (about 1/4, 3/4).
CE = (DIRT, 2400, "SOFT")  # (dirt, band 3, off)
CF = (DIRT, 2400, "GOOD")  # (dirt, band 3, good)
CG = (DIRT, 2000, "GOOD")  # (dirt, band 2, good)
FLOOR_CELLS = {"E": CE, "F": CF, "G": CG}


def floor_sizes() -> dict[str, int]:
    return {"E": 1, "F": pedigree.THIN_STARTS - 1, "G": pedigree.THIN_STARTS}


def cell_of(course: tuple[str, int, str]) -> tuple[str, int, str]:
    return (course[0], band(course[1]), GROUP[course[2]])


def floor_world() -> tuple[World, dict[str, tuple[str, str, str]]]:
    """The base world plus the three cells' races; per cell (SAT race id, Z0, Z1)."""
    base = build_world()
    horses, events = dict(base.horses), list(base.events)
    rows: dict[str, tuple[str, str, str]] = {}
    for slot, (key, course) in enumerate(FLOOR_CELLS.items(), start=1):
        n = floor_sizes()[key]
        winner, filler = f"20090{slot}0001", f"19980{slot}0001"
        z0, z1 = f"20090{slot}0002", f"20090{slot}0003"
        sire, dam_sire = f"SFL{key}", f"DSFL{key}"
        horses[winner] = Horse(winner, sire=sire, dam_sire=dam_sire, dam=f"DW{key}",
                               born=d(2001, 1, 1))  # fmt: skip
        horses[z0] = Horse(z0, sire=f"SZ0{key}", dam_sire=f"DZ0{key}", dam=f"DZ{key}",
                           born=d(2002, 1, 1))  # fmt: skip
        horses[z1] = Horse(z1, sire=sire, dam_sire=dam_sire, dam=f"DY{key}", born=d(2002, 1, 1))
        surface, distance, going = course
        if key == "E":
            races = [([winner], [1.0])]
        else:
            races = [([winner, filler], [2.5, 5.0])] * (n // 2) + [([winner], [1.0])] * (n % 2)
        for i, (order, odds) in enumerate(races):
            day = d(2004, 1, 3) + timedelta(days=7 * i)
            race = Race(day, "jra", "KOK", slot, surface, distance, "C1", runners(order, odds),
                        going=going)  # fmt: skip
            events.append(Event(race, post="12:00"))
        sat = Race(SAT, "jra", "KOK", slot, surface, distance, "C1",
                   runners([z0, z1], [2.5, 5.0]), going=going)  # fmt: skip
        events.append(Event(sat, post=f"16:{10 * slot:02d}"))
        rows[key] = (sat.race_id, z0, z1)
    return World(horses, tuple(events)), rows


def _w(s: Start, today: date) -> float:
    return 0.5 ** ((today - s.day).days / pedigree.HALF_LIFE_DAYS)


def weighted_rates(starts: list[Start], today: date) -> tuple[float, float]:
    """A population's (m_win, m_top3): its starts' weighted win and top-3 rates."""
    weight = sum(_w(s, today) for s in starts)
    wins = sum(_w(s, today) * s.win for s in starts)
    return wins / weight, sum(_w(s, today) * s.top3 for s in starts) / weight


def values_to(starts: list[Start], today: date, m_win: float, m_top3: float) -> dict[str, float]:
    """`values` shrunk to the target (m_win, m_top3) instead of the base fixture's 1/4 and 3/4."""
    k = pedigree.PRIOR_STARTS
    weight = sum(_w(s, today) for s in starts)
    wins = sum(_w(s, today) * s.win for s in starts)
    top3 = sum(_w(s, today) * s.top3 for s in starts)
    priced_wins = sum(_w(s, today) * s.win for s in starts if s.q is not None)
    expected = sum(_w(s, today) * s.q for s in starts if s.q is not None)
    return {
        "win_rate": (wins + k * m_win) / (weight + k),
        "top3_rate": (top3 + k * m_top3) / (weight + k),
        "ae": (priced_wins + k * m_win) / (expected + k * m_win),
        "starts": float(len(starts)),
    }


def jra_starts(world: World, today: date, course: tuple | None = None) -> list[Start]:
    """Every JRA start before `today` (in the cell `course` when given): a population's starts."""
    return [
        start_of(ev, e.horse_id)
        for ev in world.events
        if ev.jra and ev.day < today and (course is None or cell(ev.race) == course)
        for e in ev.starters()
    ]


@pytest.fixture(scope="module")
def floor_built(tmp_path_factory: pytest.TempPathFactory):
    """The floor world written once and `pedigree` built for 2004 at T-3."""
    root = (tmp_path_factory.mktemp("pedigree_floor") / "data").resolve()
    root.mkdir()
    world, rows = floor_world()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write_world(root, world.horses, world.events)
        build_concept(PEDIGREE, "T-3", 2004)
        yield world, rows, store(root, "T-3")


def test_the_floor_fixture_has_the_shape_the_expectations_rely_on() -> None:
    world, _ = floor_world()
    sizes = {k: len(jra_starts(world, SAT, cell_of(c))) for k, c in FLOOR_CELLS.items()}
    assert sizes == floor_sizes(), sizes
    g_win, g_top3 = weighted_rates(jra_starts(world, SAT), SAT)
    for key, course in FLOOR_CELLS.items():
        own_win, own_top3 = weighted_rates(jra_starts(world, SAT, cell_of(course)), SAT)
        assert abs(own_win - g_win) > 0.1 and abs(own_top3 - g_top3) > 0.1, (key, own_win, g_win)
    assert weighted_rates(jra_starts(world, SAT, cell_of(CE)), SAT) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("key", "thin"),
    [("E", True), ("F", True), ("G", False)],
    ids=["one-winning-start", "thin-starts-minus-one", "at-thin-starts"],
)
def test_a_thin_cell_population_shrinks_to_the_global_jra_rate(
    floor_built: tuple, key: str, thin: bool
) -> None:
    world, rows, built_rows = floor_built
    race_id, z0, z1 = rows[key]
    course = cell(world.event(race_id).race)
    population = jra_starts(world, SAT, course)
    target = weighted_rates(jra_starts(world, SAT) if thin else population, SAT)
    oracle = Oracle(world)
    for horse_id in (z0, z1):
        row, h = built_rows[(race_id, horse_id)], world.horses[horse_id]
        for role in CELL_TABLES:
            own = oracle.starts(oracle.members(role, getattr(h, role)), SAT, exclude=horse_id,
                                course=course)  # fmt: skip
            assert (len(own) == 0) == (horse_id == z0), (key, horse_id, role, len(own))
            assert_row(row, prefixed(role, values_to(own, SAT, *target)), (key, horse_id, role))
    # exposure 0 reads the target itself: a thin cell never its own 1.0 (or 1/2)
    z0_row = built_rows[(race_id, z0)]
    own_win, own_top3 = weighted_rates(population, SAT)
    if thin:
        assert z0_row["sire_win_rate"] < 0.4 and z0_row["sire_top3_rate"] < 0.9, (key, z0_row)
    else:
        assert z0_row["sire_win_rate"] == pytest.approx(own_win)
        assert z0_row["sire_top3_rate"] == pytest.approx(own_top3)
