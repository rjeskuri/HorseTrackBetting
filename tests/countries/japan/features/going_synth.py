"""Synthetic frame blocks for the going tests (#1276).

Nothing here calls the code under test: every expected value in the tests is worked out by hand
from the world below. The world is `pedigree_synth`'s (its `Horse`, `Event`, `runners` and
`write_world`): the long block `runs` (every entry of every event, any jurisdiction, finish order
as given) and, per JRA entry, its spine row and its rows of `card` (surface, distance, the card's
sex code), `card_going` (the event's going, stamped `going_lead_min` before the post;
`has_card_going` 0 with every value null for an event that publishes none, whose runs row still
says GOOD), `pedigree` (the sire; no lineage id, so pedigree's level rule never applies),
`horse_static` (birth date), `sale` (none) and `runner_extra` (`has_runner_extra` 0, which
`attributes` reads). A horse outside the world's horse map (a filler, the unset horse_id) has
`has_pedigree` and `has_horse_static` 0 and the card's sex H.

Every JRA event has exactly four starters, each with a finish and three or four with a price, so
the population win rate of any set of whole races is exactly 1/4 at any decision time.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from form_synth import Race
from pedigree_synth import UNSET, Event, Horse, runners
from pedigree_synth import write_world as write_pedigree_world

ODDS = (2.5, 5.0, 7.5, 15.0)  # 1/odds sums to 0.8: q is 1/2, 1/4, 1/6 and 1/12


def d(y: int, m: int, day: int) -> date:
    return date(y, m, day)


@dataclass(frozen=True)
class World:
    horses: dict[str, Horse]
    events: tuple[Event, ...]

    def event(self, race_id: str) -> Event:
        return next(ev for ev in self.events if ev.race_id == race_id)


# ---------------------------------------------------------------------------------------------
# The world
# ---------------------------------------------------------------------------------------------

SAT = d(2004, 6, 5)
JAN1, DEC31 = d(2004, 1, 1), d(2004, 12, 31)
LATER = d(2004, 6, 12)  # after SAT: only the altered world races then

HA, HB, HC, HD, HE, HF, HG = (f"200100000{n}" for n in range(1, 8))
HU = UNSET
O1 = "2001100001"  # SA's other offspring
SA, SB, SD, SE, SF, SG = ("S0001", "S0002", "S0004", "S0005", "S0006", "S0007")

# history (each a four-runner race: the horse of interest and three fresh fillers)
HA1_DAY = d(2003, 10, 11)  # TOK turf 1600 HEAVY: HA 1st at 7.5 (q 1/6)   -> in (turf, off)
HA2_DAY = d(2004, 2, 14)  # TOK turf 2000 GOOD: HA 2nd at 2.5             (turf, good)
HAN_DAY = d(2004, 3, 20)  # NAR turf 1600 SOFT: HA 1st at 2.5             (not a JRA start)
HA3_DAY = d(2004, 4, 10)  # TOK turf 1800 SOFT: HA 3rd, no price          -> in (turf, off)
HA4_DAY = d(2004, 5, 8)  # TOK dirt 1600 SOFT: HA 1st at 2.5              (dirt, off)
HA5_DAY = d(2004, 5, 22)  # TOK turf 1600 GOOD TO YIELDING: HA 4th at 5.0 -> in (turf, off)
HB1_DAY = d(2004, 3, 13)  # TOK turf 1600 GOOD: HB 1st at 15.0
HB2_DAY = d(2004, 5, 15)  # NAK dirt 1600 HEAVY: HB 1st at 5.0
HU1_DAY = d(2004, 5, 1)  # TOK turf 1600 SOFT: the unset horse 1st at 2.5
O1A_DAY = d(2004, 4, 24)  # TOK turf 1400 SOFT: O1 1st at 5.0 (SA's cell (turf, band 1, off))
O1B_DAY = d(2004, 1, 10)  # TOK turf 2000 SOFT: O1 1st at 2.5 (band 2: another pedigree cell)
HD1_DAY = d(2004, 5, 29)  # TOK turf 1600 SOFT: HD 1st at 2.5
HE1_DAY = d(2004, 5, 15)  # NAK dirt 1400 GOOD: HE 2nd at 2.5
HF1_DAY = d(2004, 5, 29)  # TOK turf 1600 SOFT: HF 2nd at 5.0

# the tested races
R1 = "jra:2004-06-05:TOK:11"  # 15:05 turf 1600 SOFT, going stamped 14:05
R2 = "jra:2004-06-05:NAK:05"  # 12:30 dirt 1400 GOOD, going stamped 11:30
R3 = "jra:2004-06-05:TOK:03"  # 11:00 turf 1600 SOFT, going stamped 10:57 (exactly T-3)
R4 = "jra:2004-06-05:TOK:04"  # 11:30 turf 1600, no going published
R6 = "jra:2004-01-01:KYO:01"  # 12:00 turf 1600 GOOD, going stamped 11:00
R7 = "jra:2004-12-31:KYO:01"  # 12:00 turf 1600 GOOD, going stamped 11:00
SAT_RACES = (R1, R2, R3, R4)
TESTED = (*SAT_RACES, R6, R7)


def _fillers(prefix: str) -> Iterator[str]:
    n = 0
    while True:
        n += 1
        yield f"{prefix}{n:05d}"


def leg(
    ids: Iterator[str],
    day: date,
    venue: str,
    race_no: int,
    course: tuple[str, int, str | None],
    horse: str,
    place: int,
    odds: float | None,
    *,
    jurisdiction: str = "jra",
    **kw: object,
) -> Event:
    """A four-runner race: `horse` finishes `place` (1-4) at `odds` (None: no price); three fresh
    fillers take the other places and the remaining prices of ODDS in order. `course` is (surface,
    distance, going), going None for a race that publishes none (its runs row says GOOD)."""
    rest = iter([o for o in ODDS if o != odds][:3])
    order: list[str] = []
    prices: list[float | None] = []
    for k in (1, 2, 3, 4):
        order.append(horse if k == place else next(ids))
        prices.append(odds if k == place else next(rest))
    surface, distance, going = course
    race = Race(day, jurisdiction, venue, race_no, surface, distance, "C1",
                runners(order, prices), going=going or "GOOD")  # fmt: skip
    return Event(race, going_published=going is not None, **kw)  # type: ignore[arg-type]


def build_world() -> World:
    """The fixture's horses and races (see the test module's docstring)."""
    horses = {
        h.horse_id: h
        for h in (
            Horse(HA, sire=SA, born=d(2001, 3, 10), sex="H"),
            Horse(HB, sire=SB, born=d(2001, 4, 20), sex="M"),
            Horse(HC, sire=SA, born=d(2001, 5, 1), sex="G"),
            Horse(HD, sire=SD, born=d(2001, 2, 1), sex="H"),
            Horse(HE, sire=SE, born=d(2001, 4, 1), sex="H"),
            Horse(HF, sire=SF, born=d(2001, 1, 15), sex="H"),
            Horse(HG, sire=SG, born=d(2000, 12, 15), sex="M"),
            Horse(O1, sire=SA, born=d(2000, 3, 3), sex="H"),
        )
    }
    ids = _fillers("19990")
    turf16_soft, turf16_good = ("turf", 1600, "SOFT"), ("turf", 1600, "GOOD")
    history = [
        leg(ids, HA1_DAY, "TOK", 1, ("turf", 1600, "HEAVY"), HA, 1, 7.5),
        leg(ids, HA2_DAY, "TOK", 1, ("turf", 2000, "GOOD"), HA, 2, 2.5),
        leg(ids, HAN_DAY, "44", 1, turf16_soft, HA, 1, 2.5, jurisdiction="nar"),
        leg(ids, HA3_DAY, "TOK", 1, ("turf", 1800, "SOFT"), HA, 3, None),
        leg(ids, HA4_DAY, "TOK", 1, ("dirt", 1600, "SOFT"), HA, 1, 2.5),
        leg(ids, HA5_DAY, "TOK", 1, ("turf", 1600, "GOOD TO YIELDING"), HA, 4, 5.0),
        leg(ids, HB1_DAY, "TOK", 2, turf16_good, HB, 1, 15.0),
        leg(ids, HB2_DAY, "NAK", 1, ("dirt", 1600, "HEAVY"), HB, 1, 5.0),
        leg(ids, HU1_DAY, "TOK", 2, turf16_soft, HU, 1, 2.5),
        leg(ids, O1A_DAY, "TOK", 1, ("turf", 1400, "SOFT"), O1, 1, 5.0),
        leg(ids, O1B_DAY, "TOK", 1, ("turf", 2000, "SOFT"), O1, 1, 2.5),
        leg(ids, HD1_DAY, "TOK", 1, turf16_soft, HD, 1, 2.5),
        leg(ids, HE1_DAY, "NAK", 2, ("dirt", 1400, "GOOD"), HE, 2, 2.5),
        leg(ids, HF1_DAY, "TOK", 2, turf16_soft, HF, 2, 5.0),
    ]
    r1 = Event(
        Race(SAT, "jra", "TOK", 11, "turf", 1600, "C1",
             runners([HA, HC, HB, HU], [2.5, 5.0, 7.5, 15.0]), going="SOFT"),
        post="15:05", going_lead_min=60,
    )  # fmt: skip
    tested = [
        r1,
        leg(ids, SAT, "NAK", 5, ("dirt", 1400, "GOOD"), HE, 1, 5.0, post="12:30"),
        leg(ids, SAT, "TOK", 3, turf16_soft, HD, 2, 2.5, post="11:00", going_lead_min=3),
        leg(ids, SAT, "TOK", 4, ("turf", 1600, None), HF, 1, 5.0, post="11:30"),
        leg(ids, JAN1, "KYO", 1, turf16_good, HG, 1, 5.0, post="12:00"),
        leg(ids, DEC31, "KYO", 1, turf16_good, HG, 2, 2.5, post="12:00"),
    ]
    world = World(horses, (*history, *tested))
    assert tuple(ev.race_id for ev in tested) == TESTED
    return world


def later_race() -> Event:
    """A race after SAT in R1's surface and R7's cell (turf, good): HG wins at 2.5."""
    return Event(
        Race(LATER, "jra", "TOK", 1, "turf", 1600, "C1", runners([HG, HA, O1, HB], ODDS),
             going="GOOD"),
    )  # fmt: skip


def reversed_results(ev: Event) -> Event:
    """`ev` with its finish order reversed and its prices rotated by one."""
    entries = ev.race.entries
    order = [e.horse_id for e in reversed(entries)]
    odds = [e.odds for e in entries]
    rotated = [odds[(k + 1) % len(odds)] for k in range(len(odds))]
    return replace(ev, race=replace(ev.race, entries=runners(order, rotated)))


def write_world(data: Path, world: World) -> None:
    """Every frame file the tests read, from the world (runner_extra with no owner)."""
    for ev in world.events:
        assert len(ev.starters()) == 4, ev.race_id
    write_pedigree_world(data, world.horses, world.events, owners={})
