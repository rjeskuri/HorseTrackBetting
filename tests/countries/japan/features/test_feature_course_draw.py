"""Ticket #1275: the concept `course_draw` (docs/feature-spec.md 2.5 "Draw", 2.8 "field size x
draw", ground rules 1.1 to 1.5) in the feature store.

Contract pinned here (the coder follows it):

Module `features.course_draw`:
- `NAME = "course_draw"` and `CONCEPT` (a `registry.Concept`) registered in
  `registry.default_registry()`, `CONCEPT.fill is Fill.FOLD_MEAN` (owner 2026-12-07); history
  builder `history(year, decision, spine)` and live builder
  `live({"card": <the day's spine rows>}, decision)`, one function as in `pedigree`. It reads the
  frame's `spine`, `runs` and `card` blocks only.
- Module constants: `HALF_LIFE_DAYS` (a start weighs w = 0.5 ** (days from its race date to the
  row's race date / HALF_LIFE_DAYS)), `PRIOR_STARTS` (K, the shrinkage prior strength, in weighted
  starts) and `THIN_RACES` (the level rule below, an int). The tests read them, so their values stay
  the coder's (or a tuning's) within the bounds `test_the_registry_declares_course_draw` sets.

Definitions (every expected value below is worked out from them by hand):
- The row's race: venue from the spine; surface, distance_m, course_config, rail_setting,
  field_size and draw (the gate) from the row's own `card` row, counted only where `has_card` is 1
  and `card_avail_utc` is at or before the decision time d (post_utc minus 3 or 10 minutes). No
  such card row: every feature NaN, `not_published`; a card row stamped after d: every feature NaN,
  `not_yet_available`.
- Gates on the card G (owner 2026-12-07, issue #1275): the number of gates of the race's card,
  scratched runners included (the race's card rows, a scratched runner's row with is_scratched
  true; for a past start, its race's runs rows, scratched rows included), NOT field_size (the
  starters after scratches). In the fixture the gates run 1..G, so G = max(draw) = the count of
  the race's rows. `draw_rel` = draw / G (the runner's stall from the rail, an empty stall still
  inside it: in (0, 1], never above 1); `draw_rel_x_field_size` = (draw_rel - 1/2) x G (gates
  from the middle of the card). The third of a gate g on a card of G gates: inside when 3g <= G,
  middle when 3g <= 2G, else outside (G = 8: 1-2 / 3-5 / 6-8; 12: 1-4 / 5-8 / 9-12;
  16: 1-5 / 6-10 / 11-16; 18: 1-6 / 7-12 / 13-18), for the row's runner and every past start.
- A start is a non-scratched JRA row (jurisdiction "jra") of the long block `runs`, counted once
  its avail_utc (00:00 JST of the day after its race_date) is at or before d, holdout days dropped
  in the scan: so no race counts in its own cells (leave-one-out) and no race of the row's day or
  later ever counts. Its gate is its runs row's `draw`, its G its race's gates on the card; won =
  finish_pos 1, top3 = finish_pos <= 3; q = (1 / win_odds) / (the sum of 1 / win_odds over its
  race's priced rows).
- The course cell: fine key (venue, surface, distance_m, course_config, rail_setting), coarse key
  (venue, surface, distance_m, course_config); a past start's venue, surface, distance_m and
  course_config from its runs row, its rail_setting from its race's `card` row (null without one;
  a null rail or layout is a key value of its own: "rail where known"). The level rule: a fine
  cell with fewer than THIN_RACES distinct races among the counted starts reads the coarse cell
  instead; the coarse cell is kept however thin. C is the counted starts of the cell used.
- The runner's style: form's `style_class` (form.STYLE_CUTS over the mean first-call position
  (running_positions[0] - 1) / (field_size - 1) of the horse's last form.STYLE_RUNS counted runs
  with corner positions, any jurisdiction); missing for a true debut (`structurally_undefined`), a
  horse whose counted runs carry no corner positions (`not_published`), an unset horse_id
  (`history_absent`). A past start's style is the same class from that horse's runs before that
  start's race day (none: the start counts in no style table).
- Tables over C, each runner-level (spec 1.5, the pedigree shape): `draw_third_*` over the starts
  of C in the runner's third (each start's third from its own gate and its race's G);
  `draw_style_*` over those of them whose style equals the runner's (the runner without a style:
  every `draw_style_*` NaN with its style reason, starts included). With W = sum w, Y = sum w won,
  T3 = sum w top3 over the table's starts, Yp = sum w won and Ep = sum w q over its priced starts,
  and m_win, m_top3 the w-weighted rates over the target population: every start of C (all
  thirds and styles) when C holds at least THIN_RACES distinct races, else (a thin coarse cell,
  owner 2026-12-07) every counted JRA start before d, any course, with the same decay, the same
  leave-one-out and holdout drop (the global JRA rate):
      `<t>_win_rate`  = (Y + K m_win) / (W + K)
      `<t>_top3_rate` = (T3 + K m_top3) / (W + K)
      `<t>_ae`        = (Yp + K m_win) / (Ep + K m_win)   (A/E vs the final price, pulled to 1)
      `<t>_starts`    = the number of the table's starts (the exposure, a raw count)
  C empty (a course never run before d): the rates NaN `history_absent`, `<t>_starts` 0.0.
  Reason order: the card's first, then the style's, then `history_absent`.
- Every column varies within a race (no race-level column on its own); every value is a float64.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there), from `build_world()`: cell A
(TOK turf 1600 outer, rail A, 12 runners) with exactly THIN_RACES races before SUN, cell B (the
same layout, rail B, 8 runners) with one fewer, one race of that layout with no rail and one at
1400 m; cell E (KYO turf 3000 inner, rail C) with three 2003 races of 8, 16 and 18 runners (its
thirds hold 13, 14 and 15 starts); cell D (NAK dirt 1200, 6 runners) with five races of two styled
horses (front runner FA, closer CA) and debut fillers; a never-run course (HAK turf 2600); cell S
(NII turf 1800) with one past race of 12 gates whose gate 3 was scratched and a SUN race the same;
cell T (CHU turf 2000, a new course) whose only counted start is a lone winner. Cells D, E, S and T
are thin coarse cells (fewer than THIN_RACES races): their target is the global JRA rate. A
scratched runner's own store row is not pinned (no owner decision), except draw_rel <= 1.
`Oracle` applies the contract to the fixture; the anchor tests write the sums out by hand.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.features import form
from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import course_draw
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Fill, Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from form_synth import frame_path, jst, known_from, table, write_card
from pedigree_synth import day_rows

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
MINUTES = {"T-3": 3, "T-10": 10}
COURSE_DRAW = "course_draw"
TABLES = ("draw_third", "draw_style")
STATS = ("win_rate", "top3_rate", "ae", "starts")
RATES = ("win_rate", "top3_rate", "ae")
TABLE_FEATURES = [f"{t}_{s}" for t in TABLES for s in STATS]
SCALARS = ["draw_rel", "draw_rel_x_field_size"]
ALL_FEATURES = [*SCALARS, *TABLE_FEATURES]
UNDEF, ABSENT = Reason.STRUCTURALLY_UNDEFINED.value, Reason.HISTORY_ABSENT.value
NOT_PUB, NOT_YET = Reason.NOT_PUBLISHED.value, Reason.NOT_YET_AVAILABLE.value


def half_life() -> float:
    return float(course_draw.HALF_LIFE_DAYS)


def prior() -> float:
    return float(course_draw.PRIOR_STARTS)


def thin() -> int:
    return int(course_draw.THIN_RACES)


# ---------------------------------------------------------------------------------------------
# The world
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Runner:
    """A starter: gate `draw`, finish position, final win odds (None: no price), first-call
    position (None: no corner positions) and its card: None a card row known from 00:00 JST of the
    race day, "none" no card row (has_card 0), "HH:MM" a card row stamped then (JST)."""

    horse: str
    draw: int
    finish: int
    odds: float | None
    corner1: int | None = None
    card: str | None = None
    scratched: bool = False  # on the card (its gate kept), not a starter: no finish, no price


@dataclass(frozen=True)
class Race:
    day: date
    venue: str
    no: int
    surface: str
    distance: int
    config: str | None
    rail: str | None
    runners: tuple[Runner, ...]
    post: str = "12:00"
    jurisdiction: str = "jra"

    @property
    def race_id(self) -> str:
        return f"{self.jurisdiction}:{self.day.isoformat()}:{self.venue}:{self.no:02d}"

    @property
    def starters(self) -> tuple[Runner, ...]:
        return tuple(x for x in self.runners if not x.scratched)

    @property
    def size(self) -> int:
        """field_size as the frame holds it: the starters after scratches."""
        return len(self.starters)

    @property
    def gates(self) -> int:
        """G, the gates on the card, scratched runners included."""
        return max(x.draw for x in self.runners)

    @property
    def jra(self) -> bool:
        return self.jurisdiction == "jra"


SUN = date(2004, 6, 6)  # the test day
NEXT = date(2004, 6, 12)  # RB_NEXT's day: SUN's results known
FA, CA, FB, CB, NARH = "2001000001", "2001000002", "2001000003", "2001000004", "2001000005"
D_DAYS = (
    date(2004, 5, 1),
    date(2004, 5, 8),
    date(2004, 5, 15),
    date(2004, 5, 22),
    date(2004, 5, 29),
)
HELD = date(2004, 5, 8)  # D's second race (and a B race): the holdout test's held day
CELL_A = ("TOK", "turf", 1600, "outer", "A")
CELL_B = ("TOK", "turf", 1600, "outer", "B")
CELL_E = ("KYO", "turf", 3000, "inner", "C")
CELL_D = ("NAK", "dirt", 1200, None, None)
CELL_N = ("HAK", "turf", 2600, "outer", "A")  # never run before SUN
CELL_S = ("NII", "turf", 1800, "outer", "A")  # a late scratch inside the runner
CELL_T = ("CHU", "turf", 2000, "outer", "B")  # a new course: one counted start, a win
S_PAST, T_PAST = date(2004, 5, 23), date(2004, 5, 30)
S_GATES, S_SCRATCH = 12, 3  # 12 gates on the card, gate 3 scratched: 11 starters


class _Ids:
    """Fresh filler horse ids: every filler runs once (a debut, no style)."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"2003{self.n:06d}"


def at(cell: tuple, day: date, no: int, runners: Iterable[Runner], post: str = "12:00") -> Race:
    venue, surface, distance, config, rail = cell
    return Race(day, venue, no, surface, distance, config, rail, tuple(runners), post)


def field(new: _Ids, n: int, finish, odds, cards: dict[int, str] | None = None) -> list[Runner]:
    """n fresh fillers at gates 1..n, finish(g) and odds(g) per gate."""
    cards = cards or {}
    return [Runner(new(), g, finish(g), odds(g), card=cards.get(g)) for g in range(1, n + 1)]


def scratch_field(new: _Ids, order: Sequence[int]) -> list[Runner]:
    """S_GATES fresh fillers at gates 1..S_GATES, gate S_SCRATCH scratched; the starters finish in
    the gate `order` given, at odds 4 + gate."""
    return [
        Runner(new(), g, 0, None, scratched=True) if g == S_SCRATCH
        else Runner(new(), g, order.index(g) + 1, 4.0 + g)
        for g in range(1, S_GATES + 1)
    ]  # fmt: skip


def d_race(new: _Ids, day: date, styled: dict[int, tuple[str, int]]) -> Race:
    """A cell-D race of 6: `styled` gate -> (horse, finish) for FA / CA (FA first call 1 at odds 2,
    CA first call 6 at odds 4); fillers on the other gates at odds 8, finishing in the places left
    in gate order, their first call their finish."""
    places = iter(sorted(set(range(1, 7)) - {f for _, f in styled.values()}))
    runners = []
    for g in range(1, 7):
        if g in styled:
            horse, finish = styled[g]
            front = horse == FA
            runners.append(Runner(horse, g, finish, 2.0 if front else 4.0, 1 if front else 6))
        else:
            place = next(places)
            runners.append(Runner(new(), g, place, 8.0, place))
    return at(CELL_D, day, 9, runners)


def prep(new: _Ids, day: date, front: str, closer: str) -> Race:
    """A KOK dirt 1700 race that gives `front` its style (first call 1 of 6) and `closer` its
    (first call 6 of 6)."""
    runners = [Runner(front, 1, 1, 2.0, 1), Runner(closer, 2, 6, 4.0, 6)]
    runners += [Runner(new(), g, g - 1, 8.0, g - 1) for g in range(3, 7)]
    return at(("KOK", "dirt", 1700, None, None), day, 5, runners)


def build_world() -> list[Race]:
    new = _Ids()
    k = thin()
    races: list[Race] = []
    # cell A: THIN_RACES races of 12, Sundays back from 2004-05-30; the winner rotates over gates
    for i in range(k):
        day = date(2004, 5, 30) - timedelta(weeks=i)
        races.append(at(CELL_A, day, 11, field(
            new, 12, lambda g, i=i: (g - 1 + 3 * i) % 12 + 1, lambda g: 4.0 + g)))  # fmt: skip
    # cell B: one race fewer, of 8, Saturdays back from 2004-05-29
    for i in range(k - 1):
        day = date(2004, 5, 29) - timedelta(weeks=i)
        races.append(at(CELL_B, day, 10, field(
            new, 8, lambda g, i=i: (g - 1 + 5 * i) % 8 + 1, lambda g: 3.0 + g)))  # fmt: skip
    # the same layout without a rail, and the same rail at another distance
    races.append(at(("TOK", "turf", 1600, "outer", None), date(2004, 5, 23), 3,
                    field(new, 12, lambda g: g, lambda g: 4.0 + g)))  # fmt: skip
    races.append(at(("TOK", "turf", 1400, "outer", "A"), date(2004, 5, 16), 4,
                    field(new, 12, lambda g: g, lambda g: 4.0 + g)))  # fmt: skip
    # cell E: three 2003 races of 8, 16 and 18 runners, the outside gate winning
    for day, n in ((date(2003, 10, 5), 8), (date(2003, 10, 12), 16), (date(2003, 10, 19), 18)):
        races.append(
            at(CELL_E, day, 11, field(new, n, lambda g, n=n: n - g + 1, lambda g: 2.0 + g))
        )
    # cell D: the styled horses' preps, a NAR run without corners, then five cell-D races
    races.append(prep(new, date(2004, 4, 3), FA, CA))
    races.append(prep(new, date(2004, 4, 10), FB, CB))
    nar = [Runner(NARH, 1, 1, None)] + [Runner(new(), g, g, None) for g in range(2, 7)]
    races.append(Race(date(2004, 3, 20), "44", 3, "dirt", 1200, None, None, tuple(nar),
                      jurisdiction="nar"))  # fmt: skip
    d1, d2, d3, d4, d5 = D_DAYS
    races.append(d_race(new, d1, {1: (FA, 1), 2: (CA, 6)}))
    races.append(d_race(new, d2, {5: (FA, 6), 6: (CA, 1)}))
    races.append(d_race(new, d3, {1: (CA, 6), 2: (FA, 1)}))
    races.append(d_race(new, d4, {5: (CA, 1), 6: (FA, 6)}))
    races.append(d_race(new, d5, {2: (FA, 1), 3: (CA, 6)}))
    # cell S: 12 gates, gate 3 scratched; gate 4 wins, gates 1 and 2 place (all inside of 12 gates;
    # by the 11 starters gate 4 would be middle and gate 8 outside)
    races.append(at(CELL_S, S_PAST, 7, scratch_field(new, [4, 1, 2, *range(5, S_GATES + 1)])))
    # cell T: a new course whose only counted start is a lone priced winner (a form-only race)
    races.append(at(CELL_T, T_PAST, 6, [Runner(new(), 1, 1, 3.0)]))
    # SUN
    races.append(
        at(CELL_A, SUN, 2, field(new, 12, lambda g: g % 12 + 1, lambda g: 4.0 + g), "10:00")
    )
    races.append(at(CELL_A, SUN, 11, field(new, 12, lambda g: g, lambda g: 4.0 + g), "15:00"))
    races.append(at(CELL_B, SUN, 10, field(new, 8, lambda g: g, lambda g: 3.0 + g), "14:20"))
    rd = [
        Runner(FA, 1, 1, 2.0, 1), Runner(CA, 2, 2, 4.0, 6), Runner(new(), 3, 3, 8.0, 3),
        Runner(NARH, 4, 4, 8.0, 4), Runner(FB, 5, 5, 8.0, 1), Runner(CB, 6, 6, 8.0, 6),
    ]  # fmt: skip
    races.append(at(CELL_D, SUN, 9, rd, "14:00"))
    for no, n, post in ((8, 8, "12:40"), (9, 12, "13:40"), (10, 16, "14:40"), (11, 18, "15:40")):
        cards = {18: "15:35"} if n == 18 else None  # after T-10 (15:30), before T-3 (15:37)
        races.append(
            at(CELL_E, SUN, no, field(new, n, lambda g: g, lambda g: 2.0 + g, cards), post)
        )
    races.append(at(CELL_N, SUN, 1, field(new, 16, lambda g: g, lambda g: 2.0 + g, {16: "none"}),
                    "11:00"))  # fmt: skip
    races.append(at(CELL_S, SUN, 7, scratch_field(new, [1, 2, *range(4, S_GATES + 1)]), "13:00"))
    races.append(at(CELL_T, SUN, 6, field(new, 9, lambda g: g, lambda g: 2.0 + g), "12:20"))
    # NEXT: cell B again, SUN's B race now counted
    races.append(at(CELL_B, NEXT, 10, field(new, 8, lambda g: g, lambda g: 3.0 + g), "14:20"))
    return races


def rid(cell: tuple, day: date, no: int) -> str:
    return f"jra:{day.isoformat()}:{cell[0]}:{no:02d}"


RA_EARLY, RA, RB = rid(CELL_A, SUN, 2), rid(CELL_A, SUN, 11), rid(CELL_B, SUN, 10)
RD, RN, RB_NEXT = rid(CELL_D, SUN, 9), rid(CELL_N, SUN, 1), rid(CELL_B, NEXT, 10)
E_RACE = {n: rid(CELL_E, SUN, no) for no, n in ((8, 8), (9, 12), (10, 16), (11, 18))}
RS, RS_PAST, RT = rid(CELL_S, SUN, 7), rid(CELL_S, S_PAST, 7), rid(CELL_T, SUN, 6)


def race_of(world: Sequence[Race], race_id: str) -> Race:
    return next(r for r in world if r.race_id == race_id)


def horse_at(world: Sequence[Race], race_id: str, gate: int) -> str:
    return next(x.horse for x in race_of(world, race_id).runners if x.draw == gate)


# ---------------------------------------------------------------------------------------------
# The frame files
# ---------------------------------------------------------------------------------------------


def _clear(folder: Path) -> None:
    if folder.exists():
        for stale in folder.glob("*.parquet"):
            stale.unlink()


def runs_row(r: Race, x: Runner) -> dict:
    return {
        "horse_id": x.horse, "race_id": r.race_id, "race_date": r.day,
        "jurisdiction": r.jurisdiction, "venue": r.venue, "race_no": r.no,
        "distance_m": r.distance, "surface": r.surface, "course_config": r.config,
        "going": "GOOD", "race_class": "C1" if r.jra else None, "field_size": r.size,
        "post_time_local": r.post, "status": "run", "horse_no": x.draw, "draw": x.draw,
        "is_scratched": x.scratched, "finish_pos": None if x.scratched else x.finish,
        "running_positions": None if x.corner1 is None else [x.corner1, x.corner1],
        "finish_time_s": None if x.scratched else 95.0 + 0.2 * (x.finish - 1), "win_odds": x.odds,
        "avail_utc": known_from(r.day),
    }  # fmt: skip


def card_row(r: Race, x: Runner) -> dict:
    key = {"race_id": r.race_id, "horse_id": x.horse}
    if x.card == "none":
        return {**key, "has_card": 0}
    return {
        **key, "race_class": "C1", "distance_m": r.distance, "surface": r.surface,
        "course_config": r.config, "rail_setting": r.rail, "post_time_local": r.post,
        "field_size": r.size, "draw": x.draw, "is_scratched": x.scratched,
        "card_avail_utc": jst(r.day, x.card) if x.card else jst(r.day), "has_card": 1,
    }  # fmt: skip


def write_world(data: Path, world: Sequence[Race]) -> None:
    """runs (every runner), and per JRA runner its spine and card rows, per race year."""
    ids = [r.race_id for r in world]
    assert len(ids) == len(set(ids)), "a race_id repeats in the world"
    runs = [runs_row(r, x) for r in world for x in r.runners]
    spine = [syn.Starter(r.race_id, x.horse, x.draw, r.post) for r in world if r.jra
             for x in r.runners]  # fmt: skip
    card = [card_row(r, x) for r in world if r.jra for x in r.runners]
    folder = frame_path(data, "long", "runs")
    folder.mkdir(parents=True, exist_ok=True)
    _clear(folder)
    for year in sorted({r["race_date"].year for r in runs}):
        mine = sorted((r for r in runs if r["race_date"].year == year),
                      key=lambda r: (r["horse_id"], r["race_date"], r["race_id"]))  # fmt: skip
        pq.write_table(table(mine, RUNS_SCHEMA), folder / f"{year}.parquet")
    _clear(frame_path(data, "runners", "spine"))
    _clear(frame_path(data, "runners", "card"))
    for year in sorted({s.day.year for s in spine}):
        syn.write_spine(data, year, spine)
    write_card(data, card)


# ---------------------------------------------------------------------------------------------
# The contract applied to the fixture
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Miss:
    reason: str


def third(gate: int, n: int) -> int:
    return 0 if 3 * gate <= n else 1 if 3 * gate <= 2 * n else 2


def fine_key(r: Race) -> tuple:
    return (r.venue, r.surface, r.distance, r.config, r.rail)


def coarse_key(r: Race) -> tuple:
    return (r.venue, r.surface, r.distance, r.config)


@dataclass(frozen=True)
class Start:
    race: Race
    runner: Runner

    @property
    def q(self) -> float | None:
        if self.runner.odds is None:
            return None
        total = sum(1.0 / x.odds for x in self.race.runners if x.odds is not None)
        return (1.0 / self.runner.odds) / total


def weight(start_day: date, today: date) -> float:
    return 0.5 ** ((today - start_day).days / half_life())


def target_rates(population: Sequence[Start], today: date) -> tuple[float, float]:
    """m_win and m_top3: the w-weighted win and top-3 rates over `population`."""
    mass = sum(weight(s.race.day, today) for s in population)
    m_win = sum(weight(s.race.day, today) for s in population if s.runner.finish == 1) / mass
    m_top3 = sum(weight(s.race.day, today) for s in population if s.runner.finish <= 3) / mass
    return m_win, m_top3


def stats(
    table_starts: Sequence[Start],
    cell: Sequence[Start],
    today: date,
    target: Sequence[Start] | None = None,
) -> dict:
    """The four values of a table over `table_starts` in the cell `cell` (spec 1.5), shrunk toward
    the rates of `target` (the cell itself unless given: the global starts for a thin cell)."""
    if not cell:
        return {**{s: Miss(ABSENT) for s in RATES}, "starts": 0.0}
    k = prior()

    def w(s: Start) -> float:
        return weight(s.race.day, today)

    m_win, m_top3 = target_rates(cell if target is None else target, today)
    big_w = sum(w(s) for s in table_starts)
    y = sum(w(s) for s in table_starts if s.runner.finish == 1)
    t3 = sum(w(s) for s in table_starts if s.runner.finish <= 3)
    priced = [s for s in table_starts if s.q is not None]
    yp = sum(w(s) for s in priced if s.runner.finish == 1)
    ep = sum(w(s) * s.q for s in priced)
    return {
        "win_rate": (y + k * m_win) / (big_w + k),
        "top3_rate": (t3 + k * m_top3) / (big_w + k),
        "ae": (yp + k * m_win) / (ep + k * m_win),
        "starts": float(len(table_starts)),
    }


def prefixed(name: str, values: dict) -> dict:
    return {f"{name}_{s}": v for s, v in values.items()}


class Oracle:
    def __init__(self, world: Sequence[Race], held: Iterable[date] = ()) -> None:
        held = set(held)
        self.races = [r for r in world if r.day not in held]
        self.runs: dict[str, list[tuple[date, str, int | None, int]]] = {}
        for r in self.races:
            for x in r.starters:
                self.runs.setdefault(x.horse, []).append((r.day, r.race_id, x.corner1, r.size))

    def style(self, horse: str, day: date) -> tuple[int | None, str | None]:
        """form's style_class from the horse's runs before `day`, or (None, reason)."""
        runs = sorted((t for t in self.runs.get(horse, []) if t[0] < day), reverse=True)
        if not runs:
            return None, UNDEF
        pcts = [(c - 1) / (n - 1) for _, _, c, n in runs if c is not None and n > 1]
        pcts = pcts[: form.STYLE_RUNS]
        if not pcts:
            return None, NOT_PUB
        return bisect.bisect_left(form.STYLE_CUTS, sum(pcts) / len(pcts)), None

    def counted(self, day: date) -> list[Race]:
        return [r for r in self.races if r.jra and r.day < day]

    def cell(self, race: Race) -> tuple[list[Start], str]:
        """The counted starts of the cell used and which level ("fine" or "coarse")."""
        known = self.counted(race.day)
        fine = [r for r in known if fine_key(r) == fine_key(race)]
        if len(fine) >= thin():
            used, level = fine, "fine"
        else:
            used, level = [r for r in known if coarse_key(r) == coarse_key(race)], "coarse"
        return [Start(r, x) for r in used for x in r.starters], level

    def global_starts(self, day: date) -> list[Start]:
        """Every counted JRA start before `day`, any course (holdout days dropped)."""
        return [Start(r, x) for r in self.counted(day) for x in r.starters]

    def target(self, race: Race, cell: Sequence[Start]) -> list[Start]:
        """The shrinkage target's population: C when it holds THIN_RACES races, else global."""
        if len({s.race.race_id for s in cell}) >= thin():
            return list(cell)
        return self.global_starts(race.day)

    def tables(self, race: Race, runner: Runner, cell: Sequence[Start]) -> dict:
        target = self.target(race, cell)
        mine = third(runner.draw, race.gates)
        in_third = [s for s in cell if third(s.runner.draw, s.race.gates) == mine]
        out = prefixed("draw_third", stats(in_third, cell, race.day, target))
        style, why = self.style(runner.horse, race.day)
        if style is None:
            out.update({f"draw_style_{s}": Miss(why) for s in STATS})
        else:
            same = [s for s in in_third if self.style(s.runner.horse, s.race.day)[0] == style]
            out.update(prefixed("draw_style", stats(same, cell, race.day, target)))
        return out

    def row(self, race: Race, runner: Runner, decision: str) -> dict:
        if runner.card == "none":
            return {n: Miss(NOT_PUB) for n in ALL_FEATURES}
        decided = jst(race.day, race.post) - timedelta(minutes=MINUTES[decision])
        if runner.card is not None and jst(race.day, runner.card) > decided:
            return {n: Miss(NOT_YET) for n in ALL_FEATURES}
        g, n = runner.draw, race.gates
        out = {"draw_rel": g / n, "draw_rel_x_field_size": (g / n - 0.5) * n}
        out.update(self.tables(race, runner, self.cell(race)[0]))
        return out


def assert_row(row: dict, expected: dict, where: object) -> None:
    for name, want in expected.items():
        got, why = row[name], row[name + "__reason"]
        if isinstance(want, Miss):
            assert syn.isnull(got) and why == want.reason, (where, name, got, why, want)
        else:
            assert not syn.isnull(got) and syn.isnull(why), (where, name, got, why, want)
            assert got == pytest.approx(want, rel=1e-9, abs=1e-12), (where, name, got, want)


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    data: Path
    world: list[Race]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    """The world written once and `course_draw` built for 2004 at T-3 and T-10."""
    root = (tmp_path_factory.mktemp("course_draw") / "data").resolve()
    root.mkdir()
    world = build_world()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write_world(root, world)
        for decision in DECISIONS:
            build_concept(COURSE_DRAW, decision, 2004)
        yield Built(root, world)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of the world's frame for a test that changes it."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_world(root, build_world())
    return root


def store(data: Path, decision: str = "T-3") -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, COURSE_DRAW, decision, 2004))


def row_at(rows: dict, world: Sequence[Race], race_id: str, gate: int) -> dict:
    return rows[(race_id, horse_at(world, race_id, gate))]


def same(a: object, b: object) -> bool:
    return (syn.isnull(a) and syn.isnull(b)) or a == b


# ---------------------------------------------------------------------------------------------
# The registry, the fill and the fixture
# ---------------------------------------------------------------------------------------------


def test_the_registry_declares_course_draw() -> None:
    reg = default_registry()
    assert course_draw.NAME == COURSE_DRAW and reg.concept(COURSE_DRAW) is course_draw.CONCEPT
    assert callable(course_draw.CONCEPT.history) and callable(course_draw.CONCEPT.live)
    declared = {f.name: f for f in course_draw.CONCEPT.features}
    missing = [n for n in ALL_FEATURES if n not in declared]
    assert not missing, missing
    card = {Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE}
    for name in ALL_FEATURES:
        f = declared[name]
        assert card <= f.reasons, (name, f.reasons)
        assert any("card" in i for i in f.inputs), (name, f.inputs)
    for name in TABLE_FEATURES:
        assert any("runs" in i for i in declared[name].inputs), (name, declared[name].inputs)
    for t in TABLES:
        for s in RATES:
            assert Reason.HISTORY_ABSENT in declared[f"{t}_{s}"].reasons, (t, s)
    for s in STATS:
        assert Reason.STRUCTURALLY_UNDEFINED in declared[f"draw_style_{s}"].reasons, s
    # the module constants the expectations are worked out with
    assert 0 < course_draw.HALF_LIFE_DAYS <= 3650
    assert 0 < course_draw.PRIOR_STARTS <= 200
    assert isinstance(course_draw.THIN_RACES, int) and 4 <= course_draw.THIN_RACES <= 40


def test_the_concept_declares_the_fold_mean_fill() -> None:
    # owner 2026-12-07: wave 3 declares the fold mean plus a flag from the start
    assert course_draw.CONCEPT.fill is Fill.FOLD_MEAN
    assert default_registry().concept(COURSE_DRAW).fill is Fill.FOLD_MEAN


def test_the_fixture_has_the_shape_the_expectations_rely_on() -> None:
    world, oracle = build_world(), Oracle(build_world())
    known = oracle.counted(SUN)
    assert sum(fine_key(r) == CELL_A for r in known) == thin()
    assert sum(fine_key(r) == CELL_B for r in known) == thin() - 1
    assert oracle.cell(race_of(world, RA))[1] == "fine"
    assert oracle.cell(race_of(world, RB))[1] == "coarse"
    assert oracle.cell(race_of(world, RB_NEXT))[1] == "fine"
    assert oracle.style(FA, SUN) == (0, None) and oracle.style(FB, SUN) == (0, None)
    assert oracle.style(CA, SUN) == (3, None) and oracle.style(CB, SUN) == (3, None)
    assert oracle.style(NARH, SUN) == (None, NOT_PUB)
    assert oracle.style(horse_at(world, RD, 3), SUN) == (None, UNDEF)
    # the scratch races: 12 gates on the card, 11 starters (field_size), gate 3 scratched
    for race_id in (RS, RS_PAST):
        race = race_of(world, race_id)
        assert (race.gates, race.size, len(race.runners)) == (S_GATES, S_GATES - 1, S_GATES)
        assert [x.draw for x in race.runners if x.scratched] == [S_SCRATCH]
    # thin coarse cells (target: the global rate) and a populous one (target: its own starts)
    for race_id, races in ((RD, 5), (E_RACE[12], 3), (RS, 1), (RT, 1), (RB, 2 * thin())):
        race = race_of(world, race_id)
        cell, level = oracle.cell(race)
        assert (level, len({s.race.race_id for s in cell})) == ("coarse", races), race_id
    lone = oracle.cell(race_of(world, RT))[0]
    assert [(s.runner.finish, s.runner.draw) for s in lone] == [(1, 1)]


# ---------------------------------------------------------------------------------------------
# Broad: every row, every column within a race
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_every_row_follows_the_contract_at_both_decision_times(built: Built, decision: str) -> None:
    rows = store(built.data, decision)
    world = built.world
    expected_keys = {(r.race_id, x.horse) for r in world if r.jra and r.day.year == 2004
                     for x in r.runners}  # fmt: skip
    assert set(rows) == expected_keys
    # owner 2026-12-07: the gate over the gates on the card is never above 1, scratched runners'
    # own rows included
    rel = {key: row["draw_rel"] for key, row in rows.items() if not syn.isnull(row["draw_rel"])}
    above = {key: v for key, v in rel.items() if not 0.0 < v <= 1.0}
    assert len(rel) > 0 and not above, above
    oracle = Oracle(world)
    for r in world:
        if not r.jra or r.day.year != 2004:
            continue
        for x in r.starters:  # a scratched runner's own row: not decided, not pinned
            assert_row(
                rows[(r.race_id, x.horse)],
                oracle.row(r, x, decision),
                (decision, r.race_id, x.draw),
            )


def test_every_declared_feature_varies_within_a_race(built: Built) -> None:
    # owner 2026-12-07: race-level facts cancel in a within-race model, so no column is
    # race-constant; checked over every feature the concept declares, not only the ones named here
    rows = store(built.data, "T-3")
    by_race: dict[str, list[dict]] = {}
    for (race_id, _), row in rows.items():
        by_race.setdefault(race_id, []).append(row)
    constant = []
    for f in course_draw.CONCEPT.features:
        varies = any(
            len({round(float(row[f.name]), 12) for row in race_rows if not syn.isnull(row[f.name])})
            > 1
            for race_rows in by_race.values()
        )
        if not varies:
            constant.append(f.name)
    assert not constant, f"race-constant in every race of the fixture: {constant}"


# ---------------------------------------------------------------------------------------------
# Relative draw and the thirds for field sizes 8, 12, 16 and 18
# ---------------------------------------------------------------------------------------------

# (field size, gate, draw_rel, draw_rel_x_field_size, starts in its cell-E third: 13 / 14 / 15)
REL_DRAWS = [
    (8, 1, 0.125, -3.0, 13), (8, 2, 0.25, -2.0, 13), (8, 3, 0.375, -1.0, 14),
    (8, 5, 0.625, 1.0, 14), (8, 6, 0.75, 2.0, 15), (8, 8, 1.0, 4.0, 15),
    (12, 4, 1 / 3, -2.0, 13), (12, 5, 5 / 12, -1.0, 14), (12, 6, 0.5, 0.0, 14),
    (12, 8, 2 / 3, 2.0, 14), (12, 9, 0.75, 3.0, 15), (12, 12, 1.0, 6.0, 15),
    (16, 5, 0.3125, -3.0, 13), (16, 6, 0.375, -2.0, 14), (16, 10, 0.625, 2.0, 14),
    (16, 11, 0.6875, 3.0, 15), (16, 16, 1.0, 8.0, 15),
    (18, 1, 1 / 18, -8.0, 13), (18, 6, 1 / 3, -3.0, 13), (18, 7, 7 / 18, -2.0, 14),
    (18, 12, 2 / 3, 3.0, 14), (18, 13, 13 / 18, 4.0, 15), (18, 18, 1.0, 9.0, 15),
]  # fmt: skip


@pytest.mark.parametrize(("n", "gate", "rel", "crossed", "starts"), REL_DRAWS)
def test_relative_draw_and_thirds_follow_the_field_size(
    built: Built, n: int, gate: int, rel: float, crossed: float, starts: int
) -> None:
    # cell E's history: one race each of 8 (thirds 2/3/3), 16 (5/5/6) and 18 (6/6/6) runners, so
    # its inside, middle and outside thirds hold 13, 14 and 15 starts: the exposure names the third
    # of both the row's gate and every past start's
    row = row_at(store(built.data, "T-3"), built.world, E_RACE[n], gate)
    assert row["draw_rel"] == pytest.approx(rel, rel=1e-12)
    assert row["draw_rel_x_field_size"] == pytest.approx(crossed, abs=1e-12)
    assert row["draw_third_starts"] == starts


# (gate, draw_rel = g / 12, draw_rel_x_field_size = (g / 12 - 1/2) x 12, starts in its third of
# RS_PAST: inside 1, 2, 4 (3 scratched) / middle 5-8 / outside 9-12). By the 11 starters instead:
# 1/11, 4/11 middle, 8/11 outside, 12/11 > 1, and RS_PAST's thirds 2 / 4 / 5.
SCRATCH_DRAWS = [(1, 1 / 12, -5.0, 3), (4, 1 / 3, -2.0, 3), (8, 2 / 3, 2.0, 4), (12, 1.0, 6.0, 4)]


@pytest.mark.parametrize(("gate", "rel", "crossed", "starts"), SCRATCH_DRAWS)
def test_a_late_scratch_inside_the_runner_keeps_the_gates_on_the_card(
    built: Built, gate: int, rel: float, crossed: float, starts: int
) -> None:
    # owner 2026-12-07: relative draw = gate / the gates on the card, scratched runners included,
    # for the row (draw_rel, its third, draw_rel_x_field_size) and for the past start's third
    world = built.world
    for decision in DECISIONS:
        row = row_at(store(built.data, decision), world, RS, gate)
        assert row["draw_rel"] == pytest.approx(rel, rel=1e-12), decision
        assert row["draw_rel_x_field_size"] == pytest.approx(crossed, abs=1e-12), decision
        assert row["draw_third_starts"] == starts, decision
    # the cell's stats follow the thirds: RS_PAST's gate 4 won and gates 1, 2 placed, all inside
    w, k = weight(S_PAST, SUN), prior()
    _, m_top3 = global_rates()  # cell S holds one race: the global target
    want_top3 = {1: (3 * w + k * m_top3) / (3 * w + k), 4: (3 * w + k * m_top3) / (3 * w + k),
                 8: k * m_top3 / (4 * w + k), 12: k * m_top3 / (4 * w + k)}  # fmt: skip
    row = row_at(store(built.data, "T-3"), world, RS, gate)
    assert row["draw_third_top3_rate"] == pytest.approx(want_top3[gate], rel=1e-9)
    race = race_of(world, RS)
    runner = next(x for x in race.runners if x.draw == gate)
    assert_row(row, Oracle(world).row(race, runner, "T-3"), ("RS", gate))


# ---------------------------------------------------------------------------------------------
# Decay and shrinkage, hand-worked on cell D
# ---------------------------------------------------------------------------------------------


def _w(i: int) -> float:
    """The weight on SUN of cell D's race i (1-5: 36, 29, 22, 15 and 8 days before)."""
    return weight(D_DAYS[i - 1], SUN)


def _values(big_w: float, y: float, t3: float, ep: float, starts: int, m_win: float, m_top3: float):
    k = prior()
    return {
        "win_rate": (y + k * m_win) / (big_w + k),
        "top3_rate": (t3 + k * m_top3) / (big_w + k),
        "ae": (y + k * m_win) / (ep + k * m_win),
        "starts": float(starts),
    }


# cell D holds five races, fewer than THIN_RACES: its target is the global JRA rate at SUN over
# every counted JRA start of the world (owner 2026-12-07), not cell D's own rates (every race of 6,
# one winner, three top 3s: 1/6 and 1/2)
D_OWN_WIN, D_OWN_TOP3 = 1 / 6, 1 / 2


def global_rates(day: date = SUN, held: Iterable[date] = ()) -> tuple[float, float]:
    """The global JRA m_win, m_top3 at `day`: every counted JRA starter of the world before it."""
    return target_rates(Oracle(build_world(), held).global_starts(day), day)


def test_draw_third_ae_is_decayed_and_shrunk_hand_worked(built: Built) -> None:
    rows = store(built.data, "T-3")
    d_win, d_top3 = global_rates()
    assert abs(d_win - D_OWN_WIN) > 0.01 and abs(d_top3 - D_OWN_TOP3) > 0.01
    w1, w2, w3, w4, w5 = (_w(i) for i in range(1, 6))
    total = w1 + w2 + w3 + w4 + w5
    # inside (gates 1-2): FA's wins at q 0.4 in races 1, 3 and 5, CA (q 0.2) unplaced in 1 and 3,
    # fillers (q 0.1) 2nd and 3rd in races 2 and 4, a filler 2nd in race 5
    inside_sums = (2 * total, w1 + w3 + w5, w1 + w3 + 2 * (w2 + w4 + w5),
                   0.6 * (w1 + w3) + 0.2 * (w2 + w4) + 0.5 * w5, 10)  # fmt: skip
    inside = _values(*inside_sums, d_win, d_top3)
    # middle (3-4): fillers 2nd/3rd in races 1 and 3, 4th/5th in 2 and 4; CA 6th and a filler 3rd
    # in race 5
    middle = _values(2 * total, 0.0, 2 * (w1 + w3) + w5,
                     0.2 * (w1 + w2 + w3 + w4) + 0.3 * w5, 10, d_win, d_top3)  # fmt: skip
    # outside (5-6): CA's wins at q 0.2 in races 2 and 4 (FA 6th at 0.4), fillers 4th/5th else
    outside = _values(2 * total, w2 + w4, w2 + w4,
                      0.2 * (w1 + w3 + w5) + 0.6 * (w2 + w4), 10, d_win, d_top3)  # fmt: skip
    for gate, want in (
        (1, inside),
        (2, inside),
        (3, middle),
        (4, middle),
        (5, outside),
        (6, outside),
    ):
        assert_row(row_at(rows, built.world, RD, gate), prefixed("draw_third", want), ("RD", gate))
    # the decay: undecayed sums (every w = 1) give another value, and so does no shrinkage
    flat = _values(10, 3, 8, 0.6 * 2 + 0.2 * 2 + 0.5, 10, d_win, d_top3)
    fa = row_at(rows, built.world, RD, 1)
    assert fa["draw_third_ae"] != pytest.approx(flat["ae"], rel=1e-9)
    raw_ae = (w1 + w3 + w5) / (0.6 * (w1 + w3) + 0.2 * (w2 + w4) + 0.5 * w5)
    assert 1.0 < fa["draw_third_ae"] < raw_ae  # pulled from the raw A/E toward 1
    assert d_win < fa["draw_third_win_rate"] < (w1 + w3 + w5) / (2 * total)
    # the thin cell's own rates are not its target (they read 1/6 and 1/2)
    own = _values(*inside_sums, D_OWN_WIN, D_OWN_TOP3)
    assert fa["draw_third_win_rate"] != pytest.approx(own["win_rate"], rel=1e-6)
    assert fa["draw_third_top3_rate"] != pytest.approx(own["top3_rate"], rel=1e-6)


# ---------------------------------------------------------------------------------------------
# Draw x running style
# ---------------------------------------------------------------------------------------------


def test_draw_style_splits_the_third_by_the_runners_style(built: Built) -> None:
    rows = store(built.data, "T-3")
    w1, w2, w3, w4, w5 = (_w(i) for i in range(1, 6))
    fa_in = w1 + w3 + w5  # FA (front runner) inside: three wins at q 0.4
    ca_in = w1 + w3  # CA (closer) inside: two losses at q 0.2
    out = w2 + w4  # outside: FA's two losses at q 0.4, CA's two wins at q 0.2
    d_win, d_top3 = global_rates()  # cell D is thin: the global target
    expected = {
        1: _values(fa_in, fa_in, fa_in, 0.4 * fa_in, 3, d_win, d_top3),  # FA: front, inside
        2: _values(ca_in, 0.0, 0.0, 0.2 * ca_in, 2, d_win, d_top3),  # CA: closer, inside
        5: _values(out, 0.0, 0.0, 0.4 * out, 2, d_win, d_top3),  # FB: front, outside
        6: _values(out, out, out, 0.2 * out, 2, d_win, d_top3),  # CB: closer, outside
    }
    for gate, want in expected.items():
        assert_row(row_at(rows, built.world, RD, gate), prefixed("draw_style", want), ("RD", gate))
    # same third, different style: the split, not the third, sets the value
    fa, ca = row_at(rows, built.world, RD, 1), row_at(rows, built.world, RD, 2)
    assert fa["draw_third_ae"] == pytest.approx(ca["draw_third_ae"], rel=1e-12)
    assert fa["draw_style_ae"] > 1.0 > ca["draw_style_ae"]
    # no style: a debut is structurally undefined, a horse with only a NAR run (no corners) not
    # published; their third tables stay
    debut, nar = row_at(rows, built.world, RD, 3), row_at(rows, built.world, RD, 4)
    assert_row(debut, {f"draw_style_{s}": Miss(UNDEF) for s in STATS}, "RD debut")
    assert_row(nar, {f"draw_style_{s}": Miss(NOT_PUB) for s in STATS}, "RD NAR only")
    assert not syn.isnull(debut["draw_third_ae"]) and not syn.isnull(nar["draw_third_ae"])


# ---------------------------------------------------------------------------------------------
# The course cell and the thin-cell fallback
# ---------------------------------------------------------------------------------------------


def test_a_cell_with_thin_races_reads_its_own_rail_and_distance_only(built: Built) -> None:
    # RA: cell A has exactly THIN_RACES counted races of 12 (4 starts per third each); the race of
    # the same layout without a rail, the 1400 m race and SUN's earlier cell-A race never count
    rows, k = store(built.data, "T-3"), thin()
    world = built.world
    oracle = Oracle(world)
    for gate in range(1, 13):
        row = row_at(rows, world, RA, gate)
        assert row["draw_third_starts"] == 4 * k, gate
    a_only = [Start(r, x) for r in oracle.counted(SUN) if fine_key(r) == CELL_A for x in r.runners]
    inside = [s for s in a_only if third(s.runner.draw, 12) == 0]
    assert_row(row_at(rows, world, RA, 1), prefixed("draw_third", stats(inside, a_only, SUN)), "RA")


def test_a_cell_one_race_short_of_thin_falls_back_to_the_coarse_cell(built: Built) -> None:
    # RB: cell B has THIN_RACES - 1 counted races, so it reads (TOK, turf, 1600, outer): cell A's
    # races (4/4/4), B's own (2/3/3 per race of 8) and the race without a rail (4/4/4)
    rows, k = store(built.data, "T-3"), thin()
    world = built.world
    oracle = Oracle(world)
    counts = {1: 4 * k + 2 * (k - 1) + 4, 3: 4 * k + 3 * (k - 1) + 4, 6: 4 * k + 3 * (k - 1) + 4}
    for gate, want in counts.items():
        assert row_at(rows, world, RB, gate)["draw_third_starts"] == want, gate
    known = oracle.counted(SUN)
    coarse = [Start(r, x) for r in known if coarse_key(r) == coarse_key(race_of(world, RB))
              for x in r.runners]  # fmt: skip
    own = [Start(r, x) for r in known if fine_key(r) == CELL_B for x in r.runners]
    inside_coarse = [s for s in coarse if third(s.runner.draw, s.race.gates) == 0]
    inside_own = [s for s in own if third(s.runner.draw, s.race.gates) == 0]
    rb = row_at(rows, world, RB, 1)
    assert_row(rb, prefixed("draw_third", stats(inside_coarse, coarse, SUN)), "RB coarse")
    assert rb["draw_third_ae"] != pytest.approx(stats(inside_own, own, SUN)["ae"], rel=1e-9)
    # the next week SUN's B race is counted: THIN_RACES races, cell B's own values
    nxt = row_at(rows, world, RB_NEXT, 1)
    assert nxt["draw_third_starts"] == 2 * k
    assert row_at(rows, world, RB_NEXT, 4)["draw_third_starts"] == 3 * k
    known = oracle.counted(NEXT)
    own = [Start(r, x) for r in known if fine_key(r) == CELL_B for x in r.runners]
    inside_own = [s for s in own if third(s.runner.draw, s.race.gates) == 0]
    assert_row(nxt, prefixed("draw_third", stats(inside_own, own, NEXT)), "RB_NEXT own")


def test_a_thin_coarse_cell_shrinks_toward_the_global_rate(built: Built) -> None:
    # owner 2026-12-07 (Chukyo 2012-03-03 R10 read m_win = 1.0): cell T's coarse cell holds one
    # counted start, a lone winner, so its own m_win and m_top3 would be 1.0; the target is the
    # global JRA rate over every counted JRA start before d, decayed the same way
    rows, world, k = store(built.data, "T-3"), built.world, prior()
    g_win, g_top3 = global_rates()
    assert 0.0 < g_win < g_top3 < 0.5
    w = weight(T_PAST, SUN)
    # gate 1 (inside): an empty table, so each rate is the target itself, not 1.0
    inside = row_at(rows, world, RT, 1)
    want = {"draw_third_win_rate": g_win, "draw_third_top3_rate": g_top3, "draw_third_ae": 1.0,
            "draw_third_starts": 0.0}  # fmt: skip
    assert_row(inside, want, "RT inside")
    # gate 9 (outside, with the lone 1-gate past start): the win pulled toward the global rate
    outside = row_at(rows, world, RT, 9)
    want = {
        "draw_third_win_rate": (w + k * g_win) / (w + k),
        "draw_third_top3_rate": (w + k * g_top3) / (w + k),
        "draw_third_starts": 1.0,
    }
    assert_row(outside, want, "RT outside")
    assert outside["draw_third_win_rate"] < 0.5
    # a coarse cell of THIN_RACES or more races keeps its own population's rates (RB: 2 x THIN)
    oracle = Oracle(world)
    coarse, _ = oracle.cell(race_of(world, RB))
    inside_coarse = [s for s in coarse if third(s.runner.draw, s.race.gates) == 0]
    rb = row_at(rows, world, RB, 1)
    own = stats(inside_coarse, coarse, SUN)
    globally = stats(inside_coarse, coarse, SUN, oracle.global_starts(SUN))
    assert rb["draw_third_win_rate"] == pytest.approx(own["win_rate"], rel=1e-9)
    assert rb["draw_third_win_rate"] != pytest.approx(globally["win_rate"], rel=1e-6)


def test_a_course_never_run_before_has_no_rate_and_zero_exposure(built: Built) -> None:
    rows = store(built.data, "T-3")
    row = row_at(rows, built.world, RN, 1)  # a debut filler on a course never run before
    assert_row(row, {**{f"draw_third_{s}": Miss(ABSENT) for s in RATES},
                     "draw_third_starts": 0.0, "draw_rel": 1 / 16}, "RN")  # fmt: skip
    assert_row(row, {f"draw_style_{s}": Miss(UNDEF) for s in STATS}, "RN style")


# ---------------------------------------------------------------------------------------------
# The card's availability
# ---------------------------------------------------------------------------------------------


def test_the_card_gates_every_feature(built: Built) -> None:
    late, early = store(built.data, "T-3"), store(built.data, "T-10")
    world = built.world
    # RN's gate 16 has no card row: nothing of it is known
    for rows in (late, early):
        assert_row(row_at(rows, world, RN, 16), {n: Miss(NOT_PUB) for n in ALL_FEATURES}, "RN 16")
    # the 18-runner race's gate 18: its card row is stamped 15:35, after T-10 and before T-3
    assert_row(row_at(early, world, E_RACE[18], 18), {n: Miss(NOT_YET) for n in ALL_FEATURES},
               "E18 T-10")  # fmt: skip
    present = row_at(late, world, E_RACE[18], 18)
    assert present["draw_rel"] == 1.0 and present["draw_third_starts"] == 15


# ---------------------------------------------------------------------------------------------
# Leave-one-out and only results before d
# ---------------------------------------------------------------------------------------------


def altered(r: Race) -> Race:
    """`r` with its starters' finish order reversed and their prices rotated by one gate (a
    scratched runner stays as it was)."""
    odds = [x.odds for x in r.starters]
    turned = iter(replace(x, finish=r.size - x.finish + 1, odds=odds[(j + 1) % r.size])
                  for j, x in enumerate(r.starters))  # fmt: skip
    return replace(r, runners=tuple(x if x.scratched else next(turned) for x in r.runners))


def test_a_race_never_counts_in_its_own_cells_nor_any_result_of_its_day(data: Path) -> None:
    world = build_world()
    build_concept(COURSE_DRAW, "T-3", 2004)
    before = store(data)
    # SUN's earlier cell-A race (10:00) is not counted at RA (15:00): the two read the same cells
    for gate in (1, 5, 12):
        a, b = row_at(before, world, RA_EARLY, gate), row_at(before, world, RA, gate)
        for name in TABLE_FEATURES:
            assert same(a[name], b[name]), (gate, name, a[name], b[name])
    # every race of SUN and later changes its result, and more races run after SUN
    new = _Ids()
    new.n = 900000
    later = [
        at(CELL_A, date(2004, 6, 20), 11, field(new, 12, lambda g: 13 - g, lambda g: 4.0 + g)),
        at(CELL_E, date(2004, 6, 19), 11, field(new, 18, lambda g: g, lambda g: 2.0 + g)),
        d_race(new, date(2004, 6, 19), {1: (CA, 1), 2: (FA, 6)}),
    ]
    changed = [altered(r) if r.day >= SUN else r for r in world] + later
    write_world(data, changed)
    build_concept(COURSE_DRAW, "T-3", 2004)
    after = store(data)
    for key, row in before.items():
        if syn.day_of_key(key) != SUN:
            continue
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                assert same(row[column], after[key][column]), (key, column, row[column])
    # the change is seen the next week: RB_NEXT counts SUN's B race, now with its result reversed
    nxt = race_of(changed, RB_NEXT)
    gate1 = next(x for x in nxt.runners if x.draw == 1)
    assert_row(after[(RB_NEXT, gate1.horse)], Oracle(changed).row(nxt, gate1, "T-3"), "RB_NEXT")
    assert after[(RB_NEXT, gate1.horse)]["draw_third_ae"] != pytest.approx(
        before[(RB_NEXT, gate1.horse)]["draw_third_ae"], rel=1e-9
    )


def test_holdout_days_runs_are_dropped(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    syn.stand_in(monkeypatch, {HELD})
    build_concept(COURSE_DRAW, "T-3", 2004)
    rows, world = store(data), build_world()
    # D's second race is held: FB and CB keep only race 4 outside; the global target (cell D is
    # thin) drops the held day's starts too
    w4 = _w(4)
    d_win, d_top3 = global_rates(SUN, {HELD})
    assert d_win != pytest.approx(global_rates(SUN)[0], rel=1e-9)
    assert_row(
        row_at(rows, world, RD, 5),
        prefixed("draw_style", _values(w4, 0.0, 0.0, 0.4 * w4, 1, d_win, d_top3)),
        "FB held",
    )
    assert_row(
        row_at(rows, world, RD, 6),
        prefixed("draw_style", _values(w4, w4, w4, 0.2 * w4, 1, d_win, d_top3)),
        "CB held",
    )
    oracle = Oracle(world, held={HELD})
    for r in world:
        if r.day in (SUN, NEXT):
            for x in r.starters:
                assert_row(
                    rows[(r.race_id, x.horse)], oracle.row(r, x, "T-3"), ("held", r.race_id, x.draw)
                )


# ---------------------------------------------------------------------------------------------
# The store and the live builder
# ---------------------------------------------------------------------------------------------


def test_the_store_file_holds_floats(built: Built) -> None:
    schema = pq.read_schema(syn.store_path(built.data, COURSE_DRAW, "T-3", 2004))
    for name in ALL_FEATURES:
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)


@pytest.mark.parametrize("decision", DECISIONS)
def test_the_live_builder_agrees_with_history(built: Built, decision: str) -> None:
    card = day_rows(built.data, SUN).to_pandas()
    report = parity(COURSE_DRAW, SUN, {"card": card}, decision=decision)
    assert len(card) > 0, "SUN has spine rows"
    assert report.status == "parity", report
