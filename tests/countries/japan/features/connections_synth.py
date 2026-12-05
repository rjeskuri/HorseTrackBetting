"""Synthetic frame blocks and hand-worked expectations for the connections tests (#1236).

Nothing here calls the code under test: every expected value is worked out from the fixtures by
the definitions the test module's docstring pins (docs/feature-spec.md 1.3, 1.5 and 2.3).

- `Ride` is one start of a race: horse (None: a filler horse of the race), jockey, trainer and the
  final win odds. `race(...)` builds a `form_synth.Race` of exactly five starters (every race of
  the fixtures, JRA and NAR alike, so the population means of a race-level cell are exact): the
  `placed` positions hold the given rides, the others fillers (horse `1998<tag:04d><pos:02d>`,
  jockey `059<pos:02d>`, trainer `019<pos:02d>`, odds 3 + 2 x pos). NAR races carry no odds and
  NAR codes for their fillers. A scratched ride is an extra entry with no finish and no odds.
- `card_row(...)` is a row of the frame's runners block `card` (form_synth's schema).
- `Sums` of a person's (or pair's) rides at a race day: decayed starts, wins, top-3 finishes and
  market-expected wins (sum of w x q, q the normalised final win odds of spec 1.3).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from form_synth import Entry, Race, jst

FIELD = 5
PW, P3, QBAR = 1 / FIELD, 3 / FIELD, 1 / FIELD  # population means of a complete five-runner race


@dataclass(frozen=True)
class Ride:
    horse: str | None
    jockey: str | None
    trainer: str | None
    odds: float | None = None


def filler_horse(tag: int, pos: int) -> str:
    return f"1998{tag:04d}{pos:02d}"


def race(
    day: date,
    venue: str,
    race_no: int,
    surface: str,
    distance: int,
    race_class: str | None,
    placed: Mapping[int, Ride],
    *,
    tag: int,
    jurisdiction: str = "jra",
    scratched: Sequence[Ride] = (),
    fill: bool = True,
) -> Race:
    """A race in finish order: positions 1..5, `placed` where given, fillers elsewhere (with
    `fill`; without it only the placed rides, in position order)."""
    jra = jurisdiction == "jra"
    entries = []
    positions = range(1, FIELD + 1) if fill else sorted(placed)
    for place, pos in enumerate(positions, start=1):
        ride = placed.get(pos)
        if ride is None:
            code = "05" if jra else "31"
            ride = Ride(
                None, f"{code}9{pos:02d}", f"{'01' if jra else '32'}9{pos:02d}", 3.0 + 2 * pos
            )
        horse = ride.horse if ride.horse is not None else filler_horse(tag, pos)
        odds = (ride.odds if ride.odds is not None else 3.0 + 2 * pos) if jra else None
        entries.append(
            Entry(
                horse,
                time=round(distance / 1000 * 60 + 0.2 * place, 6),
                odds=odds,
                jockey=ride.jockey,
                trainer=ride.trainer,
                wt=55.0,
            )
        )
    for k, ride in enumerate(scratched, start=FIELD + 1):
        horse = ride.horse if ride.horse is not None else filler_horse(tag, k)
        entries.append(Entry(horse, jockey=ride.jockey, trainer=ride.trainer, scratched=True))
    return Race(day, jurisdiction, venue, race_no, surface, distance, race_class, tuple(entries))


def starters(r: Race) -> list[Entry]:
    return [e for e in r.entries if not e.scratched]


def entry_at(r: Race, pos: int) -> Entry:
    """The starter finishing `pos`-th (1-based)."""
    return starters(r)[pos - 1]


def q_at(r: Race, pos: int) -> float:
    """The normalised final win odds share of the `pos`-th finisher (spec 1.3)."""
    inverse = [1.0 / e.odds for e in starters(r)]
    return inverse[pos - 1] / sum(inverse)


def card_row(
    race_id: str,
    horse_id: str,
    *,
    race_class: str,
    distance: int,
    surface: str,
    post: str,
    jockey: str | None,
    trainer: str | None,
    avail: object = None,
) -> dict:
    day = date.fromisoformat(race_id.split(":")[1])
    return {
        "race_id": race_id,
        "horse_id": horse_id,
        "race_class": race_class,
        "distance_m": distance,
        "surface": surface,
        "post_time_local": post,
        "field_size": FIELD,
        "jockey_code": jockey,
        "trainer_code": trainer,
        "actual_wt_kg": 55.0,
        "is_scratched": False,
        "card_avail_utc": jst(day) if avail is None else avail,
        "has_card": 1,
    }


# ---------------------------------------------------------------------------------------------
# Expectations
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sums:
    starts: float  # sum of w
    wins: float  # sum of w x won
    top3: float  # sum of w x top3
    expected: float  # sum of w x q


def weight(days: int, half_life: float) -> float:
    return 0.5 ** (days / half_life)


def sums(rides: Iterable[tuple[Race, int]], day: date, half_life: float) -> Sums:
    """`rides` as (race, finishing position) pairs, decayed to `day`."""
    n = won = top = exp = 0.0
    for r, pos in rides:
        w = weight((day - r.day).days, half_life)
        n += w
        won += w * (pos == 1)
        top += w * (pos <= 3)
        exp += w * q_at(r, pos)
    return Sums(n, won, top, exp)


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def person(rides: Iterable[tuple[Race, int]], day: date, half_life: float, k: float) -> dict:
    """A jockey's or trainer's cell of a race-level population (mean win 1/5, top 3 3/5, q 1/5)."""
    s = sums(rides, day, half_life)
    return {
        "starts": s.starts,
        "win": (s.wins + k * PW) / (s.starts + k),
        "top3": (s.top3 + k * P3) / (s.starts + k),
        "ae": (s.wins + k * QBAR * (PW / QBAR)) / (s.expected + k * QBAR),
    }


def pair(
    rides: Iterable[tuple[Race, int]],
    day: date,
    half_life: float,
    k: float,
    jockey: Mapping[str, float],
    trainer: Mapping[str, float],
) -> dict:
    """The jockey-trainer pair: shrunk toward the product of the separate shrunk rates (on the
    odds scale, relative to the population) and of the separate A/Es (over the population's)."""
    s = sums(rides, day, half_life)
    m_win = sigmoid(logit(jockey["win"]) + logit(trainer["win"]) - logit(PW))
    m_top3 = sigmoid(logit(jockey["top3"]) + logit(trainer["top3"]) - logit(P3))
    m_ae = jockey["ae"] * trainer["ae"] / (PW / QBAR)
    return {
        "starts": s.starts,
        "win": (s.wins + k * m_win) / (s.starts + k),
        "top3": (s.top3 + k * m_top3) / (s.starts + k),
        "ae": (s.wins + k * QBAR * m_ae) / (s.expected + k * QBAR),
    }
