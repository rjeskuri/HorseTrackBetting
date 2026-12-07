"""Ticket #1236: the concept `connections` (docs/feature-spec.md 2.3) in the feature store.

Contract pinned here (the coder follows it):

Module `features.connections`:
- `NAME = "connections"` and `CONCEPT` (a `registry.Concept`), registered in
  `registry.default_registry()`; history builder `history(year, decision, spine)` and live builder
  `live({"card": <the day's spine rows>}, decision)`, one function as in `form`. It reads the
  frame's `spine`, `runs` and `card` blocks only (the people masters are static current values
  tagged accepted-look-ahead; the codes in `runs` and `card` suffice).
- `SPEC`, plain JSON, frozen under the registry family `FAMILY`: `half_life_days` and
  `prior_starts` (one positive number each for the concept, spec 1.5), `grid`
  (`{"half_life_days": [...], "prior_starts": [...]}`, the values searched, holding the chosen
  ones) and `tuned_until` (an ISO date, the early-fold cutoff: no result on or after it was read).
  `freeze_spec(registry=None) -> str` freezes it (`registry.freeze_family(FAMILY, SPEC)`; the
  country registry `core.eval.registry.default_registry("japan")` when None) and returns the hash.
- `tune(runs, *, until, grid=None) -> dict`: the half-life and the prior strength chosen from
  `grid` (None: `SPEC["grid"]`) by chronological CV on the rows of `runs` (a frame in the runs
  block's columns, any jurisdiction) whose race_date is before `until`, and on nothing else;
  returns `{"half_life_days": h, "prior_starts": k}`.
- `PRICE_BANDS`: band name -> (lo, hi), a half-open range [lo, hi) of final win odds, with at least
  "fav" and "long", fav wholly below long.

Definitions (every expected value below is worked out from them by hand):
- A ride is a non-scratched `runs` row known at the decision time d (its `avail_utc`, 00:00 JST of
  the day after its race_date, at or before d), holdout days dropped in the scan: no ride of the
  race day ever counts, so a value is the same at T-3 and T-10 unless the card is stamped between
  them. won = finish_pos 1, top3 = finish_pos <= 3, q = (1/O) / sum_j (1/O_j) over the race's
  starters (spec 1.3, O the final win odds). A ride weighs
  w = 0.5 ** ((race day - ride day) in days / SPEC["half_life_days"]).
- A cell (a person's rides of one kind) has `<cell>_starts` = sum w, its exposure in decayed starts
  (0.0, not missing, when the person is known and has no ride in it), and, with
  k = SPEC["prior_starts"] and the cell's population means p (win), p3 (top 3) and qbar (q),
  pooled over every known start in the cell (all persons):
      win  = (sum w won + k p) / (starts + k)
      top3 = (sum w top3 + k p3) / (starts + k)
      ae   = (sum w won + k p) / (sum w q + k qbar)
  (the A/E against the final price: the shrunk win rate over the shrunk market-expected rate, so it
  shrinks toward the population's p / qbar with the same k). A cell without a ride has win, top3
  and ae missing, `history_absent`. Every race of the fixtures has five starters, one winner and
  odds for all, so for the overall, surface x distance and venue cells (whole races) p = 1/5,
  p3 = 3/5 and qbar = 1/5 whatever the decay or the jurisdictions pooled; for a runner-level cell
  (situations, price bands, run numbers) the tests pin the formula with the population means left
  open, a jockey's and a trainer's cell of the same kind sharing them.
- The race-day jockey and trainer are the card's `jockey_code` / `trainer_code`, counted only where
  `has_card` is 1 and `card_avail_utc` is at or before d, never the race's own `runs` row (its
  final code). A missing code: every feature of that person (and of the pair) missing,
  `not_published`, starts included; a card stamped after d: `not_yet_available`.
- Cells of `jockey` and `trainer` (<who>): `<who>_*` every ride; `<who>_surface_distance_*` the
  rides on the race's surface and SMILE band (form.SMILE_BOUNDS) and `<who>_venue_*` the rides at
  the race's venue (the card's surface and distance, the spine's venue); `<who>_debut_*` rides on
  a horse's first run in any jurisdiction (spec 1.5), `<who>_layoff_*` first up after a layoff
  (the horse's previous run, any jurisdiction, at least form.LAYOFF_DAYS earlier),
  `<who>_transfer_*` the first run after a transfer (the previous run's trainer_code differs from
  the ride's), `<who>_class_drop_*` a class drop (the ride's form.CLASS_LEVELS level below the
  previous run's; a class off the ladder is no drop), these four the same for every row of the
  person on a day; `jockey_price_<band>_*` the jockey's rides whose final win odds fall in the
  band, for every band of PRICE_BANDS.
- `jockey_trainer_*`: the rides of the card's jockey with the card's trainer, shrunk toward the
  product of the separate rates on the odds scale relative to the population,
  logit(m) = logit(jockey_win) + logit(trainer_win) - logit(p) (top 3 alike with p3), and for the
  A/E toward m_ae = jockey_ae x trainer_ae / (p / qbar):
      win = (sum w won + k m) / (starts + k),  ae = (sum w won + k qbar m_ae) / (sum w q + k qbar)
- Trainer by run number: `trainer_run_index_*` the trainer's rides at the runner's run index with
  the trainer (1 + the horse's earlier runs with that trainer: 1, 2, 3, then 4 and later pooled);
  `trainer_up_index_*` the trainer's rides at the runner's index in its campaign (1 + form's
  runs_since_layoff at the ride: 1 first up after a layoff, 2, 3, then 4 and later pooled; a ride
  on a debut has none). The runner's own indices come from its known runs and the card's trainer:
  an unset horse_id has both missing `history_absent`; a true debut has run index 1 and its
  campaign index missing `structurally_undefined`.
- Every value is a float; a missing one is NaN with one of its feature's declared reasons.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there), three worlds: `M` (the formulas,
the pair, reasons, availability, parity), `S` (situations and price bands) and `N` (trainer by run
number), plus in-memory runs frames for the tuning.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.registry import FamilyAlreadyFrozen, Registry
from horsetrack.core.eval.registry import default_registry as country_registry

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import connections
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from connections_synth import (
    Ride,
    card_row,
    entry_at,
    pair,
    person,
    race,
    starters,
    sums,
    weight,
)
from feature_store_synth import Starter
from form_synth import Race, jst, runs_frame, write_card, write_runs

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
CONNECTIONS = "connections"
STATS = ("win", "top3", "ae", "starts")
RATES = ("win", "top3", "ae")
SITUATIONS = ("debut", "layoff", "transfer", "class_drop")
SPLITS = ("surface_distance", "venue", *SITUATIONS)
PERSON_CELLS = [
    f"{who}{'_' + s if s else ''}" for who in ("jockey", "trainer") for s in ("", *SPLITS)
]
PRICE_CELLS = [f"jockey_price_{band}" for band in connections.PRICE_BANDS]
JOCKEY_CELLS = [c for c in PERSON_CELLS if c.startswith("jockey")] + PRICE_CELLS
PAIR = "jockey_trainer"
RUN_CELLS = ["trainer_run_index", "trainer_up_index"]
CELLS = [*PERSON_CELLS, *PRICE_CELLS, PAIR, *RUN_CELLS]
REQUIRED = [f"{c}_{s}" for c in CELLS for s in STATS]
UNDEF, ABSENT = Reason.STRUCTURALLY_UNDEFINED.value, Reason.HISTORY_ABSENT.value
NOT_PUB, NOT_YET = Reason.NOT_PUBLISHED.value, Reason.NOT_YET_AVAILABLE.value
UNSET = "0000000000"


def half_life() -> float:
    return float(connections.SPEC["half_life_days"])


def prior() -> float:
    return float(connections.SPEC["prior_starts"])


def all_features() -> list[str]:
    return [f.name for f in connections.CONCEPT.features]


# ---------------------------------------------------------------------------------------------
# World M: the formulas, the pair, reasons, availability and parity
# ---------------------------------------------------------------------------------------------

JA, JB, JC, JF, JE, JN = "05101", "05102", "05103", "05104", "05105", "05199"  # JN: no ride ever
TA, TB, TC, TD = "01201", "01202", "01203", "01204"
H1, H2, H3, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15 = (
    f"20041000{n:02d}" for n in (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
)
SAT, SUN = date(2004, 6, 5), date(2004, 6, 6)
R1 = "jra:2004-06-05:TOK:05"  # C1 turf 1600 (SMILE M), 12:30: T-10 12:20, T-3 12:27
R2 = "jra:2004-06-05:NAK:07"  # C2 dirt 1200 (SMILE S), 13:10: T-10 13:00, T-3 13:07
R4 = "jra:2004-06-06:TOK:03"  # C1 turf 1600, 11:10 (SUN)
LATE_CARD = jst(SAT, "13:04")  # H7's card: after R2's T-10, before its T-3

# five starters each; positions not given are fillers (connections_synth.race)
P1 = race(date(2004, 5, 16), "TOK", 5, "turf", 1600, "C1",
          {1: Ride(H1, JA, TA, 3.0), 2: Ride(None, JB, TB, 4.0), 3: Ride(None, JC, TC, 6.0),
           4: Ride(None, JF, TD, 8.0)}, tag=1)  # fmt: skip
P2 = race(date(2004, 4, 25), "NAK", 6, "dirt", 1200, "C2",
          {1: Ride(None, JB, TB, 2.5), 2: Ride(None, JC, TC, 5.0), 3: Ride(None, JA, TA, 4.0),
           4: Ride(None, JF, TD, 10.0)}, tag=2)  # fmt: skip
P3_RACE = race(date(2004, 2, 1), "TOK", 7, "turf", 2000, "OP",
               {1: Ride(None, JC, TC, 3.5), 2: Ride(None, JB, TA, 6.0), 4: Ride(None, JA, TB, 2.2),
                5: Ride(None, JF, TD, 15.0)}, tag=3)  # fmt: skip
P4 = race(date(2003, 10, 12), "KYO", 8, "turf", 1600, "C1",
          {1: Ride(None, JA, TA, 7.0), 2: Ride(None, JF, TC, 3.0), 3: Ride(None, JB, TB, 4.5),
           4: Ride(None, JC, "01904", 8.0), 5: Ride(None, "05905", TD, 11.0)}, tag=4)  # fmt: skip
P5 = race(date(2004, 5, 30), "TOK", 9, "turf", 1600, "C1",
          {1: Ride(None, JB, TB, 2.0), 2: Ride(None, JC, TC, 4.0), 3: Ride(None, JF, TD, 6.0),
           4: Ride(None, JE, "01904", 9.0), 5: Ride(H7, "05905", "01905", 13.0)}, tag=5,
          scratched=[Ride(None, JA, TA)])  # JA scratched: never a ride  # fmt: skip
N1 = race(date(2004, 5, 20), "44", 3, "dirt", 1400, None, {}, tag=6, jurisdiction="nar")
# the spine races' own runs rows (known from the next day); H8's carries its final jockey JF, the
# card says JC; the unset horse has no runs row (the block drops it)
OWN_R1 = race(SAT, "TOK", 5, "turf", 1600, "C1",
              {1: Ride(H2, JB, TB, 3.0), 2: Ride(H1, JA, TA, 2.0), 3: Ride(H3, JN, TA, 10.0),
               5: Ride(H5, JF, TD, 8.0)}, tag=11, fill=False)  # fmt: skip
OWN_R2 = race(SAT, "NAK", 7, "dirt", 1200, "C2",
              {1: Ride(H8, JF, TC, 4.0), 2: Ride(H7, JB, TA, 3.0), 3: Ride(H6, JA, TB, 2.5),
               4: Ride(H10, JE, TD, 9.0), 5: Ride(H11, "05998", "01998", 12.0)},
              tag=12)  # fmt: skip
OWN_R4 = race(SUN, "TOK", 3, "turf", 1600, "C1",
              {1: Ride(H9, JA, TA, 2.0), 2: Ride(H12, "05901", "01901", 4.0),
               3: Ride(H13, "05902", "01902", 6.0), 4: Ride(H14, "05903", "01903", 8.0),
               5: Ride(H15, "05904", "01904", 10.0)}, tag=13)  # fmt: skip
PAST_M = (P1, P2, P3_RACE, P4, P5, N1)
OWN_M = (OWN_R1, OWN_R2, OWN_R4)

# the card: race_id -> (class, distance, surface, post); runner -> (race, jockey, trainer)
RACE_CARD_M = {
    R1: ("C1", 1600, "turf", "12:30"),
    R2: ("C2", 1200, "dirt", "13:10"),
    R4: ("C1", 1600, "turf", "11:10"),
}
CARD_M = (
    (R1, H1, JA, TA),
    (R1, H2, JB, TB),
    (R1, H3, JN, TA),  # H3 a true debut, JN without a ride
    (R1, UNSET, JC, TC),
    (R1, H5, None, TD),  # no jockey code on the card
    (R2, H6, JA, TB),
    (R2, H7, JB, TA),  # card stamped 13:04 JST; H7 ran once before (P5)
    (R2, H8, JC, TC),  # own runs row: JF
    (R2, H10, JE, TD),  # JE and TD never together
    (R2, H11, "05998", "01998"),
    (R4, H9, JA, TA),
    (R4, H12, "05901", "01901"),
    (R4, H13, "05902", "01902"),
    (R4, H14, "05903", "01903"),
    (R4, H15, "05904", "01904"),
)

# each person's rides before SAT as (race, finishing position), from the races above
RIDES_M = {
    JA: ((P1, 1), (P2, 3), (P3_RACE, 4), (P4, 1)),
    JB: ((P1, 2), (P2, 1), (P3_RACE, 2), (P4, 3), (P5, 1)),
    JC: ((P1, 3), (P2, 2), (P3_RACE, 1), (P4, 4), (P5, 2)),
    JF: ((P1, 4), (P2, 4), (P3_RACE, 5), (P4, 2), (P5, 3)),
    JE: ((P5, 4),),
    TA: ((P1, 1), (P2, 3), (P3_RACE, 2), (P4, 1)),
    TB: ((P1, 2), (P2, 1), (P3_RACE, 4), (P4, 3), (P5, 1)),
    TC: ((P1, 3), (P2, 2), (P3_RACE, 1), (P4, 2), (P5, 2)),
    TD: ((P1, 4), (P2, 4), (P3_RACE, 5), (P4, 5), (P5, 3)),
}
JOINT_M = {
    (JA, TA): ((P1, 1), (P2, 3), (P4, 1)),
    (JB, TB): ((P1, 2), (P2, 1), (P4, 3), (P5, 1)),
    (JA, TB): ((P3_RACE, 4),),
    (JC, TC): ((P1, 3), (P2, 2), (P3_RACE, 1), (P5, 2)),
}


def card_rows(card: Iterable[tuple], race_card: dict, late: dict | None = None) -> list[dict]:
    late = late or {}
    out = []
    for race_id, horse, jockey, trainer in card:
        cls, distance, surface, post = race_card[race_id]
        out.append(
            card_row(
                race_id, horse, race_class=cls, distance=distance, surface=surface, post=post,
                jockey=jockey, trainer=trainer, avail=late.get(horse),
            )
        )  # fmt: skip
    return out


def spine_rows(card: Iterable[tuple], race_card: dict) -> list[Starter]:
    seen: dict[str, int] = {}
    out = []
    for race_id, horse, _, _ in card:
        seen[race_id] = seen.get(race_id, 0) + 1
        out.append(Starter(race_id, horse, seen[race_id], race_card[race_id][3]))
    return out


def write_world(data: Path, races: Iterable[Race], card: tuple, race_card: dict, late=None) -> None:
    syn.write_spine(data, 2004, spine_rows(card, race_card))
    write_runs(data, list(races))
    write_card(data, card_rows(card, race_card, late))


def write_m(data: Path, races: Iterable[Race] | None = None) -> None:
    races = [*PAST_M, *OWN_M] if races is None else races
    write_world(data, races, CARD_M, RACE_CARD_M, {H7: LATE_CARD})


# ---------------------------------------------------------------------------------------------
# World S: situations and price bands
# ---------------------------------------------------------------------------------------------


def _inside(lo: float, hi: float) -> float:
    lo = max(lo, 1.1)
    return (lo + hi) / 2 if math.isfinite(hi) else lo + 5.0


FAV = _inside(*connections.PRICE_BANDS["fav"])
LONG = _inside(*connections.PRICE_BANDS["long"])
_GAP = (connections.PRICE_BANDS["fav"][1], connections.PRICE_BANDS["long"][0])
MID = math.sqrt(_GAP[0] * _GAP[1]) if _GAP[0] < _GAP[1] else _GAP[0]


def bands_of(odds: float) -> set[str]:
    return {b for b, (lo, hi) in connections.PRICE_BANDS.items() if lo <= odds < hi}


JS1, TS1, TS2, TS3 = "05301", "01301", "01302", "01303"
HA, HB, HC, HD, HE, HF, HS1 = (f"20042000{n:02d}" for n in (1, 2, 3, 4, 5, 6, 11))
RS = "jra:2004-06-05:TOK:05"  # C1 turf 1600 (SMILE M), 12:30

S1 = race(date(2004, 5, 16), "TOK", 6, "turf", 1600, "C1", {1: Ride(HA, JS1, TS1, FAV)}, tag=101)
# HB: a NAR run 28 days before its first JRA run (a transfer, not a debut, not a layoff)
B0 = race(date(2004, 3, 28), "44", 5, "dirt", 1400, None, {2: Ride(HB, "31001", "32001")},
          tag=102, jurisdiction="nar")  # fmt: skip
S2 = race(date(2004, 4, 25), "NAK", 6, "turf", 1600, "C1", {3: Ride(HB, JS1, TS1, LONG)}, tag=103)
# HC: debut with TS1, then 238 days off (a layoff, same trainer, a class rise)
C0 = race(date(2003, 7, 20), "NII", 6, "turf", 1800, "DEBUT", {4: Ride(HC, "05950", TS1)}, tag=104)
S3 = race(date(2004, 3, 14), "TOK", 6, "dirt", 1200, "C1", {2: Ride(HC, JS1, TS1, MID)}, tag=105)
# HD: debut at C3 with TS1, 28 days later at C1 (a class drop)
D0 = race(date(2004, 1, 25), "HSN", 6, "dirt", 1800, "C3", {1: Ride(HD, "05951", TS1)}, tag=106)
S4 = race(date(2004, 2, 22), "TOK", 6, "turf", 2000, "C1", {5: Ride(HD, JS1, TS1, LONG)}, tag=107)
# HE: a JRA run 255 days before, a NAR run 28 days before (no layoff: any jurisdiction), then TS2
E0 = race(date(2003, 5, 1), "HSN", 6, "turf", 1200, "C1", {2: Ride(HE, "05952", TS3)}, tag=108)
E1 = race(date(2003, 12, 14), "44", 5, "dirt", 1400, None, {1: Ride(HE, "31002", "32002")},
          tag=109, jurisdiction="nar")  # fmt: skip
S5 = race(date(2004, 1, 11), "KYO", 6, "turf", 1600, "C1", {1: Ride(HE, JS1, TS2, FAV)}, tag=110)
# HF: debut with TS1, 28 days later a class rise
F0 = race(date(2003, 10, 5), "NAK", 6, "turf", 2400, "DEBUT", {3: Ride(HF, "05953", TS1)}, tag=111)
S6 = race(date(2003, 11, 2), "TOK", 6, "turf", 1600, "C2", {2: Ride(HF, JS1, TS1, MID)}, tag=112)
PAST_S = (S1, B0, S2, C0, S3, D0, S4, E0, E1, S5, F0, S6)
RACE_CARD_S = {RS: ("C1", 1600, "turf", "12:30")}
CARD_S = (
    (RS, HS1, JS1, TS1),
    *((RS, f"20042000{n:02d}", f"0596{n - 12}", f"0196{n - 12}") for n in (12, 13, 14, 15)),
)
JS1_RIDES = {
    "s1": (S1, 1),
    "s2": (S2, 3),
    "s3": (S3, 2),
    "s4": (S4, 5),
    "s5": (S5, 1),
    "s6": (S6, 2),
}
TS1_RIDES = {
    "c0": (C0, 4), "f0": (F0, 3), "d0": (D0, 1), "s1": (S1, 1), "s2": (S2, 3), "s3": (S3, 2),
    "s4": (S4, 5), "s6": (S6, 2),
}  # fmt: skip
# each cell's rides, by hand (the race's cells: turf, SMILE M, TOK)
JS1_CELLS = {
    "": ("s1", "s2", "s3", "s4", "s5", "s6"),
    "surface_distance": ("s1", "s2", "s5", "s6"),
    "venue": ("s1", "s3", "s4", "s6"),
    "debut": ("s1",),  # s2's horse ran in NAR first: not a debut (spec 1.5)
    "layoff": ("s3",),  # s5's horse ran in NAR 28 days before: no layoff
    "transfer": ("s2", "s5"),
    "class_drop": ("s4",),  # s6 a class rise, s3 from DEBUT; s2 and s5 after a NAR run
}
TS1_CELLS = {
    "": ("c0", "f0", "d0", "s1", "s2", "s3", "s4", "s6"),
    "surface_distance": ("c0", "s1", "s2", "s6"),  # NII turf 1800 is turf M too
    "venue": ("s1", "s3", "s4", "s6"),
    "debut": ("c0", "f0", "d0", "s1"),
    "layoff": ("s3",),
    "transfer": ("s2",),  # s5 is TS2's
    "class_drop": ("s4",),
}


def write_s(data: Path) -> None:
    write_world(data, PAST_S, CARD_S, RACE_CARD_S)


# ---------------------------------------------------------------------------------------------
# World N: trainer by run number
# ---------------------------------------------------------------------------------------------

TN1, TN2 = "01401", "01402"
HP, HQ, HN1, HN2, HN3, HN5 = (f"20043000{n:02d}" for n in (1, 2, 11, 12, 13, 15))
RN = "jra:2004-06-05:HSN:11"  # C1 turf 1600, 15:00
# HP with TN1: three runs, a 210-day layoff, two more
NP1 = race(date(2003, 6, 1), "TOK", 2, "turf", 1600, "DEBUT", {2: Ride(HP, "05401", TN1)}, tag=201)
NP2 = race(date(2003, 7, 6), "TOK", 3, "turf", 1600, "MAIDEN", {1: Ride(HP, "05401", TN1)}, tag=202)
NP3 = race(date(2003, 8, 10), "NII", 3, "turf", 1600, "C1", {4: Ride(HP, "05401", TN1)}, tag=203)
NP4 = race(date(2004, 3, 7), "NAK", 4, "turf", 1600, "C1", {1: Ride(HP, "05401", TN1)}, tag=204)
NP5 = race(date(2004, 4, 4), "NAK", 5, "turf", 1600, "C2", {3: Ride(HP, "05401", TN1)}, tag=205)
# HQ: a debut with TN2, 217 days off, then two runs with TN1
NQ1 = race(date(2003, 9, 14), "NAK", 2, "turf", 1600, "DEBUT", {5: Ride(HQ, "05402", TN2)}, tag=206)
NQ2 = race(date(2004, 4, 18), "HSN", 2, "turf", 1600, "MAIDEN", {2: Ride(HQ, "05402", TN1)},
           tag=207)  # fmt: skip
NQ3 = race(date(2004, 5, 16), "TOK", 4, "turf", 1600, "MAIDEN", {1: Ride(HQ, "05402", TN1)},
           tag=208)  # fmt: skip
# HN1's debut with TN1 27 days before RN; HN2's one run with TN2, 251 days before RN
NN1 = race(date(2004, 5, 9), "KYO", 2, "turf", 1600, "DEBUT", {3: Ride(HN1, "05403", TN1)}, tag=209)
NN2 = race(date(2003, 9, 28), "HSN", 3, "turf", 1600, "DEBUT", {2: Ride(HN2, "05404", TN2)},
           tag=210)  # fmt: skip
# HN5 with TN1: two runs, a 343-day layoff, two more (RN is its fifth run with TN1, third up)
NR1 = race(date(2003, 4, 6), "HSN", 2, "turf", 1600, "DEBUT", {1: Ride(HN5, "05405", TN1)}, tag=211)
NR2 = race(date(2003, 5, 4), "KYO", 3, "turf", 1600, "MAIDEN", {2: Ride(HN5, "05405", TN1)},
           tag=212)  # fmt: skip
NR3 = race(date(2004, 4, 11), "KYO", 4, "turf", 1600, "C1", {5: Ride(HN5, "05405", TN1)}, tag=213)
NR4 = race(date(2004, 5, 9), "KYO", 5, "turf", 1600, "C1", {1: Ride(HN5, "05405", TN1)}, tag=214)
PAST_N = (NP1, NP2, NP3, NP4, NP5, NQ1, NQ2, NQ3, NN1, NN2, NR1, NR2, NR3, NR4)
RACE_CARD_N = {RN: ("C1", 1600, "turf", "15:00")}
CARD_N = (
    (RN, HN1, "05411", TN1),  # run index 2 with TN1, second up (never laid off)
    (RN, HN2, "05412", TN1),  # run index 1 (from TN2), first up after a layoff
    (RN, HN3, "05413", TN1),  # a true debut: run index 1, no campaign index
    (RN, UNSET, "05414", TN1),  # unset horse_id: neither index known
    (RN, HN5, "05415", TN1),  # run index 5 (4 and later), third up
)
# TN1's rides as (race, position) with (run index with TN1, campaign index or None), by hand
TN1_RIDES = {
    "p1": ((NP1, 2), 1, None), "p2": ((NP2, 1), 2, 2), "p3": ((NP3, 4), 3, 3),
    "p4": ((NP4, 1), 4, 1), "p5": ((NP5, 3), 5, 2),
    "q2": ((NQ2, 2), 1, 1), "q3": ((NQ3, 1), 2, 2),
    "n1": ((NN1, 3), 1, None),
    "r1": ((NR1, 1), 1, None), "r2": ((NR2, 2), 2, 2), "r3": ((NR3, 5), 3, 1),
    "r4": ((NR4, 1), 4, 2),
}  # fmt: skip


def write_n(data: Path) -> None:
    write_world(data, PAST_N, CARD_N, RACE_CARD_N)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def store(data: Path, decision: str = "T-3") -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, CONNECTIONS, decision, 2004))


def card_of(data: Path, day: date) -> pd.DataFrame:
    table = pq.read_table(syn.frame_path(data, "runners", "spine", f"{day.year}.parquet"))
    return table.filter(pc.equal(table["race_date"], day)).to_pandas()


def assert_cell(row: dict, cell: str, expected: dict, where: object) -> None:
    """Each stat of `cell` present (no reason) and equal to `expected[stat]`."""
    for stat, want in expected.items():
        name = f"{cell}_{stat}"
        value, reason = row[name], row[name + "__reason"]
        assert not syn.isnull(value), (where, name, reason)
        assert float(value) == pytest.approx(want, abs=1e-9), (where, name, value, want)
        assert syn.isnull(reason), (where, name, reason)


def assert_missing(row: dict, cell: str, reason: str, where: object, *, starts: object) -> None:
    """The rates of `cell` missing with `reason`; its starts `starts` (a float, or "missing" with
    the same reason)."""
    for stat in RATES:
        name = f"{cell}_{stat}"
        assert syn.isnull(row[name]), (where, name, row[name])
        assert row[name + "__reason"] == reason, (where, name, row[name + "__reason"], reason)
    name = f"{cell}_starts"
    if starts == "missing":
        assert syn.isnull(row[name]), (where, name, row[name])
        assert row[name + "__reason"] == reason, (where, name, row[name + "__reason"], reason)
    else:
        assert row[name] == pytest.approx(starts, abs=1e-12), (where, name, row[name])
        assert syn.isnull(row[name + "__reason"]), (where, name, row[name + "__reason"])


def same(a: object, b: object) -> bool:
    return (syn.isnull(a) and syn.isnull(b)) or a == b


def differing(left: dict, right: dict, keys: Iterable, names: Iterable[str]) -> list:
    out = []
    for k in keys:
        for name in names:
            for column in (name, name + "__reason"):
                if not same(left[k][column], right[k][column]):
                    out.append((k, column))
    return out


def m_person(who: str, day: date = SAT, rides: Iterable | None = None) -> dict:
    return person(RIDES_M[who] if rides is None else rides, day, half_life(), prior())


def m_pair(jockey: str, trainer: str) -> dict:
    return pair(
        JOINT_M[(jockey, trainer)], SAT, half_life(), prior(), m_person(jockey), m_person(trainer)
    )


def implied_mean(value: float, total: float, starts: float) -> float:
    """The population mean p a shrunk rate implies: value = (total + k p) / (starts + k)."""
    k = prior()
    return ((starts + k) * value - total) / k


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    data: Path


def _built(tmp_path_factory: pytest.TempPathFactory, name: str, write, decisions) -> Iterable:
    root = (tmp_path_factory.mktemp(name) / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write(root)
        for decision in decisions:
            build_concept(CONNECTIONS, decision, 2004)
        yield Built(root)


@pytest.fixture(scope="module")
def world_m(tmp_path_factory: pytest.TempPathFactory) -> Iterable[Built]:
    """World M written once and `connections` built for 2004 at T-3 and T-10."""
    yield from _built(tmp_path_factory, "conn-m", write_m, DECISIONS)


@pytest.fixture(scope="module")
def world_s(tmp_path_factory: pytest.TempPathFactory) -> Iterable[Built]:
    yield from _built(tmp_path_factory, "conn-s", write_s, ("T-3",))


@pytest.fixture(scope="module")
def world_n(tmp_path_factory: pytest.TempPathFactory) -> Iterable[Built]:
    yield from _built(tmp_path_factory, "conn-n", write_n, ("T-3",))


@pytest.fixture
def data_m(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of world M for a test that changes it."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_m(root)
    return root


# ---------------------------------------------------------------------------------------------
# The registry and the builder's shape
# ---------------------------------------------------------------------------------------------


def test_connections_is_registered_with_every_feature_declared() -> None:
    reg = default_registry()
    assert {"debut", "form", CONNECTIONS} <= set(reg.concepts())
    assert connections.NAME == CONNECTIONS and reg.concept(CONNECTIONS) is connections.CONCEPT
    assert callable(connections.CONCEPT.history) and callable(connections.CONCEPT.live)
    declared = {f.name: f for f in connections.CONCEPT.features}
    missing = [n for n in REQUIRED if n not in declared]
    assert not missing, missing
    for name in REQUIRED:
        f = declared[name]
        assert {Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE} <= f.reasons, name
        assert any("runs" in i for i in f.inputs) and any("card" in i for i in f.inputs), name
        if not name.endswith("_starts"):
            assert Reason.HISTORY_ABSENT in f.reasons, name
    for stat in STATS:
        assert Reason.HISTORY_ABSENT in declared[f"trainer_run_index_{stat}"].reasons
        up = declared[f"trainer_up_index_{stat}"].reasons
        assert {Reason.HISTORY_ABSENT, Reason.STRUCTURALLY_UNDEFINED} <= up, stat
    bands = connections.PRICE_BANDS
    assert {"fav", "long"} <= set(bands)
    assert bands["fav"][0] < bands["fav"][1] <= bands["long"][0] < bands["long"][1]
    # the fixtures' odds sit where the expectations below assume
    assert bands_of(FAV) == {"fav"} and bands_of(LONG) == {"long"}
    assert not ({"fav", "long"} & bands_of(MID)) or _GAP[0] == _GAP[1]


def test_the_history_builder_returns_one_row_per_spine_row(world_m: Built) -> None:
    spine = pq.read_table(syn.frame_path(world_m.data, "runners", "spine", "2004.parquet"))
    out = connections.CONCEPT.history(2004, "T-3", spine.to_pandas())
    wanted = {"race_id", "horse_id", *(c for n in all_features() for c in (n, n + "__reason"))}
    assert set(out.columns) == wanted, sorted(set(out.columns) ^ wanted)
    got = sorted(zip(out["race_id"].astype(str), out["horse_id"].astype(str), strict=True))
    assert got == sorted(
        zip(spine["race_id"].to_pylist(), spine["horse_id"].to_pylist(), strict=True)
    )
    schema = pq.read_schema(syn.store_path(world_m.data, CONNECTIONS, "T-3", 2004))
    for name in all_features():
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)


# ---------------------------------------------------------------------------------------------
# Decay, shrinkage and A/E: the overall cells and the pair, by hand (world M)
# ---------------------------------------------------------------------------------------------


def test_person_rates_are_decayed_and_shrunk_toward_the_population(world_m: Built) -> None:
    # the fixture's rides are those the expectations list (a scratched ride is not one)
    for who, rides in RIDES_M.items():
        field = "jockey" if who.startswith("05") else "trainer"
        assert all(getattr(entry_at(r, pos), field) == who for r, pos in rides), who
    assert any(e.scratched and e.jockey == JA for e in P5.entries)
    assert 0 < half_life() < math.inf and 0 < prior() < math.inf
    for decision in DECISIONS:
        rows = store(world_m.data, decision)
        for key, jockey, trainer in (
            ((R1, H1), JA, TA), ((R1, H2), JB, TB), ((R2, H6), JA, TB), ((R1, UNSET), JC, TC),
            ((R2, H10), JE, TD), ((R2, H8), JC, TC),
        ):  # fmt: skip
            assert_cell(rows[key], "jockey", m_person(jockey), (decision, key, jockey))
            assert_cell(rows[key], "trainer", m_person(trainer), (decision, key, trainer))
        assert_cell(rows[(R1, H5)], "trainer", m_person(TD), (decision, "H5"))
    # the weights are 0.5 ** (days / half-life): JA's four rides are 20, 41, 125 and 237 days old
    starts = sum(weight(days, half_life()) for days in (20, 41, 125, 237))
    assert store(world_m.data)[(R1, H1)]["jockey_starts"] == pytest.approx(starts, abs=1e-12)


def test_the_pair_is_shrunk_toward_the_product_of_the_separate_rates(world_m: Built) -> None:
    rows = store(world_m.data)
    for key, jockey, trainer in (
        ((R1, H1), JA, TA), ((R1, H2), JB, TB), ((R2, H6), JA, TB), ((R1, UNSET), JC, TC),
    ):  # fmt: skip
        assert_cell(rows[key], PAIR, m_pair(jockey, trainer), (key, jockey, trainer))
    # JE and TD have rides but never together: no joint ride, the pair missing with starts 0
    assert_cell(rows[(R2, H10)], "jockey", {"starts": m_person(JE)["starts"]}, "JE")
    assert_missing(rows[(R2, H10)], PAIR, ABSENT, "JE-TD", starts=0.0)


def test_people_without_rides_or_codes_keep_their_reasons(world_m: Built) -> None:
    """A person the card names but who has no known ride has starts 0.0 (a value: the observed
    exposure) and every rate missing `history_absent`, in every cell; a person the card does not
    name has every feature missing `not_published`, starts included."""
    for decision in DECISIONS:
        rows = store(world_m.data, decision)
        h3, h1 = rows[(R1, H3)], rows[(R1, H1)]
        for cell in JOCKEY_CELLS:  # JN has never ridden
            assert_missing(h3, cell, ABSENT, (decision, "JN"), starts=0.0)
        assert_missing(h3, PAIR, ABSENT, (decision, "JN-TA"), starts=0.0)
        for name in all_features():  # H3's trainer TA is H1's: the same trainer features
            if name.startswith("trainer_") and not name.startswith(("trainer_run", "trainer_up")):
                assert same(h3[name], h1[name]) and same(
                    h3[name + "__reason"], h1[name + "__reason"]
                )
        h5 = rows[(R1, H5)]  # no jockey code on the card
        for cell in [*JOCKEY_CELLS, PAIR]:
            assert_missing(h5, cell, NOT_PUB, (decision, "H5"), starts="missing")
        # a true debut has run index 1 and no campaign index; an unset horse has neither index,
        # though its jockey and trainer are known
        assert_missing(h3, "trainer_up_index", UNDEF, (decision, "H3"), starts="missing")
        assert_cell(h3, "trainer_run_index", {"starts": m_person(TA)["starts"]}, (decision, "H3"))
        unset = rows[(R1, UNSET)]
        for cell in RUN_CELLS:
            assert_missing(unset, cell, ABSENT, (decision, "unset"), starts="missing")
        assert_cell(unset, "jockey", m_person(JC), (decision, "unset"))


def test_the_surface_distance_and_venue_cells_follow_the_race(world_m: Built) -> None:
    rows = store(world_m.data)
    h, k = half_life(), prior()
    # R1: TOK turf 1600 (M); R2: NAK dirt 1200 (S); JA's scratched TOK turf 1600 ride never counts
    expected = {
        ((R1, H1), "jockey_surface_distance"): ((P1, 1), (P4, 1)),
        ((R1, H1), "jockey_venue"): ((P1, 1), (P3_RACE, 4)),
        ((R2, H6), "jockey_surface_distance"): ((P2, 3),),
        ((R2, H6), "jockey_venue"): ((P2, 3),),
        ((R1, H1), "trainer_surface_distance"): ((P1, 1), (P4, 1)),
        ((R1, H1), "trainer_venue"): ((P1, 1), (P3_RACE, 2)),
        ((R2, H6), "trainer_surface_distance"): ((P2, 1),),
        ((R2, H6), "trainer_venue"): ((P2, 1),),
        ((R1, H2), "jockey_surface_distance"): ((P1, 2), (P4, 3), (P5, 1)),
        ((R1, H2), "jockey_venue"): ((P1, 2), (P3_RACE, 2), (P5, 1)),
    }
    for (key, cell), rides in expected.items():
        assert_cell(rows[key], cell, person(rides, SAT, h, k), (key, cell))


# ---------------------------------------------------------------------------------------------
# Availability: the race day, the card, holdout days (world M)
# ---------------------------------------------------------------------------------------------


def test_a_ride_of_the_race_day_never_counts(world_m: Built) -> None:
    rows = store(world_m.data)
    # JA rode R1 (12:30) before R2 (13:10): every cell that does not follow the race is the same
    fixed = [
        f"{c}_{s}" for c in JOCKEY_CELLS if not c.endswith(("surface_distance", "venue"))
        for s in STATS
    ]  # fmt: skip
    for name in fixed:
        for column in (name, name + "__reason"):
            assert same(rows[(R1, H1)][column], rows[(R2, H6)][column]), column
    # SAT's rides count from 00:00 JST of SUN: JA's SUN exposure holds his R1 and R2 rides
    sun = [*RIDES_M[JA], (OWN_R1, 2), (OWN_R2, 3)]
    assert entry_at(OWN_R1, 2).jockey == JA and entry_at(OWN_R2, 3).jockey == JA
    want = sums(sun, SUN, half_life()).starts
    assert rows[(R4, H9)]["jockey_starts"] == pytest.approx(want, abs=1e-12)


def test_the_card_jockey_is_used_never_the_races_own_runs_row(world_m: Built) -> None:
    rows = store(world_m.data)
    h8 = rows[(R2, H8)]  # card: JC; its own runs row (the final code): JF
    assert entry_at(OWN_R2, 1).horse_id == H8 and entry_at(OWN_R2, 1).jockey == JF
    assert_cell(h8, "jockey", m_person(JC), "H8")
    assert h8["jockey_win"] != pytest.approx(m_person(JF)["win"], abs=1e-6)
    assert_cell(h8, PAIR, m_pair(JC, TC), "H8 pair")


def test_values_are_the_same_at_t3_and_t10_but_for_a_card_stamped_between(world_m: Built) -> None:
    late, early = store(world_m.data, "T-3"), store(world_m.data, "T-10")
    keys = {(r, h) for r, h, _, _ in CARD_M}
    assert set(late) == set(early) == keys
    others = sorted(keys - {(R2, H7)})
    assert differing(late, early, others, all_features()) == []
    # H7's card (13:04 JST) is after R2's T-10 (13:00) and before its T-3 (13:07)
    assert_cell(late[(R2, H7)], "jockey", m_person(JB), "H7 T-3")
    assert_cell(late[(R2, H7)], "trainer", m_person(TA), "H7 T-3")
    for name in all_features():
        assert syn.isnull(early[(R2, H7)][name]), name
        assert early[(R2, H7)][name + "__reason"] == NOT_YET, name


def altered(r: Race) -> Race:
    """`r` with its finish order reversed and every price doubled."""
    run = starters(r)
    times = [e.time for e in run]
    flipped = tuple(
        replace(e, time=times[i], odds=None if e.odds is None else 2 * e.odds)
        for i, e in enumerate(reversed(run))
    )
    return replace(r, entries=flipped + tuple(e for e in r.entries if e.scratched))


def test_no_result_on_or_after_the_decision_day_is_used(data_m: Path) -> None:
    build_concept(CONNECTIONS, "T-3", 2004)
    before = store(data_m)
    # every result on SAT or later changes, and JA wins an extra race on SAT morning
    extra = race(SAT, "NAK", 1, "turf", 1600, "C1", {1: Ride(None, JA, TA, 5.0)}, tag=14)
    races = [*PAST_M, *(altered(r) for r in OWN_M), extra]
    write_runs(data_m, races)
    build_concept(CONNECTIONS, "T-3", 2004)
    after = store(data_m)
    sat = [k for k in before if syn.day_of_key(k) == SAT]
    assert differing(before, after, sat, all_features()) == []
    # the next day sees them: JA's and TA's SUN exposure gains the extra ride, one day old
    for name in ("jockey_starts", "trainer_starts"):
        gain = after[(R4, H9)][name] - before[(R4, H9)][name]
        assert gain == pytest.approx(weight(1, half_life()), abs=1e-12), name


def test_holdout_days_runs_are_never_read(data_m: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    syn.stand_in(monkeypatch, {P2.day})  # JA's and TA's third-place ride at NAK is on a held day
    build_concept(CONNECTIONS, "T-3", 2004)
    row = store(data_m)[(R1, H1)]
    assert_cell(row, "jockey", m_person(JA, rides=[r for r in RIDES_M[JA] if r[0] is not P2]), "JA")
    assert_cell(
        row, "trainer", m_person(TA, rides=[r for r in RIDES_M[TA] if r[0] is not P2]), "TA"
    )

    syn.stand_in(monkeypatch, {SAT})  # SAT's rows are never built, its rides never read
    build_concept(CONNECTIONS, "T-3", 2004)
    rows = store(data_m)
    assert {syn.day_of_key(k) for k in rows} == {SUN}
    assert_cell(rows[(R4, H9)], "jockey", m_person(JA, day=SUN), "JA at SUN, SAT held")


# ---------------------------------------------------------------------------------------------
# The live builder
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("day", "decision"), [(SAT, "T-3"), (SAT, "T-10"), (SUN, "T-3")])
def test_the_live_builder_agrees_with_history(world_m: Built, day: date, decision: str) -> None:
    report = parity(CONNECTIONS, day, {"card": card_of(world_m.data, day)}, decision=decision)
    assert report.status == "parity", report


# ---------------------------------------------------------------------------------------------
# Situations and price bands (world S)
# ---------------------------------------------------------------------------------------------


def _rides(table: dict, names: Iterable[str]) -> list:
    return [table[n] for n in names]


def test_situation_cells_hold_the_rides_of_each_situation(world_s: Built) -> None:
    row = store(world_s.data)[(RS, HS1)]
    h, k = half_life(), prior()
    for who, rides, cells in (("jockey", JS1_RIDES, JS1_CELLS), ("trainer", TS1_RIDES, TS1_CELLS)):
        for split, names in cells.items():
            cell = f"{who}_{split}" if split else who
            s = sums(_rides(rides, names), SAT, h)
            assert row[f"{cell}_starts"] == pytest.approx(s.starts, abs=1e-12), cell
            assert syn.isnull(row[f"{cell}_starts__reason"]), cell
        # the whole-race cells: population means 1/5, 3/5 and q 1/5
        for split in ("", "surface_distance", "venue"):
            cell = f"{who}_{split}" if split else who
            assert_cell(row, cell, person(_rides(rides, cells[split]), SAT, h, k), cell)


def test_situation_rates_shrink_toward_one_population_for_jockey_and_trainer(
    world_s: Built,
) -> None:
    """For a runner-level cell the population means are the coder's (pooled over the cell's
    starts), but the formula holds with means inside [0, 1] and q's mean positive, and the jockey's
    and the trainer's cell of one kind, at one race, share them."""
    row = store(world_s.data)[(RS, HS1)]
    h, k = half_life(), prior()
    for split in SITUATIONS:
        implied = {}
        for who, rides, cells in (
            ("jockey", JS1_RIDES, JS1_CELLS),
            ("trainer", TS1_RIDES, TS1_CELLS),
        ):
            s = sums(_rides(rides, cells[split]), SAT, h)
            cell = f"{who}_{split}"
            p = implied_mean(row[f"{cell}_win"], s.wins, s.starts)
            p3 = implied_mean(row[f"{cell}_top3"], s.top3, s.starts)
            assert -1e-9 <= p <= 1 + 1e-9 and -1e-9 <= p3 <= 1 + 1e-9, (cell, p, p3)
            ae = row[f"{cell}_ae"]
            if ae > 1e-12:  # ae = (wins + k p) / (expected + k qbar)
                qbar = ((s.wins + k * p) / ae - s.expected) / k
                assert 0 < qbar <= 1 + 1e-9, (cell, qbar)
            else:  # no win in the cell nor in its population
                assert s.wins + k * p == pytest.approx(0.0, abs=1e-9), (cell, ae, p)
                qbar = None
            implied[who] = (p, p3, qbar)
        (pj, p3j, qj), (pt, p3t, qt) = implied["jockey"], implied["trainer"]
        assert (pj, p3j) == pytest.approx((pt, p3t), abs=1e-9), (split, implied)
        assert (qj is None) == (qt is None), (split, implied)
        if qj is not None:
            assert qj == pytest.approx(qt, abs=1e-9), (split, implied)


def test_price_band_cells_hold_the_jockeys_rides_in_each_band(world_s: Built) -> None:
    row = store(world_s.data)[(RS, HS1)]
    h = half_life()
    for band in connections.PRICE_BANDS:
        rides = [
            (r, pos) for r, pos in JS1_RIDES.values() if band in bands_of(entry_at(r, pos).odds)
        ]
        s = sums(rides, SAT, h)
        cell = f"jockey_price_{band}"
        assert row[f"{cell}_starts"] == pytest.approx(s.starts, abs=1e-12), band
        if rides:
            p = implied_mean(row[f"{cell}_win"], s.wins, s.starts)
            assert -1e-9 <= p <= 1 + 1e-9, (band, p)
        else:
            assert_missing(row, cell, ABSENT, band, starts=0.0)
    # by hand: s1 and s5 at favourite odds (both won), s2 and s4 at longshot odds
    fav = sums([JS1_RIDES["s1"], JS1_RIDES["s5"]], SAT, h)
    assert row["jockey_price_fav_starts"] == pytest.approx(fav.starts, abs=1e-12)
    long = sums([JS1_RIDES["s2"], JS1_RIDES["s4"]], SAT, h)
    assert row["jockey_price_long_starts"] == pytest.approx(long.starts, abs=1e-12)
    assert row["jockey_price_fav_win"] > row["jockey_price_long_win"]


# ---------------------------------------------------------------------------------------------
# Trainer by run number (world N)
# ---------------------------------------------------------------------------------------------


def _tn1(index: int | None = None, campaign: int | None = None) -> list:
    """TN1's rides at a run index (4: 4 and later) or a campaign index (4: 4 and later)."""
    out = []
    for ride, run_index, camp in TN1_RIDES.values():
        if index is not None and min(run_index, 4) == index:
            out.append(ride)
        if campaign is not None and camp is not None and min(camp, 4) == campaign:
            out.append(ride)
    return out


def test_trainer_by_run_number_follows_the_runners_indices(world_n: Built) -> None:
    rows = store(world_n.data)
    h = half_life()
    expected = {  # runner -> (run index, campaign index); by hand from the races above
        HN1: (2, 2),
        HN2: (1, 1),
        HN5: (4, 3),
    }
    for horse, (index, campaign) in expected.items():
        row = rows[(RN, horse)]
        for cell, rides in (("trainer_run_index", _tn1(index=index)),
                            ("trainer_up_index", _tn1(campaign=campaign))):  # fmt: skip
            s = sums(rides, SAT, h)
            assert rides and row[f"{cell}_starts"] == pytest.approx(s.starts, abs=1e-12), (
                horse,
                cell,
            )
            p = implied_mean(row[f"{cell}_win"], s.wins, s.starts)
            assert -1e-9 <= p <= 1 + 1e-9, (horse, cell, p)
    # by hand: HN1 at run 2 = p2, q3, r2; HN5 at 4 and later = p4, p5, r4; HN5 third up = p3
    hn1 = sums([TN1_RIDES[n][0] for n in ("p2", "q3", "r2")], SAT, h).starts
    assert rows[(RN, HN1)]["trainer_run_index_starts"] == pytest.approx(hn1, abs=1e-12)
    hn5 = sums([TN1_RIDES[n][0] for n in ("p4", "p5", "r4")], SAT, h).starts
    assert rows[(RN, HN5)]["trainer_run_index_starts"] == pytest.approx(hn5, abs=1e-12)
    up3 = sums([TN1_RIDES["p3"][0]], SAT, h).starts
    assert rows[(RN, HN5)]["trainer_up_index_starts"] == pytest.approx(up3, abs=1e-12)
    # a true debut: run index 1 (HN2's cell too), no campaign index; an unset horse: neither
    for name in all_features():
        if name.startswith("trainer_run_index"):
            assert same(rows[(RN, HN3)][name], rows[(RN, HN2)][name]), name
    assert_missing(rows[(RN, HN3)], "trainer_up_index", UNDEF, "HN3", starts="missing")
    for cell in RUN_CELLS:
        assert_missing(rows[(RN, UNSET)], cell, ABSENT, "unset", starts="missing")
    # the trainer's own cells hold all twelve rides for every runner, the unset horse's included
    every = sums([ride for ride, _, _ in TN1_RIDES.values()], SAT, h).starts
    for horse in (HN1, HN2, HN3, UNSET, HN5):
        assert rows[(RN, horse)]["trainer_starts"] == pytest.approx(every, abs=1e-12), horse


# ---------------------------------------------------------------------------------------------
# Tuning on early folds, and the frozen spec
# ---------------------------------------------------------------------------------------------

TUNE_START = date(2005, 1, 1)
TUNE_SPLIT = 156  # weeks before the cutoff
TUNE_WEEKS = 468
UNTIL = TUNE_START + timedelta(weeks=TUNE_SPLIT)  # a race falls on the cutoff day itself
GRID = {"half_life_days": [14.0, 2000.0], "prior_starts": [2.0]}


def _week(w: int, placed: dict, tag: int) -> Race:
    day = TUNE_START + timedelta(weeks=w)
    return race(day, "TOK", 11, "turf", 1600, "C1", placed, tag=tag)


def shifting(weeks: range) -> list[Race]:
    """Two jockeys (each with his own trainer) ride every week at equal odds; the winner flips
    every 26 weeks, so only a short memory tells who is in form. (Scored before the cutoff, the
    14-day half-life beats the 2000-day one by a wide margin whether the shrunk rates are read as
    probabilities, as per-runner binary forecasts or through a fitted conditional logit.)"""
    out = []
    for w in weeks:
        first = (w // 26) % 2 == 0
        a, b = (Ride(None, "05701", "01701", 5.0), Ride(None, "05702", "01702", 5.0))
        winner, second = (a, b) if first else (b, a)
        fillers = {p: Ride(None, f"059{p:02d}", f"019{p:02d}", 5.0) for p in (3, 4, 5)}
        out.append(_week(w, {1: winner, 2: second, **fillers}, tag=3000 + w))
    return out


def sparse(weeks: range, *, reverse: bool = False) -> list[Race]:
    """Thirteen stars each ride once every thirteen weeks with the same four of 52 fillers, at
    equal odds; a star wins 80% of its races (a seeded draw): only a long memory sees who the
    stars are, so the 2000-day half-life beats the 14-day one under any of those scorings."""
    rng = np.random.default_rng(1236)
    out = []
    for w in range(TUNE_WEEKS):
        star_wins = rng.random() < 0.8
        lucky = int(rng.integers(4))
        if w not in weeks:
            continue
        s = w % 13
        star = Ride(None, f"057{s + 10:02d}", f"017{s + 10:02d}", 5.0)
        fillers = [Ride(None, f"058{4 * s + i:02d}", f"018{4 * s + i:02d}", 5.0) for i in range(4)]
        if reverse:
            star_wins = not star_wins
        order = (
            [star, *fillers]
            if star_wins
            else [fillers[lucky], star, *(f for i, f in enumerate(fillers) if i != lucky)]
        )
        out.append(_week(w, dict(enumerate(order, start=1)), tag=5000 + w))
    return out


def test_tuning_reads_only_the_early_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    syn.stand_in(monkeypatch, set())
    before, after = range(TUNE_SPLIT), range(TUNE_SPLIT, TUNE_WEEKS)
    assert _week(TUNE_SPLIT, {}, 0).day == UNTIL

    def tune(races: list[Race]) -> dict:
        got = connections.tune(runs_frame(races), until=UNTIL, grid=GRID)
        assert got["half_life_days"] in GRID["half_life_days"], got
        assert got["prior_starts"] in GRID["prior_starts"], got
        return {key: got[key] for key in GRID}

    # a long memory pays before the cutoff: whatever comes on or after it, the long half-life
    stars = tune([*sparse(before), *shifting(after)])
    assert stars["half_life_days"] == 2000.0
    assert tune([*sparse(before), *sparse(after, reverse=True)]) == stars
    # a short memory pays before the cutoff: the short half-life, though stars follow
    assert tune([*shifting(before), *sparse(after)])["half_life_days"] == 14.0


def test_the_spec_is_frozen_under_its_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = connections.SPEC
    assert isinstance(connections.FAMILY, str) and connections.FAMILY.strip()
    assert spec["half_life_days"] > 0 and spec["prior_starts"] > 0
    assert spec["half_life_days"] in spec["grid"]["half_life_days"]
    assert spec["prior_starts"] in spec["grid"]["prior_starts"]
    date.fromisoformat(spec["tuned_until"])
    reg = Registry(tmp_path / "reg" / "japan.jsonl", holdout_log=tmp_path / "reg" / "holdout.jsonl")
    digest = connections.freeze_spec(reg)
    assert reg.frozen_spec(connections.FAMILY) == spec
    assert digest == reg.frozen_spec_hash(connections.FAMILY)
    assert connections.freeze_spec(reg) == digest  # freezing the same spec again is a no-op
    other = Registry(tmp_path / "o" / "japan.jsonl", holdout_log=tmp_path / "o" / "holdout.jsonl")
    other.freeze_family(connections.FAMILY, {"half_life_days": 1, "prior_starts": 1})
    with pytest.raises(FamilyAlreadyFrozen):
        connections.freeze_spec(other)
    # without a registry: the country registry under the data dir
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    connections.freeze_spec()
    country = country_registry("japan")
    assert country.path.is_relative_to(root)
    assert country.frozen_spec(connections.FAMILY) == spec
