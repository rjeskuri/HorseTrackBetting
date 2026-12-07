"""Ticket #1214: the concept `form` (docs/feature-spec.md 2.2) in the feature store.

Contract pinned here (the coder follows it):

- `features.form` declares `NAME = "form"` and `CONCEPT` (a `registry.Concept`), registered in
  `registry.default_registry()` beside `debut`; module constants `HALF_LIFE_DAYS` (the decay of
  every decayed average: weight 0.5 ** (days before the row's race day / HALF_LIFE_DAYS)),
  `LAYOFF_DAYS` (a layoff is a gap of at least this many days) and `CLASS_LEVELS` (race_class ->
  level, ordered DEBUT = MAIDEN < C1 < C2 < C3 < L = OP < G3 < G2 < G1).
- History builder `history(year, decision, spine)` and live builder `live({"card": <the day's
  spine rows>}, decision)`, one function as in `debut`. A past run is a non-scratched `runs` row
  known at the decision time (avail_utc, 00:00 JST of the day after its race_date, at or before
  post_utc minus 3 or 10 minutes), holdout days' runs dropped. "Last k" counts the horse's prior
  runs newest first, any jurisdiction unless stated. The current race comes from the frame's
  `card` (class, distance, surface, jockey, trainer, carried weight; the venue from the spine),
  blinkers and apprentice codes from `runner_extra` (the last JRA run's from its own
  runner_extra row), DM and TM from `mining_dm` / `mining_tm`.
- Every value is a float; a missing value is NaN with one of the feature's declared reasons:
  a true debut has every history feature NaN `structurally_undefined`; an unset horse_id (all
  zeros) `history_absent`; a horse with only NAR runs has what those runs support and NaN
  `history_absent` on the JRA-only features (market-relative form, last-3F rank, blinkers and
  apprentice changes), `not_published` on a NAR run's price. Mining values are present when
  created at or before the decision time, NaN `not_yet_available` when created after it,
  `not_published` without a row.
- Rulings this file pins where the brief left room: `runs_since_layoff` counts every prior run when
  the horse never had a layoff (its career start begins a preparation), so `second_up` /
  `third_up` hold for its 2nd / 3rd career run; a race's projected pace is pinned only where its
  runners' styles leave no doubt about the denominator.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there); three background cells run one
race a day from 2003-06-01 (TOK turf 1600, NAK turf 2000, NAR 44 dirt 1400) so the runs there get
speed figures. A run's figure is checked against `speed_figure.figures` of the frame's runs (the
unit pinned in test_speed_figure.py; `last{k}_figure` is defined as that), every other value is
worked out by hand from the races below.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the modules this ticket creates)
from horsetrack.countries.japan.features import form
from horsetrack.countries.japan.features import speed_figure as sf
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.read import read_features
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from feature_store_synth import Starter
from form_synth import (
    Entry,
    Race,
    background,
    field,
    jst,
    mining_row,
    past_runner_extra,
    runner_extra_row,
    write_card,
    write_mining,
    write_runner_extra,
    write_runs,
)

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
FORM = "form"
ITEMS = ("finish_pct", "margin_lengths", "margin_s", "field_size", "ln_odds", "figure", "is_jra")
LAST_K = [f"last{k}_{item}" for k in range(1, 6) for item in ITEMS]
HISTORY_FEATURES = [
    *LAST_K,
    "form_finish_pct_decayed",
    "form_margin_s_decayed",
    "form_figure_decayed",
    "figure_best3",
    "figure_trend",
    "style_early_pct",
    "style_last3f_rank_pct",
    "style_class",
    "form_vs_market_decayed",
    "days_since_last_run",
    "runs_since_layoff",
    "second_up",
    "third_up",
    "class_change",
    "distance_change_m",
    "distance_band_change",
    "surface_change",
    "venue_change",
    "direction_change",
    "jockey_change",
    "trainer_change",
    "carried_weight_change_kg",
    "apprentice_change",
    "blinkers_change",
]
MINING_FEATURES = ["mining_dm_value", "mining_dm_rank", "mining_tm_value", "mining_tm_rank"]
ALL_FEATURES = [*HISTORY_FEATURES, "race_projected_pace", *MINING_FEATURES]
UNDEF, ABSENT = Reason.STRUCTURALLY_UNDEFINED.value, Reason.HISTORY_ABSENT.value
NOT_PUB, NOT_YET = Reason.NOT_PUBLISHED.value, Reason.NOT_YET_AVAILABLE.value

# ---------------------------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------------------------

H1, H2, H3, H5, H6, H7, H9, H10, H12 = (f"20011000{n:02d}" for n in (1, 2, 3, 5, 6, 7, 9, 10, 12))
H4 = "0000000000"  # JV-Data's unset horse_id
SAT, SUN = date(2004, 6, 5), date(2004, 6, 6)
R1 = "jra:2004-06-05:TOK:05"  # C3 turf 1600, 12:30: H1 (JRA form), H2 (NAR only), H4 (unset)
R2 = "jra:2004-06-05:NAK:07"  # C1 turf 2400, 13:10: H5 (third up), H6 (first up), H7 (second up)
R3 = "jra:2004-06-05:TOK:01"  # DEBUT turf 1400, 10:05: H3, H10 (both true debuts)
R4 = "jra:2004-06-06:TOK:03"  # C1 turf 1600, 11:10 (SUN): H9 (a NAR run on SAT)
R0 = "jra:2003-11-01:TOK:05"  # C1 turf 1600, 12:20: H12 (one NAR run)

STARTERS = (
    Starter(R1, H1, 1, "12:30"),
    Starter(R1, H2, 2, "12:30"),
    Starter(R1, H4, 3, "12:30"),
    Starter(R2, H5, 1, "13:10"),
    Starter(R2, H6, 2, "13:10"),
    Starter(R2, H7, 3, "13:10"),
    Starter(R3, H3, 1, "10:05"),
    Starter(R3, H10, 2, "10:05"),
    Starter(R4, H9, 1, "11:10"),
    Starter(R0, H12, 1, "12:20"),
)
# the current race on the card: race_id -> (race_class, distance_m, surface)
RACE_CARD = {
    R1: ("C3", 1600, "turf"),
    R2: ("C1", 2400, "turf"),
    R3: ("DEBUT", 1400, "turf"),
    R4: ("C1", 1600, "turf"),
    R0: ("C1", 1600, "turf"),
}
# the runner on the card and in runner_extra: (jockey, trainer, carried kg, blinkers, apprentice)
RUNNER_CARD = {
    H1: ("05001", "01101", 57.0, "1", "0"),
    H2: ("05003", "01102", 55.0, "0", "0"),
    H4: ("05004", "01103", 54.0, "0", "0"),
    H5: ("05010", "01106", 54.0, "1", "2"),
    H6: ("05012", "01107", 57.0, "1", "0"),
    H7: ("05013", "01108", 56.0, "0", "1"),
    H3: ("05020", "01120", 54.0, "0", "0"),
    H10: ("05021", "01121", 54.0, "0", "0"),
    H9: ("05030", "01130", 56.0, "1", "0"),
    H12: ("05040", "01140", 55.0, "0", "0"),
}
# (race_id, horse_id) -> kind -> (value, rank, created UTC)
MINING = {
    (R1, H1): {"dm": (95.3, 2, jst(date(2004, 6, 4), "18:00")), "tm": (61.5, 1, jst(SAT, "12:24"))},
    (R2, H5): {"dm": (140.2, 3, jst(SAT, "13:08"))},  # after R2's T-3 (13:07)
    (R2, H6): {
        "dm": (145.0, 1, jst(SAT, "09:00")),
        "tm": (58.0, 2, jst(date(2004, 6, 4), "20:00")),
    },
    (R3, H3): {"dm": (84.0, 1, jst(date(2004, 6, 4), "20:00"))},
}

BG_TOK = ("jra", "TOK", "turf", 1600, 95.0, 34.0)
BG_NAK = ("jra", "NAK", "turf", 2000, 121.0, 35.0)
BG_44 = ("nar", "44", "dirt", 1400, 88.0, None)
BG_START, BG_END = date(2003, 6, 1), date(2004, 7, 10)


def d(y: int, m: int, day: int) -> date:
    return date(y, m, day)


def me(horse: str, **kw: object) -> Entry:
    return Entry(horse, **kw)  # type: ignore[arg-type]


# H1: seven runs, newest first p1..p7 (2004), every 21 days; its per-km pace against the
# background winner improves by 0.5 s/km a run from p5 to p1, so its figures rise.
P7 = field(d(2004, 1, 11), "jra", "TOK", 6, "turf", 1600, "DEBUT",
           [95.4, 95.6, 95.8, 96.0, 96.2],
           me(H1, corner1=1, lbw=1.25, odds=15.0, fav=5, jockey="05001", trainer="01101", wt=54.0,
              rx=("0", "1")),
           2, seq=7, l3f=[34.6, 34.8, 35.5, 35.0, 35.2])  # fmt: skip
P6 = field(d(2004, 2, 1), "jra", "TOK", 6, "turf", 1600, "MAIDEN",
           [95.2, 95.4, 95.6, 96.0, 96.1],
           me(H1, corner1=5, lbw=4.0, odds=9.0, fav=4, jockey="05001", trainer="01101", wt=54.0,
              rx=("0", "1")),
           3, seq=6, l3f=[34.5, 34.6, 35.0, 34.8, 35.1])  # fmt: skip
P5 = field(d(2004, 2, 22), "jra", "TOK", 6, "turf", 1600, "MAIDEN",
           [96.6, 96.8, 97.0, 97.2, 97.4],
           me(H1, corner1=5, lbw=0.0, odds=2.5, fav=1, jockey="05001", trainer="01101", wt=54.0,
              rx=("0", "1")),
           0, seq=5, l3f=[34.0, 34.3, 34.5, 34.7, 34.9])  # fmt: skip
P4 = field(d(2004, 3, 14), "nar", "44", 6, "dirt", 1400, None,
           [88.7, 89.0, 89.2, 89.5, 89.7],
           me(H1, lbw=0.0, jockey="31001", trainer="32001", wt=55.0),
           0, seq=4)  # fmt: skip
P3 = field(d(2004, 4, 4), "jra", "NAK", 6, "turf", 2000, "C1",
           [120.4, 120.7, 121.0, 121.2, 121.5],
           me(H1, corner1=5, lbw=1.5, odds=8.0, fav=4, jockey="05002", trainer="01101", wt=55.0,
              rx=("0", "1")),
           2, seq=3, l3f=[34.4, 34.7, 34.5, 34.9, 35.1])  # fmt: skip
P2 = field(d(2004, 4, 25), "jra", "TOK", 6, "turf", 1600, "C1",
           [94.2, 94.4, 94.6, 94.8, 95.0],
           me(H1, corner1=5, lbw=0.0, odds=3.0, fav=1, jockey="05002", trainer="01101", wt=55.0,
              rx=("0", "1")),
           0, seq=2, l3f=[33.8, 34.0, 34.2, 34.4, 34.6])  # fmt: skip
P1 = field(d(2004, 5, 16), "jra", "NAK", 6, "turf", 2000, "C2",
           [118.6, 119.0, 119.2, 119.5, 119.7],
           me(H1, corner1=5, lbw=0.5, odds=6.0, fav=3, jockey="05002", trainer="01101", wt=55.0,
              rx=("0", "1")),
           1, seq=1, l3f=[34.2, 33.9, 34.4, 34.6, 34.8])  # fmt: skip
H1_SCRATCHED = Race(  # H1 scratched a week before SAT: no run (its runner_extra row is there)
    d(2004, 5, 30), "jra", "TOK", 6, "turf", 1600, "C3",
    (Entry("1998000900", 95.0, 34.0, 1, 0.0, 2.0, 1),
     Entry("1998000901", 95.2, 34.2, 2, 0.5, 4.0, 2),
     Entry("1998000902", 95.4, 34.4, 3, 1.0, 6.0, 3),
     Entry(H1, scratched=True, rx=("1", "0"))),
)  # fmt: skip
H1_LATER = field(d(2004, 7, 3), "jra", "TOK", 6, "turf", 1600, "C3",
                 [94.8, 95.0, 95.2, 95.4, 95.6],
                 me(H1, corner1=1, odds=2.0, fav=1), 0, seq=10)  # fmt: skip

# H2: two NAR runs (no price, no last 3F, no corner positions); the newer at a venue without a
# background, so without a figure.
N2 = field(d(2004, 4, 29), "nar", "44", 7, "dirt", 1400, None,
           [88.4, 88.6, 88.9, 89.4, 89.6],
           me(H2, lbw=5.0, jockey="31002", wt=54.0), 3, seq=21)  # fmt: skip
N1 = field(d(2004, 5, 20), "nar", "Z1", 7, "dirt", 1400, None,
           [88.2, 88.5, 88.7, 89.0, 89.3],
           me(H2, lbw=1.5, jockey="31002", wt=54.0), 1, seq=22)  # fmt: skip

# H5: two runs in 2003, a 330-day layoff, two runs in 2004: SAT is its third run up
Q4 = field(d(2003, 5, 2), "jra", "TOK", 6, "turf", 1200, "DEBUT", [70.0, 70.2, 70.4, 70.6, 70.8],
           me(H5, corner1=1, odds=20.0, fav=5, jockey="05010", trainer="01105", wt=54.0,
              rx=("0", "2")), 4, seq=34)  # fmt: skip
Q3 = field(d(2003, 5, 30), "jra", "TOK", 6, "turf", 1200, "MAIDEN", [70.1, 70.3, 70.5, 70.7, 70.9],
           me(H5, corner1=1, odds=5.0, fav=3, jockey="05010", trainer="01105", wt=54.0,
              rx=("0", "2")), 1, seq=33)  # fmt: skip
Q2 = field(d(2004, 4, 24), "jra", "NAK", 6, "turf", 1200, "C1", [69.8, 70.0, 70.2, 70.4, 70.6],
           me(H5, corner1=1, odds=2.0, fav=1, jockey="05010", trainer="01105", wt=56.0,
              rx=("1", "2")), 2, seq=32)  # fmt: skip
Q1 = field(d(2004, 5, 15), "jra", "NAK", 6, "turf", 1200, "C1", [69.9, 70.1, 70.3, 70.5, 70.7],
           me(H5, corner1=1, odds=3.5, fav=2, jockey="05010", trainer="01105", wt=56.0,
              rx=("1", "2")), 0, seq=31)  # fmt: skip
# H6: two runs in 2003, nothing since: SAT follows a 336-day layoff
S2 = field(d(2003, 6, 14), "jra", "NAK", 6, "turf", 2400, "MAIDEN",
           [150.0, 150.2, 150.4, 150.6, 150.8],
           me(H6, corner1=1, odds=3.0, fav=2, jockey="05011", trainer="01107", wt=56.0,
              rx=("0", "0")), 0, seq=42)  # fmt: skip
S1 = field(d(2003, 7, 5), "jra", "NAK", 6, "turf", 2400, "C2",
           [149.5, 149.8, 150.0, 150.2, 150.4],
           me(H6, corner1=1, odds=2.2, fav=1, jockey="05011", trainer="01107", wt=57.0,
              rx=("0", "0")), 1, seq=41)  # fmt: skip
# H7: one run in 2003, a 336-day layoff, one run 14 days before SAT: SAT is its second run up
T2 = field(d(2003, 6, 21), "jra", "HSN", 6, "turf", 2400, "MAIDEN",
           [150.5, 150.7, 150.9, 151.1, 151.3],
           me(H7, corner1=5, odds=9.0, fav=4, jockey="05013", trainer="01108", wt=54.0,
              rx=("0", "0")), 0, seq=52)  # fmt: skip
T1 = field(d(2004, 5, 22), "jra", "KYO", 6, "turf", 2400, "C1",
           [149.0, 149.2, 149.4, 149.6, 149.8],
           me(H7, corner1=5, odds=4.0, fav=2, jockey="05013", trainer="01108", wt=55.0,
              rx=("0", "0")), 4, seq=51)  # fmt: skip
# H9: a JRA run 28 days before SUN, then a NAR run on SAT (known from 00:00 JST of SUN)
U2 = field(d(2004, 5, 9), "jra", "TOK", 6, "turf", 1600, "C1", [95.0, 95.2, 95.4, 95.6, 95.8],
           me(H9, corner1=3, odds=30.0, fav=5, jockey="05030", trainer="01130", wt=56.0,
              rx=("1", "0")), 4, seq=92)  # fmt: skip
U1 = field(SAT, "nar", "44", 9, "dirt", 1400, None, [88.1, 88.4, 88.6, 88.8, 89.0],
           me(H9, lbw=0.0, wt=54.0), 0, seq=91)  # fmt: skip
# H10: a NAR run on SAT itself, before its first JRA race (not yet known then)
H10_SAT = field(SAT, "nar", "44", 8, "dirt", 1400, None, [88.3, 88.5, 88.7, 88.9, 89.1],
                me(H10, lbw=0.0, wt=54.0), 0, seq=100)  # fmt: skip
# H12: one NAR run 28 days before R0
V1 = field(d(2003, 10, 4), "nar", "44", 7, "dirt", 1400, None, [88.2, 88.5, 88.7, 88.9, 89.1],
           me(H12, lbw=1.0, wt=54.0), 1, seq=121)  # fmt: skip
# the spine races' own runs rows, with their results (known only from the next day)
OWN = (
    Race(SAT, "jra", "TOK", 5, "turf", 1600, "C3",
         (Entry(H1, 95.1, 34.0, 3, 0.0, 3.0, 1, "05001", "01101", 57.0),
          Entry(H2, 95.3, 34.2, 1, 1.0, 9.0, 2, "05003", "01102", 55.0))),
    Race(SAT, "jra", "NAK", 7, "turf", 2400, "C1",
         (Entry(H7, 148.0, 34.0, 1, 0.0, 4.0, 2), Entry(H5, 148.2, 34.3, 2, 1.0, 3.0, 1),
          Entry(H6, 148.4, 34.6, 3, 2.0, 5.0, 3))),
    Race(SAT, "jra", "TOK", 1, "turf", 1400, "DEBUT",
         (Entry(H10, 84.5, 34.5, 1, 0.0, 2.0, 1), Entry(H3, 84.7, 34.6, 2, 1.0, 3.0, 2))),
    Race(SUN, "jra", "TOK", 3, "turf", 1600, "C1", (Entry(H9, 95.0, 34.1, 1, 0.0, 2.0, 1),)),
    Race(d(2003, 11, 1), "jra", "TOK", 5, "turf", 1600, "C1",
         (Entry(H12, 95.2, 34.4, 1, 0.0, 2.0, 1),)),
)  # fmt: skip

EXPLICIT = (P7, P6, P5, P4, P3, P2, P1, H1_SCRATCHED, H1_LATER, N2, N1, Q4, Q3, Q2, Q1, S2, S1,
            T2, T1, U2, U1, H10_SAT, V1, *OWN)  # fmt: skip


def all_races() -> list[Race]:
    return [
        *background(BG_TOK, BG_START, BG_END, tag=1),
        *background(BG_NAK, BG_START, BG_END, tag=2),
        *background(BG_44, BG_START, BG_END, tag=3),
        *EXPLICIT,
    ]


def card_rows() -> list[dict]:
    rows = []
    for s in STARTERS:
        cls, distance, surface = RACE_CARD[s.race_id]
        jockey, trainer, wt, _, _ = RUNNER_CARD[s.horse_id]
        rows.append(
            {
                "race_id": s.race_id,
                "horse_id": s.horse_id,
                "race_class": cls,
                "distance_m": distance,
                "surface": surface,
                "post_time_local": s.post,
                "field_size": sum(1 for o in STARTERS if o.race_id == s.race_id),
                "bracket": s.horse_no,
                "jockey_code": jockey,
                "trainer_code": trainer,
                "actual_wt_kg": wt,
                "is_scratched": False,
                "card_avail_utc": jst(s.day),
                "has_card": 1,
            }
        )
    return rows


def extra_rows(races: Iterable[Race]) -> list[dict]:
    rows = [runner_extra_row(s.race_id, s.horse_id, *RUNNER_CARD[s.horse_id][3:]) for s in STARTERS]
    return rows + past_runner_extra(races)


def write_frame(data: Path, races: Iterable[Race]) -> None:
    races = list(races)
    for year in (2003, 2004):
        syn.write_spine(data, year, STARTERS)
    write_runs(data, races)
    write_card(data, card_rows())
    write_runner_extra(data, extra_rows(races))
    for kind in ("dm", "tm"):
        write_mining(
            data,
            kind,
            [
                mining_row(kind, s.race_id, s.horse_id, MINING.get(s.key, {}).get(kind))
                for s in STARTERS
            ],
        )


def read_runs(data: Path) -> pd.DataFrame:
    """Every run in the frame's runs files (the input of the figure oracle)."""
    folder = syn.frame_path(data, "long", "runs")
    tables = [pq.read_table(p) for p in sorted(folder.glob("*.parquet"))]
    return pa.concat_tables(tables).to_pandas()


def oracle(data: Path, held: Iterable[date] = ()) -> dict[tuple[str, str], float]:
    """The speed figure of every run of the frame without the `held` days' runs."""
    runs = read_runs(data)
    skip = set(held)
    runs = runs.loc[[pd.Timestamp(x).date() not in skip for x in runs["race_date"]]]
    out = sf.figures(runs.reset_index(drop=True))
    keys = zip(out["race_id"].astype(str), out["horse_id"].astype(str), strict=True)
    return dict(zip(keys, out["figure"].astype(float), strict=True))


def key(race: Race, horse: str) -> tuple[str, str]:
    return (race.race_id, horse)


# ---------------------------------------------------------------------------------------------
# Expected values, by hand
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Miss:
    """A missing value; `reason` None leaves the (declared) reason unpinned."""

    reason: str | None = None


def w(days: int) -> float:
    return 0.5 ** (days / form.HALF_LIFE_DAYS)


def decayed(pairs: Iterable[tuple[date, float]], today: date) -> float:
    pairs = [(day, x) for day, x in pairs if not math.isnan(x)]
    return sum(w((today - day).days) * x for day, x in pairs) / sum(
        w((today - day).days) for day, _ in pairs
    )


def level_change(current: str, last: str) -> float:
    return float(form.CLASS_LEVELS[current] - form.CLASS_LEVELS[last])


def h1_expected(fig: dict) -> dict:
    """H1 at SAT (R1, C3 turf 1600 at TOK; last run p1, C2 turf 2000 at NAK, 20 days before)."""
    f = {n: fig[key(r, H1)] for n, r in (("p1", P1), ("p2", P2), ("p3", P3), ("p4", P4),
                                         ("p5", P5), ("p6", P6), ("p7", P7))}  # fmt: skip
    runs = (P1, P2, P3, P4, P5, P6, P7)
    days = [r.day for r in runs]
    finish_pct = (0.25, 0.0, 0.5, 0.0, 0.0, 0.75, 0.5)
    margin_s = (0.4, 0.0, 0.6, 0.0, 0.0, 0.8, 0.4)
    market = {P1: (3 - 2) / 4, P2: 0.0, P3: (4 - 3) / 4, P5: 0.0, P6: 0.0, P7: (5 - 3) / 4}
    trend_y = [f["p5"], f["p4"], f["p3"], f["p2"], f["p1"]]  # oldest to newest
    expected = {
        "last1_finish_pct": 0.25, "last1_margin_lengths": 0.5, "last1_margin_s": 0.4,
        "last1_field_size": 5.0, "last1_ln_odds": math.log(6.0), "last1_is_jra": 1.0,
        "last1_figure": f["p1"],
        "last2_finish_pct": 0.0, "last2_margin_lengths": 0.0, "last2_margin_s": 0.0,
        "last2_field_size": 5.0, "last2_ln_odds": math.log(3.0), "last2_is_jra": 1.0,
        "last2_figure": f["p2"],
        "last3_finish_pct": 0.5, "last3_margin_lengths": 1.5, "last3_margin_s": 0.6,
        "last3_field_size": 5.0, "last3_ln_odds": math.log(8.0), "last3_is_jra": 1.0,
        "last3_figure": f["p3"],
        "last4_finish_pct": 0.0, "last4_margin_lengths": 0.0, "last4_margin_s": 0.0,
        "last4_field_size": 5.0, "last4_ln_odds": Miss(NOT_PUB), "last4_is_jra": 0.0,
        "last4_figure": f["p4"],
        "last5_finish_pct": 0.0, "last5_margin_lengths": 0.0, "last5_margin_s": 0.0,
        "last5_field_size": 5.0, "last5_ln_odds": math.log(2.5), "last5_is_jra": 1.0,
        "last5_figure": f["p5"],
        "form_finish_pct_decayed": decayed(zip(days, finish_pct, strict=True), SAT),
        "form_margin_s_decayed": decayed(zip(days, margin_s, strict=True), SAT),
        "form_figure_decayed": decayed(((r.day, fig[key(r, H1)]) for r in runs), SAT),
        "figure_best3": max(f["p1"], f["p2"], f["p3"]),
        "figure_trend": float(np.polyfit(np.arange(5.0), np.array(trend_y), 1)[0]),
        # first corner last of five in each of the last five runs with a corner (p4 has none)
        "style_early_pct": 1.0, "style_class": 3.0,
        # last-3F ranks 1, 1, 2, 1, 3 of five in the last five JRA runs p1, p2, p3, p5, p6
        "style_last3f_rank_pct": (0 + 0 + 0.25 + 0 + 0.5) / 5,
        "form_vs_market_decayed": decayed(((r.day, x) for r, x in market.items()), SAT),
        "race_projected_pace": 0.0,  # H1 a closer; H2 and H4 without a style
        "days_since_last_run": 20.0,
        "runs_since_layoff": 7.0, "second_up": 0.0, "third_up": 0.0,  # no gap over 21 days
        "class_change": level_change("C3", "C2"),
        "distance_change_m": -400.0, "surface_change": 0.0,
        "venue_change": 1.0, "direction_change": 1.0,  # NAK (right-handed) to TOK (left)
        "jockey_change": 1.0, "trainer_change": 0.0, "carried_weight_change_kg": 2.0,
        "apprentice_change": 1.0, "blinkers_change": 1.0,  # p1's ("0", "1") to ("1", "0")
        "mining_dm_value": 95.3, "mining_dm_rank": 2.0,
    }  # fmt: skip
    return expected


def h2_expected(fig: dict) -> dict:
    """H2 at SAT: NAR runs only, n1 (16 days before, venue Z1, no figure) and n2 (37 days)."""
    n2 = fig[key(N2, H2)]
    return {
        "last1_finish_pct": 0.25, "last1_margin_lengths": 1.5, "last1_margin_s": 0.3,
        "last1_field_size": 5.0, "last1_ln_odds": Miss(NOT_PUB), "last1_is_jra": 0.0,
        "last1_figure": Miss(),
        "last2_finish_pct": 0.75, "last2_margin_lengths": 5.0, "last2_margin_s": 1.0,
        "last2_field_size": 5.0, "last2_ln_odds": Miss(NOT_PUB), "last2_is_jra": 0.0,
        "last2_figure": n2,
        **{f"last{k}_{item}": Miss() for k in (3, 4, 5) for item in ITEMS},
        "form_finish_pct_decayed": decayed([(N1.day, 0.25), (N2.day, 0.75)], SAT),
        "form_margin_s_decayed": decayed([(N1.day, 0.3), (N2.day, 1.0)], SAT),
        "form_figure_decayed": n2, "figure_best3": n2, "figure_trend": Miss(),
        "style_last3f_rank_pct": Miss(ABSENT), "form_vs_market_decayed": Miss(ABSENT),
        "apprentice_change": Miss(ABSENT), "blinkers_change": Miss(ABSENT),
        "days_since_last_run": 16.0,
        "runs_since_layoff": 2.0, "second_up": 0.0, "third_up": 1.0,
        "class_change": Miss(),  # a NAR run's class is unknown
        "distance_change_m": 200.0, "surface_change": 1.0, "venue_change": 1.0,
        "direction_change": Miss(),  # venue Z1 has no handedness
        "carried_weight_change_kg": 1.0,
        "race_projected_pace": 0.0,
        **{name: Miss(NOT_PUB) for name in MINING_FEATURES},
    }  # fmt: skip


def r2_expected() -> dict[str, dict]:
    """R2 (C1 turf 2400 at NAK, 13:10): H5 third up, H6 first up, H7 second up."""
    h5_market = [(Q1.day, (2 - 1) / 4), (Q2.day, (1 - 3) / 4), (Q3.day, (3 - 2) / 4),
                 (Q4.day, (5 - 5) / 4)]  # fmt: skip
    h6_market = [(S1.day, (1 - 2) / 4), (S2.day, (2 - 1) / 4)]
    h7_market = [(T1.day, (2 - 5) / 4), (T2.day, (4 - 1) / 4)]
    common = {"race_projected_pace": 2 / 3}  # H5 and H6 front runners, H7 a closer
    return {
        H5: {
            **common,
            "last1_finish_pct": 0.0, "last1_is_jra": 1.0, "last1_field_size": 5.0,
            "last1_ln_odds": math.log(3.5), "last2_finish_pct": 0.5, "last3_finish_pct": 0.25,
            "last4_finish_pct": 1.0, "last5_finish_pct": Miss(),
            "days_since_last_run": 21.0,
            "runs_since_layoff": 2.0, "second_up": 0.0, "third_up": 1.0,
            "class_change": level_change("C1", "C1"), "distance_change_m": 1200.0,
            "distance_band_change": 1.0, "surface_change": 0.0, "venue_change": 0.0,
            "direction_change": 0.0, "jockey_change": 0.0, "trainer_change": 1.0,
            "carried_weight_change_kg": -2.0, "blinkers_change": 0.0, "apprentice_change": 0.0,
            "style_early_pct": 0.0, "style_class": 0.0,
            "style_last3f_rank_pct": (0 + 0.5 + 0.25 + 1.0) / 4,
            "form_vs_market_decayed": decayed(h5_market, SAT),
            "mining_dm_value": Miss(NOT_YET), "mining_dm_rank": Miss(NOT_YET),
            "mining_tm_value": Miss(NOT_PUB), "mining_tm_rank": Miss(NOT_PUB),
        },
        H6: {
            **common,
            "days_since_last_run": 336.0,
            "runs_since_layoff": 0.0, "second_up": 0.0, "third_up": 0.0,
            "class_change": level_change("C1", "C2"), "distance_change_m": 0.0,
            "distance_band_change": 0.0, "surface_change": 0.0, "venue_change": 0.0,
            "direction_change": 0.0, "jockey_change": 1.0, "trainer_change": 0.0,
            "carried_weight_change_kg": 0.0, "blinkers_change": 1.0, "apprentice_change": 0.0,
            "style_early_pct": 0.0, "style_class": 0.0, "style_last3f_rank_pct": 0.125,
            "form_vs_market_decayed": decayed(h6_market, SAT),
            "mining_dm_value": 145.0, "mining_dm_rank": 1.0,
            "mining_tm_value": 58.0, "mining_tm_rank": 2.0,
        },
        H7: {
            **common,
            "last1_finish_pct": 1.0, "last1_is_jra": 1.0,
            "days_since_last_run": 14.0,
            "runs_since_layoff": 1.0, "second_up": 1.0, "third_up": 0.0,
            "class_change": level_change("C1", "C1"), "distance_change_m": 0.0,
            "distance_band_change": 0.0, "surface_change": 0.0,
            "venue_change": 1.0, "direction_change": 0.0,  # KYO to NAK, both right-handed
            "jockey_change": 0.0, "trainer_change": 0.0, "carried_weight_change_kg": 1.0,
            "blinkers_change": 0.0, "apprentice_change": 1.0,
            "style_early_pct": 1.0, "style_class": 3.0, "style_last3f_rank_pct": 0.5,
            "form_vs_market_decayed": decayed(h7_market, SAT),
            **{name: Miss(NOT_PUB) for name in MINING_FEATURES},
        },
    }  # fmt: skip


def h9_sun_expected() -> dict:
    """H9 at SUN: its SAT NAR run is known from 00:00 JST of SUN, at T-3 and T-10 alike."""
    return {
        "last1_finish_pct": 0.0, "last1_margin_s": 0.0, "last1_field_size": 5.0,
        "last1_ln_odds": Miss(NOT_PUB), "last1_is_jra": 0.0,
        "last2_finish_pct": 1.0, "last2_is_jra": 1.0, "last2_ln_odds": math.log(30.0),
        "days_since_last_run": 1.0,
        "runs_since_layoff": 2.0, "second_up": 0.0, "third_up": 1.0,
        "blinkers_change": 0.0, "apprentice_change": 0.0,  # against u2, its last JRA run
        "surface_change": 1.0, "venue_change": 1.0, "distance_change_m": 200.0,
        **{name: Miss(NOT_PUB) for name in MINING_FEATURES},
    }  # fmt: skip


def debut_expected(reason: str) -> dict:
    return {name: Miss(reason) for name in HISTORY_FEATURES}


def assert_row(row: dict, expected: dict, where: object) -> None:
    for name, want in expected.items():
        value, reason = row[name], row[name + "__reason"]
        if isinstance(want, Miss):
            assert syn.isnull(value), (where, name, value)
            assert not syn.isnull(reason), (where, name, "a missing value needs a reason")
            if want.reason is not None:
                assert reason == want.reason, (where, name, reason, want.reason)
        else:
            assert not syn.isnull(value), (where, name, reason)
            assert float(value) == pytest.approx(want, abs=1e-9), (where, name, value, want)
            assert syn.isnull(reason), (where, name, reason)


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    data: Path
    fig: dict


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterable[Built]:
    """The frame written once and `form` built for 2004 at T-3 and T-10 and for 2003 at T-10."""
    root = (tmp_path_factory.mktemp("form") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write_frame(root, all_races())
        for decision in DECISIONS:
            build_concept(FORM, decision, 2004)
        build_concept(FORM, "T-10", 2003)
        yield Built(root, oracle(root))


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of the frame for a test that changes it."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_frame(root, all_races())
    return root


def store(data: Path, decision: str, year: int = 2004) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, FORM, decision, year))


def card_of(data: Path, day: date) -> pd.DataFrame:
    table = pq.read_table(syn.frame_path(data, "runners", "spine", f"{day.year}.parquet"))
    return table.filter(pc.equal(table["race_date"], day)).to_pandas()


# ---------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_form_beside_debut() -> None:
    reg = default_registry()
    assert {"debut", FORM} <= set(reg.concepts())
    assert form.NAME == FORM and reg.concept(FORM) is form.CONCEPT
    declared = {f.name: f for f in form.CONCEPT.features}
    missing = [n for n in ALL_FEATURES if n not in declared]
    assert not missing, missing
    assert callable(form.CONCEPT.history) and callable(form.CONCEPT.live)
    for name in HISTORY_FEATURES:
        reasons = declared[name].reasons
        assert {Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT} <= reasons, name
        assert any("runs" in i for i in declared[name].inputs), (name, declared[name].inputs)
    for k in range(1, 6):
        assert Reason.NOT_PUBLISHED in declared[f"last{k}_ln_odds"].reasons
    for name in MINING_FEATURES:
        assert {Reason.NOT_YET_AVAILABLE, Reason.NOT_PUBLISHED} <= declared[name].reasons, name
        assert any("mining" in i for i in declared[name].inputs), (name, declared[name].inputs)
    # the module constants the expected values below are worked out with
    assert form.HALF_LIFE_DAYS > 0
    assert 35 < form.LAYOFF_DAYS <= 330  # the fixture's gaps: at most 35 days, or at least 330
    levels = form.CLASS_LEVELS
    order = ["MAIDEN", "C1", "C2", "C3", "OP", "G3", "G2", "G1"]
    assert all(levels[a] < levels[b] for a, b in zip(order, order[1:], strict=False)), levels
    assert levels["DEBUT"] == levels["MAIDEN"] and levels["L"] == levels["OP"], levels


# ---------------------------------------------------------------------------------------------
# Values, by hand
# ---------------------------------------------------------------------------------------------


def test_the_fixture_runs_have_the_figures_the_expectations_assume(built: Built) -> None:
    fig = built.fig
    # the background cells give the runs in them a figure; a venue without one gives none
    for race, horse in ((P1, H1), (P2, H1), (P3, H1), (P4, H1), (P5, H1), (N2, H2), (V1, H12)):
        assert not math.isnan(fig[key(race, horse)]), (race.race_id, horse)
    assert math.isnan(fig[key(N1, H2)])
    # H1's per-km pace against the background improves by 0.5 s/km a run from p5 to p1
    rising = [fig[key(r, H1)] for r in (P5, P4, P3, P2, P1)]
    assert all(a < b for a, b in zip(rising, rising[1:], strict=False)), rising
    # the gaps the layoff expectations rely on
    assert (Q2.day - Q3.day).days == 330 and (SAT - S1.day).days == 336
    assert (T1.day - T2.day).days == 336 and (SAT - P1.day).days == 20


@pytest.mark.parametrize("decision", DECISIONS)
def test_form_values_follow_the_spec_at_both_decision_times(built: Built, decision: str) -> None:
    rows = store(built.data, decision)
    assert_row(rows[(R1, H1)], h1_expected(built.fig), (decision, "H1"))
    assert rows[(R1, H1)]["figure_trend"] > 0  # its figures rise run on run
    assert_row(rows[(R1, H2)], h2_expected(built.fig), (decision, "H2"))
    for horse, expected in r2_expected().items():
        assert_row(rows[(R2, horse)], expected, (decision, horse))
    assert_row(rows[(R4, H9)], h9_sun_expected(), (decision, "H9"))


def test_the_mining_values_are_those_created_by_the_decision_time(built: Built) -> None:
    late, early = store(built.data, "T-3"), store(built.data, "T-10")
    # H1's TM row was created at 12:24 JST, between R1's T-10 (12:20) and T-3 (12:27)
    assert_row(late[(R1, H1)], {"mining_tm_value": 61.5, "mining_tm_rank": 1.0}, "T-3")
    assert_row(
        early[(R1, H1)], {"mining_tm_value": Miss(NOT_YET), "mining_tm_rank": Miss(NOT_YET)}, "T-10"
    )
    for rows in (late, early):
        assert_row(rows[(R1, H1)], {"mining_dm_value": 95.3, "mining_dm_rank": 2.0}, "H1 dm")
        assert_row(rows[(R3, H3)], {"mining_dm_value": 84.0, "mining_dm_rank": 1.0}, "H3 dm")


def test_a_true_debut_and_an_unset_horse_have_no_history_for_different_reasons(
    built: Built,
) -> None:
    for decision in DECISIONS:
        rows = store(built.data, decision)
        for horse in (H3, H10):  # H10's NAR run on SAT is not known before its race that day
            assert_row(rows[(R3, horse)], debut_expected(UNDEF), (decision, horse))
            assert syn.isnull(rows[(R3, horse)]["race_projected_pace"])  # no runner has a style
        assert_row(rows[(R1, H4)], debut_expected(ABSENT), (decision, "unset"))
        assert_row(rows[(R1, H4)], {"race_projected_pace": 0.0}, (decision, "unset"))
        assert_row(rows[(R3, H3)], {"mining_tm_value": Miss(NOT_PUB)}, decision)
        assert_row(rows[(R3, H10)], {n: Miss(NOT_PUB) for n in MINING_FEATURES}, decision)


def test_the_2003_build_reads_only_what_was_known_then(built: Built) -> None:
    rows = store(built.data, "T-10", 2003)
    assert set(rows) == {(R0, H12)}
    expected = {
        "last1_finish_pct": 0.25, "last1_is_jra": 0.0, "last1_field_size": 5.0,
        "last1_figure": built.fig[key(V1, H12)], "figure_best3": built.fig[key(V1, H12)],
        "figure_trend": Miss(),  # one run with a figure
        "days_since_last_run": 28.0, "runs_since_layoff": 1.0, "second_up": 1.0,
        **{f"last2_{item}": Miss() for item in ITEMS},
    }  # fmt: skip
    assert_row(rows[(R0, H12)], expected, "H12")


# ---------------------------------------------------------------------------------------------
# Availability (the definition of done's test)
# ---------------------------------------------------------------------------------------------


def test_history_features_are_the_same_at_t3_and_t10(built: Built) -> None:
    late, early = store(built.data, "T-3"), store(built.data, "T-10")
    assert set(late) == set(early) == {s.key for s in STARTERS if s.day.year == 2004}
    differs = []
    for k in late:
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = late[k][column], early[k][column]
                if not ((syn.isnull(a) and syn.isnull(b)) or a == b):
                    differs.append((k, column))
    # only H1's TM row, created between R1's T-10 and T-3, tells the two apart
    assert sorted(differs) == sorted(
        ((R1, H1), c)
        for c in ("mining_tm_value", "mining_tm_value__reason", "mining_tm_rank",
                  "mining_tm_rank__reason")
    )  # fmt: skip


def altered(race: Race) -> Race:
    """`race` with its finish order reversed, every time 1.3 s slower, every last 3F 0.5 s slower,
    every corner position mirrored and every price doubled."""
    n = len(race.entries)
    times = [e.time for e in race.entries]
    entries = []
    for i, e in enumerate(reversed(race.entries)):
        entries.append(
            replace(
                e,
                time=None if times[i] is None else times[i] + 1.3,
                l3f=None if e.l3f is None else e.l3f + 0.5,
                corner1=None if e.corner1 is None else n + 1 - e.corner1,
                odds=None if e.odds is None else e.odds * 2,
            )
        )
    return replace(race, entries=tuple(entries))


def test_no_run_of_the_decision_day_or_later_is_ever_used(data: Path) -> None:
    build_concept(FORM, "T-3", 2004)
    before = store(data, "T-3")
    # every run on SAT or later changes: the spine races' own results, the background, H9's
    # and H10's NAR runs, H1's later run; H10's NAR run and H1's own R1 row are removed
    races = []
    for race in all_races():
        if race is H10_SAT:
            continue
        if race.day >= SAT:
            if race.race_id == R1:
                race = replace(race, entries=tuple(e for e in race.entries if e.horse_id != H1))
            race = altered(race)
        races.append(race)
    write_runs(data, races)
    build_concept(FORM, "T-3", 2004)
    after = store(data, "T-3")
    for k, row in before.items():
        if syn.day_of_key(k) != SAT:
            continue
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], after[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column, a, b)
    # the change is seen the next day: H9's SAT run, a winner before, is last now
    assert before[(R4, H9)]["last1_finish_pct"] == 0.0
    assert after[(R4, H9)]["last1_finish_pct"] == pytest.approx(1.0)


def test_a_holdout_days_run_is_never_a_prior_run(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn.stand_in(monkeypatch, {SAT})
    build_concept(FORM, "T-3", 2004)
    rows = store(data, "T-3")
    assert set(rows) == {(R4, H9)}  # SAT's rows are never built
    expected = {
        "last1_is_jra": 1.0, "last1_finish_pct": 1.0, "last1_ln_odds": math.log(30.0),
        "days_since_last_run": 28.0,
        **{f"last2_{item}": Miss() for item in ITEMS},
    }  # fmt: skip
    assert_row(rows[(R4, H9)], expected, "H9 with SAT held")


def test_a_held_day_inside_a_horses_form_is_skipped(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = P3.day  # H1's third-last run
    syn.stand_in(monkeypatch, {held})
    build_concept(FORM, "T-3", 2004)
    row = store(data, "T-3")[(R1, H1)]
    fig = oracle(data, held={held})
    market = {P1: 0.25, P2: 0.0, P5: 0.0, P6: 0.0, P7: 0.5}
    expected = {
        "last1_finish_pct": 0.25, "last2_finish_pct": 0.0,
        "last3_finish_pct": 0.0, "last3_is_jra": 0.0, "last3_ln_odds": Miss(NOT_PUB),
        "last3_margin_s": 0.0, "last3_figure": fig[key(P4, H1)],
        "last4_is_jra": 1.0, "last4_ln_odds": math.log(2.5), "last4_figure": fig[key(P5, H1)],
        "last5_finish_pct": 0.75, "last5_margin_s": 0.8, "last5_margin_lengths": 4.0,
        "last5_ln_odds": math.log(9.0), "last5_is_jra": 1.0,
        "figure_best3": max(fig[key(P1, H1)], fig[key(P2, H1)], fig[key(P4, H1)]),
        "form_vs_market_decayed": decayed(((r.day, x) for r, x in market.items()), SAT),
        "days_since_last_run": 20.0,
    }  # fmt: skip
    assert_row(row, expected, "H1 with p3's day held")


# ---------------------------------------------------------------------------------------------
# The store, the read API and the live builder
# ---------------------------------------------------------------------------------------------


def test_the_store_file_holds_floats_and_the_read_api_returns_it(built: Built) -> None:
    path = syn.store_path(built.data, FORM, "T-3", 2004)
    schema = pq.read_schema(path)
    for name in ALL_FEATURES:
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)
    stored = syn.by_key(pq.read_table(path).to_pandas())
    read = syn.by_key(read_features(FORM, "T-3", years=[2004]))
    assert set(read) == set(stored)
    for k, row in stored.items():
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], read[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column)


@pytest.mark.parametrize(
    ("day", "decision"), [(SAT, "T-3"), (SAT, "T-10"), (SUN, "T-3"), (SUN, "T-10")]
)
def test_the_form_live_builder_agrees_with_history(built: Built, day: date, decision: str) -> None:
    report = parity(FORM, day, {"card": card_of(built.data, day)}, decision=decision)
    assert report.status == "parity", report


def test_form_live_rows_match_the_days_card(built: Built) -> None:
    live = form.CONCEPT.live({"card": card_of(built.data, SAT)}, "T-3")
    got = sorted(zip(live["race_id"].astype(str), live["horse_id"].astype(str), strict=True))
    assert got == sorted(s.key for s in STARTERS if s.day == SAT)
    by = syn.by_key(live)
    assert_row(by[(R2, H5)], {"third_up": 1.0, "race_projected_pace": 2 / 3}, "live")
