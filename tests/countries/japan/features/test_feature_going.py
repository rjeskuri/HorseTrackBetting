"""Ticket #1276: the concept `going` (docs/feature-spec.md 2.5 "Going and weather", the going and
day-of-year part; rules 1.1 to 1.5) in the feature store. The weather features moved to #1283 by
the owner's split of 2026-12-07.

Contract pinned here (the coder follows it):

- `features.going` declares `NAME = "going"` and `CONCEPT` (a `registry.Concept` with
  `fill=Fill.FOLD_MEAN`, the owner's wave-3 rule of 2026-12-07), registered in
  `registry.default_registry()` after `pedigree` and `attributes`; history builder
  `history(year, decision, spine)` and live builder `live({"card": <the day's spine rows>},
  decision)`, one function as in `pedigree`. Module constants: `HALF_LIFE_DAYS` and
  `PRIOR_STARTS` (the horse's going record, decayed and shrunk as in `pedigree`).
- Owner rule (a) of 2026-12-07: no race-level column. The going and the day of year enter only as
  products with a runner trait, so every declared feature varies within at least one race of the
  fixture.

The decision time d is post_utc minus 3 or 10 minutes. Race terms (one value per race):

- `going_off`: 1 when the current race's going (`card_going.going`) is in the off group of
  `pedigree.GOING_GROUPS` (GOOD TO YIELDING, SOFT, HEAVY), 0 for GOOD; it counts only where
  `card_going_avail_utc` is at or before d. `not_published` without a published going
  (`has_card_going` 0, a null or unknown going), `not_yet_available` while the stamp is after d.
- The day of year: theta = 2 pi (day of year of race_date - 1) / (days in its year), so 1 January
  is theta = 0 and 31 December one day short of 2 pi: the two are adjacent. Never missing.

Runner traits:

- `horse_going_ae` / `horse_going_starts` (new, and stored as features: the record is selected by
  the announced going, so it already is the going x horse crossing). The current race's cell is
  (surface, going group) (owner, 2026-12-07): the surface from `card`, the going as above. S = the
  horse's own non-scratched JRA starts (jurisdiction "jra") known at d (runs.avail_utc at or
  before d, so never its current race nor any race of its day or later), holdout days dropped in
  the scan, whose runs row has the cell's surface and going group. A start weighs w = 0.5 ** (days
  from its race date to the row's / HALF_LIFE_DAYS); Yp = sum w*win and Ep = sum w*q over S's
  priced starts (q = (1/win_odds) / the sum of 1/win_odds over its race's priced non-scratched
  rows, as in `pedigree`); m_win = the population's weighted win rate over every JRA start in the
  cell known at d. `horse_going_ae` = (Yp + K m_win) / (Ep + K m_win), K = PRIOR_STARTS;
  `horse_going_starts` = the count of S (a start without a price counts here, never in A/E). No
  start in S (a true debut too): (1.0, 0). The going's reason while the going is missing, else
  `history_absent` for an unset horse_id (all zeros).
- `sire_ae`: `pedigree`'s sire record in the current race's cell (surface, distance band, going
  group): pedigree's value and reason for the row at d, reused, never rebuilt, never stored again.
- `age_months`, `sex_female`, `sex_gelding` (`attributes`): its value and reason for the row at d.

Features (float64): `horse_going_ae`, `horse_going_starts`; `going_off_x_horse_going_ae`,
`going_off_x_sire_ae`; `doy_<sin|cos>_x_<age_months|sex_female|sex_gelding>` (sin theta, cos
theta). A product is NaN when a factor is: with the race term's reason when the race term is
missing, else the trait's. Each product declares its race term's reasons and its trait's declared
reasons.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there), written by `going_synth` (read
its docstring and `build_world`). Every JRA race has four starters, so every population win rate
is exactly 1/4. The race terms (`GOING_OFF`) and the horses' records (`records`) are worked out by
hand from those rows; the neighbour traits are read from the neighbour concepts' own stores, built
first, and anchored by hand where a test relies on their value.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import going
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Fill, Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import going_synth as gs
from going_synth import (
    DEC31,
    HA,
    HB,
    HC,
    HD,
    HE,
    HG,
    HU,
    JAN1,
    R1,
    R2,
    R3,
    R4,
    R6,
    R7,
    SAT,
    TESTED,
)
from pedigree_synth import day_rows

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
GOING = "going"
NEIGHBOURS = ("pedigree", "attributes")
YEAR = 2004
RECORD_FEATURES = ("horse_going_ae", "horse_going_starts")
PRODUCTS = {
    "going_off_x_horse_going_ae": ("going_off", "horse_going_ae"),
    "going_off_x_sire_ae": ("going_off", "sire_ae"),
    **{
        f"doy_{f}_x_{trait}": (f"doy_{f}", trait)
        for f in ("sin", "cos")
        for trait in ("age_months", "sex_female", "sex_gelding")
    },
}
ALL_FEATURES = (*RECORD_FEATURES, *PRODUCTS)
TRAIT_CONCEPT = {
    "sire_ae": "pedigree",
    "age_months": "attributes",
    "sex_female": "attributes",
    "sex_gelding": "attributes",
}
ABSENT = Reason.HISTORY_ABSENT.value
NOT_PUB, NOT_YET = Reason.NOT_PUBLISHED.value, Reason.NOT_YET_AVAILABLE.value
TERM_REASONS = {
    "going_off": {Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE},
    "doy_sin": set(),
    "doy_cos": set(),
}
TRAIT_INPUT = {  # an input of a product names its trait's concept or the block it comes from
    "horse_going_ae": ("runs",),
    "sire_ae": ("pedigree",),
    "age_months": ("attributes", "horse_static"),
    "sex_female": ("attributes", "card"),
    "sex_gelding": ("attributes", "card"),
}


@dataclass(frozen=True)
class Miss:
    reason: str


# `going_off` of the tested races, from going_synth's card_going rows (JST wall clock; a going
# counts once its card_going_avail_utc is at or before d):
GOING_OFF: dict[tuple[str, str], float | Miss] = {}
for _decision in DECISIONS:
    GOING_OFF[(R1, _decision)] = 1.0  # SOFT stamped 14:05: before T-10 (14:55) and T-3 (15:02)
    GOING_OFF[(R2, _decision)] = 0.0  # GOOD stamped 11:30: before 12:20 and 12:27
    GOING_OFF[(R4, _decision)] = Miss(NOT_PUB)  # no going published
    GOING_OFF[(R6, _decision)] = 0.0  # GOOD stamped 11:00
    GOING_OFF[(R7, _decision)] = 0.0  # GOOD stamped 11:00
GOING_OFF[(R3, "T-3")] = 1.0  # SOFT stamped 10:57: exactly T-3, so it counts
GOING_OFF[(R3, "T-10")] = Miss(NOT_YET)  # after T-10 (10:50)


# ---------------------------------------------------------------------------------------------
# The contract, applied by hand
# ---------------------------------------------------------------------------------------------


def weight(start_day: date, today: date) -> float:
    return 0.5 ** ((today - start_day).days / going.HALF_LIFE_DAYS)


def shrunk_ae(starts: Sequence[tuple[date, int, float | None]], today: date = SAT) -> float:
    """(Yp + K/4) / (Ep + K/4) over (race date, win, q or None) starts: m_win is 1/4 here."""
    k_m = going.PRIOR_STARTS * 0.25
    yp = sum(weight(day, today) * win for day, win, q in starts if q is not None)
    ep = sum(weight(day, today) * q for day, win, q in starts if q is not None)
    return (yp + k_m) / (ep + k_m)


# HA's starts in R1's cell (turf, off): HA1 (turf HEAVY, won at 7.5), HA3 (turf SOFT, no price),
# HA5 (turf GOOD TO YIELDING, 4th at 5.0); not HA2 (good), HAN (NAR), HA4 (dirt), nor R1 itself.
HA_CELL = ((gs.HA1_DAY, 1, 1 / 6), (gs.HA3_DAY, 0, None), (gs.HA5_DAY, 0, 1 / 4))


def records() -> dict[tuple[str, str], tuple[float, float]]:
    """(horse_going_ae, horse_going_starts) of the named runners of the tested races where the
    going is known; every filler is a true debut, (1.0, 0)."""
    return {
        (R1, HA): (shrunk_ae(HA_CELL), 3.0),
        (R1, HB): (1.0, 0.0),  # its turf GOOD win and dirt HEAVY win are other cells
        (R1, HC): (1.0, 0.0),  # a true debut
        (R2, HE): (shrunk_ae([(gs.HE1_DAY, 0, 1 / 2)]), 1.0),  # (dirt, good): 2nd at 2.5
        (R3, HD): (shrunk_ae([(gs.HD1_DAY, 1, 1 / 2)]), 1.0),  # (turf, off): won at 2.5
        (R6, HG): (1.0, 0.0),  # a true debut
        (R7, HG): (shrunk_ae([(JAN1, 1, 1 / 4)], DEC31), 1.0),  # R6's win, 365 days back
    }


def record_of(race_id: str, horse_id: str, decision: str) -> tuple[float | Miss, float | Miss]:
    term = GOING_OFF[(race_id, decision)]
    if isinstance(term, Miss):
        return term, term
    if horse_id == HU:
        return Miss(ABSENT), Miss(ABSENT)
    return records().get((race_id, horse_id), (1.0, 0.0))


def theta(day: date) -> float:
    days = 366 if calendar.isleap(day.year) else 365
    return 2 * math.pi * (day.timetuple().tm_yday - 1) / days


def trait_of(row: dict, name: str) -> float | Miss:
    value = row[name]
    return Miss(row[name + "__reason"]) if syn.isnull(value) else float(value)


def expected_row(
    key: tuple[str, str], decision: str, neighbours: dict[str, dict]
) -> dict[str, float | Miss]:
    race_id, horse_id = key
    angle = theta(syn.day_of_key(key))
    terms: dict[str, float | Miss] = {
        "going_off": GOING_OFF[(race_id, decision)],
        "doy_sin": math.sin(angle),
        "doy_cos": math.cos(angle),
    }
    ae, starts = record_of(race_id, horse_id, decision)
    traits = {"horse_going_ae": ae}
    for trait, concept in TRAIT_CONCEPT.items():
        traits[trait] = trait_of(neighbours[concept][key], trait)
    out: dict[str, float | Miss] = {"horse_going_ae": ae, "horse_going_starts": starts}
    for name, (term, trait) in PRODUCTS.items():
        t, x = terms[term], traits[trait]
        if isinstance(t, Miss):
            out[name] = t
        elif isinstance(x, Miss):
            out[name] = x
        else:
            out[name] = t * x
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


def race_constant(frame: pd.DataFrame, names: Iterable[str]) -> list[str]:
    """The columns among `names` whose present values never differ within any race."""
    out = []
    for name in names:
        values = frame[["race_id", name]].dropna()
        spread = values.groupby("race_id")[name].agg(lambda s: s.max() - s.min())
        if not (spread > 1e-12).any():
            out.append(name)
    return out


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    data: Path
    world: gs.World


def build_all(decision: str) -> None:
    """The neighbour concepts first (whose values the expectations read), then going."""
    for concept in (*NEIGHBOURS, GOING):
        build_concept(concept, decision, YEAR)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    """The world written once and every concept built for 2004 at T-3 and T-10."""
    root = (tmp_path_factory.mktemp("going") / "data").resolve()
    root.mkdir()
    the_world = gs.build_world()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        gs.write_world(root, the_world)
        for decision in DECISIONS:
            build_all(decision)
        yield Built(root, the_world)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of the world's files for a test that changes them."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    gs.write_world(root, gs.build_world())
    return root


def store(data: Path, concept: str, decision: str) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, concept, decision, YEAR))


def neighbours(data: Path, decision: str) -> dict[str, dict]:
    return {c: store(data, c, decision) for c in NEIGHBOURS}


# ---------------------------------------------------------------------------------------------
# The registry and the fill (the definition of done)
# ---------------------------------------------------------------------------------------------


def test_the_registry_declares_going_with_fold_mean_and_every_crossing() -> None:
    reg = default_registry()
    names = list(reg.concepts())
    assert GOING in names, names
    for before in NEIGHBOURS:
        assert names.index(GOING) > names.index(before), names
    assert going.NAME == GOING and reg.concept(GOING) is going.CONCEPT
    assert going.CONCEPT.fill is Fill.FOLD_MEAN
    assert callable(going.CONCEPT.history) and callable(going.CONCEPT.live)
    declared = {f.name: f for f in going.CONCEPT.features}
    missing = [n for n in ALL_FEATURES if n not in declared]
    assert not missing, missing
    record_reasons = {Reason.HISTORY_ABSENT, Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE}
    for name in RECORD_FEATURES:
        f = declared[name]
        assert record_reasons <= f.reasons, (name, f.reasons)
        assert any("runs" in i for i in f.inputs) and any("card_going" in i for i in f.inputs), (
            name, f.inputs,
        )  # fmt: skip
    for name, (term, trait) in PRODUCTS.items():
        f = declared[name]
        trait_reasons = declared[trait].reasons if trait in declared else reg.feature(trait).reasons
        need = TERM_REASONS[term] | trait_reasons
        assert need <= f.reasons, (name, sorted(r.value for r in need - f.reasons))
        if term == "going_off":
            assert any("card_going" in i for i in f.inputs), (name, f.inputs)
        assert any(s in i for s in TRAIT_INPUT[trait] for i in f.inputs), (name, f.inputs)
    assert 0 < going.HALF_LIFE_DAYS <= 3650
    assert 0 < going.PRIOR_STARTS <= 200


@pytest.mark.parametrize("decision", DECISIONS)
def test_every_declared_feature_varies_within_a_race(built: Built, decision: str) -> None:
    # race-level facts cancel in the within-race conditional logit (owner, 2026-12-07)
    frame = syn.read_store(built.data, GOING, decision, YEAR)
    names = [f.name for f in going.CONCEPT.features]
    assert set(ALL_FEATURES) <= set(names) <= set(frame.columns), names
    constant = race_constant(frame, names)
    assert not constant, constant
    # the check can fail: a race-level column (one value per race, NaN on some rows) and a column
    # that is never present are both caught, while a runner-level one is not
    per_race = frame.groupby("race_id")["horse_going_ae"].transform("max")
    control = frame.assign(
        race_level=per_race.where(np.arange(len(frame)) % 3 != 0), never=float("nan")
    )
    assert race_constant(control, ["race_level", "never", "horse_going_ae"]) == [
        "race_level",
        "never",
    ]


# ---------------------------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_every_row_of_the_tested_races_follows_the_contract(built: Built, decision: str) -> None:
    rows = store(built.data, GOING, decision)
    near = neighbours(built.data, decision)
    keys = [k for k in rows if k[0] in TESTED]
    assert len(keys) == 4 * len(TESTED), keys
    for key in keys:
        assert_row(rows[key], expected_row(key, decision, near), (decision, key))


def test_the_horse_going_record_is_decayed_shrunk_ae_in_the_surface_and_going_group(
    built: Built,
) -> None:
    k_m = going.PRIOR_STARTS * 0.25
    w1, w5 = weight(gs.HA1_DAY, SAT), weight(gs.HA5_DAY, SAT)
    expected = (w1 + k_m) / (w1 / 6 + w5 / 4 + k_m)
    raw = w1 / (w1 / 6 + w5 / 4)
    undecayed = (1 + k_m) / (1 / 6 + 1 / 4 + k_m)
    for decision in DECISIONS:
        rows = store(built.data, GOING, decision)
        ha = rows[(R1, HA)]
        assert ha["horse_going_ae"] == pytest.approx(expected, rel=1e-9), decision
        # the unpriced HA3 counts; HAN (NAR), HA2 (good) and HA4 (dirt) do not
        assert ha["horse_going_starts"] == 3.0
        # the fixture can tell: shrunk towards 1 from the raw ratio, and decayed
        assert min(raw, 1.0) < ha["horse_going_ae"] < max(raw, 1.0)
        assert abs(ha["horse_going_ae"] - undecayed) > 1e-9
        # no start in the cell: the prior, exposure 0 (other cells only; a true debut)
        assert_row(rows[(R1, HB)], {"horse_going_ae": 1.0, "horse_going_starts": 0.0}, "HB")
        assert_row(rows[(R1, HC)], {"horse_going_ae": 1.0, "horse_going_starts": 0.0}, "HC")
        # the unset horse_id's own win at HU1 never makes a record
        assert_row(rows[(R1, HU)], {"horse_going_ae": Miss(ABSENT),
                                    "horse_going_starts": Miss(ABSENT)}, "HU")  # fmt: skip
        # a lost start on dirt GOOD: below 1
        w = weight(gs.HE1_DAY, SAT)
        assert_row(rows[(R2, HE)], {"horse_going_ae": k_m / (w / 2 + k_m),
                                    "horse_going_starts": 1.0}, "HE")  # fmt: skip
    # 31 December reads the 1 January win in (turf, good), 365 days back
    w = weight(JAN1, DEC31)
    assert_row(store(built.data, GOING, "T-3")[(R7, HG)],
               {"horse_going_ae": (w + k_m) / (w / 4 + k_m), "horse_going_starts": 1.0},
               "HG")  # fmt: skip


def test_the_going_counts_only_once_announced_at_the_decision_time(built: Built) -> None:
    late, early = store(built.data, GOING, "T-3"), store(built.data, GOING, "T-10")
    w = weight(gs.HD1_DAY, SAT)
    k_m = going.PRIOR_STARTS * 0.25
    hd = (w + k_m) / (w / 2 + k_m)
    # R3's going is stamped 10:57: after T-10 (10:50), exactly at T-3 (10:57), which counts
    assert_row(late[(R3, HD)], {"horse_going_ae": hd, "horse_going_starts": 1.0,
                                "going_off_x_horse_going_ae": hd}, "R3 T-3")  # fmt: skip
    going_features = ["horse_going_ae", "horse_going_starts", "going_off_x_horse_going_ae",
                      "going_off_x_sire_ae"]  # fmt: skip
    r3 = [k for k in early if k[0] == R3]
    assert len(r3) == 4, r3
    for key in r3:
        assert_row(early[key], {n: Miss(NOT_YET) for n in going_features}, ("R3 T-10", key))
    # R4 publishes no going
    for rows in (late, early):
        r4 = [k for k in rows if k[0] == R4]
        assert len(r4) == 4, r4
        for key in r4:
            assert_row(rows[key], {n: Miss(NOT_PUB) for n in going_features}, ("R4", key))
    # a GOOD going: the off crossing is a real 0
    assert_row(late[(R2, HE)], {"going_off_x_horse_going_ae": 0.0}, "R2 good")


def test_the_sire_record_is_pedigrees_cell_reused_not_rebuilt(built: Built) -> None:
    for decision in DECISIONS:
        rows, ped = store(built.data, GOING, decision), store(built.data, "pedigree", decision)
        sire = {h: ped[(R1, h)]["sire_ae"] for h in (HA, HB, HC)}
        # the fixture can tell a rebuild: SA's cell is not the prior, and differs for HA and HC
        # (leave-one-out), SB has no other offspring; O1's band-2 win sits in another cell
        assert sire[HA] != pytest.approx(1.0) and sire[HB] == 1.0
        assert sire[HC] != pytest.approx(sire[HA])
        for h in (HA, HB, HC):
            assert rows[(R1, h)]["going_off_x_sire_ae"] == pytest.approx(sire[h], rel=1e-9)
        # pedigree's own reason carries over (the unset horse has no pedigree)
        assert_row(rows[(R1, HU)], {"going_off_x_sire_ae": Miss(ABSENT)}, "HU")
        # a GOOD going: a real 0 where the sire has a record (SE: the prior, no other offspring)
        assert ped[(R2, HE)]["sire_ae"] == 1.0
        assert_row(rows[(R2, HE)], {"going_off_x_sire_ae": 0.0}, "R2 HE")


def test_the_day_of_year_is_cyclic_and_crossed_with_age_and_sex(built: Built) -> None:
    rows = store(built.data, GOING, "T-3")
    sat = 2 * math.pi * 156 / 366  # 5 June 2004 is day 157 of a leap year
    dec31 = 2 * math.pi * 365 / 366
    # HB, a mare of 37 months, on SAT; HC a gelding
    assert_row(rows[(R1, HB)], {
        "doy_sin_x_age_months": math.sin(sat) * 37, "doy_cos_x_age_months": math.cos(sat) * 37,
        "doy_sin_x_sex_female": math.sin(sat), "doy_cos_x_sex_female": math.cos(sat),
        "doy_sin_x_sex_gelding": 0.0, "doy_cos_x_sex_gelding": 0.0,
    }, "R1 HB")  # fmt: skip
    assert_row(rows[(R1, HC)], {"doy_sin_x_sex_gelding": math.sin(sat),
                                "doy_cos_x_sex_gelding": math.cos(sat),
                                "doy_cos_x_sex_female": 0.0}, "R1 HC")  # fmt: skip
    # HG, a mare: 36 months on 1 January (theta 0), 48 on 31 December
    jan, dec = rows[(R6, HG)], rows[(R7, HG)]
    assert_row(
        jan,
        {
            "doy_sin_x_age_months": 0.0,
            "doy_cos_x_age_months": 36.0,
            "doy_sin_x_sex_female": 0.0,
            "doy_cos_x_sex_female": 1.0,
        },
        "JAN1",
    )
    assert_row(dec, {"doy_sin_x_age_months": math.sin(dec31) * 48,
                     "doy_cos_x_age_months": math.cos(dec31) * 48,
                     "doy_sin_x_sex_female": math.sin(dec31),
                     "doy_cos_x_sex_female": math.cos(dec31)}, "DEC31")  # fmt: skip
    # the two ends of the year are neighbours; mid-year is the other side of the circle
    assert abs(dec["doy_sin_x_sex_female"] - jan["doy_sin_x_sex_female"]) < 0.02
    assert abs(dec["doy_cos_x_sex_female"] - jan["doy_cos_x_sex_female"]) < 0.001
    assert rows[(R1, HB)]["doy_cos_x_sex_female"] < -0.8
    assert_row(rows[(R1, HU)], {"doy_sin_x_age_months": Miss(ABSENT)}, "HU")


# ---------------------------------------------------------------------------------------------
# Availability over history (the definition of done's tests)
# ---------------------------------------------------------------------------------------------


def test_no_result_of_the_race_day_or_later_counts_its_own_race_included(
    built: Built, data: Path
) -> None:
    before = store(built.data, GOING, "T-3")
    # every race on SAT or later changes its result (R1 is HA's own race), and a later race in
    # R1's surface and in R7's cell (turf, good) is added
    base = gs.build_world()
    events = [gs.reversed_results(ev) if ev.day >= SAT else ev for ev in base.events]
    later = gs.later_race()
    gs.write_world(data, replace(base, events=(*events, later)))
    build_all("T-3")
    after = store(data, GOING, "T-3")
    new_keys = {(later.race_id, e.horse_id) for e in later.race.entries}
    assert set(after) == set(before) | new_keys
    sat_keys = [k for k in before if syn.day_of_key(k) == SAT]
    assert len(sat_keys) == 16, sat_keys
    for key in sat_keys:
        row = before[key]
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], after[key][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (key, column, a, b)
    # the rebuild did read the new results: 31 December now sees HG's win of the later race too
    assert before[(R7, HG)]["horse_going_starts"] == 1.0
    assert after[(R7, HG)]["horse_going_starts"] == 2.0


def test_holdout_days_runs_are_dropped_from_the_going_record(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn.stand_in(monkeypatch, {gs.HA1_DAY})
    build_all("T-3")
    rows = store(data, GOING, "T-3")
    k_m = going.PRIOR_STARTS * 0.25
    w5 = weight(gs.HA5_DAY, SAT)
    # HA1 (HA's only win in the cell) is held: HA3 (no price) and HA5 remain
    assert_row(rows[(R1, HA)], {"horse_going_ae": k_m / (w5 / 4 + k_m),
                                "horse_going_starts": 2.0}, "HA held")  # fmt: skip


# ---------------------------------------------------------------------------------------------
# The store, the read side and the live builder
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_the_store_holds_floats_and_the_live_builder_agrees_with_history(
    built: Built, decision: str
) -> None:
    path = syn.store_path(built.data, GOING, decision, YEAR)
    schema = pq.read_schema(path)
    for f in going.CONCEPT.features:
        assert schema.field(f.name).type == pa.float64(), (f.name, schema.field(f.name).type)
    card = day_rows(built.data, SAT).to_pandas()
    report = parity(GOING, SAT, {"card": card}, decision=decision)
    assert report.status == "parity", report
