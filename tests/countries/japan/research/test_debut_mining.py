"""Ticket #827: the debut and maiden pack, the form member `debut_v1` (epic #790, owner's
decision 4).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.debut_mining``:

``debut_features(card, history, *, race_date, at, pedigree, mining_versions=None, prior=AE_PRIOR,
...) -> pd.DataFrame``

- ``card``: one row per runner of the race day's races, with race_id, race_date (a
  ``datetime.date``), horse_id, horse_no, surface (``"turf"`` or ``"dirt"``), distance_m,
  race_class (``"DEBUT"`` or ``"MAIDEN"``), trainer_code and post_utc (an aware UTC timestamp).
- ``history``: the form history, one row per run in the columns of the frame's ``runs`` block
  (#907): horse_id, race_id, race_date (a ``datetime.date``), jurisdiction (``"jra"``, ``"nar"``,
  ``"overseas"``), surface, distance_m, race_class, trainer_code, finish_pos, win_odds (NaN for a
  NAR or overseas run) and is_scratched. Rows come in any order and include runs on and after
  ``race_date``.
- ``pedigree``: one row per horse (the runners' and the history's), with horse_id, sire_id,
  dam_id, dam_sire_id (``horse_pedigree``'s ids, None when unknown) and birth_date (produce's, a
  ``datetime.date``, None when unknown).
- ``at``: the decision time, an aware UTC timestamp.
- ``mining_versions``: JV-Data's DM/TM versions in the shape of
  ``jravan/mining.py``'s ``mining_prediction_versions.parquet`` (#826, ``MINING_PREDICTIONS_SCHEMA``
  read with ``to_pandas``): per (race_id, kind) every version, one per created_utc; a deletion is a
  version with a null horse_no (data_kubun ``"0"``).
- Output: one row per card row, columns race_id, horse_id then every name of ``FEATURES``, which
  includes the names below; with these inputs alone the call works and returns every column.

  * ``sire_debut_ae``, ``dam_debut_ae``, ``dam_sire_debut_ae``: the debut A/E of the earlier foals
    of the runner's sire, dam and dam sire (the horses whose ``sire_id``, ``dam_id``,
    ``dam_sire_id`` is the runner's), in the card race's surface and distance band. A foal's debut
    is its first run in ``history`` of any jurisdiction (not a race class): a later run is never a
    debut, and a foal that debuted in NAR has no JRA debut. A debut counts only when its race_date
    is before ``race_date`` (a run is known from 00:00 JST of the next day), with no other window.
    The band is ``studies.debut_members.distance_band``'s (edges 1400, 1800, 2200, each inclusive
    above). The A/E is market_form's: (wins + prior) / (sum of q_final + prior) over those debuts,
    q_final the debut's 1/win_odds normalised over its race's priced runs in ``history``, a win
    its finish_pos 1; a debut without a price adds nothing. A cell with no earlier debut is 1.0.
  * ``first_crop_sire``: 1.0 when no foal of the runner's sire in ``pedigree`` was foaled in a
    year before the runner's foaling year (the runner is of its sire's first crop), else 0.0; NaN
    when the runner's sire or birth date is unknown or the runner is not in ``pedigree``. Foals are
    counted whether or not they ever ran; the dam's and dam sire's other foals do not matter.
  * ``dm_time_s``, ``tm_score``: the runner's DM ``value`` and TM ``value`` of the latest version
    of its race and kind with ``created_utc <= at`` (the owner's rule C, as
    ``jravan.mining.mining_at``); NaN when no version qualifies, when the latest that does is a
    deletion, and when the runner's horse_no is not in it. A null created_utc never qualifies.

  Features these tests do not name (the sale price, the owner's and breeder's A/E, age in days, the
  trainer's debut A/E, the workouts before the debut) may take further keyword inputs with
  defaults; the JRDB IDM is a private variant outside ``FEATURES``.

The mining family (``research/mining.py``, #807/#808), as #828's and #830's:

- ``FAMILY == "japan-mining-debut-v1"``, ``MEMBER == "debut_v1"``, ``SEGMENTS == ("DEBUT",
  "MAIDEN")`` (the races the harness frame keeps); ``mining_spec(**overrides) -> MiningSpec``:
  family_id FAMILY, ticket 827, features FEATURES, checkpoints (11, 6), discovery_end 2019-12-31,
  member MEMBER; overrides replace fields.
- ``confirm(frame, spec, discovery, *, registry, out_dir, n_boot=1000) -> mining.Confirmation``:
  ``mining.confirm`` on that spec, its members named ``debut_v1-t<k>`` and
  ``debut_v1-placebo-t<k>``.
- ``horsetrack japan mining debut discover|freeze|confirm``.

Every value is made up (D21); every date is before the holdout start; the data directory is a temp
directory. Expected values are worked out from the test's own tuples (``ref_*``), never by the code
under test.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.jravan.mining import MINING_PREDICTIONS_SCHEMA
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import mining

FAMILY = "japan-mining-debut-v1"
MEMBER = "debut_v1"
MEMBERS = {
    ("real", 11): "debut_v1-t11",
    ("real", 6): "debut_v1-t6",
    ("placebo", 11): "debut_v1-placebo-t11",
    ("placebo", 6): "debut_v1-placebo-t6",
}
NAMED = (
    "sire_debut_ae",
    "dam_debut_ae",
    "dam_sire_debut_ae",
    "first_crop_sire",
    "dm_time_s",
    "tm_score",
)
RACE_DAY = date(2019, 7, 6)
POST_A = pd.Timestamp("2019-07-06 05:25", tz="UTC")  # 14:25 JST
POST_B = pd.Timestamp("2019-07-06 06:40", tz="UTC")
BAND_EDGES = (1400, 1800, 2200)  # debut_members' bands, inclusive above
FILLER_ODDS = (3.0, 6.0)  # the two other runners of every history race


def _module():
    from horsetrack.countries.japan.research import debut_mining

    return debut_mining


def band(distance: float) -> int:
    """The band index of a distance: 0 up to 1400, 1 up to 1800, 2 up to 2200, 3 above."""
    return sum(distance > edge for edge in BAND_EDGES)


# --------------------------------------------------------------------------- synthetic horses

# foal -> (sire, dam, dam sire, foaling year, runs); a run is
# (days before RACE_DAY, surface, distance_m, jurisdiction, win odds or None, finish, race_class)
FOALS = {
    # S1's turf mile: A1 a winning debut, A2 a losing debut at 1800 (the mile's inclusive edge);
    # A2's second run, a win, is no debut
    "A1": ("S1", "D1", "M1", 2015, [(300, "turf", 1600, "jra", 5.0, 1, "DEBUT")]),
    "A2": ("S1", "D2", "M2", 2015, [
        (200, "turf", 1800, "jra", 12.0, 4, "DEBUT"),
        (150, "turf", 1600, "jra", 3.0, 1, "MAIDEN"),
    ]),
    # a late debut in a maiden race at 1400: a debut (first run), in the sprint band
    "A3": ("S1", "D1", "M1", 2016, [(100, "turf", 1400, "jra", 2.5, 1, "MAIDEN")]),
    "A4": ("S1", "D5", "M2", 2016, [(50, "dirt", 1200, "jra", 4.0, 1, "DEBUT")]),
    "A5": ("S1", "D2", "M1", 2017, [(0, "turf", 1600, "jra", 6.0, 1, "DEBUT")]),  # the race day
    "A6": ("S1", "D1", "M2", 2017, [(-20, "turf", 1600, "jra", 2.0, 1, "DEBUT")]),  # later
    # a NAR debut: its JRA run is not a debut
    "A7": ("S1", "D6", "M1", 2015, [
        (400, "dirt", 1200, "nar", None, 1, "NAR"),
        (120, "turf", 1600, "jra", 4.0, 1, "MAIDEN"),
    ]),
    "A8": ("S2", "D1", "M2", 2015, [(250, "turf", 1600, "jra", 8.0, 2, "DEBUT")]),
    "A9": ("S2", "D3", "M1", 2016, [(30, "turf", 2000, "jra", 3.5, 1, "DEBUT")]),
    "A10": ("S2", "D7", "M2", 2016, [(10, "turf", 1600, "jra", 10.0, 1, "DEBUT")]),
    "A11": ("S2", "D3", "M1", 2016, [(5, "turf", 2200, "jra", 7.0, 3, "DEBUT")]),
    "A12": ("S1", "D2", "M2", 2017, [(-1, "dirt", 1200, "jra", 3.0, 1, "DEBUT")]),  # tomorrow
    "A13": ("S2", "D1", "M1", 2017, [(1, "turf", 1600, "jra", 9.0, 1, "DEBUT")]),  # yesterday
    "A14": ("S2", "D7", "M1", 2014, [(470, "turf", 1700, "jra", 2.2, 1, "DEBUT")]),
    "A15": ("S1", "D5", "M2", 2014, [(520, "dirt", 1150, "jra", 15.0, 1, "DEBUT")]),
}  # fmt: skip

# runner -> (race, horse_no, sire, dam, dam sire, foaling year); none of them has run before
RACE_T16 = f"jra:{RACE_DAY.isoformat()}:TOK:01"  # turf 1600, a debut race
RACE_D12 = f"jra:{RACE_DAY.isoformat()}:TOK:02"  # dirt 1200, a maiden race
RACE_T20 = f"jra:{RACE_DAY.isoformat()}:TOK:03"  # turf 2000, a maiden race
RACES = {
    RACE_T16: ("turf", 1600, "DEBUT", POST_A),
    RACE_D12: ("dirt", 1200, "MAIDEN", POST_A + pd.Timedelta(minutes=35)),
    RACE_T20: ("turf", 2000, "MAIDEN", POST_B),
}
RUNNERS = {
    "C1": (RACE_T16, 1, "S1", "D1", "M1", 2017),
    "C2": (RACE_D12, 1, "S1", "D2", "M2", 2017),
    "C3": (RACE_T16, 2, "S2", "D1", "M2", 2017),
    "C4": (RACE_T20, 1, "S2", "D3", "M1", 2017),
    "C5": (RACE_T16, 3, "S3", "D4", "M3", 2017),  # a sire, dam and dam sire with no foal run
    "C6": (RACE_D12, 2, "S2", "D5", "M2", 2017),
}


def card_frame(runners: dict, *, day: date) -> pd.DataFrame:
    rows = []
    for horse, (race, horse_no, *_rest) in runners.items():
        surface, distance, race_class, post = RACES[race]
        shift = pd.Timedelta(days=(day - RACE_DAY).days)
        rows.append(
            {
                "race_id": race.replace(RACE_DAY.isoformat(), day.isoformat()),
                "race_date": day,
                "horse_id": horse,
                "horse_no": horse_no,
                "surface": surface,
                "distance_m": distance,
                "race_class": race_class,
                "trainer_code": f"T{horse_no}",
                "post_utc": post + shift,
            }
        )
    return pd.DataFrame(rows)


def history_frame(foals: dict = FOALS, *, seed: int = 0) -> pd.DataFrame:
    """Every foal's runs, each in its own race with two fillers (their own and only run), in a
    shuffled order."""
    rows = []
    for i, (foal, (*_parents, runs)) in enumerate(foals.items()):
        for j, (off, surface, distance, where, odds, finish, race_class) in enumerate(runs):
            day = RACE_DAY - timedelta(days=off)
            race = f"{where}:{day.isoformat()}:V{i % 7 + 1}:{i:02d}{j}"
            field = [(foal, odds, finish)]
            for f, filler_odds in enumerate(FILLER_ODDS):
                place = 1 + f + (1 if f + 1 >= finish else 0)
                field.append((f"F{foal}_{j}_{f}", filler_odds if odds else None, place))
            for horse, o, place in field:
                rows.append(
                    {
                        "horse_id": horse,
                        "race_id": race,
                        "race_date": day,
                        "jurisdiction": where,
                        "surface": surface,
                        "distance_m": distance,
                        "race_class": race_class,
                        "trainer_code": "T9",
                        "finish_pos": place,
                        "win_odds": math.nan if o is None else float(o),
                        "is_scratched": False,
                    }
                )
    frame = pd.DataFrame(rows)
    order = np.random.default_rng(seed).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


def pedigree_frame(entries: dict[str, tuple]) -> pd.DataFrame:
    """horse -> (sire, dam, dam sire, foaling year or None); a filler's parents are F-horses."""
    rows = [
        {
            "horse_id": horse,
            "sire_id": sire,
            "dam_id": dam,
            "dam_sire_id": dam_sire,
            "birth_date": None if year is None else date(year, 4, 1 + i % 20),
        }
        for i, (horse, (sire, dam, dam_sire, year)) in enumerate(entries.items())
    ]
    return pd.DataFrame(
        rows, columns=["horse_id", "sire_id", "dam_id", "dam_sire_id", "birth_date"]
    )


def full_pedigree() -> pd.DataFrame:
    entries = {foal: tuple(v[:4]) for foal, v in FOALS.items()}
    entries |= {horse: tuple(v[2:6]) for horse, v in RUNNERS.items()}
    for foal, (*_p, runs) in FOALS.items():
        for j in range(len(runs)):
            for f in range(len(FILLER_ODDS)):
                entries[f"F{foal}_{j}_{f}"] = ("FS", "FD", "FM", 2015)
    return pedigree_frame(entries)


def by_horse(features: pd.DataFrame, card: pd.DataFrame) -> dict[str, pd.Series]:
    module = _module()
    assert len(features) == len(card), "one row per card row"
    assert list(features.columns[:2]) == ["race_id", "horse_id"]
    assert set(NAMED) <= set(module.FEATURES), "the tested features are in FEATURES"
    assert list(features.columns[2:]) == list(module.FEATURES)
    assert set(zip(features["race_id"], features["horse_id"], strict=True)) == set(
        zip(card["race_id"], card["horse_id"], strict=True)
    )
    return {row.horse_id: row for _, row in features.iterrows()}


def is_nan(value) -> bool:
    return value is None or pd.isna(value)


# --------------------------------------------------------------------------- reference A/E


def ref_debut_ae(parent: str, runner: str, day: date, prior: float) -> float:
    """The runner's parent's debut A/E in its race's surface and band on `day`, from FOALS alone:
    each foal's first run (any jurisdiction), before `day`, priced, in the cell."""
    column = {"sire": 0, "dam": 1, "dam_sire": 2}[parent]
    race, _no, *parents, _year = RUNNERS[runner]
    surface, distance, _class, _post = RACES[race]
    wins = expected = 0.0
    for sire, dam, dam_sire, _y, runs in FOALS.values():
        if (sire, dam, dam_sire)[column] != parents[column]:
            continue
        off, run_surface, run_distance, _where, odds, finish, _c = max(runs, key=lambda r: r[0])
        debut_day = RACE_DAY - timedelta(days=off)
        if debut_day >= day or odds is None:
            continue
        if run_surface != surface or band(run_distance) != band(distance):
            continue
        q = (1.0 / odds) / (1.0 / odds + sum(1.0 / o for o in FILLER_ODDS))
        expected += q
        wins += 1.0 if finish == 1 else 0.0
    return (wins + prior) / (expected + prior)


def _ae_outputs(shift: int, prior: float, seed: int) -> tuple[dict, date]:
    day = RACE_DAY + timedelta(days=shift)
    card = card_frame(RUNNERS, day=day)
    post = card["post_utc"].min()
    out = _module().debut_features(
        card,
        history_frame(seed=seed),
        race_date=day,
        at=post - pd.Timedelta(minutes=11),
        pedigree=full_pedigree(),
        prior=prior,
    )
    return by_horse(out, card), day


# --------------------------------------------------------------------------- DoD 1: time-limited


@pytest.mark.parametrize("prior", [1.0, 4.0])
@pytest.mark.parametrize("shift", [-120, 0, 3, 100])
def test_sire_debut_ae_uses_only_earlier_foals_runs(shift, prior):
    """sire_debut_ae reads the debuts of the sire's foals strictly before the race day, in the
    race's surface and band: a foal debuting on the day, tomorrow or later is not read, nor a
    foal's second run, nor a JRA run after a NAR debut; on four race days over one history."""
    out, day = _ae_outputs(shift, prior, seed=shift + 200)
    for runner in RUNNERS:
        expected = ref_debut_ae("sire", runner, day, prior)
        assert out[runner]["sire_debut_ae"] == pytest.approx(expected), (runner, shift, prior)

    if shift == 0 and prior == 1.0:  # by hand: S1's turf mile is A1's win and A2's loss
        q1 = 0.2 / (0.2 + 1 / 3 + 1 / 6)
        q2 = (1 / 12) / (1 / 12 + 1 / 3 + 1 / 6)
        assert out["C1"]["sire_debut_ae"] == pytest.approx((1 + 1) / (q1 + q2 + 1))
        assert out["C1"]["sire_debut_ae"] == pytest.approx(1.4)
        assert out["C5"]["sire_debut_ae"] == pytest.approx(1.0)  # no foal: the prior's value
    if shift == 3:  # A12 (two days before the new race day) now counts for S1's dirt sprint
        before = ref_debut_ae("sire", "C2", RACE_DAY, prior)
        assert out["C2"]["sire_debut_ae"] != pytest.approx(before)
    seen = {round(float(out[r]["sire_debut_ae"]), 9) for r in RUNNERS}
    assert len(seen) >= 3, "the cells differ"


def test_a_future_foal_run_never_moves_the_sire_dam_or_dam_sire_ae():
    """The same card with every run on or after the race day dropped from the history, or with a
    winning debut added for each parent tomorrow: the three debut A/Es do not move. A winning debut
    added yesterday moves each of them."""
    module = _module()
    card = card_frame(RUNNERS, day=RACE_DAY)
    at = POST_A - pd.Timedelta(minutes=6)
    names = ("sire_debut_ae", "dam_debut_ae", "dam_sire_debut_ae")

    def run(foals: dict) -> dict:
        entries = {foal: tuple(v[:4]) for foal, v in foals.items()}
        entries |= {horse: tuple(v[2:6]) for horse, v in RUNNERS.items()}
        for foal, (*_p, runs) in foals.items():
            for j in range(len(runs)):
                for f in range(len(FILLER_ODDS)):
                    entries[f"F{foal}_{j}_{f}"] = ("FS", "FD", "FM", 2015)
        out = module.debut_features(
            card, history_frame(foals, seed=3), race_date=RACE_DAY, at=at,
            pedigree=pedigree_frame(entries), prior=2.0,
        )  # fmt: skip
        rows = by_horse(out, card)
        return {(h, n): float(rows[h][n]) for h in RUNNERS for n in names}

    base = run(FOALS)
    past_only = {foal: (*v[:4], [r for r in v[4] if r[0] > 0]) for foal, v in FOALS.items()}
    past_only = {foal: v for foal, v in past_only.items() if v[4]}
    assert run(past_only) == pytest.approx(base)

    def plus(off: int) -> dict:  # a winning turf-mile debut for C1's sire, dam and dam sire
        return FOALS | {
            "Z1": ("S1", "D1", "M1", 2017, [(off, "turf", 1600, "jra", 4.0, 1, "DEBUT")])
        }

    assert run(plus(-1)) == pytest.approx(base)
    assert run(plus(0)) == pytest.approx(base)
    moved = run(plus(1))
    for name in names:
        assert moved[("C1", name)] > base[("C1", name)], name
    assert moved[("C2", "sire_debut_ae")] == pytest.approx(base[("C2", "sire_debut_ae")])


@pytest.mark.parametrize("parent", ["dam", "dam_sire"])
@pytest.mark.parametrize("shift", [-120, 0, 3, 100])
def test_dam_and_dam_sire_debut_ae_use_only_earlier_foals_runs(parent, shift):
    """dam_debut_ae and dam_sire_debut_ae: the same rule over the dam's foals and the dam sire's
    daughters' foals."""
    out, day = _ae_outputs(shift, 1.5, seed=shift + 207)  # a non-negative seed for every shift
    for runner in RUNNERS:
        expected = ref_debut_ae(parent, runner, day, 1.5)
        assert out[runner][f"{parent}_debut_ae"] == pytest.approx(expected), (runner, parent)
    if shift == 0 and parent == "dam":  # by hand: D1's turf mile is A1's win, A8's loss, A13's win
        q = [(1 / o) / (1 / o + 1 / 3 + 1 / 6) for o in (5.0, 8.0, 9.0)]
        assert out["C1"]["dam_debut_ae"] == pytest.approx((2 + 1.5) / (sum(q) + 1.5))
        assert out["C3"]["dam_debut_ae"] == pytest.approx(out["C1"]["dam_debut_ae"])


# --------------------------------------------------------------------------- the first-crop flag

# horse -> (sire, dam, dam sire, foaling year)
CROPS = {
    "N1": ("SN", "DA", "MA", 2017),  # SN's first crop is 2017
    "N2": ("SN", "DB", "MB", 2017),  # never runs
    "N3": ("SN", "DC", "MA", 2018),  # SN's second crop
    "N4": ("SN", "DD", "MB", 2019),
    "O0": ("SO", "DE", "MA", 2014),  # SO's first crop: never ran anywhere
    "O1": ("SO", "DF", "MB", 2017),
    "P1": ("SP", "DG", "MA", 2016),  # SP: first crop 2016
    "P2": ("SP", "DH", "MB", 2016),
    "P3": ("SP", "DA", "MA", 2017),
    "X0": ("SO", "DX", "MA", 2012),  # X1's dam has an older foal by another sire
    "X1": ("SN", "DX", "SO", 2017),  # dam sire SO, an old sire: not the sire
    "U1": (None, "DU", "MU", 2017),  # no sire
    "U3": ("SN", "DV", "MV", None),  # no birth date
}
FIRST_CROP = {"N1": 1.0, "N3": 0.0, "O1": 0.0, "P1": 1.0, "P2": 1.0, "P3": 0.0, "X1": 1.0}
UNKNOWN_CROP = ("U1", "U2", "U3")  # U2 is not in the pedigree


@pytest.mark.parametrize("day", [date(2019, 7, 6), date(2020, 6, 27)])
def test_first_crop_sire_flag(day):
    """first_crop_sire is 1 for a runner of its sire's earliest foaling year in the pedigree
    (whether the earlier foals ran or not, whatever its dam's or dam sire's other foals), 0 for a
    later crop of the same sire, NaN without a sire or a birth date."""
    module = _module()
    runners = [*FIRST_CROP, *UNKNOWN_CROP]
    races = list(RACES)
    card = pd.DataFrame(
        [
            {
                "race_id": races[i % 3].replace(RACE_DAY.isoformat(), day.isoformat()),
                "race_date": day,
                "horse_id": horse,
                "horse_no": 1 + i // 3,
                "surface": RACES[races[i % 3]][0],
                "distance_m": RACES[races[i % 3]][1],
                "race_class": RACES[races[i % 3]][2],
                "trainer_code": "T1",
                "post_utc": pd.Timestamp(f"{day.isoformat()} 05:25", tz="UTC"),
            }
            for i, horse in enumerate(runners)
        ]
    )
    pedigree = pd.concat([full_pedigree(), pedigree_frame(CROPS)], ignore_index=True)
    out = by_horse(
        module.debut_features(
            card,
            history_frame(seed=day.year),
            race_date=day,
            at=pd.Timestamp(f"{day.isoformat()} 05:14", tz="UTC"),
            pedigree=pedigree.sample(frac=1.0, random_state=day.year),
        ),
        card,
    )
    for horse, expected in FIRST_CROP.items():
        assert out[horse]["first_crop_sire"] == pytest.approx(expected), horse
    for horse in UNKNOWN_CROP:
        assert is_nan(out[horse]["first_crop_sire"]), horse


# --------------------------------------------------------------------------- DoD 2: DM/TM at t

# (race, kind) -> versions as (created_utc or None, data_kubun, {horse_no: value})
VERSIONS = {
    (RACE_T16, "DM"): [
        (pd.Timestamp("2019-07-04 03:00", tz="UTC"), "1", {1: 96.1, 2: 95.4, 3: 97.0}),
        (pd.Timestamp("2019-07-05 09:00", tz="UTC"), "2", {1: 95.8, 2: 95.9, 3: 96.6}),
        (POST_A - pd.Timedelta(minutes=8), "2", {1: 95.2, 2: 96.3, 3: 96.0}),
    ],
    (RACE_T16, "TM"): [
        (None, "1", {1: 88.0, 2: 77.0, 3: 66.0}),  # never qualifies
        (pd.Timestamp("2019-07-05 03:00", tz="UTC"), "1", {1: 61.5, 2: 48.0}),  # no horse 3
        (POST_A - pd.Timedelta(minutes=20), "2", {1: 59.0, 2: 52.5, 3: 33.0}),
    ],
    (RACE_D12, "DM"): [
        (pd.Timestamp("2019-07-04 06:00", tz="UTC"), "1", {1: 72.3, 2: 71.9}),
        (pd.Timestamp("2019-07-05 12:00", tz="UTC"), "0", {}),  # deleted
        (POST_A + pd.Timedelta(minutes=20), "2", {1: 71.5, 2: 72.8}),  # published again
    ],
    # (RACE_D12, "TM") has no version; RACE_T20 has none at all
}
AT_PROBES = [
    pd.Timestamp("2019-07-04 02:59", tz="UTC"),  # before every version
    pd.Timestamp("2019-07-04 03:00", tz="UTC"),  # exactly at a stamp: that version
    pd.Timestamp("2019-07-04 18:00", tz="UTC"),
    pd.Timestamp("2019-07-05 08:59", tz="UTC"),
    pd.Timestamp("2019-07-05 12:00", tz="UTC"),  # the deletion
    POST_A - pd.Timedelta(minutes=11),
    POST_A - pd.Timedelta(minutes=6),
    POST_A + pd.Timedelta(minutes=25),
]


def versions_frame() -> pd.DataFrame:
    rows = []
    for (race, kind), versions in VERSIONS.items():
        race_no = int(race[-2:])
        for created, kubun, slots in versions:
            base = {
                "jurisdiction": "jra", "race_id": race, "race_date": RACE_DAY, "venue": "05",
                "race_no": race_no, "kind": kind, "error_plus_s": None, "error_minus_s": None,
                "data_kubun": kubun,
                "created_utc": None if created is None else created.to_pydatetime(),
            }  # fmt: skip
            if not slots:
                rows.append(base | {"horse_no": None, "value": None, "rank": None})
            order = sorted(slots, key=lambda h: slots[h], reverse=kind == "TM")
            for horse_no, value in slots.items():
                rank = 1 + order.index(horse_no)
                rows.append(base | {"horse_no": horse_no, "value": value, "rank": rank})
    table = pa.Table.from_pylist(rows, schema=MINING_PREDICTIONS_SCHEMA)
    frame = table.to_pandas()
    return frame.sample(frac=1.0, random_state=5).reset_index(drop=True)


def ref_mining(race: str, kind: str, horse_no: int, at: pd.Timestamp) -> float:
    stamped = [v for v in VERSIONS.get((race, kind), []) if v[0] is not None and v[0] <= at]
    if not stamped:
        return math.nan
    _created, kubun, slots = max(stamped, key=lambda v: v[0])
    if kubun == "0":
        return math.nan
    return float(slots.get(horse_no, math.nan))


@pytest.mark.parametrize("at", AT_PROBES)
def test_dm_tm_are_the_latest_version_created_by_t(at):
    """dm_time_s and tm_score are the runner's value in the latest DM and TM version of its race
    created by t: never a version created after t nor one without a stamp; NaN before the first
    version, after a deletion, for a horse the version lacks and for a race without a version."""
    module = _module()
    card = card_frame(RUNNERS, day=RACE_DAY)
    versions = versions_frame()
    out = by_horse(
        module.debut_features(
            card,
            history_frame(seed=1),
            race_date=RACE_DAY,
            at=at,
            pedigree=full_pedigree(),
            mining_versions=versions,
        ),
        card,
    )
    for horse, (race, horse_no, *_rest) in RUNNERS.items():
        for kind, name in (("DM", "dm_time_s"), ("TM", "tm_score")):
            expected = ref_mining(race, kind, horse_no, at)
            got = out[horse][name]
            if math.isnan(expected):
                assert is_nan(got), (horse, name, at)
            else:
                assert float(got) == pytest.approx(expected), (horse, name, at)

    # the same instant on the JST clock reads the same versions
    jst = module.debut_features(
        card, history_frame(seed=1), race_date=RACE_DAY, at=at.tz_convert("Asia/Tokyo"),
        pedigree=full_pedigree(), mining_versions=versions,
    )  # fmt: skip
    jst_rows = by_horse(jst, card)
    for horse in RUNNERS:
        for name in ("dm_time_s", "tm_score"):
            a, b = out[horse][name], jst_rows[horse][name]
            assert (is_nan(a) and is_nan(b)) or float(a) == pytest.approx(float(b)), (horse, name)


def test_dm_tm_by_hand_across_t():
    """C1 (race TOK:01, horse 1) at four times, written out by hand."""
    module = _module()
    card = card_frame(RUNNERS, day=RACE_DAY)
    versions = versions_frame()

    def c1(at) -> tuple:
        out = by_horse(
            module.debut_features(
                card, history_frame(), race_date=RACE_DAY, at=at, pedigree=full_pedigree(),
                mining_versions=versions,
            ),
            card,
        )  # fmt: skip
        return out["C1"]["dm_time_s"], out["C1"]["tm_score"], out["C2"]["dm_time_s"]

    dm, tm, other = c1(pd.Timestamp("2019-07-04 12:00", tz="UTC"))
    assert dm == pytest.approx(96.1) and is_nan(tm) and other == pytest.approx(72.3)
    dm, tm, other = c1(POST_A - pd.Timedelta(minutes=11))
    assert dm == pytest.approx(95.8) and tm == pytest.approx(59.0) and is_nan(other)
    dm, tm, other = c1(POST_A - pd.Timedelta(minutes=6))
    assert dm == pytest.approx(95.2) and tm == pytest.approx(59.0) and is_nan(other)
    dm, tm, other = c1(POST_A + pd.Timedelta(minutes=30))
    assert dm == pytest.approx(95.2) and other == pytest.approx(71.5)


# --------------------------------------------------------------------------- DoD 3, 4: the family


def test_the_family_spec_names_every_feature():
    module = _module()
    spec = module.mining_spec()
    assert isinstance(spec, mining.MiningSpec)
    assert spec.family_id == FAMILY == module.FAMILY
    assert spec.member == MEMBER == module.MEMBER
    assert spec.ticket == 827
    assert spec.discovery_end == date(2019, 12, 31)
    assert tuple(spec.checkpoints) == (11, 6)
    assert tuple(spec.features) == tuple(module.FEATURES)
    assert set(NAMED) <= set(spec.features)
    assert not [f for f in spec.features if "jrdb" in f.lower() or "idm" in f.lower()], (
        "the JRDB IDM is a private variant, never a mined feature"
    )
    assert tuple(module.SEGMENTS) == ("DEBUT", "MAIDEN")
    other = module.mining_spec(features=("a", "b"), seed=5)
    assert other.features == ("a", "b") and other.seed == 5 and other.family_id == FAMILY


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    """The family run end to end on #808's synthetic harness frame: discover, freeze, confirm with
    the family's confirm; its members debut_v1-t<k> and debut_v1-placebo-t<k> (only those) written
    under the members folder in the harness's format, joining through stacking.join_members on
    every scored row; one registry record per run x checkpoint."""
    module = _module()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()  # #808's synthetic harness frame, its planted features
    spec = module.mining_spec(features=C.NAMES, seed=11)
    assert spec.family_id == FAMILY and spec.features == C.NAMES and spec.seed == 11
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = mining.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
    )
    assert C.survivor_set(discovery) == C.SURVIVORS  # premise
    registry.freeze_family(
        f"{FAMILY}-confirmation", mining.confirmation_spec(spec, discovery, n_boot=200)
    )

    result = module.confirm(
        frame,
        spec,
        discovery,
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
        n_boot=200,
    )
    assert isinstance(result, mining.Confirmation)
    named = {
        (str(r), int(cp)): str(m)
        for r, cp, m in result.table[["run", "checkpoint", "member"]].itertuples(index=False)
    }
    assert named == MEMBERS
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run, cp, m) for (run, cp), m in MEMBERS.items()
    }
    members_dir = data_dir / "features" / "japan" / "members"
    files = sorted(members_dir.glob("*.parquet"))
    assert sorted(p.stem for p in files) == sorted(MEMBERS.values()), "only debut_v1's members"
    assert sorted(result.members) == sorted(MEMBERS.values()), "rows and placebo exported"
    for name, path in result.members.items():
        assert path.parent == members_dir and path.is_file(), name

    exports = []
    for path in files:
        preds = pd.read_parquet(path)
        assert len(preds) > 0, path.name
        assert set(C.STACKING_COLUMNS) <= set(preds.columns), path.name
        assert set(preds["member"].astype(str)) == {path.stem}
        exports.append(preds[list(C.STACKING_COLUMNS)].astype({"race_id": str, "horse_id": str}))
    predictions = pd.concat(exports, ignore_index=True)

    late = np.array([d > C.DISCOVERY_END for d in frame["race_date"]])
    scored = frame.loc[late]
    keys = set(zip(scored["race_id"].astype(str), scored["horse_id"].astype(str), strict=True))
    rows = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(["race_id", "horse_id"])
    rows = rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        f
        for f in walk_forward(rows["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start > C.DISCOVERY_END
    ]
    assert [f.test_start for f in folds] == list(C.QUARTERS)
    names = sorted(MEMBERS.values())
    level2 = stacking.join_members(rows, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(f.test_idx) for f in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    assert len(stacking.check_level2(level2, min_seasons=0)) == len(folds)


def test_the_debut_command_has_discover_freeze_and_confirm():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "mining", "debut"]
    assert runner.invoke(app, [*group, "--help"]).exit_code == 0
    for sub in ("discover", "freeze", "confirm"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
