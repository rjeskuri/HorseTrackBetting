"""Ticket #1239: the concept `attributes` (docs/feature-spec.md 2.6) in the feature store.

Contract pinned here (the coder follows it):

- `features.attributes` declares `NAME = "attributes"` and `CONCEPT` (a `registry.Concept`),
  registered in `registry.default_registry()` after `form`; history builder `history(year,
  decision, spine)` and live builder `live({"card": <the day's spine rows>}, decision)`, one
  function as in `debut` and `form`. Module constants: `HALF_LIFE_DAYS` and `PRIOR_STARTS` (the
  owner record's decay and shrinkage, as in `pedigree`: a start weighs 0.5 ** (days from its race
  date to the row's race date / HALF_LIFE_DAYS), K = PRIOR_STARTS), `SIZE_WINDOW_DAYS` (the window
  of the owner's and the stable's size) and `IMPORTED_CODES` (the horse_static import type codes
  of a horse foaled abroad; "0", domestic, is not one).
- A run is a non-scratched row of the frame's long block `runs` (any jurisdiction) known at the
  decision time (avail_utc at or before post_utc minus 3 or 10 minutes, so never a run of the row's
  own race day), holdout days dropped in the scan; a JRA start is a run with jurisdiction "jra".
- Features (each a float64; a missing one NaN with one of its declared reasons):
  - `age_months`: completed calendar months from horse_static.horse_birth_date to the race date
    ((y2 - y1) * 12 + (m2 - m1), less 1 when the race's day of month is before the birth's).
    `history_absent` without a birth date (no horse_static row) or for an unset horse_id.
  - `sex_female` / `sex_gelding`: 1 when the card's sex code (the race's printed sex: H, M or G;
    `card`, counted once card_avail_utc is at or before the decision time) is M / G, else 0; never
    horse_static's current sex (a horse gelded later is not a gelding before).
  - `career_starts`, `career_wins`: the horse's runs and wins (finish_pos 1) in any jurisdiction;
    0 for a true debut.
  - `career_class_reached`: the highest `form.CLASS_LEVELS` level among the horse's JRA starts
    (their race_class); `structurally_undefined` with no run, `history_absent` when its runs are
    all NAR or overseas.
  - `career_win_prize_log`: log1p of the sum of runs.prize (the winner's prize) over the horse's
    JRA wins; 0.0 with no JRA win (a true debut included); `history_absent` when its runs are all
    NAR or overseas.
  - `owner_win_rate`, `owner_ae`, `owner_starts`, `owner_size`: the owner the runner's own
    `runner_extra` row names (runner_extra_owner_code, counted once runner_extra_avail_utc is at or
    before the decision time). The owner's starts are the JRA starts whose own runner_extra row
    names that owner, the runner's earlier starts included (the owner's record). With W, Y, Yp, Ep
    and q as in `pedigree` and m_win the population win rate over every JRA start known at the
    decision time: `owner_win_rate` = (Y + K m_win) / (W + K), `owner_ae` = (Yp + K m_win) / (Ep
    + K m_win), `owner_starts` = their count, `owner_size` = the distinct horses with an owner's
    start at most SIZE_WINDOW_DAYS days before the race date. An owner without a start reads
    (m_win, 1.0, 0, 0). `not_published` without a runner_extra row or owner code,
    `not_yet_available` while its avail is after the decision time.
  - `stable_size`: the distinct horses with a JRA start for the current race's trainer (the card's
    trainer_code; a start's runs.trainer_code) at most SIZE_WINDOW_DAYS days before the race date,
    the runner included; 0 for a trainer without one. The trainer's rates and A/E are not here.
  - `origin_imported`: 1 when horse_static.horse_import_type_code is in IMPORTED_CODES, 0 for
    another code; `not_published` for a null code, `history_absent` without a horse_static row.
  - `origin_nar_history` / `origin_overseas_history`: 1 when the horse has a known NAR / overseas
    run, else 0.
  An unset horse_id (all zeros) has `age_months`, the career and the origin features NaN
  `history_absent`.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there) built by `pedigree_synth`; every
JRA race has four starters, all priced, so the population win rate is exactly 1/4. The runners of
SAT 2004-06-05 below carry every case; each expected value is worked out by hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date
from itertools import count
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import attributes, form
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.read import read_features
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from form_synth import Race
from pedigree_synth import UNSET, Event, Horse, day_rows, runners, write_world

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
ATTRIBUTES = "attributes"
HORSE_FEATURES = [
    "age_months", "career_starts", "career_wins", "career_class_reached", "career_win_prize_log",
    "origin_imported", "origin_nar_history", "origin_overseas_history",
]  # fmt: skip
OWNER_FEATURES = ["owner_win_rate", "owner_ae", "owner_starts", "owner_size"]
ALL_FEATURES = [*HORSE_FEATURES, "sex_female", "sex_gelding", *OWNER_FEATURES, "stable_size"]
UNDEF, ABSENT = Reason.STRUCTURALLY_UNDEFINED.value, Reason.HISTORY_ABSENT.value
NOT_PUB = Reason.NOT_PUBLISHED.value
M_WIN = 0.25
Q = {2.5: 0.5, 5.0: 0.25, 7.5: 1 / 6, 15.0: 1 / 12}  # 1/odds sums to 0.8 over the four prices

SAT = date(2004, 6, 5)
A1, A2, A3, A5, A6 = (f"20020000{n:02d}" for n in (1, 2, 3, 5, 6))
A4 = UNSET
B1, B2, B3, C1, D1 = "2002100001", "2002100002", "2002100003", "2002100004", "2002100005"
O1, O2, O4, O5, O6, O7, O8, O3 = "O001", "O002", "O004", "O005", "O006", "O007", "O008", "O003"
T1, T2, T4, T5, T6, T9 = "01001", "01002", "01004", "01005", "01006", "01009"


def d(y: int, m: int, day: int) -> date:
    return date(y, m, day)


@dataclass(frozen=True)
class Run:
    """One race: `order` in finish order (a scratched horse anywhere), `odds` by position."""

    day: date
    venue: str
    no: int
    jurisdiction: str
    surface: str
    distance: int
    race_class: str | None
    order: tuple[str, ...]
    odds: tuple[float | None, ...] = (2.5, 5.0, 7.5, 15.0)
    trainers: dict[str, str] | None = None
    owners: dict[str, str] | None = None
    scratched: tuple[str, ...] = ()
    prize: int | None = None
    post: str = "12:00"


FILL = "F"  # a filler slot: a horse of its own, unique per race


def jra(
    day: date,
    venue: str,
    no: int,
    race_class: str,
    order: list[str],
    odds: tuple[float | None, ...] = (2.5, 5.0, 7.5, 15.0),
    *,
    surface: str = "turf",
    distance: int = 1600,
    **kw: object,
) -> Run:
    return Run(day, venue, no, "jra", surface, distance, race_class, tuple(order), tuple(odds),
               **kw)  # type: ignore[arg-type]  # fmt: skip


def other(
    day: date,
    jurisdiction: str,
    venue: str,
    no: int,
    order: list[str],
    *,
    surface: str = "dirt",
    distance: int = 1400,
    **kw: object,
) -> Run:
    return Run(day, venue, no, jurisdiction, surface, distance, None, tuple(order),
               (None,) * len(order), **kw)  # type: ignore[arg-type]  # fmt: skip


P1 = jra(d(2003, 10, 4), "TOK", 5, "C1", [A1, FILL, FILL, FILL], (7.5, 2.5, 5.0, 15.0),
         trainers={A1: T1}, owners={A1: O1}, prize=7_000_000)  # fmt: skip
P2 = other(d(2004, 1, 10), "nar", "44", 3, [A1, FILL, FILL, FILL], trainers={A1: "N0001"})
P3 = jra(d(2004, 3, 6), "NAK", 7, "C2", [FILL, FILL, A1, FILL], (2.5, 7.5, 5.0, 15.0),
         trainers={A1: T1}, owners={A1: O1}, prize=10_000_000, distance=2000)  # fmt: skip
P4 = jra(d(2004, 4, 17), "TOK", 9, "G3", [FILL, FILL, FILL, FILL, A1],  # A1 scratched
         (2.5, 5.0, 7.5, 15.0, None), trainers={A1: T1}, owners={A1: O1}, scratched=(A1,),
         prize=40_000_000)  # fmt: skip
P5 = jra(d(2004, 5, 15), "TOK", 11, "OP", [FILL, FILL, FILL, A1], (5.0, 7.5, 15.0, 2.5),
         trainers={A1: T1}, owners={A1: O1}, prize=25_000_000, distance=1800)  # fmt: skip
A1_LATER = jra(d(2004, 7, 3), "HSN", 11, "G1", [A1, FILL, FILL, FILL], trainers={A1: T1},
               owners={A1: O1}, prize=100_000_000, distance=2200)  # fmt: skip
B1A = jra(d(2003, 2, 1), "KYO", 4, "C1", [B1, FILL, FILL, FILL], trainers={B1: T1},
          owners={B1: O1}, surface="dirt", distance=1200)  # fmt: skip
B1B = jra(d(2004, 4, 10), "NAK", 6, "C2", [FILL, B1, FILL, FILL], (2.5, 7.5, 5.0, 15.0),
          trainers={B1: T1}, owners={B1: O1})  # fmt: skip
B2A = jra(d(2003, 3, 1), "KYO", 6, "C1", [FILL, FILL, FILL, B2], trainers={B2: T1},
          owners={B2: O1}, surface="dirt", distance=1400)  # fmt: skip
C1A = jra(d(2003, 1, 11), "TOK", 3, "C1", [C1, FILL, FILL, FILL], trainers={C1: T1},
          owners={C1: O3}, distance=1400)  # fmt: skip
D1A = jra(d(2004, 2, 21), "TOK", 8, "C1", [FILL, D1, FILL, FILL], trainers={D1: T1},
          owners={D1: O7})  # fmt: skip
A5A = jra(d(2004, 5, 1), "TOK", 2, "C1", [FILL, A5, FILL, FILL], trainers={A5: T9},
          owners={A5: O4}, surface="dirt")  # fmt: skip
A3_ABROAD = other(d(2003, 5, 1), "overseas", "LCH", 3, [FILL, A3, FILL, FILL], surface="turf",
                  distance=2000)  # fmt: skip
A3_NAR1 = other(d(2004, 2, 1), "nar", "45", 5, [A3, FILL, FILL, FILL], distance=1600)
A3_NAR2 = other(d(2004, 5, 1), "nar", "42", 4, [FILL, FILL, A3, FILL])
A6_SAT_NAR = other(SAT, "nar", "44", 2, [A6, FILL, FILL, FILL])  # the same day: not yet known
R1 = jra(SAT, "TOK", 1, "C1", [B3, FILL, FILL, FILL], trainers={B3: T1}, owners={B3: O1},
         post="10:05")  # fmt: skip
R5 = jra(SAT, "TOK", 5, "C3", [A1, A2, A3, A6], trainers={A1: T1, A2: T2, A3: T5, A6: T6},
         owners={A1: O1, A2: O2, A3: O5, A6: O6}, post="12:30")  # fmt: skip
R6 = jra(
    SAT,
    "TOK",
    6,
    "C3",
    [A4, A5, FILL, FILL],
    trainers={A4: T4, A5: T1},
    owners={A4: O8},
    post="13:10",
)  # fmt: skip  (A5 has no runner_extra row)
RUNS = (P1, P2, P3, P4, P5, A1_LATER, B1A, B1B, B2A, C1A, D1A, A5A, A3_ABROAD, A3_NAR1, A3_NAR2,
        A6_SAT_NAR, R1, R5, R6)  # fmt: skip
K_R1, K_R5, K_R6 = "jra:2004-06-05:TOK:01", "jra:2004-06-05:TOK:05", "jra:2004-06-05:TOK:06"


def horses() -> dict[str, Horse]:
    imported = sorted(attributes.IMPORTED_CODES)[0]
    return {
        A1: Horse(A1, born=d(2001, 3, 10), sex="G", import_code="0"),
        A2: Horse(A2, born=d(2002, 1, 31), sex="M", import_code=imported),
        A3: Horse(A3, born=d(2000, 6, 5), sex="H", static_sex="G", import_code="0"),
        A4: Horse(A4, pedigree=False, static=False),
        A5: Horse(A5, sex="H", static=False),
        A6: Horse(A6, born=d(2002, 4, 20), sex="H", import_code=None),
    }


def world(runs_: tuple[Run, ...] = RUNS) -> tuple[list[Event], dict[tuple[str, str], str]]:
    """The events and the runner_extra owners of `runs_`; fillers `1996<n:04d><k:02d>`."""
    serial = count(1)
    events, owners = [], {}
    for r in runs_:
        n = next(serial)
        fills = count(1)  # the race's j-th filler, wherever it finishes
        order = [f"1996{n:04d}{next(fills):02d}" if h == FILL else h for h in r.order]
        trainers = [(r.trainers or {}).get(h, f"0F{n:03d}") for h in order]
        race = Race(
            r.day,
            r.jurisdiction,
            r.venue,
            r.no,
            r.surface,
            r.distance,
            r.race_class,
            runners(order, list(r.odds), trainers=trainers, scratched=r.scratched),
        )
        events.append(Event(race, post=r.post, prize=r.prize))
        for h, owner in (r.owners or {}).items():
            owners[(race.race_id, h)] = owner
    return events, owners


def write(data: Path, runs_: tuple[Run, ...] = RUNS) -> None:
    events, owners = world(runs_)
    write_world(data, horses(), events, owners)


# ---------------------------------------------------------------------------------------------
# Expected values, by hand
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Miss:
    reason: str


def owner_values(starts: list[tuple[date, int, float]], today: date) -> dict[str, float]:
    """(day, win, q) of each of the owner's starts -> owner_win_rate, owner_ae, owner_starts."""
    k = attributes.PRIOR_STARTS

    def w(day: date) -> float:
        return 0.5 ** ((today - day).days / attributes.HALF_LIFE_DAYS)

    weight = sum(w(day) for day, _, _ in starts)
    wins = sum(w(day) * win for day, win, _ in starts)
    expected = sum(w(day) * q for day, _, q in starts)
    return {
        "owner_win_rate": (wins + k * M_WIN) / (weight + k),
        "owner_ae": (wins + k * M_WIN) / (expected + k * M_WIN),
        "owner_starts": float(len(starts)),
    }


# O1's starts known before SAT (P4 was a scratched entry; B3's SAT win is not known on SAT)
O1_STARTS = [
    (P1.day, 1, Q[7.5]),  # A1 won at 7.5
    (P3.day, 0, Q[5.0]),  # A1 3rd at 5.0
    (P5.day, 0, Q[2.5]),  # A1 4th at 2.5
    (B1A.day, 1, Q[2.5]),  # B1 won at 2.5 (490 days before SAT: outside the size window)
    (B1B.day, 0, Q[7.5]),  # B1 2nd at 7.5
    (B2A.day, 0, Q[15.0]),  # B2 4th at 15.0 (462 days before SAT: outside)
]
NO_OWNER_STARTS = {"owner_win_rate": M_WIN, "owner_ae": 1.0, "owner_starts": 0.0,
                   "owner_size": 0.0}  # fmt: skip


def expected_sat() -> dict[str, dict]:
    levels = form.CLASS_LEVELS
    return {
        A1: {
            "age_months": 38.0,  # 2001-03-10 to 2004-06-05
            "sex_female": 0.0, "sex_gelding": 1.0,
            "career_starts": 4.0,  # P1, P2 (NAR), P3, P5; P4 scratched, the July run later
            "career_wins": 2.0,  # P1 and the NAR win P2
            "career_class_reached": float(levels["OP"]),  # P5; not the scratched G3
            "career_win_prize_log": math.log1p(7_000_000),  # P1 only: JRA wins
            "origin_imported": 0.0, "origin_nar_history": 1.0, "origin_overseas_history": 0.0,
            **owner_values(O1_STARTS, SAT), "owner_size": 2.0,  # A1, B1
            "stable_size": 3.0,  # T1: A1, B1 (B1B), D1; B2, C1 and B1A outside the window
        },
        A2: {
            "age_months": 28.0,  # 2002-01-31 to 2004-06-05
            "sex_female": 1.0, "sex_gelding": 0.0,
            "career_starts": 0.0, "career_wins": 0.0, "career_class_reached": Miss(UNDEF),
            "career_win_prize_log": 0.0,
            "origin_imported": 1.0, "origin_nar_history": 0.0, "origin_overseas_history": 0.0,
            **NO_OWNER_STARTS, "stable_size": 0.0,
        },
        A3: {
            "age_months": 48.0,  # born 2000-06-05: four years to the day
            "sex_female": 0.0, "sex_gelding": 0.0,  # the card's H, not the produce's later G
            "career_starts": 3.0, "career_wins": 1.0,  # overseas, two NAR runs
            "career_class_reached": Miss(ABSENT), "career_win_prize_log": Miss(ABSENT),
            "origin_imported": 0.0, "origin_nar_history": 1.0, "origin_overseas_history": 1.0,
            **NO_OWNER_STARTS, "stable_size": 0.0,
        },
        A4: {name: Miss(ABSENT) for name in HORSE_FEATURES},
        A5: {
            "age_months": Miss(ABSENT), "origin_imported": Miss(ABSENT),  # no horse_static row
            "sex_female": 0.0, "sex_gelding": 0.0,
            "career_starts": 1.0, "career_wins": 0.0,
            "career_class_reached": float(levels["C1"]), "career_win_prize_log": 0.0,
            "origin_nar_history": 0.0, "origin_overseas_history": 0.0,
            **{name: Miss(NOT_PUB) for name in OWNER_FEATURES},  # no runner_extra row
            "stable_size": 3.0,  # the card's T1 (its own run was for T9)
        },
        A6: {
            "age_months": 25.0,  # 2002-04-20 to 2004-06-05
            "sex_female": 0.0, "sex_gelding": 0.0,
            "career_starts": 0.0, "career_wins": 0.0,  # its NAR run of SAT is not known yet
            "career_class_reached": Miss(UNDEF), "career_win_prize_log": 0.0,
            "origin_imported": Miss(NOT_PUB),  # a null import type code
            "origin_nar_history": 0.0, "origin_overseas_history": 0.0,
            **NO_OWNER_STARTS, "stable_size": 0.0,
        },
    }  # fmt: skip


SAT_RACE = {A1: K_R5, A2: K_R5, A3: K_R5, A6: K_R5, A4: K_R6, A5: K_R6}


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


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    """The frame written once and `attributes` built for 2004 at T-3 and T-10."""
    root = (tmp_path_factory.mktemp("attributes") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write(root)
        for decision in DECISIONS:
            build_concept(ATTRIBUTES, decision, 2004)
        yield root


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write(root)
    return root


def store(data: Path, decision: str) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, ATTRIBUTES, decision, 2004))


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_attributes_after_form() -> None:
    reg = default_registry()
    names = list(reg.concepts())
    assert "form" in names and ATTRIBUTES in names, names
    assert names.index(ATTRIBUTES) > names.index("form"), names
    assert attributes.NAME == ATTRIBUTES and reg.concept(ATTRIBUTES) is attributes.CONCEPT
    assert callable(attributes.CONCEPT.history) and callable(attributes.CONCEPT.live)
    declared = {f.name: f for f in attributes.CONCEPT.features}
    missing = [n for n in ALL_FEATURES if n not in declared]
    assert not missing, missing
    for name in HORSE_FEATURES:
        assert Reason.HISTORY_ABSENT in declared[name].reasons, name
    assert Reason.STRUCTURALLY_UNDEFINED in declared["career_class_reached"].reasons
    assert Reason.NOT_PUBLISHED in declared["origin_imported"].reasons
    for name in OWNER_FEATURES:
        assert {Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE} <= declared[name].reasons, name
        assert any("runner_extra" in i for i in declared[name].inputs), declared[name].inputs
    for name in ("age_months", "origin_imported"):
        assert any("horse_static" in i for i in declared[name].inputs), declared[name].inputs
    for name in ("career_starts", "career_class_reached", "origin_nar_history", "stable_size"):
        assert any("runs" in i for i in declared[name].inputs), declared[name].inputs
    for name in ("sex_female", "sex_gelding", "stable_size"):
        assert any(i.endswith("card") for i in declared[name].inputs), declared[name].inputs
    # the module constants the expectations are worked out with
    assert 0 < attributes.HALF_LIFE_DAYS <= 3650
    assert 0 < attributes.PRIOR_STARTS <= 200
    assert 245 <= attributes.SIZE_WINDOW_DAYS < 462  # the fixture's gaps: 245 days in, 462 out
    codes = attributes.IMPORTED_CODES
    assert codes and all(isinstance(c, str) for c in codes) and "0" not in codes


@pytest.mark.parametrize("decision", DECISIONS)
def test_attribute_values_follow_the_contract_at_both_decision_times(
    built: Path, decision: str
) -> None:
    rows = store(built, decision)
    for horse, expected in expected_sat().items():
        assert_row(rows[(SAT_RACE[horse], horse)], expected, (decision, horse))


def test_attributes_are_the_same_at_t3_and_t10(built: Path) -> None:
    late, early = store(built, "T-3"), store(built, "T-10")
    assert set(late) == set(early)
    for k in late:
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = late[k][column], early[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column, a, b)


def reversed_run(r: Run) -> Run:
    """`r` with its finish order reversed (prices stay with the positions)."""
    return replace(r, order=tuple(reversed(r.order)))


def test_no_run_of_the_race_day_or_later_is_ever_used(data: Path) -> None:
    build_concept(ATTRIBUTES, "T-3", 2004)
    before = store(data, "T-3")
    later = (
        jra(d(2004, 6, 19), "HSN", 10, "G2", [B1, FILL, FILL, FILL], trainers={B1: T1},
            owners={B1: O1}, prize=60_000_000),
        other(d(2004, 6, 20), "nar", "44", 6, [A2, FILL, FILL, FILL]),
        other(d(2004, 6, 26), "overseas", "LCH", 2, [A6, FILL, FILL, FILL]),
    )  # fmt: skip
    changed = tuple(reversed_run(r) if r.day >= SAT else r for r in RUNS) + later
    write(data, changed)
    build_concept(ATTRIBUTES, "T-3", 2004)
    after = store(data, "T-3")
    for k, row in before.items():
        if syn.day_of_key(k) != SAT:
            continue
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], after[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column, a, b)
    # the change is seen later: A1's July row reads its SAT result (a win, then last)
    july = ("jra:2004-07-03:HSN:11", A1)
    assert before[july]["career_wins"] == 3.0 and after[july]["career_wins"] == 2.0
    assert before[july]["career_starts"] == after[july]["career_starts"] == 5.0


def test_a_holdout_days_run_is_never_counted(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    syn.stand_in(monkeypatch, {P5.day})  # A1's OP run, 4th at 2.5, for O1 and T1
    build_concept(ATTRIBUTES, "T-3", 2004)
    rows = store(data, "T-3")
    assert all(syn.day_of_key(k) != P5.day for k in rows)
    starts = [s for s in O1_STARTS if s[0] != P5.day]
    expected = {
        "career_starts": 3.0, "career_wins": 2.0,
        "career_class_reached": float(form.CLASS_LEVELS["C2"]),
        "career_win_prize_log": math.log1p(7_000_000),
        **owner_values(starts, SAT), "owner_size": 2.0, "stable_size": 3.0,
    }  # fmt: skip
    assert_row(rows[(K_R5, A1)], expected, "A1 with P5's day held")


def test_the_store_file_holds_floats_and_the_read_api_returns_it(built: Path) -> None:
    path = syn.store_path(built, ATTRIBUTES, "T-3", 2004)
    schema = pq.read_schema(path)
    for name in ALL_FEATURES:
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)
    stored = syn.by_key(pq.read_table(path).to_pandas())
    read = syn.by_key(read_features(ATTRIBUTES, "T-3", years=[2004]))
    assert set(read) == set(stored)
    for k, row in stored.items():
        for name in ALL_FEATURES:
            for column in (name, name + "__reason"):
                a, b = row[column], read[k][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (k, column)


@pytest.mark.parametrize("decision", DECISIONS)
def test_the_attributes_live_builder_agrees_with_history(built: Path, decision: str) -> None:
    card = day_rows(built, SAT).to_pandas()
    report = parity(ATTRIBUTES, SAT, {"card": card}, decision=decision)
    assert report.status == "parity", report
    live = syn.by_key(attributes.CONCEPT.live({"card": card}, decision))
    assert set(live) == set(zip(card["race_id"].astype(str), card["horse_id"].astype(str),
                                strict=True))  # fmt: skip
    for horse, expected in expected_sat().items():
        assert_row(live[(SAT_RACE[horse], horse)], expected, ("live", decision, horse))
