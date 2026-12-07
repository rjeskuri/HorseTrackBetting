"""Ticket #1238: the concept `body_weight` (docs/feature-spec.md 2.4; rules 1.1 to 1.5).

Contract pinned here (the coder follows it):

- `features.body_weight` declares `NAME = "body_weight"`, `CONCEPT` (a `registry.Concept`,
  registered in `registry.default_registry()`) and `HALF_LIFE_DAYS` (the decay of the horse's own
  normal: a past run weighs 0.5 ** (days from its race_date to the row's race_date /
  HALF_LIFE_DAYS)). History builder `history(year, decision, spine)`, live builder
  `live({"card": <the day's spine rows>}, decision)`, one function as in `form` and `debut`.
- The announcement is the frame's runners block `card_weights` (`horse_wt_kg`,
  `card_weights_avail_utc`, `has_card_weights`). It counts at the decision time d (post_utc minus 3
  or 10 minutes) only where `card_weights_avail_utc` is at or before d; the stamp is read from the
  block, never recomputed from the post time. A null stamp (no post time) never counts.
- Past weights are the frame's long block `runs` (`horse_wt_kg`): non-scratched runs known at d
  (avail_utc at or before d, so never a run of the row's own day), holdout days dropped, any
  jurisdiction, runs without a weight skipped.
- Features, all float64, raw kilograms (spec 1.3: signed differences kept in their units):
  - `body_wt_kg`: the announced weight.
  - `body_wt_change_kg`: the announced weight minus the newest known past weight.
  - `body_wt_dev_kg`: the announced weight minus the horse's decayed normal m = sum(w x) / sum(w)
    over its known past weights.
  - `body_wt_z`: body_wt_dev_kg / s, s = sqrt(sum(w (x - m)^2) / sum(w)) over the same weights.
  - `first_weigh_in`: 1 for a true debut (no known run in any jurisdiction, spec 1.5), else 0.
- Missing values and their reasons (spec 1.2):
  - not announced by d (stamp after d, or no stamp): every feature NaN, `not_yet_available`, even
    where the history alone would give a value;
  - announced without a weight (`has_card_weights` 0): the kg features NaN, `not_published`;
  - a true debut: change, deviation and z NaN, `structurally_undefined`; fewer than two known
    past weights, or a zero spread: z NaN, `structurally_undefined`;
  - an unset horse_id (JV-Data's all zeros, no runs): every history feature and `first_weigh_in`
    NaN, `history_absent`; the announced weight is still present.

Data: synthetic frame files under tmp (HORSETRACK_DATA_DIR there); every expected value below is
worked out by hand from the rows written here, with `HALF_LIFE_DAYS` read from the module.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import body_weight
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from form_synth import UTC, jst, known_from, table, write_runners_block

# The decision times the module fixture builds; the betting-time decision BET (#1290: post_utc
# minus 66 s) is built apart (`built_bet`), so a store without it fails only its own tests.
DECISIONS = ("T-3", "T-10")
BET = "BET"
BW = "body_weight"
KG, CHANGE, DEV, Z, FIRST = (
    "body_wt_kg",
    "body_wt_change_kg",
    "body_wt_dev_kg",
    "body_wt_z",
    "first_weigh_in",
)
FEATURES = (KG, CHANGE, DEV, Z, FIRST)
HISTORY = (CHANGE, DEV, Z)
UNDEF, ABSENT = Reason.STRUCTURALLY_UNDEFINED.value, Reason.HISTORY_ABSENT.value
NOT_PUB, NOT_YET = Reason.NOT_PUBLISHED.value, Reason.NOT_YET_AVAILABLE.value

# ---------------------------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------------------------

SAT, SUN = date(2004, 6, 5), date(2004, 6, 6)
RA = "jra:2004-06-05:TOK:05"  # 12:30: T-3 12:27, T-10 12:20; weights stamped 11:30 (post - 60)
RB = "jra:2004-06-05:NAK:07"  # 13:10: T-3 13:07, T-10 13:00; weights stamped late, one by one
RN = "jra:2004-06-06:TOK:03"  # SUN, no post time: its weights carry no stamp
RS = "jra:2004-06-06:TOK:05"  # SUN 12:00: weights stamped 11:00
HA, HB, HC, HK, HD = (f"20041000{n:02d}" for n in (1, 2, 3, 4, 5))
HE, HF, HG, HZ, HN, HS = (f"20042000{n:02d}" for n in (1, 2, 3, 4, 5, 6))
HU = "0000000000"  # JV-Data's unset horse_id


@dataclass(frozen=True)
class Runner:
    """A spine row with its card_weights row: announced `kg` (None: none), `stamp` (None: none)."""

    race_id: str
    horse_id: str
    horse_no: int
    post: str | None
    kg: int | None
    stamp: str | None  # JST wall clock of the race day

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def key(self) -> tuple[str, str]:
        return (self.race_id, self.horse_id)

    @property
    def post_utc(self) -> datetime | None:
        return None if self.post is None else jst(self.day, self.post)


RUNNERS = (
    Runner(RA, HA, 1, "12:30", 486, "11:30"),  # seasoned: four past weights over a year
    Runner(RA, HB, 2, "12:30", 450, "11:30"),  # a true debut (its own run is today)
    Runner(RA, HC, 3, "12:30", 494, "11:30"),  # one past weight
    Runner(RA, HK, 4, "12:30", 504, "11:30"),  # two equal past weights: zero spread
    Runner(RA, HU, 5, "12:30", 460, "11:30"),  # unset horse_id
    Runner(RA, HD, 6, "12:30", 470, "11:30"),  # one overseas run, no weight published
    Runner(RB, HE, 1, "13:10", 520, "13:05"),  # announced late: after T-10, before T-3
    Runner(RB, HF, 2, "13:10", 430, "13:08"),  # announced one minute after T-3
    Runner(RB, HG, 3, "13:10", 440, "13:07"),  # a debut, announced exactly at T-3
    Runner(RB, HZ, 4, "13:10", None, "12:10"),  # announced without a weight
    Runner(RN, HN, 1, None, 452, None),  # no post time, so no stamp
    Runner(RS, HS, 1, "12:00", 470, "11:00"),  # its last run a NAR run on SAT
)
BY_KEY = {r.key: r for r in RUNNERS}
# what the card publishes as the change: deliberately unlike the change from the runs, which the
# features compute (the change from the horse's newest known past weight)
CARD_CHANGE = 8


@dataclass(frozen=True)
class PastRun:
    horse_id: str
    day: date
    jurisdiction: str
    venue: str
    race_no: int
    kg: int | None
    scratched: bool = False

    @property
    def race_id(self) -> str:
        return f"{self.jurisdiction}:{self.day.isoformat()}:{self.venue}:{self.race_no:02d}"


def d(y: int, m: int, day: int) -> date:
    return date(y, m, day)


HA_RUNS = (
    PastRun(HA, d(2003, 6, 1), "jra", "TOK", 6, 470),
    PastRun(HA, d(2003, 12, 7), "jra", "NAK", 6, 476),
    PastRun(HA, d(2004, 3, 14), "nar", "44", 6, 480),
    PastRun(HA, d(2004, 5, 16), "jra", "TOK", 6, 484),  # its last run
)
HE_RUNS = (
    PastRun(HE, d(2004, 4, 24), "jra", "NAK", 8, 510),
    PastRun(HE, d(2004, 5, 15), "jra", "NAK", 8, 514),
)
HS_RUNS = (
    PastRun(HS, d(2004, 5, 9), "jra", "TOK", 9, 460),
    PastRun(HS, SAT, "nar", "44", 9, 466),  # known from 00:00 JST of SUN
)
PAST = (
    *HA_RUNS,
    # scratched after its last run: no run (counted, HA's change would be 486 - 500)
    PastRun(HA, d(2004, 5, 30), "jra", "TOK", 7, 500, scratched=True),
    PastRun(HA, d(2004, 7, 3), "jra", "TOK", 6, 470),  # after SAT
    PastRun(HC, d(2004, 5, 9), "jra", "TOK", 7, 500),
    PastRun(HK, d(2004, 4, 11), "jra", "TOK", 8, 500),
    PastRun(HK, d(2004, 5, 9), "jra", "TOK", 8, 500),
    PastRun(HD, d(2004, 2, 8), "overseas", "HK", 3, None),
    *HE_RUNS,
    PastRun(HF, d(2003, 6, 21), "jra", "HSN", 6, 420),
    PastRun(HF, d(2004, 5, 22), "jra", "KYO", 6, 428),
    PastRun(HZ, d(2004, 5, 1), "jra", "NAK", 3, 455),
    PastRun(HN, d(2004, 5, 1), "jra", "TOK", 4, 450),
    PastRun(HN, d(2004, 5, 23), "jra", "TOK", 4, 454),
    *HS_RUNS,
)


def own_runs() -> list[PastRun]:
    """Every runner's own run of its race day, weighed as announced (the unset horse has none)."""
    out = []
    for r in RUNNERS:
        if r.horse_id == HU:
            continue
        _, day, venue, number = r.race_id.split(":")
        out.append(PastRun(r.horse_id, date.fromisoformat(day), "jra", venue, int(number), r.kg))
    return out


CARD_WEIGHTS_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("horse_id", pa.string()),
        ("horse_wt_kg", pa.int64()),
        ("horse_wt_change_kg", pa.int64()),
        ("declared_horse_wt_lb", pa.int64()),
        ("card_weights_avail_utc", UTC),
        ("has_card_weights", pa.int8()),
    ]
)


def write_spine(data: Path, year: int) -> None:
    rows = sorted((r for r in RUNNERS if r.day.year == year), key=lambda r: (r.race_id, r.horse_no))
    path = syn.frame_path(data, "runners", "spine", f"{year}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        "race_id": [r.race_id for r in rows],
        "horse_id": [r.horse_id for r in rows],
        "race_date": [r.day for r in rows],
        "venue": [r.race_id.split(":")[2] for r in rows],
        "race_no": [int(r.race_id.split(":")[3]) for r in rows],
        "horse_no": [r.horse_no for r in rows],
        "post_utc": [r.post_utc for r in rows],
        "era_pre_reform": [1 for _ in rows],
    }
    pq.write_table(pa.table(columns, schema=syn.SPINE_SCHEMA), path)


def write_runs(data: Path, runs: Iterable[PastRun]) -> None:
    rows = [
        {
            "horse_id": p.horse_id,
            "race_id": p.race_id,
            "race_date": p.day,
            "jurisdiction": p.jurisdiction,
            "venue": p.venue,
            "race_no": p.race_no,
            "field_size": 10,
            "horse_wt_kg": p.kg,
            "is_scratched": p.scratched,
            "finish_pos": None if p.scratched else 3,
            "avail_utc": known_from(p.day),
        }
        for p in runs
    ]
    for year in (2003, 2004):
        mine = sorted(
            (r for r in rows if r["race_date"].year == year),
            key=lambda r: (r["horse_id"], r["race_date"], r["race_id"]),
        )
        path = syn.frame_path(data, "long", "runs", f"{year}.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table(mine, RUNS_SCHEMA), path)


def card_weight_rows(shift: int = 0) -> list[dict]:
    """The card_weights rows, every announced weight moved by `shift` kg."""
    return [
        {
            "race_id": r.race_id,
            "horse_id": r.horse_id,
            "horse_wt_kg": None if r.kg is None else r.kg + shift,
            "horse_wt_change_kg": None if r.kg is None else CARD_CHANGE + shift,
            "card_weights_avail_utc": None if r.stamp is None else jst(r.day, r.stamp),
            "has_card_weights": 0 if r.kg is None else 1,
        }
        for r in RUNNERS
    ]


def write_frame(data: Path) -> None:
    for year in (2003, 2004):
        write_spine(data, year)
    write_runs(data, [*PAST, *own_runs()])
    write_runners_block(data, "card_weights", card_weight_rows(), CARD_WEIGHTS_SCHEMA)


# ---------------------------------------------------------------------------------------------
# Expected values, by hand
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Miss:
    """A missing value; `reason` None leaves the (declared) reason unpinned."""

    reason: str | None = None


def normal(runs: Sequence[PastRun], today: date) -> tuple[float, float]:
    """The decayed mean and spread of `runs`' weights at `today`."""
    w = [0.5 ** ((today - p.day).days / body_weight.HALF_LIFE_DAYS) for p in runs]
    x = [float(p.kg) for p in runs]  # type: ignore[arg-type]
    m = sum(wi * xi for wi, xi in zip(w, x, strict=True)) / sum(w)
    var = sum(wi * (xi - m) ** 2 for wi, xi in zip(w, x, strict=True)) / sum(w)
    return m, math.sqrt(var)


def weighed(announced: float, runs: Sequence[PastRun], today: date) -> dict:
    m, s = normal(runs, today)
    return {
        KG: announced,
        CHANGE: announced - float(runs[-1].kg),  # type: ignore[arg-type]
        DEV: announced - m,
        Z: (announced - m) / s,
        FIRST: 0.0,
    }


def all_missing(reason: str) -> dict:
    return {name: Miss(reason) for name in FEATURES}


HF_RUNS = tuple(p for p in PAST if p.horse_id == HF)  # 420 kg (2003-06-21), 428 kg (2004-05-22)


def expected(decision: str) -> dict[tuple[str, str], dict]:
    """At T-10 (13:00 for RB), T-3 (13:07) and BET (post - 66 s: 13:08:54 for RB)."""
    late = decision in ("T-3", BET)
    debut = {CHANGE: Miss(UNDEF), DEV: Miss(UNDEF), Z: Miss(UNDEF), FIRST: 1.0}
    # HF's weight is stamped 13:08, post - 2 min: after T-3, before BET
    hf = weighed(430.0, HF_RUNS, SAT) if decision == BET else all_missing(NOT_YET)
    return {
        (RA, HA): weighed(486.0, HA_RUNS, SAT),
        (RA, HB): {KG: 450.0, **debut},
        (RA, HC): {KG: 494.0, CHANGE: -6.0, DEV: -6.0, Z: Miss(UNDEF), FIRST: 0.0},
        (RA, HK): {KG: 504.0, CHANGE: 4.0, DEV: 4.0, Z: Miss(UNDEF), FIRST: 0.0},
        (RA, HU): {KG: 460.0, **{n: Miss(ABSENT) for n in (*HISTORY, FIRST)}},
        (RA, HD): {KG: 470.0, CHANGE: Miss(), DEV: Miss(), Z: Miss(), FIRST: 0.0},
        (RB, HE): weighed(520.0, HE_RUNS, SAT) if late else all_missing(NOT_YET),
        (RB, HF): hf,
        (RB, HG): {KG: 440.0, **debut} if late else all_missing(NOT_YET),
        (RB, HZ): {n: Miss(NOT_PUB) for n in (KG, *HISTORY)},
        (RN, HN): all_missing(NOT_YET),
        (RS, HS): weighed(470.0, HS_RUNS, SUN),
    }


def assert_row(row: dict, want: dict, where: object) -> None:
    for name, value_want in want.items():
        value, reason = row[name], row[name + "__reason"]
        if isinstance(value_want, Miss):
            assert syn.isnull(value), (where, name, value)
            assert not syn.isnull(reason), (where, name, "a missing value needs a reason")
            if value_want.reason is not None:
                assert reason == value_want.reason, (where, name, reason, value_want.reason)
        else:
            assert not syn.isnull(value), (where, name, reason)
            assert float(value) == pytest.approx(value_want, abs=1e-9), (where, name, value)
            assert syn.isnull(reason), (where, name, reason)


def declared() -> list[str]:
    return [f.name for f in body_weight.CONCEPT.features]


def same(a: object, b: object) -> bool:
    return (syn.isnull(a) and syn.isnull(b)) or a == b


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterable[Path]:
    """The frame written once and `body_weight` built for 2004 at T-3 and T-10."""
    root = (tmp_path_factory.mktemp("body_weight") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        write_frame(root)
        for decision in DECISIONS:
            build_concept(BW, decision, 2004)
        yield root


@pytest.fixture(scope="module")
def built_bet(built: Path) -> tuple[Path, str | None]:
    """`built` with `body_weight` built for 2004 at BET too; the build's error, if any."""
    try:
        build_concept(BW, BET, 2004)
    except (KeyError, ValueError) as exc:
        return built, f"{type(exc).__name__}: {exc}"
    return built, None


def bet_store(built_bet: tuple[Path, str | None]) -> dict[tuple[str, str], dict]:
    root, error = built_bet
    assert error is None, f"body_weight is not built at {BET}: {error}"
    return store(root, BET)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh copy of the frame for a test that changes it or the holdout."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_frame(root)
    return root


def store(data: Path, decision: str, year: int = 2004) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, BW, decision, year))


def card_of(data: Path, day: date) -> pd.DataFrame:
    spine = pq.read_table(syn.frame_path(data, "runners", "spine", f"{day.year}.parquet"))
    return spine.filter(pc.equal(spine["race_date"], day)).to_pandas()


# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_body_weight_with_its_features_and_reasons() -> None:
    reg = default_registry()
    assert body_weight.NAME == BW and reg.concept(BW) is body_weight.CONCEPT
    assert {"debut", "form", BW} <= set(reg.concepts())
    features = {f.name: f for f in body_weight.CONCEPT.features}
    assert set(FEATURES) <= set(features), sorted(features)
    assert callable(body_weight.CONCEPT.history) and callable(body_weight.CONCEPT.live)
    for name in FEATURES:
        f = features[name]
        assert Reason.NOT_YET_AVAILABLE in f.reasons, name
        assert any("card_weights" in i for i in f.inputs), (name, f.inputs)
    for name in HISTORY:
        f = features[name]
        assert {Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT, Reason.NOT_PUBLISHED} <= (
            f.reasons
        ), name
        assert any("runs" in i for i in f.inputs), (name, f.inputs)
    assert Reason.NOT_PUBLISHED in features[KG].reasons
    assert Reason.HISTORY_ABSENT in features[FIRST].reasons
    assert any("runs" in i for i in features[FIRST].inputs)
    # finite and in a range where the fixture's year of runs separates the decayed normal from
    # the plain mean (test_the_fixture_separates_the_decayed_normal_from_the_plain_mean)
    assert 30 <= body_weight.HALF_LIFE_DAYS <= 730


def test_the_fixture_separates_the_decayed_normal_from_the_plain_mean() -> None:
    m, s = normal(HA_RUNS, SAT)
    plain = sum(float(p.kg) for p in HA_RUNS) / len(HA_RUNS)  # type: ignore[arg-type]
    assert abs(m - plain) > 0.3 and s > 0
    assert normal(HE_RUNS, SAT)[1] > 0 and normal(HS_RUNS, SUN)[1] > 0


# ---------------------------------------------------------------------------------------------
# Values at both decision times
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_body_weight_values_follow_the_spec_at_both_decision_times(
    built: Path, decision: str
) -> None:
    rows = store(built, decision)
    assert set(rows) == {r.key for r in RUNNERS}
    for k, want in expected(decision).items():
        assert_row(rows[k], want, (decision, k))


@pytest.mark.parametrize(
    ("horse", "at_t3", "at_t10"),
    [
        (HA, True, True),  # stamped post - 60: before both decision times
        (HE, True, False),  # stamped post - 5: between T-10 and T-3
        (HG, True, False),  # stamped exactly at T-3: at or before d counts
        (HF, False, False),  # stamped post - 2: one minute after T-3
        (HN, False, False),  # no post time, no stamp
    ],
)
def test_the_announced_weight_counts_only_from_its_stamp(
    built: Path, horse: str, at_t3: bool, at_t10: bool
) -> None:
    runner = next(r for r in RUNNERS if r.horse_id == horse)
    for decision, counts in (("T-3", at_t3), ("T-10", at_t10)):
        row = store(built, decision, runner.day.year)[runner.key]
        if counts:
            announced = float(runner.kg)  # type: ignore[arg-type]
            assert row[KG] == pytest.approx(announced), (decision, horse)
            assert syn.isnull(row[KG + "__reason"]), (decision, horse)
        else:
            for name in declared():  # no feature of the concept carries any of it
                assert syn.isnull(row[name]), (decision, horse, name, row[name])
                assert row[name + "__reason"] == NOT_YET, (decision, horse, name)


# ---------------------------------------------------------------------------------------------
# #1290: the betting-time decision BET, post_utc minus 66 s
# ---------------------------------------------------------------------------------------------


def test_body_weight_values_follow_the_spec_at_the_betting_decision(
    built_bet: tuple[Path, str | None],
) -> None:
    rows = bet_store(built_bet)
    assert set(rows) == {r.key for r in RUNNERS}
    for k, want in expected(BET).items():
        assert_row(rows[k], want, (BET, k))


@pytest.mark.parametrize(
    ("horse", "at_bet"),
    [
        (HA, True),  # stamped post - 60
        (HG, True),  # stamped post - 3
        (HF, True),  # stamped post - 2 (13:08): after T-3, before BET (13:08:54)
        (HN, False),  # no post time, no stamp
    ],
)
def test_the_announced_weight_counts_at_the_betting_decision_from_its_stamp(
    built_bet: tuple[Path, str | None], horse: str, at_bet: bool
) -> None:
    runner = next(r for r in RUNNERS if r.horse_id == horse)
    row = bet_store(built_bet)[runner.key]
    if at_bet:
        assert row[KG] == pytest.approx(float(runner.kg)), horse  # type: ignore[arg-type]
        assert syn.isnull(row[KG + "__reason"]), horse
    else:
        for name in declared():
            assert syn.isnull(row[name]), (horse, name, row[name])
            assert row[name + "__reason"] == NOT_YET, (horse, name)


def test_body_weight_at_bet_is_its_own_build_not_the_t3_one(
    built_bet: tuple[Path, str | None],
) -> None:
    """A weight announced between T-3 and BET (HF, post - 2 min) is in the BET build and not in
    the T-3 one; every other row is the same at both (so a BET store copied from T-3 fails)."""
    bet, t3 = bet_store(built_bet), store(built_bet[0], "T-3")
    assert set(bet) == set(t3)
    differing = {
        k
        for k in bet
        for name in declared()
        for column in (name, name + "__reason")
        if not same(bet[k][column], t3[k][column])
    }
    assert differing == {(RB, HF)}


@pytest.mark.parametrize("day", (SAT, SUN))
def test_the_body_weight_live_builder_agrees_with_history_at_bet(
    built_bet: tuple[Path, str | None], day: date, monkeypatch: pytest.MonkeyPatch
) -> None:
    bet_store(built_bet)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(built_bet[0]))
    report = parity(BW, day, {"card": card_of(built_bet[0], day)}, decision=BET)
    assert report.status == "parity", report
    live = syn.by_key(body_weight.CONCEPT.live({"card": card_of(built_bet[0], SAT)}, BET))
    assert_row(live[(RB, HF)], expected(BET)[(RB, HF)], ("live", BET, HF))


def test_a_weight_stamped_after_the_decision_never_reaches_a_feature(data: Path) -> None:
    for decision in DECISIONS:
        build_concept(BW, decision, 2004)
    before = {dec: store(data, dec) for dec in DECISIONS}
    write_runners_block(data, "card_weights", card_weight_rows(shift=20), CARD_WEIGHTS_SCHEMA)
    for decision in DECISIONS:
        build_concept(BW, decision, 2004)
    after = {dec: store(data, dec) for dec in DECISIONS}
    unseen = {
        "T-3": [(RB, HF), (RN, HN)],
        "T-10": [(RB, HE), (RB, HF), (RB, HG), (RN, HN)],
    }
    for decision, keys in unseen.items():
        for k in keys:
            for name in declared():
                for column in (name, name + "__reason"):
                    a, b = before[decision][k][column], after[decision][k][column]
                    assert same(a, b), (decision, k, column, a, b)
    # the controls: a weight out by d moves every value it enters, the change and deviation too
    late, early = after["T-3"], after["T-10"]
    assert late[(RB, HE)][KG] == pytest.approx(540.0)
    assert late[(RB, HE)][CHANGE] == pytest.approx(540.0 - 514.0)
    assert late[(RB, HG)][KG] == pytest.approx(460.0)
    assert early[(RA, HA)][KG] == pytest.approx(506.0)
    assert early[(RA, HA)][DEV] == pytest.approx(before["T-10"][(RA, HA)][DEV] + 20.0)


def test_no_past_run_of_the_race_day_or_later_enters_the_history(data: Path) -> None:
    """Every runner's own run is in `runs`, weighed as announced; moving the weights of the
    race days' runs and of every later run changes nothing."""
    build_concept(BW, "T-3", 2004)
    before = store(data, "T-3")
    moved = [
        PastRun(p.horse_id, p.day, p.jurisdiction, p.venue, p.race_no,
                None if p.kg is None else p.kg + 30, p.scratched)
        if p.day >= SAT and not (p.horse_id == HS and p.day == SAT)
        else p
        for p in [*PAST, *own_runs()]
    ]  # fmt: skip
    write_runs(data, moved)
    build_concept(BW, "T-3", 2004)
    after = store(data, "T-3")
    for k, row in before.items():
        for name in declared():
            for column in (name, name + "__reason"):
                assert same(row[column], after[k][column]), (k, column)


# ---------------------------------------------------------------------------------------------
# Holdout
# ---------------------------------------------------------------------------------------------


def test_a_holdout_days_rows_are_never_built_and_its_runs_never_count(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn.stand_in(monkeypatch, {SAT})
    build_concept(BW, "T-3", 2004)
    rows = store(data, "T-3")
    assert set(rows) == {(RN, HN), (RS, HS)}  # SAT's rows are never built
    # HS's SAT run is held: its one remaining weight is 460 on 2004-05-09
    want = {KG: 470.0, CHANGE: 10.0, DEV: 10.0, Z: Miss(UNDEF), FIRST: 0.0}
    assert_row(rows[(RS, HS)], want, "HS with SAT held")


def test_a_held_day_inside_a_horses_history_is_skipped(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = HA_RUNS[-1].day  # HA's last run
    syn.stand_in(monkeypatch, {held})
    build_concept(BW, "T-3", 2004)
    row = store(data, "T-3")[(RA, HA)]
    kept = HA_RUNS[:-1]
    want = weighed(486.0, kept, SAT)
    assert want[CHANGE] == pytest.approx(6.0)  # against the NAR run of 2004-03-14
    assert_row(row, want, "HA with its last run's day held")


# ---------------------------------------------------------------------------------------------
# Store and live
# ---------------------------------------------------------------------------------------------


def test_the_store_file_holds_floats(built: Path) -> None:
    schema = pq.read_schema(syn.store_path(built, BW, "T-3", 2004))
    for name in declared():
        assert schema.field(name).type == pa.float64(), (name, schema.field(name).type)


@pytest.mark.parametrize(
    ("day", "decision"), [(SAT, "T-3"), (SAT, "T-10"), (SUN, "T-3"), (SUN, "T-10")]
)
def test_the_body_weight_live_builder_agrees_with_history(
    built: Path, day: date, decision: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(built))
    report = parity(BW, day, {"card": card_of(built, day)}, decision=decision)
    assert report.status == "parity", report


def test_body_weight_live_rows_are_the_days_card_with_its_values(
    built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(built))
    for decision in DECISIONS:
        live = body_weight.CONCEPT.live({"card": card_of(built, SAT)}, decision)
        got = sorted(zip(live["race_id"].astype(str), live["horse_id"].astype(str), strict=True))
        assert got == sorted(r.key for r in RUNNERS if r.day == SAT)
        by = syn.by_key(live)
        want = expected(decision)
        for k in ((RA, HA), (RB, HE), (RB, HG), (RA, HB)):
            assert_row(by[k], want[k], ("live", decision, k))


def test_the_stamps_the_fixture_relies_on() -> None:
    """The late stamps sit where the tests say, against post_utc minus 3 and 10 minutes."""
    for horse, minutes in ((HE, 5), (HF, 2), (HG, 3)):
        r = BY_KEY[(RB, horse)]
        stamp = jst(r.day, r.stamp)  # type: ignore[arg-type]
        assert r.post_utc - stamp == timedelta(minutes=minutes), horse  # type: ignore[operator]
    assert len(HF_RUNS) == 2 and all(p.kg is not None and not p.scratched for p in HF_RUNS)
