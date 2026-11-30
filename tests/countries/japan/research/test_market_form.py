"""Ticket #811: market-relative jockey and trainer form (the form member's features).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.market_form``:

- A *runs* frame has one row per starter: ``race_id, race_date`` (a ``datetime.date``, the local
  race day), ``horse_id, jockey_code, trainer_code, actual_wt_kg, race_class, surface, won``
  (1 for finish_pos 1, else 0), ``q_final`` (the final Win chance 1/win_odds normalised to sum 1
  over the race's starters) and ``era_pre_reform`` (int, 1 before 2014-06-07, D10 as amended).
- ``load_runs(start, end) -> DataFrame``: the runs of the jravan ``runners`` joined to the jravan
  ``races`` with ``start <= race_date <= end``, read through ``models.v0.store.read_store_table``
  with ``source="jravan"`` and ``full_era=True`` (so a start before 2014-06-07 is not refused);
  scratched runners (no final odds) are not runs; holdout days are never returned (D14).
- ``ae_table(runs, *, subject, as_of, window_days, prior, by=()) -> DataFrame``: per subject,
  the shrunk A/E ``(wins + prior) / (sum of q_final + prior)`` over its runs with
  ``as_of - window_days <= race_date < as_of`` (the race day itself never counts: results count
  from the next day) that are not on a holdout day (``core.eval.holdout.is_holdout_day``).
  ``subject`` is ``"jockey"`` (key column jockey_code), ``"trainer"`` (trainer_code) or
  ``"pair"`` (jockey_code and trainer_code); anything else is a ValueError. ``by`` adds split
  columns (``("race_class",)``, ``("surface",)``). The key and split columns are ordinary
  columns, one row per key, with ``n_runs``, ``wins``, ``expected`` (the q_final sum) and ``ae``.
  A subject without a run in the window has no row.
- ``form_features(card, runs, *, race_date, prior) -> DataFrame``: one row per card row
  (card columns ``race_id, horse_id, jockey_code, trainer_code, actual_wt_kg``), with race_id,
  horse_id and every column of ``FEATURES`` (a tuple), as of ``race_date`` with only the runs
  before it (and none on a holdout day):

  * ``jockey_ae_{30,90,365}``, ``trainer_ae_{30,90,365}``, ``pair_ae_{30,90,365}``: the card
    row's subject's ae over that window; a subject with no run in it gets the prior's own
    value, 1.0 (never NaN: the mining harness drops a race where any runner lacks a feature);
  * ``jockey_changed``: 1 when the horse's last run before race_date had another jockey, else 0
    (0 for a horse with no run before race_date);
  * ``jockey_ae_delta``: jockey_ae_365 of today's jockey minus the 365-day ae (same as_of, same
    prior) of the last run's jockey; 0 when the jockey is unchanged or there is no last run;
  * ``new_trainer``: 1 when the horse has run before race_date but never for today's trainer,
    else 0 (0 for a debut, and 0 for a horse back with a trainer it ran for before);
  * ``weight_vs_standard_kg``: actual_wt_kg minus the race's standard, the most common
    actual_wt_kg among the race's card rows (a tie goes to the heavier weight): negative for an
    apprentice's allowance;
  * ``trainer_layoff_ae``: the trainer's 365-day ae over the runs where the horse's previous run
    (in ``runs``, any age) was 60 or more days earlier; ``trainer_debut_ae``: over the runs that
    were the horse's first run in ``runs``; 1.0 without such a run.

Every frame is synthetic and in memory, except ``load_runs``'s: a two-table jravan store written
under tmp_path, HORSETRACK_DATA_DIR pointing there. Holdout days come from the committed
definition (``is_holdout_day``); the holdout is never opened. Expected values are worked out by
hand or by the small reference ``ref_ae`` below, never by the code under test.
"""

from __future__ import annotations

import functools
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.store.build import arrow_schema

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.research.market_form import ae_table, form_features, load_runs

from horsetrack.countries.japan.research import market_form

COUNTRY = "japan"
DATA_VAR = "HORSETRACK_DATA_DIR"
WINDOWS = (30, 90, 365)
SUBJECTS = ("jockey", "trainer", "pair")
KEYS = {
    "jockey": ("jockey_code",),
    "trainer": ("trainer_code",),
    "pair": ("jockey_code", "trainer_code"),
}
AE_FEATURES = tuple(f"{s}_ae_{w}" for s in SUBJECTS for w in WINDOWS)
FEATURES = (
    *AE_FEATURES,
    "jockey_changed",
    "jockey_ae_delta",
    "new_trainer",
    "weight_vs_standard_kg",
    "trainer_layoff_ae",
    "trainer_debut_ae",
)
RACE_DAY = date(2019, 6, 30)


# --------------------------------------------------------------------------- helpers


def runs_frame(rows) -> pd.DataFrame:
    """A runs frame from (race_date, horse_id, jockey_code, trainer_code, won, q_final[, race_class,
    surface]) tuples; every run its own race."""
    out = []
    for i, row in enumerate(rows):
        day, horse, jockey, trainer, won, q = row[:6]
        race_class = row[6] if len(row) > 6 else "allowance"
        surface = row[7] if len(row) > 7 else "turf"
        out.append(
            {
                "race_id": f"jra:{day.isoformat()}:TOK:{i % 12 + 1:02d}-{i}",
                "race_date": day,
                "horse_id": horse,
                "jockey_code": jockey,
                "trainer_code": trainer,
                "actual_wt_kg": 57.0,
                "race_class": race_class,
                "surface": surface,
                "won": int(won),
                "q_final": float(q),
                "era_pre_reform": int(day < date(2014, 6, 7)),
            }
        )
    return pd.DataFrame(out)


def card_frame(rows) -> pd.DataFrame:
    """A card from (race_id, horse_id, jockey_code, trainer_code[, actual_wt_kg]) tuples."""
    return pd.DataFrame(
        [
            {
                "race_id": r[0],
                "horse_id": r[1],
                "jockey_code": r[2],
                "trainer_code": r[3],
                "actual_wt_kg": float(r[4]) if len(r) > 4 else 57.0,
            }
            for r in rows
        ]
    )


@functools.cache
def is_held(day: date) -> bool:
    return is_holdout_day(COUNTRY, day)


def ref_ae(rows, *, as_of, window, prior, jockey=None, trainer=None) -> float:
    """The shrunk A/E from the tuples themselves: runs in [as_of - window, as_of), not holdout,
    of `jockey` and/or `trainer` (None: any)."""
    lo = as_of - timedelta(days=window)
    sel = [
        r
        for r in rows
        if lo <= r[0] < as_of
        and not is_held(r[0])
        and jockey in (None, r[2])
        and trainer in (None, r[3])
    ]
    wins = sum(int(r[4]) for r in sel)
    q = sum(float(r[5]) for r in sel)
    return (wins + prior) / (q + prior)


def one_row(table: pd.DataFrame, **keys) -> pd.Series:
    mask = np.ones(len(table), dtype=bool)
    for col, value in keys.items():
        mask &= (table[col] == value).to_numpy()
    hit = table[mask]
    assert len(hit) == 1, f"expected one row for {keys}, got {len(hit)}"
    return hit.iloc[0]


def by_horse(features: pd.DataFrame, card: pd.DataFrame) -> dict[str, pd.Series]:
    assert len(features) == len(card)
    assert set(zip(features["race_id"], features["horse_id"], strict=True)) == set(
        zip(card["race_id"], card["horse_id"], strict=True)
    )
    return {row.horse_id: row for _, row in features.iterrows()}


# --------------------------------------------------------------------------- DoD: hand values


@pytest.mark.parametrize(
    ("wins", "qs", "prior", "expected"),
    [
        (6, [0.5] * 8, 10.0, 16 / 14),  # the ticket's case: 6 wins, q sum 4.0, prior 10
        (6, [0.5] * 8, 0.0, 6 / 4),
        (6, [0.5] * 8, 2.0, 8 / 6),
        (1, [0.25] * 10, 10.0, 11 / 12.5),
        (0, [0.2, 0.4], 10.0, 10 / 10.6),
        (3, [0.9, 0.8, 0.7], 1.0, 4 / 3.4),
    ],
)
def test_ae_is_shrunk_wins_over_expected(wins, qs, prior, expected):
    """(wins + prior) / (sum q_final + prior), per jockey, for J1 beside two other jockeys whose
    runs must not leak into J1's row."""
    day = RACE_DAY - timedelta(days=3)
    j1 = [(day, f"H{i}", "J1", "T1", int(i < wins), q) for i, q in enumerate(qs)]
    others = [
        (day, "X1", "J2", "T1", 1, 0.05),
        (day, "X2", "J2", "T2", 1, 0.10),
        (day, "X3", "J3", "T2", 0, 0.70),
    ]
    table = ae_table(
        runs_frame(j1 + others), subject="jockey", as_of=RACE_DAY, window_days=30, prior=prior
    )
    row = one_row(table, jockey_code="J1")
    assert row["ae"] == pytest.approx(expected, rel=1e-12)
    assert int(row["wins"]) == wins
    assert int(row["n_runs"]) == len(qs)
    assert row["expected"] == pytest.approx(sum(qs), rel=1e-12)
    assert one_row(table, jockey_code="J2")["ae"] == pytest.approx((2 + prior) / (0.15 + prior))
    assert one_row(table, jockey_code="J3")["ae"] == pytest.approx(prior / (0.7 + prior))


# offset in days before as_of -> (won, q_final); each q distinct so every window's sum is unique
OFFSETS = {
    -1: (1, 20.48),  # the day after: never counts
    0: (1, 10.24),  # the race day itself: never counts
    1: (1, 0.01),
    29: (0, 0.02),
    30: (1, 0.04),
    31: (0, 0.08),
    89: (1, 0.16),
    90: (0, 0.32),
    91: (1, 0.64),
    364: (0, 1.28),
    365: (1, 2.56),
    366: (0, 5.12),
}


@pytest.mark.parametrize(
    ("shift", "window", "wins", "q_sum"),
    [
        # as_of = RACE_DAY: offsets 1..window count
        (0, 1, 1, 0.01),
        (0, 30, 2, 0.07),
        (0, 90, 3, 0.63),
        (0, 365, 5, 5.11),
        # as_of one day later: the race-day run (now 1 day old) counts, the day-after run
        # (now the race day) does not, and every boundary moves by one
        (1, 1, 1, 10.24),
        (1, 30, 2, 10.27),  # offsets 0,1,29 -> days 1,2,30
        (1, 90, 4, 10.55),  # + 30, 31, 89
        (1, 365, 5, 12.79),  # + 90, 91, 364
    ],
)
def test_only_runs_before_the_race_day_count(shift, window, wins, q_sum):
    """As-of: a run on the race day or after never counts; a run counts from the next day; the
    window reaches back exactly window_days (as_of - window_days included, one day more not)."""
    rows = [
        (RACE_DAY - timedelta(days=d), f"H{d + 10}", "J1", "T1", won, q)
        for d, (won, q) in OFFSETS.items()
    ]
    runs = runs_frame(rows)
    as_of = RACE_DAY + timedelta(days=shift)
    for prior in (1.0, 4.0):
        table = ae_table(runs, subject="jockey", as_of=as_of, window_days=window, prior=prior)
        row = one_row(table, jockey_code="J1")
        assert int(row["wins"]) == wins
        assert row["expected"] == pytest.approx(q_sum, abs=1e-9)
        assert row["ae"] == pytest.approx((wins + prior) / (q_sum + prior), rel=1e-9)
    # nothing before as_of within the window: no row at all
    empty = ae_table(
        runs_frame(
            [
                (RACE_DAY, "H1", "J1", "T1", 1, 0.3),
                (RACE_DAY + timedelta(days=4), "H2", "J1", "T1", 1, 0.3),
            ]
        ),
        subject="jockey",
        as_of=RACE_DAY,
        window_days=365,
        prior=1.0,
    )
    assert "J1" not in set(empty.get("jockey_code", pd.Series(dtype=object)))


def test_subjects_and_class_and_surface_splits():
    """The pair is its own subject; `by` splits a subject's runs by race_class or surface."""
    d = RACE_DAY - timedelta(days=10)
    rows = [
        (d, "A1", "J1", "T1", 1, 0.30, "maiden", "turf"),
        (d, "A2", "J1", "T1", 1, 0.20, "G1", "turf"),
        (d, "A3", "J1", "T2", 0, 0.50, "maiden", "dirt"),
        (d, "A4", "J2", "T1", 1, 0.10, "maiden", "dirt"),
        (d, "A5", "J2", "T2", 0, 0.40, "G1", "turf"),
        (d, "A6", "J2", "T2", 1, 0.25, "G1", "dirt"),
    ]
    runs = runs_frame(rows)
    prior = 3.0

    def ae(w, q):
        return (w + prior) / (q + prior)

    kw = dict(as_of=RACE_DAY, window_days=30, prior=prior)
    jockey = ae_table(runs, subject="jockey", **kw)
    assert one_row(jockey, jockey_code="J1")["ae"] == pytest.approx(ae(2, 1.0))
    assert one_row(jockey, jockey_code="J2")["ae"] == pytest.approx(ae(2, 0.75))
    trainer = ae_table(runs, subject="trainer", **kw)
    assert one_row(trainer, trainer_code="T1")["ae"] == pytest.approx(ae(3, 0.60))
    assert one_row(trainer, trainer_code="T2")["ae"] == pytest.approx(ae(1, 1.15))
    pair = ae_table(runs, subject="pair", **kw)
    assert len(pair) == 4
    assert one_row(pair, jockey_code="J1", trainer_code="T1")["ae"] == pytest.approx(ae(2, 0.5))
    assert one_row(pair, jockey_code="J1", trainer_code="T2")["ae"] == pytest.approx(ae(0, 0.5))
    assert one_row(pair, jockey_code="J2", trainer_code="T1")["ae"] == pytest.approx(ae(1, 0.1))
    assert one_row(pair, jockey_code="J2", trainer_code="T2")["ae"] == pytest.approx(ae(1, 0.65))

    surface = ae_table(runs, subject="jockey", by=("surface",), **kw)
    assert len(surface) == 4
    assert one_row(surface, jockey_code="J1", surface="turf")["ae"] == pytest.approx(ae(2, 0.5))
    assert one_row(surface, jockey_code="J1", surface="dirt")["ae"] == pytest.approx(ae(0, 0.5))
    assert one_row(surface, jockey_code="J2", surface="dirt")["ae"] == pytest.approx(ae(2, 0.35))
    assert one_row(surface, jockey_code="J2", surface="turf")["ae"] == pytest.approx(ae(0, 0.4))
    klass = ae_table(runs, subject="trainer", by=("race_class",), **kw)
    assert one_row(klass, trainer_code="T1", race_class="maiden")["ae"] == pytest.approx(ae(2, 0.4))
    assert one_row(klass, trainer_code="T1", race_class="G1")["ae"] == pytest.approx(ae(1, 0.2))
    assert one_row(klass, trainer_code="T2", race_class="G1")["ae"] == pytest.approx(ae(1, 0.65))
    assert one_row(klass, trainer_code="T2", race_class="maiden")["ae"] == pytest.approx(ae(0, 0.5))

    with pytest.raises(ValueError):
        ae_table(runs, subject="owner", **kw)


def _grid_rows():
    rng = np.random.default_rng(811)
    start = date(2018, 5, 1)
    rows = []
    for _ in range(260):
        day = start + timedelta(days=int(rng.integers(0, 440)))  # to 2019-07-14: some after
        rows.append(
            (
                day,
                f"G{int(rng.integers(0, 60)):03d}",
                f"J{int(rng.integers(1, 5))}",
                f"T{int(rng.integers(1, 4))}",
                int(rng.random() < 0.2),
                round(float(rng.uniform(0.02, 0.45)), 4),
            )
        )
    return rows


def test_form_ae_columns_match_hand_values():
    """Every subject x window A/E column of form_features, for a spread of card rows, equals the
    reference over the fixture's own tuples; an unseen jockey or pair gets 1.0; no NaN."""
    rows = _grid_rows()
    runs = runs_frame(rows)
    card = card_frame(
        [
            ("jra:2019-06-30:TOK:11", "C1", "J1", "T1"),
            ("jra:2019-06-30:TOK:11", "C2", "J2", "T3"),
            ("jra:2019-06-30:TOK:11", "C3", "J3", "T2"),
            ("jra:2019-06-30:TOK:11", "C4", "J4", "T1"),
            ("jra:2019-06-30:TOK:12", "C5", "J9", "T2"),  # a jockey with no run at all
            ("jra:2019-06-30:TOK:12", "C6", "J1", "T9"),  # a trainer with no run at all
            ("jra:2019-06-30:TOK:12", "C7", "J2", "T2"),
        ]
    )
    assert set(market_form.FEATURES) == set(FEATURES)
    for prior in (2.0, 7.5):
        out = form_features(card, runs, race_date=RACE_DAY, prior=prior)
        assert {"race_id", "horse_id", *FEATURES} <= set(out.columns)
        assert not out[list(FEATURES)].isna().any().any()
        rows_by = by_horse(out, card)
        for _, c in card.iterrows():
            got = rows_by[c.horse_id]
            for w in WINDOWS:
                kw = dict(as_of=RACE_DAY, window=w, prior=prior)
                j = ref_ae(rows, jockey=c.jockey_code, **kw)
                t = ref_ae(rows, trainer=c.trainer_code, **kw)
                p = ref_ae(rows, jockey=c.jockey_code, trainer=c.trainer_code, **kw)
                assert got[f"jockey_ae_{w}"] == pytest.approx(j, rel=1e-9), (c.horse_id, w)
                assert got[f"trainer_ae_{w}"] == pytest.approx(t, rel=1e-9), (c.horse_id, w)
                assert got[f"pair_ae_{w}"] == pytest.approx(p, rel=1e-9), (c.horse_id, w)
        for w in WINDOWS:
            assert rows_by["C5"][f"jockey_ae_{w}"] == pytest.approx(1.0)
            assert rows_by["C5"][f"pair_ae_{w}"] == pytest.approx(1.0)
            assert rows_by["C6"][f"trainer_ae_{w}"] == pytest.approx(1.0)
    # the premise: the windows differ, so a single-window answer cannot pass
    j1 = {round(ref_ae(rows, as_of=RACE_DAY, window=w, prior=2.0, jockey="J1"), 9) for w in WINDOWS}
    assert len(j1) == 3


def test_jockey_change_and_delta_ae():
    """jockey_changed reads the horse's last run strictly before race_date; jockey_ae_delta is
    today's jockey's 365-day A/E minus the last run's jockey's, both as of race_date."""
    R = RACE_DAY
    background = [  # gives J1, J2, J3 distinct records
        (R - timedelta(days=40), "B1", "J1", "T3", 1, 0.10),
        (R - timedelta(days=41), "B2", "J1", "T3", 1, 0.20),
        (R - timedelta(days=42), "B3", "J2", "T3", 0, 0.60),
        (R - timedelta(days=43), "B4", "J3", "T3", 1, 0.05),
        (R - timedelta(days=44), "B5", "J3", "T3", 0, 0.15),
    ]
    history = [
        (date(2019, 5, 1), "H1", "J1", "T1", 0, 0.20),
        (date(2019, 5, 5), "H2", "J1", "T1", 0, 0.30),
        (date(2019, 3, 1), "H4", "J2", "T1", 1, 0.25),
        (date(2019, 5, 10), "H4", "J1", "T1", 0, 0.10),
        (date(2019, 5, 12), "H5", "J2", "T2", 0, 0.35),
        (R, "H5", "J3", "T2", 1, 0.40),  # the race day's own result: never the last run
        (date(2019, 4, 1), "H6", "J3", "T2", 0, 0.30),
        (R + timedelta(days=7), "H6", "J1", "T2", 1, 0.50),  # a later run: never the last run
    ]
    rows = background + history
    runs = runs_frame(rows)
    card = card_frame(
        [
            ("jra:2019-06-30:TOK:05", "H1", "J2", "T1"),  # J1 -> J2
            ("jra:2019-06-30:TOK:05", "H2", "J1", "T1"),  # unchanged
            ("jra:2019-06-30:TOK:05", "H3", "J1", "T1"),  # debut
            ("jra:2019-06-30:TOK:05", "H4", "J3", "T1"),  # last run J1 (not J2) -> J3
            ("jra:2019-06-30:TOK:06", "H5", "J2", "T2"),  # last run before today J2: unchanged
            ("jra:2019-06-30:TOK:06", "H6", "J3", "T2"),  # last run before today J3: unchanged
        ]
    )
    for prior in (1.0, 6.0):

        def ae(jockey, prior=prior):
            return ref_ae(rows, as_of=R, window=365, prior=prior, jockey=jockey)

        assert len({round(ae(j), 9) for j in ("J1", "J2", "J3")}) == 3  # premise
        out = by_horse(form_features(card, runs, race_date=R, prior=prior), card)
        expected = {
            "H1": (1, ae("J2") - ae("J1")),
            "H2": (0, 0.0),
            "H3": (0, 0.0),
            "H4": (1, ae("J3") - ae("J1")),
            "H5": (0, 0.0),
            "H6": (0, 0.0),
        }
        for horse, (changed, delta) in expected.items():
            assert int(out[horse]["jockey_changed"]) == changed, horse
            assert out[horse]["jockey_ae_delta"] == pytest.approx(delta, abs=1e-12), horse
            assert out[horse]["jockey_ae_365"] == pytest.approx(
                ae(card.set_index("horse_id").loc[horse, "jockey_code"]), rel=1e-9
            )


def test_first_run_for_a_new_trainer():
    """new_trainer is 1 when the horse ran before race_date but never for today's trainer."""
    R = RACE_DAY
    rows = [
        (date(2019, 1, 5), "N1", "J1", "T1", 0, 0.2),
        (date(2019, 4, 5), "N1", "J1", "T1", 0, 0.2),
        (date(2019, 4, 6), "N2", "J1", "T1", 0, 0.2),
        (date(2019, 2, 7), "N4", "J1", "T2", 0, 0.2),
        (R, "N4", "J1", "T1", 1, 0.3),  # today's own result for T1: never counts
        (date(2019, 2, 8), "N5", "J1", "T2", 0, 0.2),
        (date(2019, 5, 8), "N5", "J1", "T1", 0, 0.2),
        (date(2019, 3, 9), "N6", "J2", "T3", 0, 0.2),
        (R + timedelta(days=14), "N6", "J2", "T1", 0, 0.2),  # a later run for T1: never counts
        (date(2018, 9, 1), "N7", "J2", "T1", 0, 0.2),
        (date(2019, 4, 20), "N7", "J2", "T3", 0, 0.2),
    ]
    card = card_frame(
        [
            ("jra:2019-06-30:HSN:01", "N1", "J1", "T2"),  # always T1 before -> 1
            ("jra:2019-06-30:HSN:01", "N2", "J1", "T1"),  # same trainer -> 0
            ("jra:2019-06-30:HSN:01", "N3", "J1", "T1"),  # debut -> 0
            ("jra:2019-06-30:HSN:02", "N4", "J1", "T1"),  # T1 only today -> 1
            ("jra:2019-06-30:HSN:02", "N5", "J1", "T1"),  # T1 last time -> 0
            ("jra:2019-06-30:HSN:02", "N6", "J2", "T1"),  # T1 only after today -> 1
            ("jra:2019-06-30:HSN:03", "N7", "J2", "T1"),  # back to a former trainer -> 0
        ]
    )
    out = by_horse(form_features(card, runs_frame(rows), race_date=R, prior=5.0), card)
    expected = {"N1": 1, "N2": 0, "N3": 0, "N4": 1, "N5": 0, "N6": 1, "N7": 0}
    assert {h: int(out[h]["new_trainer"]) for h in expected} == expected


def test_weight_against_the_race_standard():
    """weight_vs_standard_kg: actual_wt_kg minus the race's most common weight (tie: heavier)."""
    races = {
        "jra:2019-06-30:KYO:01": ([57, 57, 54, 55, 57], [0, 0, -3, -2, 0]),
        "jra:2019-06-30:KYO:02": ([57, 55, 55, 53, 54], [2, 0, 0, -2, -1]),
        "jra:2019-06-30:KYO:03": ([56, 56, 55, 55, 52], [0, 0, -1, -1, -4]),
        "jra:2019-06-30:KYO:04": ([54.0, 54.0, 52.0], [0, 0, -2]),
    }
    card_rows, expected = [], {}
    for race_id, (weights, deltas) in races.items():
        for k, (wt, delta) in enumerate(zip(weights, deltas, strict=True)):
            horse = f"{race_id[-2:]}-{k}"
            card_rows.append((race_id, horse, f"J{k}", "T1", wt))
            expected[horse] = delta
    card = card_frame(card_rows)
    runs = runs_frame([(RACE_DAY - timedelta(days=5), "Z1", "J0", "T1", 1, 0.3)])
    out = by_horse(form_features(card, runs, race_date=RACE_DAY, prior=5.0), card)
    for horse, delta in expected.items():
        assert out[horse]["weight_vs_standard_kg"] == pytest.approx(delta), horse


def test_trainer_layoff_and_debut_ae():
    """trainer_layoff_ae: the trainer's 365-day A/E over runs 60+ days after the horse's previous
    run (looked up over every run, older than the window too); trainer_debut_ae: over the horses'
    first runs. 1.0 without such a run."""
    R = RACE_DAY
    rows = [
        (date(2019, 1, 1), "L1", "J1", "T1", 0, 0.20),  # debut (T1)
        (date(2019, 3, 2), "L1", "J1", "T1", 1, 0.30),  # 60 days after: layoff (T1)
        (date(2019, 3, 20), "L1", "J1", "T1", 1, 0.50),  # 18 days: neither
        (date(2018, 12, 1), "L2", "J2", "T2", 0, 0.15),  # debut (T2)
        (date(2019, 1, 29), "L2", "J2", "T1", 1, 0.40),  # 59 days: neither
        (date(2019, 2, 10), "L3", "J2", "T1", 1, 0.25),  # debut (T1)
        (date(2017, 1, 1), "L4", "J1", "T1", 1, 0.90),  # debut outside the window
        (date(2019, 5, 1), "L4", "J1", "T1", 0, 0.35),  # layoff, previous run outside the window
        (R, "L5", "J1", "T1", 1, 0.45),  # a debut on the race day itself: never counts
        (R + timedelta(days=90), "L1", "J1", "T1", 1, 0.45),  # a later layoff: never counts
    ]
    card = card_frame(
        [
            ("jra:2019-06-30:NAK:07", "K1", "J1", "T1"),
            ("jra:2019-06-30:NAK:07", "K2", "J2", "T2"),
            ("jra:2019-06-30:NAK:07", "K3", "J2", "T3"),
        ]
    )
    for prior in (2.0, 5.0):
        out = by_horse(form_features(card, runs_frame(rows), race_date=R, prior=prior), card)
        assert out["K1"]["trainer_layoff_ae"] == pytest.approx((1 + prior) / (0.65 + prior))
        assert out["K1"]["trainer_debut_ae"] == pytest.approx((1 + prior) / (0.45 + prior))
        assert out["K2"]["trainer_layoff_ae"] == pytest.approx(1.0)
        assert out["K2"]["trainer_debut_ae"] == pytest.approx(prior / (0.15 + prior))
        assert out["K3"]["trainer_layoff_ae"] == pytest.approx(1.0)
        assert out["K3"]["trainer_debut_ae"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- D10, D14 and the store


def _store_row(schema: pa.Schema, **values) -> dict:
    row = {name: None for name in schema.names}
    row.update(values)
    return row


def _write_jravan(tmp_path, monkeypatch, races, runners):
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(DATA_VAR, str(data))
    root = data / "processed" / "jravan"
    root.mkdir(parents=True)
    for name, rows in (("races", races), ("runners", runners)):
        schema = arrow_schema(name)
        table = pa.Table.from_pylist([_store_row(schema, **r) for r in rows], schema=schema)
        table = table.sort_by([("race_date", "ascending"), ("race_id", "ascending")])
        pq.write_table(table, root / f"{name}.parquet", row_group_size=4)


def _dev_and_held(start: date, n: int) -> tuple[list[date], list[date]]:
    dev, held = [], []
    day = start
    while len(dev) < n or len(held) < n:
        (held if is_holdout_day(COUNTRY, day) else dev).append(day)
        day += timedelta(days=1)
    return dev[:n], held[:n]


# race_id -> (race_date, race_class, surface, [(horse_id, jockey, trainer, odds, finish_pos)])
def _store_races():
    dev, held = _dev_and_held(date(2026, 11, 28), 1)
    return {
        "jra:2010-05-01:TOK:01": (
            date(2010, 5, 1),
            "allowance",
            "turf",
            [("P1", "J1", "T1", 2.0, 1), ("P2", "J2", "T1", 4.0, 2), ("P3", "J3", "T2", 8.0, 3)],
        ),
        "jra:2016-05-01:KYO:02": (
            date(2016, 5, 1),
            "maiden",
            "dirt",
            [("Q1", "J1", "T2", 1.5, 2), ("Q2", "J2", "T2", 3.0, 1), ("Q3", "J3", "T1", 4.0, 3)],
        ),
        f"jra:{dev[0].isoformat()}:NAK:03": (
            dev[0],
            "G3",
            "turf",
            [("R1", "J1", "T1", 2.5, 1), ("R2", "J2", "T2", 2.5, 2)],
        ),
        f"jra:{held[0].isoformat()}:NAK:04": (
            held[0],
            "G2",
            "turf",
            [("S1", "J1", "T1", 2.0, 1), ("S2", "J2", "T2", 2.0, 2)],
        ),
    }


def _write_store_races(tmp_path, monkeypatch):
    races, runners = [], []
    for race_id, (day, klass, surface, field) in _store_races().items():
        venue, race_no = race_id.split(":")[2], int(race_id.split(":")[3])
        races.append(
            dict(
                jurisdiction="jra", race_id=race_id, race_date=day, venue=venue, race_no=race_no,
                race_class=klass, surface=surface, distance_m=1600, status="result",
            )
        )  # fmt: skip
        for no, (horse, jockey, trainer, odds, pos) in enumerate(field, start=1):
            runners.append(
                dict(
                    jurisdiction="jra", race_id=race_id, race_date=day, venue=venue,
                    race_no=race_no, horse_id=horse, horse_no=no, jockey_code=jockey,
                    trainer_code=trainer, actual_wt_kg=57.0 - no, win_odds=odds, finish_pos=pos,
                    is_scratched=False,
                )
            )  # fmt: skip
        runners.append(  # a scratched runner: no odds, no result, not a run
            dict(
                jurisdiction="jra", race_id=race_id, race_date=day, venue=venue, race_no=race_no,
                horse_id=f"X-{race_id}", horse_no=len(field) + 1, jockey_code="J9",
                trainer_code="T9", actual_wt_kg=55.0, win_odds=None, finish_pos=None,
                is_scratched=True,
            )
        )  # fmt: skip
    _write_jravan(tmp_path, monkeypatch, races, runners)


@pytest.mark.parametrize(
    ("start", "end"),
    [(date(2005, 1, 1), date(2016, 12, 31)), (date(2010, 5, 1), date(2027, 1, 31))],
)
def test_full_era_runs_carry_the_era_column(tmp_path, monkeypatch, start, end):
    """D10 as amended: load_runs reads the full era (a start before 2014-06-07 is not refused);
    each run carries era_pre_reform, the race's class and surface, won and q_final (1/odds
    normalised over the race's starters); scratched runners are not runs; holdout days are not
    returned (D14)."""
    _write_store_races(tmp_path, monkeypatch)
    runs = load_runs(start, end)
    for col in (
        "race_id", "race_date", "horse_id", "jockey_code", "trainer_code", "actual_wt_kg",
        "race_class", "surface", "won", "q_final", "era_pre_reform",
    ):  # fmt: skip
        assert col in runs.columns, col
    expected = {}
    for race_id, (day, klass, surface, field) in _store_races().items():
        if not (start <= day <= end) or is_holdout_day(COUNTRY, day):
            continue
        inv = sum(1 / f[3] for f in field)
        for horse, jockey, trainer, odds, pos in field:
            expected[horse] = dict(
                race_id=race_id, jockey_code=jockey, trainer_code=trainer, race_class=klass,
                surface=surface, won=int(pos == 1), q_final=(1 / odds) / inv,
                era_pre_reform=int(day < date(2014, 6, 7)), race_date=day,
            )  # fmt: skip
    assert sorted(runs["horse_id"]) == sorted(expected)
    assert len(runs) == len(expected)
    for _, row in runs.iterrows():
        want = expected[row["horse_id"]]
        assert pd.Timestamp(row["race_date"]).date() == want["race_date"]
        for col in ("race_id", "jockey_code", "trainer_code", "race_class", "surface"):
            assert row[col] == want[col], (row["horse_id"], col)
        assert int(row["won"]) == want["won"]
        assert int(row["era_pre_reform"]) == want["era_pre_reform"], row["horse_id"]
        assert row["q_final"] == pytest.approx(want["q_final"], rel=1e-12)
    # the premise: both eras are in every span asked here
    assert {v["era_pre_reform"] for v in expected.values()} == {0, 1}


def test_holdout_days_never_enter_a_table():
    """D14: runs on a holdout day (the committed definition) never enter an A/E table, nor the
    form features (a horse's last run on a holdout day is not its last run)."""
    dev, held = _dev_and_held(date(2026, 11, 28), 4)
    as_of = max(dev[-1], held[-1]) + timedelta(days=1)
    while is_holdout_day(COUNTRY, as_of):
        as_of += timedelta(days=1)
    rows = []
    for k, day in enumerate(dev):
        rows.append((day, f"D{k}", "J1", "T1", k % 2, 0.05 * (k + 1)))
    for k, day in enumerate(held):
        rows.append((day, f"E{k}", "J1", "T1", 1, 0.9))  # loud: every holdout run a win
    rows.append((dev[0], "M1", "J1", "T2", 0, 0.30))
    rows.append((held[-1], "M1", "J2", "T2", 1, 0.10))  # M1's holdout run, with another jockey
    runs = runs_frame(rows)
    dev_rows = [r for r in rows if not is_held(r[0])]
    assert len(dev_rows) < len(rows)  # the premise: the fixture holds holdout runs

    prior = 3.0
    for subject in SUBJECTS:
        table = ae_table(runs, subject=subject, as_of=as_of, window_days=365, prior=prior)
        key = {
            "jockey": {"jockey_code": "J1"},
            "trainer": {"trainer_code": "T1"},
            "pair": {"jockey_code": "J1", "trainer_code": "T1"},
        }[subject]
        row = one_row(table, **key)
        col_of = {"jockey_code": 2, "trainer_code": 3}
        sel = [r for r in dev_rows if all(r[col_of[c]] == v for c, v in key.items())]
        assert int(row["n_runs"]) == len(sel), subject
        assert row["ae"] == pytest.approx(
            (sum(r[4] for r in sel) + prior) / (sum(r[5] for r in sel) + prior)
        ), subject
        if "jockey_code" in table.columns:  # J2 rode only on a holdout day: no row
            assert "J2" not in set(table["jockey_code"])
    card = card_frame(
        [
            (f"jra:{as_of.isoformat()}:TOK:01", "M1", "J1", "T2"),
            (f"jra:{as_of.isoformat()}:TOK:01", "W1", "J2", "T1"),
        ]
    )
    out = by_horse(form_features(card, runs, race_date=as_of, prior=prior), card)
    assert int(out["M1"]["jockey_changed"]) == 0  # its last development run was with J1
    for w in WINDOWS:
        assert out["W1"][f"jockey_ae_{w}"] == pytest.approx(1.0)  # J2 rode only on a holdout day
        assert out["M1"][f"jockey_ae_{w}"] == pytest.approx(
            ref_ae(rows, as_of=as_of, window=w, prior=prior, jockey="J1")
        )
