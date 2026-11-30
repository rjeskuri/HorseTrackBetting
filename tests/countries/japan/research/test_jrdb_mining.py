"""Ticket #823: JRDB's indices at t against the crowd, the private member `jrdb_v1` (epic #790).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.jrdb_mining``:

``jrdb_features(pre_race, board, *, checkpoint) -> pd.DataFrame``

- ``pre_race``: rows of the store table ``jrdb_pre_race`` (``jrdb/tables.py``): its key columns
  (jurisdiction, race_id, race_date, horse_no, horse_id, race_key, jrdb_horse_id, matched_by) and
  family columns ``kyi_*``, ``cyb_*``, ``kka_*`` (others may be present and are ignored). Known
  from 00:00 JST of the race day (availability.yaml's ``jrdb_pre_race`` rule), so every
  checkpoint of the race day reads them. A source column absent from ``pre_race`` reads as null
  (a family JRDB did not deliver).
- ``board``: the crowd's Win board at the checkpoints, one row per runner x checkpoint, in
  ``money_flow.labels_and_boards``'s shape plus horse_no: race_id, horse_no, horse_id (the
  spine's), checkpoint, win_odds (NaN when unpriced). Only the rows with checkpoint == k are
  read; a board row for another checkpoint is never read.
- Rows are matched on (race_id, horse_no): a JRDB row's horse_id is not the spine's.
- Output: one row per board row at checkpoint k (no more, no fewer), columns ``KEYS``
  (race_id, horse_no, horse_id: the board's, checkpoint = k) then every name of ``FEATURES``,
  each numeric. A runner JRDB does not print has every JRDB feature null.

  * the indices pass through under their source names (``PASS_THROUGH`` below): IDM, the total,
    info, training, stable, upset and longshot indices, the pace and position indices, the days
    since stabled, CYB's workout and fitness indices and every ``kka_*`` column of ``FEATURES``;
  * ``base_odds_gap`` = kyi_base_odds minus the board's win_odds at checkpoint k (null when
    either is null);
  * the string codes (kyi_pace_forecast, kyi_grazing_farm, kyi_grazing_farm_rank,
    cyb_fitness_change) enter as numeric features under names of the coder's choosing: a change
    of the code changes the runner's features.
- TYB (no release rule: availability.yaml keeps ``tyb_`` a label prefix of ``jrdb_pre_race``):
  a ``pre_race`` holding any ``tyb_*`` column is refused with a ValueError before anything is
  returned, and no feature is named ``tyb_*``. A ``kyi_*`` column that names TYB (kyi_tyb_ref) is
  a KYI column, not refused.

The family (``research/mining.py``, #807/#808): ``FAMILY == "japan-mining-jrdb-v1"``,
``MEMBER == "jrdb_v1"``, ``mining_spec(**overrides)`` (ticket 823, features FEATURES, checkpoints
(11, 6), discovery_end 2019-12-31, member MEMBER), and the family's own
``discover(frame, spec, *, registry, out_dir)`` and ``confirm(frame, spec, discovery, *, registry,
out_dir, n_boot)`` (``mining.discover`` / ``mining.confirm`` of the spec, members
``jrdb_v1-t<k>`` and ``jrdb_v1-placebo-t<k>``) whose every registry record names JRDB among its
sources (D21: licensed, withheld from the public leaderboard); and
``horsetrack japan mining jrdb discover|freeze|confirm``.

Every value is made up (D21); the data directory is a temp directory. Expected values are worked
out here from the fixtures' own numbers (`ref_*`), never by the code under test.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.leaderboard import public_view
from horsetrack.core.eval.registry import Registry, is_licensed_record
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import leaderboard_backfill, mining

FAMILY = "japan-mining-jrdb-v1"
MEMBER = "jrdb_v1"
MEMBERS = {
    ("real", 11): "jrdb_v1-t11",
    ("real", 6): "jrdb_v1-t6",
    ("placebo", 11): "jrdb_v1-placebo-t11",
    ("placebo", 6): "jrdb_v1-placebo-t6",
}
KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
GAP = "base_odds_gap"
KYI_NUMERIC = (
    "kyi_idm",
    "kyi_total_index",
    "kyi_info_index",
    "kyi_training_index",
    "kyi_stable_index",
    "kyi_upset_index",
    "kyi_longshot_index",
    "kyi_pace_index",
    "kyi_position_index",
    "kyi_days_since_stabled",
)
CYB_NUMERIC = ("cyb_workout_index", "cyb_fitness_index")
KKA_NUMERIC = (
    "kka_jra_1st",
    "kka_jra_2nd",
    "kka_jra_3rd",
    "kka_jra_out",
    "kka_surface_distance_1st",
    "kka_going_heavy_1st",
)
PASS_THROUGH = (*KYI_NUMERIC, *CYB_NUMERIC, *KKA_NUMERIC)
# string code -> (the fixture's value, another value of the same column)
STRING_CODES = {
    "kyi_pace_forecast": ("H", "S"),
    "kyi_grazing_farm_rank": ("A", "E"),
    "kyi_grazing_farm": ("FARM-A", None),
    "cyb_fitness_change": ("1", "3"),
}
DAY = date(2019, 6, 1)
NAN = math.nan


def _module():
    from horsetrack.countries.japan.research import jrdb_mining

    return jrdb_mining


# --------------------------------------------------------------------------- fixtures


def pre_race_frame(rows: list[dict], *, day: date = DAY) -> pd.DataFrame:
    """jrdb_pre_race rows from dicts holding race_id, horse_no and family columns; the key columns
    are filled in (horse_id is JRDB's join, deliberately not the board's)."""
    out = []
    for row in rows:
        race, no = row["race_id"], int(row["horse_no"])
        base = {
            "jurisdiction": "jra",
            "race_id": race,
            "race_date": day,
            "horse_no": no,
            "horse_id": f"store-{race}-{no}",
            "race_key": f"k{race}",
            "jrdb_horse_id": f"j{race}{no:02d}",
            "matched_by": "race_key",
            "kyi_horse_name": f"HORSE {race} {no}",  # a column no feature reads
            "kyi_tyb_ref": 1.0,  # a KYI column naming TYB: not a tyb_ column
        }
        out.append(base | {k: v for k, v in row.items() if k not in ("race_id", "horse_no")})
    frame = pd.DataFrame(out)
    floats = [c for c in frame.columns if c in PASS_THROUGH or c == "kyi_base_odds"]
    return frame.astype(dict.fromkeys(floats, "float64") | {"horse_no": "int64"})


def board_frame(rows: list[tuple]) -> pd.DataFrame:
    """The board from (race_id, horse_no, checkpoint, win_odds or None) tuples."""
    return pd.DataFrame(
        {
            "race_id": [r[0] for r in rows],
            "horse_no": np.array([r[1] for r in rows], dtype=np.int64),
            "horse_id": [f"H-{r[0]}-{r[1]}" for r in rows],
            "checkpoint": np.array([r[2] for r in rows], dtype=np.int64),
            "win_odds": np.array([NAN if r[3] is None else r[3] for r in rows], dtype=float),
        }
    )


def ref_gap(base: float, odds: float) -> float:
    if base is None or odds is None or not (math.isfinite(base) and math.isfinite(odds)):
        return NAN
    return base - odds


def same(got, expected) -> bool:
    if expected is None or (isinstance(expected, float) and math.isnan(expected)):
        return got is None or pd.isna(got)
    return not pd.isna(got) and float(got) == pytest.approx(float(expected), abs=1e-9)


def by_key(out: pd.DataFrame, board: pd.DataFrame, k: int) -> dict[tuple[str, int], pd.Series]:
    """The output checked against the contract's shape, indexed by (race_id, horse_no)."""
    module = _module()
    assert list(out.columns) == [*KEYS, *module.FEATURES]
    at = board.loc[board["checkpoint"] == k]
    assert len(out) == len(at), "one row per board row at the checkpoint"
    got = set(zip(out["race_id"].astype(str), out["horse_no"].astype(int), strict=True))
    assert got == set(zip(at["race_id"], at["horse_no"].astype(int), strict=True))
    assert (out["checkpoint"].astype(int) == k).all()
    pairs = zip(at["race_id"], at["horse_no"].astype(int), strict=True)
    ids = dict(zip(pairs, at["horse_id"], strict=True))
    for row in out.itertuples(index=False):
        assert str(row.horse_id) == ids[(str(row.race_id), int(row.horse_no))], "the board's id"
    for name in module.FEATURES:
        assert pd.api.types.is_numeric_dtype(out[name]), f"{name} is not numeric"
    return {(str(r["race_id"]), int(r["horse_no"])): r for _, r in out.iterrows()}


# A hand-made day: R1 has four runners (horse 4 not printed by JRDB), R2 three (horse 3 without
# base odds, horse 2 unpriced at T-6), R9 is printed by JRDB but not on the board.
HAND_PRE = [
    {"race_id": "R1", "horse_no": 1, "kyi_idm": 52.0, "kyi_total_index": 61.5,
     "kyi_info_index": 3.0, "kyi_training_index": 44.0, "kyi_stable_index": 51.0,
     "kyi_upset_index": 8.0, "kyi_longshot_index": 12.0, "kyi_pace_index": 47.0,
     "kyi_position_index": 2.5, "kyi_days_since_stabled": 18.0, "cyb_workout_index": 66.0,
     "cyb_fitness_index": 41.0, "kka_jra_1st": 3.0, "kka_jra_2nd": 1.0, "kka_jra_3rd": 2.0,
     "kka_jra_out": 7.0, "kka_surface_distance_1st": 1.0, "kka_going_heavy_1st": 0.0,
     "kyi_base_odds": 3.4, "kyi_pace_forecast": "H", "kyi_grazing_farm": "FARM-A",
     "kyi_grazing_farm_rank": "A", "cyb_fitness_change": "1"},
    {"race_id": "R1", "horse_no": 2, "kyi_idm": 47.0, "kyi_total_index": 55.0,
     "kyi_info_index": -2.0, "kyi_training_index": 39.0, "kyi_stable_index": 48.0,
     "kyi_upset_index": 15.0, "kyi_longshot_index": 30.0, "kyi_pace_index": 52.0,
     "kyi_position_index": 6.0, "kyi_days_since_stabled": 40.0, "cyb_workout_index": 58.0,
     "cyb_fitness_index": 37.0, "kka_jra_1st": 0.0, "kka_jra_2nd": 2.0, "kka_jra_3rd": 1.0,
     "kka_jra_out": 9.0, "kka_surface_distance_1st": 0.0, "kka_going_heavy_1st": 1.0,
     "kyi_base_odds": 9.8, "kyi_pace_forecast": "M", "kyi_grazing_farm": "FARM-B",
     "kyi_grazing_farm_rank": "C", "cyb_fitness_change": "2"},
    {"race_id": "R1", "horse_no": 3, "kyi_idm": 40.0, "kyi_total_index": 44.0,
     "kyi_info_index": 0.0, "kyi_training_index": 50.0, "kyi_stable_index": 45.0,
     "kyi_upset_index": 22.0, "kyi_longshot_index": 41.0, "kyi_pace_index": 55.0,
     "kyi_position_index": 9.0, "kyi_days_since_stabled": None, "cyb_workout_index": 49.0,
     "cyb_fitness_index": 30.0, "kka_jra_1st": 0.0, "kka_jra_2nd": 0.0, "kka_jra_3rd": 0.0,
     "kka_jra_out": 4.0, "kka_surface_distance_1st": 0.0, "kka_going_heavy_1st": 0.0,
     "kyi_base_odds": 25.0, "kyi_pace_forecast": "S", "kyi_grazing_farm": None,
     "kyi_grazing_farm_rank": None, "cyb_fitness_change": "3"},
    {"race_id": "R2", "horse_no": 1, "kyi_idm": 58.0, "kyi_total_index": 70.0,
     "kyi_info_index": 5.0, "kyi_training_index": 60.0, "kyi_stable_index": 57.0,
     "kyi_upset_index": 4.0, "kyi_longshot_index": 6.0, "kyi_pace_index": 45.0,
     "kyi_position_index": 1.0, "kyi_days_since_stabled": 12.0, "cyb_workout_index": 71.0,
     "cyb_fitness_index": 50.0, "kka_jra_1st": 5.0, "kka_jra_2nd": 3.0, "kka_jra_3rd": 1.0,
     "kka_jra_out": 2.0, "kka_surface_distance_1st": 2.0, "kka_going_heavy_1st": 1.0,
     "kyi_base_odds": 1.9, "kyi_pace_forecast": "H", "kyi_grazing_farm": "FARM-A",
     "kyi_grazing_farm_rank": "B", "cyb_fitness_change": "1"},
    {"race_id": "R2", "horse_no": 2, "kyi_idm": 50.0, "kyi_total_index": 52.0,
     "kyi_info_index": 1.0, "kyi_training_index": 42.0, "kyi_stable_index": 50.0,
     "kyi_upset_index": 10.0, "kyi_longshot_index": 18.0, "kyi_pace_index": 50.0,
     "kyi_position_index": 4.0, "kyi_days_since_stabled": 25.0, "cyb_workout_index": 60.0,
     "cyb_fitness_index": 44.0, "kka_jra_1st": 1.0, "kka_jra_2nd": 1.0, "kka_jra_3rd": 1.0,
     "kka_jra_out": 5.0, "kka_surface_distance_1st": 1.0, "kka_going_heavy_1st": 0.0,
     "kyi_base_odds": 4.6, "kyi_pace_forecast": "M", "kyi_grazing_farm": "FARM-C",
     "kyi_grazing_farm_rank": "D", "cyb_fitness_change": "2"},
    {"race_id": "R2", "horse_no": 3, "kyi_idm": 43.0, "kyi_total_index": 47.0,
     "kyi_info_index": -1.0, "kyi_training_index": 35.0, "kyi_stable_index": 46.0,
     "kyi_upset_index": 19.0, "kyi_longshot_index": 33.0, "kyi_pace_index": 58.0,
     "kyi_position_index": 7.0, "kyi_days_since_stabled": 60.0, "cyb_workout_index": 52.0,
     "cyb_fitness_index": 35.0, "kka_jra_1st": 0.0, "kka_jra_2nd": 0.0, "kka_jra_3rd": 1.0,
     "kka_jra_out": 6.0, "kka_surface_distance_1st": 0.0, "kka_going_heavy_1st": 0.0,
     "kyi_base_odds": None, "kyi_pace_forecast": "S", "kyi_grazing_farm": "FARM-B",
     "kyi_grazing_farm_rank": "E", "cyb_fitness_change": "3"},
    {"race_id": "R9", "horse_no": 1, "kyi_idm": 99.0, "kyi_total_index": 99.0,
     "kyi_info_index": 9.0, "kyi_training_index": 99.0, "kyi_stable_index": 99.0,
     "kyi_upset_index": 9.0, "kyi_longshot_index": 9.0, "kyi_pace_index": 9.0,
     "kyi_position_index": 9.0, "kyi_days_since_stabled": 9.0, "cyb_workout_index": 99.0,
     "cyb_fitness_index": 99.0, "kka_jra_1st": 9.0, "kka_jra_2nd": 9.0, "kka_jra_3rd": 9.0,
     "kka_jra_out": 9.0, "kka_surface_distance_1st": 9.0, "kka_going_heavy_1st": 9.0,
     "kyi_base_odds": 2.0, "kyi_pace_forecast": "H", "kyi_grazing_farm": "FARM-A",
     "kyi_grazing_farm_rank": "A", "cyb_fitness_change": "1"},
]  # fmt: skip

# (race, horse_no) -> Win odds on the board at T-20, T-11 and T-6
HAND_BOARD = {
    ("R1", 1): (3.9, 2.9, 3.6),
    ("R1", 2): (8.0, 12.3, 7.1),
    ("R1", 3): (30.0, 21.0, 40.5),
    ("R1", 4): (6.0, 5.5, 4.0),  # JRDB does not print this runner
    ("R2", 1): (2.2, 2.4, 1.6),
    ("R2", 2): (5.0, 4.1, None),  # unpriced at T-6
    ("R2", 3): (9.0, 8.8, 9.9),  # no KYI base odds
}
BOARD_CHECKPOINTS = (20, 11, 6)


def hand_board() -> pd.DataFrame:
    rows = [
        (race, no, k, odds[i])
        for (race, no), odds in HAND_BOARD.items()
        for i, k in enumerate(BOARD_CHECKPOINTS)
    ]
    order = np.random.default_rng(823).permutation(len(rows))
    return board_frame([rows[i] for i in order])


# --------------------------------------------------------------------------- DoD 2: hand values


@pytest.mark.parametrize("k", [11, 6])
def test_base_odds_gap_is_kyi_base_odds_against_the_board_price(k):
    """base_odds_gap is KYI's base odds minus the crowd's Win price on the board at the checkpoint
    (never another checkpoint's board), null without either; a runner JRDB does not print has
    every JRDB feature null; a JRDB row of a race not on the board gives no row."""
    module = _module()
    board = hand_board()
    out = by_key(module.jrdb_features(pre_race_frame(HAND_PRE), board, checkpoint=k), board, k)
    assert GAP in module.FEATURES
    column = BOARD_CHECKPOINTS.index(k)
    base = {(r["race_id"], r["horse_no"]): r["kyi_base_odds"] for r in HAND_PRE}
    for key, odds in HAND_BOARD.items():
        expected = ref_gap(base.get(key), odds[column])
        assert same(out[key][GAP], expected), (key, k)
    # by hand
    if k == 11:
        assert out[("R1", 1)][GAP] == pytest.approx(0.5)
        assert out[("R1", 2)][GAP] == pytest.approx(-2.5)
        assert out[("R1", 3)][GAP] == pytest.approx(4.0)
        assert out[("R2", 2)][GAP] == pytest.approx(0.5)
    else:
        assert out[("R1", 1)][GAP] == pytest.approx(-0.2)
        assert out[("R1", 2)][GAP] == pytest.approx(2.7)
        assert out[("R2", 1)][GAP] == pytest.approx(0.3)
        assert pd.isna(out[("R2", 2)][GAP]), "unpriced on the T-6 board"
    assert pd.isna(out[("R2", 3)][GAP]), "no KYI base odds"
    for name in module.FEATURES:
        assert pd.isna(out[("R1", 4)][name]), f"{name}: JRDB does not print R1/4"


@pytest.mark.parametrize("k", [11, 6])
def test_index_columns_match_hand_values(k):
    """IDM, the KYI indices, the pace and position indices, the days since stabled, CYB's workout
    and fitness indices and the KKA columns pass through under their own names, the same at every
    checkpoint of the race day (the 00:00 rule)."""
    module = _module()
    assert set(PASS_THROUGH) <= set(module.FEATURES)
    board = hand_board()
    out = by_key(module.jrdb_features(pre_race_frame(HAND_PRE), board, checkpoint=k), board, k)
    for row in HAND_PRE:
        key = (row["race_id"], row["horse_no"])
        if key not in out:
            continue
        for name in PASS_THROUGH:
            assert same(out[key][name], row[name]), (key, name)
    assert out[("R1", 1)]["kyi_idm"] == pytest.approx(52.0)
    assert out[("R2", 1)]["kyi_total_index"] == pytest.approx(70.0)
    assert out[("R1", 2)]["kyi_longshot_index"] == pytest.approx(30.0)
    assert out[("R2", 3)]["kyi_days_since_stabled"] == pytest.approx(60.0)
    assert pd.isna(out[("R1", 3)]["kyi_days_since_stabled"])
    assert out[("R1", 1)]["cyb_workout_index"] == pytest.approx(66.0)
    assert out[("R2", 1)]["kka_jra_1st"] == pytest.approx(5.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_features_match_a_reference_over_random_days(seed):
    """Random indices and boards: every pass-through and the gap equal the test's own reference,
    each checkpoint reading its own board rows only."""
    module = _module()
    rng = np.random.default_rng(seed)
    pre, board_rows = [], []
    for r in range(4):
        race = f"S{seed}R{r}"
        for no in range(1, int(rng.integers(3, 9)) + 1):
            row = {"race_id": race, "horse_no": no}
            for name in PASS_THROUGH:
                row[name] = None if rng.random() < 0.1 else float(np.round(rng.normal(50, 15), 1))
            row["kyi_base_odds"] = None if rng.random() < 0.1 else float(rng.uniform(1.1, 120))
            for name, (a, b) in STRING_CODES.items():
                row[name] = a if rng.random() < 0.5 else b
            if rng.random() < 0.85:  # some runners JRDB does not print
                pre.append(row)
            for k in BOARD_CHECKPOINTS:
                odds = None if rng.random() < 0.08 else float(np.round(rng.uniform(1.1, 150), 1))
                board_rows.append((race, no, k, odds))
    board = board_frame(board_rows)
    pre_race = pre_race_frame(pre)
    printed = {(r["race_id"], r["horse_no"]): r for r in pre}
    for k in (11, 6):
        out = by_key(module.jrdb_features(pre_race, board, checkpoint=k), board, k)
        for race, no, cp, odds in board_rows:
            if cp != k:
                continue
            row = printed.get((race, no))
            got = out[(race, no)]
            if row is None:
                assert all(pd.isna(got[n]) for n in module.FEATURES), (race, no)
                continue
            for name in PASS_THROUGH:
                assert same(got[name], row[name]), (race, no, name, k)
            assert same(got[GAP], ref_gap(row["kyi_base_odds"], odds)), (race, no, k)


@pytest.mark.parametrize("column", sorted(STRING_CODES))
def test_string_codes_become_numeric_features(column):
    """The pace forecast, the grazing farm and its rank and CYB's fitness change enter as numeric
    features: another code for one runner changes that runner's features."""
    module = _module()
    board = hand_board()
    first, other = STRING_CODES[column]
    rows = [dict(r) for r in HAND_PRE]
    rows[0][column] = first
    changed = [dict(r) for r in rows]
    changed[0][column] = other
    a = by_key(module.jrdb_features(pre_race_frame(rows), board, checkpoint=11), board, 11)
    b = by_key(module.jrdb_features(pre_race_frame(changed), board, checkpoint=11), board, 11)
    key = (rows[0]["race_id"], rows[0]["horse_no"])
    differs = [n for n in module.FEATURES if not same(a[key][n], b[key][n])]
    assert differs, f"{column} {first!r} -> {other!r} changed no feature"
    assert GAP not in differs and not set(PASS_THROUGH) & set(differs)


# --------------------------------------------------------------------------- DoD 1: TYB


@pytest.mark.parametrize(
    "tyb", [("tyb_win_odds", 3.1), ("tyb_paddock_index", 7.0), ("tyb_idm", 55.0)]
)
def test_tyb_columns_are_refused_without_a_release_rule(tyb):
    """No release rule for TYB (availability.yaml keeps tyb_ a label prefix of jrdb_pre_race): a
    pre_race carrying a tyb_ column is refused, no feature is a tyb_ column, and a KYI column that
    names TYB (kyi_tyb_ref, in every fixture here) is not refused."""
    module = _module()
    for names in (module.FEATURES, module.mining_spec().features):
        assert not [n for n in names if n.lower().startswith("tyb")], names
    name, value = tyb
    board = hand_board()
    pre = pre_race_frame(HAND_PRE)
    assert "kyi_tyb_ref" in pre.columns
    module.jrdb_features(pre, board, checkpoint=11)  # premise: accepted without TYB
    with_tyb = pre.assign(**{name: value})
    with pytest.raises(ValueError, match="(?i)tyb"):
        module.jrdb_features(with_tyb, board, checkpoint=11)
    fetched = pre.assign(tyb_fetched_utc=pd.Timestamp("2019-06-01 00:30", tz="UTC"))
    with pytest.raises(ValueError, match="(?i)tyb"):
        module.jrdb_features(fetched, board, checkpoint=6)


# --------------------------------------------------------------------------- the family


def test_the_family_spec_names_every_feature():
    module = _module()
    spec = module.mining_spec()
    assert isinstance(spec, mining.MiningSpec)
    assert spec.family_id == FAMILY == module.FAMILY
    assert spec.member == MEMBER == module.MEMBER
    assert spec.ticket == 823
    assert spec.discovery_end == date(2019, 12, 31)
    assert tuple(spec.checkpoints) == (11, 6)
    assert tuple(spec.features) == tuple(module.FEATURES)
    assert {GAP, *PASS_THROUGH} <= set(spec.features)
    assert len(set(spec.features)) == len(spec.features)
    other = module.mining_spec(features=("a", "b"), seed=5)
    assert other.features == ("a", "b") and other.seed == 5 and other.family_id == FAMILY


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def _run_family(tmp_path, monkeypatch):
    """The family's discover on the early years, its confirmation spec frozen, and its confirm
    on #808's synthetic harness frame (planted features)."""
    module = _module()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()
    spec = module.mining_spec(features=C.NAMES, seed=11)
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = module.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports" / "mining"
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
    return frame, registry, result, data_dir


def _names_jrdb(sources) -> bool:
    return any("jrdb" in "".join(ch for ch in str(s).lower() if ch.isalnum()) for s in sources)


def test_rows_are_licensed_and_withheld_publicly(tmp_path, monkeypatch):
    """D21: every registry record of the family (discovery, placebo, confirmation) names JRDB
    among its sources and is licensed; its leaderboard rows (the members and their placebo
    comparators) are licensed, withheld, and absent from the public view."""
    _, registry, _, _ = _run_family(tmp_path, monkeypatch)
    stages = ("discovery", "placebo-discovery", "confirmation")
    for stage in stages:
        records = [r for r in registry.records() if r.family_id == f"{FAMILY}-{stage}"]
        assert records, stage
        for record in records:
            assert _names_jrdb(record.sources), (stage, record.variant, record.sources)
            assert is_licensed_record(record), (stage, record.variant)

    rows = leaderboard_backfill.legacy_rows(registry)
    mine = [r for r in rows if r.family_id.startswith(FAMILY)]
    confirmation = [r for r in mine if r.family_id == f"{FAMILY}-confirmation"]
    assert {r.kind for r in confirmation} == {"member", "comparator"}
    assert any(r.return_per_100 is not None for r in confirmation), "measured rows, not only nulls"
    for row in mine:
        assert row.licensed and row.withheld, row.option_id
        assert _names_jrdb(row.sources), row.option_id
    public = {r.option_id for r in public_view(rows)}
    assert not public & {r.option_id for r in mine}


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    """The confirmation members jrdb_v1-t<k> and jrdb_v1-placebo-t<k> are written under the
    members folder (only those), in the harness's format, joining through stacking.join_members
    on every scored row; the registry holds one record per run x checkpoint."""
    frame, registry, result, data_dir = _run_family(tmp_path, monkeypatch)
    assert isinstance(result, mining.Confirmation)
    named = {
        (str(r), int(cp)): str(m)
        for r, cp, m in result.table[["run", "checkpoint", "member"]].itertuples(index=False)
    }
    assert named == MEMBERS
    members_dir = data_dir / "features" / "japan" / "members"
    files = sorted(members_dir.glob("*.parquet"))
    assert sorted(p.stem for p in files) == sorted(MEMBERS.values()), "only jrdb_v1's members"
    assert sorted(result.members) == sorted(MEMBERS.values()), "rows and placebo exported"
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run_, cp, m) for (run_, cp), m in MEMBERS.items()
    }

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
        fold
        for fold in walk_forward(rows["race_date"], scheme=load_country_scheme("japan"))
        if fold.test_start > C.DISCOVERY_END
    ]
    assert [fold.test_start for fold in folds] == list(C.QUARTERS)
    names = sorted(MEMBERS.values())
    level2 = stacking.join_members(rows, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(fold.test_idx) for fold in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    assert len(stacking.check_level2(level2, min_seasons=0)) == len(folds)


# --------------------------------------------------------------------------- the command


def test_the_jrdb_command_has_discover_freeze_and_confirm():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "mining", "jrdb"]
    assert runner.invoke(app, [*group, "--help"]).exit_code == 0
    for sub in ("discover", "freeze", "confirm"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
