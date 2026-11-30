"""Ticket #830: draw and weight interactions with the board's late moves, the member `draw_v1`
(epic #790, owner's decision 4).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.draw_mining``:

``draw_features(card, panel, *, checkpoint, draw_table=None, sire_going_table=None) -> DataFrame``

- ``card``: the declared runners of the races to read, one row per runner: race_id, race_date,
  venue, surface, distance_m, rail (the rail setting, e.g. "A", "B", "C"), going, horse_no,
  horse_id, draw, actual_wt_kg, sire_line, is_scratched (declared scratched on the card).
- ``panel``: the capture panel in the shape ``frame.blocks.captures.load_captures`` returns (#899):
  one row per (race_id, horse_no, stamp_utc) with horse_id, kind, min_to_post (the minutes from the
  capture's stamp to the race's post), win_odds (NaN where unpriced) and scratched, in any row
  order. Readable at checkpoint k: the captures with min_to_post >= k (a capture stamped exactly
  at post - k is readable); a later capture is never read. A race's "now" is the latest readable
  capture; a race with no readable capture gets no rows.
- ``checkpoint`` is k in minutes; ``draw_table`` and ``sire_going_table`` are the walk-forward
  bias tables the caller builds from earlier results (a table is a lookup here, the tests do not
  fit one): ``draw_table`` has venue, surface, distance_m, rail, draw, draw_bias;
  ``sire_going_table`` has sire_line, going, sire_going_bias. With None, or a key the table lacks,
  the bias is NaN.
- Output: one row per card runner of a race with a readable capture that is neither declared
  scratched on the card nor scratched on the board now (the panel's ``scratched`` on the now
  capture), with ``KEYS`` (race_id, horse_no, horse_id, checkpoint = k) then every name of
  ``FEATURES``. The field is those runners of the race.

  Late move, from T-30 to the checkpoint: with s = (1/O) / sum(1/O) the Win share over the field's
  runners on one capture, ``late_move`` = ln(s_now / s_base), base the latest capture with
  min_to_post >= 30 (one stamped exactly at post - 30 counts, one at 35 does not while a later one
  at or before 30 exists). Positive: money came for the horse against the field. NaN when the
  race has no capture at or before post - 30 min, when the base is the now capture itself, and
  when either price is missing. The scratched runners of the field's complement are left out of
  both shares, so a horse scratched at the checkpoint changes the base shares too.

  Each group below is a main feature and its cross with the late move (the product):

  * ``draw_bias`` (draw by course, distance and rail setting): the table value of (venue, surface,
    distance_m, rail, draw), and ``draw_bias_x_move`` = draw_bias * late_move;
  * ``wt_vs_field_kg`` (weight carried against the field): actual_wt_kg minus the mean
    actual_wt_kg of the field, and ``wt_vs_field_x_move``;
  * ``sire_going_bias`` (going by sire line): the table value of (sire_line, going), and
    ``sire_going_x_move``;
  * ``field_size``: the number of runners in the field, and ``field_size_x_move``;
  * ``late_move`` itself is the ninth feature.

The family (``research/mining.py``, #807/#808): ``FAMILY == "japan-mining-draw-v1"``,
``MEMBER == "draw_v1"``, ``mining_spec(**overrides)`` (ticket 830, features FEATURES, checkpoints
(11, 6), discovery_end 2019-12-31), ``confirm(frame, spec, discovery, *, registry, out_dir,
n_boot)`` naming the members ``draw_v1-t<k>`` and ``draw_v1-placebo-t<k>``, and
``horsetrack japan mining draw discover|freeze|confirm``.

Every value is made up (D21); the data directory is a temp directory. Expected values are worked
out here from the fixtures' own odds, weights and tables (`ref_*`), never by the code under test.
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
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import mining

FAMILY = "japan-mining-draw-v1"
MEMBER = "draw_v1"
MEMBERS = {
    ("real", 11): "draw_v1-t11",
    ("real", 6): "draw_v1-t6",
    ("placebo", 11): "draw_v1-placebo-t11",
    ("placebo", 6): "draw_v1-placebo-t6",
}
KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
FEATURE_NAMES = (
    "late_move",
    "draw_bias",
    "draw_bias_x_move",
    "wt_vs_field_kg",
    "wt_vs_field_x_move",
    "sire_going_bias",
    "sire_going_x_move",
    "field_size",
    "field_size_x_move",
)
DAY = date(2019, 6, 1)
UTC = "datetime64[us, UTC]"
NAN = math.nan


def _module():
    from horsetrack.countries.japan.research import draw_mining

    return draw_mining


# --------------------------------------------------------------------------- synthetic races
# A snapshot is (minutes before post, {horse_no: Win odds or None}, horses scratched on it).
# Odds are float32 in the panel, so references compare within 1e-5.

R1_SNAPS = [
    (600, {1: 9.0, 2: 9.0, 3: 9.0, 4: 9.0, 5: 9.0}, ()),  # the morning board
    (60, {1: 4.0, 2: 4.0, 3: 4.0, 4: 4.0, 5: 4.0}, ()),
    (35, {1: 3.0, 2: 3.0, 3: 6.0, 4: 6.0, 5: 10.0}, ()),  # before the base: not the base
    (30, {1: 2.0, 2: 4.0, 3: 8.0, 4: 8.0, 5: 20.0}, ()),  # the base, stamped exactly at T-30
    (20, {1: 2.2, 2: 4.5, 3: 6.0, 4: 9.0, 5: 18.0}, ()),
    (11, {1: 2.5, 2: 4.0, 3: 5.0, 4: 20.0, 5: 25.0}, ()),
    (8, {1: 2.4, 2: 5.0, 3: 4.0, 4: 16.0, 5: None}, (5,)),  # horse 5 scratched from here on
    (6, {1: 2.0, 2: 5.0, 3: 4.0, 4: 10.0, 5: None}, (5,)),
    (3, {1: 50.0, 2: 1.5, 3: 9.0, 4: 3.0, 5: None}, (5,)),  # after every checkpoint: never read
]
R2_SNAPS = [
    (45, {1: 3.0, 2: 3.0, 3: 6.0, 4: 6.0}, ()),
    (30, {1: 2.5, 2: 5.0, 3: 5.0, 4: 10.0}, ()),
    (20, {1: 3.0, 2: 4.0, 3: 4.0, 4: 12.0}, ()),
    (4, {1: 9.0, 2: 9.0, 3: 1.2, 4: 9.0}, ()),
]
R3_SNAPS = [  # nothing at or before T-30: no base
    (25, {1: 2.0, 2: 4.0, 3: 4.0}, ()),
    (15, {1: 2.5, 2: 3.0, 3: 4.0}, ()),
]
R4_SNAPS = [  # at T-11 and T-6 the now capture is the base itself
    (45, {1: 2.0, 2: 4.0, 3: 4.0}, ()),
    (30, {1: 2.4, 2: 3.5, 3: 4.0}, ()),
]
R5_SNAPS = [(5, {1: 2.0, 2: 4.0}, ())]  # nothing readable at T-11 or T-6

# race -> (venue, surface, distance_m, rail, going, post, {horse_no: (draw, kg, sire, declared)})
RACES = {
    "R1": ("05", "turf", 1600, "A", "good", "06:40", R1_SNAPS, {
        1: (3, 55.0, "SL1", False),
        2: (1, 57.0, "SL2", False),
        3: (5, 56.0, "SL3", False),
        4: (2, 58.0, "SL1", False),
        5: (4, 54.0, "SL4", False),
        6: (6, 70.0, "SL2", True),  # declared scratched on the card, no board row
    }),
    "R2": ("08", "dirt", 1200, "B", "heavy", "07:25", R2_SNAPS, {
        1: (2, 56.0, "SL2", False),
        2: (1, 54.0, "SL3", False),
        3: (4, 55.0, "SL1", False),
        4: (3, 59.0, "SL2", False),
    }),
    "R3": ("09", "turf", 2000, "A", "good", "05:55", R3_SNAPS, {
        1: (1, 57.0, "SL1", False),
        2: (2, 55.0, "SL2", False),
        3: (3, 53.0, "SL3", False),
    }),
    "R4": ("08", "dirt", 1200, "B", "good", "08:10", R4_SNAPS, {
        1: (1, 56.0, "SL3", False),
        2: (2, 56.0, "SL1", False),
        3: (3, 60.0, "SL2", False),
    }),
    "R5": ("05", "turf", 1600, "A", "good", "09:05", R5_SNAPS, {
        1: (1, 55.0, "SL1", False),
        2: (2, 57.0, "SL2", False),
    }),
}  # fmt: skip

DRAW_ROWS = [  # (venue, surface, distance_m, rail, {draw: bias})
    ("05", "turf", 1600, "A", {1: 0.30, 2: 0.10, 3: -0.05, 4: -0.20, 5: -0.40}),
    ("05", "turf", 1600, "C", {1: -0.30, 2: -0.10, 3: 0.05, 4: 0.20, 5: 0.40}),
    ("05", "turf", 1800, "A", {1: 0.50, 2: 0.25, 3: 0.0, 4: -0.25, 5: -0.50}),
    ("08", "dirt", 1200, "B", {1: 0.15, 2: 0.05, 3: -0.10, 4: -0.25}),
]
SIRE_ROWS = {
    ("SL1", "good"): 0.20,
    ("SL2", "good"): -0.10,
    ("SL3", "good"): 0.05,
    ("SL1", "heavy"): -0.30,
    ("SL2", "heavy"): 0.25,
    ("SL3", "heavy"): 0.10,
}  # SL4 is in neither going: no value


def draw_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "venue": v,
                "surface": s,
                "distance_m": d,
                "rail": r,
                "draw": draw,
                "draw_bias": bias,
            }
            for v, s, d, r, by_draw in DRAW_ROWS
            for draw, bias in by_draw.items()
        ]
    )


def sire_table() -> pd.DataFrame:
    return pd.DataFrame(
        [{"sire_line": s, "going": g, "sire_going_bias": b} for (s, g), b in SIRE_ROWS.items()]
    )


def post_of(hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{DAY.isoformat()} {hhmm}", tz="UTC")


def race_id(name: str) -> str:
    venue = RACES[name][0]
    return f"jra:{DAY.isoformat()}:{venue}:{name}"


def card(names=None, **overrides) -> pd.DataFrame:
    rows = []
    for name in names or RACES:
        venue, surface, dist, rail, going, post, _, runners = RACES[name]
        for no, (draw, kg, sire, declared) in runners.items():
            row = {
                "race_id": race_id(name),
                "race_date": DAY,
                "venue": venue,
                "surface": surface,
                "distance_m": dist,
                "rail": rail,
                "going": going,
                "horse_no": no,
                "horse_id": f"{name}-H{no}",
                "draw": draw,
                "actual_wt_kg": kg,
                "sire_line": sire,
                "is_scratched": declared,
                "post_utc": post_of(post),
            }
            rows.append(row | overrides)
    return pd.DataFrame(rows).astype({"horse_no": "int64", "draw": "int64"})


def panel(names=None, *, seed: int | None = None, drop_after: float | None = None) -> pd.DataFrame:
    """The races' captures in the capture panel's columns; rows shuffled with `seed`; the
    captures later than post - `drop_after` minutes left out when it is given."""
    rows = []
    for name in names or RACES:
        post = post_of(RACES[name][5])
        for minutes, odds, scratched in RACES[name][6]:
            if drop_after is not None and minutes < drop_after:
                continue
            stamp = post - pd.Timedelta(minutes=minutes)
            for no, price in odds.items():
                rows.append(
                    {
                        "race_id": race_id(name),
                        "horse_no": no,
                        "stamp_utc": stamp,
                        "horse_id": f"{name}-H{no}",
                        "kind": "morning" if minutes == 600 else "window",
                        "avail_utc": stamp + pd.Timedelta(seconds=45),
                        "min_to_post": float(minutes),
                        "win_odds": NAN if price is None else price,
                        "scratched": no in scratched,
                        "win_pool_yen": 1_000_000.0 + 10_000.0 * (600 - minutes),
                    }
                )
    out = pd.DataFrame(rows).astype(
        {
            "horse_no": "int64",
            "stamp_utc": UTC,
            "avail_utc": UTC,
            "min_to_post": "float64",
            "win_odds": "float32",
            "scratched": "bool",
        }
    )
    if seed is not None:
        out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def run(card_frame, panel_frame, k, **tables) -> pd.DataFrame:
    module = _module()
    out = module.draw_features(card_frame, panel_frame, checkpoint=k, **tables)
    assert isinstance(out, pd.DataFrame)
    assert tuple(out.columns[:4]) == KEYS, list(out.columns)
    assert list(out.columns[4:]) == list(module.FEATURES)
    assert set(FEATURE_NAMES) == set(module.FEATURES)
    keyed = out.assign(race_id=out["race_id"].astype(str), horse_no=out["horse_no"].astype(int))
    assert not keyed.duplicated(["race_id", "horse_no"]).any(), "one row per runner"
    assert (out["checkpoint"] == k).all()
    return keyed.set_index(["race_id", "horse_no"]).sort_index()


# --------------------------------------------------------------------------- reference maths


def f32(x: float) -> float:
    return float(np.float32(x))


def ref_field(name: str, k: int):
    """(runners of the field, now snapshot) or None without a readable capture."""
    readable = [s for s in RACES[name][6] if s[0] >= k]
    if not readable:
        return None
    now = min(readable, key=lambda s: s[0])  # the latest capture is the fewest minutes to post
    runners = RACES[name][7]
    field = [h for h, r in runners.items() if not r[3] and h not in now[2]]
    return field, now


def ref_shares(snap, field) -> dict:
    inv = {h: 1.0 / f32(snap[1][h]) for h in field}
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def ref_move(name: str, k: int, field, now) -> dict:
    bases = [s for s in RACES[name][6] if s[0] >= 30]
    if not bases:
        return dict.fromkeys(field, NAN)
    base = min(bases, key=lambda s: s[0])
    if base[0] == now[0]:
        return dict.fromkeys(field, NAN)
    s0, s1 = ref_shares(base, field), ref_shares(now, field)
    return {h: math.log(s1[h] / s0[h]) for h in field}


def ref_rows(name: str, k: int, *, tables=True) -> dict:
    """{horse_no: {feature: value}} of one race at T-k, from the fixtures alone."""
    found = ref_field(name, k)
    if found is None:
        return {}
    field, now = found
    venue, surface, dist, race_rail, going, _, _, runners = RACES[name]
    move = ref_move(name, k, field, now)
    mean_kg = sum(runners[h][1] for h in field) / len(field)
    bias = {(v, s, d, r): table for v, s, d, r, table in DRAW_ROWS}
    out = {}
    for h in field:
        draw, kg, sire, _ = runners[h]
        cell = bias.get((venue, surface, dist, race_rail), {})
        row = {
            "late_move": move[h],
            "draw_bias": cell.get(draw, NAN) if tables else NAN,
            "wt_vs_field_kg": kg - mean_kg,
            "sire_going_bias": SIRE_ROWS.get((sire, going), NAN) if tables else NAN,
            "field_size": float(len(field)),
        }
        for main, cross in (
            ("draw_bias", "draw_bias_x_move"),
            ("wt_vs_field_kg", "wt_vs_field_x_move"),
            ("sire_going_bias", "sire_going_x_move"),
            ("field_size", "field_size_x_move"),
        ):
            row[cross] = row[main] * move[h]
        out[h] = row
    return out


def close(got, expected, label="") -> None:
    if isinstance(expected, float) and math.isnan(expected):
        assert pd.isna(got), (label, got)
    else:
        assert float(got) == pytest.approx(expected, rel=1e-5, abs=1e-9), (label, got, expected)


def assert_matches(out: pd.DataFrame, names, k: int, **kw) -> int:
    seen = 0
    for name in names:
        expected = ref_rows(name, k, **kw)
        got = out.loc[[i for i in out.index if i[0] == race_id(name)]]
        assert sorted(h for _, h in got.index) == sorted(expected), (name, k)
        for h, row in expected.items():
            for feature, value in row.items():
                close(got.loc[(race_id(name), h), feature], value, (name, h, k, feature))
            seen += 1
    return seen


# --------------------------------------------------------------------------- DoD 1: the feature


@pytest.mark.parametrize("k", [15, 11, 8, 6])
def test_draw_by_late_move_interaction_matches_hand_values(k):
    """All nine features of every runner of five races, from shuffled captures, with the draw and
    sire tables: draw bias by course, distance and rail, weight against the field, going by sire
    line and field size, each alone and crossed with the move from T-30 to the checkpoint. The
    checkpoint changes the now board, the field (a late scratching) and so every base share."""
    out = run(card(), panel(seed=k), k, draw_table=draw_table(), sire_going_table=sire_table())
    n = assert_matches(out, ["R1", "R2", "R3", "R4"], k)
    assert n == len(out) > 0
    assert not any(i[0] == race_id("R5") for i in out.index), "no readable capture, no rows"

    r1 = race_id("R1")
    assert (r1, 6) not in out.index, "declared scratched on the card: not a runner"
    if k <= 8:  # horse 5 is scratched on the board from the T-8 capture
        assert (r1, 5) not in out.index
        assert out.loc[(r1, 1), "field_size"] == 4
    else:
        assert out.loc[(r1, 5), "field_size"] == 5 and out.loc[(r1, 1), "field_size"] == 5

    if k == 6:  # R1 by hand: base T-30 odds 2, 4, 8, 8 over the four runners left
        s0 = {1: 0.5, 2: 0.25, 3: 0.125, 4: 0.125}  # (1/O) / sum(1/O), the sum being 1
        s1 = {h: (1 / o) / 1.05 for h, o in {1: 2.0, 2: 5.0, 3: 4.0, 4: 10.0}.items()}
        for h in (1, 2, 3, 4):
            assert out.loc[(r1, h), "late_move"] == pytest.approx(math.log(s1[h] / s0[h]), 1e-5)
        assert out.loc[(r1, 1), "late_move"] == pytest.approx(math.log(1 / 1.05), 1e-5)
        # horse 3: draw 5 on the rail A 1600 cell (-0.40), 56 kg against a mean of 56.5, SL3 on
        # good going (0.05), a field of 4
        move = math.log(0.25 / 1.05 / 0.125)
        assert out.loc[(r1, 3), "draw_bias"] == pytest.approx(-0.40)
        assert out.loc[(r1, 3), "draw_bias_x_move"] == pytest.approx(-0.40 * move, 1e-5)
        assert out.loc[(r1, 3), "wt_vs_field_kg"] == pytest.approx(-0.5)
        assert out.loc[(r1, 3), "wt_vs_field_x_move"] == pytest.approx(-0.5 * move, 1e-5)
        assert out.loc[(r1, 3), "sire_going_x_move"] == pytest.approx(0.05 * move, 1e-5)
        assert out.loc[(r1, 3), "field_size_x_move"] == pytest.approx(4 * move, 1e-5)
    if k == 11:  # horse 1 by hand: five runners, base odds 2, 4, 8, 8, 20, now 2.5, 4, 5, 20, 25
        move = math.log((0.4 / 0.94) / (0.5 / 1.05))
        assert out.loc[(r1, 1), "late_move"] == pytest.approx(move, 1e-5)
        assert out.loc[(r1, 1), "draw_bias"] == pytest.approx(-0.05)  # draw 3
        assert out.loc[(r1, 1), "wt_vs_field_kg"] == pytest.approx(55.0 - 56.0)
        assert out.loc[(r1, 1), "sire_going_bias"] == pytest.approx(0.20)
        assert out.loc[(r1, 1), "draw_bias_x_move"] == pytest.approx(-0.05 * move, 1e-5)
        assert math.isnan(float(out.loc[(r1, 5), "sire_going_bias"])), "SL4 has no value"
    # R2: heavy going, dirt 1200 rail B, the now board is the T-20 capture at both checkpoints
    r2 = race_id("R2")
    # horse 1: base odds 2.5, 5, 5, 10 (shares over a sum of 0.9), now 3, 4, 4, 12 (sum 11/12)
    move2 = math.log(((1 / 3.0) / (11 / 12)) / (0.4 / 0.9))
    if k in (11, 6):
        assert out.loc[(r2, 1), "late_move"] == pytest.approx(move2, 1e-5)
        assert out.loc[(r2, 1), "sire_going_bias"] == pytest.approx(0.25)  # SL2 on heavy


def test_a_draw_bias_follows_the_course_distance_and_rail():
    """The draw bias is the table value of the race's own venue, surface, distance and rail
    setting: the same draw reads differently on another rail or distance, and nothing off the
    table (another surface) gets a value; the cross with the move follows."""
    k = 11
    base = card(["R1"])
    assert base.loc[base["horse_no"].eq(2), "draw"].iloc[0] == 1  # horse 2 has draw 1
    seen = {}
    for label, change in {
        "rail A": {},
        "rail C": {"rail": "C"},
        "1800 m": {"distance_m": 1800},
        "dirt": {"surface": "dirt"},
        "other venue": {"venue": "06"},
    }.items():
        out = run(base.assign(**change), panel(["R1"]), k, draw_table=draw_table())
        row = out.loc[(race_id("R1"), 2)]
        seen[label] = float(row["draw_bias"])
        if label in ("rail A", "rail C", "1800 m"):
            close(row["draw_bias_x_move"], seen[label] * float(row["late_move"]), label)
        else:
            assert math.isnan(float(row["draw_bias_x_move"])), label
    assert seen["rail A"] == pytest.approx(0.30)
    assert seen["rail C"] == pytest.approx(-0.30)
    assert seen["1800 m"] == pytest.approx(0.50)
    assert math.isnan(seen["dirt"]) and math.isnan(seen["other venue"])


def test_without_a_table_the_biases_are_null_and_the_rest_is_read():
    """No tables: draw_bias and sire_going_bias and their crosses are NaN; late_move, the weight
    against the field and the field size (and its cross) are the same as with the tables."""
    for k in (11, 6):
        plain = run(card(), panel(), k)
        full = run(card(), panel(), k, draw_table=draw_table(), sire_going_table=sire_table())
        assert_matches(plain, ["R1", "R2", "R3", "R4"], k, tables=False)
        for name in ("draw_bias", "draw_bias_x_move", "sire_going_bias", "sire_going_x_move"):
            assert plain[name].isna().all(), name
        for name in ("late_move", "wt_vs_field_kg", "wt_vs_field_x_move", "field_size"):
            pd.testing.assert_series_equal(plain[name], full[name], check_names=False)
        assert plain["field_size_x_move"].notna().any()


# --------------------------------------------------------------------------- the late move


def test_the_move_is_null_without_a_base_distinct_from_now():
    """R3 has no capture at or before T-30 and R4's now capture at T-11 and T-6 is its base: the
    move and every cross are NaN while the main features are read; R2's moves exist."""
    for k in (11, 6):
        out = run(card(), panel(), k, draw_table=draw_table(), sire_going_table=sire_table())
        for name in ("R3", "R4"):
            rows = out.loc[[i for i in out.index if i[0] == race_id(name)]]
            assert len(rows) == len(RACES[name][7])
            for feature in (n for n in FEATURE_NAMES if n.endswith("move")):
                assert rows[feature].isna().all(), (name, feature)
            assert rows["field_size"].notna().all() and rows["wt_vs_field_kg"].notna().all()
        r2 = out.loc[[i for i in out.index if i[0] == race_id("R2")]]
        assert r2["late_move"].notna().all() and r2["late_move"].abs().max() > 0.05


def test_the_move_is_a_share_move_over_the_field():
    """The move is a share move: the runners' s_base * exp(move) are the now shares and sum to 1
    (a check apart from the hand values, on R1 at T-11 and T-6 with different fields)."""
    for k, field in ((11, (1, 2, 3, 4, 5)), (6, (1, 2, 3, 4))):
        out = run(card(["R1"]), panel(["R1"]), k)
        base = RACES["R1"][6][3]  # the T-30 board
        inv = {h: 1.0 / f32(base[1][h]) for h in field}
        s0 = {h: v / sum(inv.values()) for h, v in inv.items()}
        total = sum(
            s0[h] * math.exp(float(out.loc[(race_id("R1"), h), "late_move"])) for h in field
        )
        assert total == pytest.approx(1.0, rel=1e-5), k


# --------------------------------------------------------------------------- as-of


def test_no_capture_after_the_checkpoint_is_read():
    """Dropping every capture later than post - k, or shuffling the rows, changes nothing; the
    captures after it (a wild T-3 board, a scratching at T-8 for T-11) are never read."""
    tables = {"draw_table": draw_table(), "sire_going_table": sire_table()}
    for k in (15, 11, 6):
        full = run(card(), panel(), k, **tables)
        cut = run(card(), panel(drop_after=k), k, **tables)
        shuffled = run(card(), panel(seed=3), k, **tables)
        for other in (cut, shuffled):
            pd.testing.assert_frame_equal(
                full.sort_index(), other.sort_index(), check_exact=False, rtol=1e-12
            )
    # horse 3 of R2 at 1.2 on its T-4 capture would be the favourite: not read at T-11
    out = run(card(["R2"]), panel(["R2"]), 11)
    assert float(out.loc[(race_id("R2"), 3), "late_move"]) == pytest.approx(
        ref_rows("R2", 11)[3]["late_move"], rel=1e-5
    )


# --------------------------------------------------------------------------- DoD 2: the family


def test_the_family_spec_names_every_feature():
    module = _module()
    spec = module.mining_spec()
    assert isinstance(spec, mining.MiningSpec)
    assert spec.family_id == FAMILY == module.FAMILY
    assert module.MEMBER == MEMBER == spec.member
    assert spec.ticket == 830
    assert spec.discovery_end == date(2019, 12, 31)
    assert tuple(spec.checkpoints) == (11, 6)
    assert tuple(spec.features) == tuple(module.FEATURES)
    assert sorted(spec.features) == sorted(FEATURE_NAMES)
    other = module.mining_spec(features=("a", "b"), seed=5)
    assert other.features == ("a", "b") and other.seed == 5 and other.family_id == FAMILY


# --------------------------------------------------------------------------- DoD 3: stacking


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    """The confirmation members draw_v1-t<k> and draw_v1-placebo-t<k> are written under the
    members folder (only those), in the harness's format, joining through stacking.join_members
    on every scored row; the registry holds one record per run x checkpoint."""
    module = _module()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()  # #808's synthetic harness frame, its planted features
    spec = module.mining_spec(features=C.NAMES, seed=11)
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
    members_dir = data_dir / "features" / "japan" / "members"
    files = sorted(members_dir.glob("*.parquet"))
    assert sorted(p.stem for p in files) == sorted(MEMBERS.values()), "only draw_v1's members"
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


def test_the_draw_command_has_discover_freeze_and_confirm():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "mining", "draw"]
    assert runner.invoke(app, [*group, "--help"]).exit_code == 0
    for sub in ("discover", "freeze", "confirm"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
