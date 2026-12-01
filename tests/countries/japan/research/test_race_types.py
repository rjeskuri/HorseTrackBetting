"""Ticket #1023: the race type known at decision time, `research/race_types.py`.

Contract pinned here, in ``horsetrack.countries.japan.research.race_types``:

- ``SEGMENT_COLUMNS == ("class_group", "surface", "distance_band", "field_band", "fav_band",
  "going", "venue", "handicap", "debut_maiden")``; the bands live in
  ``countries/japan/config/race_types.yaml``, read through ``core.config.load_country_yaml``.
- ``segment_labels(card, board) -> dict[str, str]``, pure, keyed by exactly SEGMENT_COLUMNS. From
  the card mapping it reads race_class, surface, distance_m, weight_type, going and venue; from the
  board (a real ``board.snapshot.RaceBoard``, the observed board at the checkpoint) the field (the
  runners priced on its Win board, ``RaceBoard.win``) and the favourite (its lowest Win price).
  - class_group: DEBUT debut, MAIDEN maiden, C1/C2/C3 c1/c2/c3, OP and L open, G1-G3 graded.
  - distance_band: sprint <= 1400 m < mile <= 1800 < middle <= 2200 < long.
  - field_band: small <= 8 < mid <= 12 < large.
  - fav_band: le1.5, 1.5-2.0, 2.0-3.0, 3.0-5.0, gt5.0; each upper edge closed.
  - going: GOOD good, GOOD TO YIELDING yielding, SOFT soft, HEAVY heavy.
  - surface and venue as the card gives them; handicap and debut_maiden "yes" or "no".
  - A missing card value (absent, None, NaN, pd.NA) labels what it feeds "unknown"; a board with
    no Win price labels field_band and fav_band "unknown". No value is guessed.
- ``history_labels(years, *, checkpoints=(11, 6)) -> pd.DataFrame``: one row per race x checkpoint
  with race_id, race_date, checkpoint (minutes) and every segment column, labelled by the same
  ``segment_labels`` (looked up on the module when called) from the master frame through
  ``frame.load.load_frame`` with its default block set, a year at a time. It reads only the card's
  race_class, surface, distance_m and weight_type, card_going's going, the spine's venue and
  ``board_t<k>_win_odds`` of each asked checkpoint k (with the flags load_frame brings along).

The frame here is synthetic (written under a temp data directory in the layout
``tests/countries/japan/frame/load_synth.py`` uses, blocks declared with the real column names);
``frame.load.registry`` is replaced by that block set. Unasked columns of the files read are
poisoned (any read of them fails), unasked blocks' and years' files are garbled. Every expected
label below is worked out by hand from the ticket's bands.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import config, paths
from horsetrack.countries.japan.board.snapshot import (
    FINAL_TEXT,
    BoardLag,
    RaceBoard,
    board_at,
    final_board,
)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame import load as frame_load
from horsetrack.countries.japan.frame.blocks.spine import BLOCKS as SPINE_BLOCKS
from horsetrack.countries.japan.frame.checkpoints import checkpoint_rows
from horsetrack.countries.japan.frame.spec import Block, Column, block_file
from horsetrack.countries.japan.odds_log import POOL_TOTAL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frame"))
import load_synth  # noqa: E402  (the frame tests' synthetic helpers: poison_column, garble)

UTC = timezone.utc
SEGMENTS = (
    "class_group",
    "surface",
    "distance_band",
    "field_band",
    "fav_band",
    "going",
    "venue",
    "handicap",
    "debut_maiden",
)
UNKNOWN = "unknown"


def race_types():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import race_types as module

    return module


@pytest.fixture(autouse=True)
def empty_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty data directory: nothing on disk can stand in for the board given."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


# --------------------------------------------------------------------------- boards and cards

POST = datetime(2020, 2, 15, 6, 25, tzinfo=UTC)
RACE_ID = "jra:2020-02-15:TOK:09"


def board(win: Mapping[int, float], *, k: int = 11, scratched=()) -> RaceBoard:
    """A RaceBoard at post - k min with these Win prices (Place for the same runners)."""
    at = POST - timedelta(minutes=k)
    return RaceBoard(
        race_id=RACE_ID,
        post_utc=POST,
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(win),
        place={h: (1.0 + (o - 1.0) / 4.0, None) for h, o in win.items()},
        wide={},
        totals={"WIN": 1_000_000.0, "PLACE": 400_000.0},
        scratched=frozenset(scratched),
    )


def field(n: int, fav: float) -> dict[int, float]:
    """n runners on the Win board, the favourite (fav) on horse n // 2 + 1, the rest longer."""
    favourite = n // 2 + 1
    return {h: fav if h == favourite else round(fav + 1.7 + 2.3 * h, 1) for h in range(1, n + 1)}


BASE_CARD = {
    "race_class": "MAIDEN",
    "surface": "turf",
    "distance_m": 1600,
    "weight_type": "age",
    "going": "SOFT",
    "venue": "TOK",
}
BASE_LABELS = {
    "class_group": "maiden",
    "surface": "turf",
    "distance_band": "mile",
    "field_band": "mid",
    "fav_band": "le1.5",
    "going": "soft",
    "venue": "TOK",
    "handicap": "no",
    "debut_maiden": "yes",
}


def labels(card: Mapping[str, object], b: RaceBoard) -> dict[str, str]:
    got = race_types().segment_labels(card, b)
    assert set(got) == set(SEGMENTS), sorted(got)
    assert all(isinstance(v, str) for v in got.values()), got
    return dict(got)


# --------------------------------------------------------------------------- segment_labels


def test_segment_labels_match_a_hand_labelled_race():
    rt = race_types()
    assert tuple(rt.SEGMENT_COLUMNS) == SEGMENTS
    card = dict(BASE_CARD)
    win = {1: 5.2, 2: 1.4, 3: 8.0, 4: 12.5, 5: 3.9, 6: 22.0, 7: 6.6, 8: 41.0, 9: 15.0, 10: 9.8}
    b = board(win)
    assert len(b.win) == 10 and min(b.win.values()) == 1.4

    got = labels(card, b)

    assert got == BASE_LABELS
    assert card == BASE_CARD, "segment_labels changed the card it was given"
    assert labels(card, b) == got, "the same inputs gave other labels"


@pytest.mark.parametrize(
    ("race_class", "class_group", "debut_maiden"),
    [
        ("DEBUT", "debut", "yes"),
        ("MAIDEN", "maiden", "yes"),
        ("C1", "c1", "no"),
        ("C2", "c2", "no"),
        ("C3", "c3", "no"),
        ("OP", "open", "no"),
        ("L", "open", "no"),
        ("G1", "graded", "no"),
        ("G2", "graded", "no"),
        ("G3", "graded", "no"),
    ],
)
def test_class_group_and_debut_maiden_follow_the_card_class(race_class, class_group, debut_maiden):
    got = labels({**BASE_CARD, "race_class": race_class}, board(field(10, 1.4)))
    assert got == {**BASE_LABELS, "class_group": class_group, "debut_maiden": debut_maiden}


def test_going_handicap_surface_and_venue_follow_the_card():
    b = board(field(10, 1.4))
    cases = [
        ({"going": "GOOD"}, {"going": "good"}),
        ({"going": "GOOD TO YIELDING"}, {"going": "yielding"}),
        ({"going": "SOFT"}, {"going": "soft"}),
        ({"going": "HEAVY"}, {"going": "heavy"}),
        ({"weight_type": "handicap"}, {"handicap": "yes"}),
        ({"weight_type": "allowance"}, {"handicap": "no"}),
        ({"weight_type": "set"}, {"handicap": "no"}),
        ({"weight_type": "age"}, {"handicap": "no"}),
        ({"surface": "dirt"}, {"surface": "dirt"}),
        ({"venue": "KYO"}, {"venue": "KYO"}),
        ({"venue": "SAP"}, {"venue": "SAP"}),
        (
            {"race_class": "G2", "weight_type": "handicap", "going": "HEAVY", "venue": "NAK"},
            {
                "class_group": "graded",
                "debut_maiden": "no",
                "handicap": "yes",
                "going": "heavy",
                "venue": "NAK",
            },
        ),
    ]
    for change, expected in cases:
        assert labels({**BASE_CARD, **change}, b) == {**BASE_LABELS, **expected}, change


def test_band_edges_close_on_the_upper_side():
    bands = config.load_country_yaml("japan", "race_types")
    assert isinstance(bands, dict) and bands, "the bands live in config/race_types.yaml"

    b = board(field(10, 1.4))
    distances = [
        (1000, "sprint"),
        (1200, "sprint"),
        (1400, "sprint"),
        (1401, "mile"),
        (1600, "mile"),
        (1800, "mile"),
        (1801, "middle"),
        (2000, "middle"),
        (2200, "middle"),
        (2201, "long"),
        (2500, "long"),
        (3600, "long"),
    ]
    for metres, band in distances:
        got = labels({**BASE_CARD, "distance_m": metres}, b)
        assert got == {**BASE_LABELS, "distance_band": band}, metres

    fields = [
        (5, "small"),
        (7, "small"),
        (8, "small"),
        (9, "mid"),
        (10, "mid"),
        (12, "mid"),
        (13, "large"),
        (16, "large"),
        (18, "large"),
    ]
    for n, band in fields:
        got = labels(BASE_CARD, board(field(n, 1.4)))
        assert got == {**BASE_LABELS, "field_band": band}, n

    favourites = [
        (1.1, "le1.5"),
        (1.5, "le1.5"),
        (1.51, "1.5-2.0"),
        (1.8, "1.5-2.0"),
        (2.0, "1.5-2.0"),
        (2.01, "2.0-3.0"),
        (2.6, "2.0-3.0"),
        (3.0, "2.0-3.0"),
        (3.1, "3.0-5.0"),
        (5.0, "3.0-5.0"),
        (5.1, "gt5.0"),
        (14.0, "gt5.0"),
    ]
    for fav, band in favourites:
        got = labels(BASE_CARD, board(field(10, fav)))
        assert got == {**BASE_LABELS, "fav_band": band}, fav


# A race logged on the JRA-VAN board: ten runners drawn. Horse 9 is scratched and horse 10's Win
# price is withdrawn (an unpriced row, its Place still priced) by T-12; horse 10 is priced again
# at T-5 and the final board makes horse 2 a 1.3 favourite. At T-11 the field is 8 (small) with
# horse 3 the 2.4 favourite; the final board has 9 runners (mid) and a 1.3 favourite (le1.5).
T20 = {1: 6.0, 2: 3.4, 3: 2.4, 4: 9.0, 5: 14.0, 6: 4.8, 7: 21.0, 8: 33.0, 9: 1.9, 10: 2.2}
T12 = {1: 5.8, 2: 3.1, 3: 2.4, 4: 9.5, 5: 15.0, 6: 4.6, 7: 22.0, 8: 35.0}
T5 = {1: 5.5, 2: 1.6, 3: 2.9, 4: 9.9, 5: 16.0, 6: 5.0, 7: 25.0, 8: 38.0, 10: 7.5}
FINAL = {1: 6.1, 2: 1.3, 3: 3.2, 4: 11.0, 5: 18.0, 6: 5.4, 7: 27.0, 8: 41.0, 10: 8.1}


def logged_rows() -> list[dict]:
    rows = []

    def capture(minutes: float, win: Mapping[int, float], *, final: bool = False, extra=()):
        stamp = POST - timedelta(minutes=minutes)
        base = {
            "race_id": RACE_ID,
            "snapshot_utc": stamp,
            "fetched_utc": None,
            "source_update_utc": None if final else stamp,
            "page_state": FINAL_TEXT if final else "発売中",
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
        }
        for h, o in win.items():
            rows.append(base | {"pool": "WIN", "combination": str(h), "odds": o})
            lo = round(1.0 + (o - 1.0) / 4.0, 1)
            rows.append(base | {"pool": "PLACE", "combination": str(h), "odds": lo})
        for row in extra:
            rows.append(base | row)

    capture(20, T20)
    capture(
        12,
        T12,
        extra=(
            {"pool": "WIN", "combination": "9", "odds": None, "status_raw": "SCR"},
            {"pool": "PLACE", "combination": "9", "odds": None, "status_raw": "SCR"},
            {"pool": "WIN", "combination": "10", "odds": None},
            {"pool": "PLACE", "combination": "10", "odds": 1.4},
        ),
    )
    capture(5, T5)
    capture(-1, FINAL, final=True)
    return rows


def test_field_and_favourite_come_from_the_board_at_the_checkpoint():
    rows = logged_rows()
    at_t11 = board_at(rows, RACE_ID, POST - timedelta(minutes=11), post_utc=POST)
    final = final_board(rows, RACE_ID, post_utc=POST)
    # the fixture: the T-11 board prices 8 runners (9 scratched, 10 unpriced on Win), the final 9
    assert sorted(at_t11.win) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert 9 in at_t11.scratched and 10 in at_t11.place
    assert min(at_t11.win.values()) == 2.4
    assert final is not None and final.final and len(final.win) == 9
    assert min(final.win.values()) == 1.3

    card = {**BASE_CARD, "race_class": "C2"}
    got = labels(card, at_t11)

    expected = {**BASE_LABELS, "class_group": "c2", "debut_maiden": "no"}
    assert got == {**expected, "field_band": "small", "fav_band": "2.0-3.0"}
    # each board gives its own field and favourite: the T-5 board 9 runners, a 1.6 favourite
    at_t5 = board_at(rows, RACE_ID, POST - timedelta(minutes=5), post_utc=POST)
    assert labels(card, at_t5) == {**expected, "field_band": "mid", "fav_band": "1.5-2.0"}


def test_a_missing_card_value_labels_unknown():
    b = board(field(10, 1.4))
    feeds = {
        "race_class": ("class_group", "debut_maiden"),
        "surface": ("surface",),
        "distance_m": ("distance_band",),
        "weight_type": ("handicap",),
        "going": ("going",),
        "venue": ("venue",),
    }
    for key, fed in feeds.items():
        unknown = dict.fromkeys(fed, UNKNOWN)
        for missing in ("absent", None, math.nan, pd.NA):
            card = dict(BASE_CARD)
            if isinstance(missing, str):  # "absent": the key is not in the card
                del card[key]
            else:
                card[key] = missing
            assert labels(card, b) == {**BASE_LABELS, **unknown}, (key, missing)

    # no price on the Win board: no field and no favourite to read
    empty = board({}, scratched={1, 2})
    got = labels(BASE_CARD, empty)
    assert got == {**BASE_LABELS, "field_band": UNKNOWN, "fav_band": UNKNOWN}

    # every value missing at once: only the board's labels are known
    got = labels({}, b)
    assert got == {**dict.fromkeys(SEGMENTS, UNKNOWN), "field_band": "mid", "fav_band": "le1.5"}


# --------------------------------------------------------------------------- the frame


def _col(name: str, kind: str, dtype: str) -> Column:
    return Column(name, kind, dtype, "synthetic", "synthetic (#1023 tests)")


def _block(name: str, rule: str, columns: list[tuple[str, str, str]]) -> Block:
    declared = [_col("race_id", "key", "string"), _col("horse_id", "key", "string")]
    declared += [_col(n, kind, dtype) for n, kind, dtype in columns]

    def never(year, spine):
        raise AssertionError("history_labels never builds a block")

    return Block(
        name=name,
        panel="runners",
        rule=rule,
        sources=("synthetic",),
        build=never,
        columns=lambda: list(declared),
    )


UTC_TYPE = "timestamp[us, UTC]"


def _board_block(cp: str) -> Block:
    return _block(
        f"board_{cp}",
        "avail",
        [
            (f"board_{cp}_win_odds", "feature", "float32"),
            (f"board_{cp}_place_lo", "feature", "float32"),
            (f"board_{cp}_scratched", "feature", "bool"),
            (f"board_{cp}_avail_utc", "avail", UTC_TYPE),
            (f"has_board_{cp}", "has", "int8"),
        ],
    )


SPINE = SPINE_BLOCKS[0]
FRAME_BLOCKS: dict[str, Block] = {
    "spine": SPINE,
    "card": _block(
        "card",
        "avail",
        [
            ("race_name", "feature", "string"),
            ("race_class", "feature", "string"),
            ("weight_type", "feature", "string"),
            ("distance_m", "feature", "int64"),
            ("surface", "feature", "string"),
            ("field_size", "feature", "int64"),
            ("is_scratched", "feature", "bool"),
            ("card_avail_utc", "avail", UTC_TYPE),
            ("has_card", "has", "int8"),
        ],
    ),
    "card_going": _block(
        "card_going",
        "avail",
        [
            ("going", "feature", "string"),
            ("going_raw", "feature", "string"),
            ("card_going_avail_utc", "avail", UTC_TYPE),
            ("has_card_going", "has", "int8"),
        ],
    ),
    "board_t11": _board_block("t11"),
    "board_t6": _board_block("t6"),
    "board_t3": _board_block("t3"),
    "y_result": _block(
        "y_result",
        "label",
        [
            ("y_finish_pos", "label", "int64"),
            ("y_win_odds", "label", "float64"),
            ("y_has_result", "has", "int8"),
        ],
    ),
}
# never read: every column of the files read that history_labels is not to read
POISONED = {
    "card": ("race_name", "field_size", "is_scratched"),
    "card_going": ("going_raw",),
    "board_t11": ("board_t11_place_lo", "board_t11_scratched"),
    "board_t6": ("board_t6_place_lo", "board_t6_scratched"),
}
NEVER_OPENED = ("board_t3", "y_result")  # a later board and the results: garbled files
ARROW = {
    "string": pa.string(),
    "float64": pa.float64(),
    "float32": pa.float32(),
    "int64": pa.int64(),
    "int8": pa.int8(),
    "bool": pa.bool_(),
    "date32": pa.date32(),
    UTC_TYPE: pa.timestamp("us", tz="UTC"),
}

# name: (race_id, card {race_class, surface, distance_m, weight_type}, going,
#        T-11 Win prices by horse (None unpriced), T-6 Win prices (None: no board at T-6))
FRAME_RACES = {
    "R1": (
        "jra:2019-06-01:TOK:11",
        ("G1", "turf", 2400, "age"),
        "GOOD",
        [5.5, 3.0, 8.0, 12.0, 4.5, 30.0, 18.0, 7.75, 10.0, 25.0],
        [5.0, 2.0, 9.0, 13.0, 4.25, 31.0, 19.0, 7.25, None, 26.0],
    ),
    "R2": (
        "jra:2019-06-01:TOK:01",
        ("DEBUT", "dirt", 1400, "age"),
        "HEAVY",
        [1.5, 4.0, 6.0, 9.0, 15.0, 22.0, 40.0, 11.0],
        [1.6, 3.8, 6.2, None, 15.5, 23.0, 41.0, 12.0],
    ),
    "R3": (
        "jra:2019-11-09:KYO:05",
        ("C2", "turf", 1800, "handicap"),
        None,
        [6.0, 8.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 23.0, 25.0, 27.0, 29.0],
        [5.0, 8.0, 9.0, 11.0, None, 15.0, 17.0, 19.0, 21.0, 23.0, 25.0, 27.0, 29.0],
    ),
    "R4": (
        "jra:2020-02-15:NAK:03",
        ("MAIDEN", "dirt", 2200, "allowance"),
        "GOOD TO YIELDING",
        [1.375, 3.5, 5.5, 7.5, 9.5, 11.5, 13.5, 15.5, 17.5],
        None,
    ),
    "R5": (
        "jra:2020-02-15:NAK:07",
        ("OP", "turf", None, "set"),
        "SOFT",
        [4.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
        [3.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
    ),
    "R6": (
        "jra:2020-05-02:KYO:10",
        ("L", "turf", 1401, "handicap"),
        "GOOD",
        [2.5, *(4.0 + h for h in range(17))],
        [*(4.0 + h for h in range(16)), 1.75, 30.0],
    ),
}
# by hand: (class_group, surface, distance_band, going, venue, handicap, debut_maiden) and
# (field_band, fav_band) at T-11 and at T-6
CARD_LABELS = {
    "R1": ("graded", "turf", "long", "good", "TOK", "no", "no"),
    "R2": ("debut", "dirt", "sprint", "heavy", "TOK", "no", "yes"),
    "R3": ("c2", "turf", "mile", UNKNOWN, "KYO", "yes", "no"),
    "R4": ("maiden", "dirt", "middle", "yielding", "NAK", "no", "yes"),
    "R5": ("open", "turf", UNKNOWN, "soft", "NAK", "no", "no"),
    "R6": ("open", "turf", "mile", "good", "KYO", "yes", "no"),
}
BOARD_LABELS = {
    ("R1", 11): ("mid", "2.0-3.0"),
    ("R1", 6): ("mid", "1.5-2.0"),
    ("R2", 11): ("small", "le1.5"),
    ("R2", 6): ("small", "1.5-2.0"),
    ("R3", 11): ("large", "gt5.0"),
    ("R3", 6): ("mid", "3.0-5.0"),
    ("R4", 11): ("mid", "le1.5"),
    ("R4", 6): (UNKNOWN, UNKNOWN),
    ("R5", 11): ("mid", "3.0-5.0"),
    ("R5", 6): ("mid", "2.0-3.0"),
    ("R6", 11): ("large", "2.0-3.0"),
    ("R6", 6): ("large", "1.5-2.0"),
}
YEARS = (2019, 2020)


def _day(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def _post(race_id: str) -> datetime:
    day, no = _day(race_id), int(race_id.split(":")[3])
    return datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC) + timedelta(minutes=30 * no)


def _runner_rows(year: int) -> list[dict]:
    """Every runner of the year's races, in the spine's order (race_id, horse_no), with each
    block's values."""
    out = []
    for name, (rid, card, going, t11, t6) in sorted(FRAME_RACES.items(), key=lambda i: i[1][0]):
        day = _day(rid)
        if day.year != year:
            continue
        race_class, surface, distance, weight_type = card
        post = _post(rid)
        for i, o11 in enumerate(t11):
            h = i + 1
            o6 = None if t6 is None else t6[i]
            out.append(
                {
                    "race_id": rid,
                    "horse_id": f"{day.year}{int(rid.split(':')[3]):02d}{h:02d}{day.day:02d}"
                    f"{day.month:02d}",
                    "race_date": day,
                    "venue": rid.split(":")[2],
                    "race_no": int(rid.split(":")[3]),
                    "horse_no": h,
                    "post_utc": post,
                    "era_pre_reform": 0,
                    "race_name": f"synthetic {name}",
                    "race_class": race_class,
                    "weight_type": weight_type,
                    "distance_m": distance,
                    "surface": surface,
                    "field_size": len(t11) + 5,
                    "is_scratched": False,
                    "card_avail_utc": post - timedelta(hours=10),
                    "has_card": 1,
                    "going": going,
                    "going_raw": None if going is None else "1",
                    "card_going_avail_utc": None if going is None else post - timedelta(hours=1),
                    "has_card_going": 0 if going is None else 1,
                    **_board_values("t11", o11, post, 11),
                    **_board_values("t6", o6, post if t6 is not None else None, 6),
                    **_board_values("t3", 1.1, post, 3),
                    "y_finish_pos": h,
                    "y_win_odds": 1.05 + h,
                    "y_has_result": 1,
                }
            )
    return out


def _board_values(cp: str, odds: float | None, post: datetime | None, k: int) -> dict:
    return {
        f"board_{cp}_win_odds": odds,
        f"board_{cp}_place_lo": None if odds is None else 1.0 + odds / 5.0,
        f"board_{cp}_scratched": None if post is None else odds is None,
        f"board_{cp}_avail_utc": None if post is None else post - timedelta(minutes=k),
        f"has_board_{cp}": 0 if post is None else 1,
    }


def _write(path: Path, block: Block, rows: list[dict]) -> None:
    columns = [c for c in block.columns()]
    schema = pa.schema([(c.name, ARROW[c.dtype]) for c in columns])
    table = pa.Table.from_pylist([{c.name: r[c.name] for c in columns} for r in rows], schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="none", use_dictionary=False)


@pytest.fixture
def frame(monkeypatch: pytest.MonkeyPatch, empty_data_dir: Path) -> Path:
    """The synthetic frame of YEARS under the data directory, its unasked columns poisoned and its
    unasked files garbled; the frame's block set replaced by FRAME_BLOCKS."""
    root = load_synth.frame_root(empty_data_dir)
    for year in YEARS:
        rows = _runner_rows(year)
        for name, block in FRAME_BLOCKS.items():
            path = root / block_file(block, year)
            _write(path, block, rows)
            for column in POISONED.get(name, ()):
                load_synth.poison_column(path, column)
                with pytest.raises((OSError, pa.ArrowException)):  # the poison holds
                    pq.read_table(path, columns=[column])
            if name in NEVER_OPENED:
                load_synth.garble(path)
    for block in FRAME_BLOCKS.values():  # a year never asked for
        path = root / block_file(block, 2021)
        path.parent.mkdir(parents=True, exist_ok=True)
        load_synth.garble(path)
    monkeypatch.setattr(frame_load, "registry", lambda: dict(FRAME_BLOCKS))
    monkeypatch.setattr(frame_blocks, "registry", lambda: dict(FRAME_BLOCKS))
    return root


def expected_rows(checkpoints=(11, 6)) -> set[tuple]:
    out = set()
    for name, (rid, *_) in FRAME_RACES.items():
        cg, surface, dist, going, venue, handicap, dm = CARD_LABELS[name]
        for k in checkpoints:
            fb, fav = BOARD_LABELS[(name, k)]
            out.add((rid, _day(rid), k, cg, surface, dist, fb, fav, going, venue, handicap, dm))
    return out


def plain_rows(frame: pd.DataFrame) -> list[tuple]:
    for column in ("race_id", "race_date", "checkpoint", *SEGMENTS):
        assert column in frame.columns, f"history_labels has no column {column}"
    out = []
    for record in frame.to_dict("records"):
        out.append(
            (
                str(record["race_id"]),
                pd.Timestamp(record["race_date"]).date(),
                int(record["checkpoint"]),
                *(str(record[c]) for c in SEGMENTS),
            )
        )
    return out


def test_history_labels_read_the_frame_column_scoped_a_year_at_a_time(frame):
    got = plain_rows(race_types().history_labels(list(YEARS)))

    assert len(got) == len(set(got)) == len(FRAME_RACES) * 2, "one row per race x checkpoint"
    assert set(got) == expected_rows()


def test_history_labels_at_t6_read_only_the_t6_board(frame):
    """A T-6 label reads the board at T-6 alone: with the T-11 prices poisoned too, the T-6 rows
    are the hand labels of the T-6 boards."""
    for year in YEARS:
        load_synth.poison_column(frame / block_file(FRAME_BLOCKS["board_t11"], year),
                                 "board_t11_win_odds")  # fmt: skip

    got = plain_rows(race_types().history_labels(list(YEARS), checkpoints=(6,)))

    assert len(got) == len(set(got)) == len(FRAME_RACES)
    assert set(got) == expected_rows(checkpoints=(6,))


def test_history_labels_one_year_reads_that_year_only(frame):
    for path in (frame / "runners").rglob("2020.parquet"):
        load_synth.garble(path)

    got = plain_rows(race_types().history_labels([2019]))

    assert set(got) == {r for r in expected_rows() if r[1].year == 2019}
    assert len(got) == 6


def test_history_and_live_labels_come_from_the_same_segment_labels(frame, monkeypatch):
    rt = race_types()
    real = rt.segment_labels
    seen: list[tuple[Mapping, RaceBoard]] = []

    def spy(card, b):
        assert isinstance(card, Mapping), type(card)
        assert isinstance(b, RaceBoard), type(b)
        seen.append((dict(card), b))
        return {**real(card, b), "venue": "via-segment-labels"}

    monkeypatch.setattr(rt, "segment_labels", spy)

    got = plain_rows(rt.history_labels(list(YEARS)))

    assert len(got) == len(FRAME_RACES) * 2
    assert {row[3 + SEGMENTS.index("venue")] for row in got} == {"via-segment-labels"}
    # each history board is the race's board at its checkpoint: R1's T-11 Win prices by horse
    r1 = [b for _, b in seen if b.race_id == FRAME_RACES["R1"][0]]
    wins = sorted(tuple(sorted(b.win.items())) for b in r1)
    t11 = tuple((i + 1, o) for i, o in enumerate(FRAME_RACES["R1"][3]))
    t6 = tuple((i + 1, o) for i, o in enumerate(FRAME_RACES["R1"][4]) if o is not None)
    assert wins == sorted([t11, t6])


# --------------------------------------------------------------------------- the lagged T-k board
#
# On the real frame, `board_t<k>` is the T-k board by construction (the latest rows stamped at or
# before post - k min, `board.snapshot.history_checkpoint`) and its `board_t<k>_avail_utc` is that
# stamp + the JRA-VAN lag_s, mostly after post - k. Its field and favourite are the race's T-k
# labels all the same; the card and the going are still known only by post - k. The board values
# below are built by the board block's own code (`frame.checkpoints.checkpoint_rows` and
# `frame.blocks.board._runner_rows`) from synthetic JRA-VAN rows under a made-up lag (D21).

BOARD_LAG_S = 150  # made up: a realistic few minutes
BOARD_LAG = BoardLag(lag_s=BOARD_LAG_S, post_close_min=2)
# a card or a going released this long after post - k: known at post - k + lag, not at post - k
LATE = {
    # R2's going after post - 11 min (known by post - 6): going unknown at T-11 only
    ("R2", "card_going"): timedelta(minutes=-11, seconds=60),
    # R5's card after post - 6 min: its card labels unknown at both checkpoints
    ("R5", "card"): timedelta(minutes=-6, seconds=30),
    # R6's card after post - 11 min (known by post - 6): its card labels unknown at T-11 only
    ("R6", "card"): timedelta(minutes=-11, seconds=30),
}
# seconds from the T-k board's stamp to post - k: 40 s (stamp + lag after post - k) except where the
# last capture before post - k is older than the lag (stamp + lag at or before post - k)
STAMP_BEFORE_S = {name: 40 for name in FRAME_RACES} | {"R1": 240, "R5": 240}


def _jravan_day(year: int, k: int) -> pd.DataFrame:
    """The year's synthetic JRA-VAN WIN rows and WIN pool totals around post - k: the T-k prices
    stamped STAMP_BEFORE_S before post - k, older prices 3 min earlier and newer ones 50 s after
    post - k (never on the T-k board)."""
    rows = []
    for name, (rid, _card, _going, t11, t6) in FRAME_RACES.items():
        prices = t11 if k == 11 else t6
        if _day(rid).year != year or prices is None:
            continue
        post = _post(rid)
        at = post - timedelta(minutes=k)
        last = at - timedelta(seconds=STAMP_BEFORE_S[name])
        for stamp, shift in (
            (last - timedelta(seconds=180), 0.5),
            (last, 0.0),
            (at + timedelta(seconds=50), -0.9),
        ):
            for h, odds in enumerate(prices, start=1):
                rows.append(
                    {
                        "race_id": rid,
                        "pool": "WIN",
                        "combination": str(h),
                        "snapshot_utc": stamp,
                        "post_utc": post,
                        "odds": None if odds is None else odds + shift,
                        "odds_hi": None,
                        "investment": None,
                        "status_raw": None,
                    }
                )
            rows.append(
                {
                    "race_id": rid,
                    "pool": "WIN",
                    "combination": POOL_TOTAL,
                    "snapshot_utc": stamp,
                    "post_utc": post,
                    "odds": None,
                    "odds_hi": None,
                    "investment": 1_000_000.0,
                    "status_raw": None,
                }
            )
    day = pd.DataFrame(rows)
    return day.astype(
        {
            "snapshot_utc": "datetime64[us, UTC]",
            "post_utc": "datetime64[us, UTC]",
            "odds": "float64",
            "odds_hi": "float64",
            "investment": "float64",
            "status_raw": "object",
        }
    )


def _block_board(year: int, k: int) -> dict[tuple[str, int], tuple[float | None, datetime]]:
    """(race_id, horse_no) -> (win_odds, avail_utc) of the board block's T-k rows of the year."""
    from horsetrack.countries.japan.frame.blocks import board as board_block

    day = _jravan_day(year, k)
    if day.empty:
        return {}
    rows = checkpoint_rows(day, checkpoint=f"t{k}", lag=BOARD_LAG)
    built = board_block._runner_rows(rows, BOARD_LAG)
    out = {}
    for rid, h, odds, avail in built[["race_id", "horse_no", "win_odds", "avail_utc"]].itertuples(
        index=False, name=None
    ):
        out[(str(rid), int(h))] = (
            None if pd.isna(odds) else float(odds),
            pd.Timestamp(avail).to_pydatetime(),
        )
    return out


def _lagged_rows(year: int) -> list[dict]:
    """`_runner_rows(year)` with the board block's own T-11 and T-6 values (avail = stamp + lag)
    and the LATE card and going releases."""
    names = {rid: name for name, (rid, *_) in FRAME_RACES.items()}
    boards = {k: _block_board(year, k) for k in (11, 6)}
    out = []
    for row in _runner_rows(year):
        row = dict(row)
        post, key = row["post_utc"], (row["race_id"], row["horse_no"])
        for k in (11, 6):
            cp = f"t{k}"
            got = boards[k].get(key)
            if got is None:
                continue
            odds, avail = got
            row[f"board_{cp}_win_odds"] = odds
            row[f"board_{cp}_avail_utc"] = avail
            row[f"has_board_{cp}"] = 1
        name = names[row["race_id"]]
        if (name, "card") in LATE:
            row["card_avail_utc"] = post + LATE[(name, "card")]
        if (name, "card_going") in LATE:
            row["card_going_avail_utc"] = post + LATE[(name, "card_going")]
        out.append(row)
    return out


@pytest.fixture
def lagged_frame(frame: Path, empty_data_dir: Path) -> Path:
    """`frame` with its card, card_going, board_t11 and board_t6 files rewritten from
    `_lagged_rows` (the same poisoned columns), and the lag file in the data directory."""
    for year in YEARS:
        rows = _lagged_rows(year)
        for name in ("card", "card_going", "board_t11", "board_t6"):
            path = frame / block_file(FRAME_BLOCKS[name], year)
            _write(path, FRAME_BLOCKS[name], rows)
            for column in POISONED.get(name, ()):
                load_synth.poison_column(path, column)
    reports = empty_data_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "jravan-board-lag.json").write_text(
        json.dumps({"lag_s": BOARD_LAG_S, "post_close_min": BOARD_LAG.post_close_min}),
        encoding="utf-8",
    )
    return frame


def lagged_expected_rows(checkpoints=(11, 6)) -> set[tuple]:
    """expected_rows with the LATE releases by hand: a card released after post - k labels its
    class_group, surface, distance_band, handicap and debut_maiden unknown, a going after post - k
    its going; the T-k board's field and favourite are the hand labels whatever the lag."""
    card_unknown = {("R5", 11), ("R5", 6), ("R6", 11)}
    going_unknown = {("R2", 11)}
    out = set()
    for name, (rid, *_) in FRAME_RACES.items():
        cg, surface, dist, going, venue, handicap, dm = CARD_LABELS[name]
        for k in checkpoints:
            c, s, d, hc, m = (cg, surface, dist, handicap, dm)
            if (name, k) in card_unknown:
                c = s = d = hc = m = UNKNOWN
            g = UNKNOWN if (name, k) in going_unknown else going
            fb, fav = BOARD_LABELS[(name, k)]
            out.add((rid, _day(rid), k, c, s, d, fb, fav, g, venue, hc, m))
    return out


def test_the_block_board_matches_the_hand_boards_and_lands_after_post_minus_k():
    """The fixture's premise: the board block's T-k rows are FRAME_RACES' T-k prices, available
    at their stamp + lag: after post - k for every race but R1 and R5 (each year has both)."""
    after = set()
    for year in YEARS:
        for k in (11, 6):
            got = _block_board(year, k)
            for name, (rid, _card, _going, t11, t6) in FRAME_RACES.items():
                prices = t11 if k == 11 else t6
                if _day(rid).year != year or prices is None:
                    continue
                at = _post(rid) - timedelta(minutes=k)
                stamp = at - timedelta(seconds=STAMP_BEFORE_S[name])
                for h, odds in enumerate(prices, start=1):
                    win, avail = got[(rid, h)]
                    assert win == odds, (rid, k, h)
                    assert avail == stamp + timedelta(seconds=BOARD_LAG_S), (rid, k, h)
                    if avail > at:
                        after.add((name, k))
    assert after == {(n, k) for n in ("R2", "R3", "R6") for k in (11, 6)} | {("R4", 11)}


@pytest.mark.parametrize("checkpoints", [(11, 6), (11,), (6,)], ids=["both", "t11", "t6"])
def test_history_labels_read_the_tk_board_whose_avail_carries_the_lag(lagged_frame, checkpoints):
    """The T-k board labels field_band and fav_band although its avail_utc is post - k + lag,
    while a card or a going released after post - k still labels unknown at T-k."""
    got = plain_rows(race_types().history_labels(list(YEARS), checkpoints=checkpoints))
    want = lagged_expected_rows(checkpoints)

    assert len(got) == len(set(got)) == len(FRAME_RACES) * len(checkpoints)
    # per race x checkpoint, the labels that differ (a readable diff)
    by_key = {(r[0], r[2]): dict(zip(SEGMENTS, r[3:], strict=True)) for r in got}
    wanted = {(r[0], r[2]): dict(zip(SEGMENTS, r[3:], strict=True)) for r in want}
    wrong = {
        key: {
            c: (by_key.get(key, {}).get(c), v)
            for c, v in labels_.items()
            if by_key.get(key, {}).get(c) != v
        }
        for key, labels_ in wanted.items()
    }
    assert {key: diff for key, diff in wrong.items() if diff} == {}, "(got, want) per label"
    assert set(got) == want
