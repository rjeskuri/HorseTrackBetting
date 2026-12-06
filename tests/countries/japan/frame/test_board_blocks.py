"""Ticket #900: the WIN and PLACE board checkpoint blocks `board_<cp>` of the master frame.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds a `runners` block `board_<cp>` for each cp in ('eve', 'morning',
  't60', 't30', 't20', 't11', 't6'), `rule == 'avail'` (`block_rule('odds_timeseries')`), first
  year at or before 2003, each holding exactly the spine's rows. They are built from the year's
  JRA-VAN history day files (`processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet`) under the
  lag file, by `frame.checkpoints.checkpoint_rows`' rule; the tests build `captures` first in the
  same `build_year` call, so a block reading `load_captures` finds the panel.
- The board of a race at cp: one row per (pool, combination), `__pool__` totals included. For
  'eve' and 'morning' the rows of that capture kind (`kept_captures`: the latest capture before
  00:00 JST of the race date; the first at or after 07:00 JST). For 't<k>' the latest
  non-post-close row stamped at or before post - max(k, post_close_min) min, each (pool,
  combination) on its own, so t11 and t6 are `board.snapshot.history_checkpoint`.
- Per runner (the spine's horse_no), the columns of `board_<cp>`:
  `board_<cp>_stamp_utc` (the stamp of its WIN row used), `_age_s` (post_utc - that stamp, in
  seconds), `_win_odds`, `_place_lo`, `_place_hi` (null where scratched), `_scratched` (the WIN or
  PLACE row used is 'SCR'), `_win_pool_yen`, `_place_pool_yen`, `_bracket_pool_yen`,
  `_quinella_pool_yen` (the race's `__pool__` investment of WIN, PLACE, BRACKET_QUINELLA, QUINELLA
  on that board), `board_<cp>_avail_utc` (the latest stamp + lag_s among the race's rows used) and
  `has_board_<cp>` (int8: 1 when the runner has a row at cp, else 0 with every other column null).
- The dictionary (`Block.columns()`) is exactly the file: keys first, the dtype written, kinds
  key / feature / avail / has.

All data is synthetic, written under tmp_path (HORSETRACK_DATA_DIR points there); the lag values
are made up (D21). Expected stamps are worked out by hand from the boards below; t11 and t6 are
also checked against `history_checkpoint` on the same rows.

Ticket #1199 (one checkpoint grid) amends the contract above:

- There is a `board_<cp>` block for each cp of `frame.checkpoints.CHECKPOINTS`: the grid 'open',
  'eve', 'morning', 't60', 't55', ... 't10' (every 5 minutes), 't5', 't4', 't3', 't2', 't1', and
  the legacy 't11', 't6'.
- 'open' is every row of the race's first board (its earliest capture with a post, stamped at or
  before post - post_close_min). 'morning' is the as-of board at 09:00 JST of the race date (the
  latest non-post-close row of each (pool, combination) stamped at or before 09:00 JST; a race
  with no race-day capture by then gets its eve rows, a race with no row by then has no morning
  board), no longer the first capture at or after 07:00 JST. 'eve' and every 't<k>' are as above.
- `_age_s` is the board's age at its checkpoint, in seconds: the checkpoint time - the stamp of
  the runner's row used, where the checkpoint time is post - k min for 't<k>' (k, not
  max(k, post_close_min)), 00:00 JST of the race date for 'eve', 09:00 JST for 'morning' and the
  stamp itself for 'open' (age 0). It is no longer post_utc - stamp.
- Before 2023 JRA-VAN has no board after about T-6, so 't5' to 't1' hold the T-6 board with its
  age; a race with no board before a checkpoint is missing there (has_ 0, every value null).

Ticket #1258 versions the selection rule: everything above is rule 1, kept for frozen studies as
`board.block(cp, rule=1)`; the registry's blocks move to rule 2 (availability first, coherent
pool boards; tests/countries/japan/frame/test_board_selection_rule.py). Every test here pins
rule 1: the autouse `legacy_rule` fixture puts rule 1's blocks in the registry's place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import BoardLag, history_checkpoint
from horsetrack.countries.japan.logger.compact import SCHEMA

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import board as board_block
from horsetrack.countries.japan.frame.blocks import captures as captures_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import FRAME_START, block_file, frame_dir

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
TOKYO = ZoneInfo("Asia/Tokyo")
# the grid and the legacy checkpoints (#1199), restated here, never imported
GRID = (
    "open",
    "eve",
    "morning",
    "t60",
    "t55",
    "t50",
    "t45",
    "t40",
    "t35",
    "t30",
    "t25",
    "t20",
    "t15",
    "t10",
    "t5",
    "t4",
    "t3",
    "t2",
    "t1",
)
LEGACY = ("t11", "t6")
CPS = GRID + LEGACY
T_CPS = tuple(cp for cp in CPS if cp.startswith("t"))
MINUTES = {cp: int(cp[1:]) for cp in T_CPS}
# #900's seven: the tests of rules no checkpoint time moves (scratches, no votes) build these only
SEVEN = ("eve", "morning", "t60", "t30", "t20", "t11", "t6")
BOARD_BLOCKS = tuple(f"board_{cp}" for cp in CPS)
POOL_TOTAL = "__pool__"
POOLS = ("WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA")
POOL_COLUMNS = {
    "WIN": "win_pool_yen",
    "PLACE": "place_pool_yen",
    "BRACKET_QUINELLA": "bracket_pool_yen",
    "QUINELLA": "quinella_pool_yen",
}
SUFFIXES = (
    "stamp_utc",
    "age_s",
    "win_odds",
    "place_lo",
    "place_hi",
    "scratched",
    *POOL_COLUMNS.values(),
    "avail_utc",
)
YEAR = 2025
LAG_3 = BoardLag(lag_s=60, post_close_min=3)
LAG_8 = BoardLag(lag_s=60, post_close_min=8)


# ---------------------------------------------------------------------------------------------
# The synthetic boards
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    race_id: str
    post: str  # post_time_local, JST wall clock
    horses: tuple[str, ...]  # horse_ids on the board; horse_no is the position + 1
    stamps: tuple[str, ...]  # snapshot_utc of each capture
    scratched_from: tuple[tuple[int, str], ...] = ()  # (horse_no, first SCR stamp)
    no_pool_row: tuple[tuple[str, str], ...] = ()  # (pool, stamp) without a __pool__ row
    no_win_row: tuple[tuple[int, str], ...] = ()  # (horse_no, stamp) without a WIN row

    @property
    def day(self) -> date:
        return fs.day_of(self.race_id)

    @property
    def post_utc(self) -> datetime:
        post = fs.post_utc_of(self.day, self.post)
        assert post is not None
        return post

    @property
    def race_no(self) -> int:
        return fs.race_no_of(self.race_id)

    def index(self, stamp: str) -> int:
        return list(self.stamps).index(stamp)

    def scratched(self, horse_no: int, stamp: str) -> bool:
        return any(h == horse_no and fs.utc(stamp) >= fs.utc(s) for h, s in self.scratched_from)


# post 15:40 JST = 06:40Z on 2025-03-01; 00:00 JST of the race date is 2025-02-28T15:00Z,
# 07:00 JST 2025-02-28T22:00Z and 09:00 JST 2025-03-01T00:00Z. Horse 3 is scratched from 06:12Z;
# the 06:20Z capture has no BRACKET_QUINELLA pool row.
R11 = Board(
    "jra:2025-03-01:TOK:11",
    "15:40",
    ("2021100111", "2021100112", "2021100113", "2021100114"),
    (
        "2025-02-28T10:00Z",  # open: the first board, an earlier eve capture
        "2025-02-28T12:30Z",  # eve: the latest before 00:00 JST
        "2025-02-28T15:00Z",  # 00:00 JST itself: not the eve
        "2025-02-28T21:59Z",  # 06:59 JST
        "2025-02-28T22:00Z",  # 07:00 JST itself: the capture panel's morning kind
        "2025-02-28T22:30Z",  # morning: the latest at or before 09:00 JST
        "2025-03-01T05:30Z",  # post - 70
        "2025-03-01T05:40Z",  # post - 60
        "2025-03-01T05:55Z",
        "2025-03-01T06:08Z",  # post - 32
        "2025-03-01T06:12Z",  # post - 28
        "2025-03-01T06:20Z",  # post - 20
        "2025-03-01T06:29Z",  # post - 11
        "2025-03-01T06:31Z",  # post - 9
        "2025-03-01T06:34Z",  # post - 6
        "2025-03-01T06:37Z",  # post - 3
        "2025-03-01T06:38Z",  # post - 2: post-close
        "2025-03-01T06:41Z",  # after the post
    ),
    scratched_from=((3, "2025-03-01T06:12Z"),),
    no_pool_row=(("BRACKET_QUINELLA", "2025-03-01T06:20Z"),),
)
# post 10:05 JST = 01:05Z; horse 2 has no WIN row at 00:33Z and 00:53Z
R01 = Board(
    "jra:2025-03-01:TOK:01",
    "10:05",
    ("2021100011", "2021100012", "2021100013"),
    (
        "2025-02-28T11:00Z",  # open and eve
        "2025-02-28T22:05Z",  # the panel's morning kind
        "2025-02-28T23:30Z",  # morning (08:30 JST)
        "2025-03-01T00:04Z",  # post - 61 (09:04 JST: after 09:00, never the morning)
        "2025-03-01T00:05Z",  # post - 60
        "2025-03-01T00:20Z",  # post - 45
        "2025-03-01T00:33Z",  # post - 32
        "2025-03-01T00:37Z",  # post - 28
        "2025-03-01T00:44Z",  # post - 21
        "2025-03-01T00:46Z",  # post - 19
        "2025-03-01T00:53Z",  # post - 12
        "2025-03-01T00:56Z",  # post - 9
        "2025-03-01T00:58Z",  # post - 7
        "2025-03-01T01:00Z",  # post - 5
        "2025-03-01T01:02Z",  # post - 3
        "2025-03-01T01:03Z",  # post - 2
    ),
    no_win_row=((2, "2025-03-01T00:33Z"), (2, "2025-03-01T00:53Z")),
)
# post 12:00 JST = 03:00Z; no capture before 00:00 JST
R05 = Board(
    "jra:2025-03-01:NAK:05",
    "12:00",
    ("2021200051", "2021200052"),
    (
        "2025-02-28T23:00Z",  # open and morning
        "2025-03-01T01:00Z",  # post - 120
        "2025-03-01T02:00Z",  # post - 60
        "2025-03-01T02:30Z",  # post - 30
        "2025-03-01T02:40Z",  # post - 20
        "2025-03-01T02:49Z",  # post - 11
        "2025-03-01T02:52Z",  # post - 8
        "2025-03-01T02:54Z",  # post - 6
        "2025-03-01T02:56Z",  # post - 4
        "2025-03-01T02:58Z",  # post - 2
    ),
)
# post 13:00 JST = 04:00Z; no eve, and nothing between post - 90 and post - 2: every t board is
# the post - 90 capture, which is no kept capture of the panel (neither eve, morning nor window)
R09 = Board(
    "jra:2025-03-01:NAK:09",
    "13:00",
    ("2021200091", "2021200092", "2021200093"),
    (
        "2025-02-28T22:10Z",  # open and morning (07:10 JST)
        "2025-03-01T02:30Z",  # post - 90
        "2025-03-01T03:58Z",  # post - 2: post-close
    ),
)
# post 10:50 JST = 01:50Z; the board opens at post - 25 (10:25 JST): no morning board
R03 = Board(
    "jra:2025-03-01:NAK:03",
    "10:50",
    ("2021200031", "2021200032"),
    (
        "2025-03-01T01:25Z",  # post - 25
        "2025-03-01T01:38Z",  # post - 12
        "2025-03-01T01:45Z",  # post - 5
    ),
)
BOARDS = (R11, R01, R05, R09, R03)
BY_RACE = {b.race_id: b for b in BOARDS}

# Spine runners no board carries: R11's horse 5 (on the card, on no capture); TOK:12, on the card
# with no day-file rows; 2025-03-08, a spine day with no day file at all.
R11_EXTRA = Runner(R11.race_id, "2021100115", 5)
R12 = Race("jra:2025-03-01:TOK:12", "16:20")
R12_RUNNERS = (Runner(R12.race_id, "2021100121", 1), Runner(R12.race_id, "2021100122", 2))
M08 = Race("jra:2025-03-08:TOK:01", "10:05")
M08_RUNNERS = (Runner(M08.race_id, "2021800011", 1), Runner(M08.race_id, "2021800012", 2))
UNBOARDED = {
    (R11.race_id, R11_EXTRA.horse_id),
    *((r.race_id, r.horse_id) for r in (*R12_RUNNERS, *M08_RUNNERS)),
}


def by_checkpoint(per_race: dict[str, dict[str, str]]) -> dict[str, dict[str, str | None]]:
    """race -> cp -> stamp (a cp left out: no board) as cp -> race -> stamp or None."""
    return {cp: {race: table.get(cp) for race, table in per_race.items()} for cp in CPS}


# race -> cp -> the stamp of the race's board under post_close_min 3 (left out: no board), by hand
STAMPS: dict[str, dict[str, str | None]] = by_checkpoint(
    {
        R11.race_id: {
            "open": "2025-02-28T10:00Z",
            "eve": "2025-02-28T12:30Z",
            "morning": "2025-02-28T22:30Z",
            "t60": "2025-03-01T05:40Z",
            "t55": "2025-03-01T05:40Z",
            "t50": "2025-03-01T05:40Z",
            "t45": "2025-03-01T05:55Z",
            "t40": "2025-03-01T05:55Z",
            "t35": "2025-03-01T05:55Z",
            "t30": "2025-03-01T06:08Z",
            "t25": "2025-03-01T06:12Z",
            "t20": "2025-03-01T06:20Z",
            "t15": "2025-03-01T06:20Z",
            "t10": "2025-03-01T06:29Z",
            "t5": "2025-03-01T06:34Z",
            "t4": "2025-03-01T06:34Z",
            "t3": "2025-03-01T06:37Z",
            "t2": "2025-03-01T06:37Z",  # post - max(2, 3)
            "t1": "2025-03-01T06:37Z",
            "t11": "2025-03-01T06:29Z",
            "t6": "2025-03-01T06:34Z",
        },
        R01.race_id: {
            "open": "2025-02-28T11:00Z",
            "eve": "2025-02-28T11:00Z",
            "morning": "2025-02-28T23:30Z",
            "t60": "2025-03-01T00:05Z",
            "t55": "2025-03-01T00:05Z",
            "t50": "2025-03-01T00:05Z",
            "t45": "2025-03-01T00:20Z",
            "t40": "2025-03-01T00:20Z",
            "t35": "2025-03-01T00:20Z",
            "t30": "2025-03-01T00:33Z",
            "t25": "2025-03-01T00:37Z",
            "t20": "2025-03-01T00:44Z",
            "t15": "2025-03-01T00:46Z",
            "t10": "2025-03-01T00:53Z",
            "t5": "2025-03-01T01:00Z",
            "t4": "2025-03-01T01:00Z",
            "t3": "2025-03-01T01:02Z",
            "t2": "2025-03-01T01:02Z",
            "t1": "2025-03-01T01:02Z",
            "t11": "2025-03-01T00:53Z",
            "t6": "2025-03-01T00:58Z",
        },
        R05.race_id: {
            "open": "2025-02-28T23:00Z",
            "morning": "2025-02-28T23:00Z",
            "t60": "2025-03-01T02:00Z",
            "t55": "2025-03-01T02:00Z",
            "t50": "2025-03-01T02:00Z",
            "t45": "2025-03-01T02:00Z",
            "t40": "2025-03-01T02:00Z",
            "t35": "2025-03-01T02:00Z",
            "t30": "2025-03-01T02:30Z",
            "t25": "2025-03-01T02:30Z",
            "t20": "2025-03-01T02:40Z",
            "t15": "2025-03-01T02:40Z",
            "t10": "2025-03-01T02:49Z",
            "t5": "2025-03-01T02:54Z",
            "t4": "2025-03-01T02:56Z",
            "t3": "2025-03-01T02:56Z",
            "t2": "2025-03-01T02:56Z",
            "t1": "2025-03-01T02:56Z",
            "t11": "2025-03-01T02:49Z",
            "t6": "2025-03-01T02:54Z",
        },
        R09.race_id: {
            "open": "2025-02-28T22:10Z",
            "morning": "2025-02-28T22:10Z",
            **dict.fromkeys(T_CPS, "2025-03-01T02:30Z"),  # post - 90, at every t
        },
        R03.race_id: {
            "open": "2025-03-01T01:25Z",
            "t25": "2025-03-01T01:25Z",  # post - 25 itself
            "t20": "2025-03-01T01:25Z",
            "t15": "2025-03-01T01:25Z",
            "t10": "2025-03-01T01:38Z",
            "t5": "2025-03-01T01:45Z",
            "t4": "2025-03-01T01:45Z",
            "t3": "2025-03-01T01:45Z",
            "t2": "2025-03-01T01:45Z",
            "t1": "2025-03-01T01:45Z",
            "t11": "2025-03-01T01:38Z",
            "t6": "2025-03-01T01:38Z",
        },
    }
)
# post_close_min 8 moves every t<k> with k < 8 to post - 8 (open, eve, morning and the other t
# boards are unchanged)
AT_8 = {
    R11.race_id: "2025-03-01T06:31Z",
    R01.race_id: "2025-03-01T00:56Z",
    R05.race_id: "2025-03-01T02:52Z",
    R09.race_id: "2025-03-01T02:30Z",
    R03.race_id: "2025-03-01T01:38Z",
}
STAMPS_AT_8 = {cp: dict(AT_8) for cp in ("t6", "t5", "t4", "t3", "t2", "t1")}
# (cp, race, horse_no) -> the stamp of the horse's WIN row where it is not the race's board stamp
WIN_STAMPS = {
    ("t30", R01.race_id, 2): "2025-03-01T00:20Z",
    ("t11", R01.race_id, 2): "2025-03-01T00:46Z",
    ("t10", R01.race_id, 2): "2025-03-01T00:46Z",
}
# (cp, race, pool) -> the stamp of the pool total where it is not the race's board stamp
TOTAL_STAMPS = {
    ("t20", R11.race_id, "BRACKET_QUINELLA"): "2025-03-01T06:12Z",
    ("t15", R11.race_id, "BRACKET_QUINELLA"): "2025-03-01T06:12Z",
}


def stamps_for(cp: str, lag: BoardLag) -> dict[str, str | None]:
    if lag.post_close_min >= 8 and cp in STAMPS_AT_8:
        return STAMPS_AT_8[cp]
    return STAMPS[cp]


def checkpoint_time(day: date, post: datetime, cp: str, stamp: datetime) -> datetime:
    """When a board at `cp` is read (#1199): post - k min at t<k>, 00:00 JST of the race date at
    eve, 09:00 JST at morning, the board's own stamp at open."""
    if cp == "open":
        return stamp
    if cp == "eve":
        return datetime(day.year, day.month, day.day, tzinfo=TOKYO).astimezone(timezone.utc)
    if cp == "morning":
        return datetime(day.year, day.month, day.day, 9, tzinfo=TOKYO).astimezone(timezone.utc)
    return post - timedelta(minutes=MINUTES[cp])


# ---------------------------------------------------------------------------------------------
# #1199's grid world, 2022-06-04 (before 2023: JRA-VAN's six-minute cadence, no board after about
# T-6). 00:00 JST of the race date is 2022-06-03T15:00Z, 09:00 JST 2022-06-04T00:00Z.
# ---------------------------------------------------------------------------------------------

GRID_YEAR = 2022
GRID_DAY = date(2022, 6, 4)
LAG_G2 = BoardLag(lag_s=90, post_close_min=2)  # the lag file's post_close_min of the brief
LAG_G0 = BoardLag(lag_s=30, post_close_min=0)
# post 10:05 JST = 01:05Z: every six minutes from post - 60 to post - 6, then post - 1
G1 = Board(
    "jra:2022-06-04:TOK:01",
    "10:05",
    ("2019100011", "2019100012", "2019100013"),
    (
        "2022-06-03T08:00Z",  # open
        "2022-06-03T12:00Z",  # eve (21:00 JST)
        "2022-06-03T23:10Z",  # morning (08:10 JST)
        "2022-06-04T00:05Z",  # post - 60 (09:05 JST)
        "2022-06-04T00:11Z",  # post - 54
        "2022-06-04T00:17Z",  # post - 48
        "2022-06-04T00:23Z",  # post - 42
        "2022-06-04T00:29Z",  # post - 36
        "2022-06-04T00:35Z",  # post - 30
        "2022-06-04T00:41Z",  # post - 24
        "2022-06-04T00:47Z",  # post - 18
        "2022-06-04T00:53Z",  # post - 12
        "2022-06-04T00:59Z",  # post - 6
        "2022-06-04T01:04Z",  # post - 1: post-close at post_close_min 2
    ),
)
# post 12:25 JST = 03:25Z: nothing on race day before 09:30 JST, so the morning is the eve's
G2 = Board(
    "jra:2022-06-04:TOK:05",
    "12:25",
    ("2019100051", "2019100052"),
    (
        "2022-06-03T09:30Z",  # open
        "2022-06-03T14:59Z",  # eve (23:59 JST)
        "2022-06-04T00:30Z",  # 09:30 JST
        "2022-06-04T02:25Z",  # post - 60
        "2022-06-04T03:20Z",  # post - 5
        "2022-06-04T03:24Z",  # post - 1: post-close at post_close_min 2
    ),
)
# post 14:45 JST = 05:45Z: the board opens at post - 32
G3 = Board(
    "jra:2022-06-04:TOK:09",
    "14:45",
    ("2019100091", "2019100092"),
    ("2022-06-04T05:13Z", "2022-06-04T05:39Z"),  # post - 32, post - 6
)
# post 15:20 JST = 06:20Z: its one capture is at post - 1
G5 = Board(
    "jra:2022-06-04:TOK:11",
    "15:20",
    ("2019100111", "2019100112"),
    ("2022-06-04T06:19Z",),
)
GRID_BOARDS = (G1, G2, G3, G5)
G4 = Race("jra:2022-06-04:TOK:12", "16:10")  # on the card, no day-file row
G4_RUNNERS = (Runner(G4.race_id, "2019100121", 1), Runner(G4.race_id, "2019100122", 2))
GRID_BY_RACE = {b.race_id: b for b in GRID_BOARDS}


def _ages(stamp: str, ages: dict[str, int]) -> dict[str, tuple[str, int]]:
    return {cp: (stamp, age) for cp, age in ages.items()}


# race -> cp -> (stamp, age_s at the checkpoint) under post_close_min 2 (left out: no board), by
# hand
GRID_TABLE: dict[str, dict[str, tuple[str, int]]] = {
    G1.race_id: {
        "open": ("2022-06-03T08:00Z", 0),
        "eve": ("2022-06-03T12:00Z", 3 * 3600),
        "morning": ("2022-06-03T23:10Z", 50 * 60),
        "t60": ("2022-06-04T00:05Z", 0),
        "t55": ("2022-06-04T00:05Z", 300),
        "t50": ("2022-06-04T00:11Z", 240),
        "t45": ("2022-06-04T00:17Z", 180),
        "t40": ("2022-06-04T00:23Z", 120),
        "t35": ("2022-06-04T00:29Z", 60),
        "t30": ("2022-06-04T00:35Z", 0),
        "t25": ("2022-06-04T00:35Z", 300),
        "t20": ("2022-06-04T00:41Z", 240),
        "t15": ("2022-06-04T00:47Z", 180),
        "t10": ("2022-06-04T00:53Z", 120),
        # t5 to t1 hold the T-6 board, older at each
        "t5": ("2022-06-04T00:59Z", 60),
        "t4": ("2022-06-04T00:59Z", 120),
        "t3": ("2022-06-04T00:59Z", 180),
        "t2": ("2022-06-04T00:59Z", 240),
        "t1": ("2022-06-04T00:59Z", 300),
        "t11": ("2022-06-04T00:53Z", 60),
        "t6": ("2022-06-04T00:59Z", 0),
    },
    G2.race_id: {
        "open": ("2022-06-03T09:30Z", 0),
        "eve": ("2022-06-03T14:59Z", 60),
        "morning": ("2022-06-03T14:59Z", 9 * 3600 + 60),  # the eve's rows, nine hours old
        "t60": ("2022-06-04T02:25Z", 0),
        **{
            f"t{k}": ("2022-06-04T02:25Z", (60 - k) * 60)
            for k in (55, 50, 45, 40, 35, 30, 25, 20, 15, 10)
        },
        "t5": ("2022-06-04T03:20Z", 0),
        "t4": ("2022-06-04T03:20Z", 60),
        "t3": ("2022-06-04T03:20Z", 120),
        "t2": ("2022-06-04T03:20Z", 180),
        "t1": ("2022-06-04T03:20Z", 240),
        "t11": ("2022-06-04T02:25Z", 49 * 60),
        "t6": ("2022-06-04T02:25Z", 54 * 60),
    },
    G3.race_id: {
        "open": ("2022-06-04T05:13Z", 0),
        **_ages(
            "2022-06-04T05:13Z", {"t30": 120, "t25": 420, "t20": 720, "t15": 1020, "t10": 1320}
        ),
        **_ages("2022-06-04T05:39Z", {"t5": 60, "t4": 120, "t3": 180, "t2": 240, "t1": 300}),
        "t11": ("2022-06-04T05:13Z", 21 * 60),
        "t6": ("2022-06-04T05:39Z", 0),
    },
    G5.race_id: {},
}
# post_close_min 0 puts each post - 1 capture on the board at t1 (and G5's at open)
GRID_AT_0 = {
    (G1.race_id, "t1"): ("2022-06-04T01:04Z", 0),
    (G2.race_id, "t1"): ("2022-06-04T03:24Z", 0),
    (G5.race_id, "t1"): ("2022-06-04T06:19Z", 0),
    (G5.race_id, "open"): ("2022-06-04T06:19Z", 0),
}


def win_odds(board: Board, horse_no: int, i: int) -> float:
    return round(1.5 + 2.0 * horse_no + 0.1 * i + 0.01 * board.race_no, 2)


def place_odds(board: Board, horse_no: int, i: int) -> tuple[float, float]:
    lo = round(1.0 + 0.3 * horse_no + 0.01 * i, 2)
    return lo, round(lo + 0.4 + 0.1 * horse_no, 2)


def pool_total(board: Board, pool: str, i: int) -> float:
    base = {"WIN": 1_000_000, "PLACE": 400_000, "QUINELLA": 2_500_000, "BRACKET_QUINELLA": 300_000}
    return float(base[pool] + 10_000 * i + 100 * board.race_no)


def board_rows(
    board: Board, mark: str = "SCR", mark_pools: tuple[str, ...] = ("WIN", "PLACE")
) -> list[dict]:
    """Every day-file row of `board`'s captures, in `logger.compact.SCHEMA`'s columns. A scratched
    runner's rows in `mark_pools` carry `mark` as status_raw with null odds (our logger writes
    'SCR', JRA-VAN history '****' or '----'); its rows in the other pools stay priced."""
    post = board.post_utc
    venue = fs.venue_of(board.race_id)
    horses = range(1, len(board.horses) + 1)
    rows = []
    for i, text in enumerate(board.stamps):
        stamp = fs.utc(text)
        base = {
            "race_id": board.race_id,
            "venue": venue,
            "race_no": board.race_no,
            "snapshot_utc": stamp,
            "fetched_utc": None,
            "post_utc": post,
            "minutes_to_post": (post - stamp).total_seconds() / 60,
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
            "dividend": None,
            "is_refund": None,
            "is_final_capture": False,
        }
        for h in horses:
            scr = board.scratched(h, text)
            lo, hi = place_odds(board, h, i)
            if (h, text) not in board.no_win_row:
                rows.append(
                    base
                    | {"pool": "WIN", "combination": str(h)}
                    | (
                        {"odds": None, "status_raw": mark}
                        if scr and "WIN" in mark_pools
                        else {"odds": win_odds(board, h, i)}
                    )
                )
            rows.append(
                base
                | {"pool": "PLACE", "combination": str(h)}
                | (
                    {"odds": None, "status_raw": mark}
                    if scr and "PLACE" in mark_pools
                    else {"odds": lo, "odds_hi": hi}
                )
            )
        for a in horses:
            for b in horses:
                if a < b:
                    odds = round(4.0 + a + 2 * b + 0.1 * i, 1)
                    rows.append(
                        base | {"pool": "QUINELLA", "combination": f"{a},{b}", "odds": odds}
                    )
        rows.append(
            base | {"pool": "BRACKET_QUINELLA", "combination": "1,2", "odds": round(6 + 0.1 * i, 1)}
        )
        for pool in POOLS:
            if (pool, text) in board.no_pool_row:
                continue
            rows.append(
                base
                | {"pool": pool, "combination": POOL_TOTAL, "odds": None}
                | {"investment": pool_total(board, pool, i)}
            )
    return rows


def day_rows(mark: str = "SCR", mark_pools: tuple[str, ...] = ("WIN", "PLACE")) -> list[dict]:
    rows = [r for b in BOARDS for r in board_rows(b, mark, mark_pools)]
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return rows


def write_day(data: Path, rows: list[dict] | None = None, day: date = date(2025, 3, 1)) -> None:
    path = data / "processed" / "jravan" / "odds_timeseries" / f"{day.isoformat()}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(day_rows() if rows is None else rows, schema=SCHEMA)
    pq.write_table(table, path)


def grid_rows() -> list[dict]:
    rows = [r for b in GRID_BOARDS for r in board_rows(b)]
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return rows


def write_lag(data: Path, lag: BoardLag) -> None:
    path = data / "reports" / "jravan-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")


def store_of() -> tuple[list[Race], list[Runner]]:
    boards = (*BOARDS, *GRID_BOARDS)
    races = [Race(b.race_id, b.post) for b in boards] + [R12, M08, G4]
    runners = [Runner(b.race_id, h, n) for b in boards for n, h in enumerate(b.horses, start=1)]
    runners += [R11_EXTRA, *R12_RUNNERS, *M08_RUNNERS, *G4_RUNNERS]
    return races, runners


@pytest.fixture(autouse=True)
def legacy_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1258: this module pins rule 1, the frozen block: `board.block(cp, rule=1)` for every
    checkpoint stands in the registry's place."""
    monkeypatch.setattr(board_block, "BLOCKS", tuple(board_block.block(cp, rule=1) for cp in CPS))


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    monkeypatch.setattr(
        captures_block, "is_holdout_day", holdout_module.is_holdout_day, raising=False
    )
    fs.write_store(root, *store_of())
    write_day(root)
    write_day(root, grid_rows(), GRID_DAY)
    write_lag(root, LAG_3)
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(
    data: Path, lag: BoardLag, cps: tuple[str, ...] = CPS, year: int = YEAR
) -> dict[str, dict[tuple, dict]]:
    """Build captures and the board blocks of `cps` for `year` under `lag`; block -> (race_id,
    horse_id) -> its row (times as aware UTC datetimes)."""
    write_lag(data, lag)
    names = [f"board_{cp}" for cp in cps]
    for name in names:
        block_of(name)
    build_year(year, blocks=["captures", *names])
    races, runners = store_of()
    keys = [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(races, runners, year)]
    out = {}
    for name in names:
        rows = fs.plain_rows(pq.read_table(frame_dir() / block_file(block_of(name), year)))
        assert [(r["race_id"], r["horse_id"]) for r in rows] == keys, name
        out[name] = {(r["race_id"], r["horse_id"]): r for r in rows}
    return out


def missing(value: object) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def col(row: dict, cp: str, suffix: str) -> object:
    return row[f"board_{cp}_{suffix}"]


def horse_no_of(race_id: str, horse_id: str) -> int:
    return BY_RACE[race_id].horses.index(horse_id) + 1


def expected_row(board: Board, horse_no: int, cp: str, lag: BoardLag) -> dict | None:
    """The runner's board_<cp> values from the hand tables and the price formulas; None: no row."""
    stamp = stamps_for(cp, lag)[board.race_id]
    if stamp is None:
        return None
    win_stamp = WIN_STAMPS.get((cp, board.race_id, horse_no), stamp)
    scratched = board.scratched(horse_no, stamp)
    lo, hi = place_odds(board, horse_no, board.index(stamp))
    at = fs.utc(win_stamp)
    out = {
        "stamp_utc": at,
        "age_s": (checkpoint_time(board.day, board.post_utc, cp, at) - at).total_seconds(),
        "win_odds": None if scratched else win_odds(board, horse_no, board.index(win_stamp)),
        "place_lo": None if scratched else lo,
        "place_hi": None if scratched else hi,
        "scratched": scratched,
        "avail_utc": fs.utc(stamp) + timedelta(seconds=lag.lag_s),
    }
    for pool, column in POOL_COLUMNS.items():
        at = TOTAL_STAMPS.get((cp, board.race_id, pool), stamp)
        out[column] = pool_total(board, pool, board.index(at))
    return out


def check_row(row: dict, want: dict | None, cp: str, label: object) -> None:
    flag = row[f"has_board_{cp}"]
    if want is None:
        assert flag == 0, label
        for suffix in SUFFIXES:
            assert missing(col(row, cp, suffix)), (label, suffix, col(row, cp, suffix))
        return
    assert flag == 1, label
    assert col(row, cp, "stamp_utc") == want["stamp_utc"], label
    assert col(row, cp, "avail_utc") == want["avail_utc"], label
    assert col(row, cp, "age_s") == pytest.approx(want["age_s"], abs=1e-6), label
    assert bool(col(row, cp, "scratched")) is want["scratched"], label
    for suffix in ("win_odds", "place_lo", "place_hi"):
        got = col(row, cp, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert got == pytest.approx(want[suffix], rel=1e-6), (label, suffix, got)
    for column in POOL_COLUMNS.values():
        assert col(row, cp, column) == pytest.approx(want[column]), (label, column)


def check_cp(rows: dict[str, dict[tuple, dict]], cp: str, lag: BoardLag) -> None:
    block = rows[f"board_{cp}"]
    for (race_id, horse_id), row in block.items():
        label = (cp, lag, race_id, horse_id)
        if (race_id, horse_id) in UNBOARDED:
            check_row(row, None, cp, label)
            continue
        board = BY_RACE[race_id]
        check_row(row, expected_row(board, horse_no_of(race_id, horse_id), cp, lag), cp, label)


# ---------------------------------------------------------------------------------------------
# DoD: t11 and t6 equal history_checkpoint (#792)
# ---------------------------------------------------------------------------------------------


def test_t11_and_t6_values_equal_history_checkpoint(data: Path) -> None:
    same_rows = day_rows()
    lags = (
        LAG_3,
        LAG_8,
        BoardLag(lag_s=240, post_close_min=8),
        BoardLag(lag_s=0, post_close_min=0),
    )
    for lag in lags:
        rows = built(data, lag, LEGACY)
        for k in (11, 6):
            cp = f"t{k}"
            check_cp(rows, cp, lag)  # the hand-worked stamps and values
            for board in BOARDS:
                want = history_checkpoint(
                    same_rows, board.race_id, post_utc=board.post_utc, k=k, lag=lag
                )
                assert want is not None, (board.race_id, k, lag)
                for n, horse_id in enumerate(board.horses, start=1):
                    row = rows[f"board_{cp}"][(board.race_id, horse_id)]
                    label = (cp, lag, board.race_id, n)
                    assert row[f"has_board_{cp}"] == 1, label
                    assert bool(col(row, cp, "scratched")) is (n in want.scratched), label
                    if n in want.win:
                        assert col(row, cp, "win_odds") == pytest.approx(want.win[n], rel=1e-6)
                    else:
                        assert missing(col(row, cp, "win_odds")), label
                    if n in want.place:
                        lo, hi = want.place[n]
                        assert col(row, cp, "place_lo") == pytest.approx(lo, rel=1e-6), label
                        assert col(row, cp, "place_hi") == pytest.approx(hi, rel=1e-6), label
                    else:
                        assert missing(col(row, cp, "place_lo")), label
                    for pool, column in POOL_COLUMNS.items():
                        total = want.totals.get(pool)
                        got = col(row, cp, column)
                        if total is None:
                            assert missing(got), (label, column)
                        else:
                            assert got == pytest.approx(total), (label, column)
    # by hand: NAK:09's t11 and t6 are its post - 90 capture, no capture the panel keeps; its age
    # at t11 is (post - 11) - stamp = 79 min, at t6 84 min (#1199: no longer post - stamp)
    rows = built(data, LAG_3, LEGACY)
    for cp, age in (("t11", 79 * 60), ("t6", 84 * 60)):
        for horse_id in R09.horses:
            row = rows[f"board_{cp}"][(R09.race_id, horse_id)]
            assert col(row, cp, "stamp_utc") == fs.utc("2025-03-01T02:30Z")
            assert col(row, cp, "age_s") == pytest.approx(age)


# ---------------------------------------------------------------------------------------------
# DoD: the other checkpoints follow the same rule
# ---------------------------------------------------------------------------------------------


def test_every_t_checkpoint_takes_the_latest_capture_stamped_at_or_before_post_minus_k(
    data: Path,
) -> None:
    rows = built(data, LAG_8, T_CPS)
    for cp in T_CPS:
        check_cp(rows, cp, LAG_8)
    rows = built(data, LAG_3)
    for cp in T_CPS:
        check_cp(rows, cp, LAG_3)
    # TOK:11 at t15: the 06:20Z board too, its BRACKET_QUINELLA total the 06:12Z one; at t25 the
    # 06:12Z board (post - 28), horse 3 scratched on it
    row = rows["board_t15"][(R11.race_id, R11.horses[0])]
    assert col(row, "t15", "stamp_utc") == fs.utc("2025-03-01T06:20Z")
    assert col(row, "t15", "bracket_pool_yen") == pytest.approx(
        pool_total(R11, "BRACKET_QUINELLA", R11.index("2025-03-01T06:12Z"))
    )
    row = rows["board_t25"][(R11.race_id, R11.horses[2])]
    assert col(row, "t25", "stamp_utc") == fs.utc("2025-03-01T06:12Z")
    assert bool(col(row, "t25", "scratched")) is True
    # NAK:03 opens at post - 25: no board at t30 (cutoff post - 30), one at t25 (post - 25 itself)
    for horse_id in R03.horses:
        assert rows["board_t30"][(R03.race_id, horse_id)]["has_board_t30"] == 0
        assert rows["board_t25"][(R03.race_id, horse_id)]["has_board_t25"] == 1
    # TOK:11 at t20: the 06:20Z board, its BRACKET_QUINELLA total the 06:12Z one
    row = rows["board_t20"][(R11.race_id, R11.horses[0])]
    assert col(row, "t20", "bracket_pool_yen") == pytest.approx(
        pool_total(R11, "BRACKET_QUINELLA", R11.index("2025-03-01T06:12Z"))
    )
    assert col(row, "t20", "quinella_pool_yen") == pytest.approx(
        pool_total(R11, "QUINELLA", R11.index("2025-03-01T06:20Z"))
    )
    # NAK:09 at t60: the post - 90 capture (the latest at or before post - 60), not the morning
    row = rows["board_t60"][(R09.race_id, R09.horses[1])]
    assert col(row, "t60", "stamp_utc") == fs.utc("2025-03-01T02:30Z")
    assert col(row, "t60", "win_odds") == pytest.approx(win_odds(R09, 2, 1), rel=1e-6)
    # each of #900's seven checkpoints gives a different board for TOK:11
    stamps = {
        cp: col(rows[f"board_{cp}"][(R11.race_id, R11.horses[0])], cp, "stamp_utc") for cp in SEVEN
    }
    assert len(set(stamps.values())) == len(SEVEN), stamps


def test_open_is_the_first_board_eve_the_last_before_midnight_morning_the_board_at_nine(
    data: Path,
) -> None:
    for lag in (LAG_3, LAG_8, BoardLag(lag_s=0, post_close_min=0)):
        rows = built(data, lag, ("open", "eve", "morning"))
        for cp in ("open", "eve", "morning"):
            check_cp(rows, cp, lag)
    rows = built(data, LAG_3, ("open", "eve", "morning"))
    # TOK:11's eve is 12:30Z (not 10:00Z, nor 15:00Z = 00:00 JST), 2 h 30 min old at 00:00 JST
    row = rows["board_eve"][(R11.race_id, R11.horses[1])]
    assert col(row, "eve", "stamp_utc") == fs.utc("2025-02-28T12:30Z")
    assert col(row, "eve", "age_s") == pytest.approx(2 * 3600 + 30 * 60)
    assert col(row, "eve", "win_pool_yen") == pytest.approx(pool_total(R11, "WIN", 1))
    # its morning is 22:30Z (07:30 JST), the latest at or before 09:00 JST: not 22:00Z, the
    # first at or after 07:00 JST; 90 min old at 09:00 JST
    row = rows["board_morning"][(R11.race_id, R11.horses[1])]
    assert col(row, "morning", "stamp_utc") == fs.utc("2025-02-28T22:30Z")
    assert col(row, "morning", "age_s") == pytest.approx(90 * 60)
    assert col(row, "morning", "place_pool_yen") == pytest.approx(pool_total(R11, "PLACE", 5))
    # TOK:01's morning is 23:30Z (08:30 JST), never the 09:04 JST capture
    row = rows["board_morning"][(R01.race_id, R01.horses[0])]
    assert col(row, "morning", "stamp_utc") == fs.utc("2025-02-28T23:30Z")
    assert col(row, "morning", "age_s") == pytest.approx(30 * 60)
    # NAK:03 has no row by 09:00 JST (it opens at 10:25 JST): no morning board; its open board
    # is that first capture, age 0
    for horse_id in R03.horses:
        row = rows["board_morning"][(R03.race_id, horse_id)]
        assert row["has_board_morning"] == 0
        assert all(missing(col(row, "morning", s)) for s in SUFFIXES)
        row = rows["board_open"][(R03.race_id, horse_id)]
        assert row["has_board_open"] == 1
        assert col(row, "open", "stamp_utc") == fs.utc("2025-03-01T01:25Z")
        assert col(row, "open", "age_s") == pytest.approx(0)
    # TOK:11 opens on its 10:00Z capture
    row = rows["board_open"][(R11.race_id, R11.horses[3])]
    assert col(row, "open", "stamp_utc") == fs.utc("2025-02-28T10:00Z")
    assert col(row, "open", "win_odds") == pytest.approx(win_odds(R11, 4, 0), rel=1e-6)


# ---------------------------------------------------------------------------------------------
# DoD: each checkpoint carries its time, its age and the pool totals
# ---------------------------------------------------------------------------------------------


def test_age_is_the_checkpoint_time_minus_the_stamp_and_avail_the_latest_row_used(
    data: Path,
) -> None:
    for lag in (LAG_3, BoardLag(lag_s=137, post_close_min=5)):
        rows = built(data, lag)
        # post 06:40Z: at t11 (06:29Z) the 06:29Z board is 0 s old; avail is stamp + lag_s
        for horse_id in R11.horses:
            row = rows["board_t11"][(R11.race_id, horse_id)]
            assert col(row, "t11", "stamp_utc") == fs.utc("2025-03-01T06:29Z")
            assert col(row, "t11", "age_s") == pytest.approx(0)
            assert col(row, "t11", "avail_utc") == fs.utc("2025-03-01T06:29Z") + timedelta(
                seconds=lag.lag_s
            )
            # at t10 (06:30Z) the same board is a minute old
            row = rows["board_t10"][(R11.race_id, horse_id)]
            assert col(row, "t10", "stamp_utc") == fs.utc("2025-03-01T06:29Z")
            assert col(row, "t10", "age_s") == pytest.approx(60)
        # TOK:01's horse 2 at t11 (00:54Z): its WIN row is the 00:46Z one (8 min old), yet the
        # race's board is in hand only once its 00:53Z rows are
        row = rows["board_t11"][(R01.race_id, R01.horses[1])]
        assert col(row, "t11", "stamp_utc") == fs.utc("2025-03-01T00:46Z")
        assert col(row, "t11", "age_s") == pytest.approx(8 * 60)
        assert col(row, "t11", "win_odds") == pytest.approx(
            win_odds(R01, 2, R01.index("2025-03-01T00:46Z")), rel=1e-6
        )
        assert col(row, "t11", "avail_utc") == fs.utc("2025-03-01T00:53Z") + timedelta(
            seconds=lag.lag_s
        )
        other = rows["board_t11"][(R01.race_id, R01.horses[0])]
        assert col(other, "t11", "stamp_utc") == fs.utc("2025-03-01T00:53Z")
        assert col(other, "t11", "age_s") == pytest.approx(60)
        # at t1 the board is post - max(1, post_close_min), its age counted from post - 1
        row = rows["board_t1"][(R05.race_id, R05.horses[0])]
        stamp = "2025-03-01T02:56Z" if lag.post_close_min <= 4 else "2025-03-01T02:54Z"
        assert col(row, "t1", "stamp_utc") == fs.utc(stamp)
        want = (fs.utc("2025-03-01T02:59Z") - fs.utc(stamp)).total_seconds()
        assert col(row, "t1", "age_s") == pytest.approx(want)
        # every runner with a row: age is the checkpoint time - its stamp, avail never before
        # its stamp + lag_s
        for name, block in rows.items():
            cp = name.removeprefix("board_")
            for (race_id, _), row in block.items():
                if row[f"has_board_{cp}"] != 1:
                    continue
                board = BY_RACE[race_id]
                stamp = col(row, cp, "stamp_utc")
                at = checkpoint_time(board.day, board.post_utc, cp, stamp)
                assert at >= stamp, (cp, race_id)  # never a row stamped after the checkpoint
                assert col(row, cp, "age_s") == pytest.approx((at - stamp).total_seconds())
                assert col(row, cp, "avail_utc") >= stamp + timedelta(seconds=lag.lag_s)


def test_a_runner_scratched_at_the_checkpoint_has_no_price_and_scratched_true(data: Path) -> None:
    rows = built(data, LAG_3, SEVEN)
    # TOK:11's horse 3 is scratched from 06:12Z: at t20, t11 and t6, not before
    horse = R11.horses[2]
    for cp in SEVEN:
        row = rows[f"board_{cp}"][(R11.race_id, horse)]
        assert row[f"has_board_{cp}"] == 1, cp
        if cp in ("t20", "t11", "t6"):
            assert bool(col(row, cp, "scratched")) is True, cp
            for suffix in ("win_odds", "place_lo", "place_hi"):
                assert missing(col(row, cp, suffix)), (cp, suffix)
            # the scratch row still carries its time and the race's pools
            assert col(row, cp, "stamp_utc") == fs.utc(STAMPS[cp][R11.race_id]), cp
            assert not missing(col(row, cp, "win_pool_yen")), cp
        else:
            assert bool(col(row, cp, "scratched")) is False, cp
            i = R11.index(STAMPS[cp][R11.race_id])
            assert col(row, cp, "win_odds") == pytest.approx(win_odds(R11, 3, i), rel=1e-6), cp
        # the other runners of the race stay priced and unscratched
        for other in (R11.horses[0], R11.horses[1], R11.horses[3]):
            mate = rows[f"board_{cp}"][(R11.race_id, other)]
            assert bool(col(mate, cp, "scratched")) is False, (cp, other)
            assert not missing(col(mate, cp, "win_odds")), (cp, other)


# JRA-VAN history marks a scratch '****' (cancelled after sale) or '----' (cancelled before sale),
# padded to the field width in the raw record; '0000' is no votes, not a scratch (#1038)
SCRATCH_MARKS = [
    ("****", ("WIN", "PLACE")),
    ("----", ("WIN", "PLACE")),
    (" ****", ("WIN", "PLACE")),
    ("---- ", ("WIN", "PLACE")),
    ("****", ("WIN",)),
    ("----", ("WIN",)),
    (" ----  ", ("WIN",)),
    ("****", ("PLACE",)),
    ("----", ("PLACE",)),
    ("  ****", ("PLACE",)),
    ("SCR", ("WIN",)),  # our logger's text: still a scratch
    ("SCR", ("PLACE",)),
]


@pytest.mark.parametrize(("mark", "pools"), SCRATCH_MARKS)
def test_a_jravan_scratch_mark_in_win_or_place_sets_scratched(
    data: Path, mark: str, pools: tuple[str, ...]
) -> None:
    write_day(data, day_rows(mark, pools))
    rows = built(data, LAG_3, SEVEN)
    horse = R11.horses[2]  # scratched from 06:12Z: on the boards at t20, t11 and t6
    for cp in SEVEN:
        stamp = STAMPS[cp][R11.race_id]
        assert stamp is not None, cp
        want = R11.scratched(3, stamp)
        row = rows[f"board_{cp}"][(R11.race_id, horse)]
        label = (cp, mark, pools)
        assert bool(col(row, cp, "scratched")) is want, label
        # a scratched runner is unpriced in every pool, even where its own row still has a price
        if want:
            for suffix in ("win_odds", "place_lo", "place_hi"):
                assert missing(col(row, cp, suffix)), (*label, suffix)
        else:
            assert col(row, cp, "win_odds") == pytest.approx(
                win_odds(R11, 3, R11.index(stamp)), rel=1e-6
            ), label
        for other in (R11.horses[0], R11.horses[1], R11.horses[3]):
            mate = rows[f"board_{cp}"][(R11.race_id, other)]
            assert bool(col(mate, cp, "scratched")) is False, (*label, other)
            assert not missing(col(mate, cp, "win_odds")), (*label, other)
    # the other races have no scratch
    for cp in SEVEN:
        for board in (R01, R05):
            for h in board.horses:
                row = rows[f"board_{cp}"][(board.race_id, h)]
                assert bool(col(row, cp, "scratched")) is False, (cp, board.race_id, mark)


@pytest.mark.parametrize("pools", [("WIN",), ("PLACE",), ("WIN", "PLACE")])
def test_a_no_votes_row_is_not_a_scratch(data: Path, pools: tuple[str, ...]) -> None:
    write_day(data, day_rows("0000", pools))
    rows = built(data, LAG_3, SEVEN)
    horse = R11.horses[2]
    for cp in SEVEN:
        row = rows[f"board_{cp}"][(R11.race_id, horse)]
        assert row[f"has_board_{cp}"] == 1, cp
        assert bool(col(row, cp, "scratched")) is False, (cp, pools)


def test_no_capture_before_the_checkpoint_gives_has_zero_and_nulls(data: Path) -> None:
    rows = built(data, LAG_3)
    for cp in CPS:
        check_cp(rows, cp, LAG_3)
    # by hand: NAK:03 opens at post - 25 (10:25 JST), so no eve, morning, t60, t35 or t30 board,
    # but an open, t25, t20 and t1 one
    for horse_id in R03.horses:
        for cp, flag in (
            ("eve", 0),
            ("morning", 0),
            ("t60", 0),
            ("t35", 0),
            ("t30", 0),
            ("open", 1),
            ("t25", 1),
            ("t20", 1),
            ("t11", 1),
            ("t1", 1),
        ):
            assert rows[f"board_{cp}"][(R03.race_id, horse_id)][f"has_board_{cp}"] == flag, cp
    # no eve capture for NAK:05 and NAK:09
    for board in (R05, R09):
        for horse_id in board.horses:
            row = rows["board_eve"][(board.race_id, horse_id)]
            assert row["has_board_eve"] == 0
            assert missing(col(row, "eve", "stamp_utc")) and missing(col(row, "eve", "age_s"))
    # a runner on no capture, a race with no rows and a day with no file: 0 at every checkpoint
    for key in UNBOARDED:
        for cp in CPS:
            row = rows[f"board_{cp}"][key]
            assert row[f"has_board_{cp}"] == 0, (cp, key)
            assert all(missing(col(row, cp, s)) for s in SUFFIXES), (cp, key)


# ---------------------------------------------------------------------------------------------
# DoD (#1199): a board per grid checkpoint, the as-of board with its age, never sparse by
# construction and never invented
# ---------------------------------------------------------------------------------------------


def grid_want(race_id: str, cp: str, lag: BoardLag) -> tuple[str, int] | None:
    """(stamp, age_s) of the race's board at `cp` from the hand tables; None: no board."""
    want = GRID_TABLE.get(race_id, {}).get(cp)
    if lag.post_close_min == 0:
        want = GRID_AT_0.get((race_id, cp), want)
    return want


def test_every_grid_board_holds_the_as_of_board_with_its_age_at_the_checkpoint(
    data: Path,
) -> None:
    for lag in (LAG_G2, LAG_G0):
        rows = built(data, lag, CPS, GRID_YEAR)
        for cp in CPS:
            for (race_id, horse_id), row in rows[f"board_{cp}"].items():
                label = (cp, lag, race_id, horse_id)
                want = grid_want(race_id, cp, lag)
                if want is None:  # no board before the checkpoint, G4 (no rows) included
                    check_row(row, None, cp, label)
                    continue
                board = GRID_BY_RACE[race_id]
                stamp, age = want
                h, i = board.horses.index(horse_id) + 1, board.index(stamp)
                lo, hi = place_odds(board, h, i)
                expected = {
                    "stamp_utc": fs.utc(stamp),
                    "age_s": age,
                    "win_odds": win_odds(board, h, i),
                    "place_lo": lo,
                    "place_hi": hi,
                    "scratched": False,
                    "avail_utc": fs.utc(stamp) + timedelta(seconds=lag.lag_s),
                    **{c: pool_total(board, p, i) for p, c in POOL_COLUMNS.items()},
                }
                check_row(row, expected, cp, label)
        if lag != LAG_G2:
            continue
        # by hand under post_close_min 2: G1's t5 to t1 hold its T-6 board (00:59Z), 1 to 5 min
        # old; the post - 1 capture (01:04Z) is post-close and never on a board
        for cp, age in (("t5", 60), ("t4", 120), ("t3", 180), ("t2", 240), ("t1", 300)):
            row = rows[f"board_{cp}"][(G1.race_id, G1.horses[0])]
            assert col(row, cp, "stamp_utc") == fs.utc("2022-06-04T00:59Z"), cp
            assert col(row, cp, "age_s") == pytest.approx(age), cp
        # G2 has no race-day capture by 09:00 JST: its morning is the eve's rows, 9 h 1 min old
        row = rows["board_morning"][(G2.race_id, G2.horses[1])]
        assert col(row, "morning", "stamp_utc") == fs.utc("2022-06-03T14:59Z")
        assert col(row, "morning", "age_s") == pytest.approx(9 * 3600 + 60)
        # G3 opens at post - 32: missing at t35, present at t30 (2 min old)
        for horse_id in G3.horses:
            assert rows["board_t35"][(G3.race_id, horse_id)]["has_board_t35"] == 0
            row = rows["board_t30"][(G3.race_id, horse_id)]
            assert row["has_board_t30"] == 1
            assert col(row, "t30", "age_s") == pytest.approx(120)
        # G4 (no rows) and G5 (only a post-close capture) have no board anywhere
        for board_id, horses in (
            (G4.race_id, [r.horse_id for r in G4_RUNNERS]),
            (G5.race_id, list(G5.horses)),
        ):
            for horse_id in horses:
                for cp in CPS:
                    assert rows[f"board_{cp}"][(board_id, horse_id)][f"has_board_{cp}"] == 0


# ---------------------------------------------------------------------------------------------
# The dictionary
# ---------------------------------------------------------------------------------------------


def arrow_name(kind: pa.DataType) -> str:
    """A written arrow type in the declared spelling (`Column.dtype`)."""
    if pa.types.is_date32(kind):
        return "date32"
    if pa.types.is_timestamp(kind):
        return f"timestamp[{kind.unit}, {kind.tz}]" if kind.tz else f"timestamp[{kind.unit}]"
    return str(kind)


def declared_name(dtype: str) -> str:
    """A declared dtype in the same spelling (aliases folded; a timestamp's tz kept verbatim)."""
    text = dtype.strip()
    if text.lower().startswith("timestamp[") and text.endswith("]") and "," in text:
        unit, tz = text[len("timestamp[") : -1].split(",", 1)
        return f"timestamp[{unit.strip().lower()}, {tz.strip()}]"
    text = text.lower()
    for alias, name in (
        ("large_string", "string"),
        ("double", "float64"),
        ("float32", "float"),
        ("boolean", "bool"),
        ("date32[day]", "date32"),
    ):
        text = text.replace(alias, name)
    return text


def test_describe_covers_every_built_column(data: Path) -> None:
    rows = built(data, LAG_3)
    rule = block_rule("odds_timeseries")
    assert rule == "avail"
    seen: set[str] = set()
    for cp in CPS:
        name = f"board_{cp}"
        block = block_of(name)
        assert (block.panel, block.rule) == ("runners", rule), name
        assert block.first_year <= FRAME_START.year, name
        declared = block.columns()
        schema = pq.read_schema(frame_dir() / block_file(block, YEAR))
        # the dictionary is exactly the file: same columns, same order, the dtype written
        first = next(iter(rows[name].values()))
        assert [c.name for c in declared] == schema.names == list(first), name
        assert [c.name for c in declared][:2] == list(KEYS), name
        assert set(schema.names) == {
            *KEYS,
            *(f"{name}_{s}" for s in SUFFIXES),
            f"has_{name}",
        }, name
        for column in declared:
            got = arrow_name(schema.field(column.name).type)
            assert declared_name(column.dtype) == declared_name(got), (column.name, column.dtype)
            assert column.source.strip() and column.rule.strip(), column.name
            if column.name in KEYS:
                assert column.kind == "key", column.name
                continue
            assert column.name not in seen, column.name
            seen.add(column.name)
            if column.name == f"has_{name}":
                assert column.kind == "has", column.name
                assert pa.types.is_int8(schema.field(column.name).type)
            elif column.name == f"{name}_avail_utc":
                assert column.kind == "avail", column.name
            else:
                assert column.kind == "feature", column.name
                assert "odds_timeseries" in column.source or "captures" in column.source, (
                    column.name,
                    column.source,
                )
        for suffix in ("stamp_utc", "avail_utc"):
            kind = schema.field(f"{name}_{suffix}").type
            assert kind == pa.timestamp("us", tz="UTC"), (name, suffix, kind)
        for suffix in ("age_s", "win_odds", "place_lo", "place_hi", *POOL_COLUMNS.values()):
            kind = schema.field(f"{name}_{suffix}").type
            assert pa.types.is_floating(kind) or pa.types.is_integer(kind), (name, suffix, kind)
        assert pa.types.is_boolean(schema.field(f"{name}_scratched").type), name
