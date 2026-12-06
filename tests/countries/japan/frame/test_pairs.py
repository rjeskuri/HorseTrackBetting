"""Ticket #901: the Quinella and bracket pair panel `pairs_board` and the per-horse summaries
`pairs_<cp>` (docs/specs/frame.md; docs/specs/board-at-t.md, "Quinella and bracket (#795)").

Contract pinned here (the coder follows it):

- `frame/blocks/pairs.py` declares, in `blocks.registry()`:
  - `pairs_board`: panel 'pairs', rule 'avail', key ('race_id', 'pool', 'pair', 'checkpoint'),
    first_year 2003 (every year is built). `build_year(year, blocks=['pairs_board'])` writes
    `<frame_dir>/pairs/pairs_board/<YYYY>.parquet`: one row per QUINELLA and BRACKET_QUINELLA
    pair of each spine race at each history checkpoint (`frame.checkpoints.CHECKPOINTS`, eve to
    t6) where the race has that board, the rows chosen by `checkpoints.checkpoint_rows` from
    `<data dir>/processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet` under the lag of
    `board.snapshot.load_board_lag()`.
    - `pair` is 'a,b' with a < b for QUINELLA and 'x,y' with x <= y for BRACKET_QUINELLA, '1,1' a
      same-bracket pair.
    - `stamp_utc` (the row's snapshot_utc), `avail_utc` (stamp + lag_s), `age_s`, `odds` (null
      when the QUINELLA pair names a runner scratched on that board: its WIN or PLACE row has no
      odds and a status_raw of 'SCR' (the JRA page text) or, in the JRA-VAN day files, '****'
      (cancelled after sale) or '----' (cancelled before sale), untrimmed text compared stripped;
      '0000' (no votes) is not a scratch; bracket pairs keep their odds) and `pool_yen` (that
      pool's `__pool__` investment at that capture).
    - Ruling (reversible, this test-author's): at a t<k> checkpoint `age_s` is
      ((post - k min) - stamp_utc) in seconds; at eve and morning it is not pinned (#1199 pins
      it, below).
    - The labels `y_final_odds` (jravan final_odds.odds), `y_final_votes` (pool_votes.votes),
      `y_dividend` (dividends.dividend, null on a refund row or where the pair paid nothing) and
      `y_refund` (true on a refund row, false on a paid row; null or false without a row), by
      (race_id, pool, combination), the same on every checkpoint row of the pair.
  - `pairs_<cp>` for each checkpoint: panel 'runners', rule 'avail', the spine's rows, with
    `qn_<cp>_share`, `qn_<cp>_rank`, `qn_<cp>_min_odds`, `bq_<cp>_share`, `bq_<cp>_rank`,
    `pairs_<cp>_avail_utc` and `has_pairs_<cp>`, each a raw transform of the race's board at cp:
    - qn share of h: sum of 1/odds over the priced QN pairs containing h over the sum of 1/odds of
      all priced QN pairs (the shares sum to 2 over a race); rank 1 for the largest share, ties
      taking the lowest rank, over the race's unscratched runners; min_odds the shortest priced
      pair containing h;
    - bq share: the same over the bracket pairs containing h's bracket (`runners.bracket`), a
      same-bracket pair counted once; Ruling (reversible): bq rank is over the race's unscratched
      runners, so two horses of one bracket tie;
    - a runner scratched on that board: every value null (its has flag not pinned); a race
      without that board: values and avail null, has 0; otherwise has 1 and the avail is the
      board's stamp + lag_s.
- No holdout day's day file is opened (`is_holdout_day` on the file name's date), even when the
  spine handed to a block names that day (D14).
- `frame.load.load_pairs` reads `pairs_board` by pool and checkpoint.

All data is synthetic and under tmp_path (HORSETRACK_DATA_DIR points there); the lag values are
made up (D21); the holdout days are a stand-in for `is_holdout_day`.

Ticket #1199 (one checkpoint grid) amends the contract above:

- `pairs.PAIR_CHECKPOINTS` names the pair panel's checkpoints and the `pairs_<cp>` blocks, in
  `frame.checkpoints.CHECKPOINTS` order: either every name of CHECKPOINTS (the grid 'open', 'eve',
  'morning', 't60' ... 't10' every 5 minutes, 't5' to 't1', and the legacy 't11', 't6') or the
  measured subset ('open', 'eve', 'morning', 't60', 't30', 't20', 't15', 't10', 't5', 't3', 't1')
  plus the legacy names. The tests accept either. `pairs_board` holds a row per pair at each of
  them where the race has that board, and nothing at any other checkpoint.
- Each checkpoint's board is `checkpoint_rows`' (#1199): 'open' the race's first board, 'morning'
  the as-of board at 09:00 JST of the race date (no longer the first capture at or after 07:00).
- `age_s` is the board's age at its checkpoint at every checkpoint (it was null at eve and
  morning): (checkpoint time - stamp_utc) in seconds, the checkpoint time post - k min at t<k>,
  00:00 JST of the race date at eve, 09:00 JST at morning, the stamp itself at open (0).

Ticket #1258 versions the selection rule. `pairs.blocks(*, rule)` gives the pair blocks
(`pairs_board` and every `pairs_<cp>`, the same names) under rule 1 or 2; the registry's are rule
2's. Everything above is rule 1, kept for frozen studies; the tests above pin it (the autouse
`legacy_rule` fixture puts `pairs.blocks(rule=1)` in the registry's place). Rule 2:
- The lag is the logger model, `board.snapshot.load_board_lag()` (`reports/logger-board-lag.json`
  when it exists), each pool's `load_board_lag(pool=P)` (its `pools[P]` entry, else the top level).
- At t<k> (decision post - k min, never moved by the lag) each pool's board, QUINELLA,
  BRACKET_QUINELLA, WIN and PLACE alike, is its own latest stamp out by the decision (stamp + that
  pool's lag_s <= post - k) and not post-close, taken whole; 'open' is each pool's first board.
- `pairs_board`: a pair row's `stamp_utc` is its pool's board's, `avail_utc` that stamp + its
  pool's lag_s, `age_s` (post - k) - stamp_utc (0 at open), `pool_yen` its pool's total on that
  board; a QUINELLA pair naming a runner scratched on the race's WIN or PLACE board has null odds.
- `pairs_<cp>`: the shares and ranks of those boards; `pairs_<cp>_avail_utc` the latest
  availability among the race's QUINELLA, BRACKET_QUINELLA, WIN and PLACE boards, so at or before
  post - k.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import captures as captures_block
from horsetrack.countries.japan.frame.blocks import spine as spine_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.load import load_pairs
from horsetrack.countries.japan.jravan.odds import FINAL_ODDS_SCHEMA
from horsetrack.countries.japan.jravan.votes import POOL_VOTES_SCHEMA
from horsetrack.countries.japan.logger.compact import SCHEMA

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.blocks import pairs as pairs_block

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

REGISTERED = pairs_block.BLOCKS  # the registry's pair blocks, as imported (#1258: rule 2's)
QN = "QUINELLA"
BQ = "BRACKET_QUINELLA"
POOL_TOTAL = "__pool__"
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
ALL_CHECKPOINTS = GRID + LEGACY
# the pair grid the ticket allows when every 5-minute pair checkpoint does not fit the Mac
PAIR_SUBSET = (
    "open",
    "eve",
    "morning",
    "t60",
    "t30",
    "t20",
    "t15",
    "t10",
    "t5",
    "t3",
    "t1",
    "t11",
    "t6",
)
MINUTES = {cp: int(cp[1:]) for cp in ALL_CHECKPOINTS if cp.startswith("t")}
PAIRS = "pairs_board"
PANEL_KEY = ("race_id", "pool", "pair", "checkpoint")
LABELS = ("y_final_odds", "y_final_votes", "y_dividend", "y_refund")
PANEL_COLUMNS = (*PANEL_KEY, "stamp_utc", "avail_utc", "age_s", "odds", "pool_yen", *LABELS)
SCRATCH_TEXTS = frozenset({"SCR", "****", "----"})  # stripped; '0000' is no votes, not a scratch
LAG_60 = BoardLag(lag_s=60, post_close_min=3)
LAG_137 = BoardLag(lag_s=137, post_close_min=3)


def pair_checkpoints() -> tuple[str, ...]:
    """The pair panel's checkpoints, `pairs.PAIR_CHECKPOINTS`: one of the two the ticket allows."""
    chosen = tuple(pairs_block.PAIR_CHECKPOINTS)
    assert chosen in (ALL_CHECKPOINTS, PAIR_SUBSET), chosen
    return chosen


def summaries() -> tuple[str, ...]:
    return tuple(f"pairs_{cp}" for cp in pair_checkpoints())


def all_blocks() -> list[str]:
    return [PAIRS, *summaries()]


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


def summary_columns(cp: str) -> tuple[str, ...]:
    return (
        f"qn_{cp}_share",
        f"qn_{cp}_rank",
        f"qn_{cp}_min_odds",
        f"bq_{cp}_share",
        f"bq_{cp}_rank",
        f"pairs_{cp}_avail_utc",
        f"has_pairs_{cp}",
    )


def values_of(cp: str) -> tuple[str, ...]:
    return summary_columns(cp)[:5]


# ---------------------------------------------------------------------------------------------
# The synthetic boards: each race's captures, the stamp each checkpoint takes under
# post_close_min 3 (worked out by hand from #899's rule), its brackets and its scratches.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    race_id: str
    post: str  # post_time_local, JST wall clock
    horses: tuple[str, ...]  # horse_ids; horse_no is the position + 1
    brackets: tuple[int, ...]  # runners.bracket of each horse_no
    stamps: tuple[str, ...]  # every capture's snapshot_utc
    checkpoints: dict[str, str]  # checkpoint -> the stamp of its board (absent: no board)
    scratched_from: tuple[tuple[int, str], ...] = ()  # (horse_no, first marked stamp)
    unpriced: tuple[tuple[str, str, str], ...] = ()  # (pool, pair, stamp) with null odds
    overrides: dict[tuple[str, str, str], float] = field(default_factory=dict)
    # the WIN and PLACE status_raw of a marked runner (null odds): 'SCR' (the JRA page text),
    # '****' or '----' (JRA-VAN, cancelled after or before sale) scratch it; '0000' (no votes)
    # does not
    status_text: str = "SCR"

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

    @property
    def nos(self) -> range:
        return range(1, len(self.horses) + 1)

    def index(self, stamp: str) -> int:
        return self.stamps.index(stamp)

    def marked(self, horse_no: int, stamp: str) -> bool:
        """The runner's WIN and PLACE rows carry `status_text` (and no odds) at the stamp."""
        return any(h == horse_no and fs.utc(stamp) >= fs.utc(s) for h, s in self.scratched_from)

    def scratched(self, horse_no: int, stamp: str) -> bool:
        return self.status_text.strip() in SCRATCH_TEXTS and self.marked(horse_no, stamp)

    def qn_pairs(self) -> list[tuple[int, int]]:
        return [(a, b) for a in self.nos for b in self.nos if a < b]

    def bq_pairs(self) -> list[tuple[int, int]]:
        held = Counter(self.brackets)
        return [
            (x, y) for x in sorted(held) for y in sorted(held) if x < y or (x == y and held[x] > 1)
        ]

    def day_odds(self, pool: str, pair: tuple[int, int], stamp: str) -> float | None:
        """The day file's odds of the pair at the stamp (a stale price after a scratch)."""
        text = f"{pair[0]},{pair[1]}"
        if (pool, text, stamp) in self.unpriced:
            return None
        if (pool, text, stamp) in self.overrides:
            return self.overrides[(pool, text, stamp)]
        i, (a, b) = self.index(stamp), pair
        if pool == QN:
            return round(3.0 + 1.5 * a + 2.5 * b + 0.4 * i * (b - a) + 0.01 * self.race_no, 2)
        return round(5.0 + 2 * a + 3 * b + 0.2 * i * a + 0.01 * self.race_no, 2)

    def total(self, pool: str, stamp: str) -> float:
        base = {"WIN": 1_000_000, "PLACE": 400_000, QN: 2_500_000, BQ: 300_000}
        return float(base[pool] + 10_000 * self.index(stamp) + 100 * self.race_no)

    def board_odds(self, pool: str, pair: tuple[int, int], stamp: str) -> float | None:
        """The pair's price on the board: null when a QN pair names a scratched runner."""
        if pool == QN and any(self.scratched(h, stamp) for h in pair):
            return None
        return self.day_odds(pool, pair, stamp)


FAR_TS = ("t60", "t55", "t50", "t45", "t40", "t35")  # every board RA to RC hold at post - 60
LATE_TS = ("t5", "t4", "t3", "t2", "t1")  # post - 6 and later: one board under post_close_min 3

# post 15:40 JST = 06:40Z on 2025-03-01; 00:00 JST is 2025-02-28T15:00Z, 07:00 JST 22:00Z, 09:00
# JST 2025-03-01T00:00Z. Brackets 1,1,2,3,3: the bracket pairs are 1,1 1,2 1,3 2,3 3,3. Horse 2
# is scratched from 06:12Z (t25 to t1, t11 and t6 see it; t30 does not); QN 4,5 is unpriced at
# 06:34Z (t5 to t1 and t6).
RA = Board(
    "jra:2025-03-01:TOK:11",
    "15:40",
    ("2021100111", "2021100112", "2021100113", "2021100114", "2021100115"),
    (1, 1, 2, 3, 3),
    (
        "2025-02-28T10:00Z",  # open: the first board, an earlier eve capture
        "2025-02-28T12:30Z",  # eve: the latest before 00:00 JST
        "2025-02-28T22:00Z",  # 07:00 JST itself: the capture panel's morning kind
        "2025-02-28T23:30Z",  # morning: the latest at or before 09:00 JST
        "2025-03-01T05:40Z",  # post - 60
        "2025-03-01T06:08Z",  # post - 32
        "2025-03-01T06:12Z",  # post - 28: horse 2 scratched from here
        "2025-03-01T06:20Z",  # post - 20
        "2025-03-01T06:29Z",  # post - 11
        "2025-03-01T06:34Z",  # post - 6
        "2025-03-01T06:38Z",  # post - 2: post-close, never used
    ),
    {
        "open": "2025-02-28T10:00Z",
        "eve": "2025-02-28T12:30Z",
        "morning": "2025-02-28T23:30Z",
        **dict.fromkeys(FAR_TS, "2025-03-01T05:40Z"),
        "t30": "2025-03-01T06:08Z",
        "t25": "2025-03-01T06:12Z",
        "t20": "2025-03-01T06:20Z",
        "t15": "2025-03-01T06:20Z",
        "t10": "2025-03-01T06:29Z",
        **dict.fromkeys(LATE_TS, "2025-03-01T06:34Z"),
        "t11": "2025-03-01T06:29Z",
        "t6": "2025-03-01T06:34Z",
    },
    scratched_from=((2, "2025-03-01T06:12Z"),),
    unpriced=((QN, "4,5", "2025-03-01T06:34Z"),),
)
# post 10:05 JST = 01:05Z; three horses, brackets 1,2,2 (pairs 1,2 and 2,2). At t6 the ticket's
# hand case: QN (1,2) 2.0, (1,3) 4.0, (2,3) 4.0; BQ (1,2) 2.5, (2,2) 10.0.
RB_T6 = "2025-03-01T00:58Z"
RB = Board(
    "jra:2025-03-01:TOK:01",
    "10:05",
    ("2021100011", "2021100012", "2021100013"),
    (1, 2, 2),
    (
        "2025-02-28T11:00Z",  # open and eve
        "2025-02-28T22:05Z",  # morning (07:05 JST)
        "2025-03-01T00:05Z",  # post - 60 (09:05 JST: after 09:00, never the morning)
        "2025-03-01T00:33Z",  # post - 32
        "2025-03-01T00:44Z",  # post - 21
        "2025-03-01T00:53Z",  # post - 12
        RB_T6,  # post - 7
        "2025-03-01T01:03Z",  # post - 2
    ),
    {
        "open": "2025-02-28T11:00Z",
        "eve": "2025-02-28T11:00Z",
        "morning": "2025-02-28T22:05Z",
        **dict.fromkeys(FAR_TS, "2025-03-01T00:05Z"),
        "t30": "2025-03-01T00:33Z",
        "t25": "2025-03-01T00:33Z",
        "t20": "2025-03-01T00:44Z",
        "t15": "2025-03-01T00:44Z",
        "t10": "2025-03-01T00:53Z",
        **dict.fromkeys(LATE_TS, RB_T6),
        "t11": "2025-03-01T00:53Z",
        "t6": RB_T6,
    },
    overrides={
        (QN, "1,2", RB_T6): 2.0,
        (QN, "1,3", RB_T6): 4.0,
        (QN, "2,3", RB_T6): 4.0,
        (BQ, "1,2", RB_T6): 2.5,
        (BQ, "2,2", RB_T6): 10.0,
    },
)
# post 12:00 JST = 03:00Z; no capture before 00:00 JST, so no eve board.
RC = Board(
    "jra:2025-03-01:NAK:05",
    "12:00",
    ("2021200051", "2021200052"),
    (1, 2),
    (
        "2025-02-28T23:00Z",  # open and morning
        "2025-03-01T02:00Z",
        "2025-03-01T02:30Z",
        "2025-03-01T02:40Z",
        "2025-03-01T02:49Z",
        "2025-03-01T02:54Z",
        "2025-03-01T02:58Z",  # post - 2
    ),
    {
        "open": "2025-02-28T23:00Z",
        "morning": "2025-02-28T23:00Z",
        **dict.fromkeys(FAR_TS, "2025-03-01T02:00Z"),
        "t30": "2025-03-01T02:30Z",
        "t25": "2025-03-01T02:30Z",
        "t20": "2025-03-01T02:40Z",
        "t15": "2025-03-01T02:40Z",
        "t10": "2025-03-01T02:49Z",
        **dict.fromkeys(LATE_TS, "2025-03-01T02:54Z"),
        "t11": "2025-03-01T02:49Z",
        "t6": "2025-03-01T02:54Z",
    },
)
# 2024: post 14:25 JST = 05:25Z on 2024-12-28; one capture serves t60 to t20, another t15 to t1,
# t11 and t6.
RD = Board(
    "jra:2024-12-28:NAK:09",
    "14:25",
    ("2020100091", "2020100092"),
    (1, 2),
    (
        "2024-12-27T12:00Z",  # open and eve
        "2024-12-27T22:00Z",  # morning
        "2024-12-28T04:25Z",  # post - 60
        "2024-12-28T05:10Z",  # post - 15
        "2024-12-28T05:23Z",  # post - 2
    ),
    {
        "open": "2024-12-27T12:00Z",
        "eve": "2024-12-27T12:00Z",
        "morning": "2024-12-27T22:00Z",
        **dict.fromkeys((*FAR_TS, "t30", "t25", "t20"), "2024-12-28T04:25Z"),
        **dict.fromkeys(("t15", "t10", *LATE_TS, "t11", "t6"), "2024-12-28T05:10Z"),
    },
)
# a day the holdout stand-in holds
RH = Board(
    "jra:2025-03-02:TOK:11",
    "15:40",
    ("2021300111", "2021300112"),
    (1, 2),
    ("2025-03-01T12:00Z", "2025-03-01T22:00Z", "2025-03-02T05:40Z", "2025-03-02T06:30Z"),
    {
        "open": "2025-03-01T12:00Z",
        "eve": "2025-03-01T12:00Z",
        "morning": "2025-03-01T22:00Z",
        **dict.fromkeys((*FAR_TS, "t30", "t25", "t20", "t15", "t11"), "2025-03-02T05:40Z"),
        **dict.fromkeys(("t10", *LATE_TS, "t6"), "2025-03-02T06:30Z"),
    },
)
DAY_BOARDS = (RA, RB, RC)
# the checkpoints whose RA board (06:12Z or later) has horse 2 scratched, by hand
RA_SCRATCHED = frozenset({"t25", "t20", "t15", "t10", *LATE_TS, "t11", "t6"})

# The final jravan rows: (race_id, pool, combination) -> (final odds, votes); dividends rows
# (race_id, pool, combination, dividend, is_refund) in table order. Horse 2 of RA is scratched:
# its QN pairs have no final odds and are refunded. RC has no final_odds or pool_votes rows.
FINAL: dict[tuple[str, str, str], tuple[float | None, int]] = {
    **{
        (RA.race_id, QN, f"{a},{b}"): (
            None if 2 in (a, b) else round(2.0 + 0.7 * a * b + b, 1),
            1000 * a + 100 * b + 7,
        )
        for a, b in RA.qn_pairs()
    },
    **{
        (RA.race_id, BQ, f"{x},{y}"): (round(4.0 + x + 1.5 * y, 1), 500 * x + 50 * y + 3)
        for x, y in RA.bq_pairs()
    },
    (RB.race_id, QN, "1,2"): (2.4, 9000),
    (RB.race_id, QN, "1,3"): (4.6, 4100),
    (RB.race_id, QN, "2,3"): (3.9, 5200),
    (RB.race_id, BQ, "1,2"): (2.7, 3000),
    (RB.race_id, BQ, "2,2"): (9.5, 800),
    (RD.race_id, QN, "1,2"): (1.8, 1200),
    (RD.race_id, BQ, "1,2"): (1.8, 600),
    (RH.race_id, QN, "1,2"): (2.2, 700),
    (RH.race_id, BQ, "1,2"): (2.2, 300),
}
DIVIDENDS: tuple[tuple[str, str, str, float | None, bool], ...] = (
    (RA.race_id, "WIN", "1", 340.0, False),
    (RA.race_id, QN, "1,3", 1230.0, False),
    (RA.race_id, QN, "1,2", None, True),
    (RA.race_id, QN, "2,3", None, True),
    (RA.race_id, QN, "2,4", None, True),
    (RA.race_id, QN, "2,5", None, True),
    (RA.race_id, BQ, "1,2", 560.0, False),
    (RB.race_id, QN, "2,3", 410.0, False),
    (RB.race_id, BQ, "2,2", 990.0, False),
    (RC.race_id, QN, "1,2", 150.0, False),
    (RC.race_id, BQ, "1,2", 150.0, False),
    (RD.race_id, QN, "1,2", 220.0, False),
    (RH.race_id, QN, "1,2", 260.0, False),
)


# ---------------------------------------------------------------------------------------------
# Writing the synthetic data dir
# ---------------------------------------------------------------------------------------------


def board_rows(board: Board) -> list[dict]:
    """Every day-file row of `board`'s captures, in `logger.compact.SCHEMA`'s columns."""
    post = board.post_utc
    rows = []
    for text in board.stamps:
        stamp = fs.utc(text)
        base = {
            "race_id": board.race_id,
            "venue": fs.venue_of(board.race_id),
            "race_no": board.race_no,
            "snapshot_utc": stamp,
            "fetched_utc": None,
            "post_utc": post,
            "minutes_to_post": (post - stamp).total_seconds() / 60,
            "odds": None,
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
            "dividend": None,
            "is_refund": None,
        }
        for h in board.nos:
            scr = board.marked(h, text)
            mark = {"status_raw": board.status_text}
            win = mark if scr else {"odds": round(1.5 + 2.0 * h, 1)}
            place = mark if scr else {"odds": 1.2 + 0.1 * h, "odds_hi": 2.0}
            rows.append(base | {"pool": "WIN", "combination": str(h)} | win)
            rows.append(base | {"pool": "PLACE", "combination": str(h)} | place)
        for pool, pairs in ((QN, board.qn_pairs()), (BQ, board.bq_pairs())):
            for pair in pairs:
                odds = board.day_odds(pool, pair, text)
                rows.append(
                    base | {"pool": pool, "combination": f"{pair[0]},{pair[1]}"} | {"odds": odds}
                )
        for pool in ("WIN", "PLACE", QN, BQ):
            total = board.total(pool, text)
            rows.append(base | {"pool": pool, "combination": POOL_TOTAL, "investment": total})
    latest: dict[tuple, datetime] = {}
    for row in rows:
        key = (row["race_id"], row["pool"], row["combination"])
        latest[key] = max(latest.get(key, row["snapshot_utc"]), row["snapshot_utc"])
    for row in rows:
        row["is_final_capture"] = (
            row["snapshot_utc"] == latest[(row["race_id"], row["pool"], row["combination"])]
        )
    return rows


def day_file(data: Path, day: date) -> Path:
    return data / "processed" / "jravan" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def write_days(data: Path, boards: tuple[Board, ...]) -> None:
    for day in sorted({b.day for b in boards}):
        rows = [r for b in boards if b.day == day for r in board_rows(b)]
        rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
        path = day_file(data, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)


def write_lag(data: Path, lag: BoardLag) -> Path:
    path = data / "reports" / "jravan-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_store(data: Path, boards: tuple[Board, ...]) -> None:
    """The jravan races and runners (with each board's brackets) and the final_odds, pool_votes
    and dividends rows of `boards`' races."""
    folder = data / "processed" / "jravan"
    races = [fs.race_row(Race(b.race_id, b.post)) for b in boards]
    runners = []
    for b in boards:
        for no, horse in zip(b.nos, b.horses, strict=True):
            row = fs.runner_row(Runner(b.race_id, horse, no))
            row["bracket"] = b.brackets[no - 1]
            runners.append(row)
    fs._write_days(folder / "races.parquet", races, arrow_schema("races"))
    fs._write_days(folder / "runners.parquet", runners, arrow_schema("runners"))
    ids = {b.race_id for b in boards}
    odds, votes = [], []
    for (race_id, pool, combination), (price, count) in sorted(FINAL.items()):
        if race_id not in ids:
            continue
        common = {
            "jurisdiction": "jra",
            "race_id": race_id,
            "race_date": fs.day_of(race_id),
            "venue": fs.venue_of(race_id),
            "race_no": fs.race_no_of(race_id),
            "pool": pool,
            "combination": combination,
            "fav_rank": None,
            "data_kubun": "4",
        }
        odds.append(
            common
            | {
                "odds": price,
                "odds_hi": None,
                "investment": None,
                "status_raw": "****" if price is None else None,
                "published_utc": None,
            }
        )
        votes.append(common | {"votes": count, "refund_votes": None})
    fs._write_days(folder / "final_odds.parquet", odds, FINAL_ODDS_SCHEMA)
    fs._write_days(folder / "pool_votes.parquet", votes, POOL_VOTES_SCHEMA)
    paid = [
        {
            "jurisdiction": "jra",
            "race_id": race_id,
            "pool": pool,
            "combination": combination,
            "dividend": dividend,
            "is_refund": refund,
        }
        for race_id, pool, combination, dividend, refund in DIVIDENDS
        if race_id in ids
    ]
    table = pa.Table.from_pylist(paid, schema=arrow_schema("dividends"))
    pq.write_table(table, folder / "dividends.parquet", row_group_size=4)


def world(data: Path, lag: BoardLag, boards: tuple[Board, ...] = DAY_BOARDS) -> None:
    write_store(data, boards)
    write_days(data, boards)
    write_lag(data, lag)


@pytest.fixture
def registered_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty data dir under the registry's own pair blocks (#1258: rule 2's)."""
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    return root


@pytest.fixture
def data(registered_data: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty data dir under rule 1: #1258 keeps the frozen blocks the tests of #901 and #1199
    pin, `pairs.blocks(rule=1)`, standing in the registry's place."""
    monkeypatch.setattr(pairs_block, "BLOCKS", tuple(pairs_block.blocks(rule=1)))
    return registered_data


def hold(monkeypatch: pytest.MonkeyPatch, held: frozenset[date]) -> list[date]:
    """Make exactly `held` the holdout days, for the store reader and the frame blocks alike."""
    asked = fs.stand_in(monkeypatch, held)
    for module in (captures_block, pairs_block):
        monkeypatch.setattr(module, "is_holdout_day", holdout_module.is_holdout_day, raising=False)
    return asked


def block_file(data: Path, name: str, year: int) -> Path:
    panel = "pairs" if name == PAIRS else "runners"
    return data / "processed" / "japan" / "frame" / panel / name / f"{year}.parquet"


def rows_of(data: Path, name: str, year: int) -> list[dict]:
    return fs.plain_rows(pq.read_table(block_file(data, name, year)))


def missing(value: object) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def same(got: object, want: object) -> bool:
    if want is None:
        return missing(got)
    if missing(got):
        return False
    if isinstance(want, float):
        return got == pytest.approx(want, rel=1e-9, abs=1e-12)
    return got == want


def utc_of(value: object) -> datetime:
    stamp = pd.Timestamp(value)
    assert stamp.tzinfo is not None, f"{value!r} is not timezone-aware"
    return stamp.tz_convert("UTC").to_pydatetime()


# ---------------------------------------------------------------------------------------------
# The expected values, worked out from the synthetic boards alone
# ---------------------------------------------------------------------------------------------


def pair_text(pair: tuple[int, int]) -> str:
    return f"{pair[0]},{pair[1]}"


def expected_panel(boards: tuple[Board, ...], lag: BoardLag) -> dict[tuple, dict]:
    """(race_id, pool, pair, checkpoint) -> the panel's board values, at the pair checkpoints."""
    chosen = pair_checkpoints()
    out: dict[tuple, dict] = {}
    for b in boards:
        for cp, stamp in b.checkpoints.items():
            if cp not in chosen:
                continue
            at = fs.utc(stamp)
            age = (checkpoint_time(b.day, b.post_utc, cp, at) - at).total_seconds()
            for pool, pairs in ((QN, b.qn_pairs()), (BQ, b.bq_pairs())):
                for pair in pairs:
                    out[(b.race_id, pool, pair_text(pair), cp)] = {
                        "stamp_utc": at,
                        "avail_utc": at + timedelta(seconds=lag.lag_s),
                        "age_s": age,
                        "odds": b.board_odds(pool, pair, stamp),
                        "pool_yen": b.total(pool, stamp),
                    }
    return out


def expected_labels(race_id: str, pool: str, pair: str) -> dict:
    price, count = FINAL.get((race_id, pool, pair), (None, None))
    rows = [d for d in DIVIDENDS if d[:3] == (race_id, pool, pair)]
    assert len(rows) <= 1
    dividend = refund = None
    if rows:
        _, _, _, paid, refunded = rows[0]
        dividend, refund = (None if refunded else paid), refunded
    return {
        "y_final_odds": price,
        "y_final_votes": count,
        "y_dividend": dividend,
        "y_refund": refund,
    }


def min_rank(values: dict[int, float]) -> dict[int, int]:
    """1 for the largest value, ties taking the lowest rank."""
    return {h: 1 + sum(1 for w in values.values() if w > v + 1e-12) for h, v in values.items()}


def expected_summary(b: Board, cp: str, lag: BoardLag) -> dict[int, dict | None]:
    """horse_no -> the runner's summary values at `cp` (None: scratched on that board); a race
    without the board has every runner at `{"has": 0}`."""
    stamp = b.checkpoints.get(cp)
    if stamp is None:
        return {h: {"has": 0} for h in b.nos}
    live = [h for h in b.nos if not b.scratched(h, stamp)]
    qn = {p: o for p in b.qn_pairs() if (o := b.board_odds(QN, p, stamp)) is not None}
    bq = {p: o for p in b.bq_pairs() if (o := b.board_odds(BQ, p, stamp)) is not None}
    qn_total = sum(1 / o for o in qn.values())
    bq_total = sum(1 / o for o in bq.values())
    qn_share = {h: sum(1 / o for p, o in qn.items() if h in p) / qn_total for h in live}
    bracket_share = {
        x: sum(1 / o for p, o in bq.items() if x in p) / bq_total for x in set(b.brackets)
    }
    bq_share = {h: bracket_share[b.brackets[h - 1]] for h in live}
    qn_rank, bq_rank = min_rank(qn_share), min_rank(bq_share)
    avail = fs.utc(stamp) + timedelta(seconds=lag.lag_s)
    out: dict[int, dict | None] = {h: None for h in b.nos}
    for h in live:
        out[h] = {
            "share": qn_share[h],
            "rank": qn_rank[h],
            "min_odds": min(o for p, o in qn.items() if h in p),
            "bq_share": bq_share[h],
            "bq_rank": bq_rank[h],
            "avail": avail,
            "has": 1,
        }
    return out


def summary_rows(data: Path, cp: str, year: int, boards: tuple[Board, ...]) -> dict:
    """(race_id, horse_no) -> the pairs_<cp> row of that runner."""
    nos = {(b.race_id, h): n for b in boards for n, h in zip(b.nos, b.horses, strict=True)}
    return {
        (r["race_id"], nos[(r["race_id"], r["horse_id"])]): r
        for r in rows_of(data, f"pairs_{cp}", year)
    }


def check_summary(row: dict, want: dict | None, cp: str, where: object) -> None:
    share, rank, min_odds, bq_share, bq_rank = values_of(cp)
    avail, has = f"pairs_{cp}_avail_utc", f"has_pairs_{cp}"
    if want is None:  # scratched on that board
        for name in values_of(cp):
            assert missing(row[name]), (where, name, row[name])
        return
    if want["has"] == 0:  # no board at cp
        for name in (*values_of(cp), avail):
            assert missing(row[name]), (where, name, row[name])
        assert row[has] == 0, (where, row[has])
        return
    assert row[has] == 1, (where, row[has])
    assert row[avail] == want["avail"], (where, row[avail], want["avail"])
    for name, key in (
        (share, "share"),
        (rank, "rank"),
        (min_odds, "min_odds"),
        (bq_share, "bq_share"),
        (bq_rank, "bq_rank"),
    ):
        assert same(
            row[name], float(want[key]) if key in ("share", "min_odds", "bq_share") else want[key]
        ), (
            where,
            name,
            row[name],
            want[key],
        )


def build(year: int, blocks: list[str] | None = None) -> None:
    build_year(year, blocks=list(all_blocks() if blocks is None else blocks))


# ---------------------------------------------------------------------------------------------
# DoD: pair odds at every checkpoint match the day rows
# ---------------------------------------------------------------------------------------------


def test_pair_odds_at_each_checkpoint_match_the_day_rows(data: Path) -> None:
    found = frame_blocks.registry()
    block = found[PAIRS]
    assert (block.panel, block.rule) == ("pairs", "avail")
    assert tuple(block.key) == PANEL_KEY
    assert block.first_year == 2003  # every year is built
    # one pairs_<cp> block per pair checkpoint, and no other (#1199)
    registered = {n for n in found if n.startswith("pairs_") and n != PAIRS}
    assert registered == set(summaries())
    for cp in pair_checkpoints():
        summary = found[f"pairs_{cp}"]
        assert (summary.panel, summary.rule) == ("runners", "avail"), cp
        assert summary.first_year == 2003, cp

    world(data, LAG_60)
    for lag in (LAG_60, LAG_137):
        write_lag(data, lag)
        build(2025, [PAIRS])
        path = block_file(data, PAIRS, 2025)
        assert path.is_file() and path.resolve().is_relative_to(data)
        rows = rows_of(data, PAIRS, 2025)
        assert rows and set(PANEL_COLUMNS) <= set(rows[0]), sorted(rows[0]) if rows else rows
        keys = Counter(tuple(r[k] for k in PANEL_KEY) for r in rows)
        want = expected_panel(DAY_BOARDS, lag)
        assert all(n == 1 for n in keys.values()), [k for k, n in keys.items() if n > 1]
        assert set(keys) == set(want), set(keys) ^ set(want)
        assert {r["checkpoint"] for r in rows} == set(pair_checkpoints())
        for r in rows:
            key = tuple(r[k] for k in PANEL_KEY)
            expected = want[key]
            for name, value in expected.items():
                assert same(r[name], value), (lag, key, name, r[name], value)

    # by hand: TOK:11's QN 3,5 at t60 is its 05:40Z row (i = 4: 3 + 4.5 + 12.5 + 3.2 + 0.11)
    write_lag(data, LAG_60)
    build(2025, [PAIRS])
    rows = {tuple(r[k] for k in PANEL_KEY): r for r in rows_of(data, PAIRS, 2025)}
    pick = rows[(RA.race_id, QN, "3,5", "t60")]
    assert pick["odds"] == pytest.approx(23.31)
    assert pick["stamp_utc"] == fs.utc("2025-03-01T05:40Z")
    assert pick["avail_utc"] == fs.utc("2025-03-01T05:41Z")
    assert pick["age_s"] == pytest.approx(0.0)
    assert pick["pool_yen"] == pytest.approx(2_541_100)
    # NAK:09 of 2024 is not in the 2025 file; t30 at TOK:01 is 2 minutes old
    assert not {k for k in rows if k[0] == RD.race_id}
    assert rows[(RB.race_id, BQ, "2,2", "t30")]["age_s"] == pytest.approx(120.0)
    # #1199: an age at open, eve and morning too. TOK:11's first board (10:00Z) is 0 s old at
    # open; its eve (12:30Z) 2 h 30 min old at 00:00 JST (15:00Z); its morning, the 23:30Z board
    # (not the 07:00 JST one), 30 min old at 09:00 JST; NAK:05's morning (23:00Z) an hour old
    for cp, stamp, age in (
        ("open", "2025-02-28T10:00Z", 0.0),
        ("eve", "2025-02-28T12:30Z", 9000.0),
        ("morning", "2025-02-28T23:30Z", 1800.0),
    ):
        pick = rows[(RA.race_id, QN, "3,5", cp)]
        assert pick["stamp_utc"] == fs.utc(stamp), cp
        assert pick["age_s"] == pytest.approx(age), cp
        assert pick["odds"] == pytest.approx(RA.day_odds(QN, (3, 5), stamp)), cp
    assert rows[(RC.race_id, BQ, "1,2", "morning")]["age_s"] == pytest.approx(3600.0)
    # no row at a checkpoint off the pair grid, nor at eve for NAK:05 (no capture before 00:00 JST)
    assert {k[3] for k in rows} <= set(pair_checkpoints())
    assert not {k for k in rows if k[0] == RC.race_id and k[3] == "eve"}
    schema = pq.read_schema(block_file(data, PAIRS, 2025))
    for name in ("stamp_utc", "avail_utc"):
        kind = schema.field(name).type
        assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (name, kind)


def test_pairs_naming_a_scratched_runner_have_no_odds_but_bracket_pairs_stay(data: Path) -> None:
    world(data, LAG_60)
    build(2025)
    rows = {tuple(r[k] for k in PANEL_KEY): r for r in rows_of(data, PAIRS, 2025)}
    with_two = [p for p in RA.qn_pairs() if 2 in p]
    for cp in pair_checkpoints():
        stamp = RA.checkpoints[cp]
        gone = RA.scratched(2, stamp)
        assert gone == (cp in RA_SCRATCHED), cp
        for pair in RA.qn_pairs():
            row = rows[(RA.race_id, QN, pair_text(pair), cp)]  # the row stays
            if pair in with_two and gone:
                assert missing(row["odds"]), (cp, pair, row["odds"])
            elif (QN, pair_text(pair), stamp) in RA.unpriced:
                assert missing(row["odds"]), (cp, pair)
            else:
                assert row["odds"] == pytest.approx(RA.day_odds(QN, pair, stamp)), (cp, pair)
        # horse 2's bracket 1 keeps its bracket pairs priced on every board
        for pair in RA.bq_pairs():
            row = rows[(RA.race_id, BQ, pair_text(pair), cp)]
            assert row["odds"] == pytest.approx(RA.day_odds(BQ, pair, stamp)), (cp, pair)
        # the stale price of QN 1,2 in the day file is not the panel's once 2 is scratched
        if gone:
            assert RA.day_odds(QN, (1, 2), stamp) is not None

    # the scratched runner's summaries are null; the others' shares leave its pairs out
    for cp in pair_checkpoints():
        got = summary_rows(data, cp, 2025, DAY_BOARDS)
        want = expected_summary(RA, cp, LAG_60)
        gone = RA.scratched(2, RA.checkpoints[cp])
        assert (want[2] is None) == gone, cp
        for h in RA.nos:
            check_summary(got[(RA.race_id, h)], want[h], cp, (cp, h))
        shares = [got[(RA.race_id, h)][f"qn_{cp}_share"] for h in RA.nos if not (gone and h == 2)]
        assert sum(shares) == pytest.approx(2.0), (cp, shares)
        if gone:  # horse 1 shares bracket 1 with the scratched horse 2: still priced there
            assert got[(RA.race_id, 1)][f"bq_{cp}_share"] == pytest.approx(want[1]["bq_share"])
            # by hand at t20 (i = 7): QN pairs without horse 2 decide horse 1's min odds, 1,3
            if cp == "t20":
                assert got[(RA.race_id, 1)]["qn_t20_min_odds"] == pytest.approx(
                    round(3.0 + 1.5 + 7.5 + 0.4 * 7 * 2 + 0.11, 2)
                )


@pytest.mark.parametrize(
    ("text", "scratches"),
    [
        ("****", True),  # JRA-VAN: cancelled after sale
        ("----", True),  # JRA-VAN: cancelled before sale
        (" ****", True),  # status_raw is untrimmed
        ("0000", False),  # JRA-VAN: no votes, the runner still runs
    ],
)
def test_jravan_cancel_texts_scratch_a_runner_and_no_votes_does_not(
    data: Path, text: str, scratches: bool
) -> None:
    """TOK:11's horse 2 has null WIN and PLACE odds from 06:12Z with the JRA-VAN text `text`."""
    board = replace(RA, status_text=text)
    boards = (board, RB, RC)
    assert board.scratched(2, board.checkpoints["t6"]) is scratches
    world(data, LAG_60, boards)
    build(2025)
    rows = {tuple(r[k] for k in PANEL_KEY): r for r in rows_of(data, PAIRS, 2025)}
    want = expected_panel(boards, LAG_60)
    assert set(rows) == set(want)
    for key, expected in want.items():
        for name, value in expected.items():
            assert same(rows[key][name], value), (text, key, name, rows[key][name], value)
    for cp in pair_checkpoints():
        stamp = board.checkpoints[cp]
        gone = scratches and cp in RA_SCRATCHED
        assert board.scratched(2, stamp) is gone, (text, cp)
        # QN 1,2's stale day-file price: null once horse 2 is scratched, else the board's
        stale = board.day_odds(QN, (1, 2), stamp)
        assert stale is not None
        got = rows[(board.race_id, QN, "1,2", cp)]["odds"]
        assert missing(got) if gone else got == pytest.approx(stale), (text, cp, got)
        # bracket 1 (horses 1 and 2) keeps its bracket pairs priced either way
        for pair in board.bq_pairs():
            row = rows[(board.race_id, BQ, pair_text(pair), cp)]
            assert row["odds"] == pytest.approx(board.day_odds(BQ, pair, stamp)), (text, cp, pair)

        got_summary = summary_rows(data, cp, 2025, boards)
        expected = expected_summary(board, cp, LAG_60)
        assert (expected[2] is None) is gone, (text, cp)
        for h in board.nos:
            check_summary(got_summary[(board.race_id, h)], expected[h], cp, (text, cp, h))
        two = got_summary[(board.race_id, 2)]
        if gone:
            assert missing(two[f"qn_{cp}_share"]) and missing(two[f"bq_{cp}_rank"]), (text, cp)
        else:  # '0000' or before the mark: horse 2 is a runner with a share of its own
            assert two[f"qn_{cp}_share"] > 0, (text, cp)
        live = [h for h in board.nos if not (gone and h == 2)]
        shares = [got_summary[(board.race_id, h)][f"qn_{cp}_share"] for h in live]
        assert sum(shares) == pytest.approx(2.0), (text, cp, shares)


def test_same_bracket_pairs_are_keyed_x_x(data: Path) -> None:
    world(data, LAG_60)
    build(2025, [PAIRS])
    rows = rows_of(data, PAIRS, 2025)
    for board in DAY_BOARDS:
        for cp in board.checkpoints:
            if cp not in pair_checkpoints():
                continue
            mine = [r for r in rows if (r["race_id"], r["checkpoint"]) == (board.race_id, cp)]
            brackets = {r["pair"]: r for r in mine if r["pool"] == BQ}
            quinellas = {r["pair"]: r for r in mine if r["pool"] == QN}
            assert set(brackets) == {pair_text(p) for p in board.bq_pairs()}, (board.race_id, cp)
            assert set(quinellas) == {pair_text(p) for p in board.qn_pairs()}, (board.race_id, cp)
            for text in brackets:
                x, y = (int(v) for v in text.split(","))
                assert x <= y and text == f"{x},{y}", text
            for text in quinellas:
                a, b = (int(v) for v in text.split(","))
                assert a < b and text == f"{a},{b}", text
    # by hand: TOK:11 (brackets 1,1,2,3,3) has 1,1 and 3,3 but no 2,2; TOK:01 (1,2,2) has 2,2
    ra = {
        r["pair"]
        for r in rows
        if (r["race_id"], r["pool"], r["checkpoint"]) == (RA.race_id, BQ, "t6")
    }
    assert ra == {"1,1", "1,2", "1,3", "2,3", "3,3"}
    rb = {
        r["pair"]: r
        for r in rows
        if (r["race_id"], r["pool"], r["checkpoint"]) == (RB.race_id, BQ, "t6")
    }
    assert set(rb) == {"1,2", "2,2"}
    assert rb["2,2"]["odds"] == pytest.approx(10.0)
    assert rb["2,2"]["y_dividend"] == pytest.approx(990)  # the same-bracket pair paid
    assert missing(rb["1,2"]["y_dividend"])


# ---------------------------------------------------------------------------------------------
# DoD: the summaries match the hand values
# ---------------------------------------------------------------------------------------------


def test_per_horse_share_rank_and_min_odds_match_hand_values(data: Path) -> None:
    world(data, LAG_60)
    build(2025)

    # the ticket's case: TOK:01 at t6, QN (1,2) 2.0, (1,3) 4.0, (2,3) 4.0
    t6 = summary_rows(data, "t6", 2025, DAY_BOARDS)
    hand = {
        1: (0.75, 1, 2.0),
        2: (0.75, 1, 2.0),
        3: (0.5, 3, 4.0),
    }
    for h, (share, rank, min_odds) in hand.items():
        row = t6[(RB.race_id, h)]
        assert row["qn_t6_share"] == pytest.approx(share), (h, row["qn_t6_share"])
        assert row["qn_t6_rank"] == rank, (h, row["qn_t6_rank"])
        assert row["qn_t6_min_odds"] == pytest.approx(min_odds), (h, row["qn_t6_min_odds"])
        assert row["has_pairs_t6"] == 1
        assert row["pairs_t6_avail_utc"] == fs.utc("2025-03-01T00:59Z")
    # brackets 1,2,2 with BQ (1,2) 2.5 and (2,2) 10.0: bracket 1 holds 0.4 of 0.5, bracket 2
    # 0.4 + 0.1 (2,2 counted once) of 0.5; horses 2 and 3 tie at rank 1, horse 1 is rank 3
    bq_hand = {1: (0.8, 3), 2: (1.0, 1), 3: (1.0, 1)}
    for h, (share, rank) in bq_hand.items():
        row = t6[(RB.race_id, h)]
        assert row["bq_t6_share"] == pytest.approx(share), (h, row["bq_t6_share"])
        assert row["bq_t6_rank"] == rank, (h, row["bq_t6_rank"])

    # NAK:05 has no eve board: has 0, values and avail null; its two runners share the one pair
    eve = summary_rows(data, "eve", 2025, DAY_BOARDS)
    for h in RC.nos:
        check_summary(eve[(RC.race_id, h)], {"has": 0}, "eve", (RC.race_id, h))
    t11 = summary_rows(data, "t11", 2025, DAY_BOARDS)
    for h in RC.nos:
        row = t11[(RC.race_id, h)]
        assert row["qn_t11_share"] == pytest.approx(1.0)
        assert row["qn_t11_rank"] == 1 and row["bq_t11_rank"] == 1
        assert row["qn_t11_min_odds"] == pytest.approx(
            RC.day_odds(QN, (1, 2), RC.checkpoints["t11"])
        )

    # every runner of every race at every checkpoint, worked out from the boards
    for cp in pair_checkpoints():
        got = summary_rows(data, cp, 2025, DAY_BOARDS)
        assert set(got) == {(b.race_id, h) for b in DAY_BOARDS for h in b.nos}, cp
        for b in DAY_BOARDS:
            want = expected_summary(b, cp, LAG_60)
            for h in b.nos:
                check_summary(got[(b.race_id, h)], want[h], cp, (b.race_id, cp, h))
            if cp in b.checkpoints:
                shares = [got[(b.race_id, h)][f"qn_{cp}_share"] for h in b.nos if want[h]]
                assert sum(shares) == pytest.approx(2.0), (b.race_id, cp)
    # the boards differ by checkpoint: TOK:01's horse 3 is not at 0.5 at t11
    t11_b3 = summary_rows(data, "t11", 2025, DAY_BOARDS)[(RB.race_id, 3)]["qn_t11_share"]
    assert t11_b3 != pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# DoD: labels are only in y_ columns
# ---------------------------------------------------------------------------------------------


def test_final_odds_votes_and_dividends_are_y_columns(data: Path) -> None:
    world(data, LAG_60)
    build(2025)
    found = frame_blocks.registry()
    declared = {c.name: c for c in found[PAIRS].columns()}
    labels = {n for n, c in declared.items() if c.kind == "label"}
    assert labels == set(LABELS), sorted(labels)
    for name, column in declared.items():
        if name.startswith("y_"):
            assert column.kind in ("label", "has"), (name, column.kind)
    for cp in pair_checkpoints():  # the summaries carry no label
        columns = found[f"pairs_{cp}"].columns()
        assert not [c.name for c in columns if c.kind == "label" or c.name.startswith("y_")], cp

    rows = rows_of(data, PAIRS, 2025)
    assert rows
    for r in rows:
        want = expected_labels(r["race_id"], r["pool"], r["pair"])
        where = (r["race_id"], r["pool"], r["pair"], r["checkpoint"])
        for name in ("y_final_odds", "y_final_votes", "y_dividend"):
            assert same(r[name], want[name]), (where, name, r[name], want[name])
        if want["y_refund"] is None:
            assert r["y_refund"] in (None, False), (where, r["y_refund"])
        else:
            assert r["y_refund"] is want["y_refund"], (where, r["y_refund"])
    # by hand: TOK:11's QN 1,3 paid 1230; 2,4 refunded (horse 2 scratched); NAK:05 has no final
    # odds but paid 150
    by = {tuple(r[k] for k in PANEL_KEY): r for r in rows}
    paid = by[(RA.race_id, QN, "1,3", "t6")]
    assert paid["y_dividend"] == pytest.approx(1230) and paid["y_refund"] is False
    assert paid["y_final_odds"] == pytest.approx(round(2.0 + 0.7 * 3 + 3, 1))
    assert paid["y_final_votes"] == 1307
    refunded = by[(RA.race_id, QN, "2,4", "eve")]
    assert missing(refunded["y_dividend"]) and refunded["y_refund"] is True
    assert missing(refunded["y_final_odds"])
    nak = by[(RC.race_id, QN, "1,2", "morning")]
    assert nak["y_dividend"] == pytest.approx(150) and missing(nak["y_final_odds"])
    # the board's odds are the checkpoint's, never the final price
    assert paid["odds"] == pytest.approx(RA.day_odds(QN, (1, 3), RA.checkpoints["t6"]))
    assert paid["odds"] != pytest.approx(paid["y_final_odds"])


# ---------------------------------------------------------------------------------------------
# DoD: no holdout day's file is opened (D14)
# ---------------------------------------------------------------------------------------------


def test_holdout_day_files_are_never_opened(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boards = (*DAY_BOARDS, RH)
    world(data, LAG_60, boards)
    held_day = RH.day
    held_file = day_file(data, held_day)
    assert held_file.is_file()

    # the full spine, with the held day in it, built before the stand-in holds the day
    full_spine = spine_block.build_spine(2025)
    assert RH.race_id in set(full_spine["race_id"])

    hold(monkeypatch, frozenset({held_day}))
    os.chmod(held_file, 0)
    try:
        if os.access(held_file, os.R_OK):  # pragma: no cover - only as root
            pytest.skip("the held day file stays readable without permissions (root)")
        build(2025)
        rows = rows_of(data, PAIRS, 2025)
        assert rows and RH.race_id not in {r["race_id"] for r in rows}
        assert set(Counter(tuple(r[k] for k in PANEL_KEY) for r in rows)) == set(
            expected_panel(DAY_BOARDS, LAG_60)
        )
        for name in all_blocks():
            record = fs.read_json(
                data / "processed" / "japan" / "frame" / "_build" / f"{name}-2025.json"
            )
            assert held_day.isoformat() not in json.dumps(record["inputs"]), name
        t6 = summary_rows(data, "t6", 2025, DAY_BOARDS)
        for h in RB.nos:
            check_summary(t6[(RB.race_id, h)], expected_summary(RB, "t6", LAG_60)[h], "t6", h)

        # a spine that names the held day still never opens its file
        found = frame_blocks.registry()
        frame = found[PAIRS].build(2025, full_spine.copy())
        assert len(frame) > 0
        assert RH.race_id not in set(frame["race_id"])
        for cp in ("eve", "t6"):
            summary = found[f"pairs_{cp}"].build(2025, full_spine.copy())
            assert len(summary) == len(full_spine)
            held = summary.loc[summary["race_id"] == RH.race_id]
            assert len(held) == len(RH.horses)
            assert (held[f"has_pairs_{cp}"] == 0).all(), cp
            for name in values_of(cp):
                assert held[name].isna().all(), (cp, name)
    finally:
        os.chmod(held_file, 0o644)


# ---------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------


def test_load_pairs_returns_the_panel_by_pool_and_checkpoint(data: Path) -> None:
    boards = (*DAY_BOARDS, RD)
    world(data, LAG_60, boards)
    build(2024, [PAIRS])
    build(2025, [PAIRS])
    found = frame_blocks.registry()
    blocks = {"spine": found["spine"], PAIRS: found[PAIRS]}
    everything = expected_panel(boards, LAG_60)

    def keys(frame: pd.DataFrame) -> list[tuple]:
        return [tuple(r[k] for k in PANEL_KEY) for r in frame.to_dict("records")]

    cases = [
        ({}, lambda k: True),
        ({"years": [2024]}, lambda k: k[0] == RD.race_id),
        ({"pools": [QN]}, lambda k: k[1] == QN),
        (
            {"pools": [BQ], "checkpoints": ["eve", "t6"]},
            lambda k: k[1] == BQ and k[3] in ("eve", "t6"),
        ),
        (
            {"years": [2025], "checkpoints": ["morning"]},
            lambda k: k[3] == "morning" and k[0] != RD.race_id,
        ),
        ({"checkpoints": ["t20", "t11"]}, lambda k: k[3] in ("t20", "t11")),
    ]
    for asked, keep in cases:
        frame = load_pairs(blocks=blocks, **asked)
        want = sorted(k for k in everything if keep(k))
        assert want, asked
        assert isinstance(frame.index, pd.RangeIndex) and len(frame) == len(want), asked
        assert keys(frame) == want, asked  # sorted by key
        for r in frame.to_dict("records"):
            key = tuple(r[k] for k in PANEL_KEY)
            for name in ("odds", "pool_yen"):
                assert same(r[name], everything[key][name]), (asked, key, name)
            assert utc_of(r["stamp_utc"]) == everything[key]["stamp_utc"], (asked, key)
            label = expected_labels(*key[:3])
            assert same(
                r["y_dividend"], None if label["y_dividend"] is None else float(label["y_dividend"])
            )

    # columns keeps those, the keys and the block's has and avail columns
    declared = found[PAIRS].columns()
    flags = {c.name for c in declared if c.kind in ("has", "avail")}
    frame = load_pairs(
        blocks=blocks, pools=[QN], checkpoints=["t6"], columns=["odds", "y_dividend"]
    )
    assert set(frame.columns) == {*PANEL_KEY, "odds", "y_dividend", *flags}, sorted(frame.columns)
    assert keys(frame) == sorted(k for k in everything if k[1] == QN and k[3] == "t6")


# ---------------------------------------------------------------------------------------------
# The column dictionary covers every built column
# ---------------------------------------------------------------------------------------------


def arrow_name(kind: pa.DataType) -> str:
    """A file's Arrow type in the dictionary's spelling (string, int64, float64, bool, ...)."""
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    view = getattr(pa.types, "is_string_view", lambda _: False)
    if view(kind):
        return "string"
    if pa.types.is_floating(kind):
        return f"float{kind.bit_width}"
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_timestamp(kind):
        return f"timestamp[{kind.unit}, {kind.tz}]" if kind.tz else f"timestamp[{kind.unit}]"
    return str(kind)


def declared_name(dtype: str) -> str:
    """A declared dtype in the same spelling (aliases folded; a timestamp's tz kept verbatim)."""
    text = dtype.strip()
    if text.lower().startswith("timestamp[") and text.endswith("]") and "," in text:
        # the tz is case-sensitive in arrow ('utc' != 'UTC'), so only the unit is folded
        unit, tz = text[len("timestamp[") : -1].split(",", 1)
        return f"timestamp[{unit.strip().lower()}, {tz.strip()}]"
    text = text.lower()
    for alias, name in (("large_string", "string"), ("double", "float64"), ("boolean", "bool")):
        text = text.replace(alias, name)
    return text


def test_describe_covers_every_built_column(data: Path) -> None:
    world(data, LAG_60)
    build(2025)
    found = frame_blocks.registry()
    for name in all_blocks():
        declared = found[name].columns()
        schema = pq.read_schema(block_file(data, name, 2025))
        # every built column is declared, in the order written, and nothing else is declared
        assert [c.name for c in declared] == schema.names, name
        for column in declared:
            got = arrow_name(schema.field(column.name).type)
            assert declared_name(column.dtype) == got, (name, column.name, column.dtype, got)
            assert column.source and column.rule, (name, column.name)
    by_name = {c.name: c for c in found[PAIRS].columns()}
    assert set(PANEL_COLUMNS) <= set(by_name)
    for key in PANEL_KEY:
        assert by_name[key].kind == "key", key
    assert by_name["avail_utc"].kind == "avail"
    assert by_name["odds"].kind == "feature" and by_name["pool_yen"].kind == "feature"
    for label, table in (
        ("y_final_odds", "final_odds"),
        ("y_final_votes", "pool_votes"),
        ("y_dividend", "dividends"),
        ("y_refund", "dividends"),
    ):
        assert table in by_name[label].source, (label, by_name[label].source)
    for cp in pair_checkpoints():
        columns = {c.name: c for c in found[f"pairs_{cp}"].columns()}
        assert set(summary_columns(cp)) <= set(columns), cp
        assert columns["race_id"].kind == "key" and columns["horse_id"].kind == "key"
        assert columns[f"pairs_{cp}_avail_utc"].kind == "avail", cp
        assert columns[f"has_pairs_{cp}"].kind == "has", cp
        for value in values_of(cp):
            assert columns[value].kind == "feature", (cp, value)
    # a rebuild writes the same declared columns
    build(2025)
    for name in all_blocks():
        assert pq.read_schema(block_file(data, name, 2025)).names == [
            c.name for c in found[name].columns()
        ], name


# ---------------------------------------------------------------------------------------------
# #1258: rule 2, each pool's own board out by the decision (the registered blocks)
# ---------------------------------------------------------------------------------------------

# post 15:40 JST = 06:40Z on 2025-03-08: a board of every pool every minute from post - 30 to
# post - 1; brackets 1,1,2,3 (bracket pairs 1,1 1,2 1,3 2,3); horse 4 scratched from post - 5
RP_POST = fs.utc("2025-03-08T06:40:00Z")


def rp_stamp(m: int) -> str:
    return (RP_POST - timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%MZ")


RP = Board(
    "jra:2025-03-08:TOK:11",
    "15:40",
    ("2022100111", "2022100112", "2022100113", "2022100114"),
    (1, 1, 2, 3),
    tuple(rp_stamp(m) for m in range(30, 0, -1)),
    {},
    scratched_from=((4, rp_stamp(5)),),
)
# the logger lag model: the top level (WIN, and PLACE, which has no entry) and its pair pools
RULE_2_TOP = BoardLag(lag_s=120, post_close_min=3)
RULE_2_POOLS = {QN: BoardLag(lag_s=200, post_close_min=3), BQ: BoardLag(lag_s=30, post_close_min=3)}
JRAVAN_DECOY = BoardLag(lag_s=60, post_close_min=3)  # rule 1's file, never read by rule 2


def write_logger_lag(data: Path) -> None:
    def entry(lag: BoardLag) -> dict:
        return {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min}

    payload = {
        **entry(RULE_2_TOP),
        "pools": {"WIN": entry(RULE_2_TOP), **{p: entry(v) for p, v in RULE_2_POOLS.items()}},
        "family_id": "japan-logger-lag-v1",
        "note": "synthetic",
    }
    path = data / "reports" / "logger-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def rule_2_lag(pool: str) -> BoardLag:
    return RULE_2_POOLS.get(pool, RULE_2_TOP)


def out_minutes(k: int, lag: BoardLag) -> int:
    """Minutes before the post of the latest whole-minute stamp out by post - k (stamp + lag_s
    <= post - k), not post-close."""
    return max(k + -(-lag.lag_s // 60), lag.post_close_min)


def rule_2_boards(cp: str) -> dict[str, int] | None:
    """Pool -> minutes before the post of RP's board at `cp` under rule 2 (open: the first
    board, post - 30); None where RP has no board (every pool alike in this fixture)."""
    if cp == "open":
        return dict.fromkeys(("WIN", "PLACE", QN, BQ), 30)
    if cp not in MINUTES:
        return None  # eve and morning: nothing before post - 30
    chosen = {pool: out_minutes(MINUTES[cp], rule_2_lag(pool)) for pool in ("WIN", "PLACE", QN, BQ)}
    return None if max(chosen.values()) > 30 else chosen


def rule_2_expected(cp: str) -> tuple[dict[tuple, dict], dict[int, dict | None]]:
    """RP's pairs_board rows and pairs_<cp> values at `cp` under rule 2, from the stamps alone."""
    chosen = rule_2_boards(cp)
    if chosen is None:
        return {}, {h: {"has": 0} for h in RP.nos}
    win_stamp = rp_stamp(chosen["WIN"])
    gone = {h for h in RP.nos if RP.scratched(h, win_stamp)}
    panel: dict[tuple, dict] = {}
    avail = []
    for pool, pairs in ((QN, RP.qn_pairs()), (BQ, RP.bq_pairs())):
        text = rp_stamp(chosen[pool])
        at = fs.utc(text)
        out = at + timedelta(seconds=rule_2_lag(pool).lag_s)
        avail.append(out)
        d = at if cp == "open" else RP_POST - timedelta(minutes=MINUTES[cp])
        age = (d - at).total_seconds()
        for pair in pairs:
            named = pool == QN and bool(gone & set(pair))
            panel[(RP.race_id, pool, pair_text(pair), cp)] = {
                "stamp_utc": at,
                "avail_utc": out,
                "age_s": float(age),
                "odds": None if named else RP.day_odds(pool, pair, text),
                "pool_yen": RP.total(pool, text),
            }
    for pool in ("WIN", "PLACE"):
        avail.append(fs.utc(rp_stamp(chosen[pool])) + timedelta(seconds=rule_2_lag(pool).lag_s))
    live = [h for h in RP.nos if h not in gone]
    qn = {
        p: panel[(RP.race_id, QN, pair_text(p), cp)]["odds"]
        for p in RP.qn_pairs()
        if panel[(RP.race_id, QN, pair_text(p), cp)]["odds"] is not None
    }
    bq = {p: panel[(RP.race_id, BQ, pair_text(p), cp)]["odds"] for p in RP.bq_pairs()}
    qn_total, bq_total = sum(1 / o for o in qn.values()), sum(1 / o for o in bq.values())
    qn_share = {h: sum(1 / o for p, o in qn.items() if h in p) / qn_total for h in live}
    bracket = {x: sum(1 / o for p, o in bq.items() if x in p) / bq_total for x in set(RP.brackets)}
    bq_share = {h: bracket[RP.brackets[h - 1]] for h in live}
    qn_rank, bq_rank = min_rank(qn_share), min_rank(bq_share)
    summary: dict[int, dict | None] = {h: None for h in RP.nos}
    for h in live:
        summary[h] = {
            "share": qn_share[h],
            "rank": qn_rank[h],
            "min_odds": min(o for p, o in qn.items() if h in p),
            "bq_share": bq_share[h],
            "bq_rank": bq_rank[h],
            "avail": max(avail),
            "has": 1,
        }
    return panel, summary


def test_rule_2_gives_each_pair_pool_its_own_board_out_by_the_decision(
    registered_data: Path,
) -> None:
    """The registered pair blocks on RP under the logger model (QUINELLA 200 s, BRACKET_QUINELLA
    30 s, WIN and PLACE 120 s): at t3 the Quinella pairs read the board stamped post - 7, the
    bracket pairs post - 4 and the scratches the WIN and PLACE boards of post - 5 (horse 4 out
    from there), each pool's availability at or before post - 3. Rule 1 would read post - 3 for
    every pool, out after its checkpoint."""
    data = registered_data
    assert pairs_block.BLOCKS is REGISTERED
    world(data, JRAVAN_DECOY, (RP,))
    write_logger_lag(data)
    build(2025)
    got = {tuple(r[k] for k in PANEL_KEY): r for r in rows_of(data, PAIRS, 2025)}
    want: dict[tuple, dict] = {}
    for cp in pair_checkpoints():
        want |= rule_2_expected(cp)[0]
    # by hand at t3: Quinella post - 7, bracket post - 4, horse 4's Quinella pairs unpriced
    t3 = rule_2_expected("t3")[0]
    assert t3[(RP.race_id, QN, "1,2", "t3")]["stamp_utc"] == fs.utc("2025-03-08T06:33Z")
    assert t3[(RP.race_id, BQ, "1,2", "t3")]["stamp_utc"] == fs.utc("2025-03-08T06:36Z")
    assert t3[(RP.race_id, QN, "1,4", "t3")]["odds"] is None
    assert set(got) == set(want), sorted(set(got) ^ set(want))[:6]
    for key, values in want.items():
        for name, value in values.items():
            assert same(got[key][name], value), (key, name, got[key][name], value)
    for key, row in got.items():
        cp = key[3]
        if cp in MINUTES:
            assert row["avail_utc"] <= RP_POST - timedelta(minutes=MINUTES[cp]), key
    for cp in pair_checkpoints():
        rows = summary_rows(data, cp, 2025, (RP,))
        summary = rule_2_expected(cp)[1]
        for h in RP.nos:
            check_summary(rows[(RP.race_id, h)], summary[h], cp, (cp, h))
            out = rows[(RP.race_id, h)][f"pairs_{cp}_avail_utc"]
            if cp in MINUTES and not missing(out):
                assert out <= RP_POST - timedelta(minutes=MINUTES[cp]), (cp, h)
