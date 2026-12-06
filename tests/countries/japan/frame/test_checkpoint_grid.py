"""Ticket #1199: one odds checkpoint grid for JRA-VAN and Team-Nave (`frame/checkpoints.py`).

Contract pinned here (the coder follows it):

- `frame.checkpoints` declares the grid once:
  `GRID == ('open', 'eve', 'morning', 't60', 't55', 't50', 't45', 't40', 't35', 't30', 't25',
  't20', 't15', 't10', 't5', 't4', 't3', 't2', 't1')`, `LEGACY == ('t11', 't6')` and
  `CHECKPOINTS == GRID + LEGACY` (every name `checkpoint_rows` accepts and every `board_<cp>`
  block). `MINUTES` maps every t-name, grid and legacy, to its minutes, and nothing else.
- `checkpoint_rows(day, *, checkpoint, lag)` accepts every name of CHECKPOINTS and raises
  ValueError on any other. Each checkpoint is computed from the day file alone:
  - 'open': every row of the race's first board, its earliest capture that has a post and is
    stamped at or before post - post_close_min; a combination that capture lacks is not taken
    from a later one. A race whose every capture is post-close (or has no post) has no open board.
  - 'morning' (changed): the as-of board at 09:00 JST of the race date, the latest non-post-close
    row of each (pool, combination) stamped at or before 09:00 JST. A race with no race-day
    capture by then gets its eve rows; a race with no row by then has no morning board; a row
    stamped after 09:00 JST is never taken. The capture panel's 'morning' kind
    (`kept_captures`, the first capture at or after 07:00 JST) is unchanged.
  - 't<k>', for every t-name: the latest non-post-close row of each (pool, combination) stamped
    at or before post - max(k, post_close_min) min.
- The board, pair and Team-Nave blocks take their checkpoints from the grid: a `board_<cp>` block
  for each cp in CHECKPOINTS; `pairs.PAIR_CHECKPOINTS` (the pair panel's checkpoints, one
  `pairs_<cp>` block each) is CHECKPOINTS or the measured subset (open, eve, morning, t60, t30,
  t20, t15, t10, t5, t3, t1) plus the legacy names, in CHECKPOINTS order; a `tn_late_<cp>` block
  for every GRID t-checkpoint of at most 15 minutes, and the legacy k's 11, 9, 8, 7 and 6.

All data is synthetic and the lag values made up (D21). Expected stamps are worked out by hand
from the captures below, or (the every-minute race) from the rule's formula, never from the code
under test.

Ticket #1258 (the latest coherent pool board available at the decision) adds a versioned rule:

- `checkpoints.RULES == (1, 2)`. `checkpoint_rows(day, *, checkpoint, lag, rule=1,
  pool_lags=None)` and `DayCheckpoints(day, *, lag, rule=1, pool_lags=None).rows(checkpoint)`:
  rule 1, the default (what `board/ensemble_live.py`, `models/v0/nowcast_folds.py` and the frozen
  studies read), is everything above, unchanged; any rule outside RULES is a ValueError.
- Rule 2: each checkpoint has a fixed wall-clock decision time d, never moved by the lag: post -
  k min at t<k>, 00:00 JST of the race date at eve, 09:00 JST at morning. A board is the rows of
  one (race_id, pool, stamp). A pool's lag is `pool_lags[pool]` when given, else `lag`; a board
  is out at its stamp + that lag_s. The eligible boards of a (race_id, pool) are those out by d
  (inclusive) and not post-close (stamped at least post_close_min before the post), both applied
  before the choice; the choice is the latest eligible stamp with a price (a page without one is
  passed over for the latest older priced board). Coherent: every row of the chosen stamp of that
  pool and no other row of the pool (a combination the stamp lacks is absent, never taken from an
  older stamp; the pool's `__pool__` total only from that stamp). 'open' stays each pool's first
  board, as under rule 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame import checkpoints
from horsetrack.countries.japan.frame.blocks import pairs as pairs_block
from horsetrack.countries.japan.logger.compact import SCHEMA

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
CHECKPOINTS = GRID + LEGACY
T_NAMES = tuple(cp for cp in CHECKPOINTS if cp.startswith("t"))
MINUTES = {
    "t60": 60,
    "t55": 55,
    "t50": 50,
    "t45": 45,
    "t40": 40,
    "t35": 35,
    "t30": 30,
    "t25": 25,
    "t20": 20,
    "t15": 15,
    "t10": 10,
    "t5": 5,
    "t4": 4,
    "t3": 3,
    "t2": 2,
    "t1": 1,
    "t11": 11,
    "t6": 6,
}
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
TEAM_NAVE_GRID = ("t15", "t10", "t5", "t4", "t3", "t2", "t1")
TEAM_NAVE_LEGACY_KS = (11, 9, 8, 7, 6)
POOL_TOTAL = "__pool__"
LAG_0 = BoardLag(lag_s=0, post_close_min=0)
LAG_2 = BoardLag(lag_s=45, post_close_min=2)
LAG_3 = BoardLag(lag_s=60, post_close_min=3)
LAG_8 = BoardLag(lag_s=60, post_close_min=8)


# ---------------------------------------------------------------------------------------------
# The synthetic day: 2025-04-05, 00:00 JST = 2025-04-04T15:00Z, 09:00 JST = 2025-04-05T00:00Z
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Capture:
    stamp: str  # snapshot_utc
    no_post: bool = False  # the capture's rows carry no post_utc
    lacks: tuple[tuple[str, str], ...] = ()  # (pool, combination) absent from this capture


@dataclass(frozen=True)
class Race:
    race_id: str
    post: str  # post_utc
    runners: int
    captures: tuple[Capture, ...]

    @property
    def post_utc(self) -> datetime:
        return utc(self.post)

    def stamps(self) -> list[str]:
        return [c.stamp for c in self.captures]

    def index(self, stamp: str) -> int:
        return self.stamps().index(stamp)

    def keys(self) -> set[tuple[str, str]]:
        """Every (pool, combination) a full capture of the race holds."""
        horses = range(1, self.runners + 1)
        out = {(pool, str(h)) for pool in ("WIN", "PLACE") for h in horses}
        out |= {("QUINELLA", f"{a},{b}") for a in horses for b in horses if a < b}
        out |= {(pool, POOL_TOTAL) for pool in ("WIN", "PLACE", "QUINELLA")}
        return out

    def keys_of(self, stamp: str) -> set[tuple[str, str]]:
        return self.keys() - set(self.captures[self.index(stamp)].lacks)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def win_odds(race: Race, horse: int, i: int) -> float:
    return round(1.5 + horse + 0.1 * i + 0.01 * int(race.race_id[-2:]), 2)


def day_rows(races: tuple[Race, ...]) -> list[dict]:
    rows = []
    for race in races:
        venue, race_no = race.race_id.split(":")[2], int(race.race_id.split(":")[3])
        for i, capture in enumerate(race.captures):
            stamp = utc(capture.stamp)
            post = None if capture.no_post else race.post_utc
            base = {
                "race_id": race.race_id,
                "venue": venue,
                "race_no": race_no,
                "snapshot_utc": stamp,
                "fetched_utc": None,
                "post_utc": post,
                "minutes_to_post": None if post is None else (post - stamp).total_seconds() / 60,
                "odds": None,
                "odds_hi": None,
                "investment": None,
                "status_raw": None,
                "is_final_capture": False,
                "dividend": None,
                "is_refund": None,
            }
            for pool, combination in sorted(race.keys_of(capture.stamp)):
                row = base | {"pool": pool, "combination": combination}
                if combination == POOL_TOTAL:
                    row["investment"] = float(1_000_000 + 10_000 * i + 100 * race_no)
                elif pool == "WIN":
                    row["odds"] = win_odds(race, int(combination), i)
                elif pool == "PLACE":
                    lo = round(1.0 + 0.2 * int(combination) + 0.01 * i, 2)
                    row["odds"], row["odds_hi"] = lo, round(lo + 0.5, 2)
                else:
                    a, b = (int(x) for x in combination.split(","))
                    row["odds"] = round(3.0 + a + b + 0.1 * i, 2)
                rows.append(row)
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return rows


def day_frame(races: tuple[Race, ...]) -> pd.DataFrame:
    return pa.Table.from_pylist(day_rows(races), schema=SCHEMA).to_pandas()


def ts(value: object) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    assert stamp.tzinfo is not None, f"{value!r} is not timezone-aware"
    return stamp.tz_convert("UTC")


def stamps_of(rows: pd.DataFrame, race_id: str) -> dict[tuple[str, str], pd.Timestamp]:
    """(pool, combination) -> the stamp of the race's one row of it in `rows`."""
    mine = rows.loc[rows["race_id"] == race_id]
    keys = list(zip(mine["pool"], mine["combination"], strict=True))
    assert len(keys) == len(set(keys)), f"{race_id}: more than one row of a (pool, combination)"
    return {key: ts(s) for key, s in zip(keys, mine["snapshot_utc"], strict=True)}


def win_of(rows: pd.DataFrame, race_id: str, horse: int) -> float:
    mine = rows.loc[
        (rows["race_id"] == race_id) & (rows["pool"] == "WIN") & (rows["combination"] == str(horse))
    ]
    assert len(mine) == 1, (race_id, horse, len(mine))
    return float(mine["odds"].iloc[0])


# post 10:10 JST = 01:10Z. The first capture lacks QN 1,3; the 09:00 JST capture lacks WIN 2.
RA = Race(
    "jra:2025-04-05:NAK:01",
    "2025-04-05T01:10Z",
    3,
    (
        Capture("2025-04-04T09:00Z", lacks=(("QUINELLA", "1,3"),)),  # 18:00 JST: the first board
        Capture("2025-04-04T13:00Z"),  # 22:00 JST: the eve
        Capture("2025-04-04T22:30Z"),  # 07:30 JST: the capture panel's morning kind
        Capture("2025-04-04T23:40Z"),  # 08:40 JST
        Capture("2025-04-05T00:00Z", lacks=(("WIN", "2"),)),  # 09:00 JST itself
        Capture("2025-04-05T00:01Z"),  # 09:01 JST: after 09:00, never the morning
        Capture("2025-04-05T00:10Z"),  # post - 60
        Capture("2025-04-05T00:40Z"),  # post - 30
        Capture("2025-04-05T01:04Z"),  # post - 6
        Capture("2025-04-05T01:08Z"),  # post - 2
        Capture("2025-04-05T01:12Z"),  # after the post
    ),
)
# post 12:30 JST = 03:30Z; nothing on race day before 09:30 JST: the morning is the eve's rows
RB = Race(
    "jra:2025-04-05:NAK:05",
    "2025-04-05T03:30Z",
    2,
    (
        Capture("2025-04-04T11:00Z"),  # 20:00 JST: the first board
        Capture("2025-04-04T14:59Z"),  # 23:59 JST: the eve
        Capture("2025-04-05T00:30Z"),  # 09:30 JST: the panel's morning kind, not the morning
        Capture("2025-04-05T02:30Z"),  # post - 60
    ),
)
# post 14:00 JST = 05:00Z; no eve and nothing by 09:00 JST: no morning board
RC = Race(
    "jra:2025-04-05:NAK:09",
    "2025-04-05T05:00Z",
    2,
    (
        Capture("2025-04-05T01:00Z"),  # 10:00 JST: the first board
        Capture("2025-04-05T04:54Z"),  # post - 6
    ),
)
# post 14:40 JST = 05:40Z; the earliest capture has no post, so the first board is the next one
RD = Race(
    "jra:2025-04-05:NAK:10",
    "2025-04-05T05:40Z",
    2,
    (
        Capture("2025-04-05T01:30Z", no_post=True),
        Capture("2025-04-05T02:00Z"),
        Capture("2025-04-05T05:34Z"),  # post - 6
    ),
)
# post 15:40 JST = 06:40Z; its only capture before the post is at post - 2
RE = Race(
    "jra:2025-04-05:NAK:12",
    "2025-04-05T06:40Z",
    2,
    (
        Capture("2025-04-05T06:38Z"),  # post - 2: post-close at post_close_min 3, not at 2 or 0
        Capture("2025-04-05T06:45Z"),  # after the post: never a board
    ),
)
# post 15:20 JST = 06:20Z: a capture every minute from post - 62 to post - 1
F_POST = "2025-04-05T06:20Z"
RF = Race(
    "jra:2025-04-05:TOK:11",
    F_POST,
    2,
    tuple(
        Capture((utc(F_POST) - timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%MZ"))
        for m in range(62, 0, -1)
    ),
)
# post 16:00 JST = 07:00Z: JRA-VAN's six-minute cadence, post - 60 to post - 6, then post - 1
G_POST = "2025-04-05T07:00Z"
G_OFFSETS = (60, 54, 48, 42, 36, 30, 24, 18, 12, 6, 1)
RG = Race(
    "jra:2025-04-05:TOK:12",
    G_POST,
    2,
    tuple(
        Capture((utc(G_POST) - timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%MZ")) for m in G_OFFSETS
    ),
)
# RG's board at each t-name, minutes before the post, by hand: under post_close_min 2 or 3 the
# post - 1 capture is post-close, so t5 to t1 hold the post - 6 board
G_BOARD = {
    "t60": 60,
    "t55": 60,
    "t50": 54,
    "t45": 48,
    "t40": 42,
    "t35": 36,
    "t30": 30,
    "t25": 30,
    "t20": 24,
    "t15": 18,
    "t10": 12,
    "t5": 6,
    "t4": 6,
    "t3": 6,
    "t2": 6,
    "t1": 6,
    "t11": 12,
    "t6": 6,
}
G_BOARD_AT_0 = G_BOARD | {"t1": 1}  # post_close_min 0: post - 1 is on the board at t1
DAY_RACES = (RA, RB, RC, RD, RE)


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty data dir: the block registry reads nothing real."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


# ---------------------------------------------------------------------------------------------
# DoD: the grid is declared once
# ---------------------------------------------------------------------------------------------


def test_the_grid_is_declared_once_in_checkpoints() -> None:
    assert tuple(checkpoints.GRID) == GRID
    assert tuple(checkpoints.LEGACY) == LEGACY
    assert tuple(checkpoints.CHECKPOINTS) == CHECKPOINTS
    assert dict(checkpoints.MINUTES) == MINUTES
    # the names the board blocks and checkpoint_rows know are exactly the grid and the legacy
    assert set(checkpoints.CHECKPOINTS) == set(checkpoints.GRID) | set(checkpoints.LEGACY)
    assert {cp for cp in checkpoints.CHECKPOINTS if cp in checkpoints.MINUTES} == set(T_NAMES)


OFF_GRID = ("t0", "t7", "t9", "t12", "t61", "t65", "T5", "t05", "t-5", "noon", "close", "final", "")


def test_checkpoint_rows_accepts_every_grid_and_legacy_name_and_refuses_any_other() -> None:
    day = day_frame((RA, RB, RF))
    for cp in CHECKPOINTS:
        rows = checkpoints.checkpoint_rows(day, checkpoint=cp, lag=LAG_3)
        assert list(rows.columns) == list(day.columns), cp
        # RA has a board at every checkpoint: one row per (pool, combination) of it
        assert stamps_of(rows, RA.race_id), cp
    for name in OFF_GRID:
        with pytest.raises(ValueError):
            checkpoints.checkpoint_rows(day, checkpoint=name, lag=LAG_3)


# ---------------------------------------------------------------------------------------------
# DoD: open = the first board
# ---------------------------------------------------------------------------------------------


def test_open_is_every_row_of_the_races_first_board() -> None:
    day = day_frame(DAY_RACES)
    # the capture each race's open board is, by hand, under each lag (None: no open board)
    cases = (
        (LAG_3, None),
        (LAG_2, "2025-04-05T06:38Z"),  # post - 2 is on the board at post_close_min 2
        (LAG_0, "2025-04-05T06:38Z"),
    )
    for lag, re_open in cases:
        rows = checkpoints.checkpoint_rows(day, checkpoint="open", lag=lag)
        want = {
            RA.race_id: "2025-04-04T09:00Z",
            RB.race_id: "2025-04-04T11:00Z",
            RC.race_id: "2025-04-05T01:00Z",
            RD.race_id: "2025-04-05T02:00Z",  # the capture without a post is no board
            RE.race_id: re_open,
        }
        for race in DAY_RACES:
            got = stamps_of(rows, race.race_id)
            stamp = want[race.race_id]
            if stamp is None:
                assert got == {}, (lag, race.race_id, got)
                continue
            # every row of that capture and nothing else: a combination it lacks stays out
            assert got == dict.fromkeys(race.keys_of(stamp), ts(utc(stamp))), (lag, race.race_id)
            i = race.index(stamp)
            assert win_of(rows, race.race_id, 1) == pytest.approx(win_odds(race, 1, i))
    rows = checkpoints.checkpoint_rows(day, checkpoint="open", lag=LAG_3)
    assert ("QUINELLA", "1,3") not in stamps_of(rows, RA.race_id)


# ---------------------------------------------------------------------------------------------
# DoD: morning = the latest board at or before 09:00 JST
# ---------------------------------------------------------------------------------------------


def test_morning_is_the_as_of_board_at_nine_jst() -> None:
    day = day_frame(DAY_RACES)
    nine = ts(utc("2025-04-05T00:00Z"))
    for lag in (LAG_3, LAG_8, LAG_0):
        rows = checkpoints.checkpoint_rows(day, checkpoint="morning", lag=lag)
        # RA: the 09:00 JST capture itself for every (pool, combination) it holds; WIN 2, absent
        # there, its 08:40 JST row. Neither 09:01 JST nor the 07:30 JST capture.
        got = stamps_of(rows, RA.race_id)
        want = dict.fromkeys(RA.keys(), nine) | {("WIN", "2"): ts(utc("2025-04-04T23:40Z"))}
        assert got == want, (lag, got)
        assert win_of(rows, RA.race_id, 1) == pytest.approx(win_odds(RA, 1, 4))
        assert win_of(rows, RA.race_id, 2) == pytest.approx(win_odds(RA, 2, 3))
        assert all(s <= nine for s in got.values())
        # RB: no race-day capture by 09:00 JST, so its eve rows (23:59 JST), not the 09:30 one
        got = stamps_of(rows, RB.race_id)
        assert got == dict.fromkeys(RB.keys(), ts(utc("2025-04-04T14:59Z"))), (lag, got)
        assert win_of(rows, RB.race_id, 2) == pytest.approx(win_odds(RB, 2, 1))
        # RC, RD and RE: no row by 09:00 JST, no morning board
        for race in (RC, RD, RE):
            assert stamps_of(rows, race.race_id) == {}, (lag, race.race_id)

    # the capture panel keeps its 07:00 JST morning kind: RA's 07:30 JST capture, RB's 09:30 JST
    kept = checkpoints.kept_captures(day, lag=LAG_3)
    morning = kept.loc[kept["kind"] == "morning"]
    for race, stamp in ((RA, "2025-04-04T22:30Z"), (RB, "2025-04-05T00:30Z")):
        mine = morning.loc[morning["race_id"] == race.race_id, "snapshot_utc"]
        assert {ts(s) for s in mine} == {ts(utc(stamp))}, race.race_id


# ---------------------------------------------------------------------------------------------
# t<k>, every t-name of the grid and the legacy
# ---------------------------------------------------------------------------------------------


def test_every_t_checkpoint_takes_the_latest_row_at_or_before_post_minus_k() -> None:
    day = day_frame((RF, RG))
    for lag in (LAG_0, LAG_2, LAG_3):
        for cp in T_NAMES:
            rows = checkpoints.checkpoint_rows(day, checkpoint=cp, lag=lag)
            k = MINUTES[cp]
            # RF, a capture every minute: post - max(k, post_close_min)
            at = utc(F_POST) - timedelta(minutes=max(k, lag.post_close_min))
            assert stamps_of(rows, RF.race_id) == dict.fromkeys(RF.keys(), ts(at)), (lag, cp)
            i = RF.index(at.strftime("%Y-%m-%dT%H:%MZ"))
            assert win_of(rows, RF.race_id, 2) == pytest.approx(win_odds(RF, 2, i)), (lag, cp)
            # RG, JRA-VAN's cadence, by hand
            table = G_BOARD_AT_0 if lag.post_close_min == 0 else G_BOARD
            at = utc(G_POST) - timedelta(minutes=table[cp])
            assert stamps_of(rows, RG.race_id) == dict.fromkeys(RG.keys(), ts(at)), (lag, cp)
            i = G_OFFSETS.index(table[cp])
            assert win_of(rows, RG.race_id, 1) == pytest.approx(win_odds(RG, 1, i)), (lag, cp)


# ---------------------------------------------------------------------------------------------
# DoD: the blocks of both sources take their checkpoints from the grid
# ---------------------------------------------------------------------------------------------


def test_a_board_block_for_every_checkpoint(data_dir: Path) -> None:
    found = frame_blocks.registry()
    names = {n for n in found if n.startswith("board_")}
    assert names == {f"board_{cp}" for cp in checkpoints.CHECKPOINTS}
    assert names == {f"board_{cp}" for cp in CHECKPOINTS}
    for name in names:
        block = found[name]
        assert (block.panel, block.rule) == ("runners", "avail"), name
        assert block.first_year <= 2003, name
        assert "jravan" in block.sources, name


def test_pair_checkpoints_are_the_grid_or_the_measured_subset(data_dir: Path) -> None:
    chosen = tuple(pairs_block.PAIR_CHECKPOINTS)
    assert chosen in (CHECKPOINTS, PAIR_SUBSET), chosen
    assert set(chosen) <= set(checkpoints.CHECKPOINTS)
    order = list(checkpoints.CHECKPOINTS)
    assert list(chosen) == sorted(chosen, key=order.index)  # in CHECKPOINTS order
    found = frame_blocks.registry()
    summaries = {n for n in found if n.startswith("pairs_") and n != "pairs_board"}
    assert summaries == {f"pairs_{cp}" for cp in chosen}
    for name in summaries:
        assert (found[name].panel, found[name].rule) == ("runners", "avail"), name


def test_team_nave_late_blocks_cover_every_grid_checkpoint_of_15_minutes_or_less(
    data_dir: Path,
) -> None:
    derived = tuple(
        cp for cp in checkpoints.GRID if cp in checkpoints.MINUTES and checkpoints.MINUTES[cp] <= 15
    )
    assert derived == TEAM_NAVE_GRID
    found = frame_blocks.registry()
    names = {n for n in found if n.startswith("tn_late_")}
    assert names == {f"tn_late_{cp}" for cp in derived} | {
        f"tn_late_t{k}" for k in TEAM_NAVE_LEGACY_KS
    }
    for cp in derived:
        block = found[f"tn_late_{cp}"]
        assert (block.panel, block.rule) == ("runners", "avail"), cp
        assert "teamnave" in block.sources, cp
        assert block.first_year == 2020, cp
        # a JRA-VAN and a Team-Nave column at one checkpoint share the name's suffix
        assert f"board_{cp}" in found, cp


def test_the_registered_board_blocks_are_the_new_rule_and_rule_1_stays_selectable(
    data_dir: Path,
) -> None:
    """#1258: the registry builds `board_<cp>` under rule 2 (its columns are `board.block(cp,
    rule=2)`'s); `board.block(cp, rule=1)` is the frozen block, the same name and panel."""
    from horsetrack.countries.japan.frame.blocks import board as board_block

    found = frame_blocks.registry()
    for cp in CHECKPOINTS:
        new, old = board_block.block(cp, rule=2), board_block.block(cp, rule=1)
        assert [c.name for c in found[f"board_{cp}"].columns()] == [
            c.name for c in new.columns()
        ], f"the registered board_{cp} is not rule 2's"
        for block in (new, old):
            assert block.name == f"board_{cp}" and block.panel == "runners", cp
            assert block.rule == "avail", cp
    for rule in (0, 3):
        with pytest.raises(ValueError):
            board_block.block("t3", rule=rule)


# ---------------------------------------------------------------------------------------------
# Ticket #1258: rule 2, the latest coherent pool board available at the checkpoint
# ---------------------------------------------------------------------------------------------

LAG_60 = BoardLag(lag_s=60, post_close_min=3)  # a board stamped post - 4 is out at post - 3
LAG_61 = BoardLag(lag_s=61, post_close_min=2)  # one second later: post - 5
LAG_120 = BoardLag(lag_s=120, post_close_min=3)
LAG_210 = BoardLag(lag_s=210, post_close_min=3)  # the ticket's example: t3 reads post - 7
RULE_2_LAGS = (LAG_0, LAG_60, LAG_61, LAG_210)
MIDNIGHT = utc("2025-04-04T15:00Z")  # 00:00 JST of 2025-04-05, the eve decision
NINE = utc("2025-04-05T00:00Z")  # 09:00 JST, the morning decision


def minus(post: str, minutes: int) -> str:
    return (utc(post) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%MZ")


def out_minutes(k: int, lag: BoardLag) -> int:
    """Minutes before the post of the latest whole-minute stamp out by post - k (stamp + lag_s
    <= post - k) and not post-close: k + ceil(lag_s / 60), at least post_close_min."""
    return max(k + -(-lag.lag_s // 60), lag.post_close_min)


# post 14:20 JST = 05:20Z. Its post - 8 capture lacks WIN 2, QUINELLA 1,3 and the WIN total,
# which post - 10 holds: rule 1 stitches them in, rule 2 leaves them out.
S_POST = "2025-04-05T05:20Z"
RS_PARTIAL = minus(S_POST, 8)
RS = Race(
    "jra:2025-04-05:HAN:07",
    S_POST,
    3,
    (
        Capture(minus(S_POST, 12)),
        Capture(minus(S_POST, 10)),
        Capture(RS_PARTIAL, lacks=(("WIN", "2"), ("QUINELLA", "1,3"), ("WIN", POOL_TOTAL))),
        Capture(minus(S_POST, 1)),
    ),
)
# post 14:50 JST = 05:50Z. Its post - 8 WIN page is all dashes (every WIN price null); its PLACE
# and QUINELLA rows there are priced.
U_POST = "2025-04-05T05:50Z"
U_DASHES = minus(U_POST, 8)
RU = Race(
    "jra:2025-04-05:HAN:08",
    U_POST,
    2,
    (Capture(minus(U_POST, 12)), Capture(minus(U_POST, 10)), Capture(U_DASHES)),
)


def rule_2(day: pd.DataFrame, cp: str, lag: BoardLag, **pool_lags: BoardLag) -> pd.DataFrame:
    return checkpoints.checkpoint_rows(
        day, checkpoint=cp, lag=lag, rule=2, pool_lags=pool_lags or None
    )


def test_rule_2_takes_the_latest_board_out_by_post_minus_k_not_one_out_after_it() -> None:
    day = day_frame((RF, RG))
    for lag in RULE_2_LAGS:
        for cp in T_NAMES:
            rows = rule_2(day, cp, lag)
            # RF, a capture every minute from post - 62: the formula
            m = out_minutes(MINUTES[cp], lag)
            if m > 62:  # nothing out yet: no board, never a later one
                assert stamps_of(rows, RF.race_id) == {}, (lag, cp)
            else:
                at = utc(F_POST) - timedelta(minutes=m)
                assert stamps_of(rows, RF.race_id) == dict.fromkeys(RF.keys(), ts(at)), (lag, cp)
                i = RF.index(at.strftime("%Y-%m-%dT%H:%MZ"))
                assert win_of(rows, RF.race_id, 2) == pytest.approx(win_odds(RF, 2, i)), (lag, cp)
    # the ticket's example: lag 210 s, minute stamps: t3 reads the board stamped post - 7 (out at
    # post - 3.5), not post - 3 (rule 1's, out only at post + 0.5)
    t3 = rule_2(day, "t3", LAG_210)
    assert set(stamps_of(t3, RF.race_id).values()) == {ts(utc(F_POST) - timedelta(minutes=7))}
    old = checkpoints.checkpoint_rows(day, checkpoint="t3", lag=LAG_210)
    assert set(stamps_of(old, RF.race_id).values()) == {ts(utc(F_POST) - timedelta(minutes=3))}
    # inclusive: under lag 60 the post - 4 board is out exactly at post - 3 and is the t3 board
    t3 = rule_2(day, "t3", LAG_60)
    assert set(stamps_of(t3, RF.race_id).values()) == {ts(utc(F_POST) - timedelta(minutes=4))}
    # RG, JRA-VAN's six-minute cadence, by hand under lag 210 s and post_close_min 3: the smallest
    # offset of (60, 54, ..., 6, 1) at or above k + 3.5 (None: no board out by post - k)
    by_hand = {
        "t60": None,
        "t55": 60,
        "t50": 54,
        "t45": 54,
        "t40": 48,
        "t35": 42,
        "t30": 36,
        "t25": 30,
        "t20": 24,
        "t15": 24,
        "t10": 18,
        "t5": 12,
        "t4": 12,
        "t3": 12,
        "t2": 6,
        "t1": 6,
        "t11": 18,
        "t6": 12,
    }
    for cp, offset in by_hand.items():
        got = stamps_of(rule_2(day, cp, LAG_210), RG.race_id)
        if offset is None:
            assert got == {}, cp
            continue
        at = utc(G_POST) - timedelta(minutes=offset)
        assert got == dict.fromkeys(RG.keys(), ts(at)), cp
        assert win_of(rule_2(day, cp, LAG_210), RG.race_id, 1) == pytest.approx(
            win_odds(RG, 1, G_OFFSETS.index(offset))
        ), cp


def test_rule_2_eve_and_morning_take_the_boards_out_by_midnight_and_nine_jst() -> None:
    day = day_frame(DAY_RACES)
    # eve, decided at 00:00 JST: RB's 23:59 JST capture is out exactly then under lag 60 (taken),
    # a minute late under lag 120 (its 20:00 JST capture instead); rule 1 takes 23:59 JST always
    for lag, rb_eve in ((LAG_60, "2025-04-04T14:59Z"), (LAG_120, "2025-04-04T11:00Z")):
        rows = rule_2(day, "eve", lag)
        assert stamps_of(rows, RB.race_id) == dict.fromkeys(RB.keys(), ts(utc(rb_eve))), lag
        assert stamps_of(rows, RA.race_id) == dict.fromkeys(RA.keys(), ts(utc("2025-04-04T13:00Z")))
        for race in (RC, RD, RE):
            assert stamps_of(rows, race.race_id) == {}, (lag, race.race_id)
        old = checkpoints.checkpoint_rows(day, checkpoint="eve", lag=lag)
        assert set(stamps_of(old, RB.race_id).values()) == {ts(utc("2025-04-04T14:59Z"))}
    # morning, decided at 09:00 JST. Lag 0: RA's 09:00 JST capture is out at 09:00 and is the
    # board as it is: WIN 2, absent there, is absent (rule 1 fills it from 08:40 JST)
    rows = rule_2(day, "morning", LAG_0)
    nine = "2025-04-05T00:00Z"
    assert stamps_of(rows, RA.race_id) == dict.fromkeys(RA.keys_of(nine), ts(utc(nine)))
    assert ("WIN", "2") not in stamps_of(rows, RA.race_id)
    old = checkpoints.checkpoint_rows(day, checkpoint="morning", lag=LAG_0)
    assert stamps_of(old, RA.race_id)[("WIN", "2")] == ts(utc("2025-04-04T23:40Z"))
    # lag 60: the 09:00 JST capture is out at 09:01, so the 08:40 JST board, whole
    for lag in (LAG_60, LAG_120):
        rows = rule_2(day, "morning", lag)
        got = stamps_of(rows, RA.race_id)
        assert got == dict.fromkeys(RA.keys(), ts(utc("2025-04-04T23:40Z"))), lag
        assert win_of(rows, RA.race_id, 2) == pytest.approx(win_odds(RA, 2, 3)), lag
        # RB: no race-day capture by 09:00 JST: its 23:59 JST board, out long before
        assert stamps_of(rows, RB.race_id) == dict.fromkeys(RB.keys(), ts(utc("2025-04-04T14:59Z")))
        for race in (RC, RD, RE):
            assert stamps_of(rows, race.race_id) == {}, (lag, race.race_id)


def test_rule_2_takes_a_partial_board_as_it_is_and_rule_1_stitches_it() -> None:
    day = day_frame((RS,))
    partial = ts(utc(RS_PARTIAL))
    older = ts(utc(minus(S_POST, 10)))
    lacked = {("WIN", "2"), ("QUINELLA", "1,3"), ("WIN", POOL_TOTAL)}
    for cp in ("t5", "t3", "t1"):
        # post - 8 is out by post - 5 under lag 60 (post - 1 is post-close and late): its rows only
        rows = rule_2(day, cp, LAG_60)
        assert stamps_of(rows, RS.race_id) == dict.fromkeys(RS.keys_of(RS_PARTIAL), partial), cp
        assert not lacked & set(stamps_of(rows, RS.race_id)), cp
        # rule 1 fills the three from post - 10: one board stitched from two stamps
        old = stamps_of(checkpoints.checkpoint_rows(day, checkpoint=cp, lag=LAG_60), RS.race_id)
        assert old == dict.fromkeys(RS.keys_of(RS_PARTIAL), partial) | dict.fromkeys(lacked, older)


def test_rule_2_passes_over_a_page_without_a_price() -> None:
    rows = day_rows((RU,))
    for row in rows:
        if row["pool"] == "WIN" and row["combination"] != POOL_TOTAL:
            if row["snapshot_utc"] == utc(U_DASHES):
                row["odds"] = None
    day = pa.Table.from_pylist(rows, schema=SCHEMA).to_pandas()
    got = stamps_of(rule_2(day, "t3", LAG_60), RU.race_id)
    older = ts(utc(minus(U_POST, 10)))
    # WIN: post - 8 is out by post - 3 but has no price: the latest older priced board, post - 10;
    # PLACE and QUINELLA keep their own post - 8 boards
    for horse in ("1", "2"):
        assert got[("WIN", horse)] == older, horse
        assert got[("PLACE", horse)] == ts(utc(U_DASHES)), horse
    assert got[("QUINELLA", "1,2")] == ts(utc(U_DASHES))
    assert got[("WIN", POOL_TOTAL)] == older  # the total of the board used, not the passed-over one


def test_rule_2_gives_each_pool_its_own_lag_and_its_own_stamp() -> None:
    day = day_frame((RF,))
    lag = LAG_60
    place, quinella = BoardLag(lag_s=150, post_close_min=3), BoardLag(lag_s=270, post_close_min=3)
    for cp in ("t10", "t3"):
        k = MINUTES[cp]
        want_m = {
            "WIN": out_minutes(k, lag),
            "PLACE": out_minutes(k, place),
            "QUINELLA": out_minutes(k, quinella),
        }
        assert want_m == ({"WIN": 11, "PLACE": 13, "QUINELLA": 15} if k == 10 else
                          {"WIN": 4, "PLACE": 6, "QUINELLA": 8})  # fmt: skip
        want = {
            (pool, comb): ts(utc(F_POST) - timedelta(minutes=want_m[pool]))
            for pool, comb in RF.keys()
        }
        rows = rule_2(day, cp, lag, PLACE=place, QUINELLA=quinella)
        assert stamps_of(rows, RF.race_id) == want, cp
        points = checkpoints.DayCheckpoints(
            day, lag=lag, rule=2, pool_lags={"PLACE": place, "QUINELLA": quinella}
        )
        assert stamps_of(points.rows(cp), RF.race_id) == want, cp


def boards_by_pool(races: tuple[Race, ...]) -> dict[tuple[str, str], dict[datetime, set[str]]]:
    """(race_id, pool) -> stamp -> the pool's combinations at that stamp, `__pool__` included,
    over the captures with a post (every price of these fixtures is set)."""
    out: dict[tuple[str, str], dict[datetime, set[str]]] = {}
    for race in races:
        for capture in race.captures:
            if capture.no_post:
                continue
            for pool, comb in race.keys_of(capture.stamp):
                out.setdefault((race.race_id, pool), {}).setdefault(utc(capture.stamp), set())
                out[(race.race_id, pool)][utc(capture.stamp)].add(comb)
    return out


def test_rule_2_is_one_stamp_per_pool_the_latest_out_by_the_decision() -> None:
    """Every race of the day at every checkpoint but open: per (race, pool) exactly the rows of
    the latest stamp out by the decision time (stamp + lag_s <= d) and not post-close, or none."""
    races = (*DAY_RACES, RS, RF, RG)
    day = day_frame(races)
    boards = boards_by_pool(races)
    posts = {race.race_id: race.post_utc for race in races}
    for lag in (LAG_0, LAG_60, LAG_210):
        points = checkpoints.DayCheckpoints(day, lag=lag, rule=2)
        for cp in CHECKPOINTS:
            if cp == "open":
                continue
            rows = points.rows(cp)
            assert list(rows.columns) == list(day.columns), cp
            for race in races:
                post = posts[race.race_id]
                at = (
                    post - timedelta(minutes=MINUTES[cp])
                    if cp in MINUTES
                    else {"eve": MIDNIGHT, "morning": NINE}[cp]
                )
                want: dict[tuple[str, str], pd.Timestamp] = {}
                for (race_id, pool), stamps in boards.items():
                    if race_id != race.race_id:
                        continue
                    ok = [
                        s
                        for s in stamps
                        if s + timedelta(seconds=lag.lag_s) <= at
                        and s <= post - timedelta(minutes=lag.post_close_min)
                    ]
                    if ok:
                        chosen = max(ok)
                        want |= {(pool, comb): ts(chosen) for comb in stamps[chosen]}
                assert stamps_of(rows, race.race_id) == want, (lag, cp, race.race_id)


def test_rule_1_is_the_default_and_rule_2_leaves_open_as_it_is() -> None:
    assert tuple(checkpoints.RULES) == (1, 2)
    day = day_frame((*DAY_RACES, RS, RF, RG))
    for lag in (LAG_3, LAG_210):
        for cp in CHECKPOINTS:
            default = checkpoints.checkpoint_rows(day, checkpoint=cp, lag=lag)
            pd.testing.assert_frame_equal(
                default, checkpoints.checkpoint_rows(day, checkpoint=cp, lag=lag, rule=1)
            )
            pd.testing.assert_frame_equal(
                default, checkpoints.DayCheckpoints(day, lag=lag, rule=1).rows(cp)
            )
        # open is each pool's first board under either rule (the same rows in the day's order)
        old = checkpoints.checkpoint_rows(day, checkpoint="open", lag=lag)
        new = checkpoints.checkpoint_rows(day, checkpoint="open", lag=lag, rule=2)
        pd.testing.assert_frame_equal(old.reset_index(drop=True), new.reset_index(drop=True))
    for rule in (0, 3):
        with pytest.raises(ValueError):
            checkpoints.checkpoint_rows(day, checkpoint="t3", lag=LAG_3, rule=rule)
