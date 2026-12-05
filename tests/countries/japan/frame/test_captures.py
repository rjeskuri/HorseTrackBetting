"""Ticket #899: the board capture panel from the JRA-VAN history (the long block `captures`).

Contract pinned here (the coder follows it):

- `frame.checkpoints`: `CHECKPOINTS == ('eve', 'morning', 't60', 't30', 't20', 't11', 't6')`,
  `MINUTES == {'t60': 60, 't30': 30, 't20': 20, 't11': 11, 't6': 6}` (#1199 widens both to the
  grid and makes the morning checkpoint the board at 09:00 JST; `kept_captures` and its 07:00
  JST morning kind are unchanged).
  - `kept_captures(day, *, lag)` takes a day file as a DataFrame (`logger.compact.SCHEMA` columns,
    as `pq.read_table(...).to_pandas()` gives it) and returns the rows of its kept captures, every
    row of each, with a `kind` column: 'eve' (each race's latest capture stamped before 00:00 JST
    of its race date, the date in its race_id), 'morning' (its first capture stamped at or after
    07:00 JST of that date) and 'window' (every capture stamped from post - 60 min to post -
    post_close_min, both ends included). A capture is the rows of a race sharing a snapshot_utc;
    the post is the day file's post_utc. A row stamped fewer than post_close_min minutes before
    its post is never kept.
  - `checkpoint_rows(day, *, checkpoint, lag)` returns one row per (race_id, pool, combination),
    `__pool__` rows included: for 'eve' and 'morning' the rows of that kind; for 't<k>' the latest
    non-post-close row stamped at or before post - k min. At t11 and t6 the board those rows make
    is `board.snapshot.history_checkpoint` on the same rows.
- `frame.blocks.captures`: the block `captures` in `blocks.registry()`, panel 'long', rule
  'avail', key ('race_id', 'horse_no', 'stamp_utc'). `build_year(year, blocks=['captures'])`
  writes `<data dir>/processed/japan/frame/long/captures/<YYYY>.parquet`, one row per (race_id,
  horse_no, stamp_utc) of the kept captures of the year's spine days, read from
  `<data dir>/processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet`, with horse_id (the spine's),
  kind, stamp_utc, avail_utc (stamp + lag_s), min_to_post ((post - stamp) in minutes), win_odds,
  place_lo, place_hi (float32), scratched (the WIN/PLACE row's status_raw, stripped, is 'SCR',
  '****' or '----', #1020; false otherwise) and win_pool_yen, place_pool_yen, bracket_pool_yen,
  quinella_pool_yen (the capture's `__pool__` investment of WIN, PLACE, BRACKET_QUINELLA,
  QUINELLA; null where it has none).
  The lag is `board.snapshot.load_board_lag()` (`<data dir>/reports/jravan-board-lag.json`); a
  missing file is `BoardLagUnknown` and no captures file is written; the lag file's sha256 is in
  the block's build record. A holdout day's file (`is_holdout_day` on the file name's date) is
  never opened, even when a spine handed to the block names that day.
- `load_captures(years=None, *, columns=None, before=None)` lives in `frame.blocks.captures`
  beside the block that writes the panel. `years` None reads every year built; `columns` gives
  exactly those columns; `before` (an aware datetime) keeps the rows with avail_utc <= before,
  whether or not avail_utc is among the columns.

All data is synthetic and under tmp_path (HORSETRACK_DATA_DIR points there); the lag values are
made up (D21); the holdout days are a stand-in for `is_holdout_day`.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import (
    BoardLag,
    BoardLagUnknown,
    board_at,
    history_checkpoint,
)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import captures as captures_block
from horsetrack.countries.japan.frame.blocks import spine as spine_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.mask import decision_times, mask_at
from horsetrack.countries.japan.logger.compact import SCHEMA

# isort: split
# (its own block: the module this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.frame.checkpoints import (
    CHECKPOINTS,
    MINUTES,
    checkpoint_rows,
    kept_captures,
)

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

POOL_TOTAL = "__pool__"
POOLS = ("WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA")
POOL_COLUMNS = {
    "WIN": "win_pool_yen",
    "PLACE": "place_pool_yen",
    "BRACKET_QUINELLA": "bracket_pool_yen",
    "QUINELLA": "quinella_pool_yen",
}
PANEL_COLUMNS = (
    "race_id",
    "horse_no",
    "stamp_utc",
    "horse_id",
    "kind",
    "avail_utc",
    "min_to_post",
    "win_odds",
    "place_lo",
    "place_hi",
    "scratched",
    *POOL_COLUMNS.values(),
)
FAR = datetime(2030, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------------------------
# The synthetic boards: each race's captures with the kind each one takes under post_close_min 3
# (None: not kept), worked out by hand from the ticket's rule.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    race_id: str
    post: str  # post_time_local, JST wall clock
    horses: tuple[str, ...]  # horse_ids; horse_no is the position + 1
    stamps: tuple[tuple[str, str | None], ...]  # (snapshot_utc, kind under post_close_min 3)
    scratched_from: tuple[tuple[int, str], ...] = ()  # (horse_no, first SCR stamp)
    no_pool_row: tuple[tuple[str, str], ...] = ()  # (pool, stamp) without a __pool__ row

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

    def kinds(self, dropped: frozenset[str] = frozenset()) -> dict[str, str]:
        return {s: k for s, k in self.stamps if k is not None and s not in dropped}

    def index(self, stamp: str) -> int:
        return [s for s, _ in self.stamps].index(stamp)

    def scratched(self, horse_no: int, stamp: str) -> bool:
        return any(h == horse_no and fs.utc(stamp) >= fs.utc(s) for h, s in self.scratched_from)


# post 15:40 JST = 06:40Z on 2025-03-01; 00:00 JST of the race date is 2025-02-28T15:00Z and
# 07:00 JST is 2025-02-28T22:00Z. Horse 3 is scratched from 06:12Z; the 06:20Z capture has no
# BRACKET_QUINELLA pool row.
R11 = Board(
    "jra:2025-03-01:TOK:11",
    "15:40",
    ("2021100111", "2021100112", "2021100113", "2021100114"),
    (
        ("2025-02-28T10:00Z", None),  # an earlier eve capture
        ("2025-02-28T12:30Z", "eve"),  # the latest before 00:00 JST
        ("2025-02-28T15:00Z", None),  # 00:00 JST itself: not before it
        ("2025-02-28T21:59Z", None),  # 06:59 JST
        ("2025-02-28T22:00Z", "morning"),  # 07:00 JST itself: at or after it
        ("2025-02-28T22:30Z", None),
        ("2025-03-01T05:30Z", None),  # post - 70
        ("2025-03-01T05:40Z", "window"),  # post - 60
        ("2025-03-01T05:55Z", "window"),
        ("2025-03-01T06:08Z", "window"),  # post - 32
        ("2025-03-01T06:12Z", "window"),  # post - 28
        ("2025-03-01T06:20Z", "window"),  # post - 20
        ("2025-03-01T06:29Z", "window"),  # post - 11
        ("2025-03-01T06:31Z", "window"),  # post - 9
        ("2025-03-01T06:34Z", "window"),  # post - 6
        ("2025-03-01T06:37Z", "window"),  # post - 3: kept at post_close_min 3
        ("2025-03-01T06:38Z", None),  # post - 2: post-close
        ("2025-03-01T06:39Z", None),
        ("2025-03-01T06:41Z", None),  # after the post
    ),
    scratched_from=((3, "2025-03-01T06:12Z"),),
    no_pool_row=(("BRACKET_QUINELLA", "2025-03-01T06:20Z"),),
)
# post 10:05 JST = 01:05Z
R01 = Board(
    "jra:2025-03-01:TOK:01",
    "10:05",
    ("2021100011", "2021100012", "2021100013"),
    (
        ("2025-02-28T11:00Z", "eve"),
        ("2025-02-28T22:05Z", "morning"),
        ("2025-02-28T23:30Z", None),
        ("2025-03-01T00:04Z", None),  # post - 61
        ("2025-03-01T00:05Z", "window"),  # post - 60
        ("2025-03-01T00:20Z", "window"),  # post - 45
        ("2025-03-01T00:33Z", "window"),  # post - 32
        ("2025-03-01T00:37Z", "window"),  # post - 28
        ("2025-03-01T00:44Z", "window"),  # post - 21
        ("2025-03-01T00:46Z", "window"),  # post - 19
        ("2025-03-01T00:53Z", "window"),  # post - 12
        ("2025-03-01T00:56Z", "window"),  # post - 9
        ("2025-03-01T00:58Z", "window"),  # post - 7
        ("2025-03-01T01:00Z", "window"),  # post - 5
        ("2025-03-01T01:02Z", "window"),  # post - 3
        ("2025-03-01T01:03Z", None),  # post - 2
    ),
)
# post 12:00 JST = 03:00Z; no capture before 00:00 JST
R05 = Board(
    "jra:2025-03-01:NAK:05",
    "12:00",
    ("2021200051", "2021200052"),
    (
        ("2025-02-28T23:00Z", "morning"),
        ("2025-03-01T01:00Z", None),  # post - 120
        ("2025-03-01T02:00Z", "window"),  # post - 60
        ("2025-03-01T02:30Z", "window"),  # post - 30
        ("2025-03-01T02:40Z", "window"),  # post - 20
        ("2025-03-01T02:49Z", "window"),  # post - 11
        ("2025-03-01T02:52Z", "window"),  # post - 8
        ("2025-03-01T02:54Z", "window"),  # post - 6
        ("2025-03-01T02:56Z", "window"),  # post - 4
        ("2025-03-01T02:58Z", None),  # post - 2
    ),
)
# 2024: post 14:25 JST = 05:25Z on 2024-12-28
R24 = Board(
    "jra:2024-12-28:NAK:09",
    "14:25",
    ("2020100091", "2020100092"),
    (
        ("2024-12-27T09:00Z", None),
        ("2024-12-27T12:00Z", "eve"),
        ("2024-12-27T22:00Z", "morning"),
        ("2024-12-28T04:25Z", "window"),
        ("2024-12-28T04:45Z", "window"),
        ("2024-12-28T05:10Z", "window"),
        ("2024-12-28T05:23Z", None),
    ),
)
# a day the holdout stand-in holds
RH = Board(
    "jra:2025-03-02:TOK:11",
    "15:40",
    ("2021300111", "2021300112"),
    (
        ("2025-03-01T12:00Z", "eve"),
        ("2025-03-01T22:00Z", "morning"),
        ("2025-03-02T05:40Z", "window"),
        ("2025-03-02T06:30Z", "window"),
    ),
)
DAY = date(2025, 3, 1)
DAY_BOARDS = (R11, R01, R05)
# The window captures post_close_min 8 drops beyond those post_close_min 3 drops (fewer than 8
# minutes before the post), by hand.
DROPPED_AT_8 = {
    R11.race_id: frozenset({"2025-03-01T06:34Z", "2025-03-01T06:37Z"}),
    R01.race_id: frozenset({"2025-03-01T00:58Z", "2025-03-01T01:00Z", "2025-03-01T01:02Z"}),
    R05.race_id: frozenset({"2025-03-01T02:54Z", "2025-03-01T02:56Z"}),
}
LAG_3 = BoardLag(lag_s=60, post_close_min=3)
LAG_8 = BoardLag(lag_s=60, post_close_min=8)


def win_odds(board: Board, horse_no: int, i: int) -> float:
    return round(1.5 + 2.0 * horse_no + 0.1 * i + 0.01 * board.race_no, 2)


def place_odds(board: Board, horse_no: int, i: int) -> tuple[float, float]:
    lo = round(1.0 + 0.3 * horse_no + 0.01 * i, 2)
    return lo, round(lo + 0.4 + 0.1 * horse_no, 2)


def pool_total(board: Board, pool: str, i: int) -> float:
    base = {"WIN": 1_000_000, "PLACE": 400_000, "QUINELLA": 2_500_000, "BRACKET_QUINELLA": 300_000}
    return float(base[pool] + 10_000 * i + 100 * board.race_no)


def board_rows(board: Board) -> list[dict]:
    """Every day-file row of `board`'s captures, in `logger.compact.SCHEMA`'s columns."""
    post = board.post_utc
    venue = fs.venue_of(board.race_id)
    horses = range(1, len(board.horses) + 1)
    rows = []
    for i, (text, _) in enumerate(board.stamps):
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
        }
        for h in horses:
            scr = board.scratched(h, text)
            lo, hi = place_odds(board, h, i)
            rows.append(
                base
                | {"pool": "WIN", "combination": str(h)}
                | ({"odds": None, "status_raw": "SCR"} if scr else {"odds": win_odds(board, h, i)})
            )
            rows.append(
                base
                | {"pool": "PLACE", "combination": str(h)}
                | ({"odds": None, "status_raw": "SCR"} if scr else {"odds": lo, "odds_hi": hi})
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
            total = pool_total(board, pool, i)
            rows.append(
                base
                | {"pool": pool, "combination": POOL_TOTAL, "odds": None}
                | {"investment": total}
            )
    latest: dict[tuple, datetime] = {}
    for row in rows:
        key = (row["race_id"], row["pool"], row["combination"])
        latest[key] = max(latest.get(key, row["snapshot_utc"]), row["snapshot_utc"])
    for row in rows:
        key = (row["race_id"], row["pool"], row["combination"])
        row["is_final_capture"] = row["snapshot_utc"] == latest[key]
    return rows


def day_table(boards: tuple[Board, ...], *, drop=lambda row: False) -> pa.Table:
    rows = [r for b in boards for r in board_rows(b) if not drop(r)]
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def day_frame(boards: tuple[Board, ...], *, drop=lambda row: False) -> pd.DataFrame:
    return day_table(boards, drop=drop).to_pandas()


def day_file(data: Path, day: date) -> Path:
    return data / "processed" / "jravan" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def write_day(data: Path, boards: tuple[Board, ...]) -> Path:
    days = {b.day for b in boards}
    assert len(days) == 1
    path = day_file(data, days.pop())
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(day_table(boards), path)
    return path


def write_lag(data: Path, lag: BoardLag) -> Path:
    path = data / "reports" / "jravan-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def store_of(boards: tuple[Board, ...]) -> tuple[list[Race], list[Runner]]:
    races = [Race(b.race_id, b.post) for b in boards]
    runners = [Runner(b.race_id, h, n) for b in boards for n, h in enumerate(b.horses, start=1)]
    return races, runners


def ts(value: object) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    assert stamp.tzinfo is not None, f"{value!r} is not timezone-aware"
    return stamp.tz_convert("UTC")


def missing(value: object) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def records(frame: pd.DataFrame) -> list[dict]:
    return [
        {k: (None if missing(v) else v) for k, v in row.items()} for row in frame.to_dict("records")
    ]


def captures_of(kept: pd.DataFrame, race_id: str) -> dict[pd.Timestamp, set[str]]:
    """Each kept capture's stamp -> the kinds its rows carry."""
    out: dict[pd.Timestamp, set[str]] = {}
    for row in records(kept.loc[kept["race_id"] == race_id]):
        out.setdefault(ts(row["snapshot_utc"]), set()).add(row["kind"])
    return out


def expected_captures(board: Board, dropped: frozenset[str] = frozenset()) -> dict:
    return {ts(fs.utc(s)): {k} for s, k in board.kinds(dropped).items()}


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    return root


def hold(monkeypatch: pytest.MonkeyPatch, held: frozenset[date]) -> list[date]:
    """Make exactly `held` the holdout days, for the store reader and the captures block alike."""
    asked = fs.stand_in(monkeypatch, held)
    monkeypatch.setattr(
        captures_block, "is_holdout_day", holdout_module.is_holdout_day, raising=False
    )
    return asked


def world(data: Path, lag: BoardLag | None, boards=DAY_BOARDS) -> None:
    """The jravan store, the day files of `boards` and the lag file (None: none)."""
    fs.write_store(data, *store_of(tuple(boards)))
    for day in sorted({b.day for b in boards}):
        write_day(data, tuple(b for b in boards if b.day == day))
    if lag is not None:
        write_lag(data, lag)


def panel_file(data: Path, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "long" / "captures" / f"{year}.parquet"


def build_record(data: Path, year: int) -> dict:
    return fs.read_json(data / "processed" / "japan" / "frame" / "_build" / f"captures-{year}.json")


def panel_rows(data: Path, year: int) -> list[dict]:
    return fs.plain_rows(pq.read_table(panel_file(data, year)))


def expected_keys(boards, dropped=None) -> Counter:
    """(race_id, horse_no, stamp) of every horse of every kept capture."""
    out: Counter = Counter()
    for b in boards:
        gone = (dropped or {}).get(b.race_id, frozenset())
        for stamp in b.kinds(gone):
            for n in range(1, len(b.horses) + 1):
                out[(b.race_id, n, fs.utc(stamp))] += 1
    return out


# ---------------------------------------------------------------------------------------------
# DoD: the kept captures and their times follow #792's rule
# ---------------------------------------------------------------------------------------------


def test_eve_close_morning_open_and_the_t60_to_t6_window_are_kept(data: Path) -> None:
    day = day_frame(DAY_BOARDS)
    for lag, dropped in ((LAG_3, {}), (LAG_8, DROPPED_AT_8)):
        kept = kept_captures(day, lag=lag)
        assert "kind" in kept.columns
        for board in DAY_BOARDS:
            gone = dropped.get(board.race_id, frozenset())
            assert captures_of(kept, board.race_id) == expected_captures(board, gone), (
                board.race_id,
                lag,
            )
            # a kept capture keeps every one of its rows
            for stamp in board.kinds(gone):
                at = fs.utc(stamp)
                mine = day[(day["race_id"] == board.race_id) & (day["snapshot_utc"] == at)]
                got = kept[(kept["race_id"] == board.race_id) & (kept["snapshot_utc"] == at)]
                assert sorted(zip(got["pool"], got["combination"], strict=True)) == sorted(
                    zip(mine["pool"], mine["combination"], strict=True)
                ), (board.race_id, stamp)

    # the eve checkpoint is the eve capture's rows, one per race, pool and combination; the
    # morning checkpoint (#1199) is the board at 09:00 JST (2025-03-01T00:00Z), by hand, not the
    # panel's morning kind: TOK:11's 22:30Z capture (kept by no kind), TOK:01's 23:30Z one
    morning_at_nine = {
        R11.race_id: "2025-02-28T22:30Z",
        R01.race_id: "2025-02-28T23:30Z",
        R05.race_id: "2025-02-28T23:00Z",
    }
    for checkpoint in ("eve", "morning"):
        rows = checkpoint_rows(day, checkpoint=checkpoint, lag=LAG_3)
        for board in DAY_BOARDS:
            if checkpoint == "morning":
                want = [morning_at_nine[board.race_id]]
            else:
                want = [s for s, k in board.stamps if k == checkpoint]
            mine = rows.loc[rows["race_id"] == board.race_id]
            if not want:
                assert mine.empty, (board.race_id, checkpoint)
                continue
            assert {ts(s) for s in mine["snapshot_utc"]} == {ts(fs.utc(want[0]))}
            keys = list(zip(mine["pool"], mine["combination"], strict=True))
            assert len(keys) == len(set(keys)), (board.race_id, checkpoint)
            whole = day[(day["race_id"] == board.race_id)]
            assert set(keys) == set(zip(whole["pool"], whole["combination"], strict=True))

    # the long block, under the data dir
    block = frame_blocks.registry()["captures"]
    assert (block.panel, block.rule) == ("long", "avail")
    assert tuple(block.key) == ("race_id", "horse_no", "stamp_utc")
    world(data, LAG_3)
    build_year(2025, blocks=["captures"])
    path = panel_file(data, 2025)
    assert path.is_file() and path.resolve().is_relative_to(data)
    rows = panel_rows(data, 2025)
    assert set(PANEL_COLUMNS) <= set(rows[0])
    keys = Counter((r["race_id"], r["horse_no"], r["stamp_utc"]) for r in rows)
    assert keys == expected_keys(DAY_BOARDS)
    for board in DAY_BOARDS:
        kinds = {(r["stamp_utc"], r["kind"]) for r in rows if r["race_id"] == board.race_id}
        assert kinds == {(fs.utc(s), k) for s, k in board.kinds().items()}, board.race_id


def test_post_close_captures_are_never_kept(data: Path) -> None:
    day = day_frame(DAY_BOARDS)
    # post_close_min -> the stamps kept and dropped near each post, by hand
    cases = {
        3: {
            R11.race_id: ({"2025-03-01T06:34Z", "2025-03-01T06:37Z"}, {"2025-03-01T06:38Z"}),
            R01.race_id: ({"2025-03-01T01:02Z"}, {"2025-03-01T01:03Z"}),
            R05.race_id: ({"2025-03-01T02:56Z"}, {"2025-03-01T02:58Z"}),
        },
        5: {
            R11.race_id: ({"2025-03-01T06:34Z"}, {"2025-03-01T06:37Z", "2025-03-01T06:38Z"}),
            R01.race_id: ({"2025-03-01T01:00Z"}, {"2025-03-01T01:02Z", "2025-03-01T01:03Z"}),
            R05.race_id: ({"2025-03-01T02:54Z"}, {"2025-03-01T02:56Z"}),
        },
        8: {
            R11.race_id: ({"2025-03-01T06:31Z"}, {"2025-03-01T06:34Z", "2025-03-01T06:37Z"}),
            R01.race_id: ({"2025-03-01T00:56Z"}, {"2025-03-01T00:58Z", "2025-03-01T01:02Z"}),
            R05.race_id: ({"2025-03-01T02:52Z"}, {"2025-03-01T02:54Z", "2025-03-01T02:56Z"}),
        },
    }
    for close, by_race in cases.items():
        lag = BoardLag(lag_s=60, post_close_min=close)
        kept = kept_captures(day, lag=lag)
        for board in DAY_BOARDS:
            mine = kept.loc[kept["race_id"] == board.race_id]
            stamps = {ts(s) for s in mine["snapshot_utc"]}
            keep, drop = by_race[board.race_id]
            assert {ts(fs.utc(s)) for s in keep} <= stamps, (close, board.race_id)
            assert not {ts(fs.utc(s)) for s in drop} & stamps, (close, board.race_id)
            closes = ts(board.post_utc) - pd.Timedelta(minutes=close)
            assert all(s <= closes for s in stamps), (close, board.race_id)

    # the ticket's case: lag_s 60, post_close_min 3, post 06:40Z
    world(data, LAG_3)
    build_year(2025, blocks=["captures"])
    rows = [r for r in panel_rows(data, 2025) if r["race_id"] == R11.race_id]
    at_0634 = [r for r in rows if r["stamp_utc"] == fs.utc("2025-03-01T06:34Z")]
    assert len(at_0634) == len(R11.horses)
    assert {r["avail_utc"] for r in at_0634} == {fs.utc("2025-03-01T06:35Z")}
    after = {fs.utc(s) for s in ("2025-03-01T06:38Z", "2025-03-01T06:39Z", "2025-03-01T06:41Z")}
    assert not {r["stamp_utc"] for r in rows} & after
    assert all(r["min_to_post"] >= 3 for r in panel_rows(data, 2025))


def test_avail_utc_is_stamp_plus_the_lag(data: Path) -> None:
    world(data, None)
    # (race, stamp) -> min_to_post, by hand
    minutes = {
        (R11.race_id, "2025-03-01T06:34Z"): 6.0,
        (R11.race_id, "2025-02-28T12:30Z"): 1090.0,  # 18:10 before the post
        (R01.race_id, "2025-03-01T00:05Z"): 60.0,
        (R01.race_id, "2025-02-28T11:00Z"): 845.0,  # 14:05 before the post
        (R05.race_id, "2025-02-28T23:00Z"): 240.0,
    }
    for lag in (LAG_3, BoardLag(lag_s=137, post_close_min=5), BoardLag(lag_s=0, post_close_min=3)):
        write_lag(data, lag)
        build_year(2025, blocks=["captures"])
        rows = panel_rows(data, 2025)
        dropped = {
            b.race_id: frozenset(
                s
                for s, k in b.stamps
                if k == "window" and b.post_utc - fs.utc(s) < timedelta(minutes=lag.post_close_min)
            )
            for b in DAY_BOARDS
        }
        assert Counter((r["race_id"], r["horse_no"], r["stamp_utc"]) for r in rows) == (
            expected_keys(DAY_BOARDS, dropped)
        ), lag
        posts = {b.race_id: b.post_utc for b in DAY_BOARDS}
        for r in rows:
            assert r["avail_utc"] == r["stamp_utc"] + timedelta(seconds=lag.lag_s), (lag, r)
            want = (posts[r["race_id"]] - r["stamp_utc"]).total_seconds() / 60
            assert r["min_to_post"] == pytest.approx(want, abs=1e-9), r
        for (race_id, stamp), value in minutes.items():
            got = {
                r["min_to_post"]
                for r in rows
                if (r["race_id"], r["stamp_utc"])
                == (
                    race_id,
                    fs.utc(stamp),
                )
            }
            assert got and all(g == pytest.approx(value) for g in got), (race_id, stamp, got)
    # the 06:34Z capture under lag_s 137
    write_lag(data, BoardLag(lag_s=137, post_close_min=5))
    build_year(2025, blocks=["captures"])
    at = [
        r["avail_utc"]
        for r in panel_rows(data, 2025)
        if (r["race_id"], r["stamp_utc"]) == (R11.race_id, fs.utc("2025-03-01T06:34Z"))
    ]
    assert set(at) == {datetime(2025, 3, 1, 6, 36, 17, tzinfo=timezone.utc)}
    schema = pq.read_schema(panel_file(data, 2025))
    for name in ("stamp_utc", "avail_utc"):
        kind = schema.field(name).type
        assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (name, kind)


def test_pool_totals_and_scratch_state_are_carried(data: Path) -> None:
    world(data, LAG_3)
    build_year(2025, blocks=["captures"])
    rows = panel_rows(data, 2025)
    schema = pq.read_schema(panel_file(data, 2025))
    for name in ("win_odds", "place_lo", "place_hi"):
        assert schema.field(name).type == pa.float32(), name
    boards = {b.race_id: b for b in DAY_BOARDS}
    stamp_text = {(b.race_id, fs.utc(s)): s for b in DAY_BOARDS for s, _ in b.stamps}
    scratched_seen = 0
    for r in rows:
        board = boards[r["race_id"]]
        text = stamp_text[(r["race_id"], r["stamp_utc"])]
        i = board.index(text)
        n = r["horse_no"]
        assert r["horse_id"] == board.horses[n - 1], r
        if board.scratched(n, text):
            scratched_seen += 1
            assert bool(r["scratched"]) is True, r
            assert missing(r["win_odds"]) and missing(r["place_lo"]), r
        else:
            assert bool(r["scratched"]) is False, r
            assert r["win_odds"] == pytest.approx(win_odds(board, n, i), rel=1e-6), r
            lo, hi = place_odds(board, n, i)
            assert r["place_lo"] == pytest.approx(lo, rel=1e-6), r
            assert r["place_hi"] == pytest.approx(hi, rel=1e-6), r
        for pool, column in POOL_COLUMNS.items():
            if (pool, text) in board.no_pool_row:
                assert missing(r[column]), (column, r)
            else:
                assert r[column] == pytest.approx(pool_total(board, pool, i)), (column, r)
    # horse 3 of TOK:11 at 06:12Z, 06:20Z, 06:29Z, 06:31Z, 06:34Z and 06:37Z
    assert scratched_seen == 6
    before = [
        r
        for r in rows
        if (r["race_id"], r["horse_no"], r["stamp_utc"])
        == (R11.race_id, 3, fs.utc("2025-03-01T06:08Z"))
    ]
    assert len(before) == 1 and not bool(before[0]["scratched"])
    assert before[0]["win_odds"] == pytest.approx(win_odds(R11, 3, R11.index("2025-03-01T06:08Z")))
    no_bracket = [
        r
        for r in rows
        if (r["race_id"], r["stamp_utc"]) == (R11.race_id, fs.utc("2025-03-01T06:20Z"))
    ]
    assert len(no_bracket) == 4
    assert all(missing(r["bracket_pool_yen"]) for r in no_bracket)
    assert all(not missing(r["quinella_pool_yen"]) for r in no_bracket)


# ---------------------------------------------------------------------------------------------
# DoD: t11 and t6 equal history_checkpoint; the other checkpoints
# ---------------------------------------------------------------------------------------------


def _drop_r01_horse2_win(row: dict) -> bool:
    """R01's horse 2 has no WIN row at 00:33Z and 00:53Z: its latest row there is an earlier one."""
    return (
        row["race_id"] == R01.race_id
        and (row["pool"], row["combination"]) == ("WIN", "2")
        and row["snapshot_utc"] in (fs.utc("2025-03-01T00:33Z"), fs.utc("2025-03-01T00:53Z"))
    )


def _same_board(got, want, label) -> None:
    assert (got is None) == (want is None), label
    if want is None:
        return
    for name in ("win", "place", "wide", "totals", "scratched", "quinella", "bracket"):
        assert getattr(got, name) == getattr(want, name), (label, name)


def test_checkpoint_rows_equal_history_checkpoint_at_t11_and_t6() -> None:
    table = day_table(DAY_BOARDS, drop=_drop_r01_horse2_win)
    day, same_rows = table.to_pandas(), table.to_pylist()
    lags = (
        LAG_3,
        LAG_8,
        BoardLag(lag_s=240, post_close_min=8),
        BoardLag(lag_s=0, post_close_min=0),
    )
    for lag in lags:
        for k in (11, 6):
            rows = checkpoint_rows(day, checkpoint=f"t{k}", lag=lag)
            for board in DAY_BOARDS:
                mine = rows.loc[rows["race_id"] == board.race_id]
                keys = list(zip(mine["pool"], mine["combination"], strict=True))
                assert len(keys) == len(set(keys)), (board.race_id, lag, k)
                cutoff = ts(board.post_utc) - pd.Timedelta(minutes=max(k, lag.post_close_min))
                assert all(ts(s) <= cutoff for s in mine["snapshot_utc"]), (board.race_id, lag, k)
                want = history_checkpoint(
                    same_rows, board.race_id, post_utc=board.post_utc, k=k, lag=lag
                )
                got = board_at(records(mine), board.race_id, FAR)
                _same_board(got, want, (board.race_id, lag, k))
    # by hand: NAK:05 (post 03:00Z) at t6 under post_close_min 8 is its 02:52Z capture; R01's
    # horse 2 WIN at t11 is its 00:46Z row
    rows = checkpoint_rows(day, checkpoint="t6", lag=LAG_8)
    assert {ts(s) for s in rows.loc[rows["race_id"] == R05.race_id, "snapshot_utc"]} == {
        ts(fs.utc("2025-03-01T02:52Z"))
    }
    rows = checkpoint_rows(day, checkpoint="t11", lag=LAG_3)
    pick = rows.loc[
        (rows["race_id"] == R01.race_id) & (rows["pool"] == "WIN") & (rows["combination"] == "2")
    ]
    assert [ts(s) for s in pick["snapshot_utc"]] == [ts(fs.utc("2025-03-01T00:46Z"))]


def test_t60_t30_t20_take_the_latest_row_stamped_at_or_before_post_minus_k() -> None:
    # #1199: the grid and the legacy t11 and t6 (tests/countries/japan/frame/
    # test_checkpoint_grid.py pins the grid's rules)
    grid = ("open", "eve", "morning", "t60", "t55", "t50", "t45", "t40", "t35", "t30", "t25")
    grid += ("t20", "t15", "t10", "t5", "t4", "t3", "t2", "t1")
    assert CHECKPOINTS == (*grid, "t11", "t6")
    assert MINUTES == {cp: int(cp[1:]) for cp in CHECKPOINTS if cp.startswith("t")}
    assert set(MINUTES) == {cp for cp in CHECKPOINTS if cp not in ("open", "eve", "morning")}
    day = day_frame(DAY_BOARDS, drop=_drop_r01_horse2_win)
    # checkpoint -> race -> the stamp of its rows, by hand; exceptions per (pool, combination)
    stamps = {
        "t60": {
            R11.race_id: "2025-03-01T05:40Z",
            R01.race_id: "2025-03-01T00:05Z",
            R05.race_id: "2025-03-01T02:00Z",
        },
        "t30": {
            R11.race_id: "2025-03-01T06:08Z",
            R01.race_id: "2025-03-01T00:33Z",
            R05.race_id: "2025-03-01T02:30Z",
        },
        "t20": {
            R11.race_id: "2025-03-01T06:20Z",
            R01.race_id: "2025-03-01T00:44Z",
            R05.race_id: "2025-03-01T02:40Z",
        },
    }
    exceptions = {
        ("t30", R01.race_id, "WIN", "2"): "2025-03-01T00:20Z",
        ("t20", R11.race_id, "BRACKET_QUINELLA", POOL_TOTAL): "2025-03-01T06:12Z",
    }
    for checkpoint, by_race in stamps.items():
        for lag in (LAG_3, LAG_8):
            rows = checkpoint_rows(day, checkpoint=checkpoint, lag=lag)
            for board in DAY_BOARDS:
                mine = rows.loc[rows["race_id"] == board.race_id]
                whole = day.loc[day["race_id"] == board.race_id]
                all_keys = set(zip(whole["pool"], whole["combination"], strict=True))
                got = {(r["pool"], r["combination"]): r for r in records(mine)}
                assert len(got) == len(mine), (checkpoint, board.race_id)
                assert set(got) == all_keys, (checkpoint, board.race_id)
                for (pool, combination), row in got.items():
                    stamp = exceptions.get(
                        (checkpoint, board.race_id, pool, combination), by_race[board.race_id]
                    )
                    assert ts(row["snapshot_utc"]) == ts(fs.utc(stamp)), (
                        checkpoint,
                        board.race_id,
                        pool,
                        combination,
                    )
                    source = whole.loc[
                        (whole["pool"] == pool)
                        & (whole["combination"] == combination)
                        & (whole["snapshot_utc"] == fs.utc(stamp))
                    ]
                    assert len(source) == 1
                    for name in ("odds", "odds_hi", "investment", "status_raw"):
                        a, b = row[name], records(source)[0][name]
                        assert (missing(a) and missing(b)) or a == b, (checkpoint, name, row)


# ---------------------------------------------------------------------------------------------
# DoD: no holdout day's file is opened (D14)
# ---------------------------------------------------------------------------------------------


def test_holdout_day_files_are_never_opened(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boards = (*DAY_BOARDS, RH)
    world(data, LAG_3, boards)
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
        build_year(2025, blocks=["captures"])
        rows = panel_rows(data, 2025)
        assert rows and not {r["race_id"] for r in rows} & {RH.race_id}
        assert Counter((r["race_id"], r["horse_no"], r["stamp_utc"]) for r in rows) == (
            expected_keys(DAY_BOARDS)
        )
        record = build_record(data, 2025)
        assert held_day.isoformat() not in json.dumps(record["inputs"])

        # a spine that names the held day still never opens its file
        block = frame_blocks.registry()["captures"]
        frame = block.build(2025, full_spine.copy())
        assert len(frame) > 0
        assert RH.race_id not in set(frame["race_id"])
    finally:
        os.chmod(held_file, 0o644)


# ---------------------------------------------------------------------------------------------
# The lag file: BoardLagUnknown stops the build, its sha256 is in the build record
# ---------------------------------------------------------------------------------------------


def test_a_missing_lag_file_stops_the_build(data: Path) -> None:
    world(data, None)
    with pytest.raises(BoardLagUnknown):
        build_year(2025, blocks=["captures"])
    assert not panel_file(data, 2025).exists()
    assert not (data / "processed" / "japan" / "frame" / "_build" / "captures-2025.json").exists()

    for lag in (LAG_3, BoardLag(lag_s=95, post_close_min=4)):
        path = write_lag(data, lag)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        build_year(2025, blocks=["captures"])
        assert panel_file(data, 2025).is_file()
        assert digest in fs.json_leaves(build_record(data, 2025)), lag

    (data / "reports" / "jravan-board-lag.json").unlink()
    with pytest.raises(BoardLagUnknown):
        build_year(2025, blocks=["captures"])


# ---------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------


def test_load_captures_reads_only_the_named_columns_and_filters_by_before(data: Path) -> None:
    load_captures = captures_block.load_captures
    world(data, LAG_3, (*DAY_BOARDS, R24))
    build_year(2024, blocks=["captures"])
    build_year(2025, blocks=["captures"])

    def keys(frame: pd.DataFrame) -> Counter:
        return Counter(
            (r["race_id"], int(r["horse_no"]), ts(r["stamp_utc"]).to_pydatetime())
            for r in records(frame)
        )

    everything = load_captures()
    assert set(PANEL_COLUMNS) <= set(everything.columns)
    assert keys(everything) == expected_keys((*DAY_BOARDS, R24))
    assert keys(load_captures([2024])) == expected_keys((R24,))
    assert keys(load_captures(years=[2025])) == expected_keys(DAY_BOARDS)

    for columns in (
        ["race_id", "horse_no", "win_odds"],
        ["avail_utc"],
        ["kind", "quinella_pool_yen"],
    ):
        frame = load_captures(columns=columns)
        assert set(frame.columns) == set(columns), columns
        assert len(frame) == sum(expected_keys((*DAY_BOARDS, R24)).values())

    lag = timedelta(seconds=LAG_3.lag_s)
    for before in (
        fs.utc("2025-03-01T06:35Z"),  # the avail of TOK:11's 06:34Z capture: kept
        fs.utc("2025-03-01T00:30Z"),
        fs.utc("2024-12-28T04:45Z"),  # NAK:09's 04:25Z capture is known, its 04:45Z one not
        fs.utc("2024-12-27T12:00Z"),  # before anything is known
    ):
        frame = load_captures(columns=["race_id", "horse_no", "stamp_utc"], before=before)
        assert set(frame.columns) == {"race_id", "horse_no", "stamp_utc"}, before
        want = Counter(
            {
                key: n
                for key, n in expected_keys((*DAY_BOARDS, R24)).items()
                if key[2] + lag <= before
            }
        )
        assert keys(frame) == want, before
        only_2025 = load_captures([2025], columns=["race_id", "avail_utc"], before=before)
        assert all(ts(a) <= ts(before) for a in only_2025["avail_utc"]), before
        assert set(only_2025["race_id"]) <= {b.race_id for b in DAY_BOARDS}


def test_mask_at_with_the_default_registry_ignores_the_long_captures_block(data: Path) -> None:
    """#894's `mask_at` with the default registry (no `blocks=`) on a runners frame: the long
    `captures` block shares `horse_id` with the spine, but its rows are not the frame's, so it is
    never a present block there; the call returns and the spine's columns are left as they were.
    The registry is the default discovery, read against the synthetic, empty data dir of `data`
    (a block whose columns come from a source file's schema declares only its keys and flags)."""
    assert not data.exists() or not any(data.iterdir())
    assert frame_blocks.registry()["captures"].panel == "long"
    races, runners = store_of(DAY_BOARDS)
    rows = fs.expected_spine(races, runners, DAY.year)
    assert rows and all(r["horse_id"] for r in rows)
    frame = pd.DataFrame(rows, columns=list(fs.SPINE_COLUMNS))
    frame["post_utc"] = pd.to_datetime(frame["post_utc"], utc=True)
    frame["horse_no"] = frame["horse_no"].astype("Int64")
    before = frame.copy(deep=True)

    times = [
        datetime(2025, 3, 1, 3, 0, tzinfo=timezone.utc),
        FAR,
        datetime(2000, 1, 1, tzinfo=timezone.utc),
        decision_times(frame, 6),
        decision_times(frame, 60),
    ]
    for t in times:
        label = t if isinstance(t, datetime) else "decision_times"
        out = mask_at(frame, t)
        assert list(out.columns) == list(frame.columns), label
        pd.testing.assert_frame_equal(out, before, obj=str(label))
        out = mask_at(frame, t, keep_labels=False, fill=-1.0)
        pd.testing.assert_frame_equal(out, before, obj=str(label))
    pd.testing.assert_frame_equal(frame, before)


# ---------------------------------------------------------------------------------------------
# #1020: JRA-VAN's scratch texts mark a scratch on the panel. The history day files carry a
# scratched runner's WIN and PLACE price as '****' (cancelled after sale) or '----' (cancelled
# before sale), untrimmed, never our logs' 'SCR'; '0000' (no votes) and a blank are no scratch
# (docs/specs/jravan.md; `pairs.SCRATCH_TEXTS`, docs/specs/frame.md "The pair panel").
# ---------------------------------------------------------------------------------------------

# TOK:01 with its horse 1 scratched from 00:44Z, beside TOK:11's horse 3 from 06:12Z
R01_SCR = replace(R01, scratched_from=((1, "2025-03-01T00:44Z"),))
SCR_BOARDS = (R11, R01_SCR, R05)
SCRATCHED_RUNNERS = {(R11.race_id, 3), (R01_SCR.race_id, 1)}
# R05's horse 2 has no votes ('0000', no price) on every capture: never a scratch
NO_VOTES = (R05.race_id, 2)
# status_raw text on a scratched runner's row -> whether the panel calls it scratched
SCRATCH_TEXT_CASES = (
    ("SCR", True),
    ("****", True),
    ("----", True),
    (" ****", True),
    ("**** ", True),
    ("----  ", True),
    ("  --", False),
    ("0000", False),
    (" 0000", False),
    ("    ", False),
    ("", False),
)
POOL_CASES = (("WIN", "PLACE"), ("WIN",), ("PLACE",))


def marked_rows(boards: tuple[Board, ...], text: str, pools: tuple[str, ...]) -> list[dict]:
    """`boards`' day-file rows with each scratched runner's status_raw `text` on its `pools` rows
    and blank (null, no price) on its other WIN or PLACE row; NO_VOTES' WIN and PLACE rows have
    no price and status_raw '0000'."""
    out = []
    for board in boards:
        for row in board_rows(board):
            row = dict(row)
            if row["status_raw"] == "SCR":
                row["status_raw"] = text if row["pool"] in pools else None
            if (row["race_id"], row["pool"]) in {(NO_VOTES[0], "WIN"), (NO_VOTES[0], "PLACE")}:
                if row["combination"] == str(NO_VOTES[1]):
                    row |= {"odds": None, "odds_hi": None, "status_raw": "0000"}
            out.append(row)
    out.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    return out


def runners_of(boards: tuple[Board, ...]) -> pd.DataFrame:
    rows = [
        {"race_id": b.race_id, "horse_no": n, "horse_id": h}
        for b in boards
        for n, h in enumerate(b.horses, start=1)
    ]
    return pd.DataFrame(rows).astype({"horse_no": "int64"})


def check_scratched(rows: list[dict], boards: tuple[Board, ...], marks: bool, label) -> None:
    """Every panel row's `scratched` is the board's scratch state when the text `marks` one, and
    false otherwise; with `marks`, both scratched runners show it."""
    by_id = {b.race_id: b for b in boards}
    stamp_text = {(b.race_id, fs.utc(s)): s for b in boards for s, _ in b.stamps}
    assert rows, label
    seen = set()
    for r in rows:
        board = by_id[r["race_id"]]
        stamp = ts(r["stamp_utc"]).to_pydatetime()
        n = int(r["horse_no"])
        want = marks and board.scratched(n, stamp_text[(r["race_id"], stamp)])
        assert bool(r["scratched"]) is want, (label, r["race_id"], n, stamp)
        if want:
            seen.add((r["race_id"], n))
    assert seen == (SCRATCHED_RUNNERS if marks else set()), label


def test_jravan_scratch_texts_mark_the_runner_scratched_in_panel_values() -> None:
    runners = runners_of(SCR_BOARDS)
    for text, marks in SCRATCH_TEXT_CASES:
        for pools in POOL_CASES:
            table = pa.Table.from_pylist(marked_rows(SCR_BOARDS, text, pools), schema=SCHEMA)
            out = captures_block.panel_values(table.to_pandas(), LAG_3, runners)
            check_scratched(records(out), SCR_BOARDS, marks, (text, pools))
            no_votes = out.loc[
                (out["race_id"] == NO_VOTES[0]) & (out["horse_no"] == NO_VOTES[1]), "scratched"
            ]
            assert len(no_votes) > 0 and not no_votes.astype(bool).any(), (text, pools)


def test_the_built_panel_dates_jravan_scratches(data: Path) -> None:
    """A day file whose scratches are '****' and '----': the built panel marks them from the
    first capture that shows them, and the no-votes runner never."""
    world(data, LAG_3, SCR_BOARDS)
    rows = []
    for board in SCR_BOARDS:
        text, pools = (
            (" ****", ("WIN", "PLACE")) if board.race_id == R11.race_id else ("----", ("WIN",))
        )
        rows += marked_rows((board,), text, pools)
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), day_file(data, DAY))
    build_year(2025, blocks=["captures"])
    panel = panel_rows(data, 2025)
    check_scratched(panel, SCR_BOARDS, True, "built")
    first = {}
    for r in panel:
        if r["scratched"]:
            key = (r["race_id"], r["horse_no"])
            first[key] = min(first.get(key, r["stamp_utc"]), r["stamp_utc"])
    assert first == {
        (R11.race_id, 3): fs.utc("2025-03-01T06:12Z"),
        (R01_SCR.race_id, 1): fs.utc("2025-03-01T00:44Z"),
    }
