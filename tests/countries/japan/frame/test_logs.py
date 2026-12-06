"""Ticket #902: the T-3 and T-2 blocks from our own odds logs, `log_t3`, `log_t2` and `log_pairs`.

Contract pinned here (the coder follows it):

- `frame/blocks/logs.py` declares, in `blocks.registry()`, the `runners` blocks `log_t3` and
  `log_t2` and the `pairs` block `log_pairs` (key ('race_id', 'pool', 'pair', 'checkpoint'), like
  `pairs_board`), each with rule 'avail' and first_year 2026 (the logs start 2026-11).
- They read `<data dir>/processed/jra/odds_timeseries/<YYYY-MM-DD>.parquet` (our compacted logs,
  `logger.compact.DAY_SCHEMA`), one per spine day, and never a holdout day's file
  (`is_holdout_day` on the day, looked up at the call), even when the spine handed in names it.
- The board of a race at t<k> (k 3 and 2) is `board.snapshot.live_checkpoint(rows, race_id,
  post_utc=post, k=k, now=post)` on the day file's rows. The page clock is the row's
  `source_update_utc` (the JRA page's official as-of time, kept by compaction since #1256), else
  its snapshot_utc (docs/specs/board-at-t.md); the fixtures of #902 carry none, so theirs is the
  snapshot.
- (#1256) One official board polled twice is one board: its stamp and age come from the official
  time, the checkpoint picks it by the official time (never the capture's snapshot_utc), and its
  availability is the first fetch of that official board, not a re-poll's (each row's first fetch
  of the official page it shows; the board's `avail_utc` the latest of those).
- `log_<cp>`, per spine runner (its horse_no):
  - `log_<cp>_stamp_utc`: the page clock of the runner's WIN row on the board (its PLACE row's
    without one; an SCR row counts) - Ruling (reversible, this test-author's), as `board_<cp>`;
  - `log_<cp>_age_s`: post - that page clock, in seconds;
  - `log_<cp>_win_odds`, `_place_lo`, `_place_hi` (null where unpriced or scratched) and
    `_scratched` (the runner is in the board's `scratched`);
  - `log_<cp>_<pool>_pool_yen` for every pool of WIN, PLACE, BRACKET_QUINELLA, QUINELLA,
    QUINELLA_PLACE, FORECAST, TRIO and TIERCE, `<pool>` the pool name lower-cased (e.g.
    `log_t3_quinella_place_pool_yen`): the board's `totals[pool]`, null where the board has none;
  - `log_<cp>_avail_utc`: the latest fetched_utc among the race's rows on the board;
  - `has_log_<cp>` (int8): 1 where the runner has a WIN or PLACE row on the race's board, else 0
    with every other column null (a race or a day without a log, a race whose log starts after
    the checkpoint, a runner the log never names).
- `log_pairs`: one row per QUINELLA ('a,b', a < b) and BRACKET_QUINELLA ('x,y', x <= y) pair on a
  race's board at 't3' and 't2', by the same rule (the board's `quinella` and `bracket`), with
  `pairs_board`'s non-label columns and nothing else: `stamp_utc` (the pair row's page clock),
  `avail_utc` (the latest fetched_utc of the rows used; in these fixtures each capture's pair
  pages are its last fetch, so this is also the pair row's own), `age_s` (post - stamp_utc: the
  ticket's age, a Ruling, reversible), `odds`, `pool_yen` (the board's total of the pair's pool).
  A QUINELLA pair naming a runner scratched on that board is absent or has null odds (not
  pinned which).
- The dictionary (`Block.columns()`) is exactly the file: the dtype written, kinds key / feature /
  avail / has, no label.

All data is synthetic, written under tmp_path (HORSETRACK_DATA_DIR points there); the holdout days
are a stand-in for `is_holdout_day`. Expected values are worked out by hand from the capture tables
below, and also checked against `live_checkpoint` on the file's own rows.

Ticket #1258 versions the selection rule. `logs.blocks(*, rule)` gives `log_t3`, `log_t2` and
`log_pairs` (the same names) under rule 1 or 2; the registry's are rule 2's. Everything above is
rule 1, kept for frozen studies, and the tests above pin it (`hold` puts `logs.blocks(rule=1)` in
the registry's place). Rule 2, the live board at the fixed decision d = post - k min:
- Only rows fetched at or before d are read. Per pool, the board is the latest official page (its
  page clock) whose first fetch is at or before d, and only that page's rows (a runner the page
  does not show has no price there, never one from an older page); its availability is that
  first fetch.
- `log_<cp>`: `stamp_utc` and `age_s` (d - stamp, seconds) are the race's WIN page's; `win_odds`
  from the WIN page, `place_lo`/`place_hi` from the PLACE page; and, as `board_<cp>` under rule 2,
  `_win_avail_utc` (the WIN page's first fetch), `_place_stamp_utc`, `_place_age_s` and
  `_place_avail_utc` (the PLACE page's). `_avail_utc` is the latest availability of the boards
  used, so at or before d.
- `log_pairs`: each pair's `stamp_utc` is its pool's page's, `age_s` d - that stamp, `avail_utc`
  at or before d.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import live_checkpoint, live_checkpoint_by_stamp
from horsetrack.countries.japan.logger.compact import DAY_SCHEMA

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import spine as spine_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import block_file, frame_dir

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.blocks import logs as logs_block

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

REGISTERED = logs_block.BLOCKS  # the registry's log blocks, as imported (#1258: rule 2's)
YEAR = 2026
KEYS = ("race_id", "horse_id")
CPS = {"t3": 3, "t2": 2}
RUNNER_BLOCKS = tuple(f"log_{cp}" for cp in CPS)
PAIRS = "log_pairs"
LOG_BLOCKS = (*RUNNER_BLOCKS, PAIRS)
POOL_TOTAL = "__pool__"
WIN, PLACE, WIDE, QN, BQ = "WIN", "PLACE", "QUINELLA_PLACE", "QUINELLA", "BRACKET_QUINELLA"
TOTAL_POOLS = (WIN, PLACE, BQ, QN, WIDE, "FORECAST", "TRIO", "TIERCE")
POOL_BASE = {
    WIN: 1_000_000,
    PLACE: 400_000,
    BQ: 300_000,
    QN: 2_500_000,
    WIDE: 1_800_000,
    "FORECAST": 2_200_000,
    "TRIO": 3_100_000,
    "TIERCE": 5_300_000,
}
PRICE_SUFFIXES = ("stamp_utc", "age_s", "win_odds", "place_lo", "place_hi", "scratched")
PAIR_KEY = ("race_id", "pool", "pair", "checkpoint")
PAIR_COLUMNS = (*PAIR_KEY, "stamp_utc", "avail_utc", "age_s", "odds", "pool_yen")
LATE_S = 150  # a capture in `late` is fetched this much after its page clock (past the post)


def pool_column(cp: str, pool: str) -> str:
    return f"log_{cp}_{pool.lower()}_pool_yen"


def value_columns(cp: str) -> list[str]:
    """Every column of log_<cp> but the keys and the has flag."""
    return [
        *(f"log_{cp}_{s}" for s in PRICE_SUFFIXES),
        *(pool_column(cp, p) for p in TOTAL_POOLS),
        f"log_{cp}_avail_utc",
    ]


# ---------------------------------------------------------------------------------------------
# The synthetic logs
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Log:
    race_id: str
    post: str  # post_time_local, JST wall clock (the card's and the day file's post_utc)
    horses: tuple[str, ...]  # horse_ids in the log; horse_no is the position + 1
    captures: tuple[int, ...]  # each capture's page clock, seconds from the post (negative: before)
    fetch: tuple[tuple[str, int], ...]  # (pool, seconds from the page clock to that page's fetch)
    late: tuple[int, ...] = ()  # capture indexes fetched LATE_S later still (after the post)
    scratched_from: tuple[tuple[int, int], ...] = ()  # (horse_no, first SCR capture index)
    no_total: tuple[tuple[str, int], ...] = ()  # (pool, capture index) without a __pool__ row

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

    @property
    def pools(self) -> tuple[str, ...]:
        """The pools the log has a page (and a __pool__ row) for."""
        return tuple(p for p, _ in self.fetch)

    def snap(self, i: int) -> datetime:
        return self.post_utc + timedelta(seconds=self.captures[i])

    def fetched(self, i: int, pool: str) -> datetime:
        late = LATE_S if i in self.late else 0
        return self.snap(i) + timedelta(seconds=dict(self.fetch)[pool] + late)

    def scratched(self, horse_no: int, i: int) -> bool:
        return any(h == horse_no and i >= k for h, k in self.scratched_from)

    def qn_pairs(self) -> list[tuple[int, int]]:
        return [(a, b) for a in self.nos for b in self.nos if a < b]

    def bq_pairs(self) -> list[tuple[int, int]]:
        brackets = Counter((h + 1) // 2 for h in self.nos)  # runners.bracket in frame_synth
        out = []
        for x in sorted(brackets):
            for y in sorted(brackets):
                if x < y or (x == y and brackets[x] > 1):
                    out.append((x, y))
        return out


def win_odds(log: Log, h: int, i: int) -> float:
    return round(1.5 + 2.0 * h + 0.1 * i + 0.01 * log.race_no + 0.001 * log.day.day, 3)


def place_odds(log: Log, h: int, i: int) -> tuple[float, float]:
    lo = round(1.0 + 0.3 * h + 0.01 * i + 0.001 * log.race_no, 3)
    return lo, round(lo + 0.4 + 0.1 * h, 3)


def wide_odds(log: Log, a: int, b: int, i: int) -> tuple[float, float]:
    lo = round(2.0 + a + b + 0.1 * i + 0.01 * log.race_no, 2)
    return lo, round(lo + 1.5, 2)


def qn_odds(log: Log, a: int, b: int, i: int) -> float:
    return round(4.0 + a + 2 * b + 0.1 * i + 0.01 * log.race_no, 2)


def bq_odds(log: Log, x: int, y: int, i: int) -> float:
    return round(6.0 + x + 1.5 * y + 0.1 * i + 0.01 * log.race_no, 2)


def pool_total(log: Log, pool: str, i: int) -> float:
    return float(POOL_BASE[pool] + 10_000 * i + 100 * log.race_no + 10 * log.day.day)


_ALL_PAGES = (
    (WIN, 2),
    (WIDE, 4),
    ("FORECAST", 5),
    ("TRIO", 6),
    ("TIERCE", 7),
    (BQ, 11),
    (PLACE, 11),
    (QN, 11),
)

# 2026-11-14, post 15:40 JST = 06:40Z. Horse 4 is scratched from capture 1. Capture 3's page clock
# is post - 3 min exactly; capture 5's (post - 2 min exactly) is fetched only after the post;
# capture 6 is fetched before the post but its page clock is past both checkpoints.
LA = Log(
    "jra:2026-11-14:TOK:11",
    "15:40",
    ("2023100111", "2023100112", "2023100113", "2023100114", "2023100115"),
    (-1200, -360, -210, -180, -160, -120, -60, 60),
    _ALL_PAGES,
    late=(5,),
    scratched_from=((4, 1),),
)
# 2026-11-14, post 16:20 JST = 07:20Z. No TRIO or TIERCE pool; capture 2 has no FORECAST total;
# capture 3 (post - 110 s) is fetched before the post, its page clock past T-2.
LB = Log(
    "jra:2026-11-14:TOK:12",
    "16:20",
    ("2023100121", "2023100122", "2023100123"),
    (-600, -300, -150, -110),
    ((WIN, 1), (WIDE, 2), ("FORECAST", 3), (BQ, 6), (PLACE, 6), (QN, 6)),
    no_total=(("FORECAST", 2),),
)
# 2026-11-14, post 10:05 JST = 01:05Z: the log starts at post - 150 s, after T-3
LC = Log(
    "jra:2026-11-14:NAK:01",
    "10:05",
    ("2023200011", "2023200012", "2023200013"),
    (-150, -30),
    (
        (WIN, 4),
        (WIDE, 5),
        ("FORECAST", 5),
        ("TRIO", 5),
        ("TIERCE", 5),
        (BQ, 8),
        (PLACE, 8),
        (QN, 8),
    ),
)
# 2026-11-15 (its own day file), post 10:05 JST = 01:05Z. Horse 2 is scratched from capture 1.
LF = Log(
    "jra:2026-11-15:TOK:01",
    "10:05",
    ("2023500011", "2023500012", "2023500013", "2023500014"),
    (-240, -130, -30),
    (
        (WIN, 3),
        (WIDE, 4),
        ("FORECAST", 5),
        ("TRIO", 5),
        ("TIERCE", 6),
        (BQ, 7),
        (PLACE, 7),
        (QN, 7),
    ),
    scratched_from=((2, 1),),
)
LOGS = (LA, LB, LC, LF)
BY_RACE = {log.race_id: log for log in LOGS}
# a day the holdout stand-in holds, with its own day file
LH = Log(
    "jra:2026-11-22:TOK:11",
    "15:40",
    ("2023900111", "2023900112"),
    (-300, -150),
    ((WIN, 1), (BQ, 2), (PLACE, 2), (QN, 2)),
)

# cp -> race -> the capture index of the race's board, worked out by hand (None: no board)
BOARD: dict[str, dict[str, int | None]] = {
    "t3": {LA.race_id: 3, LB.race_id: 1, LC.race_id: None, LF.race_id: 0},
    "t2": {LA.race_id: 4, LB.race_id: 2, LC.race_id: 0, LF.race_id: 1},
}
# (cp, race, pool) -> the capture of the pool total where it is not the board's capture
TOTAL_FROM = {("t2", LB.race_id, "FORECAST"): 1}

# Spine runners no log carries: LF's horse 5 (on the card, in no row), NAK:02 (on the card, no
# rows in a logged day's file), and 2026-11-21 (a spine day with no day file).
LF_EXTRA = Runner(LF.race_id, "2023500015", 5)
RE = Race("jra:2026-11-14:NAK:02", "10:35")
RE_RUNNERS = (Runner(RE.race_id, "2023200021", 1), Runner(RE.race_id, "2023200022", 2))
RG = Race("jra:2026-11-21:TOK:01", "10:05")
RG_RUNNERS = (Runner(RG.race_id, "2023700011", 1), Runner(RG.race_id, "2023700012", 2))
UNLOGGED = {
    (LF.race_id, LF_EXTRA.horse_id),
    *((r.race_id, r.horse_id) for r in (*RE_RUNNERS, *RG_RUNNERS)),
}


def log_rows(log: Log) -> list[dict]:
    """Every row of `log`'s captures, in `logger.compact.DAY_SCHEMA`'s columns."""
    post = log.post_utc
    rows = []
    for i in range(len(log.captures)):

        def base(pool: str, combination: str, i: int = i) -> dict:
            fetched = log.fetched(i, pool)
            return {
                "race_id": log.race_id,
                "venue": fs.venue_of(log.race_id),
                "race_no": log.race_no,
                "pool": pool,
                "combination": combination,
                "snapshot_utc": log.snap(i),
                "fetched_utc": fetched,
                "post_utc": post,
                "minutes_to_post": (post - fetched).total_seconds() / 60,
                "odds": None,
                "odds_hi": None,
                "investment": None,
                "status_raw": None,
                "is_final_capture": False,
                "dividend": None,
                "is_refund": None,
                "is_final_state": False,
            }

        for h in log.nos:
            if log.scratched(h, i):
                rows.append(base(WIN, str(h)) | {"status_raw": "SCR"})
                rows.append(base(PLACE, str(h)) | {"status_raw": "SCR"})
                continue
            lo, hi = place_odds(log, h, i)
            rows.append(base(WIN, str(h)) | {"odds": win_odds(log, h, i)})
            rows.append(base(PLACE, str(h)) | {"odds": lo, "odds_hi": hi})
        for a, b in log.qn_pairs():  # a scratched runner's pairs keep their logged prices
            lo, hi = wide_odds(log, a, b, i)
            if WIDE in log.pools:
                rows.append(base(WIDE, f"{a},{b}") | {"odds": lo, "odds_hi": hi})
            rows.append(base(QN, f"{a},{b}") | {"odds": qn_odds(log, a, b, i)})
        for x, y in log.bq_pairs():
            rows.append(base(BQ, f"{x},{y}") | {"odds": bq_odds(log, x, y, i)})
        for pool in log.pools:
            if (pool, i) in log.no_total:
                continue
            rows.append(base(pool, POOL_TOTAL) | {"investment": pool_total(log, pool, i)})
    return rows


def day_path(data: Path, day: date) -> Path:
    return data / "processed" / "jra" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def write_days(data: Path, logs: tuple[Log, ...]) -> None:
    for day in sorted({log.day for log in logs}):
        rows = [r for log in logs if log.day == day for r in log_rows(log)]
        rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
        path = day_path(data, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=DAY_SCHEMA), path)


def file_rows(data: Path, day: date) -> list[dict]:
    """The day file's rows as dicts, read back: the same rows the blocks read."""
    return pq.read_table(day_path(data, day)).to_pylist()


def store_of(logs: tuple[Log, ...] = LOGS) -> tuple[list[Race], list[Runner]]:
    races = [Race(log.race_id, log.post) for log in logs] + [RE, RG]
    runners = [Runner(log.race_id, h, n) for log in logs for n, h in enumerate(log.horses, 1)]
    return races, runners + [LF_EXTRA, *RE_RUNNERS, *RG_RUNNERS]


def world(data: Path, logs: tuple[Log, ...] = LOGS) -> None:
    fs.write_store(data, *store_of(logs))
    write_days(data, logs)


def hold(monkeypatch: pytest.MonkeyPatch, held: frozenset[date]) -> list[date]:
    """Make exactly `held` the holdout days, for the store reader and the log blocks alike; and
    (#1258) put rule 1's blocks, which the tests of #902 and #1256 pin, in the registry's place."""
    asked = fs.stand_in(monkeypatch, held)
    monkeypatch.setattr(logs_block, "is_holdout_day", holdout_module.is_holdout_day, raising=False)
    monkeypatch.setattr(logs_block, "BLOCKS", tuple(logs_block.blocks(rule=1)))
    return asked


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    world(root)
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def read_block(name: str) -> list[dict]:
    return fs.plain_rows(pq.read_table(frame_dir() / block_file(block_of(name), YEAR)))


def built(data: Path) -> dict[str, dict[tuple, dict]]:
    """Build the log blocks of YEAR; runner block -> (race_id, horse_id) -> row, and PAIRS ->
    pair key -> row (a key held twice fails)."""
    for name in LOG_BLOCKS:
        block_of(name)
    build_year(YEAR, blocks=list(LOG_BLOCKS))
    races, runners = store_of()
    keys = [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(races, runners, YEAR)]
    out: dict[str, dict[tuple, dict]] = {}
    for name in RUNNER_BLOCKS:
        rows = read_block(name)
        assert [(r["race_id"], r["horse_id"]) for r in rows] == keys, name
        out[name] = {(r["race_id"], r["horse_id"]): r for r in rows}
    pairs = read_block(PAIRS)
    counted = Counter(tuple(r[k] for k in PAIR_KEY) for r in pairs)
    assert all(n == 1 for n in counted.values()), [k for k, n in counted.items() if n > 1]
    out[PAIRS] = {tuple(r[k] for k in PAIR_KEY): r for r in pairs}
    return out


def missing(value: object) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def utc_of(value: object) -> datetime:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.to_pydatetime()


def col(row: dict, cp: str, suffix: str) -> object:
    return row[f"log_{cp}_{suffix}"]


def horse_no_of(race_id: str, horse_id: str) -> int:
    return BY_RACE[race_id].horses.index(horse_id) + 1


def expected_runner(log: Log, h: int, cp: str) -> dict | None:
    """The runner's log_<cp> values from the capture tables and the price formulas."""
    i = BOARD[cp][log.race_id]
    if i is None:
        return None
    scr = log.scratched(h, i)
    lo, hi = place_odds(log, h, i)
    out: dict[str, object] = {
        "stamp_utc": log.snap(i),
        "age_s": float(-log.captures[i]),
        "win_odds": None if scr else win_odds(log, h, i),
        "place_lo": None if scr else lo,
        "place_hi": None if scr else hi,
        "scratched": scr,
        # every page of capture i is on the board; the older totals were fetched before them
        "avail_utc": max(log.fetched(i, pool) for pool in log.pools),
    }
    for pool in TOTAL_POOLS:
        at = TOTAL_FROM.get((cp, log.race_id, pool), i)
        out[pool_column(cp, pool)] = pool_total(log, pool, at) if pool in log.pools else None
    return out


def check_runner(row: dict, want: dict | None, cp: str, label: object) -> None:
    flag = row[f"has_log_{cp}"]
    if want is None:
        assert flag == 0, label
        for name in value_columns(cp):
            assert missing(row[name]), (label, name, row[name])
        return
    assert flag == 1, label
    assert utc_of(col(row, cp, "stamp_utc")) == want["stamp_utc"], label
    assert utc_of(col(row, cp, "avail_utc")) == want["avail_utc"], label
    assert col(row, cp, "age_s") == pytest.approx(want["age_s"], abs=1e-6), label
    assert bool(col(row, cp, "scratched")) is want["scratched"], label
    for suffix in ("win_odds", "place_lo", "place_hi"):
        got = col(row, cp, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert got == pytest.approx(want[suffix], rel=1e-6), (label, suffix, got)
    for pool in TOTAL_POOLS:
        name = pool_column(cp, pool)
        if want[name] is None:
            assert missing(row[name]), (label, name, row[name])
        else:
            assert row[name] == pytest.approx(want[name]), (label, name, row[name])


def check_runners(rows: dict[str, dict[tuple, dict]]) -> None:
    for cp in CPS:
        for (race_id, horse_id), row in rows[f"log_{cp}"].items():
            label = (cp, race_id, horse_id)
            if (race_id, horse_id) in UNLOGGED:
                check_runner(row, None, cp, label)
                continue
            log = BY_RACE[race_id]
            check_runner(row, expected_runner(log, horse_no_of(race_id, horse_id), cp), cp, label)


def expected_pairs() -> tuple[dict[tuple, dict], set[tuple]]:
    """The log_pairs rows by key from the capture tables, and the keys of QUINELLA pairs naming a
    runner scratched on that board (absent or with null odds)."""
    want: dict[tuple, dict] = {}
    dropped: set[tuple] = set()
    for log in LOGS:
        for cp in CPS:
            i = BOARD[cp][log.race_id]
            if i is None:
                continue
            for pool, pairs, price in (
                (QN, log.qn_pairs(), qn_odds),
                (BQ, log.bq_pairs(), bq_odds),
            ):
                for a, b in pairs:
                    key = (log.race_id, pool, f"{a},{b}", cp)
                    if pool == QN and (log.scratched(a, i) or log.scratched(b, i)):
                        dropped.add(key)
                        continue
                    want[key] = {
                        "stamp_utc": log.snap(i),
                        "avail_utc": log.fetched(i, pool),
                        "age_s": float(-log.captures[i]),
                        "odds": price(log, a, b, i),
                        "pool_yen": pool_total(log, pool, i),
                    }
    return want, dropped


def check_pairs(rows: dict[tuple, dict]) -> None:
    want, dropped = expected_pairs()
    priced = {k for k, r in rows.items() if not missing(r["odds"])}
    assert priced == set(want), (sorted(priced - set(want)), sorted(set(want) - priced))
    for key, row in rows.items():
        if key in dropped:
            assert missing(row["odds"]), key
            continue
        assert key in want, key
        expected = want[key]
        assert utc_of(row["stamp_utc"]) == expected["stamp_utc"], key
        assert utc_of(row["avail_utc"]) == expected["avail_utc"], key
        assert row["age_s"] == pytest.approx(expected["age_s"], abs=1e-6), key
        assert row["odds"] == pytest.approx(expected["odds"], rel=1e-6), key
        assert row["pool_yen"] == pytest.approx(expected["pool_yen"]), key


# ---------------------------------------------------------------------------------------------
# DoD: t3 and t2 equal live_checkpoint on the same rows
# ---------------------------------------------------------------------------------------------


def test_t3_and_t2_equal_live_checkpoint_on_the_same_rows(data: Path) -> None:
    found = frame_blocks.registry()
    for name in RUNNER_BLOCKS:
        assert (found[name].panel, found[name].rule) == ("runners", "avail"), name
    rows = built(data)
    check_runners(rows)  # the hand-worked boards
    for log in LOGS:
        same_rows = file_rows(data, log.day)
        for cp, k in CPS.items():
            board = live_checkpoint(
                same_rows, log.race_id, post_utc=log.post_utc, k=k, now=log.post_utc
            )
            assert (board is None) is (BOARD[cp][log.race_id] is None), (cp, log.race_id)
            for h, horse_id in enumerate(log.horses, start=1):
                row = rows[f"log_{cp}"][(log.race_id, horse_id)]
                label = (cp, log.race_id, h)
                if board is None:
                    assert row[f"has_log_{cp}"] == 0, label
                    continue
                assert row[f"has_log_{cp}"] == 1, label
                assert bool(col(row, cp, "scratched")) is (h in board.scratched), label
                if h in board.win:
                    assert col(row, cp, "win_odds") == pytest.approx(board.win[h], rel=1e-6)
                else:
                    assert missing(col(row, cp, "win_odds")), label
                if h in board.place:
                    lo, hi = board.place[h]
                    assert col(row, cp, "place_lo") == pytest.approx(lo, rel=1e-6), label
                    assert col(row, cp, "place_hi") == pytest.approx(hi, rel=1e-6), label
                else:
                    assert missing(col(row, cp, "place_lo")), label
                    assert missing(col(row, cp, "place_hi")), label
                for pool in TOTAL_POOLS:
                    got = row[pool_column(cp, pool)]
                    if pool in board.totals:
                        assert got == pytest.approx(board.totals[pool]), (label, pool)
                    else:
                        assert missing(got), (label, pool, got)
    # by hand: TOK:11's T-3 board is the capture stamped post - 3 min exactly, its T-2 board the
    # post - 160 s one (the post - 2 min capture is fetched only after the post)
    first = (LA.race_id, LA.horses[0])
    assert utc_of(col(rows["log_t3"][first], "t3", "stamp_utc")) == fs.utc("2026-11-14T06:37:00Z")
    assert utc_of(col(rows["log_t2"][first], "t2", "stamp_utc")) == fs.utc("2026-11-14T06:37:20Z")
    assert col(rows["log_t2"][first], "t2", "win_odds") == pytest.approx(win_odds(LA, 1, 4))
    # a scratch at the checkpoint: TOK:01 of 11-15's horse 2 is priced at T-3, scratched at T-2
    two = (LF.race_id, LF.horses[1])
    assert bool(col(rows["log_t3"][two], "t3", "scratched")) is False
    assert col(rows["log_t3"][two], "t3", "win_odds") == pytest.approx(win_odds(LF, 2, 0))
    assert bool(col(rows["log_t2"][two], "t2", "scratched")) is True
    assert missing(col(rows["log_t2"][two], "t2", "win_odds"))


# ---------------------------------------------------------------------------------------------
# DoD: each board carries its real time and age
# ---------------------------------------------------------------------------------------------


def test_avail_is_the_latest_fetch_and_age_uses_the_page_clock(data: Path) -> None:
    rows = built(data)
    # (cp, race) -> (page clock, age in s, latest fetch of the rows used), by hand
    cases = {
        ("t3", LA.race_id): ("2026-11-14T06:37:00Z", 180, "2026-11-14T06:37:11Z"),
        ("t2", LA.race_id): ("2026-11-14T06:37:20Z", 160, "2026-11-14T06:37:31Z"),
        ("t3", LB.race_id): ("2026-11-14T07:15:00Z", 300, "2026-11-14T07:15:06Z"),
        ("t2", LB.race_id): ("2026-11-14T07:17:30Z", 150, "2026-11-14T07:17:36Z"),
        ("t2", LC.race_id): ("2026-11-14T01:02:30Z", 150, "2026-11-14T01:02:38Z"),
        ("t3", LF.race_id): ("2026-11-15T01:01:00Z", 240, "2026-11-15T01:01:07Z"),
        ("t2", LF.race_id): ("2026-11-15T01:02:50Z", 130, "2026-11-15T01:02:57Z"),
    }
    for (cp, race_id), (stamp, age, avail) in cases.items():
        log = BY_RACE[race_id]
        i = BOARD[cp][race_id]
        assert i is not None and log.snap(i) == fs.utc(stamp), (cp, race_id)  # the tables agree
        earliest = min(log.fetched(i, pool) for pool in log.pools)
        for h, horse_id in enumerate(log.horses, start=1):
            row = rows[f"log_{cp}"][(race_id, horse_id)]
            label = (cp, race_id, h)
            assert row[f"has_log_{cp}"] == 1, label
            # the page clock, not the fetch time; the age to the post, not to post - k
            assert utc_of(col(row, cp, "stamp_utc")) == fs.utc(stamp), label
            assert col(row, cp, "age_s") == pytest.approx(age, abs=1e-6), label
            got = utc_of(col(row, cp, "avail_utc"))
            assert got == fs.utc(avail), label
            assert got != earliest, label  # the latest fetch, not the first
    # a later fetch whose page clock is past the checkpoint is not used: TOK:12's post - 110 s
    # capture is fetched at 07:18:16Z, before the post, yet T-2's avail stays 07:17:36Z
    assert LB.fetched(3, PLACE) == fs.utc("2026-11-14T07:18:16Z")
    # every runner with a board: age is post - its stamp, avail never before its stamp
    for cp in CPS:
        for (race_id, _), row in rows[f"log_{cp}"].items():
            if row[f"has_log_{cp}"] != 1:
                continue
            stamp = utc_of(col(row, cp, "stamp_utc"))
            post = BY_RACE[race_id].post_utc
            assert col(row, cp, "age_s") == pytest.approx((post - stamp).total_seconds())
            assert utc_of(col(row, cp, "avail_utc")) > stamp
            assert utc_of(col(row, cp, "avail_utc")) <= post  # now is the post


# ---------------------------------------------------------------------------------------------
# DoD: pool totals are carried per pool (#802)
# ---------------------------------------------------------------------------------------------


def test_pool_totals_are_carried_per_pool(data: Path) -> None:
    rows = built(data)
    check_runners(rows)
    # TOK:11 at T-3: every pool's own total, eight different values
    row = rows["log_t3"][(LA.race_id, LA.horses[0])]
    values = {pool: row[pool_column("t3", pool)] for pool in TOTAL_POOLS}
    for pool, value in values.items():
        assert value == pytest.approx(pool_total(LA, pool, 3)), pool
    assert len(set(values.values())) == len(TOTAL_POOLS), values
    # at T-2 the same pools move with the capture
    row = rows["log_t2"][(LA.race_id, LA.horses[2])]
    for pool in TOTAL_POOLS:
        assert row[pool_column("t2", pool)] == pytest.approx(pool_total(LA, pool, 4)), pool
    # TOK:12 sells no TRIO or TIERCE: null; at T-2 its FORECAST total is the post - 5 min one,
    # its latest row, while the other pools come from the post - 150 s capture
    for cp in CPS:
        for horse_id in LB.horses:
            row = rows[f"log_{cp}"][(LB.race_id, horse_id)]
            assert missing(row[pool_column(cp, "TRIO")]), (cp, horse_id)
            assert missing(row[pool_column(cp, "TIERCE")]), (cp, horse_id)
    row = rows["log_t2"][(LB.race_id, LB.horses[1])]
    assert row[pool_column("t2", "FORECAST")] == pytest.approx(pool_total(LB, "FORECAST", 1))
    assert row[pool_column("t2", WIN)] == pytest.approx(pool_total(LB, WIN, 2))
    # a scratched runner's row still carries the race's pools
    row = rows["log_t3"][(LA.race_id, LA.horses[3])]
    assert bool(col(row, "t3", "scratched")) is True
    assert row[pool_column("t3", WIDE)] == pytest.approx(pool_total(LA, WIDE, 3))


# ---------------------------------------------------------------------------------------------
# DoD: unlogged races have has_ 0
# ---------------------------------------------------------------------------------------------


def test_races_without_a_log_have_has_zero(data: Path) -> None:
    rows = built(data)
    # a runner the log never names, a logged day's race without rows, a day without a file
    for key in UNLOGGED:
        for cp in CPS:
            row = rows[f"log_{cp}"][key]
            assert row[f"has_log_{cp}"] == 0, (cp, key)
            assert all(missing(row[name]) for name in value_columns(cp)), (cp, key)
    # NAK:01's log starts at post - 150 s: no T-3 board, a T-2 one
    for horse_id in LC.horses:
        t3 = rows["log_t3"][(LC.race_id, horse_id)]
        assert t3["has_log_t3"] == 0, horse_id
        assert all(missing(t3[name]) for name in value_columns("t3")), horse_id
        assert rows["log_t2"][(LC.race_id, horse_id)]["has_log_t2"] == 1, horse_id
    # every logged runner of a race with a board has 1, its scratched runners included
    for cp in CPS:
        flags = Counter(row[f"has_log_{cp}"] for row in rows[f"log_{cp}"].values())
        on_board = sum(len(log.horses) for log in LOGS if BOARD[cp][log.race_id] is not None)
        assert flags[1] == on_board, (cp, flags)
        assert set(flags) <= {0, 1}, (cp, flags)
    assert rows["log_t3"][(LA.race_id, LA.horses[3])]["has_log_t3"] == 1
    # no pair rows for a race without a board
    races = {k[0] for k in rows[PAIRS]}
    assert RE.race_id not in races and RG.race_id not in races
    assert not {k for k in rows[PAIRS] if k[0] == LC.race_id and k[3] == "t3"}


# ---------------------------------------------------------------------------------------------
# The logged pairs (#795)
# ---------------------------------------------------------------------------------------------


def test_log_pairs_hold_quinella_and_bracket_pairs_at_t3_and_t2(data: Path) -> None:
    block = block_of(PAIRS)
    assert (block.panel, block.rule) == ("pairs", "avail")
    assert tuple(block.key) == PAIR_KEY
    rows = built(data)[PAIRS]
    assert {k[3] for k in rows} == set(CPS)
    assert {k[1] for k in rows} == {QN, BQ}
    check_pairs(rows)  # the hand-worked boards
    # the same rule: every priced pair is live_checkpoint's on the file's rows
    for log in LOGS:
        same_rows = file_rows(data, log.day)
        for cp, k in CPS.items():
            board = live_checkpoint(
                same_rows, log.race_id, post_utc=log.post_utc, k=k, now=log.post_utc
            )
            mine = {
                (key[1], key[2]): row
                for key, row in rows.items()
                if key[0] == log.race_id and key[3] == cp and not missing(row["odds"])
            }
            if board is None:
                assert not mine, (cp, log.race_id)
                continue
            want = {(QN, f"{a},{b}"): v for (a, b), v in board.quinella.items()}
            want |= {(BQ, f"{x},{y}"): v for (x, y), v in board.bracket.items()}
            assert set(mine) == set(want), (cp, log.race_id, set(mine) ^ set(want))
            for key, odds in want.items():
                assert mine[key]["odds"] == pytest.approx(odds, rel=1e-6), (cp, key)
                assert mine[key]["pool_yen"] == pytest.approx(board.totals[key[0]]), (cp, key)
    # by hand: TOK:11's horse 4 is scratched, so its Quinella pairs carry no price; its bracket
    # (2) keeps its bracket pairs, the same-bracket one '2,2' included
    for cp in CPS:
        for other in (1, 2, 3, 5):
            key = (LA.race_id, QN, f"{min(4, other)},{max(4, other)}", cp)
            assert key not in rows or missing(rows[key]["odds"]), key
        for pair in ("1,2", "2,2", "2,3"):
            assert not missing(rows[(LA.race_id, BQ, pair, cp)]["odds"]), (cp, pair)
    pick = rows[(LA.race_id, QN, "2,5", "t3")]
    assert pick["odds"] == pytest.approx(qn_odds(LA, 2, 5, 3))
    assert utc_of(pick["stamp_utc"]) == fs.utc("2026-11-14T06:37:00Z")
    assert pick["age_s"] == pytest.approx(180)
    assert pick["pool_yen"] == pytest.approx(pool_total(LA, QN, 3))
    # 11-15's horse 2 is priced at T-3 and scratched at T-2
    assert not missing(rows[(LF.race_id, QN, "1,2", "t3")]["odds"])
    key = (LF.race_id, QN, "1,2", "t2")
    assert key not in rows or missing(rows[key]["odds"])
    assert rows[(LF.race_id, BQ, "1,1", "t2")]["odds"] == pytest.approx(bq_odds(LF, 1, 1, 1))


# ---------------------------------------------------------------------------------------------
# DoD: no holdout day's log is opened (D14)
# ---------------------------------------------------------------------------------------------


class OpenSpy:
    """Records every call of the usual Parquet readers that names `target`."""

    NAMES = ((pq, "read_table"), (pq, "read_schema"), (pq, "read_metadata"), (ds, "dataset"))

    def __init__(self, monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
        self.target = target.resolve()
        self.hits: list[str] = []
        for module, name in (*self.NAMES, (pd, "read_parquet")):
            real = getattr(module, name)
            spy = self._wrap(real, f"{module.__name__}.{name}")
            monkeypatch.setattr(module, name, spy)
            if getattr(logs_block, name, None) is real:  # imported by name
                monkeypatch.setattr(logs_block, name, spy)

    def _names(self, value: object) -> bool:
        if isinstance(value, (str, os.PathLike)):
            try:
                return Path(value).resolve() == self.target
            except (OSError, ValueError):
                return False
        if isinstance(value, (list, tuple)):
            return any(self._names(v) for v in value)
        return False

    def _wrap(self, real, label: str):
        def spy(*args, **kwargs):
            if any(self._names(v) for v in (*args, *kwargs.values())):
                self.hits.append(label)
            return real(*args, **kwargs)

        return spy


def test_holdout_day_logs_are_never_opened(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logs = (*LOGS, LH)
    world(data, logs)
    held_day = LH.day
    held_file = day_path(data, held_day)
    assert held_file.is_file()

    # the full spine, with the held day in it, built before the stand-in holds the day
    full_spine = spine_block.build_spine(YEAR)
    assert LH.race_id in set(full_spine["race_id"])

    hold(monkeypatch, frozenset({held_day}))
    spy = OpenSpy(monkeypatch, held_file)
    os.chmod(held_file, 0)
    try:
        if os.access(held_file, os.R_OK):  # pragma: no cover - only as root
            pytest.skip("the held day file stays readable without permissions (root)")
        rows = built(data)
        check_runners(rows)
        check_pairs(rows[PAIRS])
        for name in LOG_BLOCKS:
            record = fs.read_json(frame_dir() / "_build" / f"{name}-{YEAR}.json")
            assert held_day.isoformat() not in json.dumps(record["inputs"]), name

        # a spine that names the held day still never opens its file
        found = frame_blocks.registry()
        for cp in CPS:
            frame = found[f"log_{cp}"].build(YEAR, full_spine.copy())
            assert len(frame) == len(full_spine), cp
            held = frame.loc[frame["race_id"] == LH.race_id]
            assert len(held) == len(LH.horses), cp
            assert (held[f"has_log_{cp}"] == 0).all(), cp
            for name in value_columns(cp):
                assert held[name].isna().all(), (cp, name)
            # the development days beside it are read as before
            dev = frame.loc[frame["race_id"] == LA.race_id]
            assert (dev[f"has_log_{cp}"] == 1).all(), cp
        pairs = found[PAIRS].build(YEAR, full_spine.copy())
        assert len(pairs) > 0
        assert LH.race_id not in set(pairs["race_id"])
        assert LA.race_id in set(pairs["race_id"])
        assert spy.hits == [], spy.hits
    finally:
        os.chmod(held_file, 0o644)


# ---------------------------------------------------------------------------------------------
# The dictionary
# ---------------------------------------------------------------------------------------------

_ALIASES = {
    "double": "float64",
    "float": "float32",
    "halffloat": "float16",
    "boolean": "bool",
    "large_string": "string",
    "utf8": "string",
    "large_utf8": "string",
    "string_view": "string",
    "date32[day]": "date32",
}


def arrow_name(kind: pa.DataType) -> str:
    """A written arrow type in the declared spelling (`Column.dtype`)."""
    if pa.types.is_timestamp(kind):
        return f"timestamp[{kind.unit}, {kind.tz}]" if kind.tz else f"timestamp[{kind.unit}]"
    text = str(kind)
    return _ALIASES.get(text, text)


def declared_name(dtype: str) -> str:
    """A declared dtype in the same spelling (aliases folded; a timestamp's tz kept verbatim)."""
    text = dtype.strip()
    if text.lower().startswith("timestamp[") and text.endswith("]") and "," in text:
        unit, tz = text[len("timestamp[") : -1].split(",", 1)
        return f"timestamp[{unit.strip().lower()}, {tz.strip()}]"
    text = text.lower()
    return _ALIASES.get(text, text)


def test_describe_covers_every_built_column(data: Path) -> None:
    assert block_rule("odds_timeseries") == "avail"
    built(data)
    found = frame_blocks.registry()
    for name in LOG_BLOCKS:
        block = found[name]
        assert block.rule == "avail", name
        assert block.first_year == YEAR, name  # the logs start 2026-11
        declared = block.columns()
        schema = pq.read_schema(frame_dir() / block_file(block, YEAR))
        # the dictionary is exactly the file: same columns, same order, the dtype written
        assert [c.name for c in declared] == schema.names, name
        for column in declared:
            got = arrow_name(schema.field(column.name).type)
            assert declared_name(column.dtype) == got, (name, column.name, column.dtype, got)
            assert column.source.strip() and column.rule.strip(), (name, column.name)
            assert column.kind != "label" and not column.name.startswith("y_"), column.name
    for cp in CPS:
        name = f"log_{cp}"
        columns = {c.name: c for c in found[name].columns()}
        assert [c.name for c in found[name].columns()][:2] == list(KEYS), name
        assert set(columns) == {*KEYS, *value_columns(cp), f"has_{name}"}, sorted(columns)
        schema = pq.read_schema(frame_dir() / block_file(found[name], YEAR))
        for key in KEYS:
            assert columns[key].kind == "key", key
        assert columns[f"has_{name}"].kind == "has"
        assert pa.types.is_int8(schema.field(f"has_{name}").type)
        assert columns[f"{name}_avail_utc"].kind == "avail"
        for value in value_columns(cp):
            if value != f"{name}_avail_utc":
                assert columns[value].kind == "feature", value
        for suffix in ("stamp_utc", "avail_utc"):
            kind = schema.field(f"{name}_{suffix}").type
            assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (suffix, kind)
        numeric = ["age_s", "win_odds", "place_lo", "place_hi"]
        for column in [f"{name}_{s}" for s in numeric] + [pool_column(cp, p) for p in TOTAL_POOLS]:
            kind = schema.field(column).type
            assert pa.types.is_floating(kind) or pa.types.is_integer(kind), (column, kind)
        assert pa.types.is_boolean(schema.field(f"{name}_scratched").type), name
    pairs = {c.name: c for c in found[PAIRS].columns()}
    assert list(pairs) == [c.name for c in found[PAIRS].columns()]
    assert set(pairs) == set(PAIR_COLUMNS), sorted(pairs)
    for key in PAIR_KEY:
        assert pairs[key].kind == "key", key
    assert pairs["avail_utc"].kind == "avail"
    for value in ("stamp_utc", "age_s", "odds", "pool_yen"):
        assert pairs[value].kind == "feature", value
    schema = pq.read_schema(frame_dir() / block_file(found[PAIRS], YEAR))
    for name in ("stamp_utc", "avail_utc"):
        kind = schema.field(name).type
        assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (name, kind)


# ---------------------------------------------------------------------------------------------
# #1256: one official board polled twice is one board, aged and picked by its official time
# ---------------------------------------------------------------------------------------------

# The day file's schema with the official page time: DAY_SCHEMA once #1256 adds the column.
OFFICIAL_SCHEMA = (
    DAY_SCHEMA
    if "source_update_utc" in DAY_SCHEMA.names
    else DAY_SCHEMA.append(pa.field("source_update_utc", pa.timestamp("us", tz="UTC")))
)
OFF_DAY = date(2026, 11, 14)
OFF_RACE = "jra:2026-11-14:TOK:11"  # post 15:40 JST = 06:40Z
OFF_POST = fs.utc("2026-11-14T06:40:00Z")
OFF_HORSES = ("2024100111", "2024100112", "2024100113")
OFF_PAIR = (1, 2)
# Each page of a poll is fetched this many seconds after the poll's first fetch (WIN first, the
# Quinella page last): the board's avail_utc is the latest page of the poll it reads.
OFF_PAGE_S = {WIN: 0, PLACE: 3, QN: 5}


@dataclass(frozen=True)
class Official:
    """One official board: its page time (seconds from the post; None: the page printed none) and
    its polls, each (first fetch, snapshot_utc) in seconds from the post. Every poll of a board
    shows the same prices; `n` sets them, so boards differ."""

    n: int
    clock: int | None
    polls: tuple[tuple[int, int], ...]


def off_win(h: int, n: int) -> float:
    return round(2.0 + h + 0.5 * n, 2)


def off_place(h: int, n: int) -> tuple[float, float]:
    lo = round(1.1 + 0.1 * h + 0.05 * n, 3)
    return lo, round(lo + 0.3, 3)


def off_qn(n: int) -> float:
    return round(5.0 + 1.25 * n, 2)


def off_total(n: int) -> float:
    return float(100_000 + 1_000 * n)


def off_at(seconds: int) -> datetime:
    return OFF_POST + timedelta(seconds=seconds)


# Board A, official post - 400 s, polled twice well before T-3. Board B, official post - 200 s
# (before T-3's cutoff, post - 180 s): its first poll's pages are fetched from post - 185 s but the
# capture's snapshot_utc is post - 176 s, past the cutoff; re-polled at post - 130 s (between
# the cutoffs) and post - 65 s (past T-2). Board C, official post - 90 s (past T-2's cutoff, post
# - 120 s), fetched before the post: on neither board.
BOARD_A = Official(0, -400, ((-395, -390), (-335, -330)))
BOARD_B = Official(1, -200, ((-185, -176), (-130, -125), (-65, -60)))
BOARD_C = Official(2, -90, ((-85, -80),))
OFF_BOARDS = (BOARD_A, BOARD_B, BOARD_C)


def official_rows(boards: tuple[Official, ...] = OFF_BOARDS, race_id: str = OFF_RACE) -> list[dict]:
    """Every row of every poll, in OFFICIAL_SCHEMA's columns."""
    rows = []
    for board in boards:
        clock = None if board.clock is None else off_at(board.clock)
        for first, snap in board.polls:

            def base(
                pool: str,
                combination: str,
                first: int = first,
                snap: int = snap,
                clock: datetime | None = clock,
            ) -> dict:
                fetched = off_at(first + OFF_PAGE_S[pool])
                return {
                    "race_id": race_id,
                    "venue": fs.venue_of(race_id),
                    "race_no": fs.race_no_of(race_id),
                    "pool": pool,
                    "combination": combination,
                    "snapshot_utc": off_at(snap),
                    "fetched_utc": fetched,
                    "source_update_utc": clock,
                    "post_utc": OFF_POST,
                    "minutes_to_post": (OFF_POST - fetched).total_seconds() / 60,
                    "is_final_capture": False,
                    "is_final_state": False,
                }

            for h in range(1, len(OFF_HORSES) + 1):
                lo, hi = off_place(h, board.n)
                rows.append(base(WIN, str(h)) | {"odds": off_win(h, board.n)})
                rows.append(base(PLACE, str(h)) | {"odds": lo, "odds_hi": hi})
            rows.append(base(QN, "{},{}".format(*OFF_PAIR)) | {"odds": off_qn(board.n)})
            rows.append(base(WIN, POOL_TOTAL) | {"investment": off_total(board.n)})
    return rows


def official_spine(race_id: str = OFF_RACE) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": [race_id] * len(OFF_HORSES),
            "horse_id": list(OFF_HORSES),
            "horse_no": list(range(1, len(OFF_HORSES) + 1)),
            "race_date": [OFF_DAY] * len(OFF_HORSES),
            "post_utc": [OFF_POST] * len(OFF_HORSES),
        }
    )


@pytest.fixture
def official_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data dir whose 2026-11-14 day file holds OFF_BOARDS' polls, source_update_utc included."""
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    path = day_path(root, OFF_DAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(official_rows(), schema=OFFICIAL_SCHEMA), path)
    return root


def build_official(name: str, spine: pd.DataFrame | None = None) -> pd.DataFrame:
    """The log block `name` built in process (its declared build) on the official spine."""
    blocks = {block.name: block for block in logs_block.BLOCKS}
    return blocks[name].build(YEAR, official_spine() if spine is None else spine)


def official_runner(cp: str, spine: pd.DataFrame | None = None) -> dict[int, dict]:
    """horse_no -> the built log_<cp> row of the official race."""
    frame = build_official(f"log_{cp}", spine)
    nos = {horse_id: n for n, horse_id in enumerate(OFF_HORSES, start=1)}
    return {nos[row["horse_id"]]: row for row in frame.to_dict("records")}


def official_pair(cp: str) -> dict:
    frame = build_official(PAIRS)
    rows = [
        r
        for r in frame.to_dict("records")
        if r["race_id"] == OFF_RACE and r["pool"] == QN and r["checkpoint"] == cp
    ]
    assert [r["pair"] for r in rows] == ["{},{}".format(*OFF_PAIR)], rows
    return rows[0]


def test_a_board_polled_twice_is_one_board_stamped_and_aged_by_its_official_time(
    official_day: Path,
) -> None:
    # T-3 and T-2 both read board B (official post - 200 s); B was polled three times, with
    # snapshot_utc post - 176, - 125 and - 60 s, yet it is one board: stamp post - 200 s, age 200 s,
    # whichever poll the checkpoint saw last.
    for cp in CPS:
        rows = official_runner(cp)
        assert sorted(rows) == [1, 2, 3], (cp, rows)
        for h, row in rows.items():
            label = (cp, h)
            assert row[f"has_log_{cp}"] == 1, label
            assert utc_of(col(row, cp, "stamp_utc")) == off_at(BOARD_B.clock), label
            assert col(row, cp, "age_s") == pytest.approx(200.0, abs=1e-6), label
            assert col(row, cp, "win_odds") == pytest.approx(off_win(h, BOARD_B.n)), label
            lo, hi = off_place(h, BOARD_B.n)
            assert col(row, cp, "place_lo") == pytest.approx(lo), label
            assert col(row, cp, "place_hi") == pytest.approx(hi), label
            assert row[pool_column(cp, WIN)] == pytest.approx(off_total(BOARD_B.n)), label
        # the pair rows of the same board carry the same official stamp and age
        pair = official_pair(cp)
        assert utc_of(pair["stamp_utc"]) == off_at(BOARD_B.clock), cp
        assert pair["age_s"] == pytest.approx(200.0, abs=1e-6), cp
        assert pair["odds"] == pytest.approx(off_qn(BOARD_B.n)), cp


def test_availability_is_the_first_fetch_of_the_official_board(official_day: Path) -> None:
    # Board B's first poll fetched its pages from post - 185 s, its Quinella page last at post -
    # 180 s; the re-polls (pages fetched to post - 125 s and post - 60 s, both before the post) do
    # not move it: avail_utc is post - 180 s at T-3 and at T-2 alike, for runners and pairs.
    first = off_at(BOARD_B.polls[0][0] + max(OFF_PAGE_S.values()))
    assert first == fs.utc("2026-11-14T06:37:00Z")  # by hand
    for cp in CPS:
        for h, row in official_runner(cp).items():
            got = utc_of(col(row, cp, "avail_utc"))
            assert got == first, (cp, h, got)
        assert utc_of(official_pair(cp)["avail_utc"]) == first, cp


def test_the_checkpoint_board_is_picked_by_its_official_time(official_day: Path) -> None:
    # T-3 (cutoff post - 180 s): board B is official at post - 200 s, so it is the T-3 board, though
    # its first capture's snapshot_utc (post - 176 s) is past the cutoff; board A is older.
    t3 = official_runner("t3")
    for h, row in t3.items():
        assert col(row, "t3", "win_odds") == pytest.approx(off_win(h, BOARD_B.n)), h
        assert col(row, "t3", "win_odds") != pytest.approx(off_win(h, BOARD_A.n)), h
    # T-2 (cutoff post - 120 s): board C, official post - 90 s, is fetched before the post but is
    # official past the cutoff, so T-2 still reads board B.
    for h, row in official_runner("t2").items():
        assert col(row, "t2", "win_odds") == pytest.approx(off_win(h, BOARD_B.n)), h
        assert col(row, "t2", "win_odds") != pytest.approx(off_win(h, BOARD_C.n)), h
    # the live board on the same rows (board.snapshot.live_checkpoint, the page clock) agrees
    same_rows = file_rows(official_day, OFF_DAY)
    for cp, k in CPS.items():
        live = live_checkpoint(same_rows, OFF_RACE, post_utc=OFF_POST, k=k, now=OFF_POST)
        assert live is not None, cp
        rows = official_runner(cp)
        for h, win in live.win.items():
            assert col(rows[h], cp, "win_odds") == pytest.approx(win), (cp, h)


def test_a_row_without_an_official_time_is_clocked_by_its_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A page that printed no official time (source_update_utc null): its page clock is its
    # snapshot_utc (docs/specs/board-at-t.md, as the live board), so each poll is its own board.
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    bare = (Official(0, None, ((-255, -250),)), Official(1, None, ((-195, -190),)))
    path = day_path(root, OFF_DAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(official_rows(bare), schema=OFFICIAL_SCHEMA), path)
    rows = official_runner("t3")
    assert sorted(rows) == [1, 2, 3]
    for h, row in rows.items():
        assert row["has_log_t3"] == 1, h
        assert utc_of(col(row, "t3", "stamp_utc")) == off_at(-190), h
        assert col(row, "t3", "age_s") == pytest.approx(190.0, abs=1e-6), h
        assert utc_of(col(row, "t3", "avail_utc")) == off_at(-195 + OFF_PAGE_S[QN]), h
        assert col(row, "t3", "win_odds") == pytest.approx(off_win(h, 1)), h


# ---------------------------------------------------------------------------------------------
# #1258: rule 2, each pool's latest official page first fetched by the decision
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Page:
    """One official page of OFF_RACE: its pool, its page time (whole minutes before the post), `n`
    (its prices), its fetches (seconds from the post, the first its first fetch) and the horses
    it does not show."""

    pool: str
    clock_min: int
    n: int
    fetches: tuple[int, ...]
    lacks: tuple[int, ...] = ()

    @property
    def clock(self) -> datetime:
        return OFF_POST - timedelta(minutes=self.clock_min)


# T-3 decides at post - 180 s, T-2 at post - 120 s. The WIN page of post - 4 min is first fetched
# at post - 150 s (after T-3's decision, before T-2's) and does not show horse 3; the PLACE page
# of post - 4 min is fetched at post - 200 s (before T-3's decision); the QUINELLA page of
# post - 4 min at post - 170 s (between them).
PAGES = (
    Page(WIN, 8, 1, (-460,)),
    Page(WIN, 6, 2, (-330, -250)),
    Page(WIN, 4, 3, (-150, -100), lacks=(3,)),
    Page(PLACE, 8, 1, (-455,)),
    Page(PLACE, 6, 2, (-325,)),
    Page(PLACE, 4, 3, (-200,)),
    Page(QN, 6, 2, (-320,)),
    Page(QN, 4, 3, (-170,)),
)


def page_rows() -> list[dict]:
    rows = []
    for page in PAGES:
        for second in page.fetches:
            fetched = off_at(second)
            base = {
                "race_id": OFF_RACE,
                "venue": fs.venue_of(OFF_RACE),
                "race_no": fs.race_no_of(OFF_RACE),
                "pool": page.pool,
                "snapshot_utc": fetched,
                "fetched_utc": fetched,
                "source_update_utc": page.clock,
                "post_utc": OFF_POST,
                "minutes_to_post": (OFF_POST - fetched).total_seconds() / 60,
                "is_final_capture": False,
                "is_final_state": False,
            }
            if page.pool == QN:
                rows.append(base | {"combination": "1,2", "odds": off_qn(page.n)})
                continue
            for h in range(1, len(OFF_HORSES) + 1):
                if h in page.lacks:
                    continue
                if page.pool == WIN:
                    rows.append(base | {"combination": str(h), "odds": off_win(h, page.n)})
                else:
                    lo, hi = off_place(h, page.n)
                    rows.append(base | {"combination": str(h), "odds": lo, "odds_hi": hi})
    return rows


@pytest.fixture
def paged_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data dir whose 2026-11-14 day file holds PAGES' fetches; the registry's blocks kept."""
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    monkeypatch.setattr(logs_block, "is_holdout_day", holdout_module.is_holdout_day, raising=False)
    path = day_path(root, OFF_DAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(page_rows(), schema=OFFICIAL_SCHEMA), path)
    return root


def paged(name: str, blocks: tuple = ()) -> pd.DataFrame:
    """The log block `name` built in process on the official spine: the registered block, or the
    one of `blocks`."""
    found = {block.name: block for block in (blocks or REGISTERED)}
    return found[name].build(YEAR, official_spine())


def paged_runners(cp: str, blocks: tuple = ()) -> dict[int, dict]:
    nos = {horse_id: n for n, horse_id in enumerate(OFF_HORSES, start=1)}
    frame = paged(f"log_{cp}", blocks)
    return {nos[row["horse_id"]]: row for row in frame.to_dict("records")}


def test_rule_2_reads_each_pools_latest_page_first_fetched_by_the_decision(
    paged_day: Path,
) -> None:
    by_page = {(p.pool, p.clock_min): p for p in PAGES}
    win6, win4 = by_page[(WIN, 6)], by_page[(WIN, 4)]
    place4 = by_page[(PLACE, 4)]
    # T-3 (d = post - 180 s): the WIN page of post - 4 min is fetched only at post - 150 s, so
    # Win reads post - 6 min (first fetched post - 330 s; its re-poll does not move it); Place
    # reads its post - 4 min page, fetched at post - 200 s
    rows = paged_runners("t3")
    assert sorted(rows) == [1, 2, 3]
    for h, row in rows.items():
        label = ("t3", h)
        lo, hi = off_place(h, 3)
        assert row["has_log_t3"] == 1, label
        assert utc_of(col(row, "t3", "stamp_utc")) == win6.clock, label
        assert col(row, "t3", "age_s") == pytest.approx(180.0), label
        assert col(row, "t3", "win_odds") == pytest.approx(off_win(h, 2)), label
        assert utc_of(col(row, "t3", "win_avail_utc")) == off_at(-330), label
        assert utc_of(col(row, "t3", "place_stamp_utc")) == place4.clock, label
        assert col(row, "t3", "place_age_s") == pytest.approx(60.0), label
        assert col(row, "t3", "place_lo") == pytest.approx(lo), label
        assert col(row, "t3", "place_hi") == pytest.approx(hi), label
        assert utc_of(col(row, "t3", "place_avail_utc")) == off_at(-200), label
        assert utc_of(col(row, "t3", "avail_utc")) == off_at(-200), label
    # T-2 (d = post - 120 s): Win reads the post - 4 min page, which does not show horse 3: no
    # Win price for horse 3 (never the post - 6 min page's), its Place price and stamps stand
    rows = paged_runners("t2")
    for h, row in rows.items():
        label = ("t2", h)
        assert row["has_log_t2"] == 1, label
        assert utc_of(col(row, "t2", "stamp_utc")) == win4.clock, label
        assert col(row, "t2", "age_s") == pytest.approx(120.0), label
        if h == 3:
            assert missing(col(row, "t2", "win_odds")), label
        else:
            assert col(row, "t2", "win_odds") == pytest.approx(off_win(h, 3)), label
        assert utc_of(col(row, "t2", "win_avail_utc")) == off_at(-150), label
        assert col(row, "t2", "place_lo") == pytest.approx(off_place(h, 3)[0]), label
        assert utc_of(col(row, "t2", "avail_utc")) == off_at(-150), label
    # the pairs: T-3 the post - 6 min Quinella page (post - 4 min is fetched at post - 170 s),
    # T-2 the post - 4 min one
    frame = paged(PAIRS)
    pairs = {r["checkpoint"]: r for r in frame.to_dict("records") if r["pool"] == QN}
    assert sorted(pairs) == ["t2", "t3"], pairs
    for cp, page, age in (("t3", by_page[(QN, 6)], 180.0), ("t2", by_page[(QN, 4)], 120.0)):
        assert utc_of(pairs[cp]["stamp_utc"]) == page.clock, cp
        assert pairs[cp]["odds"] == pytest.approx(off_qn(page.n)), cp
        assert pairs[cp]["age_s"] == pytest.approx(age), cp
        assert utc_of(pairs[cp]["avail_utc"]) <= OFF_POST - timedelta(minutes=CPS[cp]), cp
    # parity with the live builder on the same rows (feature spec 2.1): `live_checkpoint_by_stamp`
    # at now = post - k names the same Win stamp, age, first fetch and prices
    same_rows = file_rows(paged_day, OFF_DAY)
    for cp, k in CPS.items():
        decided = OFF_POST - timedelta(minutes=k)
        live = live_checkpoint_by_stamp(same_rows, OFF_RACE, post_utc=OFF_POST, k=k, now=decided)
        assert live is not None, cp
        for h, row in paged_runners(cp).items():
            assert utc_of(col(row, cp, "stamp_utc")) == live.stamp_utc, (cp, h)
            assert col(row, cp, "age_s") == pytest.approx(live.age_s), (cp, h)
            assert utc_of(col(row, cp, "win_avail_utc")) == live.ready_utc, (cp, h)
            if h in live.win:
                assert col(row, cp, "win_odds") == pytest.approx(live.win[h]), (cp, h)
            else:
                assert missing(col(row, cp, "win_odds")), (cp, h)
            assert col(row, cp, "place_lo") == pytest.approx(live.place[h][0]), (cp, h)
    # rule 1 still reads what was fetched by the post: at T-3 the post - 4 min WIN page, at T-2
    # horse 3's Win price stitched from the post - 6 min page
    old = tuple(logs_block.blocks(rule=1))
    t3 = paged_runners("t3", old)
    assert col(t3[1], "t3", "win_odds") == pytest.approx(off_win(1, 3))
    t2 = paged_runners("t2", old)
    assert col(t2[3], "t2", "win_odds") == pytest.approx(off_win(3, 2))
    assert not any(f"log_t2_{s}" in t2[3] for s in ("win_avail_utc", "place_stamp_utc"))
