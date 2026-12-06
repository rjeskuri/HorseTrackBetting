"""The T-3 and T-2 blocks from our own odds logs (#902, #1258, docs/specs/frame.md, "The logged
board blocks"): the runners blocks `log_t3` and `log_t2` and the pairs block `log_pairs`.
`blocks(rule=...)` gives them under one of RULES; `BLOCKS` (the registry's) are rule 2's.

Rule 2 (#1258, the live board at the fixed decision d = post - k min, as
`board.snapshot.live_checkpoint_by_stamp` builds it at now = d):
- Only rows fetched at or before d are read. Per pool, the board is
  `board.availability.board_available`'s at decision d, cutoff d to the minute, lag 0: the latest
  official page (its page clock to the minute, the stamp) whose first fetch is at or before d,
  priced (a page without a price passed over, the runners it names 'SCR' staying scratched), and
  only that page's rows (a runner the page does not show has no price there, never one from an
  older page); its availability is that first fetch. A pool read for its total alone (FORECAST,
  TRIO, TIERCE) takes its latest total out by d stamped by then.
- `log_<cp>`: `stamp_utc` and `age_s` (d - stamp, seconds) are the race's WIN page's (null without
  one); `win_odds` from the WIN page, `place_lo`/`place_hi` from the PLACE page; `scratched`;
  the pool totals, each from its own pool's page; `win_avail_utc` (the WIN page's first fetch),
  `place_stamp_utc`, `place_age_s` and `place_avail_utc` (the PLACE page's); `avail_utc`, the
  latest availability of the WIN, PLACE and pool-total pages used, so at or before d.
- `log_pairs`: each pair's `stamp_utc` is its pool's page's, `avail_utc` that page's first fetch,
  `age_s` d - stamp_utc; a Quinella pair naming a scratched runner is absent.
- The rows handed to `board_available` are first kept to the first and the last fetch of each
  (race_id, pool, combination, stamp), which leaves its answer unchanged.

Rule 1 (#902, #1256, kept for frozen studies; its first item, the reading, holds for both rules):

- Each spine day's `processed/jra/odds_timeseries/<YYYY-MM-DD>.parquet` (our compacted logs,
  `logger.compact.DAY_SCHEMA`) is read one day at a time, column-scoped and kept to the rows a
  board reads (WIN, PLACE, QUINELLA_PLACE, QUINELLA and BRACKET_QUINELLA prices and every pool's
  `__pool__` row), and never opened for a holdout day (`is_holdout_day` on the file name's date,
  looked up at the call, whatever the spine handed in names; counted `holdout_day`). A missing
  day file is counted (`missing_day_file`). The logs start 2026-11, so 2026 is the first year.
- The board of a race at t<k> (k 3 and 2) is `board.snapshot.live_checkpoint(rows, race_id,
  post_utc=post, k=k, now=post)`, post the spine's post_utc: the rows fetched by the post whose
  page clock is at or before post - k min, the latest of each price by fetch time. The page clock
  is the row's `source_update_utc` (the JRA page's official as-of time, kept by compaction since
  #1256), else its snapshot_utc (the capture's time; docs/specs/board-at-t.md), so one official
  board polled twice is one board, picked, stamped and aged by its official time. The rows handed
  to it are first kept to the latest of each (race_id, pool, combination) by fetch time among those
  rows, which leaves its board unchanged; a day file without the column (written before #1256) is
  clocked by snapshot_utc.
- Availability stays the fetch: each row the board reads is available at the first fetch of the
  official page it shows (the earliest fetched_utc, by the post, of the rows with its (race_id,
  pool, combination) and its page clock), so a re-poll of the same official board never moves it;
  the board's `avail_utc` is the latest of those over the rows it read.
- `log_<cp>`, per spine runner (its horse_no): `stamp_utc`, the page clock of its WIN row on the
  board (its PLACE row's without one); `age_s`, post - that page clock in seconds; `win_odds`,
  `place_lo`, `place_hi` (null where unpriced or scratched); `scratched` (in the board's
  `scratched`); `<pool>_pool_yen` per pool of `TOTAL_POOLS`, the board's `totals[pool]`; and
  `avail_utc`, the board's, as above. `has_log_<cp>` is 1 where the runner has a WIN or PLACE row
  on the board, else 0 with every other column null (counted `rows_without_log_<cp>`).
- `log_pairs` (key race_id, pool, pair, checkpoint): the board's `quinella` ('a,b', a < b) and
  `bracket` ('x,y', x <= y) pairs at t3 and t2, so a Quinella pair naming a scratched runner is
  absent; `stamp_utc` (the pair row's page clock), `avail_utc` (the race's board's, as above),
  `age_s` (post - stamp_utc), `odds` and `pool_yen` (the board's total of the pair's pool). No
  labels: they live on `pairs_board`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.board.availability import (
    Board,
    board_available,
    eligible,
    minute_of,
    row_available,
    stamp_of,
)
from horsetrack.countries.japan.board.snapshot import (
    BRACKET,
    PLACE,
    QUINELLA,
    WIDE,
    WIN,
    RaceBoard,
    _build,
    _latest,
    _page_clock,
    live_checkpoint,
)
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, add_input, count
from horsetrack.countries.japan.odds_log import POOL_TOTAL, _instant

COUNTRY = "japan"
TABLE = "odds_timeseries"  # its availability rule: fetched_utc, else snapshot_utc
SOURCE = "jra"
DAY_DIR = "odds_timeseries"  # under processed/jra
FIRST_YEAR = 2026  # the logs start 2026-11
CHECKPOINTS = {"t3": 3, "t2": 2}  # minutes before the post
RULES = (1, 2)  # 1: #902/#1256 as frozen; 2: #1258, each pool's latest page fetched by the decision
PAIRS = "log_pairs"
PAIR_KEY = ("race_id", "pool", "pair", "checkpoint")
TOTAL_POOLS = (
    WIN,
    PLACE,
    BRACKET,
    QUINELLA,
    WIDE,
    "FORECAST",
    "TRIO",
    "TIERCE",
)
_BOARD_POOLS = [WIN, PLACE, WIDE, QUINELLA, BRACKET]  # the priced rows a board reads
_FILTERS = [[("pool", "in", _BOARD_POOLS)], [("combination", "==", POOL_TOTAL)]]  # DNF
_READ = [
    "race_id",
    "pool",
    "combination",
    "snapshot_utc",
    "fetched_utc",
    "odds",
    "odds_hi",
    "investment",
    "status_raw",
]
_OFFICIAL = "source_update_utc"  # read where the day file has it (compacted since #1256)
_FIRST = "_first_fetched_utc"  # each kept row's first fetch of the official page it shows
_SOURCE = f"{SOURCE}/{TABLE}"
_CLOCK = f"{_SOURCE}.{_OFFICIAL}, else snapshot_utc"
_AVAIL_NOTE = (
    "the latest, over the race's rows the board read, of each row's first fetch of the official "
    "page it shows"
)
_TS = pa.timestamp("us", "UTC")
_RUNNER_TYPES = {
    "stamp_utc": _TS,
    "age_s": pa.float64(),
    "win_odds": pa.float32(),
    "place_lo": pa.float32(),
    "place_hi": pa.float32(),
    "scratched": pa.bool_(),
    **{f"{pool.lower()}_pool_yen": pa.float64() for pool in TOTAL_POOLS},
    "avail_utc": _TS,
}
_RUNNER_TYPES_2 = {  # rule 2's: rule 1's and each of the Win and Place boards' own
    **_RUNNER_TYPES,
    "win_avail_utc": _TS,
    "place_stamp_utc": _TS,
    "place_age_s": pa.float64(),
    "place_avail_utc": _TS,
}
_PAIR_TYPES = {
    "race_id": pa.string(),
    "pool": pa.string(),
    "pair": pa.string(),
    "checkpoint": pa.string(),
    "stamp_utc": _TS,
    "avail_utc": _TS,
    "age_s": pa.float64(),
    "odds": pa.float64(),
    "pool_yen": pa.float64(),
}
_DTYPE_NAMES = {
    _TS: "timestamp[us, UTC]",
    pa.float64(): "float64",
    pa.float32(): "float32",
    pa.bool_(): "bool",
    pa.string(): "string",
}


def day_file(day: date) -> Path:
    """Our compacted JRA log of `day`."""
    return paths.processed_dir(SOURCE) / DAY_DIR / f"{day.isoformat()}.parquet"


# ---------------------------------------------------------------------------------------------
# The boards
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Logged:
    """A race's board at one checkpoint, the rows it read by board key and their latest fetch."""

    board: RaceBoard
    post: datetime
    avail: datetime
    rows: dict[tuple, dict[str, Any]]


def _posts(spine: pd.DataFrame) -> pd.Series:
    """race_id -> the spine's post_utc (UTC), for the races with one."""
    races = spine.loc[spine["post_utc"].notna(), ["race_id", "post_utc"]]
    races = races.drop_duplicates("race_id")
    return pd.Series(
        pd.to_datetime(races["post_utc"], utc=True).array,
        index=races["race_id"].astype(object).to_numpy(),
    )


def _days(year: int, spine: pd.DataFrame) -> Iterator[pa.Table]:
    """Each development day file of `spine`'s days of `year`, read with `_READ` and `_FILTERS`; a
    holdout day's file is never opened."""
    for day in sorted({d for d in pd.to_datetime(spine["race_date"]).dt.date if d.year == year}):
        if is_holdout_day(COUNTRY, day):
            count("holdout_day", 1)
            continue
        path = day_file(day)
        if not path.is_file():
            count("missing_day_file", 1)
            continue
        add_input(path)
        columns = _READ + [_OFFICIAL] * (_OFFICIAL in pq.read_schema(path).names)
        yield pq.read_table(path, columns=columns, filters=_FILTERS)


def _boards(
    year: int, spine: pd.DataFrame, checkpoints: tuple[str, ...]
) -> dict[str, dict[str, _Logged]]:
    """Per checkpoint, each spine race's logged board (races without one left out)."""
    posts = _posts(spine)
    out: dict[str, dict[str, _Logged]] = {cp: {} for cp in checkpoints}
    for table in _days(year, spine):
        frame = table.select(["race_id", "pool", "combination", "fetched_utc"]).to_pandas()
        fetched = pd.to_datetime(frame["fetched_utc"], utc=True)
        clock = _page_clocks(table)
        frame["clock"] = clock
        post = pd.to_datetime(frame["race_id"].map(posts), utc=True)
        for cp in checkpoints:
            cutoff = post - pd.Timedelta(minutes=CHECKPOINTS[cp])
            used = (fetched.notna() & (clock <= cutoff) & (fetched <= post)).to_numpy(dtype=bool)
            seen = frame.loc[used]
            # each row's first fetch of the official page it shows: a re-poll keeps the first
            first = seen.groupby(["race_id", "pool", "combination", "clock"], dropna=False)[
                "fetched_utc"
            ].transform("min")
            # the latest of each (race_id, pool, combination) by fetch time, ties the later row
            # (as board.snapshot._latest takes them), back in file order
            kept = (
                seen.sort_values("fetched_utc", kind="stable")
                .drop_duplicates(["race_id", "pool", "combination"], keep="last")
                .index.sort_values()
            )
            races: dict[str, list[dict[str, Any]]] = {}
            rows = table.take(pa.array(kept.to_numpy(), pa.int64())).to_pylist()
            for row, at in zip(rows, first.loc[kept], strict=True):
                row[_FIRST] = at.to_pydatetime()
                races.setdefault(row["race_id"], []).append(row)
            for race_id, rows in races.items():
                logged = _logged(race_id, rows, posts[race_id].to_pydatetime(), CHECKPOINTS[cp])
                if logged is not None:
                    out[cp][race_id] = logged
    return out


def _page_clocks(table: pa.Table) -> pd.Series:
    """Each row's page clock: its official time (source_update_utc) where the day file has one,
    else its snapshot_utc, the capture's (`board.snapshot._page_clock`)."""
    snap = pd.to_datetime(table.column("snapshot_utc").to_pandas(), utc=True)
    if _OFFICIAL not in table.column_names:
        return snap
    official = pd.to_datetime(table.column(_OFFICIAL).to_pandas(), utc=True)
    return official.where(official.notna(), snap)


def _logged(race_id: str, rows: list[dict[str, Any]], post: datetime, k: int) -> _Logged | None:
    board = live_checkpoint(rows, race_id, post_utc=post, k=k, now=post)
    if board is None:
        return None
    latest = _latest((_instant(row["fetched_utc"]), row) for row in rows)
    return _Logged(
        board=board,
        post=post,
        avail=max(row[_FIRST] for _, row in latest.values()),
        rows={key: row for key, (_, row) in latest.items()},
    )


def _clock(row: dict[str, Any]) -> datetime:
    """The row's page clock: its source_update_utc (the page's official time), else its
    snapshot_utc (`board.snapshot._page_clock`)."""
    clock = _page_clock(row)
    assert clock is not None  # live_checkpoint keeps only rows with one
    return clock


def _runner_values(logged: _Logged) -> dict[int, dict[str, object]]:
    """horse_no -> the log_<cp> suffixes, for each runner with a WIN or PLACE row on the board."""
    board, out = logged.board, {}
    horses = sorted({h for pool, h in logged.rows if pool in (WIN, PLACE) and isinstance(h, int)})
    for h in horses:
        row = logged.rows.get((WIN, h)) or logged.rows[(PLACE, h)]
        stamp = _clock(row)
        lo, hi = board.place.get(h, (None, None))
        out[h] = {
            "stamp_utc": stamp,
            "age_s": (logged.post - stamp).total_seconds(),
            "win_odds": board.win.get(h),
            "place_lo": lo,
            "place_hi": hi,
            "scratched": h in board.scratched,
            **{f"{pool.lower()}_pool_yen": board.totals.get(pool) for pool in TOTAL_POOLS},
            "avail_utc": logged.avail,
        }
    return out


# --------------------------------------------------------------------------- rule 2 (#1258)


@dataclass(frozen=True)
class _Paged:
    """Rule 2: a race's board at one checkpoint's decision, each pool's own board (`named`) and
    the latest availability of the Win, Place and pool-total boards it uses."""

    board: RaceBoard
    decision: datetime
    named: dict[str, Board]
    avail: datetime | None


def _boards_2(
    year: int, spine: pd.DataFrame, checkpoints: tuple[str, ...]
) -> dict[str, dict[str, _Paged]]:
    """Rule 2: per checkpoint, each spine race's board at the decision post - k min (races
    without one left out), from the rows fetched by then."""
    posts = _posts(spine)
    out: dict[str, dict[str, _Paged]] = {cp: {} for cp in checkpoints}
    for table in _days(year, spine):
        frame = table.select(["race_id", "pool", "combination", "fetched_utc"]).to_pandas()
        fetched = pd.to_datetime(frame["fetched_utc"], utc=True)
        stamp = _page_clocks(table).dt.floor("min")
        post = pd.to_datetime(frame["race_id"].map(posts), utc=True)
        for cp in checkpoints:
            decision = post - pd.Timedelta(minutes=CHECKPOINTS[cp])
            seen = (fetched.notna() & stamp.notna() & (fetched <= decision)).to_numpy(dtype=bool)
            # per (race_id, pool, combination, stamp) its first and its last fetch, in file order:
            # board_available reads no more (a board out at its first fetch, a price its latest)
            found = frame.loc[seen, ["race_id", "pool", "combination"]].assign(
                stamp=stamp[seen], fetched=fetched[seen]
            )
            ordered = found.sort_values("fetched", kind="stable")
            ends = ["race_id", "pool", "combination", "stamp"]
            kept = ordered.drop_duplicates(ends, keep="first").index.union(
                ordered.drop_duplicates(ends, keep="last").index
            )
            races: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for row in table.take(pa.array(kept.to_numpy(), pa.int64())).to_pylist():
                if row["pool"] is not None:
                    races.setdefault(row["race_id"], {}).setdefault(row["pool"], []).append(row)
            for race_id, pools in races.items():
                paged = _paged(race_id, pools, posts[race_id].to_pydatetime(), CHECKPOINTS[cp])
                if paged is not None:
                    out[cp][race_id] = paged
    return out


def _paged(
    race_id: str, pools: dict[str, list[dict[str, Any]]], post: datetime, k: int
) -> _Paged | None:
    """The race's board at the decision post - k min: each pool's `board_available` board (lag 0:
    a row out at its fetch, cutoff the decision to the minute), as `live_checkpoint_by_stamp`
    builds the live board; a pool read for its total alone its latest total out by then."""
    decision = post - timedelta(minutes=k)
    cutoff = minute_of(decision)
    named: dict[str, Board] = {}
    for pool, rows in pools.items():
        if any(row.get("combination") != POOL_TOTAL for row in rows):
            found = board_available(rows, race_id, pool, decision, lag_s=0, cutoff_utc=cutoff)
        else:
            found = _total_board(rows, race_id, pool, decision, cutoff)
        if found.skip_reason is None:
            named[pool] = found
    board = _build(race_id, _latest(p for b in named.values() for p in b.rows), decision, post)
    if board is None:
        return None
    used = [b.avail_utc for p, b in named.items() if p in (WIN, PLACE) or p in board.totals]
    return _Paged(board, decision, named, max((a for a in used if a is not None), default=None))


def _total_board(
    rows: list[dict[str, Any]], race_id: str, pool: str, decision: datetime, cutoff: datetime
) -> Board:
    """The board of a pool read for its total alone (FORECAST, TRIO, TIERCE): its latest total out
    by `decision` stamped by `cutoff`, `board_available`'s rule with the total its only row."""
    found: dict[datetime, list[tuple[datetime, dict[str, Any]]]] = {}
    for row in rows:
        stamp = stamp_of(row)
        if stamp is None or row.get("investment") is None:
            continue
        at = row_available(row, stamp, 0)
        if at <= decision:
            found.setdefault(stamp, []).append((at, row))
    times = {stamp: min(at for at, _ in pairs) for stamp, pairs in found.items()}
    stamps = eligible(times, decision_utc=decision, cutoff_utc=cutoff)
    if not stamps:
        return Board(skip_reason=f"no {pool} total of {race_id} stamped by {cutoff} is out yet")
    at = stamps[0]
    age = (cutoff - at).total_seconds()
    return Board(stamp_utc=at, avail_utc=times[at], age_s=age, rows=tuple(found[at]))


def _runner_values_2(paged: _Paged) -> dict[int, dict[str, object]]:
    """Rule 2: horse_no -> the log_<cp> suffixes, for each runner on the Win or Place board (a
    newer page's scratch included): the stamps, ages and availabilities each pool's own."""
    board, decision = paged.board, paged.decision
    win, place = paged.named.get(WIN), paged.named.get(PLACE)
    rows = [pair for b in (win, place) if b is not None for pair in b.rows]
    horses = sorted({h for pool, h in _latest(rows) if pool in (WIN, PLACE) and isinstance(h, int)})

    def age(found: Board | None) -> float | None:
        stamp = None if found is None else found.stamp_utc
        return None if stamp is None else (decision - stamp).total_seconds()

    out = {}
    for h in horses:
        lo, hi = board.place.get(h, (None, None))
        out[h] = {
            "stamp_utc": None if win is None else win.stamp_utc,
            "age_s": age(win),
            "win_odds": board.win.get(h),
            "place_lo": lo,
            "place_hi": hi,
            "scratched": h in board.scratched,
            **{f"{pool.lower()}_pool_yen": board.totals.get(pool) for pool in TOTAL_POOLS},
            "avail_utc": paged.avail,
            "win_avail_utc": None if win is None else win.avail_utc,
            "place_stamp_utc": None if place is None else place.stamp_utc,
            "place_age_s": age(place),
            "place_avail_utc": None if place is None else place.avail_utc,
        }
    return out


# ---------------------------------------------------------------------------------------------
# log_t3, log_t2
# ---------------------------------------------------------------------------------------------


def _build_runners(cp: str, year: int, spine: pd.DataFrame, rule: int = 2) -> pd.DataFrame:
    name = f"log_{cp}"
    logged: dict[tuple[str, int], dict[str, object]] = {}
    if rule == 1:
        for race_id, race in _boards(year, spine, (cp,))[cp].items():
            for h, values in _runner_values(race).items():
                logged[(race_id, h)] = values
    else:
        for race_id, paged in _boards_2(year, spine, (cp,))[cp].items():
            for h, values in _runner_values_2(paged).items():
                logged[(race_id, h)] = values
    found: list[dict[str, object] | None] = [
        None if pd.isna(no) else logged.get((race_id, int(no)))
        for race_id, no in zip(
            spine["race_id"].astype(object), spine["horse_no"].astype(object), strict=True
        )
    ]
    count(f"rows_without_{name}", sum(values is None for values in found))
    arrays = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    for suffix, kind in (_RUNNER_TYPES if rule == 1 else _RUNNER_TYPES_2).items():
        arrays[f"{name}_{suffix}"] = pa.array(
            [None if values is None else values[suffix] for values in found], type=kind
        )
    arrays[f"has_{name}"] = pa.array([int(values is not None) for values in found], pa.int8())
    table = pa.Table.from_pydict({c.name: arrays[c.name] for c in _runner_columns(cp, rule)})
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _rule(cp: str, rule: int = 2) -> str:
    if rule == 2:
        return (
            f"{block_rule(TABLE)}: fetched_utc ({TABLE}, availability.yaml), rule 2 (#1258): each "
            "pool's latest official page (its page clock) first fetched by the decision post - "
            f"{CHECKPOINTS[cp]} min, taken whole (board.availability.board_available, as "
            "board.snapshot.live_checkpoint_by_stamp)"
        )
    return (
        f"{block_rule(TABLE)}: fetched_utc ({TABLE}, availability.yaml); the latest row of each "
        f"price fetched by the post with its page clock at or before post - {CHECKPOINTS[cp]} min "
        "(board.snapshot.live_checkpoint)"
    )


def _runner_columns(cp: str, rule: int = 2) -> list[Column]:
    name, text = f"log_{cp}", _rule(cp, rule)
    types = _RUNNER_TYPES if rule == 1 else _RUNNER_TYPES_2

    def feature(suffix: str, source: str, note: str) -> Column:
        dtype = _DTYPE_NAMES[types[suffix]]
        return Column(f"{name}_{suffix}", "feature", dtype, source, text, note=note)

    pools = [
        feature(
            f"{pool.lower()}_pool_yen",
            f"{_SOURCE}.investment ({pool} {POOL_TOTAL})",
            "the race's pool total on the board; null where it has none",
        )
        for pool in TOTAL_POOLS
    ]
    if rule == 1:
        stamp = (
            f"{_CLOCK} (WIN, else PLACE)",
            "the page clock of the runner's WIN row on the board (its PLACE row's without one)",
        )
        age = (f"spine.post_utc - ({_CLOCK})", "seconds from the page clock to the scheduled post")
        avail, new = _AVAIL_NOTE, []
    else:
        stamp = (f"{_CLOCK} (WIN)", "the page clock of the race's Win board; null without one")
        age = (
            f"spine.post_utc - {CHECKPOINTS[cp]} min - ({_CLOCK})",
            "seconds from the Win board's page clock to the decision post - k min",
        )
        avail = (
            "the latest first fetch of the race's Win, Place and pool-total boards used (each "
            "board's first fetch of its official page)"
        )
        new = [
            feature("win_avail_utc", f"{_SOURCE}.fetched_utc (WIN)", "the Win page's first fetch"),
            feature("place_stamp_utc", f"{_CLOCK} (PLACE)", "the page clock of the Place board"),
            feature(
                "place_age_s",
                f"spine.post_utc - {CHECKPOINTS[cp]} min - ({_CLOCK})",
                "seconds from the Place board's page clock to the decision post - k min",
            ),
            feature(
                "place_avail_utc", f"{_SOURCE}.fetched_utc (PLACE)", "the Place page's first fetch"
            ),
        ]
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", text, note="the spine's key"),
        Column(
            "horse_id", "key", "string", "jravan/runners.horse_id", text, note="the spine's key"
        ),
        feature("stamp_utc", *stamp),
        feature("age_s", *age),
        feature("win_odds", f"{_SOURCE}.odds (WIN)", "null where unpriced or scratched"),
        feature("place_lo", f"{_SOURCE}.odds (PLACE)", "null where unpriced or scratched"),
        feature("place_hi", f"{_SOURCE}.odds_hi (PLACE)", "null where unpriced or scratched"),
        feature(
            "scratched",
            f"{_SOURCE}.status_raw (WIN, PLACE)",
            "true where the board's WIN or PLACE row is 'SCR'",
        ),
        *pools,
        *new,
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"{_SOURCE}.fetched_utc",
            text,
            note=avail,
        ),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{_SOURCE} (WIN, PLACE)",
            text,
            note="1 when the runner has a WIN or PLACE row on the board, else 0",
        ),
    ]


# ---------------------------------------------------------------------------------------------
# log_pairs
# ---------------------------------------------------------------------------------------------


def build_log_pairs(year: int, spine: pd.DataFrame, rule: int = 2) -> pd.DataFrame:
    """The pairs of each race's logged board at t3 and t2 under `rule`, sorted by key."""
    records: list[dict[str, object]] = []
    if rule == 1:
        for cp, races in _boards(year, spine, tuple(CHECKPOINTS)).items():
            for race_id, logged in races.items():
                for pool, prices in (
                    (QUINELLA, logged.board.quinella),
                    (BRACKET, logged.board.bracket),
                ):
                    for (a, b), odds in prices.items():
                        stamp = _clock(logged.rows[(pool, (a, b))])
                        records.append(
                            {
                                "race_id": race_id,
                                "pool": pool,
                                "pair": f"{a},{b}",
                                "checkpoint": cp,
                                "stamp_utc": stamp,
                                "avail_utc": logged.avail,
                                "age_s": (logged.post - stamp).total_seconds(),
                                "odds": odds,
                                "pool_yen": logged.board.totals.get(pool),
                            }
                        )
    else:
        for cp, paged_races in _boards_2(year, spine, tuple(CHECKPOINTS)).items():
            for race_id, paged in paged_races.items():
                for pool, prices in (
                    (QUINELLA, paged.board.quinella),
                    (BRACKET, paged.board.bracket),
                ):
                    named = paged.named.get(pool)
                    if named is None or named.stamp_utc is None:
                        continue
                    for (a, b), odds in prices.items():
                        records.append(
                            {
                                "race_id": race_id,
                                "pool": pool,
                                "pair": f"{a},{b}",
                                "checkpoint": cp,
                                "stamp_utc": named.stamp_utc,
                                "avail_utc": named.avail_utc,
                                "age_s": (paged.decision - named.stamp_utc).total_seconds(),
                                "odds": odds,
                                "pool_yen": paged.board.totals.get(pool),
                            }
                        )
    records.sort(key=lambda r: tuple(str(r[k]) for k in PAIR_KEY))
    table = pa.Table.from_pydict(
        {
            name: pa.array([r[name] for r in records], type=kind)
            for name, kind in _PAIR_TYPES.items()
        }
    )
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _pair_columns(rule: int = 2) -> list[Column]:
    if rule == 1:
        text = (
            f"{block_rule(TABLE)}: fetched_utc ({TABLE}, availability.yaml); the board at post - 3 "
            "and post - 2 min by the page clock (board.snapshot.live_checkpoint)"
        )
        avail = _AVAIL_NOTE
        age = (
            f"spine.post_utc - ({_CLOCK})",
            "seconds from the pair row's page clock to the scheduled post",
        )
    else:
        text = (
            f"{block_rule(TABLE)}: fetched_utc ({TABLE}, availability.yaml), rule 2 (#1258): each "
            "pool's latest official page first fetched by the decision post - 3 or post - 2 min, "
            "taken whole (board.availability.board_available)"
        )
        avail = "the first fetch of the pair's pool's page on the board"
        age = (
            f"spine.post_utc - k min - ({_CLOCK})",
            "seconds from the pair's page clock to the decision post - k min",
        )

    def column(name: str, kind: str, source: str, note: str) -> Column:
        return Column(name, kind, _DTYPE_NAMES[_PAIR_TYPES[name]], source, text, note=note)

    return [
        column("race_id", "key", f"{_SOURCE}.race_id", "the race"),
        column("pool", "key", f"{_SOURCE}.pool", f"{QUINELLA} or {BRACKET}"),
        column(
            "pair",
            "key",
            f"{_SOURCE}.combination",
            "'a,b' with a < b (QUINELLA), 'x,y' with x <= y (BRACKET_QUINELLA, brackets)",
        ),
        column("checkpoint", "key", _CLOCK, "t3 or t2"),
        column("stamp_utc", "feature", _CLOCK, "the pair row's page clock"),
        column("avail_utc", "avail", f"{_SOURCE}.fetched_utc", avail),
        column("age_s", "feature", *age),
        column(
            "odds",
            "feature",
            f"{_SOURCE}.odds",
            "the board's price; a QUINELLA pair naming a runner scratched on it has no row",
        ),
        column(
            "pool_yen",
            "feature",
            f"{_SOURCE}.investment (the pool's {POOL_TOTAL} row)",
            "the pool's total on the board; null where it has none",
        ),
    ]


# ---------------------------------------------------------------------------------------------
# The declarations
# ---------------------------------------------------------------------------------------------


def _runner_block(cp: str, rule: int) -> Block:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build_runners(cp, year, spine, rule)

    return Block(
        name=f"log_{cp}",
        panel="runners",
        rule=block_rule(TABLE),
        sources=(SOURCE,),
        build=build,
        columns=lambda: _runner_columns(cp, rule),
        first_year=FIRST_YEAR,
    )


def blocks(*, rule: int = 2) -> tuple[Block, ...]:
    """`log_t3`, `log_t2` and `log_pairs` under `rule` (RULES; module docstring)."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")

    def build_pairs(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return build_log_pairs(year, spine, rule)

    return (
        *(_runner_block(cp, rule) for cp in CHECKPOINTS),
        Block(
            name=PAIRS,
            panel="pairs",
            rule=block_rule(TABLE),
            sources=(SOURCE,),
            build=build_pairs,
            columns=lambda: _pair_columns(rule),
            key=PAIR_KEY,
            first_year=FIRST_YEAR,
        ),
    )


BLOCKS = blocks(rule=2)
