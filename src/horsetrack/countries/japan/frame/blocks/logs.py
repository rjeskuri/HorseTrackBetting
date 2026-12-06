"""The T-3 and T-2 blocks from our own odds logs (#902, docs/specs/frame.md, "The logged board
blocks"): the runners blocks `log_t3` and `log_t2` and the pairs block `log_pairs`.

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
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.board.snapshot import (
    BRACKET,
    PLACE,
    QUINELLA,
    WIDE,
    WIN,
    RaceBoard,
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
        snap = pd.to_datetime(table.column("snapshot_utc").to_pandas(), utc=True)
        clock = snap  # the page clock: the official time, else the capture's (_page_clock)
        if _OFFICIAL in table.column_names:
            official = pd.to_datetime(table.column(_OFFICIAL).to_pandas(), utc=True)
            clock = official.where(official.notna(), snap)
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


# ---------------------------------------------------------------------------------------------
# log_t3, log_t2
# ---------------------------------------------------------------------------------------------


def _build_runners(cp: str, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    name = f"log_{cp}"
    logged: dict[tuple[str, int], dict[str, object]] = {}
    for race_id, race in _boards(year, spine, (cp,))[cp].items():
        for h, values in _runner_values(race).items():
            logged[(race_id, h)] = values
    found: list[dict[str, object] | None] = [
        None if pd.isna(no) else logged.get((race_id, int(no)))
        for race_id, no in zip(
            spine["race_id"].astype(object), spine["horse_no"].astype(object), strict=True
        )
    ]
    count(f"rows_without_{name}", sum(values is None for values in found))
    arrays = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    for suffix, kind in _RUNNER_TYPES.items():
        arrays[f"{name}_{suffix}"] = pa.array(
            [None if values is None else values[suffix] for values in found], type=kind
        )
    arrays[f"has_{name}"] = pa.array([int(values is not None) for values in found], pa.int8())
    table = pa.Table.from_pydict({c.name: arrays[c.name] for c in _runner_columns(cp)})
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _rule(cp: str) -> str:
    return (
        f"{block_rule(TABLE)}: fetched_utc ({TABLE}, availability.yaml); the latest row of each "
        f"price fetched by the post with its page clock at or before post - {CHECKPOINTS[cp]} min "
        "(board.snapshot.live_checkpoint)"
    )


def _runner_columns(cp: str) -> list[Column]:
    name, rule = f"log_{cp}", _rule(cp)

    def feature(suffix: str, source: str, note: str) -> Column:
        dtype = _DTYPE_NAMES[_RUNNER_TYPES[suffix]]
        return Column(f"{name}_{suffix}", "feature", dtype, source, rule, note=note)

    pools = [
        feature(
            f"{pool.lower()}_pool_yen",
            f"{_SOURCE}.investment ({pool} {POOL_TOTAL})",
            "the race's pool total on the board; null where it has none",
        )
        for pool in TOTAL_POOLS
    ]
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", rule, note="the spine's key"),
        Column(
            "horse_id", "key", "string", "jravan/runners.horse_id", rule, note="the spine's key"
        ),
        feature(
            "stamp_utc",
            f"{_CLOCK} (WIN, else PLACE)",
            "the page clock of the runner's WIN row on the board (its PLACE row's without one)",
        ),
        feature(
            "age_s",
            f"spine.post_utc - ({_CLOCK})",
            "seconds from the page clock to the scheduled post",
        ),
        feature("win_odds", f"{_SOURCE}.odds (WIN)", "null where unpriced or scratched"),
        feature("place_lo", f"{_SOURCE}.odds (PLACE)", "null where unpriced or scratched"),
        feature("place_hi", f"{_SOURCE}.odds_hi (PLACE)", "null where unpriced or scratched"),
        feature(
            "scratched",
            f"{_SOURCE}.status_raw (WIN, PLACE)",
            "true where the board's WIN or PLACE row is 'SCR'",
        ),
        *pools,
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"{_SOURCE}.fetched_utc",
            rule,
            note=_AVAIL_NOTE,
        ),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{_SOURCE} (WIN, PLACE)",
            rule,
            note="1 when the runner has a WIN or PLACE row on the board, else 0",
        ),
    ]


# ---------------------------------------------------------------------------------------------
# log_pairs
# ---------------------------------------------------------------------------------------------


def build_log_pairs(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """The pairs of each race's logged board at t3 and t2, sorted by key."""
    records: list[dict[str, object]] = []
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
    records.sort(key=lambda r: tuple(str(r[k]) for k in PAIR_KEY))
    table = pa.Table.from_pydict(
        {
            name: pa.array([r[name] for r in records], type=kind)
            for name, kind in _PAIR_TYPES.items()
        }
    )
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _pair_columns() -> list[Column]:
    rule = (
        f"{block_rule(TABLE)}: fetched_utc ({TABLE}, availability.yaml); the board at post - 3 "
        "and post - 2 min by the page clock (board.snapshot.live_checkpoint)"
    )

    def column(name: str, kind: str, source: str, note: str) -> Column:
        return Column(name, kind, _DTYPE_NAMES[_PAIR_TYPES[name]], source, rule, note=note)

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
        column(
            "avail_utc",
            "avail",
            f"{_SOURCE}.fetched_utc",
            _AVAIL_NOTE,
        ),
        column(
            "age_s",
            "feature",
            f"spine.post_utc - ({_CLOCK})",
            "seconds from the pair row's page clock to the scheduled post",
        ),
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


def _runner_block(cp: str) -> Block:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build_runners(cp, year, spine)

    return Block(
        name=f"log_{cp}",
        panel="runners",
        rule=block_rule(TABLE),
        sources=(SOURCE,),
        build=build,
        columns=lambda: _runner_columns(cp),
        first_year=FIRST_YEAR,
    )


BLOCKS = (
    *(_runner_block(cp) for cp in CHECKPOINTS),
    Block(
        name=PAIRS,
        panel="pairs",
        rule=block_rule(TABLE),
        sources=(SOURCE,),
        build=build_log_pairs,
        columns=_pair_columns,
        key=PAIR_KEY,
        first_year=FIRST_YEAR,
    ),
)
