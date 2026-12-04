"""The store table `teamnave_odds` (#1129; docs/specs/store.md, teamnave_odds).

`build()` reads every reply of the raw cache (`cache.cached`) into
`processed/teamnave/teamnave_odds/<KIND>/<YYYY>.parquet`: the parse rows (`parse.COLUMNS`) with
`race_date` (date32) and `is_holdout_day` (`is_holdout_day("japan", day)` at build, looked up at
call time), one row group per race day, so `core.eval.holdout.read_development` skips a holdout
day unread. Holdout days are downloaded (the
owner's decision of 2026-12-04) and flagged, never opened. A day's races in race id order, each
reply's rows in its own order. Nothing is made up for a vendor gap or a pool not sold. Each file is
written whole through a temp file and os.replace; a rebuild gives the same rows.
"""

from __future__ import annotations

import os
import uuid
from collections import defaultdict
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.teamnave import cache, parse

COUNTRY = "japan"
SOURCE, TABLE = cache.SOURCE, "teamnave_odds"
BUILT_KINDS = ("TAN", "FUKU", "UMAFUKU", "WAKU", "WIDE", "UMATAN", "SANFUKU")  # SANTAN: #1131
SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("kind", pa.string()),
        ("seq", pa.int32()),
        ("stamp_label", pa.string()),
        ("stamp_utc", pa.timestamp("us", tz="UTC")),
        ("combination", pa.string()),
        ("odds", pa.float64()),
        ("odds_hi", pa.float64()),
        ("scratched", pa.bool_()),
        ("is_holdout_day", pa.bool_()),
    ]
)


def table_dir() -> Path:
    return paths.processed_dir(SOURCE) / TABLE


def table_path(kind: str, year: int) -> Path:
    return table_dir() / kind / f"{year:04d}.parquet"


def _reply_table(path: Path, race: cache.Race, kind: str, holdout: bool) -> pa.Table:
    try:
        columns = parse.odds_columns(cache.read_reply(path), race_id=race.race_id, kind=kind)
    except ValueError as exc:  # ReplyError and CacheError included
        raise cache.CacheError(f"{path}: not a readable reply ({exc})") from None
    rows = len(columns["race_id"])
    columns["race_date"] = [race.day] * rows
    columns["is_holdout_day"] = [holdout] * rows
    return pa.table({name: columns[name] for name in SCHEMA.names}, schema=SCHEMA)


def _write_year(target: Path, kind: str, days: dict[date, list[tuple[cache.Race, Path]]]) -> int:
    """One kind and year: a row group per race day, through a temp file; the rows written."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:12]}.tmp")
    written = 0
    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
            for day in sorted(days):
                holdout = bool(is_holdout_day(COUNTRY, day))
                replies = sorted(days[day], key=lambda pair: pair[0].race_id)
                parts = [_reply_table(path, race, kind, holdout) for race, path in replies]
                table = pa.concat_tables(parts)
                if table.num_rows:
                    writer.write_table(table, row_group_size=table.num_rows)
                    written += table.num_rows
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return written


def build(kinds: Iterable[str] | None = None) -> dict[tuple[str, int], int]:
    """Every (kind, year) of the raw cache as its table file; {(kind, year): rows written}.
    `kinds` None: BUILT_KINDS."""
    wanted = BUILT_KINDS if kinds is None else tuple(kinds)
    unknown = [kind for kind in wanted if kind not in parse.KINDS]
    if unknown:
        raise ValueError(f"not a Team-Nave kind: {unknown}")
    found: dict[tuple[str, int], dict[date, list[tuple[cache.Race, Path]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for race, kind, path in cache.cached(paths.raw_dir(SOURCE)):
        if kind in wanted:
            found[(kind, race.day.year)][race.day].append((race, path))
    return {
        (kind, year): _write_year(table_path(kind, year), kind, found[(kind, year)])
        for kind, year in sorted(found, key=lambda key: (wanted.index(key[0]), key[1]))
    }
