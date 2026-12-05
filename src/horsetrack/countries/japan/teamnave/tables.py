"""The store table `teamnave_odds` (#1129; docs/specs/store.md, teamnave_odds).

`build()` reads every reply of the raw cache (`cache.cached`) into
`processed/teamnave/teamnave_odds/<KIND>/<YYYY>.parquet`: the parse rows (`parse.COLUMNS`) with
`race_date` (date32) and `is_holdout_day` (`is_holdout_day("japan", day)` at build, looked up at
call time), one row group per race day, so `core.eval.holdout.read_development` skips a holdout
day unread. Holdout days are downloaded (the
owner's decision of 2026-12-04) and flagged, never opened. A day's races in race id order, each
reply's rows in its own order. Nothing is made up for a vendor gap or a pool not sold. Each file is
written whole through a temp file and os.replace; a rebuild gives the same rows.

A reply that cannot be read (not zstd, a ret that is not 0, a shape `parse` refuses) is skipped
and counted per kind and year (`BuildResult.skipped`, its reason in `.reasons`), never stopping the
build (#1220); the FUKU and WIDE snapshots on one side only are counted in `.unpaired`. An I/O
failure or a row that does not fit SCHEMA still fails the build.
"""

from __future__ import annotations

import os
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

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


class BuildResult(dict[tuple[str, int], int]):
    """{(kind, year): rows written}, with `skipped` {(kind, year): the unreadable replies' paths},
    `reasons` {path: why it was skipped} and `unpaired` {(kind, year): {"min_only": n,
    "max_only": n}}."""

    def __init__(self) -> None:
        super().__init__()
        self.skipped: dict[tuple[str, int], list[Path]] = {}
        self.reasons: dict[Path, str] = {}
        self.unpaired: dict[tuple[str, int], dict[str, int]] = {}


def _reply_columns(
    path: Path, race: cache.Race, kind: str, holdout: bool, unpaired: Counter[str]
) -> dict[str, list[Any]]:
    """The reply's columns (SCHEMA's names); ValueError (ReplyError and CacheError included) when
    the reply cannot be read, `unpaired` then left as it was."""
    counts: Counter[str] = Counter()
    columns = parse.odds_columns(
        cache.read_reply(path), race_id=race.race_id, kind=kind, unpaired=counts
    )
    unpaired.update(counts)
    rows = len(columns["race_id"])
    columns["race_date"] = [race.day] * rows
    columns["is_holdout_day"] = [holdout] * rows
    return columns


def _write_year(
    target: Path,
    kind: str,
    days: dict[date, list[tuple[cache.Race, Path]]],
    result: BuildResult,
    key: tuple[str, int],
) -> int:
    """One kind and year: a row group per race day, through a temp file; the rows written. An
    unreadable reply is skipped into `result.skipped`, its reason into `result.reasons`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:12]}.tmp")
    skipped = result.skipped.setdefault(key, [])
    unpaired: Counter[str] = Counter({"min_only": 0, "max_only": 0})
    written = 0
    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
            for day in sorted(days):
                holdout = bool(is_holdout_day(COUNTRY, day))
                parts = []
                for race, path in sorted(days[day], key=lambda pair: pair[0].race_id):
                    try:
                        columns = _reply_columns(path, race, kind, holdout, unpaired)
                    except ValueError as exc:  # ReplyError and CacheError included
                        skipped.append(path)
                        result.reasons[path] = " ".join(str(exc).split())
                        continue
                    # Outside the catch: a schema mismatch (ArrowInvalid is a ValueError) fails.
                    parts.append(
                        pa.table({name: columns[name] for name in SCHEMA.names}, schema=SCHEMA)
                    )
                if not parts:
                    continue
                table = pa.concat_tables(parts)
                if table.num_rows:
                    writer.write_table(table, row_group_size=table.num_rows)
                    written += table.num_rows
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    result.unpaired[key] = dict(unpaired)
    return written


def build(kinds: Iterable[str] | None = None) -> BuildResult:
    """Every (kind, year) of the raw cache as its table file; {(kind, year): rows written}, with
    the skipped replies and unpaired counts (`BuildResult`). `kinds` None: BUILT_KINDS."""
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
    result = BuildResult()
    for key in sorted(found, key=lambda key: (wanted.index(key[0]), key[1])):
        kind, year = key
        result[key] = _write_year(table_path(kind, year), kind, found[key], result, key)
    return result
