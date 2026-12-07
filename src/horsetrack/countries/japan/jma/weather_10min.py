"""The 10-minute weather table rebuilt from the cached etrn pages (#1282; docs/specs/weather.md,
The 10-minute table).

`build_weather_10min_table` reads every `<raw>/etrn_10min/<YYYY>/<station>_<YYYY-MM-DD>.html.gz`
the etrn backfill cached (`etrn.day_task`'s path), one page at a time, parses each with
`etrn.parse_etrn_10min` and writes `processed/jra/weather_10min.parquet`, beside the hourly
`weather.parquet` and never over it: one row per station and 10-minute interval, sorted by
station_id and interval_end_utc, a missing value a parquet null, `available_utc` =
interval_end_utc + `ten_minute_lag_min` (`config/jma.yaml`, the owner's 2026-12-07 rule).
A cached notice page (no 10-minute data that day) adds no row.
"""

from __future__ import annotations

import gzip
import math
import os
import uuid
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.jma import etrn

COUNTRY, CONFIG, LAG_KEY = "japan", "jma", "ten_minute_lag_min"
SOURCE, STORE, TABLE_NAME = "jma", "jra", "weather_10min.parquet"
TABLE_VERSION = 1  # bump when a column or a rule of the table changes
AVAILABILITY = "reconstructed"  # history pages, possibly corrected after the live values
PAGES_PER_GROUP = 250  # pages per parquet row group (36,000 rows): bounds the build's memory
TIMESTAMP = pa.timestamp("us", tz="UTC")
SCHEMA = pa.schema(
    [
        ("station_id", pa.string()),
        ("interval_end_utc", TIMESTAMP),
        *((column, pa.float64()) for column in etrn.VALUES),
        *((column, pa.string()) for column in etrn.QUALITY),
        ("source", pa.string()),
        ("available_utc", TIMESTAMP),
        ("availability", pa.string()),
        ("table_version", pa.int32()),
    ]
)


def ten_minute_lag() -> timedelta:
    """`ten_minute_lag_min` of config/jma.yaml (an owner decision, 2026-12-07): ValueError unless
    a finite number of minutes, at least 0."""
    value = load_country_yaml(COUNTRY, CONFIG).get(LAG_KEY)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{LAG_KEY} in config/{CONFIG}.yaml must be minutes, got {value!r}")
    if value < 0:
        raise ValueError(f"{LAG_KEY} must be at least 0, got {value!r}")
    return timedelta(minutes=value)


def _page_table(station: str, day: date, path: Path, lag: timedelta) -> pa.Table | None:
    """The page's rows as a table, None for JMA's notice page."""
    try:
        text = gzip.decompress(path.read_bytes()).decode("utf-8")
        if etrn.unavailable_from(text) is not None:
            return None
        frame = etrn.parse_etrn_10min(text, station_id=station, day=day)
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    frame = frame.sort_values("interval_end_utc", kind="stable")
    n = len(frame)
    ends = pa.array(frame["interval_end_utc"], type=TIMESTAMP)
    columns = {
        "station_id": pa.array([station] * n, pa.string()),
        "interval_end_utc": ends,
        # NaN becomes a parquet null: a missing value is never stored as NaN
        **{c: pa.array(frame[c].to_numpy(), pa.float64(), from_pandas=True) for c in etrn.VALUES},
        **{c: pa.array(frame[c].tolist(), pa.string()) for c in etrn.QUALITY},
        "source": pa.array(["etrn"] * n, pa.string()),
        "available_utc": pa.array(frame["interval_end_utc"] + lag, type=TIMESTAMP),
        "availability": pa.array([AVAILABILITY] * n, pa.string()),
        "table_version": pa.array([TABLE_VERSION] * n, pa.int32()),
    }
    return pa.Table.from_pydict(columns, schema=SCHEMA)


def build_weather_10min_table(*, raw: Path | None = None, out: Path | None = None) -> Path:
    """Rebuild the 10-minute table at `out` (default `processed/jra/weather_10min.parquet`) from
    every cached etrn page under `raw` (default the JMA raw directory); returns `out`. Pages are
    read one at a time and written in row groups through a tmp file moved into place, so a
    failure leaves the earlier table whole. ValueError naming a cached page that is neither a
    10-minute page nor the notice."""
    raw = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    out = Path(out) if out is not None else paths.processed_dir(STORE) / TABLE_NAME
    lag = ten_minute_lag()
    paths.outside_repo(out, what="the 10-minute weather table")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
            batch: list[pa.Table] = []
            for station, day, path in etrn.cached_pages(raw):
                table = _page_table(station, day, path, lag)
                if table is not None:
                    batch.append(table)
                if len(batch) >= PAGES_PER_GROUP:
                    writer.write_table(pa.concat_tables(batch))
                    batch = []
            if batch:
                writer.write_table(pa.concat_tables(batch))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def build_command() -> None:
    """Rebuild processed/jra/weather_10min.parquet from the cached etrn pages under the data dir
    (the hourly weather.parquet is left as it is)."""
    try:
        out = build_weather_10min_table()
    except (ValueError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"wrote {pq.read_metadata(out).num_rows} rows to {out}")
