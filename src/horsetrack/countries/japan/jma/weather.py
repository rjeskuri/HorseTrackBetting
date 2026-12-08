"""The weather table rebuilt from the cached JMA pages (#925; docs/specs/weather.md).

`build_weather_table` reads every `<raw>/amedas_hourly/<YYYY>/<station>_<YYYY-MM>.html.gz` (gzip'd
Shift_JIS download CSVs), parses each with `parse.parse_amedas_page`, stamps `available_utc` =
obs_utc + `publication_lag_min` (`config/jma.yaml`) and `ingested_utc` = the page's printed
download time, and writes `processed/jra/weather.parquet`: sorted by station_id and obs_utc, a
missing value a parquet null, the same bytes from the same pages. `horsetrack japan weather build`
runs it with the defaults. The file is the store table `weather` (#831): `read_weather_asof` reads a
venue's station at a decision time through the as-of views.
"""

from __future__ import annotations

import gzip
import math
import os
import re
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.store.asof import Availability, load_availability, read_asof
from horsetrack.countries.japan.jma import etrn_fetch, fetch, live, parse, stations, weather_10min

COUNTRY, CONFIG, LAG_KEY, TABLE = "japan", "jma", "publication_lag_min", "weather"
SOURCE, STORE, PAGE_TYPE = "jma", "jra", "amedas_hourly"
ENCODING = "cp932"
PAGE = re.compile(r"(?P<station>\d+)_(?P<year>\d{4})-(?P<month>\d{2})\.html\.gz")
TIMESTAMP = pa.timestamp("us", tz="UTC")
SCHEMA = pa.schema(
    [
        ("jurisdiction", pa.string()),
        ("station_id", pa.string()),
        ("obs_utc", TIMESTAMP),
        *((column, pa.float64()) for column in parse.VALUES),
        ("available_utc", TIMESTAMP),
        ("ingested_utc", TIMESTAMP),
    ]
)


def publication_lag() -> timedelta:
    """`publication_lag_min` of config/jma.yaml (an owner decision, #89): ValueError unless a
    number of minutes, at least 0."""
    value = load_country_yaml(COUNTRY, CONFIG).get(LAG_KEY)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{LAG_KEY} in config/{CONFIG}.yaml must be minutes, got {value!r}")
    if value < 0:
        raise ValueError(f"{LAG_KEY} must be at least 0, got {value!r}")
    return timedelta(minutes=value)


def cached_pages(raw: Path) -> list[tuple[str, int, int, Path]]:
    """(station, year, month, path) of every cached page under `raw/amedas_hourly`, in that
    order; files of another name are not pages and are skipped. ValueError for a page in the
    wrong year folder."""
    out = []
    for path in (raw / PAGE_TYPE).glob("*/*.html.gz"):
        m = PAGE.fullmatch(path.name)
        if m is None:
            continue
        if path.parent.name != m["year"]:
            raise ValueError(f"{path}: a {m['year']} page in the {path.parent.name} folder")
        out.append((m["station"], int(m["year"]), int(m["month"]), path))
    return sorted(out, key=lambda page: page[:3])


def _page_table(station: str, year: int, month: int, path: Path, lag: timedelta) -> pa.Table:
    text = gzip.decompress(path.read_bytes()).decode(ENCODING)
    try:
        frame = parse.parse_amedas_page(text, station_id=station, year=year, month=month)
        ingested = parse.downloaded_utc(text)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    n = len(frame)
    obs = pa.array(frame["obs_utc"], type=TIMESTAMP)
    columns = {
        "jurisdiction": pa.array([STORE] * n, pa.string()),
        "station_id": pa.array([station] * n, pa.string()),
        "obs_utc": obs,
        # NaN becomes a parquet null: a missing value is never stored as NaN
        **{c: pa.array(frame[c].to_numpy(), pa.float64(), from_pandas=True) for c in parse.VALUES},
        "available_utc": pa.array(frame["obs_utc"] + lag, type=TIMESTAMP),
        "ingested_utc": pa.array([ingested] * n, type=TIMESTAMP),
    }
    return pa.Table.from_pydict(columns, schema=SCHEMA)


def build_weather_table(*, raw: Path | None = None, out: Path | None = None) -> Path:
    """Rebuild the weather table at `out` (default `processed/jra/weather.parquet`) from every
    cached page under `raw` (default the JMA raw directory); returns `out`. Written to a tmp file
    beside `out` and moved into place, so a failure leaves the earlier table whole."""
    raw = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    out = Path(out) if out is not None else paths.processed_dir(STORE) / "weather.parquet"
    lag = publication_lag()
    pages = [_page_table(*page, lag) for page in cached_pages(raw)]
    table = pa.concat_tables(pages) if pages else SCHEMA.empty_table()
    table = table.sort_by([("station_id", "ascending"), ("obs_utc", "ascending")])
    paths.outside_repo(out, what="the weather table")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def read_weather_asof(
    con: duckdb.DuckDBPyConnection,
    at_utc: datetime,
    *,
    venue: str,
    rules: Mapping[str, Availability] | None = None,
) -> pd.DataFrame:
    """The venue's weather rows available at `at_utc` (#831): the store's `weather` view at t
    (`core.store.asof.read_asof`, by default under Japan's shipped rules, the owner's
    available_utc rule) kept to the station `stations.station_for_venue(venue)` names, every column
    of the table. KeyError for an unknown venue."""
    station = stations.station_for_venue(venue)
    rules = load_availability(COUNTRY) if rules is None else rules
    frame = read_asof(con, TABLE, at_utc, rules=rules)
    return frame[frame["station_id"] == station].reset_index(drop=True)


weather_app = typer.Typer(no_args_is_help=True, help="#925: the JMA weather table.")


@weather_app.command("build")
def build_command() -> None:
    """Rebuild processed/jra/weather.parquet from the cached JMA pages under the data dir."""
    try:
        out = build_weather_table()
    except (ValueError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"wrote {pq.read_metadata(out).num_rows} rows to {out}")


# `weather fetch` (#926): the cached pages this build reads, fetched through core.ingest
weather_app.command("fetch")(fetch.fetch_command)
# the 10-minute table from the etrn pages (#1282): its backfill and its build
weather_app.command("fetch-10min")(etrn_fetch.fetch_command)
weather_app.command("build-10min")(weather_10min.build_command)
# the race-day live poll of the bosai feed (#1280): its rows, first-seen times and LaunchAgent
weather_app.command("live")(live.live_command)
