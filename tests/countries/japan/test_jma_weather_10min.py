"""The 10-minute weather table (#1282, epic #1185) built from the cached etrn pages, and the
owner's 2026-12-07 availability rule: a 10-minute value counts 20 minutes after its interval ends.

Contract pinned here (the coder follows it). Module `horsetrack.countries.japan.jma.weather_10min`:

- `ten_minute_lag() -> timedelta`: `ten_minute_lag_min` of `countries/japan/config/jma.yaml` (20,
  the owner's decision), validated as `weather.publication_lag` is: ValueError unless a finite
  number of minutes at least 0 (a bool, a string or a missing key is refused).
- `build_weather_10min_table(*, raw=None, out=None) -> Path` reads every cached etrn page the
  Fetcher wrote for `etrn.day_task` (`paths.raw_page_path("jma", task.page_type, task.year,
  task.key)`, i.e. `<raw>/etrn_10min/...`; `raw` defaults to `paths.raw_dir("jma")`, nothing
  else under it is read) and writes `out` (default `paths.processed_dir("jra") /
  "weather_10min.parquet"`), never `weather.parquet`. One row per station x 10-minute interval,
  sorted by station_id, interval_end_utc, with at least: station_id (string), interval_end_utc
  and available_utc (timestamp[us, UTC]), the parser's values (float64, a missing value a
  parquet null, never NaN) and their `_q` quality strings, `source` = "etrn", `availability` =
  "reconstructed" (history pages may carry later corrections) and `table_version` = the
  module's `TABLE_VERSION`.
  `available_utc = interval_end_utc + ten_minute_lag()`. A cached notice page (no 10-minute data
  for that day) adds no row.
- The hourly table is untouched: `publication_lag_min` stays 120 and `weather.build_weather_table`
  stamps obs_utc + 120 min whatever `ten_minute_lag_min` says.

Pages are synthetic (etrn_pages.py); expected values are written here or from
etrn_pages.day_values, never from the code under test.
"""

from __future__ import annotations

import gzip
import importlib
import math
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import yaml

from horsetrack.core import config as core_config
from horsetrack.core import paths
from horsetrack.countries.japan.jma import weather

# isort: split
import etrn_pages as ep

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "src" / "horsetrack" / "countries" / "japan" / "config"
HOURLY_FIXTURE = ROOT / "tests" / "fixtures" / "synthetic" / "jma" / "amedas_hourly_download.csv"
UTC = timezone.utc
VALUES = ep.VALUES
QUALITY = tuple(f"{v}_q" for v in VALUES)
REQUIRED = (
    "station_id",
    "interval_end_utc",
    *VALUES,
    *QUALITY,
    "source",
    "available_utc",
    "availability",
    "table_version",
)
MISSING = object()


def module():
    return importlib.import_module("horsetrack.countries.japan.jma.weather_10min")


def etrn():
    return importlib.import_module("horsetrack.countries.japan.jma.etrn")


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


@pytest.fixture
def jma_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A copy of Japan's config directory standing in for the real one; `set(key=value)` rewrites
    jma.yaml (MISSING drops the key)."""
    countries = tmp_path / "countries"
    shutil.copytree(CONFIG_DIR, countries / "japan" / "config")
    path = countries / "japan" / "config" / "jma.yaml"
    monkeypatch.setattr(core_config, "_COUNTRIES", countries)
    core_config.load_country_yaml.cache_clear()

    def set_(**values) -> None:
        document = yaml.safe_load(path.read_text("utf-8"))
        for key, value in values.items():
            if value is MISSING:
                document.pop(key, None)
            else:
                document[key] = value
        path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
        core_config.load_country_yaml.cache_clear()

    yield set_
    core_config.load_country_yaml.cache_clear()


def cache(station: str, day: date, html: str) -> Path:
    """A page where the Fetcher leaves it for `etrn.day_task(station, day)`: gzip'd, as served."""
    task = etrn().day_task(station, day)
    path = paths.raw_page_path("jma", task.page_type, task.year, task.key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(html.encode("utf-8"), mtime=0))
    return path


def jst_end(day: date, i: int) -> datetime:
    """Row i's interval end: the JST day's midnight plus i * 10 minutes, in UTC."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(hours=-9, minutes=10 * i)


def table_rows(path: Path) -> list[dict]:
    out = []
    for record in pq.read_table(path).to_pylist():
        out.append(
            {
                k: v.astimezone(UTC)
                if isinstance(v, datetime)
                else round(v, 6)
                if isinstance(v, float)
                else v
                for k, v in record.items()
            }
        )
    return out


# ------------------------------------------------------------------------- the configured lag


def test_the_config_records_both_lags() -> None:
    config = yaml.safe_load((CONFIG_DIR / "jma.yaml").read_text("utf-8"))
    assert config["ten_minute_lag_min"] == 20  # the owner's 2026-12-07 rule
    assert config["publication_lag_min"] == 120  # the hourly table's, unchanged


def test_the_lag_is_read_from_the_config(jma_config) -> None:
    assert module().ten_minute_lag() == timedelta(minutes=20)
    for minutes in (35, 0, 7.5):
        jma_config(ten_minute_lag_min=minutes)
        assert module().ten_minute_lag() == timedelta(minutes=minutes)


@pytest.mark.parametrize(
    "value",
    [-1, -0.5, True, "20", None, math.nan, math.inf, MISSING],
    ids=lambda v: "missing-key" if v is MISSING else repr(v),
)
def test_a_lag_that_is_not_minutes_is_refused(jma_config, value) -> None:
    jma_config(ten_minute_lag_min=value)
    with pytest.raises(ValueError):
        module().ten_minute_lag()


# ------------------------------------------------------------------------- the build

DAY1, DAY2 = date(2031, 1, 5), date(2031, 1, 6)
# cells of the first page and what each row stores (value, quality); None is a null
SPECIAL = {
    3: {"humidity": "///"},
    4: {"precip": "×"},
    5: {"temp": "3.0)"},
    6: {"wind": "0.1", "wind_dir": "静穏"},
    7: {"temp": ""},
    8: {"precip": "--"},
}
STORED = {
    3: {"humidity_pct": (None, "///")},
    4: {"precip_mm": (None, "×")},
    5: {"temp_c": (3.0, ")")},
    6: {"wind_ms": (0.1, "ok"), "wind_dir_deg": (None, "calm")},
    7: {"temp_c": (None, "blank")},
    8: {"precip_mm": (0.0, "--")},
}


def expected_rows(station: str, day: date, *, offset: float = 0.0, stored=None) -> list[dict]:
    rows = []
    for i in range(1, ep.ROWS + 1):
        values = ep.day_values(i, offset=offset)
        quality = dict.fromkeys(VALUES, "ok")
        for column, (value, mark) in (stored or {}).get(i, {}).items():
            values[column], quality[column] = value, mark
        rows.append(
            {
                "station_id": station,
                "interval_end_utc": jst_end(day, i),
                **{c: None if v is None else round(v, 6) for c, v in values.items()},
                **{f"{c}_q": q for c, q in quality.items()},
            }
        )
    return rows


def write_cache(raw: Path) -> list[dict]:
    """Three station-days, a notice day and things that are not etrn pages; the rows expected."""
    a1_rows = [(ep.label(i), SPECIAL.get(i, {})) for i in range(1, ep.ROWS + 1)]
    cache("1133", DAY1, ep.page(DAY1, a1_rows, layout="a1"))
    cache("1133", DAY2, ep.page(DAY2, layout="a1", offset=1.0))
    cache("47412", DAY1, ep.page(DAY1, layout="s1", offset=2.0))
    cache("1133", date(2030, 1, 1), ep.notice_page(date(2030, 1, 1), date(2031, 1, 1), layout="a1"))
    # a quarantined block page and the hourly cache sit beside the etrn pages: never read
    blocked = cache("47412", DAY2, ep.BLOCK_PAGE)
    blocked.rename(blocked.with_name(blocked.name + ".blocked"))
    hourly = raw / "amedas_hourly" / "2031" / "47999_2031-01.html.gz"
    hourly.parent.mkdir(parents=True, exist_ok=True)
    body = HOURLY_FIXTURE.read_text("utf-8").replace("\n", "\r\n").encode("cp932")
    hourly.write_bytes(gzip.compress(body, mtime=0))
    (raw / "manifest.sqlite").write_bytes(b"not a page")
    return [
        *expected_rows("1133", DAY1, stored=STORED),
        *expected_rows("1133", DAY2, offset=1.0),
        *expected_rows("47412", DAY1, offset=2.0),
    ]


def test_the_build_writes_one_row_per_station_interval(data: Path, tmp_path: Path) -> None:
    raw = paths.raw_dir("jma")
    want = write_cache(raw)
    out = tmp_path / "out" / "weather_10min.parquet"
    built = module().build_weather_10min_table(raw=raw, out=out)
    assert Path(built) == out

    table = pq.read_table(out)
    assert set(REQUIRED) <= set(table.column_names), set(REQUIRED) - set(table.column_names)
    schema = table.schema
    for column in ("station_id", "source", "availability", *QUALITY):
        kind = schema.field(column).type
        assert pa.types.is_string(kind) or pa.types.is_large_string(kind), column
    for column in ("interval_end_utc", "available_utc"):
        kind = schema.field(column).type
        assert pa.types.is_timestamp(kind) and kind.unit == "us" and str(kind.tz) == "UTC", column
    for column in VALUES:
        assert schema.field(column).type == pa.float64(), column
        values = table.column(column)
        assert pc.sum(pc.is_nan(values.fill_null(1.0))).as_py() == 0, f"{column}: NaN, not null"

    rows = table_rows(out)
    assert len(rows) == 3 * ep.ROWS
    assert [{k: r[k] for k in want[0]} for r in rows] == want  # sorted by station, interval
    lag = timedelta(minutes=20)
    version = module().TABLE_VERSION
    for row in rows:
        assert row["source"] == "etrn"
        assert row["availability"] == "reconstructed"
        assert row["table_version"] == version
        assert row["available_utc"] == row["interval_end_utc"] + lag


def test_available_utc_follows_the_configured_lag(data: Path, tmp_path: Path, jma_config) -> None:
    raw = paths.raw_dir("jma")
    cache("0598", DAY1, ep.page(DAY1, layout="a1"))
    for minutes in (35, 0, 20):
        jma_config(ten_minute_lag_min=minutes)
        out = module().build_weather_10min_table(raw=raw, out=tmp_path / f"lag{minutes}.parquet")
        rows = table_rows(out)
        assert len(rows) == ep.ROWS
        assert rows[0]["interval_end_utc"] == jst_end(DAY1, 1)
        for row in rows:
            assert row["available_utc"] - row["interval_end_utc"] == timedelta(minutes=minutes)


def test_the_default_table_sits_beside_the_hourly_one(data: Path) -> None:
    cache("47412", DAY1, ep.page(DAY1, layout="s1"))
    hourly = paths.processed_dir("jra") / "weather.parquet"
    hourly.parent.mkdir(parents=True, exist_ok=True)
    hourly.write_bytes(b"the hourly table")

    out = Path(module().build_weather_10min_table())
    assert out.resolve() == (paths.processed_dir("jra") / "weather_10min.parquet").resolve()
    assert len(table_rows(out)) == ep.ROWS
    assert hourly.read_bytes() == b"the hourly table"


def test_the_hourly_table_keeps_its_120_minutes(data: Path, tmp_path: Path, jma_config) -> None:
    # passes before the change too: it guards against the hourly build taking the 10-minute key
    jma_config(ten_minute_lag_min=45)
    raw = tmp_path / "raw" / "jma"
    hourly = raw / "amedas_hourly" / "2031" / "47999_2031-01.html.gz"
    hourly.parent.mkdir(parents=True, exist_ok=True)
    body = HOURLY_FIXTURE.read_text("utf-8").replace("\n", "\r\n").encode("cp932")
    hourly.write_bytes(gzip.compress(body, mtime=0))

    out = weather.build_weather_table(raw=raw, out=tmp_path / "weather.parquet")
    rows = pq.read_table(out).to_pylist()
    assert len(rows) == 12
    for row in rows:
        assert row["available_utc"] - row["obs_utc"] == timedelta(minutes=120)
