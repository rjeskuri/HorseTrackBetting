"""JMA AMeDAS weather per JRA venue: the station map (#906) and the weather table built from the
cached JMA pages (#925).

Contract pinned here (the coder follows it):

#906, `countries/japan/jma/stations.py` and `stations.yaml`:
- `station_for_venue(venue: str) -> str` returns the station id (a string, leading zeros kept) of
  one of the 10 JRA venues (SAP, HAK, FKS, NII, TOK, NAK, CKY, KYO, HSN, KOK), always from the
  stations the local `weather.parquet` holds; an unknown venue raises KeyError or ValueError.
- `stations.yaml`, beside `stations.py`, maps each of the 10 venues (at the top level or one
  mapping down) to an entry. An entry that is a mapping may carry `alternates`, a list of other
  candidate station ids (strings, from the same set, never the chosen station).

#925, `countries/japan/jma/parse.py` and `jma/weather.py`:
- A cached page `raw/jma/amedas_hourly/<YYYY>/<station>_<YYYY-MM>.html.gz` is a gzip'd
  Shift_JIS JMA 過去の気象データ・ダウンロード CSV: a `ダウンロードした時刻：Y/MM/DD HH:MM:SS` line
  (JST), a blank line, the station-name row, the `年月日時` item row, the 風向 sub-row and the
  品質情報 / 現象なし情報 / 均質番号 row, then one line per hour (`2031/1/1 1:00:00`; the month's
  last line is the next month's `00:00:00`; JMA's `24:00:00` is 0:00 of the next day). Two
  layouts: with 現象なし情報 columns under 降水量 and 日照時間 (official stations) and without.
- `parse_amedas_page(html: str, *, station_id: str, year: int, month: int) -> pd.DataFrame` takes
  the decoded text of one page (LF or CRLF). Columns exactly, in order: station_id (the caller's,
  on every row), obs_utc (the line's JST clock in UTC, tz-aware UTC), temp_c, precip_mm, wind_ms,
  wind_dir_deg, sunshine_h (float64). wind_dir_deg is the 16-point compass name in degrees
  clockwise from north (北 0.0, 北北東 22.5, ... 北北西 337.5); 静穏 (calm) has no direction (NaN)
  and keeps its speed.
- JMA's marks (the ruling of #925): each value is judged by its own 品質情報 code: 8 正常値 and 5
  準正常値 (`)`) are kept; 4 資料不足値 (`]`), 2 疑問値 (`#`), 1 欠測 (`×`, `///`), 0 and anything
  else are NaN, even when the printed value is 0.0. The same marks printed in the value cell
  (symbol mode: `12.3)` kept, `12.3]`, `12.3#`, `×`, `///` NaN) follow the same rules. `--`
  (現象なし) is 0.0 for precipitation and sunshine only (NaN elsewhere), and so is a blank or `0`
  amount whose 現象なし情報 is 1. A blank value with no 現象なし information is NaN, never 0.
- `build_weather_table(*, raw=None, out=None) -> Path` reads every cached page under
  `<raw>/amedas_hourly/<YYYY>/<station>_<YYYY-MM>.html.gz` (`raw` is the JMA source directory,
  default `paths.raw_dir("jma")`; nothing else under it is read) and writes one parquet file at
  `out` (default `paths.processed_dir("jra") / "weather.parquet"`, parent directories created),
  returning its path. Columns, in order, as the existing table: jurisdiction ('jra'), station_id
  (string, from the file name), obs_utc, temp_c, precip_mm, wind_ms, wind_dir_deg, sunshine_h,
  available_utc (obs_utc + `publication_lag_min` of `countries/japan/config/jma.yaml`, 120) and
  ingested_utc (the page's download time, JST, in UTC). Timestamps are timestamp[us, UTC], values
  float64, a missing value is a parquet null (never NaN, never 0). Rows sorted by station_id and
  obs_utc. The same pages give the same bytes, whatever order or mtime the files were written in.
- `horsetrack japan weather build` runs `build_weather_table()` with the defaults.
- `docs/specs/weather.md` carries JMA's attribution, `出典：気象庁ホームページ`.

Pages and values here are synthetic (station 架空, dates from 2031): the fixture
tests/fixtures/synthetic/jma/amedas_hourly_download.csv and `page_text` below, which lays out the
same CSV from cells. Expected values are written out or derived from the cells written, never
computed by the code under test. The `local` tests read real cached pages copied to
`$HORSETRACK_DATA_DIR/fixtures/jma/amedas_hourly/<YYYY>/` and the full raw cache, and compare with
the existing `processed/jra/weather.parquet`; they skip when either is absent.
"""

from __future__ import annotations

import gzip
import importlib
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import yaml
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths

# isort: split
# (its own block: the package this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.jma import stations

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = frozenset(
    {
        "0598",
        "0602",
        "0780",
        "1133",
        "1236",
        "1469",
        "1638",
        "47412",  # SYNOP stations
        "47430",
        "47595",
        "47604",
        "47770",
    }
)
VENUES = ("SAP", "HAK", "FKS", "NII", "TOK", "NAK", "CKY", "KYO", "HSN", "KOK")
# Eight venues in eight different cities: none of them may share a station.
DISTINCT_PLACES = ("SAP", "HAK", "FKS", "NII", "TOK", "CKY", "KYO", "KOK")


def _entries() -> dict:
    document = yaml.safe_load(Path(stations.__file__).with_name("stations.yaml").read_text("utf-8"))
    assert isinstance(document, dict), "stations.yaml must be a mapping"
    if set(VENUES) <= {str(key) for key in document}:
        return {str(key): value for key, value in document.items()}
    for value in document.values():
        if isinstance(value, dict) and set(VENUES) <= {str(key) for key in value}:
            return {str(key): item for key, item in value.items()}
    pytest.fail("stations.yaml does not map each JRA venue (SAP ... KOK) to an entry")


def test_each_venue_maps_to_one_station() -> None:
    chosen = {venue: stations.station_for_venue(venue) for venue in VENUES}

    for venue, station in chosen.items():
        assert isinstance(station, str), (venue, station)
        assert station in CANDIDATES, (venue, station)
    # one answer per venue, however often it is asked
    assert chosen == {venue: stations.station_for_venue(venue) for venue in reversed(VENUES)}
    # a station per place, not one station for the whole country
    places = [chosen[venue] for venue in DISTINCT_PLACES]
    assert len(set(places)) == len(places), dict(zip(DISTINCT_PLACES, places, strict=True))

    entries = _entries()
    assert set(entries) == set(VENUES)


@pytest.mark.parametrize("venue", ["XXX", "OOI", "", "TOKYO", "JRA", "0598"])
def test_an_unknown_venue_is_refused(venue: str) -> None:
    with pytest.raises((KeyError, ValueError)):
        stations.station_for_venue(venue)


def test_alternates_are_other_candidate_stations() -> None:
    entries = _entries()
    for venue in VENUES:
        entry = entries[venue]
        if not isinstance(entry, dict) or "alternates" not in entry:
            continue
        alternates = entry["alternates"] or []
        chosen = stations.station_for_venue(venue)
        assert all(isinstance(a, str) for a in alternates), (venue, alternates)
        assert set(alternates) <= CANDIDATES, (venue, alternates)
        assert chosen not in alternates, (venue, chosen, alternates)
        assert len(set(alternates)) == len(alternates), (venue, alternates)


# ======================================================================== #925: the weather table

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
FIXTURE = ROOT / "tests" / "fixtures" / "synthetic" / "jma" / "amedas_hourly_download.csv"
SPEC = ROOT / "docs" / "specs" / "weather.md"
CONFIG = ROOT / "src" / "horsetrack" / "countries" / "japan" / "config" / "jma.yaml"
ATTRIBUTION = "出典：気象庁ホームページ"
COLUMNS = ("station_id", "obs_utc", "temp_c", "precip_mm", "wind_ms", "wind_dir_deg", "sunshine_h")
VALUES = COLUMNS[2:]
TABLE = (
    "jurisdiction",
    "station_id",
    "obs_utc",
    "temp_c",
    "precip_mm",
    "wind_ms",
    "wind_dir_deg",
    "sunshine_h",
    "available_utc",
    "ingested_utc",
)
COMPASS = (
    "北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
    "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西",
)  # fmt: skip
N = None  # an expected missing value


def _parse():
    """The function this ticket creates; imported per test so the #906 tests above still run."""
    return importlib.import_module("horsetrack.countries.japan.jma.parse").parse_amedas_page


def _build():
    return importlib.import_module("horsetrack.countries.japan.jma.weather").build_weather_table


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), 6)


def rows(frame: pd.DataFrame) -> list[tuple]:
    """(obs_utc, temp_c, precip_mm, wind_ms, wind_dir_deg, sunshine_h) per row, NaN as None, in
    obs_utc order."""
    out = [
        (
            pd.Timestamp(r["obs_utc"]).tz_convert("UTC").to_pydatetime(),
            *(_num(r[c]) for c in ("temp_c", "precip_mm", "wind_ms", "wind_dir_deg", "sunshine_h")),
        )
        for r in frame.to_dict("records")
    ]
    return sorted(out, key=lambda r: r[0])


def assert_frame_shape(frame: pd.DataFrame, station_id: str) -> None:
    assert list(frame.columns) == list(COLUMNS)
    assert isinstance(frame["obs_utc"].dtype, pd.DatetimeTZDtype)
    assert str(frame["obs_utc"].dt.tz) == "UTC"
    for column in VALUES:
        assert frame[column].dtype == "float64", column
    assert [str(s) for s in frame["station_id"]] == [station_id] * len(frame)


# ---------------------------------------------------------------- a JMA download CSV from cells

# Each element's cells in a line: temp (value, 品質情報); precip and sun (value, 現象なし情報,
# 品質情報), the 現象なし情報 dropped on a station without it; wind (speed, 品質情報, direction,
# direction 品質情報). Every element ends with its 均質番号, 1.
DEFAULT = {
    "temp": ("10.0", "8"),
    "precip": ("0.5", "0", "8"),
    "sun": ("0.3", "0", "8"),
    "wind": ("2.0", "8", "南", "8"),
}
DEFAULT_VALUES = (10.0, 0.5, 2.0, 180.0, 0.3)  # temp, precip, wind, wind_dir, sun


def page_text(
    lines: list[tuple[str, dict]],
    *,
    official: bool = True,
    download: str = "2031/02/03 04:05:06",
    name: str = "架空",
    newline: str = "\n",
) -> str:
    """A one-station JMA hourly download: `lines` = [(JST clock, {element: cells})], elements not
    given take DEFAULT. `official` stations carry 現象なし情報 columns under 降水量 and 日照時間."""
    if official:
        items = ["気温(℃)"] * 3 + ["降水量(mm)"] * 4 + ["日照時間(時間)"] * 4 + ["風速(m/s)"] * 5
        sub = [""] * 13 + ["風向", "風向", ""]
        amount = ["", "現象なし情報", "品質情報", "均質番号"]
    else:
        items = ["気温(℃)"] * 3 + ["降水量(mm)"] * 3 + ["日照時間(時間)"] * 3 + ["風速(m/s)"] * 5
        sub = [""] * 11 + ["風向", "風向", ""]
        amount = ["", "品質情報", "均質番号"]
    labels = [
        "",
        "品質情報",
        "均質番号",
        *amount,
        *amount,
        "",
        "品質情報",
        "",
        "品質情報",
        "均質番号",
    ]
    out = [
        f"ダウンロードした時刻：{download}",
        "",
        ",".join(["", *[name] * len(items)]),
        ",".join(["年月日時", *items]),
        ",".join(["", *sub]),
        ",".join(["", *labels]),
    ]
    for clock, given in lines:
        cells = {**DEFAULT, **given}
        tv, tq = cells["temp"]
        pv, pn, pq_ = cells["precip"]
        sv, sn, sq = cells["sun"]
        wv, wq, dv, dq = cells["wind"]
        precip = [pv, pn, pq_, "1"] if official else [pv, pq_, "1"]
        sun = [sv, sn, sq, "1"] if official else [sv, sq, "1"]
        out.append(",".join([clock, tv, tq, "1", *precip, *sun, wv, wq, dv, dq, "1"]))
    return newline.join(out) + newline


# The fixture's lines, worked out by hand from its cells (JST - 9 h; quality 8 and 5 kept, others
# missing; 現象なし 1 is 0.0; 静穏 has no direction).
FIXTURE_ROWS = [
    (utc(2030, 12, 31, 16), 3.2, 0.0, 1.6, 135.0, 0.0),
    (utc(2030, 12, 31, 17), -0.7, 0.5, 0.3, N, 0.0),
    (utc(2030, 12, 31, 18), N, 1.0, 2.4, 0.0, 0.0),
    (utc(2030, 12, 31, 19), -1.1, N, N, N, 0.0),
    (utc(2030, 12, 31, 20), -2.0, N, N, N, N),
    (utc(2030, 12, 31, 21), -2.4, N, 4.4, N, N),
    (utc(2030, 12, 31, 22), -1.8, 0.0, 5.5, 90.0, 0.1),
    (utc(2030, 12, 31, 23), 0.4, 0.0, 6.1, 202.5, 0.6),
    (utc(2031, 1, 1, 0), N, N, N, N, N),
    (utc(2031, 1, 1, 1), 12.8, 12.5, 17.9, 292.5, 1.0),
    (utc(2031, 1, 31, 14), -5.3, 0.0, 0.9, 45.0, 0.0),
    (utc(2031, 1, 31, 15), -5.6, 0.0, 0.0, N, 0.0),
]

# (year, month, [(JST clock, UTC instant)]): month starts and ends, a leap day, 24:00 and 00:00.
CLOCKS = [
    (
        2031,
        1,
        [
            ("2031/1/1 1:00:00", utc(2030, 12, 31, 16)),
            ("2031/1/15 9:00:00", utc(2031, 1, 15, 0)),
            ("2031/1/20 18:00:00", utc(2031, 1, 20, 9)),
            ("2031/1/31 24:00:00", utc(2031, 1, 31, 15)),
        ],
    ),
    (
        2032,
        2,
        [
            ("2032/2/1 8:00:00", utc(2032, 1, 31, 23)),
            ("2032/2/29 23:00:00", utc(2032, 2, 29, 14)),
            ("2032/3/1 00:00:00", utc(2032, 2, 29, 15)),
        ],
    ),
    (
        2031,
        12,
        [
            ("2031/12/31 10:00:00", utc(2031, 12, 31, 1)),
            ("2032/1/1 00:00:00", utc(2031, 12, 31, 15)),
        ],
    ),
]


def test_parses_a_synthetic_amedas_page() -> None:
    parse = _parse()
    text = FIXTURE.read_text(encoding="utf-8")
    for station_id, newline in (("47999", "\n"), ("0123", "\r\n")):
        frame = parse(text.replace("\n", newline), station_id=station_id, year=2031, month=1)
        assert_frame_shape(frame, station_id)
        assert rows(frame) == FIXTURE_ROWS

    # JST clocks become UTC instants, over month ends, a leap day and both midnight spellings
    for official in (True, False):
        for year, month, clocks in CLOCKS:
            lines = [(clock, {"temp": (f"{i}.5", "8")}) for i, (clock, _) in enumerate(clocks)]
            frame = parse(
                page_text(lines, official=official), station_id="0598", year=year, month=month
            )
            assert_frame_shape(frame, "0598")
            got = rows(frame)
            assert [r[0] for r in got] == [want for _, want in clocks], (year, month)
            assert [r[1] for r in got] == [i + 0.5 for i in range(len(clocks))]

    # the 16 compass points, clockwise from north; a station without 現象なし情報 the same
    lines = [
        (f"2031/3/1 {i + 1}:00:00", {"wind": (f"{i}.1", "8", name, "8")})
        for i, name in enumerate(COMPASS)
    ]
    for official in (True, False):
        frame = parse(page_text(lines, official=official), station_id="1133", year=2031, month=3)
        got = rows(frame)
        assert [r[4] for r in got] == [22.5 * i for i in range(16)]
        assert [r[3] for r in got] == [round(i + 0.1, 6) for i in range(16)]


# (layouts, element, cells, expected (temp, precip, wind, wind_dir, sun) with the other elements at
# DEFAULT): the 品質情報 codes, the same marks printed in the cell, and 現象なし.
BOTH, OFFICIAL = (True, False), (True,)


def _expect(**changed) -> tuple:
    out = list(DEFAULT_VALUES)
    for key, value in changed.items():
        out["tpwds".index(key)] = value
    return tuple(out)


MARKS = [
    # 品質情報 codes, temperature
    ("q8", BOTH, "temp", ("12.3", "8"), _expect(t=12.3)),
    ("q8-negative", BOTH, "temp", ("-0.4", "8"), _expect(t=-0.4)),
    ("q5", BOTH, "temp", ("12.3", "5"), _expect(t=12.3)),
    ("q4", BOTH, "temp", ("12.3", "4"), _expect(t=N)),
    ("q2", BOTH, "temp", ("12.3", "2"), _expect(t=N)),
    ("q1", BOTH, "temp", ("12.3", "1"), _expect(t=N)),
    ("q0", BOTH, "temp", ("12.3", "0"), _expect(t=N)),
    ("blank-q8", BOTH, "temp", ("", "8"), _expect(t=N)),
    # precipitation
    ("p-q8", BOTH, "precip", ("3.5", "0", "8"), _expect(p=3.5)),
    ("p-q5", BOTH, "precip", ("3.5", "0", "5"), _expect(p=3.5)),
    ("p-q4", BOTH, "precip", ("3.5", "0", "4"), _expect(p=N)),
    ("p-zero-q4", BOTH, "precip", ("0.0", "0", "4"), _expect(p=N)),
    ("p-q2", BOTH, "precip", ("3.5", "0", "2"), _expect(p=N)),
    ("p-q1", BOTH, "precip", ("3.5", "0", "1"), _expect(p=N)),
    ("p-zero-q8", BOTH, "precip", ("0.0", "0", "8"), _expect(p=0.0)),
    ("p-blank-q8", BOTH, "precip", ("", "0", "8"), _expect(p=N)),
    ("p-none-zero", OFFICIAL, "precip", ("0", "1", "8"), _expect(p=0.0)),
    ("p-none-blank", OFFICIAL, "precip", ("", "1", "8"), _expect(p=0.0)),
    ("p-none-q0", OFFICIAL, "precip", ("0", "1", "0"), _expect(p=N)),
    # sunshine
    ("s-q5", BOTH, "sun", ("0.7", "0", "5"), _expect(s=0.7)),
    ("s-q4", BOTH, "sun", ("0.7", "0", "4"), _expect(s=N)),
    ("s-blank-q8", BOTH, "sun", ("", "0", "8"), _expect(s=N)),
    ("s-blank-q0", BOTH, "sun", ("", "0", "0"), _expect(s=N)),
    ("s-none-blank", OFFICIAL, "sun", ("", "1", "8"), _expect(s=0.0)),
    ("s-none-zero", OFFICIAL, "sun", ("0", "1", "8"), _expect(s=0.0)),
    # wind speed and direction, each by its own 品質情報
    ("w-q8", BOTH, "wind", ("4.2", "8", "南西", "8"), _expect(w=4.2, d=225.0)),
    ("w-q5", BOTH, "wind", ("4.2", "5", "南西", "5"), _expect(w=4.2, d=225.0)),
    ("w-q4", BOTH, "wind", ("4.2", "4", "南西", "4"), _expect(w=N, d=N)),
    ("w-calm", BOTH, "wind", ("0.2", "8", "静穏", "8"), _expect(w=0.2, d=N)),
    ("w-calm-zero", BOTH, "wind", ("0.0", "8", "静穏", "8"), _expect(w=0.0, d=N)),
    ("w-dir-q1", BOTH, "wind", ("4.2", "8", "南西", "1"), _expect(w=4.2, d=N)),
    # the marks printed in the cell (quality 8 beside them: the mark alone decides)
    ("t-paren", BOTH, "temp", ("12.3)", "8"), _expect(t=12.3)),
    ("t-paren-negative", BOTH, "temp", ("-4.5)", "8"), _expect(t=-4.5)),
    ("t-bracket", BOTH, "temp", ("12.3]", "8"), _expect(t=N)),
    ("t-hash", BOTH, "temp", ("12.3#", "8"), _expect(t=N)),
    ("t-cross", BOTH, "temp", ("×", "8"), _expect(t=N)),
    ("t-slashes", BOTH, "temp", ("///", "8"), _expect(t=N)),
    ("t-dashes", BOTH, "temp", ("--", "8"), _expect(t=N)),
    ("p-dashes", BOTH, "precip", ("--", "", "8"), _expect(p=0.0)),
    ("p-paren", BOTH, "precip", ("1.5)", "", "8"), _expect(p=1.5)),
    ("p-bracket", BOTH, "precip", ("0.5]", "", "8"), _expect(p=N)),
    ("p-hash", BOTH, "precip", ("0.5#", "", "8"), _expect(p=N)),
    ("p-cross", BOTH, "precip", ("×", "", "8"), _expect(p=N)),
    ("p-slashes", BOTH, "precip", ("///", "", "8"), _expect(p=N)),
    ("s-dashes", BOTH, "sun", ("--", "", "8"), _expect(s=0.0)),
    ("s-paren", BOTH, "sun", ("0.4)", "", "8"), _expect(s=0.4)),
    ("s-bracket", BOTH, "sun", ("0.4]", "", "8"), _expect(s=N)),
    ("s-cross", BOTH, "sun", ("×", "", "8"), _expect(s=N)),
    ("w-paren", BOTH, "wind", ("3.1)", "8", "北東)", "8"), _expect(w=3.1, d=45.0)),
    ("w-bracket", BOTH, "wind", ("3.1]", "8", "北東]", "8"), _expect(w=N, d=N)),
    ("w-dashes", BOTH, "wind", ("--", "8", "静穏", "8"), _expect(w=N, d=N)),
    ("w-cross", BOTH, "wind", ("×", "8", "×", "8"), _expect(w=N, d=N)),
]


@pytest.mark.parametrize(
    ("layouts", "element", "cells", "expected"),
    [pytest.param(*case[1:], id=case[0]) for case in MARKS],
)
def test_quality_marks_follow_jma_rules(
    layouts: tuple[bool, ...], element: str, cells: tuple[str, ...], expected: tuple
) -> None:
    parse = _parse()
    for official in layouts:
        lines = [
            ("2031/1/1 1:00:00", {}),
            ("2031/1/1 2:00:00", {element: cells}),
            ("2031/1/1 3:00:00", {}),
        ]
        frame = parse(page_text(lines, official=official), station_id="0602", year=2031, month=1)
        got = rows(frame)
        assert len(got) == 3, official
        assert got[1][1:] == expected, (official, cells)
        # the neighbouring hours are untouched by the mark
        assert got[0][1:] == got[2][1:] == DEFAULT_VALUES, official


# ---------------------------------------------------------------- cached pages on disk


def write_page(raw: Path, station: str, year: int, month: int, text: str, *, mtime: int = 0):
    """A cached page as the fetcher leaves it: Shift_JIS, CRLF, gzip'd, at its path."""
    path = raw / "amedas_hourly" / f"{year:04d}" / f"{station}_{year:04d}-{month:02d}.html.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = text.replace("\r\n", "\n").replace("\n", "\r\n").encode("cp932")
    path.write_bytes(gzip.compress(body, mtime=mtime))
    os.utime(path, (1_900_000_000 + mtime, 1_900_000_000 + mtime))
    return path


# Two stations (one of each layout) x three months; values a function of the station, the month and
# the hour, so a row cannot come from the wrong page.
TREE_STATIONS = (("0123", False), ("47999", True))
TREE_MONTHS = ((2031, 12), (2032, 1), (2032, 2))


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def tree_pages() -> list[dict]:
    """[{station, official, year, month, download (JST), lines: [(clock, cells, jst instant,
    (temp, precip, wind, wind_dir, sun))]}]; the last line is the next month's 00:00."""
    pages = []
    for si, (station, official) in enumerate(TREE_STATIONS):
        for mi, (year, month) in enumerate(TREE_MONTHS):
            index = si * len(TREE_MONTHS) + mi
            lines = []
            for k in range(5):
                if k < 4:
                    clock, jst = f"{year}/{month}/1 {k + 1}:00:00", datetime(year, month, 1, k + 1)
                else:
                    ny, nm = _next_month(year, month)
                    clock, jst = f"{ny}/{nm}/1 00:00:00", datetime(ny, nm, 1)
                temp = f"{si * 10 + month - 5 + k / 10:.1f}"
                precip = f"{0.5 * (k + 1) + si:.1f}"
                wind = f"{k + 1 + si / 10 + mi / 100:.2f}"
                direction = (3 * k + month + si) % 16
                sun = f"{0.1 * (k + 1):.1f}"
                cells = {
                    "temp": (temp, "8"),
                    "precip": (precip, "0", "8"),
                    "sun": (sun, "0", "8"),
                    "wind": (wind, "8", COMPASS[direction], "8"),
                }
                want = (float(temp), float(precip), float(wind), 22.5 * direction, float(sun))
                lines.append((clock, cells, jst.replace(tzinfo=JST), want))
            download = datetime(2033, 3, 1, 12) + timedelta(minutes=13 * index, seconds=index)
            pages.append(
                {
                    "station": station,
                    "official": official,
                    "year": year,
                    "month": month,
                    "download": download.replace(tzinfo=JST),
                    "lines": lines,
                }
            )
    return pages


def write_tree(raw: Path, pages: list[dict], *, mtime: int = 0) -> None:
    for page in pages:
        text = page_text(
            [(clock, cells) for clock, cells, _, _ in page["lines"]],
            official=page["official"],
            download=page["download"].strftime("%Y/%m/%d %H:%M:%S"),
        )
        write_page(raw, page["station"], page["year"], page["month"], text, mtime=mtime)


def configured_lag() -> timedelta:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    return timedelta(minutes=config["publication_lag_min"])


def expected_table(pages: list[dict]) -> list[dict]:
    lag = configured_lag()
    out = []
    for page in pages:
        for _, _, jst, (temp, precip, wind, direction, sun) in page["lines"]:
            obs = jst.astimezone(UTC)
            out.append(
                {
                    "jurisdiction": "jra",
                    "station_id": page["station"],
                    "obs_utc": obs,
                    "temp_c": temp,
                    "precip_mm": precip,
                    "wind_ms": wind,
                    "wind_dir_deg": direction,
                    "sunshine_h": sun,
                    "available_utc": obs + lag,
                    "ingested_utc": page["download"].astimezone(UTC),
                }
            )
    return sorted(out, key=lambda r: (r["station_id"], r["obs_utc"]))


def table_rows(path: Path) -> list[dict]:
    """The parquet file's rows as plain values: timestamps as UTC datetimes, floats rounded."""
    out = []
    for record in pq.read_table(path).to_pylist():
        row = {}
        for key, value in record.items():
            if isinstance(value, datetime):
                value = value.astimezone(UTC)
            elif isinstance(value, float):
                value = round(value, 6)
            row[key] = value
        out.append(row)
    return out


def test_the_build_reads_every_cached_page_into_one_sorted_table(tmp_path: Path) -> None:
    build = _build()
    raw = tmp_path / "raw" / "jma"
    pages = tree_pages()
    write_tree(raw, pages)
    (raw / "manifest.sqlite").write_bytes(b"not a page")  # nothing outside amedas_hourly is read
    out = tmp_path / "processed" / "jra" / "weather.parquet"

    assert Path(build(raw=raw, out=out)) == out
    table = pq.read_table(out)
    assert table.column_names == list(TABLE)
    schema = table.schema
    for column in ("jurisdiction", "station_id"):
        assert pa.types.is_string(schema.field(column).type) or pa.types.is_large_string(
            schema.field(column).type
        ), column
    for column in ("obs_utc", "available_utc", "ingested_utc"):
        kind = schema.field(column).type
        assert pa.types.is_timestamp(kind) and kind.unit == "us" and str(kind.tz) == "UTC", column
    for column in VALUES:
        assert schema.field(column).type == pa.float64(), column

    assert table_rows(out) == expected_table(pages)
    assert table.num_rows == len(TREE_STATIONS) * len(TREE_MONTHS) * 5


def test_rows_carry_publication_time(tmp_path: Path) -> None:
    build = _build()
    assert CONFIG.is_file(), CONFIG
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    assert config.get("publication_lag_min") == 120
    lag = configured_lag()

    raw = tmp_path / "raw" / "jma"
    write_tree(raw, tree_pages())
    got = table_rows(build(raw=raw, out=tmp_path / "weather.parquet"))
    assert len({r["obs_utc"] for r in got}) > 10
    for row in got:
        assert row["available_utc"] == row["obs_utc"] + lag, row
        assert row["available_utc"] > row["obs_utc"]


def test_missing_values_are_null_not_zero(tmp_path: Path) -> None:
    parse, build = _parse(), _build()
    # every element missing in every way JMA prints it, printed zeros included
    missing = [
        {
            "temp": ("0.0", "1"),
            "precip": ("0.0", "0", "4"),
            "sun": ("0.0", "0", "1"),
            "wind": ("0.0", "1", "北", "1"),
        },
        {
            "temp": ("", "8"),
            "precip": ("", "0", "8"),
            "sun": ("", "0", "8"),
            "wind": ("", "8", "", "8"),
        },
        {
            "temp": ("0.0", "0"),
            "precip": ("0", "1", "0"),
            "sun": ("0", "1", "0"),
            "wind": ("0.0", "0", "静穏", "0"),
        },
        {
            "temp": ("×", "8"),
            "precip": ("///", "", "8"),
            "sun": ("×", "", "8"),
            "wind": ("///", "8", "///", "8"),
        },
        {
            "temp": ("0.0]", "8"),
            "precip": ("0.0]", "", "8"),
            "sun": ("0.0#", "", "8"),
            "wind": ("0.0#", "8", "北#", "8"),
        },
        {
            "temp": ("0.0", "2"),
            "precip": ("0.0", "0", "2"),
            "sun": ("0.0", "0", "2"),
            "wind": ("0.0", "2", "北", "2"),
        },
    ]
    # genuine zeros beside them, which must stay 0.0
    zeros = {
        True: {
            "temp": ("0.0", "8"),
            "precip": ("0", "1", "8"),
            "sun": ("", "1", "8"),
            "wind": ("0.0", "8", "北", "8"),
        },
        False: {
            "temp": ("0.0", "5"),
            "precip": ("0.0", "0", "8"),
            "sun": ("0.0", "0", "8"),
            "wind": ("0.0", "5", "北", "5"),
        },
    }
    raw = tmp_path / "raw" / "jma"
    for station, official in (("0123", False), ("47999", True)):
        lines = [(f"2031/1/1 {h + 1}:00:00", cells) for h, cells in enumerate(missing)]
        lines.append(("2031/1/1 12:00:00", zeros[official]))
        text = page_text(lines, official=official)
        got = rows(parse(text, station_id=station, year=2031, month=1))
        assert [r[1:] for r in got[:-1]] == [(N, N, N, N, N)] * len(missing), official
        assert got[-1][1:] == (0.0, 0.0, 0.0, 0.0, 0.0), official
        write_page(raw, station, 2031, 1, text)

    out = build(raw=raw, out=tmp_path / "weather.parquet")
    table = pq.read_table(out)
    for column in VALUES:
        values = table.column(column)
        assert values.null_count == 2 * len(missing), column
        assert pc.sum(pc.is_nan(values.fill_null(1.0))).as_py() == 0, f"{column}: NaN, not null"
    zero_rows = [r for r in table_rows(out) if r["temp_c"] is not None]
    assert len(zero_rows) == 2
    assert all(r[c] == 0.0 for r in zero_rows for c in VALUES)


def test_rebuild_is_byte_stable(tmp_path: Path) -> None:
    build = _build()
    pages = tree_pages()
    first = tmp_path / "first" / "jma"
    write_tree(first, pages, mtime=0)
    a = build(raw=first, out=tmp_path / "a.parquet")
    b = build(raw=first, out=tmp_path / "b.parquet")
    # the same pages written in the reverse order, with other gzip and file times
    second = tmp_path / "second" / "jma"
    write_tree(second, list(reversed(pages)), mtime=12345)
    c = build(raw=second, out=tmp_path / "out" / "c.parquet")

    data = Path(a).read_bytes()
    assert pq.read_table(a).num_rows == len(TREE_STATIONS) * len(TREE_MONTHS) * 5
    assert Path(b).read_bytes() == data
    assert Path(c).read_bytes() == data


def test_the_weather_build_command_writes_the_default_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    pages = tree_pages()
    write_tree(data / "raw" / "jma", pages)
    default = data / "processed" / "jra" / "weather.parquet"

    result = CliRunner().invoke(app, ["japan", "weather", "build"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert default.is_file()
    assert table_rows(default) == expected_table(pages)

    reference = _build()(raw=data / "raw" / "jma", out=tmp_path / "reference.parquet")
    assert default.read_bytes() == Path(reference).read_bytes()
    assert Path(_build()()).resolve() == default.resolve()


def test_the_spec_carries_the_jma_attribution() -> None:
    assert SPEC.is_file(), SPEC
    assert ATTRIBUTION in SPEC.read_text(encoding="utf-8")


# ---------------------------------------------------------------- the real pages (local)


def _normalised(frame: pd.DataFrame) -> pd.DataFrame:
    """Values only: strings as object, timestamps as [us, UTC], numbers as float64."""
    out = frame.reset_index(drop=True).copy()
    for column in out.columns:
        if column in ("jurisdiction", "station_id"):
            out[column] = pd.Series([str(v) for v in out[column]], dtype=object)
        elif column.endswith("_utc"):
            out[column] = pd.to_datetime(out[column], utc=True).astype("datetime64[us, UTC]")
        else:
            out[column] = out[column].astype("float64")
    return out


def _existing_table() -> Path:
    try:
        path = paths.processed_dir("jra") / "weather.parquet"
    except paths.DataDirNotSet:
        pytest.skip(f"{paths.DATA_DIR_VAR} is not set: no existing weather table")
    if not path.is_file():
        pytest.skip(f"no existing weather table at {path}")
    return path


@pytest.mark.local
def test_a_real_cached_page_matches_the_existing_table(real_fixtures: Path, tmp_path: Path) -> None:
    pages = sorted((real_fixtures / "jma" / "amedas_hourly").glob("*/*.html.gz"))
    if not pages:
        pytest.skip(f"no cached JMA page under {real_fixtures / 'jma' / 'amedas_hourly'}")
    parse, build = _parse(), _build()
    names = sorted({page.name.split("_")[0] for page in pages})
    existing = pd.read_parquet(_existing_table(), filters=[("station_id", "in", names)])
    existing["station_id"] = [str(s) for s in existing["station_id"]]

    raw = tmp_path / "raw" / "jma"
    wanted = []
    for page in pages:
        station, month_key = page.name.removesuffix(".html.gz").split("_")
        year, month = (int(part) for part in month_key.split("-"))
        text = gzip.decompress(page.read_bytes()).decode("cp932")
        parsed = parse(text, station_id=station, year=year, month=month)

        # the page's month in JST: 1:00 of the 1st to 0:00 of the next month's 1st
        ny, nm = _next_month(year, month)
        start = datetime(year, month, 1, 1, tzinfo=JST).astimezone(UTC)
        end = datetime(ny, nm, 1, tzinfo=JST).astimezone(UTC)
        obs = existing["obs_utc"]
        want = existing[(existing["station_id"] == station) & (obs >= start) & (obs <= end)]
        assert len(want) > 0, page.name
        pd.testing.assert_frame_equal(
            _normalised(parsed[list(COLUMNS)]), _normalised(want[list(COLUMNS)]), obj=page.name
        )
        wanted.append(want)
        target = raw / "amedas_hourly" / page.parent.name / page.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(page, target)

    built = pd.read_parquet(build(raw=raw, out=tmp_path / "weather.parquet"))
    assert list(built.columns) == list(existing.columns)
    want = pd.concat(wanted).sort_values(["station_id", "obs_utc"], kind="stable")
    pd.testing.assert_frame_equal(_normalised(built), _normalised(want[list(built.columns)]))


@pytest.mark.local
def test_the_full_rebuild_reproduces_the_existing_table(tmp_path: Path) -> None:
    existing_path = _existing_table()
    raw = paths.raw_dir("jma")
    if not (raw / "amedas_hourly").is_dir():
        pytest.skip(f"no cached JMA pages under {raw / 'amedas_hourly'}")
    out = _build()(raw=raw, out=tmp_path / "weather.parquet")

    built = pd.read_parquet(out)
    existing = pd.read_parquet(existing_path)
    assert list(built.columns) == list(existing.columns)
    assert len(built) == len(existing)
    pd.testing.assert_frame_equal(_normalised(built), _normalised(existing))
