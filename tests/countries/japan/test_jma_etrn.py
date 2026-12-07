"""JMA's 10-minute observations from the etrn history pages (#1282, epic #1185): the venue
stations' etrn and bosai ids, the page adapter and parser, and the backfill's station-days.

Contract pinned here (the coder follows it):

`countries/japan/jma/stations.py` (stations.yaml's layout is the coder's):
- `station_meta(station_id) -> obj` for every id of `all_stations()`, KeyError for any other: an
  object with `station_id`, `page_type` ("s1" exactly for a 5-digit 47xxx official station, else
  "a1"), `prec_no` (2-digit string), `block_no` (string, the station id itself), `amdno` (the
  5-digit key of bosai's amedastable.json, matched by location: Tokyo's 府中 is 44116, not
  Hiroshima's 67326; Kokura's 八幡 is Kitakyushu's 82056), `lat`, `lon` (decimal degrees).
  JMA's amdno starts with the station's prec_no. `station_for_venue` and `all_stations` keep
  their behaviour.

`countries/japan/jma/etrn.py`:
- `etrn_url(station_id, day) -> str`: https://www.data.jma.go.jp/stats/etrn/view/10min_<a1|s1>.php
  with prec_no, block_no (the station id as it is, leading zero kept), year, month, day.
- `day_task(station_id, day) -> FetchTask`: source `jma`, page_type `etrn_10min`, a key naming the
  station and the day, that url, year = the day's year, a plain GET, not mutable.
- `parse_etrn_10min(html, *, station_id, day) -> pandas.DataFrame`: one row per table row, in page
  order: `station_id` (the caller's), `interval_end_utc` (tz-aware UTC; the label is the JST end of
  the interval, `24:00` the next day's 00:00 JST), the values `precip_mm, temp_c, humidity_pct,
  wind_ms, wind_dir_deg, gust_ms, gust_dir_deg` (float64, NaN when missing) and a quality column
  `<value>_q` per value (strings): `ok` for a plain number, the mark itself for `)`, `]`, `#`, `×`,
  `///`, `--`, `calm` for 静穏, `blank` for an empty cell. A value with `)` is kept; `]`, `#`, `×`,
  `///`, blank are NaN, never 0; `--` is 0.0 for precipitation only (現象なし), NaN elsewhere; 静穏
  is a NaN direction beside its kept speed; the 16 compass points are degrees clockwise from north.
  Columns are found by header text (a1 and s1 layouts; pressure and sunshine ignored). ValueError:
  no 10-minute table (the notice page, a block page), a label off the 10-minute grid or outside
  00:10-24:00, a label given twice, a printed date that is not `day`.
- `unavailable_from(html) -> date | None`: the first viewable day the notice page names.
- `backfill_pairs(meetings, *, start, end) -> list[tuple[str, date]]`: `meetings` an iterable of
  (race_date: date, venue: str); each venue's station and its alternates x {race date, the day
  before}, within [start, end], each pair once, sorted by (date, station). KeyError: unknown venue.

Pages are synthetic (etrn_pages.py and its output under tests/fixtures/synthetic/jma/: station
架空, dates 2031). Expected values are written out here or from etrn_pages.day_values, never from
the code under test. The `local` tests read real pages under
`$HORSETRACK_DATA_DIR/fixtures/jma_etrn/` (never committed) and skip when they are absent.
"""

from __future__ import annotations

import importlib
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
import yaml

from horsetrack.countries.japan.jma import stations

# isort: split
import etrn_pages as ep

ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC = ROOT / "tests" / "fixtures" / "synthetic" / "jma"
A1_PAGE = SYNTHETIC / "etrn_10min_a1.html"
S1_PAGE = SYNTHETIC / "etrn_10min_s1.html"
NOTICE_PAGE = SYNTHETIC / "etrn_10min_unavailable.html"
UTC = timezone.utc
N = math.nan

VALUES = ep.VALUES
QUALITY = tuple(f"{v}_q" for v in VALUES)
COLUMNS = frozenset({"station_id", "interval_end_utc", *VALUES, *QUALITY})
MARKS = frozenset({"ok", ")", "]", "#", "×", "///", "--", "calm", "blank"})

ALL_STATIONS = (
    "47412", "47430", "47595", "1469", "47604", "1133",
    "1236", "1638", "0598", "0602", "47770", "0780",
)  # fmt: skip
VENUES = ("SAP", "HAK", "FKS", "NII", "TOK", "NAK", "CKY", "KYO", "HSN", "KOK")
# The racecourses (public), decimal degrees, to a few hundred metres.
RACECOURSES = {
    "SAP": (43.078, 141.326),
    "HAK": (41.784, 140.777),
    "FKS": (37.768, 140.479),
    "NII": (37.947, 139.179),
    "TOK": (35.664, 139.485),
    "NAK": (35.726, 139.961),
    "CKY": (35.066, 136.990),
    "KYO": (34.907, 135.728),
    "HSN": (34.780, 135.362),
    "KOK": (33.842, 130.882),
}


def etrn():
    """The module this ticket creates, imported per test so the station tests run on their own."""
    return importlib.import_module("horsetrack.countries.japan.jma.etrn")


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in km."""
    (lat1, lon1), (lat2, lon2) = (tuple(map(math.radians, p)) for p in (a, b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def venue_stations(venue: str) -> list[str]:
    """The venue's station then its alternates, from stations.yaml as #906 wrote it."""
    document = yaml.safe_load(Path(stations.__file__).with_name("stations.yaml").read_text("utf-8"))
    entries = (
        document
        if set(VENUES) <= set(document)
        else next(v for v in document.values() if isinstance(v, dict) and set(VENUES) <= set(v))
    )
    entry = entries[venue]
    return [stations.station_for_venue(venue), *(entry.get("alternates") or [])]


# ================================================================== station metadata


def test_every_station_carries_its_etrn_and_bosai_ids() -> None:
    assert stations.all_stations() == ALL_STATIONS  # unchanged: each venue's station, alternates
    amdnos = []
    for station in ALL_STATIONS:
        meta = stations.station_meta(station)
        assert meta.station_id == station
        official = len(station) == 5 and station.startswith("47")
        assert meta.page_type == ("s1" if official else "a1"), station
        assert meta.block_no == station, station
        assert isinstance(meta.prec_no, str) and re.fullmatch(r"\d{2}", meta.prec_no), station
        assert isinstance(meta.amdno, str) and re.fullmatch(r"\d{5}", meta.amdno), station
        # JMA numbers an AMeDAS point within its 府県 (prec_no)
        assert meta.amdno[:2] == meta.prec_no, (station, meta.amdno, meta.prec_no)
        assert isinstance(meta.lat, float) and isinstance(meta.lon, float), station
        assert 24.0 < meta.lat < 46.0 and 122.0 < meta.lon < 146.0, (station, meta.lat, meta.lon)
        amdnos.append(meta.amdno)
    assert len(set(amdnos)) == len(amdnos)


@pytest.mark.parametrize(
    ("venue", "page_type", "prec_no", "amdno"),
    [
        ("TOK", "a1", "44", "44116"),  # Tokyo's 府中, not Hiroshima's (67326)
        ("KOK", "a1", "82", "82056"),  # Kitakyushu's 八幡, not Shiga's or Hiroshima's
        ("SAP", "s1", "14", "14163"),
    ],
)
def test_same_named_stations_are_told_apart_by_place(
    venue: str, page_type: str, prec_no: str, amdno: str
) -> None:
    meta = stations.station_meta(stations.station_for_venue(venue))
    assert (meta.page_type, meta.prec_no, meta.amdno) == (page_type, prec_no, amdno)


def test_each_venue_station_lies_near_its_racecourse() -> None:
    for venue in VENUES:
        for station in venue_stations(venue):
            meta = stations.station_meta(station)
            distance = km((meta.lat, meta.lon), RACECOURSES[venue])
            assert distance < 30.0, (venue, station, round(distance, 1))


@pytest.mark.parametrize("station", ["9999", "", "47999", "1133 ", "TOK", "44116"])
def test_an_unknown_station_has_no_metadata(station: str) -> None:
    with pytest.raises(KeyError):
        stations.station_meta(station)


# ================================================================== the page adapter


@pytest.mark.parametrize(
    ("station", "day", "php", "prec_no"),
    [
        ("1133", date(2025, 11, 30), "10min_a1.php", 44),
        ("47412", date(2025, 11, 30), "10min_s1.php", 14),
        ("0780", date(2012, 1, 7), "10min_a1.php", 82),
        ("0598", date(2008, 6, 25), "10min_a1.php", 61),
        ("47770", date(2019, 12, 31), "10min_s1.php", 63),
    ],
)
def test_the_url_names_the_page_type_and_the_station_day(
    station: str, day: date, php: str, prec_no: int
) -> None:
    url = urlsplit(etrn().etrn_url(station, day))
    assert (url.scheme, url.hostname) == ("https", "www.data.jma.go.jp")
    assert url.path == f"/stats/etrn/view/{php}"
    query = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert int(query["prec_no"]) == prec_no
    assert query["block_no"] == station  # JMA's block number as written, leading zero kept
    assert (int(query["year"]), int(query["month"]), int(query["day"])) == (
        day.year,
        day.month,
        day.day,
    )


def test_one_cacheable_task_per_station_day() -> None:
    module = etrn()
    keys = set()
    for station in ("1133", "47412", "0598"):
        for day in (date(2024, 6, 1), date(2024, 6, 2), date(2025, 1, 1)):
            task = module.day_task(station, day)
            assert (task.source, task.page_type) == ("jma", "etrn_10min")
            assert task.url == module.etrn_url(station, day)
            assert task.year == day.year
            assert (task.method, task.body, task.mutable) == ("GET", None, False)
            assert station in task.key, task.key
            assert day.isoformat() in task.key or f"{day:%Y%m%d}" in task.key, task.key
            keys.add(task.key)
    assert len(keys) == 9


# ================================================================== the parser


def _expect(i: int, special: dict[int, dict[str, tuple[float, str]]], **base) -> dict:
    """Row i's expected {column: value} and {column_q: quality}: the generic numbers (quality
    ok), then the row's special cases."""
    values = ep.day_values(i)
    quality = dict.fromkeys(VALUES, "ok")
    for column, (value, mark) in {**base, **special.get(i, {})}.items():
        values[column], quality[column] = value, mark
    return {**values, **{f"{c}_q": q for c, q in quality.items()}}


def _same(got, want) -> bool:
    if isinstance(want, str):
        return got == want
    if want is None or (isinstance(want, float) and math.isnan(want)):
        return got is None or pd.isna(got)
    return not pd.isna(got) and round(float(got), 6) == round(float(want), 6)


def assert_rows(frame: pd.DataFrame, expected: dict[int, dict]) -> None:
    """Rows by 1-based index (row i = label i * 10 minutes) against their expected cells."""
    records = frame.to_dict("records")
    for i, want in expected.items():
        got = records[i - 1]
        wrong = {c: (got[c], w) for c, w in want.items() if not _same(got[c], w)}
        assert not wrong, (i, ep.label(i), wrong)


def assert_frame(frame: pd.DataFrame, station: str, day: date, rows: int = ep.ROWS) -> None:
    assert set(frame.columns) == COLUMNS
    assert len(frame) == rows
    assert [str(s) for s in frame["station_id"]] == [station] * rows
    assert isinstance(frame["interval_end_utc"].dtype, pd.DatetimeTZDtype)
    assert str(frame["interval_end_utc"].dt.tz) == "UTC"
    for column in VALUES:
        assert frame[column].dtype == "float64", column
    for column in QUALITY:
        assert all(isinstance(q, str) for q in frame[column]), column
        assert set(frame[column]) <= MARKS, (column, set(frame[column]) - MARKS)
    # the JST day's 10-minute grid, 00:10 to 24:00, in page order
    midnight_utc = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(hours=9)
    want = [midnight_utc + timedelta(minutes=10 * i) for i in range(1, rows + 1)]
    got = [pd.Timestamp(t).to_pydatetime() for t in frame["interval_end_utc"]]
    assert got == want


# What each special row of etrn_10min_a1.html parses to (etrn_pages.A1_SPECIAL holds its cells).
A1_EXPECT: dict[int, dict[str, tuple[float, str]]] = {
    6: {"temp_c": (3.4, ")")},
    7: {"temp_c": (N, "]")},
    8: {"humidity_pct": (N, "#")},
    9: {"precip_mm": (N, "×")},
    10: {"humidity_pct": (N, "///")},
    11: {
        "wind_ms": (0.1, "ok"),
        "wind_dir_deg": (N, "calm"),
        "gust_ms": (N, "///"),
        "gust_dir_deg": (N, "///"),
    },
    12: {"temp_c": (N, "blank")},
    13: {"precip_mm": (0.0, "--"), "temp_c": (N, "--")},
    14: {"wind_ms": (2.3, ")"), "wind_dir_deg": (45.0, ")")},
    15: {"precip_mm": (N, "]"), "gust_ms": (N, "#")},
    16: {"temp_c": (-0.3, ")")},
    18: {"wind_ms": (0.0, "ok"), "wind_dir_deg": (N, "calm")},
    19: {"gust_ms": (N, "×"), "gust_dir_deg": (N, "×")},
    20: {"wind_dir_deg": (N, "///")},
    21: {"humidity_pct": (N, "blank"), "precip_mm": (N, "blank")},
    31: {"humidity_pct": (100.0, ")")},
}
# etrn_10min_s1.html prints precipitation `--` on every row but 50-53; pressure (62, 63) and
# sunshine (64) marks are in columns the parser ignores.
S1_EXPECT: dict[int, dict[str, tuple[float, str]]] = {
    50: {"precip_mm": (0.5, "ok")},
    51: {"precip_mm": (1.0, ")")},
    52: {"precip_mm": (0.0, "ok")},
    53: {"precip_mm": (N, "///")},
    60: {"wind_ms": (0.2, "ok"), "wind_dir_deg": (N, "calm")},
    61: {"temp_c": (N, "×")},
}


def test_parses_the_synthetic_amedas_page() -> None:
    frame = etrn().parse_etrn_10min(
        A1_PAGE.read_text("utf-8"), station_id="1133", day=date(2031, 1, 5)
    )
    assert_frame(frame, "1133", date(2031, 1, 5))
    assert pd.Timestamp(frame["interval_end_utc"].iloc[0]) == pd.Timestamp(utc(2031, 1, 4, 15, 10))
    # 24:00 is the next day's 00:00 JST
    assert pd.Timestamp(frame["interval_end_utc"].iloc[-1]) == pd.Timestamp(utc(2031, 1, 5, 15))
    assert_rows(frame, {i: _expect(i, A1_EXPECT) for i in range(1, ep.ROWS + 1)})
    # the 16 compass points, clockwise from north, on both directions
    assert set(frame["wind_dir_deg"].dropna()) == {22.5 * k for k in range(16)}
    assert set(frame["gust_dir_deg"].dropna()) == {22.5 * k for k in range(16)}


def test_parses_the_synthetic_official_station_page() -> None:
    frame = etrn().parse_etrn_10min(
        S1_PAGE.read_text("utf-8"), station_id="47412", day=date(2031, 3, 1)
    )
    assert_frame(frame, "47412", date(2031, 3, 1))
    assert pd.Timestamp(frame["interval_end_utc"].iloc[0]) == pd.Timestamp(utc(2031, 2, 28, 15, 10))
    expected = {}
    for i in range(1, ep.ROWS + 1):
        none = {} if i in (50, 51, 52, 53) else {"precip_mm": (0.0, "--")}  # 現象なし is 0.0
        expected[i] = _expect(i, S1_EXPECT, **none)
    assert_rows(frame, expected)


@pytest.mark.parametrize(
    ("layout", "order"),
    [
        ("a1", ("humidity", "wind", "sun", "temp", "precip")),
        ("s1", ("temp", "wind", "pressure", "sun", "humidity", "precip")),
    ],
)
def test_columns_are_found_by_header_text(layout: str, order: tuple[str, ...]) -> None:
    day = date(2031, 7, 9)
    frame = etrn().parse_etrn_10min(
        ep.page(day, layout=layout, order=order), station_id="0598", day=day
    )
    assert_frame(frame, "0598", day)
    assert_rows(frame, {i: _expect(i, {}) for i in range(1, ep.ROWS + 1)})


@pytest.mark.parametrize(
    ("layout", "day", "checks"),
    [
        (
            "a1",
            date(2031, 1, 5),
            {1: utc(2031, 1, 4, 15, 10), 54: utc(2031, 1, 5), 143: utc(2031, 1, 5, 14, 50),
             144: utc(2031, 1, 5, 15)},
        ),
        ("a1", date(2031, 12, 31), {1: utc(2031, 12, 30, 15, 10), 144: utc(2031, 12, 31, 15)}),
        ("s1", date(2032, 2, 29), {1: utc(2032, 2, 28, 15, 10), 144: utc(2032, 2, 29, 15)}),
        ("s1", date(2032, 3, 1), {1: utc(2032, 2, 29, 15, 10), 90: utc(2032, 3, 1, 6)}),
    ],
)  # fmt: skip
def test_labels_are_jst_interval_ends(layout: str, day: date, checks: dict) -> None:
    frame = etrn().parse_etrn_10min(ep.page(day, layout=layout), station_id="1133", day=day)
    ends = [pd.Timestamp(t).to_pydatetime() for t in frame["interval_end_utc"]]
    assert {i: ends[i - 1] for i in checks} == checks


def _rows_with(change: str) -> list[tuple[str, dict]]:
    rows = [(ep.label(i), {}) for i in range(1, ep.ROWS + 1)]
    if change == "off-grid":
        rows[1] = ("00:15", {})
    elif change == "midnight-start":
        rows.insert(0, ("00:00", {}))
    elif change == "past-24":
        rows.append(("24:10", {}))
    elif change == "twice":
        rows.insert(2, ("00:20", {}))
    return rows


DAY = date(2031, 1, 5)


@pytest.mark.parametrize(
    ("html", "day"),
    [
        pytest.param(lambda: NOTICE_PAGE.read_text("utf-8"), date(2020, 3, 1), id="notice"),
        pytest.param(lambda: ep.BLOCK_PAGE, DAY, id="block-page"),
        pytest.param(lambda: ep.page(DAY, _rows_with("off-grid")), DAY, id="off-grid"),
        pytest.param(lambda: ep.page(DAY, _rows_with("midnight-start")), DAY, id="00:00"),
        pytest.param(lambda: ep.page(DAY, _rows_with("past-24")), DAY, id="24:10"),
        pytest.param(lambda: ep.page(DAY, _rows_with("twice")), DAY, id="twice"),
        pytest.param(lambda: A1_PAGE.read_text("utf-8"), date(2031, 1, 6), id="other-day"),
        pytest.param(lambda: A1_PAGE.read_text("utf-8"), date(2030, 1, 5), id="other-year"),
        pytest.param(lambda: ep.page(DAY, layout="s1"), date(2031, 5, 1), id="s1-other-day"),
    ],
)
def test_pages_that_are_not_the_day_are_refused(html, day: date) -> None:
    with pytest.raises(ValueError):
        etrn().parse_etrn_10min(html(), station_id="1133", day=day)


def test_the_notice_names_the_first_viewable_day() -> None:
    module = etrn()
    assert module.unavailable_from(NOTICE_PAGE.read_text("utf-8")) == date(2021, 7, 14)
    notice = ep.notice_page(date(2003, 11, 30), date(2008, 6, 25), layout="a1")
    assert module.unavailable_from(notice) == date(2008, 6, 25)
    for html in (A1_PAGE.read_text("utf-8"), S1_PAGE.read_text("utf-8"), ep.BLOCK_PAGE):
        assert module.unavailable_from(html) is None


# ================================================================== the backfill's station-days


def d(month: int, day: int, year: int = 2024) -> date:
    return date(year, month, day)


WHOLE_2024 = {"start": d(1, 1), "end": d(12, 31)}


def test_pairs_cover_each_station_on_race_days_and_the_day_before() -> None:
    meetings = [
        *[(d(6, 1), "TOK")] * 12,  # one row per race: the same meeting day twelve times
        *[(d(6, 2), "TOK")] * 12,
        (d(6, 2), "NII"),  # Matsuhama and its alternate, Niigata
        (d(6, 8), "HSN"),  # Toyonaka and its alternate, Kobe
    ]
    got = etrn().backfill_pairs(iter(meetings), **WHOLE_2024)
    assert got == [
        ("1133", d(5, 31)),
        ("1133", d(6, 1)),
        ("1469", d(6, 1)),
        ("47604", d(6, 1)),
        ("1133", d(6, 2)),
        ("1469", d(6, 2)),
        ("47604", d(6, 2)),
        ("0602", d(6, 7)),
        ("47770", d(6, 7)),
        ("0602", d(6, 8)),
        ("47770", d(6, 8)),
    ]
    assert all(isinstance(s, str) and type(day) is date for s, day in got)


@pytest.mark.parametrize(
    ("meetings", "days"),
    [
        # Saturday-Sunday: Fri, Sat, Sun once each, not four days
        ([(d(6, 1), "SAP"), (d(6, 2), "SAP")], [d(5, 31), d(6, 1), d(6, 2)]),
        # a holiday Monday too
        (
            [(d(9, 14), "SAP"), (d(9, 15), "SAP"), (d(9, 16), "SAP")],
            [d(9, 13), d(9, 14), d(9, 15), d(9, 16)],
        ),
        # two weekends in a row
        (
            [(d(6, 9), "SAP"), (d(6, 1), "SAP"), (d(6, 8), "SAP"), (d(6, 2), "SAP")],
            [d(5, 31), d(6, 1), d(6, 2), d(6, 7), d(6, 8), d(6, 9)],
        ),
        # one day apart across a month and a year end
        ([(d(1, 1, 2025), "SAP"), (d(12, 31), "SAP")], [d(12, 30), d(12, 31)]),
    ],
)
def test_consecutive_meeting_days_share_their_station_days(meetings, days) -> None:
    got = etrn().backfill_pairs(meetings, **WHOLE_2024)
    assert got == [("47412", day) for day in days]


@pytest.mark.parametrize(
    ("race_date", "expected"),
    [
        (d(1, 1), [d(1, 1)]),  # the day before is outside the window
        (d(12, 31), [d(12, 30), d(12, 31)]),
        (d(1, 1, 2025), [d(12, 31)]),  # only the day before is inside
        (d(1, 2, 2025), []),
        (d(12, 31, 2023), []),
    ],
)
def test_pairs_stay_inside_the_window(race_date: date, expected: list[date]) -> None:
    got = etrn().backfill_pairs([(race_date, "TOK")], **WHOLE_2024)
    assert got == [("1133", day) for day in expected]


def test_an_unknown_venue_is_refused() -> None:
    with pytest.raises(KeyError):
        etrn().backfill_pairs([(d(6, 1), "TOK"), (d(6, 1), "OOI")], **WHOLE_2024)


# ================================================================== the real pages (local)

# JMA's names of the venue stations (public), as bosai's amedastable.json prints them.
JMA_NAMES = {
    "47412": "札幌", "47430": "函館", "47595": "福島", "1469": "松浜", "47604": "新潟",
    "1133": "府中", "1236": "船橋", "1638": "大府", "0598": "京田辺", "0602": "豊中",
    "47770": "神戸", "0780": "八幡",
}  # fmt: skip


def _real(real_fixtures: Path) -> Path:
    folder = real_fixtures / "jma_etrn"
    if not folder.is_dir():
        pytest.skip(f"no real etrn pages under {folder}")
    return folder


@pytest.mark.local
def test_real_etrn_pages_parse(real_fixtures: Path) -> None:
    folder = _real(real_fixtures)
    module = etrn()

    def parsed(name: str, station: str, day: date) -> pd.DataFrame:
        path = folder / name
        if not path.is_file():
            pytest.skip(f"missing {path}")
        frame = module.parse_etrn_10min(path.read_text("utf-8"), station_id=station, day=day)
        assert_frame(frame, station, day)
        return frame

    tokyo = parsed("a1_1133_2025-11-30.html", "1133", date(2025, 11, 30))
    assert pd.Timestamp(tokyo["interval_end_utc"].iloc[-1]) == pd.Timestamp(utc(2025, 11, 30, 15))
    assert tokyo["temp_c"].notna().all() and (tokyo["temp_c_q"] == "ok").all()

    sapporo = parsed("s1_47412_2025-11-30.html", "47412", date(2025, 11, 30))
    none = sapporo[sapporo["precip_mm_q"] == "--"]
    assert len(none) > 0 and (none["precip_mm"] == 0.0).all()

    old = parsed("a1_1133_2008-11-30.html", "1133", date(2008, 11, 30))
    assert old["humidity_pct"].isna().all() and (old["humidity_pct_q"] == "///").all()

    older = parsed("a1_1133_2004-11-28.html", "1133", date(2004, 11, 28))
    calm = older[older["wind_dir_deg_q"] == "calm"]
    assert len(calm) > 0
    assert calm["wind_dir_deg"].isna().all() and (calm["wind_ms"] == 0.0).all()
    assert older["gust_ms"].isna().all() and (older["gust_ms_q"] == "///").all()

    with pytest.raises(ValueError):  # the page's printed day is the 30th
        module.parse_etrn_10min(
            (folder / "a1_1133_2025-11-30.html").read_text("utf-8"),
            station_id="1133",
            day=date(2025, 11, 29),
        )

    notice = (folder / "s1_47412_2003-11-30.html").read_text("utf-8")
    assert module.unavailable_from(notice) == date(2008, 6, 25)
    assert module.unavailable_from((folder / "a1_1133_2025-11-30.html").read_text("utf-8")) is None
    with pytest.raises(ValueError):
        module.parse_etrn_10min(notice, station_id="47412", day=date(2003, 11, 30))


@pytest.mark.local
def test_station_amdno_matches_the_bosai_table(real_fixtures: Path) -> None:
    path = _real(real_fixtures) / "amedastable.json"
    if not path.is_file():
        pytest.skip(f"missing {path}")
    table = json.loads(path.read_text("utf-8"))
    for station in ALL_STATIONS:
        meta = stations.station_meta(station)
        entry = table[meta.amdno]
        place = (entry["lat"][0] + entry["lat"][1] / 60, entry["lon"][0] + entry["lon"][1] / 60)
        assert entry["kjName"] == JMA_NAMES[station], (station, meta.amdno, entry["kjName"])
        assert km(place, (meta.lat, meta.lon)) < 3.0, (station, meta.amdno, place)
