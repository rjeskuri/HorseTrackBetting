"""JMA's 10-minute observations from the 過去の気象データ検索 (etrn) history pages (#1282; the rules
are in docs/specs/weather.md, The 10-minute table). Pure but for the station file: no network.

One page per station-day: `10min_s1.php` for an official (SYNOP) station, `10min_a1.php` for an
AMeDAS one, each a table `tablefix1` of 144 rows labelled with the JST end of their 10-minute
interval, 00:10 to 24:00. `parse_etrn_10min` finds the columns by header text, keeps JMA's mark
per value in a `<value>_q` column and never turns a missing value into 0. A day before the
station's first viewable 10-minute day gets a notice page instead (`unavailable_from`).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import lxml.etree
import numpy as np
import pandas as pd

from horsetrack.core.ingest.types import FetchTask
from horsetrack.countries.japan.jma.stations import station_meta, venue_stations

SOURCE, PAGE_TYPE = "jma", "etrn_10min"
HOST = "www.data.jma.go.jp"
URL = "https://" + HOST + "/stats/etrn/view/10min_{page_type}.php"
JST = timezone(timedelta(hours=9))
ROWS = 144  # 00:10 ... 24:00
VALUES = (
    "precip_mm",
    "temp_c",
    "humidity_pct",
    "wind_ms",
    "wind_dir_deg",
    "gust_ms",
    "gust_dir_deg",
)
QUALITY = tuple(f"{v}_q" for v in VALUES)
COLUMNS = ("station_id", "interval_end_utc", *VALUES, *QUALITY)
DIRECTIONS = frozenset({"wind_dir_deg", "gust_dir_deg"})
COMPASS = {
    name: 22.5 * i
    for i, name in enumerate(
        ("北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
         "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西")
    )
}  # fmt: skip
CALM = "静穏"
KEPT = frozenset({"ok", ")"})  # a plain number, 準正常値: the value stands
SUFFIX_MARKS = (")", "]", "#")  # 準正常値, 資料不足値, 疑問値, printed after a value
WHOLE_MARKS = frozenset({"///", "×"})  # 欠測 (and 障害)
NONE_MARK = "--"  # 現象なし: 0.0 for precipitation, NaN elsewhere
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
LABEL = re.compile(r"(\d{1,2}):(\d{2})")
PRINTED_DAY = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
NOTICE = re.compile(r"10分値データの閲覧可能な日は、?\s*(\d{4})年(\d{1,2})月(\d{1,2})日以降")
PAGE_FILE = re.compile(r"(?P<station>\d+)_(?P<day>\d{4}-\d{2}-\d{2})\.html\.gz")
_SPACE = " \t\r\n\xa0　"


def etrn_url(station_id: str, day: date) -> str:
    """The station-day's 10-minute page (KeyError for a station without metadata)."""
    meta = station_meta(station_id)
    query = {"prec_no": meta.prec_no, "block_no": meta.block_no, "year": day.year,
             "month": day.month, "day": day.day, "view": ""}  # fmt: skip
    return URL.format(page_type=meta.page_type) + "?" + urlencode(query)


def day_task(station_id: str, day: date) -> FetchTask:
    """One cacheable GET per station-day, kept at raw/jma/etrn_10min/<YYYY>/<station>_<day>."""
    key = f"{station_id}_{day.isoformat()}"
    return FetchTask(SOURCE, PAGE_TYPE, key, etrn_url(station_id, day), day.year)


def _text(element) -> str:
    return unicodedata.normalize("NFKC", "".join(element.itertext())).strip(_SPACE)


def _cells(row) -> list:
    return [cell for cell in row if cell.tag in ("td", "th")]


def _printed_day(doc) -> date | None:
    for heading in doc.iter("h3"):
        text = _text(heading)
        m = PRINTED_DAY.search(text)
        if m and "10分ごとの値" in text:
            return date(int(m[1]), int(m[2]), int(m[3]))
    return None


def _header_paths(rows: list) -> list[list[str]]:
    """Each column's header texts top-down (rowspan and colspan spread, repeats dropped)."""
    grid: dict[tuple[int, int], str] = {}
    for r, row in enumerate(rows):
        c = 0
        for cell in _cells(row):
            while (r, c) in grid:
                c += 1
            text = _text(cell)
            for dr in range(int(cell.get("rowspan") or 1)):
                for dc in range(int(cell.get("colspan") or 1)):
                    grid[(r + dr, c + dc)] = text
            c += int(cell.get("colspan") or 1)
    width = max((c for _, c in grid), default=-1) + 1
    out = []
    for c in range(width):
        path: list[str] = []
        for r in range(len(rows)):
            text = grid.get((r, c), "")
            if text and (not path or path[-1] != text):
                path.append(text)
        out.append(path)
    return out


def _columns(paths: list[list[str]]) -> dict[str, int]:
    """column name -> index, read off the header texts. Pressure, sunshine and anything else
    are ignored; ValueError when a column the table needs is missing."""
    found: dict[str, int] = {}
    kind = None  # in the wind group: "wind" (平均) or "gust" (最大瞬間), carried to its 風向
    for j, path in enumerate(paths):
        joined = "".join(path)
        if "時分" in joined:
            found.setdefault("time", j)
        elif "降水量" in joined:
            found.setdefault("precip_mm", j)
        elif "気温" in joined:
            found.setdefault("temp_c", j)
        elif "湿度" in joined:
            found.setdefault("humidity_pct", j)
        elif "風向" in joined or "風速" in joined:
            if any("最大瞬間" in t for t in path):
                kind = "gust"
            elif any("平均" in t for t in path):
                kind = "wind"
            if kind is None:
                continue
            leaf = path[-1]
            direction = leaf.startswith("風向") and not leaf.startswith("風向・風速")
            found.setdefault(f"{kind}_dir_deg" if direction else f"{kind}_ms", j)
    missing = [c for c in ("time", *VALUES) if c not in found]
    if missing:
        raise ValueError(f"10-minute table without the columns {missing}")
    return found


def _value(text: str, column: str) -> tuple[float, str]:
    """(value, quality) of one cell; see the module docstring and docs/specs/weather.md."""
    if not text:
        return math.nan, "blank"
    if text in WHOLE_MARKS:
        return math.nan, text
    if text == NONE_MARK:
        return (0.0 if column == "precip_mm" else math.nan), NONE_MARK
    core, mark = text, "ok"
    if core[-1] in SUFFIX_MARKS:
        core, mark = core[:-1].strip(_SPACE), core[-1]
    if column in DIRECTIONS:
        if core == CALM:
            return math.nan, "calm"
        degrees = COMPASS.get(core)
        if degrees is None:
            return math.nan, text[:16]  # an unknown mark: kept as printed, never a value
        return (degrees if mark in KEPT else math.nan), mark
    if NUMBER.fullmatch(core):
        return (float(core) if mark in KEPT else math.nan), mark
    return math.nan, text[:16]


def parse_etrn_10min(html: str, *, station_id: str, day: date) -> pd.DataFrame:
    """The page's rows in page order: station_id, interval_end_utc (UTC), the values (float64,
    NaN when missing) and their `_q` quality marks. ValueError when the page is not `day`'s
    10-minute table: no table, a printed date that is not `day`, a label off the 10-minute grid
    or outside 00:10-24:00, a label given twice, a row of another width."""
    try:
        doc = lxml.etree.HTML(html)
    except lxml.etree.LxmlError as exc:  # an empty or undecodable body
        raise ValueError(f"not an HTML page: {exc}") from None
    tables = [] if doc is None else doc.xpath('//table[@id="tablefix1"]')
    if not tables:
        raise ValueError("no 10-minute table (tablefix1) on the page")
    printed = _printed_day(doc)
    if printed != day:
        raise ValueError(f"the page is printed for {printed}, not {day}")
    rows = tables[0].xpath("./tr|./thead/tr|./tbody/tr")
    head = 0
    while head < len(rows) and {c.tag for c in _cells(rows[head])} == {"th"}:
        head += 1
    paths = _header_paths(rows[:head])
    columns = _columns(paths)
    midnight = datetime(day.year, day.month, day.day, tzinfo=JST).astimezone(timezone.utc)
    ends: list[datetime] = []
    seen: set[int] = set()
    data: dict[str, list] = {c: [] for c in (*VALUES, *QUALITY)}
    for row in rows[head:]:
        # body cells are ASCII numbers and marks or JMA's own words: no normalisation needed
        cells = ["".join(td.itertext()).strip(_SPACE) for td in _cells(row)]
        if len(cells) != len(paths):
            raise ValueError(f"a row of {len(cells)} cells in a table of {len(paths)} columns")
        label = cells[columns["time"]]
        m = LABEL.fullmatch(label)
        minutes = int(m[1]) * 60 + int(m[2]) if m else -1
        if m is None or int(m[2]) >= 60 or minutes % 10 or not 10 <= minutes <= 1440:
            raise ValueError(f"{label!r} is not a 10-minute label from 00:10 to 24:00")
        if minutes in seen:
            raise ValueError(f"{label} is given twice")
        seen.add(minutes)
        ends.append(midnight + timedelta(minutes=minutes))
        for column in VALUES:
            value, quality = _value(cells[columns[column]], column)
            data[column].append(value)
            data[f"{column}_q"].append(quality)
    return pd.DataFrame(
        {
            "station_id": np.array([station_id] * len(ends), dtype=object),
            "interval_end_utc": pd.DatetimeIndex(ends, tz="UTC"),
            **{c: np.array(data[c], dtype="float64") for c in VALUES},
            **{c: np.array(data[c], dtype=object) for c in QUALITY},
        },
        columns=list(COLUMNS),
    )


def whole_day(frame: pd.DataFrame, day: date) -> bool:
    """Whether the parsed page has the day's 24:00 row (the next day's 00:00 JST): a page taken
    before the day ended has not."""
    end = datetime(day.year, day.month, day.day, tzinfo=JST) + timedelta(days=1)
    return bool((frame["interval_end_utc"] == pd.Timestamp(end).tz_convert("UTC")).any())


def observed(frame: pd.DataFrame) -> bool:
    """Whether any value of the page was observed."""
    return bool(frame[list(VALUES)].notna().to_numpy().any())


def unavailable_from(html: str) -> date | None:
    """The first viewable 10-minute day JMA's notice page names, None for any other page."""
    if "閲覧可能な日" not in html:
        return None
    m = NOTICE.search(unicodedata.normalize("NFKC", html))
    return date(int(m[1]), int(m[2]), int(m[3])) if m else None


def backfill_pairs(
    meetings: Iterable[tuple[date, str]], *, start: date, end: date
) -> list[tuple[str, date]]:
    """(station_id, day) for every venue's station and alternates on each race date and the day
    before, within [start, end], each once, sorted by (day, station). KeyError: unknown venue."""
    stations: dict[str, tuple[str, ...]] = {}
    out: set[tuple[str, date]] = set()
    for race_date, venue in meetings:
        if venue not in stations:
            stations[venue] = venue_stations(venue)
        day = race_date.date() if isinstance(race_date, datetime) else race_date
        for d in (day - timedelta(days=1), day):
            if start <= d <= end:
                out.update((station, d) for station in stations[venue])
    return sorted(out, key=lambda pair: (pair[1], pair[0]))


def cached_pages(raw: Path) -> Iterator[tuple[str, date, Path]]:
    """(station, day, path) of every page under `raw/etrn_10min`, sorted by station then day;
    other files (quarantined `.blocked`, kept `.prev`) are not pages. ValueError for a page in
    another year's folder."""
    found = []
    for path in (Path(raw) / PAGE_TYPE).glob("*/*.html.gz"):
        m = PAGE_FILE.fullmatch(path.name)
        if m is None:
            continue
        day = date.fromisoformat(m["day"])
        if path.parent.name != f"{day.year:04d}":
            raise ValueError(f"{path}: a {day.year} page in the {path.parent.name} folder")
        found.append((m["station"], day, path))
    yield from sorted(found, key=lambda page: page[:2])
