"""One cached JMA AMeDAS page: the hourly 過去の気象データ・ダウンロード CSV of one station-month
(#925, from #89's `parse_amedas_csv`; the rules are in docs/specs/weather.md). Pure: no files, no
network.

`parse_amedas_page` reads the decoded text (Shift_JIS by the caller, LF or CRLF). Columns are found
by the header rows (item, 風向 sub-row, 品質情報 / 現象なし情報 / 均質番号), never by position. A
value is kept when its own 品質情報 is 8 (正常値) or 5 (準正常値) and no missing mark is printed
in its cell (`)` keeps it; `]`, `#`, `×`, `///` do not); anything else is NaN, never 0. An amount
(precipitation, sunshine) printed `--`, or blank or 0 with 現象なし情報 1, is a genuine 0.0.
"""

from __future__ import annotations

import csv
import math
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

COLUMNS = ("station_id", "obs_utc", "temp_c", "precip_mm", "wind_ms", "wind_dir_deg", "sunshine_h")
VALUES = COLUMNS[2:]
JST = timezone(timedelta(hours=9))  # Japan keeps no daylight saving time

# column -> the item name in the CSV header, without its unit: 気温(℃) -> 気温
ITEMS = {"temp_c": "気温", "precip_mm": "降水量", "wind_ms": "風速", "sunshine_h": "日照時間"}
AMOUNTS = frozenset({"precip_mm", "sunshine_h"})  # sums over the hour: may be 現象なし
DIRECTION = "風向"  # the sub-row naming wind direction under 風速
QUALITY, NO_PHENOMENON, HOMOGENEITY = "品質情報", "現象なし情報", "均質番号"
LABELS = frozenset({QUALITY, NO_PHENOMENON, HOMOGENEITY})
# 8 正常値 and 5 準正常値 are kept; 4 資料不足値, 2 疑問値, 1 欠測, 0 and anything else are missing
KEPT_QUALITY = frozenset({"8", "5"})
KEPT_MARK = ")"  # 準正常値 printed in the cell: the value stands
MISSING_MARKS = ("]", "#")  # 資料不足値, 疑問値 printed in the cell: missing
NONE_SYMBOL = "--"  # 現象なし printed in symbol mode
COMPASS = {
    name: 22.5 * i
    for i, name in enumerate(
        ("北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
         "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西")
    )
}  # fmt: skip
CLOCK = re.compile(r"(\d{4})/(\d{1,2})/(\d{1,2}) (\d{1,2}):(\d{2})(?::(\d{2}))?")
# the download time on a page's first line, JST: ダウンロードした時刻：2026/11/25 17:02:51
DOWNLOADED = re.compile(
    r"ダウンロードした時刻：(\d{4})/(\d{1,2})/(\d{1,2}) (\d{1,2}):(\d{2}):(\d{2})"
)
_UNIT = re.compile(r"[(（].*$")


def _cell(row: list[str], j: int | None) -> str:
    return row[j].strip() if j is not None and j < len(row) else ""


def _obs_utc(clock: str) -> datetime | None:
    """The UTC instant of a JST clock `Y/M/D H:MM[:SS]`; 24:00 is 0:00 of the next day."""
    m = CLOCK.fullmatch(clock.strip())
    if m is None:
        return None
    y, mo, d, h, mi, s = (int(g or 0) for g in m.groups())
    if h > 24 or mi > 59 or s > 59 or (h == 24 and (mi or s)):
        raise ValueError(f"not a JMA hourly clock: {clock!r}")
    day = datetime(y, mo, d, tzinfo=JST)
    return (day + timedelta(hours=h, minutes=mi, seconds=s)).astimezone(timezone.utc)


def downloaded_utc(text: str) -> datetime:
    """The download time JMA prints on a page's first line (JST, to the second), in UTC."""
    m = DOWNLOADED.match(text.lstrip("﻿"))
    if m is None:
        raise ValueError("not a JMA download CSV: no ダウンロードした時刻 line")
    return datetime(*map(int, m.groups()), tzinfo=JST).astimezone(timezone.utc)


def _header_columns(header: list[list[str]]) -> dict[tuple[str, str, str], int]:
    """(item, part, label) -> column index: item without its unit, part the non-label sub-rows
    (風向 or ''), label 品質情報 / 現象なし情報 / 均質番号 or '' for the value itself."""
    columns: dict[tuple[str, str, str], int] = {}
    for j in range(1, max(len(row) for row in header)):
        item = _UNIT.sub("", _cell(header[0], j))
        if not item:
            continue
        subs = [_cell(row, j) for row in header[1:]]
        label = next((s for s in subs if s in LABELS), "")
        part = "/".join(s for s in subs if s and s not in LABELS)
        key = (item, part, label)
        if key in columns:
            raise ValueError(f"two columns for {key}: one station per download")
        columns[key] = j
    return columns


def _read(text: str, quality: str, none: str, column: str) -> float:
    """One cell by JMA's marks: its 品質情報 code first, then a mark printed in the cell."""
    if quality not in KEPT_QUALITY:
        return math.nan
    if text.endswith(KEPT_MARK):
        text = text[:-1].rstrip()
    elif text.endswith(MISSING_MARKS):
        return math.nan
    if column == "wind_dir_deg":
        return COMPASS.get(text, math.nan)  # 静穏 (calm), ×, /// have no direction
    if column in AMOUNTS and (text == NONE_SYMBOL or (not text and none == "1")):
        return 0.0  # 現象なし: no rain, no sun
    try:
        value = float(text)
    except ValueError:  # blank, ///, ×, --
        return math.nan
    return value if math.isfinite(value) else math.nan


def parse_amedas_page(html: str, *, station_id: str, year: int, month: int) -> pd.DataFrame:
    """One row per hourly line of a one-station JMA download of `year`-`month`: `COLUMNS`,
    station_id the caller's, obs_utc tz-aware UTC, the values float64 (NaN where missing).
    ValueError for anything that is not such a page, a line outside the month (1:00 JST of the
    1st to 0:00 JST of the next month's 1st) or an hour given twice."""
    rows = list(csv.reader(html.splitlines()))
    head = next((i for i, r in enumerate(rows) if r and r[0].strip() == "年月日時"), None)
    if head is None:
        raise ValueError("not a JMA download CSV: no 年月日時 header row")
    if head and len({c.strip() for c in rows[head - 1][1:]} - {""}) > 1:
        raise ValueError("a download of several stations: parse one station at a time")
    first = next((i for i in range(head + 1, len(rows)) if _obs_utc(_cell(rows[i], 0))), len(rows))
    columns = _header_columns(rows[head:first])

    # column -> (value, 品質情報, 現象なし情報) indices; an element the download does not hold (or
    # the station does not observe) has none and stays NaN
    spots: dict[str, tuple[int, int, int | None]] = {}
    elements = {
        **{c: (i, "") for c, i in ITEMS.items()},
        "wind_dir_deg": (ITEMS["wind_ms"], DIRECTION),
    }
    for column, (item, part) in elements.items():
        j = columns.get((item, part, ""))
        if j is None:
            continue
        quality = columns.get((item, part, QUALITY))
        if quality is None:
            raise ValueError(f"{item} {part} has no {QUALITY} column: download it with them")
        spots[column] = (j, quality, columns.get((item, part, NO_PHENOMENON)))
    reads = [(column, spots.get(column)) for column in VALUES]

    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    start = datetime(year, month, 1, 1, tzinfo=JST).astimezone(timezone.utc)
    end = datetime(ny, nm, 1, tzinfo=JST).astimezone(timezone.utc)
    seen: set[datetime] = set()
    records = []
    for row in rows[first:]:
        if not any(c.strip() for c in row):
            continue
        obs = _obs_utc(_cell(row, 0))
        if obs is None:
            raise ValueError(f"not an hourly line of a JMA download: {row[:1]!r}")
        if not start <= obs <= end:
            raise ValueError(f"{row[0]!r} is outside {year:04d}-{month:02d} (JST)")
        if obs in seen:
            raise ValueError(f"{row[0]!r} is given twice")
        seen.add(obs)
        records.append(
            [
                obs,
                *(
                    math.nan
                    if spot is None
                    else _read(_cell(row, spot[0]), _cell(row, spot[1]), _cell(row, spot[2]), c)
                    for c, spot in reads
                ),
            ]
        )
    frame = pd.DataFrame(records, columns=list(COLUMNS[1:]))
    frame["obs_utc"] = pd.to_datetime(frame["obs_utc"], utc=True).dt.as_unit("us")
    frame[list(VALUES)] = frame[list(VALUES)].astype("float64")
    frame.insert(0, "station_id", station_id)
    return frame
