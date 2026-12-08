"""JMA's live AMeDAS feed (bosai) normalized into #1282's 10-minute row (#1280;
docs/specs/weather.md, The live poll). Pure: no network, no files.

The feed is the JSON jma.go.jp's own pages read, an undocumented internal endpoint:
`latest_time.txt` is the instant of the newest observation (the cheap change check), and
`point/<amdno>/<YYYYMMDD>_<HH>.json` is one station's 3-hour block (HH = 00, 03, ... 21 JST), an
object keyed by the observation time "YYYYMMDDHHMMSS" (JST), each element `[value, quality]`.

An observation time is the JST end of its 10-minute interval, so the 00:00 observation of a day is
etrn's 24:00 row of the day before. Quality 0 keeps the value ("ok"); any other code is not "ok":
the value is dropped (NaN) and the flag keeps the code as `bosai:<code>`, since JMA documents no
mapping for this feed. A null value is NaN with "null" (or the code's flag), a field the
observation lacks (bosai has no 10-minute gust) NaN with "absent", never 0. `windDirection` is the
16-point code, k x 22.5 degrees from north (16 = 0.0), wind-from; 0 is calm: NaN with "calm", the
speed kept, as etrn writes 静穏.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from horsetrack.countries.japan.jma import etrn

HOST = "www.jma.go.jp"
BASE = "https://" + HOST + "/bosai/amedas/data"
LATEST_URL = BASE + "/latest_time.txt"
JST = etrn.JST
FIELDS = {  # bosai element -> the table's value column
    "precipitation10m": "precip_mm",
    "temp": "temp_c",
    "humidity": "humidity_pct",
    "wind": "wind_ms",
    "windDirection": "wind_dir_deg",
}
LIVE_VALUES = tuple(FIELDS.values())  # the value columns bosai carries (not the gusts)
OK, NULL, ABSENT, CALM = "ok", "null", "absent", "calm"
KEY_FORMAT = "%Y%m%d%H%M%S"


def parse_latest_time(text: str) -> datetime:
    """latest_time.txt's ISO instant as an aware UTC datetime; ValueError for anything else."""
    at = datetime.fromisoformat(text.strip())
    if at.utcoffset() is None:
        raise ValueError(f"latest_time without an offset: {text.strip()!r}")
    return at.astimezone(timezone.utc)


def block_url(amdno: str, day: date, hour: int) -> str:
    """The station's 3-hour block starting at `hour` JST of `day`."""
    return f"{BASE}/point/{amdno}/{day:%Y%m%d}_{hour:02d}.json"


def block_of(at: datetime) -> tuple[date, int]:
    """(JST date, block hour) of the block holding the observation at the aware instant `at`."""
    local = at.astimezone(JST)
    return local.date(), local.hour // 3 * 3


def blocks_between(start: datetime, end: datetime) -> list[tuple[date, int]]:
    """Every block from the one holding `start` to the one holding `end`, in order."""
    first, last = block_of(start), block_of(end)
    out, cursor = [], datetime(first[0].year, first[0].month, first[0].day, first[1], tzinfo=JST)
    stop = datetime(last[0].year, last[0].month, last[0].day, last[1], tzinfo=JST)
    while cursor <= stop:
        out.append((cursor.date(), cursor.hour))
        cursor += timedelta(hours=3)
    return out


def _value(element: object, column: str) -> tuple[float, str]:
    if element is None:
        return math.nan, ABSENT
    if not isinstance(element, list) or not element:
        return math.nan, f"bad:{str(element)[:12]}"
    value = element[0]
    quality = element[1] if len(element) > 1 else 0
    flag = OK if quality == 0 else f"bosai:{quality}"
    if value is None:
        return math.nan, (NULL if flag == OK else flag)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return math.nan, f"bad:{str(value)[:12]}"
    if flag != OK:
        return math.nan, flag
    if column == "wind_dir_deg":
        code = int(value)
        if code == 0:
            return math.nan, CALM
        if not 1 <= code <= 16 or code != value:
            return math.nan, f"bad:{value}"
        return (code % 16) * 22.5, OK
    return float(value), OK


def parse_block(body: bytes, *, station_id: str) -> pd.DataFrame:
    """One block's rows (columns `etrn.COLUMNS`, sorted by interval_end_utc) for `station_id`;
    ValueError when the body is not a JSON object of observations."""
    try:
        document = json.loads(body)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"not a bosai block: {exc}") from None
    if not isinstance(document, dict):
        raise ValueError(f"not a bosai block: a JSON {type(document).__name__}")
    rows = []
    for key, observation in document.items():
        try:
            local = datetime.strptime(key, KEY_FORMAT).replace(tzinfo=JST)
        except (TypeError, ValueError):
            raise ValueError(f"not a bosai block: observation key {key!r}") from None
        if not isinstance(observation, dict):
            raise ValueError(f"not a bosai block: observation {key} is not an object")
        row: dict[str, object] = {"interval_end_utc": local.astimezone(timezone.utc)}
        for column in etrn.VALUES:
            row[column], row[f"{column}_q"] = math.nan, ABSENT
        for element, column in FIELDS.items():
            row[column], row[f"{column}_q"] = _value(observation.get(element), column)
        rows.append(row)
    rows.sort(key=lambda r: r["interval_end_utc"])
    return pd.DataFrame(
        {
            "station_id": np.array([station_id] * len(rows), dtype=object),
            "interval_end_utc": pd.DatetimeIndex([r["interval_end_utc"] for r in rows], tz="UTC"),
            **{c: np.array([r[c] for r in rows], dtype="float64") for c in etrn.VALUES},
            **{c: np.array([r[c] for r in rows], dtype=object) for c in etrn.QUALITY},
        },
        columns=list(etrn.COLUMNS),
    )
