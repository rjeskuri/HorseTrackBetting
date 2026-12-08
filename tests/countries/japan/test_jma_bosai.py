"""JMA's live bosai AMeDAS feed normalized into #1282's 10-minute row (#1280, epic #1185).

Contract pinned here (the coder follows it). Module `horsetrack.countries.japan.jma.bosai`:

- `LATEST_URL` = "https://www.jma.go.jp/bosai/amedas/data/latest_time.txt" (the cheap change
  check); `parse_latest_time(text) -> datetime`: its ISO instant ("2024-12-14T15:50:00+09:00",
  surrounding whitespace allowed) as an aware UTC datetime.
- `block_url(amdno, day, hour) -> str`:
  "https://www.jma.go.jp/bosai/amedas/data/point/<amdno>/<YYYYMMDD>_<HH>.json" (HH two digits).
- `block_of(at) -> (date, hour)`: the JST 3-hour block (hour 0, 3, ... 21) holding the
  observation at the aware instant `at`. Block HH holds the observations HH:00 to HH+2:50 JST.
- `parse_block(body, *, station_id) -> pandas.DataFrame`: one block's JSON (bytes) as #1282's
  rows: columns `etrn.COLUMNS` (station_id, interval_end_utc, the values `etrn.VALUES`, their
  `_q` quality strings), one row per observation key ("YYYYMMDDHHMMSS", JST), sorted by
  interval_end_utc. An observation time is the JST end of its 10-minute interval (the 00:00
  observation ends the interval 23:50-24:00 of the day before, the instant etrn labels 24:00);
  `interval_end_utc` is that instant in UTC (tz-aware). `station_id` is the block_no given, not
  the amdno. Values: `precipitation10m` -> precip_mm, `temp` -> temp_c, `humidity` ->
  humidity_pct, `wind` -> wind_ms, `windDirection` -> wind_dir_deg; each `[value, quality]`.
  Quality 0 is "ok" and keeps the value; a null value is NaN (never 0) with a quality other than
  "ok"; a non-zero quality is not "ok"; a field the observation lacks (bosai has no 10-minute
  gust) is NaN with a quality other than "ok". A slot with no observation key adds no row.
  `windDirection` is JMA's 16-point code: k (1..16) is k x 22.5 degrees clockwise from north,
  wind-from (1 NNE, 4 E, 8 S, 12 W, 16 N = 0.0, the etrn table's degrees); 0 is calm: a NaN
  direction with quality "calm" beside its kept speed, as etrn writes 静穏.
  A body that is not a JSON object of observations is a ValueError.

Payloads are synthetic and inline; expected values are written here, never computed by the
code under test.
"""

from __future__ import annotations

import importlib
import json
import math
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
import pytest

from horsetrack.countries.japan.jma import etrn

UTC = timezone.utc


def bosai():
    return importlib.import_module("horsetrack.countries.japan.jma.bosai")


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).tz_convert("UTC")


def obs(
    *,
    temp: Any = 12.0,
    precip: Any = 0.0,
    wind: Any = 3.0,
    direction: Any = 4,
    humidity: Any = 50.0,
    q: int = 0,
) -> dict[str, list]:
    return {
        "temp": [temp, q],
        "humidity": [humidity, q],
        "precipitation10m": [precip, q],
        "precipitation1h": [precip, q],
        "wind": [wind, q],
        "windDirection": [direction, q],
        "pressure": [1013.2, q],
    }


def body(observations: dict[str, dict]) -> bytes:
    return json.dumps(observations).encode("utf-8")


def parse(observations: dict[str, dict], station: str = "1133") -> pd.DataFrame:
    return bosai().parse_block(body(observations), station_id=station)


# ------------------------------------------------------------------------- URLs and blocks


def test_urls_name_the_station_and_its_three_hour_block() -> None:
    b = bosai()
    assert b.LATEST_URL == "https://www.jma.go.jp/bosai/amedas/data/latest_time.txt"
    assert (
        b.block_url("44116", date(2024, 12, 14), 15)
        == "https://www.jma.go.jp/bosai/amedas/data/point/44116/20241214_15.json"
    )
    assert (
        b.block_url("61326", date(2025, 1, 5), 0)
        == "https://www.jma.go.jp/bosai/amedas/data/point/61326/20250105_00.json"
    )


@pytest.mark.parametrize(
    ("at", "expected"),
    [
        ("2024-12-14T06:50:00Z", (date(2024, 12, 14), 15)),  # 15:50 JST
        ("2024-12-14T06:00:00Z", (date(2024, 12, 14), 15)),  # 15:00 JST opens block 15
        ("2024-12-14T05:59:00Z", (date(2024, 12, 14), 12)),  # 14:59 JST
        ("2024-12-13T15:00:00Z", (date(2024, 12, 14), 0)),  # 00:00 JST: the next JST day
        ("2024-12-13T14:50:00Z", (date(2024, 12, 13), 21)),  # 23:50 JST
        ("2024-12-13T21:00:00Z", (date(2024, 12, 14), 6)),  # 06:00 JST
    ],
)
def test_block_of_is_the_jst_three_hour_block(at: str, expected: tuple[date, int]) -> None:
    assert bosai().block_of(datetime.fromisoformat(at.replace("Z", "+00:00"))) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-12-14T15:50:00+09:00", "2024-12-14T06:50:00+00:00"),
        ("2024-12-14T00:00:00+09:00\n", "2024-12-13T15:00:00+00:00"),
    ],
)
def test_latest_time_is_an_aware_utc_instant(text: str, expected: str) -> None:
    got = bosai().parse_latest_time(text)
    assert got.utcoffset() is not None
    assert got == datetime.fromisoformat(expected)


# ------------------------------------------------------------------------- the rows


def test_a_block_becomes_ten_minute_rows_in_utc() -> None:
    observations = {
        f"20241214{15 + m // 60:02d}{m % 60:02d}00": obs(
            temp=10.0 + i, precip=0.5 * i, wind=1.0 + i, humidity=40.0 + i
        )
        for i, m in enumerate(range(0, 60, 10))
    }
    # keys in reverse order: the rows are sorted by time whatever the JSON order
    frame = parse(dict(reversed(list(observations.items()))))
    assert set(etrn.COLUMNS) <= set(frame.columns)
    assert len(frame) == 6
    assert list(frame["station_id"]) == ["1133"] * 6  # the block_no, not the amdno 44116
    assert list(frame["interval_end_utc"]) == [
        ts(f"2024-12-14T06:{m:02d}:00Z") for m in range(0, 60, 10)
    ]
    assert list(frame["temp_c"]) == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    assert list(frame["precip_mm"]) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert list(frame["wind_ms"]) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert list(frame["humidity_pct"]) == [40.0, 41.0, 42.0, 43.0, 44.0, 45.0]
    assert list(frame["wind_dir_deg"]) == [90.0] * 6
    for column in ("temp_c_q", "precip_mm_q", "wind_ms_q", "wind_dir_deg_q", "humidity_pct_q"):
        assert list(frame[column]) == ["ok"] * 6, column


def test_a_missing_observation_adds_no_row_and_a_null_value_is_nan() -> None:
    frame = parse(
        {
            "20241214150000": obs(temp=10.0),
            "20241214151000": obs(temp=None, precip=None),
            # 15:20 absent: no observation, no row
            "20241214153000": obs(temp=11.5),
        }
    )
    assert list(frame["interval_end_utc"]) == [
        ts("2024-12-14T06:00Z"),
        ts("2024-12-14T06:10Z"),
        ts("2024-12-14T06:30Z"),
    ]
    middle = frame.iloc[1]
    assert math.isnan(middle["temp_c"]) and math.isnan(middle["precip_mm"])  # never 0
    assert middle["temp_c_q"] != "ok" and middle["precip_mm_q"] != "ok"
    assert middle["wind_ms"] == 3.0 and middle["wind_ms_q"] == "ok"
    assert list(frame["temp_c"].iloc[[0, 2]]) == [10.0, 11.5]


def test_quality_flags_carry_over() -> None:
    plain = obs(temp=9.0)
    flagged = obs(temp=9.0)
    flagged["temp"] = [9.0, 1]
    frame = parse({"20241214150000": plain, "20241214151000": flagged})
    assert frame.iloc[0]["temp_c_q"] == "ok"
    assert frame.iloc[1]["temp_c_q"] != "ok"
    assert frame.iloc[1]["wind_ms_q"] == "ok"  # one value's flag, not the row's


def test_fields_bosai_lacks_are_missing_not_zero() -> None:
    frame = parse({"20241214150000": obs()})
    row = frame.iloc[0]
    for column in ("gust_ms", "gust_dir_deg"):
        assert math.isnan(row[column]), column
        assert row[f"{column}_q"] != "ok", column


@pytest.mark.parametrize(
    ("code", "degrees"),
    [
        (1, 22.5),
        (2, 45.0),
        (4, 90.0),
        (6, 135.0),
        (8, 180.0),
        (11, 247.5),
        (12, 270.0),
        (15, 337.5),
        (16, 0.0),
    ],
)
def test_the_sixteen_point_code_is_degrees_from_north(code: int, degrees: float) -> None:
    row = parse({"20241214150000": obs(direction=code)}).iloc[0]
    assert row["wind_dir_deg"] == degrees
    assert row["wind_dir_deg_q"] == "ok"


def test_code_zero_is_calm_with_its_speed_kept() -> None:
    row = parse({"20241214150000": obs(direction=0, wind=0.2)}).iloc[0]
    assert math.isnan(row["wind_dir_deg"])
    assert row["wind_dir_deg_q"] == "calm"
    assert row["wind_ms"] == 0.2 and row["wind_ms_q"] == "ok"


def test_the_midnight_block_ends_on_the_previous_utc_day() -> None:
    frame = parse(
        {
            "20241214000000": obs(temp=3.0),
            "20241214001000": obs(temp=2.9),
            "20241214025000": obs(temp=2.0),
        },
        station="0598",
    )
    # 00:00 JST of the 14th ends the interval 23:50-24:00 of the 13th: etrn's 24:00 row of
    # 2024-12-13, i.e. 2024-12-13 15:00 UTC
    assert list(frame["interval_end_utc"]) == [
        ts("2024-12-13T15:00Z"),
        ts("2024-12-13T15:10Z"),
        ts("2024-12-13T17:50Z"),
    ]
    assert list(frame["temp_c"]) == [3.0, 2.9, 2.0]
    assert list(frame["station_id"]) == ["0598"] * 3


@pytest.mark.parametrize("payload", [b"<html><body>blocked</body></html>", b"[1, 2]", b""])
def test_a_body_that_is_not_a_block_is_refused(payload: bytes) -> None:
    with pytest.raises(ValueError):
        bosai().parse_block(payload, station_id="1133")
