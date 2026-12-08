"""The race-day live weather poll (#1280, epic #1185): bosai blocks polled through core.ingest
into #1282's 10-minute rows with first-seen times, the arrived-by-d rule, the race-day schedule,
the lag log and the live-vs-etrn comparison.

Contract pinned here (the coder follows it). Module `horsetrack.countries.japan.jma.live`:

- `poll(stations, *, now_utc, store) -> report`: one poll of the station ids (block_no, as in
  `stations.yaml`) through `core.ingest`'s Fetcher (source "jma"): `bosai.LATEST_URL` first, then
  each station's block(s) at `bosai.block_url(station_meta(s).amdno, ...)`, requested afresh
  (never served from the cache); raw payloads land under the data dir. `store` is a path the
  module owns (file or directory) holding what the polls saw. When latest_time.txt is unchanged
  since the store's last poll, no block is requested. No observation is lost when the latest
  time moves into the next block. A station whose block fails (an HTTP error, a body that is not
  a block) is a failure, `report.failures` lists `(station_id, reason)`, the store records it,
  and the other stations are still polled.
- `read_live(store) -> DataFrame`: one row per station x interval, columns `etrn.COLUMNS` plus
  `source` ("bosai"), `first_seen_utc` (the `now_utc` of the first poll that saw the row; a
  later poll never moves it) and `available_utc` = interval_end_utc + `ten_minute_lag_min` of
  config/jma.yaml (the history's rule, read from the config).
- `as_of(rows, d) -> DataFrame`: the rows that count at the decision time d:
  `first_seen_utc <= d` and `available_utc <= d` (both inclusive).
- `lag_log(store) -> DataFrame`, columns `station_id, field, interval_end_utc, first_seen_utc,
  lag_min, error`: per station, field (a value column of the table: precip_mm, temp_c,
  humidity_pct, wind_ms, wind_dir_deg) and interval, the first poll that saw that field with a
  value and its lag (first_seen minus interval end, minutes), error null; plus one row per
  failure (that station, the poll's time as first_seen_utc, the reason as error).
- `lag_summary(lag_log) -> DataFrame`: per station and field: `n`, `median_min`, `p95_min`
  (linear interpolation), `max_min` over the lag rows, and `failures` (that station's failure
  rows); a station that only failed still has a row.
- `compare_with_etrn(live_rows, etrn_rows) -> DataFrame`, columns `station_id,
  interval_end_utc, field, live, etrn`: one row per value of an interval both sides have that
  differs (NaN on both sides is equal; NaN on one side differs), over the fields live carries
  (not the gusts, which bosai lacks).
- `poll_plan(now_utc, meetings) -> tuple[str, ...]`: `meetings` maps (race_date, venue) to that
  meeting's last post (aware UTC). The stations to poll now: the meetings of now's JST date
  whose window, 06:00 JST to the last post, holds now; each venue's `venue_stations`. Any
  weekday: the calendar decides (a Monday holiday meeting is polled, a Saturday without one is
  not).
- `launch_agent() -> dict`: the LaunchAgent: `horsetrack japan weather live --unattended` every
  600 s (`StartInterval`), not kept alive, a label under `horsetrack.japan.`, logs under
  `logs_dir("japan")`. CLI: `horsetrack japan weather live --print-launchd` prints
  `plistlib.dumps(launch_agent())` and changes nothing; `--install-launchd` exists (never run
  here: nothing is installed by these tests).

Offline: the bosai site is a fake behind httpx.MockTransport wired through `Fetcher.__init__`
(fake clock and sleep), the data dir is tmp, payloads are synthetic and inline.
"""

from __future__ import annotations

import importlib
import json
import math
import plistlib
import random
import re
import shutil
import socket
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from horsetrack.core import config as core_config
from horsetrack.core import paths
from horsetrack.core.ingest.fetcher import Fetcher

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "src" / "horsetrack" / "countries" / "japan" / "config"
UTC = timezone.utc
JMA = "www.jma.go.jp"
LATEST_PATH = "/bosai/amedas/data/latest_time.txt"
BLOCK_PATH = re.compile(r"/bosai/amedas/data/point/(\d{5})/(\d{8}_\d{2})\.json")
TOK_AMDNO, KYO_AMDNO = "44116", "61326"  # stations 1133 (Fuchu) and 0598 (Kyotanabe)
FIELDS = ("precip_mm", "temp_c", "humidity_pct", "wind_ms", "wind_dir_deg")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _plain(text: str) -> str:
    """CLI output without ANSI escapes: typer colours help under CI (GITHUB_ACTIONS)."""
    return _ANSI.sub("", text)


def live():
    return importlib.import_module("horsetrack.countries.japan.jma.live")


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).tz_convert("UTC")


def obs(*, temp: float = 12.0, precip: Any = 0.0, wind: float = 3.0, direction: int = 4) -> dict:
    out = {
        "temp": [temp, 0],
        "humidity": [55.0, 0],
        "precipitation10m": [precip, 0],
        "precipitation1h": [precip, 0],
        "wind": [wind, 0],
        "windDirection": [direction, 0],
    }
    if precip is None:
        del out["precipitation10m"]
    return out


def jst_key(day: str, hhmm: str) -> str:
    return day.replace("-", "") + hhmm.replace(":", "") + "00"


# ------------------------------------------------------------------------- the fake site


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


@dataclass
class FakeBosai:
    latest: str = "2024-12-14T15:50:00+09:00"
    blocks: dict[tuple[str, str], Any] = field(default_factory=dict)  # (amdno, YYYYMMDD_HH)
    requests: list[str] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(str(request.url))
        if request.url.host != JMA:
            return httpx.Response(404)
        path = request.url.path
        if path == LATEST_PATH:
            return httpx.Response(200, text=self.latest)
        match = BLOCK_PATH.fullmatch(path)
        value = self.blocks.get(match.groups()) if match else None
        if value is None:
            return httpx.Response(404)
        if isinstance(value, int):
            return httpx.Response(value)
        if isinstance(value, bytes):
            return httpx.Response(200, content=value)
        return httpx.Response(200, content=json.dumps(value).encode("utf-8"))

    def block_requests(self) -> list[str]:
        return [u for u in self.requests if "/point/" in u]


@dataclass
class World:
    data: Path
    site: FakeBosai
    store: Path


def _network_forbidden(*args: object, **kwargs: object) -> None:
    raise RuntimeError("real network access in an offline test (a request outside the Fetcher?)")


@pytest.fixture
def jma_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A copy of Japan's config directory; `set(key=value)` rewrites jma.yaml's top-level keys."""
    countries = tmp_path / "countries"
    shutil.copytree(CONFIG_DIR, countries / "japan" / "config")
    path = countries / "japan" / "config" / "jma.yaml"
    monkeypatch.setattr(core_config, "_COUNTRIES", countries)
    core_config.load_country_yaml.cache_clear()

    def set_(**values: Any) -> None:
        document = yaml.safe_load(path.read_text("utf-8"))
        document.update(values)
        path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
        core_config.load_country_yaml.cache_clear()

    yield set_
    core_config.load_country_yaml.cache_clear()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jma_config) -> World:
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    monkeypatch.setenv("HORSETRACK_USER_AGENT", "horsetrack-tests/0 (offline)")
    clock = FakeClock()
    site = FakeBosai()
    original = Fetcher.__init__

    def offline_init(self: Fetcher, source: str, *, http: Any, **kwargs: Any) -> None:
        kwargs.update(
            transport=httpx.MockTransport(site.handler),
            sleep=clock.sleep,
            clock=clock,
            rng=random.Random(7),
        )
        original(self, source, http=http, **kwargs)

    monkeypatch.setattr(Fetcher, "__init__", offline_init)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    for target, attr in (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    ):
        monkeypatch.setattr(target, attr, _network_forbidden)
    return World(data, site, data / "processed" / "jra" / "weather_live")


def block(day: str, times: list[str], **values: Any) -> dict[str, dict]:
    return {jst_key(day, t): obs(temp=10.0 + i / 10, **values) for i, t in enumerate(times)}


FIFTEEN = ["15:00", "15:10", "15:20", "15:30", "15:40", "15:50"]


def rows_by_end(frame: pd.DataFrame, station: str = "1133") -> dict[pd.Timestamp, pd.Series]:
    mine = frame[frame["station_id"] == station]
    return {row["interval_end_utc"]: row for _, row in mine.iterrows()}


# ------------------------------------------------------------------------- the poll


def test_a_poll_writes_the_venue_rows_with_first_seen_and_availability(world: World) -> None:
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", FIFTEEN)
    seen = utc("2024-12-14T06:57:00Z")
    report = live().poll(["1133"], now_utc=seen, store=world.store)
    assert list(report.failures) == []

    assert any(u.endswith(LATEST_PATH) for u in world.site.requests)
    assert f"https://{JMA}/bosai/amedas/data/point/{TOK_AMDNO}/20241214_15.json" in (
        world.site.requests
    )
    rows = live().read_live(world.store)
    ends = [ts(f"2024-12-14T06:{m:02d}:00Z") for m in range(0, 60, 10)]
    assert sorted(rows["interval_end_utc"]) == ends
    by_end = rows_by_end(rows)
    assert [by_end[e]["temp_c"] for e in ends] == [10.0, 10.1, 10.2, 10.3, 10.4, 10.5]
    assert {by_end[e]["wind_dir_deg"] for e in ends} == {90.0}
    assert set(rows["source"]) == {"bosai"}
    assert set(rows["first_seen_utc"]) == {pd.Timestamp(seen)}
    for end in ends:
        assert by_end[end]["available_utc"] == end + timedelta(minutes=20)
    # the raw payloads stay outside the tree, under the data dir
    assert any(p.is_file() for p in (world.data / "raw").rglob("*"))


def test_availability_follows_the_configured_lag(world: World, jma_config) -> None:
    jma_config(ten_minute_lag_min=35)
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", FIFTEEN)
    live().poll(["1133"], now_utc=utc("2024-12-14T06:57:00Z"), store=world.store)
    rows = live().read_live(world.store)
    assert len(rows) == 6
    for _, row in rows.iterrows():
        assert row["available_utc"] == row["interval_end_utc"] + timedelta(minutes=35)


def test_a_repeated_poll_keeps_each_rows_first_seen(world: World) -> None:
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", FIFTEEN)
    first, second = utc("2024-12-14T06:57:00Z"), utc("2024-12-14T07:07:00Z")
    live().poll(["1133"], now_utc=first, store=world.store)

    world.site.latest = "2024-12-14T16:00:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", [*FIFTEEN, "16:00"])
    live().poll(["1133"], now_utc=second, store=world.store)

    rows = live().read_live(world.store)
    assert len(rows) == 7  # one row per interval, never one per poll
    by_end = rows_by_end(rows)
    for m in range(0, 60, 10):
        assert by_end[ts(f"2024-12-14T06:{m:02d}Z")]["first_seen_utc"] == pd.Timestamp(first)
    assert by_end[ts("2024-12-14T07:00Z")]["first_seen_utc"] == pd.Timestamp(second)


def test_an_unchanged_latest_time_requests_no_block(world: World) -> None:
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", FIFTEEN)
    live().poll(["1133"], now_utc=utc("2024-12-14T06:57:00Z"), store=world.store)
    before = len(world.site.block_requests())
    assert before >= 1
    total = len(world.site.requests)

    live().poll(["1133"], now_utc=utc("2024-12-14T06:59:00Z"), store=world.store)
    assert len(world.site.block_requests()) == before
    assert len(world.site.requests) == total + 1  # latest_time.txt only
    rows = live().read_live(world.store)
    assert len(rows) == 6
    assert set(rows["first_seen_utc"]) == {pd.Timestamp(utc("2024-12-14T06:57:00Z"))}


def test_no_observation_is_lost_when_the_block_rolls_over(world: World) -> None:
    noon = ["12:00", "12:10", "14:30", "14:40"]
    world.site.latest = "2024-12-14T14:40:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_12")] = block("2024-12-14", noon)
    live().poll(["1133"], now_utc=utc("2024-12-14T05:47:00Z"), store=world.store)

    second = utc("2024-12-14T06:07:00Z")
    world.site.latest = "2024-12-14T15:00:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_12")] = block("2024-12-14", [*noon, "14:50"])
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", ["15:00"])
    live().poll(["1133"], now_utc=second, store=world.store)

    by_end = rows_by_end(live().read_live(world.store))
    assert by_end[ts("2024-12-14T05:50Z")]["first_seen_utc"] == pd.Timestamp(second)  # 14:50
    assert by_end[ts("2024-12-14T06:00Z")]["first_seen_utc"] == pd.Timestamp(second)  # 15:00
    assert by_end[ts("2024-12-14T05:40Z")]["first_seen_utc"] == pd.Timestamp(
        utc("2024-12-14T05:47:00Z")
    )


def test_the_midnight_poll_reads_the_new_days_block(world: World) -> None:
    world.site.latest = "2024-12-14T00:00:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_00")] = block("2024-12-14", ["00:00"])
    world.site.blocks[(TOK_AMDNO, "20241213_21")] = block("2024-12-13", ["23:40", "23:50"])
    seen = utc("2024-12-13T15:07:00Z")
    live().poll(["1133"], now_utc=seen, store=world.store)
    assert any(u.endswith(f"/{TOK_AMDNO}/20241214_00.json") for u in world.site.requests)
    by_end = rows_by_end(live().read_live(world.store))
    row = by_end[ts("2024-12-13T15:00Z")]  # 00:00 JST of the 14th: etrn's 24:00 of the 13th
    assert row["temp_c"] == 10.0
    assert row["first_seen_utc"] == pd.Timestamp(seen)


@pytest.mark.parametrize("answer", [404, b"<html>maintenance</html>"], ids=["http-404", "html"])
def test_a_failed_station_is_logged_and_the_others_still_polled(world: World, answer: Any) -> None:
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", FIFTEEN)
    world.site.blocks[(KYO_AMDNO, "20241214_15")] = answer
    seen = utc("2024-12-14T06:57:00Z")
    report = live().poll(["0598", "1133"], now_utc=seen, store=world.store)

    assert [station for station, _reason in report.failures] == ["0598"]
    rows = live().read_live(world.store)
    assert set(rows["station_id"]) == {"1133"}
    assert len(rows) == 6

    log = live().lag_log(world.store)
    failed = log[log["error"].notna()]
    assert list(failed["station_id"]) == ["0598"]
    assert list(failed["first_seen_utc"]) == [pd.Timestamp(seen)]
    assert set(log[log["error"].isna()]["station_id"]) == {"1133"}


# ------------------------------------------------------------------------- the lag log


def test_the_lag_log_times_each_field_from_its_first_value(world: World) -> None:
    first, second = utc("2024-12-14T06:57:00Z"), utc("2024-12-14T07:07:00Z")
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = {
        jst_key("2024-12-14", "15:40"): obs(temp=9.0),
        jst_key("2024-12-14", "15:50"): obs(temp=9.5, precip=None),  # rain not in yet
    }
    live().poll(["1133"], now_utc=first, store=world.store)
    world.site.latest = "2024-12-14T16:00:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = {
        jst_key("2024-12-14", "15:40"): obs(temp=9.0),
        jst_key("2024-12-14", "15:50"): obs(temp=9.5, precip=0.5),
        jst_key("2024-12-14", "16:00"): obs(temp=9.4),
    }
    live().poll(["1133"], now_utc=second, store=world.store)

    log = live().lag_log(world.store)
    lags = {
        (r["field"], r["interval_end_utc"]): r["lag_min"]
        for _, r in log[log["error"].isna()].iterrows()
    }
    assert lags[("temp_c", ts("2024-12-14T06:50Z"))] == 7.0
    assert lags[("precip_mm", ts("2024-12-14T06:50Z"))] == 17.0
    assert lags[("temp_c", ts("2024-12-14T06:40Z"))] == 17.0
    assert lags[("wind_ms", ts("2024-12-14T07:00Z"))] == 7.0
    assert {f for f, _ in lags} == set(FIELDS)
    # the row itself was first seen at the first poll
    row = rows_by_end(live().read_live(world.store))[ts("2024-12-14T06:50Z")]
    assert row["first_seen_utc"] == pd.Timestamp(first)


# Catch-up rows (review of #1280). A poll only watches an interval arrive when the interval ended
# no earlier than the poll's previous 10-minute slot (floor10(poll) - 10 min) and, when the station
# had an earlier successful poll, not before that poll. Rows a poll pulls from older intervals (a
# station's first poll, the first poll after a failure gap or the overnight pause) are catch-up:
# stored and read by read_live as usual, but no arrival lag. lag_log may drop them or keep them
# flagged `catch_up=True`; either way lag_summary leaves them out.


def counted_lags(log: pd.DataFrame, fld: str = "temp_c") -> dict[pd.Timestamp, float]:
    """The lag rows that count as arrivals for one field: error null and not flagged catch-up."""
    rows = log[log["error"].isna() & (log["field"] == fld)]
    if "catch_up" in rows:
        rows = rows[~rows["catch_up"].fillna(False).astype(bool)]
    return {r["interval_end_utc"]: r["lag_min"] for _, r in rows.iterrows()}


def summary_of(store: Path, fld: str = "temp_c") -> pd.Series:
    summary = live().lag_summary(live().lag_log(store))
    return summary[(summary["station_id"] == "1133") & (summary["field"] == fld)].iloc[0]


def test_a_stations_first_poll_counts_only_the_intervals_it_saw_arrive(world: World) -> None:
    # first poll ever at 08:57 JST: the 06 block brings 06:00..08:50 JST
    times = [f"{h:02d}:{m:02d}" for h in (6, 7, 8) for m in range(0, 60, 10)]
    world.site.latest = "2024-12-14T08:50:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_06")] = block("2024-12-14", times)
    live().poll(["1133"], now_utc=utc("2024-12-13T23:57:00Z"), store=world.store)

    assert len(live().read_live(world.store)) == 18  # every row is still stored
    log = live().lag_log(world.store)
    # 08:40 and 08:50 JST could be seen arriving; 06:00..08:30 JST (lags 27..177) are catch-up
    expected = {ts("2024-12-13T23:40Z"): 17.0, ts("2024-12-13T23:50Z"): 7.0}
    for fld in FIELDS:
        assert counted_lags(log, fld) == expected, fld
    temp = summary_of(world.store)
    assert temp["n"] == 2 and temp["median_min"] == 12.0 and temp["max_min"] == 17.0


def test_the_first_poll_after_the_overnight_pause_counts_only_fresh_intervals(world: World) -> None:
    sat = [f"{h:02d}:{m:02d}" for h in (15, 16) for m in range(0, 60, 10)][:10]  # 15:00..16:30
    world.site.latest = "2024-12-14T16:30:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block("2024-12-14", sat)
    live().poll(["1133"], now_utc=utc("2024-12-14T07:37:00Z"), store=world.store)  # Sat 16:37

    # Sunday 06:07 JST: state holds Saturday's 16:30, so Sat 15/18/21 and Sun 00/03/06 are read
    world.site.latest = "2024-12-15T06:00:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block(
        "2024-12-14", [*sat, "16:40", "16:50", "17:50"]
    )
    world.site.blocks[(TOK_AMDNO, "20241214_18")] = block("2024-12-14", ["18:00", "20:50"])
    world.site.blocks[(TOK_AMDNO, "20241214_21")] = block("2024-12-14", ["23:50"])
    world.site.blocks[(TOK_AMDNO, "20241215_00")] = block("2024-12-15", ["00:00", "02:50"])
    world.site.blocks[(TOK_AMDNO, "20241215_03")] = block("2024-12-15", ["03:00", "05:50"])
    world.site.blocks[(TOK_AMDNO, "20241215_06")] = block("2024-12-15", ["06:00"])
    report = live().poll(["1133"], now_utc=utc("2024-12-14T21:07:00Z"), store=world.store)
    assert report.polled == ["1133"]

    rows = live().read_live(world.store)
    assert len(rows) == 10 + 3 + 2 + 1 + 2 + 2 + 1  # the overnight rows are stored all the same
    assert ts("2024-12-14T07:40Z") in set(rows["interval_end_utc"])  # Sat 16:40, seen on Sunday
    # Saturday's poll saw 16:20 and 16:30 arrive; Sunday's saw 05:50 and 06:00, nothing older
    assert counted_lags(live().lag_log(world.store)) == {
        ts("2024-12-14T07:20Z"): 17.0,
        ts("2024-12-14T07:30Z"): 7.0,
        ts("2024-12-14T20:50Z"): 17.0,
        ts("2024-12-14T21:00Z"): 7.0,
    }
    temp = summary_of(world.store)
    assert temp["n"] == 4 and temp["max_min"] == 17.0


def test_a_poll_after_a_failure_gap_counts_only_fresh_intervals(world: World) -> None:
    day = "2024-12-14"
    world.site.latest = "2024-12-14T14:50:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_12")] = {
        jst_key(day, "14:30"): obs(temp=10.0),
        jst_key(day, "14:50"): obs(temp=10.1),  # 14:40 is missing from this poll's block
    }
    live().poll(["1133"], now_utc=utc("2024-12-14T05:57:00Z"), store=world.store)

    world.site.blocks[(TOK_AMDNO, "20241214_12")] = 404
    for latest, now in (("15:00", "06:07"), ("15:10", "06:17"), ("15:20", "06:27")):
        world.site.latest = f"2024-12-14T{latest}:00+09:00"
        report = live().poll(["1133"], now_utc=utc(f"2024-12-14T{now}:00Z"), store=world.store)
        assert [s for s, _ in report.failures] == ["1133"]

    world.site.latest = "2024-12-14T15:30:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_12")] = {
        jst_key(day, "14:30"): obs(temp=10.0),
        jst_key(day, "14:40"): obs(temp=10.05),
        jst_key(day, "14:50"): obs(temp=10.1),
    }
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = block(day, ["15:00", "15:10", "15:20", "15:30"])
    report = live().poll(["1133"], now_utc=utc("2024-12-14T06:37:00Z"), store=world.store)
    assert report.polled == ["1133"]

    assert len(live().read_live(world.store)) == 7
    log = live().lag_log(world.store)
    # 14:30 JST (first poll, too old), 14:40 (ended before the last good poll), 15:00 and 15:10
    # (lags 37 and 27 across the gap) are catch-up; 14:50, 15:20 and 15:30 were seen arriving
    assert counted_lags(log) == {
        ts("2024-12-14T05:50Z"): 7.0,
        ts("2024-12-14T06:20Z"): 17.0,
        ts("2024-12-14T06:30Z"): 7.0,
    }
    assert len(log[log["error"].notna()]) == 3  # the failures are still logged
    temp = summary_of(world.store)
    assert temp["n"] == 3 and temp["max_min"] == 17.0 and temp["failures"] == 3


def test_a_late_interval_under_regular_polls_counts_with_its_full_lag(world: World) -> None:
    # 10-minute polls, all good; 15:20 JST is missing at 15:27 and 15:37 and first shown at 15:47,
    # 27 minutes after it ended: the station was watched throughout, so the late row counts
    day = "2024-12-14"
    for latest, now, times in (
        ("15:10", "06:17", ["15:00", "15:10"]),
        ("15:20", "06:27", ["15:00", "15:10"]),
        ("15:30", "06:37", ["15:00", "15:10", "15:30"]),
        ("15:40", "06:47", ["15:00", "15:10", "15:20", "15:30", "15:40"]),
    ):
        world.site.latest = f"{day}T{latest}:00+09:00"
        world.site.blocks[(TOK_AMDNO, "20241214_15")] = block(day, times)
        report = live().poll(["1133"], now_utc=utc(f"{day}T{now}:00Z"), store=world.store)
        assert report.polled == ["1133"]

    expected = {
        ts("2024-12-14T06:00Z"): 17.0,
        ts("2024-12-14T06:10Z"): 7.0,
        ts("2024-12-14T06:20Z"): 27.0,  # older than the 15:47 poll's previous slot, still watched
        ts("2024-12-14T06:30Z"): 7.0,
        ts("2024-12-14T06:40Z"): 7.0,
    }
    assert counted_lags(live().lag_log(world.store)) == expected
    temp = summary_of(world.store)
    assert temp["n"] == 5 and temp["max_min"] == 27.0


def test_polls_that_find_latest_time_unchanged_still_watch_the_station(world: World) -> None:
    # JMA stalls: good poll at 10:07 JST (latest 09:50), latest_time.txt unchanged at 10:17 and
    # 10:27, then it moves to 10:30 at 10:37. The station was watched every 10 minutes, so 10:00
    # and 10:10 arrived late (lags 37 and 27) and count; only failures leave gaps
    day = "2024-12-14"
    world.site.latest = f"{day}T09:50:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_09")] = block(day, ["09:50"])
    report = live().poll(["1133"], now_utc=utc(f"{day}T01:07:00Z"), store=world.store)
    assert report.polled == ["1133"]
    for now in ("01:17", "01:27"):
        report = live().poll(["1133"], now_utc=utc(f"{day}T{now}:00Z"), store=world.store)
        assert report.unchanged == ["1133"] and list(report.failures) == []

    world.site.latest = f"{day}T10:30:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_09")] = block(
        day, ["09:50", "10:00", "10:10", "10:20", "10:30"]
    )
    report = live().poll(["1133"], now_utc=utc(f"{day}T01:37:00Z"), store=world.store)
    assert report.polled == ["1133"]

    assert counted_lags(live().lag_log(world.store)) == {
        ts("2024-12-14T00:50Z"): 17.0,
        ts("2024-12-14T01:00Z"): 37.0,
        ts("2024-12-14T01:10Z"): 27.0,
        ts("2024-12-14T01:20Z"): 17.0,
        ts("2024-12-14T01:30Z"): 7.0,
    }
    temp = summary_of(world.store)
    assert temp["n"] == 5 and temp["max_min"] == 37.0 and temp["failures"] == 0


# ------------------------------------------------------------------------- corrections


def test_a_correction_keeps_the_first_value_and_a_later_field_is_unseen_before_it_came(
    world: World,
) -> None:
    day = "2024-12-14"
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = {
        jst_key(day, "15:40"): obs(temp=9.0, precip=None),  # rain not in yet
        jst_key(day, "15:50"): obs(temp=9.5),
    }
    first, second = utc("2024-12-14T06:57:00Z"), utc("2024-12-14T07:07:00Z")
    live().poll(["1133"], now_utc=first, store=world.store)
    world.site.latest = "2024-12-14T16:00:00+09:00"
    world.site.blocks[(TOK_AMDNO, "20241214_15")] = {
        jst_key(day, "15:40"): obs(temp=9.9, precip=0.5),  # temp corrected, rain arrives
        jst_key(day, "15:50"): obs(temp=9.5),
        jst_key(day, "16:00"): obs(temp=9.4),
    }
    live().poll(["1133"], now_utc=second, store=world.store)

    rows = live().read_live(world.store)
    row = rows_by_end(rows)[ts("2024-12-14T06:40Z")]
    assert row["temp_c"] == 9.0  # the first value is kept over the later correction
    assert row["precip_mm"] == 0.5
    assert row["first_seen_utc"] == pd.Timestamp(first)

    before = rows_by_end(live().as_of(rows, utc("2024-12-14T07:00:00Z")))
    got = before[ts("2024-12-14T06:40Z")]
    assert got["temp_c"] == 9.0
    assert math.isnan(got["precip_mm"]) and got["precip_mm_q"] == "unseen"
    after = rows_by_end(live().as_of(rows, second))[ts("2024-12-14T06:40Z")]
    assert after["precip_mm"] == 0.5 and after["precip_mm_q"] != "unseen"


def lag_frame(rows: list[tuple[str, Any, float, Any]]) -> pd.DataFrame:
    end = ts("2024-12-14T06:00Z")
    return pd.DataFrame(
        [
            {
                "station_id": station,
                "field": fld,
                "interval_end_utc": end if error is None else pd.NaT,
                "first_seen_utc": end + timedelta(minutes=0 if math.isnan(lag) else lag),
                "lag_min": lag,
                "error": error,
            }
            for station, fld, lag, error in rows
        ]
    )


def test_the_lag_summary_gives_median_p95_max_and_failures() -> None:
    nan = float("nan")
    frame = lag_frame(
        [
            *(("1133", "temp_c", float(lag), None) for lag in range(1, 22)),  # 1..21
            ("1133", "precip_mm", 7.0, None),
            ("1133", "precip_mm", 9.0, None),
            ("1133", None, nan, "HTTP 503"),
            ("1133", None, nan, "not a block"),
            ("0598", None, nan, "HTTP 404"),
        ]
    )
    summary = live().lag_summary(frame)
    temp = summary[(summary["station_id"] == "1133") & (summary["field"] == "temp_c")].iloc[0]
    assert temp["n"] == 21
    assert temp["median_min"] == 11.0
    assert temp["p95_min"] == pytest.approx(20.0)  # 1 + 0.95 x 20
    assert temp["max_min"] == 21.0
    assert temp["failures"] == 2
    precip = summary[(summary["station_id"] == "1133") & (summary["field"] == "precip_mm")]
    assert precip.iloc[0]["n"] == 2 and precip.iloc[0]["median_min"] == 8.0
    assert precip.iloc[0]["max_min"] == 9.0
    kyo = summary[summary["station_id"] == "0598"]
    assert len(kyo) >= 1 and set(kyo["failures"]) == {1}


# ------------------------------------------------------------------------- arrived by d


def test_a_live_row_counts_only_once_arrived_and_available() -> None:
    end = ts("2024-12-14T06:00Z")
    rows = pd.DataFrame(
        [
            # on time: seen 7 min after the interval, available at +20
            {"station_id": "1133", "interval_end_utc": end, "temp_c": 10.0,
             "first_seen_utc": end + timedelta(minutes=7),
             "available_utc": end + timedelta(minutes=20)},
            # late: seen 30 min after the interval, after its availability
            {"station_id": "0598", "interval_end_utc": end, "temp_c": 11.0,
             "first_seen_utc": end + timedelta(minutes=30),
             "available_utc": end + timedelta(minutes=20)},
        ]
    )  # fmt: skip

    def counted(minutes: int) -> set[str]:
        return set(live().as_of(rows, end + timedelta(minutes=minutes))["station_id"])

    assert counted(6) == set()
    assert counted(19) == set()  # seen, not yet available
    assert counted(20) == {"1133"}  # available exactly at d
    assert counted(29) == {"1133"}  # 0598 available but not yet arrived
    assert counted(30) == {"1133", "0598"}  # arrived exactly at d
    assert counted(90) == {"1133", "0598"}


# ------------------------------------------------------------------------- live vs etrn


def table(rows: list[dict]) -> pd.DataFrame:
    etrn = importlib.import_module("horsetrack.countries.japan.jma.etrn")
    out = []
    for row in rows:
        full = {c: float("nan") for c in etrn.VALUES} | {c: "ok" for c in etrn.QUALITY}
        out.append(full | row)
    return pd.DataFrame(out)


def test_live_rows_are_compared_with_the_etrn_rows_of_the_same_intervals() -> None:
    a, b = ts("2024-12-14T06:00Z"), ts("2024-12-14T06:10Z")
    base = {"precip_mm": 0.0, "temp_c": 10.0, "humidity_pct": 50.0, "wind_ms": 3.0,
            "wind_dir_deg": 90.0}  # fmt: skip
    live_rows = table(
        [
            {"station_id": "1133", "interval_end_utc": a, **base},
            {"station_id": "1133", "interval_end_utc": b, **base, "temp_c": 10.2,
             "precip_mm": float("nan")},
            {"station_id": "0598", "interval_end_utc": a, **base, "wind_dir_deg": float("nan"),
             "wind_dir_deg_q": "calm"},
        ]
    )  # fmt: skip
    etrn_rows = table(
        [
            {"station_id": "1133", "interval_end_utc": a, **base, "gust_ms": 7.0},
            {"station_id": "1133", "interval_end_utc": b, **base, "temp_c": 10.1,
             "gust_ms": 6.0},
            {"station_id": "0598", "interval_end_utc": a, **base, "wind_dir_deg": float("nan"),
             "wind_dir_deg_q": "calm"},
        ]
    )  # fmt: skip
    diff = live().compare_with_etrn(live_rows, etrn_rows)
    got = {
        (r["station_id"], r["interval_end_utc"], r["field"]): (r["live"], r["etrn"])
        for _, r in diff.iterrows()
    }
    assert set(got) == {("1133", b, "temp_c"), ("1133", b, "precip_mm")}
    assert got[("1133", b, "temp_c")] == (10.2, 10.1)
    live_precip, etrn_precip = got[("1133", b, "precip_mm")]
    assert math.isnan(live_precip) and etrn_precip == 0.0

    assert live().compare_with_etrn(live_rows, live_rows.copy()).empty


# ------------------------------------------------------------------------- the schedule


SAT, SUN, MON_HOLIDAY = date(2024, 12, 14), date(2024, 12, 15), date(2025, 1, 13)
MEETINGS = {
    (SAT, "TOK"): utc("2024-12-14T07:25:00Z"),  # 16:25 JST
    (SAT, "HSN"): utc("2024-12-14T07:35:00Z"),  # 16:35 JST
    (SUN, "KYO"): utc("2024-12-15T07:30:00Z"),
    (MON_HOLIDAY, "NAK"): utc("2025-01-13T07:20:00Z"),
}


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2024-12-13T20:59:00Z", set()),  # Sat 05:59 JST: before 06:00
        ("2024-12-13T21:00:00Z", {"1133", "0602", "47770"}),  # Sat 06:00 JST (UTC date: Fri)
        ("2024-12-14T03:00:00Z", {"1133", "0602", "47770"}),  # Sat noon
        ("2024-12-14T07:30:00Z", {"0602", "47770"}),  # TOK's last post passed, HSN's not
        ("2024-12-14T09:00:00Z", set()),  # Sat 18:00 JST: every last post long past
        ("2024-12-15T02:00:00Z", {"0598"}),  # Sun: Kyoto only
        ("2025-01-13T02:00:00Z", {"1236"}),  # a Monday holiday meeting
        ("2024-12-21T02:00:00Z", set()),  # a Saturday with no meeting
        ("2024-12-18T02:00:00Z", set()),  # a Wednesday
    ],
)
def test_the_plan_polls_only_the_days_meeting_stations(now: str, expected: set[str]) -> None:
    got = live().poll_plan(utc(now), MEETINGS)
    assert set(got) == expected
    assert len(got) == len(set(got))


def test_the_launch_agent_runs_the_live_poll_every_ten_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    job = live().launch_agent()
    assert job["Label"].startswith("horsetrack.japan.")
    assert job["Label"] != "horsetrack.japan.logger"
    args = job["ProgramArguments"]
    i = args.index("weather")
    assert args[i - 1 : i + 2] == ["japan", "weather", "live"]
    assert "--unattended" in args
    assert job["StartInterval"] == 600
    assert job.get("KeepAlive", False) is False
    for key in ("StandardOutPath", "StandardErrorPath"):
        assert Path(job[key]).is_relative_to(paths.logs_dir("japan"))
    plistlib.dumps(job)  # a valid plist

    from horsetrack.cli import app

    runner = CliRunner()
    printed = runner.invoke(app, ["japan", "weather", "live", "--print-launchd"])
    assert printed.exit_code == 0, printed.output
    assert plistlib.loads(printed.output.encode("utf-8")) == job
    helped = runner.invoke(app, ["japan", "weather", "live", "--help"])
    assert helped.exit_code == 0 and "--install-launchd" in _plain(helped.output)
    assert not (tmp_path / "Library").exists()
