"""`horsetrack japan weather fetch` (ticket #926, epic #892): JMA's hourly AMeDAS downloads, one
page per station-month, fetched through `horsetrack.core.ingest` into the cache that
`weather.build_weather_table` (#925) reads.

Everything here is offline and synthetic: JMA is a fake behind httpx.MockTransport, wired in
through `Fetcher.__init__` (so a request made any other way meets the socket guard and fails),
sleeping is a no-op, the data dir is a tmp directory, and every page is a made-up CSV laid out
like the synthetic fixture tests/fixtures/synthetic/jma/amedas_hourly_download.csv.

Contract pinned here (the coder follows it). Module `horsetrack.countries.japan.jma.fetch`.

Python  `backfill(start, end=None, *, stations=None, today=None) -> report`
        start, end: (year, month) tuples, both included. end None: the last full month in JST
        before `today` (a `datetime.date`, JST; None: today in JST). stations: station ids
        (strings, leading zeros kept); None: every station of jma/stations.yaml, each venue's
        `station` and its `alternates` (12). An unknown station: KeyError or ValueError; start
        after end: ValueError; both before anything is sent. A month that has not started in JST
        is refused (ValueError, nothing sent) or left out of the run.
        Each run constructs the core.ingest `Fetcher("jma", http=<the `http` block of
        countries/japan/config/jma.yaml>)`, whose `hosts` carry an entry for www.data.jma.go.jp
        (at most one request a second) and whose breaker keeps stopping on 403 and 429.
        The report has:
          gaps         (station_id, year, month) of every planned month whose download holds no
                       observed value (every value missing); no other station is asked for it.
          failed       (station_id, year, month) of every month that could not be fetched, such
                       as a 200 that is not a JMA download (no `年月日時` row); not a gap.
          stopped      None, or why the run stopped early (the circuit opened on 403 or 429).
          first_month  station_id -> the first (year, month) of the run with an observed value,
                       None when it has none; every planned station has a key.
        It returns, never raises, when the circuit opens: what was fetched before stays cached.
Request one POST per station-month to https://www.data.jma.go.jp/risk/obsdl/show/table, an HTML
        form whose `stationNumList` is the JSON list of the one station as the form names it
        (`s` + id for a 5-digit 47xxx SYNOP station, `a` + id for an AMeDAS station: `s47412`,
        `a1133`, `a0598`) and whose `ymdList` is the JSON list `[Y, Y, M, M, "1", last day]`
        (strings, no zero padding), as #89's fetch built it.
Cache   the body as served, at `paths.raw_page_path("jma", "amedas_hourly", Y, "<id>_<YYYY-MM>")`
        (the Fetcher's own gzip layout, the path the build reads). A cached month whose last
        hourly line is the month's 24時 (the next month's 1st 00:00) is never requested again;
        a cached copy short of it is fetched again and replaced. A gap month is cached like any
        other, so a rerun reports it again from the cache without a request. A body that is not
        a download is not left at the cache path.
CLI     `horsetrack japan weather fetch --from YYYY-MM [--to YYYY-MM] [--station ID ...]`, on
        the `weather` group beside `weather build`, runs `backfill` with today's JST date.
        Exit 0 when the run finished (gaps included), non-zero when it stopped early or an
        argument does not parse (nothing sent then). It names each gap (station and YYYY-MM) in
        its output and records each station's first month with data in a file under
        `paths.reports_dir()` (the private report). The tables are rebuilt by `weather build`.

Expected values are derived here from the pages served (the bytes, the temperatures written,
the JST clocks converted by hand), never from the code under test.
"""

from __future__ import annotations

import gzip
import importlib
import json
import socket
import time
from calendar import monthrange
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pyarrow.parquet as pq
import pytest
import yaml
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.core.ingest.fetcher import Fetcher

MODULE = "horsetrack.countries.japan.jma.fetch"
ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "synthetic" / "jma" / "amedas_hourly_download.csv"
STATIONS_YAML = ROOT / "src" / "horsetrack" / "countries" / "japan" / "jma" / "stations.yaml"
HOST = "www.data.jma.go.jp"
TABLE_PATH = "/risk/obsdl/show/table"
USER_AGENT = "horsetrack-tests/0 (offline)"
UTC = timezone.utc
JST = timezone(timedelta(hours=9))
FAR_FUTURE_TODAY = date(2026, 11, 30)  # every 2003-2004 month has ended

# the 12 stations stations.yaml names (#906's candidates): each venue's station and alternates
ALL_STATIONS = frozenset(
    {"0598", "0602", "0780", "1133", "1236", "1469", "1638",
     "47412", "47430", "47595", "47604", "47770"}
)  # fmt: skip

Month = tuple[str, int, int]  # (station_id, year, month)


# ---------------------------------------------------------------------------- synthetic pages

# The fixture's station-name, item, sub and label rows: an official-layout download header.
HEADER = FIXTURE.read_text(encoding="utf-8").splitlines()[2:6]


def _next(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def temp_for(station: str, year: int, month: int) -> float:
    """A temperature that tells one station-month's page from another's."""
    return round(((int(station) * 7 + year * 12 + month) % 400) / 10 - 10, 1)


def clocks(year: int, month: int, *, short: bool = False) -> list[tuple[str, datetime]]:
    """(JST clock as JMA prints it, the UTC instant worked out by hand) of a page's lines: the
    month's first hour, a mid-month hour, and the 24時 line (the next month's 1st 00:00:00)
    unless `short` (a copy taken before the month ended)."""
    ny, nm = _next(year, month)
    out = [
        (f"{year}/{month}/1 1:00:00", datetime(year, month, 1, 1, tzinfo=JST)),
        (f"{year}/{month}/10 5:00:00", datetime(year, month, 10, 5, tzinfo=JST)),
    ]
    if not short:
        out.append((f"{ny}/{nm}/1 00:00:00", datetime(ny, nm, 1, 0, tzinfo=JST)))
    return [(clock, instant.astimezone(UTC)) for clock, instant in out]


def page(
    station: str,
    year: int,
    month: int,
    *,
    empty: bool = False,
    short: bool = False,
    temp: float | None = None,
    downloaded: str = "2026/11/30 10:00:00",
) -> bytes:
    """One station-month's download, Shift_JIS as JMA sends it. `empty`: every value missing
    (欠測, quality 1), the shape of a month the station has no data for."""
    t = temp_for(station, year, month) if temp is None else temp
    lines = [f"ダウンロードした時刻：{downloaded}", "", *HEADER]
    for clock, _ in clocks(year, month, short=short):
        if empty:
            lines.append(f"{clock},,1,1,,0,1,1,,0,1,1,,1,,1,1")
        else:
            lines.append(f"{clock},{t:.1f},8,1,0.5,0,8,1,0.3,0,8,1,2.0,8,南,8,1")
    return ("\n".join(lines) + "\n").encode("cp932")


BLOCK_PAGE = b"<!DOCTYPE html><html><body><h1>Service Unavailable</h1></body></html>"


def form_name(station: str) -> str:
    return ("s" if len(station) == 5 and station.startswith("47") else "a") + station


def cache_path(station: str, year: int, month: int) -> Path:
    return paths.raw_page_path("jma", "amedas_hourly", year, f"{station}_{year:04d}-{month:02d}")


def place(station: str, year: int, month: int, body: bytes) -> Path:
    """A page cached the way #89 and the Fetcher leave them (gzip, mtime 0)."""
    path = cache_path(station, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(body, mtime=0))
    return path


def cached_body(station: str, year: int, month: int) -> bytes | None:
    path = cache_path(station, year, month)
    return gzip.decompress(path.read_bytes()) if path.is_file() else None


def months(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    out, ym = [], start
    while ym <= end:
        out.append(ym)
        ym = _next(*ym)
    return out


def plan(stations: Iterable[str], start: tuple[int, int], end: tuple[int, int]) -> set[Month]:
    return {(s, y, m) for s in stations for (y, m) in months(start, end)}


# ---------------------------------------------------------------------------- the fake JMA


@dataclass
class Seen:
    method: str
    url: httpx.URL
    content_type: str
    form: dict[str, list[str]]
    month: Month | None  # None when the form did not name one station and one month
    status: int
    body: bytes


@dataclass
class FakeJma:
    """Serves a complete page per station-month unless told otherwise: `empty` months hold no
    observed value, `blocked` months answer a 200 that is not a download, and from request
    number `fail_from` on (1-based) every request gets `fail_status`."""

    empty: set[Month] = field(default_factory=set)
    blocked: set[Month] = field(default_factory=set)
    fail_from: int | None = None
    fail_status: int = 403
    seen: list[Seen] = field(default_factory=list)

    def months_seen(self) -> list[Month | None]:
        return [s.month for s in self.seen]

    def _month(self, form: dict[str, list[str]]) -> Month | None:
        try:
            (station,) = json.loads(form["stationNumList"][0])
            ymd = json.loads(form["ymdList"][0])
            y, y2, m, m2, d1, d2 = (int(v) for v in ymd)
        except (KeyError, ValueError, TypeError, IndexError):
            return None
        if y != y2 or m != m2 or d1 != 1 or d2 != monthrange(y, m)[1]:
            return None
        if station[:1] not in ("s", "a"):
            return None
        sid = station[1:]
        return (sid, y, m) if form_name(sid) == station else None

    def handler(self, request: httpx.Request) -> httpx.Response:
        raw = request.content.decode("utf-8", "replace")
        form = parse_qs(raw, keep_blank_values=True)
        month = self._month(form)
        if self.fail_from is not None and len(self.seen) + 1 >= self.fail_from:
            status, body = self.fail_status, b"<html>stop</html>"
        elif request.method != "POST" or request.url.host != HOST or month is None:
            status, body = 400, b"<html>bad request</html>"
        elif request.url.path != TABLE_PATH:
            status, body = 404, b"<html>not found</html>"
        elif month in self.blocked:
            status, body = 200, BLOCK_PAGE
        else:
            status, body = 200, page(*month, empty=month in self.empty)
        self.seen.append(
            Seen(
                request.method,
                request.url,
                request.headers.get("content-type", ""),
                form,
                month,
                status,
                body,
            )
        )
        return httpx.Response(status, content=body)


@dataclass
class World:
    data: Path
    site: FakeJma
    fetchers: list[tuple[Fetcher, str, Any]]

    @property
    def module(self):
        return importlib.import_module(MODULE)

    def sent(self) -> int:
        return len(self.site.seen)

    def fetcher_requests(self) -> int:
        return sum(f.requests_sent for f, _, _ in self.fetchers)


def _network_forbidden(*args: object, **kwargs: object) -> None:
    raise RuntimeError("real network access in an offline test (a request outside the Fetcher?)")


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    importlib.import_module(MODULE)  # red until #926 lands: the module does not exist yet
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    monkeypatch.setenv("HORSETRACK_USER_AGENT", USER_AGENT)

    site = FakeJma()
    fetchers: list[tuple[Fetcher, str, Any]] = []
    original = Fetcher.__init__

    def offline_init(self: Fetcher, source: str, *, http: Any, **kwargs: Any) -> None:
        kwargs.update(transport=httpx.MockTransport(site.handler), sleep=lambda _s: None)
        original(self, source, http=http, **kwargs)
        fetchers.append((self, source, http))

    monkeypatch.setattr(Fetcher, "__init__", offline_init)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    for target, attr in (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    ):
        monkeypatch.setattr(target, attr, _network_forbidden)
    return World(data, site, fetchers)


def run(world: World, start, end=None, *, stations=None, today=FAR_FUTURE_TODAY):
    return world.module.backfill(start, end, stations=stations, today=today)


def cli(*args: str):
    return CliRunner().invoke(app, ["japan", "weather", "fetch", *args])


def build_rows(world: World) -> dict[tuple[str, datetime], float | None]:
    """(station_id, obs_utc) -> temp_c of the table `weather build` makes from the cache."""
    build = importlib.import_module("horsetrack.countries.japan.jma.weather").build_weather_table
    table = pq.read_table(build()).to_pylist()
    return {(r["station_id"], r["obs_utc"].astimezone(UTC)): r["temp_c"] for r in table}


def expected_rows(months_: Iterable[Month]) -> dict[tuple[str, datetime], float]:
    return {(s, instant): temp_for(s, y, m) for s, y, m in months_ for _, instant in clocks(y, m)}


def assert_jma_requests(world: World) -> None:
    """Every request left through a core.ingest Fetcher of source `jma`, configured with a rate
    for JMA's host, as a form POST to the download table."""
    assert world.fetchers, "no core.ingest Fetcher was constructed"
    assert world.fetcher_requests() == world.sent()
    for _, source, http in world.fetchers:
        assert source == "jma"
        hosts = {str(k).lower(): v for k, v in http["hosts"].items()}
        assert HOST in hosts, sorted(hosts)
        assert 0 < float(hosts[HOST]["requests_per_second"]) <= 1.0, hosts[HOST]
        stops = (http.get("circuit_breaker") or {}).get("stop_on_status", [403, 429])
        assert {403, 429} <= {int(s) for s in stops}, stops
    for seen in world.site.seen:
        assert seen.method == "POST", seen
        assert (seen.url.scheme, seen.url.host, seen.url.path) == ("https", HOST, TABLE_PATH)
        assert seen.content_type.startswith("application/x-www-form-urlencoded"), seen
        assert seen.month is not None, f"the form does not name one station-month: {seen.form}"


# ============================================================================ the tests


def test_fetch_goes_through_core_ingest_cache_first(world: World) -> None:
    wanted = plan(["47412", "0598"], (2003, 12), (2004, 1))  # a SYNOP and an AMeDAS station
    report = run(world, (2003, 12), (2004, 1), stations=["47412", "0598"])

    assert_jma_requests(world)
    assert sorted(world.site.months_seen()) == sorted(wanted)  # each once
    for seen in world.site.seen:
        station, year, month = seen.month
        assert json.loads(seen.form["stationNumList"][0]) == [form_name(station)]
        last = str(monthrange(year, month)[1])
        assert json.loads(seen.form["ymdList"][0]) == [
            str(year), str(year), str(month), str(month), "1", last
        ]  # fmt: skip
        # the body as served, at the path the build reads
        assert cached_body(station, year, month) == seen.body
    pages = {p.name for p in (world.data / "raw" / "jma" / "amedas_hourly").rglob("*.html.gz")}
    assert pages == {f"{s}_{y:04d}-{m:02d}.html.gz" for s, y, m in wanted}
    assert set(report.gaps) == set() and set(report.failed) == set()
    assert report.stopped is None
    assert report.first_month == {"47412": (2003, 12), "0598": (2003, 12)}

    # the build reads what the fetch cached: each station-month's own values
    assert build_rows(world) == expected_rows(wanted)

    # cache first: the same run again sends nothing and reports the same
    before = world.sent()
    again = run(world, (2003, 12), (2004, 1), stations=["47412", "0598"])
    assert world.sent() == before
    assert again.first_month == report.first_month and again.stopped is None


def test_a_cached_month_is_not_fetched_again(world: World) -> None:
    # complete pages already cached (as #89's backfill left them), with values of their own
    kept = {
        ("1133", 2003, 10): page("1133", 2003, 10, temp=-3.3, downloaded="2026/11/25 17:02:51"),
        ("1133", 2003, 12): page("1133", 2003, 12, temp=7.7, downloaded="2026/11/25 17:03:00"),
    }
    for month, body in kept.items():
        place(*month, body)

    run(world, (2003, 10), (2004, 1), stations=["1133"])
    assert_jma_requests(world)
    assert sorted(world.site.months_seen()) == [("1133", 2003, 11), ("1133", 2004, 1)]
    for month, body in kept.items():
        assert cached_body(*month) == body  # never replaced

    # everything is cached now: a rerun, or a narrower span, sends nothing
    before = world.sent()
    run(world, (2003, 10), (2004, 1), stations=["1133"])
    run(world, (2003, 11), (2003, 12), stations=["1133"])
    assert world.sent() == before

    # a copy taken before its month ended (no 24時 line) is fetched again and replaced
    short = page("47604", 2004, 2, short=True, downloaded="2004/02/10 09:00:00")
    place("47604", 2004, 2, short)
    place("47604", 2004, 3, page("47604", 2004, 3))
    run(world, (2004, 2), (2004, 3), stations=["47604"])
    assert world.site.months_seen()[before:] == [("47604", 2004, 2)]
    assert cached_body("47604", 2004, 2) == page("47604", 2004, 2)
    after = world.sent()
    run(world, (2004, 2), (2004, 3), stations=["47604"])
    assert world.sent() == after


RANGES = [
    # (id, start, end, stations, today, the station-months expected)
    (
        "every-station-by-default",
        (2003, 10), (2004, 1), None, FAR_FUTURE_TODAY,
        plan(ALL_STATIONS, (2003, 10), (2004, 1)),
    ),
    (
        "two-stations-over-a-year-end",
        (2003, 12), (2004, 2), ["1133", "47604"], FAR_FUTURE_TODAY,
        plan(["1133", "47604"], (2003, 12), (2004, 2)),
    ),
    (
        "one-month",
        (2004, 3), (2004, 3), ["1469"], FAR_FUTURE_TODAY,
        plan(["1469"], (2004, 3), (2004, 3)),
    ),
    (
        "to-the-last-full-month-mid-month",
        (2003, 10), None, ["0780"], date(2004, 1, 15),
        plan(["0780"], (2003, 10), (2003, 12)),
    ),
    (
        "to-the-last-full-month-on-the-first",
        (2003, 10), None, ["0780"], date(2004, 1, 1),
        plan(["0780"], (2003, 10), (2003, 12)),
    ),
    (
        "to-the-last-full-month-on-the-last-day",
        (2003, 10), None, ["0780", "47770"], date(2003, 12, 31),
        plan(["0780", "47770"], (2003, 10), (2003, 11)),
    ),
    (
        "leading-zero-station",
        (2004, 1), None, ["0598", "0602"], date(2004, 3, 1),
        plan(["0598", "0602"], (2004, 1), (2004, 2)),
    ),
]  # fmt: skip


@pytest.mark.parametrize(
    ("start", "end", "stations", "today", "wanted"),
    [pytest.param(*row[1:], id=row[0]) for row in RANGES],
)
def test_the_months_and_stations_requested(
    world: World, start, end, stations, today, wanted: set[Month]
) -> None:
    # the default station list is stations.yaml's stations and alternates, read here
    entries = yaml.safe_load(STATIONS_YAML.read_text(encoding="utf-8"))
    from_yaml = {str(e["station"]) for e in entries.values()} | {
        str(a) for e in entries.values() for a in e.get("alternates") or []
    }
    assert from_yaml == ALL_STATIONS

    report = run(world, start, end, stations=stations, today=today)
    assert_jma_requests(world)
    assert sorted(world.site.months_seen()) == sorted(wanted)  # each once, nothing else
    assert set(report.first_month) == {s for s, _, _ in wanted}


@pytest.mark.parametrize(
    ("start", "end", "stations"),
    [
        pytest.param((2004, 2), (2003, 12), ["1133"], id="start-after-end"),
        pytest.param((2003, 10), (2003, 11), ["9999"], id="unknown-station"),
        pytest.param((2003, 10), (2003, 11), ["1133", "47"], id="one-unknown-among-known"),
    ],
)
def test_a_range_that_cannot_be_fetched_is_refused(world: World, start, end, stations) -> None:
    with pytest.raises((ValueError, KeyError)):
        run(world, start, end, stations=stations)
    assert world.sent() == 0


def test_a_month_not_started_is_never_requested(world: World) -> None:
    today = date(2004, 1, 15)  # 2004-02 has not started in JST
    try:
        run(world, (2003, 11), (2004, 2), stations=["1133"], today=today)
    except ValueError:
        assert world.sent() == 0
        return
    seen = world.site.months_seen()
    assert ("1133", 2004, 2) not in seen
    assert {("1133", 2003, 11), ("1133", 2003, 12)} <= set(seen)


def test_the_fetch_command_requests_the_months_and_stations_named(world: World) -> None:
    result = cli("--from", "2003-10", "--to", "2003-11", "--station", "1133", "--station", "47412")
    assert result.exit_code == 0, (result.output, result.exception)
    assert_jma_requests(world)
    assert sorted(world.site.months_seen()) == sorted(
        plan(["1133", "47412"], (2003, 10), (2003, 11))
    )

    # without --to: up to the last full month in JST at the time of the run
    now = datetime.now(JST).date()
    last = (now.year - 1, 12) if now.month == 1 else (now.year, now.month - 1)
    start = (last[0] - 1, 11) if last[1] == 1 else (last[0], last[1] - 1)  # the month before it
    before = world.sent()
    result = cli("--from", f"{start[0]}-{start[1]:02d}", "--station", "0598")
    assert result.exit_code == 0, (result.output, result.exception)
    assert sorted(world.site.months_seen()[before:]) == sorted(plan(["0598"], start, last))

    # an argument that does not parse sends nothing
    before = world.sent()
    for args in (
        ["--from", "2003-13", "--station", "1133"],
        ["--from", "October", "--station", "1133"],
        ["--from", "2003-10", "--to", "2003/11", "--station", "1133"],
    ):
        result = cli(*args)
        assert result.exit_code != 0, (args, result.output)
    assert world.sent() == before


@pytest.mark.parametrize("status", [403, 429])
def test_an_open_circuit_stops_the_run(world: World, status: int) -> None:
    world.site.fail_from, world.site.fail_status = 3, status
    wanted = plan(["1133"], (2003, 10), (2004, 3))  # six months

    report = run(world, (2003, 10), (2004, 3), stations=["1133"])
    assert report.stopped, "the run must say why it stopped"
    assert world.sent() == 3, world.site.months_seen()  # nothing after the stop
    assert world.fetcher_requests() == 3
    first, second, refused = world.site.seen
    for seen in (first, second):
        assert cached_body(*seen.month) == seen.body  # what was fetched is kept
    assert refused.month is not None and cached_body(*refused.month) is None
    assert build_rows(world) == expected_rows([first.month, second.month])

    # JMA answers again: a rerun resumes, asking only for the months still missing
    world.site.fail_from = None
    again = run(world, (2003, 10), (2004, 3), stations=["1133"])
    assert again.stopped is None
    rest = world.site.months_seen()[3:]
    assert sorted(rest) == sorted(wanted - {first.month, second.month})
    assert build_rows(world) == expected_rows(wanted)

    # the command stops the same way, with a non-zero exit
    world.site.fail_from = world.sent() + 2
    before = world.sent()
    result = cli("--from", "2005-01", "--to", "2005-06", "--station", "47412")
    assert result.exit_code != 0, result.output
    assert world.sent() - before == 2
    assert cached_body(*world.site.seen[before].month) == world.site.seen[before].body


def test_a_month_without_data_is_reported_as_a_gap(world: World) -> None:
    # NII's 1469 (alternate 47604) has no data for 2003-10; HSN's 0602 (alternate 47770) none at
    # all in the span
    world.site.empty = {
        ("1469", 2003, 10),
        ("0602", 2003, 10),
        ("0602", 2003, 11),
        ("0602", 2003, 12),
    }
    wanted = plan(["1469", "0602"], (2003, 10), (2003, 12))

    report = run(world, (2003, 10), (2003, 12), stations=["1469", "0602"])
    assert_jma_requests(world)
    # no alternate is asked to fill a gap: only the stations named, each month once
    assert sorted(world.site.months_seen()) == sorted(wanted)
    assert set(report.gaps) == world.site.empty
    assert set(report.failed) == set() and report.stopped is None
    assert report.first_month == {"1469": (2003, 11), "0602": None}

    # the table holds no value for a gap month, and no other station's rows stand in for it
    rows = build_rows(world)
    assert {s for s, _ in rows} <= {"1469", "0602"}
    for station, year, month in world.site.empty:
        for _, instant in clocks(year, month):
            assert rows.get((station, instant)) is None
    for station, year, month in wanted - world.site.empty:
        for _, instant in clocks(year, month):
            assert rows[(station, instant)] == temp_for(station, year, month)

    # a gap is cached like any month: a rerun reports it again without a request
    before = world.sent()
    again = run(world, (2003, 10), (2003, 12), stations=["1469", "0602"])
    assert world.sent() == before
    assert set(again.gaps) == world.site.empty
    assert again.first_month == report.first_month

    # the command names each gap and records the first month with data in the private report
    world.site.empty |= {("1236", 2004, 1)}
    result = cli("--from", "2004-01", "--to", "2004-02", "--station", "1236")
    assert result.exit_code == 0, (result.output, result.exception)
    assert any("1236" in line and "2004-01" in line for line in result.output.splitlines()), (
        result.output
    )
    reports = [p for p in paths.reports_dir().rglob("*") if p.is_file()]
    assert any(
        "1236" in text and "2004-02" in text
        for text in (p.read_text(encoding="utf-8", errors="replace") for p in reports)
    ), reports


def test_a_page_that_is_not_a_download_is_not_kept(world: World) -> None:
    world.site.blocked = {("1638", 2003, 11)}
    wanted = plan(["1638"], (2003, 10), (2003, 12))

    report = run(world, (2003, 10), (2003, 12), stations=["1638"])
    assert sorted(world.site.months_seen()) == sorted(wanted)
    assert set(report.failed) == {("1638", 2003, 11)}
    assert set(report.gaps) == set()  # a block page is not a month without data
    assert cached_body("1638", 2003, 11) is None
    assert cached_body("1638", 2003, 10) == page("1638", 2003, 10)
    # the cache the build reads stays buildable
    assert build_rows(world) == expected_rows(wanted - world.site.blocked)

    # the next run goes back to JMA for that month only
    world.site.blocked = set()
    before = world.sent()
    again = run(world, (2003, 10), (2003, 12), stations=["1638"])
    assert world.site.months_seen()[before:] == [("1638", 2003, 11)]
    assert set(again.failed) == set()
    assert build_rows(world) == expected_rows(wanted)
