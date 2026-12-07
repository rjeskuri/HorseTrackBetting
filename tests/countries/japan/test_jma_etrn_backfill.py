"""The etrn 10-minute backfill (#1282, epic #1185): its rate, the step down the owner set on
2026-12-07, the cache it fills and the progress it leaves.

Contract pinned here (the coder follows it).

Config, `countries/japan/config/jma.yaml`:
- `etrn_http`: the backfill's own Fetcher block: `hosts` (a `default` and www.data.jma.go.jp at
  2.0 requests/s, jitter 0.2), `max_retries` 2, a `timeout_s`, `circuit_breaker` stopping on 403
  and 429. The hourly fetch's `http` block stays as it is (0.2 requests/s).
- `etrn_step_down`: `requests_per_second` 1.0 (the rate after the step), `early_responses` N,
  `recent_responses` M, `slow_factor` F.

Module `horsetrack.countries.japan.jma.etrn_fetch`:
- `RateStepDown(*, start_rps, step_rps, early_responses, recent_responses, slow_factor)`: `rate`
  (start_rps until it steps, step_rps after), `reason` (None until it steps). `observe(response_s)`
  takes one successful page's response time; `observe(problem=text)` one problem (a FetchError, a
  retry, a timeout, a 5xx, a body that is not a 10-minute page). It steps down at the first
  problem, or when the median of the last M response times exceeds F x the median of the run's
  first N (never while those N are still coming in). It returns the reason (a problem's reason
  names the problem) the one time it steps and None on every other call; it never steps back up.
- `rate_stepper() -> RateStepDown` from the config: start = etrn_http's rate for
  www.data.jma.go.jp, the rest from etrn_step_down.
- `backfill(pairs) -> report`: `pairs` the (station_id, date) list of `etrn.backfill_pairs`,
  fetched in that order, one page per pair, cache-first through `Fetcher("jma",
  http=<etrn_http>)` at `etrn.day_task`'s cache path. A cached page that is the whole day (to
  24:00) or the notice page (no 10-minute data that day) is never requested again; a shorter
  copy is requested again. A notice page is a valid answer (cached, counted done, no step). On
  the stepper's step the Fetcher goes to 1.0 requests/s (`Fetcher.set_rate`) for the rest of the
  run. A FetchError or a body that is neither a 10-minute page nor the notice fails that page (a
  body is moved off the cache path) and the run goes on; CircuitOpen (403/429) stops the run.
  `report.stopped` (None or why), `report.failed` ([(station_id, date)]).
- Progress: `paths.reports_dir() / "jma-etrn-backfill.json"`, the run's state when it returns:
  `total` (pairs), `done` (pages now cached: fetched or found in the cache), `from_cache`,
  `failed` (count), `rate` (requests/s now), `stepped_down` (bool), `step_reason` (str or null),
  `stopped` (str or null). Log: `paths.reports_dir() / "jma-etrn-backfill.log"`, a line per step
  down carrying the step reason and a line per stop carrying the stop reason.

Everything is offline: the etrn site is a fake behind httpx.MockTransport wired in through
`Fetcher.__init__` (with a fake clock and sleep, so request spacing is read off the fake clock),
the data dir and the config directory are tmp copies, pages are synthetic (etrn_pages.py).
"""

from __future__ import annotations

import gzip
import importlib
import json
import random
import shutil
import socket
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from horsetrack.core import config as core_config
from horsetrack.core import paths
from horsetrack.core.ingest.fetcher import Fetcher

# isort: split
import etrn_pages as ep

MODULE = "horsetrack.countries.japan.jma.etrn_fetch"
ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "src" / "horsetrack" / "countries" / "japan" / "config"
HOST = "www.data.jma.go.jp"
PROGRESS, LOG = "jma-etrn-backfill.json", "jma-etrn-backfill.log"
USER_AGENT = "horsetrack-tests/0 (offline)"
REAL_SLEEP = time.sleep
PREC_NO = {"1133": 44, "47412": 14}  # Tokyo (府中), Ishikari (札幌)

# The hourly fetch's block as #926 left it: untouched by this ticket.
HOURLY_HTTP = {
    "hosts": {
        "default": {"requests_per_second": 0.2, "jitter": 0.2},
        HOST: {"requests_per_second": 0.2, "jitter": 0.2},
    },
    "max_retries": 2,
    "timeout_s": 60,
    "circuit_breaker": {"stop_on_status": [403, 429], "max_consecutive_failures": 3},
}
# What the driver tests run with: the owner's rates; the slow-response check out of the way
# (N larger than any run here) unless a test sets it.
TEST_HTTP = {
    "hosts": {
        "default": {"requests_per_second": 2.0, "jitter": 0.2},
        HOST: {"requests_per_second": 2.0, "jitter": 0.2},
    },
    "max_retries": 2,
    "timeout_s": 60,
    "circuit_breaker": {"stop_on_status": [403, 429], "max_consecutive_failures": 3},
}
TEST_STEP = {
    "requests_per_second": 1.0,
    "early_responses": 1000,
    "recent_responses": 10,
    "slow_factor": 3.0,
}
PAIRS = [
    (station, date(2024, 6, day)) for day in (1, 2, 8, 9) for station in ("1133", "47412")
]  # sorted by (date, station), as backfill_pairs gives them


def module():
    return importlib.import_module(MODULE)


def etrn():
    return importlib.import_module("horsetrack.countries.japan.jma.etrn")


# ------------------------------------------------------------------------- config


@pytest.fixture
def jma_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A copy of Japan's config directory standing in for the real one; `set(key=value)` rewrites
    jma.yaml's top-level keys."""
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


def test_the_config_holds_the_etrn_rate_and_its_step_down() -> None:
    config = yaml.safe_load((CONFIG_DIR / "jma.yaml").read_text("utf-8"))
    block = config["etrn_http"]
    assert block["hosts"][HOST] == {"requests_per_second": 2.0, "jitter": 0.2}
    assert "default" in block["hosts"]
    assert block["max_retries"] == 2
    assert {403, 429} <= set(block["circuit_breaker"]["stop_on_status"])
    assert isinstance(block["timeout_s"], int | float) and block["timeout_s"] > 0

    step = config["etrn_step_down"]
    assert step["requests_per_second"] == 1.0
    for key in ("early_responses", "recent_responses"):
        assert isinstance(step[key], int) and not isinstance(step[key], bool) and step[key] >= 1
    assert isinstance(step["slow_factor"], int | float) and step["slow_factor"] > 1

    assert config["http"] == HOURLY_HTTP  # the hourly fetch keeps its 0.2 requests/s


# ------------------------------------------------------------------------- the step down


def stepper(**overrides: Any):
    kw = {
        "start_rps": 2.0,
        "step_rps": 1.0,
        "early_responses": 5,
        "recent_responses": 3,
        "slow_factor": 3.0,
    }
    return module().RateStepDown(**{**kw, **overrides})


EARLY = [0.2, 0.25, 0.2, 0.15, 0.2]  # median 0.2: slow means a recent median above 0.6


def test_steady_responses_never_step_down() -> None:
    s = stepper()
    assert (s.rate, s.reason) == (2.0, None)
    for i in range(200):
        assert s.observe(0.2 + (i % 5) / 100) is None
    assert (s.rate, s.reason) == (2.0, None)


def test_one_slow_outlier_does_not_step_down() -> None:
    s = stepper()
    for seconds in [*EARLY, 0.2, 0.2, 0.2, 5.0, 0.2, 0.2, 30.0, 0.2, 0.2]:
        assert s.observe(seconds) is None, seconds
    assert (s.rate, s.reason) == (2.0, None)


def test_a_sustained_rise_steps_down_once_and_for_good() -> None:
    s = stepper()
    for seconds in [*EARLY, 0.2, 0.2, 0.2, 0.9]:
        assert s.observe(seconds) is None, seconds
    reason = s.observe(0.9)  # the last three: 0.2, 0.9, 0.9, median 0.9 > 3 x 0.2
    assert isinstance(reason, str) and reason
    assert (s.rate, s.reason) == (1.0, reason)
    for seconds in [0.9] * 5 + [0.1] * 50:
        assert s.observe(seconds) is None
    assert s.observe(problem="HTTP 503") is None
    assert (s.rate, s.reason) == (1.0, reason)


def test_the_early_median_is_the_runs_own_baseline() -> None:
    # a slow site from the start sets a slow baseline: 5 s is normal for it, 20 s is not
    s = stepper(early_responses=4, recent_responses=3, slow_factor=2.0)
    for seconds in [5.0] * 4 + [5.0, 6.0, 9.0, 5.0, 9.5, 20.0]:
        assert s.observe(seconds) is None, seconds  # the last three's median stays <= 10
    assert s.observe(25.0) is not None  # the last three: 9.5, 20, 25, median 20 > 2 x 5
    assert s.rate == 1.0


def test_nothing_steps_on_slowness_while_the_baseline_fills() -> None:
    s = stepper(early_responses=5)
    for seconds in (0.1, 0.1, 9.0, 9.0):
        assert s.observe(seconds) is None
    assert s.rate == 2.0


@pytest.mark.parametrize(
    "problem",
    [
        "FetchError: HTTP 404 for etrn_10min/1133_2024-06-01",
        "retry: 2 requests for one page",
        "ReadTimeout",
        "HTTP 503",
        "not a 10-minute page",
    ],
)
def test_any_problem_steps_down_at_once(problem: str) -> None:
    for before in ([], [0.2] * 20):
        s = stepper(start_rps=3.0, step_rps=0.5)
        for seconds in before:
            assert s.observe(seconds) is None
        reason = s.observe(problem=problem)
        assert isinstance(reason, str) and problem in reason
        assert (s.rate, s.reason) == (0.5, reason)
        assert s.observe(problem="again") is None
        assert s.observe(0.01) is None
        assert (s.rate, s.reason) == (0.5, reason)


def test_the_stepper_takes_its_numbers_from_the_config(jma_config) -> None:
    s = module().rate_stepper()
    assert s.rate == 2.0
    assert s.observe(problem="HTTP 500") is not None and s.rate == 1.0

    http = json.loads(json.dumps(TEST_HTTP))
    http["hosts"][HOST]["requests_per_second"] = 3.0
    jma_config(
        etrn_http=http,
        etrn_step_down={
            "requests_per_second": 0.5,
            "early_responses": 2,
            "recent_responses": 1,
            "slow_factor": 2.0,
        },
    )
    s = module().rate_stepper()
    assert s.rate == 3.0
    for seconds in (0.1, 0.1, 0.15):  # baseline 0.1; 0.15 is not above 2 x 0.1
        assert s.observe(seconds) is None
    assert s.observe(0.3) is not None
    assert s.rate == 0.5


# ------------------------------------------------------------------------- the fake etrn site


class FakeClock:
    """A monotonic clock that only moves when someone sleeps or a response takes time."""

    def __init__(self) -> None:
        self.now = 5000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.0)


@dataclass
class FakeEtrn:
    """Serves each station-day's full page unless `script[(station, day)]` lists the answers to
    give first: "500", "503", "404", "403" (status), "timeout", "block" (a 200 that is not a
    page), "notice" (the no-10-minute-data page). `slow` pages take 5 s on the fake clock and
    0.2 s of real time."""

    clock: FakeClock
    script: dict[tuple[str, date], list[str]] = field(default_factory=dict)
    slow: set[tuple[str, date]] = field(default_factory=set)
    seen: list[tuple[str, date, float]] = field(default_factory=list)

    @staticmethod
    def body(station: str, day: date) -> bytes:
        layout = "s1" if station.startswith("47") else "a1"
        return ep.page(day, layout=layout, offset=day.day / 10).encode("utf-8")

    def requested(self) -> list[tuple[str, date]]:
        return [(s, d) for s, d, _ in self.seen]

    def handler(self, request: httpx.Request) -> httpx.Response:
        url, query = request.url, request.url.params
        try:
            station = query["block_no"]
            day = date(int(query["year"]), int(query["month"]), int(query["day"]))
        except (KeyError, ValueError):
            return httpx.Response(400, content=b"<html>bad request</html>")
        self.seen.append((station, day, self.clock()))
        layout = "s1" if station.startswith("47") else "a1"
        if (
            url.host != HOST
            or url.path != f"/stats/etrn/view/10min_{layout}.php"
            or int(query.get("prec_no", "0")) != PREC_NO.get(station)
        ):
            return httpx.Response(404, content=b"<html>not found</html>")
        answers = self.script.get((station, day))
        kind = answers.pop(0) if answers else "ok"
        if kind == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if kind.isdigit():
            return httpx.Response(int(kind), content=b"<html>error</html>")
        if kind == "block":
            return httpx.Response(200, content=ep.BLOCK_PAGE.encode("utf-8"))
        if kind == "notice":
            notice = ep.notice_page(day, date(2025, 1, 1), layout=layout)
            return httpx.Response(200, content=notice.encode("utf-8"))
        if (station, day) in self.slow:
            self.clock.sleep(5.0)
            REAL_SLEEP(0.2)
        return httpx.Response(200, content=self.body(station, day))


@dataclass
class World:
    data: Path
    site: FakeEtrn
    fetchers: list[tuple[str, Any]]


def _network_forbidden(*args: object, **kwargs: object) -> None:
    raise RuntimeError("real network access in an offline test (a request outside the Fetcher?)")


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jma_config) -> World:
    importlib.import_module(MODULE)  # red until #1282 lands: the module does not exist yet
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    monkeypatch.setenv("HORSETRACK_USER_AGENT", USER_AGENT)
    jma_config(etrn_http=TEST_HTTP, etrn_step_down=TEST_STEP)

    clock = FakeClock()
    site = FakeEtrn(clock)
    fetchers: list[tuple[str, Any]] = []
    original = Fetcher.__init__

    def offline_init(self: Fetcher, source: str, *, http: Any, **kwargs: Any) -> None:
        kwargs.update(
            transport=httpx.MockTransport(site.handler),
            sleep=clock.sleep,
            clock=clock,
            rng=random.Random(7),
        )
        original(self, source, http=http, **kwargs)
        fetchers.append((source, http))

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


def cache_path(station: str, day: date) -> Path:
    task = etrn().day_task(station, day)
    return paths.raw_page_path("jma", task.page_type, task.year, task.key)


def cached(station: str, day: date) -> bytes | None:
    path = cache_path(station, day)
    return gzip.decompress(path.read_bytes()) if path.is_file() else None


def place(station: str, day: date, body: bytes) -> None:
    path = cache_path(station, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(body, mtime=0))


def progress() -> dict:
    return json.loads((paths.reports_dir() / PROGRESS).read_text("utf-8"))


def log_text() -> str:
    path = paths.reports_dir() / LOG
    return path.read_text("utf-8") if path.is_file() else ""


def gaps(times: list[float]) -> list[float]:
    return [round(b - a, 6) for a, b in zip(times, times[1:], strict=False)]


def assert_progress(**want: Any) -> dict:
    state = progress()
    got = {key: state[key] for key in want}
    assert got == want, state
    return state


# ------------------------------------------------------------------------- the backfill


def test_a_clean_run_fetches_each_page_once_at_two_a_second(world: World) -> None:
    report = module().backfill(PAIRS)

    assert world.site.requested() == PAIRS
    spacing = gaps([t for _, _, t in world.site.seen])
    assert all(0.4 <= g <= 0.6 for g in spacing), spacing  # 2.0 requests/s, jitter 0.2
    for station, day in PAIRS:
        assert cached(station, day) == FakeEtrn.body(station, day), (station, day)
    assert world.fetchers and all(source == "jma" for source, _ in world.fetchers)
    assert all(http["hosts"][HOST]["requests_per_second"] == 2.0 for _, http in world.fetchers)

    assert report.stopped is None and list(report.failed) == []
    assert_progress(
        total=8,
        done=8,
        from_cache=0,
        failed=0,
        rate=2.0,
        stepped_down=False,
        step_reason=None,
        stopped=None,
    )


@pytest.mark.parametrize(
    ("answers", "fails"),
    [
        (["500"], False),
        (["503"], False),
        (["timeout"], False),
        (["404"], True),
        (["block"], True),
    ],
    ids=["500-retried", "503-retried", "timeout-retried", "404", "not-a-page"],
)
def test_a_problem_steps_the_rest_of_the_run_down_to_one_a_second(
    world: World, answers: list[str], fails: bool
) -> None:
    faulty = PAIRS[2]
    world.site.script[faulty] = list(answers)
    report = module().backfill(PAIRS)

    seen = world.site.requested()
    times = [t for _, _, t in world.site.seen]
    first, last = seen.index(faulty), len(seen) - 1 - seen[::-1].index(faulty)
    before, after = gaps(times[: first + 1]), gaps(times[last:])
    assert len(before) == 2 and all(0.4 <= g <= 0.6 for g in before), before
    assert len(after) == len(PAIRS) - 3 and all(0.8 <= g <= 1.2 for g in after), after
    assert [p for p in seen if p != faulty] == [p for p in PAIRS if p != faulty]

    state = assert_progress(total=8, rate=1.0, stepped_down=True, stopped=None)
    assert isinstance(state["step_reason"], str) and state["step_reason"]
    assert state["step_reason"] in log_text()
    assert report.stopped is None
    if fails:
        assert list(report.failed) == [faulty]
        assert_progress(done=7, failed=1)
        assert cached(*faulty) is None  # nothing that is not a page stays at the cache path
    else:
        assert seen.count(faulty) == 2  # retried once by the Fetcher
        assert list(report.failed) == []
        assert_progress(done=8, failed=0)
        assert cached(*faulty) == FakeEtrn.body(*faulty)


def test_a_stop_status_stops_the_run_and_a_rerun_resumes(world: World) -> None:
    world.site.script[PAIRS[3]] = ["403"]
    report = module().backfill(PAIRS)

    assert report.stopped
    assert world.site.requested() == PAIRS[:4]  # nothing is asked after the stop
    for station, day in PAIRS[:3]:
        assert cached(station, day) == FakeEtrn.body(station, day)
    assert all(cached(station, day) is None for station, day in PAIRS[3:])
    state = assert_progress(total=8, done=3)
    assert isinstance(state["stopped"], str) and state["stopped"]
    assert state["stopped"] in log_text()

    world.site.seen.clear()
    report = module().backfill(PAIRS)
    assert report.stopped is None
    assert world.site.requested() == PAIRS[3:]  # only what is missing
    assert_progress(total=8, done=8, from_cache=3, failed=0, stopped=None)


def test_cached_whole_days_and_notices_are_never_asked_again(world: World) -> None:
    kept = {
        p: ep.page(p[1], layout="s1" if p[0] == "47412" else "a1", offset=9.0) for p in PAIRS[:2]
    }
    for (station, day), html in kept.items():
        place(station, day, html.encode("utf-8"))
    short = [(ep.label(i), {}) for i in range(1, 73)]  # taken at noon: up to 12:00 only
    place(*PAIRS[2], ep.page(PAIRS[2][1], short, layout="a1").encode("utf-8"))
    notice = ep.notice_page(PAIRS[3][1], date(2025, 1, 1), layout="s1").encode("utf-8")
    place(*PAIRS[3], notice)
    world.site.script[PAIRS[5]] = ["notice"]  # JMA has no 10-minute data that day

    module().backfill(PAIRS)
    assert world.site.requested() == [PAIRS[2], *PAIRS[4:]]
    for (station, day), html in kept.items():
        assert cached(station, day) == html.encode("utf-8")  # the cache, not a new copy
    assert cached(*PAIRS[2]) == FakeEtrn.body(*PAIRS[2])  # the whole day replaces the short one
    assert cached(*PAIRS[3]) == notice
    assert "10分値データ".encode() in (cached(*PAIRS[5]) or b"")  # the notice, kept
    assert_progress(total=8, done=8, from_cache=3, failed=0, stepped_down=False, stopped=None)

    world.site.seen.clear()
    module().backfill(PAIRS)
    assert world.site.requested() == []
    assert_progress(total=8, done=8, from_cache=8, failed=0)


def test_responses_slowing_down_step_the_run_down(world: World, jma_config) -> None:
    # one wall-clock test: three slow pages take 0.2 s each (and 5 s on the fake clock)
    jma_config(
        etrn_step_down={
            "requests_per_second": 1.0,
            "early_responses": 3,
            "recent_responses": 2,
            "slow_factor": 3.0,
        }
    )
    world.site.slow = set(PAIRS[4:7])
    report = module().backfill(PAIRS)

    assert world.site.requested() == PAIRS
    assert report.stopped is None and list(report.failed) == []
    state = assert_progress(total=8, done=8, failed=0, rate=1.0, stepped_down=True, stopped=None)
    assert state["step_reason"] in log_text()
