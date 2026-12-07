"""The etrn 10-minute backfill (#1282; docs/specs/weather.md, The 10-minute table):
`horsetrack japan weather fetch-10min`.

`backfill(pairs)` fetches one etrn page per (station, day) through `core.ingest`'s Fetcher with the
`etrn_http` block of `config/jma.yaml` (2 requests/s, the owner's 2026-12-07 rate), cache-first at
`etrn.day_task`'s path. A cached whole day (to 24:00) or notice page is never requested again; a
shorter copy is. The run steps down to `etrn_step_down.requests_per_second` for good the first
time it sees a problem or slow responses (`RateStepDown`), and a rerun starts at the stepped rate
while the progress file says so. A FetchError or a body that is neither a 10-minute page nor the
notice fails that page (the body is moved off the cache path); a 403 or 429 (CircuitOpen) stops
the run. Progress (`reports/jma-etrn-backfill.json`) and a log (`reports/jma-etrn-backfill.log`)
sit under the data dir; the command also writes the private coverage report
`reports/jma-etrn-10min-coverage.md`.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.reports import write_report
from horsetrack.core.ingest.fetcher import CircuitOpen, Fetcher, FetchError
from horsetrack.countries.japan.jma import etrn
from horsetrack.countries.japan.jma.stations import all_stations

COUNTRY, CONFIG = "japan", "jma"
HTTP_KEY, STEP_KEY = "etrn_http", "etrn_step_down"
PROGRESS_NAME, LOG_NAME = "jma-etrn-backfill.json", "jma-etrn-backfill.log"
REPORT_NAME = "jma-etrn-10min-coverage.md"
MAIN_START = date(2008, 1, 1)  # the backfill's first span: 2008 to yesterday
PROBE_DAY = date(2003, 10, 1)  # the probe: one page per station, then back to here
PROBE_END = date(2007, 12, 31)
PROGRESS_EVERY = 25  # pairs between progress writes
ATTRIBUTION = (
    "出典：気象庁ホームページ（https://www.data.jma.go.jp/stats/etrn/index.php）。"
    "過去の気象データ検索の10分ごとの値を加工して作成。"
)

Pair = tuple[str, date]


# ------------------------------------------------------------------------------- the step down


class RateStepDown:
    """The owner's step down (2026-12-07): `rate` is `start_rps` until the first problem, or until
    the median of the last `recent_responses` response times exceeds `slow_factor` x the median
    of the run's first `early_responses` (never while those are still coming in); `step_rps`
    from then on, for good. `observe` returns the reason the one time it steps, else None."""

    def __init__(
        self,
        *,
        start_rps: float,
        step_rps: float,
        early_responses: int,
        recent_responses: int,
        slow_factor: float,
    ) -> None:
        self.rate = float(start_rps)
        self.reason: str | None = None
        self._step_rps = float(step_rps)
        self._early_n, self._recent_n = int(early_responses), int(recent_responses)
        self._factor = float(slow_factor)
        self._early: list[float] = []
        self._recent: list[float] = []

    def observe(self, response_s: float | None = None, *, problem: str | None = None) -> str | None:
        if self.reason is not None:
            return None
        if problem is not None:
            return self._step(f"problem: {problem}")
        if response_s is None:
            raise TypeError("observe() takes a response time or a problem")
        if len(self._early) < self._early_n:
            self._early.append(response_s)
        self._recent = [*self._recent, response_s][-self._recent_n :]
        if len(self._early) < self._early_n:
            return None
        baseline, recent = statistics.median(self._early), statistics.median(self._recent)
        if recent > self._factor * baseline:
            return self._step(
                f"slow responses: median of the last {len(self._recent)} {recent:.3f} s > "
                f"{self._factor:g} x the first {self._early_n}'s median {baseline:.3f} s"
            )
        return None

    def _step(self, reason: str) -> str:
        self.rate, self.reason = self._step_rps, reason
        return reason


def _positive(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{where} in config/{CONFIG}.yaml must be a number, got {value!r}")
    if value <= 0:
        raise ValueError(f"{where} must be positive, got {value!r}")
    return float(value)


def rate_stepper() -> RateStepDown:
    """The step down from config/jma.yaml: etrn_http's rate for JMA's host, etrn_step_down's
    rate and thresholds."""
    config = load_country_yaml(COUNTRY, CONFIG)
    hosts = config[HTTP_KEY]["hosts"]
    host = hosts.get(etrn.HOST) or hosts["default"]
    step = config[STEP_KEY]
    return RateStepDown(
        start_rps=_positive(host["requests_per_second"], f"{HTTP_KEY}.hosts"),
        step_rps=_positive(step["requests_per_second"], f"{STEP_KEY}.requests_per_second"),
        early_responses=int(_positive(step["early_responses"], f"{STEP_KEY}.early_responses")),
        recent_responses=int(_positive(step["recent_responses"], f"{STEP_KEY}.recent_responses")),
        slow_factor=_positive(step["slow_factor"], f"{STEP_KEY}.slow_factor"),
    )


# ------------------------------------------------------------------------------- the backfill


@dataclass
class BackfillReport:
    """What one `backfill` run did; the progress file holds the same numbers."""

    total: int
    done: int = 0  # pages now cached: fetched or found in the cache
    from_cache: int = 0
    failed: list[Pair] = field(default_factory=list)
    requested: int = 0  # requests sent to JMA
    rate: float = 0.0
    stepped_down: bool = False
    step_reason: str | None = None
    stopped: str | None = None


class _Log:
    """Timestamped lines appended to the backfill log, echoed too when asked."""

    def __init__(self, path: Path, echo: Callable[[str], None] | None) -> None:
        self.path, self.echo = path, echo

    def __call__(self, line: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"{stamp} {line}\n")
        if self.echo is not None:
            self.echo(line)


def progress_path() -> Path:
    return paths.reports_dir() / PROGRESS_NAME


def _read_progress() -> dict:
    try:
        state = json.loads(progress_path().read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_progress(report: BackfillReport) -> None:
    state = {
        "total": report.total,
        "done": report.done,
        "from_cache": report.from_cache,
        "failed": len(report.failed),
        "rate": report.rate,
        "stepped_down": report.stepped_down,
        "step_reason": report.step_reason,
        "stopped": report.stopped,
        "requested": report.requested,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path = progress_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read(body: bytes, station: str, day: date) -> tuple[str, Any]:
    """("notice", first viewable day) | ("table", frame) | ("bad", why) for one page body."""
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        return "bad", f"not UTF-8: {exc}"
    first = etrn.unavailable_from(text)
    if first is not None:
        return "notice", first
    try:
        return "table", etrn.parse_etrn_10min(text, station_id=station, day=day)
    except ValueError as exc:
        return "bad", str(exc)


def _fetch_day(fetcher: Fetcher, station: str, day: date) -> tuple[bool, float | None]:
    """(from the cache alone, response seconds) of one station-day, cache-first. A cached page
    that is neither the whole day nor the notice is fetched again; a fetched body that is
    neither is quarantined and raised as a FetchError. CircuitOpen propagates."""
    task = etrn.day_task(station, day)
    page = fetcher.fetch(task)
    if page.meta.get("from_cache"):
        kind, value = _read(page.body, station, day)
        if kind == "notice" or (kind == "table" and etrn.whole_day(value, day)):
            return True, None
        if kind == "table":
            # a short but valid copy: refetched as mutable, so the Fetcher keeps it aside and
            # puts it back if JMA answers with something that is not a page
            task = replace(task, mutable=True)
        page = fetcher.fetch(task, force=True)
    kind, value = _read(page.body, station, day)
    if kind == "bad":
        fetcher.quarantine(task)
        raise FetchError(f"not a 10-minute page for {etrn.PAGE_TYPE}/{task.key}: {value}")
    return False, page.meta.get("response_s")


def backfill(pairs: Iterable[Pair], *, echo: Callable[[str], None] | None = None) -> BackfillReport:
    """Fetch each (station_id, day) of `pairs`, in order, into the cache; see the module
    docstring. Stops early, returning what it has, on CircuitOpen, after as many failed pages in
    a row as the breaker allows, or on Ctrl-C; a rerun resumes from the cache."""
    pairs = list(pairs)
    http = load_country_yaml(COUNTRY, CONFIG)[HTTP_KEY]
    limit = int((http.get("circuit_breaker") or {}).get("max_consecutive_failures", 3))
    stepper = rate_stepper()
    log = _Log(paths.reports_dir() / LOG_NAME, echo)
    report = BackfillReport(total=len(pairs))
    fetcher = Fetcher(etrn.SOURCE, http=http)

    def stepped(reason: str | None) -> None:
        if reason is None:
            return
        fetcher.set_rate(etrn.HOST, stepper.rate)
        report.rate, report.stepped_down, report.step_reason = stepper.rate, True, reason
        log(f"step down to {stepper.rate:g} requests/s: {reason}")

    earlier = _read_progress()
    if earlier.get("stepped_down"):
        stepped(
            stepper.observe(problem=f"an earlier run stepped down ({earlier.get('step_reason')})")
        )
    report.rate = stepper.rate
    log(f"backfill of {len(pairs)} station-days at {stepper.rate:g} requests/s")
    _write_progress(report)
    streak = 0
    try:
        for i, (station, day) in enumerate(pairs, 1):
            sent = fetcher.requests_sent
            try:
                cached, response_s = _fetch_day(fetcher, station, day)
            except CircuitOpen as exc:
                stepped(stepper.observe(problem=f"CircuitOpen: {exc}"))
                report.stopped = f"circuit open: {exc}"
                break
            except FetchError as exc:
                report.failed.append((station, day))
                log(f"[{i}/{len(pairs)}] {station} {day}: FAILED {exc}")
                stepped(stepper.observe(problem=f"FetchError: {exc}"))
                streak += 1
                if streak >= limit:
                    report.stopped = f"{streak} failed pages in a row"
                    break
                continue
            finally:
                report.requested += fetcher.requests_sent - sent
            report.done += 1
            report.from_cache += cached
            if not cached:
                streak = 0  # a cache hit says nothing about JMA
                requests = fetcher.requests_sent - sent
                if requests > 1:
                    stepped(stepper.observe(problem=f"retry: {requests} requests for one page"))
                elif response_s is not None:
                    stepped(stepper.observe(response_s))
            if i % PROGRESS_EVERY == 0:
                _write_progress(report)
                if i % (PROGRESS_EVERY * 20) == 0:
                    log(f"[{i}/{len(pairs)}] {report.done} done, {len(report.failed)} failed")
    except KeyboardInterrupt:
        report.stopped = "interrupted"
    except Exception as exc:  # recorded for a detached run, then raised
        report.stopped = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        fetcher.close()
        report.rate = stepper.rate
        if report.stopped:
            log(f"stopped: {report.stopped}")
        log(
            f"backfill end: {report.done}/{report.total} done ({report.from_cache} from the "
            f"cache), {len(report.failed)} failed, {report.requested} requests"
        )
        _write_progress(report)
    return report


# ------------------------------------------------------------------------------- coverage


@dataclass
class Coverage:
    """Per station, what the cache holds: JMA's first viewable 10-minute day (the probe page or
    any notice), the first day with an observed value, and per year the pages by kind."""

    first_viewable: dict[str, str] = field(default_factory=dict)
    first_data: dict[str, date] = field(default_factory=dict)
    years: dict[tuple[str, int], Counter] = field(default_factory=lambda: defaultdict(Counter))


def coverage(stations: Sequence[str], raw: Path | None = None) -> Coverage:
    """Read every cached etrn page of `stations` once, one at a time."""
    raw = Path(raw) if raw is not None else paths.raw_dir(etrn.SOURCE)
    chosen, out = set(stations), Coverage()
    for station, day, path in etrn.cached_pages(raw):
        if station not in chosen:
            continue
        try:
            body = gzip.decompress(path.read_bytes())
        except (OSError, EOFError):
            body = b""
        kind, value = _read(body, station, day)
        counts = out.years[(station, day.year)]
        if kind == "notice":
            counts["notice"] += 1
            out.first_viewable.setdefault(station, value.isoformat())
        elif kind == "table":
            counts["table"] += 1
            if day == PROBE_DAY:
                out.first_viewable[station] = f"on or before {PROBE_DAY}"
            if etrn.observed(value):
                counts["data"] += 1
                out.first_data.setdefault(station, day)
        else:
            counts["unreadable"] += 1
    return out


def report_text(
    reports: Sequence[BackfillReport],
    cover: Coverage,
    stations: Sequence[str],
    *,
    run_utc: datetime,
) -> str:
    lines = ["# JMA etrn 10-minute backfill (#1282)", ""]
    for report in reports:
        lines.append(
            f"Run {run_utc:%Y-%m-%d %H:%M:%S} UTC: {report.total} station-days, {report.done} "
            f"cached ({report.from_cache} from the cache), {len(report.failed)} failed, "
            f"{report.requested} requests, ending at {report.rate:g} requests/s"
            + (f" (stepped down: {report.step_reason})" if report.stepped_down else "")
            + (f". Stopped early: {report.stopped}." if report.stopped else ". Finished.")
        )
    lines += [
        "",
        "Coverage of the whole cache (`raw/jma/etrn_10min`), not only this run. JMA's first "
        f"viewable day is the one its notice page names; `on or before {PROBE_DAY}` when the "
        "probe page has a table; `not probed` when no page said. The first day with data is the "
        "first cached page holding an observed value.",
        "",
        "| station | JMA's first viewable 10-minute day | first cached day with data |",
        "| --- | --- | --- |",
    ]
    for station in stations:
        first = cover.first_data.get(station)
        lines.append(
            f"| {station} | {cover.first_viewable.get(station, 'not probed')} | "
            f"{first.isoformat() if first else 'none'} |"
        )
    lines += [
        "",
        "| station | year | days with a table | with data | notice days | unreadable |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for station, year in sorted(cover.years, key=lambda k: (stations.index(k[0]), k[1])):
        c = cover.years[(station, year)]
        lines.append(
            f"| {station} | {year} | {c['table']} | {c['data']} | {c['notice']} | "
            f"{c['unreadable']} |"
        )
    lines += ["", ATTRIBUTION, ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------- the command


def read_meetings(path: Path | None = None) -> list[tuple[date, str]]:
    """(race_date, venue) of the JRA meeting calendar, read column-scoped."""
    path = Path(path) if path is not None else paths.processed_dir("jra") / "jrdb_meetings.parquet"
    table = pq.read_table(path, columns=["race_date", "venue"])
    return list(zip(table["race_date"].to_pylist(), table["venue"].to_pylist(), strict=True))


def _plan_stations(chosen: Sequence[str] | None) -> tuple[str, ...]:
    known = all_stations()
    if not chosen:
        return known
    picked = tuple(dict.fromkeys(str(s) for s in chosen))
    unknown = [s for s in picked if s not in known]
    if unknown:
        raise KeyError(f"not a station of jma/stations.yaml: {unknown}; known: {list(known)}")
    return picked


def _span_pairs(
    meetings: list[tuple[date, str]], stations: Sequence[str], start: date, end: date
) -> list[Pair]:
    wanted = set(stations)
    pairs = etrn.backfill_pairs(meetings, start=start, end=end)
    return [p for p in pairs if p[0] in wanted]


def _probe(
    meetings: list[tuple[date, str]],
    stations: Sequence[str],
    start: date | None,
    end: date | None,
    yesterday: date,
    echo: Callable[[str], None],
) -> list[BackfillReport]:
    """One page per station on PROBE_DAY, then each station's pairs from JMA's first viewable
    day (or `start`, default PROBE_DAY, whichever is later) to `end` (default PROBE_END)."""
    first = backfill([(s, PROBE_DAY) for s in stations], echo=echo)
    if first.stopped:
        return [first]
    floor = start or PROBE_DAY
    last = min(end or PROBE_END, yesterday)
    pairs: list[Pair] = []
    for station in stations:
        if (station, PROBE_DAY) in first.failed:
            echo(f"probe {station}: failed, no pre-2008 pairs")
            continue
        task = etrn.day_task(station, PROBE_DAY)
        cached = paths.raw_page_path(task.source, task.page_type, task.year, task.key)
        viewable = etrn.unavailable_from(gzip.decompress(cached.read_bytes()).decode("utf-8"))
        echo(f"probe {station}: JMA's first viewable day {viewable or f'<= {PROBE_DAY}'}")
        pairs += _span_pairs(meetings, [station], max(floor, viewable or floor), last)
    pairs.sort(key=lambda pair: (pair[1], pair[0]))
    return [first, backfill(pairs, echo=echo)]


def _day_option(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        if len(value) != 10:
            raise ValueError(value)
        return date.fromisoformat(value)
    except ValueError:
        raise typer.BadParameter(f"not a day YYYY-MM-DD: {value!r}") from None


FromOpt = Annotated[
    str | None,
    typer.Option("--from", help="First day, YYYY-MM-DD; default 2008-01-01 (--probe: 2003-10-01)."),
]
ToOpt = Annotated[
    str | None,
    typer.Option("--to", help="Last day; default yesterday in JST (--probe: 2007-12-31)."),
]
StationOpt = Annotated[
    list[str] | None,
    typer.Option("--station", help="A station id of jma/stations.yaml; repeat it; default: all."),
]
ProbeOpt = Annotated[
    bool,
    typer.Option(
        "--probe",
        help="Ask each station's 2003-10-01 page, then fetch its race days before 2008 from "
        "JMA's first viewable 10-minute day.",
    ),
]


def fetch_command(
    start: FromOpt = None, end: ToOpt = None, station: StationOpt = None, probe: ProbeOpt = False
) -> None:
    """Fetch JMA's etrn 10-minute pages for the venue stations on race days and the day before
    (2 requests/s, stepping down to 1 on any problem; a stop on 403 or 429; safe to rerun: it
    resumes). `weather build-10min` then rebuilds the table."""
    first, last = _day_option(start), _day_option(end)
    yesterday = datetime.now(etrn.JST).date() - timedelta(days=1)
    try:
        stations = _plan_stations(station)
        meetings = read_meetings()
        if probe:
            reports = _probe(meetings, stations, first, last, yesterday, typer.echo)
        else:
            span = (first or MAIN_START, min(last or yesterday, yesterday))
            if span[0] > span[1]:
                raise ValueError(f"no day from {span[0]} to {span[1]} has ended in JST")
            reports = [backfill(_span_pairs(meetings, stations, *span), echo=typer.echo)]
    except (KeyError, ValueError, OSError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    for report in reports:
        for s, d in report.failed:
            typer.echo(f"failed {s} {d}")
    path = paths.reports_dir() / REPORT_NAME
    text = report_text(reports, coverage(stations), stations, run_utc=datetime.now(timezone.utc))
    write_report(path, text, sources=(etrn.SOURCE,))
    typer.echo(f"report {path}; progress {progress_path()}")
    stopped = next((report.stopped for report in reports if report.stopped), None)
    if stopped:
        typer.echo(f"stopped early: {stopped}; rerun the same command to resume")
        raise typer.Exit(1)
