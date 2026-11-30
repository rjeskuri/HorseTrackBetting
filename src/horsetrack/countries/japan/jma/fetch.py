"""JMA's hourly AMeDAS downloads fetched through `horsetrack.core.ingest` into the cache the weather
build reads (#926; docs/specs/weather.md, The fetch). `horsetrack japan weather fetch`.

The 過去の気象データ・ダウンロード page (https://www.data.jma.go.jp/risk/obsdl/) posts a form to
`show/table` and gets one Shift_JIS CSV back. `form` builds that post for one station over one
calendar month exactly as #89's fetch did (the cached pages came from it): hourly 気温, 降水量,
日照時間 and 風向・風速 with their quality columns, numbers rather than symbols, dates as literals
(24時 as 0時 of the next day). The station is named `s` + id for a 47xxx SYNOP station and `a` +
id for an AMeDAS station.

The Fetcher (cache-first, rate-limited per host, circuit breaker: the `http` block of
`config/jma.yaml`) keeps each month at `raw/jma/amedas_hourly/<YYYY>/<station>_<YYYY-MM>.html.gz`.
A cached month whose last hourly line is the month's 24時 is never requested again; a copy short
of it (taken before the month ended) is fetched again. A body that is not a download is moved
aside, so the build never reads it and the next run asks again. A month with no observed value is
a gap: cached like any other, reported, and never filled from another station.
"""

from __future__ import annotations

import calendar
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Annotated
from urllib.parse import urlencode

import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.reports import write_report
from horsetrack.core.ingest.fetcher import CircuitOpen, Fetcher, FetchError
from horsetrack.core.ingest.types import FetchTask
from horsetrack.countries.japan.jma import parse
from horsetrack.countries.japan.jma.stations import all_stations

COUNTRY, CONFIG = "japan", "jma"
SOURCE, PAGE_TYPE = "jma", "amedas_hourly"
TABLE_URL = "https://www.data.jma.go.jp/risk/obsdl/show/table"
ENCODING = "cp932"
HOURLY = "9"  # aggrgPeriod 時別値
# 気温, 降水量 (前1時間), 日照時間 (前1時間), 風向・風速
ELEMENTS = (("201", ""), ("101", ""), ("401", ""), ("301", ""))
REPORT_NAME = "jma-weather-fetch.md"
ATTRIBUTION = (
    "出典：気象庁ホームページ（https://www.data.jma.go.jp/risk/obsdl/index.php）。"
    "気象庁「過去の気象データ・ダウンロード」の時別値を加工して作成。"
)

YearMonth = tuple[int, int]
Month = tuple[str, int, int]  # (station_id, year, month)


@dataclass
class FetchReport:
    """What one `backfill` run found; see the module docstring."""

    start: YearMonth
    end: YearMonth
    stations: tuple[str, ...]
    gaps: list[Month] = field(default_factory=list)
    failed: list[Month] = field(default_factory=list)
    stopped: str | None = None
    first_month: dict[str, YearMonth | None] = field(default_factory=dict)
    requested: int = 0  # requests sent to JMA
    from_cache: int = 0  # months answered by the cache alone


def station_form_name(station: str) -> str:
    """The form's name for a station: `s47412` (a 5-digit 47xxx SYNOP station), `a1133`."""
    kind = "s" if len(station) == 5 and station.startswith("47") else "a"
    return kind + station


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))  # as JSON.stringify


def form(station: str, year: int, month: int) -> dict[str, str]:
    """The download form for one station over one calendar month (JST), #89's fields."""
    last = calendar.monthrange(year, month)[1]
    return {
        "stationNumList": _json([station_form_name(station)]),
        "aggrgPeriod": HOURLY,
        "elementNumList": _json([list(e) for e in ELEMENTS]),
        "interAnnualType": "1",  # one continuous period
        "ymdList": _json([str(year), str(year), str(month), str(month), "1", str(last)]),
        "option": _json({"list": ["obs"], "nyear": 0}),
        "downloadFlag": "true",
        "rmkFlag": "1",  # 品質情報, 現象なし情報, 均質番号
        "disconnectFlag": "1",  # every value, across homogeneity breaks
        "youbiFlag": "0",
        "fukenFlag": "0",
        "kijiFlag": "0",
        "csvFlag": "1",  # numbers, not symbols
        "jikantaiFlag": "0",
        "jikantaiList": _json([1, 24]),
        "ymdLiteral": "1",
    }


def month_task(station: str, year: int, month: int) -> FetchTask:
    key = f"{station}_{year:04d}-{month:02d}"
    body = urlencode(form(station, year, month))
    return FetchTask(SOURCE, PAGE_TYPE, key, TABLE_URL, year, method="POST", body=body)


def months(start: YearMonth, end: YearMonth) -> list[YearMonth]:
    """Every (year, month) from start to end, both included."""
    first, last = start[0] * 12 + start[1] - 1, end[0] * 12 + end[1] - 1
    return [(i // 12, i % 12 + 1) for i in range(first, last + 1)]


def last_full_month(today: date) -> YearMonth:
    """The last month that has ended in JST on `today`: the month before today's."""
    return (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)


def _read(body: bytes, station: str, year: int, month: int) -> pd.DataFrame:
    """The page's hourly rows; ValueError when it is not a whole JMA download of that month."""
    text = body.decode(ENCODING)
    parse.downloaded_utc(text)  # the build stamps ingested_utc from it
    return parse.parse_amedas_page(text, station_id=station, year=year, month=month)


def _complete(frame: pd.DataFrame, year: int, month: int) -> bool:
    """Whether the last hourly line is the month's 24時 (the next month's 1st 00:00 JST)."""
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    end = datetime(ny, nm, 1, tzinfo=parse.JST).astimezone(timezone.utc)
    return len(frame) > 0 and frame["obs_utc"].max() == pd.Timestamp(end)


def _observed(frame: pd.DataFrame) -> bool:
    return bool(frame[list(parse.VALUES)].notna().to_numpy().any())


def _fetch_month(
    fetcher: Fetcher, station: str, year: int, month: int
) -> tuple[pd.DataFrame, bool]:
    """(rows, from the cache alone) of one station-month, cache-first. A cached copy that is not
    a whole month is fetched again; a fetched body that is not a download is quarantined (moved
    off the cache path) and raised as a FetchError. CircuitOpen propagates."""
    task = month_task(station, year, month)
    page = fetcher.fetch(task)
    if page.meta.get("from_cache"):
        try:
            frame = _read(page.body, station, year, month)
        except ValueError:
            frame = None
        if frame is not None and _complete(frame, year, month):
            return frame, True
        if frame is not None:
            # a short but valid copy: refetched as mutable, so the Fetcher keeps it aside and
            # puts it back if JMA answers with something that is not a download
            task = replace(task, mutable=True)
        page = fetcher.fetch(task, force=True)
    try:
        return _read(page.body, station, year, month), False
    except ValueError as exc:
        fetcher.quarantine(task)
        raise FetchError(f"not a JMA download for {PAGE_TYPE}/{task.key}: {exc}") from None


def _plan_stations(chosen: Iterable[str] | None) -> tuple[str, ...]:
    known = all_stations()
    if chosen is None:
        return known
    picked = tuple(dict.fromkeys(str(s) for s in chosen))
    unknown = [s for s in picked if s not in known]
    if unknown:
        raise KeyError(f"not a station of jma/stations.yaml: {unknown}; known: {list(known)}")
    if not picked:
        raise ValueError("no station given")
    return picked


def backfill(
    start: YearMonth,
    end: YearMonth | None = None,
    *,
    stations: Sequence[str] | None = None,
    today: date | None = None,
    echo: Callable[[str], None] | None = None,
) -> FetchReport:
    """Fetch every month of [start, end] for each station into the cache and report gaps, failed
    months and each station's first month with data. `end` None: the last full month in JST;
    months that have not started on `today` (JST) are left out. Stops early, returning what it
    has, when the circuit opens, after as many failed months in a row as the breaker allows, or
    on Ctrl-C. Refuses (before any request) an unknown station or start after end."""
    today = today or datetime.now(parse.JST).date()
    start = (int(start[0]), int(start[1]))
    end = last_full_month(today) if end is None else (int(end[0]), int(end[1]))
    for ym in (start, end):
        if not 1 <= ym[1] <= 12:
            raise ValueError(f"not a month: {ym}")
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    chosen = _plan_stations(stations)
    span = [ym for ym in months(start, end) if date(ym[0], ym[1], 1) <= today]
    if not span:
        raise ValueError(f"no month from {start} to {end} has started on {today}")
    http = load_country_yaml(COUNTRY, CONFIG)["http"]
    limit = int((http.get("circuit_breaker") or {}).get("max_consecutive_failures", 3))
    say = echo or (lambda _line: None)

    report = FetchReport(span[0], span[-1], chosen, first_month=dict.fromkeys(chosen))
    fetcher = Fetcher(SOURCE, http=http)
    streak = 0
    total = len(chosen) * len(span)
    try:
        for i, (station, (year, month)) in enumerate(((s, ym) for s in chosen for ym in span), 1):
            label = f"[{i}/{total}] {station} {year:04d}-{month:02d}"
            sent = fetcher.requests_sent
            try:
                frame, cached = _fetch_month(fetcher, station, year, month)
            except CircuitOpen as exc:
                report.stopped = f"circuit open: {exc}"
                break
            except FetchError as exc:
                report.failed.append((station, year, month))
                say(f"{label}: FAILED {exc}")
                streak += 1
                if streak >= limit:
                    report.stopped = f"{streak} failed months in a row"
                    break
                continue
            finally:
                report.requested += fetcher.requests_sent - sent
            report.from_cache += cached
            if not cached:
                streak = 0  # a cache hit says nothing about JMA
            if _observed(frame):
                if report.first_month[station] is None:
                    report.first_month[station] = (year, month)
            else:
                report.gaps.append((station, year, month))
            if not cached:
                say(f"{label}: {len(frame)} rows{'' if _observed(frame) else ', no data'}")
    except KeyboardInterrupt:
        report.stopped = "interrupted"
    finally:
        fetcher.close()
    return report


# ------------------------------------------------------------------------------- the command


def _ym(value: YearMonth | None) -> str:
    return "none" if value is None else f"{value[0]:04d}-{value[1]:02d}"


def report_text(report: FetchReport, *, run_utc: datetime) -> str:
    """The private report: the run, then per station its first month with data, gaps and failed
    months within the run's span."""
    lines = [
        "# JMA hourly fetch (#926)",
        "",
        f"Run {run_utc:%Y-%m-%d %H:%M:%S} UTC over {_ym(report.start)} to {_ym(report.end)}, "
        f"{len(report.stations)} stations; {report.requested} requests, "
        f"{report.from_cache} months from the cache.",
        f"Stopped early: {report.stopped}." if report.stopped else "Finished.",
        "",
        "A first month is the first of this run's span with an observed value; when it is the "
        "span's first month the station may have data before it. Gaps are months whose download "
        "holds no observed value; no other station fills them.",
        "",
        "| station | first month with data | gap months | failed months |",
        "| --- | --- | --- | --- |",
    ]
    for station in report.stations:
        gaps = [_ym((y, m)) for s, y, m in report.gaps if s == station]
        failed = [_ym((y, m)) for s, y, m in report.failed if s == station]
        lines.append(
            f"| {station} | {_ym(report.first_month.get(station))} | "
            f"{', '.join(gaps) or '-'} | {', '.join(failed) or '-'} |"
        )
    lines += ["", ATTRIBUTION, ""]
    return "\n".join(lines)


def _month_option(value: str | None) -> YearMonth | None:
    if value is None:
        return None
    try:
        parsed = datetime.strptime(value, "%Y-%m")
    except ValueError:
        raise typer.BadParameter(f"not a month YYYY-MM: {value!r}") from None
    if len(value) != 7:
        raise typer.BadParameter(f"not a month YYYY-MM: {value!r}")
    return parsed.year, parsed.month


FromOpt = Annotated[str, typer.Option("--from", help="First month, YYYY-MM (e.g. 2003-10).")]
ToOpt = Annotated[
    str | None,
    typer.Option("--to", help="Last month, YYYY-MM; default: the last full month in JST."),
]
StationOpt = Annotated[
    list[str] | None,
    typer.Option("--station", help="A station id of jma/stations.yaml; repeat it; default: all."),
]


def fetch_command(start: FromOpt, end: ToOpt = None, station: StationOpt = None) -> None:
    """Fetch JMA's hourly downloads per station-month into the cache (one request per 5 s, a
    stop on 403 or 429; safe to rerun: it resumes). `weather build` then rebuilds the table."""
    first, last = _month_option(start), _month_option(end)
    today = datetime.now(parse.JST).date()
    try:
        report = backfill(first, last, stations=station or None, today=today, echo=typer.echo)
    except (KeyError, ValueError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    for s, y, m in report.gaps:
        typer.echo(f"gap {s} {_ym((y, m))}: no observed value")
    for s, y, m in report.failed:
        typer.echo(f"failed {s} {_ym((y, m))}")
    for s in report.stations:
        typer.echo(f"first month with data {s}: {_ym(report.first_month[s])}")
    path = paths.reports_dir() / REPORT_NAME
    write_report(path, report_text(report, run_utc=datetime.now(timezone.utc)), sources=(SOURCE,))
    typer.echo(
        f"jma fetch {_ym(report.start)} to {_ym(report.end)}: {report.requested} requests, "
        f"{report.from_cache} months from the cache, {len(report.gaps)} gaps, "
        f"{len(report.failed)} failed; report {path}"
    )
    if report.stopped:
        typer.echo(f"stopped early: {report.stopped}; rerun the same command to resume")
        raise typer.Exit(1)
