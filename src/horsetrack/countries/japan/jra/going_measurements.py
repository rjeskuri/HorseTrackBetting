"""JRA going measurements (turf cushion value クッション値, soil moisture 含水率 at the goal and the
fourth corner) from the live site and the archive PDFs, into the store's `track_condition` table
(ticket #228). Parsing is pure; every fetch goes through a `core.ingest` Fetcher.

Sources (layouts checked 2026-12-07, real pages under $HORSETRACK_DATA_DIR/fixtures/jra/):

- the live fragments /keiba/baba/_data_cushion.html and _data_moist.html: one `div[id^=rc]` per
  venue (its name in `title`), units newest first, each a measurement clock with no year and no
  発表 ('11月29日（日曜）7時00分'). The year is the fetch's (Tokyo), or the year before for a unit
  dated after the fetch day.
- the venue tabs /keiba/baba/, index2.html, ...: the going label and the course in use, read by
  `jra.going` (published at the tab's 現在 clock).
- the archive: a page per year (/keiba/baba/archive/2018.html ..., the current year at
  /keiba/baba/archive/) listing one PDF per meeting, posted the Thursday after it. Moisture is
  published from 2018-07-27, the cushion value from 2020-09; 2017.html answers 403. Two layouts,
  read from pypdf's text: 2025 onward one row per measurement day (第N日 on race days, the course
  in use, a cushion clock and value, a moisture clock and four moistures), 2018-2024 week blocks
  (a date range from the Friday, weekday columns, no clock).

Availability (owner, #228, 2026-11-26): a measurement with a clock counts from clock + 30 min
(Tokyo, stored UTC), each measurement from its own clock; a clock-less week column from 10:00
Tokyo on a race day and 18:00 Tokyo on the Friday. Archive rows carry no going label (historic
going comes from races.going). `available_utc` = `published_utc`.

A pre-race-day measurement (an archive row without 第N日, a week block's Friday column, a live
unit on 金曜) belongs to the next race day. Rows are cumulative per (venue, race_date, surface):
each row holds, for every value, the latest one published by its `published_utc` for that key,
so `track_condition.as_of` (the latest row by t) shows the latest of each quantity. Values never
carry from one race date to another. Missing values are null, never 0; dirt has no cushion and no
rail letter.
"""

from __future__ import annotations

import io
import json
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import pandas as pd
from bs4 import Tag

from horsetrack.core.config import load_source
from horsetrack.core.ingest.fetcher import FetchError
from horsetrack.core.ingest.types import FetchTask, RawPage
from horsetrack.core.store import schemas, tables
from horsetrack.countries.japan.jra import going, going_fetch
from horsetrack.countries.japan.jra import track_condition as tc
from horsetrack.countries.japan.jra.official_pages import soup, venue_code

SOURCE = "jra"
ARCHIVE_PATH = "/keiba/baba/archive/"
CUSHION_PATH = "/keiba/baba/_data_cushion.html"
MOIST_PATH = "/keiba/baba/_data_moist.html"
FIRST_YEAR = 2018  # the first archive year; 2017.html answers 403 and trips the breaker
REPORT_NAME = "jra-going-backfill.json"
ARCHIVE_PAGE_TYPE = "going_archive"
PDF_PAGE_TYPE = "going_archive_pdf"
FRAGMENT_PAGE_TYPE = "going_fragment"

LAG = timedelta(minutes=30)  # a clocked measurement counts from its clock + 30 min
RACE_DAY_HOUR = 10  # clock-less race-day column: 10:00 Tokyo
FRIDAY_HOUR = 18  # clock-less pre-race column: 18:00 Tokyo

_CARRIED = ("going", "rail", "cushion", "moisture_goal", "moisture_4c")
_STRINGS = ("jurisdiction", "venue", "surface", "going", "rail")
_WEEKDAYS = "月火水木金土日"
_FRIDAY = 4

# after NFKC, spaces collapsed
_UNIT_CLOCK = re.compile(
    r"([0-9]{1,2})月([0-9]{1,2})日\s*\((.)曜?\)\s*([0-9]{1,2})時([0-9]{1,2})分"
)
_TITLE = re.compile(r"([0-9]{4})年\s*第?\s*[0-9]+\s*回\s*(\S+?)競馬")
_ROW = re.compile(r"(?:第\s*([0-9]+)\s*日\s+)?([0-9]{1,2})月\s*([0-9]{1,2})日\s+(.)曜日\s+(.+)")
_CLOCK = re.compile(r"([0-9]{1,2}):([0-9]{2})")
_BLOCK_START = re.compile(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日")
_WEEKDAY_TOKEN = re.compile(r"(.)曜日")
_RAIL_LETTER = re.compile(r"[A-D]")


def _tokyo() -> ZoneInfo:
    return ZoneInfo(load_source("japan", SOURCE).timezone)


def _host() -> str:
    return load_source("japan", SOURCE).hosts.official.rstrip("/")


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _venue(name: str) -> str:
    code = venue_code(name)
    if code is None:
        raise ValueError(f"going measurements: venue {name!r} is not in jra.yaml")
    return code


def _at(day: date, hour: int, minute: int = 0) -> datetime:
    """A Tokyo wall-clock time on `day`, in UTC."""
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=_tokyo()).astimezone(
        timezone.utc
    )


# ---------------------------------------------------------------- cumulative rows


def _event(venue: str, race_date: date, surface: str, t: datetime, **values: Any) -> dict:
    """One publication of some values of a key (the others unknown at t)."""
    return {"venue": venue, "race_date": race_date, "surface": surface, "published_utc": t,
            **values}  # fmt: skip


def _frame(events: Iterable[dict], ingested: pd.Timestamp | datetime | None) -> pd.DataFrame:
    records = [
        {
            "jurisdiction": tc.JURISDICTION,
            "venue": e["venue"],
            "race_date": e["race_date"],
            "surface": e["surface"],
            "going": e.get("going"),
            "rail": e.get("rail") if e["surface"] == "turf" else None,
            "cushion": e.get("cushion", float("nan")) if e["surface"] == "turf" else float("nan"),
            "moisture_goal": e.get("moisture_goal", float("nan")),
            "moisture_4c": e.get("moisture_4c", float("nan")),
            "published_utc": e["published_utc"],
            "available_utc": e["published_utc"],
            "ingested_utc": ingested,
        }
        for e in events
    ]
    return cumulate(pd.DataFrame.from_records(records, columns=list(tc.COLUMNS)))


def cumulate(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` (the table's columns, any order, publications possibly repeated) as the table's
    cumulative rows: one row per (venue, race_date, surface, published_utc) holding each value's
    latest non-null one published by then for that key (a repeated publication's later ingest
    wins a conflict), available_utc = published_utc, sorted as the table is declared."""
    frame = tc._typed(frame.loc[:, list(tc.COLUMNS)].copy())
    if frame.empty:
        return frame.reset_index(drop=True)
    for column in _STRINGS:
        values = frame[column].astype(object)
        frame[column] = values.where(values.notna(), None)
    keys = [*tc.KEY, "published_utc"]
    frame = frame.sort_values([*keys, "ingested_utc"], kind="mergesort", na_position="first")
    aggregations = {c: "last" for c in ("jurisdiction", *_CARRIED)} | {"ingested_utc": "max"}
    merged = frame.groupby(keys, sort=True).agg(aggregations).reset_index()
    merged[list(_CARRIED)] = merged.groupby(list(tc.KEY), sort=False)[list(_CARRIED)].ffill()
    merged["available_utc"] = merged["published_utc"]
    merged = tc._typed(merged.loc[:, list(tc.COLUMNS)])
    for column in _STRINGS:
        values = merged[column].astype(object)
        merged[column] = values.where(values.notna(), None)
    sort_by = list(schemas.TABLES[tc.TABLE].sort_by)
    return merged.sort_values(sort_by, kind="mergesort").reset_index(drop=True)


def merge_into_store(rows: pd.DataFrame) -> int:
    """Merge `rows` into the store's track_condition table, keeping what is there; a publication
    already stored is not added twice. Returns the table's row count."""
    from horsetrack.core.store.build import _write_tables

    path = tables.table_path(SOURCE, tc.TABLE)
    parts = [rows]
    if path.exists():
        parts.insert(0, tables.read_table(SOURCE, tc.TABLE))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return 0
    combined = cumulate(pd.concat(parts, ignore_index=True))
    _write_tables({tc.TABLE: combined}, path.parent)
    return len(combined)


# ---------------------------------------------------------------- live fragments


def _unit_clock(text: str, today: date) -> tuple[date, datetime]:
    """'11月29日（日曜）7時00分' -> (its race date, clock + 30 min in UTC)."""
    m = _UNIT_CLOCK.fullmatch(_norm(text))
    if m is None:
        raise ValueError(f"live fragment: unreadable measurement clock {text!r}")
    month, day, weekday, hour, minute = m.groups()
    measured = date(today.year, int(month), int(day))
    if measured > today:
        measured = date(today.year - 1, int(month), int(day))
    race = measured + timedelta(days=1) if weekday == _WEEKDAYS[_FRIDAY] else measured
    return race, _at(measured, int(hour), int(minute)) + LAG


def _cell(node: Tag | None) -> float:
    return going._value(_norm(node.get_text(" ")) if node is not None else "")


def parse_live_fragments(cushion: bytes, moist: bytes, *, fetched_utc: datetime) -> pd.DataFrame:
    """The live cushion and moisture fragments (cp932 bytes) as the table's cumulative rows;
    ingested_utc = `fetched_utc`. ValueError for a naive `fetched_utc`, an unknown venue, an
    unreadable clock or a non-numeric value."""
    fetched = going._require_aware(fetched_utc, "fetched_utc")
    today = fetched.tz_convert(_tokyo()).date()
    events: list[dict] = []
    for section in soup(cushion).select("div[id^=rc]"):
        venue = _venue(str(section.get("title", "")))
        for unit in section.select(".unit"):
            race, t = _unit_clock(_norm(unit.select_one(".time").get_text(" ")), today)
            events.append(
                _event(venue, race, "turf", t, cushion=_cell(unit.select_one(".cushion")))
            )
    for section in soup(moist).select("div[id^=rc]"):
        venue = _venue(str(section.get("title", "")))
        for unit in section.select(".unit"):
            race, t = _unit_clock(_norm(unit.select_one(".time").get_text(" ")), today)
            for surface in ("turf", "dirt"):
                block = unit.select_one(f".{surface}")
                if block is None:
                    continue
                events.append(
                    _event(
                        venue,
                        race,
                        surface,
                        t,
                        moisture_goal=_cell(block.select_one(".mg")),
                        moisture_4c=_cell(block.select_one(".m4c")),
                    )  # fmt: skip
                )
    return _frame(events, fetched)


# ---------------------------------------------------------------- archive PDFs


def _title(lines: list[str]) -> tuple[int, str]:
    for line in lines:
        if m := _TITLE.search(line):
            return int(m.group(1)), _venue(m.group(2))
    raise ValueError("archive PDF: no title line naming the year and the venue")


def _clocked(day: date, token: str, fallback_hour: int) -> datetime:
    """A row's measurement clock 'HH:MM' + 30 min; a dash (no clock printed) counts from the
    owner's fixed time for a clock-less measurement."""
    if token in going._DASHES:
        return _at(day, fallback_hour)
    m = _CLOCK.fullmatch(token)
    if m is None:
        raise ValueError(f"archive PDF: unreadable measurement clock {token!r}")
    return _at(day, int(m.group(1)), int(m.group(2))) + LAG


def _row_events(lines: list[str], year: int, venue: str) -> list[dict]:
    """The 2025-onward layout: one line per measurement day."""
    parsed = []
    for line in lines:
        m = _ROW.fullmatch(line)
        if m is None:
            continue
        nth, month, day, _weekday, rest = m.groups()
        tokens = rest.split()
        if len(tokens) != 8:
            raise ValueError(f"archive PDF: {len(tokens)} values in a measurement row: {line!r}")
        parsed.append((nth is not None, int(month), int(day), tokens))
    if not parsed:
        raise ValueError("archive PDF: no measurement rows")
    january = any(month == 1 for _, month, _, _ in parsed)
    events: list[dict] = []
    pending: list[tuple[date, list[str]]] = []
    for race_day, month, day, tokens in parsed:
        measured = date(year - 1 if (month == 12 and january) else year, month, day)
        if not race_day:
            pending.append((measured, tokens))
            continue
        for pre_measured, pre_tokens in pending:
            events += _row_measurements(venue, measured, pre_measured, pre_tokens, FRIDAY_HOUR)
        pending = []
        events += _row_measurements(venue, measured, measured, tokens, RACE_DAY_HOUR)
    for pre_measured, pre_tokens in pending:  # no race day after it: the next day's, as live
        race = pre_measured + timedelta(days=1)
        events += _row_measurements(venue, race, pre_measured, pre_tokens, FRIDAY_HOUR)
    return events


def _row_measurements(
    venue: str, race: date, measured: date, tokens: list[str], fallback_hour: int
) -> list[dict]:
    rail_token, cushion_clock, cushion, moist_clock, *moist = tokens
    rail = rail_token if _RAIL_LETTER.fullmatch(rail_token) else None
    value = going._value(cushion)
    turf_goal, turf_4c, dirt_goal, dirt_4c = (going._value(v) for v in moist)
    t_moist = _clocked(measured, moist_clock, fallback_hour)
    events = [
        _event(venue, race, "turf", t_moist, rail=rail, moisture_goal=turf_goal,
               moisture_4c=turf_4c),
        _event(venue, race, "dirt", t_moist, moisture_goal=dirt_goal, moisture_4c=dirt_4c),
    ]  # fmt: skip
    if not (pd.isna(value) and cushion_clock in going._DASHES):
        t_cushion = _clocked(measured, cushion_clock, fallback_hour)
        events.append(_event(venue, race, "turf", t_cushion, rail=rail, cushion=value))
    return events


def _weekdays(tokens: list[str]) -> list[int] | None:
    """The weekday indices of a line of 'X曜日' tokens; None for any other line."""
    if not tokens:
        return None
    out = []
    for token in tokens:
        m = _WEEKDAY_TOKEN.fullmatch(token)
        if m is None or m.group(1) not in _WEEKDAYS:
            return None
        out.append(_WEEKDAYS.index(m.group(1)))
    return out


def _values(tokens: list[str], n: int, line: str) -> list[float]:
    if len(tokens) != n:
        raise ValueError(f"archive PDF: {len(tokens)} values for {n} columns: {line!r}")
    return [going._value(t) for t in tokens]


def _week_events(lines: list[str], venue: str) -> list[dict]:
    """The 2018-2024 layout: week blocks, a column per weekday from the block's first (Friday)
    date, no clock: an optional weekday line and its cushion values, then '場所' and the weekdays,
    then the four moisture lines (turf goal, turf 4-corner, dirt goal, dirt 4-corner)."""
    events: list[dict] = []
    start: date | None = None
    columns: list[int] = []
    cushion_next = False
    surface = "turf"
    for line in lines:
        tokens = line.split()
        if cushion_next:
            cushion_next = False
            for wd, v in zip(columns, _values(tokens, len(columns), line), strict=True):
                events.append(_week_event(venue, start, columns, wd, "turf", cushion=v))
            continue
        if m := _BLOCK_START.search(line):
            start, columns = date(int(m.group(1)), int(m.group(2)), int(m.group(3))), []
            continue
        place = bool(tokens) and tokens[0] == "場所"
        if (days := _weekdays(tokens[1:] if place else tokens)) is not None:
            if start is None:
                raise ValueError(f"archive PDF: a weekday line before its week's dates: {line!r}")
            columns, cushion_next = days, not place
            continue
        if "ゴール" in line or "コーナー" in line:
            if "ダート" in line:
                surface = "dirt"
            elif "芝" in line:
                surface = "turf"
        else:
            continue  # headings, labels, the title
        if start is None or not columns:
            raise ValueError(f"archive PDF: a moisture line before its week's columns: {line!r}")
        label = next(i for i, t in enumerate(tokens) if "ゴール" in t or "コーナー" in t)
        column = "moisture_goal" if "ゴール" in tokens[label] else "moisture_4c"
        for wd, v in zip(columns, _values(tokens[label + 1 :], len(columns), line), strict=True):
            events.append(_week_event(venue, start, columns, wd, surface, **{column: v}))
    if not events:
        raise ValueError("archive PDF: no week blocks")
    return events


def _column_day(start: date, weekday: int) -> date:
    return start + timedelta(days=(weekday - start.weekday()) % 7)


def _week_event(
    venue: str, start: date | None, columns: list[int], weekday: int, surface: str, **values: Any
) -> dict:
    """A week column's values: a race-day column on its own date from 10:00 Tokyo, the Friday
    column on the next column's date from 18:00 Tokyo on the Friday."""
    if start is None:
        raise ValueError("archive PDF: values before any week's dates")
    day = _column_day(start, weekday)
    if weekday != _FRIDAY:
        return _event(venue, day, surface, _at(day, RACE_DAY_HOUR), **values)
    later = sorted(d for d in (_column_day(start, wd) for wd in columns) if d > day)
    race = later[0] if later else day + timedelta(days=1)
    return _event(venue, race, surface, _at(day, FRIDAY_HOUR), **values)


def parse_archive_text(text: str, *, fetched_utc: datetime) -> pd.DataFrame:
    """pypdf's text of one archive PDF (either layout) as the table's cumulative rows; venue and
    year from the title, going None, rail on turf rows where printed; ingested_utc =
    `fetched_utc`. ValueError for a naive `fetched_utc`, a text without a title or measurements,
    an unknown venue and a non-numeric value."""
    fetched = going._require_aware(fetched_utc, "fetched_utc")
    lines = [line for line in (_norm(raw) for raw in text.splitlines()) if line]
    year, venue = _title(lines)
    if any(_ROW.fullmatch(line) for line in lines):
        events = _row_events(lines, year, venue)
    else:
        events = _week_events(lines, venue)
    return _frame(events, fetched)


def pdf_text(body: bytes) -> str:
    """The text pypdf extracts from a PDF, pages joined by a newline; ValueError for a body pypdf
    cannot read."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(body))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except PyPdfError as exc:
        raise ValueError(f"archive PDF: unreadable ({exc})") from exc


def parse_archive_pdf(body: bytes, *, fetched_utc: datetime) -> pd.DataFrame:
    """`parse_archive_text` on a PDF's bytes."""
    return parse_archive_text(pdf_text(body), fetched_utc=fetched_utc)


def archive_pdf_urls(body: bytes) -> list[str]:
    """An archive year page's PDF links (cp932 bytes), absolute, in page order, once each."""
    base = _host() + ARCHIVE_PATH
    urls: list[str] = []
    for link in soup(body).select("a[href]"):
        url = urljoin(base, str(link["href"]).strip())
        path = urlsplit(url).path
        if path.startswith(ARCHIVE_PATH) and path.lower().endswith(".pdf") and url not in urls:
            urls.append(url)
    return urls


# ---------------------------------------------------------------- fetching


@dataclass
class BackfillReport:
    first_published: date | None
    failed: list[str] = field(default_factory=list)
    pdfs: int = 0
    rows: int = 0
    path: Path | None = None


@dataclass
class LiveReport:
    rows: int = 0
    venues: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def _fetched(page: RawPage) -> datetime:
    return page.fetched_utc or datetime.now(timezone.utc)


def _year_url(year: int, current: int) -> str:
    return _host() + ARCHIVE_PATH + ("" if year == current else f"{year}.html")


def _pdf_task(url: str, year: int) -> FetchTask:
    key = urlsplit(url).path.removeprefix(ARCHIVE_PATH).removesuffix(".pdf").replace("/", "_")
    return FetchTask(SOURCE, PDF_PAGE_TYPE, key, url, year, mutable=False)


def backfill(
    *, fetcher: Any, today: date, pdf_text: Callable[[bytes], str] = pdf_text
) -> BackfillReport:
    """Every archive year page from FIRST_YEAR to `today`'s year (the current one at the archive
    folder, mutable, as is the year before's), every PDF they list (immutable: served from the
    cache once fetched), each meeting's rows merged into track_condition as it is parsed. A PDF
    or year page that fails to fetch (FetchError) or a PDF that fails to parse (ValueError) is
    listed in `failed` and the run goes on; an open circuit (CircuitOpen) stops it. Writes the
    report, with `first_published` (the Tokyo date of the earliest publication parsed), to
    `paths.reports_dir() / REPORT_NAME`."""
    report = BackfillReport(first_published=None)
    earliest: pd.Timestamp | None = None
    for year in range(FIRST_YEAR, today.year + 1):
        url = _year_url(year, today.year)
        task = FetchTask(SOURCE, ARCHIVE_PAGE_TYPE, str(year), url, year,
                         mutable=year >= today.year - 1)  # fmt: skip
        try:
            listing = fetcher.fetch(task)
        except FetchError:
            report.failed.append(url)
            continue
        for pdf_url in archive_pdf_urls(listing.body):
            try:
                page = fetcher.fetch(_pdf_task(pdf_url, year))
                rows = parse_archive_text(pdf_text(page.body), fetched_utc=_fetched(page))
            except (FetchError, ValueError):
                report.failed.append(pdf_url)
                continue
            report.pdfs += 1
            if rows.empty:
                continue
            first = rows["published_utc"].min()
            earliest = first if earliest is None else min(earliest, first)
            report.rows = merge_into_store(rows)
    if earliest is not None:
        report.first_published = earliest.tz_convert(_tokyo()).date()
    report.path = _write_report(report)
    return report


def _write_report(report: BackfillReport) -> Path:
    from horsetrack.core.paths import reports_dir

    path = reports_dir() / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "first_published": None
        if report.first_published is None
        else report.first_published.isoformat(),
        "failed": report.failed,
        "pdfs": report.pdfs,
        "rows": report.rows,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def fetch_live(*, fetcher: Any) -> LiveReport:
    """The venue tabs (/keiba/baba/ and the tabs it links) and both fragments, every task
    mutable; the going label and rail from each tab (published at its 現在 clock), the values
    from the fragments, merged into track_condition. A tab that names no meeting is listed in
    `failed`."""
    report = LiveReport()
    year = datetime.now(_tokyo()).year
    parts: list[pd.DataFrame] = []
    first = fetcher.fetch(going_fetch.menu_task(going_fetch.FIRST_SLOT, year))
    pages = [first]
    try:
        tabs = going_fetch.parse_menu(first)["_meta"][0]["tabs"]
    except ValueError:
        tabs = []
    pages += [
        fetcher.fetch(going_fetch.menu_task(slot, year))
        for slot in tabs
        if slot != going_fetch.FIRST_SLOT
    ]
    for page in pages:
        try:
            html = page.body.decode("cp932", errors="replace")
            parts.append(tc.parse_baba_page(html, fetched_utc=_fetched(page)))
        except ValueError:
            report.failed.append(page.url)
    host = _host()
    cushion = fetcher.fetch(
        FetchTask(SOURCE, FRAGMENT_PAGE_TYPE, "cushion", host + CUSHION_PATH, year, mutable=True)
    )
    moist = fetcher.fetch(
        FetchTask(SOURCE, FRAGMENT_PAGE_TYPE, "moist", host + MOIST_PATH, year, mutable=True)
    )
    parts.append(parse_live_fragments(cushion.body, moist.body, fetched_utc=_fetched(moist)))
    rows = pd.concat([p for p in parts if not p.empty] or [parts[-1]], ignore_index=True)
    report.venues = sorted(set(rows["venue"]))
    report.rows = merge_into_store(rows) if not rows.empty else 0
    return report


# ---------------------------------------------------------------- CLI


def _fetcher():
    from horsetrack.core.ingest.cli import _fetcher_http, source_config
    from horsetrack.core.ingest.fetcher import Fetcher

    return Fetcher(SOURCE, http=_fetcher_http(source_config(SOURCE)["http"]))


def going_backfill_command() -> None:
    """Backfill the JRA going measurements (cushion value, moisture) from the archive PDFs since
    2018 into track_condition, through core.ingest (cache-first: a PDF fetched once is not
    fetched again); writes reports/jra-going-backfill.json."""
    import typer

    fetcher = _fetcher()
    try:
        report = backfill(fetcher=fetcher, today=datetime.now(_tokyo()).date())
    finally:
        fetcher.close()
    typer.echo(f"going backfill: {report.pdfs} PDFs, table {report.rows} rows, first published"
               f" {report.first_published}, failed {len(report.failed)}")  # fmt: skip
    for url in report.failed:
        typer.echo(f"  failed {url}")
    typer.echo(f"report {report.path}")


def going_live_command() -> None:
    """Fetch the JRA going now on the site (venue tabs, cushion and moisture fragments) into
    track_condition, through core.ingest."""
    import typer

    fetcher = _fetcher()
    try:
        report = fetch_live(fetcher=fetcher)
    finally:
        fetcher.close()
    typer.echo(f"going live: venues {', '.join(report.venues) or '-'}, table {report.rows} rows,"
               f" failed {len(report.failed)}")  # fmt: skip
