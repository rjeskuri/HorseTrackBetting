"""The race-day live weather poll (#1280; docs/specs/weather.md, The live poll):
`horsetrack japan weather live`.

`poll(stations, now_utc=, store=)` asks bosai's `latest_time.txt` through `core.ingest`'s Fetcher
(config/jma.yaml's `http` politeness and circuit breaker), then, for each station whose last good
poll saw an older latest time, every 3-hour block from that one to the latest's (only the latest's
on a station's first poll), so no observation is lost when the latest time crosses into the next
block. Blocks are requested afresh (never served from the cache) and each payload is kept as
received under `raw/jma/bosai/<YYYY>/` in the data dir. A station whose block fails (an HTTP error,
a body that is not a block) is a failure: listed in the report, recorded in the store, polled again
next time; the other stations are still polled. A 403 or 429 opens the circuit and fails the
stations not yet polled.

The store is a directory the module owns: `values.jsonl` (one line per station, interval and field
each time its value or quality is first seen or changes, with the poll's `now_utc` as `seen_utc`),
`polls.jsonl` (one line per poll, failures included) and `state.json` (each station's latest time
of its last good poll).

`read_live(store)` is one row per station x interval: `etrn.COLUMNS`, `source` "bosai",
`first_seen_utc` (the first poll that saw the observation; a later poll never moves it),
`available_utc` = interval_end_utc + `ten_minute_lag_min` (the history's rule) and per value
`<field>_seen_utc`. Each value is the first one seen for its field (a null first, then a value: the
value, seen when it came); a later change is kept in `values.jsonl` but never replaces it, so
`as_of(rows, d)` returns only what had arrived by d: the rows with `first_seen_utc <= d` and
`available_utc <= d`, with any value first seen after d blanked ("unseen").

`lag_log`, `lag_summary`, `compare_with_etrn`, `poll_plan` and `launch_agent` are documented on
their functions.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import plistlib
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.ingest.fetcher import CircuitOpen, Fetcher, FetchError
from horsetrack.core.ingest.types import FetchTask
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.jma import bosai, etrn
from horsetrack.countries.japan.jma.stations import station_meta, venue_stations
from horsetrack.countries.japan.jma.weather_10min import ten_minute_lag

COUNTRY, CONFIG, HTTP_KEY = "japan", "jma", "http"
SOURCE, PAGE_TYPE, STORE_SOURCE = "jma", "bosai", "jra"
SOURCE_NAME = "bosai"
FIELDS = bosai.LIVE_VALUES
UNSEEN = "unseen"
MAX_BLOCKS = 8  # one day of blocks: a station silent for longer restarts from the latest's
DAY_START = time(6, 0)  # the race-day window opens at 06:00 JST
LABEL = "horsetrack.japan.weather-live"
START_INTERVAL_S = 600
VALUES_FILE, POLLS_FILE, STATE_FILE, LOCK_FILE = (
    "values.jsonl", "polls.jsonl", "state.json", "poll.lock"
)  # fmt: skip
LAG_COLUMNS = (
    "station_id", "field", "interval_end_utc", "first_seen_utc", "lag_min", "error", "catch_up"
)  # fmt: skip
# A poll brackets an arrival only when the station's previous good poll is at most two 10-minute
# polls before it; otherwise (a first poll, the overnight pause, a failure gap) only the intervals
# ending at or after its previous 10-minute slot count as arrivals, older ones are catch-up.
WATCHED_GAP = timedelta(minutes=20)
SLOT = timedelta(minutes=10)
SUMMARY_COLUMNS = ("station_id", "field", "n", "median_min", "p95_min", "max_min", "failures")
COMPARE_COLUMNS = ("station_id", "interval_end_utc", "field", "live", "etrn")


def default_store() -> Path:
    return paths.processed_dir(STORE_SOURCE) / "weather_live"


def _iso(at: datetime) -> str:
    return pd.Timestamp(at).tz_convert("UTC").isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    if not lines:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(lines)
        fh.flush()
        os.fsync(fh.fileno())


def _write_json(path: Path, document: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------------- the poll


@dataclass
class PollReport:
    now_utc: datetime
    latest_utc: datetime | None = None
    polled: list[str] = field(default_factory=list)  # stations whose blocks were read
    unchanged: list[str] = field(default_factory=list)  # latest time not moved: nothing asked
    failures: list[tuple[str, str]] = field(default_factory=list)
    new_values: int = 0


def _equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b


def _events(frame: pd.DataFrame, known: dict[tuple, tuple], seen: str) -> list[dict[str, Any]]:
    """The value events of a parsed block that the store has not seen as they are: new keys and
    changed values or qualities. `known` (key -> (value, quality)) is updated in place."""
    out = []
    for row in frame.itertuples(index=False):
        end = _iso(row.interval_end_utc)
        for column in FIELDS:
            value = getattr(row, column)
            value = None if value is None or math.isnan(value) else float(value)
            quality = getattr(row, f"{column}_q")
            key = (row.station_id, end, column)
            before = known.get(key)
            if before is not None and _equal(before[0], value) and before[1] == quality:
                continue
            known[key] = (value, quality)
            out.append({"station_id": row.station_id, "interval_end_utc": end, "field": column,
                        "value": value, "quality": quality, "seen_utc": seen})  # fmt: skip
    return out


def _block_task(station: str, amdno: str, day: date, hour: int, now: datetime) -> FetchTask:
    stamp = pd.Timestamp(now).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")
    key = f"{station}_{day:%Y%m%d}_{hour:02d}_{stamp}"
    return FetchTask(SOURCE, PAGE_TYPE, key, bosai.block_url(amdno, day, hour), day.year)


def _blocks(previous: datetime | None, latest: datetime) -> list[tuple[date, int]]:
    if previous is None:
        return [bosai.block_of(latest)]
    return bosai.blocks_between(previous, latest)[-MAX_BLOCKS:]


def poll(stations: Sequence[str], *, now_utc: datetime, store: Path) -> PollReport:
    """One poll of `stations` (block_no ids); see the module docstring."""
    store = paths.outside_repo(Path(store), what="the live weather store")
    store.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp(now_utc).tz_convert("UTC").to_pydatetime()
    seen = _iso(now)
    report = PollReport(now_utc=now)
    state_path = store / STATE_FILE
    state: dict[str, str] = json.loads(state_path.read_text("utf-8")) if state_path.exists() else {}
    known = {
        (e["station_id"], e["interval_end_utc"], e["field"]): (e["value"], e["quality"])
        for e in _read_jsonl(store / VALUES_FILE)
    }
    events: list[dict[str, Any]] = []
    stations = list(dict.fromkeys(stations))
    fetcher = Fetcher(SOURCE, http=load_country_yaml(COUNTRY, CONFIG)[HTTP_KEY])
    try:
        try:
            task = FetchTask(SOURCE, "bosai_latest", "latest_time", bosai.LATEST_URL, now.year)
            latest = bosai.parse_latest_time(fetcher.request(task).text)
        except (FetchError, CircuitOpen, ValueError) as exc:
            report.failures = [(s, f"latest_time: {_reason(exc)}") for s in stations]
            latest = None
        report.latest_utc = latest
        for i, station in enumerate(stations if latest is not None else ()):
            previous = datetime.fromisoformat(state[station]) if station in state else None
            if previous is not None and latest <= previous:
                report.unchanged.append(station)
                continue
            try:
                amdno = station_meta(station).amdno
                for day, hour in _blocks(previous, latest):
                    task = _block_task(station, amdno, day, hour, now)
                    page = fetcher.fetch(task, force=True)
                    try:
                        frame = bosai.parse_block(page.body, station_id=station)
                    except ValueError:
                        fetcher.quarantine(task)
                        raise
                    events.extend(_events(frame, known, seen))
            except CircuitOpen as exc:
                report.failures.extend((s, _reason(exc)) for s in stations[i:])
                break
            except (FetchError, ValueError, KeyError) as exc:
                report.failures.append((station, _reason(exc)))
                continue
            state[station] = _iso(latest)
            report.polled.append(station)
    finally:
        fetcher.close()
    report.new_values = len(events)
    _append_jsonl(store / VALUES_FILE, events)
    _write_json(state_path, state)
    _append_jsonl(
        store / POLLS_FILE,
        [{"now_utc": seen, "latest_utc": None if report.latest_utc is None else
          _iso(report.latest_utc), "stations": stations, "polled": report.polled,
          "unchanged": report.unchanged, "failures": [list(f) for f in report.failures]}],
    )  # fmt: skip
    return report


def _reason(exc: Exception) -> str:
    return " ".join(str(exc).split())[:300] or type(exc).__name__


# ------------------------------------------------------------------------- reading the store


def _arrived(value: Any, quality: str) -> bool:
    """Whether an event carries the field's value: a number, or calm (its direction is none)."""
    return not pd.isna(value) or quality == bosai.CALM


def _chosen(store: Path) -> pd.DataFrame:
    """Per station, interval and field: the first event that carried a value (else the first
    event), with the interval's first sighting over all its fields."""
    events = pd.DataFrame(_read_jsonl(Path(store) / VALUES_FILE))
    if events.empty:
        return events
    events["arrived"] = [
        _arrived(v, q) for v, q in zip(events["value"], events["quality"], strict=True)
    ]
    events["order"] = np.arange(len(events))
    key = ["station_id", "interval_end_utc", "field"]
    events = events.sort_values(["arrived", "order"], ascending=[False, True], kind="stable")
    chosen = events.drop_duplicates(key, keep="first").copy()
    first = events.groupby(["station_id", "interval_end_utc"])["seen_utc"].min()
    chosen["row_seen_utc"] = [
        first[(s, e)] for s, e in zip(chosen["station_id"], chosen["interval_end_utc"], strict=True)
    ]
    return chosen


def _empty_live() -> pd.DataFrame:
    columns = [*etrn.COLUMNS, "source", "first_seen_utc", "available_utc",
               *(f"{c}_seen_utc" for c in FIELDS)]  # fmt: skip
    return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})


def read_live(store: Path) -> pd.DataFrame:
    """The store's rows, one per station x interval, sorted by station and interval end; see the
    module docstring."""
    chosen = _chosen(store)
    if chosen.empty:
        return _empty_live()
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for e in chosen.itertuples(index=False):
        row = rows.setdefault(
            (e.station_id, e.interval_end_utc),
            {"station_id": e.station_id, "interval_end_utc": e.interval_end_utc,
             "first_seen_utc": e.row_seen_utc},
        )  # fmt: skip
        row[e.field] = math.nan if pd.isna(e.value) else float(e.value)
        row[f"{e.field}_q"] = e.quality
        row[f"{e.field}_seen_utc"] = e.seen_utc
    frame = pd.DataFrame(list(rows.values()))
    for column in etrn.VALUES:
        if column not in frame:
            frame[column] = math.nan
        frame[column] = frame[column].astype("float64")
        q = f"{column}_q"
        frame[q] = frame[q].fillna(bosai.ABSENT) if q in frame else bosai.ABSENT
    for column in ("interval_end_utc", "first_seen_utc", *(f"{c}_seen_utc" for c in FIELDS)):
        if column not in frame:
            frame[column] = pd.NaT
        frame[column] = pd.to_datetime(frame[column], utc=True, format="ISO8601")
    frame["source"] = SOURCE_NAME
    frame["available_utc"] = frame["interval_end_utc"] + ten_minute_lag()
    frame = frame.sort_values(["station_id", "interval_end_utc"], kind="stable")
    columns = [*etrn.COLUMNS, "source", "first_seen_utc", "available_utc",
               *(f"{c}_seen_utc" for c in FIELDS)]  # fmt: skip
    return frame[columns].reset_index(drop=True)


def as_of(rows: pd.DataFrame, d: datetime) -> pd.DataFrame:
    """The rows that count at the decision time `d`: arrived (`first_seen_utc <= d`) and available
    (`available_utc <= d`), both inclusive; a value whose `<field>_seen_utc` is after d (it came
    in a later poll than its row) is blanked with the quality "unseen"."""
    at = pd.Timestamp(d)
    at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
    keep = (rows["first_seen_utc"] <= at) & (rows["available_utc"] <= at)
    out = rows[keep].copy()
    for column in FIELDS:
        seen = f"{column}_seen_utc"
        if seen not in out or column not in out:
            continue
        later = out[seen] > at
        if later.any():
            out.loc[later, column] = math.nan
            if f"{column}_q" in out:
                out.loc[later, f"{column}_q"] = UNSEEN
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------- the lag log


def _good_polls(store: Path) -> dict[str, list[pd.Timestamp]]:
    """Per station the times of its successful polls, sorted: those that read its blocks
    (`polled`) and those that found latest_time.txt not moved (`unchanged`), which watched it
    too. A failed poll leaves a gap."""
    out: dict[str, list[pd.Timestamp]] = {}
    for p in _read_jsonl(Path(store) / POLLS_FILE):
        at = pd.Timestamp(p["now_utc"]).tz_convert("UTC")
        for station in (*(p.get("polled") or ()), *(p.get("unchanged") or ())):
            out.setdefault(station, []).append(at)
    return {s: sorted(v) for s, v in out.items()}


def _catch_up(end: pd.Timestamp, seen: pd.Timestamp, good: list[pd.Timestamp]) -> bool:
    """Whether the poll at `seen`, the first to see the interval ending at `end`, pulled it from the
    past instead of watching it arrive (see WATCHED_GAP)."""
    before = [t for t in good if t < seen]
    if before and seen - before[-1] <= WATCHED_GAP:
        return False
    return end < seen.floor(SLOT) - SLOT


def lag_log(store: Path) -> pd.DataFrame:
    """Per station, field and interval the first poll that saw the field with a value and its lag
    (first_seen minus the interval end, minutes; error null), `catch_up` true when the row's first
    sighting did not watch it arrive (see WATCHED_GAP); then one row per station failure (that
    poll's time as first_seen_utc, the reason as error)."""
    chosen = _chosen(store)
    good = _good_polls(store)
    records: list[dict[str, Any]] = []
    if not chosen.empty:
        arrived = chosen[chosen["arrived"]]
        for e in arrived.itertuples(index=False):
            end = pd.Timestamp(e.interval_end_utc).tz_convert("UTC")
            first = pd.Timestamp(e.seen_utc).tz_convert("UTC")
            row_seen = pd.Timestamp(e.row_seen_utc).tz_convert("UTC")
            lag = (first - end).total_seconds() / 60
            catch_up = _catch_up(end, row_seen, good.get(e.station_id, []))
            records.append({"station_id": e.station_id, "field": e.field,
                            "interval_end_utc": end, "first_seen_utc": first,
                            "lag_min": lag, "error": None, "catch_up": catch_up})  # fmt: skip
    for p in _read_jsonl(Path(store) / POLLS_FILE):
        for station, reason in p.get("failures") or ():
            records.append({"station_id": station, "field": None, "interval_end_utc": pd.NaT,
                            "first_seen_utc": pd.Timestamp(p["now_utc"]).tz_convert("UTC"),
                            "lag_min": math.nan, "error": reason,
                            "catch_up": False})  # fmt: skip
    frame = pd.DataFrame(records, columns=list(LAG_COLUMNS))
    frame["lag_min"] = frame["lag_min"].astype("float64")
    frame["catch_up"] = frame["catch_up"].astype(bool)
    for column in ("interval_end_utc", "first_seen_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def lag_summary(log: pd.DataFrame) -> pd.DataFrame:
    """Per station and field over the lag rows not flagged catch-up: n, the median, p95 (linear
    interpolation) and max lag in minutes, and the station's failure rows; a station that only
    failed gets one row with no field and n 0."""
    failed = log[log["error"].notna()]
    failures = failed.groupby("station_id").size().to_dict()
    lags = log[log["error"].isna()]
    if "catch_up" in lags:
        lags = lags[~lags["catch_up"].fillna(False).astype(bool)]
    records = []
    for (station, fld), group in lags.groupby(["station_id", "field"], sort=True):
        values = group["lag_min"].astype("float64").dropna().to_numpy()
        records.append({"station_id": station, "field": fld, "n": len(values),
                        "median_min": float(np.median(values)) if len(values) else math.nan,
                        "p95_min": float(np.percentile(values, 95)) if len(values) else math.nan,
                        "max_min": float(values.max()) if len(values) else math.nan,
                        "failures": int(failures.get(station, 0))})  # fmt: skip
    with_lags = set(lags["station_id"])
    for station in sorted(set(failures) - with_lags):
        records.append({"station_id": station, "field": None, "n": 0, "median_min": math.nan,
                        "p95_min": math.nan, "max_min": math.nan,
                        "failures": int(failures[station])})  # fmt: skip
    return pd.DataFrame(records, columns=list(SUMMARY_COLUMNS))


def compare_with_etrn(live_rows: pd.DataFrame, etrn_rows: pd.DataFrame) -> pd.DataFrame:
    """One row per value that differs between live and etrn on an interval both have (NaN on both
    sides is equal, NaN on one side differs), over the fields live carries."""
    key = ["station_id", "interval_end_utc"]
    both = live_rows[[*key, *FIELDS]].merge(
        etrn_rows[[*key, *FIELDS]], on=key, how="inner", suffixes=("_live", "_etrn")
    )
    records = []
    for row in both.to_dict("records"):
        for column in FIELDS:
            a, b = float(row[f"{column}_live"]), float(row[f"{column}_etrn"])
            if (math.isnan(a) and math.isnan(b)) or a == b:
                continue
            records.append({"station_id": row["station_id"],
                            "interval_end_utc": row["interval_end_utc"], "field": column,
                            "live": a, "etrn": b})  # fmt: skip
    return pd.DataFrame(records, columns=list(COMPARE_COLUMNS))


# ------------------------------------------------------------------------- the schedule


def _as_date(value: Any) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    return value.date() if isinstance(value, datetime) else value


def poll_plan(now_utc: datetime, meetings: Mapping[tuple[Any, str], datetime]) -> tuple[str, ...]:
    """The stations to poll at `now_utc`: each venue station of the meetings on now's JST date whose
    window, 06:00 JST to the meeting's last post (both inclusive), holds now; each once, in meeting
    order. The calendar decides, whatever the weekday."""
    now = pd.Timestamp(now_utc).tz_convert("UTC").to_pydatetime()
    today = now.astimezone(etrn.JST).date()
    opens = datetime.combine(today, DAY_START, tzinfo=etrn.JST)
    out: dict[str, None] = {}
    for (race_date, venue), last_post in sorted(meetings.items(), key=lambda kv: kv[0][1]):
        if _as_date(race_date) != today or not opens <= now <= last_post:
            continue
        for station in venue_stations(venue):
            out.setdefault(station, None)
    return tuple(out)


def todays_meetings(now_utc: datetime) -> dict[tuple[date, str], datetime]:
    """(today JST, venue) -> last post (aware UTC) for each meeting the race-day logger has
    written a post-time sidecar for (`odds_snapshots/jra/<date>/<VENUE>.races.json`, the logger's
    day-before read of the cards); empty on a day without one."""
    today = now_utc.astimezone(etrn.JST).date()
    day_dir = paths.odds_snapshot_path("jra", today.isoformat(), "_").parent
    out = {}
    for sidecar in sorted(day_dir.glob("*.races.json")):
        venue = sidecar.name.removesuffix(".races.json")
        posts = odds_log.read_post_times(sidecar)
        if posts:
            out[(today, venue)] = max(posts.values())
    return out


def launch_agent() -> dict[str, Any]:
    """The LaunchAgent: `horsetrack japan weather live --unattended` every 600 s, not kept alive,
    logs under logs_dir('japan'); the repo's .env gives the data dir, nothing secret in the
    plist."""
    logs = paths.logs_dir(COUNTRY)
    horsetrack = Path(sys.executable).parent / "horsetrack"
    return {
        "Label": LABEL,
        "ProgramArguments": [str(horsetrack), "japan", "weather", "live", "--unattended"],
        "StartInterval": START_INTERVAL_S,
        "RunAtLoad": True,
        "KeepAlive": False,
        "WorkingDirectory": str(env.repo_root()),
        "StandardOutPath": str(logs / "weather-live.out.log"),
        "StandardErrorPath": str(logs / "weather-live.err.log"),
    }


# ------------------------------------------------------------------------- the command


def live_command(
    station: Annotated[
        list[str] | None,
        typer.Option("--station", help="Poll these station ids now (default: today's plan)."),
    ] = None,
    unattended: bool = typer.Option(
        False, "--unattended", help="launchd's run: the plan only; exit quietly with no meeting."
    ),
    print_launchd: bool = typer.Option(
        False, "--print-launchd", help="Print the LaunchAgent plist; change nothing."
    ),
    install_launchd: bool = typer.Option(
        False,
        "--install-launchd",
        help="Write the plist to ~/Library/LaunchAgents and load it (on the Mac).",
    ),
) -> None:
    """#1280: poll JMA's live 10-minute feed for today's venue stations into the live store."""
    if print_launchd:
        typer.echo(plistlib.dumps(launch_agent()).decode("utf-8"), nl=False)
        return
    if install_launchd:
        from horsetrack.countries.japan.logger import launchd

        code = launchd.install_agent(launch_agent())
        if code:
            raise typer.Exit(code)
        return
    try:
        now = datetime.now(timezone.utc)
        stations = list(station) if station and not unattended else []
        if not stations:
            stations = list(poll_plan(now, todays_meetings(now)))
        if not stations:
            if not unattended:
                typer.echo("no meeting in its 06:00-to-last-post window: nothing to poll")
            return
        store = default_store()
        store.mkdir(parents=True, exist_ok=True)
        with open(store / LOCK_FILE, "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                typer.echo("another live poll holds the lock: nothing sent")
                return
            report = poll(stations, now_utc=now, store=store)
    except (ValueError, KeyError, OSError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {_reason(exc)}", err=True)
        raise typer.Exit(1) from exc
    latest = "-" if report.latest_utc is None else _iso(report.latest_utc)
    typer.echo(
        f"{_iso(now)} latest={latest} polled={','.join(report.polled) or '-'} "
        f"unchanged={','.join(report.unchanged) or '-'} new_values={report.new_values}"
    )
    for failed, reason in report.failures:
        typer.echo(f"FAILED {failed}: {reason}", err=True)
    if report.failures:
        raise typer.Exit(2)
