"""The forward Team-Nave capture (#1132; docs/specs/teamnave.md, Forward capture).

`fetch_new` is `horsetrack japan teamnave fetch --days new`: the races of `fetch.race_list` (today
too once its last post is EVENING_AFTER past) whose race day is not yet in `teamnave_odds`, holdout
days included, every pulled kind, through `fetch.run` and so under its lock (a second Team-Nave
fetch refuses, nothing sent). A day pulled before it settles (SETTLE_AT JST the next day: the
LAST-ODDS board can come late) is noted in `raw/teamnave/_early.json`; the first run after it
settles requests every race and kind of that day again (`fetch.run(refresh=True)`), and the day
leaves the note once that run goes through and fails nothing but ret NOT_HELD refusals.

A ret NOT_HELD reply (Team-Nave does not hold the race: a meeting cancelled after its card) to a
race that is over is permanent: it never stops a run (`fetch.run(refusals_final=True)`), and a
race x kind refused so REFUSALS times (`refused_for_good`) is not asked for again. Any other
failure (HTTP 5xx, a timeout, ret -205) is asked for again by the next run, #1129's stops kept.

`install` writes and loads the LaunchAgent that runs `fetch --days new` and then `build`, daily at
EVENING (about 30 minutes after the last race) and at SETTLE_AT, JST, in the Mac's local zone.
Seam, looked up at call time: `launchctl(args) -> int` runs /bin/launchctl with `args`;
`plist_path()` reads $HOME at call time.
"""

from __future__ import annotations

import json
import os
import plistlib
import pwd
import shlex
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from horsetrack.core import env, paths
from horsetrack.countries.japan.teamnave import cache, fetch, tables

LABEL = "horsetrack.japan.teamnave-fetch"
EVENING = dtime(17, 15)  # JST: the last JRA post is about 16:45 at the latest
EVENING_AFTER = timedelta(minutes=30)  # today is listed once its last post is this far past
SETTLE_AT = dtime(9, 0)  # JST, the day after the race day
EARLY = "_early.json"  # under raw/teamnave: days pulled before they settled
REFUSALS = 2  # ret NOT_HELD replies on a race that is over after which it is not asked again


# ------------------------------------------------------------------ the days


def table_days() -> set[date]:
    """The race days in `teamnave_odds`, every kind: from each row group's race_date statistics
    (a row group is one race day), so no row is read; a row group without them, its column."""
    out: set[date] = set()
    root = tables.table_dir()
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*.parquet")):
        with pq.ParquetFile(path) as handle:
            column = handle.schema_arrow.get_field_index("race_date")
            for group in range(handle.metadata.num_row_groups):
                stats = handle.metadata.row_group(group).column(column).statistics
                if stats is not None and stats.has_min_max and stats.min == stats.max:
                    out.add(stats.min)
                else:
                    days = handle.read_row_group(group, columns=["race_date"])["race_date"]
                    out.update(day for day in days.to_pylist() if day is not None)
    return out


def settles(day: date) -> datetime:
    """When a race day's replies count as settled: SETTLE_AT JST the next day, in UTC."""
    return datetime.combine(day + timedelta(days=1), SETTLE_AT, fetch.TOKYO).astimezone(
        timezone.utc
    )


def _early_path() -> Path:
    return paths.raw_dir(fetch.SOURCE) / EARLY


def early_days() -> set[date]:
    """The days noted as pulled before they settled."""
    path = _early_path()
    if not path.is_file():
        return set()
    return {date.fromisoformat(day) for day in json.loads(path.read_text(encoding="utf-8"))}


def _save_early(days: set[date]) -> None:
    path = _early_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(sorted(d.isoformat() for d in days)) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def refused_for_good(races: pd.DataFrame) -> set[tuple[str, str]]:
    """The (race_id, kind) of `races` that this package's failure record shows refused with ret
    NOT_HELD at least REFUSALS times once the race was over: recorded EVENING_AFTER or more after
    its post (a post that does not read: on a later JST day than the race day). The bridge's
    error record is not read."""
    path = paths.raw_dir(fetch.SOURCE) / cache.FAILURES
    if races.empty or not path.is_file():
        return set()
    over: dict[tuple[str, str, str], tuple[str, datetime]] = {}
    for race_id, post in zip(races["race_id"], races["post_time_local"], strict=True):
        item = cache.race(str(race_id))
        at = fetch.post_utc(item.day, post)
        next_day = datetime.combine(item.day + timedelta(days=1), dtime(0), fetch.TOKYO)
        after = at + EVENING_AFTER if at is not None else next_day
        over[(item.opdt, item.rcs, item.rno)] = (item.race_id, after)
    counts: Counter[tuple[str, str]] = Counter()
    for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            line = json.loads(text)
            found = over.get((line["opdt"], line["rcs"], line["rno"]))
            at = datetime.fromisoformat(line["utc"])
        except (ValueError, TypeError, KeyError):
            continue
        if found is None or line.get("ret") != fetch.NOT_HELD or at.tzinfo is None:
            continue
        if at >= found[1]:
            counts[(found[0], str(line.get("kind")))] += 1
    return {key for key, n in counts.items() if n >= REFUSALS}


def fetch_new(
    start: date = fetch.FIRST_DAY,
    end: date | None = None,
    *,
    kinds: Iterable[str] | None = None,
    credentials: Callable[[], tuple[str, str]],
    echo: Callable[[str], None] | None = None,
) -> list[fetch.RunReport]:
    """`fetch --days new` (see the module docstring): the reports of its `fetch.run` calls, the
    new days' first. Stop (from `fetch.run`) when another Team-Nave fetch holds the lock."""
    now = fetch.utc_now()
    races = fetch.race_list(start, end, now=lambda: now, today_after=EVENING_AFTER)
    have = table_days()
    new = races[~races["race_date"].isin(list(have))]
    early = early_days()
    early |= {day for day in set(new["race_date"]) if now < settles(day)}
    due = {day for day in early if settles(day) <= now}
    again = races[races["race_date"].isin(list(due))]
    given_up = refused_for_good(pd.concat([new, again]))
    reports = [fetch.run(new, kinds=kinds, credentials=credentials, echo=echo, skip=given_up,
                         refusals_final=True)]  # fmt: skip
    if due and reports[0].stopped is None:
        report = fetch.run(again, kinds=kinds, credentials=credentials, echo=echo, refresh=True,
                           skip=given_up, refusals_final=True)  # fmt: skip
        reports.append(report)
        if report.stopped is None and report.failed == report.refused:
            early -= due
    if early or _early_path().is_file():
        _save_early(early)
    return reports


# ------------------------------------------------------------------ the LaunchAgent


def launchctl(args: list[str]) -> int:
    """Run /bin/launchctl with `args` (the arguments only); its exit code."""
    return subprocess.run(["/bin/launchctl", *args], check=False).returncode


def plist_path() -> Path:
    """The plist under $HOME/Library/LaunchAgents (HOME unset: the password database's home)."""
    home = os.environ.get("HOME") or pwd.getpwuid(os.getuid()).pw_dir
    return Path(home) / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def job() -> dict[str, Any]:
    """The LaunchAgent's plist: `fetch --days new`, then `build` when the fetch exits 0, daily at
    EVENING and SETTLE_AT JST, converted to the Mac's local zone now."""
    horsetrack = str(Path(sys.executable).parent / "horsetrack")
    pull = shlex.join([horsetrack, "japan", "teamnave", "fetch", "--days", "new"])
    build = shlex.join([horsetrack, "japan", "teamnave", "build"])
    local = datetime.now().astimezone().tzinfo
    today = datetime.now(timezone.utc).astimezone(fetch.TOKYO).date()
    intervals = []
    for at in (SETTLE_AT, EVENING):
        moment = datetime.combine(today, at, fetch.TOKYO).astimezone(local)
        intervals.append({"Hour": moment.hour, "Minute": moment.minute})
    logs = paths.logs_dir("japan")
    return {
        "Label": LABEL,
        "ProgramArguments": ["/bin/sh", "-c", f"{pull} && {build}"],
        "StartCalendarInterval": intervals,
        "RunAtLoad": False,
        "WorkingDirectory": str(env.repo_root()),
        "StandardOutPath": str(logs / "teamnave-fetch.out.log"),
        "StandardErrorPath": str(logs / "teamnave-fetch.err.log"),
    }


def install() -> Path:
    """Write the plist and load it (a loaded job is booted out first, so a re-install takes the
    new plist); RuntimeError when `launchctl bootstrap` fails."""
    domain = f"gui/{os.getuid()}"
    data = plistlib.dumps(job())
    paths.logs_dir("japan").mkdir(parents=True, exist_ok=True)  # launchd creates no log folder
    path = plist_path()
    launchctl(["bootout", f"{domain}/{LABEL}"])  # not loaded is fine
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    code = launchctl(["bootstrap", domain, str(path)])
    if code != 0:
        raise RuntimeError(f"launchctl bootstrap {domain} {path} exited {code}")
    return path
