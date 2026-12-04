"""`horsetrack japan teamnave fetch` and `status` (#1129): Team-Nave's GAMBLE-OS odds history for
every JRA race from 2020-09-26 to the last race day that is over (JST; `race_list`) into the raw
cache (`cache.py`), less the races jravan marks abandoned (#1137). Spec: docs/specs/teamnave.md.

One POST per race and kind to API_URL (form: tncid, tncpw, gkindcd=100, opdt, rcs, rno, kind,
opt=ALL), through `core.ingest.fetcher.Fetcher.request` (pace and breaker: `config/teamnave.yaml`),
one at a time and never two runs at once (an exclusive lock on `raw/teamnave/_fetch.lock`). Each
kind goes over every race before the next, in PULLED's order; SANTAN is not pulled (#1131). A race
and kind with a cache file is never asked for again. No request starts 06:00 <= t < 08:00 JST:
`WindowGate` sits under the Fetcher, so a send its spacing pushes into the window waits until
08:00. Free disk under MIN_FREE_BYTES stops the run before the next request. A ret 0 reply is
cached as served; any other reply or a failed request is recorded (cache.FAILURES) and asked for
again by the next run; ret -205 (the licence in use elsewhere) stops the run, as do
MAX_ERROR_STREAK failures in a row. A race whose `status` is "abandoned" is never asked for, only
counted. Ret -100 ("Parameters error.": no such race, #1137) is a permanent no-race: never
cached, recorded once with `permanent: true`, never part of the error streak, and asked for again
only by a run with `retry_permanent`. The login (`keychain_credentials`) goes only into the POST
body, built at send time; a server message that echoes it is redacted before it is recorded.
"""

from __future__ import annotations

import fcntl
import logging
import re
import shutil
import subprocess
import time
from base64 import b64encode
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from urllib.parse import quote, quote_plus, urlencode
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.ingest.fetcher import CircuitOpen, Fetcher, FetchError
from horsetrack.core.ingest.types import FetchTask
from horsetrack.countries.japan.teamnave import cache, parse

SOURCE, PAGE_TYPE = cache.SOURCE, "odds"
COUNTRY, CONFIG = "japan", "teamnave"
API_URL = "https://api.gamble-os.net/systems/get-odds"
TOKYO = ZoneInfo("Asia/Tokyo")
FIRST_DAY = date(2020, 9, 26)  # the first day with the snapshot history
PULLED = ("TAN", "FUKU", "UMAFUKU", "WAKU", "WIDE", "UMATAN", "SANFUKU")  # in pull order
NOT_PULLED = ("SANTAN",)  # follow-up #1131
STATES = ("pulled", "empty", "failed", "pending", "abandoned", "no_race", "not_pulled")
MIN_FREE_BYTES = 40 * 10**9
WINDOW = (dtime(6, 0), dtime(8, 0))  # maintenance, JST: start inclusive, end exclusive
LICENCE_IN_USE = -205
NO_RACE = -100  # "Parameters error.": the vendor has no such race (#1137)
ABANDONED = "abandoned"  # jravan races.status of a race not run
MAX_ERROR_STREAK = 5
KEYCHAIN_SERVICE = "horsetrack-teamnave"
SECURITY = "/usr/bin/security"  # absolute: no `security` earlier on PATH sees the lookup
LOCK = "_fetch.lock"  # under raw/teamnave
RACE_COLUMNS = (
    "jurisdiction", "race_id", "race_date", "venue", "race_no", "post_time_local", "status"
)  # fmt: skip

log = logging.getLogger(__name__)
_ACCOUNT = re.compile(r'^\s*"acct"<blob>="(.*)"\s*$', re.MULTILINE)
_LOGIN_FIELD = re.compile(r"(tncid|tncpw)(\s*[=:]\s*)\S+", re.IGNORECASE)


class Stop(RuntimeError):
    """The run cannot start; the message never holds a credential."""


@dataclass
class RunReport:
    """What one run did. `stopped` says why it ended early (None: it went through)."""

    cached: int = 0  # race x kind already in the cache, not asked for
    sent: int = 0  # race x kind requested
    pulled: int = 0  # ret 0 replies cached (a pool not sold too; `status` tells them apart)
    failed: int = 0  # recorded failed
    no_race: int = 0  # race x kind answered ret -100 this run (permanent; not in `failed`)
    known_no_race: int = 0  # race x kind with a permanent no-race recorded, not asked for
    abandoned: int = 0  # races of `races` jravan marks abandoned, never asked for
    stopped: str | None = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def disk_free(path: str | Path) -> int:
    return shutil.disk_usage(path).free


def pulled_kinds(kinds: Iterable[str] | None) -> list[str]:
    """The kinds to pull in PULLED's order; ValueError for an unknown kind or SANTAN."""
    if kinds is None:
        return list(PULLED)
    wanted = {str(k).strip().upper() for k in kinds}
    if not wanted or wanted - set(PULLED):
        unknown = sorted(wanted - set(PULLED))
        raise ValueError(f"not a pulled kind: {', '.join(unknown) or 'none given'} (pulled: "
                         f"{', '.join(PULLED)}; SANTAN is not pulled here, #1131)")  # fmt: skip
    return [kind for kind in PULLED if kind in wanted]


# ------------------------------------------------------------------ the race list


def race_list(
    start: date = FIRST_DAY,
    end: date | None = None,
    *,
    now: Callable[[], datetime] | None = None,
    include_abandoned: bool = False,
    today_after: timedelta | None = None,
) -> pd.DataFrame:
    """The jravan store's JRA races from `start` to `end` (inclusive) whose race day is over: the
    days before today in JST, today being `now()` (None: the module's `utc_now()`) in Asia/Tokyo.
    An `end` of None, today or later reads through yesterday; an earlier `end` narrows. Today's
    races and a later card's are never listed: the API answers them ret 0 with the boards so far,
    which `run` would cache as pulled and never ask for again. With `today_after` (#1132's evening
    run), today is listed too once every one of its posts is at least `today_after` past (a post
    that does not read keeps today out). Holdout days included (the owner's decision of
    2026-12-04: a download, not an opening). Reads only RACE_COLUMNS of
    processed/jravan/races.parquet, never an outcome column. A race whose `status` is "abandoned"
    is left out unless `include_abandoned` (#1137); the frame carries `status` either way."""
    at = (utc_now() if now is None else now()).astimezone(timezone.utc)
    today = at.astimezone(TOKYO).date()
    last = today - timedelta(days=1) if today_after is None else today
    if end is not None:
        last = min(end, last)
    path = paths.processed_dir("jravan") / "races.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"no jravan races table at {path}: build it first "
                                "(horsetrack japan jravan races)")  # fmt: skip
    keep = (
        (ds.field("race_date") >= pa.scalar(start, pa.date32()))
        & (ds.field("race_date") <= pa.scalar(last, pa.date32()))
        & (ds.field("jurisdiction") == "jra")
    )
    table = pq.read_table(path, columns=list(RACE_COLUMNS), filters=keep)
    frame = pd.DataFrame(
        {
            "race_id": [str(v) for v in table["race_id"].to_pylist()],
            "race_date": table["race_date"].to_pylist(),
            "venue": table["venue"].to_pylist(),
            "race_no": table["race_no"].to_pylist(),
            "post_time_local": table["post_time_local"].to_pylist(),
            "status": table["status"].to_pylist(),
        },
        dtype=object,
    )
    frame = frame[frame["venue"].isin(list(cache.VENUE_CODES))]
    if not include_abandoned:
        frame = frame[frame["status"] != ABANDONED]
    if today_after is not None:
        todays = frame["race_date"] == today
        posts = [post_utc(today, post) for post in frame.loc[todays, "post_time_local"]]
        if not all(post is not None and post + today_after <= at for post in posts):
            frame = frame[~todays]
    return frame.sort_values(["race_date", "race_id"], kind="stable").reset_index(drop=True)


def post_utc(day: date, post: object) -> datetime | None:
    """A JST post time `HH:MM` on `day` as an aware UTC time; None when it does not read."""
    try:
        hours, minutes = (int(part) for part in str(post).strip().split(":"))
        return datetime.combine(day, dtime(hours, minutes), TOKYO).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ the login


def _security(*args: str) -> subprocess.CompletedProcess[str]:
    argv = [SECURITY, "find-generic-password", "-s", KEYCHAIN_SERVICE, *args]
    try:
        return subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace",
                              stdin=subprocess.DEVNULL, timeout=120, check=False)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        raise Stop(f"could not run {SECURITY} for the keychain item of service "
                   f"{KEYCHAIN_SERVICE}; nothing sent") from None  # fmt: skip


def keychain_credentials() -> tuple[str, str]:
    """(CLUB id, password) of the keychain item of service horsetrack-teamnave: the account read
    from the item's attributes, the password through `-w`; neither on any argv. Stop when there
    is no readable item."""
    missing = Stop(
        f"no readable keychain item of service {KEYCHAIN_SERVICE} (no item, or a locked "
        f"keychain): add it with `security add-generic-password -s {KEYCHAIN_SERVICE} -a <CLUB id> "
        "-w` (it prompts for the password); nothing sent"
    )
    found = _security()
    account = _ACCOUNT.search(found.stdout or "") if found.returncode == 0 else None
    if account is None or not account[1]:
        raise missing
    secret = _security("-w")
    password = secret.stdout or ""
    password = password[:-1] if password.endswith("\n") else password
    if secret.returncode != 0 or not password:
        raise missing
    return account[1], password


def _secret_forms(club: str, password: str) -> list[str]:
    """Every spelling of the login a server message might echo, longest first."""
    forms = {club, password, f"{club}:{password}"}
    for value in list(forms):
        forms |= {quote(value, safe=""), quote_plus(value), b64encode(value.encode()).decode()}
    return sorted((f for f in forms if f), key=len, reverse=True)


def _redact(text: str, secrets: list[str]) -> str:
    for form in secrets:
        text = text.replace(form, "***")
    return _LOGIN_FIELD.sub(r"\1\2***", " ".join(text.split()))[:300]


# ------------------------------------------------------------------ the maintenance window


def window_wait(now_utc: datetime) -> float:
    """Seconds until the maintenance window ends, 0 outside it."""
    local = now_utc.astimezone(TOKYO)
    if not WINDOW[0] <= local.time() < WINDOW[1]:
        return 0.0
    return (datetime.combine(local.date(), WINDOW[1], TOKYO) - local).total_seconds()


class WindowGate(httpx.BaseTransport):
    """The transport under the Fetcher: a send that would start inside the maintenance window
    waits (on `sleep`) until 08:00 JST. Being under the Fetcher it sees each send after the
    Fetcher's own spacing, retries and redirect hops included."""

    def __init__(
        self,
        inner: httpx.BaseTransport,
        *,
        now: Callable[[], datetime],
        sleep: Callable[[float], None],
        say: Callable[[str], None],
    ) -> None:
        self._inner, self._now, self._sleep, self._say = inner, now, sleep, say

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        wait = window_wait(self._now())
        if wait > 0:
            self._say(f"maintenance window (06:00-08:00 JST): waiting {wait:.0f} s until 08:00")
        while wait > 0:
            self._sleep(max(wait, 0.001))
            wait = window_wait(self._now())
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


# ------------------------------------------------------------------ the run


@contextmanager
def _exclusive(raw: Path) -> Iterator[None]:
    """Hold raw/teamnave/_fetch.lock for the run; Stop at once when another run holds it."""
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / LOCK, "a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop(f"another teamnave fetch is running (it holds {raw / LOCK}): the "
                       "licence allows one connection; nothing sent") from None  # fmt: skip
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _send(fetcher: Fetcher, item: cache.Race, kind: str, login: tuple[str, str]) -> bytes:
    """One request's reply body. The form, the task and the response (whose request holds the
    body), login included, exist only inside this call."""
    form = {"tncid": login[0], "tncpw": login[1], "gkindcd": "100", "opdt": item.opdt,
            "rcs": item.rcs, "rno": item.rno, "kind": kind, "opt": "ALL"}  # fmt: skip
    key = f"{item.opdt}-{item.rcs}-{item.rno}-{kind}"
    task = FetchTask(SOURCE, PAGE_TYPE, key, API_URL, item.day.year, method="POST",
                     body=urlencode(form))  # fmt: skip
    try:
        return fetcher.request(task).content
    finally:
        del form, task


def _fetch_failure(exc: Exception) -> str:
    """A failed request's reason: the HTTP status or the error's type, never its text."""
    status = getattr(exc, "http_status", None)
    if status:
        return f"HTTP {status}"
    found = re.match(r"[A-Za-z_]+", str(exc))
    return found[0] if found else type(exc).__name__


def run(
    races: pd.DataFrame,
    *,
    kinds: Iterable[str] | None = None,
    credentials: Callable[[], tuple[str, str]],
    transport: httpx.BaseTransport | None = None,
    now: Callable[[], datetime] = utc_now,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    free_bytes: Callable[[str | Path], int] = disk_free,
    echo: Callable[[str], None] | None = None,
    retry_permanent: bool = False,
    refresh: bool = False,
) -> RunReport:
    """Pull every race of `races` (a `race_id` column) and kind not yet cached (see the module
    docstring); a race whose `status` (when the frame has one) is "abandoned" is only counted,
    and a permanent no-race is asked for again only with `retry_permanent`. With `refresh`
    (#1132's settle run) every cached race and kind is asked for again too, a ret 0 reply
    replacing the cached one and a failure leaving it as it was; abandoned races and permanent
    no-races are still not asked for (a no-race only with `retry_permanent`). ValueError for an
    unknown kind or race id and Stop when another run is running, before anything is sent; every
    other stop is the report's `stopped`."""

    def say(line: str) -> None:
        log.info(line)
        if echo is not None:
            echo(line)

    wanted = pulled_kinds(kinds)
    targets = cache.races(races)
    abandoned = _abandoned(races)
    raw = paths.raw_dir(SOURCE)
    report = RunReport(abandoned=sum(item.race_id in abandoned for item in targets))
    with _exclusive(raw):
        permanent = cache.permanent_failures(raw)
        todo = []
        for kind in wanted:
            for item in targets:
                if item.race_id in abandoned:
                    continue
                cached = item.path(raw, kind).is_file()
                if cached and not refresh:
                    report.cached += 1
                elif not cached and item.failure_key(kind) in permanent and not retry_permanent:
                    report.known_no_race += 1
                else:
                    todo.append((item, kind))
        say(f"teamnave fetch: {len(todo)} to request, {report.cached} already cached, "
            f"{report.known_no_race} known no-race, {report.abandoned} abandoned")  # fmt: skip
        if not todo:
            return report
        data = paths.data_dir()
        free = free_bytes(data)
        if free < MIN_FREE_BYTES:  # checked before the login is read
            report.stopped = _low_disk(free)
            say(report.stopped)
            return report
        login = credentials()
        if not (isinstance(login, tuple) and len(login) == 2 and all(login)):
            raise Stop(f"the keychain item of service {KEYCHAIN_SERVICE} has an empty account "
                       "or password; nothing sent")  # fmt: skip
        secrets = _secret_forms(*login)
        http = load_country_yaml(COUNTRY, CONFIG)["http"]
        gate = WindowGate(transport or httpx.HTTPTransport(), now=now, sleep=sleep, say=say)
        streak = 0
        with Fetcher(SOURCE, http=http, transport=gate, sleep=sleep, clock=clock) as fetcher:
            for item, kind in todo:
                free = free_bytes(data)
                if free < MIN_FREE_BYTES:
                    report.stopped = _low_disk(free)
                    break
                report.sent += 1
                where = f"{item.race_id} {kind}"
                ret: int | None = None
                try:
                    body = _send(fetcher, item, kind, login)
                    parse.check_reply(body)
                except CircuitOpen as exc:
                    reason = f"circuit open: {_fetch_failure(exc)}"
                    report.stopped = f"{where}: {reason}; stopped"
                except FetchError as exc:
                    reason = _fetch_failure(exc)
                except parse.ReplyError as exc:
                    reason, ret = _redact(exc.reason, secrets), exc.ret
                    if ret == LICENCE_IN_USE:
                        report.stopped = (f"{where}: ret {ret} ({reason}): the licence is in use "
                                          "elsewhere; stopped")  # fmt: skip
                else:
                    cache.write_reply(item.path(raw, kind), body)
                    report.pulled += 1
                    streak = 0
                    continue
                line: dict[str, object] = {
                    "opdt": item.opdt, "rcs": item.rcs, "rno": item.rno, "kind": kind, "ret": ret,
                    "msg": reason, "utc": now().isoformat(timespec="seconds"),
                }  # fmt: skip
                if ret == NO_RACE:  # permanent: not a failed pull, not part of the streak
                    report.no_race += 1
                    if item.failure_key(kind) not in permanent:  # recorded once
                        cache.record_failure(raw, {**line, "permanent": True})
                    say(f"  no such race {where}: ret {ret} ({reason}); not asked again")
                    continue
                report.failed += 1
                streak += 1
                cache.record_failure(raw, line)
                say(f"  failed {where}: {reason}")
                if report.stopped is None and streak >= MAX_ERROR_STREAK:
                    report.stopped = (
                        f"{streak} failures in a row (last: {where}, {reason}); stopped"
                    )
                if report.stopped is not None:
                    break
        del login, secrets
    if report.stopped:
        say(report.stopped)
    say(f"teamnave fetch: {report.sent} requested, {report.pulled} cached, {report.failed} failed, "
        f"{report.no_race} no such race")  # fmt: skip
    return report


def _abandoned(races: pd.DataFrame) -> set[str]:
    """The race ids of `races` whose `status` is "abandoned" (none without the column)."""
    if "status" not in races.columns:
        return set()
    pairs = zip(races["race_id"], races["status"], strict=True)
    return {str(race_id) for race_id, state in pairs if state == ABANDONED}


def _low_disk(free: int) -> str:
    return (f"free disk space on the data dir is {free / 1e9:.1f} GB, under the "
            f"{MIN_FREE_BYTES / 1e9:.0f} GB floor: stopped before the next request")  # fmt: skip


# ------------------------------------------------------------------ status


def status(races: pd.DataFrame) -> pd.DataFrame:
    """One row per kind (all eight) and year of `races`: the races `pulled` (a cache file with
    rows), `empty` (a cache file without: the pool not sold), `abandoned` (a race whose `status`
    is "abandoned", #1137), `no_race` (no cache file, a permanent no-race recorded), `failed` (no
    cache file, another failure recorded), `pending` (none of these) and `not_pulled` (SANTAN)."""
    targets = cache.races(races)
    abandoned = _abandoned(races)
    raw = paths.raw_dir(SOURCE)
    failures = cache.recorded_failures(raw)
    permanent = cache.permanent_failures(raw)
    counts: dict[tuple[str, int], Counter[str]] = {}
    for item in targets:
        for kind in parse.KINDS:
            if kind not in PULLED:
                state = "not_pulled"
            elif item.race_id in abandoned:
                state = "abandoned"
            elif (path := item.path(raw, kind)).is_file():
                rows = cache.file_has_rows(path, race_id=item.race_id, kind=kind)
                state = "pulled" if rows else "empty"
            elif item.failure_key(kind) in permanent:
                state = "no_race"
            elif item.failure_key(kind) in failures:
                state = "failed"
            else:
                state = "pending"
            counts.setdefault((kind, item.day.year), Counter())[state] += 1
    rows = []
    for kind in parse.KINDS:
        for year in sorted({item.day.year for item in targets}):
            found = counts.get((kind, year), Counter())
            rows.append({"kind": kind, "year": year, **{state: found[state] for state in STATES}})
    return pd.DataFrame(rows, columns=["kind", "year", *STATES])
