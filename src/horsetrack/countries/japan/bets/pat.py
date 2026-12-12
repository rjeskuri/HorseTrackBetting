"""The 即PAT placer (#1111): Win bets through the owner's own 即PAT account, paper by default.

D19 as amended 2026-12-01 (#1093) lets this module, and no other, log in to the owner's 即PAT
account and submit a bet, under its guardrails; the spec is docs/specs/pat-placer.md and JRA's
terms review is on #1111. Claude never arms a day, runs an armed submission or types a credential:
the owner does all three.

Two times bound an attempt (#1146): C, 即PAT's close, post - ``placer_close_s`` (JRA: 即PAT sells
each race until 1 minute before its post), and D, the cutoff, C - ``placer_margin_s``; the margin
covers the click to the receipt and the history read. No irreversible step starts after D and the
scheduled post time is kept: a delayed post never buys time. C is checked against the 締切時刻 that
即PAT's purchase list shows for the slip (#1158): further from C than ``CLOSE_TOLERANCE``, or not
read, and the bet is refused, armed or paper, and nothing submitted; within it, C stays
post - ``placer_close_s``.

The flow of one attempt (``Placer.attempt``): check the guardrails, log in on first need (the four
Keychain items, ``read_credentials``), pre-fill the Win slip to the confirm screen with the total
entered and check that screen's race, pool, horse, stake, total and 締切時刻 (``ConfirmShown``).
Then read
the race's public JRA Win odds page (``jra_win_board``, through ``horsetrack.core.ingest``) at most
once a second from T-1:36, never starting a read at or after D or one not expected to end by D; a
response ending after D is late and supplies no board. The decision board is the newest stamp
among the responses that ended by D: a favourite is re-picked on each newer board and the slip
re-filled (and its confirm screen checked again) when the re-fill fits before D, else nothing is
submitted. With the decision final and the clock still before D: the guardrails again, the intent
(``prepared``, then ``submitting``) in the bet log, the clock once more, the click, the receipt,
and 投票内容照会 (the purchase history). An unarmed day (``arm_day``) is paper: the same path up to
the click, then cancelled. 即PAT refusing the purchase outright (``PatRejected``) is ``rejected``;
any other submission the history does not confirm is ``unconfirmed`` and writes the day's kill
switch (``kill_switch_path``): nothing more is submitted that day, and nothing is retried. Every
attempt is in the day's hash-chained bet log (``bets/log.py``) and is a line of
``timing_path(day)``. ``Placer.run`` first reconciles the day's open submissions (a
``submitting`` with no outcome, an ``unconfirmed``) with 投票内容照会, then walks the day's races
in post order and bets each race's favourite (or a flagged runner) at the test stake, up to
``placer_max_tests_per_day``.

The credentials live in the macOS Keychain only and go nowhere else: not in a file, the
environment, a command line, a log, an exception or a screenshot (none is taken).
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import astuple, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Protocol
from urllib.parse import quote, quote_plus

import typer

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.reports import is_inside
from horsetrack.core.ingest.fetcher import Fetcher
from horsetrack.countries.japan.bets.log import (
    PLACED,
    PLACER,
    PREPARED,
    REJECTED,
    SUBMITTED,
    SUBMITTING,
    UNCONFIRMED,
    BetLog,
    Limits,
    _refusal,
    _stake_refusal,
    bet_log_path,
    stake_deltas,
    submission_key,
)
from horsetrack.countries.japan.jra import capture
from horsetrack.countries.japan.jra import official_pages as op

log = logging.getLogger(__name__)

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
COUNTRY = "japan"
POOL = "WIN"  # the light placer bets Win only

# The four 即PAT items, stored by the owner with `security add-generic-password` (spec).
KEYCHAIN_SERVICES = {
    "inet_id": "horsetrack-ipat-inet-id",
    "subscriber_no": "horsetrack-ipat-subscriber-no",
    "pin": "horsetrack-ipat-pin",
    "pars": "horsetrack-ipat-pars",
}
SECURITY = "/usr/bin/security"

# The final minutes (owner's design on #1093, the cutoff #1146's): pick and pre-fill at T-3, read
# the odds page from T-1:36 at most once a second, decide by D = post - placer_close_s -
# placer_margin_s (T-1:20 with betting.yaml's 60 and 20). JRA's page is published 45 to 110 s after
# its stamp, so the post - 2 board is seen by D only when it is published within 40 s.
PICK_BEFORE = timedelta(minutes=3)
POLL_FROM = timedelta(seconds=96)
POLL_GAP = timedelta(seconds=1)
# The 締切時刻 the purchase list shows (JST HH:MM) may sit this far from C and still be C (#1158):
# under a minute, so a whole-minute disagreement is refused, while a C with seconds still matches.
CLOSE_TOLERANCE = timedelta(seconds=30)
RECEIPT_NOTE = re.compile(r"受付番号 ([0-9A-Za-z]+)")  # a receipt in a bet-log line's note

PAPER, REFUSED, CANCELLED = "paper", "refused", "cancelled"
FAVOURITE = "favourite"  # the decision re-picked on each newer board; any other keeps its horse


class PatError(RuntimeError):
    """A placer failure; its message never holds a credential."""


class PatRejected(PatError):
    """``submit`` only: 即PAT refused the purchase outright, no receipt and no money moved. Any
    other failure at or after the click is not a rejection: it reads unconfirmed."""


@dataclass(frozen=True, repr=False)
class Credentials:
    """The four 即PAT items. Neither repr nor str shows them."""

    inet_id: str
    subscriber_no: str
    pin: str
    pars: str

    def __repr__(self) -> str:
        return "Credentials(<four Keychain items, not shown>)"

    __str__ = __repr__


MASKED = "***"


def _scrub(text: str, credentials: Credentials) -> str:
    """``text`` with every credential masked wherever it shows: as is, in any case, URL-encoded or
    escaped, longest first and with the letters and digits around it, so neither a short value nor
    two overlapping ones leave a part of one. A text that would still hold one is withheld."""
    forms: set[str] = set()
    for value in astuple(credentials):
        if value:
            forms |= {
                value,
                repr(value)[1:-1],
                quote(value),
                quote(value, safe=""),
                quote_plus(value),
            }
    if not forms:
        return text
    either = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
    pattern = re.compile(f"[0-9A-Za-z]*(?:{either})[0-9A-Za-z]*", re.IGNORECASE)
    for _ in range(3):
        text, found = pattern.subn(MASKED, text)
        if not found:
            return text
    return "(withheld: it would show a credential)"


@dataclass(frozen=True)
class PlacerLimits:
    day_cap_yen: int | None
    flat_stake_yen: int | None
    test_stake_yen: int
    max_tests_per_day: int
    close_s: int  # C, 即PAT's close: post - close_s
    margin_s: int  # D, the cutoff: C - margin_s
    whitelist: tuple[str, ...] = ()  # the options (decisions) a played bet may be; owner-only
    min_stake_yen: int = 100
    max_stake_yen: int | None = 10_000
    pools: tuple[str, ...] = (
        "WIN",
        "PLACE",
        "BRACKET_QUINELLA",
        "QUINELLA",
        "QUINELLA_PLACE",
        "FORECAST",
        "TRIO",
        "TIERCE",
    )
    paper_only_whitelist: bool = False


@dataclass(frozen=True)
class Board:
    """A Win odds page as read: its page stamp (None without one) and {horse_no: odds}, None for a
    runner without a price (scratched)."""

    stamp_utc: datetime | None
    win_odds: Mapping[int, float | None]


@dataclass(frozen=True)
class Purchase:
    """One bet of 投票内容照会 (the purchase history)."""

    race_id: str
    pool: str
    combination: str
    stake_yen: int
    receipt_no: str | None = None


@dataclass(frozen=True)
class Selection:
    race_id: str
    horse_no: int
    reason: str  # the decision: flagged, favourite, or a played bet's option


@dataclass(frozen=True)
class Attempt:
    race_id: str
    horse_no: int  # the slip's horse at the end: the one submitted
    outcome: str
    reason: str | None = None
    receipt_no: str | None = None


@dataclass(frozen=True)
class BasketAttempt:
    race_id: str
    tickets: tuple[Any, ...]
    total_yen: int
    outcome: str
    reason: str | None = None
    receipt_no: str | None = None


@dataclass(frozen=True)
class ConfirmShown:
    """What a confirm screen shows: the race, the pool, the horse number, the bet's stake and the
    合計金額, in yen, and the purchase list's 締切時刻 as an aware instant (#1158); None for a field
    the driver could not read (never a match)."""

    race_id: str | None
    pool: str | None
    horse_no: int | None
    stake_yen: int | None
    total_yen: int | None
    close_utc: datetime | None = None


class PatDriver(Protocol):
    """What the placer drives: ``PlaywrightDriver``, or a fake in the tests."""

    def login(self, credentials: Credentials) -> None: ...
    def open_win_slip(self, race_id: str) -> None: ...
    def fill(self, horse_no: int, stake_yen: int) -> None: ...
    def reach_confirm(self, total_yen: int) -> ConfirmShown: ...
    def submit(self) -> str: ...
    def cancel(self) -> None: ...
    def history(self) -> list[Purchase]: ...
    def close(self) -> None: ...


class Clock(Protocol):
    def now(self) -> datetime: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """The wall clock. A long wait sleeps in slices of at most 60 s up to its deadline, as the odds
    logger does, so a Mac that slept does not stretch it."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def sleep(self, seconds: float) -> None:
        deadline = self.now() + timedelta(seconds=seconds)
        while (left := (deadline - self.now()).total_seconds()) > 0:
            time.sleep(min(60.0, left))


# ---------------------------------------------------------------- credentials


def _keychain_item(service: str) -> str:
    failure = None
    try:
        done = subprocess.run(
            [SECURITY, "find-generic-password", "-s", service, "-w"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        failure = type(exc).__name__
    if failure is not None:
        raise PatError(f"the Keychain item {service} could not be read ({failure})")
    if done.returncode != 0:
        raise PatError(
            f"no Keychain item {service} (security exit {done.returncode}): store it with "
            f'`security add-generic-password -a "$USER" -s {service} -w` (it prompts for the value)'
        )
    value = done.stdout.rstrip("\r\n")
    if not value:
        raise PatError(f"the Keychain item {service} is empty")
    return value


def read_credentials() -> Credentials:
    """The four items from the macOS Keychain, one ``security`` call each; nothing else is read
    and nothing is kept."""
    return Credentials(**{name: _keychain_item(svc) for name, svc in KEYCHAIN_SERVICES.items()})


# ---------------------------------------------------------------- files, arming, the kill switch


def _bets_dir() -> Path:
    """``$HORSETRACK_DATA_DIR/bets``, refused inside the repository."""
    path = paths.data_dir() / "bets"
    root = env.repo_root()
    if is_inside(path, root):
        raise PatError(f"{path} is inside the repository at {root}: the placer's files stay out")
    return path


def _day_end(day: date) -> datetime:
    """The end of ``day`` in Tokyo, as UTC."""
    start = datetime(day.year, day.month, day.day, tzinfo=JST)
    return (start + timedelta(days=1)).astimezone(UTC)


def arm_path(day: date) -> Path:
    return _bets_dir() / f"pat-armed-{day.isoformat()}.json"


def kill_switch_path(day: date) -> Path:
    """While this file exists nothing more is submitted that day; the owner may touch it."""
    return _bets_dir() / f"pat-kill-{day.isoformat()}"


def timing_path(day: date) -> Path:
    return _bets_dir() / "pat-timing" / f"{day.isoformat()}.jsonl"


def placer_lock_path(day: date) -> Path:
    return bet_log_path(day).with_suffix(".placer.lock")


@contextmanager
def _acquire_placer_lock(day: date) -> Iterator[Path]:
    """Acquire an exclusive non-blocking process/fd lock for `day` so two competing placer
    sessions can never race past duplicate checks or double-submit to 即PAT (Astra #3)."""
    lock_file = placer_lock_path(day)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise PatError(
            f"another 即PAT placer process already holds the day lock {lock_file}"
        ) from None
    try:
        yield lock_file
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def arm_day(
    day: date,
    *,
    now: datetime,
    whitelist: Sequence[str] = (),
) -> Path:
    """Arm ``day`` until the end of its JST day (``pat arm``), optionally recording owner-approved
    per-day ``whitelist`` option IDs (``--allow playbook_v4``) that auto-expire with the day."""
    expires = _day_end(day)
    if now >= expires:
        raise PatError(f"{day.isoformat()} has ended in Tokyo: it cannot be armed")
    clean_wl = [str(opt).strip() for opt in whitelist if str(opt).strip()]
    path = arm_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "day": day.isoformat(),
        "expires_utc": expires.isoformat(),
        "armed_utc": now.astimezone(UTC).isoformat(),
    }
    if clean_wl:
        record["whitelist"] = list(dict.fromkeys(clean_wl))
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def disarm_day(day: date) -> tuple[Path, bool]:
    """Remove ``arm_path(day)`` so subsequent races revert to paper mode without setting the
    permanent day kill switch (``pat-kill-<day>``)."""
    path = arm_path(day)
    if path.exists():
        path.unlink()
        return path, True
    return path, False


def _instant(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    return stamp if stamp.utcoffset() is not None else None


def is_armed(day: date, *, now: datetime) -> bool:
    """Whether ``arm_path(day)`` holds a well-formed arming record of ``day`` that has not expired
    (nor has its JST day ended)."""
    try:
        record = json.loads(arm_path(day).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or record.get("day") != day.isoformat():
        return False
    expires = _instant(record.get("expires_utc"))
    return expires is not None and now < min(expires, _day_end(day))


def armed_whitelist(day: date, *, now: datetime) -> tuple[str, ...]:
    """Per-day owner-approved option IDs recorded in ``arm_path(day)`` while ``is_armed`` holds."""
    if not is_armed(day, now=now):
        return ()
    try:
        record = json.loads(arm_path(day).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    raw_wl = record.get("whitelist") if isinstance(record, dict) else None
    if not isinstance(raw_wl, list):
        return ()
    return tuple(str(x).strip() for x in raw_wl if isinstance(x, str) and str(x).strip())


# ---------------------------------------------------------------- limits


def _whole(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"betting.yaml's {key} must be a whole number above 0: {value!r}")
    return value


def _whole_or_none(raw: Mapping[str, Any], key: str) -> int | None:
    if key in raw and raw[key] is None:
        return None
    return _whole(raw, key)


def load_placer_limits() -> PlacerLimits:
    """The day cap and stake limits, the test stake, the day's test bets, 即PAT's close and the
    cutoff's margin, and the owner's whitelist, read fresh from betting.yaml."""
    if hasattr(load_country_yaml, "cache_clear"):
        load_country_yaml.cache_clear()
    raw = load_country_yaml(COUNTRY, "betting")
    whitelist = raw.get("placer_whitelist") or []
    if not isinstance(whitelist, list) or not all(isinstance(x, str) for x in whitelist):
        raise ValueError(f"betting.yaml's placer_whitelist must be a list of text: {whitelist!r}")
    raw_pools = raw.get("placer_pools")
    if raw_pools is None:
        pools_tup: tuple[str, ...] = (
            "WIN",
            "PLACE",
            "BRACKET_QUINELLA",
            "QUINELLA",
            "QUINELLA_PLACE",
            "FORECAST",
            "TRIO",
            "TIERCE",
        )
    else:
        if not isinstance(raw_pools, list) or not all(isinstance(x, str) for x in raw_pools):
            raise ValueError(f"betting.yaml's placer_pools must be a list of text: {raw_pools!r}")
        pools_tup = tuple(str(p).strip().upper() for p in raw_pools if str(p).strip())
    day_cap = _whole_or_none(raw, "day_cap_yen")
    flat_stake = _whole_or_none(raw, "flat_stake_yen")
    min_stake = 100 if raw.get("min_stake_yen") is None else _whole(raw, "min_stake_yen")
    max_stake = _whole_or_none(raw, "max_stake_yen") if "max_stake_yen" in raw else None
    Limits(
        day_cap_yen=day_cap,
        flat_stake_yen=flat_stake,
        min_stake_yen=min_stake,
        max_stake_yen=max_stake,
    )
    return PlacerLimits(
        day_cap_yen=day_cap,
        flat_stake_yen=flat_stake,
        test_stake_yen=_whole(raw, "placer_test_stake_yen"),
        max_tests_per_day=_whole(raw, "placer_max_tests_per_day"),
        close_s=_whole(raw, "placer_close_s"),
        margin_s=_whole(raw, "placer_margin_s"),
        whitelist=tuple(whitelist),
        min_stake_yen=min_stake,
        max_stake_yen=max_stake,
        pools=pools_tup,
    )


def _effective_disk_limits(day: date, *, now: datetime) -> PlacerLimits:
    """Load fresh on-disk ``betting.yaml`` limits plus any non-expired per-day ``pat arm --allow``
    whitelist recorded in ``arm_path(day)``."""
    base = load_placer_limits()
    extra = armed_whitelist(day, now=now)
    if not extra:
        return base
    merged = tuple(dict.fromkeys((*base.whitelist, *extra)))
    return replace(base, whitelist=merged)


def resolve_playbook_limits(
    day: date, *, decision: str, now: datetime
) -> tuple[PlacerLimits, bool]:
    """Reload ``betting.yaml`` and ``is_armed(day, now=now)`` dynamically before each race:
    - When armed, enforces the exact on-disk ``placer_whitelist`` + per-day ``pat arm --allow``
      authorization (zero paper-mode leakage).
    - When unarmed, permits ``decision`` in-memory for paper rehearsal only, tagged with
      ``paper_only_whitelist=True`` so ``attempt_basket`` reloads disk limits if remotely armed."""
    armed_now = is_armed(day, now=now)
    base_limits = _effective_disk_limits(day, now=now) if armed_now else load_placer_limits()
    eff_limits = (
        base_limits
        if armed_now or decision in base_limits.whitelist
        else replace(
            base_limits,
            whitelist=(*base_limits.whitelist, decision),
            paper_only_whitelist=True,
        )
    )
    return eff_limits, armed_now


# ---------------------------------------------------------------- the public Win odds page


def jra_win_board(
    fetcher: Fetcher, race_date: date, venue: str, race_no: int
) -> Callable[[], Board]:
    """The reader of race ``race_no``'s Win odds page. The first read finds the page through the
    オッズ menu and the race list (3 requests, as capture.py navigates); every later read is the
    page alone (1 request; its cname kept). Every request is a mutable FetchTask, so the fetcher
    always goes to the network, at its own per-host rate. The stamp is the page's clock on the
    race date; a scratched runner's odds are None."""
    rid = capture.race_id(race_date, venue, race_no)
    found: list[op.Link] = []

    def read() -> Board:
        if not found:
            _, race_list = capture._race_list(
                fetcher, capture.ODDS_MENU, "official_racelist", race_date, venue
            )
            rows = dict(op.race_rows(race_list))
            if race_no not in rows:
                raise capture.NotListed(f"{rid} is not on its race list")
            link = op.pool_links(rows[race_no]).get(POOL)
            if link is None:
                raise ValueError(f"{rid}: the race list links no Win odds page")
            found.append(link)
        link = found[0]
        page = fetcher.fetch(capture.task("official_odds", link, race_date.year))
        doc = op.soup(page.body)
        what = f"odds page {link.cname}"
        capture._check(doc, race_date, venue, what)
        capture._check_race(op.race_number(doc), race_no, what)
        fetched = page.fetched_utc or datetime.now(UTC)
        rows = op.odds_rows(doc, rid, [POOL], snapshot_utc=fetched, fetched_utc=fetched)
        odds = {
            int(row["combination"]): row["odds"]
            for row in rows
            if row["pool"] == POOL and row["combination"] != op.POOL_TOTAL
        }
        stamp = op.local_clock(race_date, rows[0]["page_state"] if rows else None)
        return Board(stamp_utc=None if stamp is None else stamp.astimezone(UTC), win_odds=odds)

    return read


# ---------------------------------------------------------------- the bet and its timing


def select_test_bet(
    race_id: str, board: Board, flag_source: Callable[[str], int | None]
) -> Selection | None:
    """The runner ``flag_source`` flags (unless the board shows it scratched), else the favourite:
    the lowest Win odds on ``board``, a tie to the lower number; None when nothing has a price."""
    flagged = flag_source(race_id)
    scratched = flagged in board.win_odds and board.win_odds[flagged] is None
    if flagged is not None and not scratched:
        return Selection(race_id=race_id, horse_no=int(flagged), reason="flagged")
    priced = [(odds, int(horse)) for horse, odds in board.win_odds.items() if odds is not None]
    if not priced:
        return None
    _, horse = min(priced)
    return Selection(race_id=race_id, horse_no=horse, reason=FAVOURITE)


def _iso(at: datetime | None) -> str | None:
    return None if at is None else at.astimezone(UTC).isoformat()


def _seconds(start: datetime | None, end: datetime | None) -> float | None:
    return None if start is None or end is None else (end - start).total_seconds()


def timing_latencies(record: Mapping[str, Any]) -> dict[str, float | None]:
    """In seconds, None where a step is missing: the decision board's stamp to the end of the
    response that first brought it, that to the submit click, the click to the receipt, the
    receipt's margin to C (``close_utc`` less the receipt), and the board's age at D."""
    stamp, seen, submit, receipt, close, cut = (
        _instant(record.get(key))
        for key in (
            "decision_stamp_utc",
            "decision_seen_utc",
            "submit_utc",
            "receipt_utc",
            "close_utc",
            "cutoff_utc",
        )
    )
    return {
        "stamp_to_seen_s": _seconds(stamp, seen),
        "seen_to_submit_s": _seconds(seen, submit),
        "submit_to_receipt_s": _seconds(submit, receipt),
        "margin_to_close_s": _seconds(receipt, close),
        "board_age_s": _seconds(stamp, cut),
    }


def _new_timing(
    selection: Selection, post_utc: datetime, close_utc: datetime, cut: datetime, test: bool
) -> dict[str, Any]:
    return {
        "race_id": selection.race_id,
        "horse_no": selection.horse_no,
        "prefill_horse_no": selection.horse_no,
        "test": test,
        "outcome": None,
        "reason": None,
        "receipt_no": None,
        "post_utc": _iso(post_utc),
        "close_utc": _iso(close_utc),
        "cutoff_utc": _iso(cut),
        "login_ok_utc": None,
        "prefill_start_utc": None,
        "slip_ready_utc": None,
        "refills": [],
        "polls": [],
        "decision_stamp_utc": None,
        "decision_seen_utc": None,
        "decision_age_s": None,
        "decision_minutes": None,
        "submit_utc": None,
        "receipt_utc": None,
        "history_utc": None,
    }


def _mismatch(shown: Any, race_id: str, horse_no: int, stake_yen: int) -> str | None:
    """Why the confirm screen ``shown`` is not this Win bet (its race, pool, horse, stake and a
    total of the stake), or None. A field not read is a mismatch."""
    if not isinstance(shown, ConfirmShown):
        return f"the confirm screen was not read ({type(shown).__name__})"
    wrong = []
    if shown.race_id != race_id:
        wrong.append(f"the race {shown.race_id}, not {race_id}")
    if shown.pool != POOL:
        wrong.append(f"the pool {shown.pool}, not {POOL}")
    if shown.horse_no != horse_no:
        wrong.append(f"horse {shown.horse_no}, not horse {horse_no}")
    if shown.stake_yen != stake_yen:
        wrong.append(f"a stake of ¥{shown.stake_yen}, not ¥{stake_yen}")
    if shown.total_yen != stake_yen:
        wrong.append(f"a total of ¥{shown.total_yen}, not ¥{stake_yen}")
    return f"the confirm screen shows {'; '.join(wrong)}" if wrong else None


def _jst_clock(at: datetime, day: date) -> str:
    """``at`` on the JST wall clock, HH:MM (HH:MM:SS with seconds), dated when not ``day``."""
    local = at.astimezone(JST)
    text = local.strftime("%H:%M:%S" if local.second or local.microsecond else "%H:%M") + " JST"
    return text if local.date() == day else f"{local.date().isoformat()} {text}"


def _close_disagrees(shown: Any, close_utc: datetime) -> str | None:
    """Why the 締切時刻 the confirm screen's purchase list shows is not C, ``close_utc`` (#1158):
    further from it than ``CLOSE_TOLERANCE``, or not read (never a match); else None."""
    day = close_utc.astimezone(JST).date()
    meant = f"C {_jst_clock(close_utc, day)} (post - placer_close_s)"
    at = getattr(shown, "close_utc", None)
    if at is None:
        return f"the purchase list's 締切時刻 was not read; {meant}"
    if abs(at - close_utc) > CLOSE_TOLERANCE:
        return f"the purchase list shows 締切時刻 {_jst_clock(at, day)}, not {meant}"
    return None


def _receipts(note: Any) -> set[str]:
    """The 受付番号 a bet-log line's note names."""
    return set(RECEIPT_NOTE.findall(note)) if isinstance(note, str) else set()


@dataclass
class _Try:
    """One attempt as it goes: its bet (``selection.horse_no`` the slip's horse), its times (C and
    D), its timing record, the longest fill and read it measured, and the decision so far."""

    selection: Selection
    stake: int
    test: bool
    post: datetime
    close: datetime
    cut: datetime
    timing: dict[str, Any]
    fill_s: float = 0.0  # the longest fill, open slip (or cancel) to the confirm screen
    read_s: float = 0.0  # the longest read of the odds page
    stamp: datetime | None = None  # the decision board's stamp
    pick: int | None = None  # the decision board's pick (None: it has none)


# ---------------------------------------------------------------- the placer


class Placer:
    """One race day's placer over a driver (``PatDriver``) and a clock (``now()`` aware UTC,
    ``sleep(s)``): it waits only through the clock."""

    def __init__(
        self, day: date, *, driver: Any, clock: Any, limits: PlacerLimits | None = None
    ) -> None:
        _bets_dir()  # a data dir inside the repository stops here, before the driver is touched
        self.day = day
        self.driver = driver
        self.clock = clock
        self.limits = load_placer_limits() if limits is None else limits
        self._login_ok: datetime | None = None
        self._holds_day_lock: bool = False
        self.last_basket_timing: dict[str, Any] = {}

    # -------------------------------------------------- state on disk

    def _log(self) -> BetLog:
        limits = Limits(
            self.limits.day_cap_yen,
            self.limits.flat_stake_yen,
            min_stake_yen=self.limits.min_stake_yen,
            max_stake_yen=self.limits.max_stake_yen,
        )
        return BetLog(bet_log_path(self.day), day=self.day, limits=limits)

    def _killed(self) -> bool:
        return kill_switch_path(self.day).exists()

    def _trip(self, race_id: str, failure: str) -> None:
        """Write the day's kill switch, naming the race and the failure."""
        path = kill_switch_path(self.day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"tripped {_iso(self.clock.now())} by {race_id}: {failure}\n", encoding="utf-8"
        )
        log.error("%s: %s; the kill switch %s is set", race_id, failure, path)

    def _tests_submitted(self, records: list[dict] | None = None) -> int:
        """The day's test submissions that stake, by any run: each reservation counts once, and a
        rejected one is released (``stake_deltas``)."""
        records = self._log().read() if records is None else records
        return sum(
            (added > 0) - (added < 0)
            for record, added in zip(records, stake_deltas(records), strict=True)
            if record.get("source") == PLACER and record.get("test")
        )

    def _guard(self, selection: Selection, stake: int, test: bool) -> str | None:
        """Why the bet may not be submitted now, or None. Reads files only, no driver call."""
        if self._killed():
            return f"the kill switch {kill_switch_path(self.day).name} is set"
        limits = self.limits
        if test and stake != limits.test_stake_yen:
            return f"the stake ¥{stake} is not the test stake ¥{limits.test_stake_yen}"
        if not test:
            if limits.flat_stake_yen is not None:
                if stake != limits.flat_stake_yen:
                    return f"the stake ¥{stake} is not the flat stake ¥{limits.flat_stake_yen}"
            else:
                bad_unit = _stake_refusal(stake)
                if bad_unit is not None:
                    return f"the stake ¥{stake} {bad_unit}"
                if stake < limits.min_stake_yen:
                    return f"the stake ¥{stake} is below the ¥{limits.min_stake_yen} minimum stake"
                if limits.max_stake_yen is not None and stake > limits.max_stake_yen:
                    return f"the stake ¥{stake} exceeds the ¥{limits.max_stake_yen} maximum stake"
        if not test and selection.reason not in limits.whitelist:
            return f"the option {selection.reason!r} is not on the owner's placer_whitelist"
        records = self._log().read()  # the whole chain, verified
        staked = sum(stake_deltas(records))  # an open or unconfirmed submission reserves its stake
        if limits.day_cap_yen is not None and staked + stake > limits.day_cap_yen:
            return f"¥{staked} staked today + ¥{stake} is past the ¥{limits.day_cap_yen} day cap"
        tests = self._tests_submitted(records)
        if test and tests >= limits.max_tests_per_day:
            return f"{tests} test bets were submitted today, the most a day takes"
        key = (selection.race_id, POOL, str(selection.horse_no), selection.reason)
        if any(
            r.get("source") == PLACER and r.get("attempt") in SUBMITTED and submission_key(r) == key
            for r in records
        ):
            return "a bet of the same race, pool, combination and decision was submitted today"
        return None

    def _bet(self, selection: Selection, stake: int, test: bool, outcome: str) -> dict:
        return {
            "race_id": selection.race_id,
            "pool": POOL,
            "combination": str(selection.horse_no),
            "stake_yen": stake,
            "placed_utc": _iso(self.clock.now()),
            "source": PLACER,
            "test": test,
            "attempt": outcome,
            "decision": selection.reason,
        }

    def _again(self, record: Mapping[str, Any], attempt: str) -> dict:
        """A new line of the submission ``record`` is a line of, with ``attempt``."""
        keep = ("race_id", "pool", "combination", "stake_yen", "placed_utc", "source", "test")
        return {
            **{key: record[key] for key in keep},
            "attempt": attempt,
            "decision": record.get("decision"),
        }

    def _finish(
        self, t: _Try, outcome: str, reason: str | None = None, receipt: str | None = None
    ) -> Attempt:
        """Append the attempt's timing line and its outcome line in the bet log."""
        selection, timing = t.selection, t.timing
        timing.update(
            horse_no=selection.horse_no, outcome=outcome, reason=reason, receipt_no=receipt
        )
        try:
            path = timing_path(self.day)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(timing, ensure_ascii=False) + "\n")
        except OSError as exc:  # the bet log below is the record that must not be lost
            log.warning("the timing line of %s was not written: %s", selection.race_id, exc)
        bet = self._bet(selection, t.stake, t.test, outcome)
        if outcome in (PLACED, UNCONFIRMED) and timing.get("receipt_utc"):
            bet["placed_utc"] = timing["receipt_utc"]
        note = "; ".join(x for x in (reason, receipt and f"受付番号 {receipt}") if x)
        if note:
            bet["note"] = note
        self._log().record(bet)
        log.info("%s %s %s: %s", selection.race_id, POOL, selection.horse_no, outcome)
        return Attempt(selection.race_id, selection.horse_no, outcome, reason, receipt)

    # -------------------------------------------------- the driver

    def _login(self) -> None:
        """Log in once a session. A failure is a PatError with no chained cause: the driver's own
        PatError keeps its message (the step and the page's fields), every credential masked;
        any other exception's message may hold a credential, so only its type is named."""
        if self._login_ok is not None:
            return
        credentials = read_credentials()
        failure = None
        try:
            self.driver.login(credentials)
        except PatError as exc:
            failure = _scrub(str(exc), credentials)
        except Exception as exc:
            failure = f"the 即PAT login failed ({type(exc).__name__}); its message is not shown"
        del credentials
        if failure is not None:
            raise PatError(failure) from None
        self._login_ok = self.clock.now()

    def _cancel(self) -> None:
        try:
            self.driver.cancel()
        except Exception as exc:  # nothing was submitted; the next slip starts from the menu
            log.warning("the slip was not cancelled cleanly: %s", type(exc).__name__)

    def _fill(self, t: _Try, horse_no: int) -> str | None:
        """Fill the slip for ``horse_no`` up to the confirm screen with the total entered, and
        check what that screen shows (``_mismatch``, then its 締切時刻 against C,
        ``_close_disagrees``): the pre-fill (login on first need) or, once a slip is filled, a
        re-fill (that slip cancelled first). Why the screen is not the bet, or None. A driver
        failure is logged refused and raised as a PatError."""
        timing = t.timing
        refill = timing["slip_ready_utc"] is not None
        start, shown, failure = None, None, None
        try:
            if refill:
                start = self.clock.now()
                self.driver.cancel()
            else:
                self._login()
                timing["login_ok_utc"] = _iso(self._login_ok)
                start = self.clock.now()
                timing["prefill_start_utc"] = _iso(start)
            t.selection = replace(t.selection, horse_no=horse_no)
            self.driver.open_win_slip(t.selection.race_id)
            self.driver.fill(horse_no, t.stake)
            shown = self.driver.reach_confirm(t.stake)
        except PatError as exc:
            failure = str(exc)
        except Exception as exc:
            failure = f"the slip was not filled ({type(exc).__name__})"
        if failure is not None:
            if self._login_ok is not None:
                self._cancel()
            self._finish(t, REFUSED, failure)
            raise PatError(f"{t.selection.race_id}: {failure}") from None
        ready = self.clock.now()
        if refill:
            timing["refills"].append(
                {"horse_no": horse_no, "start_utc": _iso(start), "ready_utc": _iso(ready)}
            )
        else:
            timing["slip_ready_utc"] = _iso(ready)
        t.fill_s = max(t.fill_s, (ready - start).total_seconds())
        wrong = _mismatch(shown, t.selection.race_id, horse_no, t.stake)
        return wrong or _close_disagrees(shown, t.close)

    def _sleep_until(self, at: datetime) -> None:
        left = (at - self.clock.now()).total_seconds()
        if left > 0:
            self.clock.sleep(left)

    def _may_read(self, t: _Try, at: datetime) -> bool:
        """Whether a read starting ``at`` is expected to end by D: it starts before D, and D is
        at least this attempt's longest read away."""
        return at < t.cut and at + timedelta(seconds=t.read_s) <= t.cut

    def _poll(self, t: _Try, read_board: Callable[[], Board]) -> tuple[str, str] | None:
        """Read the odds page at most once a second from T-1:36 while a read is expected to end
        by D (``_may_read``), deciding on each board (``_decide``). (outcome, reason) when the
        attempt ends here: the kill switch set while waiting, or a re-filled confirm screen that
        is not the bet; else None."""
        at = max(t.post - POLL_FROM, self.clock.now())
        while self._may_read(t, at):
            self._sleep_until(at)
            if self._killed():
                return REFUSED, f"the kill switch {kill_switch_path(self.day).name} is set"
            start = self.clock.now()
            if not self._may_read(t, start):
                break
            found = self._read(t, read_board, start)
            ended = None if found is None else self._decide(t, *found)
            if ended is not None:
                return ended
            at = max(start + POLL_GAP, self.clock.now())
        return None

    def _read(
        self, t: _Try, read_board: Callable[[], Board], start: datetime
    ) -> tuple[Board, datetime] | None:
        """One request to the odds page, recorded in the timing's polls (its start, response end,
        stamp, whether it ended after D, and a failure's type); the board and its response end,
        or None for a failed read, a board without a stamp or a late response."""
        board, error = None, None
        try:
            board = read_board()
        except Exception as exc:  # a failed read is recorded; the next one is a second on
            error = type(exc).__name__
        end = self.clock.now()
        late = end > t.cut
        poll: dict[str, Any] = {
            "start_utc": _iso(start),
            "end_utc": _iso(end),
            "stamp_utc": None if board is None else _iso(board.stamp_utc),
            "late": late,
        }
        if error is not None:
            poll["error"] = error
        t.timing["polls"].append(poll)
        t.read_s = max(t.read_s, (end - start).total_seconds())
        if board is None or board.stamp_utc is None or late:
            return None
        return board, end

    def _decide(self, t: _Try, board: Board, seen: datetime) -> tuple[str, str] | None:
        """Take ``board`` as the decision board when its stamp is newer than the last one's, and
        pick on it (``_pick``). A pick that is not the slip's horse is re-filled when the fill
        fits before D (now + the attempt's longest fill); with no time the slip is kept, and
        nothing is submitted unless a newer board picks its horse again. (outcome, reason) when
        the re-filled confirm screen is not the bet, else None."""
        if t.stamp is not None and board.stamp_utc <= t.stamp:
            return None
        t.stamp, t.pick = board.stamp_utc, self._pick(t, board)
        t.timing.update(
            decision_stamp_utc=_iso(t.stamp),
            decision_seen_utc=_iso(seen),
            decision_age_s=(t.cut - t.stamp).total_seconds(),
            decision_minutes=round((t.post - t.stamp) / timedelta(minutes=1)),
        )
        if t.pick is None or t.pick == t.selection.horse_no:
            return None
        if self.clock.now() + timedelta(seconds=t.fill_s) > t.cut:
            return None
        wrong = self._fill(t, t.pick)
        return None if wrong is None else (REFUSED, wrong)

    def _pick(self, t: _Try, board: Board) -> int | None:
        """The horse to bet on ``board``: a favourite is re-picked (``select_test_bet``, None
        when nothing has a price); any other decision keeps its horse, None when the board shows
        it scratched."""
        if t.selection.reason == FAVOURITE:
            chosen = select_test_bet(t.selection.race_id, board, lambda race_id: None)
            return None if chosen is None else chosen.horse_no
        horse = t.selection.horse_no
        return None if horse in board.win_odds and board.win_odds[horse] is None else horse

    def _unclickable(self, t: _Try) -> str | None:
        """Why nothing may be clicked once the poll is over, or None."""
        if t.stamp is None:
            return f"no board seen by the cutoff {_iso(t.cut)}"
        if self.clock.now() > t.cut:
            return f"the cutoff {_iso(t.cut)} passed before the click"
        horse = t.selection.horse_no
        if t.pick is None:
            if t.selection.reason == FAVOURITE:
                return "the decision board prices no runner"
            return f"the decision board shows horse {horse} scratched"
        if t.pick != horse:
            return (
                f"the decision board picks horse {t.pick} but the slip holds horse {horse}: "
                "no time to re-fill it by the cutoff"
            )
        return None

    def _confirmed(self, selection: Selection, stake: int, receipt: str, history) -> bool:
        """Exactly one entry under this submission's receipt, of this race, pool, horse and
        stake; entries under other receipts (the owner's own bets) are not read."""
        mine = [p for p in history if str(p.receipt_no).strip() == receipt.strip()]
        want = (selection.race_id, POOL, str(selection.horse_no), stake)
        return (
            len(mine) == 1
            and (
                mine[0].race_id,
                mine[0].pool,
                str(mine[0].combination),
                int(mine[0].stake_yen),
            )
            == want
        )

    def attempt(
        self,
        selection: Selection,
        *,
        post_utc: datetime,
        read_board: Callable[[], Board],
        stake_yen: int,
        test: bool = True,
    ) -> Attempt:
        """One Win bet's attempt (module docstring): its outcome is paper, refused, cancelled,
        placed, rejected or unconfirmed, its ``horse_no`` the slip's horse at the end (the one
        submitted). A driver failure before the click is logged refused and raised as a
        PatError."""
        if post_utc.utcoffset() is None:
            raise ValueError(f"post_utc must be aware: {post_utc!r}")
        why = _refusal(self._bet(selection, stake_yen, test, REFUSED), self.day)
        if why is not None:
            raise PatError(f"not a bet of the {self.day.isoformat()} bet log: it {why}")
        close_utc = post_utc - timedelta(seconds=self.limits.close_s)
        cut = close_utc - timedelta(seconds=self.limits.margin_s)
        timing = _new_timing(selection, post_utc, close_utc, cut, test)
        timing["login_ok_utc"] = _iso(self._login_ok)
        t = _Try(selection, stake_yen, test, post_utc, close_utc, cut, timing)
        reason = self._guard(selection, stake_yen, test)
        if reason is not None:
            return self._finish(t, REFUSED, reason)
        armed = is_armed(self.day, now=self.clock.now())
        wrong = self._fill(t, selection.horse_no)
        ended = (REFUSED, wrong) if wrong is not None else self._poll(t, read_board)
        if ended is not None:
            self._cancel()
            return self._finish(t, *ended)
        reason = self._unclickable(t)
        if not armed:  # paper: the armed path up to the click, then cancelled
            self._cancel()
            return self._finish(t, PAPER, reason)
        if reason is not None:
            self._cancel()
            return self._finish(t, CANCELLED, reason)
        reason = self._guard(t.selection, stake_yen, test)
        if reason is None and not is_armed(self.day, now=self.clock.now()):
            reason = "the day's arming expired"
        if reason is not None:
            self._cancel()
            return self._finish(t, REFUSED, reason)
        return self._submit(t)

    def _submit(self, t: _Try) -> Attempt:
        """The intent, then the click: ``prepared`` and ``submitting`` in the bet log, the clock
        checked once more (past D: no click, ``rejected``, the reservation released), the click,
        the receipt, the history. 即PAT refusing the purchase (``PatRejected``) is ``rejected``,
        the slip cancelled; anything else trips the kill switch and is ``unconfirmed``. Nothing is
        retried. An interrupt (Ctrl-C) after the click is logged unconfirmed, then raised."""
        selection, timing = t.selection, t.timing
        written = None
        try:
            for intent in (PREPARED, SUBMITTING):
                self._log().record(self._bet(selection, t.stake, t.test, intent))
        except Exception as exc:
            written = type(exc).__name__
        if written is not None:
            self._cancel()
            raise PatError(
                f"{selection.race_id}: the intent was not written ({written}): nothing submitted"
            ) from None
        if self.clock.now() > t.cut:
            self._cancel()
            return self._finish(t, REJECTED, f"not clicked: the cutoff {_iso(t.cut)} passed")
        receipt, failure, interrupted = None, None, None
        timing["submit_utc"] = _iso(self.clock.now())
        try:
            receipt = str(self.driver.submit())
            timing["receipt_utc"] = _iso(self.clock.now())
            history = self.driver.history()
            timing["history_utc"] = _iso(self.clock.now())
            if not self._confirmed(selection, t.stake, receipt, history):
                failure = f"投票内容照会 does not show 受付番号 {receipt} as submitted"
        except PatRejected as exc:
            if receipt is None:  # refused outright at the click: no receipt, no money moved
                self._cancel()
                return self._finish(t, REJECTED, str(exc) or "即PAT refused the purchase")
            failure = f"投票内容照会 raised {type(exc).__name__}"
        except Exception as exc:
            step = "the submit" if receipt is None else "投票内容照会"
            failure = f"{step} raised {type(exc).__name__}"
        except BaseException as exc:  # money may have moved: recorded before it goes on
            failure, interrupted = f"interrupted ({type(exc).__name__}) after the click", exc
        if failure is None:
            return self._finish(t, PLACED, None, receipt)
        self._trip(selection.race_id, failure)
        result = self._finish(t, UNCONFIRMED, failure, receipt)
        if interrupted is not None:
            raise interrupted
        return result

    # -------------------------------------------------- 5-pool basket execution (#1372)

    def _basket_bet(
        self, ticket: Any, decision: str, test: bool, outcome: str, *, placed_utc: str | None = None
    ) -> dict[str, Any]:
        return {
            "race_id": ticket.race_id,
            "pool": ticket.pool,
            "combination": basket_to_log_combination(ticket.combination),
            "stake_yen": int(ticket.stake_yen),
            "placed_utc": placed_utc or _iso(self.clock.now()),
            "source": PLACER,
            "test": bool(test),
            "attempt": outcome,
            "decision": decision,
        }

    def _guard_basket(self, tickets: Sequence[Any], decision: str, test: bool) -> str | None:
        if not tickets:
            return "the basket holds no tickets"
        if self._killed():
            return f"the kill switch {kill_switch_path(self.day).name} is set"
        limits = self.limits
        rids = {t.race_id for t in tickets}
        if len(rids) != 1:
            return f"a basket must belong to a single race, got {sorted(rids)}"
        if not test and decision not in limits.whitelist:
            return f"the option {decision!r} is not on the owner's placer_whitelist"

        seen_in_basket: set[tuple[str, str, str, str]] = set()
        total_basket_yen = 0
        for t in tickets:
            if t.pool not in limits.pools:
                return f"pool {t.pool!r} is not authorized in placer_pools {limits.pools}"
            s_yen = int(t.stake_yen)
            total_basket_yen += s_yen
            if test:
                if s_yen != limits.test_stake_yen:
                    return f"the stake ¥{s_yen} is not the test stake ¥{limits.test_stake_yen}"
            elif limits.flat_stake_yen is not None:
                if s_yen != limits.flat_stake_yen:
                    return f"the stake ¥{s_yen} is not the flat stake ¥{limits.flat_stake_yen}"
            else:
                bad_unit = _stake_refusal(s_yen)
                if bad_unit is not None:
                    return f"the stake ¥{s_yen} {bad_unit}"
                if s_yen < limits.min_stake_yen:
                    return f"the stake ¥{s_yen} is below the ¥{limits.min_stake_yen} minimum stake"
                if limits.max_stake_yen is not None and s_yen > limits.max_stake_yen:
                    return f"the stake ¥{s_yen} exceeds the ¥{limits.max_stake_yen} maximum stake"
            b_key = (t.race_id, t.pool, basket_to_log_combination(t.combination), decision)
            if b_key in seen_in_basket:
                return f"duplicate ticket in basket: {b_key}"
            seen_in_basket.add(b_key)

        records = self._log().read()
        staked = sum(stake_deltas(records))
        if limits.day_cap_yen is not None and staked + total_basket_yen > limits.day_cap_yen:
            return (
                f"¥{staked} staked today + ¥{total_basket_yen} is past the "
                f"¥{limits.day_cap_yen} day cap"
            )
        if test:
            tests = self._tests_submitted(records)
            if tests + len(tickets) > limits.max_tests_per_day:
                return f"{tests} test bets were submitted today, the most a day takes"
        for b_key in seen_in_basket:
            if any(
                r.get("source") == PLACER
                and r.get("attempt") in SUBMITTED
                and submission_key(r) == b_key
                for r in records
            ):
                return "a bet of the same race, pool, combination and decision was submitted today"
        return None

    def _finish_basket(
        self,
        tickets: Sequence[Any],
        *,
        decision: str,
        test: bool,
        timing: dict[str, Any],
        outcome: str,
        reason: str | None = None,
        receipt: str | None = None,
    ) -> BasketAttempt:
        race_id = str(tickets[0].race_id) if tickets else ""
        total_yen = sum(int(t.stake_yen) for t in tickets)
        timing.update(outcome=outcome, reason=reason, receipt_no=receipt, total_yen=total_yen)
        self.last_basket_timing = dict(timing)
        try:
            path = timing_path(self.day)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(timing, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("the basket timing line of %s was not written: %s", race_id, exc)
        stamp_iso = (
            timing["receipt_utc"]
            if (outcome in (PLACED, UNCONFIRMED) and timing.get("receipt_utc"))
            else _iso(self.clock.now())
        )
        note = "; ".join(x for x in (reason, receipt and f"受付番号 {receipt}") if x)
        for t in tickets:
            bet = self._basket_bet(t, decision, test, outcome, placed_utc=stamp_iso)
            if note:
                bet["note"] = note
            self._log().record(bet)
        log.info("%s basket (%d lines, ¥%d): %s", race_id, len(tickets), total_yen, outcome)
        return BasketAttempt(
            race_id=race_id,
            tickets=tuple(tickets),
            total_yen=total_yen,
            outcome=outcome,
            reason=reason,
            receipt_no=receipt,
        )

    def _confirmed_basket(
        self, tickets: Sequence[Any], receipt: str, history: Sequence[Purchase]
    ) -> bool:
        mine = Counter(
            (p.race_id, p.pool, str(p.combination).strip(), int(p.stake_yen))
            for p in history
            if str(p.receipt_no or "").strip() == receipt.strip()
        )
        want = Counter(
            (t.race_id, t.pool, basket_to_log_combination(t.combination), int(t.stake_yen))
            for t in tickets
        )
        return mine == want

    def attempt_basket(
        self,
        tickets: Sequence[BasketTicket],
        *,
        post_utc: datetime,
        decision: str = "playbook_v4",
        test: bool = False,
        cutoff_utc: datetime | None = None,
        card_already_open: bool = False,
    ) -> BasketAttempt:
        """Execute a multi-pool 1..K ticket basket (`WIN`, `PLACE`, `BRACKET_QUINELLA`,
        `QUINELLA`, `TRIO`) for one race under full D19 guardrails (paper when unarmed; durable
        `prepared` + `submitting` intent, single cart `submit()`, and full-basket `投票内容照会`
        verification when armed)."""
        if post_utc.utcoffset() is None:
            raise ValueError(f"post_utc must be aware: {post_utc!r}")
        tk_tuple = tuple(tickets)
        if not tk_tuple:
            raise PatError("attempt_basket requires at least one BasketTicket")
        for t in tk_tuple:
            why = _refusal(self._basket_bet(t, decision, test, REFUSED), self.day)
            if why is not None:
                raise PatError(f"not a bet of the {self.day.isoformat()} bet log: it {why}")

        race_id = tk_tuple[0].race_id
        total_yen = sum(int(t.stake_yen) for t in tk_tuple)
        close_utc = post_utc - timedelta(seconds=self.limits.close_s)
        cut = (
            close_utc - timedelta(seconds=self.limits.margin_s)
            if cutoff_utc is None
            else cutoff_utc.astimezone(UTC)
        )
        if cut >= close_utc:
            cut = close_utc - timedelta(seconds=2.0)
        timing: dict[str, Any] = {
            "race_id": race_id,
            "basket_lines": [
                {"pool": t.pool, "combination": t.combination, "stake_yen": t.stake_yen}
                for t in tk_tuple
            ],
            "decision": decision,
            "test": bool(test),
            "outcome": None,
            "reason": None,
            "receipt_no": None,
            "post_utc": _iso(post_utc),
            "close_utc": _iso(close_utc),
            "cutoff_utc": _iso(cut),
            "login_ok_utc": _iso(self._login_ok),
            "prefill_start_utc": None,
            "slip_ready_utc": None,
            "submit_utc": None,
            "receipt_utc": None,
            "history_utc": None,
        }

        lock_ctx = nullcontext() if self._holds_day_lock else _acquire_placer_lock(self.day)
        with lock_ctx:
            now_0 = self.clock.now()
            armed = is_armed(self.day, now=now_0)
            if armed and self.limits.paper_only_whitelist:
                self.limits = _effective_disk_limits(self.day, now=now_0)

            reason = self._guard_basket(tk_tuple, decision, test)
            if reason is not None:
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=REFUSED,
                    reason=reason,
                )

            shown, failure = None, None
            try:
                self._login()
                timing["login_ok_utc"] = _iso(self._login_ok)
                start = self.clock.now()
                timing["prefill_start_utc"] = _iso(start)
                reuse_open_card = (
                    card_already_open
                    and getattr(self.driver, "_card_open", True)
                    and getattr(self.driver, "_race_id", None) == race_id
                )
                if not reuse_open_card:
                    self.driver.open_race_card(race_id)
                for tk in tk_tuple:
                    self.driver.fill_basket_ticket(tk)
                shown = self.driver.reach_basket_confirm(total_yen)
                timing["slip_ready_utc"] = _iso(self.clock.now())
            except PatError as exc:
                failure = str(exc)
            except Exception as exc:
                failure = f"the basket was not filled ({type(exc).__name__})"
            if failure is not None:
                if self._login_ok is not None:
                    self._cancel()
                self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=REFUSED,
                    reason=failure,
                )
                raise PatError(f"{race_id}: {failure}") from None

            wrong = _basket_mismatch(shown, tk_tuple, close_utc=close_utc)
            if wrong is not None:
                self._cancel()
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=REFUSED,
                    reason=wrong,
                )

            late_reason = (
                f"the cutoff {_iso(cut)} passed before the click"
                if self.clock.now() > cut
                else None
            )
            armed_at_confirm = is_armed(self.day, now=self.clock.now())
            if not armed and not armed_at_confirm:
                self._cancel()
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=PAPER,
                    reason=late_reason,
                )
            if not armed and armed_at_confirm:
                if self.limits.paper_only_whitelist:
                    self.limits = _effective_disk_limits(self.day, now=self.clock.now())
            if late_reason is not None:
                self._cancel()
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=CANCELLED,
                    reason=late_reason,
                )

            if self.limits.paper_only_whitelist:
                self.limits = _effective_disk_limits(self.day, now=self.clock.now())
            reason = self._guard_basket(tk_tuple, decision, test)
            if reason is None and not is_armed(self.day, now=self.clock.now()):
                reason = "the day's arming expired"
            if reason is not None:
                self._cancel()
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=REFUSED,
                    reason=reason,
                )

            written = None
            try:
                for intent in (PREPARED, SUBMITTING):
                    for tk in tk_tuple:
                        self._log().record(self._basket_bet(tk, decision, test, intent))
            except Exception as exc:
                written = type(exc).__name__
            if written is not None:
                self._cancel()
                raise PatError(
                    f"{race_id}: the basket intent was not written ({written}): nothing submitted"
                ) from None

            if self.clock.now() > cut:
                self._cancel()
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=REJECTED,
                    reason=f"not clicked: the cutoff {_iso(cut)} passed",
                )

            receipt, sub_failure, interrupted = None, None, None
            timing["submit_utc"] = _iso(self.clock.now())
            try:
                receipt = str(self.driver.submit())
                timing["receipt_utc"] = _iso(self.clock.now())
                history = self.driver.history()
                timing["history_utc"] = _iso(self.clock.now())
                if not self._confirmed_basket(tk_tuple, receipt, history):
                    sub_failure = (
                        f"投票内容照会 does not show all {len(tk_tuple)} "
                        f"lines of 受付番号 {receipt}"
                    )
            except PatRejected as exc:
                if receipt is None:
                    self._cancel()
                    return self._finish_basket(
                        tk_tuple,
                        decision=decision,
                        test=test,
                        timing=timing,
                        outcome=REJECTED,
                        reason=str(exc) or "即PAT refused the purchase",
                    )
                sub_failure = f"投票内容照会 raised {type(exc).__name__}"
            except Exception as exc:
                step = "the submit" if receipt is None else "投票内容照会"
                sub_failure = f"{step} raised {type(exc).__name__}"
            except BaseException as exc:
                sub_failure, interrupted = (
                    f"interrupted ({type(exc).__name__}) after the click",
                    exc,
                )

            if sub_failure is None:
                return self._finish_basket(
                    tk_tuple,
                    decision=decision,
                    test=test,
                    timing=timing,
                    outcome=PLACED,
                    reason=None,
                    receipt=receipt,
                )
            self._trip(race_id, sub_failure)
            res_unconf = self._finish_basket(
                tk_tuple,
                decision=decision,
                test=test,
                timing=timing,
                outcome=UNCONFIRMED,
                reason=sub_failure,
                receipt=receipt,
            )
            if interrupted is not None:
                raise interrupted
            return res_unconf

    def _open_submissions(self, records: list[dict]) -> list[dict]:
        """The day's open submissions, each its key's last submission line: a ``submitting`` with
        no outcome after it, or an ``unconfirmed`` not reconciled."""
        last: dict[tuple, dict] = {}
        for record in records:
            if record.get("source") == PLACER and record.get("attempt") in SUBMITTED:
                last[submission_key(record)] = record
        return [r for r in last.values() if r["attempt"] in (SUBMITTING, UNCONFIRMED)]

    def _reconcile(self) -> None:
        """Each open submission against 投票内容照会, before anything is placed: a read of the
        site, never a submit, so it runs under the kill switch too. Exactly one entry of its race,
        pool, horse and stake that no placed line claims (and under its 受付番号, when one was
        recorded) gives a ``placed`` line. Otherwise it stays reserved: a bare ``submitting`` gets
        an ``unconfirmed`` line and trips the kill switch; an ``unconfirmed`` is left as it is.
        Nothing is retried."""
        records = self._log().read()
        pending = self._open_submissions(records)
        if not pending:
            return
        self._login()
        try:
            history = list(self.driver.history())
        except Exception as exc:  # unread: nothing is reconciled, every one stays reserved
            log.warning("投票内容照会 was not read (%s): nothing reconciled", type(exc).__name__)
            history = []
        claimed_entries: Counter[tuple[str, str, str, int, str]] = Counter()
        for r in records:
            if r.get("source") == PLACER and r.get("attempt") == PLACED:
                for receipt_r in _receipts(r.get("note")):
                    claimed_entries[
                        (
                            str(r["race_id"]),
                            str(r["pool"]),
                            str(r["combination"]).strip(),
                            int(r["stake_yen"]),
                            str(receipt_r).strip(),
                        )
                    ] += 1
        history_counts: Counter[tuple[str, str, str, int, str]] = Counter(
            (
                str(p.race_id),
                str(p.pool),
                str(p.combination).strip(),
                int(p.stake_yen),
                str(p.receipt_no or "").strip(),
            )
            for p in history
        )
        tripped = None
        for line in pending:
            receipts = _receipts(line.get("note"))
            want = (
                str(line["race_id"]),
                str(line["pool"]),
                str(line["combination"]).strip(),
                int(line["stake_yen"]),
            )
            unclaimed_receipts: list[str] = []
            total_unclaimed = 0
            for (r_id, pl_n, cmb, stk, rec_no), h_cnt in history_counts.items():
                if (r_id, pl_n, cmb, stk) != want:
                    continue
                if receipts and rec_no not in receipts:
                    continue
                rem = h_cnt - claimed_entries[(r_id, pl_n, cmb, stk, rec_no)]
                if rem > 0:
                    unclaimed_receipts.append(rec_no)
                    total_unclaimed += rem
            if total_unclaimed == 1 and len(receipts) <= 1:
                receipt = unclaimed_receipts[0]
                claimed_entries[(*want, receipt)] += 1
                note = f"reconciled from 投票内容照会; 受付番号 {receipt}"
                self._log().record({**self._again(line, PLACED), "note": note})
                log.info("%s: reconciled as placed (受付番号 %s)", line["race_id"], receipt)
            elif line["attempt"] == SUBMITTING:
                why = (
                    f"not reconciled: 投票内容照会 shows {total_unclaimed} unclaimed entries of it"
                )
                self._log().record({**self._again(line, UNCONFIRMED), "note": why})
                tripped = (line["race_id"], why)
        if tripped is not None:
            self._trip(*tripped)

    def run(
        self,
        races: Mapping[str, datetime],
        *,
        board_for: Callable[[str], Callable[[], Board]],
        flag_source: Callable[[str], int | None],
    ) -> list[Attempt]:
        """Reconcile the day's open submissions (``_reconcile``, under the kill switch too), log
        in once, then walk ``races`` ({race_id: post_utc}) in post order: at each race's T-3 read
        its board, pick the flagged runner or the favourite and attempt it at the test stake.
        Stops at the kill switch, after the day's max test bets submitted, or after as many paper
        attempts on an unarmed day."""
        results: list[Attempt] = []
        self._reconcile()
        if self._killed():
            log.warning(
                "the kill switch %s is set: nothing is attempted", kill_switch_path(self.day)
            )
            return results
        most = self.limits.max_tests_per_day
        self._login()
        for race_id, post_utc in sorted(races.items(), key=lambda item: (item[1], item[0])):
            if self._killed() or self._tests_submitted() >= most:
                break
            if sum(1 for r in results if r.outcome == PAPER) >= most:
                break
            if self.clock.now() > post_utc - POLL_FROM:
                continue  # too late to fill a slip before the final minute
            self._sleep_until(post_utc - PICK_BEFORE)
            if self._killed():
                break
            read_board = board_for(race_id)
            try:
                board = read_board()
            except Exception as exc:
                log.warning("%s: its odds page was not read (%s): skipped", race_id, exc)
                continue
            selection = select_test_bet(race_id, board, flag_source)
            if selection is None:
                log.warning("%s: no Win price on its board: skipped", race_id)
                continue
            results.append(
                self.attempt(
                    selection,
                    post_utc=post_utc,
                    read_board=read_board,
                    stake_yen=self.limits.test_stake_yen,
                    test=True,
                )
            )
        return results


# ---------------------------------------------------------------- the browser driver

# The real 即PAT's address and every selector the driver uses, in one place. The first alternative
# of each selector is the synthetic site's (tests/fixtures/synthetic/pat/, the `local` test); the
# others are the real 即PAT's, UNVERIFIED guesses from public write-ups until the owner's
# `pat check` confirms them (docs/specs/pat-placer.md). A mismatch is fixed here. The login and the
# menu's title alternatives were verified by the owner's `pat check` on 2026-12-04 (#1156).
PAT_BASE_URL = "https://www.ipat.jra.go.jp/"
TIMEOUT_MS = 20_000
SELECTORS: dict[str, str] = {
    "inet_id": 'input[name="inetid"]',
    "inet_id_next": 'button:has-text("ログイン"), a:has-text("ログイン"), a[title="ログイン"]',
    "subscriber_no": 'input[name="subscriber_no"], input[name="i"]',
    "pin": 'input[name="pin"], input[name="p"]',
    "pars": 'input[name="pars"], input[name="r"]',
    "member_next": (
        'button:has-text("ログイン"), a:has-text("ネット投票メニューへ"), '
        'button:has-text("ネット投票メニューへ"), a[title*="ネット投票メニュー"], '
        'a[title="ログイン"]'
    ),
    "notice_ok": 'button:has-text("OK")',  # an お知らせ page after the login, when shown
    "menu_bet": (
        'a:has-text("通常投票"), button:has-text("通常投票"), [title*="出馬表から馬を選択"]'
    ),
    "menu_history": (
        'a:has-text("投票内容照会"), button:has-text("投票内容照会"), [title*="投票履歴を確認"], '
        'a:has-text("投票履歴"), button:has-text("投票履歴")'
    ),
    "home": (
        'a:has-text("メニューへ"), button:has-text("メニューへ"), '
        'a:has-text("トップ"), button:has-text("トップ"), '
        'a:has-text("投票メニュー"), button:has-text("投票メニュー")'
    ),
    "venue_select": 'select[name="venue"], select[ng-model="vm.cSelectedCourseId"]',
    "venue_button": 'button:has-text("{venue}")',  # 中山（土）
    "race_select": 'select[name="race"], select[ng-model="vm.oSelectedJgRn"]',
    "race_button": "button",  # the one whose text matches RACE_TEXT
    "pool_select": 'select[name="pool"], select#bet-basic-type',
    "horse_input": 'input[name="horse"]',
    "horse_check": 'label[for="no{horse}"], label[for="racer{horse}"]',
    "amount_yen": 'input[name="amount"]',  # in yen
    "amount_units": 'input[ng-model="vm.nUnit"]',  # in units of ¥100
    "set": 'button:has-text("セット"), button:text-is("セット")',  # fill() tries SET_EXACT first
    "finish": 'button:has-text("入力終了")',
    "total_input": 'input[name="total"], input[ng-model="vm.cAmountTotal"]',
    "purchase": 'button:has-text("購入する")',
    "purchase_ok": 'button:has-text("OK")',
    "cancel": (
        'a:has-text("全て削除"), button:has-text("全て削除"), '
        'button:has-text("一括削除"), button:has-text("全削除"), button:has-text("すべて削除"), '
        'button:has-text("一括取消"), button:has-text("全取消"), button:has-text("取消")'
    ),
}
# A page's shape for a failed step (#1156, the owner's second patch, run on the real 即PAT on
# 2026-12-04): its title, path, each input and select but a type=hidden one as type:name|ng-model
# with (hidden) when not shown, the body's text from 300 characters before its first 合計 to 200
# after, the text of each table row holding 締切時刻 (a purchase list's line: the innermost such
# row, at most 5 of 300 characters), each visible link's or button's text and title, each frame's
# name or src; no value. A cut never splits a run of letters and digits, so a credential the page
# echoes is whole, for ``_scrub`` to mask, or left out.
PAGE_SHAPE_JS = r"""() => {
  const w = /[0-9A-Za-z]/;
  const clip = (s, n) => {
    s = s || ''; let e = Math.min(n, s.length);
    while (e > 0 && e < s.length && w.test(s[e - 1]) && w.test(s[e])) e--;
    return s.slice(0, e);
  };
  const t = (document.body ? document.body.innerText : '').replace(/\s+/g, ' ');
  const k = t.indexOf('合計');
  let lo = Math.max(0, k - 300), hi = Math.min(t.length, k + 200);
  while (lo > 0 && lo < hi && w.test(t[lo - 1]) && w.test(t[lo])) lo++;
  while (hi > lo && hi < t.length && w.test(t[hi - 1]) && w.test(t[hi])) hi--;
  return {t: document.title, u: location.pathname,
    i: [...document.querySelectorAll('input,select')].filter(e => e.type !== 'hidden')
      .map(e => (e.type||'') + ':' + (e.name||e.id||'?') + '|' + (e.getAttribute('ng-model')||'')
        + (e.offsetParent ? '' : '(hidden)')),
    x: k < 0 ? 'no 合計' : t.slice(lo, hi),
    r: [...document.querySelectorAll('tr')].filter(e => (e.innerText||'').includes('締切時刻')
        && ![...e.querySelectorAll('tr')].some(d => (d.innerText||'').includes('締切時刻')))
      .map(e => clip(e.innerText.replace(/\s+/g, ' ').trim(), 300)).slice(0, 5),
    a: [...document.querySelectorAll('a,button')].filter(e => e.offsetParent !== null)
      .map(e => e.tagName[0] + ':' + clip((e.innerText||'').replace(/\s+/g,' ').trim(), 16)
        + '|' + clip(e.title, 16)).slice(0,45),
    f: [...document.querySelectorAll('iframe,frame')].map(f => f.name || f.src)};
}"""
# The row of horse n's racer{n} checkbox as HTML, for a failed fill (#1156, the owner's patch).
HORSE_ROW_JS = r"""(n) => {
  const e = document.getElementById('racer' + n)
    || document.querySelector('[name="racer' + n + '"]');
  if (!e) return 'no racer element';
  const r = e.closest('tr') || e.parentElement.parentElement;
  return r.outerHTML.replace(/\s+/g, ' ').slice(0, 20000);
}"""
ROW_CHARS = 1200  # a failed fill's row, at most, once masked
DIALOG_CHARS = 200  # the last JavaScript dialog's message, at most
# 通常投票's notice (no deposit yet: 「入金指示」を行ってください), when shown, before the card: the
# owner's wait, verified on 2026-12-04 (#1156); paid in full when no notice shows.
PROCEED = 'button:has-text("このまま進む")'
NOTICE_WAIT_MS = 4_000
SET_EXACT = 'button:text-is("セット")'  # セット, never the disabled 展開セット that comes first
SET_CLICK_MS = 3_000  # then an in-page click
# The purchase list's line (#1156, the owner's screenshot of 2026-12-04): its stake an input showing
# the units of ¥100 followed by 00円 (`1` is ¥100), its horse in the row's text after the 式別.
# UNVERIFIED on the real 即PAT: the input's name and ng-model are unknown, so it is matched by its
# place, a visible input whose next text is 00円 in a table row (its nearest) holding 締切時刻,
# never by an invented name; the 合計金額入力 input, outside the row, is left out, and so is the
# card's own stake input (vm.nUnit, in a row followed by 00円 too) when the list shows over the
# card. The race, 単勝 and the horse are read from that row's text alone (#1156, the round-2
# review). The horse's place in the row is a guess too.
LINE_STAKE = (
    "xpath=//tr//input[not(@type='hidden')][not(@ng-model='vm.cAmountTotal')]"
    "[not(@name='total')][not(@ng-model='vm.nUnit')][ancestor::tr[1][contains(., '締切時刻')]]"
    "[starts-with(normalize-space(following::text()[normalize-space()][1]), '00円')]"
)
WIN_LABEL = "単勝"
LINE_HORSE = re.compile(rf"{WIN_LABEL}\s*([0-9]{{1,2}})(?![0-9])")
RACE_TEXT = r"(?<![0-9]){race}R"
# 合計金額 then the total in yen: 合計金額 100円, or 合計金額： 100円 with a full-width colon on the
# real purchase list (#1156).
TOTAL_SHOWN = re.compile(r"合計金額\s*[：:]?\s*([0-9,]+)\s*円")
# The confirm screen's horse and stake (#1146), read from its text: 馬番 then the number, 金額 (not
# 合計金額) then the yen. The synthetic site's layout; on the real 即PAT an UNVERIFIED guess until
# the owner's `pat check` shows them read back. A value not found, or found twice with different
# values, reads as None, which never matches the bet: the slip is cancelled, nothing submitted.
HORSE_SHOWN = re.compile(r"馬番\D{0,12}?([0-9]{1,2})(?![0-9])")
STAKE_SHOWN = re.compile(r"(?<!合計)金額[^0-9\n]{0,12}([0-9][0-9,]*)")
RECEIPT_SHOWN = re.compile(r"受付番号\D{0,12}?([0-9]+)")
# The purchase list's 締切時刻 (#1158), as the owner's real-site session showed it on 2026-12-04
# (`締切時刻：09:59`): JST HH:MM on the race day, either colon full-width or ASCII.
CLOSE_SHOWN = re.compile(r"締切時刻\s*[：:]\s*([0-9]{1,2})\s*[：:]\s*([0-9]{2})(?![0-9])")
UNIT_YEN = 100


def _first_line(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0][:200]}" if lines else type(exc).__name__


def _clip(text: str, n: int) -> str:
    """``text`` cut to at most ``n`` characters, never inside a run of letters and digits: a
    credential in it stays whole, for ``_scrub`` to mask, or is left out."""
    if len(text) <= n:
        return text
    head = text[:n]
    return re.sub(r"[0-9A-Za-z]+$", "", head) if re.match(r"[0-9A-Za-z]", text[n]) else head


def _venue_and_race(race_id: str) -> tuple[str, int]:
    match = re.fullmatch(r"jra:[0-9]{4}-[0-9]{2}-[0-9]{2}:([A-Z]+):([0-9]{2})", race_id)
    if match is None:
        raise PatError(f"not a race of a venue: {race_id!r}")
    return match.group(1), int(match.group(2))


def _venue_names() -> dict[str, str]:
    return {code: str(v["name"]) for code, v in load_country_yaml(COUNTRY, "jra")["venues"].items()}


def _one_number(pattern: re.Pattern, text: str) -> int | None:
    """The one number ``pattern`` finds in ``text``; None when it finds none, or two that differ."""
    found = {int(value.replace(",", "")) for value in pattern.findall(text)}
    return found.pop() if len(found) == 1 else None


def _close_shown(text: str, day: date) -> datetime | None:
    """The one 締切時刻 in ``text`` (``CLOSE_SHOWN``, JST on ``day``) as an aware UTC instant; None
    when none is shown, two differ, or it is no time of day."""
    found = {(int(hour), int(minute)) for hour, minute in CLOSE_SHOWN.findall(text)}
    if len(found) != 1:
        return None
    hour, minute = found.pop()
    try:
        return datetime(day.year, day.month, day.day, hour, minute, tzinfo=JST).astimezone(UTC)
    except ValueError:
        return None


def parse_history(text: str, day: date) -> list[Purchase]:
    """Parse 1..K bets per 受付番号 block from 投票内容照会 across all 5 wired pools (`単勝`,
    `複勝`, `枠連`, `馬連`, `３連複` / `3連複` / `三連複`), falling back to single-bet Win block
    matching on synthetic multi-line Win fixtures."""
    codes = {name: code for code, name in _venue_names().items()}
    trio_re = re.compile(
        r"(?:３連複|3連複|三連複)\s*([0-9]{1,2})\s*[-－,～~]\s*([0-9]{1,2})\s*[-－,～~]\s*([0-9]{1,2})(?![0-9])"
    )
    pair_re = re.compile(r"(枠連|馬連)\s*([0-9]{1,2})\s*[-－,～~]\s*([0-9]{1,2})(?![0-9])")
    single_re = re.compile(r"(単勝|複勝)\s*([0-9]{1,2})(?![0-9])")
    yen_re = re.compile(r"([0-9][0-9,]*)円")

    out: list[Purchase] = []
    for block in re.split(r"(?=受付番号)", text):
        receipt_m = RECEIPT_SHOWN.match(block)
        if not receipt_m:
            continue
        rec_no = receipt_m.group(1)
        block_venue = next((code for name, code in codes.items() if name in block), None)
        block_race = re.search(r"(?<![0-9])([0-9]{1,2})R", block)

        line_matches: list[Purchase] = []
        for raw_ln in block.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            stake_m = yen_re.search(ln)
            if stake_m is None:
                continue
            stake_val = int(stake_m.group(1).replace(",", ""))
            ln_venue = next((code for name, code in codes.items() if name in ln), block_venue)
            ln_race_m = re.search(r"(?<![0-9])([0-9]{1,2})R", ln) or block_race
            if ln_venue is None or ln_race_m is None:
                continue
            rid_ln = capture.race_id(day, ln_venue, int(ln_race_m.group(1)))

            mt = trio_re.search(ln)
            if mt is not None:
                try:
                    canon_t = _canonical_basket_combination(
                        "TRIO", f"{mt.group(1)}-{mt.group(2)}-{mt.group(3)}"
                    )
                except PatError:
                    continue
                line_matches.append(
                    Purchase(rid_ln, "TRIO", basket_to_log_combination(canon_t), stake_val, rec_no)
                )
                continue

            mp = pair_re.search(ln)
            if mp is not None:
                p_code = LABEL_TO_POOL[mp.group(1)]
                try:
                    canon_p = _canonical_basket_combination(p_code, f"{mp.group(2)}-{mp.group(3)}")
                except PatError:
                    continue
                line_matches.append(
                    Purchase(rid_ln, p_code, basket_to_log_combination(canon_p), stake_val, rec_no)
                )
                continue

            ms = single_re.search(ln)
            if ms is not None:
                p_code_s = LABEL_TO_POOL[ms.group(1)]
                try:
                    canon_s = _canonical_basket_combination(p_code_s, ms.group(2))
                except PatError:
                    continue
                line_matches.append(Purchase(rid_ln, p_code_s, canon_s, stake_val, rec_no))

        if line_matches:
            out.extend(line_matches)
            continue

        # Fallback for multi-line synthetic Win blocks where 単勝, 馬番 N, and 円 span lines
        horse = re.search(rf"{WIN_LABEL}\D{{0,20}}?([0-9]{{1,2}})(?![0-9])", block)
        stake = yen_re.search(block)
        if block_venue and block_race and horse and stake:
            out.append(
                Purchase(
                    race_id=capture.race_id(day, block_venue, int(block_race.group(1))),
                    pool=POOL,
                    combination=str(int(horse.group(1))),
                    stake_yen=int(stake.group(1).replace(",", "")),
                    receipt_no=rec_no,
                )
            )
    return out


class PlaywrightDriver:
    """The 即PAT site in a Chromium driven by Playwright, headed by default so the owner can
    watch; a context manager. No tracing, video or screenshot. A failed step raises a PatError
    naming the step and the page's shape (the login's: its exception type and the step it stopped
    at), every credential masked: the login's credentials are kept for that until ``close``."""

    def __init__(self, base_url: str = PAT_BASE_URL, *, headless: bool = False):
        self.base_url = base_url
        self.headless = headless
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._accept_dialogs = False
        self._race_id: str | None = None
        self._card_open = False
        self._receipt: str | None = None
        self._credentials: Credentials | None = None  # from the login to close, for masking
        self._last_dialog: str | None = None

    def __enter__(self) -> PlaywrightDriver:
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        failure = None
        try:
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            context = self._browser.new_context(locale="ja-JP", timezone_id="Asia/Tokyo")
            self._page = context.new_page()
        except Exception as exc:
            failure = _first_line(exc)
        if failure is not None:
            self.close()
            raise PatError(
                f"Chromium did not start ({failure}): `uv run playwright install chromium`"
            )
        self._page.set_default_timeout(TIMEOUT_MS)
        self._page.on("dialog", self._dialog)
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        browser, playwright = self._browser, self._playwright
        self._browser = self._playwright = self._page = None
        self._credentials = self._last_dialog = None
        if browser is not None:
            browser.close()
        if playwright is not None:
            playwright.stop()

    def _dialog(self, dialog: Any) -> None:
        """A JavaScript dialog is accepted only during a submit or a cancel, else dismissed. Its
        message is kept for a failed step's page shape (masked there)."""
        self._last_dialog = _clip(str(dialog.message or ""), DIALOG_CHARS)
        if self._accept_dialogs:
            dialog.accept()
        else:
            dialog.dismiss()

    def _mask(self, text: str) -> str:
        return text if self._credentials is None else _scrub(text, self._credentials)

    def _step(self, name: str, action: Callable[[], Any], *, secret: bool = False) -> Any:
        """Run a step; a failure is a PatError naming it, and for any step but the login
        (``secret``) the page as it stood, every credential masked."""
        if self._page is None:
            raise PatError(f"即PAT {name}: the browser is not open (use the driver in a with)")
        failure = None
        try:
            return action()
        except PatError:
            raise
        except Exception as exc:
            failure = type(exc).__name__ if secret else _first_line(exc)
        if not secret:
            failure = self._mask(f"{failure}; page: {self._page_shape()}")
        raise PatError(f"即PAT {name} failed: {failure}") from None

    def _on(self, key: str, **fmt: Any) -> Any:
        return self._page.locator(SELECTORS[key].format(**fmt) if fmt else SELECTORS[key])

    def _shown(self, key: str, **fmt: Any) -> Any:
        """``key``'s visible elements only: the real pages hold hidden OK, 取消 and メニューへ."""
        selector = SELECTORS[key].format(**fmt) if fmt else SELECTORS[key]
        return self._page.locator(f"{selector} >> visible=true")

    def _first_of(self, first: str, second: str, **fmt: Any) -> bool:
        """Wait for either selector; whether the first is the one on the page."""
        either = f"{SELECTORS[first].format(**fmt)}, {SELECTORS[second].format(**fmt)}"
        self._page.locator(f"{either} >> visible=true").first.wait_for(state="visible")
        return self._on(first, **fmt).count() > 0

    def _to_menu(self) -> None:
        self._card_open = False
        if self._on("menu_bet").count() == 0 and self._on("home").count() > 0:
            self._on("home").first.click()
        self._page.locator(f"{SELECTORS['menu_bet']} >> visible=true").first.wait_for(
            state="visible"
        )

    def _page_shape(self) -> str:
        """The page as it stands (PAGE_SHAPE_JS) and the last JavaScript dialog's message: never
        an input's value, and every credential the page echoes masked (a frame's src without its
        query). Withheld when the driver holds no credentials to mask it with."""
        credentials = self._credentials
        if credentials is None:
            return "(withheld: no credentials to mask it with)"
        try:
            info = self._page.evaluate(PAGE_SHAPE_JS)

            def hide(text: Any) -> str:
                return _scrub(str(text), credentials)

            alert = None if self._last_dialog is None else hide(self._last_dialog)
            inputs = [hide(x) for x in info["i"]]
            rows = [hide(x) for x in info.get("r", [])]  # a shape without rows shows none
            links = [hide(x) for x in info["a"]]
            frames = [hide(re.split(r"[?#]", str(x))[0]) for x in info["f"]]
            return (
                f"title={hide(info['t'])!r} path={hide(info['u'])} alert={alert!r} "
                f"inputs={inputs} text={hide(info['x'])!r} rows={rows} links={links} "
                f"frames={frames}"
            )
        except Exception as exc:
            return f"(page unreadable: {type(exc).__name__})"

    def login(self, credentials: Credentials) -> None:
        self._credentials = credentials
        stage = ["open"]

        def go() -> None:
            page = self._page
            page.goto(self.base_url)
            stage[0] = "INET-ID field"
            self._on("inet_id").first.fill(credentials.inet_id)
            stage[0] = "INET-ID login button"
            self._on("inet_id_next").first.click()
            stage[0] = "subscriber-number field"
            self._on("subscriber_no").first.fill(credentials.subscriber_no)
            stage[0] = "PIN field"
            self._on("pin").first.fill(credentials.pin)
            stage[0] = "P-ARS field"
            self._on("pars").first.fill(credentials.pars)
            stage[0] = "member login button"
            self._on("member_next").first.click()
            stage[0] = "menu or notice after login"
            if not self._first_of("menu_bet", "notice_ok"):
                self._on("notice_ok").first.click()
            stage[0] = "menu (通常投票)"
            self._page.locator(f"{SELECTORS['menu_bet']} >> visible=true").first.wait_for(
                state="visible"
            )

        failure = None
        try:
            self._step("login", go, secret=True)
        except PatError as exc:
            shape = self._page_shape()
            failure = _scrub(f"{exc} at the {stage[0]}; page: {shape}", credentials)
        if failure is not None:  # raised here, so no exception is chained to it
            raise PatError(failure) from None

    def open_win_slip(self, race_id: str) -> None:
        venue, race = _venue_and_race(race_id)
        name = _venue_names()[venue]

        def go() -> None:
            _open_card_on_page(self._page, venue_name=name, race_no=race)
            _select_pool_on_page(self._page, "WIN")

        self._step(f"open the Win slip of {race_id}", go)
        self._race_id = race_id
        self._card_open = True

    def fill(self, horse_no: int, stake_yen: int) -> None:
        """Select the horse, enter the stake and press セット (the owner's second patch, run on the
        real 即PAT on 2026-12-04): on the real card the horse is a hidden ``racer{n}`` checkbox in
        its label under a cover, clicked in-page and checked to have stayed checked. A failure
        names the stage it stopped at and the horse's row as HTML, every credential masked."""
        name = f"fill horse {horse_no}, ¥{stake_yen}"
        stage = ["start"]

        def go() -> None:
            stage[0] = "horse"
            box = self._page.locator(f'input[type="checkbox"][name="racer{horse_no}"]')
            field = self._page.locator(
                f"{SELECTORS['horse_input']}, {SELECTORS['horse_check'].format(horse=horse_no)}"
                " >> visible=true"
            )
            box.or_(field).first.wait_for(state="attached")  # whichever the slip has
            if box.count() > 0:
                if not box.first.is_checked():
                    box.first.evaluate("e => e.click()")  # in-page: the cover takes a pointer
                if not box.first.is_checked():
                    raise PatError(f"即PAT {name} failed: the horse's box did not stay checked")
            elif self._first_of("horse_input", "horse_check", horse=horse_no):
                self._shown("horse_input").first.fill(str(horse_no))
            else:
                self._shown("horse_check", horse=horse_no).first.click()
            stage[0] = "amount"
            if self._first_of("amount_yen", "amount_units"):
                self._shown("amount_yen").first.fill(str(stake_yen))
            else:
                self._shown("amount_units").first.fill(str(stake_yen // UNIT_YEN))
            stage[0] = "set (セット)"
            if self._on("set").count() == 0:  # a slip without セット (the synthetic one)
                return
            exact = self._page.locator(f"{SET_EXACT} >> visible=true")
            target = exact.first if exact.count() > 0 else self._shown("set").first
            try:
                target.click(timeout=SET_CLICK_MS)
            except Exception:
                target.evaluate("e => e.click()")

        failure = None
        try:
            self._step(name, go)
        except PatError as exc:
            failure = self._mask(f"{exc} [at {stage[0]}] row: {self._horse_row(horse_no)}")
        if failure is not None:  # raised here, so no exception is chained to it
            raise PatError(failure) from None

    def _horse_row(self, horse_no: int) -> str:
        """Horse ``horse_no``'s row as HTML, masked, at most ROW_CHARS characters."""
        if self._credentials is None:
            return "(withheld: no credentials to mask it with)"
        try:
            row = str(self._page.evaluate(HORSE_ROW_JS, horse_no))
        except Exception as exc:
            return type(exc).__name__
        return self._mask(row)[:ROW_CHARS]

    def reach_confirm(self, total_yen: int) -> ConfirmShown:
        """Press 入力終了, enter the total and read back what the confirm screen shows: the race
        (its venue name and race number on the screen), 単勝, the horse, the stake, the
        合計金額 and the 締切時刻 on the race day (#1158). On the real purchase list
        (購入予定リスト) the race, 単勝, the horse and the 締切時刻 are read from the line's own
        row and the stake from its input (``LINE_STAKE``), never from the page around it (a card
        under the list shows every venue and race); else (the synthetic confirm screen) all from
        the screen's text. A field not read is None, which the placer never takes for the bet."""
        race_id = self._race_id or ""
        venue, race = _venue_and_race(race_id)
        name = _venue_names()[venue]
        day = date.fromisoformat(race_id.split(":")[1])

        def go() -> ConfirmShown:
            self._on("finish").first.click()
            self._on("total_input").first.wait_for(state="visible")
            body = self._page.locator("body")
            body.filter(has_text=TOTAL_SHOWN).wait_for()
            text = body.inner_text()
            line = self._page.locator(f"{LINE_STAKE} >> visible=true")
            if line.count() == 0:  # the confirm screen's text: 馬番 and 金額
                where = text
                horse, stake = _one_number(HORSE_SHOWN, text), _one_number(STAKE_SHOWN, text)
            else:  # the line's own row, never the page around it
                where, horse, stake = self._line_bet(line)
            race_shown = re.search(RACE_TEXT.format(race=race), where) is not None
            self._on("total_input").first.fill(str(total_yen))
            return ConfirmShown(
                race_id=race_id if name in where and race_shown else None,
                pool=POOL if WIN_LABEL in where else None,
                horse_no=horse,
                stake_yen=stake,
                total_yen=_one_number(TOTAL_SHOWN, text),
                close_utc=_close_shown(where, day),
            )

        return self._step("reach the confirm screen", go)

    def _line_bet(self, line: Any) -> tuple[str, int | None, int | None]:
        """The purchase list's one line: (its row's text; its horse, from that text after 単勝
        with any inline 締切時刻：HH:MM stripped; its stake in yen, from the row's input in units
        of ¥100). More than one line is never the bet: no text, no horse, no stake."""
        if line.count() != 1:
            return "", None, None
        units = line.first.input_value().strip()
        row = line.first.locator("xpath=ancestor::tr[1]").inner_text()
        row_clean = CLOSE_SHOWN.sub(" ", row)
        stake = int(units) * UNIT_YEN if units.isdecimal() else None
        return row, _one_number(LINE_HORSE, row_clean), stake

    def submit(self) -> str:
        def go() -> str:
            self._accept_dialogs = True
            try:
                self._shown("purchase").first.click()  # never a hidden 購入する earlier
                receipt = self._page.locator("body").filter(has_text=RECEIPT_SHOWN)
                ok = self._shown("purchase_ok").first  # never a hidden OK earlier in the page
                receipt.or_(ok).first.wait_for(state="visible")
                if receipt.count() == 0 and ok.is_visible():  # the in-page modal's OK
                    ok.click()
                    receipt.wait_for(state="visible")
                self._receipt = RECEIPT_SHOWN.search(receipt.inner_text()).group(1)
                return self._receipt
            finally:
                self._accept_dialogs = False

        self._receipt = None
        out_rec = self._step("submit", go)
        self._card_open = False
        _STAGED_LINES_BY_PAGE[id(self._page)] = 0
        return out_rec

    def cancel(self) -> None:
        def go() -> None:
            self._accept_dialogs = True
            try:
                _cancel_purchase_list_on_page(self._page)
            finally:
                self._accept_dialogs = False

        self._step("cancel", go)
        self._card_open = _is_real_ipat_card(self._page)

    def history(self) -> list[Purchase]:
        day = date.fromisoformat(self._race_id.split(":")[1]) if self._race_id else None

        def go() -> list[Purchase]:
            self._to_menu()
            self._on("menu_history").first.click()
            self._page.wait_for_load_state("networkidle")
            body = self._page.locator("body")
            if self._receipt:  # the list may load after the page: wait for the last receipt
                try:
                    body.filter(has_text=self._receipt).wait_for(state="visible")
                except Exception:  # read what is shown: a missing entry reads unconfirmed
                    log.warning("投票内容照会 did not show 受付番号 %s in time", self._receipt)
            text = body.inner_text()
            self._to_menu()
            return parse_history(text, day or datetime.now(JST).date())

        return self._step("read 投票内容照会", go)

    def open_race_card(self, race_id: str) -> None:
        venue, race = _venue_and_race(race_id)
        name = _venue_names()[venue]

        def go() -> None:
            _open_card_on_page(self._page, venue_name=name, race_no=race)

        self._step(f"open race card {race_id}", go)
        self._race_id = race_id
        self._card_open = True

    def fill_basket_ticket(self, ticket: BasketTicket) -> None:
        self._step(
            f"fill {ticket.pool} {ticket.combination} ¥{ticket.stake_yen}",
            lambda: _fill_ticket_on_page(self._page, ticket),
        )

    def reach_basket_confirm(self, total_yen: int) -> BasketShown:
        race_id = self._race_id or ""
        day = (
            date.fromisoformat(race_id.split(":")[1])
            if race_id.count(":") >= 3
            else datetime.now(JST).date()
        )
        return self._step(
            "reach basket confirm screen",
            lambda: _reach_basket_confirm_on_page(self._page, total_yen, day),
        )


# ---------------------------------------------------------------- the commands

pat_app = typer.Typer(
    no_args_is_help=True,
    help="The 即PAT placer (#1111): paper unless the owner arms the day; docs/specs/pat-placer.md.",
)
EXIT_REFUSED = 2
DAY_HELP = "The race day, YYYY-MM-DD (its JST date)."


def _day(value: str | None) -> date:
    if value is None:
        return datetime.now(JST).date()
    try:
        return date.fromisoformat(value)
    except ValueError:
        typer.echo(f"--day {value!r} is not a YYYY-MM-DD date", err=True)
        raise typer.Exit(EXIT_REFUSED) from None


def _fail(exc: Exception) -> None:
    typer.echo(f"stopped: {exc}", err=True)
    raise typer.Exit(EXIT_REFUSED)


@pat_app.command("arm")
def arm_command(
    day: Annotated[str, typer.Option("--day", help=DAY_HELP)],
    allow: Annotated[
        list[str] | None,
        typer.Option(
            "--allow",
            help="Owner-authorized decision option ID(s) for this day only (e.g. playbook_v4).",
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", help="Arm without the prompt (for remote/SSH).")
    ] = False,
) -> None:
    """Arm a race day for real submissions until the end of its JST day (local or remote phone)."""
    race_day = _day(day)
    allow_list = [a.strip() for a in (allow or []) if a.strip()]
    if not yes:
        typer.confirm(
            f"Arm {race_day.isoformat()}: `pat playbook` / `pat run` will submit real 即PAT bets?",
            abort=True,
        )
    try:
        path = arm_day(race_day, now=datetime.now(UTC), whitelist=allow_list)
        stop = kill_switch_path(race_day)
    except (PatError, OSError, RuntimeError) as exc:
        _fail(exc)
    wl_note = f" (allowed: {', '.join(allow_list)})" if allow_list else ""
    typer.echo(f"armed {race_day.isoformat()}{wl_note} until the end of its JST day: {path}")
    typer.echo(
        f"to revert to paper mode: horsetrack japan bets pat disarm --day {race_day.isoformat()}"
    )
    typer.echo(f"to stop every submission that day: touch {stop}")


@pat_app.command("disarm")
def disarm_command(
    day: Annotated[str, typer.Option("--day", help=DAY_HELP)],
) -> None:
    """Disarm a race day back to paper mode without setting the permanent day kill switch."""
    race_day = _day(day)
    try:
        path, existed = disarm_day(race_day)
    except (PatError, OSError, RuntimeError) as exc:
        _fail(exc)
    state = "disarmed (reverted to paper mode)" if existed else "already unarmed (paper mode)"
    typer.echo(f"{race_day.isoformat()}: {state} ({path})")


@pat_app.command("run")
def run_command(
    day: Annotated[str, typer.Option("--day", help=DAY_HELP)],
    venue: Annotated[
        list[str] | None,
        typer.Option(
            "--venue", help="A venue code (NAK, HSN, ...); repeat it. Default: every one."
        ),
    ] = None,
    headless: Annotated[bool, typer.Option("--headless", help="Hide the browser.")] = False,
) -> None:
    """Walk the day's races in post order and attempt a test bet on each (paper unless armed),
    until the day's test bets are submitted or the kill switch is set."""
    from horsetrack.countries.japan.logger.log_day import make_fetcher

    race_day = _day(day)
    try:
        placer = Placer(race_day, driver=None, clock=SystemClock())
        with make_fetcher() as fetcher:
            venues = [v.upper() for v in venue or capture.discover_venues(fetcher, race_day)]
            races = {
                capture.race_id(race_day, v, no): post
                for v in venues
                for no, post in capture.read_post_times(fetcher, race_day, v).items()
            }
            mode = (
                "ARMED: real submissions" if is_armed(race_day, now=placer.clock.now()) else "paper"
            )
            typer.echo(f"{race_day.isoformat()}: {len(races)} races at {', '.join(venues)}; {mode}")
            typer.echo(f"to stop: touch {kill_switch_path(race_day)}")
            with PlaywrightDriver(PAT_BASE_URL, headless=headless) as driver:
                placer.driver = driver
                results = placer.run(
                    races,
                    board_for=lambda rid: jra_win_board(fetcher, race_day, *_venue_and_race(rid)),
                    flag_source=lambda rid: None,  # no live watch-and-confirm feed yet
                )
    except (PatError, OSError, RuntimeError, ValueError) as exc:
        _fail(exc)
    for result in results:
        extra = f" ({result.reason})" if result.reason else ""
        typer.echo(f"{result.race_id} horse {result.horse_no}: {result.outcome}{extra}")


def _hold(driver: PlaywrightDriver, clock: Clock, hold: int) -> None:
    """`pat check --hold N`: leave the browser to the owner for N seconds, then print the page."""
    if hold:
        typer.echo(f"holding {hold} s: the browser is yours", err=True)
        clock.sleep(hold)  # the owner looks; this command never clicks 購入する
        typer.echo(f"page after the hold: {driver._page_shape()}", err=True)


@pat_app.command("check")
def check_command(
    venue: Annotated[
        str | None, typer.Option("--venue", help="A venue code with a race on sale.")
    ] = None,
    race: Annotated[int | None, typer.Option("--race", help="The race number.")] = None,
    day: Annotated[str | None, typer.Option("--day", help=DAY_HELP + " Default: today.")] = None,
    horse: Annotated[int, typer.Option("--horse", help="The horse number.")] = 1,
    headless: Annotated[bool, typer.Option("--headless", help="Hide the browser.")] = False,
    hold: Annotated[
        int,
        typer.Option(
            "--hold",
            help="The owner's diagnostic: when the confirm screen cannot be read or is not the "
            "bet, keep the browser open this many seconds for the owner, then print the page. "
            "Never buys.",
        ),
    ] = 0,
) -> None:
    """Paper check of the real 即PAT: log in, with --venue and --race fill a ¥100 Win slip to the
    confirm screen and cancel it, then read 投票内容照会. Never submits."""
    race_day = _day(day)
    clock = SystemClock()
    try:
        limits = load_placer_limits()
        credentials = read_credentials()
        with PlaywrightDriver(PAT_BASE_URL, headless=headless) as driver:
            start = clock.now()
            driver.login(credentials)
            del credentials
            typer.echo(f"login ok in {_seconds(start, clock.now()):.1f} s")
            if venue is not None and race is not None:
                rid = capture.race_id(race_day, venue.upper(), race)
                start = clock.now()
                driver.open_win_slip(rid)
                driver.fill(horse, limits.test_stake_yen)
                try:
                    shown = driver.reach_confirm(limits.test_stake_yen)
                except PatError as exc:
                    if hold:
                        typer.echo(str(exc), err=True)
                        _hold(driver, clock, hold)
                    raise
                typer.echo(
                    f"{rid} horse {horse}: the confirm screen shows {shown.race_id} {shown.pool} "
                    f"horse {shown.horse_no}, ¥{shown.stake_yen}, total ¥{shown.total_yen} "
                    f"in {_seconds(start, clock.now()):.1f} s"
                )
                wrong = _mismatch(shown, rid, horse, limits.test_stake_yen)
                if wrong is None:
                    typer.echo("the confirm screen is the bet")
                else:  # a field not read, or not the bet's, is an error with the page (#1156)
                    typer.echo(f"{wrong}; page: {driver._page_shape()}", err=True)
                    _hold(driver, clock, hold)
                close = shown.close_utc  # printed only: `pat check` knows no post time (#1158)
                read = "not read" if close is None else f"{close.astimezone(JST):%H:%M} JST"
                typer.echo(f"締切時刻 {read}")
                driver.cancel()
                typer.echo("cancelled: nothing submitted")
                if wrong is not None:
                    raise PatError("the confirm screen is not the bet")
            entries = driver.history()
            typer.echo(f"投票内容照会: {len(entries)} Win bets read")
            for p in entries:
                typer.echo(f"  {p.receipt_no} {p.race_id} {p.pool} {p.combination} ¥{p.stake_yen}")
    except (PatError, OSError, RuntimeError, ValueError) as exc:
        _fail(exc)


def _figure(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}s"


@pat_app.command("timing")
def timing_command(day: Annotated[str, typer.Option("--day", help=DAY_HELP)]) -> None:
    """Each attempt's latencies: the decision board's stamp to seen, seen to submit, submit to
    receipt, the receipt's margin left before 即PAT's close C, and the board's age at the cutoff."""
    race_day = _day(day)
    try:
        path = timing_path(race_day)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    except (PatError, OSError, RuntimeError) as exc:
        _fail(exc)
    if not lines:
        typer.echo(f"{race_day.isoformat()}: no attempt timed")
        return
    typer.echo(
        "race, outcome: stamp->seen, seen->submit, submit->receipt, margin to the close C, "
        "board age at the cutoff D"
    )
    for line in lines:
        record = json.loads(line)
        got = timing_latencies(record)
        typer.echo(
            f"{record.get('race_id')} {record.get('outcome')}: "
            + ", ".join(_figure(got[key]) for key in got)
        )


# ---------------------------------------------------------------- dual deadlines & 1Hz sentinel

BENCH_POOLS: tuple[str, ...] = ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA", "TRIO")
SENTINEL_TIER1_POOLS: tuple[str, ...] = ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")
POOL_LABELS: dict[str, str] = {
    "WIN": "単勝",
    "PLACE": "複勝",
    "BRACKET_QUINELLA": "枠連",
    "QUINELLA": "馬連",
    "TRIO": "３連複",
}
POOL_LABEL_ALIASES: dict[str, tuple[str, ...]] = {
    "WIN": ("単勝",),
    "PLACE": ("複勝",),
    "BRACKET_QUINELLA": ("枠連",),
    "QUINELLA": ("馬連",),
    "TRIO": ("３連複", "3連複", "三連複"),
}
LABEL_TO_POOL: dict[str, str] = {
    alias: pool for pool, aliases in POOL_LABEL_ALIASES.items() for alias in aliases
}
METHOD_SELECT = 'select#bet-basic-method, select#bet-method-type, select[name="method"]'
NORMAL_METHOD_LABEL = "通常"

_SELECT_VENUE_OPTION_JS = r"""(venueName) => {
  const sel = document.querySelector('select[ng-model="vm.cSelectedCourseId"]')
    || document.querySelector('select[name="venue"]');
  if (!sel) return false;
  const target = String(venueName || '').trim();
  let chosen = null;
  for (const opt of sel.options) {
    const lbl = String(opt.label || opt.textContent || '').trim();
    if (lbl === target) { chosen = opt; break; }
    if (!chosen && (lbl.startsWith(target) || lbl.includes(target))) chosen = opt;
  }
  if (!chosen) return false;
  if (sel.value !== chosen.value) {
    sel.value = chosen.value;
    sel.dispatchEvent(new Event('change', { bubbles: true }));
  }
  return true;
}"""

_SELECT_RACE_OPTION_JS = r"""(raceNo) => {
  const sel = document.querySelector('select[ng-model="vm.oSelectedJgRn"]')
    || document.querySelector('select[name="race"]');
  if (!sel) return false;
  const rx = new RegExp('(?:^|[^0-9])' + Number(raceNo) + 'R(?:[^0-9]|$)');
  for (const opt of sel.options) {
    const lbl = String(opt.label || opt.textContent || '').trim();
    if (rx.test(lbl)) {
      if (sel.value !== opt.value) {
        sel.value = opt.value;
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      }
      return true;
    }
  }
  return false;
}"""

_CLEAR_PURCHASE_LIST_JS = r"""() => {
  const vis = (el) => Boolean(el && el.offsetParent !== null && !el.disabled);
  const meta = (el) => [
    el.innerText || '',
    el.title || '',
    el.value || '',
    el.getAttribute('ng-click') || '',
    el.className || ''
  ].join(' ');
  const isBuy = (el) => /購入|buy|submitOrder|sendVote/i.test(meta(el));
  const isClearMoneyOnly = (el) => /金額をクリア/i.test(meta(el));
  const controls = [...document.querySelectorAll('button, a, input[type="button"]')].filter(
    (el) => vis(el) && !isBuy(el) && !isClearMoneyOnly(el)
  );
  const bulk = controls.find((el) =>
    /全て削除|一括削除|全削除|すべて削除|全件削除|一括取消|全取消|allDel|delAll|removeAll/i.test(meta(el))
  );
  if (bulk) {
    bulk.click();
    return 'bulk';
  }
  const exactCancel = controls.find((el) => (el.innerText || '').trim() === '取消');
  if (exactCancel) {
    exactCancel.click();
    return 'cancel';
  }
  const rows = [...document.querySelectorAll('tr')].filter(
    (tr) => vis(tr) && (tr.innerText || '').includes('締切時刻')
      && ![...tr.querySelectorAll('tr')].some((d) => (d.innerText || '').includes('締切時刻'))
  );
  for (const tr of rows) {
    const rowBtns = [...tr.querySelectorAll('button, a, input[type="button"]')].filter(
      (el) => vis(el) && !isBuy(el)
    );
    const delBtn = rowBtns.find((el) =>
      /この投票内容を削除|削除|取消|×|del|remove/i.test(meta(el))
    );
    if (delBtn) {
      delBtn.click();
      return 'row';
    }
  }
  return '';
}"""

_CLOSE_PURCHASE_MODAL_JS = r"""() => {
  const vis = (el) => Boolean(el && el.offsetParent !== null && !el.disabled);
  const meta = (el) => [
    el.innerText || '',
    el.title || '',
    el.value || '',
    el.getAttribute('ng-click') || ''
  ].join(' ');
  const isBuy = (el) => /購入|buy|submitOrder|sendVote/i.test(meta(el));
  const controls = [...document.querySelectorAll('button, a, input[type="button"]')].filter(
    (el) => vis(el) && !isBuy(el)
  );
  const btn = controls.find((el) =>
    /買い目を追加|入力を続ける|入力画面|閉じる|戻る|キャンセル|closeModal|hideList|backToVote/i.test(meta(el))
  );
  if (btn) {
    btn.click();
    return true;
  }
  return false;
}"""

_SELECT_METHOD_OPTION_JS = r"""(wantLabel) => {
  const sel = document.querySelector('select#bet-basic-method')
    || document.querySelector('select#bet-method-type')
    || document.querySelector('select[name="method"]');
  if (!sel) return false;
  const target = String(wantLabel || '').trim();
  for (const opt of sel.options) {
    const lbl = String(opt.label || opt.textContent || '').trim();
    if (lbl === target || lbl.startsWith(target)) {
      if (sel.value !== opt.value) {
        sel.value = opt.value;
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      }
      return true;
    }
  }
  return false;
}"""

_SELECT_POOL_OPTION_JS = r"""(aliases) => {
  const sel = document.querySelector('select#bet-basic-type')
    || document.querySelector('select[name="pool"]');
  if (!sel) return false;
  const want = new Set(aliases.map(s => String(s).trim()));
  for (const opt of sel.options) {
    const lbl = String(opt.label || opt.textContent || '').trim();
    if (want.has(lbl)) {
      if (sel.value !== opt.value) {
        sel.value = opt.value;
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      }
      return true;
    }
  }
  return false;
}"""

_CLEAR_BOXES_JS = r"""() => {
  for (const el of document.querySelectorAll('input[type="checkbox"]')) {
    if (el.disabled) continue;
    const m = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '') + ' ' + (el.id || '');
    if (/bBasicFlg|bIntlFlg|bWIN5Flg|bMulti|\breleased\b/i.test(m)) continue;
    const rxSel =
      /oaHorseNoSelect|oaWakuNoSelect|oaFrameNoSelect|racer|horse|waku|frame|bracket|\bno[0-9]/i;
    if (!rxSel.test(m)) continue;
    if (el.checked) el.click();
  }
}"""

_TRIO_SELECT_JS = r"""(args) => {
  const [a, b, c] = args;
  const isSelBox = (el) => {
    if (el.disabled) return false;
    const m = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '') + ' ' + (el.id || '');
    if (/bBasicFlg|bIntlFlg|bWIN5Flg|bMulti|\breleased\b/i.test(m)) return false;
    const rxSel =
      /oaHorseNoSelect|oaWakuNoSelect|oaFrameNoSelect|racer|horse|waku|frame|bracket|\bno[0-9]/i;
    return rxSel.test(m);
  };
  const boxes = [...document.querySelectorAll('input[type="checkbox"]')].filter(isSelBox);
  for (const el of boxes) {
    if (el.checked) el.click();
  }
  const numOf = (el, colIdx) => {
    if (typeof window !== 'undefined' && window.angular) {
      try {
        const sc = window.angular.element(el).scope();
        const r = sc && sc.racer;
        if (r && r.horseNum != null && !Number.isNaN(Number(r.horseNum))) {
          return Number(r.horseNum);
        }
      } catch (_e) {}
    }
    const src = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '') + ' ' + (el.id || '');
    const mBracket = src.match(/\[([0-9]{1,2})\]/);
    if (mBracket) return Number(mBracket[1]);
    if (colIdx) {
      const mCol = (el.name || el.id || '').match(
        new RegExp(`^(?:racer|horse|col)${colIdx}_?([0-9]{1,2})$`, 'i')
      );
      if (mCol) return Number(mCol[1]);
    }
    const mTail = (el.name || el.id || '').match(/([0-9]{1,2})$/);
    return mTail ? Number(mTail[1]) : -1;
  };
  const colOf = (k) => boxes.filter((el) => {
    const m = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '');
    return new RegExp(`horse${k}|racer${k}_|col${k}`, 'i').test(m);
  });
  const c1 = colOf(1), c2 = colOf(2), c3 = colOf(3);
  if (c1.length > 0 && c2.length > 0 && c3.length > 0) {
    const e1 = c1.find((el) => numOf(el, 1) === a);
    const e2 = c2.find((el) => numOf(el, 2) === b);
    const e3 = c3.find((el) => numOf(el, 3) === c);
    if (!e1 || !e2 || !e3) return { ok: false, stage: 'three_col_not_found' };
    e1.click();
    e2.click();
    e3.click();
    return { ok: Boolean(e1.checked && e2.checked && e3.checked), stage: 'three_col' };
  }
  const byNum = (n) =>
    boxes.find((el) => el.name === `racer${n}`) ||
    boxes.find((el) => numOf(el) === n);
  const ea = byNum(a), eb = byNum(b), ec = byNum(c);
  if (!ea || !eb || !ec) return { ok: false, stage: 'single_col_not_found' };
  ea.click();
  eb.click();
  ec.click();
  return { ok: Boolean(ea.checked && eb.checked && ec.checked), stage: 'single_col' };
}"""

_PAIR_SELECT_JS = r"""(args) => {
  const [a, b, isWaku] = args;
  const isSelBox = (el) => {
    if (el.disabled) return false;
    const m = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '') + ' ' + (el.id || '');
    if (/bBasicFlg|bIntlFlg|bWIN5Flg|bMulti|\breleased\b/i.test(m)) return false;
    const rxSel =
      /oaHorseNoSelect|oaWakuNoSelect|oaFrameNoSelect|racer|horse|waku|frame|bracket|\bno[0-9]/i;
    return rxSel.test(m);
  };
  const boxes = [...document.querySelectorAll('input[type="checkbox"]')].filter(isSelBox);
  for (const el of boxes) {
    if (el.checked) el.click();
  }
  const numOf = (el, colIdx) => {
    if (typeof window !== 'undefined' && window.angular) {
      try {
        const sc = window.angular.element(el).scope();
        const r = sc && sc.racer;
        if (r) {
          const v = isWaku ? (r.stallNum ?? r.horseNum) : (r.horseNum ?? r.stallNum);
          if (v != null && !Number.isNaN(Number(v))) return Number(v);
        }
      } catch (_e) {}
    }
    const src = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '') + ' ' + (el.id || '');
    const mBracket = src.match(/\[([0-9]{1,2})\]/);
    if (mBracket) return Number(mBracket[1]);
    if (colIdx) {
      const mCol = (el.name || el.id || '').match(
        new RegExp(`^(?:racer|waku|frame|bracket|horse|col)${colIdx}_?([0-9]{1,2})$`, 'i')
      );
      if (mCol) return Number(mCol[1]);
    }
    const mTail = (el.name || el.id || '').match(/([0-9]{1,2})$/);
    return mTail ? Number(mTail[1]) : -1;
  };
  const col1 = boxes.filter((el) => {
    const m = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '');
    return isWaku
      ? /waku1|frame1|bracket1|horse1|racer1_|col1/i.test(m)
      : /horse1|racer1_|col1/i.test(m);
  });
  const col2 = boxes.filter((el) => {
    const m = (el.getAttribute('ng-model') || '') + ' ' + (el.name || '');
    return isWaku
      ? /waku2|frame2|bracket2|horse2|racer2_|col2/i.test(m)
      : /horse2|racer2_|col2/i.test(m);
  });
  if (col1.length > 0 && col2.length > 0) {
    const e1 = col1.find((el) => numOf(el, 1) === a);
    const e2 = col2.find((el) => numOf(el, 2) === b);
    if (!e1 || !e2) return { ok: false, stage: 'two_col_not_found' };
    e1.click();
    e2.click();
    return { ok: Boolean(e1.checked && e2.checked), stage: 'two_col' };
  }
  const byNum = (n) =>
    boxes.find((el) => el.name === `waku${n}` || el.name === `racer${n}`) ||
    boxes.find((el) => numOf(el) === n);
  if (a === b) {
    const matches = boxes.filter((el) => numOf(el) === a);
    if (matches.length >= 2) {
      matches[0].click();
      matches[1].click();
      return { ok: Boolean(matches[0].checked && matches[1].checked), stage: 'dup_rows' };
    }
    return { ok: false, stage: 'same_bracket_requires_two_columns' };
  }
  const ea = byNum(a);
  const eb = byNum(b);
  if (!ea || !eb) return { ok: false, stage: 'single_col_not_found' };
  ea.click();
  eb.click();
  return { ok: Boolean(ea.checked && eb.checked), stage: 'single_col' };
}"""


@dataclass(frozen=True)
class DualDeadlines:
    """Dual deadlines relative to 即PAT close C = post - close_s:
    - fire_deadline_utc (D_fire): latest instant a frozen basket may initiate purchase confirmation.
    - refill_deadline_utc (D_refill): latest instant a basket mutation/refill may start, stepped
      back from D_fire (never directly from C) so the subsequent fire budget remains intact."""

    close_utc: datetime
    fire_deadline_utc: datetime
    refill_deadline_utc: datetime


def compute_dual_deadlines(
    post_utc: datetime,
    *,
    close_s: float = 60.0,
    margin_s: float = 20.0,
    fire_s: float = 0.0,
    refill_s: float = 0.0,
    safety_s: float = 0.0,
) -> DualDeadlines:
    if post_utc.utcoffset() is None:
        raise ValueError(f"post_utc must be aware: {post_utc!r}")
    if close_s <= 0 or min(margin_s, fire_s, refill_s, safety_s) < 0:
        raise ValueError("close_s must be > 0 and margin_s/fire_s/refill_s/safety_s must be >= 0")
    close_utc = post_utc - timedelta(seconds=float(close_s))
    fire_budget_s = max(float(margin_s), float(fire_s) + float(safety_s))
    fire_deadline_utc = close_utc - timedelta(seconds=fire_budget_s)
    refill_deadline_utc = fire_deadline_utc - timedelta(seconds=float(refill_s))
    return DualDeadlines(
        close_utc=close_utc.astimezone(UTC),
        fire_deadline_utc=fire_deadline_utc.astimezone(UTC),
        refill_deadline_utc=refill_deadline_utc.astimezone(UTC),
    )


@dataclass(frozen=True)
class MultiPoolBoard:
    """Synchronized 4-pool JRA official board snapshot read via 1Hz 単勝・複勝 sentinel polling."""

    stamp_utc: datetime | None
    rows: tuple[dict[str, Any], ...]
    requests: int
    pair_refreshed: bool
    all_pools_ready: bool = True


def _pool_stamps_by_pool(
    rows: Sequence[Mapping[str, Any]],
    pools: Sequence[str],
    race_date: date,
) -> dict[str, datetime]:
    by_pool: dict[str, datetime] = {}
    for row in rows:
        pool = str(row.get("pool") or "")
        if pool not in pools or row.get("combination") == op.POOL_TOTAL:
            continue
        raw_st = row.get("source_update_utc")
        st_utc: datetime | None = None
        if isinstance(raw_st, datetime):
            st_utc = raw_st.astimezone(UTC) if raw_st.utcoffset() is not None else None
        elif isinstance(raw_st, str):
            st_utc = _instant(raw_st)
        if st_utc is None and row.get("page_state"):
            loc = op.local_clock(race_date, str(row["page_state"]))
            st_utc = None if loc is None else loc.astimezone(UTC)
        if st_utc is not None:
            prev = by_pool.get(pool)
            if prev is None or st_utc > prev:
                by_pool[pool] = st_utc
    return by_pool


def _min_pool_stamp(
    rows: Sequence[Mapping[str, Any]],
    pools: Sequence[str],
    race_date: date,
) -> datetime | None:
    by_pool = _pool_stamps_by_pool(rows, pools, race_date)
    if not pools or any(p not in by_pool for p in pools):
        return None
    return min(by_pool[p] for p in pools)


def jra_multipool_sentinel(
    fetcher: Fetcher,
    race_date: date,
    venue: str,
    race_no: int,
    *,
    pools: Sequence[str] = SENTINEL_TIER1_POOLS,
) -> Callable[[], MultiPoolBoard]:
    """Rate-limited 4-pool JRA reader for ``(race_date, venue, race_no)``:
    - Cold start fetches ``(WIN, PLACE, BRACKET_QUINELLA, QUINELLA)`` and caches JRADB page cnames.
    - Subsequent 1Hz ticks fetch ONLY ``(WIN, PLACE)`` (1 HTTP request on the 単勝・複勝 page).
    - Whenever the 単勝・複勝 minute stamp advances (or if a pair pool lagged or was missing on the
      previous tick), immediately fetches ``(BRACKET_QUINELLA, QUINELLA)`` (+2 requests) and returns
      the combined rows with ``all_pools_ready=True`` ONLY when every required pool has a valid
      timestamped board."""
    target_pools = tuple(pools)
    wp_pools = tuple(p for p in target_pools if p in ("WIN", "PLACE")) or ("WIN", "PLACE")
    pair_pools = tuple(p for p in target_pools if p not in ("WIN", "PLACE"))
    links: dict[tuple[date, str, int], dict[str, op.Link]] = {}
    cached_pairs: list[dict[str, Any]] = []
    state: dict[str, datetime | None] = {"wp_stamp": None, "pair_stamp": None}

    def read() -> MultiPoolBoard:
        if not cached_pairs and state["wp_stamp"] is None:
            cap_all = capture.capture_meeting(
                fetcher,
                race_date,
                venue,
                target_pools,
                races=[race_no],
                links=links,
                raw_pages="none",
            )
            wp_rows = [r for r in cap_all.rows if r.get("pool") in wp_pools]
            pair_rows = [r for r in cap_all.rows if r.get("pool") in pair_pools]
            cached_pairs[:] = pair_rows
            state["wp_stamp"] = _min_pool_stamp(wp_rows, wp_pools, race_date)
            state["pair_stamp"] = (
                _min_pool_stamp(pair_rows, pair_pools, race_date)
                if pair_pools
                else state["wp_stamp"]
            )
            stamps_map = _pool_stamps_by_pool(cap_all.rows, target_pools, race_date)
            all_ready = bool(target_pools) and all(p in stamps_map for p in target_pools)
            eff_stamp = (
                min(stamps_map[p] for p in target_pools)
                if all_ready
                else (min(stamps_map.values()) if stamps_map else None)
            )
            return MultiPoolBoard(
                stamp_utc=eff_stamp,
                rows=tuple(cap_all.rows),
                requests=cap_all.requests,
                pair_refreshed=True,
                all_pools_ready=all_ready,
            )

        cap_wp = capture.capture_meeting(
            fetcher,
            race_date,
            venue,
            wp_pools,
            races=[race_no],
            links=links,
            raw_pages="none",
        )
        wp_stamp = _min_pool_stamp(cap_wp.rows, wp_pools, race_date)
        prev_wp = state["wp_stamp"]
        prev_pair = state["pair_stamp"]
        need_pairs = bool(pair_pools) and (
            not cached_pairs
            or prev_pair is None
            or (wp_stamp is not None and (prev_wp is None or wp_stamp > prev_wp))
            or (wp_stamp is not None and prev_pair < wp_stamp)
        )
        total_reqs = cap_wp.requests
        refreshed = False
        if need_pairs:
            cap_pairs = capture.capture_meeting(
                fetcher,
                race_date,
                venue,
                pair_pools,
                races=[race_no],
                links=links,
                raw_pages="none",
            )
            cached_pairs[:] = list(cap_pairs.rows)
            state["pair_stamp"] = _min_pool_stamp(cached_pairs, pair_pools, race_date)
            total_reqs += cap_pairs.requests
            refreshed = True
        state["wp_stamp"] = wp_stamp
        combined_rows = tuple([*cap_wp.rows, *cached_pairs])
        stamps_map = _pool_stamps_by_pool(combined_rows, target_pools, race_date)
        all_ready = bool(target_pools) and all(p in stamps_map for p in target_pools)
        eff_stamp = (
            min(stamps_map[p] for p in target_pools)
            if all_ready
            else (min(stamps_map.values()) if stamps_map else None)
        )
        return MultiPoolBoard(
            stamp_utc=eff_stamp,
            rows=combined_rows,
            requests=total_reqs,
            pair_refreshed=refreshed,
            all_pools_ready=all_ready,
        )

    return read


# ---------------------------------------------------------------- 4-pool basket & paper benchmark


def basket_to_log_combination(combination: str) -> str:
    """Convert canonical PAT basket hyphen notation (`'3-7-12'`) to `BetLog` store comma notation
    (`'3,7,12'`)."""
    return str(combination).strip().replace("-", ",")


def _canonical_basket_combination(pool: str, raw: str) -> str:
    if pool not in POOL_LABELS:
        raise PatError(f"unsupported PAT pool {pool!r}; allowed locked pools: {BENCH_POOLS}")
    cleaned = str(raw).strip()
    for ch in ("－", ",", "～", "~"):
        cleaned = cleaned.replace(ch, "-")
    if pool in ("WIN", "PLACE"):
        if not re.fullmatch(r"[0-9]{1,2}", cleaned):
            raise PatError(f"invalid {pool} runner combination: {raw!r}")
        n = int(cleaned)
        if not (1 <= n <= 18):
            raise PatError(f"{pool} horse number out of 1..18: {n}")
        return str(n)
    parts = [p.strip() for p in cleaned.split("-") if p.strip()]
    if pool == "TRIO":
        if len(parts) != 3 or not all(re.fullmatch(r"[0-9]{1,2}", p) for p in parts):
            raise PatError(f"invalid TRIO triple combination: {raw!r}")
        a, b, c = sorted((int(parts[0]), int(parts[1]), int(parts[2])))
        if len({a, b, c}) != 3 or not (1 <= a < b < c <= 18):
            raise PatError(f"TRIO requires three distinct horses in 1..18: {raw!r}")
        return f"{a}-{b}-{c}"
    if len(parts) != 2 or not all(re.fullmatch(r"[0-9]{1,2}", p) for p in parts):
        raise PatError(f"invalid {pool} pair combination: {raw!r}")
    a, b = sorted((int(parts[0]), int(parts[1])))
    if pool == "BRACKET_QUINELLA":
        if not (1 <= a <= b <= 8):
            raise PatError(f"BRACKET_QUINELLA brackets out of 1..8: {raw!r}")
        return f"{a}-{b}"
    if a == b or not (1 <= a < b <= 18):
        raise PatError(f"QUINELLA requires two distinct horses in 1..18: {raw!r}")
    return f"{a}-{b}"


@dataclass(frozen=True)
class BasketTicket:
    race_id: str
    pool: str
    combination: str
    stake_yen: int

    def __post_init__(self) -> None:
        _venue_and_race(self.race_id)
        if self.pool not in POOL_LABELS:
            raise PatError(f"disallowed PAT pool {self.pool!r}; allowed: {BENCH_POOLS}")
        canon = _canonical_basket_combination(self.pool, self.combination)
        object.__setattr__(self, "combination", canon)
        if (
            type(self.stake_yen) is not int
            or self.stake_yen < UNIT_YEN
            or (self.stake_yen % UNIT_YEN) != 0
        ):
            raise PatError(
                f"basket stake must be an integer multiple of ¥{UNIT_YEN} >= ¥{UNIT_YEN}: "
                f"{self.stake_yen!r}"
            )


@dataclass(frozen=True)
class BasketLineShown:
    race_id: str | None
    pool: str | None
    combination: str | None
    stake_yen: int | None
    close_utc: datetime | None = None


@dataclass(frozen=True)
class BasketShown:
    lines: tuple[BasketLineShown, ...]
    total_yen: int | None
    close_utc: datetime | None = None


_TRIO_ROW_RE = re.compile(
    r"(?:３連複|3連複|三連複)\s*([0-9]{1,2})\s*[-－,～~＝=]\s*([0-9]{1,2})\s*[-－,～~＝=]\s*([0-9]{1,2})(?![0-9])"
)
_PAIR_ROW_RE = {
    label: re.compile(rf"{label}\s*([0-9]{{1,2}})\s*[-－,～~＝=]\s*([0-9]{{1,2}})(?![0-9])")
    for pool, label in POOL_LABELS.items()
    if pool in ("BRACKET_QUINELLA", "QUINELLA")
}
_SINGLE_ROW_RE = {
    label: re.compile(rf"{label}\s*([0-9]{{1,2}})(?![0-9])")
    for pool, label in POOL_LABELS.items()
    if pool in ("WIN", "PLACE")
}


def _parse_basket_row(row_text: str, units: int | None, day: date) -> BasketLineShown:
    close_utc = _close_shown(row_text, day)
    # On real 即PAT (`1 中山（土）1R単勝 締切時刻：09:54 01 56.2 00円`), `締切時刻：HH:MM` sits
    # immediately between the pool label and the zero-padded combination.
    clean_text = CLOSE_SHOWN.sub(" ", row_text)
    codes = {name: code for code, name in _venue_names().items()}
    venue = next((code for name, code in codes.items() if name in clean_text), None)
    race_m = re.search(r"(?<![0-9])([0-9]{1,2})R", clean_text)
    rid = (
        capture.race_id(day, venue, int(race_m.group(1)))
        if venue is not None and race_m is not None
        else None
    )
    pool_found: str | None = None
    comb_found: str | None = None
    m_trio = _TRIO_ROW_RE.search(clean_text)
    if m_trio is not None:
        pool_found = "TRIO"
        try:
            comb_found = _canonical_basket_combination(
                "TRIO", f"{m_trio.group(1)}-{m_trio.group(2)}-{m_trio.group(3)}"
            )
        except PatError:
            comb_found = None
    if pool_found is None:
        for label, pat_re in _PAIR_ROW_RE.items():
            m = pat_re.search(clean_text)
            if m is not None:
                pool_found = LABEL_TO_POOL[label]
                try:
                    comb_found = _canonical_basket_combination(
                        pool_found, f"{m.group(1)}-{m.group(2)}"
                    )
                except PatError:
                    comb_found = None
                break
    if pool_found is None:
        for label, pat_re in _SINGLE_ROW_RE.items():
            m = pat_re.search(clean_text)
            if m is not None:
                pool_found = LABEL_TO_POOL[label]
                try:
                    comb_found = _canonical_basket_combination(pool_found, m.group(1))
                except PatError:
                    comb_found = None
                break
    stake_yen = int(units) * UNIT_YEN if (units is not None and int(units) > 0) else None
    return BasketLineShown(
        race_id=rid,
        pool=pool_found,
        combination=comb_found,
        stake_yen=stake_yen,
        close_utc=close_utc,
    )


def _basket_mismatch(
    shown: Any,
    tickets: Sequence[BasketTicket],
    *,
    close_utc: datetime | None = None,
) -> str | None:
    """Verify exact multiset equality of ``(race_id, pool, combination, stake_yen)``, exact
    ``total_yen``, and (when ``close_utc`` is provided) every row's ``締切時刻`` within
    ``CLOSE_TOLERANCE``."""
    if not isinstance(shown, BasketShown):
        return f"the confirm screen basket was not read ({type(shown).__name__})"
    if not tickets:
        return "intended basket is empty"
    want_counts = Counter((t.race_id, t.pool, t.combination, t.stake_yen) for t in tickets)
    got_counts = Counter(
        (line.race_id, line.pool, line.combination, line.stake_yen) for line in shown.lines
    )
    wrong: list[str] = []
    if got_counts != want_counts:
        wrong.append(
            f"lines {list(got_counts.elements())} != intended {list(want_counts.elements())}"
        )
    expected_total = sum(t.stake_yen for t in tickets)
    if shown.total_yen != expected_total:
        wrong.append(f"total ¥{shown.total_yen}, not ¥{expected_total}")
    if close_utc is not None:
        top_close_err = _close_disagrees(shown, close_utc)
        if top_close_err is not None:
            wrong.append(top_close_err)
        else:
            for line in shown.lines:
                line_err = _close_disagrees(line, close_utc)
                if line_err is not None:
                    wrong.append(line_err)
                    break
    return f"the confirm screen basket mismatch: {'; '.join(wrong)}" if wrong else None


_FIND_OPT_JS = r"""(args) => {
  const [selector, mode, target] = args;
  const sel = document.querySelector(selector);
  if (!sel) return null;
  for (const opt of sel.options) {
    const lbl = String(opt.label || opt.textContent || '').trim();
    const hit =
      (mode === 'set' && target.includes(lbl)) ||
      (mode === 'prefix' && (lbl === target || lbl.startsWith(target) || lbl.includes(target))) ||
      (mode === 'race' && new RegExp('(?:^|[^0-9])' + Number(target) + 'R(?:[^0-9]|$)').test(lbl));
    if (hit) return { value: opt.value, already: sel.value === opt.value };
  }
  return null;
}"""

_LAST_SET_CLICK_NS: dict[int, int] = {}
_STAGED_LINES_BY_PAGE: dict[int, int] = {}


def _is_fake_page(page: Any) -> bool:
    return "wait_for_function" not in dir(type(page))


def _vis(page: Any, selector: str) -> Any:
    """Filter EVERY comma-separated branch of ``selector`` to visible elements only (falling back
    to ``>> visible=true`` on ``FakePage`` where ``FakeLocator`` has no nested ``.locator``)."""
    if _is_fake_page(page):
        return page.locator(f"{selector} >> visible=true")
    return page.locator(selector).locator("visible=true")


def _is_real_ipat_card(page: Any) -> bool:
    if _is_fake_page(page):
        return False
    try:
        return page.locator('select[ng-model="vm.cSelectedCourseId"]').count() > 0
    except Exception:
        return False


def _wait_angular_not_loading(page: Any) -> None:
    if _is_fake_page(page):
        return
    try:
        page.wait_for_function(
            """() => {
              const el = document.querySelector('select#bet-basic-type') || document.body;
              if (!window.angular) return true;
              const sc = window.angular.element(el).scope();
              const vm = sc && (sc.vm || (sc.$parent && sc.$parent.vm));
              return !vm || !vm.bLoading;
            }""",
            timeout=3_000,
        )
    except Exception:
        pass


def _native_select_on_page(
    page: Any, selector: str, mode: str, target: Any, *, force: bool = False
) -> bool:
    if _is_fake_page(page):
        return False
    try:
        found = page.evaluate(_FIND_OPT_JS, [selector, mode, target])
    except Exception:
        return False
    if not isinstance(found, Mapping) or "value" not in found:
        return False
    if force or not bool(found.get("already")):
        page.locator(selector).first.select_option(value=str(found["value"]))
        _wait_angular_not_loading(page)
    return True


def _select_venue_on_page(page: Any, venue_name: str) -> None:
    if _is_real_ipat_card(page):
        if _native_select_on_page(
            page, 'select[ng-model="vm.cSelectedCourseId"]', "prefix", venue_name
        ):
            time.sleep(0.10)
            _wait_angular_not_loading(page)
            return
    if not _is_fake_page(page):
        try:
            if bool(page.evaluate(_SELECT_VENUE_OPTION_JS, venue_name)):
                return
        except Exception:
            pass
    _vis(page, SELECTORS["venue_select"]).first.select_option(label=venue_name)


def _select_race_on_page(page: Any, race_no: int) -> None:
    if _is_real_ipat_card(page):
        if _native_select_on_page(
            page, 'select[ng-model="vm.oSelectedJgRn"]', "race", int(race_no)
        ):
            time.sleep(0.08)
            _wait_angular_not_loading(page)
            return
    if not _is_fake_page(page):
        try:
            if bool(page.evaluate(_SELECT_RACE_OPTION_JS, int(race_no))):
                return
        except Exception:
            pass
    _vis(page, SELECTORS["race_select"]).first.select_option(label=f"{race_no}R")


def _cancel_purchase_list_on_page(page: Any) -> None:
    """Clear all rows in 購入予定リスト (clicking 全て削除 + `<error-window>` confirm on real 即PAT,
    or 取消 on synthetic fixtures, never touching 購入) and return cleanly to either the voting card
    (`select[ng-model="vm.cSelectedCourseId"]`) or the voting menu (`menu_bet`)."""
    _STAGED_LINES_BY_PAGE[id(page)] = 0
    if _is_fake_page(page):
        cancel_loc = _vis(page, SELECTORS["cancel"])
        if cancel_loc.count() > 0:
            cancel_loc.first.click()
        home = _vis(page, SELECTORS["home"])
        if home.count() > 0:
            home.first.wait_for(state="visible", timeout=5_000)
            home.first.click()
        _vis(page, SELECTORS["menu_bet"]).first.wait_for(state="visible")
        return
    if _is_real_ipat_card(page):
        for _ in range(3):
            if page.locator(LINE_STAKE).count() == 0:
                break
            if _vis(page, LINE_STAKE).count() == 0:
                fin_btn = _vis(page, 'button:has-text("入力終了"):not([disabled])')
                if fin_btn.count() == 0:
                    break
                fin_btn.first.click(timeout=2_500)
                try:
                    _vis(page, LINE_STAKE).first.wait_for(state="visible", timeout=2_000)
                except Exception:
                    time.sleep(0.12)
                    continue
            bulk = _vis(page, 'a:has-text("全て削除"), button:has-text("全て削除")')
            if bulk.count() > 0:
                bulk.first.click(timeout=3_000)
                modal_btn = _vis(
                    page,
                    'error-window button:has-text("OK"), error-window button:has-text("はい"), '
                    '.ipat-error-window button:has-text("OK"), '
                    '.ipat-error-window button:has-text("はい"), '
                    'error-window button:not(:has-text("キャンセル"))',
                )
                modal_btn.first.wait_for(state="visible", timeout=2_500)
                modal_btn.first.click(timeout=2_500)
                try:
                    _vis(page, ".ipat-error-window").first.wait_for(state="hidden", timeout=2_500)
                except Exception:
                    pass
                for _ in range(30):
                    if page.locator(LINE_STAKE).count() == 0:
                        break
                    time.sleep(0.05)

        close_btn = _vis(page, 'button:has-text("閉じる"), a:has-text("閉じる")')
        if close_btn.count() > 0:
            try:
                close_btn.first.click(timeout=2_000)
            except Exception:
                pass
        for _ in range(40):
            if _vis(page, SELECTORS["total_input"]).count() == 0:
                break
            time.sleep(0.05)
        try:
            _vis(page, ".modal-backdrop").first.wait_for(state="hidden", timeout=1_500)
        except Exception:
            pass
        time.sleep(0.12)
        _vis(page, 'select[ng-model="vm.cSelectedCourseId"]').first.wait_for(state="visible")
        _wait_angular_not_loading(page)
        if page.locator(LINE_STAKE).count() > 0:
            raise PatError("即PAT 購入予定リスト still holds staged rows after 全て削除")
        return

    for _ in range(12):
        clicked_kind = ""
        try:
            clicked_kind = str(page.evaluate(_CLEAR_PURCHASE_LIST_JS) or "")
        except Exception:
            clicked_kind = ""
        if not clicked_kind:
            cancel_loc = _vis(page, SELECTORS["cancel"])
            if cancel_loc.count() == 0:
                break
            cancel_loc.first.click()
            clicked_kind = "cancel_loc"
        if clicked_kind in ("bulk", "row"):
            ok_modal = _vis(page, SELECTORS["purchase_ok"])
            try:
                ok_modal.first.wait_for(state="visible", timeout=350)
                ok_modal.first.click()
            except Exception:
                pass
        if _vis(page, LINE_STAKE).count() == 0:
            break

    if _vis(page, SELECTORS["total_input"]).count() > 0:
        closed = False
        try:
            closed = bool(page.evaluate(_CLOSE_PURCHASE_MODAL_JS))
        except Exception:
            closed = False
        if not closed:
            home_vis = _vis(page, SELECTORS["home"])
            if home_vis.count() > 0:
                home_vis.first.click()

    on_real_card = _vis(page, 'select[ng-model="vm.cSelectedCourseId"]').count() > 0
    if not on_real_card:
        home = _vis(page, SELECTORS["home"])
        if home.count() > 0:
            home.first.wait_for(state="visible", timeout=5_000)
            home.first.click()

    _vis(page, f'{SELECTORS["menu_bet"]}, select[ng-model="vm.cSelectedCourseId"]').first.wait_for(
        state="visible"
    )


def _open_card_on_page(page: Any, *, venue_name: str, race_no: int) -> None:
    """Navigate to `(venue_name, race_no)` on either the real 即PAT AngularJS voting card
    (`pw_890_i.cgi` with `vm.cSelectedCourseId` + `vm.oSelectedJgRn`) or the synthetic test fixture.
    When already on `pw_890_i.cgi` with 購入予定リスト closed, switches course and race directly
    in-place without re-entering 通常投票 or paying the 4s notice wait."""
    _STAGED_LINES_BY_PAGE[id(page)] = 0
    if _vis(page, SELECTORS["total_input"]).count() > 0 or (
        _is_real_ipat_card(page) and page.locator(LINE_STAKE).count() > 0
    ):
        _cancel_purchase_list_on_page(page)

    if _vis(page, 'select[ng-model="vm.cSelectedCourseId"]').count() > 0:
        _select_venue_on_page(page, venue_name)
        _select_race_on_page(page, race_no)
        page.locator(SELECTORS["pool_select"]).first.wait_for(state="attached")
        try:
            page.locator('input[type="checkbox"][name^="racer"]').first.wait_for(
                state="attached", timeout=4_000
            )
        except Exception:
            pass
        _wait_angular_not_loading(page)
        return

    if _vis(page, SELECTORS["menu_bet"]).count() == 0 and _vis(page, SELECTORS["home"]).count() > 0:
        _vis(page, SELECTORS["home"]).first.click()
    _vis(page, SELECTORS["menu_bet"]).first.wait_for(state="visible")
    _vis(page, SELECTORS["menu_bet"]).first.click()

    v_btn_sel = SELECTORS["venue_button"].format(venue=venue_name)
    proceed_loc = _vis(page, PROCEED)
    venue_sel_loc = _vis(page, SELECTORS["venue_select"])
    venue_btn_loc = _vis(page, v_btn_sel)
    try:
        _vis(page, f"{PROCEED}, {SELECTORS['venue_select']}, {v_btn_sel}").first.wait_for(
            state="visible", timeout=NOTICE_WAIT_MS
        )
        notice = proceed_loc.count() > 0
    except Exception:
        notice = False
    if notice:
        proceed_loc.first.click()

    _vis(page, f"{SELECTORS['venue_select']}, {v_btn_sel}").first.wait_for(state="visible")
    if venue_sel_loc.count() > 0:
        _select_venue_on_page(page, venue_name)
    else:
        venue_btn_loc.first.click()

    race_sel_loc = _vis(page, SELECTORS["race_select"])
    if _is_fake_page(page):
        race_btn_loc = _vis(page, f'button:has-text("{race_no}R")')
        _vis(page, f'{SELECTORS["race_select"]}, button:has-text("{race_no}R")').first.wait_for(
            state="visible"
        )
    else:
        race_rx = re.compile(RACE_TEXT.format(race=race_no))
        race_btn_loc = _vis(page, SELECTORS["race_button"]).filter(has_text=race_rx)
        race_sel_loc.or_(race_btn_loc).first.wait_for(state="visible")
    if race_sel_loc.count() > 0:
        _select_race_on_page(page, race_no)
    else:
        race_btn_loc.first.click()

    page.locator(SELECTORS["pool_select"]).first.wait_for(state="attached")
    if _is_real_ipat_card(page):
        try:
            page.locator('input[type="checkbox"][name^="racer"]').first.wait_for(
                state="attached", timeout=4_000
            )
        except Exception:
            pass
        _wait_angular_not_loading(page)


def _select_pool_on_page(page: Any, pool: str, *, timeout_ms: int = TIMEOUT_MS) -> None:
    aliases = list(POOL_LABEL_ALIASES.get(pool, (POOL_LABELS[pool],)))
    page.locator(SELECTORS["pool_select"]).first.wait_for(state="attached", timeout=timeout_ms)
    if _is_real_ipat_card(page):
        if _native_select_on_page(page, "select#bet-basic-type", "set", aliases):
            return
    if not _is_fake_page(page):
        try:
            if bool(page.evaluate(_SELECT_POOL_OPTION_JS, aliases)):
                return
        except Exception:
            pass
    last_err: Exception | None = None
    for alias in aliases:
        try:
            page.locator(SELECTORS["pool_select"]).first.select_option(
                label=alias, timeout=min(timeout_ms, 2_500)
            )
            return
        except Exception as exc:
            last_err = exc
    if last_err is not None:
        raise last_err


def _fill_ticket_on_page(page: Any, ticket: BasketTicket) -> None:
    if _is_real_ipat_card(page):
        last_set_ns = _LAST_SET_CLICK_NS.get(id(page), 0)
        if last_set_ns > 0:
            since_set_s = (time.perf_counter_ns() - last_set_ns) / 1e9
            if since_set_s < 0.115:
                time.sleep(0.115 - since_set_s)
        aliases = list(POOL_LABEL_ALIASES.get(ticket.pool, (POOL_LABELS[ticket.pool],)))
        if not _native_select_on_page(page, "select#bet-basic-type", "set", aliases):
            raise PatError(f"pool option not found for {ticket.pool}")
        is_zorome_waku = (
            ticket.pool == "BRACKET_QUINELLA"
            and len(ticket.combination.split("-")) == 2
            and ticket.combination.split("-")[0] == ticket.combination.split("-")[1]
        )
        want_method = "フォーメーション" if is_zorome_waku else NORMAL_METHOD_LABEL
        if (
            ticket.pool not in ("WIN", "PLACE")
            and _vis(page, "select#bet-basic-method").count() > 0
        ):
            if not _native_select_on_page(page, "select#bet-basic-method", "prefix", want_method):
                _native_select_on_page(
                    page, "select#bet-basic-method", "prefix", NORMAL_METHOD_LABEL
                )

        disabled_set = _vis(page, 'button:text-is("セット")[disabled]')
        zorome_set_sel = (
            'button:text-is("展開セット"):not([disabled]), button:text-is("セット"):not([disabled])'
        )
        enabled_set = (
            _vis(page, zorome_set_sel)
            if is_zorome_waku
            else _vis(page, 'button:text-is("セット"):not([disabled])')
        )
        units_str = str(ticket.stake_yen // UNIT_YEN)
        units_loc = _vis(page, SELECTORS["amount_units"]).first

        for _ in range(10):
            page.evaluate(_CLEAR_BOXES_JS)
            if disabled_set.count() > 0:
                break
            time.sleep(0.02)

        for _ in range(10):
            if ticket.pool in ("WIN", "PLACE"):
                h_no = int(ticket.combination)
                res_w = page.evaluate(
                    """(h) => {
                      const sel = `input[type="checkbox"][name="racer${h}"]`;
                      const boxes = [...document.querySelectorAll(sel)];
                      const target = boxes.find(e => !e.disabled && e.offsetParent !== null)
                        || boxes.find(e => !e.disabled)
                        || boxes[0];
                      if (!target) return { ok: false };
                      if (!target.checked) target.click();
                      return { ok: Boolean(target.checked) };
                    }""",
                    h_no,
                )
                if not isinstance(res_w, Mapping) or not res_w.get("ok"):
                    raise PatError(f"horse {h_no} checkbox did not stay checked")
            elif ticket.pool == "TRIO":
                a_s, b_s, c_s = ticket.combination.split("-")
                res_t = page.evaluate(_TRIO_SELECT_JS, [int(a_s), int(b_s), int(c_s)])
                if not isinstance(res_t, Mapping) or not res_t.get("ok"):
                    stage_info = res_t.get("stage") if isinstance(res_t, Mapping) else "unknown"
                    raise PatError(f"trio selection failed for {ticket.combination} ({stage_info})")
            else:
                a_s, b_s = ticket.combination.split("-")
                res_p = page.evaluate(
                    _PAIR_SELECT_JS,
                    [int(a_s), int(b_s), ticket.pool == "BRACKET_QUINELLA"],
                )
                if not isinstance(res_p, Mapping) or not res_p.get("ok"):
                    stage_info = res_p.get("stage") if isinstance(res_p, Mapping) else "unknown"
                    raise PatError(
                        f"pair selection failed for {ticket.pool} "
                        f"{ticket.combination} ({stage_info})"
                    )
            units_loc.fill(units_str)
            if enabled_set.count() > 0 and units_loc.input_value().strip() == units_str:
                break
            time.sleep(0.025)

        enabled_set.first.wait_for(state="visible", timeout=2_500)
        enabled_set.first.click(timeout=2_500)
        for _ in range(15):
            if disabled_set.count() > 0:
                break
            time.sleep(0.015)
        _LAST_SET_CLICK_NS[id(page)] = time.perf_counter_ns()
        _STAGED_LINES_BY_PAGE[id(page)] = _STAGED_LINES_BY_PAGE.get(id(page), 0) + 1
        _wait_angular_not_loading(page)
        return

    _select_pool_on_page(page, ticket.pool)
    method_loc = page.locator(f"{METHOD_SELECT} >> visible=true")
    if method_loc.count() > 0:
        try:
            if not bool(page.evaluate(_SELECT_METHOD_OPTION_JS, NORMAL_METHOD_LABEL)):
                method_loc.first.select_option(label=NORMAL_METHOD_LABEL, timeout=1_500)
        except Exception:
            pass
    try:
        page.evaluate(_CLEAR_BOXES_JS)
    except Exception:
        pass

    def _first_of_page(first: str, second: str, **fmt: Any) -> bool:
        either = f"{SELECTORS[first].format(**fmt)}, {SELECTORS[second].format(**fmt)}"
        page.locator(f"{either} >> visible=true").first.wait_for(state="visible")
        return page.locator(SELECTORS[first].format(**fmt)).count() > 0

    if ticket.pool in ("WIN", "PLACE"):
        horse_no = int(ticket.combination)
        box = page.locator(f'input[type="checkbox"][name="racer{horse_no}"]')
        field = page.locator(
            f"{SELECTORS['horse_input']}, {SELECTORS['horse_check'].format(horse=horse_no)}"
            " >> visible=true"
        )
        box.or_(field).first.wait_for(state="attached")
        if box.count() > 0:
            if not box.first.is_checked():
                box.first.evaluate("e => e.click()")
            if not box.first.is_checked():
                raise PatError(f"horse {horse_no} checkbox did not stay checked")
        elif _first_of_page("horse_input", "horse_check", horse=horse_no):
            page.locator(f"{SELECTORS['horse_input']} >> visible=true").first.fill(str(horse_no))
        else:
            sel_hc = SELECTORS["horse_check"].format(horse=horse_no)
            page.locator(f"{sel_hc} >> visible=true").first.click()
    elif ticket.pool == "TRIO":
        a_s, b_s, c_s = ticket.combination.split("-")
        res_t = page.evaluate(_TRIO_SELECT_JS, [int(a_s), int(b_s), int(c_s)])
        if not isinstance(res_t, Mapping) or not res_t.get("ok"):
            stage_info = res_t.get("stage") if isinstance(res_t, Mapping) else "unknown"
            raise PatError(f"trio selection failed for {ticket.combination} ({stage_info})")
    else:
        a_s, b_s = ticket.combination.split("-")
        res = page.evaluate(
            _PAIR_SELECT_JS,
            [int(a_s), int(b_s), ticket.pool == "BRACKET_QUINELLA"],
        )
        if not isinstance(res, Mapping) or not res.get("ok"):
            stage_info = res.get("stage") if isinstance(res, Mapping) else "unknown"
            raise PatError(
                f"pair selection failed for {ticket.pool} {ticket.combination} ({stage_info})"
            )

    if _first_of_page("amount_yen", "amount_units"):
        page.locator(f"{SELECTORS['amount_yen']} >> visible=true").first.fill(str(ticket.stake_yen))
    else:
        page.locator(f"{SELECTORS['amount_units']} >> visible=true").first.fill(
            str(ticket.stake_yen // UNIT_YEN)
        )

    if page.locator(SELECTORS["set"]).count() == 0:
        _STAGED_LINES_BY_PAGE[id(page)] = _STAGED_LINES_BY_PAGE.get(id(page), 0) + 1
        return
    exact = page.locator(f"{SET_EXACT} >> visible=true")
    target = (
        exact.first
        if exact.count() > 0
        else page.locator(f"{SELECTORS['set']} >> visible=true").first
    )
    try:
        target.click(timeout=SET_CLICK_MS)
    except Exception:
        target.evaluate("e => e.click()")
    _STAGED_LINES_BY_PAGE[id(page)] = _STAGED_LINES_BY_PAGE.get(id(page), 0) + 1


_LIST_TOTAL_SHOWN = re.compile(r"(?<!現在の)合計金額\s*[：:]?\s*([0-9,]+)\s*円")


def _read_modal_total_yen(page: Any) -> int | None:
    """Read `合計金額` scoped strictly to the `購入予定リスト` modal hosting `total_input`, so the
    background voting card's `合計金額： 0円` never collides during modal fade-in."""
    tot_inp = _vis(page, SELECTORS["total_input"])
    if tot_inp.count() == 0 or not hasattr(tot_inp.first, "locator"):
        return None
    try:
        modal_box = tot_inp.first.locator(
            "xpath=ancestor::*[contains(., '購入予定リスト') or contains(., '全て削除')][1]"
        )
        if modal_box.count() == 0:
            return None
        for _ in range(10):
            m_txt = modal_box.first.inner_text()
            val = _one_number(_LIST_TOTAL_SHOWN, m_txt)
            if val is None:
                val = _one_number(TOTAL_SHOWN, m_txt)
            if val is not None and val > 0:
                return val
            time.sleep(0.025)
        m_txt = modal_box.first.inner_text()
        return _one_number(_LIST_TOTAL_SHOWN, m_txt) or _one_number(TOTAL_SHOWN, m_txt)
    except Exception:
        return None


def _read_basket_shown_on_page(page: Any, day: date) -> BasketShown:
    body = page.locator("body")
    line_inputs = _vis(page, LINE_STAKE)
    n_lines = line_inputs.count()
    parsed_lines: list[BasketLineShown] = []
    for idx in range(n_lines):
        inp = line_inputs.nth(idx)
        units_str = inp.input_value().strip()
        units_val = int(units_str) if units_str.isdecimal() else None
        row_txt = inp.locator("xpath=ancestor::tr[1]").inner_text()
        parsed_lines.append(_parse_basket_row(row_txt, units_val, day))
    list_total = _read_modal_total_yen(page) if n_lines > 0 else None
    text = body.inner_text()
    closes = {line.close_utc for line in parsed_lines if line.close_utc is not None}
    consensus_close = (
        closes.pop()
        if len(closes) == 1 and len(parsed_lines) > 0
        else (_close_shown(text, day) if not parsed_lines else None)
    )
    if list_total is None:
        list_total = _one_number(_LIST_TOTAL_SHOWN, text)
    if list_total is None:
        list_total = _one_number(TOTAL_SHOWN, text)
    return BasketShown(
        lines=tuple(parsed_lines),
        total_yen=list_total,
        close_utc=consensus_close,
    )


def _reach_basket_confirm_on_page(page: Any, total_yen: int, day: date) -> BasketShown:
    if _is_real_ipat_card(page):
        expected_k = max(1, _STAGED_LINES_BY_PAGE.get(id(page), 1))
        last_set_ns = _LAST_SET_CLICK_NS.get(id(page), 0)
        if last_set_ns > 0:
            since_set_s = (time.perf_counter_ns() - last_set_ns) / 1e9
            if since_set_s < 0.160:
                time.sleep(0.160 - since_set_s)
        _wait_angular_not_loading(page)

        shown = BasketShown(lines=(), total_yen=None, close_utc=None)
        for attempt in range(3):
            if _vis(page, SELECTORS["total_input"]).count() == 0:
                _vis(page, SELECTORS["finish"]).first.click()
            try:
                _vis(page, SELECTORS["total_input"]).first.wait_for(state="visible", timeout=1_800)
                _vis(page, LINE_STAKE).nth(expected_k - 1).wait_for(state="visible", timeout=1_800)
            except Exception:
                if attempt < 2:
                    time.sleep(0.12)
                    continue
                raise
            page.locator("body").filter(has_text=TOTAL_SHOWN).wait_for(timeout=2_500)
            _vis(page, SELECTORS["total_input"]).first.fill(str(total_yen))
            time.sleep(0.06)
            if (
                _vis(page, SELECTORS["total_input"]).count() == 0
                or _vis(page, LINE_STAKE).count() < expected_k
            ):
                time.sleep(0.12)
                continue
            shown = _read_basket_shown_on_page(page, day)
            if len(shown.lines) >= expected_k and shown.total_yen is not None:
                return shown
            time.sleep(0.10)
        return shown

    if _vis(page, SELECTORS["total_input"]).count() == 0:
        _vis(page, SELECTORS["finish"]).first.click()
    _vis(page, SELECTORS["total_input"]).first.wait_for(state="visible")
    page.locator("body").filter(has_text=TOTAL_SHOWN).wait_for()
    _vis(page, SELECTORS["total_input"]).first.fill(str(total_yen))
    return _read_basket_shown_on_page(page, day)


class PaperBasketDriver:
    """Strictly paper-only multi-tab, 4-pool 即PAT benchmark driver.

    Structural safety invariant (D19 / Round-2 Council):
    - Exposes NO ``submit`` method and references NO purchase confirmation selectors.
    - JavaScript dialogs are dismissed except while ``cancel_basket`` executes ``取消``.
    - Every credential value is scrubbed via ``_scrub`` from every diagnostic string or error."""

    def __init__(self, base_url: str = PAT_BASE_URL, *, headless: bool = False):
        self.base_url = base_url
        self.headless = headless
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._pages: list[Any] = []
        self._cancelling = False
        self._race_ids: dict[int, str] = {}
        self._menu_url: str | None = None
        self._credentials: Credentials | None = None
        self._last_dialog: str | None = None

    def __enter__(self) -> PaperBasketDriver:
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        failure = None
        try:
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            self._context = self._browser.new_context(locale="ja-JP", timezone_id="Asia/Tokyo")
            first_page = self._context.new_page()
            first_page.set_default_timeout(TIMEOUT_MS)
            first_page.on("dialog", self._dialog)
            self._pages = [first_page]
        except Exception as exc:
            failure = _first_line(exc)
        if failure is not None:
            self.close()
            raise PatError(
                f"Chromium did not start ({failure}): `uv run playwright install chromium`"
            )
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        browser, playwright = self._browser, self._playwright
        self._browser = self._playwright = self._context = None
        self._pages = []
        self._race_ids = {}
        self._menu_url = None
        self._credentials = self._last_dialog = None
        if browser is not None:
            browser.close()
        if playwright is not None:
            playwright.stop()

    def _dialog(self, dialog: Any) -> None:
        self._last_dialog = _clip(str(dialog.message or ""), DIALOG_CHARS)
        if self._cancelling:
            dialog.accept()
        else:
            dialog.dismiss()

    def _page_at(self, tab: int) -> Any:
        if not (0 <= tab < len(self._pages)):
            raise PatError(f"paper benchmark tab {tab} is not open (open tabs: {len(self._pages)})")
        return self._pages[tab]

    def _mask(self, text: str) -> str:
        return text if self._credentials is None else _scrub(text, self._credentials)

    def _page_shape(self, tab: int = 0) -> str:
        credentials = self._credentials
        if credentials is None:
            return "(withheld: no credentials to mask it with)"
        try:
            info = self._page_at(tab).evaluate(PAGE_SHAPE_JS)

            def hide(text: Any) -> str:
                return _scrub(str(text), credentials)

            alert = None if self._last_dialog is None else hide(self._last_dialog)
            inputs = [hide(x) for x in info["i"]]
            rows = [hide(x) for x in info.get("r", [])]
            links = [hide(x) for x in info["a"]]
            frames = [hide(re.split(r"[?#]", str(x))[0]) for x in info["f"]]
            return (
                f"title={hide(info['t'])!r} path={hide(info['u'])} alert={alert!r} "
                f"inputs={inputs} text={hide(info['x'])!r} rows={rows} links={links} "
                f"frames={frames}"
            )
        except Exception as exc:
            return f"(page unreadable: {type(exc).__name__})"

    def _step(self, name: str, tab: int, action: Callable[[], Any], *, secret: bool = False) -> Any:
        if not self._pages:
            raise PatError(f"即PAT {name}: the browser is not open")
        failure = None
        try:
            return action()
        except PatError:
            raise
        except Exception as exc:
            failure = type(exc).__name__ if secret else _first_line(exc)
        if not secret:
            failure = self._mask(f"{failure}; page: {self._page_shape(tab)}")
        raise PatError(f"即PAT {name} failed: {failure}") from None

    def _on(self, page: Any, key: str, **fmt: Any) -> Any:
        return page.locator(SELECTORS[key].format(**fmt) if fmt else SELECTORS[key])

    def _shown(self, page: Any, key: str, **fmt: Any) -> Any:
        selector = SELECTORS[key].format(**fmt) if fmt else SELECTORS[key]
        return page.locator(f"{selector} >> visible=true")

    def _first_of(self, page: Any, first: str, second: str, **fmt: Any) -> bool:
        either = f"{SELECTORS[first].format(**fmt)}, {SELECTORS[second].format(**fmt)}"
        page.locator(f"{either} >> visible=true").first.wait_for(state="visible")
        return self._on(page, first, **fmt).count() > 0

    def _to_menu(self, page: Any) -> None:
        if self._on(page, "menu_bet").count() == 0 and self._on(page, "home").count() > 0:
            self._shown(page, "home").first.click()
        page.locator(f"{SELECTORS['menu_bet']} >> visible=true").first.wait_for(state="visible")

    def login(self, credentials: Credentials) -> None:
        self._credentials = credentials
        stage = ["open"]
        page = self._page_at(0)

        def go() -> None:
            page.goto(self.base_url)
            stage[0] = "INET-ID field"
            self._on(page, "inet_id").first.fill(credentials.inet_id)
            stage[0] = "INET-ID login button"
            self._on(page, "inet_id_next").first.click()
            stage[0] = "subscriber-number field"
            self._on(page, "subscriber_no").first.fill(credentials.subscriber_no)
            stage[0] = "PIN field"
            self._on(page, "pin").first.fill(credentials.pin)
            stage[0] = "P-ARS field"
            self._on(page, "pars").first.fill(credentials.pars)
            stage[0] = "member login button"
            self._on(page, "member_next").first.click()
            stage[0] = "menu or notice after login"
            if not self._first_of(page, "menu_bet", "notice_ok"):
                self._on(page, "notice_ok").first.click()
            stage[0] = "menu (通常投票)"
            page.locator(f"{SELECTORS['menu_bet']} >> visible=true").first.wait_for(state="visible")
            self._menu_url = page.url

        failure = None
        try:
            self._step("paper login", 0, go, secret=True)
        except PatError as exc:
            failure = _scrub(f"{exc} at the {stage[0]}; page: {self._page_shape(0)}", credentials)
        if failure is not None:
            raise PatError(failure) from None

    def new_tab(self) -> int:
        if self._context is None or not self._pages:
            raise PatError("cannot open a new tab before the browser context is started")
        target_url = self._menu_url or self.base_url
        page = self._context.new_page()
        page.set_default_timeout(TIMEOUT_MS)
        page.on("dialog", self._dialog)
        self._pages.append(page)
        tab = len(self._pages) - 1
        self._step(f"open tab {tab}", tab, lambda: page.goto(target_url))
        return tab

    def open_race_card(self, race_id: str, *, tab: int = 0) -> None:
        venue, race = _venue_and_race(race_id)
        name = _venue_names()[venue]
        page = self._page_at(tab)
        self._step(
            f"open card {race_id} on tab {tab}",
            tab,
            lambda: _open_card_on_page(page, venue_name=name, race_no=race),
        )
        self._race_ids[tab] = race_id

    def probe_pool_shapes(self, race_id: str, *, tab: int = 0) -> dict[str, str]:
        """Switch ``select#bet-basic-type`` across all 5 wired pools and record credential-scrubbed
        DOM shapes (inputs, links, rows; zero values) for real-site verification."""
        self.open_race_card(race_id, tab=tab)
        page = self._page_at(tab)
        shapes: dict[str, str] = {}
        for pool in BENCH_POOLS:
            try:
                _select_pool_on_page(page, pool, timeout_ms=3_000)
                shapes[pool] = self._page_shape(tab)
            except Exception as exc:
                shapes[pool] = self._mask(f"pool_option_unavailable({type(exc).__name__})")
        return shapes

    def fill_ticket(self, ticket: BasketTicket, *, tab: int = 0) -> None:
        page = self._page_at(tab)
        self._step(
            f"paper fill {ticket.pool} {ticket.combination} ¥{ticket.stake_yen} on tab {tab}",
            tab,
            lambda: _fill_ticket_on_page(page, ticket),
        )

    def read_basket_shown(self, *, tab: int = 0) -> BasketShown:
        """Read the currently displayed 購入予定リスト rows without clicking 入力終了 again."""
        page = self._page_at(tab)
        race_id = self._race_ids.get(tab, "")
        day = (
            date.fromisoformat(race_id.split(":")[1])
            if race_id.count(":") >= 3
            else datetime.now(JST).date()
        )
        return _read_basket_shown_on_page(page, day)

    def reach_basket_confirm(self, total_yen: int, *, tab: int = 0) -> BasketShown:
        page = self._page_at(tab)
        race_id = self._race_ids.get(tab, "")
        day = (
            date.fromisoformat(race_id.split(":")[1])
            if race_id.count(":") >= 3
            else datetime.now(JST).date()
        )
        return self._step(
            f"reach paper basket confirm on tab {tab}",
            tab,
            lambda: _reach_basket_confirm_on_page(page, total_yen, day),
        )

    def reload_tab(self, *, tab: int = 0) -> None:
        page = self._page_at(tab)
        self._step(f"reload tab {tab}", tab, lambda: page.reload())

    def cancel_basket(self, *, tab: int = 0) -> None:
        page = self._page_at(tab)

        def go() -> None:
            self._cancelling = True
            try:
                _cancel_purchase_list_on_page(page)
            finally:
                self._cancelling = False

        self._step(f"paper cancel on tab {tab}", tab, go)


def _latency_summary(samples_ms: Sequence[float]) -> dict[str, float | int | None]:
    if not samples_ms:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(float(x) for x in samples_ms)
    n = len(ordered)
    p50 = ordered[n // 2] if (n % 2 == 1) else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    idx95 = min(n - 1, max(0, int(round(0.95 * (n - 1)))))
    return {
        "n": n,
        "p50_ms": round(p50, 2),
        "p95_ms": round(ordered[idx95], 2),
        "max_ms": round(ordered[-1], 2),
    }


def _sample_basket(race_id: str, k: int) -> list[BasketTicket]:
    templates = [
        BasketTicket(race_id, "WIN", "1", 100),
        BasketTicket(race_id, "WIN", "2", 200),
        BasketTicket(race_id, "PLACE", "3", 100),
        BasketTicket(race_id, "BRACKET_QUINELLA", "1-2", 100),
        BasketTicket(race_id, "QUINELLA", "1-2", 100),
        BasketTicket(race_id, "TRIO", "1-2-3", 100),
    ]
    return templates[: max(1, min(int(k), len(templates)))]


def bench_dir() -> Path:
    return _bets_dir() / "pat-bench"


def run_pat_benchmark(
    race_day: date,
    *,
    venues: Sequence[str],
    race_no: int = 1,
    reps: int = 3,
    park_seconds: float = 0.0,
    headless: bool = False,
    clock: Clock | None = None,
) -> tuple[dict[str, Any], Path]:
    """Execute the strictly paper-only PAT benchmark suite (4-pool DOM probe, K=1..6 basket fill
    and refill latencies, optional parked-cart check, and multi-tab concurrency matrix) and save
    its credential-scrubbed JSON report under ``$HORSETRACK_DATA_DIR/bets/pat-bench/``."""
    _bets_dir()
    clk = SystemClock() if clock is None else clock
    clean_venues = [v.strip().upper() for v in venues if v.strip()]
    if not clean_venues:
        raise PatError("pat bench requires at least one --venue code (e.g. --venue NAK)")
    primary_rid = capture.race_id(race_day, clean_venues[0], int(race_no))

    credentials = read_credentials()
    t0_ns = time.perf_counter_ns()
    with PaperBasketDriver(PAT_BASE_URL, headless=headless) as driver:
        login_start = time.perf_counter_ns()
        driver.login(credentials)
        login_ms = (time.perf_counter_ns() - login_start) / 1e6

        pool_shapes = driver.probe_pool_shapes(primary_rid, tab=0)
        avail_pools = {
            p for p, sh in pool_shapes.items() if not sh.startswith("pool_option_unavailable(")
        }

        def _tickets_for_k(rid: str, k: int) -> list[BasketTicket]:
            raw = _sample_basket(rid, k)
            out: list[BasketTicket] = []
            for idx, t in enumerate(raw, start=1):
                if t.pool in avail_pools:
                    out.append(t)
                else:
                    out.append(BasketTicket(rid, "WIN", str(idx), t.stake_yen))
            return out

        basket_latencies: dict[str, Any] = {}
        open_tabs = [0]
        try:
            for k in (1, 2, 4, 6):
                open_samples: list[float] = []
                fill_samples: list[float] = []
                confirm_samples: list[float] = []
                total_samples: list[float] = []
                cancel_samples: list[float] = []
                mismatches: list[str] = []
                tickets_k = _tickets_for_k(primary_rid, k)
                tot_yen = sum(t.stake_yen for t in tickets_k)
                for _ in range(max(1, int(reps))):
                    s0 = time.perf_counter_ns()
                    driver.open_race_card(primary_rid, tab=0)
                    s1 = time.perf_counter_ns()
                    for tk in tickets_k:
                        driver.fill_ticket(tk, tab=0)
                    s2 = time.perf_counter_ns()
                    shown = driver.reach_basket_confirm(tot_yen, tab=0)
                    s3 = time.perf_counter_ns()
                    err = _basket_mismatch(shown, tickets_k)
                    if err is not None:
                        mismatches.append(_scrub(err, credentials))
                    driver.cancel_basket(tab=0)
                    s4 = time.perf_counter_ns()

                    open_samples.append((s1 - s0) / 1e6)
                    fill_samples.append((s2 - s1) / 1e6)
                    confirm_samples.append((s3 - s2) / 1e6)
                    total_samples.append((s3 - s0) / 1e6)
                    cancel_samples.append((s4 - s3) / 1e6)

                basket_latencies[f"K{k}"] = {
                    "lines": k,
                    "open_ms": _latency_summary(open_samples),
                    "fill_ms": _latency_summary(fill_samples),
                    "confirm_ms": _latency_summary(confirm_samples),
                    "card_ready_to_confirm_ms": _latency_summary(
                        [f + c for f, c in zip(fill_samples, confirm_samples, strict=True)]
                    ),
                    "full_open_to_confirm_ms": _latency_summary(total_samples),
                    "cancel_ms": _latency_summary(cancel_samples),
                    "mismatches": mismatches,
                }

            # Refill benchmark (K=2 staged -> cancel + replace K=2 -> confirm -> cancel)
            refill_samples: list[float] = []
            tk_a = _tickets_for_k(primary_rid, 2)
            tk_b = [
                BasketTicket(primary_rid, tk_a[0].pool, "4", 100),
                BasketTicket(primary_rid, tk_a[1].pool, "5", 200),
            ]
            for _ in range(max(1, int(reps))):
                driver.open_race_card(primary_rid, tab=0)
                for tk in tk_a:
                    driver.fill_ticket(tk, tab=0)
                driver.reach_basket_confirm(sum(t.stake_yen for t in tk_a), tab=0)
                r0 = time.perf_counter_ns()
                driver.cancel_basket(tab=0)
                driver.open_race_card(primary_rid, tab=0)
                for tk in tk_b:
                    driver.fill_ticket(tk, tab=0)
                driver.reach_basket_confirm(sum(t.stake_yen for t in tk_b), tab=0)
                r1 = time.perf_counter_ns()
                refill_samples.append((r1 - r0) / 1e6)
                driver.cancel_basket(tab=0)

            zorome_result: dict[str, Any] | None = None
            if "BRACKET_QUINELLA" in avail_pools:
                tk_z = [BasketTicket(primary_rid, "BRACKET_QUINELLA", "8-8", 100)]
                z0 = time.perf_counter_ns()
                driver.open_race_card(primary_rid, tab=0)
                driver.fill_ticket(tk_z[0], tab=0)
                shown_z = driver.reach_basket_confirm(100, tab=0)
                z1 = time.perf_counter_ns()
                z_err = _basket_mismatch(shown_z, tk_z)
                driver.cancel_basket(tab=0)
                zorome_result = {
                    "combination": "8-8",
                    "open_fill_confirm_ms": round((z1 - z0) / 1e6, 2),
                    "ok": z_err is None,
                    "mismatch": None if z_err is None else _scrub(z_err, credentials),
                }

            park_result: dict[str, Any] | None = None
            if park_seconds > 0:
                tk_p = _tickets_for_k(primary_rid, 2)
                tot_p = sum(t.stake_yen for t in tk_p)
                driver.open_race_card(primary_rid, tab=0)
                for tk in tk_p:
                    driver.fill_ticket(tk, tab=0)
                driver.reach_basket_confirm(tot_p, tab=0)
                clk.sleep(float(park_seconds))
                p0 = time.perf_counter_ns()
                after_park = (
                    driver.read_basket_shown(tab=0)
                    if hasattr(driver, "read_basket_shown")
                    else driver.reach_basket_confirm(tot_p, tab=0)
                )
                p1 = time.perf_counter_ns()
                park_err = _basket_mismatch(after_park, tk_p)
                driver.cancel_basket(tab=0)
                park_result = {
                    "park_seconds": float(park_seconds),
                    "recheck_ms": round((p1 - p0) / 1e6, 2),
                    "survived": park_err is None,
                    "mismatch": None if park_err is None else _scrub(park_err, credentials),
                }

            # Multi-tab concurrency experiment (1 BrowserContext, >=2 tabs)
            rid_tab0 = primary_rid
            rid_tab1 = (
                capture.race_id(race_day, clean_venues[1], int(race_no))
                if len(clean_venues) >= 2
                else capture.race_id(race_day, clean_venues[0], min(12, int(race_no) + 1))
            )
            t_tab0 = [BasketTicket(rid_tab0, "WIN", "1", 100)]
            t_tab1 = [BasketTicket(rid_tab1, "WIN", "2", 200)]

            driver.open_race_card(rid_tab0, tab=0)
            driver.fill_ticket(t_tab0[0], tab=0)
            shown0_before = driver.reach_basket_confirm(100, tab=0)
            ok_before = _basket_mismatch(shown0_before, t_tab0) is None

            try:
                tab1 = driver.new_tab()
                open_tabs.append(tab1)
                if hasattr(driver, "_page_at"):
                    driver._page_at(tab1).set_default_timeout(8_000)
                driver.open_race_card(rid_tab1, tab=tab1)
                driver.fill_ticket(t_tab1[0], tab=tab1)
                shown1 = driver.reach_basket_confirm(200, tab=tab1)

                shown0_after_tab1 = (
                    driver.read_basket_shown(tab=0)
                    if hasattr(driver, "read_basket_shown")
                    else shown0_before
                )
                driver.cancel_basket(tab=tab1)
                shown0_after_cancel1 = (
                    driver.read_basket_shown(tab=0)
                    if hasattr(driver, "read_basket_shown")
                    else shown0_after_tab1
                )
                driver.reload_tab(tab=0)
                driver.cancel_basket(tab=0)

                ok_tab1 = _basket_mismatch(shown1, t_tab1) is None
                ok_after_set1 = _basket_mismatch(shown0_after_tab1, t_tab0) is None
                ok_after_cancel1 = _basket_mismatch(shown0_after_cancel1, t_tab0) is None
                multi_tab = {
                    "tabs_tested": len(open_tabs),
                    "tab0_race_id": rid_tab0,
                    "tab1_race_id": rid_tab1,
                    "tab0_ok_initial": ok_before,
                    "tab1_ok": ok_tab1,
                    "tab0_intact_after_tab1_confirm": ok_after_set1,
                    "tab0_intact_after_tab1_cancel": ok_after_cancel1,
                    "isolation": (
                        "tab_isolated"
                        if (ok_before and ok_tab1 and ok_after_set1 and ok_after_cancel1)
                        else "shared_or_clobbered"
                    ),
                }
            except Exception as tab_exc:
                try:
                    driver.cancel_basket(tab=0)
                except Exception:
                    pass
                multi_tab = {
                    "tabs_tested": len(open_tabs),
                    "tab0_race_id": rid_tab0,
                    "tab1_race_id": rid_tab1,
                    "tab0_ok_initial": ok_before,
                    "tab1_ok": False,
                    "tab0_intact_after_tab1_confirm": ok_before,
                    "tab0_intact_after_tab1_cancel": ok_before,
                    "isolation": "post_session_single_tab",
                    "note": _scrub(f"{type(tab_exc).__name__}", credentials),
                }
        finally:
            for t_idx in reversed(open_tabs):
                try:
                    driver.cancel_basket(tab=t_idx)
                except Exception:
                    pass

    elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6
    report_raw = {
        "day": race_day.isoformat(),
        "generated_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "venues": clean_venues,
        "race_no": int(race_no),
        "reps": int(reps),
        "login_ms": round(login_ms, 2),
        "total_elapsed_ms": round(elapsed_ms, 2),
        "pool_shapes": pool_shapes,
        "basket_latencies_ms": basket_latencies,
        "refill_k2_ms": _latency_summary(refill_samples),
        "zorome_waku_check": zorome_result,
        "park_check": park_result,
        "multi_tab": multi_tab,
    }
    serialized = _scrub(json.dumps(report_raw, ensure_ascii=False, indent=2), credentials)
    del credentials
    clean_payload = json.loads(serialized)

    out_dir = bench_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"{race_day.isoformat()}-{stamp}.json"
    out_path.write_text(json.dumps(clean_payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return clean_payload, out_path


@pat_app.command("bench")
def bench_command(
    day: Annotated[str | None, typer.Option("--day", help=DAY_HELP + " Default: today.")] = None,
    venue: Annotated[
        list[str] | None,
        typer.Option(
            "--venue", help="Venue code(s) on sale (NAK, HSN, CKY); repeat for multi-tab."
        ),
    ] = None,
    race: Annotated[int, typer.Option("--race", help="Race number on sale.")] = 1,
    reps: Annotated[int, typer.Option("--reps", help="Repetitions per basket size K.")] = 3,
    park_seconds: Annotated[
        float,
        typer.Option("--park-seconds", help="Optional parked-cart check duration in seconds."),
    ] = 0.0,
    headless: Annotated[bool, typer.Option("--headless", help="Hide the browser.")] = False,
) -> None:
    """Strictly paper-only PAT benchmark: probes 4-pool DOM selectors, times K=1..6 basket fills
    and refills (already-open card -> confirm screen), tests multi-tab isolation, cancels every
    cart, and writes sanitized JSON under $HORSETRACK_DATA_DIR/bets/pat-bench/. Never submits."""
    race_day = _day(day)
    venues = venue or ["NAK"]
    try:
        payload, out_path = run_pat_benchmark(
            race_day,
            venues=venues,
            race_no=race,
            reps=reps,
            park_seconds=park_seconds,
            headless=headless,
        )
    except (PatError, OSError, RuntimeError, ValueError) as exc:
        _fail(exc)
    typer.echo(
        f"PAT paper benchmark ({race_day.isoformat()}, login {payload['login_ms']:.0f} ms, "
        f"multi-tab={payload['multi_tab']['isolation']}):"
    )
    for k_key, stats in payload["basket_latencies_ms"].items():
        cr = stats["card_ready_to_confirm_ms"]
        fl = stats["full_open_to_confirm_ms"]
        typer.echo(
            f"  {k_key}: card_open->confirm p50={cr['p50_ms']}ms max={cr['max_ms']}ms | "
            f"menu->confirm p50={fl['p50_ms']}ms max={fl['max_ms']}ms "
            f"(mismatches={len(stats['mismatches'])})"
        )
    rf = payload["refill_k2_ms"]
    typer.echo(f"  refill_K2: p50={rf['p50_ms']}ms max={rf['max_ms']}ms")
    typer.echo(f"report: {out_path}")


@dataclass(frozen=True)
class AdaptivePass2Schedule:
    """Adaptive Pass-2 (`BET`) last-second deadline chain relative to close `C = post - close_s`:
    `last_poll < score < fill < click <= post - bet_offset_s < close`."""

    close_utc: datetime
    click_deadline_utc: datetime
    fill_deadline_utc: datetime
    score_deadline_utc: datetime
    last_poll_deadline_utc: datetime
    t2_target_stamp_utc: datetime
    compute_budget_s: float
    fill_budget_s: float
    poll_budget_s: float
    click_margin_s: float


def compute_adaptive_pass2_schedule(
    post_utc: datetime,
    *,
    close_s: float = 60.0,
    bet_offset_s: float = 66.0,
    t_model_compute_p95_s: float = 0.45,
    t_sentinel_http_p95_s: float = 0.50,
    t_pat_fill_confirm_p95_s: float = 0.65,
    t_pat_submit_s: float = 1.80,
    t_safety_s: float = 3.70,
) -> AdaptivePass2Schedule:
    """Compute the adaptive last-second Pass-2 (`BET`) polling, model-scoring, PAT fill+confirm,
    and submit-click deadlines guaranteeing strict `<= post - bet_offset_s` (`66s`) causality."""
    if post_utc.utcoffset() is None:
        raise ValueError(f"post_utc must be aware: {post_utc!r}")
    if (
        close_s <= 0
        or min(
            t_model_compute_p95_s,
            t_sentinel_http_p95_s,
            t_pat_fill_confirm_p95_s,
            t_pat_submit_s,
            t_safety_s,
        )
        < 0
    ):
        raise ValueError("close_s must be > 0 and latency budgets must be >= 0")

    close_utc = (post_utc - timedelta(seconds=float(close_s))).astimezone(UTC)
    causal_cap_utc = (post_utc - timedelta(seconds=float(bet_offset_s))).astimezone(UTC)
    min_causal_margin_s = max(0.5, float(bet_offset_s) - float(close_s))
    click_margin_s = max(min_causal_margin_s, float(t_pat_submit_s) + float(t_safety_s))
    click_deadline_utc = min(
        causal_cap_utc, close_utc - timedelta(seconds=click_margin_s)
    ).astimezone(UTC)

    fill_budget_s = max(0.20, float(t_pat_fill_confirm_p95_s))
    fill_deadline_utc = (click_deadline_utc - timedelta(seconds=fill_budget_s)).astimezone(UTC)

    compute_budget_s = max(0.20, 1.25 * float(t_model_compute_p95_s) + 0.10)
    score_deadline_utc = (fill_deadline_utc - timedelta(seconds=compute_budget_s)).astimezone(UTC)

    poll_budget_s = max(0.15, float(t_sentinel_http_p95_s))
    last_poll_deadline_utc = (score_deadline_utc - timedelta(seconds=poll_budget_s)).astimezone(UTC)
    t2_target_stamp_utc = (post_utc - timedelta(seconds=120.0)).astimezone(UTC)
    return AdaptivePass2Schedule(
        close_utc=close_utc,
        click_deadline_utc=click_deadline_utc,
        fill_deadline_utc=fill_deadline_utc,
        score_deadline_utc=score_deadline_utc,
        last_poll_deadline_utc=last_poll_deadline_utc,
        t2_target_stamp_utc=t2_target_stamp_utc,
        compute_budget_s=round(compute_budget_s, 4),
        fill_budget_s=round(fill_budget_s, 4),
        poll_budget_s=round(poll_budget_s, 4),
        click_margin_s=round(click_margin_s, 4),
    )


class AdaptiveLatencyTracker:
    """Rolling p95 latency tracker across live races (seeded with measured `pat bench` and local
    606-feature scoring priors) so Pass 2 (`BET`) adapts dynamically to JRA HTTP, model compute,
    and PAT fill/submit speed."""

    def __init__(
        self,
        *,
        prior_model_compute_s: float = 0.45,
        prior_sentinel_http_s: float = 0.50,
        prior_pat_fill_confirm_s: float = 0.70,
        prior_pat_submit_s: float = 1.80,
        safety_s: float = 3.70,
        window: int = 24,
    ) -> None:
        self._window = max(4, int(window))
        self.safety_s = float(safety_s)
        self._model_s: list[float] = [float(prior_model_compute_s)]
        self._sentinel_s: list[float] = [float(prior_sentinel_http_s)]
        self._fill_s: list[float] = [float(prior_pat_fill_confirm_s)]
        self._submit_s: list[float] = [float(prior_pat_submit_s)]

    @staticmethod
    def _p95(vals: Sequence[float], floor: float, cap: float) -> float:
        ordered = sorted(max(floor, min(cap, float(v))) for v in vals)
        idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
        return float(ordered[idx])

    def _push(self, buf: list[float], val: float) -> None:
        if val >= 0.0 and not (val != val):
            buf.append(float(val))
            if len(buf) > self._window:
                del buf[: len(buf) - self._window]

    def record_model_compute(self, seconds: float) -> None:
        self._push(self._model_s, seconds)

    def record_sentinel_http(self, seconds: float) -> None:
        self._push(self._sentinel_s, seconds)

    def record_pat_fill_confirm(self, seconds: float) -> None:
        self._push(self._fill_s, seconds)

    def record_pat_submit(self, seconds: float) -> None:
        self._push(self._submit_s, seconds)

    def schedule_for(
        self,
        post_utc: datetime,
        *,
        close_s: float = 60.0,
        bet_offset_s: float = 66.0,
    ) -> AdaptivePass2Schedule:
        return compute_adaptive_pass2_schedule(
            post_utc,
            close_s=close_s,
            bet_offset_s=bet_offset_s,
            t_model_compute_p95_s=self._p95(self._model_s, 0.10, 6.0),
            t_sentinel_http_p95_s=self._p95(self._sentinel_s, 0.10, 4.0),
            t_pat_fill_confirm_p95_s=self._p95(self._fill_s, 0.25, 5.0),
            t_pat_submit_s=self._p95(self._submit_s, 0.80, 6.0),
            t_safety_s=self.safety_s,
        )


def _merge_odds_with_sentinel(
    base_rows: Sequence[Mapping[str, Any]],
    sentinel_rows: Sequence[Mapping[str, Any]],
    *,
    race_id: str,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = [dict(r) for r in base_rows]
    for sr in sentinel_rows:
        row = dict(sr)
        row.setdefault("race_id", race_id)
        for ts_col in ("fetched_utc", "snapshot_utc", "source_update_utc"):
            val = row.get(ts_col)
            if isinstance(val, datetime):
                row[ts_col] = _iso(val)
        if row.get("snapshot_utc") is None and row.get("fetched_utc") is not None:
            row["snapshot_utc"] = row["fetched_utc"]
        merged.append(row)
    return merged


def recover_pass1_slips_from_logs(
    day: date,
    race_id: str,
    *,
    armed_now: bool,
    limits: PlacerLimits | None = None,
    pass1_pools: Sequence[str] = ("WIN", "BRACKET_QUINELLA", "TRIO"),
) -> tuple[list[dict[str, Any]], bool]:
    """Recover durable Pass-1 (`T-3`) committed slips for `race_id` across process restarts,
    strictly separating paper rehearsal lines from real money exposure (Astra #2 + Fable M4):
    - When `armed_now=True`: recovers ONLY real-money lines whose latest `submission_key` status is
      `PLACED`, `UNCONFIRMED`, or `SUBMITTING` (never `PAPER`, `REFUSED`, `CANCELLED`, or
      `REJECTED`).
    - When `armed_now=False`: recovers `PAPER` lines for `race_id` in `pass1_pools`.
    Enriches recovered slips with scoring covariance metadata (`sd_ticket`, `se_meta_est`,
    `payout_rate_race`, `horse_ids`, `ticket_key`) from `playbook_log_path(day)` when present."""
    from horsetrack.countries.japan.bets import playbook_live as pl_live

    lim = load_placer_limits() if limits is None else limits
    blog = BetLog(
        bet_log_path(day),
        day=day,
        limits=Limits(
            day_cap_yen=lim.day_cap_yen,
            flat_stake_yen=lim.flat_stake_yen,
            min_stake_yen=lim.min_stake_yen,
            max_stake_yen=lim.max_stake_yen,
        ),
    )
    records = blog.read()
    pool_set = {str(p).upper() for p in pass1_pools}

    shadow_meta: dict[tuple[str, str], dict[str, Any]] = {}
    pl_path = pl_live.playbook_log_path(day)
    if pl_path.is_file():
        try:
            for s_rec in pl_live.verify_playbook_log(pl_path):
                if str(s_rec.get("race_id")) == race_id and str(s_rec.get("pass_horizon")) == "T-3":
                    s_pool = str(s_rec.get("pool") or "")
                    s_comb = basket_to_log_combination(str(s_rec.get("combination") or ""))
                    shadow_meta[(s_pool, s_comb)] = dict(s_rec)
        except Exception:
            shadow_meta = {}

    recovered: list[dict[str, Any]] = []
    if armed_now:
        last_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        for rec in records:
            if (
                rec.get("source") == PLACER
                and str(rec.get("race_id")) == race_id
                and str(rec.get("pool")) in pool_set
                and rec.get("attempt") in SUBMITTED
            ):
                last_by_key[submission_key(rec)] = rec
        for rec in last_by_key.values():
            if rec.get("attempt") in (PLACED, UNCONFIRMED, SUBMITTING):
                p_name = str(rec["pool"])
                c_str = basket_to_log_combination(str(rec["combination"]))
                meta_s = dict(shadow_meta.get((p_name, c_str), {}))
                meta_s.update(
                    {
                        "race_id": race_id,
                        "pool": p_name,
                        "combination": c_str,
                        "stake_yen": int(rec["stake_yen"]),
                    }
                )
                meta_s.setdefault("ticket_key", c_str)
                recovered.append(meta_s)
    else:
        seen_paper: dict[tuple[str, str], dict[str, Any]] = {}
        for rec in records:
            if (
                rec.get("source") == PLACER
                and str(rec.get("race_id")) == race_id
                and str(rec.get("pool")) in pool_set
                and rec.get("attempt") == PAPER
            ):
                p_name = str(rec["pool"])
                c_str = basket_to_log_combination(str(rec["combination"]))
                seen_paper[(p_name, c_str)] = rec
        for (p_name, c_str), rec in seen_paper.items():
            meta_s = dict(shadow_meta.get((p_name, c_str), {}))
            meta_s.update(
                {
                    "race_id": race_id,
                    "pool": p_name,
                    "combination": c_str,
                    "stake_yen": int(rec["stake_yen"]),
                }
            )
            meta_s.setdefault("ticket_key", c_str)
            recovered.append(meta_s)

    return recovered, len(recovered) > 0


def _record_true_attempt_latencies(lat: AdaptiveLatencyTracker, timing: Mapping[str, Any]) -> None:
    """Record unclipped `slip_ready_utc - prefill_start_utc` and `receipt_utc - submit_utc`
    directly from `Placer.last_basket_timing` (Astra #10 + Fable M5)."""
    p_start = _instant(str(timing.get("prefill_start_utc") or ""))
    s_ready = _instant(str(timing.get("slip_ready_utc") or ""))
    if p_start is not None and s_ready is not None and s_ready >= p_start:
        lat.record_pat_fill_confirm((s_ready - p_start).total_seconds())
    sub_at = _instant(str(timing.get("submit_utc") or ""))
    rec_at = _instant(str(timing.get("receipt_utc") or ""))
    if sub_at is not None and rec_at is not None and rec_at >= sub_at:
        lat.record_pat_submit((rec_at - sub_at).total_seconds())


def execute_two_pass_race(
    placer: Placer,
    *,
    race_id: str,
    post_utc: datetime,
    decision: str = "playbook_v4",
    has_pass2: bool = True,
    load_race_odds: Callable[[], Sequence[Mapping[str, Any]]],
    score_pass: Callable[..., list[dict[str, Any]]],
    sentinel_reader: Callable[[], MultiPoolBoard] | None = None,
    tracker: AdaptiveLatencyTracker | None = None,
    on_attempt: Callable[[str, BasketAttempt], None] | None = None,
    refresh_limits: Callable[[], None] | None = None,
) -> list[BasketAttempt]:
    """Execute Two-Pass live placement for `race_id`:
    - Pass 1 (`T-3`): recover any already-committed Pass-1 exposure from disk, otherwise
      pre-position card, score `WIN`, `BRACKET_QUINELLA`, `TRIO` at `post - 180s`, submit basket,
      and lock `committed_t3_slips`.
    - Pass 2 (`BET`): keep card pre-positioned on `race_id`, poll 1Hz `jra_multipool_sentinel` from
      `T-2:05` up to `last_poll_deadline_utc` (short-circuiting immediately ONLY when `T-2` stamp
      `post - 120s` lands with `all_pools_ready=True`), score `PLACE`, `QUINELLA` conditioned on
      mode-matched `prior_t3_slips` cross-covariance, and fire before `click_deadline_utc`."""
    lat = AdaptiveLatencyTracker() if tracker is None else tracker
    attempts: list[BasketAttempt] = []

    if refresh_limits is not None:
        refresh_limits()
    sched0 = lat.schedule_for(post_utc, close_s=float(placer.limits.close_s))
    if placer._killed() or placer.clock.now() >= sched0.score_deadline_utc:
        return attempts

    armed_p1 = is_armed(placer.day, now=placer.clock.now())
    committed_t3_slips, pass1_already_done = recover_pass1_slips_from_logs(
        placer.day, race_id, armed_now=armed_p1, limits=placer.limits
    )

    # --- Pass 1 (`T-3`) ---
    t3_due_utc = post_utc - PICK_BEFORE
    if not pass1_already_done and (
        placer.clock.now() <= post_utc - timedelta(seconds=120.0) or not has_pass2
    ):
        pre_open_t3 = t3_due_utc - timedelta(seconds=12.0)
        if placer.clock.now() < pre_open_t3:
            placer._sleep_until(pre_open_t3)
        if placer._killed():
            return attempts
        try:
            placer._login()
            if not (
                getattr(placer.driver, "_card_open", True)
                and getattr(placer.driver, "_race_id", None) == race_id
            ):
                placer.driver.open_race_card(race_id)
        except Exception as pre_exc:
            log.warning("%s: T-3 card pre-open deferred (%s)", race_id, type(pre_exc).__name__)
            placer._login_ok = None
            if hasattr(placer.driver, "_card_open"):
                placer.driver._card_open = False

        placer._sleep_until(t3_due_utc)
        if placer._killed():
            return attempts
        if refresh_limits is not None:
            refresh_limits()
        try:
            odds_t3 = [dict(r) for r in load_race_odds()]
            now_t3 = placer.clock.now()
            c0 = time.perf_counter()
            slips_t3 = score_pass(
                race_id,
                pass_horizon="T-3",
                as_of_utc=now_t3,
                odds_rows=odds_t3,
                prior_t3_slips=None,
            )
            c_dt = max(time.perf_counter() - c0, (placer.clock.now() - now_t3).total_seconds())
            lat.record_model_compute(c_dt)
        except (PatError, ValueError, OSError, RuntimeError) as sc_exc:
            log.warning("%s [T-3]: scoring fault isolated (%s)", race_id, sc_exc)
            slips_t3 = []

        if slips_t3:
            b_t3 = [
                BasketTicket(race_id, str(s["pool"]), str(s["combination"]), int(s["stake_yen"]))
                for s in slips_t3
            ]
            try:
                att_t3 = placer.attempt_basket(
                    b_t3,
                    post_utc=post_utc,
                    decision=decision,
                    test=False,
                    cutoff_utc=sched0.click_deadline_utc,
                    card_already_open=True,
                )
            except PatError as att_exc:
                log.warning("%s [T-3]: pre-click driver fault isolated (%s)", race_id, att_exc)
                placer._login_ok = None
                if hasattr(placer.driver, "_card_open"):
                    placer.driver._card_open = False
                att_t3 = BasketAttempt(
                    race_id=race_id,
                    tickets=tuple(b_t3),
                    total_yen=sum(int(t.stake_yen) for t in b_t3),
                    outcome=REFUSED,
                    reason=str(att_exc),
                )
            _record_true_attempt_latencies(lat, placer.last_basket_timing)
            attempts.append(att_t3)
            if att_t3.outcome in (PLACED, PAPER, UNCONFIRMED):
                committed_t3_slips = [dict(s) for s in slips_t3]
                armed_p1 = att_t3.outcome in (PLACED, UNCONFIRMED)
            if on_attempt is not None:
                on_attempt("T-3", att_t3)

    if not has_pass2 or placer._killed():
        return attempts

    # --- Pass 2 (`BET`, pre-positioned 1Hz sentinel + adaptive last-second fire) ---
    sched = lat.schedule_for(post_utc, close_s=float(placer.limits.close_s))
    if placer.clock.now() > sched.score_deadline_utc:
        return attempts

    try:
        placer._login()
        if not (
            getattr(placer.driver, "_card_open", True)
            and getattr(placer.driver, "_race_id", None) == race_id
        ):
            placer.driver.open_race_card(race_id)
    except Exception as pre2_exc:
        log.warning("%s: Pass-2 card pre-open deferred (%s)", race_id, type(pre2_exc).__name__)
        placer._login_ok = None
        if hasattr(placer.driver, "_card_open"):
            placer.driver._card_open = False

    poll_start_utc = post_utc - timedelta(seconds=125.0)
    if placer.clock.now() < poll_start_utc:
        placer._sleep_until(min(poll_start_utc, sched.last_poll_deadline_utc))

    latest_sentinel_rows: list[dict[str, Any]] = []
    if sentinel_reader is not None:
        while not placer._killed():
            sched = lat.schedule_for(post_utc, close_s=float(placer.limits.close_s))
            now_p = placer.clock.now()
            if now_p > sched.last_poll_deadline_utc:
                break
            p0 = time.perf_counter()
            try:
                board = sentinel_reader()
            except Exception as poll_exc:
                log.warning(
                    "%s: Pass-2 sentinel poll failed (%s)", race_id, type(poll_exc).__name__
                )
                board = None
            p_dt = max(time.perf_counter() - p0, (placer.clock.now() - now_p).total_seconds())
            lat.record_sentinel_http(p_dt)
            if board is not None and board.rows:
                latest_sentinel_rows = [dict(r) for r in board.rows]
                if (
                    board.all_pools_ready
                    and board.stamp_utc is not None
                    and board.stamp_utc >= sched.t2_target_stamp_utc
                ):
                    break
            sched = lat.schedule_for(post_utc, close_s=float(placer.limits.close_s))
            next_tick = max(now_p + timedelta(seconds=1.0), placer.clock.now())
            if next_tick > sched.last_poll_deadline_utc:
                break
            if next_tick > placer.clock.now():
                placer._sleep_until(next_tick)
    else:
        placer._sleep_until(sched.score_deadline_utc)

    if placer._killed():
        return attempts
    if refresh_limits is not None:
        refresh_limits()
    sched = lat.schedule_for(post_utc, close_s=float(placer.limits.close_s))
    now_bet = placer.clock.now()
    if now_bet > sched.score_deadline_utc:
        return attempts

    armed_p2 = is_armed(placer.day, now=now_bet)
    if armed_p2 != armed_p1:
        committed_t3_slips, _ = recover_pass1_slips_from_logs(
            placer.day, race_id, armed_now=armed_p2, limits=placer.limits
        )

    try:
        odds_bet = _merge_odds_with_sentinel(
            load_race_odds(), latest_sentinel_rows, race_id=race_id
        )
        c2_0 = time.perf_counter()
        slips_bet = score_pass(
            race_id,
            pass_horizon="BET",
            as_of_utc=min(now_bet, sched.click_deadline_utc),
            odds_rows=odds_bet,
            prior_t3_slips=committed_t3_slips,
        )
        c2_dt = max(time.perf_counter() - c2_0, (placer.clock.now() - now_bet).total_seconds())
        lat.record_model_compute(c2_dt)
    except (PatError, ValueError, OSError, RuntimeError) as sc2_exc:
        log.warning("%s [BET]: scoring fault isolated (%s)", race_id, sc2_exc)
        slips_bet = []

    if slips_bet:
        b_bet = [
            BasketTicket(race_id, str(s["pool"]), str(s["combination"]), int(s["stake_yen"]))
            for s in slips_bet
        ]
        try:
            att_bet = placer.attempt_basket(
                b_bet,
                post_utc=post_utc,
                decision=decision,
                test=False,
                cutoff_utc=sched.click_deadline_utc,
                card_already_open=True,
            )
        except PatError as att2_exc:
            log.warning("%s [BET]: pre-click driver fault isolated (%s)", race_id, att2_exc)
            placer._login_ok = None
            if hasattr(placer.driver, "_card_open"):
                placer.driver._card_open = False
            att_bet = BasketAttempt(
                race_id=race_id,
                tickets=tuple(b_bet),
                total_yen=sum(int(t.stake_yen) for t in b_bet),
                outcome=REFUSED,
                reason=str(att2_exc),
            )
        _record_true_attempt_latencies(lat, placer.last_basket_timing)
        attempts.append(att_bet)
        if on_attempt is not None:
            on_attempt("BET", att_bet)

    return attempts


def _parse_jra_official_completed_runners(
    html_body: bytes | str,
    *,
    race_id: str,
    post_utc: datetime,
    surface: str,
) -> list[dict[str, Any]]:
    """Parse official JRA `レース結果` finishing table rows (`finish_pos`, `horse_no`, `bracket`,
    `win_odds`, `style_early_pct`) so development-day `intraday_draw_bias` and
    `intraday_front_bias` update causally as earlier races finish (`post + 30 min <= cutoff`)."""
    from bs4 import BeautifulSoup

    doc = (
        BeautifulSoup(html_body, "lxml")
        if isinstance(html_body, str)
        else op.soup(bytes(html_body))
    )
    rows_raw: list[dict[str, Any]] = []
    for tr in doc.select("table tbody tr"):
        tds = tr.find_all(["td", "th"])
        if len(tds) < 4:
            continue
        place_txt = re.sub(r"\s+", "", tds[0].get_text() or "")
        if not place_txt.isdigit():
            continue
        fin_pos = int(place_txt)
        waku_el = tr.select_one("td.waku")
        num_el = tr.select_one("td.num")
        odds_el = tr.select_one("td.odds_popular, td.odds")
        corner_el = tr.select_one("td.corner")
        h_txt = re.sub(r"\s+", "", num_el.get_text() if num_el else tds[2].get_text())
        if not h_txt.isdigit():
            continue
        h_no = int(h_txt)
        brk_m = re.search(r"([1-8])", (waku_el.get_text() if waku_el else "") or str(waku_el or ""))
        brk = int(brk_m.group(1)) if brk_m else min(h_no, 8)
        od_val: float | None = None
        if odds_el is not None:
            od_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", odds_el.get_text(" ") or "")
            if od_m:
                od_val = float(od_m.group(1))
        first_corner: int | None = None
        if corner_el is not None:
            c_m = re.search(r"([0-9]{1,2})", corner_el.get_text(" ") or "")
            if c_m:
                first_corner = int(c_m.group(1))
        rows_raw.append(
            {
                "finish_pos": fin_pos,
                "horse_no": h_no,
                "draw": h_no,
                "bracket": brk,
                "win_odds": od_val,
                "first_corner": first_corner,
            }
        )
    if len(rows_raw) < 2:
        return []
    fs = len(rows_raw)
    parts_rid = race_id.split(":")
    r_day_s, ven = parts_rid[1], parts_rid[2]
    out: list[dict[str, Any]] = []
    for item in rows_raw:
        fc = item["first_corner"]
        early_pct = (
            float(fc - 1) / float(max(fs - 1, 1)) if (fc is not None and 1 <= fc <= fs) else None
        )
        out.append(
            {
                "race_id": race_id,
                "race_date": r_day_s,
                "venue": ven,
                "surface": surface,
                "post_utc": _iso(post_utc),
                "completed": True,
                "field_size": fs,
                "horse_no": item["horse_no"],
                "draw": item["draw"],
                "bracket": item["bracket"],
                "finish_pos": item["finish_pos"],
                "win_odds": item["win_odds"],
                "odds_d": item["win_odds"],
                "style_early_pct": early_pct,
            }
        )
    return out


def _ingest_live_completed_results_for_bias(
    fetcher: Fetcher,
    *,
    race_date: date,
    day_dir: Path,
    venues: Sequence[str],
    posts_by_race: Mapping[str, datetime],
    cards_by_race: Mapping[str, Mapping[str, Any]],
    as_of_utc: datetime,
) -> None:
    """Persist completed official JRA runner results (`post_utc + 30 min <= as_of_utc`) to
    `<day_dir>/completed_results.jsonl` on development days so `compute_intraday_track_bias` sees
    real completed races intraday without waiting for evening compaction (Astra #13)."""
    from horsetrack.core.eval.holdout import is_holdout_day

    if is_holdout_day(COUNTRY, race_date):
        return
    eligible = {
        rid: p_dt
        for rid, p_dt in posts_by_race.items()
        if p_dt + timedelta(minutes=30.0) <= as_of_utc
    }
    if not eligible:
        return
    out_file = day_dir / "completed_results.jsonl"
    already_have: set[str] = set()
    if out_file.is_file():
        try:
            for line in out_file.read_text("utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, dict) and obj.get("race_id"):
                        already_have.add(str(obj["race_id"]))
        except Exception:
            pass
    missing = {rid for rid in eligible if rid not in already_have}
    if not missing:
        return
    new_rows: list[dict[str, Any]] = []
    for ven in sorted({v.strip().upper() for v in venues if v.strip()}):
        if not any(r.startswith(f"jra:{race_date.isoformat()}:{ven}:") for r in missing):
            continue
        try:
            _, race_list = capture._race_list(
                fetcher, capture.RESULTS_MENU, "official_results_racelist", race_date, ven
            )
        except Exception:
            continue
        for r_no, row in op.race_rows(race_list):
            rid_c = capture.race_id(race_date, ven, r_no)
            if rid_c not in missing:
                continue
            res_lk = next(
                (
                    lk
                    for a in row.find_all("a")
                    if (lk := op.link_of(a)) is not None and lk.path == op.RESULTS_PATH
                ),
                None,
            )
            if res_lk is None:
                continue
            try:
                page = capture._get(fetcher, "official_results", res_lk, race_date.year)
                surf_c = str((cards_by_race.get(rid_c) or {}).get("surface") or "turf")
                parsed_r = _parse_jra_official_completed_runners(
                    page.body, race_id=rid_c, post_utc=eligible[rid_c], surface=surf_c
                )
            except Exception:
                continue
            if parsed_r:
                new_rows.extend(parsed_r)
    if new_rows:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "a", encoding="utf-8") as fh:
            for r_obj in new_rows:
                fh.write(json.dumps(r_obj, ensure_ascii=False) + "\n")


@pat_app.command("playbook")
def playbook_pat_command(
    day: Annotated[str, typer.Option("--day", help=DAY_HELP)],
    venue: Annotated[
        list[str] | None,
        typer.Option(
            "--venue", help="Venue code(s) (NAK, HSN, CKY); repeat it. Default: every active venue."
        ),
    ] = None,
    decision: Annotated[
        str,
        typer.Option(
            "--decision",
            help="Decision label checked against betting.yaml placer_whitelist when armed.",
        ),
    ] = "playbook_v4",
    policy: Annotated[
        str,
        typer.Option("--policy", help="Playbook staking policy: aggressive, moderate, flat_1000."),
    ] = "aggressive",
    max_stake_yen: Annotated[
        int | None,
        typer.Option("--max-stake-yen", help="Optional per-ticket cap override (¥100 step)."),
    ] = None,
    bundle_dir: Annotated[
        Path | None,
        typer.Option("--bundle-dir", help="Optional live playbook bundle directory override."),
    ] = None,
    headless: Annotated[bool, typer.Option("--headless", help="Hide the browser.")] = False,
) -> None:
    """Walk the day's upcoming races in post order across active venues, executing Two-Pass live
    placement (`T-3` Pass 1 for `WIN`, `BRACKET_QUINELLA`, `TRIO` + pre-positioned 1Hz adaptive
    last-second `BET` Pass 2 for `PLACE`, `QUINELLA`) through `Placer.attempt_basket` (paper unless
    armed AND `--decision` is on `betting.yaml`'s `placer_whitelist`)."""
    from horsetrack.countries.japan import odds_log
    from horsetrack.countries.japan.bets import playbook_live as pl_live
    from horsetrack.countries.japan.board import snapshot
    from horsetrack.countries.japan.logger.log_day import make_fetcher

    race_day = _day(day)
    clock = SystemClock()
    try:
        with _acquire_placer_lock(race_day):
            eff_limits, armed_now = resolve_playbook_limits(
                race_day, decision=decision, now=clock.now()
            )
            bundle = pl_live.load_playbook_bundle(bundle_dir)
            active_clock = pl_live._resolve_active_clock(bundle)
            has_pass2 = "BET" in active_clock
            day_dir = snapshot.jra_day_dir(race_day, None)
            odds_cache: dict[Path, tuple[int, int, dict[str, list[dict[str, Any]]]]] = {}

            with make_fetcher() as live_fetcher:
                venues = [
                    v.upper() for v in venue or capture.discover_venues(live_fetcher, race_day)
                ]
                races = {
                    capture.race_id(race_day, v, no): post
                    for v in venues
                    for no, post in capture.read_post_times(live_fetcher, race_day, v).items()
                }
                mode = (
                    "ARMED: real submissions"
                    if armed_now
                    else "paper (unarmed; remote arm hot-reloads)"
                )
                clock_desc = "two-pass T-3 + adaptive BET" if has_pass2 else "single-pass T-3"
                typer.echo(
                    f"{race_day.isoformat()}: {len(races)} races at {', '.join(venues)} "
                    f"[{bundle.live_spec.get('recommended', {}).get('variant', 'playbook')} | "
                    f"{clock_desc}]; {mode}"
                )
                day_iso = race_day.isoformat()
                typer.echo(
                    f"remote arm: horsetrack japan bets pat arm --day {day_iso} --yes | "
                    f"disarm: horsetrack japan bets pat disarm --day {day_iso} | "
                    f"stop: touch {kill_switch_path(race_day)}"
                )

                # When started overnight, wake at 09:00 JST (at least 45 min before first post) to
                # pull live JRA going and build the full day runner feature frame (~75s), leaving a
                # 40-minute buffer before R1's T-3 pass in case any morning feed needs attention.
                def _try_going_live_refresh() -> None:
                    try:
                        from horsetrack.countries.japan.jra.going_measurements import (
                            going_live_command,
                        )

                        going_live_command()
                    except Exception as g_exc:
                        log.warning("live going refresh skipped (%s)", g_exc)

                try:
                    refresh_live_board(
                        race_day,
                        venues=venues,
                        posts_by_race=races,
                        fetch_live_results=False,
                    )
                except Exception as init_b_exc:
                    log.warning("initial live board write skipped: %s", init_b_exc)

                last_going_refresh_utc: list[datetime | None] = [None]
                if races:
                    first_post_utc = min(races.values())
                    nine_am_utc = datetime(
                        race_day.year, race_day.month, race_day.day, 9, 0, tzinfo=JST
                    ).astimezone(UTC)
                    pre_r1_wake = min(nine_am_utc, first_post_utc - timedelta(minutes=45))
                    if clock.now() < pre_r1_wake - timedelta(minutes=2):
                        typer.echo(
                            f"sleeping until {pre_r1_wake.astimezone(JST):%H:%M:%S} JST "
                            "(>=45m before first race) for morning going & feature build..."
                        )
                        while clock.now() < pre_r1_wake:
                            if kill_switch_path(race_day).exists():
                                break
                            rem_s = (pre_r1_wake - clock.now()).total_seconds()
                            if rem_s <= 0:
                                break
                            clock.sleep(min(rem_s, 15.0))
                        if not kill_switch_path(race_day).exists():
                            _try_going_live_refresh()
                            last_going_refresh_utc[0] = clock.now()

                if last_going_refresh_utc[0] is None:
                    _try_going_live_refresh()
                    last_going_refresh_utc[0] = clock.now()

                t_feat0 = time.perf_counter()
                day_runner_feats = pl_live._resolve_day_runner_features(
                    race_day,
                    bundle=bundle,
                    day_dir=day_dir,
                    runner_features=None,
                    runner_features_path=None,
                )
                n_rf = 0 if day_runner_feats is None else len(day_runner_feats)
                n_rc = (
                    0
                    if (day_runner_feats is None or "race_id" not in day_runner_feats.columns)
                    else int(day_runner_feats["race_id"].nunique())
                )
                typer.echo(
                    f"morning feature build ready in {time.perf_counter() - t_feat0:.1f}s "
                    f"({n_rf} runners across {n_rc} races); waiting for first pass..."
                )
                try:
                    refresh_live_board(
                        race_day,
                        venues=venues,
                        posts_by_race=races,
                        fetch_live_results=False,
                    )
                except Exception as wake_b_exc:
                    log.warning("post-wake live board write skipped: %s", wake_b_exc)
                tracker = AdaptiveLatencyTracker()
                results: list[BasketAttempt] = []
                with PlaywrightDriver(PAT_BASE_URL, headless=headless) as driver:
                    placer = Placer(race_day, driver=driver, clock=clock, limits=eff_limits)
                    placer._holds_day_lock = True
                    placer._reconcile()
                    if placer._killed():
                        typer.echo(
                            f"kill switch {kill_switch_path(race_day)} is set: stopping", err=True
                        )
                        raise typer.Exit(EXIT_REFUSED)
                    for rid, post_utc in sorted(races.items(), key=lambda item: (item[1], item[0])):
                        if placer._killed():
                            break
                        ven_code, rno = _venue_and_race(rid)
                        log_file = day_dir / f"{ven_code}.jsonl.gz"

                        def _refresh_lim() -> None:
                            try:
                                placer.limits, _ = resolve_playbook_limits(
                                    race_day, decision=decision, now=clock.now()
                                )
                            except Exception as lim_exc:
                                log.warning(
                                    "keeping previous limits after reload error (%s)", lim_exc
                                )

                        def _load_odds(
                            lf: Path = log_file, target_rid: str = rid
                        ) -> list[dict[str, Any]]:
                            if not lf.is_file():
                                return []
                            st = lf.stat()
                            prev_c = odds_cache.get(lf)
                            if (
                                prev_c is not None
                                and prev_c[0] == st.st_mtime_ns
                                and prev_c[1] == st.st_size
                            ):
                                return list(prev_c[2].get(target_rid, ()))
                            by_r: dict[str, list[dict[str, Any]]] = {}
                            for row_o in odds_log.read_rows(lf):
                                r_key = str(row_o.get("race_id") or "")
                                if r_key:
                                    by_r.setdefault(r_key, []).append(row_o)
                            odds_cache[lf] = (st.st_mtime_ns, st.st_size, by_r)
                            return list(by_r.get(target_rid, ()))

                        def _score_pass(
                            target_rid: str,
                            *,
                            pass_horizon: str,
                            as_of_utc: datetime,
                            odds_rows: Sequence[Mapping[str, Any]],
                            prior_t3_slips: Sequence[Mapping[str, Any]] | None = None,
                            vc: str = ven_code,
                            p_utc: datetime = post_utc,
                        ) -> list[dict[str, Any]]:
                            if not odds_rows:
                                typer.echo(
                                    f"{target_rid} [{pass_horizon}]: no live odds rows yet; pass"
                                )
                                return []
                            all_cards: dict[str, dict[str, Any]] = {}
                            for v_c in venues:
                                all_cards.update(
                                    pl_live.load_venue_cards(day_dir, v_c, as_of_utc=as_of_utc)
                                )
                            if pass_horizon == "T-3":
                                prev_g = last_going_refresh_utc[0]
                                if prev_g is None or (clock.now() - prev_g) >= timedelta(
                                    minutes=15
                                ):
                                    _try_going_live_refresh()
                                    last_going_refresh_utc[0] = clock.now()
                                _ingest_live_completed_results_for_bias(
                                    live_fetcher,
                                    race_date=race_day,
                                    day_dir=day_dir,
                                    venues=venues,
                                    posts_by_race=races,
                                    cards_by_race=all_cards,
                                    as_of_utc=as_of_utc,
                                )
                            comp_res = pl_live._resolve_completed_results(
                                race_day,
                                day_dir=day_dir,
                                venues=venues,
                                posts_by_race=races,
                                cards_by_race=all_cards,
                            )
                            slips = pl_live.score_live_race(
                                target_rid,
                                post_utc=p_utc,
                                odds_rows=odds_rows,
                                bundle=bundle,
                                pass_horizon=pass_horizon,
                                as_of_utc=as_of_utc,
                                policy=policy,
                                max_stake_yen=max_stake_yen,
                                prior_t3_slips=prior_t3_slips,
                                runner_features=day_runner_feats,
                                race_meta=all_cards.get(target_rid),
                                completed_results=comp_res,
                            )
                            if slips:
                                try:
                                    pl_live.append_playbook_records(
                                        pl_live.playbook_log_path(race_day), slips
                                    )
                                except Exception as log_exc:
                                    log.warning(
                                        "shadow playbook log append skipped for %s [%s]: %s",
                                        target_rid,
                                        pass_horizon,
                                        log_exc,
                                    )
                            else:
                                typer.echo(
                                    f"{target_rid} [{pass_horizon}]: 0 positive-LCB tickets; pass"
                                )
                            return slips

                        def _on_attempt(
                            pass_h: str, res_b: BasketAttempt, target_rid: str = rid
                        ) -> None:
                            results.append(res_b)
                            extra = f" ({res_b.reason})" if res_b.reason else ""
                            typer.echo(
                                f"{target_rid} [{pass_h}]: {len(res_b.tickets)} tickets "
                                f"(¥{res_b.total_yen}) -> {res_b.outcome}{extra}"
                            )
                            try:
                                refresh_live_board(
                                    race_day,
                                    venues=venues,
                                    posts_by_race=races,
                                    fetch_live_results=True,
                                )
                            except Exception as board_exc:
                                log.warning(
                                    "live board refresh skipped after %s [%s]: %s",
                                    target_rid,
                                    pass_h,
                                    board_exc,
                                )

                        c_now = pl_live.load_venue_cards(day_dir, ven_code).get(rid) or {}
                        n_active_est = len(
                            set(c_now.get("horse_ids") or ()) | set(c_now.get("brackets") or ())
                        ) - len(c_now.get("scratched_runners") or ())
                        sentinel_pools = (
                            ("WIN", "PLACE", "QUINELLA")
                            if (0 < n_active_est <= 8)
                            else SENTINEL_TIER1_POOLS
                        )
                        sentinel = (
                            jra_multipool_sentinel(
                                live_fetcher, race_day, ven_code, rno, pools=sentinel_pools
                            )
                            if has_pass2
                            else None
                        )
                        execute_two_pass_race(
                            placer,
                            race_id=rid,
                            post_utc=post_utc,
                            decision=decision,
                            has_pass2=has_pass2,
                            load_race_odds=_load_odds,
                            score_pass=_score_pass,
                            sentinel_reader=sentinel,
                            tracker=tracker,
                            on_attempt=_on_attempt,
                            refresh_limits=_refresh_lim,
                        )
            try:
                refresh_live_board(
                    race_day,
                    venues=venues,
                    posts_by_race=races,
                    fetch_live_results=True,
                )
            except Exception as board_exc:
                log.warning("final live board refresh skipped: %s", board_exc)
    except (PatError, OSError, RuntimeError, ValueError) as exc:
        _fail(exc)


# ---------------------------------------------------------------- live phone ticket & result board

_JRA_DIV_POOLS: dict[str, str] = {
    "単勝": "WIN",
    "複勝": "PLACE",
    "枠連": "BRACKET_QUINELLA",
    "馬連": "QUINELLA",
    "ワイド": "QUINELLA_PLACE",
    "馬単": "FORECAST",
    "3連複": "TRIO",
    "３連複": "TRIO",
    "三連複": "TRIO",
    "3連単": "TIERCE",
    "３連単": "TIERCE",
    "三連単": "TIERCE",
}


def board_dir() -> Path:
    return _bets_dir() / "board"


def board_markdown_path(day: date) -> Path:
    return board_dir() / f"{day.isoformat()}.md"


def board_json_path(day: date) -> Path:
    return board_dir() / f"{day.isoformat()}.json"


def _normalize_div_combination(pool: str, raw_comb: str) -> str | None:
    from horsetrack.countries.japan.bets.log import _in_store_order

    nums = [str(int(tok)) for tok in re.findall(r"[0-9]{1,2}", raw_comb or "")]
    expected_legs = {
        "WIN": 1,
        "PLACE": 1,
        "BRACKET_QUINELLA": 2,
        "QUINELLA": 2,
        "QUINELLA_PLACE": 2,
        "FORECAST": 2,
        "TRIO": 3,
        "TIERCE": 3,
    }.get(pool)
    if expected_legs is None or len(nums) != expected_legs:
        return None
    try:
        return _in_store_order(pool, ",".join(nums))
    except Exception:
        return ",".join(nums)


def parse_jra_official_dividends(html_body: bytes | str, race_id: str) -> list[dict[str, Any]]:
    """Parse official JRA `レース結果` (`/JRADB/accessS.html` `div.refund_area` `<dl>` or
    `<table>` `払戻金`) HTML into `settle.DIVIDEND_COLUMNS` records."""
    from bs4 import BeautifulSoup

    if isinstance(html_body, str):
        doc = BeautifulSoup(html_body, "lxml")
    else:
        raw_bytes = bytes(html_body)
        doc = None
        try:
            utf8_txt = raw_bytes.decode("utf-8")
            if any(lbl in utf8_txt for lbl in _JRA_DIV_POOLS):
                doc = BeautifulSoup(utf8_txt, "lxml")
        except UnicodeDecodeError:
            doc = None
        if doc is None:
            doc = op.soup(raw_bytes)
    seen: dict[tuple[str, str], dict[str, Any]] = {}

    def _add_row(pool: str, comb_raw: str, yen_raw: str) -> None:
        comb = _normalize_div_combination(pool, comb_raw)
        yen_m = re.search(r"([0-9][0-9,]*)", yen_raw or "")
        if comb is None or yen_m is None:
            return
        div_val = float(int(yen_m.group(1).replace(",", "")))
        if div_val <= 0:
            return
        seen[(pool, comb)] = {
            "race_id": race_id,
            "pool": pool,
            "combination": comb,
            "dividend": div_val,
            "is_refund": False,
        }

    # 1. JRA official <dl><dt>単勝</dt><dd><div class="line">...</div></dd></dl>
    for dl in doc.find_all("dl"):
        dt = dl.find("dt")
        dd = dl.find("dd")
        if dt is None or dd is None:
            continue
        label = re.sub(r"\s+", "", dt.get_text() or "")
        pool = _JRA_DIV_POOLS.get(label)
        if pool is None:
            continue
        lines = dd.select("div.line") or [dd]
        for ln in lines:
            num_el = ln.select_one(".num")
            yen_el = ln.select_one(".yen")
            if num_el is not None and yen_el is not None:
                _add_row(pool, num_el.get_text(" "), yen_el.get_text(" "))

    # 2. Table layout fallback (<th>単勝</th><td>1 - 2<br>3 - 4</td><td>540円<br>1,200円</td>)
    for tr in doc.find_all("tr"):
        th = tr.find("th")
        tds = tr.find_all("td")
        if th is None or len(tds) < 2:
            continue
        label = re.sub(r"\s+", "", th.get_text() or "")
        pool = _JRA_DIV_POOLS.get(label)
        if pool is None:
            continue
        combs = [
            seg.strip()
            for seg in tds[0].decode_contents().replace("<br/>", "<br>").split("<br>")
            if seg.strip()
        ]
        yens = [
            seg.strip()
            for seg in tds[1].decode_contents().replace("<br/>", "<br>").split("<br>")
            if seg.strip()
        ]
        for c_html, y_html in zip(combs, yens, strict=False):
            c_txt = re.sub(r"<[^>]+>", " ", c_html)
            y_txt = re.sub(r"<[^>]+>", " ", y_html)
            _add_row(pool, c_txt, y_txt)

    return list(seen.values())


def fetch_jra_live_dividends(
    fetcher: Fetcher,
    race_date: date,
    venues: Sequence[str],
    *,
    needed_races: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch and cache official JRA `払戻金` rows for completed races on `race_date` (strictly
    suppressed on D14 holdout days)."""
    from horsetrack.core.eval.holdout import is_holdout_day

    if is_holdout_day(COUNTRY, race_date):
        return []
    b_dir = board_dir()
    b_dir.mkdir(parents=True, exist_ok=True)
    cache_file = b_dir / f"{race_date.isoformat()}-dividends.json"
    cached_by_race: dict[str, list[dict[str, Any]]] = {}
    if cache_file.is_file():
        try:
            raw_cache = json.loads(cache_file.read_text("utf-8"))
            if isinstance(raw_cache, dict):
                cached_by_race = {
                    str(k): list(v) for k, v in raw_cache.items() if isinstance(v, list)
                }
        except (OSError, ValueError):
            cached_by_race = {}

    updated = False
    for ven in sorted({v.strip().upper() for v in venues if v.strip()}):
        if needed_races is not None and not any(
            rid.startswith(f"jra:{race_date.isoformat()}:{ven}:") and rid not in cached_by_race
            for rid in needed_races
        ):
            continue
        try:
            _, race_list = capture._race_list(
                fetcher, capture.RESULTS_MENU, "official_results_racelist", race_date, ven
            )
        except Exception:
            continue
        for race_no, row in op.race_rows(race_list):
            rid = capture.race_id(race_date, ven, race_no)
            if rid in cached_by_race:
                continue
            if needed_races is not None and rid not in needed_races:
                continue
            res_link = next(
                (
                    lk
                    for a in row.find_all("a")
                    if (lk := op.link_of(a)) is not None and lk.path == op.RESULTS_PATH
                ),
                None,
            )
            if res_link is None:
                continue
            try:
                page = capture._get(fetcher, "official_results", res_link, race_date.year)
                parsed = parse_jra_official_dividends(page.body, rid)
            except Exception:
                continue
            if parsed:
                cached_by_race[rid] = parsed
                updated = True

    if updated:
        cache_file.write_text(
            json.dumps(cached_by_race, ensure_ascii=False, indent=2) + "\n", "utf-8"
        )
    return [row for rows in cached_by_race.values() for row in rows]


def build_live_board_payload(
    race_date: date,
    *,
    dividends_rows: Sequence[Mapping[str, Any]] | None = None,
    posts_by_race: Mapping[str, datetime] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a structured summary of all placed and paper tickets for `race_date`, settled against
    available dividend rows (`dividends_rows` and, on development days, `settle.day_dividends`)."""
    import pandas as pd

    from horsetrack.core.eval.holdout import is_holdout_day
    from horsetrack.countries.japan.bets import settle as bet_settle

    stamp_now = (datetime.now(UTC) if now is None else now).astimezone(JST)
    limits = load_placer_limits()
    entries = BetLog(
        bet_log_path(race_date),
        day=race_date,
        limits=Limits(
            day_cap_yen=limits.day_cap_yen,
            flat_stake_yen=limits.flat_stake_yen,
            min_stake_yen=limits.min_stake_yen,
            max_stake_yen=limits.max_stake_yen,
        ),
    ).read()

    div_list: list[dict[str, Any]] = []
    if not is_holdout_day(COUNTRY, race_date):
        div_list = [dict(r) for r in (dividends_rows or ())]
        try:
            store_divs = bet_settle.day_dividends(race_date)
            if not store_divs.empty:
                seen_keys = {
                    (str(r["race_id"]), str(r["pool"]), str(r["combination"])) for r in div_list
                }
                for s_row in store_divs.to_dict("records"):
                    key = (str(s_row["race_id"]), str(s_row["pool"]), str(s_row["combination"]))
                    if key not in seen_keys:
                        div_list.append(s_row)
        except Exception:
            pass

    div_df = (
        pd.DataFrame(div_list, columns=bet_settle.DIVIDEND_COLUMNS)
        if div_list
        else pd.DataFrame(columns=bet_settle.DIVIDEND_COLUMNS)
    )
    wanted = {
        (str(e["race_id"]), str(e["pool"])) for e in entries if "race_id" in e and "pool" in e
    }
    paying_idx = bet_settle._paying_rows(div_df, wanted) if not div_df.empty else {}

    tickets_out: list[dict[str, Any]] = []
    for entry in entries:
        src = entry.get("source")
        att = entry.get("attempt")
        if src == PLACER and att not in (PLACED, PAPER, UNCONFIRMED):
            continue
        mode = (
            "PAPER"
            if (src == PLACER and att == PAPER)
            else ("UNCONFIRMED" if att == UNCONFIRMED else "PLACED")
        )
        rid = str(entry["race_id"])
        pool = str(entry["pool"])
        comb = str(entry["combination"])
        stake = int(entry["stake_yen"])
        race_pool_rows = paying_idx.get((rid, pool))
        paid_entry = None if race_pool_rows is None else race_pool_rows.get(comb)
        outcome, paid_val = bet_settle._settled(stake, paid_entry, race_pool_rows)
        paid_yen = None if paid_val is None else int(round(float(paid_val)))
        net_yen = None if paid_yen is None else int(paid_yen - stake)
        post_dt = (posts_by_race or {}).get(rid)
        post_jst = None if post_dt is None else post_dt.astimezone(JST).strftime("%H:%M")
        ven, rno = _venue_and_race(rid)
        note_str = str(entry.get("note") or "")
        rec_m = RECEIPT_SHOWN.search(note_str)
        tickets_out.append(
            {
                "seq": int(entry.get("seq", 0)),
                "post_jst": post_jst,
                "race_id": rid,
                "race_short": f"{ven} {rno}R",
                "pool": pool,
                "pool_jp": POOL_LABELS.get(pool, pool),
                "combination": comb.replace(",", "-"),
                "stake_yen": stake,
                "mode": mode,
                "receipt_no": rec_m.group(1) if rec_m else None,
                "outcome": outcome.upper(),
                "paid_yen": paid_yen,
                "net_yen": net_yen,
            }
        )

    def _summarize(rows_sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        total_staked = sum(int(r["stake_yen"]) for r in rows_sub)
        settled_rows = [r for r in rows_sub if r["outcome"] in ("WON", "LOST", "REFUNDED")]
        pending_rows = [r for r in rows_sub if r["outcome"] not in ("WON", "LOST", "REFUNDED")]
        settled_staked = sum(int(r["stake_yen"]) for r in settled_rows)
        settled_paid = sum(int(r["paid_yen"] or 0) for r in settled_rows)
        won_cnt = sum(1 for r in settled_rows if r["outcome"] == "WON")
        return {
            "n_tickets": len(rows_sub),
            "n_settled": len(settled_rows),
            "n_won": won_cnt,
            "n_pending": len(pending_rows),
            "total_staked_yen": total_staked,
            "pending_staked_yen": sum(int(r["stake_yen"]) for r in pending_rows),
            "settled_staked_yen": settled_staked,
            "settled_paid_yen": settled_paid,
            "realized_net_yen": settled_paid - settled_staked,
            "roi_pct": round(100.0 * settled_paid / settled_staked, 2)
            if settled_staked > 0
            else None,
        }

    placed_rows = [r for r in tickets_out if r["mode"] == "PLACED"]
    paper_rows = [r for r in tickets_out if r["mode"] == "PAPER"]
    armed_state = is_armed(race_date, now=stamp_now.astimezone(UTC))
    killed_state = kill_switch_path(race_date).exists()
    return {
        "day": race_date.isoformat(),
        "updated_jst": stamp_now.strftime("%Y-%m-%d %H:%M:%S JST"),
        "status": "KILLED"
        if killed_state
        else ("ARMED (LIVE)" if armed_state else "UNARMED (PAPER)"),
        "placed_summary": _summarize(placed_rows),
        "paper_summary": _summarize(paper_rows),
        "tickets": tickets_out,
    }


def _fmt_yen_signed(val: int | None) -> str:
    if val is None:
        return "—"
    return f"+¥{val:,}" if val > 0 else (f"-¥{-val:,}" if val < 0 else "¥0")


def render_live_board_markdown(payload: Mapping[str, Any]) -> str:
    """Render a mobile-friendly Markdown ticket & settled-result board."""
    ps = payload["placed_summary"]
    pps = payload["paper_summary"]
    roi_s = "—" if ps["roi_pct"] is None else f"{ps['roi_pct']:.1f}%"
    lines = [
        f"# HorseTrack Live Board — {payload['day']}",
        f"**Status:** `{payload['status']}` | **Updated:** `{payload['updated_jst']}`",
        "",
        "## Live Placed Summary",
        (
            "| Tickets | Settled (Won) | Pending | Total Staked | Settled Payout "
            "| Realized Net P&L | Settled ROI |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {ps['n_tickets']} | {ps['n_settled']} ({ps['n_won']}W) | {ps['n_pending']} "
            f"(¥{ps['pending_staked_yen']:,}) | ¥{ps['total_staked_yen']:,} | "
            f"¥{ps['settled_paid_yen']:,} | **{_fmt_yen_signed(ps['realized_net_yen'])}** "
            f"| {roi_s} |"
        ),
    ]
    if pps["n_tickets"] > 0:
        proi_s = "—" if pps["roi_pct"] is None else f"{pps['roi_pct']:.1f}%"
        lines.extend(
            [
                "",
                (
                    f"*Paper rehearsal tickets:* `{pps['n_tickets']}` "
                    f"(staked `¥{pps['total_staked_yen']:,}`, settled `{pps['n_settled']}`, "
                    f"paper P&L `{_fmt_yen_signed(pps['realized_net_yen'])}`, ROI `{proi_s}`)"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Tickets & Results",
            "| # | Post | Race | Bet Type | Ticket | Amount | Mode | Result | Payout | Net |",
            "|---:|:---:|:---|:---|:---|---:|:---|:---|---:|---:|",
        ]
    )
    tickets = list(payload.get("tickets") or [])
    if not tickets:
        lines.append("| — | — | — | — | — | — | — | No tickets yet | — | — |")
    else:
        for tk in tickets:
            post_s = tk.get("post_jst") or "—"
            mode_s = (
                f"PLACED #{tk['receipt_no']}"
                if tk["mode"] == "PLACED" and tk.get("receipt_no")
                else tk["mode"]
            )
            paid_s = "—" if tk["paid_yen"] is None else f"¥{int(tk['paid_yen']):,}"
            net_s = _fmt_yen_signed(tk["net_yen"])
            res_badge = {
                "WON": "WON",
                "LOST": "LOST",
                "REFUNDED": "REFUND",
                "UNSETTLED": "PENDING",
            }.get(str(tk["outcome"]), str(tk["outcome"]))
            lines.append(
                f"| {tk['seq']} | {post_s} | {tk['race_short']} | {tk['pool_jp']} ({tk['pool']}) | "
                f"`{tk['combination']}` | ¥{int(tk['stake_yen']):,} | {mode_s} | "
                f"**{res_badge}** | {paid_s} | {net_s} |"
            )
    return "\n".join(lines) + "\n"


def _sync_board_external(
    md_path: Path,
    *,
    sync_gh_issue: str | None = None,
    mirror_path: Path | None = None,
) -> None:
    if mirror_path is not None:
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        mirror_path.write_text(md_path.read_text("utf-8"), encoding="utf-8")
    target_issue = sync_gh_issue or env.get_setting("HORSETRACK_BOARD_GH_ISSUE")
    if target_issue and "#" in target_issue:
        repo_part, num_part = target_issue.strip().split("#", 1)
        if repo_part and num_part.isdigit():
            subprocess.run(
                [
                    "gh",
                    "issue",
                    "edit",
                    num_part,
                    "--repo",
                    repo_part,
                    "--body-file",
                    str(md_path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )


def refresh_live_board(
    race_date: date,
    *,
    venues: Sequence[str] | None = None,
    posts_by_race: Mapping[str, datetime] | None = None,
    dividends_rows: Sequence[Mapping[str, Any]] | None = None,
    fetch_live_results: bool = False,
    sync_gh_issue: str | None = None,
    mirror_path: Path | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], Path]:
    """Compute, atomically write (`$HORSETRACK_DATA_DIR/bets/board/<day>.md` and `.json`), and
    optionally sync the mobile ticket & results board."""
    from horsetrack.core.eval.holdout import is_holdout_day
    from horsetrack.countries.japan.logger.log_day import make_fetcher

    live_divs: list[dict[str, Any]] = (
        [] if is_holdout_day(COUNTRY, race_date) else list(dividends_rows or ())
    )
    if fetch_live_results and not live_divs and not is_holdout_day(COUNTRY, race_date):
        limits = load_placer_limits()
        entries = BetLog(
            bet_log_path(race_date),
            day=race_date,
            limits=Limits(
                day_cap_yen=limits.day_cap_yen,
                flat_stake_yen=limits.flat_stake_yen,
                min_stake_yen=limits.min_stake_yen,
                max_stake_yen=limits.max_stake_yen,
            ),
        ).read()
        needed = {
            str(e["race_id"])
            for e in entries
            if "race_id" in e
            and (e.get("source") != PLACER or e.get("attempt") in (PLACED, "paper"))
        }
        ven_list = list(venues) if venues else sorted({_venue_and_race(r)[0] for r in needed})
        if needed and ven_list:
            with make_fetcher() as fetcher:
                live_divs = fetch_jra_live_dividends(
                    fetcher, race_date, ven_list, needed_races=needed
                )

    payload = build_live_board_payload(
        race_date,
        dividends_rows=live_divs,
        posts_by_race=posts_by_race,
        now=now,
    )
    md_text = render_live_board_markdown(payload)
    out_dir = board_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = board_markdown_path(race_date)
    js_path = board_json_path(race_date)
    md_path.write_text(md_text, encoding="utf-8")
    js_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    env_mirror = env.get_setting("HORSETRACK_BOARD_MIRROR_PATH")
    eff_mirror = mirror_path or (Path(env_mirror).expanduser() if env_mirror else None)
    _sync_board_external(md_path, sync_gh_issue=sync_gh_issue, mirror_path=eff_mirror)
    return payload, md_path


@pat_app.command("board")
def board_command(
    day: Annotated[str | None, typer.Option("--day", help=DAY_HELP + " Default: today.")] = None,
    fetch_results: Annotated[
        bool,
        typer.Option(
            "--fetch-results/--no-fetch-results",
            help="Poll JRA official レース結果 pages for newly finished races.",
        ),
    ] = True,
    sync_gh_issue: Annotated[
        str | None,
        typer.Option(
            "--sync-gh-issue",
            help=(
                "Optional private GitHub issue (owner/private-repo#N) to update in place "
                "for phone viewing."
            ),
        ),
    ] = None,
    mirror_path: Annotated[
        Path | None,
        typer.Option(
            "--mirror-path", help="Optional cloud-synced path to mirror the Markdown board."
        ),
    ] = None,
) -> None:
    """Render and refresh the race-day ticket, bet-type, stake, and settled-result board."""
    race_day = _day(day)
    try:
        payload, md_path = refresh_live_board(
            race_day,
            fetch_live_results=fetch_results,
            sync_gh_issue=sync_gh_issue,
            mirror_path=mirror_path,
        )
    except (PatError, OSError, RuntimeError, ValueError, TypeError) as exc:
        _fail(exc)
    typer.echo(render_live_board_markdown(payload), nl=False)
    typer.echo(f"board: {md_path}")
