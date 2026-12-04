"""The 即PAT placer (#1111): Win bets through the owner's own 即PAT account, paper by default.

D19 as amended 2026-12-01 (#1093) lets this module, and no other, log in to the owner's 即PAT
account and submit a bet, under its guardrails; the spec is docs/specs/pat-placer.md and JRA's
terms review is on #1111. Claude never arms a day, runs an armed submission or types a credential:
the owner does all three.

The flow of one attempt (``Placer.attempt``): check the guardrails, log in on first need (the four
Keychain items, ``read_credentials``), pre-fill the Win slip to the confirm screen with the total
entered, poll the race's public JRA Win odds page (``jra_win_board``, through
``horsetrack.core.ingest``) at most once a second from about T-1.6 until a board stamped post - 2
min arrives (the green light), check the guardrails again and submit, then confirm the receipt in
投票内容照会 (the purchase history). An unarmed day (``arm_day``) is paper: filled, polled and
cancelled, never submitted. No green light by T-0:55 cancels the slip. A submission the history
does not confirm writes the day's kill switch (``kill_switch_path``), and nothing more is submitted
that day. Every attempt is a line of the day's hash-chained bet log (``bets/log.py``) and a line of
``timing_path(day)``. ``Placer.run`` walks a day's races in post order and bets each race's
favourite (or a flagged runner) at the test stake, up to ``placer_max_tests_per_day``.

The credentials live in the macOS Keychain only and go nowhere else: not in a file, the
environment, a command line, a log, an exception or a screenshot (none is taken).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Protocol

import typer

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.reports import is_inside
from horsetrack.core.ingest.fetcher import Fetcher
from horsetrack.countries.japan.bets.log import (
    PLACER,
    STAKED_ATTEMPTS,
    BetLog,
    Limits,
    _refusal,
    bet_log_path,
    stakes_money,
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

# The final minute (owner's design on #1093): pre-fill at T-3, poll from T-1.6 at most once a
# second, the post - 2 board is the green light, nothing submitted after T-0:55. JRA's page is
# published 45 to 110 s after its stamp; 即PAT closes about T-1.
PICK_BEFORE = timedelta(minutes=3)
POLL_FROM = timedelta(seconds=96)
POLL_GAP = timedelta(seconds=1)
GREEN_STAMP = timedelta(minutes=2)
DEADLINE = timedelta(seconds=55)
CLOSE = timedelta(seconds=60)

PAPER, REFUSED, CANCELLED, PLACED, UNCONFIRMED = (
    "paper",
    "refused",
    "cancelled",
    "placed",
    "unconfirmed",
)


class PatError(RuntimeError):
    """A placer failure; its message never holds a credential."""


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


@dataclass(frozen=True)
class PlacerLimits:
    day_cap_yen: int
    flat_stake_yen: int
    test_stake_yen: int
    max_tests_per_day: int
    whitelist: tuple[str, ...] = ()  # the options (decisions) a played bet may be; owner-only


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
    horse_no: int
    outcome: str
    reason: str | None = None
    receipt_no: str | None = None


class PatDriver(Protocol):
    """What the placer drives: ``PlaywrightDriver``, or a fake in the tests."""

    def login(self, credentials: Credentials) -> None: ...
    def open_win_slip(self, race_id: str) -> None: ...
    def fill(self, horse_no: int, stake_yen: int) -> None: ...
    def reach_confirm(self, total_yen: int) -> int: ...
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


def arm_day(day: date, *, now: datetime) -> Path:
    """Arm ``day`` until the end of its JST day: run by the owner only (``pat arm``)."""
    expires = _day_end(day)
    if now >= expires:
        raise PatError(f"{day.isoformat()} has ended in Tokyo: it cannot be armed")
    path = arm_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "day": day.isoformat(),
        "expires_utc": expires.isoformat(),
        "armed_utc": now.astimezone(UTC).isoformat(),
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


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


# ---------------------------------------------------------------- limits


def _whole(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"betting.yaml's {key} must be a whole number above 0: {value!r}")
    return value


def load_placer_limits() -> PlacerLimits:
    """The day cap and flat stake, the test stake, the day's test bets and the owner's whitelist,
    from countries/japan/config/betting.yaml."""
    raw = load_country_yaml(COUNTRY, "betting")
    whitelist = raw.get("placer_whitelist") or []
    if not isinstance(whitelist, list) or not all(isinstance(x, str) for x in whitelist):
        raise ValueError(f"betting.yaml's placer_whitelist must be a list of text: {whitelist!r}")
    return PlacerLimits(
        day_cap_yen=_whole(raw, "day_cap_yen"),
        flat_stake_yen=_whole(raw, "flat_stake_yen"),
        test_stake_yen=_whole(raw, "placer_test_stake_yen"),
        max_tests_per_day=_whole(raw, "placer_max_tests_per_day"),
        whitelist=tuple(whitelist),
    )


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
    return Selection(race_id=race_id, horse_no=horse, reason="favourite")


def _iso(at: datetime | None) -> str | None:
    return None if at is None else at.astimezone(UTC).isoformat()


def _seconds(start: datetime | None, end: datetime | None) -> float | None:
    return None if start is None or end is None else (end - start).total_seconds()


def timing_latencies(record: Mapping[str, Any]) -> dict[str, float | None]:
    """Board stamp to seen, seen to the submit click, the click to the receipt, and the receipt's
    margin to the T-1 close, in seconds; None where a step is missing."""
    stamp, seen, submit, receipt, post = (
        _instant(record.get(key))
        for key in ("post2_stamp_utc", "post2_seen_utc", "submit_utc", "receipt_utc", "post_utc")
    )
    return {
        "stamp_to_seen_s": _seconds(stamp, seen),
        "seen_to_submit_s": _seconds(seen, submit),
        "submit_to_receipt_s": _seconds(submit, receipt),
        "margin_to_close_s": _seconds(receipt, None if post is None else post - CLOSE),
    }


def _new_timing(selection: Selection, post_utc: datetime, test: bool) -> dict[str, Any]:
    return {
        "race_id": selection.race_id,
        "horse_no": selection.horse_no,
        "test": test,
        "outcome": None,
        "reason": None,
        "post_utc": _iso(post_utc),
        "login_ok_utc": None,
        "slip_ready_utc": None,
        "polls": [],
        "post2_seen_utc": None,
        "post2_stamp_utc": None,
        "submit_utc": None,
        "receipt_utc": None,
        "history_utc": None,
    }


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

    # -------------------------------------------------- state on disk

    def _log(self) -> BetLog:
        limits = Limits(self.limits.day_cap_yen, self.limits.flat_stake_yen)
        return BetLog(bet_log_path(self.day), day=self.day, limits=limits)

    def _killed(self) -> bool:
        return kill_switch_path(self.day).exists()

    def _submitted(self, records: list[dict]) -> list[dict]:
        """The day's placer lines that were submitted, by any run."""
        return [
            r for r in records if r.get("source") == PLACER and r.get("attempt") in STAKED_ATTEMPTS
        ]

    def _tests_submitted(self) -> int:
        return sum(1 for r in self._submitted(self._log().read()) if r.get("test"))

    def _guard(self, selection: Selection, stake: int, test: bool) -> str | None:
        """Why the bet may not be submitted now, or None. Reads files only, no driver call."""
        if self._killed():
            return f"the kill switch {kill_switch_path(self.day).name} is set"
        limits = self.limits
        if test and stake != limits.test_stake_yen:
            return f"the stake ¥{stake} is not the test stake ¥{limits.test_stake_yen}"
        if not test and stake != limits.flat_stake_yen:
            return f"the stake ¥{stake} is not the flat stake ¥{limits.flat_stake_yen}"
        if not test and selection.reason not in limits.whitelist:
            return f"the option {selection.reason!r} is not on the owner's placer_whitelist"
        records = self._log().read()  # the whole chain, verified
        staked = sum(r["stake_yen"] for r in records if stakes_money(r))
        if staked + stake > limits.day_cap_yen:
            return f"¥{staked} staked today + ¥{stake} is past the ¥{limits.day_cap_yen} day cap"
        submitted = self._submitted(records)
        tests = sum(1 for r in submitted if r.get("test"))
        if test and tests >= limits.max_tests_per_day:
            return f"{tests} test bets were submitted today, the most a day takes"
        key = (selection.race_id, POOL, str(selection.horse_no), selection.reason)
        if any(
            (r["race_id"], r["pool"], r["combination"], r.get("decision")) == key for r in submitted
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

    def _finish(
        self,
        selection: Selection,
        stake: int,
        test: bool,
        outcome: str,
        timing: dict[str, Any],
        reason: str | None = None,
        receipt: str | None = None,
    ) -> Attempt:
        """Append the attempt's timing line and its bet-log line."""
        timing.update(outcome=outcome, reason=reason, receipt_no=receipt)
        try:
            path = timing_path(self.day)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(timing, ensure_ascii=False) + "\n")
        except OSError as exc:  # the bet log below is the record that must not be lost
            log.warning("the timing line of %s was not written: %s", selection.race_id, exc)
        bet = self._bet(selection, stake, test, outcome)
        if outcome in STAKED_ATTEMPTS and timing.get("receipt_utc"):
            bet["placed_utc"] = timing["receipt_utc"]
        note = "; ".join(x for x in (reason, receipt and f"受付番号 {receipt}") if x)
        if note:
            bet["note"] = note
        self._log().record(bet)
        log.info("%s %s %s: %s", selection.race_id, POOL, selection.horse_no, outcome)
        return Attempt(selection.race_id, selection.horse_no, outcome, reason, receipt)

    # -------------------------------------------------- the driver

    def _login(self) -> None:
        """Log in once a session. A failure is a PatError naming only its type: the driver's own
        message may hold a credential, so it is dropped with no chained cause."""
        if self._login_ok is not None:
            return
        credentials = read_credentials()
        failure = None
        try:
            self.driver.login(credentials)
        except Exception as exc:
            failure = type(exc).__name__
        del credentials
        if failure is not None:
            raise PatError(
                f"the 即PAT login failed ({failure}); its message is not shown"
            ) from None
        self._login_ok = self.clock.now()

    def _cancel(self) -> None:
        try:
            self.driver.cancel()
        except Exception as exc:  # nothing was submitted; the next slip starts from the menu
            log.warning("the slip was not cancelled cleanly: %s", type(exc).__name__)

    def _prefill(self, selection: Selection, stake: int, timing: dict[str, Any]) -> int:
        """Log in on first need, then the slip, horse, stake and total up to the confirm screen;
        the total the confirm screen shows."""
        self._login()
        timing["login_ok_utc"] = _iso(self._login_ok)
        self.driver.open_win_slip(selection.race_id)
        self.driver.fill(selection.horse_no, stake)
        shown = self.driver.reach_confirm(stake)
        timing["slip_ready_utc"] = _iso(self.clock.now())
        return shown

    def _sleep_until(self, at: datetime) -> None:
        left = (at - self.clock.now()).total_seconds()
        if left > 0:
            self.clock.sleep(left)

    def _poll(
        self, read_board: Callable[[], Board], post_utc: datetime, timing: dict[str, Any]
    ) -> tuple[datetime | None, str | None]:
        """Read the board at most once a second from T-1.6 until one stamped post - 2 min (its
        read's start, the green light) or the T-0:55 deadline (None); every read recorded. A
        kill switch set while waiting ends it with its reason."""
        target, deadline = post_utc - GREEN_STAMP, post_utc - DEADLINE
        self._sleep_until(post_utc - POLL_FROM)
        while True:
            if self._killed():
                return None, f"the kill switch {kill_switch_path(self.day).name} is set"
            start = self.clock.now()
            if start > deadline:
                return None, None
            poll: dict[str, Any] = {"fetched_utc": _iso(start), "stamp_utc": None}
            try:
                board = read_board()
            except Exception as exc:  # a failed read is recorded; the next one is a second on
                poll["error"] = type(exc).__name__
                board = None
            if board is not None:
                poll["stamp_utc"] = _iso(board.stamp_utc)
            timing["polls"].append(poll)
            if board is not None and board.stamp_utc is not None and board.stamp_utc >= target:
                timing["post2_seen_utc"] = _iso(start)
                timing["post2_stamp_utc"] = _iso(board.stamp_utc)
                return start, None
            self._sleep_until(start + POLL_GAP)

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
        """One Win bet's attempt (module docstring); its outcome is paper, refused, cancelled,
        placed or unconfirmed. A driver failure before the submit is logged as refused and raised
        as a PatError."""
        if post_utc.utcoffset() is None:
            raise ValueError(f"post_utc must be aware: {post_utc!r}")
        why = _refusal(self._bet(selection, stake_yen, test, REFUSED), self.day)
        if why is not None:
            raise PatError(f"not a bet of the {self.day.isoformat()} bet log: it {why}")
        timing = _new_timing(selection, post_utc, test)
        timing["login_ok_utc"] = _iso(self._login_ok)

        def finish(outcome: str, reason: str | None = None, receipt: str | None = None):
            return self._finish(selection, stake_yen, test, outcome, timing, reason, receipt)

        reason = self._guard(selection, stake_yen, test)
        if reason is not None:
            return finish(REFUSED, reason)
        armed = is_armed(self.day, now=self.clock.now())
        failure = None
        try:
            shown = self._prefill(selection, stake_yen, timing)
        except PatError as exc:
            failure = str(exc)
        except Exception as exc:
            failure = f"the slip was not filled ({type(exc).__name__})"
        if failure is not None:
            if self._login_ok is not None:
                self._cancel()
            finish(REFUSED, failure)
            raise PatError(f"{selection.race_id}: {failure}") from None
        if shown != stake_yen:
            self._cancel()
            return finish(REFUSED, f"the confirm screen shows ¥{shown}, not ¥{stake_yen}")
        seen, stopped = self._poll(read_board, post_utc, timing)
        if stopped is not None:
            self._cancel()
            return finish(REFUSED, stopped)
        if not armed:
            self._cancel()
            return finish(PAPER)
        if seen is None:
            self._cancel()
            return finish(CANCELLED, "no post - 2 board by T-0:55")
        reason = self._guard(selection, stake_yen, test)
        if reason is None and not is_armed(self.day, now=self.clock.now()):
            reason = "the day's arming expired"
        if reason is not None:
            self._cancel()
            return finish(REFUSED, reason)
        return self._submit(selection, stake_yen, timing, finish)

    def _submit(self, selection: Selection, stake: int, timing: dict[str, Any], finish) -> Attempt:
        """Submit, read the receipt, confirm it in the history; anything else trips the kill
        switch, and nothing is retried. An interrupt (Ctrl-C) after the click is logged
        unconfirmed, then raised."""
        receipt, failure, interrupted = None, None, None
        timing["submit_utc"] = _iso(self.clock.now())
        try:
            receipt = str(self.driver.submit())
            timing["receipt_utc"] = _iso(self.clock.now())
            history = self.driver.history()
            timing["history_utc"] = _iso(self.clock.now())
            if not self._confirmed(selection, stake, receipt, history):
                failure = f"投票内容照会 does not show 受付番号 {receipt} as submitted"
        except Exception as exc:
            step = "the submit" if receipt is None else "投票内容照会"
            failure = f"{step} raised {type(exc).__name__}"
        except BaseException as exc:  # money may have moved: recorded before it goes on
            failure, interrupted = f"interrupted ({type(exc).__name__}) after the click", exc
        if failure is None:
            return finish(PLACED, None, receipt)
        path = kill_switch_path(self.day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"tripped {_iso(self.clock.now())} by {selection.race_id}: {failure}\n",
            encoding="utf-8",
        )
        log.error("%s: %s; the kill switch %s is set", selection.race_id, failure, path)
        result = finish(UNCONFIRMED, failure, receipt)
        if interrupted is not None:
            raise interrupted
        return result

    def run(
        self,
        races: Mapping[str, datetime],
        *,
        board_for: Callable[[str], Callable[[], Board]],
        flag_source: Callable[[str], int | None],
    ) -> list[Attempt]:
        """Log in once, then walk ``races`` ({race_id: post_utc}) in post order: at each race's
        T-3 read its board, pick the flagged runner or the favourite and attempt it at the test
        stake. Stops at the kill switch, after the day's max test bets submitted, or after as many
        paper attempts on an unarmed day."""
        results: list[Attempt] = []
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
# `pat check` confirms them (docs/specs/pat-placer.md). A mismatch is fixed here.
PAT_BASE_URL = "https://www.ipat.jra.go.jp/"
TIMEOUT_MS = 20_000
SELECTORS: dict[str, str] = {
    "inet_id": 'input[name="inetid"]',
    "inet_id_next": 'button:has-text("ログイン"), a:has-text("ログイン")',
    "subscriber_no": 'input[name="subscriber_no"], input[name="i"]',
    "pin": 'input[name="pin"], input[name="p"]',
    "pars": 'input[name="pars"], input[name="r"]',
    "member_next": (
        'button:has-text("ログイン"), a:has-text("ネット投票メニューへ"), '
        'button:has-text("ネット投票メニューへ")'
    ),
    "notice_ok": 'button:has-text("OK")',  # an お知らせ page after the login, when shown
    "menu_bet": 'a:has-text("通常投票"), button:has-text("通常投票")',
    "menu_history": 'a:has-text("投票内容照会"), button:has-text("投票内容照会")',
    "home": (
        'a:has-text("メニューへ"), button:has-text("メニューへ"), '
        'a:has-text("トップ"), button:has-text("トップ")'
    ),
    "venue_select": 'select[name="venue"]',
    "venue_button": 'button:has-text("{venue}")',  # 中山（土）
    "race_select": 'select[name="race"]',
    "race_button": "button",  # the one whose text matches RACE_TEXT
    "pool_select": 'select[name="pool"], select#bet-basic-type',
    "horse_input": 'input[name="horse"]',
    "horse_check": 'label[for="no{horse}"]',
    "amount_yen": 'input[name="amount"]',  # in yen
    "amount_units": 'input[ng-model="vm.nUnit"]',  # in units of ¥100
    "set": 'button:has-text("セット")',
    "finish": 'button:has-text("入力終了")',
    "total_input": 'input[name="total"], input[ng-model="vm.cAmountTotal"]',
    "purchase": 'button:has-text("購入する")',
    "purchase_ok": 'button:has-text("OK")',
    "cancel": 'button:has-text("取消")',
}
WIN_LABEL = "単勝"
RACE_TEXT = r"(?<![0-9]){race}R"
TOTAL_SHOWN = re.compile(r"合計金額\s*([0-9,]+)\s*円")
RECEIPT_SHOWN = re.compile(r"受付番号\D{0,12}?([0-9]+)")
UNIT_YEN = 100


def _first_line(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0][:200]}" if lines else type(exc).__name__


def _venue_and_race(race_id: str) -> tuple[str, int]:
    match = re.fullmatch(r"jra:[0-9]{4}-[0-9]{2}-[0-9]{2}:([A-Z]+):([0-9]{2})", race_id)
    if match is None:
        raise PatError(f"not a race of a venue: {race_id!r}")
    return match.group(1), int(match.group(2))


def _venue_names() -> dict[str, str]:
    return {code: str(v["name"]) for code, v in load_country_yaml(COUNTRY, "jra")["venues"].items()}


def parse_history(text: str, day: date) -> list[Purchase]:
    """The Win bets of a 投票内容照会 page's text, one per 受付番号 block (UNVERIFIED on the real
    site: a block it cannot read gives no entry, so the bet reads unconfirmed)."""
    codes = {name: code for code, name in _venue_names().items()}
    out: list[Purchase] = []
    for block in re.split(r"(?=受付番号)", text):
        receipt = RECEIPT_SHOWN.match(block)
        venue = next((code for name, code in codes.items() if name in block), None)
        race = re.search(r"(?<![0-9])([0-9]{1,2})R", block)
        horse = re.search(rf"{WIN_LABEL}\D{{0,20}}?([0-9]{{1,2}})(?![0-9])", block)
        stake = re.search(r"([0-9][0-9,]*)円", block)
        if not (receipt and venue and race and horse and stake):
            continue
        out.append(
            Purchase(
                race_id=capture.race_id(day, venue, int(race.group(1))),
                pool=POOL,
                combination=str(int(horse.group(1))),
                stake_yen=int(stake.group(1).replace(",", "")),
                receipt_no=receipt.group(1),
            )
        )
    return out


class PlaywrightDriver:
    """The 即PAT site in a Chromium driven by Playwright, headed by default so the owner can
    watch; a context manager. No tracing, video or screenshot. A failed step raises a PatError
    naming the step (the login's: its exception type only)."""

    def __init__(self, base_url: str = PAT_BASE_URL, *, headless: bool = False):
        self.base_url = base_url
        self.headless = headless
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._accept_dialogs = False
        self._race_id: str | None = None
        self._receipt: str | None = None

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
        if browser is not None:
            browser.close()
        if playwright is not None:
            playwright.stop()

    def _dialog(self, dialog: Any) -> None:
        """A JavaScript dialog is accepted only during a submit or a cancel, else dismissed."""
        if self._accept_dialogs:
            dialog.accept()
        else:
            dialog.dismiss()

    def _step(self, name: str, action: Callable[[], Any], *, secret: bool = False) -> Any:
        if self._page is None:
            raise PatError(f"即PAT {name}: the browser is not open (use the driver in a with)")
        failure = None
        try:
            return action()
        except PatError:
            raise
        except Exception as exc:
            failure = type(exc).__name__ if secret else _first_line(exc)
        raise PatError(f"即PAT {name} failed: {failure}") from None

    def _on(self, key: str, **fmt: Any) -> Any:
        return self._page.locator(SELECTORS[key].format(**fmt) if fmt else SELECTORS[key])

    def _first_of(self, first: str, second: str, **fmt: Any) -> bool:
        """Wait for either selector; whether the first is the one on the page."""
        either = f"{SELECTORS[first].format(**fmt)}, {SELECTORS[second].format(**fmt)}"
        self._page.locator(either).first.wait_for(state="visible")
        return self._on(first, **fmt).count() > 0

    def _to_menu(self) -> None:
        if self._on("menu_bet").count() == 0 and self._on("home").count() > 0:
            self._on("home").first.click()
        self._on("menu_bet").first.wait_for(state="visible")

    def login(self, credentials: Credentials) -> None:
        def go() -> None:
            page = self._page
            page.goto(self.base_url)
            self._on("inet_id").first.fill(credentials.inet_id)
            self._on("inet_id_next").first.click()
            self._on("subscriber_no").first.fill(credentials.subscriber_no)
            self._on("pin").first.fill(credentials.pin)
            self._on("pars").first.fill(credentials.pars)
            self._on("member_next").first.click()
            if not self._first_of("menu_bet", "notice_ok"):
                self._on("notice_ok").first.click()
            self._on("menu_bet").first.wait_for(state="visible")

        self._step("login", go, secret=True)

    def open_win_slip(self, race_id: str) -> None:
        venue, race = _venue_and_race(race_id)
        name = _venue_names()[venue]

        def go() -> None:
            self._to_menu()
            self._on("menu_bet").first.click()
            if self._first_of("venue_select", "venue_button", venue=name):
                self._on("venue_select").first.select_option(label=name)
            else:
                self._on("venue_button", venue=name).first.click()
            text = re.compile(RACE_TEXT.format(race=race))
            if self._first_of("race_select", "race_button"):
                self._on("race_select").first.select_option(label=f"{race}R")
            else:
                self._on("race_button").filter(has_text=text).first.click()
            self._on("pool_select").first.select_option(label=WIN_LABEL)

        self._step(f"open the Win slip of {race_id}", go)
        self._race_id = race_id

    def fill(self, horse_no: int, stake_yen: int) -> None:
        def go() -> None:
            if self._first_of("horse_input", "horse_check", horse=horse_no):
                self._on("horse_input").first.fill(str(horse_no))
            else:
                self._on("horse_check", horse=horse_no).first.click()
            if self._first_of("amount_yen", "amount_units"):
                self._on("amount_yen").first.fill(str(stake_yen))
            else:
                self._on("amount_units").first.fill(str(stake_yen // UNIT_YEN))
            if self._on("set").count() > 0:
                self._on("set").first.click()

        self._step(f"fill horse {horse_no}, ¥{stake_yen}", go)

    def reach_confirm(self, total_yen: int) -> int:
        venue, race = _venue_and_race(self._race_id or "")
        name = _venue_names()[venue]

        def go() -> int:
            self._on("finish").first.click()
            self._on("total_input").first.wait_for(state="visible")
            body = self._page.locator("body")
            body.filter(has_text=TOTAL_SHOWN).wait_for()
            text = body.inner_text()
            race_shown = re.search(RACE_TEXT.format(race=race), text)
            if name not in text or race_shown is None or WIN_LABEL not in text:
                raise PatError(f"the confirm screen does not show {name} {race}R {WIN_LABEL}")
            self._on("total_input").first.fill(str(total_yen))
            return int(TOTAL_SHOWN.search(text).group(1).replace(",", ""))

        return self._step("reach the confirm screen", go)

    def submit(self) -> str:
        def go() -> str:
            self._accept_dialogs = True
            try:
                self._on("purchase").first.click()
                receipt = self._page.locator("body").filter(has_text=RECEIPT_SHOWN)
                ok = self._on("purchase_ok").first
                receipt.or_(ok).first.wait_for(state="visible")
                if receipt.count() == 0 and ok.is_visible():  # a 購入しますか? OK on the page
                    ok.click()
                    receipt.wait_for(state="visible")
                self._receipt = RECEIPT_SHOWN.search(receipt.inner_text()).group(1)
                return self._receipt
            finally:
                self._accept_dialogs = False

        self._receipt = None
        return self._step("submit", go)

    def cancel(self) -> None:
        def go() -> None:
            self._accept_dialogs = True
            try:
                if self._on("cancel").count() > 0:
                    self._on("cancel").first.click()
                self._on("home").first.wait_for(state="visible", timeout=5_000)
                self._on("home").first.click()
                self._on("menu_bet").first.wait_for(state="visible")
            finally:
                self._accept_dialogs = False

        self._step("cancel", go)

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
    yes: Annotated[bool, typer.Option("--yes", help="Arm without the prompt.")] = False,
) -> None:
    """Arm a race day for real submissions until the end of its JST day. The owner's command."""
    race_day = _day(day)
    if not yes:
        typer.confirm(
            f"Arm {race_day.isoformat()}: `pat run` then submits real 即PAT test bets?", abort=True
        )
    try:
        path = arm_day(race_day, now=datetime.now(UTC))
        stop = kill_switch_path(race_day)
    except (PatError, OSError, RuntimeError) as exc:
        _fail(exc)
    typer.echo(f"armed {race_day.isoformat()} until the end of its JST day: {path}")
    typer.echo(f"to stop every submission that day: touch {stop}")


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


@pat_app.command("check")
def check_command(
    venue: Annotated[
        str | None, typer.Option("--venue", help="A venue code with a race on sale.")
    ] = None,
    race: Annotated[int | None, typer.Option("--race", help="The race number.")] = None,
    day: Annotated[str | None, typer.Option("--day", help=DAY_HELP + " Default: today.")] = None,
    horse: Annotated[int, typer.Option("--horse", help="The horse number.")] = 1,
    headless: Annotated[bool, typer.Option("--headless", help="Hide the browser.")] = False,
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
                shown = driver.reach_confirm(limits.test_stake_yen)
                typer.echo(
                    f"{rid} horse {horse}: confirm screen shows ¥{shown} "
                    f"in {_seconds(start, clock.now()):.1f} s"
                )
                driver.cancel()
                typer.echo("cancelled: nothing submitted")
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
    """Each attempt's latencies: board stamp to seen, seen to submit, submit to receipt, and the
    receipt's margin to the T-1 close."""
    race_day = _day(day)
    try:
        path = timing_path(race_day)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    except (PatError, OSError, RuntimeError) as exc:
        _fail(exc)
    if not lines:
        typer.echo(f"{race_day.isoformat()}: no attempt timed")
        return
    typer.echo("race, outcome: stamp->seen, seen->submit, submit->receipt, margin to the close")
    for line in lines:
        record = json.loads(line)
        got = timing_latencies(record)
        typer.echo(
            f"{record.get('race_id')} {record.get('outcome')}: "
            + ", ".join(_figure(got[key]) for key in got)
        )
