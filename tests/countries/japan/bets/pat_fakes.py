"""Fakes for the 即PAT placer tests (#1111, #1146): a fake clock, a fake 即PAT driver over a fake
account, a race's public Win odds page as the poller sees it, and the macOS Keychain behind
``subprocess.run``. No network, no browser and no real Keychain: every value is invented.

The placer module is imported inside the fakes only (``_pat()``), so while it is missing the
import error a red run reports is the test module's own.
"""

from __future__ import annotations

import dataclasses
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc
JST = timezone(timedelta(hours=9))

# The four 即PAT items, as the owner stores them with `security add-generic-password -s <service>`.
SERVICES = {
    "inet_id": "horsetrack-ipat-inet-id",
    "subscriber_no": "horsetrack-ipat-subscriber-no",
    "pin": "horsetrack-ipat-pin",
    "pars": "horsetrack-ipat-pars",
}
# Invented secrets, each a token no timestamp, number or word of the placer's own can contain.
SECRETS = {
    "inet_id": "inetQZ7vK2",
    "subscriber_no": "subWX4rT9q",
    "pin": "pinHJ8mB3z",
    "pars": "parsNC5yL6",
}
NOT_FOUND = (
    "security: SecKeychainSearchCopyNext: The specified item could not be found in the keychain."
)


def _pat():
    from horsetrack.countries.japan.bets import pat

    return pat


def jst(day: date, hour: int, minute: int = 0, second: float = 0.0) -> datetime:
    """A Tokyo wall-clock time on ``day`` as an aware UTC datetime."""
    local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=JST)
    return (local + timedelta(seconds=second)).astimezone(UTC)


# ---------------------------------------------------------------- the clock


class FakeClock:
    """``now()`` (aware UTC) and ``sleep(seconds)``, which only moves the fake time on. A loop that
    calls either without end fails instead of hanging the suite."""

    MAX_CALLS = 200_000

    def __init__(self, start: datetime):
        assert start.tzinfo is not None
        self.t = start
        self.calls = 0
        self.slept: list[float] = []

    def _tick(self) -> None:
        self.calls += 1
        if self.calls > self.MAX_CALLS:
            raise RuntimeError("runaway loop: the fake clock was read too often")

    def now(self) -> datetime:
        self._tick()
        return self.t

    def sleep(self, seconds: float) -> None:
        self._tick()
        if seconds < 0:
            raise AssertionError(f"sleep({seconds}): a negative sleep")
        self.slept.append(float(seconds))
        self.t += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        """Time spent inside a fake call (a page load, a click)."""
        self.t += timedelta(seconds=seconds)

    def goto(self, when: datetime) -> None:
        """Move on to ``when`` (never back)."""
        assert when >= self.t, f"the fake clock cannot go back from {self.t} to {when}"
        self.t = when


# ---------------------------------------------------------------- the public Win odds page


def constant_odds(stamp: datetime | None) -> dict[int, float | None]:
    return {1: 4.2, 2: 3.1, 3: 7.5, 4: 12.0, 5: 2.6, 6: 19.8}


class FakeBoards:
    """A race's public Win odds page: a board stamped at every whole minute from post - 30 min to
    ``last_stamp`` (default post - 1 min), each readable ``lag_s`` seconds after its stamp.
    Calling it is one request: it returns the latest board readable at the request's start as a
    ``pat.Board`` (no stamp and no prices before the first is readable), records the request's
    start, the stamp it got and its response end, having spent ``read_s`` seconds (a number, or
    ``read_s(start, stamp)`` for a response whose time depends on what it brings). ``fails(start)``
    true: the request raises ConnectionError instead (its stamp recorded as None). ``on_read(at)``
    runs after each request (a test touching the kill switch mid-wait)."""

    MAX_READS = 5_000

    def __init__(
        self,
        clock: FakeClock,
        post_utc: datetime,
        *,
        lag_s: float = 45.0,
        read_s: float | Callable[[datetime, datetime | None], float] = 0.0,
        odds: Callable[[datetime | None], Mapping[int, float | None]] = constant_odds,
        last_stamp: datetime | None = None,
        on_read: Callable[[datetime], None] | None = None,
        fails: Callable[[datetime], bool] | None = None,
    ):
        self.clock = clock
        self.post = post_utc
        self.lag = timedelta(seconds=lag_s)
        self.read_s = read_s
        self.odds = odds
        self.last_stamp = post_utc - timedelta(minutes=1) if last_stamp is None else last_stamp
        self.on_read = on_read
        self.fails = fails
        self.reads: list[tuple[datetime, datetime | None]] = []  # (request start, stamp got)
        self.ends: list[datetime] = []  # each request's response end, in the same order

    @property
    def post2(self) -> datetime:
        return self.post - timedelta(minutes=2)

    @property
    def post2_readable(self) -> datetime:
        """When the post - 2 board is first readable."""
        return self.post2 + self.lag

    def stamp_at(self, at: datetime) -> datetime | None:
        latest = None
        for k in range(30, 0, -1):
            stamp = self.post - timedelta(minutes=k)
            if stamp > self.last_stamp:
                break
            if stamp + self.lag <= at:
                latest = stamp
        return latest

    def __call__(self):
        if len(self.reads) >= self.MAX_READS:
            raise RuntimeError("runaway poller: too many requests to the odds page")
        at = self.clock.now()
        failed = self.fails is not None and self.fails(at)
        stamp = None if failed else self.stamp_at(at)
        self.reads.append((at, stamp))
        spend = self.read_s(at, stamp) if callable(self.read_s) else self.read_s
        if spend:
            self.clock.advance(spend)
        self.ends.append(self.clock.t)
        if self.on_read is not None:
            self.on_read(at)
        if failed:
            raise ConnectionError("the odds page did not load")
        odds = {} if stamp is None else dict(self.odds(stamp))
        return _pat().Board(stamp_utc=stamp, win_odds=odds)

    @property
    def times(self) -> list[datetime]:
        return [at for at, _ in self.reads]

    def first_seen(self, stamp: datetime) -> datetime | None:
        """The start of the first request that got a board stamped at or after ``stamp``."""
        return next((at for at, got in self.reads if got is not None and got >= stamp), None)

    def first_read(self, stamp: datetime) -> tuple[datetime, datetime] | None:
        """The start and the response end of the first request that got the board ``stamp``."""
        pairs = zip(self.reads, self.ends, strict=True)
        return next(((at, end) for (at, got), end in pairs if got == stamp), None)


def slow_first(stamp: datetime, until: datetime) -> Callable[[datetime, datetime | None], float]:
    """A ``read_s`` for FakeBoards: the first request that gets the board ``stamp`` responds at
    ``until`` (the page hung); every other request responds at once."""
    hung: list[datetime] = []

    def read_s(at: datetime, got: datetime | None) -> float:
        if got == stamp and not hung:
            hung.append(at)
            return max(0.0, (until - at).total_seconds())
        return 0.0

    return read_s


# ---------------------------------------------------------------- the driver


@dataclass
class Call:
    name: str
    args: tuple
    start: datetime
    end: datetime


@dataclass
class Account:
    """The fake 即PAT account several drivers (several runs of one day) share: its purchases, as
    its 投票内容照会 lists them."""

    purchases: list[Any] = field(default_factory=list)


LATENCY = {  # fake seconds each driver step takes
    "login": 2.5,
    "open_win_slip": 0.6,
    "fill": 0.3,
    "reach_confirm": 0.4,
    "submit": 0.9,
    "cancel": 0.2,
    "history": 1.1,
}
# How the history shows the latest submission: as made, or not at all, or another bet in its place.
HISTORY_MODES = ("true", "missing", "other_horse", "other_stake", "other_race", "raises")


def confirm_shown(**fields: Any) -> Any:
    """What a confirm screen shows, as ``pat.ConfirmShown(race_id, pool, horse_no, stake_yen,
    total_yen, close_utc)`` (#1146; ``close_utc``, the purchase list's 締切時刻 as an aware
    datetime or None when not read, #1158). While the placer has no ConfirmShown yet (#1111's
    placer read the total alone), the total alone; while its ConfirmShown has no ``close_utc``
    (before #1158), the screen without it. Either way a red run fails on the placer's behaviour,
    not here."""
    pat = _pat()
    if not hasattr(pat, "ConfirmShown"):
        return fields["total_yen"]
    if "close_utc" not in {f.name for f in dataclasses.fields(pat.ConfirmShown)}:
        fields.pop("close_utc", None)
    return pat.ConfirmShown(**fields)


class FakeDriver:
    """The ``PatDriver`` interface, over a fake account: ``login(credentials)``,
    ``open_win_slip(race_id)``, ``fill(horse_no, stake_yen)``, ``reach_confirm(total_yen) ->
    pat.ConfirmShown`` (enters the total, reaches the confirm screen, returns what it shows: the
    race, the pool, the horse, the bet's stake and the 合計金額), ``submit() -> str`` (the receipt
    number), ``cancel()``, ``history() -> list[pat.Purchase]``; ``close()`` is accepted. A step out
    of order (a submit without a slip on the confirm screen) fails the test. ``state`` is ``out``
    (not logged in), ``menu`` (no slip open), ``slip``, ``filled`` or ``confirm``.

    ``confirm_total`` replaces the total every confirm screen shows; ``confirm_shows`` maps the
    n-th confirm screen of this driver (from 0) to the fields it shows otherwise.
    ``close_shown(race_id)`` is the 締切時刻 the purchase list shows for the slip's race (#1158),
    an aware datetime, or None when the screen shows none to read; without it every screen's
    ``close_utc`` is None (not read). ``on_submit()``
    runs at the click, before anything else (a test copying the bet log as the click found it).
    ``submit_raises``: the click goes through, then the page fails (ConnectionError); with
    ``submit_error`` that exception is raised instead. ``submit_rejects``: 即PAT refuses the
    purchase outright, no receipt and no money moved: ``pat.PatRejected``, the slip left on the
    confirm screen."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        account: Account | None = None,
        history_mode: str = "true",
        confirm_total: int | None = None,
        confirm_shows: Mapping[int, Mapping[str, Any]] | None = None,
        submit_raises: bool = False,
        submit_error: Callable[[], BaseException] | None = None,
        submit_rejects: bool = False,
        on_submit: Callable[[], None] | None = None,
        login_error: Callable[[Any], str] | None = None,
        close_shown: Callable[[str], datetime | None] | None = None,
    ):
        assert history_mode in HISTORY_MODES
        self.clock = clock
        self.account = Account() if account is None else account
        self.history_mode = history_mode
        self.confirm_total = confirm_total
        self.confirm_shows = {int(n): dict(v) for n, v in (confirm_shows or {}).items()}
        self.submit_raises = submit_raises
        self.submit_error = submit_error
        self.submit_rejects = submit_rejects
        self.on_submit = on_submit
        self.login_error = login_error
        self.close_shown = close_shown
        self.state = "out"
        self.slip: dict[str, Any] = {}
        self.calls: list[Call] = []
        self.logins: list[Any] = []
        self.opened: list[str] = []
        self.confirmed: list[dict[str, Any]] = []
        self.submitted: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []
        self.cancelled: list[dict[str, Any]] = []

    def _step(self, name: str, *args: Any) -> Call:
        start = self.clock.now()
        self.clock.advance(LATENCY[name])
        call = Call(name, args, start, self.clock.t)
        self.calls.append(call)
        return call

    def names(self) -> list[str]:
        return [c.name for c in self.calls]

    def first(self, name: str) -> Call:
        return next(c for c in self.calls if c.name == name)

    def login(self, credentials: Any) -> None:
        self._step("login")
        self.logins.append(credentials)
        if self.login_error is not None:
            raise RuntimeError(self.login_error(credentials))
        self.state = "menu"

    def open_win_slip(self, race_id: str) -> None:
        assert self.state == "menu", f"open_win_slip({race_id}) while {self.state}"
        self._step("open_win_slip", race_id)
        self.opened.append(race_id)
        self.slip = {"race_id": race_id}
        self.state = "slip"

    def fill(self, horse_no: int, stake_yen: int) -> None:
        assert self.state == "slip", f"fill while {self.state}"
        self._step("fill", horse_no, stake_yen)
        self.slip.update(horse_no=int(horse_no), stake_yen=int(stake_yen))
        self.state = "filled"

    def reach_confirm(self, total_yen: int) -> Any:
        assert self.state == "filled", f"reach_confirm while {self.state}"
        self._step("reach_confirm", total_yen)
        self.slip["total_yen"] = int(total_yen)
        n = len(self.confirmed)
        self.confirmed.append(dict(self.slip))
        self.state = "confirm"
        stake, race_id = self.slip["stake_yen"], self.slip["race_id"]
        shown = {
            "race_id": race_id,
            "pool": "WIN",
            "horse_no": self.slip["horse_no"],
            "stake_yen": stake,
            "total_yen": stake if self.confirm_total is None else self.confirm_total,
            "close_utc": None if self.close_shown is None else self.close_shown(race_id),
        }
        shown.update(self.confirm_shows.get(n, {}))
        return confirm_shown(**shown)

    def submit(self) -> str:
        assert self.state == "confirm", f"submit clicked while {self.state}: no slip at confirm"
        if self.on_submit is not None:
            self.on_submit()
        self._step("submit")
        if self.submit_rejects:
            self.rejected.append(dict(self.slip))
            raise _pat().PatRejected("即PAT refused the purchase: no 受付番号")
        bet = dict(self.slip)
        self.submitted.append(bet)
        self.state = "menu"
        self.slip = {}
        receipt = f"R{len(self.account.purchases) + 1:04d}"
        self.account.purchases.append(
            _pat().Purchase(
                race_id=bet["race_id"],
                pool="WIN",
                combination=str(bet["horse_no"]),
                stake_yen=bet["stake_yen"],
                receipt_no=receipt,
            )
        )
        if self.submit_error is not None:
            raise self.submit_error()
        if self.submit_raises:
            raise ConnectionError("the page closed after the click")
        return receipt

    def cancel(self) -> None:
        self._step("cancel")
        if self.state in ("slip", "filled", "confirm"):
            self.cancelled.append(dict(self.slip))
            self.slip = {}
            self.state = "menu"

    def history(self) -> list[Any]:
        self._step("history")
        shown = list(self.account.purchases)
        if self.history_mode == "raises":
            raise TimeoutError("投票内容照会 did not load")
        if self.history_mode == "true" or not shown:
            return shown
        last = shown[-1]
        if self.history_mode == "missing":
            return shown[:-1]
        race = last.race_id
        if self.history_mode == "other_race":
            race = race[:-2] + f"{int(race[-2:]) % 12 + 1:02d}"
        horse = (
            int(last.combination) + 1 if self.history_mode == "other_horse" else last.combination
        )
        stake = last.stake_yen * 10 if self.history_mode == "other_stake" else last.stake_yen
        return shown[:-1] + [
            _pat().Purchase(
                race_id=race,
                pool=last.pool,
                combination=str(horse),
                stake_yen=stake,
                receipt_no=last.receipt_no,
            )
        ]

    def close(self) -> None:
        """Closing the browser is allowed at any time; it changes nothing the tests read."""


# ---------------------------------------------------------------- the Keychain


class FakeKeychain:
    """``subprocess.run`` as macOS answers ``security find-generic-password -s <service> -w``: the
    item's secret and a newline, or exit 44 when there is no such item (CalledProcessError under
    ``check=True``). Every ``security`` command is recorded in ``calls``; any other command goes to
    the real ``subprocess.run``."""

    def __init__(self, real_run: Callable[..., Any], items: Mapping[str, str]):
        self.real_run = real_run
        self.items = dict(items)
        self.calls: list[Any] = []

    def __call__(self, args: Any, *rest: Any, **kwargs: Any) -> Any:
        if isinstance(args, (str, bytes)):
            if "security" in str(args):
                self.calls.append(args)
                raise AssertionError(f"the Keychain is read through an argv list, not {args!r}")
            return self.real_run(args, *rest, **kwargs)
        argv = [str(a) for a in args]
        if not argv or Path(argv[0]).name != "security":
            return self.real_run(args, *rest, **kwargs)
        self.calls.append(argv)
        if kwargs.get("shell"):
            raise AssertionError("the Keychain is never read through a shell")
        service = argv[argv.index("-s") + 1] if "-s" in argv[:-1] else None
        secret = self.items.get(service) if argv[1:2] == ["find-generic-password"] else None
        code, out, err = (
            (0, secret + "\n", "") if secret is not None else (44, "", NOT_FOUND + "\n")
        )
        text = bool(kwargs.get("text") or kwargs.get("universal_newlines")) or bool(
            kwargs.get("encoding") or kwargs.get("errors")
        )
        stdout: Any = out if text else out.encode()
        stderr: Any = err if text else err.encode()
        if kwargs.get("check") and code:
            raise subprocess.CalledProcessError(code, argv, stdout, stderr)
        return subprocess.CompletedProcess(argv, code, stdout, stderr)
