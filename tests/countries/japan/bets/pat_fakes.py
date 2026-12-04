"""Fakes for the 即PAT placer tests (#1111, #1146, #1156): a fake clock, a fake 即PAT driver over a
fake account, a race's public Win odds page as the poller sees it, the macOS Keychain behind
``subprocess.run``, and a browser page (``FakePage`` on a ``FakeSite``) the real
``PlaywrightDriver`` can drive without Chromium. No network, no browser and no real Keychain:
every value is invented.

The placer module is imported inside the fakes only (``_pat()``), so while it is missing the
import error a red run reports is the test module's own.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit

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


# ---------------------------------------------------------------- a browser page (#1156)

# The steps of the browser login, as its error names the one it stopped at (the owner's patch,
# tested on the real 即PAT on 2026-12-04); "open", before the first page, is left out here.
LOGIN_STAGES = (
    "INET-ID field",
    "INET-ID login button",
    "subscriber-number field",
    "PIN field",
    "P-ARS field",
    "member login button",
    "menu or notice after login",
    "menu (通常投票)",
)


def stage_problem(text: str, stage: str) -> str | None:
    """Why ``text`` does not name the login step ``stage`` alone, or None."""
    if stage not in text:
        return f"does not name the step {stage!r}"
    others = [s for s in LOGIN_STAGES if s != stage and s in text]
    return f"names {others} besides {stage!r}" if others else None


def names_shown(text: str, name: str) -> bool:
    """``name`` (an input's name) in ``text`` as a whole word."""
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


class Unsupported(BaseException):
    """The fake page was asked for something it does not model. A BaseException, so a driver's
    ``except Exception`` cannot turn it into a login error: the test errors, naming the call."""


class PageError(Exception):
    """Playwright's ``Error``: a page call that failed."""


class PageTimeout(PageError):
    """Playwright's ``TimeoutError`` (named so): what a locator raises when nothing it waits for
    appears. The fake raises it at once, with no real wait."""


PageTimeout.__name__ = PageTimeout.__qualname__ = "TimeoutError"

VOID_TAGS = frozenset("area base br col embed hr img input link meta source track wbr".split())
UNSHOWN_TAGS = frozenset("head title meta script style link base".split())
NOT_FOUND_PAGE = (
    "<!doctype html><html><head><title>404 Not Found</title></head><body>Not Found</body></html>"
)
_PART = re.compile(
    r"\[(?P<attr>[\w-]+)(?:(?P<op>[*^$]?=)"
    r"""(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[\w-]+)))?\]"""
    r"|#(?P<id>[\w-]+)"
    r"|\.(?P<cls>[\w-]+)"
    r"""|:has-text\((?:"(?P<tdq>[^"]*)"|'(?P<tsq>[^']*)')\)"""
)
_TAG = re.compile(r"\*|[a-zA-Z][\w-]*")


def _norm(text: str) -> str:
    """Whitespace collapsed (a no-break space too) and trimmed, as Playwright matches text."""
    return " ".join(text.split())


def _split_top(selector: str, sep: str) -> list[str]:
    """``selector`` split at each ``sep`` outside quotes, brackets and parentheses."""
    out, depth, quote, start, i = [], 0, None, 0, 0
    while i < len(selector):
        ch = selector[i]
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth == 0 and selector.startswith(sep, i):
            out.append(selector[start:i].strip())
            start = i + len(sep)
            i = start
            continue
        i += 1
    out.append(selector[start:].strip())
    return out


def selector_alternatives(selector: str) -> list[str]:
    """The comma-separated alternatives of a CSS selector list, in order."""
    return _split_top(selector, ",")


@dataclass(eq=False)
class Element:
    tag: str
    attrs: dict[str, str]
    form: Element | None  # the form it sits in
    text: str = ""  # its text, descendants included, scripts left out

    def visible(self) -> bool:
        style = self.attrs.get("style", "").replace(" ", "").lower()
        return not (
            self.tag in UNSHOWN_TAGS
            or "hidden" in self.attrs
            or (self.tag == "input" and self.attrs.get("type", "").lower() == "hidden")
            or "display:none" in style
            or "visibility:hidden" in style
        )


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[Element] = []
        self.open: list[Element] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        form = next((e for e in reversed(self.open) if e.tag == "form"), None)
        element = Element(tag, {k: v or "" for k, v in attrs}, form)
        self.elements.append(element)
        if tag not in VOID_TAGS:
            self.open.append(element)

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.open) - 1, -1, -1):
            if self.open[i].tag == tag:
                del self.open[i:]
                return

    def handle_data(self, data: str) -> None:
        if self.open and self.open[-1].tag in ("script", "style"):
            return
        for element in self.open:
            element.text += data


def _compile(alternative: str) -> tuple[str | None, list[re.Match]]:
    head = _TAG.match(alternative)
    tag = head.group(0).lower() if head else None
    pos, parts = (head.end() if head else 0), []
    while pos < len(alternative):
        part = _PART.match(alternative, pos)
        if part is None:
            raise Unsupported(
                f"FakePage: the selector {alternative!r} uses CSS the fake does not model; it "
                "knows tag, [attr], [attr=v], [attr*=v], [attr^=v], [attr$=v], #id, .class, "
                ':has-text("v") and comma lists'
            )
        parts.append(part)
        pos = part.end()
    if tag is None and not parts:
        raise Unsupported(f"FakePage: an empty selector in {alternative!r}")
    return tag, parts


def _matches(element: Element, tag: str | None, parts: list[re.Match]) -> bool:
    if tag not in (None, "*") and element.tag != tag:
        return False
    for part in parts:
        if part.group("attr"):
            name = part.group("attr").lower()
            if name not in element.attrs:
                return False
            op = part.group("op")
            if op:
                want = next(g for g in part.group("dq", "sq", "bare") if g is not None)
                have = element.attrs[name]
                ok = {
                    "=": have == want,
                    "*=": bool(want) and want in have,
                    "^=": bool(want) and have.startswith(want),
                    "$=": bool(want) and have.endswith(want),
                }[op]
                if not ok:
                    return False
        elif part.group("id"):
            if element.attrs.get("id") != part.group("id"):
                return False
        elif part.group("cls"):
            if part.group("cls") not in element.attrs.get("class", "").split():
                return False
        else:  # :has-text: a case-insensitive substring of the element's text, trimmed
            want = part.group("tdq") if part.group("tdq") is not None else part.group("tsq")
            if _norm(want).casefold() not in _norm(element.text).casefold():
                return False
    return True


class FakeSite:
    """A 即PAT-like site for ``FakePage``: ``pages`` maps a URL path to its HTML, or to a function
    of the form posted to it ({name: value}) that returns the HTML; ``redirects`` maps a path to
    the URL (path and query) a GET of it lands on. A path with no page serves a 404 page.
    ``requests`` records every request as (method, path, query as parse_qs, form)."""

    def __init__(
        self,
        pages: Mapping[str, str | Callable[[dict[str, str]], str]],
        redirects: Mapping[str, str] | None = None,
    ):
        self.pages = dict(pages)
        self.redirects = dict(redirects or {})
        self.requests: list[tuple[str, str, dict, dict]] = []

    def posts(self) -> list[tuple[str, dict[str, str]]]:
        return [(path, form) for method, path, _, form in self.requests if method == "POST"]


class FakePage:
    """The part of Playwright's sync ``Page`` the 即PAT driver may use, over a ``FakeSite``:
    ``url``, ``goto(url)``, ``title()``, ``content()`` (the HTML as served),
    ``locator(selector)`` (CSS: tag, ``[attr]``, ``[attr="v"]``, ``*=``, ``^=``, ``$=``, ``#id``,
    ``.class``, ``:has-text("v")``, comma lists; then optionally `` >> visible=true`` or
    ``false``),
    ``evaluate(script)``, ``set_default_timeout``, ``set_default_navigation_timeout``,
    ``wait_for_load_state`` and ``on`` (both no-ops).

    No JavaScript runs. ``evaluate(script)`` answers any script given no argument with the page's
    shape as the owner's second patch reads it (#1156, tested on the real 即PAT on 2026-12-04):
    {``t``: the title, ``u``: the URL path, ``i``: ``type:name|ng-model`` of each input and select
    but a ``type=hidden`` one (the name, else the id, else ``?``; the ng-model attribute or
    nothing), followed by ``(hidden)`` when the fake counts it not shown (its offsetParent null),
    ``x``: the body's text, whitespace collapsed, from 300 characters before the first ``合計`` to
    200 after it, or ``no 合計`` (hidden elements' text included: the fake has no layout),
    ``a``: ``A:<text>|<title>`` (``B:`` for a button) of each visible link and button, text and
    title cut at 16 characters, at most 45, ``f``: each frame's name or its absolute src}. A
    script given an argument is not modelled (``Unsupported``). A click on an element whose
    ``onclick`` calls ``send(`` submits its form (else the page's first), a link with an ``href``
    other than ``#`` or ``javascript:`` follows it, a submit button submits its form; ``fill``
    sets a value as a browser does (the HTML's ``value`` attribute is left as served). Anything
    else raises ``Unsupported``. Its errors read like Playwright's call log: the call, the locator
    and the page's URL, and a ``fill``'s value."""

    ORIGIN = "https://pat.invalid/"

    def __init__(self, site: FakeSite):
        self.site = site
        self.timeout_ms: float = 30_000
        self._url = "about:blank"
        self._html = ""
        self._elements: list[Element] = []
        self._values: dict[int, str] = {}
        self.filled: list[tuple[str | None, str]] = []  # (the input's name, the value) per fill

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise Unsupported(
            f"FakePage.{name}: not modelled (no JavaScript evaluation); read the page with "
            "title(), url, content() or locator(css)"
        )

    @property
    def url(self) -> str:
        return self._url

    def goto(self, url: str, **_: Any) -> None:
        self._load("GET", url, {})

    def title(self) -> str:
        return next((_norm(e.text) for e in self._elements if e.tag == "title"), "")

    def content(self) -> str:
        return self._html

    def evaluate(self, expression: str, arg: Any = None) -> dict[str, Any]:
        if arg is not None:
            raise Unsupported(
                f"FakePage.evaluate(script, {arg!r}): only the page-shape script, given no "
                "argument, is modelled"
            )

        def kind(e: Element) -> str:
            if e.tag == "select":
                return "select-multiple" if "multiple" in e.attrs else "select-one"
            return e.attrs.get("type", "").lower() or "text"

        def field(e: Element) -> str:
            name = e.attrs.get("name") or e.attrs.get("id") or "?"
            shown = "" if e.visible() else "(hidden)"
            return f"{kind(e)}:{name}|{e.attrs.get('ng-model', '')}{shown}"

        def label(e: Element) -> str:
            return f"{e.tag[0].upper()}:{_norm(e.text)[:16]}|{e.attrs.get('title', '')[:16]}"

        body = _norm(next((e.text for e in self._elements if e.tag == "body"), ""))
        k = body.find("合計")
        return {
            "t": self.title(),
            "u": urlsplit(self._url).path,
            "i": [
                field(e)
                for e in self._elements
                if e.tag in ("input", "select") and kind(e) != "hidden"
            ],
            "x": "no 合計" if k < 0 else body[max(0, k - 300) : k + 200],
            "a": [label(e) for e in self._elements if e.tag in ("a", "button") and e.visible()][
                :45
            ],
            "f": [
                e.attrs.get("name")
                or (urljoin(self._url, e.attrs["src"]) if e.attrs.get("src") else "")
                for e in self._elements
                if e.tag in ("iframe", "frame")
            ],
        }

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, selector)

    def set_default_timeout(self, timeout: float) -> None:
        self.timeout_ms = timeout

    def set_default_navigation_timeout(self, timeout: float) -> None:
        pass

    def wait_for_load_state(self, *_: Any, **__: Any) -> None:
        pass

    def on(self, event: str, handler: Callable[..., Any]) -> None:
        pass

    # -------------------------------------------------- inside the fake

    def _load(self, method: str, url: str, form: Mapping[str, str]) -> None:
        base = self._url if self._url.startswith("http") else self.ORIGIN
        parts = urlsplit(urljoin(base, url))
        self.site.requests.append((method, parts.path or "/", parse_qs(parts.query), dict(form)))
        if method == "GET" and (parts.path or "/") in self.site.redirects:
            parts = urlsplit(urljoin(urlunsplit(parts), self.site.redirects[parts.path or "/"]))
            self.site.requests.append(("GET", parts.path or "/", parse_qs(parts.query), {}))
        page = self.site.pages.get(parts.path or "/")
        html = page(dict(form)) if callable(page) else page
        self._url = urlunsplit(parts._replace(fragment=""))
        self._html = NOT_FOUND_PAGE if html is None else html
        parser = _Parser()
        parser.feed(self._html)
        parser.close()
        self._elements = parser.elements
        self._values = {}

    def _value(self, element: Element) -> str:
        return self._values.get(id(element), element.attrs.get("value", ""))

    def _select(self, compiled: list[tuple[str | None, list[re.Match]]]) -> list[Element]:
        return [e for e in self._elements if any(_matches(e, t, p) for t, p in compiled)]

    def _activate(self, element: Element) -> None:
        tag, attrs = element.tag, element.attrs
        if "send(" in attrs.get("onclick", ""):  # the site's script posts the form
            form = element.form or next((e for e in self._elements if e.tag == "form"), None)
            if form is not None:
                self._submit(form)
            return
        if tag == "a":
            href = attrs.get("href", "")
            if href and not href.startswith(("#", "javascript:")):
                self._load("GET", href, {})
            return
        kind = attrs.get("type", "submit" if tag == "button" else "").lower()
        if tag in ("button", "input") and kind in ("submit", "image") and element.form is not None:
            self._submit(element.form)

    def _submit(self, form: Element) -> None:
        fields = {
            e.attrs["name"]: self._value(e)
            for e in self._elements
            if e.form is form
            and e.tag in ("input", "select", "textarea")
            and e.attrs.get("name")
            and e.attrs.get("type", "").lower() not in ("submit", "button", "image", "reset")
        }
        action = form.attrs.get("action") or self._url
        if form.attrs.get("method", "get").lower() == "post":
            self._load("POST", action, fields)
        else:
            self._load(
                "GET", urljoin(self._url, action).split("?")[0] + "?" + urlencode(fields), {}
            )


class FakeLocator:
    """Playwright's ``Locator`` on a ``FakePage``: ``first``, ``last``, ``nth(i)``, ``all()``,
    ``count()``, ``fill(value)``, ``click()``, ``wait_for(state=..., timeout=...)``,
    ``is_visible()``, ``get_attribute(name)``, ``inner_text()``, ``text_content()``,
    ``input_value()``. A call on an element that is not there raises ``PageTimeout`` at once; a
    call that needs one element on a locator matching several raises a strict-mode ``PageError``."""

    def __init__(self, page: FakePage, selector: str, index: int | None = None):
        self._page = page
        self._selector = selector
        self._index = index
        css, *chain = _split_top(selector, ">>")
        self._compiled = [_compile(a) for a in selector_alternatives(css)]
        self._visible: bool | None = None
        for step in chain:
            if step.replace(" ", "") not in ("visible=true", "visible=false"):
                raise Unsupported(f"FakePage: the selector step {step!r} of {selector!r}")
            self._visible = step.replace(" ", "") == "visible=true"

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise Unsupported(f"FakeLocator.{name}: not modelled (no JavaScript evaluation)")

    def _found(self) -> list[Element]:
        every = self._page._select(self._compiled)
        if self._visible is not None:
            every = [e for e in every if e.visible() == self._visible]
        if self._index is None:
            return every
        i = self._index if self._index >= 0 else len(every) + self._index
        return [every[i]] if 0 <= i < len(every) else []

    def _timeout(self, call: str, timeout: float | None) -> PageTimeout:
        ms = self._page.timeout_ms if timeout is None else timeout
        return PageTimeout(
            f"Locator.{call}: Timeout {ms:g}ms exceeded.\nCall log:\n"
            f"  - waiting for locator({self._selector!r}) on {self._page.url}"
        )

    def _one(self, call: str, timeout: float | None = None, *, shown: bool = False) -> Element:
        found = self._found()
        if len(found) > 1:
            raise PageError(
                f"Locator.{call}: strict mode violation: locator({self._selector!r}) resolved "
                f"to {len(found)} elements on {self._page.url}"
            )
        if not found or (shown and not found[0].visible()):
            raise self._timeout(call, timeout)
        return found[0]

    @property
    def first(self) -> FakeLocator:
        return FakeLocator(self._page, self._selector, 0)

    @property
    def last(self) -> FakeLocator:
        return FakeLocator(self._page, self._selector, -1)

    def nth(self, index: int) -> FakeLocator:
        return FakeLocator(self._page, self._selector, index)

    def count(self) -> int:
        return len(self._found())

    def all(self) -> list[FakeLocator]:
        return [self.nth(i) for i in range(self.count())]

    def fill(self, value: str, *, timeout: float | None = None, **_: Any) -> None:
        element = self._one(f"fill({value!r})", timeout, shown=True)
        kind = element.attrs.get("type", "text").lower()
        if element.tag not in ("input", "textarea") or kind in (
            "submit",
            "button",
            "image",
            "reset",
            "checkbox",
            "radio",
            "hidden",
            "file",
        ):
            raise PageError(
                f"Locator.fill({value!r}): Error: the element is not a text input on "
                f"{self._page.url}"
            )
        self._page._values[id(element)] = str(value)
        self._page.filled.append((element.attrs.get("name"), str(value)))

    def click(self, *, timeout: float | None = None, **_: Any) -> None:
        self._page._activate(self._one("click", timeout, shown=True))

    def wait_for(self, *, state: str = "visible", timeout: float | None = None) -> None:
        found = self._found()
        if len(found) > 1:
            self._one("wait_for", timeout)  # the strict-mode error
        element = found[0] if found else None
        ok = {
            "attached": element is not None,
            "detached": element is None,
            "visible": element is not None and element.visible(),
            "hidden": element is None or not element.visible(),
        }[state]
        if not ok:
            raise self._timeout("wait_for", timeout)

    def is_visible(self, **_: Any) -> bool:
        found = self._found()
        return bool(found) and found[0].visible()

    def get_attribute(self, name: str, *, timeout: float | None = None) -> str | None:
        return self._one("get_attribute", timeout).attrs.get(name.lower())

    def inner_text(self, *, timeout: float | None = None) -> str:
        return _norm(self._one("inner_text", timeout).text)

    def text_content(self, *, timeout: float | None = None) -> str:
        return self._one("text_content", timeout).text

    def input_value(self, *, timeout: float | None = None) -> str:
        return self._page._value(self._one("input_value", timeout))
