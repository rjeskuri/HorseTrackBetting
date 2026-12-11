"""Tickets #1111 and #1146: a light 即PAT placer, paper by default, armed Win test bets decided on
the latest board seen by a cutoff before 即PAT's close, the horse checked on the confirm screen,
the intent durable before the click, every attempt logged and timed.

Contract pinned here, module ``horsetrack.countries.japan.bets.pat`` (fake driver, fake clock,
synthetic boards; no network, no browser, no real Keychain):

- ``PatDriver``, the driver interface the placer calls, exactly: ``login(credentials)``,
  ``open_win_slip(race_id)``, ``fill(horse_no, stake_yen)``, ``reach_confirm(total_yen) ->
  ConfirmShown`` (enters the total, reaches the confirm screen, returns what that screen shows:
  ``ConfirmShown(race_id, pool, horse_no, stake_yen, total_yen)``, the race, the pool, the horse
  number, the bet's stake and the 合計金額, in yen; #1146), ``submit() -> str`` (the receipt
  number; ``PatRejected`` when 即PAT refuses the purchase outright, no receipt, no money moved),
  ``cancel()``, ``history() -> list[Purchase]`` (投票内容照会), and ``close()``.
  ``PlaywrightDriver(base_url, *, headless=False)`` is the browser one (headed by default), a
  context manager. ``Purchase(race_id, pool, combination, stake_yen, receipt_no)``.
  pat_fakes.FakeDriver is the fake.
- Times (#1146): C, 即PAT's close, is post - ``placer_close_s`` (60); D, the cutoff, is C -
  ``placer_margin_s`` (20), so T-1:20 by default; both keys of betting.yaml, read by
  ``load_placer_limits()`` as ``PlacerLimits.close_s`` and ``.margin_s``. The click never starts
  after D. The odds page is read from T-1:36, at most once a second, every read recorded; no read
  starts at or after D, and a read whose response ends after D supplies no board (marked late).
- The decision (#1146): the board of the newest stamp among the reads whose response ended by D
  (a read without a stamp supplies none). A ``favourite`` selection is re-picked on each new board
  seen (``select_test_bet``); any other (``flagged``, a played bet's option) keeps its horse. When
  the pick changes and the re-fill fits before D (now + this attempt's pre-fill, open slip to
  confirm screen), the slip is cancelled and filled again for the new horse; when the decision
  board's pick is not the filled horse and there was no time, nothing is submitted: ``cancelled``,
  its reason naming both horses. No board by D: ``cancelled``. Unarmed: polled to D, the decision
  recorded, cancelled: ``paper``.
- The confirm screen (#1146): its race, pool, horse, stake and total must be the bet's, after the
  pre-fill and after every re-fill, else the slip is cancelled: ``refused``, nothing submitted.
- Durable intent (#1146): before the click the day's bet log holds ``prepared`` then
  ``submitting`` for the bet; after it ``placed`` (the history confirms), ``rejected``
  (``PatRejected``: no money moved, no kill switch) or ``unconfirmed`` (anything else after the
  click: the kill switch). A ``submitting`` without its outcome line, and an ``unconfirmed``,
  reserve the stake (counted once toward the cap) and block another submission of that key, in
  any process. ``Placer.run`` first reconciles each open submission with 投票内容照会: exactly
  one unclaimed entry of its race, pool, horse and stake (and its receipt, when one was recorded)
  gives a ``placed`` line; otherwise it stays reserved (a bare ``submitting`` gets an
  ``unconfirmed`` line and the kill switch). Nothing is retried.
- A clock is any object with ``now()`` (aware UTC) and ``sleep(seconds)``; the placer waits only
  through it.
- ``Board(stamp_utc, win_odds)``: a Win odds page as read, its page stamp (None when it has none)
  and {horse_no: odds, None when scratched}. ``jra_win_board(fetcher, race_date, venue, race_no)``
  returns the race's reader: the first read goes through the オッズ menu and the race list to the
  単勝・複勝 page (3 requests, as jra/capture.py navigates), every later read is that page alone
  (1 request); the stamp is the page's clock on the race date.
- Credentials: ``KEYCHAIN_SERVICES`` maps the ``Credentials`` fields ``inet_id``,
  ``subscriber_no``, ``pin``, ``pars`` to ``horsetrack-ipat-inet-id``, ``-subscriber-no``,
  ``-pin``, ``-pars``. ``read_credentials()`` runs ``security find-generic-password -s <service>
  -w`` once per item through ``subprocess.run`` with an argv list and nothing else (no environment
  variable, no .env); a missing item raises ``PatError`` (a RuntimeError) naming its service. A
  ``Credentials``' repr and str show no secret.
- Arming: ``arm_day(day, *, now) -> Path`` writes ``arm_path(day)`` under
  ``$HORSETRACK_DATA_DIR/bets/``, JSON with ``day`` and ``expires_utc`` (the end of that JST day);
  ``is_armed(day, *, now)`` holds only for a well-formed record of that day before it expires.
- ``kill_switch_path(day)`` under ``$HORSETRACK_DATA_DIR/bets/``: written by the placer on a
  submission the history cannot confirm, or touched by the owner; while it exists nothing more is
  submitted that day. Another day's file halts nothing.
- ``PlacerLimits(day_cap_yen, flat_stake_yen, test_stake_yen, max_tests_per_day, ...,
  close_s, margin_s)``; ``load_placer_limits()`` reads betting.yaml (``placer_test_stake_yen:
  100``, ``placer_max_tests_per_day: 6``, the owner's decisions of 2026-12-04; ``placer_close_s:
  60``, ``placer_margin_s: 20``), and the bet log's ``load_limits()`` still reads its two keys.
- ``Selection(race_id, horse_no, reason)``; ``select_test_bet(race_id, board, flag_source)``: the
  runner ``flag_source(race_id)`` names (reason ``flagged``), else the favourite, the lowest Win
  odds on ``board`` (a tie: the lower horse number; reason ``favourite``); None with no price.
- ``Placer(day, *, driver, clock, limits=None)``; ``attempt(selection, *, post_utc, read_board,
  stake_yen, test=True) -> result`` with ``.outcome`` one of ``paper`` (not armed: filled, polled
  to D, cancelled), ``refused`` (a guardrail failed, or the confirm screen is not the bet),
  ``cancelled`` (no board by D, or no time to re-fill the decision's horse, or no click possible
  by D), ``placed`` (submitted and confirmed in the history), ``rejected`` (refused by 即PAT at the
  click), ``unconfirmed`` (submitted, the history does not show it as made: kill switch written,
  nothing retried); ``.horse_no`` is the horse of the slip at the end (the one submitted). It
  pre-fills at once (login on first need, then slip, horse, stake, total, confirm screen), polls
  and decides as above, and clicks by D. Guardrails, checked before the slip and again before the
  click: armed; the stake is the test stake (a test bet) or the flat stake (a played bet); the bet
  log's day total plus the stake within the cap; fewer than the day's max test bets submitted; no
  earlier submission of the same (race, pool, combination, decision); no kill switch.
  ``run(races, *, board_for, flag_source)`` logs in once, reconciles the open submissions, walks
  ``races`` ({race_id: post_utc}) in post order, picks each bet at T-3 on the race's latest board,
  attempts it at the test stake, and stops after the day's max test bets or at the kill switch.
- Every attempt is in the day's hash-chained bet log (``bets/log.py``) with ``source: placer``,
  ``test`` and ``attempt`` (the outcome above, after its ``prepared`` and ``submitting`` lines
  when it was clicked; not ``outcome``, which ``settle_bets`` writes); a submission stakes once
  unless ``rejected``; paper, refused and cancelled attempts stake nothing; only ``placed``
  settles as a bet, and a hand-placed record (no placer keys) counts and settles as before.
- ``timing_path(day)``: ``$HORSETRACK_DATA_DIR/bets/pat-timing/<day>.jsonl``, one JSON line per
  attempt (#1146): ``race_id``, ``horse_no`` (the slip's horse at the end), ``prefill_horse_no``,
  ``test``, ``outcome``, ``reason``, ``receipt_no``, ``post_utc``, ``close_utc`` (C),
  ``cutoff_utc`` (D), ``login_ok_utc``, ``prefill_start_utc``, ``slip_ready_utc`` (the pre-fill's
  confirm screen), ``refills`` ([{``horse_no``, ``start_utc``, ``ready_utc``}], each re-fill),
  ``polls`` ([{``start_utc``, ``end_utc``, ``stamp_utc``, ``late``, and ``error`` for a failed
  one}], every request), ``decision_stamp_utc`` (the decision board's stamp),
  ``decision_seen_utc`` (the response end of the first read that got it), ``decision_age_s`` (D
  less its stamp), ``decision_minutes`` (2 for the post - 2 board, 3, ...), ``submit_utc`` (the
  click), ``receipt_utc`` (receipt shown), ``history_utc`` (history read); null for a step not
  reached. ``timing_latencies(record)`` gives ``stamp_to_seen_s``, ``seen_to_submit_s``,
  ``submit_to_receipt_s``, ``margin_to_close_s`` (C less the receipt) and ``board_age_s``, None
  when a step is missing. ``horsetrack japan bets pat timing --day D`` prints a line per attempt
  with its race_id, outcome and those figures to one decimal.
- ``horsetrack japan bets pat arm|run|check|timing``.
- The credentials appear in no file, log, output or exception, a driver's own error included.
- The browser login (#1156, the owner's patch, tested on the real 即PAT on 2026-12-04): the INET-ID
  page's login control may be a text-less link titled ログイン; the member page's way on a
  text-less link whose title holds ネット投票メニュー or is ログイン; the menu's 通常投票 a control
  whose title holds 出馬表から馬を選択, its history 投票履歴 (text) or a title holding
  投票履歴を確認; the menu may hold a hidden OK button, which is no お知らせ (the menu waits see
  visible elements only). Each ``SELECTORS`` entry's first alternative stays the synthetic site's.
- A login failure (#1156) names the step it stopped at, exactly one of pat_fakes.LOGIN_STAGES
  (``INET-ID field``, ``INET-ID login button``, ``subscriber-number field``, ``PIN field``,
  ``P-ARS field``, ``member login button``, ``menu or notice after login``, ``menu (通常投票)``),
  and the page as it stood: its title, its URL path (never the query string), the name of each
  input (one hidden by its style too; a ``type=hidden`` input is left out since the owner's
  second patch) and the title of each visible link; never an input's value, and never a credential
  value, not even one the page itself echoes (in its title, path, an input's name, a link's text
  or title, a frame's src) or the browser's error carries. The owner reads that message from
  `pat check` (the driver's ``PatError``), from ``Placer.attempt`` and ``Placer.run`` (their
  ``PatError``), and in the refused line's reason; no chained exception holds a credential.
- Every other driver step's failure (#1156, the owner's second patch of 2026-12-04): its
  ``PatError`` ends with the page as it stood (``; page: <shape>``: its URL path, each input's
  ``type:name|ng-model``, the text around its 合計, its visible links), and no credential is
  anywhere, not even one the page echoes after the login (its title, URL path or query, the text
  around 合計, a link's text or title, an input's name, a frame's src) or the browser's error
  carries: not in `pat check`'s output, ``Placer.attempt``'s ``PatError`` or any exception chained
  to it, the bet log's refused line, the timing file or the log records. How the driver masks
  them after the login (credentials kept from the login, or the Keychain read again) is the
  implementation's; only the outcome is pinned. ``pat check --hold N`` is an option (its
  behaviour: test_pat_browser.py).
- The browser seam (#1156): these tests run the shipped ``PlaywrightDriver`` on
  pat_fakes.FakePage instead of Chromium, replacing only ``__enter__`` and ``close`` (they set and
  clear ``self._page``): the driver reaches the browser only through ``self._page``, uses only
  what FakePage models, and reads a page's shape with ``self._page.evaluate(script)`` (no
  argument), which returns {``t``, ``u``, ``i``, ``x``, ``a``, ``f``} as FakePage documents (the
  owner's second patch's ``_page_shape``: ``i`` drops ``type=hidden`` inputs and gives the others
  as ``type:name|ng-model``, ``(hidden)`` added when not shown; ``x`` the text around 合計). The
  CI tests drive the login and ``open_win_slip`` on it, never ``fill``: the slip's checkbox and
  セット steps run in Chromium (test_pat_browser.py). Anything FakePage does not model errors the
  test (pat_fakes.Unsupported).

Every value is invented. HORSETRACK_DATA_DIR points at tmp_path in every test; the Keychain is
FakeKeychain behind ``subprocess.run``.
"""

from __future__ import annotations

import ast
import inspect
import json
import logging
import re
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.bets.log import BetLog, Limits, bet_log_path, load_limits
from horsetrack.countries.japan.bets.settle import OUTCOMES as SETTLE_OUTCOMES
from horsetrack.countries.japan.bets.settle import settle_bets, totals

# isort: split
# The module under test gets a block of its own: while it is missing, it is the import error a
# red run reports.
from horsetrack.countries.japan.bets import pat

# isort: split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # jradb_double, jradb_pages
import jradb_double as dbl  # noqa: E402
import jradb_pages as pages  # noqa: E402
from pat_fakes import (  # noqa: E402
    JST,
    SECRETS,
    SERVICES,
    Account,
    FakeBoards,
    FakeClock,
    FakeDriver,
    FakeKeychain,
    FakePage,
    FakeSite,
    jst,
    names_shown,
    selector_alternatives,
    slow_first,
    stage_problem,
)

UTC = timezone.utc
REPO = Path(__file__).resolve().parents[4]
BETTING = REPO / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
SRC = REPO / "src" / "horsetrack"
DAY = date(2026, 12, 5)  # a Saturday, a development day (asserted below)
YESTERDAY, TOMORROW = DAY - timedelta(days=1), DAY + timedelta(days=1)
TEST_STAKE, MAX_TESTS = 100, 6  # the owner's decisions of 2026-12-04, asserted against betting.yaml
FLAT, CAP = 1_000, 30_000
CLOSE_S, MARGIN_S = 60, 20  # 即PAT's close at T-1:00, the cutoff 20 s before it (#1146)
POLL_FROM_S = 96  # the odds page is read from T-1:36
NO_BOARD = 3_600.0  # a publication lag at which no board of the race is readable before its post
INTENT = ("prepared", "submitting")  # the lines written before the click (#1146)
# The favourite of the board stamped post - k min (#1146's decision tests); 1 on every earlier one.
FAV_BY_K = {1: 3, 2: 4, 3: 6, 4: 2}
MS = timedelta(milliseconds=1)
SECOND = timedelta(seconds=1)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
runner = CliRunner()


# ---------------------------------------------------------------- fixtures and helpers


@pytest.fixture(autouse=True)
def D(tmp_path, monkeypatch) -> Path:
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return data


@pytest.fixture(autouse=True)
def keychain(monkeypatch) -> FakeKeychain:
    """The Keychain holds the four invented secrets; the real `security` is never run."""
    fake = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch):
    """The placer waits through its clock: a real sleep of a second or more fails the test."""
    real = time.sleep

    def sleep(seconds: float) -> None:
        if seconds >= 1:
            raise AssertionError(f"time.sleep({seconds}): the placer must wait on its clock")
        real(seconds)

    monkeypatch.setattr(time, "sleep", sleep)


def post(n: int) -> datetime:
    """Race n at NAK: 10:05 JST, then every 30 minutes."""
    return jst(DAY, 10, 5) + timedelta(minutes=30 * (n - 1))


def rid(n: int, venue: str = "NAK") -> str:
    return f"jra:{DAY.isoformat()}:{venue}:{n:02d}"


def t_minus(n: int, seconds: float) -> datetime:
    return post(n) - timedelta(seconds=seconds)


def close_at(n: int, close_s: int = CLOSE_S) -> datetime:
    """C, 即PAT's close for race n."""
    return post(n) - timedelta(seconds=close_s)


def cutoff(n: int, close_s: int = CLOSE_S, margin_s: int = MARGIN_S) -> datetime:
    """D, the cutoff of race n: C less the margin."""
    return close_at(n, close_s) - timedelta(seconds=margin_s)


def stamp_k(n: int, k: int) -> datetime:
    """The stamp of race n's post - k min board."""
    return post(n) - timedelta(minutes=k)


def moving_odds(post_utc: datetime):
    """Win odds whose favourite is FAV_BY_K's horse of each board, every other horse longer."""

    def odds(stamp: datetime) -> dict[int, float]:
        k = round((post_utc - stamp) / timedelta(minutes=1))
        favourite = FAV_BY_K.get(k, 1)
        return {h: 1.8 if h == favourite else 4.0 + h for h in range(1, 9)}

    return odds


def placer_limits(**changes) -> pat.PlacerLimits:
    """The shipped placer limits, each one ``changes`` names replaced."""
    values = {
        "day_cap_yen": CAP,
        "flat_stake_yen": FLAT,
        "test_stake_yen": TEST_STAKE,
        "max_tests_per_day": MAX_TESTS,
        "close_s": CLOSE_S,
        "margin_s": MARGIN_S,
    }
    values.update(changes)
    return pat.PlacerLimits(**values)


def utc(text: str | None) -> datetime | None:
    if text is None:
        return None
    value = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    assert value.utcoffset() is not None, f"{text!r} has no UTC offset"
    return value.astimezone(UTC)


def close(a: datetime | None, b: datetime | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= MS


def log_of(day: date = DAY) -> BetLog:
    return BetLog(bet_log_path(day), day=day, limits=load_limits())


def placer_records(day: date = DAY) -> list[dict]:
    return [r for r in log_of(day).read() if r.get("source") == "placer"]


def attempts(day: date = DAY) -> list[str]:
    """The ``attempt`` of each of the day's placer lines, in order, intent lines included."""
    return [r["attempt"] for r in placer_records(day)]


def outcome_records(day: date = DAY) -> list[dict]:
    """The day's placer lines without the intent lines (``prepared``, ``submitting``)."""
    return [r for r in placer_records(day) if r["attempt"] not in INTENT]


def logged_outcomes(day: date = DAY) -> list[str]:
    return [r["attempt"] for r in outcome_records(day)]


def bet_key(record: dict) -> tuple:
    return (
        record["race_id"],
        record["pool"],
        record["combination"],
        record["stake_yen"],
        record.get("decision"),
        record.get("test"),
    )


def timing_records(day: date = DAY) -> list[dict]:
    path = pat.timing_path(day)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def arm(day: date = DAY) -> Path:
    return pat.arm_day(day, now=jst(day, 7, 0))


def touch_kill_switch(day: date = DAY) -> Path:
    path = pat.kill_switch_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def make(
    clock: FakeClock, limits=None, *, posts: dict | None = None, **driver_kw
) -> tuple[pat.Placer, FakeDriver]:
    """A placer over a fake driver whose purchase list shows each race's 締切時刻 as C (#1158),
    post - ``close_s``: the post from ``posts`` ({race_id: post_utc}), else ``post(n)`` of its
    race number. A test passing ``close_shown`` shows its own."""
    close_s = CLOSE_S if limits is None else limits.close_s
    schedule = dict(posts or {})

    def close_shown(race_id: str) -> datetime:
        at = schedule.get(race_id) or post(int(race_id[-2:]))
        return at - timedelta(seconds=close_s)

    driver_kw.setdefault("close_shown", close_shown)
    driver = FakeDriver(clock, **driver_kw)
    return pat.Placer(DAY, driver=driver, clock=clock, limits=limits), driver


def attempt_race(
    placer,
    clock: FakeClock,
    n: int,
    horse: int = 5,
    *,
    lag: float = 45.0,
    stake: int = TEST_STAKE,
    test: bool = True,
    reason: str = "favourite",
    **boards_kw,
):
    """Attempt race n's Win bet on ``horse`` from its T-3, against a fresh public odds page."""
    if clock.t < t_minus(n, 180):
        clock.goto(t_minus(n, 180))
    boards = FakeBoards(clock, post(n), lag_s=lag, **boards_kw)
    result = placer.attempt(
        pat.Selection(race_id=rid(n), horse_no=horse, reason=reason),
        post_utc=post(n),
        read_board=boards,
        stake_yen=stake,
        test=test,
    )
    return result, boards


def at_rest(driver: FakeDriver) -> bool:
    """No slip is left open, let alone on the confirm screen."""
    return driver.state in ("out", "menu")


def seed_manual(total: int, day: date = DAY) -> None:
    """Hand-placed bets of ``total`` yen on other races, through the bet log itself."""
    log, n = log_of(day), 0
    while total > 0:
        stake = min(total, FLAT)
        n += 1
        log.record(
            {
                "race_id": f"jra:{day.isoformat()}:HSN:{(n - 1) % 12 + 1:02d}",
                "pool": "PLACE",
                "combination": str(n % 9 + 1),
                "stake_yen": stake,
                "placed_utc": f"{day.isoformat()}T00:30:00+00:00",
            }
        )
        total -= stake


def cli(*args: str, input: str | None = None) -> tuple[int, str]:
    """`horsetrack japan bets ...`: the exit code and the plain output. A crash is not an exit."""
    result = runner.invoke(app, ["japan", "bets", *args], input=input)
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result.exit_code, _ANSI.sub("", result.output)


def shows(text: str, figure: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(figure)}(?!\d)", text) is not None


# ---------------------------------------------------------------- config and credentials


def test_the_shipped_config_holds_the_owners_placer_limits():
    raw = yaml.safe_load(BETTING.read_text(encoding="utf-8"))
    assert raw["placer_test_stake_yen"] == TEST_STAKE
    assert raw["placer_max_tests_per_day"] == MAX_TESTS
    assert (raw["placer_close_s"], raw["placer_margin_s"]) == (CLOSE_S, MARGIN_S)  # #1146
    assert (raw["day_cap_yen"], raw["flat_stake_yen"]) == (None, None)  # owner, 2026-12-11
    assert (raw["min_stake_yen"], raw["max_stake_yen"]) == (100, 10_000)
    limits = pat.load_placer_limits()
    assert (
        limits.day_cap_yen,
        limits.flat_stake_yen,
        limits.min_stake_yen,
        limits.max_stake_yen,
        limits.test_stake_yen,
        limits.max_tests_per_day,
        limits.close_s,
        limits.margin_s,
    ) == (None, None, 100, 10_000, TEST_STAKE, MAX_TESTS, CLOSE_S, MARGIN_S)
    # the manual bet log reads the same file and gets the uncapped scaling limits
    assert load_limits() == Limits(
        day_cap_yen=None, flat_stake_yen=None, min_stake_yen=100, max_stake_yen=10_000
    )


CREDENTIAL_VARS = (
    "HORSETRACK_IPAT_INET_ID",
    "HORSETRACK_IPAT_SUBSCRIBER_NO",
    "HORSETRACK_IPAT_PIN",
    "HORSETRACK_IPAT_PARS",
    "IPAT_INET_ID",
    "IPAT_SUBSCRIBER_NO",
    "IPAT_PIN",
    "IPAT_PARS",
    "INET_ID",
)


def test_credentials_are_read_from_the_keychain_and_nowhere_else(keychain, monkeypatch, tmp_path):
    assert pat.KEYCHAIN_SERVICES == SERVICES
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".env").write_text(
        "".join(f"{name}=env{i}Leak\n" for i, name in enumerate(CREDENTIAL_VARS)), encoding="utf-8"
    )
    monkeypatch.setattr(env, "repo_root", lambda: root)
    for i, name in enumerate(CREDENTIAL_VARS):
        monkeypatch.setenv(name, f"env{i}Leak")

    creds = pat.read_credentials()

    got = (creds.inet_id, creds.subscriber_no, creds.pin, creds.pars)
    assert got == (SECRETS["inet_id"], SECRETS["subscriber_no"], SECRETS["pin"], SECRETS["pars"])
    # one `security find-generic-password -s <service> -w` per item, as an argv list
    assert all(Path(argv[0]).name == "security" for argv in keychain.calls)
    asked = sorted(argv[1:] for argv in keychain.calls)
    assert asked == sorted(["find-generic-password", "-s", s, "-w"] for s in SERVICES.values())
    for text in (repr(creds), str(creds), f"{creds}"):
        for secret in SECRETS.values():
            assert secret not in text


def test_a_missing_keychain_item_names_its_service_and_no_secret(keychain):
    del keychain.items[SERVICES["pars"]]
    with pytest.raises(pat.PatError) as info:
        pat.read_credentials()
    assert isinstance(info.value, RuntimeError)
    assert SERVICES["pars"] in str(info.value)
    shown = "".join(traceback.format_exception(info.value))
    for secret in SECRETS.values():
        assert secret not in shown


# ---------------------------------------------------------------- arming


def test_the_arming_record_names_its_day_and_expires_at_its_jst_midnight(D):
    path = pat.arm_day(DAY, now=jst(DAY, 7, 0))
    assert path == pat.arm_path(DAY)
    assert path.is_relative_to(D / "bets")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["day"] == DAY.isoformat()
    assert utc(record["expires_utc"]) == datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
    assert pat.arm_path(YESTERDAY) != path
    assert not pat.arm_path(YESTERDAY).exists() and not pat.arm_path(TOMORROW).exists()


@pytest.mark.parametrize(
    ("armed", "now", "expected"),
    [
        ([DAY], jst(DAY, 7, 0, 1), True),
        ([DAY], jst(DAY, 15, 30), True),
        ([DAY], jst(DAY, 23, 59, 59), True),
        ([DAY], jst(TOMORROW, 0, 0), False),  # expired at the end of its JST day
        ([DAY], jst(TOMORROW, 10, 0), False),
        ([YESTERDAY], jst(DAY, 9, 30), False),
        ([TOMORROW], jst(DAY, 9, 30), False),
        ([YESTERDAY, TOMORROW], jst(DAY, 9, 30), False),
        ([], jst(DAY, 9, 30), False),
    ],
)
def test_arming_holds_for_its_own_jst_day_only(armed, now, expected):
    for day in armed:
        arm(day)
    assert pat.is_armed(DAY, now=now) is expected


@pytest.mark.parametrize("content", ["yesterdays", "empty", "not_json", "no_day"])
def test_a_file_at_the_arming_path_that_is_not_todays_record_does_not_arm(content):
    path = pat.arm_path(DAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    if content == "yesterdays":
        path.write_bytes(arm(YESTERDAY).read_bytes())
    elif content == "empty":
        path.touch()
    elif content == "not_json":
        path.write_text("armed\n", encoding="utf-8")
    else:
        path.write_text(json.dumps({"expires_utc": "2026-12-05T15:00:00+00:00"}), encoding="utf-8")
    assert not pat.is_armed(DAY, now=jst(DAY, 9, 30))


# ---------------------------------------------------------------- paper mode


@pytest.mark.parametrize("arming", ["none", "yesterday", "tomorrow", "yesterdays_at_todays_path"])
def test_an_unarmed_day_fills_the_slip_cancels_it_and_logs_a_paper_attempt(arming):
    if arming == "yesterday":
        arm(YESTERDAY)
    elif arming == "tomorrow":
        arm(TOMORROW)
    elif arming == "yesterdays_at_todays_path":
        pat.arm_path(DAY).parent.mkdir(parents=True, exist_ok=True)
        pat.arm_path(DAY).write_bytes(arm(YESTERDAY).read_bytes())
    clock = FakeClock(t_minus(3, 180))
    placer, driver = make(clock)

    # 5 is every board's favourite; the post - 2 board is readable at T-1:24, before the cutoff
    result, boards = attempt_race(placer, clock, 3, horse=5, lag=36.0)

    assert result.outcome == "paper"
    assert driver.submitted == []
    assert driver.confirmed == [
        {"race_id": rid(3), "horse_no": 5, "stake_yen": TEST_STAKE, "total_yen": TEST_STAKE}
    ]
    assert len(driver.cancelled) == 1 and at_rest(driver)
    [record] = outcome_records()
    assert (record["race_id"], record["pool"], record["combination"], record["stake_yen"]) == (
        rid(3),
        "WIN",
        "5",
        TEST_STAKE,
    )
    assert (record["attempt"], record["test"]) == ("paper", True)
    assert "submitting" not in attempts()
    assert log_of().staked_yen() == 0
    [timing] = timing_records()
    assert (timing["race_id"], timing["outcome"], timing["submit_utc"]) == (rid(3), "paper", None)
    # paper polls to the cutoff and records the decision as an armed day would (#1146)
    assert max(boards.times) < cutoff(3)
    assert close(utc(timing["decision_stamp_utc"]), stamp_k(3, 2))
    assert timing["decision_minutes"] == 2


# ---------------------------------------------------------------- the decision by the cutoff


@pytest.mark.parametrize(
    ("lag", "last_stamp_min", "close_s", "margin_s", "k"),
    [
        # (publication lag, the page's last board, C and the margin) -> the post - k board decides
        pytest.param(20.0, None, 60, 20, 2, id="post2-readable-before-the-first-read"),
        pytest.param(30.0, None, 60, 20, 2, id="post2-readable-at-T-1:30"),
        pytest.param(36.0, None, 60, 20, 2, id="post2-readable-4s-before-the-cutoff"),
        pytest.param(41.0, None, 60, 20, 3, id="post2-readable-1s-after-the-cutoff"),
        pytest.param(45.0, None, 60, 20, 3, id="post2-readable-at-T-1:15"),
        pytest.param(79.0, None, 60, 20, 3, id="the-median-lag"),
        pytest.param(100.0, None, 60, 20, 4, id="post3-readable-at-the-cutoff-itself"),
        pytest.param(110.0, None, 60, 20, 4, id="post3-readable-at-T-1:10"),
        pytest.param(30.0, 3, 60, 20, 3, id="the-page-stops-at-post3"),
        pytest.param(36.0, None, 60, 30, 3, id="a-30s-margin"),
        pytest.param(36.0, None, 70, 20, 3, id="a-70s-close"),
        pytest.param(45.0, None, 50, 20, 2, id="a-50s-close"),
    ],
)
def test_the_decision_is_the_newest_board_seen_by_the_cutoff(
    lag, last_stamp_min, close_s, margin_s, k
):
    arm()
    clock = FakeClock(t_minus(2, 180))
    shipped = (close_s, margin_s) == (CLOSE_S, MARGIN_S)  # then betting.yaml's own values
    placer, driver = make(
        clock, None if shipped else placer_limits(close_s=close_s, margin_s=margin_s)
    )
    last = None if last_stamp_min is None else stamp_k(2, last_stamp_min)

    # pre-filled on horse 1; each board's favourite is FAV_BY_K's
    result, boards = attempt_race(
        placer, clock, 2, horse=1, lag=lag, last_stamp=last, odds=moving_odds(post(2))
    )

    cut, stamp, horse = cutoff(2, close_s, margin_s), stamp_k(2, k), FAV_BY_K[k]
    assert boards.reads, "the race's odds page was never read"
    assert min(boards.times) >= t_minus(2, POLL_FROM_S) - MS, "a read before T-1:36"
    assert max(boards.times) < cut, "a read started at or after the cutoff"
    assert result.outcome == "placed"
    [submit] = [c for c in driver.calls if c.name == "submit"]
    assert submit.start <= cut, "the click after the cutoff"
    assert driver.submitted == [
        {"race_id": rid(2), "horse_no": horse, "stake_yen": TEST_STAKE, "total_yen": TEST_STAKE}
    ]
    assert result.horse_no == horse
    [line] = outcome_records()
    assert (line["attempt"], line["combination"]) == ("placed", str(horse))
    assert log_of().staked_yen() == TEST_STAKE
    [timing] = timing_records()
    assert close(utc(timing["close_utc"]), close_at(2, close_s))
    assert close(utc(timing["cutoff_utc"]), cut)
    assert close(utc(timing["decision_stamp_utc"]), stamp)
    assert timing["decision_minutes"] == k
    assert timing["decision_age_s"] == pytest.approx((cut - stamp).total_seconds(), abs=1e-3)
    _, seen = boards.first_read(stamp)
    assert close(utc(timing["decision_seen_utc"]), seen)
    assert (timing["prefill_horse_no"], timing["horse_no"]) == (1, horse)


@pytest.mark.parametrize("how", ["published", "responded"])
def test_a_board_arriving_one_second_after_the_cutoff_is_not_used(how):
    arm()
    clock = FakeClock(t_minus(3, 180))
    placer, driver = make(clock)
    cut, post2, post3 = cutoff(3), stamp_k(3, 2), stamp_k(3, 3)
    if how == "published":  # the post - 2 board is first readable at D + 1 s
        kw = {"lag": (cut + SECOND - post2).total_seconds()}
    else:  # readable from T-1:30, but the response that brings it ends at D + 1 s
        kw = {"lag": 30.0, "read_s": slow_first(post2, cut + SECOND)}

    result, boards = attempt_race(placer, clock, 3, horse=1, odds=moving_odds(post(3)), **kw)

    assert max(boards.times) < cut
    assert all(c.start <= cut for c in driver.calls if c.name == "submit")
    assert FAV_BY_K[2] not in [b["horse_no"] for b in driver.submitted]
    [timing] = timing_records()
    assert utc(timing["decision_stamp_utc"]) != post2
    if how == "published":
        assert post2 not in [stamp for _, stamp in boards.reads]
        assert result.outcome == "placed"
        assert [b["horse_no"] for b in driver.submitted] == [FAV_BY_K[3]]
        assert close(utc(timing["decision_stamp_utc"]), post3)
        return
    assert post2 in [stamp for _, stamp in boards.reads], "the late board was never asked for"
    late = [p for p in timing["polls"] if utc(p["stamp_utc"]) == post2]
    assert late and all(p["late"] is True for p in late)
    assert close(utc(late[0]["end_utc"]), cut + SECOND)
    assert all(p["late"] is False for p in timing["polls"] if utc(p["end_utc"]) <= cut)
    # it got control back after the cutoff: nothing can be clicked
    assert result.outcome == "cancelled"
    assert driver.submitted == [] and at_rest(driver)
    assert logged_outcomes() == ["cancelled"] and "submitting" not in attempts()
    assert log_of().staked_yen() == 0


@pytest.mark.parametrize(
    ("case", "horse", "reason", "lag", "hung_until_s", "outcome", "filled", "submitted"),
    [
        # hung_until_s: the response that first brings the post - 2 board ends so many seconds
        # before the cutoff (None: at once)
        ("refilled_on_post3", 1, "favourite", 45.0, None, "placed", [1, 6], [6]),
        ("refilled_on_post3_then_post2", 1, "favourite", 30.0, None, "placed", [1, 6, 4], [4]),
        ("already_the_favourite", 6, "favourite", 45.0, None, "placed", [6], [6]),
        ("a_flagged_runner_is_kept", 2, "flagged", 30.0, None, "placed", [2], [2]),
        ("out_of_time", 1, "favourite", 30.0, 0.5, "cancelled", [1, 6], []),
        ("refill_ending_after_the_cutoff", 1, "favourite", 30.0, 1.4, "cancelled", None, []),
    ],
)
def test_a_prefilled_horse_no_longer_the_favourite_is_refilled_or_skipped_when_out_of_time(
    case, horse, reason, lag, hung_until_s, outcome, filled, submitted
):
    arm()
    clock = FakeClock(t_minus(4, 180))
    placer, driver = make(clock)
    cut = cutoff(4)
    kw = {}
    if hung_until_s is not None:
        kw["read_s"] = slow_first(stamp_k(4, 2), cut - timedelta(seconds=hung_until_s))

    result, boards = attempt_race(
        placer, clock, 4, horse=horse, reason=reason, lag=lag, odds=moving_odds(post(4)), **kw
    )

    assert result.outcome == outcome
    assert [b["horse_no"] for b in driver.submitted] == submitted
    assert all(c.start <= cut for c in driver.calls if c.name == "submit")
    assert at_rest(driver)
    if filled is not None:
        assert [c["horse_no"] for c in driver.confirmed] == filled
    [timing] = timing_records()
    if outcome == "placed":
        assert result.horse_no == submitted[0]
        assert (timing["prefill_horse_no"], timing["horse_no"]) == (horse, submitted[0])
        confirms = [c for c in driver.calls if c.name == "reach_confirm"]
        refills = timing["refills"]
        assert [r["horse_no"] for r in refills] == filled[1:]
        for refill, confirm in zip(refills, confirms[1:], strict=True):
            assert close(utc(refill["ready_utc"]), confirm.end)
            assert utc(refill["ready_utc"]) <= cut
        assert logged_outcomes() == ["placed"]
        assert outcome_records()[0]["combination"] == str(submitted[0])
        return
    assert logged_outcomes() == ["cancelled"] and "submitting" not in attempts()
    assert log_of().staked_yen() == 0
    if case == "out_of_time":  # the post - 2 board (its favourite 4) came in with 0.5 s left
        assert close(utc(timing["decision_stamp_utc"]), stamp_k(4, 2))
        assert shows(result.reason, "6") and shows(result.reason, "4"), result.reason


@pytest.mark.parametrize("why", ["no_stamp", "every_read_fails"])
def test_no_board_seen_by_the_cutoff_cancels(why):
    arm()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock)
    kw = {"lag": NO_BOARD} if why == "no_stamp" else {"fails": lambda at: True}

    result, boards = attempt_race(placer, clock, 1, **kw)

    assert result.outcome == "cancelled"
    assert driver.submitted == [] and at_rest(driver)
    assert boards.reads and max(boards.times) < cutoff(1)
    [timing] = timing_records()
    assert len(timing["polls"]) == len(boards.reads)
    assert all(p["stamp_utc"] is None for p in timing["polls"])
    if why == "every_read_fails":
        assert all(p.get("error") for p in timing["polls"])
    for name in (
        "decision_stamp_utc",
        "decision_seen_utc",
        "decision_age_s",
        "decision_minutes",
        "submit_utc",
        "receipt_utc",
        "history_utc",
    ):
        assert timing[name] is None, name
    assert logged_outcomes() == ["cancelled"] and "submitting" not in attempts()


@pytest.mark.parametrize("read_s", [0.0, 0.4, 0.95])
@pytest.mark.parametrize(("lag", "k"), [(30.0, 2), (58.0, 3), (80.0, 3)])
def test_the_poller_never_sends_more_than_one_request_a_second(read_s, lag, k):
    arm()
    clock = FakeClock(t_minus(4, 180))
    placer, driver = make(clock)

    result, boards = attempt_race(placer, clock, 4, lag=lag, read_s=read_s)

    times = boards.times
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:], strict=False)]
    assert len(times) >= 2
    assert min(gaps) >= 0.999, f"two requests {min(gaps):.3f} s apart"
    assert result.outcome == "placed"
    cut = cutoff(4)
    assert max(times) < cut
    # it read on until close to the cutoff, for the latest board a bettor can still act on
    assert max(times) >= cut - timedelta(seconds=4 + read_s)
    [timing] = timing_records()
    assert timing["decision_minutes"] == k


# ---------------------------------------------------------------- guardrails


@pytest.mark.parametrize(
    ("test", "stake", "outcome"),
    [
        (True, TEST_STAKE, "placed"),
        (True, 200, "refused"),
        (True, 500, "refused"),
        (True, FLAT, "refused"),  # the flat stake is not a test bet's stake
        (False, TEST_STAKE, "refused"),  # nor the test stake a played bet's
    ],
)
def test_a_stake_other_than_the_test_or_flat_stake_is_refused(test, stake, outcome):
    arm()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock, placer_limits())

    result, _ = attempt_race(placer, clock, 1, stake=stake, test=test)

    assert result.outcome == outcome
    [record] = outcome_records()
    assert (record["attempt"], record["stake_yen"], record.get("test", False)) == (
        outcome,
        stake,
        test,
    )
    if outcome == "refused":
        assert driver.submitted == [] and at_rest(driver)
        assert log_of().staked_yen() == 0
    else:
        assert len(driver.submitted) == 1
        assert log_of().staked_yen() == stake


@pytest.mark.parametrize("shown", [10_000, FLAT, 0])
def test_a_confirm_screen_showing_another_total_is_refused_and_cancelled(shown):
    arm()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock, confirm_total=shown)

    result, _ = attempt_race(placer, clock, 1)

    assert result.outcome == "refused"
    assert driver.submitted == [] and at_rest(driver)
    assert logged_outcomes() == ["refused"] and "submitting" not in attempts()
    assert log_of().staked_yen() == 0


@pytest.mark.parametrize(
    ("shown", "screen"),
    [
        # what the n-th confirm screen of the attempt shows otherwise (0: the pre-fill's)
        pytest.param({"horse_no": 8}, 0, id="another-horse"),
        pytest.param({"horse_no": 15}, 0, id="a-two-digit-horse"),
        pytest.param({"stake_yen": FLAT}, 0, id="another-stake"),
        pytest.param({"race_id": rid(2)}, 0, id="another-race"),
        pytest.param({"race_id": rid(1, "HSN")}, 0, id="another-venue"),
        pytest.param({"pool": "PLACE"}, 0, id="another-pool"),
        pytest.param({"horse_no": 8}, 1, id="another-horse-after-the-refill"),
    ],
)
def test_a_confirm_screen_that_does_not_show_the_bet_cancels(shown, screen):
    arm()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock, confirm_shows={screen: shown})
    # screen 1: pre-filled on 1, re-filled on post - 3's favourite 6 at T-1:36
    horse = 5 if screen == 0 else 1
    odds = {} if screen == 0 else {"odds": moving_odds(post(1))}

    result, _ = attempt_race(placer, clock, 1, horse=horse, **odds)

    assert result.outcome == "refused"
    assert driver.submitted == [] and at_rest(driver)
    assert len(driver.confirmed) == screen + 1
    assert logged_outcomes() == ["refused"] and "submitting" not in attempts()
    assert log_of().staked_yen() == 0
    if "horse_no" in shown:  # the reason names the horse shown and the one meant
        meant = 5 if screen == 0 else FAV_BY_K[3]
        assert shows(result.reason, str(shown["horse_no"])), result.reason
        assert shows(result.reason, str(meant)), result.reason


# ---------------------------------------------------------------- the 締切時刻 shown (#1158)
#
# ``ConfirmShown.close_utc``: the 締切時刻 the purchase list shows for the slip's race (the page's
# JST HH:MM on the race day) as an aware datetime, None when it was not read. The placer compares
# it with C, post - ``placer_close_s``: further apart than ``pat.CLOSE_TOLERANCE`` (a timedelta),
# or not read, and the bet is refused, armed or paper, on every confirm screen of the attempt: the
# slip cancelled, nothing submitted, one bet-log line ``refused`` whose reason names 締切時刻 and
# both times. Within the tolerance the attempt is #1146's.


def names_time(text: str | None, at: datetime) -> bool:
    """Whether ``text`` names the instant ``at`` to the minute: its JST wall clock or its UTC
    time, HH:MM."""
    return any(at.astimezone(tz).strftime("%H:%M") in (text or "") for tz in (JST, UTC))


def assert_refused_for_the_close(result, driver: FakeDriver, n: int) -> None:
    """Race n's attempt refused over its 締切時刻: no click, the slip cancelled, one bet-log line
    ``refused`` (no intent written) naming 締切時刻, nothing staked, no kill switch."""
    assert result.outcome == "refused", (result.outcome, result.reason)
    assert "締切時刻" in (result.reason or ""), result.reason
    assert driver.submitted == [] and "submit" not in driver.names()
    assert driver.cancelled and at_rest(driver)
    [line] = placer_records()
    assert (line["race_id"], line["attempt"]) == (rid(n), "refused")
    assert "締切時刻" in line.get("note", ""), line
    assert log_of().staked_yen() == 0
    [timing] = timing_records()
    assert (timing["race_id"], timing["outcome"], timing["submit_utc"]) == (rid(n), "refused", None)
    assert "締切時刻" in (timing["reason"] or "")
    assert not pat.kill_switch_path(DAY).exists()


@pytest.mark.parametrize("armed", [True, False], ids=["armed", "unarmed"])
@pytest.mark.parametrize(
    ("n", "close_s", "shift_s", "past_tolerance"),
    [
        # the 締切時刻 shown: C + shift_s, or C -/+ (CLOSE_TOLERANCE + 1 s) for past_tolerance -/+1
        pytest.param(1, 60, -60, 0, id="1-min-earlier"),  # 即PAT closing 2 minutes before the post
        pytest.param(4, 60, 60, 0, id="1-min-later"),
        pytest.param(7, 60, -120, 0, id="2-min-earlier"),
        pytest.param(9, 60, 300, 0, id="5-min-later"),
        pytest.param(11, 60, -3600, 0, id="1-hour-earlier"),
        pytest.param(2, 60, 86_400, 0, id="the-next-day-at-the-same-clock"),
        pytest.param(6, 120, 60, 0, id="the-1-min-close-under-a-120s-placer-close"),
        pytest.param(3, 60, 0, -1, id="just-past-the-tolerance-earlier"),
        pytest.param(5, 60, 0, 1, id="just-past-the-tolerance-later"),
    ],
)
def test_a_close_time_that_disagrees_with_c_refuses_the_bet_and_submits_nothing(
    n, close_s, shift_s, past_tolerance, armed
):
    if armed:
        arm()
    if past_tolerance:
        shift = past_tolerance * (pat.CLOSE_TOLERANCE + SECOND)
    else:
        shift = timedelta(seconds=shift_s)
    c = close_at(n, close_s)
    shown = c + shift
    clock = FakeClock(t_minus(n, 180))
    limits = None if close_s == CLOSE_S else placer_limits(close_s=close_s)
    placer, driver = make(clock, limits, close_shown=lambda race_id: shown)

    # without the 締切時刻 this is a clean attempt: 5 every board's favourite, post - 2 seen by D
    result, _ = attempt_race(placer, clock, n, horse=5, lag=36.0)

    assert_refused_for_the_close(result, driver, n)
    if not past_tolerance and abs(shift) < timedelta(days=1):  # whole minutes apart on one day
        assert names_time(result.reason, shown), result.reason
        assert names_time(result.reason, c), result.reason


@pytest.mark.parametrize(
    ("n", "armed"),
    [
        pytest.param(1, True, id="armed"),
        pytest.param(5, False, id="unarmed"),
        pytest.param(10, True, id="armed-another-race"),
    ],
)
def test_a_close_time_not_read_is_refused_never_taken_for_a_match(n, armed):
    if armed:
        arm()
    clock = FakeClock(t_minus(n, 180))
    placer, driver = make(clock, close_shown=lambda race_id: None)

    result, _ = attempt_race(placer, clock, n, horse=5, lag=36.0)

    assert_refused_for_the_close(result, driver, n)


@pytest.mark.parametrize(
    ("shown_s", "armed"),
    [
        # what the re-fill's purchase list shows, as seconds after C (None: not read)
        pytest.param(-60, True, id="1-min-earlier-armed"),
        pytest.param(None, True, id="not-read-armed"),
        pytest.param(None, False, id="not-read-unarmed"),
    ],
)
def test_the_close_time_is_checked_again_on_the_refilled_slip(shown_s, armed):
    if armed:
        arm()
    n = 8
    clock = FakeClock(t_minus(n, 180))
    shown = None if shown_s is None else close_at(n) + timedelta(seconds=shown_s)
    # screen 0, the pre-fill on 1, shows C; screen 1, the re-fill on post - 3's favourite 6
    placer, driver = make(clock, confirm_shows={1: {"close_utc": shown}})

    result, _ = attempt_race(placer, clock, n, horse=1, odds=moving_odds(post(n)))

    assert len(driver.confirmed) == 2, driver.confirmed
    assert driver.confirmed[1]["horse_no"] == FAV_BY_K[3]
    assert_refused_for_the_close(result, driver, n)


@pytest.mark.parametrize(
    ("n", "close_s", "tolerances", "armed"),
    [
        # the 締切時刻 shown = C + tolerances x CLOSE_TOLERANCE
        pytest.param(2, 60, 0, True, id="equal-armed"),
        pytest.param(3, 60, 0, False, id="equal-unarmed"),
        pytest.param(6, 60, -1, True, id="the-tolerance-earlier-armed"),
        pytest.param(8, 60, 1, False, id="the-tolerance-later-unarmed"),
        pytest.param(12, 60, 1, True, id="the-tolerance-later-armed"),
        pytest.param(10, 120, 0, False, id="equal-under-a-120s-placer-close"),
    ],
)
def test_a_close_time_matching_c_changes_nothing_in_the_attempt(n, close_s, tolerances, armed):
    if armed:
        arm()
    c = close_at(n, close_s)
    shown = c + tolerances * pat.CLOSE_TOLERANCE
    clock = FakeClock(t_minus(n, 180))
    limits = None if close_s == CLOSE_S else placer_limits(close_s=close_s)
    placer, driver = make(clock, limits, close_shown=lambda race_id: shown)

    result, _ = attempt_race(placer, clock, n, horse=5, lag=36.0)

    assert "締切時刻" not in (result.reason or ""), result.reason
    assert not pat.kill_switch_path(DAY).exists()
    [timing] = timing_records()
    if tolerances == 0:  # C and D as #1146 sets them
        assert close(utc(timing["close_utc"]), c)
        assert close(utc(timing["cutoff_utc"]), c - timedelta(seconds=MARGIN_S))
    bet = {"race_id": rid(n), "horse_no": 5, "stake_yen": TEST_STAKE, "total_yen": TEST_STAKE}
    if armed:  # placed on the post - 2 board, as without a 締切時刻
        assert (result.outcome, result.horse_no, result.reason) == ("placed", 5, None)
        assert driver.submitted == [bet]
        assert attempts() == ["prepared", "submitting", "placed"]
        assert log_of().staked_yen() == TEST_STAKE
        assert timing["decision_minutes"] == 2
    else:  # paper: filled, polled to D, cancelled
        assert result.outcome == "paper", (result.outcome, result.reason)
        assert driver.submitted == [] and "submit" not in driver.names()
        assert driver.confirmed == [bet]
        assert len(driver.cancelled) == 1 and at_rest(driver)
        assert attempts() == ["paper"]
        assert log_of().staked_yen() == 0


@pytest.mark.parametrize(
    ("seeded", "outcomes"),
    [
        (29_900, ["placed", "refused"]),  # the first takes the day to the cap exactly
        (30_000, ["refused", "refused"]),
        (29_800, ["placed", "placed"]),
        (25_000, ["placed", "placed"]),
    ],
)
def test_the_day_cap_counts_every_bet_in_the_log(seeded, outcomes):
    seed_manual(seeded)
    arm()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock, placer_limits())

    got = [attempt_race(placer, clock, n, horse=n)[0].outcome for n in (1, 2)]

    assert got == outcomes
    placed = outcomes.count("placed")
    assert len(driver.submitted) == placed and at_rest(driver)
    assert log_of().staked_yen() == seeded + TEST_STAKE * placed
    assert log_of().staked_yen() <= CAP


@pytest.mark.parametrize("max_tests", [MAX_TESTS, 2])
def test_the_test_bet_past_the_days_maximum_is_refused(max_tests):
    limits = None if max_tests == MAX_TESTS else placer_limits(max_tests_per_day=2)
    account = Account()
    clock = FakeClock(t_minus(1, 180))
    first, first_driver = make(clock, limits, account=account)
    second, second_driver = make(clock, limits, account=account)  # a second run the same day

    outcomes = [attempt_race(first, clock, 1)[0].outcome, attempt_race(first, clock, 2)[0].outcome]
    arm()  # paper attempts before arming are not test bets
    outcomes.append(attempt_race(first, clock, 3, lag=NO_BOARD)[0].outcome)  # cancelled: not one
    races = list(range(4, 4 + max_tests + 1))
    half = len(races) // 2
    for n in races[:half]:
        outcomes.append(attempt_race(first, clock, n)[0].outcome)
    for n in races[half:]:
        outcomes.append(attempt_race(second, clock, n)[0].outcome)

    assert outcomes == ["paper", "paper", "cancelled"] + ["placed"] * max_tests + ["refused"]
    assert len(first_driver.submitted) + len(second_driver.submitted) == max_tests
    assert rid(races[-1]) not in [b["race_id"] for b in second_driver.submitted]
    assert at_rest(second_driver)
    assert logged_outcomes() == outcomes


def test_a_second_submission_with_the_same_key_is_refused():
    account = Account()
    paper_clock = FakeClock(t_minus(1, 180))
    paper, _ = make(paper_clock, account=account)
    assert attempt_race(paper, paper_clock, 1, horse=5)[0].outcome == "paper"
    arm()

    runs = []
    # three processes, each from race 1's T-3; 5 is every board's favourite, 6 a flagged runner
    for horse, reason in ((5, "favourite"), (5, "favourite"), (6, "flagged")):
        clock = FakeClock(t_minus(1, 180))
        placer, driver = make(clock, account=account)
        runs.append((attempt_race(placer, clock, 1, horse=horse, reason=reason)[0].outcome, driver))

    assert [outcome for outcome, _ in runs] == ["placed", "refused", "placed"]
    assert len(runs[0][1].submitted) == 1
    assert runs[1][1].submitted == [] and at_rest(runs[1][1])
    assert [b["horse_no"] for b in runs[2][1].submitted] == [6]  # another combination
    assert logged_outcomes() == ["paper", "placed", "refused", "placed"]
    assert log_of().staked_yen() == 2 * TEST_STAKE


# ---------------------------------------------------------------- the kill switch


@pytest.mark.parametrize(
    "failure",
    [
        "true",
        "missing",
        "other_horse",
        "other_stake",
        "other_race",
        "raises",
        "submit_raises",
        "submit_raises_pat_error",  # the browser driver's error after the click is not a rejection
    ],
)
def test_a_submission_the_history_does_not_confirm_trips_the_kill_switch(failure):
    arm()
    account = Account()
    clock = FakeClock(t_minus(1, 180))
    kw = {
        "submit_raises": {"submit_raises": True},
        "submit_raises_pat_error": {
            "submit_error": lambda: pat.PatError("即PAT submit failed: TimeoutError: no receipt")
        },
    }.get(failure, {"history_mode": failure})
    placer, driver = make(clock, account=account, **kw)

    result, _ = attempt_race(placer, clock, 1, horse=5)
    later, _ = attempt_race(placer, clock, 2, horse=5)
    fresh, fresh_driver = make(clock, account=account)  # a new run the same day
    again, _ = attempt_race(fresh, clock, 3, horse=5)

    if failure == "true":
        assert [result.outcome, later.outcome, again.outcome] == ["placed"] * 3
        assert not pat.kill_switch_path(DAY).exists()
        return
    assert result.outcome == "unconfirmed"
    assert pat.kill_switch_path(DAY).exists()
    assert pat.kill_switch_path(DAY).is_relative_to(paths.data_dir() / "bets")
    assert len(driver.submitted) == 1, "a submission was retried"
    assert (later.outcome, again.outcome) == ("refused", "refused")
    assert fresh_driver.submitted == []
    assert at_rest(driver) and at_rest(fresh_driver)
    assert logged_outcomes() == ["unconfirmed", "refused", "refused"]
    assert log_of().staked_yen() == TEST_STAKE  # money may have moved: it counts toward the cap


# ---------------------------------------------------------------- durable intent (#1146)


def _copy_log_at_click(copies: list[bytes]):
    """An ``on_submit`` hook: the day's bet log as the click finds it, its bytes (none yet: b"")."""

    def copy() -> None:
        path = bet_log_path(DAY)
        copies.append(path.read_bytes() if path.exists() else b"")

    return copy


@pytest.mark.parametrize("left_open", ["submitting", "unconfirmed"])
def test_a_crash_after_submitting_leaves_a_reservation_that_blocks_a_second_submit(left_open):
    seed_manual(29_800)
    arm()
    account = Account()
    at_click: list[bytes] = []
    first_clock = FakeClock(t_minus(1, 180))
    mode = "missing" if left_open == "unconfirmed" else "true"
    first, first_driver = make(
        first_clock,
        placer_limits(),
        account=account,
        history_mode=mode,
        on_submit=_copy_log_at_click(at_click),
    )
    first_result, _ = attempt_race(first, first_clock, 1, horse=5)
    assert len(first_driver.submitted) == 1 and len(at_click) == 1
    path = bet_log_path(DAY)
    ended = path.read_bytes()

    # the bet log exactly as it was when the click started: the intent is already durable
    path.write_bytes(at_click[0])
    held = placer_records()
    assert [r["attempt"] for r in held][-2:] == ["prepared", "submitting"]
    want = (rid(1), "WIN", "5", TEST_STAKE, "favourite", True)
    assert [bet_key(r) for r in held[-2:]] == [want, want]
    if left_open == "unconfirmed":  # the run ended: the history did not show it
        path.write_bytes(ended)
        assert first_result.outcome == "unconfirmed"
        assert logged_outcomes()[-1] == "unconfirmed"
        pat.kill_switch_path(DAY).unlink()  # the owner lifts the kill switch
    # else: the process died after the click and wrote nothing more
    assert log_of().staked_yen() == 29_800 + TEST_STAKE  # reserved, once

    clock = FakeClock(t_minus(1, 180))  # a new process, from race 1's T-3
    fresh, driver = make(clock, placer_limits(), account=account)
    got = [attempt_race(fresh, clock, n, horse=5)[0].outcome for n in (1, 2, 3)]

    # race 1: its key is reserved; race 2 takes the day to the cap exactly; race 3 is past it
    assert got == ["refused", "placed", "refused"]
    assert [b["race_id"] for b in driver.submitted] == [rid(2)]
    assert at_rest(driver)
    assert [p.race_id for p in account.purchases].count(rid(1)) == 1, "a submission was retried"
    assert log_of().staked_yen() == CAP


@pytest.mark.parametrize(
    "case", ["history_shows_it", "history_lacks_it", "history_ambiguous", "unconfirmed_receipt"]
)
def test_a_restart_reconciles_each_open_submission_before_placing_anything(case):
    arm()
    account = Account()
    at_click: list[bytes] = []
    first_clock = FakeClock(t_minus(1, 180))
    mode = "missing" if case == "unconfirmed_receipt" else "true"
    first, _ = make(
        first_clock, account=account, history_mode=mode, on_submit=_copy_log_at_click(at_click)
    )
    attempt_race(first, first_clock, 1, horse=5)
    owners = pat.Purchase(  # the owner's own bet, identical but for its receipt
        race_id=rid(1), pool="WIN", combination="5", stake_yen=TEST_STAKE, receipt_no="7770"
    )
    if case == "unconfirmed_receipt":  # the receipt was read, the history did not show it
        assert logged_outcomes() == ["unconfirmed"]
        pat.kill_switch_path(DAY).unlink()  # the owner checked and lifts the kill switch
        account.purchases.append(owners)
    else:  # the process died after the click
        bet_log_path(DAY).write_bytes(at_click[0])
        assert attempts()[-2:] == ["prepared", "submitting"], "no durable intent at the click"
        if case == "history_lacks_it":
            account.purchases.clear()  # the click never reached 即PAT
        elif case == "history_ambiguous":
            account.purchases.append(owners)
    race1_before = [p for p in account.purchases if p.race_id == rid(1)]

    clock = FakeClock(post(1) + timedelta(minutes=5))  # race 1 is over, race 2 ahead
    fresh, driver = make(clock, account=account)
    races = {rid(1): post(1), rid(2): post(2)}
    boards = {race: FakeBoards(clock, at, lag_s=45.0) for race, at in races.items()}
    fresh.run(races, board_for=boards.__getitem__, flag_source=lambda race_id: None)

    ours = placer_records()
    race1 = [r for r in ours if r["race_id"] == rid(1)]
    race2 = [r for r in ours if r["race_id"] == rid(2)]
    reconciled = case in ("history_shows_it", "unconfirmed_receipt")
    assert race1, "race 1's submission left no line"
    assert race1[-1]["attempt"] == ("placed" if reconciled else "unconfirmed")
    assert bet_key(race1[-1]) == (rid(1), "WIN", "5", TEST_STAKE, "favourite", True)
    assert [p for p in account.purchases if p.race_id == rid(1)] == race1_before, "a retry"
    assert rid(1) not in driver.opened
    if reconciled:
        assert not pat.kill_switch_path(DAY).exists()
        assert [b["race_id"] for b in driver.submitted] == [rid(2)]
        assert ours.index(race1[-1]) < ours.index(race2[0]), "placed before reconciling"
        assert log_of().staked_yen() == 2 * TEST_STAKE
    else:  # still reserved: the kill switch, and nothing more today
        assert pat.kill_switch_path(DAY).exists()
        assert driver.submitted == [] and driver.opened == [] and race2 == []
        assert log_of().staked_yen() == TEST_STAKE
    assert at_rest(driver)


def test_a_purchase_refused_at_the_click_is_rejected_and_reserves_nothing():
    arm()
    account = Account()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock, account=account, submit_rejects=True)

    result, _ = attempt_race(placer, clock, 1, horse=5)

    assert result.outcome == "rejected"
    assert account.purchases == [] and len(driver.rejected) == 1
    assert not pat.kill_switch_path(DAY).exists()
    assert at_rest(driver), "the refused slip was left on the confirm screen"
    assert attempts()[-3:] == ["prepared", "submitting", "rejected"]
    assert log_of().staked_yen() == 0
    assert log_of().check(TEST_STAKE).staked_yen == 0
    assert len(driver.submitted) == 0
    driver.submit_rejects = False  # nothing is retried; the next race goes ahead
    later, _ = attempt_race(placer, clock, 2, horse=5)
    assert later.outcome == "placed"
    assert log_of().staked_yen() == TEST_STAKE
    dividends = pd.DataFrame(
        {
            "race_id": [rid(1), rid(2)],
            "pool": ["WIN", "WIN"],
            "combination": ["5", "5"],
            "dividend": [420.0, 350.0],
            "is_refund": [False, False],
        }
    )
    day = totals(settle_bets(pd.DataFrame(log_of().read()), dividends))
    assert (day["n_bets"], day["staked_yen"]) == (1, TEST_STAKE)
    assert day["paid_yen"] == pytest.approx(350.0)


@pytest.mark.parametrize("when", ["before_the_run", "between_races", "while_waiting"])
def test_a_touched_kill_switch_halts_every_later_placement(when):
    arm()
    clock = FakeClock(post(1) - timedelta(minutes=10))
    placer, driver = make(clock)

    def touch_at_first_read(at: datetime) -> None:
        touch_kill_switch()

    def touch_while_waiting(at: datetime) -> None:
        if at >= t_minus(1, 100):
            touch_kill_switch()

    races = {rid(n): post(n) for n in (1, 2, 3)}
    hooks = {
        "before_the_run": {},
        "between_races": {rid(2): touch_at_first_read},
        "while_waiting": {rid(1): touch_while_waiting},
    }[when]
    boards = {
        race: FakeBoards(clock, at, lag_s=45.0, on_read=hooks.get(race))
        for race, at in races.items()
    }
    if when == "before_the_run":
        touch_kill_switch()

    placer.run(races, board_for=boards.__getitem__, flag_source=lambda race_id: None)

    submitted = [b["race_id"] for b in driver.submitted]
    assert submitted == {"before_the_run": [], "between_races": [rid(1)], "while_waiting": []}[when]
    assert rid(3) not in driver.opened
    if when == "before_the_run":
        assert driver.opened == []
    assert at_rest(driver)
    placed = [r["race_id"] for r in placer_records() if r["attempt"] == "placed"]
    assert placed == submitted


def test_another_days_kill_switch_halts_nothing_today(D):
    yesterdays = touch_kill_switch(YESTERDAY)
    assert yesterdays.is_relative_to(D / "bets")
    assert pat.kill_switch_path(DAY) != yesterdays
    arm()
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock)
    assert attempt_race(placer, clock, 1)[0].outcome == "placed"
    assert len(driver.submitted) == 1


# ---------------------------------------------------------------- the bet log and settlement


def test_every_attempt_is_in_the_chained_log_and_only_a_placed_bet_counts_and_settles():
    assert not is_holdout_day("japan", DAY)
    manual = [
        {"race_id": rid(1, "HSN"), "pool": "WIN", "combination": "2", "stake_yen": FLAT},
        {"race_id": rid(2, "HSN"), "pool": "WIN", "combination": "7", "stake_yen": FLAT},
    ]
    for bet in manual:
        log_of().record({**bet, "placed_utc": "2026-12-05T00:30:00+00:00"})
    clock = FakeClock(t_minus(1, 180))
    placer, driver = make(clock)
    outcomes = [attempt_race(placer, clock, 1, horse=5)[0].outcome]
    arm()
    outcomes.append(attempt_race(placer, clock, 2, horse=5)[0].outcome)
    outcomes.append(attempt_race(placer, clock, 3, horse=5, stake=200)[0].outcome)
    outcomes.append(attempt_race(placer, clock, 4, horse=5, lag=NO_BOARD)[0].outcome)
    assert outcomes == ["paper", "placed", "refused", "cancelled"]

    records = log_of().read()  # verifies the whole chain
    assert len(records) == len(bet_log_path(DAY).read_bytes().splitlines())
    assert all(r.get("source") != "placer" for r in records[:2])  # the hand-placed bets
    ours = records[2:]
    assert [r["source"] for r in ours] == ["placer"] * len(ours)
    done = [r for r in ours if r["attempt"] not in INTENT]
    assert [r["attempt"] for r in done] == outcomes
    assert [r["test"] for r in done] == [True] * 4
    assert [(r["race_id"], r["pool"], r["combination"]) for r in done] == [
        (rid(n), "WIN", "5") for n in (1, 2, 3, 4)
    ]
    # the one clicked has its intent before it; nothing else was ever about to be submitted
    i = ours.index(done[1])
    assert [r["attempt"] for r in ours[i - 2 : i + 1]] == ["prepared", "submitting", "placed"]
    assert len({bet_key(r) for r in ours[i - 2 : i + 1]}) == 1
    assert [r["race_id"] for r in ours if r["attempt"] == "submitting"] == [rid(2)]
    staked = 2 * FLAT + TEST_STAKE  # the hand-placed bets and the one placed
    assert log_of().staked_yen() == staked
    check = log_of().check(TEST_STAKE)
    assert (check.staked_yen, check.remaining_yen, check.fits) == (staked, None, True)

    # every combination 5 would have won; only the one placed is paid
    dividends = pd.DataFrame(
        {
            "race_id": [rid(n) for n in (1, 2, 3, 4)] + [rid(1, "HSN"), rid(2, "HSN")],
            "pool": ["WIN"] * 6,
            "combination": ["5", "5", "5", "5", "2", "3"],
            "dividend": [420.0, 350.0, 500.0, 610.0, 280.0, 190.0],
            "is_refund": [False] * 6,
        }
    )
    settled = settle_bets(pd.DataFrame(records), dividends)
    day = totals(settled)
    assert (day["n_bets"], day["staked_yen"], day["n_pending"], day["n_refunded"]) == (
        3,
        2100,
        0,
        0,
    )
    assert day["paid_yen"] == pytest.approx(FLAT * 280 / 100 + TEST_STAKE * 350 / 100)
    rows = settled.to_dict("records")
    placed = [row for row in rows if row.get("outcome") == "won" and row["race_id"] == rid(2)]
    assert len(placed) == 1 and placed[0]["paid_yen"] == pytest.approx(350.0)
    never_in = {rid(1), rid(3), rid(4)}
    assert all(
        row["outcome"] not in SETTLE_OUTCOMES for row in rows if row["race_id"] in never_in
    ), "an attempt that never went in was settled as a bet"


# ---------------------------------------------------------------- choosing the bet


@pytest.mark.parametrize(
    ("odds", "flag", "horse", "reason"),
    [
        ({1: 5.2, 2: 2.1, 3: 8.0}, None, 2, "favourite"),
        ({1: 3.0, 2: 3.0, 3: 9.9}, None, 1, "favourite"),  # a tie: the lower number
        ({9: 2.2, 3: 2.2, 5: 6.0}, None, 3, "favourite"),
        ({1: None, 2: 4.5, 3: 4.0}, None, 3, "favourite"),  # a scratched runner has no price
        ({11: 6.6, 12: 6.5, 13: 6.7}, None, 12, "favourite"),
        ({4: 1.4, 7: 30.0, 2: 4.0}, 7, 7, "flagged"),
        ({4: 1.4, 7: 30.0}, 4, 4, "flagged"),
    ],
)
def test_the_bet_is_the_flagged_runner_else_the_favourite(odds, flag, horse, reason):
    asked = []

    def flags(race_id: str) -> int | None:
        asked.append(race_id)
        return flag

    board = pat.Board(stamp_utc=post(1) - timedelta(minutes=4), win_odds=odds)
    chosen = pat.select_test_bet(rid(1), board, flags)
    assert (chosen.race_id, chosen.horse_no, chosen.reason) == (rid(1), horse, reason)
    assert rid(1) in asked


@pytest.mark.parametrize("odds", [{}, {1: None, 2: None}])
def test_a_board_without_a_price_selects_nothing(odds):
    board = pat.Board(stamp_utc=post(1) - timedelta(minutes=4), win_odds=odds)
    assert pat.select_test_bet(rid(1), board, lambda race_id: None) is None


def test_the_run_picks_each_bet_at_t_minus_3_and_decides_on_the_board_seen_by_the_cutoff():
    races = {  # given out of post order
        rid(5, "HSN"): jst(DAY, 11, 0),
        rid(7, "CKY"): jst(DAY, 11, 25),
        rid(3, "NAK"): jst(DAY, 10, 35),
    }
    # the favourite up to post - 4 (the latest board at T-3), on post - 3 (the latest by the
    # cutoff, published 45 s after its stamp), and from post - 2 (readable only after the cutoff)
    plan = {rid(3, "NAK"): (1, 4, 6), rid(5, "HSN"): (2, 5, 3), rid(7, "CKY"): (8, 3, 1)}
    flags = {rid(5, "HSN"): 9}

    def odds_for(race: str):
        early, middle, late = plan[race]

        def odds(stamp: datetime) -> dict[int, float]:
            k = (races[race] - stamp) / timedelta(minutes=1)
            favourite = early if k >= 4 else middle if k >= 3 else late
            return {h: 1.9 if h == favourite else 5.0 + h for h in range(1, 11)}

        return odds

    arm()
    clock = FakeClock(jst(DAY, 10, 20))
    placer, driver = make(clock, posts=races)
    boards = {
        race: FakeBoards(clock, at, lag_s=45.0, odds=odds_for(race)) for race, at in races.items()
    }

    results = placer.run(races, board_for=boards.__getitem__, flag_source=flags.get)

    in_order = [rid(3, "NAK"), rid(5, "HSN"), rid(7, "CKY")]
    assert [r.outcome for r in results] == ["placed"] * 3
    assert list(dict.fromkeys(driver.opened)) == in_order
    prefilled = [
        next(c["horse_no"] for c in driver.confirmed if c["race_id"] == r) for r in in_order
    ]
    assert prefilled == [1, 9, 8]  # the T-3 picks: the favourites of post - 4 and the flag
    assert [(b["race_id"], b["horse_no"]) for b in driver.submitted] == [
        (rid(3, "NAK"), 4),
        (rid(5, "HSN"), 9),  # flagged: kept whoever the favourite is
        (rid(7, "CKY"), 3),
    ]
    assert [(r["race_id"], r["combination"]) for r in outcome_records()] == [
        (rid(3, "NAK"), "4"),
        (rid(5, "HSN"), "9"),
        (rid(7, "CKY"), "3"),
    ]
    assert driver.names().count("login") == 1
    assert driver.first("login").end <= driver.first("open_win_slip").start
    every = sorted(at for b in boards.values() for at in b.times)
    gaps = [(b - a).total_seconds() for a, b in zip(every, every[1:], strict=False)]
    assert min(gaps) >= 0.999


@pytest.mark.parametrize("max_tests", [MAX_TESTS, 2])
def test_the_run_stops_after_the_days_test_bets(max_tests):
    limits = None if max_tests == MAX_TESTS else placer_limits(max_tests_per_day=2)
    arm()
    clock = FakeClock(post(1) - timedelta(minutes=10))
    placer, driver = make(clock, limits)
    races = {rid(n): post(n) for n in range(1, 9)}
    boards = {race: FakeBoards(clock, at, lag_s=45.0) for race, at in races.items()}

    placer.run(races, board_for=boards.__getitem__, flag_source=lambda race_id: None)

    assert [b["race_id"] for b in driver.submitted] == [rid(n) for n in range(1, max_tests + 1)]
    assert driver.opened == [rid(n) for n in range(1, max_tests + 1)]
    assert logged_outcomes().count("placed") == max_tests
    assert log_of().staked_yen() == TEST_STAKE * max_tests


# ---------------------------------------------------------------- timing


TIMING_FIELDS = {
    "race_id",
    "horse_no",
    "prefill_horse_no",
    "test",
    "outcome",
    "reason",
    "receipt_no",
    "post_utc",
    "close_utc",
    "cutoff_utc",
    "login_ok_utc",
    "prefill_start_utc",
    "slip_ready_utc",
    "refills",
    "polls",
    "decision_stamp_utc",
    "decision_seen_utc",
    "decision_age_s",
    "decision_minutes",
    "submit_utc",
    "receipt_utc",
    "history_utc",
}
POLL_FIELDS = {"start_utc", "end_utc", "stamp_utc", "late"}


def test_the_timing_record_carries_every_step_of_each_attempt(D):
    arm()
    clock = FakeClock(t_minus(5, 180))
    placer, driver = make(clock)

    # pre-filled on 1, re-filled on post - 3's favourite at T-1:36; every read takes 0.3 s
    result, boards = attempt_race(
        placer, clock, 5, horse=1, lag=45.0, read_s=0.3, odds=moving_odds(post(5))
    )
    first_calls = list(driver.calls)
    late, late_boards = attempt_race(placer, clock, 6, horse=5, lag=NO_BOARD, read_s=0.3)

    assert (result.outcome, late.outcome) == ("placed", "cancelled")
    assert pat.timing_path(DAY) == D / "bets" / "pat-timing" / "2026-12-05.jsonl"
    placed, cancelled = timing_records()
    assert TIMING_FIELDS <= set(placed) and TIMING_FIELDS <= set(cancelled)
    login, submit, history = driver.first("login"), driver.first("submit"), driver.first("history")
    opens = [c for c in first_calls if c.name == "open_win_slip"]
    confirms = [c for c in first_calls if c.name == "reach_confirm"]
    assert (len(opens), len(confirms)) == (2, 2)

    assert (placed["race_id"], placed["outcome"], placed["test"]) == (rid(5), "placed", True)
    assert (placed["prefill_horse_no"], placed["horse_no"]) == (1, FAV_BY_K[3])
    assert close(utc(placed["post_utc"]), post(5))
    assert close(utc(placed["close_utc"]), close_at(5))
    assert close(utc(placed["cutoff_utc"]), cutoff(5))
    assert close(utc(placed["login_ok_utc"]), login.end)
    assert t_minus(5, 180) - MS <= utc(placed["prefill_start_utc"]) <= opens[0].start + MS
    assert close(utc(placed["slip_ready_utc"]), confirms[0].end)
    # every read: its start, its response end, its stamp, none late
    polls = placed["polls"]
    assert len(polls) == len(boards.reads)
    for poll, (start, stamp), end in zip(polls, boards.reads, boards.ends, strict=True):
        assert POLL_FIELDS <= set(poll)
        assert close(utc(poll["start_utc"]), start) and close(utc(poll["end_utc"]), end)
        assert close(utc(poll["stamp_utc"]), stamp)
        assert poll["late"] is False
    # the decision: the post - 3 board, first brought by the read at T-1:36, 100 s old at D
    _, seen = boards.first_read(stamp_k(5, 3))
    assert close(utc(placed["decision_stamp_utc"]), stamp_k(5, 3))
    assert close(utc(placed["decision_seen_utc"]), seen)
    assert placed["decision_age_s"] == pytest.approx(100.0, abs=1e-3)
    assert placed["decision_minutes"] == 3
    [refill] = placed["refills"]
    assert refill["horse_no"] == FAV_BY_K[3]
    assert seen - MS <= utc(refill["start_utc"]) <= opens[1].start + MS
    assert close(utc(refill["ready_utc"]), confirms[1].end)
    assert close(utc(placed["submit_utc"]), submit.start)
    assert utc(placed["submit_utc"]) <= cutoff(5)
    assert close(utc(placed["receipt_utc"]), submit.end)
    assert close(utc(placed["history_utc"]), history.end)

    assert (cancelled["race_id"], cancelled["outcome"]) == (rid(6), "cancelled")
    assert close(utc(cancelled["post_utc"]), post(6))
    assert close(utc(cancelled["close_utc"]), close_at(6))
    assert close(utc(cancelled["cutoff_utc"]), cutoff(6))
    assert close(utc(cancelled["login_ok_utc"]), login.end)  # the session's one login
    assert driver.names().count("login") == 1
    later_confirm = [c for c in driver.calls[len(first_calls) :] if c.name == "reach_confirm"][0]
    assert close(utc(cancelled["slip_ready_utc"]), later_confirm.end)
    assert len(cancelled["polls"]) == len(late_boards.reads)
    assert cancelled["refills"] == []
    for name in (
        "decision_stamp_utc",
        "decision_seen_utc",
        "decision_age_s",
        "decision_minutes",
        "submit_utc",
        "receipt_utc",
        "history_utc",
    ):
        assert cancelled[name] is None, name


def _timing(n, outcome, *, k=None, close_s=CLOSE_S, margin_s=MARGIN_S, seen=None, submit=None):
    """A timing line of race n decided on its post - k board (None: no board), seen, clicked and
    accepted ``seen``, ``submit`` and ``submit`` + 1.2 or 1.5 s after that stamp."""
    stamp = None if k is None else stamp_k(n, k)
    cut = cutoff(n, close_s, margin_s)
    receipt = None if submit is None else submit + (1.2 if n % 2 else 1.5)

    def at(seconds):
        if seconds is None or stamp is None:
            return None
        return (stamp + timedelta(seconds=seconds)).isoformat()

    return {
        "race_id": rid(n),
        "horse_no": 5,
        "prefill_horse_no": 5,
        "test": True,
        "outcome": outcome,
        "reason": None,
        "receipt_no": None,
        "post_utc": post(n).isoformat(),
        "close_utc": close_at(n, close_s).isoformat(),
        "cutoff_utc": cut.isoformat(),
        "login_ok_utc": (post(1) - timedelta(minutes=5)).isoformat(),
        "prefill_start_utc": (post(n) - timedelta(seconds=180)).isoformat(),
        "slip_ready_utc": (post(n) - timedelta(seconds=178)).isoformat(),
        "refills": [],
        "polls": (
            [{"start_utc": at(seen), "end_utc": at(seen), "stamp_utc": at(0), "late": False}]
            if seen is not None
            else []
        ),
        "decision_stamp_utc": at(0),
        "decision_seen_utc": at(seen),
        "decision_age_s": None if stamp is None else (cut - stamp).total_seconds(),
        "decision_minutes": k,
        "submit_utc": at(submit),
        "receipt_utc": at(receipt),
        "history_utc": at(None if receipt is None else receipt + 2.0),
    }


# race 9, on its post - 3 board: seen 46.3 s after the stamp, clicked 53.3 s later (0.4 s before
# D), accepted 1.2 s later, 19.2 s before C, the board 100 s old at D; race 10, C at post - 50 s
# and its post - 2 board: 36.2, 13.3, 1.5, 19.0 and 50; race 11 cancelled with no board; race 12
# paper on its post - 4 board, seen 82 s after the stamp, 160 s old at D
TIMED = [
    (_timing(9, "placed", k=3, seen=46.3, submit=99.6), (46.3, 53.3, 1.2, 19.2, 100.0)),
    (
        _timing(10, "placed", k=2, close_s=50, seen=36.2, submit=49.5),
        (36.2, 13.3, 1.5, 19.0, 50.0),
    ),
    (_timing(11, "cancelled"), (None, None, None, None, None)),
    (_timing(12, "paper", k=4, seen=82.0), (82.0, None, None, None, 160.0)),
]
LATENCIES = (
    "stamp_to_seen_s",
    "seen_to_submit_s",
    "submit_to_receipt_s",
    "margin_to_close_s",
    "board_age_s",
)


@pytest.mark.parametrize(("record", "expected"), TIMED)
def test_timing_latencies_are_computed_from_the_record(record, expected):
    got = pat.timing_latencies(record)
    for name, value in zip(LATENCIES, expected, strict=True):
        if value is None:
            assert got[name] is None, name
        else:
            assert got[name] == pytest.approx(value, abs=1e-6), name


def test_pat_timing_prints_each_attempts_latencies(D):
    path = D / "bets" / "pat-timing" / "2026-12-05.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r, _ in TIMED), encoding="utf-8")

    code, out = cli("pat", "timing", "--day", DAY.isoformat())

    assert code == 0, out
    lines = out.splitlines()
    for record, expected in TIMED:
        [line] = [line for line in lines if record["race_id"] in line]
        assert record["outcome"] in line
        for value in expected:
            if value is not None:
                assert shows(line, f"{value:.1f}"), (value, line)


# ---------------------------------------------------------------- the credentials never leak


def test_the_credentials_appear_in_no_record_log_output_or_error(D, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    account = Account()

    def leaky(creds) -> str:  # a driver whose error message carries every secret
        return f"login refused for {creds.inet_id} {creds.subscriber_no} {creds.pin} {creds.pars}"

    leaky_clock = FakeClock(t_minus(1, 180))
    leaky_placer, leaky_driver = make(leaky_clock, account=account, login_error=leaky)
    with pytest.raises(pat.PatError) as info:
        attempt_race(leaky_placer, leaky_clock, 1)
    assert leaky_driver.submitted == []

    clock = FakeClock(t_minus(2, 180))
    placer, driver = make(clock, account=account)
    outcomes = [attempt_race(placer, clock, 2)[0].outcome]
    arm()
    outcomes.append(attempt_race(placer, clock, 3)[0].outcome)
    outcomes.append(attempt_race(placer, clock, 4, stake=200)[0].outcome)
    outcomes.append(attempt_race(placer, clock, 5, lag=NO_BOARD)[0].outcome)
    shaky, _ = make(clock, account=account, history_mode="missing")
    outcomes.append(attempt_race(shaky, clock, 6)[0].outcome)
    assert outcomes == ["paper", "placed", "refused", "cancelled", "unconfirmed"]
    creds = driver.logins[0]  # the driver logged in with the Keychain's values
    assert (creds.inet_id, creds.subscriber_no, creds.pin, creds.pars) == tuple(SECRETS.values())
    _, timing_out = cli("pat", "timing", "--day", DAY.isoformat())

    captured = capsys.readouterr()
    texts = {
        "log records": caplog.text,
        "stdout": captured.out,
        "stderr": captured.err,
        "pat timing": timing_out,
        "the error": "".join(traceback.format_exception(info.value)),
        "the error's repr": repr(info.value),
    }
    files = {p: p.read_bytes() for p in D.rglob("*") if p.is_file()}
    assert bet_log_path(DAY) in files and pat.timing_path(DAY) in files
    assert pat.kill_switch_path(DAY) in files and pat.arm_path(DAY) in files
    for secret in SECRETS.values():
        for where, text in texts.items():
            assert secret not in text, f"{where} holds a credential"
        for path, data in files.items():
            assert secret.encode() not in data, f"{path} holds a credential"


# ---------------------------------------------------------------- the browser login (#1156)

SYNTHETIC = REPO / "tests" / "fixtures" / "synthetic" / "pat"
REAL_DRIVER = pat.PlaywrightDriver
QUERY_TOKEN = "qsT0k3nZ8"  # in the INET-ID page's query string, never in an error
ENTRY = {"/": f"/gate/entry.html?sid={QUERY_TOKEN}"}  # where the base URL lands
S = SECRETS


def synthetic(name: str) -> str:
    return (SYNTHETIC / name).read_text(encoding="utf-8")


def html(title: str, body: str) -> str:
    """An invented page: ``title``, ``body`` and the site's send(), which posts the first form."""
    return (
        '<!doctype html><html lang="ja"><head><meta charset="utf-8">'
        f"<title>{title}</title>"
        "<script>function send() { document.forms[0].submit(); }</script>"
        f"</head><body>{body}</body></html>"
    )


def image_link(title: str) -> str:
    """A text-less link the site's script acts on, known only by its title."""
    style = 'style="display:inline-block;width:96px;height:28px"'
    return f'<a href="#" onclick="send()" title="{title}" {style}>&nbsp;</a>'


def form(fields: str, action: str = "/top.html") -> str:
    return f'<form method="post" action="{action}">{fields}</form>'


MEMBER_FIELDS = (
    '<input name="subscriber_no" type="text"><input name="pin" type="password">'
    '<input name="pars" type="password">'
)


def login_to(action: str) -> str:
    """The synthetic INET-ID page (its ログイン button), posting to ``action``."""
    return synthetic("login.html").replace('action="/member.html"', f'action="{action}"')


def image_login_to(action: str) -> str:
    """The INET-ID page whose login control is a text-less link titled ログイン."""
    return synthetic("login-image.html").replace(
        'action="/member-title.html"', f'action="{action}"'
    )


def member_to(action: str) -> str:
    """The synthetic member page (its ログイン button), posting to ``action``."""
    return synthetic("member.html").replace('action="/menu.html"', f'action="{action}"')


def on_fake_page(site: FakeSite) -> type:
    """The shipped PlaywrightDriver on ``site``'s FakePage instead of Chromium: only ``__enter__``
    and ``close`` are replaced."""

    class OnFakePage(REAL_DRIVER):
        def __enter__(self):
            self._page = FakePage(site)
            return self

        def close(self) -> None:
            self._page = None

    return OnFakePage


def every_exception(error: BaseException) -> list[BaseException]:
    """``error`` and every exception chained to it, as cause or context."""
    out: list[BaseException] = []
    todo: list[BaseException | None] = [error]
    while todo:
        e = todo.pop()
        if e is not None and not any(e is seen for seen in out):
            out.append(e)
            todo += [e.__cause__, e.__context__]
    return out


def login_failure_seen(site: FakeSite, D: Path, monkeypatch, caplog) -> tuple[dict, dict]:
    """A login that fails on ``site``: what the owner reads (`pat check`'s output, the PatError of
    ``Placer.attempt`` and of ``Placer.run``) and every other text it leaves (the refused line, the
    timing line, the log records, the tracebacks and every chained exception)."""
    caplog.set_level(logging.DEBUG)
    driver_class = on_fake_page(site)
    monkeypatch.setattr(pat, "PlaywrightDriver", driver_class)
    code, check_out = cli("pat", "check", "--headless")
    assert code != 0 and "login ok" not in check_out, check_out

    clock = FakeClock(t_minus(1, 180))
    with driver_class(pat.PAT_BASE_URL, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        with pytest.raises(pat.PatError) as attempted:
            attempt_race(placer, clock, 1)
    with driver_class(pat.PAT_BASE_URL, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        with pytest.raises(pat.PatError) as ran:
            placer.run(
                {rid(2): post(2)},
                board_for=lambda race_id: FakeBoards(clock, post(2)),
                flag_source=lambda race_id: None,
            )
    assert logged_outcomes() == ["refused"]

    shown = {
        "pat check": check_out,
        "Placer.attempt": str(attempted.value),
        "Placer.run": str(ran.value),
    }
    other = {"log records": caplog.text}
    for where, info in (("Placer.attempt", attempted), ("Placer.run", ran)):
        other[f"{where}'s traceback"] = "".join(traceback.format_exception(info.value))
        for n, e in enumerate(every_exception(info.value)):
            other[f"{where}'s exception {n}"] = f"{e}\n{e!r}\n{e.args!r}"
    for path in D.rglob("*"):
        if path.is_file():
            other[str(path)] = path.read_bytes().decode("utf-8", "replace")
    return shown, other


def credentials_in(texts: dict[str, str]) -> list[str]:
    return [f"{where}: {key}" for where, text in texts.items() for key, s in S.items() if s in text]


def test_pat_check_logs_in_through_title_only_controls_and_past_a_hidden_ok_button(monkeypatch):
    """#1156, the owner's run on the real 即PAT: the INET-ID page's login control is a text-less
    link titled ログイン, the member page goes on by a title-only link, the menu's 通常投票 is known
    by its title behind a hidden OK button, its history is 投票履歴. `pat check` logs in and reads
    投票内容照会 through each, and through the synthetic site as before."""
    for key, page_file in (
        ("inet_id", "login.html"),
        ("inet_id_next", "login.html"),
        ("subscriber_no", "member.html"),
        ("pin", "member.html"),
        ("pars", "member.html"),
        ("member_next", "member.html"),
        ("menu_bet", "menu.html"),
        ("menu_history", "menu.html"),
    ):  # each selector's first alternative is the synthetic site's control
        page = FakePage(FakeSite({"/": synthetic(page_file)}))
        page.goto("/")
        first = selector_alternatives(pat.SELECTORS[key])[0]
        assert page.locator(first).count() == 1, (key, first, page_file)

    history = synthetic("history.html")
    member_title = synthetic("member-title.html")
    sites = {
        "the synthetic site": {
            "/": synthetic("login.html"),
            "/member.html": synthetic("member.html"),
            "/menu.html": synthetic("menu.html"),
            "/history.html": history,
        },
        "an image login, a member link titled ネット投票メニューへ": {
            "/": synthetic("login-image.html"),
            "/member-title.html": member_title,
            "/menu.html": synthetic("menu.html"),
            "/history.html": history,
        },
        "an image login, a member link titled ログイン": {
            "/": synthetic("login-image.html"),
            "/member-title.html": member_title.replace(
                'title="ネット投票メニューへ"', 'title="ログイン"'
            ),
            "/menu.html": synthetic("menu.html"),
            "/history.html": history,
        },
        "an image login, then 通常投票 by its title behind a hidden OK, 投票履歴": {
            "/": synthetic("login-image.html"),
            "/member-title.html": member_title,
            "/menu.html": synthetic("menu-title.html"),
            "/history.html": history,
        },
    }
    failed = {}
    for name, site_pages in sites.items():
        site = FakeSite(site_pages)
        monkeypatch.setattr(pat, "PlaywrightDriver", on_fake_page(site))
        code, out = cli("pat", "check", "--headless")
        member = "/member.html" if name == "the synthetic site" else "/member-title.html"
        expected_posts = [
            (member, {"inetid": S["inet_id"]}),
            ("/menu.html", {k: S[k] for k in ("subscriber_no", "pin", "pars")}),
        ]
        read = "投票内容照会: 0 Win bets read" in out
        if code != 0 or "login ok" not in out or not read or site.posts() != expected_posts:
            failed[name] = (code, out.strip().splitlines()[-1:], site.posts())
        assert not credentials_in({name: out})
    assert failed == {}


ENTRY_PAGE = "/gate/entry.html"
LOGIN_FAILURES = {  # name: (the step, the pages, the failing page: path, title, input names,
    # visible link titles, input values never shown)
    "no login control on the INET-ID page": (
        "INET-ID login button",
        {
            ENTRY_PAGE: html(
                "合成ゲート 入口",
                form(
                    '<input name="inetid" type="text">'
                    '<input type="text" name="gate_a" value="valA17x" style="display:none">'
                    + image_link("次へ進む"),
                    "/member.html",
                )
                + '<a href="/help.html" title="ヘルプ">?</a>',
            )
        },
        (ENTRY_PAGE, "合成ゲート 入口", ("inetid", "gate_a"), ("次へ進む", "ヘルプ"), ("valA17x",)),
    ),
    "no INET-ID field": (
        "INET-ID field",
        {
            ENTRY_PAGE: html(
                "合成ゲート 休止中",
                "<p>ただいま休止中です。</p>"
                '<form method="get" action="/search.html">'
                '<input name="search_b" type="text" value="valB29x"></form>'
                '<a href="/info.html" title="お知らせ一覧">お知らせ</a>',
            )
        },
        (ENTRY_PAGE, "合成ゲート 休止中", ("search_b",), ("お知らせ一覧",), ("valB29x",)),
    ),
    "no way on from the member page": (
        "member login button",
        {
            ENTRY_PAGE: image_login_to("/member-c.html"),
            "/member-c.html": html(
                "合成 会員確認",
                form(
                    MEMBER_FIELDS
                    + '<input type="text" name="session_c" value="valC41x" style="display:none">'
                    + image_link("次へ")
                )
                + '<a href="/faq.html" title="よくある質問">FAQ</a>',
            ),
        },
        (
            "/member-c.html",
            "合成 会員確認",
            ("subscriber_no", "pin", "pars", "session_c"),
            ("次へ", "よくある質問"),
            ("valC41x",),
        ),
    ),
    "member fields named otherwise": (
        "subscriber-number field",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認D",
                form(
                    '<input name="kanyusha_d" type="text"><input name="ansho_d" type="password">'
                    '<input name="pars_d" type="password"><button type="submit">ログイン</button>'
                )
                + '<a href="/faq.html" title="番号を忘れた方">?</a>',
            ),
        },
        (
            "/member.html",
            "合成 会員確認D",
            ("kanyusha_d", "ansho_d", "pars_d"),
            ("番号を忘れた方",),
            (),
        ),
    ),
    "no P-ARS field": (
        "P-ARS field",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認E",
                form(
                    '<input name="subscriber_no" type="text"><input name="pin" type="password">'
                    '<input name="pars_code_e" type="password" value="valE38x">'
                    '<button type="submit">ログイン</button>'
                )
                + '<a href="/faq.html" title="P-ARSとは">?</a>',
            ),
        },
        (
            "/member.html",
            "合成 会員確認E",
            ("subscriber_no", "pin", "pars_code_e"),
            ("P-ARSとは",),
            ("valE38x",),
        ),
    ),
    "an error page after the member page": (
        "menu or notice after login",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": member_to("/after-login.html"),
            "/after-login.html": html(
                "合成 ログインエラー",
                "<p>ログインできませんでした。</p>"
                '<input type="text" name="err_code" value="valF53x" style="display:none">'
                '<a href="/gate/entry.html" title="戻る">戻る</a>',
            ),
        },
        ("/after-login.html", "合成 ログインエラー", ("err_code",), ("戻る",), ("valF53x",)),
    ),
    "a notice whose OK does not reach the menu": (
        "menu (通常投票)",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": member_to("/notice.html"),
            "/notice.html": html("合成 お知らせ", form('<button type="submit">OK</button>')),
            "/top.html": html(
                "合成 トップ",
                '<form method="get" action="/find.html">'
                '<input name="q_g" type="text" value="valG67x"></form>'
                '<a href="/gate/entry.html" title="ログアウト">ログアウト</a>'
                '<a href="/info.html" title="お知らせ一覧G">お知らせ</a>',
            ),
        },
        ("/top.html", "合成 トップ", ("q_g",), ("ログアウト", "お知らせ一覧G"), ("valG67x",)),
    ),
}


@pytest.mark.parametrize("case", list(LOGIN_FAILURES), ids=list(LOGIN_FAILURES))
def test_a_login_failure_names_its_step_and_the_pages_fields_and_no_credential(
    case, D, monkeypatch, caplog
):
    """#1156's test: a login that fails on a page names the step it stopped at and lists the
    page's title, URL path, input names and visible link titles (never a value, never the query
    string, never a credential), wherever the owner reads it: `pat check`, ``Placer.attempt``,
    ``Placer.run``."""
    stage, site_pages, (path, title, inputs, links, values) = LOGIN_FAILURES[case]
    site = FakeSite(site_pages, redirects=ENTRY)

    shown, other = login_failure_seen(site, D, monkeypatch, caplog)

    problems = []
    for where, text in shown.items():
        why = stage_problem(text, stage)
        if why:
            problems.append(f"{where} {why}")
        missing = [x for x in (path, title, *links) if x not in text]
        missing += [name for name in inputs if not names_shown(text, name)]
        if missing:
            problems.append(f"{where} does not show {missing}")
        shows_too = [x for x in (QUERY_TOKEN, *values) if x in text]
        if shows_too:
            problems.append(f"{where} shows the query string or a value: {shows_too}")
    assert problems == [], "\n".join([*problems, *shown.values()])
    assert credentials_in({**shown, **other}) == []


ECHOES = {  # where the page echoes a credential: (the step, the pages, input names still shown)
    "its title": (
        "member login button",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                f"{S['inet_id']} 様 会員確認", form(MEMBER_FIELDS + image_link("次へ"))
            ),
        },
        ("subscriber_no", "pin", "pars"),
    ),
    "a link's title": (
        "menu or notice after login",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": member_to("/after-login.html"),
            "/after-login.html": html(
                "合成 ログインエラー",
                '<input name="retry_x" type="text">'
                f'<a href="/retry.html" title="{S["subscriber_no"]} 照会">?</a>',
            ),
        },
        ("retry_x",),
    ),
    "a link's text": (
        "member login button",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認",
                form(MEMBER_FIELDS + image_link("次へ"))
                + f'<a href="/account.html">{S["inet_id"]} 様</a>',
            ),
        },
        ("subscriber_no", "pin", "pars"),
    ),
    "an input's value": (
        "member login button",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認",
                form(
                    MEMBER_FIELDS
                    + '<input type="text" name="echo_id" style="display:none"'
                    + f' value="{S["inet_id"]}">'
                    + f'<input name="who" type="text" value="{S["pin"]}" readonly>'
                    + image_link("次へ")
                ),
            ),
        },
        ("subscriber_no", "pin", "pars", "echo_id", "who"),
    ),
    "its URL query": (
        "member login button",
        {
            ENTRY_PAGE: login_to(f"/member-q.html?u={S['inet_id']}&k={S['pars']}"),
            "/member-q.html": html("合成 会員確認", form(MEMBER_FIELDS + image_link("次へ"))),
        },
        ("subscriber_no", "pin", "pars"),
    ),
    "its URL path": (
        "member login button",
        {
            ENTRY_PAGE: login_to(f"/m/{S['inet_id']}/member.html"),
            f"/m/{S['inet_id']}/member.html": html(
                "合成 会員確認", form(MEMBER_FIELDS + image_link("次へ"))
            ),
        },
        ("subscriber_no", "pin", "pars"),
    ),
    "an input's name": (
        "member login button",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認",
                form(
                    MEMBER_FIELDS
                    + f'<input type="text" name="k_{S["pars"]}" value="1" style="display:none">'
                    + image_link("次へ")
                ),
            ),
        },
        ("subscriber_no", "pin", "pars"),
    ),
    "a frame's src": (
        "member login button",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認",
                form(MEMBER_FIELDS + image_link("次へ"))
                + f'<iframe src="/frame.html?u={S["inet_id"]}"></iframe>',
            ),
        },
        ("subscriber_no", "pin", "pars"),
    ),
    "the browser's error (a fill's value)": (
        "PIN field",
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": html(
                "合成 会員確認",
                form(
                    '<input name="subscriber_no" type="text"><input name="ansho_x" type="password">'
                    '<input name="pars" type="password"><button type="submit">ログイン</button>'
                ),
            ),
        },
        ("subscriber_no", "ansho_x", "pars"),
    ),
}


@pytest.mark.parametrize("echo", list(ECHOES), ids=list(ECHOES))
def test_a_credential_the_page_echoes_never_reaches_the_login_error(echo, D, monkeypatch, caplog):
    """#1156: a page may echo a credential (the member page the INET-ID just posted, say); the
    login error still names its step and the page's other fields, and holds no credential."""
    stage, site_pages, inputs = ECHOES[echo]
    site = FakeSite(site_pages, redirects=ENTRY)

    shown, other = login_failure_seen(site, D, monkeypatch, caplog)

    assert credentials_in({**shown, **other}) == []
    for where, text in shown.items():
        assert stage_problem(text, stage) is None, (where, stage_problem(text, stage), text)
        missing = [name for name in inputs if not names_shown(text, name)]
        assert missing == [], (where, missing, text)


# ------------------------------------------------- a failed step after the login (#1156, patch 2)

SLIP_PAGE = "/slip-h.html"
SLIP_MARK = "合成マーカーH"  # text just before the slip page's 合計: in its shape's text window


def slip_h(title: str = "合成 出馬表H", extra: str = "") -> str:
    """A slip page with no venue control the driver knows (the venue step fails), an input with
    an ng-model, a 合計 line and a way back to the menu; ``extra`` is added to its body."""
    return html(
        title,
        f"<p>{SLIP_MARK} 合計 0円</p>"
        '<input name="horse_h" type="number" ng-model="vm.horseH">'
        '<a href="/menu.html">メニューへ</a>' + extra,
    )


def after_login_site(slip_link: str, pages: dict[str, str]) -> FakeSite:
    """The synthetic login and member pages, a menu whose 通常投票 goes to ``slip_link``, and
    ``pages``."""
    menu = html(
        "合成 メニューH",
        f'<a href="{slip_link}">通常投票</a><a href="/history.html">投票内容照会</a>',
    )
    return FakeSite(
        {
            ENTRY_PAGE: login_to("/member.html"),
            "/member.html": synthetic("member.html"),
            "/menu.html": menu,
            "/history.html": synthetic("history.html"),
            **pages,
        },
        redirects=ENTRY,
    )


STEP_ECHOES = {  # where the slip page echoes a credential: (the 通常投票 link, the pages)
    "nowhere": (SLIP_PAGE, {SLIP_PAGE: slip_h()}),
    "its URL query (in the browser's error)": (
        f"{SLIP_PAGE}?u={S['inet_id']}&k={S['pin']}",
        {SLIP_PAGE: slip_h()},
    ),
    "its URL path": (
        f"/s/{S['subscriber_no']}/slip.html",
        {f"/s/{S['subscriber_no']}/slip.html": slip_h()},
    ),
    "its title": (SLIP_PAGE, {SLIP_PAGE: slip_h(title=f"合成 出馬表 {S['pars']} 様")}),
    "the text around the total": (
        SLIP_PAGE,
        {SLIP_PAGE: slip_h(extra=f"<p>会員 {S['pin']} 様 合計 0円</p>")},
    ),
    "a link's text": (
        SLIP_PAGE,
        {SLIP_PAGE: slip_h(extra=f'<a href="/account.html">{S["inet_id"]} 様</a>')},
    ),
    "a link's title": (
        SLIP_PAGE,
        {SLIP_PAGE: slip_h(extra=f'<a href="/help.html" title="{S["pars"]} 照会">?</a>')},
    ),
    "an input's name": (
        SLIP_PAGE,
        {SLIP_PAGE: slip_h(extra=f'<input name="k_{S["subscriber_no"]}" type="text">')},
    ),
    "a frame's src": (
        SLIP_PAGE,
        {SLIP_PAGE: slip_h(extra=f'<iframe src="/frame.html?u={S["inet_id"]}"></iframe>')},
    ),
}


@pytest.mark.parametrize("echo", list(STEP_ECHOES), ids=list(STEP_ECHOES))
def test_a_step_after_the_login_that_fails_shows_its_page_and_no_credential(
    echo, D, monkeypatch, caplog
):
    """#1156, the owner's second patch: every driver step's failure, not the login's alone, ends
    with the page as it stood (its shape: the path, each input's name and ng-model, the text
    around 合計), and holds no credential, not even one the page echoes after the login, wherever
    it lands: `pat check`'s output, ``Placer.attempt``'s PatError and every exception chained to
    it, the refused line of the bet log, the timing file and the log records."""
    caplog.set_level(logging.DEBUG)
    link, pages = STEP_ECHOES[echo]
    site = after_login_site(link, pages)
    driver_class = on_fake_page(site)
    monkeypatch.setattr(pat, "PlaywrightDriver", driver_class)

    code, check_out = cli(
        "pat", "check", "--headless", "--day", DAY.isoformat(), "--venue", "NAK", "--race", "1"
    )
    clock = FakeClock(t_minus(1, 180))
    with driver_class(pat.PAT_BASE_URL, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        with pytest.raises(pat.PatError) as attempted:
            attempt_race(placer, clock, 1)

    assert code != 0 and "login ok" in check_out, check_out
    assert logged_outcomes() == ["refused"]
    assert not [p for _, p, _, _ in site.requests if p == "/purchase"]
    assert bet_log_path(DAY).is_file() and pat.timing_path(DAY).is_file()
    path = link.split("?")[0]
    shown = {"pat check": check_out, "Placer.attempt": str(attempted.value)}
    problems = []
    for where, text in shown.items():
        missing = [x for x in (SLIP_MARK, "vm.horseH") if x not in text]
        missing += [] if names_shown(text, "horse_h") else ["horse_h"]
        missing += [] if credentials_in({"": path}) or path in text else [path]
        if missing:
            problems.append(f"{where} does not show the page's {missing}")
    assert problems == [], "\n".join([*problems, *shown.values()])

    other = {"log records": caplog.text}
    other["the traceback"] = "".join(traceback.format_exception(attempted.value))
    for n, e in enumerate(every_exception(attempted.value)):
        other[f"exception {n}"] = f"{e}\n{e!r}\n{e.args!r}"
    for file in D.rglob("*"):
        if file.is_file():
            other[str(file)] = file.read_bytes().decode("utf-8", "replace")
    assert credentials_in({**shown, **other}) == []


# ---------------------------------------------------------------- the commands


def test_pat_arm_arms_the_named_day_and_no_other():
    today = datetime.now(JST).date()

    code, out = cli("pat", "arm", "--day", today.isoformat(), input="y\n")  # a prompt may ask

    assert code == 0, out
    record = json.loads(pat.arm_path(today).read_text(encoding="utf-8"))
    assert record["day"] == today.isoformat()
    end = datetime(today.year, today.month, today.day, tzinfo=JST) + timedelta(days=1)
    assert utc(record["expires_utc"]) == end.astimezone(UTC)
    assert pat.is_armed(today, now=jst(today, 12, 0))
    for other in (today - timedelta(days=1), today + timedelta(days=1)):
        assert not pat.arm_path(other).exists()
        assert not pat.is_armed(other, now=jst(other, 12, 0))
    code, _ = cli("pat", "arm", "--day", "2026-13-01", input="y\n")
    assert code != 0


def test_the_pat_commands_are_registered():
    code, out = cli("pat", "--help")
    assert code == 0, out
    for command in ("arm", "run", "check", "timing"):
        assert re.search(rf"\b{command}\b", out), command
    for command, options in (
        ("run", ("--day", "--venue")),
        ("arm", ("--day",)),
        ("timing", ("--day",)),
        ("check", ("--venue", "--race", "--horse", "--hold")),  # --hold: #1156, the owner's own
    ):
        code, out = cli("pat", command, "--help")
        assert code == 0, (command, out)
        for option in options:
            assert option in out, (command, option)
    assert inspect.signature(pat.PlaywrightDriver).parameters["headless"].default is False


# ---------------------------------------------------------------- the JRA odds page


def test_the_jra_board_reader_finds_the_page_once_then_reads_it_once_a_poll(monkeypatch):
    monkeypatch.delenv("HORSETRACK_USER_AGENT", raising=False)
    world = dbl.World({DAY: [dbl.Meeting("HSN", 12, nichi=1), dbl.Meeting("NAK", 12, nichi=1)]})
    site = dbl.JradbSite(dict(world.pages))
    fetcher = dbl.make_fetcher(site)
    race = world.race(DAY, "NAK", 11)
    win_page = world.odds_link(DAY, "NAK", 11, "winplace")
    with fetcher:
        read = pat.jra_win_board(fetcher, DAY, "NAK", 11)
        first = read()
        assert site.links() == [dbl.ODDS_MENU, world.odds_list(DAY, "NAK"), win_page]
        assert first.stamp_utc == jst(DAY, 14, 0)  # the page's 14時00分現在 on the race day
        assert dict(first.win_odds) == race.win

        scratched = min(race.win)
        moved = {h: round(odds * 1.1 + 0.1, 1) for h, odds in race.win.items()}
        cells = {h: ("取消" if h == scratched else moved[h], race.place[h]) for h in race.win}
        name = world.meeting(DAY, "NAK").name
        site.pages[win_page] = pages.win_place(DAY, name, 11, cells, state="14時05分現在")
        second = read()
        assert site.links()[3:] == [win_page]
        assert second.stamp_utc == jst(DAY, 14, 5)
        assert second.win_odds.get(scratched) is None
        priced = {h: odds for h, odds in second.win_odds.items() if odds is not None}
        assert priced == {h: moved[h] for h in race.win if h != scratched}

        read()
        assert site.links()[3:] == [win_page, win_page]
        assert all(s.served for s in site.seen)


# ---------------------------------------------------------------- nothing in the repository


def test_a_data_dir_inside_the_repository_stops_the_placer_before_the_driver(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(env, "repo_root", lambda: root)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root / "data"))
    clock = FakeClock(t_minus(1, 180))
    driver = FakeDriver(clock)

    with pytest.raises(RuntimeError):
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        attempt_race(placer, clock, 1)

    assert driver.calls == []
    assert not (root / "data").exists()


def _browser_imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if called in ("import_module", "__import__") and isinstance(node.args[0].value, str):
                names.add(node.args[0].value)
    return {n for n in names if n.split(".")[0] in ("playwright", "selenium", "pyppeteer")}


def test_only_the_placer_module_drives_a_browser():
    importers = {
        path.relative_to(SRC).as_posix() for path in SRC.rglob("*.py") if _browser_imports(path)
    }
    assert importers == {"countries/japan/bets/pat.py"}
