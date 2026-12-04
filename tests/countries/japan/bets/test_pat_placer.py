"""Ticket #1111: a light 即PAT placer, paper by default, armed Win test bets submitted on the
post - 2 board's green light, every attempt logged and timed.

Contract pinned here, module ``horsetrack.countries.japan.bets.pat`` (fake driver, fake clock,
synthetic boards; no network, no browser, no real Keychain):

- ``PatDriver``, the driver interface the placer calls, exactly: ``login(credentials)``,
  ``open_win_slip(race_id)``, ``fill(horse_no, stake_yen)``, ``reach_confirm(total_yen) -> int``
  (enters the total, reaches the confirm screen, returns the total that screen shows, in yen),
  ``submit() -> str`` (the receipt number), ``cancel()``, ``history() -> list[Purchase]``
  (投票内容照会), and ``close()``. ``PlaywrightDriver(base_url, *, headless=False)`` is the browser
  one (headed by default), a context manager. ``Purchase(race_id, pool, combination, stake_yen,
  receipt_no)``. pat_fakes.FakeDriver is the fake.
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
- ``PlacerLimits(day_cap_yen, flat_stake_yen, test_stake_yen, max_tests_per_day)``;
  ``load_placer_limits()`` reads betting.yaml (``placer_test_stake_yen: 100``,
  ``placer_max_tests_per_day: 6``, the owner's decisions of 2026-12-04), and the bet log's
  ``load_limits()`` still reads its two keys.
- ``Selection(race_id, horse_no, reason)``; ``select_test_bet(race_id, board, flag_source)``: the
  runner ``flag_source(race_id)`` names (reason ``flagged``), else the favourite, the lowest Win
  odds on ``board`` (a tie: the lower horse number; reason ``favourite``); None with no price.
- ``Placer(day, *, driver, clock, limits=None)``; ``attempt(selection, *, post_utc, read_board,
  stake_yen, test=True) -> result`` with ``.outcome`` one of ``paper`` (not armed: filled to the
  confirm screen, cancelled), ``refused`` (a guardrail failed), ``cancelled`` (no post - 2 board
  by T-0:55), ``placed`` (submitted and confirmed in the history), ``unconfirmed`` (submitted, the
  history does not show it as made: kill switch written, nothing retried). It pre-fills at once
  (login on first need, then slip, horse, stake, total, confirm screen), polls ``read_board`` at
  most once a second until a board stamped at or after post - 2 min, and submits on it, or
  cancels at post - 55 s. Guardrails, checked before the submit: armed; the stake is the test
  stake (a test bet) or the flat stake (a played bet) and the confirm screen shows it; the bet
  log's day total plus the stake within the cap; fewer than the day's max test bets submitted; no
  earlier submission of the same (race, pool, combination, decision); no kill switch.
  ``run(races, *, board_for, flag_source)`` logs in once, walks ``races`` ({race_id: post_utc})
  in post order, picks each bet at T-3 on the race's latest board, attempts it at the test stake,
  and stops after the day's max test bets or at the kill switch.
- Every attempt is a line of the day's hash-chained bet log (``bets/log.py``) with ``source:
  placer``, ``test`` and ``attempt`` (the outcome above; not ``outcome``, which ``settle_bets``
  writes); only ``placed`` and ``unconfirmed`` (money moved or may have) count toward the day's
  staked total, only ``placed`` settles as a bet, and a hand-placed record (no placer keys)
  counts and settles as before.
- ``timing_path(day)``: ``$HORSETRACK_DATA_DIR/bets/pat-timing/<day>.jsonl``, one JSON line per
  attempt: ``race_id``, ``outcome``, ``post_utc``, ``login_ok_utc``, ``slip_ready_utc``, ``polls``
  ([{``fetched_utc``, ``stamp_utc``}], every request), ``post2_seen_utc``, ``post2_stamp_utc``,
  ``submit_utc`` (the click), ``receipt_utc`` (receipt shown), ``history_utc`` (history read);
  null for a step not reached. ``timing_latencies(record)`` gives ``stamp_to_seen_s``,
  ``seen_to_submit_s``, ``submit_to_receipt_s`` and ``margin_to_close_s`` (post - 60 s less the
  receipt), None when a step is missing. ``horsetrack japan bets pat timing --day D`` prints a
  line per attempt with its race_id, outcome and those latencies to one decimal.
- ``horsetrack japan bets pat arm|run|check|timing``.
- The credentials appear in no file, log, output or exception, a driver's own error included.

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
    jst,
)

UTC = timezone.utc
REPO = Path(__file__).resolve().parents[4]
BETTING = REPO / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
SRC = REPO / "src" / "horsetrack"
DAY = date(2026, 12, 5)  # a Saturday, a development day (asserted below)
YESTERDAY, TOMORROW = DAY - timedelta(days=1), DAY + timedelta(days=1)
TEST_STAKE, MAX_TESTS = 100, 6  # the owner's decisions of 2026-12-04, asserted against betting.yaml
FLAT, CAP = 1_000, 30_000
MS = timedelta(milliseconds=1)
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
    """The ``attempt`` of each of the day's placer lines, in order."""
    return [r["attempt"] for r in placer_records(day)]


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


def make(clock: FakeClock, limits=None, **driver_kw) -> tuple[pat.Placer, FakeDriver]:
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
    limits = pat.load_placer_limits()
    assert (
        limits.day_cap_yen,
        limits.flat_stake_yen,
        limits.test_stake_yen,
        limits.max_tests_per_day,
    ) == (raw["day_cap_yen"], raw["flat_stake_yen"], TEST_STAKE, MAX_TESTS)
    assert (raw["day_cap_yen"], raw["flat_stake_yen"]) == (CAP, FLAT)
    # the manual bet log reads the same file and still gets its two limits
    assert load_limits() == Limits(day_cap_yen=CAP, flat_stake_yen=FLAT)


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

    result, boards = attempt_race(placer, clock, 3, horse=4)  # the post - 2 board comes in time

    assert result.outcome == "paper"
    assert driver.submitted == []
    assert driver.confirmed == [
        {"race_id": rid(3), "horse_no": 4, "stake_yen": TEST_STAKE, "total_yen": TEST_STAKE}
    ]
    assert len(driver.cancelled) == 1 and at_rest(driver)
    [record] = placer_records()
    assert (record["race_id"], record["pool"], record["combination"], record["stake_yen"]) == (
        rid(3),
        "WIN",
        "4",
        TEST_STAKE,
    )
    assert (record["attempt"], record["test"]) == ("paper", True)
    assert log_of().staked_yen() == 0
    [timing] = timing_records()
    assert (timing["race_id"], timing["outcome"], timing["submit_utc"]) == (rid(3), "paper", None)


# ---------------------------------------------------------------- the green light


@pytest.mark.parametrize(
    ("lag", "last_stamp_min", "placed"),
    [
        (45.0, None, True),  # the post - 2 board readable at T-1:15, the best case
        (52.0, None, True),
        (60.0, None, True),  # readable at T-1:00
        (66.0, None, False),  # readable at T-0:54, after the T-0:55 deadline
        (79.0, None, False),  # the median publication lag
        (110.0, None, False),
        (30.0, 3, False),  # the page stops at the post - 3 board
    ],
)
def test_the_post_minus_2_board_is_the_green_light_and_t_minus_55s_the_deadline(
    lag, last_stamp_min, placed
):
    arm()
    clock = FakeClock(t_minus(2, 180))
    placer, driver = make(clock)
    last = None if last_stamp_min is None else post(2) - timedelta(minutes=last_stamp_min)

    result, boards = attempt_race(placer, clock, 2, horse=3, lag=lag, last_stamp=last)

    deadline = t_minus(2, 55)
    assert boards.reads, "the race's odds page was never read"
    assert max(boards.times) <= deadline, "a request after the T-0:55 deadline"
    [record] = placer_records()
    [timing] = timing_records()
    if placed:
        seen = boards.first_seen(boards.post2)
        assert result.outcome == "placed"
        submit = driver.first("submit")
        assert seen is not None and seen <= submit.start <= deadline
        assert all(at <= seen for at in boards.times), "the page was read after the green light"
        after = [c.name for c in driver.calls if c.start >= seen]
        assert after[0] == "submit", f"after the green light: {after}"
        assert driver.submitted == [
            {"race_id": rid(2), "horse_no": 3, "stake_yen": TEST_STAKE, "total_yen": TEST_STAKE}
        ]
        assert record["attempt"] == "placed"
        assert log_of().staked_yen() == TEST_STAKE
        assert not pat.kill_switch_path(DAY).exists()
    else:
        assert result.outcome == "cancelled"
        assert driver.submitted == []
        assert len(driver.cancelled) == 1 and at_rest(driver)
        assert boards.first_seen(boards.post2) is None
        assert record["attempt"] == "cancelled"
        assert log_of().staked_yen() == 0
        assert timing["post2_seen_utc"] is None and timing["submit_utc"] is None


@pytest.mark.parametrize("read_s", [0.0, 0.4, 0.95])
@pytest.mark.parametrize("lag", [45.0, 58.0, 80.0])
def test_the_poller_never_sends_more_than_one_request_a_second(read_s, lag):
    arm()
    clock = FakeClock(t_minus(4, 180))
    placer, driver = make(clock)

    result, boards = attempt_race(placer, clock, 4, lag=lag, read_s=read_s)

    times = boards.times
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:], strict=False)]
    assert len(times) >= 2
    assert min(gaps) >= 0.999, f"two requests {min(gaps):.3f} s apart"
    if lag <= 60:  # readable before the deadline: seen within two seconds of it
        assert result.outcome == "placed"
        assert boards.first_seen(boards.post2) - boards.post2_readable <= timedelta(seconds=2)
    else:  # it kept looking until the deadline
        assert result.outcome == "cancelled"
        assert max(times) >= t_minus(4, 55) - timedelta(seconds=2) - timedelta(seconds=read_s)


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
    placer, driver = make(clock)

    result, _ = attempt_race(placer, clock, 1, stake=stake, test=test)

    assert result.outcome == outcome
    [record] = placer_records()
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
    assert attempts() == ["refused"]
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
    placer, driver = make(clock)

    got = [attempt_race(placer, clock, n, horse=n)[0].outcome for n in (1, 2)]

    assert got == outcomes
    placed = outcomes.count("placed")
    assert len(driver.submitted) == placed and at_rest(driver)
    assert log_of().staked_yen() == seeded + TEST_STAKE * placed
    assert log_of().staked_yen() <= CAP


@pytest.mark.parametrize("max_tests", [MAX_TESTS, 2])
def test_the_test_bet_past_the_days_maximum_is_refused(max_tests):
    limits = (
        None
        if max_tests == MAX_TESTS
        else pat.PlacerLimits(
            day_cap_yen=CAP, flat_stake_yen=FLAT, test_stake_yen=TEST_STAKE, max_tests_per_day=2
        )
    )
    account = Account()
    clock = FakeClock(t_minus(1, 180))
    first, first_driver = make(clock, limits, account=account)
    second, second_driver = make(clock, limits, account=account)  # a second run the same day

    outcomes = [attempt_race(first, clock, 1)[0].outcome, attempt_race(first, clock, 2)[0].outcome]
    arm()  # paper attempts before arming are not test bets
    outcomes.append(attempt_race(first, clock, 3, lag=80.0)[0].outcome)  # cancelled: not one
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
    assert attempts() == outcomes


def test_a_second_submission_with_the_same_key_is_refused():
    account = Account()
    paper_clock = FakeClock(t_minus(1, 180))
    paper, _ = make(paper_clock, account=account)
    assert attempt_race(paper, paper_clock, 1, horse=5)[0].outcome == "paper"
    arm()

    runs = []
    for horse in (5, 5, 6):  # three processes, each from race 1's T-3
        clock = FakeClock(t_minus(1, 180))
        placer, driver = make(clock, account=account)
        runs.append((attempt_race(placer, clock, 1, horse=horse)[0].outcome, driver))

    assert [outcome for outcome, _ in runs] == ["placed", "refused", "placed"]
    assert len(runs[0][1].submitted) == 1
    assert runs[1][1].submitted == [] and at_rest(runs[1][1])
    assert [b["horse_no"] for b in runs[2][1].submitted] == [6]  # another combination
    assert attempts() == ["paper", "placed", "refused", "placed"]
    assert log_of().staked_yen() == 2 * TEST_STAKE


# ---------------------------------------------------------------- the kill switch


@pytest.mark.parametrize(
    "failure",
    ["true", "missing", "other_horse", "other_stake", "other_race", "raises", "submit_raises"],
)
def test_a_submission_the_history_does_not_confirm_trips_the_kill_switch(failure):
    arm()
    account = Account()
    clock = FakeClock(t_minus(1, 180))
    kw = {"submit_raises": True} if failure == "submit_raises" else {"history_mode": failure}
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
    assert attempts() == ["unconfirmed", "refused", "refused"]
    assert log_of().staked_yen() == TEST_STAKE  # money may have moved: it counts toward the cap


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
    outcomes.append(attempt_race(placer, clock, 4, horse=5, lag=80.0)[0].outcome)
    assert outcomes == ["paper", "placed", "refused", "cancelled"]

    records = log_of().read()  # verifies the whole chain
    assert len(records) == len(bet_log_path(DAY).read_bytes().splitlines()) == 6
    assert all(r.get("source") != "placer" for r in records[:2])  # the hand-placed bets
    ours = records[2:]
    assert [r["source"] for r in ours] == ["placer"] * 4
    assert [r["attempt"] for r in ours] == outcomes
    assert [r["test"] for r in ours] == [True] * 4
    assert [(r["race_id"], r["pool"], r["combination"]) for r in ours] == [
        (rid(n), "WIN", "5") for n in (1, 2, 3, 4)
    ]
    staked = 2 * FLAT + TEST_STAKE  # the hand-placed bets and the one placed
    assert log_of().staked_yen() == staked
    check = log_of().check(TEST_STAKE)
    assert (check.staked_yen, check.remaining_yen, check.fits) == (staked, CAP - staked, True)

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


def test_the_run_picks_each_bet_on_the_latest_board_at_t_minus_3_in_post_order():
    races = {  # given out of post order
        rid(5, "HSN"): jst(DAY, 11, 0),
        rid(7, "CKY"): jst(DAY, 11, 25),
        rid(3, "NAK"): jst(DAY, 10, 35),
    }
    # the favourite up to post - 6, from post - 5 to post - 3, and from post - 2
    plan = {rid(3, "NAK"): (1, 4, 6), rid(5, "HSN"): (2, 5, 3), rid(7, "CKY"): (8, 3, 1)}
    flags = {rid(5, "HSN"): 9}

    def odds_for(race: str):
        early, middle, late = plan[race]

        def odds(stamp: datetime) -> dict[int, float]:
            k = (races[race] - stamp) / timedelta(minutes=1)
            favourite = early if k >= 6 else middle if k >= 3 else late
            return {h: 1.9 if h == favourite else 5.0 + h for h in range(1, 11)}

        return odds

    arm()
    clock = FakeClock(jst(DAY, 10, 20))
    placer, driver = make(clock)
    boards = {
        race: FakeBoards(clock, at, lag_s=45.0, odds=odds_for(race)) for race, at in races.items()
    }

    results = placer.run(races, board_for=boards.__getitem__, flag_source=flags.get)

    in_order = [rid(3, "NAK"), rid(5, "HSN"), rid(7, "CKY")]
    assert [r.outcome for r in results] == ["placed"] * 3
    assert driver.opened == in_order
    assert [(b["race_id"], b["horse_no"]) for b in driver.submitted] == [
        (rid(3, "NAK"), 4),
        (rid(5, "HSN"), 9),
        (rid(7, "CKY"), 3),
    ]
    assert [(r["race_id"], r["combination"]) for r in placer_records()] == [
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
    limits = (
        None
        if max_tests == MAX_TESTS
        else pat.PlacerLimits(
            day_cap_yen=CAP, flat_stake_yen=FLAT, test_stake_yen=TEST_STAKE, max_tests_per_day=2
        )
    )
    arm()
    clock = FakeClock(post(1) - timedelta(minutes=10))
    placer, driver = make(clock, limits)
    races = {rid(n): post(n) for n in range(1, 9)}
    boards = {race: FakeBoards(clock, at, lag_s=45.0) for race, at in races.items()}

    placer.run(races, board_for=boards.__getitem__, flag_source=lambda race_id: None)

    assert [b["race_id"] for b in driver.submitted] == [rid(n) for n in range(1, max_tests + 1)]
    assert driver.opened == [rid(n) for n in range(1, max_tests + 1)]
    assert attempts().count("placed") == max_tests
    assert log_of().staked_yen() == TEST_STAKE * max_tests


# ---------------------------------------------------------------- timing


def test_the_timing_record_carries_every_step_of_each_attempt(D):
    arm()
    clock = FakeClock(t_minus(5, 180))
    placer, driver = make(clock)

    result, boards = attempt_race(placer, clock, 5, horse=6, lag=47.0)
    late, late_boards = attempt_race(placer, clock, 6, horse=1, lag=90.0)

    assert (result.outcome, late.outcome) == ("placed", "cancelled")
    assert pat.timing_path(DAY) == D / "bets" / "pat-timing" / "2026-12-05.jsonl"
    placed, cancelled = timing_records()
    login, confirm = driver.first("login"), driver.first("reach_confirm")
    submit, history = driver.first("submit"), driver.first("history")
    assert (placed["race_id"], placed["outcome"]) == (rid(5), "placed")
    assert close(utc(placed["post_utc"]), post(5))
    assert close(utc(placed["login_ok_utc"]), login.end)
    assert close(utc(placed["slip_ready_utc"]), confirm.end)
    polls = [(utc(p["fetched_utc"]), utc(p["stamp_utc"])) for p in placed["polls"]]
    assert len(polls) == len(boards.reads)
    pairs = zip(polls, boards.reads, strict=True)
    assert all(close(a, b) and close(s, t) for (a, s), (b, t) in pairs)
    assert close(utc(placed["post2_seen_utc"]), boards.first_seen(boards.post2))
    assert close(utc(placed["post2_stamp_utc"]), boards.post2)
    assert close(utc(placed["submit_utc"]), submit.start)
    assert close(utc(placed["receipt_utc"]), submit.end)
    assert close(utc(placed["history_utc"]), history.end)

    assert (cancelled["race_id"], cancelled["outcome"]) == (rid(6), "cancelled")
    assert close(utc(cancelled["post_utc"]), post(6))
    assert close(utc(cancelled["login_ok_utc"]), login.end)  # the session's one login
    assert driver.names().count("login") == 1
    second_confirm = [c for c in driver.calls if c.name == "reach_confirm"][1]
    assert close(utc(cancelled["slip_ready_utc"]), second_confirm.end)
    assert len(cancelled["polls"]) == len(late_boards.reads)
    for name in ("post2_seen_utc", "post2_stamp_utc", "submit_utc", "receipt_utc", "history_utc"):
        assert cancelled[name] is None, name


def _timing(n: int, outcome: str, seen=None, submit=None, receipt=None) -> dict:
    stamp = post(n) - timedelta(minutes=2)

    def at(seconds):
        return None if seconds is None else (stamp + timedelta(seconds=seconds)).isoformat()

    return {
        "race_id": rid(n),
        "outcome": outcome,
        "post_utc": post(n).isoformat(),
        "login_ok_utc": (post(1) - timedelta(minutes=5)).isoformat(),
        "slip_ready_utc": (post(n) - timedelta(seconds=176)).isoformat(),
        "polls": [{"fetched_utc": at(seen), "stamp_utc": stamp.isoformat()}] if seen else [],
        "post2_seen_utc": at(seen),
        "post2_stamp_utc": stamp.isoformat() if seen is not None else None,
        "submit_utc": at(submit),
        "receipt_utc": at(receipt),
        "history_utc": at(None if receipt is None else receipt + 2.0),
    }


# race 9: seen 46.3 s after its stamp, submitted 0.5 s later, accepted 1.2 s later, 12.0 s before
# the T-1 close; race 10: 52.7, 0.9, 1.5 and 4.9; race 11: cancelled, no latency
TIMED = [
    (_timing(9, "placed", 46.3, 46.8, 48.0), (46.3, 0.5, 1.2, 12.0)),
    (_timing(10, "placed", 52.7, 53.6, 55.1), (52.7, 0.9, 1.5, 4.9)),
    (_timing(11, "cancelled"), (None, None, None, None)),
]
LATENCIES = ("stamp_to_seen_s", "seen_to_submit_s", "submit_to_receipt_s", "margin_to_close_s")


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
    outcomes.append(attempt_race(placer, clock, 5, lag=90.0)[0].outcome)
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
        ("check", ()),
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
