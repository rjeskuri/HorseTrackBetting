"""Ticket #1153: the timed late policy, replay and shadow only (owner, 2026-12-05). A race is
re-scored on every playable board that arrives, each runner flagged when the model's p clears
the projected final dividend by the frozen margin; the decision is provisional until the cutoff
D = C - M, where it is committed. The same decision loop runs a forward day live (shadow), replays
its event log and replays history. The slip and intent state machine a later activation ticket
connects to 即PAT is exercised here on a fake driver only: nothing is wired into bets/pat.py's
armed path, the owner's bet log, the arming or the Keychain.

Contract pinned here, module ``horsetrack.countries.japan.betting.timed_policy`` (``tp``). Fake
clock and fake 即PAT driver (``bets/pat_fakes.py``), synthetic boards and a feed
(``timed_policy_fakes.py``); no network, no browser, no Keychain; HORSETRACK_DATA_DIR at tmp_path.

Times and the frozen values
- ``TimedConfig(version, close_s, margin_s, margin_floor_s, fill_budget_s, edge_margin,
  payout_rate)``, frozen. C, 即PAT's close, is post - ``close_s`` (betting.yaml's
  ``placer_close_s``, as ``PlacerLimits`` reads it) unless C is injected (``close_utc``); D, the
  decision cutoff, is C - ``margin_s`` (M). ``margin_s`` below ``margin_floor_s``, or a floor that
  is not positive, raises ValueError. ``fill_budget_s``: the latency budget of one fill (a
  pre-fill or a re-fill, open slip to a checked confirm screen). ``edge_margin`` and
  ``payout_rate``: the flag's margin and Win's payout rate. ``load_timed_config()`` reads the
  shipped, versioned values: ``edge_margin`` 0.05 and ``payout_rate`` 0.8 (owner, 2026-12-05).
- An event exactly at D follows #1141's rule, inclusive: a board available at D counts; a board
  available after D never does, whenever its request started. No click starts after D.
- Playable boards: those stamped at or after post - 6 min. An earlier board feeds the money path
  only: it makes no revision and is never the decision board. There is no fixed T-11 watch.

The flag (the owner's dynamic flag)
- The forecast scores every priced runner of the board: ``(p, q_final)``, two mappings {horse:
  value}, used as given; q_final is q̂_final, the projected final crowd chance. A runner is
  flagged when p x Ô_final >= 1 + ``edge_margin`` with Ô_final = ``payout_rate`` / q̂_final,
  i.e. p / q̂_final >= (1 + edge_margin) / payout_rate (about 1.3125). The revision's ticket is
  the flagged runner with the highest p / q̂_final (a tie: the lower number); none flagged, the
  policy abstains. One ticket per race, at ``PolicySpec.stake_yen`` (the flat ¥1,000).
- Money: runner i's Win money on a board is ``pool_total_yen`` x (1/odds_i) / sum over the
  priced runners of 1/odds_j. ``money_velocity`` on board b is (M_i(b) - M_i(b')) / s and
  ``money_acceleration`` (velocity_i(b) - velocity_i(b')) / s, b' the board the selector picked
  before b (playable or not), s the stamps' gap in seconds; None or NaN without the earlier
  board(s). Both are inputs of the forecast and appear in the revision's features.

Records (frozen dataclasses)
- ``BoardObservation(race_id, pool, source, stamp_utc, odds, statuses, pool_total_yen,
  request_start_utc, response_utc, available_utc, scenario=None, scenario_version=None)``:
  ``odds`` {horse: price, None for a runner without one}, ``statuses`` {horse: status text, "SCR"
  a scratch}, ``pool_total_yen`` the Win pool's total (None unknown); ``available_utc`` when the
  board is available to the policy (live: when the session receives it, below; history: a
  scenario's simulated availability; None for a history row before one). Properties
  ``content_hash`` (from the race, pool, stamp, prices, statuses and total) and ``board_id``
  (stable across processes: two polls of one board share it; another stamp or other content,
  another id).
- ``DecisionRevision``, at least: ``revision_id``, ``race_id``, ``policy_id``, ``decision_utc``,
  ``board_id`` and ``stamp_utc`` (None without a board), ``age_s`` (decision_utc - stamp_utc in
  seconds), ``p`` and ``q_final`` (the forecast's), ``features`` ({name: {horse: value}}, with
  ``money_velocity`` and ``money_acceleration``), ``flags`` (the flagged horses), ``ticket`` (a
  horse, None for an abstention), ``committed`` (True only on the revision frozen at D), ``skip``
  (on the committed revision: None with a ticket, else ``SKIP_ABSTAIN`` or ``SKIP_NO_BOARD``),
  ``forecast`` (the forecast's ``name``) and ``config_version``. Every field is deterministic.
- ``PolicySpec(policy_id, stake_yen)`` (more fields only with defaults).
- A forecast is any callable with a ``name`` (recorded in every revision and record) taking a
  ``ForecastInput`` (``race_id``, ``board_id``, ``stamp_utc``, ``decision_utc``, ``age_s``,
  ``odds`` {horse: price} of the priced runners only, ``features`` as the revision's, ``fold``:
  the ``test_start`` of the race's fold in a history replay, None live) and returning ``(p,
  q_final)``. Until #1135 lands it is #1091's carried v2 T-6 forecast, recorded as such.
- ``PlacementIntent``, at least ``race_id``, ``policy_id``, ``horse_no``, ``stake_yen``,
  ``state`` and ``receipt_no``; ``state`` one of ``PREPARED``, ``SUBMITTING``, ``CONFIRMED``,
  ``REJECTED``, ``UNKNOWN``. ``read_intents(day)``: the day's intents in the order written,
  durable under ``$HORSETRACK_DATA_DIR`` (the policy's own, never the owner's bet log).

The decision loop (one race)
- ``DecisionLoop(race_id, post_utc, *, spec, forecast, config, close_utc=None)`` (a ``fold``
  keyword may be added for the replay); ``cutoff_utc`` (D); ``observe(obs) -> DecisionRevision |
  None``; ``commit() -> DecisionRevision``; ``revisions`` (every revision made, in order).
  Observations come in availability order.
- ``observe``: when the board #1141's selector (``board.availability``) picks among the race's Win
  observations available by ``obs.available_utc`` (and by D) is a new playable board, the
  forecast scores it and a revision is made, its ``decision_utc`` the observation's availability;
  otherwise (a repeated poll, an older stamp arriving late, a board before T-6, a board out after
  D, another race or pool, after the commit) None, and the selection never rolls back.
- ``commit``: at D the selector picks once more among the observations available by D and the
  forecast scores that board again with its age at D (also when no new board came); that revision
  is frozen (``committed``, ``decision_utc`` D). No playable board: a committed revision with no
  board and ``SKIP_NO_BOARD``.

The session (one race day, the logger's feed, one placement actor)
- ``TimedSession(day, races, *, spec, forecast, clock, config=None, driver=None, closes=None)``,
  ``races`` {race_id: post_utc}, ``closes`` an optional {race_id: C}; ``run(feed) ->
  DayResult``. The feed is the logger's: ``feed.poll(until) -> BoardObservation | None`` waits on
  the clock until ``until`` at most and returns the next observation delivered by then, else
  None. Every observation goes to its race's ``DecisionLoop``; each race commits at its D;
  ``run`` returns once every race is committed and submitted or skipped.
- A live observation (``available_utc`` None) is available to the policy when the session
  receives it: its ``available_utc``, as used and as logged, is the later of its
  ``response_utc`` and the clock at the hand-over. A board out by D but handed over after D
  decides nothing, live or in the replay (review of #1165).
- Without ``driver``: shadow. The loop runs; the slip transitions and the latency budget are
  simulated as in a replay; nothing is submitted and no intent written.
- With ``driver`` (the ``bets.pat.PatDriver`` interface, handed over logged in: the policy never
  logs in, reads a credential, arms a day or writes the owner's bet log), the policy's one
  placement actor drives it, serialised: one slip at a time, never two races' steps interleaved.
  ``run`` first reconciles the day's open intents (``SUBMITTING`` without an outcome, ``UNKNOWN``)
  against ``driver.history()``: exactly one entry of its race, Win, horse and stake that no
  confirmed intent claims gives ``CONFIRMED``; otherwise a ``SUBMITTING`` becomes ``UNKNOWN`` and
  an ``UNKNOWN`` stays. The provisional ticket is pre-filled to a checked confirm screen when a
  revision first names one; a changed ticket re-fills (and re-checks) when now +
  ``fill_budget_s`` <= D, else the slip is kept and nothing is submitted unless the committed
  ticket is the slip's (``SKIP_NO_TIME``); an abstention, or a scratch of the slip's horse,
  clears the slip at once. At D only a slip whose confirm screen showed the committed ticket is
  submitted: ``PREPARED`` then ``SUBMITTING`` durable before the click, then ``CONFIRMED`` (the
  history shows exactly one entry under its receipt of this race, Win, horse and stake),
  ``REJECTED`` (``pat.PatRejected`` at the click) or ``UNKNOWN`` (anything else). An intent of a
  race under the policy (any state but ``REJECTED``), from any process, blocks a further submit of
  that race under that policy, whatever its horse; nothing is retried.
- ``DayResult``: ``revisions`` (every revision, in order), ``commits`` {race_id: the committed
  revision}, ``skips`` {race_id: None when the committed ticket was submitted (simulated:
  accepted), else a skip code: ``SKIP_NO_BOARD``, ``SKIP_ABSTAIN``, ``SKIP_NO_TIME`` or another}
  and ``staked_yen`` (the policy's stake that day that may have moved money, from any process;
  simulated: the accepted tickets').
- Every observation, selection, revision and intent is an immutable record appended to the day's
  event log, ``event_log_path(day)`` under ``$HORSETRACK_DATA_DIR``.

Replay
- ``replay_event_log(day, *, spec, forecast, config=None) -> DayResult``: the day's logged
  observations, in their logged availability order, through the same loop with the slip
  simulated. Its revisions, commits, skips and stake equal the live run's (floats within 1e-9);
  with another forecast it gives that forecast's decisions (it re-scores; it reads no logged
  decision back).
- ``Scenario(name, kind, version, lag_s)``, ``kind`` "nominal" or "adverse": every whole board of
  a race available ``lag_s`` after its stamp. ``scenario_observations(boards, scenario)``: the
  history rows with that availability and the scenario's name and version, their ids unchanged.
- ``replay_history(boards, races, *, scenarios, forecast, spec, config, dividends, folds=(),
  cap_yen=None)``: each race under each scenario through the same loop and simulated slip; only a
  committed ticket the simulated slip held checked by D settles, at the final Win dividend
  (``dividends`` {race_id: {winning horse: yen per ¥100}}). Uncapped by default (#1162); with
  ``cap_yen`` a day cap per scenario and race day in D order (``SKIP_CAP`` past it). A race's day
  is its race_id's (JST) date; its fold the one of ``folds`` (``core.eval.folds.Fold``) whose test
  window holds that day, the same for every scenario of the race. ``.outcomes``: one
  ``ScenarioOutcome`` per race x scenario (``race_id``, ``scenario`` (its name), ``kind``,
  ``fold`` (the fold's ``test_start``, None without one), ``board_id`` (the committed board's),
  ``ticket``, ``skip``, ``stake_yen`` (0 unless settled), ``payout_yen``). Boards never mix
  across scenarios; outcomes may average.
- ``record_history_replay(replay, *, registry, family_id) -> list[str]``: registry records, at
  least one per scenario naming it and the forecast, that the Japan leaderboard
  (``research.leaderboard_backfill.legacy_rows``) reads as rows of ``family_id`` whose option id
  holds "@timed" and the scenario's name: selection ``decision_time``, n in bets, the return per
  ¥100 staked at the final dividend. Freezing the family is the caller's step.

Every value is invented.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from horsetrack.core import paths
from horsetrack.core.eval.folds import Fold
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.bets import pat
from horsetrack.countries.japan.bets.log import bet_log_path
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

# isort: split
# The module under test gets a block of its own: while it is missing, it is the import error a
# red run reports.
from horsetrack.countries.japan.betting import timed_policy as tp

# isort: split
sys.path.insert(0, str(Path(__file__).resolve().parent / "bets"))
from pat_fakes import SECRETS, SERVICES, Account, FakeClock, FakeKeychain, jst  # noqa: E402
from timed_policy_fakes import (  # noqa: E402
    FORECAST,
    FakeFeed,
    HandOverFeed,
    RatioForecast,
    RecordingDriver,
    TargetForecast,
    board,
    logged_in,
    restore,
    snapshot,
)

UTC = timezone.utc
REPO = Path(__file__).resolve().parents[3]
BETTING = REPO / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
DAY = date(2026, 12, 5)  # a Saturday, a development day (the placer tests' day)
POLICY = "timed-synthetic-v1"
FAMILY = "japan-timed-synthetic-v1"
VERSION = "timed-test-1"
CLOSE_S, MARGIN_S, FLOOR_S, BUDGET_S = 60, 20, 15, 5.0
EDGE, PAYOUT = 0.05, 0.8  # the owner's margin and Win's payout rate (2026-12-05)
FLAT = 1_000
TOL = 1e-9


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
    """A Keychain with the four invented secrets, so a read would be seen, never served for real."""
    fake = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch):
    """The policy waits through its clock and its feed: a real sleep of a second fails the test."""
    real = time.sleep

    def sleep(seconds: float) -> None:
        if seconds >= 1:
            raise AssertionError(f"time.sleep({seconds}): the policy must wait on its clock")
        real(seconds)

    monkeypatch.setattr(time, "sleep", sleep)


def secs(seconds: float) -> timedelta:
    return timedelta(seconds=seconds)


def config(**changes) -> tp.TimedConfig:
    values = {
        "version": VERSION,
        "close_s": CLOSE_S,
        "margin_s": MARGIN_S,
        "margin_floor_s": FLOOR_S,
        "fill_budget_s": BUDGET_S,
        "edge_margin": EDGE,
        "payout_rate": PAYOUT,
    }
    values.update(changes)
    return tp.TimedConfig(**values)


def spec(**changes) -> tp.PolicySpec:
    values = {"policy_id": POLICY, "stake_yen": FLAT}
    values.update(changes)
    return tp.PolicySpec(**values)


def post(n: int, day: date = DAY) -> datetime:
    """Race n: 10:05 JST, then every 30 minutes."""
    return jst(day, 10, 5) + timedelta(minutes=30 * (n - 1))


def rid(n: int, venue: str = "NAK", day: date = DAY) -> str:
    return f"jra:{day.isoformat()}:{venue}:{n:02d}"


def cut(post_utc: datetime, margin_s: float = MARGIN_S, close_s: float = CLOSE_S) -> datetime:
    """D: post less the close less the margin."""
    return post_utc - secs(close_s + margin_s)


def stamp(post_utc: datetime, k: int) -> datetime:
    """The stamp of the post - k min board."""
    return post_utc - timedelta(minutes=k)


def loop_for(race_id: str, post_utc: datetime, forecast, cfg=None, **kwargs) -> tp.DecisionLoop:
    return tp.DecisionLoop(
        race_id, post_utc, spec=spec(), forecast=forecast, config=cfg or config(), **kwargs
    )


def run_session(races, observations, forecast, *, clock, driver=None, cfg=None):
    session = tp.TimedSession(
        DAY,
        races,
        spec=spec(),
        forecast=forecast,
        clock=clock,
        config=cfg or config(),
        driver=driver,
    )
    return session.run(FakeFeed(clock, observations))


def at_rest(driver) -> bool:
    """No slip is left open, let alone on the confirm screen."""
    return driver.state in ("out", "menu")


def placed(driver) -> list[tuple[str, int]]:
    return [(race, horse) for race, horse, _, _ in driver.submits()]


def fills_of(driver, horse: int) -> list:
    return [c for c in driver.calls if c.name == "fill" and c.args[0] == horse]


def states(race_id: str) -> list[str]:
    return [i.state for i in tp.read_intents(DAY) if i.race_id == race_id]


def missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def same(a, b) -> bool:
    """Equal, floats within TOL, recursively through mappings, sequences and dataclasses."""
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=TOL, abs_tol=TOL)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        if type(a) is not type(b):
            return False
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    return a == b


def assert_same_day(live, replay) -> None:
    assert len(replay.revisions) == len(live.revisions), "a different number of revisions"
    for n, (want, got) in enumerate(zip(live.revisions, replay.revisions, strict=True)):
        assert same(want, got), f"revision {n} differs:\n live   {want}\n replay {got}"
    assert set(replay.commits) == set(live.commits)
    for race_id, want in live.commits.items():
        assert same(want, replay.commits[race_id]), f"{race_id}: the committed revision differs"
    assert dict(replay.skips) == dict(live.skips)
    assert replay.staked_yen == live.staked_yen


# ---------------------------------------------------------------- times and the frozen values


def test_the_shipped_config_freezes_the_margin_and_the_flag_with_a_version():
    cfg = tp.load_timed_config()
    raw = yaml.safe_load(BETTING.read_text(encoding="utf-8"))
    assert isinstance(cfg.version, str) and cfg.version.strip()
    assert cfg.close_s == raw["placer_close_s"] == pat.load_placer_limits().close_s
    assert cfg.margin_floor_s > 0
    assert cfg.margin_s >= cfg.margin_floor_s
    assert cfg.fill_budget_s > 0
    assert cfg.edge_margin == pytest.approx(0.05)  # the owner's target edge, 2026-12-05
    assert cfg.payout_rate == pytest.approx(0.8)  # Win pays 80%


@pytest.mark.parametrize("margin_s, floor_s", [(10, 15), (0, 5), (19, 20), (20, 0)])
def test_a_margin_below_its_floor_or_a_floor_that_is_not_positive_is_refused(margin_s, floor_s):
    with pytest.raises(ValueError):
        config(margin_s=margin_s, margin_floor_s=floor_s)


@pytest.mark.parametrize(
    "close_s, margin_s, hour, minute",
    [(60, 20, 10, 5), (60, 45, 15, 40), (90, 30, 12, 0), (60, 15, 9, 50)],
)
def test_the_cutoff_is_the_close_less_the_margin_and_the_close_can_be_injected(
    close_s, margin_s, hour, minute
):
    cfg = config(close_s=close_s, margin_s=margin_s, margin_floor_s=min(margin_s, FLOOR_S))
    at = jst(DAY, hour, minute)
    loop = loop_for(rid(1), at, TargetForecast({}), cfg=cfg)
    assert loop.cutoff_utc == at - secs(close_s + margin_s)
    close = at - secs(close_s + 37)  # a close read elsewhere (#1158), injected
    injected = loop_for(rid(1), at, TargetForecast({}), cfg=cfg, close_utc=close)
    assert injected.cutoff_utc == close - secs(margin_s)


# ---------------------------------------------------------------- the flag


@pytest.mark.parametrize(
    "edge, payout, ratios, flags, ticket",
    [
        (0.05, 0.80, {1: 1.32, 2: 1.30, 3: 1.26, 4: 0.9}, {1}, 1),  # 1.3125 to clear
        (0.00, 0.80, {1: 1.32, 2: 1.30, 3: 1.26, 4: 0.9}, {1, 2, 3}, 1),  # break-even 1.25
        (0.10, 0.80, {1: 1.32, 2: 1.30, 3: 1.26, 4: 0.9}, set(), None),  # 1.375 to clear
        (0.05, 0.75, {5: 1.42, 2: 1.38, 3: 1.32}, {5}, 5),  # 1.4 to clear
        (0.05, 0.80, {2: 1.5, 6: 2.0, 7: 1.4}, {2, 6, 7}, 6),  # the highest ratio
        (0.05, 0.80, {6: 1.5, 3: 1.5}, {3, 6}, 3),  # a tie: the lower number
    ],
)
def test_a_runner_is_flagged_when_p_times_the_projected_final_dividend_clears_one_plus_the_margin(
    edge, payout, ratios, flags, ticket
):
    race, at = rid(6), post(6)
    d = cut(at)
    only = board(race, stamp(at, 4), d - secs(60))
    loop = loop_for(
        race, at, RatioForecast(ratios), cfg=config(edge_margin=edge, payout_rate=payout)
    )
    made = loop.observe(only)
    assert made is not None
    assert set(made.flags) == flags and made.ticket == ticket
    final = loop.commit()
    assert set(final.flags) == flags and final.ticket == ticket
    assert final.skip == (None if ticket is not None else tp.SKIP_ABSTAIN)
    assert set(final.q_final) == set(range(1, 9))
    for horse, ratio in ratios.items():
        assert final.p[horse] / final.q_final[horse] == pytest.approx(ratio)


def test_money_velocity_and_acceleration_are_inputs_of_each_revision():
    race, at = rid(8), post(8)
    d = cut(at)
    rows = [  # (k, pool total, odds); the post - 8 board is not playable but starts the path
        (8, 4_000_000.0, {h: 8.0 for h in range(1, 9)}),
        (6, 5_200_000.0, {1: 4.0, **{h: 8.0 for h in range(2, 9)}}),
        (4, 6_100_000.0, {1: 3.0, 2: 6.0, **{h: 9.0 for h in range(3, 9)}}),
        (3, 6_600_000.0, {1: 2.5, 2: 6.0, 3: 12.0, **{h: 10.0 for h in range(4, 9)}}),
    ]
    boards = [
        board(race, stamp(at, k), stamp(at, k) + secs(45), odds=o, total=t) for k, t, o in rows
    ]
    forecast = TargetForecast({(race, stamp(at, k)): 1 for k, _, _ in rows})
    loop = loop_for(race, at, forecast)

    def money(total, odds):
        inv = {h: 1.0 / o for h, o in odds.items()}
        return {h: total * v / sum(inv.values()) for h, v in inv.items()}

    m = [money(t, o) for _, t, o in rows]
    gaps = [None, 120.0, 120.0, 60.0]
    vel = [None] + [{h: (m[i][h] - m[i - 1][h]) / gaps[i] for h in m[i]} for i in (1, 2, 3)]
    acc = [None, None] + [{h: (vel[i][h] - vel[i - 1][h]) / gaps[i] for h in m[i]} for i in (2, 3)]

    assert loop.observe(boards[0]) is None, "a board stamped before T-6 is not playable"
    made = [loop.observe(b) for b in boards[1:]]
    final = loop.commit()
    assert all(r is not None for r in made)
    assert final.decision_utc == d and final.board_id == boards[-1].board_id
    for i, revision in zip((1, 2, 3, 3), [*made, final], strict=True):
        speed = revision.features["money_velocity"]
        change = revision.features["money_acceleration"]
        for horse in range(1, 9):
            want_speed = pytest.approx(vel[i][horse], rel=1e-6, abs=1e-6)
            assert speed[horse] == want_speed, (i, horse)
            if acc[i] is None:
                assert missing(change.get(horse)), (i, horse)
            else:
                want_change = pytest.approx(acc[i][horse], rel=1e-6, abs=1e-6)
                assert change[horse] == want_change, (i, horse)
    # the forecast read them: its inputs on the playable boards carry the same features
    calls = [c for c in forecast.calls if c.stamp_utc >= stamp(at, 6)]
    for call, revision in zip(calls, [*made, final], strict=True):
        assert call.board_id == revision.board_id
        assert same(
            dict(call.features["money_velocity"]), dict(revision.features["money_velocity"])
        )


# ---------------------------------------------------------------- the decision loop


@pytest.mark.parametrize("margin_s", [20, 35, 50])
@pytest.mark.parametrize("hour, minute", [(10, 5), (15, 45)])
def test_boards_arriving_at_d_minus_1s_and_d_plus_1s_the_first_is_used_the_second_never(
    margin_s, hour, minute
):
    cfg = config(margin_s=margin_s)
    race, at = rid(11), jst(DAY, hour, minute)
    d = cut(at, margin_s)
    early = board(race, stamp(at, 6), d - secs(90))
    first = board(race, stamp(at, 3), d - secs(1))
    second = board(race, stamp(at, 2), d + secs(1))
    targets = {early.stamp_utc: 2, first.stamp_utc: 5, second.stamp_utc: 7}
    forecast = TargetForecast({(race, s): h for s, h in targets.items()})
    loop = loop_for(race, at, forecast, cfg=cfg)

    made = loop.observe(early)
    assert made is not None and made.board_id == early.board_id and made.ticket == 2
    made = loop.observe(first)
    assert made is not None and made.board_id == first.board_id and made.ticket == 5
    assert made.decision_utc == first.available_utc and not made.committed
    assert loop.observe(second) is None
    final = loop.commit()

    assert final.committed and final.decision_utc == d
    assert final.board_id == first.board_id and final.stamp_utc == first.stamp_utc
    assert final.ticket == 5 and final.skip is None
    assert final.age_s == pytest.approx((d - first.stamp_utc).total_seconds())
    assert final.forecast == FORECAST and final.config_version == VERSION
    assert final.policy_id == POLICY
    # scored once more at D, on the same board with its age at D; live has no fold
    last = forecast.calls[-1]
    assert last.decision_utc == d and last.board_id == first.board_id and last.fold is None
    assert last.age_s == pytest.approx((d - first.stamp_utc).total_seconds())
    # the board out after D reached neither a revision nor the forecast
    assert all(r.board_id != second.board_id for r in loop.revisions)
    assert all(c.board_id != second.board_id for c in forecast.calls)
    assert loop.revisions[-1] == final and sum(r.committed for r in loop.revisions) == 1


@pytest.mark.parametrize(
    "response_s, used", [(-0.5, True), (0.0, True), (0.001, False), (0.5, False), (4.0, False)]
)
def test_a_request_started_before_d_supplies_a_board_only_when_its_response_is_out_by_d(
    response_s, used
):
    race, at = rid(3), post(3)
    d = cut(at)
    earlier = board(race, stamp(at, 4), d - secs(60))
    back = d + secs(response_s)
    late = board(race, stamp(at, 3), back, request_start_utc=d - secs(3), response_utc=back)
    forecast = TargetForecast({(race, earlier.stamp_utc): 3, (race, late.stamp_utc): 6})
    loop = loop_for(race, at, forecast)
    loop.observe(earlier)
    loop.observe(late)
    final = loop.commit()
    expected = late if used else earlier
    assert final.board_id == expected.board_id
    assert final.ticket == (6 if used else 3)
    assert final.decision_utc == d
    if not used:
        assert all(r.board_id != late.board_id for r in loop.revisions)


@pytest.mark.parametrize("k_new, k_old", [(3, 4), (3, 6), (2, 5), (4, 6)])
def test_an_older_stamp_arriving_after_a_newer_one_never_rolls_the_selection_back(k_new, k_old):
    race, at = rid(5), post(5)
    d = cut(at)
    newer = board(race, stamp(at, k_new), d - secs(40))
    older = board(race, stamp(at, k_old), d - secs(20))  # its response came late
    repeat = board(race, stamp(at, k_new), d - secs(10))  # the newer board polled again
    forecast = TargetForecast({(race, newer.stamp_utc): 4, (race, older.stamp_utc): 2})
    loop = loop_for(race, at, forecast)

    made = loop.observe(newer)
    assert made is not None and made.board_id == newer.board_id and made.ticket == 4
    assert loop.observe(older) is None
    assert repeat.board_id == newer.board_id
    assert loop.observe(repeat) is None
    final = loop.commit()

    assert final.board_id == newer.board_id and final.ticket == 4
    assert all(r.board_id != older.board_id for r in loop.revisions)
    assert all(c.stamp_utc != older.stamp_utc for c in forecast.calls)
    stamps = [r.stamp_utc for r in loop.revisions]
    assert stamps == sorted(stamps)


def test_each_new_playable_board_makes_one_revision_and_the_cutoff_scores_once_more():
    race, at = rid(7), post(7)
    d = cut(at)
    ks = (8, 7, 6, 5, 4, 3)
    picks = (4, 4, 1, None, 3, 2)
    firsts = [board(race, stamp(at, k), stamp(at, k) + secs(45)) for k in ks]
    polls = [board(race, stamp(at, k), stamp(at, k) + secs(55)) for k in ks]  # each polled again
    forecast = TargetForecast({(race, o.stamp_utc): h for o, h in zip(firsts, picks, strict=True)})
    loop = loop_for(race, at, forecast)

    made = []
    for first, again in zip(firsts, polls, strict=True):
        made.append(loop.observe(first))
        assert loop.observe(again) is None, "a repeated poll of one board made a revision"
    assert made[:2] == [None, None], "a board stamped before T-6 made a revision"
    made = made[2:]
    playable = firsts[2:]
    assert all(r is not None for r in made)
    assert [r.board_id for r in made] == [o.board_id for o in playable]
    assert len({o.board_id for o in firsts}) == len(firsts)
    assert [r.ticket for r in made] == list(picks[2:])
    assert [r.decision_utc for r in made] == [o.available_utc for o in playable]
    for r, o in zip(made, playable, strict=True):
        assert r.age_s == pytest.approx((o.available_utc - o.stamp_utc).total_seconds())
        assert set(r.p) <= set(o.odds) and r.forecast == FORECAST

    final = loop.commit()  # no new board since post - 3 min's, still scored again at D
    assert final.board_id == playable[-1].board_id and final.ticket == 2
    assert final.decision_utc == d
    assert final.age_s == pytest.approx((d - playable[-1].stamp_utc).total_seconds())
    assert len(loop.revisions) == len(playable) + 1
    assert len({r.revision_id for r in loop.revisions}) == len(loop.revisions)
    assert loop.observe(board(race, stamp(at, 2), d)) is None, "a board after the commit"

    # the records are immutable; content, not the poll, names a board
    with pytest.raises(dataclasses.FrozenInstanceError):
        final.ticket = 9
    with pytest.raises(dataclasses.FrozenInstanceError):
        firsts[0].available_utc = d
    other = board(race, stamp(at, 3), d - secs(30), odds={h: 8.0 + h for h in range(1, 9)})
    assert other.content_hash != firsts[-1].content_hash and other.board_id != firsts[-1].board_id


@pytest.mark.parametrize("ks", [(), (9, 8, 7), (12,)])
def test_a_race_without_a_playable_board_by_d_commits_no_board(ks):
    race, at = rid(2), post(2)
    d = cut(at)
    loop = loop_for(race, at, TargetForecast({(race, stamp(at, k)): 3 for k in (*ks, 3)}))
    for k in ks:  # boards before T-6: the money path only
        assert loop.observe(board(race, stamp(at, k), stamp(at, k) + secs(45))) is None
    assert loop.observe(board(race, stamp(at, 3), d + secs(2))) is None  # out after D
    final = loop.commit()
    assert final.committed and final.board_id is None and final.ticket is None
    assert final.skip == tp.SKIP_NO_BOARD and final.decision_utc == d


# ---------------------------------------------------------------- the slip and intent machine


@pytest.mark.parametrize("offset_s, used", [(-1.0, True), (0.0, True), (1.0, False)])
def test_in_a_session_a_board_out_by_d_decides_and_one_out_after_d_is_never_read(offset_s, used):
    race, at = rid(1), post(1)
    d = cut(at)
    early = board(race, stamp(at, 5), d - secs(120))
    last = board(race, stamp(at, 3), d + secs(offset_s))
    forecast = TargetForecast({(race, early.stamp_utc): 4, (race, last.stamp_utc): 4})
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock))
    result = run_session({race: at}, [early, last], forecast, clock=clock, driver=driver)

    commit = result.commits[race]
    assert commit.committed and commit.ticket == 4
    assert commit.board_id == (last.board_id if used else early.board_id)
    if not used:
        assert all(r.board_id != last.board_id for r in result.revisions)
        assert all(c.board_id != last.board_id for c in forecast.calls)
    [(got_race, horse, click, shown)] = driver.submits()
    assert (got_race, horse) == (race, 4) and click <= d
    assert shown.race_id == race and shown.horse_no == 4
    assert result.skips[race] is None
    assert states(race) == [tp.PREPARED, tp.SUBMITTING, tp.CONFIRMED]
    assert [i.horse_no for i in tp.read_intents(DAY)] == [4, 4, 4]
    assert all(i.stake_yen == FLAT and i.policy_id == POLICY for i in tp.read_intents(DAY))
    assert tp.read_intents(DAY)[-1].receipt_no == "R0001"
    assert result.staked_yen == FLAT
    assert at_rest(driver)


@pytest.mark.parametrize(
    "before_d, refilled",
    [(60.0, True), (BUDGET_S, True), (BUDGET_S - 0.5, False), (0.5, False)],
)
def test_a_changed_ticket_after_prefill_refills_when_time_allows_and_skips_otherwise(
    before_d, refilled
):
    race, at = rid(2), post(2)
    d = cut(at)
    first = board(race, stamp(at, 5), d - secs(150))
    changed = board(race, stamp(at, 3), d - secs(before_d))
    forecast = TargetForecast({(race, first.stamp_utc): 5, (race, changed.stamp_utc): 3})
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock))
    result = run_session({race: at}, [first, changed], forecast, clock=clock, driver=driver)

    assert fills_of(driver, 5), "the provisional ticket was never pre-filled"
    assert fills_of(driver, 5)[0].start < changed.available_utc
    assert result.commits[race].ticket == 3
    assert result.commits[race].board_id == changed.board_id
    if refilled:
        assert fills_of(driver, 3) and fills_of(driver, 3)[0].start >= changed.available_utc
        [(got_race, horse, click, shown)] = driver.submits()
        assert (got_race, horse) == (race, 3) and click <= d
        assert shown.horse_no == 3
        assert result.skips[race] is None
        assert states(race) == [tp.PREPARED, tp.SUBMITTING, tp.CONFIRMED]
    else:
        assert fills_of(driver, 3) == [], "a re-fill started that could not end by D"
        assert driver.submitted == [], "the obsolete slip was submitted"
        assert result.skips[race] == tp.SKIP_NO_TIME
        assert states(race) == [] and result.staked_yen == 0
    assert all(s.get("horse_no") != 5 for s in driver.submitted)
    assert at_rest(driver)


@pytest.mark.parametrize(
    "scratched, pick_after, before_d, skip",
    [
        ((5,), None, 60.0, "abstain"),  # scratched, and the policy abstains
        ((5,), 3, 60.0, None),  # scratched, the policy flags another runner in time
        ((), None, 60.0, "abstain"),  # no scratch: an abstention alone clears the slip
        ((5,), 3, 0.5, "no_time"),  # scratched too late to fill another
    ],
)
def test_a_scratch_or_an_abstention_after_prefill_clears_the_slip(
    scratched, pick_after, before_d, skip
):
    race, at = rid(3), post(3)
    d = cut(at)
    first = board(race, stamp(at, 5), d - secs(150))
    news = board(race, stamp(at, 3), d - secs(before_d), scratched=scratched)
    forecast = TargetForecast({(race, first.stamp_utc): 5, (race, news.stamp_utc): pick_after})
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock))
    result = run_session({race: at}, [first, news], forecast, clock=clock, driver=driver)

    assert fills_of(driver, 5), "the provisional ticket was never pre-filled"
    cleared = [
        c
        for c in driver.calls
        if c.name == "cancel" and news.available_utc <= c.start <= news.available_utc + secs(1)
    ]
    assert cleared, "the slip was not cleared when the board came"
    assert any(s.get("horse_no") == 5 for s in driver.cancelled)
    assert all(h != 5 for _, h in placed(driver)), "the scratched or dropped horse was submitted"
    assert result.commits[race].ticket == pick_after
    if skip is None:
        assert placed(driver) == [(race, pick_after)]
        assert result.skips[race] is None
    else:
        assert driver.submitted == [] and states(race) == []
        want = tp.SKIP_ABSTAIN if skip == "abstain" else tp.SKIP_NO_TIME
        assert result.skips[race] == want
    assert at_rest(driver)


@pytest.mark.parametrize("bad_screen", [0, 1])
def test_a_slip_whose_confirm_screen_is_not_the_committed_ticket_is_never_submitted(bad_screen):
    race, at = rid(4), post(4)
    d = cut(at)
    first = board(race, stamp(at, 5), d - secs(150))
    changed = board(race, stamp(at, 4), d - secs(60))
    forecast = TargetForecast({(race, first.stamp_utc): 5, (race, changed.stamp_utc): 3})
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock, confirm_shows={bad_screen: {"horse_no": 6}}))
    result = run_session({race: at}, [first, changed], forecast, clock=clock, driver=driver)

    assert driver.shown[bad_screen].horse_no == 6
    for got_race, horse, click, shown in driver.submits():
        assert (got_race, horse) == (race, 3) and click <= d
        assert shown.horse_no == 3 and shown.race_id == race, "an unchecked slip was submitted"
    assert result.commits[race].ticket == 3
    assert (result.skips[race] is None) == bool(driver.submitted)
    assert at_rest(driver)


@pytest.mark.parametrize("seed", [3, 17, 29, 41])
def test_no_obsolete_slip_is_ever_submitted(seed, keychain):
    """Five races, each with boards whose pick changes at random times around its D, some polled
    twice, some older stamps arriving late, some stamped before T-6: whatever happens, a submitted
    slip is the race's committed ticket on the newest playable board out by D, its confirm screen
    showed it, and its click started by D; a final board out 15 s before D is always submitted."""
    rng = random.Random(seed)
    races = {rid(n): post(n) for n in range(1, 6)}
    observations, targets = [], {}
    for race, at in races.items():
        for k in range(rng.randint(5, 8), 2, -1):
            s = stamp(at, k)
            lag = rng.uniform(30.0, 110.0)
            observations.append(board(race, s, s + secs(lag)))
            if rng.random() < 0.3:
                observations.append(board(race, s, s + secs(lag + rng.uniform(1.0, 20.0))))
            targets[(race, s)] = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, None])
    forecast = TargetForecast(targets)
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock))
    result = run_session(races, observations, forecast, clock=clock, driver=driver)

    for race, at in races.items():
        d = cut(at)
        out = [
            o
            for o in observations
            if o.race_id == race and o.available_utc <= d and o.stamp_utc >= stamp(at, 6)
        ]
        newest = max(o.stamp_utc for o in out)
        chosen = next(o for o in out if o.stamp_utc == newest)
        ticket = targets[(race, newest)]
        commit = result.commits[race]
        mine = [x for x in driver.submits() if x[0] == race]
        assert commit.board_id == chosen.board_id and commit.ticket == ticket
        assert len(mine) <= 1, "one race submitted twice"
        for _, horse, click, shown in mine:
            assert horse == ticket, f"{race}: submitted {horse}, committed {ticket}"
            assert click <= d, f"{race}: clicked after D"
            assert shown.race_id == race and shown.horse_no == horse
        if ticket is None:
            assert not mine
        seen = min(o.available_utc for o in out if o.stamp_utc == newest)
        if ticket is not None and seen <= d - secs(15):
            assert mine, f"{race}: a ticket settled 15 s before D was not submitted"
        assert (result.skips[race] is None) == bool(mine)
    assert result.staked_yen == FLAT * len(driver.submitted)
    assert not bet_log_path(DAY).exists(), "the policy wrote the owner's bet log"
    assert keychain.calls == [], "the policy read the Keychain"
    assert at_rest(driver)


@pytest.mark.parametrize("gap_s", [60, 10])
def test_two_overlapping_races_keep_one_serialised_placement_actor(gap_s):
    first_race, second_race = rid(1, "NAK"), rid(1, "HSN")
    first_post = post(1)
    second_post = first_post + secs(gap_s)
    d1, d2 = cut(first_post), cut(second_post)
    # page clocks are whole minutes: the second race's boards are stamped on the first's minutes
    observations = [
        board(first_race, stamp(first_post, 5), d1 - secs(120)),
        board(second_race, stamp(first_post, 5), d2 - secs(100)),  # first's slip is held
        board(second_race, stamp(first_post, 3), d1 + secs(1)),  # while first's click runs
    ]
    forecast = TargetForecast(
        {
            (first_race, stamp(first_post, 5)): 5,
            (second_race, stamp(first_post, 5)): 7,
            (second_race, stamp(first_post, 3)): 2,
        }
    )
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock))
    races = {first_race: first_post, second_race: second_post}
    result = run_session(races, observations, forecast, clock=clock, driver=driver)

    submits = driver.submits()
    assert [(race, horse) for race, horse, _, _ in submits] == [(first_race, 5), (second_race, 2)]
    for race, horse, click, shown in submits:
        assert click <= (d1 if race == first_race else d2)
        assert (shown.race_id, shown.horse_no) == (race, horse)
    assert result.skips == {first_race: None, second_race: None}
    calls = driver.calls
    steps = zip(calls, calls[1:], strict=False)
    assert all(b.start >= a.end for a, b in steps), "two driver steps overlapped"
    assert at_rest(driver)


@pytest.mark.parametrize("history_after", ["true", "missing"])
@pytest.mark.parametrize("horse_after", [5, 3])
@pytest.mark.parametrize("left_open", ["submitting", "unknown"])
def test_death_in_submitting_or_an_unknown_intent_blocks_a_second_submit_until_reconciled(
    D, left_open, horse_after, history_after
):
    first_race, second_race = rid(1), rid(2)
    first_post, second_post = post(1), post(2)
    account = Account()
    at_click: list[dict] = []
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(
        RecordingDriver(
            clock,
            account=account,
            history_mode="missing" if left_open == "unknown" else "true",
            on_submit=lambda: at_click.append(snapshot(D)),
        )
    )
    early = board(first_race, stamp(first_post, 5), cut(first_post) - secs(120))
    forecast = TargetForecast({(first_race, early.stamp_utc): 5})
    run_session({first_race: first_post}, [early], forecast, clock=clock, driver=driver)
    assert placed(driver) == [(first_race, 5)] and len(at_click) == 1
    if left_open == "submitting":
        restore(D, at_click[0])  # the process died at the click: nothing after it was written
        assert states(first_race) == [tp.PREPARED, tp.SUBMITTING], "no durable intent at the click"
    else:  # the click went through; the history did not show it
        assert states(first_race) == [tp.PREPARED, tp.SUBMITTING, tp.UNKNOWN]
    held = tp.read_intents(DAY)[-1]
    assert (held.race_id, held.horse_no, held.stake_yen, held.policy_id) == (
        first_race,
        5,
        FLAT,
        POLICY,
    )

    # a new process, restarted a minute before race 1's cutoff, on the same account
    clock2 = FakeClock(cut(first_post) - secs(60))
    driver2 = logged_in(RecordingDriver(clock2, account=account, history_mode=history_after))
    again = board(first_race, stamp(first_post, 4), cut(first_post) - secs(50))
    other = board(second_race, stamp(second_post, 5), cut(second_post) - secs(120))
    forecast2 = TargetForecast(
        {(first_race, again.stamp_utc): horse_after, (second_race, other.stamp_utc): 4}
    )
    races = {first_race: first_post, second_race: second_post}
    result = run_session(races, [again, other], forecast2, clock=clock2, driver=driver2)

    assert result.commits[first_race].ticket == horse_after  # decided again ...
    assert [x for x in placed(driver2) if x[0] == first_race] == [], "a second submit"
    assert [p.race_id for p in account.purchases].count(first_race) == 1
    assert placed(driver2) == [(second_race, 4)], "the block reached another decision"
    after = states(first_race)
    assert after.count(tp.PREPARED) == 1 and after.count(tp.SUBMITTING) == 1
    # reconciled first, before anything else is placed: confirmed when the history shows it;
    # otherwise unknown, and still reserved
    intents = tp.read_intents(DAY)
    second_from = next(n for n, i in enumerate(intents) if i.race_id == second_race)
    at_start = [i.state for i in intents[:second_from] if i.race_id == first_race]
    assert at_start[-1] == (tp.CONFIRMED if history_after == "true" else tp.UNKNOWN)
    if history_after == "true":
        assert after[-1] == tp.CONFIRMED
    assert result.staked_yen == 2 * FLAT
    assert at_rest(driver2)


def test_the_policy_reaches_no_account_and_the_placer_does_not_call_it():
    """Replay and shadow only (owner, 2026-12-05): the policy names no part of the armed path, and
    the placer names nothing of the policy."""
    forbidden = {
        "Placer",
        "PlaywrightDriver",
        "sync_playwright",
        "read_credentials",
        "arm_day",
        "is_armed",
        "BetLog",
        "bet_log_path",
    }
    tree = ast.parse(Path(tp.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.update({node.name, node.name.split(".")[-1]})
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    assert not names & forbidden, f"the timed policy names {sorted(names & forbidden)}"
    assert not any(n.startswith("playwright") or n.endswith("bets.log") for n in names)
    placer = ast.parse(Path(pat.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(placer)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module or "" for node in ast.walk(placer) if isinstance(node, ast.ImportFrom)}
    assert not any("timed_policy" in name for name in imported)


# ---------------------------------------------------------------- one feed, replayed


def forward_day():
    """A logged forward day, six races at NAK, and the boards the logger delivered:
    1: pre-filled 5, re-filled 3 at D - 60 s, a pick of 8 at D - 0.5 s (no time); one board polled
       twice;
    2: picks 2 at D - 150 s; an older stamp's response at D - 30 s; a board out at D + 1 s;
    3: abstains; 4: picks 1; 5: picks 7; 6: no board.
    ``main`` is the logged forecast's picks, ``alt`` another forecast's."""
    races = {rid(n): post(n) for n in range(1, 7)}
    rows = [  # (race n, k, seconds before D, main pick, alt pick)
        (1, 6, 180.0, 5, 5),
        (1, 5, 120.0, 5, 5),
        (1, 5, 110.0, 5, 5),  # the post - 5 board polled again
        (1, 4, 60.0, 3, 5),
        (1, 3, 0.5, 8, 5),
        (2, 5, 150.0, 2, 2),
        (2, 6, 30.0, 6, 6),  # an older stamp, out late
        (2, 3, -1.0, 4, 4),  # out after D
        (3, 5, 100.0, None, 4),
        (4, 4, 90.0, 1, None),
        (5, 4, 90.0, 7, 7),
    ]
    observations, main, alt = [], {}, {}
    for n, k, before_d, pick, other in rows:
        at = post(n)
        total = 900_000.0 + 50_000.0 * k  # the pool grows toward the post
        observations.append(board(rid(n), stamp(at, k), cut(at) - secs(before_d), total=total))
        main[(rid(n), stamp(at, k))] = pick
        alt[(rid(n), stamp(at, k))] = other
    return races, observations, main, alt


FORWARD_TICKETS = {1: 8, 2: 2, 3: None, 4: 1, 5: 7, 6: None}
FORWARD_BOARDS = {1: 3, 2: 5, 3: 5, 4: 4, 5: 4, 6: None}  # the committed board's k


def forward_skips():
    return {
        rid(1): tp.SKIP_NO_TIME,
        rid(2): None,
        rid(3): tp.SKIP_ABSTAIN,
        rid(4): None,
        rid(5): None,
        rid(6): tp.SKIP_NO_BOARD,
    }


def check_forward_commits(result, observations) -> None:
    ids = {(o.race_id, o.stamp_utc): o.board_id for o in observations}
    for n, ticket in FORWARD_TICKETS.items():
        commit = result.commits[rid(n)]
        assert commit.committed and commit.ticket == ticket, f"race {n}"
        k = FORWARD_BOARDS[n]
        assert commit.board_id == (None if k is None else ids[(rid(n), stamp(post(n), k))])


def test_replay_of_a_recorded_event_log_equals_the_live_runs_revisions(D):
    races, observations, main, alt = forward_day()
    clock = FakeClock(jst(DAY, 9, 0))
    log_at_click: list[bytes] = []
    driver = logged_in(
        RecordingDriver(
            clock, on_submit=lambda: log_at_click.append(tp.event_log_path(DAY).read_bytes())
        )
    )
    live = run_session(races, observations, TargetForecast(main), clock=clock, driver=driver)

    # the live day itself, derived by hand
    check_forward_commits(live, observations)
    assert dict(live.skips) == forward_skips()
    assert placed(driver) == [(rid(2), 2), (rid(4), 1), (rid(5), 7)]
    assert live.staked_yen == 3 * FLAT
    assert not bet_log_path(DAY).exists(), "the policy wrote the owner's bet log"
    path = tp.event_log_path(DAY)
    assert path.is_relative_to(D) and path.is_file()
    assert log_at_click and path.read_bytes().startswith(log_at_click[0]), "the log was rewritten"

    # the same loop over the logged feed, with a fresh forecast object
    replay = tp.replay_event_log(DAY, spec=spec(), forecast=TargetForecast(main), config=config())
    assert_same_day(live, replay)
    assert path.read_bytes().startswith(log_at_click[0])

    # another forecast re-scores the logged boards: its own decisions, not the logged ones
    other = tp.replay_event_log(
        DAY,
        spec=spec(),
        forecast=TargetForecast(alt, name="synthetic:other-forecast"),
        config=config(),
    )
    assert {r: c.ticket for r, c in other.commits.items()} == {
        rid(1): 5,
        rid(2): 2,
        rid(3): 4,
        rid(4): None,
        rid(5): 7,
        rid(6): None,
    }
    assert dict(other.skips) == {
        rid(1): None,
        rid(2): None,
        rid(3): None,
        rid(4): tp.SKIP_ABSTAIN,
        rid(5): None,
        rid(6): tp.SKIP_NO_BOARD,
    }
    assert other.staked_yen == 4 * FLAT
    assert all(r.forecast == "synthetic:other-forecast" for r in other.revisions)


def test_shadow_mode_runs_a_forward_day_submits_nothing_and_replays_to_itself(D):
    races, observations, main, _ = forward_day()
    clock = FakeClock(jst(DAY, 9, 0))
    result = run_session(races, observations, TargetForecast(main), clock=clock)

    check_forward_commits(result, observations)
    assert dict(result.skips) == forward_skips()  # the slip simulated, as a replay does
    assert result.staked_yen == 3 * FLAT
    assert tp.read_intents(DAY) == []
    assert not bet_log_path(DAY).exists()
    assert tp.event_log_path(DAY).is_file() and tp.event_log_path(DAY).is_relative_to(D)
    replay = tp.replay_event_log(DAY, spec=spec(), forecast=TargetForecast(main), config=config())
    assert_same_day(result, replay)


def logged_observations(day: date = DAY) -> list[dict]:
    lines = tp.event_log_path(day).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    return [r for r in records if r.get("kind") == "observation"]


def utc_of(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


HANDED_OVER = [  # race A's post - 3 board: its response and its hand-over, seconds from D_A
    (-0.05, 0.1, False, None),  # the review's case: out 50 ms before D, handed over 100 ms after
    (-2.0, 0.5, False, None),
    (-0.05, 0.0, True, tp.SKIP_NO_TIME),  # handed over at D counts; no time to re-fill
    (-0.05, -0.01, True, tp.SKIP_NO_TIME),
    (-30.0, -4.0, True, tp.SKIP_NO_TIME),  # out in time to re-fill, handed over too late to
    (-30.0, -20.0, True, None),  # handed over in time: re-filled
]


@pytest.mark.parametrize("with_driver", [False, True], ids=["shadow", "driver"])
@pytest.mark.parametrize("response_s, handed_s, used, skip_a", HANDED_OVER)
def test_a_live_board_is_available_when_handed_over_and_the_replay_equals_the_live_run(
    D, with_driver, response_s, handed_s, used, skip_a
):
    """A live board is available to the policy when the session receives it: the later of its
    response and its hand-over. One out before D but handed over after D decides nothing, live or
    in the replay, and the replay of the event log is the live run (review of #1165)."""
    race_a, race_b = rid(1, "NAK"), rid(1, "HSN")
    post_a = post(1)
    post_b = post_a + secs(60)  # overlapping: race B is still open when race A commits
    d_a, d_b = cut(post_a), cut(post_b)
    lag = secs(0.2)  # every other board is handed over 0.2 s after its response
    early = board(race_a, stamp(post_a, 5), None, response_utc=d_a - secs(120))
    late = board(race_a, stamp(post_a, 3), None, response_utc=d_a + secs(response_s))
    first_b = board(race_b, stamp(post_a, 4), None, response_utc=d_b - secs(100))
    last_b = board(race_b, stamp(post_a, 3), None, response_utc=d_a + secs(1))
    deliveries = [
        (early.response_utc + lag, early),
        (first_b.response_utc + lag, first_b),
        (d_a + secs(handed_s), late),
        (last_b.response_utc + lag, last_b),
    ]
    targets = {
        (race_a, early.stamp_utc): 4,
        (race_a, late.stamp_utc): 6,
        (race_b, first_b.stamp_utc): 7,
        (race_b, last_b.stamp_utc): 2,
    }
    forecast = TargetForecast(targets)
    clock = FakeClock(jst(DAY, 9, 0))
    driver = logged_in(RecordingDriver(clock)) if with_driver else None
    session = tp.TimedSession(
        DAY,
        {race_a: post_a, race_b: post_b},
        spec=spec(),
        forecast=forecast,
        clock=clock,
        config=config(),
        driver=driver,
    )
    feed = HandOverFeed(clock, deliveries)
    live = session.run(feed)

    # live: the post - 3 board decides race A only when it was handed over by D
    commit_a = live.commits[race_a]
    assert commit_a.committed and commit_a.ticket == (6 if used else 4)
    assert commit_a.board_id == (late if used else early).board_id
    if not used:
        assert all(r.board_id != late.board_id for r in live.revisions)
        assert all(c.board_id != late.board_id for c in forecast.calls)
    commit_b = live.commits[race_b]
    assert commit_b.board_id == last_b.board_id and commit_b.ticket == 2
    assert dict(live.skips) == {race_a: skip_a, race_b: None}
    assert live.staked_yen == FLAT * (2 if skip_a is None else 1)

    # the replay of the day's event log decides as the live run did
    replay = tp.replay_event_log(
        DAY, spec=spec(), forecast=TargetForecast(targets), config=config()
    )
    assert replay.commits[race_a].board_id == commit_a.board_id, (
        "the replay decided race A on another board than the live run"
    )
    assert_same_day(live, replay)

    # every board handed over is logged, available at the later of its response and hand-over
    logged = logged_observations()
    assert [r["board_id"] for r in logged] == [o.board_id for _, o in feed.delivered]
    for (at, obs), record in zip(feed.delivered, logged, strict=True):
        available = utc_of(record["available_utc"])
        assert available >= at, f"{obs.board_id}: logged available before its hand-over at {at}"
        assert available == max(obs.response_utc, at)
    if used:
        [late_at] = [at for at, o in feed.delivered if o.board_id == late.board_id]
        [made] = [r for r in live.revisions if r.board_id == late.board_id and not r.committed]
        assert made.decision_utc == max(late.response_utc, late_at)


# ---------------------------------------------------------------- replay on history

H1, H2 = date(2025, 6, 7), date(2025, 6, 8)  # development days
FOLD_A = (date(2025, 6, 1), date(2025, 6, 7))
FOLD_B = (date(2025, 6, 8), date(2025, 6, 14))
NOMINAL = ("nominal-45", "nominal", 45.0)
ADVERSE = ("adverse-110", "adverse", 110.0)
LATE = ("late-99", "adverse", 99.5)  # the post - 3 board out 0.5 s before D: no time to re-fill


def fold(window: tuple[date, date]) -> Fold:
    start, end = window
    empty = np.array([], dtype=int)
    return Fold(
        train_idx=empty,
        test_idx=empty,
        train_end=start - timedelta(days=8),
        test_start=start,
        test_end=end,
    )


def scenario(name: str, kind: str, lag_s: float) -> tp.Scenario:
    return tp.Scenario(name=name, kind=kind, version="synthetic-1", lag_s=lag_s)


def history():
    """Three history races: TOK 11 on H1 (fold A), TOK 1 on H2 at 08:50 JST (its post 23:50 UTC
    the day before, still H2's race and fold B), TOK 11 on H2 (fold B). Boards stamped post - 6 to
    post - 2 min; the post - 6 to - 4 boards flag X, the post - 3 and - 2 boards flag Y."""
    races = {
        f"jra:{H1.isoformat()}:TOK:11": jst(H1, 15, 45),
        f"jra:{H2.isoformat()}:TOK:01": jst(H2, 8, 50),
        f"jra:{H2.isoformat()}:TOK:11": jst(H2, 15, 45),
    }
    r1, r2, r3 = races
    x = {r1: 2, r2: 6, r3: 4}
    y = {r1: 7, r2: 3, r3: 1}
    boards, targets = [], {}
    for race, at in races.items():
        for k in (6, 5, 4, 3, 2):
            boards.append(board(race, stamp(at, k), None))
            targets[(race, stamp(at, k))] = x[race] if k >= 4 else y[race]
    dividends = {r1: {y[r1]: 450.0}, r2: {x[r2]: 820.0}, r3: {5: 1230.0}}
    folds = {r1: FOLD_A[0], r2: FOLD_B[0], r3: FOLD_B[0]}
    return races, boards, targets, dividends, x, y, folds


def test_history_rows_take_each_scenarios_simulated_availability_and_its_name_and_version():
    _, boards, *_ = history()
    for name, kind, lag in (NOMINAL, ADVERSE, LATE):
        sc = scenario(name, kind, lag)
        out = tp.scenario_observations(boards, sc)
        assert len(out) == len(boards)
        by_key = {(o.race_id, o.stamp_utc): o for o in out}
        for row in boards:
            got = by_key[(row.race_id, row.stamp_utc)]
            assert got.board_id == row.board_id, "a scenario changed the board"
            assert got.available_utc == row.stamp_utc + secs(lag)
            assert got.scenario == name and got.scenario_version == "synthetic-1"


def test_arrival_scenarios_of_one_race_stay_in_one_fold_and_never_mix_boards():
    races, boards, targets, dividends, x, y, folds = history()
    scenarios = [scenario(*s) for s in (NOMINAL, ADVERSE, LATE)]
    forecast = TargetForecast(targets)
    replay = tp.replay_history(
        boards,
        races,
        scenarios=scenarios,
        forecast=forecast,
        spec=spec(),
        config=config(),
        dividends=dividends,
        folds=[fold(FOLD_A), fold(FOLD_B)],
    )
    ids = {(b.race_id, b.stamp_utc): b.board_id for b in boards}
    got = {(o.race_id, o.scenario): o for o in replay.outcomes}
    assert set(got) == {(r, s.name) for r in races for s in scenarios}
    for race, at in races.items():
        for name, kind, _ in (NOMINAL, ADVERSE, LATE):
            o = got[(race, name)]
            assert o.kind == kind and o.fold == folds[race], f"{race} {name}: fold {o.fold}"
            k = 4 if name == ADVERSE[0] else 3  # adverse: the post - 3 board is out after D
            assert o.board_id == ids[(race, stamp(at, k))], f"{race} {name}: another board"
            assert o.ticket == (x[race] if k == 4 else y[race])
            if name == LATE[0]:  # the flag changed 0.5 s before D: not held, not settled
                assert o.skip == tp.SKIP_NO_TIME and o.stake_yen == 0 and o.payout_yen == 0
            else:
                assert o.skip is None and o.stake_yen == FLAT
                won = dividends[race].get(o.ticket, 0.0)
                assert o.payout_yen == pytest.approx(won * FLAT / 100)
        # every forecast call of the race, under every scenario, read the race's own fold
        assert {c.fold for c in forecast.calls if c.race_id == race} == {folds[race]}


@pytest.mark.parametrize("cap_yen", [None, 30_000])
def test_the_replay_scores_uncapped_by_default_and_applies_a_cap_only_when_passed(cap_yen):
    venues = ("TOK", "NAK", "HSN", "CKY")
    races, boards, targets, dividends = {}, [], {}, {}
    for i in range(32):  # posts every 5 min; the last two at HSN and CKY, early in id order
        race = f"jra:{H1.isoformat()}:{venues[i % 4]}:{i // 4 + 1:02d}"
        at = jst(H1, 10, 0) + timedelta(minutes=5 * i)
        races[race] = at
        boards.append(board(race, stamp(at, 5), None))
        pick = i % 8 + 1
        targets[(race, stamp(at, 5))] = pick
        if i == 0:
            dividends[race] = {pick: 300.0}
        elif i >= 30:
            dividends[race] = {pick: 5000.0}
        else:
            dividends[race] = {pick % 8 + 1: 990.0}
    kwargs = {} if cap_yen is None else {"cap_yen": cap_yen}
    replay = tp.replay_history(
        boards,
        races,
        scenarios=[scenario(*NOMINAL)],
        forecast=TargetForecast(targets),
        spec=spec(),
        config=config(),
        dividends=dividends,
        **kwargs,
    )
    by_race = {o.race_id: o for o in replay.outcomes}
    order = list(races)
    for race in order[:30]:
        assert by_race[race].skip is None and by_race[race].stake_yen == FLAT, race
    if cap_yen is None:  # every committed bet settles
        for race in order[30:]:
            assert by_race[race].skip is None and by_race[race].stake_yen == FLAT, race
        assert sum(o.stake_yen for o in replay.outcomes) == 32 * FLAT
        assert sum(o.payout_yen for o in replay.outcomes) == pytest.approx(3 * FLAT + 100 * FLAT)
    else:  # past the cap in D order: never settled, though they won
        for race in order[30:]:
            o = by_race[race]
            assert o.skip == tp.SKIP_CAP and o.stake_yen == 0 and o.payout_yen == 0, race
        assert sum(o.stake_yen for o in replay.outcomes) == cap_yen
        assert sum(o.payout_yen for o in replay.outcomes) == pytest.approx(3 * FLAT)


def test_replay_results_are_registry_records_and_timed_leaderboard_rows():
    races, boards, targets, dividends, *_ = history()
    scenarios = [scenario(*s) for s in (NOMINAL, ADVERSE, LATE)]
    replay = tp.replay_history(
        boards,
        races,
        scenarios=scenarios,
        forecast=TargetForecast(targets),
        spec=spec(),
        config=config(),
        dividends=dividends,
        folds=[fold(FOLD_A), fold(FOLD_B)],
    )
    registry = default_registry("japan")
    registry.freeze_family(FAMILY, {"ticket": 1153, "policy": POLICY, "scenarios": 3})
    run_ids = tp.record_history_replay(replay, registry=registry, family_id=FAMILY)
    records = registry.records(FAMILY)
    assert run_ids and len(records) >= len(scenarios)
    text = json.dumps([[r.params, r.notes] for r in records], default=str, ensure_ascii=False)
    assert FORECAST in text, "the forecast is not recorded"
    for s in scenarios:
        assert s.name in text

    # nominal: Y wins TOK 11 on H1 at 450; adverse: X wins TOK 1 on H2 at 820; three bets each
    expected = {
        NOMINAL[0]: (100 * 4_500 / 3_000, 3),
        ADVERSE[0]: (100 * 8_200 / 3_000, 3),
        LATE[0]: (None, None),
    }
    rows = [
        r
        for r in legacy_rows(registry)
        if r.family_id == FAMILY and "@timed" in r.option_id and not r.descriptive
    ]
    for name, (ret, n) in expected.items():
        mine = [r for r in rows if name in r.option_id]
        assert len(mine) == 1, f"{name}: rows {[r.option_id for r in rows]}"
        row = mine[0]
        if ret is None:
            assert row.return_per_100 is None
            continue
        assert row.selection == "decision_time"
        assert row.return_per_100 == pytest.approx(ret)
        assert row.n == n and row.n_unit == "bets"
