"""Fakes for the timed late policy tests (#1153): synthetic Win boards as the logger observes them,
a feed that delivers them on a fake clock, a forecast whose pick is set per board, a driver that
records every confirm screen it shows, and a snapshot of the data dir (a process that dies at the
click writes nothing after it). No network, no browser, no Keychain, no real data: every value is
invented.

The module under test is imported inside the fakes only (``_tp()``), so while it is missing the
import error a red run reports is the test module's own.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "bets"))
from pat_fakes import FakeClock, FakeDriver  # noqa: E402

FIELD = tuple(range(1, 9))  # eight runners
EVEN_ODDS = 8.0
POOL_TOTAL = 1_000_000.0  # a Win pool total, yen
FORECAST = "synthetic:nowcast_t6_v2-carried"  # the injected forecast's name, recorded everywhere
TARGET_P = 0.6  # the forecast's chance on its pick; the rest share 0.4


def _tp():
    from horsetrack.countries.japan.betting import timed_policy

    return timed_policy


def board(
    race_id: str,
    stamp_utc: datetime,
    available_utc: datetime | None,
    *,
    scratched: Sequence[int] = (),
    odds: Mapping[int, float] | None = None,
    total: float | None = POOL_TOTAL,
    request_start_utc: datetime | None = None,
    response_utc: datetime | None = None,
    source: str = "jra",
    pool: str = "WIN",
) -> Any:
    """One Win board as the logger observed it: every runner at ``EVEN_ODDS`` (or ``odds``), each
    horse of ``scratched`` without a price and with status "SCR", the pool's total ``total``. A
    live observation's response is its availability unless given."""
    prices: dict[int, float | None] = {h: EVEN_ODDS for h in FIELD} if odds is None else dict(odds)
    for horse in scratched:
        prices[horse] = None
    return _tp().BoardObservation(
        race_id=race_id,
        pool=pool,
        source=source,
        stamp_utc=stamp_utc,
        odds=prices,
        statuses={horse: "SCR" for horse in scratched},
        pool_total_yen=total,
        request_start_utc=request_start_utc,
        response_utc=available_utc if response_utc is None else response_utc,
        available_utc=available_utc,
    )


class TargetForecast:
    """The injected forecast. On the board stamped ``s`` of race ``r`` it returns ``(p,
    q_final)``: q_final even over the priced runners, p ``TARGET_P`` on ``targets[(r, s)]`` and the
    rest shared, so only the pick clears the flag (p / q_final 4.8 against about 1.31); with no
    target (None, or a runner the board does not price) p is q_final and nothing is flagged. Every
    call's input is kept in ``calls``."""

    name = FORECAST

    def __init__(self, targets: Mapping[tuple[str, datetime], int | None], name: str | None = None):
        self.targets = dict(targets)
        if name is not None:
            self.name = name
        self.calls: list[Any] = []

    def __call__(self, inputs: Any) -> tuple[dict[int, float], dict[int, float]]:
        self.calls.append(inputs)
        horses = sorted(int(h) for h in inputs.odds)
        if not horses:
            return {}, {}
        even = {h: 1.0 / len(horses) for h in horses}
        target = self.targets.get((inputs.race_id, inputs.stamp_utc))
        if target is None or target not in horses or len(horses) == 1:
            return dict(even), even
        rest = (1.0 - TARGET_P) / (len(horses) - 1)
        return {h: TARGET_P if h == target else rest for h in horses}, even


class RatioForecast:
    """A forecast giving each runner of ``ratios`` p = ratio x q_final, q_final 1/8 for each of
    the eight runners, the rest of p shared evenly by the others (each below the flag)."""

    name = FORECAST

    def __init__(self, ratios: Mapping[int, float]):
        self.ratios = dict(ratios)
        self.calls: list[Any] = []

    def __call__(self, inputs: Any) -> tuple[dict[int, float], dict[int, float]]:
        self.calls.append(inputs)
        horses = sorted(int(h) for h in inputs.odds)
        q = {h: 1.0 / len(horses) for h in horses}
        others = [h for h in horses if h not in self.ratios]
        left = 1.0 - sum(r / len(horses) for r in self.ratios.values())
        p = {h: self.ratios[h] / len(horses) for h in self.ratios}
        p.update({h: left / len(others) for h in others})
        return p, q


class FakeFeed:
    """The logger's observations as the policy receives them: ``poll(until)`` returns the next
    observation available by ``until`` (or by now, when the caller is late), moving the fake clock
    on to its availability; with none by then it moves the clock to ``until`` and returns None.
    Observations come in availability order (ties in the order given)."""

    MAX_POLLS = 100_000

    def __init__(self, clock: FakeClock, observations: Sequence[Any]):
        self.clock = clock
        self.queue = sorted(observations, key=lambda o: o.available_utc)
        self.delivered: list[tuple[datetime, Any]] = []
        self.polls = 0

    def poll(self, until: datetime) -> Any:
        self.polls += 1
        if self.polls > self.MAX_POLLS:
            raise RuntimeError("runaway session: the feed was polled too often")
        assert until.tzinfo is not None, f"poll(until={until!r}): a naive time"
        if self.queue and self.queue[0].available_utc <= max(until, self.clock.t):
            obs = self.queue.pop(0)
            if self.clock.t < obs.available_utc:
                self.clock.t = obs.available_utc
            self.delivered.append((self.clock.t, obs))
            return obs
        if self.clock.t < until:
            self.clock.t = until
        return None


class HandOverFeed:
    """A live feed whose hand-over lags the response (parse or hand-off latency): each of
    ``deliveries`` [(t, observation)] is handed to the policy at fake time t, or at the first poll
    after it when the caller was busy past t, whatever its ``response_utc``. ``poll(until)``
    returns the next observation handed over by ``until`` (or by now), moving the clock on to its
    hand-over; with none by then it moves the clock to ``until`` and returns None. ``delivered``:
    (the clock at the hand-over, the observation), in order."""

    MAX_POLLS = FakeFeed.MAX_POLLS

    def __init__(self, clock: FakeClock, deliveries: Sequence[tuple[datetime, Any]]):
        self.clock = clock
        self.queue = sorted(deliveries, key=lambda d: d[0])
        self.delivered: list[tuple[datetime, Any]] = []
        self.polls = 0

    def poll(self, until: datetime) -> Any:
        self.polls += 1
        if self.polls > self.MAX_POLLS:
            raise RuntimeError("runaway session: the feed was polled too often")
        assert until.tzinfo is not None, f"poll(until={until!r}): a naive time"
        if self.queue and self.queue[0][0] <= max(until, self.clock.t):
            at, obs = self.queue.pop(0)
            if self.clock.t < at:
                self.clock.t = at
            self.delivered.append((self.clock.t, obs))
            return obs
        if self.clock.t < until:
            self.clock.t = until
        return None


class RecordingDriver(FakeDriver):
    """``FakeDriver`` that also keeps every confirm screen it showed, in order (``shown``)."""

    def __init__(self, clock: FakeClock, **kwargs: Any):
        super().__init__(clock, **kwargs)
        self.shown: list[Any] = []

    def reach_confirm(self, total_yen: int) -> Any:
        shown = super().reach_confirm(total_yen)
        self.shown.append(shown)
        return shown

    def submits(self) -> list[tuple[str, int, datetime, Any]]:
        """Each submission: its race, horse, the click's start and the confirm screen shown last
        before the click."""
        out = []
        confirms = 0
        submitted = iter(self.submitted)
        for call in self.calls:
            if call.name == "reach_confirm":
                confirms += 1
            elif call.name == "submit":
                slip = next(submitted)
                last = self.shown[confirms - 1] if confirms else None
                out.append((slip["race_id"], slip["horse_no"], call.start, last))
        return out


def logged_in(driver: FakeDriver) -> FakeDriver:
    """The driver handed over at the menu: the policy never logs in nor reads a credential."""
    driver.login(None)
    return driver


def snapshot(root: Path) -> dict[Path, bytes]:
    """Every file under ``root``, its bytes."""
    if not root.exists():
        return {}
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def restore(root: Path, files: Mapping[Path, bytes]) -> None:
    """``root`` back to ``files`` exactly: a later file removed, every earlier one rewritten."""
    for path in [p for p in root.rglob("*") if p.is_file()]:
        if path not in files:
            path.unlink()
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
