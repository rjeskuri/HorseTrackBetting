"""The 60 s hot grain, the 300 s floor and the three-venue JRA rate (ticket #387).

#358 (the owner's rule 2) asks for every JRA race at least every 5 minutes until its T-15, while
the 09:30 window (20 s rounds) captured each hot race every round. At jra.yaml's 1 request a second
three venues' hot races starve the other races: #358's simulation measured gaps up to 1,140 s
(three venues) and 404 s (two) from 09:30 to T-15.

The owner's decision (2026-11-29 01:20 JST on #387, replacing the 2026-11-28 answer (a)): "go faster
than 1 req/second to get as close as possible. Since our data is mostly looking at 1 minute
intervals for training we don't need the 20 seconds logger, we want to make sure we aren't slow on
all the venues."
1. Hot races (the existing hot window) are captured every 60 s; every other race keeps the 300 s
   floor from 09:30 to its hot window (measured to its T-15, as #358). No venue may fall behind.
2. On three-venue days the JRA rate goes above 1 req/s, to the lowest rate at which the simulation
   holds both, under 2 req/s.
3. The simulation is re-run on #358's cards (the PR and docs/ledger.md carry the figures).
4. A 403/429 does not end the day's logging: back off to 1 req/s, then to the 300 s floor only, and
   alert through the health line.

Contract pinned here (the coder follows it), on top of test_schedule.py's:

Config (logger.yaml's JRA schedule, its top level: `source_config(config, "jra")`)
- `hot_races.every_s` (s): the hot grain. A hot race (post - within_min <= now <= post +
  after_post_min) is captured at least every every_s. Shipped: 60. `hot_races.floor_s` (s): the
  floor. A race not hot whose post is still ahead is captured at least every floor_s. Shipped: 300.
  A schedule without every_s captures its hot races every round (#24; NAR's, and the CONFIG of
  test_schedule.py and test_day_before_schedule.py); one without floor_s has no floor (the full
  cycles alone, as before). The tests vary both: neither may be a constant in the code.
- `venue_rates`: a list of `{min_venues: N, requests_per_second: R}`. A day that logs V venues
  (given or discovered) runs at the R of the entry with the greatest N <= V; a day no entry
  applies to runs at its site's own rate (jra.yaml's www.jra.go.jp). The tests change the rate: it
  comes from this key, never a constant. Shipped since #801 (the owner, 2026-11-30: "go with 2.5
  req/s for the logger", after a live test from the logger VM: 1,498 JRA requests in 600 s at
  2.49-2.51/s, every answer a normal page, no 403/429, the breaker never opened): 2.5 req/s at one,
  two and three venues (an entry from min_venues 1). It replaces rule 2's lowest rate on the grid
  (#387 shipped 1.25 at three venues, none below): the rate is the owner's, never a test's.
- `on_block`: `cooldown_min` a number, 5 <= N <= 30 (Ruling: NAR's 15 is the precedent; a shorter
  pause polls a host that refuses too often, a longer one loses the day by other means), and
  `resume_requests_per_second` 1.0 (the owner's 1 req/s). Any other key (the one that makes it
  JRA's ladder rather than NAR's single resume) is the coder's.
- Unchanged: the windows (07:00 every 300 s, 09:30 every 20 s), within_min 20, after_post_min 5,
  all_every_s 300, min_poll_interval_s 20, the five tier-1 pools at {navigation 2, per_race 4},
  jra.yaml's 1.0 requests a second (other tools read it; the logger's rate is venue_rates'), and
  the health line's MAX_GAP_S 120.
- NAR's schedule (`source_config(config, "nar")`) inherits none of venue_rates, every_s, floor_s.

VenueState.captured (horsetrack.countries.japan.logger.schedule): dict[int, datetime], default
empty: race number -> when its latest successful capture started (run_day keeps it; whether it
stamps the round's start or the call's own is the coder's). A race missing from it has never been
captured: a hot one is due, a race not hot is the full cycle's; so a fresh VenueState plans as
test_schedule.py says.

plan_round(now, venues, config, rps) with every_s H, floor_s F and e the every_s of the window in
force (a race's age: now - captured[race]):
- must: a hot race whose age is >= H - e (the next round would be H late); a race not hot whose post
  is ahead (now < post) and whose age is >= F - e.
- fresh: a hot race whose age is <= H / 2; a race not hot whose age is <= F / 2. Between the two the
  coder decides (a Ruling line on the PR), so a race may be captured early to absorb its offset in
  the round.
- Must races come first: a must race left out of the plan would not fit on top of the plan's must
  races alone (navigation once per venue), so a fresh race never takes budget a must race needed,
  and when every must race fits, every must race is planned. Their order among themselves and what
  fills the spare budget are not pinned. Budget (every_s x rps), one Job per venue, Job.requests,
  min_poll_interval_s and the single hot job are test_schedule.py's.

run_day(..., resume=factory): `resume(requests_per_second)` returns a fresh site at that rate (as
for NAR's cooldown; log-day: a site over `make_fetcher(source, requests_per_second=rate)`).
run_day uses it:
- for venue_rates: once the day's venues are known, a day whose rate (above) is not its site's own
  runs on `resume(rate)`, so every capture from 09:30 is sent at that rate. A day at its site's own
  rate makes no new site. Without `resume` a day runs on the site it was given.
- after a block (a CircuitOpen; the site that raised it is never called again: its breaker is open)
  no block ever ends the day (the owner: "a 403 or 429 must not end the day's logging"):
  - every block: no call for on_block.cooldown_min minutes, then the next call within 320 s.
    Ruling: the pause is the same after every block (no growth), so a host that keeps refusing
    gets one request a pause until the day's end: never a retry loop (HKTrack's bug f).
  - the first block: the day goes on on `resume(resume_requests_per_second)` with the full
    schedule (the hot grain included) and no later switch back to the venue_rates rate.
  - the second and every later block: the day goes on at no more than that rate with the floor
    only: every race at least every floor_s up to its post, hot races included, and no race
    captured more than twice in any floor_s span (no hot grain).
  - every venue still ends on its normal end ('ended'); DaySummary.stopped is not set by a block.
- the block marker: every block still appends its line (`<host> <race date> status=.. at=..`).
  A run_day that finds lines for its host and race date (a restart after the logger died) sends
  nothing until the pause after the latest one is over, then logs the day at the back-off level
  those lines give (one block: the resume rate with the full schedule; two or more: the floor
  only) and never above the resume rate. A schedule whose on_block has cooldown_min null, or no
  ladder (NAR's), keeps the marker as before: a run that finds a line sends nothing.
- the health line alerts a block: health.health_lines gives every venue of a day with a block (in
  this run or in the marker it resumed from) an ALERT whose reasons name it (the word "block", or
  the status 403/429). The venue line's fields are unchanged (test_log_day_cli.py's pattern).

The race-day simulation (the DoD): logger.yaml's JRA schedule as shipped (tier 2 and results polling
included), a run from 07:00 (the first window: no day-before probe), synthetic 12-race cards:
#358's (first posts 09:50, 10:00, 10:10, every 34 minutes) and the same five minutes later, on two
and three venues. The site starts at jra.yaml's rate and `resume` makes sites at any rate. Every
site call moves the fake clock by its requests / its site's rate (1 s a request at 1 req/s;
jra.yaml's +-10 % jitter is not modelled, as in #358's), so a round lasts as long as what it sends
(results polls, post-time reads and tier 2 included). The bounds are on the instants the captures
started, with no slack (Ruling: the models read 1-minute boards, and the rate is the owner's
lever):
- the floor: for every race no gap over floor_s between 09:30, its tier-1 captures from 09:30 to its
  T-15, and its T-15;
- the hot grain: for every race no gap over every_s between its hot window's start, its captures in
  the window and the window's end; the health line's own metric (health.gaps_inside of the written
  tier-1 rows) at most MAX_GAP_S, and no ALERT line for the day;
- the rate: every capture from 09:30 until the first venue ends is sent at the day's rate, which
  is the owner's 2.5 at one, two and three venues (#801; #387's lowest-rate-on-the-grid check is
  gone with the rule it checked).

Not pinned: the order of jobs, which race fills spare budget, tier 2's share, races already off,
the cooldown's length within its range, the marker line's fields beyond the host and the race
date (the restart tests read only what run_day itself wrote). Everything is synthetic: no HTTP,
no real sleep, no scraped page.

Every pool every minute from T-20, and the card log (ticket #801, decision 3c: the owner,
2026-11-29: "The VM logger captures every pool every minute from T-20 to post (5-minute grain
elsewhere)"; the card log must run too: there was none on 2026-11-28). Pinned here, on top of the
above; test_card_schedule.py and test_capture_priority.py reuse this simulation:
- Config (Rulings): `tier2.grain: true` makes tier 2 (FORECAST, TRIO, TIERCE) keep tier 1's grain:
  from post - within_min to post each race's tier-2 pools at least every hot_races.every_s, before
  that at least every floor_s (from each window's start, as tier 1's floor), and in the day-before
  window every round, as tier 1 is. Without the key tier 2 keeps #130's D2 grid points only
  (test_capture_priority.py's and test_card_schedule.py's configs). `cards.within_s` (shipped 60):
  each card grid point is captured within within_s after the point; `cards.reserve_share` (0 < x <
  1): the share of a round's budget kept for the card points due, ahead of tier-2 refreshes
  outside the hot window. A cards block without within_s is #426's (once per stretch, from what
  the odds leave).
- The simulation above, extended: the fake site has `capture_cards` (logger.yaml's
  `cards.requests`: navigation + per_race x races, at the rate's spacing, as every call), every
  capture's rows carry each pool's pool-total row, and the store has `write_cards`. It runs at two
  and three venues on both cards at logger.yaml's rate for the day's venue count: the owner's 2.5
  (above). From the rows written, a pool's bounds are:
  - hot: no gap over every_s + 1/rate (one request's spacing) from post - within_min to post, both
    edges included;
  - floor: no gap over floor_s (or the window's every_s where its rounds are coarser) in the 07:00
    window (07:00 to 09:30) and from 09:30 to the race's T-15, each span counted from its start
    (Ruling: the floor runs from the window in force, as #387's), and from a day-before open to
    09:30 as one span (the night, the switch at 07:00 and the 07:00 window, as #358's);
  - a card grid point g of a race: exactly one successful card capture in its stretch, starting
    within within_s after the point (post - g <= start <= post - g + within_s).
- The rule at 2.5 (the owner, 2026-11-30: "tier 1 keeps #387's bounds; tier 2 and the cards are
  measured, not guaranteed, at 2.5"; the coder's simulation left single-race near misses of 61-78
  s at 2.35-2.70):
  - guaranteed: #387's tier-1 bounds above, unchanged, and tier 1's five pools within both bounds
    from the rows; a failing tier-2 or card capture never delays tier 1 (test_capture_priority.py);
  - measured: tier 2's three pools against both bounds and the cards against theirs. The day's
    health line reports what the simulation measures: `pool_gap_t20_s` each pool's largest gap
    inside T-20 to the second, `tier2_t20` the tier-2 captures there, `cards=<captured>/<due>`
    the grid points with a successful card capture starting within within_s after the point.
  - regression ceilings on the measured ones, per simulated day (Rulings, the constants below:
    each well above what the simulation measures at 2.5 and far below what a lost grain gives):
    at most T2_RACES_MAX races with a tier-2 pool over its hot bound and as many over a floor
    bound, no tier-2 gap over GAP_CEILING x its grain (hot: every_s, so 120 s at the shipped 60,
    the health line's MAX_GAP_S; floor: the span's bound), and at most CARD_MISSES_MAX card grid
    points missing their window.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from horsetrack.core.config import load_country_yaml
from horsetrack.core.ingest.fetcher import CircuitOpen, FetchError
from horsetrack.countries.japan.jra.capture import CardCapture, MeetingCapture, WrongMeeting
from horsetrack.countries.japan.logger.health import MAX_GAP_S, gaps_inside, health_lines

# isort: split
from horsetrack.countries.japan.logger.schedule import (
    VenueState,
    plan_round,
    run_day,
    source_config,
)

UTC = timezone.utc
JST = ZoneInfo("Asia/Tokyo")
DAY = date(2026, 12, 5)  # a Saturday: three-venue days start in December
HOST = "www.jra.go.jp"
EPS = 1e-6
TIER1 = ["WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "BRACKET_QUINELLA"]
TIER2 = ["FORECAST", "TRIO", "TIERCE"]
FLOOR_END_MIN = 15  # #358's rule 2: the floor holds until the race's T-15
OWNER_HOT_S = 60  # the owner's hot grain (logger.yaml hot_races.every_s)
OWNER_FLOOR_S = 300  # the owner's 5 minutes (logger.yaml hot_races.floor_s)
OWNER_RESUME_RPS = 1.0  # "back off to 1 req/s" (logger.yaml on_block.resume_requests_per_second)
COOLDOWN_MIN_MIN, COOLDOWN_MAX_MIN = 5, 30  # Ruling: the range of the pause after a block
CARD_NAMES = ("358", "358-later")
# #801, the owner's answer of 2026-11-30: "go with 2.5 req/s for the logger", at every venue count
# (logger.yaml venue_rates). The rate is the owner's: a test never picks it.
OWNER_RPS = 2.5
CARD_WITHIN_S = 60  # decision 3c: each card grid point within 60 s (logger.yaml cards.within_s)
# #801's regression ceilings on what is measured, not guaranteed, at 2.5 (tier 2 and the cards),
# per simulated day (Rulings). Measured at 2.5 on #358's cards: races with a tier-2 pool over its
# hot bound 0 and 0 at three venues, 0 and 1 at two (worst 60.8 s against 60.4), at 2.4 and 2.6 at
# most 2 (worst 61.7 s); over a floor bound none (worst 300.0 s); card points missing their window
# none of 180 and 120. #801's run at #387's 1.25 at three venues: 72-90 (race, pool) over the hot
# bound (worst 427-442 s), 105 over the floor (35 races, worst 5,789 s), 18-20 card points late.
T2_RACES_MAX = 3  # races a day with a tier-2 pool over its hot bound (and, apart, a floor bound)
GAP_CEILING = 2.0  # no tier-2 gap over this x its grain: hot every_s (120 s), floor the span's
CARD_MISSES_MAX = 3  # card grid points a day without their one capture within within_s
EVE = DAY - timedelta(days=1)

# The schedule the plan_round tests start from: the shipped one's shape, with the owner's keys.
CONFIG = {
    "pools": list(TIER1),
    "min_poll_interval_s": 20,
    "windows": [{"from": "07:00", "every_s": 300}, {"from": "09:30", "every_s": 20}],
    "stop": "16:45",
    "after_last_race_min": 10,
    "hot_races": {"within_min": 20, "after_post_min": 5, "all_every_s": 300, "every_s": 60,
                  "floor_s": 300},
    "requests": {"navigation": 2, "per_race": 4},
    "max_wrong_meeting": 3,
    "on_block": {"cooldown_min": None},
}  # fmt: skip


def config(**changes) -> dict:
    """CONFIG with some values changed (a dict value is merged in)."""
    cfg = copy.deepcopy(CONFIG)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **copy.deepcopy(value)}
        else:
            cfg[key] = copy.deepcopy(value)
    return cfg


def jra_schedule() -> dict:
    """logger.yaml's JRA schedule, as log-day hands it to run_day."""
    return copy.deepcopy(source_config(load_country_yaml("japan", "logger"), "jra"))


def jra_rate() -> float:
    """jra.yaml's rate for the odds host."""
    http = load_country_yaml("japan", "jra")["http"]
    return float(http["hosts"].get(HOST, http["default"])["requests_per_second"])


def day_rate(cfg: dict, venues: int, base: float) -> float:
    """The venue_rates rule, from first principles: the entry with the greatest min_venues <=
    venues, else the site's own rate."""
    entries = [e for e in cfg.get("venue_rates") or [] if int(e["min_venues"]) <= venues]
    if not entries:
        return base
    return float(max(entries, key=lambda e: int(e["min_venues"]))["requests_per_second"])


def with_rate(cfg: dict, venues: int, rate: float) -> dict:
    """`cfg` with the rate a day of `venues` venues runs at set to `rate`."""
    cfg = copy.deepcopy(cfg)
    entries = list(cfg.get("venue_rates") or [])
    applies = [e for e in entries if int(e["min_venues"]) <= venues]
    if applies:
        max(applies, key=lambda e: int(e["min_venues"]))["requests_per_second"] = rate
    else:
        entries.append({"min_venues": venues, "requests_per_second": rate})
    cfg["venue_rates"] = entries
    return cfg


def hot_grain(cfg: dict) -> float:
    return float(cfg["hot_races"].get("every_s", OWNER_HOT_S))


def floor_grain(cfg: dict) -> float:
    return float(cfg["hot_races"].get("floor_s", OWNER_FLOOR_S))


def cooldown_of(cfg: dict) -> float:
    c = cfg["on_block"].get("cooldown_min")
    assert isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0, (
        f"on_block.cooldown_min {c!r}: a block must pause, then resume (#387)"
    )
    return float(c)


# ---------------------------------------------------------------- time


def jst(h: int, m: int = 0, s: int = 0, day: date = DAY) -> datetime:
    """The aware UTC instant of a Tokyo wall-clock time on `day`."""
    return datetime(day.year, day.month, day.day, h, m, s, tzinfo=JST).astimezone(UTC)


def secs(delta: timedelta) -> float:
    return delta.total_seconds()


def hhmm(t: datetime) -> str:
    return t.astimezone(JST).strftime("%H:%M:%S JST")


def is_hot(post: datetime, t: datetime, cfg: dict) -> bool:
    hot = cfg["hot_races"]
    return (
        post - timedelta(minutes=hot["within_min"])
        <= t
        <= post + timedelta(minutes=hot["after_post_min"])
    )


def cost(n_races: int, cfg: dict) -> int:
    return cfg["requests"]["navigation"] + cfg["requests"]["per_race"] * n_races


def set_cost(races: set[tuple[str, int]], cfg: dict) -> int:
    """What capturing `races` costs in one round: navigation once per venue."""
    per_venue: dict[str, int] = {}
    for venue, _ in races:
        per_venue[venue] = per_venue.get(venue, 0) + 1
    return sum(cost(k, cfg) for k in per_venue.values())


# ---------------------------------------------------------------- logger.yaml


def test_logger_yaml_ships_the_hot_grain_the_floor_the_three_venue_rate_and_the_back_off():
    shipped = copy.deepcopy(load_country_yaml("japan", "logger"))
    jra = source_config(shipped, "jra")
    hot = jra["hot_races"]
    assert hot.get("every_s") == OWNER_HOT_S, f"JRA hot_races.every_s {hot.get('every_s')!r}"
    assert hot.get("floor_s") == OWNER_FLOOR_S, f"JRA hot_races.floor_s {hot.get('floor_s')!r}"
    rest = {k: v for k, v in hot.items() if k not in ("every_s", "floor_s")}
    assert rest == {"within_min": 20, "after_post_min": 5, "all_every_s": 300}, hot
    assert jra["windows"] == CONFIG["windows"], jra["windows"]
    assert jra["min_poll_interval_s"] == 20
    assert sorted(jra["pools"]) == sorted(TIER1), jra["pools"]
    assert jra["requests"] == {"navigation": 2, "per_race": 4}, jra["requests"]
    assert MAX_GAP_S == 120, "the health line's T-20 criterion is the owner's (#34)"

    # jra.yaml's host rate stays (other tools read it); the logger's day runs at venue_rates': the
    # owner's 2.5 at every venue count since #801 (2026-11-30), never above it.
    base = jra_rate()
    assert base == 1.0, f"jra.yaml {HOST} at {base} requests a second"
    entries = jra.get("venue_rates")
    assert isinstance(entries, list) and entries, f"JRA venue_rates {entries!r}"
    for entry in entries:
        assert set(entry) == {"min_venues", "requests_per_second"}, entry
        assert base < float(entry["requests_per_second"]) <= OWNER_RPS + EPS, entry
    for venues in (1, 2, 3):
        rate = day_rate(jra, venues, base)
        assert rate == pytest.approx(OWNER_RPS), (
            f"{venues} venues at {rate} requests a second: the owner's {OWNER_RPS} (#801)"
        )

    on_block = jra["on_block"]
    assert COOLDOWN_MIN_MIN <= cooldown_of(jra) <= COOLDOWN_MAX_MIN, on_block
    assert on_block.get("resume_requests_per_second") == OWNER_RESUME_RPS, on_block

    nar = source_config(shipped, "nar")
    assert "venue_rates" not in nar, f"NAR inherited JRA's venue_rates: {nar.get('venue_rates')}"
    assert not {"every_s", "floor_s"} & set(nar["hot_races"]), f"NAR's {nar['hot_races']}"


# ---------------------------------------------------------------- plan_round


def _spaced(now: datetime, minutes: float) -> dict[int, datetime]:
    """12 races 30 minutes apart, race 5 posting `minutes` after `now`: race 5 is hot, races 1-4
    are off and out of their hot window, races 6-12 are not hot and post later."""
    return {n: now + timedelta(minutes=minutes + 30 * (n - 5)) for n in range(1, 13)}


def _states(now, posts, every: float, ages: dict, order, default_age: float) -> list[VenueState]:
    """VenueStates with every race captured `default_age` s ago, but `ages` ((venue, race) -> s);
    each venue last captured one round ago, its full cycle not due."""
    out = []
    for venue in order:
        captured = {n: now - timedelta(seconds=default_age) for n in posts[venue]}
        for (v, n), age in ages.items():
            if v == venue:
                captured[n] = now - timedelta(seconds=age)
        state = VenueState(
            code=venue,
            post_times=posts[venue],
            last_capture=now - timedelta(seconds=every),
            cycle_start=now - timedelta(seconds=100),
            cycle_left=None,
        )
        state.captured = captured  # the field #387 adds
        out.append(state)
    return out


def must_races(now, states, cfg: dict, every: float) -> set[tuple[str, int]]:
    """The contract's must races, from first principles."""
    h, f = hot_grain(cfg), floor_grain(cfg)
    out = set()
    for s in states:
        for n, post in s.post_times.items():
            age = secs(now - s.captured[n])
            if is_hot(post, now, cfg):
                if age >= h - every - EPS:
                    out.add((s.code, n))
            elif now < post and age >= f - every - EPS:
                out.add((s.code, n))
    return out


def check_must_first(plan, now, states, cfg: dict, rps: float, every: float, where: str) -> set:
    """The plan is well formed, within its budget, and no must race left out fits on top of the
    plan's must races. Returns the planned races."""
    venues = [job.venue for job in plan]
    assert len(venues) == len(set(venues)), f"{where}: two jobs for one venue: {plan}"
    posts = {s.code: s.post_times for s in states}
    for job in plan:
        assert job.races and len(set(job.races)) == len(job.races), f"{where}: {job}"
        assert set(job.races) <= set(posts[job.venue]), f"{where}: {job}"
        assert job.requests == cost(len(job.races), cfg), f"{where}: {job}"
    budget = every * rps
    total = sum(job.requests for job in plan)
    assert total <= budget + EPS, f"{where}: {total} requests for a budget of {budget}"
    got = {(job.venue, n) for job in plan for n in job.races}
    must = must_races(now, states, cfg, every)
    kept = got & must
    for race in sorted(must - got):
        assert set_cost(kept | {race}, cfg) > budget + EPS, (
            f"{where}: must race {race} left out, though it fits beside the planned must races "
            f"{sorted(kept)} (planned {sorted(got)}, budget {budget})"
        )
    return got


# (hot every_s H, floor_s F, the 09:30 window's every_s e, rps, ages by (rank of the venue by
# |post - now| of its race 5, race), the must races by (rank, race))
PLAN_CASES = [
    (60, 300, 20, 1.0, {(0, 5): 40, (2, 8): 280}, {(0, 5), (2, 8)}),  # 12 of 20
    # 22 of 20: three hot musts and a floor must do not all fit
    (60, 300, 20, 1.0, {(0, 5): 40, (1, 5): 45, (2, 5): 60, (2, 8): 290},
     {(0, 5), (1, 5), (2, 5), (2, 8)}),
    (60, 300, 20, 0.3, {(1, 5): 40}, {(1, 5)}),  # 6 of 6: the must, not the nearest (fresh)
    (60, 300, 20, 0.5, {(0, 8): 280, (1, 9): 300}, {(0, 8), (1, 9)}),  # the fresh hot races wait
    (60, 300, 20, 1.0, {(0, 8): 285, (0, 9): 290, (1, 10): 299, (2, 11): 300},
     {(0, 8), (0, 9), (1, 10), (2, 11)}),  # 22 of 20
    (60, 300, 20, 0.8, {(0, 5): 40, (0, 8): 280, (2, 8): 280}, {(0, 5), (0, 8), (2, 8)}),  # 16/16
    (90, 300, 20, 0.6, {(0, 5): 40, (1, 5): 70, (2, 8): 280}, {(1, 5), (2, 8)}),  # H 90: 40 fresh
    (60, 600, 20, 0.6, {(0, 5): 40, (2, 8): 290, (1, 9): 580}, {(0, 5), (1, 9)}),  # F 600
    (90, 300, 30, 0.4, {(0, 5): 60, (2, 8): 270}, {(0, 5), (2, 8)}),  # 30 s rounds: 12 of 12
    (90, 300, 30, 0.4, {(0, 5): 45, (1, 5): 60, (2, 8): 150}, {(1, 5)}),  # 45 and 150 are fresh
]  # fmt: skip
ASSIGNMENTS = [
    [("TOK", 3), ("KYO", 9), ("FKS", 16)],
    [("FKS", -2), ("TOK", 7), ("KYO", 19)],  # the nearest is off 2 minutes ago, still hot
]


def test_must_races_come_first_and_a_fresh_race_never_takes_their_budget():
    now = jst(12, 0, 7)
    for assignment in ASSIGNMENTS:
        posts = {venue: _spaced(now, minutes) for venue, minutes in assignment}
        ranked = [venue for venue, _ in sorted(assignment, key=lambda a: abs(a[1]))]
        for h, f, e, rps, by_rank, want in PLAN_CASES:
            windows = [{"from": "07:00", "every_s": 300}, {"from": "09:30", "every_s": e}]
            cfg = config(windows=windows, hot_races={"every_s": h, "floor_s": f})
            ages = {(ranked[rank], n): float(age) for (rank, n), age in by_rank.items()}
            expected = {(ranked[rank], n) for rank, n in want}
            for order in ([v for v, _ in assignment], [v for v, _ in assignment][::-1]):
                states = _states(now, posts, e, ages, order, default_age=e)
                where = f"H {h}, F {f}, e {e}, rps {rps}, posts {assignment}, ages {ages}"
                assert must_races(now, states, cfg, e) == expected, where  # the table itself
                got = check_must_first(plan_round(now, states, cfg, rps), now, states, cfg, rps,
                                       e, where)  # fmt: skip
                if abs(set_cost(expected, cfg) - e * rps) < EPS:  # the musts fill the budget
                    assert got == expected, f"{where}: planned {sorted(got)}"

    # Without hot_races.every_s and floor_s (NAR's schedule, the older tests' CONFIG) hot races
    # come first every round (#24), however recent their latest capture.
    cfg = config()
    cfg["hot_races"] = {
        k: v for k, v in cfg["hot_races"].items() if k not in ("every_s", "floor_s")
    }
    for assignment in ASSIGNMENTS:
        posts = {venue: _spaced(now, minutes) for venue, minutes in assignment}
        order = [v for v, _ in assignment]
        states = _states(now, posts, 20, {}, order, default_age=20)
        plan = plan_round(now, states, cfg, 1.0)  # 20 requests: the three hot races cost 18
        got = {(job.venue, n) for job in plan for n in job.races}
        assert got >= {(v, 5) for v in order}, f"without every_s, {assignment}: {sorted(got)}"

    # The field itself: empty by default, kept as given
    assert getattr(VenueState(code="TOK"), "captured", None) == {}, "VenueState.captured"
    assert VenueState(code="TOK", captured={3: now}).captured == {3: now}


def test_at_the_three_venue_rate_a_round_holds_every_venue_s_hot_race():
    shipped = jra_schedule()
    rate = day_rate(shipped, 3, jra_rate())
    assert rate > jra_rate(), f"three venues at {rate} requests a second"
    every = float(shipped["windows"][-1]["every_s"])
    h = hot_grain(shipped)
    now = jst(12, 0, 7)
    for assignment in ASSIGNMENTS:
        posts = {venue: _spaced(now, minutes) for venue, minutes in assignment}
        order = [v for v, _ in assignment]
        ages = {(v, 5): h - every for v in order}  # all three hot races must, the rest fresh
        states = _states(now, posts, every, ages, order, default_age=every)
        where = f"shipped schedule at {rate} req/s, posts {assignment}"
        got = check_must_first(plan_round(now, states, shipped, rate), now, states, shipped, rate,
                               every, where)  # fmt: skip
        assert got >= {(v, 5) for v in order}, f"{where}: planned {sorted(got)}"


# ---------------------------------------------------------------- the simulated race day


def card(venues: int, first: list[tuple[int, int]], every_min: int, races: int = 12):
    """`venues` meetings of `races` races, `every_min` minutes apart, first posts `first`."""
    codes = ["TOK", "KYO", "FKS"][:venues]
    return {
        code: {n: jst(*f) + timedelta(minutes=every_min * (n - 1)) for n in range(1, races + 1)}
        for code, f in zip(codes, first, strict=False)
    }


CARDS = {
    "358": ([(9, 50), (10, 0), (10, 10)], 34),  # #358's simulation
    "358-later": ([(9, 55), (10, 5), (10, 15)], 34),  # the same density, five minutes later
}


class Runaway(BaseException):
    """run_day kept going where a day cannot (a BaseException: no `except Exception` hides it)."""


class Died(BaseException):
    """The logger's process ended (a crash, a reboot): run_day stops where it is."""


class Clock:
    """The fake clock: sleep() moves it, and so does each site call's request time. With
    `die_after` n, the first sleep once n blocks have been answered ends the run (Died)."""

    def __init__(self, start: datetime, die_after: int | None = None):
        self.t = start
        self.limit = start + timedelta(hours=24)
        self.reads = 0
        self.die_after, self.net = die_after, None

    def sleep(self, seconds: float) -> None:
        if self.die_after is not None and self.net is not None:
            if len([c for c in self.net.calls if c.status is not None]) >= self.die_after:
                raise Died(f"the logger died at {self.t.isoformat()}")
        self.advance(seconds)

    def now(self) -> datetime:
        self.reads += 1
        if self.reads > 200_000:
            raise Runaway("now() read 200000 times while the clock stood still: a busy loop")
        return self.t

    def advance(self, seconds: float) -> None:
        if seconds < -EPS:
            raise Runaway(f"sleep({seconds}): a negative wait")
        if seconds > 0:
            self.reads = 0
        self.t += timedelta(seconds=max(seconds, 0.0))
        if self.t > self.limit:
            raise Runaway(f"run_day still running at {self.t.isoformat()}: it never returned")


@dataclass
class Call:
    t: datetime
    kind: str  # sales_open | discover | post_times | capture | tier2 | results | cards
    venue: str | None
    races: tuple[int, ...] | None
    requests: int
    rps: float  # the rate of the site it went to
    status: int | None = None  # the 403/429 a scripted block answered
    refused: bool = False  # sent to a site whose breaker was open: never sent
    error: str | None = None  # #801: the exception a failing tier-2 or card call raised

    @property
    def ok(self) -> bool:
        return self.status is None and not self.refused and self.error is None


# #801: what a failing tier-2 or card capture raises, in turn (the n-th failing call the n-th)
FAILURES = (
    lambda: FetchError("HTTP 500", http_status=500),
    lambda: ValueError("not a JRADB page with a date line"),
    lambda: KeyError("caption"),  # a parser error
    lambda: WrongMeeting("a page of another meeting"),
)
FAIL_MODES = ("every-other", "all")  # which tier-2 and card calls fail: the odd-numbered, or all
FAILING_KINDS = ("tier2", "cards")


@dataclass
class Net:
    """What every site of one run shares: the clock, the card, the call log, the scripted blocks
    and the sites `resume` made, as (when, rate). A block (instant, status) refuses the first
    call at or after the instant; (start, end, status) refuses every call from start to end (a
    host that keeps refusing: each fresh site's first call). `fail` (#801): None, or one of
    FAIL_MODES: the tier-2 and card calls that raise (each sent in full, then failing)."""

    clock: Clock
    meetings: dict[str, dict[int, datetime]]
    cfg: dict
    blocks: list[tuple] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    made: list[tuple[datetime, float]] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)
    fail: str | None = None

    def __post_init__(self) -> None:
        self._pending = [list(b) if len(b) == 3 else [b[0], None, b[1]] for b in self.blocks]
        self._pending.sort(key=lambda b: b[0])
        self._counts: dict[str, int] = {}
        self._failed = 0

    def failure(self, kind: str) -> BaseException | None:
        """The exception a call of `kind` raises under `fail`, or None."""
        if self.fail is None or kind not in FAILING_KINDS:
            return None
        n = self._counts[kind] = self._counts.get(kind, 0) + 1
        if self.fail == "all" or n % 2 == 1:
            self._failed += 1
            return FAILURES[(self._failed - 1) % len(FAILURES)]()
        return None

    def refusal(self, t: datetime) -> int | None:
        """The status a call at `t` is refused with, or None."""
        for block in self._pending:
            start, end, status = block
            if end is None and start <= t:
                self._pending.remove(block)
                return status
            if end is not None and start <= t < end:
                return status
        return None

    def resume(self, rate: float) -> FakeSite:
        self.made.append((self.clock.t, float(rate)))
        return FakeSite(self, float(rate))


class FakeSite:
    """The JRA site of race date DAY as the scheduler sees it, at one rate: each call is recorded
    at the fake clock's time, then the clock moves by its requests / the rate. A tier-1 capture
    costs navigation + per_race x races, a tier-2 one its own, a card capture logger.yaml's
    `cards.requests` (#801), a results poll 2; a race's result is published 10 minutes after its
    post. Each capture's rows are one pool-total row per pool of each race. After a block its
    breaker is open: every later call to it is refused (CircuitOpen) without being sent."""

    source = "jra"
    host = HOST

    def __init__(self, net: Net, rps: float):
        self.net, self._rps, self.broken = net, rps, False
        cfg = net.cfg
        self.nav, self.per_race = cfg["requests"]["navigation"], cfg["requests"]["per_race"]
        tier2 = cfg.get("tier2") or {"requests": {"navigation": 2, "per_race": 3}}
        self.t2_nav, self.t2_per = tier2["requests"]["navigation"], tier2["requests"]["per_race"]
        self.t2_pools = list(tier2.get("pools") or TIER2)
        cards = (cfg.get("cards") or {}).get("requests") or {"navigation": 2, "per_race": 1}
        self.c_nav, self.c_per = cards["navigation"], cards["per_race"]

    @property
    def requests_per_second(self) -> float:  # read-only: a new rate is a new site (Fetcher)
        return self._rps

    def _call(self, kind: str, venue: str | None, races, requests: int) -> Call:
        net = self.net
        t = net.clock.t
        if self.broken:
            net.calls.append(Call(t, kind, venue, races, 0, self._rps, refused=True))
            raise CircuitOpen("the circuit breaker is open", host=HOST)
        status = net.refusal(t)
        if status is not None:
            self.broken = True
            net.calls.append(Call(t, kind, venue, races, 1, self._rps, status=status))
            net.clock.advance(1.0 / self._rps)
            raise CircuitOpen(f"HTTP {status}", http_status=status, host=HOST)
        if venue is not None and venue not in net.meetings:
            net.defects.append(f"{kind} for {venue}, which has no meeting on {DAY}")
        exc = net.failure(kind)
        call = Call(t, kind, venue, races, requests, self._rps,
                    error=None if exc is None else type(exc).__name__)  # fmt: skip
        net.calls.append(call)
        net.clock.advance(requests / self._rps)
        if exc is not None:  # sent in full, then failing (the worst case for the round's time)
            raise exc
        return call

    def _rows(self, venue: str, races, pools, t: datetime) -> list[dict]:
        return [
            {"race_id": f"jra:{DAY.isoformat()}:{venue}:{n:02d}", "pool": pool,
             "combination": "__pool__", "snapshot_utc": t}
            for n in races
            for pool in pools
        ]  # fmt: skip

    def sales_open(self) -> bool:
        self._call("sales_open", None, None, 1)
        return True

    def discover(self) -> list[str]:
        self._call("discover", None, None, 1)
        return list(self.net.meetings)

    def post_times(self, venue: str) -> dict[int, datetime]:
        self._call("post_times", venue, None, self.nav)
        return dict(self.net.meetings[venue])

    def _asked(self, venue: str, races, kind: str) -> list[int]:
        every = sorted(self.net.meetings.get(venue, {}))
        if races is None:
            return every
        asked = list(races)
        if not asked or len(set(asked)) != len(asked) or set(asked) - set(every):
            self.net.defects.append(f"{hhmm(self.net.clock.t)} {kind} of {venue} asks {asked}")
        return sorted(set(asked) & set(every))

    def capture(self, venue: str, races) -> MeetingCapture:
        wanted = self._asked(venue, races, "capture")
        spent = self.nav + self.per_race * len(wanted)
        call = self._call("capture", venue, tuple(wanted), spent)
        return MeetingCapture(self._rows(venue, wanted, self.net.cfg["pools"], call.t), call.t,
                              spent)  # fmt: skip

    def capture_tier2(self, venue: str, races) -> MeetingCapture:
        wanted = self._asked(venue, races, "tier-2 capture")
        spent = self.t2_nav + self.t2_per * len(wanted)
        call = self._call("tier2", venue, tuple(wanted), spent)
        return MeetingCapture(self._rows(venue, wanted, self.t2_pools, call.t), call.t, spent)

    def capture_cards(self, venue: str, races) -> CardCapture:
        wanted = self._asked(venue, races, "card capture")
        spent = self.c_nav + self.c_per * len(wanted)
        call = self._call("cards", venue, tuple(wanted), spent)
        at = {"fetched_utc": call.t, "snapshot_utc": call.t}
        return CardCapture(
            races=[{"race_id": f"jra:{DAY.isoformat()}:{venue}:{n:02d}", **at} for n in wanted],
            runners=[],
            snapshot_utc=call.t,
            requests=spent,
        )

    def published_results(self, venue: str) -> set[int]:
        call = self._call("results", venue, None, 2)
        out = timedelta(minutes=10)
        return {n for n, post in self.net.meetings[venue].items() if call.t >= post + out}


class FakeStore:
    def __init__(self):
        self.writes: list[tuple[str, MeetingCapture]] = []
        self.cards: list[tuple[str, CardCapture]] = []

    def write(self, venue: str, capture: MeetingCapture) -> int:
        self.writes.append((venue, capture))
        return len(capture.rows)

    def write_post_times(self, venue: str, times: dict[int, datetime]) -> None:
        pass

    def write_published(self, venue, races, seen_utc, unpublished_utc=None) -> None:
        pass

    def write_cards(self, venue: str, capture: CardCapture) -> int:
        self.cards.append((venue, capture))
        return len(capture.races) + len(capture.runners)


@dataclass
class Run:
    net: Net
    store: FakeStore
    summary: object
    cfg: dict
    marker: Path
    _pool_times: dict | None = field(default=None, repr=False, compare=False)

    @property
    def meetings(self) -> dict[str, dict[int, datetime]]:
        return self.net.meetings

    def pool_times(self) -> dict[tuple[str, int, str], list[datetime]]:
        """(venue, race, pool) -> the instants of the rows the store wrote, sorted (#801)."""
        if self._pool_times is None:
            out: dict[tuple[str, int, str], set[datetime]] = {}
            for venue, capture in self.store.writes:
                for row in capture.rows:
                    n = int(row["race_id"].rsplit(":", 1)[1])
                    out.setdefault((venue, n, row["pool"]), set()).add(row["snapshot_utc"])
            self._pool_times = {key: sorted(times) for key, times in out.items()}
        return self._pool_times


def simulate(
    meetings,
    cfg: dict,
    marker: Path,
    blocks=(),
    start: datetime | None = None,
    die_after=None,
    fail: str | None = None,
) -> Run:
    """A race day from `start` (07:00, the first window, by default: no day-before probe) to its
    end, on a site at jra.yaml's rate, with `resume` making a site at any rate. With `die_after`
    n the run ends (Died) at its first sleep once n blocks have been answered; summary None.
    `fail`: Net's (#801)."""
    clock = Clock(start or jst(7, 0), die_after=die_after)
    net = Net(clock, meetings, cfg, blocks=list(blocks), fail=fail)
    clock.net = net
    store = FakeStore()
    site = FakeSite(net, jra_rate())
    try:
        summary = run_day(DAY, site, store, config=cfg, now=clock.now, sleep=clock.sleep,
                          block_marker=marker, resume=net.resume)  # fmt: skip
    except Died:
        if die_after is None:
            raise
        summary = None
    assert net.defects == [], net.defects[:5]
    return Run(net, store, summary, cfg, marker)


# One simulation per key, shared by this module and those that import it (#801: the card and
# capture-priority tests read the same days), within one process.
_SIM_CACHE: dict[tuple, Run] = {}
STARTS = {None: None, "evening-before": jst(17, 0, day=EVE)}  # the day-before probe's start


class Sims:
    """One simulation per (venues, card, rate, hot_races and cards changes, failing calls, start),
    shared by the tests; `keep=False` runs one without keeping it (a one-off: memory)."""

    def __init__(self, root: Path):
        self.root = root

    def run(self, venues: int, card_name: str, rate: float | None = None, hot=None, *,
            cards=None, fail: str | None = None, start: str | None = None,
            keep: bool = True) -> Run:  # fmt: skip
        key = (venues, card_name, rate, tuple(sorted((hot or {}).items())),
               tuple(sorted((cards or {}).items())), fail, start)  # fmt: skip
        if key in _SIM_CACHE:
            return _SIM_CACHE[key]
        cfg = jra_schedule()
        if rate is not None:
            cfg = with_rate(cfg, venues, rate)
        cfg["hot_races"].update(hot or {})
        if cards:
            cfg["cards"] = {**cfg.get("cards", {}), **cards}
        marker = self.root / f"jra-block-{len(_SIM_CACHE)}-{int(keep)}.txt"
        run = simulate(card(venues, *CARDS[card_name]), cfg, marker, start=STARTS[start],
                       fail=fail)  # fmt: skip
        if keep:
            _SIM_CACHE[key] = run
        return run


@pytest.fixture(scope="module")
def sims(tmp_path_factory) -> Sims:
    return Sims(tmp_path_factory.mktemp("sims"))


# ---------------------------------------------------------------- what the fake saw


def captured_at(run: Run, venue: str, race: int, since: datetime | None = None) -> list[datetime]:
    """When `race` of `venue` was captured in tier 1 (sent and answered), from `since` on."""
    return [
        c.t
        for c in run.net.calls
        if c.kind == "capture" and c.venue == venue and c.races and race in c.races
        and c.status is None and not c.refused and (since is None or c.t >= since)
    ]  # fmt: skip


def longest_gap(times: list[datetime], lo: datetime, hi: datetime) -> tuple[float, datetime]:
    """The longest gap between lo, the times inside [lo, hi] and hi; and where it starts."""
    edges = [lo, *sorted(t for t in times if lo <= t <= hi), hi]
    return max((secs(b - a), a) for a, b in zip(edges, edges[1:], strict=False))


def floor_misses(run: Run) -> list[str]:
    """Races with a gap over floor_s from 09:30 to their T-15."""
    floor_s, w, out = floor_grain(run.cfg), jst(9, 30), []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            t15 = post - timedelta(minutes=FLOOR_END_MIN)
            if t15 <= w:
                continue
            gap, at = longest_gap(captured_at(run, venue, n), w, t15)
            if gap > floor_s + EPS:
                out.append(f"{venue} {n} (post {hhmm(post)}): {gap:.1f} s from {hhmm(at)}")
    return out


def hot_misses(run: Run) -> list[str]:
    """Races with a gap over every_s inside their hot window, its edges included."""
    hot, grain, out = run.cfg["hot_races"], hot_grain(run.cfg), []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            lo = post - timedelta(minutes=hot["within_min"])
            hi = post + timedelta(minutes=hot["after_post_min"])
            gap, at = longest_gap(captured_at(run, venue, n), lo, hi)
            if gap > grain + EPS:
                out.append(f"{venue} {n} (post {hhmm(post)}): {gap:.1f} s from {hhmm(at)}")
    return out


def post_times(run: Run) -> dict[str, datetime]:
    return {
        f"jra:{DAY.isoformat()}:{venue}:{n:02d}": post
        for venue, races in run.meetings.items()
        for n, post in races.items()
    }


def tier1_rows(run: Run) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {venue: [] for venue in run.meetings}
    for venue, capture in run.store.writes:
        out[venue] += [r for r in capture.rows if r["pool"] in TIER1]
    return out


def health_misses(run: Run) -> list[str]:
    """The health line's own metric: health.gaps_inside over the written tier-1 rows."""
    rows = [r for rs in tier1_rows(run).values() for r in rs]
    gaps = gaps_inside(rows, post_times(run), run.cfg["hot_races"]["within_min"])
    return [f"{rid}: {gap:.1f} s" for rid, gap in sorted(gaps.items()) if gap > MAX_GAP_S + EPS]


def alerts(run: Run) -> list[str]:
    lines = health_lines(run.summary, tier1_rows(run), post_times(run))
    return [line for line in lines if line.startswith("ALERT")]


def first_end(run: Run) -> datetime:
    after = timedelta(minutes=run.cfg["after_last_race_min"])
    return min(max(races.values()) + after for races in run.meetings.values())


def rate_misses(run: Run, rate: float) -> list[str]:
    """Captures from 09:30 until the first venue ends that were not sent at `rate`."""
    lo, hi = jst(9, 30), first_end(run)
    return [
        f"{hhmm(c.t)} {c.venue} at {c.rps} req/s"
        for c in run.net.calls
        if c.kind == "capture" and lo <= c.t < hi and abs(c.rps - rate) > EPS
    ]


def misses(run: Run) -> dict[str, list[str]]:
    return {
        f"gap over floor_s {floor_grain(run.cfg):g} s from 09:30 to T-15": floor_misses(run),
        f"gap over every_s {hot_grain(run.cfg):g} s while hot": hot_misses(run),
        f"health.gaps_inside over MAX_GAP_S {MAX_GAP_S}": health_misses(run),
    }


def describe(found: dict[str, list[str]], run: Run) -> str:
    races = sum(len(r) for r in run.meetings.values())
    return " | ".join(f"{name}: {len(v)} of {races} races: {v[:4]}" for name, v in found.items())


def assert_day_ended(run: Run) -> None:
    assert set(run.summary.venues) == set(run.meetings), sorted(run.summary.venues)
    for venue, vs in run.summary.venues.items():
        assert vs.stopped == "ended", (venue, vs.stopped)
        assert (vs.failures, vs.wrong_meeting) == (0, 0), (venue, vs)


# ---------------------------------------------------------------- the DoD: both bounds


@pytest.mark.parametrize(
    ("venues", "card_name"),
    [(2, "358"), (2, "358-later"), (3, "358"), (3, "358-later")],
    ids=["2-venues-358", "2-venues-358-later", "3-venues-358", "3-venues-358-later"],
)
def test_every_race_keeps_the_floor_and_every_hot_race_the_hot_grain_at_the_day_s_rate(
    sims, venues, card_name
):
    run = sims.run(venues, card_name)
    base = jra_rate()
    rate = day_rate(run.cfg, venues, base)
    if venues == 3:
        assert rate > base, f"three venues at {rate} requests a second: venue_rates (#387)"
    assert_day_ended(run)
    kinds = {c.kind for c in run.net.calls}
    assert {"results", "tier2"} <= kinds, f"results polls and tier 2 ride on the rounds: {kinds}"
    assert rate_misses(run, rate) == [], rate_misses(run, rate)[:4]
    if rate == base:
        assert run.net.made == [], f"a day at its site's rate made new sites: {run.net.made}"
    found = {name: v for name, v in misses(run).items() if v}
    assert not found, f"at {rate} req/s: " + describe(found, run)
    assert alerts(run) == [], alerts(run)


def test_the_day_s_rate_is_the_owner_s_at_every_venue_count(sims):
    """#801 (the owner, 2026-11-30: "go with 2.5 req/s for the logger"; it replaces #387's lowest
    rate on a 0.05 grid): a day of one, two or three venues goes on, once its venues are known, on
    one fresh site at logger.yaml's rate, the owner's 2.5, sends every capture from 09:30 at it, and
    keeps #387's tier-1 bounds."""
    for venues in (1, 2, 3):
        run = sims.run(venues, "358")
        rate = owner_rate(run.cfg, venues)
        assert_day_ended(run)
        assert [r for _, r in run.net.made] == [pytest.approx(rate)], (venues, run.net.made)
        assert rate_misses(run, rate) == [], rate_misses(run, rate)[:4]
        found = {name: v for name, v in misses(run).items() if v}
        assert not found, f"{venues} venues at {rate} req/s: " + describe(found, run)


def test_the_floor_and_the_hot_grain_come_from_the_schedule(sims):
    # Two venues at 2 req/s with a 50 s hot grain and a 240 s floor: a constant 60 or 300 misses.
    hot = {"every_s": 50, "floor_s": 240}
    run = sims.run(2, "358", 2.0, hot=hot)
    assert_day_ended(run)
    assert rate_misses(run, 2.0) == [], rate_misses(run, 2.0)[:4]
    found = {name: v for name, v in misses(run).items() if v}
    assert not found, f"hot_races {hot}: " + describe(found, run)


# ---------------------------------------------------------------- #801: every pool, the cards


def pools_of(cfg: dict) -> list[str]:
    """Every pool the schedule logs: tier 1's, then tier 2's."""
    return [*cfg["pools"], *((cfg.get("tier2") or {}).get("pools") or [])]


def day_rate_of(run: Run) -> float:
    return day_rate(run.cfg, len(run.meetings), jra_rate())


def owner_rate(cfg: dict, venues: int) -> float:
    """The day's rate as logger.yaml ships it, checked against the owner's: OWNER_RPS at every
    venue count (#801, the owner's answer of 2026-11-30). A test never picks the rate."""
    rate = day_rate(cfg, venues, jra_rate())
    assert abs(rate - OWNER_RPS) < EPS, (
        f"{venues} venues at {rate} req/s: the owner's rate for the logger is {OWNER_RPS} at every "
        "venue count (#801, 2026-11-30)"
    )
    return rate


def race_floor_spans(run: Run, post: datetime) -> list[tuple[datetime, datetime, float]]:
    """(start, end, bound) of the spans a race's floor holds over (#801): from 07:00 to 09:30 and
    from 09:30 to its T-15, each from its window's start; after a day-before open, from the open
    to 09:30 in one. The bound is floor_s, or the span's round interval when that is coarser (no
    capture comes between two rounds: a 240 s floor in 300 s rounds is every round)."""
    windows = sorted((jst(*(int(x) for x in w["from"].split(":"))), float(w["every_s"]))
                     for w in run.cfg["windows"])  # fmt: skip
    (w1, e1), (w2, e2) = windows
    floor_s = floor_grain(run.cfg)
    opened = run.summary.sales_open_utc
    if opened is not None:
        night = float(run.cfg["day_before"]["every_s"])
        return [(opened, w2, max(floor_s, night, e1))]
    return [(w1, w2, max(floor_s, e1)),
            (w2, post - timedelta(minutes=FLOOR_END_MIN), max(floor_s, e2))]  # fmt: skip


@dataclass(frozen=True)
class Gap:
    """A pool's longest gap in one span of a race, beside the span's bound and grain (#801)."""

    venue: str
    race: int
    pool: str
    post: datetime
    gap: float
    at: datetime  # where the gap starts
    bound: float  # what a guarantee would allow
    grain: float  # what GAP_CEILING multiplies: every_s while hot, the span's bound for the floor

    @property
    def over(self) -> bool:
        return self.gap > self.bound + EPS

    def __str__(self) -> str:
        return (f"{self.venue} {self.race} {self.pool} (post {hhmm(self.post)}): {self.gap:.1f} s "
                f"from {hhmm(self.at)}")  # fmt: skip


def pool_hot_gaps(run: Run) -> list[Gap]:
    """Every (race, pool)'s longest gap from post - within_min to post, both edges included,
    against every_s + 1/rate (#801)."""
    times, within = run.pool_times(), run.cfg["hot_races"]["within_min"]
    grain = hot_grain(run.cfg)
    bound = grain + 1.0 / day_rate_of(run)
    out = []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            for pool in pools_of(run.cfg):
                lo = post - timedelta(minutes=within)
                gap, at = longest_gap(times.get((venue, n, pool), []), lo, post)
                out.append(Gap(venue, n, pool, post, gap, at, bound, grain))
    return out


def pool_floor_gaps(run: Run) -> list[Gap]:
    """Every (race, pool)'s longest gap in each of its floor spans, against the span's bound."""
    times, out = run.pool_times(), []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            for pool in pools_of(run.cfg):
                got = times.get((venue, n, pool), [])
                for lo, hi, bound in race_floor_spans(run, post):
                    if hi <= lo:
                        continue
                    gap, at = longest_gap(got, lo, hi)
                    out.append(Gap(venue, n, pool, post, gap, at, bound, bound))
    return out


def pool_hot_misses(run: Run) -> list[str]:
    """(race, pool) with a gap over every_s + 1/rate from post - within_min to post (#801)."""
    return [str(g) for g in pool_hot_gaps(run) if g.over]


def pool_floor_misses(run: Run) -> list[str]:
    """(race, pool) with a gap over its bound in one of its floor spans (#801)."""
    return [str(g) for g in pool_floor_gaps(run) if g.over]


def tier2_pools(cfg: dict) -> list[str]:
    return list((cfg.get("tier2") or {}).get("pools") or TIER2)


def measured_rule_breaks(gaps: list[Gap], cfg: dict, what: str) -> list[str]:
    """#801's rule over one bound (the owner, 2026-11-30): tier 1's pools never over it (#387's
    guarantee); tier 2's measured, at most T2_RACES_MAX races over it and no gap over GAP_CEILING x
    its grain. Returns what breaks the rule (nothing: it holds)."""
    t2 = set(tier2_pools(cfg))
    out = []
    tier1 = [g for g in gaps if g.pool not in t2 and g.over]
    if tier1:
        out.append(f"{what}: {len(tier1)} tier-1 (race, pool) over the bound (#387's guarantee): "
                   f"{[str(g) for g in tier1[:6]]}")  # fmt: skip
    over = [g for g in gaps if g.pool in t2 and g.over]
    races = sorted({(g.venue, g.race) for g in over})
    if len(races) > T2_RACES_MAX:
        out.append(f"{what}: {len(races)} races with a tier-2 pool over the bound, the ceiling "
                   f"{T2_RACES_MAX}: {[str(g) for g in over[:6]]}")  # fmt: skip
    worst = [g for g in over if g.gap > GAP_CEILING * g.grain + EPS]
    if worst:
        out.append(f"{what}: tier-2 gaps over {GAP_CEILING:g} x the grain: "
                   f"{[str(g) for g in worst[:6]]}")  # fmt: skip
    return out


def card_stretch(post: datetime, t: datetime, grid) -> int | None:
    """The card grid value whose stretch [post - g, post - next smaller g) holds `t` (#426)."""
    values = sorted(set(grid), reverse=True)
    for i, g in enumerate(values):
        nxt = values[i + 1] if i + 1 < len(values) else 0
        if post - timedelta(minutes=g) <= t < post - timedelta(minutes=nxt):
            return g
    return None


def card_misses(run: Run) -> list[str]:
    """(race, card grid value) without exactly one successful card capture in its stretch that
    starts within cards.within_s after the point (#801)."""
    cards = run.cfg["cards"]
    grid, within = cards["grid_min"], float(cards.get("within_s", CARD_WITHIN_S))
    calls = [c for c in run.net.calls if c.kind == "cards" and c.ok]
    out = []
    for venue, races in run.meetings.items():
        mine = [c for c in calls if c.venue == venue]
        for n, post in races.items():
            for g in grid:
                due = post - timedelta(minutes=g)
                got = [c.t for c in mine if n in c.races and card_stretch(post, c.t, grid) == g]
                if len(got) != 1 or not due <= got[0] <= due + timedelta(seconds=within) + EPS_T:
                    out.append(f"{venue} {n} T-{g} (due {hhmm(due)}): {[hhmm(t) for t in got]}")
    return out


EPS_T = timedelta(microseconds=1)


def card_rule_breaks(run: Run) -> list[str]:
    """#801's measured rule for the cards: at most CARD_MISSES_MAX grid points a day missing
    their one capture within within_s."""
    missed = card_misses(run)
    if len(missed) <= CARD_MISSES_MAX:
        return []
    points = sum(len(r) for r in run.meetings.values()) * len(run.cfg["cards"]["grid_min"])
    return [f"{len(missed)} of {points} card points not captured once within their window, the "
            f"ceiling {CARD_MISSES_MAX}: {missed[:6]}"]  # fmt: skip


def rule_breaks(run: Run) -> list[str]:
    """Everything that breaks #801's rule at a day's rate: #387's tier-1 bounds, tier 1's pools
    within both bounds, and tier 2 and the cards under their ceilings."""
    found = [f"{name}: {v[:4]}" for name, v in misses(run).items() if v]
    return [*found,
            *measured_rule_breaks(pool_hot_gaps(run), run.cfg, "from T-20 to post"),
            *measured_rule_breaks(pool_floor_gaps(run), run.cfg, "in a floor span"),
            *card_rule_breaks(run)]  # fmt: skip


def tier2_inside_t20(run: Run, venue: str, race: int, post: datetime) -> list[datetime]:
    within = timedelta(minutes=run.cfg["hot_races"]["within_min"])
    pools = tier2_pools(run.cfg)
    times = run.pool_times()
    return sorted({t for p in pools for t in times.get((venue, race, p), [])
                   if post - within <= t <= post})  # fmt: skip


def health_fields(run: Run) -> dict[str, dict[str, str]]:
    """Each venue's key=value fields on the day's health line, every pool's rows given."""
    rows: dict[str, list[dict]] = {v: [] for v in run.meetings}
    for venue, capture in run.store.writes:
        rows[venue] += capture.rows
    out: dict[str, dict[str, str]] = {}
    for line in health_lines(run.summary, rows, post_times(run), pools=pools_of(run.cfg)):
        tokens = line.split()
        if line.startswith("ALERT"):
            continue
        (venue,) = [v for v in run.meetings if v in tokens[:2]]
        assert venue not in out, f"two health lines for {venue}"
        out[venue] = dict(t.split("=", 1) for t in tokens if "=" in t)
    assert set(out) == set(run.meetings), sorted(out)
    return out


def health_gap_disagreements(run: Run) -> list[str]:
    """Where the day's health line does not report the gaps the simulation measured (#801: tier
    2's grain is measured, so it is on the line): pool_gap_t20_s, each pool's largest gap from T-20
    to post over the venue's races, to the second; tier2_t20, the tier-2 captures there."""
    fields, out = health_fields(run), []
    gaps = pool_hot_gaps(run)
    for venue, races in run.meetings.items():
        f = fields[venue]
        parts = [p for p in f.get("pool_gap_t20_s", "").split(",") if p]
        reported = dict(part.split(":", 1) for part in parts)
        for pool in pools_of(run.cfg):
            worst = max(g.gap for g in gaps if g.venue == venue and g.pool == pool)
            got = reported.get(pool)
            if got is None or abs(float(got) - worst) > 0.5 + EPS:
                out.append(f"{venue} {pool}: pool_gap_t20_s {got}, measured {worst:.1f} s")
        t2 = sum(len(tier2_inside_t20(run, venue, n, post)) for n, post in races.items())
        if f.get("tier2_t20") != str(t2):
            out.append(f"{venue}: tier2_t20={f.get('tier2_t20')}, measured {t2}")
    return out


def health_card_disagreements(run: Run) -> list[str]:
    """Where the day's health line's cards=<captured>/<due> is not what the simulation measured:
    of every race's grid points, those with a successful card capture starting within within_s
    after the point (#801)."""
    fields, out = health_fields(run), []
    cards = run.cfg["cards"]
    grid, within = cards["grid_min"], timedelta(seconds=float(cards.get("within_s", CARD_WITHIN_S)))
    for venue, races in run.meetings.items():
        ok = [c for c in run.net.calls if c.kind == "cards" and c.venue == venue and c.ok]
        captured = sum(
            1
            for n, post in races.items()
            for g in grid
            if any(n in c.races and timedelta(0) <= c.t - (post - timedelta(minutes=g)) <= within
                   for c in ok)
        )  # fmt: skip
        want = f"{captured}/{len(races) * len(grid)}"
        if fields[venue].get("cards") != want:
            out.append(f"{venue}: cards={fields[venue].get('cards')}, measured {want}")
    return out


def assert_the_shipped_day(run: Run, venues: int) -> float:
    """A simulated day at logger.yaml's rate: the owner's, every venue to its end, every capture
    from 09:30 at the rate, every pool logged. Returns the rate."""
    rate = owner_rate(run.cfg, venues)
    assert_day_ended(run)
    assert rate_misses(run, rate) == [], rate_misses(run, rate)[:4]
    assert set(pools_of(run.cfg)) == set(TIER1) | set(TIER2), pools_of(run.cfg)
    return rate


def assert_every_pool_hot(run: Run, venues: int) -> None:
    """From T-20 to post at the day's rate: tier 1's pools within every_s + 1/rate, tier 2's under
    #801's ceilings, and the health line reporting the gaps and tier 2's captures it measured."""
    rate = assert_the_shipped_day(run, venues)
    broken = measured_rule_breaks(pool_hot_gaps(run), run.cfg, "from T-20 to post")
    assert not broken, f"{venues} venues at {rate} req/s: {broken}"
    wrong = health_gap_disagreements(run)
    assert not wrong, f"the health line does not report the day's gaps: {wrong[:6]}"


@pytest.mark.parametrize("card_name", CARD_NAMES)
def test_every_pool_of_a_hot_race_is_captured_every_60_s_at_three_venues(sims, card_name):
    """The owner's grain (decision 3c), under the owner's rule at 2.5 (#801, 2026-11-30): tier 1's
    five pools every every_s (+ one request's spacing) from T-20 to post, guaranteed; tier 2's
    three measured: on the health line as measured, and under the regression ceilings."""
    assert_every_pool_hot(sims.run(3, card_name), 3)


@pytest.mark.parametrize("card_name", CARD_NAMES)
def test_every_pool_of_a_hot_race_is_captured_every_60_s_at_two_venues(sims, card_name):
    """As at three venues: two venues run at the owner's 2.5 too (#801)."""
    assert_every_pool_hot(sims.run(2, card_name), 2)


@pytest.mark.parametrize(
    ("venues", "card_name", "start"),
    [(2, "358", None), (2, "358-later", None), (3, "358", None), (3, "358-later", None),
     (3, "358", "evening-before")],
    ids=["2-venues-358", "2-venues-358-later", "3-venues-358", "3-venues-358-later",
         "3-venues-358-from-the-evening-before"],
)  # fmt: skip
def test_every_pool_of_every_race_is_captured_every_300_s_outside_the_hot_window(
    sims, venues, card_name, start
):
    """The 5-minute grain elsewhere (decision 3c), under the owner's rule at 2.5 (#801): in each
    floor span tier 1's pools within the span's bound, guaranteed; tier 2's measured, under the
    regression ceilings."""
    run = sims.run(venues, card_name, start=start)
    rate = assert_the_shipped_day(run, venues)
    if start is not None:
        assert run.summary.sales_open_utc is not None, "the evening-before run never opened"
    broken = measured_rule_breaks(pool_floor_gaps(run), run.cfg, "in a floor span")
    assert not broken, f"{venues} venues at {rate} req/s: {broken}"


def test_every_pool_s_grain_and_the_card_window_come_from_the_schedule(sims):
    # Two venues at 2.5 req/s with a 50 s hot grain, a 240 s floor and the cards within 40 s, under
    # #801's rule (tier 1 guaranteed, tier 2 and the cards under their ceilings): a constant 60,
    # 300 or 60 puts tier 2's pools of most races, or most card points, over the bound.
    hot, cards = {"every_s": 50, "floor_s": 240}, {"within_s": 40}
    run = sims.run(2, "358", OWNER_RPS, hot=hot, cards=cards)
    assert_day_ended(run)
    assert rate_misses(run, OWNER_RPS) == [], rate_misses(run, OWNER_RPS)[:4]
    broken = rule_breaks(run)
    assert not broken, f"hot_races {hot}, cards {cards}: {broken}"


# ---------------------------------------------------------------- a block does not end the day


BLOCK_ALERT = re.compile(r"block|403|429", re.IGNORECASE)


def blocked_calls(run: Run) -> list[Call]:
    return [c for c in run.net.calls if c.status is not None]


def after_cooldown(run: Run, block: Call, cooldown_min: float) -> list[Call]:
    """The calls after `block`, checked: none inside the cooldown, the first within 320 s of
    its end."""
    later = [c for c in run.net.calls if c.t > block.t]
    assert later, f"nothing after the block at {hhmm(block.t)}: the day ended"
    end = block.t + timedelta(minutes=cooldown_min)
    assert later[0].t >= end, f"a call at {hhmm(later[0].t)}, inside the cooldown to {hhmm(end)}"
    assert later[0].t < end + timedelta(seconds=320), f"resumed only at {hhmm(later[0].t)}"
    return later


def assert_block_alerts(run: Run) -> None:
    lines = alerts(run)
    for venue in run.meetings:
        named = [x for x in lines if x.split()[1:2] == [venue]]
        assert any(BLOCK_ALERT.search(x) for x in named), (
            f"{venue}: no ALERT names the block: {lines}"
        )


def assert_hot_grain_on(run: Run, since: datetime) -> None:
    """The full schedule: every race whose hot window starts 300 s after `since` or later is
    captured at least 10 times in it (the floor alone gives about 5)."""
    hot = run.cfg["hot_races"]
    thin = []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            lo = post - timedelta(minutes=hot["within_min"])
            if lo < since + timedelta(seconds=300):
                continue
            hi = post + timedelta(minutes=hot["after_post_min"])
            got = [t for t in captured_at(run, venue, n) if lo <= t <= hi]
            if len(got) < 10:
                thin.append(f"{venue} {n}: {len(got)} captures while hot")
    assert thin == [], f"the hot grain stopped after {hhmm(since)}: {thin[:4]}"


def assert_floor_only(run: Run, since: datetime) -> None:
    """From `since`: every race at least every floor_s up to its post, and none captured more
    than twice in any floor_s span (no hot grain)."""
    floor_s = floor_grain(run.cfg)
    span = timedelta(seconds=floor_s)
    over, crowded = [], []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            times = captured_at(run, venue, n, since=since)
            for i, t in enumerate(times):
                inside = [u for u in times[i:] if u <= t + span]
                if len(inside) > 2:
                    crowded.append(f"{venue} {n}: {len(inside)} from {hhmm(t)}")
                    break
            if post > since:
                gap, at = longest_gap(times, since, post)
                if gap > floor_s + EPS:
                    over.append(f"{venue} {n} (post {hhmm(post)}): {gap:.1f} s from {hhmm(at)}")
    assert crowded == [], f"captured at the hot grain from {hhmm(since)}: {crowded[:4]}"
    assert over == [], f"the floor missed from {hhmm(since)}: {over[:4]}"


def resume_rate_of(cfg: dict) -> float:
    rate = float(cfg["on_block"].get("resume_requests_per_second") or 0.0)
    assert rate > 0, f"on_block {cfg['on_block']}: no resume rate"
    return rate


@pytest.mark.parametrize(
    ("status", "changes"),
    [(403, {}), (429, {"cooldown_min": 10, "resume_requests_per_second": 1.2})],
    ids=["403-as-shipped", "429-other-cooldown-and-rate"],
)
def test_a_first_block_pauses_then_the_day_goes_on_at_the_resume_rate_and_alerts(
    tmp_path, status, changes
):
    cfg = jra_schedule()
    cfg["on_block"] = {**cfg["on_block"], **changes}
    cooldown = cooldown_of(cfg)
    resume_rps = resume_rate_of(cfg)
    meetings = card(3, *CARDS["358"])
    run = simulate(meetings, cfg, tmp_path / "jra-block.txt", blocks=[(jst(8, 0), status)])

    (block,) = blocked_calls(run)
    assert [c for c in run.net.calls if c.refused] == [], "a call to the site that was blocked"
    later = after_cooldown(run, block, cooldown)
    made = [(t, r) for t, r in run.net.made if t >= block.t]
    assert len(made) == 1 and abs(made[0][1] - resume_rps) < EPS, f"sites made after it: {made}"
    slow = [c for c in later if abs(c.rps - resume_rps) > EPS]
    assert slow == [], f"after the block, calls not at {resume_rps} req/s: {slow[:3]}"

    # the day goes on, every venue to its end, with the full schedule: the hot grain still runs
    assert run.summary.stopped is None, run.summary.stopped
    assert_day_ended(run)
    assert_hot_grain_on(run, later[0].t)
    assert_block_alerts(run)


def test_a_second_block_drops_to_the_floor_only_and_the_day_still_goes_on(tmp_path):
    cfg = jra_schedule()
    cooldown = cooldown_of(cfg)
    resume_rps = resume_rate_of(cfg)
    meetings = card(3, *CARDS["358"])
    blocks = [(jst(8, 0), 403), (jst(10, 30), 429)]
    run = simulate(meetings, cfg, tmp_path / "jra-block.txt", blocks=blocks)

    first, second = blocked_calls(run)
    assert [c for c in run.net.calls if c.refused] == [], "a call to a site that was blocked"
    after_cooldown(run, first, cooldown)
    later = after_cooldown(run, second, cooldown)
    made = [r for t, r in run.net.made if t >= first.t]
    assert len(made) == 2 and made[0] == pytest.approx(resume_rps), f"sites made: {made}"
    assert made[1] <= resume_rps + EPS, f"the floor-only step at {made[1]} req/s"
    fast = [c for c in later if c.rps > resume_rps + EPS]
    assert fast == [], f"after the second block, calls over {resume_rps} req/s: {fast[:3]}"
    assert run.summary.stopped is None, run.summary.stopped
    assert_day_ended(run)
    assert_floor_only(run, later[0].t)
    assert_block_alerts(run)


def test_no_later_block_ends_the_day_and_a_host_that_keeps_refusing_gets_one_request_a_pause(
    tmp_path,
):
    # A third block at 12:00, and the host refusing every request until 13:00.
    cfg = jra_schedule()
    cooldown = cooldown_of(cfg)
    resume_rps = resume_rate_of(cfg)
    meetings = card(3, *CARDS["358"])
    hard = (jst(12, 0), jst(13, 0))
    blocks = [(jst(8, 0), 403), (jst(10, 30), 429), (*hard, 403)]
    marker = tmp_path / "jra-block.txt"
    run = simulate(meetings, cfg, marker, blocks=blocks)

    refused = blocked_calls(run)
    assert len(refused) >= 3, f"{len(refused)} blocks: a block ended the day"
    assert [c for c in run.net.calls if c.refused] == [], "a call to a site that was blocked"
    for block in refused:  # every pause the same: nothing inside it, the next call soon after
        after_cooldown(run, block, cooldown)
    while_hard = [c for c in refused if hard[0] <= c.t < hard[1]]
    most = secs(hard[1] - hard[0]) / (60 * cooldown) + 1
    assert 1 <= len(while_hard) <= most, (
        f"{len(while_hard)} requests while the host refused for an hour ({most:.0f} at most)"
    )
    second = refused[1]
    made = [r for t, r in run.net.made if t > second.t]
    assert made and max(made) <= resume_rps + EPS, f"sites made after the second block: {made}"
    fast = [c for c in run.net.calls if c.t > second.t and c.rps > resume_rps + EPS]
    assert fast == [], f"after the second block, calls over {resume_rps} req/s: {fast[:3]}"

    # the day goes on to its end, the floor only once the host answers again
    assert run.summary.stopped is None, run.summary.stopped
    assert_day_ended(run)
    resumed = min(c.t for c in run.net.calls if c.t > refused[-1].t)
    assert_floor_only(run, resumed)
    assert_block_alerts(run)
    text = marker.read_text(encoding="utf-8")
    assert HOST in text and DAY.isoformat() in text, text


@pytest.mark.parametrize(
    ("blocks", "when"),
    [(1, "during"), (1, "after"), (2, "during"), (2, "after")],
    ids=["1-block-during-the-pause", "1-block-after-it", "2-blocks-during", "2-blocks-after"],
)
def test_a_restart_on_a_blocked_day_waits_out_the_pause_then_logs_at_the_marker_s_level(
    tmp_path, blocks, when
):
    # The logger dies in the pause after its block(s); a new run_day starts on the same marker.
    cfg = jra_schedule()
    cooldown = cooldown_of(cfg)
    resume_rps = resume_rate_of(cfg)
    meetings = card(3, *CARDS["358"])
    marker = tmp_path / "jra-block.txt"
    scripted = [(jst(8, 0), 403), (jst(8, 45), 429)][:blocks]
    died = simulate(meetings, cfg, marker, blocks=scripted, die_after=blocks)
    assert len(blocked_calls(died)) == blocks, blocked_calls(died)
    assert died.summary is None, "the first run went on: it did not pause after its block"
    last = blocked_calls(died)[-1].t
    pause = timedelta(minutes=cooldown)
    start = last + (pause / 2 if when == "during" else pause + timedelta(minutes=2))

    run = simulate(meetings, cfg, marker, start=start)
    calls = run.net.calls
    assert calls, f"the restart at {hhmm(start)} sent nothing: the block ended the day"
    assert calls[0].t >= last + pause, f"a call at {hhmm(calls[0].t)}, inside the pause"
    soon = max(start, last + pause) + timedelta(seconds=320)
    assert calls[0].t < soon, f"the restart at {hhmm(start)} first called at {hhmm(calls[0].t)}"
    fast = [c for c in calls if c.rps > resume_rps + EPS]
    assert fast == [], f"the restart called over the resume rate {resume_rps}: {fast[:3]}"
    assert all(r <= resume_rps + EPS for _, r in run.net.made), run.net.made
    assert run.summary.stopped is None, run.summary.stopped
    assert_day_ended(run)
    if blocks == 1:
        assert_hot_grain_on(run, calls[0].t)  # one block: the full schedule at the resume rate
    else:
        assert_floor_only(run, calls[0].t)  # two: the floor only
    assert_block_alerts(run)
