"""Scheduling every JRA venue's odds captures under one request budget (ticket #24).

Ported from HKTrack's `ingest/live.py` (`poll_odds`, `_poll_loop`, `hot_races`) and
`scripts/oddsloop.sh`, which ran one loop per venue. Changes, fixing:

(f) after a 403/429 opened the breaker, the supervisor retried about every 30 s until the stop
    time. Here every CircuitOpen appends a block marker line (host, Tokyo race date) and the
    schedule's `on_block` decides the rest (below): never a retry loop.
(g) a full capture is navigation + per_race x races requests, and nothing budgeted them across
    venues. Here every round has a budget, the window's every_s x the host's requests per second:
    hot races first, nearest post first, then the venues' full cycles race by race.

The hot grain and the floor (ticket #387, logger.yaml `hot_races.every_s` and `floor_s`, JRA only):
each race is planned by its own deadline (VenueState.captured: when its latest capture started):
a hot race at least every every_s, every other race whose post is ahead at least every floor_s
(counted from the window in force). A round plans the races its next round would be late for
first, then those the next round might miss (it may start them anywhere in its every_s), then
the races a venue in the round takes along, then the floor's work ahead at a pace, then the full
cycles of races never captured. In run_day a round's captures spend what is left of its every_s
less the results polls due in it, so rounds keep their time; a venue's post-time refresh waits
for a round with room, and a capture inside min_poll_interval_s lets another venue's go first
when that still starts it by its deadline. `venue_rates`: a day of N venues runs at the rate of
the entry with the greatest min_venues <= N, through `resume(rate)`, once its venues are known.

Tier 2 (ticket #130, logger.yaml `tier2`): each race's tier-2 pools once per grid point. Grid
point g of a race falls due at post - g and belongs to the stretch until the next smaller grid
value (the post after the last). Each round runs tier 1 first, exactly as without tier 2, then
spends only what is left of its budget on the grid points due, the stretch ending soonest first;
one that does not fit is tried again in a later round of its stretch, and one with no successful
capture when its stretch ends counts in VenueSummary.tier2_skipped. A failed tier-2 capture is
logged and never touches tier 1 (a CircuitOpen is still a block, per `on_block`).

Race cards (ticket #426, logger.yaml `cards`, JRA only): each race's 出馬表 once per grid point of
`cards.grid_min`, stretches as tier 2's (the day-before window's rounds included), a venue's due
races in one `capture_cards` call written with `write_cards`. They stay within a round's budget
and come after tier 1's hot races, the results polls and tier 2, but before tier 1's spare
full-cycle refreshes of races that are not hot (fix round 1: at 1 req/s on a three-venue day the
cards got almost nothing otherwise). Before tier 1 runs, the round works out what its due card
points cost in what the hot races, the results polls and tier 2 (planned as without the cards)
leave, and leaves out the refreshes tier 1 picked last until they fit. The planning state moves as
for the whole plan, so a refresh left out waits for the venue's next cycle and every later round,
tier 2 included, plans as without the cards; while the budget does not bind nothing changes. With
#387's grain (JRA's schedule) no tier-1 capture gives way: every one is planned by a deadline or
paces the floor, so the cards take only what tier 1, the results polls, the post-time reads and
tier 2 leave of the round, and only when they end before the next round starts, so every odds
call is the same with the cards as without. A grid point is tried once; a failed card capture is
logged and is no venue's failure (a CircuitOpen is a block, per `on_block`). A site without
`capture_cards` or a store without `write_cards` (one from before #426): no cards.

Every pool every minute from T-20 and the cards on time (ticket #801, decision 3c; logger.yaml
`tier2.grain`, `cards.within_s` and `cards.reserve_share`, JRA only). With `grain` tier 2 keeps
tier 1's grain on deadlines of its own (a VenueState of its own, `_Venue.t2`; hot until the post),
planned as tier 1's at the round's start, hot races first, in what tier 1's plan, the results polls
and the post-time reads leave of the round's budget. Tier 1 keeps the round first: tier 2 is sent
after it, in its waits for min_poll_interval_s, and before one of its jobs only when a hot tier-2
race would otherwise start past its deadline and every tier-1 job still starts by its own and ends
by the next round; a tier-2 job that does not fit is cut to the races that do. Tier 1's plan gives
way only to what cannot wait (tier 2's hot races, a card point the next round could not keep), and
only with races whose deadline is half the floor away: those planned at 09:30, from which the floor
counts. A failed tier-2 capture counts as an attempt: its hot races are due again from the next
round, after those tried before them, the others at their floor. With within_s each card grid
point is captured within within_s after the point: between rounds at the point, and in a round
from tier 2's share, up to reserve_share of the round's budget: a point the next round could not
keep takes any race not hot, one past its window (its one late try) any race but a hot one the next
round would be late for (a point inside the hot window, T-10 and T-3, that one too), the others only
tier 2's refreshes its deadlines do not need. A point is tried twice at most in its window, and late
once when it never was. A long round (every_s at least floor_s: the 07:00 window, the night) starts
each capture at its races' latest capture + every_s, so every round keeps the first's times (no
pool's gap over every_s) and the time the first round's discovery and reads took stays free for the
cards at each round's start; there the reads come last. VenueSummary.cards_captured / cards_due
count the points captured on time and those due.

Results (ticket #225, logger.yaml `results`, JRA only): each venue with post times polls the
site's `published_results` from its first post to its last post + until_min, at most every
every_s, and writes each race the first time a poll shows its official result, at the instant that
poll returned, with a lower bound: the instant the run's previous successful poll returned (None, a
late sighting, for a race shown on the run's first successful poll). Polls ride on the rounds
while odds are logged (after tier 1, ahead of tier 2's share of the budget) and set their own pace
once they end; a venue stops polling once every race with a post time is logged. A failed poll is
retried at the next one, is never a bound and is not an odds failure; a CircuitOpen is a block,
as from any site call.

The day before (ticket #358, logger.yaml `day_before`, JRA only): the race date's sales open the
evening before (about 18:30 Tokyo), and from then on every race is logged at least at JV-Link's
time-series grain. Nothing is sent before probe_from on the day before (a run started earlier
sleeps until then). From max(start, probe_from) the site's `sales_open()` is called every
probe_every_s (start to start) while before probe_until, until one says True; a run started at or
after probe_until and before the first window W calls it once, at its start (a restart in the
night resumes the window); a run started at or after W never probes. A probe that raises a
CircuitOpen is a block for the race date, as from any site call; any other failed probe is retried
at the next and is no venue's failure. The first probe that says True opens the window
(DaySummary.sales_open_utc): discovery, post times and rounds start there, every day_before.every_s,
each round capturing every race of every venue (a full cycle due every round, whatever
hot_races.all_every_s says) within its budget (every_s x the rate), until W. At the first round
from W every venue's cycle falls due at once, so no race waits longer than the night's grain across
the switch; from W the race date runs as before (its windows, hot races, tier 2, results). Without
an open (no racing that day, or the sales not open by probe_until) only the probes are sent before
W, and the day runs as without the block.

Stamp polls (ticket #1103, logger.yaml `stamp_polls`, JRA only): a live T-k board is the page
stamped post - k, and JRA publishes a page 45 to 110 s after its stamp minute, so a board is only as
fresh as our first fetch of it. For each race, each whole minute mark m (wall clock) from
post - from_min on has a Win/Place poll due at m + o for each o of offsets_s, while
m + o <= post - until_min. Polls are sent as they fall due, outside tier 1's planning: before any
site call of a round and in every wait between calls, a venue's due races in one
`capture_win_place` call written with `store.write`, at the day's rate (the same site). A poll
not sent within STAMP_DROP_S of its time (a block's pause) is dropped. The rounds see what the polls
due before their end cost: tier 1's budget, tier 2's and the cards' room leave it free. A failed
poll is logged and is no venue's failure (a CircuitOpen is a block, per `on_block`). A site
without `capture_win_place`, or a schedule without the key: no polls.

The final tier (tickets #1107, #1151; logger.yaml `final`, JRA only): the board stamped post - 2 is
the last one visible before 即PAT's T-1 close, so it is fetched on first sight, and every board the
page shows in the window is kept. A race's window is [post - from_s, post - until_s], and every
race is polled from its start to its close, whatever board it has seen. Its 単勝・複勝 page is
polled by `capture_final` (one request on the cached link) as soon as due: from the window's start,
interval_s after the race's previous poll (sent or failed), before any other site call and in every
wait. Overlapping windows share the host in turn: the poll sent is the one due longest (equal due
instants: the earlier post). Every poll is recorded at once with a `final_poll` event (race_id,
post_utc, request_utc, response_utc, stamp_utc, ok; a failed one with stamp_utc None, ok False and
its error). A poll whose page clock (`source_update_utc`) is new to the race's final polls is
written with `store.write` at once with a `board` event (race_id, stamp_utc, fetched_utc, post_utc);
the first stamped post - 2 or later also gets a `final_board` event. A race whose post - 2 board was
not fetched by its window's close gets one `final_board_missed` event. The polls are sent at the
day's rate by the same site, and the rounds see their cost (each race's polls to its close) as they
see the stamp polls'. A failed poll is retried at the next (a CircuitOpen is a block). A site
without `capture_final`, a store without `write_event`, or a schedule without the key: no final
polls.

Several sources (ticket #38, logger.yaml `sources`): `run_sources` runs each source's run_day on
a thread of its own, all at once, each with its own site (so its own host, rate and budget), store,
schedule (`source_config`), block marker and race date (#358: JRA's may be tomorrow while NAR's is
today). A block on one source's host stops that source only. Any other error escaping a source's
day stops that source only (stopped 'error'): `on_error` hears of it at once, and run_sources still
returns every source's summary.

The block policy is the schedule's `on_block`. Every block appends a marker line. Without
`ladder`, a run that finds a line for its host and date sends nothing; `cooldown_min: null` stops
the day at the first block; N pauses that source N minutes, then resumes once: on
`resume(rate)`'s site when run_day is given `resume` (NAR: a fresh Fetcher at
`resume_requests_per_second`), else on the same site. A second block stops the day. With
`ladder: true` (#387, JRA: the owner's "a 403 or 429 must not end the day's logging") no block
ends the day: every block pauses cooldown_min, then the day goes on on `resume(rate)` at
resume_requests_per_second, after the first block with the full schedule and after the second
and every later one with the floor only (hot races at floor_s too, in the finest window's
rounds). A run that finds lines for its host and date waits out the pause after the latest, then
logs at the level they give. DaySummary.blocks holds every block's status, the marker's too.

`plan_round` is pure. `run_day` drives it with an injected clock (`now`, `sleep`) and reaches the
site and the store only through the protocols below. `config` is a mapping shaped like
`countries/japan/config/logger.yaml`. Window and stop times are Asia/Tokyo wall-clock times; every
instant is an aware datetime, and post times are UTC.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from horsetrack.core.ingest.fetcher import CircuitOpen, FetchError
from horsetrack.countries.japan.jra.capture import (
    CardCapture,
    MeetingCapture,
    NotListed,
    WrongMeeting,
)

log = logging.getLogger(__name__)

JST = ZoneInfo("Asia/Tokyo")
# A JRA meeting's usual card: the cost basis of a capture whose races are not known yet.
RACES_IF_UNKNOWN = 12
_EPS = 1e-9
# What a failed site call can raise without ending the day (CircuitOpen does end it). ValueError is
# the capture's verdict on an error page.
_CALL_ERRORS = (WrongMeeting, NotListed, FetchError, ValueError)
_RESULTS_REQUESTS = 2  # a results poll: the レース結果 menu and the meeting's race list
_FIT_S = 1e-3  # #801: a capture ending this little past its window still fits (clock rounding)
STAMP_DROP_S = 60.0  # #1103: a stamp poll not sent this long after its time is dropped
FINAL_STAMP = timedelta(minutes=2)  # #1107: the final tier's board, stamped post - 2
_FINAL_REQUESTS = 1  # #1107: a final poll, the race's 単勝・複勝 page on its cached link


def _instant(value: Any) -> datetime | None:
    """An aware instant from a datetime or ISO text; None otherwise (no page clock)."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value
    return None


class Site(Protocol):
    source: str  # its source key, "jra" or "nar" (run_sources keys its summaries by it)
    host: str
    requests_per_second: float

    def discover(self) -> list[str]: ...

    def post_times(self, venue: str) -> dict[int, datetime]: ...  # {} = unknown

    def capture(self, venue: str, races: list[int] | None) -> MeetingCapture: ...

    def capture_tier2(self, venue: str, races: list[int]) -> MeetingCapture: ...  # with `tier2`

    def published_results(self, venue: str) -> set[int]: ...  # with `results`

    def sales_open(self) -> bool: ...  # with `day_before`: the race date's sales are open

    def capture_cards(self, venue: str, races: list[int]) -> CardCapture: ...  # with `cards`

    def capture_win_place(self, venue: str, races: list[int]) -> MeetingCapture: ...  # #1103

    def capture_final(self, venue: str, race: int) -> MeetingCapture: ...  # with `final` (#1107)


class Store(Protocol):
    def write(self, venue: str, capture: MeetingCapture) -> int: ...  # rows written

    def write_post_times(self, venue: str, times: dict[int, datetime]) -> None: ...

    # with `results`: the races first seen published at `seen_utc`, bounded below by
    # `unpublished_utc` (None: a late sighting, shown on the run's first successful poll)
    def write_published(
        self,
        venue: str,
        races: Iterable[int],
        seen_utc: datetime,
        unpublished_utc: datetime | None,
    ) -> None: ...

    def write_cards(self, venue: str, capture: CardCapture) -> int: ...  # with `cards`: rows

    def write_event(self, event: Mapping[str, Any]) -> None: ...  # with `final` (#1107)


@dataclass
class VenueState:
    """What plan_round knows of one venue. run_day stamps `last_capture` and `cycle_start` with the
    start of the round that ran the capture, so rounds every_s apart compare exactly."""

    code: str
    post_times: dict[int, datetime] = field(default_factory=dict)  # race -> post (UTC); {} unknown
    last_capture: datetime | None = None  # when the latest capture started; None: never
    cycle_start: datetime | None = None  # when the current (or last) full cycle started
    cycle_left: frozenset[int] | None = None  # races the cycle in progress still needs
    races_seen: tuple[int, ...] = ()  # race numbers captures returned (used without post times)
    stopped: str | None = None
    # race -> when its latest successful capture started (#387; run_day stamps the call's own
    # start); a race missing has never been captured
    captured: dict[int, datetime] = field(default_factory=dict)


@dataclass
class Job:
    venue: str
    races: list[int] | None  # None: every race, for a venue whose races are not known yet
    requests: int  # navigation + per_race x races
    # #387: the earliest deadline of its races (None: none, as without every_s and floor_s)
    due: datetime | None = field(default=None, compare=False, repr=False)


@dataclass
class VenueSummary:
    snapshots: int = 0  # successful captures
    rows: int = 0  # rows the store wrote
    failures: int = 0
    wrong_meeting: int = 0
    stopped: str | None = None  # 'ended', 'wrong_meeting', 'circuit_open' or 'error'
    longest_cycle_s: float = 0.0  # longest full cycle: first capture start to last capture end
    tier2_skipped: int | None = None  # grid points (race x grid value) not captured; None: off
    # #801: card grid points (race x card grid value) captured on time (within cards.within_s of
    # the point; without within_s, in their stretch) and due (races with a post time x grid
    # values); None: no cards
    cards_captured: int | None = None
    cards_due: int | None = None


@dataclass
class DaySummary:
    venues: dict[str, VenueSummary] = field(default_factory=dict)
    requests: int = 0  # requests the successful captures sent
    deferred: int = 0  # race captures a round left out for budget
    stopped: str | None = None  # 'circuit_open' when a block ended the day, 'error' (run_sources)
    sales_open_utc: datetime | None = None  # the probe that found the sales open (#358); None: none
    # the HTTP status (None: unknown) of every block of the day, the marker's included (#387)
    blocks: list[int | None] = field(default_factory=list)


# ---------------------------------------------------------------- time


def _secs(delta: timedelta) -> float:
    return delta.total_seconds()


def _wall(hhmm: str, day: date) -> datetime:
    """The UTC instant of a Tokyo wall-clock "HH:MM" on `day`."""
    at = datetime.strptime(str(hhmm), "%H:%M").time()
    return datetime.combine(day, at, tzinfo=JST).astimezone(timezone.utc)


def _windows(day: date, config: Mapping[str, Any]) -> list[tuple[datetime, float]]:
    return sorted((_wall(w["from"], day), float(w["every_s"])) for w in config["windows"])


def _every_s(now: datetime, config: Mapping[str, Any], day: date | None = None) -> float | None:
    """every_s of the window in force at `now` (windows of `day`, by default now's Tokyo date);
    None before the first window."""
    current = None
    for start, every in _windows(day or now.astimezone(JST).date(), config):
        if start <= now:
            current = every
    return current


def _is_hot(post: datetime, now: datetime, config: Mapping[str, Any]) -> bool:
    hot = config["hot_races"]
    before = timedelta(minutes=hot["within_min"])
    return post - before <= now <= post + timedelta(minutes=hot["after_post_min"])


# ---------------------------------------------------------------- cycles


def _races(state: VenueState) -> list[int]:
    """The meeting's race numbers: from the post times, else from captures; [] when unknown."""
    return sorted(state.post_times) or list(state.races_seen)


def _cycle_left(state: VenueState) -> list[int]:
    """The races the full cycle in progress still needs ([]: no cycle in progress)."""
    left = state.cycle_left or frozenset()
    return [n for n in _races(state) if n in left]


def _new_cycle_due(state: VenueState, now: datetime, config: Mapping[str, Any]) -> bool:
    every = timedelta(seconds=config["hot_races"]["all_every_s"])
    return not _cycle_left(state) and (
        state.cycle_start is None or now - state.cycle_start >= every
    )


def _cycle_due(state: VenueState, now: datetime, config: Mapping[str, Any]) -> list[int] | None:
    """The races the venue's full cycle needs at `now`: [] when none is due, None for every race of
    a meeting whose races are not known yet."""
    left = _cycle_left(state)
    if left:
        return left
    if not _new_cycle_due(state, now, config):
        return []
    races = _races(state)
    if races and config["hot_races"].get("floor_s") is not None:
        # with the floor (#387) a race with a post time and a capture is kept by its deadline
        return [n for n in races if n not in state.post_times or n not in state.captured]
    return races or None


def _race_numbers(rows: Iterable[Mapping[str, Any]]) -> set[int]:
    """Race numbers of capture rows (race_id jra:<date>:<venue>:<NN>)."""
    out = set()
    for row in rows:
        try:
            out.add(int(str(row["race_id"]).rsplit(":", 1)[-1]))
        except (KeyError, ValueError):
            continue
    return out


# ---------------------------------------------------------------- planning


def plan_round(
    now: datetime, venues: list[VenueState], config: Mapping[str, Any], rps: float
) -> list[Job]:
    """The captures of one round starting at `now`, within its budget (every_s x rps)."""
    return _plan(now, venues, config, rps)[0]


def _grain(config: Mapping[str, Any]) -> bool:
    """Whether a schedule keeps its races by deadline (#387: hot_races.every_s or floor_s)."""
    hot = config["hot_races"]
    return hot.get("every_s") is not None or hot.get("floor_s") is not None


def _window_start(now: datetime, config: Mapping[str, Any]) -> datetime | None:
    """The start of the window in force at `now` (None before the first)."""
    starts = [w for w, _ in _windows(now.astimezone(JST).date(), config) if w <= now]
    return starts[-1] if starts else None


@dataclass
class _Deadlines:
    """A round's races with hot_races.every_s or floor_s (#387), as (venue index, race)."""

    first: list[tuple[int, int]]  # the must races, then those the next round might miss
    along: list[tuple[int, int]]  # races not hot due within two rounds more: with their venue
    ahead: list[tuple[int, int]]  # races not hot and not fresh, the rest: paced
    hot: set[tuple[int, int]]
    floor_races: int  # races kept by the floor (not hot, post ahead, captured)
    dues: dict[tuple[int, int], datetime]  # each race's deadline


def _deadlines(
    now: datetime,
    eligible: list[VenueState],
    config: Mapping[str, Any],
    every: float,
    hot_first: bool = False,
) -> _Deadlines:
    """A race's deadline: a hot race's latest capture + every_s (counted from the hot window's
    start when it was captured before it), at most its latest + floor_s; a race not hot whose post
    is ahead, its latest + floor_s (counted from the window's start: the floor runs from the
    window in force). A hot race whose deadline is past its window's end is done. A must race
    (the next round would be late: age >= every_s - e, or >= floor_s - e) comes first; then a
    race whose deadline falls before the end of the next round (which may start it anywhere in
    its every_s). Each group goes by deadline, then by post. A hot race never captured, or every
    hot race without every_s, is a must at once; a race not hot never captured is the full
    cycle's. `hot_first` (#801, tier 2's): the hot races of both groups before the others."""
    hot = config["hot_races"]
    grain, floor = hot.get("every_s"), hot.get("floor_s")
    e = timedelta(seconds=every)
    # the floor counts from the window's start, so the hot grain comes first as it starts; with
    # no grain finer than the floor (the floor only) each race keeps its own deadline
    since = _window_start(now, config) if grain != floor else None
    before, after = timedelta(minutes=hot["within_min"]), timedelta(minutes=hot["after_post_min"])
    musts, soon, along, ahead, hot_set, kept = [], [], [], [], set(), 0
    dues: dict[tuple[int, int], datetime] = {}
    for i, v in enumerate(eligible):
        last = max(v.post_times.values(), default=None)
        for n, post in v.post_times.items():
            at = v.captured.get(n)
            lo, hi = post - before, post + after
            floor_due = None
            if at is not None and floor is not None:
                floor_due = max(at, since or at) + timedelta(seconds=float(floor))
            if lo <= now <= hi:
                hot_set.add((i, n))
                if at is None or grain is None:
                    musts.append((now, abs(post - now), i, n))
                    dues[(i, n)] = now
                    continue
                due = max(at, lo) + timedelta(seconds=float(grain))
                due = due if floor_due is None else min(due, floor_due)
                if due >= hi:
                    continue
                must = _secs(now - at) >= float(grain) - every - _EPS
            elif (now < post or post == last) and floor_due is not None:
                # the venue's last race stays at the floor after its window: every venue is
                # captured at least every floor_s until its end
                kept += 1
                due = floor_due
                must = _secs(now - at) >= float(floor) - every - _EPS
            else:
                continue
            item = (due, abs(post - now), i, n)
            dues[(i, n)] = due
            rounds = 1 if (i, n) in hot_set else _FLOOR_ROUNDS
            if must:
                musts.append(item)
            elif due < now + (1 + rounds) * e:
                soon.append(item)
            elif due < now + (2 + rounds) * e and ((i, n) in hot_set or _not_fresh(now, at, floor)):
                along.append(item)
            if (i, n) not in hot_set and not must and _not_fresh(now, at, floor):
                ahead.append(item)
    ranked = sorted(musts) + sorted(soon)
    if hot_first:  # a stable split: hot first, each part in the order above
        ranked = sorted(ranked, key=lambda x: x[2:] not in hot_set)
    order = [(i, n) for *_, i, n in ranked]
    return _Deadlines(order, [(i, n) for *_, i, n in sorted(along)],
                      [(i, n) for *_, i, n in sorted(ahead)], hot_set, kept, dues)  # fmt: skip


def _not_fresh(now: datetime, at: datetime, floor: float | None) -> bool:
    """Whether a race not hot is past half its floor (#387: younger, it is fresh)."""
    return floor is not None and _secs(now - at) > float(floor) / 2


# The rounds a race kept by the floor is taken ahead of its deadline (#387): a hot race is taken
# when the next round might miss it (one round); a floor race one round earlier still, so the
# races a venue's capture took together, falling due together, spread over two rounds.
_FLOOR_ROUNDS = 2

# The pace of the floor's work ahead (#387): each round may capture races not yet due, earliest
# deadline first, up to this many times its share of the floor's work (the races kept by the
# floor x per_race x every_s / floor_s), so the floor's captures spread over the rounds instead
# of falling due together and crowding out the hot races.
_FLOOR_PACE = 1.25


class _Spend:
    """The requests a round has planned, by venue, against its budget."""

    def __init__(self, budget: float, nav: int, per: int):
        self.budget, self.nav, self.per = budget, nav, per
        self.venues: set[str] = set()
        self.spent = 0.0

    def extra(self, code: str) -> int:
        """What one race more at the venue costs: navigation too for a venue not in the round."""
        return self.per if code in self.venues else self.nav + self.per

    def take(self, code: str, requests: float) -> bool:
        """Add `requests` at the venue when they fit the budget; whether they did."""
        if self.spent + requests > self.budget + _EPS:
            return False
        self.spent += requests
        self.venues.add(code)
        return True


def _work_ahead(
    plan: _Deadlines,
    eligible: list[VenueState],
    picked: dict[str, list[int] | None],
    spend: _Spend,
    every: float,
    config: Mapping[str, Any],
) -> None:
    """After the races planned first: a venue already in the round takes along its races due
    within two rounds more (its navigation paid); then races not hot and not fresh, earliest
    deadline first, up to _FLOOR_PACE times the floor's share of a round."""
    per, floor = spend.per, config["hot_races"].get("floor_s")
    for i, n in plan.along:
        code = eligible[i].code
        if code in picked and n not in picked[code] and spend.take(code, per):
            picked[code].append(n)
    if not floor:
        return
    quota = _FLOOR_PACE * plan.floor_races * per * every / float(floor)
    index = {v.code: i for i, v in enumerate(eligible)}
    done = sum(per for code, races in picked.items() for n in races or []
               if (index[code], n) not in plan.hot)  # fmt: skip
    for i, n in plan.ahead:
        code = eligible[i].code
        if code in picked and n in picked[code]:
            continue
        if done + per <= quota + _EPS and spend.take(code, spend.extra(code)):
            picked.setdefault(code, []).append(n)
            done += per


Refresh = tuple[str, int]  # (venue, race): a full-cycle capture of a race that is not hot


def _plan(
    now: datetime,
    venues: list[VenueState],
    config: Mapping[str, Any],
    rps: float,
    every: float | None = None,
    budget: float | None = None,
    hot_first: bool = False,
) -> tuple[list[Job], int, list[Refresh]]:
    """plan_round's jobs, how many race captures were due at the venues it could capture, and the
    full-cycle races picked that are not hot, in the order picked. `every`: the round's every_s
    (None: the window in force at `now`); `budget`: the requests the round may spend (None: every
    x rps); `hot_first`: _deadlines'."""
    every = _every_s(now, config) if every is None else every
    if every is None:
        return [], 0, []
    budget = every * rps if budget is None else budget
    nav, per = config["requests"]["navigation"], config["requests"]["per_race"]
    floor = timedelta(seconds=config["min_poll_interval_s"])
    eligible = [
        v
        for v in venues
        if v.stopped is None and (v.last_capture is None or now - v.last_capture >= floor)
    ]
    due = {v.code: _cycle_due(v, now, config) for v in eligible}
    plan = None
    if _grain(config):
        plan = _deadlines(now, eligible, config, every, hot_first)
        first, hot = plan.first, plan.hot
    else:  # #24: every hot race, nearest post first
        ranked = sorted(
            (abs(post - now), post, i, n)
            for i, v in enumerate(eligible)
            for n, post in v.post_times.items()
            if _is_hot(post, now, config)
        )
        first = [(i, n) for *_, i, n in ranked]
        hot = set(first)
    wanted = len(  # every race of a meeting whose races are unknown counts once, as n None
        {(eligible[i].code, n) for i, n in first}
        | {
            (code, n)
            for code, races in due.items()
            for n in (races if races is not None else [None])
        }
    )

    spend = _Spend(budget, nav, per)
    picked: dict[str, list[int] | None] = {}
    for i, n in first:
        code = eligible[i].code
        if spend.take(code, spend.extra(code)):
            picked.setdefault(code, []).append(n)
    if not picked and hot & set(first):  # the budget is below one hot race: that race alone
        i, n = next(r for r in first if r in hot)
        return [Job(eligible[i].code, [n], nav + per)], wanted, []
    if plan is not None:
        _work_ahead(plan, eligible, picked, spend, every, config)

    def urgency(item: tuple[int, VenueState]) -> tuple:
        # most overdue first: never cycled, then by when the cycle started or fell due
        i, v = item
        if v.cycle_start is None:
            at = None
        elif _cycle_left(v):
            at = v.cycle_start
        else:
            at = v.cycle_start + timedelta(seconds=config["hot_races"]["all_every_s"])
        return (at is not None, at or now, v.code not in picked, i)

    hot_set = {(eligible[i].code, n) for i, n in hot}
    refreshes: list[Refresh] = []
    for _, v in sorted(enumerate(eligible), key=urgency):
        races = due[v.code]
        if races is None:  # races unknown: every race in one capture, if it fits
            if spend.take(v.code, nav + per * RACES_IF_UNKNOWN):
                picked[v.code] = None
            continue
        for n in races:
            have = picked.get(v.code)
            if have is not None and n in have:
                continue
            if not spend.take(v.code, spend.extra(v.code)):
                break
            picked.setdefault(v.code, []).append(n)
            if (v.code, n) not in hot_set:
                refreshes.append((v.code, n))

    jobs = [
        Job(code, None, nav + per * RACES_IF_UNKNOWN)
        if races is None
        else Job(code, sorted(races), nav + per * len(races))
        for code, races in picked.items()
    ]
    if plan is not None:  # #387: each job's earliest deadline, for the order it runs in
        index = {v.code: i for i, v in enumerate(eligible)}
        for job in jobs:
            dues = [plan.dues[(index[job.venue], n)] for n in job.races or []
                    if (index[job.venue], n) in plan.dues]  # fmt: skip
            job.due = min(dues, default=None)
    return jobs, wanted, refreshes


def _pick_cost(picked: Mapping[str, list[Any]], requests: Mapping[str, Any]) -> float:
    """The cost of grid captures picked: navigation + per_race x points, per venue."""
    nav, per = requests["navigation"], requests["per_race"]
    return float(sum(nav + per * len(points) for points in picked.values()))


# ---------------------------------------------------------------- the block marker


def blocked(marker: Path, host: str, race_date: date) -> bool:
    """Whether the marker holds a line for this host and race date."""
    return bool(block_lines(marker, host, race_date))


def block_lines(
    marker: Path, host: str, race_date: date
) -> list[tuple[int | None, datetime | None]]:
    """(status, at) of every marker line for this host and race date, in order; None where the
    line has no readable value."""
    if not marker.is_file():
        return []
    out = []
    for line in marker.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields[:2] != [host, race_date.isoformat()]:
            continue
        values = dict(f.partition("=")[::2] for f in fields[2:])
        status = values.get("status", "")
        try:
            at = datetime.fromisoformat(values.get("at", ""))
        except ValueError:
            at = None
        if at is not None and at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        out.append((int(status) if status.isdigit() else None, at))
    return out


def backs_off(on_block: Mapping[str, Any]) -> bool:
    """Whether a schedule's `on_block` is #387's ladder, under which no block ends the day."""
    return bool(on_block.get("ladder")) and on_block.get("cooldown_min") is not None


def pause_end(
    marker: Path, host: str, race_date: date, on_block: Mapping[str, Any]
) -> datetime | None:
    """When the pause after the latest marker line for this host and race date ends (#387);
    None when no line has a readable time."""
    times = [at for _, at in block_lines(marker, host, race_date) if at is not None]
    if not times:
        return None
    return max(times) + timedelta(minutes=float(on_block["cooldown_min"]))


def _write_marker(marker: Path, host: str, race_date: date, exc: CircuitOpen, at: datetime) -> None:
    """Append `<host> <race date> status=<status> at=<UTC instant>`."""
    marker.parent.mkdir(parents=True, exist_ok=True)
    status = exc.http_status if exc.http_status is not None else "-"
    with open(marker, "a", encoding="utf-8") as fh:
        fh.write(f"{host} {race_date.isoformat()} status={status} at={at.isoformat()}\n")


# ---------------------------------------------------------------- the day


@dataclass
class _Venue:
    state: VenueState
    summary: VenueSummary = field(default_factory=VenueSummary)
    read_at: datetime | None = None  # round of the latest post-time read
    started_at: datetime | None = None  # when the latest capture really started (the floor)
    cycle_first: datetime | None = None  # when the cycle in progress's first capture started
    wrong_in_row: int = 0
    tier2_tried: set[tuple[int, int]] = field(default_factory=set)  # (race, grid value)
    tier2_got: set[tuple[int, int]] = field(default_factory=set)  # tried and written
    cards_tried: set[tuple[int, int]] = field(default_factory=set)  # (race, card grid value)
    # #801: tier 2's own deadlines with `tier2.grain` (its post times and stop are the venue's)
    t2: VenueState | None = None
    cards_got: set[tuple[int, int]] = field(default_factory=set)  # (race, g) written (#801)
    # (race, g) -> (tries, the round of the latest); tried twice at most on time, late only once
    # and only when never tried (#801)
    cards_tries: dict[tuple[int, int], tuple[int, datetime]] = field(default_factory=dict)
    published: set[int] = field(default_factory=set)  # races whose result this run has logged
    results_polled: datetime | None = None  # when the latest results poll started
    results_ok: datetime | None = None  # when the latest successful results poll returned


def run_day(
    race_date: date,
    site: Site,
    store: Store,
    *,
    config: Mapping[str, Any],
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    block_marker: Path | str,
    venues: list[str] | None = None,
    resume: Callable[[float], Site] | None = None,
) -> DaySummary:
    """Log every venue of `race_date` (discovered when `venues` is None) from the first window, or
    from the day-before sales open with `day_before`, to its end, round by round, and return what
    was done. `resume(requests_per_second)`: the site the day goes on with after a block's cooldown,
    or at its `venue_rates` rate (#387) (None: the same site, at its own rate)."""
    day = _Day(race_date, site, store, config, now, sleep, Path(block_marker), resume)
    return day.run(venues)


# ---------------------------------------------------------------- several sources

SOURCES = ("jra", "nar")


def source_config(config: Mapping[str, Any], source: str) -> dict[str, Any]:
    """One source's schedule (the mapping run_day takes) out of logger.yaml. JRA's is the top level,
    as before #38; another source's is its own block (`nar:`) over the top level's keys, with no
    tier 2, results polling (#225), day-before window (#358) or venue_rates (#387) unless its block
    has them."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; known: {', '.join(SOURCES)}")
    out = {k: v for k, v in config.items() if k not in SOURCES and k != "sources"}
    if source == "jra":
        return out
    block = config.get(source)
    if not isinstance(block, Mapping):
        raise ValueError(f"logger.yaml has no {source!r} block")
    for key in ("tier2", "results", "day_before", "venue_rates", "cards", "stamp_polls", "final"):
        out.pop(key, None)
    return {**out, **block}


@dataclass
class Source:
    """One source's day for run_sources: run_day's arguments but the clock."""

    site: Site
    store: Store
    config: Mapping[str, Any]
    block_marker: Path | str
    venues: list[str] | None = None
    resume: Callable[[float], Site] | None = None  # run_day's `resume`
    race_date: date | None = None  # its own race date (#358); None: run_sources' race_date


def run_sources(
    race_date: date,
    sources: Sequence[Source],
    *,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    on_error: Callable[[str, Exception], None] | None = None,
) -> dict[str, DaySummary]:
    """Every source's run_day at once, each on a thread of its own (one source runs in the calling
    thread), keyed by its site's source, each for its own `race_date` (`race_date` for a source
    without one). Returns once every day is over. An error escaping one source's day stops that
    source only: `on_error(source, exc)` is called once, from that source's thread, as soon as
    its day fails; its summary is stopped 'error', as is each of its venues still running.
    Nothing is raised for it."""
    keys = [s.site.source for s in sources]
    if len(set(keys)) != len(keys):
        raise ValueError(f"a source given twice: {keys}")
    days = {}
    for k, s in zip(keys, sources, strict=True):
        day = s.race_date or race_date
        days[k] = _Day(day, s.site, s.store, s.config, now, sleep, Path(s.block_marker), s.resume)

    def target(key: str, s: Source) -> None:
        day = days[key]
        try:
            day.run(s.venues)
        except Exception as exc:
            log.error("%s: the day's run failed: %r", key, exc)
            day._stop_running("error")
            if on_error is not None:
                on_error(key, exc)

    if len(sources) == 1:
        target(keys[0], sources[0])
    else:
        threads = [
            threading.Thread(target=target, args=(k, s), name=f"log-day-{k}", daemon=True)
            for k, s in zip(keys, sources, strict=True)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    return {k: days[k].summary for k in keys}


class _Day:
    def __init__(self, race_date, site, store, config, now, sleep, marker: Path, resume=None):
        self.race_date = race_date
        self.site, self.store, self.config = site, store, config
        self.now, self.sleep, self.marker = now, sleep, marker
        self.resume = resume
        self.summary = DaySummary()
        self.venues: dict[str, _Venue] = {}
        self.tier2 = config.get("tier2")
        self.results = config.get("results")
        able = callable(getattr(site, "published_results", None)) and callable(
            getattr(store, "write_published", None)
        )
        if self.results and not able:  # a site or store from before #225: odds only
            log.warning("results polling off: the site or store has no results methods")
            self.results = None
        self.grid = sorted(set(self.tier2["grid_min"]), reverse=True) if self.tier2 else []
        self.cards = config.get("cards")
        able = callable(getattr(site, "capture_cards", None)) and callable(
            getattr(store, "write_cards", None)
        )
        if self.cards and not able:  # a site or store from before #426: no cards
            log.warning("race cards off: the site or store has no card methods")
            self.cards = None
        self.card_grid = sorted(set(self.cards["grid_min"]), reverse=True) if self.cards else []
        # #801: tier 2 at tier 1's grain (a schedule with #387's deadlines only), and the cards
        # within within_s of each point from a reserved share of the round
        self.t2_grain = bool(self.tier2 and self.tier2.get("grain")) and _grain(config)
        within = (self.cards or {}).get("within_s")
        self.card_within = None if within is None else timedelta(seconds=float(within))
        self.card_share = float((self.cards or {}).get("reserve_share") or 0.0)
        self.spent = 0.0  # the round's planned requests so far (#801: what tier 2 and cards see)
        self.round: tuple[datetime, Mapping[str, Any], bool] | None = None  # (start, schedule, jit)
        self.t2_pending: list[Job] = []  # the round's tier-2 jobs not sent yet (#801)
        self.first = _windows(race_date, config)[0][0]  # W, the race date's first window
        self.day_before = config.get("day_before")
        if self.day_before and not callable(getattr(site, "sales_open", None)):
            log.warning("day-before window off: the site has no sales_open")  # a site before #358
            self.day_before = None
        self.opened: datetime | None = None  # the day-before window's open (#358)
        self.switched = False  # the first round from W after a day-before window has run
        self.level = 0  # #387's back-off: 0 none, 1 the resume rate, 2 the floor only
        self.rated = False  # venue_rates has been applied (or did not apply)
        self.stamp = config.get("stamp_polls")  # #1103
        if self.stamp and not callable(getattr(site, "capture_win_place", None)):
            log.warning("stamp polls off: the site has no capture_win_place")
            self.stamp = None
        self.stamp_done: set[tuple[str, int, datetime]] = set()  # (venue, race, due) sent/dropped
        self.polling = False  # a stamp poll is being sent (no poll from inside one)
        self.final = config.get("final")  # #1107
        able = callable(getattr(site, "capture_final", None)) and callable(
            getattr(store, "write_event", None)
        )
        if self.final and not able:
            log.warning("final polls off: the site has no capture_final or the store no events")
            self.final = None
        self.final_done: set[tuple[str, int]] = set()  # window closed: polled no more
        self.final_open: set[tuple[str, int]] = set()  # races seen with their window open
        self.final_seen: set[tuple[str, int]] = set()  # post - 2 board fetched (#1151)
        self.final_last: dict[tuple[str, int], datetime] = {}  # the latest poll's start
        self.final_stamps: dict[tuple[str, int], set[datetime]] = {}  # page clocks polled

    def run(self, codes: list[str] | None) -> DaySummary:
        on_block = self.config["on_block"]
        ladder = backs_off(on_block)
        if ladder:
            self._resume_marker(on_block)
        elif blocked(self.marker, self.site.host, self.race_date):
            log.warning("%s is blocked for %s: nothing sent", self.site.host, self.race_date)
            self._add(codes or [])
            self._stop_running("circuit_open")
            return self.summary
        self._add(codes or [])  # given venues: stopped like the others by a block on a probe
        cooldown = on_block["cooldown_min"]
        resumes = 0 if cooldown is None else 1
        while True:
            try:
                if self.opened is None:
                    self._probe()
                if self.opened is None:
                    self._sleep_until(self.first)
                if codes is None:
                    if self.level and self.now() >= _wall(self.config["stop"], self.race_date):
                        return self.summary  # blocked until the stop, no venue known
                    codes = list(self.site.discover())
                self._add(codes)
                self._venue_rate()
                self._rounds()
                return self.summary
            except CircuitOpen as exc:
                at = self.now()
                _write_marker(self.marker, self.site.host, self.race_date, exc, at)
                self.summary.blocks.append(exc.http_status)
                log.warning("%s blocked (HTTP %s) at %s", self.site.host, exc.http_status, at)
                if ladder:  # #387: no block ends the day
                    self.sleep(60.0 * cooldown)
                    self._back_off(self.level + 1)
                    continue
                if resumes == 0:
                    self._stop_running("circuit_open")
                    return self.summary
                resumes -= 1
                self.sleep(60.0 * cooldown)
                if self.resume is not None:
                    rate = on_block.get("resume_requests_per_second")
                    rate = self.site.requests_per_second if rate is None else float(rate)
                    log.info("%s: resuming at %g requests a second", self.site.host, rate)
                    self.site = self.resume(rate)

    # ------------------------------------------------ rates and blocks (ticket #387)

    def _venue_rate(self) -> None:
        """Once the venues are known: a day whose venue_rates entry (the greatest min_venues not
        over its venue count) gives another rate than its site's goes on on resume(rate)."""
        if self.rated or self.level or self.resume is None:
            return
        self.rated = True
        base = self.site.requests_per_second
        entries = [
            e
            for e in self.config.get("venue_rates") or []
            if int(e["min_venues"]) <= len(self.venues)
        ]
        if not entries:
            return
        rate = float(max(entries, key=lambda e: int(e["min_venues"]))["requests_per_second"])
        if abs(rate - base) > _EPS:
            log.info("%s: %d venues at %g requests a second", self.site.host, len(self.venues),
                     rate)  # fmt: skip
            self.site = self.resume(rate)

    def _back_off(self, level: int) -> None:
        """The ladder's step after `level` blocks: the resume rate, from the second the floor only
        (every race every floor_s, hot ones included)."""
        self.level = level
        rate = self.config["on_block"].get("resume_requests_per_second")
        if self.resume is not None and rate is not None:
            log.info("%s: block %d, resuming at %g requests a second%s", self.site.host, level,
                     float(rate), ", the floor only" if level >= 2 else "")  # fmt: skip
            self.site = self.resume(float(rate))

    def _resume_marker(self, on_block: Mapping[str, Any]) -> None:
        """A restart on a day with block lines: nothing until the pause after the latest is over,
        then the level the lines give."""
        lines = block_lines(self.marker, self.site.host, self.race_date)
        if not lines:
            return
        self.summary.blocks.extend(status for status, _ in lines)
        end = pause_end(self.marker, self.site.host, self.race_date, on_block)
        log.warning("%s: %d block(s) on %s, resuming after %s", self.site.host, len(lines),
                    self.race_date, end)  # fmt: skip
        if end is not None:
            self._sleep_until(end)
        self._back_off(len(lines))

    def _add(self, codes: Iterable[str]) -> None:
        for code in dict.fromkeys(codes):
            if code not in self.venues:
                self.venues[code] = _Venue(VenueState(code=code))
                self.summary.venues[code] = self.venues[code].summary
                if self.tier2:
                    self.venues[code].summary.tier2_skipped = 0
                if self.t2_grain:
                    self.venues[code].t2 = VenueState(code=code)
                if self.cards:
                    self.venues[code].summary.cards_captured = 0
                    self.venues[code].summary.cards_due = 0

    def _stop(self, v: _Venue, reason: str) -> None:
        v.state.stopped = v.summary.stopped = reason

    def _stop_running(self, reason: str) -> None:
        for v in self.venues.values():
            if v.state.stopped is None:
                self._stop(v, reason)
        self.summary.stopped = reason

    def _sleep_until(self, t: datetime) -> None:
        """Wait until `t`, sending each stamp poll (#1103) and final poll (#1107) as it falls due
        on the way."""
        while (self.stamp or self.final) and not self.polling:
            self._stamp_polls()
            now = self.now()
            nxt = min(
                (x for x in (self._stamp_next(now), self._final_next(now)) if x is not None),
                default=None,
            )
            if nxt is None or nxt >= t:
                break
            self.sleep(max(0.0, _secs(nxt - self.now())))
        wait = _secs(t - self.now())
        if wait > 0:
            self.sleep(wait)

    # ------------------------------------------------ stamp polls (ticket #1103)

    def _stamp_dues(self, post: datetime) -> list[datetime]:
        """A race's stamp-poll times: m + o for each whole minute mark m >= post - from_min and
        each o of offsets_s, while m + o <= post - until_min."""
        sp = self.stamp
        first = post - timedelta(minutes=float(sp["from_min"]))
        last = post - timedelta(minutes=float(sp["until_min"]))
        offsets = sorted(timedelta(seconds=float(o)) for o in sp["offsets_s"])
        mark = first.replace(second=0, microsecond=0)
        if mark < first:
            mark += timedelta(minutes=1)
        out = []
        while offsets and mark + offsets[0] <= last:
            out += [mark + o for o in offsets if mark + o <= last]
            mark += timedelta(minutes=1)
        return out

    def _stamp_races(self, t: datetime, until: datetime) -> list[tuple[str, int, datetime]]:
        """(venue, race, due) of the polls not sent yet due from `t` - STAMP_DROP_S to `until`, of
        the venues still logging."""
        sp, out = self.stamp, []
        lo = t - timedelta(seconds=STAMP_DROP_S)
        for v in self.venues.values():
            if v.state.stopped is not None:
                continue
            for race, post in v.state.post_times.items():
                if until < post - timedelta(minutes=float(sp["from_min"])) or (
                    lo > post - timedelta(minutes=float(sp["until_min"]))
                ):
                    continue
                out += [
                    (v.state.code, race, due)
                    for due in self._stamp_dues(post)
                    if lo <= due <= until and (v.state.code, race, due) not in self.stamp_done
                ]
        return out

    def _stamp_next(self, t: datetime) -> datetime | None:
        """The next stamp poll's time after `t` (within the next hour), or None."""
        dues = [due for *_, due in self._stamp_races(t, t + timedelta(hours=1)) if due > t]
        return min(dues, default=None)

    def _stamp_cost(self, until: datetime) -> float:
        """The requests of the stamp polls due from now to `until` (a venue's polls due at one
        instant are one call), and of the final polls (#1107)."""
        final = self._final_cost(until)
        if not self.stamp:
            return final
        req = self.stamp["requests"]
        calls: dict[tuple[str, datetime], int] = {}
        for code, _, due in self._stamp_races(self.now(), until):
            calls[(code, due)] = calls.get((code, due), 0) + 1
        return final + float(sum(req["navigation"] + req["per_race"] * n for n in calls.values()))

    def _stamp_polls(self) -> None:
        """Send every stamp poll due now: a venue's due races in one `capture_win_place` call,
        written as a tier-1 capture is. A failed poll is logged and is no venue's failure (a
        CircuitOpen is a block); one more than STAMP_DROP_S late is never sent. The final poll
        due (#1107) goes before each."""
        if not (self.stamp or self.final) or self.polling:
            return
        self.polling = True
        try:
            while True:
                if self._final_polls():
                    continue
                t = self.now()
                due = self._stamp_races(t, t) if self.stamp else []
                if not due:
                    return
                self.stamp_done.update(due)
                by_venue: dict[str, set[int]] = {}
                for code, race, _ in due:
                    by_venue.setdefault(code, set()).add(race)
                for code, races in by_venue.items():
                    self._stamp_poll(self.venues[code], sorted(races))
        finally:
            self.polling = False

    def _stamp_poll(self, v: _Venue, races: list[int]) -> None:
        """One poll; written as an odds capture of the venue (VenueSummary.rows and snapshots
        count it, as they count every capture of the tier-1 pools in the log)."""
        if not self._running(v, self.now()):
            return
        try:
            capture = self.site.capture_win_place(v.state.code, races)
            if capture.rows:
                v.summary.rows += self.store.write(v.state.code, capture)
                v.summary.snapshots += 1
        except CircuitOpen:
            raise
        except Exception as exc:  # parser errors included: a poll never touches tier 1
            log.warning("%s Win/Place poll of races %s failed: %r", v.state.code, races, exc)
            return
        self.summary.requests += capture.requests

    # ------------------------------------------------ the final tier (ticket #1107)

    def _final_window(self, post: datetime) -> tuple[datetime, datetime]:
        """[post - from_s, post - until_s]: when a race's final polls may be sent."""
        fin = self.final
        return (post - timedelta(seconds=float(fin["from_s"])),
                post - timedelta(seconds=float(fin["until_s"])))  # fmt: skip

    def _final_races(self) -> Iterator[tuple[_Venue, int, datetime]]:
        """(venue, race, post) of the races of the venues still logging not seen or missed yet,
        in discovery order."""
        for v in self.venues.values():
            if v.state.stopped is not None:
                continue
            for race, post in sorted(v.state.post_times.items()):
                if (v.state.code, race) not in self.final_done:
                    yield v, race, post

    def _final_due(self, key: tuple[str, int], post: datetime) -> datetime:
        """When the race's next final poll is due: its window's start, else interval_s after
        its latest poll."""
        start, _ = self._final_window(post)
        last = self.final_last.get(key)
        interval = timedelta(seconds=float(self.final["interval_s"]))
        return start if last is None else max(start, last + interval)

    def _final_polls(self) -> bool:
        """Record the misses, then send the final poll due now, if any (True when one was sent):
        among the races whose window is open, the one whose poll has been due longest (#1151:
        overlapping windows share the host in turn; equal due instants: the earlier post)."""
        if not self.final:
            return False
        t = self.now()
        self._final_misses(t)
        due: tuple[datetime, datetime, _Venue, int] | None = None
        for v, race, post in self._final_races():
            start, close = self._final_window(post)
            if not start <= t <= close:
                continue
            key = (v.state.code, race)
            self.final_open.add(key)
            at = self._final_due(key, post)
            if at <= t and (due is None or (at, post) < due[:2]):
                due = (at, post, v, race)
        if due is None:
            return False
        _, post, v, race = due
        self._final_poll(v, race, post)
        return True

    def _final_misses(self, t: datetime) -> None:
        """Close each race seen in its window whose window has closed at `t` with no poll due
        (one due at the close itself is sent first): a final_board_missed event when its post - 2
        board was not fetched."""
        for v, race, post in list(self._final_races()):
            key = (v.state.code, race)
            if key not in self.final_open:
                continue
            _, close = self._final_window(post)
            if t > close or (t == close and self._final_due(key, post) > t):
                self.final_done.add(key)
                if key in self.final_seen:
                    continue
                rid = self._race_id(v.state.code, race)
                log.info("%s: the post - 2 board was not seen by post - %gs", rid,
                         float(self.final["until_s"]))  # fmt: skip
                self.store.write_event({"event": "final_board_missed", "race_id": rid,
                                        "post_utc": post, "at_utc": t})  # fmt: skip

    def _final_next(self, t: datetime) -> datetime | None:
        """The next instant after `t` a final poll may fall due or a window closes, or None."""
        if not self.final:
            return None
        out: list[datetime] = []
        for v, race, post in self._final_races():
            start, close = self._final_window(post)
            if close <= t:
                continue
            due = self._final_due((v.state.code, race), post)
            out += [x for x in (due, close) if t < x <= close]
        return min(out, default=None)

    def _final_cost(self, until: datetime) -> float:
        """The requests of the final polls that may fall due from now to `until`: one a poll,
        every interval_s for each race from its next due poll to its window's close (#1151:
        every race is polled to its close, overlapping races each)."""
        if not self.final:
            return 0.0
        now, interval = self.now(), float(self.final["interval_s"])
        polls = 0
        for v, race, post in self._final_races():
            _, close = self._final_window(post)
            lo = max(self._final_due((v.state.code, race), post), now)
            hi = min(close, until)
            if lo <= hi:
                polls += int(_secs(hi - lo) // interval) + 1
        return float(polls * _FINAL_REQUESTS)

    def _race_id(self, code: str, race: int) -> str:
        return f"{self.site.source}:{self.race_date.isoformat()}:{code}:{race:02d}"

    def _final_poll(self, v: _Venue, race: int, post: datetime) -> None:
        """One final poll of `race`, recorded at once as a final_poll event (#1151: failed and
        unchanged ones too). A capture whose page clock is new to the race's final polls is
        written at once with a board event; the first stamped post - 2 or later also gets a
        final_board event. Polling goes on to the window's close. A failed poll is logged and
        retried at the next (a CircuitOpen, which sends nothing, is a block)."""
        code, key = v.state.code, (v.state.code, race)
        rid = self._race_id(code, race)
        t0 = self.final_last[key] = self.now()
        record = {"event": "final_poll", "race_id": rid, "post_utc": post, "request_utc": t0}
        try:
            capture = self.site.capture_final(code, race)
        except CircuitOpen:
            raise
        except Exception as exc:  # parser errors included: a poll never touches tier 1
            log.warning("%s final poll of race %d failed: %r", code, race, exc)
            self.store.write_event({**record, "response_utc": self.now(), "stamp_utc": None,
                                    "ok": False, "error": repr(exc)})  # fmt: skip
            return
        self.summary.requests += capture.requests
        mine = [r for r in capture.rows if r.get("race_id") == rid]
        clocks = [c for r in mine if (c := _instant(r.get("source_update_utc"))) is not None]
        stamp = max(clocks, default=None)
        self.store.write_event({**record, "response_utc": self.now(), "stamp_utc": stamp,
                                "ok": True})  # fmt: skip
        stamps = self.final_stamps.setdefault(key, set())
        if stamp is None or stamp in stamps:
            return
        stamps.add(stamp)
        v.summary.rows += self.store.write(code, capture)
        v.summary.snapshots += 1
        fetched = next(
            (r["fetched_utc"] for r in mine
             if r.get("fetched_utc") is not None
             and _instant(r.get("source_update_utc")) == stamp),
            t0,
        )  # fmt: skip
        board = {"race_id": rid, "stamp_utc": stamp, "fetched_utc": fetched, "post_utc": post}
        self.store.write_event({"event": "board", **board})
        if stamp >= post - FINAL_STAMP and key not in self.final_seen:
            self.final_seen.add(key)
            self.store.write_event({"event": "final_board", **board})

    # ------------------------------------------------ the day before (ticket #358)

    def _probe(self) -> None:
        """The day-before probes: from probe_from on the day before (or now, when later), every
        probe_every_s while before probe_until, or once now when that is past; never from W on.
        The first that finds the sales open opens the window (`opened`). A CircuitOpen is raised
        (a block); any other failed probe is retried at the next."""
        db = self.day_before
        if not db:
            return
        eve = self.race_date - timedelta(days=1)
        until = _wall(db["probe_until"], eve)
        every = timedelta(seconds=float(db["probe_every_s"]))
        self._sleep_until(_wall(db["probe_from"], eve))
        t = self.now()
        while t < self.first:
            at = self.now()
            try:
                if self.site.sales_open():
                    self.opened = self.summary.sales_open_utc = at
                    log.info("%s: the %s sales are open at %s", self.site.host, self.race_date, at)
                    return
            except _CALL_ERRORS as exc:
                log.info("%s: odds menu probe failed, retried at the next: %s", self.site.host, exc)
            t += every
            if t >= until:
                log.info("%s: the %s sales not open by %s", self.site.host, self.race_date, until)
                return
            self._sleep_until(t)

    def _night(self, t: datetime) -> bool:
        """Whether a round starting at `t` is in the day-before window (from the open to W)."""
        return self.opened is not None and self.opened <= t < self.first

    def _every(self, t: datetime) -> float | None:
        """every_s of a round starting at `t`: the day-before window's, else the race date's
        window in force; None before both."""
        if self._night(t):
            return float(self.day_before["every_s"])
        every = _every_s(t, self.config, self.race_date)
        if self.level >= 2 and every is not None:  # #387: the floor only, each race by its
            return min(e for _, e in _windows(self.race_date, self.config))  # own deadline
        return every

    def _schedule(self, t: datetime) -> Mapping[str, Any]:
        """The schedule of a round starting at `t`: in the day-before window, every venue's full
        cycle falls due every round (all_every_s is the window's every_s); from a second block
        (#387) the floor only: hot races too at floor_s."""
        config = self.config
        if self.level >= 2:
            hot = config["hot_races"]
            floor = hot.get("floor_s") or hot["all_every_s"]
            config = {**config, "hot_races": {**hot, "every_s": floor, "floor_s": floor}}
        if not self._night(t):
            return config
        hot = {**config["hot_races"], "all_every_s": float(self.day_before["every_s"])}
        return {**config, "hot_races": hot}

    def _switch(self, t: datetime) -> None:
        """At the first round from W after a day-before window, every venue's cycle falls due at
        once: the night's cycles ran at its every_s, the race date's run at all_every_s."""
        if self.opened is None or self.switched or t < self.first:
            return
        self.switched = True
        for v in self.venues.values():
            for state in (v.state, v.t2) if v.t2 is not None else (v.state,):
                state.cycle_start, state.cycle_left = None, None

    # ------------------------------------------------ rounds

    def _end(self, v: _Venue) -> datetime:
        if v.state.post_times:
            after = timedelta(minutes=self.config["after_last_race_min"])
            return max(v.state.post_times.values()) + after
        return _wall(self.config["stop"], self.race_date)

    def _running(self, v: _Venue, t: datetime) -> bool:
        """Whether `v` still logs at `t`; one past its end stops as 'ended'. A venue whose post
        times were never read has no end yet."""
        if v.state.stopped is None and v.read_at is not None and t >= self._end(v):
            self._stop(v, "ended")
        return v.state.stopped is None

    def _active(self, t: datetime) -> list[_Venue]:
        return [v for v in self.venues.values() if self._running(v, t)]

    def _next_round(self, start: datetime) -> datetime:
        """every_s after `start`, or the next window's start when that is sooner."""
        windows = _windows(self.race_date, self.config)
        every = self._every(start)
        later = [w for w, _ in windows if w > start][:1]
        return min(later + ([start + timedelta(seconds=every)] if every is not None else []))

    def _rounds(self) -> None:
        all_every = timedelta(seconds=self.config["hot_races"]["all_every_s"])
        while True:
            start = self.now()
            self._switch(start)
            schedule = self._schedule(start)
            active = self._active(start)
            if not active and self._results_wake() is None:
                return
            grain = _grain(schedule)
            later = []  # #387: a venue's refresh read waits for the round's captures
            for v in active:  # post times refresh as each full cycle starts
                fresh = v.read_at is None or start - v.read_at >= all_every
                if fresh and _new_cycle_due(v.state, start, schedule):
                    if grain and v.state.post_times:
                        later.append(v)
                    else:
                        self._read(v, start)
            active = self._active(self.now())
            jobs: list[Job] = []
            sends: dict[str, list[int]] = {}
            given = 0.0  # the planned cost of the refreshes left out for the cards
            ahead = 0.0  # #801: the results polls and reads due, before they are sent
            jit = self._jit_round(start, schedule)  # #801: a long round keeps its captures' times
            self.spent, self.round, self.t2_pending = 0.0, None, []
            if active:
                rps, every = self.site.requests_per_second, self._every(start)
                budget = self._budget(start, every, rps, schedule)
                states = [v.state for v in active]
                jobs, wanted, refreshes = _plan(start, states, schedule, rps, every, budget)
                # #801: what tier 2 and the cards see: tier 1's plan, and the results polls and
                # the post-time reads due in the round until they are sent
                nav = self.config["requests"]["navigation"]
                ahead = float(nav * len(later))
                if every is not None:
                    ahead += self._polls_by(start, start + timedelta(seconds=every))
                if self.cards and not grain:  # #387's grain: the cards take what is left
                    sends, given = self._give_way(start, jobs, refreshes, schedule)
                elif (
                    budget is not None
                    and not jit
                    and (self.t2_grain or self.card_within is not None)
                ):
                    room = every * rps - ahead
                    jobs = self._t1_give_way(start, jobs, states, schedule, every, room)
                self.summary.deferred += max(0, wanted - sum(
                    1 if j.races is None else len(sends.get(j.venue, j.races)) for j in jobs
                ))  # fmt: skip
                self.spent = float(sum(job.requests for job in jobs)) + ahead
                if self.t2_grain or self.card_within is not None:
                    self.round = (start, schedule, jit)
                if self.t2_grain:
                    self.t2_pending = self._plan_t2(start, schedule, jit)
                self._run_jobs(jobs, start, schedule, grain, sends, jit)
            polled = self._results_round()
            # #801: in a long round the reads come last, so tier 2 keeps its times too
            read = 0 if jit else self._late_reads(later, start, all_every)
            self.spent += polled + read - ahead
            # tier 2 sees tier 1's whole plan: its share is the same with the cards as without
            spent = sum(job.requests for job in jobs) + polled + read
            if self.tier2 and active:
                if self.t2_grain:
                    self._tier2_chance(self._next_round(start))
                else:
                    spent += self._tier2_round(start, spent)
            if jit:
                self.spent += self._late_reads(later, start, all_every)
            if self.cards and active:
                if self.card_within is not None:
                    self._cards_now(start, self._next_round(start))
                else:
                    self._cards_round(start, spent, given)
            # while odds are logged, results polls ride on the rounds; after, they set the pace
            wake = self._next_round(start) if self._active(self.now()) else self._results_wake()
            if wake is None:
                return
            if self.card_within is not None:
                self._cards_until(start, wake)
            self._sleep_until(wake)

    def _run_jobs(
        self,
        jobs: list[Job],
        start: datetime,
        schedule,
        grain: bool,
        sends: dict[str, list[int]],
        jit: bool = False,
    ) -> None:
        """The round's captures in plan order; with #387's grain, see _next_job. `sends`: the
        races left of each job whose refreshes gave way to the cards (#426, without the grain).
        `jit`: a long round (#801), each capture at its period (see _jit)."""
        pending = list(jobs)
        while pending:
            job = self._next_job(pending) if grain else pending[0]
            pending.remove(job)
            v = self.venues[job.venue]
            if self._running(v, self.now()):
                if jit:
                    self._jit(job.races, v.state, start)
                elif self.t2_pending:
                    self._t2_ahead(start, [job, *pending])
                self._capture(v, job, start, schedule, sends.get(job.venue))

    def _next_job(self, pending: list[Job]) -> Job:
        """The first job, unless its venue must wait for min_poll_interval_s: then the later job
        whose venue is free soonest, before the first's, when running it still lets the first
        start by its deadline (#387), so a round idles as little as it can on such a wait."""
        now, rps = self.now(), self.site.requests_per_second
        gap = timedelta(seconds=self.config["min_poll_interval_s"])

        def ready(job: Job) -> datetime:
            at = self.venues[job.venue].started_at
            return now if at is None else max(now, at + gap)

        first = pending[0]
        if ready(first) <= now:
            return first
        fill = [
            job
            for job in pending[1:]
            if ready(job) < ready(first)
            and (first.due is None
                 or max(ready(job) + timedelta(seconds=job.requests / rps), ready(first))
                 <= first.due)
        ]  # fmt: skip
        return min(fill, key=ready, default=first)

    def _late_reads(self, later: list[_Venue], start: datetime, all_every: timedelta) -> int:
        """#387: the post-time reads that waited for the round's captures, each when it ends
        before the next round starts, or once it has waited a full cycle more; the requests
        sent (navigation each)."""
        nav, sent = self.config["requests"]["navigation"], 0
        for v in later:
            ends = self.now() + timedelta(seconds=nav / self.site.requests_per_second)
            late = v.read_at is not None and start - v.read_at >= 2 * all_every
            if v.state.stopped is None and (ends <= self._next_round(start) or late):
                self._read(v, start)
                sent += nav
        return sent

    def _budget(self, start: datetime, every: float | None, rps: float, schedule) -> float | None:
        """With #387's grain, what the round may spend on captures so that it ends on time: the
        round's time left, less the results polls and the stamp polls (#1103) due in it. None
        (every_s x rps) otherwise."""
        if every is None or not _grain(schedule):
            return None
        end = start + timedelta(seconds=every)
        return (
            max(0.0, _secs(end - self.now())) * rps
            - self._polls_by(start, end)
            - self._stamp_cost(end)
        )

    def _polls_by(self, start: datetime, end: datetime) -> int:
        """What the results polls due by `end` cost, at `start`."""
        return sum(
            _RESULTS_REQUESTS
            for v in self.venues.values()
            if (due := self._results_due(v, start)) is not None and due[0] <= end
        )

    def _read(self, v: _Venue, start: datetime) -> None:
        self._stamp_polls()
        v.read_at = start
        try:
            times = dict(self.site.post_times(v.state.code))
        except _CALL_ERRORS as exc:
            self._failed(v, exc, self.now(), "post times")
            return
        if times:  # {} is unknown: keep what was known, and the store's sidecar
            # merged, not replaced: the reader leaves out races already off (発走済), and those
            # keep their known time; a time the read does give wins (a post moved)
            merged = {**v.state.post_times, **times}
            v.state.post_times = merged
            self.store.write_post_times(v.state.code, merged)
            self._count_tier2(v)
            if self.cards:
                v.summary.cards_due = len(merged) * len(self.card_grid)

    def _capture(
        self,
        v: _Venue,
        job: Job,
        start: datetime,
        schedule: Mapping[str, Any],
        send: list[int] | None = None,
    ) -> None:
        """Run `job`. `send`: the job's races left once the cards took some of its refreshes
        (None: all of them; []: no site call); the planning state moves as for the whole job."""
        races = job.races if send is None else send
        if races != [] and v.started_at is not None:  # the floor between real capture starts
            wait = self.config["min_poll_interval_s"] - _secs(self.now() - v.started_at)
            if wait > 0 and self.round is not None:  # #801: tier 2 and the cards fill the wait
                ready = v.started_at + timedelta(seconds=self.config["min_poll_interval_s"])
                self._fill(ready)
                self._sleep_until(ready)
            elif wait > 0:
                self._sleep_until(self.now() + timedelta(seconds=wait))
        due = _cycle_due(v.state, start, schedule)
        v.state.last_capture = start
        if races == []:  # every race of the job gave way to the cards
            t0 = t1 = self.now()
        else:
            self._stamp_polls()  # #1103: due polls go first
            t0 = v.started_at = self.now()
            try:
                capture = self.site.capture(v.state.code, races)
            except _CALL_ERRORS as exc:
                self._failed(v, exc, t0, "capture")
                return
            t1 = self.now()
            v.summary.rows += self.store.write(v.state.code, capture)
            v.summary.snapshots += 1
            self.summary.requests += capture.requests
            v.wrong_in_row = 0
            seen = set(v.state.races_seen) | _race_numbers(capture.rows)
            v.state.races_seen = tuple(sorted(seen))
            for n in races if races is not None else _races(v.state):
                v.state.captured[n] = t0
        if due == []:  # hot races only: no cycle was due
            return
        if not _cycle_left(v.state):  # this capture starts a cycle
            v.state.cycle_start, v.cycle_first = start, t0
        done = due is None or job.races is None
        left = frozenset() if done else frozenset(due) - frozenset(job.races)
        v.state.cycle_left = left or None
        if not left:
            cycle_s = _secs(t1 - v.cycle_first)
            v.summary.longest_cycle_s = max(v.summary.longest_cycle_s, cycle_s)

    # ------------------------------------------------ results (ticket #225)

    def _results_due(self, v: _Venue, t: datetime) -> tuple[datetime, datetime] | None:
        """(when v's next results poll falls due, the last instant it may poll) at `t`; None when
        it polls no more: no `results` block or no post times, every race logged, past its
        window (last post + until_min), or its odds stopped otherwise than as 'ended' (a block,
        or answers for another meeting)."""
        posts = v.state.post_times.values()
        if not self.results or not posts or v.state.stopped not in (None, "ended"):
            return None
        if set(v.state.post_times) <= v.published:
            return None
        first = min(posts)
        until = max(posts) + timedelta(minutes=self.results["until_min"])
        due = first
        if v.results_polled is not None:
            due = max(first, v.results_polled + timedelta(seconds=self.results["every_s"]))
        return (due, until) if t <= until and due <= until else None

    def _results_wake(self) -> datetime | None:
        """The earliest instant a venue's results poll falls due; None when none polls again."""
        t = self.now()
        dues = [d[0] for v in self.venues.values() if (d := self._results_due(v, t)) is not None]
        return min(dues, default=None)

    def _results_cost(self, t: datetime) -> int:
        """What the results polls due at `t` cost."""
        due = [self._results_due(v, t) for v in self.venues.values()]
        return _RESULTS_REQUESTS * sum(1 for d in due if d is not None and d[0] <= t <= d[1])

    def _results_round(self) -> int:
        """Poll every venue whose results poll is due; the requests the polls cost."""
        sent = 0
        for v in self.venues.values():
            self._stamp_polls()
            t = self.now()
            due = self._results_due(v, t)
            if due is not None and due[0] <= t <= due[1]:
                self._poll_results(v, t)
                sent += _RESULTS_REQUESTS
        return sent

    def _poll_results(self, v: _Venue, t: datetime) -> None:
        """One results poll: the races shown and not yet logged are written at the instant the
        poll returned, bounded below by the instant the run's previous successful poll returned
        (it did not show them). On the run's first successful poll there is no such poll: the
        races are late sightings (bound None), whatever came out while nothing ran (a restart, a
        late start, a wake). A failed poll is retried at the next one, is never a bound and is no
        failure of the odds (a CircuitOpen is still a block, per `on_block`)."""
        v.results_polled = t
        try:
            shown = {int(n) for n in self.site.published_results(v.state.code)}
        except _CALL_ERRORS as exc:
            log.info("%s results poll failed, retried at the next poll: %s", v.state.code, exc)
            return
        seen = self.now()
        new = shown - v.published
        if new:
            self.store.write_published(
                v.state.code, sorted(new), seen, unpublished_utc=v.results_ok
            )
            v.published |= new
        v.results_ok = seen

    # ------------------------------------------------ tier 2

    def _grid_point(self, post: datetime, t: datetime, grid: Sequence[int]) -> int | None:
        """The value of `grid` (descending) whose stretch [post - g, post - next smaller g) holds
        `t`, or None."""
        for i, g in enumerate(grid):
            nxt = grid[i + 1] if i + 1 < len(grid) else 0
            if post - timedelta(minutes=g) <= t < post - timedelta(minutes=nxt):
                return g
        return None

    def _tier2_round(self, start: datetime, spent: float) -> float:
        """The tier-2 grid points due at `start`, in what tier 1 left of the round's budget
        (`spent`: its planned cost); the planned cost of the captures run."""
        tried = {code: v.tier2_tried for code, v in self.venues.items()}
        return self._grid_round(
            start, spent, self.grid, tried, self.tier2["requests"], self._capture_tier2
        )

    def _grid_round(
        self,
        start: datetime,
        spent: float,
        grid: Sequence[int],
        tried: Mapping[str, set[tuple[int, int]]],
        requests: Mapping[str, Any],
        capture: Callable[[_Venue, list[tuple[int, int]]], None],
    ) -> float:
        """The points of `grid` due at `start` and not `tried`, in what is left of the round's
        budget after `spent`, a venue's in one `capture(v, points)`; a capture that would run past
        the next round's start is left for later. Returns the planned cost of the captures run."""
        picked = self._grid_pick(start, spent, grid, tried, requests)
        nav, per = requests["navigation"], requests["per_race"]
        rps = self.site.requests_per_second
        deadline = self._next_round(start)
        sent = 0.0
        for code, points in picked.items():
            v, cost = self.venues[code], nav + per * len(points)
            if v.state.stopped is None and self.now() + timedelta(seconds=cost / rps) <= deadline:
                capture(v, points)
                sent += cost
        return sent

    def _grid_pick(
        self,
        start: datetime,
        spent: float,
        grid: Sequence[int],
        tried: Mapping[str, set[tuple[int, int]]],
        requests: Mapping[str, Any],
    ) -> dict[str, list[tuple[int, int]]]:
        """_grid_round's picking: each venue's points that fit in what `spent` leaves of the
        round's budget, by due time (the stretch ending soonest first)."""
        every = self._every(start)
        if every is None:
            return {}
        left = every * self.site.requests_per_second - spent
        nav, per = requests["navigation"], requests["per_race"]
        due = []
        for v in self.venues.values():
            if v.state.stopped is not None:
                continue
            for race, post in v.state.post_times.items():
                g = self._grid_point(post, start, grid)
                if g is not None and (race, g) not in tried[v.state.code]:
                    due.append((post - timedelta(minutes=g), v.state.code, race, g))
        picked: dict[str, list[tuple[int, int]]] = {}
        for _, code, race, g in sorted(due):  # by due time: the stretch ending soonest
            cost = per if code in picked else nav + per
            if cost <= left + _EPS:
                picked.setdefault(code, []).append((race, g))
                left -= cost
        return picked

    def _capture_tier2(self, v: _Venue, points: list[tuple[int, int]]) -> None:
        v.tier2_tried.update(points)
        races = sorted(race for race, _ in points)
        self._stamp_polls()
        try:
            capture = self.site.capture_tier2(v.state.code, races)
            self.store.write(v.state.code, capture)
        except CircuitOpen:
            raise
        except Exception as exc:  # parser errors included: tier 2 never stops tier 1
            log.warning("%s tier-2 capture of races %s failed: %r", v.state.code, races, exc)
            return
        v.tier2_got.update(points)
        self.summary.requests += capture.requests
        self._count_tier2(v)

    # ------------------------------------------------ every pool, cards on time (ticket #801)

    def _jit_round(self, start: datetime, schedule: Mapping[str, Any]) -> bool:
        """Whether a round is long (its every_s at least the floor: the 07:00 window, the night)
        with the cards on time: each of its captures then keeps its time in the round (_jit)."""
        every, floor = self._every(start), schedule["hot_races"].get("floor_s")
        return (
            self.card_within is not None
            and every is not None
            and floor is not None
            and every >= float(floor) - _EPS
        )

    def _jit(self, races: list[int] | None, state: VenueState, start: datetime) -> None:
        """In a long round a capture starts no earlier than its races' latest capture + the
        round's every_s: every round then sends its captures at the times of the first, with no
        gap over every_s, and the time the first round's discovery and post-time reads took
        stays free at each round's start. The card points due that end by then go first."""
        every = self._every(start)
        anchors = [state.captured[n] for n in races or () if n in state.captured]
        if every is None or not anchors:
            return
        at = min(anchors) + timedelta(seconds=every)
        self._cards_now(start, at)
        self._sleep_until(at)

    def _room(self, start: datetime) -> float:
        """The requests the round may still send: what is left of its time and of its budget
        (every_s x the rate, less what it planned: `spent`)."""
        every = self._every(start)
        if every is None:
            return 0.0
        rps = self.site.requests_per_second
        left = _secs(self._next_round(start) - self.now()) * rps - self._stamp_cost(
            self._next_round(start)
        )
        return max(0.0, min(left, every * rps - self.spent))

    def _t2_schedule(self, schedule: Mapping[str, Any]) -> dict[str, Any]:
        """Tier 2's schedule with `grain`: tier 1's, at tier 2's costs, hot until the post."""
        hot = {**schedule["hot_races"], "after_post_min": 0}
        return {**schedule, "requests": self.tier2["requests"], "hot_races": hot}

    def _plan_t2(self, start: datetime, schedule: Mapping[str, Any], jit: bool) -> list[Job]:
        """Tier 2's jobs of a round with `grain` (#801), planned at its start as tier 1's are
        (plan_round on tier 2's own deadlines and costs) in what tier 1's plan, the results polls
        and the post-time reads leave of its budget. Outside a long round the card points due
        take their reserve from tier 2's races that are not hot."""
        every = self._every(start)
        if every is None:
            return []
        t2s = self._t2_schedule(schedule)
        states = []
        for v in self.venues.values():
            if v.t2 is not None and v.state.stopped is None and v.state.post_times:
                v.t2.post_times, v.t2.races_seen = v.state.post_times, v.state.races_seen
                states.append(v.t2)
        if not states:
            return []
        rps = self.site.requests_per_second
        room = max(0.0, every * rps - self.spent)
        jobs = [job for job in _plan(start, states, t2s, rps, every, room, True)[0] if job.races]
        if self.card_within is not None and not jit:
            gap = timedelta(seconds=t2s["min_poll_interval_s"])
            eligible = [s for s in states
                        if s.last_capture is None or start - s.last_capture >= gap]  # fmt: skip
            plan = _deadlines(start, eligible, t2s, every)
            needed = {(eligible[i].code, n) for i, n in plan.first}  # its floor's and hot grain's
            jobs = self._t2_give_way(start, jobs, room, every, t2s, needed)
        return jobs

    def _tier2_chance(self, until: datetime) -> None:
        """The round's tier-2 jobs (and before them the card points due) that end by `until`: a
        wait of tier 1 (min_poll_interval_s) or, `until` the next round's start, what tier 1
        left. A job that does not fit is cut to the races that do (hot first), the rest waiting
        for the round's next chance; in a long round each job waits for its period (_jit)."""
        if self.round is None:
            return
        start, schedule, jit = self.round
        rps, t2s = self.site.requests_per_second, self._t2_schedule(schedule)
        nav, per = t2s["requests"]["navigation"], t2s["requests"]["per_race"]
        budget = (self._every(start) or 0.0) * rps
        if self.card_within is not None:  # in what tier 2's jobs (given way, #801) leave
            planned = sum(job.requests for job in self.t2_pending)
            self._cards_now(start, until, budget - self.spent - planned)
        for job in list(self.t2_pending):
            v = self.venues[job.venue]
            if v.state.stopped is not None:
                self.t2_pending.remove(job)
                continue
            if jit:
                self._jit(job.races, v.t2, start)
            # what fits of the job (a millisecond's overrun is none): hot races first, then the
            # oldest captures
            left = (_secs(until - self.now()) + _FIT_S) * rps - self._stamp_cost(until)
            fits = min(left, budget - self.spent) + _EPS
            races = sorted(job.races or [], key=lambda n: self._t2_rank(v.t2, n, start, t2s))
            take = races[: int((fits - nav) // per)] if fits >= nav + per else []
            if not take:
                continue
            i = self.t2_pending.index(job)
            self.t2_pending.remove(job)
            rest = [n for n in job.races or [] if n not in take]
            if rest:  # sent in a later chance of the round, if one has room
                self.t2_pending.insert(i, Job(job.venue, rest, nav + per * len(rest), due=job.due))
            part = Job(job.venue, sorted(take), nav + per * len(take), due=job.due)
            self.spent += part.requests
            self._capture_t2(v, part, start, t2s)

    def _t2_rank(self, state: VenueState, n: int, start: datetime, t2s: Mapping) -> tuple:
        """A tier-2 race's place in a job cut to what fits: hot first, then the oldest."""
        at = state.captured.get(n)
        return (not _is_hot(state.post_times[n], start, t2s), at is not None, at or start)

    def _t2_ahead(self, start: datetime, tier1: list[Job]) -> None:
        """Before tier 1's next job (`tier1`: it, then the rest of the round's): the hot races of
        a tier-2 job that would start past its deadline behind them, when every one of them still
        starts by its own deadline and they all end by the next round's start."""
        rps, (_, schedule, _) = self.site.requests_per_second, self.round
        t2s = self._t2_schedule(schedule)
        nav, per = t2s["requests"]["navigation"], t2s["requests"]["per_race"]
        deadline = self._next_round(start)
        for job in list(self.t2_pending):
            t = self.now()
            after = sum(j.requests for j in tier1) / rps
            hot = [n for n in job.races or [] if _is_hot(self.venues[job.venue].t2.post_times[n],
                                                          start, t2s)]  # fmt: skip
            if job.due is None or not hot or t + timedelta(seconds=after) <= job.due:
                continue
            d = (nav + per * len(hot)) / rps
            ok, at = t + timedelta(seconds=d + after) <= deadline, t + timedelta(seconds=d)
            for j in tier1:
                ok = ok and (j.due is None or at <= j.due)
                at += timedelta(seconds=j.requests / rps)
            if not ok or self.spent + nav + per * len(hot) > (self._every(start) or 0) * rps:
                continue
            i = self.t2_pending.index(job)
            self.t2_pending.remove(job)
            rest = [n for n in job.races if n not in hot]
            if rest:
                self.t2_pending.insert(i, Job(job.venue, rest, nav + per * len(rest), due=job.due))
            part = Job(job.venue, hot, nav + per * len(hot), due=job.due)
            self.spent += part.requests
            self._capture_t2(self.venues[job.venue], part, start, t2s)

    def _fill(self, until: datetime) -> None:
        """A wait of tier 1's for min_poll_interval_s (#801): the card points due and tier 2's
        jobs that end by its end (never in a long round, whose captures keep their times)."""
        if self.round is None or self.round[2]:
            return
        if self.t2_grain:
            self._tier2_chance(until)
        elif self.card_within is not None:
            self._cards_now(self.round[0], until)

    def _t1_give_way(
        self,
        start: datetime,
        jobs: list[Job],
        states: list[VenueState],
        schedule: Mapping[str, Any],
        every: float,
        room: float,
    ) -> list[Job]:
        """What may not wait for a later round (tier 2's hot races due now, the card points whose
        within_s the next round could not keep) and does not fit what tier 1's plan leaves of
        `room`: tier 1's races whose deadline is at least half the floor away give way, the latest
        first. Those are fresh by #387's rule (only a window's start, from which the floor counts,
        plans them: 09:30's every race); each is due in a later round, minutes before its
        deadline, so tier 1's grain does not move."""
        hot = schedule["hot_races"]
        floor = hot.get("floor_s")
        if floor is None:
            return jobs
        need = 0.0
        if self.card_within is not None:
            e = timedelta(seconds=every)
            need += self._card_cost(
                [
                    x
                    for x in self._card_due(start, start)
                    if not x[0] and x[1] + self.card_within < start + 2 * e
                ]
            )
        if self.t2_grain:
            t2s = self._t2_schedule(schedule)
            t2 = [v.t2 for v in self.venues.values() if v.t2 is not None
                  and v.state.stopped is None and v.state.post_times]  # fmt: skip
            for s in t2:
                s.post_times = self.venues[s.code].state.post_times
            plan = _deadlines(start, t2, t2s, every)
            hot_now = [(t2[i].code, n) for i, n in plan.first if (i, n) in plan.hot]
            req = t2s["requests"]
            need += req["navigation"] * len({c for c, _ in hot_now})
            need += req["per_race"] * len(hot_now)
        free = room - sum(job.requests for job in jobs)
        if free >= need - _EPS:
            return jobs
        gap = timedelta(seconds=schedule["min_poll_interval_s"])
        eligible = [s for s in states if s.stopped is None
                    and (s.last_capture is None or start - s.last_capture >= gap)]  # fmt: skip
        plan = _deadlines(start, eligible, schedule, every)
        index = {s.code: i for i, s in enumerate(eligible)}
        late = start + timedelta(seconds=float(floor) / 2)
        slack = sorted(
            ((plan.dues[(index[job.venue], n)], job.venue, n)
             for job in jobs if job.venue in index for n in job.races or []
             if (index[job.venue], n) not in plan.hot
             and plan.dues.get((index[job.venue], n), start) >= late),
            reverse=True,
        )  # fmt: skip
        nav, per = schedule["requests"]["navigation"], schedule["requests"]["per_race"]
        keep = {job.venue: list(job.races) for job in jobs if job.races is not None}
        for _, code, n in slack:
            if free >= need - _EPS:
                break
            keep[code].remove(n)
            free += per + (nav if not keep[code] else 0)
        return [
            job
            if job.races is None
            else Job(job.venue, keep[job.venue], nav + per * len(keep[job.venue]), due=job.due)
            for job in jobs
            if job.races is None or keep[job.venue]
        ]

    def _t2_give_way(
        self,
        start: datetime,
        jobs: list[Job],
        room: float,
        every: float,
        t2s: Mapping,
        needed: set[tuple[str, int]],
    ) -> list[Job]:
        """Tier 2's jobs less races, the latest captured first, so that the card points due fit,
        up to cards.reserve_share of the round's budget: for a point past its within_s (its one
        late try) any race gives way, but a hot one the next round would be late for only to a
        point inside the hot window (T-10, T-3: the late scratches); for one whose within_s the
        next round could
        not keep (its window ends before that round does), any race not hot; for the others only
        the refreshes of races not hot that tier 2's deadlines do not need this round (not in
        `needed`: its floor's and hot grain's must and soon)."""
        rps, end = self.site.requests_per_second, start + timedelta(seconds=2 * every)
        due = self._card_due(start, start)
        late = [x for x in due if x[0]]
        close = [x for x in late if x[4] <= t2s["hot_races"]["within_min"]]
        last = [x for x in due if not x[0] and x[1] + self.card_within < end]
        reserve = self.card_share * every * rps
        nav, per = t2s["requests"]["navigation"], t2s["requests"]["per_race"]
        keep = {job.venue: list(job.races or []) for job in jobs}
        states = {job.venue: self.venues[job.venue].t2 for job in jobs}
        free = room - sum(job.requests for job in jobs)
        grain = float(t2s["hot_races"].get("every_s") or 0)

        def gives(code: str, n: int, which: str) -> bool:
            at = states[code].captured.get(n)
            if not _is_hot(states[code].post_times[n], start, t2s):
                return which != "spare" or (code, n) not in needed
            urgent = at is None or _secs(start - at) >= grain - every
            return which == "all" or which == "any" and not urgent

        passes = ((close, "all"), (late, "any"), ([*late, *last], "cold"), (due, "spare"))
        for points, which in passes:
            need = min(self._card_cost(sorted(set(points))), reserve)
            cold = sorted(
                ((states[code].captured.get(n, start - timedelta(days=1)), code, n)
                 for code, races in keep.items() for n in races if gives(code, n, which)),
                reverse=True,
            )  # fmt: skip
            for _, code, n in cold:
                if free >= need - _EPS:
                    break
                keep[code].remove(n)
                free += per + (nav if not keep[code] else 0)
        out = []
        for job in jobs:
            if keep[job.venue]:
                out.append(Job(job.venue, keep[job.venue], nav + per * len(keep[job.venue]),
                               due=job.due))  # fmt: skip
        return out

    def _capture_t2(self, v: _Venue, job: Job, start: datetime, t2s: Mapping[str, Any]) -> None:
        """One tier-2 capture with `grain`: its races' deadlines move as tier 1's do. A failed one
        is logged and never touches tier 1 (a CircuitOpen is still a block, per `on_block`). It
        counts as an attempt: its hot races are due again from the next round, after those tried
        before them, the others at their floor, so a page that keeps failing costs one capture a
        floor_s, and one hot race's failures never keep another's out."""
        state, races = v.t2, list(job.races or [])
        due = _cycle_due(state, start, t2s)
        state.last_capture = start
        self._stamp_polls()
        t0 = self.now()
        try:
            capture = self.site.capture_tier2(state.code, races)
            self.store.write(state.code, capture)
        except CircuitOpen:
            raise
        except Exception as exc:  # parser errors included: tier 2 never stops tier 1
            log.warning("%s tier-2 capture of races %s failed: %r", state.code, races, exc)
            retry = timedelta(seconds=float(t2s["hot_races"].get("every_s") or 0))
            retry -= timedelta(seconds=self._every(start) or 0.0)
            for n in races:
                hot = _is_hot(state.post_times[n], start, t2s)
                state.captured[n] = t0 - retry if hot and retry > timedelta(0) else t0
            return
        self.summary.requests += capture.requests
        for n in races:
            state.captured[n] = t0
            g = self._grid_point(state.post_times[n], t0, self.grid)
            if g is not None:
                v.tier2_got.add((n, g))
        self._count_tier2(v)
        if due == []:
            return
        if not _cycle_left(state):
            state.cycle_start = start
        state.cycle_left = (frozenset(due) - frozenset(races) if due is not None else None) or None

    def _card_due(self, t: datetime, start: datetime) -> list[tuple[bool, datetime, str, int, int]]:
        """(late, point, venue, race, grid value) of the card points due at `t` with within_s:
        on time (t within within_s of the point; tried at most twice, not twice in a round), then
        late (in the point's stretch, when never tried), each by its point."""
        out = []
        for v in self.venues.values():
            if v.state.stopped is not None:
                continue
            for race, post in v.state.post_times.items():
                g = self._grid_point(post, t, self.card_grid)
                if g is None or (race, g) in v.cards_got:
                    continue
                point = post - timedelta(minutes=g)
                tries, last = v.cards_tries.get((race, g), (0, None))
                if t <= point + self.card_within:
                    if tries < 2 and last != start:
                        out.append((False, point, v.state.code, race, g))
                elif tries == 0:
                    out.append((True, point, v.state.code, race, g))
        return sorted(out)

    def _stretch_end(self, code: str, race: int, g: int) -> datetime:
        """When a card grid point's stretch ends: the next smaller grid value's, or the post."""
        post = self.venues[code].state.post_times[race]
        later = [x for x in self.card_grid if x < g]
        return post - timedelta(minutes=max(later)) if later else post

    def _card_cost(self, points: list[tuple[bool, datetime, str, int, int]]) -> float:
        """What capturing `points` (_card_due's) costs, each venue's in one capture."""
        req = self.cards["requests"]
        venues = {code for *_, code, _, _ in points}
        return float(req["navigation"] * len(venues) + req["per_race"] * len(points))

    def _cards_now(self, start: datetime, until: datetime, budget: float | None = None) -> None:
        """The card points due now (_card_due's order), a venue's in one capture, within what is
        left of the round (and `budget`), each capture ending by `until`."""
        if self.card_within is None:
            return
        rps = self.site.requests_per_second
        room = self._room(start) if budget is None else min(budget, self._room(start))
        room = min(room, _secs(until - self.now()) * rps - self._stamp_cost(until))
        nav, per = self.cards["requests"]["navigation"], self.cards["requests"]["per_race"]
        picked: dict[str, list[tuple[int, int]]] = {}
        cost = 0.0
        for *_, code, race, g in self._card_due(self.now(), start):
            extra = per if code in picked else nav + per
            if cost + extra <= room + _EPS:
                picked.setdefault(code, []).append((race, g))
                cost += extra
        for code, points in picked.items():
            if self.venues[code].state.stopped is None:
                self.spent += nav + per * len(points)
                self._capture_on_time(self.venues[code], points, start)

    def _cards_until(self, start: datetime, wake: datetime) -> None:
        """Until `wake` (the next round): each card point as it falls due, when its capture ends
        by then (a long round's points would otherwise wait up to its every_s)."""
        while True:
            self._cards_now(start, wake)
            t, nxt = self.now(), None
            for v in self.venues.values():
                if v.state.stopped is not None:
                    continue
                for race, post in v.state.post_times.items():
                    for g in self.card_grid:
                        point = post - timedelta(minutes=g)
                        if t < point < wake and (race, g) not in v.cards_got:
                            nxt = point if nxt is None else min(nxt, point)
            if nxt is None:
                return
            self._sleep_until(nxt)

    def _capture_on_time(self, v: _Venue, points: list[tuple[int, int]], start: datetime) -> None:
        """One card capture with within_s; a point it captures within within_s counts in
        VenueSummary.cards_captured. A failed one is logged and is no venue's failure (a
        CircuitOpen is a block, per `on_block`); one on time is tried once more in a later round
        of its window."""
        self._stamp_polls()
        t0 = self.now()
        points_at = {pt: v.state.post_times[pt[0]] - timedelta(minutes=pt[1]) for pt in points}
        for pt in points:
            v.cards_tries[pt] = (v.cards_tries.get(pt, (0, None))[0] + 1, start)
        races = sorted(race for race, _ in points)
        try:
            capture = self.site.capture_cards(v.state.code, races)
            self.store.write_cards(v.state.code, capture)
        except CircuitOpen:
            raise
        except Exception as exc:  # parser errors included: cards never touch the odds
            log.warning("%s card capture of races %s failed: %r", v.state.code, races, exc)
            return
        v.cards_got.update(points)
        v.summary.cards_captured += sum(
            1 for point in points_at.values() if point <= t0 <= point + self.card_within
        )
        self.summary.requests += capture.requests

    # ------------------------------------------------ race cards (ticket #426)

    def _cards_round(self, start: datetime, spent: float, given: float) -> None:
        """The card grid points due at `start`, in what the odds left of the round's budget
        (`spent`: tier 1's whole plan, the results polls', the post-time reads' (#387) and tier
        2's; nothing when the results polls took it past the budget) and the refreshes left out
        for them (`given`: always nothing with #387's grain)."""
        every = self._every(start)
        if every is None:
            return
        budget = every * self.site.requests_per_second
        tried = {code: v.cards_tried for code, v in self.venues.items()}
        self._grid_round(
            start,
            min(spent, budget) - given,
            self.card_grid,
            tried,
            self.cards["requests"],
            self._capture_cards,
        )

    def _give_way(
        self, start: datetime, jobs: list[Job], refreshes: list[Refresh], schedule: Mapping
    ) -> tuple[dict[str, list[int]], float]:
        """The refreshes tier 1 leaves out so the card points due at `start` fit: what those cost
        in the round's budget after the hot races, the results polls and tier 2 (planned as
        without the cards), then the refreshes picked last left out first until the cards fit.
        Returns each cut job's races still to send, and the planned cost left out."""
        every = self._every(start)
        if every is None or not refreshes:
            return {}, 0.0
        nav, per = schedule["requests"]["navigation"], schedule["requests"]["per_race"]
        planned = float(sum(j.requests for j in jobs))
        others = float(self._results_cost(start))
        if self.tier2:
            req = self.tier2["requests"]
            tried = {code: v.tier2_tried for code, v in self.venues.items()}
            others += _pick_cost(
                self._grid_pick(start, planned + others, self.grid, tried, req), req
            )
        keep = {j.venue: list(j.races) for j in jobs if j.races is not None}
        drops: list[tuple[str, list[int], float]] = []  # last picked first: (venue, kept, freed)
        for code, n in reversed(refreshes):
            keep[code] = [m for m in keep[code] if m != n]
            drops.append((code, keep[code], per + (nav if not keep[code] else 0)))
        # as _cards_round: nothing of the budget left once the results polls took it past
        budget = every * self.site.requests_per_second
        free = max(budget - planned - others, 0.0)
        req = self.cards["requests"]
        tried = {code: v.cards_tried for code, v in self.venues.items()}
        all_out = sum(freed for *_, freed in drops)
        cards = _pick_cost(
            self._grid_pick(start, budget - free - all_out, self.card_grid, tried, req), req
        )
        sends: dict[str, list[int]] = {}
        given = 0.0
        for code, kept, freed in drops:
            if free + given >= cards - _EPS:
                break
            sends[code] = kept
            given += freed
        return sends, given

    def _capture_cards(self, v: _Venue, points: list[tuple[int, int]]) -> None:
        v.cards_tried.update(points)
        races = sorted(race for race, _ in points)
        self._stamp_polls()
        try:
            capture = self.site.capture_cards(v.state.code, races)
            self.store.write_cards(v.state.code, capture)
        except CircuitOpen:
            raise
        except Exception as exc:  # parser errors included: cards never touch the odds
            log.warning("%s card capture of races %s failed: %r", v.state.code, races, exc)
            return
        self.summary.requests += capture.requests
        v.summary.cards_captured = (v.summary.cards_captured or 0) + len(points)

    def _count_tier2(self, v: _Venue) -> None:
        if self.tier2:
            got = {(race, g) for race, g in v.tier2_got if race in v.state.post_times}
            v.summary.tier2_skipped = len(v.state.post_times) * len(self.grid) - len(got)

    def _failed(self, v: _Venue, exc: Exception, t: datetime, what: str) -> None:
        if isinstance(exc, WrongMeeting):
            v.summary.wrong_meeting += 1
            v.wrong_in_row += 1
            if v.wrong_in_row >= self.config["max_wrong_meeting"]:
                self._stop(v, "wrong_meeting")
                log.warning(
                    "%s stopped: %d answers for another meeting", v.state.code, v.wrong_in_row
                )
                return
        elif isinstance(exc, NotListed) and v.state.post_times:
            if t < min(v.state.post_times.values()):
                return  # not on the menu before its first post: retried in a later round
            v.summary.failures += 1
        else:
            v.summary.failures += 1
        log.warning("%s %s failed: %s", v.state.code, what, exc)
