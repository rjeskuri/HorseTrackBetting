"""The logger's stamp polls: the Win page fetched a few times after each minute mark (#1103).

JRA-VAN stamps a board with its minute and our page shows it some 40-110 s later (#791's lag), so a
live T-6 board is the page stamped post - 6, and it is only as fresh as our first fetch of it. The
logger therefore polls each race's 単勝・複勝 page a few times in the 40-70 s after every minute
mark from post - 12 to post - 4, on top of tier 1 (#387's hot grain and floor, which must still
hold) and within the owner's 2.5 req/s (#801).

Contract pinned here (the coder follows it), on top of test_five_minute_floor.py's:

Config (logger.yaml's JRA schedule, its top level: `source_config(config, "jra")`)
- `stamp_polls: {from_min, until_min, offsets_s, requests: {navigation, per_race}}`. For each race
  and each whole minute mark m (JST wall clock; a post is a whole minute) with post - from_min <=
  m, a Win/Place poll is due at m + o for every o in offsets_s, while m + o <= post - until_min.
  Shipped: from_min 12, until_min 4, two or more offsets, each within the 40-70 s after the mark;
  `requests` what one poll call costs (navigation once, per_race per race in it). The tests
  change every key: none may be a constant in the code. Without the key: no stamp polls.
- Unchanged: the shipped venue_rates (2.5 req/s, the owner's) and every other key.

Site (horsetrack.countries.japan.logger.schedule's Site protocol): `capture_win_place(venue,
races) -> MeetingCapture`, the races' 単勝・複勝 pages (Win and Place rows), its rows written with
`store.write` like a tier-1 capture's. A site without the method sends no stamp poll (the
precedent: `capture_cards`). A poll is sent at the day's rate, by the same site as tier 1, never
by a faster one; a poll due while a call is in flight goes out within SLACK_S of its time (a
20 s round, the 09:30 window's, plus one call).

Everything runs on test_five_minute_floor.py's fake clock, site and store (`ff`), on #358's
three-venue card, so no real time passes.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.jra.capture import MeetingCapture
from horsetrack.countries.japan.logger.schedule import run_day, source_config

# isort: split
import test_five_minute_floor as ff

KIND = "win_place"
SLACK_S = 25.0  # a poll's latest send after its due time: a 20 s round plus one call in flight
OWNER_RPS = ff.OWNER_RPS  # 2.5 req/s (#801)
SHIPPED_FROM, SHIPPED_UNTIL = 12, 4
SHIPPED_OFFSETS = (40.0, 70.0)  # the ticket's "in the 40-70 s after each minute mark"
EPS = 1e-6


class StampSite(ff.FakeSite):
    """test_five_minute_floor's site with the Win/Place page: a call costs stamp_polls.requests
    (navigation + per_race x races) and returns one Win and one Place row per race."""

    def __init__(self, net, rps: float):
        super().__init__(net, rps)
        req = (net.cfg.get("stamp_polls") or {}).get("requests") or {}
        self.p_nav = int(req.get("navigation", 2))
        self.p_per = int(req.get("per_race", 1))

    def capture_win_place(self, venue: str, races) -> MeetingCapture:
        wanted = self._asked(venue, races, "win/place poll")
        spent = self.p_nav + self.p_per * len(wanted)
        call = self._call(KIND, venue, tuple(wanted), spent)
        return MeetingCapture(self._rows(venue, wanted, ["WIN", "PLACE"], call.t), call.t, spent)


class StampNet(ff.Net):
    def resume(self, rate: float) -> StampSite:
        self.made.append((self.clock.t, float(rate)))
        return StampSite(self, float(rate))


def simulate(meetings, cfg: dict, marker: Path, site_cls=StampSite) -> ff.Run:
    """A race day from 07:00 to its end (ff.simulate's), on `site_cls` at jra.yaml's rate."""
    clock = ff.Clock(ff.jst(7, 0))
    net = StampNet(clock, meetings, cfg)
    clock.net = net
    store = ff.FakeStore()
    summary = run_day(ff.DAY, site_cls(net, ff.jra_rate()), store, config=cfg, now=clock.now,
                      sleep=clock.sleep, block_marker=marker, resume=net.resume)  # fmt: skip
    assert net.defects == [], net.defects[:5]
    return ff.Run(net, store, summary, cfg, marker)


_CACHE: dict[str, ff.Run] = {}


def shipped_cfg() -> dict:
    return ff.jra_schedule()


def run_of(name: str, cfg: dict, venues: int, root: Path, site_cls=StampSite) -> ff.Run:
    if name not in _CACHE:
        meetings = ff.card(venues, *ff.CARDS["358"])
        _CACHE[name] = simulate(meetings, cfg, root / f"jra-block-{name}.txt", site_cls)
    return _CACHE[name]


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("stamp-polls")


# ---------------------------------------------------------------- what the fake saw


@dataclass(frozen=True)
class Poll:
    t: datetime
    venue: str
    race: int


def polls(run: ff.Run) -> list[Poll]:
    """Every answered Win/Place poll, one per race in the call."""
    return [
        Poll(c.t, c.venue, n)
        for c in run.net.calls
        if c.kind == KIND and c.ok and c.races
        for n in c.races
    ]


def mark_of(t: datetime, lo: float) -> datetime:
    """The minute mark a poll at `t` answers: the latest whole minute at or before t - lo."""
    m = t - timedelta(seconds=lo)
    return m.replace(second=0, microsecond=0)


def cadence_breaks(run: ff.Run, from_min: float, until_min: float, offsets) -> list[str]:
    """What breaks the cadence, from first principles: a poll outside [post - from_min,
    post - until_min + SLACK_S] or later than its mark's last offset + SLACK_S; a mark m with
    post - from_min <= m and m + max(offsets) <= post - until_min with fewer than
    min(2, len(offsets)) polls of the race in [m + min(offsets), m + max(offsets) + SLACK_S]."""
    lo, hi = min(offsets), max(offsets)
    need = min(2, len(offsets))
    out: list[str] = []
    got = polls(run)
    by_race: dict[tuple[str, int], list[datetime]] = {}
    for p in got:
        by_race.setdefault((p.venue, p.race), []).append(p.t)
        post = run.meetings[p.venue][p.race]
        first = post - timedelta(minutes=from_min)
        last = post - timedelta(minutes=until_min) + timedelta(seconds=SLACK_S)
        if not first - timedelta(seconds=EPS) <= p.t <= last:
            out.append(f"{p.venue} {p.race}: poll at {ff.hhmm(p.t)} outside the window")
            continue
        late = ff.secs(p.t - mark_of(p.t, lo)) - hi
        if late > SLACK_S + EPS:
            out.append(f"{p.venue} {p.race}: poll at {ff.hhmm(p.t)} {late:.1f} s after its mark")
    for venue, races in run.meetings.items():
        for n, post in races.items():
            times = by_race.get((venue, n), [])
            m = post - timedelta(minutes=from_min)
            while m + timedelta(seconds=hi) <= post - timedelta(minutes=until_min):
                a = m + timedelta(seconds=lo - EPS)
                b = m + timedelta(seconds=hi + SLACK_S + EPS)
                k = sum(a <= t <= b for t in times)
                if k < need:
                    out.append(f"{venue} {n} (post {ff.hhmm(post)}): {k} polls after mark "
                               f"{ff.hhmm(m)} (T-{ff.secs(post - m) / 60:g})")  # fmt: skip
                m += timedelta(minutes=1)
    return out


def rate_breaks(run: ff.Run, rate: float) -> list[str]:
    """Calls sent faster than `rate` (their site's), and 60 s windows from 09:30 holding more than
    rate x 60 requests plus the largest call (one call straddles the window's edge)."""
    calls = [c for c in run.net.calls if c.t >= ff.jst(9, 30) and not c.refused]
    out = [f"{ff.hhmm(c.t)} {c.kind} at {c.rps} req/s" for c in calls if c.rps > rate + EPS]
    if not calls:
        return out
    biggest = max(c.requests for c in calls)
    j, total = 0, 0
    for c in calls:
        total += c.requests
        while calls[j].t <= c.t - timedelta(seconds=60):
            total -= calls[j].requests
            j += 1
        if total > rate * 60 + biggest:
            out.append(f"{total} requests in the 60 s to {ff.hhmm(c.t)}")
    return out


def poll_writes(run: ff.Run) -> set[tuple[str, int, datetime]]:
    """(venue, race, snapshot) of every Win and Place row pair the store wrote."""
    seen: dict[tuple[str, int, datetime], set[str]] = {}
    for venue, capture in run.store.writes:
        for row in capture.rows:
            n = int(row["race_id"].rsplit(":", 1)[1])
            seen.setdefault((venue, n, row["snapshot_utc"]), set()).add(row["pool"])
    return {key for key, pools in seen.items() if {"WIN", "PLACE"} <= pools}


def assert_tier1_holds(run: ff.Run) -> None:
    found = ff.misses(run)
    assert not any(found.values()), ff.describe(found, run)
    assert ff.alerts(run) == [], ff.alerts(run)[:3]
    ff.assert_day_ended(run)


# ---------------------------------------------------------------- the DoD


def test_polls_cluster_after_each_minute_mark_within_the_rate_limit(root):
    cfg = shipped_cfg()
    sp = cfg.get("stamp_polls")
    assert isinstance(sp, dict), f"logger.yaml ships no JRA stamp_polls: {sorted(cfg)}"
    assert (sp.get("from_min"), sp.get("until_min")) == (SHIPPED_FROM, SHIPPED_UNTIL), sp
    offsets = [float(o) for o in sp.get("offsets_s") or []]
    assert len(offsets) >= 2, f"a few polls after each mark: offsets_s {offsets}"
    assert all(SHIPPED_OFFSETS[0] <= o <= SHIPPED_OFFSETS[1] for o in offsets), offsets
    req = sp.get("requests") or {}
    assert all(isinstance(req.get(k), int) and req[k] >= 0 for k in ("navigation", "per_race"))
    assert req["navigation"] + req["per_race"] >= 1, req
    rates = [float(e["requests_per_second"]) for e in cfg.get("venue_rates") or []]
    assert rates and max(rates) <= OWNER_RPS + EPS, f"venue_rates {rates} over the owner's 2.5"
    shipped = load_country_yaml("japan", "logger")
    assert "stamp_polls" not in source_config(copy.deepcopy(shipped), "nar"), "JRA only"

    run = run_of("shipped-3", cfg, 3, root)
    got = polls(run)
    assert got, "no Win/Place poll all day"
    breaks = cadence_breaks(run, SHIPPED_FROM, SHIPPED_UNTIL, offsets)
    assert breaks == [], f"{len(breaks)} cadence breaks: {breaks[:6]}"
    # the marks the live boards read: every race's T-11 and T-6 (#1103)
    for venue, races in run.meetings.items():
        for n, post in races.items():
            for k in (11, 6):
                m = post - timedelta(minutes=k)
                after = [p.t for p in got if (p.venue, p.race) == (venue, n)
                         and m + timedelta(seconds=min(offsets) - EPS) <= p.t
                         <= m + timedelta(seconds=max(offsets) + SLACK_S)]  # fmt: skip
                assert len(after) >= 2, f"{venue} {n} T-{k}: polls {after}"
    assert rate_breaks(run, OWNER_RPS) == [], rate_breaks(run, OWNER_RPS)[:5]
    written = poll_writes(run)
    missing = [p for p in got if (p.venue, p.race, p.t) not in written]
    assert missing == [], f"{len(missing)} polls not written as Win and Place rows: {missing[:3]}"
    assert_tier1_holds(run)


def test_the_cadence_follows_the_config_and_no_key_sends_no_poll(root):
    cfg = shipped_cfg()
    cfg["stamp_polls"] = {"from_min": 11, "until_min": 5, "offsets_s": [45, 60],
                          "requests": {"navigation": 1, "per_race": 2}}  # fmt: skip
    run = run_of("changed-2", cfg, 2, root)
    got = polls(run)
    assert got, "no Win/Place poll all day"
    breaks = cadence_breaks(run, 11, 5, [45, 60])
    assert breaks == [], f"{len(breaks)} cadence breaks: {breaks[:6]}"
    for p in got:  # nothing for the shipped mark post - 12, nor after post - 5
        post = run.meetings[p.venue][p.race]
        assert p.t >= post - timedelta(minutes=11), (p, ff.hhmm(post))
    costs = {(c.requests, len(c.races)) for c in run.net.calls if c.kind == KIND and c.ok}
    assert all(r == 1 + 2 * n for r, n in costs), costs
    assert rate_breaks(run, OWNER_RPS) == [], rate_breaks(run, OWNER_RPS)[:5]
    assert_tier1_holds(run)

    plain = shipped_cfg()
    plain.pop("stamp_polls", None)
    quiet = run_of("no-key-2", plain, 2, root)
    assert polls(quiet) == [], "stamp polls without the stamp_polls key"
    assert_tier1_holds(quiet)
