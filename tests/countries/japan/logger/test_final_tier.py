"""The final-minute poller (ticket #1107): the board stamped post - 2, the last one visible before
即PAT's T-1 close, fetched on first sight.

JRA's 単勝・複勝 page updates once a minute and shows a board 45-110 s after its stamp minute
(#791's lag), so the board stamped post - 2 appears between post - 1:15 and post - 0:10. Our
logger first saw it at a median of T-1.0. The `final` tier polls the next race's page every
interval_s from post - from_s, one request a poll on the cached link (#1107's cache), until the
page clock shows post - 2 or post - until_s comes.

Contract pinned here (the coder follows it), on top of test_tier2_cadence.py's (#1103):

Config (logger.yaml's JRA schedule, its top level: `source_config(config, "jra")`)
- `final: {from_s, until_s, interval_s}`, shipped {100, 55, 1.5}: post - 1:40 to post - 0:55, a
  poll every 1.5 s. The tests change every key: none may be a constant in the code. Without the
  key: no final polls. JRA only: NAR never inherits it.

Site (horsetrack.countries.japan.logger.schedule's Site protocol)
- `capture_final(venue, race) -> MeetingCapture`: one race's 単勝・複勝 page on its cached link
  (one request), its WIN and PLACE rows with the page clock (`source_update_utc`) and the page's
  `fetched_utc`, the Win and Place sales among them. A site without the method sends no final poll
  (the precedent: `capture_win_place`). `log_day.JraSite.capture_final` goes through the site's
  one Fetcher, so through the one per-host rate limit of `core.ingest`.

The tier (run_day)
- A race's window is [post - from_s, post - until_s]. At any instant the race polled is the one
  whose post is earliest among the races whose window is open and whose post - 2 board has not
  been fetched yet (the earlier post wins); no other race is polled by this tier.
- Polls of one race start at least interval_s apart, and while a race is to be polled the logger
  never waits with a poll due: every instant from a poll's start + interval_s to the next poll
  (or the race's end) falls inside a site call in flight. A poll is due from the window's start.
- The first poll whose page clock is post - 2 ends the race's polling. Its capture is written with
  `store.write` at once (before any other site call), rows untouched (their fetch time is the
  poll's), and `store.write_event({"event": "final_board", "race_id": ..., "stamp_utc":
  post - 2, "fetched_utc": the poll's fetch time, ...})` is called, at once too.
- A race whose post - 2 board was not seen by post - until_s gets one
  `store.write_event({"event": "final_board_missed", "race_id": ..., ...})`, after its last poll
  and before its post; no final_board event.
- The day's rate holds: every call at the day's rate, through the same site as the other tiers,
  calls never overlapping; tier 1's bounds (#387) still hold.

Store
- `log_day.OddsLogStore.write_event(event)` appends the event as one JSON line (instants as ISO
  UTC) to the day-level events file `events.jsonl` beside the venues' odds logs
  (odds_snapshots/jra/<date>/events.jsonl), for the live path.

Everything but the JraSite and the store runs on test_five_minute_floor.py's fake clock, site and
store (`ff`), on #358's card, so no real time passes. The fake page shows the board stamped m from
m + lag on, the lag scripted per race (LAGS), so whether a race's post - 2 board could be seen is
worked out here from the polls the logger sent, never from the code under test.
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.jra.capture import MeetingCapture
from horsetrack.countries.japan.logger.log_day import JraSite, OddsLogStore
from horsetrack.countries.japan.logger.schedule import run_day, source_config

# isort: split
import jradb_double as dbl
import jradb_pages as pages
import test_five_minute_floor as ff
import test_tier2_cadence as tc

FINAL = "final"
SHIPPED = {"from_s": 100.0, "until_s": 55.0, "interval_s": 1.5}
POST_MINUS_2 = timedelta(minutes=2)
# Seconds from a board's stamp minute to its page, per race (#791: 45-110 s). Under the shipped
# until_s (55 s) a board stamped post - 2 can be seen only with a lag up to 65 s.
LAGS = (45.0, 95.0, 50.0, 110.0, 70.0, 47.0, 88.0, 55.0)
VENUE_ORDER = ("TOK", "KYO", "FKS")  # ff.card's venues
EPS = timedelta(seconds=1e-3)
OWNER_RPS = ff.OWNER_RPS
UTC = timezone.utc


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch) -> Path:
    """Logs and raw pages under tmp_path; no real `.env` or environment variable can supply a
    setting."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr("horsetrack.core.env.repo_root", lambda: root)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("HORSETRACK_USER_AGENT", raising=False)
    return root


# ---------------------------------------------------------------- the fake page's clock


def lag_of(venue: str, race: int) -> float:
    return LAGS[(VENUE_ORDER.index(venue) * 3 + race) % len(LAGS)]


def shown_stamp(t: datetime, venue: str, race: int) -> datetime:
    """The stamp of the board the race's page shows at `t`: the latest minute m with
    m + lag <= t."""
    return (t - timedelta(seconds=lag_of(venue, race))).replace(second=0, microsecond=0)


def rid(venue: str, race: int) -> str:
    return f"jra:{ff.DAY.isoformat()}:{venue}:{race:02d}"


def as_utc(value) -> datetime:
    out = datetime.fromisoformat(value) if isinstance(value, str) else value
    assert isinstance(out, datetime) and out.tzinfo is not None, f"not an aware instant: {value!r}"
    return out.astimezone(UTC)


def duration(call: ff.Call) -> timedelta:
    return timedelta(seconds=call.requests / call.rps) if call.requests else timedelta(0)


# ---------------------------------------------------------------- the fake site and store


class FinalSite(tc.StampSite):
    """test_tier2_cadence's site with the final poll: one request, the race's Win and Place
    pool rows as the page shows them at the call's time. Every call notes the site it went to."""

    def _call(self, kind: str, venue: str | None, races, requests: int) -> ff.Call:
        self.net.site_of.append(self)  # one per Call: every branch of _call appends one
        return super()._call(kind, venue, races, requests)

    def capture_final(self, venue: str, race: int) -> MeetingCapture:
        wanted = self._asked(venue, [race], "final poll")
        call = self._call(FINAL, venue, tuple(wanted), 1)
        rows = [
            {"race_id": rid(venue, n), "pool": pool, "combination": "__pool__",
             "snapshot_utc": call.t, "fetched_utc": call.t,
             "source_update_utc": shown_stamp(call.t, venue, n), "tickets": 1000 + n}
            for n in wanted
            for pool in ("WIN", "PLACE")
        ]  # fmt: skip
        return MeetingCapture(rows, call.t, 1)


@dataclass
class FinalNet(tc.StampNet):
    site_of: list = field(default_factory=list)  # the site of each of `calls`, in order

    def resume(self, rate: float) -> FinalSite:
        self.made.append((self.clock.t, float(rate)))
        return FinalSite(self, float(rate))


class EventStore(ff.FakeStore):
    """ff's store, noting the fake time of every write and the events."""

    def __init__(self, clock: ff.Clock):
        super().__init__()
        self.clock = clock
        self.write_at: list[datetime] = []
        self.events: list[tuple[datetime, dict]] = []

    def write(self, venue: str, capture: MeetingCapture) -> int:
        self.write_at.append(self.clock.t)
        return super().write(venue, capture)

    def write_event(self, event) -> None:
        self.events.append((self.clock.t, dict(event)))


def simulate(meetings, cfg: dict, marker: Path) -> ff.Run:
    """A race day from 07:00 to its end on FinalSite at jra.yaml's rate (venue_rates applies)."""
    clock = ff.Clock(ff.jst(7, 0))
    net = FinalNet(clock, meetings, cfg)
    clock.net = net
    store = EventStore(clock)
    summary = run_day(ff.DAY, FinalSite(net, ff.jra_rate()), store, config=cfg, now=clock.now,
                      sleep=clock.sleep, block_marker=marker, resume=net.resume)  # fmt: skip
    assert net.defects == [], net.defects[:5]
    return ff.Run(net, store, summary, cfg, marker)


def shipped_cfg() -> dict:
    return ff.jra_schedule()


def with_final(cfg: dict, final: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["final"] = dict(final)
    return cfg


RUNS = {
    # the shipped schedule on #358's three-venue card
    "shipped-3": (shipped_cfg, lambda: ff.card(3, *ff.CARDS["358"])),
    # every key changed: a later close lets a 70 s lag through, a slower poll, an earlier open
    "changed-2": (
        lambda: with_final(shipped_cfg(), {"from_s": 110, "until_s": 30, "interval_s": 2.0}),
        lambda: ff.card(2, *ff.CARDS["358"]),
    ),
    # posts two minutes apart and five-minute windows: two or three races in the window at once
    "overlap-3": (
        lambda: with_final(shipped_cfg(), {"from_s": 300, "until_s": 55, "interval_s": 1.5}),
        lambda: ff.card(3, [(9, 50), (9, 52), (9, 54)], 34, races=4),
    ),
}
_CACHE: dict[str, ff.Run] = {}


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("final-tier")


def run_of(name: str, root: Path) -> ff.Run:
    if name not in _CACHE:
        cfg, meetings = RUNS[name]
        _CACHE[name] = simulate(meetings(), cfg(), root / f"jra-block-{name}.txt")
    return _CACHE[name]


# ---------------------------------------------------------------- what the fake saw


@dataclass(frozen=True)
class Window:
    venue: str
    race: int
    post: datetime
    start: datetime  # post - from_s
    close: datetime  # post - until_s
    seen: ff.Call | None  # the first final poll in the window whose page showed post - 2
    end: datetime  # when the race stops being polled: seen.t, else close


def finals(run: ff.Run) -> list[ff.Call]:
    return [c for c in run.net.calls if c.kind == FINAL and not c.refused]


def windows(run: ff.Run, fin: dict) -> list[Window]:
    polls = finals(run)
    out = []
    for venue, races in run.meetings.items():
        for n, post in races.items():
            start = post - timedelta(seconds=float(fin["from_s"]))
            close = post - timedelta(seconds=float(fin["until_s"]))
            seen = next(
                (c for c in polls if c.venue == venue and c.races == (n,)
                 and start - EPS <= c.t <= close + EPS
                 and shown_stamp(c.t, venue, n) >= post - POST_MINUS_2),
                None,
            )  # fmt: skip
            out.append(Window(venue, n, post, start, close, seen, seen.t if seen else close))
    return out


def ahead_of(wins: list[Window], w: Window, t: datetime) -> Window | None:
    """Why polling `w` at `t` is wrong: `w` itself when its window is not open or it is done,
    else a race with an earlier post open and not done at `t`; None when `w` is the race due.
    An instant within EPS of a window's edge counts either way."""
    if not w.start - EPS <= t <= w.end + EPS:
        return w
    earlier = [x for x in wins if x.post < w.post and x.start + EPS < t < x.end - EPS]
    return min(earlier, key=lambda x: x.post, default=None)


def busy_spans(run: ff.Run) -> list[tuple[datetime, datetime]]:
    """When a site call was in flight (each call holds the host for requests / rate), merged."""
    spans = sorted((c.t, c.t + duration(c)) for c in run.net.calls if not c.refused)
    out: list[list[datetime]] = []
    for a, b in spans:
        if out and a <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def covered(spans, lo: datetime, hi: datetime) -> bool:
    cur = lo
    for a, b in spans:
        if b <= cur:
            continue
        if a > cur + EPS:
            return False
        cur = max(cur, b)
        if cur >= hi - EPS:
            return True
    return cur >= hi - EPS


def stretches(wins: list[Window]) -> list[tuple[datetime, datetime]]:
    """The spans in which some race is to be polled, merged."""
    spans = sorted((w.start, w.end) for w in wins if w.end >= w.start)
    out: list[list[datetime]] = []
    for a, b in spans:
        if out and a <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def final_breaks(run: ff.Run, fin: dict) -> list[str]:
    """Every break of the tier's rules (the module docstring), worked out from the calls."""
    interval = timedelta(seconds=float(fin["interval_s"]))
    wins = windows(run, fin)
    polls = finals(run)
    out: list[str] = []
    for c in polls:
        if len(c.races or ()) != 1:
            out.append(f"{ff.hhmm(c.t)} a final poll of {c.venue} races {c.races}: one race a poll")
            continue
        w = next(x for x in wins if (x.venue, (x.race,)) == (c.venue, c.races))
        wrong = ahead_of(wins, w, c.t)
        if wrong is w:
            out.append(f"{ff.hhmm(c.t)} polled {c.venue} {c.races[0]} outside its window or done")
        elif wrong is not None:
            out.append(f"{ff.hhmm(c.t)} polled {c.venue} {c.races[0]} while {wrong.venue}"
                       f" {wrong.race} (post {ff.hhmm(wrong.post)}) was due")  # fmt: skip
    last: dict[tuple, datetime] = {}
    for c in polls:
        key = (c.venue, c.races)
        if key in last and c.t - last[key] < interval - EPS:
            out.append(f"{ff.hhmm(c.t)} {c.venue} {c.races}: {ff.secs(c.t - last[key]):.2f} s"
                       f" after its previous poll")  # fmt: skip
        last[key] = c.t
    spans = busy_spans(run)
    for a, b in stretches(wins):
        prev = a - interval
        for q in [c.t for c in polls if a - EPS <= c.t <= b + EPS] + [b]:
            due = prev + interval
            if due < q - EPS and not covered(spans, due, q):
                out.append(f"idle with a final poll due from {ff.hhmm(due)} to {ff.hhmm(q)}")
            prev = max(prev, q)
    return out


def events(run: ff.Run, kind: str) -> list[tuple[datetime, dict]]:
    return [(t, e) for t, e in run.store.events if e.get("event") == kind]


def assert_first_sight_written(run: ff.Run, wins: list[Window]) -> None:
    """Each post - 2 board seen: written at once, rows as fetched, one final_board event; none
    for a race whose board was not seen."""
    boards = events(run, "final_board")
    for w in (w for w in wins if w.seen is not None):
        c, stamp, race_id = w.seen, w.post - POST_MINUS_2, rid(w.venue, w.race)
        done = c.t + duration(c) + EPS
        hits = [
            t
            for t, (_, cap) in zip(run.store.write_at, run.store.writes, strict=True)
            if any(r["race_id"] == race_id and r.get("source_update_utc") == stamp
                   and r.get("fetched_utc") == c.t for r in cap.rows)
        ]  # fmt: skip
        assert hits, f"{race_id}: the post - 2 board polled at {ff.hhmm(c.t)} was not written"
        assert hits[0] <= done, f"{race_id}: written at {ff.hhmm(hits[0])}, not at once"
        mine = [(t, e) for t, e in boards if e.get("race_id") == race_id]
        assert len(mine) == 1, f"{race_id}: {len(mine)} final_board events"
        t, e = mine[0]
        assert as_utc(e.get("stamp_utc")) == stamp, e
        assert as_utc(e.get("fetched_utc")) == c.t, e
        assert t <= done, f"{race_id}: the event came at {ff.hhmm(t)}, not at once"
    unseen = {rid(w.venue, w.race) for w in wins if w.seen is None}
    wrong = [e for _, e in boards if e.get("race_id") in unseen]
    assert wrong == [], f"final_board events for boards never fetched: {wrong[:3]}"


# ---------------------------------------------------------------- the DoD


def test_polls_only_the_next_race_until_the_post_minus_2_stamp(root):
    shipped = load_country_yaml("japan", "logger")
    cfg = shipped_cfg()
    fin = cfg.get("final")
    assert isinstance(fin, dict), f"logger.yaml ships no JRA `final` tier: {sorted(cfg)}"
    assert {k: float(fin.get(k, "nan")) for k in SHIPPED} == SHIPPED, fin
    assert "final" not in source_config(copy.deepcopy(shipped), "nar"), "JRA only"

    for name in ("shipped-3", "overlap-3"):
        run = run_of(name, root)
        fin = run.cfg["final"]
        wins = windows(run, fin)
        assert finals(run), f"{name}: no final poll all day"
        breaks = final_breaks(run, fin)
        assert breaks == [], f"{name}: {len(breaks)} breaks: {breaks[:6]}"
        polled = {(c.venue, c.races) for c in finals(run)}
        unpolled = [(w.venue, w.race) for w in wins if (w.venue, (w.race,)) not in polled]
        assert unpolled == [], f"{name}: races never polled: {unpolled}"
        assert any(w.seen for w in wins), f"{name}: no post - 2 board seen all day"
        assert_first_sight_written(run, wins)

    # without the key, or on a site without capture_final, no final poll and tier 1 as before
    plain = shipped_cfg()
    plain.pop("final", None)
    quiet = simulate(ff.card(2, *ff.CARDS["358"]), plain, root / "jra-block-no-key.txt")
    assert finals(quiet) == [] and quiet.store.events == []
    tc.assert_tier1_holds(quiet)
    keyed = with_final(shipped_cfg(), SHIPPED)
    old = tc.simulate(ff.card(2, *ff.CARDS["358"]), keyed, root / "jra-block-no-method.txt")
    assert not any(c.kind == FINAL for c in old.net.calls)
    tc.assert_tier1_holds(old)


def test_the_earlier_post_wins_when_two_races_are_in_the_window(root):
    run = run_of("overlap-3", root)
    fin = run.cfg["final"]
    wins = windows(run, fin)
    contested = [
        c
        for c in finals(run)
        if any(w.start <= c.t <= w.close and (w.venue, (w.race,)) != (c.venue, c.races)
               for w in wins)
    ]  # fmt: skip
    assert contested, "the card never put two races in the window at once"
    for c in contested:
        w = next(x for x in wins if (x.venue, (x.race,)) == (c.venue, c.races))
        wrong = ahead_of(wins, w, c.t)
        assert wrong is None, (
            f"{ff.hhmm(c.t)} polled {c.venue} {c.races} while {wrong.venue} {wrong.race}"
            f" (post {ff.hhmm(wrong.post)}) was due"
        )
    first_poll = {}
    for c in finals(run):
        first_poll.setdefault((c.venue, c.races), c.t)
    handed = [
        w for w in wins
        if first_poll.get((w.venue, (w.race,)), w.start) > w.start + timedelta(seconds=30)
    ]  # fmt: skip
    assert handed, "no race waited for an earlier post's race to be done"
    assert final_breaks(run, fin) == []


def test_stops_at_post_minus_55s_and_records_a_miss(root):
    for name in ("shipped-3", "changed-2"):
        run = run_of(name, root)
        fin = run.cfg.get("final")
        assert isinstance(fin, dict), f"{name}: the schedule has no `final` tier"
        wins = windows(run, fin)
        by = {(w.venue, w.race): w for w in wins}
        late = [c for c in finals(run) if c.t > by[(c.venue, c.races[0])].close + EPS]
        assert late == [], f"{name}: polls after post - until_s: {late[:3]}"
        assert final_breaks(run, fin) == [], final_breaks(run, fin)[:6]
        missed = [w for w in wins if w.seen is None]
        seen = [w for w in wins if w.seen is not None]
        assert missed and seen, f"{name}: {len(missed)} missed, {len(seen)} seen"
        misses = events(run, "final_board_missed")
        for w in missed:
            race_id = rid(w.venue, w.race)
            mine = [t for t, e in misses if e.get("race_id") == race_id]
            assert len(mine) == 1, f"{name} {race_id}: {len(mine)} final_board_missed events"
            last = max(c.t for c in finals(run) if (c.venue, c.races) == (w.venue, (w.race,)))
            assert last <= mine[0] <= w.post, (name, race_id, mine[0])
        seen_ids = {rid(w.venue, w.race) for w in seen}
        assert not [e for _, e in misses if e.get("race_id") in seen_ids], f"{name}: a miss seen"
        assert_first_sight_written(run, wins)

    # a 70 s lag shows the board after the shipped close (post - 55 s); the changed close
    # (post - 30 s) leaves 20 s to catch it
    changed = windows(run_of("changed-2", root), run_of("changed-2", root).cfg["final"])
    assert any(w.seen is not None and 65 < lag_of(w.venue, w.race) <= 75 for w in changed), (
        "until_s is not read: no board published after post - 0:55 was caught before post - 0:30"
    )


def test_never_exceeds_the_global_rate_limit(root):
    run = run_of("shipped-3", root)
    assert finals(run), "no final poll all day"
    assert tc.rate_breaks(run, OWNER_RPS) == [], tc.rate_breaks(run, OWNER_RPS)[:5]
    sent = [c for c in run.net.calls if not c.refused]
    overlaps = [
        f"{ff.hhmm(b.t)} {b.kind} before {a.kind} of {ff.hhmm(a.t)} ended"
        for a, b in zip(sent, sent[1:], strict=False)
        if b.t < a.t + duration(a) - EPS
    ]
    assert overlaps == [], overlaps[:5]
    assert all(c.requests == 1 and c.rps <= OWNER_RPS + 1e-9 for c in finals(run))
    calls, sites = run.net.calls, run.net.site_of
    assert len(sites) == len(calls)
    for i, c in enumerate(calls):
        if c.kind != FINAL:
            continue
        before = [j for j in range(i) if calls[j].kind != FINAL]
        assert before and sites[i] is sites[before[-1]], (
            f"{ff.hhmm(c.t)}: a final poll on another site than the other tiers' (another rate)"
        )
    tc.assert_tier1_holds(run)


# ---------------------------------------------------------------- the JRA site and the store


class Mono:
    """A fake monotonic clock for the Fetcher: only its sleeps move it."""

    def __init__(self):
        self.t = 1000.0

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


@pytest.mark.parametrize(("race", "rate"), [(2, 2.5), (4, 1.25)])
def test_the_jra_site_s_final_poll_is_one_request_through_its_fetcher(race, rate):
    sat = date(2026, 11, 28)
    world = dbl.World({sat: [dbl.Meeting("TOK", 5)]})
    meeting = world.meeting(sat, "TOK").name
    board = world.race(sat, "TOK", race)
    link = world.odds_link(sat, "TOK", race, "winplace")
    site = dbl.JradbSite(dict(world.pages))
    mono, starts = Mono(), []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(mono.t)
        return site.handler(request)

    http = {**dbl.HTTP, "hosts": {"default": {"requests_per_second": rate, "jitter": 0.0}}}
    fetcher = dbl.RecordingFetcher("jra", http=http, transport=httpx.MockTransport(handler),
                                   sleep=mono.sleep, clock=mono.clock)  # fmt: skip
    runners = {h: (board.win[h], board.place[h]) for h in board.win}
    with fetcher:
        jra = JraSite(fetcher, sat, ["WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE"],
                      lambda: datetime(2026, 11, 28, 5, 0, tzinfo=UTC), dbl.HOST, rate)  # fmt: skip
        jra.capture("TOK", [race])  # tier 1's walk: the run's links are read
        for k, minute in enumerate((18, 19, 20)):
            win_tickets, place_tickets = 40_000 + 1_111 * k * race, 20_000 + 707 * k
            site.pages[link] = pages.win_place(
                sat, meeting, race, runners, state=f"14時{minute:02d}分現在",
                votes=[("単勝", win_tickets), ("複勝", place_tickets)],
            )  # fmt: skip
            sent, before = len(site.seen), fetcher.requests_sent
            cap = jra.capture_final("TOK", race)
            assert site.links()[sent:] == [link], "one POST, the cached 単勝・複勝 link"
            assert cap.requests == 1 == fetcher.requests_sent - before
            assert dbl.price_rows(cap.rows) == world.expected_rows(sat, "TOK", ["WIN", "PLACE"],
                                                                   [race])  # fmt: skip
            totals = {r["pool"]: r for r in cap.rows if r["combination"] == "__pool__"}
            assert totals["WIN"].get("tickets") == win_tickets, totals
            assert totals["PLACE"].get("tickets") == place_tickets, totals
            clocks = {as_utc(r["source_update_utc"]) for r in cap.rows}
            assert len(clocks) == 1
            assert clocks.pop().astimezone(ff.JST).strftime("%H:%M") == f"14:{minute:02d}"
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert gaps and min(gaps) >= 1.0 / rate - 1e-9, f"requests {gaps} apart at {rate} req/s"


def test_events_are_lines_of_the_day_events_file():
    day = date(2026, 12, 5)
    stamp = datetime(2026, 12, 5, 1, 58, tzinfo=UTC)
    fetched = datetime(2026, 12, 5, 10, 59, 7, 250000, tzinfo=ff.JST)
    store = OddsLogStore(day, lambda: fetched)
    first = {"event": "final_board", "race_id": "jra:2026-12-05:NAK:03", "stamp_utc": stamp,
             "fetched_utc": fetched}  # fmt: skip
    second = {"event": "final_board_missed", "race_id": "jra:2026-12-05:HSN:04"}
    store.write_event(first)
    store.write_event(second)
    path = paths.odds_snapshot_path("jra", day.isoformat(), "NAK").with_name("events.jsonl")
    assert path.parent == paths.odds_snapshot_path("jra", day.isoformat(), "HSN").parent
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert {k: lines[0][k] for k in ("event", "race_id")} == {
        "event": "final_board", "race_id": "jra:2026-12-05:NAK:03"}  # fmt: skip
    assert as_utc(lines[0]["stamp_utc"]) == stamp
    assert as_utc(lines[0]["fetched_utc"]) == fetched
    assert lines[0]["fetched_utc"].endswith("+00:00"), "instants as ISO UTC"
    assert {k: lines[1][k] for k in ("event", "race_id")} == second
