"""The capture's link cache and the Win and Place sales on every 単勝・複勝 page (ticket #1107).

JRA's odds pages are reached through the オッズ menu, then the meeting's race list, then the page
the race's row links (`jra/capture.py`). Until #1107 every capture walked all three, so a check of
one race cost three requests where one would do. JRA prints each link as (path, cname); the
capture never computes a cname's checksum, it keeps the ones JRA printed.

Contract pinned here (the coder follows it):
- `capture_meeting(fetcher, race_date, venue, pools, *, races=..., now=..., raw_pages=...,
  links=None)`: `links` is a mutable mapping (a plain dict to start with) the capture keeps the
  links it read in, between calls; None keeps today's behaviour (every call walks). With `links`,
  a capture whose asked races' asked pages were all read before (same race date, venue, race and
  page) POSTs those links directly to the odds path: one request per distinct odds page, no menu,
  no race list. A capture of another meeting or race date walks as before.
- A cached link that answers with anything but that race's page (an error page with no date line,
  a page of another race, a page of another meeting) drops the entry, logs a warning from the
  capture module naming the race (race_id) or the cname, and falls back to the full walk, whose
  links replace the stale ones. The capture's rows are those of the right pages only. When the
  walk too answers for another meeting, WrongMeeting is raised as before.
- `log_day.JraSite` keeps one such cache for its life (one logger run): its captures, tier-1 and
  the Win/Place polls (`capture_win_place`) share it; a new JraSite starts empty.
- Win and Place sales (発売票数, the `#votes` block): every 単勝・複勝 page a capture reads gives
  the WIN and PLACE pool-total rows (combination "__pool__") a `tickets` key, the whole number of
  tickets the page prints, beside the page clock (`source_update_utc`) and the page's
  `fetched_utc`, as the price rows of that page carry them. A pool whose cell is not a whole
  number, or a page printing no block, gives no sales for it. The rows reach the odds log as
  written by `log_day.OddsLogStore.write`.

Pages are synthetic (jradb_pages.py) and served by jradb_double.py through the real Fetcher.
Expected values come from the double's invented boards, never from the code under test.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# isort: split
from horsetrack.core import paths
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.jra.capture import WrongMeeting, capture_meeting
from horsetrack.countries.japan.logger.log_day import JraSite, OddsLogStore

# isort: split
import jradb_double as dbl
import jradb_pages as pages
from jradb_double import HOST, KIND_POOLS, KINDS, ODDS_MENU, Meeting, World

UTC = timezone.utc
JST = ZoneInfo("Asia/Tokyo")
SAT, SUN = date(2026, 11, 28), date(2026, 11, 29)
ALL_POOLS = ["WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE"]
WIN_PLACE = ["WIN", "PLACE"]
T0 = datetime(2026, 11, 28, 5, 0, 15, tzinfo=UTC)
CAPTURE_LOG = "horsetrack.countries.japan.jra.capture"
TOTAL = "__pool__"
OTHER_MEETING = (SUN, dbl.meeting_name("NAK", 4, 2))  # a page dated for another meeting


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch) -> Path:
    """Raw pages and logs under tmp_path; no real `.env` or environment variable can supply a
    setting."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr("horsetrack.core.env.repo_root", lambda: root)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("HORSETRACK_USER_AGENT", raising=False)
    return root


def week(tok_races: int = 6) -> World:
    """Sat: Tokyo and Kyoto; Sun: Tokyo again (the next day of the meeting)."""
    return World(
        {
            SAT: [Meeting("TOK", tok_races), Meeting("KYO", 5, nichi=3)],
            SUN: [Meeting("TOK", 4, nichi=8)],
        }
    )


def serve(world_pages) -> tuple[dbl.JradbSite, dbl.RecordingFetcher]:
    site = dbl.JradbSite(dict(world_pages))
    return site, dbl.make_fetcher(site)


class Ticks:
    """now(): T0, T0 + 1 s, ... one step per call."""

    def __init__(self, start: datetime = T0):
        self.start, self.calls = start, 0

    def __call__(self) -> datetime:
        self.calls += 1
        return self.start + timedelta(seconds=self.calls - 1)


def page_links(world: World, day: date, venue: str, races, pools) -> list[dbl.Link]:
    """The distinct odds pages `pools` of `races` are on (one per page kind holding an asked
    pool), in race order."""
    return [
        world.odds_link(day, venue, n, kind)
        for n in races
        for kind in KINDS
        if set(KIND_POOLS[kind]) & set(pools)
    ]


def moved(world: World, day: date, venue: str, n: int, step: int) -> dbl.Race:
    """Race `n`'s board moved by `step`: every price changed, so a capture that did not fetch
    the page again cannot show it."""
    race = world.race(day, venue, n)
    return dataclasses.replace(
        race,
        win={h: round(p + 0.7 * step, 1) for h, p in race.win.items()},
        place={h: (round(lo + 0.1 * step, 1), round(hi + 0.3 * step, 1))
               for h, (lo, hi) in race.place.items()},
        quinella={k: round(p + 1.1 * step, 1) for k, p in race.quinella.items()},
        wide={k: (round(lo + 0.2 * step, 1), round(hi + 0.4 * step, 1))
              for k, (lo, hi) in race.wide.items()},
    )  # fmt: skip


def serve_moved(site: dbl.JradbSite, world: World, day: date, venue: str, races, step: int):
    """Serve each race's odds pages with its board moved by `step`, at the same links; the price
    rows a capture of `pools` must then show."""
    meeting = world.meeting(day, venue).name
    boards = {n: moved(world, day, venue, n, step) for n in races}
    for n, race in boards.items():
        for kind in KINDS:
            site.pages[world.odds_link(day, venue, n, kind)] = World.odds_page(
                race, kind, day, meeting
            )

    def expected(pools) -> list[tuple]:
        rows = [row for race in boards.values() for row in race.expected(pools)]
        return sorted(rows, key=dbl._sort_key)

    return expected


def capture_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == CAPTURE_LOG and r.levelno >= logging.WARNING
    ]


# ---------------------------------------------------------------- the cache


@pytest.mark.parametrize(
    ("races", "first_pools", "then_pools"),
    [
        ([2], ALL_POOLS, ALL_POOLS),
        ([1, 3, 4], ALL_POOLS, WIN_PLACE),
        ([2, 5], WIN_PLACE, WIN_PLACE),
        ([1, 2, 3, 4, 5, 6], ["WIN", "PLACE", "QUINELLA"], ["QUINELLA"]),
    ],
)
def test_cached_cname_posts_directly_after_the_first_walk(races, first_pools, then_pools):
    world = week()
    site, fetcher = serve(world.pages)
    links: dict = {}
    with fetcher:
        first = capture_meeting(fetcher, SAT, "TOK", first_pools, races=races, now=Ticks(),
                                raw_pages="none", links=links)  # fmt: skip
        walked = page_links(world, SAT, "TOK", races, first_pools)
        assert first.requests == 2 + len(walked)
        assert site.links()[:2] == [ODDS_MENU, world.odds_list(SAT, "TOK")]
        assert sorted(site.links()[2:]) == sorted(walked)
        assert dbl.price_rows(first.rows) == world.expected_rows(SAT, "TOK", first_pools, races)

        want = page_links(world, SAT, "TOK", races, then_pools)
        for step in (1, 2):  # the boards move between captures: each page is fetched again
            expected = serve_moved(site, world, SAT, "TOK", races, step)
            sent, before = len(site.seen), fetcher.requests_sent
            cap = capture_meeting(fetcher, SAT, "TOK", then_pools, races=races, now=Ticks(),
                                  raw_pages="none", links=links)  # fmt: skip
            got = site.links()[sent:]
            assert ODDS_MENU not in got, f"capture {step + 1} walked the menu again: {got}"
            assert world.odds_list(SAT, "TOK") not in got, f"capture {step + 1}: the race list"
            assert sorted(got) == sorted(want), "one request per asked odds page, its cached link"
            assert cap.requests == len(want) == fetcher.requests_sent - before
            assert all(s.served for s in site.seen[sent:])
            assert dbl.price_rows(cap.rows) == expected(then_pools)


def test_the_cache_is_kept_per_race_date_and_venue():
    world = week()
    site, fetcher = serve(world.pages)
    links: dict = {}
    asked = [1, 2]
    with fetcher:
        capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=asked, now=Ticks(),
                        raw_pages="none", links=links)  # fmt: skip
        for day, venue in ((SAT, "KYO"), (SUN, "TOK")):  # never TOK Saturday's links
            sent = len(site.seen)
            cap = capture_meeting(fetcher, day, venue, WIN_PLACE, races=asked, now=Ticks(),
                                  raw_pages="none", links=links)  # fmt: skip
            assert site.links()[sent : sent + 2] == [ODDS_MENU, world.odds_list(day, venue)]
            assert cap.requests == 2 + len(asked)
            assert dbl.price_rows(cap.rows) == world.expected_rows(day, venue, WIN_PLACE, asked)
        for day, venue in ((SAT, "TOK"), (SAT, "KYO"), (SUN, "TOK")):  # each its own links now
            sent = len(site.seen)
            cap = capture_meeting(fetcher, day, venue, WIN_PLACE, races=asked, now=Ticks(),
                                  raw_pages="none", links=links)  # fmt: skip
            assert sorted(site.links()[sent:]) == sorted(
                page_links(world, day, venue, asked, WIN_PLACE)
            )
            assert dbl.price_rows(cap.rows) == world.expected_rows(day, venue, WIN_PLACE, asked)


def test_a_jra_site_keeps_its_links_for_its_run_only():
    world = week()
    site, fetcher = serve(world.pages)
    asked = [1, 2]
    pages_all = page_links(world, SAT, "TOK", asked, ALL_POOLS)
    pages_wp = page_links(world, SAT, "TOK", asked, WIN_PLACE)
    with fetcher:
        run = JraSite(fetcher, SAT, list(ALL_POOLS), Ticks(), HOST, 1000.0)
        assert run.capture("TOK", asked).requests == 2 + len(pages_all)
        sent = len(site.seen)
        again = run.capture("TOK", asked)
        assert sorted(site.links()[sent:]) == sorted(pages_all)
        assert again.requests == len(pages_all)
        assert dbl.price_rows(again.rows) == world.expected_rows(SAT, "TOK", ALL_POOLS, asked)
        sent = len(site.seen)
        polled = run.capture_win_place("TOK", asked)  # #1103's poll shares the run's links
        assert sorted(site.links()[sent:]) == sorted(pages_wp)
        assert polled.requests == len(pages_wp)
        # a new run (a restart, a fresh site) rebuilds its links from the menu
        fresh = JraSite(fetcher, SAT, list(ALL_POOLS), Ticks(), HOST, 1000.0)
        sent = len(site.seen)
        assert fresh.capture("TOK", asked).requests == 2 + len(pages_all)
        assert site.links()[sent] == ODDS_MENU


# ---------------------------------------------------------------- the fallback


@pytest.mark.parametrize("races", [[2], [1, 3]])
@pytest.mark.parametrize("answer", ["error-page", "other-race", "other-meeting"])
def test_a_wrong_page_drops_the_cache_and_walks_again(answer, races, caplog):
    world = week()
    site, fetcher = serve(world.pages)
    links: dict = {}
    meeting = world.meeting(SAT, "TOK").name
    with fetcher:
        capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=races, now=Ticks(),
                        raw_pages="none", links=links)  # fmt: skip
        old = {n: world.odds_link(SAT, "TOK", n, "winplace") for n in races}
        # JRA re-issues every link (new checksums); the old ones now answer `answer`
        scrambled, mapping = dbl.scramble(world.pages)
        for link in old.values():
            if answer == "other-race":  # the right meeting, another race's page
                scrambled[link] = world.pages[world.odds_link(SAT, "TOK", 6, "winplace")]
            elif answer == "other-meeting":
                scrambled[link] = dbl.relabel(world.pages[link], SAT, meeting, *OTHER_MEETING)
        site.pages.clear()
        site.pages.update(scrambled)
        new = {n: (path, mapping[cname]) for n, (path, cname) in old.items()}
        race_list = world.odds_list(SAT, "TOK")
        new_list = (race_list[0], mapping[race_list[1]])

        sent = len(site.seen)
        with caplog.at_level(logging.WARNING, logger=CAPTURE_LOG):
            cap = capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=races, now=Ticks(),
                                  raw_pages="none", links=links)  # fmt: skip
        got = site.links()[sent:]
        assert dbl.price_rows(cap.rows) == world.expected_rows(SAT, "TOK", WIN_PLACE, races)
        assert got[0] in old.values(), f"the cached link was not tried first: {got}"
        assert ODDS_MENU in got, f"no fallback walk after {answer}: {got}"
        walk = got[got.index(ODDS_MENU) :]
        assert walk[1] == new_list
        assert set(new.values()) <= set(walk[2:]), "the walk reads the re-issued links"
        assert cap.requests == len(got)
        said = capture_warnings(caplog)
        names = [f"jra:{SAT.isoformat()}:TOK:{n:02d}" for n in races]
        names += [cname for _, cname in old.values()]
        assert any(name in text for text in said for name in names), (
            f"the fallback is not logged as a warning naming the race or the link: {said}"
        )

        # the walk's links replaced the stale ones: the next capture costs one request a page
        sent = len(site.seen)
        again = capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=races, now=Ticks(),
                                raw_pages="none", links=links)  # fmt: skip
        assert sorted(site.links()[sent:]) == sorted(new.values())
        assert again.requests == len(races)
        assert dbl.price_rows(again.rows) == world.expected_rows(SAT, "TOK", WIN_PLACE, races)


def test_a_walk_that_answers_for_another_meeting_too_still_raises():
    world = week()
    site, fetcher = serve(world.pages)
    links: dict = {}
    meeting = world.meeting(SAT, "TOK").name
    asked = [3]
    served = [world.odds_list(SAT, "TOK"), *world.odds_links(SAT, "TOK", 3).values()]
    with fetcher:
        capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=asked, now=Ticks(),
                        raw_pages="none", links=links)  # fmt: skip
        for link in served:  # the site answers for another meeting, the race list included
            site.pages[link] = dbl.relabel(world.pages[link], SAT, meeting, *OTHER_MEETING)
        with pytest.raises(WrongMeeting):
            capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=asked, now=Ticks(),
                            raw_pages="none", links=links)  # fmt: skip
        for link in served:  # the site is right again
            site.pages[link] = world.pages[link]
        sent = len(site.seen)
        cap = capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=asked, now=Ticks(),
                              raw_pages="none", links=links)  # fmt: skip
        assert site.links()[sent] == ODDS_MENU, "the stale entry was kept"
        assert dbl.price_rows(cap.rows) == world.expected_rows(SAT, "TOK", WIN_PLACE, asked)


# ---------------------------------------------------------------- Win and Place sales

# Per capture, per race: (the page clock as printed, 単勝 tickets, 複勝 tickets). A ticket count
# printed as text is not a number; None for both prints no 発売票数 block (before the sales).
SALES_ROUNDS = [
    {
        1: ("11時07分現在", 10_234, 5_120),
        2: ("12時14分現在", 220_468, 97_777),
        3: ("13時21分現在", "発売前", 6_000),
        4: ("14時28分現在", None, None),
    },
    {
        1: ("11時08分現在", 11_734, 5_921),
        2: ("12時15分現在", 231_002, 99_010),
        3: ("13時22分現在", 1_412, 6_480),
        4: ("14時29分現在", 3_003, None),
    },
]


def sales_page(world: World, n: int, clock: str, win, place) -> bytes:
    race = world.race(SAT, "TOK", n)
    runners = {h: (race.win[h], race.place[h]) for h in race.win}
    votes = [] if win is None and place is None else [("単勝", win), ("複勝", place)]
    votes = [(label, tickets) for label, tickets in votes if tickets is not None]
    return pages.win_place(SAT, world.meeting(SAT, "TOK").name, n, runners, state=clock,
                           votes=votes)  # fmt: skip


def page_clock(text: str, fetched: datetime) -> datetime:
    """The instant a page clock 'HH時MM分現在' names: that wall time in Tokyo on the fetch's Tokyo
    date, the day before when that is later than the fetch."""
    hh, mm = int(text[:2]), int(text[3:5])
    local = datetime.combine(fetched.astimezone(JST).date(), time(hh, mm), tzinfo=JST)
    if local > fetched:
        local -= timedelta(days=1)
    return local.astimezone(UTC)


def as_utc(value) -> datetime:
    out = datetime.fromisoformat(value) if isinstance(value, str) else value
    assert out.tzinfo is not None, f"a naive instant in the log: {value!r}"
    return out.astimezone(UTC)


def test_sales_counts_are_logged_with_the_page_clock():
    world = week()
    site, fetcher = serve(world.pages)
    links: dict = {}
    asked = sorted(SALES_ROUNDS[0])
    store = OddsLogStore(SAT, lambda: T0)
    bounds = []
    with fetcher:
        for sales in SALES_ROUNDS:  # the first capture walks, the second uses the cache
            for n, (clock, win, place) in sales.items():
                link = world.odds_link(SAT, "TOK", n, "winplace")
                site.pages[link] = sales_page(world, n, clock, win, place)
            before = datetime.now(UTC)
            cap = capture_meeting(fetcher, SAT, "TOK", WIN_PLACE, races=asked, now=Ticks(),
                                  raw_pages="none", links=links)  # fmt: skip
            bounds.append((before, datetime.now(UTC)))
            assert store.write("TOK", cap) == len(cap.rows)

    members = list(odds_log.iter_members(paths.odds_snapshot_path("jra", SAT.isoformat(), "TOK")))
    assert len(members) == len(SALES_ROUNDS)
    for member, sales, (before, after) in zip(members, SALES_ROUNDS, bounds, strict=True):
        got = {
            (row["race_id"], row["pool"]): row
            for row in member
            if row.get("combination") == TOTAL
            and row.get("pool") in WIN_PLACE
            and row.get("tickets") is not None
        }
        want = {}
        for n, (_, win, place) in sales.items():
            rid = f"jra:{SAT.isoformat()}:TOK:{n:02d}"
            for pool, tickets in (("WIN", win), ("PLACE", place)):
                if isinstance(tickets, int):
                    want[(rid, pool)] = tickets
        assert sorted(got) == sorted(want), "the Win and Place sales the pages print"
        for (rid, pool), tickets in want.items():
            row = got[(rid, pool)]
            assert row["tickets"] == tickets and isinstance(row["tickets"], int), row
            prices = [r for r in member if r["race_id"] == rid and r["combination"] != TOTAL]
            assert prices, f"no price rows of {rid}"
            fetched = as_utc(row["fetched_utc"])
            assert {as_utc(r["fetched_utc"]) for r in prices} == {fetched}, "the page's fetch"
            assert before <= fetched <= after
            clock = sales[int(rid[-2:])][0]
            assert as_utc(row["source_update_utc"]) == page_clock(clock, fetched), row
