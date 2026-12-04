"""Capturing a JRA meeting from JRADB through the ingest fetcher (ported from HKTrack's
`sources/jra/official.py`: `_race_list`, `_check`, `live_odds`, `card_tasks`).

Only the entry menus are fixed (出馬表, オッズ and レース結果); every other (path, cname) is
read off a page already fetched. Every request is a FetchTask: POST, form body `cname=<code>`,
mutable. Each call starts at its menu, except an odds capture given a link cache (ticket #1107,
`capture_meeting`'s `links`): it keeps each race's odds links as the race list printed them and
POSTs them directly on later calls, falling back to the walk when a cached page is not that race's.
No checksum is ever computed. Pages are untrusted data, only parsed.

Change from HKTrack, fixing (d): a page whose date line names another meeting raises WrongMeeting,
and a meeting the menu does not list raises NotListed. HKTrack's `live_odds` swallowed both into
an empty list, so a loop kept writing 0-row captures and its stop rule never fired.
"""

from __future__ import annotations

import gzip
import logging
import os
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup, Tag

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml, load_source
from horsetrack.core.ingest.fetcher import CircuitOpen, Fetcher, FetchError
from horsetrack.core.ingest.types import FetchTask, RawPage
from horsetrack.countries.japan.jra import exotic_pages as ep
from horsetrack.countries.japan.jra import official_card
from horsetrack.countries.japan.jra import official_pages as op

log = logging.getLogger(__name__)

SOURCE = "jra"
RAW_PAGES = ("all", "none")
CARD_MENU = op.Link("/JRADB/accessD.html", "pw01dli00/F3")  # 出馬表: this week's meetings
ODDS_MENU = op.Link(op.ODDS_PATH, "pw15oli00/6D")  # オッズ: this week's meetings
RESULTS_MENU = op.Link(op.RESULTS_PATH, "pw01sli00/AF")  # レース結果: this week's meetings (#225)
# Tier 1, every round: the four of #23 and, since #358, 枠連 on a page of its own
ODDS_POOLS = ("WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "BRACKET_QUINELLA")
TIER2_POOLS = ("FORECAST", "TRIO", "TIERCE")  # ticket #130 (枠連 moved to tier 1 in #358)
_BOARD_POOLS = ("BRACKET_QUINELLA", *TIER2_POOLS)  # pages read by exotic_pages, a pool each


# (race date, venue, race) -> {pool: the odds page its race-list row links} (ticket #1107)
Links = MutableMapping[tuple[date, str, int], dict[str, op.Link]]


class WrongMeeting(RuntimeError):
    """A page the site served belongs to another meeting (or race) than the one asked for."""


class NotListed(RuntimeError):
    """The menu does not list the meeting asked for (not published yet, or no racing)."""


@dataclass(frozen=True)
class MeetingCapture:
    rows: list[dict[str, Any]]  # official_pages.odds_rows dicts, all with this snapshot_utc
    snapshot_utc: datetime
    requests: int  # HTTP requests this capture sent


@dataclass(frozen=True)
class CardCapture:
    """The race cards (出馬表) one capture read (ticket #426): official_card.parse's rows, each
    with its card page's `fetched_utc` and the capture's `snapshot_utc`."""

    races: list[dict[str, Any]]  # "races" rows, one per card read
    runners: list[dict[str, Any]]  # "racecard_runners" rows
    snapshot_utc: datetime
    requests: int  # HTTP requests this capture sent


@dataclass
class Win5:
    """The day's WIN5 legs (race_ids) once a tier-2 capture read the WIN5 page; None before."""

    legs: list[str] | None = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def race_id(race_date: date, venue: str, number: int) -> str:
    """jra:<YYYY-MM-DD>:<VENUE>:<NN> (docs/specs/odds-log.md)."""
    return f"{SOURCE}:{race_date.isoformat()}:{venue}:{number:02d}"


def task(page_type: str, link: op.Link, year: int) -> FetchTask:
    path, cname = link
    host = load_source("japan", SOURCE).hosts.official.rstrip("/")
    return FetchTask(SOURCE, page_type, cname.split("/")[0], host + path, year, method="POST",
                     body=urlencode({"cname": cname}), mutable=True)  # fmt: skip


def _get(
    fetcher: Fetcher, page_type: str, link: op.Link, year: int
) -> tuple[BeautifulSoup, RawPage]:
    page = fetcher.fetch(task(page_type, link, year))
    return op.soup(page.body), page


def _menu(fetcher: Fetcher, menu_link: op.Link, race_date: date) -> BeautifulSoup:
    """A menu, refused as an error page when it lists no meeting at all."""
    menu, _ = _get(fetcher, "official_menu", menu_link, race_date.year)
    if not op._meeting_links(menu, menu_link.path):
        raise ValueError(f"menu {menu_link.cname} lists no meeting at all (an error page?)")
    return menu


def _check(doc: BeautifulSoup, race_date: date, venue: str, what: str) -> None:
    _verdict(op.page_meeting(doc), race_date, venue, what)


def _verdict(shown: tuple[date, str | None] | None, race_date: date, venue: str, what: str) -> None:
    if shown is None:
        raise ValueError(f"{what}: not a JRADB page with a date line (an error page?)")
    if shown != (race_date, venue):
        raise WrongMeeting(
            f"{what} is for {shown[0]} {shown[1] or '?'}, asked for {race_date} {venue}: refused"
        )


def _check_race(shown: int | None, race_no: int, what: str) -> None:
    if shown != race_no:
        raise WrongMeeting(f"{what} is for race {shown}, asked for race {race_no}: refused")


def _race_list(
    fetcher: Fetcher, menu_link: op.Link, page_type: str, race_date: date, venue: str
) -> tuple[BeautifulSoup, BeautifulSoup]:
    """The menu, and the meeting's race list off it, its date line checked."""
    menu = _menu(fetcher, menu_link, race_date)
    link = op.meetings_on(menu, race_date, menu_link.path).get(venue)
    if link is None:
        raise NotListed(f"{race_date} {venue} is not on the menu {menu_link.cname}")
    race_list, _ = _get(fetcher, page_type, link, race_date.year)
    _check(race_list, race_date, venue, f"race list {link.cname}")
    return menu, race_list


def sales_open(fetcher: Fetcher, race_date: date) -> bool:
    """Whether the オッズ menu lists a meeting under `race_date`'s heading (ticket #358): the race
    date's sales are open, the day-before sales from the evening before (1 request). A menu that
    lists no meeting at all raises ValueError (an error page?), as for the other menus."""
    return bool(op.meetings_on(_menu(fetcher, ODDS_MENU, race_date), race_date, ODDS_MENU.path))


def discover_venues(fetcher: Fetcher, race_date: date) -> list[str]:
    """Venue codes of every meeting under `race_date`'s heading of the 出馬表 menu (1 request)."""
    return list(op.meetings_on(_menu(fetcher, CARD_MENU, race_date), race_date, CARD_MENU.path))


def read_post_times(fetcher: Fetcher, race_date: date, venue: str) -> dict[int, datetime]:
    """Race number -> post time (aware UTC): the 出馬表 menu, then the card race list
    (2 requests)."""
    _, race_list = _race_list(fetcher, CARD_MENU, "official_card_racelist", race_date, venue)
    return op.post_times(race_list, race_date)


def capture_cards(
    fetcher: Fetcher,
    race_date: date,
    venue: str,
    *,
    races: Sequence[int] | None = None,
    now: Callable[[], datetime] = utc_now,
) -> CardCapture:
    """The race cards (出馬表, ticket #426) of every race of the meeting (or `races` only), in
    race-list order: the 出馬表 menu, the card race list, then the card page each race's row links
    (2 + races requests). Each page is read by `official_card.parse`, its rows stamped with the
    page's fetch time (`fetched_utc`) and the capture's `snapshot_utc` (`now()`, before the first
    request). Raises NotListed, WrongMeeting (a card page of another meeting or race) or
    ValueError (an error page). A race whose row links no card page is skipped with a warning."""
    snapshot_utc = now()
    start = fetcher.requests_sent
    _, race_list = _race_list(fetcher, CARD_MENU, "official_card_racelist", race_date, venue)
    races_out: list[dict[str, Any]] = []
    runners_out: list[dict[str, Any]] = []
    for number, row in op.race_rows(race_list):
        if races is not None and number not in races:
            continue
        link = _card_link(row)
        if link is None:
            log.warning("%s %s race %d: no card page linked", race_date, venue, number)
            continue
        page = fetcher.fetch(task("official_card", link, race_date.year))
        what = f"card page {link.cname}"
        doc = op.soup(page.body)
        _check(doc, race_date, venue, what)
        _check_race(op.race_number(doc), number, what)
        parsed = official_card.parse(page)
        at = {"fetched_utc": page.fetched_utc, "snapshot_utc": snapshot_utc}
        races_out += [{**r, **at} for r in parsed["races"]]
        runners_out += [{**r, **at} for r in parsed["racecard_runners"]]
    return CardCapture(races_out, runners_out, snapshot_utc, fetcher.requests_sent - start)


def _card_link(row: Tag) -> op.Link | None:
    """The card page (出馬表, pw01dde) a card race list row links; None when it links none."""
    for a in row.find_all("a"):
        link = op.link_of(a)
        if link is not None and link.path == CARD_MENU.path and link.cname.startswith("pw01dde"):
            return link
    return None


def published_results(fetcher: Fetcher, race_date: date, venue: str) -> set[int]:
    """Race numbers whose official result is out (ticket #225): those the meeting's レース結果 race
    list links a result page for. The レース結果 menu, then the race list (2 requests); raises
    NotListed or WrongMeeting like the other race lists."""
    _, race_list = _race_list(fetcher, RESULTS_MENU, "official_results_racelist", race_date, venue)
    return op.result_races(race_list)


def raw_odds_path(
    race_date: date, venue: str, race_no: int, code: str, fetched_utc: datetime
) -> Path:
    """Where a capture keeps one odds page: raw/jra/official_odds/<race date>/<VENUE>/
    <HHMMSS>Z-<RR>-<code>.html.gz, the time being the fetch time in UTC."""
    stamp = fetched_utc.astimezone(timezone.utc)
    name = f"{stamp:%H%M%S}Z-{race_no:02d}-{code}.html.gz"
    return paths.raw_dir(SOURCE) / "official_odds" / race_date.isoformat() / venue / name


def _keep_raw(path: Path, body: bytes) -> None:
    """gzip `body` to `path`: a temp file beside it, then a rename; no temp file survives."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                gz.write(body)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def capture_meeting(
    fetcher: Fetcher,
    race_date: date,
    venue: str,
    pools: Sequence[str],
    *,
    races: Sequence[int] | None = None,
    now: Callable[[], datetime] = utc_now,
    raw_pages: str | None = None,
    links: Links | None = None,
) -> MeetingCapture:
    """The odds rows of `pools` (of ODDS_POOLS) for every race of the meeting (or `races` only),
    in race-list order: the オッズ menu, the race list, then one request per distinct odds page of
    each race. With `links` (ticket #1107: a mutable mapping the caller keeps between calls, one
    per logger run), every walk keeps each listed race's odds links in it as the race list printed
    them, and a capture of `races` all of which are kept POSTs their pages directly: one request
    per distinct page, no menu, no race list. A cached page that is not that race's (an error
    page, another race's or another meeting's) drops the race's entry with a warning naming the
    race and the cname, and the races not read yet are walked, the walk's links replacing the
    stale ones (a walk that answers for another meeting raises WrongMeeting as ever). The
    BRACKET_QUINELLA page is read by `exotic_pages`, its rows in tier 2's shape
    (#358). `raw_pages` "all" keeps each odds page body (see raw_odds_path), "none" nothing; None
    reads logger.yaml. A page that cannot be written never fails the capture: one warning is
    logged. Neither does a BRACKET_QUINELLA page that cannot be read (#800: an error page, an
    empty body, any parser error but WrongMeeting): it gives no row and a warning naming it, and
    the capture goes on. Raises NotListed, WrongMeeting, or ValueError (an unknown pool or
    raw_pages, before any request; an odds page of another pool that is an error page)."""

    def read(page: RawPage, what: str, number: int, page_pools: list[str], snapshot_utc) -> list:
        boards = [p for p in page_pools if p in _BOARD_POOLS]
        try:
            rows = _board_rows(page, what, race_date, venue, number, boards, snapshot_utc)
        except WrongMeeting:
            raise
        except Exception as exc:  # parser errors included, as tier 2's: 枠連 never stops tier 1
            log.warning("%s %s not read: %r", race_id(race_date, venue, number), what, exc)
            rows = []
        classic = [p for p in page_pools if p not in boards]
        if not classic:
            return rows
        doc = op.soup(page.body)
        _check(doc, race_date, venue, what)
        _check_race(op.race_number(doc), number, what)
        rid = race_id(race_date, venue, number)
        return rows + op.odds_rows(
            doc, rid, classic, snapshot_utc=snapshot_utc, fetched_utc=page.fetched_utc, tickets=True
        )

    def check(page: RawPage, what: str, number: int, page_pools: list[str]) -> None:
        """Raise unless `page` is race `number`'s of the meeting (a cached link's answer)."""
        boards = [p for p in page_pools if p in _BOARD_POOLS]
        if len(boards) == len(page_pools):  # a page read by exotic_pages only
            board = ep.read_board(page.body, boards[0])
            _verdict(board.meeting, race_date, venue, what)
            _check_race(board.race_no, number, what)
            return
        doc = op.soup(page.body)
        _check(doc, race_date, venue, what)
        _check_race(op.race_number(doc), number, what)

    return _capture(
        fetcher, race_date, venue, pools, ODDS_POOLS, races, now, raw_pages, read,
        links=links, check=check,
    )  # fmt: skip


def _board_rows(
    page: RawPage,
    what: str,
    race_date: date,
    venue: str,
    number: int,
    pools: Sequence[str],
    snapshot_utc: datetime,
) -> list[dict[str, Any]]:
    """The rows of `pools` off an odds page read by `exotic_pages` (one pool per page on JRADB; a
    shared page is read per pool), each board's date line and race number checked."""
    rows: list[dict[str, Any]] = []
    for pool in pools:
        board = ep.read_board(page.body, pool)
        _verdict(board.meeting, race_date, venue, what)
        _check_race(board.race_no, number, what)
        rid = race_id(race_date, venue, number)
        at = {"snapshot_utc": snapshot_utc, "fetched_utc": page.fetched_utc}
        rows += ep.board_rows(board, rid, pool, **at)
    return rows


def capture_tier2(
    fetcher: Fetcher,
    race_date: date,
    venue: str,
    pools: Sequence[str],
    *,
    races: Sequence[int],
    now: Callable[[], datetime] = utc_now,
    raw_pages: str | None = None,
    win5: Win5 | None = None,
) -> MeetingCapture:
    """capture_meeting for the tier-2 pools (TIER2_POOLS, a page each, read by `exotic_pages`
    without holding a page's tree). With `win5`, the WIN5 page too (1 request more) when the オッズ
    menu links one (a WIN5 day) and `win5.legs` is None (not read yet) or names a race captured;
    its legs are kept in `win5`, its row added when the page is for `race_date`."""

    def read(page: RawPage, what: str, number: int, page_pools: list[str], snapshot_utc) -> list:
        return _board_rows(page, what, race_date, venue, number, page_pools, snapshot_utc)

    def win5_rows(menu: BeautifulSoup, snapshot_utc: datetime) -> list[dict[str, Any]]:
        asked = {race_id(race_date, venue, n) for n in races}
        if win5 is None or (win5.legs is not None and not asked & set(win5.legs)):
            return []
        named = (op.link_of(a) for a in menu.find_all("a") if "WIN5" in op.clean(a.get_text()))
        link = next((x for x in named if x is not None and x.path == op.ODDS_PATH), None)
        if link is None:
            return []
        try:
            page = fetcher.fetch(task("official_odds", link, race_date.year))
            at = {"snapshot_utc": snapshot_utc, "fetched_utc": page.fetched_utc}
            rows = ep.win5_rows(page.body, **at)
        except (FetchError, ValueError) as exc:  # the boards stand; unread legs: tried no more
            log.warning("WIN5 page %s not read: %s", link.cname, exc)
            win5.legs = win5.legs or []
            return []
        win5.legs = [leg for row in rows for leg in row["legs"]]
        today = f"{SOURCE}:{race_date.isoformat()}:{ep.WIN5}"
        return [row for row in rows if row["race_id"] == today]  # not another day's WIN5

    return _capture(
        fetcher, race_date, venue, pools, TIER2_POOLS, races, now, raw_pages, read, win5_rows
    )


def _capture(
    fetcher: Fetcher,
    race_date: date,
    venue: str,
    pools: Sequence[str],
    known: Sequence[str],
    races: Sequence[int] | None,
    now: Callable[[], datetime],
    raw_pages: str | None,
    read: Callable[..., list[dict[str, Any]]],
    win5: Callable[[BeautifulSoup, datetime], list[dict[str, Any]]] | None = None,
    *,
    links: Links | None = None,
    check: Callable[[RawPage, str, int, list[str]], None] | None = None,
) -> MeetingCapture:
    """The オッズ menu, the race list, then each distinct odds page of `pools` (of `known`) for the
    races asked, `read(page, what, race_no, page_pools, snapshot_utc)` into rows; then `win5`.
    With `links` and `check` (#1107), cached races first, their pages checked by `check` (see
    capture_meeting); the walk then reads only the races not read off the cache."""
    wanted = list(dict.fromkeys(pools))
    unknown = [p for p in wanted if p not in known]
    if unknown or not wanted:
        raise ValueError(f"no JRA live odds for pool(s) {unknown or wanted}; known: {known}")
    if raw_pages is None:
        raw_pages = load_country_yaml("japan", "logger")["raw_pages"]
    if raw_pages not in RAW_PAGES:
        raise ValueError(f"raw_pages must be one of {RAW_PAGES}, not {raw_pages!r}")
    snapshot_utc = now()
    start = fetcher.requests_sent
    rows: list[dict[str, Any]] = []
    unwritten: list[OSError] = []

    def on_pages(offered: dict[str, op.Link]) -> dict[op.Link, list[str]]:
        on_page: dict[op.Link, list[str]] = {}
        for pool in wanted:
            if pool in offered:
                on_page.setdefault(offered[pool], []).append(pool)
        return on_page

    def fetch(link: op.Link, number: int, page_pools: list[str], cached: bool) -> list:
        page = fetcher.fetch(task("official_odds", link, race_date.year))
        what = f"odds page {link.cname}"
        if cached and check is not None:  # a cached link's answer: checked before it is kept
            check(page, what, number, page_pools)
        if raw_pages == "all":  # kept before it is read: a page a parser fails on included
            code = link.cname.split("/")[0]
            try:
                _keep_raw(raw_odds_path(race_date, venue, number, code, page.fetched_utc),
                          page.body)  # fmt: skip
            except OSError as err:
                unwritten.append(err)
        return read(page, what, number, page_pools, snapshot_utc)

    walk, cached_all = races, False
    if links is not None and check is not None and races is not None:
        asked = sorted(set(races))  # race-list order, as a walk reads them
        if asked and all((race_date, venue, n) in links for n in asked):
            done: set[int] = set()
            for number in asked:
                key = (race_date, venue, number)
                got: list[dict[str, Any]] = []
                link = None
                try:
                    for link, page_pools in on_pages(links[key]).items():
                        got += fetch(link, number, page_pools, cached=True)
                except (FetchError, CircuitOpen):
                    raise
                except Exception as exc:  # not the race's page (parser errors included): walk
                    links.pop(key, None)
                    log.warning(
                        "%s: cached odds page %s is not the race's (%r); dropped, walking the menu",
                        race_id(race_date, venue, number), link.cname if link else "?", exc,
                    )  # fmt: skip
                    break
                rows += got
                done.add(number)
            walk = [n for n in asked if n not in done]
            cached_all = not walk
    menu = None
    if not cached_all:
        menu, race_list = _race_list(fetcher, ODDS_MENU, "official_racelist", race_date, venue)
        for number, row in op.race_rows(race_list):
            offered = op.pool_links(row)
            if links is not None:  # the walk's links replace any kept before (#1107)
                links[(race_date, venue, number)] = offered
            if walk is not None and number not in walk:
                continue
            for link, page_pools in on_pages(offered).items():
                rows += fetch(link, number, page_pools, cached=False)
    if win5 is not None and menu is not None:
        rows += win5(menu, snapshot_utc)
    if unwritten:
        log.warning(
            "raw odds pages not kept: %d of this capture's pages failed to write (first: %s)",
            len(unwritten),
            unwritten[0],
        )
    return MeetingCapture(rows, snapshot_utc, fetcher.requests_sent - start)
