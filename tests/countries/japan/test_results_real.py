"""The JRA result-publication rule against the real レース結果 race lists (ticket #260).

`official_pages.result_races` says a race's result is out when its row on the レース結果 race list
links a page on RESULTS_PATH (ticket #225); until now that rule was checked on synthetic pages
only. Every test is marked `local` and uses `real_fixtures` (tests/conftest.py): without
$HORSETRACK_DATA_DIR/fixtures the file is skipped.

The pages are `fixtures/jra/results_racelist_2026-11-28_<VENUE>.html` (Kyoto, Tokyo; Sat 28 Nov
2026, a development day), fetched through the ingest fetcher with the レース結果 menu link
(`capture.RESULTS_MENU`) after racing finished, so every race has its result. Stored as the
site's cp932 bytes. Nothing real is copied into the repository; the variants below are derived
in the test from the real page and never written out.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from horsetrack.countries.japan.jra import official_pages as op
from horsetrack.countries.japan.jra.capture import RESULTS_MENU

pytestmark = pytest.mark.local

DAY = date(2026, 11, 28)
VENUES = ("KYO", "TOK")
ALL_RACES = set(range(1, 13))


def read(real_fixtures: Path, venue: str) -> bytes:
    return (real_fixtures / "jra" / f"results_racelist_{DAY.isoformat()}_{venue}.html").read_bytes()


def drop_result_links(doc: BeautifulSoup, races: set[int] | None) -> BeautifulSoup:
    """`doc` with the RESULTS_PATH links of the rows of `races` made inert (None: every race row;
    the anchors stay, as the race-number image sits inside one); links outside race rows (the
    site's navigation) stay."""
    rows = [row for n, row in op.race_rows(doc) if races is None or n in races]
    for row in rows:
        for a in row.find_all("a"):
            link = op.link_of(a)
            if link is not None and link.path == op.RESULTS_PATH:
                for attr in ("onclick", "href"):
                    a.attrs.pop(attr, None)
    return doc


@pytest.fixture(params=VENUES)
def venue(request) -> str:
    return request.param


@pytest.fixture
def body(real_fixtures, venue) -> bytes:
    return read(real_fixtures, venue)


def test_results_menu_link_is_the_results_path():
    assert RESULTS_MENU.path == op.RESULTS_PATH


def test_real_results_list_is_read_as_its_meeting(body, venue):
    assert op.page_meeting(op.soup(body)) == (DAY, venue)


def test_real_results_list_has_the_twelve_race_rows(body):
    rows = op.race_rows(op.soup(body))
    assert [n for n, _ in rows] == sorted(ALL_RACES)


def test_real_results_list_shows_every_result_out(body):
    assert op.result_races(op.soup(body)) == ALL_RACES


def test_real_results_list_rows_each_link_a_result_page(body):
    for n, row in op.race_rows(op.soup(body)):
        paths = [link.path for a in row.find_all("a") if (link := op.link_of(a)) is not None]
        assert op.RESULTS_PATH in paths, n


@pytest.mark.parametrize(
    "unpublished",
    [{1}, {12}, {5, 6}, {2, 3, 4, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}],
    ids=["first", "last", "pair", "four", "all-but-last"],
)
def test_real_results_list_without_some_result_links_counts_only_the_rest(body, unpublished):
    doc = drop_result_links(op.soup(body), unpublished)
    assert op.result_races(doc) == ALL_RACES - unpublished
    assert [n for n, _ in op.race_rows(doc)] == sorted(ALL_RACES), "rows stay, links go"


def test_real_results_list_without_any_result_link_in_its_rows_counts_nothing(body):
    doc = drop_result_links(op.soup(body), None)
    assert op.result_races(doc) == set()
    outside = [
        link
        for a in doc.find_all("a")
        if (link := op.link_of(a)) is not None and link.path == op.RESULTS_PATH
    ]
    assert outside, "the page still links RESULTS_PATH outside its race rows (navigation)"
