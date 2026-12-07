"""JRA going measurements as of publication (ticket #136): turf cushion value (クッション値) and
soil moisture (含水率) at the goal (ゴール前) and the fourth corner (4コーナー), by surface.

Contract pinned here (the coder follows it):
- `horsetrack.countries.japan.jra.going` is pure (no network).
- `parse_going_page(body: bytes, *, fetched_utc: datetime) -> pd.DataFrame`: one row per surface
  the page prints, columns (at least) COLUMNS below. The page is cp932 bytes. `venue` is the
  jra.yaml code of the meeting on the date line (2026年11月28日（土曜） 5回東京7日 -> "TOK"),
  `race_date` that line's date, `surface` "turf" / "dirt", `going` the netkeiba-parser codes
  (良 GOOD, 稍重 GOOD TO YIELDING, 重 SOFT, 不良 HEAVY). `cushion` and the moistures are floats
  (percent for moisture); anything not printed or printed as － is NaN, never 0; dirt has no
  cushion. Digits may be full-width. Moisture columns are read by their header, not position.
  `published_utc` is the page's 発表 clock (M月D日 H時MM分, Tokyo, year of the race date) in UTC;
  `available_utc` = `published_utc`; `fetched_utc` is the caller's. All *_utc columns are
  tz-aware UTC. A naive `fetched_utc` raises ValueError.
- `as_of(frame, decision_utc) -> pd.DataFrame`: for each (venue, race_date, surface), the row
  with the latest available_utc <= decision_utc; keys with none are absent (an empty frame when
  nothing is published yet). Independent of row order; one row per key even when a publication
  was fetched twice. A naive `decision_utc` raises ValueError.

Pages are synthetic: three files under tests/fixtures/synthetic/ (stored UTF-8, encoded cp932
here as the site sends them) and `going_page` below, which builds the same structure from
values. Expected values are written out here, never computed by the code under test.
"""

from __future__ import annotations

import importlib
import json
import math
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from bs4 import BeautifulSoup

from horsetrack.core import paths
from horsetrack.core.config import load_source
from horsetrack.core.ingest.fetcher import FetchError
from horsetrack.core.ingest.types import FetchTask, RawPage
from horsetrack.core.store import tables
from horsetrack.countries.japan.jra import going
from horsetrack.countries.japan.jra import track_condition as tc

UTC = timezone.utc
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic"
COLUMNS = (
    "venue",
    "race_date",
    "surface",
    "going",
    "cushion",
    "moisture_goal",
    "moisture_4c",
    "published_utc",
    "available_utc",
    "fetched_utc",
)
UTC_COLUMNS = ("published_utc", "available_utc", "fetched_utc")
NAN = float("nan")
GOING_LABEL = {"GOOD": "良", "GOOD TO YIELDING": "稍重", "SOFT": "重", "HEAVY": "不良"}
_WEEKDAY = "月火水木金土日"

SAT = date(2026, 11, 28)
DAY_BEFORE_UTC = datetime(2026, 11, 27, 6, 0, tzinfo=UTC)  # 11月27日 15時00分 in Tokyo
RACE_DAY_UTC = datetime(2026, 11, 28, 0, 30, tzinfo=UTC)  # 11月28日 9時30分 in Tokyo
FETCH_DAY_BEFORE = datetime(2026, 11, 27, 7, 12, 5, tzinfo=UTC)
FETCH_RACE_DAY = datetime(2026, 11, 28, 1, 0, 41, tzinfo=UTC)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_text(encoding="utf-8").encode("cp932")


def _day(d: date) -> str:
    return f"{d.month}月{d.day}日（{_WEEKDAY[d.weekday()]}曜）"


def going_page(
    *,
    race_date: date,
    meeting: str,
    published_jst: datetime,
    turf: tuple[str, float | None, float | None, float | None] | None,
    dirt: tuple[str, float | None, float | None] | None,
    corner_first: bool = False,
    cushion_block: bool = True,
) -> bytes:
    """A going page like the fixtures. turf = (going code, cushion, goal %, 4c %), dirt = (going
    code, goal %, 4c %); None for a surface leaves its rows out, None for a value prints －.
    `cushion_block=False` leaves the cushion section out altogether."""

    def cell(v: float | None, suffix: str = "") -> str:
        return "－" if v is None else f"{v:.1f}{suffix}"

    surfaces = []
    if turf is not None:
        surfaces.append(("芝", turf[0], turf[2], turf[3]))
    if dirt is not None:
        surfaces.append(("ダート", dirt[0], dirt[1], dirt[2]))
    going_rows = "".join(f"<tr><th>{s}</th><td>{GOING_LABEL[g]}</td></tr>" for s, g, *_ in surfaces)
    heads = ("4コーナー", "ゴール前") if corner_first else ("ゴール前", "4コーナー")
    moist_rows = ""
    for s, _, goal, corner in surfaces:
        a, b = (corner, goal) if corner_first else (goal, corner)
        moist_rows += f"<tr><th>{s}</th><td>{cell(a, '%')}</td><td>{cell(b, '%')}</td></tr>"
    cushion = ""
    if cushion_block and turf is not None:
        cushion = (
            '<div class="cushion"><h3>クッション値（芝）</h3>'
            f'<p class="value">{cell(turf[1])}</p>'
            '<p class="note">目安：12以上 硬め／10～12 やや硬め／8～10 標準</p></div>'
        )
    p = published_jst
    body = (
        '<div id="baba">'
        f'<h2 class="date_line">{race_date.year}年{_day(race_date)} {meeting}</h2>'
        f'<p class="publish">{_day(p.date())}{p.hour}時{p.minute:02d}分 発表</p>'
        f'<table class="going">{going_rows}</table>'
        f"{cushion}"
        '<table class="moisture"><caption>含水率</caption>'
        f"<tr><th></th><th>{heads[0]}</th><th>{heads[1]}</th></tr>{moist_rows}</table>"
        "</div>"
    )
    head = '<head><meta charset="Shift_JIS"><title>馬場情報</title></head>'
    html = f'<!-- synthetic: JRA going page -->\n<!doctype html><html lang="ja">{head}<body>{body}'
    return (html + "</body></html>").encode("cp932")


def _num(v) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
        return None
    return round(float(v), 3)


def rows(frame: pd.DataFrame) -> list[dict]:
    """The frame's rows, values normalised for comparison (NaN -> None), sorted by key."""
    out = []
    for r in frame.to_dict("records"):
        out.append(
            {
                "venue": r["venue"],
                "race_date": pd.Timestamp(r["race_date"]).date(),
                "surface": r["surface"],
                "going": None if pd.isna(r["going"]) else r["going"],
                "cushion": _num(r["cushion"]),
                "moisture_goal": _num(r["moisture_goal"]),
                "moisture_4c": _num(r["moisture_4c"]),
                "published_utc": pd.Timestamp(r["published_utc"]).to_pydatetime(),
                "available_utc": pd.Timestamp(r["available_utc"]).to_pydatetime(),
            }
        )
    return sorted(out, key=lambda r: (r["venue"], r["race_date"], r["surface"], r["available_utc"]))


def expect(venue, race_date, surface, going_code, cushion, goal, corner, published) -> dict:
    return {
        "venue": venue,
        "race_date": race_date,
        "surface": surface,
        "going": going_code,
        "cushion": cushion,
        "moisture_goal": goal,
        "moisture_4c": corner,
        "published_utc": published,
        "available_utc": published,
    }


def assert_utc_columns(frame: pd.DataFrame) -> None:
    for col in UTC_COLUMNS:
        assert isinstance(frame[col].dtype, pd.DatetimeTZDtype), col
        assert str(frame[col].dt.tz) == "UTC", col


# ---------------------------------------------------------------- the parser


FIXTURE_CASES = {
    "day_before": (
        "jra_going_day_before.html",
        FETCH_DAY_BEFORE,
        [
            expect("TOK", SAT, "dirt", "GOOD TO YIELDING", None, 5.1, 4.9, DAY_BEFORE_UTC),
            expect("TOK", SAT, "turf", "GOOD", 9.4, 12.3, 11.8, DAY_BEFORE_UTC),
        ],
    ),
    "race_day_update": (
        "jra_going_race_day_update.html",
        FETCH_RACE_DAY,
        [
            expect("TOK", SAT, "dirt", "SOFT", None, 7.9, 8.3, RACE_DAY_UTC),
            expect("TOK", SAT, "turf", "GOOD TO YIELDING", 8.7, 14.6, 15.2, RACE_DAY_UTC),
        ],
    ),
    "no_cushion": (
        "jra_going_no_cushion.html",
        utc(2021, 8, 13, 9, 0, 0),
        [
            # 8月13日 16時15分 in Tokyo; the cushion and the turf 4-corner moisture print －
            expect(
                "SAP", date(2021, 8, 14), "dirt", "GOOD", None, 3.2, 2.8, utc(2021, 8, 13, 7, 15)
            ),
            expect(
                "SAP", date(2021, 8, 14), "turf", "GOOD", None, 13.0, None, utc(2021, 8, 13, 7, 15)
            ),
        ],
    ),
}


@pytest.mark.parametrize("case", list(FIXTURE_CASES))
def test_parser_reads_synthetic_going_pages(case):
    name, fetched, expected = FIXTURE_CASES[case]
    frame = going.parse_going_page(fixture(name), fetched_utc=fetched)

    assert set(COLUMNS) <= set(frame.columns)
    assert rows(frame) == expected
    assert_utc_columns(frame)
    # available_utc is the page's publication time, not the fetch time
    assert (frame["available_utc"] == frame["published_utc"]).all()
    assert (frame["fetched_utc"] == pd.Timestamp(fetched)).all()


# Built pages over venues, years, clocks either side of midnight UTC, all four goings, column
# order and a cushion section left out: (page kwargs, expected rows).
NAK, HSN, KOK = ("NAK", date(2024, 3, 31)), ("HSN", date(2025, 12, 27)), ("KOK", date(2026, 2, 1))
BUILT_CASES = [
    (
        dict(
            race_date=date(2026, 11, 28),
            meeting="5回京都7日",
            published_jst=datetime(2026, 11, 28, 8, 0),  # 23:00 UTC the day before
            turf=("GOOD", 10.6, 9.8, 10.4),
            dirt=("GOOD", 3.5, 3.9),
        ),
        [
            expect("KYO", SAT, "dirt", "GOOD", None, 3.5, 3.9, utc(2026, 11, 27, 23, 0)),
            expect("KYO", SAT, "turf", "GOOD", 10.6, 9.8, 10.4, utc(2026, 11, 27, 23, 0)),
        ],
    ),
    (
        dict(
            race_date=date(2024, 3, 31),
            meeting="3回中山4日",
            published_jst=datetime(2024, 3, 30, 18, 45),
            turf=("HEAVY", 7.1, 18.2, 17.5),
            dirt=("HEAVY", 16.0, 15.4),
            corner_first=True,
        ),
        [
            expect(*NAK, "dirt", "HEAVY", None, 16.0, 15.4, utc(2024, 3, 30, 9, 45)),
            expect(*NAK, "turf", "HEAVY", 7.1, 18.2, 17.5, utc(2024, 3, 30, 9, 45)),
        ],
    ),
    (
        dict(
            race_date=date(2025, 12, 27),
            meeting="5回阪神7日",
            published_jst=datetime(2025, 12, 27, 9, 5),
            turf=("SOFT", None, 15.0, 14.1),
            dirt=("SOFT", 11.2, 10.7),
            cushion_block=False,
        ),
        [
            expect(*HSN, "dirt", "SOFT", None, 11.2, 10.7, utc(2025, 12, 27, 0, 5)),
            expect(*HSN, "turf", "SOFT", None, 15.0, 14.1, utc(2025, 12, 27, 0, 5)),
        ],
    ),
    (
        dict(
            race_date=date(2026, 2, 1),
            meeting="1回小倉4日",
            published_jst=datetime(2026, 1, 31, 16, 40),
            turf=("GOOD TO YIELDING", 12.4, 8.0, 8.6),
            dirt=("GOOD", None, 2.2),
        ),
        [
            expect(*KOK, "dirt", "GOOD", None, None, 2.2, utc(2026, 1, 31, 7, 40)),
            expect(*KOK, "turf", "GOOD TO YIELDING", 12.4, 8.0, 8.6, utc(2026, 1, 31, 7, 40)),
        ],
    ),
]


@pytest.mark.parametrize(
    "kwargs, expected", BUILT_CASES, ids=[kw["meeting"] for kw, _ in BUILT_CASES]
)
def test_parser_over_varied_pages(kwargs, expected):
    fetched = utc(2026, 11, 30, 12, 0)  # a backfill long after publication
    frame = going.parse_going_page(going_page(**kwargs), fetched_utc=fetched)

    assert rows(frame) == expected
    assert_utc_columns(frame)
    assert (frame["fetched_utc"] == pd.Timestamp(fetched)).all()


def test_missing_values_are_null_never_zero():
    frame = going.parse_going_page(
        fixture("jra_going_no_cushion.html"), fetched_utc=utc(2021, 8, 13, 9)
    )
    turf = frame[frame["surface"] == "turf"].iloc[0]
    dirt = frame[frame["surface"] == "dirt"].iloc[0]
    assert pd.isna(turf["cushion"]) and pd.isna(dirt["cushion"])
    assert pd.isna(turf["moisture_4c"])
    assert not (frame[["cushion", "moisture_goal", "moisture_4c"]] == 0).any().any()


def test_page_printing_one_surface_gives_one_row():
    body = going_page(
        race_date=SAT,
        meeting="5回東京7日",
        published_jst=datetime(2026, 11, 28, 11, 0),
        turf=("GOOD TO YIELDING", 8.2, 15.5, 15.9),
        dirt=None,
    )
    frame = going.parse_going_page(body, fetched_utc=utc(2026, 11, 28, 2, 5))
    assert rows(frame) == [
        expect("TOK", SAT, "turf", "GOOD TO YIELDING", 8.2, 15.5, 15.9, utc(2026, 11, 28, 2, 0))
    ]


def test_parser_rejects_naive_fetched_time():
    with pytest.raises(ValueError):
        going.parse_going_page(
            fixture("jra_going_day_before.html"), fetched_utc=datetime(2026, 11, 27, 7)
        )


# ---------------------------------------------------------------- as of publication


def history() -> pd.DataFrame:
    """Tokyo's day-before page and its race-day republication, plus Kyoto's race-day page
    (published 11月28日 8時00分 = 23:00 UTC on the 27th), stored as separate rows."""
    kyoto = going_page(**BUILT_CASES[0][0])
    return pd.concat(
        [
            going.parse_going_page(
                fixture("jra_going_day_before.html"), fetched_utc=FETCH_DAY_BEFORE
            ),
            going.parse_going_page(
                fixture("jra_going_race_day_update.html"), fetched_utc=FETCH_RACE_DAY
            ),
            going.parse_going_page(kyoto, fetched_utc=utc(2026, 11, 27, 23, 20)),
        ],
        ignore_index=True,
    )


def test_race_day_update_is_kept_beside_the_day_before_rows():
    frame = history()
    tok_turf = frame[(frame["venue"] == "TOK") & (frame["surface"] == "turf")]
    assert sorted(zip(tok_turf["available_utc"], tok_turf["cushion"], strict=True)) == [
        (pd.Timestamp(DAY_BEFORE_UTC), 9.4),
        (pd.Timestamp(RACE_DAY_UTC), 8.7),
    ]


TOK_FIRST = {
    "turf": ("GOOD", 9.4, 12.3, 11.8, DAY_BEFORE_UTC),
    "dirt": ("GOOD TO YIELDING", None, 5.1, 4.9, DAY_BEFORE_UTC),
}
TOK_SECOND = {
    "turf": ("GOOD TO YIELDING", 8.7, 14.6, 15.2, RACE_DAY_UTC),
    "dirt": ("SOFT", None, 7.9, 8.3, RACE_DAY_UTC),
}
KYO = {
    "turf": ("GOOD", 10.6, 9.8, 10.4, utc(2026, 11, 27, 23, 0)),
    "dirt": ("GOOD", None, 3.5, 3.9, utc(2026, 11, 27, 23, 0)),
}

# decision time -> what each venue shows then (None: nothing published yet)
AS_OF_CASES = [
    (utc(2026, 11, 26, 12, 0), None, None),
    (utc(2026, 11, 27, 5, 59, 59), None, None),  # a second before the first publication
    (DAY_BEFORE_UTC, TOK_FIRST, None),  # published at exactly t: usable
    (utc(2026, 11, 27, 22, 59, 59), TOK_FIRST, None),
    (utc(2026, 11, 27, 23, 0), TOK_FIRST, KYO),
    (utc(2026, 11, 28, 0, 29, 59), TOK_FIRST, KYO),  # between the two Tokyo publications
    (RACE_DAY_UTC, TOK_SECOND, KYO),
    (utc(2026, 11, 28, 6, 40), TOK_SECOND, KYO),  # after both
]


def _expected(venue: str, shown: dict | None) -> list[dict]:
    if shown is None:
        return []
    return [
        expect(venue, SAT, surface, g, cushion, goal, corner, published)
        for surface, (g, cushion, goal, corner, published) in sorted(shown.items())
    ]


@pytest.mark.parametrize(
    "decision, tok, kyo", AS_OF_CASES, ids=[d.strftime("%m%dT%H%M%S") for d, *_ in AS_OF_CASES]
)
def test_as_of_uses_only_values_published_by_decision_time(decision, tok, kyo):
    frame = history()
    shuffled = frame.sample(frac=1, random_state=136)
    for source in (frame, frame.iloc[::-1], shuffled):
        result = going.as_of(source, decision)
        assert set(COLUMNS) <= set(result.columns)
        assert rows(result) == _expected("KYO", kyo) + _expected("TOK", tok)
        published = pd.to_datetime(result["available_utc"], utc=True)
        assert (published <= pd.Timestamp(decision)).all(), "leak: a value from after t"


def test_as_of_takes_each_surface_from_its_own_latest_publication():
    turf_only = going_page(
        race_date=SAT,
        meeting="5回東京7日",
        published_jst=datetime(2026, 11, 28, 11, 0),  # 02:00 UTC, after the 9時30分 page
        turf=("GOOD TO YIELDING", 8.2, 15.5, 15.9),
        dirt=None,
    )
    frame = pd.concat(
        [history(), going.parse_going_page(turf_only, fetched_utc=utc(2026, 11, 28, 2, 5))],
        ignore_index=True,
    )
    result = going.as_of(frame, utc(2026, 11, 28, 3, 0))
    tok = [r for r in rows(result) if r["venue"] == "TOK"]
    assert tok == [
        expect("TOK", SAT, "dirt", "SOFT", None, 7.9, 8.3, RACE_DAY_UTC),
        expect("TOK", SAT, "turf", "GOOD TO YIELDING", 8.2, 15.5, 15.9, utc(2026, 11, 28, 2, 0)),
    ]


def test_as_of_gives_one_row_per_key_when_a_page_was_fetched_twice():
    body = fixture("jra_going_race_day_update.html")
    frame = pd.concat(
        [
            history(),
            going.parse_going_page(body, fetched_utc=utc(2026, 11, 28, 1, 30)),
        ],
        ignore_index=True,
    )
    result = going.as_of(frame, utc(2026, 11, 28, 2, 0))
    assert rows(result) == _expected("KYO", KYO) + _expected("TOK", TOK_SECOND)


def test_as_of_rejects_naive_decision_time():
    with pytest.raises(ValueError):
        going.as_of(history(), datetime(2026, 11, 28, 2, 0))


# ================================================================ #228: the real layout, the
# live fragments, the archive backfill into `track_condition`
#
# Contract pinned below (the coder follows it).
#
# `jra.going` (live venue tab, the real layout of tests/fixtures/synthetic/jra_going_live_tab.html):
# - the going label's clock `（M月D日（X曜）正午現在）` is 12:00 Tokyo; `H時現在` and `H時MM分現在`
#   as before. The year is the race date's, or the year before when that falls after the race
#   date; a publication more than ~14 days before the race date (13 days passes, 20 fails, the
#   year-before fallback included) raises ValueError.
# - a value cell that is not empty, not a dash (－, -, ―) and not a number raises ValueError
#   (it no longer becomes NaN silently); a dash or an empty cell is NaN.
#
# New module `horsetrack.countries.japan.jra.going_measurements`; every frame it returns or
# stores has exactly `track_condition.COLUMNS` (jurisdiction "jra"), *_utc tz-aware UTC,
# published_utc == available_utc, missing values null (NaN/None), never 0; dirt has no cushion.
# - Availability (owner, #228, 2026-11-26): a measurement with a clock counts from clock + 30 min
#   (Tokyo, stored UTC); EACH measurement counts from its own clock (cushion and moisture
#   separately). Clock-less 2018-2024 week columns: 10:00 Tokyo on a race day, 18:00 Tokyo on the
#   Friday. Archive rows carry going = None.
# - race_date: a race day's measurement belongs to that day; a pre-race-day measurement (an
#   archive row without 第N日, a week block's Friday column, a live unit on 金曜) to the next race
#   day (the next row / column, the next day for a live Friday unit).
# - Per (venue, race_date, surface) the rows are cumulative: `track_condition.as_of(frame, t)`
#   gives, for each value, the latest one published by t for that key (an earlier measurement's
#   value until a newer one of the same quantity is published), and nothing published after t.
#   Values never carry from one race_date key to another.
# - `parse_live_fragments(cushion: bytes, moist: bytes, *, fetched_utc)`: the cp932 fragments
#   /keiba/baba/_data_cushion.html and _data_moist.html; venue from each section's title, year
#   from `fetched_utc` in Tokyo (a 12月 unit fetched in 1月 is the year before); ingested_utc =
#   fetched_utc; naive fetched_utc -> ValueError.
# - `parse_archive_text(text: str, *, fetched_utc)`: pypdf's text of one archive PDF, either
#   layout (tests/fixtures/synthetic/jra_going_archive_*.txt); venue and year from the title;
#   rail on turf rows where printed (2025 rows layout), else None; a non-numeric value token
#   raises ValueError. `parse_archive_pdf(body: bytes, *, fetched_utc)` is the same on the PDF's
#   bytes (pypdf: the coder adds the dependency).
# - `archive_pdf_urls(body: bytes) -> list[str]`: an archive year page's PDF links, absolute
#   (host from jra.yaml), in page order, nothing that is not a PDF.
# - `backfill(*, fetcher, today: date, pdf_text=<pypdf>) -> report`: `fetcher.fetch(FetchTask)
#   -> RawPage` (core.ingest's Fetcher, a stub here). Archive year pages for 2018 (the first year
#   published; 2017.html answers 403 on the real site) up to today's year, the current one at
#   /keiba/baba/archive/ (or its YYYY.html), never another year; the current-year page task is
#   mutable, PDF tasks are not. Every PDF listed is fetched and parsed, and its rows merged into
#   the store's track_condition table (`tables.table_path("jra", "track_condition")`), keeping
#   the rows already there; a rerun adds no duplicate. A PDF that fails to fetch (FetchError) or
#   to parse (ValueError) is listed in `report.failed` (its URL) and the run goes on.
#   `report.first_published` is the earliest measurement day found (Tokyo date of the earliest
#   published_utc), also written as ISO `first_published` to
#   `paths.reports_dir() / "jra-going-backfill.json"`.
# - `fetch_live(*, fetcher) -> report`: the venue tabs (/keiba/baba/, then the tabs it links) and
#   both fragments, mutable tasks; rows merged into the same table: going label and rail from
#   the tabs (published at the tab's 現在 clock), values from the fragments.
# - CLI: `horsetrack japan going-backfill` and `horsetrack japan going-live` on the japan group.

HOST = "https://www.jra.go.jp"
TC_VALUES = ("cushion", "moisture_goal", "moisture_4c")


def gm():
    """The module #228 creates (imported per test, so the #136 tests above still run without it)."""
    return importlib.import_module("horsetrack.countries.japan.jra.going_measurements")


def text_fixture(name: str) -> str:
    """A synthetic archive text without its '# ' comment lines (pypdf's text has none)."""
    lines = (FIXTURES / name).read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.startswith("# ")) + "\n"


def state(frame: pd.DataFrame, venue: str, race_date: date, surface: str, t: datetime):
    """What `track_condition.as_of` shows for one key at t: None when absent, else the values
    (NaN -> None), the going code and the rail letter."""
    shown = tc.as_of(frame, t)
    hit = shown[
        (shown["venue"] == venue)
        & (pd.to_datetime(shown["race_date"]).dt.date == race_date)
        & (shown["surface"] == surface)
    ]
    if hit.empty:
        return None
    assert len(hit) == 1
    r = hit.iloc[0]
    return {
        "cushion": _num(r["cushion"]),
        "goal": _num(r["moisture_goal"]),
        "corner": _num(r["moisture_4c"]),
        "going": None if pd.isna(r["going"]) else r["going"],
        "rail": None if pd.isna(r["rail"]) else r["rail"],
    }


def values(shown: dict | None) -> tuple | None:
    return None if shown is None else (shown["cushion"], shown["goal"], shown["corner"])


def assert_table_rows(frame: pd.DataFrame) -> None:
    """The table's columns and the rules every stored row keeps."""
    assert list(frame.columns) == list(tc.COLUMNS)
    assert len(frame) > 0
    assert (frame["jurisdiction"] == "jra").all()
    for col in ("published_utc", "available_utc", "ingested_utc"):
        assert isinstance(frame[col].dtype, pd.DatetimeTZDtype), col
        assert str(frame[col].dt.tz) == "UTC", col
    assert frame["published_utc"].notna().all() and frame["available_utc"].notna().all()
    assert (frame["available_utc"] == frame["published_utc"]).all()
    assert not (frame[list(TC_VALUES)] == 0).any().any(), "a missing value stored as 0"
    assert frame.loc[frame["surface"] == "dirt", "cushion"].isna().all()
    assert frame.loc[frame["surface"] == "dirt", "rail"].isna().all()


# ---------------------------------------------------------------- live tab, the real layout

LIVE_TAB = "jra_going_live_tab.html"
TOK_SUN = date(2026, 11, 29)


def live_tab(**subs: str) -> bytes:
    """The real-layout synthetic tab with exact text substitutions, as cp932 bytes."""
    html = (FIXTURES / LIVE_TAB).read_text(encoding="utf-8")
    for old, new in subs.items():
        assert old in html, old
        html = html.replace(old, new)
    return html.encode("cp932")


CLOCK = "（11月27日（金曜）正午現在）"
DATE_LINE = '第5回東京競馬第8日<span class="date">（2026年11月29日（日曜））</span>'


def test_live_tab_in_the_real_layout_parses():
    frame = going.parse_going_page(fixture(LIVE_TAB), fetched_utc=utc(2026, 11, 29, 1, 30))
    published = utc(2026, 11, 27, 3, 0)  # 正午 = 12:00 Tokyo
    assert rows(frame) == [
        expect("TOK", TOK_SUN, "dirt", "GOOD", None, None, None, published),
        expect("TOK", TOK_SUN, "turf", "GOOD TO YIELDING", None, None, None, published),
    ]
    by_surface = dict(zip(frame["surface"], frame["rail_setting"], strict=True))
    assert by_surface == {"turf": "C", "dirt": None}


@pytest.mark.parametrize(
    "clock, published",
    [
        ("（11月28日（土曜）10時現在）", utc(2026, 11, 28, 1, 0)),
        ("（11月29日（日曜）9時30分現在）", utc(2026, 11, 29, 0, 30)),
        ("（11月28日（土曜）正午現在）", utc(2026, 11, 28, 3, 0)),
        ("（11月16日（月曜）正午現在）", utc(2026, 11, 16, 3, 0)),  # 13 days before: allowed
    ],
)
def test_live_tab_clock_forms(clock, published):
    frame = going.parse_going_page(live_tab(**{CLOCK: clock}), fetched_utc=utc(2026, 11, 29, 2))
    assert set(frame["published_utc"]) == {pd.Timestamp(published)}
    assert set(frame["available_utc"]) == {pd.Timestamp(published)}


def test_year_before_fallback_still_reads_a_late_december_clock():
    body = live_tab(
        **{
            DATE_LINE: '第1回中山競馬第1日<span class="date">（2027年1月3日（日曜））</span>',
            CLOCK: "（12月30日（水曜）正午現在）",
        }
    )
    frame = going.parse_going_page(body, fetched_utc=utc(2027, 1, 3, 1))
    assert set(frame["venue"]) == {"NAK"}
    assert set(frame["published_utc"]) == {pd.Timestamp(utc(2026, 12, 30, 3, 0))}


@pytest.mark.parametrize(
    "clock",
    [
        # H時 forms the parser reads today, so the refusal is the bound, not an unread clock
        "（12月5日（土曜）10時現在）",  # after the race date: the year before, 359 days early
        "（11月9日（月曜）10時現在）",  # same year, 20 days early
        "（1月20日（火曜）10時現在）",  # the year before's fallback again, far from the race
    ],
)
def test_a_publication_far_before_the_race_date_is_refused(clock):
    with pytest.raises(ValueError):
        going.parse_going_page(live_tab(**{CLOCK: clock}), fetched_utc=utc(2026, 11, 29, 2))


@pytest.mark.parametrize("printed", ["計測中", "abc", "9.4.1"])
@pytest.mark.parametrize("cell", ['<p class="value">9.4</p>', "<td>12.3%</td>"])
def test_an_unrecognised_printed_value_is_an_error_not_nan(cell, printed):
    html = (FIXTURES / "jra_going_day_before.html").read_text(encoding="utf-8")
    assert cell in html
    bad = cell.replace("9.4", printed).replace("12.3", printed)
    with pytest.raises(ValueError):
        going.parse_going_page(
            html.replace(cell, bad).encode("cp932"), fetched_utc=FETCH_DAY_BEFORE
        )


@pytest.mark.parametrize("printed", ["－", "-", "―", ""])
def test_a_dash_or_empty_cell_is_null(printed):
    html = (FIXTURES / "jra_going_day_before.html").read_text(encoding="utf-8")
    html = html.replace('<p class="value">9.4</p>', f'<p class="value">{printed}</p>')
    html = html.replace("<td>12.3%</td>", f"<td>{printed}</td>")
    frame = going.parse_going_page(html.encode("cp932"), fetched_utc=FETCH_DAY_BEFORE)
    turf = frame[frame["surface"] == "turf"].iloc[0]
    assert pd.isna(turf["cushion"]) and pd.isna(turf["moisture_goal"])
    assert turf["moisture_4c"] == pytest.approx(11.8)


# ---------------------------------------------------------------- live fragments

FRAGMENT_FETCH = utc(2026, 11, 29, 3, 0)
SAT28, SUN29 = date(2026, 11, 28), date(2026, 11, 29)


def fragments() -> pd.DataFrame:
    return gm().parse_live_fragments(
        fixture("jra_going_data_cushion.html"),
        fixture("jra_going_data_moist.html"),
        fetched_utc=FRAGMENT_FETCH,
    )


# (venue, race_date, surface, t) -> (cushion, goal %, 4-corner %) shown at t, None: absent.
# Clocks are Tokyo; each measurement counts from its own clock + 30 min.
FRAGMENT_CASES = [
    # Tokyo's Friday unit (10時00分 both) belongs to Saturday's race date
    ("TOK", SAT28, "turf", utc(2026, 11, 27, 1, 29, 59), None),
    ("TOK", SAT28, "turf", utc(2026, 11, 27, 1, 30), (9.2, 14.2, 14.0)),
    # Saturday's moisture (5時30分) is out at 21:00 UTC, its cushion (7時30分) only at 23:00:
    # Friday's cushion is still the one shown in between
    ("TOK", SAT28, "turf", utc(2026, 11, 27, 21, 0), (9.2, 13.0, 13.4)),
    ("TOK", SAT28, "turf", utc(2026, 11, 27, 23, 0), (9.5, 13.0, 13.4)),
    ("TOK", SAT28, "dirt", utc(2026, 11, 27, 21, 0), (None, 6.1, 6.6)),
    # Sunday's key starts empty: Saturday's values do not carry over
    ("TOK", SUN29, "turf", utc(2026, 11, 28, 21, 29, 59), None),
    ("TOK", SUN29, "turf", utc(2026, 11, 28, 21, 30), (None, 12.1, 12.6)),
    ("TOK", SUN29, "turf", utc(2026, 11, 28, 22, 30), (9.8, 12.1, 12.6)),
    ("KYO", SAT28, "turf", utc(2026, 11, 27, 1, 0), (11.0, 10.5, 11.2)),
    ("KYO", SUN29, "dirt", utc(2026, 11, 28, 21, 0), (None, None, 3.9)),  # － is null
    ("KYO", SUN29, "turf", utc(2026, 11, 28, 22, 0), (10.6, 9.8, 10.4)),
]


@pytest.mark.parametrize(
    "venue, race_date, surface, t, expected",
    FRAGMENT_CASES,
    ids=[f"{v}-{d:%m%d}-{s}-{t:%d%H%M%S}" for v, d, s, t, _ in FRAGMENT_CASES],
)
def test_live_fragments_as_of_each_measurement_clock(venue, race_date, surface, t, expected):
    frame = fragments()
    assert values(state(frame, venue, race_date, surface, t)) == expected


def test_live_fragment_rows_keep_the_table_rules():
    frame = fragments()
    assert_table_rows(frame)
    assert frame["going"].isna().all()
    assert set(frame["venue"]) == {"TOK", "KYO"}
    assert set(pd.to_datetime(frame["race_date"]).dt.date) == {SAT28, SUN29}
    assert (frame["ingested_utc"] == pd.Timestamp(FRAGMENT_FETCH)).all()


def test_a_december_unit_fetched_in_january_is_the_year_before():
    cushion = (
        '<!-- synthetic --><div id="cushion_data_list"><div id="rcA" title="中山">'
        '<div class="unit"><div class="time">12月28日（月曜）7時00分</div>'
        '<div class="cushion">9.0</div></div></div></div>'
    ).encode("cp932")
    moist = (
        '<!-- synthetic --><div id="moist_data_list"><div id="rcA" title="中山">'
        '<div class="unit"><div class="time">12月28日（月曜）6時00分</div>'
        '<div class="turf"><span class="mg">11.0</span><span class="m4c">11.5</span></div>'
        '<div class="dirt"><span class="mg">3.0</span><span class="m4c">3.5</span></div>'
        "</div></div></div>"
    ).encode("cp932")
    frame = gm().parse_live_fragments(cushion, moist, fetched_utc=utc(2027, 1, 3, 2, 0))
    assert values(state(frame, "NAK", date(2026, 12, 28), "turf", utc(2026, 12, 27, 22, 30))) == (
        9.0,
        11.0,
        11.5,
    )
    assert state(frame, "NAK", date(2026, 12, 28), "turf", utc(2026, 12, 27, 21, 29)) is None


def test_live_fragments_reject_a_naive_fetch_time():
    with pytest.raises(ValueError):
        gm().parse_live_fragments(
            fixture("jra_going_data_cushion.html"),
            fixture("jra_going_data_moist.html"),
            fetched_utc=datetime(2026, 11, 29, 3),
        )


# ---------------------------------------------------------------- archive PDFs (pypdf text)

ARCHIVE_FETCH = utc(2026, 5, 10, 3, 0)
K18, K19, K25, K26, K27 = (date(2026, 4, d) for d in (18, 19, 25, 26, 27))

# 2025-onward rows, 2026 2回京都: (key, t, (cushion, goal, 4c), rail or None not pinned)
ROWS_CASES = [
    # Friday 4月17日: moisture 09:30 -> usable 01:00 UTC, cushion 10:00 -> 01:30 UTC
    ("turf", K18, utc(2026, 4, 17, 0, 59, 59), None, None),
    ("turf", K18, utc(2026, 4, 17, 1, 0), (None, 14.2, 13.8), None),
    ("turf", K18, utc(2026, 4, 17, 1, 30), (9.6, 14.2, 13.8), "B"),
    ("dirt", K18, utc(2026, 4, 17, 1, 0), (None, 8.1, 8.6), None),
    # race day 第1日: moisture 05:00 -> 20:30 UTC the day before, cushion 07:30 -> 23:00 UTC
    ("turf", K18, utc(2026, 4, 17, 20, 30), (9.6, 13.1, 12.7), None),
    ("turf", K18, utc(2026, 4, 17, 23, 0), (9.9, 13.1, 12.7), "B"),
    ("turf", K19, utc(2026, 4, 18, 20, 59, 59), None, None),
    ("turf", K19, utc(2026, 4, 18, 23, 0), (10.4, 12.0, 11.6), "C"),
    # one clock for both (10:00): one moment
    ("turf", K25, utc(2026, 4, 24, 1, 29, 59), None, None),
    ("turf", K25, utc(2026, 4, 24, 1, 30), (10.2, 11.5, 11.9), "C"),
    ("turf", K25, utc(2026, 4, 24, 19, 30), (10.2, 15.3, 14.9), None),
    ("turf", K25, utc(2026, 4, 24, 23, 50), (9.8, 15.3, 14.9), "C"),  # 08:20 + 30 min
    ("turf", K26, utc(2026, 4, 25, 23, 0), (9.1, 17.0, 16.4), "C"),
    # 第5日 on a Monday is a race day: its own key, from its own clocks
    ("dirt", K27, utc(2026, 4, 26, 20, 29, 59), None, None),
    ("dirt", K27, utc(2026, 4, 26, 20, 30), (None, 13.0, 13.3), None),
]


@pytest.mark.parametrize(
    "surface, race_date, t, expected, rail",
    ROWS_CASES,
    ids=[f"{s}-{d:%m%d}-{t:%d%H%M%S}" for s, d, t, *_ in ROWS_CASES],
)
def test_archive_rows_layout_counts_each_measurement_from_its_clock(
    surface, race_date, t, expected, rail
):
    frame = gm().parse_archive_text(
        text_fixture("jra_going_archive_rows.txt"), fetched_utc=ARCHIVE_FETCH
    )
    shown = state(frame, "KYO", race_date, surface, t)
    assert values(shown) == expected
    if shown is not None:
        assert shown["going"] is None
        if rail is not None:
            assert shown["rail"] == rail


def test_archive_rows_layout_keeps_the_table_rules():
    frame = gm().parse_archive_text(
        text_fixture("jra_going_archive_rows.txt"), fetched_utc=ARCHIVE_FETCH
    )
    assert_table_rows(frame)
    assert frame["going"].isna().all()
    assert set(frame["venue"]) == {"KYO"}
    assert set(pd.to_datetime(frame["race_date"]).dt.date) == {K18, K19, K25, K26, K27}
    dashes = frame[
        (frame["surface"] == "dirt") & (pd.to_datetime(frame["race_date"]).dt.date == K19)
    ]
    assert dashes[["moisture_goal", "moisture_4c"]].isna().all().all()


F08, F09, F15, F17 = (date(2023, 4, d) for d in (8, 9, 15, 17))

# 2018-2024 week blocks with cushion, 2023 1回福島: Friday 18:00 Tokyo, race days 10:00 Tokyo
WEEK_CASES = [
    ("turf", F08, utc(2023, 4, 7, 8, 59, 59), None),
    ("turf", F08, utc(2023, 4, 7, 9, 0), (8.8, 12.4, 11.9)),
    ("turf", F08, utc(2023, 4, 8, 0, 59, 59), (8.8, 12.4, 11.9)),
    ("turf", F08, utc(2023, 4, 8, 1, 0), (9.1, 13.0, 12.6)),
    ("dirt", F08, utc(2023, 4, 8, 1, 0), (None, 4.1, 4.4)),
    ("turf", F09, utc(2023, 4, 9, 0, 59, 59), None),
    ("turf", F09, utc(2023, 4, 9, 1, 0), (8.5, 15.6, 14.8)),
    ("dirt", F15, utc(2023, 4, 14, 9, 0), (None, 11.0, 10.5)),
    ("turf", F17, utc(2023, 4, 17, 1, 0), (9.7, 13.1, 12.9)),  # a Monday column
]


@pytest.mark.parametrize(
    "surface, race_date, t, expected",
    WEEK_CASES,
    ids=[f"{s}-{d:%m%d}-{t:%d%H%M%S}" for s, d, t, _ in WEEK_CASES],
)
def test_archive_week_blocks_count_from_the_owners_fixed_times(surface, race_date, t, expected):
    frame = gm().parse_archive_text(
        text_fixture("jra_going_archive_weeks.txt"), fetched_utc=ARCHIVE_FETCH
    )
    shown = state(frame, "FKS", race_date, surface, t)
    assert values(shown) == expected
    if shown is not None:
        assert shown["going"] is None and shown["rail"] is None


O03, O04, O31, S01 = date(2019, 8, 3), date(2019, 8, 4), date(2019, 8, 31), date(2019, 9, 1)

MOIST_ONLY_CASES = [
    ("turf", O03, utc(2019, 8, 2, 9, 0), (None, 10.2, 9.7)),
    ("turf", O04, utc(2019, 8, 4, 1, 0), (None, None, 12.1)),  # － is null
    ("turf", O31, utc(2019, 8, 30, 9, 0), (None, 15.5, 14.9)),  # 8月30日から9月1日
    ("dirt", S01, utc(2019, 9, 1, 0, 59, 59), None),
    ("dirt", S01, utc(2019, 9, 1, 1, 0), (None, 8.8, 8.0)),
]


@pytest.mark.parametrize(
    "surface, race_date, t, expected",
    MOIST_ONLY_CASES,
    ids=[f"{s}-{d:%m%d}-{t:%d%H%M%S}" for s, d, t, _ in MOIST_ONLY_CASES],
)
def test_archive_moisture_only_blocks(surface, race_date, t, expected):
    frame = gm().parse_archive_text(
        text_fixture("jra_going_archive_weeks_moist.txt"), fetched_utc=ARCHIVE_FETCH
    )
    assert values(state(frame, "KOK", race_date, surface, t)) == expected


@pytest.mark.parametrize(
    "name", ["jra_going_archive_weeks.txt", "jra_going_archive_weeks_moist.txt"]
)
def test_archive_week_rows_keep_the_table_rules(name):
    frame = gm().parse_archive_text(text_fixture(name), fetched_utc=ARCHIVE_FETCH)
    assert_table_rows(frame)
    assert frame["going"].isna().all() and frame["rail"].isna().all()
    if name.endswith("_moist.txt"):
        assert frame["cushion"].isna().all()
    assert (frame["ingested_utc"] == pd.Timestamp(ARCHIVE_FETCH)).all()


@pytest.mark.parametrize(
    "name, token",
    [
        ("jra_going_archive_rows.txt", " 9.9 "),
        ("jra_going_archive_weeks.txt", " 13.0 "),
        ("jra_going_archive_weeks_moist.txt", " 16.0 "),
    ],
)
def test_archive_text_with_an_unrecognised_value_is_an_error(name, token):
    text = text_fixture(name)
    assert token in text
    with pytest.raises(ValueError):
        gm().parse_archive_text(text.replace(token, " 計測中 ", 1), fetched_utc=ARCHIVE_FETCH)


def test_archive_text_rejects_a_naive_fetch_time():
    with pytest.raises(ValueError):
        gm().parse_archive_text(
            text_fixture("jra_going_archive_rows.txt"), fetched_utc=datetime(2026, 5, 10)
        )


def test_archive_year_page_lists_its_pdfs_absolute_in_page_order():
    urls = gm().archive_pdf_urls(fixture("jra_going_archive_index.html"))
    assert urls == [
        f"{HOST}/keiba/baba/archive/2023pdf/fukushima01.pdf",
        f"{HOST}/keiba/baba/archive/2023pdf/fukushima02.pdf",
        f"{HOST}/keiba/baba/archive/2023pdf/kyoto02.pdf",
    ]


# ---------------------------------------------------------------- the fetch adapter (stub fetcher)

ARCHIVE = f"{HOST}/keiba/baba/archive/"
TODAY = date(2026, 5, 10)
STUB_FETCHED = utc(2026, 5, 10, 3, 0)


def archive_page(year: int, pdfs: list[str]) -> bytes:
    """An archive year page in the real layout (one venue block), linking `pdfs` (paths)."""
    items = "".join(
        f'<li><a href="{p}" target="_blank"><i class="fa fa-file-pdf-o"></i>第1回</a></li>'
        for p in pdfs
    )
    return (
        "<!-- synthetic: archive year page --><html><body>"
        '<div class="bread_crumb"><ul><li><a href="/keiba/baba/archive/">過去</a></li></ul></div>'
        f'<div id="archive_main"><div class="unit"><h1>{year}年の含水率</h1>'
        '<ul class="data_line_list wide mt20"><li><div class="data_list_unit">'
        f'<div class="head"><h2>競馬場</h2></div><div class="content"><ul class="link_list">{items}'
        "</ul></div></div></li></ul></div></div></body></html>"
    ).encode("cp932")


def week_text(venue_jp: str, friday: date, numbers: list[float]) -> str:
    """One moisture-only week block (Friday to Sunday) in the 2018 layout, pypdf's text form.
    numbers: turf goal x3, turf 4c x3, dirt goal x3, dirt 4c x3."""
    n = [f"{v:.1f}" for v in numbers]
    sunday = friday + timedelta(days=2)
    return (
        "第１日・第２日の含水率\n"
        f"{friday.year}年{friday.month}月{friday.day}日（金）から{sunday.day}日（日）\n"
        "場所 金曜日 土曜日 日曜日\n"
        f"芝コース含水率 ゴール前 {' '.join(n[0:3])}\n"
        f"（パーセント） ４コーナー {' '.join(n[3:6])}\n"
        f"ダートコース含水率 ゴール前 {' '.join(n[6:9])}\n"
        f"（パーセント） ４コーナー {' '.join(n[9:12])}\n"
        f"{friday.year}年 第1回{venue_jp}競馬　含水率\n"
    )


SAP_2018 = week_text(
    "札幌", date(2018, 7, 27), [11.1, 12.2, 12.9, 10.4, 13.3, 11.5, 2.6, 2.9, 2.1, 2.0, 2.7, 2.4]
)
KOK_2018 = week_text(
    "小倉", date(2018, 8, 3), [9.9, 10.8, 11.6, 9.5, 10.1, 11.0, 1.8, 2.4, 3.0, 1.6, 2.2, 2.9]
)
P_SAP = "/keiba/baba/archive/2018pdf/sapporo01.pdf"
P_KOK = "/keiba/baba/archive/2018pdf/kokura01.pdf"
P_FKS1 = "/keiba/baba/archive/2023pdf/fukushima01.pdf"
P_FKS2 = "/keiba/baba/archive/2023pdf/fukushima02.pdf"
P_KYO23 = "/keiba/baba/archive/2023pdf/kyoto02.pdf"
P_KYO26 = "/keiba/baba/archive/2026pdf/kyoto02.pdf"


class StubJRA:
    """core.ingest's Fetcher interface over a dict of absolute URL -> body; records each task.
    A URL it does not serve is a FetchError (404)."""

    def __init__(self, pages: dict[str, bytes], fetched_utc: datetime = STUB_FETCHED):
        self.pages = pages
        self.fetched_utc = fetched_utc
        self.tasks: list[FetchTask] = []

    def fetch(self, task: FetchTask, *, force: bool = False) -> RawPage:
        self.tasks.append(task)
        if task.url not in self.pages:
            raise FetchError(f"HTTP 404 for {task.url}", http_status=404, final_url=task.url)
        body = self.pages[task.url]
        meta = {"http_status": 200, "from_cache": False}
        return RawPage(
            task.source, task.page_type, task.key, task.url, body, self.fetched_utc, meta
        )

    def urls(self) -> list[str]:
        return [t.url for t in self.tasks]


def archive_world(*, with_sapporo: bool = True, bad_2023: bool = False) -> StubJRA:
    pdfs_2018 = [P_KOK, P_SAP] if with_sapporo else [P_KOK]  # the later meeting listed first
    pdfs_2023 = [P_FKS1, P_FKS2, P_KYO23] if bad_2023 else [P_FKS1]
    current = archive_page(2026, [P_KYO26])
    pages = {
        f"{ARCHIVE}2018.html": archive_page(2018, pdfs_2018),
        f"{ARCHIVE}2023.html": archive_page(2023, pdfs_2023),
        ARCHIVE: current,
        f"{ARCHIVE}2026.html": current,
        HOST + P_SAP: SAP_2018.encode("utf-8"),
        HOST + P_KOK: KOK_2018.encode("utf-8"),
        HOST + P_FKS1: text_fixture("jra_going_archive_weeks.txt").encode("utf-8"),
        HOST + P_KYO26: text_fixture("jra_going_archive_rows.txt").encode("utf-8"),
    }
    for year in (2019, 2020, 2021, 2022, 2024, 2025):
        pages[f"{ARCHIVE}{year}.html"] = archive_page(year, [])
    if bad_2023:  # fukushima02 parses to an error; kyoto02 is not served (404)
        bad = text_fixture("jra_going_archive_weeks.txt").replace(" 13.0 ", " 計測中 ", 1)
        pages[HOST + P_FKS2] = bad.encode("utf-8")
    return StubJRA(pages)


def as_text(body: bytes) -> str:
    return body.decode("utf-8")


@pytest.fixture
def data(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(d))
    return d


def stored() -> pd.DataFrame:
    return tables.read_table("jra", "track_condition")


def run_backfill(stub: StubJRA):
    return gm().backfill(fetcher=stub, today=TODAY, pdf_text=as_text)


def test_backfill_walks_every_archive_year_from_2018_and_fetches_every_pdf(data):
    stub = archive_world()
    run_backfill(stub)

    pages = [u for u in stub.urls() if not u.endswith(".pdf")]
    for year in range(2018, 2026):
        assert pages.count(f"{ARCHIVE}{year}.html") == 1, year
    current = [u for u in pages if u in (ARCHIVE, f"{ARCHIVE}2026.html")]
    assert len(current) == 1, pages
    assert set(pages) <= {f"{ARCHIVE}{y}.html" for y in range(2018, 2027)} | {ARCHIVE}
    assert f"{ARCHIVE}2017.html" not in pages  # the real site answers 403: the breaker trips

    pdfs = [u for u in stub.urls() if u.endswith(".pdf")]
    assert sorted(pdfs) == sorted(HOST + p for p in (P_SAP, P_KOK, P_FKS1, P_KYO26))
    for task in stub.tasks:
        assert task.source == "jra"
        if task.url.endswith(".pdf"):
            assert not task.mutable, task.url  # a posted PDF is served from the cache
        if task.url in current:
            assert task.mutable  # this year's page gains a PDF a week


def test_backfill_stores_every_meeting_in_track_condition(data):
    run_backfill(archive_world())
    frame = stored()

    assert tables.table_path("jra", "track_condition").exists()
    assert_table_rows(frame)
    assert frame["going"].isna().all()
    assert set(frame["venue"]) == {"SAP", "KOK", "FKS", "KYO"}
    s28 = state(frame, "SAP", date(2018, 7, 28), "turf", utc(2018, 7, 27, 9, 0))
    assert values(s28) == (None, 11.1, 10.4)
    assert values(state(frame, "KOK", date(2018, 8, 5), "dirt", utc(2018, 8, 5, 1, 0))) == (
        None,
        3.0,
        2.9,
    )
    assert values(state(frame, "FKS", F09, "dirt", utc(2023, 4, 9, 1, 0))) == (None, 9.9, 10.2)
    assert values(state(frame, "KYO", K18, "turf", utc(2026, 4, 17, 23, 0))) == (9.9, 13.1, 12.7)


@pytest.mark.parametrize(
    "with_sapporo, first", [(True, date(2018, 7, 27)), (False, date(2018, 8, 3))]
)
def test_backfill_records_the_first_published_date(data, with_sapporo, first):
    report = run_backfill(archive_world(with_sapporo=with_sapporo))

    assert report.first_published == first
    recorded = json.loads((paths.reports_dir() / "jra-going-backfill.json").read_text())
    assert recorded["first_published"] == first.isoformat()


def test_backfill_rerun_adds_no_duplicate_rows(data):
    run_backfill(archive_world())
    first = stored()
    run_backfill(archive_world())
    second = stored()

    assert len(second) == len(first)
    assert not second.duplicated(subset=[*tc.KEY, "published_utc"]).any()


def test_backfill_lists_a_failed_meeting_and_stores_the_others(data):
    report = run_backfill(archive_world(bad_2023=True))

    assert set(report.failed) == {HOST + P_FKS2, HOST + P_KYO23}
    frame = stored()
    assert values(state(frame, "FKS", F09, "dirt", utc(2023, 4, 9, 1, 0))) == (None, 9.9, 10.2)
    assert values(state(frame, "KYO", K18, "turf", utc(2026, 4, 17, 23, 0))) == (9.9, 13.1, 12.7)
    assert report.first_published == date(2018, 7, 27)


# ---------------------------------------------------------------- the live fetch

LIVE_FETCHED = utc(2026, 11, 29, 1, 30)
KYO_TAB = live_tab(
    **{
        DATE_LINE: '第5回京都競馬第8日<span class="date">（2026年11月29日（日曜））</span>',
        CLOCK: "（11月29日（日曜）9時現在）",
        "<p>稍重</p>": "<p>重</p>",
        "<strong>C</strong>コース（Aコースから6メートル外に内柵を設置）": (
            "<strong>B</strong>コース"
        ),
        '<div class="current"><a href="index.html">東京競馬場</a></div>': (
            '<div><a href="index.html">東京競馬場</a></div>'
        ),
    }
)


def live_world() -> StubJRA:
    tok_tab = fixture(LIVE_TAB)
    return StubJRA(
        {
            f"{HOST}/keiba/baba/": tok_tab,
            f"{HOST}/keiba/baba/index.html": tok_tab,
            f"{HOST}/keiba/baba/index2.html": KYO_TAB,
            f"{HOST}/keiba/baba/_data_cushion.html": fixture("jra_going_data_cushion.html"),
            f"{HOST}/keiba/baba/_data_moist.html": fixture("jra_going_data_moist.html"),
        },
        fetched_utc=LIVE_FETCHED,
    )


def test_fetch_live_stores_the_going_label_and_the_fragments(data):
    stub = live_world()
    gm().fetch_live(fetcher=stub)

    urls = stub.urls()
    assert f"{HOST}/keiba/baba/_data_cushion.html" in urls
    assert f"{HOST}/keiba/baba/_data_moist.html" in urls
    assert f"{HOST}/keiba/baba/index2.html" in urls
    assert all(t.mutable for t in stub.tasks)  # live pages change: never served from the cache

    frame = stored()
    assert_table_rows(frame)
    tok = state(frame, "TOK", SUN29, "turf", utc(2026, 11, 29, 1, 0))
    assert tok == {"cushion": 9.8, "goal": 12.1, "corner": 12.6, "going": "GOOD TO YIELDING",
                   "rail": "C"}  # fmt: skip
    tok_dirt = state(frame, "TOK", SUN29, "dirt", utc(2026, 11, 29, 1, 0))
    assert tok_dirt == {"cushion": None, "goal": 5.0, "corner": 5.5, "going": "GOOD",
                        "rail": None}  # fmt: skip
    # Kyoto's going label is out at 9時 (00:00 UTC): before it only the measurements show
    before = state(frame, "KYO", SUN29, "turf", utc(2026, 11, 28, 23, 0))
    assert values(before) == (10.6, 9.8, 10.4) and before["going"] is None
    after = state(frame, "KYO", SUN29, "turf", utc(2026, 11, 29, 0, 0))
    assert after == {"cushion": 10.6, "goal": 9.8, "corner": 10.4, "going": "SOFT", "rail": "B"}
    assert values(state(frame, "TOK", SAT28, "turf", utc(2026, 11, 27, 23, 0))) == (9.5, 13.0, 13.4)


def test_fetch_live_twice_adds_no_duplicate_and_the_backfill_keeps_live_rows(data):
    gm().fetch_live(fetcher=live_world())
    once = len(stored())
    gm().fetch_live(fetcher=live_world())
    assert len(stored()) == once

    run_backfill(archive_world())
    frame = stored()
    assert not frame.duplicated(subset=[*tc.KEY, "published_utc"]).any()
    assert values(state(frame, "TOK", SUN29, "turf", utc(2026, 11, 29, 1, 0))) == (9.8, 12.1, 12.6)
    assert values(state(frame, "KYO", K18, "turf", utc(2026, 4, 17, 23, 0))) == (9.9, 13.1, 12.7)


@pytest.mark.parametrize("command", ["going-backfill", "going-live", "fetch-going"])
def test_the_going_commands_are_on_the_japan_group(command):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    result = CliRunner().invoke(app, ["japan", command, "--help"])
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------- real pages (`local`)
#
# Under $HORSETRACK_DATA_DIR/fixtures/jra/ (never in git), saved UTF-8 with a leading comment
# naming the URL and the fetch time (fetched through core.ingest on 2026-12-07): the venue tab
# going_<YYYY-MM-DD>_<VENUE>.html, the fragments going_cushion_<date>.html and
# going_moist_<date>.html, archive year pages going_archive_<year>.html and PDFs
# going_archive_<year>_<venue><NN>.pdf (bytes as served). Expectations come from the file name,
# the page's own text read here with plain regexes, or values read off the PDFs by hand.

_FETCHED_NOTE = re.compile(r"fetched (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z")


def _real(real_fixtures: Path, pattern: str) -> list[Path]:
    files = sorted((real_fixtures / "jra").glob(pattern))
    if not files:
        pytest.skip(f"no real page fixtures/jra/{pattern}")
    return files


def _fetched(text: str) -> datetime:
    m = _FETCHED_NOTE.search(text[:400])
    assert m, "the saved page's leading comment names no fetch time"
    return datetime.fromisoformat(m.group(1)).replace(tzinfo=UTC)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


@pytest.mark.local
def test_real_venue_tab_going_label_and_clock(real_fixtures):
    name = re.compile(r"going_(\d{4}-\d{2}-\d{2})_([A-Z]{3})\.html")
    tabs = [p for p in _real(real_fixtures, "going_*.html") if name.fullmatch(p.name)]
    if not tabs:
        pytest.skip("no real venue tab going_<YYYY-MM-DD>_<VENUE>.html")
    for path in tabs:
        day, venue = name.fullmatch(path.name).groups()
        text = path.read_text(encoding="utf-8")
        printed = {
            surface: label
            for surface, label in re.findall(
                r"<h4>(芝|ダート)</h4></div>\s*<div class=\"content\">\s*<p>(.+?)</p>", text
            )
        }
        clock = re.search(
            r'<span class="time">（(\d+)月(\d+)日（.曜）(?:(正午)|(\d+)時(?:(\d+)分)?)現在）', text
        )
        assert printed and clock, f"{path.name}: the going block drifted"
        race_date = date.fromisoformat(day)
        month, dom = int(clock.group(1)), int(clock.group(2))
        hour = 12 if clock.group(3) else int(clock.group(4))
        minute = int(clock.group(5) or 0)
        year = (
            race_date.year
            if (month, dom) <= (race_date.month, race_date.day)
            else race_date.year - 1
        )
        local = datetime(year, month, dom, hour, minute, tzinfo=ZoneInfo("Asia/Tokyo"))
        published = local.astimezone(UTC)

        frame = going.parse_going_page(
            text.encode("cp932", errors="replace"), fetched_utc=_fetched(text)
        )
        assert set(frame["venue"]) == {venue}, path.name
        assert set(frame["race_date"]) == {race_date}, path.name
        codes = {"芝": "turf", "ダート": "dirt"}
        assert dict(zip(frame["surface"], frame["going"], strict=True)) == {
            codes[s]: {"良": "GOOD", "稍重": "GOOD TO YIELDING", "重": "SOFT", "不良": "HEAVY"}[g]
            for s, g in printed.items()
        }, path.name
        assert set(frame["published_utc"]) == {pd.Timestamp(published)}, path.name


def _unit_clock(clock_text: str, tokyo_today: date) -> tuple[date, datetime]:
    """A live unit's '12月5日（土曜）7時30分' -> (its race date, clock + 30 min in UTC)."""
    m = re.fullmatch(r"(\d+)月(\d+)日\((.)曜\)(\d+)時(\d+)分", _norm(clock_text).replace(" ", ""))
    assert m, clock_text
    measured = date(tokyo_today.year, int(m.group(1)), int(m.group(2)))
    if measured > tokyo_today:
        measured = measured.replace(year=measured.year - 1)
    race = measured + timedelta(days=1) if m.group(3) == "金" else measured
    local = datetime(measured.year, measured.month, measured.day, int(m.group(4)), int(m.group(5)))
    clock = local.replace(tzinfo=ZoneInfo("Asia/Tokyo")).astimezone(UTC)
    return race, clock + timedelta(minutes=30)


@pytest.mark.local
def test_real_live_fragments(real_fixtures):
    cushions = _real(real_fixtures, "going_cushion_*.html")
    names = {v.name: k for k, v in load_source("japan", "jra").venues.items()}
    for cushion_path in cushions:
        moist_path = cushion_path.with_name(cushion_path.name.replace("cushion", "moist"))
        cushion_text = cushion_path.read_text(encoding="utf-8")
        moist_text = moist_path.read_text(encoding="utf-8")
        fetched = _fetched(cushion_text)
        frame = gm().parse_live_fragments(
            cushion_text.encode("cp932"), moist_text.encode("cp932"), fetched_utc=fetched
        )
        assert_table_rows(frame)
        tokyo_today = (fetched + timedelta(hours=9)).date()
        doc = BeautifulSoup(cushion_text, "lxml")
        checked = 0
        for section in doc.select("div[id^=rc]"):
            venue = names[section["title"]]
            for unit in section.select(".unit"):
                race, t = _unit_clock(unit.select_one(".time").get_text(), tokyo_today)
                shown = state(frame, venue, race, "turf", t)
                assert shown is not None and shown["cushion"] == float(
                    _norm(unit.select_one(".cushion").get_text())
                ), (venue, race, t)
                checked += 1
        doc = BeautifulSoup(moist_text, "lxml")
        for section in doc.select("div[id^=rc]"):
            venue = names[section["title"]]
            for unit in section.select(".unit"):
                race, t = _unit_clock(unit.select_one(".time").get_text(), tokyo_today)
                for surface in ("turf", "dirt"):
                    shown = state(frame, venue, race, surface, t)
                    goal = _norm(unit.select_one(f".{surface} .mg").get_text())
                    corner = _norm(unit.select_one(f".{surface} .m4c").get_text())
                    assert shown is not None, (venue, race, surface, t)
                    assert (shown["goal"], shown["corner"]) == (float(goal), float(corner))
                    checked += 1
        assert checked > 0


@pytest.mark.local
def test_real_archive_year_pages_list_their_pdfs(real_fixtures):
    for path in _real(real_fixtures, "going_archive_*.html"):
        text = path.read_text(encoding="utf-8")
        printed = re.findall(r'href="(/keiba/baba/archive/\d{4}pdf/[a-z]+\d+\.pdf)"', text)
        assert printed, path.name
        urls = gm().archive_pdf_urls(text.encode("cp932", errors="replace"))
        assert urls == [HOST + p for p in dict.fromkeys(printed)], path.name


# values read by hand off the real PDFs (2026-12-07): (venue, race_date, surface, t) -> values
REAL_PDF_CASES = {
    "going_archive_2018_sapporo01.pdf": [
        ("SAP", date(2018, 7, 28), "turf", utc(2018, 7, 27, 9, 0), (None, 11.7, 10.8)),
        ("SAP", date(2018, 7, 28), "dirt", utc(2018, 7, 27, 9, 0), (None, 2.8, 2.3)),
        ("SAP", date(2018, 7, 29), "turf", utc(2018, 7, 29, 1, 0), (None, 12.4, 11.9)),
        ("SAP", date(2018, 7, 29), "turf", utc(2018, 7, 29, 0, 59), None),
    ],
    "going_archive_2018_niigata02.pdf": [
        ("NII", date(2018, 9, 1), "turf", utc(2018, 8, 31, 9, 0), (None, 17.7, 20.0)),
        ("NII", date(2018, 9, 2), "dirt", utc(2018, 9, 2, 1, 0), (None, 13.4, 11.7)),
    ],
    "going_archive_2024_sapporo01.pdf": [
        ("SAP", date(2024, 7, 20), "turf", utc(2024, 7, 19, 9, 0), (7.2, 11.9, 11.4)),
        ("SAP", date(2024, 7, 21), "turf", utc(2024, 7, 21, 1, 0), (7.3, 11.4, 12.5)),
        ("SAP", date(2024, 8, 4), "dirt", utc(2024, 8, 4, 1, 0), (None, 8.7, 7.4)),
    ],
    "going_archive_2025_sapporo01.pdf": [
        ("SAP", date(2025, 7, 26), "turf", utc(2025, 7, 25, 1, 0), (7.8, None, None)),
        ("SAP", date(2025, 7, 26), "turf", utc(2025, 7, 25, 1, 30), (7.8, 12.0, 11.3)),
        ("SAP", date(2025, 7, 26), "turf", utc(2025, 7, 25, 19, 30), (7.8, 13.4, 13.5)),
        ("SAP", date(2025, 7, 26), "turf", utc(2025, 7, 25, 23, 50), (7.5, 13.4, 13.5)),
        ("SAP", date(2025, 7, 26), "dirt", utc(2025, 7, 25, 19, 30), (None, 4.3, 4.5)),
    ],
    "going_archive_2026_hanshin04.pdf": [
        # 第7日 on a Monday: its own key, no pre-race row, so no cushion before its own clock
        ("HSN", date(2026, 9, 21), "turf", utc(2026, 9, 20, 20, 30), (None, 11.9, 10.2)),
        ("HSN", date(2026, 9, 21), "turf", utc(2026, 9, 20, 23, 0), (9.0, 11.9, 10.2)),
        ("HSN", date(2026, 9, 21), "dirt", utc(2026, 9, 20, 20, 30), (None, 2.5, 2.5)),
        ("HSN", date(2026, 9, 5), "turf", utc(2026, 9, 4, 1, 30), (7.9, 15.6, 16.8)),
    ],
}
REAL_PDF_RAIL = {  # the course in use printed on a race day's row
    "going_archive_2025_sapporo01.pdf": ("SAP", date(2025, 7, 26), "A"),
    "going_archive_2026_hanshin04.pdf": ("HSN", date(2026, 9, 21), "B"),
}


@pytest.mark.local
@pytest.mark.parametrize("name", list(REAL_PDF_CASES))
def test_real_archive_pdfs(real_fixtures, name):
    path = real_fixtures / "jra" / name
    if not path.exists():
        pytest.skip(f"no real PDF fixtures/jra/{name}")
    frame = gm().parse_archive_pdf(path.read_bytes(), fetched_utc=utc(2026, 12, 7, 14, 40))
    assert_table_rows(frame)
    assert frame["going"].isna().all()
    for venue, race_date, surface, t, expected in REAL_PDF_CASES[name]:
        shown = state(frame, venue, race_date, surface, t)
        assert values(shown) == expected, (venue, race_date, surface, t)
    if name in REAL_PDF_RAIL:
        venue, race_date, letter = REAL_PDF_RAIL[name]
        assert state(frame, venue, race_date, "turf", utc(2026, 12, 31))["rail"] == letter
    else:
        assert frame["rail"].isna().all()
