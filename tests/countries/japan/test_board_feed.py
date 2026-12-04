"""The live-board feed built from a day's snapshot logs (ticket #40).

Contract pinned here (`horsetrack.countries.japan.board.feed.build_board`):
- `build_board(race_date: date, *, venues=None, now=utc_now, morning_from='07:00') -> dict`, read
  from `$HORSETRACK_DATA_DIR/odds_snapshots/jra/<date>/<VENUE>.jsonl.gz` (every venue logged that
  day, or only `venues`); nothing is requested over the network.
- Shape: {race_date, generated_utc, venues: [{venue, races: [{race_no, race_id, post_utc,
  last_capture_utc, final_min, pools: {POOL: {investment, rows: [{combination, odds, odds_hi,
  status, morning_odds, move_morning_pct, t20_odds, move_t20_pct, t11_odds, t6_odds, tfinal_odds,
  move_t20_tfinal_pct}]}}}]}]}. The feed is JSON-ready:
  `race_date` is ISO date text, timestamps are ISO UTC text (compared here as instants).
- Current odds: the latest row of the combination by snapshot_utc (log order does not matter).
- Morning reference: the earliest price row of the combination captured on race day at or after
  `morning_from` Japan time. move = current / reference - 1 in percent, one decimal, on `odds`
  (the low figure of a ranged pool); null without a reference.
- The references (ticket #819, the owner's decision 3a: T-11 and T-6 as in the history):
  `t20_odds`, `t11_odds`, `t6_odds` and `tfinal_odds`, at post - 20, 11, 6 and `final_min` min,
  `final_min` being decision.yaml's `primary_min` (2 as shipped), read from the config on each
  build and carried on every race as `final_min`. Each is the latest row of the combination,
  among the rows captured by now, whose page clock (`source_update_utc`, else its `snapshot_utc`
  when the row has none) is at or before post - k; null when that row is unpriced, when there is
  none, while now is before post - k, and without a post time. Ticket #1103 takes `t11_odds` and
  `t6_odds` by their stamp instead (board/test_feed.py): the race's board stamped
  floor(post - k), page clock floored to the minute, null until it is captured; here they are
  checked on rows whose captures share one stamp (`ref_stamped`). They replace `t10_odds`,
  `t5_odds` and `t2_odds`, which are gone. `move_t20_pct` = current / t20_odds - 1 and
  `move_t20_tfinal_pct` (replacing `move_t20_t2_pct`) = tfinal_odds / t20_odds - 1, in percent
  with one decimal, null without both.
- 'SCR' rows carry status 'SCR', no odds and no move. Pool `investment` is the latest `__pool__`
  figure; `__pool__` is never a row. Post times: the sidecar, else HKTrack's stored card, else null.
- No key anywhere names a probability, EV or bet.

All rows are synthetic and built here; HORSETRACK_DATA_DIR points at tmp_path.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from horsetrack.core import paths
from horsetrack.countries.japan import odds_log

# isort: split
from decision_fakes import shipped_primary_min, use_primary_min

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
DAY = date(2026, 11, 28)
POOL = odds_log.POOL_TOTAL

ROW_KEYS = {
    "combination",
    "odds",
    "odds_hi",
    "status",
    "morning_odds",
    "move_morning_pct",
    "t20_odds",
    "move_t20_pct",
    "t11_odds",
    "t6_odds",
    "tfinal_odds",
    "move_t20_tfinal_pct",
}
RACE_KEYS = {"race_no", "race_id", "post_utc", "last_capture_utc", "final_min", "pools"}
OLD_KEYS = {"t10_odds", "t5_odds", "t2_odds", "move_t20_t2_pct"}  # replaced by #819


# ---------------------------------------------------------------- helpers


def jst(hh: int, mm: int, ss: int = 0, *, day: date = DAY) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=JST)


def rid(venue: str, no: int, day: date = DAY) -> str:
    return f"jra:{day.isoformat()}:{venue}:{no:02d}"


ABSENT = object()  # a row with no `source_update_utc` key at all
NO_CLOCK = object()  # a row whose `source_update_utc` is null


def price(race_id, pool, combination, odds, at, *, odds_hi=None, clock: Any = None) -> dict:
    """One price row in the HKTrack shape; odds None is a scratched runner ('SCR'). Its page clock
    (`source_update_utc`) is `at` unless `clock` is given: an instant, `NO_CLOCK` (the key is
    null) or `ABSENT` (no key)."""
    page = at if clock is None else clock
    out = {
        "snapshot_utc": at.astimezone(UTC).isoformat(),
        "race_id": race_id,
        "pool": pool,
        "combination": combination,
        "odds": odds,
        "status_raw": "SCR" if odds is None else f"{at.hour:02d}時{at.minute:02d}分現在",
        "source_update_utc": None if page is NO_CLOCK else page,
    }
    if isinstance(out["source_update_utc"], datetime):
        out["source_update_utc"] = out["source_update_utc"].astimezone(UTC).isoformat()
    if page is ABSENT:
        del out["source_update_utc"]
    if odds_hi is not None:
        out["odds_hi"] = odds_hi
    return out


def total(race_id, pool, investment, at) -> dict:
    out = price(race_id, pool, POOL, None, at)
    out["status_raw"] = None
    if investment is not None:
        out["investment"] = investment
    return out


def write_log(venue: str, rows: Iterable[dict], day: date = DAY) -> Path:
    """One gzip member per capture (rows sharing a snapshot_utc), in the order first given, so a
    test can write captures out of time order."""
    captures: dict[str, list[dict]] = {}
    for row in rows:
        captures.setdefault(row["snapshot_utc"], []).append(row)
    path = paths.odds_snapshot_path("jra", day.isoformat(), venue)
    for capture in captures.values():
        odds_log.append_capture(path, capture)
    return path


def write_sidecar(venue: str, post_times: dict[int, datetime], day: date = DAY) -> None:
    log = paths.odds_snapshot_path("jra", day.isoformat(), venue)
    updated = datetime(day.year, day.month, day.day, 0, 0, tzinfo=UTC)
    odds_log.write_post_times(log.with_name(f"{venue}.races.json"), post_times, updated)


def write_card(venue: str, races: dict[int, str], day: date) -> None:
    """HKTrack's stored card: processed/jra/upcoming/jra_<date>_<VENUE>/races.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = paths.processed_dir("jra") / "upcoming" / f"jra_{day.isoformat()}_{venue}"
    folder.mkdir(parents=True, exist_ok=True)
    nos = sorted(races)
    table = pa.table(
        {
            "race_id": [rid(venue, no, day) for no in nos],
            "race_no": pa.array(nos, type=pa.int64()),
            "post_time_local": [races[no] for no in nos],
        }
    )
    pq.write_table(table, folder / "races.parquet")


def build(now: datetime, day: date = DAY, **kwargs) -> dict:
    from horsetrack.countries.japan.board import feed

    return feed.build_board(day, now=lambda: now, **kwargs)


def instant(text: Any) -> datetime | None:
    if text is None:
        return None
    assert isinstance(text, str), f"timestamp {text!r} is not ISO text"
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    assert value.tzinfo is not None, f"timestamp {text!r} has no offset"
    return value.astimezone(UTC)


def venue_of(board: dict, venue: str) -> dict:
    found = [v for v in board["venues"] if v["venue"] == venue]
    assert len(found) == 1, f"venue {venue} appears {len(found)} times"
    return found[0]


def race_of(board: dict, venue: str, no: int) -> dict:
    found = [r for r in venue_of(board, venue)["races"] if r["race_no"] == no]
    assert len(found) == 1, f"{venue} race {no} appears {len(found)} times"
    return found[0]


def line(race: dict, pool: str, combination: str) -> dict:
    found = [r for r in race["pools"][pool]["rows"] if r["combination"] == combination]
    assert len(found) == 1, f"{pool} {combination} appears {len(found)} times"
    return found[0]


def walk_keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield str(key)
            yield from walk_keys(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from walk_keys(inner)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """The feed reads the logs only; any connection attempt fails the test."""

    def refuse(*args, **kwargs):
        raise AssertionError("the board feed must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# ---------------------------------------------------------------- venues and races


def test_board_lists_every_venue_and_race_of_the_day():
    # TOK races written out of order, across captures; 9 < 10 numerically, not as text
    tok_order = [12, 2, 10, 1, 11, 9]
    tok = []
    for i, no in enumerate(tok_order):
        tok.append(price(rid("TOK", no), "WIN", "1", 3.0 + no, jst(9, 0)))
        tok.append(price(rid("TOK", no), "WIN", "2", 5.0 + i, jst(10, 0)))
    write_log("TOK", tok)
    write_sidecar("TOK", {1: jst(10, 5).astimezone(UTC)})
    write_log(
        "KYO",
        [
            price(rid("KYO", 3), "WIN", "4", 6.2, jst(9, 5)),
            price(rid("KYO", 1), "WIN", "4", 2.2, jst(9, 5)),
        ],
    )
    write_log("CHU", [price(rid("CHU", 5), "PLACE", "8", 1.4, jst(9, 10), odds_hi=1.9)])
    # another day's log is not this day's
    other = date(2026, 11, 29)
    write_log("NAK", [price(rid("NAK", 1, other), "WIN", "1", 4.0, jst(9, 0, day=other))], other)

    now = jst(10, 30)
    board = build(now)

    assert board["race_date"] == "2026-11-28"
    assert instant(board["generated_utc"]) == now.astimezone(UTC)
    assert sorted(v["venue"] for v in board["venues"]) == ["CHU", "KYO", "TOK"]
    expected = {"TOK": [1, 2, 9, 10, 11, 12], "KYO": [1, 3], "CHU": [5]}
    for venue, nos in expected.items():
        races = venue_of(board, venue)["races"]
        assert [r["race_no"] for r in races] == nos, venue
        assert [r["race_id"] for r in races] == [rid(venue, no) for no in nos], venue
        for race in races:
            assert RACE_KEYS <= set(race), (venue, race["race_no"])
            assert race["final_min"] == shipped_primary_min() == 2, race["final_min"]
            for pool in race["pools"].values():
                assert "investment" in pool and "rows" in pool
                for row in pool["rows"]:
                    assert ROW_KEYS <= set(row), (venue, race["race_no"], row)
                    assert not OLD_KEYS & set(row), (venue, race["race_no"], row)
    assert set(race_of(board, "CHU", 5)["pools"]) == {"PLACE"}
    assert set(race_of(board, "TOK", 9)["pools"]) == {"WIN"}
    json.dumps(board)  # the feed is JSON-ready

    only = build(now, venues=["KYO"])
    assert [v["venue"] for v in only["venues"]] == ["KYO"]
    assert [r["race_no"] for r in only["venues"][0]["races"]] == [1, 3]

    assert build(now, day=date(2026, 11, 27))["venues"] == []


def test_current_odds_are_the_latest_capture():
    r11, r12 = rid("TOK", 11), rid("TOK", 12)
    rows = [
        price(r11, "WIN", "7", 4.1, jst(9, 0)),
        price(r11, "WIN", "3", 9.5, jst(9, 0)),
        price(r12, "WIN", "7", 2.0, jst(9, 0)),
        # the newest capture is written before an older one
        price(r11, "WIN", "7", 3.4, jst(14, 55)),
        price(r12, "WIN", "7", 2.6, jst(14, 50)),
        price(r11, "WIN", "7", 3.6, jst(14, 40)),
        price(r11, "WIN", "3", 8.8, jst(14, 40)),
        price(r11, "PLACE", "3", 2.1, jst(13, 0), odds_hi=3.3),
        price(r11, "PLACE", "3", 1.9, jst(14, 10), odds_hi=2.7),
    ]
    write_log("TOK", rows)
    board = build(jst(14, 58))

    race11, race12 = race_of(board, "TOK", 11), race_of(board, "TOK", 12)
    assert line(race11, "WIN", "7")["odds"] == 3.4
    assert line(race11, "WIN", "3")["odds"] == 8.8
    place = line(race11, "PLACE", "3")
    assert (place["odds"], place["odds_hi"]) == (1.9, 2.7)
    assert line(race12, "WIN", "7")["odds"] == 2.6
    assert [r["combination"] for r in race12["pools"]["WIN"]["rows"]] == ["7"]
    assert instant(race11["last_capture_utc"]) == jst(14, 55).astimezone(UTC)
    assert instant(race12["last_capture_utc"]) == jst(14, 50).astimezone(UTC)


# ---------------------------------------------------------------- morning reference


def test_morning_move_uses_the_first_capture_at_or_after_07_00_local():
    race = rid("TOK", 11)
    eve = DAY - timedelta(days=1)
    rows = [
        price(race, "WIN", "5", 30.0, jst(8, 0, day=eve)),  # the day before: not race day
        price(race, "WIN", "11", 15.0, jst(6, 40)),  # before 07:00 JST only
        price(race, "WIN", "9", 20.0, jst(6, 30)),
        price(race, "WIN", "7", 5.0, jst(6, 59, 59)),
        price(race, "WIN", "7", 4.0, jst(7, 0)),  # 07:00 JST is 22:00 UTC the day before
        price(race, "WIN", "5", 25.0, jst(7, 10)),
        price(race, "WIN", "3", 8.0, jst(7, 20)),
        price(race, "WIN", "2", 2.2, jst(7, 25)),
        price(race, "WIN", "4", 55.3, jst(7, 25)),
        price(race, "WIN", "6", 1.4, jst(7, 25)),
        price(race, "WIN", "7", 4.5, jst(7, 30)),
        price(race, "WIN", "7", 4.4, jst(8, 59)),
        price(race, "WIN", "7", 4.8, jst(9, 0)),
        price(race, "WIN", "3", 9.0, jst(9, 30)),
        price(race, "WIN", "9", 18.0, jst(14, 0)),
        price(race, "WIN", "7", 3.0, jst(14, 55)),
        price(race, "WIN", "5", 20.0, jst(14, 55)),
        price(race, "WIN", "3", 10.0, jst(14, 55)),
        price(race, "WIN", "2", 1.9, jst(14, 55)),
        price(race, "WIN", "4", 61.0, jst(14, 55)),
        price(race, "WIN", "6", 1.4, jst(14, 55)),
    ]
    write_log("TOK", rows)
    board = race_of(build(jst(14, 58)), "TOK", 11)

    # combination: (morning_odds, move_morning_pct)
    expected = {
        "7": (4.0, -25.0),
        "3": (8.0, 25.0),
        "5": (25.0, -20.0),
        "2": (2.2, -13.6),
        "4": (55.3, 10.3),
        "6": (1.4, 0.0),
        "9": (18.0, 0.0),  # its only row from 07:00 on is the current one
        "11": (None, None),  # no row at or after 07:00
    }
    for combination, (ref, move) in expected.items():
        got = line(board, "WIN", combination)
        assert (got["morning_odds"], got["move_morning_pct"]) == (ref, move), combination

    later = race_of(build(jst(14, 58), morning_from="09:00"), "TOK", 11)
    expected_9 = {"7": (4.8, -37.5), "3": (9.0, 11.1), "9": (18.0, 0.0), "2": (1.9, 0.0)}
    for combination, (ref, move) in expected_9.items():
        got = line(later, "WIN", combination)
        assert (got["morning_odds"], got["move_morning_pct"]) == (ref, move), combination


# ---------------------------------------------------------------- T-20 reference


def test_t20_move_uses_the_last_capture_at_or_before_post_minus_20():
    r11, r12 = rid("TOK", 11), rid("TOK", 12)
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC), 12: jst(14, 31).astimezone(UTC)})
    rows = []
    for race in (r11, r12):  # the same prices, two post times
        rows += [
            price(race, "WIN", "7", 4.1, jst(7, 5)),
            price(race, "WIN", "7", 3.9, jst(14, 10)),
            price(race, "WIN", "7", 3.6, jst(14, 40)),
            price(race, "WIN", "7", 3.4, jst(14, 55)),
        ]
    rows += [
        price(r11, "WIN", "3", 7.5, jst(7, 5)),
        price(r11, "WIN", "3", 6.0, jst(14, 41)),  # exactly post - 20: used
        price(r11, "WIN", "3", 7.0, jst(14, 41, 30)),  # after post - 20: not used
        price(r11, "WIN", "3", 6.6, jst(14, 55)),
        price(r11, "WIN", "5", 10.0, jst(13, 0)),
        price(r11, "WIN", "5", 12.0, jst(14, 50)),
        price(r11, "WIN", "9", 11.0, jst(14, 45)),  # first seen after post - 20
        price(r11, "WIN", "9", 9.9, jst(14, 55)),
    ]
    write_log("TOK", rows)
    board = build(jst(14, 58))
    race11, race12 = race_of(board, "TOK", 11), race_of(board, "TOK", 12)

    assert instant(race11["post_utc"]) == jst(15, 1).astimezone(UTC)
    seven = line(race11, "WIN", "7")
    assert seven["odds"] == 3.4
    assert (seven["morning_odds"], seven["move_morning_pct"]) == (4.1, -17.1)
    assert (seven["t20_odds"], seven["move_t20_pct"]) == (3.6, -5.6)

    # combination: (t20_odds, move_t20_pct)
    expected = {"3": (6.0, 10.0), "5": (10.0, 20.0), "9": (None, None)}
    for combination, (ref, move) in expected.items():
        got = line(race11, "WIN", combination)
        assert (got["t20_odds"], got["move_t20_pct"]) == (ref, move), combination

    # post 14:31: post - 20 is 14:11, so the 14:10 capture is the reference
    assert instant(race12["post_utc"]) == jst(14, 31).astimezone(UTC)
    seven12 = line(race12, "WIN", "7")
    assert (seven12["t20_odds"], seven12["move_t20_pct"]) == (3.9, -12.8)
    assert seven12["move_morning_pct"] == -17.1


def test_t20_move_is_null_before_t20_and_without_a_post_time():
    r11, r12 = rid("TOK", 11), rid("TOK", 12)
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC)})  # no post time for race 12
    rows = []
    for race in (r11, r12):
        rows += [
            price(race, "WIN", "7", 4.1, jst(7, 5)),
            price(race, "WIN", "7", 3.6, jst(14, 0)),
            price(race, "WIN", "7", 3.4, jst(14, 25)),
        ]
    write_log("TOK", rows)

    early = build(jst(14, 30))  # before post - 20 (14:41)
    race11 = race_of(early, "TOK", 11)
    seven = line(race11, "WIN", "7")
    assert seven["odds"] == 3.4
    assert (seven["t20_odds"], seven["move_t20_pct"]) == (None, None)
    assert seven["move_morning_pct"] == -17.1

    late = build(jst(14, 45))  # after post - 20: the 14:25 capture is the latest by then
    seven = line(race_of(late, "TOK", 11), "WIN", "7")
    assert (seven["t20_odds"], seven["move_t20_pct"]) == (3.4, 0.0)

    for board in (early, late, build(jst(16, 0))):
        race12 = race_of(board, "TOK", 12)
        assert race12["post_utc"] is None
        no_post = line(race12, "WIN", "7")
        assert (no_post["t20_odds"], no_post["move_t20_pct"]) == (None, None)
        assert no_post["move_morning_pct"] == -17.1


def test_the_final_reference_and_the_t20_to_final_move():
    """tfinal_odds (#819, was #498's t2_odds): the latest row at or before post - final_min (2 as
    shipped; null when unpriced), as t20_odds at post - 20 min; move_t20_tfinal_pct =
    tfinal_odds / t20_odds - 1, null without both. Page clock = capture time on these rows."""
    r11, r12, r13 = rid("TOK", 11), rid("TOK", 12), rid("TOK", 13)
    # race 11: post 15:01, T-20 14:41, T-2 14:59; race 12: post 14:31, T-20 14:11, T-2 14:29
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC), 12: jst(14, 31).astimezone(UTC)})
    seven = [
        (jst(7, 5), 4.1),
        (jst(14, 40), 3.6),
        (jst(14, 58), 3.2),
        (jst(14, 59), 3.0),  # exactly post - 2 in race 11: used
        (jst(14, 59, 30), 2.8),  # after post - 2: not used
        (jst(15, 5), 2.7),  # after the post
    ]
    rows = []
    for race in (r11, r12, r13):  # the same prices, three post times (race 13 has none)
        rows += [price(race, "WIN", "7", odds, at) for at, odds in seven]
    rows += [
        price(r12, "WIN", "7", 4.4, jst(14, 20)),  # race 12: between its T-20 and T-2
        price(r11, "WIN", "3", 6.0, jst(14, 41)),  # exactly post - 20
        price(r11, "WIN", "3", 7.5, jst(14, 50)),
        price(r11, "WIN", "3", 6.6, jst(14, 59, 1)),  # one second after post - 2
        price(r11, "WIN", "2", 4.0, jst(14, 30)),  # its last row by both references
        price(r11, "WIN", "2", 5.0, jst(14, 59, 40)),
        price(r11, "WIN", "4", 20.0, jst(14, 0)),
        price(r11, "WIN", "4", 23.0, jst(14, 58)),
        price(r11, "WIN", "5", 10.0, jst(13, 0)),
        price(r11, "WIN", "5", None, jst(14, 58)),  # scratched by T-2: an unpriced reference
        price(r11, "WIN", "9", 11.0, jst(14, 45)),  # first seen after post - 20
        price(r11, "WIN", "9", 9.9, jst(14, 55)),
        price(r11, "PLACE", "7", 1.5, jst(14, 40), odds_hi=2.0),
        price(r11, "PLACE", "7", 1.2, jst(14, 59), odds_hi=2.6),  # moves on the low figure
        price(r11, "PLACE", "7", 1.1, jst(15, 5), odds_hi=1.4),
    ]
    write_log("TOK", rows)

    board = build(jst(15, 10))
    race11, race12, race13 = (race_of(board, "TOK", no) for no in (11, 12, 13))
    assert [r["final_min"] for r in (race11, race12, race13)] == [2, 2, 2]
    # (pool, combination): (t20_odds, tfinal_odds, move_t20_tfinal_pct)
    expected = {
        ("WIN", "7"): (3.6, 3.0, -16.7),
        ("WIN", "3"): (6.0, 7.5, 25.0),
        ("WIN", "2"): (4.0, 4.0, 0.0),
        ("WIN", "4"): (20.0, 23.0, 15.0),
        ("WIN", "5"): (10.0, None, None),
        ("WIN", "9"): (None, 9.9, None),
        ("PLACE", "7"): (1.5, 1.2, -20.0),
    }
    for (pool, combination), want in expected.items():
        got = line(race11, pool, combination)
        assert (got["t20_odds"], got["tfinal_odds"], got["move_t20_tfinal_pct"]) == want, (
            pool,
            combination,
        )
    # the current odds and the T-20 move are as before
    seven_now = line(race11, "WIN", "7")
    assert (seven_now["odds"], seven_now["move_t20_pct"]) == (2.7, -25.0)
    # race 12's earlier post: T-20 is the 07:05 row, T-2 the 14:20 row
    got = line(race12, "WIN", "7")
    assert (got["t20_odds"], got["tfinal_odds"], got["move_t20_tfinal_pct"]) == (4.1, 4.4, 7.3)
    # no post time: no final reference
    assert race13["post_utc"] is None
    got = line(race13, "WIN", "7")
    assert (got["tfinal_odds"], got["move_t20_tfinal_pct"]) == (None, None)
    json.dumps(board)

    # before post - 2 the reference is null though T-20 has one; at post - 2 it is there
    early = race_of(build(jst(14, 58, 30)), "TOK", 11)
    for combination in ("7", "3", "2", "4"):
        got = line(early, "WIN", combination)
        assert got["t20_odds"] is not None, combination
        assert (got["tfinal_odds"], got["move_t20_tfinal_pct"]) == (None, None), combination
    at_t2 = race_of(build(jst(14, 59)), "TOK", 11)
    for combination, want in {"7": (3.0, -16.7), "4": (23.0, 15.0), "3": (7.5, 25.0)}.items():
        got = line(at_t2, "WIN", combination)
        assert (got["tfinal_odds"], got["move_t20_tfinal_pct"]) == want, combination


def test_t20_references_in_every_pool():
    """t20_odds (#499, #819): the latest row at or before post - 20 min (null when that row is
    unpriced, while now is before it, and without a post time), on the low figure of a ranged
    pool, in every pool of the board. Page clock = capture time on these rows. #1103 moved this
    test's t11_odds / t6_odds checks to board/test_feed.py, where T-11 and T-6 are the boards
    stamped at post - 11 and post - 6: these rows, each line on a clock of its own, do not make
    one stamped board."""
    r11, r12, r13 = rid("TOK", 11), rid("TOK", 12), rid("TOK", 13)
    # race 11: post 15:01, T-11 14:50, T-6 14:55; race 12: post 14:31, T-11 14:20, T-6 14:25
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC), 12: jst(14, 31).astimezone(UTC)})
    seven = [
        (jst(7, 5), 4.1),
        (jst(14, 40), 3.6),
        (jst(14, 49), 3.4),
        (jst(14, 50), 3.3),  # exactly post - 11 in race 11: used
        (jst(14, 52), 3.1),
        (jst(14, 55), 2.9),  # exactly post - 6 in race 11: used
        (jst(14, 55, 30), 2.8),  # after post - 6: not used
        (jst(15, 5), 2.7),  # after the post
    ]
    rows = []
    for race in (r11, r12, r13):  # the same prices, three post times (race 13 has none)
        rows += [price(race, "WIN", "7", odds, at) for at, odds in seven]
    rows += [
        price(r12, "WIN", "7", 4.4, jst(14, 23)),  # race 12: between its T-11 and T-6
        price(r11, "WIN", "3", 6.0, jst(14, 45)),
        price(r11, "WIN", "3", 6.5, jst(14, 50, 1)),  # one second after post - 11
        price(r11, "WIN", "3", 7.0, jst(14, 54)),
        price(r11, "WIN", "3", 7.7, jst(14, 58)),
        price(r11, "WIN", "5", 10.0, jst(13, 0)),
        price(r11, "WIN", "5", None, jst(14, 49)),  # scratched by T-11: an unpriced reference
        price(r11, "WIN", "9", 11.0, jst(14, 51)),  # first seen after post - 11
        price(r11, "WIN", "9", 12.5, jst(14, 59)),
        price(r11, "PLACE", "7", 1.5, jst(14, 40), odds_hi=2.0),
        price(r11, "PLACE", "7", 1.3, jst(14, 50), odds_hi=2.4),  # the low figure
        price(r11, "PLACE", "7", 1.2, jst(14, 54, 59), odds_hi=2.6),
        price(r11, "QUINELLA", "3,7", 12.0, jst(14, 30)),
        price(r11, "QUINELLA", "3,7", 10.5, jst(14, 53)),
        price(r11, "QUINELLA_PLACE", "3,7", 4.1, jst(14, 48), odds_hi=5.0),
        price(r11, "QUINELLA_PLACE", "3,7", 3.8, jst(14, 56), odds_hi=4.6),
    ]
    write_log("TOK", rows)

    board = build(jst(15, 10))
    race11, race12, race13 = (race_of(board, "TOK", no) for no in (11, 12, 13))
    # (pool, combination): t20_odds
    expected = {
        ("WIN", "7"): 3.6,
        ("WIN", "3"): None,
        ("WIN", "5"): 10.0,
        ("WIN", "9"): None,
        ("PLACE", "7"): 1.5,
        ("QUINELLA", "3,7"): 12.0,
        ("QUINELLA_PLACE", "3,7"): None,
    }
    for (pool, combination), want in expected.items():
        got = line(race11, pool, combination)
        assert got["t20_odds"] == want, (pool, combination)
        assert not OLD_KEYS & set(got), got
    # race 12's earlier post: T-20 is the 07:05 row
    assert line(race12, "WIN", "7")["t20_odds"] == 4.1
    # no post time: no references
    got = line(race13, "WIN", "7")
    assert (got["t20_odds"], got["t11_odds"], got["t6_odds"], got["tfinal_odds"]) == (None,) * 4
    # the final reference and the current odds are as before
    assert (line(race11, "WIN", "7")["tfinal_odds"], line(race11, "WIN", "7")["odds"]) == (2.8, 2.7)
    json.dumps(board)

    # T-20 is there from post - 20 on (prices captured after now are not on the board)
    for now in (jst(14, 45), jst(14, 50), jst(14, 55)):  # WIN 3 is first captured at 14:45
        race_now = race_of(build(now), "TOK", 11)
        for combination in ("7", "3"):
            got = line(race_now, "WIN", combination)
            assert got["t20_odds"] == expected[("WIN", combination)], (now, combination)
    early = line(race_of(build(jst(14, 40, 59)), "TOK", 11), "WIN", "7")
    assert early["t20_odds"] is None, early


# ---------------------------------------------------------------- the page clock (#819)

REFS = {20: "t20_odds", 11: "t11_odds", 6: "t6_odds"}  # and tfinal_odds at final_min
STAMPED = (11, 6)  # #1103: the references taken by their stamp


def page_clock(row: dict) -> datetime:
    """A row's page clock: its source_update_utc, else its snapshot_utc."""
    clock = row.get("source_update_utc")
    return instant(clock if clock is not None else row["snapshot_utc"])


def ref_reference(rows: list[dict], key: tuple, cutoff: datetime | None, now: datetime):
    """The reference of one line from first principles: null before the cutoff (or without one);
    else the latest row (capture order) captured by now whose page clock is at or before it, its
    odds when priced."""
    if cutoff is None or now < cutoff:
        return None
    mine = sorted(
        (r for r in rows if (r["race_id"], r["pool"], r["combination"]) == key),
        key=lambda r: instant(r["snapshot_utc"]),
    )
    before = [r for r in mine if instant(r["snapshot_utc"]) <= now and page_clock(r) <= cutoff]
    return before[-1]["odds"] if before else None


def minute(t: datetime) -> datetime:
    return t.replace(second=0, microsecond=0)


def ref_stamped(rows: list[dict], key: tuple, post: datetime, k: int, now: datetime):
    """#1103's T-k reference of one line from first principles, on rows whose captures share one
    stamp: null until a row of the race whose page clock floors to the minute of post - k is
    captured by now; then the latest row of the line (capture order) captured by now whose page
    clock, floored to the minute, is at or before post - k, its odds when priced."""
    stamp = minute(post - timedelta(minutes=k))
    race = [r for r in rows if r["race_id"] == key[0] and instant(r["snapshot_utc"]) <= now]
    if not any(minute(page_clock(r)) == stamp for r in race):
        return None
    mine = sorted(
        (r for r in race if (r["pool"], r["combination"]) == key[1:]),
        key=lambda r: instant(r["snapshot_utc"]),
    )
    before = [r for r in mine if minute(page_clock(r)) <= stamp]
    return before[-1]["odds"] if before else None


def ref_move(current, reference) -> float | None:
    if current is None or reference is None:
        return None
    return round((current / reference - 1) * 100, 1)


def check_references(
    board: dict, rows: list[dict], posts: dict, now: datetime, final_min: int, stamped=STAMPED
):
    """Every line's four references and both moves against the first-principles reference; the
    `stamped` ones (T-11 and T-6 by default, #1103) by their stamp, the others by page clock. With
    `stamped=()` T-11 and T-6 are not checked (rows that do not make one stamped board)."""
    checked = 0
    for (venue, no), post in posts.items():
        race = race_of(board, venue, no)
        assert race["final_min"] == final_min, race["final_min"]
        for pool, body in race["pools"].items():
            for got in body["rows"]:
                key = (rid(venue, no), pool, got["combination"])
                assert not OLD_KEYS & set(got), (key, sorted(got))
                cutoffs = {20: "t20_odds", final_min: "tfinal_odds"}
                want = {
                    field: ref_reference(rows, key, post - timedelta(minutes=k), now)
                    for k, field in cutoffs.items()
                }
                for k in stamped:
                    want[REFS[k]] = ref_stamped(rows, key, post, k, now)
                for field, value in want.items():
                    assert got[field] == value, (now, key, field, got[field], value)
                current = got["odds"]
                assert current is not None, (now, key)  # every line here is priced
                assert got["move_t20_pct"] == ref_move(current, want["t20_odds"]), (now, key)
                assert got["move_t20_tfinal_pct"] == ref_move(
                    want["tfinal_odds"], want["t20_odds"]
                ), (now, key)
                checked += 1
    return checked


# combination: rows (odds, capture, page clock) around a cutoff c, in seconds from c; the page
# clock is ABSENT (no key) or NO_CLOCK (null) when the row has none. The reference wanted by the
# page clock, and the one a capture-time rule would give.
CLOCK_CASES = {
    "1": ([(5.0, -300, -310), (4.0, -30, -40), (3.0, 60, 50)], 4.0, 4.0),
    "2": ([(6.0, -200, -210), (7.0, -20, 20)], 6.0, 7.0),  # captured before c, page after it
    "3": ([(8.0, -200, -210), (9.0, 40, -5)], 9.0, 8.0),  # captured after c, page before it
    "4": ([(10.0, -100, ABSENT), (11.0, 0, ABSENT), (12.0, 1, ABSENT)], 11.0, 11.0),
    "5": ([(13.0, -100, NO_CLOCK), (14.0, 1, NO_CLOCK)], 13.0, 13.0),
    "6": ([(15.0, -100, -100), (16.0, 30, 0)], 16.0, 15.0),  # the page clock exactly at c
    "7": ([(17.0, -10, 10)], None, 17.0),  # its only row's page is after c
    "8": ([(18.0, -100, ABSENT), (19.0, -50, 30)], 18.0, 19.0),  # no clock, then a later page
}


def test_t20_and_final_references_pick_the_latest_row_by_page_clock():
    """T-20 and the final reference (post - 2 as shipped) are the latest row whose page clock is
    at or before post - k: a row captured before post - k whose page clock is after it is not
    picked, a row captured after post - k whose page clock is before it is (once captured by now),
    and a row without a page clock (no key, or null) falls back to its capture time. Race no. 1
    and 4 put the clock cases at post - 20 and 2; both references of every line, and both moves,
    are checked against the first-principles reference at several nows. (#1103: T-11 and T-6 are
    the stamped boards, board/test_feed.py; these rows, each line on a clock of its own, make no
    stamped board, so races 2 and 3 of #819's version are gone.)"""
    post = jst(15, 1)
    ks = {1: 20, 4: 2}  # race no -> the cutoff its cases sit at
    write_sidecar("TOK", {no: post.astimezone(UTC) for no in ks})
    rows = []
    for no, k in ks.items():
        cut = post - timedelta(minutes=k)
        for combination, (cases, _, _) in CLOCK_CASES.items():
            for odds, snap_s, clock_s in cases:
                at = cut + timedelta(seconds=snap_s)
                clock = (
                    clock_s if clock_s in (ABSENT, NO_CLOCK) else cut + timedelta(seconds=clock_s)
                )
                rows.append(price(rid("TOK", no), "WIN", combination, odds, at, clock=clock))
        # a ranged pool reads its low figure by the same rule
        rows.append(price(rid("TOK", no), "PLACE", "1", 1.8, cut - timedelta(seconds=90),
                          odds_hi=2.4, clock=cut - timedelta(seconds=95)))  # fmt: skip
        rows.append(price(rid("TOK", no), "PLACE", "1", 1.5, cut - timedelta(seconds=20),
                          odds_hi=2.0, clock=cut + timedelta(seconds=15)))  # fmt: skip
        rows.append(price(rid("TOK", no), "WIN", "9", 50.0, jst(9, 0)))  # on the board all day
    write_log("TOK", rows)
    posts = {("TOK", no): post for no in ks}
    field = {20: "t20_odds", 11: "t11_odds", 6: "t6_odds", 2: "tfinal_odds"}

    board = build(jst(15, 10))
    told = 0
    for no, k in ks.items():
        race = race_of(board, "TOK", no)
        for combination, (_, by_clock, by_capture) in CLOCK_CASES.items():
            got = line(race, "WIN", combination)[field[k]]
            assert got == by_clock, (no, k, combination, got, by_clock)
            told += by_clock != by_capture
        assert line(race, "PLACE", "1")[field[k]] == 1.8, (no, k)  # not the 1.5 page after c
    assert told == 2 * 5  # cases 2, 3, 6, 7 and 8 tell the page clock from the capture time
    assert check_references(board, rows, posts, jst(15, 10), 2, stamped=()) == 2 * 10

    # before each cutoff its reference is null; after it, a late-captured row whose page clock is
    # before the cutoff fills it once captured (case 3 at c + 40 s)
    for no, k in ks.items():
        cut = post - timedelta(minutes=k)
        for now in (cut - timedelta(seconds=1), cut, cut + timedelta(seconds=30),
                    cut + timedelta(seconds=45)):  # fmt: skip
            board_now = build(now)
            # every race is on the board; this one with all ten of its lines
            assert check_references(board_now, rows, posts, now, 2, stamped=()) >= 10 + 1, (
                no,
                now,
            )
            race = race_of(board_now, "TOK", no)
            three = line(race, "WIN", "3")[field[k]]
            assert three == (None if now < cut else 8.0 if now < cut + timedelta(seconds=40)
                             else 9.0), (no, now, three)  # fmt: skip


@pytest.mark.parametrize("final_min", [5, 1, 2])
def test_the_final_reference_follows_decision_yaml(request, tmp_path, final_min):
    """`final_min` is decision.yaml's primary_min (2 as shipped), read from the config: with
    another value every race carries it, and `tfinal_odds` is the row at post - final_min (its
    gating and its move follow); T-20, T-11 and T-6 do not move. (#1103: T-11 and T-6 are the
    boards stamped post - 11 and post - 6, the page clock floored to the minute: the 14:55:30 page
    is the board stamped 14:55, so T-6 reads it.)"""
    use_primary_min(request, tmp_path, final_min)
    post, r11 = jst(15, 1), rid("TOK", 11)
    write_sidecar("TOK", {11: post.astimezone(UTC), 12: jst(16, 1).astimezone(UTC)})
    # minutes before the post of each capture, every one with its own odds
    offsets = (25, 20, 15, 11, 8, 6, 5.5, 5, 3, 2, 1.5, 1, 0.5)
    rows = []
    for i, m in enumerate(offsets):
        at = post - timedelta(seconds=round(m * 60))
        rows.append(price(r11, "WIN", "1", round(30.0 - 1.5 * i, 2), at))
        rows.append(price(r11, "PLACE", "1", round(9.0 - 0.5 * i, 2), at, odds_hi=12.0))
    rows.append(price(rid("TOK", 12), "WIN", "1", 4.0, jst(14, 0)))  # a race far from its post
    write_log("TOK", rows)
    posts = {("TOK", 11): post, ("TOK", 12): jst(16, 1)}

    def at_or_before(minutes: float) -> float:
        """The WIN odds of the last capture at or before post - minutes, from the offsets."""
        i = max(j for j, m in enumerate(offsets) if m >= minutes)
        return round(30.0 - 1.5 * i, 2)

    def stamped(k: int) -> float:
        """#1103: the WIN odds of the last capture whose stamp (its time floored to the minute)
        is at or before post - k."""
        cut = post - timedelta(minutes=k)
        i = max(j for j, m in enumerate(offsets) if minute(post - timedelta(minutes=m)) <= cut)
        return round(30.0 - 1.5 * i, 2)

    assert stamped(11) == at_or_before(11) and stamped(6) != at_or_before(6)  # the 5.5 page

    board = build(jst(15, 10))
    assert check_references(board, rows, posts, jst(15, 10), final_min) == 3
    win = line(race_of(board, "TOK", 11), "WIN", "1")
    assert win["tfinal_odds"] == at_or_before(final_min), (final_min, win)
    want = (at_or_before(20), stamped(11), stamped(6))
    assert (win["t20_odds"], win["t11_odds"], win["t6_odds"]) == want, win
    if final_min != 2:  # not the shipped T-2 reference
        assert win["tfinal_odds"] != at_or_before(2), win
    want_move = round((at_or_before(final_min) / at_or_before(20) - 1) * 100, 1)
    assert win["move_t20_tfinal_pct"] == want_move, win

    cut = post - timedelta(minutes=final_min)
    before = line(race_of(build(cut - timedelta(seconds=1)), "TOK", 11), "WIN", "1")
    assert (before["tfinal_odds"], before["move_t20_tfinal_pct"]) == (None, None), before
    assert before["t6_odds"] == stamped(6), before  # T-6 has passed for every final_min here
    at_cut = line(race_of(build(cut), "TOK", 11), "WIN", "1")
    assert at_cut["tfinal_odds"] == at_or_before(final_min), at_cut


# ---------------------------------------------------------------- pools


def test_ranged_pools_move_on_the_low_figure_and_carry_both():
    race = rid("TOK", 11)
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC)})
    rows = [
        price(race, "PLACE", "7", 1.5, jst(7, 5), odds_hi=2.0),
        price(race, "PLACE", "7", 1.3, jst(14, 40), odds_hi=1.8),
        price(race, "PLACE", "7", 1.2, jst(14, 55), odds_hi=1.9),
        price(race, "QUINELLA_PLACE", "3,7", 4.0, jst(7, 5), odds_hi=5.5),
        price(race, "QUINELLA_PLACE", "3,7", 3.0, jst(14, 40), odds_hi=4.2),
        price(race, "QUINELLA_PLACE", "3,7", 2.7, jst(14, 55), odds_hi=4.6),
        price(race, "WIN", "7", 3.4, jst(14, 55)),
    ]
    write_log("TOK", rows)
    board = race_of(build(jst(14, 58)), "TOK", 11)

    # pool, combination: (odds, odds_hi, morning_odds, move_morning, t20_odds, move_t20)
    expected = {
        ("PLACE", "7"): (1.2, 1.9, 1.5, -20.0, 1.3, -7.7),
        ("QUINELLA_PLACE", "3,7"): (2.7, 4.6, 4.0, -32.5, 3.0, -10.0),
    }
    for (pool, combination), want in expected.items():
        got = line(board, pool, combination)
        assert (
            got["odds"],
            got["odds_hi"],
            got["morning_odds"],
            got["move_morning_pct"],
            got["t20_odds"],
            got["move_t20_pct"],
        ) == want, (pool, combination)
    assert line(board, "WIN", "7")["odds_hi"] is None


def test_a_scratched_runner_has_status_and_no_move():
    race = rid("TOK", 11)
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC)})
    rows = [
        price(race, "WIN", "5", 12.0, jst(7, 5)),
        price(race, "WIN", "7", 4.1, jst(7, 5)),
        price(race, "PLACE", "5", 3.0, jst(7, 5), odds_hi=4.5),
        price(race, "WIN", "5", 10.0, jst(14, 40)),
        price(race, "WIN", "7", 3.6, jst(14, 40)),
        price(race, "PLACE", "5", 2.8, jst(14, 40), odds_hi=4.0),
        price(race, "WIN", "5", None, jst(14, 55)),
        price(race, "PLACE", "5", None, jst(14, 55)),
        price(race, "WIN", "7", 3.4, jst(14, 55)),
    ]
    write_log("TOK", rows)
    board = race_of(build(jst(14, 58)), "TOK", 11)

    for pool in ("WIN", "PLACE"):
        scratched = line(board, pool, "5")
        assert scratched["status"] == "SCR", pool
        assert scratched["odds"] is None, pool
        assert scratched["move_morning_pct"] is None, pool
        assert scratched["move_t20_pct"] is None, pool
    runner = line(board, "WIN", "7")
    assert runner["status"] != "SCR"
    assert (runner["move_morning_pct"], runner["move_t20_pct"]) == (-17.1, -5.6)


def test_a_scratch_carries_onto_the_runners_combinations():
    """Ruling (PR #166): once a runner's current WIN or PLACE row is 'SCR', every combination of
    that race containing the runner number is 'SCR' with no odds and no move, even when the pair
    pool stops listing it; combinations without the runner (10,11 when 1 is out) move as usual."""
    r11, r12 = rid("TOK", 11), rid("TOK", 12)
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC), 12: jst(15, 31).astimezone(UTC)})
    # pool, combination: figures at 07:05 (morning), 14:40 (pre-T-20), 14:55 (None: not listed)
    prices = {
        ("WIN", "1"): ((3.0,), (2.8,), "SCR"),
        ("WIN", "2"): ((5.0,), (5.5,), (4.0,)),
        ("QUINELLA", "1,2"): ((10.0,), (9.0,), None),
        ("QUINELLA", "1,10"): ((50.0,), None, None),
        ("QUINELLA", "1,11"): ((150.0,), (140.0,), None),
        ("QUINELLA", "2,3"): ((20.0,), (18.0,), (16.0,)),
        ("QUINELLA", "2,10"): ((60.0,), (55.0,), (66.0,)),
        ("QUINELLA", "10,11"): ((200.0,), (180.0,), (160.0,)),
        ("QUINELLA_PLACE", "1,3"): ((4.0, 5.0), (3.5, 4.5), None),
        ("QUINELLA_PLACE", "2,3"): ((6.0, 7.0), (5.0, 6.0), (4.5, 5.5)),
    }
    rows = []
    for (pool, combination), captures in prices.items():
        for at, figures in zip((jst(7, 5), jst(14, 40), jst(14, 55)), captures, strict=True):
            if figures == "SCR":
                rows.append(price(r11, pool, combination, None, at))
            elif figures is not None:
                hi = figures[1] if len(figures) > 1 else None
                rows.append(price(r11, pool, combination, figures[0], at, odds_hi=hi))
    # race 12: its runner 1 runs, so its pairs are untouched by race 11's scratch
    rows += [
        price(r12, "WIN", "1", 3.0, jst(7, 5)),
        price(r12, "QUINELLA", "1,2", 10.0, jst(7, 5)),
        price(r12, "WIN", "1", 2.5, jst(14, 55)),
        price(r12, "QUINELLA", "1,2", 8.0, jst(14, 55)),
    ]
    write_log("TOK", rows)

    board = build(jst(14, 58))
    race11 = race_of(board, "TOK", 11)

    # scratched: (pool, combination): (morning_odds, t20_odds), kept for the record
    scratched = {
        ("WIN", "1"): (3.0, 2.8),
        ("QUINELLA", "1,2"): (10.0, 9.0),
        ("QUINELLA", "1,10"): (50.0, 50.0),
        ("QUINELLA", "1,11"): (150.0, 140.0),
        ("QUINELLA_PLACE", "1,3"): (4.0, 3.5),
    }
    for (pool, combination), (morning, t20) in scratched.items():
        got = line(race11, pool, combination)
        assert got["status"] == "SCR", (pool, combination)
        assert (got["odds"], got["odds_hi"]) == (None, None), (pool, combination)
        assert (got["move_morning_pct"], got["move_t20_pct"]) == (None, None), (pool, combination)
        assert (got["morning_odds"], got["t20_odds"]) == (morning, t20), (pool, combination)

    # running: (pool, combination): (odds, odds_hi, move_morning_pct, move_t20_pct)
    running = {
        ("WIN", "2"): (4.0, None, -20.0, -27.3),
        ("QUINELLA", "2,3"): (16.0, None, -20.0, -11.1),
        ("QUINELLA", "2,10"): (66.0, None, 10.0, 20.0),
        ("QUINELLA", "10,11"): (160.0, None, -20.0, -11.1),
        ("QUINELLA_PLACE", "2,3"): (4.5, 5.5, -25.0, -10.0),
    }
    for (pool, combination), want in running.items():
        got = line(race11, pool, combination)
        assert got["status"] != "SCR", (pool, combination)
        assert (
            got["odds"],
            got["odds_hi"],
            got["move_morning_pct"],
            got["move_t20_pct"],
        ) == want, (pool, combination)

    race12 = race_of(board, "TOK", 12)
    for pool, combination, odds, move in (
        ("WIN", "1", 2.5, -16.7),
        ("QUINELLA", "1,2", 8.0, -20.0),
    ):
        got = line(race12, pool, combination)
        assert got["status"] != "SCR", (pool, combination)
        assert (got["odds"], got["move_morning_pct"]) == (odds, move), (pool, combination)

    # before the scratch is captured, runner 1's pairs are priced and move
    before = line(race_of(build(jst(14, 50)), "TOK", 11), "QUINELLA", "1,2")
    assert before["status"] != "SCR"
    assert (before["odds"], before["move_morning_pct"]) == (9.0, -10.0)


def test_pool_investment_is_the_latest_total():
    r11, r12 = rid("TOK", 11), rid("TOK", 12)
    rows = [
        total(r11, "WIN", 1_000_000, jst(7, 5)),
        price(r11, "WIN", "7", 4.1, jst(7, 5)),
        total(r11, "PLACE", 3_210_000, jst(14, 55)),  # newest PLACE total, written first
        total(r11, "WIN", 5_000_000, jst(14, 40)),
        total(r11, "PLACE", 900_000, jst(14, 40)),
        price(r11, "PLACE", "7", 1.3, jst(14, 40), odds_hi=1.8),
        price(r11, "QUINELLA_PLACE", "3,7", 3.0, jst(14, 40), odds_hi=4.2),
        total(r11, "WIN", 8_123_400, jst(14, 50)),
        total(r11, "WIN", None, jst(14, 56)),  # a total row without a figure
        price(r11, "WIN", "7", 3.4, jst(14, 56)),
        total(r12, "WIN", 2_500_000, jst(14, 50)),
        price(r12, "WIN", "1", 2.5, jst(14, 50)),
    ]
    write_log("TOK", rows)
    board = build(jst(14, 58))
    race11, race12 = race_of(board, "TOK", 11), race_of(board, "TOK", 12)

    assert race11["pools"]["WIN"]["investment"] == 8_123_400
    assert race11["pools"]["PLACE"]["investment"] == 3_210_000
    assert race11["pools"]["QUINELLA_PLACE"]["investment"] is None
    assert race12["pools"]["WIN"]["investment"] == 2_500_000
    for race in (race11, race12):
        for pool in race["pools"].values():
            assert POOL not in [r["combination"] for r in pool["rows"]]


# ---------------------------------------------------------------- post times


def test_post_times_fall_back_to_the_hktrack_card():
    day = date(2026, 11, 22)  # a copied HKTrack day: no sidecar for KYO
    write_card("KYO", {1: "2026-11-22T10:05:00+09:00", 11: "2026-11-22T15:25:00+09:00"}, day)
    # TOK has both: the sidecar wins over the card
    write_card("TOK", {11: "2026-11-22T15:45:00+09:00"}, day)
    write_sidecar("TOK", {11: jst(15, 1, day=day).astimezone(UTC)}, day)
    rows = {"KYO": [], "TOK": []}
    for venue in rows:
        for no in (1, 11, 12):
            race = rid(venue, no, day)
            rows[venue] += [
                price(race, "WIN", "7", 4.1, jst(7, 5, day=day)),
                price(race, "WIN", "7", 3.9, jst(14, 40, day=day)),
                price(race, "WIN", "7", 3.6, jst(15, 0, day=day)),
                price(race, "WIN", "7", 3.4, jst(15, 20, day=day)),
            ]
        write_log(venue, rows[venue], day)

    board = build(jst(15, 22, day=day), day=day)

    kyo11 = race_of(board, "KYO", 11)
    assert instant(kyo11["post_utc"]) == datetime(2026, 11, 22, 6, 25, tzinfo=UTC)
    assert instant(race_of(board, "KYO", 1)["post_utc"]) == datetime(2026, 11, 22, 1, 5, tzinfo=UTC)
    assert race_of(board, "KYO", 12)["post_utc"] is None
    # card post 15:25 JST: post - 20 is 15:05, so the 15:00 capture is the reference
    seven = line(kyo11, "WIN", "7")
    assert (seven["t20_odds"], seven["move_t20_pct"]) == (3.6, -5.6)
    assert line(race_of(board, "KYO", 12), "WIN", "7")["t20_odds"] is None

    tok11 = race_of(board, "TOK", 11)
    assert instant(tok11["post_utc"]) == datetime(2026, 11, 22, 6, 1, tzinfo=UTC)
    seven = line(tok11, "WIN", "7")  # sidecar post 15:01: post - 20 is 14:41
    assert (seven["t20_odds"], seven["move_t20_pct"]) == (3.9, -12.8)
    assert race_of(board, "TOK", 1)["post_utc"] is None  # the sidecar has no race 1


# ---------------------------------------------------------------- no probability or bet


_FORBIDDEN_TOKENS = {"p", "ev", "fair", "bet", "bets", "stake", "stakes", "prob", "kelly"}
_FORBIDDEN_PARTS = ("prob", "fair", "stake", "bet", "kelly", "expected_value")


def _forbidden(key: str) -> bool:
    lowered = key.lower()
    tokens = set(lowered.replace("-", "_").split("_"))
    return (
        lowered.startswith("p_")
        or bool(tokens & _FORBIDDEN_TOKENS)
        or any(part in lowered for part in _FORBIDDEN_PARTS)
    )


def test_the_feed_has_no_probability_or_bet_fields():
    assert _forbidden("p_win") and _forbidden("ev") and _forbidden("fair_odds")
    assert _forbidden("bet_flag") and _forbidden("stake") and _forbidden("win_prob")
    assert not any(_forbidden(k) for k in ROW_KEYS | RACE_KEYS | {"venue", "investment"})

    race = rid("TOK", 11)
    write_sidecar("TOK", {11: jst(15, 1).astimezone(UTC)})
    rows = [
        total(race, "WIN", 1_000_000, jst(7, 5)),
        price(race, "WIN", "7", 4.1, jst(7, 5)),
        price(race, "WIN", "5", 12.0, jst(7, 5)),
        price(race, "PLACE", "7", 1.5, jst(7, 5), odds_hi=2.0),
        price(race, "QUINELLA_PLACE", "5,7", 9.0, jst(7, 5), odds_hi=12.0),
        price(race, "WIN", "7", 3.6, jst(14, 40)),
        price(race, "WIN", "5", None, jst(14, 55)),
        price(race, "WIN", "7", 3.4, jst(14, 55)),
        total(race, "WIN", 8_000_000, jst(14, 55)),
    ]
    write_log("TOK", rows)
    write_log("KYO", [price(rid("KYO", 1), "WIN", "1", 2.0, jst(9, 0))])
    board = build(jst(14, 58))

    keys = set(walk_keys(board))
    assert ROW_KEYS <= keys  # the walk reaches the rows
    assert sorted(k for k in keys if _forbidden(k)) == []
