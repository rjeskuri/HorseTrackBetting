"""/best's T-11 and T-6 boards by their stamp, and each race's decision moment (ticket #1103).

Contract pinned here for `horsetrack.countries.japan.board.best_bets.build_best_bets` (on top of
test_best_bets.py's):
- At T-11 and T-6 (`checkpoint_for`, unchanged) the race's board is
  `snapshot.live_checkpoint_by_stamp`'s (page clock floored to the minute). #1141 (one
  availability rule, replacing #1103's wait for the stamped page): the latest page stamped at or
  before floor(post - k) fetched by now; until the page stamped post - k is fetched, or when it
  never appears, the latest older page fetched, never a page stamped after post - k.
- The payload carries the decision moment of its race: `board_stamp_utc` (ISO UTC, the stamp of
  the page used), `board_ready_utc` (ISO UTC, that page's first fetch) and `decision_moment`, the
  text "T-<k> board (stamped HH:MM) ready at HH:MM:SS" in Japan time (e.g. "T-6 board (stamped
  10:54) ready at 10:55:45", or "stamped 10:53" while the 10:54 page is not in); all three null
  only while no page stamped by post - k is fetched (`decision_moment` may then say it is
  awaited, never "ready at").
- Every `plans` entry at T-11 or T-6 carries the same three keys for its own race and its own
  checkpoint.
- The final checkpoint is unchanged (test_best_bets.py).

Everything is synthetic (best_bets_fakes.py's boards, rows and nowcast); the expected bets are
fx.TICKETS's, worked out by hand there; stamps, fetch times and texts are written here.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from horsetrack.core import paths
from horsetrack.countries.japan import odds_log

# isort: split
import best_bets_fakes as fx
from shadow_fakes import Race, SyntheticDay, capture_rows, log_path

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
VENUE = "HAN"
POSTS = {1: fx.jst(11, 0), 2: fx.jst(11, 4)}
# each race's pages, one stamped each minute, fetched lag s after it (45-110 s, in stamp order):
# {race: {stamp minute (JST, 10:mm): (board, lag)}}
PAGES = {
    1: {46: ("A", 70), 47: ("B", 88), 48: ("A", 51), 49: ("B", 79), 50: ("A", 95),
        51: ("B", 110), 52: ("A", 62), 53: ("B", 45), 54: ("A", 105), 55: ("B", 60),
        56: ("A", 75), 57: ("B", 90), 58: ("A", 52)},
    2: {50: ("B", 50), 51: ("A", 57), 52: ("B", 64), 53: ("A", 71), 54: ("B", 78),
        55: ("A", 50), 56: ("B", 57), 57: ("A", 64), 58: ("B", 71), 59: ("A", 78)},
}  # fmt: skip
SKIP_VENUE = "KOK"
SKIP_POST = fx.jst(12, 0)
SKIP_MISSING = (49, 54)  # 11:49 (T-11) and 11:54 (T-6): pages never seen


def stamp_of(minute: int, hour: int = 10) -> datetime:
    return fx.jst(hour, minute)


def ready_of(no: int, k: int) -> tuple[datetime, datetime, str]:
    """(stamp, first fetch, board) of race `no`'s page stamped post - k."""
    stamp = POSTS[no] - timedelta(minutes=k)
    board, lag = PAGES[no][stamp.astimezone(JST).minute]
    return stamp, stamp + timedelta(seconds=lag), board


def moment(k: int, stamp: datetime, ready: datetime) -> str:
    s, r = stamp.astimezone(JST), ready.astimezone(JST)
    return f"T-{k} board (stamped {s:%H:%M}) ready at {r:%H:%M:%S}"


def write_pages(venue: str, pages: list[tuple[datetime, datetime, int, str]], posts) -> None:
    """(stamp, fetched, race no, board) pages into the venue's log, in fetch order."""
    races = {no: Race(fx.DAY, venue, no, post.astimezone(UTC), fx.BASES["A"])
             for no, post in posts.items()}  # fmt: skip
    SyntheticDay(fx.DAY, list(races.values()))
    for stamp, fetched, no, board in sorted(pages, key=lambda p: p[1]):
        race = Race(fx.DAY, venue, no, races[no].post, fx.BASES[board])
        rows = capture_rows(race, fetched.astimezone(UTC), 1.0)
        for r in rows:
            r["source_update_utc"] = stamp.astimezone(UTC).isoformat()
        odds_log.append_capture(log_path(fx.DAY, venue), rows)


def write_han() -> None:
    pages = []
    for no, table in PAGES.items():
        for minute, (board, lag) in table.items():
            stamp = stamp_of(minute)
            pages.append((stamp, stamp + timedelta(seconds=lag), no, board))
    write_pages(VENUE, pages, POSTS)
    fx.write_live_manifest(5)


def build(venue: str, now: datetime) -> dict:
    from horsetrack.countries.japan.board import best_bets

    return best_bets.build_best_bets(
        fx.DAY,
        venue=venue,
        leaderboard=fx.all_rows(),
        models=fx.make_models(),
        now=lambda: now.astimezone(UTC),
    )


def instant(text) -> datetime | None:
    return None if text is None else datetime.fromisoformat(text).astimezone(UTC)


def check_moment(got: dict, k: int, stamp: datetime | None, ready: datetime | None, where) -> None:
    for key in ("board_stamp_utc", "board_ready_utc", "decision_moment"):
        assert key in got, f"{where}: no {key} in {sorted(got)}"
    if ready is None:
        assert got["board_stamp_utc"] is None and got["board_ready_utc"] is None, (where, got)
        text = got["decision_moment"]
        assert text is None or "ready at" not in text, (where, text)
        return
    assert instant(got["board_stamp_utc"]) == stamp, (where, got["board_stamp_utc"], stamp)
    assert instant(got["board_ready_utc"]) == ready, (where, got["board_ready_utc"], ready)
    assert got["decision_moment"] == moment(k, stamp, ready), (where, got["decision_moment"])


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


def _premises() -> None:
    for no, table in PAGES.items():
        fetched = [stamp_of(m) + timedelta(seconds=lag) for m, (_, lag) in sorted(table.items())]
        assert fetched == sorted(fetched), no
        for k in (11, 6):
            stamp, _, board = ready_of(no, k)
            m = stamp.astimezone(JST).minute
            assert table[m - 1][0] != board != table[m + 1][0], (no, k)  # neighbours differ


_premises()


# ---------------------------------------------------------------- the next race


def latest_page(
    table: dict[int, tuple[str, int]], cutoff: datetime, now: datetime, hour: int = 10
) -> tuple[datetime, datetime, str]:
    """(stamp, first fetch, board) of the latest page of `table` ({minute: (board, lag)})
    stamped at or before `cutoff` and fetched by `now`."""
    seen = [
        (stamp_of(m, hour), stamp_of(m, hour) + timedelta(seconds=lag), board)
        for m, (board, lag) in table.items()
        if stamp_of(m, hour) <= cutoff and stamp_of(m, hour) + timedelta(seconds=lag) <= now
    ]
    assert seen, (cutoff, now)
    return max(seen)


# (now, checkpoint, race 1's board at it): #1141, the latest page stamped by post - k fetched
TIMELINE = [
    (fx.jst(10, 49, 30), 11, "A"),  # post - 10:30; 10:49's page comes at 10:50:19: 10:48's (A)
    (fx.jst(10, 50, 18), 11, "A"),  # still 10:48's
    (fx.jst(10, 50, 19), 11, "B"),  # the page stamped 10:49, at its fetch
    (fx.jst(10, 53, 30), 11, "B"),  # pages stamped 10:50-10:53 fetched since: not T-11
    (fx.jst(10, 54, 0), 6, "B"),  # post - 6: 10:53's page (B, fetched 10:53:45)
    (fx.jst(10, 55, 44), 6, "B"),  # 10:54's comes at 10:55:45
    (fx.jst(10, 55, 45), 6, "A"),
    (fx.jst(10, 57, 59), 6, "A"),  # 10:55 and 10:56 (B, A) fetched since: still the 10:54 page
]


def test_the_next_race_is_read_on_its_stamped_board_with_its_decision_moment():
    write_han()
    for now, k, board in TIMELINE:
        got = build(VENUE, now)
        where = f"HAN 1 at {now.astimezone(JST):%H:%M:%S}"
        assert got["race"]["race_no"] == 1, where
        assert (got["checkpoint_min"], got["frozen"]) == (k, False), where
        assert got["measured_at"] == f"T-{k}", where
        fx.check_bets(got["best_bets"], board, k, where)
        stamp, ready, page = latest_page(PAGES[1], POSTS[1] - timedelta(minutes=k), now)
        assert page == board and now >= ready, (where, page)  # the table agrees with the pages
        assert got["board_capture_utc"] is not None, where
        check_moment(got, k, stamp, ready, where)


def test_each_upcoming_race_carries_its_own_decision_moment():
    """At 10:55:45 race 1 is at T-6 (its page stamped 10:54, fetched 10:55:45) and race 2 at T-11
    (stamped 10:53, fetched 10:54:11); at 10:53:30 race 2's T-11 page is not fetched yet, so its
    moment is its page stamped 10:52 (fetched 10:53:04); at 10:54:30 race 1's T-6 page is not, so
    its moment is its page stamped 10:53 (fetched 10:53:45) (#1141)."""
    write_han()
    for now, want in (
        (fx.jst(10, 55, 45), {1: (6, 54), 2: (11, 53)}),
        (fx.jst(10, 53, 30), {1: (11, 49), 2: (11, 52)}),
        (fx.jst(10, 54, 30), {1: (6, 53), 2: (11, 53)}),
    ):
        got = build(VENUE, now)
        entries = {e["race_no"]: e for e in got["plans"]}
        assert set(entries) == set(want), (now, sorted(entries))
        for no, (k, minute) in want.items():
            where = f"HAN {no} at {now.astimezone(JST):%H:%M:%S}"
            entry = entries[no]
            assert entry["checkpoint_min"] == k, (where, entry["checkpoint_min"])
            stamp, first, _ = latest_page(PAGES[no], POSTS[no] - timedelta(minutes=k), now)
            assert stamp == stamp_of(minute), (where, stamp)  # the table agrees with the pages
            check_moment(entry, k, stamp, first, where)


# ---------------------------------------------------------------- a missing page


def test_a_stamped_page_never_seen_gives_the_board_of_the_page_before():
    """KOK 1's pages stamped 11:49 (T-11) and 11:54 (T-6) never appeared: from post - 11 to
    post - 2 its bets and decision moment are the latest page stamped before them that was
    fetched (11:48, then 11:53), never a later page (#1141; #1103 showed nothing)."""
    pages = []
    for minute in range(42, 59):
        if minute in SKIP_MISSING:
            continue
        stamp = stamp_of(minute, hour=11)
        pages.append((stamp, stamp + timedelta(seconds=75), 1, "A" if minute % 2 else "B"))
    write_pages(SKIP_VENUE, pages, {1: SKIP_POST})
    table = {s.astimezone(JST).minute: (b, 75) for s, _, _, b in pages}
    for now, minute in ((fx.jst(11, 49, 30), 48), (fx.jst(11, 51, 0), 48),
                        (fx.jst(11, 53, 59), 48), (fx.jst(11, 54, 30), 53),
                        (fx.jst(11, 56, 30), 53), (fx.jst(11, 57, 59), 53)):  # fmt: skip
        got = build(SKIP_VENUE, now)
        where = f"KOK 1 at {now.astimezone(JST):%H:%M:%S}"
        k = 11 if now < SKIP_POST - timedelta(minutes=6) else 6
        assert got["race"]["race_no"] == 1 and got["checkpoint_min"] == k, where
        stamp, ready, board = latest_page(table, SKIP_POST - timedelta(minutes=k), now, hour=11)
        assert stamp == stamp_of(minute, hour=11), (where, stamp)  # premise
        fx.check_bets(got["best_bets"], board, k, where)
        assert got["board_capture_utc"] is not None, where
        check_moment(got, k, stamp, ready, where)
