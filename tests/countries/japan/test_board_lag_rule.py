"""Ticket #792: JRA-VAN boards read at their stamp plus the measured lag; checkpoints T-11, T-6.

The owner's decision 3a of 2026-11-29. Contract pinned here
(`horsetrack.countries.japan.board.snapshot`):

- `BoardLag(lag_s, post_close_min)`. `load_board_lag(path=None)` reads the private lag file,
  `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json` by default (its `lag_s` and
  `post_close_min`; the other keys #791 writes are ignored), and raises `BoardLagUnknown`, whose
  message names `horsetrack japan board-lag run`, when the file is missing.
- `board_at(rows, race_id, t, post_utc=post, jravan_lag=lag)`: a row without a fetch time (a
  JRA-VAN row: `fetched_utc` null, or absent) is available at `snapshot_utc + lag_s`, and a row
  stamped fewer than `post_close_min` minutes before the post is on no board before the post (one
  stamped exactly `post_close_min` before it is kept). The post is `board_at`'s `post_utc`. A
  logged row (with a `fetched_utc`) keeps its fetch time and is never post-close. Without
  `jravan_lag`, every read is the one tests/countries/japan/test_snapshot.py pins.
- `history_checkpoint(rows, race_id, *, post_utc, k, lag)`, the board named T-k: the latest
  non-post-close rows stamped at or before post - k min (`board_at` at post - k min + lag_s), None
  when there are none.
- `live_checkpoint(rows, race_id, *, post_utc, k, now)`: among the logged rows fetched by `now`,
  the latest capture whose page clock (`source_update_utc`, else `snapshot_utc`) is at or before
  post - k min.
- availability.yaml carries a `jravan_boards` entry that names the private lag file and holds no
  number (D21: the lag is JRA-VAN-derived).

Every row and every lag value is synthetic and written here; the expected boards are written out
by hand or from the rule above, never read back from the module. HORSETRACK_DATA_DIR points at
tmp_path in every test.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from horsetrack.core import paths
from horsetrack.countries.japan.board import snapshot

UTC = timezone.utc
RACE = "jra:2024-06-02:TOK:11"
OTHER = "jra:2024-06-02:TOK:12"
POST = datetime(2024, 6, 2, 6, 0, tzinfo=UTC)
OTHER_POST = POST + timedelta(minutes=35)
RUNNERS = (1, 2, 3)
LAG_FILE = "jravan-board-lag.json"
COMMAND = "horsetrack japan board-lag run"
AVAILABILITY = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "horsetrack"
    / "countries"
    / "japan"
    / "config"
    / "availability.yaml"
)
_UNSET = object()


def at(hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime(2024, 6, 2, hh, mm, ss, tzinfo=UTC)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


# ---------------------------------------------------------------- JRA-VAN rows


def win_price(stamp: datetime, runner: int) -> float:
    """A WIN price that names its capture: distinct per (stamp minute, runner)."""
    return (runner * 100 + stamp.minute) / 10


def place_price(stamp: datetime, runner: int) -> tuple[float, float]:
    lo = (runner * 100 + stamp.minute) / 50
    return lo, lo + 0.5


def win_total(stamp: datetime) -> float:
    return 1_000_000.0 + 1_000.0 * stamp.minute


def jv_rows(
    stamps,
    *,
    race_id: str = RACE,
    post: datetime = POST,
    row_post=_UNSET,
    fetched_key: bool = True,
    runners=RUNNERS,
) -> list[dict]:
    """One JRA-VAN capture per stamp (WIN and PLACE per runner, the WIN pool total) in the jravan
    day file's shape (`logger.compact.SCHEMA`, as `to_pylist` gives it): the stamp is
    `snapshot_utc` and `fetched_utc` is null, or absent with `fetched_key=False`. `row_post` is the
    rows' own `post_utc` column (default the race's post; None as on a race without a post row)."""
    own_post = post if row_post is _UNSET else row_post
    venue, race_no = race_id.split(":")[2], int(race_id.split(":")[3])
    out = []
    for stamp in stamps:
        base = {
            "race_id": race_id,
            "venue": venue,
            "race_no": race_no,
            "snapshot_utc": stamp,
            "post_utc": own_post,
            "minutes_to_post": (post - stamp).total_seconds() / 60,
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
            "is_final_capture": False,
            "dividend": None,
            "is_refund": None,
        }
        if fetched_key:
            base["fetched_utc"] = None
        for runner in runners:
            out.append(
                base | {"pool": "WIN", "combination": str(runner), "odds": win_price(stamp, runner)}
            )
            lo, hi = place_price(stamp, runner)
            out.append(
                base | {"pool": "PLACE", "combination": str(runner), "odds": lo, "odds_hi": hi}
            )
        out.append(
            base
            | {
                "pool": "WIN",
                "combination": "__pool__",
                "odds": None,
                "investment": win_total(stamp),
            }
        )
    return out


def assert_board_is(board, stamp: datetime | None, *, runners=RUNNERS) -> None:
    """`board` is the JRA-VAN capture stamped `stamp` (None: no board at all)."""
    if stamp is None:
        assert board is None
        return
    assert board is not None, f"expected the {stamp:%H:%M} board, got None"
    assert board.race_id == RACE
    assert board.win == {r: win_price(stamp, r) for r in runners}, f"not the {stamp:%H:%M} board"
    assert board.place == {r: place_price(stamp, r) for r in runners}
    assert board.totals == {"WIN": win_total(stamp)}


def rule_stamp(stamps, t: datetime, lag_s: int, post_close_min: int) -> datetime | None:
    """The ticket's rule, written here: the latest stamp outside post_close_min of the post whose
    stamp + lag_s is at or before t (for t before the post)."""
    kept = [s for s in stamps if POST - s >= timedelta(minutes=post_close_min)]
    seen = [s for s in kept if s + timedelta(seconds=lag_s) <= t]
    return max(seen, default=None)


def probes(start: datetime, stop: datetime, step_s: int):
    t = start
    while t < stop:
        yield t
        t += timedelta(seconds=step_s)


# ---------------------------------------------------------------- logged rows


def iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def logged_capture(
    prices: dict[int, float],
    *,
    fetched: datetime,
    snap: datetime | None = None,
    page_clock=_UNSET,
    race_id: str = RACE,
) -> list[dict]:
    """One logged capture (the odds logger's #21 shape): WIN rows per runner, `fetched_utc` set,
    `snapshot_utc` 30 s before the fetch unless given, `source_update_utc` the page's clock
    (default the snapshot; None as on a page whose clock was not read)."""
    snap = fetched - timedelta(seconds=30) if snap is None else snap
    clock = snap if page_clock is _UNSET else page_clock
    return [
        {
            "snapshot_utc": iso(snap),
            "fetched_utc": iso(fetched),
            "race_id": race_id,
            "pool": "WIN",
            "combination": str(runner),
            "odds": odds,
            "status_raw": "14時55分現在",
            "page_state": None,
            "source_update_utc": iso(clock),
        }
        for runner, odds in prices.items()
    ]


def logged_prices(tag: int) -> dict[int, float]:
    """WIN prices that name logged capture `tag`."""
    return {r: round(1.5 + r + tag / 10, 2) for r in RUNNERS}


# ---------------------------------------------------------------- the lag


def test_a_jravan_row_is_available_at_its_stamp_plus_the_lag():
    # The ticket's example: post 06:00Z, stamps 05:49, 05:54, 05:59, lag 75 s, post_close_min 2.
    stamps = [at(5, 49), at(5, 54), at(5, 59)]
    rows = jv_rows(stamps) + jv_rows([at(5, 50), at(5, 53)], race_id=OTHER, post=OTHER_POST)
    lag = snapshot.BoardLag(lag_s=75, post_close_min=2)

    def read(t):
        return snapshot.board_at(rows, RACE, t, post_utc=POST, jravan_lag=lag)

    assert_board_is(read(at(5, 50, 14)), None)  # 05:49 opens at 05:50:15
    assert_board_is(read(at(5, 50, 15)), at(5, 49))
    assert_board_is(read(at(5, 54)), at(5, 49))  # at its stamp, 05:54 is not yet seen
    assert_board_is(read(at(5, 55)), at(5, 49))  # the example: 05:54 opens at 05:55:15
    assert_board_is(read(at(5, 55, 14)), at(5, 49))
    assert_board_is(read(at(5, 55, 15)), at(5, 54))
    assert_board_is(read(at(5, 59, 59)), at(5, 54))

    # Every lag, with fetched_utc null (jravan day files) or absent: each capture opens at exactly
    # its stamp + lag_s, never a second earlier, in WIN, PLACE and the pool total alike.
    stamps = [at(5, 44), at(5, 49), at(5, 54), at(5, 59)]
    for lag_s in (30, 75, 150, 400):
        lag = snapshot.BoardLag(lag_s=lag_s, post_close_min=2)
        for fetched_key in (True, False):
            rows = jv_rows(stamps, fetched_key=fetched_key) + jv_rows(
                [at(5, 46), at(5, 52)], race_id=OTHER, post=OTHER_POST, fetched_key=fetched_key
            )
            edges = [
                s + timedelta(seconds=lag_s) + timedelta(seconds=d)
                for s in stamps
                for d in (-1, 0, 1)
            ]
            for t in [*edges, *probes(at(5, 40), POST, 11)]:
                if t >= POST:
                    continue
                want = rule_stamp(stamps, t, lag_s, 2)
                got = snapshot.board_at(rows, RACE, t, post_utc=POST, jravan_lag=lag)
                assert_board_is(got, want)


def test_a_row_stamped_inside_post_close_min_is_on_no_board_before_the_post():
    # The ticket's example: 05:59 (T-1) is post-close under post_close_min 2.
    rows = jv_rows([at(5, 49), at(5, 54), at(5, 59)])
    lag = snapshot.BoardLag(lag_s=75, post_close_min=2)
    board = snapshot.board_at(rows, RACE, at(5, 59, 30), post_utc=POST, jravan_lag=lag)
    assert_board_is(board, at(5, 54))

    # A short lag would open 05:59 at 05:59:20, before the post; the rule keeps it off every board
    # until the post. 05:58 is exactly post_close_min (2) before the post and is kept.
    stamps = [at(5, 49), at(5, 54), at(5, 58), at(5, 59)]
    hand = {  # post_close_min -> the board at 05:59:59, written out
        2: at(5, 58),  # only 05:59 is inside 2 min
        7: at(5, 49),  # 05:54 (6 min), 05:58 and 05:59 are inside 7 min
        11: at(5, 49),  # 05:49 is exactly 11 min before the post: kept
        12: None,  # every stamp is inside 12 min
    }
    for post_close_min, want_last in hand.items():
        lag = snapshot.BoardLag(lag_s=20, post_close_min=post_close_min)
        for row_post in (POST, None):  # the post is board_at's post_utc, whatever the rows carry
            rows = jv_rows(stamps, row_post=row_post)

            def read(t, rows=rows, lag=lag):
                return snapshot.board_at(rows, RACE, t, post_utc=POST, jravan_lag=lag)

            assert_board_is(read(at(5, 59, 59)), want_last)
            for t in probes(at(5, 48), POST, 7):
                assert_board_is(read(t), rule_stamp(stamps, t, 20, post_close_min))
            for t in (at(5, 59, 20), at(5, 59, 21), at(5, 59, 40)):
                board = read(t)
                assert board is None or board.win != {r: win_price(at(5, 59), r) for r in RUNNERS}

    lag = snapshot.BoardLag(lag_s=20, post_close_min=2)
    rows = jv_rows(stamps)
    for t, want in ((at(5, 58, 19), at(5, 54)), (at(5, 58, 20), at(5, 58))):  # T-2 kept
        assert_board_is(snapshot.board_at(rows, RACE, t, post_utc=POST, jravan_lag=lag), want)


def test_logged_rows_keep_their_fetch_time_with_a_lag_given():
    # Logged captures fetched at 05:50:00, 05:55:00 and 05:59:10 (T-1), each snapshot 30 s earlier.
    fetches = [at(5, 50), at(5, 55), at(5, 59, 10)]
    rows = []
    for tag, fetched in enumerate(fetches):
        rows += logged_capture(logged_prices(tag), fetched=fetched)
    rows += logged_capture(logged_prices(9), fetched=at(5, 52), race_id=OTHER)

    def fetched_rule(t):
        seen = [i for i, f in enumerate(fetches) if f <= t]
        return logged_prices(max(seen)) if seen else None

    for lag_s, post_close_min in ((10, 2), (75, 2), (75, 7)):
        lag = snapshot.BoardLag(lag_s=lag_s, post_close_min=post_close_min)

        def read(t, lag=lag):
            return snapshot.board_at(rows, RACE, t, post_utc=POST, jravan_lag=lag)

        for t in [*fetches, *probes(at(5, 49), POST, 5)]:
            board, want = read(t), fetched_rule(t)
            assert (board.win if board is not None else None) == want, (lag_s, t)
        # not fetch + lag: the 05:55:00 fetch is on the board at 05:55:00
        assert read(at(5, 55)).win == logged_prices(1)
        # not snapshot + lag: the 05:54:30 snapshot is not on the board before its fetch
        assert read(at(5, 54, 45)).win == logged_prices(0)
        # never post-close: the T-1 capture is on the board from its fetch
        assert read(at(5, 59, 10)).win == logged_prices(2)


def test_without_a_lag_every_board_read_is_unchanged():
    # Without jravan_lag a JRA-VAN row is on the board from its stamp, post-close or not.
    jv = jv_rows([at(5, 49), at(5, 54), at(5, 59)])
    assert_board_is(snapshot.board_at(jv, RACE, at(5, 54), post_utc=POST), at(5, 54))
    assert_board_is(snapshot.board_at(jv, RACE, at(5, 59), post_utc=POST), at(5, 59))
    assert_board_is(snapshot.board_at(jv, RACE, at(5, 53, 59), post_utc=POST), at(5, 49))

    # jravan_lag=None reads exactly what the call without the keyword reads, on rows mixing
    # JRA-VAN, logged and HKTrack-shaped (no fetched_utc key) rows, before and after the post.
    rows = jv + jv_rows([at(5, 51)], fetched_key=False)
    for tag, fetched in enumerate([at(5, 50, 20), at(5, 55, 40), at(5, 59, 10)]):
        rows += logged_capture(logged_prices(tag), fetched=fetched)
    rows += jv_rows([at(5, 50)], race_id=OTHER, post=OTHER_POST)
    for t in probes(at(5, 45), POST + timedelta(minutes=3), 13):
        for post in (POST, None):
            assert snapshot.board_at(
                rows, RACE, t, post_utc=post, jravan_lag=None
            ) == snapshot.board_at(rows, RACE, t, post_utc=post), (t, post)


# ---------------------------------------------------------------- the named checkpoints


def test_history_checkpoint_t6_is_the_latest_board_stamped_at_or_before_post_minus_6():
    stamps = [at(5, 44), at(5, 49), at(5, 52), at(5, 54), at(5, 55), at(5, 59)]
    rows = jv_rows(stamps) + jv_rows([at(5, 53)], race_id=OTHER, post=OTHER_POST)
    hand = [  # (lag_s, post_close_min) -> the T-6 board, written out
        ((75, 2), at(5, 54)),  # the ticket's example; 05:54 is exactly post - 6: in
        ((150, 2), at(5, 54)),  # named by its stamp, whatever the lag
        ((20, 2), at(5, 54)),  # 05:55 is after post - 6, however soon it opens
        ((40, 7), at(5, 52)),  # 05:54 (6 min before the post) is post-close under 7
        ((40, 9), at(5, 49)),  # 05:52 (8 min) is post-close under 9
        ((400, 7), at(5, 52)),  # a lag past the post still leaves the post-close 05:54 out
        ((40, 17), None),  # every stamp is post-close under 17
    ]
    for (lag_s, post_close_min), want in hand:
        lag = snapshot.BoardLag(lag_s=lag_s, post_close_min=post_close_min)
        board = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag)
        assert_board_is(board, want)
        if board is not None:
            assert board.post_utc == POST


def test_history_checkpoint_t11_ignores_a_board_stamped_at_t10():
    # Runner 4 first appears at T-10 (05:50), in WIN and PLACE: nothing of 05:50 leaks into T-11.
    stamps = [at(5, 44), at(5, 49), at(5, 50), at(5, 54)]
    late = [r for r in jv_rows([at(5, 50)], runners=(4,)) if r["combination"] == "4"]
    rows = jv_rows(stamps) + late + jv_rows([at(5, 48)], race_id=OTHER, post=OTHER_POST)
    for lag_s in (30, 75, 150, 400):
        lag = snapshot.BoardLag(lag_s=lag_s, post_close_min=2)
        board = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=11, lag=lag)
        assert_board_is(board, at(5, 49))  # stamped exactly post - 11: in
        assert 4 not in board.win and 4 not in board.place

        # without a T-11 stamp, T-11 is the board before it, never the T-10 one
        gap = jv_rows([at(5, 44), at(5, 50), at(5, 54)])
        got = snapshot.history_checkpoint(gap, RACE, post_utc=POST, k=11, lag=lag)
        assert_board_is(got, at(5, 44))
        # nothing stamped by post - 11: no board
        after = jv_rows([at(5, 50), at(5, 54)])
        assert snapshot.history_checkpoint(after, RACE, post_utc=POST, k=11, lag=lag) is None

        # the same rows at T-6 give the 05:54 board: the checkpoint is k's, not a fixed one
        board6 = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag)
        assert board6.win == {
            **{r: win_price(at(5, 54), r) for r in RUNNERS},
            4: win_price(at(5, 50), 4),
        }


def test_live_checkpoint_is_the_latest_capture_by_page_clock():
    # Logged captures: (tag, snapshot_utc, source_update_utc = the page clock, fetched_utc).
    captures = [
        (0, at(5, 43), at(5, 42, 30), at(5, 43, 20)),  # A
        (1, at(5, 48, 40), None, at(5, 49)),  # B: no page clock, so its snapshot 05:48:40 counts
        (2, at(5, 50), at(5, 49, 30), at(5, 50, 20)),  # C
        (3, at(5, 54, 30), at(5, 53, 40), at(5, 54, 50)),  # D: page 05:53:40, snapshot 05:54:30
        (4, at(5, 55), at(5, 54, 30), at(5, 55, 20)),  # E: page clock after T-6
        (5, at(5, 57), at(5, 56, 30), at(5, 57, 20)),  # F
    ]
    rows = []
    for tag, snap, clock, fetched in captures:
        rows += logged_capture(logged_prices(tag), fetched=fetched, snap=snap, page_clock=clock)
    rows += logged_capture(
        logged_prices(8), fetched=at(5, 41), snap=at(5, 40, 30), page_clock=at(5, 40), race_id=OTHER
    )
    hand = [  # (k, now) -> the capture named T-k, written out (None: no board)
        ((6, at(5, 59)), 3),  # D by its page clock; by snapshot_utc it would be C
        ((6, at(5, 54, 49)), 2),  # D is not fetched yet: C
        ((6, at(5, 54, 50)), 3),  # D fetched at exactly now
        ((11, at(5, 59)), 1),  # B, whose page clock is its snapshot; C's page clock is 05:49:30
        ((11, at(5, 48, 59)), 0),  # B is not fetched yet: A
        ((11, at(5, 43, 19)), None),  # nothing fetched yet
    ]
    for (k, now), want in hand:
        board = snapshot.live_checkpoint(rows, RACE, post_utc=POST, k=k, now=now)
        if want is None:
            assert board is None, (k, now)
        else:
            assert board is not None, (k, now)
            assert board.win == logged_prices(want), (k, now)
            assert board.race_id == RACE and board.post_utc == POST


# ---------------------------------------------------------------- the lag file


def write_lag(path: Path, lag_s: int, post_close_min: int) -> Path:
    """A synthetic lag file in #791's shape (lag_s, post_close_min, statistic, days, family_id,
    run_id); every value here is made up."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "lag_s": lag_s,
        "post_close_min": post_close_min,
        "statistic": "synthetic quantile",
        "days": ["2024-06-01", "2024-06-02"],
        "family_id": "japan-board-lag-synthetic",
        "run_id": "0" * 64,
    }
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_load_board_lag_without_the_file_raises_board_lag_unknown(data_dir, tmp_path):
    (data_dir / "reports").mkdir()
    write_lag(data_dir / "reports" / "some-other-lag.json", 60, 2)  # not the lag file
    with pytest.raises(snapshot.BoardLagUnknown) as default:
        snapshot.load_board_lag()
    assert COMMAND in str(default.value)
    with pytest.raises(snapshot.BoardLagUnknown) as explicit:
        snapshot.load_board_lag(tmp_path / "elsewhere" / LAG_FILE)
    assert COMMAND in str(explicit.value)


def test_load_board_lag_reads_the_private_lag_file(data_dir, tmp_path, monkeypatch):
    write_lag(data_dir / "reports" / LAG_FILE, 75, 2)
    assert snapshot.load_board_lag() == snapshot.BoardLag(lag_s=75, post_close_min=2)
    other = write_lag(tmp_path / "picked" / "lag.json", 41, 3)
    assert snapshot.load_board_lag(other) == snapshot.BoardLag(lag_s=41, post_close_min=3)
    # the default path follows HORSETRACK_DATA_DIR at the call
    second = tmp_path / "data2"
    write_lag(second / "reports" / LAG_FILE, 90, 4)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(second))
    assert snapshot.load_board_lag() == snapshot.BoardLag(lag_s=90, post_close_min=4)


def _entries(node, key: str):
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                yield value
            yield from _entries(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _entries(value, key)


def _leaves(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _leaves(value)
    elif isinstance(node, list):
        for value in node:
            yield from _leaves(value)
    else:
        yield node


def test_the_availability_yaml_names_the_private_lag_file_and_no_number():
    raw = yaml.safe_load(AVAILABILITY.read_text(encoding="utf-8"))
    found = list(_entries(raw, "jravan_boards"))
    assert len(found) == 1, "availability.yaml holds one jravan_boards entry"
    entry = found[0]
    assert isinstance(entry, dict) and entry
    leaves = list(_leaves(entry))
    assert any(isinstance(v, str) and f"reports/{LAG_FILE}" in v for v in leaves), leaves
    numbers = [v for v in leaves if isinstance(v, int | float) and not isinstance(v, bool)]
    assert numbers == [], (
        f"D21: the lag and the post-close minutes stay in the private file: {numbers}"
    )
