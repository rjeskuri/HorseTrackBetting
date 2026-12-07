"""Ticket #1300: the logger's lag by time-to-post band in `board_available`, on synthetic rows.

Contract pinned here (the coder follows it):

- `board.availability.LAG_BANDS == ("pre_t20", "t20_t6", "t6_t2", "t2_close")`, outermost first:
  the logger's tiers (`config/logger.yaml`): every race at least every 5 min before T-20, every
  hot race every minute from T-20 (`hot_races.within_min`), the final burst for boards stamped at
  post - 2 or later (`final`), and #1257's T-6 between them.
- `availability.lag_band(minutes_to_post) -> str`, minutes from the board's stamp to the post. A
  boundary belongs to the later (inner) band, as in the logger: a race is hot from T-20 inclusive
  and a board stamped at T-2 is a final board. So m > 20 "pre_t20", 6 < m <= 20 "t20_t6",
  2 < m <= 6 "t6_t2", m <= 2 "t2_close" (stamps after the post included).
- `board_available(rows, race_id, pool, decision_utc, *, lag_s, cutoff_utc=None, post_utc=None)`:
  `lag_s` is a number (one lag for every row, as before) or a mapping band -> seconds; with a
  mapping a row without a fetch time is out at its stamp + the lag of its stamp's band against
  `post_utc` (required with a mapping: ValueError without). Rows with `fetched_utc` keep it. The
  cutoff and everything else are unchanged.
- `snapshot.load_board_lag(path=None, *, pool=None)` returns `BoardLag` with a new field `bands`
  (band -> whole seconds) read from the entry's `bands` (each band `{"lag_s": int, ...}`), and
  `bands` None for an old-format file (only `lag_s`, `post_close_min`): the single-lag default.

Expected values are worked out by hand; every number is made up.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from horsetrack.countries.japan.board import availability, snapshot
from horsetrack.countries.japan.board.availability import board_available

RACE = "jra:2026-11-28:TOK:01"
POST = datetime(2026, 11, 28, 1, 10, tzinfo=UTC)
BET = POST - timedelta(seconds=66)  # #1290: d = post - 66 s
BANDS = ("pre_t20", "t20_t6", "t6_t2", "t2_close")


def t(m: float) -> datetime:
    return POST - timedelta(minutes=m)


def prices(m: int) -> dict[str, float]:
    return {"1": round(2.0 + 0.1 * m, 1), "2": round(5.0 - 0.1 * m, 1), "3": 9.0}


def board(m: int, *, pool: str = "WIN", fetched: datetime | None = None) -> list[dict]:
    """A carried board (no fetch time unless given) stamped T-m: one row per runner."""
    stamp = t(m)
    return [
        {
            "race_id": RACE,
            "pool": pool,
            "combination": h,
            "odds": o,
            "status_raw": None,
            "source_update_utc": stamp,
            "snapshot_utc": stamp,
            "fetched_utc": fetched,
        }
        for h, o in prices(m).items()
    ]


def boards(minutes) -> list[dict]:
    return [row for m in minutes for row in board(m)]


def late(late_s: int, rest_s: int = 210) -> dict[str, int]:
    return {band: (late_s if band == "t2_close" else rest_s) for band in BANDS}


# --------------------------------------------------------------------------- the bands


def test_the_bands_follow_the_logger_tiers_outermost_first():
    assert tuple(availability.LAG_BANDS) == BANDS


@pytest.mark.parametrize(
    ("minutes", "band"),
    [
        (45, "pre_t20"),
        (21, "pre_t20"),
        (20.01, "pre_t20"),
        (20, "t20_t6"),  # hot from T-20 inclusive
        (19, "t20_t6"),
        (7, "t20_t6"),
        (6.01, "t20_t6"),
        (6, "t6_t2"),
        (3, "t6_t2"),
        (2.01, "t6_t2"),
        (2, "t2_close"),  # a board stamped at T-2 is a final board
        (1, "t2_close"),
        (0, "t2_close"),
        (-1, "t2_close"),  # stamped after the post
    ],
)
def test_the_band_lookup_puts_each_boundary_in_the_later_band(minutes, band):
    assert availability.lag_band(minutes) == band


# One lag per band, all different, so a row lagged by another band's lag is out at another time.
STEP = {"pre_t20": 400, "t20_t6": 300, "t6_t2": 200, "t2_close": 100}


@pytest.mark.parametrize(
    ("m", "band"),
    [
        (25, "pre_t20"),
        (20, "t20_t6"),
        (19, "t20_t6"),
        (6, "t6_t2"),
        (5, "t6_t2"),
        (2, "t2_close"),
        (1, "t2_close"),
    ],  # fmt: skip
)
def test_a_carried_board_is_out_at_its_stamp_plus_its_own_bands_lag(m, band):
    """Decided an hour after the post with the cutoff at the stamp: only this board is eligible,
    and its availability is stamp + its band's lag (never the decision's band)."""
    got = board_available(boards([m]), RACE, "WIN", POST + timedelta(hours=1), lag_s=STEP,
                          cutoff_utc=t(m), post_utc=POST)  # fmt: skip
    assert got.stamp_utc == t(m)
    assert got.avail_utc == t(m) + timedelta(seconds=STEP[band])


def test_a_logged_row_keeps_its_fetch_time_whatever_its_band():
    fetched = t(2) + timedelta(seconds=7)
    got = board_available(board(2, fetched=fetched), RACE, "WIN", POST, lag_s=STEP, post_utc=POST)
    assert got.stamp_utc == t(2) and got.avail_utc == fetched


# --------------------------------------------------------------------------- BET


@pytest.mark.parametrize(
    ("late_s", "expected"),
    [
        (30, 2),  # T-2 out at post - 90 s, by d = post - 66 s
        (54, 2),  # out exactly at d: counts
        (55, 5),  # T-2 out post - 65 s, after d; T-3, T-4 (t6_t2, 210 s) after d too; T-5 by d
        (210, 5),  # one 210 s lag: T-2 out post + 90 s; the latest out by d is T-5 (post - 90 s)
    ],
)
def test_a_board_stamped_t2_is_available_at_bet_under_a_short_late_tier_lag(late_s, expected):
    rows = boards(range(10, 0, -1))  # T-1 is stamped after d: never eligible
    got = board_available(rows, RACE, "WIN", BET, lag_s=late(late_s), post_utc=POST)
    assert got.stamp_utc == t(expected)
    assert got.odds == prices(expected)
    assert got.age_s == pytest.approx(expected * 60 - 66)


def test_the_late_lag_moves_only_late_boards():
    """At T-3 (d = post - 180 s) under {t6_t2: 210, t2_close: 30}: T-4 .. T-6 (band t6_t2) are out
    after d, so the board is T-7 (t20_t6, 210 s: out post - 210 s). Lagging every board by the
    late tier's 30 s would pick T-4."""
    d = POST - timedelta(minutes=3)
    got = board_available(boards(range(10, 0, -1)), RACE, "WIN", d, lag_s=late(30), post_utc=POST)
    assert got.stamp_utc == t(7)


def test_a_band_lag_needs_the_post():
    with pytest.raises(ValueError):
        board_available(boards([2]), RACE, "WIN", BET, lag_s=late(30))


# --------------------------------------------------------------------------- the single lag


@pytest.mark.parametrize("lag_s", [0, 30, 210, 615])
def test_one_lag_for_every_band_reproduces_the_single_lag_selection(lag_s):
    rows = boards(range(25, -1, -1))
    uniform = dict.fromkeys(BANDS, lag_s)
    for step in range(0, 25 * 4 + 1):
        d = t(25) + timedelta(seconds=15 * step)
        for cutoff in (None, d - timedelta(seconds=66)):
            old = board_available(rows, RACE, "WIN", d, lag_s=lag_s, cutoff_utc=cutoff)
            new = board_available(rows, RACE, "WIN", d, lag_s=uniform, cutoff_utc=cutoff,
                                  post_utc=POST)  # fmt: skip
            assert (new.stamp_utc, new.avail_utc, new.odds, new.age_s) == (
                old.stamp_utc, old.avail_utc, old.odds, old.age_s,
            ), (lag_s, d, cutoff)  # fmt: skip


# --------------------------------------------------------------------------- the lag file


def write(path: Path, body: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def banded(lags: dict[str, int]) -> dict[str, dict]:
    return {band: {"lag_s": s, "n": 12, "fallback": None} for band, s in lags.items()}


def test_an_old_format_lag_file_loads_as_the_single_lag(tmp_path):
    path = write(
        tmp_path / "old.json",
        {
            "lag_s": 210,
            "post_close_min": 4,
            "pools": {"PLACE": {"lag_s": 240, "post_close_min": 3}},
        },
    )
    for pool, expected in ((None, (210, 4)), ("WIN", (210, 4)), ("PLACE", (240, 3))):
        lag = snapshot.load_board_lag(path, pool=pool)
        assert (lag.lag_s, lag.post_close_min) == expected
        assert lag.bands is None, pool
    assert snapshot.BoardLag(210, 4).bands is None  # positional construction as before


def test_a_versioned_lag_file_loads_each_pools_bands(tmp_path):
    win = {"pre_t20": 225, "t20_t6": 210, "t6_t2": 90, "t2_close": 30}
    place = {"pre_t20": 240, "t20_t6": 225, "t6_t2": 120, "t2_close": 120}
    path = write(tmp_path / "new.json", {
        "version": 2, "lag_s": 210, "post_close_min": 2, "bands": banded(win),
        "pools": {
            "WIN": {"lag_s": 210, "post_close_min": 2, "bands": banded(win)},
            "PLACE": {"lag_s": 225, "post_close_min": 2, "bands": banded(place)},
            "QUINELLA": {"lag_s": 255, "post_close_min": 3},
        },
    })  # fmt: skip
    got = {p: snapshot.load_board_lag(path, pool=p) for p in (None, "WIN", "PLACE", "QUINELLA")}
    assert dict(got[None].bands) == win and dict(got["WIN"].bands) == win
    assert dict(got["PLACE"].bands) == place
    assert (got["PLACE"].lag_s, got["PLACE"].post_close_min) == (225, 2)
    assert got["QUINELLA"].bands is None and got["QUINELLA"].lag_s == 255

    # the loaded bands drive the selection: Win's T-2 board is out by BET, Place's is not
    rows = boards(range(10, 0, -1)) + [
        {**r, "pool": "PLACE"} for r in boards(range(10, 0, -1))
    ]  # fmt: skip
    w = board_available(rows, RACE, "WIN", BET, lag_s=got["WIN"].bands, post_utc=POST)
    p = board_available(rows, RACE, "PLACE", BET, lag_s=got["PLACE"].bands, post_utc=POST)
    assert w.stamp_utc == t(2)  # 30 s: out post - 90 s
    assert p.stamp_utc == t(4)  # T-2 out post + 0, T-3 post - 60 s (120 s), T-4 post - 120 s
