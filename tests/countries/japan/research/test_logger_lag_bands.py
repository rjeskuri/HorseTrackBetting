"""Ticket #1300: the logger's lag by time-to-post band, measured on development days only.

Owner decision 2026-12-07 (option c on the ticket): the holdout days are skipped entirely, no
family is registered for them and `LockedHoldout.open` is never called; the lag is measured from
the logged development days with fetch times, and the lag file says the sample is small and
development-only.

Contract pinned here for `horsetrack.countries.japan.research.logger_lag` (the bands and their
boundaries are `board.availability`'s, tests/countries/japan/board/test_availability_lag_bands.py):

- `MIN_BAND_BOARDS`: a pool's band with fewer ok boards is thin.
- `lag_summary(boards, posts)` adds, per pool with a counted board, `pools[P]["bands"]`: for each of
  "pre_t20", "t20_t6", "t6_t2", "t2_close" (a board's band by its stamp's minutes to post) a dict
  with `n` (its ok boards), `p50_s`, `p75_s`, `p95_s`, `max_s` (numpy linear quantiles of their
  first-fetch delays), `n_after_post` (ok boards first fetched after the post), `lag_s` (#1257's
  statistic on the band: p75 rounded up to a multiple of 15 s) and `fallback` (None, or for a thin
  band the next band out whose `lag_s` it takes). Quarantined boards enter nothing. The top-level
  `bands` is WIN's. #1257's top-level `lag_s`, `post_close_min` and `pools[P]` values stay.
- `write_lag_file` writes `version` 2 and the bands (top level and per pool).
- `run()` reads only development days (a holdout day is never opened) and never a results
  sidecar (`<VENUE>.results.json`: outcomes); its lag file carries `development_only` True,
  `n_races` (the races with a counted board) and `days`.

Expected values are worked out by hand (numpy's percentile for the quantiles), never by calling
the code under test. D21: every number is made up.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logger_lag_support import at, capture, spy_opens, ts

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.research import logger_lag
from horsetrack.countries.japan.research.logger_lag import lag_summary, write_lag_file

DATA_VAR = "HORSETRACK_DATA_DIR"
BANDS = ("pre_t20", "t20_t6", "t6_t2", "t2_close")
BOARD_COLUMNS = ("race_id", "pool", "stamp_utc", "first_fetch_utc", "delay_s", "status", "reason")
D = date(2026, 11, 28)


def n_min() -> int:
    n = logger_lag.MIN_BAND_BOARDS
    assert isinstance(n, int) and 2 <= n <= 15, n  # the fixture below fits up to 15 a band
    return n


# A band's boards: (minutes to post, delay s). Each board has its race of its own. The minutes
# cycle over the band's range, its inner boundary included (T-20, T-6 and T-2 are inner bands').
MINUTES = {"pre_t20": (21, 25, 30), "t20_t6": (20, 12, 7), "t6_t2": (6, 4, 3), "t2_close": (2, 1)}
DELAY = {  # s per board i; every t2_close board is fetched before its post (delay < 60 at T-1)
    "pre_t20": lambda i: 200 + 11 * i,
    "t20_t6": lambda i: 150 + 9 * i,
    "t6_t2": lambda i: 60 + 7 * i,
    "t2_close": lambda i: 5 + 3 * i,
}
PLACE_EXTRA_S = 4  # Place's delays: Win's + 4 s


def band_boards(pool: str, band: str, count: int, extra: int = 0) -> list[tuple[int, float]]:
    """`pool`'s first `count` boards in `band` (Place's with `extra` s more delay)."""
    return [(MINUTES[band][i % len(MINUTES[band])], DELAY[band](i) + extra) for i in range(count)]


def frame(plan: list[tuple[str, int, float, str]]) -> tuple[pd.DataFrame, dict[str, datetime]]:
    """(pool, minutes to post, delay, status) -> the boards frame and the posts."""
    rows, posts = [], {}
    for i, (pool, mtp, delay, status) in enumerate(plan):
        race = f"jra:2026-11-28:TOK:{i + 1:02d}" if i < 99 else f"jra:2026-11-28:KYO:{i - 98:02d}"
        post = at(D, 0, 30) + timedelta(minutes=i)
        posts[race] = post
        stamp = post - timedelta(minutes=mtp)
        reason = "conflicting_captures" if status == "quarantined" else None
        first = stamp + timedelta(seconds=delay)
        rows.append((race, pool, ts(stamp), ts(first), float(delay), status, reason))
    out = pd.DataFrame(rows, columns=list(BOARD_COLUMNS))
    return out.assign(delay_s=out["delay_s"].astype("float64")), posts


def ceil15(value: float) -> int:
    return int(math.ceil(value / 15) * 15)


def stats(delays: list[float]) -> dict:
    q = {k: float(np.percentile(delays, k, method="linear")) for k in (50, 75, 95)}
    return {"n": len(delays), "p50_s": q[50], "p75_s": q[75], "p95_s": q[95],
            "max_s": float(max(delays)), "lag_s": ceil15(q[75])}  # fmt: skip


def plan_and_expected():
    """Win: every band full (n_min boards), plus in t20_t6 one board fetched after its post
    (T-7, 500 s) and in t2_close a quarantined board (T-1, 900 s). Place: t2_close thin
    (n_min - 1 boards), so it takes t6_t2's lag."""
    n = n_min()
    plan, expected = [], {"WIN": {}, "PLACE": {}}
    for band in BANDS:
        win = band_boards("WIN", band, n)
        plan += [("WIN", m, d, "ok") for m, d in win]
        expected["WIN"][band] = stats([d for _, d in win])
        count = n - 1 if band == "t2_close" else n
        place = band_boards("PLACE", band, count, PLACE_EXTRA_S)
        plan += [("PLACE", m, d, "ok") for m, d in place]
        expected["PLACE"][band] = stats([d for _, d in place])
    plan.append(("WIN", 7, 500.0, "ok"))  # after the post (420 s): n_after_post 1
    plan.append(("WIN", 1, 900.0, "quarantined"))  # enters nothing
    return plan, expected


def test_the_lag_is_measured_per_pool_and_band_with_its_quantiles():
    plan, expected = plan_and_expected()
    boards, posts = frame(plan)

    summary = lag_summary(boards, posts)

    for pool, band in [("WIN", b) for b in BANDS] + [("PLACE", b) for b in BANDS[:3]]:
        got = summary["pools"][pool]["bands"][band]
        want = expected[pool][band]
        if (pool, band) == ("WIN", "t20_t6"):  # with the board seen after the post
            assert got["n"] == want["n"] + 1 and got["n_after_post"] == 1
            continue
        assert got["n"] == want["n"], (pool, band)
        assert got["n_after_post"] == 0, (pool, band)
        for key in ("p50_s", "p75_s", "p95_s", "max_s"):
            assert got[key] == pytest.approx(want[key]), (pool, band, key)
        assert got["lag_s"] == want["lag_s"] and isinstance(got["lag_s"], int), (pool, band)
        assert got["fallback"] is None, (pool, band)
    assert summary["bands"] == summary["pools"]["WIN"]["bands"]
    # the bands differ, so one lag for all could not pass
    assert len({expected["WIN"][b]["lag_s"] for b in BANDS}) == 4


def test_a_thin_band_takes_the_next_band_outs_lag_and_says_so():
    plan, expected = plan_and_expected()
    boards, posts = frame(plan)

    thin = lag_summary(boards, posts)["pools"]["PLACE"]["bands"]["t2_close"]

    assert thin["n"] == n_min() - 1
    assert thin["fallback"] == "t6_t2"
    assert thin["lag_s"] == expected["PLACE"]["t6_t2"]["lag_s"]
    assert thin["lag_s"] != expected["PLACE"]["t2_close"]["lag_s"]  # its own p75 is not used


def test_one_board_more_and_the_band_stands_on_its_own():
    plan, expected = plan_and_expected()
    n = n_min()
    extra = band_boards("PLACE", "t2_close", n, PLACE_EXTRA_S)[-1]
    boards, posts = frame([*plan, ("PLACE", extra[0], extra[1], "ok")])
    own = stats([d for _, d in band_boards("PLACE", "t2_close", n, PLACE_EXTRA_S)])

    band = lag_summary(boards, posts)["pools"]["PLACE"]["bands"]["t2_close"]

    assert band["n"] == n and band["fallback"] is None
    assert band["lag_s"] == own["lag_s"] != expected["PLACE"]["t6_t2"]["lag_s"]


def test_the_lag_file_is_version_2_with_each_pools_bands(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_VAR, str(tmp_path / "data"))
    plan, expected = plan_and_expected()
    boards, posts = frame(plan)
    summary = {**lag_summary(boards, posts), "family_id": logger_lag.FAMILY_ID, "run_id": "r1"}

    path = write_lag_file(summary)

    written = json.loads(Path(path).read_text(encoding="utf-8"))
    assert written["version"] == 2
    assert {b: written["bands"][b]["lag_s"] for b in BANDS} == {
        b: expected["WIN"][b]["lag_s"] for b in BANDS
    }
    assert written["pools"]["PLACE"]["bands"]["t2_close"]["fallback"] == "t6_t2"
    place = snapshot.load_board_lag(pool="PLACE")
    assert dict(place.bands) == {
        **{b: expected["PLACE"][b]["lag_s"] for b in BANDS[:3]},
        "t2_close": expected["PLACE"]["t6_t2"]["lag_s"],
    }


# --------------------------------------------------------------------------- the run

D1, HELD, D2 = date(2026, 11, 28), date(2026, 11, 29), date(2026, 11, 30)
# race_id -> (post, [(minutes to post of a logged WIN board, its first-fetch delay s)]);
# per race: pre_t20 1 board, t20_t6 2 (T-15, T-8), t6_t2 2 (T-5, T-3), t2_close 2 (T-2, T-1)
RUN_PLAN: dict[str, tuple[datetime, list[tuple[int, int]]]] = {
    "jra:2026-11-28:TOK:01": (
        at(D1, 1, 10),
        [(25, 240), (15, 180), (8, 170), (5, 75), (3, 60), (2, 40), (1, 20)],
    ),
    "jra:2026-11-30:KYO:01": (
        at(D2, 2, 0),
        [(30, 260), (20, 150), (12, 160), (6, 90), (4, 70), (2, 30), (1, 10)],
    ),
}
RUN_N = {"pre_t20": 2, "t20_t6": 4, "t6_t2": 4, "t2_close": 4}  # T-20 and T-6 counted inner
GARBAGE = b"not a log: never opened\n"


def run_prices(race_id: str, board: int) -> dict[str, float]:
    base = 2.0 + 0.5 * sorted(RUN_PLAN).index(race_id)
    return {"1": round(base + 0.1 * board, 1), "2": round(base + 3 + 0.2 * board, 1),
            "3": round(base + 7 + 0.3 * board, 1)}  # fmt: skip


def write_logs(data: Path, race_id: str, post: datetime, boards) -> None:
    day, venue, number = race_id.split(":")[1], race_id.split(":")[2], int(race_id.split(":")[3])
    log = data / "odds_snapshots" / "jra" / day / f"{venue}.jsonl.gz"
    captures = []
    for b, (mtp, delay) in enumerate(boards):
        stamp = post - timedelta(minutes=mtp)
        for extra in (0, 5):  # a repeated poll of the same stamp
            fetched = stamp + timedelta(seconds=delay + extra)
            rows = capture(race_id, "WIN", stamp, fetched, run_prices(race_id, b))
            captures.append((fetched, rows))
    for _, rows in sorted(captures, key=lambda c: c[0]):
        odds_log.append_capture(log, rows)
    odds_log.write_post_times(log.parent / f"{venue}.races.json", {number: post}, post)
    (log.parent / f"{venue}.results.json").write_bytes(GARBAGE)  # outcomes: never read


def store(tmp_path: Path, monkeypatch) -> Path:
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    assert not is_holdout_day("japan", D1) and not is_holdout_day("japan", D2)
    assert is_holdout_day("japan", HELD)
    for race_id, (post, boards) in RUN_PLAN.items():
        write_logs(data, race_id, post, boards)
    held = data / "odds_snapshots" / "jra" / HELD.isoformat()
    held.mkdir(parents=True)
    for name in ("TOK.jsonl.gz", "TOK.races.json", "TOK.results.json"):
        (held / name).write_bytes(GARBAGE)
    default_registry("japan").freeze_family(logger_lag.FAMILY_ID, logger_lag.family_spec())
    return data


def test_a_run_measures_development_days_only_by_band_and_says_so(tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    with monkeypatch.context() as mp:
        opened = spy_opens(mp, data, forbidden=HELD.isoformat())
        result = logger_lag.run()
    assert [p for p in opened if HELD.isoformat() in p] == [], "a holdout day is never opened"
    assert [p for p in opened if p.endswith("results.json")] == [], "no outcome is read"

    lag = json.loads(Path(result["lag_file"]).read_text(encoding="utf-8"))
    assert lag["version"] == 2
    assert lag["development_only"] is True
    assert lag["days"] == [D1.isoformat(), D2.isoformat()]
    assert lag["n_races"] == len(RUN_PLAN)
    bands = lag["pools"]["WIN"]["bands"]
    assert {b: bands[b]["n"] for b in BANDS} == RUN_N
    for band in BANDS:
        value = bands[band]["lag_s"]
        assert isinstance(value, int) and value >= 0 and value % 15 == 0, band
    loaded = snapshot.load_board_lag(pool="WIN")
    assert set(loaded.bands) == set(BANDS)
    assert {b: loaded.bands[b] for b in BANDS} == {b: bands[b]["lag_s"] for b in BANDS}
