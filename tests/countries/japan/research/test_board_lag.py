"""Ticket #791: the JRA-VAN board availability lag on logged days (S0), on synthetic data only.

Contract pinned here for `horsetrack.countries.japan.research.board_lag` (new):

- `FAMILY_ID == "japan-board-lag-v1"`; `family_spec() -> dict`, the plain-JSON spec the family is
  frozen with (`Registry.freeze_family(FAMILY_ID, family_spec())`).
- `match_boards(jravan, logged) -> pd.DataFrame`: `jravan` is JRA-VAN day rows in
  `logger.compact.SCHEMA` (`snapshot_utc` the 発表 minute, `fetched_utc` null, `post_utc` and
  `minutes_to_post` set); `logged` is our compacted day rows (`DAY_SCHEMA`: `fetched_utc` set,
  `post_utc` null). A board is one (race_id, snapshot_utc) of the JRA-VAN WIN runner rows; a
  logged capture is one (race_id, fetched_utc) of our WIN runner rows. `__pool__` rows and other
  pools are never compared. Each board is matched to the earliest-fetched capture of the same race
  whose WIN odds equal the board's on every runner. One output row per board, unmatched ones kept:
  race_id, stamp_utc, minutes_to_post ((post - stamp) in minutes), first_seen_utc (the capture's
  fetched_utc; NaT unmatched), delay_s (first_seen_utc - stamp_utc in seconds; NaN unmatched),
  matched.
- `lag_summary(matches, *, quantile=0.75, round_to_s=15) -> dict`: `lag_s` (int) the numpy-linear
  quantile of the delays of the matched boards stamped at T-6 or earlier (minutes_to_post >= 6),
  rounded up to a multiple of `round_to_s`; `post_close_min` (int) the smallest whole m >= 2 such
  that no matched board with minutes_to_post >= m was first seen after its post (stamp +
  minutes_to_post); `statistic` (text); `days` (the race days, ISO); `counts`.
- `write_lag_file(summary, path=None) -> Path`: JSON at `path`, default
  `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`, holding lag_s, post_close_min, statistic,
  days, family_id and run_id from `summary`; a path inside the repository is refused
  (`LicensedOutputInRepo`) and nothing is created.
- `horsetrack japan board-lag run [--day YYYY-MM-DD ...]`: refuses (non-zero exit) before any day
  file or sidecar is opened unless the family is frozen with `family_spec()`; without `--day`, the
  development days that have both a JRA-VAN and a logged day file; a holdout day's files are never
  opened; post times from `board.snapshot.post_times_for` (the sidecars here agree with the JRA-VAN
  `post_utc`); writes the private report (a `.md`) and the lag file under the data directory, one
  registry record per run (status "scored", or "failed" when no board matches), and nothing inside
  the repository.

Rulings (details the ticket leaves open):
- Ruling: `lag_summary(...)["counts"]` maps the whole minutes to post of the boards (int, or its
  text as a JSON key) to {"boards": n, "matched": n, "unmatched": n}.
- Ruling: the family is frozen with `family_spec()` (no arguments); a family frozen with another
  spec is refused like an unfrozen one.
- Ruling: `write_lag_file` takes family_id and run_id from the summary; the run adds them.
- Ruling: the run writes no registry summary (or anything else) into the repository, per the DoD.

Every frame and file is synthetic and built here; expected values come from the plan below by
hand (and numpy's percentile), never from the module under test. D21: the numbers are made up.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import builtins
import glob
import io
import json
import math
import os
import pathlib
import random
import subprocess
import uuid
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.logger.compact import DAY_SCHEMA, SCHEMA
from horsetrack.countries.japan.research import board_lag
from horsetrack.countries.japan.research.board_lag import lag_summary, match_boards, write_lag_file

UTC = timezone.utc
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_VAR = "HORSETRACK_DATA_DIR"
LAG_KEYS = ("lag_s", "post_close_min", "statistic", "days", "family_id", "run_id")
HORSES = (1, 2, 3, 4, 5)


def at(day: date, hh: int, mm: int, ss: float = 0.0) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=UTC) + timedelta(seconds=ss)


def venue_of(race_id: str) -> str:
    return race_id.split(":")[2]


def race_no_of(race_id: str) -> int:
    return int(race_id.split(":")[3])


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


# --------------------------------------------------------------------------- synthetic rows


def jravan_rows(race_id: str, post: datetime, boards: list[tuple[datetime, dict]]) -> list[dict]:
    """JRA-VAN rows of one race: per board (stamp, prices) its WIN and PLACE runners and the WIN
    `__pool__` row, as `jravan/timeseries.py` writes them."""
    rows = []
    for i, (stamp, prices) in enumerate(boards):
        base = {
            "race_id": race_id,
            "venue": venue_of(race_id),
            "race_no": race_no_of(race_id),
            "snapshot_utc": stamp,
            "fetched_utc": None,
            "post_utc": post,
            "minutes_to_post": (post - stamp).total_seconds() / 60,
            "odds_hi": None,
            "status_raw": None,
            "is_final_capture": i == len(boards) - 1,
            "dividend": None,
            "is_refund": None,
        }
        for h, odds in prices.items():
            rows.append({**base, "pool": "WIN", "combination": str(h), "odds": odds})
            rows.append(
                {**base, "pool": "PLACE", "combination": str(h), "odds": round(1 + odds / 4, 1)}
            )
        rows.append(
            {**base, "pool": "WIN", "combination": "__pool__", "odds": None, "investment": 1e6 + i}
        )
    return rows


def logged_rows(race_id: str, captures: list[tuple[datetime, dict]]) -> list[dict]:
    """Our compacted rows of one race: per capture (fetched_utc, WIN prices) its WIN runners, PLACE
    runners priced unlike JRA-VAN's, and a `__pool__` row. `snapshot_utc` is 2 s after the fetch,
    so only `fetched_utc` gives the hand-computed delays; `post_utc` is null as compacted."""
    rows = []
    for i, (fetched, prices) in enumerate(captures):
        base = {
            "race_id": race_id,
            "venue": venue_of(race_id),
            "race_no": race_no_of(race_id),
            "snapshot_utc": fetched + timedelta(seconds=2),
            "fetched_utc": fetched,
            "post_utc": None,
            "minutes_to_post": None,
            "odds_hi": None,
            "status_raw": None,
            "is_final_capture": i == len(captures) - 1,
            "dividend": None,
            "is_refund": None,
            "is_final_state": False,
        }
        for h, odds in prices.items():
            rows.append({**base, "pool": "WIN", "combination": str(h), "odds": odds})
            rows.append(
                {**base, "pool": "PLACE", "combination": str(h), "odds": round(1.1 + odds / 4, 1)}
            )
        rows.append(
            {**base, "pool": "WIN", "combination": "__pool__", "odds": None, "investment": 2e6 + i}
        )
    return rows


def jravan_frame(rows: list[dict]) -> pd.DataFrame:
    return pa.Table.from_pylist(rows, schema=SCHEMA).to_pandas()


def logged_frame(rows: list[dict], order: str = "sorted") -> pd.DataFrame:
    rows = list(rows)
    if order == "reversed":
        rows.reverse()
    elif order == "shuffled":
        random.Random(791).shuffle(rows)
    return pa.Table.from_pylist(rows, schema=DAY_SCHEMA).to_pandas()


def by_board(out: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], dict]:
    return {(r["race_id"], pd.Timestamp(r["stamp_utc"])): r for r in out.to_dict("records")}


def ts(value: datetime) -> pd.Timestamp:
    return pd.Timestamp(value)


# --------------------------------------------------------------------------- match_boards

D0 = date(2026, 11, 21)
X, Y = "jra:2026-11-21:TOK:05", "jra:2026-11-21:TOK:06"
P1 = {1: 3.4, 2: 5.0, 3: 8.1, 4: 12.5, 5: 25.0}
P2 = {1: 3.2, 2: 5.3, 3: 8.1, 4: 13.0, 5: 24.0}


@pytest.mark.parametrize("order", ["sorted", "reversed", "shuffled"])
def test_a_board_is_matched_to_its_first_logged_sighting(order):
    post_x, post_y = at(D0, 5, 35), at(D0, 6, 5)
    jravan = jravan_frame(
        jravan_rows(X, post_x, [(at(D0, 5, 24), P1), (at(D0, 5, 26), P2)])
        + jravan_rows(Y, post_y, [(at(D0, 5, 24), P1)])  # the same prices in another race
    )
    logged = logged_frame(
        logged_rows(
            X,
            [
                (at(D0, 5, 24, 15), {**P1, 3: 8.4}),  # four runners equal, one not: no match
                (at(D0, 5, 24, 40), P1),  # the first sighting of X's first board
                (at(D0, 5, 25, 30), P1),  # a later sighting of the same board
                (at(D0, 5, 26, 50), P2),
                (at(D0, 5, 27, 20), P2),
            ],
        )
        + logged_rows(Y, [(at(D0, 5, 24, 5), P1), (at(D0, 5, 30), P1)]),
        order,
    )
    out = by_board(match_boards(jravan, logged))
    assert len(out) == 3
    expected = {
        (X, ts(at(D0, 5, 24))): (at(D0, 5, 24, 40), 40.0, 11.0),
        (X, ts(at(D0, 5, 26))): (at(D0, 5, 26, 50), 50.0, 9.0),
        (Y, ts(at(D0, 5, 24))): (at(D0, 5, 24, 5), 5.0, 41.0),
    }
    assert set(out) == set(expected)
    for key, (first_seen, delay, mtp) in expected.items():
        row = out[key]
        assert bool(row["matched"]) is True, key
        assert pd.Timestamp(row["first_seen_utc"]) == ts(first_seen), key
        assert row["delay_s"] == pytest.approx(delay), key
        assert row["minutes_to_post"] == pytest.approx(mtp), key


@pytest.mark.parametrize(
    "stamp, fetched, delay",
    [
        (at(D0, 5, 24), at(D0, 5, 25, 10), 70.0),  # the ticket's example
        (at(D0, 5, 24), at(D0, 5, 24, 7.25), 7.25),
        (at(D0, 5, 10), at(D0, 5, 17, 5), 425.0),
        (at(D0, 2, 3), at(D0, 2, 3), 0.0),
    ],
)
def test_delay_is_first_seen_minus_stamp_in_seconds(stamp, fetched, delay):
    post = at(D0, 5, 40)
    jravan = jravan_frame(jravan_rows(X, post, [(stamp, P2)]))
    logged = logged_frame(
        logged_rows(
            X,
            [
                (stamp - timedelta(seconds=30), P1),  # the board before: other prices
                (fetched, P2),
                (fetched + timedelta(seconds=60), P2),
            ],
        )
    )
    out = match_boards(jravan, logged)
    assert len(out) == 1
    row = out.iloc[0]
    assert bool(row["matched"]) is True
    assert pd.Timestamp(row["first_seen_utc"]) == ts(fetched)
    assert row["delay_s"] == pytest.approx(delay)
    assert row["minutes_to_post"] == pytest.approx((post - stamp).total_seconds() / 60)


def prices(race: int, board: int) -> dict[int, float]:
    """WIN prices unique to (race, board): board -1 is a capture of no JRA-VAN board."""
    return {h: round(1.0 + 2.0 * h + 0.1 * board + 10.0 * race, 1) for h in HORSES}


def test_unmatched_boards_are_counted_by_minutes_to_post():
    # A board is one (race_id, snapshot_utc), so a minute holds two boards only across races.
    # race -> (post, [(minutes to post, delay in s, or None: the logger never saw the board)])
    plans = {
        X: (at(D0, 5, 40), [(12, None), (10, 30), (7, 45), (6, 50), (3, None), (1, None)]),
        Y: (at(D0, 6, 10), [(10, None), (7, None), (4, 25), (3, 20), (1, None)]),
    }
    jravan, logged, expected = [], [], {}
    for r, (race_id, (post, plan)) in enumerate(plans.items()):
        boards = [(post - timedelta(minutes=m), prices(r, i)) for i, (m, _) in enumerate(plan)]
        captures = [
            (stamp + timedelta(seconds=d), board_prices)
            for (stamp, board_prices), (_, d) in zip(boards, plan, strict=True)
            if d is not None
        ]
        captures.append((post - timedelta(minutes=20), prices(r, -1)))
        jravan += jravan_rows(race_id, post, boards)
        logged += logged_rows(race_id, sorted(captures, key=lambda c: c[0]))
        for (stamp, _), (m, d) in zip(boards, plan, strict=True):
            expected[(race_id, ts(stamp))] = (m, d)
    out = match_boards(jravan_frame(jravan), logged_frame(logged))

    assert len(out) == len(expected), "an unmatched board is kept, never dropped"
    rows = by_board(out)
    assert set(rows) == set(expected)
    for key, (m, d) in expected.items():
        row = rows[key]
        assert row["minutes_to_post"] == pytest.approx(m), key
        if d is None:
            assert not bool(row["matched"]), key
            assert pd.isna(row["first_seen_utc"]) and pd.isna(row["delay_s"]), key
        else:
            assert bool(row["matched"]), key
            assert row["delay_s"] == pytest.approx(d), key

    counts = {int(float(k)): v for k, v in lag_summary(out)["counts"].items()}
    boards_at = Counter(m for m, _ in expected.values())
    matched_at = Counter(m for m, d in expected.values() if d is not None)
    assert boards_at[10] == boards_at[3] == boards_at[1] == 2 and matched_at[1] == 0
    assert set(counts) == set(boards_at)
    for m, n in boards_at.items():
        assert counts[m]["boards"] == n, m
        assert counts[m]["matched"] == matched_at[m], m
        assert counts[m]["unmatched"] == n - matched_at[m], m


# --------------------------------------------------------------------------- lag_summary


def matches_frame(rows: list[tuple[str, float, float | None]]) -> pd.DataFrame:
    """A `match_boards` result from (race_id, minutes to post, delay or None) rows; the post of
    each race is 03:00Z + 30 min per race number on its day."""
    records = []
    for race_id, mtp, delay in rows:
        post = at(day_of(race_id), 3, 0) + timedelta(minutes=30 * race_no_of(race_id))
        stamp = post - timedelta(minutes=mtp)
        records.append(
            {
                "race_id": race_id,
                "stamp_utc": stamp,
                "minutes_to_post": float(mtp),
                "first_seen_utc": None if delay is None else stamp + timedelta(seconds=delay),
                "delay_s": np.nan if delay is None else float(delay),
                "matched": delay is not None,
            }
        )
    frame = pd.DataFrame(records)
    frame["stamp_utc"] = pd.to_datetime(frame["stamp_utc"], utc=True)
    frame["first_seen_utc"] = pd.to_datetime(frame["first_seen_utc"], utc=True)
    frame["matched"] = frame["matched"].astype(bool)
    return frame


A, B = "jra:2026-11-21:TOK:01", "jra:2026-11-22:KYO:03"
EXCLUDED = [(A, 5, 900.0), (A, 2, 900.0), (B, 1, 900.0), (B, 7, None), (A, 30, None)]


def reference_lag(delays: list[float], q: float, step: int) -> int:
    return int(math.ceil(np.percentile(delays, q * 100, method="linear") / step) * step)


@pytest.mark.parametrize(
    "delays, kwargs, expected",
    [
        ([40, 55, 70, 95], {}, 90),  # the ticket's example: 76.25 written as 90
        ([40, 55, 70, 95], {"quantile": 0.5}, 75),  # 62.5
        ([40, 55, 70, 95], {"round_to_s": 10}, 80),  # 76.25
        ([10, 20, 30, 40], {}, 45),  # 32.5
        ([15, 30, 45, 60], {}, 60),  # 48.75
        ([30, 30, 30, 30], {}, 30),  # a multiple of 15 stays
        ([100], {}, 105),
        ([5, 200, 61, 33, 120, 47], {"quantile": 0.9}, 165),  # 160 -> 165
    ],
)
def test_lag_s_is_the_frozen_quantile_rounded_up_to_15_s(delays, kwargs, expected):
    q, step = kwargs.get("quantile", 0.75), kwargs.get("round_to_s", 15)
    assert reference_lag(delays, q, step) == expected  # the hand value, checked against numpy
    # Every delay on a board stamped at T-6 or earlier (one exactly at T-6), on two days; boards
    # later than T-6 and unmatched boards carry delays that would move any other statistic.
    counted = [(A if i % 2 else B, 6 + (i % 3) * 2, d) for i, d in enumerate(delays)]
    summary = lag_summary(matches_frame(counted + EXCLUDED), **kwargs)
    assert summary["lag_s"] == expected
    assert isinstance(summary["lag_s"], int) and not isinstance(summary["lag_s"], bool)
    assert isinstance(summary["statistic"], str) and summary["statistic"].strip()
    assert list(summary["days"]) == ["2026-11-21", "2026-11-22"]


def reference_post_close(rows: list[tuple[str, float, float | None]]) -> int:
    after = [mtp for _, mtp, d in rows if d is not None and d > mtp * 60]
    m = 2
    while any(a >= m for a in after):
        m += 1
    return m


ANCHOR = (A, 10, 30.0)  # a T-6-or-earlier board seen before the post, so lag_s exists


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([(A, 8, 20.0), (A, 3, 100.0), (A, 1, 50.0)], 2),  # nothing seen after the post
        ([(A, 1, 90.0), (A, 2, 60.0)], 2),  # only a T-1 board after the post
        ([(A, 2, 130.0)], 3),
        ([(A, 3, 200.0), (A, 2, 30.0)], 4),
        ([(A, 6, 400.0), (A, 5, 100.0), (A, 4, 100.0), (A, 3, 100.0)], 7),
        ([(A, 9, None), (B, 2, 150.0)], 3),  # an unmatched board is no sighting
        ([(B, 4, 300.0), (A, 2, 10.0), (A, 5, 280.0)], 5),  # across races and days
    ],
)
def test_post_close_min_is_the_first_minute_with_no_sighting_after_the_post(rows, expected):
    rows = [ANCHOR, *rows]
    assert reference_post_close(rows) == expected
    summary = lag_summary(matches_frame(rows))
    assert summary["post_close_min"] == expected
    assert isinstance(summary["post_close_min"], int)


# --------------------------------------------------------------------------- write_lag_file


def a_summary() -> dict:
    rows = [(A, 10, 40.0), (A, 8, 55.0), (B, 6, 70.0), (B, 9, 95.0), (B, 2, 130.0)]
    return {**lag_summary(matches_frame(rows)), "family_id": board_lag.FAMILY_ID, "run_id": "r1"}


def test_the_lag_file_holds_the_summary_under_the_data_directory(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    summary = a_summary()
    path = write_lag_file(summary)
    assert Path(path).resolve() == (data / "reports" / "jravan-board-lag.json").resolve()
    written = json.loads(Path(path).read_text(encoding="utf-8"))
    assert written["lag_s"] == 90 and written["post_close_min"] == 3
    for key in LAG_KEYS:
        assert written[key] == (list(summary[key]) if key == "days" else summary[key]), key
    elsewhere = write_lag_file(summary, tmp_path / "other" / "lag.json")
    assert json.loads(Path(elsewhere).read_text(encoding="utf-8"))["run_id"] == "r1"


@pytest.mark.parametrize("where", [".", "docs"])
def test_a_report_or_lag_file_inside_the_repository_is_refused(where, tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_VAR, str(tmp_path / "data"))
    target = REPO_ROOT / where / f".board-lag-test-{uuid.uuid4().hex[:8]}.json"
    try:
        with pytest.raises(LicensedOutputInRepo):
            write_lag_file(a_summary(), target)
        assert not target.exists()
        assert not list(target.parent.glob(f".{target.name}*"))
    finally:
        target.unlink(missing_ok=True)


# --------------------------------------------------------------------------- the run

D1, D2 = date(2026, 11, 21), date(2026, 11, 22)
# race_id -> (post, [(minutes to post of a JRA-VAN board, its first-seen delay in s or None)])
PLAN: dict[str, tuple[datetime, list[tuple[int, int | None]]]] = {
    "jra:2026-11-21:TOK:01": (
        at(D1, 1, 10),
        [(10, 40), (8, 55), (6, 70), (4, 30), (3, None), (1, 150)],
    ),
    "jra:2026-11-21:TOK:02": (at(D1, 1, 40), [(9, 95), (7, None), (5, 200), (2, 125), (1, 80)]),
    "jra:2026-11-22:KYO:01": (
        at(D2, 1, 15),
        [(12, None), (6, None), (4, 100), (3, 250), (2, None)],
    ),
    "jra:2026-11-22:KYO:02": (at(D2, 1, 45), [(5, 45), (2, 10)]),
}
REPEAT_S = 5  # a second sighting of each seen board, 5 s after the first


def plan_rows(days: set[date]) -> list[tuple[str, float, float | None]]:
    return [
        (race_id, m, d)
        for race_id, (_, boards) in PLAN.items()
        if day_of(race_id) in days
        for m, d in boards
    ]


def expected_lag(days: set[date]) -> int:
    return reference_lag([d for _, m, d in plan_rows(days) if d is not None and m >= 6], 0.75, 15)


def write_day(data: Path, day: date, *, shift: float = 0.0, logs: bool = True, jravan: bool = True):
    jv, lg, sidecars = [], [], {}
    for r, (race_id, (post, boards)) in enumerate(PLAN.items()):
        if day_of(race_id) != day:
            continue
        sidecars.setdefault(venue_of(race_id), {})[str(race_no_of(race_id))] = post.isoformat()
        stamped = [(post - timedelta(minutes=m), prices(r, b)) for b, (m, _) in enumerate(boards)]
        jv += jravan_rows(race_id, post, stamped)
        captures = [(post - timedelta(minutes=15), prices(r, -1))]
        for (stamp, board_prices), (_, d) in zip(stamped, boards, strict=True):
            if d is None:
                continue
            seen = {h: round(o + shift, 2) for h, o in board_prices.items()}
            first = stamp + timedelta(seconds=d)
            captures += [(first, seen), (first + timedelta(seconds=REPEAT_S), seen)]
        lg += logged_rows(race_id, sorted(captures, key=lambda c: c[0]))
    name = f"{day.isoformat()}.parquet"
    if jravan:
        target = data / "processed" / "jravan" / "odds_timeseries" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(jv, schema=SCHEMA), target)
    if logs:
        target = data / "processed" / "jra" / "odds_timeseries" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(lg, schema=DAY_SCHEMA), target)
        folder = data / "odds_snapshots" / "jra" / day.isoformat()
        folder.mkdir(parents=True, exist_ok=True)
        for venue, posts in sidecars.items():
            text = json.dumps({"race_date": day.isoformat(), "post_times": posts})
            (folder / f"{venue}.races.json").write_text(text, encoding="utf-8")


def write_extra_day(data: Path, day: date, *, source: str) -> None:
    """A day only one source has: one race whose board and capture would match."""
    race_id = f"jra:{day.isoformat()}:NAK:01"
    post = at(day, 1, 30)
    stamp = post - timedelta(minutes=8)
    name = f"{day.isoformat()}.parquet"
    if source == "jravan":
        rows, schema = jravan_rows(race_id, post, [(stamp, prices(9, 0))]), SCHEMA
    else:
        rows = logged_rows(race_id, [(stamp + timedelta(seconds=1), prices(9, 0))])
        schema = DAY_SCHEMA
    target = data / "processed" / source / "odds_timeseries" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), target)


def store(tmp_path: Path, monkeypatch, *, shift: float = 0.0) -> Path:
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    assert not is_holdout_day("japan", D1) and not is_holdout_day("japan", D2)
    for day in (D1, D2):
        write_day(data, day, shift=shift)
    write_extra_day(data, date(2026, 11, 20), source="jravan")  # no logs that day
    write_extra_day(data, date(2026, 11, 23), source="jra")  # no JRA-VAN file that day
    return data


def freeze() -> None:
    default_registry("japan").freeze_family(board_lag.FAMILY_ID, board_lag.family_spec())


def invoke(*args: str):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "board-lag", "run", *args])


def lag_path(data: Path) -> Path:
    return data / "reports" / "jravan-board-lag.json"


def run_entries(data: Path) -> list[dict]:
    path = data / "registry" / "japan.jsonl"
    if not path.is_file():
        return []
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [
        e
        for e in lines
        if e.get("kind") == "run" and e["record"]["family_id"] == board_lag.FAMILY_ID
    ]


def repo_status() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_a_run_writes_the_lag_file_and_one_registry_record_per_run(tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    freeze()
    before = repo_status()

    result = invoke()  # every development day with both sources
    assert result.exit_code == 0, (result.output, result.exception)
    lag = json.loads(lag_path(data).read_text(encoding="utf-8"))
    assert set(LAG_KEYS) <= set(lag)
    assert lag["lag_s"] == 90 == expected_lag({D1, D2})  # [40, 55, 70, 95] at q 0.75
    assert lag["post_close_min"] == 4 == reference_post_close(plan_rows({D1, D2}))
    assert isinstance(lag["statistic"], str) and lag["statistic"].strip()
    assert lag["days"] == ["2026-11-21", "2026-11-22"]
    assert lag["family_id"] == board_lag.FAMILY_ID == "japan-board-lag-v1"
    entries = run_entries(data)
    assert len(entries) == 1 and entries[0]["record"]["status"] == "scored"
    assert lag["run_id"] == entries[0]["run_id"]
    assert [p for p in data.rglob("*.md")], "the private report is written under the data dir"

    result = invoke("--day", "2026-11-21")
    assert result.exit_code == 0, (result.output, result.exception)
    lag = json.loads(lag_path(data).read_text(encoding="utf-8"))
    assert lag["days"] == ["2026-11-21"]
    assert lag["lag_s"] == expected_lag({D1}) == 90
    assert lag["post_close_min"] == reference_post_close(plan_rows({D1})) == 3
    entries = run_entries(data)
    assert len(entries) == 2 and lag["run_id"] == entries[-1]["run_id"]
    assert repo_status() == before, "nothing is written inside the repository"


def test_a_run_without_a_matched_board_is_a_failed_registry_record(tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch, shift=0.05)  # every logged price differs from JRA-VAN's
    freeze()
    invoke("--day", "2026-11-21", "--day", "2026-11-22")
    entries = run_entries(data)
    assert len(entries) == 1
    assert entries[0]["record"]["status"] == "failed"


# --------------------------------------------------------------------------- file spies


class ForbiddenRead(BaseException):
    """A holdout day's file was opened. A BaseException, so `except Exception` cannot hide it."""


_PATH_KEYS = ("source", "path", "where", "file", "path_or_paths", "filename")


def _arg_paths(value) -> list[Path]:
    if isinstance(value, (list, tuple)):
        return [p for v in value for p in _arg_paths(v)]
    if not isinstance(value, (str, os.PathLike)):
        return []
    text = os.fsdecode(os.fspath(value))
    if any(ch in text for ch in "*?["):
        return [Path(x) for x in glob.glob(text, recursive=True)]
    path = Path(text)
    if path.is_dir():  # a directory read reads every file under it
        return [p for p in path.rglob("*") if p.is_file()]
    return [path]


def spy_opens(mp: pytest.MonkeyPatch, data: Path, forbidden: str | None = None) -> list[str]:
    """Every path under the data dir's `processed/` or `odds_snapshots/` that a parquet reader or
    file opener is handed; one whose path names `forbidden` raises ForbiddenRead."""
    watched = [os.path.realpath(data / "processed"), os.path.realpath(data / "odds_snapshots")]
    opened: list[str] = []

    def guard(args, kwargs) -> None:
        value = args[0] if args else next((kwargs[k] for k in _PATH_KEYS if k in kwargs), None)
        for path in _arg_paths(value):
            real = os.path.realpath(path)
            if any(real == w or real.startswith(w + os.sep) for w in watched):
                opened.append(real)
                if forbidden is not None and forbidden in real:
                    raise ForbiddenRead(real)

    def wrap(func):
        def spy(*args, **kwargs):
            guard(args, kwargs)
            return func(*args, **kwargs)

        return spy

    readers = [
        (pq, "read_table"),
        (pq, "read_schema"),
        (pq, "read_metadata"),
        (pq, "read_pandas"),
        (ds, "dataset"),
        (pa, "memory_map"),
        (pa, "OSFile"),
        (pd, "read_parquet"),
        (builtins, "open"),
        (io, "open"),
        (os, "open"),
    ]
    for module, name in readers:
        if hasattr(module, name):
            mp.setattr(module, name, wrap(getattr(module, name)))
    for name in ("ParquetFile", "ParquetDataset"):
        original = getattr(pq, name)

        def init(self, *args, _original=original, **kwargs):
            guard(args, kwargs)
            _original.__init__(self, *args, **kwargs)

        mp.setattr(pq, name, type(name, (original,), {"__init__": init}))
    accessor = getattr(pathlib, "_NormalAccessor", None)  # Python 3.10's Path.open
    if accessor is not None and hasattr(accessor, "open"):
        mp.setattr(accessor, "open", staticmethod(wrap(accessor.open)))
    return opened


@pytest.mark.parametrize("state", ["unfrozen", "frozen with another spec"])
def test_run_refuses_before_the_family_is_frozen(state, tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    if state != "unfrozen":
        default_registry("japan").freeze_family(board_lag.FAMILY_ID, {"not": "the spec"})
    with monkeypatch.context() as mp:
        opened = spy_opens(mp, data)
        result = invoke("--day", "2026-11-21", "--day", "2026-11-22")
    assert result.exit_code != 0
    assert opened == [], "no day file or sidecar is read before the freeze"
    assert not lag_path(data).exists()
    assert not [p for p in data.rglob("*.md")]
    if state == "unfrozen":  # the freeze, and only it, lets the same run through
        freeze()
        result = invoke("--day", "2026-11-21", "--day", "2026-11-22")
        assert result.exit_code == 0, (result.output, result.exception)
        assert lag_path(data).is_file()


def first_holdout_day() -> date:
    days = [date(2026, 11, 28) + timedelta(days=k) for k in range(30)]
    return next(d for d in days if is_holdout_day("japan", d))


GARBAGE = b"not a parquet file: a holdout day's file is never opened\n"


def test_holdout_day_files_are_never_opened(tmp_path, monkeypatch):
    data = store(tmp_path, monkeypatch)
    held = first_holdout_day().isoformat()
    for source in ("jra", "jravan"):
        (data / "processed" / source / "odds_timeseries" / f"{held}.parquet").write_bytes(GARBAGE)
    folder = data / "odds_snapshots" / "jra" / held
    folder.mkdir(parents=True)
    for venue in ("TOK", "KYO"):
        (folder / f"{venue}.races.json").write_bytes(GARBAGE)
    freeze()

    with monkeypatch.context() as mp:
        opened = spy_opens(mp, data, forbidden=held)
        result = invoke()
        assert [p for p in opened if held in p] == []
        assert result.exit_code == 0, (result.output, result.exception)
        lag = json.loads(lag_path(data).read_text(encoding="utf-8"))
        assert lag["days"] == ["2026-11-21", "2026-11-22"]
        lag_path(data).unlink()

        result = invoke("--day", held, "--day", "2026-11-21")  # asked for by name: still unopened
        assert [p for p in opened if held in p] == []
        if lag_path(data).exists():
            assert held not in json.loads(lag_path(data).read_text(encoding="utf-8"))["days"]
