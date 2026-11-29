"""Ticket #793: how much of the pool and how much the prices move between T-6, T-3, T-2 and the
final, on our own logged development days. Synthetic logs only, every expected figure hand-set or
derived here from first principles.

Contract pinned here for `horsetrack.countries.japan.research.late_window`:

- `FAMILY_ID == "japan-late-window-v1"`, `CHECKPOINTS == (6, 3, 2)` (minutes before the post),
  `family_spec() -> dict`, the plain-JSON spec the family is frozen with, and
  `FamilyNotFrozen`, raised by `run_study` before anything is read.
- `TOTAL_WINDOW_MIN` (> 0, from the frozen spec): a pool total is "near k" when it is the latest
  total row available at or before t = post - k and t minus its availability is at most this.
- Rows are one race's logged rows (docs/specs/odds-log.md) as a pandas DataFrame, one column per
  logged key, values as logged (ISO UTC text; `fetched_utc` absent or null in HKTrack-style logs).
  A row is available at its `fetched_utc`, else at its `snapshot_utc` (docs/specs/board-at-t.md).
  A capture is the rows of one pool sharing a `snapshot_utc`; pool totals are the `__pool__` rows.
  A capture is final for a pool when its priced rows are final (`source_update_utc` null and
  最終オッズ in `page_state` or `status_raw`).
- `board_at(rows, *, post_utc, k, pool) -> Board | None`: the latest capture of `pool` available
  at or before post - k. `final_board(rows, *, pool) -> Board | None`: the pool's final capture.
  `Board` has `snapshot_utc`, `fetched_utc` (None when not logged), `source_update_utc`,
  `page_age_min` ((post - k) - source_update_utc in minutes; None on a final board or without a
  page clock) and `odds` ({combination as logged: odds}, unpriced rows left out).
- `pool_share(rows, *, post_utc, k, pool) -> Share | None`: `total_k` (the total near k),
  `total_final` (the final capture's total), `share = total_k / total_final` and `age_min`
  ((post - k) minus the total's availability, in minutes); None when there is no total near k or
  no final total (never imputed).
- `RaceLog(race_id=, race_date=, post_utc=, rows=)`: one race of a day.
- `share_table(races) -> DataFrame`: one row per (pool, k) of every pool logged, columns pool, k,
  n_days, n_races (races that log the pool), n_without_total (those of them without a share at
  k), share_mean and share_median (over the races with a share only).
- `band_of(odds) -> label`: the frozen odds bands.
  `price_moves(races) -> DataFrame`: one row per (pool, start, end, band), columns pool, start,
  end, band, n, median, mean_abs, over the combinations priced on both boards; d = ln O_end -
  ln O_start, start/end "T-6"/"final", "T-3"/"final", "T-2"/"final" and "T-3"/"T-2"; band is
  `band_of(O_start)`, the price the bettor saw; median of d and mean of |d|.
- `favourite_changes(races) -> DataFrame`: one row per k, columns k, n_races (races with a WIN
  board at k and a final WIN board), n_changed (those whose lowest-priced runner at k is not the
  final one) and share = n_changed / n_races.
- `run_study(*, registry, report_path, days=None)`: refuses (`FamilyNotFrozen`) unless
  `FAMILY_ID` is frozen in `registry` with `family_spec()`, before it opens a file. Reads the
  logs `$HORSETRACK_DATA_DIR/odds_snapshots/jra/<day>/<VENUE>.jsonl.gz` with post times from
  `board.snapshot.post_times_for` (sidecar, else the stored card); `days=None` is every logged
  day folder. Every holdout day (`core.eval.holdout.is_holdout_day`) is dropped by its name
  before any of its files is listed or opened; `LockedHoldout.open` is never called. Appends one
  registry record (ticket 793, `FAMILY_ID`, no withheld source) per run and writes the report to
  `report_path`, with the headings of docs/experiment-report.md and, per pool x checkpoint, a line
  naming the pool, "T-k" and its days, races and races without a total. Returns `.days` (the
  development days read, sorted), `.shares` (`share_table` of the days read), `.report_path`.
- The CLI `horsetrack japan late-window freeze|run`.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import builtins
import gzip
import io
import json
import math
import pathlib
import re
import statistics
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core.eval import holdout, reports
from horsetrack.core.eval import registry as registry_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.research import late_window as lw

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
FINAL = "最終オッズ"
POOL_TOTAL = "__pool__"
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_VAR = "HORSETRACK_DATA_DIR"
RANGED = {"PLACE", "QUINELLA_PLACE"}

DEV_A = date(2026, 11, 21)  # a logged development day without a post-time sidecar (card only)
DEV_B = date(2026, 11, 28)  # a logged development day with sidecars
HELD = date(2026, 11, 29)  # a holdout day (D14)


# --------------------------------------------------------------------------- synthetic logs


def ts(value) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_convert("UTC") if stamp.tzinfo is not None else stamp.tz_localize("UTC")


def cap(
    race_id: str,
    post: datetime,
    before_min: float,
    prices: dict[str, dict[str, float | None]],
    *,
    totals: dict[str, float] | None = None,
    clock_before: float | None = None,
    final: bool = False,
    snap_lag_s: float = 3.0,
    pool_fetch: dict[str, float] | None = None,
    fetched: bool = True,
) -> list[dict]:
    """One capture's logged rows: fetched `before_min` minutes before `post` (negative: after),
    its snapshot `snap_lag_s` earlier, the page clock at `clock_before` minutes before the post
    (default 40 s before the fetch; null on a final page). `pool_fetch` moves one pool's fetch
    (the logger fetches each pool's page in turn). `fetched=False` writes HKTrack-style rows: no
    fetched_utc, no page_state, the time text or 最終オッズ in status_raw."""
    fetch_at = post - timedelta(minutes=before_min)
    snap = fetch_at - timedelta(seconds=snap_lag_s)
    if final:
        clock = None
    elif clock_before is not None:
        clock = post - timedelta(minutes=clock_before)
    else:
        clock = fetch_at - timedelta(seconds=40)
    local = (clock or fetch_at).astimezone(JST)
    state = FINAL if final else f"{local.hour}時{local.minute}分現在オッズ"
    pool_fetch = pool_fetch or {}

    def base(pool: str) -> dict:
        row = {
            "snapshot_utc": snap.isoformat(),
            "race_id": race_id,
            "source_update_utc": None if clock is None else clock.isoformat(),
            "pool": pool,
        }
        if fetched:
            at = post - timedelta(minutes=pool_fetch.get(pool, before_min))
            row["fetched_utc"] = at.isoformat()
            row["page_state"] = state
        return row

    rows: list[dict] = []
    for pool, board in prices.items():
        for combination, odds in board.items():
            row = base(pool) | {"combination": combination, "odds": odds}
            if fetched:
                row["status_raw"] = None
            else:
                row["status_raw"] = FINAL if final else f"{local.hour}時{local.minute}分現在"
            if pool in RANGED and odds is not None:
                row["odds_hi"] = round(odds * 1.6, 1)
            rows.append(row)
    for pool, investment in (totals or {}).items():
        rows.append(
            base(pool)
            | {
                "combination": POOL_TOTAL,
                "odds": None,
                "status_raw": None,
                "investment": investment,
            }
        )
    return rows


def frame(*captures: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([row for capture in captures for row in capture])


def race(race_id: str, post: datetime, *captures: list[dict]) -> lw.RaceLog:
    day = date.fromisoformat(race_id.split(":")[1])
    return lw.RaceLog(race_id=race_id, race_date=day, post_utc=post, rows=frame(*captures))


def at(day: date, hh: int, mm: int) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=UTC)


def win(*odds: float | None) -> dict[str, dict[str, float | None]]:
    return {"WIN": {str(h): o for h, o in enumerate(odds, start=1)}}


def near_offsets() -> dict[int, float]:
    """Minutes before t = post - k at which a 'near' total is available: inside the frozen window
    whatever it is, and each before the next checkpoint (the checkpoints are 1 minute apart at
    least)."""
    window = float(lw.TOTAL_WINDOW_MIN)
    assert window > 0
    base = min(window / 2, 0.5)
    return {6: base, 3: base * 0.6, 2: base * 0.2}


# --------------------------------------------------------------------------- the board at k


def test_the_board_at_t3_is_the_latest_capture_fetched_by_post_minus_3():
    rid = "jra:2026-11-28:TOK:05"
    post = at(DEV_B, 3, 0)
    rows = frame(
        cap(rid, post, 7.0, win(3.0, 6.0), clock_before=7.5),
        cap(rid, post, 6.4, win(3.1, 5.9), clock_before=6.5),  # T-6
        cap(rid, post, 6.2, {"TRIO": {"1,2,3": 50.0}}, clock_before=6.3),  # TRIO only, T-6 and T-3
        cap(rid, post, 4.0, win(3.2, 5.8) | {"QUINELLA": {"1,2": 8.0}}, clock_before=4.25),
        # fetched exactly at T-3 (the boundary counts); its Quinella page came 3 s after T-3
        cap(
            rid,
            post,
            3.0,
            win(3.3, 5.7) | {"QUINELLA": {"1,2": 8.5}},
            clock_before=4.0,
            pool_fetch={"QUINELLA": 2.95},
        ),  # fmt: skip
        # taken before T-3 but fetched after it: a bettor at T-3 did not have it
        cap(rid, post, 2.9, win(3.4, 5.6), snap_lag_s=6.0),
        cap(rid, post, 2.0, win(3.5, 5.5), clock_before=2.75),  # fetched exactly at T-2
        cap(rid, post, 1.95, win(3.55, 5.45), snap_lag_s=4.0),  # taken before T-2, fetched after
        cap(rid, post, 1.0, win(3.6, 5.4)),
        cap(rid, post, -1.0, win(3.8, 5.2) | {"QUINELLA": {"1,2": 9.0}}, final=True),
    )
    # (pool, k) -> (fetched minutes before post, snapshot lag s, page clock minutes before, odds)
    expected = {
        ("WIN", 6): (6.4, 3.0, 6.5, {"1": 3.1, "2": 5.9}),
        ("WIN", 3): (3.0, 3.0, 4.0, {"1": 3.3, "2": 5.7}),
        ("WIN", 2): (2.0, 3.0, 2.75, {"1": 3.5, "2": 5.5}),
        ("QUINELLA", 3): (4.0, 3.0, 4.25, {"1,2": 8.0}),
        ("QUINELLA", 2): (2.95, 3.0, 4.0, {"1,2": 8.5}),
        ("TRIO", 6): (6.2, 3.0, 6.3, {"1,2,3": 50.0}),
        ("TRIO", 3): (6.2, 3.0, 6.3, {"1,2,3": 50.0}),
    }
    for (pool, k), (fetch_min, lag_s, clock_min, odds) in expected.items():
        board = lw.board_at(rows, post_utc=post, k=k, pool=pool)
        assert board is not None, (pool, k)
        fetched_at = post - timedelta(minutes=fetch_min)
        snapshot_fetch_min = 3.0 if (pool, k) == ("QUINELLA", 2) else fetch_min
        assert ts(board.fetched_utc) == pd.Timestamp(fetched_at), (pool, k)
        assert ts(board.snapshot_utc) == pd.Timestamp(
            post - timedelta(minutes=snapshot_fetch_min, seconds=lag_s)
        ), (pool, k)
        assert ts(board.source_update_utc) == pd.Timestamp(post - timedelta(minutes=clock_min))
        assert board.page_age_min == pytest.approx(clock_min - k, abs=1e-9), (pool, k)
        assert {c: float(o) for c, o in board.odds.items()} == pytest.approx(odds), (pool, k)

    assert lw.board_at(rows, post_utc=post, k=6, pool="QUINELLA") is None  # none fetched by T-6
    final = lw.final_board(rows, pool="WIN")
    assert final is not None
    assert {c: float(o) for c, o in final.odds.items()} == pytest.approx({"1": 3.8, "2": 5.2})


def test_a_row_without_fetched_utc_is_available_at_its_snapshot_utc():
    rid = "jra:2026-11-21:KYO:03"
    post = at(DEV_A, 2, 0)
    rows = frame(
        cap(rid, post, 5.0, win(4.0, 2.0), snap_lag_s=0.0, fetched=False),
        cap(rid, post, 3.0, win(4.4, 1.9), snap_lag_s=0.0, fetched=False, clock_before=3.5),
        cap(rid, post, 2.5, win(4.8, 1.8), snap_lag_s=0.0, fetched=False),
        cap(rid, post, -2.0, win(5.0, 1.7), snap_lag_s=0.0, fetched=False, final=True),
    )
    assert "fetched_utc" not in rows.columns
    board = lw.board_at(rows, post_utc=post, k=3, pool="WIN")
    assert board is not None
    assert board.fetched_utc is None or pd.isna(board.fetched_utc)
    assert ts(board.snapshot_utc) == pd.Timestamp(post - timedelta(minutes=3))
    assert board.page_age_min == pytest.approx(0.5)
    assert {c: float(o) for c, o in board.odds.items()} == pytest.approx({"1": 4.4, "2": 1.9})
    final = lw.final_board(rows, pool="WIN")
    assert {c: float(o) for c, o in final.odds.items()} == pytest.approx({"1": 5.0, "2": 1.7})


# --------------------------------------------------------------------------- pool shares

FINAL_TOTAL = {"WIN": 20_000_000.0, "PLACE": 30_000_000.0, "QUINELLA": 50_000_000.0}


def share_race(
    race_id: str,
    post: datetime,
    shares: dict[str, dict[int, float]],
    *,
    old: tuple[str, ...] = (),
    extra_pools: dict[str, dict[str, float]] | None = None,
) -> lw.RaceLog:
    """A race with WIN and PLACE prices in every capture (one far before T-6, one near each
    checkpoint, one 30 s before the post and the final); a total near k for every (pool, k) of
    `shares` (share x the final total), a total far older than the window for every pool of
    `old`, and every pool's final total in the final capture except the pools of `extra_pools`
    (priced throughout, never a total)."""
    offsets = near_offsets()
    window = float(lw.TOTAL_WINDOW_MIN)
    extra = extra_pools or {}
    prices = {"WIN": {"1": 2.5, "2": 4.0}, "PLACE": {"1": 1.2, "2": 1.6}} | extra
    captures = [cap(race_id, post, 6.0 + window + 1.0, prices,
                    totals={p: 0.1 * FINAL_TOTAL[p] for p in old})]  # fmt: skip
    for k in lw.CHECKPOINTS:
        totals = {p: s[k] * FINAL_TOTAL[p] for p, s in shares.items() if k in s}
        captures.append(cap(race_id, post, k + offsets[k], prices, totals=totals))
    captures.append(cap(race_id, post, 0.5, prices))  # a last board without totals
    final_totals = {p: FINAL_TOTAL[p] for p in ("WIN", "PLACE")}
    captures.append(cap(race_id, post, -1.0, prices, totals=final_totals, final=True))
    return race(race_id, post, *captures)


def test_pool_share_is_the_total_at_k_over_the_final_total():
    post = at(DEV_B, 4, 0)
    shares = {"WIN": {6: 0.40, 3: 0.50, 2: 0.70}, "PLACE": {6: 0.35, 3: 0.55, 2: 0.75}}
    r = share_race("jra:2026-11-28:TOK:07", post, shares)
    offsets = near_offsets()
    for pool, by_k in shares.items():
        for k, share in by_k.items():
            got = lw.pool_share(r.rows, post_utc=post, k=k, pool=pool)
            assert got is not None, (pool, k)
            assert got.total_k == pytest.approx(share * FINAL_TOTAL[pool])
            assert got.total_final == pytest.approx(FINAL_TOTAL[pool])
            assert got.share == pytest.approx(share)
            assert got.age_min == pytest.approx(offsets[k], abs=1e-6)


def test_a_race_without_a_total_near_k_is_counted_not_imputed():
    # per race: day, venue/no, WIN shares by k, PLACE shares by k, pools with only an old total
    plan = {
        "R1": (DEV_A, "KYO:01", {6: 0.40, 3: 0.50, 2: 0.70}, {6: 0.35, 3: 0.55, 2: 0.75}, ()),
        "R2": (DEV_A, "KYO:02", {}, {6: 0.30, 3: 0.45, 2: 0.65}, ()),  # WIN: no total before post
        "R3": (DEV_A, "KYO:03", {}, {}, ("WIN", "PLACE")),  # only a total far older than k
        "R4": (DEV_B, "TOK:01", {6: 0.20, 3: 0.60, 2: 0.90}, {6: 0.20, 3: 0.50, 2: 0.80}, ()),
        "R5": (DEV_B, "TOK:02", {3: 0.95, 2: 0.97}, {3: 0.85, 2: 0.95}, ()),  # none by T-6
    }
    races = []
    for n, (day, where, w, p, old) in enumerate(plan.values()):
        post = at(day, 1 + n, 0)
        extra = {"QUINELLA": {"1,2": 6.0}} if where == "KYO:01" else None
        races.append(
            share_race(
                f"jra:{day.isoformat()}:{where}",
                post,
                {"WIN": w, "PLACE": p},
                old=old,
                extra_pools=extra,
            )  # fmt: skip
        )

    # the per-race reading: no total near k is None, never a filled-in share
    by_id = {r.race_id: r for r in races}
    r2, r3, r5 = (
        by_id["jra:2026-11-21:KYO:02"],
        by_id["jra:2026-11-21:KYO:03"],
        by_id["jra:2026-11-28:TOK:02"],
    )
    for k in lw.CHECKPOINTS:
        assert lw.pool_share(r2.rows, post_utc=r2.post_utc, k=k, pool="WIN") is None
        assert lw.pool_share(r3.rows, post_utc=r3.post_utc, k=k, pool="WIN") is None
    assert lw.pool_share(r5.rows, post_utc=r5.post_utc, k=6, pool="WIN") is None
    assert lw.pool_share(r5.rows, post_utc=r5.post_utc, k=3, pool="WIN").share == pytest.approx(
        0.95
    )

    # a total taken before T-3 but fetched after it is not the bettor's total at T-3
    rid, post = "jra:2026-11-28:TOK:09", at(DEV_B, 7, 0)
    late = frame(
        cap(rid, post, 2.83, win(2.0, 3.0), totals={"WIN": 1e7}, snap_lag_s=20.0),
        cap(rid, post, -1.0, win(2.1, 2.9), totals={"WIN": 2e7}, final=True),
    )
    assert lw.pool_share(late, post_utc=post, k=3, pool="WIN") is None

    table = lw.share_table(races)
    got = {(r.pool, int(r.k)): r for r in table.itertuples()}
    for pool in ("WIN", "PLACE"):
        for k in lw.CHECKPOINTS:
            values = [
                (p if pool == "PLACE" else w)[k]
                for _, _, w, p, _ in plan.values()
                if k in (p if pool == "PLACE" else w)
            ]
            row = got[(pool, k)]
            assert (row.n_days, row.n_races) == (2, 5), (pool, k)
            assert row.n_without_total == 5 - len(values), (pool, k)
            assert row.share_mean == pytest.approx(statistics.fmean(values)), (pool, k)
            assert row.share_median == pytest.approx(statistics.median(values)), (pool, k)
    # the counts move with k and the pool (R5's WIN and PLACE have no total by T-6)
    assert [got[("WIN", k)].n_without_total for k in (6, 3, 2)] == [3, 2, 2]
    assert [got[("PLACE", k)].n_without_total for k in (6, 3, 2)] == [2, 1, 1]
    for k in lw.CHECKPOINTS:  # a pool logged without any total: every race counted, none imputed
        row = got[("QUINELLA", k)]
        assert (row.n_days, row.n_races, row.n_without_total) == (1, 1, 1)
        assert row.share_mean is None or pd.isna(row.share_mean)


# --------------------------------------------------------------------------- price moves

PAIRS = (("T-6", "final"), ("T-3", "final"), ("T-2", "final"), ("T-3", "T-2"))


def move_race(race_id: str, post: datetime, runners: list[tuple]) -> lw.RaceLog:
    """WIN boards fetched exactly at T-6, T-3, T-2 and a final, from per-runner (O6, O3, O2, Of)."""
    boards = list(zip(*runners, strict=True))
    return race(
        race_id,
        post,
        cap(race_id, post, 6.0, win(*boards[0])),
        cap(race_id, post, 3.0, win(*boards[1])),
        cap(race_id, post, 2.0, win(*boards[2])),
        cap(race_id, post, -1.0, win(*boards[3]), final=True),
    )


def moves_by_key(table: pd.DataFrame, pool: str = "WIN") -> dict[tuple, tuple]:
    rows = table[table["pool"] == pool]
    return {(r.start, r.end, r.band): (int(r.n), r.median, r.mean_abs) for r in rows.itertuples()}


def test_price_moves_by_band_match_hand_values():
    post = at(DEV_B, 5, 0)
    one = move_race("jra:2026-11-28:TOK:11", post, [(5.2, 5.0, 4.6, 4.2)])
    got = moves_by_key(lw.price_moves([one]))
    # hand values: ln 4.2 - ln 5.0, ln 4.2 - ln 4.6, ln 4.6 - ln 5.0, ln 4.2 - ln 5.2
    hand = {
        ("T-3", "final", lw.band_of(5.0)): -0.17435338714477755,
        ("T-2", "final", lw.band_of(4.6)): -0.09097177820572644,
        ("T-3", "T-2", lw.band_of(5.0)): -0.08338160893905111,
        ("T-6", "final", lw.band_of(5.2)): -0.2135741002980589,
    }
    assert set(got) == set(hand)
    for key, d in hand.items():
        n, median, mean_abs = got[key]
        assert n == 1
        assert median == pytest.approx(d, abs=1e-12)
        assert mean_abs == pytest.approx(abs(d), abs=1e-12)


def _crossing_pair() -> tuple[float, float]:
    """Two adjacent prices in different frozen bands (asked of band_of, not assumed)."""
    grid = [1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0, 100.0]
    for lo, hi in zip(grid[:-1], grid[1:], strict=True):
        if lw.band_of(lo) != lw.band_of(hi):
            return lo, hi
    raise AssertionError("band_of puts every price in one band")


def test_price_moves_are_grouped_by_the_band_of_the_starting_price():
    labels = {lw.band_of(o) for o in (1.3, 3.0, 6.0, 12.0, 30.0, 80.0, 200.0)}
    assert len(labels) >= 3, "the odds bands split the board"
    lo, hi = _crossing_pair()
    post = at(DEV_B, 6, 0)
    table = {
        "jra:2026-11-28:TOK:01": [
            (5.2, 5.0, 4.6, 4.2),
            (None, 12.0, 11.0, 9.5),  # not priced at T-6: out of the T-6 move only
            (80.0, 75.0, 90.0, 110.0),
        ],
        "jra:2026-11-28:TOK:02": [
            (2.1, 2.0, 2.2, 1.9),
            (5.5, 5.4, 5.1, 6.0),
            (lo, lo, hi, hi),  # starts in one band, ends in the next
        ],
        "jra:2026-11-28:TOK:03": [(5.3, 5.1, 5.0, 4.4), (30.0, 28.0, 26.0, 33.0)],
    }
    races = [
        move_race(rid, post + timedelta(hours=i), rs) for i, (rid, rs) in enumerate(table.items())
    ]
    index = {"T-6": 0, "T-3": 1, "T-2": 2, "final": 3}
    ref: dict[tuple, list[float]] = {}
    for runners in table.values():
        for prices in runners:
            for start, end in PAIRS:
                o_start, o_end = prices[index[start]], prices[index[end]]
                if o_start is None or o_end is None:
                    continue
                key = (start, end, lw.band_of(o_start))
                ref.setdefault(key, []).append(math.log(o_end) - math.log(o_start))
    got = moves_by_key(lw.price_moves(races))
    assert set(got) == set(ref)
    for key, ds in ref.items():
        n, median, mean_abs = got[key]
        assert n == len(ds), key
        assert median == pytest.approx(statistics.median(ds), abs=1e-12), key
        assert mean_abs == pytest.approx(statistics.fmean(abs(d) for d in ds), abs=1e-12), key
    # the crossing runner's T-3 -> T-2 move sits in its starting band only
    assert ("T-3", "T-2", lw.band_of(lo)) in got
    assert ("T-2", "final", lw.band_of(hi)) in got


# --------------------------------------------------------------------------- favourites


def test_favourite_change_share():
    post = at(DEV_B, 1, 0)

    def fav_race(no: int, favs: tuple[int | None, int, int, int]) -> lw.RaceLog:
        """Three runners; the runner named for T-6, T-3, T-2 and the final is priced 2.0, the
        others 4.0 and 6.0. None at T-6: the race's first capture comes after T-6."""
        rid = f"jra:2026-11-28:TOK:{no:02d}"
        p = post + timedelta(minutes=30 * no)

        def board(fav: int) -> dict:
            others = iter((4.0, 6.0))
            return win(*(2.0 if h == fav else next(others) for h in (1, 2, 3)))

        captures = [
            cap(rid, p, before, board(fav))
            for before, fav in zip((6.0, 3.0, 2.0), favs[:3], strict=True)
            if fav is not None
        ]
        if favs[0] is None:
            captures.insert(0, cap(rid, p, 5.0, board(favs[1])))
        captures.append(cap(rid, p, -1.0, board(favs[3]), final=True))
        return race(rid, p, *captures)

    races = [
        fav_race(1, (2, 1, 1, 1)),  # changes from T-6 only
        fav_race(2, (1, 2, 3, 3)),  # from T-6 and T-3
        fav_race(3, (1, 1, 1, 2)),  # from every checkpoint
        fav_race(4, (1, 1, 1, 1)),  # never
        fav_race(5, (None, 1, 1, 1)),  # no board at T-6: not a race at T-6; never changes
    ]
    table = lw.favourite_changes(races)
    got = {int(r.k): (int(r.n_races), int(r.n_changed), r.share) for r in table.itertuples()}
    assert set(got) == set(lw.CHECKPOINTS)
    expected = {6: (4, 3), 3: (5, 2), 2: (5, 1)}
    for k, (n, changed) in expected.items():
        assert got[k][:2] == (n, changed), k
        assert got[k][2] == pytest.approx(changed / n), k


# --------------------------------------------------------------------------- the run


class Forbidden(BaseException):
    """A guarded read was made. A BaseException, so no `except Exception` hides it."""


def temp_registry(root: Path) -> Registry:
    return Registry(root / "registry" / "japan.jsonl", holdout_log=root / "holdout_log.jsonl")


def frozen_registry(root: Path) -> Registry:
    registry = temp_registry(root)
    registry.freeze_family(lw.FAMILY_ID, lw.family_spec())
    return registry


def guard(mp: pytest.MonkeyPatch) -> dict[str, list]:
    """Never open the holdout; keep `write_summary` out of the repository."""
    calls: dict[str, list] = {"holdout_open": []}

    def no_open(*args, **kwargs):
        calls["holdout_open"].append(args)
        raise Forbidden("LockedHoldout.open was called")

    mp.setattr(holdout.LockedHoldout, "open", no_open)
    real_summary = registry_module.write_summary

    def kept_out(registry, directory):
        if not reports.is_inside(Path(directory), REPO_ROOT):
            real_summary(registry, directory)

    mp.setattr(registry_module, "write_summary", kept_out)
    mp.setattr(lw, "write_summary", kept_out, raising=False)
    return calls


def forbid(mp: pytest.MonkeyPatch, needle: str) -> list[str]:
    """Raise on any open, listing or log read of a path containing `needle`."""
    touched: list[str] = []

    def check(name: str, values) -> None:
        for value in values:
            if isinstance(value, (str, Path)) and needle in str(value):
                touched.append(f"{name}({value})")
                raise Forbidden(f"{name} touched {value}")

    def wrap(module, name):
        real = getattr(module, name)

        def spy(*args, **kwargs):
            check(name, [*args, *kwargs.values()])
            return real(*args, **kwargs)

        mp.setattr(module, name, spy)

    for module, name in (
        (builtins, "open"),
        (io, "open"),
        (gzip, "open"),
        (odds_log, "iter_members"),
        (odds_log, "read_rows"),
        (odds_log, "read_post_times"),
        (pq, "read_table"),
        (pd, "read_parquet"),
    ):
        wrap(module, name)
    for name in ("open", "read_text", "read_bytes", "glob", "rglob", "iterdir"):
        wrap(pathlib.Path, name)
    for name in ("iter_members", "read_rows", "read_post_times", "read_table", "read_parquet"):
        if hasattr(lw, name):
            wrap(lw, name)
    return touched


def write_day(data: Path, day: date, venue: str, races: list[tuple[int, datetime, list]], *,
              sidecar: bool = True) -> None:  # fmt: skip
    folder = data / "odds_snapshots" / "jra" / day.isoformat()
    log = folder / f"{venue}.jsonl.gz"
    captures = sorted(
        (c for _, _, cs in races for c in cs),
        key=lambda c: datetime.fromisoformat(c[0]["snapshot_utc"]),
    )
    for capture in captures:
        odds_log.append_capture(log, capture)
    posts = {no: post for no, post, _ in races}
    if sidecar:
        odds_log.write_post_times(folder / f"{venue}.races.json", posts, at(day, 0, 0))
    else:  # HKTrack's stored card, post_time_local in Tokyo time
        card = data / "processed" / "jra" / "upcoming" / f"jra_{day.isoformat()}_{venue}"
        card.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                "race_no": [no for no in posts],
                "post_time_local": [p.astimezone(JST).isoformat() for p in posts.values()],
            }),
            card / "races.parquet",
        )  # fmt: skip


RUN_SHARES = {  # (day, race no) -> WIN share by k; None: no total before the post
    (DEV_A, 1): {6: 0.40, 3: 0.50, 2: 0.70},
    (DEV_B, 1): {6: 0.30, 3: 0.60, 2: 0.80},
    (DEV_B, 2): None,
    (HELD, 1): {6: 0.01, 3: 0.01, 2: 0.01},
    (HELD, 2): {6: 0.02, 3: 0.02, 2: 0.02},
}


def run_captures(day: date, no: int, venue: str) -> tuple[int, datetime, list]:
    post = at(day, no, 5)
    rid = f"jra:{day.isoformat()}:{venue}:{no:02d}"
    shares = RUN_SHARES[(day, no)]
    offsets = near_offsets()
    prices = win(2.5, 4.0, 9.0)
    captures = [cap(rid, post, 20.0, prices)]
    for k in lw.CHECKPOINTS:
        totals = {"WIN": shares[k] * FINAL_TOTAL["WIN"]} if shares else None
        captures.append(cap(rid, post, k + offsets[k], prices, totals=totals))
    captures.append(cap(rid, post, -1.0, prices, totals={"WIN": FINAL_TOTAL["WIN"]}, final=True))
    return no, post, captures


def write_data(data: Path) -> None:
    write_day(data, DEV_A, "KYO", [run_captures(DEV_A, 1, "KYO")], sidecar=False)
    write_day(data, DEV_B, "TOK", [run_captures(DEV_B, 1, "TOK"), run_captures(DEV_B, 2, "TOK")])
    write_day(data, HELD, "TOK", [run_captures(HELD, 1, "TOK"), run_captures(HELD, 2, "TOK")])


def expected_win_rows(days: tuple[date, ...]) -> dict[int, tuple]:
    out = {}
    for k in lw.CHECKPOINTS:
        keys = [key for key in RUN_SHARES if key[0] in days]
        values = [RUN_SHARES[key][k] for key in keys if RUN_SHARES[key]]
        out[k] = (len(days), len(keys), len(keys) - len(values), statistics.fmean(values))
    return out


def check_win_rows(shares: pd.DataFrame, days: tuple[date, ...]) -> None:
    got = {int(r.k): r for r in shares[shares["pool"] == "WIN"].itertuples()}
    for k, (n_days, n_races, n_without, mean) in expected_win_rows(days).items():
        row = got[k]
        assert (row.n_days, row.n_races, row.n_without_total) == (n_days, n_races, n_without), k
        assert row.share_mean == pytest.approx(mean), k


def test_holdout_days_are_dropped_before_reading(tmp_path, monkeypatch):
    assert not holdout.is_holdout_day("japan", DEV_A)  # the days are asked, not assumed
    assert not holdout.is_holdout_day("japan", DEV_B)
    assert holdout.is_holdout_day("japan", HELD)
    data = tmp_path / "data"
    write_data(data)
    assert (data / "odds_snapshots" / "jra" / HELD.isoformat() / "TOK.jsonl.gz").is_file()
    monkeypatch.setenv(DATA_VAR, str(data))
    calls = guard(monkeypatch)
    registry = frozen_registry(tmp_path / "reg")
    report = tmp_path / "out" / "late-window-japan.md"
    touched = forbid(monkeypatch, HELD.isoformat())

    result = lw.run_study(registry=registry, report_path=report)
    assert touched == [] and calls["holdout_open"] == []
    assert list(result.days) == [DEV_A, DEV_B]
    check_win_rows(result.shares, (DEV_A, DEV_B))

    # a holdout day named by the caller is dropped by its name too
    again = lw.run_study(registry=registry, report_path=tmp_path / "again.md", days=[DEV_B, HELD])
    assert touched == [] and calls["holdout_open"] == []
    assert list(again.days) == [DEV_B]
    check_win_rows(again.shares, (DEV_B,))

    monkeypatch.undo()
    text = Path(result.report_path).read_text(encoding="utf-8")
    assert HELD.isoformat() not in text
    for record in registry.records(lw.FAMILY_ID):
        assert record.holdout_open is None
        assert HELD.isoformat() not in json.dumps(record.params, default=str)


def test_run_refuses_before_the_family_is_frozen(tmp_path, monkeypatch):
    data = tmp_path / "data"
    write_data(data)
    monkeypatch.setenv(DATA_VAR, str(data))
    guard(monkeypatch)
    report = tmp_path / "out" / "late-window-japan.md"

    unfrozen = temp_registry(tmp_path / "none")
    other = temp_registry(tmp_path / "other")
    other.freeze_family(lw.FAMILY_ID, {"checkpoints": [10, 5, 2]})  # another spec
    with pytest.MonkeyPatch.context() as mp:
        touched = forbid(mp, str(data))
        for registry in (unfrozen, other):
            with pytest.raises(lw.FamilyNotFrozen):
                lw.run_study(registry=registry, report_path=report)
            assert registry.records(lw.FAMILY_ID) == []
        assert touched == []
    assert not report.exists()

    # frozen with its spec, each run is one registry record
    registry = frozen_registry(tmp_path / "frozen")
    first = lw.run_study(registry=registry, report_path=report)
    assert Path(first.report_path) == report and report.is_file()
    records = registry.records(lw.FAMILY_ID)
    assert len(records) == 1
    assert records[0].ticket == 793 and records[0].family_id == lw.FAMILY_ID
    assert not set(records[0].sources) & set(reports.WITHHELD_SOURCES)
    lw.run_study(registry=registry, report_path=tmp_path / "rerun.md")
    assert len(registry.records(lw.FAMILY_ID)) == 2


def test_the_spec_names_the_checkpoints_and_is_plain_json():
    assert lw.FAMILY_ID == "japan-late-window-v1"
    assert tuple(lw.CHECKPOINTS) == (6, 3, 2)
    spec = lw.family_spec()
    assert json.loads(json.dumps(spec)) == spec


def test_the_report_states_days_races_and_missing_totals_per_pool_and_checkpoint(
    tmp_path, monkeypatch
):
    data = tmp_path / "data"
    write_data(data)
    monkeypatch.setenv(DATA_VAR, str(data))
    guard(monkeypatch)
    result = lw.run_study(
        registry=frozen_registry(tmp_path / "reg"), report_path=tmp_path / "report.md"
    )
    text = Path(result.report_path).read_text(encoding="utf-8")
    template = (REPO_ROOT / "docs" / "experiment-report.md").read_text(encoding="utf-8")
    for heading in re.findall(r"^## .+$", template, flags=re.M):
        assert heading in text, heading
    lines = text.splitlines()
    assert len(result.shares) > 0

    def states(line: str, pool: str, k: int, counts: list[str]) -> bool:
        tokens = re.findall(r"[A-Za-z_]+|\d+", line)
        numbers = [t for t in tokens if t.isdigit()]
        return (
            pool in tokens
            and f"T-{k}" in line
            and all(numbers.count(c) >= counts.count(c) for c in counts)
        )

    for row in result.shares.itertuples():
        counts = [str(int(row.n_days)), str(int(row.n_races)), str(int(row.n_without_total))]
        k = int(row.k)
        assert any(states(line, row.pool, k, counts) for line in lines), (row.pool, k)


def test_the_cli_has_late_window_freeze_and_run():
    from horsetrack.cli import app

    runner = CliRunner()
    for command in ("freeze", "run"):
        result = runner.invoke(app, ["japan", "late-window", command, "--help"])
        assert result.exit_code == 0, (command, result.output)
