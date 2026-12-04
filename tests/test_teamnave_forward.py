"""Ticket #1132: forward Team-Nave capture of each new race day, and the live-logger vs Team-Nave
parity report per checkpoint (epic #1136).

Everything is offline and synthetic: made-up boards in the Team-Nave reply shape and in the odds-log
shape (docs/specs/odds-log.md), a fake API behind httpx.MockTransport, one fake clock, a fake
`launchctl`, a data dir and a repository root of the test's own. Every expected value is worked
out by hand from the boards below (JST = UTC + 9 h), never by calling the code under test.

Contract pinned here (the coder follows it). Package `horsetrack.countries.japan.teamnave`.

parity    Pools both sources carry: Team-Nave kind -> logger pool TAN -> WIN, FUKU -> PLACE,
          UMAFUKU -> QUINELLA, WIDE -> QUINELLA_PLACE; every other kind and pool is left out.
          A "board" is one (race_id, pool, JRA stamp): Team-Nave's `stamp_utc` (rlsdttm; the
          PRE-LAST-ODDS / LAST-ODDS labels have no stamp and are left out) and the logger's
          `source_update_utc` (a capture without one, e.g. the final board, is left out). A
          board's prices are its priced combinations (odds not null; the logger's `__pool__`
          pool-total rows are never a combination) with `odds` and `odds_hi`.
          `parity.match_boards(teamnave: DataFrame, logged: DataFrame) -> DataFrame`:
          `teamnave` holds `teamnave_odds` rows (its columns, `stamp_utc` a UTC timestamp or
          NaT), `logged` odds-log rows as logged (`race_id`, `pool`, `combination`, `odds`,
          `odds_hi`, `snapshot_utc`, `fetched_utc` (optional), `source_update_utc`, ISO UTC text).
          One row per board of either source with columns `race_id`, `pool`, `stamp_utc` (UTC),
          `status` ("identical": both carry it with the same prices; "different": both, prices
          differ; "teamnave_only"; "logged_only") and `lag_s`: seconds from the stamp to the
          logger's first fetch of a capture with that stamp (`fetched_utc`, else `snapshot_utc`),
          NaN for "teamnave_only".
          `parity.checkpoint_agreement(teamnave, logged, posts, checkpoints=CHECKPOINTS)`: `posts`
          maps race_id -> post time (aware UTC); CHECKPOINTS = (11, 6, 5, 4, 3, 2, 1). One row per
          race x pool x k with `race_id`, `pool`, `k`, `teamnave_stamp`, `logged_stamp` (on each
          side the latest stamp <= post - k, inclusive; NaT without one), `same` (bool: the two
          stamps are equal) and `reason` (null when same; else "logger_miss" when Team-Nave's
          stamp is the later one, the logger never having that board, "teamnave_cadence" when
          the logger's is the later one; "late_publication" is the coder's to define).
          `parity.as_teamnave(rows, teamnave=None) -> DataFrame`: the logged rows (as above)
          whose capture's (race_id, pool, source_update_utc) is a Team-Nave stamp of that race
          and pool, unchanged (columns, values, order); `teamnave` None reads `teamnave_odds`
          from the store for the rows' races.
          `parity.run(*, days=None, registry=None, path=None)`: the day reports. `days` None:
          every logged day (`odds_snapshots/jra/<YYYY-MM-DD>/`) from 2026-11-21 on. Reads the
          logs (`<VENUE>.jsonl.gz`), the post times (the `<VENUE>.races.json` sidecar, or the
          jravan races table: both are written here and agree) and `teamnave_odds`. A holdout day
          is counted, never read for prices or named. Writes the private report through
          `core.eval.reports.write_report` (default under $HORSETRACK_DATA_DIR/reports/; inside
          the repository it raises `LicensedOutputInRepo`), appends one registry record (ticket
          1132, `teamnave` among its sources) to `registry` (None: `default_registry("japan")`),
          and returns an object with `path`, `run_id`, `holdout_days` (int) and `shares` (a
          DataFrame: `pool`, `k`, `races`, `agree`, `share` over the development races of the
          run). The report flags each race whose checkpoint boards differ by its race_id.
forward   `forward.launchctl(args: list[str]) -> int`, looked up at call time (the seam; the real
          one runs /bin/launchctl). `forward.plist_path()` under $HOME/Library/LaunchAgents ($HOME
          read at call time).
CLI       `horsetrack japan teamnave fetch --days new`: the races of `fetch.race_list` (days that
          are over) whose race day is not yet in `teamnave_odds`, holdout days included, every
          pulled kind, through `fetch.run` (looked up at call time) under its lock; a held
          `raw/teamnave/_fetch.lock` makes it exit non-zero with nothing sent.
          `horsetrack japan teamnave install-agent`: writes the LaunchAgent plist (runs at 09:00
          JST and once in the evening, about 30 minutes after the last race, each running
          `teamnave fetch --days new` then `teamnave build`) and loads it through
          `forward.launchctl`.
          `horsetrack japan teamnave parity`: `parity.run()` on the defaults.

Ticket #1147 (the one availability rule, `board.availability.board_available`) amends parity:
lag       `parity.lag_calibration(teamnave, logged, *, quantile=parity.ADVERSE_QUANTILE) -> dict`
          (ADVERSE_QUANTILE 0.9): over the WIN boards both sources carry (the overlapping
          (race_id, JRA stamp) pairs, whatever their prices), each board's lag the seconds from
          its stamp to the logger's first fetch of it (`fetched_utc`, else `snapshot_utc`):
          `lag_s` their median and `adverse_lag_s` their `quantile` (numpy, linear), `n_boards`
          their count; no overlapping WIN board is a ValueError.
          `parity.write_lag_file(calibration, path=None) -> Path` writes it as JSON through
          `write_report` (default `$HORSETRACK_DATA_DIR/reports/teamnave-board-lag.json`,
          `parity.LAG_FILE`; inside the repository `LicensedOutputInRepo`, no file);
          `parity.load_lag(path=None)` reads it back as an object with `lag_s` and
          `adverse_lag_s`; a missing file is `parity.TeamNaveLagUnknown`.
parity    `checkpoint_agreement(teamnave, logged, posts, checkpoints=CHECKPOINTS, *, rule=2,
          lag_s=None)`: rule 1 is #1132's stamp parity as above. Rule 2 (the default) is
          availability parity at the decision post - k + lag_s, cutoff post - k: each side's
          board is the one `board_available` names (Team-Nave's rows out at stamp + lag_s, the
          logger's at their first fetch, `fetched_utc` else `snapshot_utc`), inclusive at the
          decision; `teamnave_stamp` and `logged_stamp` those boards' stamps (NaT without one),
          `same` their equality (neither side with a board: same), and `reason`: "logger_miss"
          (Team-Nave's is the later and the logger never fetched that stamp), "late_publication"
          (Team-Nave's is the later and the logger fetched that stamp only after the decision),
          "teamnave_cadence" (the logger's is the later); `stamp_gap_min` as before.
          `run(*, days=None, registry=None, path=None, rule=2)`: rule 2 calibrates the lag on the
          run's development days (holdout days never read), writes the lag file beside the report
          (`paths.reports_dir() / LAG_FILE`), scores availability parity at its `lag_s`
          (`ParityRun.shares`) and at its `adverse_lag_s` (`ParityRun.adverse_shares`, the same
          columns), and its record (a family of its own, never #1132's) carries `lag_s` and
          `adverse_lag_s` in `params`; rule 1 is #1132's run, family `japan-teamnave-parity-v1`.
"""

from __future__ import annotations

import fcntl
import importlib
import json
import math
import os
import plistlib
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import env, paths
from horsetrack.core.eval import reports
from horsetrack.core.eval.registry import default_registry
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan import odds_log

PKG = "horsetrack.countries.japan.teamnave"
TOKYO = ZoneInfo("Asia/Tokyo")
USER_AGENT = "horsetrack-tests/1.0 (teamnave-forward)"
CLUB, PASSWORD = "club-FAKE-1132", "pw-FAKE-1132"
PULLED = ("TAN", "FUKU", "UMAFUKU", "WAKU", "WIDE", "UMATAN", "SANFUKU")
TWO_PRICE = ("FUKU", "WIDE")
VENUE_CODES = {"SAP": "01", "HAK": "02", "FKS": "03", "NII": "04", "TOK": "05", "NAK": "06",
               "CKY": "07", "KYO": "08", "HSN": "09", "KOK": "10"}  # fmt: skip
CODE_VENUES = {code: venue for venue, code in VENUE_CODES.items()}
CHECKPOINTS = (11, 6, 5, 4, 3, 2, 1)
PLENTY = 10**12
_REAL_SLEEP = time.sleep


def mod(name: str) -> Any:
    """The module under test, imported per test (red until #1132 lands)."""
    return importlib.import_module(f"{PKG}.{name}")


def jst(y: int, m: int, d: int, hh: int, mm: int) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=TOKYO).astimezone(timezone.utc)


def iso(at: datetime) -> str:
    return at.astimezone(timezone.utc).isoformat()


def ts(at: datetime) -> pd.Timestamp:
    return pd.Timestamp(at).tz_convert("UTC")


def utc(value: Any) -> pd.Timestamp | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def blank(value: Any) -> bool:
    return value is None or value == "" or (not isinstance(value, str) and pd.isna(value))


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def label(at: datetime) -> str:
    return at.astimezone(TOKYO).strftime("%Y%m%d%H%M")


# ---------------------------------------------------------------------------------------------
# Synthetic boards
# ---------------------------------------------------------------------------------------------
# A board is {combination: odds} or, for PLACE / QUINELLA_PLACE, {combination: (lo, hi)}.

KIND_OF = {"WIN": "TAN", "PLACE": "FUKU", "QUINELLA": "UMAFUKU", "QUINELLA_PLACE": "WIDE",
           "BRACKET_QUINELLA": "WAKU"}  # fmt: skip


def win_board(m: int, shift: float = 0.0) -> dict[str, float]:
    """A WIN board that differs by stamp (m minutes before the post)."""
    return {"1": round(2.0 + m / 10 + shift, 2), "2": 5.0, "3": 9.5}


def tn_rows(race_id: str, pool: str, boards: list[tuple[datetime | None, dict]]) -> list[dict]:
    """`teamnave_odds` rows of one race and pool; a board stamped None is LAST-ODDS."""
    kind = KIND_OF[pool]
    out = []
    for seq, (at, board) in enumerate(boards):
        for combination, price in board.items():
            lo, hi = price if isinstance(price, tuple) else (price, None)
            out.append(
                {
                    "race_id": race_id,
                    "race_date": day_of(race_id),
                    "kind": kind,
                    "seq": seq,
                    "stamp_label": "LAST-ODDS" if at is None else label(at),
                    "stamp_utc": at,
                    "combination": combination,
                    "odds": lo,
                    "odds_hi": hi,
                    "scratched": False,
                    "is_holdout_day": False,
                }
            )
    return out


def tn_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["stamp_utc"] = pd.to_datetime(frame["stamp_utc"], utc=True)
    return frame


def capture(
    race_id: str,
    pool: str,
    stamp: datetime | None,
    board: dict,
    fetched: datetime,
    *,
    with_fetched: bool = True,
    investment: float = 1_000_000.0,
) -> list[dict]:
    """One logged capture of one pool: its priced rows and a `__pool__` total row, as the logger
    writes them (stamp None: the final board, no page clock)."""
    base: dict[str, Any] = {
        "snapshot_utc": iso(fetched),
        "race_id": race_id,
        "source_update_utc": None if stamp is None else iso(stamp),
        "page_state": "最終オッズ"
        if stamp is None
        else stamp.astimezone(TOKYO).strftime("%H時%M分現在"),
    }
    if with_fetched:
        base["fetched_utc"] = iso(fetched)
    rows = []
    for combination, price in board.items():
        lo, hi = price if isinstance(price, tuple) else (price, None)
        row = {**base, "pool": pool, "combination": combination, "odds": lo,
               "status_raw": base["page_state"]}  # fmt: skip
        if hi is not None:
            row["odds_hi"] = hi
        rows.append(row)
    rows.append({**base, "pool": pool, "combination": odds_log.POOL_TOTAL, "odds": None,
                 "status_raw": None, "investment": investment})  # fmt: skip
    return rows


# ---------------------------------------------------------------------------------------------
# The matcher and the checkpoint agreement on two races (pure frames)
# ---------------------------------------------------------------------------------------------

RA = "jra:2026-11-21:TOK:11"
RB = "jra:2026-11-21:TOK:12"
POST_A = jst(2026, 11, 21, 15, 40)
POST_B = jst(2026, 11, 21, 16, 15)
POSTS = {RA: POST_A, RB: POST_B}


def before(race_id: str, m: int) -> datetime:
    return POSTS[race_id] - timedelta(minutes=m)


# Race A, WIN: Team-Nave every 2 minutes, the logger every minute with gaps.
A_TN_WIN = (12, 10, 8, 6, 4, 2)
A_LOG_WIN = (12, 10, 9, 8, 6, 5, 3, 1)
A_LAG = {12: 45, 10: 55, 9: 60, 8: 70, 6: 40, 5: 65, 3: 80, 1: 50}
# Race B, WIN: an extra Team-Nave board at 15:31 JST, the very stamp of A's logged-only m = 9.
B_EXTRA = (POST_A - timedelta(minutes=9) - POST_B) // timedelta(minutes=-1)  # 44
B_TN_WIN = (B_EXTRA, 12, 10, 4)
B_LOG_WIN = (12, 10, 4)
B_LAG = 30
WIDE_A = {"1,2": (1.5, 1.9), "1,3": (3.0, 3.8)}


def pair_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    tn: list[dict] = []
    tn += tn_rows(RA, "WIN", [(before(RA, m), win_board(m)) for m in A_TN_WIN]
                  + [(None, win_board(0))])  # fmt: skip
    tn += tn_rows(RA, "QUINELLA_PLACE", [(before(RA, 6), WIDE_A), (before(RA, 2), WIDE_A)])
    tn += tn_rows(RA, "BRACKET_QUINELLA", [(before(RA, 6), {"1,2": 4.4})])  # not compared
    tn += tn_rows(RB, "WIN", [(before(RB, m), win_board(m, 1.0)) for m in B_TN_WIN])
    logged: list[dict] = []
    for m in A_LOG_WIN:
        board = win_board(m)
        if m == 8:
            board = {**board, "2": 5.3}  # the logged board stamped m = 8 differs
        at = before(RA, m)
        logged += capture(RA, "WIN", at, board, at + timedelta(seconds=A_LAG[m]),
                          with_fetched=(m != 3))  # fmt: skip
        if m == 6:  # the same board fetched again later: the lag is the first fetch's
            logged += capture(RA, "WIN", at, board, at + timedelta(seconds=100))
    logged += capture(RA, "WIN", None, win_board(0), POST_A + timedelta(minutes=3))  # final
    wide_2 = {"1,2": (1.5, 1.9), "1,3": (3.0, 3.9)}  # only odds_hi differs
    logged += capture(RA, "QUINELLA_PLACE", before(RA, 6), WIDE_A, before(RA, 6)
                      + timedelta(seconds=42))  # fmt: skip
    logged += capture(RA, "QUINELLA_PLACE", before(RA, 2), wide_2, before(RA, 2)
                      + timedelta(seconds=58))  # fmt: skip
    for m in (6, 7):  # a pool Team-Nave's compared kinds do not carry: never compared
        logged += capture(RA, "BRACKET_QUINELLA", before(RA, m), {"1,2": 4.4},
                          before(RA, m) + timedelta(seconds=30))  # fmt: skip
    for m in B_LOG_WIN:
        at = before(RB, m)
        logged += capture(RB, "WIN", at, win_board(m, 1.0), at + timedelta(seconds=B_LAG))
    return tn_frame(tn), pd.DataFrame(logged)


def expected_matches() -> dict[tuple[str, str, pd.Timestamp], tuple[str, float | None]]:
    want: dict[tuple[str, str, pd.Timestamp], tuple[str, float | None]] = {}

    def put(race: str, pool: str, m: int, status: str, lag: float | None) -> None:
        want[(race, pool, ts(before(race, m)))] = (status, lag)

    for m in (12, 10, 6):
        put(RA, "WIN", m, "identical", A_LAG[m])
    put(RA, "WIN", 8, "different", A_LAG[8])
    for m in (4, 2):
        put(RA, "WIN", m, "teamnave_only", None)
    for m in (9, 5, 3, 1):
        put(RA, "WIN", m, "logged_only", A_LAG[m])
    put(RA, "QUINELLA_PLACE", 6, "identical", 42)
    put(RA, "QUINELLA_PLACE", 2, "different", 58)
    for m in (12, 10, 4):
        put(RB, "WIN", m, "identical", B_LAG)
    put(RB, "WIN", B_EXTRA, "teamnave_only", None)
    return want


def test_the_matcher_pairs_boards_by_jra_stamp_and_separates_every_status() -> None:
    """Every board of either source once, keyed by race, pool and JRA stamp: identical, differing
    (a WIN price; a Wide upper end only), Team-Nave only, logged only. LAST-ODDS, the logger's
    final board, the pool-total rows and the bracket pool are no board here; race B's Team-Nave
    board stamped at A's logged-only minute never pairs across races."""
    parity = mod("parity")
    teamnave, logged = pair_frames()

    got = parity.match_boards(teamnave, logged)

    want = expected_matches()
    seen: dict[tuple[str, str, pd.Timestamp], tuple[str, Any]] = {}
    for row in got.to_dict("records"):
        key = (str(row["race_id"]), str(row["pool"]), utc(row["stamp_utc"]))
        assert key not in seen, f"board listed twice: {key}"
        seen[key] = (str(row["status"]), row["lag_s"])
    assert set(seen) == set(want)
    for key, (status, lag) in want.items():
        assert seen[key][0] == status, key
        if lag is None:
            assert blank(seen[key][1]), (key, seen[key][1])
        else:
            assert math.isclose(float(seen[key][1]), lag, abs_tol=1e-6), (key, seen[key][1])


# (race, k) -> (Team-Nave's latest m <= post - k, the logger's, reason or None)
AGREEMENT = {
    (RA, 11): (12, 12, None),
    (RA, 6): (6, 6, None),  # stamped exactly post - 6 on both sides: inclusive
    (RA, 5): (6, 5, "teamnave_cadence"),
    (RA, 4): (4, 5, "logger_miss"),
    (RA, 3): (4, 3, "teamnave_cadence"),
    (RA, 2): (2, 3, "logger_miss"),
    (RA, 1): (2, 1, "teamnave_cadence"),
    **{(RB, k): ((12 if k == 11 else 10 if k >= 5 else 4),) * 2 + (None,) for k in CHECKPOINTS},
}


def test_the_checkpoint_agreement_takes_the_latest_stamp_at_or_before_post_minus_k() -> None:
    """Rule 1 (#1132's stamp parity, kept for the frozen v1 family): per race and k, each side's
    latest board stamped <= post - k (boundary included), each race on its own post; a
    disagreement says which side lacks the later board."""
    parity = mod("parity")
    teamnave, logged = pair_frames()

    got = parity.checkpoint_agreement(teamnave, logged, POSTS, rule=1)

    rows = [r for r in got.to_dict("records") if str(r["pool"]) == "WIN"]
    by_key = {(str(r["race_id"]), int(r["k"])): r for r in rows}
    assert len(by_key) == len(rows) == len(AGREEMENT)
    assert set(by_key) == set(AGREEMENT)
    for (race, k), (tn_m, log_m, reason) in AGREEMENT.items():
        row = by_key[(race, k)]
        assert utc(row["teamnave_stamp"]) == ts(before(race, tn_m)), (race, k)
        assert utc(row["logged_stamp"]) == ts(before(race, log_m)), (race, k)
        assert bool(row["same"]) is (reason is None), (race, k)
        if reason is None:
            assert blank(row["reason"]), (race, k, row["reason"])
        else:
            assert row["reason"] == reason, (race, k, row["reason"])


def test_as_teamnave_keeps_only_the_captures_at_team_naves_stamps() -> None:
    """The live series thinned to Team-Nave's stamps of the same race and pool: whole captures
    (pool-total rows too) kept unchanged and in order; A's logged m = 9 goes although race B's
    Team-Nave has that instant, and A's Wide keeps m = 6 and m = 2 where its Win keeps neither
    m = 2 (never logged) nor anything Team-Nave lacks."""
    parity = mod("parity")
    teamnave, logged = pair_frames()
    rows = logged[logged["pool"].isin(["WIN", "QUINELLA_PLACE"])].reset_index(drop=True)
    keep_win = {RA: {12, 10, 8, 6}, RB: {12, 10, 4}}
    keep_wide = {RA: {6, 2}}

    def kept(row: pd.Series) -> bool:
        stamp = utc(row["source_update_utc"])
        if stamp is None:
            return False
        wanted = keep_win if row["pool"] == "WIN" else keep_wide
        return any(stamp == ts(before(row["race_id"], m)) for m in wanted.get(row["race_id"], ()))

    want = rows[rows.apply(kept, axis=1)].reset_index(drop=True)
    assert 0 < len(want) < len(rows)

    got = parity.as_teamnave(rows, teamnave).reset_index(drop=True)

    pd.testing.assert_frame_equal(got[list(rows.columns)], want, check_dtype=False)


# ---------------------------------------------------------------------------------------------
# #1147: Team-Nave's lag calibrated on the overlap; availability parity through board_available
# ---------------------------------------------------------------------------------------------

# (race, pool) -> Team-Nave's stamps, and the logger's first-fetch lag per stamp (minutes before
# the post -> seconds), as pair_frames() writes them (A's m = 3 has no fetched_utc: its
# snapshot_utc, 80 s; A's m = 6 is fetched again at 100 s, its first fetch 40 s)
PAIR_TN = {(RA, "WIN"): A_TN_WIN, (RA, "QUINELLA_PLACE"): (6, 2), (RB, "WIN"): B_TN_WIN}
PAIR_LOGGED = {
    (RA, "WIN"): A_LAG,
    (RA, "QUINELLA_PLACE"): {6: 42, 2: 58},
    (RB, "WIN"): {m: B_LAG for m in B_LOG_WIN},
}
# the WIN boards both carry, by hand: A's 12, 10, 8 (prices differ: still the same stamp) and 6,
# B's 12, 10 and 4; never Wide, never a board one side lacks, never a later fetch
OVERLAP_LAGS = [A_LAG[12], A_LAG[10], A_LAG[8], A_LAG[6], B_LAG, B_LAG, B_LAG]


def own_availability(
    tn: tuple[int, ...], logged: dict[int, float], k: int, lag_s: float
) -> tuple[int | None, int | None, str | None]:
    """(Team-Nave's board, the logger's board, reason) at post - k, by the rule: Team-Nave's
    latest stamp <= post - k (out at stamp + lag_s, so by post - k + lag_s); the logger's latest
    stamp <= post - k first fetched by post - k + lag_s. Boards as minutes before the post."""
    a = min((m for m in tn if m >= k), default=None)
    b = min((m for m, s in logged.items() if m >= k and (m - k) * 60 + lag_s >= s), default=None)
    if a == b:
        return a, b, None
    if b is None or (a is not None and a < b):  # Team-Nave's board is the later
        return a, b, "late_publication" if a in logged else "logger_miss"
    return a, b, "teamnave_cadence"


# (race, pool, k) -> (Team-Nave's m, the logger's m, reason) at lag 40 s, by hand
AVAILABILITY_40 = {
    (RA, "WIN", 11): (12, 12, None),
    (RA, "WIN", 6): (6, 6, None),  # the logger's post - 6 out 40 s after it: at the decision
    (RA, "WIN", 5): (6, 6, None),  # post - 5 out only 65 s after it: post - 6 is what live had
    (RA, "WIN", 4): (4, 5, "logger_miss"),
    (RA, "WIN", 3): (4, 5, "logger_miss"),  # post - 3 out only 80 s after it
    (RA, "WIN", 2): (2, 3, "logger_miss"),
    (RA, "WIN", 1): (2, 3, "logger_miss"),  # post - 1 out only 50 s after it
    (RA, "QUINELLA_PLACE", 11): (None, None, None),  # no board on either side: the same
    (RA, "QUINELLA_PLACE", 6): (6, None, "late_publication"),  # logged 42 s after it
    (RA, "QUINELLA_PLACE", 5): (6, 6, None),
    (RA, "QUINELLA_PLACE", 4): (6, 6, None),
    (RA, "QUINELLA_PLACE", 3): (6, 6, None),
    (RA, "QUINELLA_PLACE", 2): (2, 6, "late_publication"),  # logged 58 s after it
    (RA, "QUINELLA_PLACE", 1): (2, 2, None),
    **{
        (RB, "WIN", k): ((12 if k == 11 else 10 if k >= 5 else 4),) * 2 + (None,)
        for k in CHECKPOINTS
    },  # fmt: skip
}


@pytest.mark.parametrize("lag_s", [40, 30, 61, 90, 0])
def test_the_checkpoint_agreement_compares_the_boards_available_by_the_decision(lag_s) -> None:
    """Rule 2, the default: at post - k + lag_s each side's board is the one board_available names
    (Team-Nave's out at stamp + lag_s, the logger's at its first fetch, inclusive at the decision);
    a board the logger fetched only after the decision is a late publication, one it never had a
    logger miss. By hand at 40 s; by the rule at the others."""
    parity = mod("parity")
    teamnave, logged = pair_frames()

    got = parity.checkpoint_agreement(teamnave, logged, POSTS, lag_s=lag_s)

    by_key = {(str(r["race_id"]), str(r["pool"]), int(r["k"])): r for r in got.to_dict("records")}
    want = {
        (race, pool, k): own_availability(tn, PAIR_LOGGED[(race, pool)], k, lag_s)
        for (race, pool), tn in PAIR_TN.items()
        for k in CHECKPOINTS
    }
    if lag_s == 40:
        assert want == AVAILABILITY_40  # the rule as written above, against the hand table
    assert set(by_key) == set(want) and len(got) == len(want)
    for (race, pool, k), (tn_m, log_m, reason) in want.items():
        row, where = by_key[(race, pool, k)], (race, pool, k, lag_s)
        for name, m in (("teamnave_stamp", tn_m), ("logged_stamp", log_m)):
            if m is None:
                assert blank(row[name]), (where, name, row[name])
            else:
                assert utc(row[name]) == ts(before(race, m)), (where, name, row[name])
        assert bool(row["same"]) is (reason is None), where
        if reason is None:
            assert blank(row["reason"]), (where, row["reason"])
        else:
            assert row["reason"] == reason, (where, row["reason"])
        if tn_m is None or log_m is None:
            assert blank(row["stamp_gap_min"]), (where, row["stamp_gap_min"])
        else:  # the logger's stamp less Team-Nave's, in minutes
            assert math.isclose(float(row["stamp_gap_min"]), tn_m - log_m), where
    explicit = parity.checkpoint_agreement(teamnave, logged, POSTS, rule=2, lag_s=lag_s)
    pd.testing.assert_frame_equal(explicit, got)


def test_the_lag_is_calibrated_on_the_win_boards_both_sources_carry() -> None:
    """lag_s is the median of the first-fetch lags of the WIN boards both sources carry (prices
    aside), adverse_lag_s their 90th percentile by default or the quantile asked for; Wide, a
    board one side lacks and a later fetch of a board count for nothing; no WIN board in common is
    a ValueError."""
    parity = mod("parity")
    teamnave, logged = pair_frames()
    lags = np.asarray(OVERLAP_LAGS, dtype=float)

    got = parity.lag_calibration(teamnave, logged)

    assert parity.ADVERSE_QUANTILE == 0.9
    assert math.isclose(float(got["lag_s"]), float(np.median(lags)))  # 40
    assert math.isclose(float(got["adverse_lag_s"]), float(np.percentile(lags, 90)))  # 61
    assert int(got["n_boards"]) == len(OVERLAP_LAGS)
    q75 = parity.lag_calibration(teamnave, logged, quantile=0.75)
    assert math.isclose(float(q75["adverse_lag_s"]), float(np.percentile(lags, 75)))  # 50
    assert math.isclose(float(q75["lag_s"]), float(np.median(lags)))
    # another overlap, another lag: A's boards alone
    alone = parity.lag_calibration(teamnave[teamnave["race_id"] == RA], logged)
    a_lags = np.asarray([A_LAG[12], A_LAG[10], A_LAG[8], A_LAG[6]], dtype=float)
    assert math.isclose(float(alone["lag_s"]), float(np.median(a_lags)))  # 50
    assert int(alone["n_boards"]) == 4
    lone = tn_frame(tn_rows(RA, "WIN", [(before(RA, 4), win_board(4))]))  # never logged
    with pytest.raises(ValueError):
        parity.lag_calibration(lone, logged)


def test_the_lag_file_is_private_and_reads_back(box: Box) -> None:
    """write_lag_file puts the calibration under $HORSETRACK_DATA_DIR/reports/ through
    write_report (refused inside the repository), and load_lag reads lag_s and adverse_lag_s back;
    without the file load_lag raises TeamNaveLagUnknown."""
    parity = box.load("parity")
    teamnave, logged = pair_frames()
    calibration = parity.lag_calibration(teamnave, logged)
    inside = box.repo / "docs" / parity.LAG_FILE
    with pytest.raises(reports.LicensedOutputInRepo):
        parity.write_lag_file(calibration, inside)
    assert not inside.exists()
    with pytest.raises(parity.TeamNaveLagUnknown):
        parity.load_lag()

    path = Path(parity.write_lag_file(calibration))

    assert parity.LAG_FILE == "teamnave-board-lag.json"
    assert path.resolve() == (box.data / "reports" / parity.LAG_FILE).resolve()
    assert path.is_file()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert math.isclose(float(stored["lag_s"]), 40.0)
    assert math.isclose(float(stored["adverse_lag_s"]), 61.0)
    loaded = parity.load_lag()
    assert math.isclose(float(loaded.lag_s), 40.0)
    assert math.isclose(float(loaded.adverse_lag_s), 61.0)
    assert math.isclose(float(parity.load_lag(path).lag_s), 40.0)


def test_on_team_naves_cadence_a_missing_minute_is_the_older_board_in_both_sources() -> None:
    """The live series thinned to Team-Nave's stamps (`as_teamnave`; Team-Nave lacks post - 11,
    - 6, - 5 and - 3): at post - k + Team-Nave's lag, the live board on the thinned rows
    (board_available and live_checkpoint_by_stamp) is the older Team-Nave board, aged a minute or
    more, the same stamp and prices Team-Nave's history names under its lag, where the unthinned
    series has the minute itself. The board stamped post - 7, logged 100 s after it (past the
    79 s lag), is the one place they part: availability parity calls it a late publication."""
    from horsetrack.countries.japan.board import snapshot
    from horsetrack.countries.japan.board.availability import board_available

    parity = mod("parity")
    lag_s, late = 79.0, {7: 100}
    tn_m = (14, 12, 10, 8, 7, 4, 2)
    teamnave = tn_frame(tn_rows(RA, "WIN", [(before(RA, m), win_board(m)) for m in tn_m]))
    logged = pd.DataFrame(
        [
            row
            for m in range(15, 0, -1)
            for row in capture(
                RA,
                "WIN",
                before(RA, m),
                win_board(m),
                before(RA, m) + timedelta(seconds=late.get(m, 45)),
            )
        ]  # fmt: skip
    )
    thinned = parity.as_teamnave(logged, teamnave)
    kept = {utc(s) for s in thinned["source_update_utc"]}
    assert kept == {ts(before(RA, m)) for m in tn_m}
    live_rows, all_rows = thinned.to_dict("records"), logged.to_dict("records")
    history = [
        {"race_id": RA, "pool": "WIN", "combination": r["combination"], "odds": r["odds"],
         "odds_hi": None, "status_raw": None, "snapshot_utc": r["stamp_utc"].to_pydatetime(),
         "fetched_utc": None, "source_update_utc": None}
        for r in teamnave.to_dict("records")
    ]  # fmt: skip
    # k -> the Team-Nave board (minutes before the post) at post - k, by hand
    cases = {11: 12, 7: 7, 6: 7, 5: 7, 3: 4}
    for k, m in cases.items():
        cutoff = before(RA, k)
        decide = cutoff + timedelta(seconds=lag_s)
        tn_board = board_available(history, RA, "WIN", decide, lag_s=lag_s, cutoff_utc=cutoff)
        assert tn_board.stamp_utc == before(RA, m), (k, tn_board.stamp_utc)
        assert tn_board.age_s == pytest.approx(60.0 * (m - k)), k
        full = board_available(all_rows, RA, "WIN", decide, lag_s=0, cutoff_utc=cutoff)
        live_m = 8 if k == 7 else m  # post - 7 was logged 100 s after it: not out at + 79 s
        full_m = live_m if k == 7 else k  # unthinned, the minute itself is there
        assert full.stamp_utc == before(RA, full_m), (k, full.stamp_utc)
        live = board_available(live_rows, RA, "WIN", decide, lag_s=0, cutoff_utc=cutoff)
        assert live.stamp_utc == before(RA, live_m), (k, live.stamp_utc)
        assert live.age_s == pytest.approx(60.0 * (live_m - k)), k
        want = {int(c): p for c, p in win_board(live_m).items()}
        assert {int(c): float(p) for c, p in live.odds.items()} == want, k
        board = snapshot.live_checkpoint_by_stamp(live_rows, RA, post_utc=POST_A, k=k, now=decide)
        assert board is not None and board.stamp_utc == before(RA, live_m), k
        assert board.age_s == pytest.approx(60.0 * (live_m - k)) and board.win == want, k
        if k != 7:
            assert {int(c): float(p) for c, p in tn_board.odds.items()} == want, k

    agreement = parity.checkpoint_agreement(teamnave, thinned, {RA: POST_A},
                                            checkpoints=tuple(cases), lag_s=lag_s)  # fmt: skip
    rows = {int(r["k"]): r for r in agreement.to_dict("records")}
    assert set(rows) == set(cases)
    for k in cases:
        assert bool(rows[k]["same"]) is (k != 7), k
    assert rows[7]["reason"] == "late_publication"
    assert utc(rows[7]["logged_stamp"]) == ts(before(RA, 8))


# ---------------------------------------------------------------------------------------------
# The data dir: logs, sidecars, the jravan races, the Team-Nave cache and table
# ---------------------------------------------------------------------------------------------


def _network_forbidden(*args: object, **kwargs: object) -> None:
    raise RuntimeError("real network access in an offline test")


def _real_sleep_forbidden(seconds: float) -> None:
    if seconds > 0.05:
        raise AssertionError(f"real time.sleep({seconds}): wait on the injected sleep")
    _REAL_SLEEP(seconds)


@dataclass
class Box:
    data: Path
    repo: Path
    home: Path
    held: set[date]
    monkeypatch: pytest.MonkeyPatch

    def load(self, name: str) -> Any:
        """A module under test, with the holdout stand-in on any name it imported."""
        module = mod(name)
        if hasattr(module, "is_holdout_day"):
            self.monkeypatch.setattr(module, "is_holdout_day", holdout_stand_in(self.held))
        return module


def holdout_stand_in(held: set[date]) -> Callable[[str, date], bool]:
    def is_holdout_day(country: str, day: date) -> bool:
        day = day.date() if isinstance(day, datetime) else day
        return country == "japan" and day in held

    return is_holdout_day


_REAL_POPEN = subprocess.Popen


def _no_launchctl(args: Any, *a: Any, **kw: Any) -> Any:
    argv = [str(x) for x in args] if isinstance(args, (list, tuple)) else [str(args)]
    if any("launchctl" in part or "security" in Path(part).name for part in argv):
        raise AssertionError(f"a real launchctl or keychain call in a test: {argv}")
    return _REAL_POPEN(args, *a, **kw)


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Box:
    data, repo, home = (tmp_path / n for n in ("data", "repo", "home"))
    repo.mkdir()
    home.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    monkeypatch.setenv("HORSETRACK_USER_AGENT", USER_AGENT)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(subprocess, "Popen", _no_launchctl)
    monkeypatch.setattr(time, "sleep", _real_sleep_forbidden)
    for target, attr in ((socket.socket, "connect"), (socket.socket, "connect_ex"),
                         (socket, "create_connection"), (socket, "getaddrinfo")):  # fmt: skip
        monkeypatch.setattr(target, attr, _network_forbidden)
    held: set[date] = set()
    monkeypatch.setattr(holdout_module, "is_holdout_day", holdout_stand_in(held))
    return Box(data, repo, home, held, monkeypatch)


def write_races(data: Path, rows: list[tuple[str, str]]) -> None:
    """The jravan store's races (post_time_local in JST), one row group per race day."""
    folder = data / "processed" / "jravan"
    folder.mkdir(parents=True, exist_ok=True)
    schema = arrow_schema("races")
    out = []
    for race_id, post in rows:
        _, day, venue, race_no = race_id.split(":")
        out.append({"jurisdiction": "jra", "race_id": race_id,
                    "meeting_id": race_id.rsplit(":", 1)[0], "race_date": date.fromisoformat(day),
                    "venue": venue, "race_no": int(race_no), "season": day[:4],
                    "post_time_local": post,
                    "source_race_key": f"{day[:4]}{VENUE_CODES[venue]}0101{race_no}"})  # fmt: skip
    table = pa.Table.from_pylist(out, schema=schema)
    with pq.ParquetWriter(folder / "races.parquet", schema) as writer:
        for day in sorted({r["race_date"] for r in out}):
            part = table.filter(pc.equal(table["race_date"], pa.scalar(day, pa.date32())))
            writer.write_table(part, row_group_size=part.num_rows)


def reply(kind: str, snaps: list[tuple[str, dict]]) -> bytes:
    """A ret 0 Team-Nave reply: each snapshot a JSON string with `rlsdttm`; FUKU and WIDE as
    parallel min and max lists. Combinations in the vendor's spelling ("01", "01-02")."""

    def vendor(combination: str) -> str:
        return "-".join(f"{int(p):02d}" for p in combination.split(","))

    def text(stamp: str, values: dict[str, Any]) -> str:
        body = {vendor(c): str(v) for c, v in values.items()}
        return json.dumps({**body, "rlsdttm": stamp}, separators=(",", ":"))

    name = kind.lower()
    if kind in TWO_PRICE:
        lows = [text(s, {c: v[0] for c, v in b.items()}) for s, b in snaps]
        highs = [text(s, {c: v[1] for c, v in b.items()}) for s, b in snaps]
        results = {f"{name}-min": lows, f"{name}-max": highs}
    else:
        results = {name: [text(s, b) for s, b in snaps]}
    return json.dumps({"results": results, "ret": 0, "msg": ""}).encode()


def put_reply(data: Path, race_id: str, kind: str, body: bytes) -> None:
    import zstandard

    _, day, venue, race_no = race_id.split(":")
    path = (
        data / "raw" / "teamnave" / "odds" / day / f"{VENUE_CODES[venue]}-{race_no}-{kind}.json.zst"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zstandard.ZstdCompressor(level=19).compress(body))


def table_days(data: Path) -> dict[date, bool]:
    """Race day -> is_holdout_day over every file of `teamnave_odds`."""
    out: dict[date, bool] = {}
    root = data / "processed" / "teamnave" / "teamnave_odds"
    for path in sorted(root.rglob("*.parquet")):
        table = pq.read_table(path, columns=["race_date", "is_holdout_day"])
        for day, held in zip(table["race_date"].to_pylist(), table["is_holdout_day"].to_pylist(),
                             strict=True):  # fmt: skip
            out[day] = bool(held)
    return out


# ---------------------------------------------------------------------------------------------
# The parity run on logged days (2026-11-15 before the report's first day, 2026-11-29 a holdout
# day: also one of the real holdout's days, so a reader that bypasses the stand-in agrees)
# ---------------------------------------------------------------------------------------------

RC = "jra:2026-11-28:KYO:11"
RH = "jra:2026-11-29:TOK:11"  # holdout
RE = "jra:2026-11-15:TOK:11"  # before 2026-11-21
HELD_DAY = date(2026, 11, 29)
RUN_POSTS = {RA: "15:40", RB: "16:15", RC: "15:30", RH: "15:40", RE: "15:40"}
# race -> (Team-Nave's WIN stamps, the logger's), minutes before the post
RUN_BOARDS = {
    RA: (A_TN_WIN, A_LOG_WIN),
    RB: (B_TN_WIN, B_LOG_WIN),
    RC: ((12, 6, 2), (12, 11, 6, 3)),
    RH: ((12, 8, 4), (11, 7, 3, 1)),
    RE: ((12,), (11,)),
}
# WIN share of A, B and C agreeing per k, by hand:
# A same at 11 and 6; B same everywhere; C differs at 11, 3, 2 and 1.
RUN_SHARES = {11: 2, 6: 3, 5: 2, 4: 2, 3: 1, 2: 1, 1: 1}


def post_of(race_id: str) -> datetime:
    hh, mm = (int(p) for p in RUN_POSTS[race_id].split(":"))
    day = day_of(race_id)
    return jst(day.year, day.month, day.day, hh, mm)


def put_run_data(box: Box, lag_of: Callable[[str, int], float] | None = None) -> None:
    """The run's days; each logged board first fetched `lag_of(race_id, m)` seconds after its
    stamp (50 s when None)."""
    box.held.add(HELD_DAY)
    write_races(box.data, list(RUN_POSTS.items()))
    meetings: dict[tuple[date, str], dict[int, datetime]] = {}
    for race_id, (tn, logged) in RUN_BOARDS.items():
        post = post_of(race_id)
        snaps = [(label(post - timedelta(minutes=m)), win_board(m)) for m in tn]
        put_reply(box.data, race_id, "TAN", reply("TAN", [*snaps, ("LAST-ODDS", win_board(0))]))
        _, day, venue, race_no = race_id.split(":")
        path = paths.odds_snapshot_path("jra", day, venue)
        for m in sorted(logged, reverse=True):
            at = post - timedelta(minutes=m)
            lag = 50.0 if lag_of is None else lag_of(race_id, m)
            odds_log.append_capture(path, capture(race_id, "WIN", at, win_board(m),
                                                  at + timedelta(seconds=lag)))  # fmt: skip
        odds_log.append_capture(path, capture(race_id, "WIN", None, win_board(0),
                                              post + timedelta(minutes=3)))  # fmt: skip
        meetings.setdefault((day_of(race_id), venue), {})[int(race_no)] = post
    for (day, venue), posts in meetings.items():
        sidecar = paths.odds_snapshot_path("jra", day.isoformat(), venue).with_name(
            f"{venue}.races.json"
        )
        odds_log.write_post_times(sidecar, posts, jst(day.year, day.month, day.day, 8, 0))
    box.load("tables").build()


def test_the_parity_run_states_the_share_agreeing_per_checkpoint_and_counts_holdout_days(
    box: Box,
) -> None:
    """Every logged day from 2026-11-21 (11-15 left out), the holdout day only counted: WIN's
    share per k over A, B and C (worked out by hand above), the flagged races named, the holdout
    day's date and races nowhere in the report or the registry, one registry record."""
    put_run_data(box)
    parity = box.load("parity")
    registry = default_registry("japan")
    before_ids = len(registry.records())

    result = parity.run()

    shares = {int(r["k"]): r for r in result.shares.to_dict("records") if r["pool"] == "WIN"}
    assert set(shares) == set(CHECKPOINTS)
    for k, agree in RUN_SHARES.items():
        assert int(shares[k]["races"]) == 3, k
        assert int(shares[k]["agree"]) == agree, k
        assert math.isclose(float(shares[k]["share"]), agree / 3, abs_tol=1e-9), k
    assert int(result.holdout_days) == 1

    path = Path(result.path)
    assert path.is_file() and reports.is_inside(path, box.data / "reports")
    text = path.read_text(encoding="utf-8")
    for race_id in (RA, RC):
        assert race_id in text, f"the disagreeing race {race_id} is not flagged"
    hidden = (HELD_DAY.isoformat(), HELD_DAY.strftime("%Y%m%d"), RH)
    registry_text = registry.path.read_text(encoding="utf-8")
    for token in hidden:
        assert token not in text, f"the report shows the holdout day: {token}"
        assert token not in registry_text, f"the registry shows the holdout day: {token}"

    records = registry.records()
    assert len(records) == before_ids + 1
    record = records[-1]
    assert record.ticket == 1132
    assert "teamnave" in {s.lower().replace("-", "") for s in record.sources}
    assert result.run_id


def test_the_parity_report_is_refused_inside_the_repository(box: Box) -> None:
    put_run_data(box)
    parity = box.load("parity")
    inside = box.repo / "docs" / "teamnave-parity.md"
    with pytest.raises(reports.LicensedOutputInRepo):
        parity.run(path=inside)
    assert not inside.exists()


def test_as_teamnave_reads_team_naves_stamps_from_the_store_when_none_given(box: Box) -> None:
    """Forward evaluations call it with the live rows alone: the stamps come from
    `teamnave_odds`. Race C's logged m = 11 and m = 3 go; 12 and 6 stay."""
    put_run_data(box)
    parity = box.load("parity")
    post = post_of(RC)
    rows = pd.DataFrame(
        [
            row
            for m in RUN_BOARDS[RC][1]
            for row in capture(
                RC,
                "WIN",
                post - timedelta(minutes=m),
                win_board(m),
                post - timedelta(minutes=m) + timedelta(seconds=50),
            )  # fmt: skip
        ]
    )
    kept = {utc(v) for v in parity.as_teamnave(rows)["source_update_utc"]}
    assert kept == {ts(post - timedelta(minutes=m)) for m in (12, 6)}


def test_the_parity_command_runs_on_the_logged_days_and_appends_a_record(box: Box) -> None:
    from horsetrack.cli import app

    put_run_data(box)
    box.load("parity")
    registry = default_registry("japan")
    count = len(registry.records())

    result = CliRunner().invoke(app, ["japan", "teamnave", "parity"])

    assert result.exit_code == 0, result.output
    assert len(registry.records()) == count + 1
    assert list((box.data / "reports").rglob("*")), "no private report written"


# #1147: the logger's first-fetch lag per (race, m) on the run's days. The WIN boards both
# sources carry on the development days (A: 12, 10, 8, 6; B: 12, 10, 4; C: 12, 6) have these
# lags; every other logged board (logged only, and the holdout and pre-2026-11-21 races) 500 s,
# so counting one of them would move the median. Sorted: 30 35 40 45 79 85 95 100 110: median
# 79, 90th percentile 100 + 0.2 x 10 = 102.
RUN_LAGS = {(RA, 12): 45, (RA, 10): 79, (RA, 8): 85, (RA, 6): 40, (RB, 12): 30, (RB, 10): 35,
            (RB, 4): 110, (RC, 12): 100, (RC, 6): 95}  # fmt: skip
RUN_LAG, RUN_ADVERSE = 79.0, 102.0


def run_lag(race_id: str, m: int) -> float:
    return float(RUN_LAGS.get((race_id, m), 500))


def run_shares(lag_s: float) -> dict[int, int]:
    """Races (A, B, C) agreeing per k under availability parity at `lag_s`, by the rule."""
    out = {k: 0 for k in CHECKPOINTS}
    for race_id in (RA, RB, RC):
        tn, logged = RUN_BOARDS[race_id]
        lags = {m: run_lag(race_id, m) for m in logged}
        for k in CHECKPOINTS:
            out[k] += own_availability(tn, lags, k, lag_s)[2] is None
    return out


def test_the_parity_run_calibrates_team_naves_lag_and_scores_availability_parity_at_it(
    box: Box,
) -> None:
    """Rule 2 (the default run): the lag calibrated on the development days' common WIN boards
    (the holdout day never read) is written privately beside the report (lag_s 79, adverse_lag_s
    102), availability parity is scored at lag_s (`shares`) and at adverse_lag_s
    (`adverse_shares`), and the record, of a family other than #1132's, carries both lags. Rule 1
    reruns #1132's stamp parity under its own v1 family."""
    put_run_data(box, run_lag)
    parity = box.load("parity")
    registry = default_registry("japan")
    nominal, adverse = run_shares(RUN_LAG), run_shares(RUN_ADVERSE)
    # by hand: {11: 3, 6: 2, 5: 3, 4: 1, 3: 2, 2: 1, 1: 1} and C's post - 6 (95 s) counted at 102
    assert nominal == {11: 3, 6: 2, 5: 3, 4: 1, 3: 2, 2: 1, 1: 1}
    assert adverse == {**nominal, 6: 3}
    assert nominal != RUN_SHARES  # premise: availability parity is not stamp parity here

    result = parity.run()

    lag_file = box.data / "reports" / parity.LAG_FILE
    stored = json.loads(lag_file.read_text(encoding="utf-8"))
    assert math.isclose(float(stored["lag_s"]), RUN_LAG)
    assert math.isclose(float(stored["adverse_lag_s"]), RUN_ADVERSE)
    assert int(stored["n_boards"]) == len(RUN_LAGS)
    assert math.isclose(float(parity.load_lag().adverse_lag_s), RUN_ADVERSE)
    for got, want in ((result.shares, nominal), (result.adverse_shares, adverse)):
        win = {int(r["k"]): r for r in got.to_dict("records") if r["pool"] == "WIN"}
        assert set(win) == set(CHECKPOINTS)
        for k, agree in want.items():
            assert (int(win[k]["races"]), int(win[k]["agree"])) == (3, agree), (k, want)
    record = registry.records()[-1]
    assert record.family_id != "japan-teamnave-parity-v1"
    assert math.isclose(float(record.params["lag_s"]), RUN_LAG)
    assert math.isclose(float(record.params["adverse_lag_s"]), RUN_ADVERSE)
    registry_text = registry.path.read_text(encoding="utf-8")
    assert HELD_DAY.isoformat() not in registry_text and RH not in registry_text

    frozen = parity.run(rule=1)

    win = {int(r["k"]): r for r in frozen.shares.to_dict("records") if r["pool"] == "WIN"}
    assert {k: int(win[k]["agree"]) for k in CHECKPOINTS} == RUN_SHARES
    assert registry.records()[-1].family_id == "japan-teamnave-parity-v1"


# ---------------------------------------------------------------------------------------------
# `fetch --days new`: only the days not yet in the table, holdout days included, under the lock
# ---------------------------------------------------------------------------------------------

IN_TABLE = ["jra:2026-11-28:KYO:01", "jra:2026-11-28:KYO:02"]
NEW_DEV = ["jra:2026-12-05:NAK:01", "jra:2026-12-05:HSN:11"]
NEW_HELD = ["jra:2026-12-06:NAK:11"]  # a holdout day (the real rule's too)
NOW = jst(2026, 12, 7, 10, 0)  # every day above is over


class FakeApi:
    def __init__(self, now: Callable[[], datetime]) -> None:
        self.now = now
        self.hits: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form.get("tncid") == CLUB and form.get("tncpw") == PASSWORD
        opdt, kind = form["opdt"], form["kind"]
        race_id = f"jra:{opdt[:4]}-{opdt[4:6]}-{opdt[6:]}:{CODE_VENUES[form['rcs']]}:{form['rno']}"
        self.hits.append((race_id, kind))
        stamp = f"{opdt}1000"
        if kind in TWO_PRICE:
            board: dict = (
                {"1": (1.2, 1.5), "2": (2.0, 2.6)} if kind == "FUKU" else {"1,2": (3.0, 3.5)}
            )
        elif kind in ("TAN",):
            board = {"1": 2.4, "2": 3.1}
        elif kind == "SANFUKU":
            board = {"1,2,3": 12.0}
        else:
            board = {"1,2": 6.6}
        body = reply(kind, [(stamp, board), ("LAST-ODDS", board)])
        return httpx.Response(200, content=body, headers={"Content-Type": "application/json"})


@dataclass
class Fake:
    t: float = 0.0

    def now(self) -> datetime:
        return NOW + timedelta(seconds=self.t)

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))

    def monotonic(self) -> float:
        return 10_000.0 + self.t


@pytest.fixture
def offline(box: Box) -> tuple[Any, FakeApi]:
    """The CLI's fetch on the fake API, clock, disk and login (the race list is the CLI's own)."""
    fetch = box.load("fetch")
    clock = Fake()
    api = FakeApi(clock.now)
    box.monkeypatch.setattr(fetch, "utc_now", clock.now)
    box.monkeypatch.setattr(fetch, "keychain_credentials", lambda: (CLUB, PASSWORD))
    real_run = fetch.run

    def offline_run(races: pd.DataFrame, **kwargs: Any) -> Any:
        kwargs.update(credentials=lambda: (CLUB, PASSWORD),
                      transport=httpx.MockTransport(api.handler), now=clock.now,
                      sleep=clock.sleep, clock=clock.monotonic,
                      free_bytes=lambda path: PLENTY)  # fmt: skip
        return real_run(races, **kwargs)

    box.monkeypatch.setattr(fetch, "run", offline_run)
    return fetch, api


@contextmanager
def held_lock(raw: Path) -> Iterator[None]:
    """Another Team-Nave fetch running: an exclusive flock on raw/teamnave/_fetch.lock
    (docs/specs/teamnave.md, Requests)."""
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "_fetch.lock", "a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def test_fetch_days_new_requests_only_days_not_in_the_table_holdout_days_included(
    box: Box, offline: tuple[Any, FakeApi]
) -> None:
    """11-28 is in `teamnave_odds` (its TAN only): nothing of it is asked for, though six kinds
    of it are not cached. 12-05 and the holdout day 12-06 are new: every pulled kind of each of
    their races, once. With another fetch holding the lock the command exits non-zero, sends
    nothing and leaves the table as it was; once released it runs, `build` lands both days
    (12-06 flagged), and a second run asks for nothing."""
    from horsetrack.cli import app

    _, api = offline
    box.held.add(date(2026, 12, 6))
    write_races(box.data, [(r, "15:30") for r in (*IN_TABLE, *NEW_DEV, *NEW_HELD)])
    for race_id in IN_TABLE:
        put_reply(box.data, race_id, "TAN", reply("TAN", [("202611281000", {"1": 2.0})]))
    box.load("tables").build()
    assert set(table_days(box.data)) == {date(2026, 11, 28)}
    runner = CliRunner()
    raw = box.data / "raw" / "teamnave"

    with held_lock(raw):
        refused = runner.invoke(app, ["japan", "teamnave", "fetch", "--days", "new"])
    assert refused.exit_code != 0, refused.output
    assert api.hits == [], "a request while another fetch held the lock"
    assert set(table_days(box.data)) == {date(2026, 11, 28)}

    result = runner.invoke(app, ["japan", "teamnave", "fetch", "--days", "new"])
    assert result.exit_code == 0, result.output
    want = {(race_id, kind) for race_id in (*NEW_DEV, *NEW_HELD) for kind in PULLED}
    assert sorted(api.hits) == sorted(want), "requests beyond (or short of) the new days"
    assert not any(day_of(r) == date(2026, 11, 28) for r, _ in api.hits)

    built = runner.invoke(app, ["japan", "teamnave", "build"])
    assert built.exit_code == 0, built.output
    assert table_days(box.data) == {
        date(2026, 11, 28): False,
        date(2026, 12, 5): False,
        date(2026, 12, 6): True,
    }

    again = runner.invoke(app, ["japan", "teamnave", "fetch", "--days", "new"])
    assert again.exit_code == 0, again.output
    assert len(api.hits) == len(want), "a day already in the table was asked for again"


# ---------------------------------------------------------------------------------------------
# The LaunchAgent: installed by a command the owner runs; launchctl is a seam, never run here
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def local_zone() -> Iterator[Callable[[str], None]]:
    saved = os.environ.get("TZ")

    def set_zone(name: str) -> None:
        os.environ["TZ"] = name
        time.tzset()

    yield set_zone
    if saved is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = saved
    time.tzset()


@pytest.mark.parametrize("zone", ["Asia/Tokyo", "UTC"])
def test_install_agent_writes_a_plist_fetching_new_days_then_building_twice_a_day(
    box: Box, local_zone: Callable[[str], None], zone: str
) -> None:
    """One plist under $HOME/Library/LaunchAgents, loaded through `forward.launchctl`: its job
    runs `teamnave fetch --days new` and then `teamnave build`, at 09:00 JST and at one evening
    time 16:45-18:00 JST (about 30 minutes after the last race), in the Mac's own zone."""
    from horsetrack.cli import app

    local_zone(zone)
    forward = box.load("forward")
    calls: list[list[str]] = []

    def fake_launchctl(args: list[str]) -> int:
        calls.append([str(a) for a in args])
        return 0

    box.monkeypatch.setattr(forward, "launchctl", fake_launchctl)

    result = CliRunner().invoke(app, ["japan", "teamnave", "install-agent"])

    assert result.exit_code == 0, result.output
    agents = box.home / "Library" / "LaunchAgents"
    plists = sorted(agents.glob("*.plist"))
    assert len(plists) == 1, plists
    assert Path(forward.plist_path()) == plists[0]
    plist = plistlib.loads(plists[0].read_bytes())
    assert any("bootstrap" in c and str(plists[0]) in c for c in calls), calls

    joined = " ".join(plist["ProgramArguments"])
    fetch_at = joined.find("teamnave fetch --days new")
    build_at = joined.find("teamnave build")
    assert fetch_at >= 0 and build_at > fetch_at, joined

    intervals = plist["StartCalendarInterval"]
    intervals = [intervals] if isinstance(intervals, dict) else intervals
    offset = 0 if zone == "Asia/Tokyo" else 9 * 60
    times = {((i["Hour"] * 60 + i["Minute"] + offset) % (24 * 60)) for i in intervals}
    assert 9 * 60 in times, sorted(times)
    evening = times - {9 * 60}
    assert len(evening) == 1, sorted(times)
    assert 16 * 60 + 45 <= evening.pop() <= 18 * 60, sorted(times)


# ---------------------------------------------------------------------------------------------
# `fetch --days new` as the LaunchAgent runs it (`fetch --days new && build`) on a moving clock:
# a meeting Team-Nave always refuses, transient failures, and the evening and settle runs
# ---------------------------------------------------------------------------------------------
# Contract pinned here (review round of PR #1139):
#   Permanent refusal: Team-Nave answers a race it does not hold (a meeting cancelled after its
#   card reached the jravan races table) `{"ret": -100, "msg": "Parameters error."}` for every
#   kind. A ret -100 reply for a race whose day is over is permanent: it never stops the run
#   (no MAX_ERROR_STREAK stop, no `stopped`, exit 0), and once a run has recorded it, `--days new`
#   asks for that race x kind at most once more (a bounded retry) and never after.
#   Transient: an HTTP 5xx, a timeout, or ret -205 (the licence in use) is never permanent: #1129's
#   stops are kept (ret -205 at once, MAX_ERROR_STREAK failures in a row) and a later `--days new`
#   asks for the failed race x kind again.
#   Settling: a day pulled before 09:00 JST the next day is noted in raw/teamnave/_early.json;
#   the first `--days new` at or after then re-requests every race x kind of it and the day
#   leaves the note, a permanently refused race not holding it there.

REFUSAL = {"ret": -100, "msg": "Parameters error."}
LICENCE = {"ret": -205, "msg": "Authentication license quantity over error."}
DAY_1, DAY_2 = date(2026, 12, 5), date(2026, 12, 6)  # DAY_2 a holdout day (the real rule's too)
CANCELLED = [f"jra:2026-12-05:CKY:{n:02d}" for n in range(1, 7)]  # first in race_id order
GOOD_1 = ["jra:2026-12-05:NAK:01", "jra:2026-12-05:NAK:02"]
GOOD_2 = ["jra:2026-12-06:NAK:01", "jra:2026-12-06:NAK:11"]


class ScriptedApi(FakeApi):
    """FakeApi plus scripted trouble: every kind of a race in `refused` answers ret -100; a
    (race, kind) in `trouble` answers "503" (HTTP 503), "timeout" (a read timeout) or "ret-205"
    (once, then served). Every attempt is a hit, retries included."""

    def __init__(self, now: Callable[[], datetime]) -> None:
        super().__init__(now)
        self.refused: set[str] = set()
        self.trouble: dict[tuple[str, str], str] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        served = super().handler(request)  # checks the login, records the hit
        key = self.hits[-1]
        if key[0] in self.refused:
            return httpx.Response(200, json=REFUSAL)
        trouble = self.trouble.get(key)
        if trouble == "503":
            return httpx.Response(503, text="synthetic: service unavailable")
        if trouble == "timeout":
            raise httpx.ReadTimeout("synthetic: read timed out", request=request)
        if trouble == "ret-205":
            del self.trouble[key]
            return httpx.Response(200, json=LICENCE)
        return served


@dataclass
class Moving:
    """The wall clock, set by the test between runs; injected sleeps advance it and a monotonic
    clock that never goes back."""

    at: datetime
    t: float = 0.0
    mono: float = 10_000.0

    def now(self) -> datetime:
        return self.at + timedelta(seconds=self.t)

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))
        self.mono += max(0.0, float(seconds))

    def monotonic(self) -> float:
        return self.mono

    def set(self, at: datetime) -> None:
        self.at, self.t = at, 0.0


@dataclass
class Agent:
    """The LaunchAgent's job through the CLI: `fetch --days new`, then `build` when it exits 0."""

    box: Box
    api: ScriptedApi
    clock: Moving
    runner: CliRunner

    def run(self, at: datetime) -> tuple[int, set[tuple[str, str]]]:
        """(the fetch's exit code, the (race, kind) requested by this run)."""
        from horsetrack.cli import app

        self.clock.set(at)
        first = len(self.api.hits)
        fetched = self.runner.invoke(app, ["japan", "teamnave", "fetch", "--days", "new"])
        sent = set(self.api.hits[first:])
        if fetched.exit_code == 0:
            self.box.load("tables")  # the holdout stand-in on the build
            built = self.runner.invoke(app, ["japan", "teamnave", "build"])
            assert built.exit_code == 0, built.output
        return fetched.exit_code, sent

    def noted(self, day: date) -> bool:
        """Whether raw/teamnave/_early.json notes `day`."""
        path = self.box.data / "raw" / "teamnave" / "_early.json"
        return path.is_file() and day.isoformat() in path.read_text(encoding="utf-8")


@pytest.fixture
def agent(box: Box) -> Agent:
    fetch = box.load("fetch")
    clock = Moving(NOW)
    api = ScriptedApi(clock.now)
    box.monkeypatch.setattr(fetch, "utc_now", clock.now)
    box.monkeypatch.setattr(fetch, "keychain_credentials", lambda: (CLUB, PASSWORD))
    real_run = fetch.run

    def offline_run(races: pd.DataFrame, **kwargs: Any) -> Any:
        kwargs.update(credentials=lambda: (CLUB, PASSWORD),
                      transport=httpx.MockTransport(api.handler), now=clock.now,
                      sleep=clock.sleep, clock=clock.monotonic,
                      free_bytes=lambda path: PLENTY)  # fmt: skip
        return real_run(races, **kwargs)

    box.monkeypatch.setattr(fetch, "run", offline_run)
    return Agent(box, api, clock, CliRunner())


def every_kind(races: list[str]) -> set[tuple[str, str]]:
    return {(race_id, kind) for race_id in races for kind in PULLED}


@pytest.mark.parametrize(
    "good_on_day_1", [GOOD_1, []], ids=["one-venue-cancelled", "day-cancelled"]
)
def test_a_meeting_team_nave_always_refuses_neither_stops_the_nightly_pull_nor_is_asked_forever(
    agent: Agent, good_on_day_1: list[str]
) -> None:
    """12-05's CKY meeting (6 races, first in race_id order, so 5 refusals come in a row) answers
    ret -100 to every kind. The nightly job still exits 0, pulls every kind of 12-05's other
    venue and of the newer day 12-06 (a holdout day), and its build lands both days (12-06
    flagged); a day that only the cancelled meeting raced stays out of the table. The refused
    races are asked for at most once more, and the run after that sends nothing at all."""
    box, api = agent.box, agent.api
    box.held.add(DAY_2)
    write_races(box.data, [(r, "15:30") for r in (*CANCELLED, *good_on_day_1, *GOOD_2)])
    api.refused = set(CANCELLED)
    good = every_kind([*good_on_day_1, *GOOD_2])
    refused = every_kind(CANCELLED)

    code, sent = agent.run(NOW)
    assert code == 0, "a permanently refused meeting stopped the nightly fetch"
    assert good <= sent, f"not requested: {sorted(good - sent)}"
    assert sent <= good | refused
    want_days = {DAY_2: True, **({DAY_1: False} if good_on_day_1 else {})}
    assert table_days(box.data) == want_days

    code, again = agent.run(NOW + timedelta(hours=7))
    assert code == 0
    assert again <= refused, f"a pulled race asked again: {sorted(again - refused)}"
    retried = [key for key in api.hits if key in refused]
    assert all(retried.count(key) <= 2 for key in refused), "a refusal asked for over two runs"

    code, third = agent.run(NOW + timedelta(days=1))
    assert code == 0
    assert third == set(), f"the refused races are asked for again and again: {sorted(third)}"
    assert table_days(box.data) == want_days


@pytest.mark.parametrize("trouble", ["503", "timeout", "ret-205"])
def test_a_transient_failure_is_never_taken_as_permanent_and_is_asked_again(
    agent: Agent, trouble: str
) -> None:
    """12-05 (6 NAK races, every kind answering normally) with TAN failing transiently over two
    nightly runs: HTTP 503 or a timeout on every race (5 failures in a row: #1129's stop), or
    ret -205 on the first race (the licence in use: a stop at once). Each of those runs stops
    and exits non-zero, so the job does not build. Once Team-Nave answers again, the third run
    still asks for every race x kind that failed (two recorded failures make nothing
    permanent), pulls the day and exits 0; the build lands it and a rerun sends nothing."""
    box, api = agent.box, agent.api
    races = [f"jra:2026-12-05:NAK:{n:02d}" for n in range(1, 7)]
    write_races(box.data, [(r, "15:30") for r in races])
    keys = {(races[0], "TAN")} if trouble == "ret-205" else {(r, "TAN") for r in races}
    failed: set[tuple[str, str]] = set()
    sent_all: set[tuple[str, str]] = set()
    for at in (NOW, NOW + timedelta(hours=7)):
        api.trouble = dict.fromkeys(keys, trouble)
        code, sent = agent.run(at)
        assert code != 0, "a transient failure did not stop the run"
        assert sent & keys, "no failing race and kind was requested"
        failed |= sent & keys
        sent_all |= sent
        assert table_days(box.data) == {}

    api.trouble.clear()
    code, again = agent.run(NOW + timedelta(days=1))
    assert code == 0
    assert failed <= again, f"a transient failure not asked again: {sorted(failed - again)}"
    assert every_kind(races) <= sent_all | again
    assert table_days(box.data) == {DAY_1: False}

    code, last = agent.run(NOW + timedelta(days=1, hours=7))
    assert code == 0 and last == set()


# Today 2026-12-05: its last post 16:30 JST, so it is listed from 17:00 JST.
TODAY_POSTS = {"jra:2026-12-05:NAK:01": "10:05", "jra:2026-12-05:NAK:11": "15:25",
               "jra:2026-12-05:HSN:12": "16:30"}  # fmt: skip
TODAY_REFUSED = "jra:2026-12-05:CKY:01"  # a race of a meeting cancelled after its card


@pytest.mark.parametrize("refused", [False, True], ids=["all-served", "one-race-refused"])
def test_the_evening_run_pulls_today_and_the_settle_run_pulls_it_again_once(
    agent: Agent, refused: bool
) -> None:
    """Today is listed only once every post is 30 minutes past: the run at 16:55 JST sends
    nothing; at 17:00 it asks for every race x kind of today and notes the day as early. A run
    at 08:59 JST the next day sends nothing; the first at 09:00 asks for every race x kind of
    the day again (the settle refresh) and the day leaves the note; the run after sends nothing.
    A race Team-Nave refuses (ret -100) on that day neither stops a run nor keeps the day noted,
    so the settle refresh does not repeat."""
    box, api = agent.box, agent.api
    posts = dict(TODAY_POSTS)
    if refused:
        posts[TODAY_REFUSED] = "10:10"
        api.refused = {TODAY_REFUSED}
    write_races(box.data, list(posts.items()))
    served = every_kind(list(TODAY_POSTS))
    allowed = every_kind(list(posts))

    code, sent = agent.run(jst(2026, 12, 5, 16, 55))
    assert code == 0 and sent == set(), "today listed before its last post was 30 minutes past"
    assert not agent.noted(DAY_1)

    code, sent = agent.run(jst(2026, 12, 5, 17, 0))
    assert code == 0
    assert served <= sent <= allowed, sorted(served ^ (sent & served))
    assert agent.noted(DAY_1), "a day pulled before it settled is not noted"
    assert table_days(box.data) == {DAY_1: False}

    code, sent = agent.run(jst(2026, 12, 6, 8, 59))
    assert code == 0 and sent == set(), "a request before the day settled"
    assert agent.noted(DAY_1)

    code, sent = agent.run(jst(2026, 12, 6, 9, 0))
    assert code == 0
    assert served <= sent <= allowed, f"the settle refresh missed {sorted(served - sent)}"
    assert not agent.noted(DAY_1), "the day stays noted after its settle refresh"

    code, sent = agent.run(jst(2026, 12, 6, 17, 15))
    assert code == 0 and sent == set(), f"the settle refresh repeats: {sorted(sent)}"
    code, sent = agent.run(jst(2026, 12, 7, 9, 0))
    assert code == 0 and sent == set()
    assert table_days(box.data) == {DAY_1: False}
