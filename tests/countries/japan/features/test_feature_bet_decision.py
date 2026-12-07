"""Ticket #1290: the betting-time decision `BET` in the feature store, d = post_utc - 66 s (owner
2026-12-07: the placer submits around post - 1.1 min, 即PAT closes at post - 1), the latest board
available at d, next to T-10 and T-3 (which stay as they are).

Contract pinned here (the coder follows it; store, CLI, fill and body_weight in their modules):

- `market` builds at BET (`store.build_concept("market", "BET", year)`), on the same one official
  stream and availability-first selection as at T-3 and T-10 (a carried board out at its stamp +
  its pool's lag of the logger lag model, `market_synth.LAGS`: Win 20 s, Place 80 s; a logged board
  at its first fetch). So at BET a Win board stamped T-2 is out at post - 100 s, by d; one stamped
  T-1 is not (stamped after d); a Place board stamped T-2 is out only at post - 40 s, after d,
  though stamped before it.
- Grid points keep their own fixed times: at BET the points up to d end at t2 (post - 120 s), t1
  is `not_yet_available`; a point holds the boards out by its own time.
- Every feature "at d" reads the pool's board out by the instant d itself: `<p>_board_age_s`,
  `<p>_update_gap_s`, the "d" end of `<p>_phase_t5_d` and the windows [s, d] of velocity,
  acceleration, updates and elapsed (s = max(d - W, T-15)). At T-3 and T-10 d is a grid point, so
  nothing changes there.
- `<p>_board_age_s` = d - the stamp of the pool's board out by d, in seconds.
  `<p>_update_gap_s` (#1290) = d - the stamp of the pool's last distinct update out by d: the
  newest board out by d whose prices differ from those of the pool's board before it (by stamp;
  the first board is an update), in seconds. A board that repeats its predecessor's prices under a
  newer stamp keeps the age small and the gap growing (a stale board); no board out by d:
  `not_yet_available`.
- Before Team-Nave (2020-09-26) JRA-VAN's last pre-close board (about T-6) is the board at d, with
  its age.
- Parity at BET: on a logged day `features.parity.parity(..., decision="BET")` answers "parity",
  the live builder handed per race only the log rows fetched by d (and, as at T-3, the whole day's
  rows change nothing at d).

Data: market_synth's world under tmp, HORSETRACK_DATA_DIR there, holdout days stood in. Expected
values are worked out by hand from the race descriptions (prices read through float32, as the
concept reads every price), never by calling the code under test. "T-m" is m minutes before post.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket changes)
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Reason
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import market_synth as ms
from market_synth import Race, runner_page

NAME = "market"
BET = "BET"
BET_S = 66  # d = post_utc - 66 s
NY = Reason.NOT_YET_AVAILABLE.value
TOL = 1e-6  # ln shares from float32 prices
HELD = date(2026, 11, 15)  # stood in as the one holdout day (no race on it)
FETCH = timedelta(seconds=45)


def f32(x: float) -> float:
    return float(np.float32(x))


def ln_shares(odds: Sequence[float]) -> dict[int, float]:
    """ln q_h, q_h = (1/O_h) / sum (1/O_j), the prices read through float32."""
    inv = {h: 1.0 / f32(o) for h, o in enumerate(odds, start=1)}
    total = sum(inv.values())
    return {h: math.log(v / total) for h, v in inv.items()}


# ---------------------------------------------------------------------------------------------
# The races
# ---------------------------------------------------------------------------------------------


# JV (2019, before Team-Nave): JRA-VAN alone, Win and Place at T-17, T-11 and T-6, its last
# pre-close board. At BET (d = post - 66 s) both pools hold the T-6 board, 294 s old.
JV = Race("jra:2019-06-01:TOK:01", "10:05", 3, 1)


def jv_win(m: int) -> tuple[float, ...]:
    return (round(2.0 + 0.1 * m, 1), round(4.0 - 0.1 * m, 1), 8.0)


def jv_place(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (round(1.2 + 0.1 * (m % 5), 1), 1.6, round(2.2 + 0.1 * (m % 4), 1))
    return lo, tuple(round(x + 0.5, 1) for x in lo)


for _m in (17, 11, 6):
    JV.jv.append(runner_page("WIN", JV.t(_m), jv_win(_m)))
    JV.jv.append(runner_page("PLACE", JV.t(_m), *jv_place(_m)))


# TNA (2021): Team-Nave Win and Place every minute T-15 .. T-1, every board new prices.
# At BET: Win (lag 20 s) holds T-2 (out post - 100 s; T-1 is stamped after d); Place (lag 80 s)
# holds T-3 (out post - 100 s; T-2 is out at post - 40 s, after d). At t2 (post - 120 s): Win T-3,
# Place T-4. At t5 (post - 300 s): Win T-6, Place T-7.
def tn_win(m: int) -> tuple[float, ...]:
    return (round(2.0 + 0.1 * m, 1), round(3.0 + 0.1 * (m * m % 7), 1), round(6.0 - 0.1 * m, 1))


def tn_place(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (
        round(1.2 + 0.1 * (m % 4), 1),
        round(1.5 + 0.1 * (m * 3 % 5), 1),
        round(2.0 + 0.1 * (m % 3), 1),
    )
    return lo, tuple(round(x + 0.5, 1) for x in lo)


TNA = Race("jra:2021-06-05:TOK:01", "10:10", 3, 2)
for _m in range(15, 0, -1):
    TNA.tn.append(runner_page("WIN", TNA.t(_m), tn_win(_m)))
    TNA.tn.append(runner_page("PLACE", TNA.t(_m), *tn_place(_m)))


# TNB (2021): as TNA, but the Win boards stamped T-5, T-4, T-3 and T-2 repeat T-6's prices (T-1
# moves again): a board re-stamped without a price change. Place moves every minute.
STALE = (5, 4, 3, 2)


def tnb_win(m: int) -> tuple[float, ...]:
    return tn_win(6) if m in STALE else tn_win(m)


TNB = Race("jra:2021-06-05:TOK:02", "10:40", 3, 3)
for _m in range(15, 0, -1):
    TNB.tn.append(runner_page("WIN", TNB.t(_m), tnb_win(_m)))
    TNB.tn.append(runner_page("PLACE", TNB.t(_m), *tn_place(_m)))


# LG (2026-11-28, a logged development day): our logs only, Win and Place every minute T-17 ..
# T-1, each first fetched 45 s after its stamp, except the Win page stamped T-2, first fetched
# 60 s after it (post - 60 s, after d). At BET: Win holds T-3 (fetched post - 135 s), Place T-2
# (fetched post - 75 s). The T-1 pages are fetched after d.
DAY = date(2026, 11, 28)
LATE_WIN = 2


def lg_win(m: int) -> tuple[float, ...]:
    return (round(2.0 + 0.1 * m, 1), 3.5, round(5.0 + 0.1 * (m % 3), 1), 9.0)


def lg_place(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (round(1.2 + 0.1 * (m % 4), 1), 1.8, 2.4, 3.0)
    return lo, tuple(round(x + 0.6, 1) for x in lo)


LG = Race("jra:2026-11-28:KYO:01", "10:05", 4, 10)
for _m in range(17, 0, -1):
    _s = LG.t(_m)
    _win_at = _s + (timedelta(seconds=60) if _m == LATE_WIN else FETCH)
    LG.log.append(runner_page("WIN", _s, lg_win(_m), fetched=_win_at))
    LG.log.append(runner_page("PLACE", _s, *lg_place(_m), fetched=_s + FETCH))

RACES = (JV, TNA, TNB, LG)
YEARS = (2019, 2021, 2026)


# ---------------------------------------------------------------------------------------------
# Fixtures and readers
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory):
    """The world written once, `market` built at T-3 for every year, and at BET where it builds:
    yields (data dir, the BET build's error or None)."""
    root = (tmp_path_factory.mktemp("market-bet") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, {HELD})
        ms.write_world(root, RACES, held={HELD})
        ms.write_logs(root, [LG])
        for year in YEARS:
            build_concept(NAME, "T-3", year)
        error = None
        try:
            for year in YEARS:
                build_concept(NAME, BET, year)
        except (KeyError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        yield root, error


def rows_at(world, decision: str, year: int) -> dict[tuple[str, str], dict]:
    root, error = world
    if decision == BET:
        assert error is None, f"market is not built at {BET}: {error}"
    return syn.by_key(syn.read_store(root, NAME, decision, year))


def present(row: dict, name: str, expected: float, *, tol: float = 1e-9) -> None:
    assert name in row and name + "__reason" in row, f"{name}: not built"
    got, why = row[name], row[name + "__reason"]
    assert not syn.isnull(got), f"{name}: missing ({why}), expected {expected}"
    assert syn.isnull(why), f"{name}: present with a reason {why!r}"
    assert float(got) == pytest.approx(expected, abs=tol), name


def missing(row: dict, name: str, reason: str) -> None:
    assert name in row and name + "__reason" in row, f"{name}: not built"
    assert syn.isnull(row[name]), f"{name}: {row[name]}, expected missing ({reason})"
    assert row[name + "__reason"] == reason, (name, row[name + "__reason"])


def card_of(root: Path, day: date) -> pd.DataFrame:
    table = pq.read_table(syn.frame_path(root, "runners", "spine", f"{day.year}.parquet"))
    card = table.filter(pc.equal(table["race_date"], day)).to_pandas()
    return card.assign(bracket=card["horse_no"].astype(int))


def logs_of(root: Path, day: date) -> pd.DataFrame:
    return pq.read_table(ms.log_path(root, day)).to_pandas()


def seen_by_bet(logs: pd.DataFrame, card: pd.DataFrame) -> pd.DataFrame:
    """The log rows fetched by their race's d = post_utc - 66 s: what live holds at BET."""
    post = card.drop_duplicates("race_id").set_index("race_id")["post_utc"]
    d = pd.to_datetime(logs["race_id"].map(post), utc=True) - timedelta(seconds=BET_S)
    fetched = pd.to_datetime(logs["fetched_utc"], utc=True)
    keep = (fetched.notna() & d.notna() & (fetched <= d)).to_numpy()
    return logs.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# The board at d: availability first, the latest out by d
# ---------------------------------------------------------------------------------------------


def test_the_boards_at_bet_are_the_latest_out_by_d_each_pool_its_own(world) -> None:
    """TNA at BET: Win T-2 (54 s old at d), Place T-3 (114 s: its T-2 board, stamped before d, is
    out only after d); the grid points keep their own times (t2: Win T-3, Place T-4; t1 after d)."""
    got = rows_at(world, BET, 2021)
    win_d, place_d = ln_shares(tn_win(2)), ln_shares(tn_place(3)[0])
    win_t2, place_t2 = ln_shares(tn_win(3)), ln_shares(tn_place(4)[0])
    win_t5, place_t5 = ln_shares(tn_win(6)), ln_shares(tn_place(7)[0])
    assert any(abs(win_d[h] - win_t2[h]) > 1e-3 for h in (1, 2, 3))  # d and t2 differ
    assert any(abs(place_d[h] - place_t2[h]) > 1e-3 for h in (1, 2, 3))
    for h in (1, 2, 3):
        row = got[TNA.key(h)]
        present(row, "win_board_age_s", 120.0 - BET_S)
        present(row, "place_board_age_s", 180.0 - BET_S)
        present(row, "win_ln_share_t2", win_t2[h], tol=TOL)
        present(row, "place_ln_share_t2", place_t2[h], tol=TOL)
        missing(row, "win_ln_share_t1", NY)
        missing(row, "place_ln_share_t1", NY)
        present(row, "win_phase_t5_d", win_d[h] - win_t5[h], tol=TOL)
        present(row, "place_phase_t5_d", place_d[h] - place_t5[h], tol=TOL)


def test_the_windows_at_bet_end_at_d_on_the_boards_out_by_then(world) -> None:
    """TNA at BET, W = 5: s = d - 5 min = post - 366 s. Win: the board out by s is T-7, then T-6
    .. T-2 come out by d (six boards); Place: T-8 out by s, then T-7 .. T-3 (six boards)."""
    got = rows_at(world, BET, 2021)
    y = {m: ln_shares(tn_win(m)) for m in range(1, 16)}
    yp = {m: ln_shares(tn_place(m)[0]) for m in range(1, 16)}
    for h in (1, 2, 3):
        row = got[TNA.key(h)]
        present(row, "win_velocity_5m", (y[2][h] - y[7][h]) / 5.0, tol=TOL)
        present(row, "win_elapsed_5m", 5.0)
        present(row, "win_updates_5m", 6.0)
        v1 = (y[3][h] - y[4][h]) / 1.0
        v2 = (y[2][h] - y[3][h]) / 1.0
        present(row, "win_accel_5m", 2.0 * (v2 - v1) / 2.0, tol=TOL)
        present(row, "place_velocity_5m", (yp[3][h] - yp[8][h]) / 5.0, tol=TOL)
        present(row, "place_updates_5m", 6.0)


def test_t3_is_unchanged_next_to_bet(world) -> None:
    """TNA at T-3 (d = post - 180 s, the grid point t3): Win T-4 (60 s), Place T-5 (120 s)."""
    got = rows_at(world, "T-3", 2021)
    for h in (1, 2, 3):
        row = got[TNA.key(h)]
        present(row, "win_board_age_s", 60.0)
        present(row, "place_board_age_s", 120.0)
        present(row, "win_ln_share_t3", ln_shares(tn_win(4))[h], tol=TOL)
        present(row, "place_ln_share_t3", ln_shares(tn_place(5)[0])[h], tol=TOL)
        missing(row, "win_ln_share_t2", NY)


def test_before_team_nave_bet_reads_jravans_last_board_with_its_age(world) -> None:
    """JV (2019) at BET: Win and Place hold the T-6 board, 360 - 66 = 294 s old; at T-3 180 s."""
    bet, t3 = rows_at(world, BET, 2019), rows_at(world, "T-3", 2019)
    win6, place6 = ln_shares(jv_win(6)), ln_shares(jv_place(6)[0])
    for h in (1, 2, 3):
        row = bet[JV.key(h)]
        for pool in ("win", "place"):
            present(row, f"{pool}_board_age_s", 360.0 - BET_S)
            present(row, f"{pool}_update_gap_s", 360.0 - BET_S)
            present(t3[JV.key(h)], f"{pool}_board_age_s", 180.0)
        present(row, "win_ln_share_t2", win6[h], tol=TOL)
        present(row, "place_ln_share_t2", place6[h], tol=TOL)
        missing(row, "win_ln_share_t1", NY)


# ---------------------------------------------------------------------------------------------
# The board age and the update gap
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decision", "race", "win_age", "win_gap", "place_age", "place_gap"),
    [
        # TNA: every board moves the prices, so the gap is the age
        (BET, TNA, 120 - BET_S, 120 - BET_S, 180 - BET_S, 180 - BET_S),
        ("T-3", TNA, 60, 60, 120, 120),
        # TNB: Win at d is T-2 (BET) or T-4 (T-3), both repeating T-6's prices: the last distinct
        # Win update is the T-6 board; Place moves every minute
        (BET, TNB, 120 - BET_S, 360 - BET_S, 180 - BET_S, 180 - BET_S),
        ("T-3", TNB, 60, 360 - 180, 120, 120),
    ],
    ids=["bet-fresh", "t3-fresh", "bet-stale-win", "t3-stale-win"],
)
def test_the_board_age_and_the_update_gap_at_d(
    world, decision: str, race: Race, win_age: int, win_gap: int, place_age: int, place_gap: int
) -> None:
    got = rows_at(world, decision, 2021)
    for h in (1, 2, 3):
        row = got[race.key(h)]
        present(row, "win_board_age_s", float(win_age))
        present(row, "win_update_gap_s", float(win_gap))
        present(row, "place_board_age_s", float(place_age))
        present(row, "place_update_gap_s", float(place_gap))


# ---------------------------------------------------------------------------------------------
# A logged day: history from the logs by first fetch, live = history
# ---------------------------------------------------------------------------------------------


def test_a_logged_race_at_bet_holds_the_boards_fetched_by_d(world) -> None:
    """LG at BET: the Win page stamped T-2 is fetched at post - 60 s, after d, so Win holds T-3
    (114 s old); Place holds T-2 (fetched post - 75 s, 54 s old)."""
    got = rows_at(world, BET, 2026)
    for h in range(1, 5):
        row = got[LG.key(h)]
        present(row, "win_board_age_s", 180.0 - BET_S)
        present(row, "win_update_gap_s", 180.0 - BET_S)
        present(row, "place_board_age_s", 120.0 - BET_S)
        present(row, "place_update_gap_s", 120.0 - BET_S)
        present(row, "win_ln_share_t2", ln_shares(lg_win(3))[h], tol=TOL)


@pytest.mark.parametrize("whole_day", (False, True), ids=("fetched-by-d", "whole-day"))
def test_the_live_builder_replays_a_logged_day_at_bet(world, whole_day: bool) -> None:
    root, _ = world
    rows_at(world, BET, 2026)  # the history build exists
    card, logs = card_of(root, DAY), logs_of(root, DAY)
    seen = seen_by_bet(logs, card)
    assert 0 < len(seen) < len(logs)  # the T-2 Win page and the T-1 pages come after d
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, {HELD})
        inputs = {"card": card, "logs": logs if whole_day else seen}
        report = parity(NAME, DAY, inputs, decision=BET)
    assert report.status == "parity", {
        "mismatches": {k: len(v) for k, v in report.mismatches.items() if v},
        "only_live": report.only_live,
        "only_history": report.only_history,
    }
