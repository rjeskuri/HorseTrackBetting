"""Ticket #1141: the evaluation protocol v2 (epic #1136): one board-availability rule for history,
Team-Nave and live, and the two nulls.

#1227 archives the studies whose selection steps and frozen Win specs #1141 also pinned here
(watch_confirm, board_shape, move_interaction: the embargo in each selector, the played stake and
cap in each protocol-2 spec), with those cases. What stays is pinned below.

Contract pinned here (the coder implements what these tests call):

One availability rule. `horsetrack.countries.japan.board.availability.board_available(rows,
race_id, pool, decision_utc, *, lag_s, cutoff_utc=None)`: among the race's rows of `pool`, a
board is the rows of one stamp (a row's page clock `source_update_utc`, else its `snapshot_utc`,
floored to the minute); it is available at the first `fetched_utc` of its rows, or, for rows
without one (JRA-VAN or Team-Nave history), at its stamp + `lag_s`. The answer is the latest
board stamped at or before `cutoff_utc` (default `decision_utc`) and available by
`decision_utc`: `odds` (combination -> price, priced rows only), `stamp_utc`, `avail_utc`,
`age_s` (cutoff_utc - stamp_utc in seconds) and `skip_reason` (None with a board; otherwise a
non-empty text, with no odds and every time None). `snapshot.history_checkpoint` and
`snapshot.live_checkpoint_by_stamp` name their T-k boards by it (cutoff post - k): with the
minute post - k missing both give the board of the minute before, its `RaceBoard.stamp_utc`
that board's stamp and the new `RaceBoard.age_s` 60. Live decides at now only from the wall
clock post - k on (the history at post - k + lag): before it `live_checkpoint_by_stamp` is None.
The Team-Nave blocks `tn_late_t<k>` pick what it picks at decision post - k + lag_s, cutoff
post - k. #1147: their lag_s is Team-Nave's calibrated lag (`teamnave.parity.load_lag()`, never
the JRA-VAN lag file), each pool its own board_available call (Place never moves a Win column:
`_win_avail_utc`, `_place_stamp_utc`, `_place_age_s`, `_place_avail_utc`), the previous Win board
and the 10-minute path from the boards out by the same decision. The rule's behaviour #1141 left
untested is pinned here too: a priced fallback keeps a newer SCR (a dash is no scratch), a late
response with an older stamp never rolls the choice back, live Place newer than Win, repeated polls
of one stamp one board, and `snapshot.history_checkpoint(rule=2)`.

The nulls, `horsetrack.countries.japan.research.nulls` (`MIN_SEEDS == 20`; fewer distinct seeds
is a ValueError):
- `placebo_full_null(rows, policy, *, seeds) -> DataFrame` (seed, n_bets, return_per_100): per
  seed `policy(nulls.placebo_full(rows, seed=seed))` (#1227: the full-model placebo is the nulls
  module's own), the policy's whole fitting and selection rerun on the permuted rows, its bets
  (stake, payout) settled;
- `odds_matched_draw(bets, candidates, *, seed, edges) -> DataFrame`: candidate rows drawn
  uniformly without replacement within each (member_fold, Win odds band) cell, as many as the bets
  hold there; a band is the first edge the `win_odds` is at or below, above the last its own;
- `odds_matched_null(bets, candidates, *, seeds, edges) -> DataFrame` (seed, n_bets,
  return_per_100): each seed's draw settled as Win bets.

Every value is synthetic; the data directory, registries and configs are temporary.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.board.snapshot import BoardLag

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
sys.path.insert(0, str(TESTS / "countries" / "japan" / "frame"))
import ensemble_support as S  # noqa: E402
import watch_confirm_support as W  # noqa: E402

UTC = timezone.utc
STAKE = 1000  # countries/japan/config/betting.yaml's flat_stake_yen (owner, #453)
F1, F2 = "2020-01-01", "2020-04-01"


def nulls():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import nulls as module

    return module


def availability():
    from horsetrack.countries.japan.board import availability as module

    return module


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat()


# =========================================================================== 3. one board rule

RACE = "jra:2025-06-01:TOK:05"  # synthetic, a development day
POST = datetime(2025, 6, 1, 6, 0, tzinfo=UTC)
OTHER = "jra:2025-06-01:TOK:06"
RUNNERS = (1, 2, 3, 4, 5)
WIN_MIN = (20, 15, 12, 11, 10, 8, 7, 5, 4, 3, 2)  # minutes before the post: 9 and 6 missing
PLACE_MIN = (20, 15, 12, 11, 10, 9, 8, 6, 5, 3, 2)  # 7 and 4 missing
SCRATCHED_FROM = 8  # runner 3 reads SCR on every board from post - 8 on


def at(minutes: float, seconds: int = 0) -> datetime:
    return POST - timedelta(minutes=minutes) + timedelta(seconds=seconds)


def win_price(h: int, m: int) -> float:
    return round(2.0 + h + 0.1 * m, 2)


def place_price(h: int, m: int) -> tuple[float, float]:
    lo = round(1.1 + 0.2 * h + 0.01 * m, 2)
    return lo, round(lo + 0.5, 2)


def history_board_rows(race: str = RACE, *, win=WIN_MIN, place=PLACE_MIN) -> list[dict]:
    """JRA-VAN history rows: stamped (snapshot_utc, a whole minute), no fetch time, no page
    clock; runner 3 SCR from SCRATCHED_FROM minutes before the post on."""
    out = []
    for pool, minutes in (("WIN", win), ("PLACE", place)):
        for m in minutes:
            for h in RUNNERS:
                scr = h == 3 and m <= SCRATCHED_FROM
                lo, hi = (win_price(h, m), None) if pool == "WIN" else place_price(h, m)
                out.append(
                    {
                        "race_id": race,
                        "pool": pool,
                        "combination": str(h),
                        "odds": None if scr else lo,
                        "odds_hi": None if scr else hi,
                        "status_raw": "SCR" if scr else None,
                        "snapshot_utc": at(m),
                        "fetched_utc": None,
                        "source_update_utc": None,
                    }
                )
    return out


def live_board_rows(lag_s: int, minutes=WIN_MIN) -> list[dict]:
    """The same boards as our logger writes them: one page per stamp (Win and Place), its page
    clock 23 s past the stamp minute, fetched lag_s after the stamp and again 20 s later."""
    out = []
    for m in minutes:
        for extra in (0, 20):
            fetched = _iso(at(m, lag_s + extra))
            for h in RUNNERS:
                scr = h == 3 and m <= SCRATCHED_FROM
                lo, hi = place_price(h, m)
                for pool, odds, top in (("WIN", win_price(h, m), None), ("PLACE", lo, hi)):
                    out.append(
                        {
                            "race_id": RACE,
                            "pool": pool,
                            "combination": str(h),
                            "odds": None if scr else odds,
                            "odds_hi": None if scr else top,
                            "status_raw": "SCR" if scr else None,
                            "snapshot_utc": fetched,
                            "fetched_utc": fetched,
                            "source_update_utc": _iso(at(m, 23)),
                        }
                    )
    return out


def own_pick(minutes, cutoff: datetime, decision: datetime, lag_s: int) -> int | None:
    """The minute of the latest board stamped by the cutoff and out (stamp + lag) by the
    decision."""
    ok = [m for m in minutes if at(m) <= cutoff and at(m, lag_s) <= decision]
    return min(ok) if ok else None


def prices(pool: str, m: int) -> dict[int, float]:
    out = {}
    for h in RUNNERS:
        if h == 3 and m <= SCRATCHED_FROM:
            continue
        out[h] = win_price(h, m) if pool == "WIN" else place_price(h, m)[0]
    return out


def by_runner(odds) -> dict[int, float]:
    return {int(c): float(v) for c, v in (odds or {}).items()}


# (pool, cutoff minutes before the post, decision as (minutes, seconds), lag_s, cutoff given)
AVAILABLE_CASES = [
    ("WIN", 6, (6, 70), 70, True),  # post - 6 missing: the post - 7 board, 60 s old
    ("WIN", 9, (9, 45), 45, True),  # post - 9 missing: post - 10
    ("WIN", 11, (11, 70), 70, True),  # present, out at the decision itself: age 0
    ("WIN", 6, (7, 69), 70, True),  # a second before post - 7 is out: post - 8, 120 s old
    ("WIN", 6, (7, 130), 130, True),  # post - 7 out at the decision under a longer lag: taken
    ("WIN", 6, (6, 0), 70, True),  # at post - 6 itself: post - 8 (post - 7 out at post - 5:50)
    ("PLACE", 6, (6, 70), 70, True),  # Place has post - 6
    ("PLACE", 4, (4, 70), 70, True),  # Place lacks post - 4: post - 5
    ("WIN", 2, (-10, 0), 70, True),  # a decision long after: still nothing after the cutoff
    ("WIN", 9, (9, 0), 45, False),  # no cutoff: the decision is the cutoff
    ("WIN", 25, (25, 70), 70, True),  # before the first board: none
]


@pytest.mark.parametrize(("pool", "k", "decision", "lag_s", "given"), AVAILABLE_CASES)
def test_board_available_takes_the_latest_board_out_by_the_decision(
    pool, k, decision, lag_s, given
):
    """board_available: the latest board of the pool stamped at or before the cutoff whose stamp
    + lag is at or before the decision, its age the cutoff less its stamp; with a minute missing,
    the board of the minute before (or older) and its age; none, a skip reason."""
    av = availability()
    rows = history_board_rows() + history_board_rows(OTHER, win=(1, 6, 9), place=(1, 4, 7))
    decide = at(decision[0], decision[1])
    cutoff = at(k) if given else decide
    kw = {"cutoff_utc": cutoff} if given else {}
    got = av.board_available(rows, RACE, pool, decide, lag_s=lag_s, **kw)
    minutes = WIN_MIN if pool == "WIN" else PLACE_MIN
    m = own_pick(minutes, cutoff, decide, lag_s)
    if m is None:
        assert got.skip_reason and isinstance(got.skip_reason, str), got
        assert not got.odds and got.stamp_utc is None and got.avail_utc is None, got
        assert got.age_s is None, got
        return
    assert got.skip_reason is None, got
    assert got.stamp_utc == at(m), (got.stamp_utc, at(m))
    assert got.avail_utc == at(m, lag_s), (got.avail_utc, at(m, lag_s))
    assert got.age_s == pytest.approx((cutoff - at(m)).total_seconds()), got.age_s
    assert by_runner(got.odds) == prices(pool, m), got.odds


def test_board_available_reads_a_logged_board_from_its_first_fetch():
    """On our own logs a board is out at its first fetch (no lag added), never before; a page
    fetched after the decision is not read."""
    av = availability()
    rows = live_board_rows(70)
    for k, (dm, ds), want in (
        (6, (7, 70), 7),  # post - 6 missing; post - 7 first fetched at post - 5:50, the decision
        (6, (7, 69), 8),  # one second before it: post - 8
        (9, (9, 70), 10),  # post - 9 missing
        (11, (5, 0), 11),  # long after, the cutoff holds
        (4, (4, 70), 4),  # present, at its first fetch
    ):
        got = av.board_available(rows, RACE, "WIN", at(dm, ds), lag_s=0, cutoff_utc=at(k))
        assert got.stamp_utc == at(want), (k, dm, ds, got.stamp_utc)
        assert got.avail_utc == at(want, 70), (k, got.avail_utc)
        assert got.age_s == pytest.approx((at(k) - at(want)).total_seconds()), (k, got.age_s)
        assert by_runner(got.odds) == prices("WIN", want), k


LIVE_LAG = 70


def test_history_and_live_name_the_same_board_when_the_minute_is_missing():
    """The same series as JRA-VAN history (stamp + lag) and as our logs (fetched lag s after the
    stamp, page clock 23 s past it), the pages stamped post - 11 and post - 6 missing: the
    history checkpoint and the live checkpoint are the board of the minute before, with its
    stamp, an age of 60 s and the same prices; board_available gives the same on both rows."""
    av = availability()
    minutes = tuple(m for m in range(20, 1, -1) if m not in (11, 6))
    history = history_board_rows(win=minutes, place=minutes)
    logged = live_board_rows(LIVE_LAG, minutes)
    lag = BoardLag(lag_s=LIVE_LAG, post_close_min=1)
    for k in (11, 6):
        used = k + 1
        hist = snapshot.history_checkpoint(history, RACE, post_utc=POST, k=k, lag=lag)
        assert hist is not None, k
        assert hist.win == prices("WIN", used), (k, hist.win)
        assert hist.stamp_utc == at(used), (k, hist.stamp_utc)
        assert hist.age_s == pytest.approx(60.0), (k, hist.age_s)
        for now in (at(k, LIVE_LAG), at(2), POST):
            live = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=k, now=now)
            where = (k, now)
            assert live is not None, f"{where}: no live board while the minute before was fetched"
            assert live.win == hist.win and live.place == hist.place, where
            assert live.stamp_utc == hist.stamp_utc, (where, live.stamp_utc)
            assert live.age_s == pytest.approx(60.0), (where, live.age_s)
            assert live.ready_utc == at(used, LIVE_LAG), (where, live.ready_utc)
        for pool in ("WIN", "PLACE"):
            got = {
                name: av.board_available(
                    rows, RACE, pool, at(k, LIVE_LAG), lag_s=LIVE_LAG, cutoff_utc=at(k)
                )
                for name, rows in (("history", history), ("live", logged))
            }
            for name, one in got.items():
                assert one.stamp_utc == at(used), (k, pool, name, one.stamp_utc)
                assert one.avail_utc == at(used, LIVE_LAG), (k, pool, name, one.avail_utc)
                assert one.age_s == pytest.approx(60.0), (k, pool, name, one.age_s)
                assert by_runner(one.odds) == prices(pool, used), (k, pool, name)


def test_the_live_checkpoint_is_decided_from_the_wall_clock_post_minus_k_on():
    """#1141 review: live_checkpoint_by_stamp decides T-k at now only from the wall clock post - k
    on (the history decides at post - k + lag): before it, a second, a minute or five minutes
    early, there is no board (None) though older pages were fetched; from it on, the latest page
    stamped by post - k out by now (fetched lag s after its stamp), its stamp, age and ready time
    (the minutes 9 and 6 are missing)."""
    logged = live_board_rows(LIVE_LAG)
    for k in (11, 6):
        start = at(k)
        for now in (at(k, -1), at(k + 1), at(k + 5)):
            where = (k, now)
            assert own_pick(WIN_MIN, start, now, LIVE_LAG) is not None, where  # premise
            got = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=k, now=now)
            assert got is None, (where, got and got.stamp_utc)
        for now in (start, at(k, LIVE_LAG), at(k, LIVE_LAG + 61), at(2), POST):
            where = (k, now)
            m = own_pick(WIN_MIN, start, now, LIVE_LAG)
            got = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=k, now=now)
            assert got is not None, where
            assert got.stamp_utc == at(m), (where, got.stamp_utc, at(m))
            assert got.ready_utc == at(m, LIVE_LAG), (where, got.ready_utc)
            assert got.age_s == pytest.approx((start - at(m)).total_seconds()), (where, got.age_s)
            assert got.win == prices("WIN", m), (where, got.win)


def _tn_board_rows(tn, race) -> list[dict]:
    """A Team-Nave race's store rows as board rows: TAN as WIN, FUKU as PLACE, stamped at their
    stamp_utc, no fetch time; a label row (no stamp) is on no board."""
    out = []
    for kind, pool in (("TAN", "WIN"), ("FUKU", "PLACE")):
        for r in tn.tn_rows(race, kind):
            out.append(
                {
                    "race_id": r["race_id"],
                    "pool": pool,
                    "combination": r["combination"],
                    "odds": r["odds"],
                    "odds_hi": r["odds_hi"],
                    "status_raw": "SCR" if r["scratched"] else None,
                    "snapshot_utc": r["stamp_utc"],
                    "fetched_utc": None,
                    "source_update_utc": None,
                }
            )
    return out


def _tn_path(board_rows, race_id: str, decide: datetime, cutoff: datetime, lag_s: float) -> int:
    """The distinct Win stamps of `board_rows` with a price, stamped in (cutoff - 10 min, cutoff]
    and out (stamp + lag_s) by `decide`: the boards the 10-minute path counts."""
    stamps = set()
    for r in board_rows:
        if r["race_id"] != race_id or r["pool"] != "WIN" or r["snapshot_utc"] is None:
            continue
        if r["odds"] is None or r["status_raw"] == "SCR":
            continue
        stamp = r["snapshot_utc"]
        if (
            cutoff - timedelta(minutes=10) < stamp <= cutoff
            and stamp + timedelta(seconds=lag_s) <= decide
        ):
            stamps.add(stamp)
    return len(stamps)


def test_tn_late_reads_the_board_the_shared_rule_picks(tmp_path, monkeypatch):
    """#1147 (revising #1141's interim): tn_late_t<k> chooses each pool's board through
    board_available at decision post - k + Team-Nave's lag, cutoff post - k. The lag is the
    calibrated Team-Nave lag file's (a JRA-VAN lag file of another value is written beside it and
    never read). Per runner: the Win board's stamp, age, prices and availability
    (`_win_avail_utc`); the Place board's own stamp, age, prices and availability (a newer Place
    board never moves a Win column); the row's avail the later of the two; the previous Win board
    the one board_available names at the same decision with the cutoff one minute before the
    picked stamp (never another poll of the same stamp, never a page of dashes); the 10-minute
    path the distinct priced Win boards out by the decision. Races: RA (Win missing at post - 9,
    - 7 and - 4) and RF (post - 8 polled three times, a page of dashes at post - 5 naming horse 2
    scratched, Place stamped where Win is not). #1258 registers rule 3's blocks, so rule 2
    (`tn_late.block(k, rule=2)`) stands in the registry's place here, as in test_tn_late_blocks'
    `data` fixture."""
    av = availability()
    import pyarrow.parquet as pq

    from horsetrack.countries.japan.frame.build import build_year
    from horsetrack.countries.japan.frame.spec import block_file, frame_dir

    # isort: split
    import frame_synth as fs
    import test_tn_late_blocks as tn

    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    tn.hold(monkeypatch, frozenset())
    module = tn.tn_module()
    monkeypatch.setattr(module, "BLOCKS", tuple(module.block(k, rule=2) for k in tn.KS))
    tn.world(root, (*tn.RACES, tn.R2020))
    cases = {tn.RA: (9, 7, 4), tn.RF: (10, 8, 6, 5, 4)}
    names = sorted({f"tn_late_t{k}" for ks in cases.values() for k in ks})
    tn.write_lag(root, BoardLag(lag_s=165, post_close_min=9))  # JRA-VAN's: never read
    for lag in (tn.TN_A, tn.TN_B):
        tn.write_tn_lag(root, lag)
        build_year(tn.YEAR, blocks=names)
        shift = timedelta(seconds=lag.lag_s)
        for race, ks in cases.items():
            board_rows = _tn_board_rows(tn, race)
            for k in ks:
                name = f"tn_late_t{k}"
                table = pq.read_table(frame_dir() / block_file(tn.block_of(name), tn.YEAR))
                rows = {
                    r["horse_id"]: r for r in fs.plain_rows(table) if r["race_id"] == race.race_id
                }
                cutoff = race.post_utc - timedelta(minutes=k)
                decide = cutoff + shift
                win, place = (
                    av.board_available(board_rows, race.race_id, pool, decide, lag_s=lag.lag_s,
                                       cutoff_utc=cutoff)
                    for pool in ("WIN", "PLACE")
                )  # fmt: skip
                assert win.stamp_utc is not None and place.stamp_utc is not None, (race, k)
                before = av.board_available(
                    board_rows, race.race_id, "WIN", decide, lag_s=lag.lag_s,
                    cutoff_utc=win.stamp_utc - timedelta(minutes=1),
                )  # fmt: skip
                gone = {str(r["combination"]) for _, r in (*win.rows, *place.rows)
                        if r.get("status_raw") == "SCR"}  # fmt: skip
                n10 = _tn_path(board_rows, race.race_id, decide, cutoff, lag.lag_s)
                for h, horse in enumerate(race.horses, start=1):
                    row, want = rows[horse], tn.expected(race, h, k, lag)
                    where = (race.race_id, lag, k, h)

                    def got(suffix, row=row, k=k):
                        return tn.col(row, k, suffix)

                    def at(suffix, row=row, k=k):
                        return tn.utc_of(tn.col(row, k, suffix))

                    assert at("stamp_utc") == win.stamp_utc == want["stamp_utc"], where
                    assert got("age_s") == pytest.approx(win.age_s), where
                    assert win.age_s == pytest.approx(want["age_s"]), where
                    assert at("win_avail_utc") == win.avail_utc == want["win_avail_utc"], where
                    assert win.avail_utc == win.stamp_utc + shift, where  # Team-Nave's lag
                    assert at("place_stamp_utc") == place.stamp_utc, where
                    assert got("place_age_s") == pytest.approx(place.age_s), where
                    assert at("place_avail_utc") == place.avail_utc, where
                    avail = max(win.avail_utc, place.avail_utc)
                    assert at("avail_utc") == avail == want["avail_utc"], where
                    assert at("prev_stamp_utc") == before.stamp_utc, where
                    assert got("n_snapshots_10m") == n10 == want["n_snapshots_10m"], where
                    prev = by_runner(before.odds)
                    if h in prev:
                        assert got("prev_win_odds") == pytest.approx(prev[h]), where
                    else:
                        assert tn.missing(got("prev_win_odds")), where
                    assert bool(got("scratched")) is (str(h) in gone), where
                    w, p = by_runner(win.odds), by_runner(place.odds)
                    if str(h) in gone:
                        assert tn.missing(got("win_odds")), where
                        assert tn.missing(got("place_lo")), where
                        continue
                    assert got("win_odds") == pytest.approx(w[h]), where
                    assert got("place_lo") == pytest.approx(p[h]), where


# ------------------------------------------------- #1147: the rule's contract, pinned (#1141 code)


def logged_page(pool: str, m: int, fetched_s: float, *, shift: float = 0.0, runners=RUNNERS,
                scratched=()) -> list[dict]:  # fmt: skip
    """One logged page of `pool` stamped post - m (its page clock 23 s past the minute), fetched
    `fetched_s` seconds after the stamp minute; prices moved by `shift`; `scratched` runners SCR."""
    fetched = _iso(at(m, fetched_s))
    out = []
    for h in runners:
        lo, hi = (win_price(h, m), None) if pool == "WIN" else place_price(h, m)
        scr = h in scratched
        out.append(
            {
                "race_id": RACE,
                "pool": pool,
                "combination": str(h),
                "odds": None if scr else round(lo + shift, 2),
                "odds_hi": None if scr or hi is None else round(hi + shift, 2),
                "status_raw": "SCR" if scr else None,
                "snapshot_utc": fetched,
                "fetched_utc": fetched,
                "source_update_utc": _iso(at(m, 23)),
            }
        )
    return out


def clean_history(*, win=(), place=()) -> list[dict]:
    """JRA-VAN history rows of RACE (stamp = snapshot_utc, no fetch time, no page clock) with every
    runner priced: no scratch unless a test adds one."""
    out = []
    for pool, minutes in (("WIN", win), ("PLACE", place)):
        for m in minutes:
            for h in RUNNERS:
                lo, hi = (win_price(h, m), None) if pool == "WIN" else place_price(h, m)
                out.append({"race_id": RACE, "pool": pool, "combination": str(h), "odds": lo,
                            "odds_hi": hi, "status_raw": None, "snapshot_utc": at(m),
                            "fetched_utc": None, "source_update_utc": None})  # fmt: skip
    return out


def full(pool: str, m: int) -> dict[int, float]:
    """Every runner's price on the clean boards stamped post - m (the low figure for Place)."""
    return {h: win_price(h, m) if pool == "WIN" else place_price(h, m)[0] for h in RUNNERS}


def _dash_page(pool: str, m: int, *, scr: tuple[int, ...], dash: str | None) -> list[dict]:
    """A JRA-VAN history page with no price: `scr` runners SCR, the rest a dash (`dash` the
    status text, None for a bare null price)."""
    return [
        {
            "race_id": RACE,
            "pool": pool,
            "combination": str(h),
            "odds": None,
            "odds_hi": None,
            "status_raw": "SCR" if h in scr else dash,
            "snapshot_utc": at(m),
            "fetched_utc": None,
            "source_update_utc": None,
        }
        for h in RUNNERS
    ]


@pytest.mark.parametrize("dash", ["----", None], ids=["dash-text", "null-price"])
@pytest.mark.parametrize("scr", [(3,), ()], ids=["names-a-scratch", "dashes-only"])
def test_a_priced_fallback_keeps_a_newer_scratch_and_a_dash_is_no_scratch(dash, scr):
    """The Win page stamped post - 6 has no price (a page of dashes, perhaps naming runner 3
    scratched): board_available passes it over for post - 7, runner 3 off the board when the newer
    page names it SCR, every dashed runner kept at its post - 7 price (a dash is no news); Place
    has its own priced post - 6 board. history_checkpoint(rule=2) builds the same board: Win from
    post - 7 without the scratched runner, Place from post - 6, the scratch in `scratched`, named
    by Win's stamp (60 s old)."""
    av = availability()
    lag = BoardLag(lag_s=70, post_close_min=2)
    rows = clean_history(win=(9, 8, 7), place=(9, 8, 7))
    rows += _dash_page("WIN", 6, scr=scr, dash=dash)
    for h in RUNNERS:  # Place at post - 6: priced but for the runner the Win dashes name SCR
        lo, hi = place_price(h, 6)
        gone = h in scr
        rows.append({"race_id": RACE, "pool": "PLACE", "combination": str(h),
                     "odds": None if gone else lo, "odds_hi": None if gone else hi,
                     "status_raw": "SCR" if gone else None, "snapshot_utc": at(6),
                     "fetched_utc": None, "source_update_utc": None})  # fmt: skip
    decide, cutoff = at(6, lag.lag_s), at(6)
    win = av.board_available(rows, RACE, "WIN", decide, lag_s=lag.lag_s, cutoff_utc=cutoff)
    place = av.board_available(rows, RACE, "PLACE", decide, lag_s=lag.lag_s, cutoff_utc=cutoff)
    want_win = {h: win_price(h, 7) for h in RUNNERS if h not in scr}
    assert win.stamp_utc == at(7) and win.avail_utc == at(7, lag.lag_s), win
    assert win.age_s == pytest.approx(60.0)
    assert by_runner(win.odds) == want_win
    named = {str(r["combination"]) for _, r in win.rows if r.get("status_raw") == "SCR"}
    assert named == {str(h) for h in scr}, "the newer SCR rows ride with the older board"
    assert place.stamp_utc == at(6) and place.age_s == pytest.approx(0.0)
    assert by_runner(place.odds) == {h: place_price(h, 6)[0] for h in RUNNERS if h not in scr}

    board = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag, rule=2)
    assert board is not None
    assert board.win == want_win
    assert board.place == {h: place_price(h, 6) for h in RUNNERS if h not in scr}
    assert set(board.scratched) == set(scr)
    assert board.stamp_utc == at(7) and board.age_s == pytest.approx(60.0)
    assert board.ready_utc == at(7, lag.lag_s)


def test_a_late_response_with_an_older_stamp_never_rolls_the_choice_back():
    """Our logs: post - 8 fetched, then post - 7, then a late response still stamped post - 8 and
    a post - 9 page seen for the first time after both: the choice stays the newest stamp out
    (post - 7, out at its first fetch), never the page fetched last; before post - 7 is fetched it
    is post - 8."""
    av = availability()
    rows = (
        logged_page("WIN", 8, 50)
        + logged_page("WIN", 7, 50)
        + logged_page("WIN", 8, 65 + 60)  # post - 8 again, fetched after post - 7 (at post - 5:55)
        + logged_page("WIN", 9, 70 + 180)  # post - 9 first seen at post - 4:50
    )
    for now in (at(6, 70), at(6, 110), at(3)):
        got = av.board_available(rows, RACE, "WIN", now, lag_s=0, cutoff_utc=at(6))
        assert got.stamp_utc == at(7), (now, got.stamp_utc)
        assert got.avail_utc == at(7, 50), (now, got.avail_utc)
        assert by_runner(got.odds) == full("WIN", 7), now
        live = snapshot.live_checkpoint_by_stamp(rows, RACE, post_utc=POST, k=6, now=now)
        assert live is not None and live.stamp_utc == at(7), (now, live and live.stamp_utc)
        assert live.win == full("WIN", 7) and live.ready_utc == at(7, 50), now
    early = av.board_available(rows, RACE, "WIN", at(7, 49), lag_s=0, cutoff_utc=at(7))
    assert early.stamp_utc == at(8) and early.avail_utc == at(8, 50), early
    assert by_runner(early.odds) == full("WIN", 8)


def test_live_place_newer_than_win_is_its_own_board_and_never_delays_win():
    """Live, the Place page stamped post - 6 is out while Win's newest is post - 7:
    live_checkpoint_by_stamp's Win is post - 7's, its Place post - 6's once fetched (post - 7's
    before), and the board is named, ready and aged by Win alone whenever Place arrives."""
    av = availability()
    rows = []
    for m in (9, 8, 7):
        rows += logged_page("WIN", m, 50) + logged_page("PLACE", m, 50)
    for place_s in (40, 200):  # the Place page stamped post - 6 out early, or very late
        logged = rows + logged_page("PLACE", 6, place_s)
        for now, place_m in ((at(6, place_s - 1), 7), (at(6, place_s), 6), (at(2), 6)):
            where = (place_s, now)
            board = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=6, now=now)
            assert board is not None, where
            assert board.win == full("WIN", 7), where
            assert board.place == {h: place_price(h, place_m) for h in RUNNERS}, where
            assert board.stamp_utc == at(7) and board.ready_utc == at(7, 50), where
            assert board.age_s == pytest.approx(60.0), where
            place = av.board_available(logged, RACE, "PLACE", now, lag_s=0, cutoff_utc=at(6))
            assert place.stamp_utc == at(place_m), where
            assert place.age_s == pytest.approx(60.0 * (place_m - 6)), where


def test_repeated_polls_of_one_stamp_are_one_board():
    """The page stamped post - 7 polled three times (fetched 40, 70 and 100 s after the minute,
    each poll's prices its own): one board, out at its first fetch, per runner the latest poll out
    by the decision; with post - 6 missing it is the board at T-6 (60 s old) and the board before
    it is post - 8, never another poll of post - 7. History rows repeated for one stamp are one
    board too."""
    av = availability()
    rows = logged_page("WIN", 8, 50)
    for poll, fetched_s in enumerate((40, 70, 100)):
        rows += logged_page("WIN", 7, fetched_s, shift=0.5 * poll)
    for decide, poll in ((at(7, 40), 0), (at(7, 69), 0), (at(7, 70), 1), (at(7, 100), 2),
                         (at(4), 2)):  # fmt: skip
        for cutoff, age in ((at(7), 0.0), (at(6), 60.0)):
            if decide < cutoff:
                continue
            got = av.board_available(rows, RACE, "WIN", decide, lag_s=0, cutoff_utc=cutoff)
            where = (decide, cutoff)
            assert got.stamp_utc == at(7) and got.avail_utc == at(7, 40), where
            assert got.age_s == pytest.approx(age), where
            want = {h: round(p + 0.5 * poll, 2) for h, p in full("WIN", 7).items()}
            assert by_runner(got.odds) == pytest.approx(want), where
    before = av.board_available(rows, RACE, "WIN", at(4), lag_s=0, cutoff_utc=at(7, -60))
    assert before.stamp_utc == at(8), before.stamp_utc
    # JRA-VAN history: the same stamp written twice is one board (the later row on a tie)
    history = clean_history(win=(8, 7))
    again = [
        {**r, "odds": round(r["odds"] + 1.0, 2)} for r in history if r["snapshot_utc"] == at(7)
    ]
    got = av.board_available(history + again, RACE, "WIN", at(6, 70), lag_s=70,
                             cutoff_utc=at(6))  # fmt: skip
    assert got.stamp_utc == at(7) and got.avail_utc == at(7, 70)
    assert by_runner(got.odds) == {h: round(win_price(h, 7) + 1.0, 2) for h in RUNNERS}


@pytest.mark.parametrize("post_close_min", [2, 7])
def test_history_checkpoint_rule_2_is_each_pools_own_coherent_board(post_close_min):
    """history_checkpoint(rule=2): each pool's own board_available board, one stamp a pool. Win
    lacks post - 6 and its post - 7 page lacks runner 5: Win is post - 7 without runner 5 (rule 1,
    the frozen per-price rule, mixes in runner 5 from post - 8); Place is its own post - 6 board,
    or post - 7 when post_close_min 7 keeps post - 6 off every board; the board named by Win's
    stamp, ready at stamp + lag, 60 s old. T-11 reads post - 11 on both."""
    lag = BoardLag(lag_s=70, post_close_min=post_close_min)
    rows = clean_history(win=(12, 11, 9, 8, 7), place=(12, 11, 10, 9, 8, 7, 6))
    rows = [r for r in rows if not (r["pool"] == "WIN" and r["snapshot_utc"] == at(7)
                                    and r["combination"] == "5")]  # fmt: skip
    board = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag, rule=2)
    assert board is not None
    assert board.win == {h: win_price(h, 7) for h in RUNNERS if h != 5}
    place_m = 6 if post_close_min < 6 else 7
    assert board.place == {h: place_price(h, place_m) for h in RUNNERS}
    assert board.stamp_utc == at(7) and board.ready_utc == at(7, 70)
    assert board.age_s == pytest.approx(60.0)
    frozen = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag)
    assert frozen is not None and frozen.win[5] == win_price(5, 8), "rule 1 is the frozen rule"
    t11 = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=11, lag=lag, rule=2)
    assert t11 is not None
    assert t11.win == {h: win_price(h, 11) for h in RUNNERS}
    assert t11.place == {h: place_price(h, 11) for h in RUNNERS}
    assert t11.stamp_utc == at(11) and t11.age_s == pytest.approx(0.0)


# =========================================================================== 4. the nulls

NULL_KS = (1.0, 1.5, 2.0, 3.0)
SEEDS = tuple(range(1141, 1161))  # 20


def null_rows() -> pd.DataFrame:
    """The synthetic world's T-11 and T-6 rows from 2019-07 with the board member's p and the
    stack fold of each race day's quarter."""
    world = W.make_world(seed=1142, late=False)
    rows = W.rows_with_p(world, S.BOARD)
    rows = rows.loc[[d >= date(2019, 7, 1) for d in rows["race_date"]]].reset_index(drop=True)
    rows["member_fold"] = [S.quarter_start(d).isoformat() for d in rows["race_date"]]
    return rows


def walk_forward_picks(rows: pd.DataFrame, *, ks, n_min: int) -> dict[str, float]:
    """Per fold (member_fold, ISO labels sorting as dates) the k of `ks` with the best return per
    100 yen over the earlier folds' rows (a bet: ratio >= k), among the ks with at least n_min
    bets there; NaN when none qualifies (the first fold always)."""
    labels = rows["member_fold"].astype(str).to_numpy()
    ratio = W.ratio(rows)
    paid = np.where(
        rows["won"].to_numpy(dtype=bool), np.nan_to_num(rows["win_dividend"].to_numpy(float)), 0.0
    )
    picks = {}
    for fold in sorted(set(labels)):
        earlier = labels < fold
        best, best_ret = math.nan, -math.inf
        for k in ks:
            bet = earlier & (ratio >= k)
            if int(bet.sum()) >= n_min and float(paid[bet].mean()) > best_ret:
                best, best_ret = float(k), float(paid[bet].mean())
        picks[fold] = best
    return picks


def wf_policy(rows: pd.DataFrame) -> pd.DataFrame:
    """A Win policy with a selection step: the T-11 walk-forward k, then ¥1,000 on every runner
    at ratio >= its fold's k."""
    t11 = rows.loc[rows["checkpoint"].to_numpy() == 11].reset_index(drop=True)
    table = walk_forward_picks(t11, ks=NULL_KS, n_min=10)
    k = np.array([table.get(f, math.nan) for f in t11["member_fold"].astype(str)], dtype=float)
    bets = t11.loc[W.ratio(t11) >= k]
    won = bets["won"].to_numpy(dtype=bool)
    paid = np.where(won, bets["win_dividend"].to_numpy(dtype=float) * STAKE / 100.0, 0.0)
    return bets.assign(stake=float(STAKE), payout=paid)


def settle(bets: pd.DataFrame) -> tuple[int, float]:
    if not len(bets):
        return 0, math.nan
    return len(bets), 100.0 * float(bets["payout"].sum()) / float(bets["stake"].sum())


def test_placebo_full_null_reruns_the_policy_and_its_selection_on_every_seed():
    """placebo_full_null: one row per seed, the policy (its walk-forward selection included)
    rerun on that seed's placebo_full rows and settled; at least 20 distinct seeds."""
    nl = nulls()
    rows = null_rows()
    got = nl.placebo_full_null(rows, wf_policy, seeds=SEEDS)
    assert list(got["seed"].astype(int)) == list(SEEDS)
    want = {s: settle(wf_policy(nl.placebo_full(rows, seed=s))) for s in SEEDS}
    assert len({round(v[1], 9) for v in want.values()}) > 5, "premise: the seeds differ"
    real = settle(wf_policy(rows))
    assert any(abs(v[1] - real[1]) > 1e-9 for v in want.values()), "premise: a placebo differs"
    for seed, n, ret in zip(got["seed"], got["n_bets"], got["return_per_100"], strict=True):
        assert int(n) == want[int(seed)][0], seed
        assert float(ret) == pytest.approx(want[int(seed)][1]), seed
    assert nl.MIN_SEEDS == 20
    for seeds in (SEEDS[:19], (*SEEDS[:19], SEEDS[0])):
        with pytest.raises(ValueError):
            nl.placebo_full_null(rows, wf_policy, seeds=seeds)


EDGES = (3.0, 7.0, 15.0)
# (fold, band) -> (bets, candidates, Win dividend of every candidate there, None: all lose);
# band 0 is odds <= 3.0, band 3 above 15.0
CELLS = {
    (F1, 0): (2, 5, 250.0),
    (F1, 1): (3, 6, None),
    (F1, 2): (0, 4, 1100.0),
    (F1, 3): (1, 5, None),
    (F2, 0): (0, 3, 200.0),
    (F2, 1): (1, 4, 600.0),
    (F2, 2): (2, 5, None),
    (F2, 3): (2, 6, 3000.0),
}
BAND_ODDS = {0: (1.8, 3.0), 1: (3.1, 7.0), 2: (7.5, 15.0), 3: (15.1, 40.0)}  # edges inclusive


def odds_world() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bets and candidate runners per (fold, Win odds band), the band's edge odds included; every
    candidate of a cell pays alike, so a band-matched draw's return is fixed by the bets' mix."""
    bets, candidates = [], []
    for (fold, band), (n_bets, n_cand, dividend) in CELLS.items():
        lo, hi = BAND_ODDS[band]
        for i in range(n_cand):
            odds = hi if i == 0 else round(lo + (hi - lo) * i / (n_cand + 1), 2)
            candidates.append(
                {
                    "race_id": f"{fold}-b{band}-r{i}",
                    "horse_id": f"{fold}-b{band}-h{i}",
                    "member_fold": fold,
                    "win_odds": odds,
                    "won": dividend is not None,
                    "win_dividend": dividend if dividend is not None else math.nan,
                }
            )
        for i in range(n_bets):
            bets.append(
                {
                    "race_id": f"{fold}-b{band}-bet{i}",
                    "horse_id": f"{fold}-b{band}-x{i}",
                    "member_fold": fold,
                    "win_odds": lo if i % 2 else hi,
                    "won": i == 0,
                    "win_dividend": 900.0 if i == 0 else math.nan,
                    "stake": float(STAKE),
                }
            )
    return pd.DataFrame(bets), pd.DataFrame(candidates)


def band_of(odds: float) -> int:
    return next((i for i, edge in enumerate(EDGES) if odds <= edge), len(EDGES))


def test_the_odds_matched_null_draws_each_folds_odds_band_mix():
    """odds_matched_draw draws, per seed, as many candidates in each (fold, Win odds band) as the
    bets hold there, without replacement and only from that cell; seeded, and every candidate of
    a cell is drawn by some seed. odds_matched_null settles each seed's draw: its return is the
    bets' band mix at the cells' payouts, not the candidates' overall mix."""
    nl = nulls()
    bets, candidates = odds_world()
    cell_of = {
        h: (f, band_of(o))
        for h, f, o in zip(
            candidates["horse_id"], candidates["member_fold"], candidates["win_odds"], strict=True
        )
    }
    want_counts = Counter(
        (f, band_of(o)) for f, o in zip(bets["member_fold"], bets["win_odds"], strict=True)
    )
    assert want_counts == Counter({c: v[0] for c, v in CELLS.items() if v[0]})  # premise
    seen: dict[tuple, set] = {}
    draws = []
    for seed in range(40):
        drawn = nl.odds_matched_draw(bets, candidates, seed=seed, edges=EDGES)
        ids = list(drawn["horse_id"].astype(str))
        assert len(ids) == len(set(ids)), seed
        assert set(ids) <= set(cell_of), seed
        assert Counter(cell_of[h] for h in ids) == want_counts, seed
        for h in ids:
            seen.setdefault(cell_of[h], set()).add(h)
        draws.append(frozenset(ids))
    again = nl.odds_matched_draw(bets, candidates, seed=7, edges=EDGES)
    assert frozenset(again["horse_id"].astype(str)) == draws[7], "the draw is not seeded"
    assert len(set(draws)) > 1, "every seed drew the same runners"
    for cell, (n_bets, n_cand, _) in CELLS.items():
        if n_bets:
            assert len(seen[cell]) == n_cand, (cell, sorted(seen[cell]))

    paid = sum(n * (v or 0.0) for n, _, v in CELLS.values())
    expected = 100.0 * paid / (100.0 * len(bets))
    overall = float(np.nansum(candidates["win_dividend"])) / len(candidates)
    assert abs(expected - overall) > 1.0, "premise: the band mix moves the return"
    got = nl.odds_matched_null(bets, candidates, seeds=SEEDS, edges=EDGES)
    assert list(got["seed"].astype(int)) == list(SEEDS)
    assert set(got["n_bets"].astype(int)) == {len(bets)}
    assert np.allclose(got["return_per_100"].to_numpy(dtype=float), expected), got
