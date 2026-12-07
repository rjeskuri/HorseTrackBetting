"""Ticket #1291: the market concept's late tier at the decision times BET (post - 66 s, #1290),
T-3 and T-10: minute-level Win moves and cross-pool late moves from the carriers that have late
boards (Team-Nave from 2020-09-26, our logs), `source_not_yet_existing` before.

Contract pinned here (the coder follows it; test_feature_market.py pins the rest of the concept):

- **New features** (names follow the module's scheme):
  - `win_move_t5_t3` = win_ln_share_t3 - win_ln_share_t5 (the existing `win_move_t3_t2` and
    `win_phase_t5_d` are the T-3 -> T-2 and T-5 -> d moves);
  - `win_rank_change_t5_d` = the runner's Win rank on the board out by the instant d minus its
    `win_rank_t5` (rank: 1 + the runners with a strictly larger share; positive: drifting);
  - `xp_<pool>_gap_change_t5` for every pool of XP_POOLS = `xp_<pool>_gap_d` - the gap at t5
    (ln(implied / Win share), the pool's board and the Win board each out by t5, the module's
    Harville fit).
  A point after d, and every feature needing one, is `not_yet_available`.
- **Velocity over distinct updates.** The windows' boards (velocity, accel, updates, elapsed) are
  the pool's distinct updates among the boards that are its as-of board at some instant of [s, d]
  (each window point at its own time): a board whose prices repeat those of the pool's board
  before it by stamp is a carried board, not an update, and is not used (it is not observed
  inactivity). `<p>_updates_<W>m` counts the updates used.
- **Era.** Before 2020-09-26 (race date: no late carrier) the late tier is NaN with
  `source_not_yet_existing` at every decision: `<p>_move_<a>_<b>` for a in t5 .. t2,
  `win_move_t5_t3`, `<p>_phase_t5_d`, `win_rank_change_t5_d`, the windows' velocity, accel,
  updates and elapsed, and `xp_<pool>_gap_change_t5`. `<p>_board_age_s` and `<p>_update_gap_s`
  stay defined, as do levels, ranks and `xp_<pool>_gap_d`. Each of the late tier declares
  `source_not_yet_existing`; board age and update gap do not.
- No feature reads a pool total; the concept's fill is `Fill.FOLD_MEAN` at every decision.

Data: market_synth's world under tmp, HORSETRACK_DATA_DIR there, holdout days stood in. Lags
(market_synth.LAGS): Win 20 s, Place 80 s, Quinella 30 s, Wide 40 s. Expected values are worked
out by hand from the race descriptions (prices read through float32), the cross-pool ones from the
Harville strengths the boards are priced from, never by calling the code under test. "T-m" is m
minutes before the post; d is post - 180 s (T-3), post - 600 s (T-10), post - 66 s (BET).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket changes)
from horsetrack.countries.japan.features import market
from horsetrack.countries.japan.features.registry import Fill, Reason
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import market_synth as ms
from market_synth import Race, combo_page, runner_page

NAME = "market"
BET = "BET"
BET_S = 66
DECISIONS = ("T-3", "T-10", BET)
NY = Reason.NOT_YET_AVAILABLE.value
NEW = Reason.SOURCE_NOT_YET_EXISTING.value
UNDEF = Reason.STRUCTURALLY_UNDEFINED.value
TOL = 1e-6  # ln shares from float32 prices
FIT = 1e-4  # the Harville fit recovers ln p to this
HELD = date(2026, 11, 15)  # stood in as the one holdout day (no race on it)
XP_POOLS = ("place_lo", "place_hi", "quinella", "bracket", "wide", "exacta", "trio")
TICKET_XP = ("place_lo", "quinella", "wide")  # the pools #1291 names
SIDES = ("win", "place")
WINDOWS = (5, 10)
LATE_MOVES = (("t5", "t4"), ("t4", "t3"), ("t3", "t2"), ("t2", "t1"))

# the late tier: source_not_yet_existing before 2020-09-26
NEW_WIN = ("win_move_t5_t3", "win_rank_change_t5_d")
LATE_TIER = (
    *NEW_WIN,
    *(f"{p}_move_{a}_{b}" for p in SIDES for a, b in LATE_MOVES),
    *(f"{p}_phase_t5_d" for p in SIDES),
    *(
        f"{p}_{f}_{w}m"
        for p in SIDES
        for f in ("velocity", "accel", "updates", "elapsed")
        for w in WINDOWS
    ),
    *(f"xp_{pool}_gap_change_t5" for pool in XP_POOLS),
)
ALWAYS = tuple(f"{p}_{what}" for p in SIDES for what in ("board_age_s", "update_gap_s"))


def f32(x: float) -> float:
    return float(np.float32(x))


def shares(odds: Sequence[float]) -> dict[int, float]:
    """q_h = (1/O_h) / sum (1/O_j), the prices read through float32."""
    inv = {h: 1.0 / f32(o) for h, o in enumerate(odds, start=1)}
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def ln_shares(odds: Sequence[float]) -> dict[int, float]:
    return {h: math.log(v) for h, v in shares(odds).items()}


def ranks(odds: Sequence[float]) -> dict[int, int]:
    q = shares(odds)
    return {h: 1 + sum(1 for v in q.values() if v > q[h] + 1e-12) for h in q}


# ---------------------------------------------------------------------------------------------
# The races (eight runners; Place pays three places)
# ---------------------------------------------------------------------------------------------


def lw(m: int) -> tuple[float, ...]:
    """The Win odds of a board stamped T-m. Horse 2 leads at T-6 (3.9 against horse 1's 4.2),
    horse 1 from T-4 on; at T-2 horse 3 (4.0) passes horse 2 (4.3)."""
    return (
        round(2.4 + 0.3 * m, 1),
        round(4.5 - 0.1 * m, 1),
        4.0 if m == 2 else round(4.6 + 0.1 * (m % 3), 1),
        round(7.0 + 0.1 * (m % 2), 1),
        9.0,
        round(12.0 - 0.1 * (m % 4), 1),
        15.0,
        20.0,
    )


S1 = (0.28, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.04)
S2 = (0.24, 0.21, 0.16, 0.12, 0.10, 0.07, 0.06, 0.04)
S3 = (0.21, 0.23, 0.17, 0.12, 0.10, 0.08, 0.05, 0.04)
S4 = (0.20, 0.24, 0.16, 0.12, 0.10, 0.08, 0.06, 0.04)


def place_page(stamp, s: Sequence[float]) -> object:
    top3 = ms.top_k(s, 3)
    return runner_page("PLACE", stamp, [0.8 / x for x in top3], [1.6 / x for x in top3])


def priced(probabilities: dict, scale: float) -> dict:
    return {legs: scale / x for legs, x in probabilities.items()}


def quinella_page(stamp, s: Sequence[float]) -> object:
    return combo_page("QUINELLA", stamp, priced(ms.quinella(s), 0.75))


def wide_page(stamp, s: Sequence[float]) -> object:
    return combo_page("QUINELLA_PLACE", stamp, priced(ms.wide(s), 0.75), priced(ms.wide(s), 1.5))


# LATE (2020-09-26, Team-Nave's first day). Team-Nave Win at uneven stamps T-15, T-13, T-10, T-9,
# T-7, T-6, T-4, T-3, T-2 (lw), every board new prices. Win out by t5 (post - 300 s): T-6; at T-3
# (d = t3): T-4 (out post - 220 s); at t2: T-3; at BET: T-2 (out post - 100 s).
# Team-Nave Place every minute T-15 .. T-2 from Harville strengths: S1 stamped T-6 or earlier, S2
# T-5 .. T-3, S3 at T-2. Place (80 s) out by t5: T-7 (S1); at T-3: T-5 (S2); at BET: T-3 (S2),
# its T-2 board (S3) is stamped before d but out only at post - 40 s, after d.
# JRA-VAN Quinella from S2 at T-7 and S1 at T-4 (out post - 210 s): t5 holds S2, d (T-3, BET) S1.
# Team-Nave Wide from S4 at T-8 and S2 at T-4 (out post - 200 s): t5 holds S4, d S2.
LATE = Race("jra:2020-09-26:NAK:01", "10:10", 8, 1)
LATE_WIN = (15, 13, 10, 9, 7, 6, 4, 3, 2)
LATE.tn = [runner_page("WIN", LATE.t(m), lw(m)) for m in LATE_WIN]
LATE.tn += [place_page(LATE.t(m), S1 if m >= 6 else S2 if m >= 3 else S3) for m in range(15, 1, -1)]
LATE.tn += [wide_page(LATE.t(8), S4), wide_page(LATE.t(4), S2)]
LATE.jv = [quinella_page(LATE.t(7), S2), quinella_page(LATE.t(4), S1)]
XP_T5 = {"place_lo": S1, "quinella": S2, "wide": S4}  # each pool's board out by t5
XP_D = {"place_lo": S2, "quinella": S1, "wide": S2}  # out by d at T-3 and at BET

# STALE (2020-09-26): Team-Nave Win every minute T-15 .. T-2, the boards stamped T-5, T-4, T-3 and
# T-2 repeating T-6's prices (carried boards, not updates). Place every minute, moving.
STALE = Race("jra:2020-09-26:NAK:02", "10:40", 8, 2)
REPEATS = (5, 4, 3, 2)


def stale_win(m: int) -> tuple[float, ...]:
    return lw(6) if m in REPEATS else lw(m)


STALE.tn = [runner_page("WIN", STALE.t(m), stale_win(m)) for m in range(15, 1, -1)]
STALE.tn += [place_page(STALE.t(m), (S1, S2, S3, S4)[m % 4]) for m in range(15, 1, -1)]

# OLD (2020-09-20, before Team-Nave): JRA-VAN alone, Win, Place and Quinella from S1 at T-17, S2 at
# T-11 and S3 at T-6, its last pre-close board, carried through t5 .. t1. Every grid block exists.
OLD = Race("jra:2020-09-20:NAK:01", "10:10", 8, 3)
for _m, _s in ((17, S1), (11, S2), (6, S3)):
    OLD.jv += [
        runner_page("WIN", OLD.t(_m), [0.8 / x for x in _s]),
        place_page(OLD.t(_m), _s),
        quinella_page(OLD.t(_m), _s),
    ]

RACES = (LATE, STALE, OLD)
YEAR = 2020


# ---------------------------------------------------------------------------------------------
# Fixtures and readers
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The world written once and `market` built for 2020 at T-3, T-10 and BET."""
    root = (tmp_path_factory.mktemp("market-late") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, {HELD})
        ms.write_world(root, RACES, held={HELD})
        for decision in DECISIONS:
            build_concept(NAME, decision, YEAR)
        yield root


def rows_at(world: Path, decision: str) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(world, NAME, decision, YEAR))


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


def second(y: dict[int, dict[int, float]], s1: int, s2: int, s3: int, h: int) -> float:
    """2 (v2 - v1) / (s1 - s3) on updates stamped T-s1, T-s2, T-s3 (oldest first)."""
    v1 = (y[s2][h] - y[s1][h]) / (s1 - s2)
    v2 = (y[s3][h] - y[s2][h]) / (s2 - s3)
    return 2.0 * (v2 - v1) / (s1 - s3)


# ---------------------------------------------------------------------------------------------
# The declarations
# ---------------------------------------------------------------------------------------------


def test_the_late_tier_is_declared_with_its_era_and_the_fold_mean_fill() -> None:
    declared = {f.name: f for f in market.CONCEPT.features}
    absent = [n for n in (*LATE_TIER, *ALWAYS) if n not in declared]
    assert not absent, absent
    for name in LATE_TIER:
        reasons = declared[name].reasons
        assert Reason.SOURCE_NOT_YET_EXISTING in reasons, name
        assert Reason.NOT_YET_AVAILABLE in reasons, name
    for name in ALWAYS:  # always defined: no era
        assert Reason.SOURCE_NOT_YET_EXISTING not in declared[name].reasons, name
    for f in declared.values():
        text = " ".join(f.inputs)
        assert "pool_yen" not in text and "investment" not in text, f.name
        assert not f.name.startswith("money_") and "new_money" not in f.name, f.name
    for decision in DECISIONS:
        assert market.CONCEPT.fill_at(decision) is Fill.FOLD_MEAN, decision


# ---------------------------------------------------------------------------------------------
# Win moves and the rank change, at T-3, BET and T-10
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decision", "t3", "t2", "at_d"),
    [
        ("T-3", 4, None, 4),  # t2 is after d
        (BET, 4, 3, 2),  # t2 holds T-3, d the T-2 board
    ],
    ids=["T-3", "BET"],
)
def test_win_moves_from_t5_and_the_rank_change_to_d(
    world: Path, decision: str, t3: int, t2: int | None, at_d: int
) -> None:
    """LATE: t5 holds the T-6 board; t3 the T-4 board; at BET t2 the T-3 board and d the T-2
    board (the Win board out by the instant d, not t2's)."""
    got = rows_at(world, decision)
    y = {m: ln_shares(lw(m)) for m in LATE_WIN}
    r5, rd = ranks(lw(6)), ranks(lw(at_d))
    changes = set()
    for h in range(1, 9):
        row = got[LATE.key(h)]
        present(row, "win_move_t5_t3", y[t3][h] - y[6][h], tol=TOL)
        present(row, "win_phase_t5_d", y[at_d][h] - y[6][h], tol=TOL)
        if t2 is None:
            missing(row, "win_move_t3_t2", NY)
        else:
            present(row, "win_move_t3_t2", y[t2][h] - y[t3][h], tol=TOL)
        present(row, "win_rank_change_t5_d", float(rd[h] - r5[h]))
        changes.add(rd[h] - r5[h])
    # by hand: horse 1 from 2nd to 1st; horse 2 from 1st to 2nd (T-3) or 3rd (BET, horse 3 passes)
    expected = {"T-3": {1: -1, 2: 1, 3: 0}, BET: {1: -1, 2: 2, 3: -1}}[decision]
    for h, change in expected.items():
        assert rd[h] - r5[h] == change, (h, rd[h], r5[h])
    assert len(changes) > 1


def test_at_t10_the_late_moves_are_not_yet_available(world: Path) -> None:
    got = rows_at(world, "T-10")
    for h in range(1, 9):
        row = got[LATE.key(h)]
        for name in ("win_move_t5_t3", "win_rank_change_t5_d", "win_phase_t5_d"):
            missing(row, name, NY)
        for pool in TICKET_XP:
            missing(row, f"xp_{pool}_gap_change_t5", NY)


# ---------------------------------------------------------------------------------------------
# Velocity over distinct updates: uneven stamps, repeated carried boards
# ---------------------------------------------------------------------------------------------


def test_uneven_late_stamps_give_the_velocity_of_the_boards_out_in_the_window(world: Path) -> None:
    """LATE at T-3, 5 minutes [T-8, T-3]: T-9 (out by T-8), T-7, T-6, T-4; 10 minutes [T-13, T-3]:
    T-15 (out by T-13), T-13, T-10, T-9, T-7, T-6, T-4. At BET, 5 minutes [d - 5 min, d]: T-7 (out
    by then), T-6, T-4, T-3, T-2."""
    t3, bet = rows_at(world, "T-3"), rows_at(world, BET)
    y = {m: ln_shares(lw(m)) for m in LATE_WIN}
    for h in range(1, 9):
        row = t3[LATE.key(h)]
        present(row, "win_velocity_5m", (y[4][h] - y[9][h]) / 5.0, tol=TOL)
        present(row, "win_elapsed_5m", 5.0)
        present(row, "win_updates_5m", 4.0)
        present(row, "win_accel_5m", second(y, 7, 6, 4, h), tol=TOL)
        present(row, "win_velocity_10m", (y[4][h] - y[15][h]) / 11.0, tol=TOL)
        present(row, "win_updates_10m", 7.0)
        row = bet[LATE.key(h)]
        present(row, "win_velocity_5m", (y[2][h] - y[7][h]) / 5.0, tol=TOL)
        present(row, "win_updates_5m", 5.0)
        present(row, "win_accel_5m", second(y, 4, 3, 2, h), tol=TOL)


@pytest.mark.parametrize(
    ("decision", "w", "oldest", "newest", "count", "accel"),
    [
        # [T-8, T-3]: T-9 (out by T-8), T-8, T-7, T-6; T-5 and T-4 (out by d) repeat T-6
        ("T-3", 5, 9, 6, 4, (8, 7, 6)),
        # [T-13, T-3]: T-14 (out by T-13) .. T-6
        ("T-3", 10, 14, 6, 9, (8, 7, 6)),
        # BET, [post - 366 s, d]: T-7 (out by then), T-6; T-5 .. T-2 repeat T-6
        (BET, 5, 7, 6, 2, None),
    ],
    ids=["T-3-5m", "T-3-10m", "BET-5m"],
)
def test_a_repeated_carried_board_is_not_an_update(
    world: Path, decision: str, w: int, oldest: int, newest: int, count: int, accel
) -> None:
    """STALE: the boards stamped T-5 .. T-2 repeat T-6's prices. The window uses distinct updates
    only, each at its own stamp: the velocity runs to the T-6 update over the minutes to it, not
    diluted over the repeats' later stamps."""
    got = rows_at(world, decision)
    y = {m: ln_shares(stale_win(m)) for m in range(2, 16)}
    for h in range(1, 9):
        row = got[STALE.key(h)]
        present(
            row, f"win_velocity_{w}m", (y[newest][h] - y[oldest][h]) / (oldest - newest), tol=TOL
        )
        present(row, f"win_elapsed_{w}m", float(oldest - newest))
        present(row, f"win_updates_{w}m", float(count))
        if accel is None:
            missing(row, f"win_accel_{w}m", UNDEF)
        else:
            present(row, f"win_accel_{w}m", second(y, *accel, h), tol=TOL)
    # the board age still reads the newest board, the update gap the T-6 update (#1290)
    d_s = {"T-3": 180, BET: BET_S}[decision]
    present(got[STALE.key(1)], "win_update_gap_s", 360.0 - d_s)


# ---------------------------------------------------------------------------------------------
# Cross-pool late moves
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("decision", "at_d"), [("T-3", 4), (BET, 2)], ids=["T-3", "BET"])
def test_cross_pool_gap_change_since_t5(world: Path, decision: str, at_d: int) -> None:
    """LATE: gap = ln(Harville strength / Win share), each pool's board and the Win board out by
    the point. t5: Place S1, Quinella S2, Wide S4 beside Win T-6; d: Place S2 (at BET its T-2 board
    from S3 is out only after d), Quinella S1, Wide S2 beside Win T-4 (T-3) or T-2 (BET)."""
    got = rows_at(world, decision)
    q5, qd = shares(lw(6)), shares(lw(at_d))
    values = {pool: set() for pool in TICKET_XP}
    for h in range(1, 9):  # the gaps at d first (#1212's, already built)
        for pool in TICKET_XP:
            gap_d = math.log(XP_D[pool][h - 1] / qd[h])
            present(got[LATE.key(h)], f"xp_{pool}_gap_d", gap_d, tol=FIT)
    for h in range(1, 9):
        row = got[LATE.key(h)]
        for pool in TICKET_XP:
            gap_d = math.log(XP_D[pool][h - 1] / qd[h])
            gap_t5 = math.log(XP_T5[pool][h - 1] / q5[h])
            present(row, f"xp_{pool}_gap_change_t5", gap_d - gap_t5, tol=FIT)
            values[pool].add(round(row[f"xp_{pool}_gap_change_t5"], 6))
    for pool, seen in values.items():
        assert len(seen) > 1, pool  # varies within the race


# ---------------------------------------------------------------------------------------------
# Before Team-Nave: source_not_yet_existing, board age and update gap defined
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_before_team_nave_the_late_tier_is_source_not_yet_existing(
    world: Path, decision: str
) -> None:
    """OLD (2020-09-20): JRA-VAN's T-6 board carried through t5 .. t1 is not observed inactivity:
    every late-tier feature is `source_not_yet_existing`, never a zero move or a coarse velocity.
    The board age and update gap stay defined (the T-6 board at T-3 and BET; T-11 for Win, T-17
    for Place at T-10), as do the levels and the gaps at d."""
    got = rows_at(world, decision)
    win_stamp, place_stamp = {"T-3": (6, 6), BET: (6, 6), "T-10": (11, 17)}[decision]
    d_s = {"T-3": 180, BET: BET_S, "T-10": 600}[decision]
    for h in range(1, 9):
        row = got[OLD.key(h)]
        present(row, "win_board_age_s", 60.0 * win_stamp - d_s)
        present(row, "win_update_gap_s", 60.0 * win_stamp - d_s)
        present(row, "place_board_age_s", 60.0 * place_stamp - d_s)
        present(row, "place_update_gap_s", 60.0 * place_stamp - d_s)
        held = {6: S3, 11: S2, 17: S1}[win_stamp]
        present(row, "win_ln_share_t10", ln_shares([0.8 / x for x in S2])[h], tol=TOL)
        present(
            row,
            "xp_quinella_gap_d",
            math.log(held[h - 1] / shares([0.8 / x for x in held])[h]),
            tol=FIT,
        )
    for h in range(1, 9):
        for name in LATE_TIER:
            missing(got[OLD.key(h)], name, NEW)
