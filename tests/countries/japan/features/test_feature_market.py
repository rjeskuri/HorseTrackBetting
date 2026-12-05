"""Ticket #1212: the market concept on the odds checkpoint grid (docs/feature-spec.md 1.1 to 1.3,
2.1 and 3), wave 1 of the feature spec.

Contract pinned here (the coder follows it):

- `features.market` declares `NAME = "market"` and `CONCEPT` (a `registry.Concept`) registered in
  `registry.default_registry()`, built through `store.build_concept("market", decision, year)`,
  with `history(year, decision, spine)` and `live(inputs, decision)` one function, and
  `coverage_report(decision, *, path, years)`.
- Inputs (history): the spine, the frame blocks `board_<cp>` (JRA-VAN Win, Place, pool totals) and
  `pairs_<cp>` / `pairs/pairs_board` (JRA-VAN Quinella and Bracket Quinella) for every cp of
  `frame.checkpoints.GRID`, `tn_late_<cp>` (Team-Nave Win and Place at the grid's points of at most
  15 minutes; from 2020, no file before), the card block's `bracket`, and the store table
  `teamnave_odds/<KIND>/<YYYY>` for WIDE, UMATAN and SANFUKU (from 2020, no file before) with
  Team-Nave's lag file (`reports/teamnave-board-lag.json`: a snapshot is out at its stamp +
  lag_s). Odds are read as stored, never rounded.
- d is the decision time, post_utc minus 3 or 10 minutes; a grid point's time is post - k min at
  t<k>, 00:00 JST of the race date at eve, 09:00 JST at morning, its own stamp at open; the grid
  points up to d are those whose time is at or before d, and "d" itself is the last of them (t3
  at T-3, t10 at T-10).
- The board used at grid point cp: the freshest (latest stamp) of the boards of both sources at
  the grid points up to cp whose avail_utc is at or before d (a board out exactly at d counts); a
  stamp tie goes to JRA-VAN; Place comes from the board Win comes from. No such board:
  `not_yet_available`. A grid point after d: `not_yet_available`, as is every feature that needs
  it. `tn_source_<cp>` (cp in t15, t10, t5..t1) is 1 when the board used at cp is Team-Nave's, 0
  when JRA-VAN's.
- Shares: q_i = (1/O_i) / sum_j (1/O_j) over the race's priced, unscratched runners on that board;
  Win on `win_odds`, Place on the low end `place_lo`; level `<pool>_ln_share_<cp>` = ln q.
- Moves: `<pool>_move_<a>_<b>` (consecutive grid points) and `<pool>_phase_<a>_<b>` (open-morning,
  morning-t60, t60-t20, t20-t10, t10-t5, t5-d) = level(b) - level(a); two points holding the same
  board move 0. `<pool>_late_share` = (level(d) - level(t20)) / (level(d) - level(open)), missing
  `structurally_undefined` when the denominator is 0.
- Velocity over the last W minutes (W 5, 10, 20): the boards used at the grid points whose times
  lie in [d - W, d] (both ends), deduplicated by stamp; `<pool>_velocity_<W>m` = (level at the
  newest stamp - level at the oldest) / minutes between them; `<pool>_accel_<W>m` = 2 (v2 - v1) /
  (s3 - s1) on the newest three distinct stamps s1 < s2 < s3 (v1, v2 the two slopes), per minute;
  too few distinct stamps: `structurally_undefined`. `<pool>_updates_<W>m` = the distinct stamps
  counted; `<pool>_board_age_s` = d - the stamp of the board used at d, in seconds.
- Cross-pool, pools place_lo, place_hi, quinella, bracket (JRA-VAN) and wide, exacta, trio
  (Team-Nave): an exact Harville fit of win strengths to each pool's normalised implied
  probabilities (Place pays three places for 8+ starters; a bracket is a set of horse numbers);
  `xp_<pool>_ln_implied_d` = ln of the fitted strength on the pool's board used at d,
  `xp_<pool>_gap_<t15|d>` = ln(implied / Win share) at that grid point, `xp_<pool>_gap_change` =
  gap_d - gap_t15. A Team-Nave pool before 2020-09-26: `source_not_yet_existing`; from then on
  without a snapshot out by d: `not_yet_available`.
- Money (JRA-VAN board totals, among JRA-VAN boards only): `money_<pool>_log1p_<cp>` = log1p(yen)
  for win, place, quinella, bracket at every grid point; `money_<pool>_growth_<a>_<b>` = the
  log1p difference over the six phases, negative increments kept; `win_new_money_ratio_<a>_<b>`
  for (t60, t20) and (t20, d) = ((q_b W_b - q_a W_a) / (W_b - W_a)) / q_a (Win share q, Win pool
  W), the formula as it stands for a negative increment and `structurally_undefined` for none;
  `money_<pool>_win_ln_ratio_d` = ln(pool / Win pool) on the board used at d.
- Live: `live({"card": <the day's spine rows plus "bracket">, "logs": <the day's rows of our
  logs, logger.compact.DAY_SCHEMA>}, decision)` resamples the logs to the grid (a row out at its
  fetched_utc) and feeds the history's function; it has no Team-Nave input, so on a logged day
  whose history holds no Team-Nave rows `features.parity.parity` answers "parity".
- `coverage_report(decision, *, path, years)` writes, through `core.eval.reports.write_report`
  (sources jravan and teamnave, refused inside the repository), JSON {"concept", "decision",
  "years": {"<YYYY>": {"rows", "features": {name: {"present", "missing": {reason: rows}}}}}}.

Data: synthetic frame files, Team-Nave tables, lag files and logs (market_synth.py) under tmp with
HORSETRACK_DATA_DIR there; holdout days stood in. Expected values are worked out from the race
descriptions below by hand or from first principles (the Harville model for the cross-pool
cases), never by calling the code under test.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.frame.checkpoints import GRID, MINUTES

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import market
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import DECISIONS, build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import market_synth as ms
from market_synth import Board, PairBoard, Race, Snapshot

REPO = Path(__file__).resolve().parents[4]
NAME = "market"
NY = Reason.NOT_YET_AVAILABLE.value
NEW = Reason.SOURCE_NOT_YET_EXISTING.value
UNDEF = Reason.STRUCTURALLY_UNDEFINED.value
FIT = 1e-4  # the Harville fit recovers ln p to this (prices are exact; Win odds are float32)

PHASES = (
    ("open", "morning"),
    ("morning", "t60"),
    ("t60", "t20"),
    ("t20", "t10"),
    ("t10", "t5"),
    ("t5", "d"),
)
CONSECUTIVE = tuple(zip(GRID[:-1], GRID[1:], strict=True))
WINDOWS = (5, 10, 20)
XP_POOLS = ("place_lo", "place_hi", "quinella", "bracket", "wide", "exacta", "trio")
XP_WHAT = ("ln_implied_d", "gap_t15", "gap_d", "gap_change")
TN_ONLY = ("wide", "exacta", "trio")
MONEY_POOLS = ("win", "place", "quinella", "bracket")
NEW_MONEY = (("t60", "t20"), ("t20", "d"))


def level(pool: str, cp: str) -> str:
    return f"{pool}_ln_share_{cp}"


def move(pool: str, a: str, b: str) -> str:
    return f"{pool}_move_{a}_{b}"


def phase(pool: str, a: str, b: str) -> str:
    return f"{pool}_phase_{a}_{b}"


def late(pool: str) -> str:
    return f"{pool}_late_share"


def velocity(pool: str, w: int) -> str:
    return f"{pool}_velocity_{w}m"


def accel(pool: str, w: int) -> str:
    return f"{pool}_accel_{w}m"


def updates(pool: str, w: int) -> str:
    return f"{pool}_updates_{w}m"


def age(pool: str) -> str:
    return f"{pool}_board_age_s"


def source(cp: str) -> str:
    return f"tn_source_{cp}"


def xp(pool: str, what: str) -> str:
    return f"xp_{pool}_{what}"


def money(pool: str, cp: str) -> str:
    return f"money_{pool}_log1p_{cp}"


def growth(pool: str, a: str, b: str) -> str:
    return f"money_{pool}_growth_{a}_{b}"


def new_money(a: str, b: str) -> str:
    return f"win_new_money_ratio_{a}_{b}"


def money_ratio(pool: str) -> str:
    return f"money_{pool}_win_ln_ratio_d"


SIDES = ("win", "place")
PINNED = (
    *(level(p, cp) for p in SIDES for cp in GRID),
    *(move(p, a, b) for p in SIDES for a, b in CONSECUTIVE),
    *(phase(p, a, b) for p in SIDES for a, b in PHASES),
    *(late(p) for p in SIDES),
    *(f(p, w) for f in (velocity, accel, updates) for p in SIDES for w in WINDOWS),
    *(age(p) for p in SIDES),
    *(source(cp) for cp in ms.TN_POINTS),
    *(xp(pool, what) for pool in XP_POOLS for what in XP_WHAT),
    *(money(p, cp) for p in MONEY_POOLS for cp in GRID),
    *(growth(p, a, b) for p in MONEY_POOLS for a, b in PHASES),
    *(new_money(a, b) for a, b in NEW_MONEY),
    *(money_ratio(p) for p in ("place", "quinella", "bracket")),
)


# ---------------------------------------------------------------------------------------------
# The races
# ---------------------------------------------------------------------------------------------


def boards(
    stamps: dict[str, datetime], make: Callable[[int, datetime, datetime], Board], lag_s: float
) -> dict[str, Board]:
    """One board per distinct stamp (capture g, in stamp order), shared by the grid points that
    hold it, out at its stamp + lag_s."""
    order = sorted(set(stamps.values()))
    made = {s: make(g, s, s + timedelta(seconds=lag_s)) for g, s in enumerate(order)}
    return {cp: made[s] for cp, s in stamps.items()}


def captures(stamps: dict[str, datetime]) -> dict[str, int]:
    order = sorted(set(stamps.values()))
    return {cp: order.index(s) for cp, s in stamps.items()}


def pre2023_stamps(race: Race) -> dict[str, datetime]:
    """JRA-VAN's pre-2023 grid: open 17:30 and eve 21:00 JST the day before, morning 08:40, t60
    to t15 half a minute before the point, t10 the T-11 capture (post - 11.5 min), t5 to t1 the
    T-6 capture (post - 6.5 min, one board repeated)."""
    out = {"open": race.jst(-1, 17, 30), "eve": race.jst(-1, 21, 0), "morning": race.jst(0, 8, 40)}
    for cp in GRID[3:]:
        k = MINUTES[cp]
        out[cp] = race.at(-(k + 0.5)) if k >= 15 else race.at(-11.5 if k == 10 else -6.5)
    return out


# BASE (2019, before Team-Nave): four runners, horse 4 scratched; the pre-2023 JRA-VAN grid.
# Captures g 0..14: open, eve, morning, t60..t20, t15, t10 (T-11), then t5..t1 (T-6).
BASE = Race("jra:2019-06-01:TOK:01", "10:05", 4, 1)
BASE_STAMPS = pre2023_stamps(BASE)
BASE_G = captures(BASE_STAMPS)
BASE_W = (1e5, 2e5, 4e5, 6e5, 7e5, 8e5, 9e5, 1.0e6, 1.1e6, 1.2e6, 1.3e6, 1.5e6, 1.7e6, 1.4e6, 2.0e6)


def base_win(g: int) -> tuple[float, ...]:
    return (2.0 + 0.25 * g, 5.0 - 0.25 * g, 4.0 + 0.5 * (g % 3), 9.0)


def base_place(g: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (1.25 + 0.125 * g, 2.0 - 0.0625 * g, 1.5 + 0.25 * (g % 2), 3.0)
    return lo, tuple(x + 0.5 for x in lo)


def base_pools(g: int) -> dict[str, float]:
    return {
        "win": BASE_W[g],
        "place": 3e5 + 5e4 * g,
        "quinella": 8e5 + 1e5 * g,
        "bracket": 1e5 + 2e4 * g,
    }


BASE.jv = boards(
    BASE_STAMPS,
    lambda g, s, a: Board(s, a, base_win(g), *base_place(g), frozenset({4}), base_pools(g)),
    lag_s=30.0,
)

# AVAIL (2019): three runners. The t3 board (post - 3.2 min) is out at post - 2.7, after T-3; the
# t4 board (post - 3.5) is out exactly at T-3; the t10 board (post - 10.25) is out at post - 9.75,
# after T-10 but before T-3. The open board carries the t4 board's prices (capture 15), and the
# Win pool stands at 1.5M from t20 on. Captures g 0..18 by stamp.
AVAIL = Race("jra:2019-06-01:TOK:02", "10:40", 3, 2)
AVAIL_STAMPS = {
    "open": AVAIL.jst(-1, 17, 0),
    "eve": AVAIL.jst(-1, 21, 30),
    "morning": AVAIL.jst(0, 8, 45),
    **{cp: AVAIL.at(-(MINUTES[cp] + 0.5)) for cp in GRID[3:13]},  # t60..t15
    "t10": AVAIL.at(-10.25),
    "t5": AVAIL.at(-5.5),
    "t4": AVAIL.at(-3.5),
    "t3": AVAIL.at(-3.2),
    "t2": AVAIL.at(-2.4),
    "t1": AVAIL.at(-1.4),
}
AVAIL_G = captures(AVAIL_STAMPS)


def avail_win(g: int) -> tuple[float, ...]:
    g = 15 if g == 0 else g
    return (3.0 + 0.25 * g, 6.0 - 0.25 * g, 2.5 + 0.125 * g)


def avail_place(g: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    g = 15 if g == 0 else g
    lo = (1.5 + 0.0625 * g, 2.5 - 0.0625 * g, 1.25 + 0.03125 * g)
    return lo, tuple(x + 0.5 for x in lo)


def avail_w(g: int) -> float:
    return 1e5 * (g + 1) if g <= 10 else 1.5e6


AVAIL.jv = boards(
    AVAIL_STAMPS,
    lambda g, s, a: Board(s, a, avail_win(g), *avail_place(g), pools={"win": avail_w(g)}),
    lag_s=30.0,
)

# NONE (2019): no board at any grid point.
NONE = Race("jra:2019-06-01:TOK:03", "11:15", 2, 3)


def short_win(g: int) -> tuple[float, ...]:
    return (2.0 + 0.25 * g, 3.5 - 0.25 * g)


def short_boards(race: Race) -> dict[str, Board]:
    """JRA-VAN boards at t20, t15 and t10 only (captures 0, 1, 2)."""
    stamps = {"t20": race.at(-20.5), "t15": race.at(-15.5), "t10": race.at(-11.5)}
    return boards(
        stamps,
        lambda g, s, a: Board(s, a, short_win(g), (1.5, 1.75 + 0.125 * g), (2.0, 2.25 + 0.125 * g)),
        lag_s=30.0,
    )


# PRE: the Sunday before Team-Nave's first day; FIRST: that first day, no Team-Nave snapshot.
PRE = Race("jra:2020-09-20:NAK:01", "10:10", 2, 4)
FIRST = Race("jra:2020-09-26:NAK:01", "10:10", 2, 5)
PRE.jv, FIRST.jv = short_boards(PRE), short_boards(FIRST)

# TN (2021): three runners; the pre-2023 JRA-VAN grid and Team-Nave late boards. At t15 both
# stamps are post - 15.5 (a tie); Team-Nave's t10 (post - 10.5) beats JRA-VAN's T-11 board, its
# t5 (-5.5) and t4 (-4.5) the repeated T-6 board; its t3 board (-3.1) is out at post - 2.77, after
# T-3, so the t3 point holds its t4 board. Team-Nave boards are out at stamp + 20 s.
TN = Race("jra:2021-05-01:TOK:05", "12:00", 3, 6)
TN_STAMPS = pre2023_stamps(TN)
TN_G = captures(TN_STAMPS)
NAVE_STAMPS = {
    "t15": -15.5,
    "t10": -10.5,
    "t5": -5.5,
    "t4": -4.5,
    "t3": -3.1,
    "t2": -2.5,
    "t1": -1.5,
}
NAVE_M = {cp: i for i, cp in enumerate(ms.TN_POINTS)}


def tn_jv_win(g: int) -> tuple[float, ...]:
    return (2.5 + 0.25 * g, 3.0 + 0.125 * g, 7.0 - 0.25 * g)


def tn_jv_place(g: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (1.25 + 0.0625 * g, 1.5 + 0.0625 * g, 3.0 - 0.0625 * g)
    return lo, tuple(x + 0.75 for x in lo)


def nave_win(m: int) -> tuple[float, ...]:
    return (2.0 + 0.5 * m, 4.5 - 0.25 * m, 5.0 + 0.25 * m)


def nave_place(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (1.125 + 0.125 * m, 1.75, 2.25 - 0.125 * m)
    return lo, tuple(x + 0.5 for x in lo)


TN.jv = boards(TN_STAMPS, lambda g, s, a: Board(s, a, tn_jv_win(g), *tn_jv_place(g)), lag_s=30.0)
TN.tn = {
    cp: Board(
        TN.at(minutes),
        TN.at(minutes) + timedelta(seconds=ms.TN_LAG_S),
        nave_win(NAVE_M[cp]),
        *nave_place(NAVE_M[cp]),
    )
    for cp, minutes in NAVE_STAMPS.items()
}

# XP (2021): nine runners, brackets 1..7 one horse each and bracket 8 horses 8 and 9. Every pool
# is priced exactly from Harville with strengths P (any takeout); Win holds P at t15 and Q at t10.
XP = Race("jra:2021-05-01:TOK:07", "13:00", 9, 7, brackets=(1, 2, 3, 4, 5, 6, 7, 8, 8))
P = (0.30, 0.18, 0.14, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03)
Q = (0.22, 0.20, 0.15, 0.11, 0.09, 0.08, 0.07, 0.05, 0.03)
PLACE3 = ms.top_k(P, 3)


def harville_board(stamp: datetime, avail: datetime, win: Sequence[float]) -> Board:
    return Board(
        stamp,
        avail,
        tuple(0.8 / x for x in win),
        tuple(0.8 / x for x in PLACE3),
        tuple(1.6 / x for x in PLACE3),
    )


def harville_pairs(stamp: datetime, avail: datetime) -> PairBoard:
    return PairBoard(
        stamp,
        avail,
        {pair: 0.75 / x for pair, x in ms.quinella(P).items()},
        {pair: 0.75 / x for pair, x in ms.bracket_quinella(P, XP.brackets or ()).items()},
    )


def harville_snapshots(stamps: Sequence[datetime]) -> dict[str, tuple[Snapshot, ...]]:
    wide = {f"{a}-{b}": (0.75 / x, 1.5 / x) for (a, b), x in ms.wide(P).items()}
    exacta = {f"{a}-{b}": (0.75 / x, None) for (a, b), x in ms.exacta(P).items()}
    trio = {f"{a}-{b}-{c}": (0.75 / x, None) for (a, b, c), x in ms.trio(P).items()}
    return {
        "WIDE": tuple(Snapshot(s, wide) for s in stamps),
        "UMATAN": tuple(Snapshot(s, exacta) for s in stamps),
        "SANFUKU": tuple(Snapshot(s, trio) for s in stamps),
    }


XP_T15, XP_T10 = XP.at(-15.5), XP.at(-10.5)
XP.jv = {
    "t15": harville_board(XP_T15, XP.at(-15.25), P),
    "t10": harville_board(XP_T10, XP.at(-10.25), Q),
}
XP.pairs = {
    "t15": harville_pairs(XP_T15, XP.at(-15.25)),
    "t10": harville_pairs(XP_T10, XP.at(-10.25)),
}
XP.kinds = harville_snapshots((XP_T15, XP_T10))


# LOG1, LOG2 (2026, logged days, development days): eight runners, every pool at every grid point,
# one capture per point (open and eve one capture the evening before), out 20 s after its stamp;
# our logs hold the same boards.
def logged(race: Race, shift: int) -> Race:
    stamps = {
        "open": race.jst(-1, 18, 0),
        "eve": race.jst(-1, 18, 0),
        "morning": race.jst(0, 8, 30),
    }
    stamps |= {cp: race.at(-(MINUTES[cp] + 0.5)) for cp in GRID[3:]}

    def win(g: int) -> tuple[float, ...]:
        return tuple(2.0 + 0.5 * h + 0.25 * ((g + h + shift) % 4) for h in range(1, 9))

    def place(g: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
        lo = tuple(1.0 + 0.25 * h + 0.25 * ((g + shift) % 2) for h in range(1, 9))
        return lo, tuple(x + 1.0 for x in lo)

    def pools(g: int) -> dict[str, float]:
        return {
            "win": 1e6 + 1e5 * g + 1e4 * shift,
            "place": 6e5 + 5e4 * g,
            "quinella": 9e5 + 8e4 * g,
            "bracket": 2e5 + 1e4 * g,
        }

    race.jv = boards(stamps, lambda g, s, a: Board(s, a, win(g), *place(g), pools=pools(g)), 20.0)
    order = sorted(set(stamps.values()))
    pair_boards = {
        s: PairBoard(
            s,
            s + timedelta(seconds=20),
            {
                (a, b): 5.0 + 1.5 * a + 0.5 * b + 0.25 * ((g + shift) % 3)
                for a in range(1, 9)
                for b in range(a + 1, 9)
            },
            {
                (x, y): 4.0 + x + 0.5 * y + 0.25 * (g % 2)
                for x in range(1, 9)
                for y in range(x + 1, 9)
            },
        )
        for g, s in enumerate(order)
    }
    race.pairs = {cp: pair_boards[s] for cp, s in stamps.items()}
    return race


LOG1 = logged(Race("jra:2026-11-07:TOK:01", "10:05", 8, 8), 0)
LOG2 = logged(Race("jra:2026-11-08:KYO:02", "10:35", 8, 9), 1)
LOG1_G = captures({cp: b.stamp for cp, b in LOG1.jv.items()})
HELD = date(2026, 11, 14)  # stood in as the one holdout day

RACES = (BASE, AVAIL, NONE, PRE, FIRST, TN, XP, LOG1, LOG2)
LOGGED = (LOG1, LOG2)
YEARS = (2019, 2020, 2021, 2026)


# ---------------------------------------------------------------------------------------------
# Expected values, by hand
# ---------------------------------------------------------------------------------------------


def f32(x: float) -> float:
    return float(np.float32(x))


def shares(
    odds: Sequence[float | None], scratched: frozenset[int] = frozenset(), *, stored32: bool = True
) -> dict[int, float]:
    """q_h = (1/O_h) / sum (1/O_j) over the priced, unscratched horses, odds as the block stores
    them (float32 for `board_<cp>`, float64 for `tn_late_<cp>`)."""
    inv = {
        h: 1.0 / (f32(o) if stored32 else o)
        for h, o in enumerate(odds, start=1)
        if o is not None and o > 0 and h not in scratched
    }
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def ln_shares(
    odds: Sequence[float | None], scratched: frozenset[int] = frozenset(), *, stored32: bool = True
) -> dict[int, float]:
    return {h: math.log(v) for h, v in shares(odds, scratched, stored32=stored32).items()}


def base_y(cp: str) -> dict[int, float]:
    return ln_shares(base_win(BASE_G[cp]), frozenset({4}))


def base_yp(cp: str) -> dict[int, float]:
    return ln_shares(base_place(BASE_G[cp])[0], frozenset({4}))


def avail_y(g: int) -> dict[int, float]:
    return ln_shares(avail_win(g))


def tn_jv(cp: str) -> dict[int, float]:
    return ln_shares(tn_jv_win(TN_G[cp]))


def tn_nave(cp: str) -> dict[int, float]:
    return ln_shares(nave_win(NAVE_M[cp]), stored32=False)


def tn_nave_place(cp: str) -> dict[int, float]:
    return ln_shares(nave_place(NAVE_M[cp])[0], stored32=False)


# ---------------------------------------------------------------------------------------------
# Fixtures and readers
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    """The world written once and `market` built for every year at both decision times."""
    root = (tmp_path_factory.mktemp("market") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, {HELD})
        ms.write_world(root, RACES)
        ms.write_logs(root, LOGGED)
        for year in YEARS:
            for decision in DECISIONS:
                build_concept(NAME, decision, year)
        yield root


def store(data: Path, decision: str, year: int) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, NAME, decision, year))


def card_of(data: Path, race: Race) -> pd.DataFrame:
    table = pq.read_table(syn.frame_path(data, "runners", "spine", f"{race.day.year}.parquet"))
    card = table.filter(pc.equal(table["race_date"], race.day)).to_pandas()
    return card.assign(bracket=[race.bracket(int(h)) for h in card["horse_no"]])


def logs_of(data: Path, race: Race) -> pd.DataFrame:
    return pq.read_table(ms.log_path(data, race.day)).to_pandas()


def live_inputs(data: Path, race: Race) -> dict:
    return {"card": card_of(data, race), "logs": logs_of(data, race)}


def present(row: dict, name: str, expected: float, *, tol: float = 1e-9) -> None:
    got, why = row[name], row[name + "__reason"]
    assert not syn.isnull(got), f"{name}: missing ({why}), expected {expected}"
    assert syn.isnull(why), f"{name}: present with a reason {why!r}"
    assert float(got) == pytest.approx(expected, abs=tol), name


def missing(row: dict, name: str, reason: str | None = None) -> None:
    got, why = row[name], row[name + "__reason"]
    assert syn.isnull(got), f"{name}: {got}, expected missing ({reason})"
    assert not syn.isnull(why), f"{name}: missing without a reason"
    if reason is not None:
        assert why == reason, f"{name}: reason {why!r}, expected {reason!r}"


# ---------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_market_with_its_features() -> None:
    reg = default_registry()
    assert market.NAME == NAME and reg.concept(NAME) is market.CONCEPT
    assert callable(market.CONCEPT.history) and callable(market.CONCEPT.live)
    declared = {f.name: f for f in market.CONCEPT.features}
    absent = [n for n in PINNED if n not in declared]
    assert not absent, absent
    for name in PINNED:
        assert Reason.NOT_YET_AVAILABLE in declared[name].reasons, name
    for pool in TN_ONLY:
        for what in XP_WHAT:
            assert Reason.SOURCE_NOT_YET_EXISTING in declared[xp(pool, what)].reasons
    undefined = [late(p) for p in SIDES] + [new_money(a, b) for a, b in NEW_MONEY]
    undefined += [f(p, w) for f in (velocity, accel) for p in SIDES for w in WINDOWS]
    for name in undefined:
        assert Reason.STRUCTURALLY_UNDEFINED in declared[name].reasons, name
    assert any("board_" in i for i in declared[level("win", "t20")].inputs)
    assert any("tn_late_" in i for i in declared[level("win", "t10")].inputs)
    assert any("pairs" in i for i in declared[xp("quinella", "gap_d")].inputs)
    assert any("teamnave_odds" in i for i in declared[xp("trio", "gap_d")].inputs)


# ---------------------------------------------------------------------------------------------
# Levels and availability
# ---------------------------------------------------------------------------------------------


def test_levels_are_ln_shares_over_the_priced_unscratched_field(built: Path) -> None:
    got = store(built, "T-3", 2019)
    for cp in GRID[: GRID.index("t3") + 1]:
        win, place = base_y(cp), base_yp(cp)
        for h in (1, 2, 3):
            present(got[BASE.key(h)], level("win", cp), win[h])
            present(got[BASE.key(h)], level("place", cp), place[h])
        total = sum(math.exp(got[BASE.key(h)][level("win", cp)]) for h in (1, 2, 3))
        assert total == pytest.approx(1.0, abs=1e-12), cp
        missing(got[BASE.key(4)], level("win", cp))  # scratched: out of the field
        missing(got[BASE.key(4)], level("place", cp))
    # before Team-Nave every board is JRA-VAN's
    for h in (1, 2, 3):
        present(got[BASE.key(h)], source("t10"), 0.0)
        present(got[BASE.key(h)], source("t3"), 0.0)


def test_grid_points_after_the_decision_time_are_not_yet_available(built: Path) -> None:
    t10, t3 = store(built, "T-10", 2019), store(built, "T-3", 2019)
    for h in (1, 2, 3):
        row10, row3 = t10[BASE.key(h)], t3[BASE.key(h)]
        present(row10, level("win", "t10"), base_y("t10")[h])  # the T-11 board at t10
        for cp in ("t5", "t4", "t3", "t2", "t1"):
            missing(row10, level("win", cp), NY)
            missing(row10, level("place", cp), NY)
            missing(row10, source(cp), NY)
            missing(row10, money("win", cp), NY)
        for cp in ("t2", "t1"):
            missing(row3, level("win", cp), NY)
            missing(row3, source(cp), NY)
        missing(row10, move("win", "t10", "t5"), NY)
        missing(row10, phase("win", "t10", "t5"), NY)
        missing(row10, phase("win", "t5", "d"), NY)
        missing(row10, growth("win", "t5", "d"), NY)
        missing(row3, move("win", "t3", "t2"), NY)


def test_a_board_not_out_by_the_decision_gives_way_to_the_freshest_earlier_one(
    built: Path,
) -> None:
    t3, t10 = store(built, "T-3", 2019), store(built, "T-10", 2019)
    places = {g: ln_shares(avail_place(g)[0]) for g in (12, 13, 14, 15)}
    for h in (1, 2, 3):
        row3, row10 = t3[AVAIL.key(h)], t10[AVAIL.key(h)]
        # T-3: the t3 board is out after T-3; the t4 board, out exactly at T-3, stands in
        present(row3, level("win", "t4"), avail_y(15)[h])
        present(row3, level("win", "t3"), avail_y(15)[h])
        present(row3, level("place", "t3"), places[15][h])
        present(row3, move("win", "t4", "t3"), 0.0)
        present(row3, age("win"), 30.0)
        # the t10 board is out by T-3, though not by post - 10
        present(row3, level("win", "t10"), avail_y(13)[h])
        # the 5-minute window's boards: t5 (post - 5.5) and t4 (post - 3.5), which t3 repeats
        present(row3, velocity("win", 5), (avail_y(15)[h] - avail_y(14)[h]) / 2.0)
        present(row3, updates("win", 5), 2.0)
        missing(row3, accel("win", 5), UNDEF)
        # T-10: the t10 board is not out; the t15 board stands in, with its age
        present(row10, level("win", "t10"), avail_y(12)[h])
        present(row10, level("place", "t10"), places[12][h])
        present(row10, move("win", "t15", "t10"), 0.0)
        present(row10, age("win"), 330.0)


@pytest.mark.parametrize("decision", DECISIONS)
def test_a_race_without_any_board_is_not_yet_available(built: Path, decision: str) -> None:
    got = store(built, decision, 2019)
    names = (
        level("win", "t20"),
        level("place", "morning"),
        move("win", "t25", "t20"),
        phase("win", "t60", "t20"),
        late("win"),
        velocity("win", 10),
        accel("place", 20),
        updates("win", 5),
        age("win"),
        source("t10"),
        xp("quinella", "gap_d"),
        xp("place_lo", "ln_implied_d"),
        money("win", "t20"),
        growth("win", "t60", "t20"),
        new_money("t60", "t20"),
        money_ratio("place"),
    )
    for key in NONE.keys():
        for name in names:
            missing(got[key], name, NY)
        for pool in TN_ONLY:
            missing(got[key], xp(pool, "gap_d"), NEW)  # 2019: Team-Nave did not exist yet


# ---------------------------------------------------------------------------------------------
# The fresher board of the two sources
# ---------------------------------------------------------------------------------------------


def test_the_fresher_of_jra_van_and_team_nave_is_used_with_a_source_flag(built: Path) -> None:
    t3, t10 = store(built, "T-3", 2021), store(built, "T-10", 2021)
    for h in (1, 2, 3):
        for got in (t3, t10):
            row = got[TN.key(h)]
            present(row, level("win", "morning"), tn_jv("morning")[h])  # JRA-VAN only
            # t15: one stamp on both boards; the tie goes to JRA-VAN
            present(row, level("win", "t15"), tn_jv("t15")[h])
            present(row, source("t15"), 0.0)
            # t10: Team-Nave's board (post - 10.5) is fresher than JRA-VAN's T-11 board
            present(row, level("win", "t10"), tn_nave("t10")[h])
            present(row, level("place", "t10"), tn_nave_place("t10")[h])
            present(row, source("t10"), 1.0)
        row = t3[TN.key(h)]
        present(row, level("win", "t5"), tn_nave("t5")[h])
        present(row, level("win", "t4"), tn_nave("t4")[h])
        present(row, source("t5"), 1.0)
        # t3: Team-Nave's t3 board is out after T-3; the freshest board out is its t4 board
        present(row, level("win", "t3"), tn_nave("t4")[h])
        present(row, level("place", "t3"), tn_nave_place("t4")[h])
        present(row, source("t3"), 1.0)
        present(row, age("win"), 90.0)
        present(t10[TN.key(h)], age("win"), 30.0)


@pytest.mark.parametrize("decision", DECISIONS)
def test_team_nave_pools_before_its_first_day_are_source_not_yet_existing(
    built: Path, decision: str
) -> None:
    y2019, y2020, y2021 = (store(built, decision, y) for y in (2019, 2020, 2021))
    for pool in TN_ONLY:
        for what in XP_WHAT:
            name = xp(pool, what)
            for h in (1, 2, 3):
                missing(y2019[BASE.key(h)], name, NEW)
                missing(y2021[TN.key(h)], name, NY)  # Team-Nave exists, no snapshot of the race
            for key in PRE.keys():
                missing(y2020[key], name, NEW)  # 2020-09-20: before 2020-09-26
            for key in FIRST.keys():
                missing(y2020[key], name, NY)  # its first day: no snapshot, not a missing source
    for race in (PRE, FIRST):
        expected = ln_shares(short_win(2))  # the t10 board, capture 2
        for h in (1, 2):
            present(y2020[race.key(h)], source("t10"), 0.0)
            present(y2020[race.key(h)], level("win", "t10"), expected[h])


# ---------------------------------------------------------------------------------------------
# Moves and the late share
# ---------------------------------------------------------------------------------------------


def test_consecutive_and_phase_moves_are_ln_share_differences(built: Path) -> None:
    t3, t10 = store(built, "T-3", 2019), store(built, "T-10", 2019)
    upto = GRID.index("t3")
    for h in (1, 2, 3):
        row3, row10 = t3[BASE.key(h)], t10[BASE.key(h)]
        for a, b in CONSECUTIVE:
            if GRID.index(b) <= upto:
                present(row3, move("win", a, b), base_y(b)[h] - base_y(a)[h])
                present(row3, move("place", a, b), base_yp(b)[h] - base_yp(a)[h])
        present(row3, move("win", "t5", "t4"), 0.0)  # one repeated T-6 board
        for a, b in PHASES:
            end = "t3" if b == "d" else b
            present(row3, phase("win", a, b), base_y(end)[h] - base_y(a)[h])
            present(row3, phase("place", a, b), base_yp(end)[h] - base_yp(a)[h])
        for a, b in PHASES[:4]:
            present(row10, phase("win", a, b), base_y(b)[h] - base_y(a)[h])


def test_the_late_share_is_the_part_of_the_total_move_after_t20(built: Path) -> None:
    for decision, end in (("T-3", "t3"), ("T-10", "t10")):
        got = store(built, decision, 2019)
        y, yp = base_y, base_yp
        for h in (1, 2, 3):
            row = got[BASE.key(h)]
            expected = (y(end)[h] - y("t20")[h]) / (y(end)[h] - y("open")[h])
            present(row, late("win"), expected)
            expected = (yp(end)[h] - yp("t20")[h]) / (yp(end)[h] - yp("open")[h])
            present(row, late("place"), expected)
    # AVAIL: the open board's prices are those of the board used at T-3 (t4's): no total move
    t3, t10 = store(built, "T-3", 2019), store(built, "T-10", 2019)
    for h in (1, 2, 3):
        missing(t3[AVAIL.key(h)], late("win"), UNDEF)
        missing(t3[AVAIL.key(h)], late("place"), UNDEF)
        # at T-10 the board used at d is t15's (capture 12) and the open one capture 15's prices
        expected = (avail_y(12)[h] - avail_y(11)[h]) / (avail_y(12)[h] - avail_y(15)[h])
        present(t10[AVAIL.key(h)], late("win"), expected)


# ---------------------------------------------------------------------------------------------
# Velocity and acceleration
# ---------------------------------------------------------------------------------------------


def test_velocity_and_acceleration_are_per_minute_on_the_distinct_stamps_used(
    built: Path,
) -> None:
    t3, t10 = store(built, "T-3", 2021), store(built, "T-10", 2021)
    for h in (1, 2, 3):
        y30, y20, y15 = tn_jv("t30")[h], tn_jv("t20")[h], tn_jv("t15")[h]
        y10, y5, y4 = tn_nave("t10")[h], tn_nave("t5")[h], tn_nave("t4")[h]
        # T-3: the boards used are JRA-VAN's at -20.5 (t20) and -15.5 (t15), then Team-Nave's at
        # -10.5 (t10), -5.5 (t5) and -4.5 (t4, which t3 repeats)
        row = t3[TN.key(h)]
        present(row, velocity("win", 5), (y4 - y5) / 1.0)
        present(row, updates("win", 5), 2.0)
        missing(row, accel("win", 5), UNDEF)
        second = 2.0 * ((y4 - y5) / 1.0 - (y5 - y10) / 5.0) / 6.0
        present(row, velocity("win", 10), (y4 - y10) / 6.0)
        present(row, accel("win", 10), second)
        present(row, updates("win", 10), 3.0)
        present(row, velocity("win", 20), (y4 - y20) / 16.0)
        present(row, accel("win", 20), second)
        present(row, updates("win", 20), 5.0)
        p10, p5, p4 = (tn_nave_place(cp)[h] for cp in ("t10", "t5", "t4"))
        present(row, velocity("place", 10), (p4 - p10) / 6.0)
        present(row, accel("place", 10), 2.0 * ((p4 - p5) / 1.0 - (p5 - p10) / 5.0) / 6.0)
        # T-10: the window [d - W, d] holds its grid points at both ends
        row = t10[TN.key(h)]
        present(row, velocity("win", 5), (y10 - y15) / 5.0)
        present(row, updates("win", 5), 2.0)
        missing(row, accel("win", 5), UNDEF)
        second = 2.0 * ((y10 - y15) / 5.0 - (y15 - y20) / 5.0) / 10.0
        present(row, velocity("win", 10), (y10 - y20) / 10.0)
        present(row, accel("win", 10), second)
        present(row, updates("win", 10), 3.0)
        present(row, velocity("win", 20), (y10 - y30) / 20.0)
        present(row, accel("win", 20), second)
        present(row, updates("win", 20), 5.0)


def test_repeated_boards_leave_the_velocity_undefined_beside_the_update_count(
    built: Path,
) -> None:
    t3 = store(built, "T-3", 2019)
    for h in (1, 2, 3):
        y20, y15, y10, y5 = (base_y(cp)[h] for cp in ("t20", "t15", "t10", "t5"))
        row = t3[BASE.key(h)]
        # t5, t4 and t3 hold one board (post - 6.5): no velocity, one update, its age at T-3
        missing(row, velocity("win", 5), UNDEF)
        missing(row, accel("win", 5), UNDEF)
        missing(row, velocity("place", 5), UNDEF)
        present(row, updates("win", 5), 1.0)
        present(row, age("win"), 210.0)
        # 10 minutes: the T-11 board (post - 11.5) and the T-6 board (post - 6.5)
        present(row, velocity("win", 10), (y5 - y10) / 5.0)
        missing(row, accel("win", 10), UNDEF)
        present(row, updates("win", 10), 2.0)
        # 20 minutes: -20.5, -15.5, -11.5, -6.5
        present(row, velocity("win", 20), (y5 - y20) / 14.0)
        present(row, accel("win", 20), 2.0 * ((y5 - y10) / 5.0 - (y10 - y15) / 4.0) / 9.0)
        present(row, updates("win", 20), 4.0)


# ---------------------------------------------------------------------------------------------
# Cross-pool
# ---------------------------------------------------------------------------------------------


def test_harville_priced_pools_recover_the_win_strengths(built: Path) -> None:
    got = store(built, "T-10", 2021)
    for pool in ("place_lo", "place_hi", "quinella", "wide", "exacta", "trio"):
        for h in range(1, 10):
            present(got[XP.key(h)], xp(pool, "ln_implied_d"), math.log(P[h - 1]), tol=FIT)
    # the bracket pool: horses alone in their bracket are identified one by one; horses 8 and 9
    # share bracket 8, which identifies their total
    for h in range(1, 8):
        present(got[XP.key(h)], xp("bracket", "ln_implied_d"), math.log(P[h - 1]), tol=FIT)
    pair = [got[XP.key(h)][xp("bracket", "ln_implied_d")] for h in (8, 9)]
    assert not any(syn.isnull(v) for v in pair)
    assert math.exp(pair[0]) + math.exp(pair[1]) == pytest.approx(P[7] + P[8], abs=FIT)


def test_cross_pool_gaps_are_ln_implied_over_win_share_and_their_change(built: Path) -> None:
    got = store(built, "T-10", 2021)
    q15 = shares([0.8 / x for x in P])  # Win at t15 holds P (as stored, float32)
    q10 = shares([0.8 / x for x in Q])  # Win at d (t10) holds Q
    for pool in XP_POOLS:
        horses = range(1, 8) if pool == "bracket" else range(1, 10)
        for h in horses:
            row = got[XP.key(h)]
            present(row, xp(pool, "gap_t15"), math.log(P[h - 1] / q15[h]), tol=FIT)
            present(row, xp(pool, "gap_d"), math.log(P[h - 1] / q10[h]), tol=FIT)
            present(row, xp(pool, "gap_change"), math.log(q15[h] / q10[h]), tol=FIT)
        # every pool rates horse 1 above its Win share (0.30 against 0.22), horse 2 below
        assert got[XP.key(1)][xp(pool, "gap_d")] > 0.25, pool
        assert got[XP.key(2)][xp(pool, "gap_d")] < -0.08, pool


# ---------------------------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------------------------


def test_pool_totals_their_growth_and_cross_pool_ratios(built: Path) -> None:
    def log1p_at(pool: str, cp: str) -> float:
        return math.log1p(base_pools(BASE_G[cp])[pool])

    for decision, end in (("T-3", "t3"), ("T-10", "t10")):
        got = store(built, decision, 2019)
        g = BASE_G[end]
        for h in (1, 2, 3):
            row = got[BASE.key(h)]
            for pool in MONEY_POOLS:
                for cp in ("open", "eve", "morning", "t60", "t20", "t15", "t10"):
                    present(row, money(pool, cp), log1p_at(pool, cp))
                for a, b in PHASES[:4]:
                    present(row, growth(pool, a, b), log1p_at(pool, b) - log1p_at(pool, a))
            # the Win pool fell from 1.5M (t20) to 1.4M (t10): kept negative, not clipped
            assert row[growth("win", "t20", "t10")] < 0
            for pool in ("place", "quinella", "bracket"):
                present(row, money_ratio(pool), math.log(base_pools(g)[pool] / BASE_W[g]))
    t3 = store(built, "T-3", 2019)
    for h in (1, 2, 3):
        row = t3[BASE.key(h)]
        present(row, money("win", "t3"), math.log1p(BASE_W[14]))
        present(row, growth("win", "t10", "t5"), math.log1p(2.0e6) - math.log1p(1.4e6))
        present(row, growth("win", "t5", "d"), 0.0)  # one T-6 board


def test_new_money_share_is_relative_to_the_prior_share(built: Path) -> None:
    def q(g: int) -> dict[int, float]:
        return shares(base_win(g), frozenset({4}))

    def ratio(a: int, b: int, h: int) -> float:
        new = (q(b)[h] * BASE_W[b] - q(a)[h] * BASE_W[a]) / (BASE_W[b] - BASE_W[a])
        return new / q(a)[h]

    t3, t10 = store(built, "T-3", 2019), store(built, "T-10", 2019)
    for h in (1, 2, 3):
        present(t3[BASE.key(h)], new_money("t60", "t20"), ratio(3, 11, h))
        present(t10[BASE.key(h)], new_money("t60", "t20"), ratio(3, 11, h))
        present(t3[BASE.key(h)], new_money("t20", "d"), ratio(11, 14, h))
        # T-10: the pool fell between t20 and d; the same formula, the increment's sign kept
        present(t10[BASE.key(h)], new_money("t20", "d"), ratio(11, 13, h))
    # AVAIL: the Win pool stands still from t20 on, so no new money arrived
    for got in (t3, t10):
        for h in (1, 2, 3):
            missing(got[AVAIL.key(h)], new_money("t20", "d"), UNDEF)


# ---------------------------------------------------------------------------------------------
# The live builder and parity
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
@pytest.mark.parametrize("race", LOGGED, ids=lambda r: r.day.isoformat())
def test_the_live_builder_on_our_logs_agrees_with_history(
    built: Path, race: Race, decision: str
) -> None:
    report = parity(NAME, race.day, live_inputs(built, race), decision=decision)
    assert report.status == "parity", report


def test_the_live_rows_hold_the_logged_boards(built: Path) -> None:
    live = market.CONCEPT.live(live_inputs(built, LOG1), "T-3")
    rows = syn.by_key(live)
    assert set(rows) == set(LOG1.keys())
    for cp in ("morning", "t20", "t3"):
        board = LOG1.jv[cp]
        expected = ln_shares(board.win)
        for h in range(1, 9):
            present(rows[LOG1.key(h)], level("win", cp), expected[h])
    for h in range(1, 9):
        row = rows[LOG1.key(h)]
        present(row, age("win"), 30.0)  # the t3 capture, post - 3.5 min
        present(row, money("win", "t20"), math.log1p(LOG1.jv["t20"].pools["win"]))
        missing(row, level("win", "t2"), NY)  # fetched after T-3


def test_a_logged_board_that_differs_from_history_is_a_mismatch_naming_its_rows(
    built: Path,
) -> None:
    logs = logs_of(built, LOG1)
    stamp = pd.Timestamp(LOG1.jv["t20"].stamp)
    hit = (
        (logs["pool"] == "WIN")
        & (logs["combination"] == "1")
        & (pd.to_datetime(logs["snapshot_utc"], utc=True) == stamp)
    )
    assert int(hit.sum()) == 1
    logs.loc[hit, "odds"] = logs.loc[hit, "odds"] + 1.0
    inputs = {"card": card_of(built, LOG1), "logs": logs}
    report = parity(NAME, LOG1.day, inputs, decision="T-10")
    assert report.status == "mismatch"
    assert sorted(report.mismatches[level("win", "t20")]) == sorted(LOG1.keys())
    assert report.mismatches[level("win", "t30")] == []
    assert report.only_live == [] and report.only_history == []


def test_parity_refuses_a_holdout_day(built: Path) -> None:
    with pytest.raises(ValueError, match="holdout"):
        parity(NAME, HELD, live_inputs(built, LOG1), decision="T-3")


# ---------------------------------------------------------------------------------------------
# The private coverage report
# ---------------------------------------------------------------------------------------------


def test_the_coverage_report_counts_values_and_reasons_by_year(built: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports" / "market-coverage-T-10.json"
    market.coverage_report("T-10", path=out, years=[2019, 2020, 2021])
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["concept"] == NAME and written["decision"] == "T-10"
    years = written["years"]
    assert {y: years[y]["rows"] for y in years} == {"2019": 9, "2020": 4, "2021": 12}

    def cell(year: str, name: str) -> tuple[int, dict[str, int]]:
        found = years[year]["features"][name]
        return found["present"], {k: v for k, v in found["missing"].items() if v}

    assert cell("2019", level("win", "t1")) == (0, {NY: 9})
    assert cell("2021", level("win", "t1")) == (0, {NY: 12})
    assert cell("2020", xp("wide", "gap_d")) == (0, {NEW: 2, NY: 2})
    assert cell("2021", xp("wide", "gap_d")) == (9, {NY: 3})
    count, why = cell("2019", xp("wide", "gap_d"))  # the scratched runner's reason is free
    assert count == 0 and sum(why.values()) == 9 and why.get(NEW, 0) >= 8
    count, why = cell("2019", level("win", "t20"))
    assert count == 6 and sum(why.values()) == 3 and why.get(NY, 0) >= 2


def test_a_coverage_report_inside_the_repository_is_refused(built: Path) -> None:
    inside = REPO / "docs" / "market-coverage-1212-must-not-exist.json"
    assert (REPO / "pyproject.toml").is_file() and not inside.exists()
    with pytest.raises(LicensedOutputInRepo):
        market.coverage_report("T-10", path=inside, years=[2019])
    assert not inside.exists()
