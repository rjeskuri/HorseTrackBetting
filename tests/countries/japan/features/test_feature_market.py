"""Ticket #1212: the market concept on the odds checkpoint grid, to docs/feature-spec.md 2.1 as
amended 2026-12-06 (one official-board stream, as our logger sees it), at T-3 and T-10.

Contract pinned here (the coder follows it):

- `features.market` declares `NAME = "market"` and `CONCEPT` (registered in
  `registry.default_registry()`, built by `store.build_concept("market", decision, year)`);
  `history(year, decision, spine)` and `live(inputs, decision)` run one function;
  `coverage_report(decision, *, path, years)` and `emulation_report(days, *, path)` write private
  JSON reports through `core.eval.reports.write_report` (refused inside the repository).
- **One odds stream.** The JRA-VAN grid blocks (`board_<cp>` for cp of `checkpoints.CHECKPOINTS`
  and `pairs/pairs_board`, both #1258's rule 2), Team-Nave (`tn_late_t<k>`, rule 3, and the store
  table `teamnave_odds/<KIND>/<YYYY>` for TAN, FUKU, WIDE, UMATAN and SANFUKU; from 2020-09-26;
  its exotic kinds hold boards from the day before, not only the T-15 .. T-1 minute boards)
  and our logs (`processed/jra/odds_timeseries/<day>.parquet`) carry one official board stream,
  keyed by (race, pool, combination, official stamp). No feature names a carrier (no
  `tn_source_*`). A carried board is out at its stamp + the logger lag model's lag of its pool
  (`board.snapshot.load_board_lag(pool=P)`, `reports/logger-board-lag.json`); a logged page at
  its first fetch. Team-Nave's own lag file and #791's JRA-VAN lag file do not exist here.
- **Selection.** At any instant t a pool's board is its latest priced board out by t, taken
  whole (a combination it lacks has no price, never one from an older stamp); each pool keeps its
  own stamp and age. A grid point holds the boards out by its own fixed time: post - k min at
  t<k>, 00:00 JST of the race date at eve, 09:00 JST at morning; open is each pool's first board
  (its time its stamp). d is post - 3 or post - 10 min; the points up to d are those whose time
  is at or before d, "d" naming the last of them (t3, t10). A later point, and every feature that
  needs one, is `not_yet_available`; a point before any board is `not_yet_available`.
- **Carrier merge.** One stamp carried by two carriers is one board when they agree (the same
  combinations priced, prices equal at float32 precision: board_<cp> stores float32). A stamp the
  carriers price differently is quarantined: it is never selected and the latest older board
  stands in (as a page without a price is passed over). No carrier is ever preferred.
- **Logged races.** A race whose log rows carry fetch times is built from its logs alone (every
  pool), in history exactly as live; a race without log rows, or whose log rows have no fetch
  time, from the JRA-VAN and Team-Nave carriers. A holdout day is never built, its log never
  opened.
- **A logged race as of d.** At decision d (post - k) a logged race's captures are merged and
  quarantined on its rows fetched by d only (`fetched_utc`, else `snapshot_utc`), in history and
  live alike, whatever rows the builder is handed: a capture fetched after d changes nothing at d
  (it neither quarantines a page clock already out by d nor adds a combination to its board).
  Within the captures fetched by d, a combination one page clock shows in two states (two prices,
  or priced against unpriced or scratched) quarantines that board, as in #1257: it is never
  selected and the latest older board stands in.
- **Levels** `<p>_ln_share_<cp>` (p `win` on WIN odds, `place` on PLACE's low end) = ln q, q =
  (1/O) / sum(1/O) over the race's runners priced on the pool's board; a runner the board does not
  price is `not_published`. `<p>_rank_<cp>` = 1 + the number of runners with a larger share
  (ties share the smaller rank).
- **Moves** `<p>_move_<a>_<b>` (consecutive grid points) and `<p>_phase_<a>_<b>` (PHASES) =
  level(b) - level(a); `<p>_late_share` = (level(d) - level(t20)) / (level(d) - level(open)),
  `structurally_undefined` for a zero denominator.
- **Velocity** over W in WINDOWS: the window [s, d], s = max(d - W, T-15) (the late tier stays
  inside T-15). The boards used are the pool's distinct updates (#1291: a board repeating the
  prices of the pool's board before it by stamp is a carried board, not an update, and is not
  used) among the boards that are its as-of board at some instant of [s, d]: the board out by s,
  then every board coming out until d (each window point takes the board available by its own
  time); a pool whose first board comes out inside the window counts from that board.
  `<p>_velocity_<W>m` = (level on the newest - level on the oldest) / the minutes between their
  stamps, `<p>_elapsed_<W>m` those minutes,
  `<p>_accel_<W>m` = 2 (v2 - v1) / (s3 - s1) on the newest three (stamps s1 < s2 < s3 in minutes,
  v1, v2 the two slopes), `<p>_updates_<W>m` the number of boards used; fewer than two boards
  (three for accel): `structurally_undefined`. `<p>_board_age_s` = d - the stamp of the pool's
  board at d.
- **The late tier's era (#1291).** Before Team-Nave's first day (2020-09-26, race date; no late
  carrier) the late moves `<p>_move_<a>_<b>` for a in t5 .. t2, `<p>_phase_t5_d`, velocity,
  acceleration, updates and elapsed are `source_not_yet_existing` (also where no board exists at
  all): JRA-VAN's last pre-close board carried through t5 .. t1 is not observed inactivity.
  Levels, ranks, the earlier moves, the late share, `<p>_board_age_s` and `<p>_update_gap_s` stay
  defined. test_feature_market_late.py pins the rest of #1291.
- **Cross-pool**, pools XP_POOLS (place_lo, place_hi: the Place board's two ends): the Harville
  maximum likelihood strengths of each pool's normalised implied probabilities (Place: 3 places
  for 8+ priced runners, 2 for 5 to 7, `structurally_undefined` for 4 or fewer; Bracket
  Quinella, sold only for 9 or more runners: `structurally_undefined` for a race of 8 or fewer).
  `xp_<pool>_ln_implied_d` = ln strength on the board at d; `xp_<pool>_gap_<t15|d>` =
  ln(implied / Win share) on the pool's board and the Win board out by that point (the
  availability-first selection above); `xp_<pool>_gap_change` = gap_d - gap_t15. Every pool
  alike: Wide, Exacta and Trio carry `gap_t15` and `gap_change` like Place, Quinella and Bracket
  (Team-Nave's table holds their boards from the day before, so one is out by T-15 on carried
  races from 2020-09-26). No board of the pool out by t15 (as a board stamped T-15, out only after
  it): `gap_t15` and `gap_change` are `not_yet_available`.
  **Gap velocity**, every pool, on the velocity's board rule: the boards used are the pool's
  distinct boards that are its as-of board at some instant of [s, d], s = max(d - W, T-15); a
  board's instant is s for the board out by s, else its out time; its gap pairs it with the Win
  board as-of at that same instant. `xp_<pool>_gap_velocity_<W>m` = (gap on the newest board -
  gap on the oldest) / the minutes between those two pool boards' stamps,
  `xp_<pool>_gap_elapsed_<W>m` those minutes; fewer than two boards: `structurally_undefined`
  (no board out by d at all: `not_yet_available`). Every Wide, Exacta and Trio feature before
  2020-09-26 (race date): `source_not_yet_existing`; from then on without a board out by its
  point (t15 for `gap_t15`): `not_yet_available`.
- **No money.** No `money_*` or `*new_money*` feature, and nothing reads a pool total: the
  synthetic grid blocks have no `_pool_yen` column and pairs_board no `pool_yen`.
- **Parity 1 (exact replay):** on a logged day `features.parity.parity` answers "parity" at T-3
  and T-10 (every feature's value and reason: stamps through the ages, prices through the levels),
  the live builder handed, per race, only the log rows fetched by that race's d = post - k (a row
  without a fetch time never reaches it), history built from its normal inputs (the whole day).
- **Parity 2 (emulation):** `emulation_report(days, *, path)` counts, per pool (WIN and PLACE at
  least) and decision, each race of the days by the carriers' board at d (as history builds an
  unlogged race) against the logs' board at d: "same" (one stamp, equal prices), "conflict" (one
  stamp, prices or membership differ), "older" / "newer" (the carriers' stamp against the logs'),
  "carrier_missing", "logged_missing". JSON {"concept", "days", "pools": {POOL: {decision:
  {category: count}}}}; a holdout day is a ValueError naming it.
- `coverage_report(decision, *, path, years)`: JSON {"concept", "decision", "years": {"<YYYY>":
  {"rows", "features": {name: {"present", "missing": {reason: rows}}}}}}.

Data: market_synth.py's world under tmp with HORSETRACK_DATA_DIR there; holdout days stood in.
Expected values are worked out from the race descriptions below by hand or from first principles
(the Harville model for the cross-pool cases), never by calling the code under test. A stamp
"T-m" is m minutes before the post.
"""

from __future__ import annotations

import json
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
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.frame.checkpoints import GRID, MINUTES

# isort: split
# (its own block: the module this ticket rewrites)
from horsetrack.countries.japan.features import market
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import market_synth as ms
from market_synth import Race, combo_page, runner_page

REPO = Path(__file__).resolve().parents[4]
# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
NAME = "market"
NY = Reason.NOT_YET_AVAILABLE.value
NEW = Reason.SOURCE_NOT_YET_EXISTING.value
UNDEF = Reason.STRUCTURALLY_UNDEFINED.value
NP = Reason.NOT_PUBLISHED.value
FIT = 1e-4  # the Harville fit recovers ln p to this (prices exact; JRA-VAN odds are float32)
MIXED = 1e-6  # values from a board both carriers carry (float32 and float64 of one price)

PHASES = (
    ("open", "morning"),
    ("morning", "t60"),
    ("t60", "t20"),
    ("t20", "t10"),
    ("t10", "t5"),
    ("t5", "d"),
)
CONSECUTIVE = tuple(zip(GRID[:-1], GRID[1:], strict=True))
WINDOWS = (5, 10)
SIDES = ("win", "place")
XP_POOLS = ("place_lo", "place_hi", "quinella", "bracket", "wide", "exacta", "trio")
JV_XP = ("place_lo", "place_hi", "quinella", "bracket")  # carried by JRA-VAN from 2003
TN_ONLY = ("wide", "exacta", "trio")  # carried by Team-Nave from 2020-09-26 (and our logs)
LATE_XP = ("gap_velocity_5m", "gap_velocity_10m", "gap_elapsed_5m", "gap_elapsed_10m")
XP_WHAT = ("ln_implied_d", "gap_t15", "gap_d", "gap_change", *LATE_XP)  # every pool alike
COARSE = GRID[3:13]  # t60 .. t15, every 5 minutes
LATE_FROM = ("t5", "t4", "t3", "t2")  # #1291: a move from one of these is in the late tier


def level(pool: str, cp: str) -> str:
    return f"{pool}_ln_share_{cp}"


def rank(pool: str, cp: str) -> str:
    return f"{pool}_rank_{cp}"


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


def elapsed(pool: str, w: int) -> str:
    return f"{pool}_elapsed_{w}m"


def age(pool: str) -> str:
    return f"{pool}_board_age_s"


def update_gap(pool: str) -> str:
    """#1290: d minus the stamp of the pool's last distinct update out by d."""
    return f"{pool}_update_gap_s"


def xp(pool: str, what: str) -> str:
    return f"xp_{pool}_{what}"


def gap_velocity(pool: str, w: int) -> str:
    return xp(pool, f"gap_velocity_{w}m")


def gap_elapsed(pool: str, w: int) -> str:
    return xp(pool, f"gap_elapsed_{w}m")


PINNED = (
    *(level(p, cp) for p in SIDES for cp in GRID),
    *(rank(p, cp) for p in SIDES for cp in GRID),
    *(move(p, a, b) for p in SIDES for a, b in CONSECUTIVE),
    *(phase(p, a, b) for p in SIDES for a, b in PHASES),
    *(late(p) for p in SIDES),
    *(f(p, w) for f in (velocity, accel, updates, elapsed) for p in SIDES for w in WINDOWS),
    *(age(p) for p in SIDES),
    *(update_gap(p) for p in SIDES),
    *(xp(pool, what) for pool in XP_POOLS for what in XP_WHAT),
)


# ---------------------------------------------------------------------------------------------
# The races
# ---------------------------------------------------------------------------------------------


def m_of(race: Race, stamp) -> int:
    """A stamp's whole minutes before the post."""
    return round((race.post_utc - stamp).total_seconds() / 60)


# BASE (2019, before Team-Nave): four runners, horse 4 scratched; JRA-VAN alone and coarse, as
# before 2023: open 17:30 and eve 21:00 JST the day before, morning 08:40, two minutes before each
# of t60 .. t15 (T-62 .. T-17), then T-11 and T-6 only. Pages g 0..14 in stamp order, Win and
# Place at every stamp. Win (lag 20 s) holds g13 (T-11) from t10 and g14 (T-6) from t5; Place
# (lag 80 s) is out 80 s after its stamp, so t10 still holds g12 (T-17) and t5 g13 (T-11).
BASE = Race("jra:2019-06-01:TOK:01", "10:05", 4, 1)
BASE_STAMPS = (
    BASE.jst(-1, 17, 30),
    BASE.jst(-1, 21, 0),
    BASE.jst(0, 8, 40),
    *(BASE.t(MINUTES[cp] + 2) for cp in COARSE),
    BASE.t(11),
    BASE.t(6),
)
BASE_WIN_G = {
    "open": 0,
    "eve": 1,
    "morning": 2,
    **{cp: 3 + i for i, cp in enumerate(COARSE)},
    "t10": 13,
    **dict.fromkeys(("t5", "t4", "t3", "t2", "t1"), 14),
}
BASE_PLACE_G = BASE_WIN_G | {"t10": 12, "t5": 13}


def base_win(g: int) -> tuple[float, ...]:
    return (2.0 + 0.25 * g, 5.0 - 0.25 * g, 4.0 + 0.5 * (g % 3), 9.0)


def base_place(g: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (1.25 + 0.125 * g, 2.0 - 0.0625 * g, 1.5 + 0.25 * (g % 2), 3.0)
    return lo, tuple(x + 0.5 for x in lo)


BASE.jv = [
    *(runner_page("WIN", s, base_win(g), scratched=(4,)) for g, s in enumerate(BASE_STAMPS)),
    *(runner_page("PLACE", s, *base_place(g), scratched=(4,)) for g, s in enumerate(BASE_STAMPS)),
]

# NONE (2019): no board at all.
NONE = Race("jra:2019-06-01:TOK:03", "11:15", 2, 3)

# PLACE6 (2019): six runners, Win and Place at T-17 only, priced exactly from Harville strengths
# P6 (Place pays two places for 5 to 7 runners).
PLACE6 = Race("jra:2019-06-01:TOK:04", "11:50", 6, 4)
P6 = (0.35, 0.25, 0.15, 0.12, 0.08, 0.05)
PLACE2 = ms.top_k(P6, 2)
PLACE6.jv = [
    runner_page("WIN", PLACE6.t(17), [0.8 / x for x in P6]),
    runner_page("PLACE", PLACE6.t(17), [0.8 / x for x in PLACE2], [1.6 / x for x in PLACE2]),
]


def short_win(g: int) -> tuple[float, ...]:
    return (2.0 + 0.25 * g, 3.5 - 0.25 * g)


def short_pages(race: Race) -> list:
    """Win and Place at T-22, T-17 and T-11 (g 0, 1, 2)."""
    out = []
    for g, m in enumerate((22, 17, 11)):
        out.append(runner_page("WIN", race.t(m), short_win(g)))
        out.append(runner_page("PLACE", race.t(m), (1.5, 1.75 + 0.125 * g), (2.0, 2.5)))
    return out


# PRE: the Sunday before Team-Nave's first day; FIRST: that first day, no Team-Nave board.
PRE = Race("jra:2020-09-20:NAK:01", "10:10", 2, 5)
FIRST = Race("jra:2020-09-26:NAK:01", "10:10", 2, 6)
PRE.jv, FIRST.jv = short_pages(PRE), short_pages(FIRST)


# TN (2021): three runners. JRA-VAN coarse (T-22, T-17, T-11, T-6); Team-Nave every minute T-15 to
# T-1. Both carry T-11 and T-6 and agree (prices in tenths: float32 in board_<cp>, float64 in
# Team-Nave). Prices are a function of the stamp's minute m.
def tn_win(m: int) -> tuple[float, ...]:
    return (round(2.0 + 0.1 * m, 1), round(3.0 + 0.1 * (m * m % 7), 1), round(6.0 - 0.1 * m, 1))


def tn_place(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (
        round(1.2 + 0.1 * (m % 4), 1),
        round(1.5 + 0.1 * (m * 3 % 5), 1),
        round(2.0 + 0.1 * (m % 3), 1),
    )
    return lo, tuple(round(x + 0.5, 1) for x in lo)


def minute_race(race: Race, *, jv_win_6: tuple[float, ...] | None = None) -> Race:
    for m in (22, 17, 11, 6):
        win = jv_win_6 if (m == 6 and jv_win_6 is not None) else tn_win(m)
        race.jv.append(runner_page("WIN", race.t(m), win))
        race.jv.append(runner_page("PLACE", race.t(m), *tn_place(m)))
    for m in range(15, 0, -1):
        race.tn.append(runner_page("WIN", race.t(m), tn_win(m)))
        race.tn.append(runner_page("PLACE", race.t(m), *tn_place(m)))
    return race


TN = minute_race(Race("jra:2021-05-01:TOK:05", "12:00", 3, 7))

# CONFLICT (2021): as TN, but at T-6 the carriers price horse 1's Win differently (JRA-VAN 3.1,
# Team-Nave 2.6); their Place boards at T-6 agree.
CONFLICT_WIN_6 = (round(tn_win(6)[0] + 0.5, 1), *tn_win(6)[1:])
CONFLICT = minute_race(Race("jra:2021-05-01:TOK:06", "12:30", 3, 8), jv_win_6=CONFLICT_WIN_6)

# XP (2021): nine runners, brackets 1..7 one horse each and bracket 8 horses 8 and 9; every pool
# priced exactly from Harville strengths (any takeout). JRA-VAN: Win from P at T-17, from Q at
# T-11 and from R at T-6 (out T-5:40, after every pool's last board), Place from P at T-17 and
# T-11 (two boards at equal prices); Quinella and Bracket from P at T-17 and T-11 and from P2 at
# T-10 (out T-9:30, after T-10). Team-Nave: Wide, Exacta and Trio from P at T-15 and T-11 and
# from P2 at T-10 (out T-9:20); no Team-Nave Win or Place. Out times (stamp + the pool's lag):
# Win T-16:40, T-10:40, T-5:40; Place T-15:40, T-9:40; Quinella and Bracket T-16:30, T-10:30,
# T-9:30; Wide, Exacta and Trio T-14:20, T-10:20, T-9:20.
XP = Race("jra:2021-05-01:TOK:07", "13:00", 9, 9, brackets=(1, 2, 3, 4, 5, 6, 7, 8, 8))
P = (0.30, 0.18, 0.14, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03)
Q = (0.22, 0.20, 0.15, 0.11, 0.09, 0.08, 0.07, 0.05, 0.03)
P2 = (0.26, 0.20, 0.15, 0.10, 0.08, 0.07, 0.06, 0.05, 0.03)
R = (0.19, 0.21, 0.16, 0.12, 0.10, 0.07, 0.06, 0.05, 0.04)  # horses 1 to 7 all differ from Q
PLACE3 = ms.top_k(P, 3)


def priced(probabilities: dict, scale: float) -> dict:
    return {legs: scale / x for legs, x in probabilities.items()}


def xp_pools(p: Sequence[float], stamp, *, team_nave: bool) -> list:
    if team_nave:
        return [
            combo_page("QUINELLA_PLACE", stamp, priced(ms.wide(p), 0.75), priced(ms.wide(p), 1.5)),
            combo_page("FORECAST", stamp, priced(ms.exacta(p), 0.75)),
            combo_page("TRIO", stamp, priced(ms.trio(p), 0.75)),
        ]
    brackets = XP.brackets or ()
    return [
        combo_page("QUINELLA", stamp, priced(ms.quinella(p), 0.75)),
        combo_page("BRACKET_QUINELLA", stamp, priced(ms.bracket_quinella(p, brackets), 0.75)),
    ]


XP.jv = [
    runner_page("WIN", XP.t(17), [0.8 / x for x in P]),
    runner_page("WIN", XP.t(11), [0.8 / x for x in Q]),
    runner_page("WIN", XP.t(6), [0.8 / x for x in R]),
    *(
        runner_page("PLACE", XP.t(m), [0.8 / x for x in PLACE3], [1.6 / x for x in PLACE3])
        for m in (17, 11)
    ),
    *xp_pools(P, XP.t(17), team_nave=False),
    *xp_pools(P, XP.t(11), team_nave=False),
    *xp_pools(P2, XP.t(10), team_nave=False),
]
XP.tn = [
    *xp_pools(P, XP.t(15), team_nave=True),
    *xp_pools(P, XP.t(11), team_nave=True),
    *xp_pools(P2, XP.t(10), team_nave=True),
]


def tn_page(pool: str, p: Sequence[float], stamp) -> object:
    """One Team-Nave exotic board priced exactly from Harville strengths p."""
    if pool == "wide":
        return combo_page(
            "QUINELLA_PLACE", stamp, priced(ms.wide(p), 0.75), priced(ms.wide(p), 1.5)
        )
    if pool == "exacta":
        return combo_page("FORECAST", stamp, priced(ms.exacta(p), 0.75))
    return combo_page("TRIO", stamp, priced(ms.trio(p), 0.75))


# EVE (2026, a day nobody logged: carried only): eight runners. JRA-VAN Win from P8 at T-17, from
# Q8 at T-11 and from R8 at T-6 (out T-16:40, T-10:40, T-5:40). Team-Nave's table holds the exotic
# pools' boards from the day before: Wide, Exacta and Trio from A8 at 21:00 JST the day before;
# Exacta and Trio also from B8 at T-20 (out T-19:20); Wide and Trio from C8 at T-15 (out T-14:20,
# after T-15); every pool from P8 at T-11 (out T-10:20) and from D8 at T-5 (out T-4:20). Out by
# T-15 (EVE_T15): Wide's board from the day before, Exacta's and Trio's T-20 board.
EVE = Race("jra:2026-12-19:NAK:05", "12:00", 8, 18)
P8 = (0.28, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.04)
Q8 = (0.24, 0.21, 0.16, 0.12, 0.10, 0.07, 0.06, 0.04)
R8 = (0.21, 0.23, 0.17, 0.12, 0.10, 0.08, 0.05, 0.04)
A8 = (0.20, 0.24, 0.16, 0.12, 0.10, 0.08, 0.06, 0.04)
B8 = (0.25, 0.22, 0.14, 0.13, 0.09, 0.08, 0.05, 0.04)
C8 = (0.32, 0.18, 0.15, 0.11, 0.08, 0.07, 0.05, 0.04)
D8 = (0.30, 0.19, 0.16, 0.11, 0.09, 0.06, 0.05, 0.04)
EVE_TN = {
    "wide": ((EVE.jst(-1, 21, 0), A8), (EVE.t(15), C8), (EVE.t(11), P8), (EVE.t(5), D8)),
    "exacta": ((EVE.jst(-1, 21, 0), A8), (EVE.t(20), B8), (EVE.t(11), P8), (EVE.t(5), D8)),
    "trio": (
        (EVE.jst(-1, 21, 0), A8),
        (EVE.t(20), B8),
        (EVE.t(15), C8),
        (EVE.t(11), P8),
        (EVE.t(5), D8),
    ),
}
EVE_T15 = {"wide": A8, "exacta": B8, "trio": B8}
EVE.jv = [
    runner_page("WIN", EVE.t(m), [0.8 / x for x in s]) for m, s in ((17, P8), (11, Q8), (6, R8))
]
EVE.tn = [tn_page(pool, p, stamp) for pool, boards in EVE_TN.items() for stamp, p in boards]


# The logged days (2026): eight runners. A logged schedule: eve 18:00 JST the day before (also the
# first board, open), morning 08:30, two minutes before each of t60 .. t20 (T-62 .. T-22), then
# every minute T-17 to T-1; Win and Place at each stamp, a function of its minute m and the race's
# shift. Our logger fetches each page 45 s after its stamp unless a race says otherwise; the
# carriers carry the same official boards (JRA-VAN coarse, Team-Nave every minute T-15 to T-1).
# Their combination pools are priced from P8 (above).
FETCH = timedelta(seconds=45)


def lg_win(m: int, shift: int) -> tuple[float, ...]:
    return tuple(round(2.0 + 0.5 * h + 0.1 * ((m + h + shift) % 5), 1) for h in range(1, 9))


def lg_place(m: int, shift: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = tuple(round(1.1 + 0.2 * h + 0.1 * ((m + 2 * h + shift) % 3), 1) for h in range(1, 9))
    return lo, tuple(round(x + 1.0, 1) for x in lo)


def schedule(race: Race) -> list:
    return [
        race.jst(-1, 18, 0),
        race.jst(0, 8, 30),
        *(race.t(MINUTES[cp] + 2) for cp in GRID[3:12]),
        *(race.t(m) for m in range(17, 0, -1)),
    ]


def log_pages(
    race: Race,
    shift: int,
    *,
    fetched: dict | None = None,
    absent: dict | None = None,
    pools: bool = False,
    with_fetch: bool = True,
) -> list:
    """The logged Win and Place pages of the schedule (`fetched`: stamp -> a Win page's first
    fetch other than stamp + 45 s; `absent`: stamp -> horses missing from that Win page) and,
    with `pools`, Quinella, Wide, Exacta and Trio from P8 at T-17, T-11 and T-5."""
    fetched, absent = fetched or {}, absent or {}
    out = []
    for s in schedule(race):
        m = m_of(race, s)
        at = (fetched.get(s, s + FETCH)) if with_fetch else None
        out.append(runner_page("WIN", s, lg_win(m, shift), absent=absent.get(s, ()), fetched=at))
        place_at = s + FETCH if with_fetch else None
        out.append(runner_page("PLACE", s, *lg_place(m, shift), fetched=place_at))
    if pools:
        for m in (17, 11, 5):
            s = race.t(m)
            out += [
                combo_page("QUINELLA", s, priced(ms.quinella(P8), 0.75), fetched=s + FETCH),
                combo_page(
                    "QUINELLA_PLACE",
                    s,
                    priced(ms.wide(P8), 0.75),
                    priced(ms.wide(P8), 1.5),
                    fetched=s + FETCH,
                ),
                combo_page("FORECAST", s, priced(ms.exacta(P8), 0.75), fetched=s + FETCH),
                combo_page("TRIO", s, priced(ms.trio(P8), 0.75), fetched=s + FETCH),
            ]
    return out


def carried(race: Race, shift: int, *, tn_missing_win: tuple[int, ...] = ()) -> Race:
    """The carriers of a logged race: JRA-VAN at the schedule's stamps to T-22 and at T-17, T-11
    and T-6; Team-Nave every minute T-15 to T-1 (leaving out the Win pages of `tn_missing_win`)."""
    for s in schedule(race):
        m = m_of(race, s)
        if m >= 22 or m in (17, 11, 6):
            race.jv.append(runner_page("WIN", s, lg_win(m, shift)))
            race.jv.append(runner_page("PLACE", s, *lg_place(m, shift)))
        if m <= 15:
            if m not in tn_missing_win:
                race.tn.append(runner_page("WIN", s, lg_win(m, shift)))
            race.tn.append(runner_page("PLACE", s, *lg_place(m, shift)))
    return race


DAY_A, DAY_B = date(2026, 11, 28), date(2026, 12, 5)  # logged development days
DAY_C = date(2026, 11, 21)  # a log without fetch times
DAY_D = date(2026, 12, 12)  # one race logged, one only carried
HELD = date(2026, 11, 15)  # stood in as the one holdout day

# LA1: the logger fetched the T-4 Win page late (stamp + 70 s, after T-3), and its T-11 Win page
# lacks horse 3; the carriers carry both pages whole. Its logs also price Quinella, Wide, Exacta
# and Trio from P8; no Bracket Quinella (eight runners: not sold).
LA1 = Race("jra:2026-11-28:KYO:01", "10:05", 8, 10)
LA1.log = log_pages(
    LA1,
    0,
    fetched={LA1.t(4): LA1.t(4) + timedelta(seconds=70)},
    absent={LA1.t(11): (3,)},
    pools=True,
)
carried(LA1, 0)
# LA2: logged normally; Team-Nave lacks the T-4 Win page.
LA2 = Race("jra:2026-11-28:TOK:02", "10:35", 8, 11)
LA2.log = log_pages(LA2, 2)
carried(LA2, 2, tn_missing_win=(4,))
# LA3: logged normally, no carrier.
LA3 = Race("jra:2026-11-28:KYO:03", "10:40", 8, 12)
LA3.log = log_pages(LA3, 3)
# LB1: logged normally with the combination pools; both carriers.
LB1 = Race("jra:2026-12-05:NAK:01", "10:10", 8, 13)
LB1.log = log_pages(LB1, 1, pools=True)
carried(LB1, 1)


def bumped(odds: Sequence[float], h: int) -> tuple[float, ...]:
    """`odds` with horse h's price 0.5 higher."""
    return tuple(round(o + 0.5, 1) if i == h else o for i, o in enumerate(odds, start=1))


# LB2: logged normally (shift 4, no carrier) but for three page clocks the logger fetched again
# later, after a decision time:
# - the Win page stamped T-4 (first fetched T-3:15) again at T-2:30, after T-3, with horse 1 at
#   another price;
# - the Win page stamped T-11 (first fetched T-10:15) again at T-9:30, after T-10 but before T-3,
#   with horse 2 at another price: at T-3 both differing captures are fetched by d;
# - the Place page stamped T-11, first fetched (T-10:15) without horse 5, again at T-2:00, after
#   both decision times, pricing horse 5 too (the other prices unchanged).
LB2 = Race("jra:2026-12-05:NAK:02", "10:40", 8, 19)
LB2_SHIFT = 4
LB2.log = [
    *(p for p in log_pages(LB2, LB2_SHIFT) if not (p.pool == "PLACE" and p.stamp == LB2.t(11))),
    runner_page(
        "PLACE", LB2.t(11), *lg_place(11, LB2_SHIFT), absent=(5,), fetched=LB2.t(11) + FETCH
    ),
    runner_page("WIN", LB2.t(4), bumped(lg_win(4, LB2_SHIFT), 1), fetched=LB2.t(2.5)),
    runner_page("WIN", LB2.t(11), bumped(lg_win(11, LB2_SHIFT), 2), fetched=LB2.t(9.5)),
    runner_page("PLACE", LB2.t(11), *lg_place(11, LB2_SHIFT), fetched=LB2.t(2)),
]
# LB3 (#1288): logged normally (shift 5, no carrier) but the logger missed the T-9 and T-5 Win
# pages, first fetched the Win page stamped T-10 at T-8:15 (out after T-10, before T-3), and
# fetched the Win page stamped T-6 twice: at T-5:15, and again at T-4:30 with horse 3 at another
# price. The later capture comes first in the log, so file order is not fetch order.
LB3 = Race("jra:2026-12-05:NAK:03", "11:10", 8, 20)
LB3_SHIFT = 5
LB3.log = [
    runner_page("WIN", LB3.t(6), bumped(lg_win(6, LB3_SHIFT), 3), fetched=LB3.t(4.5)),
    *(
        p
        for p in log_pages(LB3, LB3_SHIFT, fetched={LB3.t(10): LB3.t(8.25)})
        if not (p.pool == "WIN" and p.stamp in (LB3.t(9), LB3.t(5)))
    ),
]
# LC: a log without fetch times (other prices than the carriers'), JRA-VAN at T-22, T-17, T-11.
LC = Race("jra:2026-11-21:KYO:01", "10:05", 8, 14)
LC.log = [p for p in log_pages(LC, 2, with_fetch=False) if m_of(LC, p.stamp) in (22, 17, 11)]
LC.jv = [
    page
    for m in (22, 17, 11)
    for page in (
        runner_page("WIN", LC.t(m), lg_win(m, 0)),
        runner_page("PLACE", LC.t(m), *lg_place(m, 0)),
    )
]
# LD1 is logged and carried by nobody; LD2, the same day, is carried by JRA-VAN and not logged.
LD1 = Race("jra:2026-12-12:NAK:01", "10:10", 8, 15)
LD1.log = log_pages(LD1, 3)
LD2 = Race("jra:2026-12-12:NAK:02", "10:40", 8, 16)
LD2.jv = [
    page
    for m in (22, 17, 11)
    for page in (
        runner_page("WIN", LD2.t(m), lg_win(m, 4)),
        runner_page("PLACE", LD2.t(m), *lg_place(m, 4)),
    )
]
# HELDR: a race on the stood-in holdout day; its log file is unreadable.
HELDR = Race("jra:2026-11-15:TOK:01", "10:05", 2, 17)
HELDR.jv = short_pages(HELDR)

RACES = (
    *(BASE, NONE, PLACE6, PRE, FIRST, TN, CONFLICT, XP, EVE),
    *(LA1, LA2, LA3, LB1, LB2, LB3, LC, LD1, LD2, HELDR),
)
YEARS = (2019, 2020, 2021, 2026)


# ---------------------------------------------------------------------------------------------
# Expected values, by hand
# ---------------------------------------------------------------------------------------------


def f32(x: float) -> float:
    return float(np.float32(x))


def shares(
    odds: Sequence[float | None], gone: Sequence[int] = (), *, stored32: bool = False
) -> dict[int, float]:
    """q_h = (1/O_h) / sum (1/O_j) over the priced horses not in `gone`."""
    inv = {
        h: 1.0 / (f32(o) if stored32 else o)
        for h, o in enumerate(odds, start=1)
        if o is not None and h not in gone
    }
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def ln_shares(
    odds: Sequence[float | None], gone: Sequence[int] = (), *, stored32: bool = False
) -> dict[int, float]:
    return {h: math.log(v) for h, v in shares(odds, gone, stored32=stored32).items()}


def ranks(odds: Sequence[float | None], gone: Sequence[int] = ()) -> dict[int, int]:
    q = shares(odds, gone)
    return {h: 1 + sum(1 for v in q.values() if v > q[h] + 1e-12) for h in q}


def base_y(g: int) -> dict[int, float]:
    return ln_shares(base_win(g), (4,))


def base_yp(g: int) -> dict[int, float]:
    return ln_shares(base_place(g)[0], (4,))


def tn_y(m: int) -> dict[int, float]:
    return ln_shares(tn_win(m))


def tn_yp(m: int) -> dict[int, float]:
    return ln_shares(tn_place(m)[0])


def lg_y(m: int, shift: int, gone: Sequence[int] = ()) -> dict[int, float]:
    return ln_shares(lg_win(m, shift), gone)


def lg_yp(m: int, shift: int) -> dict[int, float]:
    return ln_shares(lg_place(m, shift)[0])


def second(y: dict[int, dict[int, float]], s1: int, s2: int, s3: int, h: int) -> float:
    """2 (v2 - v1) / (t3 - t1) on boards stamped T-s1, T-s2, T-s3 (s1 > s2 > s3: oldest first)."""
    v1 = (y[s2][h] - y[s1][h]) / (s1 - s2)
    v2 = (y[s3][h] - y[s2][h]) / (s2 - s3)
    return 2.0 * (v2 - v1) / (s1 - s3)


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
        ms.write_world(root, RACES, held={HELD})
        ms.write_logs(root, [r for r in RACES if r.day != HELD])
        ms.write_unreadable_log(root, HELD)
        for year in YEARS:
            for decision in DECISIONS:
                build_concept(NAME, decision, year)
        yield root


def store(data: Path, decision: str, year: int) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, NAME, decision, year))


def card_of(data: Path, day: date) -> pd.DataFrame:
    table = pq.read_table(syn.frame_path(data, "runners", "spine", f"{day.year}.parquet"))
    card = table.filter(pc.equal(table["race_date"], day)).to_pandas()
    by_id = {r.race_id: r for r in RACES}
    pairs = zip(card["race_id"], card["horse_no"], strict=True)
    return card.assign(bracket=[by_id[rid].bracket(int(h)) for rid, h in pairs])


def logs_of(data: Path, day: date) -> pd.DataFrame:
    return pq.read_table(ms.log_path(data, day)).to_pandas()


def live_inputs(data: Path, day: date) -> dict:
    """The live builder's inputs with the whole day's log (rows fetched after d included)."""
    return {"card": card_of(data, day), "logs": logs_of(data, day)}


DECISION_MIN = {"T-3": 3, "T-10": 10}


def seen_by(logs: pd.DataFrame, card: pd.DataFrame, decision: str) -> pd.DataFrame:
    """The log rows the logger had fetched by their race's decision time d = post - k (the card's
    post): what live holds at d. A row without a fetch time never reaches live."""
    post = card.drop_duplicates("race_id").set_index("race_id")["post_utc"]
    d = pd.to_datetime(logs["race_id"].map(post), utc=True) - timedelta(
        minutes=DECISION_MIN[decision]
    )
    fetched = pd.to_datetime(logs["fetched_utc"], utc=True)
    keep = (fetched.notna() & d.notna() & (fetched <= d)).to_numpy()
    return logs.loc[keep].reset_index(drop=True)


def replay_inputs(data: Path, day: date, decision: str) -> dict:
    """The live builder's inputs at `decision`: per race, only the log rows fetched by its d."""
    card = card_of(data, day)
    return {"card": card, "logs": seen_by(logs_of(data, day), card, decision)}


def built_column(row: dict, name: str) -> None:
    assert name in row and name + "__reason" in row, f"{name}: not built"


def present(row: dict, name: str, expected: float, *, tol: float = 1e-9) -> None:
    built_column(row, name)
    got, why = row[name], row[name + "__reason"]
    assert not syn.isnull(got), f"{name}: missing ({why}), expected {expected}"
    assert syn.isnull(why), f"{name}: present with a reason {why!r}"
    assert float(got) == pytest.approx(expected, abs=tol), name


def missing(row: dict, name: str, reason: str | None = None) -> None:
    built_column(row, name)
    got, why = row[name], row[name + "__reason"]
    assert syn.isnull(got), f"{name}: {got}, expected missing ({reason})"
    assert not syn.isnull(why), f"{name}: missing without a reason"
    if reason is not None:
        assert why == reason, f"{name}: reason {why!r}, expected {reason!r}"


def d_point(decision: str) -> str:
    return {"T-3": "t3", "T-10": "t10"}[decision]


# ---------------------------------------------------------------------------------------------
# The registry: the amended feature set
# ---------------------------------------------------------------------------------------------


def test_the_registry_declares_the_amended_market_features_and_no_money_or_source_flag() -> None:
    reg = default_registry()
    assert market.NAME == NAME and reg.concept(NAME) is market.CONCEPT
    assert callable(market.CONCEPT.history) and callable(market.CONCEPT.live)
    assert callable(market.coverage_report) and callable(market.emulation_report)
    declared = {f.name: f for f in market.CONCEPT.features}
    absent = [n for n in PINNED if n not in declared]
    assert not absent, absent
    gone = [
        n
        for n in declared
        if n.startswith(("money_", "tn_source_")) or "new_money" in n or n.endswith("_20m")
    ]
    assert not gone, gone  # no money feature (owner, 2026-12-06), no carrier flag, no 20-min window
    for f in declared.values():
        text = " ".join(f.inputs)
        for never in ("pool_yen", "investment", "teamnave-board-lag", "jravan-board-lag"):
            assert never not in text, (f.name, never)
    for name in PINNED:
        assert Reason.NOT_YET_AVAILABLE in declared[name].reasons, name
    for pool in TN_ONLY:
        for what in XP_WHAT:
            assert Reason.SOURCE_NOT_YET_EXISTING in declared[xp(pool, what)].reasons
    # every pool's gap at t15 and its change, Wide, Exacta and Trio alike (Team-Nave's table holds
    # their boards from the day before): no board out by the point, a runner its board or the Win
    # board leaves unpriced, a field the fit cannot rank; and Team-Nave's era for its pools
    each = {Reason.NOT_YET_AVAILABLE, Reason.NOT_PUBLISHED, Reason.STRUCTURALLY_UNDEFINED}
    for pool in XP_POOLS:
        reasons = each | ({Reason.SOURCE_NOT_YET_EXISTING} if pool in TN_ONLY else set())
        for what in ("gap_t15", "gap_change"):
            lacking = reasons - set(declared[xp(pool, what)].reasons)
            assert not lacking, (xp(pool, what), sorted(r.value for r in lacking))
    undefined = [late(p) for p in SIDES] + [xp(p, "ln_implied_d") for p in ("place_lo", "bracket")]
    undefined += [f(p, w) for f in (velocity, accel) for p in SIDES for w in WINDOWS]
    undefined += [f(p, w) for f in (gap_velocity, gap_elapsed) for p in XP_POOLS for w in WINDOWS]
    for name in undefined:
        assert Reason.STRUCTURALLY_UNDEFINED in declared[name].reasons, name
    assert Reason.NOT_PUBLISHED in declared[level("win", "t10")].reasons
    inputs = " ".join(declared[level("win", "t10")].inputs)
    assert "board_" in inputs and ("tn_late_" in inputs or "teamnave" in inputs)
    assert "jra/odds_timeseries" in inputs  # our logs carry the logged races
    assert any("pairs" in i for i in declared[xp("quinella", "gap_d")].inputs)
    assert any("teamnave" in i for i in declared[xp("trio", "gap_d")].inputs)


# ---------------------------------------------------------------------------------------------
# As-of levels, each pool its own board
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_levels_and_ranks_hold_each_pools_board_out_by_the_points_own_time(
    built: Path, decision: str
) -> None:
    got = store(built, decision, 2019)
    upto = GRID.index(d_point(decision))
    for cp in GRID[: upto + 1]:
        gw, gp = BASE_WIN_G[cp], BASE_PLACE_G[cp]
        win, place = base_y(gw), base_yp(gp)
        win_rank, place_rank = ranks(base_win(gw), (4,)), ranks(base_place(gp)[0], (4,))
        for h in (1, 2, 3):
            row = got[BASE.key(h)]
            present(row, level("win", cp), win[h])
            present(row, level("place", cp), place[h])
            present(row, rank("win", cp), win_rank[h])
            present(row, rank("place", cp), place_rank[h])
        total = sum(math.exp(got[BASE.key(h)][level("win", cp)]) for h in (1, 2, 3))
        assert total == pytest.approx(1.0, abs=1e-12), cp
        for name in (level("win", cp), level("place", cp), rank("win", cp)):
            missing(got[BASE.key(4)], name, NP)  # scratched: on the board, without a price
    # Place's T-11 page is out 80 s after its stamp, after T-10: Place keeps the T-17 page there
    # while Win moves on, so its level and age are its own
    for h in (1, 2, 3):
        row = got[BASE.key(h)]
        assert row[level("place", "t10")] == pytest.approx(row[level("place", "t15")], abs=1e-12)
    expected_age = {"T-3": (180.0, 180.0), "T-10": (60.0, 420.0)}[decision]
    for h in (1, 2, 3):
        present(got[BASE.key(h)], age("win"), expected_age[0])
        present(got[BASE.key(h)], age("place"), expected_age[1])


def test_grid_points_after_the_decision_time_are_not_yet_available(built: Path) -> None:
    t10, t3 = store(built, "T-10", 2019), store(built, "T-3", 2019)
    for h in (1, 2, 3):
        row10, row3 = t10[BASE.key(h)], t3[BASE.key(h)]
        present(row10, level("win", "t10"), base_y(13)[h])
        for cp in ("t5", "t4", "t3", "t2", "t1"):
            missing(row10, level("win", cp), NY)
            missing(row10, level("place", cp), NY)
            missing(row10, rank("win", cp), NY)
        for cp in ("t2", "t1"):
            missing(row3, level("win", cp), NY)
        missing(row10, move("win", "t10", "t5"), NY)
        missing(row10, phase("win", "t10", "t5"), NY)
        # #1291: 2019 has no late carrier, so the late moves are source_not_yet_existing
        missing(row10, phase("win", "t5", "d"), NEW)
        missing(row3, move("win", "t3", "t2"), NEW)


@pytest.mark.parametrize("decision", DECISIONS)
def test_a_race_without_any_board_is_not_yet_available(built: Path, decision: str) -> None:
    got = store(built, decision, 2019)
    names = (
        level("win", "t20"),
        level("place", "morning"),
        rank("win", "t15"),
        move("win", "t25", "t20"),
        phase("win", "t60", "t20"),
        late("win"),
        age("win"),
        xp("quinella", "gap_d"),
        xp("quinella", "ln_implied_d"),
        gap_velocity("quinella", 5),
        gap_elapsed("quinella", 10),
    )
    for key in NONE.keys():
        for name in names:
            missing(got[key], name, NY)
        for name in (velocity("win", 10), elapsed("win", 5), updates("place", 5)):
            missing(got[key], name, NEW)  # #1291: the late tier before Team-Nave
        for pool in TN_ONLY:
            for what in ("gap_t15", "gap_d", "gap_change"):
                missing(got[key], xp(pool, what), NEW)  # 2019: Team-Nave did not exist yet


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
                missing(y2021[TN.key(h)], name, NY)  # Team-Nave exists, no board of the race
            for key in PRE.keys():
                missing(y2020[key], name, NEW)  # 2020-09-20: before 2020-09-26
            for key in FIRST.keys():
                missing(y2020[key], name, NY)  # its first day: no board, not a missing source
    for race in (PRE, FIRST):
        expected = ln_shares(short_win(2))  # the T-11 page, out at T-10:40
        for h in (1, 2):
            present(y2020[race.key(h)], level("win", "t10"), expected[h])


# ---------------------------------------------------------------------------------------------
# Moves and the late share
# ---------------------------------------------------------------------------------------------


def test_consecutive_and_phase_moves_are_differences_of_as_of_levels(built: Path) -> None:
    t3, t10 = store(built, "T-3", 2019), store(built, "T-10", 2019)
    upto = GRID.index("t3")
    for h in (1, 2, 3):
        row3, row10 = t3[BASE.key(h)], t10[BASE.key(h)]
        for pool, g, y in (("win", BASE_WIN_G, base_y), ("place", BASE_PLACE_G, base_yp)):
            for a, b in CONSECUTIVE:
                if GRID.index(b) <= upto:
                    if a in LATE_FROM:  # #1291: no late carrier in 2019
                        missing(row3, move(pool, a, b), NEW)
                    else:
                        present(row3, move(pool, a, b), y(g[b])[h] - y(g[a])[h])
            for a, b in PHASES[:-1]:
                present(row3, phase(pool, a, b), y(g[b])[h] - y(g[a])[h])
            missing(row3, phase(pool, "t5", "d"), NEW)
            for a, b in PHASES[:4]:
                present(row10, phase(pool, a, b), y(g[b])[h] - y(g[a])[h])
        # one T-6 board held at t5 and t4 is a carried board, not observed inactivity (#1291)
        missing(row3, move("win", "t5", "t4"), NEW)
        present(row3, move("place", "t15", "t10"), 0.0)  # Place still on its T-17 page at t10
        assert abs(row3[move("win", "t15", "t10")]) > 1e-3


def test_the_late_share_is_the_part_of_the_total_move_after_t20(built: Path) -> None:
    for decision, gw, gp in (("T-3", 14, 14), ("T-10", 13, 12)):
        got = store(built, decision, 2019)
        for h in (1, 2, 3):
            row = got[BASE.key(h)]
            y, yp = base_y, base_yp
            expected = (y(gw)[h] - y(11)[h]) / (y(gw)[h] - y(0)[h])
            present(row, late("win"), expected)
            expected = (yp(gp)[h] - yp(11)[h]) / (yp(gp)[h] - yp(0)[h])
            present(row, late("place"), expected)


# ---------------------------------------------------------------------------------------------
# Velocity and acceleration: each window point at its own time, from Team-Nave's first day
# ---------------------------------------------------------------------------------------------


def test_the_late_windows_before_team_nave_are_source_not_yet_existing(built: Path) -> None:
    """#1291: before 2020-09-26 (race date) no carrier has late boards, so the windows are
    `source_not_yet_existing` at both decisions though JRA-VAN's coarse T-17, T-11, T-6 pages
    exist (BASE, 2019; PRE, 2020-09-20), never a velocity of the coarse pages; the board age stays
    defined. FIRST (2020-09-26, JRA-VAN's T-22, T-17 and T-11 pages alone) is on the carrier's
    first day: its windows are built from those boards. At T-3, 5 minutes [T-8, T-3] hold the T-11
    page alone; 10 minutes [T-13, T-3] the T-17 page (out by T-13), then T-11 (out T-10:40)."""
    t3 = store(built, "T-3", 2020)
    y = ln_shares(short_win(1)), ln_shares(short_win(2))  # T-17, T-11
    for h in (1, 2):
        row = t3[FIRST.key(h)]
        missing(row, velocity("win", 5), UNDEF)
        present(row, updates("win", 5), 1.0)
        present(row, velocity("win", 10), (y[1][h] - y[0][h]) / 6.0)
        present(row, elapsed("win", 10), 6.0)
        present(row, updates("win", 10), 2.0)
    for decision in DECISIONS:
        got = store(built, decision, 2019)
        for h in (1, 2, 3):
            row = got[BASE.key(h)]
            present(row, age("win"), {"T-3": 180.0, "T-10": 60.0}[decision])
            for f in (velocity, accel, updates, elapsed):
                for pool in SIDES:
                    for w in WINDOWS:
                        missing(row, f(pool, w), NEW)
    for h in (1, 2):
        for f in (velocity, updates, elapsed):
            for w in WINDOWS:
                missing(t3[PRE.key(h)], f("win", w), NEW)


def test_minute_boards_give_velocity_and_acceleration_at_both_decisions(built: Path) -> None:
    """TN (2021): Team-Nave every minute T-15 to T-1 beside JRA-VAN's coarse pages. Every board
    coming out inside the window is used, including the minutes no grid block registers
    (T-14 .. T-12), so the 5-minute acceleration exists at T-10 as at T-3."""
    t3, t10 = store(built, "T-3", 2021), store(built, "T-10", 2021)
    y = {m: tn_y(m) for m in range(1, 23)}
    p = {m: tn_yp(m) for m in range(1, 23)}
    for h in (1, 2, 3):
        row = t3[TN.key(h)]
        # Win (lag 20 s) at T-3: 5 minutes from the T-9 board (out by T-8) to T-4's: T-9 .. T-4
        present(row, velocity("win", 5), (y[4][h] - y[9][h]) / 5.0, tol=MIXED)
        present(row, elapsed("win", 5), 5.0)
        present(row, updates("win", 5), 6.0)
        present(row, accel("win", 5), second(y, 6, 5, 4, h), tol=MIXED)
        # 10 minutes: T-14 .. T-4
        present(row, velocity("win", 10), (y[4][h] - y[14][h]) / 10.0, tol=MIXED)
        present(row, elapsed("win", 10), 10.0)
        present(row, updates("win", 10), 11.0)
        present(row, accel("win", 10), second(y, 6, 5, 4, h), tol=MIXED)
        # Place (lag 80 s) at T-3: T-10 (out by T-8) .. T-5 (out T-3:40); T-15 .. T-5 for 10
        present(row, velocity("place", 5), (p[5][h] - p[10][h]) / 5.0, tol=MIXED)
        present(row, updates("place", 5), 6.0)
        present(row, accel("place", 5), second(p, 7, 6, 5, h), tol=MIXED)
        present(row, velocity("place", 10), (p[5][h] - p[15][h]) / 10.0, tol=MIXED)
        present(row, updates("place", 10), 11.0)
        row = t10[TN.key(h)]
        # Win at T-10, both windows [T-15, T-10]: JRA-VAN's T-17 (out by T-15), then Team-Nave's
        # T-15 .. T-12 and the T-11 board both carry (out T-10:40)
        for w in WINDOWS:
            present(row, velocity("win", w), (y[11][h] - y[17][h]) / 6.0, tol=MIXED)
            present(row, elapsed("win", w), 6.0)
            present(row, updates("win", w), 6.0)
            present(row, accel("win", w), second(y, 13, 12, 11, h), tol=MIXED)
            # Place at T-10: T-17, then T-15 .. T-12 (T-12 out T-10:40)
            present(row, velocity("place", w), (p[12][h] - p[17][h]) / 5.0, tol=MIXED)
            present(row, elapsed("place", w), 5.0)
            present(row, updates("place", w), 5.0)
            present(row, accel("place", w), second(p, 14, 13, 12, h), tol=MIXED)


def test_the_carriers_merge_into_one_stream_of_as_of_boards(built: Path) -> None:
    """TN: each grid point holds the latest board of either carrier out by its time; a stamp both
    carry (T-11, T-6) is one board though board_<cp> stores it as float32 and Team-Nave as
    float64."""
    t3, t10 = store(built, "T-3", 2021), store(built, "T-10", 2021)
    win_at = {"t20": 22, "t15": 17, "t10": 11, "t5": 6, "t4": 5, "t3": 4}
    place_at = {"t20": 22, "t15": 17, "t10": 12, "t5": 7, "t4": 6, "t3": 5}
    for h in (1, 2, 3):
        for got, upto in ((t3, "t3"), (t10, "t10")):
            row = got[TN.key(h)]
            for cp, m in win_at.items():
                if GRID.index(cp) <= GRID.index(upto):
                    present(row, level("win", cp), tn_y(m)[h], tol=MIXED)
                    present(row, level("place", cp), tn_yp(place_at[cp])[h], tol=MIXED)
            missing(row, level("win", "t25"), NY)  # no board of either carrier yet
            present(row, age("win"), 60.0)
            present(row, age("place"), 120.0)
        assert source_free(t3[TN.key(h)])


def source_free(row: dict) -> bool:
    return not any(k.startswith("tn_source") or k.startswith("money_") for k in row)


def test_a_stamp_the_carriers_disagree_on_is_quarantined_not_settled_by_a_carrier(
    built: Path,
) -> None:
    """CONFLICT: at T-6 JRA-VAN prices horse 1 at 3.1 and Team-Nave at 2.6. That Win board is
    never used: t5 holds the T-7 board (Team-Nave), neither carrier's T-6 prices; Place at T-6
    agrees and stands."""
    t3 = store(built, "T-3", 2021)
    y = {m: tn_y(m) for m in range(1, 23)}
    jv6, nave6 = ln_shares(CONFLICT_WIN_6), tn_y(6)
    for h in (1, 2, 3):
        row = t3[CONFLICT.key(h)]
        present(row, level("win", "t10"), y[11][h], tol=MIXED)  # T-11: the carriers agree
        present(row, level("win", "t5"), y[7][h], tol=MIXED)
        assert abs(row[level("win", "t5")] - jv6[h]) > 1e-3
        assert abs(row[level("win", "t5")] - nave6[h]) > 1e-3
        present(row, level("win", "t4"), y[5][h], tol=MIXED)
        present(row, level("place", "t4"), tn_yp(6)[h], tol=MIXED)
        present(row, level("place", "t5"), tn_yp(7)[h], tol=MIXED)
        # the 5-minute window loses the quarantined board: T-9, T-8, T-7, T-5, T-4
        present(row, updates("win", 5), 5.0)
        present(row, velocity("win", 5), (y[4][h] - y[9][h]) / 5.0, tol=MIXED)
        present(row, accel("win", 5), second(y, 7, 5, 4, h), tol=MIXED)
        present(row, updates("place", 5), 6.0)


# ---------------------------------------------------------------------------------------------
# Cross-pool
# ---------------------------------------------------------------------------------------------


def test_harville_priced_pools_recover_the_strengths_of_the_board_out_by_d(built: Path) -> None:
    """XP: at T-10 the Quinella, Bracket and Team-Nave boards stamped T-10 (from P2) are not out
    yet, so every pool holds P; at T-3 they are, and those pools hold P2."""
    t10, t3 = store(built, "T-10", 2021), store(built, "T-3", 2021)
    held = {
        "T-10": dict.fromkeys(XP_POOLS, P),
        "T-3": dict.fromkeys(XP_POOLS, P2) | {"place_lo": P, "place_hi": P},
    }
    for decision, got in (("T-10", t10), ("T-3", t3)):
        for pool, strengths in held[decision].items():
            horses = range(1, 8) if pool == "bracket" else range(1, 10)
            for h in horses:
                present(
                    got[XP.key(h)],
                    xp(pool, "ln_implied_d"),
                    math.log(strengths[h - 1]),
                    tol=FIT,
                )
        # horses 8 and 9 share bracket 8, which identifies their total
        pair = [got[XP.key(h)][xp("bracket", "ln_implied_d")] for h in (8, 9)]
        assert not any(syn.isnull(v) for v in pair)
        total = held[decision]["bracket"][7] + held[decision]["bracket"][8]
        assert math.exp(pair[0]) + math.exp(pair[1]) == pytest.approx(total, abs=FIT)


def win_shares() -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """XP's Win shares as stored (float32): from P (T-17), Q (T-11) and R (T-6)."""
    return tuple(shares([0.8 / x for x in s], stored32=True) for s in (P, Q, R))


def test_cross_pool_gaps_and_their_change_on_the_grid(built: Path) -> None:
    """XP: gap_<cp> pairs each pool's board out by cp with the Win board out by cp. Wide, Exacta
    and Trio's only board stamped by T-15 is the T-15 one, out only at T-14:20: none is out by
    t15, so their gap_t15 and gap_change are not yet available (never a later board's)."""
    t10, t3 = store(built, "T-10", 2021), store(built, "T-3", 2021)
    q_p, q_q, q_r = win_shares()
    for h in range(1, 8):
        start = math.log(P[h - 1] / q_p[h])  # every pool from P beside Win from P
        r10, r3 = t10[XP.key(h)], t3[XP.key(h)]
        for pool in JV_XP:
            end = P if pool in ("place_lo", "place_hi") else P2  # the pool's board at T-3
            present(r10, xp(pool, "gap_t15"), start, tol=FIT)
            present(r10, xp(pool, "gap_change"), math.log(q_p[h] / q_q[h]), tol=FIT)
            present(r3, xp(pool, "gap_t15"), start, tol=FIT)
            present(r3, xp(pool, "gap_change"), math.log(end[h - 1] / q_r[h]) - start, tol=FIT)
        for pool in XP_POOLS:
            end = P if pool in ("place_lo", "place_hi") else P2
            present(r10, xp(pool, "gap_d"), math.log(P[h - 1] / q_q[h]), tol=FIT)
            present(r3, xp(pool, "gap_d"), math.log(end[h - 1] / q_r[h]), tol=FIT)
        for pool in TN_ONLY:
            for row in (r10, r3):
                for what in ("gap_t15", "gap_change"):
                    missing(row, xp(pool, what), NY)
    # every pool rates horse 1 above its Win share at d (0.30 or 0.26 against 0.19 at T-3)
    for pool in XP_POOLS:
        assert t3[XP.key(1)][xp(pool, "gap_d")] > 0.15, pool


def test_wide_exacta_and_trio_gaps_at_t15_take_the_board_out_by_t15(built: Path) -> None:
    """EVE (Team-Nave's boards from the day before): t15 holds each pool's board out by T-15,
    availability first: Wide its board from the day before (its T-15 board is out only at
    T-14:20), Exacta and Trio their T-20 board (never the older one from the day before, nor
    Trio's T-15 board), each beside the Win board out by T-15 (P8, T-17). At T-10 every pool holds
    its T-11 board (P8) beside Win from Q8; at T-3 its T-5 board (D8) beside Win from R8.
    gap_change = gap_d - gap_t15."""
    t10, t3 = store(built, "T-10", 2026), store(built, "T-3", 2026)
    q15, q10, q3 = (shares([0.8 / x for x in s], stored32=True) for s in (P8, Q8, R8))
    at_d = {
        (decision, h): math.log(end[h - 1] / q[h])
        for decision, end, q in (("T-10", P8, q10), ("T-3", D8, q3))
        for h in range(1, 9)
    }
    for (decision, h), value in at_d.items():
        for pool in TN_ONLY:
            present(
                {"T-10": t10, "T-3": t3}[decision][EVE.key(h)], xp(pool, "gap_d"), value, tol=FIT
            )
    for (decision, h), value in at_d.items():
        row = {"T-10": t10, "T-3": t3}[decision][EVE.key(h)]
        for pool, held in EVE_T15.items():
            at15 = math.log(held[h - 1] / q15[h])
            present(row, xp(pool, "gap_t15"), at15, tol=FIT)
            present(row, xp(pool, "gap_change"), value - at15, tol=FIT)


def test_cross_pool_gap_velocity_runs_on_each_pools_own_boards_in_the_window(built: Path) -> None:
    """XP, the velocity's board rule per pool: the pool's boards that are its as-of board at some
    instant of [s, d], each paired with the Win board as-of at its instant (s for the board out by
    s, else its out time); (newest gap - oldest gap) / the minutes between the two pool boards'
    stamps, with those minutes alongside. Out times in XP's description."""
    t10, t3 = store(built, "T-10", 2021), store(built, "T-3", 2021)
    q_p, q_q, _ = win_shares()
    for h in range(1, 8):
        start = math.log(P[h - 1] / q_p[h])  # a board from P beside Win from P
        at_q = math.log(P[h - 1] / q_q[h])  # a board from P beside Win from Q
        at_q2 = math.log(P2[h - 1] / q_q[h])  # the P2 board beside Win from Q, not R (Win at d)
        r10, r3 = t10[XP.key(h)], t3[XP.key(h)]
        # T-10, both windows [T-15, T-10]
        for w in WINDOWS:
            for pool in ("place_lo", "place_hi"):  # T-17 alone: the T-11 board is out at T-9:40
                missing(r10, gap_velocity(pool, w), UNDEF)
                missing(r10, gap_elapsed(pool, w), UNDEF)
            for pool in ("quinella", "bracket"):  # T-17 at T-15 (Win P), T-11 at T-10:30 (Win Q)
                present(r10, gap_velocity(pool, w), (at_q - start) / 6.0, tol=FIT)
                present(r10, gap_elapsed(pool, w), 6.0)
            # Team-Nave's first board comes out inside the window and counts from there: T-15 at
            # T-14:20 (Win P), T-11 at T-10:20 (Win Q)
            for pool in TN_ONLY:
                present(r10, gap_velocity(pool, w), (at_q - start) / 4.0, tol=FIT)
                present(r10, gap_elapsed(pool, w), 4.0)
        # T-3, 5 minutes [T-8, T-3]: one board of every pool (Win's T-6 board alone moves no gap)
        for pool in XP_POOLS:
            missing(r3, gap_velocity(pool, 5), UNDEF)
            missing(r3, gap_elapsed(pool, 5), UNDEF)
        # T-3, 10 minutes [T-13, T-3]: every oldest board at T-13 beside Win from P
        for pool in ("place_lo", "place_hi"):  # T-17, then T-11 at T-9:40 (Win Q)
            present(r3, gap_velocity(pool, 10), (at_q - start) / 6.0, tol=FIT)
            present(r3, gap_elapsed(pool, 10), 6.0)
        for pool in ("quinella", "bracket"):  # T-17, T-11, then T-10 at T-9:30 (Win Q)
            present(r3, gap_velocity(pool, 10), (at_q2 - start) / 7.0, tol=FIT)
            present(r3, gap_elapsed(pool, 10), 7.0)
        for pool in TN_ONLY:  # T-15, T-11, then T-10 at T-9:20 (Win Q)
            present(r3, gap_velocity(pool, 10), (at_q2 - start) / 5.0, tol=FIT)
            present(r3, gap_elapsed(pool, 10), 5.0)


def test_place_ranks_two_places_for_five_to_seven_runners_and_none_for_four(built: Path) -> None:
    for decision in DECISIONS:
        got = store(built, decision, 2019)
        for pool in ("place_lo", "place_hi"):
            for h in range(1, 7):
                present(got[PLACE6.key(h)], xp(pool, "ln_implied_d"), math.log(P6[h - 1]), tol=FIT)
            for h in (1, 2, 3):  # BASE: three priced runners
                missing(got[BASE.key(h)], xp(pool, "ln_implied_d"), UNDEF)


@pytest.mark.parametrize("decision", DECISIONS)
def test_bracket_quinella_is_undefined_for_a_race_of_eight(built: Path, decision: str) -> None:
    got = store(built, decision, 2026)
    for race in (LA1, LB1):
        for key in race.keys():
            for what in ("ln_implied_d", "gap_d"):
                missing(got[key], xp("bracket", what), UNDEF)


# ---------------------------------------------------------------------------------------------
# Logged races: the logs with their fetch times are the race's only carrier
# ---------------------------------------------------------------------------------------------


def test_a_logged_race_is_built_from_its_logs_by_first_fetch_in_history(built: Path) -> None:
    """LA1: the T-4 Win page was fetched 70 s after its stamp (after T-3), so t3 holds T-5 although
    the carriers' T-4 board is out by T-3 under the lag; its T-11 Win page lacks horse 3, who has
    no price there (never his T-12 or a carrier's)."""
    t3, t10 = store(built, "T-3", 2026), store(built, "T-10", 2026)
    y = {m: lg_y(m, 0) for m in range(1, 23)}
    for h in range(1, 9):
        row = t3[LA1.key(h)]
        present(row, level("win", "t3"), y[5][h], tol=MIXED)
        present(row, level("place", "t3"), lg_yp(4, 0)[h], tol=MIXED)  # fetched T-3:15
        present(row, age("win"), 120.0)
        present(row, age("place"), 60.0)
        present(row, velocity("win", 5), (y[5][h] - y[9][h]) / 4.0, tol=MIXED)
        present(row, elapsed("win", 5), 4.0)
        present(row, accel("win", 5), second(y, 7, 6, 5, h), tol=MIXED)
        present(row, velocity("win", 10), (y[5][h] - y[14][h]) / 9.0, tol=MIXED)
        present(row, elapsed("win", 10), 9.0)
        if h != 3:
            present(row, updates("win", 5), 5.0)
            present(row, updates("win", 10), 10.0)
    partial = lg_y(11, 0, gone=(3,))  # the shares over the seven runners the page prices
    for got in (t3, t10):
        missing(got[LA1.key(3)], level("win", "t10"), NP)
        for h in (1, 2, 4, 5, 6, 7, 8):
            present(got[LA1.key(h)], level("win", "t10"), partial[h], tol=MIXED)
    for h in range(1, 9):
        present(t10[LA1.key(h)], age("win"), 60.0)


def test_a_logged_race_reads_every_pool_from_its_logs(built: Path) -> None:
    """LA1's and LB1's logs price Quinella, Wide, Exacta and Trio from P8 (no carrier does) at
    T-17, T-11 and T-5, each out at its fetch 45 s on. LB1's gaps, every pool alike: at t15 the
    T-17 board beside the T-16 Win page (fetched T-15:15); at T-10 the T-11 board beside the T-11
    Win page; at T-3 the T-5 board beside the T-4 Win page (fetched T-3:15)."""
    t3, t10 = store(built, "T-3", 2026), store(built, "T-10", 2026)
    logged_pools = ("quinella", "wide", "exacta", "trio")
    for race in (LA1, LB1):
        for pool in logged_pools:
            for h in range(1, 9):
                present(t3[race.key(h)], xp(pool, "ln_implied_d"), math.log(P8[h - 1]), tol=FIT)
    y = {m: lg_y(m, 1) for m in (16, 11, 4)}
    for pools in (("quinella",), TN_ONLY):  # Quinella's gaps first, then Wide, Exacta and Trio's
        for h in range(1, 9):
            at15 = math.log(P8[h - 1]) - y[16][h]
            for got, m in ((t10, 11), (t3, 4)):
                row = got[LB1.key(h)]
                for pool in pools:
                    present(row, xp(pool, "gap_d"), math.log(P8[h - 1]) - y[m][h], tol=FIT)
                    present(row, xp(pool, "gap_t15"), at15, tol=FIT)
                    present(row, xp(pool, "gap_change"), y[16][h] - y[m][h], tol=FIT)


def test_a_race_without_fetch_times_or_without_logs_is_built_from_the_carriers(
    built: Path,
) -> None:
    """LC's log has no fetch time (and other prices): JRA-VAN's boards stand. On DAY_D, LD1 is
    logged and carried by nobody, LD2 carried by JRA-VAN and not logged: each race its own."""
    t10 = store(built, "T-10", 2026)
    for race, expected in ((LC, lg_y(11, 0)), (LD1, lg_y(11, 3)), (LD2, lg_y(11, 4))):
        for h in range(1, 9):
            present(t10[race.key(h)], level("win", "t10"), expected[h], tol=MIXED)


# ---------------------------------------------------------------------------------------------
# A logged race as of d: the captures fetched by d, in history and live alike
# ---------------------------------------------------------------------------------------------

SIDES_AT_D = ("history", "live on the rows fetched by d", "live on the whole day's log")


def lb2_rows(data: Path, side: str, decision: str) -> dict[tuple[str, str], dict]:
    """LB2's day at `decision` as one side builds it: the history store, or the live builder on
    the rows the logger had fetched by d, or on the whole day's log (rows after d included)."""
    if side == "history":
        return store(data, decision, 2026)
    card, logs = card_of(data, DAY_B), logs_of(data, DAY_B)
    if side == SIDES_AT_D[1]:
        logs = seen_by(logs, card, decision)
    return syn.by_key(market.CONCEPT.live({"card": card, "logs": logs}, decision))


@pytest.mark.parametrize("side", SIDES_AT_D)
def test_a_capture_fetched_after_d_does_not_quarantine_a_page_out_by_d(
    built: Path, side: str
) -> None:
    """LB2. At T-3 the Win page stamped T-4 is out by d (fetched T-3:15); its re-fetch at another
    price comes after d, so t3 holds it, never the T-5 page that would stand in for a quarantined
    T-4. At T-10 the same for the T-11 Win page (re-fetched at T-9:30, after T-10)."""
    y = {m: lg_y(m, LB2_SHIFT) for m in range(1, 23)}
    t3, t10 = lb2_rows(built, side, "T-3"), lb2_rows(built, side, "T-10")
    for h in range(1, 9):
        row = t3[LB2.key(h)]
        present(row, level("win", "t3"), y[4][h], tol=MIXED)
        present(row, age("win"), 60.0)
        # 5 minutes [T-8, T-3]: T-9 (out by T-8) .. T-4, the T-4 page counted once
        present(row, velocity("win", 5), (y[4][h] - y[9][h]) / 5.0, tol=MIXED)
        present(row, elapsed("win", 5), 5.0)
        present(row, updates("win", 5), 6.0)
        present(row, accel("win", 5), second(y, 6, 5, 4, h), tol=MIXED)
        # 10 minutes [T-13, T-3]: T-14 .. T-4, eleven boards. The T-11 page counts although its
        # two captures (T-10:15, T-9:30) differ: #1288's owner answer (2026-12-08) dropped the
        # logged path's quarantine (a stamp takes its latest capture), so it is no longer left out.
        present(row, velocity("win", 10), (y[4][h] - y[14][h]) / 10.0, tol=MIXED)
        present(row, elapsed("win", 10), 10.0)
        present(row, updates("win", 10), 11.0)
        row = t10[LB2.key(h)]
        present(row, level("win", "t10"), y[11][h], tol=MIXED)
        present(row, age("win"), 60.0)
        # [T-15, T-10]: T-16 (out by T-15) .. T-11 (out T-10:15)
        for w in WINDOWS:
            present(row, velocity("win", w), (y[11][h] - y[16][h]) / 5.0, tol=MIXED)
            present(row, elapsed("win", w), 5.0)
            present(row, updates("win", w), 6.0)
            present(row, accel("win", w), second(y, 13, 12, 11, h), tol=MIXED)


@pytest.mark.parametrize("side", SIDES_AT_D)
def test_a_combination_seen_only_after_d_does_not_join_the_board_at_d(
    built: Path, side: str
) -> None:
    """LB2's Place page stamped T-11 (out T-10:15, t10's board at both decisions) lacks horse 5
    in every capture fetched by either d; the capture pricing him is fetched at T-2:00. So horse 5
    is not_published at t10, and the others' shares are over the seven runners priced."""
    place11 = ln_shares(lg_place(11, LB2_SHIFT)[0], (5,))
    for decision in DECISIONS:
        got = lb2_rows(built, side, decision)
        missing(got[LB2.key(5)], level("place", "t10"), NP)
        missing(got[LB2.key(5)], rank("place", "t10"), NP)
        for h in (1, 2, 3, 4, 6, 7, 8):
            present(got[LB2.key(h)], level("place", "t10"), place11[h], tol=MIXED)


@pytest.mark.parametrize("side", SIDES_AT_D)
def test_a_checkpoint_keeps_the_capture_fetched_by_its_own_time_at_every_decision(
    built: Path, side: str
) -> None:
    """LB2's Win page stamped T-11: captures at T-10:15, and at T-9:30 with horse 2 at another
    price. This replaces `test_two_differing_captures_both_fetched_by_d_still_quarantine_the_page`,
    which pinned the old rule (both captures fetched by d quarantine the page, t10 falls back to
    T-12). The owner's answer on #1288 (2026-12-08) changed the definition for logged rows: no
    quarantine; a checkpoint at t takes, per stamp, the latest capture fetched by min(t, d). So
    t10 holds the T-10:15 capture's T-11 prices at both decisions, never T-12's or the T-9:30
    capture's, and win_ln_share_t10 and win_phase_t20_t10 are the same at T-10 and T-3."""
    y22, y12, y11 = lg_y(22, LB2_SHIFT), lg_y(12, LB2_SHIFT), lg_y(11, LB2_SHIFT)
    later = ln_shares(bumped(lg_win(11, LB2_SHIFT), 2))
    assert any(abs(y12[h] - y11[h]) > 1e-3 for h in range(1, 9))
    assert any(abs(later[h] - y11[h]) > 1e-3 for h in range(1, 9))
    t3, t10 = lb2_rows(built, side, "T-3"), lb2_rows(built, side, "T-10")
    for h in range(1, 9):
        for got in (t10, t3):
            present(got[LB2.key(h)], level("win", "t10"), y11[h], tol=MIXED)
            present(got[LB2.key(h)], phase("win", "t20", "t10"), y11[h] - y22[h], tol=MIXED)
        for name in (level("win", "t10"), phase("win", "t20", "t10")):
            assert t3[LB2.key(h)][name] == t10[LB2.key(h)][name], name


@pytest.mark.parametrize("side", SIDES_AT_D)
def test_a_board_stamped_t10_first_fetched_at_t8_stays_out_of_t10_at_both_decisions(
    built: Path, side: str
) -> None:
    """#1288's named case, LB3: the Win page stamped T-10 is first fetched at T-8:15 (and the
    T-9 page is missing). It is not out by T-10, so t10 holds the T-11 page at the T-10 and the
    T-3 decision alike; at T-3 it is the board out by T-8 that opens the 5-minute window."""
    y = {m: lg_y(m, LB3_SHIFT) for m in range(1, 23)}
    t3, t10 = lb2_rows(built, side, "T-3"), lb2_rows(built, side, "T-10")
    for h in range(1, 9):
        for got in (t10, t3):
            present(got[LB3.key(h)], level("win", "t10"), y[11][h], tol=MIXED)
            present(got[LB3.key(h)], phase("win", "t20", "t10"), y[11][h] - y[22][h], tol=MIXED)
        row = t10[LB3.key(h)]
        # [T-15, T-10]: T-16 (out by T-15) .. T-11; the T-10 page is not out yet
        present(row, velocity("win", 5), (y[11][h] - y[16][h]) / 5.0, tol=MIXED)
        present(row, elapsed("win", 5), 5.0)
        row = t3[LB3.key(h)]
        present(row, level("win", "t3"), y[4][h], tol=MIXED)
        # [T-8, T-3]: the T-10 page (out T-8:15) .. T-4
        present(row, velocity("win", 5), (y[4][h] - y[10][h]) / 6.0, tol=MIXED)
        present(row, elapsed("win", 5), 6.0)


@pytest.mark.parametrize("side", SIDES_AT_D)
def test_differing_captures_of_one_stamp_give_each_checkpoint_the_latest_fetched_by_its_time(
    built: Path, side: str
) -> None:
    """LB3's Win page stamped T-6 (T-5 missing): captured at T-5:15, and at T-4:30 with horse 3 at
    another price, both fetched by T-3. Owner's rule (#1288, 2026-12-08): no quarantine on logged
    rows; per stamp the latest capture fetched by min(t, d). So at T-3, t5 holds the T-5:15
    prices and t4 (T-6 still the latest page out) the T-4:30 prices, whatever the file order;
    neither falls back to T-7, and the 5-minute window counts the page once: T-10, T-8, T-7,
    T-6, T-4."""
    y = {m: lg_y(m, LB3_SHIFT) for m in range(1, 23)}
    later = ln_shares(bumped(lg_win(6, LB3_SHIFT), 3))
    assert any(abs(later[h] - y[6][h]) > 1e-3 for h in range(1, 9))
    assert any(abs(y[7][h] - y[6][h]) > 1e-3 for h in range(1, 9))
    t3 = lb2_rows(built, side, "T-3")
    for h in range(1, 9):
        row = t3[LB3.key(h)]
        present(row, level("win", "t5"), y[6][h], tol=MIXED)
        present(row, level("win", "t4"), later[h], tol=MIXED)
        present(row, updates("win", 5), 5.0)


# ---------------------------------------------------------------------------------------------
# Parity 1: exact replay of the logged days
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
@pytest.mark.parametrize("day", (DAY_A, DAY_B), ids=lambda d: d.isoformat())
def test_the_live_builder_replays_a_logged_day_exactly(
    built: Path, day: date, decision: str
) -> None:
    """Live holds, per race, only the log rows fetched by its d; history the whole day. DAY_B's
    LB2 re-fetches page clocks after d, so a history that reads those rows cannot match."""
    inputs = replay_inputs(built, day, decision)
    assert 0 < len(inputs["logs"]) < len(logs_of(built, day))  # live gets rows, not the day's all
    report = parity(NAME, day, inputs, decision=decision)
    assert report.status == "parity", {
        "mismatches": {k: len(v) for k, v in report.mismatches.items() if v},
        "only_live": report.only_live,
        "only_history": report.only_history,
    }


def test_the_live_rows_hold_the_boards_the_logger_fetched(built: Path) -> None:
    rows = syn.by_key(market.CONCEPT.live(live_inputs(built, DAY_A), "T-3"))
    assert set(rows) == {k for r in (LA1, LA2, LA3) for k in r.keys()}
    y = {m: lg_y(m, 0) for m in range(1, 23)}
    for h in range(1, 9):
        row = rows[LA1.key(h)]
        present(row, level("win", "t3"), y[5][h], tol=MIXED)  # not the late-fetched T-4 page
        present(row, level("win", "t20"), y[22][h], tol=MIXED)
        present(row, age("win"), 120.0)
        missing(row, level("win", "t2"), NY)
        present(row, xp("trio", "ln_implied_d"), math.log(P8[h - 1]), tol=FIT)


def test_a_logged_board_that_differs_from_history_is_a_mismatch_naming_its_rows(
    built: Path,
) -> None:
    logs = logs_of(built, DAY_A)
    stamp = pd.Timestamp(LA2.t(22))
    hit = (
        (logs["race_id"] == LA2.race_id)
        & (logs["pool"] == "WIN")
        & (logs["combination"] == "1")
        & (pd.to_datetime(logs["source_update_utc"], utc=True) == stamp)
    )
    assert int(hit.sum()) == 1
    logs.loc[hit, "odds"] = logs.loc[hit, "odds"] + 1.0
    report = parity(NAME, DAY_A, {"card": card_of(built, DAY_A), "logs": logs}, decision="T-10")
    assert report.status == "mismatch"
    assert sorted(report.mismatches[level("win", "t20")]) == sorted(LA2.keys())
    assert report.mismatches[level("win", "t25")] == []
    assert report.only_live == [] and report.only_history == []


def test_a_holdout_day_is_never_built_compared_or_emulated(built: Path, tmp_path: Path) -> None:
    for decision in DECISIONS:
        assert not set(HELDR.keys()) & set(store(built, decision, 2026))
    with pytest.raises(ValueError, match="holdout"):
        parity(NAME, HELD, live_inputs(built, DAY_A), decision="T-3")
    with pytest.raises(ValueError, match="holdout"):
        market.emulation_report([DAY_A, HELD], path=tmp_path / "reports" / "emulation.json")


# ---------------------------------------------------------------------------------------------
# Parity 2: the historical emulation against what the logger saw
# ---------------------------------------------------------------------------------------------


def test_the_emulation_report_counts_carrier_boards_against_the_logged_ones(
    built: Path, tmp_path: Path
) -> None:
    """At d the carriers' board (stamp + the pool's lag) against the logs' (first fetch):
    LA1 Win: the carriers' T-4 is out at T-3:40, the logger fetched it after T-3 (newer); at T-10
    both hold T-11 but the logged page lacks horse 3 (conflict). LA2 Win: Team-Nave misses T-4
    (older); at T-10 the same board. Place (lag 80 s against a 45 s fetch): the carriers one
    minute older in LA1 and LA2. LA3 and LD1: logged only; LD2: carried only."""
    out = tmp_path / "reports" / "market-emulation.json"
    market.emulation_report([DAY_A, DAY_D], path=out)
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["concept"] == NAME
    assert written["days"] == [DAY_A.isoformat(), DAY_D.isoformat()]

    def counts(**found: int) -> dict[str, int]:
        zero = dict.fromkeys(
            ("same", "conflict", "older", "newer", "carrier_missing", "logged_missing"), 0
        )
        return zero | found

    pools = written["pools"]
    assert pools["WIN"]["T-3"] == counts(older=1, newer=1, carrier_missing=2, logged_missing=1)
    assert pools["WIN"]["T-10"] == counts(same=1, conflict=1, carrier_missing=2, logged_missing=1)
    for decision in DECISIONS:
        assert pools["PLACE"][decision] == counts(older=2, carrier_missing=2, logged_missing=1)


def test_an_emulation_report_inside_the_repository_is_refused(built: Path) -> None:
    inside = REPO / "docs" / "market-emulation-1212-must-not-exist.json"
    assert (REPO / "pyproject.toml").is_file() and not inside.exists()
    with pytest.raises(LicensedOutputInRepo):
        market.emulation_report([DAY_A], path=inside)
    assert not inside.exists()


# ---------------------------------------------------------------------------------------------
# The private coverage report
# ---------------------------------------------------------------------------------------------


def test_the_coverage_report_counts_values_and_reasons_by_year(built: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports" / "market-coverage-T-10.json"
    market.coverage_report("T-10", path=out, years=[2019, 2020, 2021])
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["concept"] == NAME and written["decision"] == "T-10"
    years = written["years"]
    assert {y: years[y]["rows"] for y in years} == {"2019": 12, "2020": 4, "2021": 15}

    def cell(year: str, name: str) -> tuple[int, dict[str, int]]:
        found = years[year]["features"][name]
        return found["present"], {k: v for k, v in found["missing"].items() if v}

    assert cell("2019", level("win", "t1")) == (0, {NY: 12})
    assert cell("2021", level("win", "t1")) == (0, {NY: 15})
    assert cell("2020", xp("wide", "gap_d")) == (0, {NEW: 2, NY: 2})
    assert cell("2021", xp("wide", "gap_d")) == (9, {NY: 6})
    assert not any(name.startswith("money_") for name in years["2019"]["features"])
    count, why = cell("2019", xp("wide", "gap_d"))  # the scratched runner's reason is free
    assert count == 0 and sum(why.values()) == 12 and why.get(NEW, 0) >= 11
    count, why = cell("2019", level("win", "t20"))
    assert count == 3 and sum(why.values()) == 9 and why.get(NY, 0) >= 8


def test_a_coverage_report_inside_the_repository_is_refused(built: Path) -> None:
    inside = REPO / "docs" / "market-coverage-1212-must-not-exist.json"
    assert (REPO / "pyproject.toml").is_file() and not inside.exists()
    with pytest.raises(LicensedOutputInRepo):
        market.coverage_report("T-10", path=inside, years=[2019])
    assert not inside.exists()
