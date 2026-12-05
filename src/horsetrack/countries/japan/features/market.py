"""The concept `market` (#1212; docs/feature-spec.md 1.1 to 1.3, 2.1 and 3): the market features
on the odds checkpoint grid (`frame.checkpoints.GRID`) at the decision times T-3 and T-10.

Inputs (history), read column-scoped: the frame blocks `board_<cp>` (JRA-VAN Win, Place and the
four pool totals) for every grid point, `tn_late_<cp>` (Team-Nave Win and Place at the grid's
points of at most 15 minutes, `TN_POINTS`; read from 2020, none before), the card block's
`bracket`, `pairs/pairs_board` (JRA-VAN Quinella and Bracket Quinella pairs, a month at a time)
and the store table `teamnave_odds/<KIND>/<YYYY>` for WIDE, UMATAN and SANFUKU (a race day at a
time, from 2020-09-26), whose snapshot is out at its stamp + Team-Nave's lag
(`teamnave.parity.load_lag()`). Odds are read as stored, never rounded (`board_<cp>` keeps float32).

Times: d is post_utc minus 3 or 10 minutes. A grid point's time is post - k min at t<k>, 00:00 JST
of the race date at eve, 09:00 JST at morning and the board's own stamp at open; the points up to d
are those whose time is at or before d, and "d" names the last of them (t3 at T-3, t10 at T-10).
A point after d, and every feature that needs it, is `not_yet_available`.

- **The board used at a point** (Win and Place): the freshest (latest race stamp, the latest over
  its runners) of the JRA-VAN and Team-Nave boards at the points whose time is at or before the
  point's, among those out (`avail_utc`) at or before d; a stamp tie goes to JRA-VAN; Place comes
  from Win's board. `tn_source_<cp>` is 1 for Team-Nave, 0 for JRA-VAN. No such board:
  `not_yet_available`.
- **Levels**: q = (1/O) / sum (1/O) over the race's priced, unscratched runners on that board (Win
  `win_odds`, Place the low end `place_lo`), `<pool>_ln_share_<cp>` = ln q; a runner the board
  does not price (scratched or unpriced) `not_published`.
- **Moves**: `<pool>_move_<a>_<b>` (consecutive points) and `<pool>_phase_<a>_<b>` (PHASES) =
  level(b) - level(a), 0 between points holding one board; `<pool>_late_share` = (level(d) -
  level(t20)) / (level(d) - level(open)), `structurally_undefined` when the denominator is 0.
- **Velocity** over W in WINDOWS minutes: the boards used at the points whose times lie in
  [d - W, d], deduplicated by stamp; `<pool>_velocity_<W>m` = (level at the newest stamp - level at
  the oldest) / the minutes between them; `<pool>_accel_<W>m` = 2 (v2 - v1) / (s3 - s1) on the
  newest three stamps s1 < s2 < s3 (v1, v2 the two slopes per minute); too few stamps
  `structurally_undefined`. `<pool>_updates_<W>m` counts the stamps; `<pool>_board_age_s` is d
  minus the stamp of the board used at d, in seconds.
- **Cross-pool** at t15 and d, pools `XP_POOLS`: an exact Harville fit (`_fit`: the maximum
  likelihood strengths of the pool's normalised implied probabilities, Fisher scoring, no
  shrinkage). Place (either end, the Win board's) ranks the first 3 for 8+ priced runners and the
  first 2 for 5 to 7, none for 4 or fewer (`structurally_undefined`); Quinella and Bracket
  Quinella come from the freshest `pairs_board` board up to the point out by d, a bracket being the
  set of its horse numbers (the card's `bracket`) among the runners the Win board prices; Wide (the
  low end), Exacta and Trio from the latest priced Team-Nave snapshot stamped by a Team-Nave grid
  point up to the point and out by d (repeated polls of one stamp: the last one). A pool's field is
  the runners its priced combinations name (Place: its priced runners); a field too small to rank
  (fewer than k + 1, or under two priced combinations) is `structurally_undefined`, as is a fit
  that runs to the boundary (a strength reaching 1) or does not converge. The bracket fit moves
  one strength per bracket, its horses split as their Win shares split it.
  `xp_<pool>_ln_implied_d` = ln of the fitted strength at d, `xp_<pool>_gap_<t15|d>` =
  ln(implied / Win share) there, `xp_<pool>_gap_change` = gap_d - gap_t15. A Team-Nave pool
  before 2020-09-26 (race date) is `source_not_yet_existing`, from then on without a snapshot
  `not_yet_available`.
- **Money** (JRA-VAN board totals, the board resolved among JRA-VAN boards only):
  `money_<pool>_log1p_<cp>` = log1p(yen), a null or negative total `not_published`;
  `money_<pool>_growth_<a>_<b>` the log1p difference over PHASES, negative increments kept;
  `win_new_money_ratio_<a>_<b>` = ((q_b W_b - q_a W_a) / (W_b - W_a)) / q_a with q the Win share on
  the same JRA-VAN board as W, `structurally_undefined` when W_b = W_a;
  `money_<pool>_win_ln_ratio_d` = ln(pool / Win pool) at d, a non-positive total
  `structurally_undefined`.

History and live are one function (`_build`). The live builder (`{"card": <the day's spine rows
plus "bracket">, "logs": <the day's rows of our logs, logger.compact.DAY_SCHEMA>}`) resamples the
logs to the grid as the frame does (`frame.checkpoints.DayCheckpoints`, the post-close minutes of
`board.snapshot.load_board_lag()`), a row out at the first fetch of its stamp (`fetched_utc`),
its odds widened from float32 as `board_<cp>` stores them; it has no Team-Nave input.
`coverage_report` writes the present and missing counts per year through `write_report`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from functools import cache
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy import sparse

from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.snapshot import load_board_lag
from horsetrack.countries.japan.features.read import read_rows
from horsetrack.countries.japan.features.registry import REASON_SUFFIX, Concept, Feature, Reason
from horsetrack.countries.japan.features.store import MINUTES as DECISION_MINUTES
from horsetrack.countries.japan.features.store import check_decision, store_dir, year_files
from horsetrack.countries.japan.frame.blocks.captures import POOL_COLUMNS
from horsetrack.countries.japan.frame.checkpoints import GRID, MINUTES, DayCheckpoints, is_scratch
from horsetrack.countries.japan.frame.spec import KEYS, add_input, frame_dir, read_year
from horsetrack.countries.japan.odds_log import POOL_TOTAL
from horsetrack.countries.japan.teamnave import parity as tn_parity
from horsetrack.countries.japan.teamnave import tables as tn_tables

NAME = "market"
TN_FIRST_DAY = date(2020, 9, 26)  # Team-Nave's first race day (spec 1.2, 2.1)
TN_POINTS = tuple(cp for cp in GRID if cp in MINUTES and MINUTES[cp] <= 15)  # t15, t10, t5..t1
PHASES = (
    ("open", "morning"),
    ("morning", "t60"),
    ("t60", "t20"),
    ("t20", "t10"),
    ("t10", "t5"),
    ("t5", "d"),
)
WINDOWS = (5, 10, 20)  # minutes
SIDES = {"win": "win_odds", "place": "place_lo"}  # a level's pool and its board column
XP_POOLS = ("place_lo", "place_hi", "quinella", "bracket", "wide", "exacta", "trio")
XP_POINTS = ("t15", "d")
PAIR_POOLS = {"quinella": "QUINELLA", "bracket": "BRACKET_QUINELLA"}  # pairs_board's pool
TN_KINDS = {"wide": "WIDE", "exacta": "UMATAN", "trio": "SANFUKU"}  # teamnave_odds kinds
MONEY_POOLS = {"win": "win_pool_yen", "place": "place_pool_yen"}
MONEY_POOLS |= {"quinella": "quinella_pool_yen", "bracket": "bracket_pool_yen"}
NEW_MONEY = (("t60", "t20"), ("t20", "d"))
RATIO_POOLS = ("place", "quinella", "bracket")
MAX_ITERATIONS = 100  # the Harville fit's Fisher scoring steps
STEP_TOLERANCE = 1e-11  # a fit stops once no ln strength moves more than this
GRADIENT_TOLERANCE = 1e-10  # or once the score's largest component is below this
LOSS_TOLERANCE = 1e-14  # or once a step lowers the loss by no more than this (relative)
BOUNDARY = 1e-9  # a fit with a strength above 1 - this runs to the boundary: no interior fit
RCOND = 1e-10  # the Fisher pseudo-inverse drops directions below this share of the largest
FIT_CHUNK = 256  # races fitted together (each race's arithmetic is its own)

_NAT = np.iinfo(np.int64).min  # NaT as int64 nanoseconds
_FAR = np.iinfo(np.int64).max
_NS_MIN = 60 * 10**9
_NS_S = 10**9
_MORNING_NS = 9 * 3600 * _NS_S  # 09:00 JST after 00:00 JST
_G = len(GRID)
_TOKYO = "Asia/Tokyo"
# a feature's missing value as a small code, then its Reason's value
OK, NY, NP, UN, NEW = 0, 1, 2, 3, 4
_REASON_OF = np.array(
    [
        None,
        Reason.NOT_YET_AVAILABLE.value,
        Reason.NOT_PUBLISHED.value,
        Reason.STRUCTURALLY_UNDEFINED.value,
        Reason.SOURCE_NOT_YET_EXISTING.value,
    ],
    dtype=object,
)
_BOARD = ("stamp_utc", "avail_utc", "win_odds", "place_lo", "place_hi", "scratched")
_KIND_POOL = {"wide": 0, "exacta": 1, "trio": 2}
_PAIR_POOL = {"quinella": 0, "bracket": 1}


# ---------------------------------------------------------------------------------------------
# The declarations
# ---------------------------------------------------------------------------------------------

_NY, _NP = Reason.NOT_YET_AVAILABLE, Reason.NOT_PUBLISHED
_UN, _NEW = Reason.STRUCTURALLY_UNDEFINED, Reason.SOURCE_NOT_YET_EXISTING
_SPINE = "frame:spine"
_TN_LAG = "teamnave:reports/teamnave-board-lag.json"
_AVAIL = (
    "board.availability.board_available (spec 1.1): the freshest board of JRA-VAN board_<cp> "
    "(out at its stamp + the JRA-VAN lag) and Team-Nave tn_late_<cp> (stamp + the Team-Nave lag) "
    "at the grid points up to the point, out at or before d = post_utc - 3 or 10 min (live: our "
    "logs, a row out at its fetched_utc); a point after d is not yet available"
)
_AVAIL_JV = _AVAIL.replace(
    "the freshest board of", "the freshest JRA-VAN board (its totals) among"
).replace(" and Team-Nave tn_late_<cp> (stamp + the Team-Nave lag)", "")
_ERA = (
    "JRA-VAN boards from 2003, minute by minute at the late points from 2023 (before, they hold "
    "the T-11 and T-6 boards); Team-Nave Win and Place from 2020-09-26"
)
_ERA_TN = "Team-Nave from 2020-09-26: source_not_yet_existing before (by race date)"


def _points_up_to(cp: str) -> tuple[str, ...]:
    return GRID[: GRID.index(cp) + 1]


def _win_inputs(cp: str | None = None) -> tuple[str, ...]:
    points = GRID if cp is None else _points_up_to(cp)
    late = [p for p in TN_POINTS if p in points]
    return (_SPINE, *(f"frame:board_{p}" for p in points), *(f"frame:tn_late_{p}" for p in late))


_JV_INPUTS = (_SPINE, *(f"frame:board_{p}" for p in GRID))


def _feature(
    name: str,
    formula: str,
    reasons: Iterable[Reason],
    *,
    inputs: tuple[str, ...] | None = None,
    availability: str = _AVAIL,
    transform: str = "none",
    era_note: str = _ERA,
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=_win_inputs() if inputs is None else inputs,
        availability=availability,
        reasons=frozenset(reasons),
        transform=transform,
        era_note=era_note,
    )


def _declarations() -> tuple[Feature, ...]:
    out = []
    share = "q = (1/O) / sum (1/O) over the race's priced, unscratched runners on the board used"
    for pool, column in SIDES.items():
        for cp in GRID:
            out.append(
                _feature(
                    f"{pool}_ln_share_{cp}",
                    f"ln q of the runner's {column} at {cp}; {share}",
                    (_NY, _NP),
                    inputs=_win_inputs(cp),
                    transform="ln share",
                )
            )
        for a, b in zip(GRID[:-1], GRID[1:], strict=True):
            out.append(
                _feature(
                    f"{pool}_move_{a}_{b}",
                    f"{pool}_ln_share_{b} - {pool}_ln_share_{a} (0 when one board holds both)",
                    (_NY, _NP),
                    inputs=_win_inputs(b),
                    transform="ln share difference",
                )
            )
        for a, b in PHASES:
            out.append(
                _feature(
                    f"{pool}_phase_{a}_{b}",
                    f"the {pool} ln share at {b} minus at {a} (d: the last point up to d)",
                    (_NY, _NP),
                    transform="ln share difference",
                )
            )
        out.append(
            _feature(
                f"{pool}_late_share",
                f"({pool} ln share at d - at t20) / (at d - at open); a zero denominator "
                "structurally undefined",
                (_NY, _NP, _UN),
                transform="ratio of ln share differences",
            )
        )
        for what, text, reasons in (
            (
                "velocity",
                "(ln share at the newest distinct stamp - at the oldest) / minutes between them",
                (_NY, _NP, _UN),
            ),
            (
                "accel",
                "2 (v2 - v1) / (s3 - s1) on the newest three distinct stamps, per minute",
                (_NY, _NP, _UN),
            ),
            ("updates", "the distinct board stamps used at the window's points", (_NY,)),
        ):
            for w in WINDOWS:
                out.append(
                    _feature(
                        f"{pool}_{what}_{w}m",
                        f"{text}; the window: the boards used at the grid points whose times "
                        f"lie in [d - {w} min, d]",
                        reasons,
                        transform="per minute" if what != "updates" else "count",
                    )
                )
        out.append(
            _feature(
                f"{pool}_board_age_s",
                "d minus the stamp of the board used at d, in seconds",
                (_NY,),
                transform="seconds",
            )
        )
    for cp in TN_POINTS:
        out.append(
            _feature(
                f"tn_source_{cp}",
                f"1 when the board used at {cp} is Team-Nave's, 0 when JRA-VAN's",
                (_NY,),
                inputs=_win_inputs(cp),
                transform="flag",
            )
        )
    for pool in XP_POOLS:
        if pool in TN_KINDS:
            inputs = (*_win_inputs(), f"teamnave:teamnave_odds/{TN_KINDS[pool]}", _TN_LAG)
            reasons, era = (_NY, _NP, _UN, _NEW), _ERA_TN
        elif pool in PAIR_POOLS:
            inputs = (*_win_inputs(), "frame:pairs_board", "frame:card")
            reasons, era = (_NY, _NP, _UN), _ERA
        else:
            inputs, reasons, era = _win_inputs(), (_NY, _NP, _UN), _ERA
        fit = f"the exact Harville fit of the {pool} board's normalised implied probabilities"
        for what, text in (
            ("ln_implied_d", f"ln of the runner's win strength from {fit} at d"),
            ("gap_t15", f"ln(implied / Win share) at t15, implied from {fit}"),
            ("gap_d", f"ln(implied / Win share) at d, implied from {fit}"),
            ("gap_change", f"xp_{pool}_gap_d - xp_{pool}_gap_t15"),
        ):
            out.append(
                _feature(
                    f"xp_{pool}_{what}",
                    text,
                    reasons,
                    inputs=inputs,
                    transform="ln ratio",
                    era_note=era,
                )
            )
    money = dict(inputs=_JV_INPUTS, availability=_AVAIL_JV)
    for pool, column in MONEY_POOLS.items():
        for cp in GRID:
            out.append(
                _feature(
                    f"money_{pool}_log1p_{cp}",
                    f"log1p of the race's {column} at {cp}",
                    (_NY, _NP),
                    transform="log1p yen",
                    **money,
                )
            )
        for a, b in PHASES:
            out.append(
                _feature(
                    f"money_{pool}_growth_{a}_{b}",
                    f"money_{pool}_log1p at {b} minus at {a}, negative increments kept",
                    (_NY, _NP),
                    transform="log1p difference",
                    **money,
                )
            )
    for a, b in NEW_MONEY:
        out.append(
            _feature(
                f"win_new_money_ratio_{a}_{b}",
                f"((q_{b} W_{b} - q_{a} W_{a}) / (W_{b} - W_{a})) / q_{a}: q the Win share and W "
                "the Win pool on one JRA-VAN board; W_b = W_a structurally undefined",
                (_NY, _NP, _UN),
                transform="ratio",
                **money,
            )
        )
    for pool in RATIO_POOLS:
        out.append(
            _feature(
                f"money_{pool}_win_ln_ratio_d",
                f"ln({MONEY_POOLS[pool]} / win_pool_yen) at d; a non-positive total "
                "structurally undefined",
                (_NY, _NP, _UN),
                transform="ln ratio",
                **money,
            )
        )
    return tuple(out)


FEATURES = _declarations()


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


@dataclass
class _Board:
    """One block's board per row: race stamps and availabilities come from its runners."""

    stamp: np.ndarray  # int64 ns per row, _NAT where none
    avail: np.ndarray
    win: np.ndarray  # float64 odds, NaN unpriced
    place_lo: np.ndarray
    place_hi: np.ndarray
    scratched: np.ndarray  # bool
    has: np.ndarray  # bool
    pools: dict[str, np.ndarray]  # MONEY_POOLS -> yen per row (JRA-VAN only)


@dataclass
class _Races:
    """The rows' races: per row its race, per race its post, d, midnight and runners."""

    ids: pd.Index  # race_id per race
    code: np.ndarray  # per row
    post: np.ndarray  # per race, int64 ns (_NAT none)
    d: np.ndarray  # per race, _NAT without a post
    midnight: np.ndarray  # per race: 00:00 JST of the race date
    order: np.ndarray  # rows by (race, horse_no)
    starts: np.ndarray  # race r's rows: order[starts[r]:starts[r + 1]]
    slot: np.ndarray  # [race, horse_no] -> row, -1 none
    teamnave: np.ndarray  # per row: the race date is on or after TN_FIRST_DAY

    @property
    def count(self) -> int:
        return len(self.ids)

    def rows_of(self, r: int) -> np.ndarray:
        return self.order[self.starts[r] : self.starts[r + 1]]

    def times(self, cp: str, open_stamp: np.ndarray) -> np.ndarray:
        """Per race, the time of grid point `cp` (`open_stamp`: the open board's race stamp)."""
        if cp in MINUTES:
            return np.where(self.post != _NAT, self.post - MINUTES[cp] * _NS_MIN, _FAR)
        if cp == "eve":
            return self.midnight
        if cp == "morning":
            return self.midnight + _MORNING_NS
        return open_stamp


def _ns(values: object) -> np.ndarray:
    """Timestamps as int64 UTC nanoseconds, a missing one _NAT."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    utc = pd.to_datetime(series, utc=True)
    return utc.dt.tz_convert(None).to_numpy(dtype="datetime64[ns]").view("int64").copy()


def _num(values: object) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype="float64")


def _flag(values: object) -> np.ndarray:
    return pd.Series(values).astype("boolean").fillna(False).to_numpy(dtype=bool)


def _races(rows: pd.DataFrame, decision: str) -> _Races:
    codes, ids = pd.factorize(rows["race_id"].astype(str).to_numpy())
    n_races = len(ids)
    post = np.full(n_races, _NAT, dtype=np.int64)
    np.maximum.at(post, codes, _ns(rows["post_utc"]))
    d = np.where(post != _NAT, post - DECISION_MINUTES[decision] * _NS_MIN, _NAT)
    days = pd.to_datetime(pd.Series(ids).str.split(":").str[1], format="%Y-%m-%d")
    midnight = days.dt.tz_localize(_TOKYO).dt.tz_convert("UTC")
    midnight = midnight.dt.tz_convert(None).to_numpy(dtype="datetime64[ns]").view("int64")
    horse = _num(rows["horse_no"])
    horse_no = np.where(np.isfinite(horse), horse, -1).astype(np.int64)
    order = np.lexsort((horse_no, codes))
    starts = np.searchsorted(codes[order], np.arange(n_races + 1))
    slot = np.full((n_races, max(int(horse_no.max(initial=0)) + 1, 19)), -1, dtype=np.int64)
    known = horse_no[order] >= 0
    first = np.ones(len(order), dtype=bool)  # a repeated horse_no keeps its first row
    race_of, horse_of = codes[order], horse_no[order]
    first[1:] = (race_of[1:] != race_of[:-1]) | (horse_of[1:] != horse_of[:-1])
    take = order[known & first]
    slot[codes[take], horse_no[take]] = take
    day = pd.Series(ids).str.split(":").str[1].to_numpy()
    teamnave = (day >= TN_FIRST_DAY.isoformat())[codes]
    return _Races(pd.Index(ids), codes, post, d, midnight, order, starts, slot, teamnave)


def _empty_board(n: int, pools: bool) -> _Board:
    return _Board(
        stamp=np.full(n, _NAT, dtype=np.int64),
        avail=np.full(n, _NAT, dtype=np.int64),
        win=np.full(n, np.nan),
        place_lo=np.full(n, np.nan),
        place_hi=np.full(n, np.nan),
        scratched=np.zeros(n, dtype=bool),
        has=np.zeros(n, dtype=bool),
        pools={p: np.full(n, np.nan) for p in MONEY_POOLS} if pools else {},
    )


# ---------------------------------------------------------------------------------------------
# Selection on the grid
# ---------------------------------------------------------------------------------------------


def _race_max(code: np.ndarray, n_races: int, values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Per race, the largest of `values` (int64 ns) over its rows in `keep`, _NAT without one."""
    out = np.full(n_races, _NAT, dtype=np.int64)
    np.maximum.at(out, code[keep], values[keep])
    return out


def _race_value(code: np.ndarray, n_races: int, values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Per race, the largest non-missing float of `values` over its rows in `keep`, NaN without."""
    out = np.full(n_races, np.nan)
    np.fmax.at(out, code[keep], values[keep])
    return out


def _pick(
    stamp: np.ndarray, avail: np.ndarray, at: np.ndarray, d: np.ndarray, upto: np.ndarray
) -> np.ndarray:
    """Per race, the column (boards in preference order) of the freshest board whose point's time
    `at` is at or before `upto` and which is out by d; -1 without one."""
    ok = (stamp != _NAT) & (avail != _NAT) & (avail <= d[:, None]) & (at <= upto[:, None])
    best = np.where(ok, stamp, _NAT).argmax(axis=1)
    return np.where(ok.any(axis=1), best, -1)


def _d_point(decision: str) -> str:
    """The last grid point up to the decision time: t3 at T-3, t10 at T-10."""
    late = [cp for cp in GRID if cp in MINUTES and MINUTES[cp] >= DECISION_MINUTES[decision]]
    return min(late, key=lambda cp: MINUTES[cp])


def _point(name: str, d_point: str) -> int:
    return GRID.index(d_point if name == "d" else name)


def _first(*codes: np.ndarray) -> np.ndarray:
    """The first missing code among `codes`, else OK."""
    out = np.asarray(codes[0]).copy()
    for c in codes[1:]:
        out = np.where(out != OK, out, c)
    return out


def _ln_shares(odds: np.ndarray, valid: np.ndarray, code: np.ndarray, n_races: int) -> np.ndarray:
    """ln q per row on one board: q = (1/O) / sum (1/O) over the race's priced valid rows."""
    priced = valid & np.isfinite(odds) & (odds > 0)
    inv = np.where(priced, 1.0 / np.where(priced, odds, 1.0), 0.0)
    total = np.bincount(code, weights=inv, minlength=n_races)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(priced, np.log(inv / np.where(priced, total[code], 1.0)), np.nan)


@dataclass
class _Grid:
    """The boards used at every grid point: Win/Place (both sources) and money (JRA-VAN)."""

    boards: list[tuple[str, str, _Board]]  # (source, cp, board) in preference order
    stamp: np.ndarray  # R x B race stamps
    times: np.ndarray  # R x G point times
    upto_d: np.ndarray  # R x G
    used: np.ndarray  # R x G board column, -1 none (or after d)
    used_money: np.ndarray  # R x G JRA-VAN board column, -1 none
    lq_win: np.ndarray  # n x B ln Win share per board
    lq_place: np.ndarray  # n x B ln Place (low end) share per board

    def used_stamp(self) -> np.ndarray:
        """R x G the stamp of the board used at each point, _NAT none."""
        taken = np.take_along_axis(self.stamp, np.maximum(self.used, 0), axis=1)
        return np.where(self.used >= 0, taken, _NAT)


def _grid(races: _Races, jv: dict[str, _Board], tn: dict[str, _Board]) -> _Grid:
    # preference: JRA-VAN before Team-Nave, a later point before an earlier one
    boards = [("jv", cp, jv[cp]) for cp in reversed(GRID)]
    boards += [("tn", cp, tn[cp]) for cp in reversed(TN_POINTS) if cp in tn]
    n_races, code = races.count, races.code
    stamp = np.stack([_race_max(code, n_races, b.stamp, b.has) for _, _, b in boards], axis=1)
    avail = np.stack([_race_max(code, n_races, b.avail, b.has) for _, _, b in boards], axis=1)
    open_stamp = np.where(stamp[:, _G - 1] != _NAT, stamp[:, _G - 1], _NAT)
    times = np.stack([races.times(cp, open_stamp) for cp in GRID], axis=1)
    at = times[:, [GRID.index(cp) for _, cp, _ in boards]]
    upto_d = (races.d[:, None] != _NAT) & (times <= races.d[:, None])
    used = np.full((n_races, _G), -1, dtype=np.int64)
    money = np.full((n_races, _G), -1, dtype=np.int64)
    for j in range(_G):
        upto = times[:, j]
        used[:, j] = np.where(upto_d[:, j], _pick(stamp, avail, at, races.d, upto), -1)
        jv_pick = _pick(stamp[:, :_G], avail[:, :_G], at[:, :_G], races.d, upto)
        money[:, j] = np.where(upto_d[:, j], jv_pick, -1)
    lq_win = np.stack(
        [_ln_shares(b.win, b.has & ~b.scratched, code, n_races) for _, _, b in boards], axis=1
    )
    lq_place = np.stack(
        [_ln_shares(b.place_lo, b.has & ~b.scratched, code, n_races) for _, _, b in boards], axis=1
    )
    return _Grid(boards, stamp, times, upto_d, used, money, lq_win, lq_place)


def _levels(grid: _Grid, races: _Races, lq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """n x G levels and codes: ln share on the board used at each point."""
    used = grid.used[races.code]
    values = np.take_along_axis(lq, np.maximum(used, 0), axis=1)
    values = np.where(used >= 0, values, np.nan)
    codes = np.where(used < 0, NY, np.where(np.isnan(values), NP, OK))
    return values, codes


@dataclass
class _Window:
    """Per race, the distinct stamps used in a window: their count, the oldest and newest three
    (grid columns and stamps, -1 / _NAT where fewer)."""

    count: np.ndarray
    columns: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # oldest, s1, s2, s3
    stamps: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _window(grid: _Grid, races: _Races, minutes: int) -> _Window:
    used_stamp = grid.used_stamp()
    d = races.d[:, None]
    inside = grid.upto_d & (grid.times >= d - minutes * _NS_MIN) & (used_stamp != _NAT)
    order = np.argsort(grid.times, axis=1, kind="stable")  # time order: stamps never fall
    stamps = np.take_along_axis(np.where(inside, used_stamp, _NAT), order, axis=1)
    within = np.take_along_axis(inside, order, axis=1)
    before = np.maximum.accumulate(np.where(within, stamps, _NAT), axis=1)
    before = np.concatenate([np.full((len(d), 1), _NAT), before[:, :-1]], axis=1)
    new = within & (stamps > before)
    count = new.sum(axis=1)
    running = np.cumsum(new, axis=1)

    def nth(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hit = new & (running == target[:, None])
        found = hit.any(axis=1) & (target >= 1)
        at = hit.argmax(axis=1)
        column = np.where(found, order[np.arange(len(d)), at], -1)
        stamp = np.where(found, stamps[np.arange(len(d)), at], _NAT)
        return column, stamp

    oldest, s1, s2, s3 = (nth(t) for t in (np.ones_like(count), count - 2, count - 1, count))
    return _Window(count, (oldest[0], s1[0], s2[0], s3[0]), (oldest[1], s1[1], s2[1], s3[1]))


def _at(values: np.ndarray, codes: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the level and code at its race's grid `column` (-1: NaN, NY)."""
    taken = np.take_along_axis(values, np.maximum(column, 0)[:, None], axis=1)[:, 0]
    why = np.take_along_axis(codes, np.maximum(column, 0)[:, None], axis=1)[:, 0]
    return np.where(column >= 0, taken, np.nan), np.where(column >= 0, why, NY)


# ---------------------------------------------------------------------------------------------
# The Harville fit
# ---------------------------------------------------------------------------------------------

_PLACES = {"quinella": 2, "exacta": 2, "bracket": 2, "wide": 3, "trio": 3}


@dataclass(frozen=True)
class _Shape:
    """The ordered k-tuples of a field of n and the pool's combinations they make."""

    tuples: np.ndarray  # T x k field positions
    incidence: sparse.csr_matrix  # C x T: tuple o makes combination c
    scatter: sparse.csr_matrix  # (C n) x (T k): o's r-th place to (c, its horse)
    lookup: np.ndarray  # a combination's code (positions) -> its column, -1 none
    size: int  # C


@cache
def _shape(kind: str, n: int, groups: tuple[int, ...] | None = None) -> _Shape:
    """`kind` is 'top<k>' (Place: horse h in the first k), 'quinella', 'exacta', 'wide', 'trio' or
    'bracket' (unordered pairs of `groups`, a bracket label per field position)."""
    k = int(kind[3:]) if kind.startswith("top") else _PLACES[kind]
    tuples = np.array(list(permutations(range(n), k)), dtype=np.int64).reshape(-1, k)
    made: list[tuple[int, int]] = []  # (tuple, combination code)
    for o, t in enumerate(tuples.tolist()):
        if kind.startswith("top"):
            made += [(o, h) for h in t]
        elif kind in ("quinella", "wide"):
            made += [(o, a * n + b) for a, b in combinations(sorted(t), 2)]
        elif kind == "exacta":
            made.append((o, t[0] * n + t[1]))
        elif kind == "trio":
            a, b, c = sorted(t)
            made.append((o, (a * n + b) * n + c))
        else:  # bracket
            assert groups is not None
            x, y = sorted((groups[t[0]], groups[t[1]]))
            made.append((o, x * n + y))
    codes = np.array([c for _, c in made], dtype=np.int64)
    present = np.unique(codes)
    lookup = np.full(n**3 if kind == "trio" else n * n, -1, dtype=np.int64)
    lookup[present] = np.arange(len(present))
    size = len(present)
    tuple_of = np.array([o for o, _ in made], dtype=np.int64)
    column = lookup[codes]
    incidence = sparse.csr_matrix(
        (np.ones(len(made)), (column, tuple_of)), shape=(size, len(tuples))
    )
    rows = (column[:, None] * n + tuples[tuple_of]).ravel()
    cols = (tuple_of[:, None] * k + np.arange(k)[None, :]).ravel()
    scatter = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(size * n, len(tuples) * k)
    )
    return _Shape(tuples, incidence, scatter, lookup, size)


def _model(shape: _Shape, p: np.ndarray, jacobian: bool):
    """The Harville probability of every combination (R x C) for strengths `p` (R x n, summing to
    1), and with `jacobian` its derivative in the ln strengths (R x C x n)."""
    races, n = p.shape
    k = shape.tuples.shape[1]
    placed = [p[:, shape.tuples[:, s]] for s in range(k)]  # each R x T: the s-th place's strength
    left = [np.ones_like(placed[0])]  # the strength not yet placed before place s
    for s in range(1, k):
        left.append(np.maximum(left[-1] - placed[s - 1], 1e-300))
    h = placed[0].copy()  # R x T: each ordered tuple's probability
    for s in range(1, k):
        h *= placed[s] / left[s]
    m = (shape.incidence @ h.T).T
    if not jacobian:
        return m
    inv = [1.0 / x for x in left]
    after, later = [], np.zeros_like(h)  # per place, the sum of 1 / left over the later places
    for s in reversed(range(k)):
        after.insert(0, later)
        later = later + inv[s]
    weight = np.stack([h * (1.0 + placed[s] * after[s]) for s in range(k)], axis=2)
    first = (shape.scatter @ weight.reshape(races, -1).T).T.reshape(races, shape.size, n)
    total = (shape.incidence @ (h * later).T).T
    return m, first - total[:, :, None] * p[:, None, :]


def _loss(pi: np.ndarray, mask: np.ndarray, m: np.ndarray) -> np.ndarray:
    """-sum pi log(m / M) per race, over the priced combinations (`mask`)."""
    total = (m * mask).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(mask, m, 1.0) / total[:, None]
        return -(pi * np.where(mask, np.log(ratio), 0.0)).sum(axis=1)


def _softmax(theta: np.ndarray) -> np.ndarray:
    e = np.exp(theta - theta.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _inverse(fisher: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pseudo-inverses of a stack of Fisher matrices, and which could not be inverted (0)."""
    failed = np.zeros(len(fisher), dtype=bool)
    try:
        return np.linalg.pinv(fisher, rcond=RCOND, hermitian=True), failed
    except np.linalg.LinAlgError:
        out = np.zeros_like(fisher)
        for i, f in enumerate(fisher):
            try:
                out[i] = np.linalg.pinv(f, rcond=RCOND, hermitian=True)
            except np.linalg.LinAlgError:
                failed[i] = True
        return out, failed


def _fit(
    shape: _Shape, pi: np.ndarray, init: np.ndarray, groups: tuple[int, ...] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """ln strengths (R x n) maximising sum pi log(m / M), the Harville probabilities m of the
    priced combinations (pi > 0) renormalised; Fisher scoring from `init` with a halving step.
    With `groups` (the brackets) the fit moves one strength per bracket and holds the split within
    a bracket as `init` has it (the Win shares), since the pool identifies only a bracket's total.
    Beside them, per race, whether the fit is interior: it converged within MAX_ITERATIONS (no ln
    strength moves more than STEP_TOLERANCE, the gradient is below GRADIENT_TOLERANCE, a step
    lowers the loss by LOSS_TOLERANCE or less, or none lowers it) and
    no strength runs to 1 (`BOUNDARY`), as when a Place favourite's normalised implied share
    reaches 1/k. Directions the pool cannot identify are left as `init` has them (a pseudo-inverse
    with RCOND)."""
    members = None if groups is None else np.eye(max(groups) + 1)[list(groups)]  # n x brackets
    mask = pi > 0
    pi = pi / pi.sum(axis=1, keepdims=True)
    theta = np.log(init / init.sum(axis=1, keepdims=True))
    p = _softmax(theta)
    with np.errstate(all="ignore"):
        loss = _loss(pi, mask, _model(shape, p, False))
        active, failed = np.ones(len(theta), dtype=bool), ~np.isfinite(loss)
        active &= ~failed
        for _ in range(MAX_ITERATIONS):
            if not active.any():
                break
            a = np.flatnonzero(active)
            m, jac = _model(shape, p[a], True)
            keep = mask[a]
            mu = np.where(keep, m / (m * keep).sum(axis=1)[:, None], 0.0)
            score = jac / np.where(m > 0, m, 1.0)[:, :, None]
            mean = (mu[:, :, None] * score).sum(axis=1)
            grad = ((pi[a] - mu)[:, :, None] * score).sum(axis=1)
            centred = score - mean[:, None, :]
            fisher = np.matmul((centred * mu[:, :, None]).transpose(0, 2, 1), centred)
            broken = ~(np.isfinite(fisher).all(axis=(1, 2)) & np.isfinite(grad).all(axis=1))
            fisher[broken], grad[broken] = 0.0, 0.0
            if members is not None:  # in the bracket strengths
                fisher, grad = np.matmul(np.matmul(members.T, fisher), members), grad @ members
            inverse, singular = _inverse(fisher)
            broken |= singular
            step = np.matmul(inverse, grad[:, :, None])[:, :, 0]
            if members is not None:
                step = step @ members.T
            alpha = np.ones(len(a))
            start, before = theta[a].copy(), loss[a].copy()
            taken = np.zeros(len(a), dtype=bool)
            for _ in range(30):
                trial = start + alpha[:, None] * step
                p_trial = _softmax(trial)
                l_trial = _loss(pi[a], keep, _model(shape, p_trial, False))
                better = np.isfinite(l_trial) & (p_trial.max(axis=1) <= 1.0 - 1e-12)
                better &= (l_trial < before) & ~taken  # only a strict decrease is a step
                theta[a[better]], p[a[better]], loss[a[better]] = (
                    trial[better],
                    p_trial[better],
                    l_trial[better],
                )
                taken |= better
                if taken.all():
                    break
                alpha = np.where(taken, alpha, alpha / 2)
            moved = np.abs(alpha[:, None] * step).max(axis=1)
            flat = np.abs(grad).max(axis=1) < GRADIENT_TOLERANCE
            settled = before - loss[a] <= LOSS_TOLERANCE * np.maximum(1.0, np.abs(before))
            edge = p[a].max(axis=1) >= 1.0 - BOUNDARY  # running to the boundary: no interior fit
            failed[a[broken | edge]] = True
            stop = (moved < STEP_TOLERANCE) | flat | settled | ~taken | broken | edge
            active[a[stop]] = False
    interior = ~active & ~failed & (p.max(axis=1) < 1.0 - BOUNDARY)
    top = theta.max(axis=1, keepdims=True)
    return theta - (top + np.log(np.exp(theta - top).sum(axis=1, keepdims=True))), interior


@dataclass
class _Job:
    """One race's fit: its field rows (in position order), pi over the shape's combinations, the
    initial strengths and the bracket labels (None: no bracket)."""

    rows: np.ndarray
    pi: np.ndarray
    init: np.ndarray
    groups: tuple[int, ...] | None = None


def _run(jobs: dict[tuple, tuple[_Shape, _Job]]) -> dict[tuple, np.ndarray | None]:
    """ln strength per job (over its field rows; None: no interior fit), races of one shape
    fitted together."""
    by_shape: dict[int, list[tuple]] = defaultdict(list)
    shapes: dict[int, _Shape] = {}
    for key, (shape, _) in jobs.items():
        by_shape[id(shape)].append(key)
        shapes[id(shape)] = shape
    out = {}
    for sid, keys in by_shape.items():
        shape = shapes[sid]
        for start in range(0, len(keys), FIT_CHUNK):
            chunk = keys[start : start + FIT_CHUNK]
            pi = np.stack([jobs[k][1].pi for k in chunk])
            init = np.stack([jobs[k][1].init for k in chunk])
            ln_p, interior = _fit(shape, pi, init, jobs[chunk[0]][1].groups)
            for key, row, ok in zip(chunk, ln_p, interior, strict=True):
                out[key] = row if ok else None
    return out


def _init(win_ln: np.ndarray) -> np.ndarray:
    """Initial strengths from the Win shares (a missing one: the mean of the others)."""
    q = np.exp(win_ln)
    known = np.isfinite(q)
    if not known.any():
        return np.full(len(q), 1.0 / len(q))
    q = np.where(known, q, q[known].mean())
    return q / q.sum()


# ---------------------------------------------------------------------------------------------
# Pair boards and Team-Nave snapshots, reduced to the boards used at t15 and d
# ---------------------------------------------------------------------------------------------

_PAIR_COLUMNS = ("race", "pool", "point", "board", "h1", "h2", "odds")
_KIND_COLUMNS = ("race", "pool", "point", "board", "h1", "h2", "h3", "odds")


def _reduced(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        {c: np.array([], dtype=float if c == "odds" else np.int64) for c in columns}
    )


def _point_upto(races: _Races, point: str, decision: str) -> np.ndarray:
    k = MINUTES[_d_point(decision) if point == "d" else point]
    return np.where(races.post != _NAT, races.post - k * _NS_MIN, _FAR)


def _pair_rows(table: pd.DataFrame, races: _Races, decision: str) -> pd.DataFrame:
    """The pairs of the board used at t15 and at d per race and pool from long pair rows
    (race_id, pool, pair, checkpoint, stamp_utc, avail_utc, odds; `pairs_board`'s columns): the
    freshest board (race stamp, the latest over its pairs) at the grid points up to the point out
    by d, a tie to the later point."""
    pools = {v: _PAIR_POOL[k] for k, v in PAIR_POOLS.items()}
    pool = _by_value(table["pool"], lambda v: [pools.get(x, -1) for x in v])
    point = _by_value(
        table["checkpoint"], lambda v: [GRID.index(x) if x in GRID else -1 for x in v]
    )
    race = _by_value(table["race_id"], lambda v: races.ids.get_indexer(v))
    legs = _by_value(table["pair"], _two_numbers)
    keep = (pool >= 0) & (point >= 0) & (race >= 0) & (legs >= 0).all(axis=1)
    if not keep.any():
        return _reduced(_PAIR_COLUMNS)
    t = pd.DataFrame(
        {
            "race": race[keep],
            "pool": pool[keep],
            "board": point[keep],
            "stamp": _ns(table["stamp_utc"])[keep],
            "avail": _ns(table["avail_utc"])[keep],
            "h1": legs[keep, 0],
            "h2": legs[keep, 1],
            "odds": _num(table["odds"])[keep],
        }
    )
    boards = t.groupby(["race", "pool", "board"], sort=True).agg(
        stamp=("stamp", "max"), avail=("avail", "max")
    )
    boards = boards.reset_index()
    r, g = boards["race"].to_numpy(), boards["board"].to_numpy()
    stamp, avail = boards["stamp"].to_numpy(), boards["avail"].to_numpy()
    at = np.empty(len(boards), dtype=np.int64)
    for j, cp in enumerate(GRID):
        hit = g == j
        at[hit] = races.times(cp, stamp)[r[hit]] if cp != "open" else stamp[hit]
    chosen = []
    for p, name in enumerate(XP_POINTS):
        upto = _point_upto(races, name, decision)[r]
        d = races.d[r]
        ok = (d != _NAT) & (stamp != _NAT) & (avail != _NAT) & (avail <= d) & (at <= upto)
        found = boards.loc[ok, ["race", "pool", "board"]].assign(stamp=stamp[ok])
        found = found.sort_values(["race", "pool", "stamp", "board"], kind="stable")
        chosen.append(found.groupby(["race", "pool"]).tail(1).assign(point=p))
    picked = pd.concat(chosen)[["race", "pool", "board", "point"]]
    rows = t.merge(picked, on=["race", "pool", "board"], how="inner")
    return rows[list(_PAIR_COLUMNS)]


def _by_value(values: pd.Series, convert) -> np.ndarray:
    """`convert` applied once per distinct value of `values` (its categories) and spread back to
    the rows; a missing value takes the result for an empty text."""
    series = values if isinstance(values.dtype, pd.CategoricalDtype) else values.astype("category")
    categories = [str(c) for c in series.cat.categories]
    mapped = np.asarray(convert([*categories, ""]))
    return mapped[series.cat.codes.to_numpy()]  # code -1 (missing) takes the last, ""


def _two_numbers(texts: list[str]) -> np.ndarray:
    """Per text 'a,b' (two positive numbers, any separator) its numbers, else (-1, -1)."""
    found = pd.Series(texts, dtype=object).str.extract(r"^\s*(\d+)\D+(\d+)\s*$")
    numbers = found.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    numbers = np.where(np.isfinite(numbers) & (numbers > 0), numbers, -1)
    return numbers.astype(np.int64).reshape(-1, 2)


def _snapshot_rows(
    table: pa.Table, races: _Races, decision: str, lag_s: float, pool: int
) -> pd.DataFrame:
    """One day's rows of a Team-Nave kind (race_id, seq, stamp_utc, combination, odds,
    scratched) reduced to the snapshot used at t15 and at d per race: per Team-Nave grid point up
    to the point, the latest priced snapshot stamped at or before its time (one stamp, its last
    poll), the freshest of them out (stamp + lag_s) by d."""
    if table.num_rows == 0:
        return _reduced(_KIND_COLUMNS)
    race_id = pc.dictionary_encode(table.column("race_id")).combine_chunks()
    race = races.ids.get_indexer(race_id.dictionary.to_pylist())[race_id.indices.to_numpy()]
    combo = pc.dictionary_encode(table.column("combination")).combine_chunks()
    parsed = pd.Series(combo.dictionary.to_pylist(), dtype=object).str.extract(
        r"^\s*(\d+)\D+(\d+)(?:\D+(\d+))?\s*$"
    )
    numbers = parsed.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    stamp = _ns(table.column("stamp_utc").to_pandas())
    seq = table.column("seq").to_numpy(zero_copy_only=False).astype(np.int64)
    odds = _num(table.column("odds").to_pandas())
    scratched = _flag(table.column("scratched").to_pandas())
    frame = pd.DataFrame(
        {
            "race": race,
            "stamp": stamp,
            "seq": seq,
            "combo": combo.indices.to_numpy(),
            "odds": odds,
            "priced": np.isfinite(odds) & (odds > 0) & ~scratched,
        }
    )
    frame = frame.loc[(frame["race"] >= 0) & (frame["stamp"] != _NAT)]
    last = frame.groupby(["race", "stamp"])["seq"].transform("max")
    frame = frame.loc[frame["seq"] == last]
    priced = frame.loc[frame["priced"]]
    stamps = priced[["race", "stamp"]].drop_duplicates().sort_values(["race", "stamp"])
    lag = int(round(lag_s * _NS_S))
    picks = []
    for r, group in stamps.groupby("race", sort=True):
        s = group["stamp"].to_numpy()
        post, d = races.post[r], races.d[r]
        if post == _NAT:
            continue
        for p, name in enumerate(XP_POINTS):
            upto = _point_upto(races, name, decision)[r]
            best = _NAT
            for cp in TN_POINTS:
                at = post - MINUTES[cp] * _NS_MIN
                if at > upto:
                    continue
                i = np.searchsorted(s, at, side="right") - 1
                if i >= 0 and s[i] + lag <= d:
                    best = max(best, int(s[i]))
            if best != _NAT:
                picks.append((r, best, p))
    if not picks:
        return _reduced(_KIND_COLUMNS)
    chosen = pd.DataFrame(picks, columns=["race", "stamp", "point"])
    rows = priced.merge(chosen, on=["race", "stamp"], how="inner")
    h = numbers[rows["combo"].to_numpy()]
    return pd.DataFrame(
        {
            "race": rows["race"].to_numpy(dtype=np.int64),
            "pool": np.full(len(rows), pool, dtype=np.int64),
            "point": rows["point"].to_numpy(dtype=np.int64),
            "board": rows["stamp"].to_numpy(dtype=np.int64),
            "h1": np.nan_to_num(h[:, 0], nan=-1).astype(np.int64),
            "h2": np.nan_to_num(h[:, 1], nan=-1).astype(np.int64),
            "h3": np.nan_to_num(h[:, 2], nan=-1).astype(np.int64),
            "odds": rows["odds"].to_numpy(dtype=float),
        }
    )


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


class _Out:
    """The feature columns: float64 values and reason values (None where present)."""

    def __init__(self) -> None:
        self.columns: dict[str, np.ndarray] = {}

    def put(self, name: str, values: np.ndarray, codes: np.ndarray) -> None:
        codes = np.asarray(codes, dtype=np.int64)
        self.columns[name] = np.where(codes == OK, np.asarray(values, dtype=float), np.nan)
        self.columns[name + REASON_SUFFIX] = _REASON_OF[codes]


def _build(
    rows: pd.DataFrame,
    races: _Races,
    bracket: np.ndarray,
    jv: dict[str, _Board],
    tn: dict[str, _Board],
    pairs: pd.DataFrame,
    kinds: pd.DataFrame,
    decision: str,
) -> pd.DataFrame:
    """The market features of `rows` (keys, race_date, horse_no, post_utc) at `decision`."""
    code = races.code
    d_point = _d_point(decision)
    jd = GRID.index(d_point)
    grid = _grid(races, jv, tn)
    out = _Out()
    levels = {
        "win": _levels(grid, races, grid.lq_win),
        "place": _levels(grid, races, grid.lq_place),
    }
    windows = {w: _window(grid, races, w) for w in WINDOWS}
    found = grid.used[:, jd] >= 0
    stamp_d = np.where(found, grid.used_stamp()[:, jd], races.d)
    age = np.where(found, (races.d - stamp_d) / _NS_S, np.nan)[code]
    age_code = np.where(found, OK, NY)[code]
    for pool, (y, c) in levels.items():
        for j, cp in enumerate(GRID):
            out.put(f"{pool}_ln_share_{cp}", y[:, j], c[:, j])
        for j in range(1, _G):
            name = f"{pool}_move_{GRID[j - 1]}_{GRID[j]}"
            out.put(name, y[:, j] - y[:, j - 1], _first(c[:, j], c[:, j - 1]))
        for a, b in PHASES:
            ja, jb = _point(a, d_point), _point(b, d_point)
            out.put(f"{pool}_phase_{a}_{b}", y[:, jb] - y[:, ja], _first(c[:, jb], c[:, ja]))
        j20, jo = GRID.index("t20"), GRID.index("open")
        den = y[:, jd] - y[:, jo]
        why = _first(c[:, jd], c[:, j20], c[:, jo])
        why = np.where((why == OK) & (den == 0), UN, why)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.put(f"{pool}_late_share", (y[:, jd] - y[:, j20]) / den, why)
        for w, win in windows.items():
            count = win.count[code]
            (y0, c0), (y1, c1), (y2, c2), (y3, c3) = (
                _at(y, c, column[code]) for column in win.columns
            )
            s0, s1, s2, s3 = (s[code].astype(float) / _NS_MIN for s in win.stamps)
            with np.errstate(divide="ignore", invalid="ignore"):
                velocity = (y3 - y0) / (s3 - s0)
                slope1, slope2 = (y2 - y1) / (s2 - s1), (y3 - y2) / (s3 - s2)
                accel = 2.0 * (slope2 - slope1) / (s3 - s1)
            none = np.where(count == 0, NY, OK)
            v_why = _first(none, np.where(count >= 1, _first(c3, c0), OK))
            v_why = np.where((v_why == OK) & (count < 2), UN, v_why)
            a_why = _first(none, np.where(count >= 1, c3, OK))
            a_why = np.where(count >= 3, _first(a_why, c2, c1), a_why)
            a_why = np.where((a_why == OK) & (count < 3), UN, a_why)
            out.put(f"{pool}_velocity_{w}m", velocity, v_why)
            out.put(f"{pool}_accel_{w}m", accel, a_why)
            out.put(f"{pool}_updates_{w}m", count.astype(float), none)
        out.put(f"{pool}_board_age_s", age, age_code)
    sources = np.array([s == "tn" for s, _, _ in grid.boards], dtype=float)
    for cp in TN_POINTS:
        used = grid.used[code, GRID.index(cp)]
        out.put(f"tn_source_{cp}", sources[np.maximum(used, 0)], np.where(used >= 0, OK, NY))
    _put_cross_pool(out, rows, races, bracket, grid, levels["win"], pairs, kinds, decision)
    _put_money(out, races, grid, jv, decision)
    frame = pd.DataFrame({k: rows[k].to_numpy() for k in KEYS})
    columns = [c for f in FEATURES for c in (f.name, f.name + REASON_SUFFIX)]
    return pd.concat([frame, pd.DataFrame({c: out.columns[c] for c in columns})], axis=1)


def _put_money(out: _Out, races: _Races, grid: _Grid, jv: dict[str, _Board], decision: str) -> None:
    code, n_races = races.code, races.count
    d_point = _d_point(decision)
    blocks = [jv[cp] for cp in reversed(GRID)]  # the money board columns' order
    yen = {
        pool: np.stack([_race_value(code, n_races, b.pools[pool], b.has) for b in blocks], axis=1)
        for pool in MONEY_POOLS
    }
    used = grid.used_money

    def at(pool: str, j: int) -> tuple[np.ndarray, np.ndarray]:
        b = used[:, j]
        value = np.where(b >= 0, yen[pool][np.arange(n_races), np.maximum(b, 0)], np.nan)
        why = np.where(b < 0, NY, np.where(np.isnan(value), NP, OK))
        return value[code], why[code]

    logs = {}
    for pool in MONEY_POOLS:
        for j, cp in enumerate(GRID):
            value, why = at(pool, j)
            why = np.where((why == OK) & (value < 0), NP, why)
            with np.errstate(invalid="ignore"):
                logs[pool, j] = (np.log1p(np.where(why == OK, value, 0.0)), why)
            out.put(f"money_{pool}_log1p_{cp}", *logs[pool, j])
        for a, b in PHASES:
            ja, jb = _point(a, d_point), _point(b, d_point)
            (la, ca), (lb, cb) = logs[pool, ja], logs[pool, jb]
            out.put(f"money_{pool}_growth_{a}_{b}", lb - la, _first(cb, ca))
    lq_jv = grid.lq_win[:, :_G]  # the JRA-VAN boards come first, in the money columns' order
    for a, b in NEW_MONEY:
        ja, jb = _point(a, d_point), _point(b, d_point)
        (wa, ca), (wb, cb) = at("win", ja), at("win", jb)
        qa, qa_why = _share(lq_jv, used[code, ja])
        qb, qb_why = _share(lq_jv, used[code, jb])
        why = _first(cb, ca, qb_why, qa_why)
        why = np.where((why == OK) & (wb == wa), UN, why)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = ((qb * wb - qa * wa) / (wb - wa)) / qa
        out.put(f"win_new_money_ratio_{a}_{b}", ratio, why)
    for pool in RATIO_POOLS:
        (value, why), (win, win_why) = at(pool, GRID.index(d_point)), at("win", GRID.index(d_point))
        why = _first(why, win_why)
        why = np.where((why == OK) & ((value <= 0) | (win <= 0)), UN, why)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.put(f"money_{pool}_win_ln_ratio_d", np.log(value / win), why)


def _share(lq: np.ndarray, used: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the share q on its race's board column `used` and its code."""
    value = np.exp(np.take_along_axis(lq, np.maximum(used, 0)[:, None], axis=1)[:, 0])
    value = np.where(used >= 0, value, np.nan)
    return value, np.where(used < 0, NY, np.where(np.isnan(value), NP, OK))


def _put_cross_pool(
    out: _Out,
    rows: pd.DataFrame,
    races: _Races,
    bracket: np.ndarray,
    grid: _Grid,
    win: tuple[np.ndarray, np.ndarray],
    pairs: pd.DataFrame,
    kinds: pd.DataFrame,
    decision: str,
) -> None:
    n = len(rows)
    d_point = _d_point(decision)
    columns = {name: _point(name, d_point) for name in XP_POINTS}
    y_win, c_win = win
    values = {(pool, p): np.full(n, np.nan) for pool in XP_POOLS for p in XP_POINTS}
    codes = {(pool, p): np.full(n, NY, dtype=np.int64) for pool in XP_POOLS for p in XP_POINTS}
    jobs: dict[tuple, tuple[_Shape, _Job]] = {}
    targets: dict[tuple, list[tuple[str, str]]] = defaultdict(list)

    def field_job(key: tuple, target: tuple[str, str], shape: _Shape, job: _Job) -> None:
        if key not in jobs:
            jobs[key] = (shape, job)
        targets[key].append(target)

    # Place, either end, on the Win board used at the point
    for end in ("place_lo", "place_hi"):
        for name, j in columns.items():
            for r in np.flatnonzero(grid.used[:, j] >= 0):
                b = int(grid.used[r, j])
                board = grid.boards[b][2]
                mine = races.rows_of(r)
                odds = getattr(board, end)[mine]
                ok = board.has[mine] & ~board.scratched[mine] & np.isfinite(odds) & (odds > 0)
                codes[end, name][mine] = NP
                field = mine[ok]
                k = 3 if len(field) >= 8 else 2 if len(field) >= 5 else 0
                if not k:
                    codes[end, name][field] = UN
                    continue
                pi = 1.0 / odds[ok]
                job = _Job(field, pi / pi.sum(), _init(grid.lq_win[field, b]))
                field_job((end, r, b), (end, name), _shape(f"top{k}", len(field)), job)
    # Quinella and Bracket Quinella (JRA-VAN pairs)
    for (r, pool, p, board), group in pairs.groupby(["race", "pool", "point", "board"]):
        name, kind = XP_POINTS[p], ("quinella", "bracket")[pool]
        j, r = columns[name], int(r)
        mine = races.rows_of(r)
        codes[kind, name][mine] = NP
        win_b = int(grid.used[r, j])
        priced = np.isfinite(group["odds"].to_numpy()) & (group["odds"].to_numpy() > 0)
        h1, h2 = group["h1"].to_numpy()[priced], group["h2"].to_numpy()[priced]
        odds = group["odds"].to_numpy()[priced]
        if kind == "quinella":
            job = _combination_job(races, r, (h1, h2), odds, "quinella", y_win[:, j])
            key = (kind, r, int(board), win_b)
        else:
            job = _bracket_job(races, r, mine, bracket, grid, win_b, (h1, h2), odds, y_win[:, j])
            key = (kind, r, int(board), win_b)
        if isinstance(job, np.ndarray):  # the field, too small to rank
            codes[kind, name][job] = UN
            continue
        field_job(key, (kind, name), *job)
    # Wide, Exacta and Trio (Team-Nave snapshots)
    names = {v: k for k, v in _KIND_POOL.items()}
    for (r, pool, p, board), group in kinds.groupby(["race", "pool", "point", "board"]):
        name, kind = XP_POINTS[p], names[pool]
        j, r = columns[name], int(r)
        mine = races.rows_of(r)
        codes[kind, name][mine] = NP
        legs = ("h1", "h2") if kind != "trio" else ("h1", "h2", "h3")
        horses = tuple(group[h].to_numpy() for h in legs)
        job = _combination_job(races, r, horses, group["odds"].to_numpy(), kind, y_win[:, j])
        if isinstance(job, np.ndarray):
            codes[kind, name][job] = UN
            continue
        field_job((kind, r, int(board), int(grid.used[r, j])), (kind, name), *job)
    for key, ln_p in _run(jobs).items():
        rows_ = jobs[key][1].rows
        for target in targets[key]:
            if ln_p is None:  # no interior fit
                codes[target][rows_] = UN
            else:
                values[target][rows_] = ln_p
                codes[target][rows_] = OK
    for pool in TN_KINDS:
        for p in XP_POINTS:
            codes[pool, p] = np.where(races.teamnave, codes[pool, p], NEW)
    for pool in XP_POOLS:
        implied = {p: (values[pool, p], codes[pool, p]) for p in XP_POINTS}
        gaps = {}
        for p, (v, c) in implied.items():
            j = columns[p]
            gaps[p] = (v - y_win[:, j], _first(c, c_win[:, j]))
        out.put(f"xp_{pool}_ln_implied_d", *implied["d"])
        out.put(f"xp_{pool}_gap_t15", *gaps["t15"])
        out.put(f"xp_{pool}_gap_d", *gaps["d"])
        (gd, cd), (g15, c15) = gaps["d"], gaps["t15"]
        out.put(f"xp_{pool}_gap_change", gd - g15, _first(cd, c15))


def _combination_job(
    races: _Races,
    r: int,
    horses: tuple[np.ndarray, ...],
    odds: np.ndarray,
    kind: str,
    win_ln: np.ndarray,
) -> tuple[_Shape, _Job] | np.ndarray:
    """A horse-combination pool's fit of race r (its field the runners the priced combinations
    name), or the field rows when too small to rank."""
    slot = races.slot[r]
    legs = np.stack(horses, axis=1)
    inside = (legs >= 0) & (legs < len(slot))
    row = np.where(inside, slot[np.clip(legs, 0, len(slot) - 1)], -1)
    priced = np.isfinite(odds) & (odds > 0) & (row >= 0).all(axis=1)
    priced &= np.array([len(set(x)) == len(x) for x in legs.tolist()], dtype=bool)
    field_horses = np.unique(legs[priced]) if priced.any() else np.array([], dtype=np.int64)
    field = slot[field_horses] if len(field_horses) else np.array([], dtype=np.int64)
    k = _PLACES[kind]
    if len(field) < k + 1 or priced.sum() < 2:
        return field
    position = np.full(len(slot), -1, dtype=np.int64)
    position[field_horses] = np.arange(len(field_horses))
    pos = position[legs[priced]]
    n = len(field)
    if kind in ("quinella", "wide"):
        a, b = pos.min(axis=1), pos.max(axis=1)
        combo = a * n + b
    elif kind == "exacta":
        combo = pos[:, 0] * n + pos[:, 1]
    else:
        s = np.sort(pos, axis=1)
        combo = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    shape = _shape(kind, n)
    column = shape.lookup[combo]
    pi = np.zeros(shape.size)
    hit = column >= 0
    np.add.at(pi, column[hit], 1.0 / odds[priced][hit])
    if (pi > 0).sum() < 2:
        return field
    return shape, _Job(field, pi / pi.sum(), _init(win_ln[field]))


def _bracket_job(
    races: _Races,
    r: int,
    mine: np.ndarray,
    bracket: np.ndarray,
    grid: _Grid,
    win_b: int,
    brackets: tuple[np.ndarray, np.ndarray],
    odds: np.ndarray,
    win_ln: np.ndarray,
) -> tuple[_Shape, _Job] | np.ndarray:
    """The Bracket Quinella fit of race r: its field the runners with a bracket that the Win
    board used at the point prices (every runner with a bracket without that board), among the
    brackets the priced pairs name; or the field rows when too small to rank."""
    known = np.isfinite(bracket[mine])
    if win_b >= 0:
        board = grid.boards[win_b][2]
        known &= board.has[mine] & ~board.scratched[mine] & np.isfinite(board.win[mine])
        known &= board.win[mine] > 0
    named = set(brackets[0].tolist()) | set(brackets[1].tolist())
    labels = bracket[mine]
    field = mine[known & np.isin(labels, list(named))]
    if len(field) < 3:
        return field
    unique = np.unique(bracket[field].astype(np.int64))
    relabel = {int(b): i for i, b in enumerate(unique)}
    groups = tuple(relabel[int(b)] for b in bracket[field])
    n = len(field)
    shape = _shape("bracket", n, groups)
    x = np.array([relabel.get(int(b), -1) for b in brackets[0]], dtype=np.int64)
    y = np.array([relabel.get(int(b), -1) for b in brackets[1]], dtype=np.int64)
    ok = (x >= 0) & (y >= 0)
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    column = np.where(ok, shape.lookup[np.where(ok, lo * n + hi, 0)], -1)
    pi = np.zeros(shape.size)
    hit = column >= 0
    np.add.at(pi, column[hit], 1.0 / odds[hit])
    if (pi > 0).sum() < 2:
        return field
    return shape, _Job(field, pi / pi.sum(), _init(win_ln[field]), groups)


# ---------------------------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------------------------


def _read_block(block: str, year: int, columns: list[str], index: pd.MultiIndex) -> pd.DataFrame:
    """`columns` of a runners block's year file aligned to the spine keys `index`."""
    path = frame_dir() / "runners" / block / f"{year}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: `horsetrack japan frame build --year {year} --block {block}`"
        )
    add_input(path)
    frame = pq.read_table(path, columns=[*KEYS, *columns]).to_pandas()
    keys = pd.MultiIndex.from_frame(frame[list(KEYS)].astype(str))
    frame = frame.drop(columns=list(KEYS)).set_axis(keys)
    frame = frame.loc[~frame.index.duplicated(keep="first")]
    return frame.reindex(index).reset_index(drop=True)


def _block_board(frame: pd.DataFrame, block: str, pools: bool) -> _Board:
    has = _num(frame[f"has_{block}"]) == 1
    return _Board(
        stamp=np.where(has, _ns(frame[f"{block}_stamp_utc"]), _NAT),
        avail=np.where(has, _ns(frame[f"{block}_avail_utc"]), _NAT),
        win=_num(frame[f"{block}_win_odds"]),
        place_lo=_num(frame[f"{block}_place_lo"]),
        place_hi=_num(frame[f"{block}_place_hi"]),
        scratched=_flag(frame[f"{block}_scratched"]),
        has=has,
        pools={p: _num(frame[f"{block}_{c}"]) for p, c in MONEY_POOLS.items()} if pools else {},
    )


def _read_pairs(year: int, races: _Races, decision: str) -> pd.DataFrame:
    """`pairs_board` of `year`, a month at a time, reduced to the boards used."""
    path = frame_dir() / "pairs" / "pairs_board" / f"{year}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: `horsetrack japan frame build --year {year} --block pairs_board`"
        )
    add_input(path)
    columns = ["race_id", "pool", "pair", "checkpoint", "stamp_utc", "avail_utc", "odds"]
    parts = []
    for month in range(1, 13):
        low = f"jra:{year:04d}-{month:02d}"
        high = f"jra:{year:04d}-{month + 1:02d}" if month < 12 else f"jra:{year + 1:04d}"
        where = (
            (ds.field("race_id") >= low)
            & (ds.field("race_id") < high)
            & ds.field("checkpoint").isin(list(GRID))
        )
        text = ["race_id", "pool", "pair", "checkpoint"]  # read as categories, never per-row text
        table = pq.read_table(path, columns=columns, filters=where, read_dictionary=text)
        if table.num_rows:
            parts.append(_pair_rows(table.to_pandas(), races, decision))
    return pd.concat(parts, ignore_index=True) if parts else _reduced(_PAIR_COLUMNS)


def _read_kinds(year: int, rows: pd.DataFrame, races: _Races, decision: str) -> pd.DataFrame:
    """The Team-Nave kinds' snapshots used, a race day at a time from TN_FIRST_DAY."""
    days = sorted(d for d in set(pd.to_datetime(rows["race_date"]).dt.date) if d >= TN_FIRST_DAY)
    if not days:
        return _reduced(_KIND_COLUMNS)
    lag = tn_parity.load_lag()
    add_input(tn_parity.lag_path())
    parts = []
    for pool, kind in TN_KINDS.items():
        for day in days:
            where = (ds.field("race_date") == pa.scalar(day, pa.date32())) & ds.field(
                "stamp_utc"
            ).is_valid()
            table = read_year(
                f"{tn_tables.TABLE}/{kind}/{year:04d}",
                columns=["race_id", "seq", "stamp_utc", "combination", "odds", "scratched"],
                year=year,
                source=tn_tables.SOURCE,
                touches_price=True,
                where=where,
            )
            parts.append(_snapshot_rows(table, races, decision, lag.lag_s, _KIND_POOL[pool]))
    return pd.concat(parts, ignore_index=True) if parts else _reduced(_KIND_COLUMNS)


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    check_decision(decision)
    rows = spine.reset_index(drop=True)
    index = pd.MultiIndex.from_frame(rows[list(KEYS)].astype(str))
    races = _races(rows, decision)
    bracket = _num(_read_block("card", year, ["bracket"], index)["bracket"])
    jv = {}
    for cp in GRID:
        block = f"board_{cp}"
        names = [*_BOARD, *MONEY_POOLS.values()]
        columns = [f"{block}_{c}" for c in names] + [f"has_{block}"]
        jv[cp] = _block_board(_read_block(block, year, columns, index), block, pools=True)
    tn = {}
    if year >= TN_FIRST_DAY.year:
        for cp in TN_POINTS:
            block = f"tn_late_{cp}"
            columns = [f"{block}_{c}" for c in _BOARD] + [f"has_{block}"]
            tn[cp] = _block_board(_read_block(block, year, columns, index), block, pools=False)
    pairs = _read_pairs(year, races, decision)
    kinds = (
        _read_kinds(year, rows, races, decision)
        if year >= TN_FIRST_DAY.year
        else _reduced(_KIND_COLUMNS)
    )
    return _build(rows, races, bracket, jv, tn, pairs, kinds, decision)


# ---------------------------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------------------------


def _logged_board(got: pd.DataFrame, races: _Races, n: int) -> _Board:
    """A grid point's board per card row from the logs' rows on it (`DayCheckpoints.rows`)."""
    board = _empty_board(n, pools=True)
    race = races.ids.get_indexer(got["race_id"].astype(str))
    pool, combination = got["pool"].astype(str), got["combination"].astype(str)
    total = (combination == POOL_TOTAL).to_numpy()
    horse = _num(combination.where(~total))
    inside = (race >= 0) & np.isfinite(horse) & (horse >= 0) & (horse < races.slot.shape[1])
    row = np.full(len(got), -1, dtype=np.int64)
    row[inside] = races.slot[race[inside], horse[inside].astype(np.int64)]
    stamp, fetched = _ns(got["snapshot_utc"]), _ns(got["first_fetch"])
    scratch = is_scratch(got["status_raw"]).to_numpy()
    odds, high = _num(got["odds"]), _num(got["odds_hi"])
    # board_<cp> stores its odds as float32
    odds32 = odds.astype(np.float32).astype(np.float64)
    high32 = high.astype(np.float32).astype(np.float64)
    used = np.zeros(len(got), dtype=bool)
    for name, is_win in (("PLACE", False), ("WIN", True)):  # Win's stamp wins
        hit = (pool == name).to_numpy() & ~total & (row >= 0)
        rr = row[hit]
        used |= hit
        board.has[rr] = True
        board.stamp[rr] = stamp[hit]
        board.scratched[rr] |= scratch[hit]
        if is_win:
            board.win[rr] = odds32[hit]
        else:
            board.place_lo[rr], board.place_hi[rr] = odds32[hit], high32[hit]
    board.win = np.where(board.scratched, np.nan, board.win)
    board.place_lo = np.where(board.scratched, np.nan, board.place_lo)
    board.place_hi = np.where(board.scratched, np.nan, board.place_hi)
    in_card = race >= 0
    for name, column in POOL_COLUMNS.items():
        hit = (pool == name).to_numpy() & total & in_card
        used |= hit
        value = np.full(races.count, np.nan)
        value[race[hit]] = _num(got["investment"]).astype(float)[hit]
        board.pools[{v: k for k, v in MONEY_POOLS.items()}[column]] = value[races.code]
    avail = _race_max(np.where(in_card, race, 0), races.count, fetched, used & in_card)
    board.avail = np.where(board.has, avail[races.code], _NAT)
    return board


def _logged_pairs(got: pd.DataFrame, cp: str) -> pd.DataFrame:
    """A grid point's pair rows from the logs' rows on it, in `pairs_board`'s columns: a Quinella
    pair naming a runner scratched on that board has no odds."""
    pool, combination = got["pool"].astype(str), got["combination"].astype(str)
    pairs = got.loc[pool.isin(PAIR_POOLS.values()).to_numpy() & (combination != POOL_TOTAL)]
    legs = pairs["combination"].astype(str).str.extract(r"^\s*(\d+)\D+(\d+)\s*$")
    a, b = (pd.to_numeric(legs[i], errors="coerce") for i in (0, 1))
    quinella = (pairs["pool"].astype(str) == PAIR_POOLS["quinella"]).to_numpy()
    same = quinella & (a == b).to_numpy()  # a Quinella pair naming one horse twice
    good = (a.notna() & b.notna() & (a > 0) & (b > 0)).to_numpy() & ~same
    pairs, a, b, quinella = pairs.loc[good], a[good], b[good], quinella[good]
    runners = got.loc[pool.isin(["WIN", "PLACE"]).to_numpy() & (combination != POOL_TOTAL)]
    gone = runners.loc[is_scratch(runners["status_raw"]).to_numpy()]
    out_of = set(zip(gone["race_id"].astype(str), gone["combination"].astype(str), strict=True))
    lo, hi = np.minimum(a, b).astype(int), np.maximum(a, b).astype(int)
    named = np.array(
        [
            (rid, str(x)) in out_of or (rid, str(y)) in out_of
            for rid, x, y in zip(pairs["race_id"].astype(str), lo, hi, strict=True)
        ],
        dtype=bool,
    )
    odds = np.where(quinella & named, np.nan, _num(pairs["odds"]))
    return pd.DataFrame(
        {
            "race_id": pairs["race_id"].astype(str).to_numpy(),
            "pool": pairs["pool"].astype(str).to_numpy(),
            "pair": [f"{x},{y}" for x, y in zip(lo, hi, strict=True)],
            "checkpoint": cp,
            "stamp_utc": pairs["snapshot_utc"].to_numpy(),
            "avail_utc": pairs["first_fetch"].to_numpy(),
            "odds": odds,
        }
    )


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's spine rows plus "bracket">, "logs": <the day's rows
    of our logs>}` in; the logs resampled to the grid feed the history's function."""
    card, logs = inputs.get("card"), inputs.get("logs")
    if not isinstance(card, pd.DataFrame) or not isinstance(logs, pd.DataFrame):
        raise ValueError(
            "the market live builder takes {'card': <the day's spine rows plus 'bracket'>, "
            "'logs': <the day's rows of our logs (logger.compact.DAY_SCHEMA)>}"
        )
    check_decision(decision)
    rows = card.reset_index(drop=True)
    races = _races(rows, decision)
    logs = logs.loc[logs["race_id"].astype(str).isin(set(races.ids))].reset_index(drop=True)
    for column in ("snapshot_utc", "fetched_utc", "post_utc"):
        logs[column] = pd.to_datetime(logs[column], utc=True)
    key = [logs["race_id"], logs["pool"], logs["combination"], logs["snapshot_utc"]]
    logs["first_fetch"] = logs.groupby(key, dropna=False)["fetched_utc"].transform("min")
    day = DayCheckpoints(logs, lag=load_board_lag())
    jv, pair_rows = {}, []
    for cp in GRID:
        got = day.rows(cp)
        jv[cp] = _logged_board(got, races, len(rows))
        pair_rows.append(_logged_pairs(got, cp))
    pairs = _pair_rows(pd.concat(pair_rows, ignore_index=True), races, decision)
    bracket = _num(rows["bracket"])
    return _build(rows, races, bracket, jv, {}, pairs, _reduced(_KIND_COLUMNS), decision)


# ---------------------------------------------------------------------------------------------
# The coverage report
# ---------------------------------------------------------------------------------------------


def coverage_report(decision: str, *, path: Path | str, years: Iterable[int] | None = None) -> Path:
    """The built rows of `years` (None: every built year) at `decision`, per year and feature the
    present values and the missing ones per declared reason, written as JSON through
    `write_report` (sources jravan and teamnave: refused inside the repository)."""
    check_decision(decision)
    if years is None:
        wanted = [int(p.stem) for p in year_files(store_dir() / NAME / decision)]
    else:
        wanted = sorted({int(y) for y in years})
    names = [f.name for f in FEATURES]
    found = {}
    for year in wanted:
        frame = read_rows(NAME, decision, names, years=[year])
        features = {}
        for f in FEATURES:
            counts = frame[f.name + REASON_SUFFIX].value_counts()
            features[f.name] = {
                "present": int(frame[f.name].notna().sum()),
                "missing": {r.value: int(counts.get(r.value, 0)) for r in Reason if r in f.reasons},
            }
        found[str(year)] = {"rows": len(frame), "features": features}
    text = json.dumps({"concept": NAME, "decision": decision, "years": found}, indent=2)
    return write_report(path, text + "\n", sources=("jravan", "teamnave"))


CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live)
