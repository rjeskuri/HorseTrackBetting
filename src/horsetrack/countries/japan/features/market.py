"""The concept `market` (#1212; docs/feature-spec.md 1.1 to 1.3, 2.1 as amended 2026-12-06, and 3):
the market features on the odds checkpoint grid (`frame.checkpoints.GRID`) at the decision times
T-3, T-10 and BET (#1290: post - `bet_offset_s`, 66 s), built on one official-board stream as our
logger sees it.

**One stream.** JRA-VAN (the grid blocks `board_<cp>` for every cp of `checkpoints.CHECKPOINTS` and
`pairs/pairs_board`, #1258's rule 2), Team-Nave (the store table `teamnave_odds/<KIND>/<YYYY>` for
TAN, FUKU, WIDE, UMATAN and SANFUKU, from 2020-09-26) and our logs
(`processed/jra/odds_timeseries/<day>.parquet`) carry the same official boards, keyed by (race,
pool, official stamp); a board is the priced combinations of one key. No feature names a carrier.

- A carried board is out at its stamp + its pool's lag of the logger lag model
  (`reports/logger-board-lag.json`, `board.snapshot.load_board_lag(path, pool=P)`), #1300: the
  lag of its stamp's time-to-post band (`board.availability.lag_band`) where the pool's entry has
  `bands`, else the pool's one lag; a logged board
  (stamp: `source_update_utc` floored to the minute) at the first fetch of its captures. Neither
  Team-Nave's nor #791's JRA-VAN lag file is read.
- Team-Nave's polls of one stamp that price a combination differently quarantine the stamp, as
  #1257 does (they carry no capture time); JRA-VAN's registrations of one
  stamp at several checkpoints are one board, a combination one of them leaves unpriced unpriced
  (`pairs_board` masks a pair by the Win board of each checkpoint). Carriers holding one stamp are
  one board when they price the same combinations (Win and Place: the race's card runners) at
  equal prices at float32 precision (`board_<cp>` stores float32; every price is read through
  float32); a stamp they price differently is quarantined. A quarantined stamp is never selected.
- A race whose log rows carry fetch times is built from its logs alone (every pool), in history as
  live; any other race from JRA-VAN and Team-Nave. A holdout day is never built, its log never
  opened. A logged race's captures are not quarantined against each other (#1288, owner
  2026-12-08): a board used at an instant u (a grid point, the instant d, a window's board at s
  or at its out time, a cross-pool pairing instant) holds, per combination, the stamp's latest
  capture fetched by min(u, d) (`fetched_utc`, else `snapshot_utc`; by fetch time, never file
  order), whatever rows the builder is handed, so a capture fetched after d changes nothing at d.
  Only one capture pricing a combination two ways quarantines its stamp. Example: the Win page
  stamped T-11 is first fetched at T-10:15 and re-fetched at T-9:30 at other prices; t10 holds
  the T-10:15 capture at the T-10 and T-3 decisions alike, and the re-fetch shows only at later
  instants where that stamp is still the latest out (t9 if no newer page is out by T-9).

**Selection.** At an instant t a pool's board is its latest-stamped board out by t, taken whole (a
combination it lacks has no price). A grid point's time is post - k min at t<k>, 00:00 JST of the
race date at eve and 09:00 JST at morning; open is the pool's first board (by stamp) out by d. d is
post - 3 min, 10 min or, at BET, `bet_offset_s` of `config/decision.yaml` (#1290); the points up
to d are those at or before it, each holding the board out by its own time (at BET t1 comes after
d); a later point, and every feature needing one, is `not_yet_available`. "d" in a feature (the
phase t5-d, the late share, the windows, the board age, the update gap, the cross-pool d features)
is the board out by the instant d itself: at T-3 and T-10 that is the grid point t3 or t10.
Post-close never matters: a board stamped within `post_close_min` of the post is never out by d.

**Features**, per runner (q = (1/O) / sum (1/O) over the race's card runners priced on the board):
levels `<p>_ln_share_<cp>` (Win; Place on its low end), ranks `<p>_rank_<cp>` (1 + the runners with
a strictly larger share), moves and phases (level differences), the late share, `win_move_t5_t3`
and `win_rank_change_t5_d` (the Win rank on the board out by the instant d minus at t5); velocity,
acceleration, update count and elapsed minutes over the windows [s, d], s = max(d - W, T-15), on the
pool's distinct updates among the boards that are its as-of board at some instant of [s, d] (the
board out by s, then every board coming out until d, each at its own stamp); the board age at d and
the update gap. **Distinct updates** (#1290, #1291): of the pool's boards out by d, by stamp, a
board whose priced combinations or prices differ from the board before it is an update (the first
board is one); a board repeating them is carried, not observed inactivity, and the windows skip it
(a carried board out by s stands for the update it repeats). The update gap is d minus the newest
update's stamp. Cross-pool Harville strengths (`_fit`) of Place (both ends), Quinella, Bracket
Quinella, Wide (low end), Exacta and Trio, their gap to the Win share at t15, t5 and d (every pool
alike: the pool's board out by the point beside the Win board out by it), the gap changes since t15
and since t5, and the gap velocity on the window's boards (every board, carried ones included),
each paired with the Win board as-of at its instant (s for the board out by s, else its out time;
a board whose instant has no Win board out is not used). Each fit starts from the Win board as-of
at its pool board's out time, whose shares also split a bracket's strength among its horses. No
feature reads a pool total.

**The late tier's era** (#1291, spec 1.1): before Team-Nave's first day (2020-09-26, by race
date) no carrier has minute boards; JRA-VAN's last pre-close board (about T-6) carried through
t5 .. t1 is not observed inactivity. The late tier (the moves from t5, t4, t3 and t2,
`<p>_phase_t5_d`, `win_move_t5_t3`, `win_rank_change_t5_d`, the windows' velocity, acceleration,
updates and elapsed, `xp_<pool>_gap_change_t5`) is then `source_not_yet_existing` at every
decision, ahead of every other reason, never synthesised. The board age and update gap, levels,
ranks, the earlier moves, the late share and the other cross-pool features stay defined.

History and live run one function per race day (`_day`): the live builder takes `{"card": <the
day's spine rows plus "bracket">, "logs": <the day's rows of our logs, logger.compact.DAY_SCHEMA>}`.
`coverage_report` and `emulation_report` write private JSON through `write_report`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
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

import horsetrack.core.eval.holdout as holdout
from horsetrack.core import paths
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.availability import LAG_BANDS
from horsetrack.countries.japan.board.snapshot import LOGGER_LAG_FILE, load_board_lag
from horsetrack.countries.japan.features.read import read_rows
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import (
    COUNTRY,
    DECISIONS,
    check_decision,
    decision_offset,
    read_spine,
    store_dir,
    year_files,
)
from horsetrack.countries.japan.frame.checkpoints import CHECKPOINTS, GRID, MINUTES, is_scratch
from horsetrack.countries.japan.frame.spec import KEYS, add_input, frame_dir, read_year
from horsetrack.countries.japan.odds_log import POOL_TOTAL
from horsetrack.countries.japan.teamnave import tables as tn_tables

NAME = "market"
TN_FIRST_DAY = date(2020, 9, 26)  # Team-Nave's first race day (spec 1.2, 2.1)
PHASES = (
    ("open", "morning"),
    ("morning", "t60"),
    ("t60", "t20"),
    ("t20", "t10"),
    ("t10", "t5"),
    ("t5", "d"),
)
WINDOWS = (5, 10)  # minutes
LATE_FROM_MIN = 15  # a window starts no earlier than T-15 (the late tier)
LATE_MOVES_FROM = ("t5", "t4", "t3", "t2")  # #1291: a move from one of these is in the late tier
POOLS = ("WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA", "QUINELLA_PLACE", "FORECAST", "TRIO")
SIDES = {"win": "WIN", "place": "PLACE"}  # a level's pool (Place: its low end)
XP_POOLS = ("place_lo", "place_hi", "quinella", "bracket", "wide", "exacta", "trio")
XP_POOL = {
    "place_lo": "PLACE",
    "place_hi": "PLACE",
    "quinella": "QUINELLA",
    "bracket": "BRACKET_QUINELLA",
    "wide": "QUINELLA_PLACE",
    "exacta": "FORECAST",
    "trio": "TRIO",
}
TN_ONLY = ("wide", "exacta", "trio")  # no carrier before Team-Nave (2020-09-26) but our logs
TN_KINDS = {"TAN": "WIN", "FUKU": "PLACE", "WIDE": "QUINELLA_PLACE", "UMATAN": "FORECAST"}
TN_KINDS |= {"SANFUKU": "TRIO"}
BRACKET_MIN_RUNNERS = 9  # Bracket Quinella is sold for 9 or more runners
EXOTIC_KEEP_MIN = 60  # Team-Nave exotic boards stamped before post - this: only the latest is kept
CATEGORIES = ("same", "conflict", "older", "newer", "carrier_missing", "logged_missing")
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
_NPOOL = len(POOLS)
_WIN, _PLACE = POOLS.index("WIN"), POOLS.index("PLACE")
_LEGS = {"WIN": 1, "PLACE": 1, "QUINELLA": 2, "BRACKET_QUINELLA": 2, "QUINELLA_PLACE": 2}
_LEGS |= {"FORECAST": 2, "TRIO": 3}
_TOKYO = "Asia/Tokyo"
_H = 64  # a lookup key's horse slots per board (JRA fields run to 18)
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


# ---------------------------------------------------------------------------------------------
# The declarations
# ---------------------------------------------------------------------------------------------

_NY, _NP = Reason.NOT_YET_AVAILABLE, Reason.NOT_PUBLISHED
_UN, _NEW = Reason.STRUCTURALLY_UNDEFINED, Reason.SOURCE_NOT_YET_EXISTING
_SPINE = "frame:spine"
_JV = tuple(f"frame:board_{cp}" for cp in CHECKPOINTS)
_LOGS = "jra:processed/jra/odds_timeseries/<YYYY-MM-DD> (a race whose rows carry fetch times)"
_LAG = f"reports/{LOGGER_LAG_FILE}"
_TN = {pool: f"teamnave:teamnave_odds/{kind}" for kind, pool in TN_KINDS.items()}
_RUNNER_INPUTS = (_SPINE, *_JV, _TN["WIN"], _TN["PLACE"], _LOGS, _LAG)
_AVAIL = (
    "spec 2.1 (one official-board stream): at an instant the pool's latest-stamped board out by "
    "then, a carried board out at its stamp + the pool's lag of the logger lag model, a logged "
    "board at its first fetch; a grid point holds the boards out by its own time, every one at or "
    "before d = post_utc - 3 or 10 min; a point after d is not yet available"
)
_ERA = (
    "JRA-VAN Win, Place, Quinella and Bracket Quinella from 2003 (coarse late boards before 2023); "
    "Team-Nave every pool but Trifecta from 2020-09-26; our logs for a logged race"
)
_ERA_TN = "Team-Nave from 2020-09-26 (and our logs): source_not_yet_existing before (by race date)"
_ERA_LATE = (
    "the late tier (#1291): Team-Nave's minute boards from 2020-09-26 and our logs; "
    "source_not_yet_existing before (by race date), JRA-VAN's last pre-close board carried through "
    "t5 .. t1 being no observed inactivity"
)


def _feature(
    name: str,
    formula: str,
    reasons: Iterable[Reason],
    *,
    inputs: tuple[str, ...] = _RUNNER_INPUTS,
    transform: str = "none",
    era_note: str = _ERA,
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=inputs,
        availability=_AVAIL,
        reasons=frozenset(reasons),
        transform=transform,
        era_note=era_note,
    )


def _xp_names() -> tuple[str, ...]:
    """The cross-pool features of every pool, Wide, Exacta and Trio alike (Team-Nave's table holds
    their boards from the day before)."""
    late = tuple(f"gap_{what}_{w}m" for what in ("velocity", "elapsed") for w in WINDOWS)
    return ("ln_implied_d", "gap_t15", "gap_d", "gap_change", "gap_change_t5", *late)


def _declarations() -> tuple[Feature, ...]:
    out = []
    share = "q = (1/O) / sum (1/O) over the race's card runners priced on the board"
    for side, pool in SIDES.items():
        end = " (its low end)" if side == "place" else ""
        for cp in GRID:
            out.append(
                _feature(
                    f"{side}_ln_share_{cp}",
                    f"ln q of the runner on the {pool} board{end} held at {cp}; {share}",
                    (_NY, _NP),
                    transform="ln share",
                )
            )
        for cp in GRID:
            out.append(
                _feature(
                    f"{side}_rank_{cp}",
                    f"1 + the number of runners with a strictly larger {pool} share at {cp}",
                    (_NY, _NP),
                    transform="rank",
                )
            )
        for a, b in zip(GRID[:-1], GRID[1:], strict=True):
            late = a in LATE_MOVES_FROM
            out.append(
                _feature(
                    f"{side}_move_{a}_{b}",
                    f"{side}_ln_share_{b} - {side}_ln_share_{a}",
                    (_NY, _NP, _NEW) if late else (_NY, _NP),
                    transform="ln share difference",
                    era_note=_ERA_LATE if late else _ERA,
                )
            )
        for a, b in PHASES:
            late = a == "t5"
            out.append(
                _feature(
                    f"{side}_phase_{a}_{b}",
                    f"the {side} ln share at {b} minus at {a} (d: the board out by the instant d)",
                    (_NY, _NP, _NEW) if late else (_NY, _NP),
                    transform="ln share difference",
                    era_note=_ERA_LATE if late else _ERA,
                )
            )
        if side == "win":
            out.append(
                _feature(
                    "win_move_t5_t3",
                    "win_ln_share_t3 - win_ln_share_t5",
                    (_NY, _NP, _NEW),
                    transform="ln share difference",
                    era_note=_ERA_LATE,
                )
            )
            out.append(
                _feature(
                    "win_rank_change_t5_d",
                    "the runner's Win rank on the board out by the instant d minus win_rank_t5 "
                    "(positive: drifting)",
                    (_NY, _NP, _NEW),
                    transform="rank difference",
                    era_note=_ERA_LATE,
                )
            )
        out.append(
            _feature(
                f"{side}_late_share",
                f"({side} ln share at d - at t20) / (at d - at open); a zero denominator "
                "structurally undefined",
                (_NY, _NP, _UN),
                transform="ratio of ln share differences",
            )
        )
        window = (
            "the window [s, d], s = max(d - {w} min, T-15): the pool's distinct updates among the "
            "boards that are its as-of board at some instant of it (a board repeating the prices "
            "of the pool's board before it by stamp is carried, not an update; a carried board "
            "out by s stands for the update it repeats)"
        )
        for what, text, reasons, transform in (
            (
                "velocity",
                "(ln share on the newest board - on the oldest) / the minutes between their stamps",
                (_NY, _NP, _UN, _NEW),
                "per minute",
            ),
            (
                "accel",
                "2 (v2 - v1) / (s3 - s1) on the newest three boards (stamps s, slopes v a minute)",
                (_NY, _NP, _UN, _NEW),
                "per minute squared",
            ),
            ("updates", "the number of boards used", (_NY, _NEW), "count"),
            (
                "elapsed",
                "the minutes between the stamps of the newest and the oldest board",
                (_NY, _UN, _NEW),
                "minutes",
            ),
        ):
            for w in WINDOWS:
                out.append(
                    _feature(
                        f"{side}_{what}_{w}m",
                        f"{text}; {window.format(w=w)}; fewer boards than it needs "
                        "structurally undefined",
                        reasons,
                        transform=transform,
                        era_note=_ERA_LATE,
                    )
                )
        out.append(
            _feature(
                f"{side}_board_age_s",
                f"d minus the stamp of the {pool} board held at d, in seconds",
                (_NY,),
                transform="seconds",
            )
        )
        out.append(
            _feature(
                f"{side}_update_gap_s",
                f"d minus the stamp of the {pool} pool's last distinct update out by d (the newest "
                "board out by d whose prices differ from those of the pool's board before it by "
                "stamp; the first board is an update), in seconds",
                (_NY,),
                transform="seconds",
            )
        )
    for pool in XP_POOLS:
        official = XP_POOL[pool]
        if pool in TN_ONLY:
            inputs = (*_RUNNER_INPUTS, _TN[official])
            reasons, era = (_NY, _NP, _UN, _NEW), _ERA_TN
        elif pool in ("quinella", "bracket"):
            inputs = (*_RUNNER_INPUTS, "frame:pairs_board", "frame:card")
            reasons, era = (_NY, _NP, _UN), _ERA
        else:
            inputs, reasons, era = _RUNNER_INPUTS, (_NY, _NP, _UN), _ERA
        fit = f"the Harville maximum-likelihood fit of the {official} board's implied probabilities"
        texts = {
            "ln_implied_d": f"ln of the runner's strength from {fit}, the board held at d",
            "gap_t15": f"ln(implied / Win share) on the boards held at t15, implied from {fit}",
            "gap_d": f"ln(implied / Win share) on the boards held at d, implied from {fit}",
            "gap_change": f"xp_{pool}_gap_d - xp_{pool}_gap_t15",
            "gap_change_t5": f"xp_{pool}_gap_d - the gap on the boards held at t5, implied from "
            f"{fit}",
        }
        for w in WINDOWS:
            rule = (
                f"the pool's boards that are its as-of board at some instant of [s, d], s = "
                f"max(d - {w} min, T-15), each paired with the Win board as-of at its instant (s "
                "for the board out by s, else its out time)"
            )
            texts[f"gap_velocity_{w}m"] = (
                f"(gap on the newest board - gap on the oldest) / the minutes between those two "
                f"boards' stamps; {rule}; fewer than two boards structurally undefined"
            )
            texts[f"gap_elapsed_{w}m"] = f"the minutes between those two boards' stamps; {rule}"
        for what in _xp_names():
            elapsed = what.startswith("gap_elapsed")
            late = what == "gap_change_t5"
            kept = tuple(r for r in reasons if not (elapsed and r is _NP))
            out.append(
                _feature(
                    f"xp_{pool}_{what}",
                    texts[what],
                    (*kept, _NEW) if late else kept,
                    inputs=inputs,
                    transform="minutes" if elapsed else "ln ratio",
                    era_note=_ERA_LATE if late else era,
                )
            )
    return tuple(out)


FEATURES = _declarations()


# ---------------------------------------------------------------------------------------------
# Races
# ---------------------------------------------------------------------------------------------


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
    horse: np.ndarray  # per row, -1 unknown
    teamnave: np.ndarray  # per race: the race date is on or after TN_FIRST_DAY

    @property
    def count(self) -> int:
        return len(self.ids)

    def rows_of(self, r: int) -> np.ndarray:
        return self.order[self.starts[r] : self.starts[r + 1]]

    def runners(self) -> np.ndarray:
        return np.diff(self.starts)

    def times(self) -> np.ndarray:
        """R x G the grid points' times (open: _FAR, its board found apart)."""
        out = np.full((self.count, _G), _FAR, dtype=np.int64)
        known = self.post != _NAT
        for j, cp in enumerate(GRID):
            if cp in MINUTES:
                out[:, j] = np.where(known, self.post - MINUTES[cp] * _NS_MIN, _FAR)
            elif cp == "eve":
                out[:, j] = self.midnight
            elif cp == "morning":
                out[:, j] = self.midnight + _MORNING_NS
        return out


def _ns(values: object) -> np.ndarray:
    """Timestamps as int64 UTC nanoseconds, a missing one _NAT."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    utc = pd.to_datetime(series, utc=True)
    return utc.dt.tz_convert(None).to_numpy(dtype="datetime64[ns]").view("int64").copy()


def _num(values: object) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype="float64")


def _f32(values: np.ndarray) -> np.ndarray:
    """Prices at float32 precision (as `board_<cp>` stores them), widened back."""
    return np.asarray(values, dtype=np.float64).astype(np.float32).astype(np.float64)


def _day_of(race_ids: object) -> np.ndarray:
    """The race date text (YYYY-MM-DD) of each race_id, '' when it has none."""
    text = pd.Series(race_ids, dtype=object).astype(str).str.split(":").str[1]
    return text.fillna("").to_numpy(dtype=object)


def _races(rows: pd.DataFrame, decision: str) -> _Races:
    codes, ids = pd.factorize(rows["race_id"].astype(str).to_numpy())
    codes = codes.astype(np.int64)
    n_races = len(ids)
    post = np.full(n_races, _NAT, dtype=np.int64)
    np.maximum.at(post, codes, _ns(rows["post_utc"]))
    d = np.where(post != _NAT, post - _offset_ns(decision), _NAT)
    days = pd.to_datetime(pd.Series(_day_of(ids)), format="%Y-%m-%d", errors="coerce")
    midnight = days.dt.tz_localize(_TOKYO).dt.tz_convert("UTC")
    midnight = midnight.dt.tz_convert(None).to_numpy(dtype="datetime64[ns]").view("int64").copy()
    horse = _num(rows["horse_no"])
    horse_no = np.where(np.isfinite(horse) & (horse >= 0), horse, -1).astype(np.int64)
    order = np.lexsort((horse_no, codes))
    starts = np.searchsorted(codes[order], np.arange(n_races + 1))
    slot = np.full((n_races, max(int(horse_no.max(initial=0)) + 1, 19)), -1, dtype=np.int64)
    known = horse_no[order] >= 0
    first = np.ones(len(order), dtype=bool)  # a repeated horse_no keeps its first row
    race_of, horse_of = codes[order], horse_no[order]
    first[1:] = (race_of[1:] != race_of[:-1]) | (horse_of[1:] != horse_of[:-1])
    take = order[known & first]
    slot[codes[take], horse_no[take]] = take
    teamnave = _day_of(ids) >= TN_FIRST_DAY.isoformat()
    return _Races(pd.Index(ids), codes, post, d, midnight, order, starts, slot, horse_no, teamnave)


def _offset_ns(decision: str) -> int:
    """How long before post d is, in ns (3 or 10 min; at BET `bet_offset_s`, #1290)."""
    return int(decision_offset(decision).value)


def _take(values: np.ndarray, pos: np.ndarray, fill: object) -> np.ndarray:
    """`values[pos]`, `fill` where pos is -1."""
    pos = np.asarray(pos, dtype=np.int64)
    if len(values) == 0:
        return np.full(len(pos), fill)
    return np.where(pos >= 0, values[np.maximum(pos, 0)], fill)


def _first(*codes: np.ndarray) -> np.ndarray:
    """The first missing code among `codes`, else OK."""
    out = np.asarray(codes[0]).copy()
    for c in codes[1:]:
        out = np.where(out != OK, out, c)
    return out


# ---------------------------------------------------------------------------------------------
# Boards: captures in, one board per (race, pool, stamp) out
# ---------------------------------------------------------------------------------------------


@dataclass
class _Captures:
    """Combination rows of one carrier's captures: per row its race (the day's code), pool
    (POOLS index), stamp and capture (ns), legs (n x 3, -1 unused), odds and odds_hi (float32
    precision, NaN unpriced) and the time its board is out (ns)."""

    race: np.ndarray
    pool: np.ndarray
    stamp: np.ndarray
    capture: np.ndarray
    legs: np.ndarray
    odds: np.ndarray
    hi: np.ndarray
    out: np.ndarray

    @staticmethod
    def concat(parts: list[_Captures]) -> _Captures:
        if not parts:
            return _Captures(
                *(np.array([], dtype=np.int64) for _ in range(4)),
                np.zeros((0, 3), dtype=np.int64),
                np.array([], dtype=float),
                np.array([], dtype=float),
                np.array([], dtype=np.int64),
            )
        names = ("race", "pool", "stamp", "capture", "legs", "odds", "hi", "out")
        return _Captures(*(np.concatenate([getattr(p, n) for p in parts]) for n in names))

    def where(self, keep: np.ndarray) -> _Captures:
        names = ("race", "pool", "stamp", "capture", "legs", "odds", "hi", "out")
        return _Captures(*(getattr(self, n)[keep] for n in names))


@dataclass
class _Boards:
    """Boards (race, pool, stamp, out, quarantined) and their priced entries, sorted by (board,
    legs): e_board, e_legs (n x 3), e_odds, e_hi (NaN without a high end)."""

    race: np.ndarray
    pool: np.ndarray
    stamp: np.ndarray
    out: np.ndarray
    bad: np.ndarray
    e_board: np.ndarray
    e_legs: np.ndarray
    e_odds: np.ndarray
    e_hi: np.ndarray

    @property
    def size(self) -> int:
        return len(self.race)

    def entries(self) -> np.ndarray:
        """Board b's entries: [starts[b], starts[b + 1])."""
        return np.searchsorted(self.e_board, np.arange(self.size + 1))


def _merge_captures(c: _Captures, *, unpriced_conflicts: bool) -> _Boards:
    """One board per (race, pool, stamp) of `c`. With `unpriced_conflicts` (#1257, captures of
    one page) a combination in two states (prices or priced against unpriced) quarantines the
    board; without (one carrier's registrations of a board) only two prices do, and a combination
    any registration leaves unpriced is unpriced. The board is out at its rows' earliest out."""
    n = len(c.race)
    if n == 0:
        none = np.array([], dtype=np.int64)
        legs = np.zeros((0, 3), dtype=np.int64)
        prices = np.array([], dtype=float)
        return _Boards(none, none, none, none, none.astype(bool), none, legs, prices, prices)
    priced = np.isfinite(c.odds) & (c.odds > 0)
    keys = (~priced, c.legs[:, 2], c.legs[:, 1], c.legs[:, 0], c.stamp, c.pool, c.race)
    order = np.lexsort(keys)  # a combination's priced rows first
    race, pool, stamp = c.race[order], c.pool[order], c.stamp[order]
    legs, odds, hi, out, priced = (
        c.legs[order],
        c.odds[order],
        c.hi[order],
        c.out[order],
        priced[order],
    )
    new_board = np.ones(n, dtype=bool)
    new_board[1:] = (race[1:] != race[:-1]) | (pool[1:] != pool[:-1]) | (stamp[1:] != stamp[:-1])
    new_combo = new_board.copy()
    new_combo[1:] |= (legs[1:] != legs[:-1]).any(axis=1)
    o = np.where(priced, odds, -1.0)
    h = np.where(priced & np.isfinite(hi), hi, -1.0)
    clash = np.zeros(n, dtype=bool)
    clash[1:] = ~new_combo[1:] & ((o[1:] != o[:-1]) | (h[1:] != h[:-1]))
    if not unpriced_conflicts:
        clash[1:] &= priced[1:] & priced[:-1]
    board = np.cumsum(new_board) - 1
    bad = np.zeros(int(board[-1]) + 1, dtype=bool)
    bad[board[clash]] = True
    starts = np.flatnonzero(new_combo)
    if unpriced_conflicts:
        combo_priced = priced[starts]
    else:
        combo_priced = np.minimum.reduceat(priced.astype(np.int8), starts).astype(bool)
    take = starts[combo_priced]
    first = np.flatnonzero(new_board)
    return _Boards(
        race=race[first],
        pool=pool[first],
        stamp=stamp[first],
        out=np.minimum.reduceat(out, first),
        bad=bad,
        e_board=board[take],
        e_legs=legs[take],
        e_odds=odds[take],
        e_hi=hi[take],
    )


def _log_boards(c: _Captures) -> _Boards:
    """A logged race's boards from its captures (#1288, owner 2026-12-08): no quarantine across
    captures. One board per (race, pool, stamp) and capture that changes it (a capture is the rows
    of one fetch time, `c.out`), out at that fetch: each combination at its latest capture fetched
    by then (a combination a capture lacks keeps its earlier state, one it leaves unpriced is
    unpriced), so the board as-of t is the stamp's latest capture fetched by t. A capture repeating
    the board adds none, and a board without a priced combination is dropped. Only a stamp whose
    one capture prices a combination two ways (newer and older cannot be told apart) is
    quarantined, as #1257 does."""
    empty = _merge_captures(_Captures.concat([]), unpriced_conflicts=True)
    if len(c.race) == 0:
        return empty
    f = c.out
    priced = np.isfinite(c.odds) & (c.odds > 0)
    o = np.where(priced, c.odds, -1.0)
    h = np.where(priced & np.isfinite(c.hi), c.hi, -1.0)
    order = np.lexsort((h, o, f, c.legs[:, 2], c.legs[:, 1], c.legs[:, 0], c.stamp, c.pool, c.race))
    race, pool, stamp, legs = c.race[order], c.pool[order], c.stamp[order], c.legs[order]
    f, o, h, hi, priced = f[order], o[order], h[order], c.hi[order], priced[order]
    n = len(race)
    new_stamp = np.ones(n, dtype=bool)
    new_stamp[1:] = (race[1:] != race[:-1]) | (pool[1:] != pool[:-1]) | (stamp[1:] != stamp[:-1])
    new_combo = new_stamp.copy()
    new_combo[1:] |= (legs[1:] != legs[:-1]).any(axis=1)
    same_capture = np.zeros(n, dtype=bool)
    same_capture[1:] = ~new_combo[1:] & (f[1:] == f[:-1])
    differs = np.ones(n, dtype=bool)
    differs[1:] = (o[1:] != o[:-1]) | (h[1:] != h[:-1])
    sid = np.cumsum(new_stamp) - 1
    bad = np.zeros(int(sid[-1]) + 1, dtype=bool)
    bad[sid[same_capture & differs]] = True  # one capture, two states of a combination
    keep = ~same_capture & ~bad[sid]
    if not keep.any():
        return empty
    race, pool, stamp, legs = race[keep], pool[keep], stamp[keep], legs[keep]
    f, o, hi, priced, sid = f[keep], o[keep], hi[keep], priced[keep], sid[keep]
    new_combo, differs = new_combo[keep], differs[keep]
    changed = new_combo | differs  # a row giving its combination a new state
    # captures (stamp, fetch), in order; the ones changing a combination are the boards
    by_capture = np.lexsort((f, sid))
    fresh = np.ones(len(sid), dtype=bool)
    fresh[1:] = (sid[by_capture][1:] != sid[by_capture][:-1]) | (
        f[by_capture][1:] != f[by_capture][:-1]
    )
    capture = np.empty(len(sid), dtype=np.int64)
    capture[by_capture] = np.cumsum(fresh) - 1
    is_board = np.zeros(int(capture.max()) + 1, dtype=bool)
    is_board[capture[changed]] = True
    board_of = np.cumsum(is_board) - 1  # a changing capture's board
    nb = int(is_board.sum())
    head = by_capture[fresh][is_board]  # a row of each board's capture
    last = np.zeros(int(sid.max()) + 1, dtype=np.int64)
    np.maximum.at(last, sid[head], np.arange(nb))  # each stamp's last board
    # each changing row holds from its board to the board before its combination's next change
    rows = np.flatnonzero(changed)
    first = board_of[capture[rows]]
    nxt = np.empty(len(rows), dtype=np.int64)
    nxt[:-1] = first[1:] - 1
    nxt[-1] = last[sid[rows[-1]]]
    ends_combo = np.ones(len(rows), dtype=bool)
    ends_combo[:-1] = new_combo[rows[1:]]
    nxt = np.where(ends_combo, last[sid[rows]], nxt)
    span = nxt - first + 1
    rows_e = np.repeat(rows, span)
    board_e = (
        np.repeat(first, span)
        + np.arange(int(span.sum()))
        - np.repeat(np.cumsum(span) - span, span)
    )
    priced_e = priced[rows_e]
    rows_e, board_e = rows_e[priced_e], board_e[priced_e]
    has = np.bincount(board_e, minlength=nb) > 0
    new_id = np.cumsum(has) - 1
    board_e = new_id[board_e]
    ent = np.lexsort((legs[rows_e, 2], legs[rows_e, 1], legs[rows_e, 0], board_e))
    rows_e, board_e = rows_e[ent], board_e[ent]
    head = head[has]
    return _Boards(
        race=race[head],
        pool=pool[head],
        stamp=stamp[head],
        out=f[head],
        bad=np.zeros(len(head), dtype=bool),
        e_board=board_e,
        e_legs=legs[rows_e],
        e_odds=o[rows_e],
        e_hi=hi[rows_e],
    )


def _concat_boards(sets: list[_Boards]) -> tuple[_Boards, np.ndarray]:
    """The boards of `sets` one after another (entries re-pointed) and each board's set."""
    offsets = np.cumsum([0, *(s.size for s in sets)])
    joined = _Boards(
        *(np.concatenate([getattr(s, n) for s in sets]) for n in ("race", "pool", "stamp", "out")),
        np.concatenate([s.bad for s in sets]),
        np.concatenate([s.e_board + o for s, o in zip(sets, offsets[:-1], strict=True)]),
        np.concatenate([s.e_legs for s in sets]),
        np.concatenate([s.e_odds for s in sets]),
        np.concatenate([s.e_hi for s in sets]),
    )
    carrier = np.repeat(np.arange(len(sets)), [s.size for s in sets])
    return joined, carrier


def _stream(sets: list[_Boards]) -> _Boards:
    """The carriers' boards as one stream: a stamp several carriers hold is one board when they
    price the same combinations at equal prices, else quarantined (as is a stamp a carrier's own
    captures quarantine); quarantined and unpriced boards are dropped, the rest kept with their
    entries."""
    joined, carrier = _concat_boards(sets)
    nb = joined.size
    if nb == 0:
        return joined
    order = np.lexsort((carrier, joined.stamp, joined.pool, joined.race))
    r, p, s = joined.race[order], joined.pool[order], joined.stamp[order]
    new = np.ones(nb, dtype=bool)
    new[1:] = (r[1:] != r[:-1]) | (p[1:] != p[:-1]) | (s[1:] != s[:-1])
    group = np.empty(nb, dtype=np.int64)
    group[order] = np.cumsum(new) - 1
    n_groups = int(group.max()) + 1
    size = np.bincount(group, minlength=n_groups)
    bad = np.zeros(n_groups, dtype=bool)
    np.logical_or.at(bad, group, joined.bad)
    shared = size[group] > 1
    if shared.any():
        # compare the shared boards' entries: each (group, legs) once per carrier, equal prices
        e = np.flatnonzero(shared[joined.e_board])
        eg = group[joined.e_board[e]]
        legs = joined.e_legs[e]
        o = joined.e_odds[e]
        h = np.where(np.isfinite(joined.e_hi[e]), joined.e_hi[e], -1.0)
        k = np.lexsort((carrier[joined.e_board[e]], legs[:, 2], legs[:, 1], legs[:, 0], eg))
        eg, legs, o, h = eg[k], legs[k], o[k], h[k]
        start = np.ones(len(eg), dtype=bool)
        start[1:] = (eg[1:] != eg[:-1]) | (legs[1:] != legs[:-1]).any(axis=1)
        combo = np.cumsum(start) - 1
        count = np.bincount(combo)
        first = np.flatnonzero(start)
        differs = np.zeros(len(eg), dtype=bool)
        differs[1:] = ~start[1:] & ((o[1:] != o[:-1]) | (h[1:] != h[:-1]))
        bad[eg[first[count != size[eg[first]]]]] = True  # a combination one carrier lacks
        bad[eg[differs]] = True
    keep_first = np.zeros(nb, dtype=bool)
    keep_first[order[new]] = True  # each group's first carrier holds the board's entries
    priced = np.bincount(joined.e_board, minlength=nb) > 0
    keep = keep_first & ~bad[group] & priced
    new_id = np.full(nb, -1, dtype=np.int64)
    new_id[keep] = np.arange(int(keep.sum()))
    e_keep = keep[joined.e_board]
    out = _Boards(
        joined.race[keep],
        joined.pool[keep],
        joined.stamp[keep],
        joined.out[keep],
        np.zeros(int(keep.sum()), dtype=bool),
        new_id[joined.e_board[e_keep]],
        joined.e_legs[e_keep],
        joined.e_odds[e_keep],
        joined.e_hi[e_keep],
    )
    resort = np.lexsort((out.e_legs[:, 2], out.e_legs[:, 1], out.e_legs[:, 0], out.e_board))
    out.e_board, out.e_legs = out.e_board[resort], out.e_legs[resort]
    out.e_odds, out.e_hi = out.e_odds[resort], out.e_hi[resort]
    return out


# ---------------------------------------------------------------------------------------------
# Combinations
# ---------------------------------------------------------------------------------------------


def _legs_of(texts: list[str]) -> np.ndarray:
    """Per text 'a', 'a,b' or 'a,b,c' (positive numbers, any separator) its numbers, -1 unused or
    unreadable (n x 3)."""
    found = (
        pd.Series(texts, dtype=object)
        .astype(str)
        .str.extract(r"^\s*(\d+)(?:\D+(\d+))?(?:\D+(\d+))?\s*$")
    )
    numbers = found.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float).reshape(-1, 3)
    return np.where(np.isfinite(numbers) & (numbers > 0), numbers, -1).astype(np.int64)


def _normalised(pool: np.ndarray, legs: np.ndarray, races: _Races, race: np.ndarray) -> np.ndarray:
    """Per row whether its legs are a readable combination of its pool (horses on the race's card;
    Bracket Quinella brackets), and `legs` put in each pool's order in place (sorted but for
    Exacta)."""
    n_legs = np.array([_LEGS[p] for p in POOLS])[pool]
    ok = (race >= 0) & np.all((legs >= 1) == (np.arange(3)[None, :] < n_legs[:, None]), axis=1)
    bracket = pool == POOLS.index("BRACKET_QUINELLA")
    pair = ok & (n_legs == 2) & (pool != POOLS.index("FORECAST"))
    a, b = legs[pair, 0], legs[pair, 1]
    legs[pair, 0], legs[pair, 1] = np.minimum(a, b), np.maximum(a, b)
    three = ok & (n_legs == 3)
    legs[three] = np.sort(legs[three], axis=1)
    two_differ = legs[:, 0] != legs[:, 1]
    distinct = np.where(n_legs == 2, two_differ, two_differ & (legs[:, 1] != legs[:, 2]))
    ok &= (n_legs == 1) | distinct | bracket
    width = races.slot.shape[1]
    for i in range(3):
        leg = legs[:, i]
        row = races.slot[np.maximum(race, 0), np.clip(leg, 0, width - 1)]
        ok &= bracket | (leg < 1) | ((leg < width) & (row >= 0))
    return ok


# ---------------------------------------------------------------------------------------------
# Our logs
# ---------------------------------------------------------------------------------------------

_LOG_COLUMNS = [
    "race_id",
    "pool",
    "combination",
    "snapshot_utc",
    "fetched_utc",
    "source_update_utc",
    "odds",
    "odds_hi",
    "status_raw",
]


def _log_captures(logs: pd.DataFrame, races: _Races) -> tuple[_Captures, np.ndarray]:
    """The captures of the races whose log rows carry fetch times, as of each race's d, and per
    race whether it is one of them (on all its rows: a race whose rows all come after d is logged,
    with no board at d). A logged board is one (race, pool, page clock floored to the minute), out
    at the earliest fetch of its captures (`fetched_utc`, else `snapshot_utc`); only the rows
    fetched by d are captures, so a later fetch changes nothing at d (`_log_boards`). A row
    without a page clock (the final board) or a pool total makes no board."""
    logged = np.zeros(races.count, dtype=bool)
    if logs is None or len(logs) == 0 or races.count == 0:
        return _Captures.concat([]), logged
    race_codes, race_ids = pd.factorize(logs["race_id"].astype(str), use_na_sentinel=True)
    race = races.ids.get_indexer(race_ids)[race_codes]
    race = np.where(race_codes >= 0, race, -1)
    pool_codes, pool_names = pd.factorize(logs["pool"].astype(str))
    pool = np.array([POOLS.index(p) if p in POOLS else -1 for p in pool_names])[pool_codes]
    combo_codes, combo_names = pd.factorize(logs["combination"].astype(str))
    total = np.array([c == POOL_TOTAL for c in combo_names], dtype=bool)[combo_codes]
    fetched = _ns(logs["fetched_utc"])
    keep = (race >= 0) & (pool >= 0) & ~total
    hit = keep & (fetched != _NAT)
    logged[np.unique(race[hit])] = True
    clock = _ns(logs["source_update_utc"])
    snapshot = _ns(logs["snapshot_utc"])
    seen = np.where(fetched != _NAT, fetched, snapshot)
    by_d = (seen != _NAT) & (seen <= races.d[np.maximum(race, 0)])
    keep &= logged[np.maximum(race, 0)] & (clock != _NAT) & by_d
    if not keep.any():
        return _Captures.concat([]), logged
    idx = np.flatnonzero(keep)
    race, pool = race[idx], pool[idx]
    stamp = clock[idx] // _NS_MIN * _NS_MIN
    snapshot, seen = snapshot[idx], seen[idx]
    legs = _legs_of(list(combo_names))[combo_codes[idx]].copy()
    ok = _normalised(pool, legs, races, race)
    scratched = is_scratch(logs["status_raw"].iloc[idx]).to_numpy()
    odds = np.where(scratched, np.nan, _f32(_num(logs["odds"].iloc[idx])))
    hi = np.where(scratched, np.nan, _f32(_num(logs["odds_hi"].iloc[idx])))
    captures = _Captures(race, pool, stamp, snapshot, legs, odds, hi, seen)
    return captures.where(ok), logged


def _log_path(day: date) -> Path:
    return paths.data_dir() / "processed" / "jra" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def _read_log(day: date) -> pd.DataFrame | None:
    """The day's compacted log (its columns the concept reads), None without one; never opened
    for a holdout day."""
    if holdout.is_holdout_day(COUNTRY, day):
        return None
    path = _log_path(day)
    if not path.is_file():
        return None
    add_input(path)
    wanted = [("pool", "in", list(POOLS))]  # a pool the concept has no feature on is never read
    return pq.read_table(path, columns=_LOG_COLUMNS, filters=wanted).to_pandas()


# ---------------------------------------------------------------------------------------------
# The carriers: JRA-VAN grid blocks and pairs, Team-Nave's store table
# ---------------------------------------------------------------------------------------------


_Lags = dict[int, tuple[int, ...]]  # pool index -> its lag (ns) per band of LAG_BANDS
_BAND_EDGES_NS = np.array([20, 6, 2], dtype=np.int64) * _NS_MIN  # availability.lag_band's edges


def _lags() -> _Lags:
    """Each pool's lag (ns) per time-to-post band (`board.availability.LAG_BANDS`, #1300) of the
    logger lag model: the pool's `bands` in a versioned file, else its one lag for every band;
    #791's and Team-Nave's lag files are never read."""
    path = paths.reports_dir() / LOGGER_LAG_FILE
    lags = {}
    for p in POOLS:
        lag = load_board_lag(path, pool=p)
        bands = dict.fromkeys(LAG_BANDS, lag.lag_s) if lag.bands is None else lag.bands
        each = [bands[b] for b in LAG_BANDS]
        lags[POOLS.index(p)] = tuple(s * _NS_S for s in each)
    add_input(path)
    return lags


def _out(stamp: np.ndarray, pool: np.ndarray, post: np.ndarray, lags: _Lags) -> np.ndarray:
    """When each carried board is out: its stamp + its pool's lag for the band of its stamp's
    minutes to `post` (`availability.lag_band`; a race without a post takes the outermost band)."""
    lag = np.array([lags[p] for p in range(_NPOOL)], dtype=np.int64)
    known = (post != _NAT) & (stamp != _NAT)
    ahead = np.where(known, post - np.where(known, stamp, 0), np.iinfo(np.int64).max)
    band = (ahead[:, None] <= _BAND_EDGES_NS[None, :]).sum(axis=1)  # 0 pre_t20 .. 3 t2_close
    return np.where(stamp != _NAT, stamp + lag[pool, band], _NAT)


_BOARD_COLUMNS = (
    "stamp_utc",
    "win_odds",
    "place_lo",
    "place_hi",
    "win_avail_utc",
    "place_stamp_utc",
)


@dataclass
class _JvYear:
    """JRA-VAN's Win and Place boards per grid block (CHECKPOINTS order), aligned to the year's
    spine rows: per block the Win stamp (_NAT without a Win board), the Place stamp and the
    odds."""

    win_stamp: list[np.ndarray]
    place_stamp: list[np.ndarray]
    win: list[np.ndarray]
    place_lo: list[np.ndarray]
    place_hi: list[np.ndarray]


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


def _read_jv(year: int, index: pd.MultiIndex) -> _JvYear:
    jv = _JvYear([], [], [], [], [])
    for cp in CHECKPOINTS:
        block = f"board_{cp}"
        columns = [f"{block}_{c}" for c in _BOARD_COLUMNS] + [f"has_{block}"]
        frame = _read_block(block, year, columns, index)
        has = _num(frame[f"has_{block}"]) == 1
        win = has & (_ns(frame[f"{block}_win_avail_utc"]) != _NAT)
        jv.win_stamp.append(np.where(win, _ns(frame[f"{block}_stamp_utc"]), _NAT))
        jv.place_stamp.append(np.where(has, _ns(frame[f"{block}_place_stamp_utc"]), _NAT))
        jv.win.append(_f32(_num(frame[f"{block}_win_odds"])))
        jv.place_lo.append(_f32(_num(frame[f"{block}_place_lo"])))
        jv.place_hi.append(_f32(_num(frame[f"{block}_place_hi"])))
    return jv


def _jv_captures(
    jv: _JvYear, idx: np.ndarray, races: _Races, carried: np.ndarray, lags: _Lags
) -> _Captures:
    """JRA-VAN's Win and Place registrations of the day's rows `idx` (the day's row order), for
    the carried races; one capture per grid block."""
    rows = np.arange(len(idx))
    race = races.code
    owner = races.slot[race, np.clip(races.horse, 0, races.slot.shape[1] - 1)] == rows
    use = owner & (races.horse >= 1) & carried[race]
    parts = []
    for j in range(len(CHECKPOINTS)):
        for pool, stamps, odds, hi in (
            (_WIN, jv.win_stamp[j][idx], jv.win[j][idx], np.full(len(idx), np.nan)),
            (_PLACE, jv.place_stamp[j][idx], jv.place_lo[j][idx], jv.place_hi[j][idx]),
        ):
            ok = use & (stamps != _NAT)
            k = int(ok.sum())
            if not k:
                continue
            legs = np.full((k, 3), -1, dtype=np.int64)
            legs[:, 0] = races.horse[ok]
            pools = np.full(k, pool, dtype=np.int64)
            parts.append(
                _Captures(
                    race[ok],
                    pools,
                    stamps[ok],
                    np.full(k, j, dtype=np.int64),
                    legs,
                    odds[ok],
                    hi[ok],
                    _out(stamps[ok], pools, races.post[race[ok]], lags),
                )
            )
    return _Captures.concat(parts)


@dataclass
class _Pairs:
    """A month of `pairs_board`: per row its race_id (categorical), pool, legs, stamp, checkpoint
    and odds."""

    race_id: pd.Categorical
    pool: np.ndarray
    legs: np.ndarray
    stamp: np.ndarray
    checkpoint: np.ndarray
    odds: np.ndarray


def _read_pairs(year: int, month: int) -> _Pairs | None:
    path = frame_dir() / "pairs" / "pairs_board" / f"{year}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: `horsetrack japan frame build --year {year} --block pairs_board`"
        )
    add_input(path)
    low = f"jra:{year:04d}-{month:02d}"
    high = f"jra:{year:04d}-{month + 1:02d}" if month < 12 else f"jra:{year + 1:04d}"
    where = (ds.field("race_id") >= low) & (ds.field("race_id") < high)
    text = ["race_id", "pool", "pair", "checkpoint"]  # read as categories, never per-row text
    columns = [*text, "stamp_utc", "odds"]
    table = pq.read_table(path, columns=columns, filters=where, read_dictionary=text)
    if table.num_rows == 0:
        return None
    frame = table.to_pandas()
    pool_cat = frame["pool"].astype("category")
    pools = np.array([POOLS.index(p) if p in POOLS else -1 for p in pool_cat.cat.categories])
    pool = np.where(pool_cat.cat.codes.to_numpy() >= 0, pools[pool_cat.cat.codes.to_numpy()], -1)
    pair_cat = frame["pair"].astype("category")
    legs = _legs_of([*map(str, pair_cat.cat.categories), ""])[pair_cat.cat.codes.to_numpy()]
    cp_cat = frame["checkpoint"].astype("category")
    cps = np.array(
        [CHECKPOINTS.index(c) if c in CHECKPOINTS else -1 for c in cp_cat.cat.categories]
    )
    checkpoint = np.where(cp_cat.cat.codes.to_numpy() >= 0, cps[cp_cat.cat.codes.to_numpy()], -1)
    keep = np.isin(pool, [POOLS.index("QUINELLA"), POOLS.index("BRACKET_QUINELLA")])
    keep &= checkpoint >= 0
    stamp = _ns(frame["stamp_utc"])
    keep &= stamp != _NAT
    return _Pairs(
        pd.Categorical(frame["race_id"].astype(str))[keep],
        pool[keep],
        legs[keep],
        stamp[keep],
        checkpoint[keep],
        _f32(_num(frame["odds"]))[keep],
    )


def _pair_captures(
    pairs: _Pairs | None, races: _Races, carried: np.ndarray, lags: _Lags
) -> _Captures:
    if pairs is None:
        return _Captures.concat([])
    categories = pd.Index(pairs.race_id.categories.astype(str))
    race = races.ids.get_indexer(categories)[pairs.race_id.codes]
    race = np.where(pairs.race_id.codes >= 0, race, -1)
    keep = race >= 0
    keep[keep] &= carried[race[keep]]
    if not keep.any():
        return _Captures.concat([])
    race, pool, legs = race[keep], pairs.pool[keep], pairs.legs[keep].copy()
    ok = _normalised(pool, legs, races, race)
    stamp = pairs.stamp[keep]
    captures = _Captures(
        race,
        pool,
        stamp,
        pairs.checkpoint[keep],
        legs,
        pairs.odds[keep],
        np.full(len(race), np.nan),
        _out(stamp, pool, races.post[race], lags),
    )
    return captures.where(ok)


def _tn_captures(
    year: int, day: date, races: _Races, carried: np.ndarray, lags: _Lags
) -> _Captures:
    """Team-Nave's captures of the day's carried races, every kind of TN_KINDS (one capture per
    poll, `seq`); the exotic kinds keep their boards from post - EXOTIC_KEEP_MIN on and the latest
    one before that the stream keeps (t15, the windows and d lie from T-15 on, when every older
    board is out, so the selection there is the unpruned one)."""
    if day < TN_FIRST_DAY or not carried.any():
        return _Captures.concat([])
    where = (ds.field("race_date") == pa.scalar(day, pa.date32())) & ds.field(
        "stamp_utc"
    ).is_valid()
    parts = []
    for kind, official in TN_KINDS.items():
        table = read_year(
            f"{tn_tables.TABLE}/{kind}/{year:04d}",
            columns=["race_id", "seq", "stamp_utc", "combination", "odds", "odds_hi", "scratched"],
            year=year,
            source=tn_tables.SOURCE,
            touches_price=True,
            where=where,
        )
        if table.num_rows == 0:
            continue
        race_id = pc.dictionary_encode(table.column("race_id")).combine_chunks()
        known = races.ids.get_indexer(race_id.dictionary.to_pylist())
        race = known[race_id.indices.to_numpy(zero_copy_only=False)]
        keep = race >= 0
        keep[keep] &= carried[race[keep]]
        if not keep.any():
            continue
        combo = pc.dictionary_encode(table.column("combination")).combine_chunks()
        legs = _legs_of(combo.dictionary.to_pylist())[combo.indices.to_numpy(zero_copy_only=False)]
        ns = table.column("stamp_utc").cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64())
        stamp = ns.to_numpy(zero_copy_only=False).astype(np.int64)
        idx = np.flatnonzero(keep)
        race, legs, stamp = race[idx], legs[idx].copy(), stamp[idx]
        pool = np.full(len(idx), POOLS.index(official), dtype=np.int64)
        ok = _normalised(pool, legs, races, race)
        scratched = table.column("scratched").to_numpy(zero_copy_only=False)[idx]
        scratched = pd.Series(scratched).fillna(False).astype(bool).to_numpy()
        odds = table.column("odds").to_numpy(zero_copy_only=False)[idx].astype(float)
        hi = table.column("odds_hi").to_numpy(zero_copy_only=False)[idx].astype(float)
        odds = np.where(scratched, np.nan, _f32(odds))
        hi = np.where(scratched, np.nan, _f32(hi))
        seq = table.column("seq").to_numpy(zero_copy_only=False)[idx].astype(np.int64)
        captures = _Captures(
            race, pool, stamp, seq, legs, odds, hi, _out(stamp, pool, races.post[race], lags)
        )
        captures = captures.where(ok)
        if official not in ("WIN", "PLACE"):
            captures = captures.where(_recent(captures, races))
        parts.append(captures)
    return _Captures.concat(parts)


def _recent(c: _Captures, races: _Races) -> np.ndarray:
    """The rows (of one pool) stamped from post - EXOTIC_KEEP_MIN on, and the rows of each race's
    latest stamp before that whose board the stream keeps: priced and not quarantined (a
    quarantined one gives way to the stamp before it)."""
    cutoff = np.where(races.post != _NAT, races.post - EXOTIC_KEEP_MIN * _NS_MIN, _FAR)[c.race]
    late = c.stamp >= cutoff
    keep = late.copy()
    left = ~late & np.isfinite(c.odds) & (c.odds > 0)  # priced rows of the stamps still to try
    while left.any():
        latest = np.full(races.count, _NAT, dtype=np.int64)
        np.maximum.at(latest, c.race[left], c.stamp[left])
        tried = ~late & (c.stamp == latest[c.race])
        boards = _merge_captures(c.where(tried), unpriced_conflicts=True)
        bad = np.zeros(races.count, dtype=bool)
        bad[boards.race[boards.bad]] = True
        keep |= tried & ~bad[c.race]
        left &= bad[c.race] & (c.stamp < latest[c.race])
    return keep


# ---------------------------------------------------------------------------------------------
# Selection: the as-of board of a pool at any instant
# ---------------------------------------------------------------------------------------------


class _Selection:
    """The stream's records per (race, pool): in order of coming out, the boards that become the
    as-of board (a stamp no earlier than every board out before: a later stamp, or a logged
    stamp's later capture, #1288); as-of(t) is the last record out by t. Records have
    non-decreasing stamps and strictly increasing out times."""

    def __init__(self, s: _Boards, races: _Races) -> None:
        self.s = s
        self.races = races
        g = s.race * _NPOOL + s.pool
        order = np.lexsort((s.stamp, s.out, g))
        g_o, out_o, st_o = g[order], s.out[order], s.stamp[order]
        if len(order):
            top = pd.Series(st_o).groupby(g_o).cummax().to_numpy()
        else:
            top = st_o
        start = np.ones(len(order), dtype=bool)
        start[1:] = g_o[1:] != g_o[:-1]
        before = np.empty_like(top)
        before[:1] = _NAT
        before[1:] = top[:-1]
        record = np.flatnonzero(start | (st_o >= before))
        rg, rout = g_o[record], out_o[record]
        last = np.ones(len(record), dtype=bool)  # boards out at one instant: the latest stamp
        last[:-1] = (rg[1:] != rg[:-1]) | (rout[1:] != rout[:-1])
        record = record[last]
        self.g = g_o[record]
        self.out = out_o[record]
        self.stamp = st_o[record]
        self.board_ids = order[record]

    def find(self, race: np.ndarray, pool: int, t: np.ndarray) -> np.ndarray:
        """Per query the position of the last record of (race, pool) out by t, -1 none."""
        race, t = np.asarray(race, dtype=np.int64), np.asarray(t, dtype=np.int64)
        n = len(self.g)
        if n == 0 or len(race) == 0:
            return np.full(len(race), -1, dtype=np.int64)
        q = race * _NPOOL + pool
        rank = np.unique(np.concatenate([self.out, t]), return_inverse=True)[1]
        m = int(rank.max()) + 1
        rk = self.g * m + rank[:n]
        qk = q * m + rank[n:]
        pos = np.searchsorted(rk, qk, side="right") - 1
        ok = (pos >= 0) & (race >= 0) & (t != _NAT)
        ok[ok] &= self.g[pos[ok]] == q[ok]
        return np.where(ok, pos, -1)

    def first(self, race: np.ndarray, pool: int) -> np.ndarray:
        """Per race the position of the first record of (race, pool), -1 none."""
        q = np.asarray(race, dtype=np.int64) * _NPOOL + pool
        pos = np.searchsorted(self.g, q, side="left")
        ok = pos < len(self.g)
        ok[ok] &= self.g[pos[ok]] == q[ok]
        return np.where(ok, pos, -1)

    def board(self, pos: np.ndarray) -> np.ndarray:
        """The boards at record positions `pos` (-1: none)."""
        return _take(self.board_ids, pos, -1)

    def at(self, pool: int, t: np.ndarray) -> np.ndarray:
        """Per race its pool's board as-of t (per race), -1 none."""
        return self.board(self.find(np.arange(self.races.count), pool, t))

    def opening(self, pool: int) -> np.ndarray:
        """Per race its pool's first board by stamp among those out by d (a logged stamp: its
        latest capture fetched by d), -1 none."""
        out = np.full(self.races.count, -1, dtype=np.int64)
        s = self.s
        d = self.races.d[s.race] if s.size else np.array([], dtype=np.int64)
        idx = np.flatnonzero((s.pool == pool) & (d != _NAT) & (s.out <= d))
        if len(idx):
            idx = idx[np.lexsort((-s.out[idx], s.stamp[idx], s.race[idx]))]
            head = np.ones(len(idx), dtype=bool)
            head[1:] = s.race[idx][1:] != s.race[idx][:-1]
            out[s.race[idx[head]]] = idx[head]
        return out


@dataclass
class _Window:
    """Per race a pool's boards in a window [s, d]: their count and record positions (oldest,
    newest three, -1 where fewer), the start s and whether the oldest is the board out by s."""

    count: np.ndarray
    oldest: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    s3: np.ndarray
    s: np.ndarray
    at_s: np.ndarray


def _window(sel: _Selection, pool: int, minutes: int) -> _Window:
    races = sel.races
    r = np.arange(races.count)
    d = races.d
    known = d != _NAT
    late = np.where(known, races.post - LATE_FROM_MIN * _NS_MIN, _NAT)
    s = np.where(known, np.maximum(d - minutes * _NS_MIN, late), _NAT)
    pos_d = sel.find(r, pool, d)
    pos_s = sel.find(r, pool, s)
    oldest = np.where(pos_s >= 0, pos_s, sel.first(r, pool))
    oldest = np.where(pos_d >= 0, oldest, -1)
    count = np.where(pos_d >= 0, pos_d - oldest + 1, 0)
    return _Window(
        count,
        oldest,
        np.where(count >= 3, pos_d - 2, -1),
        np.where(count >= 2, pos_d - 1, -1),
        pos_d,
        s,
        (pos_s >= 0) & (pos_d >= 0),
    )


def _update_window(sel: _Selection, pool: int, minutes: int, update: np.ndarray) -> _Window:
    """`_window` on the pool's distinct updates (#1291): a record that is not an update (`update`
    per board, `_updates`) is a carried board and is not used; the board out by s, when carried,
    stands for the update it repeats (the last update record before it), each at its own stamp.
    A logged stamp's boards (#1288) are taken as used: the oldest as-of s (else at its out time),
    the newest as-of d, the ones between at their out time."""
    win = _window(sel, pool, minutes)
    n = len(sel.g)
    if n == 0:
        return win
    changed = update[sel.board_ids]
    start = np.ones(n, dtype=bool)
    start[1:] = sel.g[1:] != sel.g[:-1]
    run = start.copy()  # the records of one stamp (a logged stamp's later captures)
    run[1:] |= sel.stamp[1:] != sel.stamp[:-1]
    run_end = np.append(np.flatnonzero(run)[1:] - 1, n - 1)[np.cumsum(run) - 1]
    head = np.maximum.accumulate(np.where(start, np.arange(n), 0))  # its group's first record
    last = np.where(changed, np.arange(n), -1)
    last = np.maximum.accumulate(last)  # the last update record at or before each
    last = np.where(last >= head, last, -1)
    before = np.full(n, -1, dtype=np.int64)  # the last update record strictly before each
    before[1:] = np.where(start[1:], -1, last[:-1])
    seen = np.cumsum(changed)  # update records up to each, inclusive (across groups)
    pos_d, oldest = win.s3, win.oldest
    has = pos_d >= 0
    o = np.maximum(oldest, 0)
    first = np.where(last[o] >= 0, last[o], o)  # a carried board out by s: the update it repeats
    first = np.where(has, first, -1)
    count = np.where(has, seen[np.maximum(pos_d, 0)] - seen[o] + 1, 0)
    newest = np.where(has, np.maximum(last[np.maximum(pos_d, 0)], first), -1)
    s2 = np.where(count >= 2, np.maximum(before[np.maximum(newest, 0)], first), -1)
    s1 = np.where(count >= 3, np.maximum(before[np.maximum(s2, 0)], first), -1)
    # an update's stamp as used: its latest record by o (the oldest) or by d (the newest)
    oldest = np.where(has, np.minimum(run_end[np.maximum(first, 0)], o), -1)
    s1 = np.where((s1 >= 0) & (s1 == first), oldest, s1)
    s2 = np.where((s2 >= 0) & (s2 == first), oldest, s2)
    newest = np.where(has, np.minimum(run_end[np.maximum(newest, 0)], np.maximum(pos_d, 0)), -1)
    return _Window(count, oldest, s1, s2, newest, win.s, win.at_s)


def _updates(s: _Boards, races: _Races, pool: int) -> np.ndarray:
    """Per board whether it is one of the pool's distinct updates out by d (#1290): of the pool's
    boards out by d, by stamp, one whose priced combinations or prices differ from the board before
    it (the first board is an update); False for every other board. A logged stamp's boards
    (#1288: one per capture that changes it) are compared as used: its first capture, at its out
    time, against the stamp before as-of then (its latest capture fetched by that time, else its
    first); its later captures are never updates, so a stamp counts once."""
    flag = np.zeros(s.size, dtype=bool)
    d = races.d[s.race] if s.size else np.array([], dtype=np.int64)
    idx = np.flatnonzero((s.pool == pool) & (d != _NAT) & (s.out <= d))
    if not len(idx):
        return flag
    idx = idx[np.lexsort((s.out[idx], s.stamp[idx], s.race[idx]))]
    race, stamp, out = s.race[idx], s.stamp[idx], s.out[idx]
    new_stamp = np.ones(len(idx), dtype=bool)
    new_stamp[1:] = (race[1:] != race[:-1]) | (stamp[1:] != stamp[:-1])
    heads = np.flatnonzero(new_stamp)  # each stamp's first board
    group = np.cumsum(new_stamp) - 1
    rank = np.unique(out, return_inverse=True)[1].reshape(-1)
    key = group * (int(rank.max()) + 2) + rank
    changed = np.ones(len(heads), dtype=bool)
    pair = np.flatnonzero(race[heads[1:]] == race[heads[:-1]]) + 1  # heads with a stamp before
    if len(pair):
        b_pos = heads[pair]
        # the stamp before: its last board out by b's out time, else its first
        a_pos = np.searchsorted(key, key[b_pos] - (int(rank.max()) + 2), side="right") - 1
        a_pos = np.maximum(a_pos, heads[pair - 1])
        a, b = idx[a_pos], idx[b_pos]
        starts = s.entries()
        n_a, n_b = starts[a + 1] - starts[a], starts[b + 1] - starts[b]
        differs = n_a != n_b
        same_n = np.flatnonzero(~differs)
        n = n_a[same_n]
        offset = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        ea = np.repeat(starts[a[same_n]], n) + offset
        eb = np.repeat(starts[b[same_n]], n) + offset

        def unequal(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return ~((x == y) | (np.isnan(x) & np.isnan(y)))

        entry = (
            (s.e_legs[ea] != s.e_legs[eb]).any(axis=1)
            | unequal(s.e_odds[ea], s.e_odds[eb])
            | unequal(s.e_hi[ea], s.e_hi[eb])
        )
        moved = np.zeros(len(same_n), dtype=bool)
        np.logical_or.at(moved, np.repeat(np.arange(len(same_n)), n), entry)
        differs[same_n] = moved
        changed[pair] = differs
    flag[idx[heads[changed]]] = True
    return flag


def _last_update(s: _Boards, races: _Races, update: np.ndarray) -> np.ndarray:
    """Per race the stamp of its newest distinct update out by d (`update`, `_updates`); _NAT
    without a board out by d."""
    out = np.full(races.count, _NAT, dtype=np.int64)
    keep = np.flatnonzero(update)
    np.maximum.at(out, s.race[keep], s.stamp[keep])
    return out


# ---------------------------------------------------------------------------------------------
# Shares on Win and Place boards
# ---------------------------------------------------------------------------------------------


class _Shares:
    """ln q and rank of each entry of the stream's Win and Place boards, looked up by (board,
    horse number)."""

    def __init__(self, s: _Boards) -> None:
        runner = np.isin(s.pool[s.e_board], [_WIN, _PLACE]) if s.size else np.zeros(0, dtype=bool)
        self.key = s.e_board * _H + np.clip(s.e_legs[:, 0], 0, _H - 1)
        inv = np.where(runner, 1.0 / np.where(runner, s.e_odds, 1.0), 0.0)
        total = np.bincount(s.e_board, weights=inv, minlength=s.size)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ln = np.where(
                runner, np.log(inv / np.where(runner, total[s.e_board], 1.0)), np.nan
            )
        rank = np.full(len(s.e_board), np.nan)
        if runner.any():
            q = pd.Series(self.ln[runner])
            rank[runner] = q.groupby(s.e_board[runner]).rank(method="min", ascending=False)
        self.rank = rank

    def find(self, board: np.ndarray, horse: np.ndarray) -> np.ndarray:
        """Per query the entry's position, -1 where the board does not price the horse."""
        board, horse = np.asarray(board), np.asarray(horse)
        if len(self.key) == 0:
            return np.full(len(board), -1, dtype=np.int64)
        k = board * _H + np.clip(horse, 0, _H - 1)
        pos = np.searchsorted(self.key, k)
        ok = (board >= 0) & (horse >= 1) & (horse < _H) & (pos < len(self.key))
        ok[ok] &= self.key[pos[ok]] == k[ok]
        return np.where(ok, pos, -1)

    def value(
        self, board: np.ndarray, horse: np.ndarray, what: str = "ln"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per row the value on `board` (-1: not yet available) and its code."""
        pos = self.find(board, horse)
        values = getattr(self, what)
        got = np.where(pos >= 0, values[np.maximum(pos, 0)] if len(values) else np.nan, np.nan)
        return got, np.where(board < 0, NY, np.where(pos < 0, NP, OK))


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
# Cross-pool jobs
# ---------------------------------------------------------------------------------------------


class _CrossPool:
    """The fits a day's cross-pool features need, one per (pool, board): each starts from the Win
    shares of the Win board as-of at the pool board's out time, which also split a bracket's
    strength among its horses (the pool identifies only the bracket's total), so a board's fit is
    the same whichever feature reads it."""

    def __init__(
        self, s: _Boards, races: _Races, sel: _Selection, shares: _Shares, bracket: np.ndarray
    ) -> None:
        self.s, self.races, self.sel, self.shares, self.bracket = s, races, sel, shares, bracket
        self.starts = s.entries()
        self.jobs: dict[tuple, tuple[_Shape, _Job]] = {}
        self.small: dict[tuple, np.ndarray] = {}  # a field too small to rank: its rows
        self.results: dict[tuple, np.ndarray | None] = {}

    def need(self, pool: str, boards: np.ndarray) -> None:
        races = _take(self.s.race, boards, -1)
        wins = self.sel.board(self.sel.find(races, _WIN, _take(self.s.out, boards, _NAT)))
        for b, w in zip(boards.tolist(), wins.tolist(), strict=True):
            if b < 0:
                continue
            key = (pool, b)
            if key in self.jobs or key in self.small:
                continue
            made = self._job(pool, b, w)
            if isinstance(made, np.ndarray):
                self.small[key] = made
            else:
                self.jobs[key] = made

    def run(self) -> None:
        self.results = _run(self.jobs)

    def _win_ln(self, rows: np.ndarray, w: int) -> np.ndarray:
        horse = self.races.horse[rows]
        return self.shares.value(np.full(len(rows), w), horse)[0]

    def _job(self, pool: str, b: int, w: int) -> tuple[_Shape, _Job] | np.ndarray:
        r = int(self.s.race[b])
        lo, hi = self.starts[b], self.starts[b + 1]
        legs = self.s.e_legs[lo:hi]
        odds = self.s.e_hi[lo:hi] if pool == "place_hi" else self.s.e_odds[lo:hi]
        slot = self.races.slot[r]
        if pool.startswith("place"):
            horse = legs[:, 0]
            inside = (horse >= 0) & (horse < len(slot))
            rows = np.where(inside, slot[np.clip(horse, 0, len(slot) - 1)], -1)
            ok = (rows >= 0) & np.isfinite(odds) & (odds > 0)
            field = rows[ok]
            k = 3 if len(field) >= 8 else 2 if len(field) >= 5 else 0
            if not k:
                return field
            pi = 1.0 / odds[ok]
            job = _Job(field, pi / pi.sum(), _init(self._win_ln(field, w)))
            return _shape(f"top{k}", len(field)), job
        if pool == "bracket":
            return self._bracket_job(r, legs[:, :2], odds, w)
        horses = legs[:, : _LEGS[XP_POOL[pool]]]
        return self._combination_job(slot, horses, odds, pool, w)

    def _combination_job(
        self, slot: np.ndarray, legs: np.ndarray, odds: np.ndarray, kind: str, w: int
    ) -> tuple[_Shape, _Job] | np.ndarray:
        """A horse-combination pool's fit (its field the runners the priced combinations name), or
        the field rows when too small to rank."""
        inside = (legs >= 0) & (legs < len(slot))
        row = np.where(inside, slot[np.clip(legs, 0, len(slot) - 1)], -1)
        priced = np.isfinite(odds) & (odds > 0) & (row >= 0).all(axis=1)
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
            combo = pos.min(axis=1) * n + pos.max(axis=1)
        elif kind == "exacta":
            combo = pos[:, 0] * n + pos[:, 1]
        else:
            sorted_ = np.sort(pos, axis=1)
            combo = (sorted_[:, 0] * n + sorted_[:, 1]) * n + sorted_[:, 2]
        shape = _shape(kind, n)
        column = shape.lookup[combo]
        pi = np.zeros(shape.size)
        hit = column >= 0
        np.add.at(pi, column[hit], 1.0 / odds[priced][hit])
        if (pi > 0).sum() < 2:
            return field
        return shape, _Job(field, pi / pi.sum(), _init(self._win_ln(field, w)))

    def _bracket_job(
        self, r: int, brackets: np.ndarray, odds: np.ndarray, w: int
    ) -> tuple[_Shape, _Job] | np.ndarray:
        """The Bracket Quinella fit of race r: its field the runners with a bracket that the Win
        board `w` prices (every runner with a bracket without one), among the brackets the priced
        pairs name; or the field rows when too small to rank."""
        mine = self.races.rows_of(r)
        known = np.isfinite(self.bracket[mine])
        if w >= 0:
            known &= np.isfinite(self._win_ln(mine, w))  # priced on the Win board
        priced = np.isfinite(odds) & (odds > 0)
        brackets, odds = brackets[priced], odds[priced]
        named = set(brackets[:, 0].tolist()) | set(brackets[:, 1].tolist())
        labels = self.bracket[mine]
        field = mine[known & np.isin(labels, list(named))]
        if len(field) < 3:
            return field
        unique = np.unique(self.bracket[field].astype(np.int64))
        relabel = {int(b): i for i, b in enumerate(unique)}
        groups = tuple(relabel[int(b)] for b in self.bracket[field])
        n = len(field)
        shape = _shape("bracket", n, groups)
        x = np.array([relabel.get(int(b), -1) for b in brackets[:, 0]], dtype=np.int64)
        y = np.array([relabel.get(int(b), -1) for b in brackets[:, 1]], dtype=np.int64)
        ok = (x >= 0) & (y >= 0)
        lo, hi = np.minimum(x, y), np.maximum(x, y)
        column = np.where(ok, shape.lookup[np.where(ok, lo * n + hi, 0)], -1)
        pi = np.zeros(shape.size)
        hit = column >= 0
        np.add.at(pi, column[hit], 1.0 / odds[hit])
        if (pi > 0).sum() < 2:
            return field
        return shape, _Job(field, pi / pi.sum(), _init(self._win_ln(field, w)), groups)

    def implied(self, pool: str, boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per row the ln strength on its race's pool board and its code: no board not yet
        available, a runner outside the field not published, a field too small or no interior
        fit structurally undefined."""
        n = len(self.races.code)
        values, codes = np.full(n, np.nan), np.full(n, NY, dtype=np.int64)
        for r in np.flatnonzero(boards >= 0):
            mine = self.races.rows_of(r)
            codes[mine] = NP
            key = (pool, int(boards[r]))
            if key in self.small:
                codes[self.small[key]] = UN
                continue
            ln_p = self.results.get(key)
            field = self.jobs[key][1].rows
            if ln_p is None:
                codes[field] = UN
            else:
                values[field], codes[field] = ln_p, OK
        return values, codes


# ---------------------------------------------------------------------------------------------
# The build of one race day
# ---------------------------------------------------------------------------------------------


class _Out:
    """The feature columns: float64 values and reason values (None where present)."""

    def __init__(self) -> None:
        self.columns: dict[str, np.ndarray] = {}

    def put(self, name: str, values: np.ndarray, codes: np.ndarray) -> None:
        codes = np.asarray(codes, dtype=np.int64)
        self.columns[name] = np.where(codes == OK, np.asarray(values, dtype=float), np.nan)
        self.columns[name + REASON_SUFFIX] = _REASON_OF[codes]


def _build(rows: pd.DataFrame, races: _Races, bracket: np.ndarray, stream: _Boards) -> pd.DataFrame:
    """The market features of `rows` (keys, horse_no, post_utc) at the races' d from `stream`."""
    code, horse = races.code, races.horse
    sel = _Selection(stream, races)
    shares = _Shares(stream)
    out = _Out()
    times = races.times()
    upto = (races.d[:, None] != _NAT) & (times <= races.d[:, None])
    win_board: dict[int, np.ndarray] = {}  # grid column -> per race the Win board held there
    era = np.where(races.teamnave, OK, NEW)[code]  # the late tier's carriers (#1291)
    for side, name in SIDES.items():
        pool = POOLS.index(name)
        boards = np.full((races.count, _G), -1, dtype=np.int64)
        for j, cp in enumerate(GRID):
            if cp == "open":
                boards[:, j] = sel.opening(pool)
            else:
                boards[:, j] = np.where(upto[:, j], sel.at(pool, times[:, j]), -1)
        if pool == _WIN:
            win_board = {j: boards[:, j] for j in range(_G)}
        level = [shares.value(boards[code, j], horse) for j in range(_G)]
        rank = [shares.value(boards[code, j], horse, "rank") for j in range(_G)]
        y = np.stack([v for v, _ in level], axis=1)
        c = np.stack([k for _, k in level], axis=1)
        # the board out by the instant d itself (#1290: at BET d falls between grid points)
        at_d = sel.at(pool, races.d)
        y_d, c_d = shares.value(at_d[code], horse)
        for j, cp in enumerate(GRID):
            out.put(f"{side}_ln_share_{cp}", y[:, j], c[:, j])
        for j, cp in enumerate(GRID):
            out.put(f"{side}_rank_{cp}", *rank[j])
        for j in range(1, _G):
            name_ = f"{side}_move_{GRID[j - 1]}_{GRID[j]}"
            gate = era if GRID[j - 1] in LATE_MOVES_FROM else OK
            out.put(name_, y[:, j] - y[:, j - 1], _first(gate, c[:, j], c[:, j - 1]))
        for a, b in PHASES:
            ya, ca = y[:, GRID.index(a)], c[:, GRID.index(a)]
            yb, cb = (y_d, c_d) if b == "d" else (y[:, GRID.index(b)], c[:, GRID.index(b)])
            gate = era if a == "t5" else OK
            out.put(f"{side}_phase_{a}_{b}", yb - ya, _first(gate, cb, ca))
        if pool == _WIN:
            j5, j3 = GRID.index("t5"), GRID.index("t3")
            out.put("win_move_t5_t3", y[:, j3] - y[:, j5], _first(era, c[:, j3], c[:, j5]))
            r_d, rc_d = shares.value(at_d[code], horse, "rank")
            r_5, rc_5 = rank[j5]
            out.put("win_rank_change_t5_d", r_d - r_5, _first(era, rc_d, rc_5))
        j20, jo = GRID.index("t20"), GRID.index("open")
        den = y_d - y[:, jo]
        why = _first(c_d, c[:, j20], c[:, jo])
        why = np.where((why == OK) & (den == 0), UN, why)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.put(f"{side}_late_share", (y_d - y[:, j20]) / den, why)
        update = _updates(stream, races, pool)
        for w in WINDOWS:
            win = _update_window(sel, pool, w, update)
            count = win.count[code]
            ends = [win.oldest, win.s1, win.s2, win.s3]
            (y0, c0), (y1, c1), (y2, c2), (y3, c3) = (
                shares.value(sel.board(p)[code], horse) for p in ends
            )
            s0, s1, s2, s3 = (_take(sel.stamp, p, 0)[code] / _NS_MIN for p in ends)
            with np.errstate(divide="ignore", invalid="ignore"):
                velocity = (y3 - y0) / (s3 - s0)
                slope1, slope2 = (y2 - y1) / (s2 - s1), (y3 - y2) / (s3 - s2)
                accel = 2.0 * (slope2 - slope1) / (s3 - s1)
            race_why = _first(era, np.where(count == 0, NY, np.where(count < 2, UN, OK)))
            out.put(f"{side}_velocity_{w}m", velocity, _first(race_why, c3, c0))
            accel_why = _first(era, np.where(count == 0, NY, np.where(count < 3, UN, OK)))
            out.put(f"{side}_accel_{w}m", accel, _first(accel_why, c3, c2, c1))
            count_why = _first(era, np.where(count == 0, NY, OK))
            out.put(f"{side}_updates_{w}m", count.astype(float), count_why)
            out.put(f"{side}_elapsed_{w}m", s3 - s0, race_why)
        age = np.where(at_d >= 0, (races.d - _take(stream.stamp, at_d, 0)) / _NS_S, np.nan)
        out.put(f"{side}_board_age_s", age[code], np.where(at_d >= 0, OK, NY)[code])
        newest = _last_update(stream, races, update)
        gap = np.where(newest != _NAT, (races.d - newest) / _NS_S, np.nan)
        out.put(f"{side}_update_gap_s", gap[code], np.where(newest != _NAT, OK, NY)[code])
    _put_cross_pool(out, races, bracket, stream, sel, shares, win_board)
    frame = pd.DataFrame({k: rows[k].to_numpy() for k in KEYS})
    columns = [c for f in FEATURES for c in (f.name, f.name + REASON_SUFFIX)]
    return pd.concat([frame, pd.DataFrame({c: out.columns[c] for c in columns})], axis=1)


def _put_cross_pool(
    out: _Out,
    races: _Races,
    bracket: np.ndarray,
    stream: _Boards,
    sel: _Selection,
    shares: _Shares,
    win_board: dict[int, np.ndarray],
) -> None:
    code, horse = races.code, races.horse
    j15, j5 = GRID.index("t15"), GRID.index("t5")
    times = races.times()
    t5_upto = (races.d != _NAT) & (times[:, j5] <= races.d)  # t5 a point up to d
    xp = _CrossPool(stream, races, sel, shares, bracket)
    plan: dict[str, dict] = {}
    win_d = sel.at(_WIN, races.d)  # the Win board out by the instant d (#1290)
    for pool in XP_POOLS:
        p = POOLS.index(XP_POOL[pool])
        at = {
            "d": sel.at(p, races.d),
            "t15": sel.at(p, times[:, j15]),
            "t5": np.where(t5_upto, sel.at(p, times[:, j5]), -1),
        }
        wins = {"d": win_d, "t15": win_board[j15], "t5": win_board[j5]}
        windows = {}
        for w in WINDOWS:
            windows[w] = _gap_window(sel, p, w)
            for end in ("old", "new"):
                xp.need(pool, windows[w][end][0])
        for point in at:
            xp.need(pool, at[point])
        plan[pool] = {"at": at, "wins": wins, "windows": windows}
    xp.run()
    runners = races.runners()
    for pool in XP_POOLS:
        at, wins, windows = plan[pool]["at"], plan[pool]["wins"], plan[pool]["windows"]
        override = np.full(races.count, OK, dtype=np.int64)
        if pool in TN_ONLY:
            override = np.where(races.teamnave, OK, NEW)
        if pool == "bracket":
            override = np.where(runners < BRACKET_MIN_RUNNERS, UN, override)
        override = override[code]

        def gap(boards: np.ndarray, win: np.ndarray, pool: str = pool) -> tuple:
            implied, why = xp.implied(pool, boards)
            share, share_why = shares.value(win[code], horse)
            return implied - share, _first(why, share_why)

        implied, why = xp.implied(pool, at["d"])
        out.put(f"xp_{pool}_ln_implied_d", implied, _first(override, why))
        gaps = {point: gap(at[point], wins[point]) for point in at}
        out.put(f"xp_{pool}_gap_d", gaps["d"][0], _first(override, gaps["d"][1]))
        out.put(f"xp_{pool}_gap_t15", gaps["t15"][0], _first(override, gaps["t15"][1]))
        change = gaps["d"][0] - gaps["t15"][0]
        out.put(f"xp_{pool}_gap_change", change, _first(override, gaps["d"][1], gaps["t15"][1]))
        late = np.where(races.teamnave, OK, NEW)[code]  # the late tier's carriers (#1291)
        out.put(
            f"xp_{pool}_gap_change_t5",
            gaps["d"][0] - gaps["t5"][0],
            _first(late, override, gaps["d"][1], gaps["t5"][1]),
        )
        for w, win in windows.items():
            (g_old, c_old), (g_new, c_new) = gap(*win["old"]), gap(*win["new"])
            minutes = (win["stamp_new"] - win["stamp_old"]) / _NS_MIN
            race_why = np.where(win["pool_count"] == 0, NY, np.where(win["usable"] == 0, NY, OK))
            race_why = np.where((race_why == OK) & (win["usable"] < 2), UN, race_why)
            race_why = _first(override, race_why[code])
            with np.errstate(divide="ignore", invalid="ignore"):
                velocity = (g_new - g_old) / minutes[code]
            out.put(f"xp_{pool}_gap_velocity_{w}m", velocity, _first(race_why, c_new, c_old))
            out.put(f"xp_{pool}_gap_elapsed_{w}m", minutes[code], race_why)


def _gap_window(sel: _Selection, pool: int, minutes: int) -> dict:
    """Per race the gap velocity's boards of `pool` in [s, d]: the oldest and newest usable board
    (one whose instant has a Win board out; the instant s for the board out by s, else its out
    time) each with the Win board as-of at its instant, their stamps and the counts of the pool's
    boards and of the usable ones."""
    races = sel.races
    r = np.arange(races.count)
    win = _window(sel, pool, minutes)
    win_out = _take(sel.out, sel.first(r, _WIN), _FAR)  # the race's first Win board out

    def instant(pos: np.ndarray) -> np.ndarray:
        own = _take(sel.out, pos, _NAT)
        return np.where((pos >= 0) & (pos == win.oldest) & win.at_s, win.s, own)

    oldest, newest = win.oldest, win.s3
    # the instants rise along the window's boards: the usable ones are its boards from the first
    # whose instant has a Win board out
    later = sel.find(r, pool, np.where(win_out == _FAR, _FAR, win_out - 1)) + 1
    usable_from = np.where(instant(oldest) >= win_out, oldest, np.maximum(oldest + 1, later))
    # count stamps, not records: a logged stamp's later captures (#1288) are one board
    fresh = np.ones(len(sel.g), dtype=bool)
    fresh[1:] = (sel.g[1:] != sel.g[:-1]) | (sel.stamp[1:] != sel.stamp[:-1])
    runs = np.cumsum(fresh)
    stamps = _take(runs, newest, 0) - _take(runs, usable_from, 0) + 1
    usable = np.where((newest >= 0) & (usable_from <= newest), stamps, 0)
    old = np.where(usable > 0, usable_from, -1)
    new = np.where(usable > 0, newest, -1)
    return {
        "old": (sel.board(old), sel.at(_WIN, instant(old))),
        "new": (sel.board(new), sel.at(_WIN, instant(new))),
        "stamp_old": _take(sel.stamp, old, 0),
        "stamp_new": _take(sel.stamp, new, 0),
        "pool_count": win.count,
        "usable": usable,
    }


def _day(
    rows: pd.DataFrame,
    bracket: np.ndarray,
    decision: str,
    logs: pd.DataFrame | None,
    carriers: Callable[[_Races, np.ndarray], list[_Boards]] | None,
) -> pd.DataFrame:
    """One race day's features: its logged races from `logs`, the others from `carriers`."""
    races = _races(rows, decision)
    captures, logged = _log_captures(logs, races)
    sets = [_log_boards(captures)]
    if carriers is not None and (~logged).any():
        sets.append(_stream(carriers(races, ~logged)))
    return _build(rows, races, bracket, _concat_boards(sets)[0])


# ---------------------------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------------------------


def _carriers(
    year: int, day: date, idx: np.ndarray, jv: _JvYear, pairs: _Pairs | None, lags: _Lags
) -> Callable[[_Races, np.ndarray], list[_Boards]]:
    def boards(races: _Races, carried: np.ndarray) -> list[_Boards]:
        jv_captures = _Captures.concat(
            [
                _jv_captures(jv, idx, races, carried, lags),
                _pair_captures(pairs, races, carried, lags),
            ]
        )
        return [
            _merge_captures(jv_captures, unpriced_conflicts=False),
            _merge_captures(_tn_captures(year, day, races, carried, lags), unpriced_conflicts=True),
        ]

    return boards


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out, one race day
    at a time."""
    check_decision(decision)
    rows = spine.reset_index(drop=True)
    index = pd.MultiIndex.from_frame(rows[list(KEYS)].astype(str))
    lags = _lags()
    bracket = _num(_read_block("card", year, ["bracket"], index)["bracket"])
    jv = _read_jv(year, index)
    days = _day_of(rows["race_id"])
    parts, positions = [], []
    for month in sorted({d[:7] for d in days if d}):
        pairs = _read_pairs(year, int(month[5:7]))
        for text in sorted({d for d in days if d.startswith(month)}):
            idx = np.flatnonzero(days == text)
            day = date.fromisoformat(text)
            carriers = _carriers(year, day, idx, jv, pairs, lags)
            frame = _day(rows.iloc[idx], bracket[idx], decision, _read_log(day), carriers)
            parts.append(frame)
            positions.append(idx)
    rest = np.flatnonzero(days == "")
    if len(rest):
        parts.append(_day(rows.iloc[rest], bracket[rest], decision, None, None))
        positions.append(rest)
    if not parts:
        return _day(rows, bracket, decision, None, None)
    out = pd.concat(parts, ignore_index=True)
    return out.iloc[np.argsort(np.concatenate(positions), kind="stable")].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------------------------


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's spine rows plus "bracket">, "logs": <the day's rows
    of our logs>}` in; a logged race (its rows carry fetch times) is built as history builds it,
    on its rows fetched by d."""
    card, logs = inputs.get("card"), inputs.get("logs")
    if not isinstance(card, pd.DataFrame) or not isinstance(logs, pd.DataFrame):
        raise ValueError(
            "the market live builder takes {'card': <the day's spine rows plus 'bracket'>, "
            "'logs': <the day's rows of our logs (logger.compact.DAY_SCHEMA)>}"
        )
    check_decision(decision)
    rows = card.reset_index(drop=True)
    return _day(rows, _num(rows["bracket"]), decision, logs, None)


# ---------------------------------------------------------------------------------------------
# The reports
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


def _same_board(s: _Boards, starts: np.ndarray, a: int, b: int) -> bool:
    """Whether boards a and b of `s` price the same combinations at equal prices."""
    ea, eb = slice(starts[a], starts[a + 1]), slice(starts[b], starts[b + 1])
    if starts[a + 1] - starts[a] != starts[b + 1] - starts[b]:
        return False
    hi_a = np.where(np.isfinite(s.e_hi[ea]), s.e_hi[ea], -1.0)
    hi_b = np.where(np.isfinite(s.e_hi[eb]), s.e_hi[eb], -1.0)
    return bool(
        np.array_equal(s.e_legs[ea], s.e_legs[eb])
        and np.array_equal(s.e_odds[ea], s.e_odds[eb])
        and np.array_equal(hi_a, hi_b)
    )


def emulation_report(days: Iterable[date], *, path: Path | str) -> Path:
    """Parity 2: per pool and decision, each race of `days` by the carriers' board at d (as history
    builds an unlogged race: JRA-VAN and Team-Nave, out at stamp + the pool's lag) against the
    logs' board at d (on the captures fetched by d, out at its first fetch): "same" (one stamp,
    equal prices), "conflict" (one
    stamp, prices or membership differ), "older" / "newer" (the carriers' stamp against the logs'),
    "carrier_missing", "logged_missing" (a race and pool neither holds is not counted). JSON
    through `write_report`; a holdout day is a ValueError naming it, before anything is read."""
    wanted = [d if isinstance(d, date) else date.fromisoformat(str(d)) for d in days]
    for day in wanted:
        if holdout.is_holdout_day(COUNTRY, day):
            raise ValueError(f"{day} is a holdout day: it is never emulated, its logs never opened")
    counts = {p: {dec: dict.fromkeys(CATEGORIES, 0) for dec in DECISIONS} for p in POOLS}
    lags = _lags() if wanted else {}
    for year in sorted({d.year for d in wanted}):
        spine = read_spine(year).to_pandas()
        index = pd.MultiIndex.from_frame(spine[list(KEYS)].astype(str))
        jv = _read_jv(year, index)
        days_of = _day_of(spine["race_id"])
        for day in [d for d in wanted if d.year == year]:
            idx = np.flatnonzero(days_of == day.isoformat())
            if not len(idx):  # a day the frame does not hold yet has no race to count
                continue
            rows = spine.iloc[idx].reset_index(drop=True)
            races = _races(rows, DECISIONS[0])
            log = _read_log(day)
            carriers = _carriers(year, day, idx, jv, _read_pairs(year, day.month), lags)
            carried = _stream(carriers(races, np.ones(races.count, dtype=bool)))
            for decision in DECISIONS:
                d = races.post - _offset_ns(decision)
                d = np.where(races.post != _NAT, d, _NAT)
                races.d = d
                captures, _ = _log_captures(log, races)  # the rows fetched by this d
                logged = _log_boards(captures)
                _count(counts, decision, races, logged, carried)
    body = {"concept": NAME, "days": [d.isoformat() for d in wanted], "pools": counts}
    text = json.dumps(body, indent=2)
    return write_report(path, text + "\n", sources=("jravan", "teamnave"))


def _count(counts: dict, decision: str, races: _Races, logged: _Boards, carried: _Boards) -> None:
    sel_log, sel_car = _Selection(logged, races), _Selection(carried, races)
    joined, _ = _concat_boards([logged, carried])
    starts = joined.entries()
    for p, pool in enumerate(POOLS):
        lb, cb = sel_log.at(p, races.d), sel_car.at(p, races.d)
        for a, b in zip(lb.tolist(), cb.tolist(), strict=True):
            if a < 0 and b < 0:
                continue
            if a < 0:
                category = "logged_missing"
            elif b < 0:
                category = "carrier_missing"
            elif logged.stamp[a] == carried.stamp[b]:
                same = _same_board(joined, starts, a, logged.size + b)
                category = "same" if same else "conflict"
            else:
                category = "older" if carried.stamp[b] < logged.stamp[a] else "newer"
            counts[pool][decision][category] += 1


# fill: chosen by the missing-value study (#1215, docs/experiments/missing-values-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
