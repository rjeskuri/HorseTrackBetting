"""Ticket #1134, the revise pass (epic #1136; the owner's decisions of 2026-12-04 and 2026-12-05):
the family `japan-flag-timing-v2` under the evaluation protocol v2. v1 (`japan-flag-timing-v1`,
`research/flag_timing.py`, `tests/test_flag_timing.py`) stays as frozen and run; its records stay
readable and it is not re-run.

The study: on Team-Nave's Win boards (the frame blocks `tn_late_t<k>`, rule 2, #1130/#1147), does
the v2 stack's flag carry value against the final price on the playable boards T-6, T-3 and T-2,
does the board's rate of change add to it, and what does deciding on the latest board out by the
placer's cutoff return? The minute-by-minute curve T-15, T-11 .. T-1 stays, descriptive only.

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.flag_timing_v2`` (v1's module and tests unchanged):

Constants
- ``FAMILY == "japan-flag-timing-v2"``, ``TICKET == 1134``, ``KS == frame.blocks.tn_late.KS`` (the
  descriptive curve), ``PLAYABLE == (6, 3, 2)``; ``FamilyNotFrozen`` an exception class.

The inputs (synthetic here)
- ``frame``: one row per runner with race_id, horse_id, horse_no, race_date (a date), meeting_id,
  venue, race_no, post_utc, surface, won, win_dividend (yen per 100, NaN for a loser), starter
  (False: scratched after the decision, a refund), ln_q_final and, for every k of KS, the rule-2
  block `tn_late_t<k>`'s columns as `frame/blocks/tn_late.py` names them (`_stamp_utc`, `_age_s`,
  `_win_odds`, `_prev_stamp_utc`, `_prev_win_odds`, `_win_avail_utc` (stamp + Team-Nave's nominal
  lag), ... and ``has_tn_late_t<k>``). A race without a board at k has has_ 0 on every runner; a
  vendor-gap race has none at any k. Team-Nave's stamps are whole minutes; posts here carry seconds,
  so a board's stamp offset (post - stamp) varies in seconds.
- ``members``: {11: export, 6: export}, the flat incumbent's out-of-fold exports in the member
  format (race_id, horse_id, member, logp, p, member_fold, member_train_end).
- The lag: ``teamnave.parity.load_lag()`` (``lag_s`` nominal, ``adverse_lag_s``), read by ``run``
  after the freeze check; the tests write a synthetic lag file under the temp data directory.

The rule (owner decision 4; the frozen spec's choice): a runner is flagged on a board when
p x O_final_hat >= 1 + margin, margin 0.05, O_final_hat the decision board's random-walk projection
0.8 / q_k (Win pays 80%): p / q_k >= 1.05 / 0.8. The margin is fixed: no threshold is searched, so
a fixed rule bets in every stack fold, the first included. q_k is 1 / Win odds normalised over the
board's priced runners (the displayed odds carry breakage, so p x O_k >= 1.05 is another rule).
p is the export at or before post - k (T-11 for 11 >= k >= 7 and at k = 15, look-ahead; T-6 for
k <= 6 and at the cutoff D).

Pure functions
- ``board_table(frame, members, *, k, close_s=None, margin_s=None) -> DataFrame``: one row per
  runner priced on the k block's board of each race that has one (never filled from another k),
  with race_id, horse_id, member_fold, p, ln_q, r (= p / q_k), rho (= ln p - ln q_k), velocity,
  acceleration, offset_s (post - stamp, s), age_s (the block's: (post - k min) - stamp, s) and
  executable (the block's win_avail_utc + margin_s is before post - close_s; None: betting.yaml's
  placer_margin_s and placer_close_s), plus the frame's labels.
  The race's distinct Win boards are the boards its blocks name (each block's board and its previous
  board, by stamp; two blocks naming one stamp name one board). velocity: (ln q_s - ln q_s1) per
  elapsed minute (s - s1), s1 the latest distinct board before the decision board s; acceleration:
  2 (velocity - v0) / (s - s2) in minutes, v0 the velocity from s2 to s1, s2 the distinct board
  before s1; NaN without them (never interpolated, never a zero move between two polls of a stamp).
- ``timed_table(frame, members, *, lag_s, close_s=None, margin_s=None) -> DataFrame``: per race its
  latest distinct Win board with stamp + lag_s <= D = post - close_s - margin_s (a later board is
  never read), one row per runner priced there: board_table's columns (p the T-6 export's) plus
  stamp_utc; age_s here is D - stamp. A race without one is absent.
- ``permute_within_race(table, columns, *, seed)``: ``columns`` permuted together among the rows of
  each race (each race x k when the table has a ``k`` column); every other column and the order
  unchanged.
- ``fit_stage(table, *, terms, offset="ln_q", ridge=...)``: the conditional-logit stage on the
  starters, the column ``offset`` at coefficient 1, ``.coef`` on exactly the term names; each race x
  k (when the table has ``k``) is its own choice set.
- ``oof_stage(table, *, terms, train_ends, offset="ln_q", ridge=...) -> ndarray``: per member_fold
  (ISO order) the stage fitted on the earlier folds' starters on race days at or before
  ``train_ends[fold]`` (protocol 2's: the stack fold's train_end) predicting that fold's rows; each
  scored race x k sums to 1; NaN in the first fold and over a race x k with a NaN term.

The family
- ``flag_spec(**overrides)``: fields (at least) family_id, ticket, margin (0.05), win_payout_rate
  (0.8), stake_yen (betting.yaml's flat_stake_yen), placer_close_s and placer_margin_s
  (betting.yaml's), null_seeds (``nulls.NULL_SEEDS``), odds_edges, n_boot, seed, stage_ridge,
  k_grid, n_min and move_c (the #1045 comparator's). ``family_spec(spec)`` is plain JSON holding
  family_id, stake_yen, research_day_cap_yen (None: no race-day cap, #1162), margin,
  win_payout_rate, ratio_threshold, projection, placer_close_s, placer_margin_s, ks,
  playable_ks, nulls (seeds, odds_edges), bets_needed (edge, alpha, power), bootstrap (level,
  sided), stage (terms: rho, velocity, acceleration and an age_s term) and variants (run ==
  ``variant_count(spec)`` == 26), and differs with each field above; ``freeze(registry, spec)``.
- The 26 variants: ``flag@k`` for every k of KS (playable at 6, 3 and 2; the others descriptive),
  ``stage@k`` and ``stage_placebo@k`` for k of PLAYABLE (the pooled rate-of-change stage, and the
  same with velocity and acceleration permuted within race), ``update@k->k2`` for (6, 3), (6, 2) and
  (3, 2) (the frozen watch flagged at k, bet when still flagged at k2), ``timed@D:<scenario>`` and
  ``dynamic@D:<scenario>`` for nominal and adverse (the flag, and the stage, on the latest board
  out by D under lag_s and adverse_lag_s), and ``watch_confirm@11->6`` (#1045's T-11
  watch-and-confirm, a comparator: watched at T-11 at the walk-forward k_w of k_grid under protocol
  2's train_ends, bet at T-6 when ln q_6 - ln q_11 > move_c).
- ``run(frame, members, *, spec, registry, out_dir)``: refuses (``FamilyNotFrozen``) before it
  touches ``frame`` or ``members`` unless the family is frozen with exactly ``family_spec(spec)``;
  reads the lag; drops every holdout day (the holdout never opened); appends one licensed record
  per variant (a failed one with its error, and a failed record when the run breaks after the
  freeze); writes the private report under ``out_dir`` through ``write_report``. Every bet is Win
  at stake_yen, settled at win_dividend (a late scratch refunded), with no race-day cap. Record
  params: role, k (the decision board; k2 for an update), watch_k (update, comparator), scenario and
  lag_s (timed, dynamic), playable, lookahead, not_playable (a text), kind ("comparator" for the
  comparator and the stage placebos), stake_yen, research_day_cap_yen (None), ci_level and
  ci_sided, by_fold and by_year ({label: {"n_bets", "return_per_100"}}), pairings (update against
  flag@k; stage against stage_placebo@k and flag@k), nulls ({"placebo_full", "odds_matched"} as
  #1148's entries, on every record but the stage placebos), p_against_cash, sd_per_100 and
  bets_needed. Metrics: n_bets, return_per_100 (one-sided meeting-bootstrap CI), n_meetings,
  return_without_top1 and return_without_top5 (100 x the payout less its 1 or 5 largest over the
  stake), winner_information with its interval (flag, stage and stage placebo), and
  gain_per_100:<against> per pairing. The result: ``report``, ``coverage`` (per k: k, n_races,
  n_missing_board, n_not_executable), ``timed`` (race_id, scenario, stamp_utc, offset_s, age_s)
  and ``by_offset`` (variant, offset_min = floor(offset_s / 60), n_races, n_bets for every
  playable flag, timed and dynamic variant).
- ``leaderboard_backfill.legacy_rows`` reads every record as '<family>/<variant>'; a non-playable
  row is descriptive (k = 1's says why), v1's rows as before.
- ``horsetrack japan flag-timing freeze --v2`` freezes the default v2 spec.

Every value is synthetic and built here (frame blocks, exports, lag); registries and data
directories are temporary; no $HORSETRACK_DATA_DIR is read.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    is_licensed_record,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.research import nulls
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows
from horsetrack.countries.japan.teamnave import parity

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
import day_cap_support as DC  # noqa: E402

UTC = timezone.utc
KS = (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
PLAYABLE = (6, 3, 2)
UPDATES = ((6, 3), (6, 2), (3, 2))
SCENARIOS = ("nominal", "adverse")
N = 8  # runners per race
TAKE = 0.8  # Win pays 80%
MARGIN = 0.05  # the owner's target edge
THRESHOLD = (1.0 + MARGIN) / TAKE  # p / q_k >= 1.3125
STAKE = 1000  # betting.yaml's flat_stake_yen
CLOSE_S, PLACER_MARGIN_S = 60, 20  # betting.yaml's placer_close_s and placer_margin_s
CUTOFF_S = CLOSE_S + PLACER_MARGIN_S  # D = post - 80 s
LAG = {"nominal": 55.0, "adverse": 80.0}  # the synthetic lag file's lag_s and adverse_lag_s
# a race's post seconds, by its index: a post - 2 board's offset is 120, 134, 136, 150 or 166 s, so
# it is out by D at the nominal lag (offset >= 135) for the last three, at the adverse (>= 160) for
# the last one; no offset sits on either line
POST_SECS = (0, 14, 16, 30, 46)
TOP_M = 17  # the earliest Team-Nave minute a race's history carries
FLAG_K = 1.10  # the comparator's one walk-forward grid point
MOVE_C = 0.02  # the comparator's move (#1045's c)
SEEDS = tuple(range(1134, 1154))  # 20 distinct null seeds
OTHER_SEEDS = tuple(range(2134, 2154))
POWER = {"edge": 5.0, "alpha": 0.05, "power": 0.8}  # the owner's +5% target
SUFFIXES = (
    "stamp_utc",
    "age_s",
    "win_odds",
    "place_lo",
    "place_hi",
    "scratched",
    "prev_stamp_utc",
    "prev_win_odds",
    "n_snapshots_10m",
    "post_close",
    "avail_utc",
    "win_avail_utc",
    "place_stamp_utc",
    "place_age_s",
    "place_avail_utc",
)
DECISION = ("p", "ln_q", "r", "rho", "velocity", "acceleration", "offset_s", "age_s")
VENUES = ("TOK", "KYO", "HAN", "NAK")
# Japan's holdout (config/holdout.yaml, from 2026-11-28): asserted with is_holdout_day before use.
LATE_FOLD = "2026-10-01"
LATE_DEV = (date(2026, 10, 3), date(2026, 11, 28), date(2026, 11, 30))
LATE_HOLDOUT = (date(2026, 11, 29), date(2026, 12, 1))
RUN_FOLDS = ("2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01", LATE_FOLD)
HEAVY_DAY = date(2021, 8, 3)  # a race day with four meetings: a ¥30,000 cap would bind on it
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def ft2():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import flag_timing_v2 as module

    return module


# --------------------------------------------------------------------------- reference maths


def log_norm(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    top = x.max()
    return x - top - math.log(float(np.exp(x - top).sum()))


def ln_share(odds) -> np.ndarray:
    """ln of 1/odds normalised over the priced runners; NaN where unpriced."""
    inverse = 1.0 / np.asarray(odds, dtype=float)
    ok = np.isfinite(inverse) & (inverse > 0)
    out = np.full(len(inverse), np.nan)
    out[ok] = np.log(inverse[ok] / inverse[ok].sum())
    return out


def board_odds(ln_q: np.ndarray) -> np.ndarray:
    """The displayed Win odds of a board whose shares are exp(ln_q): 0.8 / q rounded down to 0.1
    (breakage), at least 1.0."""
    return np.maximum(1.0, np.floor(10.0 * TAKE / np.exp(ln_q)) / 10.0)


def p_source(k: int) -> int:
    return 11 if k >= 7 else 6


def same(a: float, b: float, tol: float = 1e-9) -> bool:
    """Equal within `tol`, NaN equal to NaN."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def minutes(a: datetime, b: datetime) -> float:
    return (a - b).total_seconds() / 60.0


# --------------------------------------------------------------------------- the synthetic world


@dataclass
class Race:
    index: int
    race_id: str
    day: date
    venue: str
    no: int
    fold: str
    post: datetime
    history: dict[datetime, np.ndarray]  # Team-Nave's Win boards: stamp -> odds (NaN unpriced)
    p: dict[int, np.ndarray]  # 11 and 6: the exports' p
    starter: np.ndarray
    winner: int
    dividend: float
    ln_q_final: np.ndarray
    blank: frozenset[int] = frozenset()  # ks whose block holds no board (has_ 0)

    @property
    def held(self) -> bool:
        return self.day in LATE_HOLDOUT

    @property
    def meeting(self) -> str:
        return f"{self.day.isoformat()}:{self.venue}"

    def key(self, i: int) -> tuple[str, str]:
        return self.race_id, f"{self.race_id}-h{i + 1:02d}"

    def paid(self, i: int) -> float:
        """The return per 100 yen staked on runner i: a refund, the dividend or nothing."""
        if not self.starter[i]:
            return 100.0
        return self.dividend if i == self.winner else 0.0

    def block(self, k: int) -> tuple[datetime, datetime | None] | None:
        """The k block's (stamp, previous stamp) as rule 2 names them: the latest board stamped at
        or before post - k (out by post - k + lag), and the latest stamped a minute or more before
        it; None without a board."""
        if k in self.blank:
            return None
        cut = self.post - timedelta(minutes=k)
        stamps = sorted(s for s in self.history if s <= cut)
        if not stamps:
            return None
        stamp = stamps[-1]
        earlier = [s for s in self.history if s <= stamp - timedelta(seconds=60)]
        return stamp, (max(earlier) if earlier else None)

    def visible(self) -> dict[datetime, np.ndarray]:
        """The race's distinct Win boards its blocks name: each block's board and its previous."""
        out = {}
        for k in KS:
            named = self.block(k)
            if named is None:
                continue
            for stamp in named:
                if stamp is not None:
                    out[stamp] = self.history[stamp]
        return out

    def offset(self, stamp: datetime) -> float:
        return (self.post - stamp).total_seconds()

    def executable(self, stamp: datetime, lag: float = LAG["nominal"]) -> bool:
        """The board is out, with the placer's margin, before 即PAT closes."""
        return self.offset(stamp) - lag - PLACER_MARGIN_S > CLOSE_S

    def timed(self, lag: float, *, margin_s: float = PLACER_MARGIN_S) -> datetime | None:
        """The latest distinct board out by D = post - close - margin at `lag`."""
        cut = CLOSE_S + margin_s + lag
        ok = [s for s in self.visible() if self.offset(s) >= cut]
        return max(ok) if ok else None

    def motion(self, stamp: datetime) -> tuple[np.ndarray, np.ndarray]:
        """Each runner's velocity (per elapsed minute from the previous distinct board) and
        acceleration (from the two previous) at the board `stamp`; NaN without them."""
        boards = self.visible()
        earlier = sorted(s for s in boards if s < stamp)
        nan = np.full(N, np.nan)
        if not earlier:
            return nan, nan.copy()
        s1 = earlier[-1]
        ln0, ln1 = ln_share(boards[stamp]), ln_share(boards[s1])
        velocity = (ln0 - ln1) / minutes(stamp, s1)
        if len(earlier) < 2:
            return velocity, nan
        s2 = earlier[-2]
        before = (ln1 - ln_share(boards[s2])) / minutes(s1, s2)
        return velocity, 2.0 * (velocity - before) / minutes(stamp, s2)


@dataclass
class World:
    races: list[Race]
    frame: pd.DataFrame
    members: dict[int, pd.DataFrame]

    def dev(self) -> list[Race]:
        return [r for r in self.races if not r.held]

    def only_dev(self) -> World:
        return world_of(self.dev())

    def inputs(self) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
        """Fresh copies, so no run sees another's edits."""
        return self.frame.copy(), {k: v.copy() for k, v in self.members.items()}


def world_of(races: list[Race]) -> World:
    return World(races, frame_of(races), members_of(races))


def _venues(day: date) -> tuple[str, ...]:
    return VENUES if day == HEAVY_DAY else VENUES[:2]


def _days(fold: str, offsets: tuple[int, ...], late: bool) -> list[date]:
    if late and fold == LATE_FOLD:
        return sorted(LATE_DEV + LATE_HOLDOUT)
    start = date.fromisoformat(fold)
    return [start + timedelta(days=d) for d in offsets]


def default_keep(index: int, m: int, draw: float) -> bool:
    """Team-Nave keeps every board up to post - 12 and about two in three after it; the post - 2
    board is lost in every fourth race, post - 3 in every seventh, post - 6 in every sixth."""
    if m >= 12:
        return True
    if m == 2:
        return index % 4 != 1
    if m == 3:
        return index % 7 != 2
    if m == 6:
        return index % 6 != 3
    return draw < 0.65


def _race(rng, index, fold, day, venue, no, *, keep, blank, unpriced, gap) -> Race:
    """One race: the stack's signal s leans its p, the boards and the winner; the late money's
    signal u moves the boards from post - 10 on and leans the winner beyond the final price."""
    race_id = f"R{day:%Y%m%d}{venue}{no:02d}"
    post = datetime(day.year, day.month, day.day, 2, 0, tzinfo=UTC) + timedelta(
        minutes=30 * no + 7 * VENUES.index(venue), seconds=POST_SECS[index % len(POST_SECS)]
    )
    s = rng.normal(0.0, 1.0, N)
    u = rng.normal(0.0, 1.0, N)
    path = {TOP_M: log_norm(rng.normal(0.0, 0.9, N))}
    for m in range(TOP_M - 1, 0, -1):
        drift = 0.03 * s + (0.15 * u if m <= 10 else 0.0)
        path[m] = log_norm(path[m + 1] + drift + rng.normal(0.0, 0.04, N))
    final = log_norm(path[1] + 0.02 * s + 0.05 * u + rng.normal(0.0, 0.03, N))
    draws = rng.random(TOP_M + 1)
    history = {}
    for m in range(TOP_M, 0, -1):
        if gap or not keep(index, m, float(draws[m])):
            continue
        stamp = (post - timedelta(minutes=m)).replace(second=0, microsecond=0)
        odds = board_odds(path[m])
        odds[sorted(unpriced(index, m))] = np.nan
        history[stamp] = odds
    p = {11: np.exp(log_norm(path[11] + s)), 6: np.exp(log_norm(path[6] + s))}
    starter = np.ones(N, dtype=bool)
    if index % 9 == 4:
        starter[N - 1] = False  # scratched after every decision: a refund
    utility = final + 2.0 * s + 2.0 * u + rng.gumbel(size=N)
    utility[~starter] = -np.inf
    winner = int(np.argmax(utility))
    held = day in LATE_HOLDOUT
    dividend = 1_000_000.0 if held else max(110.0, round(100 * TAKE / math.exp(final[winner]), -1))
    return Race(
        index=index,
        race_id=race_id,
        day=day,
        venue=venue,
        no=no,
        fold=fold,
        post=post,
        history=history,
        p=p,
        starter=starter,
        winner=winner,
        dividend=float(dividend),
        ln_q_final=final,
        blank=frozenset(blank),
    )


def make_world(
    *,
    seed: int,
    folds: tuple[str, ...],
    offsets: tuple[int, ...],
    races_per_venue: int,
    keep: Callable[[int, int, float], bool] = default_keep,
    blank: Callable[[int], set[int]] = lambda i: set(),
    unpriced: Callable[[int, int], set[int]] = lambda i, m: set(),
    gap: Callable[[int], bool] = lambda i: False,
    late: bool = False,
) -> World:
    rng = np.random.default_rng(seed)
    races: list[Race] = []
    index = 0
    for fold in folds:
        for day in _days(fold, offsets, late):
            for venue in _venues(day):
                for no in range(1, races_per_venue + 1):
                    races.append(
                        _race(
                            rng,
                            index,
                            fold,
                            day,
                            venue,
                            no,
                            keep=keep,
                            blank=blank(index),
                            unpriced=unpriced,
                            gap=gap(index),
                        )  # fmt: skip
                    )
                    index += 1
    return world_of(races)


def frame_of(races: list[Race]) -> pd.DataFrame:
    """The frame's rows: spine keys, labels and every rule-2 tn_late_t<k> block's columns."""
    lag = timedelta(seconds=LAG["nominal"])
    rows = []
    for race in races:
        named = {k: race.block(k) for k in KS}
        for i in range(N):
            race_id, horse_id = race.key(i)
            row = {
                "race_id": race_id,
                "horse_id": horse_id,
                "horse_no": i + 1,
                "race_date": race.day,
                "meeting_id": race.meeting,
                "venue": race.venue,
                "race_no": race.no,
                "post_utc": race.post,
                "surface": "turf",
                "won": i == race.winner,
                "win_dividend": race.dividend if i == race.winner else math.nan,
                "starter": bool(race.starter[i]),
                "ln_q_final": float(race.ln_q_final[i]),
            }
            for k in KS:
                name = f"tn_late_t{k}"
                if named[k] is None:
                    row.update({f"{name}_{s}": None for s in SUFFIXES})
                    row[f"has_{name}"] = 0
                    continue
                stamp, prev = named[k]
                odds = float(race.history[stamp][i])
                priced = math.isfinite(odds)
                before = None if prev is None else float(race.history[prev][i])
                cut = race.post - timedelta(minutes=k)
                age = (cut - stamp).total_seconds()
                n10 = sum(cut - timedelta(minutes=10) < s <= cut for s in race.history)
                row.update(
                    {
                        f"{name}_stamp_utc": stamp,
                        f"{name}_age_s": age,
                        f"{name}_win_odds": odds if priced else None,
                        f"{name}_place_lo": 1.0 + (odds - 1.0) / 4.0 if priced else None,
                        f"{name}_place_hi": 1.0 + (odds - 1.0) / 3.0 if priced else None,
                        f"{name}_scratched": not priced,
                        f"{name}_prev_stamp_utc": prev,
                        f"{name}_prev_win_odds": (
                            before if before is not None and math.isfinite(before) else None
                        ),
                        f"{name}_n_snapshots_10m": n10,
                        f"{name}_post_close": stamp + lag >= race.post,
                        f"{name}_avail_utc": stamp + lag,
                        f"{name}_win_avail_utc": stamp + lag,
                        f"{name}_place_stamp_utc": stamp,
                        f"{name}_place_age_s": age,
                        f"{name}_place_avail_utc": stamp + lag,
                        f"has_{name}": 1,
                    }
                )
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["post_utc"] = pd.to_datetime(frame["post_utc"], utc=True)
    for k in KS:
        name = f"tn_late_t{k}"
        for s in (
            "stamp_utc", "prev_stamp_utc", "avail_utc", "win_avail_utc", "place_stamp_utc",
            "place_avail_utc",
        ):  # fmt: skip
            frame[f"{name}_{s}"] = pd.to_datetime(frame[f"{name}_{s}"], utc=True)
        for s in ("age_s", "win_odds", "place_lo", "place_hi", "prev_win_odds", "place_age_s"):
            frame[f"{name}_{s}"] = pd.to_numeric(frame[f"{name}_{s}"]).astype(float)
        for s in ("scratched", "post_close"):
            frame[f"{name}_{s}"] = frame[f"{name}_{s}"].astype("boolean")
        frame[f"{name}_n_snapshots_10m"] = frame[f"{name}_n_snapshots_10m"].astype("Int32")
        frame[f"has_{name}"] = frame[f"has_{name}"].astype("int8")
    return frame


def members_of(races: list[Race]) -> dict[int, pd.DataFrame]:
    """The incumbent's exports at T-11 and T-6 in the member format; each fold's train_end 8 days
    before its start (the stack fold's, under the 7-day embargo)."""
    out = {}
    for cp in (11, 6):
        rows = []
        for race in races:
            end = pd.Timestamp(date.fromisoformat(race.fold) - timedelta(days=8))
            for i in range(N):
                race_id, horse_id = race.key(i)
                rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_id,
                        "member": f"stack_c4_v2_flat_r100q0-t{cp}",
                        "logp": float(np.log(race.p[cp][i])),
                        "p": float(race.p[cp][i]),
                        "member_fold": race.fold,
                        "member_train_end": end,
                    }
                )
        out[cp] = pd.DataFrame(rows)
    return out


def redrawn(races: list[Race], which: Callable[[Race, datetime], bool], seed: int) -> list[Race]:
    """`races` with every Team-Nave board `which(race, stamp)` names redrawn (other odds), every
    other board, the exports and the outcomes kept."""
    rng = np.random.default_rng(seed)
    out = []
    for race in races:
        history = {
            stamp: (odds * rng.uniform(0.5, 1.8, N) if which(race, stamp) else odds.copy())
            for stamp, odds in race.history.items()
        }
        out.append(replace(race, history=history))
    return out


def redraw_export(member: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.5, len(member))
    p = p / pd.Series(p).groupby(member["race_id"].to_numpy()).transform("sum").to_numpy()
    return member.assign(p=p, logp=np.log(p))


def table_keys(table: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(table["race_id"].astype(str), table["horse_id"].astype(str), strict=True))


def by_key(table: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    return dict(zip(table_keys(table), table[column].to_numpy(dtype=float), strict=True))


def by_race(table: pd.DataFrame, column: str) -> dict[str, object]:
    """`column`'s one value per race (it must not vary within a race)."""
    out = {}
    for race, value in zip(table["race_id"].astype(str), table[column], strict=True):
        assert out.get(race, value) == value, f"{column} varies within {race}"
        out[race] = value
    return out


def utc(value) -> datetime:
    return pd.Timestamp(value).tz_convert("UTC").to_pydatetime()


def same_rows(a: pd.DataFrame, b: pd.DataFrame, columns) -> list[str]:
    """The columns on which two tables of the same runners differ (keys in any order)."""
    assert sorted(table_keys(a)) == sorted(table_keys(b)), "other runners"
    off = []
    for column in columns:
        x, y = by_key(a, column), by_key(b, column)
        if [k for k in x if not same(x[k], y[k])]:
            off.append(column)
    return off


# --------------------------------------------------------------------------- 1. the spec


def expected_variants() -> dict[str, str]:
    """variant -> role: 12 flags, 3 stages and 3 stage placebos, 3 updates, 2 timed, 2 dynamic and
    the comparator: 26."""
    out = {f"flag@{k}": "flag" for k in KS}
    for k in PLAYABLE:
        out[f"stage@{k}"] = "stage"
        out[f"stage_placebo@{k}"] = "stage_placebo"
    for k, k2 in UPDATES:
        out[f"update@{k}->{k2}"] = "update"
    for scenario in SCENARIOS:
        out[f"timed@D:{scenario}"] = "timed"
        out[f"dynamic@D:{scenario}"] = "dynamic"
    out["watch_confirm@11->6"] = "comparator"
    return out


def test_the_v2_spec_freezes_the_owner_choices():
    """Owner decisions 1-5 and 9 as the frozen body states them: the family, the ¥1,000 flat stake
    and no race-day cap (research_day_cap_yen null), the fixed margin 0.05 on the 80% Win rate
    (ratio 1.3125, no threshold search) and the projection it is applied to, the placer's close
    and margin, the curve's ks and the playable boards T-6, T-3 and T-2, both nulls' seeds and
    bands, the +5% power figure, the one-sided bounds and the stage's terms; 26 variants; the hash
    moves with every pre-registered choice."""
    module = ft2()
    from horsetrack.countries.japan.frame.blocks import tn_late

    assert module.FAMILY == "japan-flag-timing-v2" and module.TICKET == 1134
    assert tuple(module.KS) == tuple(tn_late.KS) == KS
    assert tuple(module.PLAYABLE) == PLAYABLE
    assert issubclass(module.FamilyNotFrozen, Exception)
    spec = module.flag_spec()
    assert spec.family_id == module.FAMILY
    assert (spec.stake_yen, spec.placer_close_s, spec.placer_margin_s) == (
        STAKE,
        CLOSE_S,
        PLACER_MARGIN_S,
    ), "betting.yaml's flat stake and placer times"
    assert spec.margin == pytest.approx(MARGIN) and spec.win_payout_rate == pytest.approx(TAKE)
    assert tuple(int(s) for s in spec.null_seeds) == tuple(nulls.NULL_SEEDS)

    body = module.family_spec(spec)
    assert json.loads(json.dumps(body)) == body, "the frozen spec is plain JSON"
    assert body["family_id"] == module.FAMILY and int(body["ticket"]) == 1134
    assert int(body["stake_yen"]) == STAKE
    assert "research_day_cap_yen" in body and body["research_day_cap_yen"] is None, "no cap"
    assert body["margin"] == pytest.approx(MARGIN)
    assert body["win_payout_rate"] == pytest.approx(TAKE)
    assert body["ratio_threshold"] == pytest.approx(THRESHOLD)
    assert body.get("projection"), "the body names O_final's projection"
    assert (int(body["placer_close_s"]), int(body["placer_margin_s"])) == (CLOSE_S, PLACER_MARGIN_S)
    assert [int(k) for k in body["ks"]] == list(KS)
    assert [int(k) for k in body["playable_ks"]] == list(PLAYABLE)
    assert [int(s) for s in body["nulls"]["seeds"]] == list(nulls.NULL_SEEDS)
    assert [float(e) for e in body["nulls"]["odds_edges"]] == list(nulls.ODDS_EDGES)
    for key, value in POWER.items():
        assert body["bets_needed"][key] == pytest.approx(value), key
    held = load_country_yaml("japan", "scoring")["bootstrap"]
    assert body["bootstrap"]["level"] == pytest.approx(float(held["level"]))
    assert body["bootstrap"]["sided"] == "one-sided"
    terms = [str(t) for t in body["stage"]["terms"]]
    assert {"rho", "velocity", "acceleration"} <= set(terms), terms
    assert any("age_s" in t for t in terms), f"the board's age is a stage input: {terms}"
    assert body["variants"]["run"] == module.variant_count(spec) == len(expected_variants()) == 26

    overrides = (
        {},
        {"margin": 0.06},
        {"seed": 1},
        {"null_seeds": OTHER_SEEDS},
        {"stage_ridge": 3.0},
        {"k_grid": (1.1, 1.2)},
        {"move_c": 0.05},
        {"stake_yen": 500},
        {"n_min": 7},
    )
    hashes = {_spec_hash(module.family_spec(module.flag_spec(**o))) for o in overrides}
    assert len(hashes) == len(overrides), "the frozen spec moves with every pre-registered field"
    wider = module.family_spec(module.flag_spec(margin=0.06))
    assert wider["ratio_threshold"] == pytest.approx(1.06 / TAKE)


def test_the_spec_takes_the_stake_and_the_placer_times_from_betting_yaml(tmp_path):
    """The stake, 即PAT's close and the placer's margin are betting.yaml's when the spec is made
    (never constants of the module): another betting.yaml, another spec and body."""
    module = ft2()
    default = _spec_hash(module.family_spec(module.flag_spec()))
    with DC.research_config(
        tmp_path / "config", None, flat_stake_yen=700, placer_close_s=50, placer_margin_s=30
    ):
        spec = module.flag_spec()
        body = module.family_spec(spec)
    assert (spec.stake_yen, spec.placer_close_s, spec.placer_margin_s) == (700, 50, 30)
    assert (int(body["stake_yen"]), int(body["placer_close_s"]), int(body["placer_margin_s"])) == (
        700,
        50,
        30,
    )
    assert body["research_day_cap_yen"] is None
    assert _spec_hash(body) != default


# --------------------------------------------------------------------------- 2. the boards

SMALL_BLANK = {1: {3}, 2: {6}, 5: {11}}  # race index -> its blocks without a board
SMALL_GAP = 7  # a vendor-gap race: no board at any k
SMALL_UNPRICED = 4  # its last runner is unpriced on the boards from post - 4 on
SMALL_LATE = 9  # Team-Nave's history holds only its post - 7, post - 6 and post - 3 boards


def small_keep(index: int, m: int, draw: float) -> bool:
    if index == SMALL_LATE:
        return m in (7, 6, 3)
    return default_keep(index, m, draw)


@pytest.fixture(scope="module")
def small() -> World:
    return make_world(
        seed=7,
        folds=("2021-01-01", "2021-04-01"),
        offsets=(5, 12),
        races_per_venue=3,
        keep=small_keep,
        blank=lambda i: SMALL_BLANK.get(i, set()),
        unpriced=lambda i, m: {N - 1} if i == SMALL_UNPRICED and m <= 4 else set(),
        gap=lambda i: i == SMALL_GAP,
    )


def _race_of(world: World, index: int) -> Race:
    return next(r for r in world.races if r.index == index)


def test_board_table_reads_the_board_of_its_own_k_and_never_a_later_one(small):
    """For every k of the curve: one row per runner priced on the k block's board (an unpriced
    runner has none), ln_q the board's normalised 1 / O, p the export at or before post - k, r and
    rho from them, offset_s the board's post - stamp and age_s the block's (post - k) - stamp.
    Redrawing every Team-Nave board stamped after post - k, the final price and (for k >= 7) the
    T-6 export leaves the k table unchanged; redrawing the k board itself changes it."""
    module = ft2()
    for k in KS:
        got = module.board_table(small.frame, small.members, k=k)
        assert {"race_id", "horse_id", "member_fold", "executable", *DECISION} <= set(got.columns)
        assert len(set(table_keys(got))) == len(got), f"k={k}: a runner twice"
        want = {r.race_id for r in small.races if r.block(k) is not None}
        assert {str(r) for r in got["race_id"]} == want, f"k={k}: the races with a board at k"
        cols = {c: by_key(got, c) for c in DECISION}
        for race in small.races:
            named = race.block(k)
            if named is None:
                continue
            stamp = named[0]
            ln_q, p = ln_share(race.history[stamp]), race.p[p_source(k)]
            whole = bool(np.isfinite(ln_q).all())
            for i in range(N):
                key = race.key(i)
                if not math.isfinite(ln_q[i]):
                    assert key not in cols["ln_q"], f"k={k}: an unpriced runner {key} has a row"
                    continue
                assert same(cols["ln_q"][key], ln_q[i]), (k, key, cols["ln_q"][key], ln_q[i])
                assert same(cols["offset_s"][key], race.offset(stamp)), (k, key)
                cut = race.post - timedelta(minutes=k)
                assert same(cols["age_s"][key], (cut - stamp).total_seconds()), (k, key)
                if not whole:
                    continue  # p over a field the board no longer prices: not pinned
                assert same(cols["p"][key], p[i]), (k, key, "p from the export at post - k")
                assert same(cols["r"][key], p[i] / math.exp(ln_q[i])), (k, key)
                assert same(cols["rho"][key], math.log(p[i]) - ln_q[i]), (k, key)

        def after(race: Race, stamp: datetime, k=k) -> bool:
            return stamp > race.post - timedelta(minutes=k)

        later = world_of(redrawn(small.races, after, seed=k))
        frame = later.frame.assign(
            ln_q_final=np.random.default_rng(k).normal(-2.0, 1.0, len(later.frame))
        )
        members = dict(later.members)
        if k >= 7:
            members[6] = redraw_export(members[6], seed=k)
        again = module.board_table(frame, members, k=k)
        off = same_rows(got, again, DECISION)
        assert not off, f"k={k}: {off} read a board after post - {k} or a later export"

        def own(race: Race, stamp: datetime, k=k) -> bool:
            named = race.block(k)
            return named is not None and stamp == named[0]

        moved = world_of(redrawn(small.races, own, seed=100 + k))
        mine = module.board_table(moved.frame, moved.members, k=k)
        before, after_ = by_key(got, "ln_q"), by_key(mine, "ln_q")
        changed = [key for key in before if not same(before[key], after_[key])]
        assert changed, f"k={k} ignores its own board"


def test_velocity_and_acceleration_come_from_distinct_stamps_never_interpolated(small):
    """The board's motion (owner decision 5): velocity is the ln-share change from the race's
    previous distinct board per elapsed minute between the two stamps (a three-minute gap is
    divided by three), acceleration 2 (velocity - the velocity before) / the minutes from the
    second previous board, only with three distinct boards; NaN without them. Two blocks naming one
    stamp name one board: a race that lost its post - 2 board decides T-2 on the post - 3 board
    with T-3's motion, never a zero move between two polls."""
    module = ft2()
    gaps = 0
    tables = {k: module.board_table(small.frame, small.members, k=k) for k in KS}
    for k in KS:
        vel, acc = by_key(tables[k], "velocity"), by_key(tables[k], "acceleration")
        for race in small.races:
            named = race.block(k)
            if named is None:
                continue
            want_v, want_a = race.motion(named[0])
            earlier = sorted(s for s in race.visible() if s < named[0])
            if k in PLAYABLE and earlier and minutes(named[0], earlier[-1]) >= 2:
                gaps += 1
            for i in range(N):
                key = race.key(i)
                if key not in vel:
                    continue
                assert same(vel[key], want_v[i]), (k, key, vel[key], want_v[i])
                assert same(acc[key], want_a[i]), (k, key, acc[key], want_a[i])
    assert gaps, "premise: a playable board two or more minutes after the board before it"

    late = _race_of(small, SMALL_LATE)

    def rows(k: int, column: str) -> np.ndarray:
        table = tables[k]
        return table.loc[table["race_id"].astype(str) == late.race_id, column].to_numpy(float)

    assert len(rows(7, "velocity")) and np.isnan(rows(7, "velocity")).all(), "one board: no move"
    assert np.isfinite(rows(6, "velocity")).all(), "two boards: a velocity"
    assert np.isnan(rows(6, "acceleration")).all(), "two boards: no acceleration"
    assert np.isfinite(rows(3, "acceleration")).all(), "three boards: an acceleration"

    shared = [
        r for r in small.races if r.block(2) and r.block(3) and r.block(2)[0] == r.block(3)[0]
    ]
    assert shared, "premise: a race whose T-2 and T-3 blocks name one board"
    v2, v3 = by_key(tables[2], "velocity"), by_key(tables[3], "velocity")
    for race in shared:
        for i in range(N):
            key = race.key(i)
            if key in v3 and math.isfinite(v3[key]):
                assert same(v2[key], v3[key]) and v3[key] != 0.0, (key, v2[key], v3[key])


def test_a_t2_board_counts_only_when_it_is_out_before_the_close_with_the_margin(small):
    """Owner decision 2: a board counts (executable) only when its stamp + lag + the placer's
    margin (20 s) is before post - 60 s (即PAT's close), the lag the block's win_avail_utc. At T-2
    that holds for some races and not for others; at T-6 and T-3 always; at T-1 only where the
    block names an older board (flag@1 stays descriptive whatever it says). The close and margin
    are the arguments' (betting.yaml's by default): a 60 s margin moves the line."""
    module = ft2()
    seen = {True: 0, False: 0}
    for k in (*PLAYABLE, 1):
        flags = by_race(module.board_table(small.frame, small.members, k=k), "executable")
        for race in small.races:
            named = race.block(k)
            if named is None:
                continue
            want = race.executable(named[0])
            assert bool(flags[race.race_id]) is want, (k, race.race_id, race.offset(named[0]))
            if k == 2:
                seen[want] += 1
            elif k in (6, 3):
                assert want, f"premise: every T-{k} board is out in time"
    assert seen[True] and seen[False], f"premise: T-2 boards both ways {seen}"

    wide = by_race(module.board_table(small.frame, small.members, k=2, margin_s=60), "executable")
    moved = 0
    for race in small.races:
        named = race.block(2)
        if named is None:
            continue
        want = race.offset(named[0]) - LAG["nominal"] - 60 > CLOSE_S
        assert bool(wide[race.race_id]) is want, (race.race_id, race.offset(named[0]))
        moved += want != race.executable(named[0])
    assert moved, "premise: the wider margin drops a T-2 board"


def test_a_missing_board_drops_the_race_at_that_k_and_is_never_filled_in(small):
    """A race whose k block holds no board is not in the k table, while its neighbouring ks keep
    it; a vendor-gap race is in no table and has no timed board; no row carries a filled-in
    share."""
    module = ft2()
    tables = {k: module.board_table(small.frame, small.members, k=k) for k in KS}
    races = {k: set(t["race_id"].astype(str)) for k, t in tables.items()}
    for index, ks in SMALL_BLANK.items():
        race = _race_of(small, index)
        for k in ks:
            assert race.race_id not in races[k], (index, k, "a blank block was filled")
            others = [j for j in KS if j not in ks and race.block(j) is not None]
            assert others and all(race.race_id in races[j] for j in others), (index, k)
    gap = _race_of(small, SMALL_GAP)
    assert not gap.history, "premise: the vendor-gap race has no board"
    assert all(gap.race_id not in held for held in races.values())
    for lag in LAG.values():
        timed = module.timed_table(small.frame, small.members, lag_s=lag)
        assert gap.race_id not in set(timed["race_id"].astype(str))
    for k, table in tables.items():
        values = table[["ln_q", "p", "r"]].to_numpy(dtype=float)
        assert np.isfinite(values).all(), f"k={k}: a row without its board's price"


def test_the_timed_board_is_the_latest_out_by_the_cutoff_under_each_lag(small):
    """Owner decisions 6 and 7: D = post - 即PAT's close (60 s) - the placer's margin (20 s); the
    timed board is the race's latest distinct Win board with stamp + lag <= D, at the nominal and
    at the adverse lag. Its rows: ln_q, p (the T-6 export), r, rho, velocity and acceleration from
    that board and the boards before it, offset_s = post - stamp and age_s = D - stamp. A board
    out after D is never read: redrawing those leaves the table unchanged. The adverse lag picks
    an earlier board in some races; a wider margin moves D."""
    module = ft2()
    picks = {}
    for scenario, lag in LAG.items():
        got = module.timed_table(small.frame, small.members, lag_s=lag)
        assert {"race_id", "horse_id", "stamp_utc", *DECISION} <= set(got.columns)
        want = {r.race_id: r.timed(lag) for r in small.races if r.timed(lag) is not None}
        stamps = {race: utc(s) for race, s in by_race(got, "stamp_utc").items()}
        assert stamps == want, (scenario, sorted(set(stamps) ^ set(want)))
        cols = {c: by_key(got, c) for c in DECISION}
        for race in small.races:
            stamp = want.get(race.race_id)
            if stamp is None:
                continue
            ln_q = ln_share(race.history[stamp])
            velocity, acceleration = race.motion(stamp)
            whole = bool(np.isfinite(ln_q).all())
            for i in range(N):
                key = race.key(i)
                if not math.isfinite(ln_q[i]):
                    assert key not in cols["ln_q"], (scenario, key)
                    continue
                assert same(cols["ln_q"][key], ln_q[i]), (scenario, key)
                assert same(cols["offset_s"][key], race.offset(stamp)), (scenario, key)
                assert same(cols["age_s"][key], race.offset(stamp) - CUTOFF_S), (scenario, key)
                assert same(cols["velocity"][key], velocity[i]), (scenario, key)
                assert same(cols["acceleration"][key], acceleration[i]), (scenario, key)
                if whole:
                    p = race.p[6][i]
                    assert same(cols["p"][key], p), (scenario, key, "p from the T-6 export")
                    assert same(cols["r"][key], p / math.exp(ln_q[i])), (scenario, key)
                    assert same(cols["rho"][key], math.log(p) - ln_q[i]), (scenario, key)

        def unseen(race: Race, stamp: datetime, lag=lag) -> bool:
            return race.offset(stamp) < CUTOFF_S + lag  # out after D

        hidden = world_of(redrawn(small.races, unseen, seed=int(lag)))
        again = module.timed_table(hidden.frame, hidden.members, lag_s=lag)
        off = same_rows(got, again, DECISION)
        assert not off, f"{scenario}: {off} read a board out after D"
        picks[scenario] = want
    assert any(picks["nominal"][r] != picks["adverse"].get(r) for r in picks["nominal"]), (
        "premise: the adverse lag picks another board somewhere"
    )
    late = [
        r
        for r in small.races
        if r.block(2) and not r.executable(r.block(2)[0]) and r.race_id in picks["nominal"]
    ]
    assert late and all(picks["nominal"][r.race_id] < r.block(2)[0] for r in late), (
        "premise: a post - 2 board not out by D is passed over for an earlier one"
    )

    wide = module.timed_table(small.frame, small.members, lag_s=LAG["nominal"], margin_s=40)
    got = {race: utc(s) for race, s in by_race(wide, "stamp_utc").items()}
    want = {
        r.race_id: r.timed(LAG["nominal"], margin_s=40)
        for r in small.races
        if r.timed(LAG["nominal"], margin_s=40) is not None
    }
    assert got == want
    assert got != picks["nominal"], "premise: a 40 s margin moves D"


# --------------------------------------------------------------------------- 3. the stage

STAGE_FOLDS = ("2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01")
STAGE_BOARDS = (6, 3)
STAGE_TERMS = ("rho", "velocity", "acceleration")
BETA = {"rho": 0.8, "velocity": 1.5, "acceleration": -0.6}
SPREAD = {"rho": 0.5, "velocity": 0.4, "acceleration": 0.4}


def stage_days(i: int) -> list[date]:
    """Fold i's race days: two early ones and two 14 and 10 days before the next fold's start."""
    start = date.fromisoformat(STAGE_FOLDS[i])
    nxt = (
        date.fromisoformat(STAGE_FOLDS[i + 1])
        if i + 1 < len(STAGE_FOLDS)
        else start + timedelta(days=92)
    )
    return [
        start + timedelta(days=5),
        start + timedelta(days=40),
        nxt - timedelta(days=14),
        nxt - timedelta(days=10),
    ]


def stage_table(seed: int, *, races_per_day: int) -> pd.DataFrame:
    """Races of 8 runners on two boards each (k 6 and 3, one winner): the winner drawn from
    softmax(ln_q + sum beta x) on the T-6 board, and the T-3 board's shares and terms drawn so that
    its own softmax(ln_q + sum beta x) is the same distribution (both choice sets follow the
    stage)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, fold in enumerate(STAGE_FOLDS):
        for day in stage_days(i):
            for r in range(races_per_day):
                race_id = f"S{day:%Y%m%d}{r:03d}"
                ln_q = log_norm(rng.normal(0.0, 1.0, N))
                x = {t: rng.normal(0.0, SPREAD[t], N) for t in STAGE_TERMS}
                utility = ln_q + sum(BETA[t] * x[t] for t in STAGE_TERMS)
                winner = int(np.argmax(utility + rng.gumbel(size=N)))
                for j, k in enumerate(STAGE_BOARDS):
                    if j:
                        x = {t: rng.normal(0.0, SPREAD[t], N) for t in STAGE_TERMS}
                        ln_q = log_norm(utility - sum(BETA[t] * x[t] for t in STAGE_TERMS))
                    for h in range(N):
                        rows.append(
                            {
                                "race_id": race_id,
                                "horse_id": f"{race_id}-{h}",
                                "k": k,
                                "member_fold": fold,
                                "race_date": day,
                                "ln_q": float(ln_q[h]),
                                **{t: float(x[t][h]) for t in STAGE_TERMS},
                                "won": int(h == winner),
                                "starter": True,
                            }
                        )
    return pd.DataFrame(rows)


def _rewin(table: pd.DataFrame, at: np.ndarray) -> pd.DataFrame:
    """The races of the rows `at` won by their lowest-rho runner on the T-6 board (on both
    boards: one race, one winner)."""
    out = table.copy()
    races = set(out.loc[at, "race_id"])
    hit = out["race_id"].isin(races).to_numpy()
    first = out.loc[hit & (out["k"].to_numpy() == STAGE_BOARDS[0])]
    lowest = first.loc[first.groupby("race_id")["rho"].idxmin()]
    winner = dict(zip(lowest["race_id"], lowest["horse_id"], strict=True))
    won = out["won"].to_numpy().copy()
    won[hit] = [
        int(winner[r] == h)
        for r, h in zip(out.loc[hit, "race_id"], out.loc[hit, "horse_id"], strict=True)
    ]
    out["won"] = won
    return out


def _days_of(table: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(pd.Series(table["race_date"].to_numpy())).dt.date.to_numpy()


def test_fit_stage_takes_each_race_and_board_as_one_choice_set_and_recovers_its_terms():
    """The pooled stage (owner decision 5): `models.meta`'s conditional logit with the offset at
    coefficient 1 and one coefficient per term (no other), each race x board its own choice set.
    On races drawn from softmax(ln_q + 0.8 rho + 1.5 velocity - 0.6 acceleration) on both boards it
    recovers the three."""
    module = ft2()
    table = stage_table(11, races_per_day=100)
    fit = module.fit_stage(table, terms=STAGE_TERMS)
    coef = {str(k): float(v) for k, v in fit.coef.items()}
    assert set(coef) == set(STAGE_TERMS), f"the stage's terms: {sorted(coef)}"
    for term, beta in BETA.items():
        assert coef[term] == pytest.approx(beta, abs=0.2), (term, coef[term], beta)


def test_oof_stage_reads_only_earlier_folds_up_to_each_folds_train_end():
    """Protocol 2 (owner decisions 1 and 5): a fold's stage p comes from the stage fitted on the
    earlier folds' starters on race days at or before that fold's train_end (here 12 days before
    its start, beyond the 7-day embargo): the first fold has none, each scored race x board sums to
    1, a race x board with a NaN term has none (its other board kept). Reversing the winners of
    the later folds, or of the day 10 days before a fold (after its train_end, though outside 7
    days), leaves the fold's p unchanged; reversing those 14 days before it, or of the first fold,
    changes it; with train_ends 9 days before, the day 10 days before is read."""
    module = ft2()
    table = stage_table(3, races_per_day=30)
    ends = {f: date.fromisoformat(f) - timedelta(days=12) for f in STAGE_FOLDS}
    fold = table["member_fold"].to_numpy()
    days = _days_of(table)

    def oof(t: pd.DataFrame, train_ends=ends) -> np.ndarray:
        return np.asarray(
            module.oof_stage(t, terms=STAGE_TERMS, train_ends=train_ends), dtype=float
        )

    p = oof(table)
    assert p.shape == (len(table),)
    assert np.isnan(p[fold == STAGE_FOLDS[0]]).all(), "the first fold has no earlier rows"
    scored = fold != STAGE_FOLDS[0]
    assert np.isfinite(p[scored]).all()
    sums = (
        pd.DataFrame({"race": table["race_id"], "k": table["k"], "p": p})
        .loc[scored]
        .groupby(["race", "k"])["p"]
        .sum()
    )
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9, err_msg="a race x board's p")

    at3 = fold == STAGE_FOLDS[2]
    late = _rewin(table, np.isin(fold, STAGE_FOLDS[2:]))
    np.testing.assert_allclose(oof(late)[at3], p[at3], atol=1e-12, err_msg="read a later fold")
    early = _rewin(table, fold == STAGE_FOLDS[0])
    assert np.abs(oof(early)[at3] - p[at3]).max() > 1e-3, "fold 3 ignores fold 1"

    start2 = date.fromisoformat(STAGE_FOLDS[1])
    after_end = days == start2 - timedelta(days=10)
    before_end = days == start2 - timedelta(days=14)
    assert after_end.any() and before_end.any()
    at2 = fold == STAGE_FOLDS[1]
    np.testing.assert_allclose(
        oof(_rewin(table, after_end))[at2],
        p[at2],
        atol=1e-12,
        err_msg="fold 2's stage read a race day after its train_end",
    )
    assert np.abs(oof(_rewin(table, before_end))[at2] - p[at2]).max() > 1e-3
    nine = {f: date.fromisoformat(f) - timedelta(days=9) for f in STAGE_FOLDS}
    p9 = oof(table, nine)
    assert np.abs(oof(_rewin(table, after_end), nine)[at2] - p9[at2]).max() > 1e-3, (
        "train_ends 9 days before read the day 10 days before"
    )

    race = table.loc[at3, "race_id"].iloc[0]
    holed = table.copy()
    hole = np.flatnonzero((holed["race_id"] == race).to_numpy() & (holed["k"] == 3).to_numpy())
    holed.loc[hole[0], "acceleration"] = np.nan
    q = oof(holed)
    mine = (holed["race_id"] == race).to_numpy()
    assert np.isnan(q[mine & (holed["k"] == 3).to_numpy()]).all(), "a NaN term was filled"
    assert np.isfinite(q[mine & (holed["k"] == 6).to_numpy()]).all(), "its other board lost p"


def test_permute_within_race_moves_values_within_each_race_and_board():
    """The stage placebo's permutation: the named columns move together among each race x board's
    rows (each keeps its values and their pairing), every other column and the row order stay,
    most groups change, the seed decides it."""
    module = ft2()
    rng = np.random.default_rng(1134)
    rows = []
    for race in range(60):
        n = int(rng.integers(5, 12))
        for k in STAGE_BOARDS:
            for i in range(n):
                rows.append(
                    {
                        "race_id": f"P{race:03d}",
                        "horse_id": f"P{race:03d}-{i:02d}",
                        "k": k,
                        "velocity": rng.normal(),
                        "acceleration": rng.normal(),
                        "untouched": float(race * 1000 + k * 100 + i),
                    }
                )
    table = pd.DataFrame(rows)
    columns = ["velocity", "acceleration"]
    out = module.permute_within_race(table, columns, seed=5)
    assert list(zip(out["race_id"], out["horse_id"], out["k"], strict=True)) == list(
        zip(table["race_id"], table["horse_id"], table["k"], strict=True)
    ), "the rows stay in their order"
    kept = [c for c in table.columns if c not in columns]
    pd.testing.assert_frame_equal(out[kept].reset_index(drop=True), table[kept])
    changed = 0
    for (race, k), group in table.groupby(["race_id", "k"], sort=True):
        at = ((out["race_id"] == race) & (out["k"] == k)).to_numpy()
        moved = sorted(zip(out.loc[at, "velocity"], out.loc[at, "acceleration"], strict=True))
        values = sorted(zip(group["velocity"], group["acceleration"], strict=True))
        assert moved == values, (race, k, "values left their race x board or their pair")
        changed += int(not np.allclose(out.loc[at, "velocity"], group["velocity"]))
    assert changed >= 100, f"only {changed} of 120 race x boards permuted"
    again = module.permute_within_race(table, columns, seed=5)
    pd.testing.assert_frame_equal(again.reset_index(drop=True), out.reset_index(drop=True))
    other = module.permute_within_race(table, columns, seed=6)
    assert not np.allclose(other["velocity"].to_numpy(float), out["velocity"].to_numpy(float))


# --------------------------------------------------------------------------- 4. the run

RUN_GAP = 13  # a vendor-gap race of the run's world: no board at any k


def make_run_world() -> World:
    return make_world(
        seed=1134,
        folds=RUN_FOLDS,
        offsets=(5, 33, 61),
        races_per_venue=5,
        late=True,
        gap=lambda i: i == RUN_GAP,
    )


def run_spec(**overrides):
    fields = dict(k_grid=(FLAG_K,), n_min=1, n_boot=50, seed=1134, null_seeds=SEEDS)
    return ft2().flag_spec(**(fields | overrides))


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def write_lag() -> None:
    """The synthetic Team-Nave lag file under the data directory (the parity's own writer)."""
    parity.write_lag_file(
        {"lag_s": LAG["nominal"], "adverse_lag_s": LAG["adverse"], "quantile": 0.9, "n_boards": 9}
    )
    held = parity.load_lag()
    assert (held.lag_s, held.adverse_lag_s) == (LAG["nominal"], LAG["adverse"])


@dataclass
class _Run:
    spec: object
    registry: Registry
    result: object
    data_dir: Path
    error: BaseException | None = None
    extra: dict = field(default_factory=dict)

    def records(self) -> list:
        return [r for r in self.registry.records() if r.family_id == self.spec.family_id]

    def by_variant(self) -> dict:
        return {r.variant: r for r in self.records()}


def _do_run(root: Path, world: World, *, lag: bool = True, expect_error: bool = False) -> _Run:
    module = ft2()
    spec = run_spec()
    registry = new_registry(root)
    data_dir = root / "data"
    frame, members = world.inputs()
    result, error = None, None
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        if lag:
            write_lag()
        module.freeze(registry, spec)
        try:
            result = module.run(
                frame, members, spec=spec, registry=registry, out_dir=data_dir / "reports" / "ft"
            )
        except Exception as exc:  # noqa: BLE001 - the failure path is under test
            if not expect_error:
                raise
            error = exc
    return _Run(spec, registry, result, data_dir, error)


# ---- the bets from first principles


def flagged(race: Race, stamp: datetime, src: int) -> list[int]:
    """The runners priced on the board `stamp` with p (the `src` export) / q >= 1.05 / 0.8."""
    ratio = race.p[src] / np.exp(ln_share(race.history[stamp]))
    return [int(i) for i in np.flatnonzero(np.isfinite(ratio) & (ratio >= THRESHOLD))]


def board(race: Race, k: int) -> datetime | None:
    """The race's decision board at k: its k block's, and at a playable k only when executable."""
    named = race.block(k)
    if named is None or (k in PLAYABLE and not race.executable(named[0])):
        return None
    return named[0]


def own_flag_bets(world: World, k: int) -> list[tuple[Race, int]]:
    """flag@k: on every development race with a board at k (executable at a playable k), in every
    stack fold (no threshold is picked), each runner flagged on it."""
    out = []
    for race in world.dev():
        stamp = board(race, k)
        if stamp is not None:
            out += [(race, i) for i in flagged(race, stamp, p_source(k))]
    return out


def own_update_bets(world: World, k: int, k2: int) -> list[tuple[Race, int]]:
    """update@k->k2: the watch flagged on the k board (frozen there), bet on the k2 board when its
    flag still stands; the races with both boards."""
    out = []
    for race in world.dev():
        first, second = board(race, k), board(race, k2)
        if first is None or second is None:
            continue
        still = set(flagged(race, second, p_source(k2)))
        out += [(race, i) for i in flagged(race, first, p_source(k)) if i in still]
    return out


def own_timed_bets(world: World, lag: float) -> list[tuple[Race, int]]:
    """timed@D: the flag (the T-6 export's p) on the latest board out by D at `lag`."""
    out = []
    for race in world.dev():
        stamp = race.timed(lag)
        if stamp is not None:
            out += [(race, i) for i in flagged(race, stamp, 6)]
    return out


def own_comparator_bets(world: World) -> list[tuple[Race, int]]:
    """#1045's watch-and-confirm: watched at T-11 (the T-11 export's p / q_11 >= the one grid
    point, from the second stack fold on), bet at T-6 when ln q_6 - ln q_11 > c."""
    out = []
    for race in world.dev():
        b11, b6 = race.block(11), board(race, 6)
        if b11 is None or b6 is None or race.fold == RUN_FOLDS[0]:
            continue
        l11, l6 = ln_share(race.history[b11[0]]), ln_share(race.history[b6])
        with np.errstate(invalid="ignore"):
            take = (race.p[11] / np.exp(l11) >= FLAG_K) & (l6 - l11 > MOVE_C)
        out += [(race, int(i)) for i in np.flatnonzero(take)]
    return out


def own_scores(bets: list[tuple[Race, int]]) -> dict[str, float]:
    paid = np.array([race.paid(i) for race, i in bets], dtype=float)
    top = np.sort(paid)[::-1]
    return {
        "n_bets": float(len(bets)),
        "return_per_100": float(paid.sum() / len(bets)),
        "n_meetings": float(len({race.meeting for race, _ in bets})),
        "return_without_top1": float(top[1:].sum() / len(bets)),
        "return_without_top5": float(top[5:].sum() / len(bets)),
    }


def own_by(bets: list[tuple[Race, int]], label: Callable[[Race], str]) -> dict[str, tuple]:
    groups: dict[str, list[float]] = {}
    for race, i in bets:
        groups.setdefault(label(race), []).append(race.paid(i))
    return {key: (len(v), float(np.mean(v))) for key, v in groups.items()}


def metrics_of(record) -> dict[str, float]:
    return {m.metric: float(m.value) for m in record.metrics}


def metric(record, name: str):
    return next((m for m in record.metrics if m.metric == name), None)


def own(record) -> tuple[int, float]:
    """The record's headline n_bets and return per 100 yen (NaN without a bet)."""
    m = metrics_of(record)
    n = int(m["n_bets"])
    return n, (m["return_per_100"] if n and "return_per_100" in m else math.nan)


@pytest.fixture(scope="module")
def world() -> World:
    out = make_run_world()
    for day in LATE_HOLDOUT:
        assert is_holdout_day("japan", day), f"premise: {day} is a holdout day"
    for day in {r.day for r in out.races} - set(LATE_HOLDOUT):
        assert not is_holdout_day("japan", day), f"premise: {day} is a development day"
    gap = _race_of(out, RUN_GAP)
    assert not gap.held and not gap.history, "premise: a development vendor-gap race"
    refunds = 0
    for k in KS:
        bets = own_flag_bets(out, k)
        assert len({r.meeting for r, _ in bets}) >= 4, f"premise: flag@{k} bets in meetings"
        if k in PLAYABLE:
            refunds += sum(not r.starter[i] for r, i in bets)
    assert refunds, "premise: a flagged runner is scratched after the decision"
    per_day = pd.Series([r.day for r, _ in own_flag_bets(out, 6)]).value_counts()
    assert per_day.max() * STAKE > 30_000, "premise: a ¥30,000 day cap would bind on flag@6"
    at2 = [r.executable(r.block(2)[0]) for r in out.dev() if r.block(2)]
    assert any(at2) and not all(at2), "premise: T-2 boards both in time and too late"
    nominal = [r for r in out.dev() if r.timed(LAG["nominal"])]
    assert any(r.timed(LAG["nominal"]) != r.timed(LAG["adverse"]) for r in nominal)
    rival = 0  # a runner the margin rule flags while p x the displayed odds stays below 1.05
    for race in out.dev():
        for k in PLAYABLE:
            stamp = board(race, k)
            if stamp is not None:
                odds = race.history[stamp]
                rival += sum(race.p[6][i] * odds[i] < 1.0 + MARGIN for i in flagged(race, stamp, 6))
    assert rival, "premise: p / q_k >= 1.05 / 0.8 and p x O_k >= 1.05 differ somewhere"
    for k, k2 in UPDATES:
        watch = {(r.race_id, i) for r, i in own_flag_bets(out, k) if board(r, k2) is not None}
        bets = {(r.race_id, i) for r, i in own_update_bets(out, k, k2)}
        assert bets and bets < watch, f"premise: update@{k}->{k2} drops some of its watch"
    assert len(own_comparator_bets(out)) >= 5, "premise: the comparator bets"
    return out


@pytest.fixture(scope="module")
def runs(world, tmp_path_factory) -> dict[str, _Run]:
    """The run on every race (two holdout days in the frame and the exports) and on the
    development races alone."""
    full = _do_run(tmp_path_factory.mktemp("full"), world)
    dev = _do_run(tmp_path_factory.mktemp("dev"), world.only_dev())
    return {"full": full, "dev": dev}


class _Untouchable:
    """A frame or export mapping a refused run must not touch."""

    def __getattr__(self, name):
        raise AssertionError(f"the run read .{name} before checking the frozen spec")

    def __getitem__(self, key):
        raise AssertionError("the run read [...] before checking the frozen spec")

    def __len__(self):
        raise AssertionError("the run read len() before checking the frozen spec")

    def __iter__(self):
        raise AssertionError("the run iterated before checking the frozen spec")


def _files(root: Path) -> set[Path]:
    return {p for p in root.rglob("*") if p.is_file()} if root.exists() else set()


@pytest.mark.parametrize("case", ("never frozen", "frozen with another spec", "v1 frozen"))
def test_run_refuses_before_the_family_is_frozen(case, tmp_path):
    """Definition of done 1: `run` refuses with FamilyNotFrozen unless v2 is frozen with exactly
    this spec (v1's freeze is another family), before it touches the frame or the exports, with no
    record appended and no file written."""
    module = ft2()
    spec = run_spec()
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        module.freeze(registry, run_spec(seed=1))
    elif case == "v1 frozen":
        from horsetrack.countries.japan.research import flag_timing as v1

        v1.freeze(registry, v1.flag_spec())
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        write_lag()
        before = _files(data_dir)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                _Untouchable(), _Untouchable(), spec=spec, registry=registry,
                out_dir=data_dir / "reports" / "ft",
            )  # fmt: skip
    assert [r for r in registry.records() if r.family_id == spec.family_id] == []
    assert _files(data_dir) == before, "a refused run wrote a file"


def test_every_variant_is_one_licensed_record_at_the_flat_stake_with_no_day_cap(runs):
    """Definition of done 1 and owner decision 1: one record per variant (26), each scored and
    licensed (Team-Nave is withheld), each at betting.yaml's ¥1,000 with no race-day cap
    (research_day_cap_yen null on the record), each named in the private report under out_dir."""
    run = runs["full"]
    records = run.records()
    got = {r.variant: str(r.params.get("role")) for r in records}
    assert len(records) == len(got) == 26, f"{len(records)} records, {len(got)} variants"
    assert got == expected_variants()
    for record in records:
        assert record.status == "scored", (record.variant, (record.notes or {}).get("error"))
        assert "teamnave" in record.sources and is_licensed_record(record), record.variant
        assert int(record.params["stake_yen"]) == STAKE, record.variant
        assert "research_day_cap_yen" in record.params, record.variant
        assert record.params["research_day_cap_yen"] is None, record.variant
    report = Path(run.result.report)
    assert report.is_file() and report.is_relative_to(run.data_dir / "reports" / "ft")
    text = report.read_text(encoding="utf-8")
    absent = [v for v in got if v not in text]
    assert not absent, f"the report leaves out {absent[:5]}"


def _check_scores(record, want: dict[str, float]) -> None:
    got = metrics_of(record)
    for name, value in want.items():
        assert name in got, f"{record.variant} has no {name}"
        assert got[name] == pytest.approx(value, rel=1e-9), (record.variant, name, got[name], value)


def test_each_board_flag_is_the_fixed_margin_rule_on_its_own_board(runs, world):
    """Owner decisions 3 and 4: flag@k for every k of the curve is Win ¥1,000 on each runner with
    p / q_k >= 1.05 / 0.8 on the k board (p from the export at or before post - k), in every stack
    fold (no threshold searched), a late scratch refunded, uncapped; at T-2 only on the boards out
    in time. Its bets, return, meetings and the return without the top 1 and top 5 payouts are the
    rule's. Playable at 6, 3 and 2 only; look-ahead at 15 only."""
    records = runs["full"].by_variant()
    for k in KS:
        record = records[f"flag@{k}"]
        assert int(float(record.params["k"])) == k
        assert record.params.get("playable") is (k in PLAYABLE), (k, record.params.get("playable"))
        assert record.params.get("lookahead") is (k == 15), k
        if k not in PLAYABLE:
            assert str(record.params.get("not_playable") or ""), f"flag@{k} does not say why"
        _check_scores(record, own_scores(own_flag_bets(world, k)))


def test_an_update_bets_the_frozen_earlier_watch_still_flagged_on_the_later_board(runs, world):
    """Owner decision 8 (Astra's point): update@k->k2 keeps the watch flagged on the k board fixed
    and bets those of it whose flag still stands on the k2 board, on the races with both boards;
    paired with flag@k (watch only) on the same races."""
    records = runs["full"].by_variant()
    for k, k2 in UPDATES:
        record = records[f"update@{k}->{k2}"]
        assert int(float(record.params["k"])) == k2 and int(float(record.params["watch_k"])) == k
        _check_scores(record, own_scores(own_update_bets(world, k, k2)))
        against = [str(p.get("against")) for p in record.params.get("pairings") or ()]
        assert f"flag@{k}" in against, (record.variant, against)
        assert metric(record, f"gain_per_100:flag@{k}") is not None, record.variant


def test_the_t11_watch_and_confirm_is_only_a_comparator(runs, world):
    """Owner decision 8: #1045's T-11 watch-and-confirm is one comparator record (watched at T-11
    at the walk-forward k_w, bet at T-6 when ln q_6 - ln q_11 > c); no rule of the study watches
    at T-11."""
    records = runs["full"].records()
    by = {r.variant: r for r in records}
    record = by["watch_confirm@11->6"]
    assert record.params.get("kind") == "comparator" and record.params.get("role") == "comparator"
    assert int(float(record.params["watch_k"])) == 11 and int(float(record.params["k"])) == 6
    _check_scores(record, own_scores(own_comparator_bets(world)))
    kinds = {r.params.get("role"): r.params.get("kind") for r in records}
    assert kinds["stage_placebo"] == "comparator"
    rules = {role for role, kind in kinds.items() if kind == "rule"}
    assert rules == {"flag", "stage", "update", "timed", "dynamic"}, kinds
    for r in records:
        if r.params.get("kind") == "rule" and r.params.get("watch_k") is not None:
            assert int(float(r.params["watch_k"])) in PLAYABLE, r.variant


def _offset_rows(table: pd.DataFrame, variant: str) -> dict[int, tuple[int, int]]:
    rows = table.loc[table["variant"].astype(str) == variant]
    return {
        int(m): (int(n), int(b))
        for m, n, b in zip(rows["offset_min"], rows["n_races"], rows["n_bets"], strict=True)
        if int(n) > 0
    }


def _own_offsets(
    world: World, stamp_of: Callable[[Race], datetime | None], bets: list[tuple[Race, int]]
) -> dict[int, tuple[int, int]]:
    races: dict[int, int] = {}
    n: dict[int, int] = {}
    where = {}
    for race in world.dev():
        stamp = stamp_of(race)
        if stamp is None:
            continue
        minute = int(race.offset(stamp) // 60)
        where[race.race_id] = minute
        races[minute] = races.get(minute, 0) + 1
    for race, _ in bets:
        n[where[race.race_id]] = n.get(where[race.race_id], 0) + 1
    return {m: (races[m], n.get(m, 0)) for m in races}


def test_the_timed_variant_decides_on_the_latest_board_out_by_the_cutoff(runs, world):
    """Definition of done 5 and owner decision 7: per race and arrival scenario the board decided
    on (result.timed) is the latest out by D under the nominal and the adverse lag, with its
    actual stamp offset and age; timed@D:<scenario> is the flag on it; and the result reports the
    playable and timed variants by the board's actual stamp offset (by_offset)."""
    run = runs["full"]
    by = run.by_variant()
    timed = run.result.timed
    assert {"race_id", "scenario", "stamp_utc", "offset_s", "age_s"} <= set(timed.columns)
    for scenario, lag in LAG.items():
        rows = timed.loc[timed["scenario"].astype(str) == scenario]
        want = {r.race_id: r for r in world.dev() if r.timed(lag) is not None}
        got = {
            str(race): (utc(stamp), float(offset), float(age))
            for race, stamp, offset, age in zip(
                rows["race_id"], rows["stamp_utc"], rows["offset_s"], rows["age_s"], strict=True
            )
        }
        assert set(got) == set(want), (scenario, sorted(set(got) ^ set(want))[:4])
        for race_id, race in want.items():
            stamp = race.timed(lag)
            assert got[race_id][0] == stamp, (scenario, race_id)
            assert same(got[race_id][1], race.offset(stamp)), (scenario, race_id)
            assert same(got[race_id][2], race.offset(stamp) - CUTOFF_S), (scenario, race_id)
        record = by[f"timed@D:{scenario}"]
        assert record.params.get("scenario") == scenario
        assert float(record.params["lag_s"]) == pytest.approx(lag)
        bets = own_timed_bets(world, lag)
        _check_scores(record, own_scores(bets))
        assert _offset_rows(run.result.by_offset, record.variant) == _own_offsets(
            world, lambda r, lag=lag: r.timed(lag), bets
        ), record.variant
    for k in PLAYABLE:
        bets = own_flag_bets(world, k)
        assert _offset_rows(run.result.by_offset, f"flag@{k}") == _own_offsets(
            world, lambda r, k=k: board(r, k), bets
        ), f"flag@{k}"


def _wi(record) -> float:
    found = metric(record, "winner_information")
    assert found is not None, f"{record.variant} has no winner information"
    return float(found.value)


def test_the_stage_and_dynamic_variants_are_scored_out_of_fold_with_their_placebos(runs):
    """Definition of done 3 and owner decisions 5 and 6: the pooled rate-of-change stage at T-6,
    T-3 and T-2, its placebo (velocity and acceleration permuted within race) and the dynamic
    variant (the stage on the latest board out by D) are out of fold: no bet in the first stack
    fold, bets after it. On races whose late money leans the winner beyond the final price, each
    stage's winner information beats its placebo's; each stage is paired with its placebo and
    with the flag on its board; the dynamic variant decides on the timed board (its races by
    stamp offset among the timed variant's)."""
    run = runs["full"]
    by = run.by_variant()
    first = RUN_FOLDS[0]
    variants = [f"{role}@{k}" for k in PLAYABLE for role in ("stage", "stage_placebo")]
    variants += [f"dynamic@D:{s}" for s in SCENARIOS]
    for variant in variants:
        record = by[variant]
        n, _ = own(record)
        assert n > 0, f"premise: {variant} bets"
        folds = record.params["by_fold"]
        assert int((folds.get(first) or {"n_bets": 0})["n_bets"]) == 0, f"{variant} in fold 1"
        assert sum(int(v["n_bets"]) for v in folds.values()) == n, variant
    for k in PLAYABLE:
        stage, placebo = by[f"stage@{k}"], by[f"stage_placebo@{k}"]
        assert _wi(stage) > _wi(placebo), (k, _wi(stage), _wi(placebo))
        against = {str(p.get("against")) for p in stage.params.get("pairings") or ()}
        assert {f"stage_placebo@{k}", f"flag@{k}"} <= against, (k, against)
    for scenario in SCENARIOS:
        timed = _offset_rows(run.result.by_offset, f"timed@D:{scenario}")
        dynamic = _offset_rows(run.result.by_offset, f"dynamic@D:{scenario}")
        assert dynamic, f"dynamic@D:{scenario} has no races by stamp offset"
        for minute, (n_races, _) in dynamic.items():
            assert minute in timed and n_races <= timed[minute][0], (scenario, minute)


SEEDS_N = len(SEEDS)


def entry(record, name: str) -> dict:
    held = record.params.get("nulls")
    assert isinstance(held, dict), f"{record.variant}: no nulls on the record"
    assert name in held, f"{record.variant}: no {name} null on the record"
    return held[name]


def check_entry(e: dict, *, n_policy: int, r_policy: float, what) -> None:
    """#1148's entry: the spec's seeds, per seed its bets and return, their mean and the p of the
    policy's own return."""
    assert not e.get("error"), (what, e.get("error"))
    assert [int(s) for s in e["seeds"]] == list(SEEDS), (what, e["seeds"])
    n, r = list(e["n_bets"]), list(e["return_per_100"])
    assert len(n) == len(r) == SEEDS_N, (what, len(n), len(r))
    finite = []
    for i, (ni, ri) in enumerate(zip(n, r, strict=True)):
        assert int(ni) == ni and ni >= 0, (what, i, ni)
        if ni == 0:
            assert ri is None, (what, i, "a seed without a bet has no return", ri)
        else:
            assert ri is not None and math.isfinite(float(ri)), (what, i, ri)
            finite.append(float(ri))
    if finite:
        assert e["mean"] == pytest.approx(float(np.mean(finite))), (what, e["mean"])
    if n_policy == 0 or not finite:
        assert e["p_value"] is None, (what, e["p_value"])
        return
    eps = 1e-9 * max(1.0, abs(r_policy))
    above = sum(x > r_policy + eps for x in finite)
    at_least = sum(x >= r_policy - eps for x in finite)
    lo, hi = (1 + above) / (1 + len(finite)), (1 + at_least) / (1 + len(finite))
    p = e["p_value"]
    assert p is not None and lo - 1e-12 <= float(p) <= hi + 1e-12, (what, p, lo, hi)


def own_bets_needed(sd: float) -> float:
    z = NormalDist().inv_cdf
    return ((z(1.0 - POWER["alpha"]) + z(POWER["power"])) * sd / POWER["edge"]) ** 2


def check_cash_and_power(record) -> None:
    """p against cash in [0, 1] and on the CI's side; bets_needed the +5% sample size at the SD."""
    n, _ = own(record)
    p = record.params.get("p_against_cash", "absent")
    sd = record.params.get("sd_per_100", "absent")
    needed = record.params.get("bets_needed", "absent")
    assert "absent" not in (p, sd, needed), (record.variant, p, sd, needed)
    if n == 0:
        assert p is None, (record.variant, p)
        return
    assert p is not None and 0.0 <= float(p) <= 1.0, (record.variant, p)
    ret = metric(record, "return_per_100")
    if ret.lo is not None and ret.lo > 100.0:
        assert float(p) < 0.5, (record.variant, "lower bound above cash", p)
    if ret.hi is not None and ret.hi < 100.0:
        assert float(p) > 0.5, (record.variant, "upper bound below cash", p)
    if n >= 2:
        x = own_bets_needed(float(sd))
        assert int(needed) in {math.ceil(x - 1e-9), math.ceil(x + 1e-9)}, (record.variant, sd)


def test_every_policy_records_both_nulls_against_cash_and_the_bets_for_plus_5(runs):
    """Owner decisions 1, 4 and 9: every record but the stage placebos carries the residual
    permutation null (placebo_full, every fitting step rerun) and the odds-matched null over the
    spec's 20 seeds, its p against cash and the bets a +5% edge needs at its SD. Every bet has its
    board's Win price, so each odds-matched seed draws as many runners as the policy bet; a policy
    that reads the stack's p (the flag, the stage, the dynamic variant, an update) bets otherwise
    on some permuted seed."""
    records = runs["full"].by_variant()
    for record in records.values():
        if record.params.get("role") == "stage_placebo":
            continue
        n, ret = own(record)
        for name in ("placebo_full", "odds_matched"):
            check_entry(entry(record, name), n_policy=n, r_policy=ret, what=(record.variant, name))
        assert [int(x) for x in entry(record, "odds_matched")["n_bets"]] == [n] * SEEDS_N, (
            record.variant
        )
        check_cash_and_power(record)
    for variant in ("flag@6", "flag@2", "stage@3", "dynamic@D:nominal", "update@6->2"):
        n, ret = own(records[variant])
        e = entry(records[variant], "placebo_full")
        pairs = list(zip(e["n_bets"], e["return_per_100"], strict=True))
        assert any(int(m) != n or r is None or abs(float(r) - ret) > 1e-9 for m, r in pairs), (
            variant,
            "every permuted seed returned the policy's own figures",
        )


def test_records_carry_winner_information_payout_concentration_and_stability(runs, world):
    """Owner decision 9: beside each return per ¥100, the winner log-loss gain at ln q_final with
    its interval (every flag and stage record), the year and fold stability (by_year, by_fold: the
    rule's own bets and returns per year and per stack fold), the return without the top 1 and top
    5 payouts, and the bounds labelled one-sided at the configured level (D7's 5/95)."""
    records = runs["full"].by_variant()
    held = load_country_yaml("japan", "scoring")["bootstrap"]
    for record in records.values():
        assert record.params.get("ci_level") == pytest.approx(float(held["level"])), record.variant
        assert record.params.get("ci_sided") == "one-sided", record.variant
        assert "return_without_top1" in metrics_of(record), record.variant
        assert "return_without_top5" in metrics_of(record), record.variant
    wi = [f"flag@{k}" for k in KS]
    wi += [f"{role}@{k}" for k in PLAYABLE for role in ("stage", "stage_placebo")]
    for variant in wi:
        found = metric(records[variant], "winner_information")
        assert found is not None and math.isfinite(found.value), variant
        assert found.lo is not None and found.hi is not None, f"{variant}: no interval"
        assert found.lo <= found.value <= found.hi and found.lo < found.hi, (variant, found)
        assert found.n > 0, variant
    for k in KS:
        record = records[f"flag@{k}"]
        bets = own_flag_bets(world, k)
        for key, label in (("by_fold", lambda r: r.fold), ("by_year", lambda r: str(r.day.year))):
            want = own_by(bets, label)
            got = record.params[key]
            assert set(want) <= set(got), (record.variant, key, sorted(got))
            for name, (n, ret) in want.items():
                assert int(got[name]["n_bets"]) == n, (record.variant, key, name)
                assert float(got[name]["return_per_100"]) == pytest.approx(ret), (key, name)
            for name in set(got) - set(want):
                assert int(got[name]["n_bets"]) == 0, (record.variant, key, name)
        assert len(own_by(bets, lambda r: str(r.day.year))) == 2, "premise: two years"


def test_coverage_counts_missing_and_non_executable_boards(runs, world):
    """A race without a board at k is dropped there and counted (n_missing_board, the vendor-gap
    race at every k), and at a playable k a race whose board is out too late is dropped and
    counted (n_not_executable), never filled from another board."""
    table = runs["full"].result.coverage
    got = {int(float(row["k"])): row for _, row in table.iterrows()}
    assert set(got) == set(KS)
    dev = world.dev()
    for k in KS:
        here = [r for r in dev if r.block(k) is not None]
        assert int(got[k]["n_races"]) == len(here), (k, int(got[k]["n_races"]), len(here))
        assert int(got[k]["n_missing_board"]) == len(dev) - len(here), k
        if k in PLAYABLE:
            late = sum(not r.executable(r.block(k)[0]) for r in here)
            assert int(got[k]["n_not_executable"]) == late, (k, got[k]["n_not_executable"], late)
    assert int(got[2]["n_not_executable"]) > 0, "premise: T-2 boards out too late"


def _same_metrics(a, b) -> bool:
    if len(a.metrics) != len(b.metrics):
        return False
    for x, y in zip(a.metrics, b.metrics, strict=True):
        if (x.fold, x.metric, x.n) != (y.fold, y.metric, y.n):
            return False
        for u, v in ((x.value, y.value), (x.lo, y.lo), (x.hi, y.hi)):
            if (u is None) != (v is None) or (u is not None and not same(u, v, 1e-12)):
                return False
    return True


def test_holdout_days_are_never_read(runs, world):
    """D14: a frame and exports carrying two holdout days (whose winners pay 1,000,000 yen) give
    exactly the records of the development races alone, variant for variant (metrics and both
    nulls), the same coverage and timed boards; the report names no holdout race or day; the
    holdout is never opened (LockedHoldout.open raises in the runs)."""
    full, dev = runs["full"].by_variant(), runs["dev"].by_variant()
    assert full and set(full) == set(dev)
    for variant, record in full.items():
        assert record.status == dev[variant].status, variant
        assert _same_metrics(record, dev[variant]), f"{variant} read a holdout day"
        assert record.params.get("nulls") == dev[variant].params.get("nulls"), variant
    pd.testing.assert_frame_equal(
        runs["full"].result.coverage.reset_index(drop=True),
        runs["dev"].result.coverage.reset_index(drop=True),
        check_dtype=False,
    )
    order = ["scenario", "race_id"]
    pd.testing.assert_frame_equal(
        runs["full"].result.timed.sort_values(order).reset_index(drop=True),
        runs["dev"].result.timed.sort_values(order).reset_index(drop=True),
        check_dtype=False,
    )
    text = Path(runs["full"].result.report).read_text(encoding="utf-8")
    held = [r.race_id for r in world.races if r.held]
    assert held and not [r for r in held if r in text], "the report names a holdout race"
    assert not [d for d in LATE_HOLDOUT if d.isoformat() in text], "the report names a holdout day"


def v1_record(k: int, playable: bool) -> RunRecord:
    """A record as `japan-flag-timing-v1` wrote it (#1134's first run, protocol 1)."""
    n = 12
    params = {
        "role": "flag",
        "k": k,
        "playable": playable,
        "lookahead": False,
        "kind": "rule",
        "selection": "decision_time",
        "pool": "WIN",
        "stake_yen": 100,
        "description": f"Win ¥100 on r = p / q_{k} >= k_w at post - {k}",
        "exploratory_variants": 0,
        "incumbent_member": "stack_c4_v2_flat_r100q0",
        "ci_level": 0.95,
    }
    if not playable:
        params["not_playable"] = f"k = {k}: too late to place (not playable)"
    return RunRecord(
        hypothesis_id="P1134",
        family_id="japan-flag-timing-v1",
        variant=f"flag@{k}",
        ticket=1134,
        git_sha="0" * 40,
        data_builds={"tn_late": "#1130"},
        sources=("teamnave", "jravan", "jrdb"),
        fold_scheme="walk_forward:stack-folds",
        components={"harness": "research/flag_timing.py"},
        params=params,
        metrics=(
            FoldMetric("walk_forward", "n_bets", float(n), None, None, n),
            FoldMetric("walk_forward", "return_per_100", 91.5, 70.0, 112.0, n),
            FoldMetric("walk_forward", "n_meetings", 4.0, None, None, n),
        ),
        status="scored",
    )


def test_leaderboard_rows_for_v2_and_v1_rows_still_read(runs, tmp_path):
    """Definition of done 4 and owner decision 9: every v2 record is a leaderboard row
    '<family>/<variant>'; the curve's non-playable rows (T-1 too late, T-15 look-ahead, the other
    minutes descriptive) are shown and never ranked, T-1's saying why; the playable rules (the
    flags at 6, 3 and 2, the stages, the updates, the timed and dynamic variants) are ranked rows
    with the record's return; a pairing is its '/vs:' row. v1's records still read as before."""
    run = runs["full"]
    family = run.spec.family_id
    rows = {row.option_id: row for row in legacy_rows(run.registry)}
    by = run.by_variant()
    missing = [v for v in by if f"{family}/{v}" not in rows]
    assert not missing, f"records without a leaderboard row: {missing[:5]}"
    for k in KS:
        row = rows[f"{family}/flag@{k}"]
        assert row.descriptive is (k not in PLAYABLE), (k, row.descriptive)
    said = f"{rows[f'{family}/flag@1'].note or ''} {rows[f'{family}/flag@1'].rule}".lower()
    assert "playable" in said, f"the T-1 row does not say why ({said!r})"
    ranked = [f"flag@{k}" for k in PLAYABLE] + [f"stage@{k}" for k in PLAYABLE]
    ranked += [f"update@{k}->{k2}" for k, k2 in UPDATES]
    ranked += [f"{role}@D:{s}" for role in ("timed", "dynamic") for s in SCENARIOS]
    for variant in ranked:
        row = rows[f"{family}/{variant}"]
        assert row.descriptive is False, f"{variant} is playable: ranked"
        assert row.return_per_100 == pytest.approx(metrics_of(by[variant])["return_per_100"])
    assert f"{family}/update@6->3/vs:flag@6" in rows, "the update's pairing row"

    old = new_registry(tmp_path / "v1")
    old.append(v1_record(1, False))
    old.append(v1_record(6, True))
    held = {row.option_id: row for row in legacy_rows(old)}
    late, six = held["japan-flag-timing-v1/flag@1"], held["japan-flag-timing-v1/flag@6"]
    assert late.descriptive is True and "playable" in f"{late.note or ''} {late.rule}".lower()
    assert six.descriptive is False and six.return_per_100 == pytest.approx(91.5)


# --------------------------------------------------------------------------- 5. failures

GAP_FOLDS = ("2021-01-01", "2021-04-01", "2021-07-01")


def make_gap_world() -> World:
    """A small world whose every race's T-2 block holds no board."""
    return make_world(
        seed=99, folds=GAP_FOLDS, offsets=(5, 33), races_per_venue=3, blank=lambda i: {2}
    )


def test_every_variant_is_recorded_when_a_playable_board_is_missing_everywhere(tmp_path):
    """Definition of done 1, failures included: with no T-2 board anywhere every variant is still
    a record; those deciding at T-2 failed with their error or scored with no bet; the coverage
    counts every race missing at 2."""
    world = make_gap_world()
    run = _do_run(tmp_path, world)
    got = {r.variant: r for r in run.records()}
    assert set(got) == set(expected_variants()), "a variant left no record"
    for variant in ("flag@2", "stage@2", "stage_placebo@2", "update@6->2", "update@3->2"):
        record = got[variant]
        if record.status == "failed":
            assert (record.notes or {}).get("error"), f"{variant}: a failure without its error"
        else:
            assert metrics_of(record).get("n_bets", 0.0) == 0.0, f"{variant} bet without a board"
    cover = {int(float(r["k"])): r for _, r in run.result.coverage.iterrows()}
    assert int(cover[2]["n_missing_board"]) == len(world.races)


def test_a_run_without_the_team_nave_lag_leaves_a_failed_record(tmp_path):
    """The lag is Team-Nave's calibrated one (teamnave.parity.load_lag): a run without the lag
    file, once the freeze is checked, raises TeamNaveLagUnknown and leaves a failed record of the
    family, no scored one."""
    run = _do_run(tmp_path, make_gap_world(), lag=False, expect_error=True)
    assert isinstance(run.error, parity.TeamNaveLagUnknown), repr(run.error)
    records = run.records()
    assert any(r.status == "failed" for r in records), "no failed record"
    assert not [r for r in records if r.status == "scored"], "scored without the lag"


def test_the_report_is_never_written_inside_the_repository(tmp_path):
    """D21: Team-Nave is withheld, so the report goes through write_report: an out_dir inside the
    repository is refused (LicensedOutputInRepo) and nothing is written there."""
    module = ft2()
    world = make_gap_world()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    spec = run_spec()
    registry = new_registry(tmp_path)
    frame, members = world.inputs()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
        mp.setattr(env, "repo_root", lambda: repo)
        _forbid_holdout(mp)
        write_lag()
        module.freeze(registry, spec)
        with pytest.raises(LicensedOutputInRepo):
            module.run(frame, members, spec=spec, registry=registry, out_dir=repo / "reports")
    assert _files(repo / "reports") == set(), "written inside the repository"


# --------------------------------------------------------------------------- 6. the command


def test_the_flag_timing_command_freezes_the_v2_spec(tmp_path, monkeypatch):
    """`horsetrack japan flag-timing freeze --v2` writes v2's default spec's freeze to the japan
    registry under the data directory; v1's freeze is untouched by it."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    module = ft2()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    runner = CliRunner()
    shown = runner.invoke(app, ["japan", "flag-timing", "freeze", "--help"])
    assert shown.exit_code == 0, shown.output
    assert "--v2" in _ANSI.sub("", shown.output)
    done = runner.invoke(app, ["japan", "flag-timing", "freeze", "--v2"])
    assert done.exit_code == 0, done.output
    registry = Registry(data_dir / "registry" / "japan.jsonl", holdout_log=tmp_path / "h.jsonl")
    want = _spec_hash(module.family_spec(module.flag_spec()))
    assert registry.frozen_spec_hash(module.FAMILY) == want
    assert registry.frozen_spec_hash("japan-flag-timing-v1") is None
