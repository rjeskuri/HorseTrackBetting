"""Ticket #1134 (epic #1136): at which decision time does the v2 stack's flag carry the most value
against the final price, and does the board's rate of change add to it? The family
`japan-flag-timing-v1`, on Team-Nave's Win boards at every minute from T-15 to T-1 (the frame
blocks `tn_late_t<k>`, #1130).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.flag_timing``:

Constants
- ``FAMILY == "japan-flag-timing-v1"``, ``TICKET == 1134``, ``KS == frame.blocks.tn_late.KS``
  (15, 11, 10 .. 1, the decision minutes before the post); ``FamilyNotFrozen`` an exception class.

The inputs
- ``frame``: one row per runner with race_id, horse_id, horse_no, race_date (a ``datetime.date``),
  meeting_id, venue, race_no, post_utc, surface, won, win_dividend (yen per 100, NaN for a loser),
  starter (False: scratched after the decision, a refund), ln_q_final (the final Win board's log
  share) and, for every k of KS, the block `tn_late_t<k>`'s columns as
  `frame/blocks/tn_late.py` names them (``tn_late_t<k>_win_odds``, ``_stamp_utc``,
  ``_prev_stamp_utc``, ``_prev_win_odds``, ... and ``has_tn_late_t<k>``). A race with no board at
  k (a vendor gap) has has_ 0 on every runner.
- ``members``: {11: export, 6: export}, the flat incumbent's out-of-fold exports at T-11 and T-6 in
  the member format (race_id, horse_id, member, logp, p, member_fold, member_train_end).

Pure functions
- ``p_source(k) -> int``: the export whose p is used at decision minute k, the latest whose
  checkpoint is at or before post - k: 11 for 11 >= k >= 7, 6 for k <= 6; 11 at k = 15, which
  precedes both exports (look-ahead, non-playable).
- ``board_table(frame, members, *, k, placebo_seed=None) -> DataFrame``: one row per runner priced
  on the k board of each race that has one (a race without one is dropped at k, never filled from
  another k), joined to the ``p_source(k)`` export, with race_id, horse_id, member_fold, p, ln_q
  (ln q_k, q_k the race's 1/win_odds normalised over the runners priced on the k board), r =
  p / q_k, rho = ln p - ln q_k, rate_prev ((ln q_k - ln q_prev) per minute between the stamps,
  q_prev the race's Win snapshot just before the k board, `prev_win_odds` normalised over the
  runners priced on it; NaN without one) and rate_window ((ln q_k - ln q_k') / (k' - k), k' the
  next earlier k of KS; NaN at k = 15 and for a race without a k' board). With ``placebo_seed``:
  the residual ln p - ln q_src (q_src the race's board at ``p_source(k)``) permuted among each
  race's runners, p = the renormalised exp(ln q_src + permuted residual), r and rho recomputed;
  ln_q and the rate columns as without it.
- ``confirm_table(frame, members, *, k2) -> DataFrame``: one row per runner priced on both the
  T-11 and the T-k2 boards: race_id, horse_id, member_fold, r11 (the T-11 export's p over q_11)
  and m = ln q_k2 - ln q_11, each q normalised over its own board's priced runners.
- ``permute_within_race(table, columns, *, seed) -> DataFrame``: ``columns`` permuted among each
  race's rows (race_id); every other column and the row order unchanged.
- ``fit_stage(table, *, terms, offset="ln_q")``: the conditional-logit stage on the table's
  starters, the column ``offset`` with its coefficient fixed at 1; ``.coef`` a Series on exactly
  the term names.
- ``oof_stage(table, *, terms, offset="ln_q", embargo_days=None) -> ndarray``: per member_fold (ISO
  strings) the stage fitted on the earlier folds' rows on race days at most the fold's start less
  the embargo (None: config/folds.yaml's, 7 days) predicting that fold's rows; each scored race
  sums to 1; NaN in the first fold and over every runner of a race with a NaN term.

The family
- ``flag_spec(**overrides)``: fields (at least) family_id, ticket, k_grid, n_min, move_c, n_boot,
  seed. ``variant_count(spec) == 68``: per k of KS ``flag@k``, ``flag_placebo@k``, ``rate@k`` and
  ``rate_placebo@k``, and per k2 of 10 .. 1 ``confirm@11->k2`` and ``confirm_placebo@11->k2``.
  ``family_spec(spec)`` is plain JSON with ``["variants"]["run"] == variant_count(spec)`` and
  differs with every field above; ``freeze(registry, spec) -> str``.
- ``run(frame, members, *, spec, registry, out_dir)``: refuses with ``FamilyNotFrozen`` before it
  touches ``frame`` or ``members`` (no record, no file) unless the family is frozen with exactly
  ``family_spec(spec)``; drops every holdout day (the holdout never opened); appends one licensed
  record (sources naming "teamnave") per variant, failures included, and a failed record when the
  run breaks after the freeze; writes the private report under ``out_dir`` through
  ``write_report``. Record params: "role" (flag, flag_placebo, rate, rate_placebo, confirm,
  confirm_placebo), "k" (the decision minute; k2 for a confirm pair), "playable" (False at k = 1
  and k = 15), "lookahead" (True at k = 15 only), and on the flag and rate roles "p_source".
  Metrics: "n_bets", "return_per_100", "n_meetings", "top5_payout_share" (the top five payouts'
  share of the payout) and, on the flag and rate roles, "winner_information" (the out-of-fold
  log-loss gain per race of the stage's terms over the offset ln q_final). Returns a result with
  ``report`` (a path), ``coverage`` (per k: k, n_races, n_missing_board, n_rate_missing over the
  development races) and ``pairings`` (variant, against, gain, gain_lo, gain_hi: rate@k against
  flag@k, each placebo with its real variant). ``leaderboard_backfill.legacy_rows`` reads every
  record as the row '<family>/<variant>'; a non-playable record's row is descriptive (never
  ranked) and a k = 1 row says why.
- ``horsetrack japan flag-timing freeze|run``.

Every value is synthetic and built here; registries are temp files and the data directory a temp
directory (no $HORSETRACK_DATA_DIR read).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env, paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry, _spec_hash, is_licensed_record
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

UTC = timezone.utc
KS = (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
EARLIER = dict(zip(KS[1:], KS[:-1], strict=True))  # k -> k', the next earlier decision minute
CONFIRM_KS = tuple(range(10, 0, -1))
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
)
DECISION = ("p", "ln_q", "r", "rho", "rate_prev", "rate_window")
N = 8  # runners per race
TAKE = 0.8
VENUES = ("TOK", "KYO")
FLAG_K = 1.10  # the run's one walk-forward grid point
MOVE_C = 0.02  # the confirmation's move (#1045's c)
ROLES = ("flag", "flag_placebo", "rate", "rate_placebo", "confirm", "confirm_placebo")
# Japan's holdout (config/holdout.yaml, from 2026-11-28): asserted with is_holdout_day before use.
LATE_FOLD = "2026-10-01"
LATE_DEV = (date(2026, 10, 3), date(2026, 11, 28), date(2026, 11, 30))
LATE_HOLDOUT = (date(2026, 11, 29), date(2026, 12, 1))
RUN_FOLDS = ("2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01", "2022-01-01", LATE_FOLD)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def ft():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import flag_timing as module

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


def own_p_source(k: int) -> int:
    return 11 if k >= 7 else 6


def same(a: float, b: float, tol: float = 1e-9) -> bool:
    """Equal within `tol`, NaN equal to NaN."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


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
    odds: dict[int, np.ndarray]  # k -> each runner's Win odds on the k board (NaN: unpriced)
    stamp: dict[int, datetime]
    prev_odds: dict[int, np.ndarray | None]  # the Win snapshot just before the k board
    prev_stamp: dict[int, datetime | None]
    p: dict[int, np.ndarray]  # 11 and 6: the exports' p
    starter: np.ndarray
    winner: int
    dividend: float
    ln_q_final: np.ndarray
    missing: frozenset[int] = frozenset()  # the ks without a board (vendor gaps)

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


@dataclass
class World:
    races: list[Race]
    frame: pd.DataFrame
    members: dict[int, pd.DataFrame]

    def dev(self) -> list[Race]:
        return [r for r in self.races if not r.held]

    def only_dev(self) -> World:
        dev = self.dev()
        return World(dev, frame_of(dev), members_of(dev))

    def inputs(self) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
        """Fresh copies, so no run sees another's edits."""
        return self.frame.copy(), {k: v.copy() for k, v in self.members.items()}


def _days(fold: str, offsets: tuple[int, ...], late: bool) -> list[date]:
    if late and fold == LATE_FOLD:
        return sorted(LATE_DEV + LATE_HOLDOUT)
    start = date.fromisoformat(fold)
    return [start + timedelta(days=d) for d in offsets]


def _race(rng, index, fold, day, venue, no, missing, no_prev, unpriced) -> Race:
    """One race: a planted model signal s moves the boards from T-15 to the final, leans the
    stack's p (both exports) and the winner."""
    race_id = f"R{day:%Y%m%d}{venue}{no:02d}"
    post = datetime(day.year, day.month, day.day, 2, 0, tzinfo=UTC) + timedelta(
        minutes=30 * no + 7 * VENUES.index(venue)
    )
    s = rng.normal(0.0, 1.0, N)
    board = {KS[0]: log_norm(rng.normal(0.0, 0.9, N))}
    for before, k in zip(KS, KS[1:], strict=False):
        gap = before - k
        board[k] = log_norm(
            board[before] + 0.04 * gap * s + rng.normal(0.0, 0.05 * math.sqrt(gap), N)
        )
    final = log_norm(board[1] + 0.03 * s + rng.normal(0.0, 0.03, N))
    odds = {}
    for k in KS:
        o = TAKE / np.exp(board[k])
        o[sorted(unpriced.get(k, ()))] = np.nan
        odds[k] = o
    stamp = {k: post - timedelta(minutes=k, seconds=float(rng.uniform(20, 50))) for k in KS}
    prev_odds, prev_stamp = {}, {}
    for k in KS:
        if k in no_prev:
            prev_odds[k], prev_stamp[k] = None, None
            continue
        prev_odds[k] = TAKE / np.exp(log_norm(board[k] - 0.02 * s + rng.normal(0.0, 0.02, N)))
        prev_stamp[k] = stamp[k] - timedelta(seconds=float(rng.uniform(10, 40)))
    p = {11: np.exp(log_norm(board[11] + s)), 6: np.exp(log_norm(board[6] + s))}
    starter = np.ones(N, dtype=bool)
    if index % 9 == 4:
        starter[N - 1] = False  # scratched after every decision: a refund
    utility = final + 2.0 * s + rng.gumbel(size=N)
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
        odds=odds,
        stamp=stamp,
        prev_odds=prev_odds,
        prev_stamp=prev_stamp,
        p=p,
        starter=starter,
        winner=winner,
        dividend=float(dividend),
        ln_q_final=final,
        missing=frozenset(missing),
    )


def make_world(
    *,
    seed: int,
    folds: tuple[str, ...],
    offsets: tuple[int, ...],
    races_per_venue: int,
    missing: Callable[[int, bool], set[int]] = lambda i, held: set(),
    prev_missing: Callable[[int, int], bool] = lambda i, k: False,
    unpriced: Callable[[int, int], set[int]] = lambda i, k: set(),
    late: bool = False,
) -> World:
    rng = np.random.default_rng(seed)
    races: list[Race] = []
    index = 0
    for fold in folds:
        for day in _days(fold, offsets, late):
            held = day in LATE_HOLDOUT
            for venue in VENUES:
                for no in range(1, races_per_venue + 1):
                    races.append(
                        _race(
                            rng,
                            index,
                            fold,
                            day,
                            venue,
                            no,
                            missing(index, held),
                            {k for k in KS if prev_missing(index, k)},
                            {k: unpriced(index, k) for k in KS},
                        )
                    )
                    index += 1
    return World(races, frame_of(races), members_of(races))


def frame_of(races: list[Race]) -> pd.DataFrame:
    """The frame's rows: spine keys, labels and every tn_late_t<k> block's columns."""
    rows = []
    for race in races:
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
                if k in race.missing:
                    row.update({f"{name}_{s}": None for s in SUFFIXES})
                    row[f"has_{name}"] = 0
                    continue
                odds = float(race.odds[k][i])
                priced = math.isfinite(odds)
                prev = race.prev_stamp[k]
                row.update(
                    {
                        f"{name}_stamp_utc": race.stamp[k],
                        f"{name}_age_s": (
                            race.post - timedelta(minutes=k) - race.stamp[k]
                        ).total_seconds(),
                        f"{name}_win_odds": odds if priced else None,
                        f"{name}_place_lo": 1.0 + (odds - 1.0) / 4.0 if priced else None,
                        f"{name}_place_hi": 1.0 + (odds - 1.0) / 3.0 if priced else None,
                        f"{name}_scratched": not priced,
                        f"{name}_prev_stamp_utc": prev,
                        f"{name}_prev_win_odds": (
                            None if prev is None else float(race.prev_odds[k][i])
                        ),
                        f"{name}_n_snapshots_10m": 6,
                        f"{name}_post_close": False,
                        f"{name}_avail_utc": race.stamp[k] + timedelta(seconds=15),
                        f"has_{name}": 1,
                    }
                )
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["post_utc"] = pd.to_datetime(frame["post_utc"], utc=True)
    for k in KS:
        name = f"tn_late_t{k}"
        for s in ("stamp_utc", "prev_stamp_utc", "avail_utc"):
            frame[f"{name}_{s}"] = pd.to_datetime(frame[f"{name}_{s}"], utc=True)
        for s in ("age_s", "win_odds", "place_lo", "place_hi", "prev_win_odds"):
            frame[f"{name}_{s}"] = pd.to_numeric(frame[f"{name}_{s}"]).astype(float)
        for s in ("scratched", "post_close"):
            frame[f"{name}_{s}"] = frame[f"{name}_{s}"].astype("boolean")
        frame[f"{name}_n_snapshots_10m"] = frame[f"{name}_n_snapshots_10m"].astype("Int64")
        frame[f"has_{name}"] = frame[f"has_{name}"].astype("int8")
    return frame


def members_of(races: list[Race]) -> dict[int, pd.DataFrame]:
    """The incumbent's exports at T-11 and T-6 in the member format."""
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


def table_keys(table: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(table["race_id"].astype(str), table["horse_id"].astype(str), strict=True))


def by_key(table: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    return dict(zip(table_keys(table), table[column].to_numpy(dtype=float), strict=True))


def redraw_boards(frame: pd.DataFrame, ks, seed: int) -> pd.DataFrame:
    """`frame` with the boards of `ks` redrawn: new odds, new snapshot-before odds, other stamps."""
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for k in ks:
        name = f"tn_late_t{k}"
        for column in (f"{name}_win_odds", f"{name}_prev_win_odds"):
            out[column] = out[column].to_numpy(dtype=float) * rng.uniform(0.5, 1.8, len(out))
        for column in (f"{name}_stamp_utc", f"{name}_prev_stamp_utc"):
            out[column] = out[column] - pd.Timedelta(seconds=7)
    return out


def redraw_outcomes(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return frame.assign(ln_q_final=rng.normal(-2.0, 1.0, len(frame)))


def redraw_export(member: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.5, len(member))
    p = p / pd.Series(p).groupby(member["race_id"].to_numpy()).transform("sum").to_numpy()
    return member.assign(p=p, logp=np.log(p))


# --------------------------------------------------------------------------- a small world

SMALL_MISSING = {1: {8}, 2: {11}, 5: {6}}  # race index -> the ks without a board
SMALL_NO_PREV = {(3, 5), (6, 15)}  # (race index, k) without a snapshot before the k board
SMALL_UNPRICED = 4  # this race's last runner is unpriced from the T-3 board on


@pytest.fixture(scope="module")
def small() -> World:
    return make_world(
        seed=7,
        folds=("2021-01-01", "2021-04-01"),
        offsets=(5, 12),
        races_per_venue=2,
        missing=lambda i, held: SMALL_MISSING.get(i, set()),
        prev_missing=lambda i, k: (i, k) in SMALL_NO_PREV,
        unpriced=lambda i, k: {N - 1} if i == SMALL_UNPRICED and k <= 3 else set(),
    )


def _race_of(world: World, index: int) -> Race:
    return next(r for r in world.races if r.index == index)


# --------------------------------------------------------------------------- the per-k table


def test_r_k_reads_the_board_of_its_own_k_and_never_a_later_one(small):
    """r_k = p / q_k on the board of its own k: ln_q is the k board's normalised 1/O (over the
    runners priced there; an unpriced runner has no row), r and rho follow from it, for every k.
    Redrawing every board after post - k (the smaller ks), the final price and, for k >= 7, the
    T-6 export leaves the k table unchanged; redrawing the k board itself changes it."""
    module = ft()
    for k in KS:
        got = module.board_table(small.frame, small.members, k=k)
        assert len(set(table_keys(got))) == len(got), f"k={k}: a runner twice"
        assert {str(r) for r in got["race_id"]} == {
            r.race_id for r in small.races if k not in r.missing
        }, f"k={k}: the races with a board at k"
        ln_q, ratio, rho = by_key(got, "ln_q"), by_key(got, "r"), by_key(got, "rho")
        for race in small.races:
            if k in race.missing:
                continue
            want = ln_share(race.odds[k])
            p = race.p[own_p_source(k)]
            for i in range(N):
                key = race.key(i)
                if not math.isfinite(want[i]):
                    assert key not in ln_q, f"k={k}: an unpriced runner {key} has a row"
                    continue
                assert same(ln_q[key], want[i]), (k, key, ln_q[key], want[i])
                if race.index == SMALL_UNPRICED and k <= 3:
                    continue  # p over a field the board no longer prices: not pinned
                assert same(ratio[key], p[i] / math.exp(want[i])), (k, key)
                assert same(rho[key], math.log(p[i]) - want[i]), (k, key)

        later = [j for j in KS if j < k]
        frame = redraw_outcomes(redraw_boards(small.frame, later, seed=k), seed=k)
        members = dict(small.members)
        if k >= 7:
            members[6] = redraw_export(small.members[6], seed=k)
        again = module.board_table(frame, members, k=k)
        assert sorted(table_keys(again)) == sorted(table_keys(got)), f"k={k}: other rows"
        for column in DECISION:
            before, after = by_key(got, column), by_key(again, column)
            off = [key for key in before if not same(before[key], after[key])]
            assert not off, f"k={k}: {column} read a later board or export ({off[:2]})"

        own = module.board_table(redraw_boards(small.frame, [k], seed=100 + k), small.members, k=k)
        moved = by_key(own, "ln_q")
        assert any(not same(moved[key], value) for key, value in ln_q.items()), (
            f"k={k}: the table ignores its own board"
        )


def test_p_comes_from_the_latest_export_at_or_before_post_minus_k(small):
    """The ticket's test line reads "p comes from the T-11 export for k >= 11 and the T-6 export
    otherwise". Corrected (orchestrator, for decision-time correctness): that rule would put the
    T-6 export, built on the T-6 board and T-6 features, into decisions at post - 10 .. post - 7,
    a look-ahead. Pinned instead: p comes from the latest export whose checkpoint is at or before
    post - k, the T-11 export for 11 >= k >= 7 and the T-6 export for k <= 6, never one after
    post - k; k = 15 precedes both and takes the T-11 export (its rows look-ahead, non-playable).
    """
    module = ft()
    for k in KS:
        assert module.p_source(k) == own_p_source(k), f"k={k}"
        got = by_key(module.board_table(small.frame, small.members, k=k), "p")
        assert got, f"k={k}: no row"
        for race in small.races:
            if k in race.missing:
                continue
            for i in range(N):
                key = race.key(i)
                if key in got:
                    src = own_p_source(k)
                    want, other = race.p[src][i], race.p[6 if src == 11 else 11][i]
                    assert abs(want - other) > 1e-6, "premise: the two exports differ"
                    assert same(got[key], want), f"k={k}: {key}'s p is not the T-{own_p_source(k)}"


def own_rate_prev(race: Race, k: int) -> np.ndarray:
    if race.prev_stamp[k] is None:
        return np.full(N, np.nan)
    minutes = (race.stamp[k] - race.prev_stamp[k]).total_seconds() / 60.0
    return (ln_share(race.odds[k]) - ln_share(race.prev_odds[k])) / minutes


def own_rate_window(race: Race, k: int) -> np.ndarray:
    if k == KS[0] or EARLIER[k] in race.missing:
        return np.full(N, np.nan)
    before = EARLIER[k]
    return (ln_share(race.odds[k]) - ln_share(race.odds[before])) / (before - k)


def test_the_rate_terms_are_the_per_minute_moves_into_the_k_board(small):
    """rate_prev: the k board's ln share less the one on the race's Win snapshot just before it,
    per minute between their stamps (NaN without that snapshot); rate_window: (ln q_k - ln q_k')
    / (k' - k), k' the next earlier k (NaN at k = 15, and for a race without a k' board, never
    taken from another k)."""
    module = ft()
    nan_prev = nan_window = 0
    for k in KS:
        got = module.board_table(small.frame, small.members, k=k)
        prev, window = by_key(got, "rate_prev"), by_key(got, "rate_window")
        for race in small.races:
            if k in race.missing or race.index == SMALL_UNPRICED:
                continue
            want_prev, want_window = own_rate_prev(race, k), own_rate_window(race, k)
            nan_prev += int(np.isnan(want_prev).all())
            nan_window += int(np.isnan(want_window).all() and k != KS[0])
            for i in range(N):
                key = race.key(i)
                assert same(prev[key], want_prev[i]), (k, key, prev[key], want_prev[i])
                assert same(window[key], want_window[i]), (k, key, window[key], want_window[i])
        if k == KS[0]:
            assert np.isnan(list(window.values())).all(), "k = 15 has no earlier board"
    assert nan_prev >= 2 and nan_window >= 3, "premise: races without a snapshot or a k' board"


def test_a_missing_board_drops_the_race_at_that_k_and_is_never_filled_in(small):
    """A race with no board at k (has_ 0 on every runner) has no row at k, even with stale odds
    left under has_ 0, and is not filled from a neighbouring k; it keeps its rows at the other ks
    (p from its source export), with rate_window NaN where k' is the missing board."""
    module = ft()
    for index, gone in SMALL_MISSING.items():
        race = _race_of(small, index)
        for k in KS:
            got = module.board_table(small.frame, small.members, k=k)
            ids = {str(r) for r in got["race_id"]}
            if k in gone:
                assert race.race_id not in ids, f"{race.race_id} filled in at k={k}"
            else:
                assert race.race_id in ids, f"{race.race_id} dropped at k={k}"
    race = _race_of(small, 1)
    stale = small.frame.copy()
    at = (stale["race_id"] == race.race_id).to_numpy()
    stale.loc[at, "tn_late_t8_win_odds"] = stale.loc[at, "tn_late_t9_win_odds"].to_numpy()
    assert (stale.loc[at, "has_tn_late_t8"] == 0).all()
    got = module.board_table(stale, small.members, k=8)
    assert race.race_id not in {str(r) for r in got["race_id"]}, "has_ 0 is no board"


def test_the_confirm_pair_uses_the_move_between_its_two_boards(small):
    """confirm_table at k2: r11 = the T-11 export's p over q_11 and m = ln q_k2 - ln q_11, on the
    runners priced on both boards of the races that have both. Redrawing every other board and
    the T-6 export changes neither; redrawing the T-11 board changes m."""
    module = ft()
    for k2 in (10, 7, 6, 3, 1):
        got = module.confirm_table(small.frame, small.members, k2=k2)
        want_races = {r.race_id for r in small.races if not ({11, k2} & r.missing)}
        assert {str(r) for r in got["race_id"]} == want_races, f"k2={k2}"
        r11, m = by_key(got, "r11"), by_key(got, "m")
        for race in small.races:
            if race.race_id not in want_races:
                continue
            l11, lk = ln_share(race.odds[11]), ln_share(race.odds[k2])
            for i in range(N):
                key = race.key(i)
                if not (math.isfinite(l11[i]) and math.isfinite(lk[i])):
                    assert key not in m, f"k2={k2}: {key} is not priced on both boards"
                    continue
                assert same(m[key], lk[i] - l11[i]), (k2, key, m[key], lk[i] - l11[i])
                assert same(r11[key], race.p[11][i] / math.exp(l11[i])), (k2, key)

        others = [k for k in KS if k not in (11, k2)]
        members = {11: small.members[11], 6: redraw_export(small.members[6], seed=k2)}
        again = module.confirm_table(redraw_boards(small.frame, others, seed=k2), members, k2=k2)
        for column in ("r11", "m"):
            before, after = by_key(got, column), by_key(again, column)
            assert set(before) == set(after), f"k2={k2}: other rows"
            off = [key for key in before if not same(before[key], after[key])]
            assert not off, f"k2={k2}: {column} read another board or the T-6 export"
        moved = by_key(
            module.confirm_table(redraw_boards(small.frame, [11], seed=50), small.members, k2=k2),
            "m",
        )
        assert any(not same(moved[key], m[key]) for key in m), f"k2={k2}: m ignores T-11"


def test_the_flag_placebo_permutes_the_residual_within_each_race(small):
    """board_table with placebo_seed: within each race the residual ln p - ln q_src (q_src the
    race's board at p_source(k)) is a permutation of the real one (up to the race's
    renormalisation), p sums to 1, r and rho follow from it and ln q_k; ln_q and the rate columns
    are the real table's; most races change; one seed gives one placebo, another seed another."""
    module = ft()
    for k in (15, 11, 8, 6, 2):
        src = own_p_source(k)
        races = [
            race
            for race in small.races
            if not ({k, src} & race.missing) and race.index != SMALL_UNPRICED
        ]  # a race without its source board has no residual: not pinned
        keys_in = [race.key(i) for race in races for i in range(N)]
        real = module.board_table(small.frame, small.members, k=k)
        fake = module.board_table(small.frame, small.members, k=k, placebo_seed=3)
        again = module.board_table(small.frame, small.members, k=k, placebo_seed=3)
        other = module.board_table(small.frame, small.members, k=k, placebo_seed=4)
        for column in ("ln_q", "rate_prev", "rate_window"):
            a, b = by_key(real, column), by_key(fake, column)
            assert not [key for key in keys_in if key not in b], f"k={k}: placebo rows missing"
            off = [key for key in keys_in if not same(a[key], b[key])]
            assert not off, f"k={k}: the placebo moved {column} ({off[:2]})"
        p_real, p_fake = by_key(real, "p"), by_key(fake, "p")
        r_fake, rho_fake, ln_q = by_key(fake, "r"), by_key(fake, "rho"), by_key(fake, "ln_q")
        p_again, p_other = by_key(again, "p"), by_key(other, "p")
        assert all(same(p_again[key], p_fake[key]) for key in keys_in), f"k={k}: one seed"
        assert any(not same(p_other[key], p_fake[key]) for key in keys_in), f"k={k}: seeds"
        changed = checked = 0
        for race in races:
            keys = [race.key(i) for i in range(N)]
            ln_src = ln_share(race.odds[src])
            fake_p = np.array([p_fake[key] for key in keys])
            assert abs(fake_p.sum() - 1.0) < 1e-9, f"k={k}: {race.race_id}'s placebo p"
            resid_real = np.log([p_real[key] for key in keys]) - ln_src
            resid_fake = np.log(fake_p) - ln_src
            np.testing.assert_allclose(
                np.sort(resid_fake - resid_fake.mean()),
                np.sort(resid_real - resid_real.mean()),
                atol=1e-9,
                err_msg=f"k={k}: {race.race_id}'s residuals are not its own, permuted",
            )
            for key, p in zip(keys, fake_p, strict=True):
                assert same(r_fake[key], p / math.exp(ln_q[key])), (k, key)
                assert same(rho_fake[key], math.log(p) - ln_q[key]), (k, key)
            checked += 1
            changed += int(np.abs(fake_p - np.array([p_real[key] for key in keys])).max() > 1e-9)
        assert checked >= 10 and changed >= 0.75 * checked, (k, changed, checked)


def test_permute_within_race_moves_values_only_among_a_races_rows():
    """The rate and confirm placebos' permutation: each named column's values move only among
    their own race's rows (each race keeps its values), every other column and the row order stay,
    most races change, and the seed decides the permutation."""
    module = ft()
    rng = np.random.default_rng(1134)
    rows = []
    for race in range(60):
        for i in range(int(rng.integers(5, 12))):
            rows.append(
                {
                    "race_id": f"P{race:03d}",
                    "horse_id": f"P{race:03d}-{i:02d}",
                    "m": rng.normal(),
                    "rate_prev": rng.normal(),
                    "rate_window": rng.normal(),
                    "untouched": float(race * 100 + i),
                }
            )
    table = pd.DataFrame(rows)
    for columns in (["m"], ["rate_prev", "rate_window"]):
        out = module.permute_within_race(table, columns, seed=5)
        assert table_keys(out) == table_keys(table), "the rows stay in their order"
        kept = [c for c in table.columns if c not in columns]
        pd.testing.assert_frame_equal(out[kept].reset_index(drop=True), table[kept])
        for column in columns:
            changed = 0
            for race, group in table.groupby("race_id", sort=True):
                moved = out.loc[(out["race_id"] == race).to_numpy(), column].to_numpy(float)
                values = group[column].to_numpy(float)
                np.testing.assert_allclose(np.sort(moved), np.sort(values), err_msg=race)
                changed += int(not np.allclose(moved, values))
            assert changed >= 50, f"{column}: only {changed} of 60 races permuted"
        again = module.permute_within_race(table, columns, seed=5)
        pd.testing.assert_frame_equal(again.reset_index(drop=True), out.reset_index(drop=True))
        other = module.permute_within_race(table, columns, seed=6)
        assert not np.allclose(other[columns[0]].to_numpy(float), out[columns[0]].to_numpy(float))


# --------------------------------------------------------------------------- the stage

STAGE_FOLDS = ("2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01")
# days after a fold's start: +81 lies outside the next fold's 7-day embargo, +88 inside it
STAGE_OFFSETS = (5, 40, 81, 88)


def stage_table(seed: int, *, races_per_day: int, beta_rho: float, beta_rate: float):
    """Races of 8 runners whose winner is drawn from softmax(ln_q + b_rho rho + b_rate rate_prev),
    over the stage folds' days."""
    rng = np.random.default_rng(seed)
    rows = []
    for fold in STAGE_FOLDS:
        start = date.fromisoformat(fold)
        for offset in STAGE_OFFSETS:
            day = start + timedelta(days=offset)
            for r in range(races_per_day):
                race_id = f"S{day:%Y%m%d}{r:03d}"
                ln_q = log_norm(rng.normal(0.0, 1.0, N))
                rho = 0.2 * (ln_q - ln_q.mean()) + rng.normal(0.0, 0.5, N)
                rate = rng.normal(0.0, 0.4, N)
                winner = int(
                    np.argmax(ln_q + beta_rho * rho + beta_rate * rate + rng.gumbel(size=N))
                )
                for i in range(N):
                    rows.append(
                        {
                            "race_id": race_id,
                            "horse_id": f"{race_id}-{i}",
                            "member_fold": fold,
                            "race_date": day,
                            "ln_q": float(ln_q[i]),
                            "ln_q_final": float(ln_q[i]),
                            "rho": float(rho[i]),
                            "rate_prev": float(rate[i]),
                            "won": int(i == winner),
                            "win_dividend": 100 * TAKE / math.exp(ln_q[i])
                            if i == winner
                            else math.nan,
                            "starter": True,
                        }
                    )
    return pd.DataFrame(rows)


def _rewin(table: pd.DataFrame, at: np.ndarray) -> pd.DataFrame:
    """The races of the rows `at` won by their lowest-rho runner (the signal reversed)."""
    out = table.copy()
    races = set(out.loc[at, "race_id"])
    hit = out["race_id"].isin(races).to_numpy()
    lowest = out.loc[hit].groupby("race_id")["rho"].transform("min").to_numpy()
    won = out["won"].to_numpy().copy()
    won[hit] = (out.loc[hit, "rho"].to_numpy() == lowest).astype(int)
    out["won"] = won
    out["win_dividend"] = np.where(won == 1, 100 * TAKE / np.exp(out["ln_q"]), np.nan)
    return out


TERMS = ("rho", "rate_prev")


def test_the_stage_recovers_its_terms_over_the_offset():
    """fit_stage: the conditional logit with the offset at coefficient 1 and one coefficient per
    term (no other); on races drawn from softmax(ln q_final + 0.8 rho + 1.5 rate_prev) with
    offset="ln_q_final" it recovers both, while the default offset (ln_q, the board at k) does
    not, since rho leans on ln q_final - ln q there."""
    module = ft()
    rng = np.random.default_rng(11)
    n_races = 3000
    final = np.vstack([log_norm(rng.normal(0.0, 1.0, N)) for _ in range(n_races)])
    board = np.vstack([log_norm(f + rng.normal(0.0, 0.6, N)) for f in final])
    rho = 0.8 * (final - board) + rng.normal(0.0, 0.4, (n_races, N))
    rate = rng.normal(0.0, 0.4, (n_races, N))
    winner = np.argmax(final + 0.8 * rho + 1.5 * rate + rng.gumbel(size=(n_races, N)), axis=1)
    won = np.zeros((n_races, N), dtype=int)
    won[np.arange(n_races), winner] = 1
    table = pd.DataFrame(
        {
            "race_id": np.repeat([f"F{r:05d}" for r in range(n_races)], N),
            "horse_id": [f"F{r:05d}-{i}" for r in range(n_races) for i in range(N)],
            "ln_q": board.ravel(),
            "ln_q_final": final.ravel(),
            "rho": rho.ravel(),
            "rate_prev": rate.ravel(),
            "won": won.ravel(),
            "starter": True,
        }
    )
    fit = module.fit_stage(table, terms=TERMS, offset="ln_q_final")
    coef = {str(k): float(v) for k, v in fit.coef.items()}
    assert set(coef) == set(TERMS), f"the stage's terms: {sorted(coef)}"
    assert coef["rho"] == pytest.approx(0.8, abs=0.15)
    assert coef["rate_prev"] == pytest.approx(1.5, abs=0.25)
    board_fit = {str(k): float(v) for k, v in module.fit_stage(table, terms=TERMS).coef.items()}
    assert abs(board_fit["rho"] - coef["rho"]) > 0.25, "the default offset is the board's ln_q"


def test_the_stage_is_fitted_on_earlier_folds_only():
    """oof_stage: a fold's p comes from the stage fitted on earlier folds: the first fold has
    none, each scored race sums to 1; re-drawing the winners of folds 3 and 4 leaves fold 3's p
    unchanged, reversing fold 1's winners changes it."""
    module = ft()
    table = stage_table(3, races_per_day=30, beta_rho=1.0, beta_rate=1.5)
    fold = table["member_fold"].to_numpy()
    p = np.asarray(module.oof_stage(table, terms=TERMS), dtype=float)
    assert p.shape == (len(table),)
    assert np.isnan(p[fold == STAGE_FOLDS[0]]).all(), "the first fold has no earlier rows"
    scored = fold != STAGE_FOLDS[0]
    assert np.isfinite(p[scored]).all()
    sums = pd.Series(p[scored]).groupby(table["race_id"].to_numpy()[scored]).sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)

    at = fold == STAGE_FOLDS[2]
    late = _rewin(table, np.isin(fold, STAGE_FOLDS[2:]))
    np.testing.assert_allclose(
        np.asarray(module.oof_stage(late, terms=TERMS), dtype=float)[at],
        p[at],
        atol=1e-12,
        err_msg="fold 3's stage read its own or a later fold's winners",
    )
    early = _rewin(table, fold == STAGE_FOLDS[0])
    moved = np.asarray(module.oof_stage(early, terms=TERMS), dtype=float)[at]
    assert np.abs(moved - p[at]).max() > 1e-3, "fold 3's stage ignores fold 1"


def test_the_stage_keeps_the_embargo_before_each_fold():
    """The protocol's embargo (config/folds.yaml, 7 days, the default): a fold's stage never
    trains on races within 7 days of its start: reversing the winners of fold 1's last day (2 to
    4 days before fold 2) leaves fold 2's p unchanged, reversing those of fold 1's day 9 days
    before it changes it; with embargo_days=30 that day is out of the window too."""
    module = ft()
    table = stage_table(4, races_per_day=40, beta_rho=1.0, beta_rate=1.5)
    fold = table["member_fold"].to_numpy()
    days = pd.to_datetime(pd.Series(table["race_date"].to_numpy()))
    start = date.fromisoformat(STAGE_FOLDS[0])
    inside = (days == pd.Timestamp(start + timedelta(days=88))).to_numpy()
    outside = (days == pd.Timestamp(start + timedelta(days=81))).to_numpy()
    assert inside.any() and outside.any()
    at = fold == STAGE_FOLDS[1]
    p = np.asarray(module.oof_stage(table, terms=TERMS), dtype=float)[at]
    assert np.isfinite(p).all()
    np.testing.assert_allclose(
        np.asarray(module.oof_stage(_rewin(table, inside), terms=TERMS), dtype=float)[at],
        p,
        atol=1e-12,
        err_msg="fold 2's stage trained on races inside the 7-day embargo",
    )
    moved = np.asarray(module.oof_stage(_rewin(table, outside), terms=TERMS), dtype=float)[at]
    assert np.abs(moved - p).max() > 1e-3, "fold 2's stage ignores a race 9 days before it"
    wide = np.asarray(module.oof_stage(table, terms=TERMS, embargo_days=30), dtype=float)[at]
    wide_moved = np.asarray(
        module.oof_stage(_rewin(table, outside), terms=TERMS, embargo_days=30), dtype=float
    )[at]
    np.testing.assert_allclose(wide_moved, wide, atol=1e-12, err_msg="embargo_days=30 ignored")


def test_a_race_with_a_missing_rate_term_is_dropped_from_the_stage():
    """A race with a NaN term has no stage p (every runner NaN), never a filled-in term; the
    fold's other races are scored, and a training race with a NaN term breaks no fit."""
    module = ft()
    table = stage_table(5, races_per_day=20, beta_rho=1.0, beta_rate=1.5)
    fold = table["member_fold"].to_numpy()
    races = table["race_id"].to_numpy()
    test_race = races[fold == STAGE_FOLDS[2]][0]
    train_race = races[fold == STAGE_FOLDS[0]][0]
    gaps = table.copy()
    for race in (test_race, train_race):
        first = np.flatnonzero(races == race)[0]
        gaps.loc[first, "rate_prev"] = np.nan
    p = np.asarray(module.oof_stage(gaps, terms=TERMS), dtype=float)
    assert np.isnan(p[races == test_race]).all(), "a race with a NaN term was scored"
    rest = (fold == STAGE_FOLDS[2]) & (races != test_race)
    assert np.isfinite(p[rest]).all(), "the fold's other races lost their p"
    assert np.isfinite(p[fold == STAGE_FOLDS[1]]).all(), "a NaN in a training race broke a fit"


# --------------------------------------------------------------------------- the family


def expected_variants() -> dict[str, tuple[str, int]]:
    """variant -> (role, k): 68 = 12 x (flag, its placebo, rate, its placebo) + 10 x 2."""
    out = {}
    for k in KS:
        for role in ("flag", "flag_placebo", "rate", "rate_placebo"):
            out[f"{role}@{k}"] = (role, k)
    for k2 in CONFIRM_KS:
        for role in ("confirm", "confirm_placebo"):
            out[f"{role}@11->{k2}"] = (role, k2)
    return out


def test_the_frozen_spec_counts_every_variant_x_k():
    """The family: 68 variants (every k a flag and a rate stage with a placebo each, every T-11 ->
    k2 pair a confirmation with its placebo); the frozen spec states the count and differs with
    each pre-registered choice."""
    module = ft()
    from horsetrack.countries.japan.frame.blocks import tn_late

    assert module.FAMILY == "japan-flag-timing-v1" and module.TICKET == 1134
    assert tuple(module.KS) == tuple(tn_late.KS) == KS
    spec = module.flag_spec()
    assert spec.family_id == module.FAMILY
    assert module.variant_count(spec) == len(expected_variants()) == 68
    body = module.family_spec(spec)
    assert body["variants"]["run"] == 68
    bodies = {
        _spec_hash(module.family_spec(module.flag_spec(**o)))
        for o in ({}, {"seed": 1}, {"k_grid": (1.1, 1.2)}, {"n_min": 7}, {"move_c": 0.05})
    }
    assert len(bodies) == 5, "the frozen spec differs with the seed, k_grid, n_min and move_c"


def run_spec(**overrides):
    fields = dict(k_grid=(FLAG_K,), n_min=1, n_boot=50, seed=1134)
    return ft().flag_spec(**(fields | overrides))


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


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


def _do_run(root: Path, world: World, *, members=None, expect_error: bool = False) -> _Run:
    module = ft()
    spec = run_spec()
    registry = new_registry(root)
    data_dir = root / "data"
    frame, own = world.inputs()
    result, error = None, None
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        module.freeze(registry, spec)
        try:
            result = module.run(
                frame,
                own if members is None else members,
                spec=spec,
                registry=registry,
                out_dir=data_dir / "reports",
            )
        except Exception as exc:  # noqa: BLE001 - the failure path is under test
            if not expect_error:
                raise
            error = exc
    return _Run(spec, registry, result, data_dir, error)


def main_missing(index: int, held: bool) -> set[int]:
    """The vendor gaps of the run's world: a few development races per k of 15, 8, 4 and 1, and
    one holdout race at 8 (counted nowhere)."""
    if held:
        return {8} if index % 5 == 0 else set()
    out = set()
    for k, (mod, rest) in {8: (17, 3), 4: (19, 5), 15: (23, 7), 1: (29, 11)}.items():
        if index % mod == rest:
            out.add(k)
    return out


def make_run_world() -> World:
    return make_world(
        seed=1134,
        folds=RUN_FOLDS,
        offsets=(5, 33, 61),
        races_per_venue=6,
        missing=main_missing,
        prev_missing=lambda i, k: (i + 3 * k) % 13 == 0,
        late=True,
    )


def own_flag_bets(world: World, k: int) -> list[tuple[Race, int]]:
    """flag@k's bets from first principles: on the development races with a board at k, from
    the second stack fold on (the first has no earlier fold to pick k_w on), every runner with
    p (from the export at or before post - k) / q_k >= the one grid point."""
    out = []
    for race in world.dev():
        if k in race.missing or race.fold == RUN_FOLDS[0]:
            continue
        ratio = race.p[own_p_source(k)] / np.exp(ln_share(race.odds[k]))
        out += [(race, int(i)) for i in np.flatnonzero(ratio >= FLAG_K)]
    return out


def own_confirm_bets(world: World, k2: int) -> list[tuple[Race, int]]:
    """confirm@11->k2's bets: watched at T-11 (the T-11 export's p / q_11 >= the grid point, from
    the second fold on), bet when ln q_k2 - ln q_11 > c."""
    out = []
    for race in world.dev():
        if {11, k2} & race.missing or race.fold == RUN_FOLDS[0]:
            continue
        l11, lk = ln_share(race.odds[11]), ln_share(race.odds[k2])
        watched = race.p[11] / np.exp(l11) >= FLAG_K
        out += [(race, int(i)) for i in np.flatnonzero(watched & (lk - l11 > MOVE_C))]
    return out


def own_scores(bets: list[tuple[Race, int]]) -> dict[str, float]:
    paid = np.array([race.paid(i) for race, i in bets], dtype=float)
    top = np.sort(paid)[::-1]
    return {
        "n_bets": float(len(bets)),
        "return_per_100": float(paid.sum() / len(bets)),
        "n_meetings": float(len({race.meeting for race, _ in bets})),
        "top5_payout_share": float(top[:5].sum() / top.sum()),
    }


def metrics_of(record) -> dict[str, float]:
    found = sorted(record.metrics, key=lambda m: m.fold == "walk_forward")  # walk_forward last
    return {m.metric: float(m.value) for m in found}


@pytest.fixture(scope="module")
def world() -> World:
    out = make_run_world()
    for day in LATE_HOLDOUT:
        assert is_holdout_day("japan", day), f"premise: {day} is a holdout day"
    for day in {r.day for r in out.races} - set(LATE_HOLDOUT):
        assert not is_holdout_day("japan", day), f"premise: {day} is a development day"
    assert any(r.held and 8 in r.missing for r in out.races), "premise: a holdout gap"
    for k in (15, 8, 4, 1):
        assert any(k in r.missing for r in out.dev()), f"premise: a development gap at {k}"
    refunds = 0
    for k in KS:
        bets = own_flag_bets(out, k)
        assert len({r.meeting for r, _ in bets}) >= 4, f"premise: flag@{k} bets in meetings"
        refunds += sum(not r.starter[i] for r, i in bets)
        per_day = pd.Series([r.day for r, _ in bets]).value_counts()
        assert per_day.max() * 100 < 30_000, "premise: the day cap never binds on the flag"
    assert refunds > 0, "premise: some flagged runner is scratched after the decision"
    for k2 in CONFIRM_KS:
        assert len(own_confirm_bets(out, k2)) >= 5, f"premise: confirm@11->{k2} bets"
    return out


@pytest.fixture(scope="module")
def runs(world, tmp_path_factory) -> dict[str, _Run]:
    """The run on every race (holdout days in the frame and the exports) and on the development
    races alone."""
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


@pytest.mark.parametrize("case", ("never frozen", "frozen with another spec"))
def test_run_refuses_before_the_family_is_frozen(case, tmp_path):
    """DoD: the spec is frozen before any scored read: `run` refuses with FamilyNotFrozen unless
    the family is frozen with exactly this spec, before it touches the frame or the exports, with
    no record appended and no file written."""
    module = ft()
    spec = run_spec()
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        module.freeze(registry, run_spec(seed=1))
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                _Untouchable(),
                _Untouchable(),
                spec=spec,
                registry=registry,
                out_dir=data_dir / "reports",
            )
    assert [r for r in registry.records() if r.family_id == spec.family_id] == []
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


def test_every_variant_x_k_is_one_licensed_record_a_leaderboard_row_and_in_the_report(runs):
    """DoD: one record per variant x k (68), each licensed (Team-Nave is withheld), each a
    leaderboard row '<family>/<variant>' (leaderboard_backfill), each named in the private report
    written under out_dir."""
    run = runs["full"]
    records = run.records()
    want = expected_variants()
    got = {r.variant: (str(r.params.get("role")), int(float(r.params["k"]))) for r in records}
    assert len(records) == len(got) == len(want), f"{len(records)} records, {len(got)} variants"
    assert got == want
    for record in records:
        assert "teamnave" in record.sources and is_licensed_record(record), record.variant
    family = run.spec.family_id
    options = {row.option_id for row in legacy_rows(run.registry) if row.family_id == family}
    missing = {f"{family}/{v}" for v in want} - options
    assert not missing, f"records without a leaderboard row: {sorted(missing)[:5]}"
    report = Path(run.result.report)
    assert report.is_file() and report.is_relative_to(run.data_dir / "reports")
    text = report.read_text(encoding="utf-8")
    absent = [v for v in want if v not in text]
    assert not absent, f"the report leaves out {absent[:5]}"


def test_flag_return_by_k_is_the_rule_on_the_board_of_its_own_k(runs, world):
    """flag@k for every k: Win 100 yen on each runner with r_k = p / q_k >= k_w (the one grid
    point, picked walk-forward from the second fold), p from the export at or before post - k,
    q_k on the k board, a runner scratched after the decision refunded: its bets, return per 100
    yen, meetings and payout concentration (the top five payouts' share) are the rule's."""
    records = runs["full"].by_variant()
    for k in KS:
        want = own_scores(own_flag_bets(world, k))
        got = metrics_of(records[f"flag@{k}"])
        for name, value in want.items():
            assert name in got, f"flag@{k} has no {name}"
            assert got[name] == pytest.approx(value, rel=1e-9), (k, name, got[name], value)


def test_confirm_return_is_the_watch_at_t11_and_the_move_between_its_two_boards(runs, world):
    """confirm@11->k2 for k2 = 10 .. 1: watched at T-11 on the T-11 board (r_11 >= k_w), bet at
    k2 when ln q_k2 - ln q_11 > 0.02: its bets, return per 100 yen, meetings and payout
    concentration are the rule's."""
    records = runs["full"].by_variant()
    for k2 in CONFIRM_KS:
        want = own_scores(own_confirm_bets(world, k2))
        got = metrics_of(records[f"confirm@11->{k2}"])
        for name, value in want.items():
            assert name in got, f"confirm@11->{k2} has no {name}"
            assert got[name] == pytest.approx(value, rel=1e-9), (k2, name, got[name], value)


def test_winner_information_by_k_is_recorded_and_beats_its_placebo(runs):
    """DoD: winner information by k, with placebos: every flag, rate and placebo record carries a
    finite out-of-fold winner information; on races whose winners follow the stack's planted
    signal, the flag's beats its within-race placebo at every k."""
    records = runs["full"].by_variant()
    for k in KS:
        values = {}
        for role in ("flag", "flag_placebo", "rate", "rate_placebo"):
            got = metrics_of(records[f"{role}@{k}"])
            assert "winner_information" in got, f"{role}@{k} has no winner information"
            assert math.isfinite(got["winner_information"]), f"{role}@{k}"
            values[role] = got["winner_information"]
        assert values["flag"] > values["flag_placebo"], (k, values)


def test_the_rate_stage_is_paired_with_the_flag_and_every_placebo_with_its_variant(runs):
    """rate@k against flag@k at every k, and each placebo with its real variant, are pairings
    with a gain and its interval."""
    pairings = runs["full"].result.pairings
    assert {"variant", "against", "gain", "gain_lo", "gain_hi"} <= set(pairings.columns)
    pairs = set(zip(pairings["variant"].astype(str), pairings["against"].astype(str), strict=True))
    wanted = [(f"rate@{k}", f"flag@{k}") for k in KS]
    assert not [w for w in wanted if w not in pairs], "rate@k is not paired with flag@k"
    placebos = [(f"{role}@{k}", f"{role}_placebo@{k}") for k in KS for role in ("flag", "rate")]
    placebos += [(f"confirm@11->{k2}", f"confirm_placebo@11->{k2}") for k2 in CONFIRM_KS]
    unpaired = [(a, b) for a, b in placebos if (a, b) not in pairs and (b, a) not in pairs]
    assert not unpaired, f"placebos without a pairing: {unpaired[:4]}"


def test_missing_boards_and_rate_terms_are_counted_per_k(runs, world):
    """A race without a board at k is dropped at k and counted (n_missing_board, development races
    only), and a race at k with a NaN rate term (no snapshot before the k board, or no k' board;
    rate_prev alone at k = 15) is dropped from the rate stage and counted (n_rate_missing)."""
    table = runs["full"].result.coverage
    got = {int(float(row["k"])): row for _, row in table.iterrows()}
    assert set(got) == set(KS)
    dev = world.dev()
    for k in KS:
        here = [r for r in dev if k not in r.missing]
        no_rate = [
            r for r in here if r.prev_stamp[k] is None or (k != KS[0] and EARLIER[k] in r.missing)
        ]
        want = {
            "n_races": len(here),
            "n_missing_board": len(dev) - len(here),
            "n_rate_missing": len(no_rate),
        }
        for column, value in want.items():
            assert int(got[k][column]) == value, (k, column, int(got[k][column]), value)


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
    """D14: a frame and exports carrying two holdout days (whose winners pay 1,000,000 yen, one
    with a vendor gap) give exactly the records of the development races alone, variant for
    variant, and the same coverage; the report names no holdout race or day; the holdout is
    never opened (LockedHoldout.open raises in the runs)."""
    full, dev = runs["full"].by_variant(), runs["dev"].by_variant()
    assert full and set(full) == set(dev)
    for variant, record in full.items():
        assert record.status == dev[variant].status, variant
        assert _same_metrics(record, dev[variant]), f"{variant} read a holdout day"
    pd.testing.assert_frame_equal(
        runs["full"].result.coverage.reset_index(drop=True),
        runs["dev"].result.coverage.reset_index(drop=True),
        check_dtype=False,
    )
    text = Path(runs["full"].result.report).read_text(encoding="utf-8")
    held = [r.race_id for r in world.races if r.held]
    assert held and not [r for r in held if r in text], "the report names a holdout race"
    assert not [d for d in LATE_HOLDOUT if d.isoformat() in text], "the report names a holdout day"


def test_k1_is_non_playable_and_k15_look_ahead_on_the_records_and_the_leaderboard(runs):
    """k = 1 is too late to place: its records are playable False; k = 15 precedes both exports:
    lookahead True and playable False; every other k is playable. On the leaderboard a
    non-playable record's row is descriptive (shown, never ranked), a k = 1 row says it is not
    playable, and a playable flag@k row is ranked with the record's return."""
    run = runs["full"]
    rows = {row.option_id: row for row in legacy_rows(run.registry)}
    family = run.spec.family_id
    for record in run.records():
        k = int(float(record.params["k"]))
        playable, lookahead = k not in (1, 15), k == 15
        assert record.params.get("playable") is playable, (record.variant, k)
        assert record.params.get("lookahead") is lookahead, (record.variant, k)
        row = rows[f"{family}/{record.variant}"]
        if not playable:
            assert row.descriptive is True, f"{record.variant}: a non-playable row is ranked"
        if k == 1:
            said = f"{row.note or ''} {row.rule}".lower()
            assert "playable" in said, f"{record.variant}: the row does not say why ({said!r})"
    for k in KS[1:-1]:
        record = run.by_variant()[f"flag@{k}"]
        row = rows[f"{family}/flag@{k}"]
        assert row.descriptive is False, f"flag@{k} is playable: ranked"
        assert row.return_per_100 == pytest.approx(metrics_of(record)["return_per_100"])


def test_each_flag_and_rate_record_names_its_p_source(runs):
    """The record states the export its p came from: T-11 at k >= 7 and at k = 15, T-6 at
    k <= 6."""
    for record in runs["full"].records():
        if record.params.get("role") in ("flag", "flag_placebo", "rate", "rate_placebo"):
            k = int(float(record.params["k"]))
            assert int(record.params.get("p_source")) == own_p_source(k), record.variant


# --------------------------------------------------------------------------- failures

GAP_FOLDS = ("2021-01-01", "2021-04-01", "2021-07-01")


def make_gap_world() -> World:
    """A small world whose every race lacks the T-4 board."""
    return make_world(
        seed=99,
        folds=GAP_FOLDS,
        offsets=(5, 33),
        races_per_venue=3,
        missing=lambda i, held: {4},
    )


def test_every_variant_is_recorded_even_where_a_k_has_no_board(tmp_path):
    """DoD: failures included. With no T-4 board anywhere, every variant x k is still a record:
    those at T-4 (and the rate stages at T-3, whose k' is T-4) failed with their error, or scored
    with no bet; the coverage counts every race missing at 4 and every race at 3 without a rate."""
    world = make_gap_world()
    run = _do_run(tmp_path, world)
    got = {r.variant: r for r in run.records()}
    assert set(got) == set(expected_variants()), "a variant left no record"
    empty = [f"{role}@4" for role in ("flag", "flag_placebo", "rate", "rate_placebo")]
    empty += ["confirm@11->4", "confirm_placebo@11->4", "rate@3", "rate_placebo@3"]
    for variant in empty:
        record = got[variant]
        if record.status == "failed":
            assert (record.notes or {}).get("error"), f"{variant}: a failure without its error"
        else:
            assert metrics_of(record).get("n_bets", 0.0) == 0.0, f"{variant} bet without a board"
    cover = {int(float(r["k"])): r for _, r in run.result.coverage.iterrows()}
    assert int(cover[4]["n_missing_board"]) == len(world.races)
    assert int(cover[3]["n_rate_missing"]) == int(cover[3]["n_races"]) == len(world.races)


def test_a_run_that_breaks_after_the_freeze_leaves_a_failed_record(tmp_path):
    """A run that cannot read an export once the freeze is checked (no p) leaves a failed record
    of the family behind, whether it then raises or records the variants it could not score."""
    world = make_gap_world()
    broken = {11: world.members[11].copy(), 6: world.members[6].drop(columns=["p", "logp"])}
    run = _do_run(tmp_path, world, members=broken, expect_error=True)
    assert any(r.status == "failed" for r in run.records()), "no failed record"


def test_the_report_is_never_written_inside_the_repository(tmp_path):
    """D21: Team-Nave is withheld, so the report goes through write_report: an out_dir inside the
    repository is refused (LicensedOutputInRepo) and nothing is written there."""
    module = ft()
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
        module.freeze(registry, spec)
        with pytest.raises(LicensedOutputInRepo):
            module.run(frame, members, spec=spec, registry=registry, out_dir=repo / "reports")
    written = [p for p in (repo / "reports").rglob("*") if p.is_file()]
    assert written == [], f"written inside the repository: {written}"


# --------------------------------------------------------------------------- the command


def test_the_flag_timing_command_freezes_the_default_spec(tmp_path, monkeypatch):
    """`horsetrack japan flag-timing` has freeze and run; freeze writes the default spec's freeze
    to the japan registry under the data directory."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    module = ft()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    runner = CliRunner()
    shown = runner.invoke(app, ["japan", "flag-timing", "--help"])
    assert shown.exit_code == 0, shown.output
    text = _ANSI.sub("", shown.output)
    assert "freeze" in text and "run" in text
    done = runner.invoke(app, ["japan", "flag-timing", "freeze"])
    assert done.exit_code == 0, done.output
    registry = Registry(data_dir / "registry" / "japan.jsonl", holdout_log=tmp_path / "h.jsonl")
    want = _spec_hash(module.family_spec(module.flag_spec()))
    assert registry.frozen_spec_hash(module.FAMILY) == want
