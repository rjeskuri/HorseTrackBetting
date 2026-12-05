"""#1135: the final Win price forecast re-fitted on Team-Nave's late boards (epic #1136): ONE pooled
model over the decision times T-6 .. T-1 (the owner's "Timed policy", 2026-12-04, and decisions of
2026-12-05), learning only the increment over #1091's JRA-VAN T-6 forecast:
`horsetrack japan nowcast-tn freeze|run`. The family is `japan-nowcast-tn-v2`: v1 is the superseded
first run, before a row at k needed a new decision to be executable, kept on the record.

Rows (`features(frame, k, *, offsets)`, pure): the master frame's rule-2 `tn_late_t<j>` blocks
(#1147; the block owns the selector: its board is the one `board.availability.board_available`
names at post - j + Team-Nave's lag, cutoff post - j). At decision time k (`KS`) the board is block
`tn_late_t<k>`; block t<k+1> gives the older velocity, blocks t11 and t6 the frozen moves; nothing
of a block t<j> with j < k is read. One row per runner priced on the Win board at k of a race kept:
- the board: `stamp_utc`, `stamp_offset_s` (post - stamp, s), `age_s`, `avail_utc` (the Win board's
  `win_avail_utc`: Place never delays Win), `executable` (k > 1, avail_utc <= post -
  placer_close_s - placer_margin_s, config/betting.yaml, and a new decision: at k = 6 always, at
  k < 6 the Win board's stamp newer than the runner's Win board on block t<k+1>, none there
  counting as new; post - 1 is descriptive only), `repeat` (out by the cutoff but repeating block
  t<k+1>'s board: a row, predicted and exported, never trained on or bet);
- `ln_o` = ln O_k; `ln_q` = ln q_k, q = 1/O normalised over the race's runners priced at k;
  `ln_o_t6` ln of the runner's T-6 Team-Nave Win price (NaN unpriced there);
- `move_t11`, `move_t6`: ln q_k less ln q on block t11 / t6, each normalised over its own block's
  priced runners (NaN unpriced there); `prev_gap_min`, the minutes from the block's previous
  board (another stamp) to its board; `velocity`, (ln q_k - ln q_prev) per elapsed minute, q_prev
  normalised over the runners with a previous price on block k (NaN without a previous board or
  price, or equal stamps); `acceleration`, the velocity less block t<k+1>'s over the minutes
  between the two blocks' stamps (NaN unless both are defined and the stamps differ: three
  distinct boards); `n_snapshots_10m`; `<x>_missing` 1 exactly where x is NaN. No interpolation;
- `class_group` (`nowcast_t6.class_groups()`, unknown otherwise), `surface` (the card's),
  `field_band` (the runners priced at k: <= 10, 11-14, 15-18);
- `d6` = ln q_k less the runner's `ln_q_proj_t6v2` (#1091's out-of-fold export, variant
  `OFFSET_VARIANT`): the carried T-6 forecast's remaining move; y = ln O_final - ln O_k (NaN
  without a final price: predicted, never trained or scored on).
Races dropped at k, each once and counted in this order: "holdout" (`is_holdout_day` asked at the
call; nothing else of it is looked at), "vendor_gap" (`teamnave.gaps.vendor_gap`), "jump",
"no_win_board", "no_offset" (a runner priced at k without an offset row). An offset row of a race
kept whose train_end is not before the race day raises `models.stacking.InvalidProvenance`.

`nowcast_tn_live(board_series, decision_time, *, post_utc, card, lag)` (display-only): one race's
`teamnave_odds` rows (TAN and FUKU; a label snapshot without a stamp is never read) through the
blocks' own selector (`tn_late`'s rule-2 helpers over `board_available`) at the decision, cutoff
decision - lag_s, and the same feature columns `features` gives the race at that k; a jump card
gives no row.

The run (`run`, after `freeze`): every development race day of Team-Nave's span (from
`SPAN_START`) read through `frame.load.load_frame` a year at a time, `features` at every k pooled.
Folds: the japan scheme with min_train = config/folds.yaml's `late_min_train`, walk-forward over
the span's development race days; each fold fits on the EXECUTABLE rows with a y of the days on or
before its embargoed train_end (non-executable rows are predicted, never trained on). Variants
(`VARIANTS`): the comparators "rw" (y_hat 0) and "t6v2" (y_hat d6); "ridge" and the `HGB` subset of
#1050's grid on y - d6 (y_hat = d6 + f(x)); "select", the feature set, ridge penalty and recency
half-life chosen per fold by inner chronological CV on the fold's training rows (the latest
`INNER_WINDOWS` training quarters, each fitted on the days up to its embargo) by winner
log-likelihood at the projected q, then refitted on the fold's training rows. ln O_hat = ln O_k +
y_hat (`ln_o_proj_tn`, the projected payable dividend); `ln_q_proj_tn` = 1/O_hat normalised within
race x k. Scored per variant x k (one record each, per-fold and pooled metrics): RMSE of y, KL, the
winner's log loss and the favourite's direction, the paired gains over "rw" and "t6v2" (meeting
bootstrap, D7); each forecast record counts its k's repeats (`rows_repeat`). The policy (owner
2026-12-05), per variant x k 6..2 (one record each; a k without an executable row a failed record
naming the reason, no bet): Win bets on the out-of-fold executable rows where p x
exp(ln_o_proj_tn) >= 1 + margin, p the stack's out-of-fold T-6 export (`stack_c4_v2-t6`, a row
only where its member_train_end is before the race day), at the flat stake with no race-day cap,
settled at the final Win dividend (a runner without a final price refunded), with its
meeting-bootstrap interval, the return without the top 1 and 5 payouts, the paired difference
against t6v2 on the same rows and both nulls (#1148). Exports
`features/japan/nowcast_tn/<variant>.parquet` and a manifest; a private report through
`write_report` with the executable and repeated rows by k, the accuracy by actual stamp offset,
age and path coverage and the remaining-move share by actual stamp offset. Holdout days never
reach a feature, fit, score, export, record or report (D14).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from sklearn.ensemble import HistGradientBoostingRegressor

from horsetrack.core import config, paths
from horsetrack.core.eval.folds import (
    Fold,
    FoldScheme,
    load_country_scheme,
    load_country_warmups,
    walk_forward,
)
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import (
    FamilyAlreadyFrozen,
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
    summary_dir,
    write_summary,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.blocks import tn_late
from horsetrack.countries.japan.models.stacking import InvalidProvenance
from horsetrack.countries.japan.models.v0 import nowcast_folds as v0_folds
from horsetrack.countries.japan.models.v0 import nowcast_t6 as t6
from horsetrack.countries.japan.models.v0 import nowcast_t6_v2 as v2
from horsetrack.countries.japan.models.v0.ordering import _git_sha
from horsetrack.countries.japan.research import mining, nulls
from horsetrack.countries.japan.research import watch_confirm as wc
from horsetrack.countries.japan.research.member_filter import paired_gain
from horsetrack.countries.japan.teamnave import parity
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
TICKET = 1135
FAMILY_ID = "japan-nowcast-tn-v2"  # v1, the superseded first run before the new-decision rule, kept
HYPOTHESIS_ID = t6.HYPOTHESIS_ID
SOURCES = ("teamnave", "jravan")  # Team-Nave's boards; the JRA-VAN card, finals and dividends
SPAN_START = date(2020, 9, 26)  # Team-Nave's snapshot history (teamnave.fetch.FIRST_DAY)
KS = (6, 5, 4, 3, 2, 1)  # decision times, minutes before the post
POLICY_KS = tuple(k for k in KS if k > 1)  # post - 1 is never executable (owner 2026-12-04)
T11, T6 = 11, 6  # the frozen reference boards
JUMP = t6.JUMP
UNKNOWN = t6.UNKNOWN
RW, T6V2, RIDGE, SELECT = "rw", "t6v2", "ridge", "select"
HGB = ("hgb-d3-lr0.1", "hgb-d5-lr0.1")  # a frozen subset of #1050's grid
VARIANTS = (RW, T6V2, RIDGE, *HGB, SELECT)
COMPARATORS = (RW, T6V2)
FITTED = (RIDGE, *HGB, SELECT)
OFFSET_VARIANT = v2.CROSS_POOL  # #1091's best (the epic's context)
OFFSET_COLUMN = v2.EXPORT  # ln_q_proj_t6v2
EXPORT = "ln_q_proj_tn"
PROJECTED = "ln_o_proj_tn"
MARGIN = 0.05  # the owner's target edge (2026-12-05)
SEED = TICKET  # the boosting's random_state and the bootstraps' seed
DROPS = ("holdout", "vendor_gap", "jump", "no_win_board", "no_offset")
NAN_ABLE = ("move_t11", "move_t6", "prev_gap_min", "velocity", "acceleration")
MISSING = tuple(f"{name}_missing" for name in NAN_ABLE)
BOARD_FEATURES = ("ln_o", "ln_q", "stamp_offset_s", "age_s", "d6")
MOVE_FEATURES = ("move_t11", "move_t6")
PATH_FEATURES = ("prev_gap_min", "velocity", "acceleration", "n_snapshots_10m")
FEATURES = (*BOARD_FEATURES, *MOVE_FEATURES, *PATH_FEATURES)
CATEGORIES = ("class_group", "surface", "field_band")
SETS = {
    "board": BOARD_FEATURES,
    "board+moves": (*BOARD_FEATURES, *MOVE_FEATURES),
    "board+path": (*BOARD_FEATURES, *PATH_FEATURES),
    "all": FEATURES,
}
OFFSET_ONLY = "offset"  # select's candidate f = 0: the t6v2 forecast itself
RIDGE_ALPHA = t6.RIDGE_ALPHA
RIDGE_CHUNK = t6.RIDGE_CHUNK
ALPHAS = (1.0, 100.0, 10_000.0)
HALF_LIVES: tuple[float | None, ...] = (None, 1.0, 2.0)  # years; None: no recency weights
INNER_WINDOWS = 4  # select's validation quarters, the latest of the fold's training rows
HGB_COLUMNS = (*FEATURES, *CATEGORIES)
HGB_CATEGORICAL = [False] * len(FEATURES) + [True] * len(CATEGORIES)
SURFACE_LABELS = (*t6.SURFACES, UNKNOWN)
TOP = (1, 5)  # the return without the top 1 and the top 5 payouts
POOLED = "pooled"  # a forecast record's metrics over every scored fold
DEVELOPMENT = "development"  # a policy record's fold (the leaderboard's convention)
_BOARD = (
    "stamp_utc",
    "age_s",
    "win_odds",
    "prev_stamp_utc",
    "prev_win_odds",
    "n_snapshots_10m",
    "win_avail_utc",
)
_NAT = np.iinfo(np.int64).min
_NS_MIN = 60_000_000_000  # nanoseconds in a minute
CARRY = ("y_finish_pos", "y_win_dividend")  # the run's outcome columns beside the features


class FamilyNotFrozen(RuntimeError):
    """The family is not frozen with this module's spec: `freeze` first; nothing was read."""


# --------------------------------------------------------------------------- configuration


def _scheme() -> FoldScheme:
    """The japan scheme with the crowd-only late layer's warm-up (D9 as amended, #1142)."""
    late = load_country_warmups(COUNTRY).late_min_train
    return dataclasses.replace(load_country_scheme(COUNTRY), min_train=late)


def _betting() -> dict[str, Any]:
    cfg = config.load_country_yaml(COUNTRY, "betting")
    cap = cfg.get("research_day_cap_yen")
    return {
        "stake_yen": int(cfg["flat_stake_yen"]),
        "placer_close_s": float(cfg["placer_close_s"]),
        "placer_margin_s": float(cfg["placer_margin_s"]),
        "day_cap_yen": None if cap is None else int(cap),
    }


def _cutoff_ns() -> int:
    """The placer's cutoff before the post (close + margin), in nanoseconds."""
    b = _betting()
    return int(round((b["placer_close_s"] + b["placer_margin_s"]) * 1e9))


# --------------------------------------------------------------------------- small helpers


def _floats(values) -> np.ndarray:
    series = pd.to_numeric(pd.Series(values, copy=False), errors="coerce")
    return series.to_numpy(dtype=float, na_value=np.nan)


def _ns(values) -> np.ndarray:
    """Instants as int64 nanoseconds since the epoch (UTC); _NAT where missing."""
    series = pd.Series(values, copy=False)
    if not len(series):
        return np.array([], dtype=np.int64)
    stamps = pd.to_datetime(series, utc=True)
    return stamps.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)


def _stamps(ns: np.ndarray) -> pd.Series:
    return pd.Series(np.asarray(ns, dtype=np.int64).astype("datetime64[ns]")).dt.tz_localize("UTC")


def _text(value: object) -> str | None:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _day_of(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _instant(value: object) -> datetime:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.to_pydatetime()


def _ln_share(codes: np.ndarray, n: int, odds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ln q over the rows of `mask`, q = 1/O normalised over each race's rows of `mask`; NaN
    elsewhere."""
    out = np.full(len(odds), np.nan)
    at = np.flatnonzero(mask)
    if not at.size:
        return out
    inverse = 1.0 / odds[at]
    total = np.bincount(codes[at], weights=inverse, minlength=n)
    out[at] = np.log(inverse / total[codes[at]])
    return out


def _clean(value: Any) -> Any:
    """`value` as plain JSON: numpy scalars as Python numbers, a NaN or infinity as None."""
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.bool_ | bool):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, date):
        return value.isoformat()
    return value


def _opt(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


# --------------------------------------------------------------------------- features


@dataclass
class _Slot:
    """One block's board columns as arrays (a row per frame row)."""

    has: np.ndarray
    stamp: np.ndarray
    age: np.ndarray
    odds: np.ndarray
    prev_stamp: np.ndarray
    prev_odds: np.ndarray
    n10: np.ndarray
    avail: np.ndarray

    @property
    def priced(self) -> np.ndarray:
        return self.has & np.isfinite(self.odds) & (self.odds > 0)


def _block(j: int) -> tuple[str, str]:
    """Block tn_late_t<j>'s column prefix and has column."""
    return f"tn_late_t{j}_", f"has_tn_late_t{j}"


def _slot(frame: pd.DataFrame, prefix: str, has: str) -> _Slot:
    return _Slot(
        has=_floats(frame[has]) == 1.0,
        stamp=_ns(frame[prefix + "stamp_utc"]),
        age=_floats(frame[prefix + "age_s"]),
        odds=_floats(frame[prefix + "win_odds"]),
        prev_stamp=_ns(frame[prefix + "prev_stamp_utc"]),
        prev_odds=_floats(frame[prefix + "prev_win_odds"]),
        n10=_floats(frame[prefix + "n_snapshots_10m"]),
        avail=_ns(frame[prefix + "win_avail_utc"]),
    )


def _minutes(later: np.ndarray, earlier: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = np.full(len(later), np.nan)
    out[ok] = (later[ok] - earlier[ok]) / _NS_MIN
    return out


def _velocity(slot: _Slot, codes: np.ndarray, n: int) -> np.ndarray:
    """(ln q - ln q_prev) per elapsed minute between the block's board and its previous one."""
    now = slot.priced
    before = slot.has & np.isfinite(slot.prev_odds) & (slot.prev_odds > 0)
    ln_now = _ln_share(codes, n, slot.odds, now)
    ln_before = _ln_share(codes, n, slot.prev_odds, before)
    ok = now & before & (slot.stamp != _NAT) & (slot.prev_stamp != _NAT)
    ok[ok] = slot.stamp[ok] > slot.prev_stamp[ok]
    out = np.full(len(now), np.nan)
    out[ok] = (ln_now[ok] - ln_before[ok]) / ((slot.stamp[ok] - slot.prev_stamp[ok]) / _NS_MIN)
    return out


def frame_columns() -> list[str]:
    """The frame columns `features` and the run read beside the spine's."""
    blocks = sorted({*KS, *(k + 1 for k in KS), T11, T6})
    board = [f"tn_late_t{j}_{s}" for j in blocks for s in _BOARD]
    return ["race_class", "surface", "y_final_win_odds", *CARRY, *board]


def _field_labels(counts: np.ndarray) -> np.ndarray:
    out = np.full(len(counts), t6.FIELD_ABOVE, dtype=object)
    for edge, label in reversed(t6.FIELD_EDGES):
        out[counts <= edge] = label
    return out


def _offset_arrays(offsets: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """#1091's export rows as arrays: race_id, horse_no, train_end (datetime64[D]) and the
    projection; rows without a horse number left out."""
    horse = _floats(offsets["horse_no"])
    keep = np.isfinite(horse)
    race_ids = offsets["race_id"].astype(str).to_numpy(dtype=object)[keep]
    ends = pd.to_datetime(pd.Series(offsets["train_end"], copy=False)).to_numpy(
        dtype="datetime64[D]"
    )
    return (
        race_ids,
        horse[keep].astype(np.int64),
        ends[keep],
        _floats(offsets[OFFSET_COLUMN])[keep],
    )


def _lookup(left: Sequence[np.ndarray], right: Sequence[np.ndarray], what: str) -> np.ndarray:
    """Each left key's position among the right keys (-1 where absent)."""
    index = pd.MultiIndex.from_arrays([np.asarray(a) for a in right])
    if not index.is_unique:
        raise ValueError(f"{what} lists a runner twice")
    return index.get_indexer(pd.MultiIndex.from_arrays([np.asarray(a) for a in left]))


def _empty_rows(carry: Sequence[str] = ()) -> pd.DataFrame:
    columns = {
        "race_id": pd.Series(dtype=object),
        "horse_id": pd.Series(dtype=object),
        "horse_no": pd.Series(dtype="int64"),
        "race_date": pd.Series(dtype=object),
        "k": pd.Series(dtype="int64"),
        "stamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
        "stamp_offset_s": pd.Series(dtype=float),
        "age_s": pd.Series(dtype=float),
        "avail_utc": pd.Series(dtype="datetime64[ns, UTC]"),
        "executable": pd.Series(dtype=bool),
        "repeat": pd.Series(dtype=bool),
        "ln_o": pd.Series(dtype=float),
        "ln_q": pd.Series(dtype=float),
        "ln_o_t6": pd.Series(dtype=float),
        **{name: pd.Series(dtype=float) for name in (*MOVE_FEATURES, *PATH_FEATURES)},
        **{name: pd.Series(dtype="int8") for name in MISSING},
        **{name: pd.Series(dtype=object) for name in CATEGORIES},
        "d6": pd.Series(dtype=float),
        "y": pd.Series(dtype=float),
        **{name: pd.Series(dtype=float) for name in carry},
    }
    return pd.DataFrame(columns)


def _rows(
    frame: pd.DataFrame,
    k: float,
    slots: Mapping[str, tuple[str, str]],
    *,
    offsets: pd.DataFrame | None,
    drops: bool,
    carry: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The rows at decision time k from the blocks named by `slots` ("now", "older", "t11",
    "t6": (column prefix, has column)), and the races dropped by reason (module docstring)."""
    dropped = dict.fromkeys(DROPS, 0)
    if not len(frame):
        return _empty_rows(carry), dropped
    race_ids = frame["race_id"].astype(str).to_numpy(dtype=object)
    codes, uniques = pd.factorize(race_ids)
    n_races = len(uniques)
    first = np.unique(codes, return_index=True)[1]
    keep = np.ones(n_races, dtype=bool)
    days = [_day_of(v) for v in frame["race_date"].to_numpy(dtype=object)[first]]
    if drops:
        held = {d for d in sorted(set(days)) if is_holdout_day(COUNTRY, d)}
        hold = np.array([d in held for d in days], dtype=bool)
        dropped["holdout"] = int(hold.sum())
        keep &= ~hold
        venues = frame["venue"].to_numpy(dtype=object)[first]
        numbers = _floats(frame["race_no"])[first]
        gap = np.array(
            [
                bool(keep[i])
                and math.isfinite(numbers[i])
                and vendor_gap(days[i], str(venues[i]), int(numbers[i])) is not None
                for i in range(n_races)
            ],
            dtype=bool,
        )
        dropped["vendor_gap"] = int(gap.sum())
        keep &= ~gap
    first_rows = frame.iloc[first]
    surfaces = [_text(v) for v in first_rows["surface"].to_numpy(dtype=object)]
    jump = keep & np.array([s == JUMP for s in surfaces], dtype=bool)
    dropped["jump"] = int(jump.sum())
    keep &= ~jump
    # only the rows of races still kept are read past this point (a held race is never looked at)
    at = np.flatnonzero(keep[codes])
    sub = frame.iloc[at]
    c = codes[at]
    now = _slot(sub, *slots["now"])
    priced = now.priced
    counts = np.bincount(c, weights=priced.astype(float), minlength=n_races)
    board = keep & (counts == 0)
    dropped["no_win_board"] = int(board.sum())
    keep &= ~board
    horse_no = _floats(sub["horse_no"])
    proj = np.full(len(sub), np.nan)
    if offsets is not None:
        o_race, o_horse, o_end, o_proj = _offset_arrays(offsets)
        want = np.flatnonzero(priced & keep[c])
        found = _lookup(
            [race_ids[at][want], horse_no[want].astype(np.int64)],
            [o_race, o_horse],
            f"#1091's {OFFSET_VARIANT} export",
        )
        missing = np.bincount(c[want], weights=(found < 0).astype(float), minlength=n_races)
        lost = keep & (missing > 0)
        dropped["no_offset"] = int(lost.sum())
        keep &= ~lost
        proj[want[found >= 0]] = o_proj[found[found >= 0]]
        # provenance: every offset row of a kept race must be out of fold for its race day
        race_of = pd.Index(uniques).get_indexer(o_race)
        mine = np.flatnonzero(race_of >= 0)
        mine = mine[keep[race_of[mine]]]
        if mine.size:
            race_days = np.array(days, dtype="datetime64[D]")[race_of[mine]]
            ends = o_end[mine]
            bad = np.isnat(ends) | (ends >= race_days)
            if bad.any():
                i = mine[np.flatnonzero(bad)[0]]
                raise InvalidProvenance(
                    f"#1091's {OFFSET_VARIANT} export row of {o_race[i]} horse {o_horse[i]} "
                    f"was trained through {o_end[i]}: in-sample for its race day"
                )
    out = np.flatnonzero(keep[c] & priced)
    older = _slot(sub, *slots["older"])
    t11 = _slot(sub, *slots["t11"])
    t6_ = _slot(sub, *slots["t6"])
    ln_o = np.full(len(sub), np.nan)
    ln_o[priced] = np.log(now.odds[priced])
    ln_q = _ln_share(c, n_races, now.odds, priced)
    move_t11 = ln_q - _ln_share(c, n_races, t11.odds, t11.priced)
    move_t6 = ln_q - _ln_share(c, n_races, t6_.odds, t6_.priced)
    ln_o_t6 = np.full(len(sub), np.nan)
    ln_o_t6[t6_.priced] = np.log(t6_.odds[t6_.priced])
    prev_gap = _minutes(now.stamp, now.prev_stamp, (now.stamp != _NAT) & (now.prev_stamp != _NAT))
    v_now, v_older = _velocity(now, c, n_races), _velocity(older, c, n_races)
    ok = np.isfinite(v_now) & np.isfinite(v_older) & (now.stamp != _NAT) & (older.stamp != _NAT)
    ok[ok] = now.stamp[ok] != older.stamp[ok]
    acceleration = np.full(len(sub), np.nan)
    acceleration[ok] = (v_now[ok] - v_older[ok]) / ((now.stamp[ok] - older.stamp[ok]) / _NS_MIN)
    post = _ns(sub["post_utc"])
    timed = (post != _NAT) & (now.stamp != _NAT)
    offset_s = np.full(len(sub), np.nan)
    offset_s[timed] = (post[timed] - now.stamp[timed]) / 1e9
    known = (now.avail != _NAT) & (post != _NAT)
    out_by_cutoff = np.zeros(len(sub), dtype=bool)
    out_by_cutoff[known] = now.avail[known] <= post[known] - _cutoff_ns()
    # a new decision: at the grid's first point always; else the Win board at k newer than the
    # runner's Win board on block t<k+1> (none there: new)
    new = np.ones(len(sub), dtype=bool)
    if float(k) < KS[0]:
        older_win = older.has & (older.avail != _NAT) & (older.stamp != _NAT)
        new[older_win] = (now.stamp[older_win] != _NAT) & (
            now.stamp[older_win] > older.stamp[older_win]
        )
    repeat = out_by_cutoff & ~new
    executable = out_by_cutoff & new & (float(k) > 1.0)
    final = _floats(sub["y_final_win_odds"])
    y = np.full(len(sub), np.nan)
    paid = np.isfinite(final) & (final > 0) & priced
    y[paid] = np.log(final[paid]) - ln_o[paid]
    groups = t6.class_groups()
    classes = [_text(v) for v in first_rows["race_class"].to_numpy(dtype=object)]
    race_class = np.array([groups.get(v, UNKNOWN) if v else UNKNOWN for v in classes], dtype=object)
    race_surface = np.array(surfaces, dtype=object)
    race_field = _field_labels(counts)
    race_days = np.array(days, dtype=object)
    values = {
        "move_t11": move_t11,
        "move_t6": move_t6,
        "prev_gap_min": prev_gap,
        "velocity": v_now,
        "acceleration": acceleration,
    }
    rc = c[out]
    rows = pd.DataFrame(
        {
            "race_id": race_ids[at][out],
            "horse_id": sub["horse_id"].to_numpy(dtype=object)[out],
            "horse_no": horse_no[out].astype(np.int64),
            "race_date": race_days[rc],
            "k": np.full(len(out), k),
            "stamp_utc": _stamps(now.stamp[out]),
            "stamp_offset_s": offset_s[out],
            "age_s": now.age[out],
            "avail_utc": _stamps(now.avail[out]),
            "executable": executable[out],
            "repeat": repeat[out],
            "ln_o": ln_o[out],
            "ln_q": ln_q[out],
            "ln_o_t6": ln_o_t6[out],
            **{name: values[name][out] for name in MOVE_FEATURES},
            "prev_gap_min": prev_gap[out],
            "velocity": v_now[out],
            "acceleration": acceleration[out],
            "n_snapshots_10m": now.n10[out],
            **{f"{name}_missing": np.isnan(values[name][out]).astype(np.int8) for name in NAN_ABLE},
            "class_group": race_class[rc],
            "surface": race_surface[rc],
            "field_band": race_field[rc],
            "d6": ln_q[out] - proj[out],
            "y": y[out],
            **{name: _floats(sub[name])[out] for name in carry},
        }
    )
    return rows, dropped


def features(
    frame: pd.DataFrame, k: int, *, offsets: pd.DataFrame, carry: Sequence[str] = ()
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The rows at decision time k and the races dropped at k by reason (module docstring); pure.
    `carry` names frame columns copied onto the rows as floats (the run's outcomes)."""
    if k not in KS:
        raise ValueError(f"k must be one of {KS}, not {k!r}")
    slots = {"now": _block(k), "older": _block(k + 1), "t11": _block(T11), "t6": _block(T6)}
    return _rows(frame, k, slots, offsets=offsets, drops=True, carry=carry)


# --------------------------------------------------------------------------- the live function

_LIVE_SLOTS = {name: (f"{name}_", f"has_{name}") for name in ("now", "older", "t11", "t6")}


def _slot_values(found_win, found_place, race_id: str, cutoff, decision, lag_s: float) -> dict:
    """Per horse number the rule-2 block's board columns at (cutoff, decision): `tn_late`'s own
    per-race reading (`_day_rows_2`), on one race's rows."""
    win = tn_late._named(found_win, race_id, tn_late.WIN, decision, lag_s, cutoff)
    place = tn_late._named(found_place, race_id, tn_late.PLACE, decision, lag_s, cutoff)
    if win is None and place is None:
        return {}
    named = win if win is not None else place
    prev = None
    if win is not None:
        before = win.stamp_utc - timedelta(minutes=1)
        prev = tn_late._named(found_win, race_id, tn_late.WIN, decision, lag_s, before)
    n10 = tn_late._path(found_win, decision, lag_s, cutoff)
    gone = tn_late._gone(win) | tn_late._gone(place)
    out = {}
    for horse in {*tn_late._runners(win), *tn_late._runners(place)}:
        scratched = horse in gone
        out[int(horse)] = {
            "stamp_utc": named.stamp_utc,
            "age_s": named.age_s,
            "win_odds": None if scratched or win is None else win.odds.get(horse),
            "prev_stamp_utc": None if prev is None else prev.stamp_utc,
            "prev_win_odds": None if prev is None else prev.odds.get(horse),
            "n_snapshots_10m": n10,
            "win_avail_utc": None if win is None else win.avail_utc,
        }
    return out


def _kind_rows(rows: pd.DataFrame, kind: str, race_id: str):
    part = rows.loc[(rows["kind"] == kind).to_numpy(dtype=bool)].copy()
    if part.empty:
        return None
    part["stamp_utc"] = pd.to_datetime(part["stamp_utc"], utc=True).astype(tn_late._UTC)
    part["horse_no"] = pd.to_numeric(part["combination"], errors="coerce")
    part = part.loc[part["horse_no"].notna()].astype({"horse_no": "int64"})
    if "odds_hi" not in part.columns:
        part["odds_hi"] = None
    return tn_late._board_rows(part, kind).get(race_id)


def nowcast_tn_live(
    board_series: pd.DataFrame,
    decision_time: datetime,
    *,
    post_utc: datetime,
    card: Mapping[str, object],
    lag: parity.TeamNaveLag,
) -> pd.DataFrame:
    """One race's features at `decision_time` from its `teamnave_odds` rows (module docstring;
    display-only). A jump card gives no row."""
    columns = [c for c in _empty_rows().columns if c not in ("y", "d6", "horse_id", "race_date")]
    if _text(card.get("surface")) == JUMP:
        return _empty_rows()[columns]
    decision, post = _instant(decision_time), _instant(post_utc)
    shift = timedelta(seconds=float(lag.lag_s))
    cutoff = decision - shift
    k = (post - cutoff).total_seconds() / 60.0
    rows = pd.DataFrame(board_series)
    rows = rows.loc[rows["stamp_utc"].notna().to_numpy(dtype=bool)]
    race_ids = sorted({str(r) for r in rows["race_id"]})
    if len(race_ids) > 1:
        raise ValueError(f"one race's rows, got {race_ids}")
    if not race_ids:
        return _empty_rows()[columns]
    race_id = race_ids[0]
    found = {kind: _kind_rows(rows, kind, race_id) for kind in (tn_late.WIN, tn_late.PLACE)}
    times = {
        "now": (cutoff, decision),
        "older": (cutoff - timedelta(minutes=1), decision - timedelta(minutes=1)),
    }
    for j, name in ((T11, "t11"), (T6, "t6")):
        at = post - timedelta(minutes=j)
        times[name] = (at, at + shift) if at <= cutoff else None  # not out yet: no board
    boards = {
        name: {}
        if when is None
        else _slot_values(found[tn_late.WIN], found[tn_late.PLACE], race_id, *when, lag.lag_s)
        for name, when in times.items()
    }
    horses = sorted({h for values in boards.values() for h in values})
    if not horses:
        return _empty_rows()[columns]
    _, day, venue, number = race_id.split(":")
    table: dict[str, list] = {
        "race_id": [race_id] * len(horses),
        "horse_id": [None] * len(horses),
        "race_date": [date.fromisoformat(day)] * len(horses),
        "venue": [venue] * len(horses),
        "race_no": [int(number)] * len(horses),
        "horse_no": horses,
        "post_utc": [post] * len(horses),
        "race_class": [card.get("race_class")] * len(horses),
        "surface": [card.get("surface")] * len(horses),
        "y_final_win_odds": [np.nan] * len(horses),
    }
    for name, values in boards.items():
        prefix, has = _LIVE_SLOTS[name]
        table[has] = [1 if h in values else 0 for h in horses]
        for suffix in _BOARD:
            table[prefix + suffix] = [values.get(h, {}).get(suffix) for h in horses]
    frame = pd.DataFrame(table)
    for name in _LIVE_SLOTS:
        for suffix in ("stamp_utc", "prev_stamp_utc", "win_avail_utc"):
            column = f"{name}_{suffix}"
            frame[column] = pd.to_datetime(frame[column], utc=True)
    out, _ = _rows(frame, k, _LIVE_SLOTS, offsets=None, drops=False)
    return out[columns].reset_index(drop=True)


# --------------------------------------------------------------------------- the pooled rows


@dataclass
class _Data:
    """The pooled rows as arrays, once per run."""

    race_id: np.ndarray  # object
    horse_id: np.ndarray  # object
    horse_no: np.ndarray
    k: np.ndarray
    race: np.ndarray  # race codes
    group: np.ndarray  # race x k codes
    day: np.ndarray  # datetime64[D]
    y: np.ndarray
    d6: np.ndarray
    ln_o: np.ndarray
    ln_q: np.ndarray
    ln_o_t6: np.ndarray
    num: np.ndarray  # FEATURES
    flags: np.ndarray  # MISSING
    cats: np.ndarray  # CATEGORIES codes, -1 unknown
    executable: np.ndarray
    repeat: np.ndarray  # out by the cutoff, repeating block t<k+1>'s Win board
    won: np.ndarray
    dividend: np.ndarray
    starter: np.ndarray
    stamp_ns: np.ndarray
    stamp_offset_s: np.ndarray
    age_s: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def _category_labels() -> dict[str, tuple[str, ...]]:
    return {
        "class_group": t6.class_labels(),
        "surface": SURFACE_LABELS,
        "field_band": tuple(t6.FIELD_LABELS),
    }


def _prepare(rows: pd.DataFrame) -> _Data:
    race, _ = pd.factorize(rows["race_id"].astype(str).to_numpy(dtype=object))
    k = rows["k"].to_numpy(dtype=np.int64)
    group = race.astype(np.int64) * 16 + k
    labels = _category_labels()
    cats = np.column_stack(
        [
            np.asarray(
                pd.Categorical(
                    [
                        (v if v in labels[name] else UNKNOWN) if name == "surface" else v
                        for v in rows[name].astype(object).where(rows[name].notna(), UNKNOWN)
                    ],
                    categories=list(labels[name]),
                ).codes,
                dtype=np.int64,
            )
            for name in CATEGORIES
        ]
    )
    final = rows["y"].to_numpy(dtype=float) + rows["ln_o"].to_numpy(dtype=float)
    finish = rows["y_finish_pos"].to_numpy(dtype=float)
    return _Data(
        race_id=rows["race_id"].astype(str).to_numpy(dtype=object),
        horse_id=rows["horse_id"].astype(object).to_numpy(dtype=object),
        horse_no=rows["horse_no"].to_numpy(dtype=np.int64),
        k=k,
        race=race.astype(np.int64),
        group=group,
        day=pd.to_datetime(pd.Series(rows["race_date"], copy=False)).to_numpy(
            dtype="datetime64[D]"
        ),
        y=rows["y"].to_numpy(dtype=float),
        d6=rows["d6"].to_numpy(dtype=float),
        ln_o=rows["ln_o"].to_numpy(dtype=float),
        ln_q=rows["ln_q"].to_numpy(dtype=float),
        ln_o_t6=rows["ln_o_t6"].to_numpy(dtype=float),
        num=np.column_stack([rows[name].to_numpy(dtype=float) for name in FEATURES]),
        flags=np.column_stack([rows[name].to_numpy(dtype=float) for name in MISSING]),
        cats=cats,
        executable=rows["executable"].to_numpy(dtype=bool),
        repeat=rows["repeat"].to_numpy(dtype=bool),
        won=np.isfinite(finish) & (finish == 1.0),
        dividend=rows["y_win_dividend"].to_numpy(dtype=float),
        starter=np.isfinite(final),
        stamp_ns=_ns(rows["stamp_utc"]),
        stamp_offset_s=rows["stamp_offset_s"].to_numpy(dtype=float),
        age_s=rows["age_s"].to_numpy(dtype=float),
    )


# --------------------------------------------------------------------------- the fits


def _standardise(data: _Data, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each numeric feature's mean and SD over the rows `idx` (finite values; SD 1 when 0)."""
    with np.errstate(invalid="ignore"):
        x = data.num[idx]
        mean = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0) if len(idx) else None
    if mean is None:
        return np.zeros(len(FEATURES)), np.ones(len(FEATURES))
    mean = np.where(np.isfinite(mean), mean, 0.0)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(np.where(np.isfinite(x), x, np.nan), axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mean, sd


def _design(data: _Data, idx: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Intercept, the standardised numeric features (0 when missing), the missing flags and the
    one-hot categories."""
    z = (data.num[idx] - mean) / sd
    z = np.where(np.isfinite(z), z, 0.0)
    labels = _category_labels()
    hot = [t6._onehot(data.cats[idx, i], len(labels[name])) for i, name in enumerate(CATEGORIES)]
    return np.column_stack([np.ones(len(idx)), z, data.flags[idx], *hot])


def _set_columns() -> dict[str, np.ndarray]:
    """Each feature set's design columns: the intercept, its features, their missing flags and
    every category."""
    labels = _category_labels()
    width = 1 + len(FEATURES) + len(MISSING) + sum(len(v) for v in labels.values())
    cats = list(range(1 + len(FEATURES) + len(MISSING), width))
    out = {}
    for name, members in SETS.items():
        cols = [0]
        cols += [1 + FEATURES.index(f) for f in members]
        cols += [1 + len(FEATURES) + NAN_ABLE.index(f) for f in members if f in NAN_ABLE]
        out[name] = np.asarray(sorted(cols) + cats, dtype=np.int64)
    return out


def _weights(day: np.ndarray, end: date, half_life: float | None) -> np.ndarray | None:
    if half_life is None:
        return None
    age = (np.datetime64(end, "D") - day).astype(float) / 365.25
    return 0.5 ** (np.maximum(age, 0.0) / half_life)


def _grams(data, idx, mean, sd, weights: Sequence[np.ndarray | None]):
    """Per weighting, the weighted Gram matrix and moment of the design over `idx` (target
    y - d6), in chunks."""
    target = data.y - data.d6
    width = _design(data, idx[:1], mean, sd).shape[1]
    out = [(np.zeros((width, width)), np.zeros(width)) for _ in weights]
    for start in range(0, len(idx), RIDGE_CHUNK):
        part = idx[start : start + RIDGE_CHUNK]
        x = _design(data, part, mean, sd)
        r = target[part]
        for (gram, moment), w in zip(out, weights, strict=True):
            xw = x if w is None else x * w[start : start + RIDGE_CHUNK, None]
            gram += xw.T @ x
            moment += xw.T @ r
    return out


def _solve(gram: np.ndarray, moment: np.ndarray, cols: np.ndarray, alpha: float) -> np.ndarray:
    penalty = alpha * np.eye(len(cols))
    penalty[0, 0] = 0.0  # the intercept is not penalised
    return np.linalg.solve(gram[np.ix_(cols, cols)] + penalty, moment[cols])


def _predict_linear(data, idx, mean, sd, cols, beta) -> np.ndarray:
    parts = [
        _design(data, idx[s : s + RIDGE_CHUNK], mean, sd)[:, cols] @ beta
        for s in range(0, len(idx), RIDGE_CHUNK)
    ]
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def _fit_ridge(data, train, test, *, end, columns="all", alpha=RIDGE_ALPHA, half_life=None):
    idx = np.flatnonzero(train)
    if not idx.size:
        raise ValueError("no executable training row with a y")
    mean, sd = _standardise(data, idx)
    w = _weights(data.day[idx], end, half_life)
    ((gram, moment),) = _grams(data, idx, mean, sd, [w])
    cols = _set_columns()[columns]
    beta = _solve(gram, moment, cols, alpha)
    test_idx = np.flatnonzero(test)
    f = _predict_linear(data, test_idx, mean, sd, cols, beta)
    info = {"set": columns, "alpha": alpha, "half_life": half_life, "columns": int(len(cols))}
    return data.d6[test_idx] + f, info


def _hgb_matrix(data: _Data, idx: np.ndarray) -> np.ndarray:
    coded = np.where(data.cats[idx] >= 0, data.cats[idx], -1).astype(float)
    coded[coded < 0] = np.nan
    return np.column_stack([data.num[idx], coded])


def _fit_hgb(data, train, test, *, depth: int, rate: float):
    if not train.any():
        raise ValueError("no executable training row with a y")
    fit, val, n_val = t6._inner_split(data, train)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=depth,
        learning_rate=rate,
        max_iter=t6.HGB_MAX_ITER,
        early_stopping=True,
        n_iter_no_change=t6.HGB_PATIENCE,
        random_state=SEED,
        categorical_features=HGB_CATEGORICAL,
    )
    target = data.y - data.d6
    fit_idx, val_idx = np.flatnonzero(fit), np.flatnonzero(val)
    model.fit(
        _hgb_matrix(data, fit_idx),
        target[fit_idx],
        X_val=_hgb_matrix(data, val_idx),
        y_val=target[val_idx],
    )
    test_idx = np.flatnonzero(test)
    f = np.asarray(model.predict(_hgb_matrix(data, test_idx)), dtype=float)
    info = {"n_iter": int(model.n_iter_), "validation_days": int(n_val)}
    del model
    return data.d6[test_idx] + f, info


def _winner_ll(data: _Data, idx: np.ndarray, f: np.ndarray) -> tuple[float, int]:
    """The summed winner log-likelihood at q_proj = 1/O_hat normalised within race x k (O_hat =
    O_k e^(d6 + f)) over the race x k groups of `idx` with a winner, and their number."""
    if not idx.size:
        return 0.0, 0
    group = data.group[idx]
    ln_q = t6._ln_normalised(group, -(data.ln_o[idx] + data.d6[idx] + f))
    _, inv = np.unique(group, return_inverse=True)
    won = data.won[idx]
    wins = np.bincount(inv, weights=won.astype(float))
    ll = np.bincount(inv, weights=np.where(won, ln_q, 0.0))
    ok = wins > 0
    return float((ll[ok] / wins[ok]).sum()), int(ok.sum())


def _quarter(day: np.datetime64) -> date:
    d = pd.Timestamp(day).date()
    return date(d.year, 3 * ((d.month - 1) // 3) + 1, 1)


def _inner_windows(data: _Data, train: np.ndarray, embargo_days: int) -> list[tuple]:
    """select's inner chronological windows: the latest INNER_WINDOWS quarters of the training
    rows, each validated on its own rows by a fit on the training rows of the days at least the
    embargo before its first day (and before the quarter); a window without a fit row or a
    validation row is skipped."""
    days = np.unique(data.day[train])
    quarters = sorted({_quarter(d) for d in days})[-INNER_WINDOWS:]
    out = []
    for q in quarters:
        nxt = date(q.year + (q.month == 10), q.month % 12 + 3 if q.month < 10 else 1, 1)
        lo, hi = np.datetime64(q, "D"), np.datetime64(nxt, "D") - np.timedelta64(1, "D")
        val = train & (data.day >= lo) & (data.day <= hi)
        if not val.any():
            continue
        first = data.day[val].min()
        end = min(first - np.timedelta64(embargo_days, "D"), lo - np.timedelta64(1, "D"))
        fit = train & (data.day <= end)
        if not fit.any():
            continue
        out.append((np.flatnonzero(fit), np.flatnonzero(val), pd.Timestamp(end).date()))
    return out


def _candidates() -> list[tuple[str, float | None, float | None]]:
    out: list[tuple[str, float | None, float | None]] = [(OFFSET_ONLY, None, None)]
    for name in SETS:
        for alpha in ALPHAS:
            for half_life in HALF_LIVES:
                out.append((name, alpha, half_life))
    return out


def _fit_select(data, train, test, *, end: date, embargo_days: int):
    windows = _inner_windows(data, train, embargo_days)
    if not windows:
        raise ValueError("no inner validation window: too few training quarters")
    candidates = _candidates()
    totals = {c: [0.0, 0] for c in candidates}
    columns = _set_columns()
    for fit_idx, val_idx, inner_end in windows:
        mean, sd = _standardise(data, fit_idx)
        weights = [_weights(data.day[fit_idx], inner_end, h) for h in HALF_LIVES]
        grams = dict(zip(HALF_LIVES, _grams(data, fit_idx, mean, sd, weights), strict=True))
        x_val = _design(data, val_idx, mean, sd)
        s, n = _winner_ll(data, val_idx, np.zeros(len(val_idx)))
        totals[(OFFSET_ONLY, None, None)][0] += s
        totals[(OFFSET_ONLY, None, None)][1] += n
        for name, alpha, half_life in candidates[1:]:
            gram, moment = grams[half_life]
            cols = columns[name]
            beta = _solve(gram, moment, cols, alpha)
            s, n = _winner_ll(data, val_idx, x_val[:, cols] @ beta)
            totals[(name, alpha, half_life)][0] += s
            totals[(name, alpha, half_life)][1] += n
        del x_val
    scored = [(c, s / n) for c, (s, n) in totals.items() if n > 0]
    if not scored:
        raise ValueError("no inner validation race with a winner")
    best = max(range(len(scored)), key=lambda i: (scored[i][1], -i))
    (name, alpha, half_life), ll = scored[best]
    info = {
        "inner_windows": len(windows),
        "chosen_set": name,
        "chosen_alpha": alpha,
        "chosen_half_life": half_life,
        "inner_winner_ll": ll,
        "inner_winner_ll_offset": dict(scored)[(OFFSET_ONLY, None, None)]
        if (OFFSET_ONLY, None, None) in dict(scored)
        else None,
    }
    test_idx = np.flatnonzero(test)
    if name == OFFSET_ONLY:
        return data.d6[test_idx].copy(), info
    y_hat, _ = _fit_ridge(
        data, train, test, end=end, columns=name, alpha=alpha, half_life=half_life
    )
    return y_hat, info


def _predict(variant: str, data: _Data, train, test, fold: Fold, scheme: FoldScheme):
    """The variant's y_hat on the test rows and its fit's notes (ValueError: no fit)."""
    test_idx = np.flatnonzero(test)
    if variant == RW:
        return np.zeros(len(test_idx)), {}
    if variant == T6V2:
        return data.d6[test_idx].copy(), {}
    if not train.any():
        raise ValueError(f"no executable training row with a y to {fold.train_end}")
    if variant == RIDGE:
        return _fit_ridge(data, train, test, end=fold.train_end)
    if variant in HGB:
        depth, rate = t6.HGB_GRID[variant]
        return _fit_hgb(data, train, test, depth=depth, rate=rate)
    if variant == SELECT:
        return _fit_select(data, train, test, end=fold.train_end, embargo_days=scheme.embargo_days)
    raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")


# --------------------------------------------------------------------------- forecast scores


def _target(data: _Data, idx: np.ndarray) -> t6._FoldTarget:
    _, first, inv = np.unique(data.race[idx], return_index=True, return_inverse=True)
    races = data.race_id[idx][first]
    meetings = np.array([r.rsplit(":", 1)[0] for r in races], dtype=object)
    y = data.y[idx]
    have = np.isfinite(y)
    ln_p = np.full(len(idx), np.nan)
    if have.any():
        ln_p[have] = t6._ln_normalised(inv[have], -(data.ln_o[idx][have] + y[have]))
    return t6._FoldTarget(
        idx=idx,
        inv=inv,
        races=races,
        meetings=meetings,
        have=have,
        ln_p=ln_p,
        winner=data.won[idx],
        labels={},
        m_sign=np.zeros(len(idx), dtype=np.int64),
    )


@dataclass
class _Scores:
    race: t6._RaceScores
    mse: np.ndarray
    fav: np.ndarray  # per race: 1 - |direction - predicted| (NaN without a direction)


def _scores(data: _Data, idx: np.ndarray, y_hats: Mapping[str, np.ndarray]):
    target = _target(data, idx)
    fav = v2._favourites(data, idx, target.inv, len(target.races))
    direction = v2._directions(data.y[idx], fav)
    out = {}
    for name, y_hat in y_hats.items():
        ln_q = t6._ln_normalised(target.inv, -(data.ln_o[idx] + y_hat))
        race, mse = t6._race_scores(data, target, y_hat, ln_q)
        out[name] = _Scores(race, mse, 1.0 - np.abs(direction - v2._predicted(y_hat, fav)))
    return target, out


def _gain(label, metric, diff, ok, target, boot) -> FoldMetric:
    n = int(ok.sum())
    if boot is None:
        return FoldMetric(label, metric, float(diff[ok].mean()), None, None, n)
    interval = t6._interval(diff, target, ok, boot)
    return FoldMetric(label, metric, interval.mean, interval.lo, interval.hi, n)


def _metrics(label, target, mine: _Scores, others: Mapping[str, _Scores], boot) -> list:
    """One predictor's metrics on a fold (boot None: point gains) or pooled (boot: one-sided
    meeting-bootstrap bounds): RMSE of y, KL, the winner's log loss and the favourite's
    direction, each comparator's beside it, and the paired gains (a loss's: the comparator's
    less the predictor's; the direction hit's: the predictor's less the comparator's)."""
    rows_n = int(mine.race.n.sum())
    if rows_n == 0:
        raise ValueError(f"no runner with a final price on the test days of {label}")

    def rmse(s: _Scores) -> float:
        return math.sqrt(float(s.race.sse.sum()) / float(s.race.n.sum()))

    out = [FoldMetric(label, "rmse_y", rmse(mine), None, None, rows_n)]
    for name, other in others.items():
        out.append(FoldMetric(label, f"rmse_y_{name}", rmse(other), None, None, rows_n))
        out.append(
            FoldMetric(
                label, f"rmse_y_gain_vs_{name}", rmse(other) - rmse(mine), None, None, rows_n
            )
        )
    for metric, get in (
        ("kl", lambda s: s.race.kl),
        ("log_loss", lambda s: s.race.nll),
        ("mse_y", lambda s: s.mse),
    ):
        values = get(mine)
        ok = np.isfinite(values)
        for other in others.values():
            ok &= np.isfinite(get(other))
        if not ok.any():
            continue
        if metric != "mse_y":
            out.append(
                FoldMetric(label, metric, float(values[ok].mean()), None, None, int(ok.sum()))
            )
            for name, other in others.items():
                out.append(
                    FoldMetric(
                        label,
                        f"{metric}_{name}",
                        float(get(other)[ok].mean()),
                        None,
                        None,
                        int(ok.sum()),
                    )
                )
        for name, other in others.items():
            out.append(
                _gain(label, f"{metric}_gain_vs_{name}", get(other) - values, ok, target, boot)
            )
    ok = np.isfinite(mine.fav)
    if ok.any():
        out.append(
            FoldMetric(label, "fav_dir_hit", float(mine.fav[ok].mean()), None, None, int(ok.sum()))
        )
        for name, other in others.items():
            out.append(
                FoldMetric(
                    label,
                    f"fav_dir_hit_{name}",
                    float(other.fav[ok].mean()),
                    None,
                    None,
                    int(ok.sum()),
                )
            )
            out.append(
                _gain(label, f"fav_dir_gain_vs_{name}", mine.fav - other.fav, ok, target, boot)
            )
    return [
        m
        for m in out
        if math.isfinite(m.value) and all(b is None or math.isfinite(b) for b in (m.lo, m.hi))
    ]


# --------------------------------------------------------------------------- the family


def family_spec() -> dict:
    """The family's pre-registered spec, frozen before any data file is read."""
    scheme = _scheme()
    boot = t6._bootstrap_settings()
    betting = _betting()
    edges = [[e, label] for e, label in t6.FIELD_EDGES]
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "purpose": (
            "the projected final Win dividend from the latest usable Team-Nave board at any "
            "decision time from T-6 to the close, one pooled model learning only the increment "
            "over #1091's JRA-VAN T-6 forecast; its value scored as the Win policy's settled "
            "return with the forecast swapped in, against the incumbent t6v2, beside forecast "
            "loss (owner 2026-12-04 and 2026-12-05)"
        ),
        "data": {
            "frame": (
                "frame.load.load_frame a year at a time (the years with a spine file from "
                f"{SPAN_START.year}), race days from {SPAN_START.isoformat()}: the spine, the "
                "card's race_class and surface, y_price's y_final_win_odds and y_win_dividend, "
                "y_result's y_finish_pos and the rule-2 tn_late blocks t1..t7, t11 (#1147)"
            ),
            "span_start": SPAN_START.isoformat(),
            "board_rule": (
                "each block's board is the one board_available names at the decision post - j "
                "+ Team-Nave's calibrated lag (teamnave.parity.load_lag(), the blocks' build "
                "input), cutoff post - j; the block owns the selector"
            ),
            "missing_packs": {
                "volume": "recorded missing: Team-Nave has no pool totals",
                "model_view": "left out (owner 2026-12-04: untested in v2)",
                "cross_pool_path": "recorded missing: Quinella and Wide path not in this run",
            },
        },
        "decision_times": list(KS),
        "executable": {
            "rule": (
                "k > 1, (a) the Win board's availability (tn_late_t<k>_win_avail_utc, stamp + "
                "lag) at or before post - placer_close_s - placer_margin_s, and (b) a new "
                "decision: at k = 6 always, at k < 6 only when the runner's Win board stamp at k "
                "is newer than its Win board stamp on block t<k+1> (no Win board there: new); "
                "post - 1 is descriptive only (owner 2026-12-04)"
            ),
            "repeat": (
                "a row out by the cutoff that fails (b) repeats block t<k+1>'s board: predicted "
                "out of fold and exported with executable false, never trained on, never bet, "
                "and counted per k (rows_repeat)"
            ),
            "placer_close_s": betting["placer_close_s"],
            "placer_margin_s": betting["placer_margin_s"],
        },
        "rows": (
            "one row per runner priced on the Win board at k (has_tn_late_t<k> 1, win odds > 0) "
            "x decision time, pooled over k; races dropped at k and counted in the order "
            f"{list(DROPS)} (holdout days asked at the call and never read; vendor gaps from "
            "config/teamnave.yaml never filled; jump races; no Win board at k; a runner priced "
            "at k without an offset row); an offset row of a kept race trained through its race "
            "day refuses the run (InvalidProvenance)"
        ),
        "features": {
            "ln_o": "ln O_k",
            "ln_q": "ln q_k, q = 1/O normalised over the race's runners priced at k",
            "stamp_offset_s": "post - the board's stamp, seconds (the actual stamp offset)",
            "age_s": "(post - k) - the board's stamp, seconds",
            "move_t11": "ln q_k - ln q on block t11, each normalised over its own priced runners",
            "move_t6": "ln q_k - ln q on block t6 (0 at k = 6)",
            "prev_gap_min": "minutes from the block's previous board (another stamp) to its board",
            "velocity": "(ln q_k - ln q_prev) per elapsed minute between distinct stamps",
            "acceleration": (
                "velocity_k less block t<k+1>'s over the minutes between the two blocks' stamps; "
                "only with three distinct boards"
            ),
            "n_snapshots_10m": "the block's distinct priced Win boards in the last 10 minutes",
            "d6": "ln q_k - ln_q_proj_t6v2: the carried T-6 forecast's remaining move",
            "missing": f"{list(MISSING)}: 1 exactly where the value is NaN; no interpolation",
            "class_group": dict(sorted(t6.class_groups().items())),
            "surface": "the card's surface",
            "field_band": {"edges": edges, "above": t6.FIELD_ABOVE},
        },
        "target": (
            "y = ln O_final - ln O_k (the runner's final Win odds); fitted as y - d6, y_hat = d6 "
            "+ f(x); a runner without a final price is predicted, never trained or scored on"
        ),
        "offset": {
            "family": v2.FAMILY_ID,
            "variant": OFFSET_VARIANT,
            "column": OFFSET_COLUMN,
            "export": f"features/japan/nowcast_t6_v2/{OFFSET_VARIANT}.parquet",
        },
        "folds": asdict(scheme),
        "warmup": "late_min_train of config/folds.yaml (D9 as amended, #1142)",
        "calendar": (
            f"walk_forward over the development race days from {SPAN_START.isoformat()} (holdout "
            "days out); each fold fits on the executable rows with a y of the days on or before "
            "its embargoed train_end and predicts every row of its test window"
        ),
        "variants": {
            RW: "the random walk: y_hat = 0",
            T6V2: "the carried #1091 v2 T-6 forecast: y_hat = d6",
            RIDGE: (
                f"ridge on y - d6, every feature standardised on the training rows (0 when "
                f"missing, with its flag) and one-hot categories, alpha {RIDGE_ALPHA:g}"
            ),
            **{
                name: (
                    f"HistGradientBoostingRegressor on y - d6, max_depth {t6.HGB_GRID[name][0]}, "
                    f"learning_rate {t6.HGB_GRID[name][1]:g} (#1050's grid, a frozen subset)"
                )
                for name in HGB
            },
            SELECT: (
                "the feature set, ridge alpha and recency half-life picked per fold by inner "
                "chronological CV on the fold's training rows by winner log-likelihood at q_proj, "
                "then refitted on the fold's training rows"
            ),
        },
        "hgb": {
            "loss": "squared_error",
            "features": list(HGB_COLUMNS),
            "categorical": list(CATEGORIES),
            "max_iter": t6.HGB_MAX_ITER,
            "early_stopping": (
                f"n_iter_no_change {t6.HGB_PATIENCE} on the latest {t6.VALIDATION_SHARE:g} of the "
                "fold's training race days (at least one; never a random split)"
            ),
            "random_state": SEED,
        },
        "select": {
            "sets": {name: list(members) for name, members in SETS.items()},
            "offset_only": "the candidate f = 0 (the t6v2 forecast)",
            "alphas": list(ALPHAS),
            "half_lives_years": list(HALF_LIVES),
            "recency": "weights 0.5 ** (age in years to the fit's end / half-life)",
            "inner_windows": INNER_WINDOWS,
            "inner": (
                "each of the latest inner_windows quarters of the fold's training rows validated "
                "by a fit on the training rows of the days up to min(its first day - "
                "embargo_days, the day before the quarter)"
            ),
            "objective": (
                "the mean winner log-likelihood per race x k at q_proj over every window; ties "
                "to the earlier candidate (offset_only first)"
            ),
        },
        "projection": (
            "ln_o_proj_tn = ln O_k + y_hat (the projected payable dividend); ln_q_proj_tn = "
            "1/O_hat normalised within race x k"
        ),
        "metrics": {
            "rmse_y": "over the runners with a y",
            "kl": "per race KL(q_final || q_proj) over the runners with a y",
            "log_loss": "per race -ln q_proj of the winner (y_finish_pos 1)",
            "fav_dir_hit": (
                "the k favourite's (lowest O_k with a y) direction to the final predicted by the "
                "sign of y_hat (0.5 at 0)"
            ),
            "gains": "paired by race against rw and t6v2, per fold and pooled",
        },
        "bootstrap": {
            "unit": "the meeting (D7)",
            "level": boot["level"],
            "n_boot": boot["n_boot"],
            "seed": SEED,
            "sided": "one-sided",
        },
        "policy": {
            "rule": "Win bet where p x exp(ln_o_proj_tn) >= 1 + margin",
            "margin": MARGIN,
            "p": (
                "the stack's out-of-fold T-6 member export features/japan/members/"
                "stack_c4_v2-t6.parquet (a row only where member_train_end is before the race "
                "day), joined on race_id x horse_id"
            ),
            "rows": "each variant's out-of-fold executable rows at k (k 6..2)",
            "stake_yen": betting["stake_yen"],
            "day_cap_yen": betting["day_cap_yen"],
            "settle": (
                "the final Win dividend (y_win_dividend) of a winner (y_finish_pos 1); a runner "
                "without a final price refunded (mining.win_payout)"
            ),
            "pairing": (
                "the variant's return less t6v2's on the same rows (member_filter.paired_gain, "
                "meeting bootstrap)"
            ),
            "without_top": list(TOP),
            "protocol": 2,
        },
        "nulls": {
            "seeds": list(nulls.NULL_SEEDS),
            "odds_edges": list(nulls.ODDS_EDGES),
            "placebo_full": (
                "per seed and k one permutation of the residual ln p - ln q_k across each race's "
                "eligible runners (the races and runners in sorted order), p renormalised to its "
                "race's sum, shared by every variant; each variant's bets on it settled"
            ),
            "odds_matched": (
                "nulls.OddsPool over the variant's eligible rows at k, banded on O_k by "
                "odds_edges and member_fold"
            ),
        },
        "remaining_move_share": (
            "per whole minute of post - stamp: sum (ln O_final - ln O_k)^2 / sum (ln O_final - "
            "ln O_T6)^2 over every kept development row with a final price and a T-6 Team-Nave "
            "Win price (tn_late_t6_win_odds)"
        ),
        "exports": (
            "features/japan/nowcast_tn/<variant>.parquet: race_id, horse_id, horse_no, k, fold, "
            "train_end, stamp_utc, stamp_offset_s, age_s, executable, y_hat, ln_q_proj_tn, "
            "ln_o_proj_tn of every test row of each fitted fold"
        ),
        "records": (
            "one forecast record per variant x k (per-fold and pooled metrics; failed when no "
            "fold is scored) and one policy record per variant x k 6..2 (a k without an "
            "executable out-of-fold row: a failed record naming the reason, no bet)"
        ),
    }


def freeze(registry: Registry | None = None) -> str:
    """Freeze the family's spec (irreversible; again with the same spec is a no-op)."""
    registry = registry or default_registry(COUNTRY)
    return registry.freeze_family(FAMILY_ID, family_spec())


def check_frozen(registry: Registry) -> str:
    """The frozen spec hash; FamilyNotFrozen unless the family is frozen with `family_spec()`."""
    held = registry.frozen_spec_hash(FAMILY_ID)
    spec_hash = _spec_hash(family_spec())
    if held is None or held != spec_hash:
        raise FamilyNotFrozen(
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan nowcast-tn freeze` "
            "first; nothing was read"
        )
    return spec_hash


# --------------------------------------------------------------------------- the run


def exports_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "nowcast_tn"


def export_path(variant: str) -> Path:
    return exports_dir() / f"{variant}.parquet"


def offset_path() -> Path:
    return v2.export_path(OFFSET_VARIANT)


def stack_path() -> Path:
    return v2.stack_path(T6)


def _fold_scheme_text() -> str:
    s = _scheme()
    return (
        f"walk_forward {s.unit} x{s.test_length} {s.window}, min_train {s.min_train} "
        f"(late_min_train), embargo {s.embargo_days} d, over the development race days from "
        f"{SPAN_START.isoformat()}"
    )


def _record(*, label, status, params, builds, git_sha, metrics=(), notes=None) -> RunRecord:
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant=label,
        ticket=TICKET,
        git_sha=git_sha,
        data_builds=builds,
        sources=SOURCES,
        fold_scheme=_fold_scheme_text(),
        components={
            "model": "models.v0.nowcast_tn",
            "offset": f"{v2.FAMILY_ID}/{OFFSET_VARIANT}",
            "stack": "stack_c4_v2-t6",
            "comparator_rw": "q_k",
            "comparator_t6v2": "d6",
        },
        params=_clean(params),
        metrics=tuple(metrics),
        status=status,
        notes=notes,
    )


@dataclass
class RunResult:
    records: int
    statuses: dict[str, Counter]
    exports: dict[str, tuple[Path, int]]
    report_path: Path
    counts: dict[str, Any]


def _fail_all(registry, *, error, params, builds, git_sha) -> None:
    for k in KS:
        for variant in VARIANTS:
            record = _record(
                label=f"{variant}:t{k}",
                status="failed",
                params={**params, "variant": variant, "k": k, "error": error},
                builds=builds,
                git_sha=git_sha,
            )
            v0_folds._append(registry, record)
    write_summary(registry, summary_dir(COUNTRY))


def _file_build(path: Path, name: str) -> str:
    digest = v0_folds.file_digest(path)
    return f"{name}@{digest[:16]}"


def _frame_years(found) -> list[int]:
    from horsetrack.countries.japan.frame.blocks.spine import SPINE
    from horsetrack.countries.japan.frame.spec import block_file, frame_dir

    root, spine = frame_dir(), found[SPINE]
    last = datetime.now(timezone.utc).year + 1
    return [y for y in range(SPAN_START.year, last + 1) if (root / block_file(spine, y)).is_file()]


def _frame_build(found, years: Sequence[int]) -> str:
    """The frame files read: a digest of their names, sizes and times."""
    from horsetrack.countries.japan.frame.spec import block_file, frame_dir

    root = frame_dir()
    names = ["spine", "card", "y_price", "y_result"] + [
        f"tn_late_t{j}" for j in sorted({*KS, *(k + 1 for k in KS), T11, T6})
    ]
    digest = hashlib.sha256()
    for year in years:
        for name in names:
            if name not in found:
                continue
            path = root / block_file(found[name], year)
            try:
                st = path.stat()
                digest.update(f"{name}/{year}:{st.st_size}:{st.st_mtime_ns}\n".encode())
            except OSError:
                digest.update(f"{name}/{year}:missing\n".encode())
    return f"processed/japan/frame@{digest.hexdigest()[:16]}"


def _read_offsets() -> pd.DataFrame:
    path = offset_path()
    table = pq.read_table(path, columns=["race_id", "horse_no", "train_end", OFFSET_COLUMN])
    frame = table.to_pandas()
    frame["race_id"] = frame["race_id"].astype(str)
    return frame


def _read_stack() -> pd.DataFrame:
    path = stack_path()
    columns = ["race_id", "horse_id", "p", "member_fold", "member_train_end"]
    return pq.read_table(path, columns=columns).to_pandas()


def _load_rows(found, years, offsets) -> tuple[pd.DataFrame, dict[int, Counter], list[date]]:
    """Every k's rows of every year (holdout days never past `features`' first check), the drop
    counts per k, and the span's development race days."""
    from horsetrack.countries.japan.frame.load import load_frame

    parts: list[pd.DataFrame] = []
    dropped = {k: Counter() for k in KS}
    calendar: set[date] = set()
    for year in years:
        frame = load_frame([year], columns=frame_columns(), blocks=found)
        if not len(frame):
            continue
        days = pd.to_datetime(pd.Series(frame["race_date"], copy=False)).dt.date
        frame = frame.loc[(days >= SPAN_START).to_numpy(dtype=bool)].reset_index(drop=True)
        if not len(frame):
            continue
        for day in sorted({_day_of(d) for d in frame["race_date"]}):
            if not is_holdout_day(COUNTRY, day):
                calendar.add(day)
        ids = set(frame["race_id"].astype(str))
        mine = offsets.loc[offsets["race_id"].isin(ids).to_numpy(dtype=bool)]
        for k in KS:
            rows, out = features(frame, k, offsets=mine, carry=CARRY)
            dropped[k].update(out)
            parts.append(rows)
        del frame
    if not parts:
        raise ValueError(f"no Team-Nave row from {SPAN_START.isoformat()}")
    rows = pd.concat(parts, ignore_index=True)
    return rows, dropped, sorted(calendar)


def run(*, registry: Registry | None = None) -> RunResult:
    """Read, fit, score, export and settle every variant (module docstring). Raises
    FamilyNotFrozen before anything is read; after the check, a failure appends one failed
    record per variant x k and is re-raised."""
    registry = registry or default_registry(COUNTRY)
    spec_hash = check_frozen(registry)
    git_sha = _git_sha() or "unknown"
    common: dict[str, Any] = {"spec_hash": spec_hash, "protocol": 2}
    builds: dict[str, str] = {}
    try:
        from horsetrack.countries.japan.frame.blocks import registry as frame_registry

        lag = parity.load_lag()
        common.update({"lag_s": lag.lag_s, "adverse_lag_s": lag.adverse_lag_s})
        builds["teamnave_lag"] = _file_build(parity.lag_path(), "reports/teamnave-board-lag.json")
        found = frame_registry()
        years = _frame_years(found)
        if not years:
            raise ValueError(f"no spine file from {SPAN_START.year}")
        builds["frame"] = _frame_build(found, years)
        builds["offset"] = _file_build(
            offset_path(), f"features/japan/nowcast_t6_v2/{OFFSET_VARIANT}.parquet"
        )
        builds["stack"] = _file_build(stack_path(), "features/japan/members/stack_c4_v2-t6.parquet")
        offsets = _read_offsets()
        stack = _read_stack()
        rows, dropped, calendar = _load_rows(found, years, offsets)
        del offsets
        common["years"] = list(years)
        return _fit_score_export(
            rows,
            dropped=dropped,
            calendar=calendar,
            stack=stack,
            registry=registry,
            common=common,
            builds=builds,
            git_sha=git_sha,
            spec_hash=spec_hash,
        )
    except Exception as exc:
        _fail_all(
            registry,
            error=f"{type(exc).__name__}: {exc}",
            params=common,
            builds=builds or {"run": "nothing read"},
            git_sha=git_sha,
        )
        raise


def _fit_score_export(
    rows, *, dropped, calendar, stack, registry, common, builds, git_sha, spec_hash
) -> RunResult:
    boot = {**t6._bootstrap_settings(), "seed": SEED}
    scheme = _scheme()
    data = _prepare(rows)
    del rows
    folds = walk_forward(calendar, scheme=scheme)
    if not folds:
        raise ValueError("no scored fold on the span's development race days")
    n = len(data)
    fold_of = np.full(n, -1, dtype=np.int64)
    oof = {v: np.full(n, np.nan) for v in VARIANTS}
    fits: dict[str, dict[str, dict]] = {v: {} for v in VARIANTS}
    labels = [t6.fold_label(f.test_start) for f in folds]
    for i, fold in enumerate(folds):
        lo, hi = np.datetime64(fold.test_start, "D"), np.datetime64(fold.test_end, "D")
        test = (data.day >= lo) & (data.day <= hi)
        fold_of[test] = i
        train = data.executable & np.isfinite(data.y) & (data.day <= np.datetime64(fold.train_end))
        for variant in VARIANTS:
            entry: dict[str, Any] = {
                "train_end": fold.train_end.isoformat(),
                "train_rows": int(train.sum()),
                "test_rows": int(test.sum()),
            }
            try:
                if not test.any():
                    raise ValueError(f"no row on the test days of {labels[i]}")
                y_hat, info = _predict(variant, data, train, test, fold, scheme)
                oof[variant][test] = y_hat
                entry.update(info)
            except ValueError as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
            fits[variant][labels[i]] = entry
    statuses = {v: Counter() for v in VARIANTS}
    records = 0
    pooled: dict[tuple[str, int], list[FoldMetric]] = {}
    all_builds = dict(builds)
    for k in KS:
        at_k = data.k == k
        drop_k = {reason: int(dropped[k][reason]) for reason in DROPS}
        for variant in VARIANTS:
            others = [o for o in COMPARATORS if o != variant]
            metrics: list[FoldMetric] = []
            scored_folds = []
            for i, label in enumerate(labels):
                idx = np.flatnonzero(at_k & (fold_of == i) & np.isfinite(oof[variant]))
                if not idx.size:
                    continue
                try:
                    target, sc = _scores(
                        data, idx, {name: oof[name][idx] for name in (variant, *others)}
                    )
                    metrics += _metrics(
                        label, target, sc[variant], {o: sc[o] for o in others}, None
                    )
                    scored_folds.append(label)
                except ValueError as exc:
                    fits[variant][label].setdefault(f"score_error_t{k}", str(exc))
            idx = np.flatnonzero(at_k & (fold_of >= 0) & np.isfinite(oof[variant]))
            pooled_metrics: list[FoldMetric] = []
            if scored_folds:
                target, sc = _scores(
                    data, idx, {name: oof[name][idx] for name in (variant, *others)}
                )
                pooled_metrics = _metrics(
                    POOLED, target, sc[variant], {o: sc[o] for o in others}, boot
                )
                pooled[(variant, k)] = pooled_metrics
            status = "scored" if scored_folds else "failed"
            statuses[variant][status] += 1
            errors = {lab: e["error"] for lab, e in fits[variant].items() if "error" in e}
            params = {
                **common,
                "record": "forecast",
                "variant": variant,
                "k": k,
                "dropped": drop_k,
                "rows": int(at_k.sum()),
                "rows_executable": int((at_k & data.executable).sum()),
                "rows_repeat": int((at_k & data.repeat).sum()),
                "rows_on_test_days": int((at_k & (fold_of >= 0)).sum()),
                "folds": {lab: dict(fits[variant][lab]) for lab in labels},
                "scored_folds": scored_folds,
                "leaderboard": {
                    "kind": "model",
                    "pool": None,
                    "rule": f"the final Win price forecast {variant} from the board at post - {k}",
                    "selection": "decision_time",
                    "payout_rate": None,
                    "ci_level": boot["level"],
                    "n_unit": "races",
                },
            }
            if status == "failed":
                params["error"] = "; ".join(f"{lab}: {e}" for lab, e in errors.items()) or (
                    "no fold scored"
                )
            record = _record(
                label=f"{variant}:t{k}",
                status=status,
                params=params,
                builds=all_builds,
                git_sha=git_sha,
                metrics=(*metrics, *pooled_metrics) if status == "scored" else (),
            )
            v0_folds._append(registry, record)
            records += 1
    exports = _write_exports(
        data, oof, fold_of, folds, labels, spec_hash=spec_hash, git_sha=git_sha
    )
    policies, records_p = _policies(
        data,
        oof,
        fold_of,
        stack,
        dropped=dropped,
        common=common,
        builds=all_builds,
        git_sha=git_sha,
        registry=registry,
        boot=boot,
    )
    records += records_p
    write_summary(registry, summary_dir(COUNTRY))
    counts = {
        "rows": n,
        "rows_executable": int(data.executable.sum()),
        "rows_repeat": int(data.repeat.sum()),
        "rows_with_y": int(np.isfinite(data.y).sum()),
        "folds": len(folds),
        "race_days": len(calendar),
        "lag_s": common.get("lag_s"),
    }
    report_path = _write_report(
        data=data,
        oof=oof,
        fold_of=fold_of,
        labels=labels,
        fits=fits,
        pooled=pooled,
        policies=policies,
        dropped=dropped,
        statuses=statuses,
        exports=exports,
        counts=counts,
        boot=boot,
        spec_hash=spec_hash,
    )
    return RunResult(records, statuses, exports, report_path, counts)


# --------------------------------------------------------------------------- exports


def _write_exports(data, oof, fold_of, folds, labels, *, spec_hash, git_sha):
    written: dict[str, tuple[Path, int]] = {}
    manifest: dict[str, Any] = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "spec_hash": spec_hash,
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "column": EXPORT,
        "projected": PROJECTED,
        "variants": {},
    }
    ends = np.array([f.train_end for f in folds] + [None], dtype=object)
    names = np.array([*labels, ""], dtype=object)
    for variant in VARIANTS:
        idx = np.flatnonzero((fold_of >= 0) & np.isfinite(oof[variant]))
        order = np.lexsort((data.horse_no[idx], -data.k[idx], data.race[idx]))
        idx = idx[order]
        y_hat = oof[variant][idx]
        ln_o_proj = data.ln_o[idx] + y_hat
        ln_q_proj = t6._ln_normalised(data.group[idx], -ln_o_proj)
        table = pa.table(
            {
                "race_id": pa.array(data.race_id[idx].tolist(), pa.string()),
                "horse_id": pa.array(
                    [None if h is None else str(h) for h in data.horse_id[idx]], pa.string()
                ),
                "horse_no": pa.array(data.horse_no[idx], pa.int64()),
                "k": pa.array(data.k[idx], pa.int64()),
                "fold": pa.array(names[fold_of[idx]].tolist(), pa.string()),
                "train_end": pa.array(ends[fold_of[idx]].tolist(), pa.date32()),
                "stamp_utc": pa.array(
                    (data.stamp_ns[idx] // 1000).astype(np.int64), pa.timestamp("us", tz="UTC")
                ),
                "stamp_offset_s": pa.array(data.stamp_offset_s[idx], pa.float64()),
                "age_s": pa.array(data.age_s[idx], pa.float64()),
                "executable": pa.array(data.executable[idx], pa.bool_()),
                "y_hat": pa.array(y_hat, pa.float64()),
                EXPORT: pa.array(ln_q_proj, pa.float64()),
                PROJECTED: pa.array(ln_o_proj, pa.float64()),
            }
        )
        path = t6._write_parquet(export_path(variant), table)
        written[variant] = (path, table.num_rows)
        per_fold: dict[str, dict] = {}
        for i in np.unique(fold_of[idx]):
            per_fold[str(labels[i])] = {
                "train_end": folds[i].train_end.isoformat(),
                "rows": int((fold_of[idx] == i).sum()),
            }
        manifest["variants"][variant] = {
            "path": str(path),
            "rows": table.num_rows,
            "sha256": v0_folds.file_digest(path),
            "folds": per_fold,
        }
        del table
    write_report(
        exports_dir() / "manifest.json", json.dumps(manifest, indent=2) + "\n", sources=SOURCES
    )
    return written


# --------------------------------------------------------------------------- the policy


def _stack_join(data: _Data, stack: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each row's stack p and member_fold (NaN / None where the export lacks it or its row is
    in-sample for the race day: member_train_end on or after it, or missing), joined on race_id x
    horse_id (the export carries no horse number)."""
    horse = stack["horse_id"].astype(object)
    ok = horse.notna().to_numpy(dtype=bool)
    found = _lookup(
        [data.race_id, data.horse_id.astype(str)],
        [
            stack["race_id"].astype(str).to_numpy(dtype=object)[ok],
            horse.astype(str).to_numpy(dtype=object)[ok],
        ],
        "the stack's T-6 export",
    )
    p_all = _floats(stack["p"])[ok]
    ends = pd.to_datetime(pd.Series(stack["member_train_end"], copy=False)).to_numpy(
        dtype="datetime64[D]"
    )[ok]
    folds = stack["member_fold"].astype(object).to_numpy(dtype=object)[ok]
    p = np.full(len(data), np.nan)
    member_fold = np.full(len(data), None, dtype=object)
    have = found >= 0
    end = ends[found[have]]
    valid = ~np.isnat(end) & (end < data.day[have])
    rows = np.flatnonzero(have)[valid]
    p[rows] = p_all[found[have]][valid]
    member_fold[rows] = folds[found[have]][valid]
    p[~(np.isfinite(p) & (p > 0))] = np.nan
    return p, member_fold


def _bet_frame(data: _Data, idx: np.ndarray, stake: int) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "race_id": data.race_id[idx],
            "horse_id": data.horse_id[idx].astype(str),
            "meeting_id": [r.rsplit(":", 1)[0] for r in data.race_id[idx]],
            "won": data.won[idx],
            "win_dividend": data.dividend[idx],
            mining.STARTER: data.starter[idx],
        }
    )
    paid, refund = mining.win_payout(frame)
    return frame.assign(stake=float(stake), payout=paid * float(stake) / 100.0, refund=refund)


def _without_top(payout: np.ndarray, stake: float, top: int) -> float | None:
    if len(payout) <= top:
        return None
    paid = np.sort(payout)[::-1]
    return 100.0 * float(paid.sum() - paid[:top].sum()) / (stake * (len(paid) - top))


def _se(bets: pd.DataFrame) -> float | None:
    """The return per ¥100's meeting-clustered (linearised ratio) standard error."""
    if len(bets) < 2:
        return None
    stake = bets["stake"].to_numpy(dtype=float)
    paid = bets["payout"].to_numpy(dtype=float)
    total = float(stake.sum())
    ratio = float(paid.sum()) / total
    e = (paid - ratio * stake) / total
    codes = pd.factorize(bets["meeting_id"].astype(str).to_numpy(dtype=object))[0]
    cell = np.bincount(codes, weights=e)
    return 100.0 * math.sqrt(float((cell**2).sum()))


def _placebo_p(data, idx, p, seed) -> np.ndarray:
    """p with the residual ln p - ln q_k permuted across each race's runners of `idx` (races and
    runners in sorted order, numpy default_rng(seed)), renormalised to the race's sum of p."""
    race = pd.factorize(data.race_id[idx], sort=True)[0]
    horse = pd.factorize(data.horse_no[idx], sort=True)[0]
    canon = np.lexsort((horse, race))
    u = np.random.default_rng(seed).random(len(idx))
    moved = canon[np.lexsort((u, race[canon]))]
    resid = np.log(p) - data.ln_q[idx]
    new = resid.copy()
    new[canon] = resid[moved]
    out = np.exp(data.ln_q[idx] + new)
    scale = np.bincount(race, weights=p) / np.bincount(race, weights=out)
    return out * scale[race]


def _policies(data, oof, fold_of, stack, *, dropped, common, builds, git_sha, registry, boot):
    betting = _betting()
    stake = betting["stake_yen"]
    p_all, member_fold = _stack_join(data, stack)
    level, n_boot = boot["level"], boot["n_boot"]
    out: dict[tuple[str, int], dict] = {}
    records = 0
    from horsetrack.countries.japan.research.leaderboard_backfill import payout_rate

    rate = payout_rate("WIN")
    for k in POLICY_KS:
        base = (data.k == k) & (fold_of >= 0) & data.executable & np.isfinite(p_all)
        union = np.flatnonzero(base & np.isfinite(oof[T6V2]))
        position = np.full(len(data), -1, dtype=np.int64)
        position[union] = np.arange(len(union))
        p_union = p_all[union]
        fakes = (
            [_placebo_p(data, union, p_union, s) for s in nulls.NULL_SEEDS] if len(union) else []
        )
        candidates = _bet_frame(data, union, stake).assign(
            member_fold=member_fold[union].astype(str), win_odds=np.exp(data.ln_o[union])
        )
        pools: dict[tuple, nulls.OddsPool] = {}
        t6v2_hat = oof[T6V2]
        for variant in VARIANTS:
            idx = np.flatnonzero(base & np.isfinite(oof[variant]))
            pos = position[idx]
            params: dict[str, Any] = {
                **common,
                "record": "policy",
                "variant": variant,
                "k": k,
                "dropped": {r: int(dropped[k][r]) for r in DROPS},
                "stake_yen": stake,
                "margin": MARGIN,
                "day_cap": betting["day_cap_yen"],
                "eligible_rows": int(len(idx)),
                "eligible_races": int(len(np.unique(data.race[idx]))) if len(idx) else 0,
                "leaderboard": {
                    "kind": "comparator" if variant in COMPARATORS else "rule",
                    "pool": "WIN",
                    "rule": (
                        f"Win at post - {k} min: the stack's T-6 p x the {variant} projected "
                        f"final dividend >= {1 + MARGIN:g}"
                    ),
                    "selection": "decision_time",
                    "payout_rate": rate,
                    "ci_level": level,
                    "n_unit": "bets",
                },
            }
            if not len(idx) or (pos < 0).any():
                params["error"] = (
                    f"no eligible row: no out-of-fold executable row with the stack's p at "
                    f"post - {k} ({int(((data.k == k) & data.executable).sum())} executable, "
                    f"{int(((data.k == k) & data.repeat).sum())} repeating block t{k + 1}'s board)"
                    if not len(idx)
                    else "rows outside t6v2's eligible set"
                )
                record = _record(
                    label=f"{variant}:t{k}:policy",
                    status="failed",
                    params={**params, "nulls": {}},
                    builds=builds,
                    git_sha=git_sha,
                    notes={"error": params["error"]},
                )
                v0_folds._append(registry, record)
                records += 1
                out[(variant, k)] = {"error": params["error"]}
                continue
            proj = data.ln_o[idx] + oof[variant][idx]
            chosen = p_all[idx] * np.exp(proj) >= 1.0 + MARGIN
            bets = _bet_frame(data, idx[chosen], stake)
            summary = wc._settle(bets, n_boot=n_boot, level=level, seed=SEED)
            summary |= nulls.cash_and_power(bets, n_boot=n_boot, seed=SEED)
            payout = bets["payout"].to_numpy(dtype=float)
            figures = {
                f"return_per_100_without_top{t}": _without_top(payout, float(stake), t) for t in TOP
            }
            se = _se(bets)
            gain = None
            if variant != T6V2:
                inc = data.ln_o[idx] + t6v2_hat[idx]
                theirs = p_all[idx] * np.exp(inc) >= 1.0 + MARGIN
                gain = _pair(
                    data,
                    idx,
                    chosen,
                    theirs,
                    bets,
                    _bet_frame(data, idx[theirs], stake),
                    level=level,
                    n_boot=n_boot,
                )
                figures |= {
                    "return_per_100_gain_vs_t6v2": gain.gain,
                    "return_per_100_gain_vs_t6v2_lo": gain.lo,
                    "return_per_100_gain_vs_t6v2_hi": gain.hi,
                }
            own = float(summary["return_per_100"])
            # the nulls: the permuted p (one per seed, shared) and the odds-matched draw
            placebo = []
            for seed, fake in zip(nulls.NULL_SEEDS, fakes, strict=True):
                pick = fake[pos] * np.exp(proj) >= 1.0 + MARGIN
                placebo.append(
                    (seed, int(pick.sum()), mining.per_100(_bet_frame(data, idx[pick], stake)))
                )
            placebo_entry = nulls.entry(
                pd.DataFrame(placebo, columns=nulls.COLUMNS), n_bets=len(bets), own=own
            )
            key = (len(idx), int(pos.sum()))
            if key not in pools:
                pools[key] = nulls.OddsPool(
                    candidates.iloc[pos].reset_index(drop=True), nulls.ODDS_EDGES
                )
            odds_entry = pools[key].entry(bets, seeds=nulls.NULL_SEEDS, own=own)
            params |= {
                "n_bets": int(summary["n_bets"]),
                "n_meetings": int(summary["n_meetings"]),
                "n_refunds": int(summary["n_refunds"]),
                "return_per_100": own,
                "ci_lo": summary["ci_lo"],
                "ci_hi": summary["ci_hi"],
                "se_per_100": se,
                "p_against_cash": summary.get("p_against_cash"),
                "sd_per_100": summary.get("sd_per_100"),
                "bets_needed": summary.get("bets_needed"),
                **figures,
                "nulls": {"placebo_full": placebo_entry, "odds_matched": odds_entry},
            }
            metrics = [FoldMetric(DEVELOPMENT, "n_bets", float(len(bets)), None, None, len(bets))]
            if len(bets):
                lo, hi = _opt(summary["ci_lo"]), _opt(summary["ci_hi"])
                if lo is None or hi is None:
                    lo = hi = None
                metrics.append(FoldMetric(DEVELOPMENT, "return_per_100", own, lo, hi, len(bets)))
                metrics.append(
                    FoldMetric(
                        DEVELOPMENT,
                        "n_meetings",
                        float(summary["n_meetings"]),
                        None,
                        None,
                        int(summary["n_meetings"]),
                    )
                )
                if se is not None and math.isfinite(se):
                    metrics.append(FoldMetric(DEVELOPMENT, "se_per_100", se, None, None, len(bets)))
            if gain is not None and gain.gain is not None and math.isfinite(gain.gain):
                lo, hi = _opt(gain.lo), _opt(gain.hi)
                if lo is None or hi is None:
                    lo = hi = None
                metrics.append(
                    FoldMetric(
                        DEVELOPMENT,
                        "return_per_100_gain_vs_t6v2",
                        gain.gain,
                        lo,
                        hi,
                        int(len(np.unique(data.race[idx]))),
                    )
                )
            record = _record(
                label=f"{variant}:t{k}:policy",
                status="scored",
                params=params,
                builds=builds,
                git_sha=git_sha,
                metrics=metrics,
            )
            v0_folds._append(registry, record)
            records += 1
            out[(variant, k)] = {
                **{
                    name: params.get(name)
                    for name in (
                        "n_bets",
                        "return_per_100",
                        "ci_lo",
                        "ci_hi",
                        "se_per_100",
                        "p_against_cash",
                        "sd_per_100",
                        "bets_needed",
                        "eligible_rows",
                    )
                },
                **figures,
                "nulls": params["nulls"],
            }
    return out, records


def _pair(data, idx, mine_pick, their_pick, mine, theirs, *, level, n_boot):
    """The variant's return per ¥100 less t6v2's on the same rows (`paired_gain` by meeting)."""
    meetings = sorted({r.rsplit(":", 1)[0] for r in data.race_id[idx]})
    sums = {m: [0.0, 0.0, 0.0, 0.0] for m in meetings}
    for frame, slot in ((theirs, 0), (mine, 2)):
        for meeting, stake, paid in zip(
            frame["meeting_id"], frame["stake"], frame["payout"], strict=True
        ):
            sums[meeting][slot] += float(stake)
            sums[meeting][slot + 1] += float(paid)
    return paired_gain(((m, *v) for m, v in sums.items()), seed=SEED, n_boot=n_boot, level=level)


# --------------------------------------------------------------------------- the report


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{value:.{digits}f}" if math.isfinite(value) else "-"


def _cell(found: Mapping[str, FoldMetric], name: str) -> str:
    m = found.get(name)
    if m is None:
        return "-"
    return f"{_fmt(m.value, 5)} [{_fmt(m.lo, 5)}, {_fmt(m.hi, 5)}]"


def _remaining_share(
    data: _Data,
) -> tuple[list[tuple[int, float, int]], list[tuple[int, float, int]]]:
    """The remaining-move share by whole minute of post - stamp and by nominal k: (key, share,
    rows) over every kept row with a final price and a T-6 Team-Nave Win price."""
    ok = np.isfinite(data.y) & np.isfinite(data.ln_o_t6) & np.isfinite(data.stamp_offset_s)
    final = data.y + data.ln_o
    a = np.where(ok, data.y**2, 0.0)
    b = np.where(ok, (final - data.ln_o_t6) ** 2, 0.0)
    minute = np.where(
        ok, np.round(np.where(ok, data.stamp_offset_s, 0.0)).astype(np.int64) // 60, -1
    )
    out = []
    for key_values in (minute, np.where(ok, data.k, -1)):
        rows = []
        for key in sorted(set(key_values[ok].tolist())):
            at = ok & (key_values == key)
            den = float(b[at].sum())
            if den > 0:
                rows.append((int(key), float(a[at].sum()) / den, int(at.sum())))
        out.append(rows)
    return out[0], out[1]


def _rmse_rows(data, oof, fold_of, keyed: np.ndarray, keys: Sequence) -> list[str]:
    lines = []
    for key in keys:
        at = (keyed == key) & (fold_of >= 0) & np.isfinite(data.y)
        cells = []
        for variant in VARIANTS:
            ok = at & np.isfinite(oof[variant])
            cells.append(
                _fmt(math.sqrt(float(((data.y[ok] - oof[variant][ok]) ** 2).mean())))
                if ok.any()
                else "-"
            )
        lines.append(f"| {key} | {int(at.sum())} | " + " | ".join(cells) + " |")
    return lines


def _executable_lines(data: _Data, lag_s: float | None) -> list[str]:
    """The rows each k kept, made executable and lost to (b), a repeat of block t<k+1>'s Win
    board out by the cutoff; and whether any board stamped after post - 4 is executable."""
    lines = [
        "## Executable rows by decision time",
        "",
        "Executable: k > 1, the Win board out by the placer's cutoff and a new decision (its "
        "stamp newer than the runner's Win board on block t<k+1>; k = 6 always). A repeat is "
        "out by the cutoff but repeats block t<k+1>'s board: predicted and exported, never "
        "trained on or bet.",
        "",
        "| k | rows | executable | repeat (lost to the new-decision rule) | newest executable "
        "stamp |",
        "|---|---|---|---|---|",
    ]
    for k in KS:
        at = data.k == k
        exe = at & data.executable
        newest = (
            f"post - {float(np.nanmin(data.stamp_offset_s[exe])):.0f} s" if exe.any() else "none"
        )
        lines.append(
            f"| {k} | {int(at.sum())} | {int(exe.sum())} | {int((at & data.repeat).sum())} | "
            f"{newest} |"
        )
    late = data.executable & (data.stamp_offset_s < 4 * 60)
    lag = "?" if lag_s is None else f"{float(lag_s):g}"
    lines += [
        "",
        f"Executable rows on a board stamped after post - 4 min: {int(late.sum())} (Team-Nave's "
        f"lag {lag} s)"
        + (": at this lag no Team-Nave board after T-4 is executable." if not late.any() else "."),
        "",
    ]
    return lines


def _write_report(
    *,
    data,
    oof,
    fold_of,
    labels,
    fits,
    pooled,
    policies,
    dropped,
    statuses,
    exports,
    counts,
    boot,
    spec_hash,
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = paths.reports_dir() / "nowcast-tn" / f"{FAMILY_ID}-{spec_hash[:12]}-{stamp}.md"
    head = "| key | rows | " + " | ".join(VARIANTS) + " |"
    rule = "|---|---|" + "---|" * len(VARIANTS)
    lines = [
        f"# {FAMILY_ID}: the final Win price from the latest usable Team-Nave board (#{TICKET})",
        "",
        f"Private (Team-Nave and JRA-VAN, D21). Spec {spec_hash}. Bootstrap: meeting clusters, "
        f"{boot['n_boot']} replicates, one-sided level {boot['level']} (the bounds are one-sided "
        f"{1 - boot['level']:.0%}/{boot['level']:.0%}), seed {boot['seed']}. A loss gain is the "
        "comparator's value less the variant's (positive: the variant is better).",
        "",
        "## Counts",
        "",
        *[f"- {k}: {v}" for k, v in sorted(counts.items())],
        "",
        "Races dropped by decision time:",
        "",
        "| k | " + " | ".join(DROPS) + " |",
        "|---|" + "---|" * len(DROPS),
        *[f"| {k} | " + " | ".join(str(int(dropped[k][r])) for r in DROPS) + " |" for k in KS],
        "",
        *_executable_lines(data, counts.get("lag_s")),
        "## Records by variant",
        "",
        *[f"- {v}: {dict(sorted(statuses[v].items()))}" for v in VARIANTS],
        "",
        "## Remaining-move share by actual stamp offset",
        "",
        "sum (ln O_final - ln O_k)^2 / sum (ln O_final - ln O_T6)^2 over every kept development "
        "row with a final price and a T-6 Team-Nave Win price, by whole minute of post - stamp.",
        "",
        "| stamp offset | share | rows |",
        "|---|---|---|",
    ]
    by_minute, by_k = _remaining_share(data)
    lines += [f"| post - {m} min | {share:.4f} | {n} |" for m, share, n in by_minute]
    lines += [
        "",
        "By nominal decision time (descriptive):",
        "",
        "| decision | share | rows |",
        "|---|---|---|",
    ]
    lines += [f"| k = {k} | {share:.4f} | {n} |" for k, share, n in by_k]
    lines += ["", "## Forecast accuracy pooled over the scored folds", ""]
    for k in KS:
        lines += [
            f"### k = {k}",
            "",
            "| variant | RMSE y | KL | log loss | fav hit | LL gain vs rw [lo, hi] | LL gain vs "
            "t6v2 [lo, hi] | KL gain vs t6v2 [lo, hi] |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for variant in VARIANTS:
            found = {m.metric: m for m in pooled.get((variant, k), [])}
            lines.append(
                f"| {variant} | {_fmt(getattr(found.get('rmse_y'), 'value', None))} | "
                f"{_fmt(getattr(found.get('kl'), 'value', None), 5)} | "
                f"{_fmt(getattr(found.get('log_loss'), 'value', None), 5)} | "
                f"{_fmt(getattr(found.get('fav_dir_hit'), 'value', None))} | "
                f"{_cell(found, 'log_loss_gain_vs_rw')} | {_cell(found, 'log_loss_gain_vs_t6v2')} "
                f"| {_cell(found, 'kl_gain_vs_t6v2')} |"
            )
        lines.append("")
    lines += [
        "## Fold stability: winner log-loss gain vs t6v2 per fold (point), executable k pooled",
        "",
        "| fold | " + " | ".join(FITTED) + " |",
        "|---|" + "---|" * len(FITTED),
    ]
    exe = data.executable & np.isfinite(data.y)
    for i, label in enumerate(labels):
        cells = []
        for variant in FITTED:
            idx = np.flatnonzero(exe & (fold_of == i) & np.isfinite(oof[variant]))
            if not idx.size:
                cells.append("failed")
                continue
            target, sc = _scores_grouped(
                data, idx, {variant: oof[variant][idx], T6V2: oof[T6V2][idx]}
            )
            gain = sc[T6V2] - sc[variant]
            cells.append(_fmt(float(np.nanmean(gain)), 5) if np.isfinite(gain).any() else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Accuracy by actual stamp offset (RMSE of y, out of fold)", "", head, rule]
    minute = np.where(
        np.isfinite(data.stamp_offset_s),
        np.round(np.nan_to_num(data.stamp_offset_s)).astype(np.int64) // 60,
        -1,
    )
    lines += _rmse_rows(data, oof, fold_of, minute, sorted(set(minute[fold_of >= 0].tolist())))
    lines += ["", "## Accuracy by board age (RMSE of y, out of fold)", "", head, rule]
    age = np.select(
        [data.age_s <= 0, data.age_s <= 60, data.age_s <= 120],
        ["0 s", "1-60 s", "61-120 s"],
        default="over 120 s",
    )
    lines += _rmse_rows(data, oof, fold_of, age, ["0 s", "1-60 s", "61-120 s", "over 120 s"])
    lines += ["", "## Accuracy by path coverage (RMSE of y, out of fold)", "", head, rule]
    velocity = np.isfinite(data.num[:, FEATURES.index("velocity")])
    accel = np.isfinite(data.num[:, FEATURES.index("acceleration")])
    coverage = np.where(accel, "three boards", np.where(velocity, "two boards", "one board"))
    lines += _rmse_rows(data, oof, fold_of, coverage, ["three boards", "two boards", "one board"])
    lines += ["", "## The policy: p x O_hat >= 1 + margin, every bet, no day cap", ""]
    for k in POLICY_KS:
        lines += [
            f"### k = {k}",
            "",
            "| variant | eligible | bets | return | CI [lo, hi] | without top 1 | without top 5 "
            "| vs t6v2 [lo, hi] | p vs cash |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        rows = []
        for variant in VARIANTS:
            got = policies.get((variant, k), {})
            if "error" in got:
                lines.append(f"| {variant} | - | - | failed: {got['error']} | | | | | |")
                continue
            lines.append(
                f"| {variant} | {got.get('eligible_rows')} | {got.get('n_bets')} | "
                f"{_fmt(got.get('return_per_100'), 2)} | [{_fmt(got.get('ci_lo'), 2)}, "
                f"{_fmt(got.get('ci_hi'), 2)}] | {_fmt(got.get('return_per_100_without_top1'), 2)}"
                f" | {_fmt(got.get('return_per_100_without_top5'), 2)} | "
                f"{_fmt(got.get('return_per_100_gain_vs_t6v2'), 2)} "
                f"[{_fmt(got.get('return_per_100_gain_vs_t6v2_lo'), 2)}, "
                f"{_fmt(got.get('return_per_100_gain_vs_t6v2_hi'), 2)}] | "
                f"{_fmt(got.get('p_against_cash'))} |"
            )
            summary = {
                "n_bets": got.get("n_bets") or 0,
                "return_per_100": got.get("return_per_100"),
                "p_against_cash": got.get("p_against_cash"),
                "sd_per_100": got.get("sd_per_100"),
                "bets_needed": got.get("bets_needed"),
                "return_per_100_capped": None,
            }
            rows.append((f"{variant} at k {k}", summary, got.get("nulls")))
        lines += nulls.report_lines(rows)
        lines.append("")
    lines += ["## Fits by fold", ""]
    for variant in FITTED:
        lines.append(
            f"- {variant}: "
            + "; ".join(
                f"{lab} "
                + ", ".join(f"{a}={b}" for a, b in sorted(e.items()) if a not in ("train_end",))
                for lab, e in fits[variant].items()
            )
        )
    lines += ["", "## Exports", ""]
    lines += [f"- {v}: {p} ({n} rows)" for v, (p, n) in exports.items()]
    lines += ["", "Nothing is adopted or rejected (D19).", ""]
    return write_report(path, "\n".join(lines), sources=SOURCES)


def _scores_grouped(data, idx, y_hats):
    """Per race x k of `idx` the winner's log loss of each predictor (NaN without a winner)."""
    group = data.group[idx]
    _, inv = np.unique(group, return_inverse=True)
    won = data.won[idx]
    wins = np.bincount(inv, weights=won.astype(float))
    out = {}
    for name, y_hat in y_hats.items():
        ln_q = t6._ln_normalised(group, -(data.ln_o[idx] + y_hat))
        loss = np.bincount(inv, weights=np.where(won, -ln_q, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(wins > 0, loss / np.maximum(wins, 1.0), np.nan)
    return None, out


# --------------------------------------------------------------------------- the command

nowcast_tn_app = typer.Typer(
    no_args_is_help=True,
    help="#1135: the final Win price from the latest usable Team-Nave board (one pooled model).",
)


@nowcast_tn_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    try:
        spec_hash = freeze()
    except (FamilyAlreadyFrozen, ValueError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {FAMILY_ID} {spec_hash}")


@nowcast_tn_app.command("run")
def run_command() -> None:
    """Fit, score, export and settle every variant x decision time on the frame's Team-Nave
    blocks, the records and the private report; `freeze` first."""
    try:
        result = run()
    except FamilyNotFrozen as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    except Exception as exc:  # the failed records are written; say why and stop
        typer.echo(f"failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from None
    for name, value in sorted(result.counts.items()):
        typer.echo(f"{name}: {value}")
    for variant in VARIANTS:
        path, n = result.exports[variant]
        status = dict(sorted(result.statuses[variant].items()))
        typer.echo(f"{variant}: {status}; {path} ({n} rows)")
    typer.echo(f"records={result.records} report={result.report_path}")
