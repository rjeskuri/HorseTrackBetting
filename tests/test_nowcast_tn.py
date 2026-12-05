"""Ticket #1135: the final Win price forecast re-fitted on Team-Nave's late boards as ONE pooled
model over the decision times T-6 .. T-1 (the owner's "Timed policy", 2026-12-04, and decisions of
2026-12-05), on the rule-2 `tn_late` blocks (#1147), learning only the increment over #1091's
JRA-VAN T-6 forecast.

Module under test: `horsetrack.countries.japan.models.v0.nowcast_tn` (new), and the command
`horsetrack japan nowcast-tn freeze|run` (registered in `horsetrack.cli` like `nowcast-t6`). The
names below are the tests' choice; extra keyword arguments with defaults are free. Contract:

- `FAMILY_ID = "japan-nowcast-tn-v2"` (v1 is the superseded first run, kept on the record);
  `KS`, the decision-time grid (6, 5, 4, 3, 2, 1);
  `VARIANTS`, every variant: the comparators "rw" (y_hat 0) and "t6v2" (y_hat d6), "ridge", at
  least one "hgb-..." whose name is a key of `nowcast_t6.HGB_GRID` (#1050's grid or a frozen
  subset), and "select" (features, regularisation and recency picked per fold by inner
  chronological CV on the fold's training rows under the embargo, by winner log-likelihood at the
  projected q). Every "hgb" variant early-stops on the latest tenth of its fold's training race
  days (at least one, never a random split), so a fold with one training race day cannot fit it.
  Fits are deterministic.
- `features(frame, k, *, offsets) -> (rows, dropped)`, pure (no file read). `frame` is the master
  frame as `frame.load.load_frame` returns it, its `tn_late_t<j>` blocks rule 2's (#1147); the
  builder reads only the spine's columns (race_id, horse_id, race_date, venue, race_no, horse_no,
  post_utc), the card's `race_class` and `surface`, y_price's `y_final_win_odds` and the
  `tn_late_t<j>` blocks. `offsets` is #1091's out-of-fold export as its parquet reads back
  (race_id, horse_id, horse_no, fold, train_end, y_hat, `ln_q_proj_t6v2`). The board at k is block
  `tn_late_t<k>` as built (the block owns the selector); nothing of a block t<j> with j < k is
  read. One row per runner priced on the Win board at k (has_tn_late_t<k> 1, `_win_odds` > 0) of
  a race kept, with race_id, horse_id, horse_no, `k`, and:
  - the board: `stamp_utc` (block k's), `stamp_offset_s` = post_utc - stamp_utc in seconds,
    `age_s` (block k's), `avail_utc` = the Win board's availability (`_win_avail_utc`: Place
    never delays Win), `executable` = k != 1, (a) the Win board out by the placer's cutoff,
    avail_utc <= post - placer_close_s - placer_margin_s (config/betting.yaml), and (b) a new
    decision: at k = 6, the grid's first point, always; at k < 6 only when the runner's Win board
    stamp at k is newer than its Win board stamp on block t<k+1> (a runner with no Win board on
    t<k+1> qualifies). A row repeating block t<k+1>'s board is still a row (predicted out of
    fold, exported) with executable false: never a training row, never a policy bet;
  - `ln_o` = ln O_k; `ln_q` = ln q_k, q = 1/O normalised over the race's runners priced at k;
  - `move_t11`, `move_t6`: ln q_k - ln q_j, q_j normalised over the race's runners priced on block
    t<j>; NaN where the runner is unpriced there (no board included);
  - `prev_gap_min`: (block k's stamp_utc - its prev_stamp_utc) in minutes, NaN without one;
  - `velocity` = (ln q_k - ln q_prev) / the minutes from block k's `_prev_stamp_utc` to its
    `_stamp_utc`, q_prev normalised over the race's runners with a `_prev_win_odds` on block k (a
    runner scratched at k but priced before stays in that sum); NaN without a previous board, for
    a runner unpriced on it, and when the two stamps are equal;
  - `acceleration` = (velocity_k - velocity_{k+1}) / the minutes from block k+1's stamp to block
    k's, velocity_{k+1} the same quantity on block t<k+1>; NaN when either velocity is NaN or the
    two stamps are equal (so three distinct boards). No interpolation anywhere;
  - `n_snapshots_10m` (block k's);
  - `<x>_missing` for x in move_t11, move_t6, prev_gap_min, velocity and acceleration: true (1)
    exactly where x is NaN;
  - `class_group` (the card's race_class as `nowcast_t6.class_groups()` groups it), `surface`
    (the card's), `field_band` (the runners priced on the Win board at k: <= 10, 11-14, 15-18);
    the tests pin the partitions the labels induce, and the surface text;
  - `d6` = ln q_k - the runner's `ln_q_proj_t6v2` (the offset; the fit is y - d6, y_hat = d6 +
    f(x));
  - y = ln O_final - ln O_k, O_final the runner's `y_final_win_odds`; NaN without one.
  `dropped` counts the races left out at k, each once, checked in this order: "holdout" (a race on
  a holdout day, `core.eval.holdout.is_holdout_day` asked at the call: nothing else of it is looked
  at, its offset rows included), "vendor_gap" (`teamnave.gaps.vendor_gap(race_date, venue,
  race_no)`), "jump" (card surface "jump"), "no_win_board" (no runner priced on the Win board at
  k), "no_offset" (a runner priced at k without an `offsets` row). An offset row of a race kept
  whose train_end is not before the race day raises `models.stacking.InvalidProvenance`.
- `nowcast_tn_live(board_series, decision_time, *, post_utc, card, lag) -> pd.DataFrame`
  (display-only): one race's `teamnave_odds` rows (`teamnave.tables.SCHEMA`, TAN and FUKU, label
  snapshots with a null stamp included), the decision instant, the race's post, the card
  ({"race_class", "surface"}) and Team-Nave's lag (`teamnave.parity.TeamNaveLag`). Through the
  same selector (`board.availability.board_available`, a row out at stamp + lag_s) it gives
  horse_no and the feature columns `features` gives the race at k from frame files built on the
  same rows, when decision_time is the history's decision for k, post - k + lag_s (so the stamp
  cutoff is decision_time - lag_s). A jump card gives no row. No row stamped after the cutoff, no
  row out after the decision and no label snapshot moves a value.
- The run, `freeze` then `run`: `freeze` freezes `family_spec()` (holding late_min_train from
  config/folds.yaml's warmups, the offset variant "cross-pool", the policy margin 0.05 and the flat
  stake of config/betting.yaml) and reads no data file; `run` exits non-zero before it reads any
  file under `processed/`, #1091's export or the stack's export unless the family is frozen with
  exactly that spec. Frozen, it reads the master frame through `load_frame` (the years with a spine
  file from 2020; only the spine, card, y_price, y_result and tn_late blocks are built here) and
  #1091's "cross-pool" export, builds `features` at every k and pools them; folds: the japan scheme
  with min_train = late_min_train, walk-forward over the development race days, each fold fitted on
  the EXECUTABLE rows with a y of the days on or before its embargoed train_end (non-executable
  rows are predicted, never trained on). Records: one or more per variant x k (`params["variant"]`,
  `params["k"]`, "teamnave" in sources), a variant x k that cannot be fitted a `failed` record;
  the scored ones' metric names cover "rmse", "kl", the winner's log loss ("loss" or "nll") and the
  favourite-direction hit ("fav"), and for the fitted variants the paired gains naming "rw" and
  "t6v2"; each variant x k record's params carry that k's drop counts under keys naming each
  reason of `dropped` and, for k 5..2, under a key naming "repeat", the number of rows `features`
  keeps at k (every development day; holdout days never) whose Win board is out by the placer's
  cutoff but repeats block t<k+1>'s (not executable by (b)). Export: per variant
  `features/japan/nowcast_tn/<variant>.parquet` keyed by race_id x horse_id x horse_no x k with
  fold, train_end, stamp_utc, stamp_offset_s, age_s, executable, y_hat, `ln_q_proj_tn` (q_proj =
  1/O_hat normalised within race x k) and `ln_o_proj_tn` = ln O_k + y_hat: every row `features`
  keeps on a fold's test days exactly once, train_end its fold's, before its race day;
  `manifest.json` beside them. A private report
  (`write_report`, under the data dir's `reports/`) names the family and holds, per whole minute m
  of post - stamp, a line naming m with the remaining-move share at four decimals: sum (ln O_final
  - ln O_k)^2 / sum (ln O_final - ln O_T6)^2 over the rows `features` keeps (every development day
  of the span) with a final price and a T-6 Team-Nave Win price (`tn_late_t6_win_odds`).
- The policy (owner 2026-12-05): per variant x executable k (6..2), exactly one record whose
  params carry "nulls": Win bets on the out-of-fold EXECUTABLE rows where p x exp(ln_o_proj_tn) >=
  1 + margin, p the stack's out-of-fold T-6 export (`features/japan/members/stack_c4_v2-t6.parquet`;
  only a row whose member_train_end is before the race day), at the flat stake with no race-day
  cap, settled at the final Win dividend: metrics "n_bets" and "return_per_100" (with its interval),
  figures under keys naming "top" for the return without the top 1 and the top 5 payouts, a figure
  naming "t6v2" for the paired difference against t6v2 (its point: the variant's return less
  t6v2's on the same races; t6v2 itself needs none), and `params["nulls"]` with "placebo_full"
  and "odds_matched" entries in `research.nulls`' format (#1148). A k with no executable row
  still has its policy record (scored with no bet, or failed with the reason), and a k = 1 policy
  record, if any, has no bet.
- Holdout days (D14) never reach a feature, fit, score, export, record or report.

Every price is synthetic (D21). The pure tests hand `features` frames built in the shape
`load_frame` returns (`nowcast_tn_synth.frame_of`, rule 2 worked out by hand); their expected values
are worked out below from those frames' columns, and anchored by a race whose numbers are written
out. The world tests build real frame files with the registered rule-2 blocks from a synthetic
`teamnave_odds` store, jravan store and Team-Nave lag file, beside synthetic #1091 and stack
exports, and derive expectations from the loaded frame.
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import io
import json
import math
import os
import pathlib
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

from horsetrack.core import config, env, paths
from horsetrack.core.eval.folds import Fold, load_country_scheme, load_country_warmups, walk_forward
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.frame.blocks import tn_late
from horsetrack.countries.japan.models.stacking import InvalidProvenance
from horsetrack.countries.japan.models.v0 import nowcast_t6
from horsetrack.countries.japan.research import nulls
from horsetrack.countries.japan.teamnave.gaps import vendor_gap
from horsetrack.countries.japan.teamnave.parity import TeamNaveLag

# isort: split
# (its own block: the sibling helper module)
import nowcast_tn_synth as syn
from nowcast_tn_synth import LAG, OFFSET_COLUMN, TN_KS, Race, Snapshot

MODULE = "horsetrack.countries.japan.models.v0.nowcast_tn"
COUNTRY = "japan"
FAMILY_ID = "japan-nowcast-tn-v2"
KS = (6, 5, 4, 3, 2, 1)
EXEC_KS = (6, 5, 4, 3, 2)  # post - 1 is never executable (owner 2026-12-04)
OFFSET_VARIANT = "cross-pool"  # #1091's best, the frozen default
RW, T6V2, RIDGE, SELECT = "rw", "t6v2", "ridge", "select"
COMPARATORS = (RW, T6V2)
MARGIN = 0.05  # the owner's target edge (2026-12-05)
BETTING = config.load_country_yaml(COUNTRY, "betting")
CUTOFF_S = float(BETTING["placer_close_s"]) + float(BETTING["placer_margin_s"])
FLAT_STAKE = int(BETTING["flat_stake_yen"])
OWNER_DAY_CAP = 30_000  # D19's live race-day limit: research scoring has none (#1162)
LATE_MIN_TRAIN = load_country_warmups(COUNTRY).late_min_train
NAN_ABLE = ("move_t11", "move_t6", "prev_gap_min", "velocity", "acceleration")
MISSING = {name: f"{name}_missing" for name in NAN_ABLE}
NUMERIC = (
    "ln_o",
    "ln_q",
    "stamp_offset_s",
    "age_s",
    "move_t11",
    "move_t6",
    "prev_gap_min",
    "velocity",
    "acceleration",
    "n_snapshots_10m",
)
GROUP = {  # the class grouping, for the partitions only (the labels are the module's)
    "DEBUT": "debut",
    "MAIDEN": "maiden",
    "C1": "c1",
    "C2": "c2",
    "C3": "c3",
    "OP": "open",
    "L": "open",
    "G1": "graded",
    "G2": "graded",
    "G3": "graded",
}
CLASSES = tuple(GROUP)
DROPS = ("holdout", "vendor_gap", "jump", "no_win_board", "no_offset")
EXPORT_COLUMNS = (
    "race_id",
    "horse_id",
    "horse_no",
    "k",
    "fold",
    "train_end",
    "stamp_utc",
    "stamp_offset_s",
    "age_s",
    "executable",
    "y_hat",
    "ln_q_proj_tn",
    "ln_o_proj_tn",
)

# The vendor's gaps of the committed config/teamnave.yaml that the fixtures use, restated:
# (day, venue or None for every venue, race_no or None for every race).
GAPS = (
    (date(2022, 10, 8), None, None),  # final_only
    (date(2024, 2, 10), None, None),  # final_only
    (date(2024, 7, 27), "NII", 12),  # partial, this race only
    (date(2024, 11, 3), None, None),  # partial, the whole day
)


def in_gap(day: date, venue: str, race_no: int) -> bool:
    return any(
        d == day and v in (None, venue) and n in (None, race_no) for d, v, n in GAPS
    )  # fmt: skip


def assert_gaps_restated(races: Sequence[Race]) -> None:
    """Fixture check: GAPS agrees with the committed config on every race used."""
    for race in races:
        committed = vendor_gap(race.day, race.venue, race.race_no) is not None
        assert committed == in_gap(race.day, race.venue, race.race_no), race.race_id


# ---------------------------------------------------------------------------------------------
# Values out of a frame row
# ---------------------------------------------------------------------------------------------


def num(value: object) -> float:
    if value is None or value is pd.NA:
        return math.nan
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out


def stamp(value: object) -> pd.Timestamp | None:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    out = pd.Timestamp(value)
    return out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")


def text(value: object) -> str | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return str(value)


def flag(value: object) -> bool:
    """A missing indicator or the executable flag read as a bool (1/0 or True/False)."""
    return num(value) == 1.0


def day_of(race_id: str) -> date:
    return date.fromisoformat(str(race_id).split(":")[1])


def minutes(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (a - b).total_seconds() / 60.0


def ln_shares(prices: Mapping[int, float]) -> dict[int, float]:
    total = sum(1.0 / o for o in prices.values())
    return {h: math.log((1.0 / o) / total) for h, o in prices.items()}


def field_key(n: int) -> int:
    return 0 if n <= 10 else 1 if n <= 14 else 2


# ---------------------------------------------------------------------------------------------
# The expected rows, worked out from a frame's columns by the contract's formulas
# ---------------------------------------------------------------------------------------------


def _priced(rows: Sequence[dict], j: int, column: str = "win_odds") -> dict[int, float]:
    out = {}
    for row in rows:
        if num(row[f"has_tn_late_t{j}"]) != 1:
            continue
        odds = num(row[f"tn_late_t{j}_{column}"])
        if math.isfinite(odds) and odds > 0:
            out[int(row["horse_no"])] = odds
    return out


def _velocity(rows: Sequence[dict], j: int) -> dict[int, float]:
    """Each runner's velocity on block j (NaN where undefined)."""
    now, before = _priced(rows, j), _priced(rows, j, "prev_win_odds")
    ln_now = ln_shares(now) if now else {}
    ln_before = ln_shares(before) if before else {}
    out = {}
    for row in rows:
        h = int(row["horse_no"])
        out[h] = math.nan
        t, t0 = stamp(row[f"tn_late_t{j}_stamp_utc"]), stamp(row[f"tn_late_t{j}_prev_stamp_utc"])
        if h in ln_now and h in ln_before and t is not None and t0 is not None and t > t0:
            out[h] = (ln_now[h] - ln_before[h]) / minutes(t, t0)
    return out


def projections(offsets: pd.DataFrame) -> dict[tuple[str, int], float]:
    return {
        (str(r), int(h)): float(v)
        for r, h, v in zip(offsets["race_id"], offsets["horse_no"], offsets[OFFSET_COLUMN],
                           strict=True)
    }  # fmt: skip


def reference(
    frame: pd.DataFrame, k: int, offsets: pd.DataFrame, *, held: frozenset[date] = frozenset()
):
    """(race_id, horse_no) -> the expected row, and the races dropped by reason."""
    want: dict[tuple[str, int], dict] = {}
    dropped = dict.fromkeys(DROPS, 0)
    proj = projections(offsets)
    races: dict[str, list[dict]] = {}
    for row in frame.to_dict("records"):
        races.setdefault(str(row["race_id"]), []).append(row)
    for race_id, rows in races.items():
        first = rows[0]
        day = day_of(race_id)
        if day in held:
            dropped["holdout"] += 1
            continue
        if in_gap(day, str(first["venue"]), int(first["race_no"])):
            dropped["vendor_gap"] += 1
            continue
        if text(first["surface"]) == "jump":
            dropped["jump"] += 1
            continue
        priced = _priced(rows, k)
        if not priced:
            dropped["no_win_board"] += 1
            continue
        if any((race_id, h) not in proj for h in priced):
            dropped["no_offset"] += 1
            continue
        ln_q = ln_shares(priced)
        on_11, on_6 = _priced(rows, 11), _priced(rows, 6)
        ln_11 = ln_shares(on_11) if on_11 else {}
        ln_6 = ln_shares(on_6) if on_6 else {}
        v_k, v_k1 = _velocity(rows, k), _velocity(rows, k + 1)
        for row in rows:
            h = int(row["horse_no"])
            if h not in priced:
                continue
            post = stamp(row["post_utc"])
            t_k = stamp(row[f"tn_late_t{k}_stamp_utc"])
            t_prev = stamp(row[f"tn_late_t{k}_prev_stamp_utc"])
            t_k1 = stamp(row[f"tn_late_t{k + 1}_stamp_utc"])
            acc = math.nan
            if (
                math.isfinite(v_k[h])
                and math.isfinite(v_k1.get(h, math.nan))
                and t_k is not None
                and t_k1 is not None
                and t_k != t_k1
            ):
                acc = (v_k[h] - v_k1[h]) / minutes(t_k, t_k1)
            avail = stamp(row[f"tn_late_t{k}_win_avail_utc"])
            out = avail is not None and avail <= post - pd.Timedelta(seconds=CUTOFF_S)
            # (b): block t<k+1>'s Win board stamp (none: no Win board there); k = 6 always new
            win_board = stamp(row[f"tn_late_t{k + 1}_win_avail_utc"]) is not None
            win_k1 = t_k1 if num(row[f"has_tn_late_t{k + 1}"]) == 1 and win_board else None
            new = k == KS[0] or win_k1 is None or t_k > win_k1
            final = num(row["y_final_win_odds"])
            race_class = text(row["race_class"])
            want[(race_id, h)] = {
                "horse_id": str(row["horse_id"]),
                "stamp_utc": t_k,
                "avail_utc": avail,
                "out": out,
                "new": new,
                "executable": k != 1 and out and new,
                "stamp_offset_s": (post - t_k).total_seconds(),
                "age_s": num(row[f"tn_late_t{k}_age_s"]),
                "ln_o": math.log(priced[h]),
                "ln_q": ln_q[h],
                "move_t11": ln_q[h] - ln_11[h] if h in ln_11 else math.nan,
                "move_t6": ln_q[h] - ln_6[h] if h in ln_6 else math.nan,
                "prev_gap_min": minutes(t_k, t_prev) if t_prev is not None else math.nan,
                "velocity": v_k[h],
                "acceleration": acc,
                "n_snapshots_10m": num(row[f"tn_late_t{k}_n_snapshots_10m"]),
                "d6": ln_q[h] - proj[(race_id, h)],
                "y": math.log(final) - math.log(priced[h]) if final > 0 else math.nan,
                "class_key": GROUP.get(race_class, "unknown") if race_class else "unknown",
                "surface": text(row["surface"]),
                "field_key": field_key(len(priced)),
                "o_k": priced[h],
                "o_6": on_6.get(h, math.nan),
                "final": final,
            }
    return want, dropped


def keyed(rows: pd.DataFrame) -> dict[tuple[str, int], dict]:
    out = {}
    for row in rows.to_dict("records"):
        key = (str(row["race_id"]), int(row["horse_no"]))
        assert key not in out, ("a runner twice", key)
        out[key] = row
    return out


def assert_partition(got: Sequence, want: Sequence, what: str) -> None:
    """`got` puts two items together exactly when `want` does."""
    assert len(got) == len(want), what
    for i in range(len(got)):
        for j in range(len(got)):
            assert (got[i] == got[j]) == (want[i] == want[j]), (what, i, j, list(got), list(want))


ROW_COLUMNS = {
    "race_id",
    "horse_id",
    "horse_no",
    "k",
    "stamp_utc",
    "avail_utc",
    "executable",
    "y",
    "d6",
    *NUMERIC,
    *MISSING.values(),
    "class_group",
    "surface",
    "field_band",
}


def assert_rows(rows: pd.DataFrame, want: Mapping, k: int, where: object) -> None:
    """`rows` are exactly the expected runners with the expected values (module docstring)."""
    missing = sorted(ROW_COLUMNS - set(rows.columns))
    assert not missing, (where, k, missing)
    got = keyed(rows)
    assert set(got) == set(want), (where, k, sorted(set(got) ^ set(want))[:6])
    order = sorted(want)
    for name in ("y", "d6", *NUMERIC):
        np.testing.assert_allclose(
            [num(got[key][name]) for key in order],
            [want[key][name] for key in order],
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"{where}: k {k}, {name}",
        )
    assert [int(got[key]["k"]) for key in order] == [k] * len(order), (where, k)
    for name in ("stamp_utc", "avail_utc"):
        assert [stamp(got[key][name]) for key in order] == [want[key][name] for key in order], (
            where, k, name)  # fmt: skip
    assert [flag(got[key]["executable"]) for key in order] == [
        want[key]["executable"] for key in order
    ], (where, k, "executable")
    for name, column in MISSING.items():
        assert [flag(got[key][column]) for key in order] == [
            math.isnan(want[key][name]) for key in order
        ], (where, k, column)
    assert [str(got[key]["horse_id"]) for key in order] == [want[key]["horse_id"] for key in order]
    assert [text(got[key]["surface"]) for key in order] == [want[key]["surface"] for key in order]
    for column, wanted in (("class_group", "class_key"), ("field_band", "field_key")):
        assert_partition(
            [text(got[key][column]) for key in order],
            [want[key][wanted] for key in order],
            f"{where}: k {k}, {column}",
        )


def assert_dropped(dropped: Mapping, want: Mapping, k: int, where: object) -> None:
    for reason in DROPS:
        assert int(dropped.get(reason, 0)) == want[reason], (where, k, reason, dict(dropped))


# ---------------------------------------------------------------------------------------------
# The hand-built races
# ---------------------------------------------------------------------------------------------

EVERY_MINUTE = (30, 25, 20, 16, 15, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
TWO_MINUTES = (30, 22, 17, 15, 12, 10, 8, 6, 4, 2)
IRREGULAR = (28, 18, 15, 11, 9, 6, 5, 3, 1)
GAPPY = (25, 16, 14, 11, 10, 7, 4, 3, 2)
POLLS = (29.5, 21.25, 15.0, 12.75, 11.0, 8.5, 6.0, 5.75, 4.5, 3.25, 2.0, 1.5, 1.0)  # repeated polls


def spread() -> tuple[Race, ...]:
    """Fourteen flat races over every class, both surfaces, every field band and every cadence
    (repeated polls of one stamp included), with scratches, late prices, runners without a final
    price and runners on no board."""
    out = []
    cadences = (EVERY_MINUTE, TWO_MINUTES, IRREGULAR, GAPPY, POLLS)
    sizes = (5, 8, 10, 11, 14, 15, 18, 7, 12, 16, 9, 13, 6, 17)
    for i, size in enumerate(sizes):
        day = date(2023, 4, 1) + timedelta(days=7 * (i // 3))
        venue = ("TOK", "HAN", "NAK")[i % 3]
        race_id = f"jra:{day.isoformat()}:{venue}:{3 + i % 9:02d}"
        scratch = {2: 9.0} if i % 4 == 1 else {size: 4.0} if i % 4 == 2 else {}
        late = {1: 12.0} if i % 5 == 0 else {3: 7.0} if i % 5 == 3 else {}
        out.append(
            syn.series(
                race_id,
                f"{11 + i % 5}:{(10 * i) % 60:02d}",
                race_class=CLASSES[i % len(CLASSES)],
                surface=("turf", "dirt")[i % 2],
                runners=size,
                offsets=cadences[i % len(cadences)],
                scratch=scratch,
                late=late,
                no_final=(size - 1,) if i % 3 == 0 else (),
                extra=(size + 2,) if i % 6 == 4 else (),
                scale=0.6 + 0.3 * (i % 4),
            )
        )
    return tuple(out)


SPREAD = spread()

# The drops: board values on every race, held day, gap, jump, missing boards and offsets apart
KEPT = (
    syn.series("jra:2024-06-01:TOK:11", "15:40", race_class="C2", surface="turf", runners=9,
               offsets=EVERY_MINUTE),
    syn.series("jra:2024-06-02:HAN:11", "15:35", race_class="OP", surface="dirt", runners=12,
               offsets=IRREGULAR, scratch={4: 5.0}),
)  # fmt: skip
LATE_START = syn.series(  # the history starts at post - 4: no Win board at k 6 and 5
    "jra:2024-06-01:TOK:09", "14:25", race_class="C1", surface="turf", runners=8,
    offsets=(4, 3, 2, 1),
)  # fmt: skip
LABELS_ONLY = syn.series(  # PRE-LAST-ODDS and LAST-ODDS only: no Win board at any k
    "jra:2024-06-01:TOK:10", "15:00", race_class="C3", surface="dirt", runners=7, offsets=(),
)  # fmt: skip
JUMP = syn.series(
    "jra:2024-06-01:TOK:08", "13:50", race_class="OP", surface="jump", runners=10,
    offsets=TWO_MINUTES,
)  # fmt: skip
G_FINAL = syn.series(  # final_only: the whole day
    "jra:2024-02-10:TOK:01", "10:05", race_class="MAIDEN", surface="dirt", runners=8,
    offsets=GAPPY,
)  # fmt: skip
G_RACE = syn.series(  # partial: NII 12 only
    "jra:2024-07-27:NII:12", "16:25", race_class="C1", surface="turf", runners=11,
    offsets=EVERY_MINUTE,
)  # fmt: skip
G_BESIDE = syn.series(  # the same day and venue, not in a gap
    "jra:2024-07-27:NII:11", "15:45", race_class="C2", surface="turf", runners=10,
    offsets=EVERY_MINUTE,
)  # fmt: skip
G_DAY = syn.series(  # partial: the whole day
    "jra:2024-11-03:TOK:11", "15:40", race_class="G3", surface="turf", runners=14,
    offsets=TWO_MINUTES,
)  # fmt: skip
NO_OFFSET = syn.series(  # horse 5 priced from post - 3.5 only, and not in #1091's export
    "jra:2024-06-02:HAN:10", "15:00", race_class="C1", surface="turf", runners=9,
    offsets=EVERY_MINUTE, late={5: 3.5},
)  # fmt: skip
HELD = date(2024, 6, 8)
HELD_RACES = (
    syn.series("jra:2024-06-08:TOK:11", "15:40", race_class="C2", surface="turf", runners=10,
               offsets=EVERY_MINUTE, poison=25.0),
    syn.series("jra:2024-06-08:TOK:08", "13:50", race_class="OP", surface="jump", runners=9,
               offsets=TWO_MINUTES, poison=25.0),  # a jump race on the held day: holdout first
)  # fmt: skip
DROP_RACES = (*KEPT, LATE_START, LABELS_ONLY, JUMP, G_FINAL, G_RACE, G_BESIDE, G_DAY, NO_OFFSET)


def drop_offsets(*extra: Race, in_sample: Sequence[str] = ()) -> pd.DataFrame:
    """#1091's export for DROP_RACES (and `extra`): every flat runner priced on a snapshot, the gap
    races too, NO_OFFSET's horse 5 left out."""
    races = (*DROP_RACES, *extra)
    frame = syn.offsets_frame(races, skip=[(NO_OFFSET.race_id, 5)])
    if in_sample:
        inside = frame["race_id"].isin(list(in_sample)).to_numpy()
        days = [day_of(r) for r in frame["race_id"]]
        frame["train_end"] = [d if i else e for d, e, i in zip(days, frame["train_end"], inside,
                                                                strict=True)]  # fmt: skip
    return frame


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    summary = tmp_path / "summary"  # a registry summary is never regenerated into the repo here
    monkeypatch.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    return root


@pytest.fixture
def tn(data_dir, monkeypatch) -> ModuleType:
    module = importlib.import_module(MODULE)
    syn.stand_in(monkeypatch, (), module)  # no holdout day unless a test says so
    return module


# ---------------------------------------------------------------------------------------------
# DoD: the rows at every decision time, the board, its path and the offset
# ---------------------------------------------------------------------------------------------


def test_rows_at_each_k_are_the_board_its_path_the_offset_and_the_race_type(tn):
    """Fourteen races over every cadence (one-minute, two-minute, irregular, gapped, repeated
    polls of one stamp), field band, class and surface, with scratches, late prices, runners
    without a final price and runners on no board: at every k, one row per runner priced on the
    k board with its stamp, actual stamp offset, age, availability and executable flag, ln O_k,
    ln q_k, the moves from the T-11 and T-6 boards, the previous stamp gap, velocity,
    acceleration, the 10-minute count, the missing indicators, the race type, d6 and y, all as
    the contract's formulas give them on the frame's columns. The same race read at two decision
    times uses the board each one could see."""
    frame = syn.frame_of(SPREAD)
    offsets = syn.offsets_frame(SPREAD)
    seen = dict.fromkeys(("velocity", "acceleration", "move_t11", "prev_gap_min"), 0)
    executable = {k: set() for k in KS}
    repeats = dict.fromkeys(KS, 0)
    for k in KS:
        want, dropped = reference(frame, k, offsets)
        assert len(want) > 100 and not any(dropped.values()), k  # fixture
        rows, got_dropped = tn.features(frame, k, offsets=offsets)
        assert_rows(rows, want, k, "spread")
        assert_dropped(got_dropped, dropped, k, "spread")
        for name in seen:
            seen[name] += sum(math.isfinite(w[name]) for w in want.values())
        executable[k] = {w["executable"] for w in want.values()}
        repeats[k] = sum(w["out"] and not w["new"] for w in want.values())
    assert min(seen.values()) > 100, seen  # fixture: the path and the old boards are exercised
    # fixtures: at lag 45 s a board out by the cutoff is stamped by post - 3, so at k = 2 it is
    # block t3's; at k 5, 4 and 3 some rows are new boards and some repeat block t<k+1>'s
    assert executable[2] == executable[1] == {False}, executable
    assert all(executable[k] == {True, False} for k in (5, 4, 3)), executable
    assert all(repeats[k] > 10 for k in (5, 4, 3, 2)) and repeats[6] == 0, repeats
    # the board each decision time could see: one runner's board moves with k
    one = (SPREAD[0].race_id, 2)
    boards = {k: reference(frame, k, offsets)[0][one] for k in KS}
    assert len({b["stamp_utc"] for b in boards.values()}) == len(KS)  # fixture: a board a minute
    got = {k: keyed(tn.features(frame, k, offsets=offsets)[0])[one] for k in KS}
    assert [stamp(got[k]["stamp_utc"]) for k in KS] == [boards[k]["stamp_utc"] for k in KS]


def test_features_at_k_never_read_a_board_stamped_after_post_minus_k(tn):
    """For every k, every block t<j> with j < k (the boards stamped after the cutoff post - k,
    so out after the decision) is made wild (prices, stamps, availabilities, previous boards,
    counts, scratches, flags and has_ flags) and every final price changed: the features at k
    are the same; only y moves, with the final price."""
    frame = syn.frame_of(SPREAD)
    offsets = syn.offsets_frame(SPREAD)
    rng = np.random.default_rng(1135)
    floats = ("win_odds", "prev_win_odds", "place_lo", "place_hi", "age_s", "place_age_s")
    times = ("stamp_utc", "prev_stamp_utc", "avail_utc", "win_avail_utc", "place_stamp_utc",
             "place_avail_utc")  # fmt: skip
    for k in KS:
        base, _ = tn.features(frame, k, offsets=offsets)
        wild = frame.copy()
        for j in (j for j in TN_KS if j < k):
            p = f"tn_late_t{j}_"
            for suffix in floats:
                wild[p + suffix] = wild[p + suffix] * rng.uniform(0.2, 5.0, len(wild)) + 0.5
            for suffix in times:
                shift = pd.to_timedelta(rng.integers(-900, 900, len(wild)), unit="s")
                wild[p + suffix] = wild[p + suffix] + shift
            wild[p + "n_snapshots_10m"] = rng.integers(0, 40, len(wild)).astype("int32")
            for suffix in ("scratched", "post_close"):
                wild[p + suffix] = rng.integers(0, 2, len(wild)).astype(bool)
            wild[f"has_tn_late_t{j}"] = rng.integers(0, 2, len(wild)).astype("int8")
        wild["y_final_win_odds"] = wild["y_final_win_odds"] * 1.7
        got, _ = tn.features(wild, k, offsets=offsets)
        a, b = keyed(base), keyed(got)
        assert set(a) == set(b), k
        order = sorted(a)
        for name in (*NUMERIC, "d6"):
            np.testing.assert_allclose(
                [num(b[key][name]) for key in order],
                [num(a[key][name]) for key in order],
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"k {k}: {name} read a board stamped after post - {k}",
            )
        for name in ("executable", *MISSING.values()):
            assert [flag(b[key][name]) for key in order] == [flag(a[key][name]) for key in order]
        for name in ("stamp_utc", "avail_utc"):
            assert [stamp(b[key][name]) for key in order] == [stamp(a[key][name]) for key in order]
        for name in ("class_group", "surface", "field_band"):
            assert [text(b[key][name]) for key in order] == [text(a[key][name]) for key in order]
        moved = [num(b[key]["y"]) - num(a[key]["y"]) for key in order]
        finite = [m for m in moved if math.isfinite(m)]
        assert finite and np.allclose(finite, math.log(1.7)), k


# ---------------------------------------------------------------------------------------------
# Velocity and acceleration from the previous board and its stamp: one race, by hand
# ---------------------------------------------------------------------------------------------

# Boards stamped 8, 6, 3 and 1 minute out; post - 6 polled twice (the second poll is the board).
# Horse 3 is on the board unpriced until post - 3; horse 4 is scratched from post - 3 on.
HAND = Race(
    "jra:2023-04-01:NAK:05",
    "15:00",
    "C1",
    "turf",
    (1, 2, 3, 4),
    (
        Snapshot(8.0, {1: 2.6, 2: 3.4, 3: None, 4: 5.0}),
        Snapshot(6.0, {1: 2.5, 2: 3.5, 3: None, 4: 5.8}),
        Snapshot(5.75, {1: 2.4, 2: 3.6, 3: None, 4: 6.0}),
        Snapshot(3.0, {1: 2.0, 2: 4.0, 3: 8.0, 4: None}, frozenset({4})),
        Snapshot(1.0, {1: 1.8, 2: 4.4, 3: 7.0, 4: None}, frozenset({4})),
    ),
    {1: 1.7, 2: 4.6, 3: 6.8, 4: None},
)
S8 = {1: 2.6, 2: 3.4, 4: 5.0}
S6 = {1: 2.4, 2: 3.6, 4: 6.0}
S3 = {1: 2.0, 2: 4.0, 3: 8.0}
S1 = {1: 1.8, 2: 4.4, 3: 7.0}


def lq(board: Mapping[int, float], h: int) -> float:
    return math.log((1.0 / board[h]) / sum(1.0 / o for o in board.values()))


def test_velocity_acceleration_and_the_previous_stamp_gap_by_hand(tn):
    """By hand on one race (lag 45 s). Velocity at k is per minute between the k board's stamp and
    its previous board's (another stamp), each q normalised over its own board's priced runners
    (scratched horse 4 stays in the previous board's sum while it was priced there); NaN without a
    previous board or unpriced on it. Acceleration is the change from block k+1's velocity over
    the minutes between the two blocks' stamps; NaN when either velocity is NaN or the blocks share
    a stamp. The stamp offset, age, previous gap, 10-minute count, moves from the T-11 (none) and
    T-6 boards, d6, y and the executable flag follow: k = 6 and k = 3 are new boards out by the
    cutoff; k = 5, 4 and 2 repeat block t<k+1>'s board (out by the cutoff, not executable); post - 1
    never."""
    frame = syn.frame_of([HAND])
    post = pd.Timestamp(HAND.post_utc)
    assert stamp(frame["tn_late_t6_stamp_utc"].iloc[0]) == post - pd.Timedelta(minutes=6)
    assert num(frame["tn_late_t6_win_odds"].iloc[0]) == 2.4  # fixture: the second poll
    offsets = syn.offsets_frame([HAND])
    proj = projections(offsets)
    nan = math.nan
    v6 = {h: (lq(S6, h) - lq(S8, h)) / 2 for h in (1, 2, 4)}
    v3 = {h: (lq(S3, h) - lq(S6, h)) / 3 for h in (1, 2)}
    v1 = {h: (lq(S1, h) - lq(S3, h)) / 2 for h in (1, 2, 3)}
    cases = {
        # k: {horse: (velocity, acceleration)}
        6: {1: (v6[1], nan), 2: (v6[2], nan), 4: (v6[4], nan)},  # block 7's board has no prev
        5: {1: (v6[1], nan), 2: (v6[2], nan), 4: (v6[4], nan)},  # block 6: the same board
        4: {1: (v6[1], nan), 2: (v6[2], nan), 4: (v6[4], nan)},
        3: {
            1: (v3[1], (v3[1] - v6[1]) / 3),
            2: (v3[2], (v3[2] - v6[2]) / 3),
            3: (nan, nan),  # unpriced on the previous board
        },
        2: {1: (v3[1], nan), 2: (v3[2], nan), 3: (nan, nan)},  # block 3: the same board
        1: {1: (v1[1], (v1[1] - v3[1]) / 2), 2: (v1[2], (v1[2] - v3[2]) / 2), 3: (v1[3], nan)},
    }
    board = {6: S6, 5: S6, 4: S6, 3: S3, 2: S3, 1: S1}
    ages = {6: 0.0, 5: 60.0, 4: 120.0, 3: 0.0, 2: 60.0, 1: 0.0}
    offsets_s = {6: 360.0, 5: 360.0, 4: 360.0, 3: 180.0, 2: 180.0, 1: 60.0}
    gaps = {6: 2.0, 5: 2.0, 4: 2.0, 3: 3.0, 2: 3.0, 1: 2.0}
    counts = {6: 2, 5: 2, 4: 2, 3: 3, 2: 3, 1: 4}
    runs = {6: True, 5: False, 4: False, 3: True, 2: False, 1: False}  # executable, by hand
    final = {1: 1.7, 2: 4.6, 3: 6.8}
    for k, horses in cases.items():
        rows, _ = tn.features(frame, k, offsets=offsets)
        got = {int(h): r for (_, h), r in keyed(rows).items()}
        assert sorted(got) == sorted(horses), (k, sorted(got))
        for h, (velocity, acceleration) in horses.items():
            row = got[h]
            expected = {
                "velocity": velocity,
                "acceleration": acceleration,
                "ln_o": math.log(board[k][h]),
                "ln_q": lq(board[k], h),
                "move_t6": lq(board[k], h) - lq(S6, h) if h in S6 else nan,
                "move_t11": nan,  # no board stamped by post - 11
                "d6": lq(board[k], h) - proj[(HAND.race_id, h)],
                "y": math.log(final[h]) - math.log(board[k][h]) if h in final else nan,
                "age_s": ages[k],
                "stamp_offset_s": offsets_s[k],
                "prev_gap_min": gaps[k],
                "n_snapshots_10m": counts[k],
            }
            for name, value in expected.items():
                assert num(row[name]) == pytest.approx(value, rel=1e-9, abs=1e-12, nan_ok=True), (
                    k, h, name)  # fmt: skip
            for name in NAN_ABLE:
                assert flag(row[MISSING[name]]) is math.isnan(expected.get(name, num(row[name])))
            assert flag(row["executable"]) is runs[k], (k, h)
            assert stamp(row["stamp_utc"]) == post - pd.Timedelta(seconds=offsets_s[k]), (k, h)


# ---------------------------------------------------------------------------------------------
# Executable: the Win board out by the placer's cutoff, never at post - 1
# ---------------------------------------------------------------------------------------------

EXE_A = syn.series(  # a board every minute: the k = 2 board is stamped post - 2
    "jra:2023-05-06:TOK:07", "13:00", race_class="C1", surface="turf", runners=8,
    offsets=(12, 9, 7, 6, 5, 4, 3, 2, 1),
)  # fmt: skip
EXE_B = syn.series(  # boards to post - 3: k 6 and 5 read post - 8, k 2 and 1 post - 3
    "jra:2023-05-06:TOK:08", "13:35", race_class="C2", surface="dirt", runners=9,
    offsets=(12, 8, 4, 3),
)  # fmt: skip


def test_executable_is_the_win_board_out_by_the_placers_cutoff_and_never_post_minus_1(tn):
    """The placer's cutoff is post - placer_close_s - placer_margin_s (config/betting.yaml). At a
    lag putting a post - 2 board out exactly at the cutoff it is executable; a second later it is
    not; a post - 3 board is; k = 1 never is, even on a board out minutes before the cutoff; a row
    repeating block t<k+1>'s board (EXE_B at k 5 and 2) never is. A row's avail_utc is its Win
    board's: a newer Place board never delays Win, nor an older one advances it."""
    edge = 120.0 - CUTOFF_S  # the lag at which a post - 2 stamp is out exactly at the cutoff
    assert 0.0 < edge < 59.0, CUTOFF_S  # fixture: a post - 3 board is out before it at both lags
    on_time = TeamNaveLag(lag_s=edge, adverse_lag_s=edge + 20.0)
    late = TeamNaveLag(lag_s=edge + 1.0, adverse_lag_s=edge + 21.0)
    races = (EXE_A, EXE_B)
    offsets = syn.offsets_frame(races)
    expected = {  # (lag, race) -> the ks executable, by hand
        (on_time, EXE_A.race_id): {6, 5, 4, 3, 2},
        (late, EXE_A.race_id): {6, 5, 4, 3},
        (on_time, EXE_B.race_id): {6, 4, 3},
        (late, EXE_B.race_id): {6, 4, 3},
    }
    for lag in (on_time, late):
        frame = syn.frame_of(races, lag)
        for k in KS:
            rows, _ = tn.features(frame, k, offsets=offsets)
            by_race: dict[str, set[bool]] = {}
            for race_id, value in zip(rows["race_id"], rows["executable"], strict=True):
                by_race.setdefault(str(race_id), set()).add(flag(value))
            for race in races:
                want = k in expected[(lag, race.race_id)]
                assert by_race.get(race.race_id) == {want}, (lag.lag_s, race.race_id, k)
    # Place boards apart from Win (lag 45 s), each on a new Win board: EXE_B at k = 3 (Win post - 3,
    # out by the cutoff; a newer Place board out after it) and EXE_A at k = 2 (Win post - 2, out
    # after the cutoff; an older Place board out before it). Win decides; avail_utc is Win's.
    frame = syn.frame_of(races, LAG)
    post = {r.race_id: pd.Timestamp(r.post_utc) for r in races}
    lag = pd.Timedelta(seconds=LAG.lag_s)
    at = {EXE_B.race_id: 3, EXE_A.race_id: 2}
    for i, race_id in enumerate(frame["race_id"]):
        p = f"tn_late_t{at[race_id]}_"
        win = post[race_id] - pd.Timedelta(minutes=at[race_id])
        assert stamp(frame[p + "stamp_utc"].iloc[i]) == win  # fixture: a new Win board at k
        place = win + pd.Timedelta(minutes=1 if race_id == EXE_B.race_id else -1)
        frame.loc[frame.index[i], p + "place_stamp_utc"] = place
        frame.loc[frame.index[i], p + "place_avail_utc"] = place + lag
        frame.loc[frame.index[i], p + "avail_utc"] = max(win, place) + lag
    for race in races:
        k = at[race.race_id]
        rows, _ = tn.features(frame, k, offsets=offsets)
        mine = rows.loc[rows["race_id"].astype(str) == race.race_id]
        win_stamp = post[race.race_id] - pd.Timedelta(minutes=k)
        assert len(mine), race.race_id
        assert {flag(v) for v in mine["executable"]} == {race is EXE_B}, race.race_id
        assert {stamp(v) for v in mine["avail_utc"]} == {win_stamp + lag}, race.race_id


# ---------------------------------------------------------------------------------------------
# Executable is a new decision: the Win board at k newer than block t<k+1>'s (k = 6 always)
# ---------------------------------------------------------------------------------------------

NEW_LAG = TeamNaveLag(lag_s=90.0, adverse_lag_s=120.0)  # over a minute; post - 3 out at post - 90 s
SLOW_LAG = TeamNaveLag(lag_s=150.0, adverse_lag_s=180.0)  # over two minutes; post - 3 out too late
R_REPEAT = syn.series(  # boards 9, 4 and 1 min out: k = 6 repeats block t7's, k = 3 block t4's
    "jra:2023-05-13:TOK:05", "12:20", race_class="C1", surface="turf", runners=7,
    offsets=(9, 4, 1),
)  # fmt: skip
R_NEW = syn.series(  # a board every minute: every k reads its own board
    "jra:2023-05-13:TOK:06", "12:50", race_class="MAIDEN", surface="dirt", runners=10,
    offsets=(12, 9, 8, 7, 6, 5, 4, 3, 2, 1),
)  # fmt: skip
R_START = syn.series(  # boards from post - 4: no Win board on block t5; k = 3 repeats t4's board
    "jra:2023-05-13:TOK:07", "13:25", race_class="C2", surface="turf", runners=8,
    offsets=(4, 2, 1),
)  # fmt: skip
NEW_DECISIONS = (  # (lag, race_id -> the ks executable), by hand
    (NEW_LAG, {R_REPEAT.race_id: {6, 4}, R_NEW.race_id: {6, 5, 4, 3}, R_START.race_id: {4}}),
    (SLOW_LAG, {R_REPEAT.race_id: {6, 4}, R_NEW.race_id: {6, 5, 4}, R_START.race_id: {4}}),
)


def test_a_row_repeating_block_k_plus_1s_board_is_not_executable(tn):
    """A row is executable only as a new decision. R_REPEAT's k = 3 board is its k = 4 board (post
    - 4, out by the cutoff at both lags): not executable at 3 (nor at 5, nor at 2), still a row
    with its features. R_NEW's k = 3 board is newer (post - 3) and out by the cutoff at lag 90 s:
    executable; at lag 150 s it is out too late. R_REPEAT's k = 6 board is block t7's (post - 9):
    executable, k = 6 being the grid's first point. R_START has no Win board on block t5: its k = 4
    board qualifies. Post - 2 boards are out too late at both lags; post - 1 never."""
    races = (R_REPEAT, R_NEW, R_START)
    offsets = syn.offsets_frame(races)
    for lag, expected in NEW_DECISIONS:
        frame = syn.frame_of(races, lag)
        first = frame.groupby("race_id").first()
        post = pd.Timestamp(R_REPEAT.post_utc)
        t7, t6 = (stamp(first.loc[R_REPEAT.race_id, f"tn_late_t{j}_stamp_utc"]) for j in (7, 6))
        assert t7 == t6 == post - pd.Timedelta(minutes=9)  # fixture: k = 6 repeats block t7
        assert num(first.loc[R_START.race_id, "has_tn_late_t5"]) == 0  # fixture
        rows_at = {k: tn.features(frame, k, offsets=offsets)[0] for k in KS}
        for k in KS:
            want, _ = reference(frame, k, offsets)
            rows = rows_at[k]
            assert_rows(rows, want, k, f"new decisions, lag {lag.lag_s}")
            for race in races:
                mine = rows.loc[rows["race_id"].astype(str) == race.race_id]
                runs = k in expected[race.race_id]
                assert {w["executable"] for (r, _), w in want.items() if r == race.race_id} <= {
                    runs}, (lag.lag_s, race.race_id, k, "the reference")  # fmt: skip
                if race is R_START and k >= 5:
                    assert not len(mine), k  # fixture: no Win board at 6 and 5
                    continue
                assert len(mine), (lag.lag_s, race.race_id, k)
                assert {flag(v) for v in mine["executable"]} == {runs}, (
                    lag.lag_s, race.race_id, k)  # fmt: skip
        # the repeated row is still a row: the k = 4 board, out by the cutoff, its features
        for race in (R_REPEAT, R_START):
            cutoff = pd.Timestamp(race.post_utc) - pd.Timedelta(seconds=CUTOFF_S)
            three, four = (keyed(rows_at[k].loc[rows_at[k]["race_id"].astype(str) == race.race_id])
                           for k in (3, 4))  # fmt: skip
            assert sorted(three) == sorted(four) and three, race.race_id
            for key in three:
                assert stamp(three[key]["stamp_utc"]) == stamp(four[key]["stamp_utc"]), key
                assert stamp(three[key]["avail_utc"]) <= cutoff, key
                assert num(three[key]["ln_o"]) == num(four[key]["ln_o"]), key
                assert math.isfinite(num(three[key]["d6"])), key
                assert flag(four[key]["executable"]) and not flag(three[key]["executable"]), key


# ---------------------------------------------------------------------------------------------
# Drops: vendor gaps, jump races, races without a Win board or an offset at k, counted
# ---------------------------------------------------------------------------------------------


def test_vendor_gaps_jump_races_missing_boards_and_missing_offsets_are_dropped_and_counted(tn):
    """Every race carries board values (the gap races too, as a stale frame would): the races of
    the committed config's gaps (2024-02-10 final_only, 2024-07-27 NII 12 and 2024-11-03 partial)
    are dropped at every k under "vendor_gap" (their offsets present), the race beside NII 12
    kept; a jump race counts under "jump"; a race whose boards start at post - 4 counts under
    "no_win_board" at k 6 and 5 only, a race with label snapshots alone at every k; a race with a
    runner priced at k but absent from #1091's export counts under "no_offset" at those k only."""
    assert_gaps_restated((*DROP_RACES, *SPREAD, *HELD_RACES, HAND))
    frame = syn.frame_of(DROP_RACES)
    offsets = drop_offsets()
    for k in KS:
        want, dropped = reference(frame, k, offsets)
        assert dropped == {
            "holdout": 0,
            "vendor_gap": 3,
            "jump": 1,
            "no_win_board": 2 if k >= 5 else 1,
            "no_offset": 1 if k <= 3 else 0,
        }, (k, dropped)  # fixture
        rows, got = tn.features(frame, k, offsets=offsets)
        assert_rows(rows, want, k, "drops")
        assert_dropped(got, dropped, k, "drops")
        races = {str(r) for r in rows["race_id"]}
        assert G_BESIDE.race_id in races, k
        assert not races & {G_FINAL.race_id, G_RACE.race_id, G_DAY.race_id, JUMP.race_id}, k
        assert (LATE_START.race_id in races) is (k <= 4), k
        assert (NO_OFFSET.race_id in races) is (k >= 4), k


@pytest.mark.parametrize("days_after", [0, 1])
def test_an_offset_row_trained_through_its_race_day_is_refused(tn, days_after):
    """#1091's export row of a kept race whose train_end is on or after the race day is in-sample
    for it: `features` raises InvalidProvenance at every k that reads it."""
    frame = syn.frame_of(SPREAD)
    offsets = syn.offsets_frame(SPREAD)
    target = SPREAD[3].race_id
    inside = (offsets["race_id"].astype(str) == target).to_numpy()
    assert inside.sum() > 3  # fixture
    ends = list(offsets["train_end"])
    offsets["train_end"] = [
        day_of(target) + timedelta(days=days_after) if i else e
        for e, i in zip(ends, inside, strict=True)
    ]
    for k in (6, 2):
        assert target in {key[0] for key in reference(frame, k, offsets)[0]}  # fixture: kept
        with pytest.raises(InvalidProvenance):
            tn.features(frame, k, offsets=offsets)


# ---------------------------------------------------------------------------------------------
# D14: holdout days are never read
# ---------------------------------------------------------------------------------------------


def test_holdout_day_races_are_dropped_before_anything_else(tn, monkeypatch):
    """The held day's races (one of them a jump race; their final prices poisoned; their offset
    rows in-sample, which would be refused if read) give no row, count under "holdout" only, and
    change nothing of the other races' rows; the holdout rule is asked about the held day."""
    frame = syn.frame_of((*DROP_RACES, *HELD_RACES))
    without = syn.frame_of(DROP_RACES)
    offsets = drop_offsets(*HELD_RACES, in_sample=[r.race_id for r in HELD_RACES])
    asked = syn.stand_in(monkeypatch, {HELD}, tn)
    for k in KS:
        want, dropped = reference(frame, k, offsets, held=frozenset({HELD}))
        assert dropped["holdout"] == 2 and dropped["jump"] == 1, dropped  # fixture
        rows, got = tn.features(frame, k, offsets=offsets)
        assert_rows(rows, want, k, "held")
        assert_dropped(got, dropped, k, "held")
        assert not {day_of(r) for r in rows["race_id"]} & {HELD}, k
        alone, _ = tn.features(without, k, offsets=offsets)
        assert_rows(alone, want, k, "without the held day")
    assert HELD in set(asked), "the holdout rule was not asked about the held day"


# ---------------------------------------------------------------------------------------------
# The live function
# ---------------------------------------------------------------------------------------------

LIVE_LAG = TeamNaveLag(lag_s=100.0, adverse_lag_s=130.0)  # over a minute: two clocks apart


def live_at(tn, rows: pd.DataFrame, race: Race, k: int, lag: TeamNaveLag) -> pd.DataFrame:
    """`nowcast_tn_live` at the history's decision for k: post - k + lag_s."""
    decision = race.post_utc - timedelta(minutes=k) + timedelta(seconds=lag.lag_s)
    return tn.nowcast_tn_live(rows, decision, post_utc=race.post_utc, card=race.card, lag=lag)


def by_horse(rows: pd.DataFrame) -> dict[int, dict]:
    return {int(h): r for h, r in zip(rows["horse_no"], rows.to_dict("records"), strict=True)}


def test_live_rows_never_read_a_board_out_after_the_decision_or_a_label_snapshot(tn):
    """One race's teamnave_odds rows through `nowcast_tn_live` at the decision for every k, the lag
    over a minute: wild prices on every row stamped after post - k (some stamped before the
    decision, out after it), an extra snapshot stamped a minute after post - k (before the
    decision, out after it) and wild label snapshots change no value."""
    for race in (SPREAD[0], SPREAD[2], SPREAD[4], HAND):
        rows = syn.tn_frame(race)
        post = pd.Timestamp(race.post_utc)
        for k in KS:
            cut = post - pd.Timedelta(minutes=k)
            base = live_at(tn, rows, race, k, LIVE_LAG)
            assert len(base), (race.race_id, k)  # fixture: a board at every k
            wild = rows.copy()
            stamps = pd.to_datetime(wild["stamp_utc"], utc=True)
            late = (stamps > cut).to_numpy()
            label = stamps.isna().to_numpy()
            factor = np.where(wild["combination"].astype(int) % 2 == 1, 3.5, 0.3)
            for column in ("odds", "odds_hi"):
                values = wild[column].astype(float)
                wild[column] = np.where(late | label, values * factor, values)
            timed = rows.loc[rows["stamp_utc"].notna()]
            extra = timed.loc[timed["seq"] == timed["seq"].max()].copy()  # TAN and FUKU
            assert set(extra["kind"]) == {"TAN", "FUKU"}  # fixture
            extra["seq"] = 500
            after = pd.Series(cut + pd.Timedelta(minutes=1), index=extra.index)
            extra["stamp_utc"] = after.astype(rows["stamp_utc"].dtype)
            extra["odds"] = extra["odds"].astype(float) * 0.5
            wild = pd.concat([wild, extra], ignore_index=True)
            assert wild["stamp_utc"].dtype == rows["stamp_utc"].dtype  # fixture: same column
            got = live_at(tn, wild, race, k, LIVE_LAG)
            a, b = by_horse(base), by_horse(got)
            assert sorted(a) == sorted(b), (race.race_id, k)
            names = [n for n in (*NUMERIC, "k") if n in base.columns]
            for name in names:
                np.testing.assert_allclose(
                    [num(b[h][name]) for h in sorted(a)],
                    [num(a[h][name]) for h in sorted(a)],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{race.race_id} k {k}: {name}",
                )
            for name in ("stamp_utc", "avail_utc"):
                if name in base.columns:
                    assert [stamp(b[h][name]) for h in sorted(a)] == [
                        stamp(a[h][name]) for h in sorted(a)
                    ], (race.race_id, k, name)
            assert [flag(b[h]["executable"]) for h in sorted(a)] == [
                flag(a[h]["executable"]) for h in sorted(a)
            ], (race.race_id, k, "executable")


# ---------------------------------------------------------------------------------------------
# The world: real frame files built from a synthetic Team-Nave store by the rule-2 blocks
# ---------------------------------------------------------------------------------------------

CADENCES = (EVERY_MINUTE, TWO_MINUTES, IRREGULAR, GAPPY)
SLOTS = (("NAK", 10, "14:50"), ("NAK", 11, "15:25"), ("CHU", 11, "15:45"))
TRAIN_DAYS = (date(2020, 9, 26), date(2020, 9, 27), date(2020, 10, 3))
BUSY_DAY = date(2022, 10, 1)  # a fold-1 test day the stack likes nearly every runner on
HELD_DAY = date(2022, 10, 2)  # a fold-1 test day and a fold-2 training day; finals poisoned
GAP_DAY = date(2022, 10, 8)  # final_only in the committed config: tn_late leaves it empty
FOLD1_DAYS = (BUSY_DAY, HELD_DAY, GAP_DAY, date(2022, 10, 9))
FOLD2_DAYS = (date(2023, 1, 7), date(2023, 1, 8))
WORLD_DAYS = (*TRAIN_DAYS, *FOLD1_DAYS, *FOLD2_DAYS)
YEARS = (2020, 2022, 2023)
POISON = 20.0  # ln of the held day's final prices' factor (its dividends still fit an int64)
NO_OFFSET_RUNNER = ("jra:2022-10-09:NAK:10", 4)  # priced from post - 3.5, absent from #1091's
STACK_IN_SAMPLE = "jra:2023-01-07:NAK:10"  # the stack's rows trained through the race day
SPECIAL = {
    # a scratch from post - 9, a runner unpriced before post - 12, one without a final price,
    # a spine runner on no board
    "jra:2020-09-26:NAK:10": dict(
        runners=12, scratch={3: 9.0}, late={7: 12.0}, no_final=(2,), extra=(16,)
    ),
    "jra:2020-09-27:NAK:11": dict(surface="jump"),
    "jra:2022-10-01:NAK:10": dict(runners=14, scratch={5: 4.0}, no_final=(1,)),
    "jra:2022-10-01:NAK:11": dict(runners=16),
    "jra:2022-10-01:CHU:11": dict(runners=12),
    "jra:2022-10-09:NAK:10": dict(late={4: 3.5}),
    "jra:2022-10-09:CHU:11": dict(offsets=(4, 3, 2, 1)),  # no Win board at k 6 and 5
    "jra:2023-01-07:CHU:11": dict(surface="jump"),
    "jra:2023-01-08:NAK:10": dict(offsets=()),  # label snapshots only
}


def world_races() -> tuple[Race, ...]:
    out, i = [], 0
    for day in WORLD_DAYS:
        slots = SLOTS + ((("CHU", 12, "16:10"),) if day == HELD_DAY else ())
        for venue, no, post in slots:
            race_id = f"jra:{day.isoformat()}:{venue}:{no:02d}"
            kwargs = dict(
                race_class=CLASSES[i % len(CLASSES)],
                surface=("turf", "dirt")[i % 2],
                runners=6 + (i * 5) % 9,
                offsets=CADENCES[i % len(CADENCES)],
                scale=1.0 + 0.2 * (i % 3),
                poison=POISON if day == HELD_DAY else 0.0,
            )
            kwargs.update(SPECIAL.get(race_id, {}))
            out.append(syn.series(race_id, post, **kwargs))
            i += 1
    return tuple(out)


WORLD = world_races()
SCHEME = dataclasses.replace(load_country_scheme(COUNTRY), min_train=LATE_MIN_TRAIN)


def world_folds(days) -> list[Fold]:
    return walk_forward(sorted(days), scheme=SCHEME)


FOLDS = world_folds(d for d in WORLD_DAYS if d not in (HELD_DAY, GAP_DAY))


def window_of(day: date) -> Fold | None:
    return next((f for f in FOLDS if f.test_start <= day <= f.test_end), None)


@dataclass
class World:
    root: Path
    frame: pd.DataFrame  # every block of every year, the held day included
    offsets: pd.DataFrame  # #1091's "cross-pool" export
    stack: pd.DataFrame  # the stack's T-6 member export
    summary: Path
    cache: dict = dataclasses.field(default_factory=dict)

    def reference(self, k: int):
        """`reference` at k on the world's frame and "cross-pool" offsets, the held day held."""
        if k not in self.cache:
            self.cache[k] = reference(self.frame, k, self.offsets, held=frozenset({HELD_DAY}))
        return self.cache[k]


def summarise_in(mp: pytest.MonkeyPatch, summary: Path, module: ModuleType | None = None) -> None:
    mp.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    if module is not None:
        mp.setattr(module, "summary_dir", lambda country: summary, raising=False)


@pytest.fixture(scope="module")
def tn_module() -> ModuleType:
    """The module under test (imported first: nothing is built before it imports)."""
    return importlib.import_module(MODULE)


@pytest.fixture(scope="module")
def world(tn_module, tmp_path_factory) -> Iterator[World]:
    base = tmp_path_factory.mktemp("nowcast-tn-world")
    root = (base / "data").resolve()
    root.mkdir()
    # fixture checks: two folds of the late warm-up, whatever days the calendar keeps
    starts = [f.test_start for f in FOLDS]
    assert starts == [date(2022, 10, 1), date(2023, 1, 1)], FOLDS  # quarters
    assert all(f.train_end < f.test_start for f in FOLDS)
    assert FOLDS[0].train_end >= TRAIN_DAYS[-1] and FOLDS[1].train_end >= FOLD1_DAYS[-1]
    for days in (WORLD_DAYS, [d for d in WORLD_DAYS if d != HELD_DAY]):
        assert [f.train_end for f in world_folds(days)] == [f.train_end for f in FOLDS]
    assert_gaps_restated(WORLD)
    assert {r.day for r in WORLD if in_gap(r.day, r.venue, r.race_no)} == {GAP_DAY}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        summarise_in(mp, base / "summary")
        syn.stand_in(mp, (), tn_late)
        syn.write_world(root, WORLD)
        syn.build_world(YEARS)
        offsets = syn.write_offsets(root, WORLD, skip=[NO_OFFSET_RUNNER])[OFFSET_VARIANT]
        stack = syn.stack_frame(WORLD, busy={BUSY_DAY}, in_sample={STACK_IN_SAMPLE})
        syn.write_stack(root, stack)
        frame = syn.load_world(YEARS)
        yield World(root, frame, offsets, stack, base / "summary")


def test_live_function_equals_the_history_builder_on_the_same_series(world, tn):
    """Each world race's teamnave_odds rows, handed to `nowcast_tn_live` at the history's decision
    for k (post - k + lag_s) with its post time, card and the build's Team-Nave lag, give the rows
    `features` builds at k from the frame files the rule-2 blocks built on the same rows (the
    scratch, the unpriced runner, the runner on no board, label snapshots and every cadence
    included): the same runners and every feature column both give; a jump race gives no live
    row."""
    compared = 0
    built = {k: tn.features(world.frame, k, offsets=world.offsets)[0] for k in KS}
    for race in WORLD:
        if race.day == GAP_DAY:
            continue  # the history drops a vendor gap; live boards have none
        for k in KS:
            live = live_at(tn, syn.tn_frame(race), race, k, LAG)
            if race.surface == "jump":
                assert len(live) == 0, (race.race_id, k)
                continue
            rows = built[k]
            history = rows.loc[rows["race_id"].astype(str) == race.race_id]
            if not len(history) and race.race_id == NO_OFFSET_RUNNER[0]:
                continue  # the history drops a race without an offset; live needs none
            a, b = by_horse(history), by_horse(live)
            assert sorted(b) == sorted(a), (race.race_id, k)
            if not a:
                continue
            common = [
                c
                for c in history.columns
                if c in live.columns
                and c not in ("race_id", "horse_id", "horse_no", "race_date", "post_utc", "d6")
                and not c.startswith("y")  # outcomes: the history's only
                and pd.api.types.is_numeric_dtype(history[c])
                and not pd.api.types.is_bool_dtype(history[c])
            ]
            for name in sorted({*NUMERIC, *common}):
                np.testing.assert_allclose(
                    [num(b[h][name]) for h in sorted(a)],
                    [num(a[h][name]) for h in sorted(a)],
                    rtol=1e-9,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{race.race_id} k {k}: {name}",
                )
            for name in ("executable", *MISSING.values()):
                assert [flag(b[h][name]) for h in sorted(a)] == [
                    flag(a[h][name]) for h in sorted(a)
                ], (race.race_id, k, name)
            for name in ("stamp_utc", "avail_utc"):
                assert [stamp(b[h][name]) for h in sorted(a)] == [
                    stamp(a[h][name]) for h in sorted(a)
                ], (race.race_id, k, name)
            for name in ("class_group", "surface", "field_band"):
                assert [text(b[h][name]) for h in sorted(a)] == [
                    text(a[h][name]) for h in sorted(a)
                ], (race.race_id, k, name)
            compared += len(a)
    assert compared > 900  # fixture: most runners at every k


# ---------------------------------------------------------------------------------------------
# The run: refused until frozen, then records, the export, the report and the policy
# ---------------------------------------------------------------------------------------------

PARQUET_READS = (
    (pq, "read_table"),
    (pq, "ParquetFile"),
    (pq, "ParquetDataset"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (ds, "dataset"),
    (pd, "read_parquet"),
)
OPENS = ((builtins, "open"), (io, "open"), (os, "open"), (pathlib.Path, "open"))
GUARDED = (  # the frame and stores, #1091's export, the stack's export
    f"{os.sep}processed{os.sep}",
    f"{os.sep}nowcast_t6_v2{os.sep}",
    f"{os.sep}members{os.sep}",
)


@contextmanager
def watching_reads() -> Iterator[list[str]]:
    """Every path handed to a parquet read or an open while the block runs."""
    opened: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        for owner, attr in (*PARQUET_READS, *OPENS):
            real = getattr(owner, attr)

            def spy(*args, _real=real, **kwargs):
                target = args[0] if args else kwargs.get("source", kwargs.get("file", ""))
                opened.append(str(target))
                return _real(*args, **kwargs)

            mp.setattr(owner, attr, spy)
        yield opened


def guarded_reads(opened: Sequence[str]) -> list[str]:
    """The frame, store, offset and stack files among `opened`."""
    return [p for p in opened if any(part in p for part in GUARDED)]


def cli(*args: str) -> Result:
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "nowcast-tn", *args])


def exports_dir(root: Path) -> Path:
    return root / "features" / COUNTRY / "nowcast_tn"


def export_file(root: Path, variant: str) -> Path:
    return exports_dir(root) / f"{variant}.parquet"


def exports_under(root: Path) -> list[Path]:
    folder = exports_dir(root)
    return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


def reports_under(root: Path) -> dict[Path, str]:
    folder = root / "reports"
    if not folder.is_dir():
        return {}
    return {p: p.read_text(encoding="utf-8") for p in sorted(folder.rglob("*.md"))}


def copy_inputs(source: Path, target: Path) -> None:
    """The stores, the frame files, #1091's and the stack's exports and Team-Nave's lag file of
    `source`, nothing else."""
    shutil.copytree(source / "processed", target / "processed")
    for name in ("nowcast_t6_v2", "members"):
        shutil.copytree(source / "features" / COUNTRY / name, target / "features" / COUNTRY / name)
    (target / "reports").mkdir(parents=True)
    shutil.copy2(source / "reports" / "teamnave-board-lag.json", target / "reports")


@dataclass
class Ran:
    module: ModuleType
    root: Path
    asked: list[date]
    refused: Result
    refused_reads: list[str]
    refused_records: list
    refused_files: list[Path]
    freeze: Result
    freeze_reads: list[str]
    spec: dict | None
    run: Result
    records: list
    reports: dict[Path, str]


@pytest.fixture(scope="module")
def ran(world, tn_module) -> Iterator[Ran]:
    """`run` before the freeze, `freeze`, then `run`, the held day a holdout day throughout."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(world.root))
        module = tn_module
        summarise_in(mp, world.summary, module)
        asked = syn.stand_in(mp, {HELD_DAY}, module)
        with watching_reads() as refused_reads:
            refused = cli("run")
        refused_records = default_registry(COUNTRY).records(FAMILY_ID)
        refused_files = exports_under(world.root)
        with watching_reads() as freeze_reads:
            frozen = cli("freeze")
        spec = default_registry(COUNTRY).frozen_spec(FAMILY_ID)
        result = cli("run")
        yield Ran(
            module=module,
            root=world.root,
            asked=asked,
            refused=refused,
            refused_reads=refused_reads,
            refused_records=refused_records,
            refused_files=refused_files,
            freeze=frozen,
            freeze_reads=freeze_reads,
            spec=spec,
            run=result,
            records=default_registry(COUNTRY).records(FAMILY_ID),
            reports=reports_under(world.root),
        )


@pytest.mark.parametrize("case", ["not-frozen", "frozen-with-another-spec"])
def test_run_refuses_until_the_family_is_frozen_with_its_spec(case, request, tmp_path):
    """`run` exits non-zero before it opens any file under processed/ (frame, stores), #1091's
    export or the stack's export, records nothing and exports nothing, while the family is not
    frozen or is frozen with another spec. Not frozen, `freeze` then freezes it without reading
    one, and the same data runs."""
    if case == "not-frozen":
        ran = request.getfixturevalue("ran")
        assert ran.module.FAMILY_ID == FAMILY_ID
        refused, reads = ran.refused, ran.refused_reads
        records, files = ran.refused_records, ran.refused_files
        assert ran.freeze.exit_code == 0, ran.freeze.output
        assert not guarded_reads(ran.freeze_reads), guarded_reads(ran.freeze_reads)
        assert ran.spec is not None
        assert ran.run.exit_code == 0, ran.run.output
    else:
        world = request.getfixturevalue("world")
        module = request.getfixturevalue("tn_module")
        root = (tmp_path / "data").resolve()
        copy_inputs(world.root, root)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root))
            summarise_in(mp, tmp_path / "summary", module)
            syn.stand_in(mp, {HELD_DAY}, module)
            assert module.FAMILY_ID == FAMILY_ID
            default_registry(COUNTRY).freeze_family(FAMILY_ID, {"family_id": FAMILY_ID, "not": 1})
            with watching_reads() as reads:
                refused = cli("run")
            records = default_registry(COUNTRY).records(FAMILY_ID)
            files = exports_under(root)
    assert cli("run", "--help").exit_code == 0  # a refusal, not a missing command
    assert refused.exit_code != 0, refused.output
    assert not guarded_reads(reads), guarded_reads(reads)
    assert records == []
    assert files == []


def leaves(value, path: tuple[str, ...] = ()) -> Iterator[tuple[str, object]]:
    """Every (key path, leaf) of nested params, the path lower-case and "/"-joined."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from leaves(item, (*path, str(key)))
    elif isinstance(value, list | tuple):
        for item in value:
            yield from leaves(item, path)
    else:
        yield "/".join(path).lower(), value


def counts_in(params: Mapping) -> list[tuple[str, int]]:
    """Every (innermost key, whole number) of nested params."""
    return [
        (key.rsplit("/", 1)[-1], value)
        for key, value in leaves(params)
        if isinstance(value, int) and not isinstance(value, bool)
    ]


def mine(records, variant: str, k: int) -> list:
    return [r for r in records if r.params.get("variant") == variant and r.params.get("k") == k]


def test_every_variant_x_k_is_a_record_scored_against_both_comparators(ran, world):
    """The spec, frozen first, holds the late warm-up (config/folds.yaml), #1091's "cross-pool"
    offset, the policy margin and the flat stake. Every variant (the two comparators, ridge, a
    gradient-boosting fit of #1050's grid and the selector) has a scored record at every k from 6
    to 1: RMSE, KL, the winner's log loss and the favourite-direction hit, the fitted ones paired
    against the random walk and t6v2; licensed (teamnave); each variant x k's params carry that
    k's drop counts by reason (4 holdout races, 3 vendor-gap races, 2 jump races, the races
    without a Win board or an offset at k) and, for k 5..2, the rows out by the placer's cutoff
    that repeat block t<k+1>'s board, under a key naming "repeat"."""
    assert ran.run.exit_code == 0, ran.run.output
    t = ran.module
    assert tuple(t.KS) == KS
    variants = list(t.VARIANTS)
    assert len(variants) == len(set(variants))
    assert {RW, T6V2, RIDGE, SELECT} <= set(variants), variants
    hgb = [v for v in variants if v.startswith("hgb")]
    assert hgb and set(hgb) <= set(nowcast_t6.HGB_GRID), hgb
    spec = list(leaves(ran.spec))
    assert any("min_train" in key and value == LATE_MIN_TRAIN for key, value in spec), spec
    assert any(value == OFFSET_VARIANT for _, value in spec), "the offset variant is not frozen"
    assert any("margin" in key and value == pytest.approx(MARGIN) for key, value in spec
               if isinstance(value, float | int) and not isinstance(value, bool))  # fmt: skip
    assert any("stake" in key and value == FLAT_STAKE for key, value in spec)
    assert ran.records and all("teamnave" in r.sources for r in ran.records)
    repeats = {
        k: sum(w["out"] and not w["new"] for w in world.reference(k)[0].values())
        for k in (5, 4, 3, 2)
    }
    assert all(n > 0 for n in repeats.values()) and len(set(repeats.values())) > 1, repeats
    for k in KS:
        _, dropped = world.reference(k)
        assert dropped["holdout"] == 4 and dropped["vendor_gap"] == 3 and dropped["jump"] == 2
        for variant in variants:
            records = mine(ran.records, variant, k)
            assert records, (variant, k)
            assert all(r.status in ("scored", "failed") for r in records), (variant, k)
            scored = [r for r in records if r.status == "scored"]
            assert scored, (variant, k, [r.notes for r in records])
            names = {m.metric.lower() for r in scored for m in r.metrics}
            words = ["rmse", "kl", "fav"] + (["rw", "t6v2"] if variant not in COMPARATORS else [])
            for word in words:
                assert any(word in n for n in names), (variant, k, word, sorted(names))
            assert any("loss" in n or "nll" in n for n in names), (variant, k, sorted(names))
            counts = [x for r in records for x in counts_in(r.params)]
            for reason in DROPS:
                assert any(reason in key and n == dropped[reason] for key, n in counts), (
                    variant, k, reason, dropped[reason], counts)  # fmt: skip
            if k in repeats:
                assert any("repeat" in key and n == repeats[k] for key, n in counts), (
                    variant, k, "repeat", repeats[k], counts)  # fmt: skip


def export_frame(root: Path, variant: str) -> pd.DataFrame:
    frame = pd.read_parquet(export_file(root, variant))
    frame.index = [
        (str(r), str(h), int(k))
        for r, h, k in zip(frame["race_id"], frame["horse_id"], frame["k"], strict=True)
    ]
    return frame


def test_the_pooled_out_of_fold_export_per_variant(ran, world):
    """Per variant, `features/japan/nowcast_tn/<variant>.parquet` holds every row `features` keeps
    at every k on the folds' test days once (race x horse x k, executable or not), with its
    board's stamp, stamp offset, age and executable flag, its fold's train_end (before its race
    day, one fold label per fold), y_hat, ln_o_proj_tn = ln O_k + y_hat and ln_q_proj_tn, 1/O_hat
    normalised within race x k. The random walk's y_hat is 0 and t6v2's is d6 on #1091's
    "cross-pool" export."""
    assert ran.run.exit_code == 0, ran.run.output
    assert (exports_dir(world.root) / "manifest.json").is_file()
    want: dict[tuple[str, str, int], dict] = {}
    for k in KS:
        for (race_id, _), row in world.reference(k)[0].items():
            if window_of(day_of(race_id)):
                want[(race_id, row["horse_id"], k)] = row
    assert len(want) > 500  # fixture
    assert {w["executable"] for w in want.values()} == {True, False}  # fixture
    for variant in ran.module.VARIANTS:
        frame = export_frame(world.root, variant)
        missing = set(EXPORT_COLUMNS) - set(frame.columns)
        assert not missing, (variant, missing)
        assert frame.index.is_unique, variant
        assert set(frame.index) == set(want), (variant, sorted(set(frame.index) ^ set(want))[:4])
        order = sorted(want)
        rows = frame.sort_index().loc[order]
        for name in ("stamp_offset_s", "age_s"):
            np.testing.assert_allclose(
                rows[name].to_numpy(dtype=float),
                [want[key][name] for key in order],
                err_msg=f"{variant}: {name}",
            )
        assert [stamp(v) for v in rows["stamp_utc"]] == [want[key]["stamp_utc"] for key in order]
        assert [flag(v) for v in rows["executable"]] == [want[key]["executable"] for key in order]
        assert [int(h) for h in rows["horse_no"]] == [int(str(key[1])[-2:]) for key in order], (
            variant
        )  # the world's horse_id ends in the horse number
        y_hat = rows["y_hat"].to_numpy(dtype=float)
        ln_o = np.array([math.log(want[key]["o_k"]) for key in order])
        np.testing.assert_allclose(rows["ln_o_proj_tn"].to_numpy(dtype=float), ln_o + y_hat,
                                   rtol=1e-9, atol=1e-12, err_msg=variant)  # fmt: skip
        if variant == RW:
            np.testing.assert_allclose(y_hat, 0.0, atol=1e-12)
        if variant == T6V2:
            np.testing.assert_allclose(y_hat, [want[key]["d6"] for key in order], rtol=1e-9,
                                       atol=1e-12)  # fmt: skip
        groups: dict[tuple[str, int], list[tuple[float, float]]] = {}
        labels: dict[date, set[str]] = {}
        for key, end, label, q, o in zip(order, rows["train_end"], rows["fold"],
                                         rows["ln_q_proj_tn"], rows["ln_o_proj_tn"],
                                         strict=True):  # fmt: skip
            day = day_of(key[0])
            fold = window_of(day)
            assert pd.Timestamp(end).date() == fold.train_end < day, (variant, key, end)
            labels.setdefault(fold.train_end, set()).add(str(label))
            groups.setdefault((key[0], key[2]), []).append((float(q), float(o)))
        assert all(len(v) == 1 for v in labels.values()), (variant, labels)
        assert len({next(iter(v)) for v in labels.values()}) == len(FOLDS), variant
        for group, values in groups.items():
            q = np.array([v[0] for v in values])
            o = np.array([v[1] for v in values])
            assert float(np.exp(q).sum()) == pytest.approx(1.0, abs=1e-9), (variant, group)
            np.testing.assert_allclose(q, -o - np.log(np.exp(-o).sum()), rtol=1e-9, atol=1e-9)


def remaining_shares(world: World) -> tuple[dict[int, float], dict[int, float]]:
    """The remaining-move share by whole minute of post - stamp, and by nominal k, from the
    loaded frame: the rows `features` keeps with a final and a T-6 Team-Nave Win price."""
    sums: dict[tuple[str, int], list[float]] = {}
    for k in KS:
        for w in world.reference(k)[0].values():
            if not (w["final"] > 0 and w["o_6"] > 0):
                continue
            a = (math.log(w["final"]) - math.log(w["o_k"])) ** 2
            b = (math.log(w["final"]) - math.log(w["o_6"])) ** 2
            for key in (("m", int(round(w["stamp_offset_s"])) // 60), ("k", k)):
                pair = sums.setdefault(key, [0.0, 0.0])
                pair[0] += a
                pair[1] += b
    by = {"m": {}, "k": {}}
    for (kind, value), (a, b) in sums.items():
        if b > 0:
            by[kind][value] = a / b
    return by["m"], by["k"]


def names_minute(line: str, m: int) -> bool:
    pattern = (
        rf"(?:\bT-{m}\b|\|\s*{m}\s*\||\b{m}\s*min\b|post\s*[-−]\s*{m}\b|\bm\s*=\s*{m}\b"
        rf"|\b{m}\s*minutes?\b)"
    )
    return re.search(pattern, line) is not None


def test_remaining_move_share_by_actual_stamp_offset_is_in_the_private_report(ran, world):
    """The private report, under the data dir's reports/ and outside the repository, names the
    family and holds a line per whole minute m of post - stamp with the remaining-move share at m
    (four decimals): sum (ln O_final - ln O_k)^2 / sum (ln O_final - ln O_T6)^2 over the rows kept
    on every development day with a final and a T-6 Team-Nave price, grouped by the board's actual
    stamp offset, not by nominal k."""
    assert ran.run.exit_code == 0, ran.run.output
    shares, by_k = remaining_shares(world)
    printed = {m: f"{v:.4f}" for m, v in shares.items()}
    # fixture: a board stamped by post - 6 is the T-6 board itself (share 1), the later minutes
    # each their own share
    later = [printed[m] for m in range(1, 6)]
    assert len(set(later)) == 5 and all(printed[m] == "1.0000" for m in printed if m >= 6), printed
    assert any(m in by_k and f"{by_k[m]:.4f}" != value for m, value in printed.items())  # fixture
    found_reports = {p: t for p, t in ran.reports.items() if FAMILY_ID in t}
    assert found_reports, sorted(ran.reports)
    repo = env.repo_root().resolve()
    for path in found_reports:
        assert path.resolve().is_relative_to(world.root), path
        assert not path.resolve().is_relative_to(repo), path
    lines = [line for t in found_reports.values() for line in t.splitlines()]
    for m, value in printed.items():
        found = [line for line in lines if value in line and names_minute(line, m)]
        assert found, (m, value, "no report line names the minute with its remaining-move share")


# ---------------------------------------------------------------------------------------------
# The fold fit: its training days' executable rows only
# ---------------------------------------------------------------------------------------------


@dataclass
class Rerun:
    root: Path
    records: list


FOLD_SHIFT = {h: math.exp(0.6 if h % 2 else -0.4) for h in range(1, 20)}
LATE_SHIFT = {h: math.exp(0.5 if h % 2 else -0.3) for h in range(1, 20)}
ADDED_SHIFT = {h: math.exp(0.4 if h % 3 else -0.5) for h in range(1, 20)}


def repeats_t3_at_2(race: Race) -> bool:
    """The race's k = 2 board is its k = 3 board (no board stamped post - 2), a priced one."""
    two = syn.latest(race, race.post_utc - timedelta(minutes=2))
    three = syn.latest(race, race.post_utc - timedelta(minutes=3))
    return two is not None and three is not None and two[0] == three[0]


ADDED_RACES = tuple(  # fold 1's training races whose k = 2 rows repeat block t3's board
    r.race_id for r in WORLD if r.day in TRAIN_DAYS and r.surface != "jump" and repeats_t3_at_2(r)
)


@pytest.fixture(scope="module")
def perturbed(ran, world, tmp_path_factory) -> Iterator[Rerun]:
    """The main run's data dir copied with every outcome after fold 1's train_end changed (final
    prices, and so the winners), a new board stamped post - 2 on each of fold 1's training races
    whose k = 2 rows repeated block t3's board (out by the cutoff: so a k = 2 row of a training
    day goes from a repeat of block t3's board to a board out after the cutoff, non-executable
    both ways), and every Win and Place price on the boards stamped after post - 3 (post - 2 and
    post - 1) changed on every day; the stores rewritten, the spine, y_price, y_result, tn_late_t2
    and tn_late_t1 rebuilt, and the run again."""
    base = tmp_path_factory.mktemp("nowcast-tn-perturbed")
    root = (base / "data").resolve()
    shutil.copytree(world.root, root)
    end = FOLDS[0].train_end
    races = [
        syn.with_final(r, FOLD_SHIFT) if r.day > end and r.day != HELD_DAY else r for r in WORLD
    ]
    races = [syn.with_board_at(r, 2.0, ADDED_SHIFT) if r.race_id in ADDED_RACES else r
             for r in races]  # fmt: skip
    races = [syn.with_late_prices(r, 2.5, LATE_SHIFT) for r in races]
    assert sum(r.day > end for r in races) > 10  # fixture
    assert ADDED_RACES and not any(repeats_t3_at_2(r) for r in races if r.race_id in ADDED_RACES)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        summarise_in(mp, base / "summary", ran.module)
        syn.stand_in(mp, (), tn_late)
        syn.write_jravan(root, races)
        syn.write_teamnave(root, races)
        syn.build_world(YEARS, ("spine", "y_price", "y_result", "tn_late_t2", "tn_late_t1"))
        syn.stand_in(mp, {HELD_DAY}, ran.module)
        result = cli("run")
        assert result.exit_code == 0, result.output
        yield Rerun(root, default_registry(COUNTRY).records(FAMILY_ID))


def fold_rows(root: Path, variant: str, fold: Fold) -> pd.DataFrame:
    frame = export_frame(root, variant)
    inside = [fold.test_start <= day_of(key[0]) <= fold.test_end for key in frame.index]
    return frame.loc[np.array(inside, dtype=bool)].sort_index()


def test_the_pooled_fit_trains_only_on_its_training_days_executable_rows(ran, perturbed, world):
    """With every final price after fold 1's train_end changed, every board after post - 3
    changed on every day, and fold 1's training rows at k = 2 that repeated block t3's board (out
    by the cutoff, not executable) turned into rows on a new board out after the cutoff, fold 1's
    predictions on every row whose board is stamped by post - 3 (k != 1: the executable rows and
    the repeats of an older board) are the same for every variant at every k: its fits, early
    stopping and selection read no outcome after its train_end, no row whose board is out after
    the cutoff and no row repeating block t<k+1>'s board. Fold 2, which trains on those days,
    moves at every k from 6 to 2."""
    assert ran.run.exit_code == 0, ran.run.output
    for k in KS:  # fixture: at lag 45 s, an executable row's board is stamped by post - 3
        for w in world.reference(k)[0].values():
            assert w["out"] is (w["stamp_offset_s"] >= 180.0), (k, w)
            assert not w["executable"] or (k != 1 and w["stamp_offset_s"] >= 180.0), (k, w)
    repeated = [key for key, w in world.reference(2)[0].items()
                if day_of(key[0]) in TRAIN_DAYS and w["out"] and not w["new"]]  # fmt: skip
    assert len(repeated) > 5 and {key[0] for key in repeated} == set(ADDED_RACES), repeated
    fitted = [v for v in ran.module.VARIANTS if v not in COMPARATORS]
    moved = dict.fromkeys(EXEC_KS, 0.0)
    for variant in ran.module.VARIANTS:
        a, b = fold_rows(world.root, variant, FOLDS[0]), fold_rows(perturbed.root, variant,
                                                                   FOLDS[0])  # fmt: skip
        assert len(a) and list(a.index) == list(b.index), variant
        same = (a["stamp_offset_s"].to_numpy(dtype=float) >= 180.0) & (a["k"].to_numpy() != 1)
        assert same.sum() > 100  # fixture
        np.testing.assert_array_equal(  # fixture: those rows' boards are untouched
            b["stamp_offset_s"].to_numpy(dtype=float)[same],
            a["stamp_offset_s"].to_numpy(dtype=float)[same],
        )
        for column in ("y_hat", "ln_q_proj_tn", "ln_o_proj_tn"):
            np.testing.assert_allclose(
                b[column].to_numpy(dtype=float)[same],
                a[column].to_numpy(dtype=float)[same],
                rtol=1e-9,
                atol=1e-10,
                err_msg=f"{variant}: fold 1 read an outcome after its train_end or a "
                "non-executable row (out after the cutoff, or a repeat of block t<k+1>'s board)",
            )
        if variant not in fitted:
            continue
        a2, b2 = fold_rows(world.root, variant, FOLDS[1]), fold_rows(perturbed.root, variant,
                                                                     FOLDS[1])  # fmt: skip
        assert list(a2.index) == list(b2.index), variant
        for k in EXEC_KS:
            at = (a2["k"].to_numpy() == k) & (a2["stamp_offset_s"].to_numpy(dtype=float) >= 180)
            diff = np.abs(b2["y_hat"].to_numpy(dtype=float) - a2["y_hat"].to_numpy(dtype=float))
            moved[k] = max(moved[k], float(diff[at].max()) if at.any() else 0.0)
    for k, value in moved.items():
        assert value > 1e-6, f"k {k}: the training outcomes do not reach fold 2's fits"


def test_holdout_days_are_never_read(ran, world):
    """D14: the held day's frame rows (its final prices poisoned by e^20) are in the frame files,
    yet the holdout rule is asked about it and none of it reaches an export, a fit (every
    prediction stays within the honest range), a record or the report."""
    assert ran.run.exit_code == 0, ran.run.output
    assert HELD_DAY in set(ran.asked), "the holdout rule was not asked about the held day"
    assert HELD_DAY in {day_of(r) for r in world.frame["race_id"]}  # fixture: it is in the files
    held_text = HELD_DAY.isoformat()
    for variant in ran.module.VARIANTS:
        frame = pd.read_parquet(export_file(world.root, variant))
        assert not [r for r in frame["race_id"] if day_of(r) == HELD_DAY], variant
        y_hat = frame["y_hat"].to_numpy(dtype=float)
        assert np.all(np.abs(y_hat) < 5.0), (variant, float(np.abs(y_hat).max()))
    for record in ran.records:
        assert held_text not in json.dumps(record.params, default=str), record.variant
    for path, body in ran.reports.items():
        assert held_text not in body, path


@pytest.fixture(scope="module")
def starved(world, tn_module, tmp_path_factory) -> Iterator[Rerun]:
    """A copy of the inputs where every day is held but one training day and two fold-1 test
    days: fold 1 trains on a single race day, so no gradient-boosting variant can early-stop."""
    base = tmp_path_factory.mktemp("nowcast-tn-starved")
    root = (base / "data").resolve()
    copy_inputs(world.root, root)
    keep = {TRAIN_DAYS[0], BUSY_DAY, date(2022, 10, 9)}
    folds = world_folds(keep)
    assert [f.train_end for f in folds] == [FOLDS[0].train_end]  # fixture: one fold, one day
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        summarise_in(mp, base / "summary", tn_module)
        syn.stand_in(mp, set(WORLD_DAYS) - keep, tn_module)
        assert cli("freeze").exit_code == 0
        cli("run")
        yield Rerun(root, default_registry(COUNTRY).records(FAMILY_ID))


def test_a_variant_x_k_that_cannot_be_fitted_is_a_failed_record(ran, starved):
    """With one training race day, every gradient-boosting variant fails at every k: each is a
    failed record, never missing, and exports no row; every variant x k still has its record."""
    t = ran.module
    hgb = [v for v in t.VARIANTS if v.startswith("hgb")]
    assert hgb
    for k in KS:
        for variant in t.VARIANTS:
            records = mine(starved.records, variant, k)
            assert records, (variant, k)
            assert all(r.status in ("scored", "failed") for r in records), (variant, k)
            if variant in hgb:
                assert all(r.status == "failed" for r in records), (variant, k)
    for variant in hgb:
        path = export_file(starved.root, variant)
        if path.is_file():
            assert len(pd.read_parquet(path)) == 0, variant


# ---------------------------------------------------------------------------------------------
# The policy: the forecast swapped into p x O_hat >= 1 + margin, against t6v2
# ---------------------------------------------------------------------------------------------


def policy_rows(world: World, k: int, *, rule: str = "executable", in_sample_too=False):
    """(race_id, horse_no) -> the reference row with the stack's p and the paid dividend, for the
    rows on the folds' test days at k that `rule` keeps ("executable", the default; "out": k != 1
    and the Win board out by the cutoff, a repeat of block t<k+1>'s board included; "any"), p only
    where the stack's member_train_end is before the race day (unless `in_sample_too`)."""
    stack = {
        (str(r), int(h)): (float(p), pd.Timestamp(e).date())
        for r, h, p, e in zip(world.stack["race_id"], world.stack["horse_no"], world.stack["p"],
                              world.stack["member_train_end"], strict=True)
    }  # fmt: skip
    dividend = {
        (str(r), int(h)): num(d)
        for r, h, d in zip(world.frame["race_id"], world.frame["horse_no"],
                           world.frame["y_win_dividend"], strict=True)
    }  # fmt: skip
    out = {}
    for key, row in world.reference(k)[0].items():
        day = day_of(key[0])
        kept = {"executable": row["executable"], "out": k != 1 and row["out"], "any": True}[rule]
        if window_of(day) is None or not kept:
            continue
        held = stack.get(key)
        if held is None or (held[1] >= day and not in_sample_too):
            continue
        paid = dividend.get(key, math.nan)
        out[key] = {**row, "p": held[0], "div": paid if math.isfinite(paid) else 0.0}
    return out


def bets_of(rows: Mapping, variant: str) -> list[tuple[tuple[str, int], float]]:
    """The comparator's bets (key, dividend per 100 yen): p x O_hat >= 1 + margin."""
    out = []
    for key, r in sorted(rows.items()):
        y_hat = 0.0 if variant == RW else r["d6"]
        if r["p"] * r["o_k"] * math.exp(y_hat) >= 1.0 + MARGIN:
            out.append((key, r["div"]))
    return out


def settled(bets: Sequence[tuple[tuple[str, int], float]]) -> dict[str, float]:
    paid = sorted((d for _, d in bets), reverse=True)
    n, total = len(paid), float(sum(paid))
    return {
        "n": n,
        "ret": total / n if n else math.nan,
        "top1": (total - sum(paid[:1])) / (n - 1) if n > 1 else math.nan,
        "top5": (total - sum(paid[:5])) / (n - 5) if n > 5 else math.nan,
    }


def figures(record) -> list[tuple[str, float | None]]:
    """Every numeric (or None) figure of a record outside its nulls: params by key path, metrics
    by name."""
    out = [
        (key, None if value is None else float(value))
        for key, value in leaves(record.params)
        if not key.startswith("nulls")
        and (value is None or (isinstance(value, int | float) and not isinstance(value, bool)))
    ]
    return out + [(m.metric.lower(), m.value) for m in record.metrics]


def metric(record, name: str):
    found = [m for m in record.metrics if m.metric == name]
    assert len(found) == 1, (record.variant, name, [m.metric for m in record.metrics])
    return found[0]


def placed(record) -> int:
    """The bets a policy record says it placed: its n_bets metric, else its params' n_bets, else
    none (a failed record naming the reason)."""
    found = [m.value for m in record.metrics if m.metric == "n_bets"]
    if found:
        return int(found[0])
    return int(record.params.get("n_bets") or 0)


def has_figure(record, word: str, value: float) -> bool:
    return any(
        word in key and v is not None and v == pytest.approx(value, rel=1e-9, abs=1e-9)
        for key, v in figures(record)
    )


def test_the_policy_scores_each_forecast_swapped_in_against_t6v2(ran, world):
    """Per variant x executable k, one record carrying the policy's figures: Win bets where the
    stack's out-of-fold p x the projected dividend exp(ln_o_proj_tn) clears 1 + 0.05, on the
    executable out-of-fold rows only (a row out after the cutoff, a row repeating block t<k+1>'s
    board or an in-sample stack row never bets), at the flat stake with no race-day cap (a test
    day here bets past ¥30,000 at ¥1,000), settled at the final Win dividend: n_bets and the
    return per ¥100 with its interval, the return without the top 1 and the top 5 payouts, the
    paired difference against t6v2 and both nulls (#1148). At lag 45 s no k = 2 row is executable
    (a board out by the cutoff is stamped by post - 3, block t3's): k = 2 still has its record,
    with no bet. The comparators' figures are worked out here."""
    assert ran.run.exit_code == 0, ran.run.output
    want, eligible = {}, {}
    for k in EXEC_KS:
        rows = policy_rows(world, k)
        eligible[k] = len(rows)
        want[k] = {v: settled(bets_of(rows, v)) for v in COMPARATORS}
    # fixtures: the cases that would change the figures
    assert not any(w["executable"] for w in world.reference(2)[0].values())
    assert eligible[2] == 0 and all(want[k][v]["n"] > 0 for k in (6, 5, 4, 3) for v in COMPARATORS)
    rows6 = policy_rows(world, 6)
    busy = [key for key, _ in bets_of(rows6, RW) if day_of(key[0]) == BUSY_DAY]
    assert len(busy) * FLAT_STAKE > OWNER_DAY_CAP, len(busy)
    wide = policy_rows(world, 2, rule="any")
    assert len(bets_of(wide, RW)) > want[2][RW]["n"], "no non-executable row would bet at k 2"
    repeat_bets = {k: len(bets_of(policy_rows(world, k, rule="out"), RW)) - want[k][RW]["n"]
                   for k in (5, 4, 3, 2)}  # fmt: skip
    assert all(n > 0 for n in repeat_bets.values()), ("a repeated board would not bet", repeat_bets)
    leaked = [key for k in EXEC_KS
              for key, _ in bets_of(policy_rows(world, k, in_sample_too=True), RW)
              if key[0] == STACK_IN_SAMPLE]  # fmt: skip
    assert leaked, "the in-sample stack rows would not bet"
    assert any(w[RW]["n"] > 5 for w in want.values())
    for variant in ran.module.VARIANTS:
        for k in EXEC_KS:
            found = [r for r in mine(ran.records, variant, k) if "nulls" in r.params]
            assert len(found) == 1, (variant, k, len(found))
            record = found[0]
            if not eligible[k]:  # no executable row at k: the record, with no bet
                assert placed(record) == 0, (variant, k, placed(record))
                continue
            assert record.status == "scored", (variant, k, record.notes)
            n = int(metric(record, "n_bets").value)
            held = record.params["nulls"]
            assert {"placebo_full", "odds_matched"} <= set(held), (variant, k, sorted(held))
            for name in ("placebo_full", "odds_matched"):
                entry = held[name]
                if variant not in COMPARATORS and entry.get("error"):
                    continue
                assert not entry.get("error"), (variant, k, name, entry.get("error"))
                seeds = list(entry["seeds"])
                assert len(seeds) >= nulls.MIN_SEEDS and len(set(seeds)) == len(seeds)
                assert len(entry["return_per_100"]) == len(seeds) == len(entry["n_bets"])
            if variant != T6V2:
                assert any("t6v2" in key for key, _ in figures(record)), (variant, k)
            if variant not in COMPARATORS:
                continue
            w = want[k][variant]
            assert n == w["n"], (variant, k, n, w["n"])
            ret = metric(record, "return_per_100")
            assert ret.value == pytest.approx(w["ret"], rel=1e-9), (variant, k)
            if n >= 2:
                assert ret.lo is not None and ret.hi is not None and ret.lo <= ret.hi
            assert list(held["odds_matched"]["n_bets"]) == [n] * len(held["odds_matched"]["seeds"])
            for part in ("top1", "top5"):
                if math.isfinite(w[part]):
                    assert has_figure(record, "top", w[part]), (variant, k, part, w[part])
            if variant == RW:
                diff = w["ret"] - want[k][T6V2]["ret"]
                assert has_figure(record, "t6v2", diff), (k, diff, figures(record))
    for variant in ran.module.VARIANTS:  # post - 1: descriptive only
        for record in [r for r in mine(ran.records, variant, 1) if "nulls" in r.params]:
            assert placed(record) == 0, (variant, record.params.get("k"))
