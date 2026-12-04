"""#1091: the final Win price predicted at T-6 better than #1050 (epic #1022): #1050's pairs with
new input packs, flat races only: `horsetrack japan nowcast-t6-v2 freeze|run`.

Rows (`day_rows(path, *, lag, bands)`): #1050's `nowcast_t6.day_rows` rows of one JRA-VAN day file,
unchanged (the same runners, y = ln O_final - ln O_T6, #1050's features, the same races left out and
counted), and beside them every column of `PACK_COLUMNS`. A board column reads only the rows the T-6
history board could read (`board.snapshot.history_checkpoint` under the lag file: a row without a
fetch time at its stamp + lag_s and never when stamped inside post_close_min, a row with a fetch
time at that time; the T-6 board read at post - 6 min + lag_s); Quinella and bracket rows are read
within PAIR_WINDOW_MIN minutes of the post. Per runner on the T-6 Win board:
- PATH: the Win path from the T-20 board (`board_at` at post - 20 min + lag_s) through every Win
  capture available after it and by T-6, each point the board as of the capture's availability (so
  a capture arriving after T-6 is as if absent), at its real age; ln q the runner's Win share
  normalised over each point's priced runners: `path_n` the points, `path_move_early` ln q on the
  latest point available by T-11 less ln q on the runner's first point, `path_slope` the least-
  squares slope of ln q on the minutes, `path_vol` sqrt(sum of squared moves / minutes),
  `path_last_move` the move per minute over the last interval, `path_accel` that less the move per
  minute over the interval before, `path_range` max less min ln q, `path_since_change` the minutes
  from the point where the runner's Win price last changed (else its first point) to the T-6
  read, `path_age` the minutes from the newest point to the T-6 read.
- CROSS_POOL: `research.cross_pool_mining.cross_pool_features` at checkpoint 6 on the T-11 and T-6
  history boards (Win, Place and the pool totals; the 't6' Quinella and bracket boards, the 't11'
  Quinella lead board), prefixed xp_; and `xp_place_age`, `xp_qn_age`, `xp_bq_age`, the minutes from
  the newest priced row of the pool on the T-6 board to the T-6 read.
- VOLUME: the pool totals (the POOL_TOTAL rows' investment) on the T-20, T-11 and T-6 boards:
  `vol_win_ln_t6` ln of the Win total at T-6, `vol_<pool>_growth` ln(total T-6 / total T-20) for
  Win, Place, Quinella and bracket, `vol_win_growth_late` ln(T-6 / T-11) for Win, `vol_new_share`
  the runner's share of the Win money staked between T-20 and T-6, (P6 q6 - P20 q20) / (P6 - P20)
  with q the board's normalised share (NaN unless P6 > P20), `vol_new_excess` that less q6,
  `vol_new_share_late` the same from T-11. A missing total is NaN, never filled.
- MODEL_VIEW: for k in 11 and 6, `mv_ln_ratio_t<k>` = ln(p / q_k): p the out-of-fold
  `stack_c4_v2` export at T-k (`$HORSETRACK_DATA_DIR/features/japan/members/stack_c4_v2-t<k>
  .parquet`, numbered through the store's runners), q_k the T-k history board's normalised share;
  NaN where the export lacks the runner or q_k is undefined. An export row of the day's races
  in-sample for its race (member_train_end on or after the race day) or without a
  member_train_end raises `models.stacking.InvalidProvenance`.
- RACE_TYPE: from the card: `rt_race_class` (the raw class), `rt_distance_band` (race_types.yaml),
  `rt_venue`, `rt_race_no` (the position on the card) and `rt_post_hour` (the post's JST hour).
- RECENCY: no row column: the year trend (the race day as a decimal year) and recency weights
  (0.5 ** (age in years / half-life) to the fold's train_end), the half-life chosen walk-forward.
The board columns are cached under `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_v2_packs/`,
keyed by the file's sha256, the lag and the rule; the model view and the card are read each call.

Variants (`VARIANTS`): each pack, #1050's best variant (hgb-d5-lr0.1 on its inputs) plus that pack's
inputs only, and `ALL`, every pack's. RECENCY and ALL fit once per half-life in `HALF_LIVES`; a fold
with an earlier fold takes the half-life whose own out-of-fold predictions have the least squared
error of y over the earlier folds' test rows on or before its train_end, the first fold the one with
the least squared error on its early-stopping validation days. Folds, early stopping, the
projection (ln O_hat = ln O_T6 + y_hat, q_proj normalised within the race) and the scores are
#1050's. Scoring (`run`), per fold on its test days, against "v1" (#1050's hgb-d5-lr0.1 refitted on
the same rows and folds), "v0" (#794's full-era fold nowcast) and "rw" (the random walk): #1050's
RMSE of y, KL and winner log loss with their paired gains (meeting bootstrap, D7), the RMSE gain,
and the favourite's direction (`fav_dir_*`, the family spec). One record per variant x fold; per
variant the export `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_v2/<variant>.parquet` and a
manifest; a private report through `write_report`. `run` refuses before it reads a day file, a store
table or the stack export unless the family is frozen with its spec; holdout days are dropped by
file name, never opened (D14). `nowcast_t6_live` gives the live-computable columns (display-only),
its boards by default (rule 2, #1147) through the one availability rule (`board_available`, as
`snapshot.live_checkpoint_by_stamp` names them), rule 1 the older page-clock reader.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from sklearn.ensemble import HistGradientBoostingRegressor

from horsetrack.core import config, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import Fold, load_country_scheme
from horsetrack.core.eval.registry import (
    FamilyAlreadyFrozen,
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _spec_hash,
    default_registry,
    summary_dir,
    write_summary,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.availability import minute_of, stamp_of
from horsetrack.countries.japan.board.snapshot import (
    BRACKET,
    PLACE,
    QUINELLA,
    WIN,
    BoardLag,
    RaceBoard,
    board_at,
    history_checkpoint,
    live_checkpoint,
    live_checkpoint_by_stamp,
    load_board_lag,
)
from horsetrack.countries.japan.models.stacking import InvalidProvenance
from horsetrack.countries.japan.models.v0 import nowcast_folds as v0_folds
from horsetrack.countries.japan.models.v0 import nowcast_t6 as t6
from horsetrack.countries.japan.models.v0.ordering import _git_sha
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START
from horsetrack.countries.japan.odds_log import POOL_TOTAL, _instant
from horsetrack.countries.japan.research import cross_pool_mining

COUNTRY = "japan"
TICKET = 1091
FAMILY_ID = "japan-nowcast-t6-v2"
HYPOTHESIS_ID = t6.HYPOTHESIS_ID
SOURCE = t6.SOURCE
SOURCES = (SOURCE,)
V1 = "hgb-d5-lr0.1"  # #1050's best variant: every pack's base and the "v1" comparator
DEPTH, RATE = t6.HGB_GRID[V1]
T20, T11, T6 = 20, 11, 6  # minutes before the post: the path's start and the history boards
PAIR_WINDOW_MIN = 60.0  # Quinella and bracket rows are read within this many minutes of the post
STACK = "stack_c4_v2"
STACK_CHECKPOINTS = (11, 6)
UNKNOWN = t6.UNKNOWN
JST = timezone(timedelta(hours=9))

PATH, CROSS_POOL, VOLUME = "path", "cross-pool", "volume"
MODEL_VIEW, RECENCY, RACE_TYPE = "model-view", "recency", "race-type"
PACKS = (PATH, CROSS_POOL, VOLUME, MODEL_VIEW, RECENCY, RACE_TYPE)
ALL = "all"
VARIANTS = (*PACKS, ALL)
WEIGHTED = (RECENCY, ALL)  # the variants with the year trend and the recency weights
HALF_LIVES = (1.0, 2.0, 4.0, 8.0)  # years
EXPORT = "ln_q_proj_t6v2"
COMPARATORS = ("v1", "v0", "rw")
DIRECTION_COMPARATORS = (*COMPARATORS, "base")
CACHE_RULE = "nowcast-t6-v2-packs-v1"  # bump when a board column's rule changes

PATH_COLUMNS = (
    "path_n",
    "path_move_early",
    "path_slope",
    "path_vol",
    "path_last_move",
    "path_accel",
    "path_range",
    "path_since_change",
    "path_age",
)
AGE_COLUMNS = ("xp_place_age", "xp_qn_age", "xp_bq_age")
CROSS_POOL_COLUMNS = (*(f"xp_{c}" for c in cross_pool_mining.FEATURE_COLUMNS), *AGE_COLUMNS)
VOLUME_COLUMNS = (
    "vol_win_ln_t6",
    "vol_win_growth",
    "vol_win_growth_late",
    "vol_place_growth",
    "vol_qn_growth",
    "vol_bq_growth",
    "vol_new_share",
    "vol_new_excess",
    "vol_new_share_late",
)
MODEL_VIEW_COLUMNS = tuple(f"mv_ln_ratio_t{k}" for k in STACK_CHECKPOINTS)
RACE_TYPE_COLUMNS = ("rt_race_class", "rt_distance_band", "rt_venue", "rt_race_no", "rt_post_hour")
PACK_COLUMNS: dict[str, tuple[str, ...]] = {
    PATH: PATH_COLUMNS,
    CROSS_POOL: CROSS_POOL_COLUMNS,
    VOLUME: VOLUME_COLUMNS,
    MODEL_VIEW: MODEL_VIEW_COLUMNS,
    RECENCY: (),
    RACE_TYPE: RACE_TYPE_COLUMNS,
}
BOARD_COLUMNS = (*PATH_COLUMNS, *CROSS_POOL_COLUMNS, *VOLUME_COLUMNS)
Q_COLUMNS = ("ln_q_t11", "ln_q_t6")  # the history boards' shares, for the model view only
NOT_LIVE = MODEL_VIEW_COLUMNS  # the stack's export is out of fold; no live p is
_ROW_COLUMNS = [*v0_folds.READ_COLUMNS, "odds_hi", "investment"]
_POOL_YEN = (
    ("win_pool_yen", WIN),
    ("place_pool_yen", PLACE),
    ("bracket_pool_yen", BRACKET),
    ("quinella_pool_yen", QUINELLA),
)


class FamilyNotFrozen(RuntimeError):
    """The family is not frozen with this module's spec: `freeze` first; nothing was read."""


# --------------------------------------------------------------------------- configuration


@cache
def venues() -> tuple[str, ...]:
    """jra.yaml's venue codes: RACE_TYPE's venue categories."""
    return tuple(str(v) for v in config.load_country_yaml(COUNTRY, "jra")["venues"])


@cache
def _distance_rule() -> dict[str, Any]:
    return dict(config.load_country_yaml(COUNTRY, "race_types")["distance_band"])


def distance_labels() -> tuple[str, ...]:
    rule = _distance_rule()
    return (*(str(label) for _, label in rule["edges"]), str(rule["above"]))


def categories() -> dict[str, tuple[str, ...]]:
    """RACE_TYPE's categorical columns and their categories (another value codes as missing)."""
    return {
        "rt_race_class": tuple(sorted(t6.class_groups())),
        "rt_distance_band": distance_labels(),
        "rt_venue": venues(),
    }


# --------------------------------------------------------------------------- small readers


def _when(value) -> datetime | None:
    return None if pd.isna(value) else pd.Timestamp(value).to_pydatetime()


def _num(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _total(board: RaceBoard | None, pool: str) -> float:
    value = None if board is None else _num(board.totals.get(pool))
    return value if value is not None and value > 0 else math.nan


def _shares(prices: Mapping[int, float]) -> dict[int, float]:
    return {h: math.exp(v) for h, v in t6._ln_shares(prices).items()} if prices else {}


def _distance_band(distance: float | None) -> str:
    if distance is None:
        return UNKNOWN
    rule = _distance_rule()
    for edge, label in rule["edges"]:
        if distance <= float(edge):
            return str(label)
    return str(rule["above"])


def _post_hour(value: object) -> float:
    """The post's JST hour (hour + minutes / 60) from an ISO time stamp or the store's "HH:MM"
    local time; a naive time is JST; NaN unreadable."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            try:
                clock = time.fromisoformat(value.strip())
            except ValueError:
                return math.nan
            return clock.hour + clock.minute / 60.0
    if not isinstance(value, datetime) or pd.isna(value):
        return math.nan
    local = value.replace(tzinfo=JST) if value.tzinfo is None else value.astimezone(JST)
    return local.hour + local.minute / 60.0


def race_type(card: Mapping[str, object]) -> dict[str, object]:
    """RACE_TYPE's columns of one card (pure)."""
    race_class = t6._text(card.get("race_class"))
    race_no = _num(card.get("race_no"))
    return {
        "rt_race_class": race_class if race_class in t6.class_groups() else UNKNOWN,
        "rt_distance_band": _distance_band(_num(card.get("distance_m"))),
        "rt_venue": t6._text(card.get("venue")) or UNKNOWN,
        "rt_race_no": math.nan if race_no is None else race_no,
        "rt_post_hour": _post_hour(card.get("post_time_local")),
    }


# --------------------------------------------------------------------------- the board packs


def _readable(frame: pd.DataFrame, posts: pd.Series, lag: BoardLag) -> pd.DataFrame:
    """The rows the T-6 history board could read (module docstring), with `_available`; of the
    rows available by T-20 only each (race, pool, combination)'s latest: every board from T-20 on
    reads the same rows from these. File order is kept (the later row wins a tie)."""
    frame = frame[frame["race_id"].isin(posts.index)]
    if frame.empty:
        return frame.assign(_available=pd.Series(dtype="datetime64[ns, UTC]"))
    snap = pd.to_datetime(frame["snapshot_utc"], utc=True)
    fetched = pd.to_datetime(frame["fetched_utc"], utc=True)
    post = pd.to_datetime(frame["race_id"].map(posts), utc=True)
    has_fetch = fetched.notna()
    shift = pd.Timedelta(seconds=lag.lag_s)
    available = fetched.where(has_fetch, snap + shift)
    closes = post - pd.Timedelta(minutes=lag.post_close_min)
    usable = (has_fetch | (snap <= closes)) & available.notna()
    keep = (usable & (available <= post - pd.Timedelta(minutes=T6) + shift)).to_numpy()
    rows = frame.loc[keep].assign(_available=available[keep])
    early = (rows["_available"] <= post[keep] - pd.Timedelta(minutes=T20) + shift).to_numpy()
    first = rows.loc[early].sort_values("_available", kind="stable")
    first = first.groupby(["race_id", "pool", "combination"], sort=False).tail(1)
    return pd.concat([first, rows.loc[~early]]).sort_index()


def _row_dicts(rows: pd.DataFrame) -> dict[str, list[dict]]:
    """Per race, the rows as the board reads them (and `_available`), in file order."""
    out: dict[str, list[dict]] = {}
    names = (*_ROW_COLUMNS, "_available")
    for values in zip(*(rows[c].tolist() for c in names), strict=True):
        row = dict(zip(names, values, strict=True))
        race_id = str(row["race_id"])
        status = row["status_raw"]
        out.setdefault(race_id, []).append(
            {
                "race_id": race_id,
                "pool": str(row["pool"]),
                "combination": str(row["combination"]),
                "snapshot_utc": _when(row["snapshot_utc"]),
                "fetched_utc": _when(row["fetched_utc"]),
                "post_utc": _when(row["post_utc"]),
                "odds": _num(row["odds"]),
                "odds_hi": _num(row["odds_hi"]),
                "investment": _num(row["investment"]),
                "status_raw": None if pd.isna(status) else str(status),
                "_available": _when(row["_available"]),
            }
        )
    return out


def _path_features(
    points: Sequence[tuple[datetime, dict[int, float]]], horses: Sequence[int], read: Mapping
) -> dict[str, list[float]]:
    """PATH's columns of `horses` from the path's points (time, Win prices), oldest first."""
    nan = math.nan
    out: dict[str, list[float]] = {c: [] for c in PATH_COLUMNS}
    tau = [(t - read[T6]).total_seconds() / 60.0 for t, _ in points]
    shares = [t6._ln_shares(prices) for _, prices in points]
    j11 = max((j for j, (t, _) in enumerate(points) if t <= read[T11]), default=None)
    for h in horses:
        js = [j for j, (_, prices) in enumerate(points) if h in prices]
        x = np.array([tau[j] for j in js], dtype=float)
        lq = np.array([shares[j][h] for j in js], dtype=float)
        odds = [points[j][1][h] for j in js]
        n = len(js)
        early = nan
        if n and j11 is not None and h in shares[j11]:
            early = shares[j11][h] - lq[0]
        slope = vol = last = accel = nan
        if n >= 2:
            dx, dl = np.diff(x), np.diff(lq)
            if float(np.var(x)) > 0:
                slope = float(np.cov(x, lq, bias=True)[0, 1] / np.var(x))
            vol = math.sqrt(float((dl**2).sum()) / float(dx.sum()))
            last = float(dl[-1] / dx[-1])
            if n >= 3:
                accel = last - float(dl[-2] / dx[-2])
        changed = [i for i in range(1, n) if odds[i] != odds[i - 1]]
        since = -x[changed[-1]] if changed else (-x[0] if n else nan)
        values = (
            float(len(points)),
            early,
            slope,
            vol,
            last,
            accel,
            float(lq.max() - lq.min()) if n else nan,
            float(since),
            float(-tau[-1]) if points else nan,
        )
        for name, value in zip(PATH_COLUMNS, values, strict=True):
            out[name].append(value)
    return out


def _path(race_id, light, horses, *, post_utc, lag, read, b20) -> dict[str, list[float]]:
    """The path's points: the T-20 board, then the board at each later Win capture's
    availability (all available by T-6)."""
    times = sorted(
        {r["_available"] for r in light if r["pool"] == WIN and r["combination"] != POOL_TOTAL}
    )
    points: list[tuple[datetime, dict[int, float]]] = []
    start = [t for t in times if t <= read[T20]]
    o20 = t6._priced(b20)
    if o20 and start:
        points.append((start[-1], o20))
    for t in times:
        if t > read[T20]:
            prices = t6._priced(board_at(light, race_id, t, post_utc=post_utc, jravan_lag=lag))
            if prices:
                points.append((t, prices))
    return _path_features(points, horses, read)


def _volume(horses, b6, b11, b20) -> dict[str, list[float]]:
    pools = (WIN, PLACE, QUINELLA, BRACKET)
    boards = ((T6, b6), (T11, b11), (T20, b20))
    p = {k: {pool: _total(b, pool) for pool in pools} for k, b in boards}
    q = {k: _shares(t6._priced(b)) for k, b in boards}

    def growth(pool: str, k: int) -> float:
        return math.log(p[T6][pool] / p[k][pool])  # NaN propagates

    def new(k: int, h: int) -> float:
        a, b, qa = p[k][WIN], p[T6][WIN], q[k].get(h)
        if qa is None or not (math.isfinite(a) and math.isfinite(b)) or b <= a:
            return math.nan
        return (b * q[T6][h] - a * qa) / (b - a)

    out: dict[str, list[float]] = {c: [] for c in VOLUME_COLUMNS}
    for h in horses:
        share = new(T20, h)
        values = (
            math.log(p[T6][WIN]),
            growth(WIN, T20),
            growth(WIN, T11),
            growth(PLACE, T20),
            growth(QUINELLA, T20),
            growth(BRACKET, T20),
            share,
            share - q[T6][h],
            new(T11, h),
        )
        for name, value in zip(VOLUME_COLUMNS, values, strict=True):
            out[name].append(value)
    return out


def _panel_rows(race_id: str, boards: Iterable[tuple[int, RaceBoard | None, datetime]]) -> list:
    """cross_pool_features' capture panel rows of one race's T-11 and T-6 boards."""
    out = []
    for k, board, at in boards:
        if board is None:
            continue
        priced = t6._priced(board)
        totals = {name: _total(board, pool) for name, pool in _POOL_YEN}
        for h in sorted(set(board.win) | set(board.place) | set(board.scratched)):
            lo, hi = board.place.get(h, (None, None))
            out.append(
                {
                    "race_id": race_id,
                    "horse_no": int(h),
                    "stamp_utc": at,
                    "horse_id": None,
                    "min_to_post": float(k),
                    "win_odds": priced.get(int(h), math.nan),
                    "place_lo": math.nan if lo is None else float(lo),
                    "place_hi": math.nan if hi is None else float(hi),
                    "scratched": int(h) not in priced,
                    **totals,
                }
            )
    return out


def _pair_rows(race_id: str, b6: RaceBoard, b11: RaceBoard | None) -> list:
    out = []
    for board, label, pools in (
        (b6, f"t{T6}", ((QUINELLA, "quinella"), (BRACKET, "bracket"))),
        (b11, f"t{T11}", ((QUINELLA, "quinella"),)),
    ):
        if board is None:
            continue
        for pool, attr in pools:
            for (a, b), odds in sorted(getattr(board, attr).items()):
                out.append(
                    {
                        "race_id": race_id,
                        "pool": pool,
                        "pair": f"{a},{b}",
                        "checkpoint": label,
                        "odds": float(odds),
                    }
                )
    return out


def _race_packs(
    race_id: str, rows: list[dict], *, post_utc: datetime, lag: BoardLag, rule: int = 1
):
    """One race's board columns of the runners on its T-6 Win board, its cross-pool panel and
    pair rows; None without a T-6 Win board. `rule`: the T-11 and T-6 boards'
    (`history_checkpoint`'s; 1 as frozen, 2 each pool's `board_available` board)."""
    shift = timedelta(seconds=lag.lag_s)
    read = {k: post_utc - timedelta(minutes=k) + shift for k in (T20, T11, T6)}
    b6 = history_checkpoint(rows, race_id, post_utc=post_utc, k=T6, lag=lag, rule=rule)
    o6 = t6._priced(b6)
    if not o6:
        return None
    b11 = history_checkpoint(rows, race_id, post_utc=post_utc, k=T11, lag=lag, rule=rule)
    light = [r for r in rows if r["pool"] in (WIN, PLACE) or r["combination"] == POOL_TOTAL]
    b20 = board_at(light, race_id, read[T20], post_utc=post_utc, jravan_lag=lag)
    horses = sorted(o6)
    columns: dict[str, list] = {"race_id": [race_id] * len(horses), "horse_no": horses}
    columns.update(_path(race_id, light, horses, post_utc=post_utc, lag=lag, read=read, b20=b20))
    columns.update(_volume(horses, b6, b11, b20))
    q6, o11 = t6._ln_shares(o6), t6._priced(b11)
    q11 = t6._ln_shares(o11) if o11 else {}
    columns["ln_q_t6"] = [q6[h] for h in horses]
    columns["ln_q_t11"] = [q11.get(h, math.nan) for h in horses]
    for name, pool in zip(AGE_COLUMNS, (PLACE, QUINELLA, BRACKET), strict=True):
        times = [
            r["_available"]
            for r in rows
            if r["pool"] == pool and r["combination"] != POOL_TOTAL and r["odds"] is not None
        ]
        age = (read[T6] - max(times)).total_seconds() / 60.0 if times else math.nan
        columns[name] = [age] * len(horses)
    panel = _panel_rows(race_id, ((T11, b11, read[T11]), (T6, b6, read[T6])))
    return columns, panel, _pair_rows(race_id, b6, b11)


def _cross_pool(panel: list, pairs: list) -> pd.DataFrame:
    names = [f"xp_{c}" for c in cross_pool_mining.FEATURE_COLUMNS]
    if not panel:
        return pd.DataFrame({"race_id": [], "horse_no": [], **{c: [] for c in names}})
    got = cross_pool_mining.cross_pool_features(
        pd.DataFrame(panel, columns=list(cross_pool_mining.PANEL_COLUMNS)),
        pd.DataFrame(pairs, columns=list(cross_pool_mining.PAIR_COLUMNS)),
        checkpoint=T6,
    )
    out = {
        "race_id": np.array([str(r) for r in got["race_id"]], dtype=object),
        "horse_no": got["horse_no"].to_numpy(dtype=np.int64),
    }
    for column, name in zip(cross_pool_mining.FEATURE_COLUMNS, names, strict=True):
        out[name] = got[column].to_numpy(dtype=float, na_value=np.nan)
    return pd.DataFrame(out)


def _lookup(race_ids, horses, frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """`columns` of `frame` at each (race_id, horse_no) given; NaN where `frame` has no row."""
    index = pd.MultiIndex.from_arrays(
        [
            np.array([str(r) for r in frame["race_id"]], dtype=object),
            frame["horse_no"].to_numpy(dtype=np.int64),
        ]
    )
    wanted = pd.MultiIndex.from_arrays(
        [np.array([str(r) for r in race_ids], dtype=object), np.asarray(horses, dtype=np.int64)]
    )
    pos = index.get_indexer(wanted) if len(index) else np.full(len(wanted), -1)
    out = {}
    for c in columns:
        values = frame[c].to_numpy(dtype=float, na_value=np.nan)
        out[c] = (
            np.where(pos >= 0, values[np.maximum(pos, 0)], np.nan)
            if len(values)
            else np.full(len(wanted), np.nan)
        )
    return out


def _packs_frame(frame: pd.DataFrame, *, lag: BoardLag, rule: int = 1) -> pd.DataFrame:
    """The board columns (and Q_COLUMNS) of every runner on a T-6 Win board in `frame` (the rows of
    one day file, `_ROW_COLUMNS`), by (race_id, horse_no); `rule` `_race_packs`'."""
    prices = frame[(frame["combination"] != POOL_TOTAL) & frame["pool"].isin([WIN, PLACE])]
    posts = v0_folds._post_times(prices)
    by_race = _row_dicts(_readable(frame, posts, lag))
    columns: dict[str, list] = {
        c: [] for c in ("race_id", "horse_no", *PATH_COLUMNS, *VOLUME_COLUMNS, *Q_COLUMNS)
    }
    columns.update({c: [] for c in AGE_COLUMNS})
    panel: list = []
    pairs: list = []
    for race_id in sorted(by_race):
        post_utc = pd.Timestamp(posts[race_id]).to_pydatetime()
        got = _race_packs(race_id, by_race[race_id], post_utc=post_utc, lag=lag, rule=rule)
        if got is None:
            continue
        race_columns, race_panel, race_pairs = got
        for name, values in race_columns.items():
            columns[name].extend(values)
        panel += race_panel
        pairs += race_pairs
    out = pd.DataFrame(
        {
            "race_id": np.array(columns.pop("race_id"), dtype=object),
            "horse_no": np.array(columns.pop("horse_no"), dtype=np.int64),
            **{name: np.array(values, dtype=float) for name, values in columns.items()},
        }
    )
    cross = _cross_pool(panel, pairs)
    names = [f"xp_{c}" for c in cross_pool_mining.FEATURE_COLUMNS]
    out = out.assign(**_lookup(out["race_id"], out["horse_no"], cross, names))
    return out.loc[:, ["race_id", "horse_no", *BOARD_COLUMNS, *Q_COLUMNS]]


def _read_day(path: Path) -> pd.DataFrame:
    """The day file's WIN and PLACE rows, and its Quinella and bracket rows within
    PAIR_WINDOW_MIN of the post (column-scoped)."""
    near = pq.read_table(path, columns=_ROW_COLUMNS, filters=[("pool", "in", [WIN, PLACE])])
    pairs = pq.read_table(
        path,
        columns=[*_ROW_COLUMNS, "minutes_to_post"],
        filters=[("pool", "in", [QUINELLA, BRACKET]), ("minutes_to_post", "<=", PAIR_WINDOW_MIN)],
    ).select(_ROW_COLUMNS)
    frame = pa.concat_tables([near, pairs.cast(near.schema)]).to_pandas()
    del near, pairs
    pa.default_memory_pool().release_unused()
    return frame


def packs_dir() -> Path:
    """The board columns' cache, beside #1050's `features/japan/nowcast_t6_pairs/`."""
    return paths.data_dir() / "features" / COUNTRY / "nowcast_t6_v2_packs"


_PACK_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("horse_no", pa.int64()),
        *((c, pa.float64()) for c in (*BOARD_COLUMNS, *Q_COLUMNS)),
    ]
)


def _cached_packs(path: Path, *, lag: BoardLag, digest: str) -> pd.DataFrame:
    key = {
        "rule": CACHE_RULE,
        "file_sha256": digest,
        "lag_s": int(lag.lag_s),
        "post_close_min": int(lag.post_close_min),
        "pair_window_min": PAIR_WINDOW_MIN,
    }
    name = hashlib.sha256(_canonical(key).encode("ascii")).hexdigest()[:16]
    target = packs_dir() / f"{path.stem}-{name}.parquet"
    if target.is_file():
        try:
            table = pq.read_table(target)
            meta = json.loads((table.schema.metadata or {})[b"nowcast_t6_v2"])
            if meta.get("key") == key:
                return table.to_pandas()
        except (OSError, ValueError, KeyError, pa.ArrowException):
            pass  # unreadable or stale: computed again below
    frame = _packs_frame(_read_day(path), lag=lag)
    table = pa.Table.from_pandas(frame, schema=_PACK_SCHEMA, preserve_index=False)
    table = table.replace_schema_metadata(
        {b"nowcast_t6_v2": json.dumps({"key": key, "day": path.stem}).encode("utf-8")}
    )
    t6._write_parquet(target, table)
    return frame


# --------------------------------------------------------------------------- card and model view


def _stamp(path: Path) -> tuple:
    st = path.stat()
    return str(path), st.st_ino, st.st_mtime_ns, st.st_size


_CARD_COLUMNS = ("race_id", "race_class", "distance_m", "venue", "race_no", "post_time_local")


@lru_cache(maxsize=2)
def _read_cards(path: str, ino: int, mtime_ns: int, size: int) -> dict[str, dict]:
    """race_id -> the card fields RACE_TYPE reads; the stamp keys the cache."""
    table = pq.read_table(path, columns=list(_CARD_COLUMNS))
    lists = {c: table[c].to_pylist() for c in _CARD_COLUMNS}
    return {
        str(r): {c: lists[c][i] for c in _CARD_COLUMNS[1:]}
        for i, r in enumerate(lists["race_id"])
        if r is not None
    }


def stack_path(k: int) -> Path:
    return paths.data_dir() / "features" / COUNTRY / "members" / f"{STACK}-t{k}.parquet"


@lru_cache(maxsize=4)
def _read_stack(export: tuple, runners: tuple) -> dict[str, tuple[np.ndarray, ...]]:
    """race_id -> (horse_no, p, member_train_end as datetime64[D]) of the export's rows, each
    horse_id numbered through the store's runners (-1 where it has none); the stamps key it."""
    frame = pq.read_table(export[0], columns=["race_id", "horse_id", "p", "member_train_end"])
    frame = frame.to_pandas()
    race_ids = sorted({str(r) for r in frame["race_id"].dropna()})
    numbers: dict[tuple[str, str], int] = {}
    if race_ids:
        table = pq.read_table(
            runners[0],
            columns=["race_id", "horse_id", "horse_no"],
            filters=[("race_id", "in", race_ids)],
        )
        for r, h, n in zip(*(table[c].to_pylist() for c in table.column_names), strict=True):
            if r is not None and h is not None and n is not None:
                numbers[(str(r), str(h))] = int(n)
    ends = pd.to_datetime(frame["member_train_end"], utc=True).dt.tz_convert(None).to_numpy()
    ends = ends.astype("datetime64[D]")
    horse = np.array(
        [
            numbers.get((str(r), str(h)), -1)
            for r, h in zip(frame["race_id"], frame["horse_id"], strict=True)
        ],
        dtype=np.int64,
    )
    p = frame["p"].to_numpy(dtype=float, na_value=np.nan)
    races = np.array([str(r) for r in frame["race_id"]], dtype=object)
    out = {}
    for race_id, idx in pd.Series(np.arange(len(races))).groupby(races).groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        out[str(race_id)] = (horse[idx], p[idx], ends[idx])
    return out


def _with_model_view(rows: pd.DataFrame, store: Path) -> pd.DataFrame:
    """MODEL_VIEW's columns from the stack's export (module docstring)."""
    race_ids = rows["race_id"].to_numpy(dtype=object)
    horses = rows["horse_no"].to_numpy(dtype=np.int64)
    runners = store / "runners.parquet"
    for k, name in zip(STACK_CHECKPOINTS, MODEL_VIEW_COLUMNS, strict=True):
        out = np.full(len(rows), np.nan)
        path = stack_path(k)
        if path.is_file() and len(rows):
            table = _read_stack(_stamp(path), _stamp(runners))
            ln_q = rows[f"ln_q_t{k}"].to_numpy(dtype=float)
            for race_id in sorted(set(race_ids.tolist())):
                entry = table.get(str(race_id))
                if entry is None:
                    continue
                horse, p, ends = entry
                day = np.datetime64(str(race_id).split(":")[1], "D")
                if np.isnat(ends).any() or (ends >= day).any():
                    raise InvalidProvenance(
                        f"{path.name}: a row of {race_id} is in-sample for its race or has no "
                        "member_train_end"
                    )
                ln_p = {
                    int(h): math.log(v) for h, v in zip(horse, p, strict=True) if h >= 0 and v > 0
                }
                at = np.flatnonzero(race_ids == race_id)
                out[at] = [ln_p.get(int(horses[i]), math.nan) - ln_q[i] for i in at]
        rows[name] = out
    return rows.drop(columns=list(Q_COLUMNS))


def day_rows(
    path: Path | str,
    *,
    lag: BoardLag,
    bands: Sequence[float],
    digest: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One day file's rows (module docstring) and #1050's races left out by reason. Raises
    HoldoutDayError for a holdout day's file before it is opened."""
    path = Path(path)
    t6._refuse_holdout(path)
    digest = digest or v0_folds.file_digest(path)
    rows, excluded = t6.day_rows(path, lag=lag, bands=bands, digest=digest)
    packs = _cached_packs(path, lag=lag, digest=digest)
    rows = rows.assign(
        **_lookup(rows["race_id"], rows["horse_no"], packs, [*BOARD_COLUMNS, *Q_COLUMNS])
    )
    store = path.parent.parent
    cards = _read_cards(*_stamp(store / "races.parquet"))
    types = {r: race_type(cards.get(str(r), {})) for r in sorted(set(rows["race_id"]))}
    race_ids = rows["race_id"].tolist()
    for name in RACE_TYPE_COLUMNS:
        values = [types[r][name] for r in race_ids]
        dtype = object if name in categories() else float
        rows[name] = np.array(values, dtype=dtype)
    return _with_model_view(rows, store), excluded


# --------------------------------------------------------------------------- the live columns

LIVE_RULES = (1, 2)  # nowcast_t6_live's reader: 1 the page clock with no lag, 2 board_available


def _stamped_live_rows(
    rows: Iterable[Mapping[str, Any]], *, post_utc: datetime, now: datetime, cutoff: datetime
) -> list[dict]:
    """Rule 2's pack rows: the race's logged rows out (first fetched) by `now` and stamped (page
    clock to the minute, `availability.stamp_of`) by `cutoff`, in fetch order, each read at its
    stamp with no fetch time: with no lag, `board_available` then names the boards it names at
    `now` on the logged rows (a board out at its first fetch, per price its latest poll out)."""
    out = []
    for r in rows:
        fetched, stamp = _instant(r.get("fetched_utc")), stamp_of(r)
        if fetched is not None and stamp is not None and fetched <= now and stamp <= cutoff:
            out.append((fetched, {**{c: r.get(c) for c in _ROW_COLUMNS}, "snapshot_utc": stamp,
                                  "fetched_utc": None, "post_utc": post_utc}))  # fmt: skip
    return [row for _, row in sorted(out, key=lambda pair: pair[0])]


def nowcast_t6_live(
    rows: Iterable[Mapping[str, Any]],
    race_id: str,
    card: Mapping[str, object],
    *,
    post_utc: datetime,
    now: datetime,
    bands: Sequence[float] | None = None,
    rule: int = 2,
) -> pd.DataFrame:
    """#1050's live features (its `nowcast_t6_live` on the logged T-11 and T-6 boards) and every
    pack column computable live from the race's logged rows, under `rule` (LIVE_RULES):
    - 2 (#1147, the default): the T-11 and T-6 boards are the one availability rule's
      (`snapshot.live_checkpoint_by_stamp` at `now`, `board_available` at decision `now`, cutoff
      floor(post - k), a page stamped by its page clock floored to the minute and out at its first
      fetch), none and no row before the wall clock post - 6; the packs read the rows fetched by
      `now` stamped by floor(post - 6 min), each at its stamp, the T-11 and T-6 boards each pool's
      `board_available` board (`history_checkpoint` rule 2 with no lag).
    - 1 (the older reader, kept): `live_checkpoint` at `now`; the packs read the rows fetched by
      `now` whose page clock is at or before post - 6 min, each at its page clock (the history
      rule with no lag).
    MODEL_VIEW's columns (`NOT_LIVE`) are NaN; RECENCY has no row column. A jump card gives no
    row. Display-only."""
    if rule not in LIVE_RULES:
        raise ValueError(f"rule must be one of {LIVE_RULES}, got {rule!r}")
    rows = [r for r in rows if r.get("race_id") == race_id]
    checkpoint = live_checkpoint if rule == 1 else live_checkpoint_by_stamp
    b11 = checkpoint(rows, race_id, post_utc=post_utc, k=T11, now=now)
    b6 = checkpoint(rows, race_id, post_utc=post_utc, k=T6, now=now)
    base = t6._empty_features() if b6 is None else t6.nowcast_t6_live(b11, b6, card, bands=bands)
    cutoff = post_utc - timedelta(minutes=T6)
    seen = []
    if rule == 1:
        for r in rows:
            fetched = _instant(r.get("fetched_utc"))
            clock = _instant(r.get("source_update_utc")) or _instant(r.get("snapshot_utc"))
            if fetched is not None and clock is not None and fetched <= now and clock <= cutoff:
                seen.append({**{c: r.get(c) for c in _ROW_COLUMNS}, "snapshot_utc": clock,
                             "fetched_utc": None, "post_utc": post_utc})  # fmt: skip
    elif b6 is not None:
        seen = _stamped_live_rows(rows, post_utc=post_utc, now=now, cutoff=minute_of(cutoff))
    frame = pd.DataFrame(seen, columns=_ROW_COLUMNS)
    lag = BoardLag(lag_s=0, post_close_min=0)
    packs = _packs_frame(frame, lag=lag, rule=rule) if seen else None
    out = base.assign(race_id=race_id)
    for name, values in (
        _lookup(out["race_id"], out["horse_no"], packs, BOARD_COLUMNS).items()
        if packs is not None
        else ((c, np.full(len(out), np.nan)) for c in BOARD_COLUMNS)
    ):
        out[name] = values
    for name, value in race_type(card).items():
        out[name] = np.full(len(out), value, dtype=object if name in categories() else float)
    for name in NOT_LIVE:
        out[name] = np.full(len(out), np.nan)
    return out


# --------------------------------------------------------------------------- the folds


@dataclass
class _Data:
    """#1050's arrays, every pack column as numbers (categories coded, missing NaN) and the year."""

    base: t6._Data
    extra: dict[str, np.ndarray]
    year: np.ndarray


def _decimal_year(day: np.ndarray) -> np.ndarray:
    years = day.astype("datetime64[Y]")
    start = years.astype("datetime64[D]")
    return years.astype(np.int64) + 1970 + (day - start).astype(np.int64) / 365.25


def _prepare(rows: pd.DataFrame, bands: Sequence[float]) -> _Data:
    base = t6._prepare(rows, bands)
    coded = categories()
    extra = {}
    for column in (c for p in PACKS for c in PACK_COLUMNS[p]):
        if column not in rows.columns:
            raise KeyError(f"the rows have no {column!r}: day_rows gives every pack column")
        if column in coded:
            lookup = {label: float(i) for i, label in enumerate(coded[column])}
            values = rows[column].astype(object).map(lookup)
            extra[column] = values.to_numpy(dtype=float, na_value=np.nan)
        else:
            extra[column] = rows[column].to_numpy(dtype=float, na_value=np.nan)
    return _Data(base, extra, _decimal_year(base.day))


def _columns(variant: str) -> tuple[str, ...]:
    if variant == ALL:
        return tuple(c for p in PACKS for c in PACK_COLUMNS[p])
    return tuple(PACK_COLUMNS[variant])


def _matrix(data: _Data, idx: np.ndarray, variant: str) -> np.ndarray:
    parts = [t6._hgb_matrix(data.base, idx), *(data.extra[c][idx, None] for c in _columns(variant))]
    if variant in WEIGHTED:
        parts.append(data.year[idx, None])
    return np.hstack(parts)


def _categorical(variant: str) -> list[bool]:
    coded = categories()
    return [
        *t6.HGB_CATEGORICAL,
        *(c in coded for c in _columns(variant)),
        *([False] if variant in WEIGHTED else []),
    ]


def _weights(day: np.ndarray, train_end: date, half_life: float) -> np.ndarray:
    age = (np.datetime64(train_end, "D") - day).astype(np.int64) / 365.25
    return np.power(0.5, age / float(half_life))


def _fit(data, train, test, *, variant, train_end, half_life=None):
    """The variant's early-stopped boosting on the training rows (weighted by `half_life`), its
    test predictions, the fit's info and its squared error of y on the validation days."""
    base = data.base
    fit, val, n_val = t6._inner_split(base, train)
    fit_idx, val_idx = np.flatnonzero(fit), np.flatnonzero(val)
    weights = weights_val = None
    if half_life is not None:
        weights = _weights(base.day[fit_idx], train_end, half_life)
        weights_val = _weights(base.day[val_idx], train_end, half_life)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=DEPTH,
        learning_rate=RATE,
        max_iter=t6.HGB_MAX_ITER,
        early_stopping=True,
        n_iter_no_change=t6.HGB_PATIENCE,
        random_state=t6.SEED,
        categorical_features=_categorical(variant),
    )
    x_val = _matrix(data, val_idx, variant)
    model.fit(
        _matrix(data, fit_idx, variant),
        base.y[fit_idx],
        sample_weight=weights,
        X_val=x_val,
        y_val=base.y[val_idx],
        sample_weight_val=weights_val,
    )
    y_hat = np.asarray(model.predict(_matrix(data, np.flatnonzero(test), variant)), dtype=float)
    val_sse = float(((base.y[val_idx] - model.predict(x_val)) ** 2).sum())
    info = {"n_iter": int(model.n_iter_), "validation_days": int(n_val)}
    del model
    return y_hat, info, val_sse


def _choose(base, fold: Fold, earlier: list, fits: Mapping) -> tuple[float, str, dict]:
    """The half-life of least squared error over the earlier folds' test rows on or before the
    fold's train_end (each half-life's own predictions), else over its validation days."""
    end = np.datetime64(fold.train_end, "D")
    sse = dict.fromkeys(fits, 0.0)
    scored = 0
    for idx, predictions in earlier:
        ok = (base.day[idx] <= end) & np.isfinite(base.y[idx])
        if not ok.any():
            continue
        scored += int(ok.sum())
        for h in fits:
            sse[h] += float(((base.y[idx][ok] - predictions[h][ok]) ** 2).sum())
    rule = "earlier folds"
    if not scored:
        sse = {h: fits[h][2] for h in fits}
        rule = "validation days"
    return min(fits, key=lambda h: sse[h]), rule, sse


def _fold_results(
    data: _Data, *, variant: str, folds: Sequence[Fold], half_lives: Sequence[float]
) -> Iterator[t6._FoldResult]:
    """Each fold's out-of-fold prediction of `variant`, or why it has none."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, not {variant!r}")
    grid: tuple = (None,)
    if variant in WEIGHTED:
        grid = tuple(dict.fromkeys(float(h) for h in half_lives))
        if not grid or any(not math.isfinite(h) or h <= 0 for h in grid):
            raise ValueError(f"half_lives must be positive numbers, not {half_lives!r}")
    base = data.base
    have = np.isfinite(base.y)
    earlier: list = []
    for fold in folds:
        end = np.datetime64(fold.train_end, "D")
        start, stop = np.datetime64(fold.test_start, "D"), np.datetime64(fold.test_end, "D")
        train = (base.day <= end) & have
        test = (base.day >= start) & (base.day <= stop)
        test_idx = np.flatnonzero(test)
        label = t6.fold_label(fold.test_start)
        result = t6._FoldResult(fold, label, test_idx, None, None, int(train.sum()))
        try:
            if not test_idx.size:
                raise ValueError(f"no flat runner priced at T-6 on the test days of {label}")
            if not train.any():
                raise ValueError(
                    f"no flat runner with a final price on the training days to {fold.train_end}"
                )
            fits = {
                h: _fit(data, train, test, variant=variant, train_end=fold.train_end, half_life=h)
                for h in grid
            }
            chosen = None
            if variant in WEIGHTED:
                chosen, rule, sse = _choose(base, fold, earlier, fits)
                earlier.append((test_idx, {h: f[0] for h, f in fits.items()}))
            y_hat, info, _ = fits[chosen]
            if variant in WEIGHTED:
                info = {
                    **info,
                    "half_life": chosen,
                    "half_life_rule": rule,
                    "half_life_sse": {f"{h:g}": float(v) for h, v in sse.items()},
                }
            result.info = info
        except ValueError as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            yield result
            continue
        result.y_hat = y_hat
        result.ln_q = t6._ln_normalised(base.race[test_idx], -(base.ln_o[test_idx] + y_hat))
        yield result


def _frame(data: _Data, result: t6._FoldResult) -> pd.DataFrame:
    idx = result.test_idx
    out = pd.DataFrame(
        {
            "race_id": data.base.race_id[idx],
            "horse_no": data.base.horse_no[idx],
            "fold": np.full(len(idx), result.label, dtype=object),
            "train_end": np.full(len(idx), result.fold.train_end, dtype=object),
            "y_hat": result.y_hat,
            EXPORT: result.ln_q,
        }
    )
    if "half_life" in result.info:
        out["half_life"] = float(result.info["half_life"])
    return out


def _empty_oof() -> pd.DataFrame:
    out = t6._empty_oof().rename(columns={t6.EXPORT: EXPORT})
    return out


def out_of_fold(
    rows: pd.DataFrame,
    *,
    variant: str,
    bands: Sequence[float],
    half_lives: Sequence[float] | None = None,
    calendar: Sequence | None = None,
) -> pd.DataFrame:
    """The variant's out-of-fold predictions on `day_rows`' rows of many days: race_id, horse_no,
    fold, train_end, y_hat and EXPORT (and `half_life` for RECENCY and ALL) for every row of a
    fold's test window; the folds are the japan scheme's over `calendar` (default: the rows' days)
    from PRICE_ERA_START. A fold that cannot be fitted has no row."""
    data = _prepare(rows, bands)
    days = calendar if calendar is not None else np.unique(data.base.day).tolist()
    folds = t6._fold_windows(days)
    grid = HALF_LIVES if half_lives is None else tuple(half_lives)
    frames = [
        _frame(data, r)
        for r in _fold_results(data, variant=variant, folds=folds, half_lives=grid)
        if r.error is None
    ]
    return pd.concat(frames, ignore_index=True) if frames else _empty_oof()


# --------------------------------------------------------------------------- scoring


@dataclass
class _Context:
    """A fold's scoring side: its target, the comparators' race scores and y_hat, and the
    favourite's direction per test race."""

    target: Any = None
    scores: dict = field(default_factory=dict)
    y_hats: dict = field(default_factory=dict)
    fav: np.ndarray | None = None  # per test race: the favourite's position in target.idx, or -1
    direction: np.ndarray | None = None  # per test race: 1 shortens, 0 drifts, NaN neither
    base_rate: float = math.nan
    error: str | None = None


def _favourites(base: t6._Data, idx: np.ndarray, inv: np.ndarray, k: int) -> np.ndarray:
    """Per race (inv codes 0..k-1) the position in `idx` of its T-6 favourite among the runners
    with a y (the lowest O_T6, ties to the lower horse number); -1 without one."""
    have = np.isfinite(base.y[idx])
    ln_o = np.where(have, base.ln_o[idx], np.inf)
    order = np.lexsort((base.horse_no[idx], ln_o, inv))
    first = np.full(k, -1, dtype=np.int64)
    seen = np.zeros(k, dtype=bool)
    for pos in order:
        race = inv[pos]
        if not seen[race]:
            seen[race] = True
            if have[pos]:
                first[race] = pos
    return first


def _directions(y: np.ndarray, fav: np.ndarray) -> np.ndarray:
    out = np.full(len(fav), np.nan)
    ok = fav >= 0
    move = y[fav[ok]]
    out[ok] = np.where(move < 0, 1.0, np.where(move > 0, 0.0, np.nan))
    return out


def _race_directions(base: t6._Data) -> tuple[np.ndarray, np.ndarray]:
    """Every race's day and its favourite's direction (1 shortens, 0 drifts, NaN neither)."""
    k = int(base.race.max()) + 1 if len(base.race) else 0
    idx = np.arange(len(base.race))
    fav = _favourites(base, idx, base.race, k)
    days = np.full(k, np.datetime64("NaT", "D"), dtype="datetime64[D]")
    days[base.race] = base.day
    return days, _directions(base.y, fav)


def _predicted(y_hat: np.ndarray, fav: np.ndarray) -> np.ndarray:
    out = np.full(len(fav), np.nan)
    ok = fav >= 0
    move = y_hat[fav[ok]]
    out[ok] = np.where(move < 0, 1.0, np.where(move > 0, 0.0, 0.5))
    return out


def _direction_metrics(label, ctx: _Context, y_hat: np.ndarray, boot) -> list[FoldMetric]:
    """The favourite's direction: hit rates of the variant and each comparator (v1, v0, rw, the
    base rate) and the variant's paired gains (its hit less the comparator's)."""
    direction = ctx.direction
    ok = np.isfinite(direction)
    n = int(ok.sum())
    if n == 0:
        return []
    preds = {name: _predicted(ctx.y_hats[name], ctx.fav) for name in COMPARATORS}
    rate = ctx.base_rate
    base_pred = 1.0 if rate > 0.5 else 0.0 if rate < 0.5 else 0.5
    preds["base"] = np.full(len(direction), base_pred)
    mine = 1.0 - np.abs(direction - _predicted(y_hat, ctx.fav))
    out = [FoldMetric(label, "fav_dir_hit", float(mine[ok].mean()), None, None, n)]
    for name in DIRECTION_COMPARATORS:
        hit = 1.0 - np.abs(direction - preds[name])
        out.append(FoldMetric(label, f"fav_dir_hit_{name}", float(hit[ok].mean()), None, None, n))
        interval = t6._interval(mine - hit, ctx.target, ok, boot)
        out.append(
            FoldMetric(label, f"fav_dir_gain_vs_{name}", interval.mean, interval.lo, interval.hi, n)
        )
    return [m for m in out if all(v is None or math.isfinite(v) for v in (m.value, m.lo, m.hi))]


def _rmse_gains(label: str, metrics: Sequence[FoldMetric]) -> list[FoldMetric]:
    values = {m.metric: m for m in metrics}
    mine = values.get("rmse_y")
    out = []
    for name in COMPARATORS:
        other = values.get(f"rmse_y_{name}")
        if mine is not None and other is not None:
            gain = other.value - mine.value
            out.append(FoldMetric(label, f"rmse_y_gain_vs_{name}", gain, None, None, mine.n))
    return out


@dataclass
class _Pool:
    """One predictor's per-race scores by fold label, and its squared-error sums."""

    folds: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(self, label: str, ctx: _Context, scores, fav_hit: np.ndarray) -> None:
        race, _ = scores
        self.folds[label] = {
            "races": ctx.target.races,
            "meetings": ctx.target.meetings,
            "kl": race.kl,
            "nll": race.nll,
            "mse": scores[1],
            "fav": fav_hit,
            "sse": float(race.sse.sum()),
            "n": float(race.n.sum()),
        }


def _fav_hits(ctx: _Context, y_hat: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(ctx.direction - _predicted(y_hat, ctx.fav))


# --------------------------------------------------------------------------- the family


def family_spec() -> dict:
    """The family's pre-registered spec, frozen before any day file is read."""
    bands, prior_n = t6._config()
    boot = t6._bootstrap_settings()
    scheme = load_country_scheme(COUNTRY)
    rule = _distance_rule()
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "purpose": (
            "the final Win price predicted at T-6 better than #1050 (owner 2026-12-01: late money "
            "is better; predict the final price from T-6 better), flat races only; an "
            "alternative ln_q_proj at T-6 for #1070, #1025 and #1027"
        ),
        "rows": (
            "#1050's nowcast_t6.day_rows rows of every development JRA-VAN day file, unchanged "
            "(holdout days dropped by file name, never opened; jump races, races without a card "
            "row, one post time or a T-6 Win board left out and counted), with every pack's "
            "columns beside them"
        ),
        "availability": (
            "every board column reads only rows the T-6 history board could read: a row without "
            "a fetch time at its stamp + lag_s and never when stamped inside post_close_min, a "
            "row with a fetch time at that time; the T-6 board read at post - 6 min + lag_s, "
            "under the measured lag file; Quinella and bracket rows within "
            f"{PAIR_WINDOW_MIN:g} minutes of the post"
        ),
        "base": (
            f"#1050's {V1}: HistGradientBoostingRegressor max_depth {DEPTH}, learning_rate "
            f"{RATE:g} on {list(t6.HGB_COLUMNS)} (categorical {[c for c, k in zip(t6.HGB_COLUMNS, t6.HGB_CATEGORICAL, strict=True) if k]}), "  # noqa: E501
            f"max_iter {t6.HGB_MAX_ITER}, n_iter_no_change {t6.HGB_PATIENCE} on the latest "
            f"{t6.VALIDATION_SHARE:g} of the fold's training race days, random_state {t6.SEED}"
        ),
        "packs": {
            PATH: {
                "columns": list(PATH_COLUMNS),
                "points": (
                    "the T-20 board (board_at at post - 20 min + lag_s) and the board at each "
                    "later Win capture's availability up to the T-6 read; minutes are the "
                    "points' availability less the T-6 read; ln q the Win share normalised "
                    "over each point's priced runners"
                ),
                "path_n": "the number of points",
                "path_move_early": (
                    "ln q on the latest point available by T-11 less ln q on the runner's "
                    "first point"
                ),
                "path_slope": "least-squares slope of ln q on the minutes (per minute)",
                "path_vol": "sqrt(sum of squared ln q moves / the minutes they span)",
                "path_last_move": "the ln q move per minute over the last interval",
                "path_accel": "path_last_move less the ln q move per minute of the interval before",
                "path_range": "max less min ln q over the points",
                "path_since_change": (
                    "minutes from the point where the runner's Win price last changed (else its "
                    "first point) to the T-6 read"
                ),
                "path_age": "minutes from the newest point to the T-6 read",
            },
            CROSS_POOL: {
                "columns": list(CROSS_POOL_COLUMNS),
                "features": (
                    "research.cross_pool_mining.cross_pool_features at checkpoint 6 on a panel of "
                    "the T-11 and T-6 history boards (Win, Place, the pool totals; a runner "
                    "without a Win price marked scratched) and the pair boards 't6' (Quinella, "
                    "bracket) and 't11' (Quinella), prefixed xp_"
                ),
                "ages": (
                    "xp_place_age, xp_qn_age, xp_bq_age: minutes from the newest priced row of "
                    "the pool on the T-6 board to the T-6 read"
                ),
            },
            VOLUME: {
                "columns": list(VOLUME_COLUMNS),
                "totals": (
                    "the POOL_TOTAL rows' investment on the T-20 (board_at), T-11 and T-6 "
                    "boards; a missing or non-positive total is NaN, never filled"
                ),
                "vol_win_ln_t6": "ln Win total at T-6",
                "growth": "ln(total T-6 / total T-20) per pool; vol_win_growth_late from T-11",
                "vol_new_share": (
                    "(P6 q6 - P20 q20) / (P6 - P20), Win totals P and normalised Win shares q; "
                    "NaN unless P6 > P20; vol_new_excess = vol_new_share - q6; "
                    "vol_new_share_late the same from T-11"
                ),
            },
            MODEL_VIEW: {
                "columns": list(MODEL_VIEW_COLUMNS),
                "ratio": (
                    f"ln(p / q_k): p the out-of-fold {STACK} export at T-k "
                    f"(features/japan/members/{STACK}-t<k>.parquet, horse_no through "
                    "runners.parquet), q_k the T-k history board's normalised Win share; NaN "
                    "where the export lacks the runner or q_k is undefined; an export row of the "
                    "day's races in-sample for its race or without member_train_end refused"
                ),
            },
            RECENCY: {
                "columns": [],
                "year_trend": "the race day as a decimal year, an input",
                "weights": (
                    "training and validation rows weighted 0.5 ** (years from the row's day to "
                    "the fold's train_end / half-life)"
                ),
                "half_lives_years": list(HALF_LIVES),
                "choice": (
                    "a fold with an earlier scored fold: the half-life whose own out-of-fold "
                    "predictions have the least squared error of y over the earlier folds' test "
                    "rows on or before its train_end; the first fold: the least squared error "
                    "on its own early-stopping validation days; ties to the shorter"
                ),
                "era_term": "era_pre, already #1050's input",
            },
            RACE_TYPE: {
                "columns": list(RACE_TYPE_COLUMNS),
                "rt_race_class": sorted(t6.class_groups()),
                "rt_distance_band": {
                    "edges": [[e, str(label)] for e, label in rule["edges"]],
                    "above": str(rule["above"]),
                },
                "rt_venue": list(venues()),
                "rt_race_no": "the card's race number",
                "rt_post_hour": "the card's post_time_local as a JST hour + minutes / 60",
                "categorical": sorted(categories()),
            },
        },
        "variants": {
            **{p: f"{V1} on #1050's inputs plus the {p} pack's" for p in PACKS},
            ALL: f"{V1} on #1050's inputs plus every pack's (the recency weights included)",
        },
        "bands": [float(b) for b in bands],
        "prior_n": float(prior_n),
        "folds": asdict(scheme),
        "calendar": (
            f"walk_forward over every development day file's day from {PRICE_ERA_START} (#1050's "
            "folds); earlier days train only; each fold fits on the rows with a y of the days on "
            "or before its train_end"
        ),
        "targets": {
            "y": "ln O_final - ln O_T6 on the Win price (#1050's)",
            "fav_direction": (
                "per race, the T-6 favourite among the runners with a y (lowest O_T6, ties to "
                "the lower horse number): 1 when its final price is shorter than at T-6, 0 when "
                "longer, none when equal; predicted 1 for y_hat < 0, 0 for y_hat > 0, 0.5 for "
                "y_hat = 0; scored by the hit rate 1 - |direction - predicted|"
            ),
        },
        "projection": (
            "ln O_hat = ln O_T6 + y_hat; q_proj = 1/O_hat normalised over the race's runners "
            "priced at T-6"
        ),
        "comparators": {
            "v1": f"#1050's {V1} refitted on the same rows and folds (nowcast_t6._fold_results)",
            "v0": "#794's full-era fold nowcast of the same test window (as #1050 scores it)",
            "rw": "the random walk: y_hat = 0",
            "base": (
                "fav_direction only: the majority direction of the training days' favourites "
                "(0.5 when even)"
            ),
        },
        "metrics": {
            "rmse_y": "#1050's; rmse_y_gain_vs_<c>: the comparator's RMSE less the variant's",
            "kl": "#1050's per-race KL(q_final || q_proj); gains comparator less variant",
            "log_loss": "#1050's per-race -ln q_proj of the winner; gains comparator less variant",
            "mse_y": "#1050's per-race mean squared error of y gains",
            "fav_dir": "hit rates; gains: the variant's hit less the comparator's, per race",
            "by_year": (
                "each per-race gain pooled over a year's scored folds: the mean over their races "
                "(the n-weighted mean of the folds' values); RMSE gains from the pooled sums"
            ),
        },
        "bootstrap": {
            "unit": "the meeting (jra:<date>:<venue>, D7)",
            "level": boot["level"],
            "n_boot": boot["n_boot"],
            "seed": boot["seed"],
            "sided": "one-sided",
        },
        "exports": (
            "features/japan/nowcast_t6_v2/<variant>.parquet: race_id, horse_id (runners.parquet), "
            f"horse_no, fold, train_end, y_hat, {EXPORT} (and half_life for {list(WEIGHTED)}) of "
            "every test row of each fitted fold; manifest.json with the spec hash and sha256s"
        ),
        "records": "one per variant x fold, a fold that cannot be fitted or scored a failed one",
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
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan nowcast-t6-v2 "
            "freeze` first; nothing was read"
        )
    return spec_hash


# --------------------------------------------------------------------------- the run


def exports_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "nowcast_t6_v2"


def export_path(variant: str) -> Path:
    return exports_dir() / f"{variant}.parquet"


@dataclass
class RunResult:
    records: int
    statuses: dict[str, Counter]
    exports: dict[str, tuple[Path, int]]
    report_path: Path
    counts: dict[str, Any]
    by_year: dict[str, dict[int, dict[str, float]]]


def _record(*, variant, fold, status, params, builds, git_sha, metrics=()) -> RunRecord:
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant=f"{variant}:{fold}",
        ticket=TICKET,
        git_sha=git_sha,
        data_builds=builds,
        sources=SOURCES,
        fold_scheme=t6._fold_scheme_text(),
        components={
            "model": "models.v0.nowcast_t6_v2._fit",
            "comparator_v1": f"models.v0.nowcast_t6._fit_hgb ({V1}) refit",
            "comparator_v0": "models.v0.nowcast_folds.load_folds(full-era)",
            "comparator_rw": "q_T6",
        },
        params=params,
        metrics=tuple(metrics),
        status=status,
    )


def _fail_all(registry, *, error, params, builds, git_sha) -> None:
    for variant in VARIANTS:
        record = _record(
            variant=variant,
            fold="run",
            status="failed",
            params={**params, "variant": variant, "error": error},
            builds=builds,
            git_sha=git_sha,
        )
        v0_folds._append(registry, record)
    write_summary(registry, summary_dir(COUNTRY))


def _stack_state() -> tuple[dict, dict[str, str]]:
    """The stack exports' presence, writer mark (#1065) and sha256, and their builds."""
    from horsetrack.countries.japan.research.ensemble import export_provenance

    state, builds = {}, {}
    for k in STACK_CHECKPOINTS:
        path = stack_path(k)
        if not path.is_file():
            state[f"t{k}"] = {"present": False}
            continue
        digest = v0_folds.file_digest(path)
        state[f"t{k}"] = {"present": True, "mark": export_provenance(path)}
        builds[f"{STACK}_t{k}"] = f"features/{COUNTRY}/members/{path.name}@{digest[:16]}"
    return state, builds


def run(*, registry: Registry | None = None) -> RunResult:
    """Read, fit, score and export every variant (module docstring). Raises FamilyNotFrozen before
    anything is read; after the check, a failure appends one failed record per variant and is
    re-raised."""
    registry = registry or default_registry(COUNTRY)
    spec_hash = check_frozen(registry)
    git_sha = _git_sha() or "unknown"
    bands, prior_n = t6._config()
    files, held = v0_folds.development_files(v0_folds.FULL_ERA)
    common: dict[str, Any] = {
        "spec_hash": spec_hash,
        "day_files": len(files),
        "holdout_days_skipped": held,
        "half_lives": list(HALF_LIVES),
    }
    digests: dict[str, str] = {}
    stack_builds: dict[str, str] = {}
    try:
        lag = load_board_lag()
        common.update({"lag_s": lag.lag_s, "post_close_min": lag.post_close_min})
        v0 = v0_folds.load_folds(v0_folds.FULL_ERA)
        if not files:
            raise ValueError(f"no {SOURCE} development day files")
        common["stack_export"], stack_builds = _stack_state()
        frames, excluded = [], Counter()
        for day, path in files:
            digests[day] = v0_folds.file_digest(path)
            rows, out = day_rows(path, lag=lag, bands=bands, digest=digests[day])
            excluded.update(out)
            frames.append(_compact(rows))
        rows = pd.concat(frames, ignore_index=True)
        del frames
        common["races_excluded"] = {k: int(excluded[k]) for k in t6.EXCLUDED_KEYS}
        common["jump_races_excluded"] = int(excluded["jump"])
        calendar = [date.fromisoformat(d) for d, _ in files]
        return _fit_score_export(
            rows,
            calendar=calendar,
            v0=v0,
            registry=registry,
            common=common,
            digests=digests,
            stack_builds=stack_builds,
            bands=bands,
            prior_n=prior_n,
            git_sha=git_sha,
            spec_hash=spec_hash,
        )
    except Exception as exc:
        hashed = len(digests) == len(files)
        builds = (
            v0_folds._builds(list(digests), digests)
            if hashed
            else v0_folds.nowcast_store.unhashed_builds(files)
        )
        _fail_all(
            registry,
            error=f"{type(exc).__name__}: {exc}",
            params=common,
            builds={**builds, **t6._store_builds(), **stack_builds},
            git_sha=git_sha,
        )
        raise


def _compact(rows: pd.DataFrame) -> pd.DataFrame:
    out = t6._compact(rows)
    for name in categories():
        out[name] = out[name].astype("category")
    return out


def _coverage(data: _Data) -> dict[str, dict[str, float]]:
    """Per year, the rows and the share of them with each pool's totals and the model view (the
    private report's record of which pools and years carry them)."""
    years = data.base.day.astype("datetime64[Y]").astype(np.int64) + 1970
    columns = (
        "vol_win_ln_t6",
        "vol_win_growth",
        "vol_place_growth",
        "vol_qn_growth",
        "vol_bq_growth",
        *MODEL_VIEW_COLUMNS,
        "xp_qn_implied",
        "xp_bq_implied",
    )
    out = {}
    for year in np.unique(years):
        at = years == year
        entry = {"rows": int(at.sum()), "path_n_mean": float(np.nanmean(data.extra["path_n"][at]))}
        for c in columns:
            entry[c] = float(np.isfinite(data.extra[c][at]).mean())
        out[str(int(year))] = entry
    return out


def _fit_score_export(
    rows,
    *,
    calendar,
    v0,
    registry,
    common,
    digests,
    stack_builds,
    bands,
    prior_n,
    git_sha,
    spec_hash,
) -> RunResult:
    boot = t6._bootstrap_settings()
    data = _prepare(rows, bands)
    del rows
    base = data.base
    folds = t6._fold_windows(calendar)
    if not folds:
        raise ValueError(f"no scored fold on the {SOURCE} development days")
    test_any = np.zeros(len(base.y), dtype=bool)
    for fold in folds:
        test_any |= (base.day >= np.datetime64(fold.test_start, "D")) & (
            base.day <= np.datetime64(fold.test_end, "D")
        )
    horse_ids, winner_keys = t6._runner_table(sorted(set(base.race_id[test_any].tolist())))
    keys = list(zip(base.race_id.tolist(), base.horse_no.tolist(), strict=True))
    winners = np.fromiter(
        (test_any[i] and keys[i] in winner_keys for i in range(len(keys))), dtype=bool
    )
    race_days, race_dirs = _race_directions(base)
    v0_by_start = {f.test_start: f for f in v0.folds}
    store_builds = {**t6._store_builds(), **stack_builds}
    pools = {p: _Pool() for p in (*COMPARATORS, *VARIANTS)}
    contexts: dict[str, _Context] = {}
    fold_params: dict[str, dict] = {}
    fold_builds: dict[str, dict] = {}
    days = sorted(digests)

    for fold in folds:
        label = t6.fold_label(fold.test_start)
        test_idx = np.flatnonzero(
            (base.day >= np.datetime64(fold.test_start, "D"))
            & (base.day <= np.datetime64(fold.test_end, "D"))
        )
        fold_days = [d for d in days if d <= fold.test_end.isoformat()]
        fold_builds[label] = {**v0_folds._builds(fold_days, digests), **store_builds}
        v0_fit = v0_by_start.get(fold.test_start)
        params = {
            **common,
            "fold": label,
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "train_end": fold.train_end.isoformat(),
            "test_rows": int(test_idx.size),
            "v0_fit_id": "" if v0_fit is None or v0_fit.model is None else v0_fit.model.fit_id,
            "v0_train_end": "" if v0_fit is None else v0_fit.train_end.isoformat(),
        }
        ctx = _Context()
        if not test_idx.size:
            ctx.error = f"no test race to score in {label}"
        else:
            ctx.target = target = t6._target(base, test_idx, winners)
            params["test_races"] = len(target.races)
            v1_fit = next(t6._fold_results(base, variant=V1, folds=[fold], prior_n=prior_n))
            if v0_fit is None or v0_fit.model is None:
                ctx.error = f"no v0 full-era fold nowcast for {label}" + (
                    "" if v0_fit is None else f": {v0_fit.error}"
                )
            elif v1_fit.error is not None:
                ctx.error = f"the v1 refit failed: {v1_fit.error}"
            else:
                params["v1_n_iter"] = v1_fit.info.get("n_iter")
                race = base.race[test_idx]
                ctx.y_hats = {
                    "v1": v1_fit.y_hat,
                    "v0": t6._v0_y_hat(v0_fit.model, base.band[test_idx]),
                    "rw": np.zeros(test_idx.size),
                }
                ctx.fav = _favourites(base, test_idx, target.inv, len(target.races))
                ctx.direction = _directions(base.y[test_idx], ctx.fav)
                trained = race_days <= np.datetime64(fold.train_end, "D")
                known = race_dirs[trained & np.isfinite(race_dirs)]
                ctx.base_rate = float(known.mean()) if known.size else 0.5
                params["fav_direction_base_rate"] = ctx.base_rate
                for name, y_hat in ctx.y_hats.items():
                    ln_q = (
                        v1_fit.ln_q
                        if name == "v1"
                        else t6._ln_normalised(race, -(base.ln_o[test_idx] + y_hat))
                    )
                    ctx.scores[name] = t6._race_scores(base, target, y_hat, ln_q)
                    pools[name].add(label, ctx, ctx.scores[name], _fav_hits(ctx, y_hat))
        contexts[label] = ctx
        fold_params[label] = params

    statuses = {v: Counter() for v in VARIANTS}
    exports: dict[str, list[pd.DataFrame]] = {v: [] for v in VARIANTS}
    scored: dict[str, list[FoldMetric]] = {v: [] for v in VARIANTS}
    half_lives: dict[str, dict[str, float]] = {v: {} for v in WEIGHTED}
    records = 0
    for variant in VARIANTS:
        for result in _fold_results(data, variant=variant, folds=folds, half_lives=HALF_LIVES):
            label = result.label
            ctx = contexts[label]
            params = {
                **fold_params[label],
                "variant": variant,
                "train_rows": result.train_rows,
                **result.info,
            }
            metrics: list[FoldMetric] = []
            error = result.error
            if error is None:
                exports[variant].append(_frame(data, result))
                if variant in WEIGHTED:
                    half_lives[variant][label] = float(result.info["half_life"])
                if ctx.error is not None:
                    error = ctx.error
                else:
                    try:
                        mine = t6._race_scores(base, ctx.target, result.y_hat, result.ln_q)
                        metrics = t6._metrics(label, ctx.target, mine, ctx.scores, boot)
                        metrics += _rmse_gains(label, metrics)
                        metrics += _direction_metrics(label, ctx, result.y_hat, boot)
                        pools[variant].add(label, ctx, mine, _fav_hits(ctx, result.y_hat))
                        scored[variant] += metrics
                    except ValueError as exc:
                        error = f"{type(exc).__name__}: {exc}"
            if error is not None:
                params["error"] = error
            status = "scored" if error is None else "failed"
            statuses[variant][status] += 1
            record = _record(
                variant=variant,
                fold=label,
                status=status,
                params=params,
                builds=fold_builds[label],
                git_sha=git_sha,
                metrics=metrics if status == "scored" else (),
            )
            v0_folds._append(registry, record)
            records += 1
    write_summary(registry, summary_dir(COUNTRY))

    by_year = _by_year(scored, {t6.fold_label(f.test_start): f for f in folds})
    written = _write_exports(exports, horse_ids, spec_hash=spec_hash, git_sha=git_sha)
    counts = {
        **{k: v for k, v in common.items() if k != "spec_hash"},
        "rows": int(len(base.y)),
        "rows_with_y": int(np.isfinite(base.y).sum()),
        "folds": len(folds),
    }
    report_path = _write_report(
        pools=pools,
        by_year=by_year,
        statuses=statuses,
        exports=written,
        counts=counts,
        coverage=_coverage(data),
        half_lives=half_lives,
        boot=boot,
        spec_hash=spec_hash,
    )
    return RunResult(records, statuses, written, report_path, counts, by_year)


def _by_year(
    scored: Mapping[str, list[FoldMetric]], folds: Mapping[str, Fold]
) -> dict[str, dict[int, dict[str, float]]]:
    """Per variant and year, each per-race gain pooled over the year's scored folds (the
    n-weighted mean of the folds' values)."""
    out: dict[str, dict[int, dict[str, float]]] = {}
    for variant, metrics in scored.items():
        sums: dict[tuple[int, str], list[float]] = {}
        for m in metrics:
            if "gain" not in m.metric or m.metric.startswith("rmse") or not m.n:
                continue
            slot = sums.setdefault((folds[m.fold].test_start.year, m.metric), [0.0, 0.0])
            slot[0] += m.value * m.n
            slot[1] += m.n
        table: dict[int, dict[str, float]] = {}
        for (year, name), (total, n) in sorted(sums.items()):
            table.setdefault(year, {})[name] = total / n
        out[variant] = table
    return out


def _write_exports(
    exports: Mapping[str, list[pd.DataFrame]], horse_ids: Mapping, *, spec_hash: str, git_sha: str
) -> dict[str, tuple[Path, int]]:
    written: dict[str, tuple[Path, int]] = {}
    manifest: dict[str, Any] = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "spec_hash": spec_hash,
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "column": EXPORT,
        "variants": {},
    }
    for variant, frames in exports.items():
        frame = pd.concat(frames, ignore_index=True) if frames else _empty_oof()
        race_ids = [str(r) for r in frame["race_id"]]
        horses = frame["horse_no"].to_numpy(dtype=np.int64)
        keys = zip(race_ids, horses.tolist(), strict=True)
        columns = {
            "race_id": pa.array(race_ids, pa.string()),
            "horse_id": pa.array([horse_ids.get(k) for k in keys], pa.string()),
            "horse_no": pa.array(horses, pa.int64()),
            "fold": pa.array([str(f) for f in frame["fold"]], pa.string()),
            "train_end": pa.array(list(frame["train_end"]), pa.date32()),
            "y_hat": pa.array(frame["y_hat"].to_numpy(dtype=float), pa.float64()),
            EXPORT: pa.array(frame[EXPORT].to_numpy(dtype=float), pa.float64()),
        }
        if variant in WEIGHTED:
            values = frame["half_life"] if "half_life" in frame else pd.Series(dtype=float)
            columns["half_life"] = pa.array(values.to_numpy(dtype=float), pa.float64())
        table = pa.table(columns)
        path = t6._write_parquet(export_path(variant), table)
        written[variant] = (path, table.num_rows)
        folds = {}
        for label, end in zip(frame["fold"], frame["train_end"], strict=True):
            entry = folds.setdefault(str(label), {"train_end": str(end), "rows": 0})
            entry["rows"] += 1
        manifest["variants"][variant] = {
            "path": str(path),
            "rows": table.num_rows,
            "sha256": v0_folds.file_digest(path),
            "folds": folds,
            "horse_id_missing": int(table["horse_id"].null_count),
        }
        del frame, table
    write_report(
        exports_dir() / "manifest.json", json.dumps(manifest, indent=2) + "\n", sources=SOURCES
    )
    return written


# --------------------------------------------------------------------------- the report


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def _gain_cell(mine: _Pool, other: _Pool, labels: Sequence[str], metric: str, boot) -> str:
    """The pooled paired gain over `labels` (comparator less variant; for fav, variant less
    comparator) with its one-sided bounds."""
    labels = [label for label in labels if label in mine.folds and label in other.folds]
    if not labels:
        return "-"
    races = np.concatenate([mine.folds[label]["races"] for label in labels])
    meetings = np.concatenate([mine.folds[label]["meetings"] for label in labels])
    a = np.concatenate([mine.folds[label][metric] for label in labels])
    b = np.concatenate([other.folds[label][metric] for label in labels])
    diff = a - b if metric == "fav" else b - a
    ok = np.isfinite(diff)
    if not ok.any():
        return "-"
    index = pd.Index(races[ok])
    interval = paired_bootstrap(
        pd.Series(diff[ok], index=index),
        pd.Series(meetings[ok], index=index),
        n_boot=boot["n_boot"],
        level=boot["level"],
        seed=boot["seed"],
    )
    return f"{_fmt(interval.mean, 5)} [{_fmt(interval.lo, 5)}, {_fmt(interval.hi, 5)}]"


def _rmse(pool: _Pool, labels: Sequence[str]) -> float:
    sse = sum(pool.folds[label]["sse"] for label in labels if label in pool.folds)
    n = sum(pool.folds[label]["n"] for label in labels if label in pool.folds)
    return math.sqrt(sse / n) if n else math.nan


def _mean(pool: _Pool, labels: Sequence[str], metric: str) -> float:
    parts = [pool.folds[label][metric] for label in labels if label in pool.folds]
    if not parts:
        return math.nan
    values = np.concatenate(parts)
    return float(np.nanmean(values)) if np.isfinite(values).any() else math.nan


def _write_report(
    *, pools, by_year, statuses, exports, counts, coverage, half_lives, boot, spec_hash
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = paths.reports_dir() / "nowcast-t6-v2" / f"{FAMILY_ID}-{spec_hash[:12]}-{stamp}.md"
    every = sorted({label for pool in pools.values() for label in pool.folds})
    years = sorted({int(label[:4]) for label in every})
    lines = [
        f"# {FAMILY_ID}: the final Win price predicted at T-6, v2 (#{TICKET})",
        "",
        f"Private (JRA-VAN, D21). Spec {spec_hash}. Bootstrap: meeting clusters, "
        f"{boot['n_boot']} replicates, one-sided level {boot['level']}, seed {boot['seed']}. "
        "A KL, log-loss, MSE or RMSE gain is the comparator's value less the variant's; a "
        "favourite-direction gain is the variant's hit rate less the comparator's (positive: the "
        "variant is better).",
        "",
        "## Counts",
        "",
        *[f"- {k}: {v}" for k, v in sorted(counts.items())],
        "",
        "## Records by variant",
        "",
        *[f"- {v}: {dict(sorted(statuses[v].items()))}" for v in VARIANTS],
        "",
        "## Pooled over the scored folds",
        "",
        "| predictor | races | RMSE y | KL | log loss | fav-direction hit |",
        "|---|---|---|---|---|---|",
    ]
    for name in (*COMPARATORS, *VARIANTS):
        pool = pools[name]
        races = sum(len(pool.folds[label]["races"]) for label in pool.folds)
        lines.append(
            f"| {name} | {races} | {_fmt(_rmse(pool, every))} | {_fmt(_mean(pool, every, 'kl'))} "
            f"| {_fmt(_mean(pool, every, 'nll'))} | {_fmt(_mean(pool, every, 'fav'))} |"
        )
    lines += [
        "",
        "### Paired gains over the scored folds [one-sided lo, hi]",
        "",
        "| variant | metric | vs v1 | vs v0 | vs rw | RMSE gain vs v1 | RMSE gain vs v0 |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant in VARIANTS:
        mine = pools[variant]
        for metric in ("kl", "nll", "mse", "fav"):
            cells = [_gain_cell(mine, pools[c], every, metric, boot) for c in COMPARATORS]
            rmse = [
                _fmt(_rmse(pools[c], list(mine.folds)) - _rmse(mine, list(mine.folds)), 5)
                if metric == "kl"
                else ""
                for c in ("v1", "v0")
            ]
            lines.append(f"| {variant} | {metric} | " + " | ".join([*cells, *rmse]) + " |")
    lines += [
        "",
        "## Gains by year (pooled over the year's scored folds) [one-sided lo, hi]",
        "",
        "| variant | year | races | KL vs v1 | KL vs v0 | log loss vs v1 | log loss vs v0 | "
        "RMSE vs v1 | RMSE vs v0 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in VARIANTS:
        mine = pools[variant]
        for year in years:
            labels = [label for label in mine.folds if label.startswith(str(year))]
            if not labels:
                continue
            races = sum(len(mine.folds[label]["races"]) for label in labels)
            cells = [
                _gain_cell(mine, pools[c], labels, metric, boot)
                for metric in ("kl", "nll")
                for c in ("v1", "v0")
            ]
            rmse = [_fmt(_rmse(pools[c], labels) - _rmse(mine, labels), 5) for c in ("v1", "v0")]
            lines.append(f"| {variant} | {year} | {races} | " + " | ".join([*cells, *rmse]) + " |")
    lines += [
        "",
        "## By year, the records' n-weighted gains (RunResult.by_year)",
        "",
    ]
    for variant in VARIANTS:
        for year, table in sorted(by_year.get(variant, {}).items()):
            cells = ", ".join(f"{k} {_fmt(v, 5)}" for k, v in sorted(table.items()))
            lines.append(f"- {variant} {year}: {cells}")
    lines += [
        "",
        "## Half-lives chosen by fold (years)",
        "",
        *[f"- {v}: {dict(sorted(half_lives[v].items()))}" for v in WEIGHTED],
        "",
        "## Coverage by year (share of rows with the column; the totals by pool, the model view)",
        "",
    ]
    columns = sorted({c for entry in coverage.values() for c in entry})
    lines += ["| year | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for year, entry in sorted(coverage.items()):
        lines.append(f"| {year} | " + " | ".join(_fmt(entry[c], 3) for c in columns) + " |")
    lines += ["", "## Exports", ""]
    lines += [f"- {v}: {p} ({n} rows)" for v, (p, n) in exports.items()]
    lines += ["", "Nothing is adopted or rejected (D19).", ""]
    return write_report(path, "\n".join(lines), sources=SOURCES)


# --------------------------------------------------------------------------- the command

nowcast_t6_v2_app = typer.Typer(
    no_args_is_help=True,
    help="#1091: the final Win price predicted at T-6 from #1050's inputs plus the new packs.",
)


@nowcast_t6_v2_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    try:
        spec_hash = freeze()
    except (FamilyAlreadyFrozen, ValueError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {FAMILY_ID} {spec_hash}")


@nowcast_t6_v2_app.command("run")
def run_command() -> None:
    """Fit and score every variant per fold on the development day files, one record per variant
    x fold, the out-of-fold exports and the private report; `freeze` first."""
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
