"""#1050: the final Win price predicted at T-6 from the board, the T-11 move and the race type, flat
races only (epic #1022): `horsetrack japan nowcast-t6 freeze|run`.

Features (`features(board_t11, board_t6, card)`, pure): one row per runner priced on the T-6 board's
Win pool, with ln O_T6 and its band (nowcast_v0.yaml's cut points, `nowcast.band_of`); the move
m = ln q(T-6) - ln q(T-11), each q = 1/O normalised over the runners priced on its own board's Win
pool (a runner scratched between the boards stays in T-11's sum), NaN for a runner unpriced at T-11
and for every runner without a T-11 board; m's rank in the race (1 = the largest m, ties to the
lower horse number; NaN without m); the card's race_class grouped by config/race_types.yaml's
`class_group` ({DEBUT}, {MAIDEN}, {C1}, {C2}, {C3}, {OP, L}, {G1, G2, G3}), the card's surface, and
the field band of the runners priced on the T-6 Win board (<= 10, 11-14, 15-18). A missing card
value labels `unknown`. `nowcast_t6_live` gives the same columns from the day's logged boards
(display-only); a jump card gives no row.

Rows (`day_rows(path, *, lag, bands)`): one JRA-VAN day file read as `nowcast_folds.day_stats`
reads it (WIN and PLACE rows, column-scoped; the boards T-11 and T-6 at their real ages through
`board.snapshot.history_checkpoint` under the lag file; the final: each combination's latest row),
the card from the store's `races.parquet`. One row per flat runner priced on the T-6 Win board, with
y = ln O_final - ln O_T6 (NaN for a runner without a final price: it is predicted and in its race's
q_proj, never trained or scored on y). Jump races (card surface "jump"), races without a card row,
races without one post time and races without a T-6 Win board are left out and counted. The
board-derived columns are cached under `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_pairs/`,
keyed by the file's sha256, the lag and the rule, so a second run reads no day file again.

Variants (`VARIANTS`), each fitted per walk-forward fold at its embargoed train_end (the japan
scheme over the calendar days from PRICE_ERA_START; earlier days train only, full era), on the rows
with a y of the days on or before train_end:
- `band-cells` (BASELINE): v0's drift refit on flat races, `nowcast_folds.fit_fold`'s WIN T-6 cell
  maths from the sums: per band mu = n ybar / (n + prior_n), pre-2014 moves less the era term;
- `ridge`: least squares with an unpenalised intercept and penalty RIDGE_ALPHA on band, m (0 when
  missing, with a missing flag), m x band, class group, surface, field band, m x class group and the
  pre-2014 indicator, all one-hot;
- `hgb-d<depth>-lr<rate>`: scikit-learn's HistGradientBoostingRegressor (squared error) on
  ln O_T6, m, m's rank, class group, surface and field band (categorical) and the pre-2014
  indicator, early-stopped on the latest tenth of the fold's training race days (never a random
  split), the early-stopped model predicting without a refit.
ln O_hat = ln O_T6 + y_hat; q_proj = 1/O_hat normalised over the race's runners priced at T-6.

Scoring (`run`), per fold on its test days, every variant against v0's full-era fold nowcast at
T-6 (#794, `nowcast_folds.load_folds`) and the random walk (q_T6), paired by race with the meeting
bootstrap (D7, one-sided): the RMSE of y over the runners with a final price, KL(q_final || q_proj)
per race (q_final over the runners priced at T-6 and the final), and the log loss of q_proj against
the winner (`runners.parquet` finish_pos 1). One registry record per variant x fold, a fold that
cannot be fitted or scored a failed one; per variant the out-of-fold export
`$HORSETRACK_DATA_DIR/features/japan/nowcast_t6/<variant>.parquet` (race_id, horse_id, horse_no,
fold, train_end, y_hat, ln_q_proj_t6v1) and its manifest; a private report through `write_report`
with the pooled gains and the descriptive split table. The family's spec is frozen by `freeze`
(no day file read); `run` refuses before it reads a day file or the store unless the family is
frozen with exactly that spec. Holdout days are dropped by file name, never opened (D14).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from sklearn.ensemble import HistGradientBoostingRegressor

from horsetrack.core import config, env, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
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
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.board.snapshot import (
    BoardLag,
    RaceBoard,
    history_checkpoint,
    load_board_lag,
)
from horsetrack.countries.japan.models.v0 import nowcast_folds as v0_folds
from horsetrack.countries.japan.models.v0.nowcast import (
    CONFIG_STEM,
    PLACE,
    WIN,
    HoldoutDayError,
    NowcastV0,
)
from horsetrack.countries.japan.models.v0.ordering import _git_sha
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START
from horsetrack.countries.japan.odds_log import POOL_TOTAL

COUNTRY = "japan"
TICKET = 1050
FAMILY_ID = "japan-nowcast-t6-v1"
HYPOTHESIS_ID = "E19"  # the nowcast hypothesis, as #794's fold fits record it
SOURCE = "jravan"
SOURCES = (SOURCE,)
T11, T6 = 11, 6  # the history boards' real ages, minutes from stamp to post
JUMP = "jump"  # the card surface of a jump race (jravan races.surface)
UNKNOWN = "unknown"
SURFACES = ("turf", "dirt")
FIELD_EDGES = ((10, "le10"), (14, "11-14"))  # runners priced on the T-6 Win board
FIELD_ABOVE = "15-18"
FIELD_LABELS = (*(label for _, label in FIELD_EDGES), FIELD_ABOVE)
FEATURES = ("horse_no", "ln_o_t6", "band", "m", "m_rank", "class_group", "surface", "field_band")
ROW_COLUMNS = ("race_id", "horse_no", "y", *FEATURES[1:])
EXPORT = "ln_q_proj_t6v1"
BASELINE = "band-cells"
RIDGE = "ridge"
HGB_GRID = {f"hgb-d{d}-lr{r:g}": (d, r) for d in (3, 5) for r in (0.05, 0.1)}
VARIANTS = (BASELINE, RIDGE, *HGB_GRID)
RIDGE_ALPHA = 1.0
RIDGE_CHUNK = 250_000
HGB_MAX_ITER = 200
HGB_PATIENCE = 10  # scikit-learn's default n_iter_no_change, on the validation loss
VALIDATION_SHARE = 0.1  # the latest tenth of a fold's training race days validate (at least one)
SEED = 1050  # the boosting's random_state (binning subsample) and the bootstrap's seed
CACHE_RULE = "nowcast-t6-day-rows-v1"  # bump when the row rule changes: old caches go stale
COMPARATORS = ("v0", "rw")
SPLITS = ("class_group", "surface", "field_band", "m_sign")
M_SIGNS = ("up", "down", "level", "none")
EXCLUDED_KEYS = ("jump", "no_card", "untimed", "no_t6_board")


class FamilyNotFrozen(RuntimeError):
    """The family is not frozen with this module's spec: `freeze` first; nothing was read."""


# --------------------------------------------------------------------------- configuration


def _config() -> tuple[tuple[float, ...], float]:
    cfg = config.load_country_yaml(COUNTRY, CONFIG_STEM)
    return tuple(float(b) for b in cfg["bands"]), float(cfg["prior_n"])


def _bands(bands: Sequence[float] | None) -> tuple[float, ...]:
    return _config()[0] if bands is None else tuple(float(b) for b in bands)


@cache
def class_groups() -> dict[str, str]:
    """config/race_types.yaml's race_class -> class group (#1023's grouping)."""
    mapping = config.load_country_yaml(COUNTRY, "race_types")["class_group"]
    return {str(k): str(v) for k, v in mapping.items()}


def class_labels() -> tuple[str, ...]:
    return (*sorted(set(class_groups().values())), UNKNOWN)


def _bootstrap_settings() -> dict[str, Any]:
    boot = config.load_country_yaml(COUNTRY, "scoring")["bootstrap"]
    return {"n_boot": int(boot["n_boot"]), "level": float(boot["level"]), "seed": SEED}


# --------------------------------------------------------------------------- features


def _text(value: object) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    text = str(value).strip()
    return text or None


def race_labels(card: Mapping[str, object], field_size: int) -> dict[str, str]:
    """The race's class group, surface and field band (module docstring)."""
    race_class = _text(card.get("race_class"))
    field_band = FIELD_ABOVE
    for edge, label in FIELD_EDGES:
        if field_size <= edge:
            field_band = label
            break
    return {
        "class_group": class_groups().get(race_class, UNKNOWN) if race_class else UNKNOWN,
        "surface": _text(card.get("surface")) or UNKNOWN,
        "field_band": field_band,
    }


def _priced(board: RaceBoard | None) -> dict[int, float]:
    """The board's Win prices that are finite and positive, by horse number."""
    if board is None:
        return {}
    out = {}
    for horse, odds in board.win.items():
        try:
            value = float(odds)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            out[int(horse)] = value
    return out


def _ln_shares(prices: Mapping[int, float]) -> dict[int, float]:
    """ln q, q = 1/O normalised over `prices` (summed in horse order)."""
    total = sum(1.0 / prices[h] for h in sorted(prices))
    return {h: math.log((1.0 / prices[h]) / total) for h in sorted(prices)}


def _board_columns(board_t11: RaceBoard | None, board_t6: RaceBoard) -> dict[str, list]:
    """The board-derived columns of the runners priced on the T-6 Win board, in horse order."""
    o6 = _priced(board_t6)
    horses = sorted(o6)
    ln6 = _ln_shares(o6) if o6 else {}
    o11 = _priced(board_t11)
    ln11 = _ln_shares(o11) if o11 else {}
    m = [ln6[h] - ln11[h] if h in ln11 else math.nan for h in horses]
    order = sorted((i for i in range(len(horses)) if not math.isnan(m[i])), key=lambda i: -m[i])
    rank = [math.nan] * len(horses)
    for position, i in enumerate(order):
        rank[i] = float(position + 1)
    return {
        "horse_no": horses,
        "o_t6": [o6[h] for h in horses],
        "ln_o_t6": [math.log(o6[h]) for h in horses],
        "m": m,
        "m_rank": rank,
    }


def _band_array(odds: np.ndarray, bands: Sequence[float]) -> np.ndarray:
    """`nowcast.band_of` of each price: the number of cut points at or below it."""
    return np.searchsorted(np.asarray(bands, dtype=float), odds, side="right").astype(np.int64)


def _empty_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "horse_no": pd.Series(dtype="int64"),
            "ln_o_t6": pd.Series(dtype="float64"),
            "band": pd.Series(dtype="int64"),
            "m": pd.Series(dtype="float64"),
            "m_rank": pd.Series(dtype="float64"),
            "class_group": pd.Series(dtype=object),
            "surface": pd.Series(dtype=object),
            "field_band": pd.Series(dtype=object),
        }
    )


def features(
    board_t11: RaceBoard | None,
    board_t6: RaceBoard,
    card: Mapping[str, object],
    *,
    bands: Sequence[float] | None = None,
) -> pd.DataFrame:
    """One row per runner priced on `board_t6`'s Win pool (module docstring); pure."""
    bands = _bands(bands)
    columns = _board_columns(board_t11, board_t6)
    n = len(columns["horse_no"])
    if n == 0:
        return _empty_features()
    labels = race_labels(card, n)
    return pd.DataFrame(
        {
            "horse_no": np.asarray(columns["horse_no"], dtype=np.int64),
            "ln_o_t6": np.asarray(columns["ln_o_t6"], dtype=float),
            "band": _band_array(np.asarray(columns["o_t6"], dtype=float), bands),
            "m": np.asarray(columns["m"], dtype=float),
            "m_rank": np.asarray(columns["m_rank"], dtype=float),
            **{name: np.full(n, value, dtype=object) for name, value in labels.items()},
        }
    )


def nowcast_t6_live(
    board_t11: RaceBoard | None,
    board_t6: RaceBoard,
    card: Mapping[str, object],
    *,
    bands: Sequence[float] | None = None,
) -> pd.DataFrame:
    """The features from the day's logged T-11 and T-6 boards (display-only); a jump card (surface
    "jump") gives no row: the model is flat only."""
    if _text(card.get("surface")) == JUMP:
        return _empty_features()
    return features(board_t11, board_t6, card, bands=bands)


# --------------------------------------------------------------------------- one day file


def pairs_dir() -> Path:
    """The day rows' cache, beside #794's `features/japan/nowcast_stats/`."""
    return paths.data_dir() / "features" / COUNTRY / "nowcast_t6_pairs"


_CACHE_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("horse_no", pa.int64()),
        ("o_t6", pa.float64()),
        ("ln_o_t6", pa.float64()),
        ("m", pa.float64()),
        ("m_rank", pa.float64()),
        ("y", pa.float64()),
    ]
)


def _day_boards(path: Path, *, lag: BoardLag) -> tuple[dict[str, list], dict[str, str]]:
    """The board columns and y of every runner priced on a race's T-6 Win board, and each race's
    status: "ok", "untimed" (no single post time) or "no_t6_board"."""
    pools = [("pool", "in", [WIN, PLACE])]
    table = pq.read_table(path, columns=v0_folds.READ_COLUMNS, filters=pools)
    frame = table.to_pandas()
    del table
    pa.default_memory_pool().release_unused()
    races = sorted({str(r) for r in frame["race_id"].dropna().unique()})
    frame = frame[frame["combination"] != POOL_TOTAL]  # totals put no price on a board
    posts = v0_folds._post_times(frame)
    timed = {str(r) for r in posts.index}
    frame = frame[frame["race_id"].isin(posts.index)].reset_index(drop=True)
    finals: dict = {}
    boards: dict[int, dict[str, RaceBoard | None]] = {T11: {}, T6: {}}
    if not frame.empty:
        finals = v0_folds._finals(frame[frame["pool"] == WIN])
        post = frame["race_id"].map(posts)
        for age in (T11, T6):
            for race_id, rows in v0_folds._checkpoint_rows(frame, post, age=age, lag=lag).items():
                post_utc = pd.Timestamp(posts[race_id]).to_pydatetime()
                boards[age][race_id] = history_checkpoint(
                    rows, race_id, post_utc=post_utc, k=age, lag=lag
                )
    del frame
    out: dict[str, list] = {name: [] for name in _CACHE_SCHEMA.names}
    status: dict[str, str] = {}
    for race_id in races:
        if race_id not in timed:
            status[race_id] = "untimed"
            continue
        board_t6 = boards[T6].get(race_id)
        columns = _board_columns(boards[T11].get(race_id), board_t6) if board_t6 else None
        if not columns or not columns["horse_no"]:
            status[race_id] = "no_t6_board"
            continue
        status[race_id] = "ok"
        final = finals.get((race_id, WIN), {})
        for i, horse in enumerate(columns["horse_no"]):
            odds_final = final.get(horse)
            out["race_id"].append(race_id)
            for name in ("horse_no", "o_t6", "ln_o_t6", "m", "m_rank"):
                out[name].append(columns[name][i])
            out["y"].append(
                math.log(odds_final) - math.log(columns["o_t6"][i])
                if odds_final is not None and odds_final > 0
                else math.nan
            )
    return out, status


def _write_parquet(target: Path, table: pa.Table) -> Path:
    """Write atomically under the data directory (never inside the repository: JRA-VAN)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_inside(target.parent, env.repo_root()):
        raise LicensedOutputInRepo(f"{target} is inside the repository and is built on {SOURCES}")
    tmp = target.with_name(f".{target.name}.tmp")
    pq.write_table(table, tmp)
    tmp.replace(target)
    return target


def _cached_day(path: Path, *, lag: BoardLag, digest: str | None) -> tuple[pd.DataFrame, dict]:
    """The day's board rows and race statuses: computed and cached on a miss, read on a hit."""
    key = {
        "rule": CACHE_RULE,
        "file_sha256": digest or v0_folds.file_digest(path),
        "lag_s": int(lag.lag_s),
        "post_close_min": int(lag.post_close_min),
    }
    name = hashlib.sha256(_canonical(key).encode("ascii")).hexdigest()[:16]
    target = pairs_dir() / f"{path.stem}-{name}.parquet"
    if target.is_file():
        try:
            table = pq.read_table(target)
            meta = json.loads((table.schema.metadata or {})[b"nowcast_t6"])
            if meta.get("key") == key:
                return table.to_pandas(), dict(meta["status"])
        except (OSError, ValueError, KeyError, pa.ArrowException):
            pass  # unreadable or stale: computed again below
    columns, status = _day_boards(path, lag=lag)
    meta = {"key": key, "day": path.stem, "status": status}
    table = pa.table(columns, schema=_CACHE_SCHEMA).replace_schema_metadata(
        {b"nowcast_t6": json.dumps(meta).encode("utf-8")}
    )
    _write_parquet(target, table)
    return table.to_pandas(), status


def _card_tables_stamp(path: Path) -> tuple:
    st = path.stat()
    return str(path), st.st_mtime_ns, st.st_size


@lru_cache(maxsize=2)
def _read_cards(path: str, mtime_ns: int, size: int) -> dict[str, tuple[str | None, str | None]]:
    """race_id -> (race_class, surface) of the store's races table; the stamp keys the cache."""
    table = pq.read_table(path, columns=["race_id", "race_class", "surface"])
    ids = table["race_id"].to_pylist()
    classes = table["race_class"].to_pylist()
    surfaces = table["surface"].to_pylist()
    return {str(r): (c, s) for r, c, s in zip(ids, classes, surfaces, strict=True) if r is not None}


def _cards(store: Path) -> dict[str, tuple[str | None, str | None]]:
    return _read_cards(*_card_tables_stamp(store / "races.parquet"))


def _refuse_holdout(path: Path) -> None:
    try:
        day = date.fromisoformat(path.stem)
    except ValueError:
        return
    if is_holdout_day(COUNTRY, day):
        raise HoldoutDayError(f"{day.isoformat()} is a {COUNTRY} holdout day (D14)")


def day_rows(
    path: Path | str,
    *,
    lag: BoardLag,
    bands: Sequence[float],
    digest: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One day file's rows (module docstring) and the races left out by reason (`jump`,
    `no_card`, `untimed`, `no_t6_board`). Raises HoldoutDayError for a holdout day's file before
    it is opened."""
    path = Path(path)
    _refuse_holdout(path)
    frame, status = _cached_day(path, lag=lag, digest=digest)
    cards = _cards(path.parent.parent)
    excluded = dict.fromkeys(EXCLUDED_KEYS, 0)
    labels: dict[str, dict[str, str]] = {}
    for race_id, state in sorted(status.items()):
        card = cards.get(race_id)
        if card is None:
            excluded["no_card"] += 1
        elif _text(card[1]) == JUMP:
            excluded["jump"] += 1
        elif state != "ok":
            excluded[state] += 1
        else:
            labels[race_id] = {"race_class": card[0], "surface": card[1]}
    race_ids = frame["race_id"].to_numpy(dtype=object)
    keep = np.fromiter((r in labels for r in race_ids), dtype=bool, count=len(race_ids))
    frame = frame.loc[keep].reset_index(drop=True)
    race_ids = race_ids[keep]
    sizes = Counter(race_ids.tolist())
    per_race = {r: race_labels(labels[r], sizes[r]) for r in sizes}
    rows = pd.DataFrame(
        {
            "race_id": race_ids,
            "horse_no": frame["horse_no"].to_numpy(dtype=np.int64),
            "y": frame["y"].to_numpy(dtype=float),
            "ln_o_t6": frame["ln_o_t6"].to_numpy(dtype=float),
            "band": _band_array(frame["o_t6"].to_numpy(dtype=float), bands),
            "m": frame["m"].to_numpy(dtype=float),
            "m_rank": frame["m_rank"].to_numpy(dtype=float),
            **{
                name: np.array([per_race[r][name] for r in race_ids], dtype=object)
                for name in ("class_group", "surface", "field_band")
            },
        }
    )
    return rows, excluded


# --------------------------------------------------------------------------- the folds


def fold_label(test_start: date) -> str:
    return v0_folds.fold_label(test_start)


@dataclass
class _Data:
    """The rows as arrays, once per call."""

    race_id: np.ndarray  # object, per row
    race: np.ndarray  # race codes
    day: np.ndarray  # datetime64[D]
    horse_no: np.ndarray
    y: np.ndarray
    ln_o: np.ndarray
    band: np.ndarray
    m: np.ndarray
    m_rank: np.ndarray
    class_code: np.ndarray  # -1 unknown
    surface_code: np.ndarray
    field_code: np.ndarray
    pre: np.ndarray  # a pre-2014 day (D10 as amended: the era term)
    bands: tuple[float, ...]
    _stats: dict | None = None

    @property
    def n_bands(self) -> int:
        return len(self.bands) + 1

    def subset_stats(self) -> dict[str, v0_folds.DayStats]:
        """Per day, the (WIN, 6, band) and (WIN, 6) sums of the rows with a y (day_stats' form)."""
        if self._stats is None:
            self._stats = _day_band_stats(self)
        return self._stats


def _codes(series: pd.Series, labels: Sequence[str]) -> np.ndarray:
    return np.asarray(pd.Categorical(series, categories=list(labels)).codes, dtype=np.int64)


def _prepare(rows: pd.DataFrame, bands: Sequence[float]) -> _Data:
    race, uniques = pd.factorize(rows["race_id"])
    names = np.array([str(u) for u in uniques], dtype=object)
    days = np.array([str(u).split(":")[1] for u in names], dtype="datetime64[D]")
    day = days[race] if len(race) else np.array([], dtype="datetime64[D]")
    return _Data(
        race_id=names[race] if len(race) else np.array([], dtype=object),
        race=race.astype(np.int64),
        day=day,
        horse_no=rows["horse_no"].to_numpy(dtype=np.int64),
        y=rows["y"].to_numpy(dtype=float, na_value=np.nan),
        ln_o=rows["ln_o_t6"].to_numpy(dtype=float, na_value=np.nan),
        band=rows["band"].to_numpy(dtype=np.int64),
        m=rows["m"].to_numpy(dtype=float, na_value=np.nan),
        m_rank=rows["m_rank"].to_numpy(dtype=float, na_value=np.nan),
        class_code=_codes(rows["class_group"], class_labels()),
        surface_code=_codes(rows["surface"], SURFACES),
        field_code=_codes(rows["field_band"], FIELD_LABELS),
        pre=day < np.datetime64(PRICE_ERA_START, "D"),
        bands=tuple(float(b) for b in bands),
    )


def _day_band_stats(data: _Data) -> dict[str, v0_folds.DayStats]:
    have = np.isfinite(data.y)
    if not have.any():
        return {}
    n_bands = data.n_bands
    days, day_idx = np.unique(data.day[have], return_inverse=True)
    band = data.band[have]
    y = data.y[have]
    k = len(days) * n_bands
    key = day_idx * n_bands + band
    n = np.bincount(key, minlength=k)
    s1 = np.bincount(key, weights=y, minlength=k)
    s2 = np.bincount(key, weights=y * y, minlength=k)
    out = {}
    for i, day in enumerate(days):
        cells, total = {}, [0, 0.0, 0.0]
        for b in range(n_bands):
            j = i * n_bands + b
            if n[j]:
                cells[(WIN, T6, b)] = v0_folds.Sums(int(n[j]), float(s1[j]), float(s2[j]))
                total = [total[0] + int(n[j]), total[1] + float(s1[j]), total[2] + float(s2[j])]
        out[str(day)] = v0_folds.DayStats(cells, {(WIN, T6): v0_folds.Sums(*total)}, data.bands)
    return out


def _fold_windows(calendar: Sequence) -> list[Fold]:
    """The japan scheme's walk-forward folds over the calendar days from PRICE_ERA_START."""
    days = sorted({pd.Timestamp(d).date() for d in calendar})
    scored = [d for d in days if d >= PRICE_ERA_START]
    if not scored:
        return []
    return walk_forward(scored, scheme=load_country_scheme(COUNTRY))


def _cells_mu(
    stats: Mapping[str, v0_folds.DayStats], *, train_end: date, prior_n: float
) -> tuple[dict[int, float], float]:
    """`fit_fold`'s WIN T-6 cell mu per band from the day sums on or before `train_end`, and the
    era term used."""
    end = train_end.isoformat()
    used = {d: s for d, s in stats.items() if d <= end}
    if not used:
        raise ValueError(f"no flat runner with a final price on the training days to {end}")
    offsets, unidentified = v0_folds._era_terms(used, train_end=train_end)
    if (WIN, T6) in unidentified:
        raise v0_folds.EraTermUnidentified(v0_folds._unidentified_text((WIN, T6)))
    delta = offsets.get((WIN, T6), 0.0)
    cells_acc: dict[tuple, list] = {}
    totals_acc: dict[tuple, list] = {}
    for day in sorted(used):
        shift = delta if v0_folds._is_pre_era(day) else 0.0
        for table, acc in ((used[day].cells, cells_acc), (used[day].totals, totals_acc)):
            for key, (n, s1, s2) in table.items():
                if int(n):
                    v0_folds._add(acc, key, int(n), float(s1), float(s2), shift)
    cells, _ = v0_folds._shrunk(cells_acc, totals_acc, prior_n)
    return {int(band): cell.mu for (_, _, band), cell in cells.items()}, float(delta)


def _onehot(codes: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(codes), k))
    ok = (codes >= 0) & (codes < k)
    out[np.flatnonzero(ok), codes[ok]] = 1.0
    return out


def _ridge_design(data: _Data, idx: np.ndarray) -> np.ndarray:
    """Intercept, band, m (0 when missing) and its missing flag, m x band, class group, surface,
    field band, m x class group and the pre-2014 indicator."""
    m = data.m[idx]
    missing = np.isnan(m)
    m0 = np.where(missing, 0.0, m)
    band = _onehot(data.band[idx], data.n_bands)
    group = _onehot(data.class_code[idx], len(class_labels()))
    return np.column_stack(
        [
            np.ones(len(idx)),
            band,
            m0,
            missing.astype(float),
            band * m0[:, None],
            group,
            _onehot(data.surface_code[idx], len(SURFACES)),
            _onehot(data.field_code[idx], len(FIELD_LABELS)),
            group * m0[:, None],
            data.pre[idx].astype(float),
        ]
    )


def _fit_ridge(data: _Data, train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, dict]:
    idx = np.flatnonzero(train)
    width = _ridge_design(data, idx[:1]).shape[1]
    gram, moment = np.zeros((width, width)), np.zeros(width)
    for start in range(0, len(idx), RIDGE_CHUNK):
        part = idx[start : start + RIDGE_CHUNK]
        x = _ridge_design(data, part)
        gram += x.T @ x
        moment += x.T @ data.y[part]
    penalty = RIDGE_ALPHA * np.eye(width)
    penalty[0, 0] = 0.0  # the intercept is not penalised
    beta = np.linalg.solve(gram + penalty, moment)
    test_idx = np.flatnonzero(test)
    y_hat = np.concatenate(
        [
            _ridge_design(data, test_idx[s : s + RIDGE_CHUNK]) @ beta
            for s in range(0, len(test_idx), RIDGE_CHUNK)
        ]
        or [np.array([])]
    )
    return y_hat, {"alpha": RIDGE_ALPHA, "columns": int(width)}


HGB_COLUMNS = ("ln_o_t6", "m", "m_rank", "class_group", "surface", "field_band", "era_pre")
HGB_CATEGORICAL = [False, False, False, True, True, True, False]


def _hgb_matrix(data: _Data, idx: np.ndarray) -> np.ndarray:
    def coded(codes: np.ndarray) -> np.ndarray:
        return np.where(codes >= 0, codes, np.nan).astype(float)

    return np.column_stack(
        [
            data.ln_o[idx],
            data.m[idx],
            data.m_rank[idx],
            coded(data.class_code[idx]),
            coded(data.surface_code[idx]),
            coded(data.field_code[idx]),
            data.pre[idx].astype(float),
        ]
    )


def _inner_split(data: _Data, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """The training rows split by race day: the earlier days fit, the latest VALIDATION_SHARE of
    them (at least one) validate."""
    days = np.unique(data.day[train])
    if len(days) < 2:
        raise ValueError(f"{len(days)} training race day(s): no early-stopping split")
    n_val = min(len(days) - 1, max(1, round(VALIDATION_SHARE * len(days))))
    val = train & np.isin(data.day, days[-n_val:])
    return train & ~val, val, n_val


def _fit_hgb(
    data: _Data, train: np.ndarray, test: np.ndarray, *, depth: int, rate: float
) -> tuple[np.ndarray, dict]:
    fit, val, n_val = _inner_split(data, train)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=depth,
        learning_rate=rate,
        max_iter=HGB_MAX_ITER,
        early_stopping=True,
        n_iter_no_change=HGB_PATIENCE,
        random_state=SEED,
        categorical_features=HGB_CATEGORICAL,
    )
    fit_idx, val_idx = np.flatnonzero(fit), np.flatnonzero(val)
    model.fit(
        _hgb_matrix(data, fit_idx),
        data.y[fit_idx],
        X_val=_hgb_matrix(data, val_idx),
        y_val=data.y[val_idx],
    )
    y_hat = np.asarray(model.predict(_hgb_matrix(data, np.flatnonzero(test))), dtype=float)
    info = {"n_iter": int(model.n_iter_), "validation_days": int(n_val)}
    del model
    return y_hat, info


def _ln_normalised(race: np.ndarray, x: np.ndarray) -> np.ndarray:
    """x - ln sum exp(x) within each race code."""
    if len(x) == 0:
        return np.array([], dtype=float)
    _, inv = np.unique(race, return_inverse=True)
    k = int(inv.max()) + 1
    top = np.full(k, -np.inf)
    np.maximum.at(top, inv, x)
    total = np.bincount(inv, weights=np.exp(x - top[inv]), minlength=k)
    return x - top[inv] - np.log(total)[inv]


@dataclass
class _FoldResult:
    fold: Fold
    label: str
    test_idx: np.ndarray
    y_hat: np.ndarray | None
    ln_q: np.ndarray | None
    train_rows: int
    info: dict = field(default_factory=dict)
    error: str | None = None


def _fold_results(
    data: _Data,
    *,
    variant: str,
    folds: Sequence[Fold],
    prior_n: float,
) -> Iterator[_FoldResult]:
    """Each fold's out-of-fold prediction of `variant`, or why it has none."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, not {variant!r}")
    have = np.isfinite(data.y)
    for fold in folds:
        end = np.datetime64(fold.train_end, "D")
        start, stop = np.datetime64(fold.test_start, "D"), np.datetime64(fold.test_end, "D")
        train = (data.day <= end) & have
        test = (data.day >= start) & (data.day <= stop)
        test_idx = np.flatnonzero(test)
        label = fold_label(fold.test_start)
        result = _FoldResult(fold, label, test_idx, None, None, int(train.sum()))
        try:
            if not test_idx.size:
                raise ValueError(f"no flat runner priced at T-6 on the test days of {label}")
            if not train.any():
                raise ValueError(
                    f"no flat runner with a final price on the training days to {fold.train_end}"
                )
            if variant == BASELINE:
                mu, delta = _cells_mu(
                    data.subset_stats(), train_end=fold.train_end, prior_n=prior_n
                )
                y_hat = np.array([mu.get(int(b), 0.0) for b in data.band[test_idx]], dtype=float)
                result.info = {"era_delta": delta, "bands_fitted": len(mu)}
            elif variant == RIDGE:
                y_hat, result.info = _fit_ridge(data, train, test)
            else:
                depth, rate = HGB_GRID[variant]
                y_hat, result.info = _fit_hgb(data, train, test, depth=depth, rate=rate)
        except ValueError as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            yield result
            continue
        result.y_hat = y_hat
        result.ln_q = _ln_normalised(data.race[test_idx], -(data.ln_o[test_idx] + y_hat))
        yield result


def _frame(data: _Data, result: _FoldResult) -> pd.DataFrame:
    idx = result.test_idx
    return pd.DataFrame(
        {
            "race_id": data.race_id[idx],
            "horse_no": data.horse_no[idx],
            "fold": np.full(len(idx), result.label, dtype=object),
            "train_end": np.full(len(idx), result.fold.train_end, dtype=object),
            "y_hat": result.y_hat,
            EXPORT: result.ln_q,
        }
    )


def _empty_oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": pd.Series(dtype=object),
            "horse_no": pd.Series(dtype="int64"),
            "fold": pd.Series(dtype=object),
            "train_end": pd.Series(dtype=object),
            "y_hat": pd.Series(dtype="float64"),
            EXPORT: pd.Series(dtype="float64"),
        }
    )


def out_of_fold(
    rows: pd.DataFrame,
    *,
    variant: str,
    bands: Sequence[float],
    prior_n: float,
    calendar: Sequence | None = None,
) -> pd.DataFrame:
    """The variant's out-of-fold predictions on `day_rows`' rows of many days: race_id, horse_no,
    fold, train_end, y_hat and ln_q_proj_t6v1, for every row of a fold's test window. The folds
    are the japan scheme's over `calendar` (default: the rows' days) from PRICE_ERA_START; a fold
    that cannot be fitted has no row."""
    data = _prepare(rows, bands)
    days = calendar if calendar is not None else np.unique(data.day).tolist()
    folds = _fold_windows(days)
    frames = [
        _frame(data, r)
        for r in _fold_results(data, variant=variant, folds=folds, prior_n=prior_n)
        if r.error is None
    ]
    return pd.concat(frames, ignore_index=True) if frames else _empty_oof()


# --------------------------------------------------------------------------- scoring


@dataclass
class _RaceScores:
    """Per test race of one predictor: runners with a y, their squared error sum, KL(q_final ||
    q_proj) and the log loss against the winner (NaN where undefined)."""

    n: np.ndarray
    sse: np.ndarray
    kl: np.ndarray
    nll: np.ndarray


@dataclass
class _FoldTarget:
    """A fold's test rows' target side: races, meetings, labels, q_final and the winners."""

    idx: np.ndarray
    inv: np.ndarray  # race position of each test row
    races: np.ndarray  # race ids
    meetings: np.ndarray
    have: np.ndarray  # rows with a y
    ln_p: np.ndarray  # ln q_final over the race's rows with a y (NaN elsewhere)
    winner: np.ndarray
    labels: dict[str, np.ndarray]  # race-level class_group, surface, field_band codes
    m_sign: np.ndarray  # row-level M_SIGNS index


def _target(data: _Data, idx: np.ndarray, winners: np.ndarray) -> _FoldTarget:
    races_of_rows = data.race[idx]
    _, first, inv = np.unique(races_of_rows, return_index=True, return_inverse=True)
    races = data.race_id[idx][first]
    meetings = np.array([r.rsplit(":", 1)[0] for r in races], dtype=object)
    y = data.y[idx]
    have = np.isfinite(y)
    ln_p = np.full(len(idx), np.nan)
    if have.any():
        ln_p[have] = _ln_normalised(inv[have], -(data.ln_o[idx][have] + y[have]))
    m = data.m[idx]
    sign = np.where(np.isnan(m), 3, np.where(m > 0, 0, np.where(m < 0, 1, 2)))
    return _FoldTarget(
        idx=idx,
        inv=inv,
        races=races,
        meetings=meetings,
        have=have,
        ln_p=ln_p,
        winner=winners[idx],
        labels={
            "class_group": data.class_code[idx][first],
            "surface": data.surface_code[idx][first],
            "field_band": data.field_code[idx][first],
        },
        m_sign=sign,
    )


def _race_scores(data: _Data, target: _FoldTarget, y_hat: np.ndarray, ln_q: np.ndarray):
    k = len(target.races)
    inv, have = target.inv, target.have
    y = data.y[target.idx]
    err = np.where(have, (y - y_hat) ** 2, 0.0)
    n = np.bincount(inv, weights=have.astype(float), minlength=k)
    sse = np.bincount(inv, weights=err, minlength=k)
    p = np.where(have, np.exp(np.where(have, target.ln_p, 0.0)), 0.0)
    contribution = np.where(have, p * (np.where(have, target.ln_p, 0.0) - ln_q), 0.0)
    kl = np.where(n > 0, np.bincount(inv, weights=contribution, minlength=k), np.nan)
    wins = np.bincount(inv, weights=target.winner.astype(float), minlength=k)
    loss = np.bincount(inv, weights=np.where(target.winner, -ln_q, 0.0), minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        nll = np.where(wins > 0, loss / np.maximum(wins, 1.0), np.nan)
        mse = np.where(n > 0, sse / np.maximum(n, 1.0), np.nan)
    return _RaceScores(n, sse, kl, nll), mse


def _interval(diff: np.ndarray, target: _FoldTarget, ok: np.ndarray, boot: Mapping[str, Any]):
    races = pd.Index(target.races[ok])
    return paired_bootstrap(
        pd.Series(diff[ok], index=races),
        pd.Series(target.meetings[ok], index=races),
        n_boot=boot["n_boot"],
        level=boot["level"],
        seed=boot["seed"],
    )


def _metrics(
    label: str,
    target: _FoldTarget,
    mine: tuple[_RaceScores, np.ndarray],
    others: Mapping[str, tuple[_RaceScores, np.ndarray]],
    boot: Mapping[str, Any],
) -> list[FoldMetric]:
    """The fold's metrics of one variant: RMSE, KL and log loss of it and of each comparator, and
    its paired gains over each (comparator less variant, per race; one-sided bounds, D7)."""
    out: list[FoldMetric] = []
    scores, mse = mine
    rows_n = int(scores.n.sum())
    if rows_n == 0:
        raise ValueError(f"no runner with a final price on the test days of {label}")

    def rmse(s: _RaceScores) -> float:
        return math.sqrt(float(s.sse.sum()) / float(s.n.sum()))

    out.append(FoldMetric(label, "rmse_y", rmse(scores), None, None, rows_n))
    for name, (other, _) in others.items():
        out.append(FoldMetric(label, f"rmse_y_{name}", rmse(other), None, None, rows_n))
    for metric, mine_value, of in (
        ("kl", scores.kl, lambda s, m: s.kl),
        ("log_loss", scores.nll, lambda s, m: s.nll),
        ("mse_y", mse, lambda s, m: m),
    ):
        ok = np.isfinite(mine_value)
        for other, other_mse in others.values():
            ok &= np.isfinite(of(other, other_mse))
        n = int(ok.sum())
        if n == 0:
            continue
        if metric != "mse_y":
            out.append(FoldMetric(label, metric, float(mine_value[ok].mean()), None, None, n))
            for name, (other, other_mse) in others.items():
                value = float(of(other, other_mse)[ok].mean())
                out.append(FoldMetric(label, f"{metric}_{name}", value, None, None, n))
        for name, (other, other_mse) in others.items():
            diff = of(other, other_mse) - mine_value
            interval = _interval(diff, target, ok, boot)
            out.append(
                FoldMetric(
                    label, f"{metric}_gain_vs_{name}", interval.mean, interval.lo, interval.hi, n
                )
            )
    return [
        m
        for m in out
        if math.isfinite(m.value) and all(b is None or math.isfinite(b) for b in (m.lo, m.hi))
    ]


@dataclass
class _Pooled:
    """One predictor's per-race scores by fold label (the report's pooled gains, paired with a
    comparator on the folds both scored) and its squared-error sums."""

    folds: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    sse: float = 0.0
    n: float = 0.0


def _split_add(
    splits: dict,
    predictor: str,
    target: _FoldTarget,
    scores: _RaceScores,
    y_hat: np.ndarray,
    data: _Data,
) -> None:
    """Add one predictor's fold to the split sums: race-level labels and the row-level m sign."""
    for dim in ("class_group", "surface", "field_band"):
        codes = target.labels[dim]
        for code in np.unique(codes):
            at = codes == code
            slot = splits.setdefault((dim, int(code), predictor), [0.0] * 6)
            slot[0] += float(scores.n[at].sum())
            slot[1] += float(scores.sse[at].sum())
            kl, nll = scores.kl[at], scores.nll[at]
            slot[2] += float(np.isfinite(kl).sum())
            slot[3] += float(np.nansum(kl))
            slot[4] += float(np.isfinite(nll).sum())
            slot[5] += float(np.nansum(nll))
    y = data.y[target.idx]
    for code in range(len(M_SIGNS)):
        at = (target.m_sign == code) & target.have
        if not at.any():
            continue
        slot = splits.setdefault(("m_sign", code, predictor), [0.0] * 6)
        slot[0] += float(at.sum())
        slot[1] += float(((y[at] - y_hat[at]) ** 2).sum())


# --------------------------------------------------------------------------- the family


def family_spec() -> dict:
    """The family's pre-registered spec, frozen before any day file is read."""
    bands, prior_n = _config()
    boot = _bootstrap_settings()
    scheme = load_country_scheme(COUNTRY)
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "purpose": (
            "the final Win price predicted at T-6 from the board, the T-11 move and the race "
            "type, flat races only (owner 2026-12-01); an alternative ln_q_proj at T-6 for #1025, "
            "#1027 and #1045's v2"
        ),
        "rows": (
            "every development JRA-VAN day file (holdout days dropped by file name, never "
            "opened); one row per flat runner priced on the T-6 Win board; jump races (card "
            "surface jump), races without a card row, without one post time or without a T-6 "
            "Win board left out and counted"
        ),
        "boards": (
            "history_checkpoint T-11 and T-6 under the measured lag file (real ages: the latest "
            "rows stamped at or before post - k outside post_close_min), read from the WIN and "
            "PLACE rows; final: each combination's latest row"
        ),
        "target": (
            "y = ln O_final - ln O_T6 on the Win price; a runner without a final price has no y "
            "(predicted and in its race's q_proj, never trained or scored on y)"
        ),
        "features": {
            "ln_o_t6": "ln O_T6",
            "band": "the number of the bands' cut points at or below O_T6",
            "m": (
                "ln q(T-6) - ln q(T-11), each q = 1/O normalised over its own board's priced Win "
                "runners; NaN unpriced at T-11 or without a T-11 board"
            ),
            "m_rank": "m's rank in the race, 1 = the largest, ties to the lower horse number",
            "class_group": "the card's race_class through class_group below; unknown otherwise",
            "surface": "the card's surface (turf, dirt); unknown otherwise",
            "field_band": "the runners priced on the T-6 Win board, by field_band below",
            "era_pre": f"the race day before {PRICE_ERA_START.isoformat()} (D10 as amended)",
        },
        "class_group": dict(sorted(class_groups().items())),
        "field_band": {"edges": [[e, label] for e, label in FIELD_EDGES], "above": FIELD_ABOVE},
        "bands": [float(b) for b in bands],
        "prior_n": float(prior_n),
        "folds": asdict(scheme),
        "calendar": (
            f"walk_forward over every development day file's day from {PRICE_ERA_START} (the "
            "folds of nowcast_folds.FoldNowcasts full-era); earlier days train only; each fold "
            "fits on the rows with a y of the days on or before its train_end"
        ),
        "variants": {
            BASELINE: (
                "v0's band cells refit on flat races: nowcast_folds.fit_fold's WIN T-6 cell mu "
                "(n ybar / (n + prior_n)), pre-2014 moves less the least-squares era term"
            ),
            RIDGE: (
                "ridge least squares, unpenalised intercept, penalty alpha on one-hot band, m (0 "
                "when missing) and its missing flag, m x band, one-hot class group, surface and "
                "field band, m x class group, era_pre"
            ),
            **{
                name: f"HistGradientBoostingRegressor max_depth {d}, learning_rate {r:g}"
                for name, (d, r) in HGB_GRID.items()
            },
        },
        "ridge": {"alpha": RIDGE_ALPHA},
        "hgb": {
            "loss": "squared_error",
            "features": list(HGB_COLUMNS),
            "categorical": [c for c, cat in zip(HGB_COLUMNS, HGB_CATEGORICAL, strict=True) if cat],
            "max_iter": HGB_MAX_ITER,
            "early_stopping": (
                f"n_iter_no_change {HGB_PATIENCE} on X_val, the latest {VALIDATION_SHARE:g} of "
                "the fold's training race days (at least one; never a random split); the "
                "early-stopped model predicts without a refit"
            ),
            "random_state": SEED,
            "other": "scikit-learn defaults",
        },
        "projection": (
            "ln O_hat = ln O_T6 + y_hat; q_proj = 1/O_hat normalised over the race's runners "
            "priced at T-6 (decision-time information only)"
        ),
        "comparators": {
            "v0": (
                "#794's full-era fold nowcast (nowcast_folds.load_folds('full-era')) of the same "
                "test window: its WIN T-6 cell mu by band, projected the same way"
            ),
            "rw": "the random walk: y_hat = 0, q_proj = q_T6",
        },
        "metrics": {
            "rmse_y": "sqrt of the mean squared error of y over the test runners with a y",
            "kl": (
                "per race KL(q_final || q_proj) over the runners with a y, q_final = 1/O_final "
                "normalised over them; the mean over the races"
            ),
            "log_loss": (
                "per race -ln q_proj of the winner (runners.parquet finish_pos 1; a dead heat's "
                "mean), the mean over the races with a winner on the T-6 board"
            ),
            "gains": (
                "per race the comparator's value less the variant's (KL, log loss, mean squared "
                "error of y): the mean and its one-sided bounds, paired by race"
            ),
        },
        "bootstrap": {
            "unit": "the meeting (jra:<date>:<venue>, D7)",
            "level": boot["level"],
            "n_boot": boot["n_boot"],
            "seed": boot["seed"],
            "sided": "one-sided",
        },
        "split_table": (
            "pooled over the scored folds, per predictor: RMSE of y, mean KL and mean log loss "
            "by class group, surface and field band; RMSE of y by the sign of m (up, down, "
            "level, none)"
        ),
        "exports": (
            "features/japan/nowcast_t6/<variant>.parquet: race_id, horse_id (runners.parquet), "
            "horse_no, fold, train_end, y_hat, ln_q_proj_t6v1 of every test row of each fitted "
            "fold"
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
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan nowcast-t6 freeze` "
            "first; nothing was read"
        )
    return spec_hash


# --------------------------------------------------------------------------- the run


def exports_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "nowcast_t6"


def export_path(variant: str) -> Path:
    return exports_dir() / f"{variant}.parquet"


def _fold_scheme_text() -> str:
    scheme = load_country_scheme(COUNTRY)
    return (
        f"walk_forward {scheme.unit} x{scheme.test_length} {scheme.window}, min_train "
        f"{scheme.min_train}, embargo {scheme.embargo_days} d, over the development days from "
        f"{PRICE_ERA_START.isoformat()} (earlier days train only)"
    )


def _record(*, variant, fold, status, params, builds, git_sha, metrics=()) -> RunRecord:
    fit = {BASELINE: "_cells_mu", RIDGE: "_fit_ridge"}.get(variant, "_fit_hgb")
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant=f"{variant}:{fold}",
        ticket=TICKET,
        git_sha=git_sha,
        data_builds=builds,
        sources=SOURCES,
        fold_scheme=_fold_scheme_text(),
        components={
            "model": f"models.v0.nowcast_t6.{fit}",
            "comparator_v0": "models.v0.nowcast_folds.load_folds(full-era)",
            "comparator_rw": "q_T6",
        },
        params=params,
        metrics=tuple(metrics),
        status=status,
    )


def _store_builds() -> dict[str, str]:
    """The store tables' build: a digest of their names, sizes and times."""
    digest = hashlib.sha256()
    for name in ("races", "runners"):
        path = paths.processed_dir(SOURCE) / f"{name}.parquet"
        try:
            st = path.stat()
            digest.update(f"{name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
        except OSError:
            digest.update(f"{name}:missing\n".encode())
    return {"jravan_store": f"processed/{SOURCE}/races+runners@{digest.hexdigest()[:16]}"}


def _runner_table(race_ids: Sequence[str]) -> tuple[dict, set]:
    """(race_id, horse_no) -> horse_id, and the (race_id, horse_no) of the races' winners."""
    path = paths.processed_dir(SOURCE) / "runners.parquet"
    if not race_ids:
        return {}, set()
    table = pq.read_table(
        path,
        columns=["race_id", "horse_no", "horse_id", "finish_pos"],
        filters=[("race_id", "in", sorted(race_ids))],
    )
    horse_ids, winners = {}, set()
    for race_id, horse_no, horse_id, finish in zip(
        table["race_id"].to_pylist(),
        table["horse_no"].to_pylist(),
        table["horse_id"].to_pylist(),
        table["finish_pos"].to_pylist(),
        strict=True,
    ):
        if race_id is None or horse_no is None:
            continue
        key = (str(race_id), int(horse_no))
        horse_ids[key] = None if horse_id is None else str(horse_id)
        if finish is not None and int(finish) == 1:
            winners.add(key)
    return horse_ids, winners


@dataclass
class RunResult:
    records: int
    statuses: dict[str, Counter]
    exports: dict[str, tuple[Path, int]]
    report_path: Path
    counts: dict[str, Any]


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


def run(*, registry: Registry | None = None) -> RunResult:
    """Read, fit, score and export every variant (module docstring). Raises FamilyNotFrozen before
    anything is read; after the check, a failure appends one failed record per variant and is
    re-raised."""
    registry = registry or default_registry(COUNTRY)
    spec_hash = check_frozen(registry)
    git_sha = _git_sha() or "unknown"
    bands, prior_n = _config()
    files, held = v0_folds.development_files(v0_folds.FULL_ERA)
    common: dict[str, Any] = {
        "spec_hash": spec_hash,
        "bands": list(bands),
        "prior_n": prior_n,
        "day_files": len(files),
        "holdout_days_skipped": held,
    }
    digests: dict[str, str] = {}
    try:
        lag = load_board_lag()
        common.update({"lag_s": lag.lag_s, "post_close_min": lag.post_close_min})
        v0 = v0_folds.load_folds(v0_folds.FULL_ERA)
        if not files:
            raise ValueError(f"no {SOURCE} development day files")
        frames, excluded = [], Counter()
        for day, path in files:
            digests[day] = v0_folds.file_digest(path)
            rows, out = day_rows(path, lag=lag, bands=bands, digest=digests[day])
            excluded.update(out)
            frames.append(_compact(rows))
        rows = pd.concat(frames, ignore_index=True)
        del frames
        common["races_excluded"] = {k: int(excluded[k]) for k in EXCLUDED_KEYS}
        common["jump_races_excluded"] = int(excluded["jump"])
        calendar = [date.fromisoformat(d) for d, _ in files]
        return _fit_score_export(
            rows,
            calendar=calendar,
            v0=v0,
            registry=registry,
            common=common,
            digests=digests,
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
            builds={**builds, **_store_builds()},
            git_sha=git_sha,
        )
        raise


def _compact(rows: pd.DataFrame) -> pd.DataFrame:
    """The day's rows in compact dtypes: categorical labels, small integers."""
    out = rows.copy()
    out["horse_no"] = out["horse_no"].astype(np.int16)
    out["band"] = out["band"].astype(np.int8)
    out["m_rank"] = out["m_rank"].astype(np.float32)
    out["class_group"] = pd.Categorical(out["class_group"], categories=list(class_labels()))
    out["surface"] = pd.Categorical(out["surface"], categories=[*SURFACES, UNKNOWN])
    out["field_band"] = pd.Categorical(out["field_band"], categories=list(FIELD_LABELS))
    return out


def _v0_y_hat(v0_fold: NowcastV0, bands: np.ndarray) -> np.ndarray:
    return np.array([v0_fold.cell(WIN, T6, int(b)).mu for b in bands], dtype=float)


def _fit_score_export(
    rows: pd.DataFrame,
    *,
    calendar,
    v0,
    registry,
    common,
    digests,
    bands,
    prior_n,
    git_sha,
    spec_hash,
) -> RunResult:
    boot = _bootstrap_settings()
    data = _prepare(rows, bands)
    del rows
    folds = _fold_windows(calendar)
    if not folds:
        raise ValueError(f"no scored fold on the {SOURCE} development days")
    test_any = np.zeros(len(data.y), dtype=bool)
    for fold in folds:
        test_any |= (data.day >= np.datetime64(fold.test_start, "D")) & (
            data.day <= np.datetime64(fold.test_end, "D")
        )
    horse_ids, winner_keys = _runner_table(sorted(set(data.race_id[test_any].tolist())))
    keys = list(zip(data.race_id.tolist(), data.horse_no.tolist(), strict=True))
    winners = np.fromiter(
        (test_any[i] and keys[i] in winner_keys for i in range(len(keys))), dtype=bool
    )
    v0_by_start = {f.test_start: f for f in v0.folds}
    store_builds = _store_builds()
    statuses = {v: Counter() for v in VARIANTS}
    exports: dict[str, list[pd.DataFrame]] = {v: [] for v in VARIANTS}
    pooled = {p: _Pooled() for p in (*VARIANTS, *COMPARATORS)}
    splits: dict = {}
    per_fold: list[dict] = []
    records = 0
    days = sorted(digests)

    for fold in folds:
        label = fold_label(fold.test_start)
        test_idx = np.flatnonzero(
            (data.day >= np.datetime64(fold.test_start, "D"))
            & (data.day <= np.datetime64(fold.test_end, "D"))
        )
        fold_days = [d for d in days if d <= fold.test_end.isoformat()]
        builds = {**v0_folds._builds(fold_days, digests), **store_builds}
        v0_fit = v0_by_start.get(fold.test_start)
        fold_params = {
            **common,
            "fold": label,
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "train_end": fold.train_end.isoformat(),
            "test_rows": int(test_idx.size),
            "v0_fit_id": "" if v0_fit is None or v0_fit.model is None else v0_fit.model.fit_id,
            "v0_train_end": "" if v0_fit is None else v0_fit.train_end.isoformat(),
        }
        target = comparators = None
        comparator_error = None
        if test_idx.size:
            target = _target(data, test_idx, winners)
            fold_params["test_races"] = len(target.races)
            if v0_fit is None or v0_fit.model is None:
                comparator_error = f"no v0 full-era fold nowcast for {label}" + (
                    "" if v0_fit is None else f": {v0_fit.error}"
                )
            else:
                race = data.race[test_idx]
                y_v0 = _v0_y_hat(v0_fit.model, data.band[test_idx])
                y_rw = np.zeros(test_idx.size)
                comparators = {}
                for name, y_hat in (("v0", y_v0), ("rw", y_rw)):
                    ln_q = _ln_normalised(race, -(data.ln_o[test_idx] + y_hat))
                    comparators[name] = _race_scores(data, target, y_hat, ln_q)
                    _pool(pooled[name], target, *comparators[name], label)
                    _split_add(splits, name, target, comparators[name][0], y_hat, data)
        fold_summary = {"fold": label, "races": 0 if target is None else len(target.races)}
        for variant in VARIANTS:
            result = next(_fold_results(data, variant=variant, folds=[fold], prior_n=prior_n))
            params = {
                **fold_params,
                "variant": variant,
                "train_rows": result.train_rows,
                **result.info,
            }
            metrics: list[FoldMetric] = []
            error = result.error
            if error is None:
                exports[variant].append(_frame(data, result))
                if comparators is None:
                    error = comparator_error or f"no test race to score in {label}"
                else:
                    try:
                        mine = _race_scores(data, target, result.y_hat, result.ln_q)
                        metrics = _metrics(label, target, mine, comparators, boot)
                        _pool(pooled[variant], target, *mine, label)
                        _split_add(splits, variant, target, mine[0], result.y_hat, data)
                        fold_summary[variant] = {m.metric: m.value for m in metrics}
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
                builds=builds,
                git_sha=git_sha,
                metrics=metrics if status == "scored" else (),
            )
            v0_folds._append(registry, record)
            records += 1
            del result
        per_fold.append(fold_summary)
    write_summary(registry, summary_dir(COUNTRY))

    written = _write_exports(exports, horse_ids, spec_hash=spec_hash, git_sha=git_sha)
    counts = {
        **{k: v for k, v in common.items() if k not in ("bands", "spec_hash")},
        "rows": int(len(data.y)),
        "rows_with_y": int(np.isfinite(data.y).sum()),
        "folds": len(folds),
    }
    report_path = _write_report(
        pooled=pooled,
        splits=splits,
        per_fold=per_fold,
        statuses=statuses,
        exports=written,
        counts=counts,
        boot=boot,
        spec_hash=spec_hash,
    )
    return RunResult(records, statuses, written, report_path, counts)


def _pool(pool: _Pooled, target: _FoldTarget, scores: _RaceScores, mse: np.ndarray, label: str):
    pool.folds[label] = {
        "races": target.races,
        "meetings": target.meetings,
        "kl": scores.kl,
        "nll": scores.nll,
        "mse": mse,
    }
    pool.sse += float(scores.sse.sum())
    pool.n += float(scores.n.sum())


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
        table = pa.table(
            {
                "race_id": pa.array(race_ids, pa.string()),
                "horse_id": pa.array([horse_ids.get(k) for k in keys], pa.string()),
                "horse_no": pa.array(horses, pa.int64()),
                "fold": pa.array([str(f) for f in frame["fold"]], pa.string()),
                "train_end": pa.array(list(frame["train_end"]), pa.date32()),
                "y_hat": pa.array(frame["y_hat"].to_numpy(dtype=float), pa.float64()),
                EXPORT: pa.array(frame[EXPORT].to_numpy(dtype=float), pa.float64()),
            }
        )
        path = _write_parquet(export_path(variant), table)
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
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{digits}f}"


def _pooled_rows(pooled: Mapping[str, _Pooled], boot: Mapping[str, Any]) -> list[str]:
    """Per predictor over its scored folds: races, RMSE of y, mean KL and log loss; per variant
    its paired gains over each comparator on the same races (meeting bootstrap)."""
    lines = [
        "| predictor | races | RMSE y | KL | log loss | KL gain vs v0 [lo, hi] | KL gain vs rw "
        "[lo, hi] | log-loss gain vs v0 [lo, hi] | log-loss gain vs rw [lo, hi] | MSE gain vs v0 "
        "[lo, hi] | MSE gain vs rw [lo, hi] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def cat(pool: _Pooled, labels: list[str], name: str) -> np.ndarray:
        return np.concatenate([pool.folds[label][name] for label in labels])

    for predictor in (*COMPARATORS, *VARIANTS):
        pool = pooled[predictor]
        labels = sorted(pool.folds)
        if not labels:
            lines.append(f"| {predictor} | 0 | - | - | - | - | - | - | - | - | - |")
            continue
        races = cat(pool, labels, "races")
        index = pd.Index(races)
        clusters = pd.Series(cat(pool, labels, "meetings"), index=index)
        cells = []
        for metric in ("kl", "nll", "mse"):
            mine = cat(pool, labels, metric)
            for other in COMPARATORS:
                theirs = None
                if predictor not in COMPARATORS:
                    theirs = cat(pooled[other], labels, metric)
                ok = np.isfinite(mine) & (np.isfinite(theirs) if theirs is not None else False)
                if not np.any(ok):
                    cells.append("-")
                    continue
                interval = paired_bootstrap(
                    pd.Series((theirs - mine)[ok], index=index[ok]),
                    clusters[ok],
                    n_boot=boot["n_boot"],
                    level=boot["level"],
                    seed=boot["seed"],
                )
                cells.append(
                    f"{_fmt(interval.mean, 5)} [{_fmt(interval.lo, 5)}, {_fmt(interval.hi, 5)}]"
                )
        kl, nll = cat(pool, labels, "kl"), cat(pool, labels, "nll")
        rmse = math.sqrt(pool.sse / pool.n) if pool.n else math.nan
        lines.append(
            f"| {predictor} | {len(races)} | {_fmt(rmse)} | {_fmt(float(np.nanmean(kl)))} | "
            f"{_fmt(float(np.nanmean(nll)))} | " + " | ".join(cells) + " |"
        )
    return lines


def _split_lines(splits: Mapping) -> list[str]:
    """One table per split and measure, a column per predictor; n is the first predictor's (v0's)
    count: races for KL and log loss, runners with a y for RMSE."""
    predictors = (*COMPARATORS, *VARIANTS)
    names = {  # (code, label); -1 is a value outside the labels
        "class_group": list(enumerate(class_labels())),
        "surface": [*enumerate(SURFACES), (-1, UNKNOWN)],
        "field_band": [*enumerate(FIELD_LABELS), (-1, UNKNOWN)],
        "m_sign": list(enumerate(M_SIGNS)),
    }
    lines: list[str] = []
    for dim in SPLITS:
        measures = (
            (("RMSE of y", 0),)
            if dim == "m_sign"
            else (
                ("RMSE of y", 0),
                ("mean KL", 2),
                ("mean log loss", 4),
            )
        )
        for title, slot in measures:
            lines += [
                "",
                f"#### {dim}: {title}",
                "",
                "| " + dim + " | n | " + " | ".join(predictors) + " |",
                "|---|---|" + "---|" * len(predictors),
            ]
            for code, value in names[dim]:
                got = [splits.get((dim, code, p)) for p in predictors]
                if not any(got):
                    continue
                n = next((g[slot] for g in got if g), 0)
                cells = []
                for g in got:
                    if not g or not g[slot]:
                        cells.append("-")
                    elif slot == 0:
                        cells.append(_fmt(math.sqrt(g[1] / g[0])))
                    else:
                        cells.append(_fmt(g[slot + 1] / g[slot]))
                lines.append(f"| {value} | {int(n)} | " + " | ".join(cells) + " |")
    return lines


def _write_report(*, pooled, splits, per_fold, statuses, exports, counts, boot, spec_hash) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = paths.reports_dir() / "nowcast-t6" / f"{FAMILY_ID}-{spec_hash[:12]}-{stamp}.md"
    lines = [
        f"# {FAMILY_ID}: the final Win price predicted at T-6 (#{TICKET})",
        "",
        f"Private (JRA-VAN, D21). Spec {spec_hash}. Bootstrap: meeting clusters, "
        f"{boot['n_boot']} replicates, one-sided level {boot['level']}, seed {boot['seed']}. "
        "A gain is the comparator's value less the variant's (positive: the variant is better).",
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
        *_pooled_rows(pooled, boot),
        "",
        "## Per fold (KL and log-loss gains vs v0 and rw)",
        "",
        "| fold | races | " + " | ".join(VARIANTS) + " |",
        "|---|---|" + "---|" * len(VARIANTS),
    ]
    for entry in per_fold:
        cells = []
        for variant in VARIANTS:
            m = entry.get(variant)
            if not m:
                cells.append("failed")
                continue
            cells.append(
                "KL "
                + "/".join(_fmt(m.get(f"kl_gain_vs_{c}"), 5) for c in COMPARATORS)
                + ", LL "
                + "/".join(_fmt(m.get(f"log_loss_gain_vs_{c}"), 5) for c in COMPARATORS)
            )
        lines.append(f"| {entry['fold']} | {entry['races']} | " + " | ".join(cells) + " |")
    lines += ["", "## Descriptive splits (pooled over the scored folds)", *_split_lines(splits)]
    lines += ["", "## Exports", ""]
    lines += [f"- {v}: {p} ({n} rows)" for v, (p, n) in exports.items()]
    lines += ["", "Nothing is adopted or rejected (D19).", ""]
    return write_report(path, "\n".join(lines), sources=SOURCES)


# --------------------------------------------------------------------------- the command

nowcast_t6_app = typer.Typer(
    no_args_is_help=True,
    help="#1050: the final Win price predicted at T-6 (board, T-11 move, race type; flat only).",
)


@nowcast_t6_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    try:
        spec_hash = freeze()
    except (FamilyAlreadyFrozen, ValueError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {FAMILY_ID} {spec_hash}")


@nowcast_t6_app.command("run")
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
