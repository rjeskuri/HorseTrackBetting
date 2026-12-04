"""#116's drift nowcast refitted per walk-forward fold at the boards' real ages (#794):
`horsetrack japan nowcast-fit --folds --variant {reform,full-era,full-era-2003}`.

#1143: `full-era-2003` scores every walk-forward fold of the day files from the first
(2003-10-04), from 2009-Q3, for the members trained from 2003: a fold with a training day on or
after PRICE_ERA_START is full-era's fit (the same days, the same era term, so the same fit from
2020-Q1); a fold trained on pre-2014 days alone fits their moves as they are. Its own family
(`japan-v0-nowcast-folds-2003-v1`, `early_family_spec`) and folder, the other variants untouched.

Day statistics (`day_stats`): per race and pool (WIN and PLACE by default; QUINELLA and
BRACKET_QUINELLA when asked, #795, their pairs as the board's `quinella` and `bracket` key them)
of one JRA-VAN day file, the board
named T-age (`board.snapshot.history_checkpoint`, ages 11 and 6: the minutes from the board's stamp
to the post, never the D2 labels; a row stamped inside the lag file's `post_close_min` is on no
board) against the final board (each combination's latest row): y = ln O_final - ln O_age on the
low figure, in the cell (pool, age, band). Each cell, and each (pool, age) over every band, keeps
(n, sum y, sum y^2). Only each key's latest row at the checkpoint is handed to
`history_checkpoint`, which applies the board rule to them unchanged. One day file is read at a
time, column-scoped and pool-filtered, and dropped once its pairs are built. The statistics and the
pairs are cached under `$HORSETRACK_DATA_DIR/features/japan/nowcast_stats/`, keyed by the file's
sha256, the lag, the pools, the ages and the bands, so a second variant reads no parquet again.

Fold fit (`fit_fold`): the cumulative statistics of the days on or before `train_end`, with
`NowcastV0.fit`'s maths from the sums: mu = n ybar / (n + prior_n), sigma^2 = (sum (y - ybar)^2 +
prior_n sigma0^2) / (n + prior_n), sigma0 the population SD per (pool, age); its grid's minutes are
the ages. Pre-2014 moves (D10 as amended, the owner's answer on #794) are shifted by the era term
first: per (pool, age), delta is the least-squares coefficient of the pre-2014 indicator beside
the band means (`era_offsets`, exact from the sums). The JRA-VAN series has no Wide pool: a fold
fit's Wide cell at age a is the logged fit's cell at `bucket_for(a, its grid)` relabelled tau a,
sigma0 likewise. Its id is the sha256 of its JSON, as `NowcastV0.fit` names a fit. Quinella and
bracket sums (#795) fit their own cells and sigma0 with the same per-(pool, age) era term; they
are optional (no MissingHorizons for them, and WIN and PLACE are still required), and a pair pool
whose era term is not identified at an age is left out of the fold (`fold_era_offsets`; the
manifest entry and the record name it in `dropped_pools`), where WIN or PLACE would fail the fold.

Folds (`FoldNowcasts`): `walk_forward` under `load_country_scheme("japan")` over the days from
PRICE_ERA_START, so both variants score from 2020-Q1; each fold fits at its embargoed train_end.
`reform` trains from PRICE_ERA_START with no era term; `full-era` also trains on every earlier day
file, through the era term.

Command (JRA-VAN-derived outputs, D21, through `write_report`): the development day files (D14:
holdout days dropped by file name, never opened), the lag file, Wide from the fit `current.json`
names (`nowcast_store._wide_from_current`), nowcast_v0.yaml's bands and prior_n; the day files are
read for WIN, PLACE, QUINELLA and BRACKET_QUINELLA (`DAY_POOLS`), and a test day's pairs of a
pool the fold did not fit are not scored. The family's spec
is frozen before any day is read. Writes `models/japan/v0/folds/<variant>/nowcast-<fit_id>.json`
per fitted fold and `manifest.json` beside them (`max_board_age_s` is not applied: the history
boards are read at their real ages); one registry record per fold (family
`japan-v0-nowcast-folds-v2`, #795's spec with the pair pools; #794's WIN and PLACE family
`japan-v0-nowcast-folds-v1` stays frozen and is never written again), a fold with no fit a
failed one, a scored one with the D8 diagnostics on the fold's test-window days against the
random walk (log predictive density, its gain with a 95% interval clustered by race day, and PIT
coverage of the central 50% and 90% intervals). An unreadable day file fails the whole run, with
one failed record. `current.json` and the files beside it are never written.

Live fit (#796, `live_fit`, owner decision 3a): WIN and PLACE at ages 11 and 6 from every history
day's sums (pre-2014 moves less the era term, D10 as amended); every logged pool (LIVE_POOLS) at
the logged ages, and the pools the history has no series for (Wide, quinella, bracket quinella) at
11 and 6 too, from our logged development meetings alone (`logged_pairs`: the age-k board by the
page clock, source_update_utc). Each (pool, age) has one source and shrinks to its own prior; the
grid is 11, 6 and the logged ages. `nowcast-fit --live` (family `japan-v0-nowcast-live-v1`) reads
every development day file and day folder (holdout ones dropped by name), writes
`models/japan/v0/nowcast-<fit_id>.json` and `manifest-nowcast-live-<fit_id>.json` (its
`cell_sources`) through `write_report`, records each fit_id once and points current.json's
"nowcast" at the fit, the replaced value kept as "previous_nowcast". Its history sums are WIN
and PLACE only (`day_stats`' default pools): #795's pair pools reach the fold fits, not this one.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import config, paths
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import (
    FamilyAlreadyFrozen,
    FoldMetric,
    RecordRefused,
    Registry,
    RunRecord,
    _canonical,
    _record_data,
    _sha256,
    default_registry,
    summary_dir,
    write_summary,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.snapshot import (
    HISTORY_CHECKPOINTS,
    LAG_FILE,
    SCRATCHED,
    BoardLag,
    BoardLagUnknown,
    DecisionGrid,
    _available,
    _instant,
    _is_final,
    bucket_for,
    history_checkpoint,
    load_board_lag,
    post_times_for,
)
from horsetrack.countries.japan.models.v0 import nowcast_store
from horsetrack.countries.japan.models.v0.loader import current_pointer
from horsetrack.countries.japan.models.v0.nowcast import (
    BRACKET,
    CONFIG_STEM,
    PLACE,
    QUINELLA,
    WIDE,
    WIN,
    DriftCell,
    HoldoutDayError,
    NowcastV0,
    _inside,
    _random_walk,
    log_predictive_density,
    pit,
)
from horsetrack.countries.japan.models.v0.ordering import _git_sha
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START
from horsetrack.countries.japan.odds_log import POOL_TOTAL
from horsetrack.countries.japan.studies import nowcast as study

COUNTRY = "japan"
TICKET = 794
SOURCE = study.SOURCE  # "jravan"
HYPOTHESIS_ID = "E19"  # the nowcast hypothesis, as nowcast_store records the one-shot fit
FAMILY_ID = "japan-v0-nowcast-folds-v2"  # #795: the pair pools; v1 (#794) stays frozen as it was
POOLS = (WIN, PLACE)  # the fold fits' pools, and day_stats' default
PAIR_POOLS = (QUINELLA, BRACKET)
DAY_POOLS = (*POOLS, *PAIR_POOLS)  # what day_stats can be asked for (#795: O2 and O1 boards)
AGES = HISTORY_CHECKPOINTS  # (11, 6): the history boards' real ages, minutes from stamp to post
REFORM, FULL_ERA = "reform", "full-era"
# #1143: full-era's fits on every walk-forward fold of the day files from the first (2003-10-04),
# so the members trained from 2003 have a nowcast from 2009-Q3; a fold whose training days are all
# pre-2014 fits them as they are (no era term to identify), the others as full-era's
FULL_ERA_2003 = "full-era-2003"
VARIANTS = {REFORM: PRICE_ERA_START, FULL_ERA: None, FULL_ERA_2003: None}  # first training day
EARLY_FAMILY_ID = "japan-v0-nowcast-folds-2003-v1"  # FULL_ERA_2003's family (#1143)
EARLY_TICKET = 1143
LEVELS = (0.5, 0.9)  # the central PIT intervals whose coverage is reported
Z95 = 1.959963984540054
CACHE_RULE = "nowcast-folds-day-stats-v1"  # bump when the day rule changes: old caches go stale
READ_COLUMNS = [
    "race_id",
    "pool",
    "combination",
    "snapshot_utc",
    "fetched_utc",
    "post_utc",
    "odds",
    "status_raw",
]
BRACKET_QUINELLA = BRACKET  # "BRACKET_QUINELLA"; QUINELLA is imported from the nowcast (#795)
LIVE_TICKET = 796
LIVE_FAMILY_ID = "japan-v0-nowcast-live-v1"
LOGGED_SOURCE = "logged"  # cell_sources' name for our own logs of the public JRA pages
LOGGED_SOURCES = ("jra",)  # the registry's name for those logs, as late_window records them
LIVE_POOLS = (WIN, PLACE, QUINELLA, WIDE, BRACKET_QUINELLA)  # the logged pools the live fit reads
LIVE_LOGGED_AGES = (3, 2)  # the ages under T-6 fitted from the logs (D2 as amended, #804)
MAX_BOARD_AGE_NOTE = (
    "nowcast_v0.yaml's max_board_age_s is not applied: the history boards are read at their real "
    "ages (the minutes from each board's stamp to the post), not at a D2 label"
)


class EraTermUnidentified(ValueError):
    """A (pool, age) has pre-2014 moves only in bands with no later move: no era term fits."""


class Sums(NamedTuple):
    n: int
    sum_y: float
    sum_y2: float


@dataclass(frozen=True)
class DayStats:
    """One day's sufficient statistics: (pool, age, band) and (pool, age) -> (n, sum y, sum y^2)."""

    cells: dict[tuple[str, int, int], Sums]
    totals: dict[tuple[str, int], Sums]
    bands: tuple[float, ...]


# ---------------------------------------------------------------- day statistics


def file_digest(path: Path) -> str:
    """The sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def cache_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "nowcast_stats"


def _when(value) -> datetime | None:
    return None if pd.isna(value) else pd.Timestamp(value).to_pydatetime()


def _runner(combination) -> int | None:
    try:
        return int(combination)
    except (TypeError, ValueError):
        return None


def _pair(combination) -> tuple[int, int] | None:
    """'a,b' as (low, high), the board's key of a Quinella or bracket pair (#795)."""
    try:
        a, b = sorted(int(part) for part in str(combination).split(","))
    except (TypeError, ValueError):
        return None
    return a, b


def _post_times(frame: pd.DataFrame) -> pd.Series:
    """race_id -> post_utc for the races whose rows agree on one post time."""
    grouped = frame.groupby("race_id", sort=True)["post_utc"]
    first = grouped.first()
    return first[(grouped.nunique(dropna=False) == 1) & first.notna()]


def _finals(frame: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """(race_id, pool) -> {runner, or (a, b) for a pair pool: low figure} of each combination's
    latest row (by snapshot_utc, the later row in the file on a tie), when that row is priced."""
    rows = frame[frame["snapshot_utc"].notna()].sort_values("snapshot_utc", kind="stable")
    last = rows.groupby(["race_id", "pool", "combination"], sort=False).tail(1)
    last = last[last["odds"].notna() & (last["odds"] > 0) & (last["status_raw"] != SCRATCHED)]
    out: dict[tuple[str, str], dict] = {}
    for race_id, pool, combination, odds in zip(
        last["race_id"], last["pool"], last["combination"], last["odds"], strict=True
    ):
        key = _pair(combination) if pool in PAIR_POOLS else _runner(combination)
        if key is not None:
            out.setdefault((str(race_id), str(pool)), {})[key] = float(odds)
    return out


def _checkpoint_rows(
    frame: pd.DataFrame, post: pd.Series, *, age: int, lag: BoardLag
) -> dict[str, list[dict]]:
    """Per race, each (pool, combination)'s latest row that `history_checkpoint` could put on the
    T-age board (available at stamp + lag_s, or at its fetch time; none stamped inside
    post_close_min without a fetch time), as row dicts in file order. The checkpoint picks among
    exactly these rows what it would pick among all of them."""
    snap, fetched = frame["snapshot_utc"], frame["fetched_utc"]
    has_fetch = fetched.notna()
    shift = pd.Timedelta(seconds=lag.lag_s)
    closes = post - pd.Timedelta(minutes=lag.post_close_min)
    at = post - pd.Timedelta(minutes=age) + shift
    available = fetched.where(has_fetch, snap + shift)
    usable = (has_fetch | (snap <= closes)) & available.notna() & (available <= at)
    rows = frame[usable].assign(_available=available[usable])
    rows = rows.sort_values("_available", kind="stable")
    rows = rows.groupby(["race_id", "pool", "combination"], sort=False).tail(1).sort_index()
    out: dict[str, list[dict]] = {}
    for values in zip(*(rows[c] for c in READ_COLUMNS), strict=True):
        race_id, pool, combination, snapshot, fetch, post_utc, odds, status = values
        out.setdefault(str(race_id), []).append(
            {
                "race_id": str(race_id),
                "pool": str(pool),
                "combination": str(combination),
                "snapshot_utc": _when(snapshot),
                "fetched_utc": _when(fetch),
                "post_utc": _when(post_utc),
                "odds": None if pd.isna(odds) else float(odds),
                "status_raw": None if pd.isna(status) else str(status),
            }
        )
    return out


def _board_prices(board, pool: str) -> dict:
    """The board's low figures of `pool`, keyed as `_finals` keys them."""
    if pool == WIN:
        return board.win
    if pool == PLACE:
        return {h: p[0] for h, p in board.place.items()}
    return board.quinella if pool == QUINELLA else board.bracket


def _day_pairs(path: Path, *, lag: BoardLag, pools: tuple[str, ...], ages: tuple[int, ...]):
    """(pool, age, odds_t, odds_final) of every runner (or Quinella or bracket pair) priced on both
    the T-age and final boards, and how many races had no single post time."""
    table = pq.read_table(path, columns=READ_COLUMNS, filters=[("pool", "in", list(pools))])
    frame = table.to_pandas()
    del table
    pa.default_memory_pool().release_unused()
    frame = frame[frame["combination"] != POOL_TOTAL]  # totals put no price on a board
    posts = _post_times(frame)
    untimed = int(frame["race_id"].nunique()) - len(posts)
    frame = frame[frame["race_id"].isin(posts.index)].reset_index(drop=True)
    if frame.empty:
        return [], untimed
    finals = _finals(frame)
    post = frame["race_id"].map(posts)
    pairs = []
    for age in ages:
        for race_id, rows in sorted(_checkpoint_rows(frame, post, age=age, lag=lag).items()):
            post_utc = pd.Timestamp(posts[race_id]).to_pydatetime()
            board = history_checkpoint(rows, race_id, post_utc=post_utc, k=age, lag=lag)
            if board is None:
                continue
            for pool in pools:
                prices = _board_prices(board, pool)
                final = finals.get((race_id, pool), {})
                for runner in sorted(prices.keys() & final.keys()):
                    odds_t, odds_final = float(prices[runner]), final[runner]
                    if odds_t > 0 and odds_final > 0:
                        pairs.append((pool, int(age), odds_t, odds_final))
    del frame
    return pairs, untimed


def _summed(pairs, bands: tuple[float, ...]) -> tuple[list, list]:
    cells: dict[tuple, list] = {}
    totals: dict[tuple, list] = {}
    for pool, age, odds_t, odds_final in pairs:
        y = math.log(odds_final) - math.log(odds_t)
        for table, key in (
            (cells, (pool, age, bisect_right(bands, odds_t))),
            (totals, (pool, age)),
        ):
            slot = table.setdefault(key, [0, 0.0, 0.0])
            slot[0] += 1
            slot[1] += y
            slot[2] += y * y
    return (
        [[*key, *value] for key, value in sorted(cells.items())],
        [[*key, *value] for key, value in sorted(totals.items())],
    )


def _normalised(pools, ages, bands) -> tuple[tuple[str, ...], tuple[int, ...], tuple[float, ...]]:
    pools = tuple(sorted({str(p) for p in pools}))
    unknown = sorted(set(pools) - set(DAY_POOLS))
    if unknown or not pools:
        raise ValueError(f"day_stats reads {DAY_POOLS}, not {unknown or 'no pool'}")
    ages = tuple(sorted({int(a) for a in ages}, reverse=True))
    off = sorted(set(ages) - set(HISTORY_CHECKPOINTS))
    if off or not ages:
        raise ValueError(f"the history boards are T-{HISTORY_CHECKPOINTS}, not {off or 'none'}")
    return pools, ages, tuple(float(b) for b in bands)


def _cached_day(path, *, lag, pools, ages, bands, digest) -> dict:
    """The day's cache entry: computed and written on a miss, read back on a hit."""
    path = Path(path)
    pools, ages, bands = _normalised(pools, ages, bands)
    key = {
        "rule": CACHE_RULE,
        "file_sha256": digest or file_digest(path),
        "lag_s": int(lag.lag_s),
        "post_close_min": int(lag.post_close_min),
        "pools": list(pools),
        "ages": list(ages),
        "bands": list(bands),
    }
    name = hashlib.sha256(_canonical(key).encode("ascii")).hexdigest()[:16]
    target = cache_dir() / f"{path.stem}-{name}.json"
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("key") == key:
            return data
    except (OSError, ValueError):
        pass  # missing or unreadable: computed again below
    pairs, untimed = _day_pairs(path, lag=lag, pools=pools, ages=ages)
    cells, totals = _summed(pairs, bands)
    data = {
        "key": key,
        "day": path.stem,
        "races_without_one_post_time": untimed,
        "cells": cells,
        "totals": totals,
        "pairs": {
            "pool": [p[0] for p in pairs],
            "tau_min": [p[1] for p in pairs],
            "odds_t": [p[2] for p in pairs],
            "odds_final": [p[3] for p in pairs],
        },
    }
    write_report(target, json.dumps(data), sources=(SOURCE,))
    return data


def day_stats(
    path: Path,
    *,
    lag: BoardLag,
    pools: Sequence[str] = POOLS,
    ages: Sequence[int] = AGES,
    bands: Sequence[float],
    digest: str | None = None,
) -> DayStats:
    """The day's (n, sum y, sum y^2) per (pool, age, band) and per (pool, age), from the cache when
    the file (its sha256, `digest` when the caller has it), lag, pools, ages and bands match."""
    data = _cached_day(path, lag=lag, pools=pools, ages=ages, bands=bands, digest=digest)
    cells = {
        (p, int(a), int(b)): Sums(int(n), float(s1), float(s2))
        for p, a, b, n, s1, s2 in data["cells"]
    }
    totals = {(p, int(a)): Sums(int(n), float(s1), float(s2)) for p, a, n, s1, s2 in data["totals"]}
    return DayStats(cells, totals, tuple(float(b) for b in data["key"]["bands"]))


def day_examples(
    path: Path,
    *,
    lag: BoardLag,
    pools: Sequence[str] = POOLS,
    ages: Sequence[int] = AGES,
    bands: Sequence[float],
    digest: str | None = None,
) -> pd.DataFrame:
    """The day's pairs (pool, tau_min = age, odds_t, odds_final), as `NowcastV0`'s scores read
    them; the same cache entry as `day_stats`."""
    data = _cached_day(path, lag=lag, pools=pools, ages=ages, bands=bands, digest=digest)
    pairs = data["pairs"]
    return pd.DataFrame(
        {
            "pool": np.array(pairs["pool"], dtype=object),
            "tau_min": np.array(pairs["tau_min"], dtype=np.int64),
            "odds_t": np.array(pairs["odds_t"], dtype=float),
            "odds_final": np.array(pairs["odds_final"], dtype=float),
        }
    )


# ---------------------------------------------------------------- fold fits


def _is_pre_era(day: str) -> bool:
    return day < PRICE_ERA_START.isoformat()


def era_offsets(stats: Mapping[str, DayStats], *, train_end: date) -> dict[tuple[str, int], float]:
    """Per (pool, age) with a pre-2014 move on or before `train_end`, the least-squares
    coefficient of the pre-2014 indicator in y = m_band + delta * pre, from the sums:
    delta = sum_b (S_b,pre n_b,post - n_b,pre S_b,post) / n_b over sum_b n_b,pre n_b,post / n_b.
    Raises EraTermUnidentified when a (pool, age)'s pre-2014 moves share no band with later ones."""
    offsets, unidentified = _era_terms(stats, train_end=train_end)
    if unidentified:
        raise EraTermUnidentified(_unidentified_text(unidentified[0]))
    return offsets


def _unidentified_text(key: tuple[str, int]) -> str:
    return (
        f"{key[0]} T-{key[1]}: the pre-{PRICE_ERA_START.year} moves share no band with a later "
        "move, so the era term is not identified"
    )


def fold_era_offsets(
    stats: Mapping[str, DayStats], *, train_end: date
) -> tuple[dict[tuple[str, int], float], tuple[str, ...]]:
    """The fold's era terms and the pair pools it drops (#795): a WIN or PLACE (pool, age) whose
    term is not identified raises EraTermUnidentified as `era_offsets` does; a Quinella or bracket
    pool with such an age is left out of the fold, at every age, and its terms with it."""
    offsets, unidentified = _era_terms(stats, train_end=train_end)
    for key in unidentified:
        if key[0] not in PAIR_POOLS:
            raise EraTermUnidentified(_unidentified_text(key))
    dropped = tuple(sorted({pool for pool, _ in unidentified}))
    return {k: d for k, d in offsets.items() if k[0] not in dropped}, dropped


def _era_terms(
    stats: Mapping[str, DayStats], *, train_end: date
) -> tuple[dict[tuple[str, int], float], list[tuple[str, int]]]:
    """`era_offsets`' terms, and the (pool, age) keys whose term is not identified."""
    end = train_end.isoformat()
    by: dict[tuple[str, int], dict[int, list]] = {}
    for day, s in stats.items():
        if day > end:
            continue
        pre = _is_pre_era(day)
        for (pool, age, band), value in s.cells.items():
            n, s1, _ = value
            if int(n) == 0:
                continue
            slot = by.setdefault((str(pool), int(age)), {}).setdefault(int(band), [0, 0.0, 0, 0.0])
            if pre:
                slot[0] += int(n)
                slot[1] += float(s1)
            else:
                slot[2] += int(n)
                slot[3] += float(s1)
    out, unidentified = {}, []
    for key in sorted(by):
        bands = by[key].values()
        if not any(n_pre for n_pre, _, _, _ in bands):
            continue
        num = sum(
            (s_pre * n_post - n_pre * s_post) / (n_pre + n_post)
            for n_pre, s_pre, n_post, s_post in bands
        )
        den = sum(n_pre * n_post / (n_pre + n_post) for n_pre, _, n_post, _ in bands)
        if den == 0:
            unidentified.append(key)
            continue
        out[key] = num / den
    return out, unidentified


def _add(acc: dict, key: tuple, n: int, s1: float, s2: float, delta: float) -> None:
    """Add a cell's sums with each move shifted by -delta."""
    if delta:
        s1, s2 = s1 - n * delta, s2 - 2.0 * delta * s1 + n * delta * delta
    slot = acc.setdefault(key, [0, 0.0, 0.0])
    slot[0] += n
    slot[1] += s1
    slot[2] += s2


def _wide_on(grid: DecisionGrid, wide: NowcastV0) -> tuple[dict, dict]:
    """The logged fit's Wide cells and sigma0 at each grid age's bucket, relabelled to the age."""
    cells, sigma0 = {}, {}
    for age in grid.minutes:
        source = bucket_for(age, wide.grid)
        for key in sorted(k for k in wide.cells if k[0] == WIDE and k[1] == source):
            cell = wide.cells[key]
            cells[(WIDE, age, cell.band)] = dataclasses.replace(cell, tau_min=age)
        if (WIDE, source) in wide.sigma0:
            sigma0[(WIDE, age)] = wide.sigma0[(WIDE, source)]
    return cells, sigma0


def _history_sums(
    stats: Mapping[str, DayStats],
    *,
    train_end: date,
    bands: tuple[float, ...],
    pools: tuple[str, ...] = POOLS,
    era: bool = True,
):
    """The summed (n, sum y, sum y^2) per (pool, age, band) and per (pool, age) of the days on or
    before `train_end`, each pre-2014 move less its (pool, age)'s era term (none with `era`
    False: the moves as they are, #1143's all-pre-2014 folds), and the days that gave
    each (pool, age) a pair. `pools` are the pools the sums may hold (a move of another is a
    ValueError): WIN and PLACE, and for the fold fits (#795) the optional pair pools, a pair pool
    `fold_era_offsets` drops left out. Raises ValueError without a WIN or PLACE pair, and
    nowcast_store.MissingHorizons when WIN or PLACE has no pair at an age."""
    end = train_end.isoformat()
    days = sorted(d for d in stats if d <= end)
    for day in days:
        if stats[day].bands != bands:
            raise ValueError(f"{day}'s statistics use bands {stats[day].bands}, not {bands}")
    offsets, dropped = (
        fold_era_offsets({d: stats[d] for d in days}, train_end=train_end) if era else ({}, ())
    )
    cells_acc: dict[tuple, list] = {}
    totals_acc: dict[tuple, list] = {}
    pair_days: dict[tuple[str, int], set[str]] = {}
    for day in days:
        pre = _is_pre_era(day)
        for table, acc in ((stats[day].cells, cells_acc), (stats[day].totals, totals_acc)):
            for key, value in table.items():
                n, s1, s2 = value
                if int(n) == 0:
                    continue
                pool, age = str(key[0]), int(key[1])
                if pool not in pools or age not in AGES:
                    raise ValueError(f"{day} has moves of {pool} at T-{age}, off {pools} x {AGES}")
                if pool in dropped:
                    continue
                delta = offsets.get((pool, age), 0.0) if pre else 0.0
                _add(
                    acc,
                    (pool, age, *(int(k) for k in key[2:])),
                    int(n),
                    float(s1),
                    float(s2),
                    delta,
                )
                pair_days.setdefault((pool, age), set()).add(day)
    if not any(pool in POOLS for pool, _ in totals_acc):
        raise ValueError(f"no {SOURCE} WIN or PLACE pair on the training days to {end}")
    missing = {p: [a for a in AGES if (p, a) not in totals_acc] for p in POOLS}
    missing = {p: ages for p, ages in missing.items() if ages}
    if missing:
        gaps = "; ".join(f"{p} at T-{', T-'.join(map(str, a))}" for p, a in missing.items())
        raise nowcast_store.MissingHorizons(f"no {SOURCE} pairs to {end} for {gaps}")
    return cells_acc, totals_acc, pair_days


def _shrunk(cells_acc: Mapping[tuple, Sequence], totals_acc: Mapping[tuple, Sequence], prior_n):
    """`NowcastV0.fit`'s cells and sigma0 from summed (n, sum y, sum y^2)."""
    sigma0 = {}
    for (pool, age), (n, s1, s2) in sorted(totals_acc.items()):
        sigma0[(pool, age)] = math.sqrt(max(0.0, (s2 - s1 * s1 / n) / n))
    cells = {}
    for (pool, age, band), (n, s1, s2) in sorted(cells_acc.items()):
        ybar = s1 / n
        mu = n * ybar / (n + prior_n)
        spread = max(0.0, s2 - s1 * s1 / n)
        sigma = math.sqrt((spread + prior_n * sigma0[(pool, age)] ** 2) / (n + prior_n))
        cells[(pool, age, band)] = DriftCell(pool, age, band, n, mu, sigma)
    return cells, sigma0


def _named(model: NowcastV0) -> NowcastV0:
    """The model with its id: the sha256 of its JSON, as `NowcastV0.fit` names a fit."""
    digest = hashlib.sha256(model.to_json().encode()).hexdigest()[:12]
    return dataclasses.replace(model, fit_id=digest)


def fit_fold(
    stats: Mapping[str, DayStats],
    *,
    train_end: date,
    wide: NowcastV0,
    bands: Sequence[float],
    prior_n: float,
    era: bool = True,
) -> NowcastV0:
    """`NowcastV0.fit` on the moves of the days on or before `train_end`, each pre-2014 move less
    its (pool, age)'s era term (none with `era` False), from the days' sums; Wide from `wide` at
    each age's bucket. Raises
    ValueError without a WIN or PLACE pair, and nowcast_store.MissingHorizons when WIN or PLACE
    has no pair at an age. Quinella and bracket sums (#795) are optional: fitted at the ages they
    have, and left out when `fold_era_offsets` drops their pool."""
    bands = tuple(float(b) for b in bands)
    if prior_n < 0:
        raise ValueError(f"prior_n must be >= 0, got {prior_n}")
    cells_acc, totals_acc, pair_days = _history_sums(
        stats, train_end=train_end, bands=bands, pools=DAY_POOLS, era=era
    )
    cells, sigma0 = _shrunk(cells_acc, totals_acc, prior_n)
    grid = DecisionGrid(AGES, min(AGES))
    wide_cells, wide_sigma0 = _wide_on(grid, wide)
    cells.update(wide_cells)
    sigma0.update(wide_sigma0)
    with_pairs = set().union(*pair_days.values())
    fit_days = tuple(sorted(with_pairs | set(wide.days)))
    return _named(NowcastV0(bands, grid, float(prior_n), fit_days, sigma0, cells))


def fold_label(test_start: date) -> str:
    return f"{test_start.year}Q{(test_start.month - 1) // 3 + 1}"


@dataclass(frozen=True)
class FoldFit:
    fold: str  # the test quarter, e.g. 2020Q1
    test_start: date
    test_end: date
    train_end: date
    days: tuple[str, ...]  # the training days read
    test_days: tuple[str, ...]  # the development days of the test window
    model: NowcastV0 | None  # None when the fold could not be fitted
    era_offsets: dict[tuple[str, int], float]  # empty for reform
    error: str | None = None
    dropped_pools: tuple[str, ...] = ()  # pair pools left out: era term not identified (#795)


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    return value


@dataclass(frozen=True)
class FoldNowcasts:
    variant: str
    folds: tuple[FoldFit, ...]

    @classmethod
    def fit(
        cls,
        stats: Mapping[str, DayStats],
        *,
        variant: str,
        wide: NowcastV0,
        bands: Sequence[float],
        prior_n: float,
    ) -> FoldNowcasts:
        """One `fit_fold` per scored fold (the japan scheme over the days from PRICE_ERA_START; for
        FULL_ERA_2003 over every day) at its train_end, on the variant's days; a fold that cannot
        be fitted keeps its error. A FULL_ERA_2003 fold trained on pre-2014 days alone takes no
        era term."""
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}, not {variant!r}")
        if variant == FULL_ERA_2003:
            scored, pre = sorted(stats), []
        else:
            scored = sorted(d for d in stats if not _is_pre_era(d))
            pre = sorted(d for d in stats if _is_pre_era(d)) if variant == FULL_ERA else []
        scheme = load_country_scheme(COUNTRY)
        out = []
        for fold in walk_forward([date.fromisoformat(d) for d in scored], scheme=scheme):
            train = [*pre, *(scored[i] for i in fold.train_idx)]
            test = [scored[i] for i in fold.test_idx]
            subset = {d: stats[d] for d in train}
            era = not all(_is_pre_era(d) for d in train)
            try:
                offsets, dropped = (
                    fold_era_offsets(subset, train_end=fold.train_end) if era else ({}, ())
                )
                model = fit_fold(
                    subset,
                    train_end=fold.train_end,
                    wide=wide,
                    bands=bands,
                    prior_n=prior_n,
                    era=era,
                )
                error = None
            except ValueError as exc:
                offsets, dropped, model, error = {}, (), None, f"{type(exc).__name__}: {exc}"
            out.append(
                FoldFit(
                    fold_label(fold.test_start),
                    fold.test_start,
                    fold.test_end,
                    fold.train_end,
                    tuple(train),
                    tuple(test),
                    model,
                    offsets,
                    error,
                    dropped,
                )
            )
        return cls(variant, tuple(out))

    def nowcast_for(self, race_date) -> NowcastV0:
        """The fit of the fold whose test window holds `race_date`; KeyError outside every scored
        fold, and for a fold that has no fit."""
        day = _as_date(race_date)
        for fold in self.folds:
            if fold.test_start <= day <= fold.test_end:
                if fold.model is None:
                    raise KeyError(f"fold {fold.fold} of {self.variant} has no fit: {fold.error}")
                return fold.model
        raise KeyError(f"{day.isoformat()} is in no scored fold of the {self.variant} nowcasts")


# ---------------------------------------------------------------- the live fit (#796)


def _combination(text) -> tuple[int, ...] | None:
    """A logged combination as its sorted runner (or bracket) numbers; None when unreadable."""
    try:
        return tuple(sorted(int(part) for part in str(text).split(",")))
    except (TypeError, ValueError):
        return None


def _price(row: Mapping) -> float | None:
    odds = row.get("odds")
    if odds is None or row.get("status_raw") == SCRATCHED:
        return None
    odds = float(odds)
    return odds if odds > 0 else None


def _logged_ages(pool: str, logged_ages: tuple[int, ...]) -> tuple[int, ...]:
    """The ages a logged pool is fitted at: the logged ages for the pools the history reads, every
    age for the others (the JRA-VAN series has no Wide, quinella or bracket quinella)."""
    return logged_ages if pool in POOLS else (*AGES, *logged_ages)


def logged_pairs(
    race_date: date, venue: str, *, logged_ages: Sequence[int] = LIVE_LOGGED_AGES
) -> list[tuple[str, int, float, float]]:
    """(pool, age, odds_t, odds_final) of every combination of one logged development meeting
    priced on both its age-k board and its final capture. Raises HoldoutDayError on a holdout day
    before any file is opened.

    The age-k board: among the rows captured before the post whose page clock (source_update_utc)
    is at or before post - k min, each combination's latest by availability (fetched_utc, else
    snapshot_utc); a row without a page clock is on no such board. The final price: the
    combination's first final row (no page clock, 最終オッズ). Both on the low figure."""
    if is_holdout_day(COUNTRY, race_date):
        raise HoldoutDayError(f"{race_date.isoformat()} is a {COUNTRY} holdout day (D14)")
    ages = tuple(int(a) for a in logged_ages)
    day = race_date.isoformat()
    posts = {
        f"jra:{day}:{venue}:{no:02d}": post for no, post in post_times_for(race_date, venue).items()
    }
    path = paths.odds_snapshot_path("jra", day, venue)
    if not posts or not path.is_file():
        return []
    cutoffs = {
        pool: tuple((age, timedelta(minutes=age)) for age in _logged_ages(pool, ages))
        for pool in LIVE_POOLS
    }
    boards: dict[tuple, tuple[datetime, float | None]] = {}
    finals: dict[tuple, tuple[datetime, float]] = {}
    for member in odds_log.iter_members(path):
        for row in member:
            pool, post = row.get("pool"), posts.get(row.get("race_id"))
            if post is None or pool not in cutoffs or row.get("combination") == POOL_TOTAL:
                continue
            combination = _combination(row.get("combination"))
            snap = _instant(row.get("snapshot_utc"))
            if combination is None or snap is None:
                continue
            key = (row["race_id"], pool, combination)
            if _is_final(row):
                price = _price(row)
                if price is not None and (key not in finals or snap < finals[key][0]):
                    finals[key] = (snap, price)
                continue
            clock = _instant(row.get("source_update_utc"))
            available = _available(row)
            if clock is None or available is None or snap >= post:
                continue
            for age, before in cutoffs[pool]:
                if clock <= post - before:
                    current = boards.get((key, age))
                    if current is None or available >= current[0]:  # later row wins a tie
                        boards[(key, age)] = (available, _price(row))
    pairs = []
    for (key, age), (_, odds_t) in sorted(boards.items()):
        final = finals.get(key)
        if odds_t is not None and final is not None:
            pairs.append((key[1], age, odds_t, final[1]))
    return pairs


def _live(
    history_stats: Mapping[str, DayStats],
    logged_days: Sequence[tuple[date, str]],
    *,
    logged_ages: Sequence[int],
    bands: Sequence[float],
    prior_n: float,
) -> tuple[NowcastV0, dict[str, str]]:
    """The live fit and its cell sources {"POOL:age": "<source>: <n> day(s)"}."""
    bands = tuple(float(b) for b in bands)
    ages = tuple(sorted({int(a) for a in logged_ages}, reverse=True))
    if not ages or any(a <= 0 for a in ages) or set(ages) & set(AGES):
        raise ValueError(f"logged ages must be positive and off the history ages {AGES}: {ages}")
    if prior_n < 0:
        raise ValueError(f"prior_n must be >= 0, got {prior_n}")
    meetings = [(_as_date(d), str(v)) for d, v in logged_days]
    held = sorted(
        {d.isoformat() for d, _ in meetings if is_holdout_day(COUNTRY, d)}
        | {d for d in history_stats if is_holdout_day(COUNTRY, date.fromisoformat(d))}
    )
    if held:
        raise HoldoutDayError(f"{', '.join(held)}: {COUNTRY} holdout days (D14)")
    last = max(history_stats, default=date.min.isoformat())
    h_cells, h_totals, h_days = _history_sums(
        history_stats, train_end=date.fromisoformat(last), bands=bands
    )
    l_cells: dict[tuple, list] = {}
    l_totals: dict[tuple, list] = {}
    l_days: dict[tuple[str, int], set[str]] = {}
    for race_date, venue in meetings:
        for pool, age, odds_t, odds_final in logged_pairs(race_date, venue, logged_ages=ages):
            y = math.log(odds_final) - math.log(odds_t)
            _add(l_cells, (pool, age, bisect_right(bands, odds_t)), 1, y, y * y, 0.0)
            _add(l_totals, (pool, age), 1, y, y * y, 0.0)
            l_days.setdefault((pool, age), set()).add(race_date.isoformat())
    cells, sigma0 = _shrunk(h_cells, h_totals, prior_n)
    logged_cells, logged_sigma0 = _shrunk(l_cells, l_totals, prior_n)
    cells.update(logged_cells)
    sigma0.update(logged_sigma0)
    grid = DecisionGrid((*AGES, *ages), min(ages))
    days = tuple(sorted(set().union(*h_days.values(), *l_days.values())))
    model = _named(NowcastV0(bands, grid, float(prior_n), days, sigma0, cells))
    sources = {}
    for label, by in ((SOURCE, h_days), (LOGGED_SOURCE, l_days)):
        for (pool, age), seen in sorted(by.items()):
            n = len(seen)
            sources[f"{pool}:{age}"] = f"{label}: {n} day{'' if n == 1 else 's'}"
    return model, sources


def live_fit(
    history_stats: Mapping[str, DayStats],
    logged_days: Sequence[tuple[date, str]],
    *,
    logged_ages: Sequence[int] = LIVE_LOGGED_AGES,
    bands: Sequence[float],
    prior_n: float,
) -> NowcastV0:
    """The live nowcast: WIN and PLACE at ages 11 and 6 from every day of `history_stats` (the
    JRA-VAN day sums, pre-2014 moves less the era term), every logged pool at the logged ages and
    Wide, quinella and bracket quinella at 11 and 6 too from the logged meetings alone
    (`logged_pairs`), each (pool, age) from one source and shrunk to its own prior with
    `NowcastV0.fit`'s maths; its grid's minutes are 11, 6 and the logged ages. A logged pool with
    no priced row has no cells. Raises HoldoutDayError, before any file is opened, when a meeting
    or a history day is a holdout day."""
    model, _ = _live(
        history_stats, logged_days, logged_ages=logged_ages, bands=bands, prior_n=prior_n
    )
    return model


# ---------------------------------------------------------------- diagnostics


def _clustered_gain(days: list[tuple[int, float]]) -> tuple[float, float | None, float | None]:
    """The mean gain per example and its 95% interval, clustered by race day (a ratio estimator
    of per-day sums); no interval with fewer than two days."""
    n = sum(k for k, _ in days)
    mean = sum(d for _, d in days) / n
    j = len(days)
    if j < 2:
        return mean, None, None
    var = j / (j - 1) * sum((d - mean * k) ** 2 for k, d in days) / n**2
    half = Z95 * math.sqrt(var)
    return mean, mean - half, mean + half


def diagnostics(fold: FoldFit, test: Mapping[str, pd.DataFrame]) -> tuple[FoldMetric, ...]:
    """D8 on the fold's test-window days (`test`: day -> pairs) against the random walk (the same
    cells with mu = 0): mean log predictive density of each, the gain (with its day-clustered
    interval), and PIT coverage of the central 50% and 90% intervals; per pool and age, and all."""
    model = fold.model
    rw = _random_walk(model)
    per_day: dict[str, list[tuple[int, dict]]] = {}
    for day in sorted(test):
        examples = test[day]
        if not examples.empty:  # a pair pool the fold did not fit is not scored (#795)
            keys = zip(examples["pool"], examples["tau_min"], strict=True)
            examples = examples[[(str(p), int(t)) in model.sigma0 for p, t in keys]]
        if examples.empty:
            continue
        columns = {
            "lpd": log_predictive_density(model, examples).to_numpy(),
            "lpd_rw": log_predictive_density(rw, examples).to_numpy(),
        }
        u, u_rw = pit(model, examples).to_numpy(), pit(rw, examples).to_numpy()
        for level in LEVELS:
            pct = round(level * 100)
            columns[f"coverage_{pct}"] = _inside(u, level).astype(float)
            columns[f"coverage_{pct}_rw"] = _inside(u_rw, level).astype(float)
        groups = {"all": np.arange(len(examples))}
        for (pool, age), idx in examples.groupby(["pool", "tau_min"]).indices.items():
            groups[f"{pool} T-{int(age)}"] = idx
        for name, idx in groups.items():
            sums = {c: float(v[idx].sum()) for c, v in columns.items()}
            per_day.setdefault(name, []).append((len(idx), sums))
    names = ["lpd", "lpd_rw"]
    names += [f"coverage_{round(lv * 100)}{rw_}" for lv in LEVELS for rw_ in ("", "_rw")]
    metrics = []
    for name in sorted(per_day):
        days = per_day[name]
        n = sum(k for k, _ in days)
        for column in names:
            value = sum(s[column] for _, s in days) / n
            label = f"{column}_mean" if column.startswith("lpd") else column
            metrics.append(FoldMetric(fold.fold, f"{name} {label}", value, None, None, n))
        mean, lo, hi = _clustered_gain([(k, s["lpd"] - s["lpd_rw"]) for k, s in days])
        metrics.append(FoldMetric(fold.fold, f"{name} lpd_minus_rw_mean", mean, lo, hi, n))
    return tuple(
        m
        for m in metrics
        if math.isfinite(m.value) and all(b is None or math.isfinite(b) for b in (m.lo, m.hi))
    )


# ---------------------------------------------------------------- the command


def development_files(variant: str) -> tuple[list[tuple[str, Path]], int]:
    """(day, path) of the variant's JRA-VAN day files that are not holdout days, and how many
    holdout days were skipped; only file names are looked at."""
    start = VARIANTS[variant] or date.min
    files = study.day_files(start, None)
    keep = [(d, p) for d, p in files if not is_holdout_day(COUNTRY, date.fromisoformat(d))]
    return keep, len(files) - len(keep)


def family_spec(*, bands: Sequence[float], prior_n: float) -> dict:
    """The family's pre-registered spec, frozen before any day is read."""
    scheme = load_country_scheme(COUNTRY)
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "purpose": "walk-forward nowcasts at the history boards' real ages for #798 and #799",
        "variants": {
            REFORM: f"training from {PRICE_ERA_START.isoformat()}, no era term",
            FULL_ERA: "training from the first day file, pre-2014 moves less a least-squares "
            "era offset per (pool, age) fitted with the band means",
        },
        "folds": dataclasses.asdict(scheme),
        "scored_folds": f"walk_forward over the development days from {PRICE_ERA_START}",
        "boards": "history_checkpoint T-11 and T-6 under the measured lag file; final: each "
        "combination's latest row",
        "target": "y = ln O_final - ln O_age on the low figure, WIN and PLACE; QUINELLA and "
        "BRACKET_QUINELLA pairs where the day files carry them (#795), optional per fold, a pair "
        "pool whose era term is not identified left out of the fold",
        "cells": "(pool, age, band); NowcastV0.fit's shrinkage from sums",
        "bands": [float(b) for b in bands],
        "prior_n": float(prior_n),
        "wide": "the logged fit's cell at bucket_for(age, its grid), relabelled to the age",
        "metrics": "per fold on its test-window days, per pool x age and all: lpd and lpd of the "
        "random walk (mu = 0), their gain with a 95% interval clustered by race day, PIT coverage "
        "of the central 50% and 90% intervals for both",
        "max_board_age_s_applied": False,
    }


def early_family_spec(*, bands: Sequence[float], prior_n: float) -> dict:
    """FULL_ERA_2003's pre-registered spec (#1143), frozen on EARLY_FAMILY_ID before any day is
    read: family_spec's fits on every walk-forward fold of the day files from the first."""
    spec = family_spec(bands=bands, prior_n=prior_n)
    return spec | {
        "family_id": EARLY_FAMILY_ID,
        "ticket": EARLY_TICKET,
        "purpose": "walk-forward nowcasts from 2009-Q3 for the members trained from 2003 (#1143)",
        "variants": {
            FULL_ERA_2003: "training from the first day file; a fold with a day on or after "
            f"{PRICE_ERA_START.isoformat()} shifts the pre-2014 moves by the least-squares era "
            "offset per (pool, age) fitted with the band means (as full-era), a fold trained on "
            "pre-2014 days alone fits them as they are (no era term)"
        },
        "scored_folds": "walk_forward over every development day from the first day file",
    }


def _family(variant: str) -> tuple[str, int]:
    """The variant's registry family and ticket."""
    return (EARLY_FAMILY_ID, EARLY_TICKET) if variant == FULL_ERA_2003 else (FAMILY_ID, TICKET)


def _builds(days: Sequence[str], digests: Mapping[str, str]) -> dict[str, str]:
    """The data build of `days`: a digest of each day's name and content sha256."""
    digest = hashlib.sha256()
    for day in sorted(days):
        digest.update(f"{day}:{digests[day]}\n".encode())
    build = f"processed/{SOURCE}/odds_timeseries@{digest.hexdigest()[:16]}"
    return {"jravan_odds_timeseries": f"{build} ({len(days)} days)"}


def _append(registry: Registry, record: RunRecord) -> str:
    """Append the record and return its run id; an identical record already there is that run."""
    try:
        return registry.append(record)
    except RecordRefused:
        if record in registry.records(record.family_id):
            return _sha256(_canonical(_record_data(record)))
        raise


def _record(
    *, variant, status, params, builds, git_sha, wide_fit_id, metrics=(), fold="run"
) -> RunRecord:
    scheme = load_country_scheme(COUNTRY)
    family, ticket = _family(variant)
    first = "the first day file" if variant == FULL_ERA_2003 else PRICE_ERA_START.isoformat()
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=family,
        variant=f"{variant}:{fold}",
        ticket=ticket,
        git_sha=git_sha,
        data_builds=builds,
        sources=(SOURCE,),
        fold_scheme=(
            f"walk_forward {scheme.unit} x{scheme.test_length} {scheme.window}, min_train "
            f"{scheme.min_train}, embargo {scheme.embargo_days} d, over the development days from "
            f"{first}"
        ),
        components={"drift": "models.v0.nowcast_folds.fit_fold", "wide_fit": wide_fit_id},
        params=params,
        metrics=tuple(metrics),
        status=status,
    )


def _offsets_list(offsets: Mapping[tuple[str, int], float]) -> list[dict]:
    return [{"pool": p, "age": a, "delta": float(d)} for (p, a), d in sorted(offsets.items())]


def fit_folds(variant: str) -> dict:
    """Fit every scored fold of `variant`, write the fits and the manifest, and record each fold;
    returns the manifest. Raises NoWideSource, BoardLagUnknown or FamilyAlreadyFrozen before any
    day is read, and re-raises (after one failed record) when a day file cannot be read."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, not {variant!r}")
    pointer = current_pointer()
    source = nowcast_store._wide_from_current(pointer)
    wide = source.fit
    cfg = config.load_country_yaml(COUNTRY, CONFIG_STEM)
    bands = tuple(float(b) for b in cfg["bands"])
    prior_n = float(cfg["prior_n"])
    lag = load_board_lag()
    registry = default_registry(COUNTRY)
    family, ticket = _family(variant)
    body = (early_family_spec if variant == FULL_ERA_2003 else family_spec)(
        bands=bands, prior_n=prior_n
    )
    registry.freeze_family(family, body)
    files, held = development_files(variant)
    git_sha = _git_sha() or "unknown"
    common = {
        "variant": variant,
        "wide_fit_id": wide.fit_id,
        "ages": list(AGES),
        "bands": list(bands),
        "prior_n": prior_n,
        "lag_s": lag.lag_s,
        "post_close_min": lag.post_close_min,
        "max_board_age_s_applied": False,
    }

    digests: dict[str, str] = {}
    stats: dict[str, DayStats] = {}
    try:
        if not files:
            raise ValueError(f"no {SOURCE} development day files for {variant}")
        for day, path in files:
            digests[day] = file_digest(path)
            stats[day] = day_stats(path, lag=lag, pools=DAY_POOLS, bands=bands, digest=digests[day])
        nowcasts = FoldNowcasts.fit(stats, variant=variant, wide=wide, bands=bands, prior_n=prior_n)
        if not nowcasts.folds:
            raise ValueError(f"no scored fold on the {SOURCE} development days of {variant}")
    except Exception as exc:
        hashed = len(digests) == len(files)
        builds = _builds(list(digests), digests) if hashed else nowcast_store.unhashed_builds(files)
        params = {**common, "day_files": len(files), "error": f"{type(exc).__name__}: {exc}"}
        _append(
            registry,
            _record(
                variant=variant,
                status="failed",
                params=params,
                builds=builds,
                git_sha=git_sha,
                wide_fit_id=wide.fit_id,
            ),
        )
        write_summary(registry, summary_dir(COUNTRY))
        raise

    folder = paths.data_dir() / "models" / COUNTRY / "v0" / "folds" / variant
    by_day = dict(files)
    entries = []
    for fold in nowcasts.folds:
        model, error, metrics, fit_path = fold.model, fold.error, (), None
        if model is not None:
            fit_path = folder / f"nowcast-{model.fit_id}.json"
            write_report(fit_path, model.to_json(), sources=(SOURCE,))
            try:
                test = {
                    d: day_examples(
                        by_day[d], lag=lag, pools=DAY_POOLS, bands=bands, digest=digests[d]
                    )
                    for d in fold.test_days
                }
                metrics = diagnostics(fold, test)
                del test
            except Exception as exc:  # the fit stands; its record says why it is unscored
                error = f"{type(exc).__name__}: {exc}"
        status = "scored" if model is not None and error is None else "failed"
        params = {
            **common,
            "fold": fold.fold,
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "train_end": fold.train_end.isoformat(),
            "train_first": fold.days[0] if fold.days else None,
            "train_days": len(fold.days),
            "test_days": len(fold.test_days),
            "fit_id": model.fit_id if model is not None else "",
        }
        if variant in (FULL_ERA, FULL_ERA_2003):
            params["era_offsets"] = _offsets_list(fold.era_offsets)
        if fold.dropped_pools:
            params["dropped_pools"] = list(fold.dropped_pools)
        if error is not None:
            params["error"] = error
        record = _record(
            variant=variant,
            status=status,
            params=params,
            builds=_builds([*fold.days, *fold.test_days], digests),
            git_sha=git_sha,
            wide_fit_id=wide.fit_id,
            metrics=metrics,
            fold=fold.fold,
        )
        entry = {
            "fold": fold.fold,
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "train_end": fold.train_end.isoformat(),
            "days": list(fold.days),
            "test_days": list(fold.test_days),
            "fit_id": model.fit_id if model is not None else None,
            "fit_path": None if fit_path is None else str(fit_path),
            "status": status,
            "run_id": _append(registry, record),
        }
        if variant in (FULL_ERA, FULL_ERA_2003):
            entry["era_offsets"] = _offsets_list(fold.era_offsets)
        if fold.dropped_pools:
            entry["dropped_pools"] = list(fold.dropped_pools)
        if error is not None:
            entry["error"] = error
        entries.append(entry)
    write_summary(registry, summary_dir(COUNTRY))

    manifest = {
        "variant": variant,
        "family_id": family,
        "ticket": ticket,
        "max_board_age_s_applied": False,
        "max_board_age_s_note": MAX_BOARD_AGE_NOTE,
        "ages": list(AGES),
        "lag": {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min},
        "lag_file": str(paths.reports_dir() / LAG_FILE),
        "config": {"bands": list(bands), "prior_n": prior_n},
        "fold_scheme": dataclasses.asdict(load_country_scheme(COUNTRY)),
        "scored_from": (entries[0]["test_start"] if entries else None)
        if variant == FULL_ERA_2003
        else PRICE_ERA_START.isoformat(),
        "train_from": files[0][0],
        "wide_fit_id": wide.fit_id,
        "wide_fit_file": source.fit_name,
        "pointer": str(pointer),
        "holdout_days_skipped": held,
        "data_builds": _builds(list(digests), digests),
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "folds": entries,
    }
    write_report(folder / "manifest.json", json.dumps(manifest, indent=2) + "\n", sources=(SOURCE,))
    return manifest


def load_folds(variant: str) -> FoldNowcasts:
    """The fold fits `fit_folds(variant)` wrote, read back through its manifest; a fold listed
    without a fit keeps its error. FileNotFoundError without the manifest or a fit file it names,
    ValueError when the manifest is another variant's or a fit's id is not the one it lists."""
    folder = paths.data_dir() / "models" / COUNTRY / "v0" / "folds" / variant
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("variant") != variant:
        raise ValueError(f"{folder}/manifest.json is {manifest.get('variant')!r}, not {variant!r}")
    folds = []
    for entry in manifest["folds"]:
        model = None
        if entry.get("fit_id"):
            text = (folder / f"nowcast-{entry['fit_id']}.json").read_text(encoding="utf-8")
            model = NowcastV0.from_json(text)
            if model.fit_id != entry["fit_id"]:
                raise ValueError(f"fold {entry['fold']}: the fit file is not {entry['fit_id']}")
        offsets = entry.get("era_offsets", [])
        offsets = {(o["pool"], int(o["age"])): float(o["delta"]) for o in offsets}
        folds.append(
            FoldFit(
                entry["fold"],
                date.fromisoformat(entry["test_start"]),
                date.fromisoformat(entry["test_end"]),
                date.fromisoformat(entry["train_end"]),
                tuple(entry["days"]),
                tuple(entry["test_days"]),
                model,
                offsets,
                entry.get("error"),
            )
        )
    return FoldNowcasts(variant, tuple(folds))


def run_command(variant: str | None) -> None:
    """`nowcast-fit --folds --variant <name>`."""
    if variant not in VARIANTS:
        typer.echo(f"--folds needs --variant {' or '.join(VARIANTS)}, not {variant!r}", err=True)
        raise typer.Exit(2)
    try:
        manifest = fit_folds(variant)
    except (nowcast_store.NoWideSource, BoardLagUnknown, FamilyAlreadyFrozen) as exc:
        typer.echo(f"refused: {exc}; nothing written to the models folder", err=True)
        raise typer.Exit(1) from exc
    folds = manifest["folds"]
    scored = sum(e["status"] == "scored" for e in folds)
    where = paths.data_dir() / "models" / COUNTRY / "v0" / "folds" / variant
    typer.echo(
        f"{variant}: {len(folds)} folds, {scored} scored and {len(folds) - scored} failed, "
        f"from {folds[0]['fold']} to {folds[-1]['fold']}: {where}"
    )


# ---------------------------------------------------------------- the live command (#796)


def logged_meetings() -> tuple[list[tuple[date, str]], int]:
    """(date, venue) of every development day folder's logs under `odds_snapshots/jra/`, and how
    many holdout day folders were skipped: those are dropped by their name, never listed."""
    root = paths.odds_snapshot_path("jra", "_", "_").parent.parent
    meetings, held = [], 0
    for child in sorted(root.iterdir()) if root.is_dir() else ():
        try:
            day = date.fromisoformat(child.name)
        except ValueError:
            continue
        if is_holdout_day(COUNTRY, day):
            held += 1
            continue
        if child.is_dir():
            suffix = ".jsonl.gz"
            meetings += [(day, f.name[: -len(suffix)]) for f in sorted(child.glob(f"*{suffix}"))]
    return meetings, held


def live_family_spec(*, bands: Sequence[float], prior_n: float) -> dict:
    """The live fit's pre-registered spec, frozen before any day is read."""
    return {
        "family_id": LIVE_FAMILY_ID,
        "ticket": LIVE_TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "purpose": "the live nowcast current.json points at: history ages from the JRA-VAN "
        "history, ages under T-6 from our logged development days (owner decision 3a, D2 as "
        "amended 2026-11-29)",
        "grid": [*AGES, *LIVE_LOGGED_AGES],
        "history": {
            "pools": list(POOLS),
            "ages": list(AGES),
            "days": "every development JRA-VAN day file (full era; holdout days dropped by name)",
            "era": "D10 as amended 2026-11-29 (full era term): pre-2014 moves less the "
            "least-squares era offset per (pool, age) fitted with the band means (era_offsets)",
            "boards": "history_checkpoint T-11 and T-6 under the measured lag file; final: each "
            "combination's latest row",
        },
        "logged": {
            "pools": list(LIVE_POOLS),
            "ages": {
                pool: list(_logged_ages(pool, LIVE_LOGGED_AGES)) for pool in LIVE_POOLS
            },  # the pools the history has no series for come from the logs at every age
            "days": "every development day folder under odds_snapshots/jra/ (holdout folders "
            "dropped by name); post times from the races.json sidecar, else HKTrack's card",
            "board": "age k: among rows captured before the post whose page clock "
            "(source_update_utc) is at or before post - k, each combination's latest by "
            "availability (fetched_utc, else snapshot_utc); no page clock, no board",
            "final": "each combination's first final row (no page clock, 最終オッズ)",
            "staleness_limit": None,
        },
        "target": "y = ln O_final - ln O_age on the low figure",
        "cells": "(pool, age, band), each (pool, age) from one source; NowcastV0.fit's shrinkage "
        "to the (pool, age) prior",
        "bands": [float(b) for b in bands],
        "prior_n": float(prior_n),
        "max_board_age_s_applied": False,
        "record": "one per fit_id; an unchanged refit appends nothing",
    }


def _logged_builds(meetings: Sequence[tuple[date, str]]) -> dict[str, str]:
    """The data build of the logged meetings: a digest of each log's name and content sha256."""
    digest = hashlib.sha256()
    for day, venue in sorted(meetings):
        path = paths.odds_snapshot_path("jra", day.isoformat(), venue)
        content = file_digest(path) if path.is_file() else "missing"
        digest.update(f"{day.isoformat()}:{venue}:{content}\n".encode())
    build = f"odds_snapshots/jra@{digest.hexdigest()[:16]}"
    return {"jra_odds_snapshots": f"{build} ({len(meetings)} meetings)"}


def _live_record(*, status, params, builds, git_sha) -> RunRecord:
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=LIVE_FAMILY_ID,
        variant="live",
        ticket=LIVE_TICKET,
        git_sha=git_sha,
        data_builds=builds,
        sources=(SOURCE, *LOGGED_SOURCES),
        fold_scheme="none (one fit on every development day)",
        components={"drift": "models.v0.nowcast_folds.live_fit"},
        params=params,
        metrics=(),
        status=status,
    )


def fit_live() -> dict:
    """Fit the live nowcast, write it and its manifest, record it once per fit_id, and point
    current.json's "nowcast" at it with the replaced value as "previous_nowcast"; returns the
    manifest. Raises BoardLagUnknown or FamilyAlreadyFrozen before any day is read, and re-raises
    (after one failed record) when the fit fails."""
    pointer = current_pointer()
    cfg = config.load_country_yaml(COUNTRY, CONFIG_STEM)
    bands = tuple(float(b) for b in cfg["bands"])
    prior_n = float(cfg["prior_n"])
    lag = load_board_lag()
    registry = default_registry(COUNTRY)
    registry.freeze_family(LIVE_FAMILY_ID, live_family_spec(bands=bands, prior_n=prior_n))
    files, held_history = development_files(FULL_ERA)
    meetings, held_logged = logged_meetings()
    git_sha = _git_sha() or "unknown"
    common = {
        "grid": [*AGES, *LIVE_LOGGED_AGES],
        "bands": list(bands),
        "prior_n": prior_n,
        "lag_s": lag.lag_s,
        "post_close_min": lag.post_close_min,
        "logged_meetings": [f"{d.isoformat()}:{v}" for d, v in meetings],
        "max_board_age_s_applied": False,
    }
    digests: dict[str, str] = {}
    try:
        stats = {}
        for day, path in files:
            digests[day] = file_digest(path)
            stats[day] = day_stats(path, lag=lag, bands=bands, digest=digests[day])
        builds = {**_builds(list(digests), digests), **_logged_builds(meetings)}
        model, sources = _live(
            stats, meetings, logged_ages=LIVE_LOGGED_AGES, bands=bands, prior_n=prior_n
        )
        del stats
    except Exception as exc:
        hashed = len(digests) == len(files)
        builds = _builds(list(digests), digests) if hashed else nowcast_store.unhashed_builds(files)
        params = {**common, "fit_id": "", "error": f"{type(exc).__name__}: {exc}"}
        record = _live_record(status="failed", params=params, builds=builds, git_sha=git_sha)
        _append(registry, record)
        write_summary(registry, summary_dir(COUNTRY))
        raise

    folder = pointer.parent
    fit_path = folder / f"nowcast-{model.fit_id}.json"
    write_report(fit_path, model.to_json(), sources=(SOURCE,))
    params = {**common, "fit_id": model.fit_id, "cell_sources": sources}
    known = [
        r
        for r in registry.records(LIVE_FAMILY_ID)
        if r.status != "failed" and r.params.get("fit_id") == model.fit_id
    ]
    if known:
        run_id = _sha256(_canonical(_record_data(known[0])))
    else:
        record = _live_record(status="scored", params=params, builds=builds, git_sha=git_sha)
        run_id = _append(registry, record)
    write_summary(registry, summary_dir(COUNTRY))

    try:
        names = json.loads(pointer.read_text(encoding="utf-8"))
    except FileNotFoundError:
        names = {}
    if names.get("nowcast") != fit_path.name:
        names = {**names, "nowcast": fit_path.name, "previous_nowcast": names.get("nowcast")}
    manifest = {
        "fit_id": model.fit_id,
        "family_id": LIVE_FAMILY_ID,
        "ticket": LIVE_TICKET,
        "fit_path": str(fit_path),
        "cell_sources": sources,
        "days": list(model.days),
        "logged_meetings": common["logged_meetings"],
        "jravan_day_files": len(files),
        "holdout_days_skipped": {SOURCE: held_history, LOGGED_SOURCE: held_logged},
        "grid": list(model.grid.minutes),
        "config": {"bands": list(bands), "prior_n": prior_n},
        "lag": {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min},
        "max_board_age_s_applied": False,
        "data_builds": builds,
        "previous_nowcast": names.get("previous_nowcast"),
        "pointer": str(pointer),
        "run_id": run_id,
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path = folder / f"manifest-nowcast-live-{model.fit_id}.json"
    write_report(manifest_path, json.dumps(manifest, indent=2) + "\n", sources=(SOURCE,))
    nowcast_store._write_pointer(pointer, names)
    return manifest


def run_live_command() -> None:
    """`nowcast-fit --live`."""
    try:
        manifest = fit_live()
    except (BoardLagUnknown, FamilyAlreadyFrozen) as exc:
        typer.echo(f"refused: {exc}; nothing written to the models folder", err=True)
        raise typer.Exit(1) from exc
    logged = sum(v.startswith(LOGGED_SOURCE) for v in manifest["cell_sources"].values())
    typer.echo(
        f"live nowcast {manifest['fit_id']} ({logged} of {len(manifest['cell_sources'])} "
        f"(pool, age) from {len(manifest['logged_meetings'])} logged meetings): "
        f"{manifest['fit_path']}; current.json points at it, previous "
        f"{manifest['previous_nowcast']}"
    )
