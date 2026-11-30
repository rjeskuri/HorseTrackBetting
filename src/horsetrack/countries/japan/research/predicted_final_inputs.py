"""#713's races (`predicted_final.RaceInput`) read from one day file at the honest checkpoints, and
the #798 re-run over them (`run_v2`, `horsetrack japan predicted-final run --v2`).

`race_inputs(day_file, *, lag, checkpoints=(11, 6), pools=POOLS)` reads one day file,
`processed/<source>/odds_timeseries/<YYYY-MM-DD>.parquet` (`logger.compact.SCHEMA` columns),
column-scoped and limited to the rows of `pools` (WIN, PLACE and Wide; #816 adds the QUINELLA and
BRACKET_QUINELLA rows, which only fill the boards' `quinella` and `bracket`), and yields one
RaceInput per race:

- a holdout day's file (`is_holdout_day` on its name) yields nothing and is never opened (D14);
- boards[k], the board named T-k, for each k of `checkpoints` that has one. A JRA-VAN file
  (`jravan`): `board.snapshot.history_checkpoint` under `lag`, the latest rows stamped at or
  before post - k and not inside post_close_min, available at stamp + lag_s (owner decision 3a: no
  post-close capture is a checkpoint board). A logged development day (`jra`, one the JRA-VAN
  export lacks): `live_checkpoint` at now = post - k, so only the rows fetched by then. Only each
  key's latest row the checkpoint could use is handed to it, which picks among those what it would
  among every row. A race without one post time has no board;
- final: each combination's latest row (`is_final_capture`), the final the fold fits read;
- race_class, surface and meeting_id from the source's `races.parquet`, paid (every pool) from its
  `dividends.parquet` and the brackets from its `runners.parquet` when it has one. The three tables
  are read once per process (column-scoped, holdout days' rows dropped) and filtered per day.

`run_v2` refuses (`FamilyNotFrozen`) before it reads the lag, the fits or a day file unless every
v2 family is frozen, then feeds `predicted_final.run_study` (the `V2` keywords) the day files from
the first fold's test start: every JRA-VAN day file and each logged development day the export
lacks, one at a time, each race projected by its fold's fit (`nowcast_folds.load_folds` of
`V2_NOWCAST_VARIANT`). A run that fails after that appends one failed record per (family, k).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.board.snapshot import (
    HISTORY_CHECKPOINTS,
    PLACE,
    WIDE,
    WIN,
    BoardLag,
    RaceBoard,
    board_at,
    history_checkpoint,
    live_checkpoint,
    load_board_lag,
)
from horsetrack.countries.japan.models.v0.nowcast_folds import load_folds
from horsetrack.countries.japan.odds_log import POOL_TOTAL
from horsetrack.countries.japan.research import predicted_final as pf

COUNTRY = pf.COUNTRY
JRAVAN = "jravan"  # the JRA-VAN export; any other source is a logged day, read live
POOLS = (WIN, PLACE, WIDE)
COLUMNS = [
    "race_id",
    "pool",
    "combination",
    "snapshot_utc",
    "fetched_utc",
    "post_utc",
    "odds",
    "odds_hi",
    "investment",
    "status_raw",
    "is_final_capture",
]
_KEYS = ["race_id", "pool", "combination", "snapshot_utc", "fetched_utc", "post_utc", "investment"]
CARD_COLUMNS = ["race_id", "meeting_id", "race_class", "surface"]
PAID_COLUMNS = ["race_id", "pool", "combination", "dividend", "is_refund"]
RUNNER_COLUMNS = ["race_id", "horse_no", "bracket", "is_scratched"]


def _is_held(day: str) -> bool:
    try:
        return is_holdout_day(COUNTRY, date.fromisoformat(day))
    except ValueError:
        return False


def _development(table: pa.Table) -> pa.Table:
    """The rows whose race id ('jra:<date>:...') names no holdout day."""
    days = pc.utf8_slice_codeunits(table["race_id"], 4, 14)
    held = [d for d in pc.unique(days).to_pylist() if d is not None and _is_held(d)]
    if not held:
        return table
    return table.filter(pc.invert(pc.is_in(days, value_set=pa.array(held, pa.string()))))


@lru_cache(maxsize=2)
def _read_tables(store: str, stamp: tuple) -> tuple[pa.Table, pa.Table, pa.Table | None]:
    """The store's card, dividends and runner columns; `stamp` (the files' sizes and times) keys
    the cache, so a rewritten table is read again."""
    base = Path(store)
    races = _development(pq.read_table(base / "races.parquet", columns=CARD_COLUMNS))
    paid = _development(pq.read_table(base / "dividends.parquet", columns=PAID_COLUMNS))
    runners = base / "runners.parquet"
    if not runners.is_file():
        return races, paid, None
    return races, paid, _development(pq.read_table(runners, columns=RUNNER_COLUMNS))


def _tables(store: Path) -> tuple[pa.Table, pa.Table, pa.Table | None]:
    files = [store / f"{name}.parquet" for name in ("races", "dividends", "runners")]
    stamp = tuple((f.stat().st_mtime_ns, f.stat().st_size) if f.is_file() else None for f in files)
    return _read_tables(str(store), stamp)


def _store_rows(store: Path, race_ids: list[str]):
    """(card, dividends, brackets) by race id for the day's races."""
    races, paid, runners = _tables(store)
    ids = pa.array(race_ids, pa.string())
    cards = {
        row["race_id"]: row
        for row in races.filter(pc.is_in(races["race_id"], value_set=ids)).to_pylist()
    }
    own = paid.filter(pc.is_in(paid["race_id"], value_set=ids)).to_pandas()
    own["race_id"] = own["race_id"].astype(object)  # pandas 3: Arrow-backed strings
    dividends = {
        str(race_id): rows.reset_index(drop=True)
        for race_id, rows in own.groupby("race_id", sort=False)
    }
    brackets: dict[str, dict[int, int]] = defaultdict(dict)
    if runners is not None:
        for row in runners.filter(pc.is_in(runners["race_id"], value_set=ids)).to_pylist():
            if (
                row["horse_no"] is not None
                and row["bracket"] is not None
                and not row["is_scratched"]
            ):
                brackets[row["race_id"]][int(row["horse_no"])] = int(row["bracket"])
    return cards, dividends, brackets


def _post_times(keys: pd.DataFrame) -> pd.Series:
    """race_id -> post_utc for the races whose rows agree on one post time."""
    grouped = keys.groupby("race_id", sort=True)["post_utc"]
    first = grouped.first()
    return first[(grouped.nunique(dropna=False) == 1) & first.notna()]


def _positions(
    keys: pd.DataFrame, post: pd.Series, *, k: int, lag: BoardLag, history: bool
) -> np.ndarray:
    """The file positions of each (race, pool, combination)'s latest row the T-k checkpoint could
    put on its board (the module docstring's rule)."""
    snap, fetched = keys["snapshot_utc"], keys["fetched_utc"]
    has_fetch = fetched.notna()
    cutoff = post - pd.Timedelta(minutes=k)
    if history:
        shift = pd.Timedelta(seconds=lag.lag_s)
        closes = post - pd.Timedelta(minutes=lag.post_close_min)
        available = fetched.where(has_fetch, snap + shift)
        usable = (has_fetch | (snap <= closes)) & (available <= cutoff + shift)
    else:
        available = fetched
        usable = has_fetch & (fetched <= cutoff) & (snap <= cutoff)
    no_total = (keys["combination"] == POOL_TOTAL) & keys["investment"].isna()
    usable &= available.notna() & ~no_total
    rows = keys.loc[usable, ["race_id", "pool", "combination"]].assign(_at=available[usable])
    rows = rows.sort_values("_at", kind="stable")
    latest = rows.groupby(["race_id", "pool", "combination"], sort=False).tail(1)
    return np.sort(latest.index.to_numpy())


def _by_race(table: pa.Table) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in table.to_pylist():
        out[row["race_id"]].append(row)
    return out


def _final(rows: list[dict], race_id: str, post) -> RaceBoard | None:
    """The board of each combination's latest row (the store's final)."""
    times = [row["fetched_utc"] or row["snapshot_utc"] for row in rows]
    times = [t for t in times if t is not None]
    board = board_at(rows, race_id, max(times), post_utc=post) if times else None
    return None if board is None else replace(board, final=True)


def race_inputs(
    day_file: Path | str,
    *,
    lag: BoardLag,
    checkpoints: Sequence[int] = HISTORY_CHECKPOINTS,
    pools: Sequence[str] = POOLS,
) -> Iterator[pf.RaceInput]:
    """One RaceInput per race of the day file (module docstring); none for a holdout day."""
    day_file = Path(day_file)
    day = date.fromisoformat(day_file.stem)
    if is_holdout_day(COUNTRY, day):
        return  # D14: a holdout day's file is never opened
    store = day_file.parent.parent
    history = store.name == JRAVAN
    table = pq.read_table(day_file, columns=COLUMNS, filters=[("pool", "in", list(pools))])
    if table.num_rows == 0:
        return
    keys = table.select(_KEYS).to_pandas()
    keys["race_id"] = keys["race_id"].astype(object)
    posts = _post_times(keys)
    post = keys["race_id"].map(posts)
    boards: dict[str, dict[int, RaceBoard]] = defaultdict(dict)
    for k in checkpoints:
        chosen = table.take(_positions(keys, post, k=k, lag=lag, history=history))
        for race_id, rows in _by_race(chosen).items():
            at = pd.Timestamp(posts[race_id]).to_pydatetime()
            if history:
                board = history_checkpoint(rows, race_id, post_utc=at, k=k, lag=lag)
            else:
                now = at - timedelta(minutes=k)
                board = live_checkpoint(rows, race_id, post_utc=at, k=k, now=now)
            if board is not None:
                boards[race_id][k] = board
    finals = _by_race(table.filter(pc.equal(table["is_final_capture"], True)))
    race_ids = sorted(set(keys["race_id"]))
    cards, dividends, brackets = _store_rows(store, race_ids)
    empty = pd.DataFrame({c: pd.Series(dtype=object) for c in PAID_COLUMNS})
    for race_id in race_ids:
        card = cards.get(race_id, {})
        at = pd.Timestamp(posts[race_id]).to_pydatetime() if race_id in posts.index else None
        yield pf.RaceInput(
            race_id=race_id,
            race_date=day,
            meeting_id=card.get("meeting_id") or race_id.rsplit(":", 1)[0],
            race_class=card.get("race_class") or "",
            surface=card.get("surface") or "",
            boards=dict(boards.get(race_id, {})),
            final=_final(finals.get(race_id, []), race_id, at),
            paid=dividends.get(race_id, empty),
            brackets=dict(brackets.get(race_id, {})),
        )


# --------------------------------------------------------------------------- the #798 run


def _day_files(source: str) -> dict[date, Path]:
    folder = paths.processed_dir(source) / "odds_timeseries"
    out = {}
    for path in sorted(folder.glob("*.parquet")) if folder.is_dir() else []:
        try:
            out[date.fromisoformat(path.stem)] = path
        except ValueError:
            continue
    return out


def v2_day_files(start: date) -> tuple[list[Path], int]:
    """The day files of the run from `start`, by day: the JRA-VAN file, else our logged day's
    compacted file; and how many holdout days were left out (by name, never opened)."""
    chosen = {**_day_files("jra"), **_day_files(JRAVAN)}  # the JRA-VAN export first
    days = sorted(d for d in chosen if d >= start)
    keep = [d for d in days if not is_holdout_day(COUNTRY, d)]
    return [chosen[d] for d in keep], len(days) - len(keep)


def _failed(registry: Registry, specs, error: str) -> None:
    """One failed record per (family, checkpoint) of a run that broke after its inputs loaded."""
    for family_id in specs:
        for k in pf.V2["checkpoints"]:
            label = pf.selection_label(k)
            registry.append(
                RunRecord(
                    hypothesis_id=pf.HYPOTHESIS_ID,
                    family_id=family_id,
                    variant=label,
                    ticket=pf.V2_TICKET,
                    git_sha=_git_sha() or "unknown",
                    data_builds={},
                    sources=tuple(pf.SOURCES),
                    fold_scheme=pf.V2_FOLD_SCHEME,
                    components={},
                    params={"checkpoint_min": k, "selection": label, "error": error},
                    metrics=(),
                    status="failed",
                )
            )


def run_v2(
    *,
    registry: Registry | None = None,
    out_dir: Path | str | None = None,
    seed: int = pf.DEFAULT_SEED,
    n_boot: int = pf.DEFAULT_N_BOOT,
) -> tuple[pf.StudyResult, dict[str, int]]:
    """The #798 run over the local store (module docstring); returns the result and the inputs'
    counts (day files, holdout days left out)."""
    registry = default_registry(COUNTRY) if registry is None else registry
    specs = pf.family_specs(**pf.V2)
    pf._check_frozen(registry, specs)
    lag = load_board_lag()
    folds = load_folds(pf.V2_NOWCAST_VARIANT)
    files, held = v2_day_files(min(fold.test_start for fold in folds.folds))
    races = (race for path in files for race in race_inputs(path, lag=lag))
    try:
        result = pf.run_study(
            races=races,
            nowcast_for=folds.nowcast_for,
            registry=registry,
            out_dir=paths.reports_dir() if out_dir is None else out_dir,
            seed=seed,
            n_boot=n_boot,
            **pf.V2,
        )
    except (pf.FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        _failed(registry, specs, f"{type(exc).__name__}: {exc}")
        raise
    return result, {"day files": len(files), "holdout days left out": held}
