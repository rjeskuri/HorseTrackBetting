"""The board capture panel (#899): the long block `captures`, one row per (race_id, horse_no,
stamp_utc) of every kept JRA-VAN history capture (`frame.checkpoints.kept_captures`) of the year's
spine days, and its reader `load_captures` (docs/specs/frame.md, "The capture panel").

- The lag is `board.snapshot.load_board_lag()`, read first: a missing lag file is
  `BoardLagUnknown` and nothing is written; the lag file is an input of the build record.
- Each spine day's `processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet` is read whole but
  column-scoped, one day at a time, and never opened for a holdout day (`is_holdout_day` on the
  file name's date, looked up at the call, whatever the spine handed in names). A missing day file
  is counted (`missing_day_file`), and so are the holdout days skipped (`holdout_day`).
- Rows come from the WIN and PLACE rows of the races on the spine: `win_odds`, `place_lo`,
  `place_hi` (float32), `scratched` (the WIN or PLACE row's status_raw, stripped, is 'SCR',
  '****' or '----', `checkpoints.is_scratch`; '0000', no votes, is none; #1020), the capture's
  `__pool__` investments, `avail_utc` (stamp + lag_s), `min_to_post` ((post - stamp) in minutes)
  and `horse_id`, the spine's runner of that horse_no (null where the spine has none, counted as
  `no_spine_runner`). A capture without WIN or PLACE rows adds no row.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.board.snapshot import (
    LAG_FILE,
    BoardLag,
    board_lag_path,
    load_board_lag,
)
from horsetrack.countries.japan.frame.checkpoints import is_scratch, kept_captures
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import Block, Column, add_input, count, frame_dir
from horsetrack.countries.japan.odds_log import POOL_TOTAL

CAPTURES = "captures"
COUNTRY = "japan"
KEY = ("race_id", "horse_no", "stamp_utc")
DAY_DIR = "odds_timeseries"  # under processed/jravan
POOL_COLUMNS = {
    "WIN": "win_pool_yen",
    "PLACE": "place_pool_yen",
    "BRACKET_QUINELLA": "bracket_pool_yen",
    "QUINELLA": "quinella_pool_yen",
}
_DAY_COLUMNS = [
    "race_id",
    "pool",
    "combination",
    "snapshot_utc",
    "post_utc",
    "odds",
    "odds_hi",
    "investment",
    "status_raw",
]
_CAPTURE = ["race_id", "stamp_utc"]
_UTC = "datetime64[us, UTC]"
_TIMES = "jravan/odds_timeseries.snapshot_utc"
_RULE = "boards.jravan_boards (availability.yaml): snapshot_utc + lag_s, no post-close row (#792)"
_DTYPES = {
    "race_id": "string",
    "horse_no": "int64",
    "stamp_utc": _UTC,
    "horse_id": "string",
    "kind": "string",
    "avail_utc": _UTC,
    "min_to_post": "float64",
    "win_odds": "float32",
    "place_lo": "float32",
    "place_hi": "float32",
    "scratched": "bool",
    **dict.fromkeys(POOL_COLUMNS.values(), "float64"),
}


def day_file(day: date) -> Path:
    """The JRA-VAN history day file of `day`."""
    return paths.processed_dir("jravan") / DAY_DIR / f"{day.isoformat()}.parquet"


def build_captures(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """The panel rows of the kept captures of `spine`'s development days of `year`."""
    lag = board_lag()  # BoardLagUnknown stops the build before any day is read
    runners = spine_runners(spine)
    parts = [_panel_rows(frame, lag, runners) for frame in read_days(year, spine, runners)]
    rows = [p for p in parts if not p.empty]
    if not rows:
        return _typed(pd.DataFrame({name: [] for name in _DTYPES}))
    panel = pd.concat(rows, ignore_index=True).sort_values(list(KEY), ignore_index=True)
    count("no_spine_runner", int(panel["horse_id"].isna().sum()))
    return panel


def board_lag() -> BoardLag:
    """The lag file's `BoardLag` (BoardLagUnknown without it), made an input of the build."""
    lag_path = paths.reports_dir() / LAG_FILE
    lag = load_board_lag(lag_path)
    add_input(lag_path)
    return lag


def pool_lags(pools: Iterable[str]) -> tuple[BoardLag, dict[str, BoardLag]]:
    """#1258: the logger lag model (`board.snapshot.load_board_lag()`: `reports/logger-board-
    lag.json`, family japan-logger-lag-v1, when it exists) and each of `pools`' own lag (the file's
    `pools[P]` entry, else its top level), the file made an input of the build (BoardLagUnknown
    without one)."""
    lag_path = board_lag_path()
    lag = load_board_lag(lag_path)
    lags = {pool: load_board_lag(lag_path, pool=pool) for pool in pools}
    add_input(lag_path)
    return lag, lags


def spine_runners(spine: pd.DataFrame) -> pd.DataFrame:
    """The spine's `race_id, horse_no, horse_id` where horse_no is known, horse_no as int64."""
    runners = spine.loc[spine["horse_no"].notna(), ["race_id", "horse_no", "horse_id"]]
    return runners.astype({"horse_no": "int64"})


def read_days(
    year: int, spine: pd.DataFrame, runners: pd.DataFrame, *, filters: list | None = None
) -> Iterator[pd.DataFrame]:
    """Each of `year`'s spine days' history rows (`_DAY_COLUMNS`, read with `filters`) of the
    races of `runners`, one day at a time. A holdout day's file is never opened (counted
    `holdout_day`), a missing one is counted (`missing_day_file`), each file read is an input."""
    races = set(runners["race_id"])
    days = sorted({d for d in pd.to_datetime(spine["race_date"]).dt.date if d.year == year})
    for day in days:
        if is_holdout_day(COUNTRY, day):
            count("holdout_day", 1)
            continue
        path = day_file(day)
        if not path.is_file():
            count("missing_day_file", 1)
            continue
        add_input(path)
        frame = pq.read_table(path, columns=_DAY_COLUMNS, filters=filters).to_pandas()
        yield frame.loc[frame["race_id"].isin(races)]


def _panel_rows(day: pd.DataFrame, lag: BoardLag, runners: pd.DataFrame) -> pd.DataFrame:
    """One day's panel rows, in the declared columns and dtypes."""
    return _typed(panel_values(day, lag, runners))


def panel_values(day: pd.DataFrame, lag: BoardLag, runners: pd.DataFrame) -> pd.DataFrame:
    """One day's panel rows (the declared columns among others) with the day's own number types:
    the prices before the block's float32 (the live ensemble inputs read them, #814)."""
    kept = kept_captures(day, lag=lag).rename(columns={"snapshot_utc": "stamp_utc"})
    horses = kept.loc[kept["pool"].isin(["WIN", "PLACE"]) & (kept["combination"] != POOL_TOTAL)]
    horses = horses.assign(horse_no=pd.to_numeric(horses["combination"], errors="coerce"))
    count("unreadable_horse_no", int(horses["horse_no"].isna().sum()))
    horses = horses.loc[horses["horse_no"].notna()].astype({"horse_no": "int64"})
    if horses.empty:
        return _typed(pd.DataFrame({name: [] for name in _DTYPES}))
    horses = horses.assign(scr=is_scratch(horses["status_raw"]))
    each = [*_CAPTURE, "horse_no"]
    win = _last(horses.loc[horses["pool"] == "WIN"], each)
    place = _last(horses.loc[horses["pool"] == "PLACE"], each)
    win = win[[*each, "kind", "post_utc", "odds", "scr"]].rename(
        columns={"odds": "win_odds", "scr": "win_scr"}
    )
    place = place[[*each, "kind", "post_utc", "odds", "odds_hi", "scr"]].rename(
        columns={"odds": "place_lo", "odds_hi": "place_hi", "scr": "place_scr", "kind": "p_kind"}
    )
    place = place.rename(columns={"post_utc": "p_post"})
    out = win.merge(place, on=each, how="outer")
    out["kind"] = out["kind"].fillna(out["p_kind"])
    out["post_utc"] = out["post_utc"].fillna(out["p_post"])
    scr = out["win_scr"].astype("boolean").fillna(False) | out["place_scr"].astype(
        "boolean"
    ).fillna(False)
    out["scratched"] = scr.astype(bool)
    totals = kept.loc[(kept["combination"] == POOL_TOTAL) & kept["pool"].isin(list(POOL_COLUMNS))]
    totals = _last(totals, [*_CAPTURE, "pool"])
    totals = totals.pivot(index=_CAPTURE, columns="pool", values="investment")
    totals = totals.reindex(columns=list(POOL_COLUMNS)).rename(columns=POOL_COLUMNS).reset_index()
    out = out.merge(totals, on=_CAPTURE, how="left")
    out = out.merge(runners, on=["race_id", "horse_no"], how="left", validate="many_to_one")
    stamp = out["stamp_utc"].astype(_UTC)
    out["avail_utc"] = stamp + timedelta(seconds=lag.lag_s)
    out["min_to_post"] = (out["post_utc"].astype(_UTC) - stamp).dt.total_seconds() / 60
    return out


def _last(rows: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """The last row of each `key` (at one stamp the later row wins, as on the board)."""
    return rows.drop_duplicates(key, keep="last")


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame`'s declared columns, in order, with their dtypes."""
    out = frame.loc[:, list(_DTYPES)].copy()
    for name, dtype in _DTYPES.items():
        if dtype == "string":
            out[name] = out[name].astype(object).where(out[name].notna(), None)
        else:
            out[name] = out[name].astype(dtype)
    return out.reset_index(drop=True)


def load_captures(
    years: Iterable[int] | None = None,
    *,
    columns: Sequence[str] | None = None,
    before: datetime | None = None,
) -> pd.DataFrame:
    """The capture panel of `years` (None: every year built), only `columns` (None: all), and with
    `before` (an aware datetime) only the rows with avail_utc <= before."""
    folder = frame_dir() / "long" / CAPTURES
    if years is None:
        files = sorted(folder.glob("[0-9][0-9][0-9][0-9].parquet")) if folder.is_dir() else []
    else:
        files = [folder / f"{y}.parquet" for y in sorted(set(years))]
        missing = [f.stem for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(
                f"no capture panel of {missing} under {folder}: run "
                f"`horsetrack japan frame build --block {CAPTURES}`"
            )
    wanted = list(_DTYPES) if columns is None else list(columns)
    unknown = [c for c in wanted if c not in _DTYPES]
    if unknown:
        raise ValueError(f"the capture panel has no column {unknown}")
    read = wanted if before is None or "avail_utc" in wanted else [*wanted, "avail_utc"]
    if before is not None and before.tzinfo is None:
        raise ValueError(f"before must be timezone-aware, got {before!r}")
    tables = []
    for path in files:
        table = pq.read_table(path, columns=read)
        if before is not None:
            cutoff = pa.scalar(before, type=table.schema.field("avail_utc").type)
            table = table.filter(pc.less_equal(table.column("avail_utc"), cutoff))
        tables.append(table.select(wanted))
    if not tables:
        return _typed(pd.DataFrame({name: [] for name in _DTYPES})).loc[:, wanted]
    # an empty year's string columns are null-typed: promote them
    return pa.concat_tables(tables, promote_options="default").to_pandas()


def _columns() -> list[Column]:
    def board(name: str, kind: str, dtype: str, source: str, note: str = "") -> Column:
        return Column(name, kind, dtype, source, _RULE, note=note)

    pools = [
        board(
            column,
            "feature",
            "float64",
            f"jravan/odds_timeseries.investment ({pool} {POOL_TOTAL})",
            "the capture's pool total; null where the capture has none",
        )
        for pool, column in POOL_COLUMNS.items()
    ]
    return [
        board("race_id", "key", "string", "jravan/odds_timeseries.race_id"),
        board("horse_no", "key", "int64", "jravan/odds_timeseries.combination (WIN, PLACE)"),
        board("stamp_utc", "key", "timestamp[us, UTC]", _TIMES, "the capture's stamp"),
        board(
            "horse_id",
            "feature",
            "string",
            "spine.horse_id by (race_id, horse_no)",
            "null where the spine has no runner of that horse_no",
        ),
        board(
            "kind",
            "feature",
            "string",
            _TIMES,
            "eve, morning or window (frame.checkpoints.kept_captures)",
        ),
        board("avail_utc", "avail", "timestamp[us, UTC]", _TIMES, "stamp_utc + lag_s"),
        board(
            "min_to_post",
            "feature",
            "float64",
            "jravan/odds_timeseries.post_utc - snapshot_utc",
            "minutes from the stamp to the scheduled post",
        ),
        board("win_odds", "feature", "float32", "jravan/odds_timeseries.odds (WIN)"),
        board("place_lo", "feature", "float32", "jravan/odds_timeseries.odds (PLACE)"),
        board("place_hi", "feature", "float32", "jravan/odds_timeseries.odds_hi (PLACE)"),
        board(
            "scratched",
            "feature",
            "bool",
            "jravan/odds_timeseries.status_raw (WIN, PLACE)",
            "true where the WIN or PLACE row's status_raw, stripped, is 'SCR', '****' or '----', "
            "else false",
        ),
        *pools,
    ]


BLOCKS = (
    Block(
        name=CAPTURES,
        panel="long",
        rule=block_rule("odds_timeseries"),
        sources=("jravan",),
        build=build_captures,
        columns=_columns,
        key=KEY,
    ),
)
