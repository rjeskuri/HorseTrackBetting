"""A scoped reader over the copied store for the v0 models (#114).

`read_store_table` reads `processed_dir(source)/<name>.parquet` through one open handle (`source`
defaults to `SOURCE`, 'jra'; `source='jravan'` reads the JRA-VAN copy): only the named columns,
with the inclusive date range, clamped to the file's own first and last race_date, and the
holdout exclusion pushed into the scan as one dataset expression
(`core.eval.holdout.file_development_filter`, #415: #71's `is_holdout_day`, looked up at call
time, so an open-ended `end=date.max` asks it only about the file's days). The scan is a
`ds.dataset` of the file's path served from that handle (`_Snapshot`, a one-file read-only
filesystem whose file is the handle itself, read by byte range), so the bounds and the rows come
from one snapshot (a file atomically replaced meanwhile is read as it was) and the read is a
dataset scan with the predicate as its filter, its rows in file order. No holdout row is
materialized. The scan skips each row group whose race_date statistics rule the predicate out,
and reads the column chunks of the others one by one (no pre-buffering, whose coalesced reads
could span a skipped group): a group holding one day (min == max, no null), as the jravan
builders write `final_odds`, `pool_votes`, `races`, `runners` (#502) and `career_counts`, the
JRDB builders `jrdb_pre_race`, `jrdb_post_race` and `jrdb_workouts` (#908), and the core build
writes the jra store's `meetings`, `races`, `runners` and `win_sales` (#510, a group per run of
one day in the table's order), is never opened when its day is a holdout day or outside the
range, so a development read decodes no byte of a holdout day there (D14). A group mixing days
(a store not yet rebuilt; `horse_runs`, follow-up #678), or without statistics, is still read
from disk and its holdout rows are dropped by the scan's filter. A read
that touches prices may not start before D10's price era (2014-06-07), whichever the source: the
requested start is checked, before any clamping. D10 as amended 2026-11-29 (#804, owner decision
3d, full era term; #805) lets a read that asks with `full_era=True` start earlier: pre-2014 races
enter with an era term (`price_era`, `with_era`) and their returns are measured at their own
takeout (`countries.japan.takeout.payout_rate`). The default stays the refusal, so every family
frozen under the original D10 reads exactly as it was frozen; holdout days are dropped either way.

When #46 lands, this may delegate to its `read_table`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from horsetrack.core.eval.holdout import file_development_filter
from horsetrack.core.paths import processed_dir

PRICE_ERA_START = date(2014, 6, 7)
COUNTRY = "japan"
SOURCE = "jra"
DATE_COLUMN = "race_date"
# Each column chunk read on its own: a pre-buffer coalesces nearby ranges, across a skipped group.
_SCAN_OPTIONS = ds.ParquetFragmentScanOptions(pre_buffer=False)


class PreReformPriceError(ValueError):
    """A price read or fit reaches before D10's price era (2014-06-07)."""


def _as_date(value: object) -> date:
    return pd.Timestamp(value).date()


def price_era(day: date) -> str:
    """'pre_reform' before PRICE_ERA_START (2014-06-07), 'reform' on and after it."""
    return "pre_reform" if _as_date(day) < PRICE_ERA_START else "reform"


def with_era(frame: pd.DataFrame, *, date_col: str = DATE_COLUMN) -> pd.DataFrame:
    """`frame` with `era_pre_reform` added (int8: 1 before PRICE_ERA_START, else 0), the era term
    of D10 as amended; `date_col` holds dates or timestamps. `frame` itself is not changed."""
    days = pd.to_datetime(frame[date_col])
    return frame.assign(era_pre_reform=(days < pd.Timestamp(PRICE_ERA_START)).astype("int8"))


def read_store_table(
    name: str,
    *,
    columns: Sequence[str],
    start: date,
    end: date,
    touches_price: bool,
    where: ds.Expression | None = None,
    source: str = SOURCE,
    full_era: bool = False,
) -> pa.Table:
    """Rows of the store table `name` with `start <= race_date <= end`, holding exactly `columns`
    in the order asked; holdout days are dropped. `where`, a dataset expression (it may name
    columns not read), narrows the rows further inside the scan. `source` names the store copy under
    `processed_dir` (default `SOURCE`, 'jra'). A price read (`touches_price`) starting before
    PRICE_ERA_START raises PreReformPriceError unless `full_era` (D10 as amended 2026-11-29)."""
    if columns is None or len(columns) == 0:
        raise ValueError("columns are required: name the columns to read (no whole-table read)")
    columns = list(columns)
    start, end = _as_date(start), _as_date(end)
    if touches_price and not full_era and start < PRICE_ERA_START:
        raise PreReformPriceError(
            f"a price read may not start before {PRICE_ERA_START.isoformat()} (D10), "
            f"got start {start.isoformat()}"
        )

    path = str(processed_dir(source) / f"{name}.parquet")
    with pa.memory_map(path) as handle:  # the file's bounds and its scan: one snapshot
        snapshot = pafs.PyFileSystem(_Snapshot(path, handle))
        dataset = ds.dataset(path, filesystem=snapshot, format="parquet")
        available = set(dataset.schema.names)
        missing = [c for c in columns if c not in available]
        if missing:
            raise KeyError(f"{name} has no column(s): {', '.join(missing)}")
        if DATE_COLUMN not in available:
            raise ValueError(f"{name} has no {DATE_COLUMN} column to scope the read by")
        keep = file_development_filter(
            handle, COUNTRY, start=start, end=end, where=where, column=DATE_COLUMN
        )
        return dataset.to_table(columns=columns, filter=keep, fragment_scan_options=_SCAN_OPTIONS)


class _Snapshot(pafs.FileSystemHandler):
    """A read-only filesystem holding the one file `path`, served by the open handle `handle`
    itself (positional reads of the byte ranges asked, never a buffer of the whole file): a
    dataset of `path` on it reads the snapshot the handle opened, even after the file is
    atomically replaced on disk."""

    def __init__(self, path: str, handle: pa.NativeFile) -> None:
        self.path = path
        self.handle = handle
        self.size = handle.size()

    def get_type_name(self) -> str:
        return "snapshot"

    def normalize_path(self, path: str) -> str:
        return path

    def get_file_info(self, paths: list[str]) -> list[pafs.FileInfo]:
        return [
            pafs.FileInfo(p, pafs.FileType.File, size=self.size)
            if p == self.path
            else pafs.FileInfo(p, pafs.FileType.NotFound)
            for p in paths
        ]

    def get_file_info_selector(self, selector: pafs.FileSelector) -> list[pafs.FileInfo]:
        raise NotImplementedError("a snapshot holds one file and lists no directory")

    def open_input_file(self, path: str) -> pa.NativeFile:
        if path != self.path:
            raise FileNotFoundError(path)
        return self.handle

    def open_input_stream(self, path: str) -> pa.NativeFile:
        raise NotImplementedError("a snapshot is read by byte range, not as a stream")

    def _read_only(self, *args: object, **kwargs: object) -> None:
        raise PermissionError("a store snapshot is read-only")

    create_dir = delete_dir = delete_dir_contents = delete_root_dir_contents = _read_only
    delete_file = move = copy_file = open_output_stream = open_append_stream = _read_only
