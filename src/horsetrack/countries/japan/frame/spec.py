"""The frame's conventions (#893, docs/specs/frame.md): where it lives, what a block declares and
how a block reads its sources.

- `frame_dir()` is `<data dir>/processed/japan/frame`, refused inside the repository (D21). A
  block's file is `<panel>/<block>/<YYYY>.parquet` under it (`block_file`), YYYY the race_date's
  year.
- `Block` is one entry of a block module's `BLOCKS` tuple, `Column` one column it writes.
- `read_year` reads a store table over one year's development days on or after `start` (default
  FRAME_START; a long block such as `runs` passes an earlier one, #907)
  (`models.v0.store.read_store_table`: holdout days dropped, their row groups unread, narrowed by
  `where` in the scan), `read_undated` a whole table without a race day, and `count` records a
  count; all reach the build record of the block being built (`frame.build`). `read_static` reads
  a table with no race_date (a master, a pedigree) by key, column-scoped; `read_dividends` reads
  the jravan dividends (no race_date either) over the development days asked, by the race ids'
  days (#908); `read_file` reads a Parquet file that is not a store table (column-scoped, with
  filters) and records it as an input the same way; `add_input` records another file a block
  reads as an input (#899).
- `sharing()` (entered by `frame.build.build_year` around each run of consecutive named blocks of
  one module in a year) lets those blocks share one value through `shared(key, make)`, such as
  the year's boards every pair block reads (#1199); a block that uses a shared value calls
  `replay` with what computing it read and counted (kept with the value via `collecting(into)`),
  so every block's build record still lists the inputs its rows come from. The values are freed
  when the run ends.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal, TypeVar

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.countries.japan.jravan import dividends
from horsetrack.countries.japan.models.v0.store import read_store_table

FRAME_START = date(2003, 10, 4)  # the first day of the JRA-VAN live-odds series
FRAME_SUBDIR = Path("processed") / "japan" / "frame"  # under the data dir
KEYS = ("race_id", "horse_id")
LABEL_PREFIX = "y_"
PANELS = ("runners", "pairs", "long")
RULES = ("avail", "static", "pending", "label")
KINDS = ("key", "feature", "label", "avail", "has")


def frame_dir() -> Path:
    """`<data dir>/processed/japan/frame`, resolved; DataDirInsideRepo if it is in the repo."""
    return paths.outside_repo(paths.data_dir() / FRAME_SUBDIR, what="the frame dir")


@dataclass(frozen=True)
class Column:
    """A column a block writes: `source` is `<source>/<table>.<column>` or a short text, `rule`
    the availability rule in words with its origin."""

    name: str
    kind: Literal["key", "feature", "label", "avail", "has"]
    dtype: str
    source: str
    rule: str
    approximations: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"column {self.name!r}: kind {self.kind!r} is not one of {KINDS}")
        # a label column is named y_...; a y_ column is a label or a label block's y_has_ flag
        labelled = self.name.startswith(LABEL_PREFIX)
        if labelled != (self.kind == "label") and not (labelled and self.kind == "has"):
            raise ValueError(f"column {self.name!r}: only a label (or its flag) is named y_...")


@dataclass(frozen=True)
class Block:
    """A block: `build(year, spine)` returns its rows of `year` (a DataFrame, or a pyarrow Table
    written as it is), and `columns()` declares every column it writes, keys included, in order. A
    `runners` block holds exactly the spine's rows; a `long` block is its own table, built from the
    year's spine (such as `captures`) or, with `from_spine` False, from its sources alone (`spine`
    is None) from its own `first_year` (such as `runs`, #907)."""

    name: str
    panel: Literal["runners", "pairs", "long"]
    rule: Literal["avail", "static", "pending", "label"]
    sources: tuple[str, ...]
    build: Callable[[int, pd.DataFrame | None], pd.DataFrame | pa.Table]
    columns: Callable[[], list[Column]]
    key: tuple[str, ...] = KEYS
    first_year: int = FRAME_START.year
    from_spine: bool = True

    def __post_init__(self) -> None:
        if self.panel not in PANELS or self.rule not in RULES:
            raise ValueError(f"block {self.name!r}: panel in {PANELS}, rule in {RULES}")
        if not self.from_spine and self.panel != "long":
            raise ValueError(f"block {self.name!r}: only a long block is built without the spine")
        if self.panel == "runners" and tuple(self.key) != KEYS:
            raise ValueError(f"block {self.name!r}: a runners block is keyed by {KEYS}")


def block_file(block: Block, year: int) -> Path:
    """The block's file of `year`, relative to the frame dir."""
    return Path(block.panel) / block.name / f"{year}.parquet"


@dataclass
class Collected:
    """What the block being built read (`read_year`: data-dir-relative path -> path) and counted."""

    inputs: dict[str, Path] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


_COLLECTED: ContextVar[Collected | None] = ContextVar("frame_collected", default=None)


@contextlib.contextmanager
def collecting(into: Collected | None = None) -> Iterator[Collected]:
    """Collect the reads and counts of the block built inside (the build's, per block), into
    `into` (adding to what it holds) when given, else into a new `Collected`."""
    token = _COLLECTED.set(collected := Collected() if into is None else into)
    try:
        yield collected
    finally:
        _COLLECTED.reset(token)


def replay(collected: Collected) -> None:
    """Add `collected`'s inputs and counts to the block being built (what computing a shared
    value read and counted, for each block that uses it)."""
    current = _COLLECTED.get()
    if current is not None:
        current.inputs.update(collected.inputs)
    for name, value in collected.counts.items():
        count(name, value)


_T = TypeVar("_T")
_SHARED: ContextVar[dict[Hashable, object] | None] = ContextVar("frame_shared", default=None)


@contextlib.contextmanager
def sharing() -> Iterator[None]:
    """Let the blocks built inside share values (`shared`); they are freed on exit."""
    token = _SHARED.set({})
    try:
        yield
    finally:
        _SHARED.reset(token)


def shared(key: Hashable, make: Callable[[], _T]) -> _T:
    """The value kept under `key` inside `sharing()`, `make()` the first time; outside it a new
    `make()` at every call. What computing it reads and counts is the caller's to `replay`."""
    values = _SHARED.get()
    if values is None:
        return make()
    if key not in values:
        values[key] = make()
    return values[key]  # type: ignore[return-value]


def read_year(
    table: str,
    *,
    columns: Sequence[str],
    year: int,
    source: str = "jravan",
    touches_price: bool = False,
    full_era: bool = False,
    where: ds.Expression | None = None,
    start: date = FRAME_START,
) -> pa.Table:
    """`read_store_table` of `table` over the development days of `year` on or after `start`
    (FRAME_START unless a block reads earlier runs), narrowed by `where` inside the scan; the file
    becomes an input of the block being built."""
    if year < start.year:
        raise ValueError(f"the read starts on {start.isoformat()}: no year {year}")
    _input(source, table)
    return read_store_table(
        table,
        columns=columns,
        start=max(date(year, 1, 1), start),
        end=date(year, 12, 31),
        touches_price=touches_price,
        where=where,
        source=source,
        full_era=full_era,
    )


def read_undated(table: str, *, columns: Sequence[str], source: str = "jravan") -> pa.Table:
    """The `columns` of a whole table without a race day (such as jravan `course_notes`, #915),
    which holds no holdout row to drop; the file becomes an input of the block being built."""
    if not columns:
        raise ValueError("columns are required: name the columns to read (no whole-table read)")
    schema = pq.read_schema(paths.data_dir() / "processed" / source / f"{table}.parquet")
    if "race_date" in schema.names:
        raise ValueError(f"{table} has race days: read it through read_year")
    return pq.read_table(_input(source, table), columns=list(columns))


def read_file(
    relative: str | Path, *, columns: Sequence[str], filters: list[tuple] | None = None
) -> pa.Table:
    """The Parquet file `relative` (to the data dir) read for `columns` and `filters`
    (`pyarrow.parquet.read_table`); the file becomes an input of the block being built."""
    path = paths.data_dir() / relative
    add_input(path)
    return pq.read_table(path, columns=list(columns), filters=filters)


def read_static(
    table: str, *, columns: Sequence[str], key: str, values: Sequence[str], source: str = "jravan"
) -> pa.Table:
    """The rows of a table with no race_date (a master, a pedigree) whose `key` is in
    `values`, holding exactly `columns` (the key among them); the file becomes an input of the
    block being built. Only the named columns and the matching rows are read."""
    return pq.read_table(
        _input(source, table), columns=list(columns), filters=[(key, "in", list(values))]
    )


def read_dividends(race_dates: Iterable[date], *, columns: Sequence[str]) -> pa.Table:
    """`jravan.dividends.read_dividends`: the jravan dividends of the development days among
    `race_dates`, holding exactly `columns`, no byte of a holdout day's row group read (#908); the
    file becomes an input of the block being built."""
    _input(dividends.SOURCE, dividends.NAME)
    return dividends.read_dividends(race_dates, columns=columns)


def _input(source: str, table: str) -> Path:
    """`<data dir>/processed/<source>/<table>.parquet`, recorded as an input of the block being
    built."""
    relative = Path("processed") / source / f"{table}.parquet"
    collected = _COLLECTED.get()
    if collected is not None:
        collected.inputs[relative.as_posix()] = paths.data_dir() / relative
    return paths.data_dir() / relative


def add_input(path: Path) -> None:
    """Make `path`, a file under the data dir, an input of the block being built (for a file a
    block reads other than through `read_year`, `read_static` or `read_file`)."""
    collected = _COLLECTED.get()
    if collected is not None:
        collected.inputs[path.relative_to(paths.data_dir()).as_posix()] = path


def count(name: str, value: int) -> None:
    """Add `value` to the count `name` of the block being built (its build record's `counts`)."""
    collected = _COLLECTED.get()
    if collected is not None:
        collected.counts[name] = collected.counts.get(name, 0) + int(value)
