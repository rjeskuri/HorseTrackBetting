"""JV-Data records -> named byte arrays, the converters on them, and the families' output helpers.

`decode` slices a record type's bytes with the layout `spec.record_spec` reads, as
`countries/japan/jrdb/parse.py` does: the records become one uint8 matrix and every leaf item is a
fixed-width view of its columns, an `S<length>` array shaped (n,), (n, repeat) or
(n, repeat, sub-repeat) (a repeat of 1 adds no axis). Keys are a top-level item's name or
`group/sub`; a name that occurs again at the same level is `name#2`, `name#3`. Items named `予備`
and the record separator (the layout's last item) are left out. Records split on LF (a CR before
it is dropped), empty lines are skipped and the last record may lack its separator. Each record
must be `spec.length - 2` bytes (else `RecordLengthError`) and start with `spec.record_type` (else
`RecordTypeError`); both are `ValueError`s carrying the 1-based `record` number.

`iter_file` streams a file in chunks of whole records, so a multi-GB file decodes in bounded
memory; `iter_lines` yields the same chunks undecoded, for `decode_lines` to decode a selection of
them, `check_types` checks their record type alone, and `leaf_bytes` gives a leaf's byte range, to
read one item before the width check. `text`,
`integer` and `scaled` convert each distinct value once and keep the input shape.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.jravan.spec import SEPARATOR_BYTES, Item, RecordSpec

SOURCE = "jravan"
ENCODING = "cp932"
TRIM = " 　"  # half- and full-width spaces
RESERVE = "予備"
CHUNK_BYTES = 16 * 1024 * 1024  # a chunk's raw bytes at most (an H6 record alone is ~100 KB)
_DAY = "__day__"  # `day_slices`' stand-in day column, never written

_INTEGER = re.compile(rb" *([+-]?) *([0-9]+) *")

Arrays = dict[str, np.ndarray]


class RecordLengthError(ValueError):
    """A record whose data width is not the layout's (a file of another type, or one cut off)."""

    def __init__(self, record_type: str, record: int, length: int, expected: int) -> None:
        super().__init__(
            f"{record_type} record {record}: {length} data bytes, the layout has {expected}"
        )
        self.record_type = record_type
        self.record = record
        self.length = length
        self.expected = expected


class RecordTypeError(ValueError):
    """A record that does not start with the layout's record type (of the layout's width when
    raised by `decode`, which checks the width first; of any width by `check_types`)."""

    def __init__(self, record_type: str, record: int, found: str) -> None:
        super().__init__(
            f"{record_type} record {record}: the record type is {found!r}, not {record_type!r}"
        )
        self.record_type = record_type
        self.record = record
        self.found = found


# ------------------------------------------------------------------------------------------------
# Decoding


@dataclass(frozen=True)
class _Leaf:
    key: str
    base: int  # 0-based offset of the top-level item in the record
    repeat: int  # the top-level item's repeat
    stride: int  # the top-level item's width of one occurrence
    offset: int  # 0-based offset of the leaf in one occurrence (0 for a plain item)
    sub_repeat: int
    length: int

    def shape(self, n: int) -> tuple[int, ...]:
        return (
            (n,)
            + ((self.repeat,) if self.repeat > 1 else ())
            + ((self.sub_repeat,) if self.sub_repeat > 1 else ())
        )


def _named(items: tuple[Item, ...]) -> list[tuple[str, Item]]:
    """Each item but the reserves, under its name or `name#k` for its k-th occurrence."""
    seen: dict[str, int] = {}
    out = []
    for item in items:
        if item.name == RESERVE:
            continue
        seen[item.name] = seen.get(item.name, 0) + 1
        k = seen[item.name]
        out.append((item.name if k == 1 else f"{item.name}#{k}", item))
    return out


@lru_cache(maxsize=64)
def _leaves(spec: RecordSpec) -> tuple[_Leaf, ...]:
    leaves = []
    for name, item in _named(spec.items[:-1]):  # the last item is the separator
        base = item.start - 1
        if not item.items:
            leaves.append(_Leaf(name, base, item.repeat, item.length, 0, 1, item.length))
            continue
        for sub_name, sub in _named(item.items):
            leaves.append(
                _Leaf(
                    f"{name}/{sub_name}",
                    base,
                    item.repeat,
                    item.length,
                    sub.start - 1,
                    sub.repeat,
                    sub.length,
                )
            )
    return tuple(leaves)


def leaf_axes(spec: RecordSpec) -> dict[str, int]:
    """Each `decode` key of `spec`, in layout order, with its number of repeat axes (0-2)."""
    return {leaf.key: (leaf.repeat > 1) + (leaf.sub_repeat > 1) for leaf in _leaves(spec)}


def leaf_bytes(spec: RecordSpec, key: str) -> slice:
    """The 0-based byte range of the `decode` key `key` in a record (a repeated leaf is a
    `ValueError`, an unknown key a `KeyError`)."""
    for leaf in _leaves(spec):
        if leaf.key == key:
            if leaf.repeat > 1 or leaf.sub_repeat > 1:
                raise ValueError(f"{spec.record_type} item {key!r} is repeated")
            start = leaf.base + leaf.offset
            return slice(start, start + leaf.length)
    raise KeyError(f"{spec.record_type} has no item {key!r}")


def _lines(data: bytes) -> list[bytes]:
    lines = (line[:-1] if line.endswith(b"\r") else line for line in data.split(b"\n"))
    return [line for line in lines if line]


def _decode_lines(
    lines: list[bytes], spec: RecordSpec, first: int = 1, numbers: Sequence[int] | None = None
) -> Arrays:
    """`lines` (records without separators), numbered from `first`, or each by `numbers`."""

    def number(i: int) -> int:
        return first + i if numbers is None else int(numbers[i])

    width = spec.length - SEPARATOR_BYTES
    lengths = np.fromiter(map(len, lines), dtype=np.int64, count=len(lines))
    wrong = np.flatnonzero(lengths != width)
    if wrong.size:
        i = int(wrong[0])
        raise RecordLengthError(spec.record_type, number(i), int(lengths[i]), width)
    n = len(lines)
    matrix = np.frombuffer(b"".join(lines), dtype=np.uint8).reshape(n, width)
    prefix = np.frombuffer(spec.record_type.encode("ascii"), dtype=np.uint8)
    other = np.flatnonzero((matrix[:, : prefix.size] != prefix).any(axis=1))
    if other.size:
        i = int(other[0])
        found = bytes(matrix[i, : prefix.size]).decode("ascii", errors="replace")
        raise RecordTypeError(spec.record_type, number(i), found)
    out: Arrays = {}
    for leaf in _leaves(spec):
        block = matrix[:, leaf.base : leaf.base + leaf.repeat * leaf.stride]
        block = block.reshape(n, leaf.repeat, leaf.stride)
        part = block[:, :, leaf.offset : leaf.offset + leaf.sub_repeat * leaf.length]
        view = np.ascontiguousarray(part).view(f"S{leaf.length}")
        out[leaf.key] = view.reshape(leaf.shape(n))
    return out


def decode(data: bytes, spec: RecordSpec) -> Arrays:
    """One `S<length>` array per leaf item of every record in `data` (see the module docstring)."""
    return _decode_lines(_lines(data), spec)


def decode_lines(
    lines: list[bytes], spec: RecordSpec, numbers: Sequence[int] | None = None
) -> Arrays:
    """`decode` of `lines` (records without separators, as `iter_lines` yields them); the errors
    carry each line's 1-based record number from `numbers` (default 1, 2, ...)."""
    if numbers is not None and len(numbers) != len(lines):
        raise ValueError(f"{len(numbers)} record numbers for {len(lines)} lines")
    return _decode_lines(lines, spec, numbers=numbers)


def check_types(lines: list[bytes], spec: RecordSpec, first: int = 1) -> None:
    """Raise `RecordTypeError` for the first of `lines` (numbered from `first`) that does not start
    with `spec.record_type`, whatever its width; `found` is what it starts with (all of it when
    shorter than the type). `decode` checks the width first; this checks nothing else."""
    prefix = spec.record_type.encode("ascii")
    for i, line in enumerate(lines):
        if not line.startswith(prefix):
            found = line[: len(prefix)].decode("ascii", errors="replace")
            raise RecordTypeError(spec.record_type, first + i, found)


def iter_file(path: Path, spec: RecordSpec, *, chunk_records: int = 20_000) -> Iterator[Arrays]:
    """`decode`-shaped dicts of at most `chunk_records` records each (fewer when that many would
    exceed `CHUNK_BYTES`), in file order, read lazily; record numbers in errors count the file."""
    for first, lines in iter_lines(path, spec, chunk_records=chunk_records):
        yield _decode_lines(lines, spec, first)


def iter_lines(
    path: Path, spec: RecordSpec, *, chunk_records: int = 20_000
) -> Iterator[tuple[int, list[bytes]]]:
    """`iter_file`'s chunks undecoded: each chunk's records as lines without separators (empty
    lines skipped, nothing checked), with the file's 1-based record number of its first line."""
    if chunk_records < 1:
        raise ValueError(f"chunk_records must be at least 1, got {chunk_records}")
    per_chunk = max(1, min(chunk_records, CHUNK_BYTES // spec.length))
    read_bytes = per_chunk * spec.length
    first = 1
    pending: list[bytes] = []
    tail = b""
    with open(path, "rb") as handle:
        while block := handle.read(read_bytes):
            parts = (tail + block).split(b"\n")
            tail = parts.pop()
            parts = [p[:-1] if p.endswith(b"\r") else p for p in parts]
            pending.extend(p for p in parts if p)
            while len(pending) >= per_chunk:
                batch, pending = pending[:per_chunk], pending[per_chunk:]
                yield first, batch
                first += len(batch)
    pending.extend(_lines(tail))
    if pending:
        yield first, pending


# ------------------------------------------------------------------------------------------------
# Converters


def _by_value(raw: np.ndarray, convert: Callable[[bytes], object], dtype) -> np.ndarray:
    """`convert` applied once per distinct value of `raw`, shaped as `raw`."""
    raw = np.asarray(raw)
    if raw.size == 0:
        return np.empty(raw.shape, dtype=dtype)
    values, inverse = np.unique(raw.reshape(-1), return_inverse=True)
    converted = np.empty(len(values), dtype=dtype)
    converted[:] = [convert(bytes(v)) for v in values]
    return converted[inverse.reshape(-1)].reshape(raw.shape)


def _text(raw: bytes) -> str | None:
    return raw.decode(ENCODING, errors="replace").strip(TRIM) or None


def _integer(raw: bytes) -> float:
    match = _INTEGER.fullmatch(raw)
    if match is None:
        return np.nan
    value = float(match.group(2))
    return -value if match.group(1) == b"-" else value


def text(raw: np.ndarray) -> np.ndarray:
    """cp932 text with half- and full-width spaces trimmed at both ends; blank is None."""
    return _by_value(raw, _text, object)


def integer(raw: np.ndarray) -> np.ndarray:
    """Digits with an optional sign, space-padded, as float64; anything else is NaN."""
    return _by_value(raw, _integer, np.float64)


def scaled(raw: np.ndarray, places: int) -> np.ndarray:
    """`integer(raw)` with `places` implied decimal places: `b'0123'`, 1 -> 12.3."""
    return integer(raw) / 10**places


# ------------------------------------------------------------------------------------------------
# Versions


def latest_versions(
    frame: pd.DataFrame,
    key: list[str],
    *,
    created: str = "データ作成年月日",
    kubun: str = "データ区分",
) -> pd.DataFrame:
    """One row per `key`: the latest `created` (YYYYMMDD text), a tie going to the later row; a
    key whose kept row has `kubun` '0' (a deletion) is dropped. Kept rows stay in input order,
    with their index labels."""
    work = pd.DataFrame({f"k{i}": frame[column].to_numpy() for i, column in enumerate(key)})
    work["created"] = frame[created].to_numpy()
    by_created = work.sort_values("created", kind="stable", na_position="first")
    last = by_created.drop_duplicates([f"k{i}" for i in range(len(key))], keep="last")
    kept = np.sort(last.index.to_numpy())
    kept = kept[frame[kubun].to_numpy()[kept] != "0"]
    return frame.iloc[kept]


# ------------------------------------------------------------------------------------------------
# Output helpers


@dataclass
class BuildReport:
    """Counts a family's build reports: no record content, only counts, years and codes."""

    name: str
    counts: dict[str, int]
    by_year: dict[int, dict[str, int]]
    unmapped: dict[str, dict[str, int]]  # field -> code -> count
    failures: list[dict]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def day_slices(
    table: pa.Table, column: str = "race_date", *, days: pa.Array | pa.ChunkedArray | None = None
) -> list[pa.Table]:
    """`table` cut into one slice per race day (`column`), days ascending and the rows without a
    day last, each day's rows in table order. The slices are zero-copy runs of `table` when its
    days already ascend (the builders' sorts lead with `race_id`, whose second part is the day);
    otherwise `table` is first stably sorted by `column`, which keeps each day's own order.
    `days`, a date32 per row, stands in for `column` in a table without one (`dividends`, whose
    day is its race_id's, #908)."""
    if days is not None:
        parts = day_slices(table.append_column(_DAY, days), _DAY)
        return [part.drop_columns([_DAY]) for part in parts]
    days = _day_numbers(table[column])
    if (days[1:] < days[:-1]).any():
        table = table.sort_by([(column, "ascending")])  # stable, nulls at the end
        days = _day_numbers(table[column])
    edges = [0, *(np.flatnonzero(days[1:] != days[:-1]) + 1).tolist(), table.num_rows]
    return [table.slice(lo, hi - lo) for lo, hi in zip(edges, edges[1:], strict=False) if hi > lo]


def _day_numbers(days: pa.ChunkedArray) -> np.ndarray:
    """Each row's day as its date32 day number, a missing day after every day."""
    return pc.fill_null(days.cast(pa.int32()), np.iinfo(np.int32).max).to_numpy()


def write_days(
    writer: pq.ParquetWriter, table: pa.Table, *, days: pa.Array | pa.ChunkedArray | None = None
) -> None:
    """`table` through `writer` as one row group per race day (`day_slices`, #502; `days` as
    there): each group's race_date statistics then record its one day, so a reader that prunes
    row groups by them (`models.v0.store.read_store_table`) never decodes another day's rows, a
    holdout day's included."""
    for part in day_slices(table, days=days):
        writer.write_table(part, row_group_size=part.num_rows)


def write_parquet(
    table: pa.Table,
    path: Path,
    *,
    by_day: bool = False,
    days: pa.Array | pa.ChunkedArray | None = None,
) -> None:
    """`table` to `path` through a tmp file in the same folder and `os.replace`; the same table
    always gives the same bytes (no wall-clock metadata). With `by_day` (`races` and `runners`,
    #502) or `days` (`dividends`, #908: a date32 per row), one row group per race day
    (`write_days`); otherwise the writer's default row groups."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        if (by_day or days is not None) and table.num_rows:
            with pq.ParquetWriter(tmp, table.schema, compression="zstd") as writer:
                write_days(writer, table, days=days)
        else:
            pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_build_report(report: BuildReport) -> Path:
    """`report` as `<reports dir>/jravan-<name>.json`, through `write_report` (never the repo)."""
    target = paths.reports_dir() / f"jravan-{report.name}.json"
    return write_report(target, report.to_json(), sources=(SOURCE,))
