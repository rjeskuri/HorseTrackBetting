"""The frame's year-by-year block build (#893, docs/specs/frame.md).

`build_year(year, blocks=...)` first builds each named `long` block with `from_spine` False (such
as `runs`) whose `first_year <= year` from its sources alone (#907), with or without the spine, so
a block that reads it (`ck_horse`, #918) sees the year built; then it builds the spine, writes it,
and builds each named block built from the spine (`from_spine`: every `runners` and `pairs`
block, and a `long` block such as `captures`) whose `first_year <= year` from it; the spine is
built when such a block (or the spine) is named and `year` is on or after its own first year.
A block must return exactly the columns it declares, in order, and a `runners` block the spine's
keys in the spine's order, else a ValueError naming it and no file of it is written. A block may
return a pyarrow Table, written as it is (its own types, no pandas metadata). Each file is
`<frame_dir>/<panel>/<block>/<YYYY>.parquet` (zstd, no pandas index), written through a tmp file
and `os.replace`, so the same inputs give the same bytes, with its build record
`<frame_dir>/_build/<block>-<YYYY>.json`: the rows written, the file's sha256, the code version
(`git rev-parse HEAD`, else 'unknown'), each input's sha256 (the files `read_year` read, and for a
block built from the spine the spine file) and the block's counts; no wall time. A year without a
development race day writes no spine and no block built from it, and a long block built from its
sources with no row in the year writes nothing. The frame dir is checked to lie outside the
repository before anything is read or written. Each run of consecutive named blocks of one
module (such as `pairs_board` and the `pairs_<cp>` blocks) is built inside `spec.sharing()`, so
they share a value they all compute (the pair boards, #1199), each block still recording the
inputs and counts that value came from; it is freed when the run ends.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.blocks.spine import SPINE
from horsetrack.countries.japan.frame.spec import (
    FRAME_SUBDIR,
    KEYS,
    Block,
    Collected,
    block_file,
    collecting,
    frame_dir,
    sharing,
)

BUILD_DIR = "_build"
# An input larger than this is identified by the sha256 of its Parquet footer (the file's last
# 8 + footer-length bytes) rather than of the whole file.
WHOLE_FILE_SHA_MAX_BYTES = 1_000_000_000


@dataclass(frozen=True)
class YearReport:
    """The rows written per block of one year, in build order."""

    year: int
    rows: dict[str, int]


def build_year(year: int, *, blocks: Sequence[str] | None = None) -> YearReport:
    """Build and write the spine and the named registry blocks (None: all) of `year`."""
    root = frame_dir()
    found = registry()
    names = list(found) if blocks is None else list(dict.fromkeys(blocks))
    unknown = [n for n in names if n not in found]
    if unknown:
        raise ValueError(f"no frame block {unknown}: the blocks are {list(found)}")
    version = code_version()
    rows: dict[str, int] = {}
    for name in names:
        block = found[name]
        if block.from_spine or block.first_year > year:
            continue
        with collecting() as collected:
            frame = block.build(year, None)
        _check(block, frame, None)
        rows[name] = _write(root, block, year, frame, collected, version) if len(frame) else 0
    wide = [n for n in names if found[n].from_spine]
    if wide and found[SPINE].first_year <= year:
        rows.update(_build_wide(root, found, wide, year, version))
    return YearReport(year, rows)


def _build_wide(
    root: Path, found: dict[str, Block], names: list[str], year: int, version: str
) -> dict[str, int]:
    """The spine of `year`, written, and the named blocks built from it (`from_spine`)."""
    with collecting() as collected:
        spine = found[SPINE].build(year, None)
    _check(found[SPINE], spine, spine)
    if spine.empty:
        return {SPINE: 0}
    rows = {SPINE: _write(root, found[SPINE], year, spine, collected, version)}
    spine_file = FRAME_SUBDIR / block_file(found[SPINE], year)
    for _, run in itertools.groupby(names, key=lambda n: getattr(found[n].build, "__module__", n)):
        with sharing():  # a run of one module's blocks shares what they compute, then frees it
            for name in run:
                block = found[name]
                if name == SPINE or block.first_year > year:
                    continue
                with collecting() as collected:
                    frame = block.build(year, spine.copy())
                _check(block, frame, spine)
                collected.inputs[spine_file.as_posix()] = root / block_file(found[SPINE], year)
                rows[name] = _write(root, block, year, frame, collected, version)
    return rows


def code_version() -> str:
    """`git rev-parse HEAD` of the checkout holding this code, else 'unknown'."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def _check(block: Block, frame: pd.DataFrame | pa.Table, spine: pd.DataFrame | None) -> None:
    declared = [c.name for c in block.columns()]
    names = frame.column_names if isinstance(frame, pa.Table) else list(frame.columns)
    if names != declared:
        raise ValueError(
            f"block {block.name!r} returned the columns {names}, "
            f"not the ones it declares {declared}"
        )
    if block.panel != "runners":
        return
    assert spine is not None
    aligned = len(frame) == len(spine) and all(
        np.array_equal(_objects(frame, k), spine[k].to_numpy(dtype=object)) for k in KEYS
    )
    if not aligned:
        raise ValueError(
            f"block {block.name!r}: its {len(frame)} rows are not the spine's {len(spine)} "
            f"{KEYS} in the spine's order"
        )


def _objects(frame: pd.DataFrame | pa.Table, column: str) -> np.ndarray:
    if isinstance(frame, pa.Table):
        return np.array(frame.column(column).to_pylist(), dtype=object)
    return frame[column].to_numpy(dtype=object)


def _write(
    root: Path,
    block: Block,
    year: int,
    frame: pd.DataFrame | pa.Table,
    collected: Collected,
    version: str,
) -> int:
    """The block's file and build record; the rows written."""
    path = root / block_file(block, year)
    if isinstance(frame, pa.Table):
        table = frame
    else:
        table = pa.Table.from_pandas(frame, preserve_index=False)
    _replace(path, lambda tmp: pq.write_table(table, tmp, compression="zstd"))
    record = {
        "block": block.name,
        "year": year,
        "file": block_file(block, year).as_posix(),
        "rows": table.num_rows,
        "sha256": sha256_of(path),
        "code_version": version,
        "inputs": {key: sha256_of(source) for key, source in sorted(collected.inputs.items())},
        "counts": dict(sorted(collected.counts.items())),
    }
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    _replace(
        root / BUILD_DIR / f"{block.name}-{year}.json",
        lambda tmp: tmp.write_text(text, encoding="utf-8"),
    )
    return table.num_rows


def sha256_of(path: Path) -> dict[str, str]:
    """`{"sha256": ..., "of": "file"}`, or of the Parquet footer for a file over
    WHOLE_FILE_SHA_MAX_BYTES."""
    digest = hashlib.sha256()
    size = path.stat().st_size
    with open(path, "rb") as fh:
        if size > WHOLE_FILE_SHA_MAX_BYTES:
            fh.seek(size - 8)
            footer = int.from_bytes(fh.read(4), "little") + 8
            fh.seek(size - footer)
            digest.update(fh.read(footer))
            return {"sha256": digest.hexdigest(), "of": "footer"}
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "of": "file"}


def _replace(path: Path, write: Callable[[Path], object]) -> None:
    """`write` a tmp file beside `path`, then `os.replace` it there; a failure leaves the earlier
    file whole and no tmp file. A path inside the repository is refused before anything."""
    paths.outside_repo(path, what="a frame file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
