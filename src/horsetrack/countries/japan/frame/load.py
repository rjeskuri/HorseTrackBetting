"""Reading the master frame (#894, docs/specs/frame.md, "Loading and masking").

`load_frame(years, groups=..., columns=...)` joins the spine with the asked `runners` blocks, a year
at a time: only the asked years' files of the spine and of the asked blocks are opened, and of each
only its keys and the asked columns (with the block's `has` and `avail` columns) are read. A block
has no file for a year before its `first_year`: there its columns are null, its `has` flags 0.
`load_pairs(years,
pools=..., checkpoints=..., columns=...)` concatenates every `pairs` block's files, filtered on
`pool` and `checkpoint` (`CHECKPOINTS`: the pair panel's grid with the log blocks' checkpoints),
sorted by key. `blocks` is the whole block set (name -> Block, the spine
included), `registry()` by default.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.countries.japan.frame.blocks import logs, registry
from horsetrack.countries.japan.frame.blocks.pairs import PAIR_CHECKPOINTS
from horsetrack.countries.japan.frame.blocks.spine import SPINE
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, block_file, frame_dir

POOLS = ("QUINELLA", "BRACKET_QUINELLA")
# the pair panel's grid (frame.checkpoints.CHECKPOINTS) and the log blocks' checkpoints (#1221)
CHECKPOINTS = tuple(dict.fromkeys((*PAIR_CHECKPOINTS, *logs.CHECKPOINTS)))
FLAGS = ("has", "avail")  # the kinds a block's asked column brings along
_TIMESTAMP = re.compile(r"timestamp\[(\w+), (\S+)\]")


def load_frame(
    years: Iterable[int] | None = None,
    *,
    groups: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    fill: float | None = None,
    blocks: Mapping[str, Block] | None = None,
) -> pd.DataFrame:
    """The spine's rows of `years` (None: every year with a spine file) with the named blocks'
    columns (`groups`) and the named `columns`, each with its block's `has` and `avail` columns;
    neither: every runners block. `fill` replaces nulls in the numeric feature columns read."""
    found = registry() if blocks is None else dict(blocks)
    spine = _spine(found)
    selected = _select(found, groups, columns)
    years = _years(found, years)
    root = frame_dir()
    for year in years:  # every file is there before any is read
        _require(root, spine, year)
        for name in selected:
            if found[name].first_year <= year:
                _require(root, found[name], year)
    spine_columns = [c.name for c in spine.columns()]
    tables = []
    for year in years:
        table = pq.read_table(root / block_file(spine, year), columns=spine_columns)
        for name, wanted in selected.items():
            block = found[name]
            if block.first_year > year:  # no file: nothing supplied, the has_ flags 0
                for c in wanted:
                    kind = _arrow_type(c.dtype)
                    empty = pa.repeat(pa.scalar(0 if c.kind == "has" else None, kind), len(table))
                    table = table.append_column(c.name, empty)
                continue
            path = root / block_file(block, year)
            part = pq.read_table(path, columns=[*KEYS, *(c.name for c in wanted)])
            if not all(part.column(k).equals(table.column(k)) for k in KEYS):
                raise ValueError(f"{path}: its {KEYS} are not the spine's of {year} in order")
            for c in wanted:
                table = table.append_column(c.name, part.column(c.name))
        tables.append(table)
    if not tables:
        return pd.DataFrame(columns=spine_columns)
    frame = pa.concat_tables(tables).to_pandas()
    if fill is not None:
        for wanted in selected.values():
            for c in wanted:
                if c.kind == "feature" and _numeric(frame[c.name]):
                    frame[c.name] = frame[c.name].fillna(fill)
    return frame


def load_pairs(
    years: Iterable[int] | None = None,
    *,
    pools: Sequence[str] | None = None,
    checkpoints: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    blocks: Mapping[str, Block] | None = None,
) -> pd.DataFrame:
    """Every `pairs` block's rows of `years` (None: every year with a spine file), kept to `pools`
    and `checkpoints`, concatenated with their columns unioned and sorted by key. `columns` keeps
    the blocks declaring one of them, each with its keys, those columns and its has and avail."""
    found = registry() if blocks is None else dict(blocks)
    pairs = [b for b in found.values() if b.panel == "pairs"]
    if not pairs:
        raise ValueError(f"no pairs block among the frame's blocks {list(found)}")
    for what, asked, allowed in (("pool", pools, POOLS), ("checkpoint", checkpoints, CHECKPOINTS)):
        unknown = [v for v in asked or () if v not in allowed]
        if unknown:
            raise ValueError(f"no {what} {unknown}: the {what}s are {list(allowed)}")
    selected: dict[str, list[Column]] = {}
    for block in pairs:
        own = [c for c in block.columns() if c.name not in block.key]
        if columns is None:
            selected[block.name] = own
        elif any(c.name in columns for c in own):
            selected[block.name] = [c for c in own if c.name in columns or c.kind in FLAGS]
    declared = {c.name for cs in selected.values() for c in cs}
    unknown = [c for c in columns or () if c not in declared]
    if unknown:
        raise KeyError(f"no pairs column {unknown}: the pairs blocks are {[b.name for b in pairs]}")
    filters = [(k, "in", list(v)) for k, v in (("pool", pools), ("checkpoint", checkpoints)) if v]
    years = _years(found, years)
    root = frame_dir()
    for year in years:  # every file is there before any is read
        for name in selected:
            if found[name].first_year <= year:
                _require(root, found[name], year)
    key = list(dict.fromkeys(k for name in selected for k in found[name].key))
    tables = [
        pq.read_table(
            root / block_file(found[name], year),
            columns=[*found[name].key, *(c.name for c in wanted)],
            filters=filters or None,
        )
        for year in years
        for name, wanted in selected.items()
        if found[name].first_year <= year
    ]
    if not tables:
        return pd.DataFrame(columns=key)
    table = pa.concat_tables(tables, promote_options="default")
    return table.sort_by([(k, "ascending") for k in key]).to_pandas()


def _spine(found: Mapping[str, Block]) -> Block:
    if SPINE not in found:
        raise KeyError(f"no {SPINE!r} block among the frame's blocks {list(found)}")
    return found[SPINE]


def _select(
    found: Mapping[str, Block], groups: Sequence[str] | None, columns: Sequence[str] | None
) -> dict[str, list[Column]]:
    """Each runners block to read, in the mapping's order, with its non-key columns to read in
    declared order."""
    runners = {n: b for n, b in found.items() if b.panel == "runners" and n != SPINE}
    if groups is None and columns is None:
        groups = list(runners)
    unknown = [g for g in groups or () if g not in runners and g != SPINE]
    if unknown:
        raise KeyError(f"no runners block {unknown}: the runners blocks are {list(runners)}")
    owner = {c.name for b in runners.values() for c in b.columns() if c.kind != "key"}
    spine_columns = {c.name for c in found[SPINE].columns()}
    unknown = [c for c in columns or () if c not in owner and c not in spine_columns]
    if unknown:
        raise KeyError(f"no frame column {unknown} in a runners block or the spine")
    asked = set(columns or ())
    selected: dict[str, list[Column]] = {}
    for name, block in runners.items():
        own = [c for c in block.columns() if c.kind != "key"]
        if name in (groups or ()):
            selected[name] = own
        elif any(c.name in asked for c in own):
            selected[name] = [c for c in own if c.name in asked or c.kind in FLAGS]
    return selected


def _years(found: Mapping[str, Block], years: Iterable[int] | None) -> list[int]:
    """`years` ascending, or every year with a spine file."""
    if years is not None:
        return sorted({int(y) for y in years})
    spine = _spine(found)
    folder: Path = frame_dir() / spine.panel / spine.name
    out = sorted(int(p.stem) for p in folder.glob("*.parquet") if p.stem.isdigit())
    if not out:
        raise FileNotFoundError(
            f"no spine file under {folder}: build it with `horsetrack japan frame build`"
        )
    return out


def _require(root: Path, block: Block, year: int) -> None:
    path = root / block_file(block, year)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: build it with "
            f"`horsetrack japan frame build --year {year} --block {block.name}`"
        )


def _arrow_type(dtype: str) -> pa.DataType:
    """The Arrow type of a declared dtype, such as 'float64' or 'timestamp[us, UTC]'."""
    match = _TIMESTAMP.fullmatch(dtype)
    if match:
        return pa.timestamp(match.group(1), tz=match.group(2))
    return pa.type_for_alias(dtype)


def _numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
