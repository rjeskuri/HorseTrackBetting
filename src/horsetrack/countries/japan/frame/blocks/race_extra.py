"""The race-extras blocks (#911, docs/specs/frame.md): the jravan-only `race_extras` row of the
race (the RA items `races.py` does not map) on each of its runners.

- `race_extra`: the mapping's `card` columns, under their race_extras names.
- `race_extra_going`: the `going` columns (the weather and the two going codes) and `weather`.
- `y_race_extra`: each `result` column as `y_<column>`, with `y_has_race_extra`.

The two feature blocks take `rule=block_rule('race_extras')`, `pending` while availability.yaml
has no race_extras entry: their `<block>_avail_utc` is all null. `has_<block>` (`y_has_` on the
label block) is 1 on a runner whose race has a race_extras row, else 0 with every value null.
Values are the file's raw values, of its own arrow types. The file is
`processed/jravan/race_extras.parquet` (`horsetrack japan jravan race-extras`), read through
`spec.read_year`, column-scoped; a missing file is an error.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year
from horsetrack.countries.japan.jravan import race_extras

SOURCE = "jravan"
TABLE = race_extras.NAME
CARD, GOING, LABEL = "race_extra", "race_extra_going", "y_race_extra"
_UTC = "timestamp[us, UTC]"
_ARROW = {**race_extras.DTYPES, "int8": pa.int8(), _UTC: pa.timestamp("us", "UTC")}


def _values(name: str) -> list[tuple[str, str, str]]:
    """The block's value columns: (frame column, race_extras column, dtype), in order."""
    extras = race_extras.mapping()
    if name == CARD:
        return [(e.column, e.column, e.dtype) for e in extras if e.kind == "card"]
    if name == GOING:
        going = [(e.column, e.column, e.dtype) for e in extras if e.kind == "going"]
        return [*going, (race_extras.WEATHER, race_extras.WEATHER, "string")]
    return [(f"y_{e.column}", e.column, e.dtype) for e in extras if e.kind == "result"]


def _has(name: str) -> str:
    return "y_has_race_extra" if name == LABEL else f"has_{name}"


def _columns(name: str) -> list[Column]:
    label = name == LABEL
    rule = (
        "label: a post-race result of the race, never a feature at t"
        if label
        else f"{block_rule(TABLE)}: availability.yaml has no {TABLE} rule yet, so no time"
    )
    keys = "the spine's keys (runners: from 00:00 JST of race_date)"
    columns = [Column(k, "key", "string", f"{SOURCE}/runners.{k}", keys) for k in KEYS]
    for column, source, dtype in _values(name):
        kind = "label" if label else "feature"
        columns.append(Column(column, kind, dtype, f"{SOURCE}/{TABLE}.{source}", rule))
    if not label:
        columns.append(
            Column(
                f"{name}_avail_utc",
                "avail",
                _UTC,
                f"{SOURCE}/{TABLE} (no availability rule)",
                rule,
                note="null until availability.yaml has a race_extras rule",
            )
        )
    columns.append(
        Column(
            _has(name),
            "has",
            "int8",
            f"{SOURCE}/{TABLE}.race_id",
            rule,
            note="1 where the runner's race has a race_extras row, else 0",
        )
    )
    return columns


def _build(name: str, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    values = _values(name)
    sources = list(dict.fromkeys(source for _, source, _ in values))
    table = read_year(TABLE, columns=["race_id", *sources], year=year, source=SOURCE)
    ids = pa.array(spine["race_id"].to_numpy(dtype=object), type=pa.string())
    position = pc.index_in(ids, value_set=table["race_id"].combine_chunks())
    arrays = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    for column, source, _ in values:
        arrays[column] = pc.take(table[source].combine_chunks(), position)
    if name != LABEL:
        arrays[f"{name}_avail_utc"] = pa.nulls(len(spine), _ARROW[_UTC])
    arrays[_has(name)] = pc.cast(pc.is_valid(position), pa.int8())
    count(f"rows_without_{name}", pc.sum(pc.equal(arrays[_has(name)], 0)).as_py() or 0)
    columns = _columns(name)
    out = pa.Table.from_arrays(
        [pc.cast(arrays[c.name], _ARROW[c.dtype]) for c in columns], names=[c.name for c in columns]
    )
    return out.to_pandas(types_mapper=pd.ArrowDtype)


def _block(name: str) -> Block:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build(name, year, spine)

    return Block(
        name=name,
        panel="runners",
        rule="label" if name == LABEL else block_rule(TABLE),
        sources=(SOURCE,),
        build=build,
        columns=lambda: _columns(name),
    )


BLOCKS = (_block(CARD), _block(GOING), _block(LABEL))
