"""The frame blocks of the people tables (#913, docs/specs/frame.md), one row per spine runner each:

- `horse_extra` (`horse_extra_*`): jravan `horse_extras` by horse_id: the UM breeder code, the
  breeder's name as UM prints it and the origin. The table's breed code, registration date and
  name meaning stay out of the frame (the epic's static horse fields).
- `owner_master` (`owner_master_*`): jravan `owners` by the runner's own `runner_extras.owner_code`
  (its (race_id, horse_id) row): the code, then the names with and without the legal form.
- `breeder_master` (`breeder_master_*`): jravan `breeders` by the horse's
  `horse_extras.breeder_code`: the code, then both names.
- `jockey_master` and `trainer_master` (`jockey_master_*`, `trainer_master_*`): the KS and CH
  masters' static fields, name, name_short, birth_date and licence_issued, from jravan `jockeys`
  and `trainers` by the runner's `runner_extras.jockey_code` and `trainer_code`.

`has_<block>` is 1 where the runner's key found a row of the block's table, else 0 with every
value column null. Each block's rule is `block_rule(<its table>)` and each value column declares
`approximations(<its table>)`: `jockeys` and `trainers` are `current_value` with `in_view`
(#376), so their blocks are 'static' and tagged `accepted-look-ahead`; `horse_extras`, `owners`
and `breeders` have the owner's rules since #916 (`horse_extras` static; `owners` and `breeders`
current_value with in_view, tagged like the others), so their blocks are 'static'. Never read: a
master's affiliation, licence_revoked, is_retired, apprentice_code, a jockey's stable
(`jockeys.trainer_code`), `owners.silks` and
`breeders.prefecture` (the per-race values come from runner_extras). The joins are index lookups
over the codes the spine's runners carry, so the spine's order holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.countries.japan.frame.rules import approximations, block_rule
from horsetrack.countries.japan.frame.spec import (
    KEYS,
    Block,
    Column,
    count,
    read_static,
    read_year,
)

_AVAIL = "timestamp[us, UTC]"
_ARROW = {
    "string": pa.string(),
    "date32": pa.date32(),
    "int8": pa.int8(),
    _AVAIL: pa.timestamp("us", tz="UTC"),
}
RUNNER_EXTRAS = "runner_extras"


@dataclass(frozen=True)
class _People:
    """A block: `table` joined on its `key` to the runner's code, which is the spine's horse_id
    (`via` None) or `via`'s (table, column) of the runner; `values` (frame column, table column,
    dtype) in the block's order."""

    block: str
    table: str
    key: str
    via: tuple[str, str] | None
    values: tuple[tuple[str, str, str], ...]
    note: str = ""


def _fields(block: str, fields: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str, str], ...]:
    return tuple((f"{block}_{column}", column, dtype) for column, dtype in fields)


_STATIC = (("name", "string"), ("name_short", "string"), ("birth_date", "date32"),
           ("licence_issued", "date32"))  # fmt: skip
_MASTER_NOTE = "the master's current value as exported (no history), not the race's printed one"
HORSE = _People(
    "horse_extra", "horse_extras", "horse_id", None,
    (("horse_extra_breeder_code", "breeder_code", "string"),
     ("horse_extra_breeder_name", "breeder_name", "string"),
     ("horse_extra_origin", "origin", "string")),
)  # fmt: skip
OWNER = _People(
    "owner_master", "owners", "owner_code", (RUNNER_EXTRAS, "owner_code"),
    (("owner_master_code", "owner_code", "string"),
     ("owner_master_name_full", "owner_name_full", "string"),
     ("owner_master_name", "owner_name", "string")),
    _MASTER_NOTE,
)  # fmt: skip
BREEDER = _People(
    "breeder_master", "breeders", "breeder_code", ("horse_extras", "breeder_code"),
    (("breeder_master_code", "breeder_code", "string"),
     ("breeder_master_name_full", "breeder_name_full", "string"),
     ("breeder_master_name", "breeder_name", "string")),
    _MASTER_NOTE,
)  # fmt: skip
JOCKEY = _People(
    "jockey_master", "jockeys", "jockey_code", (RUNNER_EXTRAS, "jockey_code"),
    _fields("jockey_master", _STATIC), _MASTER_NOTE,
)  # fmt: skip
TRAINER = _People(
    "trainer_master", "trainers", "trainer_code", (RUNNER_EXTRAS, "trainer_code"),
    _fields("trainer_master", _STATIC), _MASTER_NOTE,
)  # fmt: skip
PEOPLE = (HORSE, OWNER, BREEDER, JOCKEY, TRAINER)


def _rule_text(table: str) -> str:
    rule = block_rule(table)
    if rule == "pending":
        return f"{table}: pending, no availability rule yet (#916; availability.yaml)"
    if approximations(table):
        return (
            f"{table}: static, current values in every view, their look-ahead accepted "
            "(availability.yaml; docs/specs/as-of.md, 'Accepted look-ahead')"
        )
    return f"{table}: {rule} (availability.yaml)"


def _by(people: _People) -> str:
    if people.via is None:
        return "by the spine's horse_id"
    return f"by jravan/{people.via[0]}.{people.via[1]}"


def _columns(people: _People) -> list[Column]:
    rule, tags, by = _rule_text(people.table), approximations(people.table), _by(people)
    columns = [
        Column(k, "key", "string", f"jravan/runners.{k} (the spine)", "the spine's") for k in KEYS
    ]
    for name, source, dtype in people.values:
        text = f"jravan/{people.table}.{source} ({by})"
        columns.append(Column(name, "feature", dtype, text, rule, tags, people.note))
    if block_rule(people.table) == "pending":
        avail = f"{people.block}_avail_utc"
        source = f"jravan/{people.table}"
        columns.append(Column(avail, "avail", _AVAIL, source, rule, note="null while pending"))
    columns.append(
        Column(
            f"has_{people.block}",
            "has",
            "int8",
            f"jravan/{people.table}.{people.key} ({by})",
            rule,
            note=f"1 where the runner's code found a {people.table} row, else 0",
        )
    )
    return columns


def _index(values: list, what: str) -> dict:
    """Each non-null value -> its position; a value twice is a ValueError."""
    index: dict = {}
    for i, value in enumerate(values):
        if value is None:
            continue
        if value in index:
            raise ValueError(f"{what} holds {value} twice")
        index[value] = i
    return index


def _runner_codes(year: int, spine: pd.DataFrame, column: str) -> list[str | None]:
    """Each spine runner's `runner_extras.<column>` (its (race_id, horse_id) row), None for none."""
    table = read_year(RUNNER_EXTRAS, columns=[*KEYS, column], year=year)
    pairs = zip(*(table.column(k).to_pylist() for k in KEYS), strict=True)
    index = _index([None if p[1] is None else p for p in pairs], RUNNER_EXTRAS)
    codes = table.column(column).to_pylist()
    runners = zip(*(spine[k].tolist() for k in KEYS), strict=True)
    return [codes[index[p]] if p in index else None for p in runners]


def _lookup(
    table: str, key: str, columns: list[str], codes: list[str | None]
) -> tuple[dict[str, pa.Array], np.ndarray]:
    """`table`'s `columns` of each code's row (null where none), and per code whether it has one."""
    wanted = sorted({c for c in codes if c is not None})
    if not wanted:
        return {c: pa.nulls(len(codes)) for c in columns}, np.zeros(len(codes), bool)
    read = read_static(table, columns=list(dict.fromkeys([key, *columns])), key=key, values=wanted)
    index = _index(read.column(key).to_pylist(), table)
    rows = pa.array([index.get(c) for c in codes], pa.int64())
    found = rows.is_valid().to_numpy(zero_copy_only=False)
    return {c: read.column(c).combine_chunks().take(rows) for c in columns}, found


def _codes(people: _People, year: int, spine: pd.DataFrame) -> list[str | None]:
    horses = spine["horse_id"].tolist()
    if people.via is None:
        return horses
    table, column = people.via
    if table == RUNNER_EXTRAS:
        return _runner_codes(year, spine, column)
    taken, _ = _lookup(table, "horse_id", [column], horses)
    return taken[column].to_pylist()


def _build(people: _People, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    rule = block_rule(people.table)
    if rule not in ("static", "pending"):
        raise ValueError(f"{people.block}: {people.table} has a {rule!r} rule, not static")
    codes = _codes(people, year, spine)
    taken, found = _lookup(people.table, people.key, [s for _, s, _ in people.values], codes)
    count("rows_matched", int(found.sum()))
    values: dict[str, pa.Array] = {
        k: pa.array(spine[k].to_numpy(dtype=object), pa.string()) for k in KEYS
    }
    for name, source, _ in people.values:
        values[name] = taken[source]
    values[f"{people.block}_avail_utc"] = pa.nulls(len(spine))
    values[f"has_{people.block}"] = pa.array(found.astype(np.int8), pa.int8())
    columns = _columns(people)
    arrays = [pc.cast(values[c.name], _ARROW[c.dtype]) for c in columns]
    table = pa.Table.from_arrays(arrays, names=[c.name for c in columns])
    return table.to_pandas(types_mapper=pd.ArrowDtype)


BLOCKS = tuple(
    Block(
        name=people.block,
        panel="runners",
        rule=block_rule(people.table),
        sources=("jravan",),
        build=partial(_build, people),
        columns=partial(_columns, people),
    )
    for people in PEOPLE
)
