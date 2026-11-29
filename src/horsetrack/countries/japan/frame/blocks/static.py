"""The horse static and pedigree blocks (#905, docs/specs/frame.md): what a horse is, joined to
every row of the horse by `horse_id`, from JRA-VAN's produce, breeding_horses and lineages and the
store's `horses` and `horse_pedigree`.

- `horse_static` (`horse_*`): `produce`'s birth date, sex, colour, import type code and year,
  breeder code and origin; `horses`' colour, origin and import_type only for a horse
  `produce` has no row for (per row, not per field: a null `produce.colour` stays null).
  `has_horse_static` is 1 when `produce` or `horses` has the horse.
- `pedigree` (`ped_*`): `horse_pedigree`'s sire, dam and dam sire (id, name, `_norm` name);
  `breeding_horses`' details of each, and `lineages` of the sire and the dam sire, both joined on
  `breeding_id` = the pedigree row's `*_id` (a 繁殖登録番号; never `breeding_horses.horse_id`).
  An id the tables lack, or null, leaves its details null. `has_pedigree` is 1 when a
  `horse_pedigree` row exists.

Both blocks follow the `static` rule: no availability column, only the flag. By the owner's answer 4
(2026-11-30) the static attributes of the `horses` current_value table enter the frame; the as-of
views are unchanged. Never read: `horses.name`, `horses.is_retired`, `horses.profile_scraped_utc`,
`horse_pedigree.source_race_id`, `horse_pedigree.scraped_utc`. The joins are done in pyarrow (an
index lookup per key, so the spine's order holds) over the spine's horses only, and the frame is
returned with Arrow-backed columns so the written types are the declared ones in any pandas.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_static

HORSE_STATIC, PEDIGREE = "horse_static", "pedigree"
ANSWER_4 = (
    "the owner's answer 4 (2026-11-30): the static attributes of the horses current_value table "
    "enter the frame; the as-of views are unchanged"
)
_ARROW = {"string": pa.string(), "date32": pa.date32(), "int64": pa.int64(), "int8": pa.int8()}


def _keys() -> list[Column]:
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", "the spine's key"),
        Column("horse_id", "key", "string", "jravan/runners.horse_id", "the spine's key"),
    ]


# ---- horse_static ---------------------------------------------------------------------------

# column -> (produce column, dtype)
_PRODUCE = {
    "horse_birth_date": ("birth_date", "date32"),
    "horse_sex": ("sex", "string"),
    "horse_colour": ("colour", "string"),
    "horse_import_type_code": ("import_type_code", "string"),
    "horse_import_year": ("import_year", "int64"),
    "horse_breeder_code": ("breeder_code", "string"),
    "horse_origin": ("origin", "string"),
}
_HORSES_FALLBACK = {"horse_colour": "colour", "horse_origin": "origin"}  # horses column


def _static_columns() -> list[Column]:
    rule = f"{block_rule('produce')}: known at any t (availability.yaml, produce)"
    fallback_rule = f"{rule}; horses' value: {ANSWER_4}"
    fallback_note = "horses' value only for a horse produce has no row for"
    columns = _keys()
    for name, (source, dtype) in _PRODUCE.items():
        text, note, column_rule = f"jravan/produce.{source}", "", rule
        if name in _HORSES_FALLBACK:
            text += f", jravan/horses.{_HORSES_FALLBACK[name]}"
            note, column_rule = fallback_note, fallback_rule
        columns.append(Column(name, "feature", dtype, text, column_rule, note=note))
    columns += [
        Column(
            "horse_import_type",
            "feature",
            "string",
            "jravan/horses.import_type",
            fallback_rule,
            note=f"{fallback_note} (produce has the code: horse_import_type_code)",
        ),
        Column(
            "has_horse_static",
            "has",
            "int8",
            "jravan/produce.horse_id, jravan/horses.horse_id",
            rule,
            note="1 when produce or horses has the horse, else 0",
        ),
    ]
    return columns


# ---- pedigree -------------------------------------------------------------------------------

_ANCESTORS = ("sire", "dam", "dam_sire")
_IDENTITY = ("id", "name", "name_norm")
_DETAILS = ("birth_year", "origin", "colour", "import_year", "name_en")
_LINEAGE = ("lineage_id", "lineage_name")
_LINEAGE_OF = ("sire", "dam_sire")  # the dam's lineage is not joined
_INT_DETAILS = ("birth_year", "import_year")


def _pedigree_columns() -> list[Column]:
    def rule(table: str) -> str:
        return f"{block_rule(table)}: known at any t (availability.yaml, {table})"

    joined = "joined on breeding_id = the pedigree row's id; null where it matches no row"
    columns = _keys()
    for who in _ANCESTORS:
        for part in _IDENTITY:
            note = "a breeding_id; null where the page does not link it" if part == "id" else ""
            source = f"jravan/horse_pedigree.{who}_{part}"
            columns.append(
                Column(
                    f"ped_{who}_{part}",
                    "feature",
                    "string",
                    source,
                    rule("horse_pedigree"),
                    note=note,
                )  # fmt: skip
            )
    for who in _ANCESTORS:
        for part in _DETAILS:
            dtype = "int64" if part in _INT_DETAILS else "string"
            source = f"jravan/breeding_horses.{part}"
            columns.append(
                Column(
                    f"ped_{who}_{part}",
                    "feature",
                    dtype,
                    source,
                    rule("breeding_horses"),
                    note=joined,
                )  # fmt: skip
            )
    for who in _LINEAGE_OF:
        for part in _LINEAGE:
            columns.append(
                Column(
                    f"ped_{who}_{part}",
                    "feature",
                    "string",
                    f"jravan/lineages.{part}",
                    rule("lineages"),
                    note=joined,
                )  # fmt: skip
            )
    columns.append(
        Column(
            "has_pedigree",
            "has",
            "int8",
            "jravan/horse_pedigree.horse_id",
            rule("horse_pedigree"),
            note="1 when a horse_pedigree row exists (its ancestors resolved or not), else 0",
        )
    )
    return columns


# ---- joins ----------------------------------------------------------------------------------


def _strings(values: pd.Series) -> pa.Array:
    return pa.array(values.to_numpy(dtype=object), type=pa.string())


def _distinct(*arrays: pa.Array) -> list[str]:
    """The distinct non-null values of `arrays`, sorted."""
    found = set(pc.unique(pa.concat_arrays(list(arrays))).to_pylist())
    return sorted(v for v in found if v is not None)


def _index(table: pa.Table, key: str, wanted: pa.Array, what: str) -> pa.Array:
    """Per `wanted` value, the row of `table` whose `key` it is (null where none, or the value is
    null); a null or repeated key is a ValueError."""
    keys = table[key].combine_chunks()
    if len(keys) and pc.count_distinct(keys, mode="all").as_py() != len(keys):
        raise ValueError(f"{what}: {key} is null or repeated, not a key")
    return pc.index_in(wanted, value_set=keys, skip_nulls=True)


def _take(table: pa.Table, rows: pa.Array, column: str) -> pa.Array:
    """`column` at `rows`, null where the row is null."""
    return pc.take(table[column].combine_chunks(), rows)


def _flag(rows: pa.Array, *others: pa.Array) -> pa.Array:
    found = pc.is_valid(rows)
    for other in others:
        found = pc.or_(found, pc.is_valid(other))
    return pc.cast(found, pa.int8())


def _frame(columns: list[Column], values: dict[str, pa.Array]) -> pd.DataFrame:
    """The declared columns in order, each cast to its declared type, as Arrow-backed pandas
    columns (the written types are the declared ones whatever the pandas version)."""
    arrays = [pc.cast(values[c.name], _ARROW[c.dtype]) for c in columns]
    table = pa.Table.from_arrays(arrays, names=[c.name for c in columns])
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def build_horse_static(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """`horse_static` over the spine's rows."""
    values = {k: _strings(spine[k]) for k in KEYS}
    ids = _distinct(values["horse_id"])
    produce = read_static(
        "produce",
        columns=["horse_id", *(source for source, _ in _PRODUCE.values())],
        key="horse_id",
        values=ids,
    )
    masters = read_static(
        "horses",
        columns=["horse_id", "colour", "origin", "import_type"],
        key="horse_id",
        values=ids,
    )
    p = _index(produce, "horse_id", values["horse_id"], "produce")
    h = _index(masters, "horse_id", values["horse_id"], "horses")
    for name, (source, _) in _PRODUCE.items():
        values[name] = _take(produce, p, source)
        if name in _HORSES_FALLBACK:  # per row: only a horse produce has no row for
            fallback = _take(masters, h, _HORSES_FALLBACK[name])
            values[name] = pc.if_else(pc.is_valid(p), values[name], fallback)
    fallback = _take(masters, h, "import_type")  # produce has the code, not the mark
    values["horse_import_type"] = pc.if_else(
        pc.is_valid(p), pa.nulls(len(p), pa.string()), fallback
    )
    values["has_horse_static"] = _flag(p, h)
    count("rows_without_horse_static", pc.sum(pc.equal(values["has_horse_static"], 0)).as_py() or 0)
    return _frame(_static_columns(), values)


def build_pedigree(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """`pedigree` over the spine's rows."""
    values = {k: _strings(spine[k]) for k in KEYS}
    pedigree = read_static(
        "horse_pedigree",
        columns=["horse_id", *(f"{who}_{part}" for who in _ANCESTORS for part in _IDENTITY)],
        key="horse_id",
        values=_distinct(values["horse_id"]),
    )
    row = _index(pedigree, "horse_id", values["horse_id"], "horse_pedigree")
    ids = {who: _take(pedigree, row, f"{who}_id") for who in _ANCESTORS}
    for who in _ANCESTORS:
        for part in _IDENTITY:
            values[f"ped_{who}_{part}"] = _take(pedigree, row, f"{who}_{part}")
    ancestors = _distinct(*(pedigree[f"{who}_id"].combine_chunks() for who in _ANCESTORS))
    breeding = read_static(
        "breeding_horses", columns=["breeding_id", *_DETAILS], key="breeding_id", values=ancestors
    )
    lineages = read_static(
        "lineages", columns=["breeding_id", *_LINEAGE], key="breeding_id", values=ancestors
    )
    for who in _ANCESTORS:
        b = _index(breeding, "breeding_id", ids[who], "breeding_horses")
        for part in _DETAILS:
            values[f"ped_{who}_{part}"] = _take(breeding, b, part)
        if who in _LINEAGE_OF:
            lineage = _index(lineages, "breeding_id", ids[who], "lineages")
            for part in _LINEAGE:
                values[f"ped_{who}_{part}"] = _take(lineages, lineage, part)
    values["has_pedigree"] = _flag(row)
    count("rows_without_pedigree", pc.sum(pc.equal(values["has_pedigree"], 0)).as_py() or 0)
    return _frame(_pedigree_columns(), values)


BLOCKS = (
    Block(
        name=HORSE_STATIC,
        panel="runners",
        rule=block_rule("produce"),
        sources=("jravan",),
        build=build_horse_static,
        columns=_static_columns,
    ),
    Block(
        name=PEDIGREE,
        panel="runners",
        rule=block_rule("horse_pedigree"),
        sources=("jravan",),
        build=build_pedigree,
        columns=_pedigree_columns,
    ),
)
