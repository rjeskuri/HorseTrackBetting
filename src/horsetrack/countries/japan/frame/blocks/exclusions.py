"""The JG exclusion block (#917, docs/specs/frame.md): the entries a race's JG records exclude,
from the jravan `exclusions` table.

`exclusions` is a `runners` block: every runner row carries its race's three aligned list columns,
`exclusions_horse_ids`, `exclusions_entry_kinds` and `exclusions_exclusion_kinds` (in the table's
order: horse_id, then entry_order; a blank kind is a null element), so the race-level fact is
joined per race and repeated on each runner. A race with no JG row has empty lists (never null)
and `has_exclusions` 0. The avail is the `exclusions` rule's (`rules.avail_utc`: 00:00 JST of the
race date, the card's rule, the owner's answer on #405): the race's, not the row's, so a race
without a JG row has it too.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.countries.japan.frame.rules import avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import Block, Column, count, read_year

TABLE = "exclusions"
NAME = "exclusions"
_LISTS = (
    ("exclusions_horse_ids", "horse_id"),
    ("exclusions_entry_kinds", "entry_kind"),
    ("exclusions_exclusion_kinds", "exclusion_kind"),
)
_LIST = pa.list_(pa.string())
_TIME = pa.timestamp("us", tz="UTC")
_RULE = f"{TABLE}: {block_rule(TABLE)}, 00:00 JST of race_date, the card's rule (availability.yaml)"


def _columns() -> list[Column]:
    columns = [
        Column("race_id", "key", "string", "jravan/runners.race_id", "the spine's key"),
        Column("horse_id", "key", "string", "jravan/runners.horse_id", "the spine's key"),
    ]
    for name, source in _LISTS:
        columns.append(
            Column(
                name,
                "feature",
                "list<element: string>",
                f"jravan/{TABLE}.{source}",
                _RULE,
                note="the race's JG entries in the table's order (horse_id, entry_order), aligned "
                "across the three lists; empty for a race with none",
            )
        )
    columns += [
        Column(
            "exclusions_avail_utc",
            "avail",
            "timestamp[us, tz=UTC]",
            f"jravan/{TABLE}.race_date",
            _RULE,
            note="the race's, whether or not it has a JG row",
        ),
        Column(
            "has_exclusions",
            "has",
            "int8",
            f"jravan/{TABLE}.race_id",
            _RULE,
            note="1 when the race has a JG row, else 0",
        ),
    ]
    return columns


def build_exclusions(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """`exclusions` over the spine's rows."""
    read = ["race_id", "entry_order", *(source for _, source in _LISTS)]
    table = read_year(TABLE, columns=read, year=year)
    order = [(c, "ascending") for c in ("race_id", "horse_id", "entry_order")]  # nulls last
    table = table.take(pc.sort_indices(table, sort_keys=order))
    races: dict[str, dict[str, list]] = {}
    for record in table.to_pylist():
        entry = races.setdefault(record["race_id"], {source: [] for _, source in _LISTS})
        for _, source in _LISTS:
            entry[source].append(record[source])
    race_ids = spine["race_id"].to_numpy(dtype=object)
    empty: dict[str, list] = {source: [] for _, source in _LISTS}
    count("races_with_exclusions", len(set(race_ids) & set(races)))
    values: dict[str, pa.Array] = {
        "race_id": pa.array(race_ids, type=pa.string()),
        "horse_id": pa.array(spine["horse_id"].to_numpy(dtype=object), type=pa.string()),
    }
    for name, source in _LISTS:
        values[name] = pa.array([races.get(r, empty)[source] for r in race_ids], type=_LIST)
    values["exclusions_avail_utc"] = pa.array(avail_utc(TABLE, spine), type=_TIME)
    values["has_exclusions"] = pc.cast(
        pc.greater(pc.list_value_length(values["exclusions_horse_ids"]), 0), pa.int8()
    )
    names = [c.name for c in _columns()]
    out = pa.Table.from_arrays([values[n] for n in names], names=names)
    return out.to_pandas(types_mapper=pd.ArrowDtype)


BLOCKS = (
    Block(
        name=NAME,
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=build_exclusions,
        columns=_columns,
    ),
)
