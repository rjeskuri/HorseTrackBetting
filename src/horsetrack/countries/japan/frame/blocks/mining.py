"""The DM and TM data-mining blocks (#917, docs/specs/frame.md): JV-Data's time-type (DM) and
match-type (TM) predictions, one block per kind over the jravan `mining_predictions` table.

`mining_<kind>` (`mining_dm`, `mining_tm`; rows of `kind` DM, TM) joins each spine runner by
`race_id` and the spine's `horse_no`: `value`, `error_plus_s`, `error_minus_s` (TM has no error
figures: null) and `rank`. The avail is the row's own `created_utc`, from the `mining_predictions`
rule (`rules.avail_utc`; rule C of #406: known once the kept record's creation stamp has passed, no
fallback), so a prediction created after the post is masked before it, per row. `has_mining_<kind>`
is 1 when the table has a row of the kind for the runner's (race_id, horse_no), else 0 with every
value and the avail null. A row with a null `created_utc` keeps its values and flag, its avail
null: in no view. Rows of horse numbers the spine lacks are dropped (counted in
`unmatched_mining_<kind>`); a runner without a horse_no has no row.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.countries.japan.frame.rules import avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import Block, Column, count, read_year

TABLE = "mining_predictions"
KINDS = ("dm", "tm")
_FIGURES = (
    ("value", "double", pa.float64()),
    ("error_plus_s", "double", pa.float64()),
    ("error_minus_s", "double", pa.float64()),
    ("rank", "int64", pa.int64()),
)
_READ = ["race_id", "horse_no", "kind", *(name for name, _, _ in _FIGURES), "created_utc"]
_TIME = pa.timestamp("us", tz="UTC")
_RULE = (
    f"{TABLE}: {block_rule(TABLE)}, from the row's created_utc, no fallback "
    "(availability.yaml, rule C of #406)"
)


def _columns(kind: str) -> list[Column]:
    prefix = f"mining_{kind}_"
    columns = [
        Column("race_id", "key", "string", "jravan/runners.race_id", "the spine's key"),
        Column("horse_id", "key", "string", "jravan/runners.horse_id", "the spine's key"),
    ]
    for name, dtype, _ in _FIGURES:
        note = "null for an unset figure"
        if kind == "tm" and name.startswith("error"):
            note = "TM carries no error figures: always null"
        columns.append(
            Column(prefix + name, "feature", dtype, f"jravan/{TABLE}.{name}", _RULE, note=note)
        )
    columns += [
        Column(
            prefix + "avail_utc",
            "avail",
            "timestamp[us, tz=UTC]",
            f"jravan/{TABLE}.created_utc",
            _RULE,
            note="null where the row has no creation stamp, or no row: in no view",
        ),
        Column(
            f"has_mining_{kind}",
            "has",
            "int8",
            f"jravan/{TABLE}.race_id, horse_no, kind",
            _RULE,
            note=f"1 when the table has a {kind.upper()} row for the runner's (race_id, horse_no), "
            "else 0",
        ),
    ]
    return columns


def _runner_key(race_id: pa.Array, horse_no: pa.Array) -> pa.Array:
    """`race_id|horse_no` per row, null where either is null."""
    return pc.binary_join_element_wise(race_id, pc.cast(horse_no, pa.string()), "|")


def _build(kind: str, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    table = read_year(TABLE, columns=_READ, year=year)
    table = table.filter(pc.equal(table["kind"], kind.upper()))
    table = table.filter(pc.is_valid(table["horse_no"]))
    keys = _runner_key(table["race_id"].combine_chunks(), table["horse_no"].combine_chunks())
    if len(keys) and pc.count_distinct(keys, mode="all").as_py() != len(keys):
        raise ValueError(f"{TABLE} {kind.upper()} of {year}: a (race_id, horse_no) is repeated")
    race_id = pa.array(spine["race_id"].to_numpy(dtype=object), type=pa.string())
    horse_id = pa.array(spine["horse_id"].to_numpy(dtype=object), type=pa.string())
    horse_no = pa.array(spine["horse_no"].astype("Int64"), type=pa.int64())
    row = pc.index_in(_runner_key(race_id, horse_no), value_set=keys, skip_nulls=True)
    count(f"unmatched_mining_{kind}", len(keys) - int(pc.count(row).as_py()))

    prefix = f"mining_{kind}_"
    values = {"race_id": race_id, "horse_id": horse_id}
    for name, _, arrow in _FIGURES:
        values[prefix + name] = pc.cast(pc.take(table[name].combine_chunks(), row), arrow)
    created = pc.take(table["created_utc"].combine_chunks(), row).to_pandas()
    # the rule reads the row's own time; a null time is a null avail
    when = avail_utc(TABLE, pd.DataFrame({"created_utc": created}))
    values[prefix + "avail_utc"] = pa.array(when, type=_TIME)
    values[f"has_mining_{kind}"] = pc.cast(pc.is_valid(row), pa.int8())
    names = [c.name for c in _columns(kind)]
    out = pa.Table.from_arrays([values[n] for n in names], names=names)
    return out.to_pandas(types_mapper=pd.ArrowDtype)


def _block(kind: str) -> Block:
    return Block(
        name=f"mining_{kind}",
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=lambda year, spine: _build(kind, year, spine),
        columns=lambda: _columns(kind),
    )


BLOCKS = tuple(_block(kind) for kind in KINDS)
