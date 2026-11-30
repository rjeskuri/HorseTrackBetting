"""The frame blocks of the jravan `runner_extras` table (#912): `runner_extra`, its card items, and
`y_runner_extra`, its result items as y_ labels, one row per spine runner each
(docs/specs/frame.md).

A runner's row is the table's row of its (race_id, horse_id). Each block carries the table's
columns of its kind (`jravan.runner_extras.columns`, the mapping `runner_extras.yaml`) in the
table's order, as `runner_extra_<column>` and `y_runner_extra_<column>` with the table's type,
null where the runner has no row (`has_runner_extra` and `y_has_runner_extra` 0, else 1).
`runner_extra`'s rule is `block_rule('runner_extras')`: 'avail' since #916 (the owner's rule, epic
#892), so `runner_extra_avail_utc` is `rules.avail_utc` of the row; a table without a rule would
be 'pending' with it all null, a 'static' one has no avail column. `y_runner_extra` is a 'label'
block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa

from horsetrack.countries.japan.frame.rules import avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year
from horsetrack.countries.japan.jravan import runner_extras

TABLE = runner_extras.NAME
SOURCE = f"jravan/{TABLE}"
FEATURES, LABELS = "runner_extra", "y_runner_extra"
_AVAIL = "timestamp[us, UTC]"
_UTC_PANDAS = "datetime64[us, UTC]"
_LABEL_RULE = "label: a post-race item of the runner's SE record, never a feature at t"


def _dtype(kind: pa.DataType) -> str:
    if pa.types.is_list(kind):
        return f"list<{_dtype(kind.value_type)}>"
    return {pa.string(): "string", pa.int64(): "int64", pa.float64(): "float64"}[kind]


def _rule_text() -> str:
    rule = block_rule(TABLE)
    if rule == "pending":
        return f"{TABLE}: pending, no availability rule yet (#916; availability.yaml)"
    return f"{TABLE}: {rule} (availability.yaml)"


def _keys() -> list[Column]:
    return [Column(k, "key", "string", f"jravan/runners.{k}", "the spine's") for k in KEYS]


def _feature_columns() -> list[Column]:
    schema, rule = runner_extras.schema(), _rule_text()
    out = _keys()
    for c in runner_extras.columns("card"):
        dtype = _dtype(schema.field(c).type)
        out.append(Column(f"{FEATURES}_{c}", "feature", dtype, f"{SOURCE}.{c}", rule))
    if block_rule(TABLE) in ("avail", "pending"):
        out.append(Column(f"{FEATURES}_avail_utc", "avail", _AVAIL, SOURCE, rule))
    out.append(Column(f"has_{FEATURES}", "has", "int8", SOURCE, rule))
    return out


def _label_columns() -> list[Column]:
    schema = runner_extras.schema()
    out = _keys()
    for c in runner_extras.columns("result"):
        dtype = _dtype(schema.field(c).type)
        out.append(Column(f"{LABELS}_{c}", "label", dtype, f"{SOURCE}.{c}", _LABEL_RULE))
    out.append(Column(f"y_has_{FEATURES}", "has", "int8", SOURCE, _LABEL_RULE))
    return out


def _matched(year: int, spine: pd.DataFrame, kind: str) -> tuple[pa.Table, np.ndarray]:
    """The table's `kind` columns on the spine's rows (null where a runner has none), and per
    spine row whether it has one."""
    wanted = runner_extras.columns(kind)
    table = read_year(TABLE, columns=[*KEYS, *wanted], year=year)
    index: dict[tuple, int] = {}
    for i, k in enumerate(zip(*(table.column(c).to_pylist() for c in KEYS), strict=True)):
        if k[1] is None:
            continue  # the spine drops a runner without a horse_id
        if k in index:
            raise ValueError(f"{TABLE} holds {k} twice")
        index[k] = i
    rows = pa.array(
        [index.get(k) for k in zip(*(spine[c].tolist() for c in KEYS), strict=True)], pa.int64()
    )
    found = rows.is_valid().to_numpy(zero_copy_only=False)
    count("rows_matched", int(found.sum()))
    return table.select(wanted).take(rows), found


def _values(taken: pa.Table, spine: pd.DataFrame, prefix: str) -> pd.DataFrame:
    values = taken.to_pandas(types_mapper=pd.ArrowDtype).set_axis(spine.index)
    values.columns = [f"{prefix}_{c}" for c in taken.column_names]
    return pd.concat([spine.loc[:, list(KEYS)], values], axis=1)


def _build_features(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    taken, found = _matched(year, spine, "card")
    out = _values(taken, spine, FEATURES)
    rule = block_rule(TABLE)
    if rule == "avail":
        known = pd.concat([spine, taken.to_pandas().set_axis(spine.index)], axis=1)
        out[f"{FEATURES}_avail_utc"] = avail_utc(TABLE, known).astype(_UTC_PANDAS).where(found)
    elif rule == "pending":
        out[f"{FEATURES}_avail_utc"] = pd.Series(pd.NaT, index=spine.index, dtype=_UTC_PANDAS)
    out[f"has_{FEATURES}"] = found.astype(np.int8)
    return out


def _build_labels(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    taken, found = _matched(year, spine, "result")
    out = _values(taken, spine, LABELS)
    out[f"y_has_{FEATURES}"] = found.astype(np.int8)
    return out


BLOCKS = (
    Block(
        name=FEATURES,
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=_build_features,
        columns=_feature_columns,
    ),
    Block(
        name=LABELS,
        panel="runners",
        rule="label",
        sources=("jravan",),
        build=_build_labels,
        columns=_label_columns,
    ),
)
