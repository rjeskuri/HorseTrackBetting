"""The track-condition blocks (#921, docs/specs/frame.md): what JRA's going pages said about the
race's course, joined to every runner of the race.

- `track_first` (`track_first_*`): the race date's first publication (smallest `available_utc`) for
  the race's venue and surface, whenever it came out (the evening before counts; one after the
  race's post time is still carried, with its time, for `mask_at` to null).
- `track_last` (`track_last_*`): the latest publication with `available_utc <= post_utc` (a page
  published at the post time counts; a race without a post_utc has none).

Each holds `going`, `rail`, `cushion`, `moisture_goal` and `moisture_4c` of the chosen publication,
its `available_utc` as `<block>_avail_utc` and `has_<block>` (1 when a publication was chosen, else
0 with every other column null). A value a page does not print (the dirt rail and cushion, a
cushion or moisture not yet published) stays null, never 0.

A publication matches a race when venue, race_date and surface are equal; the race's surface is
the jravan `races.surface` (a null or `jump` surface matches none). The source is
`processed/jra/track_condition.parquet` (#228's backfill, rule `available_utc`), read through
`spec.read_year`; a missing file means no publications (`has_` 0 on every row), not an error. A
publication without an `available_utc` is never known, so it is dropped and counted
(`publications_without_available_utc`). The frame is returned with Arrow-backed columns so the
written types are the declared ones in any pandas.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.core import paths
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year

TABLE = "track_condition"
SOURCE = "jra"
FIRST, LAST = "track_first", "track_last"

_STRING = ("going", "rail")
_DOUBLE = ("cushion", "moisture_goal", "moisture_4c")
_VALUES = (*_STRING, *_DOUBLE)
_KEY = ["venue", "day", "surface"]
_ARROW = {
    "string": pa.string(),
    "double": pa.float64(),
    "int8": pa.int8(),
    "timestamp[us, UTC]": pa.timestamp("us", "UTC"),
}
_SOURCE_TYPES = {**{c: pa.string() for c in _STRING}, **{c: pa.float64() for c in _DOUBLE}}
_PUBLICATION = ["venue", "race_date", "surface", *_VALUES, "published_utc", "available_utc"]
_PUB_TYPES = {
    "venue": pa.string(),
    "race_date": pa.date32(),
    "surface": pa.string(),
    **_SOURCE_TYPES,
    "published_utc": pa.timestamp("us", "UTC"),
    "available_utc": pa.timestamp("us", "UTC"),
}


def _columns(name: str) -> list[Column]:
    rule = f"{block_rule(TABLE)}: from each publication's available_utc (availability.yaml)"
    which = (
        "the race date's first publication for the race's venue and surface"
        if name == FIRST
        else "the latest publication at or before post_utc"
    )
    columns = [
        Column("race_id", "key", "string", "jravan/runners.race_id", "the spine's key"),
        Column("horse_id", "key", "string", "jravan/runners.horse_id", "the spine's key"),
    ]
    for value in _VALUES:
        dtype = "string" if value in _STRING else "double"
        note = f"{which}; null where the page does not print it"
        columns.append(
            Column(f"{name}_{value}", "feature", dtype, f"jra/{TABLE}.{value}", rule, note=note)
        )
    columns.append(
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"jra/{TABLE}.available_utc",
            rule,
            note=f"when the chosen publication was known; {which}",
        )
    )
    columns.append(
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"jra/{TABLE}.available_utc, jravan/races.surface",
            rule,
            note="1 when a publication matched (venue, race_date, surface), else 0",
        )
    )
    return columns


def _publications(year: int) -> pa.Table:
    """The year's publications with an available_utc (empty without the file), in the store's
    types; the rows without one are counted and dropped."""
    if not (paths.processed_dir(SOURCE) / f"{TABLE}.parquet").is_file():
        return pa.table({c: pa.array([], t) for c, t in _PUB_TYPES.items()})
    table = read_year(TABLE, columns=_PUBLICATION, year=year, source=SOURCE)
    known = pc.is_valid(table["available_utc"])
    count(
        "publications_without_available_utc",
        len(table) - pc.sum(known).as_py() if len(table) else 0,
    )
    return table.filter(known)


def _day(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values).dt.strftime("%Y-%m-%d")


def _chosen(name: str, spine: pd.DataFrame, publications: pa.Table, surfaces: pa.Table) -> pa.Array:
    """Per spine row, the publication row block `name` takes (null where none), chosen by race."""
    races = spine[["race_id", "venue", "race_date", "post_utc"]].drop_duplicates("race_id")
    races = races.assign(day=_day(races["race_date"])).merge(
        surfaces.to_pandas(), on="race_id", how="left", validate="many_to_one"
    )
    meta = publications.select(["venue", "surface", "published_utc", "available_utc"]).to_pandas()
    meta = meta.assign(
        day=_day(pd.Series(publications["race_date"].to_pylist(), dtype=object)),
        row=range(len(meta)),
        available_utc=pd.to_datetime(meta["available_utc"], utc=True),
    )
    # a null venue or surface matches nothing (pandas would match a null to a null)
    races = races.loc[races[["venue", "surface"]].notna().all(axis=1)]
    meta = meta.loc[meta[["venue", "surface"]].notna().all(axis=1)]
    found = races.merge(meta, on=_KEY, how="inner").sort_values(
        ["available_utc", "published_utc"], kind="stable"
    )
    if name == FIRST:
        taken = found.drop_duplicates("race_id", keep="first")
    else:  # a null post_utc compares false: no publication is known to be before it
        known = found.loc[found["available_utc"] <= found["post_utc"]]
        taken = known.drop_duplicates("race_id", keep="last")
    ids = pa.array(spine["race_id"].to_numpy(dtype=object), type=pa.string())
    taken_ids = pa.array(taken["race_id"].to_numpy(dtype=object), type=pa.string())
    position = pc.index_in(ids, value_set=taken_ids)
    return pc.take(pa.array(taken["row"].to_numpy(dtype="int64")), position)


def _build(name: str, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    publications = _publications(year)
    surfaces = read_year("races", columns=["race_id", "surface"], year=year)
    rows = _chosen(name, spine, publications, surfaces)
    values = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    for value in _VALUES:
        values[f"{name}_{value}"] = pc.take(publications[value].combine_chunks(), rows)
    values[f"{name}_avail_utc"] = pc.take(publications["available_utc"].combine_chunks(), rows)
    values[f"has_{name}"] = pc.cast(pc.is_valid(rows), pa.int8())
    count(f"rows_without_{name}", pc.sum(pc.equal(values[f"has_{name}"], 0)).as_py() or 0)
    columns = _columns(name)
    arrays = [pc.cast(values[c.name], _ARROW[c.dtype]) for c in columns]
    table = pa.Table.from_arrays(arrays, names=[c.name for c in columns])
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _block(name: str) -> Block:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build(name, year, spine)

    return Block(
        name=name,
        panel="runners",
        rule=block_rule(TABLE),
        sources=(SOURCE, "jravan"),
        build=build,
        columns=lambda: _columns(name),
    )


BLOCKS = (_block(FIRST), _block(LAST))
