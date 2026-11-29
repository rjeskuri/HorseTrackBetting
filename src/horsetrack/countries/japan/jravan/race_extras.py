"""JV-Data RA items the races builder does not map -> the jravan-only `race_extras` (#911).

`race_extras.yaml` maps each RA item (a `records.decode` key) to an ASCII column, a kind (`card`,
`going` or `result`) and a dtype. Every RA item but the record type ID is read by `races.py`
(`races.ITEMS`) or listed there: `extras_from_records` and `build_race_extras` refuse, naming it,
an item that is neither. Values are decoded raw: a code is its text as printed (trimmed, blank
null), an `int64` item its digits, a repeated item a list of its occurrences in layout order (a
blank occurrence null). A going code (kind `going`) that is blank or all zeros is JV-Data's
"unset": null. `weather` translates 天候コード to #402's vocabulary (WEATHERS); a code outside it
keeps its raw value with `weather` null and is counted in the report.

`build_race_extras` reads `raw/jravan/stored/RACE/RA/<YYYY>.jvd` one year at a time, keeps the
races `races.build_races` keeps (the latest version per race, JRA venues, a race_id) and writes
`processed/jravan/race_extras.parquet` sorted by race_id, one row group per race day, the same
bytes for the same inputs. It never writes the races table. See docs/specs/jravan.md.
"""

from __future__ import annotations

import collections
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import typer
import yaml

from horsetrack.core import paths
from horsetrack.countries.japan.jravan import keys, races, records, spec

SOURCE = records.SOURCE
NAME = "race_extras"
MAPPING_PATH = Path(__file__).with_name("race_extras.yaml")
KINDS = ("card", "going", "result")
DTYPES = {
    "string": pa.string(),
    "int64": pa.int64(),
    "list<string>": pa.list_(pa.string()),
    "list<int64>": pa.list_(pa.int64()),
}
WEATHER_ITEM = "天候コード"
WEATHER = "weather"
WEATHERS = {
    "1": "FINE",
    "2": "CLOUDY",
    "3": "RAIN",
    "4": "LIGHT RAIN",
    "5": "SNOW",
    "6": "LIGHT SNOW",
}
_COLUMN = re.compile(r"[a-z][a-z0-9_]*")
_RESERVED = ("race_id", "race_date", WEATHER)
_RACE_KEY = (races.YEAR, races.MMDD, races.VENUE, races.RACE_NO)
YEAR_COUNTS = ("records", "versions_dropped", "deletions", "non_jra", "races_written")


@dataclass(frozen=True)
class Extra:
    """One mapped RA item: its `records.decode` key, column, kind and dtype."""

    item: str
    column: str
    kind: str
    dtype: str


@lru_cache(maxsize=1)
def mapping() -> tuple[Extra, ...]:
    """The committed mapping, in file order; ValueError for a bad entry."""
    doc = yaml.safe_load(MAPPING_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"{MAPPING_PATH.name}: not a mapping of RA items")
    out, seen = [], set(_RESERVED)
    for item, entry in doc.items():
        extra = Extra(str(item), str(entry["column"]), str(entry["kind"]), str(entry["dtype"]))
        if extra.kind not in KINDS or extra.dtype not in DTYPES:
            raise ValueError(f"{MAPPING_PATH.name}: {item}: kind in {KINDS}, dtype in {DTYPES}")
        if not _COLUMN.fullmatch(extra.column) or extra.column in seen:
            raise ValueError(f"{MAPPING_PATH.name}: {item}: column {extra.column!r} bad or taken")
        seen.add(extra.column)
        out.append(extra)
    return tuple(out)


def schema() -> pa.Schema:
    """race_extras' columns and types: the keys, the mapping's columns, then `weather`."""
    return pa.schema(
        [
            ("race_id", pa.string()),
            ("race_date", pa.date32()),
            *((e.column, DTYPES[e.dtype]) for e in mapping()),
            (WEATHER, pa.string()),
        ]
    )


def _check_items(items: list[str]) -> None:
    """ValueError naming the items (but the first, the record type ID) that neither races.py
    reads nor the mapping lists."""
    mapped = {e.item for e in mapping()}
    unknown = [k for k in items[1:] if k not in races.ITEMS and k not in mapped]
    if unknown:
        raise ValueError(
            f"RA items neither races.py nor {MAPPING_PATH.name} maps: {', '.join(unknown)}"
        )


def _unset(code: str | None) -> bool:
    return code is None or set(code) == {"0"}


def _values(raw: np.ndarray, extra: Extra) -> pa.Array:
    """One item's decoded column, of its declared type."""
    repeated = extra.dtype.startswith("list<")
    if raw.ndim > 2 or (raw.ndim == 2 and not repeated):
        raise ValueError(f"RA item {extra.item}: shape {raw.shape} for dtype {extra.dtype}")
    n = raw.shape[0]
    flat = raw.reshape(-1)
    if "int64" in extra.dtype:
        values = pa.array(records.integer(flat), type=pa.float64(), from_pandas=True)
        values = values.cast(pa.int64())
    else:
        text = records.text(flat)
        if extra.kind == "going":
            text = np.array([None if _unset(t) else t for t in text], dtype=object)
        values = pa.array(text, type=pa.string())
    if not repeated:
        return values
    width = 1 if raw.ndim == 1 else raw.shape[1]
    offsets = pa.array(np.arange(0, n * width + 1, width, dtype=np.int32), type=pa.int32())
    return pa.ListArray.from_arrays(offsets, values, type=DTYPES[extra.dtype])


def _table(cols: Mapping[str, np.ndarray]) -> tuple[pa.Table, collections.Counter]:
    """The race_extras rows of `cols` and the weather codes outside WEATHERS (code -> count)."""
    text = {name: records.text(cols[name]) for name in _RACE_KEY}
    race_ids = [keys.race_id(*k) for k in zip(*(text[n] for n in _RACE_KEY), strict=True)]
    days = [date.fromisoformat(r.split(":")[1]) if r else None for r in race_ids]
    arrays: dict[str, pa.Array] = {
        "race_id": pa.array(race_ids, type=pa.string()),
        "race_date": pa.array(days, type=pa.date32()),
    }
    for extra in mapping():
        if extra.item not in cols:
            raise ValueError(f"the RA layout has no item {extra.item} ({MAPPING_PATH.name})")
        arrays[extra.column] = _values(np.asarray(cols[extra.item]), extra)
    unmapped: collections.Counter = collections.Counter()
    weather = []
    for code in records.text(cols[WEATHER_ITEM]):
        if _unset(code):
            weather.append(None)
            continue
        weather.append(WEATHERS.get(code))
        if code not in WEATHERS:
            unmapped[code] += 1
    arrays[WEATHER] = pa.array(weather, type=pa.string())
    return pa.Table.from_pydict(arrays, schema=schema()), unmapped


def extras_from_records(cols: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """One race_extras row per RA record of `cols` (as `records.decode` returns them: JRA venues,
    one version per race): race_id, race_date, the mapping's columns, then `weather`."""
    _check_items(list(cols))
    return _table(cols)[0].to_pandas(types_mapper=pd.ArrowDtype)


def _read_year(path: Path, layout: spec.RecordSpec, wanted: list[str]) -> dict[str, np.ndarray]:
    chunks = [{n: part[n] for n in wanted} for part in records.iter_file(path, layout)]
    if not chunks:
        return {}
    return {n: np.concatenate([c[n] for c in chunks]) for n in wanted}


def build_race_extras(
    *, years: list[int] | None = None, raw: Path | None = None, out: Path | None = None
) -> records.BuildReport:
    """Build `race_extras.parquet` from the RA files of `years` (default: every year file), one
    year at a time; the report holds counts and codes only."""
    raw = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    out = Path(out) if out is not None else paths.processed_dir(SOURCE)
    layout = spec.record_spec("RA")
    _check_items(list(records.leaf_axes(layout)))
    key = [item.name for item in layout.items if item.is_key]
    wanted = list(
        dict.fromkeys([*key, races.CREATED, races.KUBUN, *_RACE_KEY, *(e.item for e in mapping())])
    )
    by_year: dict[int, dict[str, int]] = {}
    unmapped: collections.Counter = collections.Counter()
    tables = []
    for year, path in races._year_files(raw / "stored" / "RACE" / "RA", years).items():
        counts = by_year[year] = dict.fromkeys(YEAR_COUNTS, 0)
        cols = _read_year(path, layout, wanted)
        if not cols:
            continue
        index = pd.DataFrame(
            {n: records.text(cols[n]) for n in dict.fromkeys([*key, races.CREATED, races.KUBUN])}
        )
        counts["records"] = len(index)
        races_kept = index.drop_duplicates(key).shape[0]
        kept = records.latest_versions(index, key)
        counts["versions_dropped"] = len(index) - races_kept
        counts["deletions"] = races_kept - len(kept)
        rows = np.flatnonzero(index.index.isin(kept.index))
        venues = records.text(cols[races.VENUE])[rows]
        jra = rows[[keys.jurisdiction(v) == races.JURISDICTION for v in venues]]
        counts["non_jra"] = len(rows) - len(jra)
        table, codes = _table({n: a[jra] for n, a in cols.items()})
        table = table.filter(pc.is_valid(table["race_id"]))
        counts["races_written"] = table.num_rows
        unmapped.update(codes)
        tables.append(table)
    table = pa.concat_tables(tables) if tables else schema().empty_table()
    if len(set(table["race_id"].to_pylist())) != table.num_rows:
        raise ValueError("RA races share a race_id with another race")
    table = table.sort_by([("race_id", "ascending")])
    records.write_parquet(table, out / f"{NAME}.parquet", by_day=True)
    totals = {k: sum(c[k] for c in by_year.values()) for k in YEAR_COUNTS}
    return records.BuildReport(
        name=NAME,
        counts={"years": len(by_year), **totals},
        by_year=by_year,
        unmapped={WEATHER: dict(sorted(unmapped.items()))},
        failures=[],
    )


def race_extras_command(
    year: Annotated[
        list[int] | None, typer.Option("--year", help="Only this year (repeatable).")
    ] = None,
) -> None:
    """Build the jravan-only race_extras (the RA items races does not map) from the JV-Data RA
    records; the report (counts and codes only) goes to <reports dir>/jravan-race_extras.json."""
    report = build_race_extras(years=year or None)
    target = records.write_build_report(report)
    c = report.counts
    typer.echo(
        f"RA extras: {c['years']} years, {c['records']} records, {c['races_written']} races "
        f"written, {c['versions_dropped']} versions dropped, {c['deletions']} deletions, "
        f"{c['non_jra']} non-JRA races"
    )
    codes = report.unmapped[WEATHER]
    if codes:
        typer.echo("unmapped weather: " + ", ".join(f"{k} x{n}" for k, n in codes.items()))
    typer.echo(f"report: {target}")
