"""JV-Data SE (runner per race) items the runners builder skips -> the jravan-only table
`runner_extras` (`horsetrack japan jravan runner-extras`, #912).

`runner_extras.yaml`, beside this module, maps each SE item (its `records.decode` key) to a column,
a kind (`card` or `result`), a type and the values that mean unset (see the file's header).
`build_runner_extras` reads `<raw>/stored/RACE/SE/<YYYY>.jvd` one year at a time, as
`runners.build_runners` does: one version per runner (`records.latest_versions` on the layout's
key items; a deletion writes nothing) and the JRA venues (01-10) only. It writes
`<out>/runner_extras.parquet`: `race_id`, `race_date`, `horse_no` (null for 馬番 99, as in
`runners`) and `horse_id` (the top-level 血統登録番号), then one column per mapping entry in the
mapping's order, sorted by (race_id, horse_no, horse_id), one row group per race day, the same
inputs giving the same bytes. Every value is the run's own record, never a master's. A repeated
item (1着馬(相手馬)情報) is a list of its occurrences, an unset one null. The table is not in
`schemas.TABLES` and has no availability rule yet (#916). The report,
`reports/jravan-runner-extras.json`, holds counts only. See docs/specs/jravan.md.
"""

from __future__ import annotations

from datetime import date
from functools import cache
from pathlib import Path
from typing import Annotated, Any, NoReturn

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import typer
import yaml

from horsetrack.core import paths
from horsetrack.countries.japan.jravan import keys, races, records, runners, spec

SOURCE = records.SOURCE
NAME = "runner_extras"
SORT_BY = ("race_id", "horse_no", "horse_id")
KINDS = ("card", "result")
RACE_KEY = (races.YEAR, races.MMDD, races.VENUE, races.RACE_NO)  # keys.race_id's arguments
# type -> (arrow type, the integer -> value conversion; None for text)
TYPES: dict[str, tuple[pa.DataType, Any]] = {
    "text": (pa.string(), None),
    "int": (pa.int64(), int),
    "tenths": (pa.float64(), lambda v: round(v / 10, 1)),
    "hundredths": (pa.float64(), lambda v: round(v / 100, 2)),
    "hundred_yen": (pa.int64(), lambda v: int(v) * 100),
    "mssff": (pa.float64(), lambda v: round((v // 10_000) * 60 + (v % 10_000) / 100, 2)),
}
YEAR_COUNTS = ("records", "versions_dropped", "deletions", "non_jra", "rows")


@cache
def mapping() -> dict[str, dict[str, Any]]:
    """`runner_extras.yaml`'s items, in file order: decode key -> {column, kind, type, list,
    unset}, with the defaults filled in."""
    text = Path(__file__).with_name("runner_extras.yaml").read_text(encoding="utf-8")
    out = {}
    for item, entry in yaml.safe_load(text)["items"].items():
        full = {"type": "text", "list": False, **entry, "unset": tuple(entry.get("unset", ()))}
        if full["kind"] not in KINDS or full["type"] not in TYPES:
            raise ValueError(
                f"runner_extras.yaml {item}: kind {full['kind']!r}, type {full['type']!r}"
            )
        out[item] = full
    return out


def columns(kind: str) -> list[str]:
    """The table's columns of the mapping entries of `kind`, in the table's order."""
    return [e["column"] for e in mapping().values() if e["kind"] == kind]


def schema() -> pa.Schema:
    """The table's schema: the keys, then each entry's column (a list for a repeated item)."""
    fields = [
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("horse_no", pa.int64()),
        ("horse_id", pa.string()),
    ]
    for entry in mapping().values():
        kind = TYPES[entry["type"]][0]
        fields.append((entry["column"], pa.list_(kind) if entry["list"] else kind))
    return pa.schema(fields)


def _check_layout(layout: spec.RecordSpec) -> None:
    """Every mapped item is in the layout, repeated exactly when the mapping says it is a list."""
    axes = records.leaf_axes(layout)
    for item, entry in mapping().items():
        if item not in axes:
            raise ValueError(f"runner_extras.yaml maps {item!r}, which the SE layout lacks")
        if bool(axes[item]) != entry["list"]:
            raise ValueError(f"runner_extras.yaml {item!r}: list {entry['list']}, layout axes "
                             f"{axes[item]}")  # fmt: skip


def _values(raw: np.ndarray, entry: dict[str, Any]) -> list:
    """One item's values (a list per record for a repeated item), the unset ones None."""
    convert, unset = TYPES[entry["type"]][1], entry["unset"]
    if convert is None:
        flat = records.text(raw).reshape(-1)
        values = [None if v in unset else v for v in flat]
    else:
        flat = records.integer(raw).reshape(-1)
        values = [None if np.isnan(v) or v in unset else convert(v) for v in flat]
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out.reshape(raw.shape).tolist()


def _rows(cols: dict[str, np.ndarray], target: pa.Schema) -> pa.Table:
    """The table's rows of the decoded JRA records `cols` (a record without a race id dropped)."""
    text = [records.text(cols[k]) for k in RACE_KEY]
    race_id = [keys.race_id(*k) for k in zip(*text, strict=True)]
    numbers = records.integer(cols[runners.HORSE_NO])
    data: dict[str, list] = {
        "race_id": race_id,
        "race_date": [None if r is None else date.fromisoformat(r.split(":")[1]) for r in race_id],
        "horse_no": [None if np.isnan(v) or v == runners.UNDRAWN else int(v) for v in numbers],
        "horse_id": records.text(cols[runners.HORSE_ID]).tolist(),
    }
    for item, entry in mapping().items():
        data[entry["column"]] = _values(cols[item], entry)
    table = pa.table({f.name: pa.array(data[f.name], f.type) for f in target}, schema=target)
    return table.filter(pc.is_valid(table["race_id"]))


def build_runner_extras(
    *, years: list[int] | None = None, raw: Path | None = None, out: Path | None = None
) -> records.BuildReport:
    """Build `<out>/runner_extras.parquet` (default `paths.processed_dir('jravan')`) from the SE
    files of `years` (default every year file) under `raw` (default `paths.raw_dir('jravan')`),
    one year at a time; `<out>/runners.parquet` is never touched. Counts only in the report."""
    raw = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    folder = (
        paths.processed_dir(SOURCE) if out is None else paths.outside_repo(Path(out), what="out")
    )
    layout = spec.record_spec(runners.RECORD_TYPE)
    _check_layout(layout)
    key = [item.name for item in layout.items if item.is_key]
    version = [*key, runners.CREATED, runners.KUBUN]
    wanted = list(dict.fromkeys((*version, runners.HORSE_NO, runners.HORSE_ID, *mapping())))
    target = schema()
    by_year: dict[int, dict[str, int]] = {}
    tables: list[pa.Table] = []
    files = races._year_files(raw / "stored" / "RACE" / runners.RECORD_TYPE, years)
    for year, path in files.items():
        counts = by_year[year] = dict.fromkeys(YEAR_COUNTS, 0)
        chunks = [{k: part[k] for k in wanted} for part in records.iter_file(path, layout)]
        if not chunks:
            continue
        cols = {k: np.concatenate([c[k] for c in chunks]) for k in wanted}
        del chunks
        index = pd.DataFrame({k: records.text(cols[k]) for k in version})
        versions = len(index.drop_duplicates(key))
        kept = records.latest_versions(index, key)
        jra = np.array(
            [keys.jurisdiction(v) == races.JURISDICTION for v in kept[races.VENUE]], bool
        )
        use = np.flatnonzero(index.index.isin(kept.index[jra]))
        table = _rows({k: cols[k][use] for k in wanted}, target)
        counts |= {
            "records": len(index),
            "versions_dropped": len(index) - versions,
            "deletions": versions - len(kept),
            "non_jra": int((~jra).sum()),
            "rows": table.num_rows,
        }
        tables.append(table)
        del cols, index, kept
    table = pa.concat_tables(tables) if tables else target.empty_table()
    table = table.take(pc.sort_indices(table, [(c, "ascending") for c in SORT_BY]))
    records.write_parquet(table, folder / f"{NAME}.parquet", by_day=True)
    totals = {k: sum(c[k] for c in by_year.values()) for k in YEAR_COUNTS}
    return records.BuildReport(
        name="runner-extras",
        counts={"years": len(by_year), **totals},
        by_year=by_year,
        unmapped={},
        failures=[],
    )


def runner_extras_command(
    year: Annotated[
        list[int] | None, typer.Option("--year", help="Only this year (repeatable).")
    ] = None,
) -> None:
    """Build processed/jravan/runner_extras.parquet, the SE items the runners builder skips; the
    counts go to <reports dir>/jravan-runner-extras.json."""
    try:
        report = build_runner_extras(years=year or None)
        target = records.write_build_report(report)
    except (paths.DataDirNotSet, ValueError, LookupError, OSError) as exc:
        _die(f"jravan runner-extras failed: {type(exc).__name__}: {exc}")
    c = report.counts
    typer.echo(
        f"SE: {c['years']} years, {c['records']} records, {c['rows']} rows written, "
        f"{c['versions_dropped']} versions dropped, {c['deletions']} deletions, "
        f"{c['non_jra']} non-JRA runners"
    )
    typer.echo(f"report: {target}")


def _die(message: str) -> NoReturn:
    typer.echo(f"ERROR {message}", err=True)
    raise typer.Exit(1)
