"""JV-Data UM static items with HY's name meanings, and the BN (owner) and BR (breeder) masters ->
the jravan-only tables `horse_extras`, `owners` and `breeders` (`horsetrack japan jravan people`,
#913).

`build_people` reads `<raw>/stored/DIFN/{UM,BN,BR}/all.jvd` and `<raw>/stored/HOYU/HY/all.jvd`
(only the items it maps, chunk by chunk), keeps one version per key (`records.latest_versions` on
the layout's key item; a deletion has no row; UM データ区分 9, a deregistration, is an ordinary
version) and writes, through `records.write_parquet`, each table sorted by its key, the same
inputs giving the same bytes:

- `horse_extras`, one row per UM horse: `horse_id`, `horse_mark_code`, `breed_code`,
  `registered_date` (null when blank or all zeros), `breeder_code`, `breeder_name` (法人格無),
  `origin` and `name_meaning` (HY's 馬名の意味由来 of the same horse, null without one; an HY
  horse with no UM row adds no row). UM's current items (owner, trainer, affiliation,
  deregistration, prizes, placings) are never read.
- `owners` (BN): `owner_code`, `owner_name_full` (法人格有), `owner_name` (法人格無), `silks`.
- `breeders` (BR): `breeder_code`, `breeder_name_full`, `breeder_name`, `prefecture`.

Every text value is `records.text`; the year and career totals are not kept. The tables are not in
`schemas.TABLES` and have no availability rule yet (#916). The report,
`reports/jravan-people.json`, holds counts only. See docs/specs/jravan.md.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import NoReturn

import numpy as np
import pyarrow as pa
import typer

from horsetrack.core import paths
from horsetrack.countries.japan.jravan import masters, records

SOURCE = records.SOURCE
FILE_NAME = "all.jvd"
HORSE_ID = masters.HORSE_ID

# table -> its record type, its folder under the export root, and its columns as
# (column, record item, arrow type), the key first
TABLES: dict[str, tuple[str, tuple[str, ...], tuple[tuple[str, str, pa.DataType], ...]]] = {
    "horse_extras": ("UM", ("stored", "DIFN", "UM"), (
        ("horse_id", HORSE_ID, pa.string()),
        ("horse_mark_code", masters.MARK, pa.string()),
        ("breed_code", "品種コード", pa.string()),
        ("registered_date", "競走馬登録年月日", pa.date32()),
        ("breeder_code", "生産者コード", pa.string()),
        ("breeder_name", "生産者名(法人格無)", pa.string()),
        ("origin", masters.ORIGIN, pa.string()),
    )),
    "owners": ("BN", ("stored", "DIFN", "BN"), (
        ("owner_code", "馬主コード", pa.string()),
        ("owner_name_full", "馬主名(法人格有)", pa.string()),
        ("owner_name", "馬主名(法人格無)", pa.string()),
        ("silks", "服色標示", pa.string()),
    )),
    "breeders": ("BR", ("stored", "DIFN", "BR"), (
        ("breeder_code", "生産者コード", pa.string()),
        ("breeder_name_full", "生産者名(法人格有)", pa.string()),
        ("breeder_name", "生産者名(法人格無)", pa.string()),
        ("prefecture", "生産者住所自治省名", pa.string()),
    )),
}  # fmt: skip
MEANING_RECORD, MEANING_DIR, MEANING = "HY", ("stored", "HOYU", "HY"), "馬名の意味由来"
MEANING_COLUMN = "name_meaning"


def schema(table: str) -> pa.Schema:
    """The schema of one of the three tables."""
    fields = [(column, kind) for column, _, kind in TABLES[table][2]]
    if table == "horse_extras":
        fields.append((MEANING_COLUMN, pa.string()))
    return pa.schema(fields)


def _read(
    raw: Path, record_type: str, folder: tuple[str, ...], items: tuple[str, ...], counts: dict
) -> dict[str, np.ndarray]:
    """The `items` of the kept records (one version per key), their counts under `record_type`."""
    found: dict[str, int] = {}
    path = raw.joinpath(*folder, FILE_NAME)
    if not path.is_file():
        raise FileNotFoundError(f"no {record_type} file at {path}")
    cols = masters._read_latest(path, record_type, (masters.KUBUN, masters.CREATED, *items), found)
    counts.update({f"{record_type}_{k}": v for k, v in found.items()})
    return cols


def _table(table: str, cols: dict[str, np.ndarray], dates: collections.Counter) -> pa.Table:
    """The table's rows of the kept records `cols`, sorted by the key."""
    values: dict[str, list] = {}
    for column, item, kind in TABLES[table][2]:
        text = records.text(cols[item])
        values[column] = masters._dates(text, dates) if kind == pa.date32() else list(text)
    key = TABLES[table][2][0][0]
    order = sorted(
        range(len(values[key])), key=lambda i: (values[key][i] is None, values[key][i] or "")
    )
    return pa.table({c: pa.array([values[c][i] for i in order], k) for c, _, k in TABLES[table][2]})


def build_people(*, raw: Path | None = None, out: Path | None = None) -> records.BuildReport:
    """Build `horse_extras`, `owners` and `breeders` in `out` (default `processed/jravan`) from
    the UM, HY, BN and BR records under the export root `raw` (default `raw/jravan`); no other
    table there is touched. The report holds counts only."""
    raw = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    folder = (
        paths.processed_dir(SOURCE) if out is None else paths.outside_repo(Path(out), what="out")
    )
    counts: dict[str, int] = {}
    dates: collections.Counter = collections.Counter()
    tables: dict[str, pa.Table] = {}
    for name, (record_type, where, columns) in TABLES.items():
        items = tuple(item for _, item, _ in columns)
        tables[name] = _table(name, _read(raw, record_type, where, items, counts), dates)

    hy = _read(raw, MEANING_RECORD, MEANING_DIR, (HORSE_ID, MEANING), counts)
    meanings = dict(zip(records.text(hy[HORSE_ID]), records.text(hy[MEANING]), strict=True))
    del hy
    horses = tables["horse_extras"]["horse_id"].to_pylist()
    counts["name_meanings_matched"] = sum(h in meanings for h in horses)
    tables["horse_extras"] = tables["horse_extras"].append_column(
        MEANING_COLUMN, pa.array([meanings.get(h) for h in horses], pa.string())
    )

    for name, table in tables.items():
        records.write_parquet(table.cast(schema(name)), folder / f"{name}.parquet")
        counts[f"{name}_written"] = table.num_rows
    counts["invalid_dates"] = dates[masters.INVALID_DATE]
    return records.BuildReport(name="people", counts=counts, by_year={}, unmapped={}, failures=[])


def people_command() -> None:
    """Build processed/jravan's horse_extras, owners and breeders from the JV-Data UM, HY, BN and
    BR records; the counts go to <reports dir>/jravan-people.json."""
    try:
        report = build_people()
        target = records.write_build_report(report)
    except (paths.DataDirNotSet, ValueError, LookupError, OSError) as exc:
        _die(f"jravan people failed: {type(exc).__name__}: {exc}")
    c = report.counts
    for record_type, table in (("UM", "horse_extras"), ("BN", "owners"), ("BR", "breeders")):
        typer.echo(
            f"{record_type}: {c[f'{record_type}_records']} records, "
            f"{c[f'{record_type}_versions_dropped']} versions dropped, "
            f"{c[f'{record_type}_deletions']} deletions, {c[f'{table}_written']} {table} written"
        )
    typer.echo(
        f"HY: {c['HY_records']} records, {c['name_meanings_matched']} horses with a name meaning"
    )
    typer.echo(f"report: {target}")


def _die(message: str) -> NoReturn:
    typer.echo(f"ERROR {message}", err=True)
    raise typer.Exit(1)
