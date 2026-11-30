"""JV-Data HS (race-horse market sale prices, HOSN) records -> the jravan table `sales`
(`horsetrack japan jravan sales`, #914).

`build_sales` reads `<raw>/stored/HOSN/HS/all.jvd` through `records.iter_file` with the layout
`spec.record_spec('HS')`, keeps one version per sale (`records.latest_versions` on the layout's key
items 血統登録番号, 主催者・市場コード and 市場の開催期間(開始日); a sale whose latest record is a
deletion has no row), so a horse sold more than once keeps a row per sale, and writes
`<out>/sales.parquet` sorted by its content (every column, in schema order) through
`records.write_parquet`: the same records give the same bytes whatever their order in the file.

Every text value is `records.text`. `horse_id` is the trimmed 血統登録番号, null when blank or all
zeros; `sale_code` the trimmed 主催者・市場コード as printed; `sale_name` the trimmed 主催者名称
and 市場の名称 joined by one space (either alone when the other is blank). `sale_start` and
`sale_end` are the 開催期間 dates (`YYYYMMDD`, null when blank, zeros or not a date);
`age_at_sale` 取引時の競走馬の年齢 and `price_yen` 取引価格 integers (the layout's unit is yen, so
no scaling; null when not a number, 0 kept). `available_utc` is 00:00 Asia/Tokyo of the day after
`sale_end`, as UTC (null without a `sale_end`). The table is outside `schemas.TABLES` and has no
availability rule yet (the frame's `sale` block is `pending`). The report holds counts only. See
docs/specs/jravan.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import NoReturn
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import typer

from horsetrack.core import paths
from horsetrack.countries.japan.jravan import records, spec

SOURCE = records.SOURCE
NAME = "sales"
RECORD_TYPE = "HS"
SALES_DIR = ("stored", "HOSN", RECORD_TYPE)
CREATED, KUBUN = "データ作成年月日", "データ区分"
HORSE_ID, CODE, START = "血統登録番号", "主催者・市場コード", "市場の開催期間(開始日)"
END = "市場の開催期間(終了日)"
ORGANISER, MARKET = "主催者名称", "市場の名称"
AGE, PRICE = "取引時の競走馬の年齢", "取引価格"
KEY = (HORSE_ID, CODE, START)
TOKYO = ZoneInfo("Asia/Tokyo")

SALES_SCHEMA = pa.schema(
    [
        ("horse_id", pa.string()),
        ("sale_code", pa.string()),
        ("sale_name", pa.string()),
        ("sale_start", pa.date32()),
        ("sale_end", pa.date32()),
        ("age_at_sale", pa.int64()),
        ("price_yen", pa.int64()),
        ("available_utc", pa.timestamp("us", tz="UTC")),
    ]
)


# ------------------------------------------------------------------------------------------------
# Converters


def _date(value: str | None) -> date | None:
    if value is None or set(value) == {"0"} or len(value) != 8 or not value.isdigit():
        return None
    try:
        return date(int(value[:4]), int(value[4:6]), int(value[6:]))
    except ValueError:
        return None


def _integers(raw: np.ndarray) -> list[int | None]:
    return [None if np.isnan(v) else int(v) for v in records.integer(raw)]


def _name(organiser: str | None, market: str | None) -> str | None:
    return " ".join(part for part in (organiser, market) if part) or None


def _next_midnight_tokyo(day: date | None) -> datetime | None:
    """00:00 Asia/Tokyo of the day after `day`, as a UTC instant."""
    if day is None:
        return None
    after = day + timedelta(days=1)
    return datetime(after.year, after.month, after.day, tzinfo=TOKYO).astimezone(timezone.utc)


# ------------------------------------------------------------------------------------------------
# Records -> rows


def sales_from_records(cols: Mapping[str, np.ndarray]) -> pa.Table:
    """One `sales` row per HS record of `cols`, in `SALES_SCHEMA`."""
    horse_ids = [None if v is None or set(v) == {"0"} else v for v in records.text(cols[HORSE_ID])]
    ends = [_date(v) for v in records.text(cols[END])]
    names = [
        _name(o, m)
        for o, m in zip(records.text(cols[ORGANISER]), records.text(cols[MARKET]), strict=True)
    ]
    values = {
        "horse_id": horse_ids,
        "sale_code": list(records.text(cols[CODE])),
        "sale_name": names,
        "sale_start": [_date(v) for v in records.text(cols[START])],
        "sale_end": ends,
        "age_at_sale": _integers(cols[AGE]),
        "price_yen": _integers(cols[PRICE]),
        "available_utc": [_next_midnight_tokyo(d) for d in ends],
    }
    arrays = [pa.array(values[f.name], type=f.type) for f in SALES_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=SALES_SCHEMA)


# ------------------------------------------------------------------------------------------------
# Build


def _read_latest(path: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """The kept HS records of `path` (one version per sale, deletions dropped), and counts."""
    chunks = list(records.iter_file(path, spec.record_spec(RECORD_TYPE)))
    cols = {name: np.concatenate([c[name] for c in chunks]) for name in chunks[0]} if chunks else {}
    del chunks
    if not cols:
        return cols, {"records": 0, "versions_dropped": 0, "deletions": 0}
    index = pd.DataFrame(
        {name: records.text(cols[name]) for name in dict.fromkeys((*KEY, CREATED, KUBUN))}
    )
    keys = index.drop_duplicates(list(KEY)).shape[0]
    kept = records.latest_versions(index, list(KEY)).index.to_numpy()
    counts = {
        "records": len(index),
        "versions_dropped": len(index) - keys,
        "deletions": keys - len(kept),
    }
    return {name: array[kept] for name, array in cols.items()}, counts


def build_sales(*, raw: Path | None = None, out: Path | None = None) -> records.BuildReport:
    """Read the export's HS all.jvd (`raw` the export root, default `paths.raw_dir('jravan')`) and
    write `sales.parquet` in `out` (default `paths.processed_dir('jravan')`). Returns the counts,
    no record content."""
    root = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    path = root.joinpath(*SALES_DIR, "all.jvd")
    out = Path(out) if out is not None else paths.processed_dir(SOURCE)
    if not path.is_file():
        raise FileNotFoundError(f"no {RECORD_TYPE} file at {path}")
    cols, counts = _read_latest(path)
    table = sales_from_records(cols) if cols else SALES_SCHEMA.empty_table()
    del cols
    table = table.sort_by([(name, "ascending") for name in SALES_SCHEMA.names])
    counts["sales"] = table.num_rows
    counts["horses"] = len(set(table["horse_id"].to_pylist()) - {None})
    for column in ("horse_id", "sale_end", "price_yen", "age_at_sale"):
        counts[f"null_{column}"] = table[column].null_count
    records.write_parquet(table.replace_schema_metadata(None), out / f"{NAME}.parquet")
    return records.BuildReport(name=NAME, counts=counts, by_year={}, unmapped={}, failures=[])


def sales_command() -> None:
    """Parse the JRA-VAN export's HS records into processed/jravan/sales; the counts in
    reports/jravan-sales.json."""
    try:
        report = build_sales()
        written = records.write_build_report(report)
    except (paths.DataDirNotSet, ValueError, LookupError, OSError) as exc:
        _die(f"jravan sales failed: {type(exc).__name__}: {exc}")
    c = report.counts
    typer.echo(f"sales: {c['sales']} sales of {c['horses']} horses from {c['records']} records")
    typer.echo(f"report: {written}")


def _die(message: str) -> NoReturn:
    typer.echo(f"ERROR {message}", err=True)
    raise typer.Exit(1)
