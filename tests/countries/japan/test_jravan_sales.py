"""JV-Data HS (HOSN: race-horse market sale prices) records into the jravan table `sales`
(ticket #914).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jravan.sales`:
- `SALES_SCHEMA: pyarrow.Schema`, exactly the columns and types of `SALES_TYPES` below, in order.
- `build_sales() -> records.BuildReport` reads `<raw>/stored/HOSN/HS/all.jvd` (`raw` the export
  root, default `paths.raw_dir('jravan')`) with the layout `spec.record_spec('HS')` from the
  workbook at run time and writes `<processed jravan>/sales.parquet` (default
  `paths.processed_dir('jravan')`) with `SALES_SCHEMA`: one row per HS record, every sale kept (a
  horse sold twice has two rows). The same records give the same bytes, whatever their order in
  the file.
- `horsetrack japan jravan sales`: `build_sales()` with the defaults.

Each column and the workbook item it comes from (names as `spec.record_spec('HS')` returns them;
every text value `records.text`, trimmed of half- and full-width spaces):
- `horse_id` 血統登録番号; `sale_code` 主催者・市場コード, as printed;
- `sale_name` 主催者名称 and 市場の名称: both trimmed texts, the organiser's before the market's
  (the separator is the coder's);
- `sale_start`, `sale_end` 市場の開催期間(開始日) / (終了日), `YYYYMMDD` as a date;
- `age_at_sale` 取引時の競走馬の年齢, an integer (0 is a foal's sale: 0, not null);
- `price_yen` 取引価格 as an integer. The JV-Data layout gives its unit as yen (単位 円), so the
  printed number is the price in yen, unscaled.
- `available_utc` 00:00 Asia/Tokyo on the day after `sale_end`, as a UTC instant.

The HS section built here (`jravan_workbook`) uses the workbook's item names with invented widths
and order, so nothing may be sliced by hand; every value is made up (D21: the workbook and the
export are licensed and stay under `$HORSETRACK_DATA_DIR`). Expected values are written by hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths

# isort: split
# (its own block: the sibling helper module, then the module this ticket creates)
import jravan_workbook as wb

from horsetrack.countries.japan.jravan import sales

CP = "cp932"
SOURCE = "jravan"
UTC = timezone.utc
TOKYO = ZoneInfo("Asia/Tokyo")
SALES_TYPES = [
    ("horse_id", pa.string()),
    ("sale_code", pa.string()),
    ("sale_name", pa.string()),
    ("sale_start", pa.date32()),
    ("sale_end", pa.date32()),
    ("age_at_sale", pa.int64()),
    ("price_yen", pa.int64()),
    ("available_utc", pa.timestamp("us", tz="UTC")),
]

# ------------------------------------------------------------------------------------------------
# A made-up HS layout: the workbook's item names, invented widths and order (the end date before
# the start date, the price before the age, a reserve and the parents in between)


@dataclass(frozen=True)
class Field:
    name: str
    width: int
    key: bool = False


HS_LAYOUT: tuple[Field, ...] = (
    Field("レコード種別ID", 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("血統登録番号", 10, key=True),
    Field("予備", 3),
    Field("主催者・市場コード", 6, key=True),
    Field("父馬繁殖登録番号", 10),
    Field("母馬繁殖登録番号", 10),
    Field("生年", 4),
    Field("主催者名称", 30),
    Field("市場の名称", 50),
    Field("市場の開催期間(終了日)", 8),
    Field("市場の開催期間(開始日)", 8, key=True),
    Field("取引価格", 12),
    Field("取引時の競走馬の年齢", 1),
    Field("レコード区切", 2),
)
HS_ALIASES = {
    "kubun": "データ区分", "created": "データ作成年月日", "horse_id": "血統登録番号",
    "code": "主催者・市場コード", "sire": "父馬繁殖登録番号", "dam": "母馬繁殖登録番号",
    "born": "生年", "organiser": "主催者名称", "market": "市場の名称",
    "end": "市場の開催期間(終了日)", "start": "市場の開催期間(開始日)", "price": "取引価格",
    "age": "取引時の競走馬の年齢",
}  # fmt: skip
HS_DEFAULTS: dict[str, Any] = {
    "kubun": "1", "created": "20250602", "horse_id": "2018100001", "code": "000101",
    "sire": "1110000003", "dam": "1120000002", "born": "2018", "organiser": "架空主催者ア",
    "market": "架空セレクトセール", "end": "20190708", "start": "20190708",
    "price": "000030000000", "age": "0",
}  # fmt: skip


def hs_section(number: int) -> wb.Section:
    rows: list[wb.Row] = []
    pos = 1
    for no, f in enumerate(HS_LAYOUT, start=1):
        if no == 1:
            rows.append(wb.item(1, f.name, 1, f.width, initial="HS", desc=wb.id_desc("HS")))
        else:
            rows.append(
                wb.item(
                    no, f.name, pos, f.width, key="○" if f.key else "", desc=f"{f.name}（架空）"
                )
            )
        pos += f.width
    return wb.Section(number, "架空競走馬市場取引価格", pos - 1, tuple(rows))


def write_workbook(path: Path) -> Path:
    other = wb.simple_section(1, "XQ", "架空その他", [("架空値", 4), ("取引価格", 6)])
    return wb.write_workbook(path, [other, hs_section(2)], [])


def _field(value: Any, width: int) -> bytes:
    out = b" " * width if value is None else str(value).encode(CP).ljust(width)
    assert len(out) == width, (value, width)
    return out


def hs(**over: Any) -> bytes:
    """One HS record (CRLF included): HS_DEFAULTS, then `over` by alias."""
    values = {HS_ALIASES[k]: v for k, v in {**HS_DEFAULTS, **over}.items()}
    out = b""
    for f in HS_LAYOUT:
        if f.name == "レコード種別ID":
            out += b"HS"
        elif f.name == "レコード区切":
            out += b"\r\n"
        elif f.name == "予備":
            out += b" " * f.width
        else:
            out += _field(values[f.name], f.width)
    assert len(out) == sum(f.width for f in HS_LAYOUT)
    return out


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tmp data dir with the made-up workbook in place."""
    d = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    write_workbook(d / "specs" / "jravan" / wb.WORKBOOK_NAME)
    return d


def write_hs(data: Path, recs: Sequence[bytes]) -> Path:
    """`recs` as the default export's `stored/HOSN/HS/all.jvd`."""
    return wb.write_jvd(data / "raw" / SOURCE / "stored" / "HOSN" / "HS" / "all.jvd", list(recs))


def sales_path(data: Path) -> Path:
    return data / "processed" / SOURCE / "sales.parquet"


def next_midnight_tokyo(end: date) -> datetime:
    """00:00 Asia/Tokyo of the day after `end`, in UTC (from zoneinfo, not the code under test)."""
    day = end + timedelta(days=1)
    return datetime(day.year, day.month, day.day, tzinfo=TOKYO).astimezone(UTC)


def read_rows(data: Path) -> list[dict[str, Any]]:
    rows = pq.read_table(sales_path(data)).to_pylist()
    for row in rows:
        value = row.get("available_utc")
        if isinstance(value, datetime) and value.tzinfo is not None:
            row["available_utc"] = value.astimezone(UTC)
    return rows


def sale_key(row: dict[str, Any]) -> tuple:
    return (row["horse_id"], row["sale_start"], row["sale_code"])


# ------------------------------------------------------------------------------------------------
# Every HS record is a row

# (HS overrides, (organiser, market) as trimmed, the expected row without sale_name)
CASES = [
    (
        dict(horse_id="2018100001", code="000101", organiser="架空主催者ア",
             market="架空セレクトセール", start="20190708", end="20190708", age="0",
             price="000030000000"),
        ("架空主催者ア", "架空セレクトセール"),
        dict(horse_id="2018100001", sale_code="000101", sale_start=date(2019, 7, 8),
             sale_end=date(2019, 7, 8), age_at_sale=0, price_yen=30_000_000),
    ),
    (  # the same horse sold again: a second row, not a replacement
        dict(horse_id="2018100001", code="000202", organiser="架空主催者イ　",
             market="  架空トレーニングセール　", start="20200518", end="20200519", age="2",
             price="000012000000", created="20250603"),
        ("架空主催者イ", "架空トレーニングセール"),
        dict(horse_id="2018100001", sale_code="000202", sale_start=date(2020, 5, 18),
             sale_end=date(2020, 5, 19), age_at_sale=2, price_yen=12_000_000),
    ),
    (
        dict(horse_id="2019100777", code="000303", organiser="架空協会", market="架空秋季市場",
             start="20201005", end="20201008", age="1", price="000001234567"),
        ("架空協会", "架空秋季市場"),
        dict(horse_id="2019100777", sale_code="000303", sale_start=date(2020, 10, 5),
             sale_end=date(2020, 10, 8), age_at_sale=1, price_yen=1_234_567),
    ),
    (  # the same horse at the same market a year later: the start date tells the sales apart
        dict(horse_id="2019100777", code="000303", organiser="架空協会", market="架空秋季市場",
             start="20211004", end="20211004", age="2", price="000000500000"),
        ("架空協会", "架空秋季市場"),
        dict(horse_id="2019100777", sale_code="000303", sale_start=date(2021, 10, 4),
             sale_end=date(2021, 10, 4), age_at_sale=2, price_yen=500_000),
    ),
    (  # a year-end sale: the next day is in the next year
        dict(horse_id="2017100042", code="000909", organiser="架空牧場組合",
             market="架空年末セール", start="20181230", end="20181231", age="1",
             price="004900000000"),
        ("架空牧場組合", "架空年末セール"),
        dict(horse_id="2017100042", sale_code="000909", sale_start=date(2018, 12, 30),
             sale_end=date(2018, 12, 31), age_at_sale=1, price_yen=4_900_000_000),
    ),
]  # fmt: skip


def test_every_hs_record_is_a_row_with_price_date_market_and_age(data: Path) -> None:
    assert [(f.name, f.type) for f in sales.SALES_SCHEMA] == SALES_TYPES
    order = [2, 0, 4, 1, 3]  # neither the case order nor sorted
    write_hs(data, [hs(**CASES[i][0]) for i in order])
    sales.build_sales()

    written = pq.read_schema(sales_path(data)).remove_metadata()
    assert [(f.name, f.type) for f in written] == SALES_TYPES
    rows = read_rows(data)
    assert len(rows) == len(CASES)  # every record a row, none merged or dropped
    got = {sale_key(r): r for r in rows}
    assert len(got) == len(CASES)
    for _, (organiser, market), expected in CASES:
        row = got[sale_key(expected)]
        assert {k: v for k, v in row.items() if k not in ("sale_name", "available_utc")} == {
            k: v for k, v in expected.items()
        }, expected
        # 00:00 JST of the day after the sale's last day, as UTC (15:00Z on the last day)
        assert row["available_utc"] == next_midnight_tokyo(expected["sale_end"]), expected
        assert row["available_utc"].tzinfo is not None
        # the market's name carries the organiser's and the market's, trimmed, in that order
        name = row["sale_name"]
        assert organiser in name and market in name, (name, organiser, market)
        assert name.index(organiser) < name.index(market), name
        assert name == name.strip(" 　"), name
    # a horse sold more than once keeps every sale
    horses = [r["horse_id"] for r in rows]
    assert horses.count("2018100001") == 2 and horses.count("2019100777") == 2
    # the availability follows the end date, not the start: the two-day and four-day sales
    two_day = got[("2018100001", date(2020, 5, 18), "000202")]
    assert two_day["available_utc"] == datetime(2020, 5, 19, 15, 0, tzinfo=UTC)
    year_end = got[("2017100042", date(2018, 12, 30), "000909")]
    assert year_end["available_utc"] == datetime(2018, 12, 31, 15, 0, tzinfo=UTC)


# ------------------------------------------------------------------------------------------------
# The price unit: the layout gives 取引価格 in yen, so the printed number is the yen amount

PRICES = [  # (printed 取引価格, yen)
    ("000030000000", 30_000_000),
    ("000012000000", 12_000_000),
    ("000001234567", 1_234_567),  # not a multiple of 1,000 or 10,000: no unit was assumed
    ("000000098765", 98_765),
    ("004900000000", 4_900_000_000),  # past int32
    ("000000000001", 1),
]


def test_price_is_in_yen(data: Path) -> None:
    recs = [
        hs(horse_id=f"20181{k:05d}", code=f"{k:06d}", price=printed, start="20190708")
        for k, (printed, _) in enumerate(PRICES, start=1)
    ]
    write_hs(data, recs)
    sales.build_sales()
    assert pa.types.is_int64(pq.read_schema(sales_path(data)).field("price_yen").type)
    got = {r["horse_id"]: r["price_yen"] for r in read_rows(data)}
    assert got == {f"20181{k:05d}": yen for k, (_, yen) in enumerate(PRICES, start=1)}
    for value in got.values():
        assert isinstance(value, int) and not isinstance(value, bool)


# ------------------------------------------------------------------------------------------------
# Byte stability


def test_same_inputs_same_bytes(data: Path) -> None:
    recs = [hs(**over) for over, _, _ in CASES]
    write_hs(data, recs)
    sales.build_sales()
    first = sales_path(data).read_bytes()
    assert len(read_rows(data)) == len(CASES)

    # the same inputs rewritten (new mtimes), built over the existing file
    write_hs(data, recs)
    sales.build_sales()
    assert sales_path(data).read_bytes() == first

    # the command, with the defaults
    result = CliRunner().invoke(app, ["japan", "jravan", "sales"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert sales_path(data).read_bytes() == first

    # the same records in another file order (a re-export, a delta appended) write the same bytes
    write_hs(data, list(reversed(recs)))
    sales.build_sales()
    assert sales_path(data).read_bytes() == first
    assert sorted(p.name for p in sales_path(data).parent.iterdir()) == ["sales.parquet"]

    # and a different record changes them: the bytes follow the content
    write_hs(data, [*recs[:-1], hs(**{**CASES[-1][0], "price": "004900000001"})])
    sales.build_sales()
    assert sales_path(data).read_bytes() != first
