"""Ticket #914: the frame block `sale`, the latest HOSN sale of each runner before its race.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds a `runners` block `sale`, `rule == block_rule('sales')`
  ('pending' until the owner's rules task gives `sales` a rule; availability.yaml is unchanged),
  first year at or before 2003, holding exactly the spine's rows.
- Its source is `processed/jravan/sales.parquet` in `jravan.sales.SALES_SCHEMA` (every sale a row).
  A sale counts for a runner when its `available_utc` is at or before 00:00 Asia/Tokyo of the
  race date. Per runner, of the counting sales of its horse, the latest (by `available_utc`):
  `sale_price_yen` (int64, its `price_yen`), `sale_date` (date32, its `sale_end`, the day the sale
  closed), `sale_name`, `sale_code`, `sale_age` (its `age_at_sale`), and `sale_avail_utc`
  (timestamp[us, UTC], its `available_utc`); `sale_count_before`, the number of counting sales
  (0 for none); `has_sale` (int8), 1 when there is one, else 0 with every other sale_ column null.
- The dictionary (`Block.columns()`): exactly the file's columns in order with the dtype written,
  keys first; `has_sale` of kind `has`, `sale_avail_utc` of kind `avail`, the others `feature`;
  each names its `jravan/sales.<column>` source. `sale_price_yen`'s note says the price is
  nominal yen as sold and that normalising it across years or markets is a modeling-time
  derivation (the frame holds no normalised price).

All data is synthetic, written under tmp_path (HORSETRACK_DATA_DIR points there). Expected values
are worked out from the sale list with zoneinfo, never by the code under test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import FRAME_START, block_file, frame_dir

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.jravan.sales import SALES_SCHEMA

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
BLOCK, FLAG = "sale", "has_sale"
UTC = timezone.utc
TOKYO = ZoneInfo("Asia/Tokyo")
SALE_COLUMNS = (
    "sale_price_yen",
    "sale_date",
    "sale_name",
    "sale_code",
    "sale_age",
    "sale_count_before",
    "sale_avail_utc",
    FLAG,
)

# Horses: HA the ticket's horse (sold as a foal, then at a two-day sale ending on a race day); HB
# sold three times, its rows out of order in the file, the last after it had raced; HC never sold;
# HD sold only after its races; HX sold, never running.
HA, HB, HC, HD, HX = "2018100001", "2017100042", "2018100999", "2018100555", "2016100123"


@dataclass(frozen=True)
class Sale:
    horse_id: str
    code: str
    name: str
    start: date
    end: date
    age: int
    price: int

    @property
    def available(self) -> datetime:
        """00:00 Asia/Tokyo of the day after the sale's last day, in UTC."""
        day = self.end + timedelta(days=1)
        return datetime(day.year, day.month, day.day, tzinfo=TOKYO).astimezone(UTC)


SALES = (
    Sale(HB, "000202", "SALE-B-2YO", date(2019, 5, 20), date(2019, 5, 21), 2, 8_800_000),
    Sale(HA, "000202", "SALE-B-2YO", date(2020, 5, 18), date(2020, 5, 19), 2, 12_000_000),
    Sale(HX, "000101", "SALE-A-FOAL", date(2016, 7, 11), date(2016, 7, 11), 0, 99_000_000),
    Sale(HB, "000404", "SALE-D-HIT", date(2020, 11, 2), date(2020, 11, 3), 3, 2_500_000),
    Sale(HA, "000101", "SALE-A-FOAL", date(2019, 7, 8), date(2019, 7, 8), 0, 30_000_000),
    Sale(HD, "000404", "SALE-D-HIT", date(2021, 6, 1), date(2021, 6, 1), 3, 700_000),
    Sale(HB, "000303", "SALE-C-YRL", date(2018, 7, 9), date(2018, 7, 10), 1, 5_000_000),
)

RACES = (
    Race("jra:2019-07-08:FKS:01", "10:05"),  # HA's foal sale ends today: not yet known
    Race("jra:2019-07-09:FKS:02", "10:35"),  # known from 00:00 JST today, exactly
    Race("jra:2020-05-19:TOK:05", "12:15"),  # HA's second sale ends today: not yet known
    Race("jra:2020-05-20:TOK:06", "12:45"),  # known from 00:00 JST today, exactly
    Race("jra:2021-01-05:NAK:03", "11:00"),
)
RUNNERS = (
    Runner("jra:2019-07-08:FKS:01", HA, 1),
    Runner("jra:2019-07-08:FKS:01", HB, 2),
    Runner("jra:2019-07-09:FKS:02", HA, 1),
    Runner("jra:2020-05-19:TOK:05", HD, 1),
    Runner("jra:2020-05-19:TOK:05", HA, 2),
    Runner("jra:2020-05-19:TOK:05", HB, 3),
    Runner("jra:2020-05-19:TOK:05", HC, 4),
    Runner("jra:2020-05-20:TOK:06", HA, 1),
    Runner("jra:2021-01-05:NAK:03", HB, 1),
    Runner("jra:2021-01-05:NAK:03", HA, 2),
    Runner("jra:2021-01-05:NAK:03", HC, 3),
    Runner("jra:2021-01-05:NAK:03", HD, 4),
)
YEARS = (2019, 2020, 2021)


def sale_row(s: Sale) -> dict:
    return {
        "horse_id": s.horse_id,
        "sale_code": s.code,
        "sale_name": s.name,
        "sale_start": s.start,
        "sale_end": s.end,
        "age_at_sale": s.age,
        "price_yen": s.price,
        "available_utc": s.available,
    }


def expected(horse_id: str, race_day: date) -> dict:
    """The sale_ columns of a runner, from the sale list: the latest sale known by 00:00 JST."""
    cutoff = datetime(race_day.year, race_day.month, race_day.day, tzinfo=TOKYO).astimezone(UTC)
    known = sorted(
        (s for s in SALES if s.horse_id == horse_id and s.available <= cutoff),
        key=lambda s: s.available,
    )
    if not known:
        return dict.fromkeys(SALE_COLUMNS) | {"sale_count_before": 0, FLAG: 0}
    last = known[-1]
    return {
        "sale_price_yen": last.price,
        "sale_date": last.end,
        "sale_name": last.name,
        "sale_code": last.code,
        "sale_age": last.age,
        "sale_count_before": len(known),
        "sale_avail_utc": last.available,
        FLAG: 1,
    }


# ---- fixtures and helpers ------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    folder = fs.write_store(root, RACES, RUNNERS)
    table = pa.Table.from_pylist([sale_row(s) for s in SALES], schema=SALES_SCHEMA)
    pq.write_table(table, folder / "sales.parquet")
    return root


def block_of(name: str = BLOCK):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(year: int) -> list[dict]:
    """Build the sale block for `year` and read its file back as rows (times in UTC)."""
    build_year(year, blocks=[BLOCK])
    return fs.plain_rows(pq.read_table(frame_dir() / block_file(block_of(), year)))


def spine_keys(year: int) -> list[tuple]:
    return [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(RACES, RUNNERS, year)]


def by_runner(rows: list[dict]) -> dict[tuple, dict]:
    return {(r["race_id"], r["horse_id"]): {c: r[c] for c in SALE_COLUMNS} for r in rows}


# ---------------------------------------------------------------------------------------------
# DoD: each runner gets the latest sale before its race, and the count
# ---------------------------------------------------------------------------------------------


def test_the_latest_sale_before_the_race_and_the_count(data: Path) -> None:
    block = block_of()
    assert block.panel == "runners" and block.first_year <= FRAME_START.year
    assert block.rule == block_rule("sales")
    got: dict[tuple, dict] = {}
    for year in YEARS:
        rows = built(year)
        # exactly the spine's rows, in its order
        assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys(year)
        assert set(rows[0]) == {*KEYS, *SALE_COLUMNS}
        got |= by_runner(rows)
    assert len(got) == len(RUNNERS)
    for race_id, horse_id in got:
        assert got[(race_id, horse_id)] == expected(horse_id, fs.day_of(race_id)), (
            race_id,
            horse_id,
        )

    # the ticket's case, by hand: 30,000,000 yen at age 0 ending 2019-07-08, 12,000,000 yen at
    # age 2 ending 2020-05-19
    on_the_day = got[("jra:2020-05-19:TOK:05", HA)]
    assert (on_the_day["sale_price_yen"], on_the_day["sale_age"]) == (30_000_000, 0)
    assert on_the_day["sale_date"] == date(2019, 7, 8) and on_the_day["sale_count_before"] == 1
    later = got[("jra:2021-01-05:NAK:03", HA)]
    assert (later["sale_price_yen"], later["sale_age"]) == (12_000_000, 2)
    assert later["sale_date"] == date(2020, 5, 19) and later["sale_count_before"] == 2
    assert later["sale_code"] == "000202" and later["sale_name"] == "SALE-B-2YO"
    assert later["sale_avail_utc"] == datetime(2020, 5, 19, 15, 0, tzinfo=UTC)
    # the boundaries: known at 00:00 JST of the day after the sale's last day, not before
    assert got[("jra:2019-07-08:FKS:01", HA)]["sale_count_before"] == 0
    assert got[("jra:2019-07-09:FKS:02", HA)]["sale_price_yen"] == 30_000_000
    assert got[("jra:2020-05-20:TOK:06", HA)]["sale_price_yen"] == 12_000_000
    assert got[("jra:2020-05-20:TOK:06", HA)]["sale_count_before"] == 2
    # the latest by time, not by row order in the file: HB's three sales
    assert [got[(r, HB)]["sale_price_yen"] for r in (
        "jra:2019-07-08:FKS:01", "jra:2020-05-19:TOK:05", "jra:2021-01-05:NAK:03"
    )] == [8_800_000, 8_800_000, 2_500_000]  # fmt: skip
    assert [got[(r, HB)]["sale_count_before"] for r in (
        "jra:2019-07-08:FKS:01", "jra:2020-05-19:TOK:05", "jra:2021-01-05:NAK:03"
    )] == [2, 2, 3]  # fmt: skip
    # a horse sold but not running is no row
    assert HX not in {h for _, h in got}


# ---------------------------------------------------------------------------------------------
# The flag
# ---------------------------------------------------------------------------------------------


def test_a_horse_never_sold_has_has_zero(data: Path) -> None:
    rows = {y: by_runner(built(y)) for y in YEARS}
    unsold = [
        rows[2020][("jra:2020-05-19:TOK:05", HC)],  # never sold
        rows[2021][("jra:2021-01-05:NAK:03", HC)],
        rows[2020][("jra:2020-05-19:TOK:05", HD)],  # sold only after its races
        rows[2021][("jra:2021-01-05:NAK:03", HD)],
        rows[2019][("jra:2019-07-08:FKS:01", HA)],  # its sale is not over by 00:00 JST
    ]
    for run in unsold:
        assert run[FLAG] in (0, False) and not run[FLAG], run
        assert run["sale_count_before"] == 0, run
        nulls = [c for c in SALE_COLUMNS if c not in (FLAG, "sale_count_before")]
        assert all(run[c] is None for c in nulls), run  # null, not '' or 0
    every = [run for year in YEARS for run in rows[year].values()]
    assert {run[FLAG] for run in every} == {0, 1}
    for run in every:
        assert (run[FLAG] == 1) == (run["sale_count_before"] > 0), run
        assert (run[FLAG] == 1) == (run["sale_avail_utc"] is not None), run
        assert (run[FLAG] == 1) == (run["sale_price_yen"] is not None), run


# ---------------------------------------------------------------------------------------------
# The dictionary
# ---------------------------------------------------------------------------------------------


def test_the_price_note_says_normalisation_is_a_derivation(data: Path) -> None:
    columns = {c.name: c for c in block_of().columns()}
    note = columns["sale_price_yen"].note.lower()
    assert "nominal" in note, note
    assert "normalis" in note, note
    assert "modeling-time derivation" in note, note
    # the frame holds the price as sold, nothing normalised beside it
    assert not [n for n in columns if "norm" in n or "real" in n or "adj" in n], list(columns)
    rows = built(2021)
    assert rows and {r["sale_price_yen"] for r in rows if r[FLAG]} <= {s.price for s in SALES}


def arrow_name(kind: pa.DataType) -> str:
    """A file's Arrow type in the dictionary's spelling (string, int64, date32, ...)."""
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    view = getattr(pa.types, "is_string_view", lambda _: False)
    if view(kind):
        return "string"
    if pa.types.is_floating(kind):
        return f"float{kind.bit_width}"
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_date32(kind):
        return "date32"
    if pa.types.is_timestamp(kind):
        return f"timestamp[{kind.unit}, {kind.tz}]" if kind.tz else f"timestamp[{kind.unit}]"
    return str(kind)


def declared_name(dtype: str) -> str:
    """A declared dtype in the same spelling (aliases folded; a timestamp's tz kept verbatim)."""
    text = dtype.strip()
    if text.lower().startswith("timestamp[") and text.endswith("]") and "," in text:
        # the tz is case-sensitive in arrow ('utc' != 'UTC'), so only the unit is folded
        unit, tz = text[len("timestamp[") : -1].split(",", 1)
        return f"timestamp[{unit.strip().lower()}, {tz.strip()}]"
    text = text.lower()
    for alias, name in (
        ("large_string", "string"),
        ("double", "float64"),
        ("boolean", "bool"),
        ("date32[day]", "date32"),
    ):
        text = text.replace(alias, name)
    return text


SOURCES = {
    "sale_price_yen": "sales.price_yen",
    "sale_date": "sales.sale_end",
    "sale_name": "sales.sale_name",
    "sale_code": "sales.sale_code",
    "sale_age": "sales.age_at_sale",
    "sale_avail_utc": "sales.available_utc",
}


def test_describe_covers_every_built_column(data: Path) -> None:
    rows = built(2020)
    block = block_of()
    declared = block.columns()
    schema = pq.read_schema(frame_dir() / block_file(block, 2020))
    # the dictionary is exactly the file: same columns, same order, the dtype written
    assert [c.name for c in declared] == schema.names == list(rows[0])
    assert [c.name for c in declared][:2] == list(KEYS)
    assert set(schema.names) == {*KEYS, *SALE_COLUMNS}
    for column in declared:
        got = arrow_name(schema.field(column.name).type)
        assert declared_name(column.dtype) == got, (column.name, column.dtype, got)
        assert column.source.strip() and column.rule.strip(), column.name
        if column.name in KEYS:
            assert column.kind == "key", column.name
        elif column.name == FLAG:
            assert column.kind == "has"
        elif column.name == "sale_avail_utc":
            assert column.kind == "avail"
        else:
            assert column.kind == "feature" and column.name.startswith("sale_"), column.name
        if column.name not in KEYS:
            assert "jravan/sales" in column.source, (column.name, column.source)
    # the outline's types: yen past int32, the sale's day, the instant it is known, the flag
    assert pa.types.is_int64(schema.field("sale_price_yen").type)
    assert pa.types.is_date32(schema.field("sale_date").type)
    assert pa.types.is_string(schema.field("sale_name").type)
    assert pa.types.is_string(schema.field("sale_code").type)
    assert pa.types.is_integer(schema.field("sale_age").type)
    assert pa.types.is_integer(schema.field("sale_count_before").type)
    assert schema.field("sale_avail_utc").type == pa.timestamp("us", tz="UTC")
    assert pa.types.is_int8(schema.field(FLAG).type)
    by_name = {c.name: c for c in declared}
    for name, source in SOURCES.items():
        assert source in by_name[name].source, (name, by_name[name].source)
