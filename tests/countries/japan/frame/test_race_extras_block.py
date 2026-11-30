"""Ticket #911: the race_extras blocks of the Japan master frame.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds `race_extra`, `race_extra_going` and `y_race_extra`, all
  `panel == "runners"` with "jravan" among their sources, each holding exactly the spine's rows in
  its order, the race's `processed/jravan/race_extras.parquet` row on each of its runners, read
  through `spec.read_year` (the file is an input of each block's build record).
- `race_extra`: the keys, the mapping's `card` columns under their race_extras names,
  `race_extra_avail_utc` and `has_race_extra`. `race_extra_going`: the keys, the `going` columns
  and `weather`, `race_extra_going_avail_utc` and `has_race_extra_going`. Both take
  `rule=block_rule('race_extras')`: 'avail' since #916 gave the table the owner's rule (epic
  #892, 2026-11-30). `race_extra_avail_utc` is 00:00 JST of the race date (the card's rule) and
  `race_extra_going_avail_utc` the later of that and the race's post_utc - 60 min (the weather and
  going codes' gate), both null where the runner's race has no race_extras row.
- `y_race_extra` (`rule == "label"`): the keys, `y_<column>` (kind `label`) for each `result`
  column, and `y_has_race_extra`. No result column is in a feature block, under any name.
- `has_` / `y_has_` is 1 on a runner whose race has a race_extras row, else 0 with null values.
- Each `Column` declares a dtype of the file's type family, `source` `jravan/race_extras.<column>`
  for a value column, and a rule.

The race_extras file is built by `race_extras.build_race_extras` from a synthetic workbook and RA
records (`jravan_ra_synth`); the spine's races and runners are frame_synth's. All synthetic,
under tmp_path.
"""

from __future__ import annotations

import importlib
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the frame package, and the module this ticket creates)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import BUILD_DIR, build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import block_file, frame_dir
from horsetrack.countries.japan.jravan import race_extras

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

JAPAN_TESTS = Path(__file__).resolve().parents[1]  # jravan_ra_synth and jravan_workbook


def _helper(name: str):
    sys.path.insert(0, str(JAPAN_TESTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(JAPAN_TESTS))


ras = _helper("jravan_ra_synth")
wb = _helper("jravan_workbook")

KEYS = ("race_id", "horse_id")
YEAR = 2012
CARD, GOING, LABEL = "race_extra", "race_extra_going", "y_race_extra"
BLOCKS = (CARD, GOING, LABEL)
TABLE = "processed/jravan/race_extras.parquet"

TOK01 = "jra:2012-06-02:TOK:01"
TOK11 = "jra:2012-06-02:TOK:11"
NAK05 = "jra:2012-06-03:NAK:05"
HSN03 = "jra:2012-06-02:HSN:03"  # in the spine, no RA record: has_ 0
KYO02 = "jra:2012-06-02:KYO:02"  # an RA record, no runners: not in the frame

RACES = (
    Race(TOK01, "10:00", "turf"),
    Race(TOK11, "15:40", "dirt"),
    Race(NAK05, "12:30", "turf"),
    Race(HSN03, "11:00", "turf"),
)
RUNNERS = (
    Runner(TOK01, "2009100001", 1),
    Runner(TOK01, "2009100002", 2),
    Runner(TOK11, "2009100011", 2),
    Runner(TOK11, "2009100012", 1),
    Runner(NAK05, "2009100021", 1),
    Runner(HSN03, "2009100031", 1),
    Runner(HSN03, "2009100032", 2),
)
# race -> RA values (by item), each race's different
RA_VALUES = {
    TOK01: {"レース番号": "01", "天候コード": "1", "芝馬場状態コード": "1",
            "ダート馬場状態コード": "2", "登録頭数": 16, "入線頭数": 15, "トラックコード": "11",
            "競走種別コード": "13"},
    TOK11: {"レース番号": "11", "天候コード": "3", "芝馬場状態コード": "3",
            "ダート馬場状態コード": "4", "登録頭数": 18, "入線頭数": 17, "トラックコード": "24",
            "競走種別コード": "14"},
    NAK05: {"開催月日": "0603", "競馬場コード": "06", "開催日目[N日目]": "02",
            "レース番号": "05", "天候コード": "5", "芝馬場状態コード": "4",
            "ダート馬場状態コード": "3", "登録頭数": 12, "入線頭数": 11, "トラックコード": "17",
            "競走種別コード": "11"},
    KYO02: {"競馬場コード": "08", "レース番号": "02", "天候コード": "2", "登録頭数": 10,
            "入線頭数": 9},
}  # fmt: skip
# worked out by hand from RA_VALUES
WEATHER = {TOK01: "FINE", TOK11: "RAIN", NAK05: "SNOW", HSN03: None}
REGISTERED = {TOK01: 16, TOK11: 18, NAK05: 12, HSN03: None}
ARRIVED = {TOK01: 15, TOK11: 17, NAK05: 11, HSN03: None}
HAS = {TOK01: 1, TOK11: 1, NAK05: 1, HSN03: 0}


@pytest.fixture(scope="module")
def mapping() -> dict[str, dict[str, Any]]:
    return ras.load_mapping()


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapping) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fields = ras.ra_fields(mapping)
    ras.write_ra_workbook(root / "specs" / "jravan" / wb.WORKBOOK_NAME, fields)
    recs = [ras.ra_record(fields, **values) for values in RA_VALUES.values()]
    ras.write_year(root / "raw" / "jravan", YEAR, recs)
    race_extras.build_race_extras()
    fs.write_store(root, RACES, RUNNERS)
    return root


def columns_of(mapping: dict[str, dict[str, Any]], kind: str) -> list[str]:
    return [e["column"] for e in mapping.values() if e["kind"] == kind]


def value_columns(mapping) -> dict[str, dict[str, str]]:
    """block -> {frame column: race_extras column}."""
    return {
        CARD: {c: c for c in columns_of(mapping, "card")},
        GOING: {**{c: c for c in columns_of(mapping, "going")}, "weather": "weather"},
        LABEL: {f"y_{c}": c for c in columns_of(mapping, "result")},
    }


def flags(block: str) -> set[str]:
    return {"y_has_race_extra"} if block == LABEL else {f"{block}_avail_utc", f"has_{block}"}


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built() -> dict[str, pa.Table]:
    report = build_year(YEAR, blocks=list(BLOCKS))
    tables = {}
    for name in BLOCKS:
        tables[name] = pq.read_table(frame_dir() / block_file(block_of(name), YEAR))
        assert report.rows[name] == tables[name].num_rows, name
    return tables


def known_at(block: str, spine_row: dict, has: int) -> datetime | None:
    """When the runner's race_extras values of `block` are known (#916): 00:00 JST of the race
    date, the going block's no earlier than post_utc - 60 min; null without a row."""
    if not has:
        return None
    midnight = datetime.combine(spine_row["race_date"], time(0), ZoneInfo("Asia/Tokyo"))
    when = midnight.astimezone(timezone.utc)
    if block == GOING:
        when = max(when, spine_row["post_utc"] - timedelta(minutes=60))
    return when


def extras_by_race(root: Path) -> dict[str, dict[str, Any]]:
    return {r["race_id"]: r for r in pq.read_table(root / TABLE).to_pylist()}


def family(kind: pa.DataType) -> object:
    """A type's family: the reader-independent part of an arrow type."""
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_integer(kind):
        return "int"
    if pa.types.is_floating(kind):
        return "float"
    view = getattr(pa.types, "is_string_view", lambda _: False)
    if pa.types.is_string(kind) or pa.types.is_large_string(kind) or view(kind):
        return "string"
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return ("list", family(kind.value_type))
    if pa.types.is_timestamp(kind):
        return ("timestamp", kind.tz)
    if pa.types.is_date(kind):
        return "date"
    return str(kind)


def declared_family_matches(dtype: str, kind: pa.DataType) -> bool:
    """A declared dtype (free text: 'int64', 'timestamp[us, UTC]', 'list<int64>') names the family
    of the file's type."""
    text = dtype.lower().replace(" ", "")
    fam = family(kind)
    if fam == "int":
        return text.startswith(("int", "uint"))
    if fam == "float":
        return text.startswith(("double", "float"))
    if fam == "bool":
        return text.startswith("bool")
    if fam == "string":
        return text.startswith(("string", "str", "large_string", "utf8"))
    if fam == "date":
        return text.startswith("date")
    if isinstance(fam, tuple) and fam[0] == "list":
        return text.startswith(("list", "large_list"))
    if isinstance(fam, tuple) and fam[0] == "timestamp":
        return text.startswith("timestamp") and "utc" in text
    return False


# ---------------------------------------------------------------------------------------------
# DoD: card items are features, result items y_ labels (the owner's answer 8)
# ---------------------------------------------------------------------------------------------


def test_card_items_are_features_and_results_are_y_labels(data: Path, mapping) -> None:
    assert block_rule("race_extras") == "avail"  # #916: the owner's rule is in availability.yaml
    for name in BLOCKS:
        block = block_of(name)
        assert block.panel == "runners" and "jravan" in block.sources, name
    assert block_of(CARD).rule == block_of(GOING).rule == "avail"
    assert block_of(LABEL).rule == "label"

    tables = built()
    values = value_columns(mapping)
    results = set(columns_of(mapping, "result"))
    spine = fs.expected_spine(RACES, RUNNERS, YEAR)
    spine_keys = [(r["race_id"], r["horse_id"]) for r in spine]
    by_key = {(r["race_id"], r["horse_id"]): r for r in spine}
    extras = extras_by_race(data)
    assert KYO02 in extras and HSN03 not in extras
    for name, table in tables.items():
        names = table.schema.names
        assert names[:2] == list(KEYS), (name, names)
        assert set(names[2:]) == set(values[name]) | flags(name), (name, names)
        if name != LABEL:  # no result in a feature block, under any name
            assert not results & set(names), (name, sorted(results & set(names)))
            assert not [n for n in names if n.startswith("y_")], name
        rows = fs.plain_rows(table)
        assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys, name
        has = "y_has_race_extra" if name == LABEL else f"has_{name}"
        for row in rows:
            race = row["race_id"]
            assert row[has] == HAS[race], (name, race)
            for column, source in values[name].items():
                want = extras[race][source] if race in extras else None
                assert row[column] == want, (name, race, column, row[column], want)
            if name != LABEL:
                got = row[f"{name}_avail_utc"]
                assert got == known_at(name, by_key[(race, row["horse_id"])], HAS[race]), (
                    name, race, got
                )  # fmt: skip

    # by hand (zoneinfo): the card from 00:00 JST of the race date, the going codes from post - 60
    # min of their race; HSN03 has no race_extras row, so no time. TOK01 (10:00 JST on 06-02, the
    # card from 06-01 15:00 UTC) posts 01:00 UTC, TOK11 (15:40) 06:40 UTC, NAK05 (12:30 on 06-03,
    # the card from 06-02 15:00 UTC) 03:30 UTC.
    by_race = {
        name: {r["race_id"]: r[f"{name}_avail_utc"] for r in fs.plain_rows(tables[name])}
        for name in (CARD, GOING)
    }
    utc = timezone.utc
    assert by_race[CARD] == {
        TOK01: datetime(2012, 6, 1, 15, tzinfo=utc),
        TOK11: datetime(2012, 6, 1, 15, tzinfo=utc),
        NAK05: datetime(2012, 6, 2, 15, tzinfo=utc),
        HSN03: None,
    }
    assert by_race[GOING] == {
        TOK01: datetime(2012, 6, 2, 0, 0, tzinfo=utc),
        TOK11: datetime(2012, 6, 2, 5, 40, tzinfo=utc),
        NAK05: datetime(2012, 6, 3, 2, 30, tzinfo=utc),
        HSN03: None,
    }

    # the values themselves, worked out by hand
    registered = ras_column(mapping, "登録頭数")
    arrived = ras_column(mapping, "入線頭数")
    assert registered in values[CARD] and f"y_{arrived}" in values[LABEL]
    for row in fs.plain_rows(tables[CARD]):
        assert row[registered] == REGISTERED[row["race_id"]], row["race_id"]
    for row in fs.plain_rows(tables[GOING]):
        assert row["weather"] == WEATHER[row["race_id"]], row["race_id"]
    for row in fs.plain_rows(tables[LABEL]):
        assert row[f"y_{arrived}"] == ARRIVED[row["race_id"]], row["race_id"]

    # read through spec.read_year: the table is an input of each block's build record
    for name in BLOCKS:
        record = fs.read_json(frame_dir() / BUILD_DIR / f"{name}-{YEAR}.json")
        assert TABLE in record["inputs"], (name, sorted(record["inputs"]))


def ras_column(mapping, item: str) -> str:
    assert item in mapping, f"race_extras.yaml does not map {item}"
    return mapping[item]["column"]


# ---------------------------------------------------------------------------------------------
# The dictionary: every built column is declared, with its kind, dtype, source and rule
# ---------------------------------------------------------------------------------------------


def test_describe_covers_every_built_column(data: Path, mapping) -> None:
    tables = built()
    values = value_columns(mapping)
    source_schema = pq.read_schema(data / TABLE)
    seen: dict[str, str] = {}
    for name, table in tables.items():
        declared = block_of(name).columns()
        # the dictionary is exactly the file: same columns, same order
        assert [c.name for c in declared] == table.schema.names, name
        for column in declared:
            kind = table.schema.field(column.name).type
            assert declared_family_matches(column.dtype, kind), (name, column.name, column.dtype)
            assert column.rule.strip() and column.source.strip(), (name, column.name)
            if column.name in KEYS:
                assert column.kind == "key", column.name
                continue
            assert column.name not in seen, f"{column.name} in {seen[column.name]} and {name}"
            seen[column.name] = name
            if column.name in flags(name):
                if column.name.endswith("_avail_utc"):
                    assert column.kind == "avail", column.name
                    assert pa.types.is_timestamp(kind) and kind.tz == "UTC", (column.name, kind)
                else:
                    assert column.kind == "has" and kind == pa.int8(), (column.name, kind)
                continue
            source = values[name][column.name]
            assert column.kind == ("label" if name == LABEL else "feature"), column.name
            assert column.source == f"jravan/race_extras.{source}", (column.name, column.source)
            # raw: the frame column is of the race_extras column's type family
            assert family(kind) == family(source_schema.field(source).type), column.name
