"""Ticket #911: the RA items the jravan races builder skips, as the jravan-only `race_extras`.

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jravan.race_extras`
and its committed mapping `jravan/race_extras.yaml`:

- The mapping is a YAML mapping (optionally under one `items:` key) from a JV-Data RA item, named
  as `records.decode` keys it (the item name; `group/sub` for a group's sub-item; `name#k` for a
  name's k-th occurrence), to an entry holding at least `column` (a distinct lower-case ASCII
  name, `[a-z][a-z0-9_]*`) and `kind`: `card`, `going` (the weather and going codes) or `result`.
- `extras_from_records(cols) -> DataFrame`: one row per RA record of `cols` (as `records.decode`
  returns them: JRA venues, one version per race), with `race_id` (`keys.race_id`) and
  `race_date` first, then one column per mapping entry, plus `weather`, the translated weather.
  A `records.decode` key of `cols` that is neither read by `races.py` (`races.ITEMS`), nor in the
  mapping, nor the record type ID (the layout's first item) is a ValueError naming it: every RA
  item is a column of races or of race_extras.
- Values are decoded raw: a code is its text as printed (trimmed; blank is null), a numeric item
  an integer, a repeated item one list column of its occurrences in layout order (a blank
  occurrence null).
- `weather`: 天候コード `1` FINE, `2` CLOUDY, `3` RAIN, `4` LIGHT RAIN, `5` SNOW, `6` LIGHT SNOW
  (#402's vocabulary); a blank or all-zero code is unset (`weather` and the raw column null); a
  code outside the table keeps its raw value with `weather` null.
- `build_race_extras(*, years=None, raw=None, out=None) -> records.BuildReport` (name
  `race_extras`): reads `<raw>/stored/RACE/RA/<YYYY>.jvd` with the layout of
  `spec.record_spec('RA')`, keeps the races `build_races` keeps (latest version, JRA venues) and
  writes `<out>/race_extras.parquet` sorted by race_id, one row group per race day
  (`records.write_days`), the same bytes for the same inputs. It never writes `races.parquet`.
- `horsetrack japan jravan race-extras`: `build_race_extras()` with the defaults.

The RA layout here (`jravan_ra_synth`) is invented: the item names races.py and the ticket use,
plus every item the mapping lists, at made-up positions and widths. Expected values are written
out by hand.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.countries.japan.jravan import races, records, spec

# isort: split
# (its own block: the sibling helper modules, then the module this ticket creates)
import jravan_ra_synth as ras
import jravan_workbook as wb

from horsetrack.countries.japan.jravan import race_extras

SOURCE = "jravan"
KINDS = {"card", "going", "result"}
WEATHERS = {
    "1": "FINE",
    "2": "CLOUDY",
    "3": "RAIN",
    "4": "LIGHT RAIN",
    "5": "SNOW",
    "6": "LIGHT SNOW",
}
WEATHER_ITEM = "天候コード"
# the ticket's items, by kind (races.py reads some of them; race_extras carries them raw too)
REQUIRED = {
    "天候コード": "going",
    "芝馬場状態コード": "going",
    "ダート馬場状態コード": "going",
    "トラックコード": "card",
    "グレードコード": "card",
    "競走種別コード": "card",
    "競走記号コード": "card",
    "本賞金": "card",
    "付加賞金": "card",
    "登録頭数": "card",
    "入線頭数": "result",
    "レコード更新区分": "result",
}
FURLONGS = re.compile(r"^[前後][34３４]ハロン")  # 前3F, 前4F, 後3F, 後4F
CORNERS = "コーナー通過順位"
UNKNOWN = "架空追加項目"  # an item no mapping lists


@pytest.fixture(scope="module")
def mapping() -> dict[str, dict[str, Any]]:
    return ras.load_mapping()


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


def workbook(data: Path, fields) -> Path:
    return ras.write_ra_workbook(data / "specs" / "jravan" / wb.WORKBOOK_NAME, fields)


def raw_dir(data: Path) -> Path:
    return data / "raw" / SOURCE


def out_path(data: Path, name: str = "race_extras") -> Path:
    return data / "processed" / SOURCE / f"{name}.parquet"


def col(mapping: dict[str, dict[str, Any]], item: str) -> str:
    assert item in mapping, f"race_extras.yaml does not map {item}"
    return mapping[item]["column"]


def plain(value: Any) -> Any:
    """A frame value as plain Python: None for any null."""
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def by_id(table: pa.Table) -> dict[str, dict[str, Any]]:
    rows = table.to_pylist()
    out = {r["race_id"]: r for r in rows}
    assert len(out) == len(rows), "a race_id twice"
    return out


# ------------------------------------------------------------------------------------------------
# DoD: every RA item is a column of races or of race_extras


TOK01 = "jra:2012-06-02:TOK:01"
TOK11 = "jra:2012-06-02:TOK:11"
NAK05 = "jra:2012-06-03:NAK:05"


def build_records(fields) -> list[bytes]:
    r = ras.ra_record
    return [
        r(fields, **{"レース番号": "11", "登録頭数": 18, "入線頭数": 17,
                     "付加賞金": (5000, 2000, 1250), "競走種別コード": "14",
                     "競走記号コード": "A01", "トラックコード": "24", "グレードコード": None,
                     "天候コード": "3", "芝馬場状態コード": "3", "ダート馬場状態コード": "4"}),
        r(fields, **{"データ作成年月日": "20120530", "登録頭数": 9, "天候コード": "4"}),  # older
        r(fields, **{"開催月日": "0603", "競馬場コード": "06", "開催日目[N日目]": "02",
                     "レース番号": "05", "登録頭数": 12, "入線頭数": 11, "付加賞金": (),
                     "競走種別コード": "11", "競走記号コード": "001", "トラックコード": "17",
                     "グレードコード": "B", "天候コード": "5", "芝馬場状態コード": "4",
                     "ダート馬場状態コード": "3", "本賞金": (7700, 3100)}),
        r(fields, **{"登録頭数": 16, "入線頭数": 15}),  # TOK:01, the latest version
    ]  # fmt: skip


# race_id -> item -> the value written, worked out by hand from the records above
EXPECTED = {
    TOK01: {
        "登録頭数": 16, "入線頭数": 15, "付加賞金": [1200, 480, 300, None, None],
        "本賞金": [18000, 7200, 4500, 2700, 1800, None, None], "競走種別コード": "13",
        "競走記号コード": "103", "トラックコード": "11", "グレードコード": "C",
        "天候コード": "1", "芝馬場状態コード": "1", "ダート馬場状態コード": "2",
    },
    TOK11: {
        "登録頭数": 18, "入線頭数": 17, "付加賞金": [5000, 2000, 1250, None, None],
        "本賞金": [18000, 7200, 4500, 2700, 1800, None, None], "競走種別コード": "14",
        "競走記号コード": "A01", "トラックコード": "24", "グレードコード": None,
        "天候コード": "3", "芝馬場状態コード": "3", "ダート馬場状態コード": "4",
    },
    NAK05: {
        "登録頭数": 12, "入線頭数": 11, "付加賞金": [None] * 5,
        "本賞金": [7700, 3100, None, None, None, None, None], "競走種別コード": "11",
        "競走記号コード": "001", "トラックコード": "17", "グレードコード": "B",
        "天候コード": "5", "芝馬場状態コード": "4", "ダート馬場状態コード": "3",
    },
}  # fmt: skip
EXPECTED_WEATHER = {TOK01: "FINE", TOK11: "RAIN", NAK05: "SNOW"}
INTEGERS = ("登録頭数", "入線頭数")
INTEGER_LISTS = ("付加賞金", "本賞金")
CODES = ("競走種別コード", "競走記号コード", "トラックコード", "グレードコード", WEATHER_ITEM)


def test_every_ra_item_races_does_not_map_is_a_column(
    data: Path, mapping: dict[str, dict[str, Any]]
) -> None:
    assert set(races.ITEMS) <= ras.CORE_NAMES  # the layout holds every item races.py reads
    fields = ras.ra_fields(mapping)
    workbook(data, fields)
    layout = spec.record_spec("RA")
    ras.write_year(raw_dir(data), 2012, build_records(fields))
    races.build_races()
    report = race_extras.build_race_extras()
    assert isinstance(report, records.BuildReport) and report.name == "race_extras"

    table = pq.read_table(out_path(data))
    names = table.schema.names
    assert names[:2] == ["race_id", "race_date"], names
    assert len(names) == len(set(names)), names
    # every item of the layout but the record type ID: read by races.py or a race_extras column
    items = list(records.leaf_axes(layout))
    assert items[0] == ras.RECORD_ID
    missing = [
        k for k in items[1:]
        if k not in races.ITEMS and (k not in mapping or mapping[k]["column"] not in names)
    ]  # fmt: skip
    assert not missing, f"RA items that are a column of neither races nor race_extras: {missing}"
    # the ticket's items are race_extras columns, races.py's own included (raw)
    for item in REQUIRED:
        assert col(mapping, item) in names, item
    # the columns are exactly the keys, the mapping's columns and the translated weather
    assert set(names) == {
        "race_id",
        "race_date",
        "weather",
        *(e["column"] for e in mapping.values()),
    }

    # one row per race of races.parquet (the latest version), sorted by race_id
    race_ids = pq.read_table(out_path(data, "races"))["race_id"].to_pylist()
    assert race_ids == [TOK01, TOK11, NAK05]
    assert table["race_id"].to_pylist() == race_ids
    rows = by_id(table)
    for race_id, expected in EXPECTED.items():
        row = rows[race_id]
        assert row["race_date"].isoformat() == race_id.split(":")[1], race_id
        got = {item: row[col(mapping, item)] for item in expected}
        assert got == expected, race_id
        assert row["weather"] == EXPECTED_WEATHER[race_id], race_id

    # typed where the layout is numeric, text for a code
    for item in INTEGERS:
        assert pa.types.is_integer(table.schema.field(col(mapping, item)).type), item
    for item in INTEGER_LISTS:
        kind = table.schema.field(col(mapping, item)).type
        assert pa.types.is_list(kind) and pa.types.is_integer(kind.value_type), (item, kind)
    for item in CODES:
        assert pa.types.is_string(table.schema.field(col(mapping, item)).type), item

    # an RA item that neither races.py reads nor the mapping lists is refused, by name
    longer = ras.ra_fields(mapping, extra=[ras.Field(UNKNOWN, 3)])
    workbook(data, longer)
    ras.write_year(raw_dir(data), 2012, build_records(longer))
    with pytest.raises(ValueError, match=UNKNOWN):
        race_extras.build_race_extras(out=data / "refused")
    cols = records.decode(build_records(longer)[0], spec.record_spec("RA"))
    with pytest.raises(ValueError, match=UNKNOWN):
        race_extras.extras_from_records(cols)


# ------------------------------------------------------------------------------------------------
# DoD: the weather code is mapped (#402)


WEATHER_CASES = [  # (天候コード as printed, track, データ区分) -> (weather, raw)
    (("1", "11", "7"), ("FINE", "1")),
    (("2", "24", "7"), ("CLOUDY", "2")),
    (("3", "17", "7"), ("RAIN", "3")),
    (("4", "23", "7"), ("LIGHT RAIN", "4")),
    (("5", "11", "7"), ("SNOW", "5")),
    (("6", "54", "7"), ("LIGHT SNOW", "6")),
    (("6", "11", "9"), ("LIGHT SNOW", "6")),  # an abandoned race keeps its weather
    (("2", "18", "1"), ("CLOUDY", "2")),
    (("0", "11", "7"), (None, None)),  # all zero: unset
    ((None, "24", "7"), (None, None)),  # blank: unset
    (("8", "11", "7"), (None, "8")),  # outside the table: raw kept
]


def test_the_weather_code_is_mapped(tmp_path: Path, mapping: dict[str, dict[str, Any]]) -> None:
    fields = ras.ra_fields(mapping)
    layout = spec.record_spec("RA", ras.write_ra_workbook(tmp_path / wb.WORKBOOK_NAME, fields))
    recs = [
        ras.ra_record(fields, **{"レース番号": f"{i + 1:02d}", "天候コード": w,
                                 "トラックコード": t, "データ区分": k})
        for i, ((w, t, k), _) in enumerate(WEATHER_CASES)
    ]  # fmt: skip
    frame = race_extras.extras_from_records(records.decode(b"".join(recs), layout))
    assert list(frame.columns[:2]) == ["race_id", "race_date"]
    assert len(frame) == len(WEATHER_CASES)
    raw = col(mapping, WEATHER_ITEM)
    assert mapping[WEATHER_ITEM]["kind"] == "going"
    got = {r["race_id"]: (plain(r["weather"]), plain(r[raw])) for r in frame.to_dict("records")}
    assert len(got) == len(WEATHER_CASES)
    for i, (given, expected) in enumerate(WEATHER_CASES):
        assert got[f"jra:2012-06-02:TOK:{i + 1:02d}"] == expected, given
    assert set(WEATHERS.values()) <= {w for w, _ in got.values()}


# ------------------------------------------------------------------------------------------------
# DoD: result items are y_ labels (the mapping's kinds)


def test_result_items_are_kind_result(mapping: dict[str, dict[str, Any]]) -> None:
    columns = [e.get("column") for e in mapping.values()]
    assert len(columns) == len(set(columns)), "a column named twice"
    for item, entry in mapping.items():
        assert entry.get("kind") in KINDS, (item, entry)
        assert re.fullmatch(r"[a-z][a-z0-9_]*", str(entry.get("column"))), (item, entry)
        assert entry["column"] not in ("race_id", "race_date", "weather"), item
    for item, kind in REQUIRED.items():
        assert item in mapping and mapping[item]["kind"] == kind, (item, mapping.get(item))
    # the going block holds the weather and the two going codes, nothing else
    assert {i for i, e in mapping.items() if e["kind"] == "going"} == {
        i for i, k in REQUIRED.items() if k == "going"
    }
    # the furlong splits, the corner orders and the record flag are results
    furlongs = [i for i in mapping if FURLONGS.match(i)]
    assert len(furlongs) >= 4, f"the front and back 3F and 4F splits: {furlongs}"
    corners = [i for i in mapping if i.startswith(CORNERS)]
    assert corners, f"no {CORNERS} item in the mapping"
    assert "障害マイルタイム" in mapping, "the jump race's mile time is not mapped"
    for item in [*furlongs, *corners, "レコード更新区分", "入線頭数", "障害マイルタイム"]:
        assert mapping[item]["kind"] == "result", (item, mapping[item])
    # the race conditions by age are card items
    by_age = [i for i in mapping if i.startswith("競走条件コード") and "最若年" not in i]
    assert len(by_age) >= 2, by_age
    assert all(mapping[i]["kind"] == "card" for i in by_age), by_age


# ------------------------------------------------------------------------------------------------
# Byte-stable, one row group per race day


def test_same_inputs_same_bytes(data: Path, mapping: dict[str, dict[str, Any]]) -> None:
    fields = ras.ra_fields(mapping)
    workbook(data, fields)
    r = ras.ra_record
    ras.write_year(
        raw_dir(data),
        2011,
        [
            r(fields, **{"開催年": "2011", "開催月日": "1105", "レース番号": "03",
                         "天候コード": "2"}),
            r(fields, **{"開催年": "2011", "開催月日": "1105", "レース番号": "01"}),
            r(fields, **{"開催年": "2011", "開催月日": "1023", "競馬場コード": "08",
                         "登録頭数": 10}),
        ],
    )  # fmt: skip
    ras.write_year(raw_dir(data), 2012, build_records(fields))
    races.build_races()
    races_bytes = out_path(data, "races").read_bytes()

    race_extras.build_race_extras()
    first = out_path(data).read_bytes()
    assert out_path(data, "races").read_bytes() == races_bytes  # the races table is untouched
    race_extras.build_race_extras(out=data / "again")
    assert (data / "again" / "race_extras.parquet").read_bytes() == first
    assert not (data / "again" / "races.parquet").exists()

    file = pq.ParquetFile(out_path(data))
    ids = file.read(columns=["race_id"])["race_id"].to_pylist()
    assert ids == sorted(ids) == pq.read_table(out_path(data, "races"))["race_id"].to_pylist()
    days = []
    for g in range(file.metadata.num_row_groups):
        day = set(file.read_row_group(g, columns=["race_date"])["race_date"].to_pylist())
        assert len(day) == 1, (g, day)
        days += day
    assert days == sorted(set(days)) and len(days) == 4  # 2011-10-23, 11-05, 2012-06-02, 06-03

    result = CliRunner().invoke(app, ["japan", "jravan", "race-extras"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert out_path(data).read_bytes() == first
    assert "架空記念" not in result.output  # counts only


# ------------------------------------------------------------------------------------------------
# The real workbook (local: $HORSETRACK_DATA_DIR with the export and the workbook)


@pytest.mark.local
def test_the_real_ra_layout_is_every_item_mapped(
    tmp_path: Path, mapping: dict[str, dict[str, Any]]
) -> None:
    export, book = wb.real_export_or_skip()
    items = list(records.leaf_axes(spec.record_spec("RA", book)))
    missing = [k for k in items[1:] if k not in races.ITEMS and k not in mapping]
    assert not missing, f"RA items neither races.py nor race_extras.yaml maps: {missing}"
    stale = [k for k in mapping if k not in items]
    assert not stale, f"race_extras.yaml items the RA layout lacks: {stale}"
    year = 2025
    if not (export / "stored" / "RACE" / "RA" / f"{year}.jvd").is_file():
        pytest.skip(f"no RA file for {year}")
    race_extras.build_race_extras(years=[year], out=tmp_path)
    built = pq.read_table(tmp_path / "race_extras.parquet")
    assert built["race_id"].to_pylist() == sorted(built["race_id"].to_pylist())
    assert built.num_rows > 0
