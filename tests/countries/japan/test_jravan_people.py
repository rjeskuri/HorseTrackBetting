"""The UM static items, the HY name meanings and the BN and BR masters as the jravan-only tables
`horse_extras`, `owners` and `breeders` (ticket #913).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jravan.people`:

- `build_people(*, raw=None, out=None) -> records.BuildReport`: `raw` is the export root
  (default `paths.raw_dir('jravan')`), read at `<raw>/stored/DIFN/UM/all.jvd`,
  `<raw>/stored/HOYU/HY/all.jvd`, `<raw>/stored/DIFN/BN/all.jvd` and
  `<raw>/stored/DIFN/BR/all.jvd` with the layouts `spec.record_spec('UM'|'HY'|'BN'|'BR')`; one
  version per key (`records.latest_versions` on the layout's key item: 血統登録番号, 馬主コード,
  生産者コード; a key whose latest record is a deletion, データ区分 0, has no row; UM データ区分
  9, a deregistration, is an ordinary version). Writes, in `out` (default
  `paths.processed_dir('jravan')`), through `records.write_parquet`, the same inputs (in any
  record order) giving the same bytes, and never touching the other tables there:
  - `horse_extras.parquet`, one row per UM horse, sorted by `horse_id`: `horse_id`
    (血統登録番号), `horse_mark_code` (馬記号コード), `breed_code` (品種コード),
    `registered_date` (競走馬登録年月日, date32, null when blank or all zeros), `breeder_code`
    (生産者コード), `breeder_name`
    (生産者名(法人格無), right after `breeder_code`), `origin` (産地名) and `name_meaning` (HY's
    馬名の意味由来 of the same 血統登録番号, null without a kept HY record; an HY record whose horse
    has no UM row adds no row). No UM current item is kept, in a column or a value: 馬主コード,
    馬主名, 競走馬抹消区分, 競走馬抹消年月日, 東西所属コード, 調教師コード, 調教師名略称, the prize
    totals and the placing counts.
  - `owners.parquet` (BN), sorted by `owner_code`: `owner_code` (馬主コード) first, then
    `owner_name_full` (馬主名(法人格有)) and `owner_name` (馬主名(法人格無)) right after it, and
    `silks` (服色標示).
  - `breeders.parquet` (BR), sorted by `breeder_code`: `breeder_code` (生産者コード) first, then
    `breeder_name_full` (生産者名(法人格有)) and `breeder_name` (生産者名(法人格無)) right after it,
    and `prefecture` (生産者住所自治省名).
  Every text value is `records.text` (cp932, trimmed at both ends of half- and full-width spaces,
  blank null), so codes keep their leading zeros. 本年･累計成績情報 (the year and career totals) is
  not kept. Further columns are the coder's, none of them a current item.
- `horsetrack japan jravan people`: `build_people()` with the defaults.

The layouts are `people_synth`'s: JV-Data's item names, invented widths and values (D21); the
expected values are written out by hand.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths

# isort: split
# (its own block: the sibling helper modules, then the module this ticket creates)
import jravan_workbook as wb
import people_synth as ps

from horsetrack.countries.japan.jravan import people

H_A, H_B, H_C, H_DEL = "2021105001", "2018101234", "2009100777", "2019100404"
H_HY_ONLY = "2030100001"
EXTRA_COLUMNS = (
    "horse_id", "horse_mark_code", "breed_code", "registered_date", "breeder_code",
    "breeder_name", "origin", "name_meaning",
)  # fmt: skip
OWNER_COLUMNS = ("owner_code", "owner_name_full", "owner_name", "silks")
BREEDER_COLUMNS = ("breeder_code", "breeder_name_full", "breeder_name", "prefecture")
# words no horse_extras column name may carry: the UM current items
CURRENT_WORDS = (
    "owner", "trainer", "retire", "dereg", "east", "west", "affiliation", "prize", "earn",
    "added", "placing", "style", "race_count", "races",
)  # fmt: skip


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tmp data dir with the made-up workbook in place."""
    d = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    ps.write_workbook(d / "specs" / "jravan" / wb.WORKBOOK_NAME)
    return d


def processed(data: Path) -> Path:
    return data / "processed" / "jravan"


def rows_by(path: Path, key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(path).to_pylist():
        assert row[key] not in out, f"{row[key]} twice in {path.name}"
        out[row[key]] = row
    return out


def cells(path: Path) -> list[Any]:
    return [v for row in pq.read_table(path).to_pylist() for v in row.values()]


# Every UM record carries current items with values found nowhere else (SENT..., 98765...)
CURRENT = dict(
    owner="SENT01", owner_name="SENT-UM-OWNER", trainer="SENT2", trainer_name="SENT-TRN",
    invited="SENT-INV", flat_prize=987654321, jump_prize=987654322, flat_added=987654323,
    jump_added=987654324, flat_earned=987654325, jump_earned=987654326,
)  # fmt: skip


def um_records() -> list[bytes]:
    return [
        # two versions, the newer first in the file: the newer one is kept
        ps.um(horse_id=H_A, created="20250602", kubun="4", mark="03", breed="1",
              registered="20230401", breeder="00000101", breeder_name="架空牧場",
              origin="架空町", retired="0", east_west="1", **CURRENT),
        ps.um(horse_id=H_A, created="20240101", kubun="1", mark="00", breed="2",
              registered="20230402", breeder="00000102", breeder_name="旧架空牧場",
              origin="旧架空町", **CURRENT),
        # deregistered (データ区分 9, 抹消 set): a version like any other, its deregistration not
        # kept; the breeder name is trimmed of its full-width spaces
        ps.um(horse_id=H_B, created="20240506", kubun="9", mark="06", breed="2",
              registered="20200715", breeder="00012345", breeder_name="　カクウファーム　",
              origin="架空村", retired="1", deregistered="20240505", east_west="2", **CURRENT),
        # unset items: an all-zeros date and a blank breeder are null
        ps.um(horse_id=H_C, created="20180301", kubun="1", mark="21", breed="1",
              registered="00000000", breeder=None, breeder_name=None, origin="ｶｸｳ牧場",
              **CURRENT),
        # a deletion: no row
        ps.um(horse_id=H_DEL, created="20200101", kubun="1", breeder="00000101", **CURRENT),
        ps.um(horse_id=H_DEL, created="20200202", kubun="0", breeder="00000101", **CURRENT),
    ]  # fmt: skip


def hy_records() -> list[bytes]:
    return [
        ps.hy(horse_id=H_A, created="20240101", meaning="古い由来"),
        ps.hy(horse_id=H_A, created="20250602", kubun="2", meaning="架空の由来ア"),
        ps.hy(horse_id=H_C, created="20180301", meaning="千の由来"),
        ps.hy(horse_id=H_DEL, created="20200101", meaning="消えた馬の由来"),
        ps.hy(horse_id=H_HY_ONLY, created="20250101", meaning="マスタに無い馬"),
    ]


# BN and BR records: the totals carry 98765... values found nowhere else
TOTALS = (("2025", 9876543210, 9876543211), ("0000", 9876543212, 9876543213))


def bn_records() -> list[bytes]:
    return [
        ps.bn(code="000123", created="20250602", kubun="2", name_full="株式会社架空馬主",
              name="架空馬主", silks="白，赤襷", totals=TOTALS),
        ps.bn(code="000123", created="20200101", kubun="1", name_full="旧株式会社架空",
              name="旧架空", silks="黒", totals=TOTALS),
        ps.bn(code="004567", created="20250602", name_full="有限会社架空ファーム",
              name="　架空ファーム", silks="青，白星散", totals=TOTALS),
        ps.bn(code="000999", created="20190101", name_full="消える馬主", name="消える",
              totals=TOTALS),
        ps.bn(code="000999", created="20190202", kubun="0", name_full="消える馬主",
              name="消える", totals=TOTALS),
        ps.bn(code="001000", created="20250602", name_full=None, name="架空個人", silks="黄",
              totals=TOTALS),
    ]  # fmt: skip


def br_records() -> list[bytes]:
    return [
        ps.br(code="00012345", created="20250602", name_full="架空ファーム株式会社",
              name="カクウファーム", prefecture="架空道", totals=TOTALS),
        ps.br(code="00000101", created="20250602", kubun="2", name_full="有限会社架空牧場",
              name="架空牧場", prefecture="架空県", totals=TOTALS),
        ps.br(code="00000101", created="20100101", kubun="1", name_full="旧有限会社",
              name="旧牧場", prefecture="旧県", totals=TOTALS),
        ps.br(code="00099999", created="20100101", name_full="消える牧場", name="消える",
              totals=TOTALS),
        ps.br(code="00099999", created="20110101", kubun="0", name_full="消える牧場",
              name="消える", totals=TOTALS),
        ps.br(code="00000007", created="20250602", name_full="架空生産者", name="架空生",
              prefecture=None, totals=TOTALS),
    ]  # fmt: skip


def write_all(data: Path, *, reverse: bool = False) -> None:
    def order(recs: list[bytes]) -> list[bytes]:
        return list(reversed(recs)) if reverse else recs

    ps.write_um(data, order(um_records()))
    ps.write_hy(data, order(hy_records()))
    ps.write_bn(data, order(bn_records()))
    ps.write_br(data, order(br_records()))


def no_leak(path: Path, sentinels: tuple[str, ...]) -> None:
    for value in cells(path):
        text = str(value)
        assert not any(s in text for s in sentinels), (path.name, value)


# ------------------------------------------------------------------------------------------------
# Answer 4: the UM static items are kept, the current ones are not


def test_um_static_items_are_kept_and_current_items_are_not(data: Path) -> None:
    write_all(data)

    people.build_people()

    path = processed(data) / "horse_extras.parquet"
    schema = pq.read_schema(path)
    names = schema.names
    assert set(EXTRA_COLUMNS) <= set(names), sorted(set(EXTRA_COLUMNS) - set(names))
    assert names[0] == "horse_id", names
    assert names.index("breeder_name") == names.index("breeder_code") + 1, names
    assert schema.field("registered_date").type == pa.date32()
    for column in EXTRA_COLUMNS:
        if column != "registered_date":
            assert schema.field(column).type == pa.string(), (column, schema.field(column).type)
    # no column carries a current item, by name
    leaked = [n for n in names if any(word in n for word in CURRENT_WORDS)]
    assert not leaked, leaked

    rows = rows_by(path, "horse_id")
    # By hand: one row per kept UM horse (the deletion and the HY-only horse have none), sorted
    assert list(rows) == [H_C, H_B, H_A]
    picked = {h: tuple(row[c] for c in EXTRA_COLUMNS[1:]) for h, row in rows.items()}
    assert picked == {
        H_A: ("03", "1", date(2023, 4, 1), "00000101", "架空牧場", "架空町", "架空の由来ア"),
        H_B: ("06", "2", date(2020, 7, 15), "00012345", "カクウファーム", "架空村", None),
        H_C: ("21", "1", None, None, None, "ｶｸｳ牧場", "千の由来"),
    }

    # no value of a current item reached a cell: the SENT owner, trainer and invitation, the
    # 98765... prize totals, the deregistration date
    no_leak(path, ("SENT", "98765"))
    assert date(2024, 5, 5) not in cells(path)


# ------------------------------------------------------------------------------------------------
# Correction 2: the owner and breeder masters carry their codes and names


def test_bn_and_br_rows_carry_codes_and_names(data: Path) -> None:
    write_all(data)

    people.build_people()

    for table, columns, code in (
        ("owners", OWNER_COLUMNS, "owner_code"),
        ("breeders", BREEDER_COLUMNS, "breeder_code"),
    ):
        path = processed(data) / f"{table}.parquet"
        schema = pq.read_schema(path)
        names = schema.names
        assert set(columns) <= set(names), (table, sorted(set(columns) - set(names)))
        assert names[0] == code, (table, names)
        # both names right after the code
        assert set(names[1:3]) == set(columns[1:3]), (table, names)
        for column in columns:
            assert schema.field(column).type == pa.string(), (table, column)
        # the year and career totals are not kept
        no_leak(path, ("98765",))

    owners = rows_by(processed(data) / "owners.parquet", "owner_code")
    # By hand: the latest version of each owner, leading zeros kept, blanks null; the deletion
    # has no row
    assert list(owners) == ["000123", "001000", "004567"]
    assert {k: tuple(r[c] for c in OWNER_COLUMNS[1:]) for k, r in owners.items()} == {
        "000123": ("株式会社架空馬主", "架空馬主", "白，赤襷"),
        "001000": (None, "架空個人", "黄"),
        "004567": ("有限会社架空ファーム", "架空ファーム", "青，白星散"),
    }

    breeders = rows_by(processed(data) / "breeders.parquet", "breeder_code")
    assert list(breeders) == ["00000007", "00000101", "00012345"]
    assert {k: tuple(r[c] for c in BREEDER_COLUMNS[1:]) for k, r in breeders.items()} == {
        "00000007": ("架空生産者", "架空生", None),
        "00000101": ("有限会社架空牧場", "架空牧場", "架空県"),
        "00012345": ("架空ファーム株式会社", "カクウファーム", "架空道"),
    }

    # the breeder code of a horse finds its breeder: horse_extras and breeders share the code
    extras = rows_by(processed(data) / "horse_extras.parquet", "horse_id")
    assert breeders[extras[H_A]["breeder_code"]]["breeder_name"] == extras[H_A]["breeder_name"]
    assert extras[H_B]["breeder_code"] in breeders


# ------------------------------------------------------------------------------------------------
# Byte-stable


def test_same_inputs_same_bytes(data: Path, tmp_path: Path) -> None:
    write_all(data)
    folder = processed(data)
    folder.mkdir(parents=True)
    sentinels = {name: folder / f"{name}.parquet" for name in ("horses", "jockeys", "trainers")}
    for path in sentinels.values():
        path.write_bytes(b"not touched")

    result = CliRunner().invoke(app, ["japan", "jravan", "people"])
    assert result.exit_code == 0, (result.output, result.exception)
    tables = ("horse_extras", "owners", "breeders")
    first = {t: (folder / f"{t}.parquet").read_bytes() for t in tables}
    for path in sentinels.values():
        assert path.read_bytes() == b"not touched", path

    again = (tmp_path / "again").resolve()
    people.build_people(out=again)
    for t in tables:
        assert (again / f"{t}.parquet").read_bytes() == first[t], t

    write_all(data, reverse=True)  # the same records, in the other order in every file
    reordered = (tmp_path / "reordered").resolve()
    people.build_people(out=reordered)
    for t in tables:
        assert (reordered / f"{t}.parquet").read_bytes() == first[t], t

    for t, key, count in (("horse_extras", "horse_id", 3), ("owners", "owner_code", 3),
                          ("breeders", "breeder_code", 3)):  # fmt: skip
        keys = pq.read_table(folder / f"{t}.parquet")[key].to_pylist()
        assert keys == sorted(keys) and len(set(keys)) == len(keys) == count, (t, keys)
