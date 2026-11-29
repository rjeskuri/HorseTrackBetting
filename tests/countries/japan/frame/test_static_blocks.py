"""Ticket #905: the horse static and pedigree blocks of the Japan master frame.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds two blocks, `horse_static` and `pedigree` (module
  `frame/blocks/static.py`), both `rule == "static"`, first year at or before 2003, each holding
  exactly the spine's rows (`build_year` already refuses a runners block that does not). Their files
  sit where `spec.block_file` puts them under `frame_dir()`.
- Sources, all `processed/jravan/<table>.parquet`, joined by key and read only for the horses of the
  spine: `produce` (horse_id), `horses` (horse_id), `horse_pedigree` (horse_id); the ancestors of a
  `horse_pedigree` row join `breeding_horses` and `lineages` on `breeding_id` = the row's `sire_id`,
  `dam_id` or `dam_sire_id` (a 繁殖登録番号; `breeding_horses.horse_id` is not the key).
- `horse_static` columns (beyond the keys), in this vocabulary:
  `horse_birth_date` (date32), `horse_sex`, `horse_colour`, `horse_import_type_code`,
  `horse_import_year` (int64), `horse_breeder_code`, `horse_origin` from `produce`, and
  `horse_import_type` from `horses.import_type`; `horse_colour`, `horse_origin` and
  `horse_import_type` come from `horses` only for a horse `produce` has no row for (a row, not a
  field: a null `produce.colour` stays null). `has_horse_static` (int8) is 1 for a horse either
  table supplied, else 0, the horse's other columns null. A static rule writes no `*_avail_utc`.
- `pedigree` columns: `ped_{sire,dam,dam_sire}_{id,name,name_norm}` from `horse_pedigree`;
  `ped_{sire,dam,dam_sire}_{birth_year,origin,colour,import_year,name_en}` from `breeding_horses`
  (null where the id is null or not a `breeding_id`); `ped_{sire,dam_sire}_{lineage_id,
  lineage_name}` from `lineages` (the dam's lineage is not joined). `has_pedigree` (int8) is 1 for a
  horse with a `horse_pedigree` row (its ancestors resolved or not), else 0 and every ped_ column
  null.
- Never joined (owner's answer 4, 2026-11-30, and the availability rules): `horses.name`,
  `horses.is_retired`, `horses.profile_scraped_utc`, `horse_pedigree.source_race_id`,
  `horse_pedigree.scraped_utc`: no column of either block carries them, in name, in its declared
  source or in a value.
- Each `Column` says its `source`, `<source>/<table>.<column>` (a column with two sources names
  both) and its `rule`; the block's `columns()` is exactly the file's columns, in order, with the
  dtype written.

All data is synthetic, written under tmp_path (HORSETRACK_DATA_DIR points there).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.spec import FRAME_START, block_file, frame_dir
from horsetrack.countries.japan.jravan.bloodlines import (
    BREEDING_HORSES_SCHEMA,
    LINEAGES_SCHEMA,
    PRODUCE_SCHEMA,
)

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
STATIC, PEDIGREE = "horse_static", "pedigree"

# Horses: H1 everything and a repeat run; H2 a produce row with nulls, an unresolved sire and no
# dam id; H3 a `horses` row only; H4 in no table; H5 shares sires with H1 (H5's dam sire is H1's
# sire); H6 runs before the frame starts; H7 runs only in 2004.
H1, H2, H3, H4 = "2000100101", "2000100102", "2000100103", "2000100104"
H5, H6, H7 = "2001400902", "2000100106", "2001500101"
RACES = (
    Race("jra:2003-10-03:NAK:01", "10:00"),
    Race("jra:2003-10-04:TOK:11", "15:40"),
    Race("jra:2003-12-28:NAK:09", "14:25"),
    Race("jra:2004-01-05:KYO:01", "10:01"),
)
RUNNERS = (
    Runner("jra:2003-10-03:NAK:01", H6, 1),
    Runner("jra:2003-10-04:TOK:11", H1, 1),
    Runner("jra:2003-10-04:TOK:11", H2, 2),
    Runner("jra:2003-10-04:TOK:11", H3, 3),
    Runner("jra:2003-10-04:TOK:11", H4, 4),
    Runner("jra:2003-12-28:NAK:09", H5, 2),
    Runner("jra:2003-12-28:NAK:09", H1, 1),
    Runner("jra:2004-01-05:KYO:01", H5, 1),
    Runner("jra:2004-01-05:KYO:01", H7, 2),
)

UTC = timezone.utc
SCRAPED = datetime(2026, 11, 25, 3, 4, 5, tzinfo=UTC)


def _produce(horse_id, birth, sex, colour, code, year, breeder, origin):
    return {
        "horse_id": horse_id, "birth_date": birth, "sex": sex, "colour": colour,
        "import_type_code": code, "import_year": year, "breeder_code": breeder,
        "origin": origin, "pedigree_breeding_ids": [],
    }  # fmt: skip


PRODUCE = [
    _produce(H1, date(2000, 3, 15), "H", "bay", "0", None, "BRD01", "Hidaka"),
    _produce(H2, None, "M", None, None, 2001, None, "Chiba"),
    _produce(H5, date(2000, 5, 1), "G", "chestnut", "1", 2000, "BRD05", "Abroad"),
    _produce(H6, date(2000, 1, 1), "H", "grey", "0", None, "BRD06", "Hidaka"),
    _produce(H7, date(2001, 2, 2), "H", "black", "0", None, "BRD07", "Hidaka"),
    _produce("ZZ-NOT-RUNNING", date(1999, 9, 9), "H", "bay", "0", None, "BRD99", "Hidaka"),
]


def _horse(horse_id, tag, sex=None, name=None):
    return {
        "jurisdiction": "jra", "horse_id": horse_id, "name": name or f"SENT-NAME-{tag}",
        "origin": f"HORSES-ORIGIN-{tag}", "colour": f"HORSES-COLOUR-{tag}", "sex": sex,
        "import_type": f"HORSES-MARK-{tag}", "sire": f"SENT-SIRE-{tag}", "dam": None,
        "dam_sire": None, "is_retired": True, "profile_scraped_utc": SCRAPED,
    }  # fmt: skip


HORSES = [_horse(H1, "H1", sex="M"), _horse(H2, "H2"), _horse(H3, "H3"), _horse(H7, "H7")]


def _pedigree(horse_id, sire, dam, dam_sire):
    """Each ancestor (id, name); the `_norm` form is the lower-cased name."""
    row = {"jurisdiction": "jra", "horse_id": horse_id}
    for who, (ident, name) in (("sire", sire), ("dam", dam), ("dam_sire", dam_sire)):
        row[f"{who}_name"] = name
        row[f"{who}_name_norm"] = None if name is None else name.lower()
        row[f"{who}_id"] = ident
    row["source_race_id"] = f"SENT-RACE-{horse_id}"
    row["scraped_utc"] = SCRAPED
    return row


PEDIGREE_ROWS = [
    _pedigree(H1, ("B-S1", "Sire One"), ("B-D1", "Dam One"), ("B-DS1", "Damsire One")),
    _pedigree(H2, ("B-GONE", "Sire Gone"), (None, "Dam Nameless"), ("B-DS1", "Damsire One")),
    _pedigree(H5, ("B-S2", "Sire Two"), ("B-D2", "Dam Two"), ("B-S1", "Sire One")),
    _pedigree(H7, ("B-S2", "Sire Two"), ("B-D2", "Dam Two"), ("B-DS1", "Damsire One")),
    _pedigree("ZZ-NOT-RUNNING", ("B-S2", "Sire Two"), ("B-D2", "Dam Two"), ("B-D1", "Dam One")),
]


def _breeding(bid, hid, en, birth, origin, colour, import_year):
    return {
        "breeding_id": bid, "horse_id": hid, "name": f"SENT-JP-{bid}", "name_en": en,
        "birth_year": birth, "sex": "H", "colour": colour, "import_type_code": "0",
        "import_year": import_year, "origin": origin, "sire_breeding_id": None,
        "dam_breeding_id": None,
    }  # fmt: skip


BREEDING = [
    _breeding("B-S1", "B-S2", "Sire One EN", 1990, "USA", "bay", 1994),
    _breeding("B-D1", None, "Dam One EN", 1992, "Hokkaido", "chestnut", None),
    _breeding("B-DS1", None, "Damsire One EN", 1985, "GB", "black", 1989),
    _breeding("B-S2", "B-S1", "Sire Two EN", 1993, "FR", "grey", 1997),
    _breeding("B-D2", None, "Dam Two EN", 1995, "Hokkaido", "bay", None),
    _breeding("B-ZZ", None, "Unused EN", 1970, "XX", "xx", 1970),
]
# the breeding_horses.horse_id of B-S1 is B-S2 and vice versa: only breeding_id joins.


def _lineage(bid, lid, name):
    return {"breeding_id": bid, "lineage_id": lid, "lineage_name": name, "lineage_description": "d"}


LINEAGES = [
    _lineage("B-S1", "L-100", "Lineage One"),
    _lineage("B-DS1", "L-200", "Lineage Two"),
    _lineage("B-S2", "L-300", "Lineage Three"),
    _lineage("B-D1", "L-999", "Lineage of a dam, never joined"),
]

# ---- the expected rows, worked out by hand -------------------------------------------------

STATIC_COLUMNS = (
    "horse_birth_date", "horse_sex", "horse_colour", "horse_import_type_code",
    "horse_import_year", "horse_breeder_code", "horse_origin", "horse_import_type",
    "has_horse_static",
)  # fmt: skip


def static_row(*values):
    return dict(zip(STATIC_COLUMNS, values, strict=True))


EXPECTED_STATIC = {
    H1: static_row(date(2000, 3, 15), "H", "bay", "0", None, "BRD01", "Hidaka", None, 1),
    H2: static_row(None, "M", None, None, 2001, None, "Chiba", None, 1),
    H3: static_row(
        None, None, "HORSES-COLOUR-H3", None, None, None, "HORSES-ORIGIN-H3", "HORSES-MARK-H3", 1
    ),
    H4: static_row(None, None, None, None, None, None, None, None, 0),
    H5: static_row(date(2000, 5, 1), "G", "chestnut", "1", 2000, "BRD05", "Abroad", None, 1),
    H7: static_row(date(2001, 2, 2), "H", "black", "0", None, "BRD07", "Hidaka", None, 1),
}

ANCESTORS = ("sire", "dam", "dam_sire")
DETAILS = ("birth_year", "origin", "colour", "import_year", "name_en")
PED_COLUMNS = (
    *(f"ped_{w}_{c}" for w in ANCESTORS for c in ("id", "name", "name_norm")),
    *(f"ped_{w}_{c}" for w in ANCESTORS for c in DETAILS),
    *(f"ped_{w}_{c}" for w in ("sire", "dam_sire") for c in ("lineage_id", "lineage_name")),
    "has_pedigree",
)
B_S1 = (1990, "USA", "bay", 1994, "Sire One EN", "L-100", "Lineage One")
B_D1 = (1992, "Hokkaido", "chestnut", None, "Dam One EN", None, None)
B_DS1 = (1985, "GB", "black", 1989, "Damsire One EN", "L-200", "Lineage Two")
B_S2 = (1993, "FR", "grey", 1997, "Sire Two EN", "L-300", "Lineage Three")
B_D2 = (1995, "Hokkaido", "bay", None, "Dam Two EN", None, None)
NO_DETAILS = (None,) * 7


def ped_row(sire, dam, dam_sire):
    """Each ancestor (id, name, details of its breeding_horses row and lineage), by hand."""
    row = dict.fromkeys(PED_COLUMNS)
    row["has_pedigree"] = 1
    for who, (ident, name, detail) in (("sire", sire), ("dam", dam), ("dam_sire", dam_sire)):
        row[f"ped_{who}_id"] = ident
        row[f"ped_{who}_name"] = name
        row[f"ped_{who}_name_norm"] = None if name is None else name.lower()
        for column, value in zip(DETAILS, detail[:5], strict=True):
            row[f"ped_{who}_{column}"] = value
        if who != "dam":
            row[f"ped_{who}_lineage_id"], row[f"ped_{who}_lineage_name"] = detail[5:]
    return row


EXPECTED_PED = {
    H1: ped_row(
        ("B-S1", "Sire One", B_S1), ("B-D1", "Dam One", B_D1), ("B-DS1", "Damsire One", B_DS1)
    ),
    H2: ped_row(
        ("B-GONE", "Sire Gone", NO_DETAILS),
        (None, "Dam Nameless", NO_DETAILS),
        ("B-DS1", "Damsire One", B_DS1),
    ),
    H5: ped_row(("B-S2", "Sire Two", B_S2), ("B-D2", "Dam Two", B_D2), ("B-S1", "Sire One", B_S1)),
    H7: ped_row(
        ("B-S2", "Sire Two", B_S2), ("B-D2", "Dam Two", B_D2), ("B-DS1", "Damsire One", B_DS1)
    ),
    H3: dict.fromkeys(PED_COLUMNS) | {"has_pedigree": 0},
    H4: dict.fromkeys(PED_COLUMNS) | {"has_pedigree": 0},
}
# ---- fixtures and helpers ------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.write_store(root, RACES, RUNNERS)
    folder = root / "processed" / "jravan"
    for name, rows, schema in (
        ("produce", PRODUCE, PRODUCE_SCHEMA),
        ("horses", HORSES, arrow_schema("horses")),
        ("horse_pedigree", PEDIGREE_ROWS, arrow_schema("horse_pedigree")),
        ("breeding_horses", BREEDING, BREEDING_HORSES_SCHEMA),
        ("lineages", LINEAGES, LINEAGES_SCHEMA),
    ):
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), folder / f"{name}.parquet")
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(year: int, *names: str) -> dict[str, list[dict]]:
    """Build `names` for `year` and read each block's file back as rows."""
    build_year(year, blocks=list(names))
    out = {}
    for name in names:
        path = frame_dir() / block_file(block_of(name), year)
        out[name] = fs.plain_rows(pq.read_table(path))
    return out


def spine_keys(year: int) -> list[tuple]:
    return [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(RACES, RUNNERS, year)]


def by_horse(rows: list[dict], columns) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for row in rows:
        out.setdefault(row["horse_id"], []).append({c: row[c] for c in columns})
    return out


# ---------------------------------------------------------------------------------------------
# DoD: the static columns join by horse_id
# ---------------------------------------------------------------------------------------------


def test_static_columns_join_by_horse_id(data: Path) -> None:
    block = block_of(STATIC)
    assert block.rule == "static" and block.first_year <= FRAME_START.year
    for year in (2003, 2004):
        rows = built(year, STATIC)[STATIC]
        # exactly the spine's rows, in its order: H6 (before the frame) and the table's other
        # horses are not rows
        assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys(year)
        assert set(rows[0]) == {*KEYS, *STATIC_COLUMNS}
        got = by_horse(rows, STATIC_COLUMNS)
        assert set(got) == {r["horse_id"] for r in fs.expected_spine(RACES, RUNNERS, year)}
        for horse_id, runs in got.items():
            for run in runs:  # every run of a horse, in any race, carries the same values
                assert run == EXPECTED_STATIC[horse_id], (year, horse_id)
    # the repeat runner: H1 twice in 2003, H5 in both years
    assert len(by_horse(built(2003, STATIC)[STATIC], STATIC_COLUMNS)[H1]) == 2


def test_static_value_types_follow_the_dictionary_types(data: Path) -> None:
    built(2003, STATIC)
    schema = pq.read_schema(frame_dir() / block_file(block_of(STATIC), 2003))
    assert pa.types.is_date32(schema.field("horse_birth_date").type)
    assert pa.types.is_int64(schema.field("horse_import_year").type)
    assert pa.types.is_int8(schema.field("has_horse_static").type)
    for name in ("horse_sex", "horse_colour", "horse_origin", "horse_breeder_code"):
        assert pa.types.is_string(schema.field(name).type), name


# ---------------------------------------------------------------------------------------------
# DoD: no current-value or scrape column is in a block
# ---------------------------------------------------------------------------------------------

FORBIDDEN_SOURCES = (
    "horses.name",
    "horses.is_retired",
    "horses.profile_scraped_utc",
    "horse_pedigree.source_race_id",
    "horse_pedigree.scraped_utc",
)
FORBIDDEN_WORDS = ("retired", "scraped", "source_race")


def names_source(table_column: str, source: str) -> bool:
    """`source` names `<table>.<column>` as a whole token (breeding_horses.name_en is not
    horses.name)."""
    return re.search(rf"(?<![\w.]){re.escape(table_column)}(?!\w)", source) is not None


def test_current_value_and_scrape_columns_are_never_in_the_blocks(data: Path) -> None:
    rows = built(2003, STATIC, PEDIGREE)
    for name in (STATIC, PEDIGREE):
        declared = block_of(name).columns()
        for column in declared:
            assert column.name != "horse_name" and column.name != "ped_name", column.name
            assert not any(w in column.name for w in FORBIDDEN_WORDS), column.name
            assert not any(names_source(f, column.source) for f in FORBIDDEN_SOURCES), (
                column.name,
                column.source,
            )
        path = frame_dir() / block_file(block_of(name), 2003)
        schema = pq.read_schema(path)
        assert not any(pa.types.is_timestamp(f.type) for f in schema), schema
        assert not any(pa.types.is_boolean(f.type) for f in schema), schema
        # no value of a withheld column reached a cell (their synthetic values all start SENT-
        # or are the scrape time; horses.sire is a name of the current-value table)
        for row in rows[name]:
            for column, value in row.items():
                assert not (isinstance(value, str) and value.startswith("SENT-")), (column, value)
                assert not isinstance(value, datetime), (column, value)
    # the dam's lineage and the decoy breeding names are not joined either
    cells = {v for name in rows for row in rows[name] for v in row.values()}
    assert "L-999" not in cells and "Lineage of a dam, never joined" not in cells
    assert not any(isinstance(v, str) and v.startswith("SENT-JP-") for v in cells)


# ---------------------------------------------------------------------------------------------
# DoD: the sire, dam and dam sire join
# ---------------------------------------------------------------------------------------------


def test_sire_dam_and_dam_sire_details_and_lineages_join(data: Path) -> None:
    block = block_of(PEDIGREE)
    assert block.rule == "static" and block.first_year <= FRAME_START.year
    for year in (2003, 2004):
        rows = built(year, PEDIGREE)[PEDIGREE]
        assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys(year)
        assert set(rows[0]) == {*KEYS, *PED_COLUMNS}
        got = by_horse(rows, PED_COLUMNS)
        assert set(got) == {r["horse_id"] for r in fs.expected_spine(RACES, RUNNERS, year)}
        for horse_id, runs in got.items():
            for run in runs:
                assert run == EXPECTED_PED[horse_id], (year, horse_id)

    # the joins are by role, by breeding_id: H5's dam sire is the breeding horse H1's sire is, so
    # the same details sit under ped_dam_sire_ for H5 and ped_sire_ for H1, and H5's own sire
    # carries different ones (breeding_horses.horse_id is a decoy that would swap them)
    rows = by_horse(built(2003, PEDIGREE)[PEDIGREE], PED_COLUMNS)
    h1, h5 = rows[H1][0], rows[H5][0]
    for column in (*DETAILS, "lineage_id", "lineage_name"):
        assert h5[f"ped_dam_sire_{column}"] == h1[f"ped_sire_{column}"], column
        assert h5[f"ped_sire_{column}"] != h1[f"ped_sire_{column}"], column
    assert (h1["ped_sire_birth_year"], h1["ped_dam_birth_year"]) == (1990, 1992)
    assert h1["ped_dam_sire_lineage_id"] == "L-200" and h1["ped_sire_lineage_id"] == "L-100"
    # an ancestor id the breeding_horses table lacks keeps its id and name, details null; a null
    # dam id keeps the printed name and has no details
    h2 = rows[H2][0]
    assert (h2["ped_sire_id"], h2["ped_sire_name"]) == ("B-GONE", "Sire Gone")
    assert h2["ped_sire_birth_year"] is None and h2["ped_sire_lineage_id"] is None
    assert (h2["ped_dam_id"], h2["ped_dam_name"]) == (None, "Dam Nameless")
    assert h2["ped_dam_origin"] is None and h2["ped_dam_sire_origin"] == "GB"


def test_pedigree_value_types_follow_the_dictionary_types(data: Path) -> None:
    built(2003, PEDIGREE)
    schema = pq.read_schema(frame_dir() / block_file(block_of(PEDIGREE), 2003))
    for who in ANCESTORS:
        assert pa.types.is_int64(schema.field(f"ped_{who}_birth_year").type), who
        assert pa.types.is_int64(schema.field(f"ped_{who}_import_year").type), who
        assert pa.types.is_string(schema.field(f"ped_{who}_id").type), who
        assert pa.types.is_string(schema.field(f"ped_{who}_name_en").type), who
    assert pa.types.is_int8(schema.field("has_pedigree").type)


# ---------------------------------------------------------------------------------------------
# The flags: a static rule writes has_<block> only
# ---------------------------------------------------------------------------------------------


def test_a_horse_without_a_pedigree_row_has_has_zero(data: Path) -> None:
    rows = built(2003, STATIC, PEDIGREE)
    ped = by_horse(rows[PEDIGREE], PED_COLUMNS)
    # H3 is in `horses` and H4 in no table, neither has a pedigree row: the flag is 0 and every
    # ped_ column null (not '', not 0), whatever the other tables hold
    for horse_id in (H3, H4):
        for run in ped[horse_id]:
            assert run["has_pedigree"] == 0
            assert all(v is None for c, v in run.items() if c != "has_pedigree"), horse_id
    # a row with unresolved ancestors still counts: the flag follows the pedigree row
    assert [r["has_pedigree"] for r in ped[H1] + ped[H2] + ped[H5]] == [1, 1, 1, 1]
    flags = {
        h: {r["has_horse_static"] for r in runs}
        for h, runs in by_horse(rows[STATIC], STATIC_COLUMNS).items()
    }
    assert flags == {H1: {1}, H2: {1}, H3: {1}, H4: {0}, H5: {1}}
    for name, flag in ((STATIC, "has_horse_static"), (PEDIGREE, "has_pedigree")):
        assert {r[flag] for r in rows[name]} <= {0, 1}
        # a static rule writes has_<block> and no availability time
        assert not [c for c in rows[name][0] if c.endswith("_avail_utc")]
    # a later year: H5 and H7 run in 2004, each with a pedigree row
    rows_2004 = built(2004, PEDIGREE)[PEDIGREE]
    assert {r["horse_id"]: r["has_pedigree"] for r in rows_2004} == {H5: 1, H7: 1}


# ---------------------------------------------------------------------------------------------
# The dictionary
# ---------------------------------------------------------------------------------------------


def dtype_word(kind: pa.DataType) -> str:
    if pa.types.is_date32(kind):
        return "date32"
    return str(kind)


SOURCES = {
    "horse_birth_date": ("produce.birth_date",),
    "horse_sex": ("produce.sex",),
    "horse_colour": ("produce.colour", "horses.colour"),
    "horse_import_type_code": ("produce.import_type_code",),
    "horse_import_year": ("produce.import_year",),
    "horse_breeder_code": ("produce.breeder_code",),
    "horse_origin": ("produce.origin", "horses.origin"),
    "horse_import_type": ("horses.import_type",),
    "ped_sire_id": ("horse_pedigree.sire_id",),
    "ped_dam_sire_name_norm": ("horse_pedigree.dam_sire_name_norm",),
    "ped_dam_name": ("horse_pedigree.dam_name",),
    "ped_sire_birth_year": ("breeding_horses.birth_year",),
    "ped_dam_import_year": ("breeding_horses.import_year",),
    "ped_dam_sire_name_en": ("breeding_horses.name_en",),
    "ped_sire_lineage_id": ("lineages.lineage_id",),
    "ped_dam_sire_lineage_name": ("lineages.lineage_name",),
}


def test_describe_covers_every_built_column(data: Path) -> None:
    rows = built(2003, STATIC, PEDIGREE)
    seen: dict[str, str] = {}
    for name, prefix, flag in (
        (STATIC, "horse_", "has_horse_static"),
        (PEDIGREE, "ped_", "has_pedigree"),
    ):
        block = block_of(name)
        declared = block.columns()
        path = frame_dir() / block_file(block, 2003)
        schema = pq.read_schema(path)
        # the dictionary is exactly the file: same columns, same order, the dtype written
        assert [c.name for c in declared] == schema.names == list(rows[name][0])
        for column in declared:
            assert dtype_word(schema.field(column.name).type) == column.dtype, column.name
            assert column.source.strip() and column.rule.strip(), column.name
            if column.name in KEYS:
                assert column.kind == "key"
            elif column.name == flag:
                assert column.kind == "has"
            else:
                assert column.kind == "feature" and column.name.startswith(prefix), column.name
            if column.name not in KEYS:
                assert column.name not in seen, f"{column.name} in {seen[column.name]} and {name}"
                seen[column.name] = name
        names = [c.name for c in declared]
        assert names[:2] == list(KEYS) and names[-1] == flag
    # each column names where it comes from, as <source>/<table>.<column>
    columns = {c.name: c for name in (STATIC, PEDIGREE) for c in block_of(name).columns()}
    for name, tables in SOURCES.items():
        for table in tables:
            assert table in columns[name].source, (name, columns[name].source)
    # the pedigree's ancestors cite the same table columns whichever role they have
    assert all(
        "breeding_horses." in columns[f"ped_{who}_{c}"].source for who in ANCESTORS for c in DETAILS
    )


# ---------------------------------------------------------------------------------------------
# Outline 3: every year is built
# ---------------------------------------------------------------------------------------------


def test_the_build_command_builds_both_blocks_for_every_year(data: Path) -> None:
    result = CliRunner().invoke(
        app, ["japan", "frame", "build", "--block", STATIC, "--block", PEDIGREE]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    for year in (2003, 2004):
        for name in (STATIC, PEDIGREE):
            path = frame_dir() / block_file(block_of(name), year)
            assert path.is_file(), path
            keys = [tuple(r[k] for k in KEYS) for r in fs.plain_rows(pq.read_table(path))]
            assert keys == spine_keys(year), (name, year)
    # no year before the frame's first race day, none after the last
    assert not (frame_dir() / block_file(block_of(STATIC), 2002)).exists()
    assert not (frame_dir() / block_file(block_of(PEDIGREE), 2005)).exists()
