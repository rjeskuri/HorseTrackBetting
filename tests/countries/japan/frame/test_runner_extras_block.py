"""Ticket #912: the frame blocks `runner_extra` (the card items of the jravan `runner_extras`) and
`y_runner_extra` (its result items, as y_ labels).

Contract pinned here (the coder follows it; the table's own contract, and the mapping
`jravan/runner_extras.yaml`, are in tests/countries/japan/test_jravan_runner_extras.py):

- `frame.blocks.registry()` holds two `runners` blocks (the module name is the coder's), each with
  `sources` naming `jravan`:
  - `runner_extra`, `rule=block_rule('runner_extras')` ('pending' until the rules task gives the
    table a rule, so `runner_extra_avail_utc` is all null): the keys `race_id`, `horse_id` (kind
    `key`); one `feature` per mapping entry of kind `card`, declared with the source
    `jravan/runner_extras.<column>`, in the table's column order (so the owner name sits beside
    the owner code); then `runner_extra_avail_utc` (kind `avail`, timestamp[us, UTC]) and
    `has_runner_extra` (kind `has`, int8).
  - `y_runner_extra`, rule 'label': the keys; one `label` (named `y_...`) per mapping entry of
    kind `result`, source `jravan/runner_extras.<column>`, in the table's column order; then one
    `y_has_...` flag (kind `has`, int8); no availability column.
  The frame column names beyond these rules are the coder's; the tests find each one by its
  declared source.
- Rows, one per spine runner in the spine's order: each value is the runner_extras row of the
  runner's (race_id, horse_id), of the table column's type family; a runner without one has every
  value null and its flag 0, else 1.
- "Describe": the frame dictionary is built from each block's own `columns()` declaration, which
  names exactly the columns written, with kind, dtype (matching the file's type), a source naming
  the table and a rule.

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there), in 2024: the
table is built by `runner_extras.build_runner_extras()` from made-up SE records (`se_synth`), the
spine from `frame_synth`'s store.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from horsetrack.core import paths

# isort: split
# (its own block: the frame package and the modules this ticket creates)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.jravan import runner_extras

# isort: split
# (its own block: the sibling helper modules; se_synth and jravan_workbook live one folder up)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_synth as fs  # noqa: E402
import jravan_workbook as wb  # noqa: E402
import se_synth as se  # noqa: E402
from frame_synth import Race, Runner  # noqa: E402

YEAR = 2024
KEYS = ("race_id", "horse_id")
FEATURES, LABELS = "runner_extra", "y_runner_extra"
TABLE = "runner_extras"
SOURCE = f"jravan/{TABLE}."
TOK, HSN = "jra:2024-06-08:TOK:11", "jra:2024-06-09:HSN:11"

RACES = (Race(TOK, "15:40"), Race(HSN, "15:40"))
# (race, horse_id, horse_no, its SE items): None, a runner with no SE record
RUNNERS: tuple[tuple[str, str, int, dict | None], ...] = (
    (TOK, "2019100001", 1, {se.OWNER: "000777", se.OWNER_NAME: "架空レーシング", "入線順位": 2,
                            "タイム差": "+003", se.GROUP: [("2019100002", "架空二号")],
                            "今回レース脚質判定": "1"}),
    (TOK, "2019100002", 2, {se.OWNER: "000888", se.OWNER_NAME: "架空ファーム", "入線順位": 1,
                            "タイム差": "-003", se.GROUP: [("2019100001", "架空一号")],
                            "今回レース脚質判定": "3", se.APPRENTICE: "2"}),
    (TOK, "2019100003", 3, {se.OWNER: "000777", se.OWNER_NAME: "架空レーシング", "入線順位": 3,
                            "タイム差": "+010", "異常区分コード": "0", se.AFFILIATION: "2"}),
    (TOK, "2019100004", 4, None),
    (HSN, "2019100005", 1, {se.OWNER: "001234", se.OWNER_NAME: "架空ホース", "入線順位": 1,
                            "タイム差": "-001", "獲得本賞金": 11000, "後4ハロンタイム": 472}),
    (HSN, "2019100006", 2, {se.OWNER: None, se.OWNER_NAME: None, "入線順位": 2,
                            "タイム差": "+001", "ブリンカー使用区分": "1"}),
)  # fmt: skip
NOT_IN_SPINE = (HSN, "2019100099", 3, {se.OWNER: "009999"})

DTYPES_FAMILY = {
    "int": ("int", "uint"),
    "float": ("double", "float"),
    "bool": ("bool",),
    "string": ("string", "str", "large_string", "utf8"),
    "date": ("date",),
}


def race_items(race_id: str) -> dict[str, Any]:
    _, day, venue, number = race_id.split(":")
    code = {"TOK": "05", "HSN": "09"}[venue]
    return se.race(day[:4], day[5:7] + day[8:], code, number)


def write_store(root: Path) -> None:
    se.write_workbook(root / "specs" / "jravan" / wb.WORKBOOK_NAME)
    recs = [
        se.se({**race_items(race), "馬番": no, "血統登録番号": horse, **items})
        for race, horse, no, items in (*RUNNERS, NOT_IN_SPINE)
        if items is not None
    ]
    se.write_se(root, YEAR, recs)
    runner_extras.build_runner_extras()
    fs.write_store(root, RACES, [Runner(race, horse, no) for race, horse, no, _ in RUNNERS])


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    write_store(root)
    return root


def mapping() -> dict[str, dict[str, Any]]:
    path = Path(runner_extras.__file__).with_name("runner_extras.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))["items"]


def table_path(data: Path) -> Path:
    return data / "processed" / "jravan" / f"{TABLE}.parquet"


def block_path(data: Path, block: str) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / block / f"{YEAR}.parquet"


def by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["race_id"], r["horse_id"]): r for r in rows}


def spine_keys() -> list[tuple[str, str]]:
    rows = fs.expected_spine(RACES, [Runner(r, h, n) for r, h, n, _ in RUNNERS], YEAR)
    return [(r["race_id"], r["horse_id"]) for r in rows]


def kind_columns(kind: str, data: Path) -> list[str]:
    """The table's columns of the mapping entries of `kind`, in the table's column order."""
    of_kind = {e["column"] for e in mapping().values() if e["kind"] == kind}
    return [c for c in pq.read_schema(table_path(data)).names if c in of_kind]


def by_source(block: str) -> dict[str, str]:
    """A block's value columns by the table column their declared source names."""
    out: dict[str, str] = {}
    for column in frame_blocks.registry()[block].columns():
        if column.kind in ("feature", "label"):
            assert column.source.startswith(SOURCE), (block, column.name, column.source)
            out[column.source.removeprefix(SOURCE)] = column.name
    return out


# ---------------------------------------------------------------------------------------------
# DoD: the card items are features, the result items y_ labels
# ---------------------------------------------------------------------------------------------


def test_card_items_are_features_and_results_are_y_labels(data: Path) -> None:
    build_year(YEAR, blocks=[FEATURES, LABELS])

    registry = frame_blocks.registry()
    assert registry[FEATURES].rule == block_rule(TABLE), registry[FEATURES].rule
    assert registry[LABELS].rule == "label", registry[LABELS].rule
    for block in (FEATURES, LABELS):
        assert registry[block].panel == "runners", block
        assert "jravan" in registry[block].sources, (block, registry[block].sources)

    card, result = kind_columns("card", data), kind_columns("result", data)
    features, labels = by_source(FEATURES), by_source(LABELS)
    assert list(features) == card, (list(features), card)
    assert list(labels) == result, (list(labels), result)
    assert not any(name.startswith("y_") for name in features.values()), features
    assert all(name.startswith("y_") for name in labels.values()), labels
    items = mapping()
    for item in se.CARD_ITEMS:
        assert items[item]["column"] in features, item
    for item in se.RESULT_ITEMS:
        assert items[item]["column"] in labels, item

    table = by_key(pq.read_table(table_path(data)).to_pylist())
    has = {FEATURES: f"has_{FEATURES}"}
    for block, values in ((FEATURES, features), (LABELS, labels)):
        rows = fs.plain_rows(pq.read_table(block_path(data, block)))
        assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys(), block
        flag = has.get(block) or next(n for n in rows[0] if n.startswith("y_has_"))
        for row in rows:
            source = table.get((row["race_id"], row["horse_id"]))
            want = {name: None if source is None else source[c] for c, name in values.items()}
            assert {name: row[name] for name in want} == want, (block, row["race_id"])
            assert row[flag] == (0 if source is None else 1), (block, row["race_id"], flag)
            if block == FEATURES and registry[FEATURES].rule == "pending":
                assert row[f"{FEATURES}_avail_utc"] is None, row

    # By hand: the runners' own printed owners beside each other, and their own results
    feature_rows = by_key(fs.plain_rows(pq.read_table(block_path(data, FEATURES))))
    label_rows = by_key(fs.plain_rows(pq.read_table(block_path(data, LABELS))))
    owner, owner_name = (
        features[items[se.OWNER]["column"]],
        features[items[se.OWNER_NAME]["column"]],
    )
    names = pq.read_schema(block_path(data, FEATURES)).names
    assert names.index(owner_name) == names.index(owner) + 1, names
    assert {k: (r[owner], r[owner_name]) for k, r in feature_rows.items()} == {
        (TOK, "2019100001"): ("000777", "架空レーシング"),
        (TOK, "2019100002"): ("000888", "架空ファーム"),
        (TOK, "2019100003"): ("000777", "架空レーシング"),
        (TOK, "2019100004"): (None, None),
        (HSN, "2019100005"): ("001234", "架空ホース"),
        (HSN, "2019100006"): (None, None),
    }
    rival = labels[items[se.RIVAL_ID]["column"]]

    def rivals(value: Any) -> list:
        values = value if isinstance(value, list) else [value]
        return [v for v in values if v is not None]

    assert rivals(label_rows[(TOK, "2019100001")][rival]) == ["2019100002"]
    assert rivals(label_rows[(TOK, "2019100002")][rival]) == ["2019100001"]
    assert rivals(label_rows[(TOK, "2019100004")][rival]) == []
    assert feature_rows[(TOK, "2019100004")][f"has_{FEATURES}"] == 0
    assert feature_rows[(HSN, "2019100005")][f"has_{FEATURES}"] == 1


# ---------------------------------------------------------------------------------------------
# DoD (the dictionary): every column a block builds is declared, with its kind and dtype
# ---------------------------------------------------------------------------------------------


def family(kind: pa.DataType) -> object:
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_integer(kind):
        return "int"
    if pa.types.is_floating(kind):
        return "float"
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return ("list", family(kind.value_type))
    if pa.types.is_timestamp(kind):
        return ("timestamp", kind.tz)
    if pa.types.is_date(kind):
        return "date"
    return str(kind)


def declared_matches(dtype: str, kind: pa.DataType) -> bool:
    """A declared dtype (free text such as 'int64', 'timestamp[us, UTC]', 'list<string>') names
    the family of the file's type."""
    text = dtype.lower().replace(" ", "")
    fam = family(kind)
    if isinstance(fam, str) and fam in DTYPES_FAMILY:
        return text.startswith(DTYPES_FAMILY[fam])
    if isinstance(fam, tuple) and fam[0] == "list":
        return text.startswith(("list", "large_list"))
    if isinstance(fam, tuple) and fam[0] == "timestamp":
        return text.startswith("timestamp") and "utc" in text
    return False


def test_describe_covers_every_built_column(data: Path) -> None:
    build_year(YEAR, blocks=[FEATURES, LABELS])

    registry = frame_blocks.registry()
    table_schema = pq.read_schema(table_path(data))
    for block in (FEATURES, LABELS):
        declared = registry[block].columns()
        written = pq.read_schema(block_path(data, block))
        names = [c.name for c in declared]
        assert names == written.names, block
        assert names[:2] == list(KEYS), block
        values = by_source(block)
        flags = [c for c in declared if c.kind in ("avail", "has")]
        if block == FEATURES:
            assert names == [*KEYS, *values.values(), f"{block}_avail_utc", f"has_{block}"]
        else:
            assert len(flags) == 1 and flags[0].kind == "has", [c.name for c in flags]
            assert flags[0].name.startswith("y_has_"), flags[0].name
            assert names == [*KEYS, *values.values(), flags[0].name]
        for column in declared:
            kind = written.field(column.name).type
            assert declared_matches(column.dtype, kind), (block, column.name, column.dtype, kind)
            assert column.rule.strip(), (block, column.name)
            assert column.source.strip(), (block, column.name)
            if column.kind == "key":
                assert column.name in KEYS, (block, column.name)
            elif column.kind in ("feature", "label"):
                assert column.kind == ("feature" if block == FEATURES else "label"), column
                source = table_schema.field(column.source.removeprefix(SOURCE)).type
                assert family(kind) == family(source), (block, column.name, kind, source)
            else:
                assert TABLE in column.source, (block, column.name, column.source)
                if column.kind == "avail":
                    assert column.dtype == "timestamp[us, UTC]", (block, column.name)
                    assert family(kind) == ("timestamp", "UTC"), (block, column.name, kind)
                else:
                    assert column.dtype == "int8" and kind == pa.int8(), (block, column.name)
