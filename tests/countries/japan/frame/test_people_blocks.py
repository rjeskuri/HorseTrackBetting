"""Ticket #913: the frame blocks of the people tables: `horse_extra` (jravan `horse_extras`, by
horse_id), `owner_master` (jravan `owners`, by runner_extras' owner code), `breeder_master` (jravan
`breeders`, by the horse's breeder code) and the KS and CH masters' static fields, `jockey_master`
and `trainer_master` (jravan `jockeys` and `trainers`, by runner_extras' jockey_code and
trainer_code).

Contract pinned here (the coder follows it; the tables' own contract is in
tests/countries/japan/test_jravan_people.py):

- `frame.blocks.registry()` holds the five `runners` blocks above (the module names are the
  coder's), each with `sources` naming `jravan`, and each holding exactly the spine's rows in its
  order, with the keys `race_id`, `horse_id` (kind `key`) first and one flag `has_<block>` (kind
  `has`, int8): 1 where the runner's key found a row of the block's table, else 0 and every value
  column null.
- Joins:
  - `horse_extra`: `horse_extras` by horse_id.
  - `owner_master`: `owners` by the runner's `runner_extras.owner_code` (its (race_id, horse_id)
    row); `breeder_master`: `breeders` by the horse's `horse_extras.breeder_code`.
  - `jockey_master` and `trainer_master`: `jockeys` and `trainers` by the runner's
    `runner_extras.jockey_code` and `runner_extras.trainer_code`.
  A runner without the row or the code has the flag 0.
- Each value column is a `feature` whose declared `source` begins with
  `jravan/<table>.<column>`, the table column it carries (the tests find columns by it), with the
  table column's type family. `owner_master` and `breeder_master` carry the code (source
  `jravan/owners.owner_code` or `jravan/runner_extras.owner_code`; `jravan/breeders.breeder_code`
  or `jravan/horse_extras.breeder_code`) with both names (`*_name`, `*_name_full`) right after
  it; `horse_extra` carries at least `breeder_code` with `breeder_name` right after it;
  `jockey_master` and `trainer_master` carry `name`, `name_short`, `birth_date` and
  `licence_issued` (and at most the code besides).
- Rules and tags: each block's `rule` is `rules.block_rule(<its table>)` and every value column
  from a master table declares (in `approximations`) at least `rules.approximations(<its table>)`.
  `jockeys` and `trainers` are `current_value` with `in_view` (#376): their blocks are 'static' and
  every column carries `accepted-look-ahead`. `horse_extras`, `owners` and `breeders` have no rule
  until the rules task (#916), so their blocks are 'pending' today; under the rules the outline
  names (`horse_extras` static, `owners` and `breeders` current_value with `in_view`), they are
  'static', the owner and breeder columns tagged `accepted-look-ahead`, `horse_extra`'s not. A
  'static' block writes no availability column; a 'pending' one at most `<block>_avail_utc`, all
  null.
- Never in the frame (DoD: no current-value master field but the names under the accepted
  look-ahead): a master's affiliation, licence_revoked, is_retired, apprentice_code, a jockey's
  stable (`jockeys.trainer_code`), an owner's registered silks (`owners.silks`) and a breeder's
  prefecture (`breeders.prefecture`). Their per-race values come from runner_extras.
- "Describe": each block's `columns()` names exactly the columns written, in order, with kind,
  dtype (matching the file's type), source and rule (#895's dictionary is built from it).

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there), in 2024:
runner_extras built by `runner_extras.build_runner_extras()` from made-up SE records, the people
tables by `people.build_people()` from made-up UM, HY, BN and BR records, `jockeys` and
`trainers` written directly in `masters`' schemas, the spine from `frame_synth`'s store.
"""

from __future__ import annotations

import dataclasses
import importlib
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.store.asof as asof_module
from horsetrack.core import paths

# isort: split
# (its own block: the frame package and the jravan modules, `people` the one this ticket creates)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame import rules as frame_rules
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import ACCEPTED_LOOK_AHEAD, approximations, block_rule
from horsetrack.countries.japan.jravan import masters, people, runner_extras

# isort: split
# (its own block: the sibling helper modules; se_synth, people_synth and jravan_workbook live one
# folder up)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_synth as fs  # noqa: E402
import jravan_workbook as wb  # noqa: E402
import people_synth as ps  # noqa: E402
import se_synth as se  # noqa: E402
from frame_synth import Race, Runner  # noqa: E402

YEAR = 2024
KEYS = ("race_id", "horse_id")
TOK, HSN = "jra:2024-06-08:TOK:11", "jra:2024-06-09:HSN:11"
HORSE, OWNER, BREEDER = "horse_extra", "owner_master", "breeder_master"
JOCKEY, TRAINER = "jockey_master", "trainer_master"
BLOCKS = (HORSE, OWNER, BREEDER, JOCKEY, TRAINER)
TABLE = {
    HORSE: "horse_extras", OWNER: "owners", BREEDER: "breeders", JOCKEY: "jockeys",
    TRAINER: "trainers",
}  # fmt: skip
MASTER_TABLES = ("owners", "breeders", "jockeys", "trainers")
STATIC_FIELDS = ("name", "name_short", "birth_date", "licence_issued")

H1, H2, H3, H4, H5, H6 = (f"201910000{i}" for i in range(1, 7))
RACES = (Race(TOK, "15:40"), Race(HSN, "15:40"))
# (race, horse_id, horse_no, SE items or None for a runner with no SE record)
RUNNERS: tuple[tuple[str, str, int, dict | None], ...] = (
    (TOK, H1, 1, {se.OWNER: "000777", se.OWNER_NAME: "架空レーシング旧称", se.JOCKEY: "01126",
                  se.TRAINER: "01061"}),
    (TOK, H2, 2, {se.OWNER: "000888", se.OWNER_NAME: "架空ファーム旧称", se.JOCKEY: "05339",
                  se.TRAINER: "00420"}),
    # an owner seen twice; a jockey the master lacks
    (TOK, H3, 3, {se.OWNER: "000777", se.OWNER_NAME: "架空レーシング旧称", se.JOCKEY: "00666",
                  se.TRAINER: "01061"}),
    (TOK, H4, 4, None),
    # an owner the master lacks; no UM row
    (HSN, H5, 1, {se.OWNER: "001234", se.OWNER_NAME: "架空ホース", se.JOCKEY: "01126",
                  se.TRAINER: "00420"}),
    # no owner printed; a trainer the master lacks
    (HSN, H6, 2, {se.OWNER: None, se.OWNER_NAME: None, se.JOCKEY: "05339", se.TRAINER: "09090"}),
)  # fmt: skip

# UM current items: values found nowhere else (SENT...)
UM_CURRENT = dict(
    owner="SENT01", owner_name="SENT-UM-OWNER", trainer="SENT2", trainer_name="SENT-TRN",
    invited="SENT-INV", retired="1", deregistered="20230303",
)  # fmt: skip
UM_RECORDS = [
    ps.um(horse_id=H1, breeder="00000101", breeder_name="架空牧場生産時", mark="03",
          origin="架空町", **UM_CURRENT),
    ps.um(horse_id=H2, breeder="00000202", breeder_name="架空スタッド生産時", mark="00",
          origin="架空村", **UM_CURRENT),
    ps.um(horse_id=H3, breeder="00000101", breeder_name="架空牧場生産時", mark="06",
          origin="架空町", **UM_CURRENT),
    ps.um(horse_id=H4, breeder="00009999", breeder_name="架空無名", mark="00", origin="架空郷",
          **UM_CURRENT),
    ps.um(horse_id=H6, breeder=None, breeder_name=None, mark="21", origin="架空島", **UM_CURRENT),
    ps.um(horse_id="2019100099", breeder="00000202", **UM_CURRENT),  # not in the spine
]  # fmt: skip
HY_RECORDS = [ps.hy(horse_id=H1, meaning="架空の由来")]
BN_RECORDS = [
    ps.bn(code="000777", name_full="株式会社架空レーシング", name="架空レーシング",
          silks="SENT-SILKS-1"),
    ps.bn(code="000888", name_full="有限会社架空ファーム", name="架空ファーム",
          silks="SENT-SILKS-2"),
    ps.bn(code="000999", name_full="走らない馬主", name="走らない", silks="SENT-SILKS-3"),
]  # fmt: skip
BR_RECORDS = [
    ps.br(code="00000101", name_full="有限会社架空牧場", name="架空牧場", prefecture="SENTPREF1"),
    ps.br(code="00000202", name_full="架空スタッド株式会社", name="架空スタッド",
          prefecture="SENTPREF2"),
    ps.br(code="00000303", name_full="走らない牧場", name="走らない", prefecture="SENTPREF3"),
]  # fmt: skip

REVOKED = (date(2019, 12, 31), date(2020, 2, 29))


def _jockey(code, name, short, born, issued, revoked, retired, tag):
    return {
        "jurisdiction": "jra", "jockey_code": code, "jockey_key": f"jockey:{code}", "name": name,
        "name_short": short, "birth_date": born, "licence_issued": issued,
        "licence_revoked": revoked, "is_retired": retired, "affiliation": f"SENT-AFF-{tag}",
        "trainer_code": f"SENT-STB-{tag}", "apprentice_code": f"SENT-APP-{tag}",
    }  # fmt: skip


def _trainer(code, name, short, born, issued, revoked, retired, tag):
    return {
        "jurisdiction": "jra", "trainer_code": code, "trainer_key": f"trainer:{code}",
        "name": name, "name_short": short, "birth_date": born, "licence_issued": issued,
        "licence_revoked": revoked, "is_retired": retired, "affiliation": f"SENT-AFF-{tag}",
    }  # fmt: skip


JOCKEYS = [
    _jockey("01126", "架空　一郎", "架空一", date(1990, 1, 5), date(2010, 3, 1), None, False,
            "J1"),
    _jockey("05339", "架空　次郎", "架空次", date(1995, 6, 7), date(2014, 3, 1), REVOKED[0],
            True, "J2"),
    _jockey("00999", "走らない騎手", "走騎", date(1980, 1, 1), date(2000, 3, 1), None, False,
            "J3"),
]  # fmt: skip
TRAINERS = [
    _trainer("01061", "架空　調教", "架空調", date(1970, 7, 20), date(2005, 3, 1), None, False,
             "T1"),
    _trainer("00420", "架空　師匠", "架空師", date(1960, 2, 2), date(1990, 3, 1), REVOKED[1],
             True, "T2"),
]  # fmt: skip

# ---- the expected values, worked out by hand ------------------------------------------------

OWNER_NAMES = {  # runner -> (owner code, owner_name_full, owner_name), None: flag 0
    H1: ("000777", "株式会社架空レーシング", "架空レーシング"),
    H2: ("000888", "有限会社架空ファーム", "架空ファーム"),
    H3: ("000777", "株式会社架空レーシング", "架空レーシング"),
    H4: None,
    H5: None,
    H6: None,
}
BREEDER_NAMES = {  # runner -> (breeder code, breeder_name_full, breeder_name)
    H1: ("00000101", "有限会社架空牧場", "架空牧場"),
    H2: ("00000202", "架空スタッド株式会社", "架空スタッド"),
    H3: ("00000101", "有限会社架空牧場", "架空牧場"),
    H4: None,
    H5: None,
    H6: None,
}
HORSE_BREEDERS = {  # runner -> (breeder_code, breeder_name) of horse_extras, None: flag 0
    H1: ("00000101", "架空牧場生産時"),
    H2: ("00000202", "架空スタッド生産時"),
    H3: ("00000101", "架空牧場生産時"),
    H4: ("00009999", "架空無名"),
    H5: None,
    H6: (None, None),
}
J1126 = ("架空　一郎", "架空一", date(1990, 1, 5), date(2010, 3, 1))
J5339 = ("架空　次郎", "架空次", date(1995, 6, 7), date(2014, 3, 1))
T1061 = ("架空　調教", "架空調", date(1970, 7, 20), date(2005, 3, 1))
T0420 = ("架空　師匠", "架空師", date(1960, 2, 2), date(1990, 3, 1))
JOCKEY_FIELDS = {H1: J1126, H2: J5339, H3: None, H4: None, H5: J1126, H6: J5339}
TRAINER_FIELDS = {H1: T1061, H2: T0420, H3: T1061, H4: None, H5: T0420, H6: None}

# ---- fixtures and helpers -------------------------------------------------------------------


def race_items(race_id: str) -> dict[str, Any]:
    _, day, venue, number = race_id.split(":")
    code = {"TOK": "05", "HSN": "09"}[venue]
    return se.race(day[:4], day[5:7] + day[8:], code, number)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    ps.write_workbook(root / "specs" / "jravan" / wb.WORKBOOK_NAME, with_se=True)
    recs = [
        se.se({**race_items(race), "馬番": no, "血統登録番号": horse, **items})
        for race, horse, no, items in RUNNERS
        if items is not None
    ]
    se.write_se(root, YEAR, recs)
    runner_extras.build_runner_extras()
    ps.write_um(root, UM_RECORDS)
    ps.write_hy(root, HY_RECORDS)
    ps.write_bn(root, BN_RECORDS)
    ps.write_br(root, BR_RECORDS)
    people.build_people()
    folder = root / "processed" / "jravan"
    pq.write_table(
        pa.Table.from_pylist(JOCKEYS, schema=masters.JOCKEYS_SCHEMA), folder / "jockeys.parquet"
    )
    pq.write_table(
        pa.Table.from_pylist(TRAINERS, schema=masters.TRAINERS_SCHEMA), folder / "trainers.parquet"
    )
    fs.write_store(root, RACES, [Runner(race, horse, no) for race, horse, no, _ in RUNNERS])
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def block_path(data: Path, block: str) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / block / f"{YEAR}.parquet"


def built(data: Path, *names: str) -> dict[str, list[dict]]:
    build_year(YEAR, blocks=list(names))
    return {n: fs.plain_rows(pq.read_table(block_path(data, n))) for n in names}


def spine_keys() -> list[tuple[str, str]]:
    rows = fs.expected_spine(RACES, [Runner(r, h, n) for r, h, n, _ in RUNNERS], YEAR)
    return [(r["race_id"], r["horse_id"]) for r in rows]


SOURCE_HEAD = re.compile(r"^jravan/(\w+)\.(\w+)")
MASTER_TOKEN = re.compile(r"(?<![\w.])(jockeys|trainers|owners|breeders)\.(\w+)")


def source_of(column) -> tuple[str, str] | None:
    """The (table, column) a frame column's declared source begins with."""
    match = SOURCE_HEAD.match(column.source)
    return None if match is None else (match.group(1), match.group(2))


def from_table(block: str, table: str) -> dict[str, str]:
    """A block's feature columns carrying `table`'s columns: table column -> frame column."""
    out: dict[str, str] = {}
    for column in block_of(block).columns():
        found = source_of(column)
        if column.kind == "feature" and found is not None and found[0] == table:
            assert found[1] not in out, (block, found, column.name)
            out[found[1]] = column.name
    return out


def code_column(block: str, candidates: tuple[tuple[str, str], ...]) -> str:
    names = [
        c.name for c in block_of(block).columns()
        if c.kind == "feature" and source_of(c) in candidates
    ]  # fmt: skip
    assert len(names) == 1, (block, names, [(c.name, c.source) for c in block_of(block).columns()])
    return names[0]


def by_horse(rows: list[dict]) -> dict[str, dict]:
    return {r["horse_id"]: r for r in rows}


OWNER_CODES = (("owners", "owner_code"), ("runner_extras", "owner_code"))
BREEDER_CODES = (("breeders", "breeder_code"), ("horse_extras", "breeder_code"))


def patched_rules() -> dict:
    """The shipped rules with those the outline names for the new tables (#916's to add):
    horse_extras static, owners and breeders current_value with in_view, as jockeys."""
    shipped = asof_module.load_availability("japan")
    return {
        **shipped,
        "horse_extras": dataclasses.replace(shipped["produce"], table="horse_extras"),
        "owners": dataclasses.replace(shipped["jockeys"], table="owners"),
        "breeders": dataclasses.replace(shipped["jockeys"], table="breeders"),
    }


def _block_modules() -> list[Any]:
    frame_blocks.registry()
    prefix = f"{frame_blocks.__name__}."
    return [
        module for name, module in sorted(sys.modules.items())
        if name.startswith(prefix)
        and any(getattr(b, "name", None) in BLOCKS for b in getattr(module, "BLOCKS", ()))
    ]  # fmt: skip


@contextmanager
def outline_rules() -> Iterator[None]:
    """The new tables under the outline's rules, the block modules re-imported under them; the
    shipped rules and modules are restored on exit."""
    modules = _block_modules()
    assert modules, "no module declares the people blocks"
    rules = patched_rules()
    try:
        with pytest.MonkeyPatch.context() as mp:
            for target in (asof_module, frame_rules):
                mp.setattr(target, "load_availability", lambda country, path=None: rules)
            for module in modules:
                importlib.reload(module)
            yield
    finally:
        for module in modules:
            importlib.reload(module)


# ---------------------------------------------------------------------------------------------
# DoD: the breeder and owner names sit beside their codes, joined by code, with the look-ahead tag
# ---------------------------------------------------------------------------------------------


def check_names_beside_code(block: str, code: str, table: str, prefix: str) -> list[str]:
    names = [c.name for c in block_of(block).columns()]
    columns = from_table(block, table)
    pair = [columns.get(f"{prefix}_name_full"), columns.get(f"{prefix}_name")]
    assert None not in pair, (block, columns)
    at = names.index(code)
    assert set(names[at + 1 : at + 3]) == set(pair), (block, names)
    return pair


def test_master_names_join_by_code_and_carry_the_look_ahead_tag(data: Path) -> None:
    rows = {n: by_horse(r) for n, r in built(data, *BLOCKS).items()}
    for name in BLOCKS:
        block = block_of(name)
        assert block.panel == "runners" and "jravan" in block.sources, name
        assert block.rule == block_rule(TABLE[name]), (name, block.rule)
        assert [(r["race_id"], r["horse_id"]) for r in rows[name].values()] == spine_keys(), name

    # owners by the runner's own owner code; breeders by the horse's breeder code: both names
    # right after the code, the master's names, not the race's printed one
    for block, codes, table, prefix, expected in (
        (OWNER, OWNER_CODES, "owners", "owner", OWNER_NAMES),
        (BREEDER, BREEDER_CODES, "breeders", "breeder", BREEDER_NAMES),
    ):
        code = code_column(block, codes)
        full, plain = check_names_beside_code(block, code, table, prefix)
        flag = f"has_{block}"
        got = {
            h: (None if r[flag] == 0 else (r[code], r[full], r[plain]))
            for h, r in rows[block].items()
        }
        assert got == expected, block
        for r in rows[block].values():
            if r[flag] == 0:
                assert r[full] is None and r[plain] is None, (block, r)

    # horse_extra: the UM breeder beside its code, by horse_id
    columns = from_table(HORSE, "horse_extras")
    assert {"breeder_code", "breeder_name"} <= set(columns), columns
    names = [c.name for c in block_of(HORSE).columns()]
    assert names.index(columns["breeder_name"]) == names.index(columns["breeder_code"]) + 1
    got = {
        h: (None if r["has_horse_extra"] == 0 else
            (r[columns["breeder_code"]], r[columns["breeder_name"]]))
        for h, r in rows[HORSE].items()
    }  # fmt: skip
    assert got == HORSE_BREEDERS
    table = {
        r["horse_id"]: r
        for r in pq.read_table(data / "processed" / "jravan" / "horse_extras.parquet").to_pylist()
    }
    for h, r in rows[HORSE].items():
        for source, column in columns.items():
            want = table[h][source] if h in table else None
            assert r[column] == want, (h, column)

    # jockeys and trainers: their static fields by runner_extras' codes
    for block, table_name, expected in (
        (JOCKEY, "jockeys", JOCKEY_FIELDS),
        (TRAINER, "trainers", TRAINER_FIELDS),
    ):
        columns = from_table(block, table_name)
        assert set(STATIC_FIELDS) <= set(columns), (block, columns)
        assert set(columns) <= {*STATIC_FIELDS, f"{block.split('_')[0]}_code"}, (block, columns)
        flag = f"has_{block}"
        got = {
            h: (None if r[flag] == 0 else tuple(r[columns[f]] for f in STATIC_FIELDS))
            for h, r in rows[block].items()
        }
        assert got == expected, block

    # the tags under the shipped rules: jockeys and trainers are in view, look-ahead accepted
    for name in (JOCKEY, TRAINER):
        assert block_rule(TABLE[name]) == "static", name
        assert approximations(TABLE[name]) == (ACCEPTED_LOOK_AHEAD,), name
        for column in block_of(name).columns():
            if column.kind == "feature":
                assert ACCEPTED_LOOK_AHEAD in column.approximations, (name, column.name)
    for name in (HORSE, OWNER, BREEDER):
        for column in block_of(name).columns():
            found = source_of(column)
            if column.kind == "feature" and found is not None and found[0] == TABLE[name]:
                assert set(approximations(TABLE[name])) <= set(column.approximations), column

    # the outline's rules (#916's to add): the owner and breeder names tagged, horse_extra static
    # and untagged; every block 'static', with no availability column
    with outline_rules():
        for name in BLOCKS:
            assert block_of(name).rule == "static", (name, block_of(name).rule)
        for name, prefix in ((OWNER, "owner"), (BREEDER, "breeder")):
            columns = from_table(name, TABLE[name])
            for part in (f"{prefix}_name", f"{prefix}_name_full"):
                column = next(c for c in block_of(name).columns() if c.name == columns[part])
                assert ACCEPTED_LOOK_AHEAD in column.approximations, (name, column.name)
        for column in block_of(HORSE).columns():
            assert ACCEPTED_LOOK_AHEAD not in column.approximations, column.name
        build_year(YEAR, blocks=list(BLOCKS))
        for name in BLOCKS:
            written = pq.read_schema(block_path(data, name)).names
            assert written == [c.name for c in block_of(name).columns()], name
            assert not [n for n in written if n.endswith("_avail_utc")], (name, written)


# ---------------------------------------------------------------------------------------------
# DoD: no current-value master field enters the frame but the names
# ---------------------------------------------------------------------------------------------

ALLOWED = {  # the master columns a frame column may carry, every block of the registry
    "jockeys": {"jockey_code", *STATIC_FIELDS},
    "trainers": {"trainer_code", *STATIC_FIELDS},
    "owners": {"owner_code"},
    "breeders": {"breeder_code"},
}
NAME_PREFIX = {"owners": "owner_name", "breeders": "breeder_name"}
CURRENT_WORDS = ("affiliation", "retire", "revok", "apprentice", "silks", "prefecture", "stable")


def test_affiliation_and_retirement_never_come_from_a_master(data: Path) -> None:
    # every block of the registry: a master column in a declared source is a static field, a
    # code or a name
    for name, block in frame_blocks.registry().items():
        for column in block.columns():
            for table, field in MASTER_TOKEN.findall(column.source):
                allowed = field in ALLOWED[table] or (
                    table in NAME_PREFIX and field.startswith(NAME_PREFIX[table])
                )
                assert allowed, (name, column.name, column.source)

    rows = built(data, *BLOCKS)
    for name in BLOCKS:
        for column in block_of(name).columns():
            assert not any(w in column.name for w in CURRENT_WORDS), (name, column.name)
        schema = pq.read_schema(block_path(data, name))
        assert not any(pa.types.is_boolean(f.type) for f in schema), (name, schema)
        # no value of a current item reached a cell: the masters' affiliation, stable,
        # apprentice code, silks and prefecture, UM's owner and trainer (all SENT...), the
        # licence revocations and UM's deregistration
        for row in rows[name]:
            for column, value in row.items():
                assert not (isinstance(value, str) and "SENT" in value), (name, column, value)
                assert value not in (*REVOKED, date(2023, 3, 3)), (name, column, value)
    # the jockeys' and trainers' retirements are in the masters, never in a block
    retired = {r["jockey_code"] for r in JOCKEYS if r["is_retired"]}
    assert retired == {"05339"}
    jockey = by_horse(rows[JOCKEY])
    assert jockey[H2][f"has_{JOCKEY}"] == 1  # a retired jockey's static fields still join


# ---------------------------------------------------------------------------------------------
# DoD (the dictionary): every column a block builds is declared, with its kind and dtype
# ---------------------------------------------------------------------------------------------

DTYPES_FAMILY = {
    "int": ("int", "uint"),
    "float": ("double", "float"),
    "bool": ("bool",),
    "string": ("string", "str", "large_string", "utf8"),
    "date": ("date",),
}


def family(kind: pa.DataType) -> object:
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_integer(kind):
        return "int"
    if pa.types.is_floating(kind):
        return "float"
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    if pa.types.is_timestamp(kind):
        return ("timestamp", kind.tz)
    if pa.types.is_date(kind):
        return "date"
    return str(kind)


def declared_matches(dtype: str, kind: pa.DataType) -> bool:
    text = dtype.lower().replace(" ", "")
    fam = family(kind)
    if isinstance(fam, str) and fam in DTYPES_FAMILY:
        return text.startswith(DTYPES_FAMILY[fam])
    if isinstance(fam, tuple) and fam[0] == "timestamp":
        return text.startswith("timestamp") and "utc" in text
    return False


def test_describe_covers_every_built_column(data: Path) -> None:
    rows = built(data, *BLOCKS)
    folder = data / "processed" / "jravan"
    for name in BLOCKS:
        block = block_of(name)
        declared = block.columns()
        written = pq.read_schema(block_path(data, name))
        names = [c.name for c in declared]
        assert names == written.names == list(rows[name][0]), name
        assert names[:2] == list(KEYS), name
        flags = [c for c in declared if c.kind == "has"]
        assert [c.name for c in flags] == [f"has_{name}"], (name, [c.name for c in flags])
        avail = [c for c in declared if c.kind == "avail"]
        if block.rule == "static":
            assert not avail, (name, [c.name for c in avail])
        else:
            assert block.rule == "pending", (name, block.rule)
            assert [c.name for c in avail] in ([], [f"{name}_avail_utc"]), name
        assert {c.kind for c in declared} <= {"key", "feature", "has", "avail"}, name
        assert [c for c in declared if c.kind == "feature"], name
        for column in declared:
            kind = written.field(column.name).type
            assert declared_matches(column.dtype, kind), (name, column.name, column.dtype, kind)
            assert column.source.strip() and column.rule.strip(), (name, column.name)
            if column.kind == "key":
                assert column.name in KEYS, (name, column.name)
            elif column.kind == "feature":
                found = source_of(column)
                assert found is not None, (name, column.name, column.source)
                table_schema = pq.read_schema(folder / f"{found[0]}.parquet")
                source = table_schema.field(found[1]).type
                assert family(kind) == family(source), (name, column.name, kind, source)
            elif column.kind == "has":
                assert column.dtype == "int8" and kind == pa.int8(), (name, column.name)
                assert {r[column.name] for r in rows[name]} <= {0, 1}, (name, column.name)
            else:
                assert family(kind) == ("timestamp", "UTC"), (name, column.name, kind)
                assert all(r[column.name] is None for r in rows[name]), (name, column.name)
