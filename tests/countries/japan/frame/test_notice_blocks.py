"""Ticket #915: the frame blocks `special_reg`, `schedule` and `course_note`, from the jravan
tables `special_registrations` (TK), `schedule` (YS) and `course_notes` (CS).

Contract pinned here (the coder follows it; the tables' own contract is in
tests/countries/japan/test_jravan_notices.py):

- `frame.blocks.registry()` holds three `runners` blocks (the module name is the coder's), each
  with `sources` naming `jravan` and `rule=block_rule(<table>)`: `special_reg` follows
  `special_registrations`, `schedule` follows `schedule`, `course_note` follows `course_notes`.
  Until #916 gives those tables rules they are 'pending', so each block writes both flags with
  `<block>_avail_utc` all null (docs/specs/frame.md).
- Each block's columns, in this order: `race_id`, `horse_id` (kind `key`); then `<block>_<c>`
  (kind `feature`, the table column's type) for every column `c` of the table's schema
  (`notices.SPECIAL_REGISTRATIONS_SCHEMA`, `SCHEDULE_SCHEMA`, `COURSE_NOTES_SCHEMA`), in schema
  order, except the columns the spine already carries: `jurisdiction, race_id, race_date, venue,
  race_no, horse_id` (special_reg), `jurisdiction, meeting_id, race_date, venue` (schedule),
  `jurisdiction, venue` (course_note); then `<block>_avail_utc` (kind `avail`,
  timestamp[us, UTC]) and `has_<block>` (kind `has`, int8). So the blocks carry the tables'
  creation stamps (`special_reg_created_utc`, `schedule_created_utc`) and the course's
  renovation date (`course_note_renovated_on`).
- Rows, one per spine runner in the spine's order:
  - `special_reg`: the special_registrations row of the runner's (race_id, horse_id). A runner
    without one (not nominated, or nominated for another race) has `has_special_reg` 0 and every
    feature null; else 1.
  - `schedule`: the schedule row of the runner's meeting day (its race_date and venue), the same
    for every runner of the day; `has_schedule` 0 and every feature null without one.
  - `course_note`: the course of the runner's race is the jravan races' (venue, distance_m,
    surface, course_config); a course_notes row matches when its venue and distance_m are the
    race's and its track_code gives the race's surface and course_config through the races
    builder's own mapping (`jravan.races.SURFACES`, `INNER_TRACKS`, `OUTER_TRACKS`). Of the
    matching versions, the one with the latest `renovated_on` on or before the race_date applies:
    a version applies from its renovation date on, never before. None: `has_course_note` 0 and
    every feature null.
- Each block's build record lists its table (`processed/jravan/<table>.parquet`) among its inputs.
- "Describe": #895's frame dictionary is not on main yet, so the description checked here is each
  block's own `columns()` declaration, which the dictionary is built from: it names exactly the
  columns written, with kind, dtype (matching the file's type), a source naming the table and a
  rule.

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there), in 2024,
before the holdout; the tables are written directly in the notices schemas.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema

# isort: split
# (its own block: the modules this ticket creates or extends)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.jravan import notices

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

UTC = timezone.utc
YEAR = 2024
KEYS = ("race_id", "horse_id")
TABLES = {"special_reg": "special_registrations", "schedule": "schedule",
          "course_note": "course_notes"}  # fmt: skip
SPINE_HELD = {
    "special_reg": ("jurisdiction", "race_id", "race_date", "venue", "race_no", "horse_id"),
    "schedule": ("jurisdiction", "meeting_id", "race_date", "venue"),
    "course_note": ("jurisdiction", "venue"),
}
DTYPES = {
    "string": (pa.string(), pa.large_string()),
    "int64": (pa.int64(),),
    "float64": (pa.float64(),),
    "int8": (pa.int8(),),
    "date32": (pa.date32(),),
    "timestamp[us, UTC]": (pa.timestamp("us", tz="UTC"),),
}


def schema_of(block: str) -> pa.Schema:
    return {
        "special_reg": notices.SPECIAL_REGISTRATIONS_SCHEMA,
        "schedule": notices.SCHEDULE_SCHEMA,
        "course_note": notices.COURSE_NOTES_SCHEMA,
    }[block]


def features_of(block: str) -> list[str]:
    """The table columns a block carries, in schema order (unprefixed)."""
    return [c for c in schema_of(block).names if c not in SPINE_HELD[block]]


def jst_midnight(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, tzinfo=UTC) - timedelta(hours=9)


# ---------------------------------------------------------------------------------------------
# The synthetic store: races with their course, runners, and the three tables
# ---------------------------------------------------------------------------------------------

# (race, distance_m, surface, course_config)
RACES = (
    (Race("jra:2024-06-07:KYO:01", "10:05"), 1600, "turf", None),
    (Race("jra:2024-06-08:KYO:01", "10:05"), 1600, "turf", None),
    (Race("jra:2024-06-08:KYO:02", "10:35"), 1600, "turf", "outer"),
    (Race("jra:2024-06-08:KYO:03", "11:05"), 1800, "dirt", None),
    (Race("jra:2024-06-09:KYO:01", "10:05"), 1800, "dirt", None),
    (Race("jra:2024-06-09:KYO:11", "15:35"), 1600, "turf", None),
    (Race("jra:2024-06-08:TOK:10", "15:00"), 2000, "turf", None),
    (Race("jra:2024-06-08:TOK:11", "15:40"), 1800, "turf", None),
)
RUNNERS = (
    Runner("jra:2024-06-07:KYO:01", "2001000101", 1),
    Runner("jra:2024-06-07:KYO:01", "2001000102", 2),
    Runner("jra:2024-06-08:KYO:01", "2001000202", 2),
    Runner("jra:2024-06-08:KYO:01", "2001000201", 1),
    Runner("jra:2024-06-08:KYO:02", "2001000301", 1),
    Runner("jra:2024-06-08:KYO:02", "2001000302", 2),
    Runner("jra:2024-06-08:KYO:03", "2001000401", 1),
    Runner("jra:2024-06-09:KYO:01", "2001000501", 1),
    Runner("jra:2024-06-09:KYO:01", "2001000502", 2),
    Runner("jra:2024-06-09:KYO:11", "2020100006", 1),
    Runner("jra:2024-06-09:KYO:11", "2020100007", 2),
    Runner("jra:2024-06-08:TOK:10", "2019100004", 1),
    Runner("jra:2024-06-08:TOK:10", "2019100005", 2),
    Runner("jra:2024-06-08:TOK:11", "2019100003", 3),
    Runner("jra:2024-06-08:TOK:11", "2019100001", 1),
    Runner("jra:2024-06-08:TOK:11", "2019100002", 2),
)


def tk_row(race_id: str, horse_id: str, **values: object) -> dict:
    _, day, venue, race_no = race_id.split(":")
    return {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": date.fromisoformat(day),
        "venue": venue,
        "race_no": int(race_no),
        "horse_id": horse_id,
        **values,
    }


SPECIAL_REGISTRATIONS = [
    tk_row("jra:2024-06-08:TOK:11", "2019100001", seq_no=1, horse_name="架空馬一",
           trainer_code="01234", weight_carried_kg=57.5, exchange_code="0",
           special_race_no="0061", race_name="架空特別", grade_code="C", distance_m=1800,
           track_code="11", handicap_date=date(2024, 6, 3), registered_count=3, data_kubun="2",
           created_utc=jst_midnight(2024, 6, 3)),
    tk_row("jra:2024-06-08:TOK:11", "2019100003", seq_no=2, horse_name="架空馬三",
           trainer_code="05678", weight_carried_kg=54.0, exchange_code="2",
           special_race_no="0061", race_name="架空特別", grade_code="C", distance_m=1800,
           track_code="11", handicap_date=date(2024, 6, 3), registered_count=3, data_kubun="2",
           created_utc=jst_midnight(2024, 6, 3)),
    # nominated, not in the field
    tk_row("jra:2024-06-08:TOK:11", "2019100009", seq_no=3, horse_name="架空馬九",
           weight_carried_kg=55.0, data_kubun="2", created_utc=jst_midnight(2024, 6, 3)),
    # nominated for another race than the one it runs
    tk_row("jra:2024-06-08:TOK:12", "2019100004", seq_no=1, weight_carried_kg=56.0,
           data_kubun="1", created_utc=jst_midnight(2024, 5, 27)),
    tk_row("jra:2024-06-09:KYO:11", "2020100007", seq_no=1, horse_name="架空馬七",
           trainer_code="00999", weight_carried_kg=58.0, exchange_code="1",
           special_race_no="0070", race_name="架空杯", grade_code="B", distance_m=1600,
           track_code="17", registered_count=1, data_kubun="1",
           created_utc=jst_midnight(2024, 5, 27)),
]  # fmt: skip


def ys_row(meeting_id: str, slots: list[tuple], kubun: str, created: datetime) -> dict:
    _, day, venue = meeting_id.split(":")
    row: dict = {
        "jurisdiction": "jra",
        "meeting_id": meeting_id,
        "race_date": date.fromisoformat(day),
        "venue": venue,
        "data_kubun": kubun,
        "created_utc": created,
    }
    for k, (sp, name, grade, distance, track) in enumerate(slots, start=1):
        row |= {
            f"graded_{k}_special_race_no": sp,
            f"graded_{k}_race_name": name,
            f"graded_{k}_grade_code": grade,
            f"graded_{k}_distance_m": distance,
            f"graded_{k}_track_code": track,
        }
    return row


SCHEDULE = [
    ys_row("jra:2024-06-08:TOK", [("0061", "架空特別", "C", 1800, "11"),
                                  ("0062", "架空記念", "B", 2000, "11")],
           "2", jst_midnight(2024, 6, 3)),
    ys_row("jra:2024-06-08:KYO", [("0070", "架空ステークス", "A", 2200, "17")], "3",
           jst_midnight(2024, 6, 10)),
    ys_row("jra:2024-06-08:HSN", [("0080", "阪神架空", "G", 3000, "17")], "2",
           jst_midnight(2024, 6, 3)),
    # no row for 2024-06-07 KYO or 2024-06-09 KYO
]  # fmt: skip


def cs_row(venue: str, distance: int, track: str, renovated: date, text: str) -> dict:
    return {
        "jurisdiction": "jra",
        "venue": venue,
        "distance_m": distance,
        "track_code": track,
        "renovated_on": renovated,
        "text": text,
        "data_kubun": "1",
        "created_utc": jst_midnight(2012, 2, 28),
    }


# Track codes by the races builder's mapping: 17 and 11 turf (no course config), 18 turf outer,
# 24 dirt.
KYO_OLD = cs_row("KYO", 1600, "17", date(1999, 7, 17), "京都芝千六旧")
KYO_NEW = cs_row("KYO", 1600, "17", date(2024, 6, 8), "京都芝千六新")
KYO_OUTER = cs_row("KYO", 1600, "18", date(1999, 7, 17), "京都芝千六外")
KYO_DIRT = cs_row("KYO", 1800, "24", date(2024, 6, 9), "京都ダ千八")
TOK_2000 = cs_row("TOK", 2000, "11", date(2003, 4, 26), "東京芝二千")
TOK_DIRT = cs_row("TOK", 1800, "24", date(2003, 4, 26), "東京ダ千八")
COURSE_NOTES = [KYO_OLD, KYO_NEW, KYO_OUTER, KYO_DIRT, TOK_2000, TOK_DIRT]
# The version that applies to each race, worked out by hand.
NOTE_OF = {
    "jra:2024-06-07:KYO:01": KYO_OLD,  # the day before the renovation
    "jra:2024-06-08:KYO:01": KYO_NEW,  # on the renovation date
    "jra:2024-06-08:KYO:02": KYO_OUTER,  # the outer course, not the inner
    "jra:2024-06-08:KYO:03": None,  # dirt 1800 is renovated the next day: no version yet
    "jra:2024-06-09:KYO:01": KYO_DIRT,
    "jra:2024-06-09:KYO:11": KYO_NEW,
    "jra:2024-06-08:TOK:10": TOK_2000,
    "jra:2024-06-08:TOK:11": None,  # turf 1800: TOK has only a dirt 1800 note
}


def write_table(root: Path, name: str, schema: pa.Schema, rows: list[dict]) -> Path:
    path = root / "processed" / "jravan" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return path


def write_store(root: Path) -> None:
    folder = root / "processed" / "jravan"
    races = [
        fs.race_row(race) | {"distance_m": distance, "surface": surface, "course_config": config}
        for race, distance, surface, config in RACES
    ]
    fs._write_days(folder / "races.parquet", races, arrow_schema("races"))
    fs._write_days(
        folder / "runners.parquet", [fs.runner_row(r) for r in RUNNERS], arrow_schema("runners")
    )
    write_table(
        root, "special_registrations", notices.SPECIAL_REGISTRATIONS_SCHEMA, SPECIAL_REGISTRATIONS
    )
    write_table(root, "schedule", notices.SCHEDULE_SCHEMA, SCHEDULE)
    write_table(root, "course_notes", notices.COURSE_NOTES_SCHEMA, COURSE_NOTES)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    write_store(root)
    return root


def frame_root(data: Path) -> Path:
    return data / "processed" / "japan" / "frame"


def block_path(data: Path, block: str) -> Path:
    return frame_root(data) / "runners" / block / f"{YEAR}.parquet"


def block_rows(data: Path, block: str) -> list[dict]:
    return fs.plain_rows(pq.read_table(block_path(data, block)))


def spine_keys() -> list[tuple[str, str]]:
    rows = fs.expected_spine([r for r, *_ in RACES], RUNNERS, YEAR)
    return [(r["race_id"], r["horse_id"]) for r in rows]


def expected(block: str, source: dict | None) -> dict:
    """A runner's feature values and flag: the source row's columns, prefixed, or all null."""
    want = {f"{block}_{c}": None if source is None else source.get(c) for c in features_of(block)}
    want[f"has_{block}"] = 0 if source is None else 1
    return want


def check_block(data: Path, block: str, source_of) -> None:
    """The block's file: the spine's keys in order, each runner's values as `source_of` says, the
    avail all null while the rule is pending, and the table among the build record's inputs."""
    registered = frame_blocks.registry()[block]
    assert registered.panel == "runners", registered.panel
    assert registered.rule == block_rule(TABLES[block]), registered.rule
    rows = block_rows(data, block)
    assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys()
    for row in rows:
        want = expected(block, source_of(row["race_id"], row["horse_id"]))
        got = {k: row[k] for k in want}
        assert got == want, (block, row["race_id"], row["horse_id"])
        if registered.rule == "pending":
            assert row[f"{block}_avail_utc"] is None, row
    record = fs.read_json(frame_root(data) / "_build" / f"{block}-{YEAR}.json")
    assert f"processed/jravan/{TABLES[block]}.parquet" in record["inputs"], record["inputs"]
    assert record["rows"] == len(spine_keys())


# ---------------------------------------------------------------------------------------------
# DoD: the blocks join, with their creation stamps or renovation dates
# ---------------------------------------------------------------------------------------------


def test_a_course_note_applies_from_its_renovation_date(data: Path) -> None:
    build_year(YEAR, blocks=["course_note"])

    check_block(data, "course_note", lambda race_id, _horse: NOTE_OF[race_id])
    by_race = {}
    for row in block_rows(data, "course_note"):
        by_race.setdefault(row["race_id"], set()).add(
            (row["course_note_renovated_on"], row["course_note_text"], row["has_course_note"])
        )
    # By hand: every runner of a race shares its race's version.
    assert by_race == {
        "jra:2024-06-07:KYO:01": {(date(1999, 7, 17), "京都芝千六旧", 1)},
        "jra:2024-06-08:KYO:01": {(date(2024, 6, 8), "京都芝千六新", 1)},
        "jra:2024-06-08:KYO:02": {(date(1999, 7, 17), "京都芝千六外", 1)},
        "jra:2024-06-08:KYO:03": {(None, None, 0)},
        "jra:2024-06-09:KYO:01": {(date(2024, 6, 9), "京都ダ千八", 1)},
        "jra:2024-06-09:KYO:11": {(date(2024, 6, 8), "京都芝千六新", 1)},
        "jra:2024-06-08:TOK:10": {(date(2003, 4, 26), "東京芝二千", 1)},
        "jra:2024-06-08:TOK:11": {(None, None, 0)},
    }


def test_a_horse_not_nominated_has_has_zero(data: Path) -> None:
    build_year(YEAR, blocks=["special_reg", "schedule"])

    nominated = {(r["race_id"], r["horse_id"]): r for r in SPECIAL_REGISTRATIONS}
    check_block(data, "special_reg", lambda race_id, horse: nominated.get((race_id, horse)))
    flags = {(r["race_id"], r["horse_id"]): r["has_special_reg"] for r in block_rows(
        data, "special_reg")}  # fmt: skip
    # By hand: TOK:11's 1 and 3 and KYO 06-09 R11's 7 are nominated; 2019100004 was nominated
    # for TOK:12, not the race it runs; 2019100009 was nominated and does not run.
    assert {k for k, v in flags.items() if v == 1} == {
        ("jra:2024-06-08:TOK:11", "2019100001"),
        ("jra:2024-06-08:TOK:11", "2019100003"),
        ("jra:2024-06-09:KYO:11", "2020100007"),
    }
    assert set(flags.values()) == {0, 1}
    assert not any(k[1] == "2019100009" for k in flags)
    stamps = {k: r["special_reg_created_utc"] for r in block_rows(data, "special_reg")
              for k in [(r["race_id"], r["horse_id"])]}  # fmt: skip
    assert stamps[("jra:2024-06-08:TOK:11", "2019100001")] == jst_midnight(2024, 6, 3)
    assert stamps[("jra:2024-06-09:KYO:11", "2020100007")] == jst_midnight(2024, 5, 27)
    assert stamps[("jra:2024-06-08:TOK:10", "2019100004")] is None

    meetings = {r["meeting_id"]: r for r in SCHEDULE}
    check_block(data, "schedule", lambda race_id, _horse: meetings.get(race_id.rsplit(":", 1)[0]))
    days = {}
    for row in block_rows(data, "schedule"):
        days.setdefault(row["race_id"].rsplit(":", 1)[0], set()).add(
            (row["has_schedule"], row["schedule_graded_1_race_name"],
             row["schedule_graded_2_special_race_no"], row["schedule_created_utc"])
        )  # fmt: skip
    # By hand: one value per meeting day; no YS row for KYO on 06-07 and 06-09.
    assert days == {
        "jra:2024-06-07:KYO": {(0, None, None, None)},
        "jra:2024-06-08:KYO": {(1, "架空ステークス", None, jst_midnight(2024, 6, 10))},
        "jra:2024-06-08:TOK": {(1, "架空特別", "0062", jst_midnight(2024, 6, 3))},
        "jra:2024-06-09:KYO": {(0, None, None, None)},
    }


# ---------------------------------------------------------------------------------------------
# DoD (the dictionary): every column a block builds is declared, with its kind and dtype
# ---------------------------------------------------------------------------------------------


def plain_type(kind: pa.DataType) -> pa.DataType:
    return pa.string() if kind == pa.large_string() else kind


def test_describe_covers_every_built_column(data: Path) -> None:
    build_year(YEAR, blocks=list(TABLES))

    registry = frame_blocks.registry()
    assert set(TABLES) <= set(registry), list(registry)
    pinned = {
        "special_reg": ("special_reg_seq_no", "special_reg_weight_carried_kg",
                        "special_reg_trainer_code", "special_reg_created_utc"),
        "schedule": ("schedule_graded_1_race_name", "schedule_graded_3_distance_m",
                     "schedule_created_utc"),
        "course_note": ("course_note_text", "course_note_renovated_on",
                        "course_note_track_code"),
    }  # fmt: skip
    for block, table in TABLES.items():
        registered = registry[block]
        assert registered.panel == "runners", block
        assert "jravan" in registered.sources, (block, registered.sources)
        assert registered.rule == block_rule(table), (block, registered.rule)

        declared = registered.columns()
        schema = pq.read_schema(block_path(data, block))
        names = [c.name for c in declared]
        assert names == schema.names, block
        features = [f"{block}_{c}" for c in features_of(block)]
        assert names == [*KEYS, *features, f"{block}_avail_utc", f"has_{block}"], block
        assert set(pinned[block]) <= set(features), block

        table_schema = schema_of(block)
        for column in declared:
            kinds = {"race_id": "key", "horse_id": "key", f"{block}_avail_utc": "avail",
                     f"has_{block}": "has"}  # fmt: skip
            assert column.kind == kinds.get(column.name, "feature"), (block, column.name)
            assert column.dtype in DTYPES, (block, column.name, column.dtype)
            written = schema.field(column.name).type
            assert written in DTYPES[column.dtype], (block, column.name, column.dtype, written)
            if column.kind == "feature":
                source = table_schema.field(column.name.removeprefix(f"{block}_")).type
                assert plain_type(written) == plain_type(source), (block, column.name)
            if column.kind == "avail":
                assert column.dtype == "timestamp[us, UTC]", (block, column.name)
            if column.kind == "has":
                assert column.dtype == "int8", (block, column.name)
            if column.kind != "key":
                assert table in column.source, (block, column.name, column.source)
                assert column.rule.strip(), (block, column.name)
