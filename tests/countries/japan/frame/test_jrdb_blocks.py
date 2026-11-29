"""Ticket #903: the JRDB pre-race, workout and post-race blocks of the master frame.

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.frame.blocks.jrdb`:

- `BLOCKS` holds seven `runners` blocks, keyed (race_id, horse_id) like the spine:
  - `jrdb_kyi`, `jrdb_cyb`, `jrdb_joa`: the `kyi_*`, `cyb_*`, `joa_*` columns of
    `processed/jra/jrdb_pre_race.parquet` renamed `jrdb_kyi_*` etc. (kind "feature"), then
    `jrdb_<fam>_avail_utc` (kind "avail") and `has_jrdb_<fam>` (kind "has"). Rule "avail" (the
    jrdb_pre_race rule): known from 00:00 Asia/Tokyo of race_date.
  - `jrdb_tyb`: the `tyb_*` columns renamed `jrdb_tyb_*`, `tyb_fetched_utc` included (as
    `jrdb_tyb_fetched_utc`, the raw fetch time), `jrdb_tyb_avail_utc` and `has_jrdb_tyb`. Rule
    "pending" (availability.yaml keeps tyb_ a label prefix). Its avail is `tyb_fetched_utc` where
    the fetch was live, strictly before the race's `post_utc` (the spine's); a fetch at or after
    post (a year pack, a late backfill), a null fetch time or a race without a post time gives a
    null avail (the owner's answer on epic #892, 2026-11-30; the orchestrator's Ruling).
  - `jrdb_cha`: the workout columns of `processed/jra/jrdb_workouts.parquet` (every column but
    jurisdiction, race_id, race_date, horse_no, horse_id) renamed `jrdb_cha_*`, then
    `jrdb_cha_avail_utc` and `has_jrdb_cha`. Rule "avail": known from (D-1) 20:00 Asia/Tokyo
    (`handicap.workouts.published_at`).
  - `y_jrdb_sed`, `y_jrdb_skb`: the `sed_*` and `skb_*` columns of
    `processed/jra/jrdb_post_race.parquet` renamed `y_jrdb_sed_*`, `y_jrdb_skb_*` (kind "label"),
    and the block's one `y_has_...` flag (kind "has"). Rule "label"; no avail column.
- Each block joins its source to the spine on (race_id, horse_no), never on horse_id (the JRDB
  rows here carry horse_ids unlike the spine's), and holds exactly the spine's rows. `has_` is 1
  when the family supplied the runner: the table has the runner's row and the family's columns
  are not all null (a family not delivered has all-null columns, `jrdb/tables.py`); else 0, with
  null values. A repeated (race_id, horse_no) in a source is a ValueError.
- The declared columns follow the source file's schema at run time: a family column added to the
  table appears, one dropped goes, with no code change. The registry loads without the JRDB files.
- Every year is built: a year without JRDB rows (before 2010) gives has_ 0 throughout.
- The sources are read so that no holdout day's row group is read (`spec.read_year` /
  `read_store_table`, D14).

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there). Expected
values are worked out here from the fixture rows and zoneinfo, never from the code under test.
D21: JRDB is private; nothing here is a JRDB layout or figure.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.store import schemas
from horsetrack.core.store import tables as store_tables
from horsetrack.core.store.asof import load_availability
from horsetrack.countries.japan.handicap.workouts import STORED_SCHEMA as WORKOUTS_SCHEMA

# isort: split
# (its own block: the frame package and the module this ticket creates)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import jrdb as jrdb_blocks
from horsetrack.countries.japan.frame.blocks import spine as spine_block
from horsetrack.countries.japan.frame.build import build_year

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
PRE_FAMILIES = ("kyi", "cyb", "joa")  # the avail families of jrdb_pre_race
PRE_TABLES = ("kyi", "cyb", "joa", "tyb")
LABEL_FAMILIES = ("sed", "skb")
BLOCK_NAMES = (
    "jrdb_kyi",
    "jrdb_cyb",
    "jrdb_joa",
    "jrdb_tyb",
    "jrdb_cha",
    "y_jrdb_sed",
    "y_jrdb_skb",
)
WORKOUT_KEYS = ("jurisdiction", "race_id", "race_date", "horse_no", "horse_id")
PRE, POST, WORKOUTS = "jrdb_pre_race", "jrdb_post_race", "jrdb_workouts"
PAD_DAY = date(2011, 12, 25)
PAD_ROWS = 40
PAD_CHARS = 3000

# ---------------------------------------------------------------------------------------------
# The synthetic stores
# ---------------------------------------------------------------------------------------------

R1 = "jra:2010-01-05:NAK:01"  # posts 10:05 JST = 01:05Z
R2 = "jra:2010-01-05:NAK:11"  # posts 15:25 JST = 06:25Z
R3 = "jra:2010-01-05:KYO:03"  # no post time
RH = "jra:2010-01-10:KYO:05"  # the holdout test's held day
R4 = "jra:2010-02-14:TOK:11"  # posts 15:40 JST = 06:40Z
R0 = "jra:2003-11-01:TOK:05"  # before JRDB's rows begin
ORPHAN = "jra:2010-01-05:NAK:12"  # in the JRDB tables only, never in the spine

RACES = (
    Race(R1, "10:05"),
    Race(R2, "15:25"),
    Race(R3, None),
    Race(RH, "11:30"),
    Race(R4, "15:40"),
    Race(R0, "12:10"),
)
RUNNERS = (
    Runner(R1, "2005100103", 3),
    Runner(R1, "2005100101", 1),
    Runner(R1, "2005100199", None),  # undrawn: JRDB never lists it
    Runner(R1, "2005100102", 2),
    Runner(R2, "2005101104", 4),
    Runner(R2, "2005101101", 1),
    Runner(R2, "2005101102", 2),
    Runner(R3, "2005300302", 2),
    Runner(R3, "2005300301", 1),
    Runner(RH, "2005500501", 1),
    Runner(RH, "2005500502", 2),
    Runner(R4, "2005401103", 3),
    Runner(R4, "2005401101", 1),
    Runner(R4, "2005401102", 2),
    Runner(R0, "2000100501", 1),
    Runner(R0, "2000100502", 2),
)


@dataclass(frozen=True)
class Pre:
    """A jrdb_pre_race row: the families that printed it and TYB's fetch time (ISO, UTC)."""

    race_id: str
    horse_no: int
    families: frozenset[str]
    fetched: str | None = None


def pre(race_id: str, horse_no: int, families: str, fetched: str | None = None) -> Pre:
    return Pre(race_id, horse_no, frozenset(families.split()), fetched)


ALL = "kyi cyb joa tyb"
PRE_ROWS = (
    pre(R1, 1, ALL, "2010-01-05T00:30:00Z"),  # live: before the 01:05Z post
    pre(R1, 2, "kyi cyb tyb", "2010-01-05T01:05:00Z"),  # fetched at post: not live
    pre(R2, 1, ALL, "2010-01-05T05:00:00Z"),  # live: before the 06:25Z post
    pre(R2, 2, "kyi"),  # KYI only
    pre(R2, 4, ALL, "2010-01-05T12:00:00Z"),  # a late backfill, after post
    pre(R3, 1, "kyi tyb", "2010-01-04T23:00:00Z"),  # the race has no post time
    pre(R3, 2, "cyb joa tyb", None),  # TYB printed it, no fetch time recorded
    pre(RH, 1, ALL, "2010-01-10T01:00:00Z"),
    pre(RH, 2, ALL, "2010-01-10T01:00:00Z"),
    pre(R4, 1, ALL, "2011-03-01T00:00:00Z"),  # a year pack's member: fetched long after
    pre(R4, 2, ALL, "2010-02-14T03:15:00Z"),  # live
    pre(ORPHAN, 1, ALL, "2010-01-05T02:00:00Z"),
)
# (race_id, horse_no) of the jrdb_workouts rows
WORKOUT_ROWS = ((R1, 1), (R1, 3), (R2, 2), (R3, 1), (RH, 1), (R4, 1), (R4, 3), (ORPHAN, 1))
# (race_id, horse_no, families) of the jrdb_post_race rows
POST_ROWS = (
    (R1, 1, frozenset({"sed", "skb"})),
    (R1, 2, frozenset({"sed"})),
    (R2, 1, frozenset({"sed", "skb"})),
    (R2, 4, frozenset({"skb"})),
    (R3, 1, frozenset({"sed", "skb"})),
    (RH, 2, frozenset({"sed", "skb"})),
    (R4, 1, frozenset({"sed", "skb"})),
    (R4, 2, frozenset({"sed", "skb"})),
    (R4, 3, frozenset({"sed"})),
    (ORPHAN, 1, frozenset({"sed", "skb"})),
)

PRE_FIELDS = (
    ("kyi_idm", pa.float64()),
    ("kyi_style", pa.string()),
    ("cyb_course_wood", pa.float64()),
    ("cyb_grade", pa.string()),
    ("joa_cid", pa.float64()),
    ("joa_mark_date", pa.date32()),
    ("tyb_paddock_index", pa.float64()),
    ("tyb_weight_kg", pa.float64()),
    ("tyb_fetched_utc", pa.timestamp("us", tz="UTC")),
)
POST_FIELDS = (
    ("sed_finish", pa.float64()),
    ("sed_time_s", pa.float64()),
    ("sed_pace", pa.string()),
    ("skb_comment_code", pa.string()),
    ("skb_flag", pa.float64()),
)
# describe test: one column added per family, one dropped
PRE_FIELDS_NEXT = tuple(f for f in PRE_FIELDS if f[0] != "kyi_style") + (
    ("kyi_new_index", pa.float64()),
    ("cyb_new_flag", pa.string()),
    ("joa_new_rank", pa.float64()),
    ("tyb_new_reading", pa.float64()),
)
POST_FIELDS_NEXT = tuple(f for f in POST_FIELDS if f[0] != "sed_pace") + (
    ("sed_new_margin", pa.float64()),
    ("skb_new_code", pa.string()),
)
WORKOUT_FIELDS = tuple((f.name, f.type) for f in WORKOUTS_SCHEMA)
WORKOUT_FIELDS_NEXT = tuple(f for f in WORKOUT_FIELDS if f[0] != "partner") + (
    ("lap_count", pa.int64()),
)


def key_fields(table: str) -> list[tuple[str, pa.DataType]]:
    """The store's key columns of a JRDB table, in their declared types."""
    return [(c, store_tables.ARROW_TYPES[k]) for c, k in schemas.TABLES[table].columns.items()]


def day_of(race_id: str) -> date:
    return fs.day_of(race_id)


def value(column: str, kind: pa.DataType, race_id: str, horse_no: int) -> object:
    """The fixture's value of `column` for a runner: distinct per column, race and horse."""
    race_no, day = fs.race_no_of(race_id), day_of(race_id)
    salt = zlib.crc32(column.encode()) % 9973
    if pa.types.is_floating(kind):
        return float(salt * 1000 + race_no * 100 + horse_no * 7) + day.month / 4
    if pa.types.is_integer(kind):
        return race_no * 10 + horse_no + salt
    if pa.types.is_date(kind):
        return day - timedelta(days=horse_no * 3 + salt % 5)
    return f"{column}:{fs.venue_of(race_id)}:{race_no}:{horse_no}"


def utc(text: str | None) -> datetime | None:
    return None if text is None else fs.utc(text)


def jrdb_keys(table: str, race_id: str, horse_no: int) -> dict:
    """The key columns of a JRDB row; its horse_id is unlike the spine's (join on horse_no)."""
    row = {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": day_of(race_id),
        "horse_no": horse_no,
        "horse_id": f"NK{fs.race_no_of(race_id):02d}{horse_no:02d}{day_of(race_id):%m%d}",
    }
    if table != WORKOUTS:
        row |= {
            "race_key": f"RK{fs.venue_of(race_id)}{fs.race_no_of(race_id):02d}",
            "jrdb_horse_id": f"J{horse_no:07d}",
            "matched_by": "race_no",
        }
    return row


def pre_row(row: Pre, fields: tuple) -> dict:
    out = jrdb_keys(PRE, row.race_id, row.horse_no)
    for name, kind in fields:
        family = name.split("_", 1)[0]
        if name == "tyb_fetched_utc":
            out[name] = utc(row.fetched) if "tyb" in row.families else None
        elif family in row.families:
            out[name] = value(name, kind, row.race_id, row.horse_no)
        else:
            out[name] = None
    return out


def post_row(race_id: str, horse_no: int, families: frozenset[str], fields: tuple) -> dict:
    out = jrdb_keys(POST, race_id, horse_no)
    for name, kind in fields:
        family = name.split("_", 1)[0]
        out[name] = value(name, kind, race_id, horse_no) if family in families else None
    return out


def workout_row(race_id: str, horse_no: int, fields: tuple) -> dict:
    out = jrdb_keys(WORKOUTS, race_id, horse_no)
    for name, kind in fields:
        if name not in WORKOUT_KEYS:
            out[name] = value(name, kind, race_id, horse_no)
    return out


def pad_rows(table: str, schema: pa.Schema) -> list[dict]:
    """A padding day at the end of the file: long strings, so the footer's tail read does not
    reach the days before it."""
    rows = []
    for k in range(PAD_ROWS):
        race_id = f"jra:{PAD_DAY.isoformat()}:SAP:{k + 1:02d}"
        row = jrdb_keys(table, race_id, 1)
        for name in schema.names:
            kind = schema.field(name).type
            if name not in row:
                row[name] = None
            if pa.types.is_string(kind) and name not in ("race_id", "jurisdiction"):
                row[name] = f"{k:04d}" + "P" * PAD_CHARS
        rows.append(row)
    return rows


def write_days(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    """One row group per race day (days ascending, each day's rows in the order given),
    uncompressed, no dictionaries, with race_date statistics: the store's layout (#502)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    with pq.ParquetWriter(path, schema, compression="none", use_dictionary=False) as writer:
        for day in sorted({r["race_date"] for r in rows}):
            part = table.filter(ds.field("race_date") == pa.scalar(day, pa.date32()))
            writer.write_table(part, row_group_size=part.num_rows)


def jra_dir(data: Path) -> Path:
    return data / "processed" / "jra"


def write_jrdb(
    data: Path,
    *,
    pre_fields: tuple = PRE_FIELDS,
    post_fields: tuple = POST_FIELDS,
    workout_fields: tuple = WORKOUT_FIELDS,
    pre_rows: tuple[Pre, ...] = PRE_ROWS,
    workout_rows: tuple = WORKOUT_ROWS,
    post_rows: tuple = POST_ROWS,
) -> Path:
    """The three JRDB tables under processed/jra, rows within a day in reverse order (so a
    positional join cannot pass), plus a padding day; returns their folder."""
    folder = jra_dir(data)
    pre_schema = pa.schema(key_fields(PRE) + list(pre_fields))
    post_schema = pa.schema(key_fields(POST) + list(post_fields))
    workout_schema = pa.schema(list(workout_fields))
    write_days(
        folder / f"{PRE}.parquet",
        [pre_row(r, pre_fields) for r in reversed(pre_rows)] + pad_rows(PRE, pre_schema),
        pre_schema,
    )
    write_days(
        folder / f"{POST}.parquet",
        [post_row(r, h, f, post_fields) for r, h, f in reversed(post_rows)]
        + pad_rows(POST, post_schema),
        post_schema,
    )
    write_days(
        folder / f"{WORKOUTS}.parquet",
        [workout_row(r, h, workout_fields) for r, h in reversed(workout_rows)]
        + pad_rows(WORKOUTS, workout_schema),
        workout_schema,
    )
    return folder


# ---------------------------------------------------------------------------------------------
# Expected values, worked out here
# ---------------------------------------------------------------------------------------------


def midnight_jst(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), tzinfo=fs.TOKYO).astimezone(timezone.utc)


def eve_20_jst(day: date) -> datetime:
    return datetime.combine(day - timedelta(days=1), time(20, 0), tzinfo=fs.TOKYO).astimezone(
        timezone.utc
    )


def feature_names(fields: tuple, family: str) -> list[tuple[str, str, pa.DataType]]:
    """(block column, table column, type) of a pre-race family's columns."""
    return [(f"jrdb_{n}", n, k) for n, k in fields if n.startswith(f"{family}_")]


def label_names(fields: tuple, family: str) -> list[tuple[str, str, pa.DataType]]:
    return [(f"y_jrdb_{n}", n, k) for n, k in fields if n.startswith(f"{family}_")]


def cha_names(fields: tuple) -> list[tuple[str, str, pa.DataType]]:
    return [(f"jrdb_cha_{n}", n, k) for n, k in fields if n not in WORKOUT_KEYS]


def spine_rows(year: int, held: frozenset[date] = frozenset()) -> list[dict]:
    return fs.expected_spine(RACES, RUNNERS, year, held=held)


def expected_pre(
    family: str, year: int, fields: tuple = PRE_FIELDS, pre_rows: tuple[Pre, ...] = PRE_ROWS
) -> list[dict]:
    """Per spine row: the family's renamed values (null when it did not print the runner) and
    has_jrdb_<family>."""
    by_key = {(r.race_id, r.horse_no): r for r in pre_rows}
    out = []
    for s in spine_rows(year):
        src = by_key.get((s["race_id"], s["horse_no"]))
        present = src is not None and family in src.families
        row = {k: s[k] for k in KEYS}
        for name, column, kind in feature_names(fields, family):
            if not present:
                row[name] = None
            elif column == "tyb_fetched_utc":
                row[name] = utc(src.fetched)
            else:
                row[name] = value(column, kind, src.race_id, src.horse_no)
        row[f"has_jrdb_{family}"] = int(present)
        out.append(row)
    return out


def expected_cha(year: int, fields: tuple = WORKOUT_FIELDS) -> list[dict]:
    present_keys = set(WORKOUT_ROWS)
    out = []
    for s in spine_rows(year):
        present = (s["race_id"], s["horse_no"]) in present_keys
        row = {k: s[k] for k in KEYS}
        for name, column, kind in cha_names(fields):
            row[name] = value(column, kind, s["race_id"], s["horse_no"]) if present else None
        row["has_jrdb_cha"] = int(present)
        out.append(row)
    return out


def expected_label(family: str, year: int, fields: tuple = POST_FIELDS) -> list[dict]:
    """Per spine row: the y_jrdb_<family>_* values and whether the family printed the runner."""
    by_key = {(r, h): f for r, h, f in POST_ROWS}
    out = []
    for s in spine_rows(year):
        families = by_key.get((s["race_id"], s["horse_no"]), frozenset())
        present = family in families
        row = {k: s[k] for k in KEYS}
        for name, column, kind in label_names(fields, family):
            row[name] = value(column, kind, s["race_id"], s["horse_no"]) if present else None
        row["_present"] = int(present)
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------
# Fixtures and readers
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


@pytest.fixture
def only_jrdb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame's blocks package discovering only the spine and the JRDB module (symlinks), so
    other tickets' block modules never run here."""
    folder = tmp_path / "blocks"
    folder.mkdir()
    for module in (spine_block, jrdb_blocks):
        (folder / Path(module.__file__).name).symlink_to(Path(module.__file__).resolve())
    monkeypatch.setattr(frame_blocks, "__path__", [str(folder)])


@pytest.fixture
def stores(data: Path) -> Path:
    fs.write_store(data, RACES, RUNNERS)
    return write_jrdb(data)


def blocks() -> dict[str, object]:
    return {b.name: b for b in jrdb_blocks.BLOCKS}


def declared(name: str) -> dict[str, object]:
    """The block's declared columns by name, in order."""
    return {c.name: c for c in blocks()[name].columns()}


def out_file(data: Path, block: str, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / block / f"{year}.parquet"


def read_rows(data: Path, block: str, year: int) -> list[dict]:
    return fs.plain_rows(pq.read_table(out_file(data, block, year)))


def select(rows: list[dict], names: list[str]) -> list[dict]:
    return [{n: r[n] for n in names} for r in rows]


def kinds(name: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for column in blocks()[name].columns():
        out.setdefault(column.kind, []).append(column.name)
    return out


def label_flag(name: str) -> str:
    flags = kinds(name).get("has", [])
    assert len(flags) == 1, f"{name}: one y_has_ flag, got {flags}"
    return flags[0]


# ---------------------------------------------------------------------------------------------
# DoD: each JRDB family is its own block, its columns prefixed, joined on (race_id, horse_no)
# ---------------------------------------------------------------------------------------------


def test_family_columns_are_prefixed_and_join_on_race_and_horse_no(
    data: Path, stores: Path, only_jrdb: None
) -> None:
    assert set(BLOCK_NAMES) <= set(blocks()), f"blocks: {list(blocks())}"
    for name in BLOCK_NAMES:
        block = blocks()[name]
        assert block.panel == "runners" and tuple(block.key) == KEYS, name
        assert list(declared(name))[:2] == list(KEYS), f"{name}: keys first"
        assert {declared(name)[k].kind for k in KEYS} == {"key"}, name

    report = build_year(2010, blocks=list(BLOCK_NAMES))
    spine = spine_rows(2010)
    assert len(spine) == 14 and report.rows["spine"] == len(spine)

    for family in PRE_TABLES:
        name = f"jrdb_{family}"
        features = [n for n, _, _ in feature_names(PRE_FIELDS, family)]
        assert set(kinds(name)["feature"]) == set(features), name
        assert set(declared(name)) == {
            *KEYS,
            *features,
            f"jrdb_{family}_avail_utc",
            f"has_jrdb_{family}",
        }, name
        assert kinds(name)["avail"] == [f"jrdb_{family}_avail_utc"], name
        assert kinds(name)["has"] == [f"has_jrdb_{family}"], name
        assert pq.read_schema(out_file(data, name, 2010)).names == list(declared(name)), name
        rows = read_rows(data, name, 2010)
        want = expected_pre(family, 2010)
        assert select(rows, list(want[0])) == want, name

    cha = [n for n, _, _ in cha_names(WORKOUT_FIELDS)]
    assert set(declared("jrdb_cha")) == {*KEYS, *cha, "jrdb_cha_avail_utc", "has_jrdb_cha"}
    assert set(kinds("jrdb_cha")["feature"]) == set(cha)
    want = expected_cha(2010)
    assert select(read_rows(data, "jrdb_cha", 2010), list(want[0])) == want

    for name in BLOCK_NAMES:
        rows = read_rows(data, name, 2010)
        assert [tuple(r[k] for k in KEYS) for r in rows] == [
            tuple(s[k] for k in KEYS) for s in spine
        ], f"{name}: not the spine's rows in the spine's order"
        assert not any(r["race_id"] == ORPHAN for r in rows), name


# ---------------------------------------------------------------------------------------------
# DoD: each block carries its availability
# ---------------------------------------------------------------------------------------------


def test_kyi_cyb_joa_open_at_race_day_midnight_jst(
    data: Path, stores: Path, only_jrdb: None
) -> None:
    build_year(2010, blocks=[f"jrdb_{f}" for f in PRE_FAMILIES])
    spine = spine_rows(2010)
    for family in PRE_FAMILIES:
        name = f"jrdb_{family}"
        assert blocks()[name].rule == "avail", name
        avail = f"jrdb_{family}_avail_utc"
        kind = pq.read_schema(out_file(data, name, 2010)).field(avail).type
        assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (name, kind)
        rows = read_rows(data, name, 2010)
        supplied = [
            (s, r) for s, r in zip(spine, rows, strict=True) if r[f"has_jrdb_{family}"] == 1
        ]
        assert len({s["race_date"] for s, _ in supplied}) == 3, f"{name}: three race days"
        for s, r in supplied:
            assert r[avail] == midnight_jst(s["race_date"]), (name, s["race_id"], s["horse_no"])
    # by hand: 2010-01-05 00:00 JST is 2010-01-04T15:00Z
    rows = read_rows(data, "jrdb_kyi", 2010)
    first = next(
        r for r, s in zip(rows, spine, strict=True) if (s["race_id"], s["horse_no"]) == (R1, 1)
    )
    assert first["jrdb_kyi_avail_utc"] == fs.utc("2010-01-04T15:00:00Z")


# (race_id, horse_no) -> the TYB avail by the owner's answer: the fetch time when strictly
# before post, else null
TYB_AVAIL = {
    (R1, 1): "2010-01-05T00:30:00Z",  # live
    (R1, 2): None,  # fetched at post
    (R1, 3): None,  # no row
    (R1, None): None,  # undrawn
    (R2, 1): "2010-01-05T05:00:00Z",  # live
    (R2, 2): None,  # TYB did not print it
    (R2, 4): None,  # late backfill
    (R3, 1): None,  # the race has no post time
    (R3, 2): None,  # no fetch time
    (RH, 1): "2010-01-10T01:00:00Z",  # live (02:30Z post)
    (RH, 2): "2010-01-10T01:00:00Z",
    (R4, 1): None,  # year pack
    (R4, 2): "2010-02-14T03:15:00Z",  # live
    (R4, 3): None,  # no row
}


def test_tyb_is_a_pending_block_with_null_avail(data: Path, stores: Path, only_jrdb: None) -> None:
    # availability.yaml keeps tyb_ a label prefix of jrdb_pre_race: no owner rule for TYB yet
    assert load_availability("japan")[PRE].is_label("tyb_paddock_index")
    assert blocks()["jrdb_tyb"].rule == "pending"
    for family in PRE_FAMILIES:
        assert not [c for c in declared(f"jrdb_{family}") if "tyb" in c], family
    assert "jrdb_tyb_fetched_utc" in declared("jrdb_tyb")
    assert declared("jrdb_tyb")["jrdb_tyb_avail_utc"].kind == "avail"
    assert declared("jrdb_tyb")["has_jrdb_tyb"].kind == "has"

    build_year(2010, blocks=["jrdb_tyb"])
    spine = spine_rows(2010)
    rows = read_rows(data, "jrdb_tyb", 2010)
    assert len(rows) == len(spine) == len(TYB_AVAIL)
    got = {
        (s["race_id"], s["horse_no"]): r["jrdb_tyb_avail_utc"]
        for s, r in zip(spine, rows, strict=True)
    }
    assert got == {k: utc(v) for k, v in TYB_AVAIL.items()}
    # the raw fetch time stays a column, year packs and late fetches included
    fetched = {
        (s["race_id"], s["horse_no"]): r["jrdb_tyb_fetched_utc"]
        for s, r in zip(spine, rows, strict=True)
    }
    assert fetched[(R4, 1)] == fs.utc("2011-03-01T00:00:00Z")
    assert fetched[(R2, 4)] == fs.utc("2010-01-05T12:00:00Z")
    assert fetched[(R3, 2)] is None
    want = expected_pre("tyb", 2010)
    assert select(rows, list(want[0])) == want


def test_cha_opens_the_eve_at_20_jst(data: Path, stores: Path, only_jrdb: None) -> None:
    assert blocks()["jrdb_cha"].rule == "avail"
    assert eve_20_jst(date(2010, 1, 5)) == fs.utc("2010-01-04T11:00:00Z")  # the ticket's case
    build_year(2010, blocks=["jrdb_cha"])
    spine = spine_rows(2010)
    rows = read_rows(data, "jrdb_cha", 2010)
    kind = pq.read_schema(out_file(data, "jrdb_cha", 2010)).field("jrdb_cha_avail_utc").type
    assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), kind
    supplied = [(s, r) for s, r in zip(spine, rows, strict=True) if r["has_jrdb_cha"] == 1]
    assert {(s["race_id"], s["horse_no"]) for s, _ in supplied} == {
        k for k in WORKOUT_ROWS if k[0] != ORPHAN
    }
    for s, r in supplied:
        assert r["jrdb_cha_avail_utc"] == eve_20_jst(s["race_date"]), (s["race_id"], s["horse_no"])
    by_key = {(s["race_id"], s["horse_no"]): r for s, r in zip(spine, rows, strict=True)}
    assert by_key[(R1, 1)]["jrdb_cha_avail_utc"] == fs.utc("2010-01-04T11:00:00Z")
    assert by_key[(R4, 3)]["jrdb_cha_avail_utc"] == fs.utc("2010-02-13T11:00:00Z")


# ---------------------------------------------------------------------------------------------
# DoD: SED and SKB are labels
# ---------------------------------------------------------------------------------------------


def test_sed_and_skb_are_y_labels(data: Path, stores: Path, only_jrdb: None) -> None:
    build_year(2010, blocks=["y_jrdb_sed", "y_jrdb_skb"])
    for family in LABEL_FAMILIES:
        name = f"y_jrdb_{family}"
        block = blocks()[name]
        assert block.rule == "label", name
        by_kind = kinds(name)
        assert "avail" not in by_kind and "feature" not in by_kind, (name, by_kind)
        labels = [n for n, _, _ in label_names(POST_FIELDS, family)]
        assert set(by_kind["label"]) == set(labels), name
        flag = label_flag(name)
        assert flag.startswith("y_has_") and flag.endswith(f"jrdb_{family}"), flag
        assert set(declared(name)) == {*KEYS, *labels, flag}, name
        assert all(c.startswith("y_") for c in declared(name) if c not in KEYS), name
        rows = read_rows(data, name, 2010)
        want = expected_label(family, 2010)
        got = [{**{n: r[n] for n in [*KEYS, *labels]}, "_present": r[flag]} for r in rows]
        assert got == want, name
    # no post-race value is a feature of any JRDB block
    for name in BLOCK_NAMES:
        for column in blocks()[name].columns():
            if "sed_" in column.name or "skb_" in column.name:
                assert column.kind == "label" and column.name.startswith("y_"), column.name


# ---------------------------------------------------------------------------------------------
# Missing data: has_ 0 where JRDB lacks the runner, and in years without JRDB rows
# ---------------------------------------------------------------------------------------------


def has_flags(data: Path, year: int) -> dict[str, dict[tuple, int]]:
    spine = spine_rows(year)
    out = {}
    for name in BLOCK_NAMES:
        flag = label_flag(name) if name.startswith("y_") else f"has_{name}"
        rows = read_rows(data, name, year)
        out[name] = {
            (s["race_id"], s["horse_no"]): r[flag] for s, r in zip(spine, rows, strict=True)
        }
    return out


def test_a_runner_jrdb_lacks_has_zero_flags(data: Path, stores: Path, only_jrdb: None) -> None:
    build_year(2010, blocks=list(BLOCK_NAMES))
    flags = has_flags(data, 2010)
    pre_by_key = {(r.race_id, r.horse_no): r.families for r in PRE_ROWS}
    post = {(r, h): f for r, h, f in POST_ROWS}
    for key in flags["jrdb_kyi"]:
        for family in PRE_TABLES:
            assert flags[f"jrdb_{family}"][key] == int(family in pre_by_key.get(key, ())), (
                family,
                key,
            )
        assert flags["jrdb_cha"][key] == int(key in WORKOUT_ROWS), key
        for family in LABEL_FAMILIES:
            assert flags[f"y_jrdb_{family}"][key] == int(family in post.get(key, ())), key
    # by hand: the undrawn runner and R4's no. 3 are in no pre-race row
    for key in ((R1, None), (R4, 3)):
        assert [flags[f"jrdb_{f}"][key] for f in PRE_TABLES] == [0, 0, 0, 0], key
    # R2's no. 2 is in the table from KYI alone: CYB, JOA and TYB did not supply it
    assert [flags[f"jrdb_{f}"][(R2, 2)] for f in PRE_TABLES] == [1, 0, 0, 0]
    assert flags["jrdb_cha"][(R1, None)] == 0 and flags["jrdb_cha"][(R1, 3)] == 1
    for name in BLOCK_NAMES:
        kind = pq.read_schema(out_file(data, name, 2010)).field(
            label_flag(name) if name.startswith("y_") else f"has_{name}"
        )
        assert kind.type == pa.int8(), (name, kind.type)
    # a runner a family lacks has null values in that family's columns
    rows = read_rows(data, "jrdb_joa", 2010)
    spine = spine_rows(2010)
    lacking = [
        r for s, r in zip(spine, rows, strict=True) if (s["race_id"], s["horse_no"]) == (R2, 2)
    ]
    assert lacking[0]["jrdb_joa_cid"] is None and lacking[0]["jrdb_joa_mark_date"] is None


def test_a_year_without_jrdb_rows_is_built_with_has_zero(
    data: Path, stores: Path, only_jrdb: None
) -> None:
    report = build_year(2003, blocks=list(BLOCK_NAMES))
    spine = spine_rows(2003)
    assert len(spine) == 2 and report.rows["spine"] == 2
    for name in BLOCK_NAMES:
        assert report.rows.get(name) == 2, f"{name} is built for 2003: {report.rows}"
        rows = read_rows(data, name, 2003)
        flag = label_flag(name) if name.startswith("y_") else f"has_{name}"
        assert [r[flag] for r in rows] == [0, 0], name
        values = kinds(name).get("feature", []) + kinds(name).get("label", [])
        assert values and all(r[c] is None for r in rows for c in values), name


def test_the_registry_loads_without_the_jrdb_files(data: Path, only_jrdb: None) -> None:
    fs.write_store(data, RACES, RUNNERS)
    found = frame_blocks.registry()
    assert set(BLOCK_NAMES) <= set(found)
    for name in BLOCK_NAMES:
        names = [c.name for c in found[name].columns()]
        assert names[:2] == list(KEYS), name


# ---------------------------------------------------------------------------------------------
# DoD: no holdout row is read (D14)
# ---------------------------------------------------------------------------------------------


def test_holdout_rows_never_reach_the_block(
    data: Path, stores: Path, only_jrdb: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = frozenset({day_of(RH)})
    want = spine_rows(2010, held=held)
    assert len(want) == 12
    with monkeypatch.context() as mp:
        asked = fs.stand_in(mp, held)
        spy = fs.ByteSpy(mp, stores)
        build_year(2010, blocks=list(BLOCK_NAMES))
        assert held <= set(asked), "the holdout rule was not asked about the held day"
        for table in (PRE, WORKOUTS, POST):
            layout, read = spy.groups_read(f"{table}.parquet")
            held_groups = {g for g, days in enumerate(layout.days) if days & held}
            dev_groups = {
                g
                for g, days in enumerate(layout.days)
                if days and min(days).year == 2010 and not days & held
            }
            assert len(held_groups) == 1 and len(dev_groups) == 2, (table, layout.days)
            assert not layout.touched(layout.footer) & held_groups, (
                f"{table}: the fixture is too small, its footer read covers the held day"
            )
            assert not read & held_groups, f"{table}: the held day's row group was read"
            assert dev_groups <= read, (
                f"{table}: the development days were not read through the store reader's handle"
            )
    for name in BLOCK_NAMES:
        rows = read_rows(data, name, 2010)
        assert [tuple(r[k] for k in KEYS) for r in rows] == [
            tuple(s[k] for k in KEYS) for s in want
        ], name
        assert not any(r["race_id"] == RH for r in rows), name


# ---------------------------------------------------------------------------------------------
# Outline 3: the declared columns follow the tables' schemas at run time
# ---------------------------------------------------------------------------------------------


def expected_declared(pre_fields: tuple, post_fields: tuple, workout_fields: tuple) -> dict:
    """Block -> its feature (or label) columns, from the schema the files were written with."""
    out = {f"jrdb_{f}": {n for n, _, _ in feature_names(pre_fields, f)} for f in PRE_TABLES}
    out["jrdb_cha"] = {n for n, _, _ in cha_names(workout_fields)}
    for family in LABEL_FAMILIES:
        out[f"y_jrdb_{family}"] = {n for n, _, _ in label_names(post_fields, family)}
    return out


def value_columns(name: str) -> set[str]:
    by_kind = kinds(name)
    return set(by_kind.get("feature", []) + by_kind.get("label", []))


def test_describe_follows_the_table_schema(data: Path, only_jrdb: None) -> None:
    fs.write_store(data, RACES, RUNNERS)
    cases: tuple[tuple[tuple, tuple, tuple], ...] = (
        (PRE_FIELDS, POST_FIELDS, WORKOUT_FIELDS),
        (PRE_FIELDS_NEXT, POST_FIELDS_NEXT, WORKOUT_FIELDS_NEXT),
    )
    for pre_fields, post_fields, workout_fields in cases:
        write_jrdb(
            data, pre_fields=pre_fields, post_fields=post_fields, workout_fields=workout_fields
        )
        want = expected_declared(pre_fields, post_fields, workout_fields)
        for name in BLOCK_NAMES:
            assert value_columns(name) == want[name], name
    # the files written last hold the added columns, renamed, with their values
    assert {"jrdb_kyi_new_index", "jrdb_tyb_new_reading", "jrdb_cha_lap_count"} <= set().union(
        *(value_columns(n) for n in BLOCK_NAMES)
    )
    assert "jrdb_kyi_style" not in declared("jrdb_kyi")
    assert "jrdb_cha_partner" not in declared("jrdb_cha")
    assert "y_jrdb_sed_new_margin" in declared("y_jrdb_sed")
    build_year(2010, blocks=list(BLOCK_NAMES))
    for family in PRE_TABLES:
        name = f"jrdb_{family}"
        want_rows = expected_pre(family, 2010, fields=PRE_FIELDS_NEXT)
        assert select(read_rows(data, name, 2010), list(want_rows[0])) == want_rows, name
    want_rows = expected_cha(2010, fields=WORKOUT_FIELDS_NEXT)
    assert select(read_rows(data, "jrdb_cha", 2010), list(want_rows[0])) == want_rows
    want_rows = expected_label("sed", 2010, fields=POST_FIELDS_NEXT)
    got = read_rows(data, "y_jrdb_sed", 2010)
    names = [n for n in want_rows[0] if n != "_present"]
    assert select(got, names) == [{n: r[n] for n in names} for r in want_rows]


# ---------------------------------------------------------------------------------------------
# A repeated (race_id, horse_no) in a source is a ValueError
# ---------------------------------------------------------------------------------------------

REPEATS: dict[str, Callable[[], dict]] = {
    PRE: lambda: {"pre_rows": PRE_ROWS + (pre(R2, 1, "kyi cyb", None),)},
    WORKOUTS: lambda: {"workout_rows": WORKOUT_ROWS + ((R4, 1),)},
    POST: lambda: {"post_rows": POST_ROWS + ((R1, 2, frozenset({"skb"})),)},
}


@pytest.mark.parametrize(
    ("table", "block"),
    [
        (PRE, "jrdb_kyi"),
        (PRE, "jrdb_cyb"),
        (PRE, "jrdb_joa"),
        (PRE, "jrdb_tyb"),
        (WORKOUTS, "jrdb_cha"),
        (POST, "y_jrdb_sed"),
        (POST, "y_jrdb_skb"),
    ],
)
def test_a_repeated_race_and_horse_no_in_a_source_is_refused(
    data: Path, only_jrdb: None, table: str, block: str
) -> None:
    fs.write_store(data, RACES, RUNNERS)
    write_jrdb(data, **REPEATS[table]())
    spine = spine_block.build_spine(2010)
    with pytest.raises(ValueError):
        blocks()[block].build(2010, spine.copy())
    with pytest.raises(ValueError):
        build_year(2010, blocks=[block])
    assert not out_file(data, block, 2010).exists()
