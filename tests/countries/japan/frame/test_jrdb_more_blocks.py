"""Ticket #910: the JRDB KKA, BAC and KAB blocks of the master frame.

Contract pinned here (the coder follows it). `frame.blocks.registry()` holds three more `runners`
blocks, keyed (race_id, horse_id) like the spine, each holding exactly the spine's rows in its
order (the module they live in is the coder's choice):

- `jrdb_kka`: the `kka_*` columns of `processed/jra/jrdb_pre_race.parquet` renamed `jrdb_kka_*`
  (kind "feature"; no other family's column), then `jrdb_kka_avail_utc` (kind "avail") and
  `has_jrdb_kka` (kind "has", int8). Joined on (race_id, horse_no). Rule
  `block_rule("jrdb_pre_race")` ("avail"): known from 00:00 Asia/Tokyo of race_date, as KYI. No
  other JRDB block (`jrdb_kyi` included) takes a `kka_` column.
- `jrdb_bac`: the `bac_*` columns of `processed/jra/jrdb_races.parquet` (one row per race)
  renamed `jrdb_bac_*`, `jrdb_bac_avail_utc`, `has_jrdb_bac`: the race's row on every runner of
  the race (an undrawn runner too), joined on race_id. Rule `block_rule("jrdb_races")`.
- `jrdb_kab`: the `kab_*` columns of `processed/jra/jrdb_meetings.parquet` (one row per venue
  and race day) renamed `jrdb_kab_*`, `jrdb_kab_avail_utc`, `has_jrdb_kab`: the meeting's row on
  every runner of its venue that day, joined on the spine's (race_date, venue). Rule
  `block_rule("jrdb_meetings")`.
- #916 gives jrdb_races and jrdb_meetings the owner's rule (race_date 00:00 JST, the other JRDB
  files' rule, KAB included: epic #892, 2026-11-30), so both blocks are "avail" and their avail
  column is the midnight of the spine's race_date in UTC (a UTC timestamp column), null where the
  source has no row. The block's rule is `block_rule(<its table>)` evaluated when the module
  loads, so a table without a rule is "pending" with an all-null avail with no code change.
- `has_` is 1 where the source has the row (and, for KKA, its kka columns are not all null),
  else 0 with null values. The declared columns follow the source file's schema at run time (a
  column added to the table appears, one dropped goes); each declares a dtype of the written
  type's family, a source naming its table and column, and a rule. Every read goes through
  `spec.read_year` (the table is an input of the block's build record).

All data is synthetic and written under tmp_path. Expected values are worked out here from the
fixture rows and zoneinfo, never from the code under test. D21: nothing here is a JRDB layout or
figure.
"""

from __future__ import annotations

import importlib
import sys
import zlib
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

# isort: split
# (its own block: the frame package)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame import rules as rules_module
from horsetrack.countries.japan.frame.build import BUILD_DIR, build_year
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import block_file, frame_dir

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
YEAR = 2010
PRE, RACES_T, MEETINGS_T = "jrdb_pre_race", "jrdb_races", "jrdb_meetings"
KKA, BAC, KAB = "jrdb_kka", "jrdb_bac", "jrdb_kab"
NEW = (KKA, BAC, KAB)
TABLE = {KKA: PRE, BAC: RACES_T, KAB: MEETINGS_T}
FAMILY = {KKA: "kka", BAC: "bac", KAB: "kab"}

# ---------------------------------------------------------------------------------------------
# The synthetic stores
# ---------------------------------------------------------------------------------------------

D1, D2 = date(2010, 1, 5), date(2010, 2, 14)
R1 = "jra:2010-01-05:NAK:01"
R2 = "jra:2010-01-05:NAK:11"
R3 = "jra:2010-01-05:KYO:03"  # no BAC row; its meeting has no KAB row
R4 = "jra:2010-02-14:TOK:11"
R5 = "jra:2010-02-14:TOK:05"  # no BAC row; its meeting has a KAB row
ORPHAN = "jra:2010-01-05:NAK:12"  # in the JRDB tables only, never in the spine

RACES = (
    Race(R1, "10:05"),
    Race(R2, "15:25"),
    Race(R3, "11:00"),
    Race(R4, "15:40"),
    Race(R5, "12:10"),
)
RUNNERS = (
    Runner(R1, "2005100103", 3),
    Runner(R1, "2005100101", 1),
    Runner(R1, "2005100199", None),  # undrawn: no runner row in JRDB, but its race's BAC row
    Runner(R1, "2005100102", 2),
    Runner(R2, "2005101102", 2),
    Runner(R2, "2005101101", 1),
    Runner(R3, "2005300301", 1),
    Runner(R3, "2005300302", 2),
    Runner(R4, "2005401102", 2),
    Runner(R4, "2005401101", 1),
    Runner(R5, "2005400501", 1),
)

# jrdb_pre_race rows: (race_id, horse_no, the families that printed it)
PRE_ROWS = (
    (R1, 1, {"kyi", "kka"}),
    (R1, 2, {"kka"}),
    (R1, 3, {"kyi"}),  # in the table, but KKA did not print it: has_jrdb_kka 0
    (R2, 1, {"kka"}),
    (R2, 2, {"kyi", "kka"}),
    (R3, 1, {"kyi"}),
    (R4, 1, {"kka"}),
    (R4, 2, {"kka"}),
    (ORPHAN, 1, {"kyi", "kka"}),
)
BAC_ROWS = (R1, R2, R4, ORPHAN)
# (venue, race_date): two meetings the spine has, and two decoys that share a venue or a day
# with them (a join on the venue alone, or the day alone, would pick a decoy)
KAB_ROWS = (("NAK", D1), ("TOK", D2), ("TOK", D1), ("NAK", D2))

PRE_FIELDS = (
    ("kyi_idm", pa.float64()),
    ("kka_jra_wins", pa.float64()),
    ("kka_sire_code", pa.string()),
    ("kka_first_date", pa.date32()),
)
BAC_FIELDS = (
    ("bac_distance_m", pa.float64()),
    ("bac_race_name", pa.string()),
    ("bac_race_date", pa.date32()),
    ("bac_post_time", pa.string()),
)
KAB_FIELDS = (
    ("kab_weather_code", pa.float64()),
    ("kab_turf_variant", pa.float64()),
    ("kab_venue_name", pa.string()),
    ("kab_race_date", pa.date32()),
)
# the describe test's second schema: one column added per table, one dropped
PRE_FIELDS_NEXT = (
    *(f for f in PRE_FIELDS if f[0] != "kka_sire_code"),
    ("kka_new_rate", pa.float64()),
)
BAC_FIELDS_NEXT = (
    *(f for f in BAC_FIELDS if f[0] != "bac_race_name"),
    ("bac_new_flag", pa.string()),
)
KAB_FIELDS_NEXT = (
    *(f for f in KAB_FIELDS if f[0] != "kab_venue_name"),
    ("kab_new_mm", pa.float64()),
)

RACE_KEYS = (
    ("jurisdiction", pa.string()),
    ("race_id", pa.string()),
    ("race_date", pa.date32()),
    ("race_key", pa.string()),
)
MEETING_KEYS = (
    ("jurisdiction", pa.string()),
    ("meeting_id", pa.string()),
    ("race_date", pa.date32()),
    ("venue", pa.string()),
    ("meeting_key", pa.string()),
)


def value(column: str, kind: pa.DataType, key: tuple) -> object:
    """The fixture's value of `column` for a source row: distinct per column and row."""
    salt = zlib.crc32(f"{column}|{key}".encode()) % 99991
    if pa.types.is_floating(kind):
        return float(salt) + 0.25
    if pa.types.is_date(kind):
        return date(2009, 1, 1) + timedelta(days=salt % 360)
    return f"{column}:{salt}"


def pre_key_fields() -> list[tuple[str, pa.DataType]]:
    return [(c, store_tables.ARROW_TYPES[k]) for c, k in schemas.TABLES[PRE].columns.items()]


def pre_row(race_id: str, horse_no: int, families: set[str], fields: tuple) -> dict:
    row = {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": fs.day_of(race_id),
        "horse_no": horse_no,
        "horse_id": f"NK{fs.race_no_of(race_id):02d}{horse_no:02d}",  # unlike the spine's
        "race_key": f"RK{fs.race_no_of(race_id):02d}",
        "jrdb_horse_id": f"J{horse_no:07d}",
        "matched_by": "horse_id",
    }
    for name, kind in fields:
        present = name.split("_", 1)[0] in families
        row[name] = value(name, kind, (race_id, horse_no)) if present else None
    return row


def bac_row(race_id: str, fields: tuple) -> dict:
    row = {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": fs.day_of(race_id),
        "race_key": f"RK{fs.venue_of(race_id)}{fs.race_no_of(race_id):02d}",
    }
    return row | {name: value(name, kind, (race_id,)) for name, kind in fields}


def kab_row(venue: str, day: date, fields: tuple) -> dict:
    row = {
        "jurisdiction": "jra",
        "meeting_id": f"jra:{day.isoformat()}:{venue}",
        "race_date": day,
        "venue": venue,
        "meeting_key": f"MK{venue}{day:%m%d}",
    }
    return row | {name: value(name, kind, (venue, day)) for name, kind in fields}


def write_days(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    """One row group per race day, days ascending, each day's rows in the order given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    with pq.ParquetWriter(path, schema) as writer:
        for day in sorted({r["race_date"] for r in rows}):
            part = table.filter(ds.field("race_date") == pa.scalar(day, pa.date32()))
            writer.write_table(part, row_group_size=part.num_rows)


def write_jrdb(
    data: Path,
    pre_fields: tuple = PRE_FIELDS,
    bac_fields: tuple = BAC_FIELDS,
    kab_fields: tuple = KAB_FIELDS,
) -> None:
    """The three JRDB tables under processed/jra, rows in reverse order (so a positional join
    cannot pass)."""
    folder = data / "processed" / "jra"
    write_days(
        folder / f"{PRE}.parquet",
        [pre_row(r, h, f, pre_fields) for r, h, f in reversed(PRE_ROWS)],
        pa.schema(pre_key_fields() + list(pre_fields)),
    )
    write_days(
        folder / f"{RACES_T}.parquet",
        [bac_row(r, bac_fields) for r in reversed(BAC_ROWS)],
        pa.schema([*RACE_KEYS, *bac_fields]),
    )
    write_days(
        folder / f"{MEETINGS_T}.parquet",
        [kab_row(v, d, kab_fields) for v, d in reversed(KAB_ROWS)],
        pa.schema([*MEETING_KEYS, *kab_fields]),
    )


# ---------------------------------------------------------------------------------------------
# Expected rows, worked out here
# ---------------------------------------------------------------------------------------------


def midnight_jst(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), tzinfo=fs.TOKYO).astimezone(timezone.utc)


def renamed(block: str, fields: tuple) -> list[tuple[str, str, pa.DataType]]:
    """(block column, table column, type) of the block's family columns."""
    prefix = f"{FAMILY[block]}_"
    return [(f"jrdb_{n}", n, k) for n, k in fields if n.startswith(prefix)]


def source_of(block: str, s: dict) -> tuple | None:
    """The key of the source row the spine row `s` takes, or None when there is none."""
    if block == KKA:
        families = {(r, h): f for r, h, f in PRE_ROWS}.get((s["race_id"], s["horse_no"]), set())
        return (s["race_id"], s["horse_no"]) if "kka" in families else None
    if block == BAC:
        return (s["race_id"],) if s["race_id"] in BAC_ROWS else None
    key = (s["venue"], s["race_date"])
    return key if key in KAB_ROWS else None


def expected(block: str, fields: tuple) -> list[dict]:
    out = []
    for s in fs.expected_spine(RACES, RUNNERS, YEAR):
        key = source_of(block, s)
        row = {k: s[k] for k in KEYS}
        for name, column, kind in renamed(block, fields):
            row[name] = None if key is None else value(column, kind, key)
        # KKA follows jrdb_pre_race, BAC and KAB (#916) jrdb_races and jrdb_meetings: all of them
        # 00:00 JST of the race date, where the source has the row
        row[f"{block}_avail_utc"] = None if key is None else midnight_jst(s["race_date"])
        row[f"has_{block}"] = int(key is not None)
        out.append(row)
    return out


FIELDS = {KKA: PRE_FIELDS, BAC: BAC_FIELDS, KAB: KAB_FIELDS}
FIELDS_NEXT = {KKA: PRE_FIELDS_NEXT, BAC: BAC_FIELDS_NEXT, KAB: KAB_FIELDS_NEXT}

# ---------------------------------------------------------------------------------------------
# Fixtures and readers
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.write_store(root, RACES, RUNNERS)
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def declared(name: str) -> dict[str, object]:
    return {c.name: c for c in block_of(name).columns()}


def built(*names: str) -> dict[str, pa.Table]:
    report = build_year(YEAR, blocks=list(names))
    out = {}
    for name in names:
        out[name] = pq.read_table(frame_dir() / block_file(block_of(name), YEAR))
        assert report.rows[name] == out[name].num_rows, name
    return out


def family_of_type(kind: pa.DataType) -> str:
    if pa.types.is_integer(kind):
        return "int"
    if pa.types.is_floating(kind):
        return "float"
    if pa.types.is_timestamp(kind):
        return "timestamp"
    if pa.types.is_date(kind):
        return "date"
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    return str(kind)


def family_of_dtype(dtype: str) -> str:
    """The family a declared dtype (free text: 'double', 'date32[day]', 'timestamp[us, UTC]')
    names."""
    text = dtype.lower().replace(" ", "")
    for prefix, fam in (
        ("timestamp", "timestamp"),
        ("date", "date"),
        ("int", "int"),
        ("uint", "int"),
        ("double", "float"),
        ("float", "float"),
        ("large_string", "string"),
        ("string", "string"),
        ("str", "string"),
        ("utf8", "string"),
    ):
        if text.startswith(prefix):
            return fam
    return text


# ---------------------------------------------------------------------------------------------
# DoD: the blocks are in the frame with their rules (the owner's, since #916)
# ---------------------------------------------------------------------------------------------


def _reload_blocks() -> None:
    """Re-run every loaded module of the blocks package's own folder, so module-level rules are
    read again (other tests' stand-in modules elsewhere are left alone)."""
    home = Path(frame_blocks.__file__).resolve().parent
    prefix = f"{frame_blocks.__name__}."
    for name in sorted(n for n in sys.modules if n.startswith(prefix)):
        origin = getattr(sys.modules[name].__spec__, "origin", None)
        if origin and Path(origin).exists() and Path(origin).resolve().parent == home:
            importlib.reload(sys.modules[name])


def test_a_table_with_the_owners_rule_gives_an_avail_block(data: Path) -> None:
    rules = load_availability("japan")
    # #916: jrdb_races and jrdb_meetings (KAB too, not pending) have the other JRDB files' rule
    for table in (RACES_T, MEETINGS_T):
        assert table in rules, table
        assert (rules[table].kind, rules[table].anchor, rules[table].tz) == (
            "offset", "race_date", "Asia/Tokyo"
        ), table  # fmt: skip
        assert rules[table].offset == timedelta(0), table
    assert block_rule(RACES_T) == block_rule(MEETINGS_T) == block_rule(PRE) == "avail"
    assert block_of(BAC).rule == block_of(KAB).rule == block_of(KKA).rule == "avail"

    # an avail block writes its avail column, a UTC timestamp, 00:00 JST of the spine's race
    # date where the source has the row (the rows themselves are pinned by `expected`)
    write_jrdb(data)
    tables = built(BAC, KAB)
    for name in (BAC, KAB):
        avail = f"{name}_avail_utc"
        assert declared(name)[avail].kind == "avail", name
        kind = tables[name].schema.field(avail).type
        assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (name, kind)
        rows = fs.plain_rows(tables[name])
        assert any(r[f"has_{name}"] == 1 for r in rows), name
        assert any(r[f"has_{name}"] == 0 for r in rows), name
        spine = {tuple(s[k] for k in KEYS): s for s in fs.expected_spine(RACES, RUNNERS, YEAR)}
        for r in rows:
            day = spine[tuple(r[k] for k in KEYS)]["race_date"]
            want = midnight_jst(day) if r[f"has_{name}"] == 1 else None
            assert r[avail] == want, (name, r["race_id"], r[avail], want)

    # the rule is the table's: were availability.yaml without these two tables again, the blocks
    # would follow with no code change and be pending
    patched = {k: v for k, v in rules.items() if k not in (RACES_T, MEETINGS_T)}
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(rules_module, "load_availability", lambda country, path=None: patched)
            _reload_blocks()
            registry = frame_blocks.registry()
            assert registry[BAC].rule == registry[KAB].rule == "pending"
            assert registry[KKA].rule == "avail"
    finally:
        _reload_blocks()
    assert block_of(BAC).rule == block_of(KAB).rule == "avail"


def test_kka_bac_kab_blocks_carry_their_flags_and_join(data: Path) -> None:
    write_jrdb(data)
    for name in NEW:
        block = block_of(name)
        assert block.panel == "runners" and tuple(block.key) == KEYS, name
    # no other JRDB block takes a kka_ column
    registry = frame_blocks.registry()
    for other, block in registry.items():
        if other != KKA:
            assert not [c.name for c in block.columns() if "kka_" in c.name], other

    tables = built(*NEW)
    spine = fs.expected_spine(RACES, RUNNERS, YEAR)
    assert len(spine) == 11
    for name in NEW:
        rows = fs.plain_rows(tables[name])
        assert [tuple(r[k] for k in KEYS) for r in rows] == [
            tuple(s[k] for k in KEYS) for s in spine
        ], f"{name}: not the spine's rows in the spine's order"
        want = expected(name, FIELDS[name])
        assert [{c: r[c] for c in want[0]} for r in rows] == want, name
        assert tables[name].schema.field(f"has_{name}").type == pa.int8(), name
        record = fs.read_json(frame_dir() / BUILD_DIR / f"{name}-{YEAR}.json")
        assert f"processed/jra/{TABLE[name]}.parquet" in record["inputs"], (name, record)

    # by hand: R1's undrawn runner has no KKA row but its race's BAC row and its meeting's KAB
    # row; R3 (KYO) has neither; R5 shares TOK's 2010-02-14 meeting with R4 but has no BAC row
    flags = {
        name: {
            (s["race_id"], s["horse_no"]): r[f"has_{name}"]
            for s, r in zip(spine, fs.plain_rows(tables[name]), strict=True)
        }
        for name in NEW
    }
    assert [flags[n][(R1, None)] for n in NEW] == [0, 1, 1]
    assert [flags[n][(R1, 3)] for n in NEW] == [0, 1, 1]  # KYI printed it, KKA did not
    assert [flags[n][(R3, 1)] for n in NEW] == [0, 0, 0]
    assert [flags[n][(R5, 1)] for n in NEW] == [0, 0, 1]
    assert [flags[n][(R4, 2)] for n in NEW] == [1, 1, 1]
    kka = {
        (s["race_id"], s["horse_no"]): r[f"{KKA}_avail_utc"]
        for s, r in zip(spine, fs.plain_rows(tables[KKA]), strict=True)
    }
    assert kka[(R1, 1)] == fs.utc("2010-01-04T15:00:00Z")  # 00:00 JST of 2010-01-05
    assert kka[(R4, 1)] == fs.utc("2010-02-13T15:00:00Z")
    assert kka[(R1, 3)] is None


# ---------------------------------------------------------------------------------------------
# The dictionary: every built column is declared, following the table's schema
# ---------------------------------------------------------------------------------------------


def test_describe_covers_every_built_column(data: Path) -> None:
    for fields in (FIELDS, FIELDS_NEXT):
        write_jrdb(data, fields[KKA], fields[BAC], fields[KAB])
        for name in NEW:
            values = renamed(name, fields[name])
            want = [*KEYS, *(n for n, _, _ in values), f"{name}_avail_utc", f"has_{name}"]
            assert set(declared(name)) == set(want), name
            assert list(declared(name))[:2] == list(KEYS), name
    assert "jrdb_kka_new_rate" in declared(KKA) and "jrdb_kka_sire_code" not in declared(KKA)
    assert "jrdb_bac_new_flag" in declared(BAC) and "jrdb_bac_race_name" not in declared(BAC)
    assert "jrdb_kab_new_mm" in declared(KAB) and "jrdb_kab_venue_name" not in declared(KAB)

    tables = built(*NEW)
    for name in NEW:
        table = tables[name]
        columns = block_of(name).columns()
        assert [c.name for c in columns] == table.schema.names, name  # the file, in order
        sources = {n: (column, kind) for n, column, kind in renamed(name, FIELDS_NEXT[name])}
        for c in columns:
            kind = table.schema.field(c.name).type
            assert family_of_dtype(c.dtype) == family_of_type(kind), (name, c.name, c.dtype)
            assert c.rule.strip() and c.source.strip(), (name, c.name)
            if c.name in KEYS:
                assert c.kind == "key", c.name
            elif c.name == f"{name}_avail_utc":
                assert c.kind == "avail" and pa.types.is_timestamp(kind), c.name
            elif c.name == f"has_{name}":
                assert c.kind == "has" and kind == pa.int8(), c.name
            else:
                column, source_kind = sources[c.name]
                assert c.kind == "feature", c.name
                assert TABLE[name] in c.source and column in c.source, (c.name, c.source)
                assert family_of_type(kind) == family_of_type(source_kind), c.name
        rows = fs.plain_rows(table)
        want = expected(name, FIELDS_NEXT[name])
        assert [{k: r[k] for k in want[0]} for r in rows] == want, name
