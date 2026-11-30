"""Ticket #921: the track-condition blocks of the Japan master frame.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds `track_first` and `track_last` (module `frame/blocks/track.py`),
  both `panel == "runners"`, `rule == "avail"` and `first_year <= 2003`. Each holds exactly the
  spine's rows, in its order.
- Source: `processed/jra/track_condition.parquet` (the store's `track_condition` table, one row per
  publication of a (venue, race_date, surface)); the race's surface is `jravan` `races.surface`,
  its venue the spine's. A publication matches a race when venue, race_date and surface are equal
  (a `jump` or null surface matches none).
- `track_first`: the race date's first publication (smallest available_utc) for the race's venue
  and surface, whenever it was published (the evening before counts; one after the race's post time
  is still carried, with its time, for `mask_at` to null). `track_last`: the latest publication
  (largest available_utc) with `available_utc <= post_utc` (a publication at the post time counts;
  a race without a post_utc has none).
- Each block `<b>` writes, beside the keys, `<b>_going`, `<b>_rail`, `<b>_cushion`,
  `<b>_moisture_goal`, `<b>_moisture_4c` (the chosen publication's values), `<b>_avail_utc` (its
  available_utc, timestamp[us, UTC]) and `has_<b>` (int8: 1 when a publication was selected, else
  0 with every other column null).
- A value the publication does not print stays null (NaN), never 0: the dirt cushion, a cushion or
  moisture not yet published, a dirt rail.
- A missing `track_condition` file means no publications: `has_` 0 on every row, no error.
- Each `Column` has kind, dtype (as written), source (`jra/track_condition.<column>`) and rule.

All data is synthetic, written under tmp_path (HORSETRACK_DATA_DIR points there). There is no
`mask_at` yet (#894): the no-look-ahead tests check the invariant it relies on.
"""

from __future__ import annotations

import math
from datetime import date, datetime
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

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
FIRST, LAST = "track_first", "track_last"
BLOCKS = (FIRST, LAST)
VALUES = ("going", "rail", "cushion", "moisture_goal", "moisture_4c")
TURF, DIRT = "turf", "dirt"


def jst(text: str) -> datetime:
    """`text` ('2012-10-06 09:30') on the Asia/Tokyo clock, as a UTC instant."""
    return fs.utc(text.replace(" ", "T") + ":00+09:00")


# ---- the publications (venue, race_date, surface, going, rail, cushion, goal, 4c, published) ----


def pub(venue, day, surface, going, rail, cushion, goal, corner, published):
    when = jst(published)
    return {
        "jurisdiction": "jra", "venue": venue, "race_date": date.fromisoformat(day),
        "surface": surface, "going": going, "rail": rail, "cushion": cushion,
        "moisture_goal": goal, "moisture_4c": corner, "published_utc": when,
        "available_utc": when, "ingested_utc": jst("2026-11-29 03:00"),
    }  # fmt: skip


# Tokyo turf, 2012-10-06: the evening before, then three through the day
P1 = pub("TOK", "2012-10-06", TURF, "GOOD", "A", 9.5, 11.0, 12.0, "2012-10-05 17:00")
P2 = pub("TOK", "2012-10-06", TURF, "GOOD TO YIELDING", "A", 9.0, 12.5, 13.5, "2012-10-06 09:30")
P3 = pub("TOK", "2012-10-06", TURF, "SOFT", "B", 8.0, 14.0, 15.0, "2012-10-06 12:30")
P4 = pub("TOK", "2012-10-06", TURF, "SOFT", "B", 7.5, 15.5, 16.5, "2012-10-06 15:00")
# Tokyo dirt: no rail, no cushion
Q1 = pub("TOK", "2012-10-06", DIRT, "GOOD", None, None, 2.1, 2.3, "2012-10-06 09:30")
Q2 = pub("TOK", "2012-10-06", DIRT, "GOOD TO YIELDING", None, None, 4.4, 4.8, "2012-10-06 11:30")
# Nakayama turf: the first page prints no cushion and no moisture yet
R1 = pub("NAK", "2012-10-06", TURF, "GOOD", "A", None, None, None, "2012-10-06 11:00")
R2 = pub("NAK", "2012-10-06", TURF, "GOOD TO YIELDING", "A", 10.2, 11.1, 12.2, "2012-10-06 13:00")
# Nakayama dirt
S1 = pub("NAK", "2012-10-06", DIRT, "GOOD", None, None, 3.3, 3.6, "2012-10-06 10:00")
S2 = pub("NAK", "2012-10-06", DIRT, "HEAVY", None, None, 9.0, 9.5, "2012-10-06 16:00")
# Decoys: Tokyo turf of the next day (published at 12:45 on the 6th, after P3) and of the day
# before (published early on the 5th, before P1): a wrong date key would pick them.
D1 = pub("TOK", "2012-10-07", TURF, "HEAVY", "D", 6.6, 20.0, 21.0, "2012-10-06 12:45")
D2 = pub("TOK", "2012-10-05", TURF, "GOOD", "C", 7.7, 10.0, 10.5, "2012-10-05 09:00")
# a later year
E1 = pub("TOK", "2013-04-06", TURF, "GOOD", "A", 9.9, 10.0, 10.5, "2013-04-06 08:00")
E2 = pub("TOK", "2013-04-06", TURF, "GOOD TO YIELDING", "B", 9.1, 10.1, 10.6, "2013-04-06 09:00")

# in no particular order: the build may not rely on the file's order
PUBLICATIONS = [S2, P3, E2, D2, R1, P1, Q2, D1, P4, S1, E1, Q1, R2, P2]

RACES = (
    Race("jra:2004-01-05:KYO:01", "10:00", TURF),  # before the table's first publication
    Race("jra:2012-10-06:TOK:01", "10:00", TURF),
    Race("jra:2012-10-06:TOK:03", "9:20", DIRT),  # the day's first dirt page comes at 9:30
    Race("jra:2012-10-06:TOK:05", "13:00", TURF),
    Race("jra:2012-10-06:TOK:11", "15:40", DIRT),
    Race("jra:2012-10-06:TOK:12", None, TURF),  # no post time
    Race("jra:2012-10-06:NAK:02", "10:30", DIRT),
    Race("jra:2012-10-06:NAK:03", "10:30", TURF),  # the day's first turf page comes at 11:00
    Race("jra:2012-10-06:NAK:06", "13:00", TURF),  # post time = R2's time
    Race("jra:2012-10-06:NAK:08", "14:00", TURF),
    Race("jra:2012-10-06:KYO:01", "10:00", TURF),  # a venue with no page that day
    Race("jra:2012-10-07:TOK:01", "10:00", TURF),
    Race("jra:2012-10-07:TOK:02", "11:00", DIRT),  # dirt: the only 7th page is turf
    Race("jra:2013-04-06:TOK:01", "10:00", TURF),
    Race("jra:2013-04-06:NAK:01", "10:00", DIRT),  # no page for the venue
)


def _runners() -> tuple[Runner, ...]:
    out = []
    for k, race in enumerate(RACES):
        out.append(Runner(race.race_id, f"2010100{k:03d}", 1))
        if k % 3 == 0:  # some races have a second runner, who must get the same values
            out.append(Runner(race.race_id, f"2010200{k:03d}", 2))
    return tuple(out)


RUNNERS = _runners()

# race_id -> (track_first's publication, track_last's), worked out by hand from the table above
EXPECTED = {
    "jra:2004-01-05:KYO:01": (None, None),
    "jra:2012-10-06:TOK:01": (P1, P2),  # P3 and P4 come after the 10:00 post; D2 is another date
    "jra:2012-10-06:TOK:03": (Q1, None),  # Q1 (9:30) is after the 9:20 post: first, never last
    "jra:2012-10-06:TOK:05": (P1, P3),  # not D1 (12:45, the next day's page) and not P4
    "jra:2012-10-06:TOK:11": (Q1, Q2),
    "jra:2012-10-06:TOK:12": (P1, None),  # no post time: nothing is known to be before it
    "jra:2012-10-06:NAK:02": (S1, S1),  # S2 (16:00) is after the 10:30 post
    "jra:2012-10-06:NAK:03": (R1, None),
    "jra:2012-10-06:NAK:06": (R1, R2),  # a page published at the post time is usable
    "jra:2012-10-06:NAK:08": (R1, R2),
    "jra:2012-10-06:KYO:01": (None, None),
    "jra:2012-10-07:TOK:01": (D1, D1),
    "jra:2012-10-07:TOK:02": (None, None),
    "jra:2013-04-06:TOK:01": (E1, E2),
    "jra:2013-04-06:NAK:01": (None, None),
}
VALUE_SOURCES = {
    "going": "going", "rail": "rail", "cushion": "cushion",
    "moisture_goal": "moisture_goal", "moisture_4c": "moisture_4c",
}  # fmt: skip


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.write_store(root, RACES, RUNNERS)
    folder = root / "processed" / "jra"
    folder.mkdir(parents=True)
    table = pa.Table.from_pylist(PUBLICATIONS, schema=arrow_schema("track_condition"))
    pq.write_table(table, folder / "track_condition.parquet")
    return root


@pytest.fixture
def no_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The same races with no track_condition file at all (#228 has not landed)."""
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.write_store(root, RACES, RUNNERS)
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(year: int, *names: str) -> dict[str, list[dict]]:
    """Build `names` for `year` and read each block's file back as rows."""
    build_year(year, blocks=list(names))
    return {
        name: fs.plain_rows(pq.read_table(frame_dir() / block_file(block_of(name), year)))
        for name in names
    }


def spine_rows(year: int) -> list[dict]:
    return fs.expected_spine(RACES, RUNNERS, year)


def is_null(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def check_block_row(row: dict, name: str, chosen: dict | None) -> None:
    """`row` of block `name` is `chosen` (a publication) or nothing."""
    where = (row["race_id"], name)
    if chosen is None:
        assert row[f"has_{name}"] == 0, where
        assert row[f"{name}_avail_utc"] is None, where
        for column in VALUES:
            assert is_null(row[f"{name}_{column}"]), (where, column, row[f"{name}_{column}"])
        return
    assert row[f"has_{name}"] == 1, where
    assert row[f"{name}_avail_utc"] == chosen["available_utc"], where
    for column in VALUES:
        want = chosen[VALUE_SOURCES[column]]
        got = row[f"{name}_{column}"]
        if want is None:
            assert is_null(got), (where, column, got)  # null, never 0
        else:
            assert got == want, (where, column, got)


# ---------------------------------------------------------------------------------------------
# DoD: both blocks carry the publications with their times
# ---------------------------------------------------------------------------------------------


def test_first_and_last_publication_by_surface_and_venue(data: Path) -> None:
    for name in BLOCKS:
        block = block_of(name)
        assert block.panel == "runners" and block.rule == "avail"
        assert block.first_year <= FRAME_START.year
    for year in (2004, 2012, 2013):
        rows = built(year, FIRST, LAST)
        spine = spine_rows(year)
        for k, name in enumerate(BLOCKS):
            # exactly the spine's rows, in its order
            assert [(r["race_id"], r["horse_id"]) for r in rows[name]] == [
                (r["race_id"], r["horse_id"]) for r in spine
            ], (year, name)
            for row in rows[name]:  # every runner of a race gets its race's publication
                check_block_row(row, name, EXPECTED[row["race_id"]][k])
    # the table really tells the two blocks apart: a race whose first and last differ, and one with
    # the same page for both
    rows = {r["race_id"]: r for r in built(2012, FIRST, LAST)[FIRST]}
    assert rows["jra:2012-10-06:TOK:01"]["track_first_going"] == "GOOD"
    last = {r["race_id"]: r for r in built(2012, LAST)[LAST]}
    assert last["jra:2012-10-06:TOK:01"]["track_last_going"] == "GOOD TO YIELDING"
    assert last["jra:2012-10-06:NAK:02"]["track_last_going"] == "GOOD"
    assert last["jra:2012-10-06:TOK:11"]["track_last_going"] == "GOOD TO YIELDING"  # dirt, not turf


def test_each_block_is_selected_independently_per_surface(data: Path) -> None:
    """Turf and dirt of one venue and day, and two venues' turf on one day, never mix."""
    first = {r["race_id"]: r for r in built(2012, FIRST)[FIRST]}
    last = {r["race_id"]: r for r in built(2012, LAST)[LAST]}
    # same venue, same day, different surface
    assert first["jra:2012-10-06:TOK:05"]["track_first_moisture_goal"] == 11.0  # turf
    assert first["jra:2012-10-06:TOK:11"]["track_first_moisture_goal"] == 2.1  # dirt
    # same surface, same day, different venue
    assert last["jra:2012-10-06:TOK:05"]["track_last_cushion"] == 8.0
    assert last["jra:2012-10-06:NAK:08"]["track_last_cushion"] == 10.2
    # a venue with no publication that day has none, whatever other venues published
    assert first["jra:2012-10-06:KYO:01"]["has_track_first"] == 0
    assert last["jra:2012-10-06:KYO:01"]["has_track_last"] == 0
    # the 7th has a turf page only: its dirt race has none
    assert first["jra:2012-10-07:TOK:02"]["has_track_first"] == 0


def test_a_race_before_the_first_publication_has_has_zero_in_every_year(data: Path) -> None:
    # 2004 is before the table's first row (2012): a year the table does not cover is not an error
    for name in BLOCKS:
        rows = built(2004, name)[name]
        assert rows and {r[f"has_{name}"] for r in rows} == {0}
        for row in rows:
            check_block_row(row, name, None)


# ---------------------------------------------------------------------------------------------
# No look-ahead
# ---------------------------------------------------------------------------------------------


def test_a_publication_after_t_is_masked(data: Path) -> None:
    """`mask_at` (#894) nulls a block whose avail is after t: track_last must therefore never
    carry a publication after the post time, and track_first must carry the time that lets
    `mask_at` null it."""
    rows = built(2012, FIRST, LAST)
    post = {r["race_id"]: r["post_utc"] for r in spine_rows(2012)}
    for row in rows[LAST]:
        avail, t = row["track_last_avail_utc"], post[row["race_id"]]
        if avail is not None:
            assert t is not None and avail <= t, row["race_id"]
    late = {r["race_id"]: r for r in rows[FIRST]}
    # a first publication after the post time is carried with its time, so it can be masked
    for race_id in ("jra:2012-10-06:TOK:03", "jra:2012-10-06:NAK:03"):
        row = late[race_id]
        assert row["has_track_first"] == 1 and row["track_first_avail_utc"] > post[race_id]
        assert row["track_first_going"] is not None
    # and the same race's track_last has nothing: the page is not known at the post time
    last = {r["race_id"]: r for r in rows[LAST]}
    for race_id in ("jra:2012-10-06:TOK:03", "jra:2012-10-06:NAK:03"):
        assert last[race_id]["has_track_last"] == 0 and last[race_id]["track_last_going"] is None
    # an earlier page than the post is not masked: track_first before post stays usable
    row = late["jra:2012-10-06:TOK:01"]
    assert row["track_first_avail_utc"] < post["jra:2012-10-06:TOK:01"]
    # the page published at exactly the post time is on the right side of the cut
    edge = last["jra:2012-10-06:NAK:06"]
    assert edge["track_last_avail_utc"] == post["jra:2012-10-06:NAK:06"] == R2["available_utc"]


# ---------------------------------------------------------------------------------------------
# DoD: values not printed stay null
# ---------------------------------------------------------------------------------------------


def test_values_not_printed_stay_null(data: Path) -> None:
    rows = built(2012, FIRST, LAST)
    first = {r["race_id"]: r for r in rows[FIRST]}
    last = {r["race_id"]: r for r in rows[LAST]}
    for name, by_race in ((FIRST, first), (LAST, last)):
        for race_id, row in by_race.items():
            surface = next(r.surface for r in RACES if r.race_id == race_id)
            if surface == DIRT and row[f"has_{name}"] == 1:
                # cushion is null on dirt (and so is the rail), the moisture is printed
                assert is_null(row[f"{name}_cushion"]), (race_id, name)
                assert is_null(row[f"{name}_rail"]), (race_id, name)
                assert not is_null(row[f"{name}_moisture_goal"]), (race_id, name)
    # a page that prints no cushion or moisture yet: null in track_first, the value in track_last
    nak8_first, nak8_last = first["jra:2012-10-06:NAK:08"], last["jra:2012-10-06:NAK:08"]
    assert nak8_first["has_track_first"] == 1 and nak8_first["track_first_going"] == "GOOD"
    for column in ("cushion", "moisture_goal", "moisture_4c"):
        assert is_null(nak8_first[f"track_first_{column}"]), column
        assert nak8_last[f"track_last_{column}"] not in (None, 0, 0.0)
    assert nak8_first["track_first_rail"] == "A"  # printed, so kept
    # a null is never turned into 0 anywhere in either block
    for by in (first, last):
        for row in by.values():
            for column, value in row.items():
                if column.endswith(("_cushion", "_moisture_goal", "_moisture_4c")):
                    assert value is None or value != 0, (row["race_id"], column)


def test_a_missing_table_gives_has_zero_and_nulls_not_an_error(no_table: Path) -> None:
    for year in (2004, 2012, 2013):
        rows = built(year, FIRST, LAST)
        for name in BLOCKS:
            assert [(r["race_id"], r["horse_id"]) for r in rows[name]] == [
                (r["race_id"], r["horse_id"]) for r in spine_rows(year)
            ]
            for row in rows[name]:
                check_block_row(row, name, None)
    # the files are still written with the declared columns
    path = frame_dir() / block_file(block_of(LAST), 2012)
    assert pq.read_schema(path).names == [c.name for c in block_of(LAST).columns()]


# ---------------------------------------------------------------------------------------------
# The dictionary
# ---------------------------------------------------------------------------------------------


def dtype_word(kind: pa.DataType) -> str:
    if pa.types.is_date32(kind):
        return "date32"
    if pa.types.is_timestamp(kind) and kind.unit == "us" and kind.tz == "UTC":
        return "timestamp[us, UTC]"  # pyarrow prints it 'timestamp[us, tz=UTC]'
    return str(kind)


def test_describe_covers_every_built_column(data: Path) -> None:
    rows = built(2012, FIRST, LAST)
    seen: dict[str, str] = {}
    for name in BLOCKS:
        block = block_of(name)
        declared = block.columns()
        path = frame_dir() / block_file(block, 2012)
        schema = pq.read_schema(path)
        # the dictionary is exactly the file: same columns, same order, the dtype written
        assert [c.name for c in declared] == schema.names == list(rows[name][0])
        names = [c.name for c in declared]
        assert names[:2] == list(KEYS)
        assert set(names) == {
            *KEYS, *(f"{name}_{c}" for c in VALUES), f"{name}_avail_utc", f"has_{name}",
        }  # fmt: skip
        for column in declared:
            assert dtype_word(schema.field(column.name).type) == column.dtype, column.name
            assert column.source.strip() and column.rule.strip(), column.name
            if column.name in KEYS:
                assert column.kind == "key"
            elif column.name == f"has_{name}":
                assert column.kind == "has" and column.dtype == "int8"
            elif column.name == f"{name}_avail_utc":
                assert column.kind == "avail" and column.dtype == "timestamp[us, UTC]"
            else:
                assert column.kind == "feature" and column.name.startswith(f"{name}_")
                suffix = column.name[len(name) + 1 :]
                assert f"track_condition.{suffix}" in column.source, (column.name, column.source)
                assert column.source.startswith("jra/"), (column.name, column.source)
                want = "string" if suffix in ("going", "rail") else "double"
                assert column.dtype == want, column.name
            if column.name not in KEYS:
                assert column.name not in seen, f"{column.name} in {seen[column.name]} and {name}"
                seen[column.name] = name
    # the dictionary says where the time comes from
    avail = {c.name: c for n in BLOCKS for c in block_of(n).columns()}
    for name in BLOCKS:
        assert "available_utc" in avail[f"{name}_avail_utc"].source
    # the rule is the table's own (availability.yaml: column available_utc), not invented
    assert block_of(FIRST).rule == block_of(LAST).rule == "avail"


# ---------------------------------------------------------------------------------------------
# Outline 3: every year is built, byte-stable
# ---------------------------------------------------------------------------------------------


def test_the_build_command_builds_both_blocks_for_every_year_byte_stable(data: Path) -> None:
    args = ["japan", "frame", "build", "--block", FIRST, "--block", LAST]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    files = {}
    for year in (2004, 2012, 2013):
        for name in BLOCKS:
            path = frame_dir() / block_file(block_of(name), year)
            assert path.is_file(), path
            keys = [tuple(r[k] for k in KEYS) for r in fs.plain_rows(pq.read_table(path))]
            assert keys == [(r["race_id"], r["horse_id"]) for r in spine_rows(year)], (name, year)
            files[path] = path.read_bytes()
    assert not (frame_dir() / block_file(block_of(FIRST), 2003)).exists()
    assert not (frame_dir() / block_file(block_of(LAST), 2005)).exists()
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert {p: p.read_bytes() for p in files} == files  # the same inputs, the same bytes
