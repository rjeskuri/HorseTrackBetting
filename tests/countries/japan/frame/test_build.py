"""Ticket #893: the Japan master frame's spine and its year-by-year block build.

Contract pinned here (the coder follows it):

- `frame.spec`: `FRAME_START == date(2003, 10, 4)`. `frame_dir()` is `paths.data_dir() /
  "processed" / "japan" / "frame"`, checked with `paths.outside_repo`: a frame dir that resolves
  inside the repository (a symlink included) raises `paths.DataDirInsideRepo`, and so does a build,
  before anything is written. `Block` and `Column` take the ticket's fields by keyword.
- `frame.blocks.registry()` discovers, on every call, the modules on the blocks package's
  `__path__` (`pkgutil.iter_modules`), imports them in name order and collects each one's `BLOCKS`
  tuple; the dict keeps that order (module name, then the tuple's order). A block name, or a column
  name other than a key, declared in two modules is a ValueError naming both modules. These tests
  point `__path__` at a folder of their own holding the real spine module (a symlink) and their
  test block modules (`frame_synth.BlockModules`), so later block modules never run here.
- `frame.blocks.spine.build_spine(year)` reads jravan `runners` and `races` through
  `models.v0.store.read_store_table(..., source="jravan", touches_price=False)` for the days of
  `year` on or after FRAME_START: one row per runner with the columns `race_id, horse_id,
  race_date, venue, race_no, horse_no, post_utc, era_pre_reform`, sorted by race_id, horse_no
  (nulls last), horse_id. A null horse_id is dropped and counted; a repeated (race_id, horse_id)
  is a ValueError. The spine block (`registry()["spine"]`, panel "runners") declares exactly those
  columns, race_id and horse_id of kind "key".
- `frame.build.build_year(year, *, blocks=None)`: `blocks` names registry blocks (None: all). The
  spine is built first, then each named block whose `first_year <= year`; a runners block's
  output must hold the spine's keys in the spine's order, else a ValueError naming the block and
  no file of it. A block's file is `<frame_dir>/<panel>/<block>/<YYYY>.parquet`, holding the
  columns the block returned, zstd, no pandas index, written through a tmp file and `os.replace`
  (a failed swap leaves the earlier file whole and no stray file).
- `<frame_dir>/_build/<block>-<YYYY>.json` holds `rows` (the rows written), `code_version` (`git
  rev-parse HEAD`, else "unknown") and, among its values, the sha256 of each input file; no wall
  time. The spine's also holds `counts["null_horse_id"]`, the runners dropped for a null horse_id
  (0 when none).
- `horsetrack japan frame build [--year YYYY ...] [--block NAME ...]` builds the named years and
  blocks; with no `--year`, every year from each block's `first_year` to the last race year of the
  jravan races. It prints, per year and block built, a line naming the year, the block and the rows
  written.

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there); the holdout
days are a stand-in for `is_holdout_day`. The holdout is never opened.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths

# isort: split
# (its own block: the package this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import spine as spine_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.spec import FRAME_START, Block, frame_dir

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

REPO_ROOT = Path(__file__).resolve().parents[4]
KEYS = ("race_id", "horse_id")

# 2003-10-03 is the day before the frame starts; the 10-04 runners come out of the spine's order
# within their day; NAK:02 posts at 8:50 JST (23:50 UTC the day before) and has two null
# horse_nos; KYO:05 has no post time; one horse runs on 10-04 and 12-28; 2004 is the next year.
SPINE_RACES = (
    Race("jra:2003-10-03:NAK:01", "10:00"),
    Race("jra:2003-10-03:NAK:02", "10:30"),
    Race("jra:2003-10-04:TOK:11", "15:40"),
    Race("jra:2003-10-04:NAK:02", "8:50"),
    Race("jra:2003-10-04:KYO:05", None),
    Race("jra:2003-12-28:NAK:09", "14:25"),
    Race("jra:2004-01-05:KYO:01", "10:01"),
)
SPINE_RUNNERS = (
    Runner("jra:2003-10-03:NAK:01", "2001100001", 1),
    Runner("jra:2003-10-03:NAK:01", "2001100002", 2),
    Runner("jra:2003-10-03:NAK:02", "2001100003", 1),
    Runner("jra:2003-10-04:TOK:11", "2000100103", 3),
    Runner("jra:2003-10-04:TOK:11", "2000100101", 1),
    Runner("jra:2003-10-04:TOK:11", "2000100102", 2),
    Runner("jra:2003-10-04:NAK:02", "2001200202", 2),
    Runner("jra:2003-10-04:NAK:02", "2001200299", None),
    Runner("jra:2003-10-04:NAK:02", "2001200201", 1),
    Runner("jra:2003-10-04:NAK:02", "2001200288", None),
    Runner("jra:2003-10-04:KYO:05", "2001300502", 2),
    Runner("jra:2003-10-04:KYO:05", "2001300501", 1),
    Runner("jra:2003-12-28:NAK:09", "2000100101", 4),
    Runner("jra:2003-12-28:NAK:09", "2001400902", 1),
    Runner("jra:2004-01-05:KYO:01", "2001500102", 2),
    Runner("jra:2004-01-05:KYO:01", "2001500101", 1),
)
# The 2003 spine worked out by hand: (race_id, horse_id, horse_no, post_utc).
SPINE_2003_BY_HAND = [
    ("jra:2003-10-04:KYO:05", "2001300501", 1, None),
    ("jra:2003-10-04:KYO:05", "2001300502", 2, None),
    ("jra:2003-10-04:NAK:02", "2001200201", 1, "2003-10-03T23:50:00Z"),
    ("jra:2003-10-04:NAK:02", "2001200202", 2, "2003-10-03T23:50:00Z"),
    ("jra:2003-10-04:NAK:02", "2001200288", None, "2003-10-03T23:50:00Z"),
    ("jra:2003-10-04:NAK:02", "2001200299", None, "2003-10-03T23:50:00Z"),
    ("jra:2003-10-04:TOK:11", "2000100101", 1, "2003-10-04T06:40:00Z"),
    ("jra:2003-10-04:TOK:11", "2000100102", 2, "2003-10-04T06:40:00Z"),
    ("jra:2003-10-04:TOK:11", "2000100103", 3, "2003-10-04T06:40:00Z"),
    ("jra:2003-12-28:NAK:09", "2001400902", 1, "2003-12-28T05:25:00Z"),
    ("jra:2003-12-28:NAK:09", "2000100101", 4, "2003-12-28T05:25:00Z"),
]


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


@pytest.fixture
def block_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    modules = fs.BlockModules(tmp_path / "blocks", monkeypatch, frame_blocks, spine_block)
    yield modules
    modules.cleanup()


def frame_root(data: Path) -> Path:
    return data / "processed" / "japan" / "frame"


def block_file(data: Path, block: str, year: int) -> Path:
    return frame_root(data) / "runners" / block / f"{year}.parquet"


def build_record(data: Path, block: str, year: int) -> dict:
    return fs.read_json(frame_root(data) / "_build" / f"{block}-{year}.json")


def parquet_files(data: Path) -> set[str]:
    root = frame_root(data)
    return {str(p.relative_to(root)) for p in root.rglob("*.parquet")} if root.exists() else set()


def read_rows(data: Path, block: str, year: int) -> list[dict]:
    return fs.plain_rows(pq.read_table(block_file(data, block, year)))


def keys_of(rows: list[dict]) -> list[tuple]:
    return [tuple(r[k] for k in KEYS) for r in rows]


def head_version() -> str:
    """The code version the ticket names: `git rev-parse HEAD`, else 'unknown'."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def is_text(kind: pa.DataType) -> bool:
    view = getattr(pa.types, "is_string_view", lambda _: False)
    return pa.types.is_string(kind) or pa.types.is_large_string(kind) or view(kind)


def assert_written_plainly(path: Path) -> None:
    """zstd on every column chunk, and no pandas index (no index column, none in the metadata)."""
    meta = pq.read_metadata(path)
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        for c in range(group.num_columns):
            assert group.column(c).compression == "ZSTD", (path, group.column(c).path_in_schema)
    schema = pq.read_schema(path)
    assert not any(name.startswith("__index_level_") for name in schema.names), schema.names
    pandas_meta = (schema.metadata or {}).get(b"pandas")
    if pandas_meta is not None:
        assert json.loads(pandas_meta)["index_columns"] == [], "a pandas index was written"


# ---------------------------------------------------------------------------------------------
# DoD: the spine holds every JRA runner of every development day from 2003-10-04, nothing else
# ---------------------------------------------------------------------------------------------


def test_the_spine_holds_every_jra_runner_from_2003_10_04(data: Path) -> None:
    assert FRAME_START == date(2003, 10, 4)
    fs.write_store(data, SPINE_RACES, SPINE_RUNNERS)

    build_year(2003, blocks=["spine"])

    assert parquet_files(data) == {"runners/spine/2003.parquet"}
    path = block_file(data, "spine", 2003)
    schema = pq.read_schema(path)
    assert schema.names == list(fs.SPINE_COLUMNS)
    for name in ("race_id", "horse_id", "venue"):
        assert is_text(schema.field(name).type), (name, schema.field(name).type)
    assert pa.types.is_date32(schema.field("race_date").type), schema.field("race_date").type
    for name in ("race_no", "horse_no"):
        assert pa.types.is_integer(schema.field(name).type), (name, schema.field(name).type)
    post = schema.field("post_utc").type
    assert pa.types.is_timestamp(post) and post.tz == "UTC", post
    assert schema.field("era_pre_reform").type == pa.int8()
    assert_written_plainly(path)

    rows = read_rows(data, "spine", 2003)
    assert rows == fs.expected_spine(SPINE_RACES, SPINE_RUNNERS, 2003)
    by_hand = [
        (r["race_id"], r["horse_id"], r["horse_no"], r["post_utc"]) for r in rows
    ]  # the ticket's example: TOK:11, 15:40 JST, runners 1 to 3, posts at 06:40 UTC
    assert by_hand == [
        (race_id, horse_id, horse_no, None if post is None else fs.utc(post))
        for race_id, horse_id, horse_no, post in SPINE_2003_BY_HAND
    ]
    assert all(r["era_pre_reform"] == 1 for r in rows)
    assert {r["race_date"] for r in rows} == {date(2003, 10, 4), date(2003, 12, 28)}
    assert all(r["venue"] == r["race_id"].split(":")[2] for r in rows)
    assert all(r["race_no"] == int(r["race_id"].split(":")[3]) for r in rows)
    assert build_record(data, "spine", 2003)["rows"] == len(SPINE_2003_BY_HAND)

    # build_spine itself returns the same rows, in the same order
    frame = spine_block.build_spine(2003)
    assert list(frame.columns) == list(fs.SPINE_COLUMNS)
    assert [tuple(row) for row in frame[list(KEYS)].itertuples(index=False)] == keys_of(rows)

    # the next year starts on January 1
    build_year(2004, blocks=["spine"])
    assert keys_of(read_rows(data, "spine", 2004)) == [
        ("jra:2004-01-05:KYO:01", "2001500101"),
        ("jra:2004-01-05:KYO:01", "2001500102"),
    ]

    spine = frame_blocks.registry()["spine"]
    assert isinstance(spine, Block) and spine.name == "spine" and spine.panel == "runners"
    declared = spine.columns()
    assert [c.name for c in declared] == list(fs.SPINE_COLUMNS)
    assert {c.name for c in declared if c.kind == "key"} == set(KEYS)


# ---------------------------------------------------------------------------------------------
# DoD: no holdout day's row is in any file, and no holdout day's row group of a source is read
# ---------------------------------------------------------------------------------------------

HELD = frozenset({date(2004, 1, 11), date(2004, 1, 18)})
HOLDOUT_RACES = (
    Race("jra:2004-01-10:TOK:01", "10:05"),
    Race("jra:2004-01-10:TOK:02", "10:35"),
    Race("jra:2004-01-11:NAK:01", "10:10"),
    Race("jra:2004-01-11:NAK:05", "12:20"),
    Race("jra:2004-01-17:KYO:03", "11:00"),
    Race("jra:2004-01-18:KYO:07", "13:00"),
)
HOLDOUT_RUNNERS = (
    Runner("jra:2004-01-10:TOK:01", "2000200101", 1),
    Runner("jra:2004-01-10:TOK:01", "2000200102", 2),
    Runner("jra:2004-01-10:TOK:01", "2000200103", 3),
    Runner("jra:2004-01-10:TOK:02", "2000200201", 1),
    Runner("jra:2004-01-10:TOK:02", "2000200202", 2),
    Runner("jra:2004-01-11:NAK:01", "2000300101", 1),
    Runner("jra:2004-01-11:NAK:01", "2000300102", 2),
    Runner("jra:2004-01-11:NAK:01", "2000200101", 3),
    Runner("jra:2004-01-11:NAK:05", "2000300501", 1),
    Runner("jra:2004-01-11:NAK:05", "2000300502", 2),
    Runner("jra:2004-01-17:KYO:03", "2000400301", 1),
    Runner("jra:2004-01-17:KYO:03", "2000400302", 2),
    Runner("jra:2004-01-18:KYO:07", "2000500701", 1),
    Runner("jra:2004-01-18:KYO:07", "2000400301", 2),
)


def test_holdout_days_never_reach_the_spine_and_their_row_groups_are_not_read(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = fs.write_store(data, HOLDOUT_RACES, HOLDOUT_RUNNERS, pad_day=date(2005, 12, 25))
    want = fs.expected_spine(HOLDOUT_RACES, HOLDOUT_RUNNERS, 2004, held=HELD)
    assert {r["race_date"] for r in want} == {date(2004, 1, 10), date(2004, 1, 17)}

    with monkeypatch.context() as mp:
        asked = fs.stand_in(mp, HELD)
        spy = fs.ByteSpy(mp, folder)
        frame = spine_block.build_spine(2004)

        assert HELD <= set(asked), "the holdout rule was not asked about the held days"
        assert [tuple(row) for row in frame[list(KEYS)].itertuples(index=False)] == keys_of(want)
        for name in ("runners.parquet", "races.parquet"):
            layout, read = spy.groups_read(name)
            held_groups = {g for g, days in enumerate(layout.days) if days & HELD}
            dev_groups = {
                g
                for g, days in enumerate(layout.days)
                if days and min(days).year == 2004 and not days & HELD
            }
            assert len(held_groups) == 2 and len(dev_groups) == 2, (name, layout.days)
            assert not layout.touched(layout.footer) & held_groups, (
                f"{name}: the fixture is too small, its footer read covers a held day"
            )
            assert not read & held_groups, (
                f"{name}: the spine read opened the row groups of holdout days "
                f"{sorted(d.isoformat() for g in read & held_groups for d in layout.days[g])}"
            )
            assert dev_groups <= read, (
                f"{name}: the development days' row groups were not read through the store "
                "reader's handle"
            )

        build_year(2004, blocks=["spine"])

    rows = read_rows(data, "spine", 2004)
    assert rows == want
    assert not {r["race_date"] for r in rows} & HELD
    assert parquet_files(data) == {"runners/spine/2004.parquet"}


# ---------------------------------------------------------------------------------------------
# DoD: two builds of the same inputs write identical bytes
# ---------------------------------------------------------------------------------------------


def assert_no_wall_time(record: dict) -> None:
    now = time.time()
    days = {date.today(), datetime.now(timezone.utc).date()}
    for leaf in fs.json_leaves(record):
        if isinstance(leaf, str):
            assert not any(day.isoformat() in leaf for day in days), f"a wall time: {leaf!r}"
        elif isinstance(leaf, (int, float)) and not isinstance(leaf, bool):
            for seconds in (leaf, leaf / 1000):
                assert abs(seconds - now) > 2 * 86400, f"a wall-clock stamp: {leaf!r}"


def test_a_rebuild_writes_identical_bytes(
    tmp_path: Path, data: Path, monkeypatch: pytest.MonkeyPatch, block_modules
) -> None:
    spec = fs.block_spec("stable_probe")
    block_modules.add("zz_stable", spec)
    folder = fs.write_store(data, SPINE_RACES, SPINE_RUNNERS)

    build_year(2003)
    first = fs.files_under(frame_root(data))
    assert set(first) == {
        "runners/spine/2003.parquet",
        "runners/stable_probe/2003.parquet",
        "_build/spine-2003.json",
        "_build/stable_probe-2003.json",
    }
    build_year(2003)
    assert fs.files_under(frame_root(data)) == first, "a rebuild of the same inputs changed bytes"

    inputs = {
        hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("runners.parquet", "races.parquet")
    }
    for block in ("spine", "stable_probe"):
        record = build_record(data, block, 2003)
        assert_no_wall_time(record)
        assert record["code_version"] == head_version()
        assert record["rows"] == len(SPINE_2003_BY_HAND)
    leaves = fs.json_leaves(build_record(data, "spine", 2003))
    for digest in inputs:
        assert any(isinstance(v, str) and digest in v for v in leaves), "an input sha256 is missing"

    # The same inputs under another data dir: the same Parquet bytes.
    other = (tmp_path / "other").resolve()
    fs.write_store(other, SPINE_RACES, SPINE_RUNNERS)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(other))
    build_year(2003)
    again = fs.files_under(frame_root(other))
    for name in ("runners/spine/2003.parquet", "runners/stable_probe/2003.parquet"):
        assert again[name] == first[name], name
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))

    # Changed inputs whose swap fails: the earlier files stay whole and no stray file is left.
    changed = (*SPINE_RUNNERS, Runner("jra:2003-10-04:TOK:11", "2000100104", 4))
    fs.write_store(data, SPINE_RACES, changed)

    def refuse(*args, **kwargs):
        raise OSError("refused")

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", refuse)
        with pytest.raises(OSError):
            build_year(2003)
    assert fs.files_under(frame_root(data)) == first

    build_year(2003)
    changed_files = fs.files_under(frame_root(data))
    assert changed_files["runners/spine/2003.parquet"] != first["runners/spine/2003.parquet"]
    assert read_rows(data, "spine", 2003) == fs.expected_spine(SPINE_RACES, changed, 2003)
    assert build_record(data, "spine", 2003)["rows"] == len(SPINE_2003_BY_HAND) + 1
    build_year(2003)
    assert fs.files_under(frame_root(data)) == changed_files


# ---------------------------------------------------------------------------------------------
# DoD: a block module added under frame/blocks/ is built without any other file changing
# ---------------------------------------------------------------------------------------------


def test_a_block_module_is_discovered_and_built(data: Path, block_modules) -> None:
    early = fs.block_spec("early_probe")
    late = fs.block_spec("late_probe", first_year=2004)
    twin = fs.block_spec("twin_probe", value_column="twin_count")
    block_modules.add("aaa_probe", early)
    block_modules.add("zzz_probe", late, twin)
    fs.write_store(data, SPINE_RACES, SPINE_RUNNERS)

    registry = frame_blocks.registry()
    names = list(registry)
    assert {"spine", "early_probe", "late_probe", "twin_probe"} <= set(names)
    order = [names.index(n) for n in ("early_probe", "spine", "late_probe", "twin_probe")]
    assert order == sorted(order), f"not in module name order: {names}"
    assert all(isinstance(registry[n], Block) for n in names)
    assert registry["late_probe"].first_year == 2004

    build_year(2003)
    assert parquet_files(data) == {
        "runners/spine/2003.parquet",
        "runners/early_probe/2003.parquet",
        "runners/twin_probe/2003.parquet",
    }, "late_probe starts in 2004"
    build_year(2004)
    assert parquet_files(data) == {
        f"runners/{block}/{year}.parquet"
        for block in ("spine", "early_probe", "twin_probe")
        for year in (2003, 2004)
    } | {"runners/late_probe/2004.parquet"}

    for year in (2003, 2004):
        spine = fs.expected_spine(SPINE_RACES, SPINE_RUNNERS, year)
        for spec in (early, twin) + ((late,) if year >= 2004 else ()):
            want = fs.probe_rows(spine, spec, year)
            path = block_file(data, spec["name"], year)
            assert pq.read_schema(path).names == list(want[0]), (spec["name"], year)
            assert read_rows(data, spec["name"], year) == want, (spec["name"], year)
            assert_written_plainly(path)
            assert build_record(data, spec["name"], year)["rows"] == len(spine)


# ---------------------------------------------------------------------------------------------
# Outline 5: a runners block holds exactly the spine's keys, in the spine's order
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["reversed", "missing", "extra", "renamed"])
def test_a_block_whose_keys_do_not_match_the_spine_is_refused(
    data: Path, block_modules, mode: str
) -> None:
    name = f"misfit_{mode}"
    block_modules.add(f"zz_m_{mode}", fs.block_spec(name, mode=mode))
    fs.write_store(data, SPINE_RACES, SPINE_RUNNERS)

    with pytest.raises(ValueError, match=name):
        build_year(2003, blocks=[name])
    assert not block_file(data, name, 2003).exists()


# ---------------------------------------------------------------------------------------------
# Outline 2: a block or column name is declared once over all the block modules
# ---------------------------------------------------------------------------------------------

DUPLICATES = {
    # case: (modules and their block specs, the modules the error names; none: accepted)
    "a-column-in-two-modules": (
        {
            "zz_dup_one": [fs.block_spec("dup_alpha", value_column="dup_value")],
            "zz_dup_two": [fs.block_spec("dup_beta", value_column="dup_value")],
        },
        ("zz_dup_one", "zz_dup_two"),
    ),
    "a-block-name-in-two-modules": (
        {
            "zz_dup_one": [fs.block_spec("dup_same", value_column="one_value")],
            "zz_dup_two": [fs.block_spec("dup_same", value_column="two_value")],
        },
        ("zz_dup_one", "zz_dup_two"),
    ),
    "a-column-of-the-spine": (
        {"zz_dup_two": [fs.block_spec("dup_beta", value_column="post_utc")]},
        ("spine", "zz_dup_two"),
    ),
    "only-the-keys-shared": (
        {
            "zz_dup_one": [fs.block_spec("dup_alpha", value_column="alpha_value")],
            "zz_dup_two": [fs.block_spec("dup_beta", value_column="beta_value")],
        },
        (),
    ),
}


@pytest.mark.parametrize("case", list(DUPLICATES))
def test_a_column_name_in_two_blocks_is_refused(data: Path, block_modules, case: str) -> None:
    modules, named = DUPLICATES[case]
    for module, specs in modules.items():
        block_modules.add(module, *specs)
    fs.write_store(data, SPINE_RACES, SPINE_RUNNERS)

    if not named:
        registry = frame_blocks.registry()
        assert {"spine", "dup_alpha", "dup_beta"} <= set(registry)
        return
    with pytest.raises(ValueError) as refused:
        frame_blocks.registry()
    for module in named:
        assert module in str(refused.value), f"the error does not name {module}: {refused.value}"
    with pytest.raises(ValueError):
        build_year(2003)


# ---------------------------------------------------------------------------------------------
# D10 as amended: era_pre_reform is 1 before 2014-06-07, else 0
# ---------------------------------------------------------------------------------------------

ERA_RACES = (
    Race("jra:2003-10-04:TOK:11", "15:40"),
    Race("jra:2014-01-05:NAK:01", "10:01"),
    Race("jra:2014-06-01:TOK:01", "9:50"),
    Race("jra:2014-06-06:TOK:12", "16:20"),
    Race("jra:2014-06-07:TOK:01", "9:50"),
    Race("jra:2014-06-07:HSN:02", "10:20"),
    Race("jra:2014-06-08:HSN:01", "9:55"),
    Race("jra:2014-12-28:NAK:11", "15:25"),
    Race("jra:2015-01-04:KYO:01", "10:05"),
)
ERA_RUNNERS = tuple(
    Runner(race.race_id, f"20{k:02d}0000{n}", n) for k, race in enumerate(ERA_RACES) for n in (1, 2)
)


def test_era_pre_reform_marks_races_before_2014_06_07(data: Path) -> None:
    fs.write_store(data, ERA_RACES, ERA_RUNNERS)
    eras: dict[date, set[int]] = {}
    for year in (2003, 2014, 2015):
        build_year(year, blocks=["spine"])
        path = block_file(data, "spine", year)
        assert pq.read_schema(path).field("era_pre_reform").type == pa.int8()
        rows = read_rows(data, "spine", year)
        assert rows == fs.expected_spine(ERA_RACES, ERA_RUNNERS, year)
        for row in rows:
            eras.setdefault(row["race_date"], set()).add(row["era_pre_reform"])
    assert eras == {
        date(2003, 10, 4): {1},
        date(2014, 1, 5): {1},
        date(2014, 6, 1): {1},
        date(2014, 6, 6): {1},
        date(2014, 6, 7): {0},
        date(2014, 6, 8): {0},
        date(2014, 12, 28): {0},
        date(2015, 1, 4): {0},
    }


# ---------------------------------------------------------------------------------------------
# Outline 4: a null horse_id is dropped and counted; a repeated (race_id, horse_id) is refused
# ---------------------------------------------------------------------------------------------

KEY_RACES = (
    Race("jra:2005-05-01:TOK:01", "10:01"),
    Race("jra:2005-05-01:TOK:02", "10:30"),
    Race("jra:2005-05-08:TOK:01", "10:01"),
    Race("jra:2006-02-05:KOK:03", "11:05"),
    Race("jra:2007-03-04:HSN:04", "11:45"),
    Race("jra:2008-04-06:CKY:05", "12:15"),
    Race("jra:2009-05-10:NII:06", "12:45"),
)
KEY_RUNNERS = (
    Runner("jra:2005-05-01:TOK:01", "2003000001", 1),
    Runner("jra:2005-05-01:TOK:01", None, 2),
    Runner("jra:2005-05-01:TOK:01", "2003000002", 3),
    Runner("jra:2005-05-01:TOK:02", None, 1),
    Runner("jra:2005-05-01:TOK:02", None, 2),
    Runner("jra:2005-05-01:TOK:02", "2003000003", 3),
    Runner("jra:2005-05-08:TOK:01", "2003000001", 2),  # the same horse in another race
    Runner("jra:2006-02-05:KOK:03", "2004000004", 1),
    Runner("jra:2006-02-05:KOK:03", None, 2),
    Runner("jra:2007-03-04:HSN:04", "2005000005", 1),
    Runner("jra:2007-03-04:HSN:04", "2005000006", 2),
    Runner("jra:2008-04-06:CKY:05", "2006000007", 1),
    Runner("jra:2008-04-06:CKY:05", "2006000007", 2),  # repeated: another horse_no
    Runner("jra:2009-05-10:NII:06", "2007000008", 1),
    Runner("jra:2009-05-10:NII:06", "2007000008", 1),  # repeated: the same row twice
)


def test_a_null_horse_id_is_dropped_and_counted_and_a_repeated_key_is_refused(
    data: Path,
) -> None:
    fs.write_store(data, KEY_RACES, KEY_RUNNERS)
    for year, rows_written, dropped in ((2005, 4, 3), (2006, 1, 1), (2007, 2, 0)):
        build_year(year, blocks=["spine"])
        rows = read_rows(data, "spine", year)
        assert rows == fs.expected_spine(KEY_RACES, KEY_RUNNERS, year)
        assert len(rows) == rows_written and all(r["horse_id"] is not None for r in rows)
        record = build_record(data, "spine", year)
        assert record["rows"] == rows_written
        assert record["counts"]["null_horse_id"] == dropped, year

    for year in (2008, 2009):
        with pytest.raises(ValueError):
            spine_block.build_spine(year)
        with pytest.raises(ValueError):
            build_year(year, blocks=["spine"])
        assert not block_file(data, "spine", year).exists()


# ---------------------------------------------------------------------------------------------
# DoD (D21): an output inside the repository is refused before anything is written
# ---------------------------------------------------------------------------------------------


def test_an_output_inside_the_repository_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    data = (tmp_path / "data").resolve()
    fs.write_store(data, SPINE_RACES, SPINE_RUNNERS)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))

    # The frame dir resolves into the repository through a symlink: refused, nothing written.
    target = repo / "frame"
    target.mkdir()
    link = frame_root(data)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    before = fs.tree(tmp_path)
    with pytest.raises(paths.DataDirInsideRepo):
        frame_dir()
    with pytest.raises(paths.DataDirInsideRepo):
        build_year(2003, blocks=["spine"])
    assert fs.tree(tmp_path) == before
    assert not any(target.iterdir())

    # The data dir itself inside the repository: refused, nothing written.
    inside = repo / "data"
    fs.write_store(inside, SPINE_RACES, SPINE_RUNNERS)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(inside))
    before = fs.tree(tmp_path)
    with pytest.raises(paths.DataDirInsideRepo):
        build_year(2003, blocks=["spine"])
    assert fs.tree(tmp_path) == before

    # Outside the repository: the frame lives under the data dir, and the build writes there.
    link.unlink()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    assert frame_dir().resolve() == frame_root(data).resolve()
    build_year(2003, blocks=["spine"])
    assert parquet_files(data) == {"runners/spine/2003.parquet"}
    assert not any(target.iterdir())


# ---------------------------------------------------------------------------------------------
# Outline 6: horsetrack japan frame build [--year YYYY ...] [--block NAME ...]
# ---------------------------------------------------------------------------------------------

CLI_RACES = (
    Race("jra:2003-10-03:NAK:01", "10:00"),
    Race("jra:2003-10-04:TOK:11", "15:40"),
    Race("jra:2004-05-02:KYO:03", "11:00"),
    Race("jra:2004-11-28:TOK:12", "16:20"),
    Race("jra:2005-04-03:HSN:01", "9:50"),
)
CLI_RUNNERS = (
    Runner("jra:2003-10-03:NAK:01", "2001900001", 1),
    *(Runner("jra:2003-10-04:TOK:11", f"200010010{n}", n) for n in (1, 2, 3)),
    *(Runner("jra:2004-05-02:KYO:03", f"200110030{n}", n) for n in (1, 2)),
    *(Runner("jra:2004-11-28:TOK:12", f"200111120{n}", n) for n in (1, 2)),
    *(Runner("jra:2005-04-03:HSN:01", f"200204010{n}", n) for n in (1, 2)),
)
CLI_ROWS = {2003: 3, 2004: 4, 2005: 2}


def invoke(*args: str):
    result = CliRunner().invoke(app, ["japan", "frame", "build", *args])
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def assert_reported(output: str, year: int, block: str, rows: int) -> None:
    """Some output line names the year, the block and the rows written, each as a word."""
    want = {str(year), block, str(rows)}
    assert any(want <= set(re.findall(r"\w+", line)) for line in output.splitlines()), (
        f"no line reports {rows} rows of {block} in {year}:\n{output}"
    )


def test_the_build_command_builds_the_named_years_and_blocks(data: Path, block_modules) -> None:
    probe = fs.block_spec("cli_probe", first_year=2004)
    block_modules.add("zz_cli", probe)
    fs.write_store(data, CLI_RACES, CLI_RUNNERS)

    output = invoke("--year", "2004", "--block", "spine")
    assert parquet_files(data) == {"runners/spine/2004.parquet"}
    assert_reported(output, 2004, "spine", CLI_ROWS[2004])

    # No --year: every year from the block's first year to the last race year (2003 to 2005).
    output = invoke("--block", "spine")
    assert parquet_files(data) == {f"runners/spine/{year}.parquet" for year in CLI_ROWS}
    for year, rows in CLI_ROWS.items():
        assert_reported(output, year, "spine", rows)
        assert read_rows(data, "spine", year) == fs.expected_spine(CLI_RACES, CLI_RUNNERS, year)

    output = invoke("--year", "2005", "--block", "cli_probe")
    probes = {p for p in parquet_files(data) if p.startswith("runners/cli_probe/")}
    assert probes == {"runners/cli_probe/2005.parquet"}
    assert_reported(output, 2005, "cli_probe", CLI_ROWS[2005])

    # cli_probe starts in 2004: no 2003 file.
    output = invoke("--block", "cli_probe", "--block", "spine")
    assert parquet_files(data) == {f"runners/spine/{year}.parquet" for year in CLI_ROWS} | {
        "runners/cli_probe/2004.parquet",
        "runners/cli_probe/2005.parquet",
    }
    for year in (2004, 2005):
        assert_reported(output, year, "cli_probe", CLI_ROWS[year])
        spine = fs.expected_spine(CLI_RACES, CLI_RUNNERS, year)
        assert read_rows(data, "cli_probe", year) == fs.probe_rows(spine, probe, year)
