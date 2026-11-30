"""Ticket #895: `horsetrack japan frame check`, the checks of the built frame files.

Contract pinned here (the coder follows it):

- `horsetrack.countries.japan.frame.check.check_frame(years=None, *, blocks=None) -> CheckResult`.
  `years` is a sequence of race years (None: every year with a built file); `blocks` a mapping of
  block name to `spec.Block` as `frame.blocks.registry()` returns it (None: `registry()`). It
  reads the built files under `spec.frame_dir()`, `<panel>/<block>/<YYYY>.parquet`, of those
  years. The result has `failures` and `warnings`, each a sequence of str; no failure means the
  frame passes. Each failure names its file by a path containing its frame-relative path (such as
  `runners/rich/2003.parquet`) and names the columns, or the race days, at fault. A failure of one
  file never names another file. The checks:
  - every file holds exactly its block's declared columns: each missing one and each extra one is
    named (a column another block declares is still extra in this one);
  - a `runners` file holds the spine file's keys `(race_id, horse_id)` of the same year in the
    spine's order, and no key repeats (the spine file included);
  - no `race_date` in any file is a holdout day, by `horsetrack.core.eval.holdout.is_holdout_day`
    looked up at call time (these tests stand in for it, as the frame build's tests do);
  - a `has_` column holds only 0 and 1 (a null is neither), and a row with `has_<block>` 0 holds
    nulls in every feature column of its block (a 1 row may hold nulls).
  As warnings, never failures: each block's source files whose Parquet row groups mix a holdout day
  with development days, from the footers' race_date statistics. A warning names the block and
  the source file by a path containing its data-dir-relative path (`jravan/runners.parquet`).
- `horsetrack japan frame check [--year YYYY ...]` runs `check_frame` over the named years (default
  all), writes its failures and warnings to `paths.reports_dir() / "frame-check.md"` (looked up at
  call time) through `core.eval.reports.write_report`, and exits 1 when there is any failure,
  else 0 (warnings included).

All data is synthetic and under tmp_path (HORSETRACK_DATA_DIR points there); the blocks are the
real spine plus the tests' own `rich` and `probe` blocks (frame_dict_synth, frame_synth). Each test
builds a clean frame of 2003 and 2004 and then breaks one file by hand.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pyarrow as pa
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths

# isort: split
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import spine as spine_block

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.check import check_frame

# isort: split
import frame_dict_synth as fd
import frame_synth as fs

FILES = [(block, year) for block in ("spine", fd.RICH, fd.PROBE) for year in fd.YEARS]


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


@pytest.fixture(autouse=True)
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository root of the test's own, so no test writes into the real tree."""
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    monkeypatch.setattr(env, "repo_root", lambda: root)
    return root


@pytest.fixture
def block_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    modules = fs.BlockModules(tmp_path / "blocks", monkeypatch, frame_blocks, spine_block)
    yield modules
    modules.cleanup()


def invoke(*args: str):
    return CliRunner().invoke(app, ["japan", "frame", "check", *args])


def report_text(data: Path) -> str:
    return (data / "reports" / "frame-check.md").read_text(encoding="utf-8")


def naming(messages, text: str) -> list[str]:
    return [m for m in messages if text in m]


def other_files(block: str, year: int) -> list[str]:
    return [fd.relative(b, y) for b, y in FILES if (b, y) != (block, year)]


def set_cell(table: pa.Table, column: str, row: int, value: object) -> pa.Table:
    i = table.column_names.index(column)
    values = table.column(column).to_pylist()
    values[row] = value
    return table.set_column(i, table.schema.field(i), pa.array(values, table.schema.field(i).type))


def assert_fails_only(data: Path, block: str, year: int, named: list[str]) -> list[str]:
    """`check_frame` fails the file of (block, year), naming each of `named`, and no other file."""
    result = check_frame()
    bad = naming(result.failures, fd.relative(block, year))
    assert bad, f"no failure names {fd.relative(block, year)}: {list(result.failures)}"
    for text in named:
        assert naming(bad, text), f"no failure of {fd.relative(block, year)} names {text}: {bad}"
    for other in other_files(block, year):
        assert not naming(result.failures, other), (other, list(result.failures))
    return bad


# ---------------------------------------------------------------------------------------------
# A clean build passes
# ---------------------------------------------------------------------------------------------


def test_check_passes_a_clean_build(
    data: Path, block_modules, monkeypatch: pytest.MonkeyPatch
) -> None:
    fd.build(data, block_modules)
    # the clean build holds has_rich zero rows (nulls) and has_rich one rows with a null avail
    rich = fd.read(fd.built_file(data, fd.RICH, 2003)).to_pylist()
    assert [r["has_rich"] for r in rich] == [fd.rich_has(i) for i in range(fd.ROWS[2003])]
    assert all(r["rich_weight"] is None for r in rich if r["has_rich"] == 0)
    assert any(r["has_rich"] == 1 and r["rich_avail_utc"] is None for r in rich)

    result = check_frame()
    assert list(result.failures) == []
    assert list(result.warnings) == []
    for years in ([2003], [2004], [2003, 2004]):
        assert list(check_frame(years).failures) == [], years

    spy = fd.ReportSpy(monkeypatch)
    out = invoke()
    assert out.exit_code == 0, out.output
    report = data / "reports" / "frame-check.md"
    assert report.is_file(), f"no report at {report}"
    assert report.resolve() in spy.paths(), (
        f"the report was not written by write_report: {spy.calls}"
    )
    out = invoke("--year", "2004")
    assert out.exit_code == 0, out.output


# ---------------------------------------------------------------------------------------------
# DoD: the check fails a file with an undeclared or a missing column
# ---------------------------------------------------------------------------------------------

# (block, year, columns dropped, columns added)
COLUMN_CASES = {
    "missing-feature": (fd.RICH, 2003, ["rich_grade"], []),
    "extra-column": (fd.RICH, 2004, [], ["rich_extra"]),
    "missing-and-extra-in-the-spine": ("spine", 2003, ["horse_no"], ["spine_extra"]),
    "missing-has-flag": (fd.PROBE, 2004, ["has_probe"], []),
    "another-blocks-column": (fd.PROBE, 2003, [], ["rich_weight"]),
    "two-missing": (fd.RICH, 2004, ["rich_weight", "y_rich_finish"], []),
}


@pytest.mark.parametrize("case", list(COLUMN_CASES))
def test_check_fails_an_undeclared_or_missing_column(data: Path, block_modules, case: str) -> None:
    block, year, dropped, added = COLUMN_CASES[case]
    fd.build(data, block_modules)
    path = fd.built_file(data, block, year)
    table = fd.read(path).drop_columns(dropped)
    for k, name in enumerate(added):
        table = table.append_column(name, pa.array([100 + k] * table.num_rows, pa.int64()))
    fd.rewrite(path, table)

    assert_fails_only(data, block, year, [*dropped, *added])

    other = 2003 if year == 2004 else 2004
    assert list(check_frame([other]).failures) == []
    assert naming(check_frame([year]).failures, fd.relative(block, year))

    out = invoke()
    assert out.exit_code == 1, out.output
    text = report_text(data)
    assert fd.relative(block, year) in text
    for name in [*dropped, *added]:
        assert name in text, f"the report does not name {name}"
    out = invoke("--year", str(other))
    assert out.exit_code == 0, out.output


# ---------------------------------------------------------------------------------------------
# A runners file holds the spine's keys in the spine's order, and no key repeats
# ---------------------------------------------------------------------------------------------


def reversed_rows(table: pa.Table) -> pa.Table:
    return table.take(pa.array(range(table.num_rows - 1, -1, -1)))


def swapped_rows(table: pa.Table) -> pa.Table:
    order = list(range(table.num_rows))
    order[0], order[1] = order[1], order[0]
    return table.take(pa.array(order))


def repeated_key(table: pa.Table) -> pa.Table:
    first = table.slice(0, 1).to_pylist()[0]
    table = set_cell(table, "race_id", 1, first["race_id"])
    return set_cell(table, "horse_id", 1, first["horse_id"])


def dropped_last(table: pa.Table) -> pa.Table:
    return table.slice(0, table.num_rows - 1)


def repeated_row(table: pa.Table) -> pa.Table:
    return pa.concat_tables([table, table.slice(0, 1)])


ORDER_CASES = {
    "reversed": (fd.RICH, 2003, reversed_rows, True),
    "two-rows-swapped": (fd.PROBE, 2004, swapped_rows, True),
    "a-key-repeated": (fd.RICH, 2004, repeated_key, True),
    "a-row-missing": (fd.PROBE, 2003, dropped_last, True),
    # a repeated spine row: the blocks of that year no longer match it either
    "a-spine-row-repeated": ("spine", 2004, repeated_row, False),
}


@pytest.mark.parametrize("case", list(ORDER_CASES))
def test_check_fails_rows_out_of_spine_order(data: Path, block_modules, case: str) -> None:
    block, year, change, only = ORDER_CASES[case]
    fd.build(data, block_modules)
    path = fd.built_file(data, block, year)
    fd.rewrite(path, change(fd.read(path)))

    if only:
        assert_fails_only(data, block, year, [])
    else:
        result = check_frame()
        assert naming(result.failures, fd.relative(block, year)), list(result.failures)
        assert not naming(result.failures, fd.relative(block, 2003 if year == 2004 else 2004))

    out = invoke()
    assert out.exit_code == 1, out.output
    assert fd.relative(block, year) in report_text(data)


# ---------------------------------------------------------------------------------------------
# has_ is 0 or 1, and a has_ = 0 row holds only nulls in its block's feature columns
# ---------------------------------------------------------------------------------------------

# (block, year, {row: {column: value}}, the column a failure names, or None for a clean file)
HAS_CASES = {
    "weight-on-a-zero-row": (fd.RICH, 2003, {2: {"rich_weight": 123.5}}, "rich_weight"),
    "grade-on-a-zero-row": (fd.RICH, 2004, {5: {"rich_grade": "Z"}}, "rich_grade"),
    "has-two": (fd.RICH, 2003, {0: {"has_rich": 2}}, "has_rich"),
    "has-null": (fd.RICH, 2004, {1: {"has_rich": None}}, "has_rich"),
    "has-minus-one": (fd.PROBE, 2003, {0: {"has_probe": -1}}, "has_probe"),
    "probe-value-on-a-zero-row": (
        fd.PROBE,
        2004,
        {3: {"has_probe": 0}},
        "probe_value",
    ),
    # clean: a one row may hold nulls, and a row turned zero with all its block's values nulled
    "null-on-a-one-row": (fd.RICH, 2003, {0: {"rich_weight": None, "rich_grade": None}}, None),
    "zero-row-all-null": (
        fd.RICH,
        2003,
        {
            3: {
                "has_rich": 0,
                "rich_avail_utc": None,
                "rich_weight": None,
                "rich_grade": None,
                "y_rich_finish": None,
            }
        },
        None,
    ),
}


@pytest.mark.parametrize("case", list(HAS_CASES))
def test_check_fails_a_has_zero_row_with_values(data: Path, block_modules, case: str) -> None:
    block, year, changes, named = HAS_CASES[case]
    fd.build(data, block_modules)
    path = fd.built_file(data, block, year)
    table = fd.read(path)
    for row, cells in changes.items():
        for column, value in cells.items():
            table = set_cell(table, column, row, value)
    fd.rewrite(path, table)

    out = invoke()
    if named is None:
        assert list(check_frame().failures) == []
        assert out.exit_code == 0, out.output
        return
    assert_fails_only(data, block, year, [named])
    assert out.exit_code == 1, out.output
    assert named in report_text(data)


# ---------------------------------------------------------------------------------------------
# D14: no race_date in any file is a holdout day
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("held", [date(2003, 11, 15), date(2004, 1, 10)])
def test_check_fails_a_holdout_day_in_a_file(
    data: Path, block_modules, monkeypatch: pytest.MonkeyPatch, held: date
) -> None:
    fd.build(data, block_modules)  # by the real holdout rule: no day of 2003 or 2004 is held
    assert list(check_frame().failures) == []

    with monkeypatch.context() as mp:
        # a day the frame does not hold, held: still clean
        fs.stand_in(mp, frozenset({date(2004, 1, 12)}))
        assert list(check_frame().failures) == []

    with monkeypatch.context() as mp:
        asked = fs.stand_in(mp, frozenset({held}))
        assert_fails_only(data, "spine", held.year, [held.isoformat()])
        assert held in asked, "the holdout rule was not asked about the held day"

        out = invoke()
        assert out.exit_code == 1, out.output
        assert held.isoformat() in report_text(data)
        other = 2003 if held.year == 2004 else 2004
        out = invoke("--year", str(other))
        assert out.exit_code == 0, out.output


# ---------------------------------------------------------------------------------------------
# Warnings: a block's source whose row groups mix a holdout day with development days
# ---------------------------------------------------------------------------------------------


def test_check_warns_on_a_source_with_a_mixed_holdout_row_group(
    data: Path, block_modules, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = frozenset({date(2004, 1, 11)})
    folder = fs.write_store(data, fd.RACES, fd.RUNNERS)
    # runners: 2004-01-10 (development) and 2004-01-11 (held) share a row group; races: two
    # development days share one, which mixes no holdout day
    fd.merge_days_in_one_group(folder, "runners", fd.DAYS[2004])
    fd.merge_days_in_one_group(folder, "races", fd.DAYS[2003])

    with monkeypatch.context() as mp:
        fs.stand_in(mp, held)
        fd.build(data, block_modules, store=False)
        spine_2004 = fd.read(fd.built_file(data, "spine", 2004)).to_pylist()
        assert {r["race_date"] for r in spine_2004} == {date(2004, 1, 10)}

        result = check_frame()
        assert list(result.failures) == []
        mixed = naming(result.warnings, "jravan/runners.parquet")
        assert naming(mixed, "spine"), f"no warning names the spine's runners: {result.warnings}"
        assert not naming(result.warnings, "jravan/races.parquet"), list(result.warnings)

        spy = fd.ReportSpy(mp)
        out = invoke()
        assert out.exit_code == 0, out.output
        assert (data / "reports" / "frame-check.md").resolve() in spy.paths()
        assert "jravan/runners.parquet" in report_text(data)

    # by the real rule no day of 2004 is held: nothing is mixed
    result = check_frame()
    assert list(result.failures) == []
    assert list(result.warnings) == []
