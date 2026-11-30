"""Ticket #895: the master frame's data dictionary and its `dictionary` command.

Contract pinned here (the coder follows it):

- `horsetrack.countries.japan.frame.dictionary.dictionary(blocks=None) -> pd.DataFrame`. `blocks`
  is a mapping of block name to `spec.Block`, as `frame.blocks.registry()` returns it; None means
  `registry()`, called then. The frame has exactly the columns `column, block, panel, kind, dtype,
  source, rule, approximations, note`, in that order, and one row per declared column of every
  block (`Block.columns()`): blocks in the mapping's order, each block's columns in declared order,
  so a key column has a row in every block that declares it. `block` is the block's name, `panel`
  the block's panel, and `kind, dtype, source, rule, note` the `Column`'s fields; `approximations`
  holds the Column's approximations (a tuple or list, or a string of them joined by commas; empty
  when there are none).
- `resolve(columns, blocks=None) -> dict[str, str]`: each column named to the block declaring it
  (a key column, `race_id` or `horse_id`, to `"spine"`). A column no block declares is a KeyError
  naming it.
- `horsetrack japan frame dictionary [--write-doc]` writes the private report
  `paths.reports_dir() / "frame-dictionary.md"` (looked up at call time) through
  `core.eval.reports.write_report(..., sources=("jravan", "jrdb"))`: the dictionary plus each
  column's non-null share per year of the built files. A share may be written as a fraction with
  two to four decimals (`0.69`), a percentage with none or one (`69%`, `69.2%`) or a count over the
  rows (`9/13`). A report path inside the repository is refused (write_report raises
  LicensedOutputInRepo): the command exits non-zero and writes nothing there.
- `--write-doc` also writes `env.repo_root() / "docs" / "specs" / "frame-dictionary.md"`
  (`horsetrack.core.env.repo_root`, looked up at call time; these tests point it at a folder of
  their own): the dictionary's rows (names, kinds, dtypes, sources, rules, notes) and no figure from
  the data. Without `--write-doc` no doc is written.

All data is synthetic and under tmp_path (HORSETRACK_DATA_DIR points there); the blocks are the
real spine plus the tests' own `rich` and `probe` blocks (frame_dict_synth, frame_synth).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths

# isort: split
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import spine as spine_block

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.dictionary import dictionary, resolve

# isort: split
import frame_dict_synth as fd
import frame_synth as fs

FIELDS = ["column", "block", "panel", "kind", "dtype", "source", "rule", "approximations", "note"]
NUMBER = re.compile(r"\d+(?:\.\d+)?")


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


@pytest.fixture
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


def approx(value: object) -> tuple[str, ...]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)  # type: ignore[arg-type]


def declared(blocks: dict) -> list[dict]:
    """The dictionary's rows worked out from the declarations alone."""
    return [
        {
            "column": c.name,
            "block": name,
            "panel": block.panel,
            "kind": c.kind,
            "dtype": c.dtype,
            "source": c.source,
            "rule": c.rule,
            "approximations": tuple(c.approximations),
            "note": c.note,
        }
        for name, block in blocks.items()
        for c in block.columns()
    ]


def rows_of(frame: pd.DataFrame) -> list[dict]:
    rows = frame.to_dict("records")
    for row in rows:
        row["approximations"] = approx(row["approximations"])
        row["note"] = "" if row["note"] is None or row["note"] != row["note"] else row["note"]
    return rows


def invoke(*args: str):
    return CliRunner().invoke(app, ["japan", "frame", *args])


# ---------------------------------------------------------------------------------------------
# DoD: every column of every built file is in the dictionary
# ---------------------------------------------------------------------------------------------


def test_every_column_of_a_built_frame_is_in_the_dictionary(data: Path, block_modules) -> None:
    fd.build(data, block_modules)
    registry = frame_blocks.registry()
    assert list(registry) == ["spine", fd.RICH, fd.PROBE]

    frame = dictionary()
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == FIELDS
    assert rows_of(frame) == declared(registry)

    # the rich block's rows, field by field, from the test's own declarations
    rich = [r for r in rows_of(frame) if r["block"] == fd.RICH]
    assert [
        (r["column"], r["kind"], r["dtype"], r["source"], r["rule"], r["approximations"], r["note"])
        for r in rich
    ] == [tuple(c) for c in fd.RICH_COLUMNS]
    assert {r["panel"] for r in rich} == {"runners"}

    # every built file's columns are its block's rows of the dictionary, in order
    built = sorted(fd.frame_root(data).rglob("*.parquet"))
    assert len(built) == 6, built
    for path in built:
        panel, block, _year = path.relative_to(fd.frame_root(data)).parts
        names = pq.read_schema(path).names
        rows = frame[frame["block"] == block]
        assert list(rows["column"]) == names, (path, names)
        assert set(rows["panel"]) == {panel}
        resolved = resolve(names)
        assert all(resolved[c] == block for c in names if c not in ("race_id", "horse_id")), (
            resolved
        )

    # `blocks=` limits it to the blocks given, in their order
    only = {fd.PROBE: registry[fd.PROBE], "spine": registry["spine"]}
    assert rows_of(dictionary(blocks=only)) == declared(only)
    assert list(dictionary(blocks=only)["block"].drop_duplicates()) == [fd.PROBE, "spine"]


# ---------------------------------------------------------------------------------------------
# resolve: column -> block; an undeclared column is a KeyError
# ---------------------------------------------------------------------------------------------


def test_resolve_maps_columns_to_blocks_and_refuses_an_undeclared_one(block_modules) -> None:
    fd.add_rich(block_modules)
    block_modules.add("zz_probe", fd.PROBE_SPEC)
    registry = frame_blocks.registry()

    want = {
        "horse_no": "spine",
        "post_utc": "spine",
        "era_pre_reform": "spine",
        "rich_weight": fd.RICH,
        "rich_avail_utc": fd.RICH,
        "y_rich_finish": fd.RICH,
        "has_rich": fd.RICH,
        "probe_value": fd.PROBE,
        "has_probe": fd.PROBE,
        "race_id": "spine",
        "horse_id": "spine",
    }
    assert resolve(list(want)) == want
    # every non-key column of every block, from the declarations
    every = {
        c.name: name for name, block in registry.items() for c in block.columns() if c.kind != "key"
    }
    assert resolve(list(every)) == every
    assert resolve(["probe_value", "rich_grade"]) == {
        "probe_value": fd.PROBE,
        "rich_grade": fd.RICH,
    }
    assert resolve([]) == {}

    for columns, missing in (
        (["horse_no", "rich_shoe"], "rich_shoe"),
        (["no_such_column"], "no_such_column"),
        (["y_rich_place", "rich_weight"], "y_rich_place"),
    ):
        with pytest.raises(KeyError) as refused:
            resolve(columns)
        assert missing in str(refused.value), refused.value

    # `blocks=` limits it: a column of a block left out is undeclared there
    spine_only = {"spine": registry["spine"]}
    assert resolve(["horse_no", "race_id"], blocks=spine_only) == {
        "horse_no": "spine",
        "race_id": "spine",
    }
    with pytest.raises(KeyError) as refused:
        resolve(["horse_no", "rich_weight"], blocks=spine_only)
    assert "rich_weight" in str(refused.value)


# ---------------------------------------------------------------------------------------------
# DoD: the committed doc holds only names, kinds, dtypes, sources, rules and notes
# ---------------------------------------------------------------------------------------------


def shares(n: int, d: int) -> set[str]:
    """The spellings of a non-null share n/d this ticket accepts."""
    p = n / d
    return {
        f"{p:.2f}",
        f"{p:.3f}",
        f"{p:.4f}",
        f"{100 * p:.0f}%",
        f"{100 * p:.1f}%",
        f"{n}/{d}",
    }


def figures_of(data: Path) -> set[str]:
    """Numbers from the synthetic build's data: row and non-null counts, the strictly partial
    non-null shares, and the values written (two digits or more)."""
    out: set[str] = set()
    for path in fd.frame_root(data).rglob("*.parquet"):
        table = pq.read_table(path)
        out.add(str(table.num_rows))
        for name in table.column_names:
            column = table.column(name)
            present = table.num_rows - column.null_count
            out.add(str(present))
            if 0 < present < table.num_rows:
                p = present / table.num_rows
                out |= {f"{p:.2f}", f"{p:.3f}", f"{p:.4f}", f"{100 * p:.0f}", f"{100 * p:.1f}"}
            for value in column.to_pylist():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out.add(repr(value))
                    out.add(str(value))
                elif isinstance(value, str) and value.isdigit():
                    out.add(value)
    return {f for f in out if len(f.replace(".", "")) >= 2}


def declaration_numbers(registry: dict) -> set[str]:
    """The numbers the declarations themselves hold (names, dtypes, sources, rules, notes)."""
    text = []
    for name, block in registry.items():
        text += [name, block.panel, block.rule, *block.sources, str(block.first_year)]
        for c in block.columns():
            text += [c.name, c.kind, c.dtype, c.source, c.rule, c.note, *c.approximations]
    return set(NUMBER.findall(" ".join(text)))


def test_the_written_doc_holds_no_figures(data: Path, fake_repo: Path, block_modules) -> None:
    fd.build(data, block_modules)
    registry = frame_blocks.registry()
    doc = fake_repo / "docs" / "specs" / "frame-dictionary.md"

    # without --write-doc no doc is written
    result = invoke("dictionary")
    assert result.exit_code == 0, result.output
    assert not doc.exists(), "the doc was written without --write-doc"

    result = invoke("dictionary", "--write-doc")
    assert result.exit_code == 0, result.output
    assert doc.is_file(), f"no doc at {doc}"
    text = doc.read_text(encoding="utf-8")
    plain = text.replace("\\", "")

    # the dictionary's rows: every declared column, with its kind, dtype and source
    for name, block in registry.items():
        assert name in plain, f"block {name} is not in the doc"
        for c in block.columns():
            for field in (c.name, c.kind, c.dtype, c.source):
                assert field in plain, f"{name}.{c.name}: {field!r} is not in the doc"
    assert fd.LOOK_AHEAD in plain

    # no figure from the data: counts, shares or values
    figures = figures_of(data) - declaration_numbers(registry)
    assert {"13", "0.692", "69.2", "0.846", "417.375", "731"} <= figures  # the check can fail
    leaked = sorted(set(NUMBER.findall(text)) & figures)
    assert not leaked, f"the doc holds figures from the data: {leaked}"
    for runner in fd.RUNNERS:
        assert runner.horse_id not in text, f"the doc holds a horse_id: {runner.horse_id}"
    for race in fd.RACES:
        assert race.race_id not in text, f"the doc holds a race_id: {race.race_id}"
    for spelling in shares(9, 13) | shares(5, 7) | shares(11, 13):
        assert spelling not in text, f"the doc holds a non-null share: {spelling}"


# ---------------------------------------------------------------------------------------------
# DoD (D21): figures are only in the private report, written through write_report
# ---------------------------------------------------------------------------------------------


def test_the_report_goes_through_write_report_outside_the_repository(
    data: Path, fake_repo: Path, block_modules, monkeypatch: pytest.MonkeyPatch
) -> None:
    fd.build(data, block_modules)
    report = data / "reports" / "frame-dictionary.md"

    spy = fd.ReportSpy(monkeypatch)
    result = invoke("dictionary")
    assert result.exit_code == 0, result.output
    assert report.is_file(), f"no report at {report}"
    assert report.resolve() in spy.paths(), (
        f"the report was not written by write_report: {spy.calls}"
    )
    assert [set(s) for s in spy.sources_of(report)] == [{"jravan", "jrdb"}], spy.calls
    assert not (fake_repo / "docs").exists(), "the report command wrote into the repository"

    text = report.read_text(encoding="utf-8")
    for c in frame_blocks.registry()[fd.RICH].columns():
        assert c.name in text, f"{c.name} is not in the report"
    # each column's non-null share per year: rich_weight 9/13 in 2003 and 5/7 in 2004 (every
    # third row is a has_rich zero row), horse_no 11/13 in 2003, post_utc 10/13 in 2003
    for column, (n, d) in (
        ("rich_weight", (9, 13)),
        ("rich_weight", (5, 7)),
        ("horse_no", (11, 13)),
        ("post_utc", (10, 13)),
    ):
        assert column in text
        assert any(s in text for s in shares(n, d)), (
            f"{column}: no non-null share {n}/{d} in the report"
        )
    assert "2003" in text and "2004" in text

    # a report path inside the repository is refused, and nothing is written there
    inside = fake_repo / "reports"
    monkeypatch.setattr(paths, "reports_dir", lambda: inside)
    result = invoke("dictionary")
    try:
        assert result.exit_code != 0, "a report inside the repository was written"
        assert not inside.exists() or not any(inside.iterdir()), list(inside.rglob("*"))
        said = result.output + repr(result.exception)
        assert "inside the repository" in said or "LicensedOutputInRepo" in said, said
    finally:
        shutil.rmtree(inside, ignore_errors=True)
