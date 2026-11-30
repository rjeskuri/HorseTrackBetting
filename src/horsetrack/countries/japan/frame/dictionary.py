"""The frame's data dictionary (#895, docs/specs/frame.md): every declared column of every block.

- `dictionary(blocks=None)` is one row per declared column (`Block.columns()`) of every block of
  `blocks` (None: `blocks.registry()`), blocks in the mapping's order and each block's columns in
  declared order, with the fields `FIELDS`. `approximations` is the Column's tuple.
- `resolve(columns, blocks=None)` names the block declaring each column: a key to the spine (else
  the first block declaring it), an undeclared column a KeyError naming it.
- `non_null_shares(blocks)` counts each built file's non-null values per declared column, from the
  Parquet footers' null counts where they hold them (a column chunk without one is read alone).
- `report_text` renders the dictionary with those counts (figures: private, through write_report);
  `doc_text` renders the dictionary alone (names, kinds, dtypes, sources, rules and notes: no
  figure from the data, so it may be committed). The committed doc is compact (the public-tree
  size rule caps a file at 256 KB): one section per block, whose column table drops the block and
  panel (the section says them), and whose rules and notes are legend entries referred to by a
  letter key, each text once per file. A block of more than `SPILL_COLUMNS` columns has its own
  file (`doc_files`), linked from the main doc, so each file stays under the cap.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.blocks.spine import SPINE
from horsetrack.countries.japan.frame.spec import Block, block_file, frame_dir

SPILL_COLUMNS = 150  # a block with more columns than this is rendered to a file of its own
DOC_DIR = "frame-dictionary"  # the spilled blocks' folder, beside the main doc

FIELDS = ("column", "block", "panel", "kind", "dtype", "source", "rule", "approximations", "note")


def dictionary(blocks: Mapping[str, Block] | None = None) -> pd.DataFrame:
    """One row per declared column of every block, in the mapping's and the declared order."""
    found = registry() if blocks is None else blocks
    rows = [
        (
            c.name,
            name,
            block.panel,
            c.kind,
            c.dtype,
            c.source,
            c.rule,
            tuple(c.approximations),
            c.note,
        )
        for name, block in found.items()
        for c in block.columns()
    ]
    return pd.DataFrame.from_records(rows, columns=list(FIELDS))


def resolve(columns: Iterable[str], blocks: Mapping[str, Block] | None = None) -> dict[str, str]:
    """Each column named to the block declaring it; a key column to the spine where it is one of
    the blocks. A column no block declares is a KeyError naming it."""
    found = registry() if blocks is None else blocks
    home: dict[str, str] = {}
    for name, block in found.items():
        for c in block.columns():
            if c.kind == "key" and name == SPINE:
                home[c.name] = name
            else:
                home.setdefault(c.name, name)
    wanted = list(columns)
    missing = [c for c in wanted if c not in home]
    if missing:
        raise KeyError(f"no frame block declares the column(s) {missing}")
    return {c: home[c] for c in wanted}


@dataclass(frozen=True)
class FileCounts:
    """One built file: its rows and each column's non-null values (a column it lacks: absent)."""

    rows: int
    present: dict[str, int]


def built_years(block: Block) -> list[int]:
    """The years of the block's built files under the frame dir, in order."""
    folder = frame_dir() / Path(block.panel) / block.name
    if not folder.is_dir():
        return []
    stems = (p.stem for p in folder.glob("*.parquet") if p.is_file())
    return sorted(int(s) for s in stems if len(s) == 4 and s.isdigit())


def file_counts(path: Path) -> FileCounts:
    """Rows and non-null values per column of a Parquet file, from its footer's null counts; a
    column chunk without one is read on its own."""
    parquet = pq.ParquetFile(path)
    meta = parquet.metadata
    names = parquet.schema_arrow.names
    nulls = dict.fromkeys(names, 0)
    unrecorded: set[str] = set()
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        for c in range(group.num_columns):
            chunk = group.column(c)
            name = chunk.path_in_schema
            if name not in nulls:  # a nested leaf: count its top-level column by reading it
                unrecorded.add(name.split(".")[0])
                continue
            stats = chunk.statistics
            if stats is None or not stats.has_null_count:
                unrecorded.add(name)
            else:
                nulls[name] += stats.null_count
    for name in unrecorded:
        nulls[name] = parquet.read(columns=[name]).column(0).null_count
    return FileCounts(meta.num_rows, {n: meta.num_rows - nulls[n] for n in names})


def non_null_shares(
    blocks: Mapping[str, Block] | None = None,
) -> dict[str, dict[int, FileCounts]]:
    """Each block's built files by year, counted (`file_counts`), one file at a time."""
    found = registry() if blocks is None else blocks
    root = frame_dir()
    return {
        name: {year: file_counts(root / block_file(block, year)) for year in built_years(block)}
        for name, block in found.items()
    }


def _cell(value: object) -> str:
    text = ", ".join(value) if isinstance(value, tuple) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


def _dictionary_lines(blocks: Mapping[str, Block]) -> list[str]:
    frame = dictionary(blocks)
    lines = ["## Blocks", ""]
    lines += _table(
        ("block", "panel", "rule", "sources", "first year"),
        (
            (f"`{n}`", b.panel, b.rule, ", ".join(b.sources), b.first_year)
            for n, b in blocks.items()
        ),
    )
    lines += ["", "## Columns", ""]
    header = ("column", *FIELDS[1:])
    rows = (
        (f"`{r.column}`", f"`{r.block}`", *(getattr(r, f) for f in FIELDS[2:]))
        for r in frame.itertuples(index=False)
    )
    return lines + _table(header, rows)


def _key(n: int, upper: bool) -> str:
    """The n-th legend key: a, b, ... z, aa, ab, ... (capitals for rules); letters, never digits."""
    out = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(ord("A" if upper else "a") + r) + out
    return out


def _block_section(
    name: str, block: Block, rules: dict[str, str], notes: dict[str, str]
) -> list[str]:
    """One block: its declaration line and its column table. The rule and note texts of its
    columns are keyed into `rules` and `notes` (shared by the file's blocks), each text once."""
    columns = block.columns()
    has_note = any(c.note for c in columns)
    has_approx = any(c.approximations for c in columns)
    header = ["column", "kind", "dtype", "source", "rule"]
    header += ["note"] * has_note + ["approximations"] * has_approx
    rows = []
    for c in columns:
        row = [
            f"`{c.name}`",
            c.kind,
            c.dtype,
            c.source,
            rules.setdefault(c.rule, _key(len(rules), True)),
        ]
        if has_note:
            row.append(notes.setdefault(c.note, _key(len(notes), False)) if c.note else "")
        if has_approx:
            row.append(c.approximations)
        rows.append(row)
    return [
        f"### `{name}`",
        "",
        f"Panel {block.panel}, rule {block.rule}, sources {', '.join(block.sources)}, "
        f"first year {block.first_year}.",
        "",
        *_table(header, rows),
        "",
    ]


def _legend(rules: Mapping[str, str], notes: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    if rules:
        lines += ["## Rules", "", *(f"- **{k}**: {_cell(t)}" for t, k in rules.items()), ""]
    if notes:
        lines += ["## Notes", "", *(f"- **{k}**: {_cell(t)}" for t, k in notes.items()), ""]
    return lines


def _spilled(block: Block) -> bool:
    return len(block.columns()) > SPILL_COLUMNS


def doc_text(blocks: Mapping[str, Block] | None = None) -> str:
    """The committed dictionary: the blocks' and columns' declarations, no figure from the data.
    A block of more than SPILL_COLUMNS columns is listed here and rendered by `doc_files`."""
    found = registry() if blocks is None else blocks
    lines = [
        "# Master frame: data dictionary",
        "",
        "Generated by `horsetrack japan frame dictionary --write-doc` from the blocks' declarations"
        " (docs/specs/frame.md); do not edit by hand. It holds the declarations only: names,"
        " kinds, dtypes, sources, rules and notes, no figure from the data. Every figure (rows,"
        " non-null shares) stays in the private report under the data dir. A column's rule and"
        " note are the keyed texts under Rules and Notes at the end of the file; a block with"
        " many columns has a file of its own, linked below.",
        "",
        "## Blocks",
        "",
        *_table(
            ("block", "panel", "rule", "sources", "first year", "columns"),
            (
                (
                    f"`{n}`",
                    b.panel,
                    b.rule,
                    ", ".join(b.sources),
                    b.first_year,
                    f"[{DOC_DIR}/{n}.md]({DOC_DIR}/{n}.md)" if _spilled(b) else "below",
                )
                for n, b in found.items()
            ),
        ),
        "",
        "## Columns",
        "",
    ]
    rules: dict[str, str] = {}
    notes: dict[str, str] = {}
    for name, block in found.items():
        if not _spilled(block):
            lines += _block_section(name, block, rules, notes)
    return "\n".join([*lines, *_legend(rules, notes)])


def doc_files(blocks: Mapping[str, Block] | None = None) -> dict[str, str]:
    """The spilled blocks' files, each at `DOC_DIR/<block>.md` (relative to the doc's folder),
    with its own rule and note keys."""
    found = registry() if blocks is None else blocks
    files = {}
    for name, block in found.items():
        if not _spilled(block):
            continue
        rules: dict[str, str] = {}
        notes: dict[str, str] = {}
        lines = [
            f"# Master frame: data dictionary, `{name}`",
            "",
            "Generated by `horsetrack japan frame dictionary --write-doc`; do not edit by hand. "
            "Declarations only, no figure from the data. The other blocks are in "
            "[the dictionary](../frame-dictionary.md).",
            "",
            *_block_section(name, block, rules, notes),
        ]
        files[f"{DOC_DIR}/{name}.md"] = "\n".join([*lines, *_legend(rules, notes)])
    return files


def report_text(
    blocks: Mapping[str, Block] | None = None,
    counts: Mapping[str, Mapping[int, FileCounts]] | None = None,
) -> str:
    """The private report: the dictionary, then each block's rows and each column's non-null
    share (present/rows and the fraction) per year of its built files."""
    found = registry() if blocks is None else blocks
    counted = non_null_shares(found) if counts is None else counts
    lines = [
        "# Master frame: data dictionary and non-null shares",
        "",
        "Private (D21): built on JRA-VAN and JRDB data. Shares are non-null values over rows of "
        "each built file, from the Parquet footers' null counts.",
        "",
        *_dictionary_lines(found),
        "",
        "## Non-null share per year",
    ]
    for name, block in found.items():
        files = counted.get(name, {})
        lines += ["", f"### `{name}`", ""]
        if not files:
            lines.append("No built file.")
            continue
        years = sorted(files)
        rows: list[list[object]] = [["rows", *(files[y].rows for y in years)]]
        for c in block.columns():
            rows.append([f"`{c.name}`", *(_share(files[y], c.name) for y in years)])
        lines += _table(("column", *(str(y) for y in years)), rows)
        declared = {c.name for c in block.columns()}
        extra = sorted({n for y in years for n in files[y].present} - declared)
        if extra:
            lines += ["", f"Undeclared columns in the built files: {', '.join(extra)}."]
    return "\n".join([*lines, ""])


def _share(counts: FileCounts, column: str) -> str:
    if column not in counts.present:
        return "absent"
    present = counts.present[column]
    if counts.rows == 0:
        return f"{present}/0"
    return f"{present}/{counts.rows} ({present / counts.rows:.3f})"
