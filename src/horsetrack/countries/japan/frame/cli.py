"""The `horsetrack japan frame` commands.

- `build [--year YYYY ...] [--block NAME ...]` (#893): build the master frame's blocks a year at a
  time (`frame.build.build_year`) and print the rows written per year and block. By default every
  block, for every year from each block's `first_year` to the last race year of the jravan races
  (from the races file's footer statistics: no row is read). The named blocks built from their
  sources alone (such as `runs`) are built for every year first, then the rest (#918).
- `dictionary [--write-doc]` (#895): the data dictionary with each column's non-null share per year
  to the private `reports/frame-dictionary.md` (write_report, D21); `--write-doc` also writes the
  committed `docs/specs/frame-dictionary.md`, the declarations alone (a block with many columns
  has its own file under `docs/specs/frame-dictionary/`, so no file passes the public-tree cap).
- `check [--year YYYY ...]` (#895): `frame.check.check_frame` to the private
  `reports/frame-check.md`; exit 1 on any failure.
- `ck-backfill-check [--first-year YYYY] [--last-year YYYY] [--buckets N]` (#918, #919): the
  overlap checks of the CK horse, jockey and trainer backfills
  (`frame.ck_backfill.run_overlap_check`) on the CK snapshots of those years, to the private
  `reports/frame-ck-backfill.md`.
"""

from __future__ import annotations

from typing import Annotated

import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.reports import LicensedOutputInRepo, write_report
from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.blocks.career import CK_START
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.check import CheckResult, check_frame
from horsetrack.countries.japan.frame.ck_backfill import run_overlap_check
from horsetrack.countries.japan.frame.dictionary import doc_files, doc_text, report_text

REPORT_SOURCES = ("jravan", "jrdb")
DICTIONARY_REPORT = "frame-dictionary.md"
CHECK_REPORT = "frame-check.md"
DICTIONARY_DOC = ("docs", "specs", "frame-dictionary.md")  # under the repository root
_ERRORS = (ValueError, OSError, paths.DataDirInsideRepo, paths.DataDirNotSet, LicensedOutputInRepo)

frame_app = typer.Typer(no_args_is_help=True, help="#893: the Japan master frame.")


def last_race_year(source: str = "jravan") -> int:
    """The year of the last race_date of `source`'s races, from its row groups' statistics."""
    path = paths.processed_dir(source) / "races.parquet"
    meta = pq.read_metadata(path)
    highs = []
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        if group.num_rows == 0:
            continue
        chunk = next(
            group.column(c)
            for c in range(group.num_columns)
            if group.column(c).path_in_schema == "race_date"
        )
        stats = chunk.statistics
        if stats is None or not stats.has_min_max:
            raise ValueError(f"{path}: a row group without race_date statistics")
        highs.append(stats.max)
    if not highs:
        raise ValueError(f"{path} holds no race")
    return max(highs).year


@frame_app.command("build")
def build_command(
    year: Annotated[
        list[int] | None, typer.Option("--year", help="A race year to build (repeatable).")
    ] = None,
    block: Annotated[
        list[str] | None, typer.Option("--block", help="A block to build (repeatable).")
    ] = None,
) -> None:
    """Build the named blocks (default: all) for the named years (default: from each block's
    first year to the last race year) under the data dir; the spine is written with any block
    built from it, and a long block such as `runs` is built from its sources alone."""
    try:
        found = registry()
        names = list(found) if not block else list(dict.fromkeys(block))
        unknown = [n for n in names if n not in found]
        if unknown:
            raise ValueError(f"no frame block {unknown}: the blocks are {list(found)}")
        years = sorted(set(year)) if year else None
        if years is None:
            first = min(found[n].first_year for n in names)
            years = list(range(first, last_race_year() + 1))
        # the blocks built from their sources alone (such as runs) for every year first: a block
        # built from the spine may read their later years (ck_horse, #918)
        sources = [n for n in names if not found[n].from_spine]
        passes = [sources, [n for n in names if found[n].from_spine]]
        for part in [p for p in passes if p]:
            for y in years:
                report = build_year(y, blocks=part)
                for name, rows in report.rows.items():
                    typer.echo(f"{y} {name}: {rows} rows")
    except (ValueError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc


@frame_app.command("dictionary")
def dictionary_command(
    write_doc: Annotated[
        bool,
        typer.Option(
            "--write-doc", help="Also write docs/specs/frame-dictionary.md (declarations only)."
        ),
    ] = False,
) -> None:
    """Write the data dictionary with each column's non-null share per year of the built files to
    the private report; with --write-doc, the declarations alone to the committed doc."""
    try:
        found = registry()
        report = paths.reports_dir() / DICTIONARY_REPORT
        write_report(report, report_text(found), sources=REPORT_SOURCES)
        typer.echo(f"wrote {report}")
        if write_doc:
            doc = env.repo_root().joinpath(*DICTIONARY_DOC)
            write_report(doc, doc_text(found), sources=())
            typer.echo(f"wrote {doc}")
            for relative, text in doc_files(found).items():  # the large blocks' own files
                spilled = doc.parent / relative
                write_report(spilled, text, sources=())
                typer.echo(f"wrote {spilled}")
    except _ERRORS as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc


@frame_app.command("check")
def check_command(
    year: Annotated[
        list[int] | None, typer.Option("--year", help="A race year to check (repeatable).")
    ] = None,
) -> None:
    """Check the built frame files of the named years (default: all) and write the failures and
    warnings to the private report; exit 1 on any failure."""
    try:
        result = check_frame(sorted(set(year)) if year else None)
        report = paths.reports_dir() / CHECK_REPORT
        write_report(report, _check_text(result, year), sources=REPORT_SOURCES)
    except _ERRORS as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(
        f"{len(result.files)} files: {len(result.failures)} failures, "
        f"{len(result.warnings)} warnings; wrote {report}"
    )
    if result.failures:
        raise typer.Exit(1)


@frame_app.command("ck-backfill-check")
def ck_backfill_check_command(
    first_year: Annotated[
        int, typer.Option("--first-year", help="The first CK snapshot year (from 2007).")
    ] = CK_START.year,
    last_year: Annotated[
        int, typer.Option("--last-year", help="The last CK snapshot year.")
    ] = 2009,
    buckets: Annotated[
        int, typer.Option("--buckets", help="Horse groups read one at a time (1-10).")
    ] = 10,
) -> None:
    """#918, #919: compare the CK horse, jockey and trainer snapshots of the years named with the
    backfill's derivations (the next snapshot minus the results in between; for a horse also the
    forward count of the runs) and write the mismatches per condition and year to the private
    report."""
    try:
        found, report = run_overlap_check(
            first_year=first_year, last_year=last_year, buckets=buckets
        )
    except _ERRORS as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    people = ", ".join(f"{s} {n}" for s, n in found.attrs.get("people", {}).items())
    typer.echo(f"{len(found)} mismatching horse cells ({people}); wrote {report}")


def _check_text(result: CheckResult, years: list[int] | None) -> str:
    scope = ", ".join(str(y) for y in sorted(set(years))) if years else "every built year"
    lines = [
        "# Master frame: check",
        "",
        "Private (D21): built on JRA-VAN and JRDB data.",
        "",
        f"Years: {scope}. Files checked: {len(result.files)}. "
        f"Verdict: {'FAIL' if result.failures else 'PASS'}.",
    ]
    for title, items in (("Failures", result.failures), ("Warnings", result.warnings)):
        lines += ["", f"## {title}", ""]
        lines += [f"- {item}" for item in items] if items else ["None."]
    return "\n".join([*lines, ""])
