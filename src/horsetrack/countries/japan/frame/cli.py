"""`horsetrack japan frame build [--year YYYY ...] [--block NAME ...]` (#893): build the master
frame's blocks a year at a time (`frame.build.build_year`) and print the rows written per year and
block. By default every block, for every year from each block's `first_year` to the last race year
of the jravan races (from the races file's footer statistics: no row is read)."""

from __future__ import annotations

from typing import Annotated

import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.build import build_year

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
    first year to the last race year) under the data dir; the spine is written with any runners
    or pairs block, and a long block such as `runs` is built from its sources alone."""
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
        for y in years:
            report = build_year(y, blocks=names)
            for name, rows in report.rows.items():
                typer.echo(f"{y} {name}: {rows} rows")
    except (ValueError, paths.DataDirInsideRepo, paths.DataDirNotSet) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
