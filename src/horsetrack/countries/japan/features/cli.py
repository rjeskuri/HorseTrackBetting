"""The `horsetrack japan features` commands (#1211, docs/specs/features.md).

- `build --concept <c> --decision T-3|T-10|BET [--year YYYY ...]`: build a concept of the default
  registry (`features.store.build_concept`) for the named years (default: every year with a frame
  spine file) and print the rows written per year. A bad decision or an unknown concept exits 2
  before anything is read or written.
"""

from __future__ import annotations

from typing import Annotated

import typer

from horsetrack.core import paths
from horsetrack.countries.japan.features.registry import default_registry
from horsetrack.countries.japan.features.store import (
    DECISIONS,
    build_concept,
    check_decision,
    spine_years,
)

features_app = typer.Typer(no_args_is_help=True, help="#1211: the Japan feature store.")


@features_app.command("build")
def build_command(
    concept: Annotated[str, typer.Option("--concept", help="A registered concept.")],
    decision: Annotated[str, typer.Option("--decision", help=f"One of {', '.join(DECISIONS)}.")],
    year: Annotated[
        list[int] | None, typer.Option("--year", help="A year to build (repeatable).")
    ] = None,
) -> None:
    """Build a concept at a decision time into the store, a year at a time (default: every year
    with a frame spine file)."""
    try:
        check_decision(decision)
        default_registry().concept(concept)
        for y in sorted(set(year)) if year else spine_years():
            rows = build_concept(concept, decision, y)
            typer.echo(f"{y} {concept} {decision}: {rows} rows")
    except (
        KeyError,
        ValueError,
        OSError,
        paths.DataDirInsideRepo,
        paths.DataDirNotSet,
    ) as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
