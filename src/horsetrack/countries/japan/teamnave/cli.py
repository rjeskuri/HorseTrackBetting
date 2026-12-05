"""`horsetrack japan teamnave fetch|status|build|coverage` (#1129), `install-agent|parity`
(#1132) and `grid-parity` (#1199; docs/specs/teamnave.md)."""

from __future__ import annotations

import re
from datetime import date

import typer

from horsetrack.countries.japan.teamnave import (
    cache,
    coverage,
    fetch,
    forward,
    grid_parity,
    parity,
    tables,
)

EXIT_ERROR = 1
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

teamnave_app = typer.Typer(
    no_args_is_help=True, help="Team-Nave GAMBLE-OS odds history (#1129): fetch, status, build."
)

START = typer.Option(fetch.FIRST_DAY.isoformat(), "--start", help="First race day (YYYY-MM-DD).")
END = typer.Option(
    None,
    "--end",
    help="Last race day (YYYY-MM-DD); default and cap: the last day that is over (JST).",
)


def _day(text: str, hint: str) -> date:
    try:
        if not _DATE.fullmatch(text):
            raise ValueError(text)
        return date.fromisoformat(text)
    except ValueError:
        raise typer.BadParameter("a date as YYYY-MM-DD", param_hint=hint) from None


def _kinds(text: str | None) -> list[str]:
    if text is None:
        return list(fetch.PULLED)
    try:
        return fetch.pulled_kinds(k for k in text.split(",") if k.strip())
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--kinds") from None


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"ERROR {' '.join(str(exc).split())[:300]}", err=True)
    return typer.Exit(EXIT_ERROR)


@teamnave_app.command("fetch")
def fetch_command(
    start: str = START,
    end: str | None = END,
    kinds: str | None = typer.Option(
        None, "--kinds", help=f"Kinds to pull, e.g. TAN,FUKU; default: {','.join(fetch.PULLED)}."
    ),
    retry_permanent: bool = typer.Option(
        False, "--retry-permanent", help="Ask again for races the vendor answered ret -100."
    ),
    days: str | None = typer.Option(
        None,
        "--days",
        help="new: only the race days not yet in teamnave_odds (today too once its last post "
        "is 30 minutes past), and a day pulled before it settled again (the nightly agent).",
    ),
) -> None:
    """Pull the odds history of every JRA race in the range into raw/teamnave/odds/; abandoned
    races are counted, never asked for."""
    wanted = _kinds(kinds)
    first, last = _day(start, "--start"), (None if end is None else _day(end, "--end"))
    if days is not None and days != "new":
        raise typer.BadParameter("the only value is new", param_hint="--days")
    try:
        if days == "new":
            reports = forward.fetch_new(
                first,
                last,
                kinds=wanted,
                credentials=fetch.keychain_credentials,
                echo=typer.echo,
                retry_permanent=retry_permanent,
            )
        else:
            races = fetch.race_list(first, last, include_abandoned=True)
            reports = [
                fetch.run(
                    races,
                    kinds=wanted,
                    credentials=fetch.keychain_credentials,
                    echo=typer.echo,
                    retry_permanent=retry_permanent,
                )
            ]
    except (fetch.Stop, cache.CacheError, OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    if any(report.stopped for report in reports):
        raise typer.Exit(EXIT_ERROR)


@teamnave_app.command("status")
def status_command(start: str = START, end: str | None = END) -> None:
    """Races pulled, empty, failed, pending, abandoned, no race and not pulled, by kind and year."""
    first, last = _day(start, "--start"), (None if end is None else _day(end, "--end"))
    try:
        frame = fetch.status(fetch.race_list(first, last, include_abandoned=True))
    except (cache.CacheError, OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    typer.echo(frame.to_string(index=False) if len(frame) else "no race in the range")


@teamnave_app.command("build")
def build_command() -> None:
    """Build teamnave_odds (processed/teamnave/teamnave_odds/<KIND>/<YYYY>.parquet); an
    unreadable reply is skipped and listed, an I/O failure exits non-zero."""
    try:
        written = tables.build()
    except (cache.CacheError, OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    for (kind, year), rows in written.items():
        typer.echo(f"  {tables.table_path(kind, year)}: {rows} rows")
    for (kind, year), counts in written.unpaired.items():
        if counts.get("min_only") or counts.get("max_only"):
            typer.echo(f"unpaired {kind} {year}: {counts.get('min_only', 0)} min-only snapshots "
                       f"kept, {counts.get('max_only', 0)} max-only dropped")  # fmt: skip
    for (kind, year), skipped in written.skipped.items():
        if not skipped:
            continue
        typer.echo(f"skipped {kind} {year}: {len(skipped)} unreadable replies")
        for path in skipped:
            typer.echo(f"  {path}: {written.reasons.get(path, '')}")


@teamnave_app.command("coverage")
def coverage_command(start: str = START, end: str | None = END) -> None:
    """Write the private coverage report under $HORSETRACK_DATA_DIR/reports/."""
    first, last = _day(start, "--start"), (None if end is None else _day(end, "--end"))
    try:
        path = coverage.write(fetch.race_list(first, last, include_abandoned=True))
    except (cache.CacheError, OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    typer.echo(f"wrote {path}")


@teamnave_app.command("install-agent")
def install_agent_command() -> None:
    """Install and load the LaunchAgent: `fetch --days new` then `build`, 09:00 and 17:15 JST."""
    try:
        path = forward.install()
    except (OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    typer.echo(f"installed {forward.LABEL}: {path}")


@teamnave_app.command("parity")
def parity_command() -> None:
    """Write the private live-logger vs Team-Nave parity report and append its registry record."""
    try:
        result = parity.run()
    except (cache.CacheError, OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    for line in parity.summary_lines(result):
        typer.echo(line)


@teamnave_app.command("grid-parity")
def grid_parity_command() -> None:
    """Write the private JRA-VAN history vs Team-Nave report on the grid's overlap (the built
    board_<cp> and tn_late_<cp> blocks) and append its registry record."""
    try:
        result = grid_parity.run()
    except (OSError, ValueError, RuntimeError) as exc:
        raise _fail(exc) from None
    for line in grid_parity.summary_lines(result):
        typer.echo(line)
