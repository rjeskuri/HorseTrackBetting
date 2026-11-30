"""JRDB TYB's release lag on development days (#832).

TYB prints the minute its odds were taken (`tyb_odds_time`, "HHMM" on the Asia/Tokyo clock of the
race day); `jrdb_pre_race.tyb_fetched_utc` (#603) is when we fetched the delivery that carried it.
`measure` gives each race the delay from its odds time to our first fetch of its TYB, and that
fetch's distance to the post, for the races whose first fetch was a timed nightly or day-of fetch
(#718): its Asia/Tokyo date is the race day or the day after. A later first fetch (a year pack, a
backfill) says nothing about the release and is not measured.

The family `japan-tyb-lag-v1` is frozen with `family_spec()` before any store file is read
(`horsetrack japan tyb-lag freeze`); `horsetrack japan tyb-lag run` refuses otherwise. A holdout
day's rows are never read: both files are read through `read_development`, which skips a holdout
day's row group by its statistics. Every run after the freeze is one registry record, failed runs
included. D21: every figure is JRDB-derived; the private report goes through `write_report`, which
refuses the repository, and no registry summary is written.

The delays are an upper bound on the release lag: a delivery counts from our first fetch of it,
so each delay includes the wait for the fetch's schedule.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day, read_development
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _record_data,
    _sha256,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.core.store.tables import read_table

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 832, "P832"
FAMILY_ID = "japan-tyb-lag-v1"
VARIANT = "first-fetch-same-or-next-jst-day"
SOURCES = ("jrdb", "jra")
FOLD_SCHEME = "in-sample:development-days"
DEVELOPMENT = "development"
TZ = "Asia/Tokyo"
PRE_COLUMNS = ["race_id", "race_date", "horse_no", "tyb_odds_time", "tyb_fetched_utc"]
RACE_COLUMNS = ["race_id", "race_date", "post_time_local"]
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
OUT_COLUMNS = [
    "race_id",
    "race_date",
    "odds_utc",
    "first_fetch_utc",
    "post_utc",
    "delay_s",
    "fetch_to_post_s",
]


class FamilyNotFrozen(RuntimeError):
    """The family is not frozen with `family_spec()`: nothing was read or written."""


class NoMeasuredRace(RuntimeError):
    """No development race had a timed first fetch of its TYB."""


# --------------------------------------------------------------------------- the spec


def family_spec() -> dict[str, Any]:
    """The plain-JSON spec the family is frozen with (static: it reads nothing)."""
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": (
            "how long after TYB's odds time our first fetch of the TYB delivery came, and where "
            "that fetch fell against the post"
        ),
        "rows": (
            "processed/jra/jrdb_pre_race.parquet (race_id, race_date, horse_no, tyb_odds_time, "
            "tyb_fetched_utc) and processed/jra/races.parquet (race_id, race_date, "
            "post_time_local), development rows only through read_development (a holdout day's "
            "row group skipped by its statistics, never decoded), of the --day days when given"
        ),
        "odds_time": (
            "the latest parseable tyb_odds_time (four digits HHMM, a valid clock time) among the "
            f"race's rows, on the {TZ} clock of race_date, as UTC"
        ),
        "first_fetch": "the earliest tyb_fetched_utc among the race's rows",
        "post": f"races.post_time_local (H:MM or HH:MM) on the {TZ} clock of race_date, as UTC",
        "measured": (
            "a race with an odds time and a first fetch whose Asia/Tokyo date is race_date or the "
            "day after (a timed nightly or day-of fetch, #718); a later first fetch (a year pack, "
            "a backfill) is not measured"
        ),
        "delay": "first_fetch_utc - odds_utc, in seconds",
        "fetch_to_post": "post_utc - first_fetch_utc, in seconds (negative: fetched after the off)",
        "summary": {
            "quantiles": list(QUANTILES),
            "method": "numpy percentile, method linear",
            "of": ["delay_s", "fetch_to_post_s", "post_utc - odds_utc"],
            "split": "first fetch before the post, after the post, no post time",
        },
        "outputs": (
            "the private report under $HORSETRACK_DATA_DIR/reports through write_report; one "
            "registry record per run, failed runs included; nothing in the repository (D21)"
        ),
        "caveat": "an upper bound on the release lag, no finer than the fetch schedule",
    }


def spec_hash() -> str:
    return _spec_hash(family_spec())


def _check_frozen(registry: Registry) -> None:
    if registry.frozen_spec_hash(FAMILY_ID) != spec_hash():
        raise FamilyNotFrozen(
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan tyb-lag freeze` "
            "first; nothing was read"
        )


# --------------------------------------------------------------------------- the maths


def _day_text(days: pd.Series) -> pd.Series:
    return pd.Series([pd.Timestamp(d).date().isoformat() for d in days], index=days.index)


def _local_utc(days: pd.Series, clock: pd.Series, fmt: str) -> pd.Series:
    """`clock` (formatted `fmt`) on the Asia/Tokyo clock of each day, as UTC; NaT when missing or
    malformed."""
    text = clock.astype(object).where(clock.notna(), None)
    stamp = _day_text(days) + " " + text.astype("string")
    local = pd.to_datetime(stamp, format=fmt, errors="coerce")
    return local.dt.tz_localize(TZ).dt.tz_convert("UTC")


def _odds_utc(days: pd.Series, hhmm: pd.Series) -> pd.Series:
    text = hhmm.astype("string")
    valid = text.str.fullmatch(r"[0-9]{4}").fillna(False).astype(bool)
    return _local_utc(days, text.where(valid), "%Y-%m-%d %H%M")


def post_utc(days: pd.Series, clock: pd.Series) -> pd.Series:
    """post_time_local ("H:MM" or "HH:MM") on the Asia/Tokyo clock of the race day, as UTC."""
    text = clock.astype("string")
    valid = text.str.fullmatch(r"[0-9]{1,2}:[0-9]{2}").fillna(False).astype(bool)
    return _local_utc(days, text.where(valid), "%Y-%m-%d %H:%M")


def measure(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per measured race (race_id, race_date, odds_utc, first_fetch_utc, post_utc,
    delay_s, fetch_to_post_s) of jrdb_pre_race-shaped runner rows with the race's `post_utc`."""
    if rows.empty:
        return pd.DataFrame(columns=OUT_COLUMNS)
    frame = pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(object),
            "race_date": [pd.Timestamp(d).date() for d in rows["race_date"]],
            "odds_utc": _odds_utc(rows["race_date"], rows["tyb_odds_time"]),
            "fetched_utc": pd.to_datetime(rows["tyb_fetched_utc"], utc=True),
            "post_utc": pd.to_datetime(rows["post_utc"], utc=True),
        },
        index=rows.index,
    )
    races = frame.groupby("race_id", sort=True).agg(
        race_date=("race_date", "first"),
        odds_utc=("odds_utc", "max"),
        first_fetch_utc=("fetched_utc", "min"),
        post_utc=("post_utc", "first"),
    )
    races = races.loc[races["odds_utc"].notna() & races["first_fetch_utc"].notna()]
    fetch_day = races["first_fetch_utc"].dt.tz_convert(TZ).dt.date
    lag_days = [(f - d).days for f, d in zip(fetch_day, races["race_date"], strict=True)]
    races = races.loc[[k in (0, 1) for k in lag_days]].reset_index()
    races["delay_s"] = (races["first_fetch_utc"] - races["odds_utc"]).dt.total_seconds()
    races["fetch_to_post_s"] = (races["post_utc"] - races["first_fetch_utc"]).dt.total_seconds()
    return races.loc[:, OUT_COLUMNS].reset_index(drop=True)


def _quantiles(values: pd.Series) -> dict[str, float]:
    data = values.dropna().to_numpy(dtype=float)
    if data.size == 0:
        return {}
    out = {f"q{q * 100:g}": float(np.percentile(data, q * 100, method="linear")) for q in QUANTILES}
    return {"min": float(data.min()), **out, "max": float(data.max()), "n": int(data.size)}


def summarise(measured: pd.DataFrame) -> dict[str, Any]:
    """The days, counts and quantiles the report and the record carry."""
    to_post = measured["fetch_to_post_s"].astype(float)
    odds_to_post = (measured["post_utc"] - measured["odds_utc"]).dt.total_seconds()
    before = to_post > 0
    return {
        "days": sorted({d.isoformat() for d in measured["race_date"]}),
        "n_races": len(measured),
        "n_before_post": int(before.sum()),
        "n_after_post": int((to_post <= 0).sum()),
        "n_without_post": int(to_post.isna().sum()),
        "delay_s": _quantiles(measured["delay_s"].astype(float)),
        "delay_before_post_s": _quantiles(measured.loc[before, "delay_s"].astype(float)),
        "fetch_to_post_s": _quantiles(to_post),
        "odds_to_post_s": _quantiles(odds_to_post),
    }


# --------------------------------------------------------------------------- the inputs


def development_days(requested: list[date] | None) -> tuple[list[date] | None, list[str]]:
    """The requested days without the holdout ones (None: every development day), and notes on
    the days dropped; nothing is opened."""
    if requested is None:
        return None, []
    days, notes = [], []
    for day in sorted(set(requested)):
        if is_holdout_day(COUNTRY, day):
            notes.append(f"{day.isoformat()}: a holdout day, not read")
        else:
            days.append(day)
    return days, notes


def _frame_hash(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame.astype(str), index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _where(days: list[date] | None) -> ds.Expression | None:
    if days is None:
        return None
    return ds.field("race_date").isin(pa.array(days, type=pa.date32()))


def read_rows(days: list[date] | None, builds: dict[str, str]) -> pd.DataFrame:
    """jrdb_pre_race's TYB rows of the development days (of `days` when given) with each race's
    post_utc; a holdout day's row group is never read."""
    if days is not None and not days:
        return pd.DataFrame(columns=[*PRE_COLUMNS, "post_utc"])
    path = paths.processed_dir("jra") / "jrdb_pre_race.parquet"
    with pa.memory_map(str(path)) as handle:  # tyb_* are built columns, not declared ones
        pre = read_development(
            handle, COUNTRY, columns=PRE_COLUMNS, where=_where(days), dated=True
        ).to_pandas()
    races = read_table("jra", "races", RACE_COLUMNS, filters=_where(days), development=COUNTRY)
    builds["jrdb_pre_race"] = f"jrdb_pre_race@{_frame_hash(pre)}"
    builds["races"] = f"races@{_frame_hash(races)}"
    posts = pd.Series(
        post_utc(races["race_date"], races["post_time_local"]).to_numpy(),
        index=races["race_id"].astype(object).to_numpy(),
    )
    posts = posts[~posts.index.duplicated()]
    pre["post_utc"] = pd.to_datetime(pre["race_id"].map(posts), utc=True)
    return pre


# --------------------------------------------------------------------------- the run


def _record(
    days: list[str], builds: dict, metrics: list[FoldMetric], status: str, notes: dict
) -> RunRecord:
    try:
        git_sha = _git_sha()
    except RuntimeError:
        git_sha = "unknown"
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant=VARIANT,
        ticket=TICKET,
        git_sha=git_sha,
        data_builds=dict(builds),
        sources=SOURCES,
        fold_scheme=FOLD_SCHEME,
        components={"measure": "research.tyb_lag.measure"},
        params={"spec_hash": spec_hash(), "days": list(days), "quantiles": list(QUANTILES)},
        metrics=tuple(metrics),
        status=status,
        notes=dict(notes),
    )


def _metrics(summary: dict[str, Any]) -> list[FoldMetric]:
    n = summary["n_races"]
    delay, to_post = summary["delay_s"], summary["fetch_to_post_s"]
    out = [
        FoldMetric(DEVELOPMENT, "n_races", float(n), None, None, n),
        FoldMetric(DEVELOPMENT, "share_before_post", summary["n_before_post"] / n, None, None, n),
        FoldMetric(DEVELOPMENT, "delay_median_s", delay["q50"], delay["q25"], delay["q75"], n),
    ]
    if to_post:
        out.append(
            FoldMetric(
                DEVELOPMENT,
                "fetch_to_post_median_s",
                to_post["q50"],
                to_post["q25"],
                to_post["q75"],
                to_post["n"],
            )
        )
    return out


def _fmt_s(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}{timedelta(seconds=round(abs(value)))} ({value:.0f} s)"


def _report(summary: dict, run_id: str, skipped: list[str]) -> str:
    lines = [
        f"# JRDB TYB release lag ({FAMILY_ID})",
        "",
        f"Ticket #{TICKET}. Run `{run_id}`, spec sha256 `{spec_hash()}`. D21: JRDB-derived, "
        "private; never copy a figure into the repository or a ticket.",
        "",
        f"Days with a measured race: {', '.join(summary.get('days', [])) or 'none'}.",
    ]
    lines += [f"Skipped: {note}." for note in skipped]
    lines += [
        "",
        "The delay is our first fetch of the TYB delivery minus TYB's odds time: an upper bound "
        "on the release lag, no finer than the fetch schedule (nightly and day-of, #718).",
        "",
    ]
    if "error" in summary:
        lines.append(f"- failed: {summary['error']}")
        return "\n".join(lines) + "\n"
    lines += [
        f"- races measured: {summary['n_races']}; first fetch before the post "
        f"{summary['n_before_post']}, at or after it {summary['n_after_post']}, no post time "
        f"{summary['n_without_post']}",
        "",
        "| quantity | n | min | q10 | q25 | median | q75 | q90 | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("delay: first fetch - odds time", "delay_s"),
        ("delay, fetched before the post", "delay_before_post_s"),
        ("post - first fetch", "fetch_to_post_s"),
        ("post - odds time", "odds_to_post_s"),
    ):
        q = summary[key]
        if not q:
            lines.append(f"| {label} | 0 |  |  |  |  |  |  |  |")
            continue
        cells = [q[k] for k in ("min", "q10", "q25", "q50", "q75", "q90", "max")]
        lines.append(f"| {label} | {q['n']} | " + " | ".join(_fmt_s(v) for v in cells) + " |")
    return "\n".join(lines) + "\n"


def _write_run_report(summary: dict, run_id: str, skipped: list[str], stamp: str) -> Path:
    path = paths.reports_dir() / f"jrdb-tyb-lag-{stamp}-{run_id[:12]}.md"
    return write_report(path, _report(summary, run_id, skipped), sources=SOURCES)


def run(requested: list[date] | None = None) -> dict[str, Any]:
    """Refuse unless the family is frozen (before any read); then measure the development days
    (of `requested` when given), write the private report and append one registry record. A run
    with no measured race is appended as failed and raises NoMeasuredRace after its private report
    is written."""
    registry = default_registry(COUNTRY)
    _check_frozen(registry)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    builds: dict[str, str] = {}
    notes = {"run_utc": stamp}
    try:
        days, skipped = development_days(requested)
        measured = measure(read_rows(days, builds))
        if measured.empty:
            error = "no development race had a timed first fetch of its TYB"
            record = _record([], builds, [], "failed", {**notes, "error": error})
            run_id = _sha256(_canonical(_record_data(record)))
            report = _write_run_report({"days": [], "error": error}, run_id, skipped, stamp)
            registry.append(record)
            raise NoMeasuredRace(f"{error}; report {report}")
        summary = summarise(measured)
        record = _record(summary["days"], builds, _metrics(summary), "scored", notes)
        run_id = _sha256(_canonical(_record_data(record)))
        report = _write_run_report(summary, run_id, skipped, stamp)
        appended = registry.append(record)
    except NoMeasuredRace:
        raise
    except Exception as exc:
        failed_notes = {**notes, "error": f"{type(exc).__name__}: {exc}"[:500]}
        registry.append(_record([], builds, [], "failed", failed_notes))
        raise
    if appended != run_id:
        raise RuntimeError(f"the registry gave run {appended}; the report names {run_id}")
    return {**summary, "run_id": run_id, "report": str(report)}


# --------------------------------------------------------------------------- the command

tyb_lag_app = typer.Typer(
    no_args_is_help=True, help="#832: JRDB TYB's release lag on development days."
)


@tyb_lag_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    frozen = default_registry(COUNTRY).freeze_family(FAMILY_ID, family_spec())
    typer.echo(f"frozen {FAMILY_ID} {frozen}")


def _parse_day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a YYYY-MM-DD date", param_hint="--day") from exc


@tyb_lag_app.command("run")
def run_command(
    day: Annotated[
        list[str] | None, typer.Option("--day", help="A race day YYYY-MM-DD (repeatable).")
    ] = None,
) -> None:
    """Measure TYB's release lag on the development days (or the --day days); writes the private
    report under the data directory. D21: no figure is printed."""
    requested = [_parse_day(d) for d in day] if day else None
    try:
        result = run(requested)
    except FamilyNotFrozen as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    except NoMeasuredRace as exc:
        typer.echo(f"ERROR tyb-lag failed (recorded): {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"days: {len(result['days'])}")
    typer.echo(f"run: {result['run_id']}")
    typer.echo(f"report: {result['report']}")
