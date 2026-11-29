"""The JRA-VAN board availability lag on logged days (#791, S0).

A JRA-VAN WIN board is stamped with its 発表 minute (`snapshot_utc`, docs/specs/jravan.md 'The
snapshot-time rule'); the question is how long after that minute the board was in a bettor's hand.
`match_boards` matches each board (race, stamp) to the first logged capture of the same race whose
WIN prices equal the board's on every priced runner; the delay is that capture's time minus the
stamp. `lag_summary` turns the delays into the lag `board_at_t` readers apply (`lag_s`) and the
post-close rule (`post_close_min`); `write_lag_file` writes them to
`$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`, which #792 reads.

The family `japan-board-lag-v1` is frozen with `family_spec()` before any day file is read
(`horsetrack japan board-lag freeze`); `horsetrack japan board-lag run` refuses otherwise. A
holdout day's files are never opened: each day is checked with `is_holdout_day` on its file name
before any of its files (JRA-VAN, logged, sidecars) is touched. Every run after the freeze is one
registry record, failed runs included. D21: every figure is JRA-VAN-derived; the private report
and the lag file go through `write_report`, which refuses the repository, and no registry summary
is written.

The delays are an upper bound: a board is first seen at our next capture after it appeared, so
the measurement is no finer than the logger's cadence.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Any, NoReturn

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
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
from horsetrack.countries.japan.board.snapshot import post_times_for

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 791, "P791"
FAMILY_ID = "japan-board-lag-v1"
VARIANT = "first-sighting-q75-ceil15"
SOURCES = ("jravan", "jra")
FOLD_SCHEME = "in-sample:development-days"
DEVELOPMENT = "development"
WIN, POOL_ROW = "WIN", "__pool__"
QUANTILE, ROUND_TO_S = 0.75, 15
COUNTED_FROM_MIN = 6  # boards stamped at T-6 or earlier give the applied statistic
POST_CLOSE_FLOOR_MIN = 2
LAG_FILE = "jravan-board-lag.json"
LAG_KEYS = ("lag_s", "post_close_min", "statistic", "days", "family_id", "run_id")
PRICE_DECIMALS = 6  # equality up to float noise; prices are quoted to 0.1
MATCH_COLUMNS = (
    "race_id",
    "stamp_utc",
    "minutes_to_post",
    "first_seen_utc",
    "delay_s",
    "matched",
)


class FamilyNotFrozen(RuntimeError):
    """The family is not frozen with `family_spec()`: nothing was read or written."""


class NoMatchedBoard(RuntimeError):
    """No JRA-VAN board was matched to a logged capture."""


# --------------------------------------------------------------------------- the spec


def family_spec() -> dict[str, Any]:
    """The plain-JSON spec the family is frozen with (static: it reads nothing)."""
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": "how long after its 発表 minute (snapshot_utc) a JRA-VAN WIN board was in hand",
        "days": (
            "every logged development day that also has a JRA-VAN day file: processed/jra/"
            "odds_timeseries/<day>.parquet and processed/jravan/odds_timeseries/<day>.parquet, "
            "or the --day days among them; a holdout day (is_holdout_day on the file name) is "
            "skipped before any of its files is opened"
        ),
        "board": "one (race_id, snapshot_utc) of the JRA-VAN WIN runner rows (no __pool__ row)",
        "capture": (
            "one (race_id, capture time) of our logged WIN runner rows (no __pool__ row); the "
            "capture time is fetched_utc, else snapshot_utc when fetched_utc is null (HKTrack-"
            "ported rows, as docs/specs/as-of.md's odds_timeseries rule)"
        ),
        "matching_rule": (
            "a board is first seen at the first logged capture, by capture time, of the same race "
            "whose WIN prices equal the board's on every runner (the priced runners of both sides "
            f"are the same set, prices equal to {PRICE_DECIMALS} decimals); a board without a "
            "match is kept, unmatched, and counted by its whole minutes to post"
        ),
        "delay": "first-seen capture time minus the board's snapshot_utc, in seconds",
        "post_times": (
            "board.snapshot.post_times_for (the day's sidecar, else the stored card), else the "
            "JRA-VAN post_utc; minutes to post = (post - snapshot_utc) in minutes"
        ),
        "statistic": {
            "quantile": QUANTILE,
            "method": "numpy percentile, method linear",
            "boards": f"matched boards with minutes to post >= {COUNTED_FROM_MIN}",
            "rounding": f"rounded up to a multiple of {ROUND_TO_S} s",
        },
        "post_close_rule": (
            f"post_close_min is the smallest whole minute m >= {POST_CLOSE_FLOOR_MIN} such that no "
            "matched board stamped m or more minutes before its post was first seen after the post"
        ),
        "outputs": (
            "the private report and reports/jravan-board-lag.json (lag_s, post_close_min, "
            "statistic, days, family_id, run_id) under $HORSETRACK_DATA_DIR through write_report; "
            "one registry record per run, failed runs included; nothing in the repository (D21)"
        ),
        "caveat": "an upper bound, no finer than the logger's cadence",
    }


def spec_hash() -> str:
    return _spec_hash(family_spec())


def _check_frozen(registry: Registry) -> None:
    if registry.frozen_spec_hash(FAMILY_ID) != spec_hash():
        raise FamilyNotFrozen(
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan board-lag freeze` "
            "first; nothing was read"
        )


# --------------------------------------------------------------------------- the maths


def _utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def _runner_rows(frame: pd.DataFrame) -> pd.DataFrame:
    keep = (frame["pool"] == WIN) & (frame["combination"] != POOL_ROW)
    return frame.loc[keep]


def _signatures(runners: pd.DataFrame, time_col: str) -> dict[tuple[str, pd.Timestamp], tuple]:
    """(race_id, time) -> the sorted (combination, price) pairs of its priced runners."""
    priced = runners.loc[runners["odds"].notna(), ["race_id", time_col, "combination", "odds"]]
    priced = priced.sort_values(["race_id", time_col, "combination"], kind="stable")
    out: dict[tuple[str, pd.Timestamp], tuple] = {}
    races = priced["race_id"].tolist()
    times = priced[time_col].tolist()
    combos = priced["combination"].astype(str).tolist()
    prices = np.round(priced["odds"].to_numpy(dtype=float), PRICE_DECIMALS).tolist()
    for race, when, combo, price in zip(races, times, combos, prices, strict=True):
        out.setdefault((race, when), [])
        out[(race, when)].append((combo, price))  # type: ignore[union-attr]
    return {key: tuple(pairs) for key, pairs in out.items()}


def _capture_time(logged: pd.DataFrame) -> pd.Series:
    fetched = _utc(logged["fetched_utc"])
    if "snapshot_utc" not in logged.columns:
        return fetched
    return fetched.where(fetched.notna(), _utc(logged["snapshot_utc"]))


def match_boards(jravan: pd.DataFrame, logged: pd.DataFrame) -> pd.DataFrame:
    """One row per JRA-VAN WIN board (race_id, stamp_utc), unmatched boards kept: its minutes to
    post, the capture time of the first logged capture of the race with the same WIN prices on
    every runner (`first_seen_utc`, NaT unmatched), the delay in seconds (NaN unmatched), and
    `matched`."""
    jv = _runner_rows(jravan).copy()
    jv["stamp_utc"] = _utc(jv["snapshot_utc"])
    boards = jv.groupby(["race_id", "stamp_utc"], sort=True, as_index=False).agg(
        post_utc=("post_utc", "first"), mtp=("minutes_to_post", "first")
    )
    lg = _runner_rows(logged).copy()
    lg["capture_utc"] = _capture_time(lg)
    lg = lg.loc[lg["capture_utc"].notna()]

    first: dict[tuple[str, tuple], pd.Timestamp] = {}
    for (race, when), sig in sorted(
        _signatures(lg, "capture_utc").items(), key=lambda kv: (kv[0][0], kv[0][1])
    ):
        first.setdefault((race, sig), when)
    board_sigs = _signatures(jv, "stamp_utc")

    seen = []
    for race, stamp in zip(boards["race_id"].tolist(), boards["stamp_utc"].tolist(), strict=True):
        sig = board_sigs.get((race, stamp))
        seen.append(first.get((race, sig)) if sig else None)

    out = pd.DataFrame(
        {"race_id": boards["race_id"].astype(object), "stamp_utc": boards["stamp_utc"]}
    )
    post = _utc(boards["post_utc"])
    from_post = (post - out["stamp_utc"]).dt.total_seconds() / 60.0
    out["minutes_to_post"] = from_post.where(post.notna(), boards["mtp"].astype(float))
    out["first_seen_utc"] = _utc(pd.Series(seen, index=out.index, dtype=object))
    out["delay_s"] = (out["first_seen_utc"] - out["stamp_utc"]).dt.total_seconds()
    out["matched"] = out["first_seen_utc"].notna()
    return out.loc[:, list(MATCH_COLUMNS)].reset_index(drop=True)


def _race_day(race_id: str) -> str:
    return date.fromisoformat(str(race_id).split(":")[1]).isoformat()


def _counts(matches: pd.DataFrame) -> dict[str, Any]:
    """`days`, `counts` (whole minutes to post -> boards, matched, unmatched) and the totals."""
    mtp = matches["minutes_to_post"].astype(float)
    matched = matches["matched"].astype(bool)
    has_post = mtp.notna()
    counts: dict[int, dict[str, int]] = {}
    for minute, hit in zip(
        np.floor(mtp[has_post]).astype(int).tolist(), matched[has_post].tolist(), strict=True
    ):
        cell = counts.setdefault(minute, {"boards": 0, "matched": 0, "unmatched": 0})
        cell["boards"] += 1
        cell["matched" if hit else "unmatched"] += 1
    return {
        "days": sorted({_race_day(r) for r in matches["race_id"].tolist()}),
        "counts": dict(sorted(counts.items(), reverse=True)),
        "n_boards": len(matches),
        "n_matched": int(matched.sum()),
        "n_without_post": int((~has_post).sum()),
    }


def statistic_text(quantile: float = QUANTILE, round_to_s: int = ROUND_TO_S) -> str:
    return (
        f"the {quantile * 100:g}th percentile (numpy, method linear) of the first-seen delays of "
        f"the matched JRA-VAN WIN boards stamped at T-{COUNTED_FROM_MIN} or earlier, rounded up "
        f"to a multiple of {round_to_s} s"
    )


def lag_summary(
    matches: pd.DataFrame, *, quantile: float = QUANTILE, round_to_s: int = ROUND_TO_S
) -> dict[str, Any]:
    """`lag_s`, `post_close_min`, `statistic`, `days` and `counts` (whole minutes to post ->
    boards, matched, unmatched) of a `match_boards` result. ValueError when no matched board is
    stamped at T-6 or earlier (there is no lag to apply)."""
    mtp = matches["minutes_to_post"].astype(float)
    matched = matches["matched"].astype(bool)
    delay = matches["delay_s"].astype(float)

    counted = delay[matched & (mtp >= COUNTED_FROM_MIN)].to_numpy()
    if counted.size == 0:
        raise ValueError(f"no matched board is stamped at T-{COUNTED_FROM_MIN} or earlier")
    value = float(np.percentile(counted, quantile * 100, method="linear"))
    lag_s = int(math.ceil(value / round_to_s) * round_to_s)

    after_post = mtp[matched & (delay > mtp * 60.0)]
    post_close_min = POST_CLOSE_FLOOR_MIN
    if not after_post.empty:
        post_close_min = max(POST_CLOSE_FLOOR_MIN, int(math.floor(after_post.max())) + 1)

    seen_after: dict[int, int] = {}
    for minute in np.floor(after_post).astype(int).tolist():
        seen_after[minute] = seen_after.get(minute, 0) + 1

    return {
        "lag_s": lag_s,
        "post_close_min": post_close_min,
        "statistic": statistic_text(quantile, round_to_s),
        **_counts(matches),
        "seen_after_post": dict(sorted(seen_after.items(), reverse=True)),
        "quantile_value_s": value,
        "n_counted": int(counted.size),
    }


def write_lag_file(summary: dict[str, Any], path: Path | str | None = None) -> Path:
    """The lag file (JSON: lag_s, post_close_min, statistic, days, family_id, run_id) at `path`,
    default `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`; `LicensedOutputInRepo`, and no
    file, for a path inside the repository."""
    target = paths.reports_dir() / LAG_FILE if path is None else Path(path)
    payload = {key: summary[key] for key in LAG_KEYS}
    payload["days"] = list(payload["days"])
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return write_report(target, text, sources=SOURCES)


# --------------------------------------------------------------------------- the inputs

JRAVAN_COLUMNS = ["race_id", "venue", "race_no", "pool", "combination", "snapshot_utc"]
JRAVAN_COLUMNS += ["post_utc", "minutes_to_post", "odds"]
LOGGED_COLUMNS = ["race_id", "pool", "combination", "snapshot_utc", "fetched_utc", "odds"]


def _day_dir(source: str) -> Path:
    return paths.processed_dir(source) / "odds_timeseries"


def _listed_days(source: str) -> set[date]:
    """The days with a day file of `source`, from the file names alone (nothing is opened)."""
    folder = _day_dir(source)
    if not folder.is_dir():
        return set()
    days = set()
    for entry in folder.glob("*.parquet"):
        try:
            days.add(date.fromisoformat(entry.stem))
        except ValueError:
            continue
    return days


def resolve_days(requested: list[date] | None) -> tuple[list[date], list[str]]:
    """The development days with both day files (of `requested` when given), and the notes on
    the days skipped. Holdout days are dropped on their name, before anything is opened."""
    notes: list[str] = []
    candidates = (
        sorted(_listed_days("jra") | _listed_days("jravan"))
        if requested is None
        else sorted(set(requested))
    )
    days = []
    for day in candidates:
        if is_holdout_day(COUNTRY, day):
            if requested is not None:
                notes.append(f"{day.isoformat()}: a holdout day, not opened")
            continue
        missing = [s for s in ("jravan", "jra") if not (_day_dir(s) / f"{day}.parquet").is_file()]
        if missing:
            if requested is not None:
                notes.append(f"{day.isoformat()}: no {' or '.join(missing)} day file")
            continue
        days.append(day)
    return days, notes


def _frame_hash(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _read_day(day: date, builds: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The day's JRA-VAN and logged WIN rows (column-scoped), posts from `post_times_for`."""
    if is_holdout_day(COUNTRY, day):  # never reached through resolve_days; a guard all the same
        raise RuntimeError(f"{day} is a holdout day")
    name = f"{day.isoformat()}.parquet"
    win = [("pool", "==", WIN)]
    jravan = pq.read_table(_day_dir("jravan") / name, columns=JRAVAN_COLUMNS, filters=win)
    logged = pq.read_table(_day_dir("jra") / name, columns=LOGGED_COLUMNS, filters=win)
    jv, lg = jravan.to_pandas(), logged.to_pandas()
    builds[f"jravan:{day.isoformat()}"] = f"odds_timeseries@{_frame_hash(jv)}"
    builds[f"jra:{day.isoformat()}"] = f"odds_timeseries@{_frame_hash(lg)}"

    posts: dict[tuple[str, int], datetime] = {}
    for venue in sorted({str(v) for v in jv["venue"].dropna().tolist()}):
        for race_no, post in post_times_for(day, venue).items():
            posts[(venue, int(race_no))] = post
    if posts:
        keys = zip(jv["venue"].tolist(), jv["race_no"].tolist(), strict=True)
        logged_post = [
            posts.get((str(v), int(n))) if v is not None and pd.notna(n) else None for v, n in keys
        ]
        sidecar = _utc(pd.Series(logged_post, index=jv.index, dtype=object))
        jv = jv.assign(post_utc=sidecar.where(sidecar.notna(), _utc(jv["post_utc"])))
    return jv, lg


# --------------------------------------------------------------------------- the run


def _record(
    days: list[date], builds: dict, metrics: list[FoldMetric], status: str, notes: dict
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
        components={"matcher": "research.board_lag.match_boards"},
        params={
            "spec_hash": spec_hash(),
            "days": [d.isoformat() for d in days],
            "quantile": QUANTILE,
            "round_to_s": ROUND_TO_S,
        },
        metrics=tuple(metrics),
        status=status,
        notes=dict(notes),
    )


def _metrics(summary: dict[str, Any]) -> list[FoldMetric]:
    n = summary["n_boards"]
    rate = summary["n_matched"] / n if n else 0.0
    return [
        FoldMetric(DEVELOPMENT, "lag_s", float(summary["lag_s"]), None, None, summary["n_counted"]),
        FoldMetric(DEVELOPMENT, "post_close_min", float(summary["post_close_min"]), None, None, n),
        FoldMetric(DEVELOPMENT, "match_rate", float(rate), None, None, n),
        FoldMetric(DEVELOPMENT, "n_matched", float(summary["n_matched"]), None, None, n),
    ]


def _report(summary: dict, run_id: str, skipped: list[str], lag_path: Path | None) -> str:
    lines = [
        f"# JRA-VAN board availability lag ({FAMILY_ID})",
        "",
        f"Ticket #{TICKET}. Run `{run_id}`, spec sha256 `{spec_hash()}`. D21: JRA-VAN-derived, "
        "private; never copy a figure into the repository.",
        "",
        f"Days: {', '.join(summary.get('days', [])) or 'none'}.",
    ]
    lines += [f"Skipped: {note}." for note in skipped]
    lines += [
        "",
        "This is an upper bound limited by the logger's cadence: a board counts as in hand at the "
        "first of our captures that shows it, so each delay includes the wait for our next poll.",
        "",
    ]
    if "lag_s" in summary:
        lines += [
            f"- lag_s: {summary['lag_s']} ({summary['statistic']}; unrounded "
            f"{summary['quantile_value_s']:.2f} s over {summary['n_counted']} boards)",
            f"- post_close_min: {summary['post_close_min']}",
            f"- lag file: {lag_path}",
        ]
    else:
        lines.append(f"- failed: {summary.get('error', 'no lag')}; no lag file written")
    n, hit = summary.get("n_boards", 0), summary.get("n_matched", 0)
    lines += [
        f"- boards: {n}, matched {hit} ({100 * hit / n if n else 0:.1f}%), "
        f"without a post time {summary.get('n_without_post', 0)}",
        "",
        "## Match rate by minutes to post",
        "",
        "| minutes to post | boards | matched | unmatched | match rate | first seen after post |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    after = summary.get("seen_after_post", {})
    for minute, cell in summary.get("counts", {}).items():
        rate = 100 * cell["matched"] / cell["boards"] if cell["boards"] else 0.0
        lines.append(
            f"| {minute} | {cell['boards']} | {cell['matched']} | {cell['unmatched']} | "
            f"{rate:.1f}% | {after.get(minute, 0)} |"
        )
    return "\n".join(lines) + "\n"


def run(requested: list[date] | None = None) -> dict[str, Any]:
    """Refuse unless the family is frozen (before any read); then match the days, write the
    private report and the lag file, and append one registry record. A run left with no day (after
    the holdout and missing-file filter) or with no matched board is appended as failed and raises
    NoMatchedBoard after its private report is written."""
    registry = default_registry(COUNTRY)
    _check_frozen(registry)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    builds: dict[str, str] = {}
    days: list[date] = []
    notes = {"run_utc": stamp}
    try:
        days, skipped = resolve_days(requested)
        if not days:
            error = "no development day has both a JRA-VAN and a logged day file"
            _fail(registry, {"days": [], "error": error}, days, builds, notes, skipped, stamp)
        frames = [match_boards(*_read_day(day, builds)) for day in days]
        matches = pd.concat(frames, ignore_index=True)
        if not matches["matched"].astype(bool).any():
            summary = {**_counts(matches), "error": "no board matched a logged capture"}
            _fail(registry, summary, days, builds, notes, skipped, stamp)
        summary = lag_summary(matches)
        lag_path = paths.reports_dir() / LAG_FILE
        record = _record(days, builds, _metrics(summary), "scored", notes)
        run_id = _sha256(_canonical(_record_data(record)))
        summary = {**summary, "family_id": FAMILY_ID, "run_id": run_id}
        report = _write_run_report(summary, run_id, skipped, lag_path, stamp)
        written = write_lag_file(summary, lag_path)
        appended = registry.append(record)
    except NoMatchedBoard:
        raise
    except Exception as exc:
        failed_notes = {**notes, "error": f"{type(exc).__name__}: {exc}"[:500]}
        registry.append(_record(days, builds, [], "failed", failed_notes))
        raise
    if appended != run_id:
        raise RuntimeError(f"the registry gave run {appended}; the files name {run_id}")
    return {**summary, "report": str(report), "lag_file": str(written)}


def _fail(
    registry: Registry,
    summary: dict,
    days: list[date],
    builds: dict,
    notes: dict,
    skipped: list[str],
    stamp: str,
) -> NoReturn:
    """Write the private failure report, append the run as failed and raise NoMatchedBoard."""
    record = _record(days, builds, [], "failed", {**notes, "error": summary["error"]})
    run_id = _sha256(_canonical(_record_data(record)))
    report = _write_run_report(summary, run_id, skipped, None, stamp)
    registry.append(record)
    raise NoMatchedBoard(f"{summary['error']}; report {report}")


def _write_run_report(
    summary: dict, run_id: str, skipped: list[str], lag_path: Path | None, stamp: str
) -> Path:
    path = paths.reports_dir() / f"jravan-board-lag-{stamp}-{run_id[:12]}.md"
    return write_report(path, _report(summary, run_id, skipped, lag_path), sources=SOURCES)


# --------------------------------------------------------------------------- the command

board_lag_app = typer.Typer(
    no_args_is_help=True, help="#791: the JRA-VAN board availability lag on logged days."
)


@board_lag_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    frozen = default_registry(COUNTRY).freeze_family(FAMILY_ID, family_spec())
    typer.echo(f"frozen {FAMILY_ID} {frozen}")


def _parse_day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a YYYY-MM-DD date", param_hint="--day") from exc


@board_lag_app.command("run")
def run_command(
    day: Annotated[
        list[str] | None, typer.Option("--day", help="A race day YYYY-MM-DD (repeatable).")
    ] = None,
) -> None:
    """Measure the lag on the logged development days with a JRA-VAN day file (or the --day
    days); writes the private report and reports/jravan-board-lag.json under the data directory.
    D21: no figure is printed."""
    requested = [_parse_day(d) for d in day] if day else None
    try:
        result = run(requested)
    except FamilyNotFrozen as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    except NoMatchedBoard as exc:
        typer.echo(f"ERROR board-lag failed (recorded): {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"days: {', '.join(result['days'])}")
    typer.echo(f"report: {result['report']}")
    typer.echo(f"lag file: {result['lag_file']}")
