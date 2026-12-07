"""The real run of the training-span study on the frame's runs table (#1216).

`studies.training_span` holds the machinery; this module feeds it the store and records the run.

- `study_spec()`: `training_span.build_spec` with this run's frozen choices: D9's fold scheme
  (`config/folds.yaml`, quarterly, expanding, 7-day embargo), every test quarter from `FIRST_TEST`
  (all after 2014-06-07), `RIDGE_GRID`, `INNER_SPLITS`, D7's bootstrap (`config/scoring.yaml`) with
  `BOOTSTRAP_SEED`, `MIN_EDGE`, and the data rules under "data".
- `read_runs(end)`: the frame's `long/runs/<year>.parquet`, column-scoped, through
  `holdout.development_filter` (a holdout day is never materialised), kept to the JRA runs not
  scratched; every year is read, so the form history reaches back to 1954.
- `model_frame(runs)`: `training_span.build_features` over all those runs (each horse's strictly
  earlier race days), then the modelled rows: races from `MODEL_START` on, a runner with a final
  Win price, races with at least two priced runners. `won` is finish_pos 1 (dead heats co-win);
  `meeting_id` is the venue on the day (D7).
- `run_study(...)`: freezes the spec with `default_registry("japan").freeze_family` before any
  store file is opened, reads, calls `training_span.score_study` (one record per fold x span, all
  marked with the licensed source), writes the private report through `write_report` (outside
  the repository) and then this family's committed registry summary (values withheld, D21). A
  crash after the freeze is a failed record per span. The holdout is never opened.

CLI: `horsetrack japan training-span [--out DIR]`. It prints no figure.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import typer

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.folds import FoldScheme, load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import (
    Registry,
    RunRecord,
    default_registry,
    summary_dir,
    write_summary,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.spec import frame_dir
from horsetrack.countries.japan.studies import training_span as ts
from horsetrack.countries.japan.studies.cross_pool_run import _Families, _index_family
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan",)  # the frame's runs table is built from the JRA-VAN store (withheld, D21)
HISTORY_START = date(1954, 1, 1)  # the runs table's first year: form history only
MODEL_START = date(2003, 1, 1)
FIRST_TEST = date(2016, 1, 1)
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
INNER_SPLITS = 3
MIN_EDGE = 1.0
BOOTSTRAP_SEED = 1216
RUN_COLUMNS = (
    "horse_id",
    "race_id",
    "race_date",
    "jurisdiction",
    "venue",
    "is_scratched",
    "finish_pos",
    "win_odds",
)
DATA_RULES = {
    "table": "frame long/runs (#907), every built year, development days only",
    "history": "JRA runs not scratched, from 1954; features from strictly earlier race days",
    "model_rows": "JRA runs from 2003-01-01, not scratched, with a final Win price; races with "
    "at least two such runners",
    "won": "finish_pos == 1 (dead heats co-win)",
    "meeting": "race_date x venue",
}


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def bootstrap_settings() -> dict:
    """D7's bootstrap from config/scoring.yaml, with this study's fixed seed."""
    boot = load_country_yaml(COUNTRY, "scoring")["bootstrap"]
    if boot["cluster_unit"] != "meeting" or boot["sided"] != "one-sided":
        raise ValueError(f"this study implements meeting clusters, one-sided; scoring.yaml: {boot}")
    return {"n_boot": int(boot["n_boot"]), "level": float(boot["level"]), "seed": BOOTSTRAP_SEED}


def study_spec(scheme: FoldScheme | None = None, boot: dict | None = None) -> dict:
    spec = ts.build_spec(
        features=ts.FEATURES,
        folds=load_country_scheme(COUNTRY) if scheme is None else scheme,
        first_test=FIRST_TEST,
        ridge_grid=RIDGE_GRID,
        inner_splits=INNER_SPLITS,
        bootstrap=bootstrap_settings() if boot is None else boot,
        min_edge=MIN_EDGE,
    )
    return spec | {
        "sources": list(SOURCES),
        "prior_win_rate": ts.PRIOR_WIN_RATE,
        "prior_strength": ts.PRIOR_STRENGTH,
        "data": dict(DATA_RULES),
    }


# ---------------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------------


def _runs_dir() -> Path:
    return frame_dir() / "long" / "runs"


def _year_files() -> list[Path]:
    return sorted(p for p in _runs_dir().glob("*.parquet") if p.stem.isdigit())


def runs_builds(files: list[Path]) -> dict[str, str]:
    """The runs table's build identity: a hash over the build manifests of the years read."""
    digest = hashlib.sha256()
    for path in files:
        manifest = frame_dir() / "_build" / f"runs-{path.stem}.json"
        digest.update(path.name.encode())
        digest.update(manifest.read_bytes() if manifest.is_file() else b"no manifest")
    first, last = (files[0].stem, files[-1].stem) if files else ("", "")
    return {"frame_runs": f"long/runs/{first}-{last}@{digest.hexdigest()[:16]}"}


def read_runs(end: date, files: list[Path] | None = None) -> pd.DataFrame:
    """The JRA runs not scratched on the development days up to `end`, column-scoped; the holdout
    days are filtered in the scan (`development_filter`) before any row is materialised."""
    files = _year_files() if files is None else files
    if not files:
        raise FileNotFoundError(f"no built runs year under {_runs_dir()}")
    keep = (
        development_filter(COUNTRY, HISTORY_START, end)
        & (ds.field("jurisdiction") == "jra")
        & (ds.field("is_scratched").is_null() | ~ds.field("is_scratched"))
    )
    table = ds.dataset([str(p) for p in files], format="parquet").to_table(
        columns=list(RUN_COLUMNS), filter=keep
    )
    return table.to_pandas()


def model_frame(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The modelled rows with the frozen features, and the counts of what was kept."""
    runs = runs.assign(race_date=pd.to_datetime(runs["race_date"]))
    runs = runs.sort_values(["race_date", "race_id", "horse_id"], kind="stable").reset_index(
        drop=True
    )
    finish = pd.to_numeric(runs["finish_pos"], errors="coerce")
    runs["finish"] = finish
    runs["won"] = (finish == 1).to_numpy()
    runs["win_odds"] = pd.to_numeric(runs["win_odds"], errors="coerce").astype(float)
    features = ts.build_features(runs)
    counts = {"history_runs": len(runs), "history_first_day": str(runs["race_date"].min().date())}

    in_span = (runs["race_date"] >= pd.Timestamp(MODEL_START)).to_numpy()
    odds = runs["win_odds"].to_numpy(dtype=float)
    priced = np.isfinite(odds) & (odds > 0)
    counts["span_runs"] = int(in_span.sum())
    counts["span_runs_unpriced"] = int((in_span & ~priced).sum())
    keep = in_span & priced
    frame = pd.concat([runs.loc[keep], features.loc[keep]], axis=1)
    size = frame.groupby("race_id")["race_id"].transform("size")
    counts["races_under_two_priced"] = int(frame.loc[size < 2, "race_id"].nunique())
    frame = frame[size >= 2]
    winners = frame.groupby("race_id")["won"].transform("sum")
    counts["races_without_winner"] = int(frame.loc[winners == 0, "race_id"].nunique())
    frame = frame.assign(
        meeting_id=frame["race_date"].dt.strftime("%Y-%m-%d") + ":" + frame["venue"].astype(str)
    )
    columns = ["race_id", "race_date", "meeting_id", "horse_id", "won", "win_odds", *ts.FEATURES]
    frame = frame[columns].reset_index(drop=True)
    counts |= {
        "model_rows": len(frame),
        "model_races": int(frame["race_id"].nunique()),
        "model_first_day": str(frame["race_date"].min().date()),
        "model_last_day": str(frame["race_date"].max().date()),
    }
    return frame, counts


# ---------------------------------------------------------------------------------------------
# The report and the summary
# ---------------------------------------------------------------------------------------------


def fold_rows(registry: Registry, git_sha: str) -> list[dict]:
    """Per fold x span of this commit: status, training rows, ridge picked and coefficients."""
    rows = []
    for record in registry.records(ts.FAMILY_ID):
        if record.git_sha != git_sha:
            continue
        notes = record.notes
        metric = record.metrics[0] if record.metrics else None
        rows.append(
            {
                "fold": record.params.get("fold"),
                "span": record.variant,
                "status": record.status,
                "train_rows": notes.get("train_rows"),
                "ridge": notes.get("ridge"),
                "gain_vs_market": None if metric is None else metric.value,
                "lo": None if metric is None else metric.lo,
                "hi": None if metric is None else metric.hi,
                "coefficients": notes.get("coefficients"),
                "error": notes.get("error"),
            }
        )
    return rows


def render_report(result: ts.StudyResult, folds: list[dict], counts: dict, about: dict) -> str:
    table = result.table
    overall = table[table["period"] == "all"]
    by_quarter = table[table["period"] != "all"]
    pivot = by_quarter.pivot_table(
        index="period", columns=["model", "baseline"], values="gain", aggfunc="first"
    )
    consistency = []
    for model, baseline in ts.PAIRS:
        sub = by_quarter[(by_quarter["model"] == model) & (by_quarter["baseline"] == baseline)]
        consistency.append(
            {
                "model": model,
                "baseline": baseline,
                "quarters": len(sub),
                "gain_positive": int((sub["gain"] > 0).sum()),
                "lo_above_0": int((sub["lo"] > 0).sum()),
                "hi_below_0": int((sub["hi"] < 0).sum()),
            }
        )
    lines = [
        f"# Training span on a basic conditional logit (Japan, #{ts.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN). Gains are per-race winner log loss of the "
        "baseline minus the model's (positive: the model is better), with the one-sided 95% "
        "meeting-bootstrap bounds (D7).",
        "",
        f"**Verdict: {result.verdict}**",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        "## Data",
        "",
        markdown_table([counts]),
        "",
        "## Paired gains, all scored quarters",
        "",
        markdown_table(overall),
        "",
        "## Consistency by quarter",
        "",
        markdown_table(consistency),
        "",
        "## Return per ¥100 at the final price (flat, p x O >= min_edge)",
        "",
        markdown_table(result.returns),
        "",
        "## Gains by quarter",
        "",
        markdown_table(
            pivot.set_axis([f"{m} vs {b}" for m, b in pivot.columns], axis=1).reset_index()
        ),
        "",
        "## Paired gains by quarter with bounds",
        "",
        markdown_table(by_quarter),
        "",
        "## Folds",
        "",
        markdown_table(folds),
        "",
        "## Failed folds",
        "",
        markdown_table([{"fold": k, "error": v} for k, v in result.failures.items()]),
    ]
    return "\n".join(lines) + "\n"


def write_committed_summary(registry: Registry, family_id: str = ts.FAMILY_ID) -> None:
    """The family's registry summary file (`write_summary`, values withheld for a licensed run)
    and the committed index with its line added; no other family's file is written."""
    directory = summary_dir(COUNTRY)
    mine = _Families(registry, {family_id})
    if not mine.records():
        return
    with tempfile.TemporaryDirectory() as scratch:
        write_summary(mine, scratch)
        for path in sorted(Path(scratch).glob("*.md")):
            if path.stem != "README":
                write_report(directory / path.name, path.read_text("utf-8"), sources=())
        fresh = Path(scratch, "README.md").read_text("utf-8").splitlines()
    index = directory / "README.md"
    committed = index.read_text("utf-8").splitlines() if index.exists() else []
    entries = {name: line for line in committed + fresh if (name := _index_family(line))}
    head = [line for line in fresh if not _index_family(line)]
    lines = [*head, *(entries[name] for name in sorted(entries))]
    write_report(index, "\n".join(lines) + "\n", sources=())


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    verdict: str
    failed_folds: int


def _failed_records(error: str, git_sha: str, builds: dict[str, str], spec: dict) -> list:
    return [
        RunRecord(
            hypothesis_id=ts.HYPOTHESIS_ID,
            family_id=ts.FAMILY_ID,
            variant=span,
            ticket=ts.TICKET,
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme="walk_forward:" + json.dumps(spec["folds"], sort_keys=True),
            components={"model": "condlogit"},
            params={"span": span, "fold": "none"},
            status="failed",
            notes={"error": error},
        )
        for span in ts.SPANS
    ]


def run_study(
    *,
    out_dir: Path | None = None,
    end: date | None = None,
    registry: Registry | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Freeze, read, score, record, report (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    end = date.today() if end is None else end
    registry = default_registry(COUNTRY) if registry is None else registry
    spec = study_spec()
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(ts.FAMILY_ID, spec)  # before any store file is opened

    builds: dict[str, str] = {}
    try:
        files = _year_files()
        builds = runs_builds(files)
        frame, counts = model_frame(read_runs(end, files))
        if log is not None:
            log(f"frame: {counts['model_rows']} rows, {counts['model_races']} races")
        result = ts.score_study(
            frame,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
        )
    except Exception as exc:
        registry.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec))
        raise
    about = {
        "family": f"`{ts.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": ts.HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()),
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report = write_report(
        out_dir / "training-span" / f"{ts.FAMILY_ID}-{spec_hash[:16]}.md",
        render_report(result, fold_rows(registry, git_sha), counts, about),
        sources=SOURCES,
    )
    return RunOutcome(
        spec_hash=spec_hash,
        report_path=report,
        verdict=result.verdict,
        failed_folds=len(result.failures),
    )


def training_span_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
) -> None:
    """Run the frozen training-span study (#1216) on the development days of the frame's runs
    table; the private report goes under the reports dir and the registry summary is rewritten.
    Prints no figure."""
    registry = default_registry(COUNTRY)
    outcome = run_study(
        out_dir=out, registry=registry, log=lambda message: print(message, file=sys.stderr)
    )
    write_committed_summary(registry)
    typer.echo(
        json.dumps(
            {
                "family_id": ts.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "failed_folds": outcome.failed_folds,
            },
            indent=2,
        )
    )
