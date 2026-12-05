"""The speed figure's out-of-sample validation (#1214; the method `speed_figure.SPEC`).

`run_validation(*, ticket, years, decision="T-10", report_path, registry=None)`:

1. freezes `speed_figure.SPEC` under `speed_figure.FAMILY` in the registry (`core.eval.registry.
   default_registry("japan")` when None) before anything is read: a family frozen with another
   spec raises `FamilyAlreadyFrozen` and nothing is read, written or recorded;
2. reads `figure_best3` of the form concept at `decision` for `years` from the feature store (the
   read API drops holdout days) and the finish positions of those JRA races from the frame's
   `runs` (development days only, scratched runners out);
3. scores each race by the Spearman correlation between its runners' `figure_best3` and their
   finish order, signed so that a higher figure finishing better is positive, over the runners
   with both; a race with fewer than two such runners, or one where either side does not vary, is
   not scored;
4. summarises the scored races by their mean with a normal 95% interval clustered by race day (by
   race when every race falls on one day), overall and per year;
5. writes the private report through `core.eval.reports.write_report(..., sources=("jravan",))`
   (a path inside the repository raises `LicensedOutputInRepo`, and then no record is made), then
   appends one RunRecord. A failure after the freeze and before the report is a `failed` record.

Out of sample by construction: a figure uses races of earlier days only, and `figure_best3` only
runs known by the decision time. The figures derive from JRA-VAN, so the correlations stay in the
private report and registry (D21).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from horsetrack.core import paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features import speed_figure
from horsetrack.countries.japan.features.read import read_features
from horsetrack.countries.japan.features.store import (
    COUNTRY,
    MANIFEST,
    check_decision,
    development_days,
    store_dir,
)
from horsetrack.countries.japan.frame.blocks.runs import BLOCKS as RUNS_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import SCHEMA
from horsetrack.countries.japan.frame.build import code_version
from horsetrack.countries.japan.frame.spec import block_file, frame_dir

CONCEPT = "form"
SUMMARY = "figure_best3"
METRIC = "spearman_figure_best3_vs_finish"
SOURCES = ("jravan",)
MIN_RUNNERS = 2
Z95 = 1.959963984540054


def run_validation(
    *,
    ticket: int,
    years: Iterable[int],
    decision: str = "T-10",
    report_path: Path | str,
    registry: Registry | None = None,
) -> dict:
    """Score the figure against finish order; the summary with `run_id` and `report`."""
    registry = default_registry(COUNTRY) if registry is None else registry
    spec_hash = registry.freeze_family(speed_figure.FAMILY, speed_figure.SPEC)
    years = sorted({int(y) for y in years})
    check_decision(decision)
    params = {
        "years": years,
        "decision": decision,
        "min_runners": MIN_RUNNERS,
        "spec_hash": spec_hash,
    }
    try:
        races = _scored_races(years, decision)
        builds = _builds(years, decision)
        result = _summary(races)
    except Exception as exc:
        registry.append(_record(ticket, params, {}, (), "failed", {"error": f"{exc!r}"[:500]}))
        raise
    path = write_report(report_path, _report(result, params), sources=SOURCES)
    metrics = tuple(
        FoldMetric(fold, METRIC, s["mean"], s["ci_low"], s["ci_high"], s["n"])
        for fold, s in result["folds"].items()
    )
    status = "scored" if metrics else "failed"
    notes = {"report": _data_relative(path), "races_skipped": str(result["skipped"])}
    run_id = registry.append(_record(ticket, params, builds, metrics, status, notes))
    overall = result["folds"].get("all", _empty())
    return {
        "mean_spearman": overall["mean"],
        "ci_low": overall["ci_low"],
        "ci_high": overall["ci_high"],
        "n_races": overall["n"],
        "races_skipped": result["skipped"],
        "run_id": run_id,
        "report": str(path),
    }


def _data_relative(path: Path) -> str:
    """`path` relative to the data dir when under it (no home path in the record), else its name."""
    path, root = Path(path).resolve(), paths.data_dir()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


def _record(
    ticket: int, params: dict, builds: dict, metrics: tuple, status: str, notes: dict
) -> RunRecord:
    return RunRecord(
        hypothesis_id=f"P{ticket}",
        family_id=speed_figure.FAMILY,
        variant="v1",
        ticket=ticket,
        git_sha=code_version(),
        data_builds=builds,
        sources=SOURCES,
        fold_scheme="per year; figures walk-forward (out of sample by construction)",
        components={
            "figure": "features/speed_figure.py",
            "summary": f"features/form.py:{SUMMARY}",
            "harness": "features/speed_figure_validation.py",
        },
        params=params,
        metrics=metrics,
        status=status,
        notes=notes,
    )


def _scored_races(years: list[int], decision: str) -> pd.DataFrame:
    """One row per scored race: race_id, race day, year and its Spearman correlation; a skipped
    race has a NaN correlation."""
    features = read_features(CONCEPT, decision, years=years, columns=[SUMMARY])
    finish = _finish(years, features["race_id"].astype(str).unique())
    rows = features[["race_id", "horse_id", SUMMARY]].astype({"race_id": str, "horse_id": str})
    rows = rows.merge(finish, on=["race_id", "horse_id"], how="inner")
    rows = rows[rows[SUMMARY].notna() & rows["finish_pos"].notna()]
    every = pd.Index(sorted(features["race_id"].astype(str).unique()), name="race_id")
    race = every.get_indexer(rows["race_id"])
    # Spearman = Pearson of the within-race average ranks (ties share their mean rank)
    x = rows[SUMMARY].astype(float).groupby(race).rank(method="average").to_numpy()
    y = (-rows["finish_pos"].astype(float)).groupby(race).rank(method="average").to_numpy()
    k = len(every)
    n = np.bincount(race, minlength=k).astype(float)
    sx, sy = np.bincount(race, x, k), np.bincount(race, y, k)
    sxx, syy, sxy = (
        np.bincount(race, x * x, k),
        np.bincount(race, y * y, k),
        np.bincount(race, x * y, k),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        vx, vy = sxx - sx * sx / n, syy - sy * sy / n
        rho = (sxy - sx * sy / n) / np.sqrt(vx * vy)
    varies = (vx > 1e-9) & (vy > 1e-9)
    races = pd.DataFrame(
        {"n": n, "rho": np.where((n >= MIN_RUNNERS) & varies, rho, np.nan)}, index=every
    )
    races["day"] = [r.split(":")[1] for r in races.index]
    races["year"] = [int(d[:4]) for d in races["day"]]
    return races


def _finish(years: list[int], race_ids: np.ndarray) -> pd.DataFrame:
    """The JRA runners' finish positions of `race_ids` on development days, scratched out."""
    folder = frame_dir() / block_file(RUNS_BLOCKS[0], 0).parent
    files = [folder / f"{y}.parquet" for y in years if (folder / f"{y}.parquet").is_file()]
    columns = ["race_id", "horse_id", "finish_pos"]
    if not files or len(race_ids) == 0:
        return pd.DataFrame(columns=columns)
    scratched = ds.field("is_scratched")
    keep = (
        development_days(date(years[0], 1, 1), date(years[-1], 12, 31))
        & (ds.field("jurisdiction") == "jra")
        & ds.field("race_id").isin(pa.array(sorted(race_ids), pa.string()))
        & (scratched.is_null() | ~scratched)
    )
    dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
    found = dataset.to_table(columns=columns, filter=keep).to_pandas()
    return found.astype({"race_id": str, "horse_id": str})


def _interval(values: np.ndarray, clusters: np.ndarray) -> dict:
    """The mean with a normal 95% interval, clustered by `clusters` (by value with one cluster)."""
    n = len(values)
    if n == 0:
        return _empty()
    mean = float(values.mean())
    groups = np.unique(clusters)
    if len(groups) >= 2:
        sums = pd.Series(values - mean).groupby(clusters).sum().to_numpy()
        se = math.sqrt(len(groups) / (len(groups) - 1) * float((sums**2).sum())) / n
    elif n >= 2:
        se = float(values.std(ddof=1)) / math.sqrt(n)
    else:
        se = 0.0
    return {"mean": mean, "ci_low": mean - Z95 * se, "ci_high": mean + Z95 * se, "n": n}


def _empty() -> dict:
    return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}


def _summary(races: pd.DataFrame) -> dict:
    scored = races[races["rho"].notna()]
    folds = {}
    if len(scored):
        folds["all"] = _interval(scored["rho"].to_numpy(), scored["day"].to_numpy())
        for year, part in scored.groupby("year", sort=True):
            folds[str(year)] = _interval(part["rho"].to_numpy(), part["day"].to_numpy())
    return {"folds": folds, "skipped": int(races["rho"].isna().sum()), "races": len(races)}


def _builds(years: list[int], decision: str) -> dict[str, str]:
    """The store files' and the runs files' build ids the scores rest on, one digest each."""
    manifest = store_dir() / CONCEPT / decision / MANIFEST
    entries = (
        json.loads(manifest.read_text(encoding="utf-8"))["years"] if manifest.is_file() else {}
    )
    used = {str(y): entries[str(y)] for y in years if str(y) in entries}
    store = {y: e["sha256"] for y, e in used.items()}
    runs = {
        path: build
        for entry in used.values()
        for path, build in entry["inputs"].items()
        if "/long/runs/" in path
    }

    def digest(value: dict) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    return {f"store:{CONCEPT}/{decision}": digest(store), "frame:runs": digest(runs)}


def _report(result: dict, params: dict) -> str:
    lines = [
        f"# Speed figure validation ({speed_figure.FAMILY})",
        "",
        f"- Spec sha256: `{params['spec_hash']}` (frozen before any read)",
        f"- Summary: `{SUMMARY}` of the form concept at {params['decision']}; years "
        f"{params['years'][0]}-{params['years'][-1]}, development days only",
        f"- Metric: per JRA race, Spearman of `{SUMMARY}` against finish order (better positive); "
        f"races with fewer than {MIN_RUNNERS} runners with both, or no variation, skipped",
        f"- Races: {result['races']} read, {result['skipped']} skipped",
        "- Interval: normal 95%, clustered by race day",
        "",
        "| Fold | Races | Mean Spearman | 95% CI |",
        "|---|---:|---:|---|",
    ]
    for fold, s in result["folds"].items():
        lines.append(
            f"| {fold} | {s['n']} | {s['mean']:.4f} | [{s['ci_low']:.4f}, {s['ci_high']:.4f}] |"
        )
    return "\n".join(lines) + "\n"
