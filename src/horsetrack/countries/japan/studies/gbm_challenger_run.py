"""The real run of the LightGBM challenger on the feature store (#1306, epic #1185).

`studies.gbm_challenger` holds the machinery; this module feeds it the store and records the run.

- `CONFIGS` (the frozen LightGBM configs, simplest first), `ROUNDS_GRID` (at `LEARNING_RATE`),
  `NATIVE_NAN` (the config whose native-NaN twin is the counted extra variant).
- `study_spec()`: `gbm_challenger.build_spec` against #1294's anchor as `win_return_run` freezes
  it (`win_return_run.study_spec()`), plus the run's sources and data rules.
- `run_study(...)`: refuses an `out_dir` inside the repository, freezes the spec before
  `load(spec)` is called (default: `win_return_run.load_frames`, the store read #1294 used),
  scores (`gbm_challenger.score_study`, `workers` fold fits at once) and writes the private report
  through `write_report` under `out_dir`. A failure after the freeze appends one failed record
  per member x decision (the identity a scored run gives it) and re-raises. The anchor's freeze is
  never touched and the holdout is never opened.
- `gbm_challenger_command`: `horsetrack japan gbm-challenger`, the run; it prints the outcome
  (family, spec hash, report path, failures) and writes no committed registry summary. The
  family's money record exists only when the chosen member wins, and its label names the member,
  so publishing it would publish the selection's outcome, which D21 bars: such a record is
  outcome-conditional (#1336), so every committed summary writer (`write_summary`) and the public
  leaderboard leave it out.

`studies.gbm_challenger` (and LightGBM with it) is imported where it is used, so the CLI that
registers the command stays importable where LightGBM's OpenMP runtime is absent.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha
from horsetrack.core.eval.leaderboard import rows_from_registry
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

if TYPE_CHECKING:
    from horsetrack.countries.japan.studies import gbm_challenger as gc

COUNTRY = "japan"
SOURCES = wrr.SOURCES
LEARNING_RATE = (
    0.1  # with ROUNDS_GRID up to 400: about 0.08 s a round single-threaded at ~0.85M rows
)
# Shared by every config: leaves of at least 200 runners with a hessian floor, column and row
# subsampling, an L2 penalty, one thread per fit (the fold workers run in parallel), a fixed seed.
_COMMON = {
    "learning_rate": LEARNING_RATE,
    "min_data_in_leaf": 200,
    "min_sum_hessian_in_leaf": 2.0,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 30.0,
    "num_threads": 1,
    "seed": 1306,
}
CONFIGS = {
    "depth3": {**_COMMON, "max_depth": 3, "num_leaves": 8},
    "depth5_leaves15": {**_COMMON, "max_depth": 5, "num_leaves": 15},
    "depth5_leaves31": {**_COMMON, "max_depth": 5, "num_leaves": 31},
}
ROUNDS_GRID = (0, 25, 50, 100, 200, 400)
NATIVE_NAN = "depth3"
ALREADY_SCORED = (
    "#1294 and #1328 (family japan-win-return v1 to v3) scored the ridge anchor and the market "
    "nulls on every quarter this family scores"
)


def _study():
    """`studies.gbm_challenger`, imported on use (module docstring)."""
    from horsetrack.countries.japan.studies import gbm_challenger

    return gbm_challenger


def study_spec() -> dict:
    gc = _study()
    spec = gc.build_spec(
        wrr.study_spec(), configs=CONFIGS, rounds_grid=ROUNDS_GRID, native_nan=NATIVE_NAN
    )
    return spec | {
        "sources": list(SOURCES),
        "data": dict(wrr.DATA_RULES),
        "already_read": dict(wrr.ALREADY_READ) | {"every_scored_quarter": ALREADY_SCORED},
        "not_in_this_run": dict(wrr.NOT_IN_THIS_RUN),
    }


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def _money_rows(registry: Registry) -> pd.DataFrame:
    gc = _study()
    rows = [
        r
        for r in rows_from_registry(registry)
        if r.family_id == gc.FAMILY_ID and r.return_per_100 is not None
    ]
    return pd.DataFrame(
        [
            {
                "option_id": r.option_id,
                "selection": r.selection,
                "return_per_100": r.return_per_100,
                "ci_lo": r.ci_lo,
                "ci_hi": r.ci_hi,
                "n_bets": r.n,
                "n_meetings": r.n_meetings,
                "variants_searched": r.variants_searched,
            }
            for r in rows
        ]
    )


def _money_section(result: gc.ChallengerResult, spec: Mapping, registry: Registry) -> list[str]:
    if result.money is None:
        return [
            "## The money row",
            "",
            "Not run: the chosen member does not win (spec `wins`).",
            "",
        ]
    money = result.money
    nulls = money.nulls.assign(
        model=result.selection.member, decision=spec["primary_decision"], price=wr.BOARD
    )
    return [
        "## The money row (#1294's protocol, the chosen member's p at the board)",
        "",
        markdown_table(money.returns),
        "",
        f"### The market-only bettor matched on volume and odds band, over "
        f"{len(spec['null_seeds'])} null seeds; cash returns 100 per ¥100",
        "",
        markdown_table(wrr._matched_summary(nulls)),
        "",
        "### Leaderboard row (raw)",
        "",
        markdown_table(_money_rows(registry)),
        "",
    ]


def render_report(
    result: gc.ChallengerResult,
    spec: Mapping,
    counts: Mapping,
    about: Mapping[str, str],
    registry: Registry,
) -> str:
    gc = _study()
    comparison = result.comparison
    overall = comparison[comparison["period"] == gc.ALL]
    lines = [
        f"# LightGBM challenger to the ridge anchor (Japan, #{gc.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Gain is the anchor's per-race "
        "winner log loss minus the member's (positive: the member is better), paired on the same "
        "kept races; lo and hi are one-sided bounds at the bootstrap level, whole meetings "
        "resampled (D7). Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        f"Variants searched (members x decisions, failures included, plus the money row when it "
        f"runs): {result.variant_count}.",
        "",
        "## Selection (frozen rule)",
        "",
        f"- chosen member: `{result.selection.member}`",
        f"- wins (overall lower bound above 0 at {spec['primary_decision']}): "
        f"{result.selection.wins}",
        f"- rule: {spec['selection']}",
        "",
        "## Paired per-race winner log loss against the anchor, all scored quarters",
        "",
        markdown_table(overall),
        "",
        "### By quarter",
        "",
        markdown_table(comparison[comparison["period"] != gc.ALL]),
        "",
        *_money_section(result, spec, registry),
        "## Calibration by odds band (all scored quarters)",
        "",
        markdown_table(result.calibration),
        "",
        "## Data",
        "",
        markdown_table(
            [
                {"decision": d, **{k: x for k, x in v.items() if k != wrr.BY_QUARTER}}
                for d, v in counts.items()
            ]
        ),
        "",
        "## Fits (per member x decision x quarter)",
        "",
        markdown_table(result.fits),
        "",
        "## Fold models exported (the chosen member)",
        "",
        markdown_table(result.artifacts),
        "",
        "## Failures",
        "",
        markdown_table([{"key": k, "error": v} for k, v in result.failures.items()]),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    failed: int


def _failed_records(error: str, git_sha: str, builds: Mapping[str, str], spec: Mapping) -> list:
    gc = _study()
    return [
        gc.member_record(
            spec,
            member,
            decision,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            status="failed",
            notes={"error": error},
        )
        for decision in spec["decisions"]
        for member in gc.member_names(spec)
    ]


def _parquet(table: pd.DataFrame, target: Path) -> None:
    table.assign(
        **{c: table[c].astype(str) for c in table.columns if table[c].dtype == object}
    ).to_parquet(target, index=False)


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> RunOutcome:
    """Freeze, read, score, record, report (module docstring)."""
    gc = _study()
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(gc.FAMILY_ID, spec)  # before any store file is opened
    say = log or (lambda message: None)
    builds: dict[str, str] = {}
    counts: dict = {}
    try:
        if load is None:
            builds = wrr.store_builds(spec)
            frames = wrr.load_frames(spec, counts)
        else:
            frames = load(spec)
            counts = {
                d: {"rows": len(f), "races": int(f["race_id"].nunique())} for d, f in frames.items()
            }
        say(f"frames: {json.dumps(counts, sort_keys=True)}")
        result = gc.score_study(
            frames,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
            workers=workers,
        )
    except Exception as exc:
        registry.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec))
        raise
    about = {
        "family": f"`{gc.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "anchor": f"`{spec['anchor']['family_id']}` `{spec['anchor']['model']}`, spec sha256 "
        f"`{spec['anchor']['spec_hash']}`",
        "hypothesis": gc.HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frames",
        "fold workers": str(workers),
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "gbm-challenger"
    stem = f"{gc.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md",
        render_report(result, spec, counts, about, registry),
        sources=SOURCES,
    )
    tables = {
        name: getattr(result, name)
        for name in ("predictions", "comparison", "calibration", "fits", "artifacts")
    }
    if result.money is not None:
        tables |= {f"money_{k}": getattr(result.money, k) for k in ("bets", "returns", "nulls")}
    for name, table in tables.items():
        _parquet(table, folder / f"{stem}-{name}.parquet")
    return RunOutcome(spec_hash=spec_hash, report_path=report, failed=len(result.failures))


def gbm_challenger_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Fold fits at once (threads).")
    ] = 2,
) -> None:
    """Run the frozen LightGBM challenger (#1306) against #1294's ridge anchor on the feature
    store's development days; the private report goes under the reports dir and the chosen
    member's fold models under the data dir. Prints only the outcome JSON, no figure.

    It writes no committed registry summary for the family. The money record exists only when the
    chosen member wins and its label names the member, so it is outcome-conditional (#1336): every
    committed summary writer and the public leaderboard leave it out, since showing it would
    publish the selection's outcome, which D21 bars. The records stay in the registry under the
    data directory."""
    gc = _study()
    registry = default_registry(COUNTRY)
    outcome = run_study(
        out_dir=out,
        registry=registry,
        log=lambda message: print(message, file=sys.stderr, flush=True),
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "family_id": gc.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "failures": outcome.failed,
            },
            indent=2,
        )
    )
