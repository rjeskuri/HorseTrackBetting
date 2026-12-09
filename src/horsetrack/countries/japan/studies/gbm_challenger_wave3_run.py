"""The real run of the LightGBM challenger rerun with wave 3's concepts (#1338, epic #1185).

`studies.gbm_challenger_wave3` holds the machinery; this module feeds it the store and records the
run, as `studies.gbm_challenger_run` does for #1306 (whose spec stays frozen as it is).

- `CONFIGS`, `ROUNDS_GRID`, `NATIVE_NAN`: #1306's members unchanged.
- `study_spec()`: `gbm_challenger_wave3.build_spec` against #1328's anchor as `win_return_run`
  freezes it and #1306's family as `gbm_challenger_run` froze it, on the full 13-concept store:
  the anchor's wave 1+2 families, wave 3's (`missing_values_wave3.FAMILIES`) and jrdb_joa and
  debut (`missing_values_wave3.CHECKED`), each at the fill its concept declares at the decision
  (`Concept.fill_at`; course_draw keeps fold_mean, #1339).
- `run_study(...)`: `gbm_challenger_run.run_study`'s contract under `gbm_challenger_wave3`: an
  `out_dir` inside the repository is refused, the spec frozen before `load(spec)` is called
  (default: `win_return_run.load_frames`, which reads every family of the spec), scored, and the
  private report written through `write_report` under `out_dir`; a failure after the freeze
  appends one failed record per member x decision and re-raises.
- `gbm_challenger_v2_command`: `horsetrack japan gbm-challenger-v2`, the run; it prints the
  outcome (family, spec hash, report path, failures) and writes no committed registry summary
  (the money record, when there is one, is outcome-conditional, #1336).

`studies.gbm_challenger_wave3` (and LightGBM with it) is imported where it is used, so the CLI
stays importable where LightGBM's OpenMP runtime is absent.
"""

from __future__ import annotations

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
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import default_registry as feature_registry
from horsetrack.countries.japan.studies import gbm_challenger_run as gcr
from horsetrack.countries.japan.studies import missing_values_wave3 as mv3
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

if TYPE_CHECKING:
    from horsetrack.countries.japan.studies import gbm_challenger as gc

COUNTRY = gcr.COUNTRY
SOURCES = gcr.SOURCES
CONFIGS = gcr.CONFIGS
ROUNDS_GRID = gcr.ROUNDS_GRID
NATIVE_NAN = gcr.NATIVE_NAN
ADDED = {**mv3.FAMILIES, **mv3.CHECKED}
WAVE_3 = (
    "the 13-concept store: waves 1 and 2 (the anchor's families) plus #1278's wave 3 (course_draw, "
    "going, field_relative) and jrdb_joa and debut (#1287's declared fills), each at its concept's "
    "declared fill at the decision (course_draw fold_mean, #1339); the anchor itself stays on "
    "waves 1 and 2"
)
ALREADY_SCORED = (
    "#1306 (japan-gbm-challenger-v1) scored these members on the waves 1+2 store on every quarter "
    "this family scores"
)


def _study():
    """`studies.gbm_challenger_wave3`, imported on use (module docstring)."""
    from horsetrack.countries.japan.studies import gbm_challenger_wave3

    return gbm_challenger_wave3


def study_spec() -> dict:
    gw = _study()
    anchor = wrr.study_spec()
    features = feature_registry()
    fills = {
        d: {c: features.concept(c).fill_at(d).value for c in ADDED} for d in anchor["decisions"]
    }
    spec = gw.build_spec(
        anchor,
        gcr.study_spec(),
        added=ADDED,
        added_fills=fills,
        configs=CONFIGS,
        rounds_grid=ROUNDS_GRID,
        native_nan=NATIVE_NAN,
    )
    return spec | {
        "sources": list(SOURCES),
        "data": dict(wrr.DATA_RULES) | {"wave_3": WAVE_3},
        "already_read": dict(wrr.ALREADY_READ)
        | {"every_scored_quarter": gcr.ALREADY_SCORED + "; " + ALREADY_SCORED},
        "not_in_this_run": {k: v for k, v in wrr.NOT_IN_THIS_RUN.items() if k != "wave_3"},
    }


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def _money_section(result: gc.ChallengerResult, spec: Mapping) -> list[str]:
    if result.money is None:
        return [
            "## The money row",
            "",
            "Not run: the chosen member does not win (spec `wins`).",
            "",
        ]
    nulls = result.money.nulls.assign(
        model=result.selection.member, decision=spec["primary_decision"], price=wr.BOARD
    )
    return [
        "## The money row (#1294's protocol, the chosen member's p at the board)",
        "",
        markdown_table(result.money.returns),
        "",
        f"### The market-only bettor matched on volume and odds band, over "
        f"{len(spec['null_seeds'])} null seeds; cash returns 100 per ¥100",
        "",
        markdown_table(wrr._matched_summary(nulls)),
        "",
    ]


def render_report(
    result: gc.ChallengerResult, spec: Mapping, counts: Mapping, about: Mapping[str, str]
) -> str:
    gw = _study()
    comparison = result.comparison
    overall = comparison[comparison["period"] == gw.ALL]
    lines = [
        f"# LightGBM challenger rerun on the 13-concept store (Japan, #{gw.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Gain is the reference's "
        "per-race winner log loss minus the member's (positive: the member is better), paired on "
        f"the same kept races; reference `{gw.ANCHOR}` is #1328's ridge anchor, `{gw.PREVIOUS}` "
        "#1306's chosen member. lo and hi are one-sided bounds at the bootstrap level, whole "
        "meetings resampled (D7). Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        f"Variants searched (members x decisions, failures included, plus the money row when it "
        f"runs): {result.variant_count}.",
        "",
        "## Selection (frozen rule, the anchor rows)",
        "",
        f"- chosen member: `{result.selection.member}`",
        f"- wins (overall lower bound above 0 at {spec['primary_decision']}): "
        f"{result.selection.wins}",
        f"- rule: {spec['selection']}",
        "",
        "## Paired per-race winner log loss, all scored quarters",
        "",
        markdown_table(overall),
        "",
        "### By quarter",
        "",
        markdown_table(comparison[comparison["period"] != gw.ALL]),
        "",
        *_money_section(result, spec),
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
        "## Fold models exported (every working member)",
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


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> gcr.RunOutcome:
    """Freeze, read, score, record, report (module docstring)."""
    gw = _study()
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(gw.FAMILY_ID, spec)  # before any store file is opened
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
        result = gw.score_study(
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
        error = f"{type(exc).__name__}: {exc}"
        registry.append_many(gcr._failed_records(error, git_sha, builds, spec))
        raise
    previous = spec["previous"]
    about = {
        "family": f"`{gw.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "anchor": f"`{spec['anchor']['family_id']}` `{spec['anchor']['model']}`, spec sha256 "
        f"`{spec['anchor']['spec_hash']}`",
        "previous": f"`{previous['family_id']}`, spec sha256 `{previous['spec_hash']}`",
        "hypothesis": gw.HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frames",
        "fold workers": str(workers),
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "gbm-challenger"
    stem = f"{gw.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, counts, about), sources=SOURCES
    )
    tables = {
        name: getattr(result, name)
        for name in ("predictions", "comparison", "calibration", "fits", "artifacts")
    }
    if result.money is not None:
        tables |= {f"money_{k}": getattr(result.money, k) for k in ("bets", "returns", "nulls")}
    for name, table in tables.items():
        gcr._parquet(table, folder / f"{stem}-{name}.parquet")
    return gcr.RunOutcome(spec_hash=spec_hash, report_path=report, failed=len(result.failures))


def gbm_challenger_v2_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Fold fits at once (threads).")
    ] = 2,
) -> None:
    """Run the frozen LightGBM challenger rerun (#1338) on the 13-concept store against #1328's
    ridge anchor and #1306's chosen member; the private report goes under the reports dir and
    every working member's fold models under the data dir. Prints only the outcome JSON, no
    figure, and writes no committed registry summary (the money record is outcome-conditional,
    #1336, so committed summaries and the public leaderboard leave it out, D21)."""
    gw = _study()
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        log=lambda message: print(message, file=sys.stderr, flush=True),
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "family_id": gw.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "failures": outcome.failed,
            },
            indent=2,
        )
    )
