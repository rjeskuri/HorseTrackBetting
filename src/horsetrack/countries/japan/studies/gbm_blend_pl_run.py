"""The real run of #1307's blend and finishing-order family (epic #1185).

`studies.gbm_blend_pl` holds the machinery; this module feeds it the store and records the run, as
`studies.gbm_challenger_wave3_run` does for #1338.

- `study_spec()`: `gbm_blend_pl.build_spec` against #1328's anchor as `win_return_run` freezes it
  and #1338's family as `gbm_challenger_wave3_run` froze it (its 13-concept store, decisions and
  quarters), plus the data rules, with the finishing position (`FINISH`).
- `load_frames(spec, counts)`: `win_return_run.load_frames` (every family of the spec) with
  `finish`, each runner's long/runs finish_pos (development days only).
- `run_study(...)`: an `out_dir` inside the repository is refused; the spec frozen before
  `load(spec)` is called; scored; the private report and its tables written through
  `write_report` under `out_dir`; a failure after the freeze appends one failed record per member
  and ordering x decision and re-raises.
- `gbm_blend_pl_command`: `horsetrack japan gbm-blend-pl`, the run; it prints only the outcome
  (family, spec hash, report path, failures) and writes no committed registry summary (the chosen
  member's money record is outcome-conditional, #1336).

`studies.gbm_blend_pl` (and LightGBM with it) is imported where it is used, so the CLI stays
importable where LightGBM's OpenMP runtime is absent.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import gbm_challenger_run as gcr
from horsetrack.countries.japan.studies import gbm_challenger_wave3_run as gwr
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

if TYPE_CHECKING:
    from horsetrack.countries.japan.studies import gbm_blend_pl as bp

COUNTRY = gcr.COUNTRY
SOURCES = gcr.SOURCES
FINISH = (
    "frame long/runs finish_pos as a number (NaN when not a number: scratched, fell, not "
    "recorded); the orderings' stages and the top-3 objective read it, Win reads won as before"
)
ALREADY_SCORED = (
    "#1338 (japan-gbm-challenger-v2) scored depth3 and depth3_native_nan (to 400 rounds) on this "
    "store on every quarter this family scores"
)


def _study():
    """`studies.gbm_blend_pl`, imported on use (module docstring)."""
    from horsetrack.countries.japan.studies import gbm_blend_pl

    return gbm_blend_pl


def study_spec() -> dict:
    previous = gwr.study_spec()
    spec = _study().build_spec(wrr.study_spec(), previous)
    already = dict(previous["already_read"])
    already["every_scored_quarter"] += "; " + ALREADY_SCORED
    return spec | {
        "sources": list(SOURCES),
        "data": dict(previous["data"]) | {"finish": FINISH},
        "already_read": already,
        "not_in_this_run": dict(previous["not_in_this_run"]),
    }


def load_frames(spec: Mapping, counts: dict | None = None) -> dict[str, pd.DataFrame]:
    """The study frames (`win_return_run.load_frames`) with `finish` (module docstring)."""
    frames = wrr.load_frames(spec, counts)
    parts = []
    for year in wrr._years(spec):
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "finish_pos"],
            development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
        )
        parts.append(
            pd.DataFrame(
                {
                    "race_id": runs["race_id"].astype(str).to_numpy(),
                    "horse_id": runs["horse_id"].astype(str).to_numpy(),
                    "finish": pd.to_numeric(runs["finish_pos"], errors="coerce").to_numpy(float),
                }
            )
        )
    finish = pd.concat(parts, ignore_index=True)
    out = {}
    for decision, frame in frames.items():
        merged = frame.merge(finish, on=list(KEYS), how="left", validate="one_to_one")
        if counts is not None:
            counts[decision]["rows_without_finish"] = int(merged["finish"].isna().sum())
        out[decision] = merged
    return out


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def _money_section(result: bp.BlendResult, spec: Mapping) -> list[str]:
    lines = [
        "## The money rows (#1294's protocol at the board, the quarters after the burn-in)",
        "",
    ]
    for member, money in result.money.items():
        nulls = money.nulls.assign(model=member, decision=spec["primary_decision"], price=wr.BOARD)
        lines += [
            f"### `{member}`",
            "",
            markdown_table(money.returns),
            "",
            f"Matched market-only bettor over {len(spec['null_seeds'])} null seeds; cash 100.",
            "",
            markdown_table(wrr._matched_summary(nulls)),
            "",
        ]
    return lines


def render_report(
    result: bp.BlendResult, spec: Mapping, counts: Mapping, about: Mapping[str, str]
) -> str:
    bp = _study()
    table = result.comparison
    overall = table[table["period"] == bp.ALL]
    lines = [
        f"# Ridge + GBM blend, debut interactions and the top-3 ordering backbone (Japan, "
        f"#{bp.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Gain is the reference's "
        "per-race log loss minus the variant's (positive: the variant is better), paired on the "
        f"same kept races; `{bp.ANCHOR}` is #1328's ridge anchor, `{bp.PREVIOUS}` #1338's chosen "
        "member. metric win_ll: winner log loss; top3_ll: top-3 Plackett-Luce log loss. lo and "
        "hi are one-sided bounds at the bootstrap level, whole meetings resampled (D7). Nothing "
        "is adopted (D16, D17, D19).",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        f"Variants searched (records in the family, failures and money rows included): "
        f"{result.variant_count}.",
        "",
        "## Selection (frozen rule, Win members, the anchor rows)",
        "",
        f"- chosen member: `{result.selection.member}`",
        f"- wins (overall lower bound above 0 at {spec['primary_decision']}): "
        f"{result.selection.wins}",
        "",
        "## Paired log loss, all scored quarters",
        "",
        markdown_table(overall),
        "",
        "## Blend weights per quarter",
        "",
        markdown_table(result.blend),
        "",
        "## Stage discounts per quarter",
        "",
        markdown_table(result.gammas),
        "",
        *_money_section(result, spec),
        "## By quarter",
        "",
        markdown_table(table[table["period"] != bp.ALL]),
        "",
        "## Calibration by odds band",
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
        markdown_table(result.fits.drop(columns=["cv_loss"], errors="ignore")),
        "",
        "## Exports",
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


def _failed_records(error: str, git_sha: str, builds: Mapping[str, str], spec: Mapping) -> list:
    bp = _study()
    names = [m["name"] for m in spec["members"]] + [o["name"] for o in spec["orderings"]]
    return [
        bp._record(
            spec,
            name,
            decision,
            bp.variant_params(spec, name),
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            status="failed",
            notes={"error": error},
        )
        for decision in spec["decisions"]
        for name in names
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    previous_spec: Mapping | None = None,
    load: Callable[[dict], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> gcr.RunOutcome:
    """Freeze, read, score, record, report (module docstring)."""
    bp = _study()
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    previous_spec = gwr.study_spec() if previous_spec is None else previous_spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(bp.FAMILY_ID, spec)  # before any store file is opened
    say = log or (lambda message: None)
    builds: dict[str, str] = {}
    counts: dict = {}
    try:
        if load is None:
            builds = wrr.store_builds(spec)
            frames = load_frames(spec, counts)
        else:
            frames = load(spec)
            counts = {
                d: {"rows": len(f), "races": int(f["race_id"].nunique())} for d, f in frames.items()
            }
        say(f"frames: {json.dumps(counts, sort_keys=True)}")
        result = bp.score_study(
            frames,
            spec=spec,
            previous_spec=previous_spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
            workers=workers,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        registry.append_many(_failed_records(error, git_sha, builds, spec))
        raise
    about = {
        "family": f"`{bp.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "anchor": f"`{spec['anchor']['family_id']}`, spec sha256 `{spec['anchor']['spec_hash']}`",
        "previous": f"`{spec['previous']['family_id']}`, spec sha256 "
        f"`{spec['previous']['spec_hash']}`",
        "hypothesis": bp.HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frames",
        "fold workers": str(workers),
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "gbm-blend-pl"
    stem = f"{bp.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, counts, about), sources=SOURCES
    )
    tables = {
        name: getattr(result, name)
        for name in ("comparison", "calibration", "fits", "blend", "gammas", "artifacts")
    }
    for member, money in result.money.items():
        tables |= {f"money_{member}_{k}": getattr(money, k) for k in ("bets", "returns", "nulls")}
    for name, table in tables.items():
        gcr._parquet(table, folder / f"{stem}-{name}.parquet")
    return gcr.RunOutcome(spec_hash=spec_hash, report_path=report, failed=len(result.failures))


def gbm_blend_pl_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Fold fits at once (threads).")
    ] = 1,
) -> None:
    """Run the frozen ridge + GBM blend, debut interactions and top-3 ordering family (#1307) on
    the 13-concept store against #1328's anchor and #1338's chosen member; the private report goes
    under the reports dir and every quarter's exports under the data dir. Prints only the outcome
    JSON, no figure, and writes no committed registry summary (#1336, D21)."""
    bp = _study()
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        log=lambda message: print(message, file=sys.stderr, flush=True),
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "family_id": bp.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "failures": outcome.failed,
            },
            indent=2,
        )
    )
