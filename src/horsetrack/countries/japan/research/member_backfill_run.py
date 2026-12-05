"""#1143's real runs: `horsetrack japan member-backfill run --family <name>`.

For one mining family at a time (one heavy fit at a time on this Mac), the family's harness frame
from 2003 is built a year at a time by the family's own `real_frame` (market form's from its
`market_form_run` pieces), with ln_q_proj from the full-era-2003 fold nowcasts
(`nowcast_folds.FULL_ERA_2003`, scored from 2009-Q3); the family's frame spec is frozen first, as
its own command does. `member_backfill.backfill` then runs it from FULL_ERA_START (2003-10-04, the
era term) and from REFORM_START (2014-06-07: today's start on the same harness, the incumbent),
and `compare_overlap` compares the two real members per checkpoint on the races both predict,
overall (D9(c)'s choice: the 2003 start when its mean winner log loss is at most the 2014
start's) and per common fold (the owner's comment on #1143, 2026-12-05: the gain from more
history apart from the gain of more scored quarters). Today's member file (the confirmation's
`<stem>-t<k>`, built on the family's 2003-2019 discovery) is compared the same way beside it,
reported only.

Every comparison is a record of `OVERLAP_FAMILY` (frozen with `overlap_spec` first; one record
per family x checkpoint x comparison, a per-fold gain metric per common fold), a run that fails a
failed record there; the choice per family and checkpoint goes to the private
`reports/member-backfill/choices.json`, read by the stack's v3, and the per-fold table to the
private report (JRA-VAN figures, D21: everything through `write_report`). The frame is cached
under `features/japan/member_backfill/`, keyed by the family, its frame spec and the nowcast
manifest, so a run that stops is resumed without rebuilding it.

JRDB and debut join the stack in #1160, not here (the coordinator's note of 2026-12-05).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
    summary_dir,
    write_summary,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.models.v0 import nowcast_folds
from horsetrack.countries.japan.research import member_backfill as mb
from horsetrack.countries.japan.research import mining

COUNTRY = "japan"
TICKET = mb.TICKET
OVERLAP_FAMILY = "japan-member-backfill-overlap-v1"
STARTS = (mb.FULL_ERA_START, mb.REFORM_START)
PROJ_START = date(2009, 7, 1)  # the first scored quarter from 2003-10-04: ln_q_proj from here
FRAME_BUILD = "1143-v1"  # in the cache key: bump when the frame build changes
SOURCES = mining.SOURCES
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Family:
    """A mining family as the backfill runs it: its spec, today's member stem, and its frame."""

    key: str
    module: str  # under horsetrack.countries.japan.research
    stem: str  # today's member stem (the stack's input)

    def load(self):
        import importlib

        return importlib.import_module(f"horsetrack.countries.japan.research.{self.module}")

    def spec(self) -> mining.MiningSpec:
        module = self.load()
        if self.module == "market_form_run":  # its confirmation names no member: name it here
            return dataclasses.replace(module.mining_spec(), member=module.MEMBER)
        if self.module == "draw_mining":
            return module.run_spec()  # the run the commands make (japan-mining-draw-v2)
        return module.mining_spec()


FAMILIES = {
    f.key: f
    for f in (
        Family("market-form", "market_form_run", "form_ae_v1"),
        Family("money-flow", "money_flow", "board_flow_v1"),
        Family("cross-pool", "cross_pool_mining", "board_crosspool_v1"),
        Family("absorption", "absorption_mining", "board_absorption_v1"),
        Family("draw", "draw_mining", "draw_v1"),
        Family("layoff", "layoff_mining", "layoff_v1"),
        Family("same-day", "same_day_mining", "same_day_v1"),
    )
}


def _out_dir() -> Path:
    return paths.reports_dir() / "member-backfill"


def _members_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "members"


# --------------------------------------------------------------------------- the frame


def _market_form_frame(years: list[int], nowcasts, echo) -> pd.DataFrame:
    """#811's mining frame with ln_q_proj from PROJ_START on `nowcasts`, rows from 2003-10-04."""
    from horsetrack.countries.japan.board.snapshot import load_board_lag
    from horsetrack.countries.japan.research import market_form as mf
    from horsetrack.countries.japan.research import market_form_run as mfr
    from horsetrack.countries.japan.research import predicted_final_inputs as pfi

    end = date(years[-1], 12, 31)
    files, held = pfi.v2_day_files(PROJ_START)
    files = [f for f in files if date.fromisoformat(Path(f).stem) <= end]
    echo(f"market-form: {len(files)} day files from {PROJ_START} ({held} holdout days left out)")
    proj, paid, counts = mfr.projected_boards(files, lag=load_board_lag(), folds=nowcasts)
    echo(f"market-form: boards projected ({dict(counts)})")
    runs = mf.load_runs(mfr.RUNS_START, end)
    entries = mfr.late_entries(proj, end, start=PROJ_START)
    rows = mfr.feature_rows(runs, start=mb.FULL_ERA_START, prior=mfr.PRIOR, entries=entries)
    del runs
    return mfr.build_frame(rows, proj, paid)


def _family_frame(family: Family, years: list[int], nowcasts, echo) -> pd.DataFrame:
    module = family.load()
    if family.key == "market-form":
        return _market_form_frame(years, nowcasts, echo)
    if family.key == "layoff":
        form = module.load_form(years[-1])
        return module.real_frame(years, form=form, nowcasts=nowcasts, echo=echo)
    if family.key == "draw":
        history = module.load_history(years[-1])
        return module.real_frame(years, history=history, nowcasts=nowcasts, echo=echo)
    return module.real_frame(years, nowcasts=nowcasts, echo=echo)


def _stamp(path: Path) -> list:
    return [path.name, path.stat().st_size, path.stat().st_mtime_ns] if path.exists() else []


def build_frame(
    family: Family, *, last_year: int, registry: Registry, echo=print, rebuild: bool = False
) -> pd.DataFrame:
    """The family's harness frame from 2003 to `last_year` on the full-era-2003 nowcasts (its
    frame spec frozen first), from the cache when its key matches."""
    module = family.load()
    frame_spec = None
    if hasattr(module, "FRAME_FAMILY") and hasattr(module, "frame_spec"):
        frame_spec = module.frame_spec()
        registry.freeze_family(module.FRAME_FAMILY, frame_spec)
    folds = paths.data_dir() / "models" / COUNTRY / "v0" / "folds" / nowcast_folds.FULL_ERA_2003
    body = [
        family.key,
        FRAME_BUILD,
        _spec_hash(frame_spec) if frame_spec is not None else None,
        _stamp(folds / "manifest.json"),
        last_year,
    ]
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    cache = paths.data_dir() / "features" / COUNTRY / "member_backfill" / f"{family.key}-{key}"
    cache = cache.with_suffix(".parquet")
    if cache.exists() and not rebuild:
        echo(f"{family.key}: the cached frame {cache}")
        return pd.read_parquet(cache)
    nowcasts = nowcast_folds.load_folds(nowcast_folds.FULL_ERA_2003)
    years = list(range(mb.FULL_ERA_START.year, last_year + 1))
    frame = _family_frame(family, years, nowcasts, echo)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.name}.tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(cache)
    return frame


# --------------------------------------------------------------------------- the comparison


def overlap_spec() -> dict:
    """The comparison's pre-registered rule, frozen on OVERLAP_FAMILY before any scored read."""
    return {
        "ticket": TICKET,
        "stage": "overlap",
        "families": {f.key: f.stem for f in FAMILIES.values()},
        "starts": [s.isoformat() for s in STARTS],
        "nowcasts": nowcast_folds.FULL_ERA_2003,
        "compared": {
            "from20140607": "the 2014-06-07 start on the same harness (D9(c)'s incumbent)",
            "current": "today's member file <stem>-t<k> (the 2003-2019 discovery, reported only)",
        },
        "rule": "the real members' exports on exactly the races both predict: the mean per-race "
        "winner log loss (core.eval.scoring.per_race_log_loss, p renormalised over the "
        "starters); the 2003 start is used for the stack when its mean is at most the 2014 "
        "start's, ties included (D9(c), the test-author's ruling on #1143)",
        "per_fold": "the same per common fold (the 2003 start's member_fold), gain = the "
        "incumbent's loss less the backfill's, with its standard error over the fold's races "
        "(the owner's comment on #1143, 2026-12-05)",
        "interval": "the gain's mean +- 1.96 standard errors over the races, two-sided 95%",
    }


def _incumbent(stem: str, checkpoint: int) -> pd.DataFrame | None:
    """Today's member `<stem>-t<k>` (its own file, else the stem's file filtered), or None."""
    name = f"{stem}-t{checkpoint}"
    path = _members_dir() / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    whole = _members_dir() / f"{stem}.parquet"
    if whole.exists():
        preds = pd.read_parquet(whole)
        preds = preds.loc[preds["member"].astype(str) == name].reset_index(drop=True)
        return preds if len(preds) else None
    return None


def _gain_metrics(overlap: mb.Overlap) -> tuple[FoldMetric, ...]:
    n = len(overlap.races)
    out = [
        FoldMetric("overlap", "logloss_backfill", overlap.logloss_backfill, None, None, n),
        FoldMetric("overlap", "logloss_incumbent", overlap.logloss_incumbent, None, None, n),
        FoldMetric("overlap", "use_backfill", float(overlap.use_backfill), None, None, n),
    ]
    by = overlap.by_fold
    if len(by):
        total = (by["gain"] * by["races"]).sum() / by["races"].sum()
        out.append(FoldMetric("overlap", "gain", float(total), None, None, n))
    for r in by.itertuples(index=False):
        se = float(r.gain_se)
        lo, hi = (r.gain - Z95 * se, r.gain + Z95 * se) if math.isfinite(se) else (None, None)
        out.append(FoldMetric(str(r.member_fold), "gain", float(r.gain), lo, hi, int(r.races)))
    return tuple(out)


def _record(
    family: Family,
    checkpoint: int,
    compared: str,
    *,
    spec_hash: str,
    status: str,
    params: dict,
    metrics=(),
    error: str | None = None,
) -> RunRecord:
    return RunRecord(
        hypothesis_id=f"P{TICKET}",
        family_id=OVERLAP_FAMILY,
        variant=f"{family.key}@T-{checkpoint}|{compared}",
        ticket=TICKET,
        git_sha=mining._commit(),
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=SOURCES,
        fold_scheme="the common walk_forward folds of the two members",
        components={"harness": "research/member_backfill.py", "family": family.key},
        params={"spec_hash": spec_hash, **params},
        metrics=tuple(metrics),
        status=status,
        notes={"error": error} if error else None,
    )


def _failed(registry: Registry, family: Family, stage: str, exc: BaseException) -> None:
    spec_hash = registry.freeze_family(OVERLAP_FAMILY, overlap_spec())
    error = f"{stage}: {type(exc).__name__}: {exc}"
    record = _record(family, 0, "run", spec_hash=spec_hash, status="failed", params={}, error=error)
    mining._append_all(registry, [record])


def _fold_lines(overlap: mb.Overlap) -> list[str]:
    fmt = mining._fmt
    lines = [
        "| fold | races | LL 2003 start | LL incumbent | gain | se |",
        "|---|---|---|---|---|---|",
    ]
    for r in overlap.by_fold.itertuples(index=False):
        lines.append(
            f"| {r.member_fold} | {int(r.races)} | {fmt(r.logloss_backfill)} | "
            f"{fmt(r.logloss_incumbent)} | {fmt(r.gain)} | {fmt(r.gain_se)} |"
        )
    return lines


# --------------------------------------------------------------------------- the run


def run_family(
    key: str,
    *,
    last_year: int,
    n_boot: int = 1000,
    registry: Registry | None = None,
    echo=print,
    rebuild: bool = False,
) -> dict:
    """The family's two starts, their overlap and the choice (module docstring)."""
    family = FAMILIES[key]
    registry = registry or default_registry(COUNTRY)
    spec = family.spec()
    clock = time.monotonic()
    try:
        frame = build_frame(
            family, last_year=last_year, registry=registry, echo=echo, rebuild=rebuild
        )
    except Exception as exc:
        _failed(registry, family, "frame", exc)
        raise
    timings = {"frame_s": round(time.monotonic() - clock, 1)}
    echo(f"{key}: frame {len(frame)} rows in {timings['frame_s']} s")
    runs: dict[date, mb.Backfill] = {}
    for start in STARTS:
        clock = time.monotonic()
        try:
            runs[start] = mb.backfill(
                frame, spec, train_start=start, registry=registry, out_dir=_out_dir(), n_boot=n_boot
            )
        except Exception as exc:
            _failed(registry, family, f"backfill from {start}", exc)
            raise
        timings[f"backfill_{start:%Y%m%d}_s"] = round(time.monotonic() - clock, 1)
        echo(f"{key} from {start}: {timings[f'backfill_{start:%Y%m%d}_s']} s, {runs[start].report}")
    return compare_family(key, frame=frame, registry=registry, echo=echo, timings=timings)


def compare_family(
    key: str,
    *,
    frame: pd.DataFrame,
    registry: Registry | None = None,
    echo=print,
    timings: dict | None = None,
) -> dict:
    """The overlap of the family's two starts' real members (their files under the members
    folder) and today's member, per checkpoint: records, the choice and the private report."""
    family = FAMILIES[key]
    registry = registry or default_registry(COUNTRY)
    spec = family.spec()
    timings = timings or {}
    spec_hash = registry.freeze_family(OVERLAP_FAMILY, overlap_spec())
    choices: dict[str, dict] = {}
    records: list[RunRecord] = []
    lines = [
        f"# Member backfill overlap: {key} (#{TICKET})",
        "",
        "Private (D21): built on JRA-VAN boards; never committed.",
        "",
        f"- rule: {overlap_spec()['rule']}",
        f"- per fold: {overlap_spec()['per_fold']}",
        f"- timings (s): {timings}",
        "",
    ]
    for cp in spec.checkpoints:
        name = mb.member_name(spec, "real", cp, train_start=mb.FULL_ERA_START)
        incumbent = mb.member_name(spec, "real", cp, train_start=mb.REFORM_START)
        base = {"checkpoint": int(cp), "member_backfill": name}
        choice = {"member_backfill": name, "member_incumbent": incumbent, "use_backfill": False}
        files = {n: _members_dir() / f"{n}.parquet" for n in (name, incumbent)}
        missing = [n for n, path in files.items() if not path.exists()]
        if missing:
            error = f"no export for {missing}"
            records.append(
                _record(
                    family,
                    cp,
                    "from20140607",
                    spec_hash=spec_hash,
                    status="failed",
                    params=base | {"member_incumbent": incumbent},
                    error=error,
                )
            )
            choices[str(cp)] = choice | {"error": error}
            lines += [f"## T-{cp}", "", f"Failed: {error}.", ""]
            continue
        mine = pd.read_parquet(files[name])
        sub = frame.loc[frame["checkpoint"].to_numpy() == cp]
        pairs = [("from20140607", incumbent, pd.read_parquet(files[incumbent]))]
        current = _incumbent(family.stem, cp)
        if current is not None:
            pairs.append(("current", f"{family.stem}-t{cp}", current))
        for compared, other, preds in pairs:
            out = mb.compare_overlap(mine, preds, frame=sub)
            params = base | {
                "member_incumbent": other,
                "races": len(out.races),
                "only_backfill": int(out.only_backfill),
                "only_incumbent": int(out.only_incumbent),
                "use_backfill": bool(out.use_backfill),
            }
            records.append(
                _record(
                    family,
                    cp,
                    compared,
                    spec_hash=spec_hash,
                    status="scored" if out.races else "failed",
                    params=params,
                    metrics=_gain_metrics(out) if out.races else (),
                    error=None if out.races else "no race both predict",
                )
            )
            if compared == "from20140607":
                choice["use_backfill"] = bool(out.use_backfill)
            lines += [
                f"## T-{cp}: {name} against {other} ({compared})",
                "",
                f"- races both predict {len(out.races)}, the 2003 start's alone "
                f"{out.only_backfill}, the other's alone {out.only_incumbent}",
                f"- mean winner log loss {mining._fmt(out.logloss_backfill)} against "
                f"{mining._fmt(out.logloss_incumbent)}; used: {out.use_backfill}",
                "",
                *_fold_lines(out),
                "",
            ]
        choices[str(cp)] = choice
        del mine, sub
    mining._append_all(registry, records)
    write_summary(registry, summary_dir(COUNTRY))
    _save_choice(key, choices)
    report = write_report(
        _out_dir() / f"{key}-overlap.md", "\n".join(lines) + "\n", sources=SOURCES
    )
    echo(f"{key}: overlap report {report}")
    return {"family": key, "choices": choices, "timings": timings, "report": str(report)}


def choices_path() -> Path:
    return _out_dir() / "choices.json"


def load_choices() -> dict:
    """Each family's choice per checkpoint so far ({} before any run)."""
    path = choices_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_choice(key: str, choices: dict) -> Path:
    body = load_choices() | {key: choices}
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    return write_report(choices_path(), text, sources=SOURCES)


# --------------------------------------------------------------------------- the command

member_backfill_app = typer.Typer(
    no_args_is_help=True,
    help="#1143: the stack's members trained from 2003-10-04 beside the 2014 start.",
)


@member_backfill_app.command("run")
def run_command(
    family: str = typer.Option(..., "--family", help=f"One of {', '.join(FAMILIES)}."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the bets."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Rebuild the cached frame."),
) -> None:
    """One family's members from 2003-10-04 and from 2014-06-07, and their overlap (private
    outputs; one heavy fit at a time)."""
    if family not in FAMILIES:
        typer.echo(f"--family must be one of {', '.join(FAMILIES)}, not {family!r}", err=True)
        raise typer.Exit(2)
    result = run_family(
        family, last_year=last_year, n_boot=n_boot, echo=typer.echo, rebuild=rebuild
    )
    typer.echo(json.dumps(result, indent=2, default=str))


@member_backfill_app.command("compare")
def compare_command(
    family: str = typer.Option(..., "--family", help=f"One of {', '.join(FAMILIES)}."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year of the frame."),
) -> None:
    """The overlap alone, from the members already written and the cached frame (light)."""
    if family not in FAMILIES:
        typer.echo(f"--family must be one of {', '.join(FAMILIES)}, not {family!r}", err=True)
        raise typer.Exit(2)
    registry = default_registry(COUNTRY)
    frame = build_frame(FAMILIES[family], last_year=last_year, registry=registry, echo=typer.echo)
    result = compare_family(family, frame=frame, registry=registry, echo=typer.echo)
    typer.echo(json.dumps(result, indent=2, default=str))
