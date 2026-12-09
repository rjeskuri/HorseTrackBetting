"""Real feature-store runner and CLI for #1330 (calibrated final-odds forecast Win study).

Loads the current #1325 rebuilt market + 13-concept store at BET and T-3, attaches an upstream Win
model's out-of-fold probabilities `p` (resolved dynamically from the upstream family's private
comparison table via its frozen selection rule when not specified explicitly), freezes the spec,
runs `studies.win_forecast_price.score_study`, writes the private report and parquet tables via
`write_report`, and prints the D21-clean outcome JSON.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import typer

from horsetrack.core import paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features import registry as features
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

if TYPE_CHECKING:
    from horsetrack.countries.japan.studies import win_forecast_price as wfp


def _study():
    from horsetrack.countries.japan.studies import win_forecast_price

    return win_forecast_price


def _final_odds_model():
    from horsetrack.countries.japan.models import final_odds

    return final_odds


def _final_odds_run():
    from horsetrack.countries.japan.studies import final_odds_run

    return final_odds_run


def _gbm_blend_pl():
    from horsetrack.countries.japan.studies import gbm_blend_pl

    return gbm_blend_pl


def _gbm_challenger():
    from horsetrack.countries.japan.studies import gbm_challenger

    return gbm_challenger


COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
PENALTY_GRID = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
LATE_FACTOR = 10.0
ROUNDS_GRID = (25, 50, 100, 200, 400)
GBM_PARAMS: dict[str, Any] = {
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.5,
    "lambda_l2": 10.0,
    "max_bin": 63,
    "num_threads": 2,
    "seed": 1330,
}
INNER_SPLITS = 2
BOOTSTRAP_SEED = 1330
ODDS_EDGES = wrr.ODDS_EDGES
NULL_SEEDS = wrr.NULL_SEEDS


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


def _study_features(decision: str = "BET") -> tuple[list[str], list[str], dict[str, str]]:
    forun = _final_odds_run()
    reg = features.default_registry()
    names = forun.study_features(decision, reg)
    market = {f.name: f for f in reg.concept("market").features}
    late = [
        n
        for n in names
        if n in market and features.Reason.SOURCE_NOT_YET_EXISTING in market[n].reasons
    ]
    fills: dict[str, str] = {}
    for n in names:
        fill = reg.concept(reg.feature(n).concept).fill_at(decision)
        fills[n] = (fill or features.Fill.FOLD_MEAN).value
    return names, late, fills


def resolve_win_predictions(
    decision: str,
    *,
    model_root: Path,
    family_id: str,
    member: str,
    quarters: list[str],
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> pd.DataFrame:
    """Load exported out-of-fold Win `p` parquets for `member` across `quarters`.

    Pins `f"{family_id}-{upstream_hash[:16]}"` when `upstream_hash` or `registry` provides the
    frozen spec hash; never falls back to another family's directory. Only the burn-in quarter
    (`quarters[0]`) may be absent; any missing scored quarter (`quarters[1:]`) raises
    `FileNotFoundError`.
    """
    dec_dir = model_root / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing Win model export dir: {dec_dir}")
    pinned = upstream_hash
    if pinned is None and registry is not None:
        pinned = registry.frozen_spec_hash(family_id)
        if pinned is None:
            raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    if pinned is not None:
        base = dec_dir / f"{family_id}-{pinned[:16]}"
        if not base.is_dir():
            raise FileNotFoundError(f"missing pinned upstream export dir: {base}")
    else:
        raise FileNotFoundError(
            f"cannot resolve {family_id!r} under {dec_dir} without upstream_hash or frozen registry"
        )
    parts: list[pd.DataFrame] = []
    burn_in = quarters[0] if quarters else None
    for q in quarters:
        p = base / q / f"{member}-predictions.parquet"
        if not p.is_file():
            if q == burn_in:
                continue
            raise FileNotFoundError(f"missing scored quarter {q} predictions for {member}: {p}")
        df = pd.read_parquet(p, columns=["race_id", "horse_id", "p"])
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"no {member} predictions found under {base}")
    out = pd.concat(parts, ignore_index=True)
    out["race_id"] = out["race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    return out


def resolve_chosen_win_member(
    family_id: str,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve an upstream Win family's chosen member dynamically at runtime from its private
    comparison table using its frozen selection rule (no chosen member name in public code)."""
    gbp = _gbm_blend_pl()
    gc = _gbm_challenger()
    upstream_spec = registry.frozen_spec(family_id)
    upstream_hash = registry.frozen_spec_hash(family_id)
    if upstream_spec is None or upstream_hash is None:
        raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    stem = f"{family_id}-{upstream_hash[:16]}"
    candidates = [
        root / "gbm-blend-pl" / f"{stem}-comparison.parquet",
        root / "gbm-challenger" / f"{stem}-comparison.parquet",
    ]
    comp_path = next((p for p in candidates if p.is_file()), None)
    if comp_path is None:
        raise FileNotFoundError(
            f"missing private comparison table for {stem}; checked {[str(p) for p in candidates]}"
        )
    table = pd.read_parquet(comp_path)
    if "metric" in table.columns:
        table = table[table["metric"] == "win_ll"]
    if "reference" in table.columns:
        table = table[table["reference"] == gbp.ANCHOR]
    chosen = gc.select(table, upstream_spec).member
    if chosen is None:
        raise ValueError(f"upstream family {family_id!r} frozen selection rule chose no member")
    return str(chosen)


def _store_builds(
    spec: Mapping[str, Any],
    *,
    win_family_id: str | None = None,
    win_hash: str | None = None,
) -> dict[str, str]:
    reg = features.default_registry()
    by: dict[str, list[str]] = {"market": []}
    for name in spec["features"]:
        by.setdefault(reg.feature(name).concept, []).append(name)
    sub_spec = {
        "decisions": list(spec["decisions"]),
        "quarters": list(spec["quarters"]),
        "families": by,
    }
    builds = wrr.store_builds(sub_spec)
    if win_family_id and win_hash:
        builds[f"upstream:{win_family_id}"] = win_hash[:16]
    return builds


def study_spec(
    *,
    win_family_id: str = "japan-gbm-blend-pl-v1",
    win_member: str | None = None,
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    wfp = _study()
    names, late, _ = _study_features("BET")
    fills_by_decision = {d: _study_features(d)[2] for d in decisions}
    return wfp.build_spec(
        decisions=decisions,
        features=names,
        late_features=late,
        fills=fills_by_decision,
        quarters=wrr.scored_quarters(),
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        penalty_grid=PENALTY_GRID,
        late_factor=LATE_FACTOR,
        rounds_grid=ROUNDS_GRID,
        gbm_params=GBM_PARAMS,
        inner_splits=INNER_SPLITS,
        odds_edges=ODDS_EDGES,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        null_seeds=NULL_SEEDS,
        payout_rate=wrr.payout_rate(),
        win_model_ref={"family_id": win_family_id, "member": win_member or "chosen"},
    ) | {"sources": list(SOURCES)}


def _load_one_decision(
    spec: Mapping[str, Any],
    decision: str,
    win_preds: pd.DataFrame,
    counts: dict[str, Any],
) -> pd.DataFrame:
    fm = _final_odds_model()
    forun = _final_odds_run()
    sub_spec = {
        "decision": decision,
        "features": [c for c in spec["features"] if not fm.after_d(c, decision)],
        "quarters": spec["quarters"],
    }
    by = forun._concepts(sub_spec)
    years = forun._years(sub_spec)
    parts: list[pd.DataFrame] = []
    payout = float(spec["payout_rate"])
    for year in years:
        f = forun._year(sub_spec, year, by)
        races = f["race_id"].astype(str).unique().tolist()
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "is_scratched"],
            development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
        )
        prices = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [*KEYS, "y_final_win_odds", "y_win_dividend"],
            ds.field("race_id").isin(races),
        )
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        prices["race_id"] = prices["race_id"].astype(str)
        prices["horse_id"] = prices["horse_id"].astype(str)
        f = f.merge(runs, on=list(KEYS), how="inner", validate="one_to_one")
        f = f.merge(prices, on=list(KEYS), how="left", validate="one_to_one")
        odds_d, _fb = wrr.displayed_odds(
            np.exp(f["ln_share_d"].to_numpy(dtype=float)),
            f["race_id"].to_numpy(),
            payout_rate=payout,
        )
        f["odds_d"] = odds_d
        f["final_odds"] = pd.to_numeric(f["y_final_win_odds"], errors="coerce").to_numpy(float)
        f["win_dividend"] = pd.to_numeric(f["y_win_dividend"], errors="coerce").to_numpy(float)
        f["starter"] = ~f["is_scratched"].fillna(False).to_numpy(dtype=bool)
        f = f.drop(columns=["is_scratched", "y_final_win_odds", "y_win_dividend"])
        parts.append(f)

    # Align categorical levels across years
    for name in sub_spec["features"]:
        if isinstance(parts[0][name].dtype, pd.CategoricalDtype):
            levels = sorted({str(v) for p in parts for v in p[name].cat.categories})
            for p in parts:
                p[name] = p[name].cat.set_categories(levels)
    frame = pd.concat(parts, ignore_index=True)
    del parts
    frame = frame.merge(win_preds, on=list(KEYS), how="left", validate="one_to_one")
    counts[decision] = {
        "rows": len(frame),
        "races": int(frame["race_id"].nunique()),
        "rows_with_win_p": int(frame["p"].notna().sum()),
    }
    return frame


def render_report(
    result: wfp.ForecastPriceResult,
    spec: Mapping[str, Any],
    counts: Mapping[str, Any],
    about: Mapping[str, str],
) -> str:
    wfp = _study()
    overall_ret = result.returns[result.returns["period"] == wfp.ALL]
    overall_cov = result.coverage[result.coverage["period"] == wfp.ALL]
    by_q_cov = result.coverage[result.coverage["period"] != wfp.ALL]
    by_q_ret = result.returns[result.returns["period"] != wfp.ALL]
    lines = [
        f"# Win money study with calibrated final-odds forecast (Japan, #{wfp.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Coverage and PIT are "
        "reported before any money row. Primary calibrated EV = p * kappa_b * O_plug; plug-in "
        "(kappa=1), closed-form lognormal (exp(-mu + sigma^2/2)), and final-odds ceiling are "
        "labelled diagnostics. Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants (variants x decisions): {result.variant_count}.",
        "",
        "## Residual spread coverage & PIT (all scored quarters)",
        "",
        markdown_table(overall_cov),
        "",
        "### Coverage & PIT by quarter",
        "",
        markdown_table(by_q_cov),
        "",
        "## Money rows (all scored quarters, flat ¥100 when EV >= 1)",
        "",
        markdown_table(overall_ret),
        "",
        "### Matched market bettor nulls (cash returns 100 per ¥100)",
        "",
        markdown_table(result.nulls),
        "",
        "### Money rows by quarter",
        "",
        markdown_table(by_q_ret),
        "",
        "## Data",
        "",
        markdown_table([{"decision": d, **v} for d, v in counts.items()]),
        "",
        "## Share-forecast fits",
        "",
        markdown_table(result.fits),
        "",
        "## Exported calibrated price tables",
        "",
        markdown_table(result.artifacts),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str, git_sha: str, builds: dict[str, str], spec: Mapping[str, Any]
) -> list[RunRecord]:
    wfp = _study()
    scored_qs = list(spec.get("scored_quarters") or spec["quarters"][1:])
    fold_scheme = (
        f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}"
        if scored_qs
        else "expanding_quarterly"
    )
    return [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=str(spec["family_id"]),
            variant=f"{v}:{d}",
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=fold_scheme,
            components={"model": "win_forecast_price", "variant": v},
            params=wfp.record_params(spec, decision=d, variant=v),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for d in spec["decisions"]
        for v in wfp.FROZEN_VARIANTS
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    win_model_dir: Path | None = None,
    win_family_id: str = "japan-gbm-blend-pl-v1",
    win_member: str | None = None,
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 2,
) -> RunOutcome:
    wfp = _study()
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec(win_family_id=win_family_id, win_member=win_member) if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(wfp.FAMILY_ID, spec)
    say = log or (lambda _m: None)
    counts: dict[str, Any] = {}
    builds: dict[str, str] = {}
    resolved_member = win_member or "chosen"
    win_hash = registry.frozen_spec_hash(win_family_id)
    try:
        if load is None:
            resolved_member = (
                win_member
                if win_member is not None
                else resolve_chosen_win_member(win_family_id, registry=registry)
            )
            builds = _store_builds(spec, win_family_id=win_family_id, win_hash=win_hash)
            model_root = (
                paths.data_dir() / "features" / "japan" / "models" / "gbm_softmax"
                if win_model_dir is None
                else Path(win_model_dir)
            )
            frames: dict[str, pd.DataFrame] = {}
            for d in spec["decisions"]:
                wp = resolve_win_predictions(
                    d,
                    model_root=model_root,
                    family_id=win_family_id,
                    member=resolved_member,
                    quarters=list(spec["quarters"]),
                    registry=registry,
                )
                frames[d] = _load_one_decision(spec, d, wp, counts)
        else:
            frames = load(spec)
            counts = {
                d: {"rows": len(f), "races": int(f["race_id"].nunique())} for d, f in frames.items()
            }
        say(f"frames: {json.dumps(counts, sort_keys=True)}")
        result = wfp.score_study(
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
    win_tag = win_hash[:16] if win_hash else "none"
    about = {
        "family": f"`{wfp.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": wfp.HYPOTHESIS_ID,
        "win_model": f"`{win_family_id}` (`{resolved_member}`, hash `{win_tag}`)",
        "git": git_sha,
        "workers": str(workers),
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "win-forecast-price"
    stem = f"{wfp.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, counts, about), sources=SOURCES
    )
    for name in ("coverage", "returns", "nulls", "fits", "artifacts"):
        getattr(result, name).to_parquet(folder / f"{stem}-{name}.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def win_forecast_price_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Fold fits at once (threads).")
    ] = 4,
    win_model_dir: Annotated[
        Path | None,
        typer.Option("--win-model-dir", help="Root dir of exported Win model predictions."),
    ] = None,
    win_family_id: Annotated[
        str, typer.Option("--win-family-id", help="Upstream Win family id.")
    ] = "japan-gbm-blend-pl-v1",
    win_member: Annotated[
        str | None,
        typer.Option(
            "--win-member",
            help=(
                "Optional explicit upstream Win member; defaults to the upstream family's "
                "frozen selection."
            ),
        ),
    ] = None,
) -> None:
    """Run #1330: Win money study with calibrated final-odds forecast at BET and T-3."""
    wfp = _study()
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        win_model_dir=win_model_dir,
        win_family_id=win_family_id,
        win_member=win_member,
        log=lambda m: print(m, file=sys.stderr, flush=True),
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "family_id": wfp.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
