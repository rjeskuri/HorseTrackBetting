"""Real feature-store runner and CLI for #1342 (Dedicated Place model at BET and T-3).

Loads the 13-concept store at BET and T-3, attaches Place board `place_lo_d` (via store
`place_ln_share_d` + JRA-VAN/Team-Nave Place bounds) and final Place dividends from `y_price`,
loads `#1307`'s exported Plackett-Luce `P(top 2)` / `P(top 3)`, freezes the spec, runs
`studies.place_model.score_study`, writes the private report & tables via `write_report`, and
prints the D21-clean outcome JSON.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import typer

from horsetrack.core import paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import default_registry as feature_registry
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import gbm_challenger_wave3_run as gwr
from horsetrack.countries.japan.studies import place_model as pm
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
RIDGE_GRID = (1.0, 100.0, 10000.0)
LATE_GRID = (100.0, 10000.0, 1000000.0)
ROUNDS_GRID = (50, 100, 200, 400, 600)
GBM_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 7,
    "max_depth": 3,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.5,
    "lambda_l2": 10.0,
    "max_bin": 63,
    "num_threads": 2,
    "seed": 1342,
}
INNER_SPLITS = 2
BOOTSTRAP_SEED = 1342
PLACE_ODDS_EDGES = (1.3, 1.8, 2.5, 3.5, 5.0, 8.0, 15.0)
PLACE_BET_PRE_LATE = "place_ln_share_t2"


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


def _all_13_concept_features() -> tuple[list[str], list[str]]:
    families = {**wrr.FAMILIES, **gwr.ADDED}
    # Ensure xp_place_lo_* and xp_place_hi_* enter as store features
    reg = feature_registry()
    market_cols = list(families["market"])
    for f in reg.concept("market").features:
        if (f.name.startswith("xp_place_lo_") or f.name.startswith("xp_place_hi_")) and (
            f.name not in market_cols
        ):
            market_cols.append(f.name)
    families["market"] = market_cols
    feats: list[str] = []
    for cols in families.values():
        for c in cols:
            if c not in feats:
                feats.append(c)
    late = [c for c in wrr.late_tier() if c in feats]
    return feats, late


def resolve_pl_top3(
    decision: str,
    *,
    model_root: Path,
    family_id: str = "japan-gbm-blend-pl-v1",
    ordering: str,
    quarters: list[str],
) -> pd.DataFrame:
    """Load exported #1307 Plackett-Luce `-top3.parquet` across `quarters`."""
    dec_dir = model_root / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing #1307 ordering export dir: {dec_dir}")
    candidates = sorted(
        (p for p in dec_dir.iterdir() if p.is_dir() and p.name.startswith(family_id)),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        candidates = sorted(
            (p for p in dec_dir.iterdir() if p.is_dir() and not p.name.startswith("20")),
            key=lambda p: p.stat().st_mtime,
        )
    base = candidates[-1] if candidates else dec_dir
    parts: list[pd.DataFrame] = []
    for q in quarters:
        p = base / q / f"{ordering}-top3.parquet"
        if not p.is_file():
            continue
        df = pd.read_parquet(p, columns=["race_id", "horse_id", "p_top2", "p_top3"])
        df = df.rename(columns={"p_top2": "pl_p_top2", "p_top3": "pl_p_top3"})
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"missing {ordering} top3 for {decision} under {base}")
    out = pd.concat(parts, ignore_index=True)
    out["race_id"] = out["race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    return out


def study_spec(
    *,
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str = "order_chosen_discounted",
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    feats, late = _all_13_concept_features()
    return pm.build_spec(
        decisions=decisions,
        features=feats,
        late_features=late,
        quarters=wrr.scored_quarters()[1:],
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        ridge_grid=RIDGE_GRID,
        late_grid=LATE_GRID,
        rounds_grid=ROUNDS_GRID,
        gbm_params=GBM_PARAMS,
        inner_splits=INNER_SPLITS,
        odds_edges=PLACE_ODDS_EDGES,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        payout_rate=pm.PLACE_PAYOUT_RATE,
        pl_ordering_ref={"family_id": pl_family_id, "ordering": pl_ordering},
    ) | {"sources": list(SOURCES)}


def _place_ln_share_at_d(frame: pd.DataFrame, decision: str) -> np.ndarray:
    if decision == "T-3":
        return frame["place_ln_share_t3"].to_numpy(dtype=float)
    if decision == "BET":
        late = frame["place_ln_share_t5"].to_numpy(dtype=float) + frame[
            "place_phase_t5_d"
        ].to_numpy(dtype=float)
        return np.where(np.isfinite(late), late, frame[PLACE_BET_PRE_LATE].to_numpy(dtype=float))
    raise ValueError(f"unsupported decision {decision!r}")


def _load_one_decision(
    spec: Mapping[str, Any],
    decision: str,
    pl_top3: pd.DataFrame,
    counts: dict[str, Any],
) -> pd.DataFrame:
    from horsetrack.countries.japan.features.store import development_days, store_dir
    from horsetrack.countries.japan.models import final_odds as fm

    reg = feature_registry()
    feats = [c for c in spec["features"] if not fm.after_d(c, decision)]
    by: dict[str, list[str]] = {"market": []}
    for name in feats:
        by.setdefault(reg.feature(name).concept, []).append(name)
    place_cols = (
        ["place_ln_share_t5", "place_phase_t5_d", PLACE_BET_PRE_LATE]
        if decision == "BET"
        else ["place_ln_share_t3"]
    )
    for c in place_cols:
        if c not in by["market"]:
            by["market"].append(c)

    years = wrr._years(spec)
    base = store_dir()
    parts: list[pd.DataFrame] = []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        keep = development_days(start, end)
        f = wrr._read(
            base / "market" / decision / f"{year}.parquet",
            [*KEYS, "race_date", *by["market"]],
            keep,
        )
        for concept, cols in by.items():
            if concept == "market" or not cols:
                continue
            other = wrr._read(base / concept / decision / f"{year}.parquet", [*KEYS, *cols], keep)
            if (
                len(other) == len(f)
                and (other[list(KEYS)].to_numpy() == f[list(KEYS)].to_numpy()).all()
            ):
                f = pd.concat([f, other[cols]], axis=1)
            else:
                f = f.merge(other, on=list(KEYS), how="left", validate="one_to_one")

        races = f["race_id"].astype(str).unique().tolist()
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "venue", "finish_pos", "is_scratched"],
            development_filter(COUNTRY, start, end),
        )
        prices = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [*KEYS, "y_final_place_odds_lo", "y_place_dividend"],
            ds.field("race_id").isin(races),
        )
        f["race_id"] = f["race_id"].astype(str)
        f["horse_id"] = f["horse_id"].astype(str)
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        prices["race_id"] = prices["race_id"].astype(str)
        prices["horse_id"] = prices["horse_id"].astype(str)
        f = f.merge(runs, on=list(KEYS), how="left", validate="one_to_one")
        f = f.merge(prices, on=list(KEYS), how="left", validate="one_to_one")

        ln_pl = _place_ln_share_at_d(f, decision)
        q_pl, k_arr = pm.anchor_q_place_from_ln_share(ln_pl, f["race_id"].to_numpy())
        finish = pd.to_numeric(f["finish_pos"], errors="coerce").to_numpy(float)
        placed = np.isfinite(finish) & (k_arr > 0) & (finish >= 1) & (finish <= k_arr)
        # Reconstruct approximate place_lo_d for band calibration (q_place = k * (1/lo)/sum(1/lo))
        place_lo_approx = np.where(
            np.isfinite(q_pl) & (q_pl > 0), np.maximum(1.1, pm.PLACE_PAYOUT_RATE / q_pl), np.nan
        )
        out = pd.DataFrame(
            {
                "race_id": f["race_id"].to_numpy(),
                "horse_id": f["horse_id"].to_numpy(),
                "race_date": pd.to_datetime(f["race_date"]).to_numpy(),
                "meeting_id": (
                    pd.to_datetime(f["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + f["venue"].astype(str)
                ).to_numpy(),
                "place_ln_share_d": ln_pl,
                "place_lo_d": place_lo_approx,
                "final_place_lo": pd.to_numeric(
                    f["y_final_place_odds_lo"], errors="coerce"
                ).to_numpy(float),
                "place_dividend": pd.to_numeric(f["y_place_dividend"], errors="coerce").to_numpy(
                    float
                ),
                "placed": placed,
                "starter": ~f["is_scratched"].fillna(False).to_numpy(dtype=bool),
            }
        )
        feat_vals = {}
        for name in feats:
            col = f[name]
            if pd.api.types.is_numeric_dtype(col.dtype):
                feat_vals[name] = col.to_numpy(dtype=np.float32, na_value=np.nan)
            else:
                feat_vals[name] = col.astype("category")
        parts.append(pd.concat([out, pd.DataFrame(feat_vals)], axis=1))

    for name in feats:
        if isinstance(parts[0][name].dtype, pd.CategoricalDtype):
            levels = sorted({str(v) for p in parts for v in p[name].cat.categories})
            for p in parts:
                p[name] = p[name].cat.set_categories(levels)
    frame = pd.concat(parts, ignore_index=True)
    del parts
    frame = frame.merge(pl_top3, on=list(KEYS), how="left", validate="one_to_one")
    counts[decision] = {
        "rows": len(frame),
        "races": int(frame["race_id"].nunique()),
        "rows_with_pl": int(frame["pl_p_top3"].notna().sum()),
    }
    return frame


def render_report(
    result: pm.PlaceStudyResult,
    spec: Mapping[str, Any],
    counts: Mapping[str, Any],
    about: Mapping[str, str],
) -> str:
    overall = result.comparison[result.comparison["period"] == pm.ALL]
    by_q = result.comparison[result.comparison["period"] != pm.ALL]
    lines = [
        f"# Dedicated Place model on the 13-concept store (Japan, #{pm.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Every member enforces exact "
        "per-race sum-to-K_r probability normalization (3 for 8+, 2 for 5-7, <=4 excluded). "
        "Gain = reference per-race placed log loss minus member's (positive: member is better); "
        "brier_gain = reference per-race Brier minus member's. Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants (members x decisions): {result.variant_count}.",
        "",
        "## Paired per-race placed log loss & Brier gain (all scored quarters)",
        "",
        markdown_table(overall),
        "",
        "### By quarter",
        "",
        markdown_table(by_q),
        "",
        "## Calibration by Place odds band",
        "",
        markdown_table(result.calibration),
        "",
        "## Data",
        "",
        markdown_table([{"decision": d, **v} for d, v in counts.items()]),
        "",
        "## Fits & blend weights",
        "",
        markdown_table(result.fits),
        "",
        "## Exported OOF Place probabilities",
        "",
        markdown_table(result.artifacts),
    ]
    return "\n".join(lines) + "\n"


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    pl_model_dir: Path | None = None,
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str = "order_chosen_discounted",
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 4,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec(pl_family_id=pl_family_id, pl_ordering=pl_ordering) if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(pm.FAMILY_ID, spec)
    say = log or (lambda _m: None)
    counts: dict[str, Any] = {}
    if load is None:
        model_root = (
            paths.data_dir() / "features" / "japan" / "models" / "gbm_softmax"
            if pl_model_dir is None
            else Path(pl_model_dir)
        )
        frames: dict[str, pd.DataFrame] = {}
        for d in spec["decisions"]:
            pl_df = resolve_pl_top3(
                d,
                model_root=model_root,
                family_id=pl_family_id,
                ordering=pl_ordering,
                quarters=list(spec["quarters"]),
            )
            frames[d] = _load_one_decision(spec, d, pl_df, counts)
    else:
        frames = load(spec)
        counts = {
            d: {"rows": len(f), "races": int(f["race_id"].nunique())} for d, f in frames.items()
        }
    say(f"frames: {json.dumps(counts, sort_keys=True)}")
    result = pm.score_study(
        frames,
        spec=spec,
        registry=registry,
        git_sha=git_sha,
        sources=SOURCES,
        log=log,
        workers=workers,
    )
    about = {
        "family": f"`{pm.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": pm.HYPOTHESIS_ID,
        "pl_ordering": f"`{spec['pl_ordering_ref']}`",
        "git": git_sha,
        "workers": str(workers),
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "place-model"
    stem = f"{pm.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, counts, about), sources=SOURCES
    )
    for name in ("comparison", "calibration", "fits", "artifacts"):
        getattr(result, name).to_parquet(folder / f"{stem}-{name}.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def place_model_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Fold fits at once (threads).")
    ] = 6,
    pl_model_dir: Annotated[
        Path | None,
        typer.Option("--pl-model-dir", help="Root dir of exported #1307 ordering parquets."),
    ] = None,
    pl_family_id: Annotated[
        str, typer.Option("--pl-family-id", help="Upstream #1307 family id.")
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str, typer.Option("--pl-ordering", help="Upstream #1307 ordering name.")
    ] = "order_chosen_discounted",
) -> None:
    """Run #1342: Dedicated Place model at BET and T-3."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        pl_model_dir=pl_model_dir,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "family_id": pm.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
