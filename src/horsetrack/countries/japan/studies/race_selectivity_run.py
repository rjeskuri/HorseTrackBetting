"""Real runner and CLI for #1331 (Race selectivity diagnostic and 3x5 skipping family)."""

from __future__ import annotations

import hashlib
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
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.store import development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import race_selectivity as rs
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1331


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


def resolve_chosen_forecast_variant(
    family_id: str,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve #1330's best calibrated Win forecast variant dynamically from its private returns
    table (highest BET lower bound, tie-breaking on return_per_100 and name)."""
    upstream_hash = registry.frozen_spec_hash(family_id)
    if upstream_hash is None:
        raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    stem = f"{family_id}-{upstream_hash[:16]}"
    ret_path = root / "win-forecast-price" / f"{stem}-returns.parquet"
    if not ret_path.is_file():
        raise FileNotFoundError(f"missing private returns table: {ret_path}")
    table = pd.read_parquet(ret_path)
    sub = table[
        (table["decision"] == "BET")
        & (table["period"] == "all")
        & (table["variant"].astype(str).str.endswith("_calibrated"))
        & (table["n_bets"] > 0)
    ].copy()
    if sub.empty:
        raise ValueError(f"no calibrated BET rows found in {ret_path}")
    best = sub.sort_values(
        ["lo", "return_per_100", "variant"], ascending=[False, False, True]
    ).iloc[0]
    return str(best["variant"])


def _files_digest(file_paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(file_paths):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}\n".encode())
    return h.hexdigest()[:16]


def _store_builds(
    spec: Mapping[str, Any],
    *,
    upstream_family: str | None = None,
    upstream_hash: str | None = None,
) -> dict[str, str]:
    sub_spec = {
        "decisions": list(spec["decisions"]),
        "quarters": list(spec["quarters"]),
        "families": {"market": ["win_board_age_s"]},
    }
    builds = wrr.store_builds(sub_spec)
    years = sorted({int(q[:4]) for q in spec["quarters"]})
    card_files = [frame_dir() / "runners" / "card" / f"{y:04d}.parquet" for y in years]
    if any(p.is_file() for p in card_files):
        builds["frame_card"] = f"card/{years[0]}-{years[-1]}@{_files_digest(card_files)}"
    if upstream_family and upstream_hash:
        builds[f"upstream:{upstream_family}"] = upstream_hash[:16]
    return builds


def study_spec(
    *,
    upstream_family: str = "japan-win-forecast-price-v2",
    upstream_variant: str | None = None,
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    return rs.build_spec(
        decisions=decisions,
        quarters=wrr.scored_quarters()[1:],
        margins=rs.DEFAULT_MARGINS,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        upstream_ref={"family_id": upstream_family, "variant": upstream_variant or "chosen"},
    ) | {"sources": list(SOURCES)}


def _classify_tier(race_class: object) -> str:
    s = str(race_class or "").strip().lower()
    tokens = set(s.split())
    if any(k in s for k in ("new", "maiden", "debut", "新馬", "未勝利")):
        return "newcomer_maiden"
    if "l" in tokens or any(
        k in s for k in ("open", "g1", "g2", "g3", "listed", "op", "オープン", "重賞")
    ):
        return "open_graded"
    return "allowance_conditions"


def _resolve_forecast_base(
    forecast_dir: Path,
    decision: str,
    *,
    family_id: str,
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> Path:
    dec_dir = forecast_dir / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing #1330 export dir: {dec_dir}")
    pinned = upstream_hash
    if pinned is None and registry is not None:
        pinned = registry.frozen_spec_hash(family_id)
        if pinned is None:
            raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    if pinned is not None:
        base = dec_dir / f"{family_id}-{pinned[:16]}"
        if not base.is_dir():
            raise FileNotFoundError(f"missing pinned #1330 export dir: {base}")
        return base
    raise FileNotFoundError(
        f"cannot resolve {family_id!r} under {dec_dir} without upstream_hash or frozen registry"
    )


def _load_decision_frame(
    spec: Mapping[str, Any],
    decision: str,
    *,
    forecast_dir: Path,
    variant: str,
    registry: Registry | None = None,
) -> pd.DataFrame:
    family_id = str(spec["upstream_ref"]["family_id"])
    base = _resolve_forecast_base(forecast_dir, decision, family_id=family_id, registry=registry)
    parts = []
    for q in spec["quarters"]:
        p = base / q / f"{variant}.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"missing quarter {q} #1330 export for {variant}: {p}")
        parts.append(pd.read_parquet(p))
    if not parts:
        raise FileNotFoundError(f"no #1330 exports found under {base} for {variant}")
    df = pd.concat(parts, ignore_index=True)
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)

    years = sorted({int(q[:4]) for q in spec["quarters"]})
    run_parts, yp_parts, mkt_parts, card_parts = [], [], [], []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "venue", "finish_pos", "is_scratched"],
            development_filter(COUNTRY, start, end),
        )
        run_parts.append(runs)
        races = runs["race_id"].astype(str).unique().tolist()
        yp = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [*KEYS, "y_final_win_odds", "y_win_dividend"],
            ds.field("race_id").isin(races),
        )
        yp_parts.append(yp)
        mkt = wrr._read(
            store_dir() / "market" / decision / f"{year}.parquet",
            [*KEYS, "win_board_age_s"],
            development_days(start, end),
        )
        mkt_parts.append(mkt)
        card_path = frame_dir() / "runners" / "card" / f"{year}.parquet"
        if not card_path.is_file():
            raise FileNotFoundError(
                f"missing card frame block for jump/segment slicing: {card_path}"
            )
        names = pq.read_schema(card_path).names
        cols = [c for c in ("race_id", "surface", "race_class", "grade") if c in names]
        if "surface" not in cols:
            raise KeyError(f"card block {card_path} missing surface column")
        card = pq.read_table(
            card_path, columns=cols, filters=[("race_id", "in", races)]
        ).to_pandas()
        card_parts.append(card.drop_duplicates("race_id"))

    runs_all = pd.concat(run_parts, ignore_index=True)
    yp_all = pd.concat(yp_parts, ignore_index=True)
    mkt_all = pd.concat(mkt_parts, ignore_index=True)
    for t in (runs_all, yp_all, mkt_all):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)
    # Enforce development_filter strictly via inner join on runs_all
    df = df.merge(runs_all, on=list(KEYS), how="inner", validate="one_to_one")
    df = df.merge(yp_all, on=list(KEYS), how="left", validate="one_to_one")
    df = df.merge(mkt_all, on=list(KEYS), how="left", validate="one_to_one")
    card_all = pd.concat(card_parts, ignore_index=True).drop_duplicates("race_id")
    card_all["race_id"] = card_all["race_id"].astype(str)
    df = df.merge(card_all, on="race_id", how="left")

    surf_raw = df["surface"].astype(str).str.lower()
    df["is_jump"] = surf_raw.str.contains("jump|obstacle|steeplechase|障害", regex=True, na=False)
    df["surface"] = np.where(surf_raw.str.contains("dirt|ダ", regex=True, na=False), "dirt", "turf")
    cls_text = (
        df["race_class"].fillna("").astype(str)
        if "race_class" in df.columns
        else pd.Series("", index=df.index)
    )
    if "grade" in df.columns:
        cls_text = cls_text + " " + df["grade"].fillna("").astype(str)
    df["class_tier"] = cls_text.map(_classify_tier)
    df["meeting_id"] = (
        pd.to_datetime(df["race_date"]).dt.strftime("%Y-%m-%d") + ":" + df["venue"].astype(str)
    )
    df["won"] = pd.to_numeric(df["finish_pos"], errors="coerce") == 1
    df["starter"] = ~df["is_scratched"].fillna(False).to_numpy(dtype=bool)
    df["final_odds"] = pd.to_numeric(df["y_final_win_odds"], errors="coerce")
    df["win_dividend"] = pd.to_numeric(df["y_win_dividend"], errors="coerce")
    df["board_age_s"] = pd.to_numeric(df["win_board_age_s"], errors="coerce")

    # Race-normalized q_d and q_final preserving NaN when odds are missing/non-positive
    od = pd.to_numeric(df["odds_d"], errors="coerce").to_numpy(dtype=float)
    inv_d = np.where(np.isfinite(od) & (od > 0.0), 1.0 / od, np.nan)
    den_d = pd.Series(inv_d, index=df.index).groupby(df["race_id"]).transform("sum").to_numpy(float)
    df["q_d"] = np.where(np.isfinite(inv_d) & (den_d > 0.0), inv_d / den_d, np.nan)

    of = df["final_odds"].to_numpy(dtype=float)
    inv_f = np.where(np.isfinite(of) & (of > 0.0), 1.0 / of, np.nan)
    den_f = pd.Series(inv_f, index=df.index).groupby(df["race_id"]).transform("sum").to_numpy(float)
    df["q_final"] = np.where(np.isfinite(inv_f) & (den_f > 0.0), inv_f / den_f, np.nan)
    return df


def render_report(
    result: rs.SelectivityResult, spec: Mapping[str, Any], about: Mapping[str, str]
) -> str:
    lines = [
        f"# Race selectivity diagnostic and 3x5 skipping family (Japan, #{rs.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Segment diagnostic vs final "
        "price and board at d precedes all money rows. All three gates exclude jump races and "
        "floor-bound Win pools. Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants (3 gates x 5 margins x decisions): {result.variant_count}.",
        "",
        "## Segment diagnostic (winner log-loss gain, no betting)",
        "",
        markdown_table(result.diagnostics),
        "",
        "## Skipping family money rows (flat ¥100 when EV >= 1 + m)",
        "",
        markdown_table(result.returns),
        "",
        "## Prior-fold gate status by quarter",
        "",
        markdown_table(result.gates_by_quarter),
        "",
        "## Exported selective Win candidates",
        "",
        markdown_table(result.artifacts),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str, git_sha: str, builds: dict[str, str], spec: Mapping[str, Any]
) -> list[RunRecord]:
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
            variant=f"{gate}:m{float(margin):.2f}:{d}",
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=fold_scheme,
            components={"model": "race_selectivity", "gate": gate},
            params=rs.record_params(spec, decision=d, gate=gate, margin=float(margin)),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for d in spec["decisions"]
        for gate in spec.get("gates", rs.GATES)
        for margin in spec["margins"]
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    forecast_dir: Path | None = None,
    upstream_family: str = "japan-win-forecast-price-v2",
    upstream_variant: str | None = None,
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = (
        study_spec(upstream_family=upstream_family, upstream_variant=upstream_variant)
        if spec is None
        else spec
    )
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(rs.FAMILY_ID, spec)
    builds: dict[str, str] = {}
    up = spec.get("upstream_ref", {})
    up_fam = str(up.get("family_id", upstream_family))
    up_hash = registry.frozen_spec_hash(up_fam)
    resolved_variant = upstream_variant or str(up.get("variant", "chosen"))
    try:
        if load is None:
            builds = _store_builds(spec, upstream_family=up_fam, upstream_hash=up_hash)
            if resolved_variant == "chosen":
                resolved_variant = resolve_chosen_forecast_variant(up_fam, registry=registry)
            f_root = (
                paths.data_dir() / "features" / "japan" / "models" / "win_forecast_price"
                if forecast_dir is None
                else Path(forecast_dir)
            )
            frames = {
                d: _load_decision_frame(
                    spec, d, forecast_dir=f_root, variant=resolved_variant, registry=registry
                )
                for d in spec["decisions"]
            }
        else:
            frames = load(spec)
        result = rs.score_study(
            frames,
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
        "family": f"`{rs.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": rs.HYPOTHESIS_ID,
        "upstream": f"`{up_fam}` (`{resolved_variant}`)",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "race-selectivity"
    stem = f"{rs.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    for name in ("diagnostics", "returns", "gates_by_quarter", "artifacts"):
        getattr(result, name).to_parquet(folder / f"{stem}-{name}.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def race_selectivity_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    forecast_dir: Annotated[
        Path | None, typer.Option("--forecast-dir", help="Root dir of #1330 exports.")
    ] = None,
    upstream_family: Annotated[
        str, typer.Option("--upstream-family", help="#1330 calibrated Win forecast family id.")
    ] = "japan-win-forecast-price-v2",
    upstream_variant: Annotated[
        str | None,
        typer.Option(
            "--upstream-variant",
            help="Optional #1330 calibrated variant; defaults to best BET variant at runtime.",
        ),
    ] = None,
) -> None:
    """Run #1331: Race selectivity diagnostic and 3x5 skipping family at BET and T-3."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        forecast_dir=forecast_dir,
        upstream_family=upstream_family,
        upstream_variant=upstream_variant,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": rs.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
