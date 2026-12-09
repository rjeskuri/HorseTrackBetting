"""Real runner and CLI for #1343 (Place money test priced by JRA's co-placer dividend rule)."""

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
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import place_money as plm
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1343
PLACE_ODDS_EDGES = (1.3, 1.8, 2.5, 3.5, 5.0, 8.0)


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


def resolve_chosen_place_member(
    family_id: str,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve #1342's best Place member dynamically from its private comparison table."""
    upstream_hash = registry.frozen_spec_hash(family_id)
    if upstream_hash is None:
        raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    stem = f"{family_id}-{upstream_hash[:16]}"
    comp_path = root / "place-model" / f"{stem}-comparison.parquet"
    if not comp_path.is_file():
        raise FileNotFoundError(f"missing private comparison table: {comp_path}")
    table = pd.read_parquet(comp_path)
    sub = table[
        (table["decision"] == "BET")
        & (table["period"] == "all")
        & (table["reference"] == "q_place")
    ]
    sub = sub[np.isfinite(sub["gain"].to_numpy(dtype=float))]
    if sub.empty:
        raise ValueError(f"no BET q_place comparison rows found in {comp_path}")
    best = sub.sort_values(["gain", "member"], ascending=[False, True]).iloc[0]
    return str(best["member"])


def resolve_chosen_ordering(
    family_id: str,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve #1307's best top-3 ordering dynamically from its private comparison table."""
    upstream_hash = registry.frozen_spec_hash(family_id)
    if upstream_hash is None:
        raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    stem = f"{family_id}-{upstream_hash[:16]}"
    comp_path = root / "gbm-blend-pl" / f"{stem}-comparison.parquet"
    if not comp_path.is_file():
        raise FileNotFoundError(f"missing private comparison table: {comp_path}")
    table = pd.read_parquet(comp_path)
    sub = table[(table["decision"] == "BET") & (table["period"] == "all")]
    if "metric" in sub.columns:
        sub = sub[sub["metric"] == "top3_ll"]
    if "reference" in sub.columns:
        sub = sub[sub["reference"] == "anchor"]
    sub = sub[np.isfinite(sub["gain"].to_numpy(dtype=float))]
    if sub.empty:
        raise ValueError(f"no top3_ll ordering rows found in {comp_path}")
    best = sub.sort_values(["gain", "member"], ascending=[False, True]).iloc[0]
    return str(best["member"])


def _frame_builds(spec: Mapping[str, Any]) -> dict[str, str]:
    sub_spec = {
        "decisions": list(spec["decisions"]),
        "quarters": list(spec["quarters"]),
        "families": {},
    }
    return wrr.store_builds(sub_spec)


def study_spec(
    *,
    place_family: str = "japan-place-model-v2",
    place_member: str | None = None,
    ordering_family: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    return plm.build_spec(
        decisions=decisions,
        quarters=wrr.scored_quarters()[2:],
        margins=plm.DEFAULT_MARGINS,
        odds_edges=PLACE_ODDS_EDGES,
        heavy_fav_share=plm.DEFAULT_HEAVY_FAV_SHARE,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        upstream_ref={
            "place_family": place_family,
            "place_member": place_member or "chosen",
            "ordering_family": ordering_family,
            "ordering": pl_ordering or "chosen",
        },
    ) | {"sources": list(SOURCES)}


def _resolve_export_dir(
    root: Path,
    decision: str,
    *,
    family_id: str,
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> Path:
    dec_dir = root / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing export dir: {dec_dir}")
    pinned = upstream_hash
    if pinned is None and registry is not None:
        pinned = registry.frozen_spec_hash(family_id)
    if pinned is not None:
        base = dec_dir / f"{family_id}-{pinned[:16]}"
        if not base.is_dir():
            raise FileNotFoundError(f"missing pinned export dir: {base}")
        return base
    subs = sorted(
        (p for p in dec_dir.iterdir() if p.is_dir() and p.name.startswith(f"{family_id}-")),
        key=lambda p: p.name,
    )
    if not subs:
        raise FileNotFoundError(f"no export dir matching {family_id}-* under {dec_dir}")
    return subs[-1]


def _load_decision_frame(
    spec: Mapping[str, Any],
    decision: str,
    *,
    place_root: Path,
    place_member: str,
    ordering_root: Path,
    pl_ordering: str,
    registry: Registry | None = None,
) -> pd.DataFrame:
    p_base = _resolve_export_dir(
        place_root,
        decision,
        family_id=str(spec["upstream_ref"]["place_family"]),
        registry=registry,
    )
    o_base = _resolve_export_dir(
        ordering_root,
        decision,
        family_id=str(spec["upstream_ref"]["ordering_family"]),
        registry=registry,
    )
    p_parts, o_parts = [], []
    for q in spec["quarters"]:
        pf = p_base / q / f"{place_member}-predictions.parquet"
        of = o_base / q / f"{pl_ordering}-top3.parquet"
        sf = o_base / q / f"{pl_ordering}-stages.json"
        if not pf.is_file():
            raise FileNotFoundError(f"missing quarter {q} Place export: {pf}")
        if not of.is_file():
            raise FileNotFoundError(f"missing quarter {q} ordering export: {of}")
        p_parts.append(pd.read_parquet(pf))
        odf = pd.read_parquet(of, columns=["race_id", "horse_id", "u"])
        g2, g3 = 1.0, 1.0
        if sf.is_file():
            meta = json.loads(sf.read_text(encoding="utf-8"))
            gammas = meta.get("gammas") or meta.get("gamma") or {}
            if isinstance(gammas, Mapping):
                g2 = float(gammas.get("2", gammas.get("stage2", 1.0)))
                g3 = float(gammas.get("3", gammas.get("stage3", 1.0)))
            elif isinstance(gammas, (list, tuple)) and len(gammas) >= 2:
                g2, g3 = float(gammas[0]), float(gammas[1])
        odf["gamma_2"] = g2
        odf["gamma_3"] = g3
        o_parts.append(odf)
    if not p_parts or not o_parts:
        raise FileNotFoundError(f"missing #1342 or #1307 exports for {decision}")
    df = pd.concat(p_parts, ignore_index=True)
    ord_df = pd.concat(o_parts, ignore_index=True)
    for t in (df, ord_df):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)
    df = df.merge(ord_df, on=list(KEYS), how="inner", validate="one_to_one")

    # Attach displayed Place [lo, hi] from tn_late_t<k> / board_t<k>, Win share, dividends, jump
    years = sorted({int(q[:4]) for q in spec["quarters"]})
    cp = "t3" if decision == "T-3" else "t2"
    run_parts, yp_parts, b_parts, card_parts = [], [], [], []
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
            [*KEYS, "y_place_dividend"],
            ds.field("race_id").isin(races),
        )
        yp_parts.append(yp)

        # Prefer tn_late_t<k> (Team-Nave), fall back to board_t<k> (JRA-VAN)
        tn_path = frame_dir() / "runners" / f"tn_late_{cp}" / f"{year}.parquet"
        jv_path = frame_dir() / "runners" / f"board_{cp}" / f"{year}.parquet"
        b_df = None
        if tn_path.is_file():
            b_df = (
                pq.read_table(
                    tn_path,
                    columns=[
                        *KEYS,
                        f"tn_late_{cp}_win_odds",
                        f"tn_late_{cp}_place_lo",
                        f"tn_late_{cp}_place_hi",
                    ],
                    filters=[("race_id", "in", races)],
                )
                .to_pandas()
                .rename(
                    columns={
                        f"tn_late_{cp}_win_odds": "win_odds_b",
                        f"tn_late_{cp}_place_lo": "pl_lo_b",
                        f"tn_late_{cp}_place_hi": "pl_hi_b",
                    }
                )
            )
        if jv_path.is_file():
            jv = (
                pq.read_table(
                    jv_path,
                    columns=[
                        *KEYS,
                        f"board_{cp}_win_odds",
                        f"board_{cp}_place_lo",
                        f"board_{cp}_place_hi",
                    ],
                    filters=[("race_id", "in", races)],
                )
                .to_pandas()
                .rename(
                    columns={
                        f"board_{cp}_win_odds": "win_odds_jv",
                        f"board_{cp}_place_lo": "pl_lo_jv",
                        f"board_{cp}_place_hi": "pl_hi_jv",
                    }
                )
            )
            if b_df is not None:
                b_df = b_df.merge(jv, on=list(KEYS), how="outer")
                b_df["win_odds_b"] = b_df["win_odds_b"].fillna(b_df["win_odds_jv"])
                b_df["pl_lo_b"] = b_df["pl_lo_b"].fillna(b_df["pl_lo_jv"])
                b_df["pl_hi_b"] = b_df["pl_hi_b"].fillna(b_df["pl_hi_jv"])
                b_df = b_df[[*KEYS, "win_odds_b", "pl_lo_b", "pl_hi_b"]]
            else:
                b_df = jv.rename(
                    columns={
                        "win_odds_jv": "win_odds_b",
                        "pl_lo_jv": "pl_lo_b",
                        "pl_hi_jv": "pl_hi_b",
                    }
                )
        if b_df is not None:
            b_parts.append(b_df)

        card_path = frame_dir() / "runners" / "card" / f"{year}.parquet"
        if card_path.is_file():
            names = pq.read_schema(card_path).names
            surf_col = next((c for c in ("surface", "track_type") if c in names), None)
            if surf_col:
                card = (
                    pq.read_table(
                        card_path, columns=["race_id", surf_col], filters=[("race_id", "in", races)]
                    )
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                card = card.rename(columns={surf_col: "surface_raw"})
                card_parts.append(card)

    runs_all = pd.concat(run_parts, ignore_index=True)
    yp_all = pd.concat(yp_parts, ignore_index=True)
    for t in (runs_all, yp_all):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)
    df = df.merge(runs_all, on=list(KEYS), how="left", validate="one_to_one")
    df = df.merge(yp_all, on=list(KEYS), how="left", validate="one_to_one")
    if b_parts:
        b_all = pd.concat(b_parts, ignore_index=True)
        b_all["race_id"] = b_all["race_id"].astype(str)
        b_all["horse_id"] = b_all["horse_id"].astype(str)
        df = df.merge(b_all, on=list(KEYS), how="left", validate="one_to_one")
        df["place_lo_d"] = pd.to_numeric(df["pl_lo_b"], errors="coerce").fillna(df["place_lo_d"])
        df["place_hi_d"] = pd.to_numeric(df["pl_hi_b"], errors="coerce")
        win_o = pd.to_numeric(df["win_odds_b"], errors="coerce")
        inv_w = np.where(win_o > 0, 1.0 / win_o, 0.0)
        df["win_share_d"] = inv_w / df.groupby("race_id")["win_odds_b"].transform(
            lambda s: np.nansum(1.0 / s[s > 0])
        )
    else:
        df["place_hi_d"] = np.nan
        df["win_share_d"] = df["q_place"] / df["k_places"]

    if card_parts:
        c_all = pd.concat(card_parts, ignore_index=True).drop_duplicates("race_id")
        c_all["race_id"] = c_all["race_id"].astype(str)
        df = df.merge(c_all, on="race_id", how="left")
        df["is_jump"] = (
            df["surface_raw"]
            .astype(str)
            .str.lower()
            .isin(["jump", "obstacle", "steeplechase", "障害"])
        )
    else:
        df["is_jump"] = False

    df["meeting_id"] = (
        pd.to_datetime(df["race_date"]).dt.strftime("%Y-%m-%d") + ":" + df["venue"].astype(str)
    )
    finish = pd.to_numeric(df["finish_pos"], errors="coerce").to_numpy(float)
    df["placed"] = np.isfinite(finish) & (finish >= 1) & (finish <= df["k_places"].to_numpy(int))
    df["place_dividend"] = pd.to_numeric(df["y_place_dividend"], errors="coerce")
    df["starter"] = ~df["is_scratched"].fillna(False).to_numpy(dtype=bool)
    return df


def render_report(
    result: plm.PlaceMoneyResult, spec: Mapping[str, Any], about: Mapping[str, str]
) -> str:
    lines = [
        f"# Place money test priced by JRA co-placer dividend rule (Japan, #{plm.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Implied Place shares are "
        "recovered odds-only from `[lo, hi]`, combined with #1307 finishing-order co-placer "
        "probabilities via `core.pricing.stake_back_share_dividend`, and drift-calibrated strictly "
        "on prior folds. Jump races and floor-bound pools are excluded. Nothing is adopted.",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Place money rows (flat ¥100 when EV >= 1 + m)",
        "",
        markdown_table(result.returns),
        "",
        "## Exported calibrated Place (EV, SD_ticket) tables",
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
            variant=f"{variant}:m{float(margin):.2f}:{d}",
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=fold_scheme,
            components={"model": "place_money", "variant": variant},
            params={"decision": d, "variant": variant, "margin": float(margin)},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for d in spec["decisions"]
        for variant in plm.VARIANTS
        for margin in spec["margins"]
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    place_model_dir: Path | None = None,
    place_family: str = "japan-place-model-v2",
    place_member: str | None = None,
    ordering_model_dir: Path | None = None,
    ordering_family: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = (
        study_spec(
            place_family=place_family,
            place_member=place_member,
            ordering_family=ordering_family,
            pl_ordering=pl_ordering,
        )
        if spec is None
        else spec
    )
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(plm.FAMILY_ID, spec)
    builds: dict[str, str] = {}
    try:
        if load is None:
            resolved_place = (
                place_member
                if place_member is not None
                else resolve_chosen_place_member(
                    str(spec["upstream_ref"]["place_family"]), registry=registry
                )
            )
            resolved_ordering = (
                pl_ordering
                if pl_ordering is not None
                else resolve_chosen_ordering(
                    str(spec["upstream_ref"]["ordering_family"]), registry=registry
                )
            )
            builds = _frame_builds(spec)
            p_root = (
                paths.data_dir() / "features" / "japan" / "models" / "place_model"
                if place_model_dir is None
                else Path(place_model_dir)
            )
            o_root = (
                paths.data_dir() / "features" / "japan" / "models" / "gbm_softmax"
                if ordering_model_dir is None
                else Path(ordering_model_dir)
            )
            frames = {
                d: _load_decision_frame(
                    spec,
                    d,
                    place_root=p_root,
                    place_member=resolved_place,
                    ordering_root=o_root,
                    pl_ordering=resolved_ordering,
                    registry=registry,
                )
                for d in spec["decisions"]
            }
        else:
            frames = load(spec)
        result = plm.score_study(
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
        "family": f"`{plm.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": plm.HYPOTHESIS_ID,
        "upstream": f"`{spec['upstream_ref']}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "place-money"
    stem = f"{plm.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    for name in ("returns", "artifacts"):
        getattr(result, name).to_parquet(folder / f"{stem}-{name}.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def place_money_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    place_model_dir: Annotated[
        Path | None, typer.Option("--place-model-dir", help="Root dir of #1342 Place exports.")
    ] = None,
    place_family: Annotated[
        str, typer.Option("--place-family", help="#1342 Place model family id.")
    ] = "japan-place-model-v2",
    place_member: Annotated[
        str | None,
        typer.Option(
            "--place-member",
            help="Optional #1342 Place member; defaults to best BET member at runtime.",
        ),
    ] = None,
    ordering_model_dir: Annotated[
        Path | None,
        typer.Option("--ordering-model-dir", help="Root dir of #1307 ordering exports."),
    ] = None,
    ordering_family: Annotated[
        str, typer.Option("--ordering-family", help="#1307 ordering family id.")
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str | None,
        typer.Option(
            "--pl-ordering",
            help="Optional #1307 ordering; defaults to best top-3 ordering at runtime.",
        ),
    ] = None,
) -> None:
    """Run #1343: Place money test priced by JRA's co-placer dividend rule at BET and T-3."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        place_model_dir=place_model_dir,
        place_family=place_family,
        place_member=place_member,
        ordering_model_dir=ordering_model_dir,
        ordering_family=ordering_family,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": plm.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
