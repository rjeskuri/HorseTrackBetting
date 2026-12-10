"""Real 13-concept store runner and CLI for #1368 (`japan-dual-stage-order-v1`).

Loads all registered causal features (`612` at `BET`, `606` at `T-3`) across all 13 concepts
(`2003–2026Q3`, development days only, D14 holdout never opened) plus race-card and intraday
post-time/surface/regime metadata from `frame/long/runs` and `frame/runners/y_price`, freezes the
study specification before touching data, scores the 3-family Stage-1 Win stack + dedicated
Stage-2/3 Co-Finisher head + 6-feature pairwise pace/draw synergy head across `BET` and `T-3`, and
writes private reports and `#1307`-compatible + enriched ordering parquets outside the repository.
"""

from __future__ import annotations

import hashlib
import json
import os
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

from horsetrack.core import env, paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.features import registry as feat_reg
from horsetrack.countries.japan.features.registry import Reason
from horsetrack.countries.japan.features.store import development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1368

RUNS_METADATA_COLS = (
    "race_id",
    "horse_id",
    "jurisdiction",
    "venue",
    "surface",
    "race_no",
    "post_time_local",
    "race_class",
    "weight_type",
    "field_size",
    "sex",
    "horse_no",
    "bracket",
    "draw",
    "trainer_code",
    "is_scratched",
    "finish_pos",
)


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    export_dirs: dict[str, Path]


def _study():
    from horsetrack.countries.japan.studies import dual_stage_order

    return dual_stage_order


def _late_features(reg: feat_reg.Registry) -> list[str]:
    out: list[str] = []
    for c in reg.concepts():
        for f in reg.concept(c).features:
            if Reason.SOURCE_NOT_YET_EXISTING in f.reasons:
                out.append(f.name)
    return out


def study_spec() -> dict[str, Any]:
    from horsetrack.countries.japan.studies import final_odds_run as forun

    dso = _study()
    reg = feat_reg.default_registry()
    feats_by_dec = {dec: forun.study_features(dec, reg) for dec in DECISIONS}
    boot = wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED}
    embargo = load_country_scheme(COUNTRY).embargo_days
    return dso.build_spec(
        quarters=wrr.scored_quarters(),
        decisions=DECISIONS,
        primary_decision="BET",
        features_by_decision=feats_by_dec,
        late_features=_late_features(reg),
        embargo_days=embargo,
        bootstrap=boot,
        upstream_ref={"previous_ordering_family": "japan-gbm-blend-pl-v1"},
    ) | {"sources": list(SOURCES)}


def _store_builds(spec: Mapping[str, Any]) -> dict[str, str]:
    reg = feat_reg.default_registry()
    years = [str(y) for y in wrr._years(spec)]
    builds: dict[str, str] = {}
    for dec in spec["decisions"]:
        concepts_used = {
            reg.feature(f).concept
            for f in spec["features_by_decision"][dec]
            if f in {ft.name for c in reg.concepts() for ft in reg.concept(c).features}
        }
        for concept in sorted(concepts_used | {"market"}):
            manifest = store_dir() / concept / dec / "manifest.json"
            if not manifest.is_file():
                continue
            entries = json.loads(manifest.read_text("utf-8")).get("years", {})
            digest = hashlib.sha256(
                json.dumps({y: entries.get(y, {}).get("sha256") for y in years}).encode()
            ).hexdigest()[:16]
            builds[f"store_{concept}_{dec}"] = f"{concept}/{dec}/{years[0]}-{years[-1]}@{digest}"
    for block, folder in (("runs", "long/runs"), ("y_price", "runners/y_price")):
        digest = hashlib.sha256()
        for y in years:
            rec = frame_dir() / "_build" / f"{block}-{y}.json"
            digest.update(rec.read_bytes() if rec.is_file() else b"no record")
        builds[f"frame_{block}"] = f"{folder}/{years[0]}-{years[-1]}@{digest.hexdigest()[:16]}"
    return dict(sorted(builds.items()))


def _load_one_decision(
    spec: Mapping[str, Any],
    decision: str,
    reg: feat_reg.Registry,
) -> pd.DataFrame:
    feat_names = list(spec["features_by_decision"][decision])
    by_concept: dict[str, list[str]] = {"market": []}
    for fn in feat_names:
        by_concept.setdefault(reg.feature(fn).concept, []).append(fn)
    for sc in wrr._share_columns(decision):
        if sc not in by_concept["market"]:
            by_concept["market"].append(sc)

    base = store_dir()
    p_rate = wrr.payout_rate()
    year_frames: list[pd.DataFrame] = []

    for year in wrr._years(spec):
        start, end = date(year, 1, 1), min(date(year, 12, 31), wrr._holdout_start())
        keep = development_days(start, end)
        mkt_p = base / "market" / decision / f"{year}.parquet"
        frame = wrr._read(mkt_p, [*KEYS, "race_date", *by_concept["market"]], keep)
        if frame.empty:
            continue

        for concept, cols in by_concept.items():
            if concept == "market" or not cols:
                continue
            other = wrr._read(base / concept / decision / f"{year}.parquet", [*KEYS, *cols], keep)
            if (
                len(other) == len(frame)
                and (other[list(KEYS)].to_numpy() == frame[list(KEYS)].to_numpy()).all()
            ):
                frame = pd.concat([frame, other[cols]], axis=1)
            else:
                frame = frame.merge(other, on=list(KEYS), how="left", validate="one_to_one")

        runs_p = frame_dir() / "long" / "runs" / f"{year}.parquet"
        import pyarrow.parquet as pq

        schema_names = set(pq.read_schema(runs_p).names)
        missing_runs = [c for c in RUNS_METADATA_COLS if c not in schema_names]
        if missing_runs:
            raise ValueError(
                f"frame/long/runs/{year}.parquet missing required metadata columns: {missing_runs}"
            )
        runs = wrr._read(runs_p, list(RUNS_METADATA_COLS), development_filter(COUNTRY, start, end))
        if "jurisdiction" in runs.columns:
            runs = runs[runs["jurisdiction"].astype(str) == "jra"]
            jra_rids = set(runs["race_id"].astype(str).unique())
            frame = frame[frame["race_id"].astype(str).isin(jra_rids)].reset_index(drop=True)
        if frame.empty:
            continue

        races_list = frame["race_id"].astype(str).unique().tolist()
        prices = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [*KEYS, "y_final_win_odds", "y_win_dividend"],
            ds.field("race_id").isin(races_list),
        )
        frame = frame.merge(runs, on=list(KEYS), how="left", validate="one_to_one")
        frame = frame.merge(prices, on=list(KEYS), how="left", validate="one_to_one")

        ln_sh = wrr.ln_share_at_d(frame, decision)
        sh = np.where(np.isfinite(ln_sh), np.exp(ln_sh), np.nan)
        rids_arr = frame["race_id"].astype(str).to_numpy()
        odds_d, _ = wrr.displayed_odds(sh, rids_arr, payout_rate=p_rate)
        inv_o = np.where(np.isfinite(odds_d) & (odds_d > 0.0), 1.0 / odds_d, np.nan)
        q_norm = np.full(len(frame), np.nan, dtype=float)
        ok_o = np.isfinite(inv_o)
        if ok_o.any():
            c_o, _ = pd.factorize(rids_arr[ok_o])
            den_o = np.bincount(c_o, weights=inv_o[ok_o])
            q_norm[ok_o] = inv_o[ok_o] / den_o[c_o]

        fin_num = pd.to_numeric(frame["finish_pos"], errors="coerce").to_numpy(dtype=float)
        is_scr = (
            frame["is_scratched"].fillna(False).to_numpy(dtype=bool)
            if "is_scratched" in frame.columns
            else np.zeros(len(frame), dtype=bool)
        )
        venues = frame["venue"].astype(str).to_numpy()
        dt_s = pd.to_datetime(frame["race_date"])

        core = pd.DataFrame(
            {
                "race_id": rids_arr,
                "horse_id": frame["horse_id"].astype(str).to_numpy(),
                "race_date": dt_s.to_numpy(),
                "venue": venues,
                "meeting_id": (dt_s.dt.strftime("%Y-%m-%d") + ":" + pd.Series(venues)).to_numpy(),
                "surface": frame["surface"].astype(str).to_numpy()
                if "surface" in frame.columns
                else "turf",
                "race_no": pd.to_numeric(frame["race_no"], errors="coerce")
                .fillna(6.0)
                .to_numpy(np.float32)
                if "race_no" in frame.columns
                else np.float32(6.0),
                "post_time_local": frame["post_time_local"].to_numpy()
                if "post_time_local" in frame.columns
                else np.nan,
                "race_class": frame["race_class"].astype(str).to_numpy()
                if "race_class" in frame.columns
                else "C1",
                "weight_type": frame["weight_type"].astype(str).to_numpy()
                if "weight_type" in frame.columns
                else "set",
                "field_size": pd.to_numeric(frame["field_size"], errors="coerce")
                .fillna(14.0)
                .to_numpy(np.float32)
                if "field_size" in frame.columns
                else np.float32(14.0),
                "sex": frame["sex"].astype(str).to_numpy() if "sex" in frame.columns else "M",
                "horse_no": pd.to_numeric(frame["horse_no"], errors="coerce")
                .fillna(0)
                .to_numpy(np.int16)
                if "horse_no" in frame.columns
                else np.int16(0),
                "bracket": pd.to_numeric(frame["bracket"], errors="coerce")
                .fillna(-1)
                .to_numpy(np.int16)
                if "bracket" in frame.columns
                else np.int16(-1),
                "draw": pd.to_numeric(frame["draw"], errors="coerce").fillna(0).to_numpy(np.int16)
                if "draw" in frame.columns
                else np.int16(0),
                "trainer_code": frame["trainer_code"].astype(str).to_numpy()
                if "trainer_code" in frame.columns
                else "",
                "starter": ~is_scr,
                "won": (fin_num == 1.0),
                "finish": fin_num,
                "odds_d": odds_d,
                "final_odds": pd.to_numeric(frame["y_final_win_odds"], errors="coerce").to_numpy(
                    float
                ),
                "q": q_norm,
                "win_dividend": pd.to_numeric(frame["y_win_dividend"], errors="coerce")
                .fillna(0.0)
                .to_numpy(float),
            }
        )

        f_dict: dict[str, Any] = {}
        for fn in feat_names:
            col = frame[fn]
            if pd.api.types.is_numeric_dtype(col.dtype) or pd.api.types.is_bool_dtype(col.dtype):
                f_dict[fn] = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float32)
            else:
                f_dict[fn] = col.astype("category")
        year_frames.append(pd.concat([core, pd.DataFrame(f_dict)], axis=1))

    if not year_frames:
        raise ValueError(f"no development store rows loaded for decision {decision!r}")
    return pd.concat(year_frames, ignore_index=True)


def load_frames(spec: Mapping[str, Any], counts: dict | None = None) -> dict[str, pd.DataFrame]:
    reg = feat_reg.default_registry()
    out: dict[str, pd.DataFrame] = {}
    for dec in spec["decisions"]:
        df_d = _load_one_decision(spec, str(dec), reg)
        if counts is not None:
            counts[str(dec)] = {"rows": len(df_d), "races": int(df_d["race_id"].nunique())}
        out[str(dec)] = df_d
    return out


def resolve_chosen_dual_stage_ordering(
    family_id: str | None = None,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve `#1368`'s best ordering dynamically at runtime from its private comparison table."""
    dso = _study()
    fam = dso.FAMILY_ID if family_id is None else str(family_id)
    up_hash = registry.frozen_spec_hash(fam)
    if up_hash is None:
        raise FileNotFoundError(f"upstream family {fam!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    comp_path = root / "dual-stage-order" / f"{fam}-{up_hash[:16]}-comparison.parquet"
    if not comp_path.is_file():
        raise FileNotFoundError(f"missing private comparison table: {comp_path}")
    tbl = pd.read_parquet(comp_path)
    sub = tbl[
        (tbl["decision"] == "BET") & (tbl["metric"] == "top2_pair_ll") & (tbl["period"] == "all")
    ]
    sub = sub[np.isfinite(pd.to_numeric(sub["gain"], errors="coerce").to_numpy(float))]
    if sub.empty:
        raise ValueError(f"no finite top2_pair_ll ordering rows in {comp_path}")
    best = sub.sort_values(["gain", "member"], ascending=[False, True]).iloc[0]
    return str(best["member"])


def _render_report(
    res: Any,
    spec: Mapping[str, Any],
    *,
    spec_hash: str,
    git_sha: str,
) -> str:
    dso = _study()
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Dual-stage full-store ordering ensemble & pair synergy (Japan, #1368)",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates the 3-family "
        "Stage-1 Win OOF simplex stack (`elastic_condlogit` + `gbm_depth4_et` + `gbm_pl_depth3`) "
        "plus dedicated Stage-2/3 Co-Finisher head (`gbm_cofinish_depth4`) and 6-feature pairwise "
        "pace/draw synergy kernel (`psi_{ij}`) on the full 13-concept store with causal same-day "
        "`(venue, surface)` track bias. Nothing is adopted (D16, D17, D19).",
        "",
        f"- family: `{dso.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        f"- hypothesis: `{dso.HYPOTHESIS_ID}`",
        f"- chosen_win_member (primary BET): `{res.chosen_win_member}`",
        f"- chosen_ordering (primary BET): `{res.chosen_ordering}`",
        f"- git: `{git_sha}`",
        f"- written (UTC): `{now_utc}`",
        "",
        f"Frozen counted variants: {res.variant_count}.",
        "",
        "## Paired log-loss gain vs market board across all scored quarters (D7 meeting bootstrap)",
        "",
        markdown_table(res.comparison),
        "",
        "## Out-of-fold 3-family Stage-1 simplex blend weights per quarter",
        "",
        markdown_table(res.blend_weights) if not res.blend_weights.empty else "_none_",
        "",
        "## Out-of-fold Stage-2 combiner & 6-term pairwise synergy parameters per quarter",
        "",
        markdown_table(res.stage_params) if not res.stage_params.empty else "_none_",
        "",
        "## Fold fit timings & diagnostics",
        "",
        markdown_table(res.fits) if not res.fits.empty else "_none_",
        "",
    ]
    return "\n".join(lines)


def run_study(
    *,
    out_dir: Path | None = None,
    export_root: Path | None = None,
    registry: Registry | None = None,
    spec_override: Mapping[str, Any] | None = None,
    load: Callable[[Mapping[str, Any], dict | None], Mapping[str, pd.DataFrame]] | None = None,
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    dso = _study()
    target_out = (paths.reports_dir() / "dual-stage-order") if out_dir is None else Path(out_dir)
    target_exp = (
        (paths.data_dir() / "features" / "japan" / "models" / "dual_stage_order")
        if export_root is None
        else Path(export_root)
    )
    repo_r = env.repo_root()
    if is_inside(target_out, repo_r):
        raise LicensedOutputInRepo(f"refusing to write licensed report inside repo: {target_out}")
    if is_inside(target_exp, repo_r):
        raise LicensedOutputInRepo(
            f"refusing to write licensed model exports inside repo: {target_exp}"
        )

    reg = default_registry(COUNTRY) if registry is None else registry
    spec = dict(study_spec() if spec_override is None else spec_override)
    sources = tuple(spec.get("sources", SOURCES))
    git_sha = _git_sha()
    spec_hash = reg.freeze_family(str(spec["family_id"]), spec)

    loader = load_frames if load is None else load
    builds = _store_builds(spec) if load is None else {}
    counts: dict[str, Any] = {}
    try:
        frames = loader(spec, counts)
        res = dso.score_study(
            frames,
            spec=spec,
            registry=reg,
            git_sha=git_sha,
            data_builds=builds,
            export_root=target_exp,
            workers=int(workers),
            log=log,
        )
    except Exception as exc:
        qs_spec = [str(q) for q in spec["quarters"]]
        f_scheme = f"expanding_quarterly:{qs_spec[1]}-{qs_spec[-1]}"
        fail_recs = [
            RunRecord(
                hypothesis_id=str(spec["hypothesis_id"]),
                family_id=str(spec["family_id"]),
                variant=f"{name}:{dec}",
                ticket=int(spec["ticket"]),
                git_sha=git_sha,
                data_builds=builds,
                sources=sources,
                fold_scheme=f_scheme,
                components={"ordering": name, "kind": "dual_stage_ordering"}
                if name in dso.ORDERINGS
                else {"member": name, "kind": "win_member"},
                params={"decision": str(dec), "ordering": name, "pool": "QUINELLA"}
                if name in dso.ORDERINGS
                else {"decision": str(dec), "member": name, "pool": "WIN"},
                metrics=(),
                status="failed",
                notes={"error": f"{type(exc).__name__}: {exc}"},
            )
            for dec in spec["decisions"]
            for name in (*dso.WIN_MEMBERS, *dso.ORDERINGS)
        ]
        reg.append_many(fail_recs)
        raise

    target_out.mkdir(parents=True, exist_ok=True)
    stem = f"{dso.FAMILY_ID}-{spec_hash[:16]}"
    report_path = target_out / f"{stem}.md"
    write_report(
        report_path,
        _render_report(res, spec, spec_hash=spec_hash, git_sha=git_sha),
        sources=sources,
    )
    res.comparison.to_parquet(target_out / f"{stem}-comparison.parquet", index=False)
    if not res.blend_weights.empty:
        res.blend_weights.to_parquet(target_out / f"{stem}-blends.parquet", index=False)
    if not res.stage_params.empty:
        res.stage_params.to_parquet(target_out / f"{stem}-stages.parquet", index=False)
    if not res.fits.empty:
        res.fits.to_parquet(target_out / f"{stem}-fits.parquet", index=False)

    return RunOutcome(spec_hash=spec_hash, report_path=report_path, export_dirs=res.export_dirs)


def dual_stage_order_command(
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Private report output directory outside the repository."),
    ] = None,
    workers: Annotated[
        int,
        typer.Option("--workers", help="Parallel fold workers (Linux fork on VM)."),
    ] = max(1, (os.cpu_count() or 2) - 4),
) -> None:
    """Run #1368's dual-stage full-store ordering + intraday bias + pair synergy study."""
    outcome = run_study(out_dir=out_dir, workers=int(workers))
    print(
        json.dumps(
            {
                "family_id": "japan-dual-stage-order-v1",
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            }
        ),
        file=sys.stdout,
        flush=True,
    )
