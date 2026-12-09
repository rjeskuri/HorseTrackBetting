"""Real runner and CLI for #1346 (Unified C6 multi-pool EV router at BET and T-3)."""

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
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1346


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    live_spec_path: Path


def resolve_chosen_win_gate(
    family_id: str,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve #1331's best Win selectivity gate dynamically from its private returns table
    (highest BET lower bound, tie-breaking on return_per_100 and gate name)."""
    upstream_hash = registry.frozen_spec_hash(family_id)
    if upstream_hash is None:
        raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    stem = f"{family_id}-{upstream_hash[:16]}"
    ret_path = root / "race-selectivity" / f"{stem}-returns.parquet"
    if not ret_path.is_file():
        raise FileNotFoundError(f"missing private returns table: {ret_path}")
    table = pd.read_parquet(ret_path)
    sub = table[
        (table["decision"] == "BET") & (table["period"] == "all") & (table["n_bets"] > 0)
    ].copy()
    if sub.empty:
        raise ValueError(f"no BET selectivity rows found in {ret_path}")
    best = sub.sort_values(["lo", "return_per_100", "gate"], ascending=[False, False, True]).iloc[0]
    return str(best["gate"])


def _frame_builds(spec: Mapping[str, Any]) -> dict[str, str]:
    sub_spec = {
        "decisions": list(spec["decisions"]),
        "quarters": list(spec["quarters"]),
        "families": {},
    }
    return wrr.store_builds(sub_spec)


def study_spec(
    *,
    win_family: str = "japan-race-selectivity-v3",
    win_gate: str | None = None,
    place_family: str = "japan-place-money-v2",
    pair_family: str = "japan-wide-quinella-v2",
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    quarters = wrr.scored_quarters()
    return mr.build_spec(
        decisions=decisions,
        quarters=quarters[3:],  # 2021Q4..2026Q3: common quarters across Win, Place, Wide & Quinella
        margins=mr.DEFAULT_MARGINS,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        live_stake_yen=1000.0,
        live_day_cap_yen=None,
    ) | {
        "sources": list(SOURCES),
        "upstream_ref": {
            "win_family": win_family,
            "win_gate": win_gate or "chosen",
            "place_family": place_family,
            "pair_family": pair_family,
        },
    }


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


def _parse_div_map(yp: pd.DataFrame, pool_lower: str) -> dict[tuple[str, str], float]:
    c_col = f"y_div_{pool_lower}_combinations"
    y_col = f"y_div_{pool_lower}_yen"
    r_col = f"y_div_{pool_lower}_refund"
    out: dict[tuple[str, str], float] = {}
    for rid, combos, yens, refs in zip(yp["race_id"], yp[c_col], yp[y_col], yp[r_col], strict=True):
        if combos is None or yens is None:
            continue
        if isinstance(combos, float) or isinstance(yens, float):
            continue
        combos_list = list(combos)
        yens_list = list(yens)
        refs_list = (
            [False] * len(combos_list) if refs is None or isinstance(refs, float) else list(refs)
        )
        for c, y, is_ref in zip(combos_list, yens_list, refs_list, strict=True):
            if bool(is_ref) or y is None or (isinstance(y, float) and np.isnan(y)) or not c:
                continue
            parts = str(c).replace("-", ",").split(",")
            if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
                a, b = sorted((int(parts[0]), int(parts[1])))
                out[(str(rid), f"{a},{b}")] = float(y)
    return out


def _load_decision_candidates(
    spec: Mapping[str, Any],
    decision: str,
    *,
    win_gate: str = "structural_only",
    registry: Registry | None = None,
) -> pd.DataFrame:
    base_models = paths.data_dir() / "features" / "japan" / "models"
    quarters = list(spec["quarters"])
    years = sorted({int(q[:4]) for q in quarters})

    # Load settlement labels (runs + y_price) across scored years
    run_parts, yp_parts = [], []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "venue", "horse_no", "finish_pos", "is_scratched"],
            development_filter(COUNTRY, start, end),
        )
        run_parts.append(runs)
        races = runs["race_id"].astype(str).unique().tolist()
        yp = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [
                *KEYS,
                "y_win_dividend",
                "y_place_dividend",
                "y_div_quinella_combinations",
                "y_div_quinella_yen",
                "y_div_quinella_refund",
                "y_div_quinella_place_combinations",
                "y_div_quinella_place_yen",
                "y_div_quinella_place_refund",
            ],
            ds.field("race_id").isin(races),
        )
        yp_parts.append(yp)

    runs_all = pd.concat(run_parts, ignore_index=True)
    yp_all = pd.concat(yp_parts, ignore_index=True)
    for t in (runs_all, yp_all):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)
    meta = runs_all.merge(
        yp_all[[*KEYS, "y_win_dividend", "y_place_dividend"]],
        on=list(KEYS),
        how="left",
        validate="one_to_one",
    )
    meta["starter"] = ~meta["is_scratched"].fillna(False).to_numpy(dtype=bool)
    meta["finish_num"] = pd.to_numeric(meta["finish_pos"], errors="coerce")
    race_yp = yp_all.drop_duplicates("race_id")
    qn_divs = _parse_div_map(race_yp, "quinella")
    wd_divs = _parse_div_map(race_yp, "quinella_place")
    venue_map = runs_all.groupby("race_id")["venue"].first().to_dict()

    parts: list[pd.DataFrame] = []

    up = spec.get("upstream_ref") or {}
    win_family = str(up.get("win_family", "japan-race-selectivity-v3"))
    place_family = str(up.get("place_family", "japan-place-money-v2"))
    pair_family = str(up.get("pair_family", "japan-wide-quinella-v2"))

    # 1. Win candidates from #1331
    win_sel_dir = base_models / "race_selectivity"
    w_base = _resolve_export_dir(win_sel_dir, decision, family_id=win_family, registry=registry)
    w_dfs = []
    for q in quarters:
        wf = w_base / q / "win-candidates.parquet"
        if not wf.is_file():
            raise FileNotFoundError(f"missing quarter {q} Win candidates: {wf}")
        w_dfs.append(pd.read_parquet(wf))
    if w_dfs:
        w = pd.concat(w_dfs, ignore_index=True)
        gate_col = {
            "structural_only": "eligible_structural",
            "point_positive": "eligible_point_positive",
            "bound_positive": "eligible_bound_positive",
        }.get(win_gate, "eligible_structural")
        w = w[w[gate_col].astype(bool)].copy()
        w = w.merge(
            meta[[*KEYS, "starter", "finish_num", "y_win_dividend"]],
            on=list(KEYS),
            how="left",
        )
        parts.append(
            pd.DataFrame(
                {
                    "race_id": w["race_id"].astype(str),
                    "race_date": pd.to_datetime(w["race_date"]),
                    "quarter": w["quarter"].astype(str),
                    "meeting_id": pd.to_datetime(w["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + w["race_id"].astype(str).map(venue_map).astype(str),
                    "pool": "WIN",
                    "horse_id_i": w["horse_id"].astype(str),
                    "horse_id_j": "",
                    "ev": w["ev"].to_numpy(dtype=float),
                    "sd_ticket": w["sd_ticket"].to_numpy(dtype=float),
                    "hit": (w["finish_num"] == 1).to_numpy(dtype=bool),
                    "dividend": pd.to_numeric(w["y_win_dividend"], errors="coerce"),
                    "starter": w["starter"].fillna(True).to_numpy(dtype=bool),
                }
            )
        )

    # 2. Place candidates from #1343
    pl_dir = base_models / "place_money"
    p_base = _resolve_export_dir(pl_dir, decision, family_id=place_family, registry=registry)
    p_dfs = []
    for q in quarters:
        pf = p_base / q / "place-ev.parquet"
        if not pf.is_file():
            raise FileNotFoundError(f"missing quarter {q} Place candidates: {pf}")
        p_dfs.append(pd.read_parquet(pf))
    if p_dfs:
        p = pd.concat(p_dfs, ignore_index=True)
        p = p.merge(
            meta[[*KEYS, "starter", "finish_num", "y_place_dividend"]],
            on=list(KEYS),
            how="left",
        )
        parts.append(
            pd.DataFrame(
                {
                    "race_id": p["race_id"].astype(str),
                    "race_date": pd.to_datetime(p["race_date"]),
                    "quarter": p["quarter"].astype(str),
                    "meeting_id": pd.to_datetime(p["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + p["race_id"].astype(str).map(venue_map).astype(str),
                    "pool": "PLACE",
                    "horse_id_i": p["horse_id"].astype(str),
                    "horse_id_j": "",
                    "ev": p["ev"].to_numpy(dtype=float),
                    "sd_ticket": p["sd_ticket"].to_numpy(dtype=float),
                    "hit": (
                        (p["finish_num"] >= 1)
                        & (p["finish_num"] <= p["k_places"].to_numpy(dtype=int))
                    ).to_numpy(dtype=bool),
                    "dividend": pd.to_numeric(p["y_place_dividend"], errors="coerce"),
                    "starter": p["starter"].fillna(True).to_numpy(dtype=bool),
                }
            )
        )

    # 3. Wide & Quinella candidates from #1344
    wq_dir = base_models / "wide_quinella"
    q_base = _resolve_export_dir(wq_dir, decision, family_id=pair_family, registry=registry)
    scr_map = meta.set_index(["race_id", "horse_id"])["starter"]
    fin_map = meta.set_index(["race_id", "horse_id"])["finish_num"]
    for pool_file, pool_label, div_lookup, top_k in (
        ("quinella-pairs.parquet", "QUINELLA", qn_divs, 2),
        ("quinella_place-pairs.parquet", "WIDE", wd_divs, 3),
    ):
        dfs = []
        for q in quarters:
            qf = q_base / q / pool_file
            if not qf.is_file():
                raise FileNotFoundError(f"missing quarter {q} {pool_label} candidates: {qf}")
            dfs.append(pd.read_parquet(qf))
        if not dfs:
            continue
        dfp = pd.concat(dfs, ignore_index=True)
        idx_i = pd.MultiIndex.from_arrays(
            [dfp["race_id"].astype(str), dfp["horse_id_i"].astype(str)]
        )
        idx_j = pd.MultiIndex.from_arrays(
            [dfp["race_id"].astype(str), dfp["horse_id_j"].astype(str)]
        )
        fi = fin_map.reindex(idx_i).to_numpy(dtype=float)
        fj = fin_map.reindex(idx_j).to_numpy(dtype=float)
        si = scr_map.reindex(idx_i).fillna(True).to_numpy(dtype=bool)
        sj = scr_map.reindex(idx_j).fillna(True).to_numpy(dtype=bool)
        a_no = np.minimum(dfp["horse_no_i"].to_numpy(int), dfp["horse_no_j"].to_numpy(int))
        b_no = np.maximum(dfp["horse_no_i"].to_numpy(int), dfp["horse_no_j"].to_numpy(int))
        divs = [
            div_lookup.get((str(r), f"{a},{b}"), np.nan)
            for r, a, b in zip(dfp["race_id"], a_no, b_no, strict=True)
        ]
        if top_k == 2:
            hit_pair = ((fi == 1) & (fj >= 1) & (fj <= 2)) | ((fj == 1) & (fi >= 1) & (fi <= 2))
        else:
            hit_pair = (fi >= 1) & (fi <= 3) & (fj >= 1) & (fj <= 3) & ~((fi == 3) & (fj == 3))
        parts.append(
            pd.DataFrame(
                {
                    "race_id": dfp["race_id"].astype(str),
                    "race_date": pd.to_datetime(dfp["race_date"]),
                    "quarter": dfp["quarter"].astype(str),
                    "meeting_id": pd.to_datetime(dfp["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + dfp["race_id"].astype(str).map(venue_map).astype(str),
                    "pool": pool_label,
                    "horse_id_i": dfp["horse_id_i"].astype(str),
                    "horse_id_j": dfp["horse_id_j"].astype(str),
                    "ev": dfp["ev"].to_numpy(dtype=float),
                    "sd_ticket": dfp["sd_ticket"].to_numpy(dtype=float),
                    "hit": hit_pair,
                    "dividend": divs,
                    "starter": si & sj,
                }
            )
        )

    if not parts:
        raise FileNotFoundError(f"no upstream candidate exports found for {decision}")
    return pd.concat(parts, ignore_index=True)


def render_report(
    result: mr.RouterStudyResult, spec: Mapping[str, Any], about: Mapping[str, str]
) -> str:
    lines = [
        f"# Unified C6 multi-pool EV router (Japan, #{mr.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates Win, Place, Wide "
        "and Quinella in one calibrated EV & SD_ticket currency at BET (primary) and T-3, with no "
        "negative-EV cover legs and flat stakes only (D19). Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        f"Recommended live spec exported to: `{result.live_spec_file}`.",
        "",
        "## Overall multi-pool router returns (all scored quarters, flat ¥100)",
        "",
        markdown_table(result.returns),
        "",
        "## Quarterly breakdown",
        "",
        markdown_table(result.quarterly),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str, git_sha: str, builds: dict[str, str], spec: Mapping[str, Any]
) -> list[RunRecord]:
    quarters = list(spec["quarters"])
    fold_scheme = (
        f"expanding_quarterly:{quarters[0]}-{quarters[-1]}" if quarters else "expanding_quarterly"
    )
    return [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=str(spec["family_id"]),
            variant=f"{alloc}:m{float(margin):.2f}:{d}",
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=fold_scheme,
            components={"model": "multipool_router", "allocator": alloc},
            params={"decision": d, "allocator": alloc, "margin": float(margin)},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for d in spec["decisions"]
        for alloc in mr.ALLOCATORS
        for margin in spec["margins"]
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    win_family: str = "japan-race-selectivity-v3",
    win_gate: str | None = None,
    place_family: str = "japan-place-money-v2",
    pair_family: str = "japan-wide-quinella-v2",
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    if spec is None:
        spec = study_spec(
            win_family=win_family,
            win_gate=win_gate,
            place_family=place_family,
            pair_family=pair_family,
        )
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(mr.FAMILY_ID, spec)
    builds: dict[str, str] = {}
    try:
        if load is None:
            resolved_gate = (
                win_gate
                if win_gate is not None
                else resolve_chosen_win_gate(
                    str(spec["upstream_ref"]["win_family"]), registry=registry
                )
            )
            builds = _frame_builds(spec)
            candidates = {
                d: _load_decision_candidates(spec, d, win_gate=resolved_gate, registry=registry)
                for d in spec["decisions"]
            }
        else:
            candidates = load(spec)
        result = mr.score_study(
            candidates,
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
        "family": f"`{mr.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": mr.HYPOTHESIS_ID,
        "recommended": f"`{result.live_spec['recommended']}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "multipool-router"
    stem = f"{mr.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.quarterly.to_parquet(folder / f"{stem}-quarterly.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report, live_spec_path=result.live_spec_file)


def multipool_router_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    win_family: Annotated[
        str, typer.Option("--win-family", help="#1331 Win selectivity family id.")
    ] = "japan-race-selectivity-v3",
    win_gate: Annotated[
        str | None,
        typer.Option(
            "--win-gate",
            help="Optional #1331 Win selectivity gate; defaults to best BET gate at runtime.",
        ),
    ] = None,
    place_family: Annotated[
        str, typer.Option("--place-family", help="#1343 Place money family id.")
    ] = "japan-place-money-v2",
    pair_family: Annotated[
        str, typer.Option("--pair-family", help="#1344 Wide & Quinella family id.")
    ] = "japan-wide-quinella-v2",
) -> None:
    """Run #1346: Unified C6 multi-pool EV router across Win, Place, Wide and Quinella."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        win_family=win_family,
        win_gate=win_gate,
        place_family=place_family,
        pair_family=pair_family,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": mr.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "live_spec_path": str(outcome.live_spec_path),
            },
            indent=2,
        )
    )
