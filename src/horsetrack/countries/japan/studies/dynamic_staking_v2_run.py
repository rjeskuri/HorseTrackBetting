"""Real runner, live Saturday playbook v2 refresh, variable-stake paper replay, and CLI for #1371.

Consumes `#1370` (`japan-regime-meta-calibrator-v1`) causal per-quarter exported OOF candidates
(`ev_meta_post`, `se_meta_est`, `odds_eff_d`, `odds_band`, `v_hat_pool`, `payout_rate_race`,
`conf_dml`, `sd_ticket`, fine-regime columns) across the locked 4-pool universe (`WIN`, `PLACE`,
`BRACKET_QUINELLA`, `QUINELLA`; `WIDE`, `TRIO`, `FORECAST` strictly excluded) together with `0a`
(`dual_stage_order` if present, falling back to `#1307` `gbm_blend_pl`) decision-time runner
ordering strengths and real 4-pool JRA-VAN pool sizes & dividends on development days only
(`development_filter`, zero holdout days opened, D14).

Scores the frozen 12-variant dynamic staking v2 family (`¥100` to `¥10,000` / `¥20,000` caps,
`2x WIN` dutching, `1x` vs `2x BRACKET_QUINELLA` wheeling, unified `R_lcb > 1.0` gating) with D7
meeting bootstrap, 3-venue Saturday race-day outlay/drawdown diagnostics, Hansen's SPA, and
Romano-Wolf StepM (`FWER = 0.05`), refreshes `features/japan/models/live/2026-12-12-playbook/`,
and writes a settled development-day paper replay outside the repository.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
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
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import subregime_dutching_run as sdr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
BOOTSTRAP_SEED = 1371
LIVE_BUNDLE_NAME = "2026-12-12-playbook"


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    live_spec_path: Path
    live_bundle_dir: Path | None
    paper_replay_path: Path


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    meta_cal_family: str = "japan-regime-meta-calibrator-v1",
    dual_stage_family: str = "japan-dual-stage-order-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
) -> dict[str, Any]:
    """Build the frozen #1371 12-variant spec (CI-safe: never reads `$HORSETRACK_DATA_DIR`)."""
    # #1370 burns in 2021Q4 and exports scored quarters 2022Q1..2026Q3 (`scored_quarters()[4:]`).
    qs = tuple(wrr.scored_quarters()[4:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return ds2.build_spec(
        quarters=qs,
        pools=ds2.LOCKED_POOLS,
        min_stake_yen=ds2.MIN_STAKE_YEN,
        stake_step_yen=ds2.STAKE_STEP_YEN,
        max_stake_caps_yen=ds2.MAX_STAKE_CAPS_YEN,
        max_tickets=ds2.DEFAULT_MAX_TICKETS,
        max_win_dutch=ds2.DEFAULT_MAX_WIN_DUTCH,
        moderate_risk_scale_yen=ds2.MODERATE_RISK_SCALE_YEN,
        aggressive_risk_scale_yen=ds2.AGGRESSIVE_RISK_SCALE_YEN,
        bootstrap=boot,
        upstream_ref={
            "meta_cal_family": meta_cal_family,
            "dual_stage_family": dual_stage_family,
            "pl_family_id": pl_family_id,
            "pl_ordering": pl_ordering or "chosen",
        },
    ) | {"sources": list(SOURCES)}


def _frame_builds(
    spec: Mapping[str, Any],
    *,
    registry: Registry | None = None,
) -> dict[str, str]:
    sub_spec = {
        "decisions": ["BET", "T-3"],
        "quarters": [str(q) for q in spec["quarters"]],
        "families": {},
    }
    builds = wrr.store_builds(sub_spec)
    years = sorted({int(str(q)[:4]) for q in spec["quarters"]})
    if years:
        y_span = f"{years[0]}-{years[-1]}"
        card_files = [frame_dir() / "runners" / "card" / f"{y:04d}.parquet" for y in years]
        builds["frame_card"] = f"card/{y_span}@{eer._files_digest(card_files)}"
    up = spec.get("upstream_ref") or {}
    if registry is not None:
        for key in ("meta_cal_family", "dual_stage_family", "pl_family_id"):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                if h:
                    builds[f"upstream:{fam}"] = f"{fam}@{h[:16]}"
    return dict(sorted(builds.items()))


def _resolve_meta_cal_dir(
    base_models: Path,
    decision: str,
    *,
    meta_cal_family: str,
    registry: Registry | None,
) -> Path:
    direct = base_models / "regime_meta_calibrator" / decision
    if direct.is_dir() and any(direct.glob("*.parquet")):
        return direct
    return mrr._resolve_export_dir(
        base_models / "regime_meta_calibrator",
        decision,
        family_id=meta_cal_family,
        registry=registry,
    )


def _load_dual_stage_ordering_runners(
    base_models: Path,
    decision: str,
    quarters: Sequence[str],
    *,
    dual_stage_family: str,
    registry: Registry | None,
) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """Load `0a` (`dual_stage_order`) runner utilities & stage gammas if exported."""
    ds_dec = base_models / "dual_stage_order" / decision
    if not ds_dec.is_dir():
        return None, None
    try:
        ds_base = mrr._resolve_export_dir(
            base_models / "dual_stage_order",
            decision,
            family_id=dual_stage_family,
            registry=registry,
        )
    except FileNotFoundError:
        candidates = sorted(p for p in ds_dec.iterdir() if p.is_dir())
        if not candidates:
            return None, None
        ds_base = candidates[-1]

    parts: list[pd.DataFrame] = []
    latest_stages: dict[str, Any] | None = None
    for q in quarters:
        q_dir = ds_base / str(q)
        pred_file = q_dir / "blend_3fam-predictions.parquet"
        if not pred_file.is_file():
            continue
        df_q = pd.read_parquet(pred_file, columns=["race_id", "horse_id", "u"])
        df_q["race_id"] = df_q["race_id"].astype(str)
        df_q["horse_id"] = df_q["horse_id"].astype(str)
        g2, g3 = 1.0, 1.0
        for st_name in (
            "order_dual_stage_synergy-stages.json",
            "order_blend_3fam_discounted-stages.json",
            "order_dual_stage_plain-stages.json",
        ):
            st_file = q_dir / st_name
            if st_file.is_file():
                st_obj = json.loads(st_file.read_text(encoding="utf-8"))
                gam = st_obj.get("gammas") or [1.0, 1.0]
                if len(gam) >= 2:
                    g2, g3 = float(gam[0]), float(gam[1])
                latest_stages = st_obj | {"source_quarter": str(q), "source_dir": str(ds_base)}
                break
        df_q["gamma_2"] = g2
        df_q["gamma_3"] = g3
        parts.append(df_q)

    if len(parts) < len(quarters):
        return None, latest_stages
    return pd.concat(parts, ignore_index=True).drop_duplicates(
        list(KEYS), keep="last"
    ), latest_stages


def _load_candidates_and_orderings(
    spec: Mapping[str, Any],
    *,
    pl_ordering: str,
    registry: Registry | None,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]]:
    """Load `#1370` causal exported candidates, `0a` (`dual_stage_order` -> `#1307` fallback)
    runner ordering cards, and real 4-pool JRA-VAN settlement labels on development days only."""
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    up = spec.get("upstream_ref") or {}
    meta_cal_family = str(up.get("meta_cal_family", "japan-regime-meta-calibrator-v1"))
    dual_stage_family = str(up.get("dual_stage_family", "japan-dual-stage-order-v1"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))
    base_models = paths.data_dir() / "features" / "japan" / "models"
    years = sorted({int(q[:4]) for q in quarters})

    run_parts: list[pd.DataFrame] = []
    yp_parts: list[pd.DataFrame] = []
    tier_map: dict[str, str] = {}
    surf_map: dict[str, str] = {}

    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_path).names)
        opt_cols = [
            c
            for c in ("jurisdiction", "bracket", "race_class", "race_class_raw", "surface")
            if c in r_names
        ]
        runs = wrr._read(
            runs_path,
            [*KEYS, "venue", "horse_no", "finish_pos", "is_scratched", *opt_cols],
            development_filter(COUNTRY, start, end),
        )
        if "jurisdiction" in runs.columns:
            runs = runs[runs["jurisdiction"].astype(str) == "jra"].reset_index(drop=True)
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        races = runs["race_id"].unique().tolist()
        run_parts.append(runs)

        card_path = frame_dir() / "runners" / "card" / f"{year:04d}.parquet"
        card_by_rid: dict[str, Any] = {}
        if card_path.is_file():
            c_names = set(pq.read_schema(card_path).names)
            c_cols = [
                "race_id",
                *(c for c in ("race_class", "race_class_raw", "surface") if c in c_names),
            ]
            if len(c_cols) > 1:
                c_df = (
                    pq.read_table(card_path, columns=c_cols, filters=[("race_id", "in", races)])
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                c_df["race_id"] = c_df["race_id"].astype(str)
                card_by_rid = c_df.set_index("race_id").to_dict(orient="index")

        r_dedup = runs.drop_duplicates("race_id")
        for row in r_dedup.itertuples(index=False):
            rid = str(row.race_id)
            cd = card_by_rid.get(rid, {})
            rc_v = getattr(row, "race_class", None) or cd.get("race_class")
            rcr_v = getattr(row, "race_class_raw", None) or cd.get("race_class_raw")
            sf_v = getattr(row, "surface", None) or cd.get("surface")
            rc_s = "" if rc_v is None or pd.isna(rc_v) else str(rc_v)
            rcr_s = "" if rcr_v is None or pd.isna(rcr_v) else str(rcr_v)
            sf_s = "dirt" if sf_v is None or pd.isna(sf_v) else str(sf_v).strip().lower()
            tier_map[rid] = _classify_tier(rc_s or rcr_s)
            surf_map[rid] = sf_s

        yp_path = frame_dir() / "runners" / "y_price" / f"{year}.parquet"
        yp_schema = set(ds.dataset(yp_path).schema.names)
        yp_cols = [
            *KEYS,
            "y_win_dividend",
            "y_place_dividend",
            *(
                c
                for c in (
                    "y_win_refund",
                    "y_place_refund",
                    "y_pool_yen_win",
                    "y_pool_yen_place",
                    "y_pool_yen_bracket_quinella",
                    "y_pool_yen_quinella",
                )
                if c in yp_schema
            ),
            "y_div_quinella_combinations",
            "y_div_quinella_yen",
            "y_div_quinella_refund",
            "y_div_bracket_quinella_combinations",
            "y_div_bracket_quinella_yen",
            "y_div_bracket_quinella_refund",
        ]
        yp = wrr._read(yp_path, yp_cols, ds.field("race_id").isin(races))
        if "y_win_refund" not in yp.columns:
            yp["y_win_refund"] = False
        if "y_place_refund" not in yp.columns:
            yp["y_place_refund"] = False
        yp_parts.append(yp)

    runs_all = pd.concat(run_parts, ignore_index=True)
    yp_all = pd.concat(yp_parts, ignore_index=True)
    for t in (runs_all, yp_all):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)

    meta = runs_all.merge(
        yp_all[[*KEYS, "y_win_dividend", "y_place_dividend", "y_win_refund", "y_place_refund"]],
        on=list(KEYS),
        how="left",
        validate="one_to_one",
    )
    meta["starter"] = ~meta["is_scratched"].fillna(False).to_numpy(dtype=bool)
    meta["win_refunded"] = meta["y_win_refund"].fillna(False).to_numpy(dtype=bool)
    meta["place_refunded"] = meta["y_place_refund"].fillna(False).to_numpy(dtype=bool)
    meta["finish_num"] = pd.to_numeric(meta["finish_pos"], errors="coerce")
    meta["hno_i"] = pd.to_numeric(meta["horse_no"], errors="coerce").fillna(0).astype(int)
    meta["brk_i"] = (
        pd.to_numeric(meta["bracket"], errors="coerce").fillna(0).astype(int)
        if "bracket" in meta.columns
        else 0
    )

    dev_races = set(runs_all["race_id"].unique())
    card_runners = (
        meta[["race_id", "horse_id", "hno_i", "brk_i"]]
        .drop_duplicates(list(KEYS))
        .rename(columns={"hno_i": "horse_no", "brk_i": "bracket"})
    )

    win_div_map = meta.set_index(list(KEYS))["y_win_dividend"].to_dict()
    win_ref_map = meta.set_index(list(KEYS))["win_refunded"].to_dict()
    pl_div_map = meta.set_index(list(KEYS))["y_place_dividend"].to_dict()
    pl_ref_map = meta.set_index(list(KEYS))["place_refunded"].to_dict()
    fin_map = meta.set_index(list(KEYS))["finish_num"].to_dict()
    scr_map = meta.set_index(list(KEYS))["starter"].to_dict()

    race_yp = yp_all.drop_duplicates("race_id")
    qn_divs, qn_refs = mrr._parse_div_map(race_yp, "quinella")
    waku_pool_map, waku_div_map, waku_ref_set, waku_settled = eer._parse_exotic_yprice(
        race_yp, ee.BRACKET_QUINELLA
    )

    pool_yen_maps: dict[str, dict[str, float]] = {p: {} for p in ds2.LOCKED_POOLS}
    for pool, col in sdr.POOL_YEN_COLS.items():
        if col in race_yp.columns:
            vals = pd.to_numeric(race_yp[col], errors="coerce")
            for rid, val in zip(race_yp["race_id"], vals, strict=True):
                if pd.notna(val) and float(val) > 0.0:
                    pool_yen_maps[pool][str(rid)] = float(val)
    for rid, w_val in waku_pool_map.items():
        if np.isfinite(w_val) and float(w_val) > 0.0:
            pool_yen_maps["BRACKET_QUINELLA"].setdefault(str(rid), float(w_val))

    brk_counts: dict[str, np.ndarray] = {}
    act_runs = meta[meta["starter"] & (meta["brk_i"] >= 1) & (meta["brk_i"] <= 8)]
    for rid, b_i in zip(act_runs["race_id"], act_runs["brk_i"], strict=True):
        arr = brk_counts.get(str(rid))
        if arr is None:
            arr = np.zeros(9, dtype=int)
            brk_counts[str(rid)] = arr
        arr[int(b_i)] += 1

    cands_out: dict[str, pd.DataFrame] = {}
    ords_out: dict[str, pd.DataFrame] = {}
    ordering_manifests: dict[str, Any] = {}

    for decision in DECISIONS:
        say(f"[#1371] loading #1370 meta-calibrated candidates & ordering cards at {decision}")
        ds_runners, ds_stages = _load_dual_stage_ordering_runners(
            base_models,
            decision,
            quarters,
            dual_stage_family=dual_stage_family,
            registry=registry,
        )
        if ds_runners is not None:
            pl_runners = ds_runners
            ordering_manifests[decision] = {
                "source": "dual_stage_order",
                "family_id": dual_stage_family,
                "stages": ds_stages,
            }
        else:
            pl_runners = eer._load_ordering_runners(
                decision,
                model_root=base_models / "gbm_softmax",
                family_id=pl_family_id,
                ordering=pl_ordering,
                quarters=quarters,
                registry=registry,
            )
            ordering_manifests[decision] = {
                "source": "gbm_blend_pl",
                "family_id": pl_family_id,
                "ordering": pl_ordering,
            }

        pl_runners = pl_runners[pl_runners["race_id"].isin(dev_races)].merge(
            card_runners, on=list(KEYS), how="inner", validate="one_to_one"
        )
        fin_u = pl_runners[np.isfinite(pd.to_numeric(pl_runners["u"], errors="coerce"))]
        n_by_race = fin_u.groupby("race_id", sort=False).size().to_dict()
        k_places_by_race = {
            str(r): (3 if int(cnt) >= 8 else (2 if int(cnt) >= 5 else 0))
            for r, cnt in n_by_race.items()
        }
        pl_runners["k_places"] = [k_places_by_race.get(str(r), 3) for r in pl_runners["race_id"]]
        ords_out[decision] = pl_runners

        mc_dir = _resolve_meta_cal_dir(
            base_models, decision, meta_cal_family=meta_cal_family, registry=registry
        )
        q_frames: list[pd.DataFrame] = []
        for q in quarters:
            fp = mc_dir / f"{q}.parquet"
            if not fp.is_file():
                raise FileNotFoundError(
                    f"missing #1370 meta-calibrator export {fp}; run "
                    "`horsetrack japan regime-meta-calibrator` first"
                )
            q_frames.append(pd.read_parquet(fp))
        c_df = pd.concat(q_frames, ignore_index=True)
        c_df["race_id"] = c_df["race_id"].astype(str)
        c_df["pool"] = c_df["pool"].astype(str)
        c_df["ticket_key"] = c_df["ticket_key"].astype(str)
        c_df = c_df[c_df["race_id"].isin(dev_races)].reset_index(drop=True)

        n_c = len(c_df)
        hit_arr = np.zeros(n_c, dtype=bool)
        div_arr = np.full(n_c, np.nan, dtype=float)
        st_arr = np.ones(n_c, dtype=bool)
        ref_arr = np.zeros(n_c, dtype=bool)
        pyen_arr = np.full(n_c, np.nan, dtype=float)
        jump_arr = np.zeros(n_c, dtype=bool)
        ct_arr: list[str] = []
        kpl_arr = np.array(
            [max(1, k_places_by_race.get(str(r), 3)) for r in c_df["race_id"]],
            dtype=int,
        )

        for i, (rid, pool, tk, h_str) in enumerate(
            zip(
                c_df["race_id"],
                c_df["pool"],
                c_df["ticket_key"],
                c_df["horse_ids"].astype(str),
                strict=True,
            )
        ):
            pyen_arr[i] = float(pool_yen_maps.get(pool, {}).get(rid, np.nan))
            jump_arr[i] = surf_map.get(rid, "dirt") == "jump"
            ct_arr.append(tier_map.get(rid, "allowance_conditions"))
            if pool == "WIN":
                st = bool(scr_map.get((rid, tk), False))
                fn = fin_map.get((rid, tk), np.nan)
                dv = win_div_map.get((rid, tk), np.nan)
                fv = float(dv) if dv is not None and not pd.isna(dv) else np.nan
                st_arr[i] = st
                ref_arr[i] = bool(win_ref_map.get((rid, tk), False))
                hit_arr[i] = st and (fn == 1)
                div_arr[i] = fv
            elif pool == "PLACE":
                st = bool(scr_map.get((rid, tk), False))
                dv = pl_div_map.get((rid, tk), np.nan)
                fv = float(dv) if dv is not None and not pd.isna(dv) else np.nan
                st_arr[i] = st
                ref_arr[i] = bool(pl_ref_map.get((rid, tk), False))
                hit_arr[i] = st and np.isfinite(fv) and (fv >= 100.0)
                div_arr[i] = fv
            elif pool == "QUINELLA":
                hs = h_str.split("|")
                if len(hs) == 2:
                    st1 = bool(scr_map.get((rid, hs[0]), False))
                    st2 = bool(scr_map.get((rid, hs[1]), False))
                    f1 = fin_map.get((rid, hs[0]), np.nan)
                    f2 = fin_map.get((rid, hs[1]), np.nan)
                    st_arr[i] = st1 and st2
                    hit_arr[i] = bool(
                        ((f1 == 1) and (f2 is not None) and (1 <= f2 <= 2))
                        or ((f2 == 1) and (f1 is not None) and (1 <= f1 <= 2))
                    )
                ref_arr[i] = (rid, tk) in qn_refs
                div_arr[i] = float(qn_divs.get((rid, tk), np.nan))
            elif pool == "BRACKET_QUINELLA":
                dv_w = float(waku_div_map.get((rid, tk), np.nan))
                div_arr[i] = dv_w
                hit_arr[i] = np.isfinite(dv_w) and (dv_w > 0.0)
                ref_arr[i] = ((rid, tk) in waku_ref_set) or (rid not in waku_settled)
                cnts = brk_counts.get(rid)
                if cnts is None:
                    st_arr[i] = False
                else:
                    ps = tk.split(",")
                    b1, b2 = int(ps[0]), int(ps[1])
                    st_arr[i] = (
                        (cnts[b1] >= 2) if b1 == b2 else ((cnts[b1] >= 1) and (cnts[b2] >= 1))
                    )

        if "class_tier" not in c_df.columns:
            c_df["class_tier"] = ct_arr
        c_df["pool_yen"] = pyen_arr
        c_df["k_places"] = kpl_arr
        c_df["hit"] = hit_arr
        c_df["dividend"] = div_arr
        c_df["starter"] = st_arr
        c_df["refunded"] = ref_arr
        if "is_jump" in c_df.columns:
            c_df["is_jump"] = c_df["is_jump"].fillna(False).to_numpy(dtype=bool) | jump_arr
        else:
            c_df["is_jump"] = jump_arr
        if "floor_bound" in c_df.columns:
            c_df["floor_bound"] = c_df["floor_bound"].fillna(False).astype(bool)
        else:
            c_df["floor_bound"] = False
        lft.validate_locked_pools(c_df)
        mr.verify_causal_inputs(c_df)
        cands_out[decision] = c_df

    return cands_out, ords_out, ordering_manifests


def _fit_full_dev_vhat_table(
    candidates_by_decision: Mapping[str, pd.DataFrame],
) -> dict[str, dict[str, float]]:
    """Compute 4-pool `V_hat(pool, class_tier)` p25 depth table strictly from development rows."""
    depth_out: dict[str, dict[str, float]] = {p: {} for p in ds2.LOCKED_POOLS}
    for dec, pools in (("T-3", ds2.T3_PASS_POOLS), ("BET", ds2.BET_PASS_POOLS)):
        c_df = candidates_by_decision.get(dec)
        if c_df is None or c_df.empty:
            continue
        for pool in pools:
            p_all = c_df[c_df["pool"].astype(str) == pool]
            if p_all.empty:
                continue
            r_dedup = p_all.drop_duplicates("race_id")
            v_col = "pool_yen" if "pool_yen" in r_dedup.columns else "v_hat_pool"
            ct_col = (
                r_dedup["class_tier"].astype(str)
                if "class_tier" in r_dedup.columns
                else pd.Series("allowance_conditions", index=r_dedup.index)
            )
            work = r_dedup.copy()
            work["_ct"] = ct_col
            for tier, t_grp in work.groupby("_ct", sort=True):
                vals = pd.to_numeric(t_grp[v_col], errors="coerce").to_numpy(dtype=float)
                vals = vals[np.isfinite(vals) & (vals > 0.0)]
                if len(vals) == 0 and "v_hat_pool" in t_grp.columns:
                    vals = pd.to_numeric(t_grp["v_hat_pool"], errors="coerce").to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals) & (vals > 0.0)]
                if len(vals) > 0:
                    depth_out[pool][str(tier)] = round(float(np.quantile(vals, 0.25)), 1)
    for pool in ds2.LOCKED_POOLS:
        if not depth_out[pool]:
            depth_out[pool]["default"] = float(sdr.DEFAULT_POOL_DEPTH_FALLBACK[pool])
    return depth_out


def _fit_full_dev_meta_weights(
    df: pd.DataFrame,
    *,
    architecture: str = rmc.ARCH_CONT_2D_FULL_0AB,
) -> dict[str, Any]:
    """Fit full-development (`< 2026Q4`, zero holdout days) 2D smooth monotone regime
    meta-calibrator weights per pool for live Saturday scoring (`#1372`)."""
    out: dict[str, Any] = {}
    if df.empty:
        return out
    work = rmc._prepare_causal_columns(df)
    has_outcomes = ("hit" in work.columns) and ("dividend" in work.columns)
    q_ok = work["quarter"].astype(str).to_numpy() < "2026Q4"
    st_ok = (
        work["starter"].fillna(False).to_numpy(dtype=bool)
        if "starter" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    rf_ok = (
        ~work["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    not_j = (
        ~work["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    not_f = (
        ~work["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    dml_pos = work["conf_dml"].to_numpy(dtype=float) > 0.0
    base_elig = q_ok & st_ok & rf_ok & not_j & not_f & np.isfinite(work["ev_raw"].to_numpy(float))

    cont_cols = (
        "flow_align",
        "agree_score",
        "payout_rate_boost",
        "intraday_draw_ae",
        "intraday_front_ae",
        "kappa_pair_oof",
    )

    for pool in ds2.LOCKED_POOLS:
        m_pool = base_elig & (work["pool"].astype(str).to_numpy() == pool)
        m_dml = m_pool & dml_pos
        sub = work.loc[m_dml] if int(m_dml.sum()) >= rmc.MIN_TRAIN_ROWS else work.loc[m_pool]
        if not has_outcomes or len(sub) < rmc.MIN_TRAIN_ROWS:
            out[pool] = {
                "architecture": architecture,
                "n_train": int(len(sub)),
                "fitted": False,
                "base_rate": float(lft.POOL_RATES[pool]),
            }
            continue
        y = rmc._realized_gross_return_1(sub)
        odds_p = np.maximum(sub["odds_eff_d"].to_numpy(dtype=float), 1.1)
        w = 1.0 / np.maximum(odds_p - 1.0, 0.5)
        mu_pool = float(np.clip(np.sum(w * y) / max(float(np.sum(w)), 1e-12), 0.50, 0.95))
        cont_stats = rmc._fit_cont_stats(sub, cont_cols, pool=pool)
        x_tr, lam, is_band_int, mono_idx = rmc._build_2d_design(
            sub, architecture=architecture, pool=pool, cont_stats=cont_stats
        )
        theta0 = np.where(is_band_int, mu_pool, 0.0)
        wx = x_tr * w[:, None]
        xtwx = x_tr.T @ wx
        h_mat = xtwx + np.diag(lam)
        g_vec = x_tr.T @ (w * y) + lam * theta0
        theta = rmc._solve_monotone_ridge(h_mat, g_vec, mono_idx)
        resid = y - (x_tr @ theta)
        p_dim = h_mat.shape[0]
        try:
            h_inv = np.linalg.solve(h_mat, np.eye(p_dim, dtype=float))
        except np.linalg.LinAlgError:
            h_inv = np.linalg.pinv(h_mat)
        df_eff = float(np.trace(h_inv @ xtwx))
        sigma_resid_sq = float(
            np.clip(np.sum(w * np.square(resid)) / max(float(len(y)) - df_eff, 1.0), 0.25, 25.0)
        )
        out[pool] = {
            "architecture": architecture,
            "n_train": int(len(sub)),
            "fitted": True,
            "mu_pool": round(mu_pool, 6),
            "sigma_resid_sq": round(sigma_resid_sq, 6),
            "hinge_knots": list(rmc.HINGE_KNOTS),
            "softplus_tau": float(rmc.SOFTPLUS_TAU),
            "odds_bands": list(rmc.ODDS_BANDS),
            "cont_cols": list(cont_stats.cont_cols),
            "cont_means": [round(float(v), 6) for v in cont_stats.means],
            "cont_stds": [round(float(v), 6) for v in cont_stats.stds],
            "cont_active": [bool(v) for v in cont_stats.active],
            "theta": [round(float(v), 6) for v in theta],
            "h_inv": [[round(float(x), 8) for x in row] for row in h_inv],
            "h_inv_diag": [round(float(v), 8) for v in np.diag(h_inv)],
        }
    return out


def _write_live_bundle(
    *,
    live_root: Path,
    live_spec: Mapping[str, Any],
    candidates_by_decision: Mapping[str, pd.DataFrame],
    ordering_by_decision: Mapping[str, pd.DataFrame],
    ordering_manifests: Mapping[str, Any] | None,
    git_sha: str,
) -> Path:
    """Refresh `<live_root>/2026-12-12-playbook/` outside the repo with v2 staking parameters
    (both `¥10,000` and `¥20,000` caps), 4-pool `V_hat` table, 2D regime meta-calibrator weights,
    and dual-stage ordering manifests (`holdout_days_opened = 0`)."""
    safe_live_root = paths.outside_repo(Path(live_root), what="live_root")
    bundle_dir = safe_live_root / LIVE_BUNDLE_NAME
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prior_bundle = safe_live_root / "2026-11-30"

    write_report(
        bundle_dir / "live-spec.json",
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )

    depth_tbl = _fit_full_dev_vhat_table(candidates_by_decision)
    write_report(
        bundle_dir / "pool_depths_vhat.json",
        json.dumps(depth_tbl, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )

    meta_cal_summary: dict[str, Any] = {}
    ord_summary: dict[str, Any] = {}
    for dec in DECISIONS:
        dec_dir = bundle_dir / dec
        dec_dir.mkdir(parents=True, exist_ok=True)
        prev_dec = prior_bundle / dec
        if prev_dec.is_dir():
            for item in sorted(prev_dec.iterdir()):
                if item.is_file():
                    dst_file = dec_dir / item.name
                    if not dst_file.exists():
                        shutil.copy2(item, dst_file)

        weights_dec = _fit_full_dev_meta_weights(candidates_by_decision[dec])
        write_report(
            dec_dir / "regime_meta_calibrator.json",
            json.dumps(weights_dec, indent=2, sort_keys=True) + "\n",
            sources=SOURCES,
        )
        meta_cal_summary[dec] = {
            p: {
                "fitted": bool(weights_dec.get(p, {}).get("fitted", False)),
                "n_train": int(weights_dec.get(p, {}).get("n_train", 0)),
            }
            for p in ds2.LOCKED_POOLS
        }

        ord_df = ordering_by_decision.get(dec)
        g2_med = (
            float(pd.to_numeric(ord_df["gamma_2"], errors="coerce").median())
            if ord_df is not None and not ord_df.empty and "gamma_2" in ord_df.columns
            else 1.0
        )
        g3_med = (
            float(pd.to_numeric(ord_df["gamma_3"], errors="coerce").median())
            if ord_df is not None and not ord_df.empty and "gamma_3" in ord_df.columns
            else 1.0
        )
        ord_manifest = dict((ordering_manifests or {}).get(dec, {}))
        ord_manifest.setdefault("source", "dual_stage_order_or_ordering_cards")
        ord_manifest["decision"] = dec
        ord_manifest["n_races"] = (
            int(ord_df["race_id"].nunique()) if ord_df is not None and not ord_df.empty else 0
        )
        ord_manifest["median_gammas"] = [round(g2_med, 6), round(g3_med, 6)]
        write_report(
            dec_dir / "dual_stage_ordering_manifest.json",
            json.dumps(ord_manifest, indent=2, sort_keys=True) + "\n",
            sources=SOURCES,
        )
        ord_summary[dec] = {
            "source": ord_manifest["source"],
            "n_races": ord_manifest["n_races"],
            "median_gammas": ord_manifest["median_gammas"],
        }

    cal_quarters = (
        sorted(candidates_by_decision["BET"]["quarter"].astype(str).unique().tolist())
        if "BET" in candidates_by_decision and not candidates_by_decision["BET"].empty
        else []
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha,
        "staking_version": "v2",
        "family_id": str(live_spec["family_id"]),
        "inherited_base_train_cutoff": "2026-11-30",
        "meta_calibrator_quarters": cal_quarters,
        "holdout_days_opened": 0,
        "min_stake_yen": int(live_spec["min_stake_yen"]),
        "stake_step_yen": int(live_spec["stake_step_yen"]),
        "max_stake_caps_yen": [int(c) for c in live_spec["max_stake_caps_yen"]],
        "max_win_dutch": int(live_spec["max_win_dutch"]),
        "max_waku_dutch_options": [int(x) for x in live_spec["max_waku_dutch_options"]],
        "inherited_base_bundle": str(prior_bundle) if prior_bundle.is_dir() else None,
        "meta_calibrator_summary": meta_cal_summary,
        "dual_stage_ordering": ord_summary,
        "live_spec": dict(live_spec),
    }
    write_report(
        bundle_dir / "manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )
    return bundle_dir


def _build_paper_replay(
    result: ds2.DynamicStakingV2Result,
    *,
    ordering_by_decision: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, str]:
    """Replay the final 3 settled development race days for the recommended dynamic v2 variant
    and the `flat_1000:w2b2:k0.0` D19 comparator."""
    rec_v = str(result.recommended["variant"])
    flat_v = ds2.variant_name(ds2.POLICY_FLAT_1000, max_stake_yen=10_000, kappa_lcb=0.0)
    target_vs = list(dict.fromkeys([rec_v, flat_v]))
    ord_lookup = cp.precompute_race_ordering_lookup(ordering_by_decision)
    v_spec_map = {vs.name: vs for vs in ds2.all_variant_specs()}

    all_dates: set[date] = set()
    for v in target_vs:
        df_v = result.selected_by_variant.get(v)
        if df_v is not None and not df_v.empty:
            all_dates.update(pd.to_datetime(df_v["race_date"]).dt.date.tolist())
    replay_days = sorted(all_dates)[-3:] if all_dates else []

    rows: list[dict[str, Any]] = []
    for v in target_vs:
        df_v = result.selected_by_variant.get(v)
        if df_v is None or df_v.empty or not replay_days:
            continue
        sub = df_v[pd.to_datetime(df_v["race_date"]).dt.date.isin(set(replay_days))].copy()
        if sub.empty:
            continue
        vs = v_spec_map.get(v)
        cap_v = vs.max_stake_yen if vs is not None else ds2.MAX_STAKE_YEN
        kap_v = vs.kappa_lcb if vs is not None else 0.0
        sub["received_yen"] = ds2.settle_dynamic_tickets_v2(sub, max_stake_yen=cap_v)
        sub = sub.sort_values(
            ["race_date", "race_id", "pass_horizon", "pool", "ticket_key"],
            kind="mergesort",
        )

        for rid, grp in sub.groupby("race_id", sort=False):
            combo_pat = "+".join(sorted(grp["pool"].astype(str).tolist()))
            max_rho = 0.0
            if len(grp) >= 2:
                card = ord_lookup.get("BET", {}).get(str(rid)) or ord_lookup.get("T-3", {}).get(
                    str(rid)
                )
                if card is not None:
                    _, corr = cp.ticket_covariance_race(
                        grp[["pool", "ticket_key", "sd_ticket"]],
                        u=card.u,
                        gammas=card.gammas,
                        horse_ids=card.horse_ids,
                        horse_nos=card.horse_nos,
                        brackets=card.brackets,
                        k_places=card.k_places,
                    )
                    off = corr[~np.eye(len(grp), dtype=bool)]
                    if len(off):
                        max_rho = float(np.max(off))
            for r_tup in grp.itertuples(index=False):
                ev_p = float(getattr(r_tup, "ev_meta_post", getattr(r_tup, "ev_cal", 1.0)))
                se_e = float(getattr(r_tup, "se_meta_est", 0.04))
                st_y = float(r_tup.stake_yen)
                rc_y = float(r_tup.received_yen)
                rows.append(
                    {
                        "variant": v,
                        "race_date": str(pd.Timestamp(r_tup.race_date).date()),
                        "race_id": str(r_tup.race_id),
                        "pass_horizon": str(r_tup.pass_horizon),
                        "sub_regime": str(getattr(r_tup, "sub_regime", "all")),
                        "combo_pattern": combo_pat,
                        "pool": str(r_tup.pool),
                        "odds_band": str(getattr(r_tup, "odds_band", "unknown")),
                        "ticket_key": str(r_tup.ticket_key),
                        "r_lcb": round(ev_p - kap_v * se_e, 4),
                        "payout_rate_race": round(
                            float(
                                getattr(r_tup, "payout_rate_race", lft.POOL_RATES[str(r_tup.pool)])
                            ),
                            4,
                        ),
                        "v_hat_pool": round(float(getattr(r_tup, "v_hat_pool", 0.0)), 0),
                        "max_intra_race_corr": round(max_rho, 3),
                        "stake_yen": st_y,
                        "received_yen": round(rc_y, 1),
                        "net_profit_yen": round(rc_y - st_y, 1),
                    }
                )

    rep_df = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    if not rep_df.empty:
        for v, grp in rep_df.groupby("variant", sort=False):
            st_tot = float(grp["stake_yen"].sum())
            rc_tot = float(grp["received_yen"].sum())
            summary_rows.append(
                {
                    "variant": str(v),
                    "replay_days": ", ".join(str(d) for d in replay_days),
                    "n_races": int(grp["race_id"].nunique()),
                    "n_tickets": len(grp),
                    "min_stake_yen": float(grp["stake_yen"].min()),
                    "median_stake_yen": float(grp["stake_yen"].median()),
                    "max_stake_yen": float(grp["stake_yen"].max()),
                    "staked_yen": st_tot,
                    "received_yen": rc_tot,
                    "net_profit_yen": rc_tot - st_tot,
                    "return_per_100": 100.0 * rc_tot / st_tot if st_tot > 0 else np.nan,
                }
            )

    md_lines = [
        "# Settled development-day dynamic staking v2 (¥100-¥20,000) paper replay (#1371)",
        "",
        "Private paper-only replay (D19, D21) on the final settled out-of-fold development race "
        "days (zero holdout days opened), settled with exact per-race `payout_rate_race` and "
        "multi-ticket `S_pool` own-stake dilution across all 4 locked pools.",
        "",
        "## Replay summary (recommended dynamic v2 vs flat ¥1,000 comparator)",
        "",
        markdown_table(summary_rows) if summary_rows else "No replay bets in window.",
        "",
        "## Race-by-race variable-stake ticket ledger (first 120 tickets)",
        "",
        markdown_table(rep_df.head(120)) if not rep_df.empty else "Empty.",
    ]
    return rep_df, "\n".join(md_lines) + "\n"


def render_report(
    result: ds2.DynamicStakingV2Result,
    spec: Mapping[str, Any],
    about: Mapping[str, str],
) -> str:
    spa_row = [
        {
            "family_size": result.spa.family_size,
            "n_rules": result.spa.n_rules,
            "n_clusters": result.spa.n_clusters,
            "spa_p_consistent": result.spa.pvalue,
            "spa_p_lower": result.spa.pvalue_lower,
            "spa_p_upper": result.spa.pvalue_upper,
            "stepm_fwer": spec["inference"]["family"]["stepm_fwer"],
            "stepm_superior_count": len(result.stepm.superior),
            "stepm_superior": (
                ", ".join(result.stepm.superior) if result.stepm.superior else "none"
            ),
        }
    ]
    lines = [
        f"# Dynamic concave-impact covariance staking v2 (Japan, #{ds2.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates mathematical "
        "on-the-fly integer stake sizing (`s_i in {0, ¥100, ..., ¥10,000 / ¥20,000}`) across the "
        "locked 4-pool universe (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`; `WIDE`, `TRIO`, "
        "and `FORECAST` excluded) under unified `R_lcb = ev_meta_post - kappa_lcb * se_meta_est` "
        "`> 1.0` gating, `2x WIN` dutching, `1x` vs `2x BRACKET_QUINELLA` wheeling, exact per-race "
        "`payout_rate_race` + joint `S_pool` own-stake dilution, and `Sigma_race + Omega_ep` "
        "covariance on the causal `T-3 -> BET` clock. Nothing is adopted into live config without "
        "owner sign-off (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM on meeting net Yen)",
        "",
        markdown_table(spa_row),
        "",
        "## Dynamic staking v2 (¥10k vs ¥20k caps, 2x vs 1x WAKU) vs flat ¥1,000: ROI & daily P&L",
        "",
        markdown_table(result.returns),
        "",
        "## 3-venue Saturday race-day profile (tickets/day, rescued WIN, p50/p90/p99, drawdown)",
        "",
        markdown_table(result.race_day_profile),
        "",
        "## Realized stake & return profile by pool x odds band",
        "",
        markdown_table(result.pool_band_profile),
        "",
        "## Capital allocation across sub-regimes (recommended variant)",
        "",
        markdown_table(result.subregime_allocation),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str,
    git_sha: str,
    builds: dict[str, str],
    spec: Mapping[str, Any],
) -> list[RunRecord]:
    scored_qs = [str(q) for q in spec["scored_quarters"]]
    fold_scheme = (
        f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}"
        if scored_qs
        else "expanding_quarterly"
    )
    return [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=str(spec["family_id"]),
            variant=vs.name,
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={"model": "dynamic_staking_v2", "policy": vs.policy},
            params=ds2.record_params(spec, v_spec=vs),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for vs in ds2.all_variant_specs()
    ]


def run_study(
    *,
    out_dir: Path | None = None,
    live_root: Path | None = None,
    registry: Registry | None = None,
    meta_cal_family: str = "japan-regime-meta-calibrator-v1",
    dual_stage_family: str = "japan-dual-stage-order-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    spec: Mapping[str, Any] | None = None,
    load: Callable[[dict[str, Any]], tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]]
    | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Run #1371 end-to-end: outside-repo boundary checks, family freeze, 12-variant scoring,
    failed-to-scored parity, private report + SPA/StepM JSON + paper replay, and live
    `2026-12-12-playbook` bundle refresh."""
    safe_out = (
        paths.reports_dir()
        if out_dir is None
        else paths.outside_repo(Path(out_dir), what="out_dir")
    )
    safe_live = (
        (paths.data_dir() / "features" / "japan" / "models" / "live")
        if live_root is None
        else paths.outside_repo(Path(live_root), what="live_root")
    )

    reg = default_registry(COUNTRY) if registry is None else registry
    spec_dict = (
        study_spec(
            meta_cal_family=meta_cal_family,
            dual_stage_family=dual_stage_family,
            pl_family_id=pl_family_id,
            pl_ordering=pl_ordering,
        )
        if spec is None
        else dict(spec)
    )
    fam_id = str(spec_dict["family_id"])
    git_sha = _git_sha()
    spec_hash = reg.freeze_family(fam_id, spec_dict)
    stem = f"{fam_id}-{spec_hash[:16]}"
    builds: dict[str, str] = {}
    up = spec_dict.get("upstream_ref") or {}
    resolved_ordering = pl_ordering or str(up.get("pl_ordering", "chosen"))
    live_spec_dest = safe_out / "models" / "dynamic_staking_v2" / f"{stem}-live-spec.json"
    ordering_manifests: dict[str, Any] = {}

    try:
        if load is None:
            base_models = paths.data_dir() / "features" / "japan" / "models"
            if live_root is None:
                live_spec_dest = base_models / "dynamic_staking_v2" / f"{stem}-live-spec.json"
            builds = _frame_builds(spec_dict, registry=reg)
            if resolved_ordering == "chosen":
                resolved_ordering = resolve_chosen_ordering(
                    str(up.get("pl_family_id", pl_family_id)), registry=reg
                )
            candidates, orderings, ordering_manifests = _load_candidates_and_orderings(
                spec_dict,
                pl_ordering=resolved_ordering,
                registry=reg,
                log=log,
            )
        else:
            candidates, orderings = load(spec_dict)

        result = ds2.score_study(
            candidates,
            orderings,
            spec=spec_dict,
            registry=reg,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
        )
    except Exception as exc:
        reg.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec_dict))
        raise

    live_spec = {
        "family_id": fam_id,
        "spec_hash": spec_hash,
        "staking_version": "v2",
        "pools": list(ds2.LOCKED_POOLS),
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "two_pass_clock": {
            "T-3": list(ds2.T3_PASS_POOLS),
            "BET": list(ds2.BET_PASS_POOLS),
        },
        "gating": "unified_R_lcb_gt_1_and_conf_dml_gt_0",
        "exclusions": [
            "jump_races",
            "floor_bound_pools",
            "non_positive_conf_dml",
            "non_positive_lcb_edge",
        ],
        "min_stake_yen": int(spec_dict["min_stake_yen"]),
        "stake_step_yen": int(spec_dict["stake_step_yen"]),
        "max_stake_caps_yen": [int(c) for c in spec_dict["max_stake_caps_yen"]],
        "max_stake_yen": int(result.recommended["max_stake_yen"]),
        "live_day_cap_yen": None,
        "max_tickets_per_race": int(spec_dict["max_tickets"]),
        "max_win_dutch": int(spec_dict["max_win_dutch"]),
        "max_waku_dutch_options": [int(x) for x in spec_dict["max_waku_dutch_options"]],
        "moderate_risk_scale_yen": float(spec_dict["moderate_risk_scale_yen"]),
        "aggressive_risk_scale_yen": float(spec_dict["aggressive_risk_scale_yen"]),
        "recommended": result.recommended,
        "upstream_provenance": dict(builds),
    }
    live_spec_dest.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        live_spec_dest,
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )

    live_bundle_dir = _write_live_bundle(
        live_root=safe_live,
        live_spec=live_spec,
        candidates_by_decision=candidates,
        ordering_by_decision=orderings,
        ordering_manifests=ordering_manifests,
        git_sha=git_sha,
    )

    rep_df, rep_md = _build_paper_replay(result, ordering_by_decision=orderings)
    folder = safe_out / "dynamic-staking-v2"
    folder.mkdir(parents=True, exist_ok=True)
    paper_replay_path = write_report(folder / f"{stem}-paper-replay.md", rep_md, sources=SOURCES)
    rep_df.to_parquet(folder / f"{stem}-paper-replay.parquet", index=False)

    about = {
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec_dict["hypothesis_id"]),
        "resolved_ordering": f"`{resolved_ordering}`",
        "stake_bounds_yen": (
            f"`¥{int(spec_dict['min_stake_yen'])}–¥{max(spec_dict['max_stake_caps_yen'])}` "
            f"(caps `{list(spec_dict['max_stake_caps_yen'])}`, "
            f"step `¥{int(spec_dict['stake_step_yen'])}`)"
        ),
        "recommended": f"`{result.recommended['variant']}`",
        "live_spec_path": f"`{live_spec_dest}`",
        "live_bundle_dir": f"`{live_bundle_dir}`",
        "paper_replay_path": f"`{paper_replay_path}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec_dict, about), sources=SOURCES
    )
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.race_day_profile.to_parquet(folder / f"{stem}-race-day-profile.parquet", index=False)
    result.pool_band_profile.to_parquet(folder / f"{stem}-pool-band-profile.parquet", index=False)
    result.subregime_allocation.to_parquet(
        folder / f"{stem}-subregime-allocation.parquet", index=False
    )
    write_report(
        folder / f"{stem}-spa-stepm.json",
        json.dumps(
            {
                "family_id": fam_id,
                "spec_hash": spec_hash,
                "recommended": result.recommended,
                "spa": {
                    "pvalue": result.spa.pvalue,
                    "pvalue_lower": result.spa.pvalue_lower,
                    "pvalue_upper": result.spa.pvalue_upper,
                    "n_rules": result.spa.n_rules,
                    "family_size": result.spa.family_size,
                    "n_clusters": result.spa.n_clusters,
                },
                "stepm": {
                    "superior": result.stepm.superior,
                    "family_size": result.stepm.family_size,
                    "n_clusters": result.stepm.n_clusters,
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        sources=SOURCES,
    )
    return RunOutcome(
        spec_hash=spec_hash,
        report_path=report,
        live_spec_path=live_spec_dest,
        live_bundle_dir=live_bundle_dir,
        paper_replay_path=paper_replay_path,
    )


def dynamic_staking_v2_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    live_root: Annotated[
        Path | None,
        typer.Option("--live-root", help="Live bundle parent directory, outside the repository."),
    ] = None,
    meta_cal_family: Annotated[
        str,
        typer.Option("--meta-cal-family", help="#1370 regime meta-calibrator family id."),
    ] = "japan-regime-meta-calibrator-v1",
    dual_stage_family: Annotated[
        str,
        typer.Option("--dual-stage-family", help="#1368 dual-stage ordering family id."),
    ] = "japan-dual-stage-order-v1",
    pl_family_id: Annotated[
        str,
        typer.Option("--pl-family-id", help="#1307 fallback Plackett-Luce ordering family id."),
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str | None,
        typer.Option("--pl-ordering", help="Optional fallback #1307 ordering name."),
    ] = None,
) -> None:
    """Run #1371: Dynamic concave-impact covariance staking v2 (2x WAKU, ¥10k vs ¥20k caps)."""
    outcome = run_study(
        out_dir=out,
        live_root=live_root,
        registry=default_registry(COUNTRY),
        meta_cal_family=meta_cal_family,
        dual_stage_family=dual_stage_family,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": ds2.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "live_spec_path": str(outcome.live_spec_path),
                "live_bundle_dir": (
                    str(outcome.live_bundle_dir) if outcome.live_bundle_dir else None
                ),
                "paper_replay_path": str(outcome.paper_replay_path),
            },
            indent=2,
        )
    )
