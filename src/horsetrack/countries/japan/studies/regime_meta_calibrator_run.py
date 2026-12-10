"""Real runner, causal OOF export, and CLI for #1370 (`japan-regime-meta-calibrator-v1`).

Integrates:
- `#1359` (`ev_calibration_dml`) locked 4-pool (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`)
  causal OOF candidates (`ev_raw`, `sd_ticket`, `conf_dml`, `q_pool_d`, `horse_ids`),
- `0a` (`dual_stage_order` if present under `$HORSETRACK_DATA_DIR/features/japan/models/`,
  falling back to `#1307` `gbm_blend_pl` for `u` and Ridge-vs-GBM `agree_score`),
- `0b` (`pair_final_odds` under `$HORSETRACK_DATA_DIR/features/japan/models/pair_final_odds/`
  for pair `o_plug_pair`, `payout_rate_race`, `sigma_drift`, `kappa_pair_oof`),
- exact per-race JRA takeout boosts (`takeout.race_takeout` via `pfo.resolve_race_payout_rate`)
  across all 4 pools,
- JRA-VAN card/runs metadata and `debut`/`market` feature-store tables on development days only
  (`development_filter`, zero holdout days opened, D14).

Exports strictly causal enriched candidate parquets (`EXPORT_COLUMNS`, zero outcome columns) to
`<export_root>/{T-3,BET}/<quarter>.parquet` outside the repository for downstream `#1371` dynamic
staking.
"""

from __future__ import annotations

import json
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

from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan import takeout
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import subregime_dutching_run as sdr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
BOOTSTRAP_SEED = 1370


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    export_root: Path


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    ev_cal_family: str = "japan-ev-calibration-dml-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    pair_odds_family: str = "japan-pair-final-odds-v1",
    dual_stage_family: str = "japan-dual-stage-order-v1",
) -> dict[str, Any]:
    """Build the frozen #1370 spec (`4 architectures x 3 kappa_lcb = 12` variants, first quarter
    burn-in, `FWER = 0.05`). Does not access `$HORSETRACK_DATA_DIR`."""
    qs = tuple(wrr.scored_quarters()[3:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return rmc.build_spec(
        quarters=qs,
        pools=rmc.LOCKED_POOLS,
        architectures=rmc.ARCHITECTURES,
        kappa_lcb_grid=rmc.DEFAULT_KAPPA_LCB,
        bootstrap=boot,
        upstream_ref={
            "ev_cal_family": ev_cal_family,
            "pl_family_id": pl_family_id,
            "pl_ordering": pl_ordering or "chosen",
            "pair_odds_family": pair_odds_family,
            "dual_stage_family": dual_stage_family,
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
        "families": {
            "debut": ["is_debut"],
            "market": ["win_ln_share_t10", "win_ln_share_t3"],
        },
    }
    builds = wrr.store_builds(sub_spec)
    years = sorted({int(str(q)[:4]) for q in spec["quarters"]})
    if years:
        y_span = f"{years[0]}-{years[-1]}"
        card_files = [frame_dir() / "runners" / "card" / f"{y:04d}.parquet" for y in years]
        builds["frame_card"] = f"card/{y_span}@{eer._files_digest(card_files)}"
    up = spec.get("upstream_ref") or {}
    if registry is not None:
        for key in ("ev_cal_family", "pl_family_id", "pair_odds_family", "dual_stage_family"):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                if h:
                    builds[f"upstream:{fam}"] = f"{fam}@{h[:16]}"
    return dict(sorted(builds.items()))


def _load_optional_dual_stage_signals(
    base_models: Path,
    decision: str,
    quarters: Sequence[str],
    dev_races: set[str],
) -> tuple[
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
]:
    """Load `0a` (`dual_stage_order`) runner exports if present, returning maps for
    `(u, agree_score, intraday_draw_ae, intraday_front_ae)` keyed by `(race_id, horse_id)`."""
    ds_root = base_models / "dual_stage_order" / decision
    if not ds_root.is_dir():
        return {}, {}, {}, {}

    parts: list[pd.DataFrame] = []
    for q in quarters:
        candidates = [
            ds_root / f"{q}.parquet",
            *sorted(ds_root.glob(f"*/{q}/*.parquet")),
            *sorted(ds_root.glob(f"*/{q}.parquet")),
        ]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            continue
        schema_cols = set(pq.read_schema(found).names)
        want = [
            c
            for c in (
                "race_id",
                "horse_id",
                "u",
                "u_1",
                "agree_score",
                "intraday_draw_ae",
                "intraday_front_ae",
            )
            if c in schema_cols
        ]
        if "race_id" not in want or "horse_id" not in want:
            continue
        df_q = pd.read_parquet(found, columns=want)
        df_q["race_id"] = df_q["race_id"].astype(str)
        df_q["horse_id"] = df_q["horse_id"].astype(str)
        df_q = df_q[df_q["race_id"].isin(dev_races)]
        if not df_q.empty:
            parts.append(df_q)

    if not parts:
        return {}, {}, {}, {}
    full = pd.concat(parts, ignore_index=True).drop_duplicates(list(KEYS), keep="last")
    idx_df = full.set_index(list(KEYS))
    u_col = "u_1" if "u_1" in idx_df.columns else ("u" if "u" in idx_df.columns else None)
    u_map = pd.to_numeric(idx_df[u_col], errors="coerce").to_dict() if u_col else {}
    ag_map = (
        pd.to_numeric(idx_df["agree_score"], errors="coerce").to_dict()
        if "agree_score" in idx_df.columns
        else {}
    )
    draw_map = (
        pd.to_numeric(idx_df["intraday_draw_ae"], errors="coerce").to_dict()
        if "intraday_draw_ae" in idx_df.columns
        else {}
    )
    front_map = (
        pd.to_numeric(idx_df["intraday_front_ae"], errors="coerce").to_dict()
        if "intraday_front_ae" in idx_df.columns
        else {}
    )
    return u_map, ag_map, draw_map, front_map


def _load_optional_pair_final_odds(
    base_models: Path,
    decision: str,
    quarters: Sequence[str],
    dev_races: set[str],
) -> pd.DataFrame:
    """Load `0b` (`pair_final_odds`) causal OOF exports for `BRACKET_QUINELLA` & `QUINELLA`."""
    pfo_dir = base_models / "pair_final_odds" / decision
    if not pfo_dir.is_dir():
        return pd.DataFrame()
    parts: list[pd.DataFrame] = []
    cols = [
        "race_id",
        "pool",
        "ticket_key",
        "o_plug_pair",
        "payout_rate_race",
        "sigma_drift",
        "kappa_pair_oof",
    ]
    for q in quarters:
        fp = pfo_dir / f"{q}.parquet"
        if not fp.is_file():
            continue
        avail = set(pq.read_schema(fp).names)
        read_cols = [c for c in cols if c in avail]
        if not {"race_id", "pool", "ticket_key"}.issubset(read_cols):
            continue
        df_q = pd.read_parquet(fp, columns=read_cols)
        df_q["race_id"] = df_q["race_id"].astype(str)
        df_q["pool"] = df_q["pool"].astype(str)
        df_q["ticket_key"] = df_q["ticket_key"].astype(str)
        df_q = df_q[df_q["race_id"].isin(dev_races)]
        if not df_q.empty:
            parts.append(df_q)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates(
        ["race_id", "pool", "ticket_key"], keep="last"
    )


def load_meta_calibrator_candidates(
    spec: Mapping[str, Any],
    *,
    registry: Registry | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load real development-day `{T-3, BET}` locked 4-pool candidates integrating `#1359`,
    `0a` (`dual_stage_order` -> `#1307` fallback), `0b` (`pair_final_odds`), per-race JRA takeout
    boosts (`takeout.race_takeout`), and fine JRA-VAN card/runs regime features (zero holdout days
    opened, D14)."""
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    up = spec.get("upstream_ref") or {}
    ev_cal_family = str(up.get("ev_cal_family", "japan-ev-calibration-dml-v1"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))
    pl_ordering = str(up.get("pl_ordering", "chosen"))
    if pl_ordering == "chosen" and registry is not None:
        pl_ordering = resolve_chosen_ordering(pl_family_id, registry=registry)

    base_models = paths.data_dir() / "features" / "japan" / "models"
    years = sorted({int(q[:4]) for q in quarters})
    cal = takeout.shipped_boosts()

    run_parts: list[pd.DataFrame] = []
    yp_parts: list[pd.DataFrame] = []
    rc_map: dict[str, str] = {}
    rc_raw_map: dict[str, str] = {}
    surf_map: dict[str, str] = {}
    tier_map: dict[str, str] = {}
    wt_map: dict[str, str] = {}
    rno_map: dict[str, int] = {}
    ven_map: dict[str, str] = {}
    fsz_map: dict[str, int] = {}
    filly_map: dict[str, float] = {}
    is_2yo_map: dict[str, bool] = {}

    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_path).names)
        opt_cols = [
            c
            for c in (
                "jurisdiction",
                "bracket",
                "race_class",
                "race_class_raw",
                "surface",
                "weight_type",
                "race_no",
                "field_size",
                "sex",
                "age",
                "race_date",
            )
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

        # Enrich missing card metadata strictly on development races
        card_path = frame_dir() / "runners" / "card" / f"{year:04d}.parquet"
        card_by_rid: dict[str, Any] = {}
        if card_path.is_file():
            c_names = set(pq.read_schema(card_path).names)
            c_cols = [
                "race_id",
                *(
                    c
                    for c in ("race_class", "race_class_raw", "surface", "weight_type", "race_no")
                    if c in c_names
                ),
            ]
            if len(c_cols) > 1:
                card_df = (
                    pq.read_table(card_path, columns=c_cols, filters=[("race_id", "in", races)])
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                card_df["race_id"] = card_df["race_id"].astype(str)
                card_by_rid = card_df.set_index("race_id").to_dict(orient="index")

        sex_s = (
            runs["sex"].astype(str).str.lower()
            if "sex" in runs.columns
            else pd.Series("m", index=runs.index)
        )
        runs["_is_fem"] = sex_s.isin({"f", "牝", "female", "filly", "mare"}).astype(float)
        runs["_age_n"] = (
            pd.to_numeric(runs["age"], errors="coerce") if "age" in runs.columns else 4.0
        )

        grp_meta = runs.groupby("race_id", sort=False).agg(
            venue=("venue", "first"),
            fem_share=("_is_fem", "mean"),
            max_age=("_age_n", "max"),
            n_runners=("horse_id", "count"),
        )
        r_dedup = runs.drop_duplicates("race_id").set_index("race_id")

        for rid_obj, mrow in grp_meta.iterrows():
            rid = str(rid_obj)
            rd = r_dedup.loc[rid]
            cd = card_by_rid.get(rid, {})
            rc_v = rd.get("race_class") if "race_class" in r_dedup.columns else cd.get("race_class")
            rcr_v = (
                rd.get("race_class_raw")
                if "race_class_raw" in r_dedup.columns
                else cd.get("race_class_raw")
            )
            sf_v = rd.get("surface") if "surface" in r_dedup.columns else cd.get("surface")
            wt_v = (
                rd.get("weight_type") if "weight_type" in r_dedup.columns else cd.get("weight_type")
            )
            rno_v = rd.get("race_no") if "race_no" in r_dedup.columns else cd.get("race_no")
            fsz_v = rd.get("field_size") if "field_size" in r_dedup.columns else mrow["n_runners"]

            rc_s = "" if rc_v is None or pd.isna(rc_v) else str(rc_v)
            rcr_s = "" if rcr_v is None or pd.isna(rcr_v) else str(rcr_v)
            sf_s = "dirt" if sf_v is None or pd.isna(sf_v) else str(sf_v).strip().lower()
            wt_s = "" if wt_v is None or pd.isna(wt_v) else str(wt_v)

            rc_map[rid] = rc_s
            rc_raw_map[rid] = rcr_s
            surf_map[rid] = sf_s
            tier_map[rid] = _classify_tier(rc_s or rcr_s)
            wt_map[rid] = rmc.classify_weight_type(wt_s)
            ven_map[rid] = "" if pd.isna(mrow["venue"]) else str(mrow["venue"])
            try:
                rno_map[rid] = (
                    int(rno_v)
                    if rno_v is not None and not pd.isna(rno_v)
                    else int(rid.split(":")[-1])
                )
            except (ValueError, IndexError):
                rno_map[rid] = 6
            fsz_map[rid] = (
                int(fsz_v) if fsz_v is not None and not pd.isna(fsz_v) else int(mrow["n_runners"])
            )
            filly_map[rid] = 1.0 if float(mrow["fem_share"]) >= 0.99 else 0.0
            is_2yo_map[rid] = bool(
                np.isfinite(float(mrow["max_age"])) and float(mrow["max_age"]) <= 2.0
            )

        run_parts.append(runs)

        yp_path = frame_dir() / "runners" / "y_price" / f"{year}.parquet"
        yp_schema = set(ds.dataset(yp_path).schema.names)
        yp_cols = [
            *KEYS,
            "y_win_dividend",
            "y_place_dividend",
            *(c for c in ("y_win_refund", "y_place_refund") if c in yp_schema),
            *(c for c in sdr.POOL_YEN_COLS.values() if c in yp_schema),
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
    for tbl in (runs_all, yp_all):
        tbl["race_id"] = tbl["race_id"].astype(str)
        tbl["horse_id"] = tbl["horse_id"].astype(str)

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
    meta["brk_i"] = (
        pd.to_numeric(meta["bracket"], errors="coerce").fillna(0).astype(int)
        if "bracket" in meta.columns
        else 0
    )

    dev_races = set(runs_all["race_id"].unique())
    race_dates = runs_all.drop_duplicates("race_id")[["race_id", "race_date"]].copy()
    rd_ts = pd.to_datetime(race_dates["race_date"])
    race_dates["quarter"] = [
        f"{y}Q{q}" for y, q in zip(rd_ts.dt.year, rd_ts.dt.quarter, strict=True)
    ]
    race_dates["class_tier"] = [
        tier_map.get(str(r), "allowance_conditions") for r in race_dates["race_id"]
    ]
    race_date_map = {
        str(r): pd.Timestamp(d).date()
        for r, d in zip(race_dates["race_id"], race_dates["race_date"], strict=True)
    }

    race_yp = yp_all.drop_duplicates("race_id").merge(race_dates, on="race_id", how="inner")
    flat_race_yp = race_yp[
        [surf_map.get(str(r), "dirt") != "jump" for r in race_yp["race_id"]]
    ].reset_index(drop=True)
    vhat_lookup = sdr._fit_4pool_depths_oof(flat_race_yp, quarters=quarters)

    pool_yen_maps: dict[str, dict[str, float]] = {}
    for pool, col in sdr.POOL_YEN_COLS.items():
        if col in race_yp.columns:
            pool_yen_maps[pool] = pd.to_numeric(
                race_yp.set_index("race_id")[col], errors="coerce"
            ).to_dict()
        else:
            pool_yen_maps[pool] = {}

    win_div_map = meta.set_index(list(KEYS))["y_win_dividend"].to_dict()
    win_ref_map = meta.set_index(list(KEYS))["win_refunded"].to_dict()
    pl_div_map = meta.set_index(list(KEYS))["y_place_dividend"].to_dict()
    pl_ref_map = meta.set_index(list(KEYS))["place_refunded"].to_dict()
    fin_map = meta.set_index(list(KEYS))["finish_num"].to_dict()
    scr_map = meta.set_index(list(KEYS))["starter"].to_dict()

    qn_divs, qn_refs = mrr._parse_div_map(race_yp, "quinella")
    waku_pool_map, waku_div_map, waku_ref_set, waku_settled = eer._parse_exotic_yprice(
        race_yp, ee.BRACKET_QUINELLA
    )

    brk_counts: dict[str, np.ndarray] = {}
    act_runs = meta[meta["starter"] & (meta["brk_i"] >= 1) & (meta["brk_i"] <= 8)]
    for rid, b_i in zip(act_runs["race_id"], act_runs["brk_i"], strict=True):
        arr = brk_counts.get(str(rid))
        if arr is None:
            arr = np.zeros(9, dtype=int)
            brk_counts[str(rid)] = arr
        arr[int(b_i)] += 1

    # Cache per-race takeout payout rates across all 4 locked pools
    payout_rate_cache: dict[tuple[str, str], float] = {}

    def _race_payout_rate(rid: str, pool: str) -> float:
        key = (rid, pool)
        if key in payout_rate_cache:
            return payout_rate_cache[key]
        day_d = race_date_map.get(rid)
        ven_s = ven_map.get(rid, "TOK")
        rno_i = rno_map.get(rid, 6)
        if day_d is not None:
            try:
                rt = pfo.resolve_race_payout_rate(
                    day=day_d,
                    venue=ven_s,
                    race_no=rno_i,
                    pool=pool,
                    race_class_raw=rc_raw_map.get(rid) or rc_map.get(rid) or "",
                    is_2yo_only=is_2yo_map.get(rid, False),
                    calendar=cal,
                )
                val = float(rt.payout_rate)
            except (takeout.TakeoutUnknown, takeout.RaceConditionsNeeded, ValueError):
                val = float(lft.POOL_RATES[pool])
        else:
            val = float(lft.POOL_RATES[pool])
        payout_rate_cache[key] = val
        return val

    cands_out: dict[str, pd.DataFrame] = {}

    for decision in DECISIONS:
        say(f"[#1370] loading #1359 candidates, 0a/0b signals & JRA-VAN regimes at {decision}")
        cal_base = mrr._resolve_export_dir(
            base_models / "ev_calibration_dml",
            decision,
            family_id=ev_cal_family,
            registry=registry,
        )
        c_df = pd.concat(
            [pd.read_parquet(cal_base / q / "calibrated-candidates.parquet") for q in quarters],
            ignore_index=True,
        )
        c_df["race_id"] = c_df["race_id"].astype(str)
        c_df["pool"] = c_df["pool"].astype(str)
        c_df["ticket_key"] = c_df["ticket_key"].astype(str)
        c_df = c_df[c_df["race_id"].isin(dev_races)].reset_index(drop=True)

        # 0a dual_stage_order if available, falling back to #1307 gbm_blend_pl
        ds_u_map, ds_ag_map, draw_ae_map, front_ae_map = _load_optional_dual_stage_signals(
            base_models, decision, quarters, dev_races
        )
        if ds_u_map and ds_ag_map:
            u_map = ds_u_map
            ag_map = ds_ag_map
        else:
            pl_runners = eer._load_ordering_runners(
                decision,
                model_root=base_models / "gbm_softmax",
                family_id=pl_family_id,
                ordering=pl_ordering,
                quarters=quarters,
                registry=registry,
            )
            pl_runners = pl_runners[pl_runners["race_id"].isin(dev_races)]
            u_map = (
                pl_runners.drop_duplicates(list(KEYS)).set_index(list(KEYS))["u"].to_dict()
                if not pl_runners.empty
                else {}
            )
            pl_base = eer._resolve_ordering_base(
                decision, base_models / "gbm_softmax", pl_family_id, registry=registry
            )
            ag_parts: list[pd.DataFrame] = []
            for q in quarters:
                rf = pl_base / q / "ridge13-predictions.parquet"
                gf = pl_base / q / "depth3_native_nan-predictions.parquet"
                if rf.is_file() and gf.is_file():
                    r_df = pd.read_parquet(rf, columns=["race_id", "horse_id", "f"]).rename(
                        columns={"f": "f_ridge"}
                    )
                    g_df = pd.read_parquet(gf, columns=["race_id", "horse_id", "f"]).rename(
                        columns={"f": "f_gbm"}
                    )
                    m_rg = r_df.merge(g_df, on=list(KEYS), how="inner")
                    m_rg["ag"] = np.minimum(
                        pd.to_numeric(m_rg["f_ridge"], errors="coerce").to_numpy(float),
                        pd.to_numeric(m_rg["f_gbm"], errors="coerce").to_numpy(float),
                    )
                    ag_parts.append(m_rg[["race_id", "horse_id", "ag"]])
            if ag_parts:
                ag_all = pd.concat(ag_parts, ignore_index=True)
                ag_all["race_id"] = ag_all["race_id"].astype(str)
                ag_all["horse_id"] = ag_all["horse_id"].astype(str)
                ag_map = ag_all.drop_duplicates(list(KEYS)).set_index(list(KEYS))["ag"].to_dict()
            else:
                ag_map = {}

        c_df["agree_score"] = sdr._aggregate_runner_metric_to_tickets(c_df, ag_map, u_map)
        c_df["intraday_draw_ae"] = (
            sdr._aggregate_runner_metric_to_tickets(c_df, draw_ae_map, u_map)
            if draw_ae_map
            else 1.0
        )
        c_df["intraday_front_ae"] = (
            sdr._aggregate_runner_metric_to_tickets(c_df, front_ae_map, u_map)
            if front_ae_map
            else 1.0
        )

        # Debut share for sub_regime classification
        deb_parts: list[pd.DataFrame] = []
        for year in years:
            dp = store_dir() / "debut" / decision / f"{year}.parquet"
            if dp.is_file():
                deb_parts.append(
                    wrr._read(
                        dp,
                        [*KEYS, "is_debut"],
                        development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
                    )
                )
        if deb_parts:
            deb_all = pd.concat(deb_parts, ignore_index=True)
            deb_all["race_id"] = deb_all["race_id"].astype(str)
            deb_all["deb_f"] = pd.to_numeric(deb_all["is_debut"], errors="coerce").fillna(0.0)
            deb_share_map = deb_all.groupby("race_id", sort=False)["deb_f"].mean().to_dict()
        else:
            deb_share_map = {}

        # Flow alignment (`delta_ln_q` with decision-horizon sign as in #1364)
        d_sign = -1.0 if decision == "T-3" else 1.0
        if decision == "T-3":
            mkt_parts: list[pd.DataFrame] = []
            for year in years:
                mp = store_dir() / "market" / "T-3" / f"{year}.parquet"
                if mp.is_file():
                    mkt_parts.append(
                        wrr._read(
                            mp,
                            [*KEYS, "win_ln_share_t10", "win_ln_share_t3"],
                            development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
                        )
                    )
            if mkt_parts:
                mkt_all = pd.concat(mkt_parts, ignore_index=True)
                mkt_all["race_id"] = mkt_all["race_id"].astype(str)
                mkt_all["horse_id"] = mkt_all["horse_id"].astype(str)
                mkt_all["mv"] = pd.to_numeric(mkt_all["win_ln_share_t3"], errors="coerce").to_numpy(
                    float
                ) - pd.to_numeric(mkt_all["win_ln_share_t10"], errors="coerce").to_numpy(float)
                mv_map = mkt_all.drop_duplicates(list(KEYS)).set_index(list(KEYS))["mv"].to_dict()
                c_df["delta_ln_q"] = sdr._aggregate_runner_metric_to_tickets(c_df, mv_map, u_map)
        raw_dlnq = (
            pd.to_numeric(c_df["delta_ln_q"], errors="coerce").to_numpy(dtype=float)
            if "delta_ln_q" in c_df.columns
            else np.zeros(len(c_df), dtype=float)
        )
        c_df["flow_align"] = np.where(np.isfinite(raw_dlnq), d_sign * raw_dlnq, 0.0)

        # 0b pair_final_odds causal join (`o_plug_pair`, `payout_rate_race`, `sigma_drift`, `kappa`)
        pfo_df = _load_optional_pair_final_odds(base_models, decision, quarters, dev_races)
        if not pfo_df.empty:
            c_df = c_df.merge(
                pfo_df, on=["race_id", "pool", "ticket_key"], how="left", suffixes=("", "_pfo")
            )

        n_c = len(c_df)
        hit_arr = np.zeros(n_c, dtype=bool)
        div_arr = np.full(n_c, np.nan, dtype=float)
        st_arr = np.ones(n_c, dtype=bool)
        ref_arr = np.zeros(n_c, dtype=bool)
        pyen_arr = np.full(n_c, np.nan, dtype=float)
        vh_arr = np.full(n_c, np.nan, dtype=float)
        prate_arr = np.full(n_c, np.nan, dtype=float)
        subreg_arr: list[str] = []
        fclass_arr: list[str] = []
        wt_arr: list[str] = []
        filly_arr = np.zeros(n_c, dtype=float)
        rno_arr: list[str] = []
        ven_arr: list[str] = []
        fld_arr: list[str] = []
        jump_arr = np.zeros(n_c, dtype=bool)

        pfo_pr_col = (
            pd.to_numeric(c_df["payout_rate_race"], errors="coerce").to_numpy(dtype=float)
            if "payout_rate_race" in c_df.columns
            else np.full(n_c, np.nan, dtype=float)
        )

        for i, (rid, q_str, pool, tk, h_str) in enumerate(
            zip(
                c_df["race_id"],
                c_df["quarter"].astype(str),
                c_df["pool"],
                c_df["ticket_key"],
                c_df["horse_ids"].astype(str),
                strict=True,
            )
        ):
            ct = tier_map.get(rid, "allowance_conditions")
            sf = surf_map.get(rid, "dirt")
            rc_s = rc_map.get(rid, "")
            rcr_s = rc_raw_map.get(rid, "")
            d_sh = float(deb_share_map.get(rid, 0.0))

            subreg_arr.append(sd.classify_sub_regime(rc_s or rcr_s, sf, d_sh))
            fclass_arr.append(rmc.classify_fine_class(rc_s, rcr_s))
            wt_arr.append(wt_map.get(rid, "set"))
            filly_arr[i] = filly_map.get(rid, 0.0)
            rno_arr.append(rmc.classify_rno_band(rno_map.get(rid, 6)))
            ven_arr.append(rmc.classify_venue_tier(ven_map.get(rid, "TOK")))
            fld_arr.append(rmc.classify_field_band(fsz_map.get(rid, 14)))
            jump_arr[i] = sf == "jump"
            vh_arr[i] = vhat_lookup.get((q_str, pool, ct), sdr.DEFAULT_POOL_DEPTH_FALLBACK[pool])
            pyen_arr[i] = float(pool_yen_maps.get(pool, {}).get(rid, np.nan))
            prate_arr[i] = (
                float(pfo_pr_col[i])
                if np.isfinite(pfo_pr_col[i]) and pfo_pr_col[i] > 0.0
                else _race_payout_rate(rid, pool)
            )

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
                w_py = float(waku_pool_map.get(rid, np.nan))
                if np.isfinite(w_py) and w_py > 0.0:
                    pyen_arr[i] = w_py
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

        ev_r = pd.to_numeric(c_df["ev_raw"], errors="coerce").to_numpy(dtype=float)
        sd_t = pd.to_numeric(c_df["sd_ticket"], errors="coerce").to_numpy(dtype=float)
        odds_fallback = np.maximum(
            1.1,
            (np.square(sd_t) + np.square(ev_r)) / np.maximum(ev_r, 0.05),
        )
        if "o_plug_pair" in c_df.columns:
            o_plug = pd.to_numeric(c_df["o_plug_pair"], errors="coerce").to_numpy(dtype=float)
            c_df["odds_eff_d"] = np.where(
                np.isfinite(o_plug) & (o_plug >= 1.1), o_plug, odds_fallback
            )
        else:
            c_df["odds_eff_d"] = odds_fallback

        if "sigma_drift" not in c_df.columns:
            c_df["sigma_drift"] = 0.05
        else:
            sd_d = pd.to_numeric(c_df["sigma_drift"], errors="coerce").to_numpy(dtype=float)
            c_df["sigma_drift"] = np.where(np.isfinite(sd_d) & (sd_d >= 0.0), sd_d, 0.05)

        if "kappa_pair_oof" not in c_df.columns:
            c_df["kappa_pair_oof"] = 0.0
        else:
            kp = pd.to_numeric(c_df["kappa_pair_oof"], errors="coerce").to_numpy(dtype=float)
            c_df["kappa_pair_oof"] = np.where(np.isfinite(kp), kp, 0.0)

        c_df["sub_regime"] = subreg_arr
        c_df["fine_class"] = fclass_arr
        c_df["weight_type"] = wt_arr
        c_df["is_filly_only"] = filly_arr
        c_df["rno_band"] = rno_arr
        c_df["venue_tier"] = ven_arr
        c_df["field_band"] = fld_arr
        c_df["payout_rate_race"] = prate_arr
        c_df["v_hat_pool"] = vh_arr
        c_df["pool_yen"] = pyen_arr
        c_df["hit"] = hit_arr
        c_df["dividend"] = div_arr
        c_df["starter"] = st_arr
        c_df["refunded"] = ref_arr
        c_df["is_jump"] = jump_arr
        c_df["floor_bound"] = False

        lft.validate_locked_pools(c_df)
        mr.verify_causal_inputs(c_df)
        cands_out[decision] = c_df

    return cands_out


def render_report(
    result: rmc.RegimeMetaCalibratorResult,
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
        f"# Continuous 2D odds-band & fine-regime EB EV meta-calibrator (Japan, #{rmc.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates continuous 2D "
        "monotone `(EV_raw, odds_band)` and fine-regime Empirical-Bayes ridge EV meta-calibration "
        "with analytical posterior epistemic SE (`se_meta_est`) and unified `R_lcb > 1.0 & "
        "conf_dml > 0` gating across the locked 4-pool universe (`WIN`, `PLACE`, "
        "`BRACKET_QUINELLA` with `¥1,000` capacity dilution, `QUINELLA`). Nothing is adopted "
        "(D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM vs break-even)",
        "",
        markdown_table(spa_row),
        "",
        "## Unified LCB gate returns across architectures & kappa_lcb (¥100)",
        "",
        markdown_table(result.returns),
        "",
        "## WIN odds-band rescue diagnostics (`lt6x`, `6_15x`, `15_30x`, `ge30x`)",
        "",
        markdown_table(result.win_rescue_diagnostics),
        "",
        "## Bleed-reduction & fine-regime diagnostics (`ge30x`, `handicap`, `G1_G3`, "
        "`filly_only`, `OP_L`, `R12`)",
        "",
        markdown_table(result.bleed_reduction_diagnostics),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str,
    git_sha: str,
    builds: dict[str, str],
    spec: Mapping[str, Any],
    sources: Sequence[str],
) -> list[RunRecord]:
    scored_qs = [str(q) for q in spec["scored_quarters"]]
    fold_scheme = (
        f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}"
        if scored_qs
        else "expanding_quarterly"
    )
    v_specs = rmc.all_variant_specs(
        architectures=spec.get("architectures", rmc.ARCHITECTURES),
        kappa_lcb_grid=spec.get("kappa_lcb_grid", rmc.DEFAULT_KAPPA_LCB),
    )
    return [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=str(spec["family_id"]),
            variant=rmc.variant_name(arch, k),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(sources),
            fold_scheme=fold_scheme,
            components={
                "model": "regime_meta_calibrator",
                "architecture": arch,
            },
            params=rmc.record_params(spec, architecture=arch, kappa_lcb=k),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for arch, k in v_specs
    ]


def run_study(
    *,
    out_dir: Path | None = None,
    export_root: Path | None = None,
    registry: Registry | None = None,
    spec: Mapping[str, Any] | None = None,
    load: Callable[[dict[str, Any]], Mapping[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Execute #1370 end-to-end: repo-boundary checks, family freeze, OOF meta-calibration,
    SPA/StepM scoring, failed-to-scored family_size parity, causal parquet export, and private
    report writing."""
    target_out = (
        (paths.reports_dir() / "regime-meta-calibrator") if out_dir is None else Path(out_dir)
    )
    target_exp = (
        (paths.data_dir() / "features" / "japan" / "models" / "regime_meta_calibrator")
        if export_root is None
        else Path(export_root)
    )
    repo_r = env.repo_root()
    if is_inside(target_out, repo_r):
        raise LicensedOutputInRepo(f"refusing to write licensed report inside repo: {target_out}")
    safe_exp = paths.outside_repo(target_exp, what="export_root")

    reg = default_registry(COUNTRY) if registry is None else registry
    spec_dict = dict(study_spec() if spec is None else spec)
    sources = tuple(spec_dict.get("sources", SOURCES))
    fam_id = str(spec_dict["family_id"])
    git_sha = _git_sha()
    spec_hash = reg.freeze_family(fam_id, spec_dict)
    builds = _frame_builds(spec_dict, registry=reg) if load is None else {}

    try:
        if load is None:
            candidates = load_meta_calibrator_candidates(spec_dict, registry=reg, log=log)
        else:
            candidates = load(spec_dict)

        result = rmc.score_study(
            candidates,
            spec=spec_dict,
            registry=reg,
            git_sha=git_sha,
            sources=sources,
            data_builds=builds,
            log=log,
        )
    except Exception as exc:
        reg.append_many(
            _failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec_dict, sources)
        )
        raise

    rmc.export_enriched_oof(
        result.enriched_by_decision,
        quarters=[str(q) for q in spec_dict["scored_quarters"]],
        export_root=safe_exp,
    )

    stem = f"{fam_id}-{spec_hash[:16]}"
    target_out.mkdir(parents=True, exist_ok=True)
    about = {
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec_dict["hypothesis_id"]),
        "recommended": f"`{result.recommended['variant']}`",
        "export_root": f"`{safe_exp}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report_path = write_report(
        target_out / f"{stem}.md",
        render_report(result, spec_dict, about),
        sources=sources,
    )
    result.returns.to_parquet(target_out / f"{stem}-returns.parquet", index=False)
    result.win_rescue_diagnostics.to_parquet(target_out / f"{stem}-win-rescue.parquet", index=False)
    result.bleed_reduction_diagnostics.to_parquet(
        target_out / f"{stem}-bleed-reduction.parquet", index=False
    )
    write_report(
        target_out / f"{stem}-spa-stepm.json",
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
        sources=sources,
    )
    return RunOutcome(spec_hash=spec_hash, report_path=report_path, export_root=safe_exp)


def regime_meta_calibrator_command(
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Private report output directory outside the repository."),
    ] = None,
    export_root: Annotated[
        Path | None,
        typer.Option("--export-root", help="Causal OOF export root outside the repository."),
    ] = None,
) -> None:
    """Run #1370: Continuous 2D odds-band & fine-regime Empirical-Bayes EV meta-calibrator."""
    outcome = run_study(
        out_dir=out_dir,
        export_root=export_root,
        registry=default_registry(COUNTRY),
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": rmc.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "export_root": str(outcome.export_root),
            },
            indent=2,
        )
    )
