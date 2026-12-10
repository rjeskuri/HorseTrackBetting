"""Real runner, 4-pool OOF depth/conviction enrichment export, and CLI for #1364.

Consumes `#1359`'s causal per-quarter post-calibrated `(EV_cal, SD_ticket, conf_dml)` candidate
exports across the locked 4-pool set (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`; `WIDE`,
`TRIO`, and `FORECAST` excluded), `#1307`'s decision-time runner ordering `(u, gamma_2, gamma_3)`
and Ridge-vs-GBM OOF margins `(ridge13, depth3_native_nan)`, and decision-time `debut` / `market`
feature-store parquets across `2021Q4..2026Q3`. Scores the compact 12-variant sub-regime &
within-pool dutching family with Hansen's SPA and Romano-Wolf StepM, and exports causal enriched
candidate parquets (`ev_post`, `se_est`, `conviction_tier`, `sub_regime`, `cell_shrunk_ret_oof`,
`v_hat_pool`, `odds_eff_d`) for `#1365`'s dynamic `¥100–¥10,000` staking optimizer.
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

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
BOOTSTRAP_SEED = 1364

POOL_YEN_COLS = {
    "WIN": "y_pool_yen_win",
    "PLACE": "y_pool_yen_place",
    "BRACKET_QUINELLA": "y_pool_yen_bracket_quinella",
    "QUINELLA": "y_pool_yen_quinella",
}
DEFAULT_POOL_DEPTH_FALLBACK = {
    "WIN": 180_000_000.0,
    "PLACE": 150_000_000.0,
    "QUINELLA": 60_000_000.0,
    "BRACKET_QUINELLA": 10_000_000.0,
}


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    export_root: Path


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
        for key in ("ev_cal_family", "pl_family_id"):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                builds[f"upstream:{fam}"] = f"{fam}@{h[:16] if h else 'unfrozen'}"
    return builds


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    ev_cal_family: str = "japan-ev-calibration-dml-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
) -> dict[str, Any]:
    qs = tuple(wrr.scored_quarters()[3:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return sd.build_spec(
        quarters=qs,
        pools=sd.LOCKED_POOLS,
        margins=sd.DEFAULT_MARGINS,
        lambda_var=sd.DEFAULT_LAMBDA_VAR,
        utility_margin_ratio=sd.DEFAULT_UTILITY_MARGIN_RATIO,
        max_tickets=sd.DEFAULT_MAX_TICKETS,
        cell_prior_weight=sd.DEFAULT_CELL_PRIOR_WEIGHT,
        cell_prior_mean=sd.DEFAULT_CELL_PRIOR_MEAN,
        post_prior_weight=sd.DEFAULT_POST_PRIOR_WEIGHT,
        bootstrap=boot,
        upstream_ref={
            "ev_cal_family": ev_cal_family,
            "pl_family_id": pl_family_id,
            "pl_ordering": pl_ordering or "chosen",
        },
    ) | {"sources": list(SOURCES)}


def _fit_4pool_depths_oof(
    race_pools: pd.DataFrame,
    *,
    quarters: Sequence[str],
    depth_quantile: float = 0.25,
) -> dict[tuple[str, str, str], float]:
    """Fit strictly prior-quarter (`< q`) p25 pool depth `V_hat(quarter, pool, class_tier)` across
    all 4 locked pools (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`)."""
    out: dict[tuple[str, str, str], float] = {}
    q_arr = race_pools["quarter"].astype(str).to_numpy()
    t_arr = race_pools["class_tier"].astype(str).to_numpy()
    tiers = ("newcomer_maiden", "allowance_conditions", "open_graded")

    for q in sorted({str(x) for x in quarters}):
        pri = q_arr < q
        for pool, col in POOL_YEN_COLS.items():
            vals_all = (
                pd.to_numeric(race_pools[col], errors="coerce").to_numpy(dtype=float)
                if col in race_pools.columns
                else np.full(len(race_pools), np.nan, dtype=float)
            )
            ok_p = pri & np.isfinite(vals_all) & (vals_all > 0.0)
            pool_fb = (
                float(np.quantile(vals_all[ok_p], depth_quantile))
                if int(ok_p.sum()) >= 10
                else DEFAULT_POOL_DEPTH_FALLBACK[pool]
            )
            for tier in tiers:
                ok_t = ok_p & (t_arr == tier)
                v_hat = (
                    float(np.quantile(vals_all[ok_t], depth_quantile))
                    if int(ok_t.sum()) >= 10
                    else pool_fb
                )
                out[(q, pool, tier)] = max(v_hat, 100_000.0)
    return out


def _aggregate_runner_metric_to_tickets(
    c_df: pd.DataFrame,
    runner_val_map: Mapping[tuple[str, str], float],
    runner_u_map: Mapping[tuple[str, str], float],
) -> np.ndarray:
    """Aggregate a per-runner scalar onto single-runner (`WIN`, `PLACE`), pair (`QUINELLA`), and
    softmax-`u`-weighted active bracket (`BRACKET_QUINELLA`) tickets."""
    out = np.zeros(len(c_df), dtype=float)
    for idx, (rid, pool, h_str) in enumerate(
        zip(
            c_df["race_id"].astype(str),
            c_df["pool"].astype(str),
            c_df["horse_ids"].astype(str),
            strict=True,
        )
    ):
        hs = [h for h in h_str.split("|") if h]
        entries: list[tuple[float, float]] = []
        for h in hs:
            v = runner_val_map.get((rid, h), np.nan)
            if np.isfinite(v):
                u_v = runner_u_map.get((rid, h), 0.0)
                w_v = float(np.exp(np.clip(u_v, -15.0, 15.0))) if np.isfinite(u_v) else 1.0
                entries.append((float(v), w_v))
        if not entries:
            continue
        if pool == "BRACKET_QUINELLA" and len(entries) >= 2:
            w_sum = sum(e[1] for e in entries)
            out[idx] = (
                sum(e[0] * e[1] for e in entries) / w_sum
                if w_sum > 0.0
                else float(np.mean([e[0] for e in entries]))
            )
        else:
            out[idx] = float(np.mean([e[0] for e in entries]))
    return out


def _load_candidates_and_orderings(
    spec: Mapping[str, Any],
    *,
    pl_ordering: str,
    registry: Registry | None,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load `#1359` calibrated candidates, `#1307` ordering + Ridge/GBM OOF margin agreement,
    `debut`/`market` feature-store signals, 4-pool `V_hat`, and JRA-VAN settlement columns."""
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    up = spec.get("upstream_ref") or {}
    ev_cal_family = str(up.get("ev_cal_family", "japan-ev-calibration-dml-v1"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))
    base_models = paths.data_dir() / "features" / "japan" / "models"
    years = sorted({int(q[:4]) for q in quarters})

    run_parts, yp_parts = [], []
    rc_map: dict[str, str] = {}
    surf_map: dict[str, str] = {}
    tier_map: dict[str, str] = {}

    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_path).names)
        opt_cols = [
            c
            for c in ("jurisdiction", "bracket", "race_class", "surface", "race_date")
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

        r_dedup = runs.drop_duplicates("race_id")
        if "race_class" in r_dedup.columns:
            for rid, rc in zip(r_dedup["race_id"], r_dedup["race_class"], strict=True):
                rc_s = "" if pd.isna(rc) else str(rc)
                rc_map[str(rid)] = rc_s
                tier_map[str(rid)] = _classify_tier(rc_s)
        if "surface" in r_dedup.columns:
            for rid, sf in zip(r_dedup["race_id"], r_dedup["surface"], strict=True):
                surf_map[str(rid)] = "dirt" if pd.isna(sf) else str(sf).strip().lower()

        if "race_class" not in r_dedup.columns or "surface" not in r_dedup.columns:
            card_path = frame_dir() / "runners" / "card" / f"{year:04d}.parquet"
            if card_path.is_file():
                c_names = set(pq.read_schema(card_path).names)
                c_cols = ["race_id", *(c for c in ("race_class", "surface") if c in c_names)]
                card = (
                    pq.read_table(
                        card_path,
                        columns=c_cols,
                        filters=[("race_id", "in", races)],
                    )
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                for row in card.itertuples(index=False):
                    r_s = str(row.race_id)
                    if r_s not in rc_map and hasattr(row, "race_class"):
                        rc_v = "" if pd.isna(row.race_class) else str(row.race_class)
                        rc_map[r_s] = rc_v
                        tier_map[r_s] = _classify_tier(rc_v)
                    if r_s not in surf_map and hasattr(row, "surface"):
                        surf_map[r_s] = (
                            "dirt" if pd.isna(row.surface) else str(row.surface).strip().lower()
                        )

        run_parts.append(runs)
        yp_path = frame_dir() / "runners" / "y_price" / f"{year}.parquet"
        yp_schema = set(ds.dataset(yp_path).schema.names)
        yp_cols = [
            *KEYS,
            "y_win_dividend",
            "y_place_dividend",
            *(c for c in ("y_win_refund", "y_place_refund") if c in yp_schema),
            *(c for c in POOL_YEN_COLS.values() if c in yp_schema),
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
    card_runners = meta[["race_id", "horse_id", "hno_i", "brk_i"]].drop_duplicates(list(KEYS))
    card_runners = card_runners.rename(columns={"hno_i": "horse_no", "brk_i": "bracket"})

    # Race-level pool totals + quarter labels across 2021Q1..2026Q3 for strictly `< q` V_hat
    race_dates = runs_all.drop_duplicates("race_id")[["race_id", "race_date"]].copy()
    rd_ts = pd.to_datetime(race_dates["race_date"])
    race_dates["quarter"] = [
        f"{y}Q{q}" for y, q in zip(rd_ts.dt.year, rd_ts.dt.quarter, strict=True)
    ]
    race_dates["class_tier"] = [
        tier_map.get(str(r), "allowance_conditions") for r in race_dates["race_id"]
    ]
    race_yp = yp_all.drop_duplicates("race_id").merge(race_dates, on="race_id", how="inner")
    flat_race_yp = race_yp[
        [surf_map.get(str(r), "dirt") != "jump" for r in race_yp["race_id"]]
    ].reset_index(drop=True)
    vhat_lookup = _fit_4pool_depths_oof(flat_race_yp, quarters=quarters)

    pool_yen_maps: dict[str, dict[str, float]] = {}
    for pool, col in POOL_YEN_COLS.items():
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

    cands_out: dict[str, pd.DataFrame] = {}
    ords_out: dict[str, pd.DataFrame] = {}

    for decision in ("T-3", "BET"):
        say(
            f"[#1364] loading #1359 candidates, #1307 Ridge/GBM margins & debut store at {decision}"
        )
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
        c_df = c_df[c_df["race_id"].isin(dev_races)].reset_index(drop=True)

        pl_runners = eer._load_ordering_runners(
            decision,
            model_root=base_models / "gbm_softmax",
            family_id=pl_family_id,
            ordering=pl_ordering,
            quarters=quarters,
            registry=registry,
        )
        pl_runners = pl_runners[pl_runners["race_id"].isin(dev_races)].merge(
            card_runners, on=list(KEYS), how="inner", validate="one_to_one"
        )
        ords_out[decision] = pl_runners
        u_map = pl_runners.set_index(list(KEYS))["u"].to_dict() if not pl_runners.empty else {}

        # Decision-time debut share across priced runners from debut store (fail-closed)
        deb_parts: list[pd.DataFrame] = []
        for year in years:
            dp = store_dir() / "debut" / decision / f"{year}.parquet"
            if not dp.is_file():
                raise FileNotFoundError(f"missing required debut feature store parquet: {dp}")
            deb_parts.append(
                wrr._read(
                    dp,
                    [*KEYS, "is_debut"],
                    development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
                )
            )
        deb_all = pd.concat(deb_parts, ignore_index=True)
        deb_all["race_id"] = deb_all["race_id"].astype(str)
        deb_all["horse_id"] = deb_all["horse_id"].astype(str)
        priced_deb = pl_runners[["race_id", "horse_id", "u"]].merge(
            deb_all, on=list(KEYS), how="left"
        )
        priced_deb = priced_deb[np.isfinite(pd.to_numeric(priced_deb["u"], errors="coerce"))]
        priced_deb["deb_f"] = pd.to_numeric(priced_deb["is_debut"], errors="coerce").fillna(0.0)
        deb_share_map = priced_deb.groupby("race_id", sort=False)["deb_f"].mean().to_dict()

        # Ridge13 vs depth3_native_nan OOF margin agreement `min(f_ridge, f_gbm)` (fail-closed)
        pl_base = eer._resolve_ordering_base(
            decision, base_models / "gbm_softmax", pl_family_id, registry=registry
        )
        ag_parts: list[pd.DataFrame] = []
        for q in quarters:
            rf = pl_base / q / "ridge13-predictions.parquet"
            gf = pl_base / q / "depth3_native_nan-predictions.parquet"
            if not rf.is_file() or not gf.is_file():
                raise FileNotFoundError(
                    f"missing required #1307 member predictions in {pl_base / q}: "
                    f"ridge={rf.is_file()}, gbm={gf.is_file()}"
                )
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
        ag_all = pd.concat(ag_parts, ignore_index=True)
        ag_all["race_id"] = ag_all["race_id"].astype(str)
        ag_all["horse_id"] = ag_all["horse_id"].astype(str)
        ag_map = ag_all.drop_duplicates(list(KEYS)).set_index(list(KEYS))["ag"].to_dict()
        c_df["agree_score"] = _aggregate_runner_metric_to_tickets(c_df, ag_map, u_map)

        # At T-3, populate pre-T-3 (T-10 -> T-3) log-share move from market store (fail-closed)
        if decision == "T-3":
            mkt_parts: list[pd.DataFrame] = []
            for year in years:
                mp = store_dir() / "market" / "T-3" / f"{year}.parquet"
                if not mp.is_file():
                    raise FileNotFoundError(f"missing required market T-3 store parquet: {mp}")
                mkt_parts.append(
                    wrr._read(
                        mp,
                        [*KEYS, "win_ln_share_t10", "win_ln_share_t3"],
                        development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
                    )
                )
            mkt_all = pd.concat(mkt_parts, ignore_index=True)
            mkt_all["race_id"] = mkt_all["race_id"].astype(str)
            mkt_all["horse_id"] = mkt_all["horse_id"].astype(str)
            mkt_all["mv"] = pd.to_numeric(mkt_all["win_ln_share_t3"], errors="coerce").to_numpy(
                float
            ) - pd.to_numeric(mkt_all["win_ln_share_t10"], errors="coerce").to_numpy(float)
            mv_map = mkt_all.drop_duplicates(list(KEYS)).set_index(list(KEYS))["mv"].to_dict()
            c_df["delta_ln_q"] = _aggregate_runner_metric_to_tickets(c_df, mv_map, u_map)

        n_c = len(c_df)
        hit_arr = np.zeros(n_c, dtype=bool)
        div_arr = np.full(n_c, np.nan, dtype=float)
        st_arr = np.ones(n_c, dtype=bool)
        ref_arr = np.zeros(n_c, dtype=bool)
        pyen_arr = np.full(n_c, np.nan, dtype=float)
        vh_arr = np.full(n_c, np.nan, dtype=float)
        tiers_arr: list[str] = []
        surfs_arr: list[str] = []
        subreg_arr: list[str] = []
        jump_arr = np.zeros(n_c, dtype=bool)

        for i, (rid, q_str, pool, tk, h_str) in enumerate(
            zip(
                c_df["race_id"].astype(str),
                c_df["quarter"].astype(str),
                c_df["pool"].astype(str),
                c_df["ticket_key"].astype(str),
                c_df["horse_ids"].astype(str),
                strict=True,
            )
        ):
            ct = tier_map.get(rid, "allowance_conditions")
            sf = surf_map.get(rid, "dirt")
            rc_s = rc_map.get(rid, "")
            d_sh = float(deb_share_map.get(rid, 0.0))
            tiers_arr.append(ct)
            surfs_arr.append("turf" if "turf" in sf else "dirt")
            subreg_arr.append(sd.classify_sub_regime(rc_s, sf, d_sh))
            jump_arr[i] = sf == "jump"
            vh_arr[i] = vhat_lookup.get((q_str, pool, ct), DEFAULT_POOL_DEPTH_FALLBACK[pool])
            pyen_arr[i] = float(pool_yen_maps.get(pool, {}).get(rid, np.nan))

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

        ev_r = c_df["ev_raw"].to_numpy(dtype=float)
        sd_t = c_df["sd_ticket"].to_numpy(dtype=float)
        c_df["class_tier"] = tiers_arr
        c_df["surface"] = surfs_arr
        c_df["sub_regime"] = subreg_arr
        c_df["odds_eff_d"] = np.maximum(
            1.1,
            (np.square(sd_t) + np.square(ev_r)) / np.maximum(ev_r, 0.05),
        )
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

    return cands_out, ords_out


def render_report(
    result: sd.SubregimeDutchingResult,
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
        f"# Conviction tiers, Newcomer/Maiden sub-regime gating & Sigma_race dutching "
        f"(Japan, #{sd.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Grades continuous model "
        "conviction across `neg_dml`, `low`, `medium`, and `high` tiers, decomposes "
        "`newcomer_maiden` into `newcomer_0start`, `maiden_high_debut`, and `maiden_experienced` "
        "by surface with strictly prior-quarter (`< k`) Empirical-Bayes proven-cell gating, and "
        "evaluates within-pool multi-betting (dutching up to 3 WIN or multi-ticket overlays per "
        "race) under exact top-3 covariance Sigma_race across the locked 4-pool universe. "
        "Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM vs break-even)",
        "",
        markdown_table(spa_row),
        "",
        "## Router returns across sub-regime gates, within-pool dutching modes & margins (¥100)",
        "",
        markdown_table(result.returns),
        "",
        "## Conviction tier diagnostic on EV_cal >= 1.03 overlays (mid-90s vs strong picks)",
        "",
        markdown_table(result.conviction_diagnostics),
        "",
        "## Fine Newcomer / Maiden / Class x Surface sub-regime diagnostic (DML+ overlays)",
        "",
        markdown_table(result.subregime_diagnostics),
        "",
        "## Within-pool dutching & multi-pool pattern breakdown (2xWIN, 3xWIN, etc.)",
        "",
        markdown_table(result.dutching_mix),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str, git_sha: str, builds: dict[str, str], spec: Mapping[str, Any]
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
            variant=sd.variant_name(cg, pm, m),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={
                "model": "subregime_dutching",
                "cell_gate": cg,
                "pool_mode": pm,
            },
            params=sd.record_params(spec, cell_gate=cg, pool_mode=pm, margin=m),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for cg, pm, m in sd.all_variant_specs(margins=[float(x) for x in spec["margins"]])
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    ev_cal_family: str = "japan-ev-calibration-dml-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]]
    | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    if spec is None:
        spec = study_spec(
            ev_cal_family=ev_cal_family,
            pl_family_id=pl_family_id,
            pl_ordering=pl_ordering,
        )
    fam_id = str(spec["family_id"])
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(fam_id, spec)
    stem = f"{fam_id}-{spec_hash[:16]}"
    builds: dict[str, str] = {}
    up = spec.get("upstream_ref") or {}
    resolved_ordering = pl_ordering or str(up.get("pl_ordering", "chosen"))
    export_root = out_dir / "models" / "subregime_dutching"

    try:
        if load is None:
            export_root = paths.data_dir() / "features" / "japan" / "models" / "subregime_dutching"
            builds = _frame_builds(spec, registry=registry)
            if resolved_ordering == "chosen":
                resolved_ordering = resolve_chosen_ordering(
                    str(up.get("pl_family_id", pl_family_id)), registry=registry
                )
            candidates, orderings = _load_candidates_and_orderings(
                spec,
                pl_ordering=resolved_ordering,
                registry=registry,
                log=log,
            )
        else:
            candidates, orderings = load(spec)

        result = sd.score_study(
            candidates,
            orderings,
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

    sd.export_enriched_oof(
        result.enriched_by_decision,
        quarters=[str(q) for q in spec["quarters"]],
        export_root=export_root,
        stem=stem,
    )

    folder = out_dir / "subregime-dutching"
    about = {
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec["hypothesis_id"]),
        "resolved_ordering": f"`{resolved_ordering}`",
        "recommended": f"`{result.recommended['variant']}`",
        "export_root": f"`{export_root}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.conviction_diagnostics.to_parquet(folder / f"{stem}-conviction.parquet", index=False)
    result.subregime_diagnostics.to_parquet(folder / f"{stem}-subregimes.parquet", index=False)
    result.dutching_mix.to_parquet(folder / f"{stem}-dutching-mix.parquet", index=False)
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
        export_root=export_root,
    )


def subregime_dutching_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    ev_cal_family: Annotated[
        str, typer.Option("--ev-cal-family", help="#1359 OOF EV calibration & DML family id.")
    ] = "japan-ev-calibration-dml-v1",
    pl_family_id: Annotated[
        str, typer.Option("--pl-family-id", help="#1307 Plackett-Luce ordering family id.")
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str | None,
        typer.Option("--pl-ordering", help="Optional #1307 ordering; resolved at runtime."),
    ] = None,
) -> None:
    """Run #1364: Conviction tiers, Newcomer/Maiden sub-regime OOF gating & Sigma_race dutching."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        ev_cal_family=ev_cal_family,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": sd.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "export_root": str(outcome.export_root),
            },
            indent=2,
        )
    )
