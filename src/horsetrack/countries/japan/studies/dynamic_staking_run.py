"""Real runner, live Saturday playbook refresh, variable-stake paper replay, and CLI for #1365.

Consumes `#1364`'s causal per-quarter enriched OOF candidate parquets (`ev_cal`, `ev_post`,
`se_est`, `conviction_tier`, `sub_regime`, `cell_shrunk_ret_oof`, `v_hat_pool`, `odds_eff_d`,
`sd_ticket`) across the locked 4-pool universe (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`;
`WIDE`, `TRIO`, and `FORECAST` strictly excluded) together with `#1307`'s decision-time runner
ordering strengths `(u, gamma_2, gamma_3)` and real 4-pool JRA-VAN pool sizes & dividends across
`2021Q4..2026Q3`. Scores the frozen 12-variant dynamic staking family (`¥100` to `¥10,000` in
`¥100` JRA units) with D7 meeting bootstrap, Hansen's SPA, and Romano-Wolf StepM (`FWER = 0.05`),
refreshes `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/`, and writes a
settled development-day variable-stake paper replay.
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
from horsetrack.countries.japan.studies import dynamic_staking as dst
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import subregime_dutching_run as sdr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
BOOTSTRAP_SEED = 1365
LIVE_BUNDLE_NAME = "2026-12-12-playbook"


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    live_spec_path: Path
    live_bundle_dir: Path | None
    paper_replay_path: Path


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
        for key in ("subregime_family", "ev_cal_family", "pl_family_id"):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                builds[f"upstream:{fam}"] = f"{fam}@{h[:16] if h else 'unfrozen'}"
    return builds


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    subregime_family: str = "japan-subregime-dutching-v1",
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
    return dst.build_spec(
        quarters=qs,
        pools=dst.LOCKED_POOLS,
        policies=dst.POLICIES,
        kappa_lcbs=dst.DEFAULT_KAPPA_LCBS,
        min_stake_yen=dst.MIN_STAKE_YEN,
        max_stake_yen=dst.MAX_STAKE_YEN,
        stake_step_yen=dst.STAKE_STEP_YEN,
        base_margin=dst.DEFAULT_BASE_MARGIN,
        max_tickets=dst.DEFAULT_MAX_TICKETS,
        max_win_dutch=dst.DEFAULT_MAX_WIN_DUTCH,
        moderate_risk_scale_yen=dst.MODERATE_RISK_SCALE_YEN,
        aggressive_risk_scale_yen=dst.AGGRESSIVE_RISK_SCALE_YEN,
        cell_prior_weight=dst.DEFAULT_CELL_PRIOR_WEIGHT,
        cell_prior_mean=dst.DEFAULT_CELL_PRIOR_MEAN,
        post_prior_weight=dst.DEFAULT_POST_PRIOR_WEIGHT,
        base_se_precision=dst.DEFAULT_BASE_SE_PRECISION,
        bootstrap=boot,
        upstream_ref={
            "subregime_family": subregime_family,
            "ev_cal_family": ev_cal_family,
            "pl_family_id": pl_family_id,
            "pl_ordering": pl_ordering or "chosen",
        },
    ) | {"sources": list(SOURCES)}


def _load_candidates_and_orderings(
    spec: Mapping[str, Any],
    *,
    pl_ordering: str,
    registry: Registry | None,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load `#1364`'s causal enriched OOF candidates, `#1307`'s decision-time runner ordering
    cards, and real 4-pool JRA-VAN pool sizes & settlement labels (strictly filtered to development
    JRA races with zero holdout days opened)."""
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    up = spec.get("upstream_ref") or {}
    subregime_family = str(up.get("subregime_family", "japan-subregime-dutching-v1"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))
    base_models = paths.data_dir() / "features" / "japan" / "models"
    years = sorted({int(q[:4]) for q in quarters})

    run_parts, yp_parts = [], []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_path).names)
        opt_cols = [c for c in ("jurisdiction", "bracket") if c in r_names]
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

    # 4-pool realized Yen totals for exact stake-dependent dilution across all 4 pools
    pool_yen_maps: dict[str, dict[str, float]] = {p: {} for p in dst.LOCKED_POOLS}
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

    for decision in ("T-3", "BET"):
        say(f"[#1365] loading #1364 enriched candidates & #1307 ordering at {decision}")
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
        # Decision-time priced runner count -> causal k_places (no post-decision scratch leakage)
        fin_u = pl_runners[np.isfinite(pd.to_numeric(pl_runners["u"], errors="coerce"))]
        n_by_race = fin_u.groupby("race_id", sort=False).size().to_dict()
        k_places_by_race = {
            str(r): (3 if int(cnt) >= 8 else (2 if int(cnt) >= 5 else 0))
            for r, cnt in n_by_race.items()
        }
        pl_runners["k_places"] = [k_places_by_race.get(str(r), 3) for r in pl_runners["race_id"]]
        ords_out[decision] = pl_runners

        enr_base = mrr._resolve_export_dir(
            base_models / "subregime_dutching",
            decision,
            family_id=subregime_family,
            registry=registry,
        )
        c_df = pd.concat(
            [pd.read_parquet(enr_base / q / "enriched-candidates.parquet") for q in quarters],
            ignore_index=True,
        )
        c_df["race_id"] = c_df["race_id"].astype(str)
        c_df = c_df[c_df["race_id"].isin(dev_races)].reset_index(drop=True)

        n_c = len(c_df)
        hit_arr = np.zeros(n_c, dtype=bool)
        div_arr = np.full(n_c, np.nan, dtype=float)
        st_arr = np.ones(n_c, dtype=bool)
        ref_arr = np.zeros(n_c, dtype=bool)
        pyen_arr = np.full(n_c, np.nan, dtype=float)
        kpl_arr = np.array(
            [max(1, k_places_by_race.get(str(r), 3)) for r in c_df["race_id"]],
            dtype=int,
        )

        for i, (rid, pool, tk, h_str) in enumerate(
            zip(
                c_df["race_id"].astype(str),
                c_df["pool"].astype(str),
                c_df["ticket_key"].astype(str),
                c_df["horse_ids"].astype(str),
                strict=True,
            )
        ):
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

        c_df["pool_yen"] = pyen_arr
        c_df["k_places"] = kpl_arr
        c_df["hit"] = hit_arr
        c_df["dividend"] = div_arr
        c_df["starter"] = st_arr
        c_df["refunded"] = ref_arr
        c_df["is_jump"] = False
        c_df["floor_bound"] = False
        lft.validate_locked_pools(c_df)
        mr.verify_causal_inputs(c_df)
        cands_out[decision] = c_df

    return cands_out, ords_out


def _build_paper_replay(
    result: dst.DynamicStakingResult,
    *,
    ordering_by_decision: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, str]:
    """Replay the final 3 settled development race days in the scored window for the recommended
    dynamic `¥100–¥10,000` staking variant and the `flat_1000:k0.5` D19 comparator."""
    rec_v = str(result.recommended["variant"])
    target_vs = list(dict.fromkeys([rec_v, dst.variant_name(dst.POLICY_FLAT_1000, 0.5)]))
    ord_lookup = cp.precompute_race_ordering_lookup(ordering_by_decision)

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
        sub["received_yen"] = dst.settle_dynamic_tickets(sub)
        sub = sub.sort_values(
            ["race_date", "race_id", "pass_horizon", "pool", "ticket_key"],
            kind="mergesort",
        )
        kap_v = float(str(v).split(":k")[-1])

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
                ev_p = float(getattr(r_tup, "ev_top_post", getattr(r_tup, "ev_post", r_tup.ev_cal)))
                se_e = float(getattr(r_tup, "se_top_est", getattr(r_tup, "se_est", 0.04)))
                st_y = float(r_tup.stake_yen)
                rc_y = float(r_tup.received_yen)
                rows.append(
                    {
                        "variant": v,
                        "race_date": str(pd.Timestamp(r_tup.race_date).date()),
                        "race_id": str(r_tup.race_id),
                        "pass_horizon": str(r_tup.pass_horizon),
                        "sub_regime": str(r_tup.sub_regime),
                        "combo_pattern": combo_pat,
                        "pool": str(r_tup.pool),
                        "ticket_key": str(r_tup.ticket_key),
                        "conviction_tier": str(r_tup.conviction_tier),
                        "r_lcb": round(ev_p - kap_v * se_e, 4),
                        "top_cell_oof_ret": round(float(r_tup.top_cell_shrunk_ret_oof), 2),
                        "v_hat_pool": round(float(r_tup.v_hat_pool), 0),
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
        "# Settled development-day variable-stake (¥100-¥10,000) paper replay (#1365)",
        "",
        "Private paper-only replay (D19, D21) on the final settled out-of-fold development race "
        "days (zero holdout days opened), settled with exact stake-dependent own-stake dilution "
        "across all 4 locked pools.",
        "",
        "## Replay summary (dynamic ¥100-¥10,000 vs flat ¥1,000 comparator)",
        "",
        markdown_table(summary_rows) if summary_rows else "No replay bets in window.",
        "",
        "## Race-by-race variable-stake ticket ledger (first 120 tickets)",
        "",
        markdown_table(rep_df.head(120)) if not rep_df.empty else "Empty.",
    ]
    return rep_df, "\n".join(md_lines) + "\n"


def _fit_full_dev_live_tables(
    candidates_by_decision: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit full-development (`<= 2026Q3`, evaluated strictly `< '2026Q4'`, zero holdout days)
    top-candidate `(pool, sub_regime)` proven-cell table, `(pool, conviction_tier)` Empirical-Bayes
    multipliers, and 4-pool `V_hat(pool, class_tier)` depth table for Saturday `2026-12-12`."""
    proven_out: dict[str, Any] = {}
    depth_out: dict[str, dict[str, float]] = {p: {} for p in dst.LOCKED_POOLS}

    for dec in ("T-3", "BET"):
        c_df = candidates_by_decision[dec]
        if c_df.empty:
            proven_out[dec] = {"subregimes": {}, "conviction_posteriors": {}}
            continue
        # Evaluate OOF shortlist including synthetic future tag '2026Q4' via prior development rows
        qs_dev = sorted(set(c_df["quarter"].astype(str).unique().tolist()))
        short = dst.prepare_playable_shortlist_oof(c_df, decision=dec, quarters=qs_dev)
        st_ok = (
            short["starter"].to_numpy(bool)
            if "starter" in short.columns
            else np.ones(len(short), dtype=bool)
        )
        rf_ok = (
            ~short["refunded"].fillna(False).to_numpy(bool)
            if "refunded" in short.columns
            else np.ones(len(short), dtype=bool)
        )
        act = st_ok & rf_ok & (short["quarter"].astype(str).to_numpy() < "2026Q4")
        act_df = short.loc[act].copy()
        gross_1 = (
            dst.settle_dynamic_tickets(act_df, stake_yen=100.0, single_ticket_prior=True) / 100.0
            if not act_df.empty and "hit" in act_df.columns and "dividend" in act_df.columns
            else np.ones(len(act_df), dtype=float)
        )
        act_df["_g1"] = gross_1

        sub_tbl: dict[str, Any] = {}
        conv_tbl: dict[str, Any] = {}
        for pool in dst.LOCKED_POOLS:
            p_sub = act_df[act_df["pool"].astype(str) == pool]
            sub_tbl[pool] = {}
            for s_reg, grp in p_sub.groupby("sub_regime", sort=True):
                n_sr = len(grp)
                mean_100 = 100.0 * float(grp["_g1"].mean())
                shrunk = (
                    n_sr * mean_100 + dst.DEFAULT_CELL_PRIOR_WEIGHT * dst.DEFAULT_CELL_PRIOR_MEAN
                ) / (n_sr + dst.DEFAULT_CELL_PRIOR_WEIGHT)
                sub_tbl[pool][str(s_reg)] = {
                    "n_top_prior": int(n_sr),
                    "top_cell_shrunk_ret_oof": round(float(shrunk), 4),
                    "is_proven_gt_100": bool(shrunk > 100.0),
                }

            conv_tbl[pool] = {}
            for t_lbl, grp in p_sub.groupby("conviction_tier", sort=True):
                n_t = len(grp)
                sum_g = float(grp["_g1"].sum())
                sum_e = float(grp["ev_cal"].sum())
                eta = float(
                    np.clip(
                        (sum_g + dst.DEFAULT_POST_PRIOR_WEIGHT)
                        / (sum_e + dst.DEFAULT_POST_PRIOR_WEIGHT),
                        0.50,
                        1.35,
                    )
                )
                conv_tbl[pool][str(t_lbl)] = {
                    "n_top_prior": int(n_t),
                    "eta_multiplier": round(eta, 6),
                    "se_denom": round(float(np.sqrt(dst.DEFAULT_BASE_SE_PRECISION + 2.0 * n_t)), 4),
                }
        proven_out[dec] = {"subregimes": sub_tbl, "conviction_posteriors": conv_tbl}

        # Extract p25 pool depths across development rows for live Saturday capacity lookup
        for pool in dst.LOCKED_POOLS:
            p_all = c_df[c_df["pool"].astype(str) == pool]
            if p_all.empty:
                continue
            r_dedup = p_all.drop_duplicates("race_id")
            v_col = "pool_yen" if "pool_yen" in r_dedup.columns else "v_hat_pool"
            for tier, t_grp in r_dedup.groupby("class_tier", sort=True):
                vals = pd.to_numeric(t_grp[v_col], errors="coerce").to_numpy(float)
                vals = vals[np.isfinite(vals) & (vals > 0.0)]
                if len(vals) == 0 and "v_hat_pool" in t_grp.columns:
                    vals = pd.to_numeric(t_grp["v_hat_pool"], errors="coerce").to_numpy(float)
                    vals = vals[np.isfinite(vals) & (vals > 0.0)]
                if len(vals) > 0:
                    depth_out[pool][str(tier)] = round(float(np.quantile(vals, 0.25)), 1)

    return proven_out, depth_out


def _write_live_bundle(
    *,
    base_models: Path,
    live_spec: Mapping[str, Any],
    candidates_by_decision: Mapping[str, pd.DataFrame],
    git_sha: str,
) -> Path:
    """Refresh `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/` with the
    dynamic `¥100–¥10,000` staking specification, full-development (`<= 2026Q3`) OOF proven
    sub-regimes & conviction posteriors, 4-pool `V_hat` table, and PAV EV calibrators."""
    base_models = paths.outside_repo(base_models, what="base_models")
    bundle_dir = base_models / "live" / LIVE_BUNDLE_NAME
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prior_bundle = base_models / "live" / "2026-11-30"

    write_report(
        bundle_dir / "live-spec.json",
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )

    proven_tbl, depth_tbl = _fit_full_dev_live_tables(candidates_by_decision)
    write_report(
        bundle_dir / "proven_subregimes.json",
        json.dumps(proven_tbl, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )
    write_report(
        bundle_dir / "pool_depths_vhat.json",
        json.dumps(depth_tbl, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )

    cal_summary: dict[str, Any] = {}
    for dec in ("T-3", "BET"):
        dec_dir = bundle_dir / dec
        dec_dir.mkdir(parents=True, exist_ok=True)
        prev_dec = prior_bundle / dec
        if prev_dec.is_dir():
            for item in sorted(prev_dec.iterdir()):
                if item.is_file():
                    dst_file = dec_dir / item.name
                    if not dst_file.exists():
                        shutil.copy2(item, dst_file)

        c_df = candidates_by_decision[dec].copy()
        c_df["ev"] = pd.to_numeric(c_df["ev_raw"], errors="coerce").to_numpy(dtype=float)
        if "v_hat" not in c_df.columns and "v_hat_pool" in c_df.columns:
            c_df["v_hat"] = pd.to_numeric(c_df["v_hat_pool"], errors="coerce").to_numpy(dtype=float)
        pool_cals: dict[str, Any] = {}
        for pool in dst.LOCKED_POOLS:
            cal = ecd.fit_pool_ev_calibrator_oof(
                c_df, quarter="2026Q4", pool=pool, prior_weight=ecd.DEFAULT_PRIOR_WEIGHT
            )
            pool_cals[pool] = {
                "base_return": cal.base_return,
                "knot_x": [round(float(x), 6) for x in cal.knot_x],
                "knot_y": [round(float(y), 6) for y in cal.knot_y],
            }
        write_report(
            dec_dir / "ev_calibrators.json",
            json.dumps(pool_cals, indent=2, sort_keys=True) + "\n",
            sources=SOURCES,
        )
        cal_summary[dec] = {p: len(pool_cals[p]["knot_x"]) for p in dst.LOCKED_POOLS}

    cal_quarters = (
        sorted(candidates_by_decision["BET"]["quarter"].astype(str).unique().tolist())
        if "BET" in candidates_by_decision and not candidates_by_decision["BET"].empty
        else []
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha,
        "inherited_base_train_cutoff": "2026-11-30",
        "pav_calibrator_quarters": cal_quarters,
        "holdout_days_opened": 0,
        "min_stake_yen": int(live_spec["min_stake_yen"]),
        "max_stake_yen": int(live_spec["max_stake_yen"]),
        "stake_step_yen": int(live_spec["stake_step_yen"]),
        "inherited_base_bundle": str(prior_bundle) if prior_bundle.is_dir() else None,
        "pav_calibrator_knots": cal_summary,
        "live_spec": dict(live_spec),
    }
    write_report(
        bundle_dir / "manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )
    return bundle_dir


def render_report(
    result: dst.DynamicStakingResult,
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
        f"# Dynamic real-time concave-impact LCB covariance staking (Japan, #{dst.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates mathematical "
        "on-the-fly ticket stake sizing (`s_i in {0, ¥100, ¥200, ..., ¥10,000}`) across the "
        "locked 4-pool universe (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`; `WIDE`, `TRIO`, "
        "and `FORECAST` excluded) under exact 4-pool concave own-stake price impact, top-candidate "
        "strictly prior-quarter (`< k`) OOF proven-cell gating, Empirical-Bayes LCB conviction "
        "edges, and intra-race `Sigma_race` covariance on the causal `T-3 -> BET` clock. "
        "Nothing is adopted into live config without owner sign-off (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM on meeting net Yen)",
        "",
        markdown_table(spa_row),
        "",
        "## Dynamic staking policies (¥100-¥10,000) vs flat ¥1,000 comparator: ROI & daily Yen P&L",
        "",
        markdown_table(result.returns),
        "",
        "## Realized stake & return profile by pool x conviction tier",
        "",
        markdown_table(result.conviction_stake_profile),
        "",
        "## Capital allocation across Newcomer / Maiden / Class x Surface sub-regimes",
        "",
        markdown_table(result.subregime_allocation),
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
            variant=dst.variant_name(pol, kap),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={"model": "dynamic_staking", "policy": pol},
            params=dst.record_params(spec, policy=pol, kappa_lcb=kap),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for pol, kap in dst.all_variant_specs(
            policies=[str(p) for p in spec["policies"]],
            kappa_lcbs=[float(k) for k in spec["kappa_lcbs"]],
        )
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    subregime_family: str = "japan-subregime-dutching-v1",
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
            subregime_family=subregime_family,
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
    live_spec_dest = out_dir / "models" / "dynamic_staking" / f"{stem}-live-spec.json"
    live_bundle_dir: Path | None = None

    try:
        if load is None:
            base_models = paths.data_dir() / "features" / "japan" / "models"
            live_spec_dest = base_models / "dynamic_staking" / f"{stem}-live-spec.json"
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

        result = dst.score_study(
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

    live_spec = {
        "family_id": fam_id,
        "spec_hash": spec_hash,
        "pools": list(dst.LOCKED_POOLS),
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "two_pass_clock": {
            "T-3": list(dst.T3_PASS_POOLS),
            "BET": list(dst.BET_PASS_POOLS),
        },
        "exclusions": [
            "jump_races",
            "floor_bound_pools",
            "negative_dml_overlays",
            "unproven_subregime_cells_le_100",
        ],
        "min_stake_yen": int(spec["min_stake_yen"]),
        "max_stake_yen": int(spec["max_stake_yen"]),
        "stake_step_yen": int(spec["stake_step_yen"]),
        "live_day_cap_yen": None,
        "max_tickets_per_race": int(spec["max_tickets"]),
        "max_win_dutch": int(spec["max_win_dutch"]),
        "moderate_risk_scale_yen": float(spec["moderate_risk_scale_yen"]),
        "aggressive_risk_scale_yen": float(spec["aggressive_risk_scale_yen"]),
        "recommended": result.recommended,
        "upstream_provenance": dict(builds),
    }
    live_spec_dest.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        live_spec_dest,
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )

    if load is None:
        live_bundle_dir = _write_live_bundle(
            base_models=paths.data_dir() / "features" / "japan" / "models",
            live_spec=live_spec,
            candidates_by_decision=candidates,
            git_sha=git_sha,
        )

    rep_df, rep_md = _build_paper_replay(result, ordering_by_decision=orderings)
    folder = out_dir / "dynamic-staking"
    paper_replay_path = write_report(folder / f"{stem}-paper-replay.md", rep_md, sources=SOURCES)
    rep_df.to_parquet(folder / f"{stem}-paper-replay.parquet", index=False)

    about = {
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec["hypothesis_id"]),
        "resolved_ordering": f"`{resolved_ordering}`",
        "stake_bounds_yen": (
            f"`¥{int(spec['min_stake_yen'])}–¥{int(spec['max_stake_yen'])}` "
            f"(step `¥{int(spec['stake_step_yen'])}`)"
        ),
        "recommended": f"`{result.recommended['variant']}`",
        "live_spec_path": f"`{live_spec_dest}`",
        "live_bundle_dir": f"`{live_bundle_dir}`" if live_bundle_dir else "`synthetic`",
        "paper_replay_path": f"`{paper_replay_path}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.conviction_stake_profile.to_parquet(
        folder / f"{stem}-conviction-stake-profile.parquet", index=False
    )
    result.subregime_allocation.to_parquet(
        folder / f"{stem}-subregime-allocation.parquet", index=False
    )
    write_report(
        folder / f"{stem}-spa-stepm.json",
        json.dumps(
            {
                "family_id": fam_id,
                "spec_hash": spec_hash,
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


def dynamic_staking_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    subregime_family: Annotated[
        str, typer.Option("--subregime-family", help="#1364 sub-regime & dutching family id.")
    ] = "japan-subregime-dutching-v1",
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
    """Run #1365: Dynamic real-time concave-impact LCB covariance staking (¥100-¥10,000)."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        subregime_family=subregime_family,
        ev_cal_family=ev_cal_family,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": dst.FAMILY_ID,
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
