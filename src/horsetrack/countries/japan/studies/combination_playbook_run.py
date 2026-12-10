"""Real runner, live Saturday playbook bundle refresh, and CLI for #1360.

Consumes `#1359`'s causal per-quarter post-calibrated `(EV_cal, SD_ticket, conf_dml)` candidate
exports across the locked 4-pool set (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`; `WIDE`,
`TRIO`, and `FORECAST` excluded) together with `#1307`'s decision-time runner ordering strengths
`(u, gamma_2, gamma_3)` across `2021Q4..2026Q3`, scores the compact 12-variant combination family
under exact intra-race top-3 covariance `Sigma_race` with Hansen's SPA and Romano-Wolf StepM,
refreshes the private live Saturday playbook bundle under
`$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/`, and writes a settled
development-day paper replay.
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
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
BOOTSTRAP_SEED = 1360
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
    # 2021Q4..2026Q3 = 20 common post-calibrated OOF quarters exported by #1359
    qs = tuple(wrr.scored_quarters()[3:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return cp.build_spec(
        quarters=qs,
        pools=cp.LOCKED_POOLS,
        margins=cp.DEFAULT_MARGINS,
        max_corr=cp.DEFAULT_MAX_CORR,
        lambda_var=cp.DEFAULT_LAMBDA_VAR,
        utility_margin_ratio=cp.DEFAULT_UTILITY_MARGIN_RATIO,
        max_tickets=cp.DEFAULT_MAX_TICKETS,
        bootstrap=boot,
        upstream_ref={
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
    """Load `#1359`'s exported post-calibrated candidates + JRA-VAN settlement labels and `#1307`'s
    decision-time `(u, gamma_2, gamma_3, horse_no, bracket, k_places)` ordering cards."""
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    up = spec.get("upstream_ref") or {}
    ev_cal_family = str(up.get("ev_cal_family", "japan-ev-calibration-dml-v1"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))
    base_models = paths.data_dir() / "features" / "japan" / "models"
    years = sorted({int(q[:4]) for q in quarters})

    run_parts, yp_parts, tier_maps = [], [], {}
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_path).names)
        opt_cols = [c for c in ("bracket", "race_class") if c in r_names]
        runs = wrr._read(
            runs_path,
            [*KEYS, "venue", "horse_no", "finish_pos", "is_scratched", *opt_cols],
            development_filter(COUNTRY, start, end),
        )
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        races = runs["race_id"].unique().tolist()

        if "race_class" in runs.columns:
            for rid, rc in zip(
                runs.drop_duplicates("race_id")["race_id"],
                runs.drop_duplicates("race_id")["race_class"],
                strict=True,
            ):
                tier_maps[str(rid)] = _classify_tier(rc)
        else:
            card_path = frame_dir() / "runners" / "card" / f"{year:04d}.parquet"
            if card_path.is_file() and "race_class" in set(pq.read_schema(card_path).names):
                card = (
                    pq.read_table(
                        card_path,
                        columns=["race_id", "race_class"],
                        filters=[("race_id", "in", races)],
                    )
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                for rid, rc in zip(card["race_id"], card["race_class"], strict=True):
                    tier_maps[str(rid)] = _classify_tier(rc)

        run_parts.append(runs)
        yp_path = frame_dir() / "runners" / "y_price" / f"{year}.parquet"
        yp_schema = set(ds.dataset(yp_path).schema.names)
        yp_cols = [
            *KEYS,
            "y_win_dividend",
            "y_place_dividend",
            *(c for c in ("y_win_refund", "y_place_refund") if c in yp_schema),
            "y_div_quinella_combinations",
            "y_div_quinella_yen",
            "y_div_quinella_refund",
            "y_pool_yen_bracket_quinella",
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

    # Pre-race declared card attributes (no post-decision is_scratched filter);
    # k_places is computed per (decision, race_id) from decision-time priced runners in
    # precompute_race_ordering_lookup (matching JRA pre-sales withdrawal rules).
    card_runners = meta[["race_id", "horse_id", "hno_i", "brk_i"]].drop_duplicates(list(KEYS))
    card_runners = card_runners.rename(columns={"hno_i": "horse_no", "brk_i": "bracket"})

    # Settlement lookups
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
        say(f"[#1360] loading #1359 calibrated candidates & #1307 ordering at {decision}")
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

        n_c = len(c_df)
        hit_arr = np.zeros(n_c, dtype=bool)
        div_arr = np.full(n_c, np.nan, dtype=float)
        st_arr = np.ones(n_c, dtype=bool)
        ref_arr = np.zeros(n_c, dtype=bool)
        pyen_arr = np.full(n_c, np.nan, dtype=float)
        tiers_arr = [tier_maps.get(str(r), "allowance_conditions") for r in c_df["race_id"]]

        for i, (rid, pool, tk, h_str) in enumerate(
            zip(
                c_df["race_id"].astype(str),
                c_df["pool"].astype(str),
                c_df["ticket_key"].astype(str),
                c_df["horse_ids"].astype(str),
                strict=True,
            )
        ):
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
                pyen_arr[i] = float(waku_pool_map.get(rid, np.nan))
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

        c_df["class_tier"] = tiers_arr
        c_df["pool_yen"] = pyen_arr
        c_df["hit"] = hit_arr
        c_df["dividend"] = div_arr
        c_df["starter"] = st_arr
        c_df["refunded"] = ref_arr
        c_df["is_jump"] = False
        c_df["floor_bound"] = False
        lft.validate_locked_pools(c_df)
        mr.verify_causal_inputs(c_df)
        cands_out[decision] = c_df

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

    return cands_out, ords_out


def _build_paper_replay(
    result: cp.CombinationPlaybookResult,
    *,
    ordering_by_decision: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, str]:
    """Replay the final 3 settled development race days in the scored window for the recommended
    router and `two_pass_confidence_stack:m0.04`, reporting exact race-by-race `T-3 -> BET`
    ticket combinations and realized payouts."""
    rec_v = str(result.recommended["variant"])
    target_vs = list(dict.fromkeys([rec_v, cp.variant_name(cp.TWO_PASS_CONFIDENCE_STACK, 0.04)]))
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
        sub["received_100"] = cp.settle_playbook_tickets(sub, stake=100.0)
        sub = sub.sort_values(["race_date", "race_id", "pass_horizon", "pool"], kind="mergesort")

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
                rows.append(
                    {
                        "variant": v,
                        "race_date": str(pd.Timestamp(r_tup.race_date).date()),
                        "race_id": str(r_tup.race_id),
                        "pass_horizon": str(r_tup.pass_horizon),
                        "combo_pattern": combo_pat,
                        "pool": str(r_tup.pool),
                        "ticket_key": str(r_tup.ticket_key),
                        "ev_cal": round(float(r_tup.ev_cal), 4),
                        "sd_ticket": round(float(r_tup.sd_ticket), 3),
                        "conf_dml": round(float(r_tup.conf_dml), 3),
                        "max_intra_race_corr": round(max_rho, 3),
                        "stake_1000": 1000.0,
                        "received_1000": round(float(r_tup.received_100) * 10.0, 1),
                    }
                )

    rep_df = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    if not rep_df.empty:
        for v, grp in rep_df.groupby("variant", sort=False):
            st_tot = float(grp["stake_1000"].sum())
            rc_tot = float(grp["received_1000"].sum())
            summary_rows.append(
                {
                    "variant": str(v),
                    "replay_days": ", ".join(str(d) for d in replay_days),
                    "n_races": int(grp["race_id"].nunique()),
                    "n_tickets": len(grp),
                    "n_stacked_races": int((grp.groupby("race_id")["pool"].count() >= 2).sum()),
                    "staked_yen": st_tot,
                    "received_yen": rc_tot,
                    "return_per_100": 100.0 * rc_tot / st_tot if st_tot > 0 else np.nan,
                }
            )

    md_lines = [
        "# Settled development-day Saturday/Sunday paper replay (#1360)",
        "",
        "Private paper-only replay (D19, D21) on the final settled out-of-fold development race "
        "days (zero holdout days opened).",
        "",
        "## Replay summary (flat ¥1,000 unit stake, WAKU diluted at ¥1,000)",
        "",
        markdown_table(summary_rows) if summary_rows else "No replay bets in window.",
        "",
        "## Race-by-race ticket ledger (first 120 tickets)",
        "",
        markdown_table(rep_df.head(120)) if not rep_df.empty else "Empty.",
    ]
    return rep_df, "\n".join(md_lines) + "\n"


def _write_live_bundle(
    *,
    base_models: Path,
    live_spec: Mapping[str, Any],
    candidates_by_decision: Mapping[str, pd.DataFrame],
    git_sha: str,
) -> Path:
    """Refresh `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook/` with
    full-development (`<= 2026Q3`) PAV EV post-calibrators, locked 4-pool live spec, and linked
    base GBM/Ridge models from `live/2026-11-30` when present."""
    base_models = paths.outside_repo(base_models, what="base_models")
    bundle_dir = base_models / "live" / LIVE_BUNDLE_NAME
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prior_bundle = base_models / "live" / "2026-11-30"

    write_report(
        bundle_dir / "live-spec.json",
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n",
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
                    dst = dec_dir / item.name
                    if not dst.exists():
                        shutil.copy2(item, dst)

        # Fit full-history development (`< "2026Q4"`) PAV calibrators across the 4 locked pools
        c_df = candidates_by_decision[dec].copy()
        c_df["ev"] = c_df["ev_raw"].to_numpy(dtype=float)
        pool_cals: dict[str, Any] = {}
        for pool in cp.LOCKED_POOLS:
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
        cal_summary[dec] = {p: len(pool_cals[p]["knot_x"]) for p in cp.LOCKED_POOLS}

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
    result: cp.CombinationPlaybookResult,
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
        f"# Multi-pool combination & confidence-stacking router study (Japan, #{cp.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates either/or single-"
        "ticket routing vs correlation-capped and confidence-stacked multi-pool combinations "
        "across the locked 4-pool universe (WIN, PLACE, BRACKET_QUINELLA with ¥1,000 dilution, "
        "and QUINELLA; WIDE, TRIO, and FORECAST excluded) using exact intra-race top-3 outcome "
        "covariance Sigma_race on the causal T-3 -> BET clock. Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM vs break-even)",
        "",
        markdown_table(spa_row),
        "",
        "## Combination router returns across modes & post-calibrated margins (flat ¥100)",
        "",
        markdown_table(result.returns),
        "",
        "## Multi-pool combination pattern breakdown "
        "(Win only, Bracket only, Place only, Win+Bracket, Place+Bracket, etc.)",
        "",
        markdown_table(result.combination_mix),
        "",
        "## Class-tier regime x combination pattern breakdown",
        "",
        markdown_table(result.regime_mix),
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
            variant=cp.variant_name(mode, m),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={"model": "combination_playbook", "mode": mode},
            params=cp.record_params(spec, mode=mode, margin=m),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for mode, m in cp.all_variant_specs(margins=[float(x) for x in spec["margins"]])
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
    live_spec_dest = out_dir / "models" / "combination_playbook" / f"{stem}-live-spec.json"
    live_bundle_dir: Path | None = None

    try:
        if load is None:
            base_models = paths.data_dir() / "features" / "japan" / "models"
            live_spec_dest = base_models / "combination_playbook" / f"{stem}-live-spec.json"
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

        result = cp.score_study(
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

    rec_mode = result.recommended.get("mode")
    if rec_mode == cp.SINGLE_HORIZON_BET_STACK:
        two_pass_clock = {"T-3": [], "BET": list(cp.LOCKED_POOLS)}
    elif rec_mode == cp.EITHER_OR_BEST1:
        two_pass_clock = {"T-3": list(cp.T3_PASS_POOLS), "BET": list(cp.LOCKED_POOLS)}
    else:
        two_pass_clock = {"T-3": list(cp.T3_PASS_POOLS), "BET": list(cp.BET_PASS_POOLS)}

    live_spec = {
        "family_id": fam_id,
        "spec_hash": spec_hash,
        "pools": list(cp.LOCKED_POOLS),
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "two_pass_clock": two_pass_clock,
        "exclusions": ["jump_races", "floor_bound_pools", "negative_ev_covers"],
        "live_stake_yen": 1000.0,
        "waku_capacity_stake_yen": float(lft.WAKU_CAPACITY_STAKE),
        "live_day_cap_yen": None,
        "max_tickets_per_race": int(spec["max_tickets"]),
        "max_corr": float(spec["max_corr"]),
        "lambda_var": float(spec["lambda_var"]),
        "utility_margin_ratio": float(spec["utility_margin_ratio"]),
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
    folder = out_dir / "combination-playbook"
    paper_replay_path = write_report(folder / f"{stem}-paper-replay.md", rep_md, sources=SOURCES)
    rep_df.to_parquet(folder / f"{stem}-paper-replay.parquet", index=False)

    about = {
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec["hypothesis_id"]),
        "resolved_ordering": f"`{resolved_ordering}`",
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
    result.combination_mix.to_parquet(folder / f"{stem}-combination-mix.parquet", index=False)
    result.regime_mix.to_parquet(folder / f"{stem}-regime-mix.parquet", index=False)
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


def combination_playbook_command(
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
    """Run #1360: Multi-pool combination & confidence-stacking router with exact Sigma_race."""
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
                "family_id": cp.FAMILY_ID,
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
