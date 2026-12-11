"""64-core VM & Mac runner for `japan-dynamic-staking-v3` (#1372, epic #1185).

Executes the 3-Model Frontier Council (GPT-6 Astra, Claude Fable 5.2, Gemini) pre-live validation:
1. Loads `#1370` (`japan-regime-meta-calibrator-v1`) causal 4-pool (`WIN, PLACE, BRACKET_QUINELLA,
   QUINELLA`) OOF candidate parquets at `T-3` and `BET` across `2022Q1..2026Q3` (plus `2021Q4`
   burn-in from `#1359` where available), `0a` (`dual_stage_order`) `(u_1, u_2, u_3, psi_{ij})`
   ordering states, `#1359` (`ev_calibration_dml`) runner-level `conf_dml`, and real JRA-VAN
   4-pool + `FORECAST` + `TRIO` labels strictly on development days (`development_filter`,
   zero holdout days opened, D14).
2. Builds `0a`-upgraded `FORECAST` (Exacta / 馬単) and `TRIO` (Trio / 三連複) OOF candidates at
   the executable `T-3` horizon from Team-Nave `UMATAN` & `SANFUKU` boards (skipping holdout row
   groups unread), runs **Gate 1** (paired per-race multi-class winner log-loss: `0a` blend vs
   `#1307` legacy scalar-discount blend), attaches exact `takeout.race_takeout` (`0.75` base,
   `0.80` Super Premium, `0.85` Ultra Premium), `< q` 7-day-embargo `V_hat(p25)`, `kappa_price`,
   `sigma_drift`, `#1359` `attach_ticket_dml_confidence`, and `#1370`-v3 monotone 2D ridge
   meta-calibration (`ev_meta_post`, `se_meta_est`).
3. Evaluates all 22 pre-registered `japan-dynamic-staking-v3` variants in parallel (using `fork`
   `ProcessPoolExecutor` on Linux 64-vCPU boxes), computes paired meeting contrasts (`Delta_{5-4}`,
   `Delta_{6-4}`, `Delta_{6-5}`, `T-3 vs 2-pass`, `w1b2 vs w2b2`, `keb vs k0.5`, `fine_pl`),
   5% dividend haircut & half-depth stress tests, chronological 3-venue Saturday (`>= 30` races)
   outlay & peak intraday cash funding `F_d`, and 10,000-rep Hansen SPA & Romano-Wolf StepM
   (`FWER = 0.05`).
4. Writes private reports & JSON summary strictly outside the repository under
   `$HORSETRACK_DATA_DIR/reports/dynamic-staking-v3/`, appends all `RunRecord`s to `Registry`,
   and verifies `reg.verify()`.
"""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar

from horsetrack.core import paths
from horsetrack.core.eval import snooping
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.holdout import _git_sha, development_filter, is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.snapshot import load_board_lag
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
BOOTSTRAP_SEED = 1372


@dataclass(frozen=True)
class V3RunOutcome:
    spec_hash: str
    report_path: Path
    summary_json_path: Path
    result: ds3.DynamicStakingV3Result


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    meta_cal_family: str = "japan-regime-meta-calibrator-v1",
    dual_stage_family: str = "japan-dual-stage-order-v1",
    ev_cal_family: str = "japan-ev-calibration-dml-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
) -> dict[str, Any]:
    qs = tuple(wrr.scored_quarters()[4:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return ds3.build_v3_spec(
        quarters=qs,
        bootstrap=boot,
        upstream_ref={
            "meta_cal_family": meta_cal_family,
            "dual_stage_family": dual_stage_family,
            "ev_cal_family": ev_cal_family,
            "pl_family_id": pl_family_id,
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
        for pool in ("FORECAST", "TRIO"):
            kind = eer.POOL_TO_TN_KIND[pool]
            tn_files = [
                paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{y:04d}.parquet"
                for y in years
            ]
            builds[f"teamnave_odds/{kind}"] = (
                f"teamnave_odds/{kind}/{y_span}@{eer._files_digest(tn_files)}"
            )
    up = spec.get("upstream_ref") or {}
    if registry is not None:
        for key in ("meta_cal_family", "dual_stage_family", "ev_cal_family", "pl_family_id"):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                if h:
                    builds[f"upstream:{fam}"] = f"{fam}@{h[:16]}"
    return dict(sorted(builds.items()))


def _load_0a_ordering_cards(
    base_models: Path,
    decision: str,
    quarters: Sequence[str],
    runs_df: pd.DataFrame,
    *,
    dual_stage_family: str,
    registry: Registry | None,
) -> tuple[dict[str, ds3.DualStageOrderingCard], pd.DataFrame]:
    """Load exact `0a` `(u_1, u_2, u_3, psi)` `DualStageOrderingCard`s and runner attributes."""
    ds_root = base_models / "dual_stage_order" / decision
    try:
        ds_base = mrr._resolve_export_dir(
            base_models / "dual_stage_order",
            decision,
            family_id=dual_stage_family,
            registry=registry,
        )
    except FileNotFoundError:
        cands = sorted(p for p in ds_root.iterdir() if p.is_dir()) if ds_root.is_dir() else []
        if not cands:
            raise FileNotFoundError(
                f"missing 0a dual_stage_order exports under {ds_root}"
            ) from None
        ds_base = cands[-1]

    dev_races = set(runs_df["race_id"].astype(str).unique())
    run_meta = runs_df[~runs_df["is_scratched"].fillna(False).to_numpy(dtype=bool)][
        ["race_id", "horse_id", "horse_no", "bracket"]
    ].drop_duplicates(["race_id", "horse_id"])

    runner_parts: list[pd.DataFrame] = []
    psi_by_race: dict[str, dict[tuple[int, int], float]] = {}

    for q in quarters:
        q_dir = ds_base / str(q)
        top3_path = q_dir / "order_dual_stage_synergy-top3.parquet"
        blend_path = q_dir / "blend_3fam-predictions.parquet"
        stages_path = q_dir / "order_dual_stage_synergy-stages.json"
        pairs_path = q_dir / "order_dual_stage_synergy-pairs.parquet"
        if not top3_path.is_file():
            continue

        t_cols = set(pq.read_schema(top3_path).names)
        read_c = [
            c
            for c in ("race_id", "horse_id", "u", "u_1", "u_2", "u_3", "p_1", "p_top2", "p_top3")
            if c in t_cols
        ]
        t_df = pd.read_parquet(top3_path, columns=read_c)
        t_df["race_id"] = t_df["race_id"].astype(str)
        t_df["horse_id"] = t_df["horse_id"].astype(str)
        t_df = t_df[t_df["race_id"].isin(dev_races)].reset_index(drop=True)
        if t_df.empty:
            continue

        if "u_1" not in t_df.columns:
            t_df["u_1"] = pd.to_numeric(t_df["u"], errors="coerce")
        if "u_2" not in t_df.columns:
            t_df["u_2"] = t_df["u_1"]

        if "u_3" not in t_df.columns:
            c2 = (1.0, 0.5, 0.5)
            c3 = (1.0, 0.5, 0.5)
            if stages_path.is_file():
                st_obj = json.loads(stages_path.read_text(encoding="utf-8"))
                c2 = tuple(float(x) for x in st_obj.get("stage2_coef", [1.0, 0.5, 0.5]))
                c3 = tuple(float(x) for x in st_obj.get("stage3_coef", [1.0, 0.5, 0.5]))
            if blend_path.is_file():
                b_df = pd.read_parquet(blend_path, columns=["race_id", "horse_id", "f"])
                b_df["race_id"] = b_df["race_id"].astype(str)
                b_df["horse_id"] = b_df["horse_id"].astype(str)
                t_df = t_df.merge(
                    b_df.drop_duplicates(["race_id", "horse_id"]),
                    on=["race_id", "horse_id"],
                    how="left",
                )
                f_arr = pd.to_numeric(t_df["f"], errors="coerce").to_numpy(dtype=float)
            else:
                f_arr = np.full(len(t_df), np.nan, dtype=float)
            t_df["u_3"] = ds3.recover_u3_from_stages(
                t_df["u_1"].to_numpy(float),
                t_df["u_2"].to_numpy(float),
                f_arr,
                stage2_coef=c2,
                stage3_coef=c3,
            )

        e_p = q_dir / "elastic_condlogit-predictions.parquet"
        g_p = q_dir / "gbm_depth4_et-predictions.parquet"
        if e_p.is_file() and g_p.is_file():
            ed = pd.read_parquet(e_p, columns=["race_id", "horse_id", "f"]).rename(
                columns={"f": "f_el"}
            )
            gd = pd.read_parquet(g_p, columns=["race_id", "horse_id", "f"]).rename(
                columns={"f": "f_gb"}
            )
            ed["race_id"] = ed["race_id"].astype(str)
            ed["horse_id"] = ed["horse_id"].astype(str)
            gd["race_id"] = gd["race_id"].astype(str)
            gd["horse_id"] = gd["horse_id"].astype(str)
            t_df = t_df.merge(
                ed.drop_duplicates(["race_id", "horse_id"]), on=["race_id", "horse_id"], how="left"
            ).merge(
                gd.drop_duplicates(["race_id", "horse_id"]), on=["race_id", "horse_id"], how="left"
            )
            t_df["agree_score"] = -np.abs(
                pd.to_numeric(t_df["f_el"], errors="coerce").fillna(0.0).to_numpy(float)
                - pd.to_numeric(t_df["f_gb"], errors="coerce").fillna(0.0).to_numpy(float)
            )
        else:
            t_df["agree_score"] = 0.0

        t_df["quarter"] = str(q)
        runner_parts.append(t_df)

        if pairs_path.is_file():
            p_cols = set(pq.read_schema(pairs_path).names)
            if {"race_id", "horse_no_i", "horse_no_j", "psi_pair"}.issubset(p_cols):
                p_df = pd.read_parquet(
                    pairs_path, columns=["race_id", "horse_no_i", "horse_no_j", "psi_pair"]
                )
                p_df["race_id"] = p_df["race_id"].astype(str)
                p_df = p_df[p_df["race_id"].isin(dev_races)]
                for rid, hi, hj, pv in zip(
                    p_df["race_id"],
                    p_df["horse_no_i"].to_numpy(int),
                    p_df["horse_no_j"].to_numpy(int),
                    p_df["psi_pair"].to_numpy(float),
                    strict=True,
                ):
                    if np.isfinite(pv) and pv != 0.0:
                        d_map = psi_by_race.setdefault(str(rid), {})
                        d_map[(int(hi), int(hj))] = float(pv)
                        d_map[(int(hj), int(hi))] = float(pv)

    if not runner_parts:
        return {}, pd.DataFrame()

    all_r = pd.concat(runner_parts, ignore_index=True).drop_duplicates(
        ["race_id", "horse_id"], keep="last"
    )
    merged = all_r.merge(run_meta, on=["race_id", "horse_id"], how="inner")
    merged = merged.sort_values(["race_id", "horse_no"], kind="mergesort").reset_index(drop=True)

    cards: dict[str, ds3.DualStageOrderingCard] = {}
    for rid, grp in merged.groupby("race_id", sort=False):
        nr = len(grp)
        if nr < 2:
            continue
        hnos = grp["horse_no"].to_numpy(dtype=int)
        brks = pd.to_numeric(grp["bracket"], errors="coerce").fillna(1).to_numpy(dtype=int)
        brks = np.clip(brks, 1, 8)
        u1 = pd.to_numeric(grp["u_1"], errors="coerce").to_numpy(dtype=float)
        u2 = pd.to_numeric(grp["u_2"], errors="coerce").to_numpy(dtype=float)
        u3 = pd.to_numeric(grp["u_3"], errors="coerce").to_numpy(dtype=float)
        if not (np.all(np.isfinite(u1)) and np.all(np.isfinite(u2)) and np.all(np.isfinite(u3))):
            continue
        psi_mat = np.zeros((nr, nr), dtype=float)
        rmap = psi_by_race.get(str(rid))
        if rmap:
            for i in range(nr):
                hi = int(hnos[i])
                for j in range(i + 1, nr):
                    pv = rmap.get((hi, int(hnos[j])), 0.0)
                    if pv != 0.0:
                        psi_mat[i, j] = pv
                        psi_mat[j, i] = pv
        k_pl = 3 if nr >= 8 else (2 if nr >= 5 else 0)
        cards[str(rid)] = ds3.DualStageOrderingCard(
            u1=u1,
            u2=u2,
            u3=u3,
            psi=psi_mat,
            horse_ids=tuple(grp["horse_id"].astype(str)),
            horse_nos=hnos,
            brackets=brks,
            k_places=k_pl,
        )
    return cards, merged


def _fit_embargoed_blend_alpha(df: pd.DataFrame, quarter: str, embargo_days: int = 7) -> float:
    cut_iso = ds3.embargo_cutoff_date(quarter, embargo_days=embargo_days).isoformat()
    rd = df["race_date"].astype(str).str.slice(0, 10).to_numpy()
    q_col = df["quarter"].astype(str).to_numpy()
    prior = df[(q_col < str(quarter)) & (rd <= cut_iso)]
    if prior.empty:
        return 0.5
    qp = prior["q_pool"].to_numpy(dtype=float)
    po = prior["p_order"].to_numpy(dtype=float)
    hit = prior["hit"].to_numpy(dtype=bool)
    ok = np.isfinite(qp) & (qp > 0.0) & np.isfinite(po) & (po > 0.0)
    if not (ok & hit).any():
        return 0.5
    sub_rids = prior["race_id"].to_numpy()[ok]
    codes, uniques = pd.factorize(sub_rids, sort=False)
    n_races = len(uniques)
    ln_qp = np.log(np.clip(qp[ok], 1e-12, 1.0))
    ln_po = np.log(np.clip(po[ok], 1e-12, 1.0))
    hit_idx = np.flatnonzero(hit[ok])
    if len(hit_idx) == 0:
        return 0.5
    hit_codes = codes[hit_idx]

    def obj(a: float) -> float:
        s = a * ln_qp + (1.0 - a) * ln_po
        mx = np.full(n_races, -np.inf, dtype=float)
        np.maximum.at(mx, codes, s)
        shifted = s - mx[codes]
        denom = np.bincount(codes, weights=np.exp(shifted), minlength=n_races)
        ll = -(shifted[hit_idx] - np.log(np.maximum(denom[hit_codes], 1e-12)))
        return float(np.mean(ll))

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    return float(np.clip(res.x, 0.0, 1.0))


def _build_exotic_candidates_and_gate1(
    *,
    quarters_with_burnin: Sequence[str],
    scored_quarters: Sequence[str],
    cards_t3: Mapping[str, ds3.DualStageOrderingCard],
    runners_0a: pd.DataFrame,
    legacy_runners_t3: pd.DataFrame | None,
    dml_runners_t3: pd.DataFrame,
    race_meta_map: Mapping[str, Mapping[str, Any]],
    exotic_settlement: Mapping[
        str,
        tuple[
            dict[str, float],
            dict[tuple[str, str], float],
            set[tuple[str, str]],
            set[str],
        ],
    ],
    n_boot: int,
    level: float,
    log: Callable[[str], None],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build `T-3` `0a`-upgraded `FORECAST` & `TRIO` OOF candidates across `scored_quarters`
    and run **Gate 1** (paired per-race multi-class winner log-loss vs `#1307` legacy blend)."""
    years = sorted({int(str(q)[:4]) for q in quarters_with_burnin})
    lags = {p: load_board_lag(pool=p) for p in ("FORECAST", "TRIO")}

    race_post_by_year: dict[int, dict[str, pd.Timestamp]] = {y: {} for y in years}
    dev_days_by_year: dict[int, set[date]] = {y: set() for y in years}
    for rid, m in race_meta_map.items():
        if rid not in cards_t3 or bool(m.get("is_jump", False)):
            continue
        d_obj = m["race_date_obj"]
        if (
            is_holdout_day(COUNTRY, d_obj)
            or vendor_gap(d_obj, str(m["venue"]), int(m["race_no"])) is not None
        ):
            continue
        pt = m.get("post_ts")
        if pt is None or pd.isna(pt):
            continue
        yr = d_obj.year
        if yr in race_post_by_year:
            race_post_by_year[yr][rid] = pt
            dev_days_by_year[yr].add(d_obj)

    boards_by_pool: dict[str, list[pd.DataFrame]] = {"FORECAST": [], "TRIO": []}
    finals_by_pool: dict[str, list[pd.DataFrame]] = {"FORECAST": [], "TRIO": []}
    board_tasks = [
        (pool, yr, race_post_by_year[yr], dev_days_by_year[yr], lags[pool])
        for pool in ("FORECAST", "TRIO")
        for yr in years
        if race_post_by_year.get(yr)
    ]
    if len(board_tasks) > 1 and sys.platform == "linux":
        log(f"[v3-exotics] loading {len(board_tasks)} Team-Nave (pool, year) boards in parallel...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(board_tasks))) as ex_b:
            loaded_yb = list(
                ex_b.map(
                    lambda t: (
                        t[0],
                        eer._load_tn_exotic_boards_year(
                            t[0], t[1], t[2], dev_days=t[3], decisions=("T-3",), lag=t[4]
                        ),
                    ),
                    board_tasks,
                )
            )
    else:
        loaded_yb = [
            (
                t[0],
                eer._load_tn_exotic_boards_year(
                    t[0], t[1], t[2], dev_days=t[3], decisions=("T-3",), lag=t[4]
                ),
            )
            for t in board_tasks
        ]
    for pool, yb in loaded_yb:
        p_df = yb.priced_d["T-3"]
        if not p_df.empty:
            s_df = yb.scratched_d["T-3"]
            if not s_df.empty:
                p_df = p_df.merge(s_df.assign(_scr=True), on=["race_id", "combination"], how="left")
                p_df = p_df[p_df["_scr"].isna()].drop(columns=["_scr"])
            boards_by_pool[pool].append(p_df)
        if not yb.final_odds.empty:
            finals_by_pool[pool].append(yb.final_odds)

    leg_by_race: dict[str, tuple[np.ndarray, tuple[float, float], np.ndarray]] = {}
    if legacy_runners_t3 is not None and not legacy_runners_t3.empty:
        for rid, grp in legacy_runners_t3.groupby("race_id", sort=False):
            g_s = grp.sort_values("horse_no", kind="mergesort")
            u_l = pd.to_numeric(g_s["u"], errors="coerce").to_numpy(dtype=float)
            if len(u_l) >= 3 and np.all(np.isfinite(u_l)):
                g2 = float(g_s["gamma_2"].iloc[0])
                g3 = float(g_s["gamma_3"].iloc[0])
                leg_by_race[str(rid)] = (u_l, (g2, g3), g_s["horse_no"].to_numpy(int))

    agree_map: dict[tuple[str, int], float] = {}
    if not runners_0a.empty and "horse_no" in runners_0a.columns:
        for rid, hno, ag in zip(
            runners_0a["race_id"].astype(str),
            runners_0a["horse_no"].to_numpy(int),
            pd.to_numeric(runners_0a.get("agree_score", 0.0), errors="coerce")
            .fillna(0.0)
            .to_numpy(float),
            strict=True,
        ):
            agree_map[(rid, int(hno))] = float(ag)

    logloss_rows: list[dict[str, Any]] = []
    calibrated_exotics: list[pd.DataFrame] = []

    for pool in ("FORECAST", "TRIO"):
        if not boards_by_pool[pool]:
            continue
        bdf = pd.concat(boards_by_pool[pool], ignore_index=True)
        bdf["combination"] = eer._normalize_combinations_fast(bdf["combination"], pool)
        bdf = bdf[bdf["combination"] != ""].drop_duplicates(["race_id", "combination"], keep="last")
        if finals_by_pool[pool]:
            fdf = pd.concat(finals_by_pool[pool], ignore_index=True)
            fdf["combination"] = eer._normalize_combinations_fast(fdf["combination"], pool)
            fdf = fdf[fdf["combination"] != ""].drop_duplicates(
                ["race_id", "combination"], keep="last"
            )
            bdf = bdf.merge(fdf, on=["race_id", "combination"], how="left")
        else:
            bdf["final_odds"] = np.nan

        pool_map, div_map, ref_set, settled_races = exotic_settlement[pool]
        bdf = bdf[bdf["race_id"].isin(settled_races)].reset_index(drop=True)
        if bdf.empty:
            continue

        log(f"[v3-exotics] scoring 0a probabilities for {pool} ({len(bdf):,} priced rows)...")
        p0a_map: dict[str, dict[str, float]] = {}
        pleg_map: dict[str, dict[str, float]] = {}
        hno_to_hid_race: dict[str, dict[int, str]] = {}
        floor_races: set[str] = set()

        for rid, grp_b in bdf.groupby("race_id", sort=False):
            rid_s = str(rid)
            card = cards_t3.get(rid_s)
            if card is None:
                continue
            if float(grp_b["odds_d"].min()) <= 1.1 + 1e-9:
                floor_races.add(rid_s)
            hno_to_hid_race[rid_s] = {
                int(hn): str(hi) for hn, hi in zip(card.horse_nos, card.horse_ids, strict=True)
            }
            if pool == "FORECAST":
                p0a_map[rid_s] = ds3.dual_exacta_probs_race(
                    card.u1, card.u2, card.psi, card.horse_nos
                )
                if rid_s in leg_by_race:
                    ul, gams, l_nos = leg_by_race[rid_s]
                    pleg_map[rid_s] = ee.pl_exacta_probs_race(ul, l_nos, gammas=gams)
            else:
                p0a_map[rid_s] = ds3.dual_trio_probs_race(
                    card.u1, card.u2, card.u3, card.psi, card.horse_nos
                )
                if rid_s in leg_by_race:
                    ul, gams, l_nos = leg_by_race[rid_s]
                    pleg_map[rid_s] = ee.pl_trio_probs_race(ul, l_nos, gammas=gams)

        bdf = bdf[bdf["race_id"].isin(p0a_map)].reset_index(drop=True)
        if bdf.empty:
            continue

        rids_b = bdf["race_id"].astype(str).to_numpy()
        combs_b = bdf["combination"].astype(str).to_numpy()
        p_0a = np.array(
            [p0a_map[r].get(c, np.nan) for r, c in zip(rids_b, combs_b, strict=True)], dtype=float
        )
        p_leg = np.array(
            [
                pleg_map[r].get(c, np.nan) if r in pleg_map else np.nan
                for r, c in zip(rids_b, combs_b, strict=True)
            ],
            dtype=float,
        )
        ok_p = np.isfinite(p_0a) & (p_0a > 0.0)
        bdf = bdf.loc[ok_p].reset_index(drop=True)
        p_0a = p_0a[ok_p]
        p_leg = p_leg[ok_p]
        rids_b = bdf["race_id"].astype(str).to_numpy()
        combs_b = bdf["combination"].astype(str).to_numpy()

        q_arr = np.array([str(race_meta_map[r]["quarter"]) for r in rids_b], dtype=object)
        rd_arr = np.array([str(race_meta_map[r]["race_date"]) for r in rids_b], dtype=object)
        ven_arr = np.array([str(race_meta_map[r]["venue"]) for r in rids_b], dtype=object)
        rno_arr = np.array([int(race_meta_map[r]["race_no"]) for r in rids_b], dtype=int)
        tier_arr = np.array([str(race_meta_map[r]["class_tier"]) for r in rids_b], dtype=object)
        pr_arr = np.array(
            [
                float(race_meta_map[r]["payout_rates"].get(pool, ds3.V3_POOL_RATES[pool]))
                for r in rids_b
            ],
            dtype=float,
        )
        div_arr = np.array(
            [div_map.get((r, c), 0.0) for r, c in zip(rids_b, combs_b, strict=True)], dtype=float
        )
        ref_arr = np.array(
            [(r, c) in ref_set for r, c in zip(rids_b, combs_b, strict=True)], dtype=bool
        )
        hit_arr = (div_arr > 0.0) & (~ref_arr)
        pool_yen_arr = np.array([pool_map.get(r, np.nan) for r in rids_b], dtype=float)

        q_pool_d = ee.anchor_q_single_winner(bdf["odds_d"].to_numpy(float), rids_b)
        q_final = ee.anchor_q_single_winner(bdf["final_odds"].to_numpy(float), rids_b)

        bdf["quarter"] = q_arr
        bdf["race_date"] = rd_arr
        bdf["venue"] = ven_arr
        bdf["race_no"] = rno_arr
        bdf["class_tier"] = tier_arr
        bdf["pool"] = pool
        bdf["ticket_key"] = combs_b
        bdf["q_pool"] = q_pool_d
        bdf["q_pool_d"] = q_pool_d
        bdf["p_order"] = p_0a
        bdf["hit"] = hit_arr
        bdf["dividend"] = div_arr
        bdf["dividend_yen"] = div_arr
        bdf["pool_yen"] = pool_yen_arr
        bdf["pool_total_yen"] = pool_yen_arr
        bdf["starter"] = ~ref_arr
        bdf["refunded"] = ref_arr
        bdf["is_jump"] = False
        bdf["floor_bound"] = np.isin(rids_b, list(floor_races))
        bdf["payout_rate_race"] = pr_arr
        bdf["payout_rate_boost"] = pr_arr - float(ds3.V3_POOL_RATES[pool])

        p_blend_0a = np.full(len(bdf), np.nan, dtype=float)
        p_blend_leg = np.full(len(bdf), np.nan, dtype=float)
        v_hat_col = np.full(len(bdf), 30_000_000.0, dtype=float)

        leg_df = bdf[["quarter", "race_date", "race_id", "q_pool", "hit"]].copy()
        leg_df["p_order"] = p_leg

        for q_k in scored_quarters:
            cur_m = q_arr == str(q_k)
            if not cur_m.any():
                continue
            a_0a = _fit_embargoed_blend_alpha(bdf, str(q_k), embargo_days=7)
            p_blend_0a[cur_m] = ee.blend_single_winner_probs(
                q_pool_d[cur_m], p_0a[cur_m], rids_b[cur_m], alpha=a_0a
            )
            if np.isfinite(p_leg[cur_m]).any():
                a_leg = _fit_embargoed_blend_alpha(
                    leg_df[np.isfinite(p_leg)], str(q_k), embargo_days=7
                )
                p_blend_leg[cur_m] = ee.blend_single_winner_probs(
                    q_pool_d[cur_m], p_leg[cur_m], rids_b[cur_m], alpha=a_leg
                )

            cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
            pri_v = bdf[(q_arr < str(q_k)) & (rd_arr <= cut_iso)]
            if not pri_v.empty:
                v_tbl = ee.fit_pool_depth_oof(
                    pri_v.assign(quarter="2020Q1"), "2099Q1", quantile=0.25
                )
            else:
                v_tbl = {"__global__": 25_000_000.0}
            for idx_c in np.flatnonzero(cur_m):
                v_hat_col[idx_c] = float(
                    v_tbl.get(str(tier_arr[idx_c]), v_tbl.get("__global__", 25_000_000.0))
                )

        sc_hit = (
            np.isin(q_arr, list(scored_quarters))
            & hit_arr
            & (~bdf["floor_bound"].to_numpy(bool))
            & np.isfinite(p_blend_0a)
            & (p_blend_0a > 0.0)
        )
        if sc_hit.any():
            sub_h = bdf.loc[sc_hit].copy()
            sub_h["p_0a_b"] = p_blend_0a[sc_hit]
            sub_h["p_leg_b"] = p_blend_leg[sc_hit]
            sub_h = sub_h.drop_duplicates("race_id", keep="first")
            m_cl = pd.Series(
                (sub_h["race_date"].astype(str) + ":" + sub_h["venue"].astype(str)).to_numpy(),
                index=sub_h["race_id"].astype(str).to_numpy(),
            )
            ll_0a = pd.Series(
                -np.log(np.clip(sub_h["p_0a_b"].to_numpy(float), 1e-12, 1.0)),
                index=sub_h["race_id"].astype(str).to_numpy(),
            )
            ll_qp = pd.Series(
                -np.log(np.clip(sub_h["q_pool"].to_numpy(float), 1e-12, 1.0)),
                index=sub_h["race_id"].astype(str).to_numpy(),
            )
            iv_qp = paired_bootstrap(
                ll_qp - ll_0a, m_cl, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED + 31
            )
            row_ll: dict[str, Any] = {
                "pool": pool,
                "n_races": int(len(sub_h)),
                "ll_0a_blend": float(ll_0a.mean()),
                "ll_q_pool": float(ll_qp.mean()),
                "gain_vs_q_pool_nats": float(iv_qp.mean),
                "gain_vs_q_pool_ci_lo": float(iv_qp.lo),
                "gain_vs_1307_nats": np.nan,
                "gain_vs_1307_ci_lo": np.nan,
                "gate1_pass": False,
            }
            ok_l = np.isfinite(sub_h["p_leg_b"].to_numpy(float)) & (
                sub_h["p_leg_b"].to_numpy(float) > 0.0
            )
            if int(ok_l.sum()) >= 50:
                sh_l = sub_h.loc[ok_l]
                ll_0a_l = pd.Series(
                    -np.log(np.clip(sh_l["p_0a_b"].to_numpy(float), 1e-12, 1.0)),
                    index=sh_l["race_id"].astype(str).to_numpy(),
                )
                ll_1307 = pd.Series(
                    -np.log(np.clip(sh_l["p_leg_b"].to_numpy(float), 1e-12, 1.0)),
                    index=sh_l["race_id"].astype(str).to_numpy(),
                )
                iv_1307 = paired_bootstrap(
                    ll_1307 - ll_0a_l,
                    m_cl.reindex(ll_0a_l.index),
                    n_boot=n_boot,
                    level=level,
                    seed=BOOTSTRAP_SEED + 41,
                )
                row_ll["ll_1307_blend"] = float(ll_1307.mean())
                row_ll["gain_vs_1307_nats"] = float(iv_1307.mean)
                row_ll["gain_vs_1307_ci_lo"] = float(iv_1307.lo)
                row_ll["gate1_pass"] = bool(iv_1307.lo > 0.0 and iv_qp.lo > 0.0)
            else:
                row_ll["gate1_pass"] = bool(iv_qp.lo > 0.0)
            logloss_rows.append(row_ll)

        edges = ee.EXACTA_ODDS_EDGES if pool == "FORECAST" else ee.TRIO_ODDS_EDGES
        bands_idx = ee._odds_band(bdf["odds_d"].to_numpy(float), edges)
        n_b = len(edges) + 1
        kappa_p = np.ones(len(bdf), dtype=float)
        sigma_d = np.full(len(bdf), 0.25, dtype=float)

        ln_qd = np.log(np.clip(q_pool_d, 1e-9, 1.0))
        ln_qf = np.log(np.clip(q_final, 1e-9, 1.0))
        drift_sq = np.where(
            np.isfinite(q_pool_d) & (q_pool_d > 0) & np.isfinite(q_final) & (q_final > 0),
            np.square(ln_qf - ln_qd),
            np.nan,
        )
        odds_d_arr = bdf["odds_d"].to_numpy(float)
        paid_hit = hit_arr & np.isfinite(div_arr) & (div_arr > 0) & (odds_d_arr > 0)
        pay_ratio = np.where(paid_hit, (div_arr / 100.0) / np.maximum(odds_d_arr, 1.1), np.nan)
        w0 = 30.0

        for q_k in scored_quarters:
            cur_m = q_arr == str(q_k)
            if not cur_m.any():
                continue
            cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
            pri_m = (q_arr < str(q_k)) & (rd_arr <= cut_iso)

            ph = pri_m & paid_hit
            g_kap = float(np.clip(np.mean(pay_ratio[ph]), 0.75, 1.25)) if ph.any() else 1.0
            cnt_h = np.bincount(bands_idx[ph], minlength=n_b).astype(float)
            sum_h = np.bincount(
                bands_idx[ph], weights=np.clip(pay_ratio[ph], 0.25, 3.0), minlength=n_b
            )
            kb = np.clip((sum_h + w0 * g_kap) / (cnt_h + w0), 0.70, 1.30)
            kappa_p[cur_m] = kb[bands_idx[cur_m]]

            pd_ok = pri_m & np.isfinite(drift_sq)
            g_var = float(np.clip(np.mean(drift_sq[pd_ok]), 0.01, 1.0)) if pd_ok.any() else 0.0625
            cnt_d = np.bincount(bands_idx[pd_ok], minlength=n_b).astype(float)
            sum_d = np.bincount(
                bands_idx[pd_ok], weights=np.clip(drift_sq[pd_ok], 0.0, 2.25), minlength=n_b
            )
            sb = np.sqrt(np.clip((sum_d + w0 * g_var) / (cnt_d + w0), 0.005, 1.0))
            sigma_d[cur_m] = sb[bands_idx[cur_m]]

        hids_col: list[str] = []
        agree_col = np.zeros(len(bdf), dtype=float)
        for idx_r, (r_s, c_s) in enumerate(zip(rids_b, combs_b, strict=True)):
            hmap = hno_to_hid_race.get(r_s, {})
            nos_c = [int(x) for x in c_s.split(",")]
            hids_col.append("|".join(hmap.get(n_i, f"h{n_i}") for n_i in nos_c))
            agree_col[idx_r] = float(np.mean([agree_map.get((r_s, n_i), 0.0) for n_i in nos_c]))

        bdf["horse_ids"] = hids_col
        bdf["agree_score"] = agree_col
        bdf["v_hat_pool"] = v_hat_col
        bdf["kappa_pair_oof"] = kappa_p
        bdf["sigma_drift"] = sigma_d
        odds_eff = np.maximum(1.1, odds_d_arr * kappa_p)
        bdf["odds_eff_d"] = odds_eff
        p_safe = np.where(np.isfinite(p_blend_0a), p_blend_0a, 0.0)
        bdf["ev_raw"] = p_safe * odds_eff
        bdf["sd_ticket"] = np.sqrt(np.maximum(p_safe * (1.0 - p_safe), 1e-12)) * odds_eff

        for meta_col in (
            "sub_regime",
            "fine_class",
            "weight_type",
            "is_filly_only",
            "rno_band",
            "venue_tier",
            "field_band",
        ):
            bdf[meta_col] = [race_meta_map[r][meta_col] for r in rids_b]
        bdf["flow_align"] = 0.0
        bdf["intraday_draw_ae"] = 0.0
        bdf["intraday_front_ae"] = 0.0
        bdf["k_places"] = 3

        keep_c = np.isfinite(bdf["ev_raw"].to_numpy(float)) & (
            bdf["ev_raw"].to_numpy(float) >= 0.65
        )
        bdf_sub = bdf.loc[keep_c].reset_index(drop=True)
        bdf_sub = ecd.attach_ticket_dml_confidence(bdf_sub, dml_runners_t3)

        log(
            f"[v3-exotics] fitting < q 7d-embargo 2D meta-calibrator for {pool} "
            f"({len(bdf_sub):,} rows)..."
        )
        cal_df = ds3.fit_v3_pool_meta_calibrator_oof(
            bdf_sub, pool=pool, quarters=scored_quarters, embargo_days=7
        )
        cal_scored = cal_df[cal_df["quarter"].astype(str).isin(set(scored_quarters))].reset_index(
            drop=True
        )
        calibrated_exotics.append(cal_scored)

    exotic_df = (
        pd.concat(calibrated_exotics, ignore_index=True) if calibrated_exotics else pd.DataFrame()
    )
    return exotic_df, pd.DataFrame(logloss_rows)


_V3_FORK_CTX: dict[str, Any] = {}


def _solve_variant_worker(v_idx: int) -> tuple[str, pd.DataFrame]:
    v: ds3.V3VariantSpec = _V3_FORK_CTX["variants"][v_idx]
    scored_quarters: list[str] = _V3_FORK_CTX["scored_quarters"]
    t3_base_by_r: dict[str, pd.DataFrame] = _V3_FORK_CTX["t3_base_by_r"]
    t3_fine_by_r: dict[str, pd.DataFrame] = _V3_FORK_CTX["t3_fine_by_r"]
    bet_by_r: dict[str, pd.DataFrame] = _V3_FORK_CTX["bet_by_r"]
    cards_t3: dict[str, ds3.DualStageOrderingCard] = _V3_FORK_CTX["cards_t3"]
    cards_bet: dict[str, ds3.DualStageOrderingCard] = _V3_FORK_CTX["cards_bet"]
    kappa_sched: dict[tuple[str, bool, str], dict[str, float]] = _V3_FORK_CTX["kappa_sched"]
    race_quarter: dict[str, str] = _V3_FORK_CTX["race_quarter"]

    t3_source = t3_fine_by_r if v.place_fine_bands else t3_base_by_r
    is_flat = v.risk_scale_yen <= 0.0
    selected_parts: list[pd.DataFrame] = []

    if v.horizon_mode == "two_pass_t3_bet":
        p1_caps = {"WIN": v.max_win_dutch, "BRACKET_QUINELLA": v.max_waku_dutch}
        p2_caps = {"PLACE": v.max_place_dutch, "QUINELLA": v.max_quinella_dutch}
        all_rids = sorted(set(t3_source) | set(bet_by_r))
        for rid in all_rids:
            q_r = race_quarter.get(rid, scored_quarters[-1])
            kap = (
                0.50
                if v.kappa_mode == "fixed_0.5"
                else kappa_sched.get(("two_pass", v.place_fine_bands, q_r), {})
            )
            p1_df = t3_source.get(rid)
            prior_p1: pd.DataFrame | None = None
            if p1_df is not None and not p1_df.empty:
                p1_sub = p1_df[p1_df["pool"].isin(("WIN", "BRACKET_QUINELLA"))].reset_index(
                    drop=True
                )
                if not p1_sub.empty:
                    st1 = ds3.solve_race_stakes_v3(
                        p1_sub,
                        ord_card=cards_t3.get(rid),
                        risk_scale_yen=v.risk_scale_yen,
                        flat_1000=is_flat,
                        max_stake_yen=v.max_stake_yen,
                        kappa_by_pool=kap,
                        pool_caps=p1_caps,
                        max_tickets=v.max_tickets,
                    )
                    if np.any(st1 > 0):
                        sel1 = p1_sub.loc[st1 > 0].copy()
                        sel1["stake_yen"] = st1[st1 > 0].astype(float)
                        selected_parts.append(sel1)
                        prior_p1 = sel1

            p2_df = bet_by_r.get(rid)
            if p2_df is not None and not p2_df.empty:
                st2 = ds3.solve_race_stakes_v3(
                    p2_df,
                    prior_tickets=prior_p1,
                    ord_card=cards_bet.get(rid) or cards_t3.get(rid),
                    risk_scale_yen=v.risk_scale_yen,
                    flat_1000=is_flat,
                    max_stake_yen=v.max_stake_yen,
                    kappa_by_pool=kap,
                    pool_caps=p2_caps,
                    max_tickets=v.max_tickets,
                )
                if np.any(st2 > 0):
                    sel2 = p2_df.loc[st2 > 0].copy()
                    sel2["stake_yen"] = st2[st2 > 0].astype(float)
                    selected_parts.append(sel2)
    else:
        caps = {
            "WIN": v.max_win_dutch if "WIN" in v.pools else 0,
            "BRACKET_QUINELLA": v.max_waku_dutch if "BRACKET_QUINELLA" in v.pools else 0,
            "PLACE": v.max_place_dutch if "PLACE" in v.pools else 0,
            "QUINELLA": v.max_quinella_dutch if "QUINELLA" in v.pools else 0,
            "FORECAST": v.max_forecast_wheel if "FORECAST" in v.pools else 0,
            "TRIO": v.max_trio_wheel if "TRIO" in v.pools else 0,
        }
        pool_key = f"{len(v.pools)}p"
        for rid, rdf in t3_source.items():
            q_r = race_quarter.get(rid, scored_quarters[-1])
            kap = (
                0.50
                if v.kappa_mode == "fixed_0.5"
                else kappa_sched.get((pool_key, v.place_fine_bands, q_r), {})
            )
            st = ds3.solve_race_stakes_v3(
                rdf,
                ord_card=cards_t3.get(rid),
                risk_scale_yen=v.risk_scale_yen,
                flat_1000=is_flat,
                max_stake_yen=v.max_stake_yen,
                kappa_by_pool=kap,
                pool_caps=caps,
                max_tickets=v.max_tickets,
            )
            if np.any(st > 0):
                sel = rdf.loc[st > 0].copy()
                sel["stake_yen"] = st[st > 0].astype(float)
                selected_parts.append(sel)

    if not selected_parts:
        return v.name, pd.DataFrame()
    out_df = pd.concat(selected_parts, ignore_index=True)
    out_df["gross_return_yen"] = ds3.settle_dynamic_tickets_v3(
        out_df, max_stake_yen=v.max_stake_yen
    )
    return v.name, out_df


def run_study(
    *,
    spec: Mapping[str, Any] | None = None,
    registry: Registry | None = None,
    out_dir: Path | None = None,
    workers: int | None = None,
    log: Callable[[str], None] | None = None,
) -> V3RunOutcome:
    """Execute the full pre-registered `japan-dynamic-staking-v3` study."""
    t0 = time.perf_counter()
    say = log or (lambda m: print(m, file=sys.stderr, flush=True))
    safe_out = (
        paths.reports_dir()
        if out_dir is None
        else paths.outside_repo(Path(out_dir), what="out_dir")
    )
    reg = default_registry(COUNTRY) if registry is None else registry
    spec_dict = study_spec() if spec is None else dict(spec)
    fam_id = str(spec_dict["family_id"])
    git_sha = _git_sha()
    spec_hash = reg.freeze_family(fam_id, spec_dict)
    ds3.require_frozen_v3_spec(reg, spec_dict)
    stem = f"{fam_id}-{spec_hash[:16]}"
    builds = _frame_builds(spec_dict, registry=reg)

    scored_quarters = [str(q) for q in spec_dict["quarters"]]
    all_q_with_burn = sorted({*wrr.scored_quarters()[3:], *scored_quarters})
    years = sorted({int(q[:4]) for q in all_q_with_burn})
    base_models = paths.data_dir() / "features" / "japan" / "models"
    up = spec_dict.get("upstream_ref") or {}

    say(
        f"[v3] loading runs, card & 6-pool y_price across {years[0]}..{years[-1]} "
        "(0 holdout opens)..."
    )
    run_parts: list[pd.DataFrame] = []
    race_meta_map: dict[str, dict[str, Any]] = {}
    exotic_pool_map: dict[str, dict[str, float]] = {"FORECAST": {}, "TRIO": {}}
    exotic_div_map: dict[str, dict[tuple[str, str], float]] = {"FORECAST": {}, "TRIO": {}}
    exotic_ref_set: dict[str, set[tuple[str, str]]] = {"FORECAST": set(), "TRIO": set()}
    exotic_settled: dict[str, set[str]] = {"FORECAST": set(), "TRIO": set()}

    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        rpath = frame_dir() / "long" / "runs" / f"{year}.parquet"
        if not rpath.is_file():
            continue
        r_names = set(pq.read_schema(rpath).names)
        opt_cols = [
            c
            for c in (
                "jurisdiction",
                "bracket",
                "race_class",
                "race_class_raw",
                "surface",
                "race_no",
                "post_utc",
            )
            if c in r_names
        ]
        runs = wrr._read(
            rpath,
            [*KEYS, "race_date", "venue", "horse_no", "finish_pos", "is_scratched", *opt_cols],
            development_filter(COUNTRY, start, end),
        )
        if "jurisdiction" in runs.columns:
            runs = runs[runs["jurisdiction"].astype(str) == "jra"].reset_index(drop=True)
        if runs.empty:
            continue
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        run_parts.append(runs)
        rids_y = runs["race_id"].unique().tolist()

        cpath = frame_dir() / "runners" / "card" / f"{year:04d}.parquet"
        card_first: dict[str, Any] = {}
        if cpath.is_file():
            c_names = set(pq.read_schema(cpath).names)
            c_cols = [
                c
                for c in (
                    "race_id",
                    "post_utc",
                    "race_no",
                    "race_class",
                    "race_class_raw",
                    "surface",
                    "weight_type",
                    "sex_restriction",
                )
                if c in c_names
            ]
            cdf = wrr._read(cpath, c_cols, ds.field("race_id").isin(rids_y))
            cdf["race_id"] = cdf["race_id"].astype(str)
            for row in cdf.drop_duplicates("race_id").to_dict("records"):
                card_first[str(row["race_id"])] = row

        spine_post: dict[str, Any] = {}
        spath = frame_dir() / "runners" / "spine" / f"{year}.parquet"
        if spath.is_file():
            s_names = set(pq.read_schema(spath).names)
            if {"race_id", "post_utc"}.issubset(s_names):
                sdf = wrr._read(
                    spath, ["race_id", "post_utc"], ds.field("race_id").isin(rids_y)
                ).drop_duplicates("race_id")
                for s_rid, s_pt in zip(sdf["race_id"].astype(str), sdf["post_utc"], strict=True):
                    if pd.notna(s_pt):
                        spine_post[s_rid] = s_pt

        for rid, grp in runs.groupby("race_id", sort=False):
            rid_s = str(rid)
            crow = card_first.get(rid_s, {})
            d_raw = grp["race_date"].iloc[0]
            d_obj = (
                d_raw.date() if isinstance(d_raw, pd.Timestamp) else pd.Timestamp(str(d_raw)).date()
            )
            q_str = f"{d_obj.year}Q{(d_obj.month - 1) // 3 + 1}"
            ven = str(grp["venue"].iloc[0]).upper()
            rno_v = crow.get(
                "race_no", grp["race_no"].iloc[0] if "race_no" in grp.columns else None
            )
            rno_i = (
                int(rno_v) if rno_v is not None and pd.notna(rno_v) else int(rid_s.split(":")[-1])
            )
            p_raw = spine_post.get(
                rid_s,
                crow.get(
                    "post_utc", grp["post_utc"].iloc[0] if "post_utc" in grp.columns else None
                ),
            )
            p_ts = pd.to_datetime(p_raw, utc=True, errors="coerce") if p_raw is not None else pd.NaT

            rc = str(
                crow.get("race_class")
                or (grp["race_class"].iloc[0] if "race_class" in grp.columns else "")
                or ""
            )
            rc_raw = crow.get("race_class_raw") or (
                grp["race_class_raw"].iloc[0] if "race_class_raw" in grp.columns else None
            )
            rc_raw_s = str(rc_raw) if rc_raw is not None and pd.notna(rc_raw) else None
            surf = str(
                crow.get("surface")
                or (grp["surface"].iloc[0] if "surface" in grp.columns else "turf")
                or "turf"
            ).lower()
            is_jump = "jump" in surf or "obst" in surf or "障害" in (rc_raw_s or "")
            n_st = int((~grp["is_scratched"].fillna(False).to_numpy(bool)).sum())
            is_2yo = "2歳" in (rc_raw_s or "") or "2yo" in rc.lower()
            pr_map = {
                p: float(
                    pfo.resolve_race_payout_rate(
                        day=d_obj,
                        venue=ven,
                        race_no=rno_i,
                        pool=p,
                        race_class_raw=rc_raw_s,
                        is_2yo_only=is_2yo,
                    ).payout_rate
                )
                for p in ds3.SIX_POOLS
            }
            sex_r = str(crow.get("sex_restriction") or "")
            is_filly = (
                1.0
                if ("牝" in sex_r or "filly" in sex_r.lower() or "牝" in (rc_raw_s or ""))
                else 0.0
            )
            race_meta_map[rid_s] = {
                "race_date": d_obj.isoformat(),
                "race_date_obj": d_obj,
                "quarter": q_str,
                "venue": ven,
                "race_no": rno_i,
                "post_ts": p_ts,
                "post_utc": p_ts.isoformat() if pd.notna(p_ts) else None,
                "is_jump": is_jump,
                "class_tier": _classify_tier(rc or (rc_raw_s or "")),
                "sub_regime": sd.classify_sub_regime(
                    rc or (rc_raw_s or ""), "dirt" if "dirt" in surf else "turf", 0.0
                ),
                "fine_class": rmc.classify_fine_class(rc, rc_raw_s),
                "weight_type": rmc.classify_weight_type(crow.get("weight_type", "set")),
                "is_filly_only": is_filly,
                "rno_band": rmc.classify_rno_band(rno_i),
                "venue_tier": rmc.classify_venue_tier(ven),
                "field_band": rmc.classify_field_band(max(n_st, 2)),
                "payout_rates": pr_map,
            }

        yp_path = frame_dir() / "runners" / "y_price" / f"{year}.parquet"
        yp_schema = set(pq.read_schema(yp_path).names)
        want_yp = [
            c
            for c in (
                *KEYS,
                "y_pool_yen_forecast",
                "y_div_forecast_combinations",
                "y_div_forecast_yen",
                "y_div_forecast_refund",
                "y_pool_yen_trio",
                "y_div_trio_combinations",
                "y_div_trio_yen",
                "y_div_trio_refund",
            )
            if c in yp_schema
        ]
        yp = wrr._read(yp_path, want_yp, ds.field("race_id").isin(rids_y))
        yp["race_id"] = yp["race_id"].astype(str)
        yp_race = yp.drop_duplicates("race_id")
        for ex_pool in ("FORECAST", "TRIO"):
            pm, dm, rs, sr = eer._parse_exotic_yprice(yp_race, ex_pool)
            exotic_pool_map[ex_pool].update(pm)
            exotic_div_map[ex_pool].update(dm)
            exotic_ref_set[ex_pool].update(rs)
            exotic_settled[ex_pool].update(sr)

    runs_all = pd.concat(run_parts, ignore_index=True)

    from horsetrack.countries.japan.studies import dynamic_staking_v2_run as ds2r

    say("[v3] loading 0a dual_stage_order cards & #1370 4-pool OOF parquets...")
    cards_t3, runners_0a_t3 = _load_0a_ordering_cards(
        base_models,
        "T-3",
        all_q_with_burn,
        runs_all,
        dual_stage_family=str(up.get("dual_stage_family", "japan-dual-stage-order-v1")),
        registry=reg,
    )
    cards_bet, _ = _load_0a_ordering_cards(
        base_models,
        "BET",
        scored_quarters,
        runs_all,
        dual_stage_family=str(up.get("dual_stage_family", "japan-dual-stage-order-v1")),
        registry=reg,
    )

    cands_4p, _, _ = ds2r._load_candidates_and_orderings(
        {
            "quarters": scored_quarters,
            "upstream_ref": {
                "meta_cal_family": str(
                    up.get("meta_cal_family", "japan-regime-meta-calibrator-v1")
                ),
                "dual_stage_family": str(up.get("dual_stage_family", "japan-dual-stage-order-v1")),
                "pl_family_id": str(up.get("pl_family_id", "japan-gbm-blend-pl-v1")),
            },
        },
        pl_ordering="chosen",
        registry=reg,
        log=say,
    )
    for dec_k in ("T-3", "BET"):
        df_d = cands_4p[dec_k]
        rids_d = df_d["race_id"].astype(str).tolist()
        df_d["venue"] = [
            race_meta_map.get(r, {}).get("venue")
            or (r.split(":")[2] if r.count(":") >= 2 else "TOK")
            for r in rids_d
        ]
        df_d["race_no"] = [
            int(
                race_meta_map.get(r, {}).get("race_no")
                or (int(r.split(":")[-1]) if r.split(":")[-1].isdigit() else 6)
            )
            for r in rids_d
        ]
        df_d["post_utc"] = [race_meta_map.get(r, {}).get("post_utc") for r in rids_d]
        if "dividend_yen" not in df_d.columns and "dividend" in df_d.columns:
            df_d["dividend_yen"] = df_d["dividend"]
        if "pool_total_yen" not in df_d.columns and "pool_yen" in df_d.columns:
            df_d["pool_total_yen"] = df_d["pool_yen"]

    ev_cal_dir = mrr._resolve_export_dir(
        base_models / "ev_calibration_dml",
        "T-3",
        family_id=str(up.get("ev_cal_family", "japan-ev-calibration-dml-v1")),
        registry=reg,
    )
    dml_parts: list[pd.DataFrame] = []
    for q in all_q_with_burn:
        qf = ev_cal_dir / q / "calibrated-candidates.parquet"
        if not qf.is_file():
            qf = ev_cal_dir / f"{q}.parquet"
        if qf.is_file():
            dq = pd.read_parquet(qf, columns=["race_id", "pool", "ticket_key", "conf_dml"])
            dq = dq[dq["pool"] == "WIN"].rename(columns={"ticket_key": "horse_id"})
            dml_parts.append(dq[["race_id", "horse_id", "conf_dml"]])
    t3_win_dml = cands_4p["T-3"][cands_4p["T-3"]["pool"] == "WIN"][
        ["race_id", "ticket_key", "conf_dml"]
    ].rename(columns={"ticket_key": "horse_id"})
    if not t3_win_dml.empty:
        dml_parts.append(t3_win_dml)
    dml_runners_t3 = (
        pd.concat(dml_parts, ignore_index=True).drop_duplicates(["race_id", "horse_id"])
        if dml_parts
        else pd.DataFrame(columns=["race_id", "horse_id", "conf_dml"])
    )
    if not runners_0a_t3.empty and not dml_runners_t3.empty:
        dml_runners_t3 = dml_runners_t3.merge(
            runners_0a_t3[["race_id", "horse_id", "u_1"]].rename(columns={"u_1": "u"}),
            on=["race_id", "horse_id"],
            how="left",
        )

    legacy_t3: pd.DataFrame | None = None
    try:
        from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

        pl_fam = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))
        pl_ord = resolve_chosen_ordering(pl_fam, registry=reg)
        leg_raw = eer._load_ordering_runners(
            "T-3",
            model_root=base_models / "gbm_softmax",
            family_id=pl_fam,
            ordering=pl_ord,
            quarters=all_q_with_burn,
            registry=reg,
        )
        leg_raw = leg_raw.merge(
            runs_all[["race_id", "horse_id", "horse_no"]].drop_duplicates(["race_id", "horse_id"]),
            on=["race_id", "horse_id"],
            how="inner",
        )
        legacy_t3 = leg_raw
    except Exception as exc:
        say(
            f"[v3] note: legacy #1307 T-3 ordering unavailable for Gate 1 ({exc}); "
            "using q_pool baseline"
        )

    say("[v3] fitting fine-band PLACE T-3 meta-calibrator (true causal E[D|hit])...")
    t3_4p = cands_4p["T-3"]
    pl_t3 = t3_4p[t3_4p["pool"] == "PLACE"].copy().reset_index(drop=True)
    if not pl_t3.empty and not runners_0a_t3.empty:
        p_top3_map = {
            (str(r), str(h)): float(p3)
            for r, h, p3 in zip(
                runners_0a_t3["race_id"],
                runners_0a_t3["horse_id"],
                pd.to_numeric(runners_0a_t3.get("p_top3", np.nan), errors="coerce").to_numpy(float),
                strict=True,
            )
            if np.isfinite(p3) and p3 > 0.0
        }
        q_pl_d = pd.to_numeric(pl_t3["q_pool_d"], errors="coerce").fillna(0.20).to_numpy(float)
        p_est = np.array(
            [
                0.5 * p_top3_map.get((str(r), str(tk)), q_v) + 0.5 * q_v
                for r, tk, q_v in zip(pl_t3["race_id"], pl_t3["ticket_key"], q_pl_d, strict=True)
            ],
            dtype=float,
        )
        pl_t3["odds_eff_d"] = ds3.compute_place_expected_dividend(
            pl_t3["ev_raw"].to_numpy(float),
            p_est,
            fallback_odds=pl_t3["odds_eff_d"].to_numpy(float),
        )
    pl_t3_fine = ds3.fit_v3_pool_meta_calibrator_oof(
        pl_t3, pool="PLACE", quarters=scored_quarters, place_fine=True, embargo_days=7
    )

    exotic_settlement = {
        p: (exotic_pool_map[p], exotic_div_map[p], exotic_ref_set[p], exotic_settled[p])
        for p in ("FORECAST", "TRIO")
    }
    exotic_t3, exotic_logloss = _build_exotic_candidates_and_gate1(
        quarters_with_burnin=all_q_with_burn,
        scored_quarters=scored_quarters,
        cards_t3=cards_t3,
        runners_0a=runners_0a_t3,
        legacy_runners_t3=legacy_t3,
        dml_runners_t3=dml_runners_t3,
        race_meta_map=race_meta_map,
        exotic_settlement=exotic_settlement,
        n_boot=int(spec_dict["bootstrap"]["n_boot"]),
        level=float(spec_dict["bootstrap"]["level"]),
        log=say,
    )
    if not exotic_t3.empty:
        exotic_t3["post_utc"] = [
            race_meta_map.get(str(r), {}).get("post_utc") for r in exotic_t3["race_id"].astype(str)
        ]

    common_cols = [
        "quarter",
        "race_id",
        "race_date",
        "venue",
        "race_no",
        "post_utc",
        "pool",
        "ticket_key",
        "horse_ids",
        "ev_raw",
        "ev_meta_post",
        "se_meta_est",
        "sd_ticket",
        "odds_eff_d",
        "v_hat_pool",
        "payout_rate_race",
        "k_places",
        "conf_dml",
        "is_jump",
        "floor_bound",
        "starter",
        "refunded",
        "hit",
        "dividend_yen",
        "pool_total_yen",
    ]

    def _align_cols(df_in: pd.DataFrame) -> pd.DataFrame:
        if df_in.empty:
            return pd.DataFrame(columns=common_cols)
        out_c = df_in.copy()
        for col in common_cols:
            if col not in out_c.columns:
                out_c[col] = np.nan
        return out_c[common_cols]

    t3_4p_al = _align_cols(t3_4p)
    ex_al = _align_cols(exotic_t3)
    t3_6p_base = (
        pd.concat([t3_4p_al, ex_al], ignore_index=True) if not ex_al.empty else t3_4p_al.copy()
    )
    t3_6p_fine = pd.concat(
        [
            t3_4p_al[t3_4p_al["pool"] != "PLACE"],
            _align_cols(pl_t3_fine),
            ex_al,
        ],
        ignore_index=True,
    )
    bet_2p = _align_cols(cands_4p["BET"][cands_4p["BET"]["pool"].isin(("PLACE", "QUINELLA"))])

    say("[v3] computing < q 7d-embargo DerSimonian-Laird EB per-pool kappa schedules...")
    kappa_sched: dict[tuple[str, bool, str], dict[str, float]] = {}
    kappa_rows: list[dict[str, Any]] = []
    two_pass_src = pd.concat(
        [t3_4p_al[t3_4p_al["pool"].isin(("WIN", "BRACKET_QUINELLA"))], bet_2p], ignore_index=True
    )
    for q_k in scored_quarters:
        k_2p = ds3.fit_expanding_eb_pool_kappa(
            two_pass_src, target_quarter=q_k, pools=ds3.CORE_4_POOLS, embargo_days=7
        )
        kappa_sched[("two_pass", False, q_k)] = k_2p
        for fine_b, src_df in ((False, t3_6p_base), (True, t3_6p_fine)):
            for p_key, p_tup in (
                ("4p", ds3.CORE_4_POOLS),
                ("5p", ds3.FIVE_POOLS),
                ("6p", ds3.SIX_POOLS),
            ):
                k_map = ds3.fit_expanding_eb_pool_kappa(
                    src_df[src_df["pool"].isin(p_tup)],
                    target_quarter=q_k,
                    pools=p_tup,
                    embargo_days=7,
                )
                kappa_sched[(p_key, fine_b, q_k)] = k_map
                if not fine_b and p_key == "6p":
                    kappa_rows.append({"quarter": q_k, **k_map})

    def _prefilter_by_race(df_in: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if df_in.empty:
            return {}
        ev = pd.to_numeric(df_in["ev_meta_post"], errors="coerce").to_numpy(float)
        dml = pd.to_numeric(df_in["conf_dml"], errors="coerce").fillna(0.0).to_numpy(float)
        nj = ~df_in["is_jump"].fillna(False).to_numpy(bool)
        nf = ~df_in["floor_bound"].fillna(False).to_numpy(bool)
        ok = np.isfinite(ev) & (ev > 1.0) & (dml > 0.0) & nj & nf
        sub = df_in.loc[ok].reset_index(drop=True)
        return {str(r): g.reset_index(drop=True) for r, g in sub.groupby("race_id", sort=False)}

    t3_base_by_r = _prefilter_by_race(t3_6p_base)
    t3_fine_by_r = _prefilter_by_race(t3_6p_fine)
    bet_by_r = _prefilter_by_race(bet_2p)
    race_quarter = {rid: str(m["quarter"]) for rid, m in race_meta_map.items()}

    all_meetings = pd.Index(
        sorted(
            {
                f"{m['race_date']}:{m['venue']}"
                for m in race_meta_map.values()
                if str(m["quarter"]) in set(scored_quarters) and not bool(m["is_jump"])
            }
        ),
        name="meeting_key",
    )

    variants = ds3.all_v3_variant_specs()
    _V3_FORK_CTX.clear()
    _V3_FORK_CTX.update(
        variants=variants,
        scored_quarters=scored_quarters,
        t3_base_by_r=t3_base_by_r,
        t3_fine_by_r=t3_fine_by_r,
        bet_by_r=bet_by_r,
        cards_t3=cards_t3,
        cards_bet=cards_bet,
        kappa_sched=kappa_sched,
        race_quarter=race_quarter,
    )

    n_workers = workers or (
        min(len(variants), os.cpu_count() or 4) if sys.platform == "linux" else 1
    )
    say(
        f"[v3] solving {len(variants)} portfolio variants across "
        f"{len(all_meetings):,} meetings (workers={n_workers})..."
    )
    selected_by_variant: dict[str, pd.DataFrame] = {}
    if n_workers > 1 and sys.platform == "linux":
        ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for v_name, sel_df in ex.map(_solve_variant_worker, range(len(variants))):
                selected_by_variant[v_name] = sel_df
    else:
        for idx_v in range(len(variants)):
            v_name, sel_df = _solve_variant_worker(idx_v)
            selected_by_variant[v_name] = sel_df

    n_boot = int(spec_dict["bootstrap"]["n_boot"])
    level = float(spec_dict["bootstrap"]["level"])
    ret_rows: list[dict[str, Any]] = []
    net_cols: dict[str, pd.Series] = {}
    records: list[RunRecord] = []

    for idx_v, v in enumerate(variants):
        sel_df = selected_by_variant[v.name]
        summ, net_m = ds3.summarise_v3_tickets(
            sel_df,
            all_meetings=all_meetings,
            n_boot=n_boot,
            level=level,
            seed=BOOTSTRAP_SEED + idx_v,
        )
        ret_rows.append(
            {
                "variant": v.name,
                "horizon_mode": v.horizon_mode,
                "n_pools": len(v.pools),
                "kappa_mode": v.kappa_mode,
                "risk_scale_yen": v.risk_scale_yen,
                "max_win_dutch": v.max_win_dutch,
                "max_waku_dutch": v.max_waku_dutch,
                **summ,
            }
        )
        net_cols[v.name] = net_m
        records.append(
            RunRecord(
                hypothesis_id=f"E{ds3.TICKET}",
                family_id=fam_id,
                variant=v.name,
                ticket=ds3.TICKET,
                git_sha=git_sha,
                data_builds=builds,
                sources=SOURCES,
                fold_scheme=f"walk-forward-quarters-{scored_quarters[0]}-{scored_quarters[-1]}",
                components={
                    "ordering": "dual_stage_order_0a",
                    "meta_calibrator": "regime_meta_calibrator_v3",
                    "solver": "marginal_concave_cov_v3",
                },
                params={
                    "horizon_mode": v.horizon_mode,
                    "pools": list(v.pools),
                    "place_fine_bands": v.place_fine_bands,
                    "kappa_mode": v.kappa_mode,
                    "risk_scale_yen": v.risk_scale_yen,
                    "max_win_dutch": v.max_win_dutch,
                    "max_waku_dutch": v.max_waku_dutch,
                    "max_forecast_wheel": v.max_forecast_wheel,
                    "max_trio_wheel": v.max_trio_wheel,
                    "max_stake_yen": v.max_stake_yen,
                },
                metrics=(
                    FoldMetric(
                        fold="all",
                        metric="return_per_100",
                        value=(
                            float(summ["return_per_100"])
                            if np.isfinite(summ["return_per_100"])
                            else 0.0
                        ),
                        lo=float(summ["ci_lo"]) if np.isfinite(summ["ci_lo"]) else None,
                        hi=float(summ["ci_hi"]) if np.isfinite(summ["ci_hi"]) else None,
                        n=int(summ["n_bets"]),
                    ),
                    FoldMetric(
                        fold="all",
                        metric="net_per_meeting_yen",
                        value=float(summ["net_per_meeting_yen"]),
                        lo=float(summ["net_ci_lo_yen"]),
                        hi=float(summ["net_ci_hi_yen"]),
                        n=len(all_meetings),
                    ),
                    FoldMetric(
                        fold="all",
                        metric="daily_sharpe",
                        value=float(summ["daily_sharpe"]),
                        lo=None,
                        hi=None,
                        n=int(summ["n_days"]),
                    ),
                ),
                status="scored",
            )
        )

    reg.append_many(records)
    reg.verify()

    net_matrix = pd.DataFrame(net_cols, index=all_meetings)
    losses_matrix = -net_matrix.astype(float)
    say("[v3] running 10,000-rep Hansen SPA, Romano-Wolf StepM & paired portfolio contrasts...")
    zero_bench = pd.Series(0.0, index=all_meetings)
    clusters_ser = pd.Series(all_meetings.to_numpy(), index=all_meetings)
    order_ser = pd.Series(
        pd.to_datetime([str(m)[:10] for m in all_meetings]),
        index=all_meetings,
    )
    eff_block = min(ds3.BLOCK_SIZE, max(1, len(all_meetings) // 2))
    spa = snooping.spa(
        zero_bench,
        losses_matrix,
        clusters=clusters_ser,
        order=order_ser,
        block_size=eff_block,
        n_boot=n_boot,
        seed=BOOTSTRAP_SEED,
        registry=reg,
        family_id=fam_id,
    )
    stepm = snooping.stepm(
        zero_bench,
        losses_matrix,
        clusters=clusters_ser,
        order=order_ser,
        block_size=eff_block,
        n_boot=n_boot,
        seed=BOOTSTRAP_SEED,
        level=ds3.STEPM_FWER,
        registry=reg,
        family_id=fam_id,
    )
    contrasts = ds3.compute_paired_portfolio_contrasts(
        net_matrix, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED
    )

    stress_rows: list[dict[str, Any]] = []
    for key_v in (
        "t3:4p:w1b2:k0.5:tau200k",
        "t3:4p:w1b2:keb:tau200k",
        "t3:5p_fc:w1b2:keb:tau200k",
        "t3:6p_fctrio:w1b2:keb:tau200k",
    ):
        sdf = selected_by_variant.get(key_v)
        if sdf is None or sdf.empty:
            continue
        staked_v = float(sdf["stake_yen"].sum())
        g_hair = float(ds3.settle_dynamic_tickets_v3(sdf, dividend_haircut=0.05).sum())
        g_half = float(ds3.settle_dynamic_tickets_v3(sdf, depth_scale=0.50).sum())
        stress_rows.append(
            {
                "variant": key_v,
                "staked_yen": staked_v,
                "base_net_yen": float(sdf["gross_return_yen"].sum() - staked_v),
                "haircut_5pct_net_yen": g_hair - staked_v,
                "haircut_5pct_roi": 100.0 * g_hair / staked_v if staked_v > 0 else np.nan,
                "half_depth_net_yen": g_half - staked_v,
                "half_depth_roi": 100.0 * g_half / staked_v if staked_v > 0 else np.nan,
            }
        )
    stress_df = pd.DataFrame(stress_rows)

    fund_rows: list[dict[str, Any]] = []
    for key_v in (
        "t3:4p:w1b2:k0.5:tau120k",
        "t3:4p:w1b2:k0.5:tau200k",
        "t3:4p:w1b2:keb:tau120k",
        "t3:4p:w1b2:keb:tau200k",
        "t3:4p:w1b2:keb:tau300k",
        "t3:4p:w2b2:k0.5:tau200k",
        "ctrl_2pass:4p:w1b2:k0.5:tau200k",
    ):
        sdf = selected_by_variant.get(key_v)
        if sdf is None or sdf.empty:
            continue
        dp = ds3.compute_race_day_funding_profile(sdf)
        s3 = dp[(dp["n_venues"] >= 3) | (dp["n_races"] >= 30)]
        ref = s3 if len(s3) >= 3 else dp
        fund_rows.append(
            {
                "variant": key_v,
                "n_3venue_days": int(len(s3)),
                "mean_tickets_day": float(ref["n_tickets"].mean()),
                "p50_outlay_yen": float(ref["outlay_yen"].quantile(0.50)),
                "p90_outlay_yen": float(ref["outlay_yen"].quantile(0.90)),
                "p99_outlay_yen": float(ref["outlay_yen"].quantile(0.99)),
                "max_outlay_yen": float(ref["outlay_yen"].max()),
                "p50_peak_funding_yen": float(ref["peak_funding_yen"].quantile(0.50)),
                "p95_peak_funding_yen": float(ref["peak_funding_yen"].quantile(0.95)),
                "p99_peak_funding_yen": float(ref["peak_funding_yen"].quantile(0.99)),
                "max_peak_funding_yen": float(ref["peak_funding_yen"].max()),
                "p05_daily_net_yen": float(ref["net_yen"].quantile(0.05)),
                "min_daily_net_yen": float(ref["net_yen"].min()),
            }
        )
    funding_df = pd.DataFrame(fund_rows)
    returns_df = pd.DataFrame(ret_rows)
    returns_df["stepm_superior"] = returns_df["variant"].isin(set(stepm.superior))
    kappa_df = pd.DataFrame(kappa_rows)

    cand_4p = returns_df[
        (returns_df["horizon_mode"] == "t3_unified") & (returns_df["n_pools"] == 4)
    ].sort_values(["stepm_superior", "daily_sharpe", "net_yen"], ascending=[False, False, False])
    best_row = cand_4p.iloc[0].to_dict() if not cand_4p.empty else returns_df.iloc[0].to_dict()
    recommended = {
        "variant": str(best_row["variant"]),
        "return_per_100": float(best_row["return_per_100"]),
        "ci_lo": float(best_row["ci_lo"]),
        "ci_hi": float(best_row["ci_hi"]),
        "net_yen": float(best_row["net_yen"]),
        "daily_sharpe": float(best_row["daily_sharpe"]),
        "max_drawdown_yen": float(best_row["max_drawdown_yen"]),
        "stepm_superior": bool(best_row["stepm_superior"]),
        "spa_p_consistent": float(spa.pvalue),
    }

    result = ds3.DynamicStakingV3Result(
        returns=returns_df,
        contrasts=contrasts,
        stress_tests=stress_df,
        funding_profile=funding_df,
        kappa_schedule=kappa_df,
        exotic_logloss=exotic_logloss,
        spa=spa,
        stepm=stepm,
        recommended=recommended,
        selected_by_variant=selected_by_variant,
        variant_count=len(variants),
    )

    folder = safe_out / "dynamic-staking-v3"
    folder.mkdir(parents=True, exist_ok=True)
    md_lines = [
        f"# Japan Dynamic Staking v3 & 0a Exacta/Trio Portfolio Study (`{stem}`)",
        "",
        f"- **Git SHA**: `{git_sha}`",
        (
            f"- **Scored Quarters**: `{scored_quarters[0]}..{scored_quarters[-1]}` "
            f"(`{len(scored_quarters)}` quarters, `{len(all_meetings):,}` meetings, "
            "`0` holdout opens)"
        ),
        (
            f"- **Hansen SPA `p_consistent` vs zero net Yen**: `{spa.pvalue:.4f}` "
            f"(`StepM FWER=0.05` survivors: `{len(stepm.superior)}/{len(variants)}`)"
        ),
        (
            f"- **Recommended Executable T-3 4-Pool Policy**: `{recommended['variant']}` "
            f"(`ROI {recommended['return_per_100']:.2f}%`, "
            f"`CI [{recommended['ci_lo']:.2f}, {recommended['ci_hi']:.2f}]`, "
            f"`Sharpe {recommended['daily_sharpe']:.4f}`, "
            f"`MaxDD ¥{recommended['max_drawdown_yen']:,.0f}`)"
        ),
        f"- **Elapsed**: `{time.perf_counter() - t0:.1f}s`",
        "",
        "## 1. Gate 1 — Exacta (`FORECAST`) & Trio (`TRIO`) `0a` Multi-Class Log-Loss at `T-3`",
        "",
        markdown_table(exotic_logloss)
        if not exotic_logloss.empty
        else "_No exotic boards loaded._",
        "",
        "## 2. Pre-Registered 22-Variant Portfolio Table",
        "",
        markdown_table(returns_df),
        "",
        "## 3. Paired Meeting Net-Yen Contrasts",
        "",
        markdown_table(contrasts),
        "",
        "## 4. 5% Dividend Haircut & Half-Depth (`0.5 * V_hat`) Stress Tests",
        "",
        markdown_table(stress_df),
        "",
        "## 5. Chronological 3-Venue Saturday Outlay `O_d` & Peak Intraday Cash Funding `F_d`",
        "",
        markdown_table(funding_df),
        "",
        "## 6. Strictly `< q` (7-Day Embargo) Expanding EB Per-Pool `kappa_lcb` Schedule",
        "",
        markdown_table(kappa_df),
        "",
    ]
    report_path = write_report(folder / f"{stem}.md", "\n".join(md_lines), sources=SOURCES)
    summary_payload = {
        "family_id": fam_id,
        "spec_hash": spec_hash,
        "git_sha": git_sha,
        "spa_p_consistent": float(spa.pvalue),
        "stepm_superior": list(stepm.superior),
        "recommended": recommended,
        "exotic_logloss": exotic_logloss.to_dict(orient="records"),
        "returns": returns_df.to_dict(orient="records"),
        "contrasts": contrasts.to_dict(orient="records"),
        "stress_tests": stress_df.to_dict(orient="records"),
        "funding_profile": funding_df.to_dict(orient="records"),
        "kappa_schedule": kappa_df.to_dict(orient="records"),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    summary_json_path = write_report(
        folder / f"{stem}-summary.json",
        json.dumps(summary_payload, indent=2) + "\n",
        sources=SOURCES,
    )
    return V3RunOutcome(
        spec_hash=spec_hash,
        report_path=report_path,
        summary_json_path=summary_json_path,
        result=result,
    )


if __name__ == "__main__":
    out = run_study()
    print(
        json.dumps(
            {
                "spec_hash": out.spec_hash,
                "report_path": str(out.report_path),
                "summary_json_path": str(out.summary_json_path),
                "recommended": out.result.recommended,
            },
            indent=2,
        ),
        flush=True,
    )
