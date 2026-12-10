"""Real runner and CLI for #1359 (Per-pool OOF EV post-calibration & cross-fitted DML confidence).

Reads:
- Locked 4-pool OOF candidate exports (`WIN` from #1331, `PLACE` from #1343 + #1342/#1307 `2021Q3`
  burn-in, `QUINELLA` from #1344, and `BRACKET_QUINELLA` from #1358) across `2021Q3..2026Q3`.
- All 13 feature-store concepts (`2021..2026` development days only via `development_days` D14
  filtering) + `#1307` decision-time runner strengths `u` at `T-3` and `BET`.

Fits strictly prior-quarter (`< quarter_k`) Empirical-Bayes shrunk Monotone PAV EV post-calibrators
and 2-way chronologically cross-fitted Neyman-orthogonal DML concept attributions, exports causal
per-quarter post-calibrated candidate parquets (`EV_cal`, `SD_ticket`, `conf_dml`) for #1360, and
scores the frozen 45-variant family with Hansen's SPA and Romano-Wolf StepM.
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
from horsetrack.countries.japan.features.store import development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import late_flow_timing_run as lftr
from horsetrack.countries.japan.studies import missing_values_wave3 as mv3
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import place_money as plm
from horsetrack.countries.japan.studies import place_money_run as pmr
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
BOOTSTRAP_SEED = 1359

_SHARE_DUP_COLS = frozenset(
    {"win_ln_share_t5", "win_ln_share_t3", "win_ln_share_t2", "win_ln_share_t10"}
)
DEFAULT_CONCEPT_COLUMNS: dict[str, list[str]] = {
    concept: [c for c in cols if c not in _SHARE_DUP_COLS]
    for concept, cols in {**wrr.FAMILIES, **mv3.FAMILIES, **mv3.CHECKED}.items()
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
    years = sorted({int(str(q)[:4]) for q in spec["quarters"]})
    all_qs = [f"{y}Q1" for y in years] + [str(q) for q in spec["quarters"]]
    sub_spec = {
        "decisions": ["BET", "T-3"],
        "quarters": sorted(set(all_qs)),
        "families": {str(k): list(v) for k, v in spec["concept_columns"].items()},
    }
    builds = wrr.store_builds(sub_spec)
    up = spec.get("upstream_ref") or {}
    if registry is not None:
        for key in (
            "win_family",
            "place_family",
            "place_model_family",
            "pair_family",
            "late_flow_family",
            "pl_family_id",
        ):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                builds[f"upstream:{fam}"] = f"{fam}@{h[:16] if h else 'unfrozen'}"
    return builds


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    concept_columns: Mapping[str, Sequence[str]] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    win_family: str = "japan-race-selectivity-v4",
    win_gate: str | None = None,
    place_family: str = "japan-place-money-v3",
    place_model_family: str = "japan-place-model-v3",
    pair_family: str = "japan-wide-quinella-v3",
    late_flow_family: str = "japan-late-flow-timing-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
) -> dict[str, Any]:
    qs = tuple(wrr.scored_quarters()[2:]) if quarters is None else tuple(str(q) for q in quarters)
    c_cols = DEFAULT_CONCEPT_COLUMNS if concept_columns is None else concept_columns
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return ecd.build_spec(
        quarters=qs,
        pools=ecd.LOCKED_POOLS,
        margins=ecd.DEFAULT_MARGINS,
        prior_weight=ecd.DEFAULT_PRIOR_WEIGHT,
        embargo_days=ecd.DEFAULT_EMBARGO_DAYS,
        ridge_alpha=ecd.DEFAULT_RIDGE_ALPHA,
        concept_columns=c_cols,
        bootstrap=boot,
        upstream_ref={
            "win_family": win_family,
            "win_gate": win_gate or "chosen",
            "place_family": place_family,
            "place_model_family": place_model_family,
            "pair_family": pair_family,
            "late_flow_family": late_flow_family,
            "pl_family_id": pl_family_id,
            "pl_ordering": pl_ordering or "chosen",
        },
    ) | {"sources": list(SOURCES)}


def _load_runners_13_concepts(
    spec: Mapping[str, Any],
    *,
    pl_family_id: str,
    pl_ordering: str,
    registry: Registry | None,
    log: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load all 13 feature-store concepts across the years of `spec['quarters']` on development
    days only (`development_days` + `development_filter`, D14), attaching decision-time `ln_q`,
    `finish_pos`, `starter`, and `#1307` runner strength `u`."""
    say = log or (lambda _m: None)
    years = sorted({int(str(q)[:4]) for q in spec["quarters"]})
    concept_cols = {str(k): list(v) for k, v in spec["concept_columns"].items()}
    base_store = store_dir()
    base_models = paths.data_dir() / "features" / "japan" / "models"

    runs_by_y: dict[int, pd.DataFrame] = {}
    for year in years:
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "venue", "finish_pos", "is_scratched"],
            development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
        )
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        runs_by_y[year] = runs

    out_by_d: dict[str, pd.DataFrame] = {}
    for decision in ("T-3", "BET"):
        say(f"[#1359] loading 13-concept feature store ({years[0]}..{years[-1]}) at {decision}")
        year_frames: list[pd.DataFrame] = []
        share_cols = wrr._share_columns(decision)
        for year in years:
            keep = development_days(date(year, 1, 1), date(year, 12, 31))
            m_path = base_store / "market" / decision / f"{year}.parquet"
            m_schema = set(pq.read_schema(m_path).names)
            m_req = [c for c in concept_cols.get("market", []) if c in m_schema]
            frame = wrr._read(
                m_path,
                [*KEYS, "race_date", *share_cols, *m_req],
                keep,
            )
            frame["race_id"] = frame["race_id"].astype(str)
            frame["horse_id"] = frame["horse_id"].astype(str)
            ln_d = wrr.ln_share_at_d(frame, decision)
            frame["ln_q"] = ln_d
            frame["q_d"] = np.where(np.isfinite(ln_d), np.exp(np.clip(ln_d, -20.0, 0.0)), np.nan)

            for concept, cols in concept_cols.items():
                if concept == "market":
                    continue
                c_path = base_store / concept / decision / f"{year}.parquet"
                c_schema = set(pq.read_schema(c_path).names)
                c_req = [c for c in cols if c in c_schema]
                if not c_req:
                    raise KeyError(
                        f"concept {concept!r} at {decision}/{year} matched 0 requested columns"
                    )
                other = wrr._read(c_path, [*KEYS, *c_req], keep)
                other["race_id"] = other["race_id"].astype(str)
                other["horse_id"] = other["horse_id"].astype(str)
                frame = frame.merge(other, on=list(KEYS), how="left", validate="one_to_one")

            runs_y = runs_by_y[year]
            frame = frame.merge(runs_y, on=list(KEYS), how="inner", validate="one_to_one")
            r_dt = pd.to_datetime(frame["race_date"])
            frame["race_date"] = r_dt
            frame["quarter"] = pd.PeriodIndex(r_dt, freq="Q").astype(str)
            frame["meeting_id"] = r_dt.dt.strftime("%Y-%m-%d") + ":" + frame["venue"].astype(str)
            frame["finish_pos"] = pd.to_numeric(frame["finish_pos"], errors="coerce")
            frame["starter"] = ~frame["is_scratched"].fillna(False).to_numpy(dtype=bool)
            year_frames.append(frame)

        full_d = pd.concat(year_frames, ignore_index=True)

        # Attach #1307 u across exported quarters (2021Q2..2026Q3) for bracket runner weighting
        pl_base = eer._resolve_ordering_base(
            decision, base_models / "gbm_softmax", pl_family_id, registry=registry
        )
        u_parts: list[pd.DataFrame] = []
        for q in sorted(full_d["quarter"].unique()):
            tf = pl_base / str(q) / f"{pl_ordering}-top3.parquet"
            if tf.is_file():
                u_parts.append(pd.read_parquet(tf, columns=["race_id", "horse_id", "u"]))
        if u_parts:
            u_df = pd.concat(u_parts, ignore_index=True)
            u_df["race_id"] = u_df["race_id"].astype(str)
            u_df["horse_id"] = u_df["horse_id"].astype(str)
            full_d = full_d.merge(u_df, on=list(KEYS), how="left", validate="one_to_one")
        else:
            full_d["u"] = full_d["ln_q"]
        full_d["u"] = np.where(
            np.isfinite(pd.to_numeric(full_d["u"], errors="coerce").to_numpy(float)),
            pd.to_numeric(full_d["u"], errors="coerce").to_numpy(float),
            full_d["ln_q"].to_numpy(float),
        )
        out_by_d[decision] = full_d

    return out_by_d


def _load_locked_candidates(
    spec: Mapping[str, Any],
    *,
    win_gate: str,
    place_member: str,
    pl_ordering: str,
    registry: Registry | None,
    log: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the locked 4-pool OOF candidate exports (`WIN`, `PLACE`, `QUINELLA`, and `#1358`'s
    exported `BRACKET_QUINELLA`) across `spec['quarters']` and attach JRA-VAN settlement columns."""
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    up = spec.get("upstream_ref") or {}
    win_family = str(up.get("win_family", "japan-race-selectivity-v4"))
    place_family = str(up.get("place_family", "japan-place-money-v3"))
    place_model_family = str(up.get("place_model_family", "japan-place-model-v3"))
    pair_family = str(up.get("pair_family", "japan-wide-quinella-v3"))
    late_flow_family = str(up.get("late_flow_family", "japan-late-flow-timing-v1"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))

    base_models = paths.data_dir() / "features" / "japan" / "models"
    years = sorted({int(q[:4]) for q in quarters})

    run_parts, yp_parts = [], []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_path).names)
        b_cols = ["bracket"] if "bracket" in r_names else []
        runs = wrr._read(
            runs_path,
            [*KEYS, "venue", "horse_no", "finish_pos", "is_scratched", *b_cols],
            development_filter(COUNTRY, start, end),
        )
        run_parts.append(runs)
        races = runs["race_id"].astype(str).unique().tolist()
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

    race_yp = yp_all.drop_duplicates("race_id")
    qn_divs, qn_refs = mrr._parse_div_map(race_yp, "quinella")
    waku_pool_map, waku_div_map, waku_ref_set, waku_settled = eer._parse_exotic_yprice(
        race_yp, ee.BRACKET_QUINELLA
    )
    venue_map = runs_all.groupby("race_id")["venue"].first().to_dict()
    dev_races = set(runs_all["race_id"].unique())
    scr_map = meta.set_index(["race_id", "horse_id"])["starter"]
    fin_map = meta.set_index(["race_id", "horse_id"])["finish_num"]

    # Active bracket counts per race for post-race JRA BRACKET_QUINELLA starter/refund status
    brk_counts: dict[str, np.ndarray] = {}
    if "bracket" in runs_all.columns:
        act_runs = runs_all[~runs_all["is_scratched"].fillna(False).astype(bool)].copy()
        act_runs["brk_i"] = (
            pd.to_numeric(act_runs["bracket"], errors="coerce").fillna(0).astype(int)
        )
        act_runs = act_runs[(act_runs["brk_i"] >= 1) & (act_runs["brk_i"] <= 8)]
        for rid, b_i in zip(act_runs["race_id"], act_runs["brk_i"], strict=True):
            arr = brk_counts.get(str(rid))
            if arr is None:
                arr = np.zeros(9, dtype=int)
                brk_counts[str(rid)] = arr
            arr[int(b_i)] += 1

    gate_map = {
        "structural_only": "eligible_structural",
        "point_positive": "eligible_point_positive",
        "bound_positive": "eligible_bound_positive",
    }
    if win_gate not in gate_map:
        raise ValueError(f"unknown win_gate {win_gate!r}; expected one of {sorted(gate_map)}")
    gate_col = gate_map[win_gate]

    out_by_d: dict[str, pd.DataFrame] = {}
    for decision in ("T-3", "BET"):
        say(f"[#1359] loading locked 4-pool OOF candidates at {decision}")
        parts: list[pd.DataFrame] = []

        # (a) WIN (#1331)
        w_base = mrr._resolve_export_dir(
            base_models / "race_selectivity", decision, family_id=win_family, registry=registry
        )
        w = pd.concat(
            [pd.read_parquet(w_base / q / "win-candidates.parquet") for q in quarters],
            ignore_index=True,
        )
        w["race_id"] = w["race_id"].astype(str)
        w["horse_id"] = w["horse_id"].astype(str)
        o_w = pd.to_numeric(w["odds_d"], errors="coerce").to_numpy(dtype=float)
        inv_w = np.where(np.isfinite(o_w) & (o_w > 0.0), 1.0 / np.where(o_w > 0.0, o_w, 1.0), 0.0)
        sum_w = (
            pd.Series(inv_w, index=w.index).groupby(w["race_id"]).transform("sum").to_numpy(float)
        )
        w["q_pool_d"] = np.where((inv_w > 0.0) & (sum_w > 0.0), inv_w / sum_w, np.nan)
        w = w[w["eligible_structural"].astype(bool)].copy()
        w["ev"] = np.where(w[gate_col].astype(bool), w["ev"].to_numpy(dtype=float), np.nan)
        w = w.merge(
            meta[[*KEYS, "starter", "finish_num", "y_win_dividend", "win_refunded"]],
            on=list(KEYS),
            how="inner",
        )
        w_q = w["quarter"].astype(str)
        parts.append(
            pd.DataFrame(
                {
                    "race_id": w["race_id"].astype(str),
                    "race_date": pd.to_datetime(w["race_date"]),
                    "quarter": w_q,
                    "train_end_quarter": [lft.prev_quarter(q) for q in w_q],
                    "meeting_id": pd.to_datetime(w["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + w["race_id"].astype(str).map(venue_map).astype(str),
                    "pool": "WIN",
                    "ticket_key": w["horse_id"].astype(str),
                    "horse_ids": w["horse_id"].astype(str),
                    "q_pool_d": w["q_pool_d"].to_numpy(dtype=float),
                    "ev": w["ev"].to_numpy(dtype=float),
                    "sd_ticket": w["sd_ticket"].to_numpy(dtype=float),
                    "pool_yen": np.nan,
                    "v_hat": np.nan,
                    "hit": (w["finish_num"] == 1).to_numpy(dtype=bool),
                    "dividend": pd.to_numeric(w["y_win_dividend"], errors="coerce").to_numpy(float),
                    "starter": w["starter"].to_numpy(dtype=bool),
                    "refunded": w["win_refunded"].to_numpy(dtype=bool),
                    "is_jump": False,
                    "floor_bound": False,
                }
            )
        )

        # (b) PLACE (#1343 + burn-in fallback)
        p_base = mrr._resolve_export_dir(
            base_models / "place_money", decision, family_id=place_family, registry=registry
        )
        p_dfs: list[pd.DataFrame] = []
        for q in quarters:
            pf = p_base / q / "place-ev.parquet"
            if pf.is_file():
                p_dfs.append(pd.read_parquet(pf))
            elif q == quarters[0]:
                b_pl = lftr._load_place_burnin_quarter(
                    q,
                    decision,
                    place_model_family=place_model_family,
                    place_member=place_member,
                    pl_family_id=pl_family_id,
                    pl_ordering=pl_ordering,
                    registry=registry,
                )
                if not b_pl.empty:
                    parts.append(b_pl)
            else:
                raise FileNotFoundError(f"missing scored quarter {q} Place candidates: {pf}")
        if p_dfs:
            p = pd.concat(p_dfs, ignore_index=True)
            p["race_id"] = p["race_id"].astype(str)
            p["horse_id"] = p["horse_id"].astype(str)
            q_pl = np.full(len(p), np.nan, dtype=float)
            for _rid, grp in p.groupby("race_id", sort=False):
                idx = grp.index.to_numpy()
                k_pl = int(grp["k_places"].iloc[0])
                lo_r = grp["place_lo_d"].to_numpy(dtype=float)
                hi_r = grp["place_hi_d"].to_numpy(dtype=float)
                ok_r = np.isfinite(lo_r) & (lo_r > float(plm.PLACE_RATE))
                if int(ok_r.sum()) > k_pl:
                    q_pl[idx[ok_r]] = plm.recover_place_shares(
                        lo_r[ok_r],
                        hi_r[ok_r],
                        places=k_pl,
                        rate=plm.PLACE_RATE,
                    )
            p["q_pool_d"] = q_pl
            p = p.merge(
                meta[[*KEYS, "starter", "finish_num", "y_place_dividend", "place_refunded"]],
                on=list(KEYS),
                how="inner",
            )
            p_div = pd.to_numeric(p["y_place_dividend"], errors="coerce").to_numpy(dtype=float)
            p_st = p["starter"].to_numpy(dtype=bool)
            p_q = p["quarter"].astype(str)
            parts.append(
                pd.DataFrame(
                    {
                        "race_id": p["race_id"].astype(str),
                        "race_date": pd.to_datetime(p["race_date"]),
                        "quarter": p_q,
                        "train_end_quarter": [lft.prev_quarter(q) for q in p_q],
                        "meeting_id": pd.to_datetime(p["race_date"]).dt.strftime("%Y-%m-%d")
                        + ":"
                        + p["race_id"].astype(str).map(venue_map).astype(str),
                        "pool": "PLACE",
                        "ticket_key": p["horse_id"].astype(str),
                        "horse_ids": p["horse_id"].astype(str),
                        "q_pool_d": p["q_pool_d"].to_numpy(dtype=float),
                        "ev": p["ev"].to_numpy(dtype=float),
                        "sd_ticket": p["sd_ticket"].to_numpy(dtype=float),
                        "pool_yen": np.nan,
                        "v_hat": np.nan,
                        "hit": p_st & np.isfinite(p_div) & (p_div >= 100.0),
                        "dividend": p_div,
                        "starter": p_st,
                        "refunded": p["place_refunded"].to_numpy(dtype=bool),
                        "is_jump": False,
                        "floor_bound": False,
                    }
                )
            )

        # (c) QUINELLA ONLY (#1344 — WIDE is strictly excluded)
        q_base = mrr._resolve_export_dir(
            base_models / "wide_quinella", decision, family_id=pair_family, registry=registry
        )
        dfp = pd.concat(
            [pd.read_parquet(q_base / q / "quinella-pairs.parquet") for q in quarters],
            ignore_index=True,
        )
        dfp["race_id"] = dfp["race_id"].astype(str)
        dfp = dfp[dfp["race_id"].isin(dev_races)].copy()
        idx_i = pd.MultiIndex.from_arrays(
            [dfp["race_id"].astype(str), dfp["horse_id_i"].astype(str)]
        )
        idx_j = pd.MultiIndex.from_arrays(
            [dfp["race_id"].astype(str), dfp["horse_id_j"].astype(str)]
        )
        in_meta = idx_i.isin(scr_map.index) & idx_j.isin(scr_map.index)
        dfp = dfp.loc[in_meta].copy()
        idx_i = pd.MultiIndex.from_arrays(
            [dfp["race_id"].astype(str), dfp["horse_id_i"].astype(str)]
        )
        idx_j = pd.MultiIndex.from_arrays(
            [dfp["race_id"].astype(str), dfp["horse_id_j"].astype(str)]
        )
        fi = fin_map.reindex(idx_i).to_numpy(dtype=float)
        fj = fin_map.reindex(idx_j).to_numpy(dtype=float)
        si = scr_map.reindex(idx_i).to_numpy(dtype=bool)
        sj = scr_map.reindex(idx_j).to_numpy(dtype=bool)
        a_no = np.minimum(dfp["horse_no_i"].to_numpy(int), dfp["horse_no_j"].to_numpy(int))
        b_no = np.maximum(dfp["horse_no_i"].to_numpy(int), dfp["horse_no_j"].to_numpy(int))
        t_keys = [f"{a},{b}" for a, b in zip(a_no, b_no, strict=True)]
        pair_keys = [(str(r), tk) for r, tk in zip(dfp["race_id"], t_keys, strict=True)]
        divs = np.array([qn_divs.get(k, np.nan) for k in pair_keys], dtype=float)
        refs = np.array([k in qn_refs for k in pair_keys], dtype=bool)
        hit_pair = ((fi == 1) & (fj >= 1) & (fj <= 2)) | ((fj == 1) & (fi >= 1) & (fi <= 2))
        h_ids_qn = [
            f"{min(hi, hj)}|{max(hi, hj)}"
            for hi, hj in zip(
                dfp["horse_id_i"].astype(str), dfp["horse_id_j"].astype(str), strict=True
            )
        ]
        qn_q = dfp["quarter"].astype(str)
        parts.append(
            pd.DataFrame(
                {
                    "race_id": dfp["race_id"].astype(str),
                    "race_date": pd.to_datetime(dfp["race_date"]),
                    "quarter": qn_q,
                    "train_end_quarter": [lft.prev_quarter(q) for q in qn_q],
                    "meeting_id": pd.to_datetime(dfp["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + dfp["race_id"].astype(str).map(venue_map).astype(str),
                    "pool": "QUINELLA",
                    "ticket_key": t_keys,
                    "horse_ids": h_ids_qn,
                    "q_pool_d": dfp["q_pool"].to_numpy(dtype=float),
                    "ev": dfp["ev"].to_numpy(dtype=float),
                    "sd_ticket": dfp["sd_ticket"].to_numpy(dtype=float),
                    "pool_yen": np.nan,
                    "v_hat": np.nan,
                    "hit": hit_pair,
                    "dividend": divs,
                    "starter": si & sj,
                    "refunded": refs,
                    "is_jump": False,
                    "floor_bound": False,
                }
            )
        )

        # (d) BRACKET_QUINELLA (from #1358's exported OOF parquets + JRA-VAN y_price settlement)
        bq_base = mrr._resolve_export_dir(
            base_models / "bracket_quinella",
            decision,
            family_id=late_flow_family,
            registry=registry,
        )
        bq = pd.concat(
            [pd.read_parquet(bq_base / q / "bracket-candidates.parquet") for q in quarters],
            ignore_index=True,
        )
        bq["race_id"] = bq["race_id"].astype(str)
        bq = bq[bq["race_id"].isin(dev_races)].reset_index(drop=True)
        bq_rids = bq["race_id"].tolist()
        bq_combos = bq["combination"].astype(str).tolist()
        bq_divs = np.array(
            [waku_div_map.get((r, c), np.nan) for r, c in zip(bq_rids, bq_combos, strict=True)],
            dtype=float,
        )
        bq_pool_yen = np.array([waku_pool_map.get(r, np.nan) for r in bq_rids], dtype=float)
        bq_refs = np.array(
            [
                ((r, c) in waku_ref_set) or (r not in waku_settled)
                for r, c in zip(bq_rids, bq_combos, strict=True)
            ],
            dtype=bool,
        )
        bq_starters = np.ones(len(bq), dtype=bool)
        if brk_counts:
            for idx_b, (r, c) in enumerate(zip(bq_rids, bq_combos, strict=True)):
                cnts = brk_counts.get(r)
                if cnts is None:
                    bq_starters[idx_b] = False
                    continue
                ps = c.split(",")
                b1, b2 = int(ps[0]), int(ps[1])
                bq_starters[idx_b] = (
                    (cnts[b1] >= 2) if b1 == b2 else ((cnts[b1] >= 1) and (cnts[b2] >= 1))
                )

        parts.append(
            pd.DataFrame(
                {
                    "race_id": bq["race_id"].astype(str),
                    "race_date": pd.to_datetime(bq["race_date"]),
                    "quarter": bq["quarter"].astype(str),
                    "train_end_quarter": bq["train_end_quarter"].astype(str),
                    "meeting_id": pd.to_datetime(bq["race_date"]).dt.strftime("%Y-%m-%d")
                    + ":"
                    + bq["race_id"].astype(str).map(venue_map).astype(str),
                    "pool": "BRACKET_QUINELLA",
                    "ticket_key": bq["combination"].astype(str),
                    "horse_ids": bq["horse_ids"].astype(str),
                    "q_pool_d": bq["q_pool"].to_numpy(dtype=float),
                    "ev": bq["ev"].to_numpy(dtype=float),
                    "sd_ticket": bq["sd_ticket"].to_numpy(dtype=float),
                    "pool_yen": bq_pool_yen,
                    "v_hat": bq["v_hat"].to_numpy(dtype=float),
                    "hit": np.isfinite(bq_divs) & (bq_divs > 0.0),
                    "dividend": bq_divs,
                    "starter": bq_starters,
                    "refunded": bq_refs,
                    "is_jump": False,
                    "floor_bound": False,
                }
            )
        )

        merged_d = pd.concat(parts, ignore_index=True)
        lft.validate_locked_pools(merged_d)
        mr.verify_causal_inputs(merged_d)
        out_by_d[decision] = merged_d

    return out_by_d


def _summarise_dml_attribution(dml_attr: pd.DataFrame) -> pd.DataFrame:
    if dml_attr.empty:
        return dml_attr
    return (
        dml_attr.groupby(["decision", "concept"], as_index=False)
        .agg(
            n_quarters=("quarter", "count"),
            mean_theta=("theta", "mean"),
            mean_t_stat=("t_stat", "mean"),
            max_t_stat=("t_stat", "max"),
            mean_partial_r2=("partial_r2", "mean"),
            mean_consensus_weight=("consensus_weight", "mean"),
            n_features=("n_features", "max"),
        )
        .sort_values(["decision", "mean_t_stat"], ascending=[True, False], kind="mergesort")
        .reset_index(drop=True)
    )


def render_report(
    result: ecd.EVCalibrationDMLResult,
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
    dml_summary = _summarise_dml_attribution(result.dml_attribution)
    lines = [
        f"# Per-pool OOF EV post-calibration & cross-fitted DML study (Japan, #{ecd.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates strictly "
        "prior-quarter Empirical-Bayes shrunk Monotone PAV EV post-calibration across the locked "
        "4-pool set (WIN, PLACE, BRACKET_QUINELLA with ¥1,000 capacity dilution, and QUINELLA; "
        "WIDE, TRIO, and FORECAST excluded) paired with 2-way chronologically cross-fitted "
        "Neyman-orthogonal DML across all 13 feature concepts net of market ln q. Nothing is "
        "adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM vs break-even)",
        "",
        markdown_table(spa_row),
        "",
        "## Out-of-fold EV calibration error & overlay reliability (raw vs PAV EV_cal)",
        "",
        markdown_table(result.calibration_diagnostics),
        "",
        "## Cross-fitted Neyman-orthogonal DML concept attribution summary (net of market ln q)",
        "",
        markdown_table(dml_summary),
        "",
        "## Returns across raw_ev, cal_ev & cal_ev_dml (flat ¥100, WAKU at ¥1,000 dilution)",
        "",
        markdown_table(result.returns),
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
            variant=ecd.variant_name(target, mode, m),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={"model": "ev_calibration_dml", "pool": target, "mode": mode},
            params=ecd.record_params(spec, target=target, mode=mode, margin=m),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for target, mode, m in ecd.all_variant_specs(
            pools=[str(p) for p in spec["pools"]],
            margins=[float(x) for x in spec["margins"]],
        )
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    win_family: str = "japan-race-selectivity-v4",
    win_gate: str | None = None,
    place_family: str = "japan-place-money-v3",
    place_model_family: str = "japan-place-model-v3",
    pair_family: str = "japan-wide-quinella-v3",
    late_flow_family: str = "japan-late-flow-timing-v1",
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
            win_family=win_family,
            win_gate=win_gate,
            place_family=place_family,
            place_model_family=place_model_family,
            pair_family=pair_family,
            late_flow_family=late_flow_family,
            pl_family_id=pl_family_id,
            pl_ordering=pl_ordering,
        )
    fam_id = str(spec["family_id"])
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(fam_id, spec)
    stem = f"{fam_id}-{spec_hash[:16]}"
    builds: dict[str, str] = {}
    up = spec.get("upstream_ref") or {}
    resolved_gate = win_gate or str(up.get("win_gate", "chosen"))
    resolved_place = "chosen"
    resolved_ordering = pl_ordering or str(up.get("pl_ordering", "chosen"))
    export_root = out_dir / "models" / "ev_calibration_dml"

    try:
        if load is None:
            export_root = paths.data_dir() / "features" / "japan" / "models" / "ev_calibration_dml"
            builds = _frame_builds(spec, registry=registry)
            if resolved_gate == "chosen":
                resolved_gate = mrr.resolve_chosen_win_gate(
                    str(up.get("win_family", win_family)), registry=registry
                )
            resolved_place = pmr.resolve_chosen_place_member(
                str(up.get("place_model_family", place_model_family)), registry=registry
            )
            if resolved_ordering == "chosen":
                resolved_ordering = resolve_chosen_ordering(
                    str(up.get("pl_family_id", pl_family_id)), registry=registry
                )
            candidates = _load_locked_candidates(
                spec,
                win_gate=resolved_gate,
                place_member=resolved_place,
                pl_ordering=resolved_ordering,
                registry=registry,
                log=log,
            )
            runners = _load_runners_13_concepts(
                spec,
                pl_family_id=str(up.get("pl_family_id", pl_family_id)),
                pl_ordering=resolved_ordering,
                registry=registry,
                log=log,
            )
        else:
            candidates, runners = load(spec)

        result = ecd.score_study(
            candidates,
            runners,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            export_root=export_root,
            sources=SOURCES,
            data_builds=builds,
            log=log,
        )
    except Exception as exc:
        registry.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec))
        raise

    about = {
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec["hypothesis_id"]),
        "resolved_win_gate": f"`{resolved_gate}`",
        "resolved_ordering": f"`{resolved_ordering}`",
        "export_dir": f"`{export_root}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "ev-calibration-dml"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.calibration_diagnostics.to_parquet(folder / f"{stem}-calibration.parquet", index=False)
    result.dml_attribution.to_parquet(folder / f"{stem}-dml-attribution.parquet", index=False)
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
    return RunOutcome(spec_hash=spec_hash, report_path=report, export_root=export_root)


def ev_calibration_dml_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    win_family: Annotated[
        str, typer.Option("--win-family", help="#1331 Win selectivity family id.")
    ] = "japan-race-selectivity-v4",
    win_gate: Annotated[
        str | None,
        typer.Option(
            "--win-gate", help="Optional #1331 Win selectivity gate; resolved at runtime."
        ),
    ] = None,
    place_family: Annotated[
        str, typer.Option("--place-family", help="#1343 Place money family id.")
    ] = "japan-place-money-v3",
    pair_family: Annotated[
        str, typer.Option("--pair-family", help="#1344 Wide & Quinella family id (QUINELLA only).")
    ] = "japan-wide-quinella-v3",
    late_flow_family: Annotated[
        str, typer.Option("--late-flow-family", help="#1358 late-flow timing & WAKU OOF family id.")
    ] = "japan-late-flow-timing-v1",
    pl_family_id: Annotated[
        str, typer.Option("--pl-family-id", help="#1307 Plackett-Luce ordering family id.")
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str | None,
        typer.Option("--pl-ordering", help="Optional #1307 ordering; resolved at runtime."),
    ] = None,
) -> None:
    """Run #1359: Per-pool OOF EV post-calibration and cross-fitted DML confidence attribution."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        win_family=win_family,
        win_gate=win_gate,
        place_family=place_family,
        pair_family=pair_family,
        late_flow_family=late_flow_family,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": ecd.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "export_root": str(outcome.export_root),
            },
            indent=2,
        )
    )
