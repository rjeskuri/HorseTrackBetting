"""Real runner and CLI for #1358 (T-3 vs BET adverse-selection, late-flow gate & WAKU OOF export).

Exports per-quarter causal out-of-fold `BRACKET_QUINELLA` (`枠連`) candidate parquets across
`2021Q3..2026Q3` (`2021Q2` burn-in, skipping all locked holdout row groups unread via D14 Parquet
footer statistics), aligns the locked 4-pool candidate universe (`WIN`, `PLACE`,
`BRACKET_QUINELLA`, `QUINELLA`; `WIDE`, `TRIO`, and `FORECAST` excluded), attaches `T-3 -> BET`
implied-share drift `delta_ln_q` strictly to `BET` rows (and pre-`T-3` `T-10 -> T-3` move strictly
to `T-3` rows), and scores the frozen 42-variant timing family with Hansen's SPA and Romano-Wolf
StepM.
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
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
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
BOOTSTRAP_SEED = 1358


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    bracket_export_root: Path


def _frame_builds(
    spec: Mapping[str, Any],
    *,
    registry: Registry | None = None,
) -> dict[str, str]:
    waku_q0 = lft.prev_quarter(str(spec["quarters"][0]))
    all_qs = [waku_q0, *[str(q) for q in spec["quarters"]]]
    sub_spec = {
        "decisions": ["BET", "T-3"],
        "quarters": all_qs,
        "families": {"market": ["win_ln_share_t3", "win_ln_share_t10", "win_velocity_10m"]},
    }
    builds = wrr.store_builds(sub_spec)
    years = sorted({int(str(q)[:4]) for q in all_qs})
    if years:
        y_span = f"{years[0]}-{years[-1]}"
        card_files = [frame_dir() / "runners" / "card" / f"{y:04d}.parquet" for y in years]
        builds["frame_card"] = f"card/{y_span}@{eer._files_digest(card_files)}"
        tn_files = [
            paths.processed_dir("teamnave") / "teamnave_odds" / "WAKU" / f"{y:04d}.parquet"
            for y in years
        ]
        builds["teamnave_odds/WAKU"] = f"teamnave_odds/WAKU/{y_span}@{eer._files_digest(tn_files)}"
    up = spec.get("upstream_ref") or {}
    if registry is not None:
        for key in (
            "win_family",
            "place_family",
            "place_model_family",
            "pair_family",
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
    bootstrap: Mapping[str, Any] | None = None,
    win_family: str = "japan-race-selectivity-v4",
    win_gate: str | None = None,
    place_family: str = "japan-place-money-v3",
    place_model_family: str = "japan-place-model-v3",
    pair_family: str = "japan-wide-quinella-v3",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
) -> dict[str, Any]:
    # 2021Q3 burn-in + 2021Q4..2026Q3 = 20 common scored quarters across the locked 4-pool set
    qs = tuple(wrr.scored_quarters()[2:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return lft.build_spec(
        quarters=qs,
        pools=lft.LOCKED_POOLS,
        margins=lft.DEFAULT_MARGINS,
        veto_quantile=lft.DEFAULT_VETO_QUANTILE,
        bootstrap=boot,
        upstream_ref={
            "win_family": win_family,
            "win_gate": win_gate or "chosen",
            "place_family": place_family,
            "place_model_family": place_model_family,
            "pair_family": pair_family,
            "pl_family_id": pl_family_id,
            "pl_ordering": pl_ordering or "chosen",
        },
    ) | {"sources": list(SOURCES)}


def _attach_decision_bracket_horse_ids(
    waku_df: pd.DataFrame,
    *,
    decision: str,
    quarters: Sequence[str],
    model_root: Path,
    pl_family_id: str,
    pl_ordering: str,
    registry: Registry | None,
) -> pd.DataFrame:
    """Attach active decision-time `horse_ids` (pipe-delimited) to each `BRACKET_QUINELLA`
    `(race_id, combination)` strictly from `#1307`'s decision-time runner strengths
    (`np.isfinite(u)`) and pre-race declared card `bracket` (no post-decision scratch leakage)."""
    if waku_df.empty:
        out = waku_df.copy()
        out["horse_ids"] = ""
        return out
    years = sorted({int(str(q)[:4]) for q in quarters})
    card_parts: list[pd.DataFrame] = []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "bracket"],
            development_filter(COUNTRY, start, end),
        )
        card_parts.append(runs)
    card = pd.concat(card_parts, ignore_index=True)
    card["race_id"] = card["race_id"].astype(str)
    card["horse_id"] = card["horse_id"].astype(str)
    card["bracket_i"] = pd.to_numeric(card["bracket"], errors="coerce").fillna(0).astype(int)
    card = card[(card["bracket_i"] >= 1) & (card["bracket_i"] <= 8)].drop_duplicates(list(KEYS))

    pl_runners = eer._load_ordering_runners(
        decision,
        model_root=model_root,
        family_id=pl_family_id,
        ordering=pl_ordering,
        quarters=quarters,
        registry=registry,
    )
    active = pl_runners[np.isfinite(pl_runners["u"].to_numpy(dtype=float))][
        ["race_id", "horse_id"]
    ].merge(card[["race_id", "horse_id", "bracket_i"]], on=["race_id", "horse_id"], how="inner")
    active = active.sort_values(["race_id", "bracket_i", "horse_id"], kind="mergesort")

    # Build (race_id -> {bracket_int: [horse_id, ...]})
    brk_hids: dict[str, dict[int, list[str]]] = {}
    for rid, b_i, hid in zip(
        active["race_id"], active["bracket_i"], active["horse_id"], strict=True
    ):
        r_dict = brk_hids.setdefault(str(rid), {})
        r_dict.setdefault(int(b_i), []).append(str(hid))

    hids_col: list[str] = []
    for rid, combo in zip(waku_df["race_id"], waku_df["combination"], strict=True):
        r_dict = brk_hids.get(str(rid))
        if not r_dict:
            hids_col.append("")
            continue
        parts = str(combo).split(",")
        b1, b2 = int(parts[0]), int(parts[1])
        if b1 == b2:
            hs = r_dict.get(b1, [])
        else:
            hs = sorted([*r_dict.get(b1, []), *r_dict.get(b2, [])])
        hids_col.append("|".join(hs))

    out = waku_df.copy()
    out["horse_ids"] = hids_col
    return out


def _load_place_burnin_quarter(
    quarter: str,
    decision: str,
    *,
    place_model_family: str,
    place_member: str,
    pl_family_id: str,
    pl_ordering: str,
    registry: Registry | None,
) -> pd.DataFrame:
    """Compute structural `PLACE` candidates (`ev = p_place * expected_div_struct`, `q_pool_d`) for
    a burn-in quarter (such as `2021Q3`) that precedes `#1343`'s exported scored quarters."""
    base_models = paths.data_dir() / "features" / "japan" / "models"
    sub_spec = {
        "quarters": [str(quarter)],
        "decisions": [str(decision)],
        "upstream_ref": {
            "place_family": place_model_family,
            "ordering_family": pl_family_id,
        },
    }
    df = pmr._load_decision_frame(
        sub_spec,
        decision,
        place_root=base_models / "place_model",
        place_member=place_member,
        ordering_root=base_models / "gbm_softmax",
        pl_ordering=pl_ordering,
        registry=registry,
    )
    df["quarter"] = plm.quarter_labels(df["race_date"])
    df = df[df["quarter"] == str(quarter)].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()
    df = df.loc[plm.eligible_place_mask(df)].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    q_arr = np.full(len(df), np.nan, dtype=float)
    exp_d = np.full(len(df), np.nan, dtype=float)
    sd_cond = np.full(len(df), np.nan, dtype=float)
    for _rid, grp in df.groupby("race_id", sort=False):
        idx = grp.index.to_numpy()
        n_r = len(idx)
        k_pl = (
            int(grp["k_places"].iloc[0])
            if "k_places" in grp.columns and pd.notna(grp["k_places"].iloc[0])
            else (3 if n_r >= 8 else (2 if n_r >= 5 else 0))
        )
        if k_pl not in (2, 3):
            continue
        lo_r = grp["place_lo_d"].to_numpy(dtype=float)
        hi_r = grp["place_hi_d"].to_numpy(dtype=float)
        u_r = grp["u"].to_numpy(dtype=float)
        ok_r = np.isfinite(lo_r) & (lo_r > float(plm.PLACE_RATE)) & np.isfinite(u_r)
        if int(ok_r.sum()) <= k_pl:
            continue
        s_hat = plm.recover_place_shares(
            lo_r[ok_r],
            hi_r[ok_r],
            places=k_pl,
            rate=plm.PLACE_RATE,
        )
        q_arr[idx[ok_r]] = s_hat
        ed, sd_c = plm.expected_place_dividend_race(
            s_hat,
            u=u_r[ok_r],
            k_places=k_pl,
            gammas=(float(grp["gamma_2"].iloc[0]), float(grp["gamma_3"].iloc[0])),
            rate=plm.PLACE_RATE,
        )
        exp_d[idx[ok_r]] = ed
        sd_cond[idx[ok_r]] = sd_c

    p_pl = df["p_place"].to_numpy(dtype=float)
    ev = p_pl * exp_d
    var_t = p_pl * (1.0 - p_pl) * np.square(exp_d) + p_pl * np.square(
        np.nan_to_num(sd_cond, nan=0.0)
    )
    sd_t = np.sqrt(np.maximum(var_t, 0.0))
    ok = np.isfinite(q_arr) & (q_arr > 0.0) & np.isfinite(ev) & np.isfinite(sd_t) & (sd_t > 0.0)
    sub = df.loc[ok].reset_index(drop=True)
    p_div = pd.to_numeric(sub["y_place_dividend"], errors="coerce").to_numpy(dtype=float)
    starter = ~sub["is_scratched"].fillna(False).to_numpy(dtype=bool)
    return pd.DataFrame(
        {
            "race_id": sub["race_id"].astype(str),
            "race_date": pd.to_datetime(sub["race_date"]),
            "quarter": str(quarter),
            "train_end_quarter": lft.prev_quarter(str(quarter)),
            "meeting_id": sub["meeting_id"].astype(str),
            "pool": "PLACE",
            "ticket_key": sub["horse_id"].astype(str),
            "horse_ids": sub["horse_id"].astype(str),
            "q_pool_d": q_arr[ok],
            "ev": ev[ok],
            "sd_ticket": sd_t[ok],
            "pool_yen": np.nan,
            "v_hat": np.nan,
            "hit": starter & np.isfinite(p_div) & (p_div >= 100.0),
            "dividend": p_div,
            "starter": starter,
            "refunded": False,
            "is_jump": False,
            "floor_bound": False,
        }
    )


def _attach_pre_t3_velocity(t3_df: pd.DataFrame, quarters: Sequence[str]) -> pd.DataFrame:
    """Attach `delta_ln_q_pre_t3` (exact `T-10 -> T-3` Win log-share change
    `win_ln_share_t3 - win_ln_share_t10` with fallback to `10 * win_velocity_10m`, averaged across
    a ticket's `horse_ids`) strictly from `<store_dir>/market/T-3/<YYYY>.parquet` via D14
    `development_days` filtering."""
    if t3_df.empty:
        out = t3_df.copy()
        out["delta_ln_q_pre_t3"] = np.nan
        return out
    years = sorted({int(str(q)[:4]) for q in quarters})
    vel_parts: list[pd.DataFrame] = []
    for y in years:
        m_path = store_dir() / "market" / "T-3" / f"{y:04d}.parquet"
        if not m_path.is_file():
            raise FileNotFoundError(f"missing T-3 market feature store block: {m_path}")
        names = set(pq.read_schema(m_path).names)
        want_cols = [
            "race_id",
            "horse_id",
            *[c for c in ("win_ln_share_t3", "win_ln_share_t10", "win_velocity_10m") if c in names],
        ]
        if len(want_cols) <= 2:
            raise KeyError(f"T-3 market store {m_path} lacks pre-T-3 share/velocity columns")
        tbl = wrr._read(
            m_path,
            want_cols,
            development_days(date(y, 1, 1), date(y, 12, 31)),
        )
        vel_parts.append(tbl)
    out = t3_df.copy()
    vel_df = pd.concat(vel_parts, ignore_index=True)
    has_ln = "win_ln_share_t3" in vel_df.columns and "win_ln_share_t10" in vel_df.columns
    has_vel = "win_velocity_10m" in vel_df.columns
    ln3 = (
        pd.to_numeric(vel_df["win_ln_share_t3"], errors="coerce").to_numpy(float)
        if has_ln
        else np.full(len(vel_df), np.nan)
    )
    ln10 = (
        pd.to_numeric(vel_df["win_ln_share_t10"], errors="coerce").to_numpy(float)
        if has_ln
        else np.full(len(vel_df), np.nan)
    )
    v10 = (
        10.0 * pd.to_numeric(vel_df["win_velocity_10m"], errors="coerce").to_numpy(float)
        if has_vel
        else np.full(len(vel_df), np.nan)
    )
    dlq_pre = np.where(np.isfinite(ln3) & np.isfinite(ln10), ln3 - ln10, v10)
    vel_map: dict[tuple[str, str], float] = {}
    for r_id, h_id, dv in zip(vel_df["race_id"], vel_df["horse_id"], dlq_pre, strict=True):
        if np.isfinite(dv):
            vel_map[(str(r_id), str(h_id))] = float(dv)

    pre_vals = np.full(len(out), np.nan, dtype=float)
    for idx, (r_id, h_str) in enumerate(
        zip(out["race_id"].astype(str), out["horse_ids"].astype(str), strict=True)
    ):
        if not h_str:
            continue
        vs = [vel_map[(r_id, h)] for h in h_str.split("|") if (r_id, h) in vel_map]
        if vs:
            pre_vals[idx] = float(np.mean(vs))
    out["delta_ln_q_pre_t3"] = pre_vals
    return out


def _load_and_export_candidates(
    spec: Mapping[str, Any],
    *,
    stem: str,
    win_gate: str,
    place_member: str,
    pl_ordering: str,
    registry: Registry | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], Path]:
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    waku_q0 = lft.prev_quarter(quarters[0])
    waku_quarters = [waku_q0, *quarters]
    up = spec.get("upstream_ref") or {}
    win_family = str(up.get("win_family", "japan-race-selectivity-v4"))
    place_family = str(up.get("place_family", "japan-place-money-v3"))
    place_model_family = str(up.get("place_model_family", "japan-place-model-v3"))
    pair_family = str(up.get("pair_family", "japan-wide-quinella-v3"))
    pl_family_id = str(up.get("pl_family_id", "japan-gbm-blend-pl-v1"))

    base_models = paths.data_dir() / "features" / "japan" / "models"
    bracket_root = base_models / "bracket_quinella"

    # 1. Load Team-Nave WAKU boards across waku_quarters (D14 footer row-group pruning) & export OOF
    say(
        f"[#1358] loading WAKU boards & exporting OOF BRACKET_QUINELLA "
        f"({quarters[0]}..{quarters[-1]})"
    )
    waku_sub_spec = {
        "decisions": ["BET", "T-3"],
        "quarters": waku_quarters,
        "pools": [ee.BRACKET_QUINELLA],
    }
    raw_exotics = eer._load_all_decisions(
        waku_sub_spec,
        model_root=base_models / "gbm_softmax",
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        registry=registry,
        log=log,
    )
    waku_by_d: dict[str, pd.DataFrame] = {}
    for d in ("BET", "T-3"):
        waku_by_d[d] = _attach_decision_bracket_horse_ids(
            raw_exotics[d][ee.BRACKET_QUINELLA],
            decision=d,
            quarters=waku_quarters,
            model_root=base_models / "gbm_softmax",
            pl_family_id=pl_family_id,
            pl_ordering=pl_ordering,
            registry=registry,
        )
    lft.export_bracket_quinella_oof(
        waku_by_d,
        quarters=waku_quarters,
        export_quarters=quarters,
        export_root=bracket_root,
        stem=stem,
    )

    # 2. Load race-level settlement labels across `quarters`
    years = sorted({int(q[:4]) for q in quarters})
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
    venue_map = runs_all.groupby("race_id")["venue"].first().to_dict()
    dev_races = set(runs_all["race_id"].unique())
    scr_map = meta.set_index(["race_id", "horse_id"])["starter"]
    fin_map = meta.set_index(["race_id", "horse_id"])["finish_num"]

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
        say(f"[#1358] aligning locked 4-pool OOF candidates at {decision}")
        parts: list[pd.DataFrame] = []

        # (a) WIN (#1331)
        w_base = mrr._resolve_export_dir(
            base_models / "race_selectivity", decision, family_id=win_family, registry=registry
        )
        w_dfs = [pd.read_parquet(w_base / q / "win-candidates.parquet") for q in quarters]
        w = pd.concat(w_dfs, ignore_index=True)
        w["race_id"] = w["race_id"].astype(str)
        w["horse_id"] = w["horse_id"].astype(str)
        o_w = pd.to_numeric(w["odds_d"], errors="coerce").to_numpy(dtype=float)
        inv_w = np.where(np.isfinite(o_w) & (o_w > 0.0), 1.0 / np.where(o_w > 0.0, o_w, 1.0), 0.0)
        sum_w = (
            pd.Series(inv_w, index=w.index).groupby(w["race_id"]).transform("sum").to_numpy(float)
        )
        w["q_pool_d"] = np.where((inv_w > 0.0) & (sum_w > 0.0), inv_w / sum_w, np.nan)
        # Keep all structurally eligible (non-jump, non-floor) rows so T-3 q_pool_d is preserved
        # for BET's delta_ln_q even when OOF segment gates differ across T-3 vs BET; mask EV to NaN
        # where gate_col is False so gated-out rows are never selected or fitted at that horizon.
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

        # (b) PLACE (#1343 + burn-in fallback when quarter precedes #1343's first exported quarter)
        p_base = mrr._resolve_export_dir(
            base_models / "place_money", decision, family_id=place_family, registry=registry
        )
        p_dfs: list[pd.DataFrame] = []
        burn_parts: list[pd.DataFrame] = []
        for q in quarters:
            pf = p_base / q / "place-ev.parquet"
            if pf.is_file():
                p_dfs.append(pd.read_parquet(pf))
            elif q == quarters[0]:
                b_pl = _load_place_burnin_quarter(
                    q,
                    decision,
                    place_model_family=place_model_family,
                    place_member=place_member,
                    pl_family_id=pl_family_id,
                    pl_ordering=pl_ordering,
                    registry=registry,
                )
                if not b_pl.empty:
                    burn_parts.append(b_pl)
            else:
                raise FileNotFoundError(f"missing scored quarter {q} Place candidates: {pf}")
        if burn_parts:
            parts.extend(burn_parts)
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
        qn_dfs = [pd.read_parquet(q_base / q / "quinella-pairs.parquet") for q in quarters]
        dfp = pd.concat(qn_dfs, ignore_index=True)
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

        # (d) BRACKET_QUINELLA (from exported OOF parquets + raw settlement lookup)
        bq_dfs = [
            pd.read_parquet(bracket_root / decision / stem / q / "bracket-candidates.parquet")
            for q in quarters
        ]
        bq = pd.concat(bq_dfs, ignore_index=True)
        waku_settle = waku_by_d[decision][
            [
                "race_id",
                "combination",
                "meeting_id",
                "pool_yen",
                "hit",
                "dividend",
                "starter",
                "refunded",
            ]
        ].drop_duplicates(["race_id", "combination"], keep="last")
        bq = bq.merge(waku_settle, on=["race_id", "combination"], how="inner")
        parts.append(
            pd.DataFrame(
                {
                    "race_id": bq["race_id"].astype(str),
                    "race_date": pd.to_datetime(bq["race_date"]),
                    "quarter": bq["quarter"].astype(str),
                    "train_end_quarter": bq["train_end_quarter"].astype(str),
                    "meeting_id": bq["meeting_id"].astype(str),
                    "pool": "BRACKET_QUINELLA",
                    "ticket_key": bq["combination"].astype(str),
                    "horse_ids": bq["horse_ids"].astype(str),
                    "q_pool_d": bq["q_pool"].to_numpy(dtype=float),
                    "ev": bq["ev"].to_numpy(dtype=float),
                    "sd_ticket": bq["sd_ticket"].to_numpy(dtype=float),
                    "pool_yen": bq["pool_yen"].to_numpy(dtype=float),
                    "v_hat": bq["v_hat"].to_numpy(dtype=float),
                    "hit": bq["hit"].to_numpy(dtype=bool),
                    "dividend": bq["dividend"].to_numpy(dtype=float),
                    "starter": bq["starter"].to_numpy(dtype=bool),
                    "refunded": bq["refunded"].to_numpy(dtype=bool),
                    "is_jump": False,
                    "floor_bound": False,
                }
            )
        )

        merged_d = pd.concat(parts, ignore_index=True)
        if decision == "T-3":
            merged_d = _attach_pre_t3_velocity(merged_d, quarters)
        lft.validate_locked_pools(merged_d)
        mr.verify_causal_inputs(merged_d)
        out_by_d[decision] = merged_d

    return out_by_d, bracket_root


def render_report(
    result: lft.LateFlowTimingResult,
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
        f"# T-3 vs BET adverse-selection, late-flow gate & WAKU OOF study (Japan, #{lft.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates the locked "
        "4-pool universe (WIN, PLACE, BRACKET_QUINELLA with ¥1,000 own-stake capacity dilution, "
        "and QUINELLA; WIDE, TRIO, and FORECAST excluded) across T-3 commit, BET plain, BET "
        "prior-quarter adverse-flow veto, and the causal two-pass T-3 -> BET horizon. Nothing is "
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
        "## Timing & late-flow gate returns across locked pools "
        "(flat ¥100, BRACKET_QUINELLA at ¥1,000 dilution)",
        "",
        markdown_table(result.returns),
        "",
        "## Adverse-selection flow tercile diagnostics on T-3 overlays (EV >= 1.05)",
        "",
        markdown_table(result.flow_diagnostics),
        "",
        "## Prior-quarter adverse-flow veto cutpoints (delta_ln_q)",
        "",
        markdown_table(result.cutpoints),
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
            variant=lft.variant_name(pool, pol, m),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={"model": "late_flow_timing", "pool": pool, "policy": pol},
            params=lft.record_params(spec, pool=pool, policy=pol, margin=m),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for pool, pol, m in lft.all_variant_specs(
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
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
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
            place_model_family=place_model_family,
            pair_family=pair_family,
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
    bracket_root = out_dir / "models" / "bracket_quinella"
    try:
        if load is None:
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
            candidates, bracket_root = _load_and_export_candidates(
                spec,
                stem=stem,
                win_gate=resolved_gate,
                place_member=resolved_place,
                pl_ordering=resolved_ordering,
                registry=registry,
                log=log,
            )
        else:
            candidates = load(spec)
        result = lft.score_study(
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
        "family": f"`{fam_id}`, spec sha256 `{spec_hash}`",
        "hypothesis": str(spec["hypothesis_id"]),
        "resolved_win_gate": f"`{resolved_gate}`",
        "resolved_ordering": f"`{resolved_ordering}`",
        "bracket_export_dir": f"`{bracket_root}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "late-flow-timing"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.flow_diagnostics.to_parquet(folder / f"{stem}-flow-diagnostics.parquet", index=False)
    result.cutpoints.to_parquet(folder / f"{stem}-cutpoints.parquet", index=False)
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
    return RunOutcome(spec_hash=spec_hash, report_path=report, bracket_export_root=bracket_root)


def late_flow_timing_command(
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
    pl_family_id: Annotated[
        str, typer.Option("--pl-family-id", help="#1307 Plackett-Luce ordering family id.")
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str | None,
        typer.Option("--pl-ordering", help="Optional #1307 ordering; resolved at runtime."),
    ] = None,
) -> None:
    """Run #1358: T-3 vs BET adverse-selection, late-flow gate and Bracket Quinella OOF export."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        win_family=win_family,
        win_gate=win_gate,
        place_family=place_family,
        pair_family=pair_family,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": lft.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "bracket_export_root": str(outcome.bracket_export_root),
            },
            indent=2,
        )
    )
