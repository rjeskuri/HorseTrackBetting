"""64-core VM & Mac walk-forward runner for `japan-wide-trio-v4` (#1372, epic #1185).

Validates upgraded `WIDE` (`QUINELLA_PLACE`) and `TRIO` (`三連複`) prediction and portfolio sizing
across `2022Q1..2026Q3` (`19` scored quarters, `1,375` JRA meetings, `0` holdout opens):
1. Loads `0a` (`dual_stage_order`) `(u_1, u_2, u_3, psi_{ij})` cards, `#1342` (`place_model`)
   dedicated Place-GBM OOF `p_place`, `#1359` (`ev_calibration_dml`) runner `conf_dml`, `#1370`
   4-pool (`WIN, PLACE, BRACKET_QUINELLA, QUINELLA`) OOF candidates (with `v3` causal fine-band
   `PLACE`), and Team-Nave `WIDE` & `SANFUKU` boards at `T-10`, `T-3`, and `LAST-ODDS` via
   D14-safe PyArrow row-group footer filtering.
2. Tunes Stage-3 `(place_eta, psi_3_scale)` strictly `< q` (with 7-day embargo) on prior joint
   `WIDE + TRIO` log-loss, prices `WIDE` via exact JRA affine `[odds_lo, odds_hi]` co-placer
   weighting over `0a+Place` 3rd-finisher probabilities, fits `< q` `0b`-style closing-share drift
   ridge (`T-10 -> T-3` momentum + cross-pool smart-money gap + `WIDE` range spread), fits `< q`
   per-odds-band probability blends `alpha_b`, and fits `< q` 2D monotone `(EV_raw, odds_band)` +
   fine-regime ridge meta-calibrators.
3. Evaluates all `14` pre-registered `japan-wide-trio-v4` variants in parallel (at both full
   `tau=200k, cap=10k` and tomorrow's `¥40,000` deposit `tau=80k, cap=4k`), builds standalone &
   odds-band ROI tables for `WIDE` and `TRIO_v2`, runs 10,000-rep paired meeting contrasts,
   3-venue Saturday peak intraday funding `F_d` vs `¥40,000`, and Hansen SPA + Romano-Wolf StepM.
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
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval import snooping
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.holdout import _git_sha, development_filter, is_holdout_day
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.snapshot import BoardLag, load_board_lag
from horsetrack.countries.japan.features.store import decision_offset
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3
from horsetrack.countries.japan.studies import dynamic_staking_v3_run as ds3r
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import multipool_router_run as mrr
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import wide_quinella as wq
from horsetrack.countries.japan.studies import wide_trio_v4 as wtv4
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
BOOTSTRAP_SEED = 13724

STAGE3_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.35, 0.0),
    (0.0, 0.35),
    (0.35, 0.25),
    (0.50, 0.35),
    (0.65, 0.50),
)


@dataclass(frozen=True)
class V4RunOutcome:
    spec_hash: str
    report_path: Path
    summary_json_path: Path
    result: wtv4.WideTrioV4Result


@dataclass(frozen=True)
class YearWideBoards:
    priced_d: dict[str, pd.DataFrame]
    scratched_d: dict[str, pd.DataFrame]
    final_odds: pd.DataFrame


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
    meta_cal_family: str = "japan-regime-meta-calibrator-v1",
    dual_stage_family: str = "japan-dual-stage-order-v1",
    place_family: str = "japan-place-model-v3",
    ev_cal_family: str = "japan-ev-calibration-dml-v1",
    pl_family_id: str = "japan-gbm-blend-pl-v1",
) -> dict[str, Any]:
    qs = tuple(wrr.scored_quarters()[4:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return wtv4.build_v4_spec(
        quarters=qs,
        bootstrap=boot,
        upstream_ref={
            "meta_cal_family": meta_cal_family,
            "dual_stage_family": dual_stage_family,
            "place_family": place_family,
            "ev_cal_family": ev_cal_family,
            "pl_family_id": pl_family_id,
        },
    ) | {"sources": list(SOURCES)}


def _require_frozen_v4_spec(reg: Registry, spec: Mapping[str, Any]) -> None:
    fam = str(spec["family_id"])
    frozen = reg.frozen_spec_hash(fam)
    want = _spec_hash(spec)
    if frozen != want:
        raise RuntimeError(f"frozen spec mismatch for {fam}: {frozen} != {want}")


def _frame_builds(
    spec: Mapping[str, Any],
    *,
    registry: Registry | None = None,
) -> dict[str, str]:
    sub_spec = {
        "decisions": ["T-3"],
        "quarters": [str(q) for q in spec["quarters"]],
        "families": {},
    }
    builds = wrr.store_builds(sub_spec)
    years = sorted({int(str(q)[:4]) for q in spec["quarters"]})
    if years:
        y_span = f"{years[0]}-{years[-1]}"
        card_files = [frame_dir() / "runners" / "card" / f"{y:04d}.parquet" for y in years]
        builds["frame_card"] = f"card/{y_span}@{eer._files_digest(card_files)}"
        for kind in ("WIDE", "SANFUKU"):
            tn_files = [
                paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{y:04d}.parquet"
                for y in years
            ]
            builds[f"teamnave_odds/{kind}"] = (
                f"teamnave_odds/{kind}/{y_span}@{eer._files_digest(tn_files)}"
            )
    up = spec.get("upstream_ref") or {}
    if registry is not None:
        for key in (
            "meta_cal_family",
            "dual_stage_family",
            "place_family",
            "ev_cal_family",
            "pl_family_id",
        ):
            fam = up.get(key)
            if fam:
                h = registry.frozen_spec_hash(str(fam))
                if h:
                    builds[f"upstream:{fam}"] = f"{fam}@{h[:16]}"
    return dict(sorted(builds.items()))


def _norm_pair_one(raw: object) -> str:
    parts = str(raw).replace("-", ",").split(",")
    if len(parts) != 2:
        return ""
    try:
        a, b = sorted((int(parts[0]), int(parts[1])))
    except ValueError:
        return ""
    return f"{a},{b}" if (1 <= a < b <= 18) else ""


def _normalize_wide_pairs_fast(series: pd.Series) -> np.ndarray:
    if series.empty:
        return np.empty(0, dtype=object)
    codes, uniques = pd.factorize(series.to_numpy(), sort=False)
    norm_u = np.array([_norm_pair_one(u) for u in uniques], dtype=object)
    out = np.full(len(series), "", dtype=object)
    ok = codes >= 0
    out[ok] = norm_u[codes[ok]]
    return out


def _parse_wide_yprice(
    yp: pd.DataFrame,
) -> tuple[dict[str, float], dict[tuple[str, str], float], set[tuple[str, str]], set[str]]:
    """Extract `(pool_yen_map, div_map, refund_set, settled_races)` for `QUINELLA_PLACE` (`WIDE`)
    from race-deduplicated `y_price`."""
    p_col = "y_pool_yen_quinella_place"
    c_col = "y_div_quinella_place_combinations"
    y_col = "y_div_quinella_place_yen"
    r_col = "y_div_quinella_place_refund"

    pool_map: dict[str, float] = {}
    div_map: dict[tuple[str, str], float] = {}
    ref_set: set[tuple[str, str]] = set()
    settled_races: set[str] = set()
    if c_col not in yp.columns or y_col not in yp.columns:
        return pool_map, div_map, ref_set, settled_races

    p_vals = yp[p_col] if p_col in yp.columns else [None] * len(yp)
    r_vals = yp[r_col] if r_col in yp.columns else [None] * len(yp)
    for rid_raw, p_yen, combos, yens, refs in zip(
        yp["race_id"], p_vals, yp[c_col], yp[y_col], r_vals, strict=True
    ):
        rid = str(rid_raw)
        if p_yen is not None and not (isinstance(p_yen, float) and np.isnan(p_yen)):
            val = float(p_yen)
            if np.isfinite(val) and val > 0.0:
                pool_map[rid] = val
        if combos is None or isinstance(combos, float):
            continue
        combos_list = list(combos)
        yens_list = (
            [None] * len(combos_list) if yens is None or isinstance(yens, float) else list(yens)
        )
        refs_list = (
            [False] * len(combos_list) if refs is None or isinstance(refs, float) else list(refs)
        )
        for idx, c_raw in enumerate(combos_list):
            c_norm = _norm_pair_one(c_raw)
            if not c_norm:
                continue
            is_ref = bool(refs_list[idx]) if idx < len(refs_list) else False
            if is_ref:
                ref_set.add((rid, c_norm))
                continue
            y_val = yens_list[idx] if idx < len(yens_list) else None
            if y_val is None or (isinstance(y_val, float) and np.isnan(y_val)):
                continue
            fv = float(y_val)
            if np.isfinite(fv) and fv > 0.0:
                div_map[(rid, c_norm)] = fv
                settled_races.add(rid)
    return pool_map, div_map, ref_set, settled_races


def _load_tn_wide_boards_year(
    year: int,
    race_post: Mapping[str, pd.Timestamp],
    *,
    dev_days: set[date] | None = None,
    decisions: Sequence[str] = ("T-10", "T-3"),
    lag: BoardLag,
) -> YearWideBoards:
    """Two-pass D14-safe PyArrow C++ row-group reader for `teamnave_odds/WIDE/<year>.parquet`
    extracting `[odds_lo, odds_hi]` at `decisions` (`T-10`, `T-3`) and closing `LAST-ODDS` while
    skipping every holdout-day row group unread via Parquet footer statistics."""
    empty = YearWideBoards(
        priced_d={
            d: pd.DataFrame(columns=["race_id", "combination", "odds_lo", "odds_hi"])
            for d in decisions
        },
        scratched_d={d: pd.DataFrame(columns=["race_id", "combination"]) for d in decisions},
        final_odds=pd.DataFrame(
            columns=["race_id", "combination", "final_odds_lo", "final_odds_hi"]
        ),
    )
    path = paths.processed_dir("teamnave") / "teamnave_odds" / "WIDE" / f"{year:04d}.parquet"
    if not path.is_file() or not race_post:
        return empty

    valid_days: set[date] | None = None
    if dev_days is not None:
        valid_days = {d for d in dev_days if not is_holdout_day(COUNTRY, d)}
        if not valid_days:
            return empty
    min_day = min(valid_days) if valid_days else None
    max_day = max(valid_days) if valid_days else None
    pa_valid_days = (
        pa.array(sorted(valid_days), type=pa.date32()) if valid_days is not None else None
    )

    rids = list(race_post.keys())
    pa_rids = pa.array(rids, type=pa.string())
    pf = pq.ParquetFile(path)
    rd_idx = pf.schema_arrow.get_field_index("race_date")

    def _keep_rg(rg_i: int) -> bool:
        if rd_idx < 0:
            return True
        st = pf.metadata.row_group(rg_i).column(rd_idx).statistics
        if st is None or not st.has_min_max or st.null_count != 0:
            return True
        if st.min == st.max:
            if is_holdout_day(COUNTRY, st.min):
                return False
            return valid_days is None or (st.min in valid_days)
        if min_day is not None and max_day is not None:
            return not (st.max < min_day or st.min > max_day)
        return True

    priced_parts: list[pd.DataFrame] = []
    scr_parts: list[pd.DataFrame] = []
    p1_cols = [
        "race_id",
        "race_date",
        "seq",
        "stamp_label",
        "stamp_utc",
        "odds",
        "scratched",
        "is_holdout_day",
    ]
    for rg_idx in range(pf.num_row_groups):
        if not _keep_rg(rg_idx):
            continue
        tbl = pf.read_row_group(rg_idx, columns=p1_cols)
        if tbl.num_rows == 0:
            continue
        not_holdout = pc.invert(pc.fill_null(tbl["is_holdout_day"], True))
        in_dev = pc.is_in(tbl["race_id"], value_set=pa_rids)
        base_m = pc.and_(not_holdout, in_dev)
        if pa_valid_days is not None:
            base_m = pc.and_(base_m, pc.is_in(tbl["race_date"], value_set=pa_valid_days))
        if not pc.any(base_m).as_py():
            continue
        sub = tbl.filter(base_m)
        is_scr = pc.fill_null(sub["scratched"], False)
        priced_m = pc.and_(
            pc.invert(is_scr),
            pc.and_(pc.is_valid(sub["odds"]), pc.greater(sub["odds"], 0.0)),
        )
        if pc.any(priced_m).as_py():
            priced_parts.append(
                sub.select(["race_id", "seq", "stamp_label", "stamp_utc"])
                .filter(priced_m)
                .to_pandas()
                .drop_duplicates(["race_id", "seq"])
            )
        if pc.any(is_scr).as_py():
            scr_parts.append(
                sub.select(["race_id", "seq", "stamp_label", "stamp_utc"])
                .filter(is_scr)
                .to_pandas()
                .drop_duplicates(["race_id", "seq"])
            )

    if not priced_parts:
        return empty

    priced_snaps = pd.concat(priced_parts, ignore_index=True).drop_duplicates(["race_id", "seq"])
    priced_snaps["race_id"] = priced_snaps["race_id"].astype(str)
    priced_snaps["seq"] = priced_snaps["seq"].astype(int)

    last_snaps = priced_snaps[priced_snaps["stamp_label"].astype(str) == "LAST-ODDS"]
    if not last_snaps.empty:
        last_seq_df = (
            last_snaps.sort_values(["race_id", "seq"], kind="mergesort")
            .groupby("race_id", as_index=False)
            .tail(1)[["race_id", "seq"]]
            .copy()
        )
    else:
        last_seq_df = pd.DataFrame(columns=["race_id", "seq"])

    timed = priced_snaps[
        priced_snaps["stamp_utc"].notna() & (priced_snaps["stamp_label"].astype(str) != "LAST-ODDS")
    ].copy()
    if timed.empty:
        return empty

    timed["post_ts"] = pd.to_datetime(timed["race_id"].map(race_post), utc=True)
    timed = timed[timed["post_ts"].notna()].copy()
    if timed.empty:
        return empty
    timed["stamp_min"] = pd.to_datetime(timed["stamp_utc"], utc=True).dt.floor("min")
    mins_to_post = (timed["post_ts"] - timed["stamp_min"]).dt.total_seconds().to_numpy(float) / 60.0
    timed["avail_ts"] = timed["stamp_min"] + pd.to_timedelta(
        eer._banded_lag_seconds(mins_to_post, lag), unit="s"
    )

    if scr_parts:
        scr_snaps = pd.concat(scr_parts, ignore_index=True).drop_duplicates(["race_id", "seq"])
        scr_snaps["race_id"] = scr_snaps["race_id"].astype(str)
        scr_snaps["seq"] = scr_snaps["seq"].astype(int)
        scr_timed = scr_snaps[
            scr_snaps["stamp_utc"].notna() & (scr_snaps["stamp_label"].astype(str) != "LAST-ODDS")
        ].copy()
        if not scr_timed.empty:
            scr_timed["post_ts"] = pd.to_datetime(scr_timed["race_id"].map(race_post), utc=True)
            scr_timed = scr_timed[scr_timed["post_ts"].notna()].copy()
            scr_timed["stamp_min"] = pd.to_datetime(scr_timed["stamp_utc"], utc=True).dt.floor(
                "min"
            )
            scr_m = (scr_timed["post_ts"] - scr_timed["stamp_min"]).dt.total_seconds().to_numpy(
                float
            ) / 60.0
            scr_timed["avail_ts"] = scr_timed["stamp_min"] + pd.to_timedelta(
                eer._banded_lag_seconds(scr_m, lag), unit="s"
            )
    else:
        scr_timed = pd.DataFrame()

    dec_seq_dfs: dict[str, pd.DataFrame] = {}
    newer_scr_dfs: dict[str, pd.DataFrame] = {}
    needed_pair_parts: list[pd.DataFrame] = []
    if not last_seq_df.empty:
        needed_pair_parts.append(last_seq_df[["race_id", "seq"]])

    for d in decisions:
        off_s = decision_offset(d).total_seconds()
        dec_ts = timed["post_ts"] - pd.to_timedelta(off_s, unit="s")
        elig = timed[(timed["stamp_min"] <= dec_ts) & (timed["avail_ts"] <= dec_ts)]
        if elig.empty:
            dec_seq_dfs[d] = pd.DataFrame(columns=["race_id", "seq", "stamp_min"])
            newer_scr_dfs[d] = pd.DataFrame(columns=["race_id", "seq"])
            continue
        picked = (
            elig.sort_values(["race_id", "stamp_min", "seq"], kind="mergesort")
            .groupby("race_id", as_index=False)
            .tail(1)[["race_id", "seq", "stamp_min"]]
        )
        dec_seq_dfs[d] = picked
        needed_pair_parts.append(picked[["race_id", "seq"]])

        if not scr_timed.empty:
            s_dec_ts = scr_timed["post_ts"] - pd.to_timedelta(off_s, unit="s")
            s_elig = scr_timed[
                (scr_timed["stamp_min"] <= s_dec_ts) & (scr_timed["avail_ts"] <= s_dec_ts)
            ].merge(
                picked.rename(columns={"seq": "picked_seq", "stamp_min": "picked_stamp"}),
                on="race_id",
                how="inner",
            )
            is_newer = (s_elig["stamp_min"] > s_elig["picked_stamp"]) | (
                (s_elig["stamp_min"] == s_elig["picked_stamp"])
                & (s_elig["seq"] > s_elig["picked_seq"])
            )
            s_newer = s_elig[is_newer][["race_id", "seq"]].drop_duplicates()
            newer_scr_dfs[d] = s_newer
            if not s_newer.empty:
                needed_pair_parts.append(s_newer)
        else:
            newer_scr_dfs[d] = pd.DataFrame(columns=["race_id", "seq"])

    if not any(not df_d.empty for df_d in dec_seq_dfs.values()):
        return empty

    needed_pairs = pd.concat(needed_pair_parts, ignore_index=True).drop_duplicates(
        ["race_id", "seq"]
    )
    needed_pairs["race_id"] = needed_pairs["race_id"].astype(str)
    needed_pairs["seq"] = needed_pairs["seq"].astype(int)
    pa_need_rids = pa.array(needed_pairs["race_id"].unique().tolist(), type=pa.string())
    pa_need_seqs = pa.array(needed_pairs["seq"].unique().tolist(), type=pa.int32())

    p2_cols = [
        "race_id",
        "race_date",
        "seq",
        "combination",
        "odds",
        "odds_hi",
        "scratched",
        "is_holdout_day",
    ]
    row_chunks: list[pd.DataFrame] = []
    for rg_idx in range(pf.num_row_groups):
        if not _keep_rg(rg_idx):
            continue
        tbl = pf.read_row_group(rg_idx, columns=p2_cols)
        if tbl.num_rows == 0:
            continue
        m = pc.and_(
            pc.invert(pc.fill_null(tbl["is_holdout_day"], True)),
            pc.and_(
                pc.is_in(tbl["race_id"], value_set=pa_need_rids),
                pc.is_in(tbl["seq"], value_set=pa_need_seqs),
            ),
        )
        if pa_valid_days is not None:
            m = pc.and_(m, pc.is_in(tbl["race_date"], value_set=pa_valid_days))
        if not pc.any(m).as_py():
            continue
        chunk = (
            tbl.select(["race_id", "seq", "combination", "odds", "odds_hi", "scratched"])
            .filter(m)
            .to_pandas()
        )
        chunk["race_id"] = chunk["race_id"].astype(str)
        chunk["seq"] = chunk["seq"].astype(int)
        chunk = chunk.merge(needed_pairs, on=["race_id", "seq"], how="inner")
        if not chunk.empty:
            row_chunks.append(chunk)

    if not row_chunks:
        return empty

    matched = pd.concat(row_chunks, ignore_index=True)
    matched["combo_norm"] = _normalize_wide_pairs_fast(matched["combination"])
    matched = matched[matched["combo_norm"] != ""].copy()
    matched["scratched_b"] = matched["scratched"].fillna(False).astype(bool)
    matched["odds_lo_num"] = pd.to_numeric(matched["odds"], errors="coerce")
    matched["odds_hi_num"] = pd.to_numeric(matched["odds_hi"], errors="coerce")

    priced_rows = matched[
        (~matched["scratched_b"])
        & np.isfinite(matched["odds_lo_num"])
        & (matched["odds_lo_num"] > 0.0)
    ].copy()
    priced_rows["odds_hi_num"] = np.where(
        np.isfinite(priced_rows["odds_hi_num"])
        & (priced_rows["odds_hi_num"] >= priced_rows["odds_lo_num"]),
        priced_rows["odds_hi_num"],
        priced_rows["odds_lo_num"],
    )
    scr_rows = matched[matched["scratched_b"]]

    priced_out: dict[str, pd.DataFrame] = {}
    scr_out: dict[str, pd.DataFrame] = {}
    for d in decisions:
        p_seq = dec_seq_dfs[d]
        if p_seq.empty:
            priced_out[d] = pd.DataFrame(columns=["race_id", "combination", "odds_lo", "odds_hi"])
            scr_out[d] = pd.DataFrame(columns=["race_id", "combination"])
            continue
        sub_p = priced_rows.merge(p_seq[["race_id", "seq"]], on=["race_id", "seq"], how="inner")
        sub_p = sub_p.drop_duplicates(["race_id", "combo_norm"], keep="last")
        priced_out[d] = pd.DataFrame(
            {
                "race_id": sub_p["race_id"].to_numpy(),
                "combination": sub_p["combo_norm"].to_numpy(),
                "odds_lo": sub_p["odds_lo_num"].to_numpy(float),
                "odds_hi": sub_p["odds_hi_num"].to_numpy(float),
            }
        )
        n_scr = newer_scr_dfs[d]
        if not n_scr.empty and not scr_rows.empty:
            sub_s = scr_rows.merge(n_scr, on=["race_id", "seq"], how="inner").drop_duplicates(
                ["race_id", "combo_norm"]
            )
            scr_out[d] = pd.DataFrame(
                {
                    "race_id": sub_s["race_id"].to_numpy(),
                    "combination": sub_s["combo_norm"].to_numpy(),
                }
            )
        else:
            scr_out[d] = pd.DataFrame(columns=["race_id", "combination"])

    if not last_seq_df.empty:
        sub_f = priced_rows.merge(last_seq_df, on=["race_id", "seq"], how="inner").drop_duplicates(
            ["race_id", "combo_norm"], keep="last"
        )
        final_df = pd.DataFrame(
            {
                "race_id": sub_f["race_id"].to_numpy(),
                "combination": sub_f["combo_norm"].to_numpy(),
                "final_odds_lo": sub_f["odds_lo_num"].to_numpy(float),
                "final_odds_hi": sub_f["odds_hi_num"].to_numpy(float),
            }
        )
    else:
        final_df = pd.DataFrame(
            columns=["race_id", "combination", "final_odds_lo", "final_odds_hi"]
        )

    return YearWideBoards(priced_d=priced_out, scratched_d=scr_out, final_odds=final_df)


def _load_place_model_oof(
    base_models: Path,
    quarters: Sequence[str],
    *,
    place_family: str,
    registry: Registry | None,
) -> dict[tuple[str, str], float]:
    """Load `#1342` `place_model/T-3` (`blend_place_gbm_pl-predictions.parquet`) OOF `p_place`
    mapped by `(race_id, horse_id)`."""
    pl_root = base_models / "place_model" / "T-3"
    try:
        pl_base = mrr._resolve_export_dir(
            base_models / "place_model",
            "T-3",
            family_id=place_family,
            registry=registry,
        )
    except FileNotFoundError:
        cands = sorted(p for p in pl_root.iterdir() if p.is_dir()) if pl_root.is_dir() else []
        if not cands:
            return {}
        pl_base = cands[-1]

    out: dict[tuple[str, str], float] = {}
    for q in quarters:
        q_dir = pl_base / str(q)
        pf = q_dir / "blend_place_gbm_pl-predictions.parquet"
        if not pf.is_file():
            pf = q_dir / "place_gbm-predictions.parquet"
        if not pf.is_file():
            continue
        df_p = pd.read_parquet(pf, columns=["race_id", "horse_id", "p_place"])
        for rid, hid, pp in zip(
            df_p["race_id"].astype(str),
            df_p["horse_id"].astype(str),
            pd.to_numeric(df_p["p_place"], errors="coerce").to_numpy(float),
            strict=True,
        ):
            if np.isfinite(pp) and pp > 0.0:
                out[(rid, hid)] = float(pp)
    return out


def _build_wide_and_trio_v2_candidates(
    *,
    quarters_with_burnin: Sequence[str],
    scored_quarters: Sequence[str],
    cards_t3: Mapping[str, ds3.DualStageOrderingCard],
    runners_0a: pd.DataFrame,
    p_place_map: Mapping[tuple[str, str], float],
    legacy_runners_t3: pd.DataFrame | None,
    dml_runners_t3: pd.DataFrame,
    race_meta_map: Mapping[str, Mapping[str, Any]],
    wide_settlement: tuple[
        dict[str, float], dict[tuple[str, str], float], set[tuple[str, str]], set[str]
    ],
    trio_settlement: tuple[
        dict[str, float], dict[tuple[str, str], float], set[tuple[str, str]], set[str]
    ],
    n_boot: int,
    level: float,
    log: Callable[[str], None],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build causal `< q` 7d-embargo upgraded `QUINELLA_PLACE` (`WIDE`) and `TRIO` (`TRIO_v2`)
    candidates at `T-3`, tune `(place_eta, psi_3_scale)` strictly `< q`, run Gate 1 log-loss
    comparisons, and fit 2D `#1370`-v4 meta-calibrators."""
    years = sorted({int(str(q)[:4]) for q in quarters_with_burnin})
    lag_wide = load_board_lag(pool="QUINELLA_PLACE")
    lag_trio = load_board_lag(pool="TRIO")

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

    log(f"[v4] loading Team-Nave WIDE & SANFUKU (T-10, T-3, LAST-ODDS) across {years}...")
    wide_t3_parts: list[pd.DataFrame] = []
    wide_t10_parts: list[pd.DataFrame] = []
    wide_fin_parts: list[pd.DataFrame] = []
    trio_t3_parts: list[pd.DataFrame] = []
    trio_t10_parts: list[pd.DataFrame] = []
    trio_fin_parts: list[pd.DataFrame] = []

    active_years = [y for y in years if race_post_by_year.get(y)]
    board_tasks = [(kind, y) for y in active_years for kind in ("WIDE", "TRIO")]

    def _run_board_task(task: tuple[str, int]) -> tuple[str, Any]:
        kind, yr = task
        if kind == "WIDE":
            return (
                "WIDE",
                _load_tn_wide_boards_year(
                    yr,
                    race_post_by_year[yr],
                    dev_days=dev_days_by_year[yr],
                    decisions=("T-10", "T-3"),
                    lag=lag_wide,
                ),
            )
        return (
            "TRIO",
            eer._load_tn_exotic_boards_year(
                "TRIO",
                yr,
                race_post_by_year[yr],
                dev_days=dev_days_by_year[yr],
                decisions=("T-10", "T-3"),
                lag=lag_trio,
            ),
        )

    if len(board_tasks) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(board_tasks))) as ex_b:
            loaded_tasks = list(ex_b.map(_run_board_task, board_tasks))
    else:
        loaded_tasks = [_run_board_task(t) for t in board_tasks]

    for kind, res in loaded_tasks:
        if kind == "WIDE":
            wb = res
            for d_name, dest in (("T-3", wide_t3_parts), ("T-10", wide_t10_parts)):
                pdf = wb.priced_d[d_name]
                if not pdf.empty:
                    sdf = wb.scratched_d[d_name]
                    if not sdf.empty:
                        pdf = pdf.merge(
                            sdf.assign(_scr=True), on=["race_id", "combination"], how="left"
                        )
                        pdf = pdf[pdf["_scr"].isna()].drop(columns=["_scr"])
                    dest.append(pdf)
            if not wb.final_odds.empty:
                wide_fin_parts.append(wb.final_odds)
        else:
            tb = res
            for d_name, dest_t in (("T-3", trio_t3_parts), ("T-10", trio_t10_parts)):
                tdf = tb.priced_d[d_name]
                if not tdf.empty:
                    tsdf = tb.scratched_d[d_name]
                    if not tsdf.empty:
                        tdf = tdf.merge(
                            tsdf.assign(_scr=True), on=["race_id", "combination"], how="left"
                        )
                        tdf = tdf[tdf["_scr"].isna()].drop(columns=["_scr"])
                    dest_t.append(tdf)
            if not tb.final_odds.empty:
                trio_fin_parts.append(tb.final_odds)

    # Precompute runner Place vector per race & legacy #1307 lookup
    p_place_by_race: dict[str, np.ndarray] = {}
    hno_to_hid_race: dict[str, dict[int, str]] = {}
    for rid_s, card in cards_t3.items():
        hno_to_hid_race[rid_s] = {
            int(hn): str(hi) for hn, hi in zip(card.horse_nos, card.horse_ids, strict=True)
        }
        pp_vec = np.array(
            [p_place_map.get((rid_s, str(hi)), np.nan) for hi in card.horse_ids], dtype=float
        )
        if np.all(np.isfinite(pp_vec)) and float(np.sum(pp_vec)) > 0.0:
            p_place_by_race[rid_s] = pp_vec

    leg_by_race: dict[str, tuple[np.ndarray, tuple[float, float], np.ndarray]] = {}
    if legacy_runners_t3 is not None and not legacy_runners_t3.empty:
        for rid, grp in legacy_runners_t3.groupby("race_id", sort=False):
            g_s = grp.sort_values("horse_no", kind="mergesort")
            u_l = pd.to_numeric(g_s["u"], errors="coerce").to_numpy(dtype=float)
            if len(u_l) >= 3 and np.all(np.isfinite(u_l)):
                leg_by_race[str(rid)] = (
                    u_l,
                    (float(g_s["gamma_2"].iloc[0]), float(g_s["gamma_3"].iloc[0])),
                    g_s["horse_no"].to_numpy(int),
                )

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

    # 1. Causal `< q` (7d-embargo) Stage-3 `(place_eta, psi_3_scale)` tuning on winning TRIO & WIDE
    log("[v4] tuning Stage-3 (place_eta, psi_3_scale) strictly < q (7d embargo)...")
    w_pool_map, w_div_map, w_ref_set, w_settled = wide_settlement
    t_pool_map, t_div_map, t_ref_set, t_settled = trio_settlement

    # Collect per-race winner log-likelihood under each Stage-3 grid point across all dev races
    race_grid_ll: list[dict[str, Any]] = []
    trio_win_by_race: dict[str, list[str]] = {}
    for (r_k, c_k), dv in t_div_map.items():
        if dv > 0.0 and (r_k, c_k) not in t_ref_set:
            trio_win_by_race.setdefault(r_k, []).append(c_k)
    wide_win_by_race: dict[str, list[str]] = {}
    for (r_k, c_k), dv in w_div_map.items():
        if dv > 0.0 and (r_k, c_k) not in w_ref_set:
            wide_win_by_race.setdefault(r_k, []).append(c_k)

    for rid_s, card in cards_t3.items():
        if len(card.u1) < 4 or rid_s not in race_meta_map:
            continue
        m_r = race_meta_map[rid_s]
        if bool(m_r.get("is_jump", False)):
            continue
        tw = trio_win_by_race.get(rid_s, [])
        ww = wide_win_by_race.get(rid_s, [])
        if not tw and not ww:
            continue
        hno_pos = {int(h): pos for pos, h in enumerate(card.horse_nos)}
        tw_idx = []
        for c in tw:
            pts = [int(x) for x in c.split(",")]
            if len(pts) == 3 and all(p in hno_pos for p in pts):
                tw_idx.append((hno_pos[pts[0]], hno_pos[pts[1]], hno_pos[pts[2]]))
        ww_idx = []
        for c in ww:
            pts = [int(x) for x in c.split(",")]
            if len(pts) == 2 and all(p in hno_pos for p in pts):
                ww_idx.append((hno_pos[pts[0]], hno_pos[pts[1]]))
        if not tw_idx and not ww_idx:
            continue

        pp_r = p_place_by_race.get(rid_s)
        row_g: dict[str, Any] = {
            "race_id": rid_s,
            "quarter": str(m_r["quarter"]),
            "race_date": str(m_r["race_date"]),
        }
        for g_idx, (eta_g, psi_g) in enumerate(STAGE3_GRID):
            _, sym_g = wtv4.upgraded_top3_symmetric_tensor(
                card.u1,
                card.u2,
                card.u3,
                card.psi,
                p_place=pp_r,
                place_eta=eta_g,
                psi_3_scale=psi_g,
            )
            ll_t = (
                float(
                    np.mean(
                        [-np.log(max(float(sym_g[ia, ib, ic]), 1e-12)) for ia, ib, ic in tw_idx]
                    )
                )
                if tw_idx
                else np.nan
            )
            if ww_idx:
                pmat = np.sum(sym_g, axis=2)
                ll_w = float(
                    np.mean([-np.log(max(float(pmat[ia, ib]) / 3.0, 1e-12)) for ia, ib in ww_idx])
                )
            else:
                ll_w = np.nan
            row_g[f"ll_trio_{g_idx}"] = ll_t
            row_g[f"ll_wide_{g_idx}"] = ll_w
        race_grid_ll.append(row_g)

    grid_df = pd.DataFrame(race_grid_ll)
    chosen_stage3_by_q: dict[str, tuple[float, float]] = {}
    tuning_rows: list[dict[str, Any]] = []
    for q_k in scored_quarters:
        cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
        if grid_df.empty:
            chosen_stage3_by_q[str(q_k)] = (0.35, 0.25)
            continue
        pri = grid_df[
            (grid_df["quarter"].astype(str) < str(q_k))
            & (grid_df["race_date"].astype(str).str.slice(0, 10) <= cut_iso)
        ]
        if len(pri) < 100:
            chosen_stage3_by_q[str(q_k)] = (0.35, 0.25)
            continue
        best_g = 0
        best_score = float("inf")
        base_t = float(pri["ll_trio_0"].dropna().mean())
        base_w = float(pri["ll_wide_0"].dropna().mean())
        for g_idx in range(len(STAGE3_GRID)):
            mt = float(pri[f"ll_trio_{g_idx}"].dropna().mean())
            mw = float(pri[f"ll_wide_{g_idx}"].dropna().mean())
            joint = 0.5 * mt + 0.5 * mw
            if joint < best_score:
                best_score = joint
                best_g = g_idx
        eta_best, psi_best = STAGE3_GRID[best_g]
        chosen_stage3_by_q[str(q_k)] = (eta_best, psi_best)
        tuning_rows.append(
            {
                "quarter": str(q_k),
                "prior_races": int(len(pri)),
                "place_eta": eta_best,
                "psi_3_scale": psi_best,
                "prior_trio_ll_gain_nats": base_t - float(pri[f"ll_trio_{best_g}"].dropna().mean()),
                "prior_wide_ll_gain_nats": base_w - float(pri[f"ll_wide_{best_g}"].dropna().mean()),
            }
        )
    # Burn-in quarter uses conservative (0.35, 0.25) for downstream meta-calibrator burn-in rows
    for q_b in quarters_with_burnin:
        chosen_stage3_by_q.setdefault(str(q_b), (0.35, 0.25))

    logloss_rows: list[dict[str, Any]] = []
    calibrated_parts: list[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # 2A. Build & Meta-Calibrate Upgraded WIDE (`QUINELLA_PLACE`)
    # ------------------------------------------------------------------
    if wide_t3_parts:
        wdf = pd.concat(wide_t3_parts, ignore_index=True).drop_duplicates(
            ["race_id", "combination"], keep="last"
        )
        if wide_t10_parts:
            wt10 = (
                pd.concat(wide_t10_parts, ignore_index=True)
                .drop_duplicates(["race_id", "combination"], keep="last")
                .rename(columns={"odds_lo": "odds_lo_t10", "odds_hi": "odds_hi_t10"})
            )
            wdf = wdf.merge(wt10, on=["race_id", "combination"], how="left")
        else:
            wdf["odds_lo_t10"] = np.nan
            wdf["odds_hi_t10"] = np.nan
        if wide_fin_parts:
            wfin = pd.concat(wide_fin_parts, ignore_index=True).drop_duplicates(
                ["race_id", "combination"], keep="last"
            )
            wdf = wdf.merge(wfin, on=["race_id", "combination"], how="left")
        else:
            wdf["final_odds_lo"] = np.nan
            wdf["final_odds_hi"] = np.nan

        wdf = wdf[wdf["race_id"].isin(w_settled) & wdf["race_id"].isin(cards_t3)].reset_index(
            drop=True
        )
        log(f"[v4-wide] pricing {len(wdf):,} Team-Nave WIDE combinations via 0a+Place...")

        priced_chunks: list[pd.DataFrame] = []
        for rid, grp_w in wdf.groupby("race_id", sort=False):
            rid_s = str(rid)
            card = cards_t3[rid_s]
            m_r = race_meta_map[rid_s]
            q_r = str(m_r["quarter"])
            eta_q, psi_q = chosen_stage3_by_q.get(q_r, (0.35, 0.25))
            pr_w = float(m_r["payout_rates"].get(wtv4.WIDE_POOL, 0.775))

            pr_df = wtv4.price_wide_race_0a(
                combinations=grp_w["combination"].tolist(),
                odds_lo=grp_w["odds_lo"].to_numpy(float),
                odds_hi=grp_w["odds_hi"].to_numpy(float),
                u1=card.u1,
                u2=card.u2,
                u3=card.u3,
                psi=card.psi,
                horse_nos=card.horse_nos,
                p_place=p_place_by_race.get(rid_s),
                place_eta=eta_q,
                psi_3_scale=psi_q,
                payout_rate=pr_w,
                target_sum=3.0,
            )
            # Base 0a (v3) and Legacy #1307 (#1344) pair probabilities for Gate 1 comparison
            base_upg = wtv4.upgraded_top3_wide_and_trio_probs(
                card.u1,
                card.u2,
                card.u3,
                card.psi,
                p_place=None,
                place_eta=0.0,
                psi_3_scale=0.0,
                horse_nos=card.horse_nos,
            )
            pr_df["p_order_0a_base"] = [
                base_upg["wide_str"].get(k, np.nan) for k in pr_df["ticket_key"]
            ]
            if rid_s in leg_by_race:
                ul, gams, l_nos = leg_by_race[rid_s]
                p_leg_dict = wq.pl_pair_probs_race(ul, gammas=gams)
                leg_str = {
                    f"{min(int(l_nos[i]), int(l_nos[j]))},{max(int(l_nos[i]), int(l_nos[j]))}": p3
                    for (i, j), (_, p3) in p_leg_dict.items()
                }
                pr_df["p_order_1307"] = [leg_str.get(k, np.nan) for k in pr_df["ticket_key"]]
            else:
                pr_df["p_order_1307"] = np.nan

            q_t10 = wtv4.anchor_wide_range_q_pool(
                grp_w["odds_lo_t10"].to_numpy(float),
                grp_w["odds_hi_t10"].to_numpy(float),
                target_sum=3.0,
            )
            q_fin = wtv4.anchor_wide_range_q_pool(
                grp_w["final_odds_lo"].to_numpy(float),
                grp_w["final_odds_hi"].to_numpy(float),
                target_sum=3.0,
            )
            pr_df["race_id"] = rid_s
            pr_df["q_t10"] = q_t10
            pr_df["q_final"] = q_fin
            pr_df["floor_bound"] = bool(float(grp_w["odds_lo"].min()) <= 1.1 + 1e-9)
            pr_df["field_size"] = float(len(card.u1))
            priced_chunks.append(pr_df)

        if priced_chunks:
            wb_all = pd.concat(priced_chunks, ignore_index=True)
            ok_w = np.isfinite(wb_all["p_order_wide"].to_numpy(float)) & np.isfinite(
                wb_all["q_pool_wide"].to_numpy(float)
            )
            wb_all = wb_all.loc[ok_w].reset_index(drop=True)

            rids_w = wb_all["race_id"].astype(str).to_numpy()
            keys_w = wb_all["ticket_key"].astype(str).to_numpy()
            wb_all["quarter"] = [str(race_meta_map[r]["quarter"]) for r in rids_w]
            wb_all["race_date"] = [str(race_meta_map[r]["race_date"]) for r in rids_w]
            wb_all["venue"] = [str(race_meta_map[r]["venue"]) for r in rids_w]
            wb_all["race_no"] = [int(race_meta_map[r]["race_no"]) for r in rids_w]
            wb_all["class_tier"] = [str(race_meta_map[r]["class_tier"]) for r in rids_w]
            wb_all["pool"] = wtv4.WIDE_POOL
            wb_all["payout_rate_race"] = [
                float(race_meta_map[r]["payout_rates"].get(wtv4.WIDE_POOL, 0.775)) for r in rids_w
            ]
            wb_all["payout_rate_boost"] = wb_all["payout_rate_race"] - 0.775

            div_w = np.array(
                [w_div_map.get((r, c), 0.0) for r, c in zip(rids_w, keys_w, strict=True)],
                dtype=float,
            )
            ref_w = np.array(
                [(r, c) in w_ref_set for r, c in zip(rids_w, keys_w, strict=True)], dtype=bool
            )
            hit_w = (div_w > 0.0) & (~ref_w)
            wb_all["dividend_yen"] = div_w
            wb_all["dividend"] = div_w
            wb_all["refunded"] = ref_w
            wb_all["starter"] = ~ref_w
            wb_all["hit"] = hit_w
            wb_all["is_jump"] = False
            wb_all["pool_total_yen"] = [w_pool_map.get(r, np.nan) for r in rids_w]
            wb_all["pool_yen"] = wb_all["pool_total_yen"]

            # 0b-style closing-share drift features
            qp_w = wb_all["q_pool_wide"].to_numpy(float)
            po_w = wb_all["p_order_wide"].to_numpy(float)
            qt10_w = wb_all["q_t10"].to_numpy(float)
            qfin_w = wb_all["q_final"].to_numpy(float)
            ln_qd_w = np.log(np.clip(qp_w, 1e-6, 1.0))
            ln_qf_w = np.where(
                np.isfinite(qfin_w) & (qfin_w > 0.0), np.log(np.clip(qfin_w, 1e-6, 1.0)), np.nan
            )
            mom_w = np.where(
                np.isfinite(qt10_w) & (qt10_w > 0.0),
                ln_qd_w - np.log(np.clip(qt10_w, 1e-6, 1.0)),
                0.0,
            )
            wb_all["ln_q_d"] = ln_qd_w
            wb_all["ln_q_final"] = ln_qf_w
            wb_all["delta_ln_q_t10_t3"] = mom_w
            wb_all["xp_gap_d"] = np.log(np.clip(po_w, 1e-6, 1.0)) - ln_qd_w
            wb_all["odds_d"] = wb_all["exp_odds_struct"].to_numpy(float)

            q_arr_w = wb_all["quarter"].astype(str).to_numpy()
            rd_arr_w = wb_all["race_date"].astype(str).to_numpy()
            tier_arr_w = wb_all["class_tier"].astype(str).to_numpy()

            q_nowcast_w = qp_w.copy()
            pred_drift_w = np.zeros(len(wb_all), dtype=float)
            p_blend_v4 = np.full(len(wb_all), np.nan, dtype=float)
            p_blend_1344 = np.full(len(wb_all), np.nan, dtype=float)
            v_hat_w = np.full(len(wb_all), 35_000_000.0, dtype=float)

            for q_k in scored_quarters:
                cur_m = q_arr_w == str(q_k)
                if not cur_m.any():
                    continue
                dl_q = wtv4.predict_exotic_drift_oof(
                    wb_all, target_quarter=str(q_k), pool=wtv4.WIDE_POOL, embargo_days=7
                )
                pred_drift_w[cur_m] = dl_q[cur_m]
                q_nowcast_w[cur_m] = wtv4.apply_nowcast_share_shift(
                    qp_w[cur_m], dl_q[cur_m], rids_w[cur_m], target_sum=3.0
                )

            wb_blend_src = wb_all[
                ["quarter", "race_date", "race_id", "pool", "odds_d", "hit"]
            ].copy()
            wb_blend_src["q_pool"] = q_nowcast_w
            wb_blend_src["p_order"] = po_w

            leg_w_src = wb_all[["quarter", "race_date", "race_id", "pool", "odds_d", "hit"]].copy()
            leg_w_src["q_pool"] = wb_all["q_pool_lo_only"].to_numpy(float)
            leg_w_src["p_order"] = wb_all["p_order_1307"].to_numpy(float)

            for q_k in scored_quarters:
                cur_m = q_arr_w == str(q_k)
                if not cur_m.any():
                    continue
                # For < q alpha fitting, use qp_w on burn-in quarter if q_nowcast_w wasn't shifted
                alphas_w = wtv4.fit_band_blend_alphas_oof(
                    wb_blend_src,
                    target_quarter=str(q_k),
                    pool=wtv4.WIDE_POOL,
                    target_sum=3.0,
                    embargo_days=7,
                )
                p_blend_v4[cur_m] = wtv4.blend_band_probabilities(
                    q_nowcast_w[cur_m],
                    po_w[cur_m],
                    rids_w[cur_m],
                    wb_all.loc[cur_m, "odds_d"].to_numpy(float),
                    alphas_by_band=alphas_w,
                    pool=wtv4.WIDE_POOL,
                    target_sum=3.0,
                )
                if np.isfinite(leg_w_src.loc[cur_m, "p_order"].to_numpy(float)).any():
                    a_leg_w = wtv4.fit_band_blend_alphas_oof(
                        leg_w_src[np.isfinite(leg_w_src["p_order"].to_numpy(float))],
                        target_quarter=str(q_k),
                        pool=wtv4.WIDE_POOL,
                        target_sum=3.0,
                        embargo_days=7,
                    )
                    a_mean = float(np.mean(list(a_leg_w.values())))
                    p_blend_1344[cur_m] = wtv4.blend_band_probabilities(
                        leg_w_src.loc[cur_m, "q_pool"].to_numpy(float),
                        leg_w_src.loc[cur_m, "p_order"].to_numpy(float),
                        rids_w[cur_m],
                        wb_all.loc[cur_m, "odds_d"].to_numpy(float),
                        alphas_by_band={b: a_mean for b in wtv4.WIDE_ODDS_BANDS},
                        pool=wtv4.WIDE_POOL,
                        target_sum=3.0,
                    )

                cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
                pri_v = wb_all[(q_arr_w < str(q_k)) & (rd_arr_w <= cut_iso)]
                if not pri_v.empty:
                    v_tbl = ee.fit_pool_depth_oof(
                        pri_v.assign(quarter="2020Q1"), "2099Q1", quantile=0.25
                    )
                else:
                    v_tbl = {"__global__": 35_000_000.0}
                for idx_c in np.flatnonzero(cur_m):
                    v_hat_w[idx_c] = float(
                        v_tbl.get(str(tier_arr_w[idx_c]), v_tbl.get("__global__", 35_000_000.0))
                    )

            # Gate 1 Log-Loss for WIDE (per-race binary cross-entropy across pairs)
            sc_w = (
                np.isin(q_arr_w, list(scored_quarters))
                & (~wb_all["floor_bound"].to_numpy(bool))
                & np.isfinite(p_blend_v4)
            )
            if sc_w.any():
                sub_gw = wb_all.loc[sc_w].copy()
                pv4_c = np.clip(p_blend_v4[sc_w], 1e-9, 1.0 - 1e-9)
                qp_c = np.clip(sub_gw["q_pool_lo_only"].to_numpy(float), 1e-9, 1.0 - 1e-9)
                yw_c = sub_gw["hit"].to_numpy(float)
                sub_gw["bce_v4"] = -(yw_c * np.log(pv4_c) + (1.0 - yw_c) * np.log(1.0 - pv4_c))
                sub_gw["bce_qp"] = -(yw_c * np.log(qp_c) + (1.0 - yw_c) * np.log(1.0 - qp_c))
                p1344_sub = p_blend_1344[sc_w]
                ok_1344 = np.isfinite(p1344_sub)
                p1344_c = np.clip(np.where(ok_1344, p1344_sub, qp_c), 1e-9, 1.0 - 1e-9)
                sub_gw["bce_1344"] = -(
                    yw_c * np.log(p1344_c) + (1.0 - yw_c) * np.log(1.0 - p1344_c)
                )

                r_bce = sub_gw.groupby("race_id", as_index=True).agg(
                    race_date=("race_date", "first"),
                    venue=("venue", "first"),
                    bce_v4=("bce_v4", "mean"),
                    bce_qp=("bce_qp", "mean"),
                    bce_1344=("bce_1344", "mean"),
                )
                m_cl_w = pd.Series(
                    (r_bce["race_date"].astype(str) + ":" + r_bce["venue"].astype(str)).to_numpy(),
                    index=r_bce.index,
                )
                iv_w_qp = paired_bootstrap(
                    r_bce["bce_qp"] - r_bce["bce_v4"],
                    m_cl_w,
                    n_boot=n_boot,
                    level=level,
                    seed=BOOTSTRAP_SEED + 11,
                )
                iv_w_leg = paired_bootstrap(
                    r_bce["bce_1344"] - r_bce["bce_v4"],
                    m_cl_w,
                    n_boot=n_boot,
                    level=level,
                    seed=BOOTSTRAP_SEED + 12,
                )
                logloss_rows.append(
                    {
                        "pool": wtv4.WIDE_POOL,
                        "metric": "pair_bce_nats",
                        "n_races": int(len(r_bce)),
                        "ll_v4_upgraded": float(r_bce["bce_v4"].mean()),
                        "ll_q_pool": float(r_bce["bce_qp"].mean()),
                        "ll_1307_legacy": float(r_bce["bce_1344"].mean()),
                        "ll_v3_0a_base": np.nan,
                        "gain_vs_q_pool_nats": float(iv_w_qp.mean),
                        "gain_vs_q_pool_ci_lo": float(iv_w_qp.lo),
                        "gain_vs_1307_nats": float(iv_w_leg.mean),
                        "gain_vs_1307_ci_lo": float(iv_w_leg.lo),
                        "gain_vs_v3_nats": np.nan,
                        "gate1_pass": bool(iv_w_qp.lo > 0.0 and iv_w_leg.lo > 0.0),
                    }
                )

            # Calibrate structural expected dividend via < q empirical band kappa_p (#1135)
            exp_odds_close_w = wb_all["exp_odds_struct"].to_numpy(float)
            bands_idx_w = np.searchsorted(
                np.asarray(wtv4.WIDE_ODDS_EDGES, dtype=float), exp_odds_close_w, side="right"
            )
            n_bw = len(wtv4.WIDE_ODDS_BANDS)
            kappa_pw = np.ones(len(wb_all), dtype=float)
            sigma_dw = np.full(len(wb_all), 0.18, dtype=float)
            resid_drift_sq_w = np.where(
                np.isfinite(ln_qf_w), np.square((ln_qf_w - ln_qd_w) - pred_drift_w), np.nan
            )
            paid_hit_w = hit_w & (div_w > 0.0) & (exp_odds_close_w > 0.0)
            pay_ratio_w = np.where(
                paid_hit_w, (div_w / 100.0) / np.maximum(exp_odds_close_w, 1.1), np.nan
            )
            w0 = 40.0

            for q_k in scored_quarters:
                cur_m = q_arr_w == str(q_k)
                if not cur_m.any():
                    continue
                cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
                pri_m = (q_arr_w < str(q_k)) & (rd_arr_w <= cut_iso)
                ph = pri_m & paid_hit_w
                g_kap = float(np.clip(np.mean(pay_ratio_w[ph]), 0.80, 1.20)) if ph.any() else 1.0
                cnt_h = np.bincount(bands_idx_w[ph], minlength=n_bw).astype(float)
                sum_h = np.bincount(
                    bands_idx_w[ph], weights=np.clip(pay_ratio_w[ph], 0.35, 2.5), minlength=n_bw
                )
                kb = np.clip((sum_h + w0 * g_kap) / (cnt_h + w0), 0.75, 1.25)
                kappa_pw[cur_m] = kb[bands_idx_w[cur_m]]

                pd_ok = pri_m & np.isfinite(resid_drift_sq_w)
                g_var = (
                    float(np.clip(np.mean(resid_drift_sq_w[pd_ok]), 0.005, 0.64))
                    if pd_ok.any()
                    else 0.04
                )
                cnt_d = np.bincount(bands_idx_w[pd_ok], minlength=n_bw).astype(float)
                sum_d = np.bincount(
                    bands_idx_w[pd_ok],
                    weights=np.clip(resid_drift_sq_w[pd_ok], 0.0, 1.5),
                    minlength=n_bw,
                )
                sb = np.sqrt(np.clip((sum_d + w0 * g_var) / (cnt_d + w0), 0.004, 0.80))
                sigma_dw[cur_m] = sb[bands_idx_w[cur_m]]

            hids_w: list[str] = []
            agree_w = np.zeros(len(wb_all), dtype=float)
            for idx_r, (r_s, c_s) in enumerate(zip(rids_w, keys_w, strict=True)):
                hmap = hno_to_hid_race.get(r_s, {})
                nos_c = [int(x) for x in c_s.split(",")]
                hids_w.append("|".join(hmap.get(n_i, f"h{n_i}") for n_i in nos_c))
                agree_w[idx_r] = float(np.mean([agree_map.get((r_s, n_i), 0.0) for n_i in nos_c]))

            wb_all["horse_ids"] = hids_w
            wb_all["agree_score"] = agree_w
            wb_all["flow_align"] = -pred_drift_w
            wb_all["v_hat_pool"] = v_hat_w
            wb_all["kappa_pair_oof"] = kappa_pw
            wb_all["sigma_drift"] = sigma_dw
            odds_eff_w = np.maximum(1.1, exp_odds_close_w * kappa_pw)
            wb_all["odds_eff_d"] = odds_eff_w
            p_w_safe = np.where(np.isfinite(p_blend_v4), p_blend_v4, 0.0)
            wb_all["p_hit_est"] = p_w_safe
            wb_all["ev_raw"] = p_w_safe * odds_eff_w
            sd_cond_w = wb_all["sd_cond_odds"].to_numpy(float) * kappa_pw
            wb_all["sd_ticket"] = np.sqrt(
                np.maximum(
                    p_w_safe * (1.0 - p_w_safe) * np.square(odds_eff_w)
                    + p_w_safe * np.square(sd_cond_w),
                    1e-8,
                )
            )

            for meta_col in (
                "sub_regime",
                "fine_class",
                "weight_type",
                "is_filly_only",
                "rno_band",
                "venue_tier",
                "field_band",
                "post_utc",
            ):
                wb_all[meta_col] = [race_meta_map[r][meta_col] for r in rids_w]
            wb_all["intraday_draw_ae"] = 0.0
            wb_all["intraday_front_ae"] = 0.0
            wb_all["k_places"] = 3

            keep_w = np.isfinite(wb_all["ev_raw"].to_numpy(float)) & (
                wb_all["ev_raw"].to_numpy(float) >= 0.72
            )
            wb_sub = wb_all.loc[keep_w].reset_index(drop=True)
            wb_sub = ecd.attach_ticket_dml_confidence(wb_sub, dml_runners_t3)
            log(
                f"[v4-wide] fitting < q 7d-embargo 2D meta-calibrator "
                f"on {len(wb_sub):,} WIDE rows..."
            )
            wb_cal = wtv4.fit_v4_pool_meta_calibrator_oof(
                wb_sub, pool=wtv4.WIDE_POOL, quarters=scored_quarters, embargo_days=7
            )
            wb_scored = wb_cal[
                wb_cal["quarter"].astype(str).isin(set(scored_quarters))
            ].reset_index(drop=True)
            calibrated_parts.append(wb_scored)

    # ------------------------------------------------------------------
    # 2B. Build & Meta-Calibrate Upgraded TRIO (`TRIO_v2`)
    # ------------------------------------------------------------------
    if trio_t3_parts:
        tdf = pd.concat(trio_t3_parts, ignore_index=True)
        tdf["combination"] = eer._normalize_combinations_fast(tdf["combination"], "TRIO")
        tdf = tdf[tdf["combination"] != ""].drop_duplicates(["race_id", "combination"], keep="last")

        if trio_t10_parts:
            tt10 = pd.concat(trio_t10_parts, ignore_index=True)
            tt10["combination"] = eer._normalize_combinations_fast(tt10["combination"], "TRIO")
            tt10 = (
                tt10[tt10["combination"] != ""]
                .drop_duplicates(["race_id", "combination"], keep="last")
                .rename(columns={"odds_d": "odds_t10"})
            )
            tdf = tdf.merge(tt10, on=["race_id", "combination"], how="left")
        else:
            tdf["odds_t10"] = np.nan

        if trio_fin_parts:
            tfin = pd.concat(trio_fin_parts, ignore_index=True)
            tfin["combination"] = eer._normalize_combinations_fast(tfin["combination"], "TRIO")
            tfin = tfin[tfin["combination"] != ""].drop_duplicates(
                ["race_id", "combination"], keep="last"
            )
            tdf = tdf.merge(tfin, on=["race_id", "combination"], how="left")
        else:
            tdf["final_odds"] = np.nan

        tdf = tdf[tdf["race_id"].isin(t_settled) & tdf["race_id"].isin(cards_t3)].reset_index(
            drop=True
        )
        log(f"[v4-trio] scoring upgraded 0a+Place+psi3 TRIO probabilities ({len(tdf):,} rows)...")

        ptrio_v2_map: dict[str, dict[str, float]] = {}
        ptrio_v1_map: dict[str, dict[str, float]] = {}
        ptrio_leg_map: dict[str, dict[str, float]] = {}
        trio_floor_races: set[str] = set()
        trio_fsize_race: dict[str, float] = {}

        for rid, grp_t in tdf.groupby("race_id", sort=False):
            rid_s = str(rid)
            card = cards_t3[rid_s]
            if len(card.u1) < 4:
                continue
            if float(grp_t["odds_d"].min()) <= 1.1 + 1e-9:
                trio_floor_races.add(rid_s)
            trio_fsize_race[rid_s] = float(len(card.u1))
            q_r = str(race_meta_map[rid_s]["quarter"])
            eta_q, psi_q = chosen_stage3_by_q.get(q_r, (0.35, 0.25))
            upg_t = wtv4.upgraded_top3_wide_and_trio_probs(
                card.u1,
                card.u2,
                card.u3,
                card.psi,
                p_place=p_place_by_race.get(rid_s),
                place_eta=eta_q,
                psi_3_scale=psi_q,
                horse_nos=card.horse_nos,
            )
            ptrio_v2_map[rid_s] = upg_t["trio_str"]
            ptrio_v1_map[rid_s] = ds3.dual_trio_probs_race(
                card.u1, card.u2, card.u3, card.psi, card.horse_nos
            )
            if rid_s in leg_by_race:
                ul, gams, l_nos = leg_by_race[rid_s]
                ptrio_leg_map[rid_s] = ee.pl_trio_probs_race(ul, l_nos, gammas=gams)

        tdf = tdf[tdf["race_id"].isin(ptrio_v2_map)].reset_index(drop=True)
        rids_t = tdf["race_id"].astype(str).to_numpy()
        combs_t = tdf["combination"].astype(str).to_numpy()
        p_v2 = np.array(
            [ptrio_v2_map[r].get(c, np.nan) for r, c in zip(rids_t, combs_t, strict=True)],
            dtype=float,
        )
        p_v1 = np.array(
            [ptrio_v1_map[r].get(c, np.nan) for r, c in zip(rids_t, combs_t, strict=True)],
            dtype=float,
        )
        p_leg_t = np.array(
            [
                ptrio_leg_map[r].get(c, np.nan) if r in ptrio_leg_map else np.nan
                for r, c in zip(rids_t, combs_t, strict=True)
            ],
            dtype=float,
        )
        ok_pt = np.isfinite(p_v2) & (p_v2 > 0.0)
        tdf = tdf.loc[ok_pt].reset_index(drop=True)
        p_v2 = p_v2[ok_pt]
        p_v1 = p_v1[ok_pt]
        p_leg_t = p_leg_t[ok_pt]
        rids_t = tdf["race_id"].astype(str).to_numpy()
        combs_t = tdf["combination"].astype(str).to_numpy()

        q_pool_t3 = ee.anchor_q_single_winner(tdf["odds_d"].to_numpy(float), rids_t)
        q_pool_t10 = ee.anchor_q_single_winner(tdf["odds_t10"].to_numpy(float), rids_t)
        q_final_t = ee.anchor_q_single_winner(tdf["final_odds"].to_numpy(float), rids_t)

        q_arr_t = np.array([str(race_meta_map[r]["quarter"]) for r in rids_t], dtype=object)
        rd_arr_t = np.array([str(race_meta_map[r]["race_date"]) for r in rids_t], dtype=object)
        ven_arr_t = np.array([str(race_meta_map[r]["venue"]) for r in rids_t], dtype=object)
        rno_arr_t = np.array([int(race_meta_map[r]["race_no"]) for r in rids_t], dtype=int)
        tier_arr_t = np.array([str(race_meta_map[r]["class_tier"]) for r in rids_t], dtype=object)
        pr_arr_t = np.array(
            [float(race_meta_map[r]["payout_rates"].get("TRIO", 0.75)) for r in rids_t], dtype=float
        )
        div_t = np.array(
            [t_div_map.get((r, c), 0.0) for r, c in zip(rids_t, combs_t, strict=True)], dtype=float
        )
        ref_t = np.array(
            [(r, c) in t_ref_set for r, c in zip(rids_t, combs_t, strict=True)], dtype=bool
        )
        hit_t = (div_t > 0.0) & (~ref_t)

        tdf["quarter"] = q_arr_t
        tdf["race_date"] = rd_arr_t
        tdf["venue"] = ven_arr_t
        tdf["race_no"] = rno_arr_t
        tdf["class_tier"] = tier_arr_t
        tdf["pool"] = "TRIO"
        tdf["ticket_key"] = combs_t
        tdf["q_pool"] = q_pool_t3
        tdf["p_order"] = p_v2
        tdf["hit"] = hit_t
        tdf["dividend_yen"] = div_t
        tdf["dividend"] = div_t
        tdf["pool_total_yen"] = [t_pool_map.get(r, np.nan) for r in rids_t]
        tdf["pool_yen"] = tdf["pool_total_yen"]
        tdf["starter"] = ~ref_t
        tdf["refunded"] = ref_t
        tdf["is_jump"] = False
        tdf["floor_bound"] = np.isin(rids_t, list(trio_floor_races))
        tdf["payout_rate_race"] = pr_arr_t
        tdf["payout_rate_boost"] = pr_arr_t - 0.75

        ln_qd_t = np.log(np.clip(q_pool_t3, 1e-9, 1.0))
        ln_qf_t = np.where(
            np.isfinite(q_final_t) & (q_final_t > 0.0),
            np.log(np.clip(q_final_t, 1e-9, 1.0)),
            np.nan,
        )
        mom_t = np.where(
            np.isfinite(q_pool_t10) & (q_pool_t10 > 0.0),
            ln_qd_t - np.log(np.clip(q_pool_t10, 1e-9, 1.0)),
            0.0,
        )
        tdf["ln_q_d"] = ln_qd_t
        tdf["ln_q_final"] = ln_qf_t
        tdf["delta_ln_q_t10_t3"] = mom_t
        tdf["xp_gap_d"] = np.log(np.clip(p_v2, 1e-9, 1.0)) - ln_qd_t
        tdf["field_size"] = [trio_fsize_race.get(r, 14.0) for r in rids_t]

        q_nowcast_t = q_pool_t3.copy()
        pred_drift_t = np.zeros(len(tdf), dtype=float)
        p_blend_trio_v2 = np.full(len(tdf), np.nan, dtype=float)
        p_blend_trio_v1 = np.full(len(tdf), np.nan, dtype=float)
        p_blend_trio_1307 = np.full(len(tdf), np.nan, dtype=float)
        v_hat_t = np.full(len(tdf), 30_000_000.0, dtype=float)

        for q_k in scored_quarters:
            cur_m = q_arr_t == str(q_k)
            if not cur_m.any():
                continue
            dl_t = wtv4.predict_exotic_drift_oof(
                tdf, target_quarter=str(q_k), pool="TRIO", embargo_days=7
            )
            pred_drift_t[cur_m] = dl_t[cur_m]
            q_nowcast_t[cur_m] = wtv4.apply_nowcast_share_shift(
                q_pool_t3[cur_m], dl_t[cur_m], rids_t[cur_m], target_sum=1.0
            )

        t_blend_src = tdf[["quarter", "race_date", "race_id", "pool", "odds_d", "hit"]].copy()
        t_blend_src["q_pool"] = q_nowcast_t
        t_blend_src["p_order"] = p_v2

        v1_src = tdf[["quarter", "race_date", "race_id", "q_pool", "hit"]].copy()
        v1_src["p_order"] = p_v1
        leg_t_src = tdf[["quarter", "race_date", "race_id", "q_pool", "hit"]].copy()
        leg_t_src["p_order"] = p_leg_t

        for q_k in scored_quarters:
            cur_m = q_arr_t == str(q_k)
            if not cur_m.any():
                continue
            alphas_t = wtv4.fit_band_blend_alphas_oof(
                t_blend_src,
                target_quarter=str(q_k),
                pool="TRIO",
                target_sum=1.0,
                embargo_days=7,
            )
            p_blend_trio_v2[cur_m] = wtv4.blend_band_probabilities(
                q_nowcast_t[cur_m],
                p_v2[cur_m],
                rids_t[cur_m],
                tdf.loc[cur_m, "odds_d"].to_numpy(float),
                alphas_by_band=alphas_t,
                pool="TRIO",
                target_sum=1.0,
            )
            a_v1 = ds3r._fit_embargoed_blend_alpha(v1_src, str(q_k), embargo_days=7)
            p_blend_trio_v1[cur_m] = ee.blend_single_winner_probs(
                q_pool_t3[cur_m], p_v1[cur_m], rids_t[cur_m], alpha=a_v1
            )
            if np.isfinite(p_leg_t[cur_m]).any():
                a_lt = ds3r._fit_embargoed_blend_alpha(
                    leg_t_src[np.isfinite(p_leg_t)], str(q_k), embargo_days=7
                )
                p_blend_trio_1307[cur_m] = ee.blend_single_winner_probs(
                    q_pool_t3[cur_m], p_leg_t[cur_m], rids_t[cur_m], alpha=a_lt
                )

            cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
            pri_v = tdf[(q_arr_t < str(q_k)) & (rd_arr_t <= cut_iso)]
            if not pri_v.empty:
                v_tbl = ee.fit_pool_depth_oof(
                    pri_v.assign(quarter="2020Q1"), "2099Q1", quantile=0.25
                )
            else:
                v_tbl = {"__global__": 30_000_000.0}
            for idx_c in np.flatnonzero(cur_m):
                v_hat_t[idx_c] = float(
                    v_tbl.get(str(tier_arr_t[idx_c]), v_tbl.get("__global__", 30_000_000.0))
                )

        # Gate 1 Log-Loss for TRIO_v2 vs q_pool, #1307 (#1345), and v3's TRIO_v1!
        sc_ht = (
            np.isin(q_arr_t, list(scored_quarters))
            & hit_t
            & (~tdf["floor_bound"].to_numpy(bool))
            & np.isfinite(p_blend_trio_v2)
            & (p_blend_trio_v2 > 0.0)
        )
        if sc_ht.any():
            sub_t = tdf.loc[sc_ht].copy()
            sub_t["p_v2"] = p_blend_trio_v2[sc_ht]
            sub_t["p_v1"] = p_blend_trio_v1[sc_ht]
            sub_t["p_1307"] = p_blend_trio_1307[sc_ht]
            sub_t = sub_t.drop_duplicates("race_id", keep="first")
            m_cl_t = pd.Series(
                (sub_t["race_date"].astype(str) + ":" + sub_t["venue"].astype(str)).to_numpy(),
                index=sub_t["race_id"].astype(str).to_numpy(),
            )
            ll_v2 = pd.Series(
                -np.log(np.clip(sub_t["p_v2"].to_numpy(float), 1e-12, 1.0)),
                index=sub_t["race_id"].astype(str).to_numpy(),
            )
            ll_v1 = pd.Series(
                -np.log(np.clip(sub_t["p_v1"].to_numpy(float), 1e-12, 1.0)),
                index=sub_t["race_id"].astype(str).to_numpy(),
            )
            ll_qp_t = pd.Series(
                -np.log(np.clip(sub_t["q_pool"].to_numpy(float), 1e-12, 1.0)),
                index=sub_t["race_id"].astype(str).to_numpy(),
            )
            iv_t_qp = paired_bootstrap(
                ll_qp_t - ll_v2, m_cl_t, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED + 21
            )
            iv_t_v1 = paired_bootstrap(
                ll_v1 - ll_v2, m_cl_t, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED + 22
            )
            row_tl: dict[str, Any] = {
                "pool": "TRIO",
                "metric": "winner_nll_nats",
                "n_races": int(len(sub_t)),
                "ll_v4_upgraded": float(ll_v2.mean()),
                "ll_q_pool": float(ll_qp_t.mean()),
                "ll_1307_legacy": np.nan,
                "ll_v3_0a_base": float(ll_v1.mean()),
                "gain_vs_q_pool_nats": float(iv_t_qp.mean),
                "gain_vs_q_pool_ci_lo": float(iv_t_qp.lo),
                "gain_vs_1307_nats": np.nan,
                "gain_vs_1307_ci_lo": np.nan,
                "gain_vs_v3_nats": float(iv_t_v1.mean),
                "gate1_pass": bool(iv_t_qp.lo > 0.0),
            }
            ok_lt = np.isfinite(sub_t["p_1307"].to_numpy(float)) & (
                sub_t["p_1307"].to_numpy(float) > 0.0
            )
            if int(ok_lt.sum()) >= 50:
                sh_lt = sub_t.loc[ok_lt]
                ll_1307_t = pd.Series(
                    -np.log(np.clip(sh_lt["p_1307"].to_numpy(float), 1e-12, 1.0)),
                    index=sh_lt["race_id"].astype(str).to_numpy(),
                )
                ll_v2_lt = ll_v2.reindex(ll_1307_t.index)
                iv_t_leg = paired_bootstrap(
                    ll_1307_t - ll_v2_lt,
                    m_cl_t.reindex(ll_1307_t.index),
                    n_boot=n_boot,
                    level=level,
                    seed=BOOTSTRAP_SEED + 23,
                )
                row_tl["ll_1307_legacy"] = float(ll_1307_t.mean())
                row_tl["gain_vs_1307_nats"] = float(iv_t_leg.mean)
                row_tl["gain_vs_1307_ci_lo"] = float(iv_t_leg.lo)
                row_tl["gate1_pass"] = bool(iv_t_qp.lo > 0.0 and iv_t_leg.lo > 0.0)
            logloss_rows.append(row_tl)

        odds_close_t = tdf["odds_d"].to_numpy(float)
        bands_idx_t = ee._odds_band(odds_close_t, ee.TRIO_ODDS_EDGES)
        n_bt = len(ee.TRIO_ODDS_EDGES) + 1
        kappa_pt = np.ones(len(tdf), dtype=float)
        sigma_dt = np.full(len(tdf), 0.25, dtype=float)
        resid_drift_sq_t = np.where(
            np.isfinite(ln_qf_t), np.square((ln_qf_t - ln_qd_t) - pred_drift_t), np.nan
        )
        paid_hit_t = hit_t & (div_t > 0.0) & (odds_close_t > 0.0)
        pay_ratio_t = np.where(paid_hit_t, (div_t / 100.0) / np.maximum(odds_close_t, 1.1), np.nan)
        w0_t = 30.0

        for q_k in scored_quarters:
            cur_m = q_arr_t == str(q_k)
            if not cur_m.any():
                continue
            cut_iso = ds3.embargo_cutoff_date(str(q_k), embargo_days=7).isoformat()
            pri_m = (q_arr_t < str(q_k)) & (rd_arr_t <= cut_iso)
            ph = pri_m & paid_hit_t
            g_kap = float(np.clip(np.mean(pay_ratio_t[ph]), 0.75, 1.25)) if ph.any() else 1.0
            cnt_h = np.bincount(bands_idx_t[ph], minlength=n_bt).astype(float)
            sum_h = np.bincount(
                bands_idx_t[ph], weights=np.clip(pay_ratio_t[ph], 0.25, 3.0), minlength=n_bt
            )
            kb = np.clip((sum_h + w0_t * g_kap) / (cnt_h + w0_t), 0.70, 1.30)
            kappa_pt[cur_m] = kb[bands_idx_t[cur_m]]

            pd_ok = pri_m & np.isfinite(resid_drift_sq_t)
            g_var = (
                float(np.clip(np.mean(resid_drift_sq_t[pd_ok]), 0.01, 1.0))
                if pd_ok.any()
                else 0.0625
            )
            cnt_d = np.bincount(bands_idx_t[pd_ok], minlength=n_bt).astype(float)
            sum_d = np.bincount(
                bands_idx_t[pd_ok],
                weights=np.clip(resid_drift_sq_t[pd_ok], 0.0, 2.25),
                minlength=n_bt,
            )
            sb = np.sqrt(np.clip((sum_d + w0_t * g_var) / (cnt_d + w0_t), 0.005, 1.0))
            sigma_dt[cur_m] = sb[bands_idx_t[cur_m]]

        hids_t: list[str] = []
        agree_t = np.zeros(len(tdf), dtype=float)
        for idx_r, (r_s, c_s) in enumerate(zip(rids_t, combs_t, strict=True)):
            hmap = hno_to_hid_race.get(r_s, {})
            nos_c = [int(x) for x in c_s.split(",")]
            hids_t.append("|".join(hmap.get(n_i, f"h{n_i}") for n_i in nos_c))
            agree_t[idx_r] = float(np.mean([agree_map.get((r_s, n_i), 0.0) for n_i in nos_c]))

        tdf["horse_ids"] = hids_t
        tdf["agree_score"] = agree_t
        tdf["flow_align"] = -pred_drift_t
        tdf["v_hat_pool"] = v_hat_t
        tdf["kappa_pair_oof"] = kappa_pt
        tdf["sigma_drift"] = sigma_dt
        odds_eff_t = np.maximum(1.1, odds_close_t * kappa_pt)
        tdf["odds_eff_d"] = odds_eff_t
        p_t_safe = np.where(np.isfinite(p_blend_trio_v2), p_blend_trio_v2, 0.0)
        tdf["p_hit_est"] = p_t_safe
        tdf["ev_raw"] = p_t_safe * odds_eff_t
        tdf["sd_ticket"] = np.sqrt(np.maximum(p_t_safe * (1.0 - p_t_safe), 1e-12)) * odds_eff_t

        for meta_col in (
            "sub_regime",
            "fine_class",
            "weight_type",
            "is_filly_only",
            "rno_band",
            "venue_tier",
            "field_band",
            "post_utc",
        ):
            tdf[meta_col] = [race_meta_map[r][meta_col] for r in rids_t]
        tdf["intraday_draw_ae"] = 0.0
        tdf["intraday_front_ae"] = 0.0
        tdf["k_places"] = 3

        keep_t = np.isfinite(tdf["ev_raw"].to_numpy(float)) & (
            tdf["ev_raw"].to_numpy(float) >= 0.65
        )
        tdf_sub = tdf.loc[keep_t].reset_index(drop=True)
        tdf_sub = ecd.attach_ticket_dml_confidence(tdf_sub, dml_runners_t3)
        log(f"[v4-trio] fitting < q 7d-embargo 2D meta-calibrator on {len(tdf_sub):,} TRIO rows...")
        tdf_cal = wtv4.fit_v4_pool_meta_calibrator_oof(
            tdf_sub, pool="TRIO", quarters=scored_quarters, embargo_days=7
        )
        tdf_scored = tdf_cal[tdf_cal["quarter"].astype(str).isin(set(scored_quarters))].reset_index(
            drop=True
        )
        calibrated_parts.append(tdf_scored)

    upgraded_df = (
        pd.concat(calibrated_parts, ignore_index=True) if calibrated_parts else pd.DataFrame()
    )
    return upgraded_df, pd.DataFrame(logloss_rows), pd.DataFrame(tuning_rows)


def _meeting_roi_ci(
    g: pd.DataFrame,
    *,
    n_boot: int,
    level: float,
    seed: int,
) -> tuple[float, float]:
    if len(g) < 25:
        return np.nan, np.nan
    m_keys = g["race_date"].astype(str).str.slice(0, 10) + ":" + g["venue"].astype(str)
    m_grp = (
        pd.DataFrame(
            {
                "m": m_keys.to_numpy(),
                "s": pd.to_numeric(g["stake_yen"], errors="coerce").to_numpy(float),
                "g": pd.to_numeric(g["gross_return_yen"], errors="coerce").to_numpy(float),
            }
        )
        .groupby("m", sort=False)
        .sum()
    )
    k_m = len(m_grp)
    if k_m < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(int(seed))
    s_vec = m_grp["s"].to_numpy(float)
    g_vec = m_grp["g"].to_numpy(float)
    idx_b = rng.integers(0, k_m, size=(min(int(n_boot), 2000), k_m))
    sb = s_vec[idx_b].sum(axis=1)
    gb = g_vec[idx_b].sum(axis=1)
    rois = np.where(sb > 0.0, 100.0 * gb / np.maximum(sb, 1.0), 100.0)
    alpha = (1.0 - float(level)) / 2.0
    return float(np.quantile(rois, alpha)), float(np.quantile(rois, 1.0 - alpha))


def _build_pool_band_roi_table(
    upgraded_df: pd.DataFrame,
    selected_by_variant: Mapping[str, pd.DataFrame],
    *,
    n_boot: int,
    level: float,
) -> pd.DataFrame:
    """Build detailed odds-band ROI tables for upgraded `WIDE` (`QUINELLA_PLACE`) and `TRIO_v2`
    under both flat `¥100` (`ev_meta_post > 1.0, conf_dml > 0`) and dynamic concave-Kelly."""
    rows: list[dict[str, Any]] = []
    if upgraded_df.empty:
        return pd.DataFrame()

    for pool_name, solo_var in (
        (wtv4.WIDE_POOL, "only_wide:keb:tau200k"),
        (wtv4.TRIO_POOL, "only_trio_v2:keb:tau200k"),
    ):
        sub_p = upgraded_df[upgraded_df["pool"].astype(str) == pool_name].copy()
        if sub_p.empty:
            continue
        ev_m = pd.to_numeric(sub_p["ev_meta_post"], errors="coerce").to_numpy(float)
        dml_m = pd.to_numeric(sub_p["conf_dml"], errors="coerce").fillna(0.0).to_numpy(float)
        nf = ~sub_p["floor_bound"].fillna(False).to_numpy(bool)
        nj = ~sub_p["is_jump"].fillna(False).to_numpy(bool)
        pos_flat = sub_p[np.isfinite(ev_m) & (ev_m > 1.0) & (dml_m > 0.0) & nf & nj].copy()
        if not pos_flat.empty:
            pos_flat["stake_yen"] = 100.0
            pos_flat["gross_return_yen"] = wtv4.settle_dynamic_tickets_v4(pos_flat, stake_yen=100.0)
            pos_flat["band"] = wtv4._classify_v4_odds_bands_vec(
                pool_name, pos_flat["odds_eff_d"].to_numpy(float)
            )
            for b_name in ("ALL", *wtv4.pool_v4_odds_bands(pool_name)):
                g = pos_flat if b_name == "ALL" else pos_flat[pos_flat["band"] == b_name]
                if g.empty:
                    continue
                st_tot = float(g["stake_yen"].sum())
                gr_tot = float(g["gross_return_yen"].sum())
                ci_lo, ci_hi = _meeting_roi_ci(
                    g, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED + 77
                )
                rows.append(
                    {
                        "pool": pool_name,
                        "mode": "flat100_ev_gt_1_dml",
                        "odds_band": b_name,
                        "n_bets": int(len(g)),
                        "hit_rate_pct": round(100.0 * float(g["hit"].mean()), 2),
                        "staked_yen": st_tot,
                        "net_yen": gr_tot - st_tot,
                        "roi_pct": round(100.0 * gr_tot / st_tot, 2) if st_tot > 0 else np.nan,
                        "ci_lo": round(ci_lo, 2) if np.isfinite(ci_lo) else np.nan,
                        "ci_hi": round(ci_hi, 2) if np.isfinite(ci_hi) else np.nan,
                    }
                )

        sel_p = selected_by_variant.get(solo_var, pd.DataFrame())
        if sel_p is not None and not sel_p.empty:
            sp_c = sel_p.copy()
            sp_c["band"] = wtv4._classify_v4_odds_bands_vec(
                pool_name, sp_c["odds_eff_d"].to_numpy(float)
            )
            for b_name in ("ALL", *wtv4.pool_v4_odds_bands(pool_name)):
                g = sp_c if b_name == "ALL" else sp_c[sp_c["band"] == b_name]
                if g.empty:
                    continue
                st_tot = float(g["stake_yen"].sum())
                gr_tot = float(g["gross_return_yen"].sum())
                ci_lo, ci_hi = _meeting_roi_ci(
                    g, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED + 88
                )
                rows.append(
                    {
                        "pool": pool_name,
                        "mode": "kelly_keb_tau200k",
                        "odds_band": b_name,
                        "n_bets": int(len(g)),
                        "hit_rate_pct": round(100.0 * float(g["hit"].mean()), 2),
                        "staked_yen": st_tot,
                        "net_yen": gr_tot - st_tot,
                        "roi_pct": round(100.0 * gr_tot / st_tot, 2) if st_tot > 0 else np.nan,
                        "ci_lo": round(ci_lo, 2) if np.isfinite(ci_lo) else np.nan,
                        "ci_hi": round(ci_hi, 2) if np.isfinite(ci_hi) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def _compute_v4_contrasts(
    net_matrix: pd.DataFrame,
    *,
    n_boot: int,
    level: float,
    seed: int,
) -> pd.DataFrame:
    pairs = (
        ("add_WIDE_w1_tau200k", "5p_wide_w1:keb:tau200k", "4p:w2b2:keb:tau200k"),
        ("add_WIDE_w2_tau200k", "5p_wide_w2:keb:tau200k", "4p:w2b2:keb:tau200k"),
        ("add_TRIO_v2_t2_tau200k", "5p_trio_v2_t2:keb:tau200k", "4p:w2b2:keb:tau200k"),
        ("add_TRIO_v2_t4_tau200k", "5p_trio_v2_t4:keb:tau200k", "4p:w2b2:keb:tau200k"),
        ("add_WIDE_and_TRIO_v2_tau200k", "6p_wide_trio_v2:keb:tau200k", "4p:w2b2:keb:tau200k"),
        (
            "WIDE_on_top_of_TRIO_v2_tau200k",
            "6p_wide_trio_v2:keb:tau200k",
            "5p_trio_v2_t4:keb:tau200k",
        ),
        (
            "skip_R1_R2_dirt_maiden_tau200k",
            "4p_skip_r12_dmdn:keb:tau200k",
            "4p:w2b2:keb:tau200k",
        ),
        ("trim_domain_vs_4p_tau200k", "4p:trim_domain:keb:tau200k", "4p:w2b2:keb:tau200k"),
        ("trim_ucb100_vs_4p_tau200k", "4p:trim_ucb100:keb:tau200k", "4p:w2b2:keb:tau200k"),
        ("trim_eb98_vs_4p_tau200k", "4p:trim_eb98:keb:tau200k", "4p:w2b2:keb:tau200k"),
        (
            "trim_ucb100_vs_6p_tau200k",
            "6p_wide_trio_v2:trim_ucb100:keb:tau200k",
            "6p_wide_trio_v2:keb:tau200k",
        ),
        ("add_WIDE_w2_40k_deposit", "5p_wide_w2:keb:tau80k_cap4k", "4p:w2b2:keb:tau80k_cap4k"),
        (
            "add_TRIO_v2_t2_40k_deposit",
            "5p_trio_v2_t2:keb:tau80k_cap4k",
            "4p:w2b2:keb:tau80k_cap4k",
        ),
        (
            "add_TRIO_v2_t4_40k_deposit",
            "5p_trio_v2_t4:keb:tau80k_cap4k",
            "4p:w2b2:keb:tau80k_cap4k",
        ),
        (
            "add_WIDE_and_TRIO_v2_40k_deposit",
            "6p_wide_trio_v2:keb:tau80k_cap4k",
            "4p:w2b2:keb:tau80k_cap4k",
        ),
        (
            "trim_domain_vs_4p_40k_deposit",
            "4p:trim_domain:keb:tau80k_cap4k",
            "4p:w2b2:keb:tau80k_cap4k",
        ),
        (
            "trim_ucb100_vs_4p_40k_deposit",
            "4p:trim_ucb100:keb:tau80k_cap4k",
            "4p:w2b2:keb:tau80k_cap4k",
        ),
        (
            "trim_eb98_vs_4p_40k_deposit",
            "4p:trim_eb98:keb:tau80k_cap4k",
            "4p:w2b2:keb:tau80k_cap4k",
        ),
        (
            "trim_ucb100_vs_6p_40k_deposit",
            "6p_wide_trio_v2:trim_ucb100:keb:tau80k_cap4k",
            "6p_wide_trio_v2:keb:tau80k_cap4k",
        ),
    )
    clusters = pd.Series(net_matrix.index.to_numpy(), index=net_matrix.index)
    rows: list[dict[str, Any]] = []
    for idx_c, (label, lhs, rhs) in enumerate(pairs):
        if lhs not in net_matrix.columns or rhs not in net_matrix.columns:
            continue
        diff = net_matrix[lhs] - net_matrix[rhs]
        iv = paired_bootstrap(diff, clusters, n_boot=n_boot, level=level, seed=seed + 100 + idx_c)
        n_m = len(net_matrix)
        rows.append(
            {
                "contrast": label,
                "lhs": lhs,
                "rhs": rhs,
                "delta_total_net_yen": float(diff.sum()),
                "delta_per_meeting_yen": float(iv.mean),
                "ci_lo_per_meeting_yen": float(iv.lo),
                "ci_hi_per_meeting_yen": float(iv.hi),
                "ci_lo_total_yen": float(iv.lo) * n_m,
                "ci_hi_total_yen": float(iv.hi) * n_m,
                "ci_excludes_zero": bool(iv.lo > 0.0 or iv.hi < 0.0),
            }
        )
    return pd.DataFrame(rows)


_V4_FORK_CTX: dict[str, Any] = {}


def _solve_v4_variant_worker(v_idx: int) -> tuple[str, pd.DataFrame]:
    v: wtv4.V4VariantSpec = _V4_FORK_CTX["variants"][v_idx]
    scored_quarters: list[str] = _V4_FORK_CTX["scored_quarters"]
    cands_by_race: dict[str, pd.DataFrame] = _V4_FORK_CTX["cands_by_race"]
    cards_t3: dict[str, ds3.DualStageOrderingCard] = _V4_FORK_CTX["cards_t3"]
    kappa_sched: dict[tuple[tuple[str, ...], str], dict[str, float]] = _V4_FORK_CTX["kappa_sched"]
    race_quarter: dict[str, str] = _V4_FORK_CTX["race_quarter"]
    early_dirt_mdn_races: set[str] = _V4_FORK_CTX["early_dirt_mdn_races"]
    trim_rules: dict[tuple[str, str, str], dict[str, Any]] = _V4_FORK_CTX.get("trim_rules", {})

    caps = {
        "WIN": v.max_win_dutch if "WIN" in v.pools else 0,
        "BRACKET_QUINELLA": v.max_waku_dutch if "BRACKET_QUINELLA" in v.pools else 0,
        "PLACE": v.max_place_dutch if "PLACE" in v.pools else 0,
        "QUINELLA": v.max_quinella_dutch if "QUINELLA" in v.pools else 0,
        wtv4.WIDE_POOL: v.max_wide_wheel if wtv4.WIDE_POOL in v.pools else 0,
        wtv4.TRIO_POOL: v.max_trio_wheel if wtv4.TRIO_POOL in v.pools else 0,
    }
    pool_fam = "6p" if len(v.pools) > 4 else "4p"
    selected_parts: list[pd.DataFrame] = []
    for rid, rdf in cands_by_race.items():
        is_r12_dm = rid in early_dirt_mdn_races
        if v.skip_early_dirt_maiden and is_r12_dm:
            continue
        q_r = race_quarter.get(rid, scored_quarters[-1])
        rdf_use = rdf
        if v.trim_mode != "none":
            t_rule = trim_rules.get((pool_fam, v.trim_mode, q_r))
            rdf_use = wtv4.filter_race_candidates_by_trim_rule(
                rdf, t_rule, is_r12_dirt_maiden=is_r12_dm
            )
            if rdf_use.empty:
                continue
        kap = kappa_sched.get((v.pools, q_r), {})
        st = wtv4.solve_race_stakes_v4(
            rdf_use,
            ord_card=cards_t3.get(rid),
            risk_scale_yen=v.risk_scale_yen,
            max_stake_yen=v.max_stake_yen,
            kappa_by_pool=kap,
            pool_caps=caps,
            max_tickets=v.max_tickets,
        )
        if np.any(st > 0):
            sel = rdf_use.loc[st > 0].copy()
            sel["stake_yen"] = st[st > 0].astype(float)
            selected_parts.append(sel)

    if not selected_parts:
        return v.name, pd.DataFrame()
    out_df = pd.concat(selected_parts, ignore_index=True)
    out_df["gross_return_yen"] = wtv4.settle_dynamic_tickets_v4(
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
) -> V4RunOutcome:
    """Execute the full pre-registered `japan-wide-trio-v4` walk-forward study."""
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
    _require_frozen_v4_spec(reg, spec_dict)
    stem = f"{fam_id}-{spec_hash[:16]}"
    builds = _frame_builds(spec_dict, registry=reg)

    scored_quarters = [str(q) for q in spec_dict["quarters"]]
    all_qs = [str(q) for q in wrr.scored_quarters()]
    min_sq = min(scored_quarters)
    idx_sq = all_qs.index(min_sq) if min_sq in all_qs else 0
    burn_q = all_qs[max(0, idx_sq - 1)]
    all_q_with_burn = sorted({burn_q, *scored_quarters})
    years = sorted({int(q[:4]) for q in all_q_with_burn})
    base_models = paths.data_dir() / "features" / "japan" / "models"
    up = spec_dict.get("upstream_ref") or {}

    say(
        f"[v4] loading runs, card & WIDE/TRIO y_price across {years[0]}..{years[-1]} (0 holdout)..."
    )
    run_parts: list[pd.DataFrame] = []
    race_meta_map: dict[str, dict[str, Any]] = {}
    w_pool_map: dict[str, float] = {}
    w_div_map: dict[tuple[str, str], float] = {}
    w_ref_set: set[tuple[str, str]] = set()
    w_settled: set[str] = set()
    t_pool_map: dict[str, float] = {}
    t_div_map: dict[tuple[str, str], float] = {}
    t_ref_set: set[tuple[str, str]] = set()
    t_settled: set[str] = set()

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
                for p in wtv4.SEVEN_POOLS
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
                "y_pool_yen_quinella_place",
                "y_div_quinella_place_combinations",
                "y_div_quinella_place_yen",
                "y_div_quinella_place_refund",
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
        w_pm, w_dm, w_rs, w_sr = _parse_wide_yprice(yp_race)
        w_pool_map.update(w_pm)
        w_div_map.update(w_dm)
        w_ref_set.update(w_rs)
        w_settled.update(w_sr)

        t_pm, t_dm, t_rs, t_sr = eer._parse_exotic_yprice(yp_race, "TRIO")
        t_pool_map.update(t_pm)
        t_div_map.update(t_dm)
        t_ref_set.update(t_rs)
        t_settled.update(t_sr)

    runs_all = pd.concat(run_parts, ignore_index=True)

    from horsetrack.countries.japan.studies import dynamic_staking_v2_run as ds2r

    say("[v4] loading 0a ordering cards, #1342 Place OOF, and #1370 4-pool candidates...")
    cards_t3, runners_0a_t3 = ds3r._load_0a_ordering_cards(
        base_models,
        "T-3",
        all_q_with_burn,
        runs_all,
        dual_stage_family=str(up.get("dual_stage_family", "japan-dual-stage-order-v1")),
        registry=reg,
    )
    p_place_map = _load_place_model_oof(
        base_models,
        all_q_with_burn,
        place_family=str(up.get("place_family", "japan-place-model-v3")),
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
    t3_4p = cands_4p["T-3"].copy()
    rids_4p = t3_4p["race_id"].astype(str).tolist()
    t3_4p["venue"] = [
        race_meta_map.get(r, {}).get("venue") or (r.split(":")[2] if r.count(":") >= 2 else "TOK")
        for r in rids_4p
    ]
    t3_4p["race_no"] = [
        int(
            race_meta_map.get(r, {}).get("race_no")
            or (int(r.split(":")[-1]) if r.split(":")[-1].isdigit() else 6)
        )
        for r in rids_4p
    ]
    t3_4p["post_utc"] = [race_meta_map.get(r, {}).get("post_utc") for r in rids_4p]
    if "dividend_yen" not in t3_4p.columns and "dividend" in t3_4p.columns:
        t3_4p["dividend_yen"] = t3_4p["dividend"]
    if "pool_total_yen" not in t3_4p.columns and "pool_yen" in t3_4p.columns:
        t3_4p["pool_total_yen"] = t3_4p["pool_yen"]

    # Upgrade PLACE in 4p with causal E[D|hit] fine bands (matching v3)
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
    t3_win_dml = t3_4p[t3_4p["pool"] == "WIN"][["race_id", "ticket_key", "conf_dml"]].rename(
        columns={"ticket_key": "horse_id"}
    )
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
        legacy_t3 = leg_raw.merge(
            runs_all[["race_id", "horse_id", "horse_no"]].drop_duplicates(["race_id", "horse_id"]),
            on=["race_id", "horse_id"],
            how="inner",
        )
    except Exception as exc:
        say(f"[v4] note: legacy #1307 T-3 ordering unavailable ({exc}); using q_pool baseline")

    upgraded_wt, gate1_logloss, stage3_tuning = _build_wide_and_trio_v2_candidates(
        quarters_with_burnin=all_q_with_burn,
        scored_quarters=scored_quarters,
        cards_t3=cards_t3,
        runners_0a=runners_0a_t3,
        p_place_map=p_place_map,
        legacy_runners_t3=legacy_t3,
        dml_runners_t3=dml_runners_t3,
        race_meta_map=race_meta_map,
        wide_settlement=(w_pool_map, w_div_map, w_ref_set, w_settled),
        trio_settlement=(t_pool_map, t_div_map, t_ref_set, t_settled),
        n_boot=int(spec_dict["bootstrap"]["n_boot"]),
        level=float(spec_dict["bootstrap"]["level"]),
        log=say,
    )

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

    t3_6p_all = pd.concat(
        [
            _align_cols(t3_4p[t3_4p["pool"] != "PLACE"]),
            _align_cols(pl_t3_fine),
            _align_cols(upgraded_wt),
        ],
        ignore_index=True,
    )
    rids_all_6p = t3_6p_all["race_id"].astype(str).tolist()
    t3_6p_all["sub_regime"] = [
        str(race_meta_map.get(r, {}).get("sub_regime", "")) for r in rids_all_6p
    ]
    t3_6p_all["rno_band"] = [str(race_meta_map.get(r, {}).get("rno_band", "")) for r in rids_all_6p]
    t3_6p_all["v4_odds_band"] = [
        wtv4.classify_v4_odds_band(str(p), float(o) if np.isfinite(o) else 4.0, place_fine=True)
        for p, o in zip(
            t3_6p_all["pool"].astype(str),
            pd.to_numeric(t3_6p_all["odds_eff_d"], errors="coerce").to_numpy(float),
            strict=True,
        )
    ]

    say("[v4] computing < q 7d-embargo DerSimonian-Laird EB per-pool kappa schedules...")
    variants = wtv4.build_v4_variants()
    distinct_pool_sets = sorted({v.pools for v in variants}, key=lambda t: (len(t), t))
    kappa_sched: dict[tuple[tuple[str, ...], str], dict[str, float]] = {}
    kappa_rows: list[dict[str, Any]] = []
    for q_k in scored_quarters:
        for p_tup in distinct_pool_sets:
            k_map = ds3.fit_expanding_eb_pool_kappa(
                t3_6p_all[t3_6p_all["pool"].isin(p_tup)],
                target_quarter=q_k,
                pools=p_tup,
                embargo_days=7,
            )
            kappa_sched[(p_tup, q_k)] = k_map
            if p_tup == wtv4.SIX_POOLS_WIDE_TRIO:
                kappa_rows.append({"quarter": q_k, **k_map})

    ev_all = pd.to_numeric(t3_6p_all["ev_meta_post"], errors="coerce").to_numpy(float)
    dml_all = pd.to_numeric(t3_6p_all["conf_dml"], errors="coerce").fillna(0.0).to_numpy(float)
    nj_all = ~t3_6p_all["is_jump"].fillna(False).to_numpy(bool)
    nf_all = ~t3_6p_all["floor_bound"].fillna(False).to_numpy(bool)
    pos_cands = t3_6p_all.loc[
        np.isfinite(ev_all) & (ev_all > 1.0) & (dml_all > 0.0) & nj_all & nf_all
    ].reset_index(drop=True)
    cands_by_race = {
        str(r): g.reset_index(drop=True) for r, g in pos_cands.groupby("race_id", sort=False)
    }

    race_quarter = {rid: str(m["quarter"]) for rid, m in race_meta_map.items()}
    early_dirt_mdn_races = {
        rid
        for rid, m in race_meta_map.items()
        if int(m.get("race_no", 12)) <= 2
        and str(m.get("sub_regime", "")) == "maiden_high_debut:dirt"
    }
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

    _V4_FORK_CTX.clear()
    _V4_FORK_CTX.update(
        variants=variants,
        scored_quarters=scored_quarters,
        cands_by_race=cands_by_race,
        cards_t3=cards_t3,
        kappa_sched=kappa_sched,
        race_quarter=race_quarter,
        early_dirt_mdn_races=early_dirt_mdn_races,
        trim_rules={},
    )

    n_workers = workers or (
        min(len(variants), os.cpu_count() or 4) if sys.platform == "linux" else 1
    )
    # Stage A: solve untrimmed variants first so causal `< q` (7d-embargo) fat-trim rules use
    # exact prior-quarter realized portfolio tickets (zero target-quarter leakage)
    untrimmed_indices = [i for i, v in enumerate(variants) if v.trim_mode == "none"]
    trimmed_indices = [i for i, v in enumerate(variants) if v.trim_mode != "none"]
    say(
        f"[v4] Stage A: solving {len(untrimmed_indices)} untrimmed variants across "
        f"{len(all_meetings):,} meetings (workers={min(n_workers, len(untrimmed_indices))})..."
    )
    selected_by_variant: dict[str, pd.DataFrame] = {}
    if n_workers > 1 and sys.platform == "linux":
        ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(n_workers, len(untrimmed_indices)), mp_context=ctx
        ) as ex:
            for v_name, sel_df in ex.map(_solve_v4_variant_worker, untrimmed_indices):
                selected_by_variant[v_name] = sel_df
    else:
        for idx_v in untrimmed_indices:
            v_name, sel_df = _solve_v4_variant_worker(idx_v)
            selected_by_variant[v_name] = sel_df

    ref_4p_hist = selected_by_variant.get("4p:w2b2:keb:tau200k", pd.DataFrame())
    ref_6p_hist = selected_by_variant.get("6p_wide_trio_v2:keb:tau200k", pd.DataFrame())
    trim_rules: dict[tuple[str, str, str], dict[str, Any]] = {}
    for q_k in scored_quarters:
        for t_mode in ("domain_structural", "causal_eb_ucb100", "causal_eb_mean98"):
            trim_rules[("4p", t_mode, q_k)] = wtv4.fit_embargoed_trim_rule_oof(
                ref_4p_hist, target_quarter=q_k, trim_mode=t_mode, embargo_days=7
            )
            trim_rules[("6p", t_mode, q_k)] = wtv4.fit_embargoed_trim_rule_oof(
                ref_6p_hist, target_quarter=q_k, trim_mode=t_mode, embargo_days=7
            )

    if trimmed_indices:
        _V4_FORK_CTX["trim_rules"] = trim_rules
        say(
            f"[v4] Stage B: solving {len(trimmed_indices)} causal fat-trimmed variants "
            f"(workers={min(n_workers, len(trimmed_indices))})..."
        )
        if n_workers > 1 and sys.platform == "linux":
            ctx = multiprocessing.get_context("fork")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(n_workers, len(trimmed_indices)), mp_context=ctx
            ) as ex:
                for v_name, sel_df in ex.map(_solve_v4_variant_worker, trimmed_indices):
                    selected_by_variant[v_name] = sel_df
        else:
            for idx_v in trimmed_indices:
                v_name, sel_df = _solve_v4_variant_worker(idx_v)
                selected_by_variant[v_name] = sel_df

    cell_audit_df = wtv4.build_full_cell_confidence_audit(
        ref_6p_hist if not ref_6p_hist.empty else ref_4p_hist
    )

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
                "pools": "+".join(v.pools),
                "risk_scale_yen": v.risk_scale_yen,
                "max_stake_yen": v.max_stake_yen,
                "max_wide_wheel": v.max_wide_wheel,
                "max_trio_wheel": v.max_trio_wheel,
                **summ,
            }
        )
        net_cols[v.name] = net_m
        records.append(
            RunRecord(
                hypothesis_id=wtv4.HYPOTHESIS_ID,
                family_id=fam_id,
                variant=v.name,
                ticket=wtv4.TICKET,
                git_sha=git_sha,
                data_builds=builds,
                sources=SOURCES,
                fold_scheme=f"walk-forward-quarters-{scored_quarters[0]}-{scored_quarters[-1]}",
                components={
                    "ordering": "dual_stage_order_0a_place_psi3",
                    "drift": "exotic_closing_drift_ridge_0b",
                    "meta_calibrator": "regime_meta_calibrator_v4",
                    "solver": "marginal_concave_cov_7pool_v4",
                },
                params={
                    "pools": list(v.pools),
                    "risk_scale_yen": v.risk_scale_yen,
                    "max_stake_yen": v.max_stake_yen,
                    "max_wide_wheel": v.max_wide_wheel,
                    "max_trio_wheel": v.max_trio_wheel,
                    "skip_early_dirt_maiden": v.skip_early_dirt_maiden,
                    "trim_mode": v.trim_mode,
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
    say("[v4] running Hansen SPA, Romano-Wolf StepM, contrasts & WIDE/TRIO band ROI tables...")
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
    contrasts = _compute_v4_contrasts(net_matrix, n_boot=n_boot, level=level, seed=BOOTSTRAP_SEED)
    pool_band_roi = _build_pool_band_roi_table(
        upgraded_wt, selected_by_variant, n_boot=n_boot, level=level
    )

    fund_rows: list[dict[str, Any]] = []
    for v in variants:
        sdf = selected_by_variant.get(v.name)
        if sdf is None or sdf.empty:
            continue
        dp = ds3.compute_race_day_funding_profile(sdf)
        s3 = dp[(dp["n_venues"] >= 3) | (dp["n_races"] >= 30)]
        ref = s3 if len(s3) >= 3 else dp
        fund_rows.append(
            {
                "variant": v.name,
                "n_3venue_days": int(len(s3)),
                "mean_tickets_day": round(float(ref["n_tickets"].mean()), 1),
                "p50_outlay_yen": float(ref["outlay_yen"].quantile(0.50)),
                "p90_outlay_yen": float(ref["outlay_yen"].quantile(0.90)),
                "p50_peak_funding_yen": float(ref["peak_funding_yen"].quantile(0.50)),
                "p95_peak_funding_yen": float(ref["peak_funding_yen"].quantile(0.95)),
                "p99_peak_funding_yen": float(ref["peak_funding_yen"].quantile(0.99)),
                "max_peak_funding_yen": float(ref["peak_funding_yen"].max()),
                "pct_days_gt_40k": round(
                    100.0 * float((ref["peak_funding_yen"] > 40_000.0).mean()), 2
                ),
                "mean_3v_net_yen": round(float(ref["net_yen"].mean()), 0),
                "p05_daily_net_yen": float(ref["net_yen"].quantile(0.05)),
                "min_daily_net_yen": float(ref["net_yen"].min()),
            }
        )
    funding_df = pd.DataFrame(fund_rows)
    returns_df = pd.DataFrame(ret_rows)
    returns_df["stepm_superior"] = returns_df["variant"].isin(set(stepm.superior))
    kappa_df = pd.DataFrame(kappa_rows)

    cand_40k = returns_df[returns_df["risk_scale_yen"] == 80_000.0].sort_values(
        ["stepm_superior", "daily_sharpe", "net_yen"], ascending=[False, False, False]
    )
    best_row = cand_40k.iloc[0].to_dict() if not cand_40k.empty else returns_df.iloc[0].to_dict()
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

    result = wtv4.WideTrioV4Result(
        returns=returns_df,
        contrasts=contrasts,
        funding_profile=funding_df,
        pool_band_roi=pool_band_roi,
        cell_confidence_audit=cell_audit_df,
        gate1_logloss=gate1_logloss,
        stage3_tuning=stage3_tuning,
        kappa_schedule=kappa_df,
        spa=spa,
        stepm=stepm,
        recommended=recommended,
        selected_by_variant=selected_by_variant,
        variant_count=len(variants),
    )

    under100_audit = (
        cell_audit_df[cell_audit_df["roi_pct"] < 100.0].reset_index(drop=True)
        if not cell_audit_df.empty
        else pd.DataFrame()
    )

    folder = safe_out / "wide-trio-v4"
    folder.mkdir(parents=True, exist_ok=True)
    md_lines = [
        f"# Japan Upgraded WIDE (`QUINELLA_PLACE`) & TRIO (`TRIO_v2`) Portfolio Study (`{stem}`)",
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
            f"- **Recommended `¥40,000` Saturday Policy**: `{recommended['variant']}` "
            f"(`ROI {recommended['return_per_100']:.2f}%`, "
            f"`CI [{recommended['ci_lo']:.2f}, {recommended['ci_hi']:.2f}]`, "
            f"`Sharpe {recommended['daily_sharpe']:.4f}`, "
            f"`MaxDD ¥{recommended['max_drawdown_yen']:,.0f}`)"
        ),
        f"- **Elapsed**: `{time.perf_counter() - t0:.1f}s`",
        "",
        "## 1. Gate 1 — Upgraded `WIDE` & `TRIO_v2` Out-of-Sample Log-Loss at `T-3`",
        "",
        markdown_table(gate1_logloss) if not gate1_logloss.empty else "_No boards loaded._",
        "",
        "## 2. Strictly `< q` (7d Embargo) Stage-3 `(place_eta, psi_3_scale)` Schedule",
        "",
        markdown_table(stage3_tuning) if not stage3_tuning.empty else "_Default schedule._",
        "",
        "## 3. Upgraded `WIDE` & `TRIO_v2` Standalone & Odds-Band ROI Tables",
        "",
        markdown_table(pool_band_roi) if not pool_band_roi.empty else "_No bets._",
        "",
        "## 4. Pre-Registered 22-Variant Portfolio Table (`tau=200k`, `¥40k` `tau=80k` & Fat-Trim)",
        "",
        markdown_table(returns_df),
        "",
        "## 5. Paired Meeting Net-Yen Contrasts (WIDE, TRIO_v2 & Causal Fat-Trimming)",
        "",
        markdown_table(contrasts),
        "",
        "## 6. Sub-100% ROI Cell Statistical Confidence Audit (`TRIM_HIGH_CONF` vs `NOISY`)",
        "",
        markdown_table(under100_audit) if not under100_audit.empty else "_No sub-100% cells._",
        "",
        "## 7. Chronological 3-Venue Saturday Outlay & Peak Intraday Funding `F_d` vs `¥40,000`",
        "",
        markdown_table(funding_df),
        "",
        "## 8. Strictly `< q` (7d Embargo) Expanding EB Per-Pool `kappa_lcb` Schedule",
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
        "gate1_logloss": gate1_logloss.to_dict(orient="records"),
        "stage3_tuning": stage3_tuning.to_dict(orient="records"),
        "pool_band_roi": pool_band_roi.to_dict(orient="records"),
        "cell_confidence_audit": cell_audit_df.to_dict(orient="records"),
        "returns": returns_df.to_dict(orient="records"),
        "contrasts": contrasts.to_dict(orient="records"),
        "funding_profile": funding_df.to_dict(orient="records"),
        "kappa_schedule": kappa_df.to_dict(orient="records"),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    summary_json_path = write_report(
        folder / f"{stem}-summary.json",
        json.dumps(summary_payload, indent=2) + "\n",
        sources=SOURCES,
    )
    return V4RunOutcome(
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
