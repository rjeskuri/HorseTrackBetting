"""Real Team-Nave & store pair-board runner and CLI for #1369 (`japan-pair-final-odds-v1`).

Loads multi-checkpoint (`T-10`, `T-3`, `BET`) and closing (`LAST-ODDS`) pair boards for
`BRACKET_QUINELLA` (`WAKU`) and `QUINELLA` (`UMAFUKU`) across `2021Q1–2026Q3` (skipping all locked
holdout row groups unread via Parquet footer `race_date` statistics, D14), attaches decision-time
Win Harville implied pair/bracket shares and Quinella-aggregated bracket shares for cross-pool
arbitrage features plus exact per-race JRA payout rates (`takeout.race_takeout`), scores the frozen
study family, and writes private reports and causal OOF parquets outside the repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter, is_holdout_day
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan import takeout
from horsetrack.countries.japan.board.snapshot import BoardLag, load_board_lag
from horsetrack.countries.japan.features.store import decision_offset, development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("T-3", "BET")
CHECKPOINTS = ("T-10", "T-3", "BET")
BOOTSTRAP_SEED = 1369

POOL_TO_TN_KIND: dict[str, str] = {
    pfo.BRACKET_QUINELLA: "WAKU",
    pfo.QUINELLA: "UMAFUKU",
}


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    export_root: Path


def study_spec(
    *,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # 2021Q2 burn-in + 2021Q3..2026Q3 = 21 scored quarters
    qs = tuple(wrr.scored_quarters()[1:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    embargo = load_country_scheme(COUNTRY).embargo_days
    return pfo.build_spec(
        quarters=qs,
        decisions=DECISIONS,
        pools=pfo.POOLS,
        embargo_days=embargo,
        bootstrap=boot,
    ) | {"sources": list(SOURCES)}


def _frame_builds(spec: Mapping[str, Any]) -> dict[str, str]:
    years = sorted({int(str(q)[:4]) for q in ["2021Q1", *spec["quarters"]]})
    builds: dict[str, str] = {}
    if years:
        y_span = f"{years[0]}-{years[-1]}"
        for kind in POOL_TO_TN_KIND.values():
            tn_files = [
                paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{y:04d}.parquet"
                for y in years
            ]
            builds[f"teamnave_odds/{kind}"] = (
                f"teamnave_odds/{kind}/{y_span}@{eer._files_digest(tn_files)}"
            )
        for block, folder in (
            ("runs", "long/runs"),
            ("y_price", "runners/y_price"),
            ("spine", "runners/spine"),
        ):
            h = hashlib.sha256()
            for y in years:
                rec = frame_dir() / "_build" / f"{block}-{y}.json"
                h.update(rec.read_bytes() if rec.is_file() else b"no record")
            builds[f"frame_{block}"] = f"{folder}/{y_span}@{h.hexdigest()[:16]}"
    return dict(sorted(builds.items()))


def _norm_pair_combo(raw: object, pool: str) -> str:
    parts = str(raw).replace("-", ",").split(",")
    if len(parts) != 2:
        return ""
    try:
        a, b = sorted((int(parts[0]), int(parts[1])))
    except ValueError:
        return ""
    if pool == pfo.BRACKET_QUINELLA:
        return f"{a},{b}" if (1 <= a <= b <= 8) else ""
    return f"{a},{b}" if (1 <= a < b <= 18) else ""


def _load_tn_pair_year_d14(
    pool: str,
    year: int,
    race_post: Mapping[str, pd.Timestamp],
    *,
    dev_days: set[date],
    lag: BoardLag,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """D14-safe PyArrow row-group reader for `WAKU` or `UMAFUKU` extracting `T-10`, `T-3`, `BET`,
    and closing `LAST-ODDS` in one scan while skipping every holdout day's row group unread."""
    empty_d = {d: pd.DataFrame(columns=["race_id", "ticket_key", "odds_d"]) for d in CHECKPOINTS}
    empty_f = pd.DataFrame(columns=["race_id", "ticket_key", "final_odds"])
    kind = POOL_TO_TN_KIND[pool]
    path = paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{year:04d}.parquet"
    if not path.is_file() or not race_post or not dev_days:
        return empty_d, empty_f

    valid_days = {d for d in dev_days if not is_holdout_day(COUNTRY, d)}
    if not valid_days:
        return empty_d, empty_f
    min_day, max_day = min(valid_days), max(valid_days)
    pa_days = pa.array(sorted(valid_days), type=pa.date32())
    pa_rids = pa.array(list(race_post.keys()), type=pa.string())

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
            return st.min in valid_days
        return not (st.max < min_day or st.min > max_day)

    cols = [
        "race_id",
        "race_date",
        "seq",
        "stamp_label",
        "stamp_utc",
        "combination",
        "odds",
        "scratched",
        "is_holdout_day",
    ]
    parts: list[pd.DataFrame] = []
    for rg_i in range(pf.num_row_groups):
        if not _keep_rg(rg_i):
            continue
        tbl = pf.read_row_group(rg_i, columns=cols)
        if tbl.num_rows == 0:
            continue
        m_nh = pc.invert(pc.fill_null(tbl["is_holdout_day"], True))
        m_rid = pc.is_in(tbl["race_id"], value_set=pa_rids)
        m_day = pc.is_in(tbl["race_date"], value_set=pa_days)
        m_unscr = pc.invert(pc.fill_null(tbl["scratched"], False))
        mask = pc.and_(pc.and_(m_nh, m_rid), pc.and_(m_day, m_unscr))
        if not pc.any(mask).as_py():
            continue
        parts.append(
            tbl.filter(mask).drop(["race_date", "scratched", "is_holdout_day"]).to_pandas()
        )

    if not parts:
        return empty_d, empty_f
    raw = pd.concat(parts, ignore_index=True)
    raw["race_id"] = raw["race_id"].astype(str)
    raw["odds_num"] = pd.to_numeric(raw["odds"], errors="coerce")
    raw = raw[np.isfinite(raw["odds_num"]) & (raw["odds_num"] > 0.0)].copy()
    if raw.empty:
        return empty_d, empty_f

    codes_c, uniq_c = pd.factorize(raw["combination"].to_numpy(), sort=False)
    norm_u = np.array([_norm_pair_combo(u, pool) for u in uniq_c], dtype=object)
    raw["ticket_key"] = np.where(codes_c >= 0, norm_u[np.maximum(codes_c, 0)], "")
    raw = raw[raw["ticket_key"] != ""].copy()
    if raw.empty:
        return empty_d, empty_f

    # Final closing odds (`LAST-ODDS`)
    last_rows = raw[raw["stamp_label"].astype(str) == "LAST-ODDS"]
    if not last_rows.empty:
        max_seq = (
            last_rows[["race_id", "seq"]]
            .drop_duplicates()
            .sort_values(["race_id", "seq"])
            .groupby("race_id", as_index=False)
            .tail(1)
        )
        f_sub = last_rows.merge(max_seq, on=["race_id", "seq"], how="inner").drop_duplicates(
            ["race_id", "ticket_key"], keep="last"
        )
        final_df = pd.DataFrame(
            {
                "race_id": f_sub["race_id"].to_numpy(),
                "ticket_key": f_sub["ticket_key"].astype(str).to_numpy(),
                "final_odds": f_sub["odds_num"].to_numpy(dtype=float),
            }
        )
    else:
        final_df = empty_f

    # Pre-off checkpoints (`T-10`, `T-3`, `BET`) with `#1300` banded lags
    pre = raw[raw["stamp_utc"].notna() & (raw["stamp_label"].astype(str) != "LAST-ODDS")].copy()
    if pre.empty:
        return empty_d, final_df

    post_ts = pd.to_datetime(pre["race_id"].map(race_post), utc=True)
    stamp_ts = pd.to_datetime(pre["stamp_utc"], utc=True)
    mins_to_post = (post_ts - stamp_ts).dt.total_seconds().to_numpy(dtype=float) / 60.0
    lag_s = eer._banded_lag_seconds(mins_to_post, lag)
    avail_ts = stamp_ts + pd.to_timedelta(lag_s, unit="s")
    pre["_stamp_ts"] = stamp_ts
    pre["_avail_ts"] = avail_ts
    pre["_post_ts"] = post_ts

    stamps_uniq = pre[["race_id", "_stamp_ts", "_avail_ts", "_post_ts", "seq"]].drop_duplicates()
    by_cp: dict[str, pd.DataFrame] = {}
    for cp_name in CHECKPOINTS:
        off_s = decision_offset(cp_name).total_seconds()
        dec_ts = stamps_uniq["_post_ts"] - pd.to_timedelta(off_s, unit="s")
        elig = stamps_uniq[
            (stamps_uniq["_stamp_ts"] <= dec_ts) & (stamps_uniq["_avail_ts"] <= dec_ts)
        ]
        if elig.empty:
            by_cp[cp_name] = empty_d[cp_name]
            continue
        picked = (
            elig.sort_values(["race_id", "_stamp_ts", "seq"])
            .groupby("race_id", as_index=False)
            .tail(1)[["race_id", "seq"]]
        )
        cp_rows = pre.merge(picked, on=["race_id", "seq"], how="inner").drop_duplicates(
            ["race_id", "ticket_key"], keep="last"
        )
        by_cp[cp_name] = pd.DataFrame(
            {
                "race_id": cp_rows["race_id"].to_numpy(),
                "ticket_key": cp_rows["ticket_key"].astype(str).to_numpy(),
                "odds_d": cp_rows["odds_num"].to_numpy(dtype=float),
            }
        )
    return by_cp, final_df


def _harville_win_pair_and_bracket_shares(
    runs_year: pd.DataFrame,
    mkt_df: pd.DataFrame,
    decision: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-race Win-implied Harville top-2 shares for `QUINELLA` (`horse_no` pairs)
    and `BRACKET_QUINELLA` (`bracket` pairs) at `decision`."""
    m = runs_year[["race_id", "horse_id", "horse_no", "bracket", "is_scratched"]].merge(
        mkt_df, on=["race_id", "horse_id"], how="inner"
    )
    m = m[~m["is_scratched"].fillna(False)].copy()
    if m.empty:
        return (
            pd.DataFrame(columns=["race_id", "ticket_key", "ln_q_harville_win_d"]),
            pd.DataFrame(columns=["race_id", "ticket_key", "ln_q_harville_win_d"]),
        )
    ln_sh = wrr.ln_share_at_d(m, decision)
    m["sh"] = np.where(np.isfinite(ln_sh), np.exp(ln_sh), np.nan)
    m = m[np.isfinite(m["sh"]) & (m["sh"] > 0.0)].copy()

    rids = m["race_id"].astype(str).to_numpy()
    hnos = pd.to_numeric(m["horse_no"], errors="coerce").fillna(0).to_numpy(int)
    brks = pd.to_numeric(m["bracket"], errors="coerce").fillna(0).to_numpy(int)
    shs = m["sh"].to_numpy(float)

    order = np.argsort(rids, kind="mergesort")
    r_s = rids[order]
    starts = np.r_[0, np.flatnonzero(r_s[1:] != r_s[:-1]) + 1]
    ends = np.r_[starts[1:], len(r_s)]

    q_rows: list[tuple[str, str, float]] = []
    w_rows: list[tuple[str, str, float]] = []

    for s_i, e_i in zip(starts, ends, strict=True):
        idx = order[s_i:e_i]
        if len(idx) < 2:
            continue
        p = shs[idx] / float(np.sum(shs[idx]))
        hn = hnos[idx]
        bk = brks[idx]
        rid = str(rids[idx[0]])

        denom = np.maximum(1.0 - p, 1e-6)
        p12 = (p[:, None] * p[None, :]) / denom[:, None]
        np.fill_diagonal(p12, 0.0)
        ii, ij = np.triu_indices(len(idx), k=1)
        pair_p = p12[ii, ij] + p12[ij, ii]
        p_tot = float(np.sum(pair_p))
        if p_tot <= 0.0:
            continue
        pair_p = pair_p / p_tot

        waku_acc: dict[str, float] = {}
        for k_p in range(len(ii)):
            h_a, h_b = int(hn[ii[k_p]]), int(hn[ij[k_p]])
            if 1 <= min(h_a, h_b) and max(h_a, h_b) <= 18 and h_a != h_b:
                a_s, b_s = (h_a, h_b) if h_a < h_b else (h_b, h_a)
                q_rows.append((rid, f"{a_s},{b_s}", float(np.log(max(pair_p[k_p], 1e-12)))))
            b_a, b_b = int(bk[ii[k_p]]), int(bk[ij[k_p]])
            if 1 <= min(b_a, b_b) and max(b_a, b_b) <= 8:
                ba_s, bb_s = (b_a, b_b) if b_a <= b_b else (b_b, b_a)
                wk = f"{ba_s},{bb_s}"
                waku_acc[wk] = waku_acc.get(wk, 0.0) + float(pair_p[k_p])
        w_sum = sum(waku_acc.values())
        if w_sum > 0.0:
            for wk, wv in waku_acc.items():
                w_rows.append((rid, wk, float(np.log(max(wv / w_sum, 1e-12)))))

    return (
        pd.DataFrame(q_rows, columns=["race_id", "ticket_key", "ln_q_harville_win_d"]),
        pd.DataFrame(w_rows, columns=["race_id", "ticket_key", "ln_q_harville_win_d"]),
    )


def _aggregate_quinella_to_waku_shares(
    quin_df: pd.DataFrame,
    runs_year: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate normalized `QUINELLA` pair shares `q_quin_d(h_i, h_j)` into bracket shares
    `ln_q_quin_agg_d(b_1, b_2)` at `d` for cross-pool arbitrage detection."""
    if quin_df.empty:
        return pd.DataFrame(columns=["race_id", "ticket_key", "ln_q_quin_agg_d"])
    hb = (
        runs_year[["race_id", "horse_no", "bracket"]]
        .dropna()
        .drop_duplicates(["race_id", "horse_no"])
    )
    h_map = {
        (str(r), int(h)): int(b)
        for r, h, b in zip(hb["race_id"], hb["horse_no"], hb["bracket"], strict=True)
    }
    acc: dict[tuple[str, str], float] = {}
    race_tot: dict[str, float] = {}
    q_shares = np.exp(quin_df["ln_q_d"].to_numpy(dtype=float))
    for rid, tkey, qs in zip(quin_df["race_id"], quin_df["ticket_key"], q_shares, strict=True):
        parts = str(tkey).split(",")
        if len(parts) != 2:
            continue
        b1 = h_map.get((str(rid), int(parts[0])), -1)
        b2 = h_map.get((str(rid), int(parts[1])), -1)
        if 1 <= b1 <= 8 and 1 <= b2 <= 8:
            ba, bb = (b1, b2) if b1 <= b2 else (b2, b1)
            wk = f"{ba},{bb}"
            acc[(str(rid), wk)] = acc.get((str(rid), wk), 0.0) + float(qs)
            race_tot[str(rid)] = race_tot.get(str(rid), 0.0) + float(qs)

    rows = [
        (rid, wk, float(np.log(max(val / race_tot[rid], 1e-12))))
        for (rid, wk), val in acc.items()
        if race_tot.get(rid, 0.0) > 0.0
    ]
    return pd.DataFrame(rows, columns=["race_id", "ticket_key", "ln_q_quin_agg_d"])


def _odds_to_ln_share(df: pd.DataFrame, odds_col: str, out_col: str) -> pd.DataFrame:
    inv = 1.0 / np.maximum(pd.to_numeric(df[odds_col], errors="coerce").to_numpy(float), 1.0)
    codes, _ = pd.factorize(df["race_id"].astype(str).to_numpy(), sort=False)
    den = np.bincount(codes, weights=inv)
    sh = inv / np.maximum(den[codes], 1e-12)
    out = df.copy()
    out[out_col] = np.log(np.maximum(sh, 1e-15))
    return out


def load_pair_drift_frames(spec: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Load `T-3` and `BET` pair-drift DataFrames across `2021Q1..last_quarter` on flat JRA
    development races (zero holdout row groups opened, D14)."""
    all_qs = ["2021Q1", *[str(q) for q in spec["quarters"]]]
    q_set = set(all_qs)
    years = sorted({int(q[:4]) for q in all_qs})
    lags = {
        pfo.BRACKET_QUINELLA: load_board_lag(pool="BRACKET_QUINELLA"),
        pfo.QUINELLA: load_board_lag(pool="QUINELLA"),
    }
    cal = takeout.shipped_boosts()

    out_parts: dict[str, list[pd.DataFrame]] = {d: [] for d in spec["decisions"]}

    for year in years:
        start, end = date(year, 1, 1), min(date(year, 12, 31), wrr._holdout_start())
        runs_p = frame_dir() / "long" / "runs" / f"{year}.parquet"
        r_names = set(pq.read_schema(runs_p).names)
        r_cols = [
            c
            for c in (
                "race_id",
                "horse_id",
                "race_date",
                "jurisdiction",
                "venue",
                "race_no",
                "surface",
                "race_class",
                "race_class_raw",
                "weight_type",
                "field_size",
                "sex",
                "age",
                "horse_no",
                "bracket",
                "finish_pos",
                "is_scratched",
            )
            if c in r_names
        ]
        runs = wrr._read(runs_p, r_cols, development_filter(COUNTRY, start, end))
        if "jurisdiction" in runs.columns:
            runs = runs[runs["jurisdiction"].astype(str) == "jra"].copy()
        if runs.empty:
            continue
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        runs["quarter"] = pd.PeriodIndex(pd.to_datetime(runs["race_date"]), freq="Q").astype(str)
        runs = runs[runs["quarter"].isin(q_set)].copy()
        if runs.empty:
            continue

        # Drop jump races, incomplete races (<2 finishers), holdout days, and vendor gaps
        if "surface" in runs.columns:
            is_j = (
                runs["surface"]
                .astype(str)
                .str.lower()
                .isin({"jump", "obstacle", "steeplechase", "障害"})
            )
            runs = runs[~is_j].copy()
        fin_n = pd.to_numeric(runs["finish_pos"], errors="coerce")
        fin_ok = runs.assign(_ok=(fin_n >= 1)).groupby("race_id")["_ok"].sum()
        runs = runs[runs["race_id"].isin(set(fin_ok[fin_ok >= 2].index))].copy()
        if runs.empty:
            continue

        sex_s = (
            runs["sex"].astype(str).str.lower()
            if "sex" in runs.columns
            else pd.Series("m", index=runs.index)
        )
        runs["_is_fem"] = sex_s.isin({"f", "牝", "female", "filly", "mare"}).astype(float)
        runs["_age_n"] = (
            pd.to_numeric(runs["age"], errors="coerce") if "age" in runs.columns else 4.0
        )
        runs["_rc_raw"] = runs["race_class_raw"] if "race_class_raw" in runs.columns else ""
        runs["_rc_col"] = runs["race_class"] if "race_class" in runs.columns else ""
        runs["_wt_col"] = runs["weight_type"] if "weight_type" in runs.columns else ""

        r_meta = (
            runs.groupby("race_id", sort=False)
            .agg(
                race_date=("race_date", "first"),
                quarter=("quarter", "first"),
                venue=("venue", "first"),
                race_no=("race_no", "first"),
                race_class=("_rc_col", "first"),
                race_class_raw=("_rc_raw", "first"),
                weight_type=("_wt_col", "first"),
                field_size=("field_size", "first")
                if "field_size" in runs.columns
                else ("horse_id", "count"),
                fem_share=("_is_fem", "mean"),
                max_age=("_age_n", "max"),
            )
            .reset_index()
        )
        r_meta["is_filly_only"] = (r_meta["fem_share"] >= 0.99).astype(float)
        r_meta["is_2yo_only"] = pd.to_numeric(r_meta["max_age"], errors="coerce").fillna(4.0) <= 2.0
        r_meta["meeting_id"] = (
            pd.to_datetime(r_meta["race_date"]).dt.strftime("%Y-%m-%d")
            + ":"
            + r_meta["venue"].astype(str)
        )

        keep_rids: set[str] = set()
        dev_day_set: set[date] = set()
        for rid, r_dt, ven, r_no in zip(
            r_meta["race_id"],
            pd.to_datetime(r_meta["race_date"]).dt.date,
            r_meta["venue"],
            r_meta["race_no"],
            strict=True,
        ):
            r_int = int(r_no) if pd.notna(r_no) else int(str(rid).split(":")[-1])
            if (not is_holdout_day(COUNTRY, r_dt)) and vendor_gap(r_dt, str(ven), r_int) is None:
                keep_rids.add(str(rid))
                dev_day_set.add(r_dt)
        r_meta = r_meta[r_meta["race_id"].isin(keep_rids)].reset_index(drop=True)
        runs = runs[runs["race_id"].isin(keep_rids)].reset_index(drop=True)
        if r_meta.empty:
            continue

        spine = wrr._read(
            frame_dir() / "runners" / "spine" / f"{year}.parquet",
            ["race_id", "post_utc"],
            ds.field("race_id").isin(sorted(keep_rids)),
        ).drop_duplicates("race_id")
        post_map = {
            str(rid): pd.Timestamp(pt)
            for rid, pt in zip(spine["race_id"], spine["post_utc"], strict=True)
            if pd.notna(pt)
        }
        r_meta = r_meta[r_meta["race_id"].isin(post_map)].reset_index(drop=True)
        runs = runs[runs["race_id"].isin(post_map)].reset_index(drop=True)
        if r_meta.empty:
            continue

        # Dividends from y_price
        yp = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [
                "race_id",
                "y_div_bracket_quinella_combinations",
                "y_div_bracket_quinella_yen",
                "y_div_bracket_quinella_refund",
                "y_div_quinella_combinations",
                "y_div_quinella_yen",
                "y_div_quinella_refund",
            ],
            ds.field("race_id").isin(sorted(post_map.keys())),
        ).drop_duplicates("race_id")
        div_maps = {
            pfo.BRACKET_QUINELLA: eer._parse_div_map(yp, "bracket_quinella")
            if hasattr(eer, "_parse_div_map")
            else {},
            pfo.QUINELLA: {},
        }
        for pl_code, pl_low in (
            (pfo.BRACKET_QUINELLA, "bracket_quinella"),
            (pfo.QUINELLA, "quinella"),
        ):
            c_col = f"y_div_{pl_low}_combinations"
            y_col = f"y_div_{pl_low}_yen"
            r_col = f"y_div_{pl_low}_refund"
            dmap: dict[tuple[str, str], float] = {}
            for rid_y, cs, ys, rs in zip(
                yp["race_id"], yp[c_col], yp[y_col], yp[r_col], strict=True
            ):
                if cs is None or ys is None or isinstance(cs, float) or isinstance(ys, float):
                    continue
                c_l = list(cs)
                y_l = list(ys)
                r_l = [False] * len(c_l) if rs is None or isinstance(rs, float) else list(rs)
                for c_item, y_item, is_rf in zip(c_l, y_l, r_l, strict=True):
                    if (
                        bool(is_rf)
                        or y_item is None
                        or (isinstance(y_item, float) and np.isnan(y_item))
                    ):
                        continue
                    ck = _norm_pair_combo(c_item, pl_code)
                    if ck:
                        dmap[(str(rid_y), ck)] = float(y_item)
            div_maps[pl_code] = dmap

        # Read Team-Nave WAKU and UMAFUKU boards once per year
        cp_boards: dict[str, dict[str, pd.DataFrame]] = {}
        fin_boards: dict[str, pd.DataFrame] = {}
        for pl_code in spec["pools"]:
            by_cp, fin_df = _load_tn_pair_year_d14(
                str(pl_code), year, post_map, dev_days=dev_day_set, lag=lags[str(pl_code)]
            )
            cp_map: dict[str, pd.DataFrame] = {}
            for cp_n, df_cp in by_cp.items():
                if df_cp.empty:
                    cp_map[cp_n] = pd.DataFrame(
                        columns=["race_id", "ticket_key", "odds_d", f"ln_q_{cp_n}"]
                    )
                    continue
                od_num = pd.to_numeric(df_cp["odds_d"], errors="coerce")
                floor_rids = set(df_cp.loc[od_num <= pfo.MIN_ODDS, "race_id"].astype(str))
                clean_cp = (
                    df_cp[~df_cp["race_id"].astype(str).isin(floor_rids)].copy()
                    if floor_rids
                    else df_cp
                )
                cp_map[cp_n] = (
                    _odds_to_ln_share(clean_cp, "odds_d", f"ln_q_{cp_n}")
                    if not clean_cp.empty
                    else pd.DataFrame(columns=["race_id", "ticket_key", "odds_d", f"ln_q_{cp_n}"])
                )
            cp_boards[str(pl_code)] = cp_map
            fin_boards[str(pl_code)] = (
                _odds_to_ln_share(fin_df, "final_odds", "ln_q_final")
                if not fin_df.empty
                else pd.DataFrame(columns=["race_id", "ticket_key", "final_odds", "ln_q_final"])
            )

        for dec in spec["decisions"]:
            dec_s = str(dec)
            mkt_df = wrr._read(
                store_dir() / "market" / dec_s / f"{year}.parquet",
                [*KEYS, *wrr._share_columns(dec_s)],
                development_days(start, end),
            )
            harv_quin, harv_waku = _harville_win_pair_and_bracket_shares(runs, mkt_df, dec_s)
            quin_d_df = cp_boards.get(pfo.QUINELLA, {}).get(dec_s, pd.DataFrame())
            if not quin_d_df.empty:
                quin_agg_waku = _aggregate_quinella_to_waku_shares(
                    quin_d_df.rename(columns={f"ln_q_{dec_s}": "ln_q_d"}), runs
                )
            else:
                quin_agg_waku = pd.DataFrame(columns=["race_id", "ticket_key", "ln_q_quin_agg_d"])

            for pl_code in spec["pools"]:
                pl_s = str(pl_code)
                cur_d = cp_boards[pl_s][dec_s].rename(columns={f"ln_q_{dec_s}": "ln_q_d"})
                if cur_d.empty:
                    continue
                t10_d = cp_boards[pl_s]["T-10"][["race_id", "ticket_key", "ln_q_T-10"]]
                t3_d = cp_boards[pl_s]["T-3"][["race_id", "ticket_key", "ln_q_T-3"]]
                fin_d = fin_boards[pl_s][["race_id", "ticket_key", "final_odds", "ln_q_final"]]

                merged = (
                    cur_d.merge(fin_d, on=["race_id", "ticket_key"], how="inner")
                    .merge(t10_d, on=["race_id", "ticket_key"], how="left")
                    .merge(t3_d, on=["race_id", "ticket_key"], how="left")
                    .merge(r_meta, on="race_id", how="inner")
                )
                if merged.empty:
                    continue

                s_t3 = merged["ln_q_T-3"].fillna(merged["ln_q_d"])
                ln_t3 = s_t3.to_numpy(float)
                ln_t10 = merged["ln_q_T-10"].fillna(s_t3).to_numpy(float)
                merged["delta_ln_q_t10_t3"] = ln_t3 - ln_t10
                if dec_s == "BET":
                    merged["delta_ln_q_t3_bet"] = merged["ln_q_d"].to_numpy(float) - ln_t3
                else:
                    merged["delta_ln_q_t3_bet"] = 0.0

                harv_ref = harv_waku if pl_s == pfo.BRACKET_QUINELLA else harv_quin
                merged = merged.merge(harv_ref, on=["race_id", "ticket_key"], how="left")
                if pl_s == pfo.BRACKET_QUINELLA and not quin_agg_waku.empty:
                    merged = merged.merge(quin_agg_waku, on=["race_id", "ticket_key"], how="left")
                else:
                    merged["ln_q_quin_agg_d"] = merged["ln_q_d"]

                merged["pool"] = pl_s
                # Exact per-race takeout payout rate & hit/dividend lookup
                p_rates = np.empty(len(merged), dtype=float)
                b_kinds = np.empty(len(merged), dtype=object)
                rc_cache: dict[str, tuple[float, str]] = {}
                for idx_m, (rid_m, dt_m, ven_m, rno_m, rcr_m, t2_m) in enumerate(
                    zip(
                        merged["race_id"],
                        merged["race_date"],
                        merged["venue"],
                        merged["race_no"],
                        merged["race_class_raw"],
                        merged["is_2yo_only"],
                        strict=True,
                    )
                ):
                    rs_k = str(rid_m)
                    if rs_k not in rc_cache:
                        rt = pfo.resolve_race_payout_rate(
                            day=dt_m,
                            venue=str(ven_m),
                            race_no=int(rno_m) if pd.notna(rno_m) else int(rs_k.split(":")[-1]),
                            pool=pl_s,
                            race_class_raw="" if pd.isna(rcr_m) else str(rcr_m),
                            is_2yo_only=bool(t2_m),
                            calendar=cal,
                        )
                        rc_cache[rs_k] = (float(rt.payout_rate), str(rt.boost or "none"))
                    p_rates[idx_m], b_kinds[idx_m] = rc_cache[rs_k]
                merged["payout_rate_race"] = p_rates
                merged["boost_kind"] = b_kinds

                dm = div_maps[pl_s]
                divs = np.array(
                    [
                        dm.get((str(r_k), str(tk_k)), 0.0)
                        for r_k, tk_k in zip(merged["race_id"], merged["ticket_key"], strict=True)
                    ],
                    dtype=float,
                )
                merged["dividend"] = divs
                merged["hit"] = divs > 0.0
                out_parts[dec_s].append(merged)

    return {
        dec_s: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for dec_s, parts in out_parts.items()
    }


def _render_report(
    res: pfo.PairFinalOddsResult,
    spec: Mapping[str, Any],
    *,
    spec_hash: str,
    git_sha: str,
) -> str:
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Pair-pool (`枠連` & `馬連`) closing-share drift & takeout boosts (Japan, #1369)",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates expanding "
        "quarterly out-of-fold closing-share residual forecasters (`ridge`, `gbm`, and `< q` "
        "convex `blend_ridge_gbm`) against `random_walk` across `BRACKET_QUINELLA` (`枠連`) and "
        "`QUINELLA` (`馬連`) at `T-3` and `BET`, incorporating cross-pool implied-share arbitrage "
        "features and exact per-race JRA payout-rate boosts (`takeout.race_takeout`). Nothing is "
        "adopted (D16, D17, D19).",
        "",
        f"- family: `{pfo.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        f"- hypothesis: `{pfo.HYPOTHESIS_ID}`",
        f"- export_root: `{res.export_root}`",
        f"- git: `{git_sha}`",
        f"- written (UTC): `{now_utc}`",
        "",
        f"Frozen counted variants: {res.variant_count}.",
        "",
        "## Paired closing-share MSE gain vs `random_walk` (D7 meeting-clustered bootstrap)",
        "",
        markdown_table(res.comparison),
        "",
        "## Out-of-fold predictive interval coverage (50% / 80% / 95%)",
        "",
        markdown_table(res.coverage) if not res.coverage.empty else "_none_",
        "",
        "## Out-of-fold `ridge` vs `gbm` convex blend weights per quarter",
        "",
        markdown_table(res.blend_weights) if not res.blend_weights.empty else "_none_",
        "",
    ]
    return "\n".join(lines)


def run_study(
    *,
    out_dir: Path | None = None,
    export_root: Path | None = None,
    registry: Registry | None = None,
    spec_override: Mapping[str, Any] | None = None,
    load: Callable[[Mapping[str, Any]], Mapping[str, pd.DataFrame]] | None = None,
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    target_out = (paths.reports_dir() / "pair-final-odds") if out_dir is None else Path(out_dir)
    target_exp = (
        (paths.data_dir() / "features" / "japan" / "models" / "pair_final_odds")
        if export_root is None
        else Path(export_root)
    )
    repo_r = env.repo_root()
    if is_inside(target_out, repo_r):
        raise LicensedOutputInRepo(f"refusing to write licensed report inside repo: {target_out}")
    if is_inside(target_exp, repo_r):
        raise LicensedOutputInRepo(
            f"refusing to write licensed model exports inside repo: {target_exp}"
        )

    reg = default_registry(COUNTRY) if registry is None else registry
    spec = dict(study_spec() if spec_override is None else spec_override)
    sources = tuple(spec.get("sources", SOURCES))
    git_sha = _git_sha()
    spec_hash = reg.freeze_family(str(spec["family_id"]), spec)
    builds = _frame_builds(spec) if load is None else {}
    loader = load_pair_drift_frames if load is None else load

    try:
        frames = loader(spec)
        res = pfo.score_study(
            frames,
            spec=spec,
            registry=reg,
            git_sha=git_sha,
            data_builds=builds,
            export_root=target_exp,
            workers=int(workers),
            log=log,
        )
    except Exception as exc:
        qs_spec = [str(q) for q in spec["quarters"]]
        f_scheme = f"expanding_quarterly:{qs_spec[1]}-{qs_spec[-1]}"
        fail_recs = [
            RunRecord(
                hypothesis_id=str(spec["hypothesis_id"]),
                family_id=str(spec["family_id"]),
                variant=f"{pl}:{dec}:{v}",
                ticket=int(spec["ticket"]),
                git_sha=git_sha,
                data_builds=builds,
                sources=sources,
                fold_scheme=f_scheme,
                components={"model": str(v), "pool": str(pl)},
                params={"decision": str(dec), "pool": str(pl), "variant": str(v)},
                metrics=(),
                status="failed",
                notes={"error": f"{type(exc).__name__}: {exc}"},
            )
            for dec in spec["decisions"]
            for pl in spec["pools"]
            for v in spec["variants"]
        ]
        reg.append_many(fail_recs)
        raise

    target_out.mkdir(parents=True, exist_ok=True)
    stem = f"{pfo.FAMILY_ID}-{spec_hash[:16]}"
    report_path = target_out / f"{stem}.md"
    write_report(
        report_path,
        _render_report(res, spec, spec_hash=spec_hash, git_sha=git_sha),
        sources=sources,
    )
    res.comparison.to_parquet(target_out / f"{stem}-comparison.parquet", index=False)
    if not res.coverage.empty:
        res.coverage.to_parquet(target_out / f"{stem}-coverage.parquet", index=False)
    if not res.blend_weights.empty:
        res.blend_weights.to_parquet(target_out / f"{stem}-blends.parquet", index=False)

    return RunOutcome(spec_hash=spec_hash, report_path=report_path, export_root=target_exp)


def pair_final_odds_command(
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Private report output directory outside the repository."),
    ] = None,
    workers: Annotated[
        int,
        typer.Option("--workers", help="Parallel fold workers (Linux fork on VM)."),
    ] = max(1, (os.cpu_count() or 2) // 2),
) -> None:
    """Run #1369's pair-pool (`枠連` & `馬連`) closing-share drift & takeout boosts study."""
    outcome = run_study(out_dir=out_dir, workers=int(workers))
    print(
        json.dumps(
            {
                "family_id": pfo.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "export_root": str(outcome.export_root),
            }
        ),
        file=sys.stdout,
        flush=True,
    )
