"""Real feature-store & Team-Nave exotic-board runner and CLI for #1345.

Evaluates `FORECAST` (Exacta / 馬単, `UMATAN`), `TRIO` (Trio / 三連複, `SANFUKU`), and
`BRACKET_QUINELLA` (枠連, `WAKU`) at `BET` (primary) and `T-3` across 2021Q2..2026Q3 (`2021Q2`
burn-in, `2021Q3..2026Q3` = 21 scored quarters), combining `#1307`'s Plackett-Luce finishing-order
backbone with each pool's pre-off Team-Nave board (under `#1300` per-pool banded logger lags,
excluding documented Team-Nave vendor gaps and skipping all locked holdout row groups unread via
Parquet footer statistics), prior-quarter OOF `alpha`, `kappa_b`, and conservative p25 pool-depth
`V_hat`, own-stake price impact at `¥100` and `¥1,000`, and joint family multiple-testing control
via Hansen's SPA and Romano-Wolf StepM.

Note on `TIERCE` (Trifecta / 三連単): neither Team-Nave nor JRA-VAN `0B41`/`0B42` carries
historical pre-off trifecta time-series boards (only post-race final dividends/votes in JRA-VAN and
forward-logged days in `odds_snapshots/jra/`), so causal 2021–2026 pre-off walk-forward scoring is
not possible for `TIERCE`.
"""

from __future__ import annotations

import hashlib
import json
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

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, development_filter, is_holdout_day
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.snapshot import BoardLag, load_board_lag
from horsetrack.countries.japan.features.store import decision_offset
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.wide_quinella_run import resolve_chosen_ordering
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1345

POOL_TO_TN_KIND: dict[str, str] = {
    ee.FORECAST: "UMATAN",
    ee.TRIO: "SANFUKU",
    ee.BRACKET_QUINELLA: "WAKU",
}
POOL_TO_YPRICE: dict[str, str] = {
    ee.FORECAST: "forecast",
    ee.TRIO: "trio",
    ee.BRACKET_QUINELLA: "bracket_quinella",
}


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


@dataclass(frozen=True)
class YearExoticBoards:
    picked_races: dict[str, set[str]]
    priced_d: dict[str, pd.DataFrame]
    scratched_d: dict[str, pd.DataFrame]
    final_odds: pd.DataFrame


def _canonical_combos(pool: str) -> list[str]:
    if pool == ee.FORECAST:
        return [f"{a},{b}" for a in range(1, 19) for b in range(1, 19) if a != b]
    if pool == ee.TRIO:
        return [
            f"{a},{b},{c}" for a in range(1, 17) for b in range(a + 1, 18) for c in range(b + 1, 19)
        ]
    if pool == ee.BRACKET_QUINELLA:
        return [f"{b1},{b2}" for b1 in range(1, 9) for b2 in range(b1, 9)]
    raise ValueError(f"unknown pool: {pool!r}")


def _files_digest(file_paths: Sequence[Path]) -> str:
    """Stable content-size digest without `st_mtime` so copies keep identical identity."""
    h = hashlib.sha256()
    for p in sorted(file_paths):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}\n".encode())
    return h.hexdigest()[:16]


def _frame_builds(
    spec: Mapping[str, Any],
    *,
    registry: Registry | None = None,
) -> dict[str, str]:
    sub_spec = {
        "decisions": list(spec["decisions"]),
        "quarters": list(spec["quarters"]),
        "families": {},
    }
    builds = wrr.store_builds(sub_spec)
    years = sorted({int(str(q)[:4]) for q in spec["quarters"]})
    if years:
        y_span = f"{years[0]}-{years[-1]}"
        card_files = [frame_dir() / "runners" / "card" / f"{y:04d}.parquet" for y in years]
        builds["frame_card"] = f"card/{y_span}@{_files_digest(card_files)}"
        for pool in spec["pools"]:
            kind = POOL_TO_TN_KIND.get(str(pool))
            if kind is None:
                continue
            tn_files = [
                paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{y:04d}.parquet"
                for y in years
            ]
            builds[f"teamnave_odds/{kind}"] = (
                f"teamnave_odds/{kind}/{y_span}@{_files_digest(tn_files)}"
            )
    pl_ref = spec.get("pl_ordering_ref") or {}
    pl_fam = pl_ref.get("family_id")
    if pl_fam:
        up_hash = registry.frozen_spec_hash(str(pl_fam)) if registry is not None else None
        builds[f"upstream:{pl_fam}"] = f"{pl_fam}@{up_hash[:16] if up_hash else 'unfrozen'}"
    return builds


def study_spec(
    *,
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    decisions: Sequence[str] = DECISIONS,
    quarters: Sequence[str] | None = None,
    bootstrap: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    qs = tuple(wrr.scored_quarters()[1:]) if quarters is None else tuple(str(q) for q in quarters)
    boot = (
        (wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED})
        if bootstrap is None
        else dict(bootstrap)
    )
    return ee.build_spec(
        decisions=tuple(decisions),
        quarters=qs,
        pools=ee.POOLS,
        capacity_stakes=ee.CAPACITY_STAKES,
        margins=ee.DEFAULT_MARGINS,
        selection_modes=ee.SELECTION_MODES,
        bootstrap=boot,
        pl_ordering_ref={"family_id": pl_family_id, "ordering": pl_ordering or "chosen"},
    ) | {"sources": list(SOURCES)}


def _resolve_ordering_base(
    decision: str,
    model_root: Path,
    family_id: str,
    *,
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> Path:
    """Resolve `#1307`'s frozen ordering export directory strictly via `upstream_hash` or
    `registry.frozen_spec_hash(family_id)` (no glob or mtime fallback)."""
    dec_dir = model_root / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing #1307 ordering dir: {dec_dir}")
    pinned = upstream_hash
    if pinned is None and registry is not None:
        pinned = registry.frozen_spec_hash(family_id)
        if pinned is None:
            raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    if pinned is None:
        raise FileNotFoundError(
            f"cannot resolve {family_id!r} under {dec_dir} without upstream_hash or frozen registry"
        )
    base = dec_dir / f"{family_id}-{pinned[:16]}"
    if not base.is_dir():
        raise FileNotFoundError(f"missing pinned #1307 ordering dir: {base}")
    return base


def _load_ordering_runners(
    decision: str,
    *,
    model_root: Path,
    family_id: str,
    ordering: str,
    quarters: Sequence[str],
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> pd.DataFrame:
    base = _resolve_ordering_base(
        decision, model_root, family_id, registry=registry, upstream_hash=upstream_hash
    )
    parts: list[pd.DataFrame] = []
    for q in quarters:
        tf = base / str(q) / f"{ordering}-top3.parquet"
        sf = base / str(q) / f"{ordering}-stages.json"
        if not tf.is_file():
            raise FileNotFoundError(f"missing quarter {q} #1307 ordering export: {tf}")
        t_df = pd.read_parquet(tf, columns=["race_id", "horse_id", "u"])
        g2, g3 = 1.0, 1.0
        if sf.is_file():
            st = json.loads(sf.read_text("utf-8"))
            gammas = st.get("gammas", [1.0, 1.0])
            g2, g3 = float(gammas[0]), float(gammas[1])
        t_df["gamma_2"] = g2
        t_df["gamma_3"] = g3
        parts.append(t_df)
    if not parts:
        raise FileNotFoundError(f"no #1307 ordering exports found under {base} for {ordering}")
    out = pd.concat(parts, ignore_index=True)
    out["race_id"] = out["race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    return out


def _norm_combo_one(raw: object, pool: str) -> str:
    parts = str(raw).replace("-", ",").split(",")
    if pool == ee.FORECAST:
        if len(parts) != 2:
            return ""
        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            return ""
        return f"{a},{b}" if (1 <= a <= 18 and 1 <= b <= 18 and a != b) else ""
    if pool == ee.TRIO:
        if len(parts) != 3:
            return ""
        try:
            a, b, c = sorted((int(parts[0]), int(parts[1]), int(parts[2])))
        except ValueError:
            return ""
        return f"{a},{b},{c}" if (1 <= a < b < c <= 18) else ""
    if pool == ee.BRACKET_QUINELLA:
        if len(parts) != 2:
            return ""
        try:
            b1, b2 = sorted((int(parts[0]), int(parts[1])))
        except ValueError:
            return ""
        return f"{b1},{b2}" if (1 <= b1 <= b2 <= 8) else ""
    raise ValueError(f"unknown pool: {pool!r}")


def _normalize_combinations_fast(series: pd.Series, pool: str) -> np.ndarray:
    """Factorize combination strings (~36..816 unique values) and normalize in O(N) time."""
    if series.empty:
        return np.empty(0, dtype=object)
    codes, uniques = pd.factorize(series.to_numpy(), sort=False)
    norm_u = np.array([_norm_combo_one(u, pool) for u in uniques], dtype=object)
    out = np.full(len(series), "", dtype=object)
    ok = codes >= 0
    out[ok] = norm_u[codes[ok]]
    return out


def _parse_exotic_yprice(
    yp: pd.DataFrame, pool: str
) -> tuple[dict[str, float], dict[tuple[str, str], float], set[tuple[str, str]], set[str]]:
    """Extract `(pool_yen_map, div_map, refund_set, settled_races)` from race-deduplicated
    `y_price`."""
    low = POOL_TO_YPRICE[pool]
    p_col = f"y_pool_yen_{low}"
    c_col = f"y_div_{low}_combinations"
    y_col = f"y_div_{low}_yen"
    r_col = f"y_div_{low}_refund"

    pool_map: dict[str, float] = {}
    div_map: dict[tuple[str, str], float] = {}
    ref_set: set[tuple[str, str]] = set()
    settled_races: set[str] = set()
    for rid_raw, p_yen, combos, yens, refs in zip(
        yp["race_id"], yp[p_col], yp[c_col], yp[y_col], yp[r_col], strict=True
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
            c_norm = _norm_combo_one(c_raw, pool)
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


def _banded_lag_seconds(mins_to_post: np.ndarray, lag: BoardLag) -> np.ndarray:
    """Vectorized `#1300` banded lag lookup matching `board.availability.lag_band`."""
    if not lag.bands:
        return np.full(len(mins_to_post), float(lag.lag_s), dtype=float)
    return np.where(
        mins_to_post > 20.0,
        float(lag.bands["pre_t20"]),
        np.where(
            mins_to_post > 6.0,
            float(lag.bands["t20_t6"]),
            np.where(
                mins_to_post > 2.0,
                float(lag.bands["t6_t2"]),
                float(lag.bands["t2_close"]),
            ),
        ),
    )


def _load_tn_exotic_boards_year(
    pool: str,
    year: int,
    race_post: Mapping[str, pd.Timestamp],
    *,
    dev_days: set[date] | None = None,
    decisions: Sequence[str],
    lag: BoardLag,
) -> YearExoticBoards:
    """Two-pass PyArrow C++ row-group reader extracting all requested `decisions` (priced rows,
    known pre-decision scratches, and full closing `LAST-ODDS`) in one file scan while skipping
    every holdout-day row group unread via Parquet footer `race_date` statistics (D14)."""
    empty = YearExoticBoards(
        picked_races={d: set() for d in decisions},
        priced_d={d: pd.DataFrame(columns=["race_id", "combination", "odds_d"]) for d in decisions},
        scratched_d={d: pd.DataFrame(columns=["race_id", "combination"]) for d in decisions},
        final_odds=pd.DataFrame(columns=["race_id", "combination", "final_odds"]),
    )
    kind = POOL_TO_TN_KIND[pool]
    path = paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{year:04d}.parquet"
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

    # Pass 1: stream non-holdout row groups in Arrow C++ for distinct priced & scratch snapshots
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
            p_df = (
                sub.select(["race_id", "seq", "stamp_label", "stamp_utc"])
                .filter(priced_m)
                .to_pandas()
                .drop_duplicates(["race_id", "seq"])
            )
            priced_parts.append(p_df)
        if pc.any(is_scr).as_py():
            s_df = (
                sub.select(["race_id", "seq", "stamp_label", "stamp_utc"])
                .filter(is_scr)
                .to_pandas()
                .drop_duplicates(["race_id", "seq"])
            )
            scr_parts.append(s_df)

    if not priced_parts:
        return empty

    priced_snaps = pd.concat(priced_parts, ignore_index=True).drop_duplicates(["race_id", "seq"])
    priced_snaps["race_id"] = priced_snaps["race_id"].astype(str)
    priced_snaps["seq"] = priced_snaps["seq"].astype(int)

    last_snaps = priced_snaps[priced_snaps["stamp_label"].astype(str) == "LAST-ODDS"]
    if not last_snaps.empty:
        last_picked = (
            last_snaps.sort_values(["race_id", "seq"], kind="mergesort")
            .groupby("race_id", as_index=False)
            .tail(1)
        )
        last_seq_df = last_picked[["race_id", "seq"]].copy()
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
    mins_to_post = (timed["post_ts"] - timed["stamp_min"]).dt.total_seconds().to_numpy(
        dtype=float
    ) / 60.0
    timed["avail_ts"] = timed["stamp_min"] + pd.to_timedelta(
        _banded_lag_seconds(mins_to_post, lag), unit="s"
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
                dtype=float
            ) / 60.0
            scr_timed["avail_ts"] = scr_timed["stamp_min"] + pd.to_timedelta(
                _banded_lag_seconds(scr_m, lag), unit="s"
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
                picked[["race_id", "seq", "stamp_min"]].rename(
                    columns={"seq": "picked_seq", "stamp_min": "picked_stamp"}
                ),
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

    # Pass 2: stream non-holdout row groups extracting ONLY target (race_id, seq) snapshots
    p2_cols = [
        "race_id",
        "race_date",
        "seq",
        "combination",
        "odds",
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
            tbl.select(["race_id", "seq", "combination", "odds", "scratched"]).filter(m).to_pandas()
        )
        chunk["race_id"] = chunk["race_id"].astype(str)
        chunk["seq"] = chunk["seq"].astype(int)
        chunk = chunk.merge(needed_pairs, on=["race_id", "seq"], how="inner")
        if not chunk.empty:
            row_chunks.append(chunk)

    if not row_chunks:
        return empty

    matched = pd.concat(row_chunks, ignore_index=True)
    matched["combo_norm"] = _normalize_combinations_fast(matched["combination"], pool)
    matched = matched[matched["combo_norm"] != ""].copy()
    matched["scratched_b"] = matched["scratched"].fillna(False).astype(bool)
    matched["odds_num"] = pd.to_numeric(matched["odds"], errors="coerce")
    priced_rows = matched[
        (~matched["scratched_b"]) & np.isfinite(matched["odds_num"]) & (matched["odds_num"] > 0.0)
    ]
    scr_rows = matched[matched["scratched_b"]]

    if not last_seq_df.empty:
        f_df = priced_rows.merge(
            last_seq_df[["race_id", "seq"]], on=["race_id", "seq"], how="inner"
        )
        f_df = f_df.drop_duplicates(["race_id", "combo_norm"], keep="last")
        final_map_df = pd.DataFrame(
            {
                "race_id": f_df["race_id"].to_numpy(),
                "combination": f_df["combo_norm"].astype(str).to_numpy(),
                "final_odds": f_df["odds_num"].to_numpy(dtype=float),
            }
        )
    else:
        final_map_df = pd.DataFrame(columns=["race_id", "combination", "final_odds"])

    picked_races_out: dict[str, set[str]] = {}
    priced_d_out: dict[str, pd.DataFrame] = {}
    scratched_d_out: dict[str, pd.DataFrame] = {}

    for d in decisions:
        picked = dec_seq_dfs[d]
        if picked.empty:
            picked_races_out[d] = set()
            priced_d_out[d] = pd.DataFrame(columns=["race_id", "combination", "odds_d"])
            scratched_d_out[d] = pd.DataFrame(columns=["race_id", "combination"])
            continue
        d_rows = priced_rows.merge(picked[["race_id", "seq"]], on=["race_id", "seq"], how="inner")
        d_rows = d_rows.drop_duplicates(["race_id", "combo_norm"], keep="last")

        scr_keys = picked[["race_id", "seq"]]
        s_newer = newer_scr_dfs[d]
        if not s_newer.empty:
            scr_keys = pd.concat([scr_keys, s_newer], ignore_index=True).drop_duplicates()
        gone = scr_rows.merge(scr_keys, on=["race_id", "seq"], how="inner")[
            ["race_id", "combo_norm"]
        ].drop_duplicates()
        if not gone.empty:
            gone_mark = gone.assign(_gone=True)
            d_rows = d_rows.merge(gone_mark, on=["race_id", "combo_norm"], how="left")
            d_rows = d_rows[d_rows["_gone"].isna()].drop(columns=["_gone"])
            scratched_d_out[d] = pd.DataFrame(
                {
                    "race_id": gone["race_id"].to_numpy(),
                    "combination": gone["combo_norm"].astype(str).to_numpy(),
                }
            )
        else:
            scratched_d_out[d] = pd.DataFrame(columns=["race_id", "combination"])

        priced_df = pd.DataFrame(
            {
                "race_id": d_rows["race_id"].to_numpy(),
                "combination": d_rows["combo_norm"].astype(str).to_numpy(),
                "odds_d": d_rows["odds_num"].to_numpy(dtype=float),
            }
        )
        priced_d_out[d] = priced_df
        picked_races_out[d] = set(priced_df["race_id"].unique().tolist())

    return YearExoticBoards(
        picked_races=picked_races_out,
        priced_d=priced_d_out,
        scratched_d=scratched_d_out,
        final_odds=final_map_df,
    )


def _compute_starter_matrix(
    pool: str,
    combo_list: Sequence[str],
    active_hno_mat: np.ndarray,
    active_brk_mat: np.ndarray,
) -> np.ndarray:
    """Vectorized `(n_races, n_combos)` JRA active-starter matrix."""
    if pool == ee.FORECAST:
        h1 = np.array([int(c.split(",")[0]) for c in combo_list], dtype=int)
        h2 = np.array([int(c.split(",")[1]) for c in combo_list], dtype=int)
        return active_hno_mat[:, h1] & active_hno_mat[:, h2]
    if pool == ee.TRIO:
        triples = [tuple(int(x) for x in c.split(",")) for c in combo_list]
        h1 = np.array([t[0] for t in triples], dtype=int)
        h2 = np.array([t[1] for t in triples], dtype=int)
        h3 = np.array([t[2] for t in triples], dtype=int)
        return active_hno_mat[:, h1] & active_hno_mat[:, h2] & active_hno_mat[:, h3]
    if pool == ee.BRACKET_QUINELLA:
        b1 = np.array([int(c.split(",")[0]) for c in combo_list], dtype=int)
        b2 = np.array([int(c.split(",")[1]) for c in combo_list], dtype=int)
        c1 = active_brk_mat[:, b1]
        c2 = active_brk_mat[:, b2]
        same = (b1 == b2)[None, :]
        return np.where(same, c1 >= 2, (c1 >= 1) & (c2 >= 1))
    raise ValueError(f"unknown pool: {pool!r}")


def _load_all_decisions(
    spec: Mapping[str, Any],
    *,
    model_root: Path,
    pl_family_id: str,
    pl_ordering: str,
    registry: Registry | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    q_set = set(quarters)
    decisions = [str(d) for d in spec["decisions"]]
    pools = [str(p) for p in spec["pools"]]
    years = sorted({int(q[:4]) for q in quarters})
    lags = {p: load_board_lag(pool=p) for p in pools}

    run_parts: list[pd.DataFrame] = []
    yp_parts: list[pd.DataFrame] = []
    post_map: dict[str, pd.Timestamp] = {}
    jump_set: set[str] = set()

    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs_path = frame_dir() / "long" / "runs" / f"{year}.parquet"
        schema_names = set(pq.read_schema(runs_path).names)
        opt_cols = [c for c in ("race_no", "race_class", "surface", "bracket") if c in schema_names]
        runs = wrr._read(
            runs_path,
            [*KEYS, "race_date", "venue", "horse_no", "finish_pos", "is_scratched", *opt_cols],
            development_filter(COUNTRY, start, end),
        )
        runs["race_id"] = runs["race_id"].astype(str)
        runs["horse_id"] = runs["horse_id"].astype(str)
        runs["quarter"] = pd.PeriodIndex(pd.to_datetime(runs["race_date"]), freq="Q").astype(str)
        runs = runs[runs["quarter"].isin(q_set)].copy()
        if runs.empty:
            continue

        # Exclude unsettled races (<2 classified finishers) and Team-Nave vendor gaps
        fin_num = pd.to_numeric(runs["finish_pos"], errors="coerce")
        fin_counts = runs.assign(_fin=(fin_num >= 1)).groupby("race_id")["_fin"].sum()
        completed_rids = set(fin_counts[fin_counts >= 2].index.astype(str))
        runs = runs[runs["race_id"].isin(completed_rids)].copy()
        if runs.empty:
            continue

        r_head = runs[["race_id", "race_date", "venue"]].drop_duplicates("race_id").copy()
        if "race_no" in runs.columns:
            rno_s = runs.drop_duplicates("race_id").set_index("race_id")["race_no"]
            r_head["race_no"] = r_head["race_id"].map(rno_s)
        else:
            r_head["race_no"] = [int(str(r).split(":")[-1]) for r in r_head["race_id"]]
        keep_rids: set[str] = set()
        for rid, r_dt, ven, r_no in zip(
            r_head["race_id"],
            pd.to_datetime(r_head["race_date"]).dt.date,
            r_head["venue"],
            r_head["race_no"],
            strict=True,
        ):
            if (
                pd.notna(r_no)
                and (not is_holdout_day(COUNTRY, r_dt))
                and vendor_gap(r_dt, str(ven), int(r_no)) is None
            ):
                keep_rids.add(str(rid))
        runs = runs[runs["race_id"].isin(keep_rids)].copy()
        if runs.empty:
            continue

        races = sorted(keep_rids)
        spine = wrr._read(
            frame_dir() / "runners" / "spine" / f"{year}.parquet",
            ["race_id", "post_utc"],
            ds.field("race_id").isin(races),
        ).drop_duplicates("race_id")
        valid_post_rids: set[str] = set()
        for rid, pt in zip(spine["race_id"].astype(str), spine["post_utc"], strict=True):
            if pd.notna(pt):
                post_map[rid] = pd.Timestamp(pt)
                valid_post_rids.add(rid)
        runs = runs[runs["race_id"].isin(valid_post_rids)].copy()
        if runs.empty:
            continue
        races = sorted(valid_post_rids)

        if "surface" in runs.columns:
            for rid, val in zip(
                runs.drop_duplicates("race_id")["race_id"],
                runs.drop_duplicates("race_id")["surface"],
                strict=True,
            ):
                if str(val).lower() in ("jump", "obstacle", "steeplechase", "障害"):
                    jump_set.add(str(rid))
        card_path = frame_dir() / "runners" / "card" / f"{year:04d}.parquet"
        if card_path.is_file():
            c_names = set(pq.read_schema(card_path).names)
            c_cols = [
                "race_id",
                *[c for c in ("surface", "track_type", "race_class") if c in c_names],
            ]
            if len(c_cols) > 1:
                card = (
                    pq.read_table(card_path, columns=c_cols, filters=[("race_id", "in", races)])
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                for col_s in ("surface", "track_type"):
                    if col_s in card.columns:
                        for rid, val in zip(card["race_id"].astype(str), card[col_s], strict=True):
                            if str(val).lower() in ("jump", "obstacle", "steeplechase", "障害"):
                                jump_set.add(rid)
                if "race_class" not in runs.columns and "race_class" in card.columns:
                    rc_map = card.set_index(card["race_id"].astype(str))["race_class"]
                    runs["race_class"] = runs["race_id"].map(rc_map)

        yp_path = frame_dir() / "runners" / "y_price" / f"{year}.parquet"
        yp_schema = set(pq.read_schema(yp_path).names)
        yp_cols = ["race_id", *(["y_has_price"] if "y_has_price" in yp_schema else [])]
        for p in pools:
            low = POOL_TO_YPRICE[p]
            yp_cols.extend(
                [
                    f"y_pool_yen_{low}",
                    f"y_div_{low}_combinations",
                    f"y_div_{low}_yen",
                    f"y_div_{low}_refund",
                ]
            )
        yp = wrr._read(yp_path, yp_cols, ds.field("race_id").isin(races)).drop_duplicates("race_id")
        if "y_has_price" in yp.columns:
            yp = yp[pd.to_numeric(yp["y_has_price"], errors="coerce").fillna(0) > 0].copy()
        priced_rids = set(yp["race_id"].astype(str))
        runs = runs[runs["race_id"].isin(priced_rids)].copy()
        if not runs.empty:
            run_parts.append(runs)
            yp_parts.append(yp)

    if not run_parts:
        raise ValueError(f"no development races found for quarters {quarters}")

    runs_all = pd.concat(run_parts, ignore_index=True)
    yp_all = pd.concat(yp_parts, ignore_index=True)

    pool_yen_maps: dict[str, dict[str, float]] = {}
    div_maps: dict[str, dict[tuple[str, str], float]] = {}
    ref_sets: dict[str, set[tuple[str, str]]] = {}
    settled_sets: dict[str, set[str]] = {}
    for p in pools:
        pm, dm, rs, ss = _parse_exotic_yprice(yp_all, p)
        pool_yen_maps[p], div_maps[p], ref_sets[p], settled_sets[p] = pm, dm, rs, ss

    runs_all["horse_no_num"] = pd.to_numeric(runs_all["horse_no"], errors="coerce")
    runs_all["bracket_num"] = (
        pd.to_numeric(runs_all["bracket"], errors="coerce")
        if "bracket" in runs_all.columns
        else np.nan
    )
    runs_valid = runs_all[
        runs_all["horse_no_num"].notna()
        & (runs_all["horse_no_num"] >= 1)
        & (runs_all["horse_no_num"] <= 18)
    ].copy()
    runs_valid["horse_no_i"] = runs_valid["horse_no_num"].astype(int)
    runs_valid["bracket_i"] = (
        runs_valid["bracket_num"].fillna(0).astype(int)
        if "bracket_num" in runs_valid.columns
        else 0
    )
    runs_valid["active"] = ~runs_valid["is_scratched"].fillna(False).astype(bool)

    race_meta = (
        runs_valid.groupby("race_id", as_index=False)
        .agg(
            race_date=("race_date", "first"),
            quarter=("quarter", "first"),
            venue=("venue", "first"),
            race_class=(
                ("race_class", "first")
                if "race_class" in runs_valid.columns
                else ("venue", "first")
            ),
            declared_runners=("horse_id", "count"),
        )
        .sort_values("race_id", kind="mergesort")
        .reset_index(drop=True)
    )
    race_meta["race_date"] = pd.to_datetime(race_meta["race_date"])
    race_meta["meeting_id"] = (
        race_meta["race_date"].dt.strftime("%Y-%m-%d") + ":" + race_meta["venue"].astype(str)
    )
    race_meta["class_tier"] = (
        [_classify_tier(rc) for rc in race_meta["race_class"]]
        if "race_class" in runs_valid.columns
        else "allowance_conditions"
    )
    race_meta["is_jump"] = race_meta["race_id"].isin(jump_set)

    all_rids = race_meta["race_id"].astype(str).to_numpy()
    rid_to_code = {str(r): i for i, r in enumerate(all_rids)}
    n_total_races = len(all_rids)
    declared_map = dict(
        zip(race_meta["race_id"], race_meta["declared_runners"].astype(int), strict=True)
    )

    active_hno_mat = np.zeros((n_total_races, 19), dtype=bool)
    active_brk_mat = np.zeros((n_total_races, 9), dtype=int)
    act_rows = runs_valid[runs_valid["active"]]
    act_rc = np.array([rid_to_code[r] for r in act_rows["race_id"]], dtype=int)
    act_hno = act_rows["horse_no_i"].to_numpy(dtype=int)
    act_brk = act_rows["bracket_i"].to_numpy(dtype=int)
    active_hno_mat[act_rc, act_hno] = True
    ok_b = (act_brk >= 1) & (act_brk <= 8)
    np.add.at(active_brk_mat, (act_rc[ok_b], act_brk[ok_b]), 1)

    # Read Team-Nave exotic boards once per (pool, year) across all decisions
    picked_by_dp: dict[str, dict[str, set[str]]] = {d: {p: set() for p in pools} for d in decisions}
    priced_by_dp: dict[str, dict[str, list[pd.DataFrame]]] = {
        d: {p: [] for p in pools} for d in decisions
    }
    scr_by_dp: dict[str, dict[str, list[pd.DataFrame]]] = {
        d: {p: [] for p in pools} for d in decisions
    }
    final_by_p: dict[str, list[pd.DataFrame]] = {p: [] for p in pools}

    for year in years:
        y_sub = race_meta[race_meta["race_date"].dt.year == year]
        y_days = set(y_sub["race_date"].dt.date.tolist())
        y_posts = {str(r): post_map[str(r)] for r in y_sub["race_id"] if str(r) in post_map}
        for p in pools:
            say(f"[#1345] loading Team-Nave {POOL_TO_TN_KIND[p]} ({p}) boards for {year}")
            yb = _load_tn_exotic_boards_year(
                p, year, y_posts, dev_days=y_days, decisions=decisions, lag=lags[p]
            )
            if not yb.final_odds.empty:
                final_by_p[p].append(yb.final_odds)
            for d in decisions:
                picked_by_dp[d][p].update(yb.picked_races[d])
                if not yb.priced_d[d].empty:
                    priced_by_dp[d][p].append(yb.priced_d[d])
                if not yb.scratched_d[d].empty:
                    scr_by_dp[d][p].append(yb.scratched_d[d])

    # Pre-build dense `(n_total_races, n_combos)` settlement & closing-odds matrices per pool
    combo_lists: dict[str, np.ndarray] = {}
    combo_maps: dict[str, dict[str, int]] = {}
    final_mats: dict[str, np.ndarray] = {}
    div_mats: dict[str, np.ndarray] = {}
    ref_mats: dict[str, np.ndarray] = {}
    starter_mats: dict[str, np.ndarray] = {}
    pool_yen_arrs: dict[str, np.ndarray] = {}

    for p in pools:
        c_list = _canonical_combos(p)
        c_map = {c: i for i, c in enumerate(c_list)}
        n_c = len(c_list)
        combo_lists[p] = np.array(c_list, dtype=object)
        combo_maps[p] = c_map
        starter_mats[p] = _compute_starter_matrix(p, c_list, active_hno_mat, active_brk_mat)
        pool_yen_arrs[p] = np.array(
            [pool_yen_maps[p].get(r, np.nan) for r in all_rids], dtype=float
        )

        f_mat = np.full((n_total_races, n_c), np.nan, dtype=float)
        if final_by_p[p]:
            f_all = pd.concat(final_by_p[p], ignore_index=True)
            f_rc = np.array([rid_to_code.get(r, -1) for r in f_all["race_id"]], dtype=int)
            f_cc = np.array([c_map.get(c, -1) for c in f_all["combination"]], dtype=int)
            ok_f = (f_rc >= 0) & (f_cc >= 0)
            f_mat[f_rc[ok_f], f_cc[ok_f]] = f_all["final_odds"].to_numpy(dtype=float)[ok_f]
        final_mats[p] = f_mat

        d_mat = np.full((n_total_races, n_c), np.nan, dtype=float)
        for (r_str, c_str), d_val in div_maps[p].items():
            rc_i = rid_to_code.get(r_str, -1)
            cc_i = c_map.get(c_str, -1)
            if rc_i >= 0 and cc_i >= 0:
                d_mat[rc_i, cc_i] = d_val
        div_mats[p] = d_mat

        # Unestablished / cancelled pools (`不成立`, no paid dividend row) refund all backed tickets
        settled_p = settled_sets[p]
        unestablished = np.array([r not in settled_p for r in all_rids], dtype=bool)
        r_mat = np.broadcast_to(unestablished[:, None], (n_total_races, n_c)).copy()
        for r_str, c_str in ref_sets[p]:
            rc_i = rid_to_code.get(r_str, -1)
            cc_i = c_map.get(c_str, -1)
            if rc_i >= 0 and cc_i >= 0:
                r_mat[rc_i, cc_i] = True
        ref_mats[p] = r_mat

    # Card attributes (`horse_no`, `bracket`) known pre-race — NO post-decision scratch filter
    card_runners = runs_valid[["race_id", "horse_id", "horse_no_i", "bracket_i"]].drop_duplicates(
        ["race_id", "horse_id"]
    )
    r_dates_arr = race_meta["race_date"].to_numpy()
    r_quarters_arr = race_meta["quarter"].astype(str).to_numpy()
    r_meetings_arr = race_meta["meeting_id"].astype(str).to_numpy()
    r_tiers_arr = race_meta["class_tier"].astype(str).to_numpy()
    r_jumps_arr = race_meta["is_jump"].to_numpy(dtype=bool)

    cols_schema = [
        "race_id",
        "race_date",
        "quarter",
        "meeting_id",
        "class_tier",
        "pool",
        "combination",
        "odds_d",
        "final_odds",
        "p_order",
        "pool_yen",
        "hit",
        "dividend",
        "starter",
        "refunded",
        "is_jump",
    ]
    data_out: dict[str, dict[str, pd.DataFrame]] = {d: {} for d in decisions}

    for d in decisions:
        say(f"[#1345] computing #1307 Plackett-Luce exotic probabilities at {d}")
        pl_runners = _load_ordering_runners(
            d,
            model_root=model_root,
            family_id=pl_family_id,
            ordering=pl_ordering,
            quarters=quarters,
            registry=registry,
        )
        pl_joined = pl_runners.merge(card_runners, on=["race_id", "horse_id"], how="inner")
        pl_joined = pl_joined[np.isfinite(pl_joined["u"].to_numpy(dtype=float))].sort_values(
            ["race_id", "horse_no_i"], kind="mergesort"
        )

        needed_rids_d: set[str] = set()
        for p in pools:
            needed_rids_d.update(picked_by_dp[d][p])

        pl_sub = pl_joined[pl_joined["race_id"].isin(needed_rids_d)]
        probs_by_pool: dict[str, dict[str, dict[str, float]]] = {p: {} for p in pools}
        for rid, grp in pl_sub.groupby("race_id", sort=False):
            u_r = grp["u"].to_numpy(dtype=float)
            hno_r = grp["horse_no_i"].to_numpy(dtype=int)
            brk_r = grp["bracket_i"].to_numpy(dtype=int)
            gammas = (float(grp["gamma_2"].iloc[0]), float(grp["gamma_3"].iloc[0]))
            rid_s = str(rid)
            if ee.FORECAST in probs_by_pool and rid_s in picked_by_dp[d][ee.FORECAST]:
                probs_by_pool[ee.FORECAST][rid_s] = ee.pl_exacta_probs_race(
                    u_r, hno_r, gammas=gammas
                )
            if ee.TRIO in probs_by_pool and rid_s in picked_by_dp[d][ee.TRIO]:
                probs_by_pool[ee.TRIO][rid_s] = ee.pl_trio_probs_race(u_r, hno_r, gammas=gammas)
            if (
                ee.BRACKET_QUINELLA in probs_by_pool
                and rid_s in picked_by_dp[d][ee.BRACKET_QUINELLA]
                and np.all((brk_r >= 1) & (brk_r <= 8))
            ):
                min_r = 3 if declared_map.get(rid_s, 0) >= 9 else 9
                probs_by_pool[ee.BRACKET_QUINELLA][rid_s] = ee.pl_bracket_probs_race(
                    u_r, brk_r, gammas=gammas, min_runners=min_r
                )

        for p in pools:
            c_arr = combo_lists[p]
            c_map = combo_maps[p]
            n_c = len(c_arr)

            odds_d_mat = np.full((n_total_races, n_c), np.nan, dtype=float)
            if priced_by_dp[d][p]:
                pr_all = pd.concat(priced_by_dp[d][p], ignore_index=True)
                pr_rc = np.array([rid_to_code.get(r, -1) for r in pr_all["race_id"]], dtype=int)
                pr_cc = np.array([c_map.get(c, -1) for c in pr_all["combination"]], dtype=int)
                ok_pr = (pr_rc >= 0) & (pr_cc >= 0)
                odds_d_mat[pr_rc[ok_pr], pr_cc[ok_pr]] = pr_all["odds_d"].to_numpy(dtype=float)[
                    ok_pr
                ]

            scr_d_mat = np.zeros((n_total_races, n_c), dtype=bool)
            if scr_by_dp[d][p]:
                sc_all = pd.concat(scr_by_dp[d][p], ignore_index=True)
                sc_rc = np.array([rid_to_code.get(r, -1) for r in sc_all["race_id"]], dtype=int)
                sc_cc = np.array([c_map.get(c, -1) for c in sc_all["combination"]], dtype=int)
                ok_sc = (sc_rc >= 0) & (sc_cc >= 0)
                scr_d_mat[sc_rc[ok_sc], sc_cc[ok_sc]] = True

            rc_chunks: list[np.ndarray] = []
            cc_chunks: list[np.ndarray] = []
            po_chunks: list[np.ndarray] = []
            p_lookup = probs_by_pool[p]
            for rid_s in sorted(picked_by_dp[d][p]):
                p_dict = p_lookup.get(rid_s)
                if not p_dict:
                    continue
                rc_i = rid_to_code.get(rid_s, -1)
                if rc_i < 0:
                    continue
                c_idxs = np.array([c_map[c] for c in p_dict], dtype=int)
                p_vals = np.fromiter(p_dict.values(), dtype=float, count=len(p_dict))
                live_m = (~scr_d_mat[rc_i, c_idxs]) & np.isfinite(p_vals) & (p_vals > 0.0)
                if not live_m.any():
                    continue
                p_live = p_vals[live_m]
                p_sum = float(p_live.sum())
                if p_sum <= 0.0:
                    continue
                c_live = c_idxs[live_m]
                # Require at least one priced live combination on this race's board
                if not np.isfinite(odds_d_mat[rc_i, c_live]).any():
                    continue
                rc_chunks.append(np.full(len(c_live), rc_i, dtype=int))
                cc_chunks.append(c_live)
                po_chunks.append(p_live / p_sum)

            if not rc_chunks:
                data_out[d][p] = pd.DataFrame(columns=cols_schema)
                continue

            all_rc = np.concatenate(rc_chunks)
            all_cc = np.concatenate(cc_chunks)
            all_po = np.concatenate(po_chunks)
            divs = div_mats[p][all_rc, all_cc]

            data_out[d][p] = pd.DataFrame(
                {
                    "race_id": all_rids[all_rc],
                    "race_date": r_dates_arr[all_rc],
                    "quarter": r_quarters_arr[all_rc],
                    "meeting_id": r_meetings_arr[all_rc],
                    "class_tier": r_tiers_arr[all_rc],
                    "pool": np.full(len(all_rc), p, dtype=object),
                    "combination": c_arr[all_cc],
                    "odds_d": odds_d_mat[all_rc, all_cc],
                    "final_odds": final_mats[p][all_rc, all_cc],
                    "p_order": all_po,
                    "pool_yen": pool_yen_arrs[p][all_rc],
                    "hit": np.isfinite(divs) & (divs > 0.0),
                    "dividend": divs,
                    "starter": starter_mats[p][all_rc, all_cc],
                    "refunded": ref_mats[p][all_rc, all_cc],
                    "is_jump": r_jumps_arr[all_rc],
                }
            )
    return data_out


def render_report(
    result: ee.ExoticsStudyResult,
    spec: Mapping[str, Any],
    counts: Mapping[str, Any],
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
        f"# Exacta, Trio & Bracket Quinella pool-blended capacity study (Japan, #{ee.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Evaluates FORECAST (Exacta / "
        "馬単, 0.75 payout rate), TRIO (Trio / 三連複, 0.75 payout rate), and BRACKET_QUINELLA "
        "(枠連, 0.775 payout rate) at BET (primary) and T-3 across 21 scored quarters, applying "
        "prior-quarter OOF pool-blend alpha, empirical-Bayes payout drift kappa_b, conservative "
        "25th-percentile pool depth V_hat, and own-stake price impact at ¥100 and ¥1,000 flat "
        "stakes. TIERCE (Trifecta / 三連単) has no historical pre-off boards in Team-Nave or "
        "JRA-VAN 0B41/0B42. Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Family multiple-testing control (Hansen's SPA & Romano-Wolf StepM vs break-even)",
        "",
        markdown_table(spa_row),
        "",
        "## Paired multi-class winner log-loss gain (all scored quarters)",
        "",
        markdown_table(result.logloss),
        "",
        "## Capacity-adjusted money rows across pools, modes, stakes & margins (per ¥100)",
        "",
        markdown_table(result.returns),
        "",
        "## Zero-impact (pre-stake) diagnostic rows",
        "",
        markdown_table(result.no_impact_diagnostic),
        "",
        "## Data",
        "",
        markdown_table([{"decision": d, **v} for d, v in counts.items()]),
        "",
        "## OOF blend alpha fits by quarter",
        "",
        markdown_table(result.alphas),
        "",
        "## OOF 25th-percentile pool-depth V_hat (yen) by quarter & class tier",
        "",
        markdown_table(result.depths),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str, git_sha: str, builds: dict[str, str], spec: Mapping[str, Any]
) -> list[RunRecord]:
    scored_qs = list(spec.get("scored_quarters") or spec["quarters"][1:])
    fold_scheme = (
        f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}"
        if scored_qs
        else "expanding_quarterly"
    )
    return [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=str(spec["family_id"]),
            variant=ee.variant_name(str(pool), str(mode), float(cs), float(m), str(d)),
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=tuple(SOURCES),
            fold_scheme=fold_scheme,
            components={"model": "exacta_exotics_blend", "pool": str(pool), "mode": str(mode)},
            params=ee.record_params(
                spec,
                decision=str(d),
                pool=str(pool),
                mode=str(mode),
                capacity_stake=float(cs),
                margin=float(m),
            ),
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for d in spec["decisions"]
        for pool in spec["pools"]
        for mode in spec["selection_modes"]
        for cs in spec["capacity_stakes"]
        for m in spec["margins"]
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    ordering_model_dir: Path | None = None,
    pl_family_id: str = "japan-gbm-blend-pl-v1",
    pl_ordering: str | None = None,
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, dict[str, pd.DataFrame]]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec(pl_family_id=pl_family_id, pl_ordering=pl_ordering) if spec is None else spec
    fam_id = str(spec["family_id"])
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(fam_id, spec)
    say = log or (lambda _m: None)
    builds = _frame_builds(spec, registry=registry) if load is None else {}
    ref = spec.get("pl_ordering_ref") or {}
    eff_fam = str(ref.get("family_id") or pl_family_id)
    resolved_ordering = pl_ordering or "chosen"
    try:
        if load is None:
            req_ord = ref.get("ordering")
            resolved_ordering = (
                str(req_ord)
                if req_ord not in (None, "chosen")
                else resolve_chosen_ordering(eff_fam, registry=registry)
            )
            model_root = (
                paths.data_dir() / "features" / "japan" / "models" / "gbm_softmax"
                if ordering_model_dir is None
                else Path(ordering_model_dir)
            )
            data = _load_all_decisions(
                spec,
                model_root=model_root,
                pl_family_id=eff_fam,
                pl_ordering=resolved_ordering,
                registry=registry,
                log=log,
            )
        else:
            data = load(spec)
        counts = {
            d: {f"{str(p).lower()}_rows": len(data[d][p]) for p in spec["pools"]}
            | {
                f"{str(p).lower()}_races": int(data[d][p]["race_id"].nunique())
                for p in spec["pools"]
            }
            for d in spec["decisions"]
        }
        say(f"[#1345] exotic frames: {json.dumps(counts, sort_keys=True)}")
        result = ee.score_study(
            data,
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
        "ordering": f"`{eff_fam}` (`{resolved_ordering}`)",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "exacta-exotics"
    stem = f"{fam_id}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, counts, about), sources=SOURCES
    )
    result.logloss.to_parquet(folder / f"{stem}-logloss.parquet", index=False)
    result.alphas.to_parquet(folder / f"{stem}-alphas.parquet", index=False)
    result.depths.to_parquet(folder / f"{stem}-depths.parquet", index=False)
    result.returns.to_parquet(folder / f"{stem}-returns.parquet", index=False)
    result.no_impact_diagnostic.to_parquet(folder / f"{stem}-no-impact.parquet", index=False)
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
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def exacta_exotics_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    ordering_model_dir: Annotated[
        Path | None,
        typer.Option("--ordering-model-dir", help="Root dir of exported #1307 ordering parquets."),
    ] = None,
    pl_family_id: Annotated[
        str, typer.Option("--pl-family-id", help="Upstream #1307 family id.")
    ] = "japan-gbm-blend-pl-v1",
    pl_ordering: Annotated[
        str | None,
        typer.Option(
            "--pl-ordering",
            help="Optional upstream #1307 ordering; defaults to best top-3 ordering at runtime.",
        ),
    ] = None,
) -> None:
    """Run #1345: Exacta, Trio and Bracket Quinella pool-blended ordering & capacity study."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        ordering_model_dir=ordering_model_dir,
        pl_family_id=pl_family_id,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": ee.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
