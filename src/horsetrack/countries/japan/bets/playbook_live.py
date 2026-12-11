"""Read-only live Saturday 3-venue T-3 and BET playbook scorer and hash-chained shadow log (#1372).

Scores live JRA races across all active venues on the causal two-pass clock from the frozen
`live/2026-12-12-playbook` bundle (`#1371`), live `odds_log` snapshots, completed earlier same-day
race results (strictly causal `post_utc + 30 min <= cutoff`), and exact per-race
`takeout.race_takeout` payout boosts:
- Pass 1 (`T-3`): `WIN` (up to `2x`) and `BRACKET_QUINELLA` (up to `2x`) from boards with
  `timestamp <= min(as_of_utc, post_utc - 180s)` and within `max_board_age_s`.
- Pass 2 (`BET`): `PLACE` (up to `1x`) and `QUINELLA` (up to `1x`) from boards with
  `timestamp <= min(as_of_utc, post_utc - 66s)` and within `max_board_age_s`, conditioned on locked
  `T-3` slips via `Sigma_race + Omega_ep` covariance without mutating or re-emitting them.
- `WIDE`/`QUINELLA_PLACE`, `TRIO`, `FORECAST`, and `TIERCE` are strictly excluded and fail closed.

Emitted shadow slips are appended idempotently to a tamper-evident hash-chained JSONL log at
`$HORSETRACK_DATA_DIR/shadow/playbook/<YYYY-MM-DD>.jsonl`, refusing any path inside the repository
(`LicensedOutputInRepo`, D21). Strictly read-only with respect to `betting.yaml` and `pat.py` (D19).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside
from horsetrack.core.pricing import floor_bound
from horsetrack.countries.japan import odds_log, takeout
from horsetrack.countries.japan.board import shadow_feed, snapshot
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import place_money as pm
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import wide_quinella as wq
from horsetrack.countries.japan.studies.race_selectivity_run import _classify_tier

log = logging.getLogger(__name__)

UTC = timezone.utc
JST = timezone(timedelta(hours=9))

DEFAULT_BUNDLE_NAME = "2026-12-12-playbook"
LOCKED_POOLS: tuple[str, ...] = ds2.LOCKED_POOLS
LOCKED_POOL_SET: frozenset[str] = frozenset(LOCKED_POOLS)
T3_PASS_POOLS: tuple[str, ...] = ds2.T3_PASS_POOLS
BET_PASS_POOLS: tuple[str, ...] = ds2.BET_PASS_POOLS

PASS_HORIZONS: dict[str, tuple[tuple[str, ...], float]] = {
    "T-3": (T3_PASS_POOLS, 180.0),
    "BET": (BET_PASS_POOLS, 66.0),
}

POLICY_ALIASES: dict[str, tuple[str, str]] = {
    "aggressive": ("aggressive", ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE),
    ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE: ("aggressive", ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE),
    "moderate": ("moderate", ds2.POLICY_CONCAVE_KELLY_MODERATE),
    ds2.POLICY_CONCAVE_KELLY_MODERATE: ("moderate", ds2.POLICY_CONCAVE_KELLY_MODERATE),
    "flat_1000": ("flat_1000", ds2.POLICY_FLAT_1000),
}

DEFAULT_POOL_BLEND_ALPHA = 0.40
DEFAULT_MAX_BOARD_AGE_S = 300.0
# Mirror dual_stage_order.{DEFAULT_BUFFER_MINUTES, DEFAULT_PRIOR_RACES_WEIGHT} locally
# so importing playbook_live / horsetrack.cli does not pull in lightgbm at import time.
DEFAULT_BUFFER_MINUTES = 30.0
DEFAULT_PRIOR_RACES_WEIGHT = 3.0
DEFAULT_POOL_DEPTH_FALLBACK: dict[str, float] = {
    "WIN": 180_000_000.0,
    "PLACE": 150_000_000.0,
    "BRACKET_QUINELLA": 35_000_000.0,
    "QUINELLA": 95_000_000.0,
}

ZERO_SHA = "0" * 64
_SHA_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SCRATCH_SET = frozenset(snapshot.SCRATCH_TEXTS)
_EXIT_ERROR = 2


class PlaybookLogTampered(ValueError):
    """The shadow playbook log failed hash-chain or format verification."""


@dataclass(frozen=True)
class PlaybookBundle:
    bundle_dir: Path
    live_spec: dict[str, Any]
    pool_depths_vhat: dict[str, dict[str, float]]
    meta_calibrators: dict[str, dict[str, Any]]
    ordering_manifests: dict[str, dict[str, Any]]
    manifest: dict[str, Any]


@dataclass(frozen=True)
class IntradayTrackBias:
    prior_races: int
    draw_bias: float
    front_bias: float


# ---------------------------------------------------------------------------------------------
# 1. Bundle loading & validation
# ---------------------------------------------------------------------------------------------


def default_bundle_dir() -> Path:
    """Default frozen live playbook bundle path under `$HORSETRACK_DATA_DIR`."""
    return paths.data_dir() / "features" / "japan" / "models" / "live" / DEFAULT_BUNDLE_NAME


def _read_json_required(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"playbook bundle file missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"playbook bundle JSON must be an object: {path}")
    return raw


def _validate_pool_names(pools: Any, *, where: str) -> None:
    if not isinstance(pools, (list, tuple)) or not pools:
        raise ValueError(f"{where} must name a non-empty list of locked pools")
    bad = sorted({str(p) for p in pools} - LOCKED_POOL_SET)
    if bad:
        raise ValueError(f"{where} contains disallowed pool(s) outside {LOCKED_POOLS}: {bad}")


def load_playbook_bundle(bundle_dir: Path | None = None) -> PlaybookBundle:
    """Load the frozen live playbook bundle and fail closed on missing files or disallowed pools."""
    resolved = default_bundle_dir() if bundle_dir is None else Path(bundle_dir)
    if not resolved.is_dir():
        raise FileNotFoundError(f"playbook bundle directory not found: {resolved}")

    live_spec = _read_json_required(resolved / "live-spec.json")
    _validate_pool_names(live_spec.get("pools"), where="live-spec.json pools")
    two_pass = live_spec.get("two_pass_clock")
    if isinstance(two_pass, Mapping):
        for dec_key, dec_pools in two_pass.items():
            _validate_pool_names(dec_pools, where=f"live-spec.json two_pass_clock[{dec_key!r}]")

    pool_depths_raw = _read_json_required(resolved / "pool_depths_vhat.json")
    pool_depths_vhat: dict[str, dict[str, float]] = {}
    for pool_name, tiers in pool_depths_raw.items():
        if str(pool_name) not in LOCKED_POOL_SET:
            raise ValueError(
                f"pool_depths_vhat.json contains disallowed pool {pool_name!r}; "
                f"expected subset of {LOCKED_POOLS}"
            )
        if isinstance(tiers, Mapping):
            pool_depths_vhat[str(pool_name)] = {str(k): float(v) for k, v in tiers.items()}

    manifest = _read_json_required(resolved / "manifest.json")
    meta_calibrators: dict[str, dict[str, Any]] = {}
    ordering_manifests: dict[str, dict[str, Any]] = {}
    for dec in ("T-3", "BET"):
        meta_dec = _read_json_required(resolved / dec / "regime_meta_calibrator.json")
        bad_meta = sorted(set(meta_dec) - LOCKED_POOL_SET)
        if bad_meta:
            raise ValueError(
                f"{dec}/regime_meta_calibrator.json contains disallowed pools: {bad_meta}"
            )
        meta_calibrators[dec] = meta_dec
        ordering_manifests[dec] = _read_json_required(
            resolved / dec / "dual_stage_ordering_manifest.json"
        )

    return PlaybookBundle(
        bundle_dir=resolved,
        live_spec=live_spec,
        pool_depths_vhat=pool_depths_vhat,
        meta_calibrators=meta_calibrators,
        ordering_manifests=ordering_manifests,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------------------------
# 2. Strictly causal intraday (venue, surface) track bias
# ---------------------------------------------------------------------------------------------


def _utc_dt(value: datetime | str) -> datetime:
    if isinstance(value, str):
        parsed = odds_log._instant(value)
        if parsed is None:
            raise ValueError(f"invalid ISO timestamp: {value!r}")
        return parsed
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _norm_surface(value: Any) -> str:
    s = "" if value is None else str(value).strip().lower()
    if "turf" in s or "芝" in s:
        return "turf"
    if "dirt" in s or "ダ" in s:
        return "dirt"
    return "other"


def _norm_day_str(value: date | datetime | str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()[:10]


def compute_intraday_track_bias(
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None,
    *,
    race_date: date | str,
    venue: str,
    surface: str,
    as_of_utc: datetime,
    buffer_minutes: float = DEFAULT_BUFFER_MINUTES,
    prior_races_weight: float = DEFAULT_PRIOR_RACES_WEIGHT,
) -> IntradayTrackBias:
    """Compute strictly causal same-day `(venue, surface)` rail (`draw_bias`) and front-runner
    (`front_bias`) bias using only completed races with `post_utc + buffer_minutes <= as_of_utc`."""
    target_surface = _norm_surface(surface)
    if completed_results is None or target_surface not in ("turf", "dirt"):
        return IntradayTrackBias(prior_races=0, draw_bias=0.0, front_bias=0.0)

    df = (
        completed_results
        if isinstance(completed_results, pd.DataFrame)
        else pd.DataFrame(list(completed_results))
    )
    if df.empty or "race_id" not in df.columns:
        return IntradayTrackBias(prior_races=0, draw_bias=0.0, front_bias=0.0)

    target_day = _norm_day_str(race_date)
    target_venue = str(venue).strip().upper()
    as_of = _utc_dt(as_of_utc)
    buf = timedelta(minutes=float(buffer_minutes))
    w_prior = max(float(prior_races_weight), 1e-6)

    m_elig = 0
    s_draw = 0.0
    s_front = 0.0

    for _rid, grp in df.groupby(df["race_id"].astype(str), sort=False):
        if len(grp) < 2:
            continue
        r_day = (
            _norm_day_str(grp["race_date"].iloc[0])
            if "race_date" in grp.columns
            else str(_rid).split(":")[1]
            if str(_rid).count(":") >= 3
            else ""
        )
        if r_day != target_day:
            continue

        r_venue = (
            str(grp["venue"].iloc[0]).strip().upper()
            if "venue" in grp.columns
            else str(_rid).split(":")[2].strip().upper()
            if str(_rid).count(":") >= 3
            else ""
        )
        if r_venue != target_venue:
            continue

        r_surf = _norm_surface(grp["surface"].iloc[0]) if "surface" in grp.columns else "other"
        if r_surf != target_surface:
            continue

        if "completed" in grp.columns:
            comp_vals = grp["completed"].fillna(False).to_numpy(dtype=bool)
            if not bool(np.all(comp_vals)):
                continue

        if "post_utc" not in grp.columns:
            continue
        post_raw = grp["post_utc"].iloc[0]
        post_dt = (
            _utc_dt(post_raw) if isinstance(post_raw, datetime) else odds_log._instant(post_raw)
        )
        if post_dt is None or (post_dt + buf) > as_of:
            continue

        n = len(grp)
        if "draw_rel" in grp.columns:
            d_rel = pd.to_numeric(grp["draw_rel"], errors="coerce").to_numpy(dtype=float)
        else:
            draw_col = "draw" if "draw" in grp.columns else "horse_no"
            if draw_col in grp.columns:
                dr = pd.to_numeric(grp[draw_col], errors="coerce").to_numpy(dtype=float)
                fs = (
                    np.maximum(
                        2.0,
                        pd.to_numeric(grp["field_size"], errors="coerce")
                        .fillna(float(n))
                        .to_numpy(dtype=float),
                    )
                    if "field_size" in grp.columns
                    else np.full(n, max(2.0, float(n)), dtype=float)
                )
                d_rel = (dr - 1.0) / (fs - 1.0)
            else:
                d_rel = np.full(n, 0.5, dtype=float)
        d_rel = np.clip(np.where(np.isfinite(d_rel), d_rel, 0.5), 0.0, 1.0)

        early = (
            pd.to_numeric(grp["style_early_pct"], errors="coerce").to_numpy(dtype=float)
            if "style_early_pct" in grp.columns
            else np.full(n, 0.5, dtype=float)
        )
        early = np.clip(np.where(np.isfinite(early), early, 0.5), 0.0, 1.0)

        zi = 0.5 - d_rel
        zi = zi - float(np.mean(zi))
        zf = early - float(np.mean(early))

        if "q" in grp.columns:
            q_raw = pd.to_numeric(grp["q"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        elif "odds_d" in grp.columns:
            od = pd.to_numeric(grp["odds_d"], errors="coerce").to_numpy(dtype=float)
            q_raw = np.where(np.isfinite(od) & (od > 0.0), 1.0 / od, 0.0)
        elif "win_odds" in grp.columns:
            od = pd.to_numeric(grp["win_odds"], errors="coerce").to_numpy(dtype=float)
            q_raw = np.where(np.isfinite(od) & (od > 0.0), 1.0 / od, 0.0)
        else:
            q_raw = np.ones(n, dtype=float)
        q_raw = np.maximum(q_raw, 0.0)
        q_sum = float(q_raw.sum())
        q_r = (q_raw / q_sum) if q_sum > 0.0 else np.full(n, 1.0 / float(n), dtype=float)

        fin_col = (
            "finish_pos"
            if "finish_pos" in grp.columns
            else ("finish" if "finish" in grp.columns else None)
        )
        fin = (
            pd.to_numeric(grp[fin_col], errors="coerce").to_numpy(dtype=float)
            if fin_col is not None
            else np.full(n, np.nan, dtype=float)
        )
        won = (
            grp["won"].fillna(False).to_numpy(dtype=bool)
            if "won" in grp.columns
            else np.zeros(n, dtype=bool)
        )
        w_r = won | (fin == 1.0)
        w_cnt = float(w_r.sum())
        if w_cnt <= 0.0:
            continue

        y_win = w_r.astype(float) / w_cnt
        t2_r = np.isfinite(fin) & (fin <= 2.0)
        t2_cnt = float(t2_r.sum())
        y_t2 = (t2_r.astype(float) / t2_cnt) if t2_cnt > 0.0 else y_win
        y_comp = 0.65 * y_win + 0.35 * y_t2
        exc = y_comp - q_r

        m_elig += 1
        s_draw += float(np.sum(exc * zi))
        s_front += float(np.sum(exc * zf))

    if m_elig == 0:
        return IntradayTrackBias(prior_races=0, draw_bias=0.0, front_bias=0.0)
    return IntradayTrackBias(
        prior_races=m_elig,
        draw_bias=s_draw / (float(m_elig) + w_prior),
        front_bias=s_front / (float(m_elig) + w_prior),
    )


_POST_TIME_LOCAL_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")
_SCORE_UTILITY_COLS = ("u", "score", "utility", "log_p")
_SCORE_PROB_COLS = ("p_1", "p_win", "prob", "p")
_RESULT_ROW_KEYS = frozenset({"finish_pos", "finish", "won", "horse_no", "draw"})


def _parse_post_time_local_utc(race_date: date, value: Any) -> datetime | None:
    if value is None:
        return None
    m = _POST_TIME_LOCAL_RE.match(str(value))
    if m is None:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return datetime(
        race_date.year, race_date.month, race_date.day, hh, mm, ss, tzinfo=JST
    ).astimezone(UTC)


def _first_corner_early_pct(running_positions: Any, field_size: float) -> float:
    if running_positions is None:
        return 0.5
    pos_list: list[float] = []
    if isinstance(running_positions, (list, tuple, np.ndarray)):
        for item in running_positions:
            try:
                val = float(item)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val) and val >= 1.0:
                pos_list.append(val)
    if not pos_list:
        return 0.5
    c1 = pos_list[0]
    denom = max(float(field_size) - 1.0, 1.0)
    return float(np.clip(1.0 - (c1 - 1.0) / denom, 0.0, 1.0))


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _read_results_file_raw(path: Path) -> pd.DataFrame | None:
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".parquet":
        return pd.read_parquet(path)
    if suffixes[-2:] == [".jsonl", ".gz"] or (suffixes and suffixes[-1] == ".jsonl"):
        rows = _read_jsonl_objects(path)
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    if suffixes and suffixes[-1] == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            dict_rows = [r for r in raw if isinstance(r, Mapping)]
            return pd.DataFrame(dict_rows) if dict_rows else pd.DataFrame()
        if isinstance(raw, Mapping):
            # Ignore odds_log publication-timestamp sidecars (e.g. <VENUE>.results.json)
            if "published_utc" in raw and not any(k in raw for k in ("rows", "results", "race_id")):
                return None
            for container_key in ("rows", "results"):
                val = raw.get(container_key)
                if isinstance(val, list):
                    dict_rows = [r for r in val if isinstance(r, Mapping)]
                    return pd.DataFrame(dict_rows) if dict_rows else pd.DataFrame()
            if "race_id" in raw and (_RESULT_ROW_KEYS & set(raw)):
                return pd.DataFrame([dict(raw)])
            # Mapping of race_id -> list[runner_row]
            expanded: list[dict[str, Any]] = []
            for key, val in raw.items():
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, Mapping):
                            row = dict(item)
                            row.setdefault("race_id", str(key))
                            expanded.append(row)
            if expanded:
                return pd.DataFrame(expanded)
            return None
        return None
    raise ValueError(f"unsupported results file format: {path}")


def _normalize_completed_results_frame(
    df: pd.DataFrame,
    *,
    race_date: date | None = None,
    posts_by_race: Mapping[str, datetime] | None = None,
    cards_by_race: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    if df.empty or "race_id" not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    work["race_id"] = work["race_id"].astype(str)

    if "is_scratched" in work.columns:
        scr = work["is_scratched"].fillna(False).astype(bool)
        work = work.loc[~scr].copy()
        if work.empty:
            return pd.DataFrame()

    if "race_date" not in work.columns:
        work["race_date"] = work["race_id"].map(
            lambda rid: rid.split(":")[1] if rid.count(":") >= 3 else ""
        )
    else:
        work["race_date"] = work["race_date"].map(_norm_day_str)

    if race_date is not None:
        target_day = race_date.isoformat()
        work = work.loc[work["race_date"] == target_day].copy()
        if work.empty:
            return pd.DataFrame()

    if "venue" not in work.columns:
        work["venue"] = work["race_id"].map(
            lambda rid: rid.split(":")[2].upper() if rid.count(":") >= 3 else ""
        )

    if cards_by_race:
        if "surface" not in work.columns:
            work["surface"] = work["race_id"].map(
                lambda rid: str((cards_by_race.get(rid) or {}).get("surface") or "")
            )
        else:
            missing_surf = work["surface"].isna() | (work["surface"].astype(str).str.strip() == "")
            if missing_surf.any():
                work.loc[missing_surf, "surface"] = work.loc[missing_surf, "race_id"].map(
                    lambda rid: str((cards_by_race.get(rid) or {}).get("surface") or "")
                )

    if "post_utc" not in work.columns:
        work["post_utc"] = None
    missing_post = work["post_utc"].isna() | (work["post_utc"].astype(str).str.strip() == "")
    if missing_post.any():
        if posts_by_race:
            filled = work.loc[missing_post, "race_id"].map(
                lambda rid: (
                    posts_by_race[rid].astimezone(UTC).isoformat() if rid in posts_by_race else None
                )
            )
            work.loc[missing_post, "post_utc"] = filled
            missing_post = work["post_utc"].isna() | (
                work["post_utc"].astype(str).str.strip() == ""
            )
        if missing_post.any() and "post_time_local" in work.columns:
            for idx in work.index[missing_post]:
                r_day_s = str(work.at[idx, "race_date"])
                try:
                    d_obj = date.fromisoformat(r_day_s)
                except ValueError:
                    continue
                pt = _parse_post_time_local_utc(d_obj, work.at[idx, "post_time_local"])
                if pt is not None:
                    work.at[idx, "post_utc"] = pt.isoformat()

    if "odds_d" not in work.columns and "win_odds" in work.columns:
        work["odds_d"] = pd.to_numeric(work["win_odds"], errors="coerce")

    return work.reset_index(drop=True)


def load_completed_results(
    path: Path | str,
    *,
    race_date: date | None = None,
    posts_by_race: Mapping[str, datetime] | None = None,
    cards_by_race: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Load same-day completed race results from JSON, JSONL(.gz), or Parquet."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"completed results file not found: {resolved}")
    raw_df = _read_results_file_raw(resolved)
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    return _normalize_completed_results_frame(
        raw_df, race_date=race_date, posts_by_race=posts_by_race, cards_by_race=cards_by_race
    )


def _load_store_same_day_results(
    race_date: date,
    *,
    posts_by_race: Mapping[str, datetime] | None = None,
) -> pd.DataFrame | None:
    """Load same-day completed JRA results from `$HORSETRACK_DATA_DIR/processed/{jravan,jra}`
    using `read_store_table` (preserving D14 holdout exclusion)."""
    from horsetrack.countries.japan.models.v0.store import read_store_table

    for source in ("jravan", "jra"):
        try:
            proc_dir = paths.processed_dir(source)
        except (paths.DataDirNotSet, paths.DataDirInsideRepo):
            return None
        races_path = proc_dir / "races.parquet"
        runners_path = proc_dir / "runners.parquet"
        if not (races_path.is_file() and runners_path.is_file()):
            continue
        try:
            races_tbl = read_store_table(
                "races",
                columns=[
                    "race_id",
                    "race_date",
                    "venue",
                    "surface",
                    "post_time_local",
                    "field_size",
                    "status",
                ],
                start=race_date,
                end=race_date,
                touches_price=False,
                source=source,
            )
            if races_tbl.num_rows == 0:
                continue
            runners_tbl = read_store_table(
                "runners",
                columns=[
                    "race_id",
                    "race_date",
                    "venue",
                    "horse_no",
                    "draw",
                    "finish_pos",
                    "win_odds",
                    "is_scratched",
                    "running_positions",
                ],
                start=race_date,
                end=race_date,
                touches_price=False,
                source=source,
            )
            if runners_tbl.num_rows == 0:
                continue
        except (FileNotFoundError, KeyError, ValueError, OSError):
            continue

        races_df = races_tbl.to_pandas()
        runners_df = runners_tbl.to_pandas()
        races_df["race_id"] = races_df["race_id"].astype(str)
        runners_df["race_id"] = runners_df["race_id"].astype(str)
        if "status" in races_df.columns:
            bad_status = (
                races_df["status"]
                .fillna("")
                .astype(str)
                .str.lower()
                .isin({"abandoned", "cancelled"})
            )
            races_df = races_df.loc[~bad_status].copy()
        if races_df.empty:
            continue

        merged = runners_df.merge(
            races_df[["race_id", "surface", "post_time_local", "field_size"]],
            on="race_id",
            how="inner",
        )
        if merged.empty:
            continue
        if "is_scratched" in merged.columns:
            merged = merged.loc[~merged["is_scratched"].fillna(False).astype(bool)].copy()
        if merged.empty:
            continue

        fin = pd.to_numeric(merged["finish_pos"], errors="coerce")
        winner_rids = set(merged.loc[fin == 1.0, "race_id"].astype(str))
        if not winner_rids:
            continue
        merged = merged.loc[merged["race_id"].isin(winner_rids)].copy()
        merged["completed"] = True
        merged["odds_d"] = pd.to_numeric(merged["win_odds"], errors="coerce")
        fs_series = pd.to_numeric(merged["field_size"], errors="coerce").fillna(8.0)
        merged["style_early_pct"] = [
            _first_corner_early_pct(rp, fs)
            for rp, fs in zip(merged["running_positions"], fs_series, strict=True)
        ]
        norm = _normalize_completed_results_frame(
            merged, race_date=race_date, posts_by_race=posts_by_race
        )
        if not norm.empty:
            return norm
    return None


def _resolve_completed_results(
    race_date: date,
    *,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    results_path: Path | str | None = None,
    day_dir: Path | None = None,
    venues: Sequence[str] | None = None,
    posts_by_race: Mapping[str, datetime] | None = None,
    cards_by_race: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame | Sequence[Mapping[str, Any]] | None:
    """Resolve same-day completed results from explicit argument, explicit file path,
    `day_dir` live results files, or the processed JRA-VAN/JRA store."""
    if completed_results is not None:
        return completed_results
    if results_path is not None:
        return load_completed_results(
            results_path,
            race_date=race_date,
            posts_by_race=posts_by_race,
            cards_by_race=cards_by_race,
        )

    parts: list[pd.DataFrame] = []
    if day_dir is not None and day_dir.is_dir():
        candidates: list[Path] = []
        for stem in ("results", "completed_results"):
            for ext in (".parquet", ".jsonl", ".jsonl.gz", ".json"):
                p = day_dir / f"{stem}{ext}"
                if p.is_file():
                    candidates.append(p)
        venue_list = (
            [str(v).strip().upper() for v in venues if str(v).strip()]
            if venues is not None
            else sorted(
                {
                    p.name.split(".", 1)[0].upper()
                    for p in day_dir.glob("*.results.*")
                    if p.is_file()
                }
            )
        )
        for v in venue_list:
            for ext in (".parquet", ".jsonl", ".jsonl.gz", ".json"):
                p = day_dir / f"{v}.results{ext}"
                if p.is_file():
                    candidates.append(p)
        seen_paths: set[Path] = set()
        for cand in candidates:
            if cand in seen_paths:
                continue
            seen_paths.add(cand)
            try:
                raw_df = _read_results_file_raw(cand)
            except (ValueError, OSError):
                log.warning("ignoring unreadable live results file %s", cand)
                continue
            if raw_df is not None and not raw_df.empty:
                norm = _normalize_completed_results_frame(
                    raw_df,
                    race_date=race_date,
                    posts_by_race=posts_by_race,
                    cards_by_race=cards_by_race,
                )
                if not norm.empty:
                    parts.append(norm)

    if parts:
        combined = pd.concat(parts, ignore_index=True)
        if "horse_no" in combined.columns:
            combined = combined.drop_duplicates(subset=["race_id", "horse_no"], keep="last")
        return combined.reset_index(drop=True)

    return _load_store_same_day_results(race_date, posts_by_race=posts_by_race)


# ---------------------------------------------------------------------------------------------
# 3. Live board parsing, meta-calibration & two-pass race scoring
# ---------------------------------------------------------------------------------------------


def _validate_policy_and_cap(policy: str, max_stake_yen: int) -> tuple[str, str, int]:
    key = str(policy).strip()
    if key not in POLICY_ALIASES:
        raise ValueError(
            f"unknown staking policy {policy!r}; "
            "expected one of ('aggressive', 'moderate', 'flat_1000')"
        )
    if (
        not isinstance(max_stake_yen, int)
        or isinstance(max_stake_yen, bool)
        or max_stake_yen < ds2.MIN_STAKE_YEN
        or max_stake_yen % ds2.STAKE_STEP_YEN != 0
    ):
        raise ValueError(
            f"max_stake_yen must be an integer multiple of ¥{ds2.STAKE_STEP_YEN} "
            f">= ¥{ds2.MIN_STAKE_YEN}, got {max_stake_yen!r}"
        )
    user_pol, ds2_pol = POLICY_ALIASES[key]
    return user_pol, ds2_pol, int(max_stake_yen)


def _validate_kappa_lcb(kappa_lcb: float | None) -> float | None:
    if kappa_lcb is None:
        return None
    if isinstance(kappa_lcb, bool):
        raise ValueError(f"kappa_lcb must be a finite float >= 0.0, got {kappa_lcb!r}")
    val = float(kappa_lcb)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"kappa_lcb must be a finite float >= 0.0, got {kappa_lcb!r}")
    return val


def _parse_race_id_parts(race_id: str) -> tuple[str, str, int]:
    parts = str(race_id).split(":")
    if len(parts) != 4 or parts[0] != "jra":
        raise ValueError(f"invalid JRA race_id {race_id!r}; expected jra:YYYY-MM-DD:VENUE:NN")
    return parts[1], parts[2].upper(), int(parts[3])


def _row_timestamps(row: Mapping[str, Any]) -> tuple[datetime | None, datetime | None]:
    """Return `(avail_utc, board_ts_utc)` for a logged odds row."""
    fetched = odds_log._instant(row.get("fetched_utc"))
    snap = odds_log._instant(row.get("snapshot_utc"))
    src_upd = odds_log._instant(row.get("source_update_utc"))
    avail = fetched if fetched is not None else snap
    board_ts = src_upd if src_upd is not None else (snap if snap is not None else avail)
    return avail, board_ts


def _extract_live_boards(
    odds_rows: Iterable[Mapping[str, Any]],
    *,
    race_id: str,
    as_of_utc: datetime,
    cutoff_utc: datetime,
    max_board_age_s: float | None,
) -> tuple[
    dict[str, dict[str, tuple[float, float | None, datetime]]],
    frozenset[int],
    dict[str, datetime],
]:
    """Extract latest locked-pool prices for `race_id` with `avail <= as_of_utc` and
    `board_ts <= cutoff_utc`, enforcing `max_board_age_s` freshness relative to `cutoff_utc`."""
    best: dict[tuple[str, str], tuple[datetime, datetime, Mapping[str, Any]]] = {}
    for row in odds_rows:
        if str(row.get("race_id") or "") != race_id:
            continue
        pool = str(row.get("pool") or "")
        if pool not in LOCKED_POOL_SET:
            continue
        comb = row.get("combination")
        if comb is None or comb == odds_log.POOL_TOTAL:
            continue
        avail, board_ts = _row_timestamps(row)
        if avail is None or board_ts is None:
            continue
        if avail > as_of_utc or board_ts > cutoff_utc:
            continue
        key = (pool, str(comb).strip())
        prev = best.get(key)
        if prev is None or (board_ts, avail) >= (prev[0], prev[1]):
            best[key] = (board_ts, avail, row)

    boards: dict[str, dict[str, tuple[float, float | None, datetime]]] = {
        p: {} for p in LOCKED_POOLS
    }
    scratched: set[int] = set()
    pool_latest_ts: dict[str, datetime] = {}

    for (pool, comb), (board_ts, _avail, row) in best.items():
        if max_board_age_s is not None:
            age_s = (cutoff_utc - board_ts).total_seconds()
            if age_s > float(max_board_age_s) + 1e-9:
                continue
        status_raw = str(row.get("status_raw") or "").strip()
        if status_raw in _SCRATCH_SET:
            if pool in ("WIN", "PLACE"):
                try:
                    scratched.add(int(comb))
                except ValueError:
                    pass
            continue
        raw_odds = row.get("odds")
        try:
            odds_f = float(raw_odds)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if not np.isfinite(odds_f) or odds_f <= 0.0:
            continue
        hi_f: float | None = None
        if row.get("odds_hi") is not None:
            try:
                cand_hi = float(row["odds_hi"])
                if np.isfinite(cand_hi) and cand_hi > 0.0:
                    hi_f = cand_hi
            except (TypeError, ValueError):
                hi_f = None
        boards[pool][comb] = (odds_f, hi_f, board_ts)
        prev_ts = pool_latest_ts.get(pool)
        if prev_ts is None or board_ts > prev_ts:
            pool_latest_ts[pool] = board_ts

    # Drop scratched runners from WIN/PLACE and their QUINELLA pairs
    if scratched:
        for p_single in ("WIN", "PLACE"):
            for h in scratched:
                boards[p_single].pop(str(h), None)
        for comb_key in list(boards["QUINELLA"]):
            try:
                parts = [int(x) for x in comb_key.split(",")]
            except ValueError:
                continue
            if any(h in scratched for h in parts):
                boards["QUINELLA"].pop(comb_key, None)

    return boards, frozenset(scratched), pool_latest_ts


def _parse_pair_key(comb: str, *, allow_equal: bool) -> tuple[int, int] | None:
    parts = [p.strip() for p in comb.split(",")]
    if len(parts) != 2:
        return None
    try:
        a, b = sorted((int(parts[0]), int(parts[1])))
    except ValueError:
        return None
    if a < 1 or (not allow_equal and a == b):
        return None
    return a, b


def _blend_single_winner_probs(
    p_order: Mapping[str, float],
    odds_map: Mapping[str, float],
    *,
    alpha: float,
) -> dict[str, tuple[float, float, float]]:
    """Log-linear softmax blend of pool implied `q_pool` and ordering `p_order`."""
    keys = [
        k
        for k, o in odds_map.items()
        if k in p_order and np.isfinite(o) and o > 0.0 and p_order[k] > 0.0
    ]
    if not keys:
        return {}
    inv = np.array([1.0 / float(odds_map[k]) for k in keys], dtype=float)
    q_pool = inv / float(inv.sum())
    po = np.array([max(float(p_order[k]), 1e-12) for k in keys], dtype=float)
    po = po / float(po.sum())
    a = float(np.clip(alpha, 0.0, 1.0))
    logp = a * np.log(np.clip(q_pool, 1e-12, 1.0)) + (1.0 - a) * np.log(np.clip(po, 1e-12, 1.0))
    logp = logp - float(np.max(logp))
    pb = np.exp(logp)
    pb = pb / float(pb.sum())
    return {k: (float(pb[i]), float(q_pool[i]), float(odds_map[k])) for i, k in enumerate(keys)}


def _evaluate_frozen_meta_calibrator(
    pool_df: pd.DataFrame,
    *,
    pool: str,
    meta_entry: Mapping[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate frozen 2D smooth-monotone meta-calibrator weights on live candidate rows."""
    n = len(pool_df)
    if n == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    base_rate = float(lft.POOL_RATES[pool])
    if not meta_entry or not bool(meta_entry.get("fitted", False)):
        return np.full(n, base_rate, dtype=float), np.full(n, 0.25, dtype=float)

    work = rmc._prepare_causal_columns(pool_df)
    arch = str(meta_entry.get("architecture", rmc.ARCH_CONT_2D_FULL_0AB))
    cont_cols = tuple(str(c) for c in meta_entry.get("cont_cols", ()))
    cont_stats = rmc._ContDesignStats(
        cont_cols=cont_cols,
        means=np.asarray(meta_entry.get("cont_means", [0.0] * len(cont_cols)), dtype=float),
        stds=np.asarray(meta_entry.get("cont_stds", [1.0] * len(cont_cols)), dtype=float),
        active=np.asarray(meta_entry.get("cont_active", [False] * len(cont_cols)), dtype=bool),
    )
    x_cur, _, _, _ = rmc._build_2d_design(work, architecture=arch, pool=pool, cont_stats=cont_stats)
    theta = np.asarray(meta_entry["theta"], dtype=float)
    if x_cur.shape[1] != len(theta):
        raise ValueError(
            f"meta-calibrator design dim mismatch for {pool}: {x_cur.shape[1]} != {len(theta)}"
        )

    ev_raw_cur = work["ev_raw"].to_numpy(dtype=float)
    ev_pred = x_cur @ theta
    ev_out = np.where(
        np.isfinite(ev_raw_cur),
        np.clip(ev_pred, rmc.MIN_EV_POST, rmc.MAX_EV_POST),
        np.nan,
    )

    if "h_inv" in meta_entry and meta_entry["h_inv"] is not None:
        h_inv = np.asarray(meta_entry["h_inv"], dtype=float)
        lev = np.einsum("ij,jk,ik->i", x_cur, h_inv, x_cur)
    elif "h_inv_diag" in meta_entry and meta_entry["h_inv_diag"] is not None:
        h_diag = np.asarray(meta_entry["h_inv_diag"], dtype=float)
        lev = np.sum(np.square(x_cur) * h_diag[None, :], axis=1)
    else:
        lev = np.full(n, 0.01, dtype=float)

    sigma_resid_sq = float(meta_entry.get("sigma_resid_sq", 0.25))
    sig_drift = np.clip(np.nan_to_num(work["sigma_drift"].to_numpy(dtype=float), nan=0.0), 0.0, 2.0)
    drift_var = np.square(sig_drift) if arch == rmc.ARCH_CONT_2D_FULL_0AB else np.zeros(n)
    se_out = np.sqrt(np.maximum(sigma_resid_sq * np.maximum(lev, 1e-8) + drift_var, 1e-6))
    return ev_out, se_out


def _lookup_vhat(bundle: PlaybookBundle, pool: str, class_tier: str) -> float:
    tbl = bundle.pool_depths_vhat.get(pool, {})
    val = tbl.get(class_tier) or tbl.get("default")
    if val is not None and np.isfinite(val) and float(val) > 0.0:
        return float(val)
    return float(DEFAULT_POOL_DEPTH_FALLBACK[pool])


def _race_payout_rate(
    race_id: str,
    pool: str,
    *,
    boost_calendar: takeout.BoostCalendar | None,
    race_class_raw: str | None,
) -> float:
    try:
        return takeout.race_takeout(
            race_id, pool, calendar=boost_calendar, race_class_raw=race_class_raw
        ).payout_rate
    except takeout.RaceConditionsNeeded:
        return takeout.race_takeout(
            race_id, pool, calendar=boost_calendar, race_class_raw=""
        ).payout_rate


def _resolve_runner_utilities(
    horse_nos: list[int],
    horse_ids: list[str],
    *,
    win_odds: Mapping[int, float],
    runner_scores: Mapping[int | str, float] | None,
) -> np.ndarray:
    n = len(horse_nos)
    if win_odds:
        inv = np.array(
            [
                1.0 / float(win_odds[h]) if h in win_odds and win_odds[h] > 0.0 else np.nan
                for h in horse_nos
            ],
            dtype=float,
        )
        ok = np.isfinite(inv) & (inv > 0.0)
        if ok.any():
            fill = float(np.min(inv[ok]))
            inv = np.where(ok, inv, fill)
            q_win = inv / float(inv.sum())
        else:
            q_win = np.full(n, 1.0 / float(n), dtype=float)
    else:
        q_win = np.full(n, 1.0 / float(n), dtype=float)

    u_mkt = np.log(np.clip(q_win, 1e-12, 1.0))
    u_mkt = u_mkt - float(np.mean(u_mkt))

    if runner_scores is None:
        return u_mkt

    u_raw = np.full(n, np.nan, dtype=float)
    for i, (h_no, h_id) in enumerate(zip(horse_nos, horse_ids, strict=True)):
        val: Any = None
        if h_no in runner_scores:
            val = runner_scores[h_no]
        elif str(h_no) in runner_scores:
            val = runner_scores[str(h_no)]
        elif h_id in runner_scores:
            val = runner_scores[h_id]
        if val is not None:
            fval = float(val)
            if np.isfinite(fval):
                u_raw[i] = fval

    fin = np.isfinite(u_raw)
    if not fin.any():
        return u_mkt
    if not fin.all():
        shift = float(np.mean(u_raw[fin]) - np.mean(u_mkt[fin]))
        u_raw = np.where(fin, u_raw, u_mkt + shift)
    return u_raw - float(np.mean(u_raw))


def _parse_score_records(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Parse tabular runner-score records into either flat `{race_id: {key: u}}` or
    horizon-keyed `{'T-3': ..., 'BET': ...}` mappings."""
    flat: dict[str, dict[int | str, float]] = {}
    by_horizon: dict[str, dict[str, dict[int | str, float]]] = {}

    for rec in rows:
        rid = rec.get("race_id")
        if rid is None or not str(rid).strip():
            continue
        rid_s = str(rid).strip()

        u_val: float | None = None
        for col in _SCORE_UTILITY_COLS:
            raw = rec.get(col)
            if raw is not None:
                try:
                    fval = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval):
                    u_val = fval
                    break
        if u_val is None:
            for col in _SCORE_PROB_COLS:
                raw = rec.get(col)
                if raw is not None:
                    try:
                        fval = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fval) and fval > 0.0:
                        u_val = math.log(max(fval, 1e-12))
                        break
        if u_val is None:
            continue

        horizon_raw = rec.get("pass_horizon") or rec.get("decision")
        horizon = str(horizon_raw).strip() if horizon_raw is not None else ""
        if horizon in PASS_HORIZONS:
            bucket = by_horizon.setdefault(horizon, {}).setdefault(rid_s, {})
        else:
            bucket = flat.setdefault(rid_s, {})

        h_no = rec.get("horse_no")
        if h_no is not None:
            try:
                h_int = int(h_no)
            except (TypeError, ValueError):
                h_int = 0
            if h_int >= 1:
                bucket[h_int] = u_val
                bucket[str(h_int)] = u_val
        h_id = rec.get("horse_id")
        if h_id is not None and str(h_id).strip():
            bucket[str(h_id).strip()] = u_val

    if by_horizon:
        out: dict[str, Any] = {dec: races for dec, races in by_horizon.items()}
        if flat:
            out["__default__"] = flat
        return out
    return flat


def _coerce_race_score_mapping(raw_map: Mapping[Any, Any]) -> dict[int | str, float]:
    out: dict[int | str, float] = {}
    for k, v in raw_map.items():
        u_val: float | None = None
        if isinstance(v, Mapping):
            for col in _SCORE_UTILITY_COLS:
                if v.get(col) is not None:
                    fval = float(v[col])
                    if math.isfinite(fval):
                        u_val = fval
                        break
            if u_val is None:
                for col in _SCORE_PROB_COLS:
                    if v.get(col) is not None:
                        fval = float(v[col])
                        if math.isfinite(fval) and fval > 0.0:
                            u_val = math.log(max(fval, 1e-12))
                            break
        else:
            try:
                fval = float(v)
            except (TypeError, ValueError):
                fval = math.nan
            if math.isfinite(fval):
                u_val = fval
        if u_val is None:
            continue
        k_str = str(k).strip()
        if k_str.isdigit():
            out[int(k_str)] = u_val
        out[k_str] = u_val
    return out


def load_runner_scores(path: Path | str) -> dict[str, Any]:
    """Load per-race runner ordering utilities/probabilities from JSON, JSONL(.gz), or Parquet."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"runner scores file not found: {resolved}")
    suffixes = [s.lower() for s in resolved.suffixes]
    if suffixes and suffixes[-1] == ".parquet":
        df = pd.read_parquet(resolved)
        return _parse_score_records(df.to_dict(orient="records"))
    if suffixes[-2:] == [".jsonl", ".gz"] or (suffixes and suffixes[-1] == ".jsonl"):
        return _parse_score_records(_read_jsonl_objects(resolved))
    if suffixes and suffixes[-1] == ".json":
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return _parse_score_records([r for r in raw if isinstance(r, Mapping)])
        if isinstance(raw, Mapping):
            for container_key in ("rows", "scores", "runners"):
                if isinstance(raw.get(container_key), list):
                    return _parse_score_records(
                        [r for r in raw[container_key] if isinstance(r, Mapping)]
                    )
            if raw and set(raw).issubset(set(PASS_HORIZONS) | {"__default__"}):
                nested: dict[str, dict[str, dict[int | str, float]]] = {}
                for dec, dec_map in raw.items():
                    if isinstance(dec_map, Mapping):
                        nested[str(dec)] = {
                            str(rid): _coerce_race_score_mapping(rmap)
                            for rid, rmap in dec_map.items()
                            if isinstance(rmap, Mapping)
                        }
                return nested
            return {
                str(rid): _coerce_race_score_mapping(rmap)
                for rid, rmap in raw.items()
                if isinstance(rmap, Mapping)
            }
        raise ValueError(f"unsupported runner scores JSON root in {resolved}")
    raise ValueError(f"unsupported runner scores file format: {resolved}")


def _merge_runner_scores_into(
    dest_by_dec: dict[str, dict[str, dict[int | str, float]]],
    dest_default: dict[str, dict[int | str, float]],
    loaded: Mapping[str, Any],
    *,
    forced_horizon: str | None = None,
) -> None:
    if forced_horizon in PASS_HORIZONS:
        sub = loaded.get(forced_horizon) if forced_horizon in loaded else loaded
        if isinstance(sub, Mapping):
            slot = dest_by_dec.setdefault(forced_horizon, {})
            for rid, rmap in sub.items():
                if str(rid) in PASS_HORIZONS or str(rid) == "__default__":
                    continue
                if isinstance(rmap, Mapping):
                    slot.setdefault(str(rid), dict(rmap))
        return
    if any(k in loaded for k in PASS_HORIZONS):
        for dec in PASS_HORIZONS:
            sub = loaded.get(dec)
            if isinstance(sub, Mapping):
                slot = dest_by_dec.setdefault(dec, {})
                for rid, rmap in sub.items():
                    if isinstance(rmap, Mapping):
                        slot.setdefault(str(rid), dict(rmap))
        if isinstance(loaded.get("__default__"), Mapping):
            for rid, rmap in loaded["__default__"].items():
                if isinstance(rmap, Mapping):
                    dest_default.setdefault(str(rid), dict(rmap))
    else:
        for rid, rmap in loaded.items():
            if isinstance(rmap, Mapping):
                dest_default.setdefault(str(rid), dict(rmap))


def _resolve_runner_scores(
    race_date: date,
    *,
    bundle: PlaybookBundle,
    day_dir: Path | None = None,
    runner_scores: Mapping[str, Any] | None = None,
    runner_scores_path: Path | str | None = None,
) -> Mapping[str, Any] | None:
    """Resolve per-race runner ordering utilities from explicit input, CLI path, `day_dir`,
    or bundle ordering artifacts."""
    if runner_scores is not None:
        return runner_scores
    if runner_scores_path is not None:
        return load_runner_scores(runner_scores_path)

    by_dec: dict[str, dict[str, dict[int | str, float]]] = {}
    default_map: dict[str, dict[int | str, float]] = {}
    day_str = race_date.isoformat()
    exts = (".parquet", ".json", ".jsonl", ".jsonl.gz")

    def _try_load(cand: Path, *, forced_horizon: str | None = None) -> None:
        if not cand.is_file():
            return
        try:
            loaded = load_runner_scores(cand)
        except (ValueError, OSError):
            log.warning("ignoring unreadable runner scores artifact %s", cand)
            return
        if loaded:
            _merge_runner_scores_into(by_dec, default_map, loaded, forced_horizon=forced_horizon)

    if day_dir is not None and day_dir.is_dir():
        for dec in ("T-3", "BET"):
            for ext in exts:
                _try_load(day_dir / f"runner_scores_{dec}{ext}", forced_horizon=dec)
        for ext in exts:
            _try_load(day_dir / f"runner_scores{ext}")

    bdir = bundle.bundle_dir
    for dec in ("T-3", "BET"):
        manifest_entry = bundle.ordering_manifests.get(dec, {})
        raw_ref = manifest_entry.get("runner_scores_path")
        if isinstance(raw_ref, str) and raw_ref.strip():
            ref_path = Path(raw_ref.strip())
            if not ref_path.is_absolute():
                ref_path = (
                    (bdir / dec / ref_path)
                    if (bdir / dec / ref_path).is_file()
                    else (bdir / ref_path)
                )
            _try_load(ref_path, forced_horizon=dec)
        dec_dir = bdir / dec
        if dec_dir.is_dir():
            for ext in exts:
                _try_load(dec_dir / f"runner_scores_{day_str}{ext}", forced_horizon=dec)
                _try_load(dec_dir / f"runner_scores{ext}", forced_horizon=dec)
            _try_load(dec_dir / "blend_3fam-predictions.parquet", forced_horizon=dec)
            for glob_cand in sorted(dec_dir.glob("runner_scores*.*"), reverse=True):
                if glob_cand.suffix.lower() in {".parquet", ".json", ".jsonl", ".gz"}:
                    _try_load(glob_cand, forced_horizon=dec)
    for ext in exts:
        _try_load(bdir / f"runner_scores_{day_str}{ext}")
        _try_load(bdir / f"runner_scores{ext}")

    if by_dec:
        out: dict[str, Any] = dict(by_dec)
        if default_map:
            out["__default__"] = default_map
        return out
    return default_map or None


def _lookup_race_runner_scores(
    scores_map: Mapping[str, Any] | None,
    race_id: str,
    pass_horizon: str,
) -> Mapping[int | str, float] | None:
    if not scores_map:
        return None
    if pass_horizon in scores_map and isinstance(scores_map[pass_horizon], Mapping):
        hit = scores_map[pass_horizon].get(race_id)
        if isinstance(hit, Mapping):
            return hit
    if "__default__" in scores_map and isinstance(scores_map["__default__"], Mapping):
        hit = scores_map["__default__"].get(race_id)
        if isinstance(hit, Mapping):
            return hit
    hit = scores_map.get(race_id)
    return hit if isinstance(hit, Mapping) else None


def _auto_load_shadow_models() -> Any:
    """Load `ShadowModels` from `$HORSETRACK_DATA_DIR/models/japan/v0/current.json` when present."""
    from horsetrack.countries.japan.models.v0.loader import current_pointer, load_shadow_models

    try:
        pointer = current_pointer()
    except (paths.DataDirNotSet, paths.DataDirInsideRepo):
        return None
    if not pointer.is_file():
        return None
    try:
        return load_shadow_models(pointer)
    except (ValueError, OSError):
        log.warning("shadow models pointer %s unreadable; continuing without it", pointer)
        return None


def _scores_from_models(
    *,
    models: Any,
    race_id: str,
    venue: str,
    race_no: int,
    post_dt: datetime,
    cutoff_utc: datetime,
    horse_nos: list[int],
    win_odds: Mapping[int, float],
    place_odds: Mapping[int, tuple[float, float | None]],
    scratched: frozenset[int],
    meta: Mapping[str, Any],
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
) -> dict[int, float] | None:
    """Derive per-runner log-probability utilities from live `ShadowModels` (ensemble when
    `ensemble_inputs` is available, falling back to `models.win.predict`)."""
    if models is None or not win_odds:
        return None

    has_ensemble = getattr(models, "ensemble", None) is not None or bool(
        getattr(models, "ensemble_segments", None)
    )
    if has_ensemble and ensemble_inputs is not None:
        from horsetrack.countries.japan.board import ensemble_live
        from horsetrack.countries.japan.research import race_types

        labels: dict[str, str] | None = None
        if getattr(models, "ensemble_segments", None):
            board = snapshot.RaceBoard(
                race_id=race_id,
                post_utc=post_dt,
                at_utc=cutoff_utc,
                capture_utc=cutoff_utc,
                final=False,
                win=dict(win_odds),
                place=dict(place_odds),
                wide={},
                totals={},
                scratched=scratched,
            )
            card = {
                "race_class": meta.get("race_class"),
                "surface": meta.get("surface"),
                "distance_m": meta.get("distance_m"),
                "weight_type": meta.get("weight_type"),
                "going": meta.get("going"),
                "venue": venue,
            }
            try:
                labels = race_types.segment_labels(card, board)
            except Exception:
                labels = None

        entry = ensemble_live.entry_for(models, labels)
        if entry is not None:
            q_proj = {
                h: 1.0 / float(win_odds[h])
                for h in horse_nos
                if h in win_odds and win_odds[h] > 0.0
            }
            if q_proj:
                for ckpt in (6, 11):
                    try:
                        inputs = ensemble_inputs(race_id, ckpt)
                    except Exception:
                        inputs = None
                    if inputs is None or (isinstance(inputs, pd.DataFrame) and inputs.empty):
                        continue
                    try:
                        p_map = ensemble_live.ensemble_p(inputs, entry.fit, q_proj=q_proj)
                    except Exception:
                        continue
                    scores = {
                        int(h): math.log(max(float(p), 1e-12))
                        for h, p in p_map.items()
                        if math.isfinite(float(p)) and float(p) > 0.0
                    }
                    if scores:
                        return scores

    win_model = getattr(models, "win", None)
    if win_model is not None and callable(getattr(win_model, "predict", None)):
        inv = np.array(
            [
                1.0 / float(win_odds[h]) if h in win_odds and win_odds[h] > 0.0 else np.nan
                for h in horse_nos
            ],
            dtype=float,
        )
        ok = np.isfinite(inv) & (inv > 0.0)
        if ok.any():
            q_arr = np.full(len(horse_nos), np.nan, dtype=float)
            q_arr[ok] = inv[ok] / float(np.sum(inv[ok]))
            ctx = snapshot.RaceContext(
                race_id=race_id, venue=venue, race_no=race_no, starters=int(ok.sum())
            )
            try:
                p_pred = np.asarray(win_model.predict(q_arr, ctx), dtype=float)
            except Exception:
                log.debug("%s: models.win.predict failed; falling back to market", race_id)
                return None
            if p_pred.shape == (len(horse_nos),):
                scores = {
                    h: math.log(max(float(p_pred[i]), 1e-12))
                    for i, h in enumerate(horse_nos)
                    if math.isfinite(float(p_pred[i])) and float(p_pred[i]) > 0.0
                }
                if scores:
                    return scores
    return None


def _prior_slips_frame(
    prior_t3_slips: Sequence[Mapping[str, Any]] | None,
    *,
    race_id: str,
) -> pd.DataFrame | None:
    if not prior_t3_slips:
        return None
    rows: list[dict[str, Any]] = []
    for item in prior_t3_slips:
        if item.get("race_id") is not None and str(item["race_id"]) != race_id:
            continue
        stake = float(item.get("stake_yen", 0.0))
        if stake <= 0.0:
            continue
        pool = str(item["pool"])
        rows.append(
            {
                "pool": pool,
                "ticket_key": str(item["ticket_key"]),
                "horse_ids": str(item.get("horse_ids", "")),
                "stake_yen": stake,
                "sd_ticket": float(item.get("sd_ticket", 1.5)),
                "se_meta_est": float(item.get("se_meta_est", 0.04)),
                "payout_rate_race": float(
                    item.get("payout_rate_race", lft.POOL_RATES.get(pool, 0.80))
                ),
            }
        )
    if not rows:
        return None
    return pd.DataFrame(rows)


def score_live_race(
    race_id: str,
    *,
    post_utc: datetime,
    odds_rows: Iterable[Mapping[str, Any]],
    bundle: PlaybookBundle,
    pass_horizon: str,
    as_of_utc: datetime,
    policy: str = "aggressive",
    max_stake_yen: int = 10_000,
    kappa_lcb: float | None = None,
    prior_t3_slips: Sequence[Mapping[str, Any]] | None = None,
    runner_scores: Mapping[int | str, float] | None = None,
    race_meta: Mapping[str, Any] | None = None,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    boost_calendar: takeout.BoostCalendar | None = None,
    max_board_age_s: float = DEFAULT_MAX_BOARD_AGE_S,
    models: Any = None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
) -> list[dict[str, Any]]:
    """Score one live JRA race at `pass_horizon` (`'T-3'` or `'BET'`) using strict `as_of_utc`
    causality, frozen 2D meta-calibration, and dynamic concave-impact covariance staking v2."""
    if pass_horizon not in PASS_HORIZONS:
        raise ValueError(
            f"unknown pass_horizon {pass_horizon!r}; expected one of {tuple(PASS_HORIZONS)}"
        )
    user_policy, ds2_policy, cap_yen = _validate_policy_and_cap(policy, max_stake_yen)
    override_kappa = _validate_kappa_lcb(kappa_lcb)
    race_date_str, venue, race_no = _parse_race_id_parts(race_id)
    post_dt = _utc_dt(post_utc)
    as_of_dt = _utc_dt(as_of_utc)
    meta = dict(race_meta) if race_meta is not None else {}

    if bool(meta.get("is_jump", False)):
        return []

    target_pools, offset_s = PASS_HORIZONS[pass_horizon]
    cutoff_utc = min(as_of_dt, post_dt - timedelta(seconds=offset_s))

    boards, scratched, pool_latest_ts = _extract_live_boards(
        odds_rows,
        race_id=race_id,
        as_of_utc=as_of_dt,
        cutoff_utc=cutoff_utc,
        max_board_age_s=max_board_age_s,
    )
    if not any(boards[p] for p in target_pools):
        return []

    # Active runner roster from WIN, PLACE, meta, or runner_scores
    win_odds: dict[int, float] = {}
    for comb, (o_val, _hi, _ts) in boards["WIN"].items():
        try:
            win_odds[int(comb)] = float(o_val)
        except ValueError:
            continue
    place_odds: dict[int, tuple[float, float | None]] = {}
    for comb, (o_lo, o_hi, _ts) in boards["PLACE"].items():
        try:
            place_odds[int(comb)] = (float(o_lo), o_hi)
        except ValueError:
            continue

    runner_set: set[int] = set(win_odds) | set(place_odds)
    if not runner_set and isinstance(meta.get("brackets"), Mapping):
        runner_set = {int(h) for h in meta["brackets"]}
    if not runner_set and isinstance(meta.get("horse_ids"), Mapping):
        runner_set = {int(h) for h in meta["horse_ids"]}
    runner_set -= set(scratched)
    horse_nos = sorted(h for h in runner_set if h >= 1)
    n_runners = len(horse_nos)
    if n_runners < 2:
        return []

    raw_hids = meta.get("horse_ids") if isinstance(meta.get("horse_ids"), Mapping) else {}
    horse_ids = [str(raw_hids.get(h, raw_hids.get(str(h), f"h{h:02d}"))) for h in horse_nos]
    hno_to_hid = dict(zip(horse_nos, horse_ids, strict=True))

    raw_brks = meta.get("brackets") if isinstance(meta.get("brackets"), Mapping) else {}
    fallback_brks = shadow_feed._brackets(max(horse_nos)) or {}
    brackets_list = [
        int(raw_brks.get(h, raw_brks.get(str(h), fallback_brks.get(h, min(h, 8)))))
        for h in horse_nos
    ]
    hno_to_brk = dict(zip(horse_nos, brackets_list, strict=True))
    brk_to_hids: dict[int, list[str]] = {}
    for h_no, brk in zip(horse_nos, brackets_list, strict=True):
        brk_to_hids.setdefault(brk, []).append(hno_to_hid[h_no])

    ord_manifest = bundle.ordering_manifests.get(pass_horizon, {})
    raw_gammas = ord_manifest.get("median_gammas") or [1.0, 1.0]
    gammas = (
        float(raw_gammas[0]) if len(raw_gammas) >= 1 else 1.0,
        float(raw_gammas[1]) if len(raw_gammas) >= 2 else 1.0,
    )
    k_places = 3 if n_runners >= 8 else (2 if n_runners >= 5 else 0)

    effective_scores = runner_scores
    if effective_scores is None and models is not None:
        effective_scores = _scores_from_models(
            models=models,
            race_id=race_id,
            venue=venue,
            race_no=race_no,
            post_dt=post_dt,
            cutoff_utc=cutoff_utc,
            horse_nos=horse_nos,
            win_odds=win_odds,
            place_odds=place_odds,
            scratched=scratched,
            meta=meta,
            ensemble_inputs=ensemble_inputs,
        )

    u = _resolve_runner_utilities(
        horse_nos, horse_ids, win_odds=win_odds, runner_scores=effective_scores
    )
    ord_card = cp.RaceOrderingCard(
        u=u,
        gammas=gammas,
        horse_ids=tuple(horse_ids),
        horse_nos=np.asarray(horse_nos, dtype=int),
        brackets=np.asarray(brackets_list, dtype=int),
        k_places=k_places,
    )
    p1, p2, _p3 = pm._ordering_stages(u, gammas)

    # Race context & strictly causal intraday (venue, surface) track bias
    surface = _norm_surface(meta.get("surface", "turf"))
    if surface == "other":
        surface = "turf"
    race_class = str(meta.get("race_class") or "")
    race_class_raw = str(meta["race_class_raw"]) if meta.get("race_class_raw") is not None else None
    weight_type = rmc.classify_weight_type(meta.get("weight_type", "set"))
    is_filly_only = 1.0 if bool(meta.get("is_filly_only", False)) else 0.0
    debut_share = float(meta.get("debut_share", 0.0))
    sub_regime = sd.classify_sub_regime(race_class or (race_class_raw or ""), surface, debut_share)
    fine_class = rmc.classify_fine_class(race_class, race_class_raw)
    rno_band = rmc.classify_rno_band(race_no)
    venue_tier = rmc.classify_venue_tier(venue)
    field_band = rmc.classify_field_band(n_runners)
    class_tier = _classify_tier(race_class or (race_class_raw or ""))

    bias = compute_intraday_track_bias(
        completed_results,
        race_date=race_date_str,
        venue=venue,
        surface=surface,
        as_of_utc=cutoff_utc,
    )
    raw_early = (
        meta.get("style_early_pct") if isinstance(meta.get("style_early_pct"), Mapping) else {}
    )
    early_arr = np.array(
        [float(raw_early.get(h, raw_early.get(str(h), 0.5))) for h in horse_nos],
        dtype=float,
    )
    early_arr = np.clip(np.where(np.isfinite(early_arr), early_arr, 0.5), 0.0, 1.0)
    d_rel = np.array(
        [(float(h) - 1.0) / max(float(n_runners) - 1.0, 1.0) for h in horse_nos],
        dtype=float,
    )
    d_rel = np.clip(d_rel, 0.0, 1.0)
    z_inside = (0.5 - d_rel) - float(np.mean(0.5 - d_rel))
    z_front = early_arr - float(np.mean(early_arr))
    draw_ae_by_h = {h: float(bias.draw_bias * z_inside[i]) for i, h in enumerate(horse_nos)}
    front_ae_by_h = {h: float(bias.front_bias * z_front[i]) for i, h in enumerate(horse_nos)}

    blend_alpha = float(bundle.live_spec.get("pool_blend_alpha", DEFAULT_POOL_BLEND_ALPHA))
    cand_rows: list[dict[str, Any]] = []

    def _base_row(
        *,
        pool: str,
        ticket_key: str,
        combination: str,
        hids_str: str,
        odds_eff: float,
        q_pool_d: float,
        ev_raw: float,
        sd_ticket: float,
        payout_rate_race: float,
        v_hat_pool: float,
        draw_ae: float,
        front_ae: float,
        board_ts: datetime,
        is_floor: bool = False,
    ) -> dict[str, Any]:
        return {
            "race_id": race_id,
            "race_date": race_date_str,
            "venue": venue,
            "race_no": race_no,
            "pool": pool,
            "ticket_key": ticket_key,
            "combination": combination,
            "horse_ids": hids_str,
            "odds_eff_d": float(odds_eff),
            "q_pool_d": float(q_pool_d),
            "ev_raw": float(ev_raw),
            "sd_ticket": float(sd_ticket),
            "payout_rate_race": float(payout_rate_race),
            "v_hat_pool": float(v_hat_pool),
            "k_places": int(k_places) if k_places >= 1 else 3,
            "sub_regime": sub_regime,
            "fine_class": fine_class,
            "weight_type": weight_type,
            "is_filly_only": is_filly_only,
            "rno_band": rno_band,
            "venue_tier": venue_tier,
            "field_band": field_band,
            "flow_align": 0.0,
            "agree_score": 0.0,
            "intraday_draw_ae": float(draw_ae),
            "intraday_front_ae": float(front_ae),
            "kappa_pair_oof": 0.0,
            "sigma_drift": 0.0,
            "is_jump": False,
            "floor_bound": bool(is_floor),
            "board_timestamp_utc": board_ts.astimezone(UTC).isoformat(),
        }

    # --- Pass 1: WIN & BRACKET_QUINELLA ---
    if "WIN" in target_pools and win_odds:
        rate_win = _race_payout_rate(
            race_id, "WIN", boost_calendar=boost_calendar, race_class_raw=race_class_raw
        )
        v_win = _lookup_vhat(bundle, "WIN", class_tier)
        inv_w = {h: 1.0 / win_odds[h] for h in horse_nos if h in win_odds and win_odds[h] > 0.0}
        inv_sum = sum(inv_w.values())
        for i, h in enumerate(horse_nos):
            if h not in inv_w:
                continue
            o_val = win_odds[h]
            q_val = inv_w[h] / inv_sum if inv_sum > 0.0 else (1.0 / float(n_runners))
            p_hit = float(p1[i])
            ev_r = p_hit * o_val
            sd_t = float(np.sqrt(max(p_hit * (1.0 - p_hit), 1e-12)) * o_val)
            ts_h = boards["WIN"][str(h)][2]
            cand_rows.append(
                _base_row(
                    pool="WIN",
                    ticket_key=hno_to_hid[h],
                    combination=str(h),
                    hids_str=hno_to_hid[h],
                    odds_eff=o_val,
                    q_pool_d=q_val,
                    ev_raw=ev_r,
                    sd_ticket=sd_t,
                    payout_rate_race=rate_win,
                    v_hat_pool=v_win,
                    draw_ae=draw_ae_by_h[h],
                    front_ae=front_ae_by_h[h],
                    board_ts=ts_h,
                )
            )

    if "BRACKET_QUINELLA" in target_pools and boards["BRACKET_QUINELLA"] and n_runners >= 9:
        rate_brk = _race_payout_rate(
            race_id,
            "BRACKET_QUINELLA",
            boost_calendar=boost_calendar,
            race_class_raw=race_class_raw,
        )
        v_brk = _lookup_vhat(bundle, "BRACKET_QUINELLA", class_tier)
        p_ord_brk = ee.pl_bracket_probs_race(u, brackets_list, gammas=gammas, min_runners=9)
        brk_odds_map: dict[str, float] = {}
        brk_ts_map: dict[str, datetime] = {}
        for comb, (o_val, _hi, ts_b) in boards["BRACKET_QUINELLA"].items():
            pair = _parse_pair_key(comb, allow_equal=True)
            if pair is None:
                continue
            norm_k = f"{pair[0]},{pair[1]}"
            brk_odds_map[norm_k] = float(o_val)
            brk_ts_map[norm_k] = ts_b
        blended_brk = _blend_single_winner_probs(p_ord_brk, brk_odds_map, alpha=blend_alpha)
        for norm_k, (p_b, q_b, o_val) in sorted(blended_brk.items()):
            b1_s, b2_s = norm_k.split(",")
            b1, b2 = int(b1_s), int(b2_s)
            member_hnos = [h for h in horse_nos if hno_to_brk[h] in (b1, b2)]
            member_hids = sorted(set(brk_to_hids.get(b1, []) + brk_to_hids.get(b2, [])))
            draw_ae = float(np.mean([draw_ae_by_h[h] for h in member_hnos])) if member_hnos else 0.0
            front_ae = (
                float(np.mean([front_ae_by_h[h] for h in member_hnos])) if member_hnos else 0.0
            )
            ev_r = p_b * o_val
            sd_t = float(np.sqrt(max(p_b * (1.0 - p_b), 1e-12)) * o_val)
            cand_rows.append(
                _base_row(
                    pool="BRACKET_QUINELLA",
                    ticket_key=norm_k,
                    combination=norm_k,
                    hids_str="|".join(member_hids),
                    odds_eff=o_val,
                    q_pool_d=q_b,
                    ev_raw=ev_r,
                    sd_ticket=sd_t,
                    payout_rate_race=rate_brk,
                    v_hat_pool=v_brk,
                    draw_ae=draw_ae,
                    front_ae=front_ae,
                    board_ts=brk_ts_map[norm_k],
                )
            )

    # --- Pass 2: PLACE & QUINELLA ---
    if "PLACE" in target_pools and place_odds and k_places in (2, 3):
        rate_pl = _race_payout_rate(
            race_id, "PLACE", boost_calendar=boost_calendar, race_class_raw=race_class_raw
        )
        v_pl = _lookup_vhat(bundle, "PLACE", class_tier)
        lo_arr = np.array(
            [place_odds[h][0] if h in place_odds else np.nan for h in horse_nos], dtype=float
        )
        hi_arr = np.array(
            [
                place_odds[h][1] if (h in place_odds and place_odds[h][1] is not None) else np.nan
                for h in horse_nos
            ],
            dtype=float,
        )
        is_pl_floor = floor_bound(lo_arr, pm.MIN_FLOOR_ODDS)
        shares = pm.recover_place_shares(lo_arr, hi_arr, places=k_places, rate=rate_pl)
        p_pl_ord = pm.top_k_from_u(u, k=k_places, gammas=gammas)
        exp_d, sd_d = pm.expected_place_dividend_race(
            shares, u=u, k_places=k_places, gammas=gammas, rate=rate_pl
        )
        q_pl = (
            wq._waterfill(shares, float(k_places))
            if np.all(np.isfinite(shares)) and np.all(shares > 0.0)
            else p_pl_ord
        )
        for i, h in enumerate(horse_nos):
            if h not in place_odds:
                continue
            lo_h, hi_h = place_odds[h]
            d_i = float(exp_d[i]) if np.isfinite(exp_d[i]) and exp_d[i] > 0.0 else lo_h
            if hi_h is not None and np.isfinite(hi_h) and hi_h > 0.0:
                d_i = min(d_i, float(hi_h))
            sd_div_i = float(sd_d[i]) if np.isfinite(sd_d[i]) and sd_d[i] >= 0.0 else 0.0
            q_i = float(q_pl[i]) if np.isfinite(q_pl[i]) else float(p_pl_ord[i])
            p_hit = float(
                np.clip(
                    (1.0 - blend_alpha) * float(p_pl_ord[i]) + blend_alpha * q_i, 1e-6, 1.0 - 1e-6
                )
            )
            ev_r = p_hit * d_i
            var_t = p_hit * (d_i * d_i + sd_div_i * sd_div_i) - ev_r * ev_r
            sd_t = float(np.sqrt(max(var_t, 1e-6)))
            ts_h = boards["PLACE"][str(h)][2]
            cand_rows.append(
                _base_row(
                    pool="PLACE",
                    ticket_key=hno_to_hid[h],
                    combination=str(h),
                    hids_str=hno_to_hid[h],
                    odds_eff=d_i,
                    q_pool_d=q_i,
                    ev_raw=ev_r,
                    sd_ticket=sd_t,
                    payout_rate_race=rate_pl,
                    v_hat_pool=v_pl,
                    draw_ae=draw_ae_by_h[h],
                    front_ae=front_ae_by_h[h],
                    board_ts=ts_h,
                    is_floor=is_pl_floor,
                )
            )

    if "QUINELLA" in target_pools and boards["QUINELLA"]:
        rate_qn = _race_payout_rate(
            race_id, "QUINELLA", boost_calendar=boost_calendar, race_class_raw=race_class_raw
        )
        v_qn = _lookup_vhat(bundle, "QUINELLA", class_tier)
        pair_ord = p1[:, None] * p2
        sym2 = pair_ord + pair_ord.T
        p_ord_qn: dict[str, float] = {}
        for i in range(n_runners):
            for j in range(i + 1, n_runners):
                a, b = sorted((horse_nos[i], horse_nos[j]))
                p_ord_qn[f"{a},{b}"] = float(sym2[i, j])
        qn_odds_map: dict[str, float] = {}
        qn_ts_map: dict[str, datetime] = {}
        for comb, (o_val, _hi, ts_q) in boards["QUINELLA"].items():
            pair = _parse_pair_key(comb, allow_equal=False)
            if pair is None:
                continue
            norm_k = f"{pair[0]},{pair[1]}"
            qn_odds_map[norm_k] = float(o_val)
            qn_ts_map[norm_k] = ts_q
        blended_qn = _blend_single_winner_probs(p_ord_qn, qn_odds_map, alpha=blend_alpha)
        for norm_k, (p_b, q_b, o_val) in sorted(blended_qn.items()):
            h1_s, h2_s = norm_k.split(",")
            h1, h2 = int(h1_s), int(h2_s)
            hids_pair = f"{hno_to_hid[h1]}|{hno_to_hid[h2]}"
            draw_ae = 0.5 * (draw_ae_by_h.get(h1, 0.0) + draw_ae_by_h.get(h2, 0.0))
            front_ae = 0.5 * (front_ae_by_h.get(h1, 0.0) + front_ae_by_h.get(h2, 0.0))
            ev_r = p_b * o_val
            sd_t = float(np.sqrt(max(p_b * (1.0 - p_b), 1e-12)) * o_val)
            cand_rows.append(
                _base_row(
                    pool="QUINELLA",
                    ticket_key=norm_k,
                    combination=norm_k,
                    hids_str=hids_pair,
                    odds_eff=o_val,
                    q_pool_d=q_b,
                    ev_raw=ev_r,
                    sd_ticket=sd_t,
                    payout_rate_race=rate_qn,
                    v_hat_pool=v_qn,
                    draw_ae=draw_ae,
                    front_ae=front_ae,
                    board_ts=qn_ts_map[norm_k],
                )
            )

    if not cand_rows:
        return []

    cands = pd.DataFrame(cand_rows)
    lft.validate_locked_pools(cands)

    # Apply frozen 2D smooth-monotone meta-calibrator per pool
    meta_dec = bundle.meta_calibrators.get(pass_horizon, {})
    ev_meta_all = np.full(len(cands), np.nan, dtype=float)
    se_meta_all = np.full(len(cands), 0.25, dtype=float)
    for pool_name in target_pools:
        mask = cands["pool"].to_numpy() == pool_name
        if not mask.any():
            continue
        sub_p = cands.loc[mask].reset_index(drop=True)
        ev_p, se_p = _evaluate_frozen_meta_calibrator(
            sub_p, pool=pool_name, meta_entry=meta_dec.get(pool_name)
        )
        ev_meta_all[mask] = ev_p
        se_meta_all[mask] = se_p

    cands["ev_meta_post"] = ev_meta_all
    cands["se_meta_est"] = se_meta_all
    cands["odds_band"] = [rmc.classify_odds_band(o) for o in cands["odds_eff_d"]]

    rec = bundle.live_spec.get("recommended") or {}
    eff_kappa_lcb = float(rec.get("kappa_lcb", 0.0)) if override_kappa is None else override_kappa
    cands["r_lcb"] = cands["ev_meta_post"] - eff_kappa_lcb * cands["se_meta_est"]
    cands["conf_dml"] = np.where(
        np.isfinite(cands["ev_meta_post"]) & (cands["ev_meta_post"] > 1.0),
        cands["ev_meta_post"] - 1.0,
        0.0,
    )

    max_tickets = int(bundle.live_spec.get("max_tickets_per_race", ds2.DEFAULT_MAX_TICKETS))
    max_win_dutch = int(
        rec.get("max_win_dutch", bundle.live_spec.get("max_win_dutch", ds2.DEFAULT_MAX_WIN_DUTCH))
    )
    max_waku_dutch = int(rec.get("max_waku_dutch", ds2.DEFAULT_MAX_WAKU_DUTCH))
    mod_scale = float(bundle.live_spec.get("moderate_risk_scale_yen", ds2.MODERATE_RISK_SCALE_YEN))
    agg_scale = float(
        bundle.live_spec.get("aggressive_risk_scale_yen", ds2.AGGRESSIVE_RISK_SCALE_YEN)
    )

    prior_df = (
        _prior_slips_frame(prior_t3_slips, race_id=race_id) if pass_horizon == "BET" else None
    )

    stakes = ds2.solve_race_stakes_v2(
        cands,
        prior_tickets=prior_df,
        ord_card=ord_card,
        policy=ds2_policy,
        kappa_lcb=eff_kappa_lcb,
        max_stake_yen=cap_yen,
        max_tickets=max_tickets,
        max_win_dutch=max_win_dutch,
        max_waku_dutch=max_waku_dutch,
        moderate_risk_scale_yen=mod_scale,
        aggressive_risk_scale_yen=agg_scale,
    )

    slips: list[dict[str, Any]] = []
    for idx_i, stake_val in enumerate(stakes):
        s_yen = min(int(stake_val), cap_yen)
        if s_yen < ds2.MIN_STAKE_YEN:
            continue
        row = cands.iloc[idx_i]
        slips.append(
            {
                "race_id": race_id,
                "race_date": race_date_str,
                "venue": venue,
                "race_no": race_no,
                "post_utc": post_dt.isoformat(),
                "pass_horizon": pass_horizon,
                "pool": str(row["pool"]),
                "ticket_key": str(row["ticket_key"]),
                "combination": str(row["combination"]),
                "horse_ids": str(row["horse_ids"]),
                "stake_yen": s_yen,
                "odds": round(float(row["odds_eff_d"]), 4),
                "ev_raw": round(float(row["ev_raw"]), 6),
                "ev_meta_post": round(float(row["ev_meta_post"]), 6),
                "se_meta_est": round(float(row["se_meta_est"]), 6),
                "r_lcb": round(float(row["r_lcb"]), 6),
                "sd_ticket": round(float(row["sd_ticket"]), 6),
                "payout_rate_race": round(float(row["payout_rate_race"]), 6),
                "v_hat_pool": round(float(row["v_hat_pool"]), 1),
                "odds_band": str(row["odds_band"]),
                "sub_regime": str(row["sub_regime"]),
                "intraday_prior_races": int(bias.prior_races),
                "policy": user_policy,
                "max_stake_yen": cap_yen,
                "kappa_lcb": round(eff_kappa_lcb, 4),
                "as_of_utc": as_of_dt.isoformat(),
                "board_timestamp_utc": str(row["board_timestamp_utc"]),
            }
        )

    slips.sort(key=lambda s: (-int(s["stake_yen"]), str(s["pool"]), str(s["combination"])))
    return slips


# ---------------------------------------------------------------------------------------------
# 4. Hash-chained shadow slip log (D21 outside-repo guard)
# ---------------------------------------------------------------------------------------------


def _assert_outside_repo(path: Path) -> None:
    root = env.repo_root()
    if is_inside(path, root):
        raise LicensedOutputInRepo(
            f"playbook shadow log {path} is inside the repository at {root}; "
            "write it under $HORSETRACK_DATA_DIR (D21)"
        )


def playbook_log_path(race_date: date | str) -> Path:
    """`$HORSETRACK_DATA_DIR/shadow/playbook/<YYYY-MM-DD>.jsonl`."""
    day_str = _norm_day_str(race_date)
    return paths.data_dir() / "shadow" / "playbook" / f"{day_str}.jsonl"


def _canonical_record_sha(record_without_sha: Mapping[str, Any]) -> str:
    payload = json.dumps(
        record_without_sha,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pass_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (str(record["race_id"]), str(record["pass_horizon"]))


def _dedup_key(record: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(record["race_id"]),
        str(record["pass_horizon"]),
        str(record["ticket_key"]),
    )


def verify_playbook_log(path: Path | str) -> list[dict[str, Any]]:
    """Verify hash-chain integrity of a shadow playbook JSONL log and return its records.

    Raises `PlaybookLogTampered` on any payload modification, broken `prev_sha256` link, modified
    `record_sha256`, deleted/reordered line, or malformed JSON.
    """
    target = Path(path)
    raw_lines = target.read_text(encoding="utf-8").splitlines()
    verified: list[dict[str, Any]] = []
    expected_prev = ZERO_SHA

    for line_no, raw_line in enumerate(raw_lines, 1):
        if not raw_line.strip():
            raise PlaybookLogTampered(f"{target}:{line_no}: unexpected blank line in shadow log")
        try:
            obj = json.loads(raw_line)
        except ValueError as exc:
            raise PlaybookLogTampered(f"{target}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise PlaybookLogTampered(f"{target}:{line_no}: log line must be a JSON object")

        prev_sha = obj.get("prev_sha256")
        rec_sha = obj.get("record_sha256")
        if not isinstance(prev_sha, str) or not _SHA_HEX_RE.match(prev_sha):
            raise PlaybookLogTampered(f"{target}:{line_no}: missing or malformed prev_sha256")
        if not isinstance(rec_sha, str) or not _SHA_HEX_RE.match(rec_sha):
            raise PlaybookLogTampered(f"{target}:{line_no}: missing or malformed record_sha256")
        if prev_sha != expected_prev:
            raise PlaybookLogTampered(
                f"{target}:{line_no}: broken chain prev_sha256={prev_sha!r}, "
                f"expected {expected_prev!r}"
            )

        body = {k: v for k, v in obj.items() if k != "record_sha256"}
        computed = _canonical_record_sha(body)
        if computed != rec_sha:
            raise PlaybookLogTampered(
                f"{target}:{line_no}: record_sha256 mismatch "
                f"(got {rec_sha!r}, expected {computed!r})"
            )

        verified.append(obj)
        expected_prev = rec_sha

    return verified


def append_playbook_records(
    path: Path | str,
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Idempotently append hash-chained shadow playbook records outside the repository (D21).

    Locks each `(race_id, pass_horizon)` once committed in the existing log so subsequent polls
    never append extra slips to a locked pass, while still allowing multi-ticket passes within a
    single batch (deduplicated by `(race_id, pass_horizon, ticket_key)`). Writes nothing if no new
    records remain.
    """
    target = Path(path)
    _assert_outside_repo(target)

    incoming = list(records)
    if not incoming:
        return []

    committed_passes: set[tuple[str, str]] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    prev_sha = ZERO_SHA
    if target.exists():
        existing = verify_playbook_log(target)
        for rec in existing:
            committed_passes.add(_pass_key(rec))
            seen_keys.add(_dedup_key(rec))
        if existing:
            prev_sha = str(existing[-1]["record_sha256"])

    to_write: list[dict[str, Any]] = []
    for raw_rec in incoming:
        if _pass_key(raw_rec) in committed_passes:
            continue
        dkey = _dedup_key(raw_rec)
        if dkey in seen_keys:
            continue
        seen_keys.add(dkey)
        entry = {k: v for k, v in raw_rec.items() if k not in ("prev_sha256", "record_sha256")}
        entry["prev_sha256"] = prev_sha
        rec_sha = _canonical_record_sha(entry)
        entry["record_sha256"] = rec_sha
        prev_sha = rec_sha
        to_write.append(entry)

    if not to_write:
        return []

    target.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(item, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        + "\n"
        for item in to_write
    ).encode("utf-8")
    with open(target, "ab") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())

    return to_write


# ---------------------------------------------------------------------------------------------
# 5. Venue card loader, chronological 3-venue day scorer & board helper
# ---------------------------------------------------------------------------------------------


def load_venue_cards(day_dir: Path, venue: str) -> dict[str, dict[str, Any]]:
    """Load per-race card metadata (`surface`, `race_class`, `race_class_raw`, `is_jump`,
    `brackets`, `horse_ids`, `horse_names`) from `<VENUE>.cards.jsonl.gz`."""
    card_path = Path(day_dir) / f"{venue}.cards.jsonl.gz"
    if not card_path.is_file():
        return {}
    races_latest: dict[str, tuple[str, dict[str, Any]]] = {}
    runners_latest: dict[str, dict[int, tuple[str, dict[str, Any]]]] = {}
    for row in odds_log.read_rows(card_path):
        rid = row.get("race_id")
        if not isinstance(rid, str):
            continue
        at = str(row.get("snapshot_utc") or "")
        tbl = row.get("table")
        if tbl == "races":
            prev = races_latest.get(rid)
            if prev is None or at >= prev[0]:
                races_latest[rid] = (at, dict(row))
        elif tbl == "racecard_runners":
            h_no = row.get("horse_no")
            if isinstance(h_no, int) and h_no >= 1:
                slot = runners_latest.setdefault(rid, {})
                prev_r = slot.get(h_no)
                if prev_r is None or at >= prev_r[0]:
                    slot[h_no] = (at, dict(row))

    all_rids = set(races_latest) | set(runners_latest)
    out: dict[str, dict[str, Any]] = {}
    for rid in all_rids:
        r_info = dict(races_latest.get(rid, ("", {}))[1])
        r_runners = runners_latest.get(rid, {})
        brackets: dict[int, int] = {}
        horse_ids: dict[int, str] = {}
        horse_names: dict[int, str] = {}
        for h_no, (_at, r_row) in sorted(r_runners.items()):
            brk = r_row.get("bracket")
            if isinstance(brk, int) and 1 <= brk <= 8:
                brackets[h_no] = brk
            hid = r_row.get("horse_id")
            if isinstance(hid, str) and hid:
                horse_ids[h_no] = hid
            hname = r_row.get("horse_name")
            if isinstance(hname, str) and hname:
                horse_names[h_no] = hname
        r_info["brackets"] = brackets
        r_info["horse_ids"] = horse_ids
        r_info["horse_names"] = horse_names
        out[rid] = r_info
    return out


def _discover_venues(day_dir: Path, venues: Sequence[str] | None) -> list[str]:
    if venues is not None:
        return sorted({str(v).strip().upper() for v in venues if str(v).strip()})
    if not day_dir.is_dir():
        return []
    found = {
        p.name[: -len(".races.json")].upper() for p in day_dir.glob("*.races.json") if p.is_file()
    }
    return sorted(found)


def score_live_day(
    race_date: date,
    *,
    as_of_utc: datetime,
    bundle: PlaybookBundle | None = None,
    bundle_dir: Path | None = None,
    day_dir: Path | None = None,
    venues: Sequence[str] | None = None,
    policy: str = "aggressive",
    max_stake_yen: int = 10_000,
    kappa_lcb: float | None = None,
    log_path: Path | None = None,
    dry_run: bool = False,
    runner_scores: Mapping[str, Any] | None = None,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    boost_calendar: takeout.BoostCalendar | None = None,
    max_board_age_s: float = DEFAULT_MAX_BOARD_AGE_S,
    runner_scores_path: Path | str | None = None,
    completed_results_path: Path | str | None = None,
    models: Any = None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
) -> dict[str, Any]:
    """Chronologically score all active venues on `race_date` across due `T-3` and `BET` passes
    and append idempotently to the hash-chained shadow log when `dry_run=False`.

    Any `(race_id, pass_horizon)` already committed in the shadow log is treated as immutable: it
    is never re-scored on later polls and its committed slips are reused verbatim in both
    `result["tickets"]` and `BET`-pass covariance conditioning.
    """
    user_policy, _ds2_pol, cap_yen = _validate_policy_and_cap(policy, max_stake_yen)
    override_kappa = _validate_kappa_lcb(kappa_lcb)
    as_of_dt = _utc_dt(as_of_utc)

    target_log = playbook_log_path(race_date) if log_path is None else Path(log_path)
    if not dry_run or log_path is not None:
        _assert_outside_repo(target_log)

    active_bundle = bundle if bundle is not None else load_playbook_bundle(bundle_dir)
    resolved_day_dir = snapshot.jra_day_dir(race_date, day_dir)
    active_venues = _discover_venues(resolved_day_dir, venues)

    # Load all already-committed slips (both T-3 and BET) from the existing shadow log
    locked_by_pass: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if not dry_run and target_log.is_file():
        for rec in verify_playbook_log(target_log):
            locked_by_pass.setdefault(_pass_key(rec), []).append(rec)

    odds_by_race: dict[str, list[dict[str, Any]]] = {}
    cards_by_race: dict[str, dict[str, Any]] = {}
    posts_by_race: dict[str, datetime] = {}
    schedule: list[tuple[datetime, int, datetime, str, int, str, str]] = []

    for venue in active_venues:
        posts = snapshot.post_times_for(race_date, venue, day_dir=day_dir)
        if not posts:
            continue
        cards_by_race.update(load_venue_cards(resolved_day_dir, venue))
        log_file = resolved_day_dir / f"{venue}.jsonl.gz"
        if log_file.is_file():
            for row in odds_log.read_rows(log_file):
                rid = row.get("race_id")
                if isinstance(rid, str):
                    odds_by_race.setdefault(rid, []).append(row)
        for race_no, post_utc in sorted(posts.items()):
            post_dt = _utc_dt(post_utc)
            rid = f"jra:{race_date.isoformat()}:{venue}:{race_no:02d}"
            posts_by_race[rid] = post_dt
            for h_idx, horizon in enumerate(("T-3", "BET")):
                _pools, offset_s = PASS_HORIZONS[horizon]
                due_utc = post_dt - timedelta(seconds=offset_s)
                if as_of_dt >= due_utc:
                    schedule.append((due_utc, h_idx, post_dt, venue, race_no, rid, horizon))

    schedule.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))

    resolved_scores = _resolve_runner_scores(
        race_date,
        bundle=active_bundle,
        day_dir=resolved_day_dir,
        runner_scores=runner_scores,
        runner_scores_path=runner_scores_path,
    )
    active_models = models if models is not None else _auto_load_shadow_models()
    resolved_results = _resolve_completed_results(
        race_date,
        completed_results=completed_results,
        results_path=completed_results_path,
        day_dir=resolved_day_dir,
        venues=active_venues,
        posts_by_race=posts_by_race,
        cards_by_race=cards_by_race,
    )

    emitted_tickets: list[dict[str, Any]] = []
    new_tickets: list[dict[str, Any]] = []
    for _due_utc, _h_idx, post_dt, _venue, _race_no, rid, horizon in schedule:
        p_key = (rid, horizon)
        if p_key in locked_by_pass:
            emitted_tickets.extend(locked_by_pass[p_key])
            continue

        race_odds = odds_by_race.get(rid, [])
        if not race_odds:
            continue
        r_scores = _lookup_race_runner_scores(resolved_scores, rid, horizon)
        r_meta = cards_by_race.get(rid)

        if horizon == "T-3":
            slips = score_live_race(
                rid,
                post_utc=post_dt,
                odds_rows=race_odds,
                bundle=active_bundle,
                pass_horizon="T-3",
                as_of_utc=as_of_dt,
                policy=user_policy,
                max_stake_yen=cap_yen,
                kappa_lcb=override_kappa,
                runner_scores=r_scores,
                race_meta=r_meta,
                completed_results=resolved_results,
                boost_calendar=boost_calendar,
                max_board_age_s=max_board_age_s,
                models=active_models,
                ensemble_inputs=ensemble_inputs,
            )
            if slips:
                locked_by_pass[p_key] = slips
                emitted_tickets.extend(slips)
                new_tickets.extend(slips)
        else:
            slips = score_live_race(
                rid,
                post_utc=post_dt,
                odds_rows=race_odds,
                bundle=active_bundle,
                pass_horizon="BET",
                as_of_utc=as_of_dt,
                policy=user_policy,
                max_stake_yen=cap_yen,
                kappa_lcb=override_kappa,
                prior_t3_slips=locked_by_pass.get((rid, "T-3")),
                runner_scores=r_scores,
                race_meta=r_meta,
                completed_results=resolved_results,
                boost_calendar=boost_calendar,
                max_board_age_s=max_board_age_s,
                models=active_models,
                ensemble_inputs=ensemble_inputs,
            )
            if slips:
                locked_by_pass[p_key] = slips
                emitted_tickets.extend(slips)
                new_tickets.extend(slips)

    appended_count = 0
    if not dry_run and new_tickets:
        appended = append_playbook_records(target_log, new_tickets)
        appended_count = len(appended)

    eff_kappa_day = (
        float((active_bundle.live_spec.get("recommended") or {}).get("kappa_lcb", 0.0))
        if override_kappa is None
        else override_kappa
    )
    return {
        "race_date": race_date.isoformat(),
        "as_of_utc": as_of_dt.isoformat(),
        "venues": active_venues,
        "policy": user_policy,
        "max_stake_yen": cap_yen,
        "kappa_lcb": round(eff_kappa_day, 4),
        "dry_run": bool(dry_run),
        "log_path": None if dry_run else str(target_log),
        "appended_count": appended_count,
        "ticket_count": len(emitted_tickets),
        "tickets": emitted_tickets,
    }


def score_venue_upcoming_playbook(
    race_date: date,
    *,
    venue: str,
    posts: Mapping[int, datetime],
    now_utc: datetime,
    bundle: PlaybookBundle,
    day_dir: Path | None = None,
    kappa_lcb: float | None = None,
    max_board_age_s: float = DEFAULT_MAX_BOARD_AGE_S,
    runner_scores: Mapping[str, Any] | None = None,
    runner_scores_path: Path | str | None = None,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    completed_results_path: Path | str | None = None,
    models: Any = None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
) -> list[dict[str, Any]]:
    """Read-only upcoming `T-3` / `BET` playbook tickets for one venue (for `/best-bets`)."""
    override_kappa = _validate_kappa_lcb(kappa_lcb)
    resolved_day_dir = snapshot.jra_day_dir(race_date, day_dir)
    venue_u = str(venue).strip().upper()
    upcoming = [
        (race_no, _utc_dt(post))
        for race_no, post in sorted(posts.items())
        if _utc_dt(post) > now_utc
    ]
    if not upcoming:
        return []

    log_file = resolved_day_dir / f"{venue_u}.jsonl.gz"
    if not log_file.is_file():
        return []

    odds_by_race: dict[str, list[dict[str, Any]]] = {}
    for row in odds_log.read_rows(log_file):
        rid = row.get("race_id")
        if isinstance(rid, str):
            odds_by_race.setdefault(rid, []).append(row)
    cards = load_venue_cards(resolved_day_dir, venue_u)
    posts_by_race = {
        f"jra:{race_date.isoformat()}:{venue_u}:{race_no:02d}": _utc_dt(post)
        for race_no, post in posts.items()
    }
    resolved_scores = _resolve_runner_scores(
        race_date,
        bundle=bundle,
        day_dir=resolved_day_dir,
        runner_scores=runner_scores,
        runner_scores_path=runner_scores_path,
    )
    active_models = models if models is not None else _auto_load_shadow_models()
    resolved_results = _resolve_completed_results(
        race_date,
        completed_results=completed_results,
        results_path=completed_results_path,
        day_dir=resolved_day_dir,
        venues=[venue_u],
        posts_by_race=posts_by_race,
        cards_by_race=cards,
    )

    rec = bundle.live_spec.get("recommended") or {}
    raw_pol = str(rec.get("policy", "aggressive"))
    user_pol = POLICY_ALIASES.get(raw_pol, ("aggressive", ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE))[0]
    raw_cap = int(rec.get("max_stake_yen", bundle.live_spec.get("max_stake_yen", 10_000)))
    cap_yen = max(ds2.MIN_STAKE_YEN, (raw_cap // ds2.STAKE_STEP_YEN) * ds2.STAKE_STEP_YEN)

    tickets: list[dict[str, Any]] = []
    for race_no, post_dt in upcoming:
        rid = f"jra:{race_date.isoformat()}:{venue_u}:{race_no:02d}"
        race_odds = odds_by_race.get(rid, [])
        if not race_odds:
            continue
        r_meta = cards.get(rid)
        t3_due = now_utc >= (post_dt - timedelta(seconds=PASS_HORIZONS["T-3"][1]))
        bet_due = now_utc >= (post_dt - timedelta(seconds=PASS_HORIZONS["BET"][1]))
        t3_slips: list[dict[str, Any]] = []
        if t3_due:
            t3_slips = score_live_race(
                rid,
                post_utc=post_dt,
                odds_rows=race_odds,
                bundle=bundle,
                pass_horizon="T-3",
                as_of_utc=now_utc,
                policy=user_pol,
                max_stake_yen=cap_yen,
                kappa_lcb=override_kappa,
                runner_scores=_lookup_race_runner_scores(resolved_scores, rid, "T-3"),
                race_meta=r_meta,
                completed_results=resolved_results,
                max_board_age_s=max_board_age_s,
                models=active_models,
                ensemble_inputs=ensemble_inputs,
            )
            tickets.extend(t3_slips)
        if bet_due:
            bet_slips = score_live_race(
                rid,
                post_utc=post_dt,
                odds_rows=race_odds,
                bundle=bundle,
                pass_horizon="BET",
                as_of_utc=now_utc,
                policy=user_pol,
                max_stake_yen=cap_yen,
                kappa_lcb=override_kappa,
                prior_t3_slips=t3_slips,
                runner_scores=_lookup_race_runner_scores(resolved_scores, rid, "BET"),
                race_meta=r_meta,
                completed_results=resolved_results,
                max_board_age_s=max_board_age_s,
                models=active_models,
                ensemble_inputs=ensemble_inputs,
            )
            tickets.extend(bet_slips)
    return tickets


# ---------------------------------------------------------------------------------------------
# 6. CLI command: `horsetrack japan playbook-live`
# ---------------------------------------------------------------------------------------------


def playbook_live_command(
    race_date: Annotated[
        str | None,
        typer.Option("--date", help="JRA race date YYYY-MM-DD (JST). Defaults to today JST."),
    ] = None,
    as_of: Annotated[
        str | None,
        typer.Option(
            "--as-of", help="Causal evaluation timestamp (ISO-8601). Defaults to now UTC."
        ),
    ] = None,
    policy: Annotated[
        str,
        typer.Option("--policy", help="Staking policy: aggressive, moderate, or flat_1000."),
    ] = "aggressive",
    max_stake_yen: Annotated[
        int,
        typer.Option("--max-stake-yen", help="Per-ticket cap in yen (10000 or 20000, ¥100 step)."),
    ] = 10_000,
    kappa_lcb: Annotated[
        float | None,
        typer.Option(
            "--kappa-lcb",
            help="Override epistemic LCB multiplier kappa_lcb (>= 0, e.g. 0.5). "
            "Defaults to bundle live-spec.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Score live slips without writing to the shadow log."),
    ] = False,
    log_path: Annotated[
        Path | None,
        typer.Option(
            "--log-path",
            help="Explicit shadow JSONL path outside the repository (D21).",
        ),
    ] = None,
    bundle_dir: Annotated[
        Path | None,
        typer.Option("--bundle-dir", help="Override frozen live playbook bundle directory."),
    ] = None,
    day_dir: Annotated[
        Path | None,
        typer.Option("--day-dir", help="Override JRA odds snapshot day directory."),
    ] = None,
    venue: Annotated[
        list[str] | None,
        typer.Option("--venue", help="Filter to one or more JRA venue codes (e.g. NAK, HSN, CKY)."),
    ] = None,
    max_board_age_s: Annotated[
        float,
        typer.Option("--max-board-age-s", help="Maximum board snapshot age at cutoff in seconds."),
    ] = DEFAULT_MAX_BOARD_AGE_S,
    runner_scores: Annotated[
        Path | None,
        typer.Option(
            "--runner-scores",
            help="Optional per-race runner ordering scores/probabilities file "
            "(JSON, JSONL(.gz), or Parquet).",
        ),
    ] = None,
    completed_results: Annotated[
        Path | None,
        typer.Option(
            "--results",
            "--completed-results",
            help="Optional same-day completed race results file "
            "(JSON, JSONL(.gz), or Parquet) for causal intraday track bias.",
        ),
    ] = None,
) -> None:
    """Score live 3-venue Saturday T-3 and BET playbook slips (read-only; D19/D21)."""
    try:
        day = (
            datetime.now(JST).date()
            if race_date is None
            else date.fromisoformat(str(race_date).strip())
        )
        as_of_dt = datetime.now(UTC) if as_of is None else _utc_dt(as_of)
        result = score_live_day(
            day,
            as_of_utc=as_of_dt,
            bundle_dir=bundle_dir,
            day_dir=day_dir,
            venues=venue,
            policy=policy,
            max_stake_yen=max_stake_yen,
            kappa_lcb=kappa_lcb,
            log_path=log_path,
            dry_run=dry_run,
            max_board_age_s=max_board_age_s,
            runner_scores_path=runner_scores,
            completed_results_path=completed_results,
        )
    except (ValueError, FileNotFoundError, LicensedOutputInRepo, RuntimeError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(_EXIT_ERROR) from None

    typer.echo(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
