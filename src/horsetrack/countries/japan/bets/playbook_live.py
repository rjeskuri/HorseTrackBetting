"""Read-only live Saturday 3-venue T-3 and BET playbook scorer and hash-chained shadow log (#1372).

Scores live JRA races across all active venues on the causal two-pass clock from the frozen
`live/2026-12-12-playbook` bundle (`#1371` / `#1372` `v4` 5-pool), live `odds_log` snapshots,
completed earlier same-day race results (strictly causal `post_utc + 30 min <= cutoff`), and exact
per-race `takeout.race_takeout` payout boosts:
- Pass 1 (`T-3`): `WIN` (up to `2x`), `BRACKET_QUINELLA` (up to `2x`), and trimmed `TRIO` (`TRIO_v2`
  up to `2x`) from boards with `timestamp <= min(as_of_utc, post_utc - 180s)` and within
  `max_board_age_s`.
- Pass 2 (`BET`): `PLACE` (up to `1x`) and `QUINELLA` (up to `1x`) from boards with
  `timestamp <= min(as_of_utc, post_utc - 66s)` and within `max_board_age_s`, conditioned on locked
  `T-3` slips via `Sigma_race + Omega_ep` 7-pool cross-covariance without mutating or re-emitting
  them.
- `WIDE`/`QUINELLA_PLACE`, `FORECAST`, and `TIERCE` remain strictly excluded and fail closed.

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
from dataclasses import dataclass, field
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
V4_LIVE_POOLS: tuple[str, ...] = (*LOCKED_POOLS, "TRIO")
V4_LIVE_POOL_SET: frozenset[str] = frozenset(V4_LIVE_POOLS)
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

DEFAULT_POOL_BLEND_ALPHA = 0.60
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
    "TRIO": 30_000_000.0,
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
    dual_stage_models: dict[str, Any] = field(default_factory=dict)
    pair_drift_models: dict[str, Any] = field(default_factory=dict)
    place_models: dict[str, Any] = field(default_factory=dict)
    dml_models: dict[str, Any] = field(default_factory=dict)
    trio_v4_models: dict[str, dict[str, Any]] = field(default_factory=dict)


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


def _validate_pool_names(
    pools: Any,
    *,
    where: str,
    allowed_set: frozenset[str] = LOCKED_POOL_SET,
    allowed_tuple: tuple[str, ...] = LOCKED_POOLS,
) -> None:
    if not isinstance(pools, (list, tuple)) or not pools:
        raise ValueError(f"{where} must name a non-empty list of locked pools")
    bad = sorted({str(p) for p in pools} - allowed_set)
    if bad:
        raise ValueError(f"{where} contains disallowed pool(s) outside {allowed_tuple}: {bad}")


def load_playbook_bundle(bundle_dir: Path | None = None) -> PlaybookBundle:
    """Load the frozen live playbook bundle and fail closed on missing files or disallowed pools."""
    resolved = default_bundle_dir() if bundle_dir is None else Path(bundle_dir)
    if not resolved.is_dir():
        raise FileNotFoundError(f"playbook bundle directory not found: {resolved}")

    live_spec = _read_json_required(resolved / "live-spec.json")
    staking_ver = str(live_spec.get("staking_version", "v2"))
    allowed_set = V4_LIVE_POOL_SET if staking_ver == "v4" else LOCKED_POOL_SET
    allowed_tuple = V4_LIVE_POOLS if staking_ver == "v4" else LOCKED_POOLS

    _validate_pool_names(
        live_spec.get("pools"),
        where="live-spec.json pools",
        allowed_set=allowed_set,
        allowed_tuple=allowed_tuple,
    )
    excluded_set = {str(p) for p in (live_spec.get("excluded_pools") or ())}
    overlap = sorted({str(p) for p in (live_spec.get("pools") or ())} & excluded_set)
    if overlap:
        raise ValueError(f"live-spec.json pools overlap excluded_pools: {overlap}")
    two_pass = live_spec.get("two_pass_clock")
    if isinstance(two_pass, Mapping):
        for dec_key, dec_pools in two_pass.items():
            _validate_pool_names(
                dec_pools,
                where=f"live-spec.json two_pass_clock[{dec_key!r}]",
                allowed_set=allowed_set,
                allowed_tuple=allowed_tuple,
            )

    pool_depths_raw = _read_json_required(resolved / "pool_depths_vhat.json")
    pool_depths_vhat: dict[str, dict[str, float]] = {}
    for pool_name, tiers in pool_depths_raw.items():
        if str(pool_name) not in allowed_set:
            raise ValueError(
                f"pool_depths_vhat.json contains disallowed pool {pool_name!r}; "
                f"expected subset of {allowed_tuple}"
            )
        if isinstance(tiers, Mapping):
            pool_depths_vhat[str(pool_name)] = {str(k): float(v) for k, v in tiers.items()}

    manifest = _read_json_required(resolved / "manifest.json")
    meta_calibrators: dict[str, dict[str, Any]] = {}
    ordering_manifests: dict[str, dict[str, Any]] = {}
    dual_stage_models: dict[str, Any] = {}
    pair_drift_models: dict[str, Any] = {}
    place_models: dict[str, Any] = {}
    dml_models: dict[str, Any] = {}
    trio_v4_models: dict[str, dict[str, Any]] = {}

    for dec in ("T-3", "BET"):
        dec_dir = resolved / dec
        meta_dec = _read_json_required(dec_dir / "regime_meta_calibrator.json")
        bad_meta = sorted(set(meta_dec) - allowed_set)
        if bad_meta:
            raise ValueError(
                f"{dec}/regime_meta_calibrator.json contains disallowed pools: {bad_meta}"
            )
        meta_calibrators[dec] = meta_dec
        ordering_manifests[dec] = _read_json_required(dec_dir / "dual_stage_ordering_manifest.json")
        if (dec_dir / "dual_stage_live" / "meta.json").is_file():
            from horsetrack.countries.japan.bets import live_bundle_fit as lbf

            dual_stage_models[dec] = lbf.DualStageLiveModel.load(dec_dir / "dual_stage_live")
        if (dec_dir / "pair_final_odds_live" / "meta.json").is_file():
            from horsetrack.countries.japan.bets import live_bundle_fit as lbf

            pair_drift_models[dec] = lbf.PairFinalOddsLiveModel.load(
                dec_dir / "pair_final_odds_live"
            )
        if (dec_dir / "place_meta.json").is_file() and (dec_dir / "place_gbm.txt").is_file():
            from horsetrack.countries.japan.bets import live_bundle_fit as lbf

            place_models[dec] = lbf.PlaceLiveModel.load(dec_dir)
        if (dec_dir / "dml_model.json").is_file():
            from horsetrack.countries.japan.bets import live_bundle_fit as lbf

            dml_models[dec] = lbf.load_dml_model_json(dec_dir / "dml_model.json")
        if (dec_dir / "trio_v4_live.json").is_file():
            trio_v4_models[dec] = _read_json_required(dec_dir / "trio_v4_live.json")

    return PlaybookBundle(
        bundle_dir=resolved,
        live_spec=live_spec,
        pool_depths_vhat=pool_depths_vhat,
        meta_calibrators=meta_calibrators,
        ordering_manifests=ordering_manifests,
        manifest=manifest,
        dual_stage_models=dual_stage_models,
        pair_drift_models=pair_drift_models,
        place_models=place_models,
        dml_models=dml_models,
        trio_v4_models=trio_v4_models,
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
    return float(np.clip((c1 - 1.0) / denom, 0.0, 1.0))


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
    """Load same-day completed race results from JSON, JSONL(.gz), or Parquet (gated by D14)."""
    from horsetrack.core.eval.holdout import is_holdout_day

    if race_date is not None and is_holdout_day("japan", race_date):
        return pd.DataFrame()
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
    `day_dir` live results files, or the processed JRA-VAN/JRA store (strictly suppressed on D14
    holdout days)."""
    from horsetrack.core.eval.holdout import is_holdout_day

    if is_holdout_day("japan", race_date):
        return None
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
    strict_cutoff_avail: bool = False,
    allowed_pools: frozenset[str] = LOCKED_POOL_SET,
) -> tuple[
    dict[str, dict[str, tuple[float, float | None, datetime]]],
    frozenset[int],
    dict[str, datetime],
]:
    """Extract latest locked-pool prices for `race_id` with `avail <= as_of_utc` (and
    `avail <= cutoff_utc` when `strict_cutoff_avail=True`) and `board_ts <= cutoff_utc`."""
    avail_cap = min(as_of_utc, cutoff_utc) if strict_cutoff_avail else as_of_utc
    best: dict[tuple[str, str], tuple[datetime, datetime, Mapping[str, Any]]] = {}
    for row in odds_rows:
        if str(row.get("race_id") or "") != race_id:
            continue
        pool = str(row.get("pool") or "")
        if pool not in allowed_pools:
            continue
        comb = row.get("combination")
        if comb is None or comb == odds_log.POOL_TOTAL:
            continue
        avail, board_ts = _row_timestamps(row)
        if avail is None or board_ts is None:
            continue
        if avail > avail_cap or board_ts > cutoff_utc:
            continue
        key = (pool, str(comb).strip())
        prev = best.get(key)
        if prev is None or (board_ts, avail) >= (prev[0], prev[1]):
            best[key] = (board_ts, avail, row)

    boards: dict[str, dict[str, tuple[float, float | None, datetime]]] = {
        p: {} for p in allowed_pools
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

    # Drop scratched runners from WIN/PLACE and their QUINELLA/TRIO combinations
    if scratched:
        for p_single in ("WIN", "PLACE"):
            if p_single in boards:
                for h in scratched:
                    boards[p_single].pop(str(h), None)
        for multi_p in ("QUINELLA", "TRIO"):
            if multi_p not in boards:
                continue
            for comb_key in list(boards[multi_p]):
                norm_sep = comb_key.replace("－", ",").replace("-", ",")
                try:
                    parts = [int(x) for x in norm_sep.split(",")]
                except ValueError:
                    continue
                if any(h in scratched for h in parts):
                    boards[multi_p].pop(comb_key, None)

    return boards, frozenset(scratched), pool_latest_ts


def _parse_triple_key(comb: str) -> tuple[int, int, int] | None:
    cleaned = comb.replace("－", ",").replace("-", ",")
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) != 3:
        return None
    try:
        a, b, c = sorted((int(parts[0]), int(parts[1]), int(parts[2])))
    except ValueError:
        return None
    if a < 1 or a == b or b == c:
        return None
    return a, b, c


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
    logp = (1.0 - a) * np.log(np.clip(q_pool, 1e-12, 1.0)) + a * np.log(np.clip(po, 1e-12, 1.0))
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
    base_rate = float(lft.POOL_RATES.get(pool, 0.75))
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
    if arch == "v4_2d_hinge_0ab":
        from horsetrack.countries.japan.studies import wide_trio_v4 as wtv4

        work["v4_odds_band"] = wtv4._classify_v4_odds_bands_vec(
            pool, work["odds_eff_d"].to_numpy(dtype=float)
        )
        x_cur, _, _, _ = wtv4._build_v4_pool_2d_design(
            work,
            pool=pool,
            place_fine=bool(meta_entry.get("place_fine", True)),
            cont_stats=cont_stats,
        )
        max_ev_post = 2.00 if pool in ("FORECAST", "TRIO") else rmc.MAX_EV_POST
    else:
        x_cur, _, _, _ = rmc._build_2d_design(
            work, architecture=arch, pool=pool, cont_stats=cont_stats
        )
        max_ev_post = rmc.MAX_EV_POST
    theta = np.asarray(meta_entry["theta"], dtype=float)
    if x_cur.shape[1] != len(theta):
        raise ValueError(
            f"meta-calibrator design dim mismatch for {pool}: {x_cur.shape[1]} != {len(theta)}"
        )

    ev_raw_cur = work["ev_raw"].to_numpy(dtype=float)
    ev_pred = x_cur @ theta
    ev_out = np.where(
        np.isfinite(ev_raw_cur),
        np.clip(ev_pred, rmc.MIN_EV_POST, max_ev_post),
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
    drift_var = (
        np.square(sig_drift)
        if arch in (rmc.ARCH_CONT_2D_FULL_0AB, "v4_2d_hinge_0ab")
        else np.zeros(n)
    )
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


def _resolve_active_clock(bundle: PlaybookBundle) -> dict[str, tuple[tuple[str, ...], float]]:
    two_pass = bundle.live_spec.get("two_pass_clock")
    if isinstance(two_pass, Mapping) and two_pass:
        out: dict[str, tuple[tuple[str, ...], float]] = {}
        for dec_k, pools_v in two_pass.items():
            dk = str(dec_k)
            if dk in PASS_HORIZONS and isinstance(pools_v, (list, tuple)) and pools_v:
                out[dk] = (tuple(str(p) for p in pools_v), PASS_HORIZONS[dk][1])
        if out:
            return out
    return dict(PASS_HORIZONS)


def _compute_live_market_features_for_race(
    *,
    race_id: str,
    race_date_str: str,
    post_dt: datetime,
    horse_nos: Sequence[int],
    horse_ids: Sequence[str],
    brackets_list: Sequence[int],
    odds_rows: Iterable[Mapping[str, Any]],
    cutoff_utc: datetime,
    avail_cap_utc: datetime,
    pass_horizon: str,
) -> pd.DataFrame | None:
    """Compute the 211 live `market` concept features for `race_id` at `pass_horizon` strictly from
    causal logged odds rows (`avail <= avail_cap_utc` and `board_ts <= cutoff_utc`)."""
    if not horse_nos or pass_horizon not in ("T-3", "T-10", "BET"):
        return None
    pool_alias = {"WIDE": "QUINELLA_PLACE", "EXACTA": "FORECAST"}
    valid_pools = {
        "WIN",
        "PLACE",
        "QUINELLA",
        "BRACKET_QUINELLA",
        "QUINELLA_PLACE",
        "FORECAST",
        "TRIO",
    }
    log_records: list[dict[str, Any]] = []
    has_page_clock = False
    for row in odds_rows:
        if str(row.get("race_id") or "") != race_id:
            continue
        raw_p = str(row.get("pool") or "")
        pool = pool_alias.get(raw_p, raw_p)
        if pool not in valid_pools:
            continue
        avail, board_ts = _row_timestamps(row)
        if avail is None or board_ts is None:
            continue
        if avail > avail_cap_utc or board_ts > cutoff_utc:
            continue
        src_upd = row.get("source_update_utc")
        fetched = row.get("fetched_utc") or row.get("snapshot_utc")
        snap = row.get("snapshot_utc") or fetched
        if src_upd is not None and fetched is not None:
            has_page_clock = True
        log_records.append(
            {
                "race_id": race_id,
                "pool": pool,
                "combination": row.get("combination"),
                "snapshot_utc": snap,
                "fetched_utc": fetched,
                "source_update_utc": src_upd,
                "odds": row.get("odds"),
                "odds_hi": row.get("odds_hi"),
                "status_raw": row.get("status_raw"),
            }
        )
    if not log_records or not has_page_clock:
        return None
    try:
        from horsetrack.countries.japan.features import market as mkt_feat

        n_r = len(horse_nos)
        card_df = pd.DataFrame(
            {
                "race_id": [race_id] * n_r,
                "horse_id": [str(h) for h in horse_ids],
                "horse_no": [int(h) for h in horse_nos],
                "race_date": [race_date_str] * n_r,
                "post_utc": [post_dt.astimezone(UTC).isoformat()] * n_r,
                "bracket": [int(b) for b in brackets_list],
            }
        )
        logs_df = pd.DataFrame(log_records)
        mkt_out = mkt_feat.live({"card": card_df, "logs": logs_df}, pass_horizon)
        if mkt_out is None or mkt_out.empty:
            return None
        feat_cols = [f.name for f in mkt_feat.FEATURES if f.name in mkt_out.columns]
        keep_cols = [c for c in ("horse_no", "horse_id", *feat_cols) if c in mkt_out.columns]
        out_df = mkt_out[keep_cols].copy()
        out_df["horse_no"] = [int(h) for h in horse_nos]
        return out_df
    except Exception:
        log.warning("%s: market.live enrichment failed; returning None", race_id)
        return None


def _update_live_jrdb_market_gaps(
    df: pd.DataFrame,
    *,
    horse_nos: Sequence[int],
    win_odds: Mapping[int, float] | None,
) -> pd.DataFrame:
    """Recompute live JRDB base-odds ratios and index-vs-price rank gaps against current causal
    `win_odds` using the exact registered feature names in `features/jrdb.py` and
    `features/jrdb_joa.py`."""
    if not win_odds or df.empty:
        return df
    work = df.copy()
    odds_arr = np.array(
        [
            float(win_odds[h]) if (h in win_odds and float(win_odds[h]) > 0.0) else np.nan
            for h in horse_nos
        ],
        dtype=float,
    )
    priced = np.isfinite(odds_arr) & (odds_arr > 0.0)
    if not priced.any():
        return work

    for base_col, ratio_col in (
        ("jrdb_kyi_base_odds", "jrdb_base_odds_log_ratio"),
        ("jrdb_joa_base_odds", "jrdb_joa_base_odds_log_ratio"),
    ):
        if base_col in work.columns:
            base_v = pd.to_numeric(work[base_col], errors="coerce").to_numpy(dtype=float)
            both = priced & np.isfinite(base_v) & (base_v > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                work[ratio_col] = np.where(
                    both, np.log(np.where(both, base_v / odds_arr, 1.0)), np.nan
                )

    for idx_col, gap_col in (
        ("jrdb_kyi_idm", "jrdb_idm_rank_gap"),
        ("jrdb_kyi_total_index", "jrdb_total_index_rank_gap"),
        ("jrdb_joa_cid", "jrdb_joa_cid_rank_gap"),
        ("jrdb_joa_ls_index", "jrdb_joa_ls_index_rank_gap"),
    ):
        if idx_col in work.columns:
            val_s = pd.to_numeric(work[idx_col], errors="coerce")
            valid = pd.Series(priced, index=work.index) & val_s.notna()
            if bool(valid.any()):
                idx_rank = val_s.where(valid).rank(ascending=False, method="min")
                prc_rank = pd.Series(odds_arr, index=work.index).where(valid).rank(method="min")
                work[gap_col] = (idx_rank - prc_rank).where(valid).to_numpy(dtype=float)
    return work


def _align_live_runner_features(
    runner_features: pd.DataFrame,
    *,
    race_id: str,
    horse_nos: list[int],
    horse_ids: list[str],
    brackets_list: list[int],
    q_win_arr: np.ndarray,
    q_win_t10_map: Mapping[int, float],
    bias: IntradayTrackBias,
    draw_ae_by_h: Mapping[int, float],
    front_ae_by_h: Mapping[int, float],
    venue: str,
    race_no: int,
    race_date_str: str,
    meta: Mapping[str, Any],
    pass_horizon: str = "T-3",
    win_odds: Mapping[int, float] | None = None,
    mkt_live_df: pd.DataFrame | None = None,
    live_going: str | None = None,
    live_weather: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    df = runner_features.copy()
    if "race_id" in df.columns:
        sub = df[df["race_id"].astype(str) == race_id]
        if not sub.empty:
            df = sub.copy()

    # Only synthetic parity-test fixtures carry both `speed_fig` and `workout_idx`; real 13-concept
    # frames (even when caching `win_ln_share_t3`) MUST run per-pass market, weigh-in, JRDB-gap,
    # going, and field_relative refreshes!
    is_synthetic_parity_frame = "speed_fig" in df.columns and "workout_idx" in df.columns
    mkt_by_hno: dict[int, Mapping[str, Any]] = {}
    if mkt_live_df is not None and not mkt_live_df.empty and not is_synthetic_parity_frame:
        for _, m_row in mkt_live_df.iterrows():
            try:
                mkt_by_hno[int(m_row["horse_no"])] = m_row.to_dict()
            except (KeyError, TypeError, ValueError):
                pass

    by_hno: dict[int, pd.Series] = {}
    by_hid: dict[str, pd.Series] = {}
    if "horse_no" in df.columns:
        for _, r_row in df.iterrows():
            try:
                by_hno[int(r_row["horse_no"])] = r_row
            except (TypeError, ValueError):
                pass
    if "horse_id" in df.columns:
        for _, r_row in df.iterrows():
            by_hid[str(r_row["horse_id"])] = r_row

    raw_weights = (
        meta.get("runner_weights") if isinstance(meta.get("runner_weights"), Mapping) else {}
    )
    raw_act_wts = (
        meta.get("actual_weights") if isinstance(meta.get("actual_weights"), Mapping) else {}
    )
    aligned_rows: list[dict[str, Any]] = []
    n = len(horse_nos)
    for i, (h_no, h_id, brk) in enumerate(zip(horse_nos, horse_ids, brackets_list, strict=True)):
        src = by_hno.get(h_no)
        if src is None:
            src = by_hid.get(h_id)
        rec = dict(src.to_dict()) if src is not None else {}
        cached_t3_val = pd.to_numeric(
            pd.Series([rec.get("win_ln_share_t3")]), errors="coerce"
        ).iloc[0]
        if h_no in mkt_by_hno:
            for mk_col, mk_val in mkt_by_hno[h_no].items():
                if mk_col not in ("horse_no", "horse_id"):
                    rec[mk_col] = mk_val
            if pass_horizon == "BET" and np.isfinite(cached_t3_val):
                new_t3 = pd.to_numeric(
                    pd.Series([rec.get("win_ln_share_t3")]), errors="coerce"
                ).iloc[0]
                if not np.isfinite(new_t3):
                    rec["win_ln_share_t3"] = float(cached_t3_val)
        rec["race_id"] = race_id
        rec["race_date"] = race_date_str
        rec["venue"] = venue
        rec["race_no"] = race_no
        rec["horse_no"] = h_no
        rec["horse_id"] = h_id
        rec["bracket"] = brk
        rec["field_size"] = n
        rec.setdefault("surface", meta.get("surface", "turf"))
        rec.setdefault("race_class", meta.get("race_class", ""))
        rec.setdefault("race_class_raw", meta.get("race_class_raw", ""))
        rec.setdefault("weight_type", meta.get("weight_type", "set"))
        rec.setdefault("is_filly_only", 1.0 if bool(meta.get("is_filly_only", False)) else 0.0)
        if not is_synthetic_parity_frame:
            act_w = raw_act_wts.get(h_no, raw_act_wts.get(str(h_no)))
            if act_w is not None:
                try:
                    aw_f = float(act_w)
                    if math.isfinite(aw_f) and aw_f > 30.0:
                        rec["actual_wt_kg"] = aw_f
                except (TypeError, ValueError):
                    pass
            w_pair = raw_weights.get(h_no, raw_weights.get(str(h_no)))
            if isinstance(w_pair, (list, tuple)) and len(w_pair) >= 1 and w_pair[0] is not None:
                try:
                    wt_live = float(w_pair[0])
                except (TypeError, ValueError):
                    wt_live = math.nan
                if math.isfinite(wt_live) and wt_live > 200.0:
                    bw_newest = pd.to_numeric(
                        pd.Series([rec.get("_bw_newest_prev")]), errors="coerce"
                    ).iloc[0]
                    bw_mshift = pd.to_numeric(
                        pd.Series([rec.get("_bw_mean_shift")]), errors="coerce"
                    ).iloc[0]
                    bw_spread = pd.to_numeric(
                        pd.Series([rec.get("_bw_spread")]), errors="coerce"
                    ).iloc[0]
                    bw_cnt = pd.to_numeric(pd.Series([rec.get("_bw_count")]), errors="coerce").iloc[
                        0
                    ]
                    old_wt_prev = pd.to_numeric(
                        pd.Series([rec.get("body_wt_kg")]), errors="coerce"
                    ).iloc[0]
                    rec["body_wt_kg"] = wt_live
                    if np.isfinite(bw_cnt):
                        rec["first_weigh_in"] = 1.0 if float(bw_cnt) == 0.0 else 0.0
                    if np.isfinite(bw_newest):
                        chg_exact = float(wt_live - float(bw_newest))
                        m_shift = float(bw_mshift) if np.isfinite(bw_mshift) else 0.0
                        dev_exact = float(chg_exact - m_shift)
                        rec["body_wt_change_kg"] = chg_exact
                        rec["body_wt_dev_kg"] = dev_exact
                        if (
                            np.isfinite(bw_cnt)
                            and float(bw_cnt) >= 2.0
                            and np.isfinite(bw_spread)
                            and float(bw_spread) > 0.0
                        ):
                            rec["body_wt_z"] = dev_exact / float(bw_spread)
                        else:
                            rec["body_wt_z"] = math.nan
                    elif np.isfinite(bw_cnt) and float(bw_cnt) == 0.0:
                        rec["body_wt_change_kg"] = math.nan
                        rec["body_wt_dev_kg"] = math.nan
                        rec["body_wt_z"] = math.nan
                    else:
                        old_wt = old_wt_prev
                        old_dev = pd.to_numeric(
                            pd.Series([rec.get("body_wt_dev_kg")]), errors="coerce"
                        ).iloc[0]
                        old_z = pd.to_numeric(
                            pd.Series([rec.get("body_wt_z")]), errors="coerce"
                        ).iloc[0]
                        if len(w_pair) >= 2 and w_pair[1] is not None:
                            try:
                                chg_f = float(w_pair[1])
                                if math.isfinite(chg_f):
                                    rec["body_wt_change_kg"] = chg_f
                            except (TypeError, ValueError):
                                pass
                        if np.isfinite(old_wt) and np.isfinite(old_dev):
                            prior_mean = float(old_wt - old_dev)
                            new_dev = float(wt_live - prior_mean)
                            rec["body_wt_dev_kg"] = new_dev
                            if np.isfinite(old_z) and abs(float(old_z)) > 1e-6:
                                prior_sd = abs(float(old_dev) / float(old_z))
                                if prior_sd > 0.0:
                                    rec["body_wt_z"] = new_dev / prior_sd
            if live_weather:
                for wk_k, wk_v in live_weather.items():
                    if wk_k in ("precip_mm", "precipitation_mm", "temp_c", "wind_ms"):
                        rec[f"live_weather_{wk_k}"] = float(wk_v)

        q_cur = float(np.clip(q_win_arr[i], 1e-12, 1.0))
        ln_q_cur = float(np.log(q_cur))
        rec["q"] = q_cur
        rec["ln_q"] = ln_q_cur
        cur_t3 = pd.to_numeric(pd.Series([rec.get("win_ln_share_t3")]), errors="coerce").iloc[0]
        if pass_horizon == "T-3" and not (h_no in mkt_by_hno and np.isfinite(cur_t3)):
            rec["win_ln_share_t3"] = ln_q_cur
        elif not np.isfinite(cur_t3):
            rec["win_ln_share_t3"] = ln_q_cur
        cur_t10 = pd.to_numeric(pd.Series([rec.get("win_ln_share_t10")]), errors="coerce").iloc[0]
        if not np.isfinite(cur_t10) and h_no in q_win_t10_map and q_win_t10_map[h_no] > 0.0:
            rec["win_ln_share_t10"] = float(np.log(max(q_win_t10_map[h_no], 1e-12)))
        rec["intraday_prior_races"] = float(bias.prior_races)
        rec["intraday_draw_bias"] = float(bias.draw_bias)
        rec["intraday_front_bias"] = float(bias.front_bias)
        rec["intraday_draw_ae"] = float(draw_ae_by_h.get(h_no, 0.0))
        rec["intraday_front_ae"] = float(front_ae_by_h.get(h_no, 0.0))
        aligned_rows.append(rec)

    aligned_df = pd.DataFrame(aligned_rows)
    if not is_synthetic_parity_frame and not aligned_df.empty:
        aligned_df = _update_live_jrdb_market_gaps(
            aligned_df, horse_nos=horse_nos, win_odds=win_odds
        )
        try:
            from horsetrack.countries.japan.bets import live_bundle_fit as lbf

            g_map = {race_id: str(live_going)} if live_going else None
            aligned_df = lbf.finalize_live_day_derived_features(
                aligned_df,
                race_date=date.fromisoformat(race_date_str),
                live_going_by_race=g_map,
            )
        except Exception:
            log.debug("%s: finalize_live_day_derived_features skipped", race_id)
    return aligned_df


def load_runner_features(path: Path | str) -> pd.DataFrame:
    """Load per-runner live feature rows from Parquet, JSON, or JSONL(.gz)."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"runner features file not found: {resolved}")
    suffixes = [s.lower() for s in resolved.suffixes]
    if suffixes and suffixes[-1] == ".parquet":
        return pd.read_parquet(resolved)
    if suffixes[-2:] == [".jsonl", ".gz"] or (suffixes and suffixes[-1] == ".jsonl"):
        return pd.DataFrame(list(_read_jsonl_objects(resolved)))
    if suffixes and suffixes[-1] == ".json":
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return pd.DataFrame(raw)
        if isinstance(raw, Mapping) and isinstance(raw.get("rows"), list):
            return pd.DataFrame(raw["rows"])
    raise ValueError(f"unsupported runner features format: {resolved}")


def _resolve_day_runner_features(
    race_date: date,
    *,
    bundle: PlaybookBundle,
    day_dir: Path | None,
    runner_features: pd.DataFrame | None,
    runner_features_path: Path | str | None,
) -> pd.DataFrame | None:
    if runner_features is not None:
        return runner_features
    if runner_features_path is not None:
        return load_runner_features(runner_features_path)
    day_str = race_date.isoformat()
    candidates: list[Path] = []
    if day_dir is not None:
        for ext in (".parquet", ".jsonl.gz", ".jsonl", ".json"):
            candidates.append(day_dir / f"runner_features{ext}")
            candidates.append(day_dir / f"runner_features_T-3{ext}")
    for ext in (".parquet", ".jsonl.gz", ".jsonl", ".json"):
        candidates.append(bundle.bundle_dir / f"runner_features_{day_str}{ext}")
        candidates.append(bundle.bundle_dir / "T-3" / f"runner_features_{day_str}{ext}")
    for cand in candidates:
        if cand.is_file():
            return load_runner_features(cand)
    if bool(bundle.live_spec.get("require_full_parity", False)):
        from horsetrack.countries.japan.bets import live_bundle_fit as lbf

        loaded = lbf.build_live_day_runner_features(race_date, day_dir=day_dir, decision="T-3")
        if not loaded.empty:
            return loaded
    return None


def _solve_v3_stakes_fallback(
    cands: pd.DataFrame,
    *,
    ord_card: cp.RaceOrderingCard,
    policy: str,
    kappa_vec: np.ndarray,
    max_stake_yen: int,
    max_tickets: int,
    max_win_dutch: int,
    max_waku_dutch: int,
    risk_scale_yen: float,
) -> np.ndarray:
    """Self-contained 4-pool marginal concave-utility solver used if `dynamic_staking_v3` is
    not yet imported on the branch; delegates directly to `dynamic_staking_v3` when present."""
    try:
        from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3

        u1 = np.asarray(ord_card.u, dtype=float)
        u2 = ord_card.gammas[0] * u1
        u3 = ord_card.gammas[1] * u1
        v3_card = ds3.DualStageOrderingCard(
            u1=u1,
            u2=u2,
            u3=u3,
            psi=np.zeros((len(u1), len(u1)), dtype=float),
            horse_ids=ord_card.horse_ids,
            horse_nos=ord_card.horse_nos,
            brackets=ord_card.brackets,
            k_places=ord_card.k_places,
        )
        kap_map = {str(p): float(kappa_vec[i]) for i, p in enumerate(cands["pool"].astype(str))}
        return ds3.solve_race_stakes_v3(
            cands,
            ord_card=v3_card,
            flat_1000=policy == ds2.POLICY_FLAT_1000,
            kappa_by_pool=kap_map,
            risk_scale_yen=risk_scale_yen,
            max_stake_yen=max_stake_yen,
            max_tickets=max_tickets,
            pool_caps={
                "WIN": int(max_win_dutch),
                "BRACKET_QUINELLA": int(max_waku_dutch),
                "PLACE": 1,
                "QUINELLA": 1,
            },
        )
    except ImportError:
        pass

    m = len(cands)
    if m == 0:
        return np.zeros(0, dtype=int)
    ev = cands["ev_meta_post"].to_numpy(float)
    se = cands["se_meta_est"].to_numpy(float)
    dml = cands["conf_dml"].to_numpy(float)
    fl = cands["floor_bound"].fillna(False).to_numpy(bool)
    r_lcb = ev - kappa_vec * se
    elig = (~fl) & np.isfinite(r_lcb) & (r_lcb > 1.0) & (dml > 0.0)
    if not elig.any():
        return np.zeros(m, dtype=int)

    cap_by_pool = {
        "WIN": int(max_win_dutch),
        "BRACKET_QUINELLA": int(max_waku_dutch),
        "PLACE": 1,
        "QUINELLA": 1,
    }
    if policy == ds2.POLICY_FLAT_1000:
        out_f = np.zeros(m, dtype=int)
        order = sorted(
            np.flatnonzero(elig).tolist(),
            key=lambda i: (-r_lcb[i], str(cands["pool"].iloc[i]), str(cands["ticket_key"].iloc[i])),
        )
        counts: dict[str, int] = {}
        picked = 0
        for idx_i in order:
            p_n = str(cands["pool"].iloc[idx_i])
            if counts.get(p_n, 0) >= cap_by_pool.get(p_n, 1):
                continue
            out_f[idx_i] = min(1_000, max_stake_yen)
            counts[p_n] = counts.get(p_n, 0) + 1
            picked += 1
            if picked >= max_tickets:
                break
        return out_f

    cov_al, _ = cp.ticket_covariance_race(
        cands,
        u=ord_card.u,
        gammas=ord_card.gammas,
        horse_ids=ord_card.horse_ids,
        horse_nos=ord_card.horse_nos,
        brackets=ord_card.brackets,
        k_places=ord_card.k_places,
    )
    om_ep = ds2._shared_anchor_epistemic_cov(cands, se)
    omega = cov_al + om_ep
    odds_e = np.maximum(1.1, cands["odds_eff_d"].to_numpy(float))
    v_hat = np.maximum(100_000.0, cands["v_hat_pool"].to_numpy(float))
    p_rate = cands["payout_rate_race"].to_numpy(float)
    w_est = np.maximum((p_rate * v_hat) / odds_e, 100.0)
    grid = np.arange(100, max_stake_yen + 100, 100, dtype=float)
    inv_2tau = 1.0 / (2.0 * max(float(risk_scale_yen), 1_000.0))

    solo_u = np.full(m, -np.inf, dtype=float)
    for idx_i in np.flatnonzero(elig):
        imp = np.minimum((1.0 + grid / v_hat[idx_i]) / (1.0 + grid / w_est[idx_i]), 1.0)
        u_v = grid * (r_lcb[idx_i] * imp - 1.0) - inv_2tau * omega[idx_i, idx_i] * np.square(grid)
        b_u = float(np.max(u_v))
        if b_u > 0.0:
            solo_u[idx_i] = b_u
    pos_cand = [i for i in np.flatnonzero(elig).tolist() if solo_u[i] > 0.0]
    if not pos_cand:
        return np.zeros(m, dtype=int)
    pos_cand.sort(
        key=lambda i: (
            -solo_u[i],
            -r_lcb[i],
            str(cands["pool"].iloc[i]),
            str(cands["ticket_key"].iloc[i]),
        )
    )

    s_vec = np.zeros(m, dtype=float)
    counts = {}
    active_set: list[int] = []
    grid_full = np.arange(0, max_stake_yen + 100, 100, dtype=float)

    def _u_tot(sv: np.ndarray) -> float:
        nz = np.flatnonzero(sv > 0.0)
        if len(nz) == 0:
            return 0.0
        ps: dict[str, float] = {}
        for i in nz:
            pn = str(cands["pool"].iloc[i])
            ps[pn] = ps.get(pn, 0.0) + float(sv[i])
        g_sum = 0.0
        for i in nz:
            pn = str(cands["pool"].iloc[i])
            imp_i = min((1.0 + ps[pn] / v_hat[i]) / (1.0 + sv[i] / w_est[i]), 1.0)
            g_sum += float(sv[i] * (r_lcb[i] * imp_i - 1.0))
        sub_s = sv[nz]
        pen = float(sub_s @ omega[np.ix_(nz, nz)] @ sub_s) * inv_2tau
        return g_sum - pen

    while len(active_set) < max_tickets:
        cur_u = _u_tot(s_vec)
        best_gain = 0.0
        best_idx = -1
        best_stake = 0.0
        for idx_i in pos_cand:
            if idx_i in active_set:
                continue
            pn = str(cands["pool"].iloc[idx_i])
            if counts.get(pn, 0) >= cap_by_pool.get(pn, 1):
                continue
            s_other = float(sum(s_vec[j] for j in active_set if str(cands["pool"].iloc[j]) == pn))
            imp_v = np.minimum(
                (1.0 + (s_other + grid) / v_hat[idx_i]) / (1.0 + grid / w_est[idx_i]), 1.0
            )
            cross = float(np.dot(omega[idx_i, :], s_vec))
            u_cand = grid * (r_lcb[idx_i] * imp_v - 1.0) - inv_2tau * (
                omega[idx_i, idx_i] * np.square(grid) + 2.0 * cross * grid
            )
            k_best = int(np.argmax(u_cand))
            trial = s_vec.copy()
            trial[idx_i] = grid[k_best]
            gain = _u_tot(trial) - cur_u
            if gain > best_gain + 1e-9:
                best_gain = gain
                best_idx = idx_i
                best_stake = float(grid[k_best])
        if best_idx < 0:
            break
        active_set.append(best_idx)
        s_vec[best_idx] = best_stake
        pn_b = str(cands["pool"].iloc[best_idx])
        counts[pn_b] = counts.get(pn_b, 0) + 1
        for _ in range(12):
            changed = False
            for j in active_set:
                old_v = s_vec[j]
                pn_j = str(cands["pool"].iloc[j])
                s_oth = float(
                    sum(
                        s_vec[q]
                        for q in active_set
                        if q != j and str(cands["pool"].iloc[q]) == pn_j
                    )
                )
                imp_f = np.minimum(
                    (1.0 + (s_oth + grid_full) / v_hat[j]) / (1.0 + grid_full / w_est[j]), 1.0
                )
                cr_j = float(np.dot(omega[j, :], s_vec) - omega[j, j] * old_v)
                uf = grid_full * (r_lcb[j] * imp_f - 1.0) - inv_2tau * (
                    omega[j, j] * np.square(grid_full) + 2.0 * cr_j * grid_full
                )
                new_v = float(grid_full[int(np.argmax(uf))])
                if new_v != old_v:
                    s_vec[j] = new_v
                    changed = True
            if not changed:
                break

    return np.round(s_vec).astype(int)


def score_live_race(
    race_id: str,
    *,
    post_utc: datetime,
    odds_rows: Iterable[Mapping[str, Any]],
    bundle: PlaybookBundle,
    pass_horizon: str,
    as_of_utc: datetime,
    policy: str = "aggressive",
    max_stake_yen: int | None = None,
    kappa_lcb: float | None = None,
    prior_t3_slips: Sequence[Mapping[str, Any]] | None = None,
    runner_scores: Mapping[int | str, float] | None = None,
    runner_features: pd.DataFrame | None = None,
    race_meta: Mapping[str, Any] | None = None,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    boost_calendar: takeout.BoostCalendar | None = None,
    max_board_age_s: float = DEFAULT_MAX_BOARD_AGE_S,
    models: Any = None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
    strict_cutoff_avail: bool | None = None,
    return_candidates: bool = False,
) -> Any:
    """Score one live JRA race at `pass_horizon` (`'T-3'` or `'BET'`) using strict `as_of_utc`
    causality, shared `0a + 0b + Place + #1359 DML + #1370` parity models when bundled, and
    dynamic concave-impact covariance staking (`v3` or `v2`)."""
    if pass_horizon not in PASS_HORIZONS:
        raise ValueError(
            f"unknown pass_horizon {pass_horizon!r}; expected one of {tuple(PASS_HORIZONS)}"
        )
    eff_max_stake = (
        int(bundle.live_spec.get("max_stake_yen", 10_000))
        if max_stake_yen is None
        else max_stake_yen
    )
    user_policy, ds2_policy, cap_yen = _validate_policy_and_cap(policy, eff_max_stake)
    override_kappa = _validate_kappa_lcb(kappa_lcb)
    race_date_str, venue, race_no = _parse_race_id_parts(race_id)
    post_dt = _utc_dt(post_utc)
    as_of_dt = _utc_dt(as_of_utc)
    meta = dict(race_meta) if race_meta is not None else {}

    def _ret_empty() -> Any:
        return ([], pd.DataFrame()) if return_candidates else []

    if bool(meta.get("is_jump", False)):
        return _ret_empty()

    active_clock = _resolve_active_clock(bundle)
    if pass_horizon not in active_clock:
        return _ret_empty()
    target_pools, offset_s = active_clock[pass_horizon]
    cutoff_utc = min(as_of_dt, post_dt - timedelta(seconds=offset_s))
    strict_avail = (
        bool(strict_cutoff_avail)
        if strict_cutoff_avail is not None
        else bool(bundle.live_spec.get("strict_cutoff_avail", False))
    )
    require_parity = bool(bundle.live_spec.get("require_full_parity", False))
    if require_parity:
        if pass_horizon not in bundle.dual_stage_models or pass_horizon not in bundle.dml_models:
            raise ValueError(
                "require_full_parity=True but bundle lacks dual_stage_live or dml_model "
                f"at {pass_horizon}"
            )
        if runner_features is None or runner_features.empty:
            raise ValueError(
                "require_full_parity=True requires non-empty runner_features "
                "for live 0a/DML scoring"
            )

    staking_ver = str(bundle.live_spec.get("staking_version", "v2"))
    allowed_live_pools = V4_LIVE_POOL_SET if staking_ver == "v4" else LOCKED_POOL_SET
    odds_list = list(odds_rows)
    boards, scratched, _pool_latest_ts = _extract_live_boards(
        odds_list,
        race_id=race_id,
        as_of_utc=as_of_dt,
        cutoff_utc=cutoff_utc,
        max_board_age_s=max_board_age_s,
        strict_cutoff_avail=strict_avail,
        allowed_pools=allowed_live_pools,
    )
    if not any(boards.get(p) for p in target_pools):
        return _ret_empty()

    # Optional T-10 (post - 600s) boards for live flow_align and 0b delta_ln_q_t10_t3
    t10_cutoff = min(cutoff_utc, post_dt - timedelta(seconds=600.0))
    boards_t10, _, _ = _extract_live_boards(
        odds_list,
        race_id=race_id,
        as_of_utc=as_of_dt,
        cutoff_utc=t10_cutoff,
        max_board_age_s=None,
        strict_cutoff_avail=strict_avail,
        allowed_pools=allowed_live_pools,
    )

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
    if not runner_set and runner_features is not None and "horse_no" in runner_features.columns:
        runner_set = {
            int(h)
            for h in pd.to_numeric(runner_features["horse_no"], errors="coerce")
            .dropna()
            .astype(int)
        }
    card_scratched = {
        int(h)
        for h in (meta.get("scratched_runners") or ())
        if isinstance(h, (int, str)) and str(h).isdigit()
    }
    all_scratched = set(scratched) | card_scratched
    if card_scratched:
        for h_sc in card_scratched:
            win_odds.pop(h_sc, None)
            place_odds.pop(h_sc, None)
            for p_s in ("WIN", "PLACE"):
                if p_s in boards:
                    boards[p_s].pop(str(h_sc), None)
        for multi_p in ("QUINELLA", "TRIO"):
            if multi_p in boards:
                for comb_k in list(boards[multi_p]):
                    parts_k = [int(x) for x in comb_k.replace("-", ",").split(",") if x.isdigit()]
                    if any(x in card_scratched for x in parts_k):
                        boards[multi_p].pop(comb_k, None)
    runner_set -= all_scratched
    scratched = frozenset(all_scratched)
    horse_nos = sorted(h for h in runner_set if h >= 1)
    n_runners = len(horse_nos)
    if n_runners < 2:
        return _ret_empty()

    raw_hids = meta.get("horse_ids") if isinstance(meta.get("horse_ids"), Mapping) else {}
    if (
        not raw_hids
        and runner_features is not None
        and {"horse_no", "horse_id"}.issubset(runner_features.columns)
    ):
        rf_sub = (
            runner_features[runner_features["race_id"].astype(str) == race_id]
            if "race_id" in runner_features.columns
            else runner_features
        )
        raw_hids = {
            int(hn): str(hi)
            for hn, hi in zip(
                pd.to_numeric(rf_sub["horse_no"], errors="coerce").fillna(0).astype(int),
                rf_sub["horse_id"].astype(str),
                strict=True,
            )
            if int(hn) >= 1
        }
    horse_ids = [str(raw_hids.get(h, raw_hids.get(str(h), f"h{h:02d}"))) for h in horse_nos]
    hno_to_hid = dict(zip(horse_nos, horse_ids, strict=True))

    raw_brks = meta.get("brackets") if isinstance(meta.get("brackets"), Mapping) else {}
    if (
        not raw_brks
        and runner_features is not None
        and {"horse_no", "bracket"}.issubset(runner_features.columns)
    ):
        rf_sub = (
            runner_features[runner_features["race_id"].astype(str) == race_id]
            if "race_id" in runner_features.columns
            else runner_features
        )
        raw_brks = {
            int(hn): int(bk)
            for hn, bk in zip(
                pd.to_numeric(rf_sub["horse_no"], errors="coerce").fillna(0).astype(int),
                pd.to_numeric(rf_sub["bracket"], errors="coerce").fillna(0).astype(int),
                strict=True,
            )
            if int(hn) >= 1 and 1 <= int(bk) <= 8
        }
    fallback_brks = shadow_feed._brackets(max(horse_nos)) or {}
    brackets_list = [
        int(raw_brks.get(h, raw_brks.get(str(h), fallback_brks.get(h, min(h, 8)))))
        for h in horse_nos
    ]
    hno_to_brk = dict(zip(horse_nos, brackets_list, strict=True))
    brk_to_hids: dict[int, list[str]] = {}
    for h_no, brk in zip(horse_nos, brackets_list, strict=True):
        brk_to_hids.setdefault(brk, []).append(hno_to_hid[h_no])

    # Race context & strictly causal intraday (venue, surface) track bias
    surface = _norm_surface(meta.get("surface", "turf"))
    if surface == "other":
        surface = "turf"
    race_class = str(meta.get("race_class") or "")
    race_class_raw = str(meta["race_class_raw"]) if meta.get("race_class_raw") is not None else None
    weight_type = rmc.classify_weight_type(meta.get("weight_type", "set"))
    is_filly_only = 1.0 if bool(meta.get("is_filly_only", False)) else 0.0
    debut_share = float(meta.get("debut_share", 0.0))
    if (
        "debut_share" not in meta
        and runner_features is not None
        and "is_debut" in runner_features.columns
    ):
        rf_d = (
            runner_features[runner_features["race_id"].astype(str) == race_id]
            if "race_id" in runner_features.columns
            else runner_features
        )
        if not rf_d.empty:
            debut_share = float(pd.to_numeric(rf_d["is_debut"], errors="coerce").fillna(0.0).mean())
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
    rf_early_by_h: dict[int, float] = {}
    if (
        runner_features is not None
        and not runner_features.empty
        and "style_early_pct" in runner_features.columns
    ):
        rf_e = (
            runner_features[runner_features["race_id"].astype(str) == race_id]
            if "race_id" in runner_features.columns
            else runner_features
        )
        if not rf_e.empty and "horse_no" in rf_e.columns:
            for hn_e, ev_e in zip(
                pd.to_numeric(rf_e["horse_no"], errors="coerce"),
                pd.to_numeric(rf_e["style_early_pct"], errors="coerce"),
                strict=True,
            ):
                if np.isfinite(hn_e) and np.isfinite(ev_e):
                    rf_early_by_h[int(hn_e)] = float(ev_e)
    early_arr = np.array(
        [
            float(raw_early.get(h, raw_early.get(str(h), rf_early_by_h.get(h, 0.5))))
            for h in horse_nos
        ],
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

    # Compute normalized current & T-10 WIN implied shares
    if win_odds:
        inv_cur = np.array(
            [
                1.0 / win_odds[h] if h in win_odds and win_odds[h] > 0.0 else np.nan
                for h in horse_nos
            ],
            dtype=float,
        )
        ok_c = np.isfinite(inv_cur) & (inv_cur > 0.0)
        fill_c = float(np.min(inv_cur[ok_c])) if ok_c.any() else 1.0 / float(n_runners)
        inv_cur = np.where(ok_c, inv_cur, fill_c)
        q_win_arr = inv_cur / float(np.sum(inv_cur))
    else:
        q_win_arr = np.full(n_runners, 1.0 / float(n_runners), dtype=float)

    q_win_t10_map: dict[int, float] = {}
    if boards_t10["WIN"]:
        inv_10 = {
            int(c): 1.0 / float(v[0])
            for c, v in boards_t10["WIN"].items()
            if c.isdigit() and int(c) in runner_set and float(v[0]) > 0.0
        }
        s10 = sum(inv_10.values())
        if s10 > 0.0:
            q_win_t10_map = {h: v / s10 for h, v in inv_10.items()}

    d_sign = -1.0 if pass_horizon == "T-3" else 1.0
    flow_by_h: dict[int, float] = {}
    for i, h in enumerate(horse_nos):
        if h in q_win_t10_map and q_win_t10_map[h] > 0.0:
            dln = float(np.log(max(q_win_arr[i], 1e-12)) - np.log(max(q_win_t10_map[h], 1e-12)))
            flow_by_h[h] = d_sign * dln
        else:
            flow_by_h[h] = 0.0

    ord_manifest = bundle.ordering_manifests.get(pass_horizon, {})
    raw_gammas = ord_manifest.get("median_gammas") or [1.0, 1.0]
    gammas = (
        float(raw_gammas[0]) if len(raw_gammas) >= 1 else 1.0,
        float(raw_gammas[1]) if len(raw_gammas) >= 2 else 1.0,
    )
    k_places = 3 if n_runners >= 8 else (2 if n_runners >= 5 else 0)

    rf_aligned: pd.DataFrame | None = None
    if runner_features is not None and not runner_features.empty:
        is_synthetic_parity_frame = (
            "speed_fig" in runner_features.columns and "workout_idx" in runner_features.columns
        )
        avail_cap_dt = min(as_of_dt, cutoff_utc) if strict_avail else as_of_dt
        mkt_live_df = (
            None
            if is_synthetic_parity_frame
            else _compute_live_market_features_for_race(
                race_id=race_id,
                race_date_str=race_date_str,
                post_dt=post_dt,
                horse_nos=horse_nos,
                horse_ids=horse_ids,
                brackets_list=brackets_list,
                odds_rows=odds_list,
                cutoff_utc=cutoff_utc,
                avail_cap_utc=avail_cap_dt,
                pass_horizon=pass_horizon,
            )
        )
        if require_parity and not is_synthetic_parity_frame and mkt_live_df is None:
            log.warning(
                "%s [%s]: require_full_parity=True and market.live returned None; refusing score",
                race_id,
                pass_horizon,
            )
            return _ret_empty()
        live_going_val = str(meta["going"]) if meta.get("going") else None
        live_weather_val: dict[str, float] | None = None
        if not is_synthetic_parity_frame:
            try:
                from horsetrack.countries.japan.bets import live_bundle_fit as lbf

                g_map_live, w_map_live = lbf.resolve_live_track_going_and_weather(
                    date.fromisoformat(race_date_str), as_of_utc=cutoff_utc
                )
                if (venue, surface) in g_map_live:
                    live_going_val = g_map_live[(venue, surface)]
                if venue in w_map_live:
                    live_weather_val = dict(w_map_live[venue])
            except Exception as gw_exc:
                log.warning(
                    "%s: live going/weather lookup skipped (%s)", race_id, type(gw_exc).__name__
                )
        rf_aligned = _align_live_runner_features(
            runner_features,
            race_id=race_id,
            horse_nos=horse_nos,
            horse_ids=horse_ids,
            brackets_list=brackets_list,
            q_win_arr=q_win_arr,
            q_win_t10_map=q_win_t10_map,
            bias=bias,
            draw_ae_by_h=draw_ae_by_h,
            front_ae_by_h=front_ae_by_h,
            venue=venue,
            race_no=race_no,
            race_date_str=race_date_str,
            meta=meta,
            pass_horizon=pass_horizon,
            win_odds=win_odds,
            mkt_live_df=mkt_live_df,
            live_going=live_going_val,
            live_weather=live_weather_val,
        )
        # If runner_features carried win_ln_share_t10 when boards_t10 was absent, populate flow_by_h
        if not q_win_t10_map and "win_ln_share_t10" in rf_aligned.columns:
            t10_col = pd.to_numeric(rf_aligned["win_ln_share_t10"], errors="coerce").to_numpy(float)
            for i, h in enumerate(horse_nos):
                if np.isfinite(t10_col[i]):
                    flow_by_h[h] = d_sign * (
                        float(np.log(max(q_win_arr[i], 1e-12))) - float(t10_col[i])
                    )

    ds_model = bundle.dual_stage_models.get(pass_horizon)
    ds_out: dict[str, Any] | None = None
    agree_by_h = {h: 0.0 for h in horse_nos}
    if ds_model is not None and rf_aligned is not None:
        ds_out = ds_model.score_race(rf_aligned)
        u = np.asarray(ds_out["u_1"], dtype=float)
        p1 = np.asarray(ds_out["p_1"], dtype=float)
        p2 = np.zeros(n_runners, dtype=float)
        agree_by_h = {h: float(ds_out["agree_score"][i]) for i, h in enumerate(horse_nos)}
    else:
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
        p1, p2, _p3 = pm._ordering_stages(u, gammas)

    ord_card = cp.RaceOrderingCard(
        u=u,
        gammas=gammas,
        horse_ids=tuple(horse_ids),
        horse_nos=np.asarray(horse_nos, dtype=int),
        brackets=np.asarray(brackets_list, dtype=int),
        k_places=k_places,
    )

    # Harville top-2 shares from q_win_arr for 0b cross-pool arbitrage feature
    harv_qn: dict[str, float] = {}
    harv_brk: dict[str, float] = {}
    for i in range(n_runners):
        for j in range(i + 1, n_runners):
            qi, qj = float(q_win_arr[i]), float(q_win_arr[j])
            p_ij = qi * qj / max(1.0 - qi, 1e-6) + qj * qi / max(1.0 - qj, 1e-6)
            ha, hb = sorted((horse_nos[i], horse_nos[j]))
            harv_qn[f"{ha},{hb}"] = p_ij
            ba, bb = sorted((brackets_list[i], brackets_list[j]))
            if 1 <= ba <= 8 and 1 <= bb <= 8:
                harv_brk[f"{ba},{bb}"] = harv_brk.get(f"{ba},{bb}", 0.0) + p_ij
    s_hq = sum(harv_qn.values()) or 1.0
    harv_qn = {k: v / s_hq for k, v in harv_qn.items()}
    s_hb = sum(harv_brk.values()) or 1.0
    harv_brk = {k: v / s_hb for k, v in harv_brk.items()}

    # QUINELLA aggregated to bracket shares for 0b arb_waku_vs_quin
    quin_agg_brk: dict[str, float] = {}
    if boards["QUINELLA"]:
        inv_q_all: dict[tuple[int, int], float] = {}
        for comb_q, (oq, _hiq, _tsq) in boards["QUINELLA"].items():
            pr_q = _parse_pair_key(comb_q, allow_equal=False)
            if pr_q is not None and pr_q[0] in hno_to_brk and pr_q[1] in hno_to_brk and oq > 0.0:
                inv_q_all[pr_q] = 1.0 / float(oq)
        sq = sum(inv_q_all.values())
        if sq > 0.0:
            for (ha, hb), iv in inv_q_all.items():
                ba, bb = sorted((hno_to_brk[ha], hno_to_brk[hb]))
                bk = f"{ba},{bb}"
                quin_agg_brk[bk] = quin_agg_brk.get(bk, 0.0) + (iv / sq)

    blend_alpha = float(bundle.live_spec.get("pool_blend_alpha", DEFAULT_POOL_BLEND_ALPHA))
    pfo_model = bundle.pair_drift_models.get(pass_horizon)
    cand_rows: list[dict[str, Any]] = []

    def _agg_ticket_runner_metric(
        hnos_ticket: Sequence[int], metric_map: Mapping[int, float]
    ) -> float:
        if not hnos_ticket:
            return 0.0
        if len(hnos_ticket) == 1:
            return float(metric_map.get(hnos_ticket[0], 0.0))
        if len(hnos_ticket) == 2:
            return 0.5 * (
                float(metric_map.get(hnos_ticket[0], 0.0))
                + float(metric_map.get(hnos_ticket[1], 0.0))
            )
        idx_map = {h: i for i, h in enumerate(horse_nos)}
        us = np.array([float(u[idx_map[h]]) for h in hnos_ticket if h in idx_map], dtype=float)
        vs = np.array(
            [float(metric_map.get(h, 0.0)) for h in hnos_ticket if h in idx_map], dtype=float
        )
        if len(us) == 0:
            return 0.0
        wu = np.exp(np.clip(us - float(np.max(us)), -20.0, 0.0))
        return float(np.sum(wu * vs) / max(float(np.sum(wu)), 1e-12))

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
        flow_align: float,
        agree_score: float,
        kappa_pair_oof: float,
        sigma_drift: float,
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
            "flow_align": float(flow_align),
            "agree_score": float(agree_score),
            "intraday_draw_ae": float(draw_ae),
            "intraday_front_ae": float(front_ae),
            "kappa_pair_oof": float(kappa_pair_oof),
            "sigma_drift": float(sigma_drift),
            "is_jump": False,
            "floor_bound": bool(is_floor),
            "board_timestamp_utc": board_ts.astimezone(UTC).isoformat(),
        }

    # --- WIN ---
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
                    flow_align=flow_by_h[h],
                    agree_score=agree_by_h[h],
                    kappa_pair_oof=0.0,
                    sigma_drift=0.05 if ds_out is not None else 0.0,
                    board_ts=ts_h,
                )
            )

    def _score_pair_pool(pair_pool: str, *, allow_equal: bool) -> None:
        if pair_pool not in target_pools or not boards[pair_pool]:
            return
        if pair_pool == "BRACKET_QUINELLA" and n_runners < 9:
            return
        rate_p = _race_payout_rate(
            race_id, pair_pool, boost_calendar=boost_calendar, race_class_raw=race_class_raw
        )
        v_p = _lookup_vhat(bundle, pair_pool, class_tier)
        if ds_out is not None:
            p_ord_map = (
                dict(ds_out["bracket_p_top2"])
                if pair_pool == "BRACKET_QUINELLA"
                else dict(ds_out["pair_p_top2"])
            )
        elif pair_pool == "BRACKET_QUINELLA":
            p_ord_map = ee.pl_bracket_probs_race(u, brackets_list, gammas=gammas, min_runners=9)
        else:
            pair_ord = p1[:, None] * p2
            sym2 = pair_ord + pair_ord.T
            p_ord_map = {
                f"{min(horse_nos[i], horse_nos[j])},{max(horse_nos[i], horse_nos[j])}": float(
                    sym2[i, j]
                )
                for i in range(n_runners)
                for j in range(i + 1, n_runners)
            }

        odds_map: dict[str, float] = {}
        ts_map: dict[str, datetime] = {}
        for comb, (o_val, _hi, ts_b) in boards[pair_pool].items():
            pair = _parse_pair_key(comb, allow_equal=allow_equal)
            if pair is None:
                continue
            norm_k = f"{pair[0]},{pair[1]}"
            odds_map[norm_k] = float(o_val)
            ts_map[norm_k] = ts_b

        eff_alpha = (
            pfo_model.get_pair_blend_alpha(pair_pool, blend_alpha)
            if pfo_model is not None
            else blend_alpha
        )
        blended = _blend_single_winner_probs(p_ord_map, odds_map, alpha=eff_alpha)
        if not blended:
            return

        # Optional 0b pair_final_odds live drift plug-in odds + uncertainty
        plug_map: dict[str, tuple[float, float, float]] = {}
        if pfo_model is not None:
            t10_inv: dict[str, float] = {}
            for comb10, (o10, _hi10, _ts10) in boards_t10[pair_pool].items():
                pr10 = _parse_pair_key(comb10, allow_equal=allow_equal)
                if pr10 is not None and o10 > 0.0:
                    t10_inv[f"{pr10[0]},{pr10[1]}"] = 1.0 / float(o10)
            s_t10 = sum(t10_inv.values())
            pfo_rows: list[dict[str, Any]] = []
            sorted_keys = sorted(blended)
            for nk in sorted_keys:
                _pb, qb, ov = blended[nk]
                ln_qd = float(np.log(max(qb, 1e-12)))
                ln_q10 = (
                    float(np.log(max(t10_inv[nk] / s_t10, 1e-12)))
                    if s_t10 > 0.0 and nk in t10_inv
                    else ln_qd
                )
                harv_v = (
                    harv_brk.get(nk, qb) if pair_pool == "BRACKET_QUINELLA" else harv_qn.get(nk, qb)
                )
                qagg_v = quin_agg_brk.get(nk, qb) if pair_pool == "BRACKET_QUINELLA" else qb
                pfo_rows.append(
                    {
                        "race_id": race_id,
                        "pool": pair_pool,
                        "ticket_key": nk,
                        "odds_d": ov,
                        "ln_q_d": ln_qd,
                        "delta_ln_q_t10_t3": ln_qd - ln_q10,
                        "ln_q_harville_win_d": float(np.log(max(harv_v, 1e-12))),
                        "ln_q_quin_agg_d": float(np.log(max(qagg_v, 1e-12))),
                        "race_no": race_no,
                        "weight_type": weight_type,
                        "is_filly_only": is_filly_only,
                        "field_size": n_runners,
                        "venue": venue,
                        "payout_rate_race": rate_p,
                    }
                )
            pfo_pred = pfo_model.predict_pool_frame(pd.DataFrame(pfo_rows), pool=pair_pool)
            for idx_k, nk in enumerate(sorted_keys):
                o_pl = float(pfo_pred["o_plug_pair"].iloc[idx_k])
                sig_p = float(pfo_pred["sigma_drift"].iloc[idx_k])
                kap_p = float(pfo_pred["kappa_pair_oof"].iloc[idx_k])
                if pass_horizon == "BET":
                    ov_cur = float(blended[nk][2])
                    ts_cur = ts_map.get(nk)
                    if ts_cur is not None and ov_cur > 0.0 and o_pl > 0.0:
                        close_dt = post_dt - timedelta(seconds=60.0)
                        rem_s = max(0.0, (close_dt - ts_cur).total_seconds())
                        if rem_s < 90.0:
                            rem_frac = float(np.clip(rem_s / 120.0, 0.35, 1.0))
                            o_pl = max(1.1, ov_cur * math.exp(rem_frac * math.log(o_pl / ov_cur)))
                            sig_p = sig_p * rem_frac
                if pair_pool == "BRACKET_QUINELLA":
                    v_w = max(v_p, 100_000.0)
                    s_cap = float(rmc.CAPACITY_STAKE_YEN)
                    denom_w = max((rate_p * v_w) / max(o_pl, 1.1) + s_cap, 1.0)
                    o_pl = max(1.1, (rate_p * (v_w + s_cap)) / denom_w)
                plug_map[nk] = (o_pl, sig_p, kap_p)

        for norm_k, (p_b, q_b, o_board) in sorted(blended.items()):
            a_s, b_s = norm_k.split(",")
            a_i, b_i = int(a_s), int(b_s)
            if pair_pool == "BRACKET_QUINELLA":
                member_hnos = [h for h in horse_nos if hno_to_brk[h] in (a_i, b_i)]
                member_hids = sorted(set(brk_to_hids.get(a_i, []) + brk_to_hids.get(b_i, [])))
                hids_str = "|".join(member_hids)
            else:
                if a_i not in hno_to_hid or b_i not in hno_to_hid:
                    continue
                member_hnos = [a_i, b_i]
                hids_str = f"{hno_to_hid[a_i]}|{hno_to_hid[b_i]}"

            o_eff, sig_d, kap_p = plug_map.get(
                norm_k, (o_board, 0.05 if ds_out is not None else 0.0, 0.0)
            )
            draw_ae = _agg_ticket_runner_metric(member_hnos, draw_ae_by_h)
            front_ae = _agg_ticket_runner_metric(member_hnos, front_ae_by_h)
            flow_al = _agg_ticket_runner_metric(member_hnos, flow_by_h)
            ag_sc = _agg_ticket_runner_metric(member_hnos, agree_by_h)
            ev_r = p_b * o_eff
            sd_t = float(np.sqrt(max(p_b * (1.0 - p_b), 1e-12)) * o_eff)
            cand_rows.append(
                _base_row(
                    pool=pair_pool,
                    ticket_key=norm_k,
                    combination=norm_k,
                    hids_str=hids_str,
                    odds_eff=o_eff,
                    q_pool_d=q_b,
                    ev_raw=ev_r,
                    sd_ticket=sd_t,
                    payout_rate_race=rate_p,
                    v_hat_pool=v_p,
                    draw_ae=draw_ae,
                    front_ae=front_ae,
                    flow_align=flow_al,
                    agree_score=ag_sc,
                    kappa_pair_oof=kap_p,
                    sigma_drift=sig_d,
                    board_ts=ts_map[norm_k],
                )
            )

    _score_pair_pool("BRACKET_QUINELLA", allow_equal=True)

    # --- PLACE ---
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
        p_pl_ord = (
            np.asarray(ds_out["p_top3"] if k_places == 3 else ds_out["p_top2"], dtype=float)
            if ds_out is not None
            else pm.top_k_from_u(u, k=k_places, gammas=gammas)
        )
        exp_d, sd_d = pm.expected_place_dividend_race(
            shares, u=u, k_places=k_places, gammas=gammas, rate=rate_pl
        )
        q_pl = (
            wq._waterfill(shares, float(k_places))
            if np.all(np.isfinite(shares)) and np.all(shares > 0.0)
            else p_pl_ord
        )
        pl_model = bundle.place_models.get(pass_horizon)
        if pl_model is not None and rf_aligned is not None:
            p_hit_vec = pl_model.predict_race(
                rf_aligned, q_place=q_pl, p_top_k_0a=p_pl_ord, k_places=k_places
            )
        else:
            p_hit_vec = np.clip(
                (1.0 - blend_alpha) * q_pl + blend_alpha * p_pl_ord, 1e-6, 1.0 - 1e-6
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
            p_hit = float(np.clip(p_hit_vec[i], 1e-6, 1.0 - 1e-6))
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
                    flow_align=flow_by_h[h],
                    agree_score=agree_by_h[h],
                    kappa_pair_oof=0.0,
                    sigma_drift=0.05 if ds_out is not None else 0.0,
                    board_ts=ts_h,
                    is_floor=is_pl_floor,
                )
            )

    _score_pair_pool("QUINELLA", allow_equal=False)

    # --- TRIO (`TRIO_v2`, v4 bundles only) ---
    if "TRIO" in target_pools and boards.get("TRIO") and n_runners >= 4:
        from horsetrack.countries.japan.studies import wide_trio_v4 as wtv4

        rate_tr = _race_payout_rate(
            race_id, "TRIO", boost_calendar=boost_calendar, race_class_raw=race_class_raw
        )
        v_tr = _lookup_vhat(bundle, "TRIO", class_tier)
        trio_cfg = bundle.trio_v4_models.get(pass_horizon) or {}
        place_eta = float(trio_cfg.get("place_eta", 0.0))
        psi_3_scale = float(trio_cfg.get("psi_3_scale", 0.35))
        if ds_out is not None:
            u1_t = np.asarray(ds_out["u_1"], dtype=float)
            u2_t = np.asarray(ds_out["u_2"], dtype=float)
            u3_t = np.asarray(ds_out["u_3"], dtype=float)
            psi_t = np.asarray(ds_out["psi"], dtype=float)
        else:
            u1_t = np.asarray(u, dtype=float)
            u2_t = float(gammas[0]) * u1_t
            u3_t = float(gammas[1]) * u1_t
            psi_t = np.zeros((n_runners, n_runners), dtype=float)

        p_place_t: np.ndarray | None = None
        if place_eta > 0.0:
            pl_mod_t = bundle.place_models.get(pass_horizon)
            if pl_mod_t is not None and rf_aligned is not None and k_places in (2, 3):
                p_pl_base = (
                    np.asarray(ds_out["p_top3"] if k_places == 3 else ds_out["p_top2"], dtype=float)
                    if ds_out is not None
                    else pm.top_k_from_u(u, k=k_places, gammas=gammas)
                )
                p_place_t = pl_mod_t.predict_race(
                    rf_aligned, q_place=p_pl_base, p_top_k_0a=p_pl_base, k_places=k_places
                )

        upg_tr = wtv4.upgraded_top3_wide_and_trio_probs(
            u1_t,
            u2_t,
            u3_t,
            psi_t,
            p_place=p_place_t,
            place_eta=place_eta,
            psi_3_scale=psi_3_scale,
            horse_nos=horse_nos,
        )["trio_str"]

        tr_odds_map: dict[str, float] = {}
        tr_ts_map: dict[str, datetime] = {}
        for comb_tr, (o_tr, _hi_tr, ts_tr) in boards["TRIO"].items():
            tr_tup = _parse_triple_key(comb_tr)
            if tr_tup is None or any(h not in hno_to_hid for h in tr_tup):
                continue
            nk_tr = f"{tr_tup[0]},{tr_tup[1]},{tr_tup[2]}"
            if nk_tr in upg_tr and float(o_tr) > 0.0:
                tr_odds_map[nk_tr] = float(o_tr)
                tr_ts_map[nk_tr] = ts_tr

        if tr_odds_map:
            tr_keys = sorted(tr_odds_map)
            tr_odds_arr = np.array([tr_odds_map[k] for k in tr_keys], dtype=float)
            is_tr_floor = bool(np.min(tr_odds_arr) <= 1.1 + 1e-9)
            inv_tr = 1.0 / tr_odds_arr
            q_tr_t3 = inv_tr / float(np.sum(inv_tr))
            p_v2_arr = np.array([max(float(upg_tr[k]), 1e-12) for k in tr_keys], dtype=float)
            p_v2_arr = p_v2_arr / float(np.sum(p_v2_arr))

            tr_t10_inv: dict[str, float] = {}
            for comb10_tr, (o10_tr, _hi10_tr, _ts10_tr) in boards_t10.get("TRIO", {}).items():
                tup10 = _parse_triple_key(comb10_tr)
                if tup10 is not None and float(o10_tr) > 0.0:
                    nk10 = f"{tup10[0]},{tup10[1]},{tup10[2]}"
                    if nk10 in tr_odds_map:
                        tr_t10_inv[nk10] = 1.0 / float(o10_tr)
            sum_t10_tr = sum(tr_t10_inv.values())

            ln_qd_tr = np.log(np.clip(q_tr_t3, 1e-9, 1.0))
            mom_tr = np.array(
                [
                    float(ln_qd_tr[i] - np.log(max(tr_t10_inv[k] / sum_t10_tr, 1e-9)))
                    if (sum_t10_tr > 0.0 and k in tr_t10_inv)
                    else 0.0
                    for i, k in enumerate(tr_keys)
                ],
                dtype=float,
            )
            tr_design_df = pd.DataFrame(
                {
                    "ln_q_d": ln_qd_tr,
                    "delta_ln_q_t10_t3": mom_tr,
                    "xp_gap_d": np.log(np.clip(p_v2_arr, 1e-9, 1.0)) - ln_qd_tr,
                    "field_size": np.full(len(tr_keys), float(n_runners), dtype=float),
                }
            )
            raw_beta = trio_cfg.get("drift_beta") or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            beta_tr = np.asarray(raw_beta, dtype=float)
            if len(beta_tr) != 6:
                beta_tr = np.zeros(6, dtype=float)
            pred_drift_tr = np.clip(wtv4._exotic_drift_design(tr_design_df) @ beta_tr, -0.45, 0.45)
            rids_tr_vec = [race_id] * len(tr_keys)
            q_now_tr = wtv4.apply_nowcast_share_shift(
                q_tr_t3, pred_drift_tr, rids_tr_vec, target_sum=1.0
            )
            raw_alphas = trio_cfg.get("alphas_by_band") or {b: 0.35 for b in wtv4.TRIO_ODDS_BANDS}
            alphas_tr = {str(k): float(v) for k, v in raw_alphas.items()}
            p_blend_tr = wtv4.blend_band_probabilities(
                q_now_tr,
                p_v2_arr,
                rids_tr_vec,
                tr_odds_arr,
                alphas_by_band=alphas_tr,
                pool="TRIO",
                target_sum=1.0,
            )

            b_idx_tr = ee._odds_band(tr_odds_arr, ee.TRIO_ODDS_EDGES)
            raw_kb = trio_cfg.get("kappa_by_band") or [1.0] * len(wtv4.TRIO_ODDS_BANDS)
            raw_sb = trio_cfg.get("sigma_drift_by_band") or [0.25] * len(wtv4.TRIO_ODDS_BANDS)
            kb_arr = np.asarray(raw_kb, dtype=float)
            sb_arr = np.asarray(raw_sb, dtype=float)
            for idx_t, nk_tr in enumerate(tr_keys):
                p_hit_tr = float(p_blend_tr[idx_t]) if np.isfinite(p_blend_tr[idx_t]) else 0.0
                if p_hit_tr <= 0.0:
                    continue
                bi = min(int(b_idx_tr[idx_t]), len(kb_arr) - 1)
                si = min(int(b_idx_tr[idx_t]), len(sb_arr) - 1)
                kap_tr = float(kb_arr[bi]) if len(kb_arr) > 0 else 1.0
                sig_tr = float(sb_arr[si]) if len(sb_arr) > 0 else 0.25
                o_eff_tr = max(1.1, float(tr_odds_arr[idx_t]) * kap_tr)
                ev_r_tr = p_hit_tr * o_eff_tr
                if ev_r_tr < 0.65:
                    continue
                sd_t_tr = float(np.sqrt(max(p_hit_tr * (1.0 - p_hit_tr), 1e-12)) * o_eff_tr)
                nos_tr = [int(x) for x in nk_tr.split(",")]
                hids_tr = "|".join(hno_to_hid[n_i] for n_i in nos_tr)
                ag_tr = float(np.mean([agree_by_h.get(n_i, 0.0) for n_i in nos_tr]))
                cand_rows.append(
                    _base_row(
                        pool="TRIO",
                        ticket_key=nk_tr,
                        combination=nk_tr,
                        hids_str=hids_tr,
                        odds_eff=o_eff_tr,
                        q_pool_d=float(q_tr_t3[idx_t]),
                        ev_raw=ev_r_tr,
                        sd_ticket=sd_t_tr,
                        payout_rate_race=rate_tr,
                        v_hat_pool=v_tr,
                        draw_ae=0.0,
                        front_ae=0.0,
                        flow_align=float(-pred_drift_tr[idx_t]),
                        agree_score=ag_tr,
                        kappa_pair_oof=kap_tr,
                        sigma_drift=sig_tr,
                        board_ts=tr_ts_map[nk_tr],
                        is_floor=is_tr_floor,
                    )
                )

    if not cand_rows:
        return _ret_empty()

    cands = pd.DataFrame(cand_rows)
    if staking_ver == "v4":
        bad_cands = sorted(set(cands["pool"].astype(str).unique()) - V4_LIVE_POOL_SET)
        if bad_cands:
            raise ValueError(f"disallowed pools in v4 live candidates: {bad_cands}")
    else:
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
    raw_k_pool = rec.get("kappa_by_pool") or bundle.live_spec.get("kappa_by_pool")
    if override_kappa is None and isinstance(raw_k_pool, Mapping):
        kappa_vec = np.array(
            [float(raw_k_pool.get(str(p), eff_kappa_lcb)) for p in cands["pool"]], dtype=float
        )
    else:
        kappa_vec = np.full(len(cands), eff_kappa_lcb, dtype=float)
    cands["r_lcb"] = cands["ev_meta_post"] - kappa_vec * cands["se_meta_est"]

    dml_model = bundle.dml_models.get(pass_horizon)
    if dml_model is not None and rf_aligned is not None:
        from horsetrack.countries.japan.studies import ev_calibration_dml as ecd_mod

        rf_dml = rf_aligned.copy()
        rf_dml["u"] = u
        rf_dml["conf_dml"] = dml_model.score_runners(rf_dml)
        cands = ecd_mod.attach_ticket_dml_confidence(
            cands, rf_dml[["race_id", "horse_id", "u", "conf_dml"]]
        )
    elif require_parity:
        raise ValueError("require_full_parity=True forbids conf_dml fallback stub")
    else:
        cands["conf_dml"] = np.where(
            np.isfinite(cands["ev_meta_post"]) & (cands["ev_meta_post"] > 1.0),
            cands["ev_meta_post"] - 1.0,
            0.0,
        )

    trim_mode = str(
        rec.get("trim_mode", bundle.live_spec.get("trim_mode", "none")) or "none"
    ).strip()
    if trim_mode and trim_mode != "none":
        from horsetrack.countries.japan.studies import wide_trio_v4 as wtv4

        if "v4_odds_band" not in cands.columns:
            v4_bands = np.empty(len(cands), dtype=object)
            for p_u in cands["pool"].astype(str).unique():
                pm_u = cands["pool"].to_numpy() == p_u
                v4_bands[pm_u] = wtv4._classify_v4_odds_bands_vec(
                    str(p_u), cands.loc[pm_u, "odds_eff_d"].to_numpy(dtype=float)
                )
            cands["v4_odds_band"] = v4_bands
        trim_rule = wtv4.fit_embargoed_trim_rule_oof(
            pd.DataFrame(), target_quarter="2099Q4", trim_mode=trim_mode
        )
        is_r12_dmdn = bool(race_no <= 2 and sub_regime == "maiden_high_debut:dirt")
        cands = wtv4.filter_race_candidates_by_trim_rule(
            cands, trim_rule, is_r12_dirt_maiden=is_r12_dmdn
        )
        if cands.empty:
            return _ret_empty()
        if override_kappa is None and isinstance(raw_k_pool, Mapping):
            kappa_vec = np.array(
                [float(raw_k_pool.get(str(p), eff_kappa_lcb)) for p in cands["pool"]],
                dtype=float,
            )
        else:
            kappa_vec = np.full(len(cands), eff_kappa_lcb, dtype=float)

    max_tickets = int(bundle.live_spec.get("max_tickets_per_race", ds2.DEFAULT_MAX_TICKETS))
    max_win_dutch = int(
        rec.get("max_win_dutch", bundle.live_spec.get("max_win_dutch", ds2.DEFAULT_MAX_WIN_DUTCH))
    )
    max_waku_dutch = int(rec.get("max_waku_dutch", ds2.DEFAULT_MAX_WAKU_DUTCH))
    max_trio_wheel = int(rec.get("max_trio_wheel", bundle.live_spec.get("max_trio_wheel", 2)))
    mod_scale = float(bundle.live_spec.get("moderate_risk_scale_yen", ds2.MODERATE_RISK_SCALE_YEN))
    agg_scale = float(
        rec.get(
            "risk_scale_yen",
            bundle.live_spec.get("aggressive_risk_scale_yen", ds2.AGGRESSIVE_RISK_SCALE_YEN),
        )
    )

    prior_df = (
        _prior_slips_frame(prior_t3_slips, race_id=race_id) if pass_horizon == "BET" else None
    )

    is_v4 = staking_ver == "v4"
    is_v3 = staking_ver == "v3"
    if is_v4:
        from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3
        from horsetrack.countries.japan.studies import wide_trio_v4 as wtv4

        risk_tau = mod_scale if ds2_policy == ds2.POLICY_CONCAVE_KELLY_MODERATE else agg_scale
        if ds_out is not None:
            v4_card = ds3.DualStageOrderingCard(
                u1=np.asarray(ds_out["u_1"], dtype=float),
                u2=np.asarray(ds_out["u_2"], dtype=float),
                u3=np.asarray(ds_out["u_3"], dtype=float),
                psi=np.asarray(ds_out["psi"], dtype=float),
                horse_ids=tuple(horse_ids),
                horse_nos=np.asarray(horse_nos, dtype=int),
                brackets=np.asarray(brackets_list, dtype=int),
                k_places=k_places,
            )
        else:
            u1_fb = np.asarray(ord_card.u, dtype=float)
            v4_card = ds3.DualStageOrderingCard(
                u1=u1_fb,
                u2=float(ord_card.gammas[0]) * u1_fb,
                u3=float(ord_card.gammas[1]) * u1_fb,
                psi=np.zeros((len(u1_fb), len(u1_fb)), dtype=float),
                horse_ids=ord_card.horse_ids,
                horse_nos=ord_card.horse_nos,
                brackets=ord_card.brackets,
                k_places=ord_card.k_places,
            )
        kap_map_v4 = (
            {str(k): float(v) for k, v in raw_k_pool.items()}
            if (override_kappa is None and isinstance(raw_k_pool, Mapping))
            else float(eff_kappa_lcb)
        )
        stakes = wtv4.solve_race_stakes_v4(
            cands,
            ord_card=v4_card,
            prior_tickets=prior_df,
            flat_1000=ds2_policy == ds2.POLICY_FLAT_1000,
            kappa_by_pool=kap_map_v4,
            risk_scale_yen=risk_tau,
            max_stake_yen=cap_yen,
            max_tickets=max_tickets,
            pool_caps={
                "WIN": int(max_win_dutch),
                "BRACKET_QUINELLA": int(max_waku_dutch),
                "PLACE": 1,
                "QUINELLA": 1,
                "TRIO": int(max_trio_wheel),
            },
        )
    elif is_v3 and prior_df is None:
        risk_tau = mod_scale if ds2_policy == ds2.POLICY_CONCAVE_KELLY_MODERATE else agg_scale
        if ds_out is not None:
            try:
                from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3

                v3_card = ds3.DualStageOrderingCard(
                    u1=np.asarray(ds_out["u_1"], dtype=float),
                    u2=np.asarray(ds_out["u_2"], dtype=float),
                    u3=np.asarray(ds_out["u_3"], dtype=float),
                    psi=np.asarray(ds_out["psi"], dtype=float),
                    horse_ids=tuple(horse_ids),
                    horse_nos=np.asarray(horse_nos, dtype=int),
                    brackets=np.asarray(brackets_list, dtype=int),
                    k_places=k_places,
                )
                kap_map = (
                    {str(k): float(v) for k, v in raw_k_pool.items()}
                    if (override_kappa is None and isinstance(raw_k_pool, Mapping))
                    else float(eff_kappa_lcb)
                )
                stakes = ds3.solve_race_stakes_v3(
                    cands,
                    ord_card=v3_card,
                    flat_1000=ds2_policy == ds2.POLICY_FLAT_1000,
                    kappa_by_pool=kap_map,
                    risk_scale_yen=risk_tau,
                    max_stake_yen=cap_yen,
                    max_tickets=max_tickets,
                    pool_caps={
                        "WIN": int(max_win_dutch),
                        "BRACKET_QUINELLA": int(max_waku_dutch),
                        "PLACE": 1,
                        "QUINELLA": 1,
                    },
                )
            except ImportError:
                stakes = _solve_v3_stakes_fallback(
                    cands,
                    ord_card=ord_card,
                    policy=ds2_policy,
                    kappa_vec=kappa_vec,
                    max_stake_yen=cap_yen,
                    max_tickets=max_tickets,
                    max_win_dutch=max_win_dutch,
                    max_waku_dutch=max_waku_dutch,
                    risk_scale_yen=risk_tau,
                )
        else:
            stakes = _solve_v3_stakes_fallback(
                cands,
                ord_card=ord_card,
                policy=ds2_policy,
                kappa_vec=kappa_vec,
                max_stake_yen=cap_yen,
                max_tickets=max_tickets,
                max_win_dutch=max_win_dutch,
                max_waku_dutch=max_waku_dutch,
                risk_scale_yen=risk_tau,
            )
    else:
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
                "conf_dml": round(float(row["conf_dml"]), 6),
                "sd_ticket": round(float(row["sd_ticket"]), 6),
                "payout_rate_race": round(float(row["payout_rate_race"]), 6),
                "v_hat_pool": round(float(row["v_hat_pool"]), 1),
                "odds_band": str(row["odds_band"]),
                "sub_regime": str(row["sub_regime"]),
                "intraday_prior_races": int(bias.prior_races),
                "policy": user_policy,
                "max_stake_yen": cap_yen,
                "kappa_lcb": round(float(kappa_vec[idx_i]), 4),
                "as_of_utc": as_of_dt.isoformat(),
                "board_timestamp_utc": str(row["board_timestamp_utc"]),
            }
        )

    slips.sort(key=lambda s: (-int(s["stake_yen"]), str(s["pool"]), str(s["combination"])))
    if return_candidates:
        return slips, cands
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


def load_venue_cards(
    day_dir: Path, venue: str, *, as_of_utc: datetime | None = None
) -> dict[str, dict[str, Any]]:
    """Load per-race card metadata (`surface`, `race_class`, `race_class_raw`, `is_jump`,
    `brackets`, `horse_ids`, `horse_names`, `runner_weights`, `scratched_runners`) from
    `<VENUE>.cards.jsonl.gz`, optionally filtered causally to `snapshot_utc <= as_of_utc`."""
    card_path = Path(day_dir) / f"{venue}.cards.jsonl.gz"
    if not card_path.is_file():
        return {}
    as_of_dt = _utc_dt(as_of_utc) if as_of_utc is not None else None
    races_latest: dict[str, tuple[str, dict[str, Any]]] = {}
    runners_latest: dict[str, dict[int, tuple[str, dict[str, Any]]]] = {}
    for row in odds_log.read_rows(card_path):
        rid = row.get("race_id")
        if not isinstance(rid, str):
            continue
        raw_snap = row.get("snapshot_utc")
        if as_of_dt is not None and isinstance(raw_snap, str) and raw_snap.strip():
            snap_dt = odds_log._instant(raw_snap)
            if snap_dt is not None and snap_dt > as_of_dt:
                continue
        at = str(raw_snap or "")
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
        runner_weights: dict[int, tuple[float | None, float | None]] = {}
        actual_weights: dict[int, float] = {}
        jockey_codes: dict[int, str] = {}
        trainer_codes: dict[int, str] = {}
        scratched_runners: list[int] = []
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
            if bool(r_row.get("is_scratched", False)) or (
                str(r_row.get("status_raw") or "").strip() in _SCRATCH_SET
            ):
                scratched_runners.append(h_no)
            wt_kg = r_row.get("horse_wt_kg", r_row.get("body_wt_kg"))
            wt_chg = r_row.get("horse_wt_change_kg", r_row.get("body_wt_change_kg"))
            if wt_kg is not None:
                try:
                    w_f = float(wt_kg)
                    c_f = float(wt_chg) if wt_chg is not None else None
                    if math.isfinite(w_f) and w_f > 200.0:
                        runner_weights[h_no] = (
                            w_f,
                            c_f if (c_f is not None and math.isfinite(c_f)) else None,
                        )
                except (TypeError, ValueError):
                    pass
            act_kg = r_row.get("weight_carried_kg", r_row.get("actual_wt_kg"))
            if act_kg is not None:
                try:
                    ak_f = float(act_kg)
                    if math.isfinite(ak_f) and ak_f > 30.0:
                        actual_weights[h_no] = ak_f
                except (TypeError, ValueError):
                    pass
            jc = r_row.get("jockey_code")
            if isinstance(jc, str) and jc.strip():
                jockey_codes[h_no] = jc.strip()
            tc = r_row.get("trainer_code")
            if isinstance(tc, str) and tc.strip():
                trainer_codes[h_no] = tc.strip()
        r_info["brackets"] = brackets
        r_info["horse_ids"] = horse_ids
        r_info["horse_names"] = horse_names
        r_info["runner_weights"] = runner_weights
        r_info["actual_weights"] = actual_weights
        r_info["jockey_codes"] = jockey_codes
        r_info["trainer_codes"] = trainer_codes
        r_info["scratched_runners"] = scratched_runners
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
    max_stake_yen: int | None = None,
    kappa_lcb: float | None = None,
    log_path: Path | None = None,
    dry_run: bool = False,
    runner_scores: Mapping[str, Any] | None = None,
    runner_features: pd.DataFrame | None = None,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    boost_calendar: takeout.BoostCalendar | None = None,
    max_board_age_s: float = DEFAULT_MAX_BOARD_AGE_S,
    runner_scores_path: Path | str | None = None,
    runner_features_path: Path | str | None = None,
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
    if max_stake_yen is not None:
        user_policy, _ds2_pol, cap_yen = _validate_policy_and_cap(policy, max_stake_yen)
    else:
        user_policy, _ds2_pol, cap_yen = _validate_policy_and_cap(policy, 10_000)
    override_kappa = _validate_kappa_lcb(kappa_lcb)
    as_of_dt = _utc_dt(as_of_utc)

    target_log = playbook_log_path(race_date) if log_path is None else Path(log_path)
    if not dry_run or log_path is not None:
        _assert_outside_repo(target_log)

    active_bundle = bundle if bundle is not None else load_playbook_bundle(bundle_dir)
    if max_stake_yen is None:
        user_policy, _ds2_pol, cap_yen = _validate_policy_and_cap(
            policy, int(active_bundle.live_spec.get("max_stake_yen", 10_000))
        )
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
        cards_by_race.update(load_venue_cards(resolved_day_dir, venue, as_of_utc=as_of_dt))
        log_file = resolved_day_dir / f"{venue}.jsonl.gz"
        if log_file.is_file():
            for row in odds_log.read_rows(log_file):
                rid = row.get("race_id")
                if isinstance(rid, str):
                    odds_by_race.setdefault(rid, []).append(row)
        active_clock = _resolve_active_clock(active_bundle)
        ordered_horizons = [h for h in ("T-3", "BET") if h in active_clock]
        for race_no, post_utc in sorted(posts.items()):
            post_dt = _utc_dt(post_utc)
            rid = f"jra:{race_date.isoformat()}:{venue}:{race_no:02d}"
            posts_by_race[rid] = post_dt
            for h_idx, horizon in enumerate(ordered_horizons):
                _pools, offset_s = active_clock[horizon]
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
    resolved_features = _resolve_day_runner_features(
        race_date,
        bundle=active_bundle,
        day_dir=resolved_day_dir,
        runner_features=runner_features,
        runner_features_path=runner_features_path,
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
                runner_features=resolved_features,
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
                runner_features=resolved_features,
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

    active_clock_up = _resolve_active_clock(bundle)
    resolved_features_up = _resolve_day_runner_features(
        race_date,
        bundle=bundle,
        day_dir=resolved_day_dir,
        runner_features=None,
        runner_features_path=None,
    )
    tickets: list[dict[str, Any]] = []
    for race_no, post_dt in upcoming:
        rid = f"jra:{race_date.isoformat()}:{venue_u}:{race_no:02d}"
        race_odds = odds_by_race.get(rid, [])
        if not race_odds:
            continue
        r_meta = cards.get(rid)
        t3_due = "T-3" in active_clock_up and now_utc >= (
            post_dt - timedelta(seconds=active_clock_up["T-3"][1])
        )
        bet_due = "BET" in active_clock_up and now_utc >= (
            post_dt - timedelta(seconds=active_clock_up["BET"][1])
        )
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
                runner_features=resolved_features_up,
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
                runner_features=resolved_features_up,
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
        int | None,
        typer.Option(
            "--max-stake-yen",
            help="Per-ticket cap in yen (¥100 step; defaults to bundle live-spec).",
        ),
    ] = None,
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
    runner_features: Annotated[
        Path | None,
        typer.Option(
            "--runner-features",
            help="Optional per-runner live feature rows file (Parquet, JSON, or JSONL(.gz)) "
            "for shared 0a + Place + #1359 DML live inference parity.",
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
            runner_features_path=runner_features,
            completed_results_path=completed_results,
        )
    except (ValueError, FileNotFoundError, LicensedOutputInRepo, RuntimeError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(_EXIT_ERROR) from None

    typer.echo(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
