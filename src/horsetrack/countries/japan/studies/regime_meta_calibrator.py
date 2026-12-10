"""Continuous 2D odds-band and fine-regime Empirical-Bayes EV meta-calibrator (#1370, epic #1185).

Locked 4-pool candidate universe (owner decision 2026-12-10):
- `WIN` (80.0% base payout rate, natural `T-3` horizon)
- `BRACKET_QUINELLA` (枠連, 77.5% base payout rate, natural `T-3`, `¥1,000` capacity dilution)
- `PLACE` (80.0% base payout rate, natural `BET` horizon)
- `QUINELLA` (馬連, 77.5% base payout rate, natural `BET` horizon)
(`WIDE`, `TRIO`, and `FORECAST` are strictly excluded and fail closed.)

Replaces 1D all-odds pooled step-PAV (`#1359`) and binary coarse-cell gates (`#1364`) with an
L2-regularized smooth monotone 2D `(EV_raw, odds_band)` + fine-regime Empirical-Bayes ridge
meta-calibrator and analytical posterior epistemic uncertainty `se_meta_est`:
1. `step_pav_1d_baseline`: 1D all-odds pooled Empirical-Bayes shrunk monotone PAV with analytical
   conjugate bin SE.
2. `cont_2d_odds`: L2-regularized smooth monotone hinged basis over `EV_raw` interacted with
   `odds_band` (`lt6x`, `6_15x`, `15_30x`, `ge30x`), isolating `< 6x` `WIN` overlays from `>= 30x`
   longshot pollution while preserving positive upper-tail slope.
3. `cont_2d_fine_regime`: `cont_2d_odds` plus L2-shrunk Empirical-Bayes fixed effects across
   `sub_regime`, `fine_class`, `weight_type`, `is_filly_only`, `rno_band`, `venue_tier`,
   `field_band`, `flow_align`, `agree_score`, and `payout_rate_race` takeout-boost lift.
4. `cont_2d_full_0ab`: `cont_2d_fine_regime` plus `0a`/`0b` signals (`intraday_draw_ae`,
   `intraday_front_ae`, `kappa_pair_oof`) and `sigma_drift**2` incorporated into analytical
   posterior `se_meta_est = sqrt(sigma_resid^2 * x^T (X^T W X + Lambda)^{-1} x + sigma_drift^2)`.

Unified lower-confidence-bound (LCB) gating `R_lcb = ev_meta_post - kappa_lcb * se_meta_est > 1.0`
and `conf_dml > 0.0` is evaluated across a frozen 12-variant family (`4 architectures x 3 kappa_lcb
in {0.0, 0.5, 1.0}`) with D7 meeting-clustered bootstrap, Hansen's SPA, and Romano-Wolf StepM
(`block_size = 5`, `FWER = 0.05`), exporting strictly causal candidate parquets (zero outcome
columns) outside the repository for downstream dynamic staking (`#1371`).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from horsetrack.core import paths
from horsetrack.core.eval import snooping
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1370
FAMILY_ID = "japan-regime-meta-calibrator-v1"
HYPOTHESIS_ID = "E1370"
STAKE = wr.STAKE
CAPACITY_STAKE_YEN = lft.WAKU_CAPACITY_STAKE

LOCKED_POOLS = lft.LOCKED_POOLS
MULTIPOOL = lft.MULTIPOOL
T3_PASS_POOLS = lft.T3_PASS_POOLS
BET_PASS_POOLS = lft.BET_PASS_POOLS
NATURAL_DECISION: dict[str, str] = {
    "WIN": "T-3",
    "BRACKET_QUINELLA": "T-3",
    "PLACE": "BET",
    "QUINELLA": "BET",
}

ODDS_BANDS = ("lt6x", "6_15x", "15_30x", "ge30x")

ARCH_STEP_PAV_1D = "step_pav_1d_baseline"
ARCH_CONT_2D_ODDS = "cont_2d_odds"
ARCH_CONT_2D_FINE_REGIME = "cont_2d_fine_regime"
ARCH_CONT_2D_FULL_0AB = "cont_2d_full_0ab"
ARCHITECTURES = (
    ARCH_STEP_PAV_1D,
    ARCH_CONT_2D_ODDS,
    ARCH_CONT_2D_FINE_REGIME,
    ARCH_CONT_2D_FULL_0AB,
)

DEFAULT_KAPPA_LCB = (0.0, 0.5, 1.0)
BLOCK_SIZE = 5
STEPM_FWER = 0.05

MIN_EV_POST = 0.05
MAX_EV_POST = 1.75
MIN_TRAIN_ROWS = 10

HINGE_KNOTS = (0.90, 1.05, 1.20)
SOFTPLUS_TAU = 0.05

DEFAULT_PAV_PRIOR_WEIGHT = 15.0
DEFAULT_PAV_PRIOR_TAU = 0.25
DEFAULT_LAMBDA_BAND_INT = 3.0
DEFAULT_LAMBDA_SLOPE = 1.5
DEFAULT_LAMBDA_HINGE = 4.0
DEFAULT_LAMBDA_REGIME = 3.0
DEFAULT_LAMBDA_CONT = 10.0

FINE_CLASSES = ("DEBUT", "MAIDEN", "C1", "C2", "C3", "OP_L", "G2", "G1_G3")
WEIGHT_TYPES = ("handicap", "set", "allowance")
FILLY_LEVELS = ("open_sex", "filly_only")
RNO_BANDS = ("R01_R04", "R05_R08", "R09_R11", "R12")
VENUE_TIERS = ("major4", "chukyo", "local5")
FIELD_BANDS = ("small_le11", "mid_12_14", "large_15_18")
SUB_REGIMES = (
    "newcomer_0start:turf",
    "newcomer_0start:dirt",
    "maiden_high_debut:turf",
    "maiden_high_debut:dirt",
    "maiden_experienced:turf",
    "maiden_experienced:dirt",
    "allowance_conditions:turf",
    "allowance_conditions:dirt",
    "open_graded:turf",
    "open_graded:dirt",
)

EXPORT_COLUMNS = (
    "race_id",
    "race_date",
    "quarter",
    "train_end_quarter",
    "meeting_id",
    "pool",
    "ticket_key",
    "horse_ids",
    "q_pool_d",
    "odds_eff_d",
    "odds_band",
    "v_hat_pool",
    "ev_raw",
    "sd_ticket",
    "conf_dml",
    "sub_regime",
    "fine_class",
    "weight_type",
    "is_filly_only",
    "rno_band",
    "venue_tier",
    "field_band",
    "flow_align",
    "agree_score",
    "payout_rate_race",
    "intraday_draw_ae",
    "intraday_front_ae",
    "kappa_pair_oof",
    "sigma_drift",
    "ev_meta_post",
    "se_meta_est",
)

_MAJOR4_VENUES = frozenset(
    {
        "TOK",
        "KYO",
        "NAK",
        "HSN",
        "HAN",
        "05",
        "06",
        "08",
        "09",
        "東京",
        "京都",
        "中山",
        "阪神",
    }
)
_CHUKYO_VENUES = frozenset({"CHU", "CKY", "07", "中京"})
_G2_RE = re.compile(r"(?:^|\b)(?:j?g2|gii|gⅡ)(?:\b|$)")
_G1G3_RE = re.compile(r"(?:^|\b)(?:j?g1|j?g3|gi|giii|gⅠ|gⅲ)(?:\b|$)")


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


@dataclass(frozen=True)
class RegimeMetaCalibratorResult:
    returns: pd.DataFrame
    win_rescue_diagnostics: pd.DataFrame
    bleed_reduction_diagnostics: pd.DataFrame
    spa: snooping.SPAResult
    stepm: snooping.StepMResult
    recommended: dict[str, Any]
    enriched_by_decision: dict[str, pd.DataFrame]
    enriched_by_architecture: dict[str, dict[str, pd.DataFrame]]
    selected_by_variant: dict[str, pd.DataFrame]
    variant_count: int


# ---------------------------------------------------------------------------------------------
# 1. Causal regime classifiers
# ---------------------------------------------------------------------------------------------


def classify_odds_band(odds: Any) -> str:
    """Classify decision-time effective odds into `lt6x`, `6_15x`, `15_30x`, or `ge30x`."""
    try:
        val = float(odds)
    except (TypeError, ValueError):
        return "ge30x"
    if not np.isfinite(val) or val < 6.0:
        return "lt6x"
    if val < 15.0:
        return "6_15x"
    if val < 30.0:
        return "15_30x"
    return "ge30x"


def _classify_odds_band_array(odds: np.ndarray) -> np.ndarray:
    arr = np.asarray(odds, dtype=float)
    out = np.full(len(arr), "ge30x", dtype=object)
    out[(~np.isfinite(arr)) | (arr < 6.0)] = "lt6x"
    out[np.isfinite(arr) & (arr >= 6.0) & (arr < 15.0)] = "6_15x"
    out[np.isfinite(arr) & (arr >= 15.0) & (arr < 30.0)] = "15_30x"
    return out


def classify_fine_class(race_class: object, race_class_raw: object = None) -> str:
    """Classify a JRA race into fine class cells:
    `DEBUT`, `MAIDEN`, `C1`, `C2`, `C3`, `OP_L`, `G2`, or `G1_G3`."""
    raw_first = "" if race_class is None or pd.isna(race_class) else str(race_class).strip()
    if raw_first in FINE_CLASSES:
        return raw_first
    raw_second = (
        "" if race_class_raw is None or pd.isna(race_class_raw) else str(race_class_raw).strip()
    )
    if raw_second in FINE_CLASSES:
        return raw_second

    s = unicodedata.normalize("NFKC", f"{raw_first} {raw_second}").strip().lower()
    if not s:
        return "C1"
    if "g1_g3" in s or _G1G3_RE.search(s) or any(k in s for k in ("g1", "g3", "gⅠ", "gⅲ")):
        if not (_G2_RE.search(s) or "g2" in s or "gⅡ" in s):
            return "G1_G3"
    if _G2_RE.search(s) or "g2" in s or "gⅡ" in s:
        return "G2"
    if any(k in s for k in ("g1", "g3", "gⅠ", "gⅲ")):
        return "G1_G3"
    tokens = set(re.split(r"[\s_/|,-]+", s))
    if (
        "l" in tokens
        or "op" in tokens
        or "op_l" in s
        or any(k in s for k in ("open", "listed", "オープン", "リステッド"))
    ):
        return "OP_L"
    if any(k in s for k in ("new", "debut", "新馬", "メイクデビュー")):
        return "DEBUT"
    if any(k in s for k in ("maiden", "未勝利")):
        return "MAIDEN"
    if any(k in s for k in ("3勝", "1600万", "3win", "3-win")) or "c3" in tokens:
        return "C3"
    if any(k in s for k in ("2勝", "1000万", "2win", "2-win")) or "c2" in tokens:
        return "C2"
    if any(k in s for k in ("1勝", "500万", "1win", "1-win")) or "c1" in tokens:
        return "C1"
    return "C1"


def classify_weight_type(weight_type: object) -> str:
    """Classify JRA weight conditions into `handicap`, `set`, or `allowance`."""
    if weight_type is None or pd.isna(weight_type):
        return "set"
    s = str(weight_type).strip().lower()
    if s in WEIGHT_TYPES:
        return s
    if any(k in s for k in ("handicap", "hcap", "ハンデ")) or s == "4":
        return "handicap"
    if any(k in s for k in ("allowance", "special", "別定")) or s == "3":
        return "allowance"
    return "set"


def classify_rno_band(race_no: object) -> str:
    """Classify JRA race number into `R01_R04`, `R05_R08`, `R09_R11`, or `R12`."""
    if race_no is None or pd.isna(race_no):
        return "R05_R08"
    s = str(race_no).strip()
    if s in RNO_BANDS:
        return s
    try:
        r = int(float(s.lstrip("rR")))
    except ValueError:
        return "R05_R08"
    if r <= 4:
        return "R01_R04"
    if r <= 8:
        return "R05_R08"
    if r <= 11:
        return "R09_R11"
    return "R12"


def classify_venue_tier(venue: object) -> str:
    """Classify JRA racecourse into `major4` (TOK/KYO/NAK/HSN), `chukyo`, or `local5`."""
    if venue is None or pd.isna(venue):
        return "major4"
    s = str(venue).strip()
    if s in VENUE_TIERS:
        return s
    su = s.upper()
    if su in _MAJOR4_VENUES or s in _MAJOR4_VENUES:
        return "major4"
    if su in _CHUKYO_VENUES or s in _CHUKYO_VENUES:
        return "chukyo"
    return "local5"


def classify_field_band(field_size: object) -> str:
    """Classify field size into `small_le11`, `mid_12_14`, or `large_15_18`."""
    if field_size is None or pd.isna(field_size):
        return "mid_12_14"
    s = str(field_size).strip()
    if s in FIELD_BANDS:
        return s
    try:
        n = int(float(s))
    except ValueError:
        return "mid_12_14"
    if n <= 11:
        return "small_le11"
    if n <= 14:
        return "mid_12_14"
    return "large_15_18"


# ---------------------------------------------------------------------------------------------
# 2. Monotone smooth 2D + fine-regime Empirical-Bayes meta-calibrator
# ---------------------------------------------------------------------------------------------


def _softplus(x: np.ndarray, tau: float = SOFTPLUS_TAU) -> np.ndarray:
    """Numerically stable smooth hinge `tau * log(1 + exp(x / tau))`."""
    z = np.asarray(x, dtype=float) / float(tau)
    return float(tau) * np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0))))


def _prepare_causal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize causal regime and covariate columns without touching any outcome column."""
    work = df.copy().reset_index(drop=True)
    ev_r = (
        pd.to_numeric(work["ev_raw"], errors="coerce").to_numpy(dtype=float)
        if "ev_raw" in work.columns
        else pd.to_numeric(work["ev"], errors="coerce").to_numpy(dtype=float)
    )
    work["ev_raw"] = ev_r

    sd_t = (
        pd.to_numeric(work["sd_ticket"], errors="coerce").to_numpy(dtype=float)
        if "sd_ticket" in work.columns
        else np.full(len(work), 1.0, dtype=float)
    )
    work["sd_ticket"] = sd_t

    if "odds_eff_d" in work.columns:
        o_eff = pd.to_numeric(work["odds_eff_d"], errors="coerce").to_numpy(dtype=float)
    else:
        o_eff = np.maximum(
            1.1,
            (np.square(sd_t) + np.square(ev_r)) / np.maximum(ev_r, 0.05),
        )
    work["odds_eff_d"] = o_eff
    work["odds_band"] = _classify_odds_band_array(o_eff)

    if "sub_regime" not in work.columns:
        rc = work["race_class"] if "race_class" in work.columns else pd.Series("", index=work.index)
        sf = work["surface"] if "surface" in work.columns else pd.Series("turf", index=work.index)
        ds_col = (
            pd.to_numeric(work["debut_share"], errors="coerce").fillna(0.0)
            if "debut_share" in work.columns
            else pd.Series(0.0, index=work.index)
        )
        work["sub_regime"] = [
            sd.classify_sub_regime(r_c, s_f, float(d_s))
            for r_c, s_f, d_s in zip(rc, sf, ds_col, strict=True)
        ]
    else:
        work["sub_regime"] = work["sub_regime"].fillna("allowance_conditions:turf").astype(str)

    if "fine_class" not in work.columns:
        rc = work["race_class"] if "race_class" in work.columns else pd.Series("", index=work.index)
        rcr = (
            work["race_class_raw"]
            if "race_class_raw" in work.columns
            else pd.Series("", index=work.index)
        )
        work["fine_class"] = [classify_fine_class(a, b) for a, b in zip(rc, rcr, strict=True)]
    else:
        work["fine_class"] = [classify_fine_class(v) for v in work["fine_class"]]

    if "weight_type" not in work.columns:
        work["weight_type"] = "set"
    else:
        work["weight_type"] = [classify_weight_type(v) for v in work["weight_type"]]

    if "is_filly_only" not in work.columns:
        work["is_filly_only"] = 0.0
    else:
        work["is_filly_only"] = (
            pd.to_numeric(work["is_filly_only"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )

    if "rno_band" not in work.columns:
        rno = work["race_no"] if "race_no" in work.columns else pd.Series(6, index=work.index)
        work["rno_band"] = [classify_rno_band(v) for v in rno]
    else:
        work["rno_band"] = [classify_rno_band(v) for v in work["rno_band"]]

    if "venue_tier" not in work.columns:
        ven = work["venue"] if "venue" in work.columns else pd.Series("TOK", index=work.index)
        work["venue_tier"] = [classify_venue_tier(v) for v in ven]
    else:
        work["venue_tier"] = [classify_venue_tier(v) for v in work["venue_tier"]]

    if "field_band" not in work.columns:
        fsz = (
            work["field_size"] if "field_size" in work.columns else pd.Series(14, index=work.index)
        )
        work["field_band"] = [classify_field_band(v) for v in fsz]
    else:
        work["field_band"] = [classify_field_band(v) for v in work["field_band"]]

    for col, default_v in (
        ("conf_dml", 0.0),
        ("flow_align", 0.0),
        ("agree_score", 0.0),
        ("intraday_draw_ae", 1.0),
        ("intraday_front_ae", 1.0),
        ("kappa_pair_oof", 0.0),
        ("sigma_drift", 0.0),
    ):
        if col not in work.columns:
            work[col] = float(default_v)
        else:
            vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
            work[col] = np.where(np.isfinite(vals), vals, float(default_v))

    if "payout_rate_race" not in work.columns:
        work["payout_rate_race"] = [float(lft.POOL_RATES.get(str(p), 0.775)) for p in work["pool"]]
    else:
        pr_arr = pd.to_numeric(work["payout_rate_race"], errors="coerce").to_numpy(dtype=float)
        base_arr = np.array(
            [float(lft.POOL_RATES.get(str(p), 0.775)) for p in work["pool"]], dtype=float
        )
        work["payout_rate_race"] = np.where(np.isfinite(pr_arr) & (pr_arr > 0.0), pr_arr, base_arr)

    if "q_pool_d" not in work.columns:
        work["q_pool_d"] = np.clip(
            work["payout_rate_race"].to_numpy(dtype=float) / np.maximum(o_eff, 1.1),
            1e-4,
            0.95,
        )
    if "v_hat_pool" not in work.columns:
        default_v_map = {
            "WIN": 180_000_000.0,
            "PLACE": 150_000_000.0,
            "QUINELLA": 60_000_000.0,
            "BRACKET_QUINELLA": 10_000_000.0,
        }
        work["v_hat_pool"] = [default_v_map[str(p)] for p in work["pool"]]

    return work


def _realized_gross_return_1(df: pd.DataFrame) -> np.ndarray:
    """Realized gross return per ¥1 staked: `dividend / 100.0` on hits with positive dividend,
    else `0.0`. Called strictly on `< q` prior training rows."""
    hit = df["hit"].fillna(False).to_numpy(dtype=bool)
    div = pd.to_numeric(df["dividend"], errors="coerce").to_numpy(dtype=float)
    return np.where(hit & np.isfinite(div) & (div > 0.0), div / 100.0, 0.0)


def _fit_predict_step_pav_1d(
    prior_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    *,
    pool: str,
    prior_weight: float = DEFAULT_PAV_PRIOR_WEIGHT,
    prior_tau: float = DEFAULT_PAV_PRIOR_TAU,
) -> tuple[np.ndarray, np.ndarray]:
    """1D all-odds pooled Empirical-Bayes shrunk monotone PAV with conjugate posterior bin SE."""
    n_cur = len(cur_df)
    default_base = float(lft.POOL_RATES[pool])
    if len(prior_df) < MIN_TRAIN_ROWS:
        return (
            np.full(n_cur, default_base, dtype=float),
            np.full(n_cur, float(prior_tau), dtype=float),
        )

    x = prior_df["ev_raw"].to_numpy(dtype=float)
    y = _realized_gross_return_1(prior_df)
    mu_base = float(np.clip(np.mean(y), 0.50, 0.95))
    pool_var = float(np.clip(np.var(y, ddof=1) if len(y) >= 2 else 1.0, 0.25, 40.0))

    q_edges = np.quantile(x, np.linspace(0.05, 0.95, 15))
    inner_edges = np.unique(np.concatenate([q_edges, np.asarray(ecd.FIXED_EV_EDGES, dtype=float)]))
    bins = np.searchsorted(inner_edges, x, side="right")

    w0 = max(float(prior_weight), 1.0)
    inv_tau_sq = 1.0 / max(float(prior_tau) ** 2, 1e-6)
    bx_list: list[float] = []
    by_list: list[float] = []
    bw_list: list[float] = []
    bvar_list: list[float] = []
    for b in range(len(inner_edges) + 1):
        m = bins == b
        nb = int(m.sum())
        if nb == 0:
            continue
        xb = float(np.mean(x[m]))
        yb = float(np.mean(y[m]))
        vb = float(np.var(y[m], ddof=1)) if nb >= 2 else pool_var
        s2_shrunk = (max(nb - 1, 0) * vb + w0 * pool_var) / (max(nb - 1, 0) + w0)
        y_eb = (nb * yb + w0 * mu_base) / (nb + w0)
        bx_list.append(xb)
        by_list.append(float(np.clip(y_eb, MIN_EV_POST, MAX_EV_POST)))
        bw_list.append(float(nb))
        bvar_list.append(max(s2_shrunk, 0.25))

    bx = np.asarray(bx_list, dtype=float)
    by = np.asarray(by_list, dtype=float)
    bw = np.asarray(bw_list, dtype=float)
    bvar = np.asarray(bvar_list, dtype=float)
    order = np.argsort(bx, kind="mergesort")
    bx, by, bw, bvar = bx[order], by[order], bw[order], bvar[order]

    g_hat = np.clip(ecd.pav_isotonic(by, bw), MIN_EV_POST, MAX_EV_POST)
    # Conjugate Normal-Normal posterior SE per bin: 1 / (1/tau^2 + n_b / s_b^2)
    b_se = np.sqrt(1.0 / (inv_tau_sq + bw / np.maximum(bvar, 0.25)))

    cur_ev = cur_df["ev_raw"].to_numpy(dtype=float)
    ev_out = np.full(n_cur, np.nan, dtype=float)
    se_out = np.full(n_cur, float(prior_tau), dtype=float)
    ok = np.isfinite(cur_ev)
    if ok.any():
        if len(bx) == 1:
            ev_out[ok] = float(g_hat[0])
            se_out[ok] = float(b_se[0])
        else:
            ev_out[ok] = np.clip(np.interp(cur_ev[ok], bx, g_hat), MIN_EV_POST, MAX_EV_POST)
            se_out[ok] = np.maximum(np.interp(cur_ev[ok], bx, b_se), 1e-3)
    return ev_out, se_out


@dataclass(frozen=True)
class _ContDesignStats:
    cont_cols: tuple[str, ...]
    means: np.ndarray
    stds: np.ndarray
    active: np.ndarray


def _fit_cont_stats(df: pd.DataFrame, cols: Sequence[str], *, pool: str) -> _ContDesignStats:
    base_rate = float(lft.POOL_RATES[pool])
    means = np.zeros(len(cols), dtype=float)
    stds = np.ones(len(cols), dtype=float)
    active = np.zeros(len(cols), dtype=bool)
    for j, c in enumerate(cols):
        if c == "payout_rate_boost":
            arr = df["payout_rate_race"].to_numpy(dtype=float) - base_rate
        else:
            arr = df[c].to_numpy(dtype=float)
        fin = arr[np.isfinite(arr)]
        if len(fin) >= 5:
            m_j = float(np.mean(fin))
            s_j = float(np.std(fin, ddof=1))
            if np.isfinite(s_j) and s_j > 1e-6:
                means[j] = m_j
                stds[j] = s_j
                active[j] = True
    return _ContDesignStats(cont_cols=tuple(cols), means=means, stds=stds, active=active)


def _build_2d_design(
    df: pd.DataFrame,
    *,
    architecture: str,
    pool: str,
    cont_stats: _ContDesignStats,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build design matrix `X`, prior penalty diagonal `lam`, prior means `theta0_flags`,
    and monotone-constrained slope column indices."""
    n = len(df)
    ev_raw = df["ev_raw"].to_numpy(dtype=float)
    ev_c = np.clip(np.where(np.isfinite(ev_raw), ev_raw, 1.0), 0.40, 2.00)
    bands = df["odds_band"].astype(str).to_numpy()

    # Smooth monotone hinged basis centered at EV_raw = 1.0
    phi_cols = [ev_c - 1.0]
    for knot in HINGE_KNOTS:
        phi_cols.append(_softplus(ev_c - knot, SOFTPLUS_TAU) - _softplus(1.0 - knot, SOFTPLUS_TAU))
    phi_mat = np.column_stack(phi_cols)  # shape (n, 4)

    cols_list: list[np.ndarray] = []
    lam_list: list[float] = []
    is_band_int: list[bool] = []
    monotone_idx: list[int] = []

    for b in ODDS_BANDS:
        ind_b = (bands == b).astype(float)
        cols_list.append(ind_b)
        lam_list.append(DEFAULT_LAMBDA_BAND_INT)
        is_band_int.append(True)
        for m_i in range(phi_mat.shape[1]):
            monotone_idx.append(len(cols_list))
            cols_list.append(ind_b * phi_mat[:, m_i])
            lam_list.append(DEFAULT_LAMBDA_SLOPE if m_i == 0 else DEFAULT_LAMBDA_HINGE)
            is_band_int.append(False)

    if architecture in (ARCH_CONT_2D_FINE_REGIME, ARCH_CONT_2D_FULL_0AB):
        cat_groups: tuple[tuple[np.ndarray, tuple[str, ...]], ...] = (
            (df["sub_regime"].astype(str).to_numpy(), SUB_REGIMES),
            (df["fine_class"].astype(str).to_numpy(), FINE_CLASSES),
            (df["weight_type"].astype(str).to_numpy(), WEIGHT_TYPES),
            (
                np.where(
                    df["is_filly_only"].to_numpy(dtype=float) >= 0.5,
                    "filly_only",
                    "open_sex",
                ),
                FILLY_LEVELS,
            ),
            (df["rno_band"].astype(str).to_numpy(), RNO_BANDS),
            (df["venue_tier"].astype(str).to_numpy(), VENUE_TIERS),
            (df["field_band"].astype(str).to_numpy(), FIELD_BANDS),
        )
        for vals_arr, levels in cat_groups:
            for lvl in levels:
                cols_list.append((vals_arr == lvl).astype(float))
                lam_list.append(DEFAULT_LAMBDA_REGIME)
                is_band_int.append(False)

        base_rate = float(lft.POOL_RATES[pool])
        for j, cname in enumerate(cont_stats.cont_cols):
            if not cont_stats.active[j]:
                cols_list.append(np.zeros(n, dtype=float))
            else:
                if cname == "payout_rate_boost":
                    raw_v = df["payout_rate_race"].to_numpy(dtype=float) - base_rate
                else:
                    raw_v = df[cname].to_numpy(dtype=float)
                z_v = np.where(
                    np.isfinite(raw_v),
                    np.clip((raw_v - cont_stats.means[j]) / cont_stats.stds[j], -4.0, 4.0),
                    0.0,
                )
                cols_list.append(z_v)
            lam_list.append(DEFAULT_LAMBDA_CONT)
            is_band_int.append(False)

    x_mat = np.column_stack(cols_list) if cols_list else np.zeros((n, 0), dtype=float)
    return (
        x_mat,
        np.asarray(lam_list, dtype=float),
        np.asarray(is_band_int, dtype=bool),
        monotone_idx,
    )


def _solve_monotone_ridge(
    h_mat: np.ndarray,
    g_vec: np.ndarray,
    monotone_idx: Sequence[int],
) -> np.ndarray:
    """Solve `min 0.5 * theta^T H theta - g^T theta` with `theta[j] >= 0` on `monotone_idx`."""
    try:
        theta_unc = np.linalg.solve(h_mat, g_vec)
    except np.linalg.LinAlgError:
        theta_unc = np.linalg.lstsq(h_mat, g_vec, rcond=None)[0]

    m_idx = list(monotone_idx)
    if not m_idx or bool(np.all(theta_unc[m_idx] >= 0.0)):
        return theta_unc

    p = len(g_vec)
    m_set = set(m_idx)
    bounds = [(0.0, None) if j in m_set else (None, None) for j in range(p)]
    x0 = theta_unc.copy()
    x0[m_idx] = np.maximum(x0[m_idx], 0.0)

    def _obj(t: np.ndarray) -> float:
        return float(0.5 * (t @ (h_mat @ t)) - (g_vec @ t))

    def _jac(t: np.ndarray) -> np.ndarray:
        return h_mat @ t - g_vec

    opt = minimize(
        _obj,
        x0,
        jac=_jac,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500},
    )
    return np.asarray(opt.x, dtype=float)


def _fit_predict_cont_2d(
    prior_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    *,
    pool: str,
    architecture: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit weighted L2-regularized smooth monotone 2D (+ fine-regime / 0a-0b) ridge calibrator
    strictly on `< q` prior rows and compute analytical posterior `(ev_meta_post, se_meta_est)`."""
    n_cur = len(cur_df)
    default_base = float(lft.POOL_RATES[pool])
    sig_cur = np.clip(np.nan_to_num(cur_df["sigma_drift"].to_numpy(dtype=float), nan=0.0), 0.0, 2.0)
    drift_var_cur = np.square(sig_cur) if architecture == ARCH_CONT_2D_FULL_0AB else np.zeros(n_cur)

    if len(prior_df) < MIN_TRAIN_ROWS:
        return (
            np.full(n_cur, default_base, dtype=float),
            np.sqrt(0.0625 + drift_var_cur),
        )

    y = _realized_gross_return_1(prior_df)
    odds_p = np.maximum(prior_df["odds_eff_d"].to_numpy(dtype=float), 1.1)
    # Heteroscedastic inverse-variance weights: Var(Y) ~ odds - 1
    w = 1.0 / np.maximum(odds_p - 1.0, 0.5)
    mu_pool = float(np.clip(np.sum(w * y) / max(float(np.sum(w)), 1e-12), 0.50, 0.95))

    if architecture == ARCH_CONT_2D_ODDS:
        cont_cols: tuple[str, ...] = ()
    elif architecture == ARCH_CONT_2D_FINE_REGIME:
        cont_cols = ("flow_align", "agree_score", "payout_rate_boost")
    else:
        cont_cols = (
            "flow_align",
            "agree_score",
            "payout_rate_boost",
            "intraday_draw_ae",
            "intraday_front_ae",
            "kappa_pair_oof",
        )
    cont_stats = _fit_cont_stats(prior_df, cont_cols, pool=pool)

    x_tr, lam, is_band_int, monotone_idx = _build_2d_design(
        prior_df, architecture=architecture, pool=pool, cont_stats=cont_stats
    )
    theta0 = np.where(is_band_int, mu_pool, 0.0)

    wx = x_tr * w[:, None]
    xtwx = x_tr.T @ wx
    h_mat = xtwx + np.diag(lam)
    g_vec = x_tr.T @ (w * y) + lam * theta0

    theta = _solve_monotone_ridge(h_mat, g_vec, monotone_idx)

    # Analytical posterior variance: sigma_resid^2 * x^T (X^T W X + Lambda)^{-1} x (+ sigma_drift^2)
    resid = y - (x_tr @ theta)
    p = h_mat.shape[0]
    try:
        h_inv = np.linalg.solve(h_mat, np.eye(p, dtype=float))
    except np.linalg.LinAlgError:
        h_inv = np.linalg.pinv(h_mat)
    df_eff = float(np.trace(h_inv @ xtwx))
    denom = max(float(len(y)) - df_eff, 1.0)
    sigma_resid_sq = float(np.clip(np.sum(w * np.square(resid)) / denom, 0.25, 25.0))

    x_cur, _, _, _ = _build_2d_design(
        cur_df, architecture=architecture, pool=pool, cont_stats=cont_stats
    )
    ev_raw_cur = cur_df["ev_raw"].to_numpy(dtype=float)
    ev_raw_pred = x_cur @ theta
    ev_out = np.where(
        np.isfinite(ev_raw_cur), np.clip(ev_raw_pred, MIN_EV_POST, MAX_EV_POST), np.nan
    )

    lev = np.einsum("ij,jk,ik->i", x_cur, h_inv, x_cur)
    var_post = sigma_resid_sq * np.maximum(lev, 1e-8) + drift_var_cur
    se_out = np.sqrt(np.maximum(var_post, 1e-6))
    return ev_out, se_out


def fit_regime_meta_calibrator_oof(
    df: pd.DataFrame,
    *,
    decision: str,
    quarters: Sequence[str],
    architecture: str = ARCH_CONT_2D_FULL_0AB,
) -> pd.DataFrame:
    """Fit and predict strictly out-of-fold (`< quarter_k`) EV meta-calibration `(ev_meta_post,
    se_meta_est)` per `(decision, pool)` across `quarters` with zero `>= quarter_k` leakage."""
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture!r}; expected one of {ARCHITECTURES}")
    lft.validate_locked_pools(df)
    _ = str(decision)

    work = _prepare_causal_columns(df)
    n = len(work)
    if n == 0:
        work["ev_meta_post"] = np.zeros(0, dtype=float)
        work["se_meta_est"] = np.zeros(0, dtype=float)
        return work

    q_col = work["quarter"].astype(str).to_numpy()
    p_col = work["pool"].astype(str).to_numpy()

    not_j = (
        ~work["is_jump"].fillna(False).to_numpy(dtype=bool)
        if "is_jump" in work.columns
        else np.ones(n, dtype=bool)
    )
    not_f = (
        ~work["floor_bound"].fillna(False).to_numpy(dtype=bool)
        if "floor_bound" in work.columns
        else np.ones(n, dtype=bool)
    )
    starter_arr = (
        work["starter"].fillna(False).to_numpy(dtype=bool)
        if "starter" in work.columns
        else np.ones(n, dtype=bool)
    )
    refunded_arr = (
        work["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in work.columns
        else np.zeros(n, dtype=bool)
    )
    ev_arr = work["ev_raw"].to_numpy(dtype=float)
    odds_arr = work["odds_eff_d"].to_numpy(dtype=float)
    base_elig = (
        starter_arr
        & (~refunded_arr)
        & not_j
        & not_f
        & np.isfinite(ev_arr)
        & (ev_arr > 0.0)
        & np.isfinite(odds_arr)
        & (odds_arr > 0.0)
    )
    dml_pos = work["conf_dml"].to_numpy(dtype=float) > 0.0

    ev_post_all = np.full(n, np.nan, dtype=float)
    se_est_all = np.full(n, np.nan, dtype=float)
    train_end_all = (
        work["train_end_quarter"].astype(str).to_numpy(dtype=object)
        if "train_end_quarter" in work.columns
        else np.array([lft.prev_quarter(q) for q in q_col], dtype=object)
    )

    ordered_qs = sorted({str(q) for q in quarters})
    for q in ordered_qs:
        cur_q = q_col == q
        if not cur_q.any():
            continue
        pri_q_mask = (q_col < q) & base_elig
        prior_qs_seen = sorted({str(x) for x in q_col[q_col < q]})
        teq = prior_qs_seen[-1] if prior_qs_seen else lft.prev_quarter(q)
        train_end_all[cur_q] = teq

        for pool in LOCKED_POOLS:
            cur_idx = np.flatnonzero(cur_q & (p_col == pool))
            if len(cur_idx) == 0:
                continue
            cur_slice = work.iloc[cur_idx]

            pri_pool_mask = pri_q_mask & (p_col == pool)
            if architecture == ARCH_STEP_PAV_1D:
                pri_slice = work.loc[pri_pool_mask]
                ev_p, se_p = _fit_predict_step_pav_1d(pri_slice, cur_slice, pool=pool)
            else:
                # Calibrate continuous 2D models on playable DML+ prior rows when available
                # so negative-DML traps do not bias the positive-DML calibration surface.
                pri_dml_mask = pri_pool_mask & dml_pos
                pri_slice = (
                    work.loc[pri_dml_mask]
                    if int(pri_dml_mask.sum()) >= MIN_TRAIN_ROWS
                    else work.loc[pri_pool_mask]
                )
                ev_p, se_p = _fit_predict_cont_2d(
                    pri_slice, cur_slice, pool=pool, architecture=architecture
                )

            ev_post_all[cur_idx] = ev_p
            se_est_all[cur_idx] = se_p

    work["train_end_quarter"] = train_end_all
    work["ev_meta_post"] = ev_post_all
    work["se_meta_est"] = se_est_all
    return work


# ---------------------------------------------------------------------------------------------
# 3. Causal export, unified LCB gating, settlement, diagnostics, and family scoring
# ---------------------------------------------------------------------------------------------


def export_enriched_oof(
    enriched_by_decision: Mapping[str, pd.DataFrame],
    *,
    quarters: Sequence[str],
    export_root: Path,
) -> list[Path]:
    """Export strictly causal per-quarter candidate parquets (`EXPORT_COLUMNS`, zero outcome
    columns) to `<export_root>/<decision>/<quarter>.parquet`, refusing paths inside the repo."""
    safe_root = paths.outside_repo(Path(export_root), what="export_root")
    qs = [str(q) for q in quarters]
    written: list[Path] = []
    for dec in ("T-3", "BET"):
        if dec not in enriched_by_decision:
            raise ValueError(f"enriched_by_decision missing required decision {dec!r}")
        df_d = enriched_by_decision[dec]
        lft.validate_locked_pools(df_d)
        missing = [c for c in EXPORT_COLUMNS if c not in df_d.columns]
        if missing:
            raise ValueError(f"enriched frame at {dec} missing EXPORT_COLUMNS: {missing}")
        for q in qs:
            sub = df_d[df_d["quarter"].astype(str) == q].reset_index(drop=True)
            out_q = sub[list(EXPORT_COLUMNS)].copy()
            if not out_q.empty:
                mr.verify_causal_inputs(out_q)
            dest = safe_root / dec / f"{q}.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            out_q.to_parquet(dest, index=False)
            written.append(dest)
    return written


def variant_name(architecture: str, kappa_lcb: float) -> str:
    return f"{architecture}:k{float(kappa_lcb):.1f}"


def all_variant_specs(
    *,
    architectures: Sequence[str] = ARCHITECTURES,
    kappa_lcb_grid: Sequence[float] = DEFAULT_KAPPA_LCB,
) -> list[tuple[str, float]]:
    return [(str(arch), float(k)) for arch in architectures for k in kappa_lcb_grid]


def record_params(
    spec: Mapping[str, Any],
    *,
    architecture: str,
    kappa_lcb: float,
) -> dict[str, Any]:
    return {
        "pool": MULTIPOOL,
        "architecture": str(architecture),
        "kappa_lcb": float(kappa_lcb),
        "horizon": "T-3_then_BET",
        "leaderboard": {
            "kind": "model",
            "pool": MULTIPOOL,
            "rule": (
                f"flat ¥{STAKE:.0f} locked-4-pool {architecture} (T-3_then_BET) "
                f"when EV_meta - {float(kappa_lcb):.1f}*SE_meta > 1.0 and conf_dml > 0"
            ),
            "selection": "decision_time",
            "payout_rate": float(lft.POOL_RATES[MULTIPOOL]),
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def build_spec(
    *,
    quarters: Sequence[str],
    scored_quarters: Sequence[str] | None = None,
    pools: Sequence[str] = LOCKED_POOLS,
    architectures: Sequence[str] = ARCHITECTURES,
    kappa_lcb_grid: Sequence[float] = DEFAULT_KAPPA_LCB,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any] | None = None,
    family_id: str = FAMILY_ID,
) -> dict[str, Any]:
    qs = [str(q) for q in quarters]
    if len(qs) < 2:
        raise ValueError("quarters must contain at least 2 quarters (1 burn-in + >=1 scored)")
    sc_qs = (
        [str(q) for q in qs[1:]] if scored_quarters is None else [str(q) for q in scored_quarters]
    )
    if not sc_qs:
        raise ValueError("scored_quarters must be non-empty")
    bad_pools = sorted(set(str(p) for p in pools) - set(LOCKED_POOLS))
    if bad_pools:
        raise ValueError(f"pools outside locked pools {LOCKED_POOLS}: {bad_pools}")

    v_specs = all_variant_specs(architectures=architectures, kappa_lcb_grid=kappa_lcb_grid)
    rules = [variant_name(arch, k) for arch, k in v_specs]
    return {
        "family_id": str(family_id),
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": ["T-3", "BET"],
        "quarters": qs,
        "scored_quarters": sc_qs,
        "pools": [str(p) for p in pools],
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "odds_bands": list(ODDS_BANDS),
        "architectures": [str(a) for a in architectures],
        "kappa_lcb_grid": [float(k) for k in kappa_lcb_grid],
        "capacity_stake_yen": float(CAPACITY_STAKE_YEN),
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "upstream_ref": dict(upstream_ref or {}),
        "variants": {r: {} for r in rules},
        "inference": {
            "family": {
                "rules": rules,
                "block_size": BLOCK_SIZE,
                "stepm_fwer": STEPM_FWER,
            }
        },
    }


def select_lcb_tickets(
    enriched_by_decision: Mapping[str, pd.DataFrame],
    *,
    kappa_lcb: float,
    scored_quarters: Sequence[str],
) -> pd.DataFrame:
    """Apply unified causal LCB gate `R_lcb = ev_meta_post - kappa_lcb * se_meta_est > 1.0`
    and `conf_dml > 0.0` on natural pool horizons (`T-3` for `WIN`/`BRACKET_QUINELLA`, `BET` for
    `PLACE`/`QUINELLA`)."""
    q_set = {str(q) for q in scored_quarters}
    parts: list[pd.DataFrame] = []
    k_val = float(kappa_lcb)

    for dec, allowed_pools in (("T-3", T3_PASS_POOLS), ("BET", BET_PASS_POOLS)):
        df = enriched_by_decision[dec]
        if df.empty:
            continue
        lft.validate_locked_pools(df)
        not_j = (
            ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
            if "is_jump" in df.columns
            else np.ones(len(df), dtype=bool)
        )
        not_f = (
            ~df["floor_bound"].fillna(False).to_numpy(dtype=bool)
            if "floor_bound" in df.columns
            else np.ones(len(df), dtype=bool)
        )
        ev_p = pd.to_numeric(df["ev_meta_post"], errors="coerce").to_numpy(dtype=float)
        se_p = pd.to_numeric(df["se_meta_est"], errors="coerce").to_numpy(dtype=float)
        dml_p = pd.to_numeric(df["conf_dml"], errors="coerce").to_numpy(dtype=float)
        r_lcb = ev_p - k_val * se_p

        mask = (
            df["quarter"].astype(str).isin(q_set).to_numpy(dtype=bool)
            & df["pool"].astype(str).isin(allowed_pools).to_numpy(dtype=bool)
            & not_j
            & not_f
            & np.isfinite(ev_p)
            & np.isfinite(se_p)
            & (se_p > 0.0)
            & np.isfinite(dml_p)
            & (dml_p > 0.0)
            & (r_lcb > 1.0)
        )
        if mask.any():
            sub = df.loc[mask].copy()
            sub["decision"] = dec
            sub["r_lcb"] = r_lcb[mask]
            parts.append(sub)

    if not parts:
        return pd.DataFrame(columns=[*EXPORT_COLUMNS, "decision", "r_lcb"])
    return pd.concat(parts, ignore_index=True)


def _summarise_selection(
    picked: pd.DataFrame,
    *,
    total_races: int,
    boot: Mapping[str, Any],
) -> dict[str, Any]:
    n_bets = len(picked)
    if n_bets == 0:
        return {
            "n_bets": 0,
            "n_races": 0,
            "n_meetings": 0,
            "n_refunds": 0,
            "skip_rate": 1.0 if total_races > 0 else np.nan,
            "staked": 0.0,
            "received": 0.0,
            "return_per_100": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "sd_per_bet": np.nan,
        }
    rec = sd.settle_dutching_tickets(picked, stake=STAKE, capacity_stake=CAPACITY_STAKE_YEN)
    st = np.full(n_bets, float(STAKE), dtype=float)
    starter = picked["starter"].to_numpy(dtype=bool)
    refunded = (
        picked["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in picked.columns
        else np.zeros(n_bets, dtype=bool)
    )
    is_ref = (~starter) | refunded
    active = ~is_ref

    staked_tot = float(st.sum())
    rec_tot = float(rec.sum())
    ret_100 = 100.0 * rec_tot / staked_tot
    n_races_bet = int(picked["race_id"].nunique())
    n_meetings = int(picked["meeting_id"].nunique())

    m_codes, m_uniques = pd.factorize(picked["meeting_id"].astype(str).to_numpy(), sort=True)
    n_m = len(m_uniques)
    if n_m >= 2:
        reps = wr.ratio_bootstrap(
            np.bincount(m_codes, weights=rec, minlength=n_m),
            np.bincount(m_codes, weights=st, minlength=n_m),
            n_boot=int(boot["n_boot"]),
            seed=int(boot["seed"]),
        )
        level = float(boot["level"])
        lo = float(np.quantile(reps, 1.0 - level))
        hi = float(np.quantile(reps, level))
    else:
        lo, hi = np.nan, np.nan

    sd_bet = float(np.std(rec[active] / st[active], ddof=1)) if int(active.sum()) >= 2 else np.nan
    return {
        "n_bets": n_bets,
        "n_races": n_races_bet,
        "n_meetings": n_meetings,
        "n_refunds": int(is_ref.sum()),
        "skip_rate": float(1.0 - n_races_bet / total_races) if total_races > 0 else np.nan,
        "staked": staked_tot,
        "received": rec_tot,
        "return_per_100": ret_100,
        "lo": lo,
        "hi": hi,
        "sd_per_bet": sd_bet,
    }


def _compute_diagnostics(
    selected_by_variant: Mapping[str, pd.DataFrame],
    *,
    variant_specs: Sequence[tuple[str, float]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build explicit `win_rescue_diagnostics` (per WIN `odds_band`) and
    `bleed_reduction_diagnostics` (`ge30x`, `handicap`, `G1_G3`, `filly_only`, `OP_L`, `R12`)."""
    win_rows: list[dict[str, Any]] = []
    bleed_rows: list[dict[str, Any]] = []

    for arch, kappa in variant_specs:
        v_name = variant_name(arch, kappa)
        picked = selected_by_variant[v_name]
        if not picked.empty:
            rec_all = sd.settle_dutching_tickets(
                picked, stake=STAKE, capacity_stake=CAPACITY_STAKE_YEN
            )
            with_rec = picked.copy()
            with_rec["_rec"] = rec_all
        else:
            with_rec = picked.copy()
            with_rec["_rec"] = np.zeros(0, dtype=float)

        win_sub = (
            with_rec[with_rec["pool"].astype(str) == "WIN"] if not with_rec.empty else with_rec
        )
        for band in ODDS_BANDS:
            g = win_sub[win_sub["odds_band"].astype(str) == band] if not win_sub.empty else win_sub
            n_b = len(g)
            win_rows.append(
                {
                    "architecture": arch,
                    "kappa_lcb": float(kappa),
                    "variant": v_name,
                    "odds_band": band,
                    "n_bets": n_b,
                    "n_meetings": int(g["meeting_id"].nunique()) if n_b > 0 else 0,
                    "mean_ev_raw": float(g["ev_raw"].mean()) if n_b > 0 else np.nan,
                    "mean_ev_meta_post": float(g["ev_meta_post"].mean()) if n_b > 0 else np.nan,
                    "mean_se_meta_est": float(g["se_meta_est"].mean()) if n_b > 0 else np.nan,
                    "return_per_100": float(g["_rec"].mean()) if n_b > 0 else np.nan,
                }
            )

        if with_rec.empty:
            cell_masks: list[tuple[str, pd.DataFrame]] = [
                ("ge30x", with_rec),
                ("handicap", with_rec),
                ("G1_G3", with_rec),
                ("filly_only", with_rec),
                ("OP_L", with_rec),
                ("R12", with_rec),
            ]
        else:
            cell_masks = [
                ("ge30x", with_rec[with_rec["odds_band"].astype(str) == "ge30x"]),
                ("handicap", with_rec[with_rec["weight_type"].astype(str) == "handicap"]),
                ("G1_G3", with_rec[with_rec["fine_class"].astype(str) == "G1_G3"]),
                ("filly_only", with_rec[with_rec["is_filly_only"].to_numpy(dtype=float) >= 0.5]),
                ("OP_L", with_rec[with_rec["fine_class"].astype(str) == "OP_L"]),
                ("R12", with_rec[with_rec["rno_band"].astype(str) == "R12"]),
            ]
        for cell_name, grp in cell_masks:
            n_b = len(grp)
            bleed_rows.append(
                {
                    "architecture": arch,
                    "kappa_lcb": float(kappa),
                    "variant": v_name,
                    "cell": cell_name,
                    "n_bets": n_b,
                    "n_meetings": int(grp["meeting_id"].nunique()) if n_b > 0 else 0,
                    "mean_ev_meta_post": float(grp["ev_meta_post"].mean()) if n_b > 0 else np.nan,
                    "return_per_100": float(grp["_rec"].mean()) if n_b > 0 else np.nan,
                }
            )

    return pd.DataFrame(win_rows), pd.DataFrame(bleed_rows)


def _choose_recommended(returns_df: pd.DataFrame) -> dict[str, Any]:
    fallback = {
        "variant": variant_name(ARCH_CONT_2D_FULL_0AB, 0.5),
        "architecture": ARCH_CONT_2D_FULL_0AB,
        "kappa_lcb": 0.5,
    }
    if returns_df.empty:
        return fallback
    valid = returns_df[
        (returns_df["n_bets"] > 0) & np.isfinite(returns_df["return_per_100"].to_numpy(float))
    ].copy()
    if valid.empty:
        return fallback
    guarded = valid[valid["n_meetings"] >= 50]
    if not guarded.empty:
        valid = guarded
    valid["_lo_sort"] = valid["lo"].fillna(-np.inf)
    best = valid.sort_values(
        ["_lo_sort", "return_per_100", "variant"],
        ascending=[False, False, True],
        kind="mergesort",
    ).iloc[0]
    return {
        "variant": str(best["variant"]),
        "architecture": str(best["architecture"]),
        "kappa_lcb": float(best["kappa_lcb"]),
    }


def score_study(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> RegimeMetaCalibratorResult:
    """Fit all 4 meta-calibrator architectures strictly OOF (`< q`), evaluate the 12 frozen
    `(architecture x kappa_lcb)` variants under unified `R_lcb > 1.0 & conf_dml > 0` gating with
    `¥1,000` WAKU capacity dilution, D7 bootstrap, Hansen's SPA, and Romano-Wolf StepM."""
    fam_id = str(spec["family_id"])
    frozen = registry.frozen_spec(fam_id)
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {fam_id!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = [str(q) for q in spec["scored_quarters"]]
    architectures = [str(a) for a in spec.get("architectures", ARCHITECTURES)]
    kappa_grid = [float(k) for k in spec.get("kappa_lcb_grid", DEFAULT_KAPPA_LCB)]
    boot = spec["bootstrap"]

    for dec in ("T-3", "BET"):
        if dec not in candidates_by_decision:
            raise ValueError(f"candidates_by_decision missing required decision {dec!r}")
        lft.validate_locked_pools(candidates_by_decision[dec])

    enriched_by_arch: dict[str, dict[str, pd.DataFrame]] = {}
    for arch in architectures:
        enriched_by_arch[arch] = {}
        for dec in ("T-3", "BET"):
            say(f"[#1370] fitting {arch} strictly OOF (< q) at {dec}")
            enriched_by_arch[arch][dec] = fit_regime_meta_calibrator_oof(
                candidates_by_decision[dec],
                decision=dec,
                quarters=quarters,
                architecture=arch,
            )

    primary_arch = (
        ARCH_CONT_2D_FULL_0AB if ARCH_CONT_2D_FULL_0AB in enriched_by_arch else architectures[-1]
    )
    enriched_primary = enriched_by_arch[primary_arch]

    t3_in = enriched_primary["T-3"]
    bet_in = enriched_primary["BET"]
    scored_meta = pd.concat(
        [
            t3_in.loc[
                t3_in["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
            bet_in.loc[
                bet_in["quarter"].astype(str).isin(scored_quarters),
                ["race_id", "meeting_id", "race_date"],
            ],
        ],
        ignore_index=True,
    ).drop_duplicates("race_id")
    all_rids = pd.Index(scored_meta["race_id"].astype(str).unique())
    total_races = len(all_rids)

    v_specs = all_variant_specs(architectures=architectures, kappa_lcb_grid=kappa_grid)
    ret_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    per_variant_race_loss: dict[str, pd.Series] = {}
    selected_by_v: dict[str, pd.DataFrame] = {}

    for arch, kappa in v_specs:
        v_name = variant_name(arch, kappa)
        say(f"[#1370] scoring {v_name}")
        picked = select_lcb_tickets(
            enriched_by_arch[arch],
            kappa_lcb=kappa,
            scored_quarters=scored_quarters,
        )
        selected_by_v[v_name] = picked
        summ = _summarise_selection(picked, total_races=total_races, boot=boot)
        ret_rows.append(
            {
                "architecture": arch,
                "kappa_lcb": float(kappa),
                "variant": v_name,
                **summ,
            }
        )

        if picked.empty:
            per_variant_race_loss[v_name] = pd.Series(0.0, index=all_rids)
        else:
            rec_arr = sd.settle_dutching_tickets(
                picked, stake=STAKE, capacity_stake=CAPACITY_STAKE_YEN
            )
            loss_s = (
                pd.Series(float(STAKE) - rec_arr)
                .groupby(picked["race_id"].astype(str).to_numpy(), sort=False)
                .sum()
            )
            per_variant_race_loss[v_name] = loss_s.reindex(all_rids).fillna(0.0)

        f_metrics: list[FoldMetric] = []
        if summ["n_bets"] > 0 and np.isfinite(summ["return_per_100"]):
            f_metrics.append(
                FoldMetric(
                    fold="development",
                    metric="return_per_100",
                    value=float(summ["return_per_100"]),
                    lo=float(summ["lo"]) if np.isfinite(summ["lo"]) else None,
                    hi=float(summ["hi"]) if np.isfinite(summ["hi"]) else None,
                    n=int(summ["n_bets"]),
                )
            )
            if int(summ["n_meetings"]) > 0:
                f_metrics.append(
                    FoldMetric(
                        fold="development",
                        metric="n_meetings",
                        value=float(summ["n_meetings"]),
                        lo=None,
                        hi=None,
                        n=int(summ["n_meetings"]),
                    )
                )

        records.append(
            RunRecord(
                hypothesis_id=str(spec["hypothesis_id"]),
                family_id=fam_id,
                variant=v_name,
                ticket=int(spec["ticket"]),
                git_sha=git_sha,
                data_builds=dict(data_builds or {}),
                sources=tuple(sources),
                fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                components={
                    "model": "regime_meta_calibrator",
                    "architecture": arch,
                },
                params=record_params(spec, architecture=arch, kappa_lcb=kappa),
                metrics=tuple(f_metrics),
                status="scored",
            )
        )

    registry.append_many(records)

    clusters = scored_meta.set_index("race_id")["meeting_id"].reindex(all_rids)
    order = pd.to_datetime(scored_meta.set_index("race_id")["race_date"]).reindex(all_rids)
    losses_df = pd.DataFrame(
        {v: s.to_numpy(dtype=float) for v, s in per_variant_race_loss.items()},
        index=all_rids,
    )
    benchmark = pd.Series(0.0, index=all_rids)
    eff_block = min(BLOCK_SIZE, max(1, int(clusters.nunique()) // 2))
    spa_res, stepm_res = ecd.run_family_spa_stepm(
        benchmark,
        losses_df,
        clusters=clusters,
        order=order,
        block_size=eff_block,
        n_boot=int(boot["n_boot"]),
        seed=int(boot["seed"]),
        level=STEPM_FWER,
        registry=registry,
        family_id=fam_id,
    )

    win_diag, bleed_diag = _compute_diagnostics(selected_by_v, variant_specs=v_specs)
    ret_df = pd.DataFrame(ret_rows)
    rec_choice = _choose_recommended(ret_df)

    return RegimeMetaCalibratorResult(
        returns=ret_df,
        win_rescue_diagnostics=win_diag,
        bleed_reduction_diagnostics=bleed_diag,
        spa=spa_res,
        stepm=stepm_res,
        recommended=rec_choice,
        enriched_by_decision=enriched_primary,
        enriched_by_architecture=enriched_by_arch,
        selected_by_variant=selected_by_v,
        variant_count=registry.family_size(fam_id),
    )
