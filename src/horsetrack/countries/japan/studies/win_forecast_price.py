"""Win money study with calibrated final-odds forecast (#1330, epic #1185).

Implements D1 (A)'s calibrated final-price betting protocol on an upstream Win model's
out-of-fold probabilities at BET (primary) and T-3:

1. All-runner share residual forecasts (`models.final_odds.fit_residual`, `target="share"` only —
   no `_win` fits) for `ridge` and `gbm` (up to 400 rounds), renormalised per race so
   `sum_i q_hat_final,i = 1`, with JRA 0.1-grid floored plug-in odds `o_plug`.
2. Out-of-fold residual spread `sigma_b` and empirical conditional payout multiplier
   `kappa_b = E[O_final / O_plug | won, odds band b]`, each fitted strictly on earlier quarters
   (`< quarter_k`) with empirical Bayes shrinkage toward the prior-fold global factor.
3. Predictive interval coverage (50/80/95%) and PIT per quarter reported before any money row.
4. Primary calibrated expected return `EV = p * kappa_b * o_plug`, with raw plug-in (`kappa = 1`)
   and closed-form lognormal integration (`E[exp(-Y)] = exp(-mu + sigma^2 / 2) >= exp(-mu)`,
   positive Jensen sign) reported beside it as labelled diagnostics.
5. Flat ¥100 when `EV >= 1.0`, settled at real Win dividends (refunds and dead heats as #1294),
   meeting-clustered bootstrap (D7), matched market bettor and cash nulls, and per-quarter exports
   of `(o_plug, kappa_b, sigma_b, ev, ev_plugin, ev_lognorm, sd_ticket)` for #1331 and #1346.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan.models import final_odds as fm
from horsetrack.countries.japan.studies import final_odds as fs
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.missing_values_run import drop_ineligible
from horsetrack.countries.japan.studies.training_span import _days

TICKET = 1330
FAMILY_ID = "japan-win-forecast-price-v2"
HYPOTHESIS_ID = "E1330"
ALL = wr.ALL
STAKE = wr.STAKE
TENTHS = 10.0
MIN_ODDS = 1.0
MAX_ODDS = 9999.9
_EPS = 1e-9

SHARE_MODELS = ("ridge", "gbm")
BOARD_VARIANT = "board_at_d"
CALIBRATED_VARIANTS = ("ridge_calibrated", "gbm_calibrated")
FROZEN_VARIANTS = (BOARD_VARIANT, *CALIBRATED_VARIANTS)
DIAGNOSTIC_VARIANTS = (
    "ridge_plugin",
    "gbm_plugin",
    "ridge_lognorm",
    "gbm_lognorm",
    "final_odds_ceiling",
)
EXPORT_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "quarter",
    "odds_d",
    "p",
    "ln_q_hat",
    "o_plug",
    "kappa_b",
    "sigma_b",
    "ev",
    "ev_plugin",
    "ev_lognorm",
    "sd_ticket",
)
DEFAULT_PRIOR_WEIGHT = 20.0
DEFAULT_SIGMA_PRIOR_WEIGHT = 50.0
_Z_50 = 0.6744897501960817
_Z_80 = 1.2815515655446004
_Z_95 = 1.959963984540054


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


def model_dir(decision: str) -> Path:
    """Export directory for calibrated final-odds forecast parameters at `decision`."""
    return paths.data_dir() / "features" / "japan" / "models" / "win_forecast_price" / decision


def quarter_labels(race_date: Any) -> np.ndarray:
    """Quarter strings ('YYYYQn') aligned to `race_date`."""
    stamps = pd.DatetimeIndex(_days(race_date))
    return np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])


# ---------------------------------------------------------------------------------------------
# Pure pricing, Jensen-sign lognormal expectation, band calibration and coverage/PIT
# ---------------------------------------------------------------------------------------------


def renormalize_shares(raw_ln_share: Any, race_id: Any) -> np.ndarray:
    """Softmax within each race over finite `raw_ln_share` rows so shares sum to 1 per race."""
    x = np.asarray(raw_ln_share, dtype=float)
    ok = np.isfinite(x)
    out = np.full(len(x), np.nan)
    if not ok.any():
        return out
    codes, uniques = pd.factorize(np.asarray(race_id, dtype=object))
    n_races = len(uniques)
    mx = np.full(n_races, -np.inf)
    np.maximum.at(mx, codes[ok], x[ok])
    shifted = np.where(ok, x - mx[codes], -np.inf)
    w = np.where(ok, np.exp(shifted), 0.0)
    denom = np.bincount(codes, weights=w, minlength=n_races)
    valid = ok & (denom[codes] > 0)
    out[valid] = w[valid] / denom[codes[valid]]
    return out


def plugin_odds(q_hat: Any, *, payout_rate: float) -> np.ndarray:
    """Plug-in odds `payout_rate / q_hat` floored to JRA's 0.1 display grid, clipped to
    [1.0, 9999.9]."""
    q = np.asarray(q_hat, dtype=float)
    ok = np.isfinite(q) & (q > 0)
    out = np.full(len(q), np.nan)
    if not ok.any():
        return out
    raw = float(payout_rate) / q[ok]
    floored = np.floor(raw * TENTHS + _EPS) / TENTHS
    out[ok] = np.clip(floored, MIN_ODDS, MAX_ODDS)
    return out


def lognormal_expected_inv_share(mu: Any, sigma: Any) -> np.ndarray:
    """Exact expectation E[exp(-Y)] = exp(-mu + sigma^2 / 2) >= exp(-mu) for Y ~ N(mu, sigma^2)."""
    mu_a = np.asarray(mu, dtype=float)
    sig_a = np.asarray(sigma, dtype=float)
    ok = np.isfinite(mu_a) & np.isfinite(sig_a) & (sig_a >= 0)
    out = np.full(np.broadcast(mu_a, sig_a).shape, np.nan, dtype=float)
    if ok.any():
        exponent = np.clip(-mu_a + 0.5 * (sig_a**2), -700.0, 700.0)
        out = np.where(ok, np.exp(exponent), np.nan)
    return out


def lognormal_expected_odds(mu: Any, sigma: Any, *, payout_rate: float) -> np.ndarray:
    """Closed-form lognormal expected gross odds `payout_rate * exp(-mu + sigma^2 / 2)`, capped at
    MAX_ODDS."""
    inv = lognormal_expected_inv_share(mu, sigma)
    ok = np.isfinite(inv)
    out = np.full(inv.shape, np.nan, dtype=float)
    out[ok] = np.clip(float(payout_rate) * inv[ok], MIN_ODDS, MAX_ODDS)
    return out


def odds_band(odds: Any, edges: Sequence[float]) -> np.ndarray:
    """Band index in 0..len(edges) for each odds value (`searchsorted(edges, odds, 'left')`)."""
    arr = np.asarray(odds, dtype=float)
    e = np.asarray(edges, dtype=float)
    return np.searchsorted(e, np.where(np.isfinite(arr), arr, np.inf), side="left")


@dataclass(frozen=True)
class BandCalibration:
    sigma_by_band: dict[int, float]
    sigma_global: float
    kappa_by_band: dict[int, float]
    kappa_global: float
    n_resid: int
    n_winners: int


def fit_band_calibration(
    *,
    ln_q_hat: Any,
    ln_final_share: Any,
    o_plug: Any,
    final_odds: Any,
    won: Any,
    edges: Sequence[float],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    sigma_prior_weight: float = DEFAULT_SIGMA_PRIOR_WEIGHT,
) -> BandCalibration:
    """Fit per-band residual spread `sigma_b` and empirical conditional payout multiplier
    `kappa_b = E[O_final / O_plug | won, band b]` with shrinkage toward global prior-fold values."""
    lq = np.asarray(ln_q_hat, dtype=float)
    lf = np.asarray(ln_final_share, dtype=float)
    op = np.asarray(o_plug, dtype=float)
    of = np.asarray(final_odds, dtype=float)
    w = np.asarray(won, dtype=bool)
    bands = odds_band(op, edges)
    n_bands = len(edges) + 1

    # Residual spread sigma_b on all runners with finite forecast and final share
    ok_r = np.isfinite(lq) & np.isfinite(lf) & np.isfinite(op) & (op > 0)
    if not ok_r.any():
        raise ValueError("no prior rows with finite forecast and final share")
    sq_err = (lf[ok_r] - lq[ok_r]) ** 2
    var_global = max(float(np.mean(sq_err)), 1e-12)
    sigma_global = float(math.sqrt(var_global))

    sigma_by_band: dict[int, float] = {}
    b_r = bands[ok_r]
    for b in range(n_bands):
        m = b_r == b
        nb = int(m.sum())
        if nb == 0:
            sigma_by_band[b] = sigma_global
        else:
            var_b = (float(sq_err[m].sum()) + float(sigma_prior_weight) * var_global) / (
                nb + float(sigma_prior_weight)
            )
            sigma_by_band[b] = float(math.sqrt(max(var_b, 1e-12)))

    # Empirical conditional payout multiplier kappa_b on winners
    ok_w = w & np.isfinite(op) & (op > 0) & np.isfinite(of) & (of > 0)
    if not ok_w.any():
        raise ValueError("no prior winning rows with finite plug-in and final odds")
    ratios = of[ok_w] / op[ok_w]
    kappa_global = float(np.mean(ratios))
    kappa_by_band: dict[int, float] = {}
    b_w = bands[ok_w]
    for b in range(n_bands):
        m = b_w == b
        nb = int(m.sum())
        if nb == 0:
            kappa_by_band[b] = kappa_global
        else:
            kappa_by_band[b] = float(
                (float(ratios[m].sum()) + float(prior_weight) * kappa_global)
                / (nb + float(prior_weight))
            )

    return BandCalibration(
        sigma_by_band=sigma_by_band,
        sigma_global=sigma_global,
        kappa_by_band=kappa_by_band,
        kappa_global=kappa_global,
        n_resid=int(ok_r.sum()),
        n_winners=int(ok_w.sum()),
    )


def apply_band_values(
    odds: Any, by_band: Mapping[int, float], fallback: float, *, edges: Sequence[float]
) -> np.ndarray:
    """Map each row's `odds` to its band parameter, NaN where `odds` is not finite."""
    arr = np.asarray(odds, dtype=float)
    ok = np.isfinite(arr) & (arr > 0)
    out = np.full(len(arr), np.nan)
    if not ok.any():
        return out
    bands = odds_band(arr[ok], edges)
    out[ok] = np.array([by_band.get(int(b), fallback) for b in bands], dtype=float)
    return out


def calibrate_oof_quarters(
    oof: pd.DataFrame,
    *,
    edges: Sequence[float],
    payout_rate: float = wr.WIN_PAYOUT_RATE,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    sigma_prior_weight: float = DEFAULT_SIGMA_PRIOR_WEIGHT,
) -> pd.DataFrame:
    """For each quarter k, fit `(sigma_b, kappa_b)` on strictly earlier quarters (`< k`) only,
    and compute calibrated `ev`, `ev_plugin`, `ev_lognorm`, and `sd_ticket`."""
    q_col = oof["quarter"].astype(str).to_numpy()
    quarters = sorted(pd.unique(q_col))
    n = len(oof)
    sigma_out = np.full(n, np.nan)
    kappa_out = np.full(n, np.nan)
    for q in quarters:
        prior = q_col < q
        curr = q_col == q
        if not prior.any():
            continue
        p_df = oof.loc[prior]
        try:
            cal = fit_band_calibration(
                ln_q_hat=p_df["ln_q_hat"].to_numpy(dtype=float),
                ln_final_share=p_df["ln_final_share"].to_numpy(dtype=float),
                o_plug=p_df["o_plug"].to_numpy(dtype=float),
                final_odds=p_df["final_odds"].to_numpy(dtype=float),
                won=p_df["won"].to_numpy(dtype=bool),
                edges=edges,
                prior_weight=prior_weight,
                sigma_prior_weight=sigma_prior_weight,
            )
        except ValueError:
            continue
        op_curr = oof.loc[curr, "o_plug"].to_numpy(dtype=float)
        sigma_out[curr] = apply_band_values(
            op_curr, cal.sigma_by_band, cal.sigma_global, edges=edges
        )
        kappa_out[curr] = apply_band_values(
            op_curr, cal.kappa_by_band, cal.kappa_global, edges=edges
        )

    p = oof["p"].to_numpy(dtype=float)
    ln_q_hat = oof["ln_q_hat"].to_numpy(dtype=float)
    o_plug = oof["o_plug"].to_numpy(dtype=float)
    o_cal = kappa_out * o_plug
    o_lognorm = lognormal_expected_odds(ln_q_hat, sigma_out, payout_rate=payout_rate)

    ev = p * o_cal
    ev_plugin = p * o_plug
    ev_lognorm = p * o_lognorm
    # Unit-stake SD for a binary win bet with calibrated expected payout o_cal
    p_clip = np.clip(p, 0.0, 1.0)
    sd_ticket = np.where(
        np.isfinite(p) & np.isfinite(o_cal),
        o_cal * np.sqrt(p_clip * (1.0 - p_clip)),
        np.nan,
    )
    return pd.DataFrame(
        {
            "sigma_b": sigma_out,
            "kappa_b": kappa_out,
            "ev": ev,
            "ev_plugin": ev_plugin,
            "ev_lognorm": ev_lognorm,
            "sd_ticket": sd_ticket,
        },
        index=oof.index,
    )


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF via math.erf (no scipy dependency needed)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * (1.0 + math.erf(float(v) * inv_sqrt2)) for v in z], dtype=float)


def coverage_and_pit(
    *, quarter: Any, ln_final_share: Any, ln_q_hat: Any, sigma_b: Any
) -> pd.DataFrame:
    """Nominal 50/80/95% interval coverage and PIT mean/SD per quarter and overall."""
    q = np.asarray(quarter, dtype=str)
    lf = np.asarray(ln_final_share, dtype=float)
    lq = np.asarray(ln_q_hat, dtype=float)
    sig = np.asarray(sigma_b, dtype=float)
    ok = np.isfinite(lf) & np.isfinite(lq) & np.isfinite(sig) & (sig > 0)

    z = np.full(len(lf), np.nan)
    z[ok] = (lf[ok] - lq[ok]) / sig[ok]
    pit = np.full(len(lf), np.nan)
    if ok.any():
        pit[ok] = _norm_cdf(z[ok])

    rows: list[dict[str, Any]] = []
    periods = [ALL, *sorted(pd.unique(q[ok]))] if ok.any() else [ALL]
    for period in periods:
        m = ok if period == ALL else (ok & (q == period))
        n = int(m.sum())
        if n == 0:
            rows.append(
                {
                    "period": period,
                    "n_rows": 0,
                    "cov_50": np.nan,
                    "cov_80": np.nan,
                    "cov_95": np.nan,
                    "pit_mean": np.nan,
                    "pit_sd": np.nan,
                    "rmse": np.nan,
                }
            )
            continue
        az = np.abs(z[m])
        err = lf[m] - lq[m]
        rows.append(
            {
                "period": period,
                "n_rows": n,
                "cov_50": float(np.mean(az <= _Z_50)),
                "cov_80": float(np.mean(az <= _Z_80)),
                "cov_95": float(np.mean(az <= _Z_95)),
                "pit_mean": float(np.mean(pit[m])),
                "pit_sd": float(np.std(pit[m], ddof=0)),
                "rmse": float(np.sqrt(np.mean(err**2))),
            }
        )
    return pd.DataFrame(rows)


def stakes_from_ev(ev: Any, *, margin: float = 0.0) -> np.ndarray:
    """Flat STAKE where finite `ev >= 1.0 + margin`, else 0."""
    arr = np.asarray(ev, dtype=float)
    ok = np.isfinite(arr)
    return np.where(ok & (arr >= 1.0 + float(margin)), STAKE, 0.0)


def receipts(frame: pd.DataFrame, stake: Any) -> np.ndarray:
    """Delegate directly to #1294's settlement rule (refunds, dead heats, dividend check)."""
    return wr.receipts(frame, stake)


# ---------------------------------------------------------------------------------------------
# Spec and study execution
# ---------------------------------------------------------------------------------------------


def build_spec(
    *,
    decisions: Sequence[str],
    features: Sequence[str],
    late_features: Sequence[str],
    quarters: Sequence[str],
    embargo_days: int,
    penalty_grid: Sequence[float],
    late_factor: float,
    rounds_grid: Sequence[int],
    gbm_params: Mapping[str, Any],
    inner_splits: int,
    odds_edges: Sequence[float],
    bootstrap: Mapping[str, Any],
    null_seeds: Sequence[int],
    payout_rate: float,
    win_model_ref: Mapping[str, Any],
    fills: Mapping[str, Any] | None = None,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    sigma_prior_weight: float = DEFAULT_SIGMA_PRIOR_WEIGHT,
) -> dict[str, Any]:
    """Build the frozen pre-registered spec for #1330."""
    decisions = list(decisions)
    if not decisions or any(d not in fm.DECISIONS for d in decisions):
        raise ValueError(f"decisions must be subset of {fm.DECISIONS}, got {decisions}")
    quarters = sorted(set(str(q) for q in quarters))
    if len(quarters) < 2:
        raise ValueError("need at least 2 quarters (burn-in + scored)")
    features = list(features)
    if len(set(features)) != len(features):
        raise ValueError("duplicate feature in spec")
    stray = sorted(set(late_features) - set(features))
    if stray:
        raise ValueError(f"late features not in features: {stray}")
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": decisions,
        "primary_decision": decisions[0],
        "share_models": list(SHARE_MODELS),
        "variants": list(FROZEN_VARIANTS),
        "diagnostics": list(DIAGNOSTIC_VARIANTS),
        "variant_count": len(FROZEN_VARIANTS) * len(decisions),
        "quarters": quarters,
        "burn_in": quarters[0],
        "scored_quarters": quarters[1:],
        "embargo_days": int(embargo_days),
        "features": features,
        "late_features": list(late_features),
        "fills": dict(fills or {}),
        "penalty_grid": [float(v) for v in penalty_grid],
        "late_factor": float(late_factor),
        "rounds_grid": [int(v) for v in rounds_grid],
        "gbm_params": dict(gbm_params),
        "inner_splits": int(inner_splits),
        "odds_edges": [float(e) for e in odds_edges],
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "null_seeds": [int(s) for s in null_seeds],
        "payout_rate": float(payout_rate),
        "stake": float(STAKE),
        "prior_weight": float(prior_weight),
        "sigma_prior_weight": float(sigma_prior_weight),
        "win_model_ref": dict(win_model_ref),
    }


@dataclass(frozen=True)
class ForecastPriceResult:
    predictions: pd.DataFrame
    coverage: pd.DataFrame
    returns: pd.DataFrame
    nulls: pd.DataFrame
    fits: pd.DataFrame
    artifacts: pd.DataFrame
    variant_count: int


def _fills_for_decision(spec: Mapping[str, Any], decision: str) -> Mapping[str, str] | None:
    raw = spec.get("fills")
    if not raw:
        return None
    if decision in raw and isinstance(raw[decision], Mapping):
        return raw[decision]
    return raw


def _fit_one_fold(
    model_name: str,
    decision: str,
    fold: fs.OuterFold,
    frame: pd.DataFrame,
    spec: Mapping[str, Any],
) -> tuple[str, str, str, pd.DataFrame, dict[str, Any]]:
    t0 = time.monotonic()
    train = frame.iloc[fold.train_idx]
    test = frame.iloc[fold.test_idx]
    features = [c for c in spec["features"] if not fm.after_d(c, decision)]
    late = [c for c in spec["late_features"] if c in features]
    grid = spec["penalty_grid"] if model_name == "ridge" else spec["rounds_grid"]
    fit = fm.fit_residual(
        model_name,
        train,
        test,
        features=features,
        grid=grid,
        inner_splits=int(spec["inner_splits"]),
        embargo_days=int(spec["embargo_days"]),
        late_features=late,
        late_factor=float(spec["late_factor"]),
        params=spec["gbm_params"] if model_name == "gbm" else None,
        target="share",
        fills=_fills_for_decision(spec, decision),
    )
    raw_ln = test["ln_share_d"].to_numpy(dtype=float) + fit.residual
    q_hat = renormalize_shares(raw_ln, test["race_id"].to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_q_hat = np.where(q_hat > 0, np.log(q_hat), np.nan)
    o_plug = plugin_odds(q_hat, payout_rate=float(spec["payout_rate"]))
    pred = pd.DataFrame(
        {
            "decision": decision,
            "model": model_name,
            "quarter": fold.quarter,
            "race_id": test["race_id"].to_numpy(),
            "horse_id": test["horse_id"].to_numpy(),
            "race_date": test["race_date"].to_numpy(),
            "meeting_id": test["meeting_id"].to_numpy(),
            "odds_d": test["odds_d"].to_numpy(dtype=float),
            "final_odds": test["final_odds"].to_numpy(dtype=float),
            "ln_share_d": test["ln_share_d"].to_numpy(dtype=float),
            "ln_final_share": test["ln_final_share"].to_numpy(dtype=float),
            "won": test["won"].to_numpy(dtype=bool),
            "win_dividend": test["win_dividend"].to_numpy(dtype=float),
            "starter": test["starter"].to_numpy(dtype=bool),
            "p": test["p"].to_numpy(dtype=float),
            "ln_q_hat": ln_q_hat,
            "o_plug": o_plug,
        }
    )
    info = {
        "decision": decision,
        "model": model_name,
        "quarter": fold.quarter,
        "train_end": fold.train_end.isoformat(),
        "n_fit": int(fit.n_fit),
        "choice": float(fit.choice),
        "train_sigma": float(fit.sigma),
        "seconds": round(time.monotonic() - t0, 2),
    }
    return decision, model_name, fold.quarter, pred, info


def _summarise_variant(
    frame: pd.DataFrame,
    stake: np.ndarray,
    *,
    decision: str,
    variant: str,
    spec: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    boot = spec["bootstrap"]
    n_boot, level, seed = int(boot["n_boot"]), float(boot["level"]), int(boot["seed"])
    q_arr = frame["quarter"].astype(str).to_numpy()
    scored_qs = [str(q) for q in spec["scored_quarters"]]

    ret_rows: list[dict[str, Any]] = []
    for period in (ALL, *scored_qs):
        if period == ALL:
            sub = frame
            st = stake
        else:
            m = q_arr == period
            sub = frame.loc[m]
            st = stake[m]
        s = wr.summarise(sub, st, n_boot=n_boot, level=level, seed=seed)
        ret_rows.append({"decision": decision, "variant": variant, "period": period, **s})

    # Matched market bettor null on board odds_d
    null_rows: list[dict[str, Any]] = []
    if variant in FROZEN_VARIANTS:
        edges = tuple(float(e) for e in spec["odds_edges"])
        for null_seed in spec["null_seeds"]:
            m_st = wr.matched_stakes(frame, stake, price=wr.BOARD, edges=edges, seed=int(null_seed))
            s = wr.summarise(frame, m_st, n_boot=n_boot, level=level, seed=seed)
            null_rows.append(
                {
                    "decision": decision,
                    "variant": variant,
                    "null_seed": int(null_seed),
                    **s,
                }
            )
    return ret_rows, null_rows


_FORK_CTX: dict[str, Any] = {}


def _fork_worker(task: tuple[str, str, fs.OuterFold]):
    d, m, fold = task
    d_o, m_o, q_o, pred, info = _fit_one_fold(
        m, d, fold, _FORK_CTX["kept_frames"][d], _FORK_CTX["spec"]
    )
    print(
        f"[#1330] {d_o} {m_o} {q_o} choice={info['choice']} n={info['n_fit']} ({info['seconds']}s)",
        file=sys.stderr,
        flush=True,
    )
    return d_o, m_o, q_o, pred, info


def record_params(spec: Mapping[str, Any], *, decision: str, variant: str) -> dict[str, Any]:
    """Canonical RunRecord `params` (including `leaderboard`) shared by scored and failed records
    so `Registry.family_size` stays stable across retries."""
    return {
        "decision": str(decision),
        "variant": str(variant),
        "leaderboard": {
            "kind": "comparator" if variant == BOARD_VARIANT else "model",
            "pool": "WIN",
            "rule": f"flat ¥{float(spec['stake']):.0f} Win when EV >= 1 using {variant}",
            "selection": "decision_time",
            "payout_rate": float(spec["payout_rate"]),
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> ForecastPriceResult:
    """Run the frozen #1330 study across decisions, calibrate OOF sigma_b & kappa_b, report
    coverage/PIT and money rows, export per-quarter calibrated price parquets, and record
    registry entries."""
    frozen = registry.frozen_spec(spec["family_id"])
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {spec['family_id']!r} is not frozen with this spec")

    say = log or (lambda _msg: None)
    decisions = list(spec["decisions"])
    quarters = list(spec["quarters"])
    scored_qs = set(spec["scored_quarters"])
    edges = tuple(float(e) for e in spec["odds_edges"])

    # Clean eligibility per decision (identical to #1294)
    kept_frames: dict[str, pd.DataFrame] = {}
    for d in decisions:
        f, _dropped = drop_ineligible(frames[d], "odds_d")
        f = f.sort_values(["race_date", "race_id", "horse_id"], kind="stable").reset_index(
            drop=True
        )
        kept_frames[d] = f

    # Schedule all (decision, share_model, quarter) fold fits
    jobs: list[tuple[str, str, fs.OuterFold]] = []
    for d in decisions:
        folds = fs.outer_folds(
            kept_frames[d]["race_date"], quarters=quarters, embargo_days=int(spec["embargo_days"])
        )
        for m in spec["share_models"]:
            for fold in folds:
                jobs.append((d, m, fold))

    say(f"#1330: running {len(jobs)} share-forecast fold fits with workers={workers}")
    pred_parts: list[pd.DataFrame] = []
    fit_rows: list[dict[str, Any]] = []
    if int(workers) > 1 and os.environ.get("HORSETRACK_MP_FORK") == "1" and sys.platform == "linux":
        _FORK_CTX["kept_frames"] = kept_frames
        _FORK_CTX["spec"] = spec
        by_key: dict[tuple[str, str, str], tuple[pd.DataFrame, dict[str, Any]]] = {}
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=int(workers), maxtasksperchild=1) as pool:
                for d_o, m_o, q_o, pred, info in pool.imap_unordered(_fork_worker, jobs):
                    by_key[(d_o, m_o, q_o)] = (pred, info)
        finally:
            _FORK_CTX.clear()
        for d, m, fold in jobs:
            pred, info = by_key[(d, m, fold.quarter)]
            pred_parts.append(pred)
            fit_rows.append(info)
    elif int(workers) > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = [
                pool.submit(_fit_one_fold, m, d, fold, kept_frames[d], spec) for d, m, fold in jobs
            ]
            for fut in futs:
                d, m, q, pred, info = fut.result()
                pred_parts.append(pred)
                fit_rows.append(info)
                say(
                    f"[#1330] {d} {m} {q} choice={info['choice']} "
                    f"n={info['n_fit']} ({info['seconds']}s)"
                )
    else:
        for d, m, fold in jobs:
            d_o, m_o, q_o, pred, info = _fit_one_fold(m, d, fold, kept_frames[d], spec)
            pred_parts.append(pred)
            fit_rows.append(info)
            say(
                f"[#1330] {d_o} {m_o} {q_o} choice={info['choice']} "
                f"n={info['n_fit']} ({info['seconds']}s)"
            )

    all_preds = pd.concat(pred_parts, ignore_index=True)

    # Calibrate OOF sigma_b and kappa_b strictly on earlier quarters per (decision, model)
    calibrated_parts: list[pd.DataFrame] = []
    cov_parts: list[pd.DataFrame] = []
    ret_rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []
    artifact_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    for d in decisions:
        # Reference board_at_d & final_odds_ceiling on scored quarters
        base = all_preds[(all_preds["decision"] == d) & (all_preds["model"] == SHARE_MODELS[0])]
        base_scored = base[base["quarter"].isin(scored_qs)].reset_index(drop=True)

        ev_board = base_scored["p"].to_numpy(dtype=float) * base_scored["odds_d"].to_numpy(
            dtype=float
        )
        r_b, n_b = _summarise_variant(
            base_scored, stakes_from_ev(ev_board), decision=d, variant=BOARD_VARIANT, spec=spec
        )
        ret_rows.extend(r_b)
        null_rows.extend(n_b)

        ev_ceil = base_scored["p"].to_numpy(dtype=float) * base_scored["final_odds"].to_numpy(
            dtype=float
        )
        r_c, _ = _summarise_variant(
            base_scored,
            stakes_from_ev(ev_ceil),
            decision=d,
            variant="final_odds_ceiling",
            spec=spec,
        )
        ret_rows.extend(r_c)

        for m in spec["share_models"]:
            sub = all_preds[(all_preds["decision"] == d) & (all_preds["model"] == m)].copy()
            cal_cols = calibrate_oof_quarters(
                sub,
                edges=edges,
                payout_rate=float(spec["payout_rate"]),
                prior_weight=float(spec["prior_weight"]),
                sigma_prior_weight=float(spec["sigma_prior_weight"]),
            )
            sub = pd.concat([sub, cal_cols], axis=1)
            calibrated_parts.append(sub)

            scored = sub[sub["quarter"].isin(scored_qs)].reset_index(drop=True)

            # Coverage and PIT before any money row
            cov = coverage_and_pit(
                quarter=scored["quarter"].to_numpy(),
                ln_final_share=scored["ln_final_share"].to_numpy(dtype=float),
                ln_q_hat=scored["ln_q_hat"].to_numpy(dtype=float),
                sigma_b=scored["sigma_b"].to_numpy(dtype=float),
            )
            cov.insert(0, "model", m)
            cov.insert(0, "decision", d)
            cov_parts.append(cov)

            # Money rows: calibrated primary, plugin diagnostic, lognormal diagnostic
            cal_variant = f"{m}_calibrated"
            r_cal, n_cal = _summarise_variant(
                scored,
                stakes_from_ev(scored["ev"].to_numpy(dtype=float)),
                decision=d,
                variant=cal_variant,
                spec=spec,
            )
            ret_rows.extend(r_cal)
            null_rows.extend(n_cal)

            r_plug, _ = _summarise_variant(
                scored,
                stakes_from_ev(scored["ev_plugin"].to_numpy(dtype=float)),
                decision=d,
                variant=f"{m}_plugin",
                spec=spec,
            )
            ret_rows.extend(r_plug)

            r_ln, _ = _summarise_variant(
                scored,
                stakes_from_ev(scored["ev_lognorm"].to_numpy(dtype=float)),
                decision=d,
                variant=f"{m}_lognorm",
                spec=spec,
            )
            ret_rows.extend(r_ln)

            # Export per-quarter calibrated price parameters for #1331 and #1346
            stem = f"{spec['family_id']}-{spec_hash[:16]}"
            for q in sorted(scored_qs):
                q_df = scored[scored["quarter"] == q]
                if q_df.empty:
                    continue
                folder = model_dir(d) / stem / q
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{cal_variant}.parquet"
                q_df[list(EXPORT_COLUMNS)].to_parquet(path, index=False)
                artifact_rows.append(
                    {
                        "decision": d,
                        "variant": cal_variant,
                        "quarter": q,
                        "rows": len(q_df),
                        "path": str(path),
                    }
                )

        # Record registry entries for the frozen variants at this decision
        ret_df_tmp = pd.DataFrame(ret_rows)
        for v in FROZEN_VARIANTS:
            v_rows = ret_df_tmp[(ret_df_tmp["decision"] == d) & (ret_df_tmp["variant"] == v)]
            metrics: list[FoldMetric] = []
            for _, row in v_rows.iterrows():
                n_bets = int(row["n_bets"])
                val = float(row["return_per_100"])
                if n_bets == 0 or not np.isfinite(val):
                    continue
                fold_name = "development" if row["period"] == ALL else str(row["period"])
                lo = float(row["lo"]) if np.isfinite(row["lo"]) else None
                hi = float(row["hi"]) if np.isfinite(row["hi"]) else None
                metrics.append(
                    FoldMetric(
                        fold=fold_name,
                        metric="return_per_100",
                        value=val,
                        lo=lo,
                        hi=hi,
                        n=n_bets,
                    )
                )
                if row["period"] == ALL and "n_meetings" in row and np.isfinite(row["n_meetings"]):
                    n_m = int(row["n_meetings"])
                    metrics.append(
                        FoldMetric("development", "n_meetings", float(n_m), None, None, n_m)
                    )
            records.append(
                RunRecord(
                    hypothesis_id=str(spec["hypothesis_id"]),
                    family_id=str(spec["family_id"]),
                    variant=f"{v}:{d}",
                    ticket=int(spec["ticket"]),
                    git_sha=git_sha,
                    data_builds=dict(data_builds or {}),
                    sources=tuple(sources),
                    fold_scheme=(
                        f"expanding_quarterly:{spec['scored_quarters'][0]}"
                        f"-{spec['scored_quarters'][-1]}"
                    ),
                    components={"model": "win_forecast_price", "variant": v},
                    params=record_params(spec, decision=d, variant=v),
                    metrics=tuple(metrics),
                    status="scored",
                )
            )

    registry.append_many(records)

    return ForecastPriceResult(
        predictions=pd.concat(calibrated_parts, ignore_index=True),
        coverage=pd.concat(cov_parts, ignore_index=True),
        returns=pd.DataFrame(ret_rows),
        nulls=pd.DataFrame(null_rows),
        fits=pd.DataFrame(fit_rows),
        artifacts=pd.DataFrame(artifact_rows),
        variant_count=registry.family_size(str(spec["family_id"])),
    )
