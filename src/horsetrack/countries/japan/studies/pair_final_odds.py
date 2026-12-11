"""Pair-pool (`枠連` & `馬連`) closing-share drift nowcast and per-race takeout boosts (#1369).

Extends `#1293` / `#1330` `D1(A)` closing-price residual forecasting (`y = ln q_final - ln q_d`)
and predictive uncertainty (`sigma_drift`) from `WIN`-only to `BRACKET_QUINELLA` (`枠連`) and
`QUINELLA` (`馬連`) at `T-3` and `BET`, while integrating exact per-race JRA payout-rate boosts
(`takeout.race_takeout`: `0.775` base vs `0.80` Super Premium / `0.825` Premium / `0.85` Ultra
Premium) into plug-in closing odds `o_plug_pair`.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.countries.japan import takeout
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.training_span import _days, inner_folds

TICKET = 1369
FAMILY_ID = "japan-pair-final-odds-v1"
HYPOTHESIS_ID = "E1369"
ALL = wr.ALL

BRACKET_QUINELLA = "BRACKET_QUINELLA"
QUINELLA = "QUINELLA"
POOLS = (BRACKET_QUINELLA, QUINELLA)

RANDOM_WALK = "random_walk"
RIDGE = "ridge"
GBM = "gbm"
BLEND_RIDGE_GBM = "blend_ridge_gbm"
BASE_MODELS = (RIDGE, GBM)
VARIANTS = (RANDOM_WALK, RIDGE, GBM, BLEND_RIDGE_GBM)

DEFAULT_RIDGE_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)
DEFAULT_ROUNDS_GRID = (15, 30, 60, 120, 200)
DEFAULT_PRIOR_WEIGHT = 40.0
MIN_ODDS = 1.1
MAX_ODDS = 9999.9
TENTHS = 10.0
FIT_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError)

DEFAULT_QUARTERS = (
    "2021Q2",
    "2021Q3",
    "2021Q4",
    "2022Q1",
    "2022Q2",
    "2022Q3",
    "2022Q4",
    "2023Q1",
    "2023Q2",
    "2023Q3",
    "2023Q4",
    "2024Q1",
    "2024Q2",
    "2024Q3",
    "2024Q4",
    "2025Q1",
    "2025Q2",
    "2025Q3",
    "2025Q4",
    "2026Q1",
    "2026Q2",
    "2026Q3",
)

EXPORT_COLUMNS = (
    "race_id",
    "race_date",
    "quarter",
    "pool",
    "ticket_key",
    "odds_d",
    "ln_q_d",
    "mu_drift",
    "ln_q_hat_final",
    "payout_rate_race",
    "boost_kind",
    "o_plug_pair",
    "sigma_drift",
    "kappa_pair_oof",
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold this exact spec frozen for `japan-pair-final-odds-v1`."""


@dataclass(frozen=True)
class PairFinalOddsResult:
    comparison: pd.DataFrame
    coverage: pd.DataFrame
    blend_weights: pd.DataFrame
    chosen_by_decision_pool: dict[tuple[str, str], str]
    export_root: Path
    variant_count: int


def model_dir(decision: str, *, root: Path | None = None) -> Path:
    base = (
        (paths.data_dir() / "features" / "japan" / "models" / "pair_final_odds")
        if root is None
        else Path(root)
    )
    return base / str(decision)


# ---------------------------------------------------------------------------------------------
# 1. Per-race JRA payout-rate boosts & 0.1-grid plug-in odds
# ---------------------------------------------------------------------------------------------


def resolve_race_payout_rate(
    *,
    day: date | pd.Timestamp | str,
    venue: str,
    race_no: int,
    pool: str,
    race_class_raw: str | None = None,
    is_2yo_only: bool = False,
    calendar: takeout.BoostCalendar | None = None,
) -> takeout.RaceTakeout:
    """Resolve exact JRA payout rate (`0.775` base vs `0.80` Super / `0.825` Premium / `0.85`
    Ultra Premium on pair pools) for `(day, venue, race_no, pool)` via `takeout.race_takeout`."""
    if isinstance(day, pd.Timestamp):
        d_obj = day.date()
    elif isinstance(day, date):
        d_obj = day
    else:
        d_obj = pd.Timestamp(str(day)).date()
    v_str = str(venue).strip().upper()
    r_int = max(1, int(race_no))
    canonical_rid = f"jra:{d_obj.isoformat()}:{v_str}:{r_int:02d}"

    lbl = "" if race_class_raw is None or pd.isna(race_class_raw) else str(race_class_raw).strip()
    if not lbl or lbl.isdigit() or lbl.lower() in {"nan", "none", "<na>"}:
        lbl = "2歳未勝利" if is_2yo_only else "3歳以上条件"
    try:
        return takeout.race_takeout(
            canonical_rid,
            str(pool),
            calendar=calendar,
            race_class_raw=lbl,
        )
    except (ValueError, takeout.TakeoutUnknown):
        base_r = {
            "WIN": 0.80,
            "PLACE": 0.80,
            "BRACKET_QUINELLA": 0.775,
            "QUINELLA": 0.775,
            "QUINELLA_PLACE": 0.775,
            "FORECAST": 0.75,
            "TRIO": 0.75,
            "TIERCE": 0.725,
            "WIN5": 0.70,
        }.get(str(pool), 0.775)
        return takeout.RaceTakeout(
            pool=str(pool),
            base_rate=base_r,
            payout_rate=base_r,
            boost=None,
            boost_may_be_withheld=False,
        )


def plugged_pair_odds(q_hat: np.ndarray, payout_rate: np.ndarray | float) -> np.ndarray:
    """Compute JRA `0.1`-grid floored plug-in odds `floor_0.1(payout_rate / q_hat)` in
    `[1.1, 9999.9]`."""
    q_safe = np.maximum(np.asarray(q_hat, dtype=float), 1e-9)
    rate = np.asarray(payout_rate, dtype=float)
    raw = rate / q_safe
    floored = np.floor(raw * TENTHS + 1e-9) / TENTHS
    return np.clip(floored, MIN_ODDS, MAX_ODDS)


def _group_softmax_ln(ln_scores: np.ndarray, group_keys: np.ndarray) -> np.ndarray:
    """Return normalized log-shares `ln_q_hat` such that `sum_{i in g} exp(ln_q_hat_i) == 1.0`."""
    codes, uniques = pd.factorize(group_keys, sort=False)
    n_g = len(uniques)
    if n_g == 0:
        return np.empty(0, dtype=float)
    top = np.full(n_g, -np.inf, dtype=float)
    np.maximum.at(top, codes, ln_scores)
    e = np.exp(ln_scores - top[codes])
    den = np.bincount(codes, weights=e, minlength=n_g)
    lse = top + np.log(np.maximum(den, 1e-300))
    return ln_scores - lse[codes]


# ---------------------------------------------------------------------------------------------
# 2. Strictly causal pair trajectory & cross-pool arbitrage feature builder
# ---------------------------------------------------------------------------------------------


def build_pair_drift_features(df: pd.DataFrame, *, decision: str) -> pd.DataFrame:
    """Build strictly causal pre-`d` pair-board trajectory, cross-pool arbitrage, and race-regime
    features for `decision` (`T-3` or `BET`). `delta_ln_q_t3_bet` is strictly excluded at `T-3`."""
    dec = str(decision)
    if dec not in ("T-3", "BET"):
        raise ValueError(f"decision must be 'T-3' or 'BET', got {decision!r}")
    n = len(df)
    if n == 0:
        return pd.DataFrame(index=df.index)

    ln_q_d = pd.to_numeric(df["ln_q_d"], errors="coerce").fillna(-3.5).to_numpy(dtype=float)
    pre_t3 = (
        pd.to_numeric(df["delta_ln_q_t10_t3"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "delta_ln_q_t10_t3" in df.columns
        else np.zeros(n, dtype=float)
    )
    ln_harv = (
        pd.to_numeric(df["ln_q_harville_win_d"], errors="coerce").to_numpy(dtype=float)
        if "ln_q_harville_win_d" in df.columns
        else ln_q_d.copy()
    )
    ln_harv = np.where(np.isfinite(ln_harv), ln_harv, ln_q_d)
    arb_harv = np.clip(ln_q_d - ln_harv, -3.5, 3.5)

    ln_q_quin = (
        pd.to_numeric(df["ln_q_quin_agg_d"], errors="coerce").to_numpy(dtype=float)
        if "ln_q_quin_agg_d" in df.columns
        else ln_q_d.copy()
    )
    ln_q_quin = np.where(np.isfinite(ln_q_quin), ln_q_quin, ln_q_d)
    is_waku = (
        (df["pool"].astype(str).to_numpy() == BRACKET_QUINELLA).astype(float)
        if "pool" in df.columns
        else np.zeros(n, dtype=float)
    )
    arb_wq = np.clip((ln_q_d - ln_q_quin) * is_waku, -3.5, 3.5)

    rno = (
        pd.to_numeric(df["race_no"], errors="coerce").fillna(6.5).to_numpy(dtype=float)
        if "race_no" in df.columns
        else np.full(n, 6.5, dtype=float)
    )
    rno_norm = np.clip((rno - 6.5) / 5.5, -1.5, 1.5)
    is_r12 = (rno >= 12.0).astype(float)

    wt = (
        df["weight_type"].astype(str).str.lower().to_numpy()
        if "weight_type" in df.columns
        else np.full(n, "set", dtype=object)
    )
    is_hcap = np.array(["handicap" in str(x) or "ハンデ" in str(x) for x in wt], dtype=float)

    is_fem = (
        pd.to_numeric(df["is_filly_only"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "is_filly_only" in df.columns
        else np.zeros(n, dtype=float)
    )
    fs = (
        pd.to_numeric(df["field_size"], errors="coerce").fillna(14.0).to_numpy(dtype=float)
        if "field_size" in df.columns
        else np.full(n, 14.0, dtype=float)
    )
    fs_norm = np.clip((fs - 14.0) / 4.0, -2.5, 2.0)

    ven = (
        df["venue"].astype(str).str.upper().to_numpy()
        if "venue" in df.columns
        else np.full(n, "TOK", dtype=object)
    )
    is_major4 = np.isin(ven, ["TOK", "NAK", "KYO", "HSN"]).astype(float)
    is_local5 = np.isin(ven, ["SAP", "HAK", "FKS", "NII", "KOK"]).astype(float)

    p_rate = (
        pd.to_numeric(df["payout_rate_race"], errors="coerce").fillna(0.775).to_numpy(dtype=float)
        if "payout_rate_race" in df.columns
        else np.full(n, 0.775, dtype=float)
    )

    cols: dict[str, np.ndarray] = {
        "ln_q_d": ln_q_d,
        "ln_q_d_sq": np.clip(ln_q_d * ln_q_d, 0.0, 64.0),
        "delta_ln_q_t10_t3": np.clip(pre_t3, -3.0, 3.0),
        "arb_vs_harville_win": arb_harv,
        "arb_waku_vs_quin": arb_wq,
        "rno_norm": rno_norm,
        "is_r12": is_r12,
        "is_handicap": is_hcap,
        "is_filly_only": is_fem,
        "field_size_norm": fs_norm,
        "is_major4": is_major4,
        "is_local5": is_local5,
        "payout_rate_boost": p_rate - 0.775,
        "arb_harv_x_rno": arb_harv * rno_norm,
        "arb_wq_x_rno": arb_wq * rno_norm,
    }
    if dec == "BET":
        late_m = (
            pd.to_numeric(df["delta_ln_q_t3_bet"], errors="coerce").fillna(0.0).to_numpy(float)
            if "delta_ln_q_t3_bet" in df.columns
            else np.zeros(n, dtype=float)
        )
        cols["delta_ln_q_t3_bet"] = np.clip(late_m, -3.0, 3.0)
        cols["late_x_pre_momentum"] = cols["delta_ln_q_t3_bet"] * cols["delta_ln_q_t10_t3"]
    return pd.DataFrame(cols, index=df.index)


# ---------------------------------------------------------------------------------------------
# 3. Ridge & LightGBM drift residual fitters + race-sum renormalization
# ---------------------------------------------------------------------------------------------


def _fit_ridge_closed_form(
    x_tr: np.ndarray, y_tr: np.ndarray, lam: float
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    mu_x = np.mean(x_tr, axis=0)
    sd_x = np.std(x_tr, axis=0)
    sd_x = np.where((~np.isfinite(sd_x)) | (sd_x < 1e-8), 1.0, sd_x)
    xz = (x_tr - mu_x[None, :]) / sd_x[None, :]
    mu_y = float(np.mean(y_tr))
    yc = y_tr - mu_y
    k = xz.shape[1]
    gram = (xz.T @ xz) + float(lam) * np.eye(k, dtype=float)
    rhs = xz.T @ yc
    beta = np.linalg.solve(gram, rhs)
    return mu_y, mu_x, sd_x, beta


def _predict_ridge_closed_form(
    x_te: np.ndarray, params: tuple[float, np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    mu_y, mu_x, sd_x, beta = params
    xz = (x_te - mu_x[None, :]) / sd_x[None, :]
    return mu_y + (xz @ beta)


def fit_and_predict_pair_drift_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    decision: str,
    variant: str,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    rounds_grid: Sequence[int] = DEFAULT_ROUNDS_GRID,
    inner_splits: int = 2,
    embargo_days: int = 7,
) -> pd.DataFrame:
    """Fit `variant` (`ridge` or `gbm`) on `train` predicting `y = ln_q_final - ln_q_d` and
    return renormalized `(mu_drift, ln_q_hat_final)` on `test`."""
    if test.empty:
        return pd.DataFrame(
            {"mu_drift": np.empty(0), "ln_q_hat_final": np.empty(0)}, index=test.index
        )

    ln_qd_te = pd.to_numeric(test["ln_q_d"], errors="coerce").to_numpy(dtype=float)
    grp_te = (test["race_id"].astype(str) + "|" + test["pool"].astype(str)).to_numpy()

    if variant == RANDOM_WALK:
        ln_norm = _group_softmax_ln(ln_qd_te, grp_te)
        return pd.DataFrame(
            {"mu_drift": ln_norm - ln_qd_te, "ln_q_hat_final": ln_norm},
            index=test.index,
        )

    y_all = pd.to_numeric(train["ln_q_final"], errors="coerce").to_numpy(
        dtype=float
    ) - pd.to_numeric(train["ln_q_d"], errors="coerce").to_numpy(dtype=float)
    ok_tr = np.isfinite(y_all)
    if int(ok_tr.sum()) < 20:
        ln_norm = _group_softmax_ln(ln_qd_te, grp_te)
        return pd.DataFrame(
            {"mu_drift": ln_norm - ln_qd_te, "ln_q_hat_final": ln_norm},
            index=test.index,
        )

    tr_sub = train.loc[ok_tr].reset_index(drop=True)
    y_tr = np.clip(y_all[ok_tr], -3.5, 3.5)
    x_tr_df = build_pair_drift_features(tr_sub, decision=decision)
    x_te_df = build_pair_drift_features(test, decision=decision)
    x_tr = x_tr_df.to_numpy(dtype=float)
    x_te = x_te_df.to_numpy(dtype=float)

    try:
        splits = list(
            inner_folds(
                tr_sub["race_date"], n_splits=int(inner_splits), embargo_days=int(embargo_days)
            )
        )
    except ValueError:
        mid = max(1, int(0.7 * len(tr_sub)))
        splits = [(np.arange(0, mid), np.arange(mid, len(tr_sub)))]

    if variant == RIDGE:
        r_cands = [float(r) for r in ridge_grid]
        best_lam = r_cands[0]
        best_mse = np.inf
        for lam in r_cands:
            se_sum = 0.0
            n_sum = 0
            for f_i, v_i in splits:
                if len(f_i) < 5 or len(v_i) == 0:
                    continue
                pars = _fit_ridge_closed_form(x_tr[f_i], y_tr[f_i], lam)
                pred_v = _predict_ridge_closed_form(x_tr[v_i], pars)
                se_sum += float(np.sum(np.square(y_tr[v_i] - pred_v)))
                n_sum += len(v_i)
            mse = se_sum / max(1, n_sum)
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
        pars_full = _fit_ridge_closed_form(x_tr, y_tr, best_lam)
        mu_raw = np.clip(_predict_ridge_closed_form(x_te, pars_full), -2.5, 2.5)
    elif variant == GBM:
        import lightgbm as lgb
        from lightgbm.basic import LightGBMError

        r_grid = sorted({max(1, int(r)) for r in rounds_grid})
        min_leaf = min(200, max(8, len(tr_sub) // 20))
        lgb_params = {
            "objective": "huber",
            "alpha": 0.6,
            "learning_rate": 0.06,
            "max_depth": 4,
            "num_leaves": 15,
            "min_data_in_leaf": min_leaf,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 20.0,
            "max_bin": 63,
            "num_threads": 1,
            "verbose": -1,
            "deterministic": True,
            "force_col_wise": True,
            "seed": TICKET,
        }
        totals = dict.fromkeys(r_grid, 0.0)
        n_val = 0
        f_names = [f"f{j}" for j in range(x_tr.shape[1])]
        try:
            for f_i, v_i in splits:
                if len(f_i) < 16 or len(v_i) == 0:
                    continue
                d_in = lgb.Dataset(
                    x_tr[f_i], label=y_tr[f_i], feature_name=f_names, free_raw_data=False
                )
                bst = lgb.train(lgb_params, d_in, num_boost_round=r_grid[-1])
                for rc in r_grid:
                    pv = bst.predict(x_tr[v_i], num_iteration=rc)
                    totals[rc] += float(np.sum(np.square(y_tr[v_i] - pv)))
                n_val += len(v_i)
            best_r = min(r_grid, key=lambda r: (totals[r] / max(1, n_val), r))
            d_full = lgb.Dataset(x_tr, label=y_tr, feature_name=f_names, free_raw_data=False)
            bst_full = lgb.train(lgb_params, d_full, num_boost_round=best_r)
            mu_raw = np.clip(bst_full.predict(x_te, num_iteration=best_r), -2.5, 2.5)
        except LightGBMError as exc:
            raise RuntimeError(str(exc)) from exc
    else:
        raise ValueError(f"unknown pair drift variant: {variant!r}")

    ln_hat = _group_softmax_ln(ln_qd_te + mu_raw, grp_te)
    return pd.DataFrame(
        {
            "mu_drift": ln_hat - ln_qd_te,
            "ln_q_hat_final": ln_hat,
        },
        index=test.index,
    )


# ---------------------------------------------------------------------------------------------
# 4. Strictly `< q` Empirical-Bayes uncertainty `sigma_drift` & payout multiplier `kappa_pair_oof`
# ---------------------------------------------------------------------------------------------


def _odds_band_labels(odds: np.ndarray) -> np.ndarray:
    return np.where(
        odds < 6.0,
        "lt6x",
        np.where(odds < 15.0, "6_15x", np.where(odds < 30.0, "15_30x", "ge30x")),
    )


def attach_oof_drift_uncertainty_and_kappa(
    df: pd.DataFrame,
    *,
    quarters: Sequence[str],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> pd.DataFrame:
    """Attach strictly prior-quarter (`< q`) heteroskedastic `sigma_drift(pool, odds_band)` and
    Empirical-Bayes conditional payout multiplier `kappa_pair_oof(pool, odds_band)`."""
    if df.empty:
        out_e = df.copy()
        out_e["sigma_drift"] = pd.Series(dtype=float)
        out_e["kappa_pair_oof"] = pd.Series(dtype=float)
        return out_e

    out = df.copy()
    q_col = out["quarter"].astype(str).to_numpy()
    p_col = out["pool"].astype(str).to_numpy()
    od_col = pd.to_numeric(out["odds_d"], errors="coerce").fillna(10.0).to_numpy(dtype=float)
    b_col = _odds_band_labels(od_col)

    ln_fin = (
        pd.to_numeric(out["ln_q_final"], errors="coerce").to_numpy(dtype=float)
        if "ln_q_final" in out.columns
        else np.full(len(out), np.nan, dtype=float)
    )
    ln_hat = pd.to_numeric(out["ln_q_hat_final"], errors="coerce").to_numpy(dtype=float)
    resid_sq = np.square(ln_fin - ln_hat)

    o_fin = (
        pd.to_numeric(out["final_odds"], errors="coerce").to_numpy(dtype=float)
        if "final_odds" in out.columns
        else np.full(len(out), np.nan, dtype=float)
    )
    o_plug = pd.to_numeric(out["o_plug_pair"], errors="coerce").to_numpy(dtype=float)
    hit_arr = (
        out["hit"].fillna(False).to_numpy(dtype=bool)
        if "hit" in out.columns
        else np.zeros(len(out), dtype=bool)
    )

    sigma_out = np.full(len(out), 0.18, dtype=float)
    kappa_out = np.ones(len(out), dtype=float)
    w0 = max(float(prior_weight), 1.0)

    for q_k in sorted({str(q) for q in quarters}):
        curr_q = q_col == q_k
        if not curr_q.any():
            continue
        prior_q = q_col < q_k
        for pool in POOLS:
            cp_m = curr_q & (p_col == pool)
            if not cp_m.any():
                continue
            pp_m = prior_q & (p_col == pool) & np.isfinite(resid_sq)
            if int(pp_m.sum()) >= 10:
                var_glob = float(np.clip(np.mean(resid_sq[pp_m]), 1e-4, 1.5))
            else:
                var_glob = 0.0324  # 0.18^2

            hit_glob = prior_q & (p_col == pool) & hit_arr & np.isfinite(o_fin) & (o_plug > 0.0)
            if int(hit_glob.sum()) >= 5:
                ratios_g = np.clip(o_fin[hit_glob] / o_plug[hit_glob], 0.25, 3.0)
                kap_glob = float(
                    np.clip((np.sum(ratios_g) + w0) / (len(ratios_g) + w0), 0.70, 1.30)
                )
            else:
                kap_glob = 1.0

            for band in np.unique(b_col[cp_m]):
                cb_m = cp_m & (b_col == band)
                pb_m = pp_m & (b_col == band)
                nb = int(pb_m.sum())
                var_eb = (float(np.sum(resid_sq[pb_m])) + w0 * var_glob) / (float(nb) + w0)
                sigma_out[cb_m] = float(np.sqrt(np.clip(var_eb, 1e-4, 1.5)))

                hb_m = hit_glob & (b_col == band)
                nh = int(hb_m.sum())
                if nh > 0:
                    ratios_b = np.clip(o_fin[hb_m] / o_plug[hb_m], 0.25, 3.0)
                    kap_b = (float(np.sum(ratios_b)) + 0.5 * w0 * kap_glob) / (float(nh) + 0.5 * w0)
                else:
                    kap_b = kap_glob
                kappa_out[cb_m] = float(np.clip(kap_b, 0.65, 1.35))

    out["sigma_drift"] = sigma_out
    out["kappa_pair_oof"] = kappa_out
    return out


# ---------------------------------------------------------------------------------------------
# 5. Study spec, parallel fold runner, scoring & exports
# ---------------------------------------------------------------------------------------------


def build_spec(
    *,
    quarters: Sequence[str] = DEFAULT_QUARTERS,
    decisions: Sequence[str] = ("T-3", "BET"),
    pools: Sequence[str] = POOLS,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    rounds_grid: Sequence[int] = DEFAULT_ROUNDS_GRID,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    embargo_days: int = 7,
    inner_splits: int = 2,
    bootstrap: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    qs = [str(q) for q in quarters]
    if len(qs) < 2:
        raise ValueError("pair-final-odds study requires >= 2 quarters (1 burn-in + >= 1 scored)")
    ps = [str(p) for p in pools]
    for p in ps:
        if p not in POOLS:
            raise ValueError(f"unsupported pool {p!r}; expected subset of {POOLS}")
    boot = dict(bootstrap or {"n_boot": 10000, "level": 0.95, "seed": TICKET})
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "quarters": qs,
        "burn_in": qs[0],
        "decisions": [str(d) for d in decisions],
        "pools": ps,
        "variants": list(VARIANTS),
        "ridge_grid": [float(r) for r in ridge_grid],
        "rounds_grid": [int(r) for r in rounds_grid],
        "prior_weight": float(prior_weight),
        "embargo_days": int(embargo_days),
        "inner_splits": int(inner_splits),
        "bootstrap": boot,
        "export_columns": list(EXPORT_COLUMNS),
    }


_FORK_PAIR_CTX: dict[str, Any] = {}


def _fork_pair_worker(
    task: tuple[str, str, str],
) -> tuple[str, str, str, pd.DataFrame | str, float]:
    pool_name, q_k, model_name = task
    ctx = _FORK_PAIR_CTX
    df_dec: pd.DataFrame = ctx["df_dec"]
    day: np.ndarray = ctx["day"]
    q_arr: np.ndarray = ctx["q_arr"]
    p_arr: np.ndarray = ctx["p_arr"]
    spec: Mapping[str, Any] = ctx["spec"]
    dec: str = ctx["decision"]

    t0 = time.perf_counter()
    _, cutoff = wr._quarter_bounds(q_k, int(spec["embargo_days"]))
    try:
        tr_m = (p_arr == pool_name) & (day <= np.datetime64(cutoff, "D"))
        te_m = (p_arr == pool_name) & (q_arr == q_k)
        pred: pd.DataFrame | str = fit_and_predict_pair_drift_fold(
            df_dec.loc[tr_m],
            df_dec.loc[te_m],
            decision=dec,
            variant=model_name,
            ridge_grid=spec["ridge_grid"],
            rounds_grid=spec["rounds_grid"],
            inner_splits=int(spec["inner_splits"]),
            embargo_days=int(spec["embargo_days"]),
        )
    except FIT_ERRORS as exc:
        pred = f"{type(exc).__name__}: {exc}"
    sec = time.perf_counter() - t0
    return pool_name, q_k, model_name, pred, sec


def _fit_blend_alpha_oof(
    df_pool: pd.DataFrame,
    quarter: str,
    *,
    ridge_col: str,
    gbm_col: str,
) -> float:
    """Convex weight `w in [0, 1]` minimizing `< quarter` squared error of
    `w * ln_q_hat_ridge + (1 - w) * ln_q_hat_gbm` against `ln_q_final`."""
    prior = df_pool[df_pool["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        return 0.5
    y = pd.to_numeric(prior["ln_q_final"], errors="coerce").to_numpy(dtype=float)
    r = pd.to_numeric(prior[ridge_col], errors="coerce").to_numpy(dtype=float)
    g = pd.to_numeric(prior[gbm_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(r) & np.isfinite(g)
    if int(ok.sum()) < 20:
        return 0.5
    diff = r[ok] - g[ok]
    denom = float(np.dot(diff, diff))
    if denom <= 1e-12:
        return 0.5
    w_star = float(np.dot(y[ok] - g[ok], diff) / denom)
    return float(np.clip(w_star, 0.0, 1.0))


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    data_builds: Mapping[str, str] | None = None,
    export_root: Path | None = None,
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> PairFinalOddsResult:
    fam_id = str(spec["family_id"])
    expected_hash = _spec_hash(dict(spec))
    frozen_hash = registry.frozen_spec_hash(fam_id)
    if frozen_hash != expected_hash:
        raise SpecNotFrozen(
            f"family {fam_id!r} must be frozen under {expected_hash}, got {frozen_hash!r}"
        )

    say = (lambda msg: print(msg, file=sys.stderr, flush=True)) if log is None else log
    quarters = [str(q) for q in spec["quarters"]]
    scored_quarters = quarters[1:]
    pools = [str(p) for p in spec["pools"]]
    boot = spec["bootstrap"]
    sources = tuple(spec.get("sources", ("jravan", "jrdb", "teamnave")))
    target_root = (
        (paths.data_dir() / "features" / "japan" / "models" / "pair_final_odds")
        if export_root is None
        else Path(export_root)
    )

    comp_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []
    blend_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    chosen_map: dict[tuple[str, str], str] = {}

    for decision in spec["decisions"]:
        dec = str(decision)
        df_dec = frames[dec].copy().reset_index(drop=True)
        # Attach exact per-race takeout payout rates where absent
        if "payout_rate_race" not in df_dec.columns or "boost_kind" not in df_dec.columns:
            rates = np.empty(len(df_dec), dtype=float)
            boosts = np.empty(len(df_dec), dtype=object)
            race_cache: dict[tuple[str, str], tuple[float, str]] = {}
            for idx_r, (rid, dt_v, ven_v, rno_v, pl_v, rcr_v) in enumerate(
                zip(
                    df_dec["race_id"],
                    df_dec["race_date"],
                    df_dec.get("venue", pd.Series("TOK", index=df_dec.index)),
                    df_dec.get("race_no", pd.Series(6, index=df_dec.index)),
                    df_dec["pool"],
                    df_dec.get("race_class_raw", pd.Series("", index=df_dec.index)),
                    strict=True,
                )
            ):
                ck = (str(rid), str(pl_v))
                if ck not in race_cache:
                    rt = resolve_race_payout_rate(
                        day=dt_v,
                        venue=str(ven_v),
                        race_no=int(rno_v) if pd.notna(rno_v) else 6,
                        pool=str(pl_v),
                        race_class_raw="" if pd.isna(rcr_v) else str(rcr_v),
                    )
                    race_cache[ck] = (float(rt.payout_rate), str(rt.boost or "none"))
                rates[idx_r], boosts[idx_r] = race_cache[ck]
            df_dec["payout_rate_race"] = rates
            df_dec["boost_kind"] = boosts

        day = _days(df_dec["race_date"])
        q_arr = df_dec["quarter"].astype(str).to_numpy()
        p_arr = df_dec["pool"].astype(str).to_numpy()
        active_qs = [q for q in quarters if (q_arr == q).any()]

        # Random-walk baseline
        grp_all = (df_dec["race_id"].astype(str) + "|" + df_dec["pool"].astype(str)).to_numpy()
        ln_qd_all = pd.to_numeric(df_dec["ln_q_d"], errors="coerce").to_numpy(dtype=float)
        df_dec[f"ln_hat_{RANDOM_WALK}"] = _group_softmax_ln(ln_qd_all, grp_all)
        df_dec[f"ln_hat_{RIDGE}"] = np.nan
        df_dec[f"ln_hat_{GBM}"] = np.nan
        df_dec[f"ln_hat_{BLEND_RIDGE_GBM}"] = np.nan

        tasks = [(pl, q_k, m_n) for pl in pools for q_k in active_qs for m_n in BASE_MODELS]
        if int(workers) > 1 and sys.platform == "linux":
            _FORK_PAIR_CTX.update(
                {
                    "df_dec": df_dec,
                    "day": day,
                    "q_arr": q_arr,
                    "p_arr": p_arr,
                    "spec": spec,
                    "decision": dec,
                }
            )
            try:
                mp_ctx = mp.get_context("fork")
                ran = []
                wave = max(int(workers) * 3, 1)
                for w_start in range(0, len(tasks), wave):
                    chunk = tasks[w_start : w_start + wave]
                    with ProcessPoolExecutor(
                        max_workers=min(int(workers), len(chunk)),
                        mp_context=mp_ctx,
                    ) as pool_ex:
                        ran.extend(pool_ex.map(_fork_pair_worker, chunk))
            finally:
                _FORK_PAIR_CTX.clear()
        else:

            def _sync_task(
                t: tuple[str, str, str],
                _df: pd.DataFrame = df_dec,
                _day: np.ndarray = day,
                _qa: np.ndarray = q_arr,
                _pa: np.ndarray = p_arr,
                _dec: str = dec,
            ) -> tuple[str, str, str, pd.DataFrame | str, float]:
                pl_n, q_n, m_n = t
                t0 = time.perf_counter()
                _, cutoff = wr._quarter_bounds(q_n, int(spec["embargo_days"]))
                try:
                    tr_m = (_pa == pl_n) & (_day <= np.datetime64(cutoff, "D"))
                    te_m = (_pa == pl_n) & (_qa == q_n)
                    pr: pd.DataFrame | str = fit_and_predict_pair_drift_fold(
                        _df.loc[tr_m],
                        _df.loc[te_m],
                        decision=_dec,
                        variant=m_n,
                        ridge_grid=spec["ridge_grid"],
                        rounds_grid=spec["rounds_grid"],
                        inner_splits=int(spec["inner_splits"]),
                        embargo_days=int(spec["embargo_days"]),
                    )
                except FIT_ERRORS as exc:
                    pr = f"{type(exc).__name__}: {exc}"
                return pl_n, q_n, m_n, pr, time.perf_counter() - t0

            if int(workers) > 1:
                with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                    ran = list(ex.map(_sync_task, tasks))
            else:
                ran = [_sync_task(t) for t in tasks]

        for pl_n, q_n, m_n, pr, sec in ran:
            if isinstance(pr, str):
                say(f"[#1369] {dec} {pl_n} {q_n} {m_n}: failed ({pr})")
                raise RuntimeError(f"pair drift fold failed for {dec} {pl_n} {q_n} {m_n}: {pr}")
            te_m = (p_arr == pl_n) & (q_arr == q_n)
            df_dec.loc[te_m, f"ln_hat_{m_n}"] = pr["ln_q_hat_final"].to_numpy(dtype=float)
            say(f"[#1369] {dec} {pl_n} {q_n} {m_n}: fitted ({sec:.1f}s)")

        # Build `< q` OOF convex blend per pool
        for pl_n in pools:
            pl_mask = p_arr == pl_n
            sub_pl = df_dec.loc[pl_mask]
            for q_n in active_qs:
                qm = pl_mask & (q_arr == q_n)
                if not qm.any():
                    continue
                if q_n == active_qs[0]:
                    w_b = 0.5
                else:
                    w_b = _fit_blend_alpha_oof(
                        sub_pl, q_n, ridge_col=f"ln_hat_{RIDGE}", gbm_col=f"ln_hat_{GBM}"
                    )
                    blend_rows.append(
                        {"decision": dec, "pool": pl_n, "quarter": q_n, "w_ridge": round(w_b, 4)}
                    )
                raw_b = w_b * df_dec.loc[qm, f"ln_hat_{RIDGE}"].to_numpy(float) + (
                    1.0 - w_b
                ) * df_dec.loc[qm, f"ln_hat_{GBM}"].to_numpy(float)
                df_dec.loc[qm, f"ln_hat_{BLEND_RIDGE_GBM}"] = _group_softmax_ln(raw_b, grp_all[qm])

        # Score variants on scored_quarters against random_walk with D7 meeting bootstrap
        sc_mask = np.isin(q_arr, scored_quarters)
        ln_fin_all = pd.to_numeric(df_dec["ln_q_final"], errors="coerce").to_numpy(dtype=float)
        rw_se_all = np.square(ln_fin_all - df_dec[f"ln_hat_{RANDOM_WALK}"].to_numpy(float))

        for pl_n in pools:
            best_v = BLEND_RIDGE_GBM
            best_gain = -np.inf
            for v_name in VARIANTS:
                v_se = np.square(ln_fin_all - df_dec[f"ln_hat_{v_name}"].to_numpy(float))
                valid_m = sc_mask & (p_arr == pl_n) & np.isfinite(rw_se_all) & np.isfinite(v_se)
                sub_v = df_dec.loc[valid_m]
                gain_row = rw_se_all[valid_m] - v_se[valid_m]
                race_gain = (
                    pd.Series(gain_row)
                    .groupby(sub_v["race_id"].astype(str).to_numpy(), sort=False)
                    .mean()
                )
                r_meta = (
                    sub_v[["race_id", "meeting_id", "quarter"]]
                    .drop_duplicates("race_id")
                    .set_index("race_id")
                )
                clust_s = r_meta.loc[race_gain.index, "meeting_id"]
                if v_name == RANDOM_WALK or len(race_gain) < 2 or int(clust_s.nunique()) < 2:
                    est, lo, hi = 0.0, 0.0, 0.0
                else:
                    ci = paired_bootstrap(
                        race_gain,
                        clust_s,
                        n_boot=int(boot["n_boot"]),
                        level=float(boot["level"]),
                        seed=int(boot["seed"]),
                    )
                    est, lo, hi = float(ci.mean), float(ci.lo), float(ci.hi)
                if v_name != RANDOM_WALK and est > best_gain:
                    best_gain = est
                    best_v = v_name

                comp_rows.append(
                    {
                        "decision": dec,
                        "pool": pl_n,
                        "variant": v_name,
                        "races": len(race_gain),
                        "meetings": int(clust_s.nunique()),
                        "mse_gain_vs_rw": est,
                        "lo": lo,
                        "hi": hi,
                    }
                )
                f_metrics = [
                    FoldMetric(
                        fold=ALL,
                        metric="mse_gain_vs_rw",
                        value=est,
                        lo=lo,
                        hi=hi,
                        n=len(race_gain),
                    ),
                ]
                for q_k in scored_quarters:
                    qr = r_meta.index[r_meta["quarter"] == q_k].intersection(race_gain.index)
                    if len(qr) > 0:
                        f_metrics.append(
                            FoldMetric(
                                fold=q_k,
                                metric="mse_gain_vs_rw",
                                value=float(race_gain.reindex(qr).mean()),
                                lo=None,
                                hi=None,
                                n=len(qr),
                            )
                        )
                records.append(
                    RunRecord(
                        hypothesis_id=str(spec["hypothesis_id"]),
                        family_id=fam_id,
                        variant=f"{pl_n}:{dec}:{v_name}",
                        ticket=int(spec["ticket"]),
                        git_sha=git_sha,
                        data_builds=dict(data_builds or {}),
                        sources=sources,
                        fold_scheme=f"expanding_quarterly:{scored_quarters[0]}-{scored_quarters[-1]}",
                        components={"model": v_name, "pool": pl_n},
                        params={"decision": dec, "pool": pl_n, "variant": v_name},
                        metrics=tuple(f_metrics),
                        status="scored",
                    )
                )
            chosen_map[(dec, pl_n)] = best_v

        # Build causal OOF export using `blend_ridge_gbm` (pre-declared primary drift ensemble)
        exp_work = df_dec.copy()
        exp_work["ln_q_hat_final"] = exp_work[f"ln_hat_{BLEND_RIDGE_GBM}"]
        exp_work["mu_drift"] = exp_work["ln_q_hat_final"] - exp_work["ln_q_d"]
        exp_work["o_plug_pair"] = plugged_pair_odds(
            np.exp(exp_work["ln_q_hat_final"].to_numpy(float)),
            exp_work["payout_rate_race"].to_numpy(float),
        )
        exp_work = attach_oof_drift_uncertainty_and_kappa(
            exp_work,
            quarters=active_qs,
            prior_weight=float(spec["prior_weight"]),
        )

        # Predictive interval coverage diagnostics (50%, 80%, 95%) on scored quarters
        for pl_n in pools:
            cm = sc_mask & (p_arr == pl_n) & np.isfinite(ln_fin_all)
            if cm.any():
                z_abs = np.abs(
                    (ln_fin_all[cm] - exp_work.loc[cm, "ln_q_hat_final"].to_numpy(float))
                    / np.maximum(exp_work.loc[cm, "sigma_drift"].to_numpy(float), 1e-6)
                )
                cov_rows.append(
                    {
                        "decision": dec,
                        "pool": pl_n,
                        "n_rows": int(cm.sum()),
                        "cov_50": round(float(np.mean(z_abs <= 0.6745)), 4),
                        "cov_80": round(float(np.mean(z_abs <= 1.2816)), 4),
                        "cov_95": round(float(np.mean(z_abs <= 1.9600)), 4),
                    }
                )

        dec_dir = model_dir(dec, root=target_root)
        dec_dir.mkdir(parents=True, exist_ok=True)
        for q_k in scored_quarters:
            qm = q_arr == q_k
            if qm.any():
                exp_work.loc[qm, list(EXPORT_COLUMNS)].to_parquet(
                    dec_dir / f"{q_k}.parquet", index=False
                )

    registry.append_many(records)
    return PairFinalOddsResult(
        comparison=pd.DataFrame(comp_rows),
        coverage=pd.DataFrame(cov_rows),
        blend_weights=pd.DataFrame(blend_rows),
        chosen_by_decision_pool=chosen_map,
        export_root=target_root,
        variant_count=registry.family_size(fam_id),
    )
