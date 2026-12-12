"""Live-vs-Backtest inference parity serializers, model wrappers, and bundle builder (#1372).

Eliminates all five pre-live parity gaps between the study pipeline (`0a` `dual_stage_order`,
`0b` `pair_final_odds`, `#1342/#1343` `place_model`, `#1359` `ev_calibration_dml`, `#1370`
`regime_meta_calibrator`, and `dynamic_staking_v3`) and live race-day scoring (`playbook_live.py`):

1. `DualStageLiveModel`: fits, serializes, reloads, and scores all 4 `0a` base models
   (`elastic_condlogit`, `gbm_depth4_et`, `gbm_pl_depth3`, `gbm_cofinish_depth4`) plus Stage-1
   simplex blend `(w_vec, b_hat)`, `stage2_coef`, `stage3_coef`, and 6-feature pairwise synergy
   `theta_psi` — producing exact `(u_1, u_2, u_3, psi, p_1, p_top2, p_top3, agree_score,
   pair_p_top2, bracket_p_top2)` on live races.
2. `PairFinalOddsLiveModel`: fits, serializes, reloads, and scores `0b` pair closing-share drift
   (Ridge + Huber LightGBM + `< q` convex blend weight + `< q` EB `sigma_drift` & `kappa_pair_oof`
   + `< q` `pair_blend_alpha`) for `BRACKET_QUINELLA` and `QUINELLA`.
3. `PlaceLiveModel`: fits, serializes, reloads, and scores `#1342/#1343` board-anchored `place_gbm`
   (`offset_a + offset_b * logit(q_place) + raw_gbm`, exact sum-to-`k_places`) logit-blended with
   `0a` `p_top_k` via `place_blend_w`.
4. `save_dml_model_json` / `load_dml_model_json`: lossless JSON persistence for `#1359`
   `CrossFittedDMLModel` so `playbook_live` evaluates true orthogonal `conf_dml` via
   `attach_ticket_dml_confidence` instead of an `ev_meta_post - 1` stub.
5. `fit_live_parity_bundle_from_frames` & `evaluate_race_parity_reference`: builds full-parity
   `P1` (`< 2026Q3`) and `P2` (`<= 2026-11-30`, `0` holdout opens) bundles outside the repository.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.countries.japan.models import gbm_softmax as gbm
from horsetrack.countries.japan.studies import dual_stage_order as dso
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import dynamic_staking_v2_run as ds2r
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import gbm_blend_pl as bp
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import place_model as pmod
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.missing_values_run import drop_ineligible
from horsetrack.countries.japan.studies.training_span import inner_folds

CONT_COLS: tuple[str, ...] = (
    "flow_align",
    "agree_score",
    "payout_rate_boost",
    "intraday_draw_ae",
    "intraday_front_ae",
    "kappa_pair_oof",
)


# ---------------------------------------------------------------------------------------------
# 1. Dual-Stage (`0a`) Live Ordering Model
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _ElasticCondLogitState:
    means: np.ndarray
    stds: np.ndarray
    miss_col_indices: tuple[int, ...]
    ln_q_train_mean: float
    cross_col_indices: tuple[int, ...]
    coef: np.ndarray
    ridge: float

    def design(self, x_raw: np.ndarray, ln_q: np.ndarray) -> np.ndarray:
        parts: list[np.ndarray] = [ln_q.astype(np.float32)[:, None]]
        nan_m = np.isnan(x_raw)
        means_f = self.means.astype(np.float32)
        stds_f = self.stds.astype(np.float32)
        filled = np.where(nan_m, means_f[None, :], x_raw)
        z = np.clip((filled - means_f[None, :]) / stds_f[None, :], -8.0, 8.0)
        parts.append(z)
        if self.miss_col_indices:
            parts.append(nan_m[:, list(self.miss_col_indices)].astype(np.float32))
        if self.cross_col_indices:
            lq_c = (ln_q - float(self.ln_q_train_mean)).astype(np.float32)
            parts.append(z[:, list(self.cross_col_indices)] * lq_c[:, None])
        return np.hstack(parts)

    def predict(self, x_df: pd.DataFrame, race_id: np.ndarray, ln_q: np.ndarray) -> dict[str, Any]:
        x_lin = self.design(x_df.to_numpy(dtype=np.float32), ln_q)
        margin = (x_lin @ self.coef.astype(np.float32)).astype(np.float64)
        return dso._predict_from_margin(margin, race_id, ln_q)

    def to_dict(self) -> dict[str, Any]:
        return {
            "means": [float(v) for v in self.means],
            "stds": [float(v) for v in self.stds],
            "miss_col_indices": list(self.miss_col_indices),
            "ln_q_train_mean": float(self.ln_q_train_mean),
            "cross_col_indices": list(self.cross_col_indices),
            "coef": [float(v) for v in self.coef],
            "ridge": float(self.ridge),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> _ElasticCondLogitState:
        return cls(
            means=np.asarray(raw["means"], dtype=np.float32),
            stds=np.asarray(raw["stds"], dtype=np.float32),
            miss_col_indices=tuple(int(i) for i in raw.get("miss_col_indices", ())),
            ln_q_train_mean=float(raw["ln_q_train_mean"]),
            cross_col_indices=tuple(int(i) for i in raw.get("cross_col_indices", ())),
            coef=np.asarray(raw["coef"], dtype=np.float64),
            ridge=float(raw.get("ridge", 50.0)),
        )


def _fit_feature_schema(
    train: pd.DataFrame,
    base_features: Sequence[str],
) -> tuple[
    pd.DataFrame,
    tuple[str, ...],
    tuple[str, ...],
    dict[str, dict[str, float]],
    tuple[str, ...],
    dict[str, float],
    tuple[str, ...],
]:
    """Fit `0a` feature schema strictly on `train` (matching `dso._build_full_feature_pair`)."""
    tr_cols: dict[str, np.ndarray] = {}
    used_cols: list[str] = []
    kept_base: list[str] = []
    cat_vocabs: dict[str, dict[str, float]] = {}

    for c in base_features:
        if c == gbm.LN_Q or c not in train.columns:
            continue
        s = train[c]
        kept_base.append(c)
        if pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype):
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32)
        else:
            s_num = pd.to_numeric(s, errors="coerce")
            n_nonnull = max(1, int(s.notna().sum()))
            if int(s_num.notna().sum()) >= int(0.8 * n_nonnull) and int(s_num.notna().sum()) > 0:
                arr = s_num.to_numpy(dtype=np.float32)
            else:
                vocab = {v: float(i) for i, v in enumerate(sorted(set(s.dropna().astype(str))))}
                cat_vocabs[c] = vocab
                arr = (
                    pd.to_numeric(s.astype("object").map(vocab), errors="coerce").to_numpy(
                        dtype=np.float32
                    )
                    if vocab
                    else np.full(len(s), np.nan, dtype=np.float32)
                )
        tr_cols[c] = arr
        used_cols.append(c)

    intraday_used: list[str] = []
    for c in dso.INTRADAY_COLUMNS:
        if c in train.columns and c not in used_cols:
            tr_cols[c] = pd.to_numeric(train[c], errors="coerce").to_numpy(dtype=np.float32)
            used_cols.append(c)
            intraday_used.append(c)

    tr_reg = dso.build_regime_context_features(train)
    for c in dso.REGIME_COLUMNS:
        if c not in used_cols:
            tr_cols[c] = tr_reg[c].to_numpy(dtype=np.float32)
            used_cols.append(c)

    debut_means: dict[str, float] = {}
    debut_crossed_cols: list[str] = []
    if "is_debut" in train.columns and "career_starts" in train.columns:
        avail_cross = [c for c in bp.DEBUT_CROSSED if c in tr_cols]
        if avail_cross:
            for c in avail_cross:
                debut_means[c] = (
                    float(np.nanmean(tr_cols[c])) if np.isfinite(tr_cols[c]).any() else 0.0
                )
            deb_in = pd.DataFrame(
                {
                    "is_debut": tr_cols.get(
                        "is_debut",
                        pd.to_numeric(train["is_debut"], errors="coerce").to_numpy(np.float32),
                    ),
                    "career_starts": tr_cols.get(
                        "career_starts",
                        pd.to_numeric(train["career_starts"], errors="coerce").to_numpy(np.float32),
                    ),
                    **{c: np.nan_to_num(tr_cols[c], nan=debut_means[c]) for c in avail_cross},
                },
                index=train.index,
            )
            tr_deb = bp.debut_interactions(deb_in, crossed=avail_cross)
            for c in tr_deb.columns:
                if c not in used_cols:
                    tr_cols[c] = tr_deb[c].to_numpy(dtype=np.float32)
                    used_cols.append(c)
                    debut_crossed_cols.append(c)

    if not used_cols:
        raise ValueError("no usable feature columns found in DualStageLiveModel.fit")
    return (
        pd.DataFrame(tr_cols, index=train.index),
        tuple(used_cols),
        tuple(kept_base),
        cat_vocabs,
        tuple(intraday_used),
        debut_means,
        tuple(
            avail_cross
            if ("is_debut" in train.columns and "career_starts" in train.columns)
            else ()
        ),
    )


@dataclass(frozen=True, eq=False)
class DualStageLiveModel:
    decision: str
    used_cols: tuple[str, ...]
    base_features: tuple[str, ...]
    cat_vocabs: dict[str, dict[str, float]]
    intraday_cols: tuple[str, ...]
    debut_cross_sources: tuple[str, ...]
    debut_cross_means: dict[str, float]
    elastic: _ElasticCondLogitState
    gbm_depth4_et: gbm.GBMSoftmax
    gbm_pl_depth3: gbm.GBMSoftmax
    gbm_cofinish_depth4: gbm.GBMSoftmax
    stage1_weights: tuple[float, float, float]
    stage1_b_hat: float
    stage2_coef: tuple[float, float, float]
    stage3_coef: tuple[float, float, float]
    theta_psi: tuple[float, ...]

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        cols_out: dict[str, np.ndarray] = {}
        for c in self.base_features:
            if c in self.cat_vocabs:
                vocab = self.cat_vocabs[c]
                if c in df.columns and vocab:
                    cols_out[c] = pd.to_numeric(
                        df[c].astype("object").map(vocab), errors="coerce"
                    ).to_numpy(dtype=np.float32)
                else:
                    cols_out[c] = np.full(n, np.nan, dtype=np.float32)
            elif c in df.columns:
                cols_out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
            else:
                cols_out[c] = np.full(n, np.nan, dtype=np.float32)

        for c in self.intraday_cols:
            if c in df.columns:
                cols_out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(np.float32)
            else:
                cols_out[c] = np.zeros(n, dtype=np.float32)

        reg_df = dso.build_regime_context_features(df)
        for c in dso.REGIME_COLUMNS:
            if c not in cols_out and c in self.used_cols:
                cols_out[c] = reg_df[c].to_numpy(dtype=np.float32)

        if self.debut_cross_sources:
            is_deb = (
                cols_out["is_debut"]
                if "is_debut" in cols_out
                else (
                    pd.to_numeric(df["is_debut"], errors="coerce").to_numpy(np.float32)
                    if "is_debut" in df.columns
                    else np.full(n, np.nan, dtype=np.float32)
                )
            )
            c_st = (
                cols_out["career_starts"]
                if "career_starts" in cols_out
                else (
                    pd.to_numeric(df["career_starts"], errors="coerce").to_numpy(np.float32)
                    if "career_starts" in df.columns
                    else np.full(n, np.nan, dtype=np.float32)
                )
            )
            deb_in = pd.DataFrame(
                {
                    "is_debut": is_deb,
                    "career_starts": c_st,
                    **{
                        c: np.nan_to_num(
                            cols_out.get(c, np.full(n, np.nan, dtype=np.float32)),
                            nan=float(self.debut_cross_means.get(c, 0.0)),
                        )
                        for c in self.debut_cross_sources
                    },
                },
                index=df.index,
            )
            deb_df = bp.debut_interactions(deb_in, crossed=list(self.debut_cross_sources))
            for c in deb_df.columns:
                if c not in cols_out and c in self.used_cols:
                    cols_out[c] = deb_df[c].to_numpy(dtype=np.float32)

        aligned = {c: cols_out.get(c, np.full(n, np.nan, dtype=np.float32)) for c in self.used_cols}
        return pd.DataFrame(aligned, index=df.index)

    @staticmethod
    def _extract_ln_q(df: pd.DataFrame) -> np.ndarray:
        if "ln_q" in df.columns:
            lq = pd.to_numeric(df["ln_q"], errors="coerce").to_numpy(dtype=float)
            if np.any(np.isfinite(lq)):
                return lq
        if "q" in df.columns:
            q_col = pd.to_numeric(df["q"], errors="coerce").to_numpy(dtype=float)
            if np.any(np.isfinite(q_col) & (q_col > 0.0)):
                return np.where(
                    np.isfinite(q_col) & (q_col > 0.0),
                    np.log(np.clip(q_col, 1e-12, 1.0)),
                    np.nan,
                )
        q_mkt = np.asarray(wr.market_q(df), dtype=float)
        return np.where(
            np.isfinite(q_mkt) & (q_mkt > 0.0),
            np.log(np.clip(q_mkt, 1e-12, 1.0)),
            np.nan,
        )

    def score_runners(self, df: pd.DataFrame) -> pd.DataFrame:
        out_cols = [
            "race_id",
            "horse_id",
            "u_1",
            "u_2",
            "u_3",
            "f_blend3",
            "f_cofinish",
            "agree_score",
            "ln_q",
        ]
        if df.empty:
            return pd.DataFrame(columns=out_cols)

        rids = df["race_id"].astype(str).to_numpy()
        hids = (
            df["horse_id"].astype(str).to_numpy()
            if "horse_id" in df.columns
            else np.array([f"h{i + 1:02d}" for i in range(len(df))], dtype=object)
        )
        ln_q_raw = self._extract_ln_q(df)
        ok = np.isfinite(ln_q_raw)
        if "starter" in df.columns:
            ok = ok & df["starter"].fillna(True).to_numpy(dtype=bool)

        if not np.any(ok):
            ln_q = np.full(len(df), -np.log(max(len(df), 2)), dtype=float)
        elif not np.all(ok):
            sub_in = df.loc[ok].copy()
            sub_in["ln_q"] = ln_q_raw[ok]
            if "starter" in sub_in.columns:
                sub_in["starter"] = True
            sub_out = self.score_runners(sub_in)
            full = pd.DataFrame(
                {
                    "race_id": rids,
                    "horse_id": hids,
                    "u_1": np.full(len(df), np.nan, dtype=float),
                    "u_2": np.full(len(df), np.nan, dtype=float),
                    "u_3": np.full(len(df), np.nan, dtype=float),
                    "f_blend3": np.full(len(df), np.nan, dtype=float),
                    "f_cofinish": np.full(len(df), np.nan, dtype=float),
                    "agree_score": np.zeros(len(df), dtype=float),
                    "ln_q": ln_q_raw,
                },
                index=df.index,
            )
            for col_c in ("u_1", "u_2", "u_3", "f_blend3", "f_cofinish", "agree_score", "ln_q"):
                full.loc[ok, col_c] = sub_out[col_c].to_numpy(dtype=float)
            return full
        else:
            ln_q = ln_q_raw

        x_df = self.transform_features(df)
        pr_ec = self.elastic.predict(x_df, rids, ln_q)
        pr_et = self.gbm_depth4_et.predict(x_df, rids, ln_q)
        pr_pl = self.gbm_pl_depth3.predict(x_df, rids, ln_q)
        pr_cf = self.gbm_cofinish_depth4.predict(x_df, rids, ln_q)

        f_stack = np.column_stack([pr_ec["f"], pr_et.f, pr_pl.f])
        agree_raw = -np.nanstd(f_stack, axis=1)
        agree_score = np.where(np.isfinite(agree_raw), agree_raw, 0.0)

        w_vec = np.asarray(self.stage1_weights, dtype=float)
        m_s1 = float(self.stage1_b_hat) * ln_q + (f_stack @ w_vec)
        pr_s1 = dso._predict_from_margin(m_s1, rids, ln_q)
        f_b3 = pr_s1["f"]
        u1 = pr_s1["u"]
        c2 = self.stage2_coef
        c3 = self.stage3_coef
        u2 = c2[0] * ln_q + c2[1] * f_b3 + c2[2] * pr_cf.f
        u3 = c3[0] * ln_q + c3[1] * f_b3 + c3[2] * pr_cf.f
        return pd.DataFrame(
            {
                "race_id": rids,
                "horse_id": hids,
                "u_1": u1,
                "u_2": u2,
                "u_3": u3,
                "f_blend3": f_b3,
                "f_cofinish": pr_cf.f,
                "agree_score": agree_score,
                "ln_q": ln_q,
            },
            index=df.index,
        )

    def score_race(self, race_df: pd.DataFrame) -> dict[str, Any]:
        n = len(race_df)
        if n < 2:
            raise ValueError("DualStageLiveModel.score_race requires >= 2 active runners")
        scored = self.score_runners(race_df)
        u1 = scored["u_1"].to_numpy(dtype=float)
        u2 = scored["u_2"].to_numpy(dtype=float)
        u3 = scored["u_3"].to_numpy(dtype=float)
        ag = scored["agree_score"].to_numpy(dtype=float)

        hnos = (
            pd.to_numeric(race_df["horse_no"], errors="coerce").fillna(0).to_numpy(dtype=int)
            if "horse_no" in race_df.columns
            else np.arange(1, n + 1, dtype=int)
        )
        if np.any(hnos <= 0):
            hnos = np.arange(1, n + 1, dtype=int)
        hids = scored["horse_id"].astype(str).tolist()
        brk = (
            pd.to_numeric(race_df["bracket"], errors="coerce").fillna(-1).to_numpy(dtype=int)
            if "bracket" in race_df.columns
            else np.minimum(hnos, 8)
        )
        early = (
            pd.to_numeric(race_df["style_early_pct"], errors="coerce")
            .fillna(0.5)
            .to_numpy(dtype=float)
            if "style_early_pct" in race_df.columns
            else np.full(n, 0.5, dtype=float)
        )
        d_rel = (
            pd.to_numeric(race_df["draw_rel"], errors="coerce").fillna(0.5).to_numpy(dtype=float)
            if "draw_rel" in race_df.columns
            else np.clip((hnos.astype(float) - 1.0) / max(float(n - 1), 1.0), 0.0, 1.0)
        )
        d_bias = (
            pd.to_numeric(race_df["intraday_draw_bias"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "intraday_draw_bias" in race_df.columns
            else np.zeros(n, dtype=float)
        )
        trn = (
            race_df["trainer_code"].astype(str).to_numpy()
            if "trainer_code" in race_df.columns
            else np.array([f"t{i}" for i in range(n)], dtype=object)
        )

        th = np.asarray(self.theta_psi, dtype=float)
        if len(th) == len(dso.SYNERGY_FEATURES):
            z_ten = dso._pair_feature_tensor(early, d_rel, d_bias, brk, trn)
            psi = np.tensordot(z_ten, th, axes=([2], [0]))
            np.fill_diagonal(psi, 0.0)
        else:
            psi = np.zeros((n, n), dtype=float)

        p1, p_r2, p_r3, ii, ij, pp2, _pp3 = dso._race_dual_probs_arrays(u1, u2, u3, psi)
        pair_p2: dict[str, float] = {}
        brk_p2: dict[str, float] = {}
        for k_i in range(len(ii)):
            ha, hb = sorted((int(hnos[ii[k_i]]), int(hnos[ij[k_i]])))
            pv = float(pp2[k_i])
            pair_p2[f"{ha},{hb}"] = pv
            if n >= 9:
                ba, bb = int(brk[ii[k_i]]), int(brk[ij[k_i]])
                if 1 <= ba <= 8 and 1 <= bb <= 8:
                    lo_b, hi_b = (ba, bb) if ba <= bb else (bb, ba)
                    bk = f"{lo_b},{hi_b}"
                    brk_p2[bk] = brk_p2.get(bk, 0.0) + pv

        return {
            "u_1": u1,
            "u_2": u2,
            "u_3": u3,
            "psi": psi,
            "p_1": p1,
            "p_top2": p_r2,
            "p_top3": p_r3,
            "agree_score": ag,
            "pair_p_top2": pair_p2,
            "bracket_p_top2": brk_p2,
            "horse_nos": hnos,
            "horse_ids": tuple(hids),
            "brackets": brk,
        }

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        self.gbm_depth4_et.save(model_dir / "gbm_depth4_et.json")
        self.gbm_pl_depth3.save(model_dir / "gbm_pl_depth3.json")
        self.gbm_cofinish_depth4.save(model_dir / "gbm_cofinish_depth4.json")
        meta = {
            "decision": self.decision,
            "used_cols": list(self.used_cols),
            "base_features": list(self.base_features),
            "cat_vocabs": self.cat_vocabs,
            "intraday_cols": list(self.intraday_cols),
            "debut_cross_sources": list(self.debut_cross_sources),
            "debut_cross_means": {k: float(v) for k, v in self.debut_cross_means.items()},
            "elastic": self.elastic.to_dict(),
            "stage1_weights": [float(w) for w in self.stage1_weights],
            "stage1_b_hat": float(self.stage1_b_hat),
            "stage2_coef": [float(c) for c in self.stage2_coef],
            "stage3_coef": [float(c) for c in self.stage3_coef],
            "theta_psi": [float(t) for t in self.theta_psi],
        }
        (model_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, model_dir: Path) -> DualStageLiveModel:
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        w1 = meta["stage1_weights"]
        c2 = meta["stage2_coef"]
        c3 = meta["stage3_coef"]
        return cls(
            decision=str(meta["decision"]),
            used_cols=tuple(str(c) for c in meta["used_cols"]),
            base_features=tuple(str(c) for c in meta["base_features"]),
            cat_vocabs={
                str(k): {str(vk): float(vv) for vk, vv in vmap.items()}
                for k, vmap in meta.get("cat_vocabs", {}).items()
            },
            intraday_cols=tuple(str(c) for c in meta.get("intraday_cols", ())),
            debut_cross_sources=tuple(str(c) for c in meta.get("debut_cross_sources", ())),
            debut_cross_means={
                str(k): float(v) for k, v in meta.get("debut_cross_means", {}).items()
            },
            elastic=_ElasticCondLogitState.from_dict(meta["elastic"]),
            gbm_depth4_et=gbm.GBMSoftmax.load(model_dir / "gbm_depth4_et.json"),
            gbm_pl_depth3=gbm.GBMSoftmax.load(model_dir / "gbm_pl_depth3.json"),
            gbm_cofinish_depth4=gbm.GBMSoftmax.load(model_dir / "gbm_cofinish_depth4.json"),
            stage1_weights=(float(w1[0]), float(w1[1]), float(w1[2])),
            stage1_b_hat=float(meta["stage1_b_hat"]),
            stage2_coef=(float(c2[0]), float(c2[1]), float(c2[2])),
            stage3_coef=(float(c3[0]), float(c3[1]), float(c3[2])),
            theta_psi=tuple(float(t) for t in meta.get("theta_psi", ())),
        )

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        *,
        decision: str = "T-3",
        spec: Mapping[str, Any] | None = None,
        precomputed_oof: pd.DataFrame | None = None,
        precomputed_stages: Mapping[str, Any] | None = None,
    ) -> DualStageLiveModel:
        if train_df.empty:
            raise ValueError("DualStageLiveModel.fit requires non-empty training data")
        cfg = dict(spec) if spec is not None else {}
        if "features_by_decision" in cfg and decision in cfg["features_by_decision"]:
            base_feats = list(cfg["features_by_decision"][decision])
        else:
            exclude = {
                "quarter",
                "race_date",
                "meeting_id",
                "venue",
                "race_id",
                "horse_id",
                "horse_no",
                "q",
                "ln_q",
                "odds_d",
                "q_place",
                "k_places",
                "finish",
                "finish_pos",
                "won",
                "placed",
                "starter",
                "is_scratched",
                *dso.INTRADAY_COLUMNS,
                *dso.REGIME_COLUMNS,
            }
            base_feats = [c for c in train_df.columns if c not in exclude]

        if "is_scratched" in train_df.columns:
            kept, _ = drop_ineligible(train_df, "q")
            kept = kept.reset_index(drop=True)
        else:
            q_v = wr.market_q(train_df)
            kept = train_df[np.isfinite(q_v) & (q_v > 0.0)].copy().reset_index(drop=True)

        if not all(c in kept.columns for c in dso.INTRADAY_COLUMNS):
            bias_df = dso.compute_intraday_track_bias(kept, decision=decision)
            for col in dso.INTRADAY_COLUMNS:
                if col not in kept.columns:
                    kept[col] = bias_df[col].to_numpy(dtype=np.float32)

        (
            tr_x,
            used_cols,
            kept_base,
            cat_vocabs,
            intraday_used,
            debut_means,
            debut_sources,
        ) = _fit_feature_schema(kept, base_feats)

        ln_q_tr = np.log(np.clip(wr.market_q(kept), 1e-12, 1.0))
        rid_tr = kept["race_id"].astype(str).to_numpy()
        won_tr = kept["won"].to_numpy(dtype=bool)
        fin_tr = (
            pd.to_numeric(kept["finish"], errors="coerce").to_numpy(dtype=float)
            if "finish" in kept.columns
            else pd.to_numeric(kept["finish_pos"], errors="coerce").to_numpy(dtype=float)
        )
        kept_work = kept.copy()
        kept_work["finish"] = fin_tr
        kept_work["ln_q"] = ln_q_tr

        inner_k = int(cfg.get("inner_splits", 2))
        embargo = int(cfg.get("embargo_days", 7))
        r_grid = [float(r) for r in cfg.get("ridge_grid", dso.DEFAULT_RIDGE_GRID)]
        rounds_grid = sorted({int(r) for r in cfg.get("rounds_grid", dso.DEFAULT_ROUNDS_GRID)})
        late_set = set(cfg.get("late_features", ()))
        late_mult = float(cfg.get("late_multiplier", dso.DEFAULT_LATE_MULTIPLIER))
        gbm_configs = cfg.get("gbm_configs", dso.DEFAULT_GBM_CONFIGS)
        pl_weights = tuple(float(w) for w in cfg.get("pl_stage_weights", gbm.PL_STAGE_WEIGHTS))

        # 1) Elastic conditional logit
        tr_raw = tr_x.to_numpy(dtype=np.float32)
        tr_nan = np.isnan(tr_raw)
        cnt = np.maximum(1, (~tr_nan).sum(axis=0))
        means = np.where((~tr_nan).any(axis=0), np.nansum(tr_raw, axis=0) / cnt, 0.0).astype(
            np.float32
        )
        tr_filled = np.where(tr_nan, means[None, :], tr_raw)
        stds = np.std(tr_filled, axis=0, dtype=np.float64).astype(np.float32)
        stds = np.where((~np.isfinite(stds)) | (stds < 1e-6), 1.0, stds).astype(np.float32)
        miss_idx = tuple(int(j) for j in np.flatnonzero(tr_nan.sum(axis=0) >= 5))
        ln_q_mean = float(np.mean(ln_q_tr))
        cross_targets = [
            c
            for c in (
                "is_handicap",
                "is_filly_only",
                "is_graded_g1_g3",
                "rno_norm",
                "field_size_norm",
            )
            if c in used_cols
        ]
        cross_idx = tuple(used_cols.index(c) for c in cross_targets)
        dummy_ec = _ElasticCondLogitState(
            means=means,
            stds=stds,
            miss_col_indices=miss_idx,
            ln_q_train_mean=ln_q_mean,
            cross_col_indices=cross_idx,
            coef=np.zeros(1 + len(used_cols) + len(miss_idx) + len(cross_idx), dtype=np.float64),
            ridge=r_grid[0],
        )
        x_lin_tr = dummy_ec.design(tr_raw, ln_q_tr)
        is_late_col = np.array(
            [
                False,
                *[c in late_set for c in used_cols],
                *[used_cols[j] in late_set for j in miss_idx],
                *([False] * len(cross_idx)),
            ],
            dtype=bool,
        )
        splits = list(inner_folds(kept["race_date"], n_splits=inner_k, embargo_days=embargo))
        best_r = r_grid[0]
        best_loss = np.inf
        oof_ec_f = np.full(len(kept), np.nan, dtype=float)
        for r_val in r_grid:
            pen = np.where(is_late_col, r_val * late_mult, r_val)
            pen[0] = 0.0
            tot_l = 0.0
            tot_nr = 0
            cand_oof = np.full(len(kept), np.nan, dtype=float)
            for f_i, v_i in splits:
                c_in = dso._fit_lbfgs_condlogit(x_lin_tr[f_i], rid_tr[f_i], won_tr[f_i], pen)
                m_v = (x_lin_tr[v_i] @ c_in.astype(np.float32)).astype(np.float64)
                pr_v = dso._predict_from_margin(m_v, rid_tr[v_i], ln_q_tr[v_i])
                cand_oof[v_i] = pr_v["f"]
                ls, nr = gbm._winner_loss_sum(pr_v["p"], rid_tr[v_i], won_tr[v_i])
                tot_l += ls
                tot_nr += nr
            avg_l = tot_l / max(1, tot_nr)
            if avg_l < best_loss:
                best_loss = avg_l
                best_r = r_val
                oof_ec_f = cand_oof
        pen_full = np.where(is_late_col, best_r * late_mult, best_r)
        pen_full[0] = 0.0
        coef_full = dso._fit_lbfgs_condlogit(x_lin_tr, rid_tr, won_tr, pen_full)
        elastic_state = _ElasticCondLogitState(
            means=means,
            stds=stds,
            miss_col_indices=miss_idx,
            ln_q_train_mean=ln_q_mean,
            cross_col_indices=cross_idx,
            coef=coef_full,
            ridge=best_r,
        )

        # 2) gbm_depth4_et
        params_et = dso._adaptive_gbm_params(gbm_configs["depth4_et"], len(kept))
        tr_gbm = pd.concat(
            [
                pd.DataFrame(
                    {
                        "race_id": rid_tr,
                        "race_date": kept["race_date"].to_numpy(),
                        "won": won_tr,
                        "q": wr.market_q(kept),
                    },
                    index=kept.index,
                ),
                tr_x,
            ],
            axis=1,
        )
        rf_et = gbm.fit_rounds(
            tr_gbm,
            tr_gbm.iloc[: min(len(tr_gbm), 16)],
            features=list(used_cols),
            rounds_grid=rounds_grid,
            inner_splits=inner_k,
            embargo_days=embargo,
            params=params_et,
            native_nan=True,
        )
        model_et = rf_et.model

        # 3) gbm_pl_depth3
        params_pl = dso._adaptive_gbm_params(gbm_configs["pl_depth3"], len(kept))
        pl_totals = dict.fromkeys(rounds_grid, 0.0)
        n_val_r = 0
        for f_i, v_i in splits:
            m_in = gbm.fit_gbm_plackett_luce(
                tr_x.iloc[f_i],
                rid_tr[f_i],
                fin_tr[f_i],
                ln_q_tr[f_i],
                num_boost_round=rounds_grid[-1],
                params=params_pl,
                native_nan=True,
                stage_weights=pl_weights,
            )
            r_v, fv, lqv, xv = rid_tr[v_i], fin_tr[v_i], ln_q_tr[v_i], tr_x.iloc[v_i]
            n_rv = int(len(np.unique(r_v[fv == 1.0])))
            for rc in rounds_grid:
                sc = m_in._margin(xv, lqv, num_iteration=rc)
                pl_totals[rc] += gbm.pl_top3_loss(sc, fv, r_v, stage_weights=pl_weights)
            n_val_r += max(1, n_rv)
        best_pl_rounds = min(rounds_grid, key=lambda r: (pl_totals[r] / max(1, n_val_r), r))
        model_pl = gbm.fit_gbm_plackett_luce(
            tr_x,
            rid_tr,
            fin_tr,
            ln_q_tr,
            num_boost_round=best_pl_rounds,
            params=params_pl,
            native_nan=True,
            stage_weights=pl_weights,
        )

        # 4) gbm_cofinish_depth4
        meta_st, x_st = dso._stack_cofinish_frame(kept_work, tr_x)
        params_cf = dso._adaptive_gbm_params(gbm_configs["cofinish_depth4"], len(meta_st))
        tr_cf = pd.concat([meta_st, x_st], axis=1)
        rf_cf = gbm.fit_rounds(
            tr_cf,
            tr_gbm.iloc[: min(len(tr_gbm), 16)],
            features=list(used_cols),
            rounds_grid=rounds_grid,
            inner_splits=inner_k,
            embargo_days=embargo,
            params=params_cf,
            native_nan=True,
        )
        model_cf = rf_cf.model

        # 5) Stage-1 simplex combiner + Stage-2/3 + pairwise synergy theta_psi
        if precomputed_stages is not None:
            w1_raw = precomputed_stages.get("stage1_weights", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
            w1 = (float(w1_raw[0]), float(w1_raw[1]), float(w1_raw[2]))
            b1 = float(precomputed_stages.get("stage1_b_hat", 1.0))
            c2_raw = precomputed_stages["stage2_coef"]
            c3_raw = precomputed_stages["stage3_coef"]
            c2 = (float(c2_raw[0]), float(c2_raw[1]), float(c2_raw[2]))
            c3 = (float(c3_raw[0]), float(c3_raw[1]), float(c3_raw[2]))
            th_psi = tuple(float(t) for t in precomputed_stages["theta_psi"])
        elif precomputed_oof is not None and not precomputed_oof.empty:
            w_arr, b1 = dso.fit_simplex_blend_oof(
                precomputed_oof, "2099Q4", margin_cols=dso.STAGE1_JOBS
            )
            w1 = (float(w_arr[0]), float(w_arr[1]), float(w_arr[2]))
            f_st = np.column_stack([precomputed_oof[m].to_numpy(float) for m in dso.STAGE1_JOBS])
            lq_o = precomputed_oof["ln_q"].to_numpy(float)
            pr_b = dso._predict_from_margin(
                b1 * lq_o + (f_st @ w_arr),
                precomputed_oof["race_id"].astype(str).to_numpy(),
                lq_o,
            )
            oof_full = precomputed_oof.copy()
            oof_full["f_blend3"] = pr_b["f"]
            c2_a, c3_a = dso.fit_stage23_combiner_oof(oof_full, "2099Q4")
            c2 = (float(c2_a[0]), float(c2_a[1]), float(c2_a[2]))
            c3 = (float(c3_a[0]), float(c3_a[1]), float(c3_a[2]))
            u2_o = (
                c2[0] * lq_o
                + c2[1] * oof_full["f_blend3"].to_numpy(float)
                + c2[2] * oof_full["f_cofinish"].to_numpy(float)
            )
            th_a = dso.fit_synergy_theta_oof(oof_full, "2099Q4", u2_prior=u2_o)
            th_psi = tuple(float(t) for t in th_a)
        else:
            # Generate genuine chronological inner-fold OOF predictions on `kept`
            oof_et_f = np.full(len(kept), np.nan, dtype=float)
            oof_pl_f = np.full(len(kept), np.nan, dtype=float)
            oof_cf_f = np.full(len(kept), np.nan, dtype=float)
            for f_i, v_i in splits:
                m_et_i = gbm.fit_gbm_softmax(
                    tr_x.iloc[f_i],
                    rid_tr[f_i],
                    won_tr[f_i],
                    ln_q_tr[f_i],
                    num_boost_round=rf_et.rounds,
                    params=params_et,
                    native_nan=True,
                )
                oof_et_f[v_i] = m_et_i.predict(tr_x.iloc[v_i], rid_tr[v_i], ln_q_tr[v_i]).f
                m_pl_i = gbm.fit_gbm_plackett_luce(
                    tr_x.iloc[f_i],
                    rid_tr[f_i],
                    fin_tr[f_i],
                    ln_q_tr[f_i],
                    num_boost_round=best_pl_rounds,
                    params=params_pl,
                    native_nan=True,
                    stage_weights=pl_weights,
                )
                oof_pl_f[v_i] = m_pl_i.predict(tr_x.iloc[v_i], rid_tr[v_i], ln_q_tr[v_i]).f
                ms_i, xs_i = dso._stack_cofinish_frame(kept_work.iloc[f_i], tr_x.iloc[f_i])
                m_cf_i = gbm.fit_gbm_softmax(
                    xs_i,
                    ms_i["race_id"].to_numpy(),
                    ms_i["won"].to_numpy(),
                    np.log(ms_i["q"].to_numpy(float)),
                    num_boost_round=rf_cf.rounds,
                    params=params_cf,
                    native_nan=True,
                )
                oof_cf_f[v_i] = m_cf_i.predict(tr_x.iloc[v_i], rid_tr[v_i], ln_q_tr[v_i]).f

            ok_oof = (
                np.isfinite(oof_ec_f)
                & np.isfinite(oof_et_f)
                & np.isfinite(oof_pl_f)
                & np.isfinite(oof_cf_f)
            )
            sub_o = kept_work.loc[ok_oof].copy().reset_index(drop=True)
            sub_o["quarter"] = "2025Q1"
            sub_o[dso.ELASTIC_CONDLOGIT] = oof_ec_f[ok_oof]
            sub_o[dso.GBM_DEPTH4_ET] = oof_et_f[ok_oof]
            sub_o[dso.GBM_PL_DEPTH3] = oof_pl_f[ok_oof]
            sub_o["f_cofinish"] = oof_cf_f[ok_oof]

            w_arr, b1 = dso.fit_simplex_blend_oof(sub_o, "2099Q4", margin_cols=dso.STAGE1_JOBS)
            w1 = (float(w_arr[0]), float(w_arr[1]), float(w_arr[2]))
            f_st = np.column_stack([sub_o[m].to_numpy(float) for m in dso.STAGE1_JOBS])
            lq_s = sub_o["ln_q"].to_numpy(float)
            pr_b = dso._predict_from_margin(
                b1 * lq_s + (f_st @ w_arr),
                sub_o["race_id"].astype(str).to_numpy(),
                lq_s,
            )
            sub_o["f_blend3"] = pr_b["f"]
            c2_a, c3_a = dso.fit_stage23_combiner_oof(sub_o, "2099Q4")
            c2 = (float(c2_a[0]), float(c2_a[1]), float(c2_a[2]))
            c3 = (float(c3_a[0]), float(c3_a[1]), float(c3_a[2]))
            u2_s = (
                c2[0] * lq_s
                + c2[1] * sub_o["f_blend3"].to_numpy(float)
                + c2[2] * sub_o["f_cofinish"].to_numpy(float)
            )
            th_a = dso.fit_synergy_theta_oof(sub_o, "2099Q4", u2_prior=u2_s)
            th_psi = tuple(float(t) for t in th_a)

        return cls(
            decision=str(decision),
            used_cols=used_cols,
            base_features=kept_base,
            cat_vocabs=cat_vocabs,
            intraday_cols=intraday_used,
            debut_cross_sources=debut_sources,
            debut_cross_means=debut_means,
            elastic=elastic_state,
            gbm_depth4_et=model_et,
            gbm_pl_depth3=model_pl,
            gbm_cofinish_depth4=model_cf,
            stage1_weights=w1,
            stage1_b_hat=b1,
            stage2_coef=c2,
            stage3_coef=c3,
            theta_psi=th_psi,
        )


# ---------------------------------------------------------------------------------------------
# 2. Pair Final Odds (`0b`) Live Drift & Uncertainty Model
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _PoolPairDriftLive:
    pool: str
    ridge_params: tuple[float, np.ndarray, np.ndarray, np.ndarray]
    gbm_booster: lgb.Booster | None
    gbm_rounds: int
    w_ridge: float
    sigma_by_band: dict[str, float]
    kappa_by_band: dict[str, float]
    pair_blend_alpha: float


@dataclass(frozen=True, eq=False)
class PairFinalOddsLiveModel:
    decision: str
    pools: dict[str, _PoolPairDriftLive]

    def get_pair_blend_alpha(self, pool: str, fallback: float = 0.45) -> float:
        entry = self.pools.get(str(pool))
        return float(entry.pair_blend_alpha) if entry is not None else float(fallback)

    def predict_pool_frame(self, df: pd.DataFrame, *, pool: str) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "mu_drift",
                    "ln_q_hat_final",
                    "o_plug_pair",
                    "sigma_drift",
                    "kappa_pair_oof",
                ],
                index=df.index,
            )
        ln_qd = pd.to_numeric(df["ln_q_d"], errors="coerce").to_numpy(dtype=float)
        grp = (df["race_id"].astype(str) + "|" + str(pool)).to_numpy()
        p_rate = (
            pd.to_numeric(df["payout_rate_race"], errors="coerce")
            .fillna(0.775)
            .to_numpy(dtype=float)
            if "payout_rate_race" in df.columns
            else np.full(len(df), 0.775, dtype=float)
        )
        od_col = pd.to_numeric(df["odds_d"], errors="coerce").fillna(10.0).to_numpy(dtype=float)
        bands = pfo._odds_band_labels(od_col)

        entry = self.pools.get(str(pool))
        if entry is None:
            ln_hat = pfo._group_softmax_ln(ln_qd, grp)
            o_plug = pfo.plugged_pair_odds(np.exp(ln_hat), p_rate)
            return pd.DataFrame(
                {
                    "mu_drift": ln_hat - ln_qd,
                    "ln_q_hat_final": ln_hat,
                    "o_plug_pair": o_plug,
                    "sigma_drift": np.full(len(df), 0.18, dtype=float),
                    "kappa_pair_oof": np.ones(len(df), dtype=float),
                },
                index=df.index,
            )

        x_df = pfo.build_pair_drift_features(df, decision=self.decision)
        x_mat = x_df.to_numpy(dtype=float)
        mu_ridge = np.clip(pfo._predict_ridge_closed_form(x_mat, entry.ridge_params), -2.5, 2.5)
        ln_ridge = pfo._group_softmax_ln(ln_qd + mu_ridge, grp)

        if entry.gbm_booster is not None and entry.gbm_rounds > 0:
            mu_gbm = np.clip(
                entry.gbm_booster.predict(x_mat, num_iteration=entry.gbm_rounds), -2.5, 2.5
            )
            ln_gbm = pfo._group_softmax_ln(ln_qd + mu_gbm, grp)
            w_r = float(np.clip(entry.w_ridge, 0.0, 1.0))
            ln_hat = pfo._group_softmax_ln(w_r * ln_ridge + (1.0 - w_r) * ln_gbm, grp)
        else:
            ln_hat = ln_ridge

        o_plug = pfo.plugged_pair_odds(np.exp(ln_hat), p_rate)
        sig_arr = np.array(
            [float(entry.sigma_by_band.get(str(b), 0.18)) for b in bands], dtype=float
        )
        kap_arr = np.array(
            [float(entry.kappa_by_band.get(str(b), 1.0)) for b in bands], dtype=float
        )
        return pd.DataFrame(
            {
                "mu_drift": ln_hat - ln_qd,
                "ln_q_hat_final": ln_hat,
                "o_plug_pair": o_plug,
                "sigma_drift": sig_arr,
                "kappa_pair_oof": kap_arr,
            },
            index=df.index,
        )

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        pools_meta: dict[str, Any] = {}
        for p_name, entry in self.pools.items():
            mu_y, mu_x, sd_x, beta = entry.ridge_params
            gbm_file: str | None = None
            if entry.gbm_booster is not None:
                gbm_file = f"{p_name}_gbm.txt"
                (model_dir / gbm_file).write_text(
                    entry.gbm_booster.model_to_string(), encoding="utf-8"
                )
            pools_meta[p_name] = {
                "ridge": {
                    "mu_y": float(mu_y),
                    "mu_x": [float(v) for v in mu_x],
                    "sd_x": [float(v) for v in sd_x],
                    "beta": [float(v) for v in beta],
                },
                "gbm_file": gbm_file,
                "gbm_rounds": int(entry.gbm_rounds),
                "w_ridge": float(entry.w_ridge),
                "sigma_by_band": {str(k): float(v) for k, v in entry.sigma_by_band.items()},
                "kappa_by_band": {str(k): float(v) for k, v in entry.kappa_by_band.items()},
                "pair_blend_alpha": float(entry.pair_blend_alpha),
            }
        meta = {"decision": self.decision, "pools": pools_meta}
        (model_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, model_dir: Path) -> PairFinalOddsLiveModel:
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        pools_out: dict[str, _PoolPairDriftLive] = {}
        for p_name, p_raw in meta.get("pools", {}).items():
            r_raw = p_raw["ridge"]
            r_params = (
                float(r_raw["mu_y"]),
                np.asarray(r_raw["mu_x"], dtype=float),
                np.asarray(r_raw["sd_x"], dtype=float),
                np.asarray(r_raw["beta"], dtype=float),
            )
            g_file = p_raw.get("gbm_file")
            bst = (
                lgb.Booster(model_str=(model_dir / str(g_file)).read_text(encoding="utf-8"))
                if g_file and (model_dir / str(g_file)).is_file()
                else None
            )
            pools_out[str(p_name)] = _PoolPairDriftLive(
                pool=str(p_name),
                ridge_params=r_params,
                gbm_booster=bst,
                gbm_rounds=int(p_raw.get("gbm_rounds", 0)),
                w_ridge=float(p_raw.get("w_ridge", 0.5)),
                sigma_by_band={str(k): float(v) for k, v in p_raw.get("sigma_by_band", {}).items()},
                kappa_by_band={str(k): float(v) for k, v in p_raw.get("kappa_by_band", {}).items()},
                pair_blend_alpha=float(p_raw.get("pair_blend_alpha", 0.45)),
            )
        return cls(decision=str(meta["decision"]), pools=pools_out)

    @classmethod
    def fit(
        cls,
        train_pairs_df: pd.DataFrame,
        *,
        decision: str = "T-3",
        ridge_grid: Sequence[float] = pfo.DEFAULT_RIDGE_GRID,
        rounds_grid: Sequence[int] = pfo.DEFAULT_ROUNDS_GRID,
        inner_splits: int = 2,
        embargo_days: int = 7,
        prior_weight: float = pfo.DEFAULT_PRIOR_WEIGHT,
    ) -> PairFinalOddsLiveModel:
        pools_out: dict[str, _PoolPairDriftLive] = {}
        for pool in pfo.POOLS:
            sub = train_pairs_df[train_pairs_df["pool"].astype(str) == pool].copy()
            if sub.empty:
                continue
            y_all = pd.to_numeric(sub["ln_q_final"], errors="coerce").to_numpy(
                float
            ) - pd.to_numeric(sub["ln_q_d"], errors="coerce").to_numpy(float)
            ok = np.isfinite(y_all)
            if int(ok.sum()) < 20:
                continue
            tr_sub = sub.loc[ok].reset_index(drop=True)
            y_tr = np.clip(y_all[ok], -3.5, 3.5)
            x_tr = pfo.build_pair_drift_features(tr_sub, decision=decision).to_numpy(dtype=float)

            try:
                splits = list(
                    inner_folds(
                        tr_sub["race_date"],
                        n_splits=int(inner_splits),
                        embargo_days=int(embargo_days),
                    )
                )
            except ValueError:
                mid = max(1, int(0.7 * len(tr_sub)))
                splits = [(np.arange(0, mid), np.arange(mid, len(tr_sub)))]

            r_cands = [float(r) for r in ridge_grid]
            best_lam = r_cands[0]
            best_mse = np.inf
            oof_ridge = np.full(len(tr_sub), np.nan, dtype=float)
            ln_qd_tr = pd.to_numeric(tr_sub["ln_q_d"], errors="coerce").to_numpy(float)
            grp_tr = (tr_sub["race_id"].astype(str) + "|" + pool).to_numpy()
            for lam in r_cands:
                se_s = 0.0
                n_s = 0
                cand_oof = np.full(len(tr_sub), np.nan, dtype=float)
                for f_i, v_i in splits:
                    if len(f_i) < 5 or len(v_i) == 0:
                        continue
                    pars = pfo._fit_ridge_closed_form(x_tr[f_i], y_tr[f_i], lam)
                    pv = np.clip(pfo._predict_ridge_closed_form(x_tr[v_i], pars), -2.5, 2.5)
                    cand_oof[v_i] = pfo._group_softmax_ln(ln_qd_tr[v_i] + pv, grp_tr[v_i])
                    se_s += float(np.sum(np.square(y_tr[v_i] - pv)))
                    n_s += len(v_i)
                mse = se_s / max(1, n_s)
                if mse < best_mse:
                    best_mse = mse
                    best_lam = lam
                    oof_ridge = cand_oof
            ridge_full = pfo._fit_ridge_closed_form(x_tr, y_tr, best_lam)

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
                "num_threads": max(1, int(os.environ.get("HORSETRACK_GBM_THREADS", "1"))),
                "verbose": -1,
                "deterministic": True,
                "force_col_wise": True,
                "seed": pfo.TICKET,
            }
            f_names = [f"f{j}" for j in range(x_tr.shape[1])]
            totals = dict.fromkeys(r_grid, 0.0)
            n_val = 0
            for f_i, v_i in splits:
                if len(f_i) < 16 or len(v_i) == 0:
                    continue
                d_in = lgb.Dataset(
                    x_tr[f_i], label=y_tr[f_i], feature_name=f_names, free_raw_data=False
                )
                bst_i = lgb.train(lgb_params, d_in, num_boost_round=r_grid[-1])
                for rc in r_grid:
                    pv = bst_i.predict(x_tr[v_i], num_iteration=rc)
                    totals[rc] += float(np.sum(np.square(y_tr[v_i] - pv)))
                n_val += len(v_i)
            best_rounds = min(r_grid, key=lambda r: (totals[r] / max(1, n_val), r))
            oof_gbm = np.full(len(tr_sub), np.nan, dtype=float)
            for f_i, v_i in splits:
                if len(f_i) < 16 or len(v_i) == 0:
                    continue
                d_in = lgb.Dataset(
                    x_tr[f_i], label=y_tr[f_i], feature_name=f_names, free_raw_data=False
                )
                bst_i = lgb.train(lgb_params, d_in, num_boost_round=best_rounds)
                pv = np.clip(bst_i.predict(x_tr[v_i], num_iteration=best_rounds), -2.5, 2.5)
                oof_gbm[v_i] = pfo._group_softmax_ln(ln_qd_tr[v_i] + pv, grp_tr[v_i])

            d_full = lgb.Dataset(x_tr, label=y_tr, feature_name=f_names, free_raw_data=False)
            bst_full = lgb.train(lgb_params, d_full, num_boost_round=best_rounds)

            # Convex blend weight w_ridge on inner OOF rows
            ok_b = np.isfinite(oof_ridge) & np.isfinite(oof_gbm)
            ln_fin = pd.to_numeric(tr_sub["ln_q_final"], errors="coerce").to_numpy(float)
            best_w = 0.5
            if int(ok_b.sum()) >= 20:
                best_se = np.inf
                for w_cand in np.linspace(0.0, 1.0, 21):
                    bl = pfo._group_softmax_ln(
                        w_cand * oof_ridge[ok_b] + (1.0 - w_cand) * oof_gbm[ok_b], grp_tr[ok_b]
                    )
                    se = float(np.mean(np.square(ln_fin[ok_b] - bl)))
                    if se < best_se:
                        best_se = se
                        best_w = float(w_cand)

            # Fit EB sigma_drift and kappa_pair_oof per odds band strictly from OOF / full prior
            if ok_b.any():
                ln_hat_tr = np.where(
                    ok_b,
                    pfo._group_softmax_ln(
                        best_w * np.nan_to_num(oof_ridge) + (1.0 - best_w) * np.nan_to_num(oof_gbm),
                        grp_tr,
                    ),
                    pfo._group_softmax_ln(
                        ln_qd_tr
                        + np.clip(pfo._predict_ridge_closed_form(x_tr, ridge_full), -2.5, 2.5),
                        grp_tr,
                    ),
                )
            else:
                ln_hat_tr = pfo._group_softmax_ln(
                    ln_qd_tr + np.clip(pfo._predict_ridge_closed_form(x_tr, ridge_full), -2.5, 2.5),
                    grp_tr,
                )
            p_rate_tr = (
                pd.to_numeric(tr_sub["payout_rate_race"], errors="coerce")
                .fillna(0.775)
                .to_numpy(float)
                if "payout_rate_race" in tr_sub.columns
                else np.full(len(tr_sub), 0.775, dtype=float)
            )
            o_plug_tr = pfo.plugged_pair_odds(np.exp(ln_hat_tr), p_rate_tr)
            eb_in = tr_sub.copy()
            eb_in["quarter"] = "2025Q1"
            eb_in["ln_q_hat_final"] = ln_hat_tr
            eb_in["o_plug_pair"] = o_plug_tr
            probe = pd.DataFrame(
                {
                    "quarter": ["2099Q4"] * 4,
                    "pool": [pool] * 4,
                    "odds_d": [4.0, 10.0, 20.0, 45.0],
                    "ln_q_final": [np.nan] * 4,
                    "ln_q_hat_final": [-2.0] * 4,
                    "final_odds": [np.nan] * 4,
                    "o_plug_pair": [4.0, 10.0, 20.0, 45.0],
                    "hit": [False] * 4,
                }
            )
            eb_all = pfo.attach_oof_drift_uncertainty_and_kappa(
                pd.concat([eb_in, probe], ignore_index=True),
                quarters=("2099Q4",),
                prior_weight=prior_weight,
            )
            pr_rows = eb_all.tail(4)
            b_names = ("lt6x", "6_15x", "15_30x", "ge30x")
            sig_map = {
                b_names[i]: float(pr_rows["sigma_drift"].iloc[i]) for i in range(len(b_names))
            }
            kap_map = {
                b_names[i]: float(pr_rows["kappa_pair_oof"].iloc[i]) for i in range(len(b_names))
            }

            # Pair probability blend alpha (`(1 - alpha) * ln_q_pool + alpha * ln_p_order_0a`)
            best_alpha = 0.45
            if {"q_pool_d", "p_order_0a", "hit"}.issubset(tr_sub.columns):
                qp = np.clip(
                    pd.to_numeric(tr_sub["q_pool_d"], errors="coerce").fillna(1e-4).to_numpy(float),
                    1e-6,
                    0.99,
                )
                po_raw = pd.to_numeric(tr_sub["p_order_0a"], errors="coerce").to_numpy(float)
                po = np.clip(np.where(np.isfinite(po_raw), po_raw, qp), 1e-6, 0.99)
                hits = tr_sub["hit"].fillna(False).to_numpy(bool)
                if int(hits.sum()) >= 10:
                    rc_c, _ = pd.factorize(tr_sub["race_id"].astype(str), sort=False)
                    ln_qp, ln_po = np.log(qp), np.log(po)
                    best_ll = -np.inf
                    for a_c in (0.10, 0.25, 0.40, 0.55, 0.70, 0.85):
                        u_c = (1.0 - a_c) * ln_qp + a_c * ln_po
                        g_max = (
                            pd.DataFrame({"g": rc_c, "u": u_c})
                            .groupby("g", sort=False)["u"]
                            .transform("max")
                            .to_numpy(float)
                        )
                        ew = np.exp(np.clip(u_c - g_max, -40.0, 0.0))
                        pb = ew / np.maximum(np.bincount(rc_c, weights=ew)[rc_c], 1e-12)
                        ll = float(np.sum(np.log(np.maximum(pb[hits], 1e-12))))
                        if ll > best_ll:
                            best_ll = ll
                            best_alpha = float(a_c)

            pools_out[pool] = _PoolPairDriftLive(
                pool=pool,
                ridge_params=ridge_full,
                gbm_booster=bst_full,
                gbm_rounds=best_rounds,
                w_ridge=best_w,
                sigma_by_band=sig_map,
                kappa_by_band=kap_map,
                pair_blend_alpha=best_alpha,
            )
        return cls(decision=str(decision), pools=pools_out)


# ---------------------------------------------------------------------------------------------
# 3. Board-Anchored Place (`#1342/#1343`) Live Model
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PlaceLiveModel:
    booster: lgb.Booster
    rounds: int
    offset_a: float
    offset_b: float
    features: tuple[str, ...]
    place_blend_w: float
    n_fit: int = 0

    def predict_race(
        self,
        race_df: pd.DataFrame,
        *,
        q_place: np.ndarray,
        p_top_k_0a: np.ndarray,
        k_places: int,
    ) -> np.ndarray:
        n = len(race_df)
        if n == 0 or k_places <= 0:
            return np.zeros(n, dtype=float)
        q_clamped = np.clip(np.asarray(q_place, dtype=float), 1e-5, 1.0 - 1e-5)
        lq = pmod.logit(q_clamped)

        work = pd.DataFrame(
            {c: race_df[c] if c in race_df.columns else np.nan for c in self.features},
            index=race_df.index,
        )
        x_mat = pmod._gbm_matrix(work, self.features, lq)
        n_iter = min(int(self.rounds), self.booster.num_trees())
        raw = (
            self.booster.predict(x_mat, num_iteration=n_iter, raw_score=True)
            if n_iter > 0
            else np.zeros(n, dtype=float)
        )
        margins_gbm = float(self.offset_a) + float(self.offset_b) * lq + raw
        rids = np.full(n, "live_race", dtype=object)
        ks = np.full(n, int(k_places), dtype=int)
        p_gbm = pmod.normalize_by_race(margins_gbm, rids, ks)

        p_pl = np.clip(np.asarray(p_top_k_0a, dtype=float), 1e-5, 1.0 - 1e-5)
        w = float(np.clip(self.place_blend_w, 0.0, 1.0))
        blended_logit = w * pmod.logit(np.clip(p_gbm, 1e-5, 1.0 - 1e-5)) + (1.0 - w) * pmod.logit(
            p_pl
        )
        return pmod.normalize_by_race(blended_logit, rids, ks)

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "place_gbm.txt").write_text(self.booster.model_to_string(), encoding="utf-8")
        meta = {
            "rounds": int(self.rounds),
            "offset_a": float(self.offset_a),
            "offset_b": float(self.offset_b),
            "n_fit": int(self.n_fit),
            "place_blend_w": float(self.place_blend_w),
            "features": list(self.features),
        }
        (model_dir / "place_meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, model_dir: Path, *, default_blend_w: float = 0.671947) -> PlaceLiveModel:
        meta = json.loads((model_dir / "place_meta.json").read_text(encoding="utf-8"))
        bst = lgb.Booster(model_str=(model_dir / "place_gbm.txt").read_text(encoding="utf-8"))
        return cls(
            booster=bst,
            rounds=int(meta["rounds"]),
            offset_a=float(meta["offset_a"]),
            offset_b=float(meta["offset_b"]),
            features=tuple(str(c) for c in meta["features"]),
            place_blend_w=float(meta.get("place_blend_w", default_blend_w)),
            n_fit=int(meta.get("n_fit", 0)),
        )

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        *,
        features: Sequence[str],
        rounds_grid: Sequence[int] = (50, 100, 200, 400),
        gbm_params: Mapping[str, Any] | None = None,
        inner_splits: int = 3,
        embargo_days: int = 7,
        place_blend_w: float = 0.671947,
    ) -> PlaceLiveModel:
        feats = [str(c) for c in features if c in train_df.columns]
        if not feats:
            raise ValueError("PlaceLiveModel.fit: none of `features` present in train_df")
        sub = train_df[
            np.isfinite(pd.to_numeric(train_df["q_place"], errors="coerce"))
            & (pd.to_numeric(train_df["k_places"], errors="coerce").fillna(0) > 0)
        ].copy()
        sub = sub.reset_index(drop=True)
        rounds = sorted({max(1, int(r)) for r in rounds_grid})
        y_tr = pd.to_numeric(sub["placed"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        lq_tr = pmod.logit(np.clip(sub["q_place"].to_numpy(dtype=float), 1e-5, 1.0 - 1e-5))
        x_tr_all = pmod._gbm_matrix(sub, feats, lq_tr)
        base_p = dict(
            gbm_params
            or {
                "learning_rate": 0.05,
                "max_depth": 3,
                "num_leaves": 8,
                "min_data_in_leaf": min(200, max(10, len(sub) // 20)),
                "feature_fraction": 0.6,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l2": 20.0,
                "seed": 1342,
            }
        )
        params = {
            **base_p,
            **pmod.GBM_FIXED,
            "num_threads": max(1, int(os.environ.get("HORSETRACK_GBM_THREADS", "1"))),
        }

        splits = list(
            inner_folds(
                sub["race_date"].reset_index(drop=True),
                n_splits=int(inner_splits),
                embargo_days=int(embargo_days),
            )
        )
        losses = dict.fromkeys(rounds, 0.0)
        n_val = 0
        for inner_i, val_i in splits:
            a_in, b_in = pmod._fit_offset_slope(y_tr[inner_i], lq_tr[inner_i])
            off_in = a_in + b_in * lq_tr[inner_i]
            off_va = a_in + b_in * lq_tr[val_i]
            ds_in = lgb.Dataset(
                x_tr_all[inner_i], label=y_tr[inner_i], init_score=off_in, free_raw_data=False
            )
            bst_in = lgb.train(params, ds_in, num_boost_round=rounds[-1])
            df_va = sub.iloc[val_i]
            rids_va = df_va["race_id"].to_numpy()
            ks_va = df_va["k_places"].to_numpy(int)
            for r_cnt in rounds:
                raw_va = bst_in.predict(x_tr_all[val_i], num_iteration=r_cnt, raw_score=True)
                p_va = pmod.normalize_by_race(off_va + raw_va, rids_va, ks_va)
                losses[r_cnt] += pmod._binary_log_loss(y_tr[val_i], p_va) * len(val_i)
            n_val += len(val_i)

        best_rounds = min(rounds, key=lambda r: (losses[r] / max(n_val, 1), r))
        a_all, b_all = pmod._fit_offset_slope(y_tr, lq_tr)
        off_tr = a_all + b_all * lq_tr
        ds_all = lgb.Dataset(x_tr_all, label=y_tr, init_score=off_tr, free_raw_data=False)
        bst_all = lgb.train(params, ds_all, num_boost_round=best_rounds)
        return cls(
            booster=bst_all,
            rounds=int(best_rounds),
            offset_a=float(a_all),
            offset_b=float(b_all),
            features=tuple(feats),
            place_blend_w=float(place_blend_w),
            n_fit=len(sub),
        )


# ---------------------------------------------------------------------------------------------
# 4. Cross-Fitted DML (`#1359`) Lossless JSON Persistence
# ---------------------------------------------------------------------------------------------


def _half_model_to_dict(hm: ecd._ConceptHalfModel) -> dict[str, Any]:
    return {
        "cols": list(hm.cols),
        "means": [float(v) for v in hm.means],
        "stds": [float(v) for v in hm.stds],
        "miss_cols": [int(i) for i in hm.miss_cols],
        "w_dir": [float(v) for v in hm.w_dir],
        "nuis_mean": [float(v) for v in hm.nuis_mean],
        "nuis_std": [float(v) for v in hm.nuis_std],
        "gamma_w": [float(v) for v in hm.gamma_w],
    }


def _half_model_from_dict(raw: Mapping[str, Any]) -> ecd._ConceptHalfModel:
    return ecd._ConceptHalfModel(
        cols=tuple(str(c) for c in raw.get("cols", ())),
        means=np.asarray(raw.get("means", ()), dtype=float),
        stds=np.asarray(raw.get("stds", ()), dtype=float),
        miss_cols=tuple(int(i) for i in raw.get("miss_cols", ())),
        w_dir=np.asarray(raw.get("w_dir", ()), dtype=float),
        nuis_mean=np.asarray(raw.get("nuis_mean", ()), dtype=float),
        nuis_std=np.asarray(raw.get("nuis_std", ()), dtype=float),
        gamma_w=np.asarray(raw.get("gamma_w", ()), dtype=float),
    )


def save_dml_model_json(model: ecd.CrossFittedDMLModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "quarter": str(model.quarter),
        "alpha_scale": float(model.alpha_scale),
        "concept_weights": {str(k): float(v) for k, v in model.concept_weights.items()},
        "attribution": model.attribution.to_dict(orient="records")
        if isinstance(model.attribution, pd.DataFrame) and not model.attribution.empty
        else [],
        "half_models": {
            str(concept): [_half_model_to_dict(hm1), _half_model_to_dict(hm2)]
            for concept, (hm1, hm2) in model.half_models.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_dml_model_json(path: Path) -> ecd.CrossFittedDMLModel:
    raw = json.loads(path.read_text(encoding="utf-8"))
    hms: dict[str, tuple[ecd._ConceptHalfModel, ecd._ConceptHalfModel]] = {}
    for concept, pair_raw in raw.get("half_models", {}).items():
        if isinstance(pair_raw, list) and len(pair_raw) == 2:
            hms[str(concept)] = (
                _half_model_from_dict(pair_raw[0]),
                _half_model_from_dict(pair_raw[1]),
            )
    return ecd.CrossFittedDMLModel(
        quarter=str(raw.get("quarter", "live")),
        attribution=pd.DataFrame(raw.get("attribution", [])),
        concept_weights={str(k): float(v) for k, v in raw.get("concept_weights", {}).items()},
        half_models=hms,
        alpha_scale=float(raw.get("alpha_scale", 1.0)),
    )


# ---------------------------------------------------------------------------------------------
# 5. Full-Parity Bundle Builder (`P1` & `P2`) & Reference Parity Evaluator
# ---------------------------------------------------------------------------------------------


def _default_meta_weights(pool: str) -> dict[str, Any]:
    n_band = len(rmc.ODDS_BANDS) * (1 + 1 + len(rmc.HINGE_KNOTS))
    n_cat = (
        len(rmc.SUB_REGIMES)
        + len(rmc.FINE_CLASSES)
        + len(rmc.WEIGHT_TYPES)
        + len(rmc.FILLY_LEVELS)
        + len(rmc.RNO_BANDS)
        + len(rmc.VENUE_TIERS)
        + len(rmc.FIELD_BANDS)
    )
    p_dim = n_band + n_cat + len(CONT_COLS)
    theta = np.zeros(p_dim, dtype=float)
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    base_mu = 0.80 if pool in ("WIN", "PLACE") else 0.775
    for b_i in range(len(rmc.ODDS_BANDS)):
        theta[b_i * stride] = base_mu
        theta[b_i * stride + 1] = 0.75
    h_inv = np.eye(p_dim, dtype=float) * 0.0005
    return {
        "architecture": rmc.ARCH_CONT_2D_FULL_0AB,
        "n_train": 0,
        "fitted": True,
        "mu_pool": base_mu,
        "sigma_resid_sq": 0.25,
        "hinge_knots": list(rmc.HINGE_KNOTS),
        "softplus_tau": float(rmc.SOFTPLUS_TAU),
        "odds_bands": list(rmc.ODDS_BANDS),
        "cont_cols": list(CONT_COLS),
        "cont_means": [0.0] * len(CONT_COLS),
        "cont_stds": [1.0] * len(CONT_COLS),
        "cont_active": [True] * len(CONT_COLS),
        "theta": [round(float(v), 6) for v in theta],
        "h_inv": [[round(float(x), 8) for x in row] for row in h_inv],
        "h_inv_diag": [round(float(v), 8) for v in np.diag(h_inv)],
    }


def fit_live_parity_bundle_from_frames(
    *,
    bundle_dir: Path,
    runner_train_by_decision: Mapping[str, pd.DataFrame],
    pair_train_by_decision: Mapping[str, pd.DataFrame],
    meta_candidates_by_decision: Mapping[str, pd.DataFrame],
    concept_columns: Mapping[str, Sequence[str]],
    dual_stage_spec: Mapping[str, Any] | None = None,
    precomputed_oof_by_decision: Mapping[str, pd.DataFrame] | None = None,
    precomputed_stages_by_decision: Mapping[str, Mapping[str, Any]] | None = None,
    inherit_from_dir: Path | None = None,
    unified_t3: bool = True,
    require_full_parity: bool = True,
    max_stake_yen: int = 10_000,
    max_win_dutch: int = 1,
    max_waku_dutch: int = 2,
    risk_scale_yen: float = 200_000.0,
    kappa_lcb: float = 0.5,
    kappa_by_pool: Mapping[str, float] | None = None,
    place_fine_bands: bool = False,
    variant_name: str = "t3:4p:w1b2:keb:tau200k",
    train_cutoff: str = "2026-11-30",
    git_sha: str = "live-parity-1372",
) -> Path:
    """Fit and write a complete Plan B parity-locked live deployment bundle outside the repo."""
    safe_dir = paths.outside_repo(Path(bundle_dir), what="bundle_dir")
    safe_dir.mkdir(parents=True, exist_ok=True)
    decisions = ("T-3",) if unified_t3 else ("T-3", "BET")

    clock_map = (
        {"T-3": list(ds2.LOCKED_POOLS)}
        if unified_t3
        else {"T-3": list(ds2.T3_PASS_POOLS), "BET": list(ds2.BET_PASS_POOLS)}
    )
    resolved_kappa_pool = (
        {str(p): float(v) for p, v in kappa_by_pool.items()}
        if kappa_by_pool is not None
        else {p: float(kappa_lcb) for p in ds2.LOCKED_POOLS}
    )

    live_spec: dict[str, Any] = {
        "family_id": "japan-dynamic-staking-v3",
        "staking_version": "v3",
        "require_full_parity": bool(require_full_parity),
        "strict_cutoff_avail": True,
        "place_fine_bands": bool(place_fine_bands),
        "pools": list(ds2.LOCKED_POOLS),
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "two_pass_clock": clock_map,
        "gating": "unified_R_lcb_gt_1_and_conf_dml_gt_0",
        "exclusions": [
            "jump_races",
            "floor_bound_pools",
            "non_positive_conf_dml",
            "non_positive_lcb_edge",
        ],
        "min_stake_yen": 100,
        "stake_step_yen": 100,
        "max_stake_caps_yen": [10_000, 20_000],
        "max_stake_yen": int(max_stake_yen),
        "live_day_cap_yen": None,
        "max_tickets_per_race": 6,
        "max_win_dutch": int(max_win_dutch),
        "max_waku_dutch_options": [1, 2],
        "moderate_risk_scale_yen": 120_000.0,
        "aggressive_risk_scale_yen": float(risk_scale_yen),
        "risk_scale_yen": float(risk_scale_yen),
        "kappa_by_pool": resolved_kappa_pool,
        "recommended": {
            "variant": str(variant_name),
            "policy": "concave_kelly_aggressive",
            "max_stake_yen": int(max_stake_yen),
            "max_win_dutch": int(max_win_dutch),
            "max_waku_dutch": int(max_waku_dutch),
            "risk_scale_yen": float(risk_scale_yen),
            "kappa_lcb": float(kappa_lcb),
            "kappa_by_pool": resolved_kappa_pool,
        },
        "train_cutoff_dev_only": str(train_cutoff),
    }
    (safe_dir / "live-spec.json").write_text(
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if meta_candidates_by_decision:
        # Compute p25 depth table across all 4 pools on available meta candidates
        depth_tbl: dict[str, dict[str, float]] = {p: {} for p in ds2.LOCKED_POOLS}
        for _dec, c_df in meta_candidates_by_decision.items():
            if c_df is None or c_df.empty:
                continue
            for p_name in ds2.LOCKED_POOLS:
                p_sub = c_df[c_df["pool"].astype(str) == p_name]
                if p_sub.empty:
                    continue
                ded = p_sub.drop_duplicates("race_id")
                v_col = "pool_yen" if "pool_yen" in ded.columns else "v_hat_pool"
                if v_col not in ded.columns:
                    continue
                ct_s = (
                    ded["class_tier"].astype(str)
                    if "class_tier" in ded.columns
                    else pd.Series("default", index=ded.index)
                )
                for tier, grp in ded.groupby(ct_s, sort=True):
                    vals = pd.to_numeric(grp[v_col], errors="coerce").to_numpy(float)
                    vals = vals[np.isfinite(vals) & (vals > 0.0)]
                    if len(vals) > 0:
                        depth_tbl[p_name][str(tier)] = round(float(np.quantile(vals, 0.25)), 1)
        for p_name, fb in (
            ("WIN", 180_000_000.0),
            ("PLACE", 150_000_000.0),
            ("BRACKET_QUINELLA", 35_000_000.0),
            ("QUINELLA", 95_000_000.0),
        ):
            depth_tbl[p_name].setdefault("default", fb)
    else:
        depth_tbl = {
            "WIN": {"default": 180_000_000.0},
            "PLACE": {"default": 150_000_000.0},
            "BRACKET_QUINELLA": {"default": 35_000_000.0},
            "QUINELLA": {"default": 95_000_000.0},
        }
    (safe_dir / "pool_depths_vhat.json").write_text(
        json.dumps(depth_tbl, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    for dec in ("T-3", "BET"):
        dec_dir = safe_dir / dec
        dec_dir.mkdir(parents=True, exist_ok=True)
        src_dec = dec if dec in decisions else "T-3"
        r_train = runner_train_by_decision.get(src_dec)

        if inherit_from_dir is not None and (Path(inherit_from_dir) / dec).is_dir():
            for item in sorted((Path(inherit_from_dir) / dec).iterdir()):
                if item.is_file() and not (dec_dir / item.name).exists():
                    shutil.copy2(item, dec_dir / item.name)

        if dec in decisions and r_train is not None and not r_train.empty:
            ds_live = DualStageLiveModel.fit(
                r_train,
                decision=dec,
                spec=dual_stage_spec,
                precomputed_oof=(precomputed_oof_by_decision or {}).get(dec),
                precomputed_stages=(precomputed_stages_by_decision or {}).get(dec),
            )
            ds_live.save(dec_dir / "dual_stage_live")
            ord_manifest = {
                "decision": dec,
                "family_id": dso.FAMILY_ID,
                "source": "dual_stage_live",
                "n_races": int(r_train["race_id"].nunique()),
                "median_gammas": [
                    round(float(ds_live.stage2_coef[0]), 6),
                    round(float(ds_live.stage3_coef[0]), 6),
                ],
                "stages": {
                    "stage1_weights": list(ds_live.stage1_weights),
                    "stage1_b_hat": float(ds_live.stage1_b_hat),
                    "stage2_coef": list(ds_live.stage2_coef),
                    "stage3_coef": list(ds_live.stage3_coef),
                    "theta_psi": list(ds_live.theta_psi),
                },
            }
            (dec_dir / "dual_stage_ordering_manifest.json").write_text(
                json.dumps(ord_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

            # DML model
            dml_in = r_train.copy()
            if "quarter" not in dml_in.columns:
                rd_ts = pd.to_datetime(dml_in["race_date"])
                dml_in["quarter"] = [
                    f"{y}Q{q}" for y, q in zip(rd_ts.dt.year, rd_ts.dt.quarter, strict=True)
                ]
            if "ln_q" not in dml_in.columns:
                dml_in["ln_q"] = np.log(np.clip(wr.market_q(dml_in), 1e-12, 1.0))
            if "meeting_id" not in dml_in.columns:
                ven_s = (
                    dml_in["venue"].astype(str)
                    if "venue" in dml_in.columns
                    else pd.Series("NAK", index=dml_in.index)
                )
                dml_in["meeting_id"] = (
                    dml_in["race_date"].astype(str).str.slice(0, 10) + ":" + ven_s
                )
            if "finish_pos" not in dml_in.columns and "finish" in dml_in.columns:
                dml_in["finish_pos"] = dml_in["finish"]
            dml_fit = ecd.fit_cross_fitted_dml_oof(
                dml_in,
                quarter="2099Q4",
                concept_columns=concept_columns,
                embargo_days=0,
            )
            save_dml_model_json(dml_fit, dec_dir / "dml_model.json")

            # Place model (fit if not already inherited and columns present)
            if not (dec_dir / "place_gbm.txt").is_file() and {
                "q_place",
                "placed",
                "k_places",
            }.issubset(r_train.columns):
                pl_feats = [
                    c
                    for c in ds_live.base_features
                    if c in r_train.columns and c not in ds_live.cat_vocabs
                ]
                if pl_feats:
                    pl_grid = (50, 100, 200, 400) if len(r_train) >= 5_000 else (15, 30)
                    pl_fit = PlaceLiveModel.fit(
                        r_train,
                        features=pl_feats,
                        rounds_grid=pl_grid,
                        inner_splits=3 if len(r_train) >= 5_000 else 2,
                        embargo_days=7 if len(r_train) >= 5_000 else 3,
                    )
                    pl_fit.save(dec_dir)
        else:
            # Copy T-3 dual_stage_ordering_manifest stub for BET when unified_t3=True
            t3_man = safe_dir / "T-3" / "dual_stage_ordering_manifest.json"
            if t3_man.is_file() and not (dec_dir / "dual_stage_ordering_manifest.json").is_file():
                shutil.copy2(t3_man, dec_dir / "dual_stage_ordering_manifest.json")
            elif not (dec_dir / "dual_stage_ordering_manifest.json").is_file():
                (dec_dir / "dual_stage_ordering_manifest.json").write_text(
                    json.dumps(
                        {"decision": dec, "source": "dual_stage_live", "median_gammas": [1.0, 0.9]},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

        p_train = pair_train_by_decision.get(src_dec)
        if dec in decisions and p_train is not None and not p_train.empty:
            pfo_fit = PairFinalOddsLiveModel.fit(p_train, decision=dec)
            pfo_fit.save(dec_dir / "pair_final_odds_live")

        m_cands = meta_candidates_by_decision.get(src_dec)
        if m_cands is not None and not m_cands.empty:
            weights_dec = ds2r._fit_full_dev_meta_weights(m_cands)
            for p_name in ds2.LOCKED_POOLS:
                if not weights_dec.get(p_name, {}).get("fitted", False):
                    weights_dec[p_name] = _default_meta_weights(p_name)
        else:
            weights_dec = {p_name: _default_meta_weights(p_name) for p_name in ds2.LOCKED_POOLS}
        (dec_dir / "regime_meta_calibrator.json").write_text(
            json.dumps(weights_dec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": str(git_sha),
        "staking_version": "v3",
        "family_id": "japan-dynamic-staking-v3",
        "train_cutoff_dev_only": str(train_cutoff),
        "holdout_days_opened": 0,
        "require_full_parity": bool(require_full_parity),
        "unified_t3": bool(unified_t3),
        "live_spec": live_spec,
    }
    (safe_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return safe_dir


def evaluate_race_parity_reference(
    race_id: str,
    *,
    post_utc: datetime,
    odds_rows: Sequence[Mapping[str, Any]],
    bundle: Any,
    pass_horizon: str = "T-3",
    as_of_utc: datetime,
    runner_features: pd.DataFrame,
    race_meta: Mapping[str, Any] | None = None,
    completed_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Reference batch-style parity evaluation over one race using the shared live bundle models."""
    from horsetrack.countries.japan.bets import playbook_live as pl_mod

    slips, cands = pl_mod.score_live_race(
        race_id,
        post_utc=post_utc,
        odds_rows=odds_rows,
        bundle=bundle,
        pass_horizon=pass_horizon,
        as_of_utc=as_of_utc,
        runner_features=runner_features,
        race_meta=race_meta,
        completed_results=completed_results,
        return_candidates=True,
    )
    # Re-verify batch DML confidence & 2D meta-calibration independently on `cands`
    dec_dir = bundle.bundle_dir / pass_horizon
    dml_mod = load_dml_model_json(dec_dir / "dml_model.json")
    ds_mod = DualStageLiveModel.load(dec_dir / "dual_stage_live")

    rf = runner_features.copy().sort_values("horse_no").reset_index(drop=True)
    # Recompute ln_q and causal intraday bias strictly from inputs (never stale pre-baked columns)
    win_c = cands[cands["pool"] == "WIN"]
    q_map = dict(
        zip(win_c["ticket_key"].astype(str), win_c["q_pool_d"].to_numpy(float), strict=True)
    )
    rf["q"] = [
        float(max(q_map.get(str(h), 1.0 / len(rf)), 1e-12)) for h in rf["horse_id"].astype(str)
    ]
    rf["ln_q"] = np.log(rf["q"].to_numpy(float))
    rf["win_ln_share_t3"] = rf["ln_q"]
    r_day_s, r_ven_s, _r_no_i = pl_mod._parse_race_id_parts(race_id)
    r_surf = pl_mod._norm_surface(
        (race_meta or {}).get(
            "surface", rf["surface"].iloc[0] if "surface" in rf.columns else "turf"
        )
    )
    if r_surf == "other":
        r_surf = "turf"
    cutoff_dt = min(
        pl_mod._utc_dt(as_of_utc),
        pl_mod._utc_dt(post_utc) - pd.Timedelta(seconds=pl_mod.PASS_HORIZONS[pass_horizon][1]),
    )
    ref_bias = pl_mod.compute_intraday_track_bias(
        completed_results,
        race_date=r_day_s,
        venue=r_ven_s,
        surface=r_surf,
        as_of_utc=cutoff_dt,
    )
    hnos_rf = pd.to_numeric(rf["horse_no"], errors="coerce").fillna(1).to_numpy(float)
    d_rel_rf = np.clip((hnos_rf - 1.0) / max(float(len(rf) - 1), 1.0), 0.0, 1.0)
    z_in_rf = (0.5 - d_rel_rf) - float(np.mean(0.5 - d_rel_rf))
    early_rf = (
        pd.to_numeric(rf["style_early_pct"], errors="coerce").fillna(0.5).to_numpy(float)
        if "style_early_pct" in rf.columns
        else np.full(len(rf), 0.5, dtype=float)
    )
    z_fr_rf = early_rf - float(np.mean(early_rf))
    rf["intraday_prior_races"] = float(ref_bias.prior_races)
    rf["intraday_draw_bias"] = float(ref_bias.draw_bias)
    rf["intraday_front_bias"] = float(ref_bias.front_bias)
    rf["intraday_draw_ae"] = float(ref_bias.draw_bias) * z_in_rf
    rf["intraday_front_ae"] = float(ref_bias.front_bias) * z_fr_rf
    ds_sc = ds_mod.score_runners(rf)
    rf["u"] = ds_sc["u_1"].to_numpy(float)
    rf["conf_dml"] = dml_mod.score_runners(rf)

    ref_cands = ecd.attach_ticket_dml_confidence(
        cands.drop(columns=["conf_dml"]),
        rf[["race_id", "horse_id", "u", "conf_dml"]],
    )
    meta_dec = bundle.meta_calibrators.get(pass_horizon, {})
    for p_name in ref_cands["pool"].unique():
        m = ref_cands["pool"].to_numpy() == p_name
        ev_p, se_p = pl_mod._evaluate_frozen_meta_calibrator(
            ref_cands.loc[m].reset_index(drop=True),
            pool=str(p_name),
            meta_entry=meta_dec.get(str(p_name)),
        )
        ref_cands.loc[m, "ev_meta_post"] = ev_p
        ref_cands.loc[m, "se_meta_est"] = se_p
    return ref_cands, slips


def load_day_runner_features_from_store(
    race_date: Any,
    *,
    decision: str = "T-3",
) -> pd.DataFrame | None:
    """Load pre-built 13-concept Japan feature-store rows for a non-holdout race day `race_date`."""
    import pyarrow.dataset as ds_pa
    import pyarrow.parquet as pq_pa

    from horsetrack.core.eval.holdout import is_holdout_day
    from horsetrack.countries.japan.features import registry as feat_reg
    from horsetrack.countries.japan.features.store import development_days, store_dir
    from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
    from horsetrack.countries.japan.studies import win_return_run as wrr

    d_obj = pd.Timestamp(str(race_date)).date()
    if is_holdout_day("japan", d_obj):
        return None
    try:
        base = store_dir()
    except (paths.DataDirNotSet, paths.DataDirInsideRepo):
        return None
    mkt_p = base / "market" / decision / f"{d_obj.year}.parquet"
    if not mkt_p.is_file():
        return None

    reg = feat_reg.default_registry()
    keep = development_days(d_obj, d_obj)
    mkt_cols = [
        f.name
        for f in reg.concept("market").features
        if f.name in set(pq_pa.read_schema(mkt_p).names)
    ]
    frame = wrr._read(mkt_p, [*KEYS, "race_date", *mkt_cols], keep)
    if frame.empty:
        return None

    for c_name in reg.concepts():
        if c_name == "market":
            continue
        cp = base / c_name / decision / f"{d_obj.year}.parquet"
        if not cp.is_file():
            continue
        c_avail = set(pq_pa.read_schema(cp).names)
        c_cols = [f.name for f in reg.concept(c_name).features if f.name in c_avail]
        if not c_cols:
            continue
        other = wrr._read(cp, [*KEYS, *c_cols], keep)
        if not other.empty:
            frame = frame.merge(other, on=list(KEYS), how="left", validate="one_to_one")

    runs_p = frame_dir() / "long" / "runs" / f"{d_obj.year}.parquet"
    if runs_p.is_file():
        r_avail = set(pq_pa.read_schema(runs_p).names)
        want_r = [
            c
            for c in (
                *KEYS,
                "venue",
                "surface",
                "race_no",
                "race_class",
                "weight_type",
                "field_size",
                "horse_no",
                "bracket",
                "draw",
                "trainer_code",
            )
            if c in r_avail
        ]
        rids_d = frame["race_id"].astype(str).unique().tolist()
        runs = wrr._read(runs_p, want_r, ds_pa.field("race_id").isin(rids_d))
        if not runs.empty:
            frame = frame.merge(runs, on=list(KEYS), how="left", validate="one_to_one")
    return frame


_LIVE_OFF_GOINGS: frozenset[str] = frozenset(
    {
        "GOOD TO YIELDING",
        "YIELDING",
        "SOFT",
        "HEAVY",
        "稍重",
        "重",
        "不良",
        "off",
    }
)
_KAB_GOING_CODE_MAP: dict[int, str] = {
    1: "GOOD",
    2: "GOOD TO YIELDING",
    3: "SOFT",
    4: "HEAVY",
}


def _going_is_off(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    su = s.upper()
    if su in ("GOOD", "FIRM", "STANDARD", "FAST", "良", "GOOD_TRACK"):
        return 0.0
    if su in _LIVE_OFF_GOINGS or s in _LIVE_OFF_GOINGS:
        return 1.0
    from horsetrack.countries.japan.features import pedigree as ped_feat

    grp = ped_feat.GOING_GROUPS.get(su) or ped_feat.GOING_GROUPS.get(s)
    if grp == "off":
        return 1.0
    if grp == "good":
        return 0.0
    return None


def resolve_live_track_going_and_weather(
    race_date: date,
    *,
    as_of_utc: datetime | None = None,
) -> tuple[dict[tuple[str, str], str], dict[str, dict[str, float]]]:
    """Read strictly causal `(venue, surface) -> going` from `processed/jra/track_condition.parquet`
    (`going-live` / `fetch-going`) and venue weather telemetry from `processed/jra/weather_live/`
    (`weather live` 10-min bosai feed)."""
    going_map: dict[tuple[str, str], str] = {}
    weather_by_venue: dict[str, dict[str, float]] = {}
    cutoff_ts = pd.Timestamp(as_of_utc).tz_convert("UTC") if as_of_utc is not None else None

    try:
        tc_path = paths.processed_dir("jra") / "track_condition.parquet"
        if tc_path.is_file():
            tc_df = pd.read_parquet(tc_path)
            if not tc_df.empty and "race_date" in tc_df.columns:
                rd_s = pd.to_datetime(tc_df["race_date"]).dt.strftime("%Y-%m-%d")
                sub = tc_df.loc[rd_s == race_date.isoformat()].copy()
                if not sub.empty and cutoff_ts is not None and "available_utc" in sub.columns:
                    av = pd.to_datetime(sub["available_utc"], utc=True, errors="coerce")
                    sub = sub.loc[av.notna() & (av <= cutoff_ts)].copy()
                if not sub.empty:
                    if "available_utc" in sub.columns:
                        sub = sub.sort_values("available_utc", kind="mergesort")
                    for row in sub.itertuples(index=False):
                        g_val = getattr(row, "going", None)
                        ven = str(getattr(row, "venue", "") or "").strip().upper()
                        surf = str(getattr(row, "surface", "") or "").strip().lower()
                        if ven and surf and g_val is not None and str(g_val).strip():
                            going_map[(ven, surf)] = str(g_val).strip()
    except Exception:
        pass

    try:
        from horsetrack.countries.japan.jma import live as jma_live
        from horsetrack.countries.japan.jma import stations as jma_stations

        w_store = jma_live.default_store()
        val_path = w_store / jma_live.VALUES_FILE
        if val_path.is_file():
            from horsetrack.countries.japan.jma.weather_10min import ten_minute_lag

            w_rows = jma_live.read_live(w_store)
            if not w_rows.empty and cutoff_ts is not None and hasattr(jma_live, "as_of"):
                w_rows = jma_live.as_of(w_rows, cutoff_ts.to_pydatetime())
            raw_events = jma_live._read_jsonl(val_path)
            lag_td = ten_minute_lag()
            jra_venues = (
                "SAP",
                "HAK",
                "FKS",
                "NII",
                "TOK",
                "NAK",
                "CKY",
                "KYO",
                "HSN",
                "KOK",
            )
            for ven_code in jra_venues:
                try:
                    st_ids = jma_stations.venue_stations(ven_code)
                except (KeyError, ValueError):
                    continue
                for st_id in st_ids:
                    w_rec: dict[str, float] = {}
                    if not w_rows.empty:
                        st_sub = w_rows.loc[w_rows["station_id"].astype(str) == str(st_id)]
                        if not st_sub.empty:
                            last_w = st_sub.sort_values("interval_end_utc").iloc[-1]
                            for f_col in (
                                "precip_mm",
                                "precipitation_mm",
                                "temp_c",
                                "humidity_pct",
                                "wind_mean_ms",
                                "wind_gust_ms",
                                "wind_ms",
                            ):
                                if f_col in last_w.index:
                                    fv = pd.to_numeric(
                                        pd.Series([last_w[f_col]]), errors="coerce"
                                    ).iloc[0]
                                    if np.isfinite(fv):
                                        w_rec[f_col] = float(fv)
                    for ev in raw_events:
                        if str(ev.get("station_id")) != str(st_id):
                            continue
                        f_ev = str(ev.get("field") or "")
                        if f_ev not in ("precipitation_mm", "precip_mm", "temp_c", "wind_ms"):
                            continue
                        if cutoff_ts is not None:
                            seen_t = pd.to_datetime(ev.get("seen_utc"), utc=True, errors="coerce")
                            end_t = pd.to_datetime(
                                ev.get("interval_end_utc"), utc=True, errors="coerce"
                            )
                            if (
                                pd.isna(seen_t)
                                or pd.isna(end_t)
                                or seen_t > cutoff_ts
                                or (end_t + lag_td) > cutoff_ts
                            ):
                                continue
                        v_ev = ev.get("value")
                        if v_ev is not None and np.isfinite(float(v_ev)):
                            w_rec[f_ev] = float(v_ev)
                    if "precip_mm" in w_rec and "precipitation_mm" not in w_rec:
                        w_rec["precipitation_mm"] = w_rec["precip_mm"]
                    if "precipitation_mm" in w_rec and "precip_mm" not in w_rec:
                        w_rec["precip_mm"] = w_rec["precipitation_mm"]
                    if "wind_mean_ms" in w_rec and "wind_ms" not in w_rec:
                        w_rec["wind_ms"] = w_rec["wind_mean_ms"]
                    if w_rec:
                        weather_by_venue[ven_code] = w_rec
                        break
    except Exception:
        pass

    return going_map, weather_by_venue


def _translate_jrdb_person_series(
    codes: pd.Series | None,
    names: pd.Series | None,
    *,
    table_name: str,
    code_col: str,
) -> list[str | None] | None:
    """Translate JRDB 5-digit person codes (`10xxx`) and 12-byte/6-char names (`jockey_name`,
    `trainer_name`) to canonical JRA-VAN 5-digit person codes (`0xxxx`) via
    `processed/jravan/{jockeys,trainers}.parquet` so `connections.live` matches `frame/runs`."""
    import pyarrow.parquet as pq_pa

    if codes is None and names is None:
        return None
    n_rows = len(codes) if codes is not None else len(names)  # type: ignore[arg-type]
    raw_codes = (
        [None if pd.isna(v) or not str(v).strip() else str(v).strip() for v in codes.tolist()]
        if codes is not None
        else [None] * n_rows
    )
    if names is None:
        return raw_codes
    try:
        master_path = paths.processed_dir("jravan") / f"{table_name}.parquet"
    except (paths.DataDirNotSet, paths.DataDirInsideRepo, OSError):
        return raw_codes
    if not master_path.is_file():
        return raw_codes
    try:
        mdf = pq_pa.read_table(
            master_path,
            columns=[code_col, "name", "name_short", "is_retired", "jurisdiction"],
        ).to_pandas()
    except Exception:
        return raw_codes
    if mdf.empty:
        return raw_codes

    mdf["_active"] = ~mdf["is_retired"].fillna(False).astype(bool)
    mdf["_jra"] = mdf["jurisdiction"].astype(str) == "jra"
    mdf = mdf.sort_values(["_active", "_jra", code_col])
    valid_jv_codes = set(mdf[code_col].dropna().astype(str).str.strip())
    name_to_jv: dict[str, str] = {}
    for row_m in mdf.itertuples(index=False):
        jv_c = str(getattr(row_m, code_col) or "").strip()
        if not jv_c:
            continue
        for raw_nm in (getattr(row_m, "name_short", None), getattr(row_m, "name", None)):
            cleaned = re.sub(r"\s+", "", str(raw_nm or ""))
            if not cleaned:
                continue
            name_to_jv[cleaned] = jv_c
            name_to_jv[cleaned[:6]] = jv_c
            name_to_jv[cleaned[:4]] = jv_c

    out_codes: list[str | None] = []
    for rc_v, nm_v in zip(raw_codes, names.tolist(), strict=True):
        if rc_v is not None and rc_v in valid_jv_codes and not rc_v.startswith("1"):
            out_codes.append(rc_v)
            continue
        nm_clean = "" if nm_v is None or pd.isna(nm_v) else re.sub(r"\s+", "", str(nm_v))
        mapped = (
            name_to_jv.get(nm_clean)
            or (name_to_jv.get(nm_clean[:6]) if nm_clean else None)
            or (name_to_jv.get(nm_clean[:4]) if nm_clean else None)
        )
        out_codes.append(mapped if mapped is not None else rc_v)
    return out_codes


def _find_jrdb_day_file(jrdb_raw: Path, family: str, yymmdd: str) -> Path | None:
    fam_u = family.upper()
    fam_dir = jrdb_raw / fam_u
    candidates = [
        fam_dir / f"{fam_u}{yymmdd}.txt",
        fam_dir / f"{fam_u}{yymmdd}.zip",
        jrdb_raw / f"{fam_u}{yymmdd}.txt",
        jrdb_raw / f"{fam_u}{yymmdd}.zip",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _classify_bac_race_class(row: Any) -> tuple[str, str]:
    g_code = getattr(row, "grade_code", np.nan)
    cond = str(getattr(row, "race_condition", "") or "").strip()
    rname = str(getattr(row, "race_name", "") or "").strip()
    if np.isfinite(g_code) and int(g_code) == 1:
        return "G1", rname or "G1"
    if np.isfinite(g_code) and int(g_code) == 2:
        return "G2", rname or "G2"
    if np.isfinite(g_code) and int(g_code) == 3:
        return "G3", rname or "G3"
    if np.isfinite(g_code) and int(g_code) in (4, 5, 6):
        return "L", rname or "L"
    if cond == "A1" or "新馬" in rname:
        return "DEBUT", rname or "新馬"
    if cond in ("A2", "A3") or "未勝利" in rname:
        return "MAIDEN", rname or "未勝利"
    if cond in ("05", "5"):
        return "C1", rname or "1勝クラス"
    if cond in ("10",):
        return "C2", rname or "2勝クラス"
    if cond in ("16",):
        return "C3", rname or "3勝クラス"
    if cond == "OP" or "オープン" in rname:
        return "OP", rname or "オープン"
    return "C1", rname


def _load_live_jrdb_day_frame(race_date: date) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse race-day `BAC/KAB/KYI/CYB/KKA/JOA` deliveries from `$HORSETRACK_DATA_DIR/raw/jrdb`
    and build all 127 `jrdb` (+ 17 `jrdb_joa`) pre-market features with zero future leakage."""
    from horsetrack.core.config import load_source
    from horsetrack.countries.japan.features import jrdb as jrdb_feat
    from horsetrack.countries.japan.features import jrdb_joa as joa_feat
    from horsetrack.countries.japan.jrdb import join as jrdb_join
    from horsetrack.countries.japan.jrdb import parse as jrdb_parse

    try:
        jrdb_raw = paths.raw_dir("jrdb")
    except (paths.DataDirNotSet, paths.DataDirInsideRepo):
        return pd.DataFrame(), {}
    if not jrdb_raw.is_dir():
        return pd.DataFrame(), {}

    yymmdd = race_date.strftime("%y%m%d")
    kyi_path = _find_jrdb_day_file(jrdb_raw, "KYI", yymmdd)
    if kyi_path is None:
        return pd.DataFrame(), {}

    num_to_venue = {
        str(v.number).zfill(2): str(code).upper()
        for code, v in load_source("japan", "jra").venues.items()
        if v.number
    }

    bac_meta: dict[str, dict[str, Any]] = {}
    kab_going: dict[tuple[str, str], str] = {}
    kab_path = _find_jrdb_day_file(jrdb_raw, "KAB", yymmdd)
    if kab_path is not None:
        try:
            kab_df = jrdb_parse.parse_file(kab_path)
            for k_row in kab_df.itertuples(index=False):
                mkey = str(getattr(k_row, "meeting_key", "") or "")
                ven_c = num_to_venue.get(mkey[:2])
                if not ven_c:
                    continue
                tg = getattr(k_row, "turf_going_code", np.nan)
                dg = getattr(k_row, "dirt_going_code", np.nan)
                if np.isfinite(tg) and int(tg) in _KAB_GOING_CODE_MAP:
                    kab_going[(ven_c, "turf")] = _KAB_GOING_CODE_MAP[int(tg)]
                if np.isfinite(dg) and int(dg) in _KAB_GOING_CODE_MAP:
                    kab_going[(ven_c, "dirt")] = _KAB_GOING_CODE_MAP[int(dg)]
        except Exception:
            pass

    bac_path = _find_jrdb_day_file(jrdb_raw, "BAC", yymmdd)
    if bac_path is not None:
        try:
            bac_df = jrdb_parse.parse_file(bac_path)
            for b_row in bac_df.itertuples(index=False):
                rkey = str(getattr(b_row, "race_key", "") or "")
                if len(rkey) != 8 or not rkey[6:].isdigit():
                    continue
                ven_c = num_to_venue.get(rkey[:2])
                if not ven_c:
                    continue
                r_no = int(rkey[6:])
                rid = f"jra:{race_date.isoformat()}:{ven_c}:{r_no:02d}"
                sc = getattr(b_row, "surface_code", np.nan)
                surf = (
                    "jump"
                    if (np.isfinite(sc) and int(sc) == 3)
                    else ("dirt" if (np.isfinite(sc) and int(sc) == 2) else "turf")
                )
                wtc = getattr(b_row, "weight_type_code", np.nan)
                wtype = "handicap" if (np.isfinite(wtc) and int(wtc) == 1) else "set"
                rclass, rclass_raw = _classify_bac_race_class(b_row)
                sym = str(getattr(b_row, "race_symbol_code", "") or "")
                filly = (
                    1.0 if ((len(sym) >= 2 and sym[1] in ("2", "3")) or "牝" in rclass_raw) else 0.0
                )
                dist_v = getattr(b_row, "distance_m", np.nan)
                bac_meta[rkey] = {
                    "race_id": rid,
                    "venue": ven_c,
                    "race_no": r_no,
                    "surface": surf,
                    "is_jump": surf == "jump",
                    "distance_m": float(dist_v) if np.isfinite(dist_v) else np.nan,
                    "weight_type": wtype,
                    "race_class": rclass,
                    "race_class_raw": rclass_raw,
                    "is_filly_only": filly,
                    "going": kab_going.get((ven_c, surf)),
                }
        except Exception:
            pass

    kyi_df = jrdb_parse.parse_file(kyi_path)
    if kyi_df.empty:
        return pd.DataFrame(), {}
    kyi_df = kyi_df.drop_duplicates(["race_key", "horse_no"], keep="last").reset_index(drop=True)

    rkeys = kyi_df["race_key"].astype(str).tolist()
    hnos = pd.to_numeric(kyi_df["horse_no"], errors="coerce").fillna(0).astype(int).tolist()
    keep_idx: list[int] = []
    rids_out: list[str] = []
    vens_out: list[str] = []
    rnos_out: list[int] = []
    for idx_i, (rk, hn) in enumerate(zip(rkeys, hnos, strict=True)):
        if len(rk) != 8 or not rk[6:].isdigit() or hn < 1:
            continue
        vc = num_to_venue.get(rk[:2])
        if not vc:
            continue
        rn = int(rk[6:])
        keep_idx.append(idx_i)
        rids_out.append(f"jra:{race_date.isoformat()}:{vc}:{rn:02d}")
        vens_out.append(vc)
        rnos_out.append(rn)
    if not keep_idx:
        return pd.DataFrame(), {}

    kyi_df = kyi_df.iloc[keep_idx].reset_index(drop=True)
    j_codes_jv = _translate_jrdb_person_series(
        kyi_df["jockey_code"] if "jockey_code" in kyi_df.columns else None,
        kyi_df["jockey_name"] if "jockey_name" in kyi_df.columns else None,
        table_name="jockeys",
        code_col="jockey_code",
    )
    t_codes_jv = _translate_jrdb_person_series(
        kyi_df["trainer_code"] if "trainer_code" in kyi_df.columns else None,
        kyi_df["trainer_name"] if "trainer_name" in kyi_df.columns else None,
        table_name="trainers",
        code_col="trainer_code",
    )
    base: dict[str, Any] = {
        "race_key": kyi_df["race_key"].astype(str),
        "race_id": rids_out,
        "race_date": [race_date.isoformat()] * len(kyi_df),
        "venue": vens_out,
        "race_no": rnos_out,
        "horse_no": pd.to_numeric(kyi_df["horse_no"], errors="coerce").astype(int),
        "horse_id": [
            jrdb_join.horse_id(str(jid).strip()) or f"h{int(hn):02d}"
            for jid, hn in zip(kyi_df["jrdb_horse_id"], kyi_df["horse_no"], strict=True)
        ],
        "bracket": pd.to_numeric(kyi_df.get("bracket", 1), errors="coerce").fillna(1).astype(int),
        "jockey_code": j_codes_jv,
        "trainer_code": t_codes_jv,
        "actual_wt_kg": (
            pd.to_numeric(kyi_df["weight_carried"], errors="coerce") / 10.0
            if "weight_carried" in kyi_df
            else np.nan
        ),
        "is_scratched": (
            pd.to_numeric(kyi_df["scratched"], errors="coerce").fillna(0) == 1
            if "scratched" in kyi_df
            else False
        ),
        "jrdb_printed": np.ones(len(kyi_df), dtype=float),
    }
    if "base_odds" in kyi_df.columns:
        base["jrdb_kyi_base_odds"] = pd.to_numeric(kyi_df["base_odds"], errors="coerce")

    going_by_race: dict[str, str] = {}
    for m_col, default_v in (
        ("surface", "turf"),
        ("distance_m", np.nan),
        ("weight_type", "set"),
        ("race_class", "C1"),
        ("race_class_raw", ""),
        ("is_filly_only", 0.0),
        ("going", None),
    ):
        base[m_col] = [bac_meta.get(rk, {}).get(m_col, default_v) for rk in base["race_key"]]
    for rk_i, rid_i in zip(base["race_key"], rids_out, strict=True):
        g_i = bac_meta.get(rk_i, {}).get("going")
        if g_i:
            going_by_race[rid_i] = str(g_i)

    def _fmt_code_series(ser: pd.Series) -> pd.Series:
        out_c: list[str | None] = []
        is_num = pd.api.types.is_numeric_dtype(ser)
        for val in ser.tolist():
            if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                out_c.append(None)
            elif is_num:
                fv = float(val)
                out_c.append(str(int(fv)) if fv.is_integer() else repr(fv))
            else:
                sv = str(val).strip()
                out_c.append(sv if sv else None)
        return pd.Series(out_c, dtype=object)

    fam_frames: dict[str, pd.DataFrame] = {"kyi": kyi_df}
    for fam in ("CYB", "CHA", "KKA", "JOA"):
        fpath = _find_jrdb_day_file(jrdb_raw, fam, yymmdd)
        if fpath is not None:
            try:
                fdf = jrdb_parse.parse_file(fpath)
                if not fdf.empty:
                    fdf = fdf.drop_duplicates(["race_key", "horse_no"], keep="last")
                    fdf["race_key"] = fdf["race_key"].astype(str)
                    fdf["horse_no"] = pd.to_numeric(fdf["horse_no"], errors="coerce").astype(int)
                    fam_frames[fam.lower()] = fdf
            except Exception:
                pass

    out = pd.DataFrame(base)
    extra_cols: dict[str, Any] = {}
    for fam_k, fdf in fam_frames.items():
        if fam_k == "kyi":
            src_df = kyi_df
        else:
            src_df = out[["race_key", "horse_no"]].merge(
                fdf, on=["race_key", "horse_no"], how="left"
            )
        prefix = f"jrdb_{fam_k}_"
        all_idx = (*jrdb_feat.INDICES, *joa_feat.INDICES)
        all_cod = (*jrdb_feat.CODES, *joa_feat.CODES)
        for col_f in all_idx:
            if col_f.startswith(prefix):
                raw_name = col_f[len(prefix) :]
                if raw_name in src_df.columns:
                    extra_cols[col_f] = pd.to_numeric(src_df[raw_name], errors="coerce").to_numpy(
                        float
                    )
        for col_c in all_cod:
            if col_c.startswith(prefix):
                raw_name = col_c[len(prefix) :]
                if raw_name in src_df.columns:
                    extra_cols[col_c] = _fmt_code_series(src_df[raw_name]).to_numpy(object)
        if fam_k == "joa":
            has_joa = (
                src_df["cid"].notna().to_numpy()
                if "cid" in src_df.columns
                else np.zeros(len(out), dtype=bool)
            )
            extra_cols["jrdb_joa_printed"] = has_joa.astype(float)
            if "base_odds" in src_df.columns:
                extra_cols["jrdb_joa_base_odds"] = pd.to_numeric(
                    src_df["base_odds"], errors="coerce"
                ).to_numpy(float)

    if "kka" in fam_frames:
        kka_merged = out[["race_key", "horse_no"]].merge(
            fam_frames["kka"], on=["race_key", "horse_no"], how="left"
        )
        try:
            daily_kka = jrdb_feat._kka_daily(race_date.year)
        except Exception:
            daily_kka = pd.DataFrame()
        day_ser = pd.to_datetime(pd.Series([race_date.isoformat()] * len(out)))
        for grp_k in jrdb_feat.KKA_GROUPS:
            raw_places = [f"{grp_k}_{p}" for p in jrdb_feat.PLACES]
            if not all(c in kka_merged.columns for c in raw_places):
                continue
            p_arrs = [
                pd.to_numeric(kka_merged[c], errors="coerce").to_numpy(dtype=float)
                for c in raw_places
            ]
            ok_k = np.logical_and.reduce([np.isfinite(a) for a in p_arrs])
            c1, c2, c3, c_out = p_arrs
            starts_k = c1 + c2 + c3 + c_out
            pw, pt = jrdb_feat._kka_priors(daily_kka, day_ser, grp_k)
            m_sh = float(jrdb_feat.SHRINK_STARTS)
            extra_cols[f"jrdb_kka_{grp_k}_starts"] = np.where(ok_k, starts_k, np.nan)
            extra_cols[f"jrdb_kka_{grp_k}_win_rate"] = np.where(
                ok_k, (c1 + m_sh * pw) / (starts_k + m_sh), np.nan
            )
            extra_cols[f"jrdb_kka_{grp_k}_top3_rate"] = np.where(
                ok_k, (c1 + c2 + c3 + m_sh * pt) / (starts_k + m_sh), np.nan
            )

    if extra_cols:
        out = pd.concat([out, pd.DataFrame(extra_cols, index=out.index)], axis=1)
    fs_by_rid = out.groupby("race_id")["horse_no"].transform("count").clip(lower=2)
    out["field_size"] = fs_by_rid.astype(int)
    out = out.drop(columns=["race_key"])
    return out, going_by_race


def _backfill_live_connections_by_person(
    out_df: pd.DataFrame,
    *,
    prior_start: date,
    prior_end: date,
    decision: str,
) -> pd.DataFrame:
    """Populate `jockey_*` and `trainer_*` features by today's card `jockey_code` and
    `trainer_code` (so debut runners and jockey/trainer changes use today's actual rider/trainer
    instead of `NaN` or last start's rider)."""
    import pyarrow.parquet as pq_pa

    from horsetrack.countries.japan.features.store import development_days, store_dir
    from horsetrack.countries.japan.frame.spec import frame_dir
    from horsetrack.countries.japan.studies import win_return_run as wrr

    if not ({"jockey_code", "trainer_code"} & set(out_df.columns)):
        return out_df
    try:
        base = store_dir()
        fdir = frame_dir()
    except (paths.DataDirNotSet, paths.DataDirInsideRepo):
        return out_df

    j_codes = (
        set(out_df["jockey_code"].dropna().astype(str).str.strip()) - {""}
        if "jockey_code" in out_df.columns
        else set()
    )
    t_codes = (
        set(out_df["trainer_code"].dropna().astype(str).str.strip()) - {""}
        if "trainer_code" in out_df.columns
        else set()
    )
    if not j_codes and not t_codes:
        return out_df

    conn_parts: list[pd.DataFrame] = []
    for yr in sorted({prior_start.year, prior_end.year}):
        conn_p = base / "connections" / decision / f"{yr}.parquet"
        card_p = fdir / "runners" / "card" / f"{yr}.parquet"
        if not (conn_p.is_file() and card_p.is_file()):
            continue
        s_y = max(prior_start, date(yr, 1, 1))
        e_y = min(prior_end, date(yr, 12, 31))
        if s_y > e_y:
            continue
        c_schema = set(pq_pa.read_schema(conn_p).names)
        j_cols = [
            c
            for c in c_schema
            if c.startswith("jockey_")
            and not c.startswith("jockey_trainer_")
            and not c.endswith("__reason")
        ]
        t_cols = [
            c
            for c in c_schema
            if c.startswith("trainer_")
            and not c.startswith("trainer_run_index_")
            and not c.startswith("trainer_up_index_")
            and not c.endswith("__reason")
        ]
        card_df = pq_pa.read_table(
            card_p, columns=["race_id", "horse_id", "jockey_code", "trainer_code"]
        ).to_pandas()
        card_df = card_df[
            card_df["jockey_code"].astype(str).isin(j_codes)
            | card_df["trainer_code"].astype(str).isin(t_codes)
        ]
        if card_df.empty:
            continue
        conn_df = wrr._read(
            conn_p,
            ["race_id", "horse_id", "race_date", *j_cols, *t_cols],
            development_days(s_y, e_y),
        )
        if conn_df.empty:
            continue
        merged = conn_df.merge(card_df, on=["race_id", "horse_id"], how="inner")
        if not merged.empty:
            conn_parts.append(merged)

    if not conn_parts:
        return out_df

    work = out_df.copy()
    hist_conn = pd.concat(conn_parts, ignore_index=True).sort_values("race_date")
    if j_codes and "jockey_code" in work.columns:
        j_feat_cols = [
            c
            for c in hist_conn.columns
            if c.startswith("jockey_")
            and c != "jockey_code"
            and not c.startswith("jockey_trainer_")
        ]
        if j_feat_cols:
            j_latest = (
                hist_conn.dropna(subset=["jockey_code"])
                .drop_duplicates("jockey_code", keep="last")[["jockey_code", *j_feat_cols]]
                .copy()
            )
            j_latest["jockey_code"] = j_latest["jockey_code"].astype(str).str.strip()
            j_map = j_latest.set_index("jockey_code")
            j_key = work["jockey_code"].fillna("").astype(str).str.strip()
            has_j = j_key.isin(j_map.index)
            for jc in j_feat_cols:
                mapped_v = j_key.map(j_map[jc])
                if jc in work.columns:
                    work.loc[has_j, jc] = mapped_v.loc[has_j].to_numpy()
                else:
                    work[jc] = mapped_v.to_numpy()

    if t_codes and "trainer_code" in work.columns:
        t_feat_cols = [
            c
            for c in hist_conn.columns
            if c.startswith("trainer_")
            and c != "trainer_code"
            and not c.startswith("trainer_run_index_")
            and not c.startswith("trainer_up_index_")
        ]
        if t_feat_cols:
            t_latest = (
                hist_conn.dropna(subset=["trainer_code"])
                .drop_duplicates("trainer_code", keep="last")[["trainer_code", *t_feat_cols]]
                .copy()
            )
            t_latest["trainer_code"] = t_latest["trainer_code"].astype(str).str.strip()
            t_map = t_latest.set_index("trainer_code")
            t_key = work["trainer_code"].fillna("").astype(str).str.strip()
            has_t = t_key.isin(t_map.index)
            for tc in t_feat_cols:
                mapped_t = t_key.map(t_map[tc])
                if tc in work.columns:
                    work.loc[has_t, tc] = mapped_t.loc[has_t].to_numpy()
                else:
                    work[tc] = mapped_t.to_numpy()

    return work


def finalize_live_day_derived_features(
    df: pd.DataFrame,
    *,
    race_date: date,
    live_going_by_race: Mapping[str, str] | None = None,
    live_going_by_venue_surface: Mapping[tuple[str, str], str] | None = None,
) -> pd.DataFrame:
    """Compute within-race `field_relative` (24 features), causal `going` & `doy_{sin,cos}_x_*`
    (10 features), `course_draw` (`draw_rel`, `draw_rel_x_field_size`), and true-debut defaults on
    today's assembled race card."""
    from horsetrack.countries.japan.features import field_relative as fr_feat
    from horsetrack.countries.japan.features import form as form_feat
    from horsetrack.countries.japan.features import going as going_feat

    if df.empty:
        return df
    work = df.copy().reset_index(drop=True)
    n = len(work)

    # 1. True debut defaults for valid 10-digit horses without prior runs
    if "is_debut" not in work.columns:
        work["is_debut"] = np.nan
    is_valid_hid = work["horse_id"].astype(str).str.fullmatch(r"[0-9]{10}") & (
        work["horse_id"].astype(str) != "0000000000"
    )
    deb_missing = is_valid_hid & work["is_debut"].isna()
    if deb_missing.any():
        work.loc[deb_missing, "is_debut"] = 1.0
        for col_z, val_z in (
            ("first_jra_run", 0.0),
            ("career_starts", 0.0),
            ("career_wins", 0.0),
            ("first_weigh_in", 1.0),
            ("horse_going_ae", 1.0),
            ("horse_going_starts", 0.0),
        ):
            if col_z not in work.columns:
                work[col_z] = np.nan
            work.loc[deb_missing & work[col_z].isna(), col_z] = val_z

    # 2. Course draw scalars (`draw_rel = draw / G`, `draw_rel_x_field_size = (draw_rel - 0.5) * G`)
    hno_num = pd.to_numeric(work["horse_no"], errors="coerce").fillna(1.0)
    g_gates = hno_num.groupby(work["race_id"].astype(str)).transform("max").clip(lower=2.0)
    work["draw_rel"] = (hno_num / g_gates).to_numpy(dtype=float)
    work["draw_rel_x_field_size"] = ((work["draw_rel"] - 0.5) * g_gates).to_numpy(dtype=float)

    # 3. Today's `doy_{sin,cos}_x_*` and live `going_off_x_*`
    theta = going_feat._theta(pd.Series([race_date.isoformat()] * n))
    doy_sin = np.sin(theta)
    doy_cos = np.cos(theta)
    for tr_name in ("age_months", "sex_female", "sex_gelding"):
        if tr_name in work.columns:
            tv = pd.to_numeric(work[tr_name], errors="coerce").to_numpy(dtype=float)
            work[f"doy_sin_x_{tr_name}"] = doy_sin * tv
            work[f"doy_cos_x_{tr_name}"] = doy_cos * tv

    going_off_arr = np.full(n, np.nan, dtype=float)
    rids_s = work["race_id"].astype(str).tolist()
    vens_s = work["venue"].astype(str).str.upper().tolist() if "venue" in work.columns else [""] * n
    surfs_s = (
        work["surface"].astype(str).str.lower().tolist()
        if "surface" in work.columns
        else ["turf"] * n
    )
    card_goings = work["going"].tolist() if "going" in work.columns else [None] * n
    for i in range(n):
        g_raw: Any = None
        if live_going_by_race and rids_s[i] in live_going_by_race:
            g_raw = live_going_by_race[rids_s[i]]
        elif live_going_by_venue_surface and (vens_s[i], surfs_s[i]) in live_going_by_venue_surface:
            g_raw = live_going_by_venue_surface[(vens_s[i], surfs_s[i])]
        elif card_goings[i] is not None:
            g_raw = card_goings[i]
        g_off = _going_is_off(g_raw)
        if g_off is not None:
            going_off_arr[i] = g_off

    has_go = np.isfinite(going_off_arr)
    if has_go.any():
        if "horse_going_ae" in work.columns:
            hgae = pd.to_numeric(work["horse_going_ae"], errors="coerce").to_numpy(dtype=float)
            prod_h = np.where(has_go, going_off_arr * hgae, np.nan)
            if "going_off_x_horse_going_ae" not in work.columns:
                work["going_off_x_horse_going_ae"] = prod_h
            else:
                work.loc[has_go, "going_off_x_horse_going_ae"] = prod_h[has_go]
        if "sire_ae" in work.columns:
            sae = pd.to_numeric(work["sire_ae"], errors="coerce").to_numpy(dtype=float)
            prod_s = np.where(has_go, going_off_arr * sae, np.nan)
            if "going_off_x_sire_ae" not in work.columns:
                work["going_off_x_sire_ae"] = prod_s
            else:
                work.loc[has_go, "going_off_x_sire_ae"] = prod_s[has_go]

    # 4. Within-race `field_relative` (24 features) computed strictly on TODAY'S active field!
    scratched = (
        work["is_scratched"].fillna(False).to_numpy(dtype=bool)
        if "is_scratched" in work.columns
        else np.zeros(n, dtype=bool)
    )
    race_arr = work["race_id"].astype(str).to_numpy()
    blank_why = np.full(n, None, dtype=object)
    for short, (_c_name, src_col, higher) in fr_feat.INPUTS.items():
        if src_col in work.columns:
            val_arr = pd.to_numeric(work[src_col], errors="coerce").to_numpy(dtype=float)
        else:
            val_arr = np.full(n, np.nan, dtype=float)
        f_res = fr_feat._field(val_arr, blank_why, scratched, race_arr, higher)
        for kind, (v_out, _w_out) in f_res.items():
            work[f"field_{kind}_{short}"] = v_out

    fig_dec = (
        pd.to_numeric(work["form_figure_decayed"], errors="coerce").to_numpy(dtype=float)
        if "form_figure_decayed" in work.columns
        else np.full(n, np.nan, dtype=float)
    )
    if "race_class" in work.columns:
        cls_lvl = (
            work["race_class"]
            .astype(object)
            .map(form_feat.CLASS_LEVELS)
            .to_numpy(dtype=float, na_value=np.nan)
        )
        work["class_x_figure_decayed"] = np.where(~scratched, cls_lvl * fig_dec, np.nan)
    if "weight_type" in work.columns:
        wt_s = work["weight_type"].fillna("").astype(str).str.lower().to_numpy()
        is_hcap = wt_s == fr_feat.HANDICAP
        act_kg = (
            pd.to_numeric(work["actual_wt_kg"], errors="coerce").to_numpy(dtype=float)
            if "actual_wt_kg" in work.columns
            else np.full(n, np.nan, dtype=float)
        )
        work["handicap_x_carried_weight"] = np.where(
            ~scratched & (wt_s != ""),
            np.where(is_hcap, act_kg, 0.0),
            np.nan,
        )
    active_size = pd.Series(~scratched).groupby(race_arr).transform("sum").to_numpy(dtype=float)
    if "field_rank_figure_decayed" in work.columns:
        work["field_size_x_figure_rank"] = active_size * work["field_rank_figure_decayed"].to_numpy(
            dtype=float
        )

    return work


def _normalize_pedigree_going_label(value: Any) -> str | None:
    """Map raw or Japanese going labels to `pedigree.GOING_GROUPS` canonical keys
    (`GOOD`, `GOOD TO YIELDING`, `SOFT`, `HEAVY`)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    su = s.upper()
    if su in ("GOOD", "FIRM", "STANDARD", "FAST", "良", "GOOD_TRACK"):
        return "GOOD"
    if (
        su in ("GOOD TO YIELDING", "GOOD_TO_SOFT", "GOOD_TO_YIELDING", "YIELDING", "SLIGHTLY_HEAVY")
        or s == "稍重"
    ):
        return "GOOD TO YIELDING"
    if su in ("SOFT", "MUDDY") or s == "重":
        return "SOFT"
    if su in ("HEAVY", "BAD", "SLOPPY") or s == "不良":
        return "HEAVY"
    return None


def _normalize_card_race_class(race_class: Any, race_class_raw: Any = None) -> str | None:
    s = str(race_class or "").strip()
    su = s.upper()
    if su in ("DEBUT", "MAIDEN", "C1", "C2", "C3", "L", "OP", "G3", "G2", "G1"):
        return su
    raw = f"{s} {race_class_raw or ''}"
    if "G1" in raw or "GI" in raw:
        return "G1"
    if "G2" in raw or "GII" in raw:
        return "G2"
    if "G3" in raw or "GIII" in raw:
        return "G3"
    if "リステッド" in raw or su == "LISTED":
        return "L"
    if "新馬" in raw or su == "NEWCOMER":
        return "DEBUT"
    if "未勝利" in raw:
        return "MAIDEN"
    if "1勝" in raw:
        return "C1"
    if "2勝" in raw:
        return "C2"
    if "3勝" in raw:
        return "C3"
    if "オープン" in raw or su == "OPEN":
        return "OP"
    return None


def _compute_live_body_weight_priors(rows_df: pd.DataFrame, *, race_date: date) -> pd.DataFrame:
    """Attach exact pre-race historical weight priors (`_bw_newest_prev`, `_bw_mean_shift`,
    `_bw_spread`, `_bw_count`) matching `body_weight.build` so mid-day weigh-in announcements update
    `body_wt_change_kg`, `body_wt_dev_kg`, and `body_wt_z` identically to the feature store."""
    from horsetrack.countries.japan.features import body_weight as bw_feat
    from horsetrack.countries.japan.frame.blocks.runs import UNSET_HORSE_ID

    work = rows_df.copy().reset_index(drop=True)
    n = len(work)
    horse = work["horse_id"].astype(str)
    unset = horse.str.contains(UNSET_HORSE_ID, regex=True).to_numpy(dtype=bool)
    runs = bw_feat._past_runs(horse[~unset], race_date.year)
    day_start = (
        pd.to_datetime(pd.Series([race_date.isoformat()] * n))
        .dt.tz_localize("Asia/Tokyo")
        .dt.tz_convert("UTC")
    )
    at_ns = bw_feat._utc_ns(day_start)
    today = bw_feat._days(pd.Series([race_date.isoformat()] * n))

    pairs = (
        pd.DataFrame({"row": np.flatnonzero(~unset), "horse_id": horse[~unset].to_numpy()})
        .merge(runs, on="horse_id", how="inner")
        .drop(columns="horse_id")
    )
    pairs = pairs[pairs["avail"].to_numpy() <= at_ns[pairs["row"].to_numpy(dtype=np.int64)]]
    weighed = pairs[np.isfinite(pairs["kg"].to_numpy())].sort_values(["row", "day", "avail"])
    r = weighed["row"].to_numpy(dtype=np.int64)
    day_arr = weighed["day"].to_numpy(dtype=np.int64)
    x = weighed["kg"].to_numpy(dtype=float)
    count = np.bincount(r, minlength=n)
    last = np.append(r[1:] != r[:-1], True) if len(r) else np.zeros(0, dtype=bool)
    newest = np.full(n, np.nan)
    newest[r[last]] = x[last]
    w = 0.5 ** ((today[r] - day_arr) / bw_feat.HALF_LIFE_DAYS)
    shifted = x - newest[r]
    mass = np.bincount(r, weights=w, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_shift = np.bincount(r, weights=w * shifted, minlength=n) / mass
        var = np.bincount(r, weights=w * (shifted - mean_shift[r]) ** 2, minlength=n) / mass
        spread = np.sqrt(var)
    work["_bw_newest_prev"] = newest
    work["_bw_mean_shift"] = mean_shift
    work["_bw_spread"] = spread
    work["_bw_count"] = count.astype(float)
    return work


def _build_live_concepts_from_frame(
    out_df: pd.DataFrame,
    *,
    race_date: date,
    decision: str,
    live_going_by_race: Mapping[str, str],
    live_going_by_venue_surface: Mapping[tuple[str, str], str],
    posts_by_race: Mapping[str, datetime],
) -> pd.DataFrame | None:
    """Execute the official `CONCEPT.live` feature builders (`debut`, `form`, `connections`,
    `body_weight`, `workouts`, `pedigree`, `attributes`, `going`, `course_draw`) over `frame/runs`
    and `jravan` static tables using `form.live_block_overlay`, eliminating all pre-race row
    carry-forward skew (Astra #4 + Fable H4)."""
    from horsetrack.countries.japan.features import (
        attributes,
        body_weight,
        connections,
        course_draw,
        debut,
        form,
        going,
        pedigree,
        workouts,
    )
    from horsetrack.countries.japan.features.store import year_files
    from horsetrack.countries.japan.frame.blocks import sale as sale_block
    from horsetrack.countries.japan.frame.blocks import static as static_block
    from horsetrack.countries.japan.frame.blocks.workouts import (
        COVERED as JV_COVERED,
    )
    from horsetrack.countries.japan.frame.blocks.workouts import (
        MISSING as JV_MISSING,
    )

    try:
        runs_files = year_files(form._runs_folder(), race_date.year)
    except (paths.DataDirNotSet, paths.DataDirInsideRepo, OSError):
        return None
    if not runs_files:
        return None

    work = out_df.copy().reset_index(drop=True)
    n = len(work)
    day_start_utc = pd.Timestamp(race_date.isoformat(), tz="Asia/Tokyo").tz_convert("UTC")
    post_col = [
        pd.Timestamp(posts_by_race[rid]).tz_convert("UTC")
        if rid in posts_by_race
        else day_start_utc + pd.Timedelta(hours=3)
        for rid in work["race_id"].astype(str)
    ]
    spine_df = pd.DataFrame(
        {
            "race_id": work["race_id"].astype(str),
            "horse_id": work["horse_id"].astype(str),
            "race_date": [race_date] * n,
            "post_utc": pd.to_datetime(post_col, utc=True),
            "venue": work["venue"].astype(str),
            "horse_no": pd.to_numeric(work["horse_no"], errors="coerce").fillna(1).astype(int),
        }
    )

    # Static & pedigree blocks from jravan static tables (returning horses & true debuts)
    try:
        static_ov = static_block.build_horse_static(race_date.year, spine_df)
    except Exception:
        hm_st = pedigree._horse_map(
            "horse_static",
            ["horse_birth_date", "horse_breeder_code", "horse_import_type_code"],
            "has_horse_static",
            race_date.year,
        )
        static_ov = spine_df[["race_id", "horse_id"]].merge(
            hm_st.reset_index(), on="horse_id", how="left"
        )
        static_ov["has_horse_static"] = static_ov["horse_birth_date"].notna().astype(int)

    try:
        ped_ov = static_block.build_pedigree(race_date.year, spine_df)
    except Exception:
        hm_ped = pedigree._horse_map("pedigree", pedigree._PED, "has_pedigree", race_date.year)
        ped_ov = spine_df[["race_id", "horse_id"]].merge(
            hm_ped.reset_index(), on="horse_id", how="left"
        )
        ped_ov["has_pedigree"] = ped_ov["ped_sire_id"].notna().astype(int)

    try:
        sale_ov = sale_block.BLOCKS[0].build(race_date.year, spine_df)
    except Exception:
        sale_ov = pd.DataFrame(
            {
                "race_id": spine_df["race_id"],
                "horse_id": spine_df["horse_id"],
                "sale_price_yen": np.nan,
                "sale_date": pd.NaT,
                "sale_code": None,
                "sale_avail_utc": pd.NaT,
                "has_sale": 0,
            }
        )

    # Sex fallback from horse_static or JRDB sex_code (`1`->H, `2`->M, `3`->G)
    sex_vals: list[str | None] = []
    st_sex = (
        static_ov["horse_sex"].astype(object).tolist()
        if "horse_sex" in static_ov.columns
        else [None] * n
    )
    raw_sex = work["sex"].tolist() if "sex" in work.columns else [None] * n
    for sx_c, sx_st in zip(raw_sex, st_sex, strict=True):
        sv = str(sx_c or "").strip().upper()
        if sv in ("M", "F", "牝", "2"):
            sex_vals.append("M")
        elif sv in ("G", "セ", "セン", "3"):
            sex_vals.append("G")
        elif sv in ("H", "C", "牡", "1"):
            sex_vals.append("H")
        elif sx_st is not None and not pd.isna(sx_st) and str(sx_st).strip():
            st_u = str(sx_st).strip().upper()
            sex_vals.append(
                "M" if st_u in ("M", "F", "牝", "2") else ("G" if st_u in ("G", "セ", "3") else "H")
            )
        else:
            sex_vals.append(None)

    cls_norm = [
        _normalize_card_race_class(rc, rcr)
        for rc, rcr in zip(
            work["race_class"] if "race_class" in work.columns else [""] * n,
            work["race_class_raw"] if "race_class_raw" in work.columns else [""] * n,
            strict=True,
        )
    ]
    card_ov = pd.DataFrame(
        {
            "race_id": spine_df["race_id"],
            "horse_id": spine_df["horse_id"],
            "race_class": cls_norm,
            "distance_m": pd.to_numeric(work.get("distance_m"), errors="coerce"),
            "surface": work["surface"].astype(str).str.lower()
            if "surface" in work.columns
            else "turf",
            "course_config": work["course_config"] if "course_config" in work.columns else None,
            "rail_setting": work["rail_setting"] if "rail_setting" in work.columns else None,
            "draw": spine_df["horse_no"].astype(float),
            "sex": sex_vals,
            "jockey_code": work["jockey_code"] if "jockey_code" in work.columns else None,
            "trainer_code": work["trainer_code"] if "trainer_code" in work.columns else None,
            "actual_wt_kg": pd.to_numeric(work.get("actual_wt_kg"), errors="coerce"),
            "is_scratched": (
                work["is_scratched"].fillna(False).astype(bool)
                if "is_scratched" in work.columns
                else False
            ),
            "card_avail_utc": [day_start_utc] * n,
            "has_card": np.ones(n, dtype=int),
        }
    )

    going_labels: list[str | None] = []
    for i_r in range(n):
        rid_i = str(work.at[i_r, "race_id"])
        ven_i = str(work.at[i_r, "venue"]).upper()
        surf_i = str(work.at[i_r, "surface"]).lower() if "surface" in work.columns else "turf"
        raw_g = (
            live_going_by_venue_surface.get((ven_i, surf_i))
            or live_going_by_race.get(rid_i)
            or (work.at[i_r, "going"] if "going" in work.columns else None)
        )
        going_labels.append(_normalize_pedigree_going_label(raw_g))
    going_ov = pd.DataFrame(
        {
            "race_id": spine_df["race_id"],
            "horse_id": spine_df["horse_id"],
            "going": going_labels,
            "card_going_avail_utc": [
                day_start_utc if g is not None else pd.NaT for g in going_labels
            ],
            "has_card_going": [1 if g is not None else 0 for g in going_labels],
        }
    )

    live_wt = (
        pd.to_numeric(work["live_horse_wt_kg"], errors="coerce")
        if "live_horse_wt_kg" in work.columns
        else pd.Series(np.full(n, np.nan, dtype=float))
    )
    weights_ov = pd.DataFrame(
        {
            "race_id": spine_df["race_id"],
            "horse_id": spine_df["horse_id"],
            "horse_wt_kg": live_wt,
            "card_weights_avail_utc": [
                day_start_utc if (np.isfinite(v) and v > 200.0) else pd.NaT
                for v in live_wt.to_numpy(dtype=float)
            ],
        }
    )

    # Carry latest known owner_code per horse for `attributes` when not on live card
    try:
        hm_ex = pedigree._horse_map(
            "runner_extra",
            [
                "runner_extra_owner_code",
                "runner_extra_blinkers_code",
                "runner_extra_apprentice_code",
            ],
            "has_runner_extra",
            race_date.year,
        )
        extra_ov = spine_df[["race_id", "horse_id"]].merge(
            hm_ex.reset_index(), on="horse_id", how="left"
        )
    except Exception:
        extra_ov = spine_df[["race_id", "horse_id"]].copy()
        extra_ov["runner_extra_owner_code"] = None
        extra_ov["runner_extra_blinkers_code"] = None
        extra_ov["runner_extra_apprentice_code"] = None
    if "jrdb_kyi_blinkers" in work.columns:
        blk = work["jrdb_kyi_blinkers"].astype(object)
        has_blk = blk.notna()
        extra_ov.loc[has_blk, "runner_extra_blinkers_code"] = blk[has_blk].astype(str)
    has_any_ex = (
        extra_ov["runner_extra_owner_code"].notna()
        | extra_ov["runner_extra_blinkers_code"].notna()
        | extra_ov["runner_extra_apprentice_code"].notna()
    )
    extra_ov["runner_extra_avail_utc"] = [
        day_start_utc if ok_e else pd.NaT for ok_e in has_any_ex.to_numpy(dtype=bool)
    ]
    extra_ov["has_runner_extra"] = has_any_ex.astype(int)

    mining_dm_ov = pd.DataFrame(
        {
            "race_id": spine_df["race_id"],
            "horse_id": spine_df["horse_id"],
            "mining_dm_value": np.nan,
            "mining_dm_rank": np.nan,
            "mining_dm_avail_utc": pd.NaT,
            "has_mining_dm": 0,
        }
    )
    mining_tm_ov = pd.DataFrame(
        {
            "race_id": spine_df["race_id"],
            "horse_id": spine_df["horse_id"],
            "mining_tm_value": np.nan,
            "mining_tm_rank": np.nan,
            "mining_tm_avail_utc": pd.NaT,
            "has_mining_tm": 0,
        }
    )
    jv_wk_ov = pd.DataFrame(
        {
            "race_id": spine_df["race_id"],
            "horse_id": spine_df["horse_id"],
            **{col_cov: np.ones(n, dtype=int) for col_cov in JV_COVERED.values()},
            JV_MISSING: [
                "no_horse_id" if hid == "0000000000" else None
                for hid in spine_df["horse_id"].tolist()
            ],
        }
    )

    overlays = {
        "card": card_ov,
        "card_going": going_ov,
        "card_weights": weights_ov,
        "pedigree": ped_ov,
        "horse_static": static_ov,
        "sale": sale_ov,
        "runner_extra": extra_ov,
        "mining_dm": mining_dm_ov,
        "mining_tm": mining_tm_ov,
        "jv_workouts": jv_wk_ov,
    }

    concept_builders = (
        debut,
        form,
        connections,
        body_weight,
        workouts,
        pedigree,
        attributes,
        going,
        course_draw,
    )
    all_new_cols: dict[str, Any] = {}
    with form.live_block_overlay(overlays):
        for mod in concept_builders:
            built_c = mod.live({"card": spine_df}, decision)
            for f_spec in mod.CONCEPT.features:
                if f_spec.name in built_c.columns:
                    all_new_cols[f_spec.name] = built_c[f_spec.name].to_numpy()
    if all_new_cols:
        drop_existing = [c for c in all_new_cols if c in work.columns]
        base_work = work.drop(columns=drop_existing) if drop_existing else work
        work = pd.concat([base_work, pd.DataFrame(all_new_cols, index=work.index)], axis=1)

    # Populate JRDB workout one-hot features from today's live CYB/CHA when present
    for src_col, code_map in workouts.ONE_HOT.items():
        if src_col in work.columns:
            ser_c = work[src_col].astype(object)
            ok_c = ser_c.notna() & (ser_c.astype(str).str.strip() != "")
            if ok_c.any():
                for code_val, feat_name in code_map.items():
                    hot = (ser_c.astype(str).str.strip() == code_val).to_numpy(dtype=float)
                    if feat_name not in work.columns:
                        work[feat_name] = np.nan
                    work.loc[ok_c, feat_name] = hot[ok_c]

    work = _compute_live_body_weight_priors(work, race_date=race_date)
    return work


def build_live_day_runner_features(
    race_date: Any,
    *,
    day_dir: Path | None = None,
    decision: str = "T-3",
    as_of_utc: datetime | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Assemble live race-day runner feature rows from `<day_dir>/*.cards.jsonl.gz` + today's
    `raw/jrdb/{BAC,KAB,KYI,CYB,KKA,JOA}` deliveries + live `track_condition.parquet` (`going-live`)
    + live `weather_live` (`weather live`) + official `CONCEPT.live` historical builders over
    `frame/runs` (`<= race_date - 1 day`, non-holdout) + within-race `field_relative` features."""
    import pyarrow.parquet as pq_pa

    from horsetrack.countries.japan.bets import playbook_live as pl_mod
    from horsetrack.countries.japan.board import snapshot
    from horsetrack.countries.japan.features import registry as feat_reg
    from horsetrack.countries.japan.features.store import development_days, store_dir
    from horsetrack.countries.japan.studies import win_return_run as wrr

    d_obj = pd.Timestamp(str(race_date)).date()
    direct = load_day_runner_features_from_store(d_obj, decision=decision)
    if direct is not None and not direct.empty:
        if out_path is not None:
            safe_out = paths.outside_repo(Path(out_path), what="out_path")
            safe_out.parent.mkdir(parents=True, exist_ok=True)
            direct.to_parquet(safe_out, index=False)
        return direct

    jrdb_day_df, jrdb_going_by_race = _load_live_jrdb_day_frame(d_obj)
    live_going_vs, live_weather_v = resolve_live_track_going_and_weather(d_obj, as_of_utc=as_of_utc)

    r_day_dir = snapshot.jra_day_dir(d_obj, day_dir)
    venues = pl_mod._discover_venues(r_day_dir, None)
    posts_by_race: dict[str, datetime] = {}
    card_rows: list[dict[str, Any]] = []
    for ven in venues:
        for r_no_p, p_utc in snapshot.post_times_for(d_obj, ven, day_dir=day_dir).items():
            posts_by_race[f"jra:{d_obj.isoformat()}:{ven}:{int(r_no_p):02d}"] = p_utc
        cards = pl_mod.load_venue_cards(r_day_dir, ven, as_of_utc=as_of_utc)
        for rid, cmeta in sorted(cards.items()):
            _, v_code, r_no = pl_mod._parse_race_id_parts(rid)
            hids_m = cmeta.get("horse_ids") or {}
            brks_m = cmeta.get("brackets") or {}
            wts_m = cmeta.get("runner_weights") or {}
            act_wts_m = cmeta.get("actual_weights") or {}
            jocks_m = cmeta.get("jockey_codes") or {}
            trns_m = cmeta.get("trainer_codes") or {}
            scr_set = set(cmeta.get("scratched_runners") or ())
            all_hnos = sorted({int(k) for k in set(hids_m) | set(brks_m) if int(k) >= 1})
            n_f = max(len(all_hnos), 2)
            for h_no in all_hnos:
                wt_pair = wts_m.get(h_no)
                card_rows.append(
                    {
                        "race_id": rid,
                        "race_date": d_obj.isoformat(),
                        "venue": v_code,
                        "race_no": r_no,
                        "horse_no": h_no,
                        "horse_id": str(hids_m.get(h_no, f"h{h_no:02d}")),
                        "bracket": int(brks_m.get(h_no, min(h_no, 8))),
                        "field_size": n_f,
                        "draw_rel": float(h_no) / float(max(all_hnos) if all_hnos else n_f),
                        "surface": cmeta.get("surface", "turf"),
                        "distance_m": cmeta.get("distance_m", np.nan),
                        "going": cmeta.get("going"),
                        "race_class": cmeta.get("race_class", ""),
                        "race_class_raw": cmeta.get("race_class_raw", ""),
                        "weight_type": cmeta.get("weight_type", "set"),
                        "is_filly_only": 1.0 if bool(cmeta.get("is_filly_only", False)) else 0.0,
                        "is_scratched": h_no in scr_set,
                        "live_horse_wt_kg": wt_pair[0] if isinstance(wt_pair, tuple) else np.nan,
                        "live_horse_wt_change_kg": (
                            wt_pair[1] if isinstance(wt_pair, tuple) else np.nan
                        ),
                        "actual_wt_kg": act_wts_m.get(h_no, np.nan),
                        "jockey_code": jocks_m.get(h_no),
                        "trainer_code": trns_m.get(h_no),
                    }
                )

    if card_rows:
        out_df = pd.DataFrame(card_rows)
        if not jrdb_day_df.empty:
            j_sub = jrdb_day_df.copy()
            j_idx = j_sub.set_index(["race_id", "horse_no"])
            m_keys = list(
                zip(out_df["race_id"].astype(str), out_df["horse_no"].astype(int), strict=True)
            )
            for idx_r, mk in enumerate(m_keys):
                if mk not in j_idx.index:
                    continue
                j_row = j_idx.loc[mk]
                cur_hid = str(out_df.at[idx_r, "horse_id"])
                if cur_hid.startswith("h") and len(cur_hid) <= 4:
                    out_df.at[idx_r, "horse_id"] = str(j_row["horse_id"])
                for meta_c in (
                    "jockey_code",
                    "trainer_code",
                    "actual_wt_kg",
                    "distance_m",
                    "going",
                ):
                    cur_v = out_df.at[idx_r, meta_c] if meta_c in out_df.columns else None
                    if (
                        cur_v is None
                        or (isinstance(cur_v, float) and np.isnan(cur_v))
                        or str(cur_v) == ""
                    ):
                        if meta_c in j_row.index:
                            out_df.at[idx_r, meta_c] = j_row[meta_c]
            jrdb_only_cols = [
                c for c in j_sub.columns if c not in out_df.columns or c in ("race_id", "horse_no")
            ]
            out_df = out_df.merge(j_sub[jrdb_only_cols], on=["race_id", "horse_no"], how="left")
            seen_card_keys = set(m_keys)
            j_keys = list(
                zip(j_sub["race_id"].astype(str), j_sub["horse_no"].astype(int), strict=True)
            )
            missing_mask = [jk not in seen_card_keys for jk in j_keys]
            if any(missing_mask):
                out_df = pd.concat([out_df, j_sub.loc[missing_mask].copy()], ignore_index=True)
    elif not jrdb_day_df.empty:
        out_df = jrdb_day_df.copy()
    else:
        return pd.DataFrame()

    if out_df.empty:
        return out_df

    built_live = _build_live_concepts_from_frame(
        out_df,
        race_date=d_obj,
        decision=decision,
        live_going_by_race=jrdb_going_by_race,
        live_going_by_venue_surface=live_going_vs,
        posts_by_race=posts_by_race,
    )
    if built_live is not None:
        out_df = built_live
    else:
        has_live_jrdb = not jrdb_day_df.empty
        try:
            base = store_dir()
            reg = feat_reg.default_registry()
            prior_end = d_obj - pd.Timedelta(days=1)
            prior_start = date(max(2024, d_obj.year - 1), 1, 1)
            target_hids = set(out_df["horse_id"].astype(str).unique())
            for c_name in reg.concepts():
                if c_name in ("market", "field_relative") or (c_name == "jrdb" and has_live_jrdb):
                    continue
                parts_c: list[pd.DataFrame] = []
                for yr in sorted({prior_start.year, prior_end.year}):
                    cp = base / c_name / decision / f"{yr}.parquet"
                    if not cp.is_file():
                        continue
                    s_y = max(prior_start, date(yr, 1, 1))
                    e_y = min(prior_end, date(yr, 12, 31))
                    if s_y > e_y:
                        continue
                    c_avail = set(pq_pa.read_schema(cp).names)
                    c_cols = [f.name for f in reg.concept(c_name).features if f.name in c_avail]
                    if not c_cols:
                        continue
                    df_y = wrr._read(
                        cp, ["horse_id", "race_date", *c_cols], development_days(s_y, e_y)
                    )
                    df_y = df_y[df_y["horse_id"].astype(str).isin(target_hids)]
                    if not df_y.empty:
                        parts_c.append(df_y)
                if parts_c:
                    cat_c = (
                        pd.concat(parts_c, ignore_index=True)
                        .sort_values("race_date")
                        .drop_duplicates("horse_id", keep="last")
                        .drop(columns=["race_date"])
                    )
                    cat_c["horse_id"] = cat_c["horse_id"].astype(str)
                    drop_dup = [c for c in cat_c.columns if c != "horse_id" and c in out_df.columns]
                    if drop_dup:
                        cat_c = cat_c.drop(columns=drop_dup)
                    out_df = out_df.merge(cat_c, on="horse_id", how="left")

            out_df = _backfill_live_connections_by_person(
                out_df, prior_start=prior_start, prior_end=prior_end, decision=decision
            )
        except (paths.DataDirNotSet, paths.DataDirInsideRepo, OSError):
            pass

    # Update live race-day weigh-in body_weight features only on the fallback path (when
    # `built_live` ran, `body_weight.live` already computed exact priors + today's weights).
    if built_live is None and "live_horse_wt_kg" in out_df.columns:
        live_wt = pd.to_numeric(out_df["live_horse_wt_kg"], errors="coerce").to_numpy(dtype=float)
        has_wt = np.isfinite(live_wt) & (live_wt > 200.0)
        if has_wt.any():
            prev_wt = (
                pd.to_numeric(out_df["body_wt_kg"], errors="coerce").to_numpy(dtype=float)
                if "body_wt_kg" in out_df.columns
                else np.full(len(out_df), np.nan, dtype=float)
            )
            prev_dev = (
                pd.to_numeric(out_df["body_wt_dev_kg"], errors="coerce").to_numpy(dtype=float)
                if "body_wt_dev_kg" in out_df.columns
                else np.full(len(out_df), np.nan, dtype=float)
            )
            prev_z = (
                pd.to_numeric(out_df["body_wt_z"], errors="coerce").to_numpy(dtype=float)
                if "body_wt_z" in out_df.columns
                else np.full(len(out_df), np.nan, dtype=float)
            )
            live_chg = (
                pd.to_numeric(out_df["live_horse_wt_change_kg"], errors="coerce").to_numpy(
                    dtype=float
                )
                if "live_horse_wt_change_kg" in out_df.columns
                else np.full(len(out_df), np.nan, dtype=float)
            )
            normal_est = prev_wt - prev_dev
            with np.errstate(divide="ignore", invalid="ignore"):
                spread_est = np.where(
                    np.isfinite(prev_z) & (np.abs(prev_z) > 1e-4), prev_dev / prev_z, np.nan
                )
                chg_new = np.where(np.isfinite(prev_wt), live_wt - prev_wt, live_chg)
                dev_new = np.where(np.isfinite(normal_est), live_wt - normal_est, chg_new)
                z_new = np.where(
                    np.isfinite(spread_est) & (spread_est > 0.0), dev_new / spread_est, prev_z
                )
            if "body_wt_kg" not in out_df.columns:
                out_df["body_wt_kg"] = np.nan
            if "body_wt_change_kg" not in out_df.columns:
                out_df["body_wt_change_kg"] = np.nan
            if "body_wt_dev_kg" not in out_df.columns:
                out_df["body_wt_dev_kg"] = np.nan
            if "body_wt_z" not in out_df.columns:
                out_df["body_wt_z"] = np.nan
            out_df.loc[has_wt, "body_wt_kg"] = live_wt[has_wt]
            out_df.loc[has_wt, "body_wt_change_kg"] = chg_new[has_wt]
            out_df.loc[has_wt, "body_wt_dev_kg"] = dev_new[has_wt]
            out_df.loc[has_wt, "body_wt_z"] = z_new[has_wt]

    if live_weather_v and "venue" in out_df.columns:
        for w_k in ("precip_mm", "temp_c", "wind_ms"):
            out_df[f"live_weather_{w_k}"] = [
                live_weather_v.get(str(v).upper(), {}).get(
                    w_k,
                    live_weather_v.get(str(v).upper(), {}).get("precipitation_mm", np.nan)
                    if w_k == "precip_mm"
                    else np.nan,
                )
                for v in out_df["venue"]
            ]

    out_df = finalize_live_day_derived_features(
        out_df,
        race_date=d_obj,
        live_going_by_race=jrdb_going_by_race if not live_going_vs else None,
        live_going_by_venue_surface=live_going_vs or None,
    )

    if out_path is not None:
        safe_out = paths.outside_repo(Path(out_path), what="out_path")
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(safe_out, index=False)
    return out_df
