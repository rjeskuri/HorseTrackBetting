"""RED-first test suite for Plan B Live-vs-Backtest Inference Parity (#1372, epic #1185).

Pins all 5 frontier-council parity gaps and the unified `T-3` 4-pool `v3` deployment contract:
1. `DualStageLiveModel` (`0a`): serializes/reloads `elastic_condlogit`, `gbm_depth4_et`,
   `gbm_pl_depth3`, `gbm_cofinish_depth4`, `stage1_weights`, `stage2_coef`, `stage3_coef`, and
   `theta_psi`, reproducing `dual_stage_order` `(u_1, u_2, u_3, p_1, p_top2, p_top3, agree_score,
   pair_p_top2, psi)` to `1e-9`.
2. `PairFinalOddsLiveModel` (`0b`): serializes/reloads pair-drift Ridge + LightGBM + convex blend
   weight + `< q` EB `(sigma_drift, kappa_pair_oof)` + `< q` `pair_blend_alpha` for
   `BRACKET_QUINELLA` and `QUINELLA`, computing live `o_plug_pair` from `T-10` + `T-3` `odds_rows`.
3. `CrossFittedDMLModel` JSON (`#1359`): serializes/reloads `dml_model.json` and enforces causal
   orthogonal `conf_dml` via `attach_ticket_dml_confidence` — eliminating the `ev_meta_post - 1`
   stub so a high-`ev_meta_post` ticket with negative `conf_dml < 0` is strictly gated out.
4. `PlaceLiveModel` (`#1342/#1343`): scores `PLACE` from `place_gbm.txt` + `place_meta.json`
   (`offset_a + offset_b * logit(q_place) + raw_gbm`, sum-to-`k_places`) logit-blended with `0a`
   `p_top_k` via `place_blend_w`.
5. Pool-blend `alpha` orientation (`(1 - alpha) * ln_q_pool + alpha * ln_p_order`), strict
   `avail <= cutoff_utc` historical replay filtering, unified `T-3` 4-pool `v3` solver execution,
   fail-closed `require_full_parity=True`, and end-to-end `P1` batch-vs-live parity.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.bets import live_bundle_fit as lbf
from horsetrack.countries.japan.bets import playbook_live as pl
from horsetrack.countries.japan.studies import dual_stage_order as dso
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import place_money as pm
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc

UTC = timezone.utc
JST = timezone(timedelta(hours=9))


def _jst(day: date, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=JST).astimezone(UTC)


def _make_synthetic_runner_history(seed: int = 1372, n_races: int = 96) -> pd.DataFrame:
    """Create a 4-quarter synthetic runner dataset with causal signal across 3 concepts."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    quarters = ("2025Q4", "2026Q1", "2026Q2", "2026Q3")
    q_starts = {
        "2025Q4": pd.Timestamp("2025-10-04"),
        "2026Q1": pd.Timestamp("2026-01-05"),
        "2026Q2": pd.Timestamp("2026-04-04"),
        "2026Q3": pd.Timestamp("2026-07-04"),
    }
    venues = ("NAK", "HSN", "CKY")
    trainers = ("T01", "T02", "T03", "T04", "T05", "T06")

    for r_idx in range(n_races):
        q_str = quarters[min(3, (r_idx * 4) // n_races)]
        dt = q_starts[q_str] + pd.Timedelta(days=int((r_idx % (n_races // 4)) * 3))
        ven = venues[r_idx % len(venues)]
        rno = (r_idx % 12) + 1
        rid = f"jra:{dt.strftime('%Y-%m-%d')}:{ven}:{rno:02d}"
        n_run = 9
        raw_skill = rng.normal(0.0, 0.85, size=n_run)
        speed_fig = raw_skill * 0.9 + rng.normal(0.0, 0.35, size=n_run)
        workout_idx = raw_skill * 0.7 + rng.normal(0.0, 0.45, size=n_run)
        jockey_ae = raw_skill * 0.5 + rng.normal(0.0, 0.40, size=n_run)
        mkt_logit = raw_skill * 0.75 + rng.normal(0.0, 0.45, size=n_run)
        q_mkt = np.exp(mkt_logit - np.max(mkt_logit))
        q_mkt = q_mkt / np.sum(q_mkt)
        win_odds = np.clip(np.floor((0.80 / q_mkt) * 10.0) / 10.0, 1.2, 180.0)
        q_norm = (1.0 / win_odds) / np.sum(1.0 / win_odds)

        true_u = np.log(q_norm) + 0.45 * speed_fig + 0.30 * workout_idx + 0.20 * jockey_ae
        gumbel = rng.gumbel(0.0, 1.0, size=n_run)
        order = np.argsort(-(true_u + gumbel))
        finish = np.empty(n_run, dtype=int)
        for pos, runner_i in enumerate(order, 1):
            finish[runner_i] = pos

        brackets = [1, 2, 3, 4, 5, 6, 7, 8, 8]
        for i in range(n_run):
            h_no = i + 1
            q_pl = float(np.clip(3.0 * q_norm[i], 0.03, 0.92))
            rows.append(
                {
                    "quarter": q_str,
                    "race_date": dt.strftime("%Y-%m-%d"),
                    "meeting_id": f"{dt.strftime('%Y-%m-%d')}:{ven}",
                    "venue": ven,
                    "race_no": rno,
                    "race_id": rid,
                    "horse_id": f"h_{r_idx:03d}_{h_no:02d}",
                    "horse_no": h_no,
                    "bracket": brackets[i],
                    "field_size": n_run,
                    "surface": "turf" if r_idx % 2 == 0 else "dirt",
                    "race_class": "C1",
                    "race_class_raw": "3歳以上1勝クラス",
                    "weight_type": "handicap" if r_idx % 4 == 0 else "set",
                    "is_filly_only": float(r_idx % 5 == 0),
                    "q": float(q_norm[i]),
                    "ln_q": float(np.log(q_norm[i])),
                    "odds_d": float(win_odds[i]),
                    "q_place": q_pl,
                    "k_places": 3,
                    "finish": float(finish[i]),
                    "finish_pos": int(finish[i]),
                    "won": bool(finish[i] == 1),
                    "placed": float(finish[i] <= 3),
                    "starter": True,
                    "speed_fig": float(speed_fig[i]) if (r_idx + i) % 17 != 0 else np.nan,
                    "workout_idx": float(workout_idx[i]),
                    "jockey_ae": float(jockey_ae[i]),
                    "style_early_pct": float(np.clip(0.5 + 0.2 * rng.normal(), 0.05, 0.95)),
                    "draw_rel": float(i) / float(n_run - 1),
                    "trainer_code": trainers[(r_idx + i) % len(trainers)],
                    "is_debut": float(r_idx % 9 == 0),
                    "career_starts": 0.0 if r_idx % 9 == 0 else float((i % 8) + 2),
                    "win_ln_share_t10": float(np.log(q_norm[i]) - 0.04 * speed_fig[i]),
                    "win_ln_share_t3": float(np.log(q_norm[i])),
                    "intraday_prior_races": float(rno - 1),
                    "intraday_draw_bias": 0.08 if rno >= 4 else 0.0,
                    "intraday_front_bias": 0.05 if rno >= 4 else 0.0,
                    "intraday_draw_ae": 0.02 * (0.5 - float(i) / float(n_run - 1)),
                    "intraday_front_ae": 0.01,
                }
            )
    return pd.DataFrame(rows)


def _mini_dual_stage_spec() -> dict[str, Any]:
    return {
        "features_by_decision": {
            "T-3": [
                "speed_fig",
                "workout_idx",
                "jockey_ae",
                "style_early_pct",
                "draw_rel",
                "trainer_code",
                "is_debut",
                "career_starts",
                "win_ln_share_t10",
                "win_ln_share_t3",
            ]
        },
        "late_features": ["win_ln_share_t3"],
        "late_multiplier": 5.0,
        "ridge_grid": [50.0, 500.0],
        "rounds_grid": [0, 15, 30],
        "inner_splits": 2,
        "embargo_days": 3,
        "pl_stage_weights": [0.5, 0.25],
        "gbm_configs": dso.DEFAULT_GBM_CONFIGS,
    }


def test_dual_stage_live_model_roundtrip_and_exact_0a_parity(tmp_path: Path) -> None:
    df = _make_synthetic_runner_history(seed=1372, n_races=80)
    train_df = df[df["quarter"] < "2026Q3"].reset_index(drop=True)
    test_rid = str(df[df["quarter"] == "2026Q3"]["race_id"].iloc[0])
    test_race = df[df["race_id"] == test_rid].reset_index(drop=True)

    model = lbf.DualStageLiveModel.fit(
        train_df,
        decision="T-3",
        spec=_mini_dual_stage_spec(),
    )
    out_dir = tmp_path / "dual_stage_live"
    model.save(out_dir)
    reloaded = lbf.DualStageLiveModel.load(out_dir)

    scored_mem = model.score_race(test_race)
    scored_disk = reloaded.score_race(test_race)

    for key in ("u_1", "u_2", "u_3", "p_1", "p_top2", "p_top3", "agree_score"):
        np.testing.assert_allclose(scored_disk[key], scored_mem[key], atol=1e-9)
    np.testing.assert_allclose(scored_disk["psi"], scored_mem["psi"], atol=1e-9)

    assert float(np.sum(scored_disk["p_1"])) == pytest.approx(1.0, abs=1e-9)
    assert float(np.sum(scored_disk["p_top2"])) == pytest.approx(2.0, abs=1e-8)
    assert float(np.sum(scored_disk["p_top3"])) == pytest.approx(3.0, abs=1e-8)
    assert sum(scored_disk["pair_p_top2"].values()) == pytest.approx(1.0, abs=1e-8)
    assert np.any(np.abs(scored_disk["agree_score"]) > 1e-6)

    # Direct match against dual_stage_order._race_dual_probs_arrays
    p1_ref, p2_ref, p3_ref, ii, ij, pp2_ref, _ = dso._race_dual_probs_arrays(
        scored_disk["u_1"], scored_disk["u_2"], scored_disk["u_3"], scored_disk["psi"]
    )
    np.testing.assert_allclose(scored_disk["p_1"], p1_ref, atol=1e-11)
    np.testing.assert_allclose(scored_disk["p_top2"], p2_ref, atol=1e-11)
    np.testing.assert_allclose(scored_disk["p_top3"], p3_ref, atol=1e-11)
    hnos = test_race["horse_no"].to_numpy(int)
    for k_i in range(len(ii)):
        a, b = sorted((int(hnos[ii[k_i]]), int(hnos[ij[k_i]])))
        assert scored_disk["pair_p_top2"][f"{a},{b}"] == pytest.approx(
            float(pp2_ref[k_i]), abs=1e-11
        )


def test_pair_final_odds_live_model_roundtrip_and_exact_0b_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    rows: list[dict[str, Any]] = []
    quarters = ("2026Q1", "2026Q2", "2026Q3")
    base_dt = pd.Timestamp("2026-01-10")
    for r_i in range(45):
        q_str = quarters[r_i // 15]
        dt = base_dt + pd.Timedelta(days=r_i * 5)
        rid = f"jra:{dt.strftime('%Y-%m-%d')}:NAK:{(r_i % 12) + 1:02d}"
        for pool, combs in (
            ("BRACKET_QUINELLA", [f"{a},{b}" for a, b in combinations(range(1, 9), 2)]),
            ("QUINELLA", [f"{a},{b}" for a, b in combinations(range(1, 10), 2)]),
        ):
            logits = rng.normal(-3.2, 0.8, size=len(combs))
            q_d = np.exp(logits - np.max(logits))
            q_d = q_d / np.sum(q_d)
            odds_d = np.clip(np.floor((0.775 / q_d) * 10.0) / 10.0, 1.5, 400.0)
            ln_qd = np.log((1.0 / odds_d) / np.sum(1.0 / odds_d))
            d_pre = rng.normal(0.0, 0.15, size=len(combs))
            arb = rng.normal(0.0, 0.20, size=len(combs))
            # True closing drift reverts 30% of arb + 25% momentum
            drift_true = -0.30 * arb + 0.25 * d_pre + rng.normal(0.0, 0.08, size=len(combs))
            q_fin = np.exp(ln_qd + drift_true - np.max(ln_qd + drift_true))
            q_fin = q_fin / np.sum(q_fin)
            f_odds = np.clip(np.floor((0.775 / q_fin) * 10.0) / 10.0, 1.5, 400.0)
            win_idx = int(rng.choice(len(combs), p=q_fin))
            for idx_c, ck in enumerate(combs):
                rows.append(
                    {
                        "quarter": q_str,
                        "race_date": dt.strftime("%Y-%m-%d"),
                        "race_id": rid,
                        "venue": "NAK",
                        "race_no": (r_i % 12) + 1,
                        "pool": pool,
                        "ticket_key": ck,
                        "odds_d": float(odds_d[idx_c]),
                        "ln_q_d": float(ln_qd[idx_c]),
                        "delta_ln_q_t10_t3": float(d_pre[idx_c]),
                        "ln_q_harville_win_d": float(ln_qd[idx_c] - arb[idx_c]),
                        "ln_q_quin_agg_d": float(ln_qd[idx_c] - 0.5 * arb[idx_c]),
                        "ln_q_final": float(np.log(q_fin[idx_c])),
                        "final_odds": float(f_odds[idx_c]),
                        "payout_rate_race": 0.775,
                        "weight_type": "set",
                        "is_filly_only": 0.0,
                        "field_size": 9,
                        "hit": bool(idx_c == win_idx),
                        "starter": True,
                        "refunded": False,
                        "q_pool_d": float(np.exp(ln_qd[idx_c])),
                        "p_order_0a": float(q_fin[idx_c]),
                    }
                )
    hist_df = pd.DataFrame(rows)
    train_p = hist_df[hist_df["quarter"] < "2026Q3"].reset_index(drop=True)
    test_rid = str(hist_df[hist_df["quarter"] == "2026Q3"]["race_id"].iloc[0])
    test_qn = hist_df[(hist_df["race_id"] == test_rid) & (hist_df["pool"] == "QUINELLA")].copy()

    pfo_live = lbf.PairFinalOddsLiveModel.fit(
        train_p,
        decision="T-3",
        ridge_grid=(10.0, 100.0),
        rounds_grid=(15, 30),
        inner_splits=2,
        embargo_days=3,
    )
    save_dir = tmp_path / "pair_final_odds_live"
    pfo_live.save(save_dir)
    reloaded = lbf.PairFinalOddsLiveModel.load(save_dir)

    pred_mem = pfo_live.predict_pool_frame(test_qn, pool="QUINELLA")
    pred_disk = reloaded.predict_pool_frame(test_qn, pool="QUINELLA")

    for col in ("ln_q_hat_final", "o_plug_pair", "sigma_drift", "kappa_pair_oof"):
        np.testing.assert_allclose(pred_disk[col], pred_mem[col], atol=1e-9)
    assert float(np.sum(np.exp(pred_disk["ln_q_hat_final"]))) == pytest.approx(1.0, abs=1e-9)
    expected_plug = pfo.plugged_pair_odds(np.exp(pred_disk["ln_q_hat_final"]), 0.775)
    np.testing.assert_allclose(pred_disk["o_plug_pair"], expected_plug, atol=1e-9)
    assert np.all(pred_disk["sigma_drift"] > 0.0)
    assert np.all(pred_disk["kappa_pair_oof"] > 0.5)


def test_dml_live_model_json_roundtrip_and_never_uses_ev_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_root))

    df = _make_synthetic_runner_history(seed=77, n_races=72)
    concepts = {
        "speed": ["speed_fig"],
        "workouts": ["workout_idx"],
        "connections": ["jockey_ae"],
    }
    dml = ecd.fit_cross_fitted_dml_oof(
        df,
        quarter="2026Q3",
        concept_columns=concepts,
        embargo_days=3,
    )
    dml_path = tmp_path / "dml_model.json"
    lbf.save_dml_model_json(dml, dml_path)
    reloaded = lbf.load_dml_model_json(dml_path)

    test_sub = df[df["quarter"] == "2026Q3"].reset_index(drop=True)
    np.testing.assert_allclose(
        reloaded.score_runners(test_sub), dml.score_runners(test_sub), atol=1e-10
    )

    # Fit a full parity bundle on < 2026Q3 and verify negative conf_dml blocks a high-EV overlay!
    bundle_dir = lbf.fit_live_parity_bundle_from_frames(
        bundle_dir=data_root / "features" / "japan" / "models" / "live" / "parity-dml-gate",
        runner_train_by_decision={"T-3": df[df["quarter"] < "2026Q3"].reset_index(drop=True)},
        pair_train_by_decision={},
        meta_candidates_by_decision={},
        concept_columns=concepts,
        dual_stage_spec=_mini_dual_stage_spec(),
        unified_t3=True,
        require_full_parity=True,
    )
    # Override WIN meta-calibrator intercept to 1.38 so ev_meta_post > 1.35 for every horse
    mc_path = bundle_dir / "T-3" / "regime_meta_calibrator.json"
    mc_obj = json.loads(mc_path.read_text(encoding="utf-8"))
    p_dim = len(mc_obj["WIN"]["theta"])
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    theta_high = [0.0] * p_dim
    for b_i in range(len(rmc.ODDS_BANDS)):
        theta_high[b_i * stride] = 1.38
        theta_high[b_i * stride + 1] = 0.50
    mc_obj["WIN"]["theta"] = theta_high
    mc_obj["WIN"]["fitted"] = True
    mc_path.write_text(json.dumps(mc_obj, indent=2) + "\n", encoding="utf-8")

    bundle = pl.load_playbook_bundle(bundle_dir)
    race_day = date(2026, 7, 4)
    rid = "jra:2026-07-04:NAK:01"
    post = _jst(race_day, 10, 5)
    t3_ts = (post - timedelta(seconds=185)).isoformat()

    # Make horse 1 have terrible orthogonal features (negative conf_dml) while all others have
    # tiny odds / zero edge, so ONLY horse 1 has high ev_meta_post = 1.38 — yet conf_dml < 0!
    r_feats = test_sub[test_sub["race_id"] == str(test_sub["race_id"].iloc[0])].copy()
    r_feats["race_id"] = rid
    r_feats = r_feats.sort_values("horse_no").reset_index(drop=True)
    r_feats.loc[:, "speed_fig"] = 2.5
    r_feats.loc[:, "workout_idx"] = 2.5
    r_feats.loc[:, "jockey_ae"] = 2.5
    r_feats.loc[0, "speed_fig"] = -6.0
    r_feats.loc[0, "workout_idx"] = -6.0
    r_feats.loc[0, "jockey_ae"] = -6.0

    # Verify reloaded DML actually scores horse 1 strictly negative
    r_check = r_feats.copy()
    r_check["ln_q"] = np.log(1.0 / 9.0)
    dml_scores = reloaded.score_runners(r_check)
    assert float(dml_scores[0]) < -0.1

    odds_rows = [
        {
            "snapshot_utc": t3_ts,
            "fetched_utc": t3_ts,
            "source_update_utc": t3_ts,
            "race_id": rid,
            "pool": "WIN",
            "combination": str(int(row["horse_no"])),
            "odds": 9.0,
            "status_raw": "10時00分現在",
        }
        for _, row in r_feats.iterrows()
    ]
    slips = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=odds_rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_features=r_feats,
    )
    # Horse 1 MUST NOT be bet despite ev_meta_post = 1.38 because true conf_dml < 0!
    assert all(s["combination"] != "1" for s in slips)


def test_place_live_model_uses_board_anchored_place_gbm_and_0a_topk_blend(tmp_path: Path) -> None:
    df = _make_synthetic_runner_history(seed=303, n_races=72)
    train_df = df[df["quarter"] < "2026Q3"].reset_index(drop=True)
    test_rid = str(df[df["quarter"] == "2026Q3"]["race_id"].iloc[0])
    test_race = df[df["race_id"] == test_rid].sort_values("horse_no").reset_index(drop=True)

    pl_live = lbf.PlaceLiveModel.fit(
        train_df,
        features=["speed_fig", "workout_idx", "jockey_ae", "style_early_pct", "draw_rel"],
        rounds_grid=(15, 30),
        inner_splits=2,
        embargo_days=3,
        place_blend_w=0.70,
    )
    p_dir = tmp_path / "place_live"
    pl_live.save(p_dir)
    reloaded = lbf.PlaceLiveModel.load(p_dir)

    q_pl = test_race["q_place"].to_numpy(float)
    p_ord = np.full(len(test_race), 3.0 / len(test_race), dtype=float)
    p_mem = pl_live.predict_race(test_race, q_place=q_pl, p_top_k_0a=p_ord, k_places=3)
    p_disk = reloaded.predict_race(test_race, q_place=q_pl, p_top_k_0a=p_ord, k_places=3)

    np.testing.assert_allclose(p_disk, p_mem, atol=1e-9)
    assert float(np.sum(p_disk)) == pytest.approx(3.0, abs=1e-6)
    # Must differ from naive linear blend 0.5 * p_ord + 0.5 * q_pl
    naive = 0.5 * p_ord + 0.5 * q_pl
    assert float(np.max(np.abs(p_disk - naive))) > 1e-3


def test_pool_blend_alpha_orientation_and_strict_avail_le_cutoff_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Pool-blend alpha orientation: (1 - alpha) * ln_q_pool + alpha * ln_p_order
    p_ord = {"1,2": 0.50, "1,3": 0.30, "2,3": 0.20}
    odds_map = {"1,2": 10.0, "1,3": 5.0, "2,3": 2.0}  # q_pool = [0.125, 0.25, 0.625]

    b_zero = pl._blend_single_winner_probs(p_ord, odds_map, alpha=0.0)
    b_one = pl._blend_single_winner_probs(p_ord, odds_map, alpha=1.0)
    b_mid = pl._blend_single_winner_probs(p_ord, odds_map, alpha=0.75)

    assert b_zero["1,2"][0] == pytest.approx(0.125, abs=1e-10)
    assert b_one["1,2"][0] == pytest.approx(0.50, abs=1e-10)
    assert b_zero["1,2"][0] < b_mid["1,2"][0] < b_one["1,2"][0]

    # 2) Strict historical replay: row with source_update_utc <= cutoff_utc MUST be rejected
    #    when fetched_utc > cutoff_utc under strict_cutoff_avail=True!
    rid = "jra:2026-12-12:NAK:01"
    post = _jst(date(2026, 12, 12), 10, 5)
    cutoff = post - timedelta(seconds=180)
    early_ts = (cutoff - timedelta(seconds=20)).isoformat()
    late_fetch_ts = (cutoff + timedelta(seconds=45)).isoformat()

    odds_rows = [
        {
            "snapshot_utc": early_ts,
            "fetched_utc": early_ts,
            "source_update_utc": early_ts,
            "race_id": rid,
            "pool": "WIN",
            "combination": "1",
            "odds": 4.2,
            "status_raw": "10時00分現在",
        },
        {
            "snapshot_utc": late_fetch_ts,
            "fetched_utc": late_fetch_ts,
            "source_update_utc": (cutoff - timedelta(seconds=5)).isoformat(),
            "race_id": rid,
            "pool": "WIN",
            "combination": "1",
            "odds": 99.9,  # Leaked post-cutoff fetch!
            "status_raw": "10時02分現在",
        },
    ]
    boards_strict, _, _ = pl._extract_live_boards(
        odds_rows,
        race_id=rid,
        as_of_utc=post,
        cutoff_utc=cutoff,
        max_board_age_s=300.0,
        strict_cutoff_avail=True,
    )
    assert boards_strict["WIN"]["1"][0] == pytest.approx(4.2)


def test_unified_t3_4pool_executable_clock_and_v3_fail_closed_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_root))

    df = _make_synthetic_runner_history(seed=515, n_races=72)
    train_df = df[df["quarter"] < "2026Q3"].reset_index(drop=True)
    test_race = (
        df[df["race_id"] == str(df[df["quarter"] == "2026Q3"]["race_id"].iloc[0])]
        .sort_values("horse_no")
        .reset_index(drop=True)
    )

    bundle_dir = lbf.fit_live_parity_bundle_from_frames(
        bundle_dir=data_root / "features" / "japan" / "models" / "live" / "2026-12-12-playbook",
        runner_train_by_decision={"T-3": train_df},
        pair_train_by_decision={},
        meta_candidates_by_decision={},
        concept_columns={
            "speed": ["speed_fig"],
            "workouts": ["workout_idx"],
            "connections": ["jockey_ae"],
        },
        dual_stage_spec=_mini_dual_stage_spec(),
        unified_t3=True,
        require_full_parity=True,
        max_win_dutch=1,
        max_waku_dutch=2,
        risk_scale_yen=200_000.0,
        kappa_by_pool={
            "WIN": 0.45,
            "PLACE": 0.55,
            "BRACKET_QUINELLA": 0.35,
            "QUINELLA": 0.65,
        },
    )
    # Give positive meta-calibrator intercepts across all 4 pools so overlays trigger cleanly
    mc_path = bundle_dir / "T-3" / "regime_meta_calibrator.json"
    mc_obj = json.loads(mc_path.read_text(encoding="utf-8"))
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    for p_name in ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"):
        p_dim = len(mc_obj[p_name]["theta"])
        th = [0.0] * p_dim
        for b_i in range(len(rmc.ODDS_BANDS)):
            th[b_i * stride] = 1.05
            th[b_i * stride + 1] = 0.85
        mc_obj[p_name]["theta"] = th
        mc_obj[p_name]["fitted"] = True
    mc_path.write_text(json.dumps(mc_obj, indent=2) + "\n", encoding="utf-8")

    bundle = pl.load_playbook_bundle(bundle_dir)
    assert tuple(bundle.live_spec["two_pass_clock"]["T-3"]) == (
        "WIN",
        "PLACE",
        "BRACKET_QUINELLA",
        "QUINELLA",
    )
    assert "BET" not in bundle.live_spec["two_pass_clock"]

    race_day = date(2026, 12, 12)
    rid = "jra:2026-12-12:NAK:01"
    post = _jst(race_day, 10, 5)
    ts_t10 = (post - timedelta(seconds=610)).isoformat()
    ts_t3 = (post - timedelta(seconds=185)).isoformat()

    r_feats = test_race.copy()
    r_feats["race_id"] = rid
    # Strong positive orthogonal signal on runners 1 & 2
    r_feats.loc[0, ["speed_fig", "workout_idx", "jockey_ae"]] = 2.8
    r_feats.loc[1, ["speed_fig", "workout_idx", "jockey_ae"]] = 2.4

    odds_rows: list[dict[str, Any]] = []
    for ts_iso, mult in ((ts_t10, 1.05), (ts_t3, 1.00)):
        for h_i in range(1, 10):
            w_o = (4.8 if h_i in (1, 2) else 14.0 + h_i * 3.0) * mult
            odds_rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "WIN",
                    "combination": str(h_i),
                    "odds": round(w_o, 1),
                    "status_raw": "10時00分現在",
                }
            )
            odds_rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "PLACE",
                    "combination": str(h_i),
                    "odds": 2.2 if h_i in (1, 2) else 3.8,
                    "odds_hi": 2.9 if h_i in (1, 2) else 5.2,
                    "status_raw": "10時00分現在",
                }
            )
        for a, b in combinations(range(1, 9), 2):
            odds_rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "BRACKET_QUINELLA",
                    "combination": f"{a},{b}",
                    "odds": 14.0 if (a, b) in ((1, 2), (1, 3)) else 40.0,
                    "status_raw": "10時00分現在",
                }
            )
        for a, b in combinations(range(1, 10), 2):
            odds_rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "QUINELLA",
                    "combination": f"{a},{b}",
                    "odds": 16.0 if (a, b) == (1, 2) else 50.0,
                    "status_raw": "10時00分現在",
                }
            )

    # Fail closed if runner_features is omitted when require_full_parity=True
    with pytest.raises(ValueError, match="runner_features"):
        pl.score_live_race(
            rid,
            post_utc=post,
            odds_rows=odds_rows,
            bundle=bundle,
            pass_horizon="T-3",
            as_of_utc=post - timedelta(seconds=180),
        )

    slips = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=odds_rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_features=r_feats,
    )
    assert len(slips) >= 2
    win_slips = [s for s in slips if s["pool"] == "WIN"]
    assert len(win_slips) <= 1  # max_win_dutch = 1 enforced!
    for s in slips:
        assert s["pool"] in {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}
        assert 100 <= int(s["stake_yen"]) <= 10_000
        assert int(s["stake_yen"]) % 100 == 0
        assert float(s["conf_dml"]) > 0.0


def test_p1_end_to_end_backtest_vs_live_candidate_and_stake_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 acceptance test: scoring a test race through batch `build_parity_race_candidates` vs
    live `score_live_race` produces identical 4-pool candidates (`1e-6`) and 100% identical
    `(pool, ticket_key, stake_yen)` slips."""
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_root))

    df = _make_synthetic_runner_history(seed=909, n_races=72)
    train_df = df[df["quarter"] < "2026Q3"].reset_index(drop=True)
    eval_rid = str(df[df["quarter"] == "2026Q3"]["race_id"].iloc[0])
    eval_race = df[df["race_id"] == eval_rid].sort_values("horse_no").reset_index(drop=True)
    eval_race.loc[0, ["speed_fig", "workout_idx", "jockey_ae"]] = 2.6
    eval_race.loc[1, ["speed_fig", "workout_idx", "jockey_ae"]] = 2.1

    bundle_dir = lbf.fit_live_parity_bundle_from_frames(
        bundle_dir=data_root / "features" / "japan" / "models" / "live" / "p1-parity-bundle",
        runner_train_by_decision={"T-3": train_df},
        pair_train_by_decision={},
        meta_candidates_by_decision={},
        concept_columns={
            "speed": ["speed_fig"],
            "workouts": ["workout_idx"],
            "connections": ["jockey_ae"],
        },
        dual_stage_spec=_mini_dual_stage_spec(),
        unified_t3=True,
        require_full_parity=True,
    )
    mc_path = bundle_dir / "T-3" / "regime_meta_calibrator.json"
    mc_obj = json.loads(mc_path.read_text(encoding="utf-8"))
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    for p_name in ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"):
        p_dim = len(mc_obj[p_name]["theta"])
        th = [0.0] * p_dim
        for b_i in range(len(rmc.ODDS_BANDS)):
            th[b_i * stride] = 1.04
            th[b_i * stride + 1] = 0.85
        mc_obj[p_name]["theta"] = th
        mc_obj[p_name]["fitted"] = True
    mc_path.write_text(json.dumps(mc_obj, indent=2) + "\n", encoding="utf-8")

    bundle = pl.load_playbook_bundle(bundle_dir)
    r_day = date.fromisoformat(str(eval_race["race_date"].iloc[0]))
    post = _jst(r_day, 11, 10)
    ts_t3 = (post - timedelta(seconds=182)).isoformat()

    odds_rows: list[dict[str, Any]] = []
    for _, r_row in eval_race.iterrows():
        h_no = int(r_row["horse_no"])
        odds_rows.append(
            {
                "snapshot_utc": ts_t3,
                "fetched_utc": ts_t3,
                "source_update_utc": ts_t3,
                "race_id": eval_rid,
                "pool": "WIN",
                "combination": str(h_no),
                "odds": float(r_row["odds_d"]),
                "status_raw": "11時06分現在",
            }
        )
        odds_rows.append(
            {
                "snapshot_utc": ts_t3,
                "fetched_utc": ts_t3,
                "source_update_utc": ts_t3,
                "race_id": eval_rid,
                "pool": "PLACE",
                "combination": str(h_no),
                "odds": 2.1 if h_no in (1, 2) else 4.2,
                "odds_hi": 2.8 if h_no in (1, 2) else 5.8,
                "status_raw": "11時06分現在",
            }
        )
    for a, b in combinations(range(1, 9), 2):
        odds_rows.append(
            {
                "snapshot_utc": ts_t3,
                "fetched_utc": ts_t3,
                "source_update_utc": ts_t3,
                "race_id": eval_rid,
                "pool": "BRACKET_QUINELLA",
                "combination": f"{a},{b}",
                "odds": 13.5 if (a, b) == (1, 2) else 42.0,
                "status_raw": "11時06分現在",
            }
        )
    for a, b in combinations(range(1, 10), 2):
        odds_rows.append(
            {
                "snapshot_utc": ts_t3,
                "fetched_utc": ts_t3,
                "source_update_utc": ts_t3,
                "race_id": eval_rid,
                "pool": "QUINELLA",
                "combination": f"{a},{b}",
                "odds": 15.5 if (a, b) == (1, 2) else 48.0,
                "status_raw": "11時06分現在",
            }
        )

    cands_bt, bt_slips = lbf.evaluate_race_parity_reference(
        eval_rid,
        post_utc=post,
        odds_rows=odds_rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_features=eval_race,
    )
    live_slips, cands_live = pl.score_live_race(
        eval_rid,
        post_utc=post,
        odds_rows=odds_rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_features=eval_race,
        return_candidates=True,
    )

    merged = cands_bt.merge(
        cands_live, on=["pool", "ticket_key"], suffixes=("_bt", "_live"), validate="one_to_one"
    )
    assert len(merged) == len(cands_bt)
    assert float(np.max(np.abs(merged["ev_raw_live"] - merged["ev_raw_bt"]))) < 1e-6
    assert float(np.max(np.abs(merged["ev_meta_post_live"] - merged["ev_meta_post_bt"]))) < 1e-6
    assert float(np.max(np.abs(merged["conf_dml_live"] - merged["conf_dml_bt"]))) < 1e-6

    bt_keys = [(s["pool"], s["ticket_key"], int(s["stake_yen"])) for s in bt_slips]
    lv_keys = [(s["pool"], s["ticket_key"], int(s["stake_yen"])) for s in live_slips]
    assert lv_keys == bt_keys
    assert len(lv_keys) >= 1
    # Silence unused-import warning on pm while keeping Place helpers covered
    assert pm.MIN_FLOOR_ODDS >= 1.0
