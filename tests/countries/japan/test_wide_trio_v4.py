"""Tests for `wide_trio_v4`: 0a + #1342 Place-anchored Wide (`QUINELLA_PLACE`) & Trio (`TRIO`)
upgrades, 0b-style closing-odds drift, 7-pool `Sigma_race` covariance & co-placer own-stake
dilution settlement, and `¥40,000` bankroll-constrained concave-Kelly scaling (#1372)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3
from horsetrack.countries.japan.studies import wide_trio_v4 as wtv4


def test_upgraded_top3_tensor_wide_and_trio_marginals() -> None:
    """`upgraded_top3_wide_and_trio_probs` incorporates Place-model residual `eta` and 3-way
    pairwise synergy `psi_3_scale`, returning exact `TRIO` probabilities summing to 1.0 and
    `QUINELLA_PLACE` (`WIDE`) pair probabilities summing to 3.0."""
    u1 = np.array([1.1, 0.7, 0.3, -0.2, -0.8, -1.1])
    u2 = np.array([0.9, 0.8, 0.4, -0.1, -0.9, -1.1])
    u3 = np.array([0.7, 0.6, 0.5, 0.1, -0.8, -1.1])
    # Horse 3 (index 3) is a strong 3rd-place clinger according to dedicated Place model
    p_place = np.array([0.65, 0.58, 0.52, 0.62, 0.35, 0.28])
    psi = np.zeros((6, 6), dtype=float)
    psi[0, 3] = psi[3, 0] = 0.35
    psi[1, 3] = psi[3, 1] = 0.25

    base = wtv4.upgraded_top3_wide_and_trio_probs(
        u1, u2, u3, psi, p_place=p_place, place_eta=0.0, psi_3_scale=0.0
    )
    upg = wtv4.upgraded_top3_wide_and_trio_probs(
        u1, u2, u3, psi, p_place=p_place, place_eta=0.65, psi_3_scale=0.50
    )

    assert np.isclose(float(np.sum(list(base["trio"].values()))), 1.0, atol=1e-10)
    assert np.isclose(float(np.sum(list(upg["trio"].values()))), 1.0, atol=1e-10)
    assert np.isclose(float(np.sum(list(base["wide"].values()))), 3.0, atol=1e-10)
    assert np.isclose(float(np.sum(list(upg["wide"].values()))), 3.0, atol=1e-10)
    # Positive Place residual + synergy on runner index 3 increases Trio(0, 1, 3) and Wide(0, 3)
    assert upg["trio"][(0, 1, 3)] > base["trio"][(0, 1, 3)]
    assert upg["wide"][(0, 3)] > base["wide"][(0, 3)]


def test_wide_expected_dividend_and_range_anchor() -> None:
    """`price_wide_race_0a` recovers JRA co-placer expected dividends weighted by 0a+Place
    conditional 3rd-finisher probabilities and computes range-aware `q_pool` summing to 3.0."""
    u1 = np.array([1.2, 0.6, 0.1, -0.5, -1.4])
    u2 = np.array([1.0, 0.7, 0.2, -0.5, -1.4])
    u3 = np.array([0.9, 0.6, 0.3, -0.4, -1.4])
    psi = np.zeros((5, 5), dtype=float)
    hnos = [1, 2, 3, 4, 5]

    combos = []
    lo_list = []
    hi_list = []
    strengths = np.exp(u1)
    for i in range(5):
        for j in range(i + 1, 5):
            combos.append(f"{hnos[i]},{hnos[j]}")
            base_o = max(1.2, round(12.0 / (strengths[i] * strengths[j]) ** 0.45, 1))
            lo_list.append(base_o)
            hi_list.append(round(base_o * 1.45 + 0.4, 1))

    priced = wtv4.price_wide_race_0a(
        combinations=combos,
        odds_lo=np.asarray(lo_list, dtype=float),
        odds_hi=np.asarray(hi_list, dtype=float),
        u1=u1,
        u2=u2,
        u3=u3,
        psi=psi,
        horse_nos=hnos,
        payout_rate=0.775,
    )
    assert len(priced) == 10
    assert np.isclose(float(priced["q_pool_wide"].sum()), 3.0, atol=1e-4)
    assert np.all(priced["exp_odds_struct"] >= priced["odds_lo"] * 0.85)
    assert np.all(np.isfinite(priced["sd_cond_odds"]))


def test_band_specific_blend_and_closing_drift_oof() -> None:
    """`fit_band_blend_alphas_oof` and `fit_exotic_drift_ridge_oof` fit strictly `< target_quarter`
    with 7-day embargo (zero target-quarter leakage)."""
    rng = np.random.default_rng(1372)
    rows = []
    for q_name, d_str in (
        ("2025Q4", "2025-11-15"),
        ("2026Q1", "2026-02-15"),
        ("2026Q2", "2026-05-16"),
    ):
        for r_i in range(25):
            rid = f"jra:{d_str}:TOK:{r_i + 1:02d}"
            p_true = rng.dirichlet(np.ones(10))
            q_mkt = rng.dirichlet(np.ones(10) * 1.5)
            winner = int(rng.choice(10, p=p_true))
            for c_i in range(10):
                ln_qd = float(np.log(max(q_mkt[c_i], 1e-6)))
                mom = float(rng.normal(0.0, 0.15))
                xp_gap = float(np.log(max(p_true[c_i], 1e-6)) - ln_qd)
                # True closing share moves toward cross-pool signal + momentum
                ln_qfin = ln_qd + 0.35 * mom + 0.25 * xp_gap + float(rng.normal(0.0, 0.03))
                rows.append(
                    {
                        "quarter": q_name,
                        "race_date": d_str,
                        "race_id": rid,
                        "ticket_key": f"1,{c_i + 2},12",
                        "pool": "TRIO",
                        "odds_d": round(0.75 / max(q_mkt[c_i], 1e-3), 1),
                        "q_pool": float(q_mkt[c_i]),
                        "p_order": float(p_true[c_i]),
                        "ln_q_d": ln_qd,
                        "delta_ln_q_t10_t3": mom,
                        "xp_gap_d": xp_gap,
                        "field_size": 14.0,
                        "ln_q_final": ln_qfin,
                        "hit": bool(c_i == winner),
                    }
                )
    df = pd.DataFrame(rows)
    alphas_q2 = wtv4.fit_band_blend_alphas_oof(
        df, target_quarter="2026Q2", pool="TRIO", target_sum=1.0, embargo_days=7
    )
    # Perturbing 2026Q2 outcomes must NOT alter 2026Q2 alphas or drift coefficients
    df_pert = df.copy()
    m_q2 = df_pert["quarter"] == "2026Q2"
    df_pert.loc[m_q2, "hit"] = ~df_pert.loc[m_q2, "hit"]
    df_pert.loc[m_q2, "ln_q_final"] = -9.0
    alphas_q2_pert = wtv4.fit_band_blend_alphas_oof(
        df_pert, target_quarter="2026Q2", pool="TRIO", target_sum=1.0, embargo_days=7
    )
    assert alphas_q2 == alphas_q2_pert

    pred_orig = wtv4.predict_exotic_drift_oof(
        df, target_quarter="2026Q2", pool="TRIO", embargo_days=7
    )
    pred_pert = wtv4.predict_exotic_drift_oof(
        df_pert, target_quarter="2026Q2", pool="TRIO", embargo_days=7
    )
    assert np.allclose(pred_orig[m_q2], pred_pert[m_q2], atol=1e-12)


def test_seven_pool_covariance_and_wide_dilution_settlement() -> None:
    """7-pool `Sigma_race` handles `QUINELLA_PLACE` (`WIDE`) alongside `WIN`, `PLACE`, `QUINELLA`,
    `BRACKET_QUINELLA`, `FORECAST`, `TRIO`, and `settle_dynamic_tickets_v4` dilutes 3-winner
    `QUINELLA_PLACE` payouts monotonically in own stake."""
    card = ds3.DualStageOrderingCard(
        u1=np.array([1.0, 0.5, 0.1, -0.6, -1.0]),
        u2=np.array([0.9, 0.6, 0.1, -0.6, -1.0]),
        u3=np.array([0.8, 0.5, 0.2, -0.5, -1.0]),
        psi=np.zeros((5, 5), dtype=float),
        horse_ids=("h1", "h2", "h3", "h4", "h5"),
        horse_nos=np.array([1, 2, 3, 4, 5]),
        brackets=np.array([1, 2, 3, 4, 5]),
        k_places=3,
    )
    tickets = pd.DataFrame(
        {
            "pool": ["WIN", "PLACE", "QUINELLA_PLACE", "QUINELLA", "TRIO"],
            "ticket_key": ["h1", "h1", "1,2", "1,2", "1,2,3"],
            "sd_ticket": [2.2, 1.1, 2.0, 3.8, 6.5],
            "horse_ids": ["h1", "h1", "h1|h2", "h1|h2", "h1|h2|h3"],
        }
    )
    cov, corr = wtv4.seven_pool_ticket_covariance_race(tickets, ord_card=card)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals >= -1e-9)
    # WIDE(1,2) positively correlates with QUINELLA(1,2), PLACE(h1), and TRIO(1,2,3)
    assert corr[2, 3] > 0.25
    assert corr[2, 1] > 0.25
    assert corr[2, 4] > 0.25

    settle_df = pd.DataFrame(
        {
            "race_id": ["r1", "r1"],
            "pool": ["QUINELLA_PLACE", "QUINELLA_PLACE"],
            "ticket_key": ["1,2", "1,3"],
            "stake_yen": [5_000.0, 3_000.0],
            "hit": [True, True],
            "dividend_yen": [450.0, 620.0],
            "pool_total_yen": [50_000_000.0, 50_000_000.0],
            "payout_rate_race": [0.775, 0.775],
            "starter": [True, True],
            "refunded": [False, False],
        }
    )
    small_df = settle_df.copy()
    small_df["stake_yen"] = [100.0, 100.0]
    g_small = wtv4.settle_dynamic_tickets_v4(small_df) / small_df["stake_yen"].to_numpy()
    g_large = wtv4.settle_dynamic_tickets_v4(settle_df) / settle_df["stake_yen"].to_numpy()
    assert np.all(g_large <= g_small + 1e-9)
    assert np.all(g_large > 0.0)


def test_solve_40k_bankroll_scaling_parameters() -> None:
    """`derive_bankroll_scaled_params` scales `(tau, max_stake_yen)` proportionally on the ¥100
    grid to satisfy a target peak intraday funding budget (e.g. ¥40,000)."""
    scaled = wtv4.derive_bankroll_scaled_params(
        deposit_yen=40_000,
        ref_tau_yen=200_000.0,
        ref_max_stake_yen=10_000,
        ref_funding_quantile_yen=83_429.0,
    )
    assert 60_000.0 <= scaled["tau_yen"] <= 110_000.0
    assert 3_000 <= scaled["max_stake_yen"] <= 5_500
    assert scaled["max_stake_yen"] % 100 == 0


def test_playbook_live_respects_bundle_trim_mode_and_40k_stake_cap(tmp_path: Path) -> None:
    """`playbook_live.score_live_race` defaults `max_stake_yen` from `bundle.live_spec` (e.g.
    `¥4,000`) when not overridden and applies `trim_mode='domain_structural'` before solving
    stakes so trimmed cells reallocate cleanly to active sibling pools."""
    import json
    from datetime import datetime, timedelta, timezone
    from itertools import combinations

    from horsetrack.countries.japan.bets import playbook_live as pl
    from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
    from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "T-3").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "BET").mkdir(parents=True, exist_ok=True)

    cont_cols = (
        "flow_align",
        "agree_score",
        "payout_rate_boost",
        "intraday_draw_ae",
        "intraday_front_ae",
        "kappa_pair_oof",
    )
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    n_cat = (
        len(rmc.SUB_REGIMES)
        + len(rmc.FINE_CLASSES)
        + len(rmc.WEIGHT_TYPES)
        + len(rmc.FILLY_LEVELS)
        + len(rmc.RNO_BANDS)
        + len(rmc.VENUE_TIERS)
        + len(rmc.FIELD_BANDS)
    )
    p_dim = len(rmc.ODDS_BANDS) * stride + n_cat + len(cont_cols)
    theta = np.zeros(p_dim, dtype=float)
    for b_i, slp in enumerate((0.88, 0.82, 0.65, 0.35)):
        theta[b_i * stride] = 1.0
        theta[b_i * stride + 1] = slp
    h_inv = np.eye(p_dim, dtype=float) * 0.0004
    weights = {
        p: {
            "architecture": rmc.ARCH_CONT_2D_FULL_0AB,
            "n_train": 600,
            "fitted": True,
            "mu_pool": 0.80 if p in ("WIN", "PLACE") else 0.775,
            "sigma_resid_sq": 0.25,
            "hinge_knots": list(rmc.HINGE_KNOTS),
            "softplus_tau": float(rmc.SOFTPLUS_TAU),
            "odds_bands": list(rmc.ODDS_BANDS),
            "cont_cols": list(cont_cols),
            "cont_means": [0.0] * len(cont_cols),
            "cont_stds": [1.0] * len(cont_cols),
            "cont_active": [True] * len(cont_cols),
            "theta": [round(float(v), 6) for v in theta],
            "h_inv": [[round(float(x), 8) for x in row] for row in h_inv],
            "h_inv_diag": [round(float(v), 8) for v in np.diag(h_inv)],
        }
        for p in ds2.LOCKED_POOLS
    }
    depth_tbl = {p: {"default": 150_000_000.0} for p in ds2.LOCKED_POOLS}
    (bundle_dir / "pool_depths_vhat.json").write_text(json.dumps(depth_tbl), encoding="utf-8")
    for dec in ("T-3", "BET"):
        (bundle_dir / dec / "regime_meta_calibrator.json").write_text(
            json.dumps(weights), encoding="utf-8"
        )
        (bundle_dir / dec / "dual_stage_ordering_manifest.json").write_text(
            json.dumps({"decision": dec, "median_gammas": [0.85, 0.72]}), encoding="utf-8"
        )

    spec = {
        "family_id": "japan-dynamic-staking-v3",
        "staking_version": "v3",
        "pools": list(ds2.LOCKED_POOLS),
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "two_pass_clock": {"T-3": list(ds2.LOCKED_POOLS)},
        "min_stake_yen": 100,
        "stake_step_yen": 100,
        "max_stake_yen": 4_000,
        "max_tickets_per_race": 6,
        "max_win_dutch": 2,
        "risk_scale_yen": 80_000.0,
        "aggressive_risk_scale_yen": 80_000.0,
        "moderate_risk_scale_yen": 60_000.0,
        "recommended": {
            "policy": ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE,
            "risk_scale_yen": 80_000.0,
            "max_stake_yen": 4_000,
            "max_win_dutch": 2,
            "max_waku_dutch": 2,
            "kappa_lcb": 0.0,
        },
    }
    spec_path = bundle_dir / "live-spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(json.dumps({"live_spec": spec}), encoding="utf-8")

    def _rows_for(rid: str, ts_iso: str) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        w_map = {1: 3.4, 2: 4.6, 3: 6.2, 4: 8.5, 5: 11.0, 6: 16.0, 7: 24.0, 8: 38.0, 9: 55.0}
        for h_no, od in w_map.items():
            rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "WIN",
                    "combination": str(h_no),
                    "odds": od,
                    "status_raw": "11時06分現在",
                }
            )
            rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "PLACE",
                    "combination": str(h_no),
                    "odds": 2.1 if h_no <= 2 else 3.5,
                    "odds_hi": 2.7 if h_no <= 2 else 4.8,
                    "status_raw": "11時06分現在",
                }
            )
        for a, b in combinations(range(1, 9), 2):
            rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "BRACKET_QUINELLA",
                    "combination": f"{a},{b}",
                    "odds": 14.0 if (a, b) == (1, 2) else 45.0,
                    "status_raw": "11時06分現在",
                }
            )
        for a, b in combinations(range(1, 10), 2):
            rows.append(
                {
                    "snapshot_utc": ts_iso,
                    "fetched_utc": ts_iso,
                    "source_update_utc": ts_iso,
                    "race_id": rid,
                    "pool": "QUINELLA",
                    "combination": f"{a},{b}",
                    "odds": 16.0 if (a, b) == (1, 2) else 50.0,
                    "status_raw": "11時06分現在",
                }
            )
        return rows

    scores = {1: 2.3, 2: 1.9, 3: 0.4, 4: 0.1, 5: -0.3, 6: -0.6, 7: -1.0, 8: -1.3, 9: -1.5}
    post = datetime(2026, 12, 12, 2, 0, tzinfo=timezone.utc)
    ts_iso = (post - timedelta(seconds=185)).isoformat()
    rid_c1 = "jra:2026-12-12:NAK:08"
    rows_c1 = _rows_for(rid_c1, ts_iso)
    meta_c1 = {
        "surface": "dirt",
        "race_class": "C1",
        "race_class_raw": "3歳以上1勝クラス",
        "is_jump": False,
        "brackets": {i: min(i, 8) for i in range(1, 10)},
        "horse_ids": {i: f"h{i:02d}" for i in range(1, 10)},
    }

    bundle_untrimmed = pl.load_playbook_bundle(bundle_dir)
    slips_untrimmed = pl.score_live_race(
        rid_c1,
        post_utc=post,
        odds_rows=rows_c1,
        bundle=bundle_untrimmed,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_scores=scores,
        race_meta=meta_c1,
    )
    assert slips_untrimmed
    assert all(s["max_stake_yen"] == 4_000 and s["stake_yen"] <= 4_000 for s in slips_untrimmed)
    assert any(s["pool"] == "BRACKET_QUINELLA" for s in slips_untrimmed)

    # Enable domain_structural fat-trim
    spec["trim_mode"] = "domain_structural"
    spec["recommended"]["trim_mode"] = "domain_structural"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    bundle_trimmed = pl.load_playbook_bundle(bundle_dir)

    slips_trimmed = pl.score_live_race(
        rid_c1,
        post_utc=post,
        odds_rows=rows_c1,
        bundle=bundle_trimmed,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_scores=scores,
        race_meta=meta_c1,
    )
    assert slips_trimmed
    assert all(s["pool"] != "BRACKET_QUINELLA" for s in slips_trimmed)
    assert all(s["stake_yen"] <= 4_000 for s in slips_trimmed)

    rid_r1_mdn = "jra:2026-12-12:NAK:01"
    rows_r1 = _rows_for(rid_r1_mdn, ts_iso)
    meta_r1_mdn = dict(meta_c1, race_class="maiden", race_class_raw="2歳未勝利", debut_share=0.50)
    slips_r1_mdn = pl.score_live_race(
        rid_r1_mdn,
        post_utc=post,
        odds_rows=rows_r1,
        bundle=bundle_trimmed,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_scores=scores,
        race_meta=meta_r1_mdn,
    )
    assert slips_r1_mdn == []


def test_trio_v4_live_bundle_scoring_trimming_and_v4_solver(tmp_path: Path) -> None:
    """`staking_version='v4'` live bundle loads 5 pools (`WIN`, `PLACE`, `BRACKET_QUINELLA`,
    `QUINELLA`, `TRIO`), scores `TRIO_v2` (`psi_3_scale`, band `alpha_b`, drift ridge, `v4` 2D
    meta-calibrator) via `solve_race_stakes_v4`, and trims `TRIO x tr_12_30x` +
    `TRIO x open_graded:turf` under `trim_mode='domain_structural_trio'`."""
    import json
    from datetime import datetime, timedelta, timezone
    from itertools import combinations

    from horsetrack.countries.japan.bets import playbook_live as pl
    from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
    from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc

    bundle_dir = tmp_path / "bundle_v4"
    (bundle_dir / "T-3").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "BET").mkdir(parents=True, exist_ok=True)

    cont_cols = (
        "flow_align",
        "agree_score",
        "payout_rate_boost",
        "intraday_draw_ae",
        "intraday_front_ae",
        "kappa_pair_oof",
    )
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    n_cat = (
        len(rmc.SUB_REGIMES)
        + len(rmc.FINE_CLASSES)
        + len(rmc.WEIGHT_TYPES)
        + len(rmc.FILLY_LEVELS)
        + len(rmc.RNO_BANDS)
        + len(rmc.VENUE_TIERS)
        + len(rmc.FIELD_BANDS)
    )

    def _entry_for_bands(bands: tuple[str, ...], mu: float, arch: str) -> dict[str, object]:
        p_dim = len(bands) * stride + n_cat + len(cont_cols)
        theta = np.zeros(p_dim, dtype=float)
        for b_i in range(len(bands)):
            theta[b_i * stride] = 1.02
            theta[b_i * stride + 1] = 0.70
        h_inv = np.eye(p_dim, dtype=float) * 0.0004
        return {
            "architecture": arch,
            "n_train": 800,
            "fitted": True,
            "mu_pool": mu,
            "sigma_resid_sq": 0.25,
            "hinge_knots": list(rmc.HINGE_KNOTS),
            "softplus_tau": float(rmc.SOFTPLUS_TAU),
            "odds_bands": list(bands),
            "cont_cols": list(cont_cols),
            "cont_means": [0.0] * len(cont_cols),
            "cont_stds": [1.0] * len(cont_cols),
            "cont_active": [True] * len(cont_cols),
            "theta": [round(float(v), 6) for v in theta],
            "h_inv": [[round(float(x), 8) for x in row] for row in h_inv],
            "h_inv_diag": [round(float(v), 8) for v in np.diag(h_inv)],
        }

    weights_t3: dict[str, object] = {
        p: _entry_for_bands(
            rmc.ODDS_BANDS,
            0.80 if p in ("WIN", "PLACE") else 0.775,
            rmc.ARCH_CONT_2D_FULL_0AB,
        )
        for p in ds2.LOCKED_POOLS
    }
    weights_t3["TRIO"] = _entry_for_bands(wtv4.TRIO_ODDS_BANDS, 0.75, "v4_2d_hinge_0ab")
    weights_bet = {k: v for k, v in weights_t3.items() if k != "TRIO"}

    five_pools = [*ds2.LOCKED_POOLS, "TRIO"]
    depth_tbl = {p: {"default": 150_000_000.0} for p in five_pools}
    (bundle_dir / "pool_depths_vhat.json").write_text(json.dumps(depth_tbl), encoding="utf-8")
    (bundle_dir / "T-3" / "regime_meta_calibrator.json").write_text(
        json.dumps(weights_t3), encoding="utf-8"
    )
    (bundle_dir / "BET" / "regime_meta_calibrator.json").write_text(
        json.dumps(weights_bet), encoding="utf-8"
    )
    for dec in ("T-3", "BET"):
        (bundle_dir / dec / "dual_stage_ordering_manifest.json").write_text(
            json.dumps({"decision": dec, "median_gammas": [0.85, 0.72]}), encoding="utf-8"
        )
    trio_live = {
        "place_eta": 0.0,
        "psi_3_scale": 0.35,
        "drift_beta": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "alphas_by_band": {b: 0.25 for b in wtv4.TRIO_ODDS_BANDS},
        "kappa_by_band": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "sigma_drift_by_band": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    }
    (bundle_dir / "T-3" / "trio_v4_live.json").write_text(json.dumps(trio_live), encoding="utf-8")

    spec = {
        "family_id": "japan-wide-trio-v4",
        "staking_version": "v4",
        "pools": five_pools,
        "excluded_pools": ["WIDE", "FORECAST", "TIERCE"],
        "two_pass_clock": {"T-3": five_pools},
        "min_stake_yen": 100,
        "stake_step_yen": 100,
        "max_stake_yen": 4_000,
        "max_tickets_per_race": 7,
        "max_win_dutch": 2,
        "max_trio_wheel": 2,
        "risk_scale_yen": 80_000.0,
        "aggressive_risk_scale_yen": 80_000.0,
        "moderate_risk_scale_yen": 60_000.0,
        "trim_mode": "domain_structural_trio",
        "recommended": {
            "policy": ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE,
            "risk_scale_yen": 80_000.0,
            "max_stake_yen": 4_000,
            "max_win_dutch": 2,
            "max_waku_dutch": 2,
            "max_trio_wheel": 2,
            "trim_mode": "domain_structural_trio",
            "kappa_lcb": 0.0,
        },
    }
    (bundle_dir / "live-spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(json.dumps({"live_spec": spec}), encoding="utf-8")

    bundle = pl.load_playbook_bundle(bundle_dir)
    post = datetime(2026, 12, 12, 3, 0, tzinfo=timezone.utc)
    ts_iso = (post - timedelta(seconds=185)).isoformat()
    rid = "jra:2026-12-12:NAK:09"

    rows: list[dict[str, object]] = []
    w_map = {1: 3.2, 2: 4.1, 3: 5.0, 4: 7.5, 5: 12.0, 6: 18.0, 7: 26.0, 8: 40.0, 9: 60.0}
    for h_no, od in w_map.items():
        rows.append(
            {
                "snapshot_utc": ts_iso,
                "fetched_utc": ts_iso,
                "source_update_utc": ts_iso,
                "race_id": rid,
                "pool": "WIN",
                "combination": str(h_no),
                "odds": od,
                "status_raw": "11時56分現在",
            }
        )
    for a, b, c in combinations(range(1, 10), 3):
        comb_k = f"{a},{b},{c}"
        if (a, b, c) == (1, 2, 3):
            od_t = 52.0  # 30-70x sweet spot -> should be emitted!
        elif (a, b, c) == (1, 2, 4):
            od_t = 19.0  # 12-30x TRIM_HIGH_CONF cell -> must be trimmed out!
        else:
            od_t = 240.0
        rows.append(
            {
                "snapshot_utc": ts_iso,
                "fetched_utc": ts_iso,
                "source_update_utc": ts_iso,
                "race_id": rid,
                "pool": "TRIO",
                "combination": comb_k,
                "odds": od_t,
                "status_raw": "11時56分現在",
            }
        )

    scores = {1: 2.2, 2: 1.8, 3: 1.5, 4: 1.3, 5: -0.5, 6: -0.8, 7: -1.1, 8: -1.4, 9: -1.7}
    meta_c2 = {
        "surface": "turf",
        "race_class": "C2",
        "race_class_raw": "3歳以上2勝クラス",
        "is_jump": False,
        "brackets": {i: min(i, 8) for i in range(1, 10)},
        "horse_ids": {i: f"h{i:02d}" for i in range(1, 10)},
    }
    slips = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_scores=scores,
        race_meta=meta_c2,
    )
    trio_slips = [s for s in slips if s["pool"] == "TRIO"]
    assert trio_slips, "expected 30-70x TRIO_v2 overlay ticket to be emitted"
    assert len(trio_slips) <= 2
    assert any(s["combination"] == "1,2,3" for s in trio_slips)
    assert all(s["combination"] != "1,2,4" for s in trio_slips), "12-30x TRIO cell must be trimmed"

    # In open_graded:turf, TRIO is also trimmed by domain_structural_trio
    meta_open = dict(meta_c2, race_class="open", race_class_raw="G3 中日新聞杯")
    slips_open = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_scores=scores,
        race_meta=meta_open,
    )
    assert all(s["pool"] != "TRIO" for s in slips_open)


def test_v4_two_pass_prior_trio_covariance_and_live_feature_enrichment() -> None:
    """Verify:
    1) `solve_race_stakes_v4` conditions Pass-2 (`BET`: `PLACE`, `QUINELLA`) stakes on Pass-1
       (`T-3`: `WIN`, `BRACKET_QUINELLA`, `TRIO`) locked tickets via exact 7-pool ordered top-3
       `seven_pool_ticket_covariance_race` + `two_component_epistemic_cov` and `max_tickets` cap.
    2) Live scoring populates all 211 `market.live` features from live `odds_rows`, live
       `jrdb_base_odds_log_ratio` / `jrdb_idm_rank_gap` / `jrdb_total_index_rank_gap`, within-race
       `field_relative` features, today's `going` / `doy_*` interactions, and live weigh-in
       `body_wt_kg`."""
    from datetime import date, datetime, timedelta, timezone
    from itertools import combinations

    from horsetrack.countries.japan.bets import live_bundle_fit as lbf
    from horsetrack.countries.japan.bets import playbook_live as pl
    from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3

    ord_card = ds3.DualStageOrderingCard(
        u1=np.array([1.9, 1.5, 1.1, -0.4, -0.8, -1.1, -1.0, -1.2]),
        u2=np.array([1.7, 1.4, 1.0, -0.3, -0.7, -1.0, -1.0, -1.1]),
        u3=np.array([1.5, 1.3, 0.9, -0.3, -0.6, -0.9, -0.9, -1.0]),
        psi=np.zeros((8, 8), dtype=float),
        horse_ids=tuple(f"h{i:02d}" for i in range(1, 9)),
        horse_nos=np.arange(1, 9, dtype=int),
        brackets=np.arange(1, 9, dtype=int),
        k_places=3,
    )
    bet_cands = pd.DataFrame(
        [
            {
                "pool": "QUINELLA",
                "ticket_key": "1,2",
                "horse_ids": "h01|h02",
                "odds_eff_d": 5.5,
                "ev_meta_post": 1.24,
                "se_meta_est": 0.06,
                "sd_ticket": 2.2,
                "conf_dml": 0.12,
                "v_hat_pool": 95_000_000.0,
                "payout_rate_race": 0.775,
                "k_places": 3,
                "is_jump": False,
                "floor_bound": False,
            },
            {
                "pool": "PLACE",
                "ticket_key": "h01",
                "horse_ids": "h01",
                "odds_eff_d": 1.8,
                "ev_meta_post": 1.14,
                "se_meta_est": 0.04,
                "sd_ticket": 0.85,
                "conf_dml": 0.08,
                "v_hat_pool": 150_000_000.0,
                "payout_rate_race": 0.80,
                "k_places": 3,
                "is_jump": False,
                "floor_bound": False,
            },
        ]
    )
    stakes_no_prior = wtv4.solve_race_stakes_v4(
        bet_cands,
        ord_card=ord_card,
        risk_scale_yen=40_000.0,
        max_stake_yen=4_000,
        kappa_by_pool=0.40,
        pool_caps={"PLACE": 1, "QUINELLA": 1},
        max_tickets=5,
    )
    assert int(stakes_no_prior.sum()) > 0

    prior_t3 = pd.DataFrame(
        [
            {
                "pool": "WIN",
                "ticket_key": "h01",
                "horse_ids": "h01",
                "stake_yen": 3_500.0,
                "sd_ticket": 1.9,
                "se_meta_est": 0.05,
                "payout_rate_race": 0.80,
            },
            {
                "pool": "TRIO",
                "ticket_key": "1,2,3",
                "horse_ids": "h01|h02|h03",
                "stake_yen": 2_500.0,
                "sd_ticket": 7.4,
                "se_meta_est": 0.14,
                "payout_rate_race": 0.75,
            },
        ]
    )
    stakes_with_prior = wtv4.solve_race_stakes_v4(
        bet_cands,
        ord_card=ord_card,
        prior_tickets=prior_t3,
        risk_scale_yen=40_000.0,
        max_stake_yen=4_000,
        kappa_by_pool=0.40,
        pool_caps={"PLACE": 1, "QUINELLA": 1},
        max_tickets=5,
    )
    assert int(stakes_with_prior.sum()) < int(stakes_no_prior.sum())

    # Verify live 211-feature market.live + JRDB rank-gap + field_relative + going enrichment
    rid = "jra:2026-12-12:NAK:03"
    post = datetime(2026, 12, 12, 2, 0, tzinfo=timezone.utc)
    odds_logs: list[dict[str, object]] = []
    for mins_before, mult in ((18, 1.10), (8, 1.04), (4, 1.00), (2, 0.96)):
        stamp = (post - timedelta(minutes=mins_before)).isoformat()
        fetched = (post - timedelta(minutes=mins_before) + timedelta(seconds=15)).isoformat()
        for h_i in range(1, 10):
            w_od = round((2.5 + 1.4 * h_i) * (mult if h_i == 1 else (2.0 - mult)), 1)
            odds_logs.append(
                {
                    "race_id": rid,
                    "pool": "WIN",
                    "combination": str(h_i),
                    "odds": max(1.2, w_od),
                    "odds_hi": None,
                    "status_raw": None,
                    "source_update_utc": stamp,
                    "fetched_utc": fetched,
                    "snapshot_utc": fetched,
                }
            )
            odds_logs.append(
                {
                    "race_id": rid,
                    "pool": "PLACE",
                    "combination": str(h_i),
                    "odds": max(1.1, round(w_od * 0.35, 1)),
                    "odds_hi": max(1.2, round(w_od * 0.55, 1)),
                    "status_raw": None,
                    "source_update_utc": stamp,
                    "fetched_utc": fetched,
                    "snapshot_utc": fetched,
                }
            )
        for a, b in combinations(range(1, 10), 2):
            odds_logs.append(
                {
                    "race_id": rid,
                    "pool": "QUINELLA",
                    "combination": f"{a},{b}",
                    "odds": round(4.0 + 1.5 * (a + b), 1),
                    "odds_hi": None,
                    "status_raw": None,
                    "source_update_utc": stamp,
                    "fetched_utc": fetched,
                    "snapshot_utc": fetched,
                }
            )

    base_rf = pd.DataFrame(
        [
            {
                "race_id": rid,
                "race_date": "2026-12-12",
                "venue": "NAK",
                "race_no": 3,
                "horse_no": h_i,
                "horse_id": f"20231000{h_i:02d}",
                "bracket": min(h_i, 8),
                "surface": "turf",
                "race_class": "C1",
                "weight_type": "handicap",
                "actual_wt_kg": 53.0 + 0.5 * h_i,
                "jrdb_kyi_idm": 62.0 - 2.0 * h_i,
                "jrdb_kyi_total_index": 58.0 - 1.5 * h_i,
                "jrdb_kyi_base_odds": 3.0 + 1.5 * h_i,
                "last1_figure": 70.0 - 1.8 * h_i,
                "form_figure_decayed": 69.0 - 1.6 * h_i,
                "form_finish_pct_decayed": 0.10 + 0.05 * h_i,
                "jockey_ae": 1.20 - 0.04 * h_i,
                "trainer_ae": 1.15 - 0.03 * h_i,
                "horse_going_ae": 1.10,
                "sire_ae": 1.05,
                "age_months": 36.0,
                "sex_female": 1.0 if h_i % 2 == 0 else 0.0,
                "sex_gelding": 0.0,
                "body_wt_kg": 470.0,
                "body_wt_dev_kg": 2.0,
                "body_wt_z": 0.5,
            }
            for h_i in range(1, 10)
        ]
    )
    enriched_day = lbf.finalize_live_day_derived_features(
        base_rf, race_date=date(2026, 12, 12), live_going_by_race={rid: "HEAVY"}
    )
    assert np.all(np.isfinite(enriched_day["field_rank_idm"].to_numpy(float)))
    assert np.all(np.isfinite(enriched_day["field_z_idm"].to_numpy(float)))
    assert np.all(np.isfinite(enriched_day["handicap_x_carried_weight"].to_numpy(float)))
    assert np.allclose(enriched_day["going_off_x_horse_going_ae"].to_numpy(float), 1.10)
    assert np.all(np.isfinite(enriched_day["doy_cos_x_age_months"].to_numpy(float)))

    mkt_live = pl._compute_live_market_features_for_race(
        race_id=rid,
        race_date_str="2026-12-12",
        post_dt=post,
        horse_nos=list(range(1, 10)),
        horse_ids=[f"20231000{h_i:02d}" for h_i in range(1, 10)],
        brackets_list=[min(h_i, 8) for h_i in range(1, 10)],
        odds_rows=odds_logs,
        cutoff_utc=post - timedelta(seconds=66),
        avail_cap_utc=post - timedelta(seconds=66),
        pass_horizon="BET",
    )
    assert mkt_live is not None and len(mkt_live) == 9
    for col_expected in (
        "win_ln_share_t15",
        "win_ln_share_t3",
        "win_phase_t5_d",
        "win_board_age_s",
        "xp_place_lo_gap_d",
        "xp_quinella_gap_d",
    ):
        assert col_expected in mkt_live.columns
        assert mkt_live[col_expected].notna().any(), f"expected non-null {col_expected}"


def test_council_remediation_jma_joa_asof_cards_and_v4_guard(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Council remediation checks for Astra #6, #7, #8, #15 and Fable M7:
    1. `resolve_live_track_going_and_weather` reads JMA `values.jsonl` via `venue_stations(venue)`.
    2. `_update_live_jrdb_market_gaps` computes registered `jrdb_joa_base_odds_log_ratio` and
       `jrdb_joa_cid_rank_gap` feature names.
    3. `load_venue_cards(..., as_of_utc=...)` filters out snapshots after `as_of_utc`, and cached
       `win_ln_share_t3` on a real 13-concept frame does NOT disable per-pass live weigh-in /
       market refresh.
    4. `solve_race_stakes_v4` rejects combining `precomputed_cov` with non-empty `prior_tickets`."""
    import gzip
    import json
    from datetime import date, datetime, timezone

    import pytest

    from horsetrack.core import paths
    from horsetrack.countries.japan.bets import live_bundle_fit as lbf
    from horsetrack.countries.japan.bets import playbook_live as pl
    from horsetrack.countries.japan.jma import live as jma_live
    from horsetrack.countries.japan.jma import stations as jma_stations

    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_root))

    # 1. JMA live values.jsonl via venue_stations("NAK")
    nak_st = jma_stations.venue_stations("NAK")[0]
    w_store = jma_live.default_store()
    w_store.mkdir(parents=True, exist_ok=True)
    rec_w = {
        "station_id": nak_st,
        "interval_end_utc": "2026-12-12T00:30:00+00:00",
        "field": "precipitation_mm",
        "value": 1.5,
        "quality": 0,
        "seen_utc": "2026-12-12T00:35:00+00:00",
    }
    (w_store / jma_live.VALUES_FILE).write_text(json.dumps(rec_w) + "\n", encoding="utf-8")
    _g_map, w_map = lbf.resolve_live_track_going_and_weather(
        date(2026, 12, 12),
        as_of_utc=datetime(2026, 12, 12, 1, 0, tzinfo=timezone.utc),
    )
    assert "NAK" in w_map and w_map["NAK"]["precipitation_mm"] == 1.5

    # 2. Registered JOA market-gap feature names
    joa_df = pd.DataFrame(
        {
            "horse_no": [1, 2, 3],
            "jrdb_joa_base_odds": [4.0, 6.0, 10.0],
            "jrdb_joa_cid": [65.0, 58.0, 51.0],
            "jrdb_joa_ls_index": [60.0, 62.0, 49.0],
        }
    )
    joa_upd = pl._update_live_jrdb_market_gaps(
        joa_df, horse_nos=[1, 2, 3], win_odds={1: 2.0, 2: 6.0, 3: 5.0}
    )
    assert np.isclose(float(joa_upd["jrdb_joa_base_odds_log_ratio"].iloc[0]), np.log(4.0 / 2.0))
    assert "jrdb_joa_cid_rank_gap" in joa_upd.columns
    assert np.all(np.isfinite(joa_upd["jrdb_joa_cid_rank_gap"].to_numpy(float)))

    # 3. Causal `as_of_utc` filter on `load_venue_cards` + live weigh-in refresh with cached t3
    day_dir = tmp_path / "day"
    day_dir.mkdir(parents=True, exist_ok=True)
    rid_c = "jra:2026-12-12:NAK:06"
    card_gz = day_dir / "NAK.cards.jsonl.gz"
    card_lines = [
        {
            "table": "races",
            "race_id": rid_c,
            "snapshot_utc": "2026-12-12T01:00:00+00:00",
            "surface": "turf",
        },
        {
            "table": "racecard_runners",
            "race_id": rid_c,
            "horse_no": 1,
            "horse_id": "2023100001",
            "bracket": 1,
            "snapshot_utc": "2026-12-12T01:00:00+00:00",
            "horse_wt_kg": None,
        },
        {
            "table": "racecard_runners",
            "race_id": rid_c,
            "horse_no": 1,
            "horse_id": "2023100001",
            "bracket": 1,
            "snapshot_utc": "2026-12-12T03:00:00+00:00",
            "horse_wt_kg": 484.0,
            "is_scratched": True,
        },
    ]
    with gzip.open(card_gz, "wt", encoding="utf-8") as fh:
        for row_c in card_lines:
            fh.write(json.dumps(row_c) + "\n")
    early_cards = pl.load_venue_cards(
        day_dir, "NAK", as_of_utc=datetime(2026, 12, 12, 2, 0, tzinfo=timezone.utc)
    )
    assert early_cards[rid_c]["runner_weights"] == {}
    assert early_cards[rid_c]["scratched_runners"] == []
    late_cards = pl.load_venue_cards(
        day_dir, "NAK", as_of_utc=datetime(2026, 12, 12, 3, 5, tzinfo=timezone.utc)
    )
    assert late_cards[rid_c]["runner_weights"][1][0] == 484.0
    assert late_cards[rid_c]["scratched_runners"] == [1]

    cached_rf = pd.DataFrame(
        [
            {
                "race_id": rid_c,
                "horse_no": 1,
                "horse_id": "2023100001",
                "bracket": 1,
                "win_ln_share_t3": -1.20,
                "body_wt_kg": np.nan,
                "_bw_newest_prev": 480.0,
                "_bw_mean_shift": 0.0,
                "_bw_spread": 4.0,
                "_bw_count": 3,
            },
            {
                "race_id": rid_c,
                "horse_no": 2,
                "horse_id": "2023100002",
                "bracket": 2,
                "win_ln_share_t3": -1.10,
                "body_wt_kg": 466.0,
            },
        ]
    )
    aligned_cached = pl._align_live_runner_features(
        cached_rf,
        race_id=rid_c,
        horse_nos=[1, 2],
        horse_ids=["2023100001", "2023100002"],
        brackets_list=[1, 2],
        q_win_arr=np.array([0.55, 0.45]),
        q_win_t10_map={},
        bias=pl.IntradayTrackBias(0, 0.0, 0.0),
        draw_ae_by_h={1: 0.0, 2: 0.0},
        front_ae_by_h={1: 0.0, 2: 0.0},
        venue="NAK",
        race_no=6,
        race_date_str="2026-12-12",
        meta={"runner_weights": {1: (484.0, 99.0)}},
        pass_horizon="BET",
    )
    # Exact body_weight.py formula uses `kg - _bw_newest_prev` (484 - 480 = +4.0, NOT 99.0)!
    assert float(aligned_cached["body_wt_kg"].iloc[0]) == 484.0
    assert float(aligned_cached["body_wt_change_kg"].iloc[0]) == 4.0
    assert float(aligned_cached["body_wt_z"].iloc[0]) == 1.0

    # 4. solve_race_stakes_v4 rejects precomputed_cov + prior_tickets combination
    dummy_cands = pd.DataFrame(
        [
            {
                "pool": "PLACE",
                "ticket_key": "h01",
                "horse_ids": "h01",
                "odds_eff_d": 2.0,
                "ev_meta_post": 1.15,
                "se_meta_est": 0.05,
                "sd_ticket": 1.2,
                "v_hat_pool": 10_000_000.0,
                "payout_rate_race": 0.80,
                "is_jump": False,
                "floor_bound": False,
            }
        ]
    )
    dummy_prior = pd.DataFrame([{"pool": "WIN", "ticket_key": "h01", "stake_yen": 500.0}])
    with pytest.raises(ValueError, match="precomputed_cov"):
        wtv4.solve_race_stakes_v4(
            dummy_cands,
            precomputed_cov=np.array([[1.0]]),
            prior_tickets=dummy_prior,
        )
