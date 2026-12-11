"""Tests for `wide_trio_v4`: 0a + #1342 Place-anchored Wide (`QUINELLA_PLACE`) & Trio (`TRIO`)
upgrades, 0b-style closing-odds drift, 7-pool `Sigma_race` covariance & co-placer own-stake
dilution settlement, and `¥40,000` bankroll-constrained concave-Kelly scaling (#1372)."""

from __future__ import annotations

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
