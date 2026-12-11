"""RED-first test suite for `dynamic_staking_v3` (#1372, epic #1185):
- Fixed exotic payout-rate fallback (`0.75` for `FORECAST`/`TRIO` in `pair_final_odds`)
- Exact `0a` dual-stage + synergy ordered `FORECAST` (`p12`) & `TRIO` (`p_trio`) + `u_3` recovery
- Pool-specific fine `PLACE` dividend bands using true causal `E[D | hit]`
- Strictly `< q` + 7-day embargo DerSimonian–Laird meeting-clustered EB per-pool `kappa_lcb`
- 6-pool `0a` state payoff covariance `Sigma_race` + two-component PSD `Omega_ep`
- Greedy marginal concave-covariance utility selection (`Delta U_k > 0`) vs exhaustive oracle
- 6-pool variable-stake `S_pool` dilution settlement + chronological intraday cash funding `F_d`
- Frozen pre-registered `japan-dynamic-staking-v3` evaluation, contrasts & `Registry.verify()`
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import dual_stage_order as dso
from horsetrack.countries.japan.studies import dynamic_staking_v3 as ds3
from horsetrack.countries.japan.studies import dynamic_staking_v3_run as ds3r
from horsetrack.countries.japan.studies import pair_final_odds as pfo


def test_resolve_race_payout_rate_defaults_exotics_to_075_never_0775() -> None:
    # Even on an out-of-calendar or unknown future date fallback, FORECAST and TRIO must be 0.75
    rt_fc = pfo.resolve_race_payout_rate(
        day=date(1990, 1, 5), venue="NAK", race_no=11, pool="FORECAST"
    )
    rt_tr = pfo.resolve_race_payout_rate(day=date(1990, 1, 5), venue="NAK", race_no=11, pool="TRIO")
    rt_wq = pfo.resolve_race_payout_rate(
        day=date(1990, 1, 5), venue="NAK", race_no=11, pool="BRACKET_QUINELLA"
    )
    rt_wn = pfo.resolve_race_payout_rate(day=date(1990, 1, 5), venue="NAK", race_no=11, pool="WIN")
    assert rt_fc.payout_rate == pytest.approx(0.75)
    assert rt_tr.payout_rate == pytest.approx(0.75)
    assert rt_wq.payout_rate == pytest.approx(0.775)
    assert rt_wn.payout_rate == pytest.approx(0.80)


def test_dual_exacta_and_trio_probs_normalization_asymmetry_and_marginals() -> None:
    rng = np.random.default_rng(1372)
    n = 7
    horse_nos = [1, 2, 3, 4, 5, 6, 7]
    ln_q = np.log(np.array([0.30, 0.22, 0.16, 0.12, 0.09, 0.06, 0.05]))
    f_win = np.array([-0.15, 0.25, 0.05, -0.05, 0.10, -0.10, -0.10])
    f_cof = np.array([0.30, -0.10, 0.20, 0.05, -0.15, -0.15, -0.15])
    c2 = (1.02, 0.65, 0.45)
    c3 = (0.95, 0.40, 0.60)
    u1 = ln_q + f_win
    u2 = c2[0] * ln_q + c2[1] * f_win + c2[2] * f_cof
    u3_true = c3[0] * ln_q + c3[1] * f_win + c3[2] * f_cof

    u3_rec = ds3.recover_u3_from_stages(u1, u2, f_win, stage2_coef=c2, stage3_coef=c3)
    np.testing.assert_allclose(u3_rec, u3_true, atol=1e-10)

    # Degenerate w2_c -> safe fallback to u2
    u3_fb = ds3.recover_u3_from_stages(u1, u2, f_win, stage2_coef=(1.0, 0.5, 0.0), stage3_coef=c3)
    np.testing.assert_allclose(u3_fb, u2, atol=1e-12)

    raw_psi = rng.normal(0.0, 0.25, size=(n, n))
    psi = 0.5 * (raw_psi + raw_psi.T)
    np.fill_diagonal(psi, 0.0)

    ex_probs = ds3.dual_exacta_probs_race(u1, u2, psi, horse_nos)
    tr_probs = ds3.dual_trio_probs_race(u1, u2, u3_rec, psi, horse_nos)

    assert len(ex_probs) == n * (n - 1)
    assert len(tr_probs) == (n * (n - 1) * (n - 2)) // 6
    assert sum(ex_probs.values()) == pytest.approx(1.0, abs=1e-10)
    assert sum(tr_probs.values()) == pytest.approx(1.0, abs=1e-10)

    # Exacta reversal asymmetry (horse 2 has stronger win alpha, horse 1 has stronger cofinish)
    assert abs(ex_probs["2,1"] - ex_probs["1,2"]) > 1e-4

    # Trio permutation invariance (canonical ascending keys only)
    for key in tr_probs:
        parts = [int(x) for x in key.split(",")]
        assert parts == sorted(parts) and len(set(parts)) == 3

    # Exact marginal agreement with dual_stage_order._race_dual_probs_arrays
    p1, p_run_top2, p_run_top3, ii, ij, p_pair_top2, _ = dso._race_dual_probs_arrays(
        u1, u2, u3_rec, psi
    )
    for idx_a, h_a in enumerate(horse_nos):
        win_m = sum(v for k, v in ex_probs.items() if int(k.split(",")[0]) == h_a)
        top2_m = sum(v for k, v in ex_probs.items() if h_a in [int(x) for x in k.split(",")])
        top3_m = sum(v for k, v in tr_probs.items() if h_a in [int(x) for x in k.split(",")])
        assert win_m == pytest.approx(float(p1[idx_a]), abs=1e-10)
        assert top2_m == pytest.approx(float(p_run_top2[idx_a]), abs=1e-10)
        assert top3_m == pytest.approx(float(p_run_top3[idx_a]), abs=1e-9)

    for k_idx in range(len(ii)):
        ha, hb = horse_nos[ii[k_idx]], horse_nos[ij[k_idx]]
        assert (ex_probs[f"{ha},{hb}"] + ex_probs[f"{hb},{ha}"]) == pytest.approx(
            float(p_pair_top2[k_idx]), abs=1e-10
        )


def test_place_true_expected_dividend_and_pool_specific_odds_bands() -> None:
    # PLACE true E[D|hit] = ev_raw / p_hit must NOT be inflated by Var(D|hit)/E[D|hit]
    p_hit = np.array([0.50, 0.25, 0.12])
    e_div_true = np.array([1.50, 2.40, 7.50])
    sd_div = np.array([0.40, 0.90, 3.20])
    ev_raw = p_hit * e_div_true
    var_t = p_hit * (np.square(e_div_true) + np.square(sd_div)) - np.square(ev_raw)
    sd_ticket = np.sqrt(var_t)

    # Distorted moment ratio (sd^2 + ev^2)/ev exceeds e_div_true whenever sd_div > 0
    distorted = (np.square(sd_ticket) + np.square(ev_raw)) / ev_raw
    assert np.all(distorted > e_div_true + 0.05)

    recovered = ds3.compute_place_expected_dividend(ev_raw, p_hit, fallback_odds=distorted)
    np.testing.assert_allclose(recovered, e_div_true, atol=1e-10)

    assert ds3.classify_v3_odds_band("PLACE", 1.50) == "pl_lt1.8x"
    assert ds3.classify_v3_odds_band("PLACE", 2.40) == "pl_1.8_3.2x"
    assert ds3.classify_v3_odds_band("PLACE", 4.20) == "pl_3.2_6.5x"
    assert ds3.classify_v3_odds_band("PLACE", 7.50) == "pl_ge6.5x"
    assert ds3.classify_v3_odds_band("FORECAST", 45.0) == "fc_35_75x"
    assert ds3.classify_v3_odds_band("TRIO", 140.0) == "tr_70_160x"


def test_expanding_eb_pool_kappa_enforces_7day_embargo_and_shrinks_by_pool() -> None:
    rng = np.random.default_rng(99)
    rows: list[dict] = []
    # Build 70 historical meetings strictly before 2024Q2 - 7d (cutoff 2024-03-25)
    base_days = pd.date_range("2023-01-07", periods=70, freq="4D")
    for dt in base_days:
        if dt > pd.Timestamp("2024-03-20"):
            continue
        q_str = f"{dt.year}Q{(dt.month - 1) // 3 + 1}"
        # BRACKET_QUINELLA: well-calibrated (ev=1.12, true mean 1.12 at 2.5x -> true kappa=0.0)
        for t_i in range(12):
            se = 0.15
            ev = 1.12
            hit = rng.random() < (1.12 / 2.5)
            rows.append(
                {
                    "quarter": q_str,
                    "race_date": dt.strftime("%Y-%m-%d"),
                    "venue": "NAK",
                    "race_id": f"jra:{dt.strftime('%Y-%m-%d')}:NAK:{t_i + 1:02d}",
                    "pool": "BRACKET_QUINELLA",
                    "ev_meta_post": ev,
                    "se_meta_est": se,
                    "odds_eff_d": 2.5,
                    "conf_dml": 0.3,
                    "starter": True,
                    "refunded": False,
                    "is_jump": False,
                    "floor_bound": False,
                    "hit": hit,
                    "dividend_yen": 250.0 if hit else 0.0,
                }
            )
        # QUINELLA: winner's-curse over-optimism (ev=1.28, true mean 0.95 at 2.5x -> kappa>1.5)
        for t_i in range(12):
            se = 0.15
            ev = 1.28
            hit = rng.random() < (0.95 / 2.5)
            rows.append(
                {
                    "quarter": q_str,
                    "race_date": dt.strftime("%Y-%m-%d"),
                    "venue": "NAK",
                    "race_id": f"jra:{dt.strftime('%Y-%m-%d')}:NAK:{t_i + 13:02d}",
                    "pool": "QUINELLA",
                    "ev_meta_post": ev,
                    "se_meta_est": se,
                    "odds_eff_d": 2.5,
                    "conf_dml": 0.3,
                    "starter": True,
                    "refunded": False,
                    "is_jump": False,
                    "floor_bound": False,
                    "hit": hit,
                    "dividend_yen": 250.0 if hit else 0.0,
                }
            )

    # Add embargo-window rows (2024-03-28, inside 7 days before 2024Q2 start 2024-04-01)
    # and future rows (2024-04-06 in 2024Q2)
    for dt_str, q_str in (("2024-03-28", "2024Q1"), ("2024-04-06", "2024Q2")):
        for pool in ("BRACKET_QUINELLA", "QUINELLA"):
            rows.append(
                {
                    "quarter": q_str,
                    "race_date": dt_str,
                    "venue": "HSN",
                    "race_id": f"jra:{dt_str}:HSN:01",
                    "pool": pool,
                    "ev_meta_post": 1.20,
                    "se_meta_est": 0.10,
                    "odds_eff_d": 10.0,
                    "conf_dml": 0.4,
                    "starter": True,
                    "refunded": False,
                    "is_jump": False,
                    "floor_bound": False,
                    "hit": True,
                    "dividend_yen": 1000.0,
                }
            )

    df = pd.DataFrame(rows)
    kap_1 = ds3.fit_expanding_eb_pool_kappa(
        df, target_quarter="2024Q2", pools=("BRACKET_QUINELLA", "QUINELLA"), embargo_days=7
    )
    assert 0.25 <= kap_1["BRACKET_QUINELLA"] <= 1.25
    assert 0.25 <= kap_1["QUINELLA"] <= 1.25
    assert kap_1["QUINELLA"] > kap_1["BRACKET_QUINELLA"] + 0.10

    # Mutate embargo-window and future outcomes wildly -> 2024Q2 kappa must not change by 1 bit!
    df_mut = df.copy()
    emb_or_fut = df_mut["race_date"].isin(["2024-03-28", "2024-04-06"])
    df_mut.loc[emb_or_fut, "dividend_yen"] = 999_900.0
    df_mut.loc[emb_or_fut, "hit"] = False
    kap_2 = ds3.fit_expanding_eb_pool_kappa(
        df_mut, target_quarter="2024Q2", pools=("BRACKET_QUINELLA", "QUINELLA"), embargo_days=7
    )
    assert kap_1 == kap_2


def test_six_pool_covariance_and_marginal_utility_solver_matches_oracle_and_settles() -> None:
    u1 = np.array([1.2, 0.9, 0.5, 0.1, -0.3, -0.7])
    u2 = np.array([0.8, 1.1, 0.6, 0.2, -0.2, -0.6])
    u3 = np.array([0.7, 1.0, 0.7, 0.3, -0.1, -0.5])
    psi = np.zeros((6, 6), dtype=float)
    card = ds3.DualStageOrderingCard(
        u1=u1,
        u2=u2,
        u3=u3,
        psi=psi,
        horse_ids=("h1", "h2", "h3", "h4", "h5", "h6"),
        horse_nos=np.array([1, 2, 3, 4, 5, 6], dtype=int),
        brackets=np.array([1, 2, 3, 4, 5, 6], dtype=int),
        k_places=2,
    )

    # Candidate 0: 4.0x chalk Exacta 1,2 with tiny edge (R_lcb=1.02, SD=1.8 -> Sharpe=0.0111)
    # Candidate 1: 60.0x overlay Exacta 2,1 with strong edge (R_lcb=1.22, SD=8.5 -> Sharpe=0.0259)
    # Candidate 2: 75.0x overlay Exacta 2,3 with strong edge (R_lcb=1.24, SD=9.5 -> Sharpe=0.0253)
    # Candidate 3: Trio 1,2,3 overlay (R_lcb=1.18, SD=6.2)
    cands = pd.DataFrame(
        [
            {
                "pool": "FORECAST",
                "ticket_key": "1,2",
                "horse_ids": "h1|h2",
                "ev_meta_post": 1.04,
                "se_meta_est": 0.04,
                "sd_ticket": 1.8,
                "odds_eff_d": 4.0,
                "v_hat_pool": 30_000_000.0,
                "payout_rate_race": 0.75,
                "conf_dml": 0.2,
                "is_jump": False,
                "floor_bound": False,
            },
            {
                "pool": "FORECAST",
                "ticket_key": "2,1",
                "horse_ids": "h2|h1",
                "ev_meta_post": 1.30,
                "se_meta_est": 0.16,
                "sd_ticket": 8.5,
                "odds_eff_d": 60.0,
                "v_hat_pool": 30_000_000.0,
                "payout_rate_race": 0.75,
                "conf_dml": 0.5,
                "is_jump": False,
                "floor_bound": False,
            },
            {
                "pool": "FORECAST",
                "ticket_key": "2,3",
                "horse_ids": "h2|h3",
                "ev_meta_post": 1.32,
                "se_meta_est": 0.16,
                "sd_ticket": 9.5,
                "odds_eff_d": 75.0,
                "v_hat_pool": 30_000_000.0,
                "payout_rate_race": 0.75,
                "conf_dml": 0.5,
                "is_jump": False,
                "floor_bound": False,
            },
            {
                "pool": "TRIO",
                "ticket_key": "1,2,3",
                "horse_ids": "h1|h2|h3",
                "ev_meta_post": 1.24,
                "se_meta_est": 0.12,
                "sd_ticket": 6.2,
                "odds_eff_d": 40.0,
                "v_hat_pool": 45_000_000.0,
                "payout_rate_race": 0.80,  # boosted Super Premium race!
                "conf_dml": 0.4,
                "is_jump": False,
                "floor_bound": False,
            },
        ]
    )

    cov, corr = ds3.six_pool_ticket_covariance_race(cands, ord_card=card)
    omega_ep = ds3.two_component_epistemic_cov(
        cands, cands["se_meta_est"].to_numpy(), rho_race=0.25
    )
    assert np.min(np.linalg.eigvalsh(cov)) >= -1e-10
    assert np.min(np.linalg.eigvalsh(omega_ep)) >= -1e-10
    # Mutually exclusive Exactas (1,2) and (2,1) have negative outcome correlation
    assert corr[0, 1] < 0.0
    # Shared horse tokens give positive epistemic correlation above rho_race=0.25
    assert omega_ep[1, 2] > 0.25 * 0.16 * 0.16

    # Cap FORECAST at 2 legs: solver must pick the two high-utility legs (1 & 2) over chalk leg 0
    stakes = ds3.solve_race_stakes_v3(
        cands,
        ord_card=card,
        risk_scale_yen=200_000.0,
        max_stake_yen=10_000,
        kappa_by_pool={"FORECAST": 0.5, "TRIO": 0.5},
        pool_caps={"FORECAST": 2, "TRIO": 2},
        max_tickets=4,
    )
    assert stakes[0] == 0
    assert stakes[1] >= 100 and stakes[1] % 100 == 0
    assert stakes[2] >= 100 and stakes[2] % 100 == 0
    assert stakes[3] >= 100 and stakes[3] % 100 == 0

    # Settle the winning 2->3->1 outcome (Exacta 2,3 hits at 7500 yen; Trio 1,2,3 hits at 4000 yen)
    settled_df = cands.copy()
    settled_df["race_id"] = "jra:2026-05-10:TOK:11"
    settled_df["stake_yen"] = stakes
    settled_df["starter"] = True
    settled_df["refunded"] = False
    settled_df["hit"] = [False, False, True, True]
    settled_df["dividend_yen"] = [0.0, 0.0, 7500.0, 4000.0]
    settled_df["pool_total_yen"] = [30_000_000.0, 30_000_000.0, 30_000_000.0, 45_000_000.0]

    gross = ds3.settle_dynamic_tickets_v3(settled_df, max_stake_yen=10_000)
    assert gross[0] == 0.0 and gross[1] == 0.0
    assert gross[2] > stakes[2] and gross[3] > stakes[3]


def test_intraday_cash_funding_profile_and_frozen_registry_contract(tmp_path: Path) -> None:
    # Race 1 (10:00 UTC) stakes 5,000 and wins 20,000 (credited at 10:15 UTC)
    # Race 2 (10:05 UTC, before R1 settles!) stakes 4,000 and loses -> peak F_d = 9,000!
    # Race 3 (10:40 UTC, after R1 credited 20,000) stakes 6,000 -> net cash surplus, F_d stays 9,000
    tickets = pd.DataFrame(
        [
            {
                "race_date": "2026-05-10",
                "venue": "TOK",
                "race_id": "jra:2026-05-10:TOK:01",
                "post_utc": "2026-05-10T01:00:00Z",
                "stake_yen": 5_000.0,
                "gross_return_yen": 20_000.0,
            },
            {
                "race_date": "2026-05-10",
                "venue": "KYT",
                "race_id": "jra:2026-05-10:KYT:01",
                "post_utc": "2026-05-10T01:05:00Z",
                "stake_yen": 4_000.0,
                "gross_return_yen": 0.0,
            },
            {
                "race_date": "2026-05-10",
                "venue": "NII",
                "race_id": "jra:2026-05-10:NII:02",
                "post_utc": "2026-05-10T01:40:00Z",
                "stake_yen": 6_000.0,
                "gross_return_yen": 0.0,
            },
        ]
    )
    prof = ds3.compute_race_day_funding_profile(tickets, settlement_lag_minutes=15)
    assert len(prof) == 1
    row = prof.iloc[0]
    assert row["outlay_yen"] == pytest.approx(15_000.0)
    assert row["net_yen"] == pytest.approx(5_000.0)
    assert row["peak_funding_yen"] == pytest.approx(9_000.0)
    assert int(row["n_venues"]) == 3

    # SpecNotFrozen check
    reg = Registry(tmp_path / "japan.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    spec = ds3.build_v3_spec(quarters=("2026Q2", "2026Q3"))
    with pytest.raises(ds3.SpecNotFrozen):
        ds3.require_frozen_v3_spec(reg, spec)
    reg.freeze_family(ds3.FAMILY_ID, spec)
    h = ds3.require_frozen_v3_spec(reg, spec)
    assert len(h) == 64
    reg.verify()

    full_spec = ds3r.study_spec()
    assert full_spec["family_id"] == ds3.FAMILY_ID
    assert full_spec["variant_count"] == 22
