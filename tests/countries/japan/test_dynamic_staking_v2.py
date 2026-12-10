"""Tests for #1371: Dynamic concave-impact covariance staking v2 with 2x Bracket wheeling
and ¥10,000 vs ¥20,000 caps across the locked 4-pool universe."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app as cli_app
from horsetrack.core import env, paths
from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import dynamic_staking_v2_run as ds2r
from horsetrack.countries.japan.studies import subregime_dutching as sd

EXPECTED_12_VARIANTS = frozenset(
    {
        "flat_1000:w2b2:k0.0",
        "flat_1000:w2b2:k0.5",
        "concave_kelly_moderate:cap10000:w2b2:k0.0",
        "concave_kelly_moderate:cap10000:w2b2:k0.5",
        "concave_kelly_moderate:cap20000:w2b2:k0.0",
        "concave_kelly_moderate:cap20000:w2b2:k0.5",
        "concave_kelly_aggressive:cap10000:w2b2:k0.0",
        "concave_kelly_aggressive:cap10000:w2b2:k0.5",
        "concave_kelly_aggressive:cap20000:w2b2:k0.0",
        "concave_kelly_aggressive:cap20000:w2b2:k0.5",
        "concave_kelly_aggressive:cap10000:w2b1:k0.0",
        "concave_kelly_aggressive:cap20000:w2b1:k0.0",
    }
)


def _cand_row(
    *,
    pool: str = "WIN",
    ticket_key: str = "h1",
    horse_ids: str = "h1",
    ev_meta_post: float = 1.15,
    se_meta_est: float = 0.03,
    sd_ticket: float = 2.2,
    odds_eff_d: float = 4.5,
    odds_band: str | None = None,
    v_hat_pool: float = 180_000_000.0,
    payout_rate_race: float | None = None,
    conf_dml: float = 0.85,
    ev_cal: float = 1.10,
    cell_shrunk_ret_oof: float = 115.0,
    top_cell_shrunk_ret_oof: float = 115.0,
    k_places: int = 3,
    is_jump: bool = False,
    floor_bound: bool = False,
) -> dict[str, Any]:
    rate = (
        float(payout_rate_race)
        if payout_rate_race is not None
        else (0.80 if pool in ("WIN", "PLACE") else 0.775)
    )
    band = (
        odds_band
        if odds_band is not None
        else (
            "lt6x"
            if odds_eff_d < 6.0
            else ("6_15x" if odds_eff_d < 15.0 else ("15_30x" if odds_eff_d < 30.0 else "ge30x"))
        )
    )
    return {
        "pool": pool,
        "ticket_key": ticket_key,
        "horse_ids": horse_ids,
        "ev_meta_post": float(ev_meta_post),
        "se_meta_est": float(se_meta_est),
        "sd_ticket": float(sd_ticket),
        "odds_eff_d": float(odds_eff_d),
        "odds_band": band,
        "v_hat_pool": float(v_hat_pool),
        "payout_rate_race": rate,
        "conf_dml": float(conf_dml),
        "ev_raw": float(ev_meta_post) + 0.02,
        "ev_cal": float(ev_cal),
        "cell_shrunk_ret_oof": float(cell_shrunk_ret_oof),
        "top_cell_shrunk_ret_oof": float(top_cell_shrunk_ret_oof),
        "k_places": int(k_places),
        "is_jump": bool(is_jump),
        "floor_bound": bool(floor_bound),
    }


def _equal_bracket_card() -> cp.RaceOrderingCard:
    """9-runner card with identical ordering strength on brackets 1..4 so P(1,2)==P(1,3)==P(3,4)."""
    return cp.RaceOrderingCard(
        u=np.array([1.0, 1.0, 1.0, 1.0, -0.4, -0.6, -0.8, -1.0, -1.2], dtype=float),
        gammas=(0.85, 0.72),
        horse_ids=tuple(f"h{i + 1}" for i in range(9)),
        horse_nos=np.arange(1, 10, dtype=int),
        brackets=np.array([1, 2, 3, 4, 5, 6, 7, 8, 8], dtype=int),
        k_places=3,
    )


def _synth_dynamic_staking_v2_inputs(
    *,
    quarters: tuple[str, ...] = ("2021Q4", "2022Q1", "2022Q2"),
    days_per_quarter: int = 4,
    seed: int = 1371,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Synthetic `{decision: meta_calibrated_candidates}` and `{decision: runner_ordering_cards}`
    spanning 3-venue Saturdays across the locked 4-pool universe with:
    - high-conviction deep-pool `WIN` / `PLACE` contenders that scale past ¥10,000 under ¥20k cap
    - rescued low-variance `< 6x` `WIN` overlays (`1.0 < R_lcb < 1.03`, `ev_cal < 1.03`,
      `cell_shrunk_ret_oof < 100`)
    - 2 disjoint `BRACKET_QUINELLA` overlays per race distinguishing `w2b2` vs `w2b1`
    - JRA takeout-boost races (`payout_rate_race = 0.85 / 0.825`)
    - negative `conf_dml` traps (must never be staked).
    """
    rng = np.random.default_rng(seed)
    prev_q = {"2021Q4": "2021Q3", "2022Q1": "2021Q4", "2022Q2": "2022Q1"}
    cand_rows: dict[str, list[dict[str, Any]]] = {"T-3": [], "BET": []}
    ord_rows: dict[str, list[dict[str, Any]]] = {"T-3": [], "BET": []}

    venues = ("TOK", "NAK", "KYO")
    classes = ("DEBUT", "MAIDEN", "C1", "OP_L")
    surfaces = ("turf", "dirt")
    brks = [1, 2, 3, 4, 5, 6, 7, 8, 8]

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        tq = prev_q[q]
        for d_idx in range(days_per_quarter):
            r_date = start + timedelta(days=int(d_idx * 14 + 2))
            for v_idx, venue in enumerate(venues):
                race_no = d_idx * 2 + v_idx + 1
                race_id = f"jra:{r_date.isoformat()}:{venue}:{race_no:02d}"
                meeting_id = f"{r_date.isoformat()}:{venue}"

                rc = classes[(d_idx + v_idx) % len(classes)]
                surf = surfaces[(d_idx + v_idx) % 2]
                deb_share = 1.0 if rc == "DEBUT" else 0.0
                sub_reg = sd.classify_sub_regime(rc, surf, deb_share)
                c_tier = (
                    "newcomer_maiden"
                    if rc in ("DEBUT", "MAIDEN")
                    else ("open_graded" if rc == "OP_L" else "allowance_conditions")
                )
                is_boost = (d_idx + v_idx) % 3 == 0

                n_run = 9
                u_true = np.array(
                    [1.30, 1.05, 0.90, 0.75, -0.10, -0.40, -0.70, -0.95, -1.20], dtype=float
                )
                p_true = np.exp(u_true - u_true.max())
                p_true /= p_true.sum()
                top3 = rng.choice(n_run, size=3, replace=False, p=p_true)
                fin = np.full(n_run, 6, dtype=int)
                fin[top3[0]], fin[top3[1]], fin[top3[2]] = 1, 2, 3
                top2_brks = {brks[top3[0]], brks[top3[1]]}

                for dec in ("T-3", "BET"):
                    for i in range(n_run):
                        ord_rows[dec].append(
                            {
                                "race_id": race_id,
                                "horse_id": f"jra:{race_id}:h{i + 1}",
                                "horse_no": i + 1,
                                "bracket": brks[i],
                                "u": float(u_true[i]),
                                "gamma_2": 0.85,
                                "gamma_3": 0.72,
                                "k_places": 3,
                            }
                        )

                    rate_wp = 0.85 if is_boost else 0.80
                    rate_pair = 0.825 if is_boost else 0.775
                    specs = [
                        # 1. High-conviction deep-pool WIN (<6x) -> scales past ¥10k under ¥20k cap
                        (
                            "WIN",
                            f"jra:{race_id}:h1",
                            f"jra:{race_id}:h1",
                            bool(fin[0] == 1),
                            3.4,
                            "lt6x",
                            1.65,
                            1.24,
                            0.02,
                            1.20,
                            118.0,
                            0.95,
                            rate_wp,
                            280_000_000.0,
                        ),
                        # 2. Rescued low-variance <6x WIN overlay: 1.0 < R_lcb < 1.03,
                        #    deliberately ev_cal < 1.03 and cell_shrunk_ret_oof < 100
                        (
                            "WIN",
                            f"jra:{race_id}:h2",
                            f"jra:{race_id}:h2",
                            bool(fin[1] == 1),
                            4.2,
                            "lt6x",
                            1.80,
                            1.024,
                            0.008,
                            0.98,
                            92.0,
                            0.80,
                            rate_wp,
                            240_000_000.0,
                        ),
                        # 3. Negative DML trap -> must NEVER be staked
                        (
                            "WIN",
                            f"jra:{race_id}:h5",
                            f"jra:{race_id}:h5",
                            False,
                            4.5,
                            "lt6x",
                            2.0,
                            1.35,
                            0.02,
                            1.30,
                            125.0,
                            -0.50,
                            rate_wp,
                            240_000_000.0,
                        ),
                        # 4. First BRACKET_QUINELLA overlay (1,2)
                        (
                            "BRACKET_QUINELLA",
                            "1,2",
                            f"jra:{race_id}:h1|jra:{race_id}:h2",
                            bool(top2_brks == {1, 2}),
                            7.2,
                            "6_15x",
                            2.6,
                            1.16,
                            0.04,
                            1.12,
                            116.0,
                            0.75,
                            rate_pair,
                            14_000_000.0,
                        ),
                        # 5. Second disjoint BRACKET_QUINELLA overlay (3,4) for 2x wheeling
                        (
                            "BRACKET_QUINELLA",
                            "3,4",
                            f"jra:{race_id}:h3|jra:{race_id}:h4",
                            bool(top2_brks == {3, 4}),
                            8.4,
                            "6_15x",
                            2.8,
                            1.14,
                            0.04,
                            1.10,
                            114.0,
                            0.70,
                            rate_pair,
                            14_000_000.0,
                        ),
                        # 6. Deep-pool PLACE overlay
                        (
                            "PLACE",
                            f"jra:{race_id}:h3",
                            f"jra:{race_id}:h3",
                            bool(fin[2] <= 3),
                            2.1,
                            "lt6x",
                            1.15,
                            1.18,
                            0.02,
                            1.14,
                            115.0,
                            0.85,
                            rate_wp,
                            210_000_000.0,
                        ),
                        # 7. QUINELLA overlay
                        (
                            "QUINELLA",
                            "1,2",
                            f"jra:{race_id}:h1|jra:{race_id}:h2",
                            bool({top3[0], top3[1]} == {0, 1}),
                            8.8,
                            "6_15x",
                            3.0,
                            1.13,
                            0.045,
                            1.10,
                            114.0,
                            0.65,
                            rate_pair,
                            68_000_000.0,
                        ),
                    ]
                    for (
                        pool,
                        tk,
                        h_ids,
                        hit,
                        o_d,
                        o_band,
                        sd_t,
                        ev_mp,
                        se_me,
                        ev_c,
                        cell_r,
                        c_dml,
                        p_rate,
                        v_pool,
                    ) in specs:
                        cand_rows[dec].append(
                            {
                                "race_id": race_id,
                                "race_date": pd.Timestamp(r_date),
                                "quarter": q,
                                "train_end_quarter": tq,
                                "meeting_id": meeting_id,
                                "class_tier": c_tier,
                                "surface": surf,
                                "sub_regime": sub_reg,
                                "fine_class": rc,
                                "weight_type": "set",
                                "is_filly_only": 0.0,
                                "rno_band": "R05_R08",
                                "venue_tier": "major4",
                                "field_band": "small_le11",
                                "pool": pool,
                                "ticket_key": tk,
                                "horse_ids": h_ids,
                                "q_pool_d": float(np.clip(p_rate / o_d, 1e-4, 0.95)),
                                "odds_eff_d": o_d,
                                "odds_band": o_band,
                                "v_hat_pool": v_pool,
                                "pool_yen": v_pool * 1.04,
                                "payout_rate_race": p_rate,
                                "k_places": 3,
                                "ev_raw": ev_mp + 0.02,
                                "ev_cal": ev_c,
                                "ev_meta_post": ev_mp,
                                "se_meta_est": se_me,
                                "sd_ticket": sd_t,
                                "conf_dml": c_dml,
                                "agree_score": 0.35,
                                "flow_align": 0.02,
                                "intraday_draw_ae": 1.0,
                                "intraday_front_ae": 1.0,
                                "kappa_pair_oof": 0.03,
                                "sigma_drift": 0.04,
                                "cell_shrunk_ret_oof": cell_r,
                                "hit": hit,
                                "dividend": (
                                    float(np.floor(o_d * 100.0 / 10.0) * 10.0) if hit else np.nan
                                ),
                                "starter": True,
                                "refunded": False,
                                "is_jump": False,
                                "floor_bound": False,
                            }
                        )

    return (
        {d: pd.DataFrame(rows) for d, rows in cand_rows.items()},
        {d: pd.DataFrame(rows) for d, rows in ord_rows.items()},
    )


def test_constants_and_frozen_12_variant_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1371 contract: family constants, locked 4-pool universe, ¥100 grid with ¥10k/¥20k caps,
    exact 12 frozen variants, and CI-safe study_spec with HORSETRACK_DATA_DIR unset."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")

    assert ds2.FAMILY_ID == "japan-dynamic-staking-v2"
    assert ds2.LOCKED_POOLS == ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")
    assert ds2.MIN_STAKE_YEN == 100
    assert ds2.STAKE_STEP_YEN == 100
    assert tuple(ds2.MAX_STAKE_CAPS_YEN) == (10_000, 20_000)
    assert issubclass(ds2.SpecNotFrozen, Exception)

    v_specs = ds2.all_variant_specs()
    assert len(v_specs) == 12

    spec_direct = ds2.build_spec(
        quarters=("2021Q4", "2022Q1", "2022Q2"),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1371},
        upstream_ref={"meta_cal_family": "japan-regime-meta-calibrator-v1"},
    )
    spec_run = ds2r.study_spec(
        quarters=("2021Q4", "2022Q1", "2022Q2"),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1371},
    )
    for spec in (spec_direct, spec_run):
        assert spec["family_id"] == "japan-dynamic-staking-v2"
        assert tuple(spec["pools"]) == ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")
        assert spec["min_stake_yen"] == 100
        assert spec["stake_step_yen"] == 100
        assert tuple(spec["max_stake_caps_yen"]) == (10_000, 20_000)
        assert set(spec["variants"]) == EXPECTED_12_VARIANTS
        assert len(spec["variants"]) == 12
        assert set(spec["inference"]["family"]["rules"]) == EXPECTED_12_VARIANTS
        assert spec["inference"]["family"]["stepm_fwer"] == pytest.approx(0.05)


def test_stake_grid_10k_vs_20k_scaling_thin_pool_cap_and_unified_lcb_gate() -> None:
    """#1371 test 1: ¥100-anchored grid for both ¥10,000 and ¥20,000 caps, deep-pool WIN/PLACE
    scaling past ¥10,000 under ¥20k cap, thin BRACKET_QUINELLA concave self-cap strictly < ¥10,000,
    per-race payout_rate_race backing lift, and unified R_lcb > 1.0 rescue of < 6x WIN overlays
    with 1.0 < R_lcb < 1.03 (no 1.03 step-PAV cliff or binary cell veto)."""
    policies = ("flat_1000", "concave_kelly_moderate", "concave_kelly_aggressive")

    # 1. Non-positive LCB edge, non-positive conf_dml, jump, or floor_bound -> exact ¥0
    bad_cases = [
        (_cand_row(ev_meta_post=1.00, se_meta_est=0.02), 0.0),
        (_cand_row(ev_meta_post=0.95, se_meta_est=0.02), 0.0),
        # R_lcb = 1.02 - 0.5 * 0.05 = 0.995 <= 1.0
        (_cand_row(ev_meta_post=1.02, se_meta_est=0.05), 0.5),
        (_cand_row(ev_meta_post=1.22, conf_dml=0.0), 0.0),
        (_cand_row(ev_meta_post=1.22, conf_dml=-0.25), 0.0),
        (_cand_row(ev_meta_post=1.22, is_jump=True), 0.0),
        (_cand_row(ev_meta_post=1.22, floor_bound=True), 0.0),
    ]
    for row, kap in bad_cases:
        df_bad = pd.DataFrame([row])
        for pol in policies:
            for cap in (10_000, 20_000):
                s = ds2.solve_race_stakes_v2(df_bad, policy=pol, kappa_lcb=kap, max_stake_yen=cap)
                assert int(s[0]) == 0

    # 2. Unified R_lcb > 1.0 gating rescues low-variance < 6x WIN overlay with 1.0 < R_lcb < 1.03
    #    even when legacy ev_cal < 1.03 and cell_shrunk_ret_oof < 100
    rescued_win = pd.DataFrame(
        [
            _cand_row(
                pool="WIN",
                ticket_key="h_rescue",
                horse_ids="h_rescue",
                odds_eff_d=3.4,
                odds_band="lt6x",
                sd_ticket=1.4,
                ev_meta_post=1.022,
                se_meta_est=0.01,
                ev_cal=0.98,
                cell_shrunk_ret_oof=91.0,
                top_cell_shrunk_ret_oof=91.0,
                conf_dml=0.80,
                v_hat_pool=250_000_000.0,
            )
        ]
    )
    for pol in ("concave_kelly_moderate", "concave_kelly_aggressive"):
        for cap in (10_000, 20_000):
            s_k0 = int(
                ds2.solve_race_stakes_v2(rescued_win, policy=pol, kappa_lcb=0.0, max_stake_yen=cap)[
                    0
                ]
            )
            s_k05 = int(
                ds2.solve_race_stakes_v2(rescued_win, policy=pol, kappa_lcb=0.5, max_stake_yen=cap)[
                    0
                ]
            )
            assert 100 <= s_k0 <= cap and s_k0 % 100 == 0
            assert 100 <= s_k05 <= s_k0 and s_k05 % 100 == 0

    # Tightening kappa_lcb on a marginal overlay drops R_lcb below 1.0 -> exact ¥0
    marginal = pd.DataFrame(
        [_cand_row(pool="WIN", odds_eff_d=3.6, sd_ticket=1.4, ev_meta_post=1.02, se_meta_est=0.05)]
    )
    assert (
        int(
            ds2.solve_race_stakes_v2(
                marginal, policy="concave_kelly_moderate", kappa_lcb=0.0, max_stake_yen=10_000
            )[0]
        )
        >= 100
    )
    assert (
        int(
            ds2.solve_race_stakes_v2(
                marginal, policy="concave_kelly_moderate", kappa_lcb=0.5, max_stake_yen=10_000
            )[0]
        )
        == 0
    )

    # 3. High-conviction deep-pool WIN and PLACE contenders scale past ¥10,000 up to ¥20,000
    #    under max_stake_yen=20_000 while remaining capped at ¥10,000 under max_stake_yen=10_000
    deep_contenders = (
        _cand_row(
            pool="WIN",
            ticket_key="h_deep_win",
            horse_ids="h_deep_win",
            odds_eff_d=3.2,
            sd_ticket=1.5,
            ev_meta_post=1.28,
            se_meta_est=0.02,
            v_hat_pool=320_000_000.0,
        ),
        _cand_row(
            pool="PLACE",
            ticket_key="h_deep_place",
            horse_ids="h_deep_place",
            odds_eff_d=2.1,
            sd_ticket=1.05,
            ev_meta_post=1.22,
            se_meta_est=0.02,
            v_hat_pool=260_000_000.0,
        ),
    )
    for row in deep_contenders:
        df_hi = pd.DataFrame([row])
        s_10k = int(
            ds2.solve_race_stakes_v2(
                df_hi, policy="concave_kelly_aggressive", kappa_lcb=0.0, max_stake_yen=10_000
            )[0]
        )
        s_20k = int(
            ds2.solve_race_stakes_v2(
                df_hi, policy="concave_kelly_aggressive", kappa_lcb=0.0, max_stake_yen=20_000
            )[0]
        )
        assert 100 <= s_10k <= 10_000 and s_10k % 100 == 0
        assert 10_000 < s_20k <= 20_000 and s_20k % 100 == 0

    # 4. Monotonicity in edge under both caps
    for cap in (10_000, 20_000):
        edges = (1.02, 1.09, 1.24)
        s_edges = [
            int(
                ds2.solve_race_stakes_v2(
                    pd.DataFrame(
                        [_cand_row(ev_meta_post=e, sd_ticket=2.0, v_hat_pool=250_000_000.0)]
                    ),
                    policy="concave_kelly_moderate",
                    kappa_lcb=0.0,
                    max_stake_yen=cap,
                )[0]
            )
            for e in edges
        ]
        assert all(100 <= s <= cap and s % 100 == 0 for s in s_edges)
        assert s_edges[0] <= s_edges[1] <= s_edges[2]
        assert s_edges[0] < s_edges[2]

    # 5. Thin BRACKET_QUINELLA pool self-caps strictly below ¥10,000 even under ¥20,000 cap
    #    V_hat = 1.8M, odds = 25.0, r = 0.775 -> w_i = 55,800; marginal gain turns <= 0 near ¥3,253
    thin_waku = pd.DataFrame(
        [
            _cand_row(
                pool="BRACKET_QUINELLA",
                ticket_key="1,2",
                horse_ids="h1|h2",
                odds_eff_d=25.0,
                sd_ticket=3.2,
                ev_meta_post=1.12,
                se_meta_est=0.02,
                v_hat_pool=1_800_000.0,
                payout_rate_race=0.775,
            )
        ]
    )
    for cap in (10_000, 20_000):
        s_thin = int(
            ds2.solve_race_stakes_v2(
                thin_waku, policy="concave_kelly_aggressive", kappa_lcb=0.0, max_stake_yen=cap
            )[0]
        )
        assert 100 <= s_thin <= 3_500 < 10_000 and s_thin % 100 == 0

    # 6. Higher per-race payout_rate_race boosts implied backing w_i on thin pool -> larger stake
    waku_base_r = pd.DataFrame(
        [
            _cand_row(
                pool="BRACKET_QUINELLA",
                ticket_key="1,2",
                horse_ids="h1|h2",
                odds_eff_d=15.0,
                sd_ticket=2.0,
                ev_meta_post=1.15,
                se_meta_est=0.02,
                v_hat_pool=1_200_000.0,
                payout_rate_race=0.775,
            )
        ]
    )
    waku_boost_r = waku_base_r.copy()
    waku_boost_r["payout_rate_race"] = 0.85
    s_base_r = int(
        ds2.solve_race_stakes_v2(
            waku_base_r, policy="concave_kelly_aggressive", kappa_lcb=0.0, max_stake_yen=20_000
        )[0]
    )
    s_boost_r = int(
        ds2.solve_race_stakes_v2(
            waku_boost_r, policy="concave_kelly_aggressive", kappa_lcb=0.0, max_stake_yen=20_000
        )[0]
    )
    assert s_boost_r > s_base_r


def test_2x_bracket_wheeling_covariance_waku_ablation_and_joint_s_pool() -> None:
    """#1371 test 2: Disjoint BRACKET_QUINELLA pairs (1,2)&(3,4) receive strictly larger combined
    stake than overlapping (1,2)&(1,3) of equal single-ticket edge/SD; max_waku_dutch=1 caps at 1
    while max_waku_dutch=2 wheels 2; joint S_pool = s_1 + s_2 enters expected dividend inside the
    solver; excluded pools fail closed."""
    card = _equal_bracket_card()

    # 1. Overlapping (1,2)&(1,3) vs disjoint (1,2)&(3,4) with identical standalone parameters
    common = {
        "pool": "BRACKET_QUINELLA",
        "ev_meta_post": 1.10,
        "se_meta_est": 0.45,
        "sd_ticket": 1.8,
        "odds_eff_d": 7.0,
        "v_hat_pool": 120_000_000.0,
        "payout_rate_race": 0.775,
        "conf_dml": 0.85,
    }
    overlap_df = pd.DataFrame(
        [
            _cand_row(ticket_key="1,2", horse_ids="h1|h2", **common),
            _cand_row(ticket_key="1,3", horse_ids="h1|h3", **common),
        ]
    )
    disjoint_df = pd.DataFrame(
        [
            _cand_row(ticket_key="1,2", horse_ids="h1|h2", **common),
            _cand_row(ticket_key="3,4", horse_ids="h3|h4", **common),
        ]
    )

    for pol, cap in (("concave_kelly_moderate", 10_000), ("concave_kelly_aggressive", 20_000)):
        s_over = ds2.solve_race_stakes_v2(
            overlap_df,
            ord_card=card,
            policy=pol,
            kappa_lcb=0.0,
            max_stake_yen=cap,
            max_waku_dutch=2,
        )
        s_disj = ds2.solve_race_stakes_v2(
            disjoint_df,
            ord_card=card,
            policy=pol,
            kappa_lcb=0.0,
            max_stake_yen=cap,
            max_waku_dutch=2,
        )
        assert bool((s_over >= 100).all()) and bool((s_disj >= 100).all())
        assert int(s_disj.sum()) > int(s_over.sum()), (
            f"{pol} cap={cap}: disjoint {s_disj.tolist()} should strictly exceed "
            f"overlapping {s_over.tolist()}"
        )

    # 2. max_waku_dutch=1 (w2b1) vs max_waku_dutch=2 (w2b2) on 3 eligible BRACKET_QUINELLA cands
    three_waku = pd.DataFrame(
        [
            _cand_row(
                pool="BRACKET_QUINELLA",
                ticket_key="1,2",
                horse_ids="h1|h2",
                ev_meta_post=1.18,
                se_meta_est=0.03,
                sd_ticket=2.4,
                odds_eff_d=6.5,
                v_hat_pool=40_000_000.0,
            ),
            _cand_row(
                pool="BRACKET_QUINELLA",
                ticket_key="3,4",
                horse_ids="h3|h4",
                ev_meta_post=1.15,
                se_meta_est=0.03,
                sd_ticket=2.4,
                odds_eff_d=7.0,
                v_hat_pool=40_000_000.0,
            ),
            _cand_row(
                pool="BRACKET_QUINELLA",
                ticket_key="5,6",
                horse_ids="h5|h6",
                ev_meta_post=1.12,
                se_meta_est=0.03,
                sd_ticket=2.4,
                odds_eff_d=8.0,
                v_hat_pool=40_000_000.0,
            ),
        ]
    )
    s_b1 = ds2.solve_race_stakes_v2(
        three_waku,
        ord_card=card,
        policy="concave_kelly_aggressive",
        kappa_lcb=0.0,
        max_stake_yen=20_000,
        max_waku_dutch=1,
    )
    s_b2 = ds2.solve_race_stakes_v2(
        three_waku,
        ord_card=card,
        policy="concave_kelly_aggressive",
        kappa_lcb=0.0,
        max_stake_yen=20_000,
        max_waku_dutch=2,
    )
    assert int((s_b1 > 0).sum()) == 1
    assert int((s_b2 > 0).sum()) == 2

    # max_win_dutch=2 caps WIN at 2 tickets when 3 eligible WIN contenders are supplied
    three_win = pd.DataFrame(
        [
            _cand_row(
                pool="WIN", ticket_key="h1", horse_ids="h1", ev_meta_post=1.20, sd_ticket=2.0
            ),
            _cand_row(
                pool="WIN", ticket_key="h2", horse_ids="h2", ev_meta_post=1.16, sd_ticket=2.0
            ),
            _cand_row(
                pool="WIN", ticket_key="h3", horse_ids="h3", ev_meta_post=1.12, sd_ticket=2.0
            ),
        ]
    )
    s_w2 = ds2.solve_race_stakes_v2(
        three_win,
        ord_card=card,
        policy="concave_kelly_moderate",
        kappa_lcb=0.0,
        max_stake_yen=10_000,
        max_win_dutch=2,
    )
    assert int((s_w2 > 0).sum()) == 2

    # 3. Joint S_pool = s_1 + s_2 inside solver: with diagonal precomputed_cov (zero off-diag cov)
    #    on a thin pool, adding a same-pool sibling changes ticket 1's optimal stake vs ticket 1
    #    alone, whereas adding a different-pool ticket leaves ticket 1's stake unchanged.
    thin_t1 = _cand_row(
        pool="BRACKET_QUINELLA",
        ticket_key="1,2",
        horse_ids="h1|h2",
        ev_meta_post=1.15,
        se_meta_est=0.01,
        sd_ticket=1.8,
        odds_eff_d=4.0,
        v_hat_pool=250_000.0,
        payout_rate_race=0.775,
    )
    thin_t2_same = _cand_row(
        pool="BRACKET_QUINELLA",
        ticket_key="3,4",
        horse_ids="h3|h4",
        ev_meta_post=1.15,
        se_meta_est=0.01,
        sd_ticket=1.8,
        odds_eff_d=4.0,
        v_hat_pool=250_000.0,
        payout_rate_race=0.775,
    )
    thin_t2_other = _cand_row(
        pool="WIN",
        ticket_key="h5",
        horse_ids="h5",
        ev_meta_post=1.15,
        se_meta_est=0.01,
        sd_ticket=1.8,
        odds_eff_d=4.0,
        v_hat_pool=250_000.0,
        payout_rate_race=0.80,
    )
    diag1 = np.array([[1.8**2]], dtype=float)
    diag2 = np.diag([1.8**2, 1.8**2]).astype(float)

    s_alone = ds2.solve_race_stakes_v2(
        pd.DataFrame([thin_t1]),
        precomputed_cov=diag1,
        policy="concave_kelly_aggressive",
        kappa_lcb=0.0,
        max_stake_yen=20_000,
        max_waku_dutch=2,
    )
    s_other = ds2.solve_race_stakes_v2(
        pd.DataFrame([thin_t1, thin_t2_other]),
        precomputed_cov=diag2,
        policy="concave_kelly_aggressive",
        kappa_lcb=0.0,
        max_stake_yen=20_000,
        max_waku_dutch=2,
    )
    s_same = ds2.solve_race_stakes_v2(
        pd.DataFrame([thin_t1, thin_t2_same]),
        precomputed_cov=diag2,
        policy="concave_kelly_aggressive",
        kappa_lcb=0.0,
        max_stake_yen=20_000,
        max_waku_dutch=2,
    )
    assert int(s_alone[0]) >= 100 and int(s_same[1]) >= 100
    assert int(s_other[0]) == int(s_alone[0])
    assert int(s_same[0]) != int(s_alone[0])

    # 4. Excluded exotic pools fail closed in solve_race_stakes_v2
    for banned in ("WIDE", "TRIO", "FORECAST"):
        bad_df = pd.DataFrame([_cand_row(pool=banned)])
        with pytest.raises(ValueError, match="locked pools"):
            ds2.solve_race_stakes_v2(bad_df, policy="concave_kelly_moderate", max_stake_yen=10_000)


def test_settlement_v2_20k_cap_joint_s_pool_payout_rate_boost_refunds_and_locked_pools() -> None:
    """#1371 test 3: settle_dynamic_tickets_v2 supports ¥100..¥20,000 grid, dilutes monotonically
    across all 4 pools, applies exact multi-ticket S_pool dilution and per-race payout_rate_race
    JRA boosts, refunds exact stake_yen without inflating active S_pool, and rejects bad pools."""

    def _ticket(
        *,
        race_id: str = "jra:2025-05-01:TOK:01",
        pool: str = "WIN",
        ticket_key: str = "h1",
        stake_yen: float = 10_000.0,
        hit: bool = True,
        dividend: float = 2400.0,
        pool_yen: float = 1_500_000.0,
        payout_rate_race: float | None = None,
        k_places: int = 3,
        starter: bool = True,
        refunded: bool = False,
    ) -> dict[str, Any]:
        rate = (
            float(payout_rate_race)
            if payout_rate_race is not None
            else (0.80 if pool in ("WIN", "PLACE") else 0.775)
        )
        return {
            "race_id": race_id,
            "pool": pool,
            "ticket_key": ticket_key,
            "stake_yen": float(stake_yen),
            "hit": bool(hit),
            "dividend": float(dividend) if hit else np.nan,
            "pool_yen": float(pool_yen),
            "v_hat_pool": float(pool_yen),
            "payout_rate_race": rate,
            "k_places": int(k_places),
            "starter": bool(starter),
            "refunded": bool(refunded),
        }

    # 1. Monotonic stake-dependent dilution across (¥100, ¥5,000, ¥10,000, ¥20,000) on all 4 pools
    for pool, tk, div, pyen in (
        ("WIN", "h1", 2400.0, 2_000_000.0),
        ("PLACE", "h1", 800.0, 1_200_000.0),
        ("BRACKET_QUINELLA", "1,2", 2500.0, 1_500_000.0),
        ("QUINELLA", "1,2", 3200.0, 2_500_000.0),
    ):
        rets = []
        for s_yen in (100.0, 5_000.0, 10_000.0, 20_000.0):
            row_df = pd.DataFrame(
                [_ticket(pool=pool, ticket_key=tk, stake_yen=s_yen, dividend=div, pool_yen=pyen)]
            )
            rec = ds2.settle_dynamic_tickets_v2(row_df)
            rets.append(100.0 * float(rec[0]) / s_yen)
        assert rets[3] <= rets[2] <= rets[1] <= rets[0]
        assert rets[3] < rets[0]
        assert rets[3] < rets[2]

    # 2. Multi-ticket S_pool = s_1 + s_2 dilution across single-winner pools (WIN, WAKU, QUINELLA)
    for pool, tk, r_base in (
        ("WIN", "h1", 0.80),
        ("BRACKET_QUINELLA", "1,2", 0.775),
        ("QUINELLA", "1,2", 0.775),
    ):
        t_win = _ticket(
            pool=pool,
            ticket_key=tk,
            stake_yen=10_000.0,
            hit=True,
            dividend=2000.0,
            pool_yen=400_000.0,
            payout_rate_race=r_base,
        )
        t_lose_same = _ticket(
            pool=pool,
            ticket_key="h2" if pool == "WIN" else "3,4",
            stake_yen=20_000.0,
            hit=False,
            pool_yen=400_000.0,
            payout_rate_race=r_base,
        )
        t_lose_other_race = _ticket(
            race_id="jra:2025-05-01:TOK:02",
            pool=pool,
            ticket_key="h2" if pool == "WIN" else "3,4",
            stake_yen=20_000.0,
            hit=False,
            pool_yen=400_000.0,
            payout_rate_race=r_base,
        )
        rec_alone = ds2.settle_dynamic_tickets_v2(pd.DataFrame([t_win]))
        rec_other = ds2.settle_dynamic_tickets_v2(pd.DataFrame([t_win, t_lose_other_race]))
        rec_joint = ds2.settle_dynamic_tickets_v2(pd.DataFrame([t_win, t_lose_same]))

        # Different-race sibling has zero effect; same-pool sibling raises S_pool -> higher rebate
        assert float(rec_other[0]) == pytest.approx(float(rec_alone[0]), abs=1e-9)
        assert float(rec_joint[0]) > float(rec_alone[0])
        assert float(rec_joint[1]) == 0.0

    # Multi-ticket S_pool in PLACE: losing sibling lifts payout; winning sibling dilutes further
    pl_hit1 = _ticket(
        pool="PLACE",
        ticket_key="h1",
        stake_yen=20_000.0,
        hit=True,
        dividend=800.0,
        pool_yen=900_000.0,
        payout_rate_race=0.80,
    )
    pl_lose2 = _ticket(
        pool="PLACE",
        ticket_key="h2",
        stake_yen=20_000.0,
        hit=False,
        pool_yen=900_000.0,
        payout_rate_race=0.80,
    )
    pl_hit2 = _ticket(
        pool="PLACE",
        ticket_key="h2",
        stake_yen=20_000.0,
        hit=True,
        dividend=800.0,
        pool_yen=900_000.0,
        payout_rate_race=0.80,
    )
    rec_pl_alone = ds2.settle_dynamic_tickets_v2(pd.DataFrame([pl_hit1]))
    rec_pl_plus_lose = ds2.settle_dynamic_tickets_v2(pd.DataFrame([pl_hit1, pl_lose2]))
    rec_pl_plus_win = ds2.settle_dynamic_tickets_v2(pd.DataFrame([pl_hit1, pl_hit2]))
    assert float(rec_pl_plus_lose[0]) > float(rec_pl_alone[0])
    assert float(rec_pl_plus_win[0]) < float(rec_pl_plus_lose[0])

    # 3. Exact per-race payout_rate_race JRA boost: higher payout_rate_race -> strictly less
    #    dilution (higher adjusted payout) across all 4 locked pools at identical dividend/V/stake
    boost_cases = (
        ("WIN", "h1", 2400.0, 1_500_000.0, 0.80, 0.85),
        ("PLACE", "h1", 800.0, 900_000.0, 0.80, 0.85),
        ("BRACKET_QUINELLA", "1,2", 2400.0, 1_500_000.0, 0.775, 0.825),
        ("QUINELLA", "1,2", 2400.0, 1_500_000.0, 0.775, 0.825),
    )
    for pool, tk, div, pyen, r_base, r_boost in boost_cases:
        rec_base = ds2.settle_dynamic_tickets_v2(
            pd.DataFrame(
                [
                    _ticket(
                        pool=pool,
                        ticket_key=tk,
                        stake_yen=20_000.0,
                        hit=True,
                        dividend=div,
                        pool_yen=pyen,
                        payout_rate_race=r_base,
                    )
                ]
            )
        )
        rec_boost = ds2.settle_dynamic_tickets_v2(
            pd.DataFrame(
                [
                    _ticket(
                        pool=pool,
                        ticket_key=tk,
                        stake_yen=20_000.0,
                        hit=True,
                        dividend=div,
                        pool_yen=pyen,
                        payout_rate_race=r_boost,
                    )
                ]
            )
        )
        assert float(rec_boost[0]) > float(rec_base[0]), (
            f"{pool}: boosted payout_rate_race={r_boost} ({rec_boost[0]}) must strictly exceed "
            f"base={r_base} ({rec_base[0]})"
        )

    # 4. Exact refunds return exact stake_yen (including > ¥10k) and do not inflate active S_pool
    t_win_waku = _ticket(
        pool="BRACKET_QUINELLA",
        ticket_key="1,2",
        stake_yen=10_000.0,
        hit=True,
        dividend=2000.0,
        pool_yen=400_000.0,
        payout_rate_race=0.775,
    )
    t_ref_scratch = _ticket(
        pool="BRACKET_QUINELLA",
        ticket_key="3,4",
        stake_yen=14_700.0,
        hit=False,
        pool_yen=400_000.0,
        starter=False,
        refunded=False,
    )
    t_ref_pool = _ticket(
        race_id="jra:2025-05-01:TOK:02",
        pool="QUINELLA",
        ticket_key="1,2",
        stake_yen=19_500.0,
        hit=False,
        pool_yen=400_000.0,
        starter=True,
        refunded=True,
    )
    rec_only = ds2.settle_dynamic_tickets_v2(pd.DataFrame([t_win_waku]))
    rec_with_refs = ds2.settle_dynamic_tickets_v2(
        pd.DataFrame([t_win_waku, t_ref_scratch, t_ref_pool])
    )
    assert float(rec_with_refs[0]) == pytest.approx(float(rec_only[0]), abs=1e-9)
    assert float(rec_with_refs[1]) == pytest.approx(14_700.0)
    assert float(rec_with_refs[2]) == pytest.approx(19_500.0)

    # 5. Stake grid & cap validation (supports configurable max_stake_yen 10_000 vs 20_000)
    for bad_stake in (50.0, 150.0, -100.0, 20_100.0):
        with pytest.raises(ValueError, match="stake_yen"):
            ds2.settle_dynamic_tickets_v2(pd.DataFrame([_ticket(stake_yen=bad_stake)]))
    with pytest.raises(ValueError, match="stake_yen"):
        ds2.settle_dynamic_tickets_v2(
            pd.DataFrame([_ticket(stake_yen=15_000.0)]), max_stake_yen=10_000
        )

    # 6. Excluded exotic pools fail closed
    for banned in ("WIDE", "TRIO", "FORECAST"):
        with pytest.raises(ValueError, match="locked pools"):
            ds2.settle_dynamic_tickets_v2(pd.DataFrame([_ticket(pool=banned)]))


def test_causal_t3_to_bet_invariance_score_study_run_study_live_bundle_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1371 test 4: Strict T-3 -> BET causality (and BET conditioning on committed T-3 stakes),
    SpecNotFrozen, full 12-variant score_study + SPA/StepM (FWER=0.05) + 3-venue race-day profile,
    end-to-end run_study with HORSETRACK_DATA_DIR='', outside-repo guards, refreshed
    live/2026-12-12-playbook bundle supporting both ¥10k & ¥20k caps, and CLI registration."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands, ords = _synth_dynamic_staking_v2_inputs()
    qs = ("2021Q4", "2022Q1", "2022Q2")

    # 1. Strict T-3 -> BET causal invariance across policies, caps, and waku wheeling modes
    ord_lookup = cp.precompute_race_ordering_lookup(ords)
    cands_pert = {"T-3": cands["T-3"].copy(), "BET": cands["BET"].copy()}
    cands_pert["BET"]["ev_meta_post"] = 1.85
    cands_pert["BET"]["se_meta_est"] = 0.005
    cands_pert["BET"]["v_hat_pool"] = 900_000_000.0
    ords_pert = {"T-3": ords["T-3"].copy(), "BET": ords["BET"].copy()}
    ords_pert["BET"]["u"] = -ords_pert["BET"]["u"] + 3.0
    ord_lookup_pert = cp.precompute_race_ordering_lookup(ords_pert)

    for pol, cap, mw in (
        ("flat_1000", 10_000, 2),
        ("concave_kelly_moderate", 10_000, 2),
        ("concave_kelly_aggressive", 20_000, 2),
        ("concave_kelly_aggressive", 20_000, 1),
    ):
        r_orig = ds2.route_and_size_dynamic_v2(
            cands,
            ord_lookup,
            policy=pol,
            kappa_lcb=0.0,
            max_stake_yen=cap,
            max_win_dutch=2,
            max_waku_dutch=mw,
            scored_quarters=qs,
        )
        r_pert = ds2.route_and_size_dynamic_v2(
            cands_pert,
            ord_lookup_pert,
            policy=pol,
            kappa_lcb=0.0,
            max_stake_yen=cap,
            max_win_dutch=2,
            max_waku_dutch=mw,
            scored_quarters=qs,
        )
        t3_orig = r_orig[r_orig["pass_horizon"] == "T-3"].reset_index(drop=True)
        t3_pert = r_pert[r_pert["pass_horizon"] == "T-3"].reset_index(drop=True)
        assert not t3_orig.empty
        pd.testing.assert_frame_equal(t3_orig, t3_pert)

    # Pass 2 (BET) conditions on committed prior T-3 stake via positive WIN-PLACE covariance
    card = _equal_bracket_card()
    bet_place = pd.DataFrame(
        [
            _cand_row(
                pool="PLACE",
                ticket_key="h1",
                horse_ids="h1",
                ev_meta_post=1.10,
                se_meta_est=0.03,
                sd_ticket=1.6,
                odds_eff_d=2.2,
                v_hat_pool=200_000_000.0,
            )
        ]
    )
    prior_same_horse = pd.DataFrame(
        [
            _cand_row(
                pool="WIN",
                ticket_key="h1",
                horse_ids="h1",
                ev_meta_post=1.20,
                se_meta_est=0.03,
                sd_ticket=2.8,
                odds_eff_d=4.5,
                v_hat_pool=200_000_000.0,
            )
            | {"stake_yen": 12_000.0}
        ]
    )
    s_bet_no_prior = int(
        ds2.solve_race_stakes_v2(
            bet_place,
            prior_tickets=None,
            ord_card=card,
            policy="concave_kelly_moderate",
            kappa_lcb=0.0,
            max_stake_yen=20_000,
        )[0]
    )
    s_bet_with_prior = int(
        ds2.solve_race_stakes_v2(
            bet_place,
            prior_tickets=prior_same_horse,
            ord_card=card,
            policy="concave_kelly_moderate",
            kappa_lcb=0.0,
            max_stake_yen=20_000,
        )[0]
    )
    assert s_bet_with_prior < s_bet_no_prior

    # 2. SpecNotFrozen before freeze_family
    spec = ds2r.study_spec(
        quarters=qs,
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1371},
    )
    reg_unfrozen = Registry(tmp_path / "unfrozen.jsonl", holdout_log=tmp_path / "h0.jsonl")
    with pytest.raises(ds2.SpecNotFrozen):
        ds2.score_study(cands, ords, spec=spec, registry=reg_unfrozen, git_sha="deadbeef")

    # 3. Direct score_study on frozen registry: 12 variants, cap enforcement, w2b1 vs w2b2,
    #    rescued <6x WIN, negative DML exclusion, D7 bootstrap, daily P&L, SPA/StepM
    reg_direct = Registry(tmp_path / "direct.jsonl", holdout_log=tmp_path / "h_direct.jsonl")
    reg_direct.freeze_family(ds2.FAMILY_ID, spec)
    res = ds2.score_study(cands, ords, spec=spec, registry=reg_direct, git_sha="deadbeef")

    assert res.variant_count == 12
    assert len(res.returns) == 12
    assert set(res.returns["variant"].astype(str)) == EXPECTED_12_VARIANTS
    assert res.spa.family_size == 12
    assert res.spa.n_rules == 12
    assert 0.0 <= float(res.spa.pvalue) <= 1.0
    assert res.stepm.family_size == 12
    assert isinstance(res.stepm.superior, list)

    required_ret_cols = {
        "variant",
        "n_bets",
        "n_meetings",
        "return_per_100",
        "lo",
        "hi",
        "total_net_profit_yen",
        "mean_daily_net_profit_yen",
        "max_drawdown_yen",
    }
    assert required_ret_cols.issubset(set(res.returns.columns))

    saw_gt_10k = False
    saw_2x_waku = False
    saw_rescued_win = False
    for v_name in EXPECTED_12_VARIANTS:
        picked = res.selected_by_variant[v_name]
        assert not picked.empty
        assert set(picked["pool"].astype(str)).issubset(set(ds2.LOCKED_POOLS))
        assert bool((picked["conf_dml"].to_numpy(dtype=float) > 0.0).all())
        stakes = picked["stake_yen"].to_numpy(dtype=float)
        assert bool(((stakes >= 100.0) & (stakes % 100.0 == 0.0)).all())

        if v_name.startswith("flat_1000:"):
            assert bool((stakes == 1_000.0).all())
        elif ":cap10000:" in v_name:
            assert float(stakes.max()) <= 10_000.0
        elif ":cap20000:" in v_name:
            assert float(stakes.max()) <= 20_000.0
            if float(stakes.max()) > 10_000.0:
                saw_gt_10k = True

        waku_picked = picked[picked["pool"] == "BRACKET_QUINELLA"]
        waku_per_race = (
            waku_picked.groupby("race_id").size() if not waku_picked.empty else pd.Series(dtype=int)
        )
        if ":w2b1:" in v_name:
            assert waku_per_race.empty or int(waku_per_race.max()) <= 1
        elif ":w2b2:" in v_name and not waku_per_race.empty and int(waku_per_race.max()) == 2:
            saw_2x_waku = True

        rescued = picked[
            (picked["pool"] == "WIN")
            & (picked["odds_band"] == "lt6x")
            & (picked["ev_meta_post"] < 1.03)
        ]
        if not rescued.empty:
            saw_rescued_win = True

    assert saw_gt_10k, "at least one cap20000 variant must scale past ¥10,000 on deep contenders"
    assert saw_2x_waku, "at least one w2b2 variant must wheel 2 BRACKET_QUINELLA tickets in a race"
    assert saw_rescued_win, (
        "unified R_lcb > 1.0 gate must stake rescued <6x WIN (1.0 < R_lcb < 1.03)"
    )

    # 4. End-to-end run_study: outside-repo guards, failed-to-scored parity, report + SPA/StepM
    #    + paper replay + refreshed live/2026-12-12-playbook bundle + leaderboard contract
    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        ds2r.run_study(
            out_dir=env.repo_root() / "_illegal_out_1371",
            live_root=tmp_path / "live_bad1",
            registry=reg,
            spec=spec,
            load=lambda _s: (cands, ords),
        )
    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        ds2r.run_study(
            out_dir=tmp_path / "out_bad2",
            live_root=env.repo_root() / "_illegal_live_1371",
            registry=reg,
            spec=spec,
            load=lambda _s: (cands, ords),
        )

    def _fail(_s: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        raise RuntimeError("dynamic staking v2 load failure")

    with pytest.raises(RuntimeError, match="dynamic staking v2 load failure"):
        ds2r.run_study(
            out_dir=tmp_path / "out",
            live_root=tmp_path / "live",
            registry=reg,
            spec=spec,
            load=_fail,
        )
    assert reg.family_size(ds2.FAMILY_ID) == 12

    outcome = ds2r.run_study(
        out_dir=tmp_path / "out",
        live_root=tmp_path / "live",
        registry=reg,
        spec=spec,
        load=lambda _s: (cands, ords),
    )
    assert outcome.report_path.is_file()
    assert outcome.live_spec_path.is_file()
    assert outcome.paper_replay_path.is_file()
    assert outcome.live_bundle_dir is not None and outcome.live_bundle_dir.is_dir()
    assert outcome.live_bundle_dir.name == "2026-12-12-playbook"

    reg.verify()
    assert reg.family_size(ds2.FAMILY_ID) == 12

    # SPA/StepM JSON
    spa_json = json.loads(
        (outcome.report_path.parent / f"{outcome.report_path.stem}-spa-stepm.json").read_text(
            encoding="utf-8"
        )
    )
    assert spa_json["spa"]["family_size"] == 12
    assert spa_json["spa"]["n_rules"] == 12
    assert spa_json["stepm"]["family_size"] == 12

    # Paper replay parquet
    replay_df = pd.read_parquet(
        outcome.report_path.parent / f"{outcome.report_path.stem}-paper-replay.parquet"
    )
    assert not replay_df.empty
    r_stakes = replay_df["stake_yen"].to_numpy(dtype=float)
    assert bool(((r_stakes >= 100.0) & (r_stakes <= 20_000.0) & (r_stakes % 100.0 == 0.0)).all())

    # Report includes 3-venue race-day profile metrics (daily outlay quantiles, drawdown)
    report_txt = outcome.report_path.read_text(encoding="utf-8").lower()
    for token in ("p50", "p90", "p99", "drawdown"):
        assert token in report_txt

    # Refreshed live/2026-12-12-playbook bundle supports both caps, 4-pool V_hat, dual-stage
    # ordering manifest, and 2D regime meta-calibrator artifacts
    bundle_dir = outcome.live_bundle_dir
    assert (bundle_dir / "live-spec.json").is_file()
    assert (bundle_dir / "pool_depths_vhat.json").is_file()
    assert (bundle_dir / "manifest.json").is_file()

    live_spec_obj = json.loads((bundle_dir / "live-spec.json").read_text(encoding="utf-8"))
    assert tuple(live_spec_obj["max_stake_caps_yen"]) == (10_000, 20_000)
    assert set(live_spec_obj["pools"]) == set(ds2.LOCKED_POOLS)
    assert live_spec_obj["min_stake_yen"] == 100
    assert live_spec_obj["stake_step_yen"] == 100

    vhat_obj = json.loads((bundle_dir / "pool_depths_vhat.json").read_text(encoding="utf-8"))
    assert set(vhat_obj.keys()) == set(ds2.LOCKED_POOLS)

    manifest_obj = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_obj["holdout_days_opened"] == 0
    assert tuple(manifest_obj["max_stake_caps_yen"]) == (10_000, 20_000)
    for dec in ("T-3", "BET"):
        dec_dir = bundle_dir / dec
        assert dec_dir.is_dir()
        assert any(dec_dir.glob("*.json")), (
            f"expected meta-calibrator JSON artifacts under {dec_dir}"
        )

    # Leaderboard rows
    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == ds2.FAMILY_ID]
    assert len(lb_rows) == 12
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )

    # 5. CLI registration
    cli_res = CliRunner().invoke(cli_app, ["japan", "dynamic-staking-v2", "--help"])
    assert cli_res.exit_code == 0
