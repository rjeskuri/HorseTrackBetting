"""Tests for #1365: Dynamic real-time concave-impact LCB covariance staking (¥100-¥10,000)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import dynamic_staking as ds
from horsetrack.countries.japan.studies import dynamic_staking_run as dsr
from horsetrack.countries.japan.studies import subregime_dutching as sd


def _synth_dynamic_staking_inputs(
    *,
    quarters: tuple[str, ...] = ("2021Q4", "2022Q1", "2022Q2"),
    races_per_quarter: int = 12,
    seed: int = 1365,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Synthetic `{decision: enriched_candidates}` and `{decision: runner_ordering_cards}`."""
    rng = np.random.default_rng(seed)
    prev_q = {"2021Q4": "2021Q3", "2022Q1": "2021Q4", "2022Q2": "2022Q1"}
    cand_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}
    ord_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}

    classes = ("DEBUT", "MAIDEN", "C1", "G2")
    surfaces = ("turf", "dirt")

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        tq = prev_q[q]
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 5 % 80))
            venue = "TOK" if r % 2 == 0 else "NAK"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            rc = classes[r % len(classes)]
            surf = surfaces[(r // 2) % 2]
            deb_share = 1.0 if rc == "DEBUT" else (0.3 if (rc == "MAIDEN" and r % 2 == 1) else 0.0)
            sub_reg = sd.classify_sub_regime(rc, surf, deb_share)
            c_tier = (
                "newcomer_maiden"
                if rc in ("DEBUT", "MAIDEN")
                else ("open_graded" if rc == "G2" else "allowance_conditions")
            )

            n_run = 9
            u_true = np.array([1.25, 0.95, 0.85, 0.2, -0.1, -0.4, -0.7, -0.9, -1.15], dtype=float)
            p_true = np.exp(u_true - u_true.max())
            p_true /= p_true.sum()
            top3 = rng.choice(n_run, size=3, replace=False, p=p_true)
            fin = np.full(n_run, 6, dtype=int)
            fin[top3[0]], fin[top3[1]], fin[top3[2]] = 1, 2, 3
            brks = [1, 2, 3, 4, 5, 6, 7, 8, 8]

            for dec in ("T-3", "BET"):
                for i in range(n_run):
                    ord_rows[dec].append(
                        {
                            "race_id": race_id,
                            "horse_id": f"jra:{race_id}:h{i + 1}",
                            "horse_no": i + 1,
                            "bracket": brks[i],
                            "u": float(u_true[i]),
                            "gamma_2": 0.84,
                            "gamma_3": 0.71,
                            "k_places": 3,
                        }
                    )

                is_dirt_mdn = (rc in ("DEBUT", "MAIDEN")) and (surf == "dirt")
                specs = [
                    (
                        "WIN",
                        f"jra:{race_id}:h2",
                        f"jra:{race_id}:h2",
                        bool(fin[1] == 1),
                        6.0,
                        3.5,
                        1.14,
                        1.12,
                        0.04,
                        1.10,
                        sd.TIER_HIGH,
                        115.0,
                        210_000_000.0,
                    ),
                    (
                        "WIN",
                        f"jra:{race_id}:h3",
                        f"jra:{race_id}:h3",
                        bool(fin[2] == 1),
                        6.8,
                        3.8,
                        1.10,
                        1.08,
                        0.045,
                        0.85,
                        sd.TIER_HIGH,
                        115.0,
                        210_000_000.0,
                    ),
                    (
                        "BRACKET_QUINELLA",
                        "2,3",
                        f"jra:{race_id}:h2|jra:{race_id}:h3",
                        bool({brks[top3[0]], brks[top3[1]]} == {2, 3}),
                        8.0,
                        4.5,
                        1.13,
                        1.11,
                        0.04,
                        0.55,
                        sd.TIER_MEDIUM,
                        118.0,
                        12_000_000.0,
                    ),
                    (
                        "PLACE",
                        f"jra:{race_id}:h2",
                        f"jra:{race_id}:h2",
                        bool(fin[1] <= 3),
                        2.1,
                        1.7,
                        1.09,
                        1.08,
                        0.03,
                        0.60,
                        sd.TIER_MEDIUM,
                        112.0,
                        160_000_000.0,
                    ),
                    (
                        "QUINELLA",
                        "2,3",
                        f"jra:{race_id}:h2|jra:{race_id}:h3",
                        False if is_dirt_mdn else bool({top3[0], top3[1]} == {1, 2}),
                        9.2,
                        5.4,
                        1.12,
                        0.82 if is_dirt_mdn else 1.15,
                        0.05,
                        0.45,
                        sd.TIER_MEDIUM,
                        72.0 if is_dirt_mdn else 122.0,
                        68_000_000.0,
                    ),
                ]
                for (
                    pool,
                    tk,
                    h_ids,
                    hit,
                    o_d,
                    sd_t,
                    ev_c,
                    ev_p,
                    se_e,
                    c_dml,
                    c_tier_conv,
                    cell_ret,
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
                            "pool": pool,
                            "ticket_key": tk,
                            "horse_ids": h_ids,
                            "q_pool_d": 0.14,
                            "odds_eff_d": o_d,
                            "v_hat_pool": v_pool,
                            "pool_yen": v_pool * 1.05,
                            "k_places": 3,
                            "ev_raw": ev_c + 0.03,
                            "ev_cal": ev_c,
                            "ev_post": ev_p,
                            "se_est": se_e,
                            "sd_ticket": sd_t,
                            "conf_dml": c_dml,
                            "agree_score": 0.35,
                            "flow_align": 0.02,
                            "conviction_score": 0.8,
                            "conviction_tier": c_tier_conv,
                            "cell_shrunk_ret_oof": cell_ret,
                            "hit": hit,
                            "dividend": float(np.floor(o_d * 100.0 / 10.0) * 10.0)
                            if hit
                            else np.nan,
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


def test_concave_impact_solver_bounds_grid_monotonicity_and_thin_pool_cap() -> None:
    """#1365 test 1: Positive stakes are integer multiples of ¥100 in [¥100, ¥10,000], non-positive
    LCB / unproven cells get ¥0, higher LCB / deeper V_hat yields weakly larger stakes, and thin
    V_hat caps stake strictly below ¥10,000 where marginal concave profit turns negative."""

    def _one_cand(
        *,
        r_lcb: float,
        v_hat: float = 150_000_000.0,
        odds: float = 6.0,
        pool: str = "WIN",
        cell_ret: float = 115.0,
        conf_dml: float = 0.8,
        tier: str = sd.TIER_MEDIUM,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "pool": pool,
                    "ticket_key": "jra:r1:h1" if pool in ("WIN", "PLACE") else "1,2",
                    "sd_ticket": 2.4,
                    "se_est": 0.03,
                    "odds_eff_d": odds,
                    "v_hat_pool": v_hat,
                    "k_places": 3,
                    "r_lcb": r_lcb,
                    "conf_dml": conf_dml,
                    "conviction_tier": tier,
                    "cell_shrunk_ret_oof": cell_ret,
                }
            ]
        )

    # Zero or negative LCB edge, negative DML, or unproven cell (< 100) must get exact 0
    for bad_df in (
        _one_cand(r_lcb=1.00),
        _one_cand(r_lcb=0.94),
        _one_cand(r_lcb=1.15, cell_ret=98.5),
        _one_cand(r_lcb=1.15, conf_dml=-0.1),
    ):
        for pol in ds.POLICIES:
            stakes = ds.solve_race_stakes_yen(bad_df, policy=pol)
            assert int(stakes[0]) == 0

    # Monotonicity in LCB edge across dynamic policies
    edges = (1.03, 1.09, 1.22)
    for pol in (ds.POLICY_CONCAVE_KELLY_MODERATE, ds.POLICY_CONCAVE_KELLY_AGGRESSIVE):
        s_vals = [int(ds.solve_race_stakes_yen(_one_cand(r_lcb=e), policy=pol)[0]) for e in edges]
        assert all(s == 0 or (100 <= s <= 10_000 and s % 100 == 0) for s in s_vals)
        assert s_vals[0] > 0
        assert s_vals[0] <= s_vals[1] <= s_vals[2]
        assert s_vals[0] < s_vals[2]

    # Monotonicity in pool depth V_hat & thin-pool concave impact cap strictly < ¥10,000
    # Thin WAKU pool: V_hat = 1.8M, odds = 25.0 -> w_i = 0.775 * 1.8M / 25 = ¥55,800;
    # at R_lcb = 1.12, marginal concave profit turns negative at w_i * (sqrt(1.12) - 1) = ¥3,253!
    depths = (1_800_000.0, 15_000_000.0, 250_000_000.0)
    s_depths = [
        int(
            ds.solve_race_stakes_yen(
                _one_cand(
                    r_lcb=1.12,
                    v_hat=v,
                    odds=25.0,
                    pool="BRACKET_QUINELLA",
                    tier=sd.TIER_HIGH,
                ),
                policy=ds.POLICY_CONCAVE_KELLY_AGGRESSIVE,
            )[0]
        )
        for v in depths
    ]
    assert all(100 <= s <= 10_000 and s % 100 == 0 for s in s_depths)
    assert s_depths[0] <= 3_300 < 10_000
    assert s_depths[0] <= s_depths[1] <= s_depths[2]
    assert s_depths[0] < s_depths[2]

    # Tiered conviction policy also enforces the positive marginal concave-impact cap
    s_tiered_thin = int(
        ds.solve_race_stakes_yen(
            _one_cand(
                r_lcb=1.12,
                v_hat=1_800_000.0,
                odds=25.0,
                pool="BRACKET_QUINELLA",
                tier=sd.TIER_HIGH,
            ),
            policy=ds.POLICY_TIERED_CONVICTION,
        )[0]
    )
    assert 100 <= s_tiered_thin <= 3_300


def test_intra_race_covariance_sizing_and_causal_two_pass_invariance() -> None:
    """#1365 test 2: Positively correlated tickets receive strictly smaller combined stake than
    negatively correlated WIN-dutched tickets of identical standalone parameters, and perturbing
    BET inputs never alters T-3 stakes s_{T-3}."""
    u = np.array([1.2, 1.1, 0.2, -0.3, -0.6, -0.8, -1.0, -1.2], dtype=float)
    card = cp.RaceOrderingCard(
        u=u,
        gammas=(0.85, 0.72),
        horse_ids=tuple(f"h{i + 1}" for i in range(8)),
        horse_nos=np.arange(1, 9, dtype=int),
        brackets=np.arange(1, 9, dtype=int),
        k_places=3,
    )

    # Identical standalone (r_lcb, sd_ticket, se_est, w_i) across both 2-ticket portfolios!
    # Note WIN payout_rate = 0.80, QUINELLA = 0.775; scale QUINELLA v_hat by 0.80/0.775 so w_i
    # is byte-identical between the second ticket of both portfolios!
    base_v = 200_000_000.0
    pos_pair = pd.DataFrame(
        [
            {
                "pool": "WIN",
                "ticket_key": "h1",
                "sd_ticket": 3.0,
                "se_est": 0.03,
                "odds_eff_d": 5.0,
                "v_hat_pool": base_v,
                "k_places": 3,
                "r_lcb": 1.12,
                "conf_dml": 0.8,
                "conviction_tier": sd.TIER_HIGH,
                "cell_shrunk_ret_oof": 118.0,
            },
            {
                "pool": "QUINELLA",
                "ticket_key": "1,2",
                "sd_ticket": 3.0,
                "se_est": 0.03,
                "odds_eff_d": 5.0,
                "v_hat_pool": base_v * (0.80 / 0.775),
                "k_places": 3,
                "r_lcb": 1.12,
                "conf_dml": 0.8,
                "conviction_tier": sd.TIER_HIGH,
                "cell_shrunk_ret_oof": 118.0,
            },
        ]
    )
    neg_pair = pos_pair.copy()
    neg_pair.loc[1, "pool"] = "WIN"
    neg_pair.loc[1, "ticket_key"] = "h2"
    neg_pair.loc[1, "v_hat_pool"] = base_v

    cov_pos, _ = cp.ticket_covariance_race(
        pos_pair[["pool", "ticket_key", "sd_ticket"]],
        u=card.u,
        gammas=card.gammas,
        horse_ids=card.horse_ids,
        horse_nos=card.horse_nos,
        brackets=card.brackets,
        k_places=card.k_places,
    )
    cov_neg, _ = cp.ticket_covariance_race(
        neg_pair[["pool", "ticket_key", "sd_ticket"]],
        u=card.u,
        gammas=card.gammas,
        horse_ids=card.horse_ids,
        horse_nos=card.horse_nos,
        brackets=card.brackets,
        k_places=card.k_places,
    )
    assert float(cov_pos[0, 1]) > 0.0
    assert float(cov_neg[0, 1]) < 0.0

    s_pos = ds.solve_race_stakes_yen(
        pos_pair, ord_card=card, policy=ds.POLICY_CONCAVE_KELLY_MODERATE
    )
    s_neg = ds.solve_race_stakes_yen(
        neg_pair, ord_card=card, policy=ds.POLICY_CONCAVE_KELLY_MODERATE
    )
    assert int(s_pos.sum()) < int(s_neg.sum())

    # Strictly prior-quarter (< q) OOF causal invariance in prepare_playable_shortlist_oof
    cands, ords = _synth_dynamic_staking_inputs()
    qs = ("2021Q4", "2022Q1", "2022Q2")
    short_orig = {
        d: ds.prepare_playable_shortlist_oof(df, decision=d, quarters=qs) for d, df in cands.items()
    }
    mut_bet = cands["BET"].copy()
    q2_m = mut_bet["quarter"] == "2022Q2"
    mut_bet.loc[q2_m, "hit"] = True
    mut_bet.loc[q2_m, "dividend"] = 12_000.0
    short_mut_q2 = ds.prepare_playable_shortlist_oof(mut_bet, decision="BET", quarters=qs)
    pd.testing.assert_frame_equal(
        short_orig["BET"][short_orig["BET"]["quarter"].isin(("2021Q4", "2022Q1"))].drop(
            columns=["hit", "dividend"], errors="ignore"
        ),
        short_mut_q2[short_mut_q2["quarter"].isin(("2021Q4", "2022Q1"))].drop(
            columns=["hit", "dividend"], errors="ignore"
        ),
    )

    # Causal T-3 -> BET invariance across all 4 policies
    ord_lookup = cp.precompute_race_ordering_lookup(ords)
    short_pert = {"T-3": short_orig["T-3"].copy(), "BET": short_orig["BET"].copy()}
    short_pert["BET"]["ev_top_post"] = 1.95
    short_pert["BET"]["top_cell_shrunk_ret_oof"] = 180.0
    short_pert["BET"]["v_hat_pool"] = 500_000_000.0
    ords_pert = {"T-3": ords["T-3"].copy(), "BET": ords["BET"].copy()}
    ords_pert["BET"]["u"] = -ords_pert["BET"]["u"] + 3.0
    ord_lookup_pert = cp.precompute_race_ordering_lookup(ords_pert)

    for pol in ds.POLICIES:
        routed_orig = ds.route_and_size_dynamic(
            short_orig,
            ord_lookup,
            policy=pol,
            kappa_lcb=0.5,
            scored_quarters=qs,
        )
        routed_pert = ds.route_and_size_dynamic(
            short_pert,
            ord_lookup_pert,
            policy=pol,
            kappa_lcb=0.5,
            scored_quarters=qs,
        )
        t3_a = routed_orig[routed_orig["pass_horizon"] == "T-3"].reset_index(drop=True)
        t3_b = routed_pert[routed_pert["pass_horizon"] == "T-3"].reset_index(drop=True)
        assert not t3_a.empty
        pd.testing.assert_frame_equal(t3_a, t3_b)


def test_stake_dependent_settlement_dilution_refunds_and_locked_pools() -> None:
    """#1365 test 3: settle_dynamic_tickets dilutes realized payouts per ¥100 monotonically with
    stake_yen across all 4 pools, refunds exact stake_yen, and rejects WIDE/TRIO/FORECAST."""
    for pool, tk, div, pyen in (
        ("BRACKET_QUINELLA", "2,3", 2500.0, 5_000_000.0),
        ("QUINELLA", "2,3", 3200.0, 12_000_000.0),
        ("WIN", "h1", 2400.0, 15_000_000.0),
        ("PLACE", "h1", 650.0, 8_000_000.0),
    ):
        rets_per_100 = []
        for s_yen in (100.0, 2_000.0, 10_000.0):
            t_df = pd.DataFrame(
                [
                    {
                        "race_id": "jra:2025-05-01:TOK:01",
                        "pool": pool,
                        "ticket_key": tk,
                        "stake_yen": s_yen,
                        "hit": True,
                        "dividend": div,
                        "pool_yen": pyen,
                        "v_hat_pool": pyen,
                        "k_places": 3,
                        "starter": True,
                        "refunded": False,
                    }
                ]
            )
            rec = ds.settle_dynamic_tickets(t_df)
            rets_per_100.append(100.0 * float(rec[0]) / s_yen)
        assert rets_per_100[2] <= rets_per_100[1] <= rets_per_100[0]
        assert rets_per_100[2] < rets_per_100[0]

    # Exact refund at arbitrary ¥100-multiple stake_yen (both scratched and explicit pool refund)
    ref_df = pd.DataFrame(
        [
            {
                "race_id": "jra:2025-05-01:TOK:02",
                "pool": "WIN",
                "ticket_key": "h1",
                "stake_yen": 3_700.0,
                "hit": False,
                "dividend": np.nan,
                "pool_yen": 50_000_000.0,
                "starter": False,
                "refunded": False,
            },
            {
                "race_id": "jra:2025-05-01:TOK:02",
                "pool": "QUINELLA",
                "ticket_key": "1,2",
                "stake_yen": 8_400.0,
                "hit": False,
                "dividend": np.nan,
                "pool_yen": 50_000_000.0,
                "starter": True,
                "refunded": True,
            },
        ]
    )
    rec_ref = ds.settle_dynamic_tickets(ref_df)
    np.testing.assert_allclose(rec_ref, np.array([3_700.0, 8_400.0]))

    # Invalid stake grid or out-of-bounds stake rejected
    for bad_stake in (150.0, 10_500.0, -100.0):
        bad_s_df = ref_df.iloc[:1].copy()
        bad_s_df["stake_yen"] = bad_stake
        with pytest.raises(ValueError, match="stake_yen"):
            ds.settle_dynamic_tickets(bad_s_df)

    # Excluded exotic pools fail closed
    for banned in ("WIDE", "TRIO", "FORECAST"):
        bad_p_df = ref_df.iloc[:1].copy()
        bad_p_df["pool"] = banned
        with pytest.raises(ValueError, match="locked pools"):
            ds.settle_dynamic_tickets(bad_p_df)


def test_score_study_run_study_spa_stepm_leaderboard_and_live_bundle_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1365 test 4: End-to-end synthetic score_study + run_study with HORSETRACK_DATA_DIR='',
    SpecNotFrozen, SPA/StepM family_size == 12, leaderboard contract, and _write_live_bundle
    outside-repo guard."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands, ords = _synth_dynamic_staking_inputs()
    spec = dsr.study_spec(
        quarters=("2021Q4", "2022Q1", "2022Q2"),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1365},
    )
    assert set(spec["pools"]) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}
    assert spec["min_stake_yen"] == 100
    assert spec["max_stake_yen"] == 10_000

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(ds.SpecNotFrozen):
        ds.score_study(cands, ords, spec=spec, registry=reg, git_sha="deadbeef")

    def _fail(_s):
        raise RuntimeError("dynamic staking load error")

    with pytest.raises(RuntimeError, match="dynamic staking load error"):
        dsr.run_study(out_dir=tmp_path / "out", registry=reg, spec=spec, load=_fail)
    assert reg.family_size(ds.FAMILY_ID) == 12

    outcome = dsr.run_study(
        out_dir=tmp_path / "out",
        registry=reg,
        spec=spec,
        load=lambda _s: (cands, ords),
    )
    assert outcome.report_path.is_file()
    assert outcome.live_spec_path.is_file()
    assert outcome.paper_replay_path.is_file()
    assert reg.family_size(ds.FAMILY_ID) == 12

    spa_json = json.loads(
        (outcome.report_path.parent / f"{outcome.report_path.stem}-spa-stepm.json").read_text(
            encoding="utf-8"
        )
    )
    assert spa_json["spa"]["family_size"] == 12
    assert spa_json["spa"]["n_rules"] == 12
    assert spa_json["stepm"]["family_size"] == 12

    replay_df = pd.read_parquet(
        outcome.report_path.parent / f"{outcome.report_path.stem}-paper-replay.parquet"
    )
    assert not replay_df.empty
    stakes = replay_df["stake_yen"].to_numpy(dtype=float)
    assert bool(((stakes >= 100.0) & (stakes <= 10_000.0) & (stakes % 100.0 == 0.0)).all())

    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == ds.FAMILY_ID]
    assert len(lb_rows) == 12
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )

    # _write_live_bundle writes clean Saturday playbook bundle outside repo & refuses inside repo
    # (including when a winning BRACKET_QUINELLA row has null pool_yen and falls back to v_hat_pool)
    cands_missing_pyen = {d: df.copy() for d, df in cands.items()}
    for d in ("T-3", "BET"):
        waku_win = (cands_missing_pyen[d]["pool"] == "BRACKET_QUINELLA") & cands_missing_pyen[d][
            "hit"
        ]
        cands_missing_pyen[d].loc[waku_win, "pool_yen"] = np.nan
    live_spec_obj = json.loads(outcome.live_spec_path.read_text(encoding="utf-8"))
    bundle_dir = dsr._write_live_bundle(
        base_models=tmp_path / "models",
        live_spec=live_spec_obj,
        candidates_by_decision=cands_missing_pyen,
        git_sha="deadbeef",
    )
    assert (bundle_dir / "live-spec.json").is_file()
    assert (bundle_dir / "proven_subregimes.json").is_file()
    assert (bundle_dir / "pool_depths_vhat.json").is_file()
    assert (bundle_dir / "T-3" / "ev_calibrators.json").is_file()
    assert (bundle_dir / "BET" / "ev_calibrators.json").is_file()
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["holdout_days_opened"] == 0

    # L1 & L2 regression checks: duplicate WIN row deduplication + PSD fallback covariance
    dup_t3 = pd.concat([cands["T-3"].iloc[:1], cands["T-3"]], ignore_index=True)
    short_dup = ds.prepare_playable_shortlist_oof(
        dup_t3, decision="T-3", quarters=("2021Q4", "2022Q1", "2022Q2")
    )
    assert not short_dup.duplicated(["race_id", "pool", "ticket_key"]).any()
    fb_tickets = pd.DataFrame(
        {
            "pool": ["WIN", "WIN", "WIN", "PLACE"],
            "ticket_key": ["h1", "h2", "h3", "h1"],
            "sd_ticket": [3.0, 3.2, 3.5, 1.8],
        }
    )
    fb_cov = ds._fallback_ticket_covariance(fb_tickets)
    assert float(np.linalg.eigvalsh(fb_cov).min()) > 0.0

    repo_inside = Path(sd.__file__).resolve().parent / "_forbidden_models"
    with pytest.raises(paths.DataDirInsideRepo):
        dsr._write_live_bundle(
            base_models=repo_inside,
            live_spec=live_spec_obj,
            candidates_by_decision=cands,
            git_sha="deadbeef",
        )
