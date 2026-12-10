"""Tests for #1369: Pair-pool Bracket Quinella & Quinella closing-share drift and takeout boosts."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import pair_final_odds as pfo
from horsetrack.countries.japan.studies import pair_final_odds_run as pfor


def _make_synth_pair_frames(
    *,
    quarters: tuple[str, ...] = ("2021Q2", "2021Q3", "2021Q4"),
    races_per_quarter: int = 10,
    seed: int = 1369,
) -> dict[str, pd.DataFrame]:
    """Synthetic multi-quarter `T-3` and `BET` pair-board frames covering `BRACKET_QUINELLA`
    and `QUINELLA`, with cross-pool arbitrage reversion and Super/Ultra Premium boost dates."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[dict]] = {"T-3": [], "BET": []}

    all_qs = ("2021Q1", *quarters)
    for q_idx, q_name in enumerate(all_qs):
        q_start = pd.Period(q_name, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            # Include a real Super Premium day (2021-09-20) when in 2021Q3
            if q_name == "2021Q3" and r == 0:
                r_day = date(2021, 9, 20)
            else:
                r_day = q_start + timedelta(days=int((r * 7) % 75))
            venue = "TOK" if r % 2 == 0 else "NAK"
            rno = (r % 12) + 1
            rid = f"jra:{r_day.isoformat()}:{venue}:{q_idx}_{rno:02d}"
            meeting_id = f"{r_day.isoformat()}:{venue}"
            rc = ("MAIDEN", "C1", "C2", "L", "G2")[r % 5]
            wt = "handicap" if r % 4 == 3 else "set"
            is_fem = r % 3 == 1
            fs = 8

            # Underlying true runner win probabilities -> true Harville & Quinella shares
            u_true = rng.normal(0.0, 0.7, size=6)
            p_win = np.exp(u_true - np.max(u_true))
            p_win /= p_win.sum()

            # Build 6 combos per pool (brackets 1..4 pairs = 6 combos; horses 1..4 pairs = 6 combos)
            combos = [(a, b) for a in range(1, 5) for b in range(a + 1, 5)]
            raw_harv = np.array(
                [
                    p_win[a - 1] * p_win[b - 1] / (1.0 - p_win[a - 1])
                    + p_win[b - 1] * p_win[a - 1] / (1.0 - p_win[b - 1])
                    for a, b in combos
                ],
                dtype=float,
            )
            q_harv = raw_harv / raw_harv.sum()

            # Quinella board at T-10, T-3, BET, and Final (tracks q_harv closely + mild noise)
            quin_t10 = q_harv * np.exp(rng.normal(0.0, 0.14, size=len(combos)))
            quin_t10 /= quin_t10.sum()
            quin_t3 = 0.55 * q_harv + 0.45 * quin_t10
            quin_t3 /= quin_t3.sum()
            quin_bet = 0.80 * q_harv + 0.20 * quin_t3
            quin_bet /= quin_bet.sum()
            quin_fin = q_harv * np.exp(rng.normal(0.0, 0.05, size=len(combos)))
            quin_fin /= quin_fin.sum()

            # WAKU board is stale at T-10 and T-3 (deviates from quin_t3), then converges toward
            # quin_fin by close (classic cross-pool arbitrage reversion!)
            waku_t10 = q_harv * np.exp(rng.normal(0.0, 0.30, size=len(combos)))
            waku_t10 /= waku_t10.sum()
            waku_t3 = 0.35 * q_harv + 0.65 * waku_t10
            waku_t3 /= waku_t3.sum()
            waku_bet = 0.70 * q_harv + 0.30 * waku_t3
            waku_bet /= waku_bet.sum()
            waku_fin = 0.88 * quin_fin + 0.12 * waku_t3
            waku_fin /= waku_fin.sum()

            hit_idx = int(rng.choice(len(combos), p=quin_fin))

            for pool, s_t10, s_t3, s_bet, s_fin in (
                ("BRACKET_QUINELLA", waku_t10, waku_t3, waku_bet, waku_fin),
                ("QUINELLA", quin_t10, quin_t3, quin_bet, quin_fin),
            ):
                pr_info = pfo.resolve_race_payout_rate(
                    day=r_day,
                    venue=venue,
                    race_no=rno,
                    pool=pool,
                    race_class_raw=f"3歳以上{rc}",
                )
                rate = pr_info.payout_rate
                o_t3 = np.maximum(1.1, np.floor((rate / s_t3) * 10.0) / 10.0)
                o_bet = np.maximum(1.1, np.floor((rate / s_bet) * 10.0) / 10.0)
                o_fin = np.maximum(1.1, np.floor((rate / s_fin) * 10.0) / 10.0)

                for dec, s_d, o_d, pre_move, late_move in (
                    ("T-3", s_t3, o_t3, np.log(s_t3) - np.log(s_t10), np.zeros(len(combos))),
                    (
                        "BET",
                        s_bet,
                        o_bet,
                        np.log(s_t3) - np.log(s_t10),
                        np.log(s_bet) - np.log(s_t3),
                    ),
                ):
                    q_quin_ref = quin_t3 if dec == "T-3" else quin_bet
                    for idx_c, (a, b) in enumerate(combos):
                        tkey = f"{a},{b}"
                        out[dec].append(
                            {
                                "race_id": rid,
                                "race_date": pd.Timestamp(r_day),
                                "quarter": q_name,
                                "venue": venue,
                                "meeting_id": meeting_id,
                                "race_no": rno,
                                "race_class": rc,
                                "race_class_raw": f"3歳以上{rc}",
                                "weight_type": wt,
                                "field_size": fs,
                                "is_filly_only": float(is_fem),
                                "pool": pool,
                                "ticket_key": tkey,
                                "odds_d": float(o_d[idx_c]),
                                "final_odds": float(o_fin[idx_c]),
                                "ln_q_d": float(np.log(s_d[idx_c])),
                                "ln_q_final": float(np.log(s_fin[idx_c])),
                                "delta_ln_q_t10_t3": float(pre_move[idx_c]),
                                "delta_ln_q_t3_bet": float(late_move[idx_c]),
                                "ln_q_harville_win_d": float(np.log(q_harv[idx_c])),
                                "ln_q_quin_agg_d": float(np.log(q_quin_ref[idx_c])),
                                "hit": bool(idx_c == hit_idx),
                                "dividend": float(np.floor(o_fin[idx_c] * 100.0 / 10.0) * 10.0)
                                if idx_c == hit_idx
                                else 0.0,
                            }
                        )
    return {dec: pd.DataFrame(rows) for dec, rows in out.items()}


def test_per_race_takeout_boosts_lift_pair_payout_rates_and_plug_in_odds() -> None:
    """Super/Ultra Premium JRA dates must lift `BRACKET_QUINELLA` and `QUINELLA` payout rates
    above base `0.775` and increase `o_plug_pair` monotonically."""
    # Normal day: base 0.775 for WAKU & QUINELLA, 0.800 for WIN & PLACE
    base_w = pfo.resolve_race_payout_rate(
        day=date(2024, 5, 11),
        venue="TOK",
        race_no=5,
        pool="BRACKET_QUINELLA",
        race_class_raw="4歳以上1勝クラス",
    )
    assert base_w.payout_rate == pytest.approx(0.775)
    assert base_w.boost is None

    # Super Premium day (2024-11-24 in takeout_boosts.yaml): 80.0% across all pools!
    sp_w = pfo.resolve_race_payout_rate(
        day=date(2024, 11, 24),
        venue="TOK",
        race_no=5,
        pool="BRACKET_QUINELLA",
        race_class_raw="3歳以上1勝クラス",
    )
    assert sp_w.payout_rate == pytest.approx(0.80)
    assert sp_w.boost == "super_premium"

    # Ultra Premium day (2024-09-16 JRA Anniversary: 80% + 5% = 85.0%!)
    up_q = pfo.resolve_race_payout_rate(
        day=date(2024, 9, 16),
        venue="NAK",
        race_no=11,
        pool="QUINELLA",
        race_class_raw="3歳以上オープン",
    )
    assert up_q.payout_rate == pytest.approx(0.85)
    assert up_q.boost == "ultra_premium"

    # Plug-in odds at identical predicted share q_hat = 0.05 must scale monotonically
    q_hat = np.array([0.05])
    o_base = pfo.plugged_pair_odds(q_hat, np.array([base_w.payout_rate]))
    o_sp = pfo.plugged_pair_odds(q_hat, np.array([sp_w.payout_rate]))
    o_up = pfo.plugged_pair_odds(q_hat, np.array([up_q.payout_rate]))
    assert float(o_base[0]) < float(o_sp[0]) < float(o_up[0])


def test_cross_pool_arbitrage_causality_and_race_share_renormalization() -> None:
    """Stale `WAKU` share below `QUINELLA` (`arb_waku_vs_quin < 0`) must predict positive closing
    share drift (`mu_drift > 0`), `T-3` features must ignore `T-3 -> BET` shocks, and
    `exp(ln_q_hat_final)` must sum to `1.0` within every `(race_id, pool)`."""
    frames = _make_synth_pair_frames(quarters=("2021Q2", "2021Q3"), races_per_quarter=14)
    df_t3 = frames["T-3"].copy()

    # Corrupting delta_ln_q_t3_bet on T-3 frame must have ZERO effect on T-3 feature matrix
    feat_clean = pfo.build_pair_drift_features(df_t3, decision="T-3")
    df_t3_shock = df_t3.copy()
    df_t3_shock["delta_ln_q_t3_bet"] = 99.0
    feat_shock = pfo.build_pair_drift_features(df_t3_shock, decision="T-3")
    assert "delta_ln_q_t3_bet" not in feat_clean.columns
    np.testing.assert_allclose(
        feat_clean.to_numpy(float),
        feat_shock.to_numpy(float),
        rtol=0.0,
        atol=1e-15,
    )

    # Fit ridge drift model on 2021Q1+2021Q2 WAKU rows and predict 2021Q3
    waku = df_t3[df_t3["pool"] == "BRACKET_QUINELLA"].reset_index(drop=True)
    tr = waku[waku["quarter"].isin(["2021Q1", "2021Q2"])].reset_index(drop=True)
    te = waku[waku["quarter"] == "2021Q3"].reset_index(drop=True)
    pred_te = pfo.fit_and_predict_pair_drift_fold(
        tr,
        te,
        decision="T-3",
        variant="ridge",
        ridge_grid=(1.0, 10.0, 100.0),
        rounds_grid=(10, 20),
    )

    # Renormalized shares sum to 1.0 per race
    q_hat_sums = (
        pd.Series(np.exp(pred_te["ln_q_hat_final"]), index=te.index)
        .groupby(te["race_id"], sort=False)
        .sum()
        .to_numpy(float)
    )
    np.testing.assert_allclose(q_hat_sums, np.ones_like(q_hat_sums), rtol=0.0, atol=1e-12)

    # Stale under-bet WAKU brackets (bottom quartile arb) drift UP vs top quartile
    arb = te["ln_q_d"].to_numpy(float) - te["ln_q_quin_agg_d"].to_numpy(float)
    mu_d = pred_te["mu_drift"]
    low_arb = arb <= float(np.quantile(arb, 0.25))
    high_arb = arb >= float(np.quantile(arb, 0.75))
    assert float(np.mean(mu_d[low_arb])) > float(np.mean(mu_d[high_arb]))


def test_strict_prior_quarter_uncertainty_zero_outcome_exports_and_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sigma_drift` and `kappa_pair_oof` must be invariant to `>= q` closing prices, exported
    parquets must hold zero outcome columns, and `run_study` must verify registry with
    `HORSETRACK_DATA_DIR=""`."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    ext_dir = tmp_path / "ext_1369"
    reg = Registry(ext_dir / "registry" / "japan.jsonl", holdout_log=ext_dir / "holdout.jsonl")
    frames = _make_synth_pair_frames(quarters=("2021Q2", "2021Q3", "2021Q4"), races_per_quarter=10)

    # Verify strict `< q` causality on sigma_drift and kappa_pair_oof
    bet_df = frames["BET"].copy()
    bet_df["ln_q_hat_final"] = bet_df["ln_q_d"]
    bet_df["payout_rate_race"] = 0.775
    bet_df["o_plug_pair"] = pfo.plugged_pair_odds(
        np.exp(bet_df["ln_q_hat_final"].to_numpy(float)),
        bet_df["payout_rate_race"].to_numpy(float),
    )
    cal_a = pfo.attach_oof_drift_uncertainty_and_kappa(
        bet_df, quarters=("2021Q2", "2021Q3", "2021Q4")
    )
    bet_mut = bet_df.copy()
    m_q4 = bet_mut["quarter"] == "2021Q4"
    bet_mut.loc[m_q4, "ln_q_final"] = bet_mut.loc[m_q4, "ln_q_final"] - 1.5
    bet_mut.loc[m_q4, "final_odds"] = bet_mut.loc[m_q4, "final_odds"] * 3.0
    cal_b = pfo.attach_oof_drift_uncertainty_and_kappa(
        bet_mut, quarters=("2021Q2", "2021Q3", "2021Q4")
    )
    np.testing.assert_allclose(
        cal_a.loc[m_q4, "sigma_drift"].to_numpy(float),
        cal_b.loc[m_q4, "sigma_drift"].to_numpy(float),
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        cal_a.loc[m_q4, "kappa_pair_oof"].to_numpy(float),
        cal_b.loc[m_q4, "kappa_pair_oof"].to_numpy(float),
        rtol=0.0,
        atol=1e-15,
    )

    spec = pfo.build_spec(
        quarters=("2021Q2", "2021Q3", "2021Q4"),
        decisions=("T-3", "BET"),
        pools=("BRACKET_QUINELLA", "QUINELLA"),
        ridge_grid=(1.0, 50.0),
        rounds_grid=(10, 20),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1369},
    )

    with pytest.raises(pfo.SpecNotFrozen):
        pfo.score_study(
            frames,
            spec=spec,
            registry=reg,
            git_sha="deadbeef",
            export_root=ext_dir / "models" / "pair_final_odds",
            workers=1,
        )

    with pytest.raises(LicensedOutputInRepo):
        pfor.run_study(
            out_dir=env.repo_root() / "illegal_1369",
            export_root=ext_dir / "models" / "pair_final_odds",
            registry=reg,
            spec_override=spec,
            load=lambda _s: frames,
            workers=1,
        )

    export_root = ext_dir / "models" / "pair_final_odds"
    outcome = pfor.run_study(
        out_dir=ext_dir / "reports" / "pair-final-odds",
        export_root=export_root,
        registry=reg,
        spec_override=spec,
        load=lambda _s: frames,
        workers=1,
    )
    assert outcome.report_path.is_file()
    reg.verify()

    for dec in ("T-3", "BET"):
        for q in ("2021Q3", "2021Q4"):
            pq_path = export_root / dec / f"{q}.parquet"
            assert pq_path.is_file()
            exp_df = pd.read_parquet(pq_path)
            assert set(pfo.EXPORT_COLUMNS).issubset(exp_df.columns)
            for forbidden in ("ln_q_final", "final_odds", "hit", "dividend", "won"):
                assert forbidden not in exp_df.columns
