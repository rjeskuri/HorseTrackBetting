"""Tests for #1330: Win money study with calibrated final-odds forecast (BET and T-3)."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import win_forecast_price as wfp


def _synth_frame(
    *,
    quarters: tuple[str, ...] = (
        "2020Q1",
        "2020Q2",
        "2020Q3",
        "2020Q4",
        "2021Q1",
        "2021Q2",
        "2021Q3",
    ),
    races_per_quarter: int = 18,
    runners_per_race: int = 6,
    seed: int = 1330,
) -> pd.DataFrame:
    """Synthetic multi-quarter study frame with predictable late drift, 0.1-grid odds, dead heats,
    and scratches."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for q_idx, q in enumerate(quarters):
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 4 % 80))
            venue = "TOK" if r % 2 == 0 else "KYO"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            # True pre-close logits and observable drift signal x_move
            x_move = rng.normal(0.0, 0.35, size=runners_per_race)
            x_form = rng.normal(0.0, 1.0, size=runners_per_race)
            base_u = rng.normal(0.0, 0.7, size=runners_per_race)
            q_d = np.exp(base_u - base_u.max())
            q_d = q_d / q_d.sum()
            odds_d = np.maximum(1.0, np.floor((0.80 / q_d) * 10.0 + 1e-9) / 10.0)
            inv_d = 1.0 / odds_d
            q_d_norm = inv_d / inv_d.sum()
            ln_q_d = np.log(q_d_norm)

            # Final share moves predictably with x_move plus noise
            final_u = ln_q_d + 0.30 * x_move + rng.normal(0.0, 0.08, size=runners_per_race)
            q_final = np.exp(final_u - final_u.max())
            q_final = q_final / q_final.sum()
            final_odds = np.maximum(1.0, np.floor((0.80 / q_final) * 10.0 + 1e-9) / 10.0)
            ln_q_final = np.log((1.0 / final_odds) / (1.0 / final_odds).sum())

            # True win probability includes x_form edge
            true_u = np.log(q_final) + 0.25 * x_form
            p_true = np.exp(true_u - true_u.max())
            p_true = p_true / p_true.sum()
            winner = int(rng.choice(runners_per_race, p=p_true))

            # One scratch in 2021Q2 (non-winner) and one dead heat in 2021Q3
            dead_heat = (q == "2021Q3") and (r == 0)
            second_winner = (winner + 1) % runners_per_race if dead_heat else -1
            scratched_idx = (winner + 2) % runners_per_race if (q == "2021Q2" and r == 0) else -1

            for i in range(runners_per_race):
                is_starter = i != scratched_idx
                is_won = (i == winner) or (i == second_winner)
                div = np.nan
                if is_won and is_starter:
                    if dead_heat:
                        # Dead heat pays half-share rounded down to 10 yen, min 110
                        div = max(110.0, math.floor(final_odds[i] * 50.0 / 10.0) * 10.0)
                    else:
                        div = max(110.0, math.floor(final_odds[i] * 100.0 / 10.0) * 10.0)
                rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": f"H{q_idx:02d}{r:03d}{i:02d}",
                        "race_date": pd.Timestamp(r_date),
                        "meeting_id": meeting_id,
                        "odds_d": float(odds_d[i]),
                        "final_odds": float(final_odds[i]) if is_starter else np.nan,
                        "ln_share_d": float(ln_q_d[i]),
                        "ln_final_share": float(ln_q_final[i]) if is_starter else np.nan,
                        "won": bool(is_won),
                        "win_dividend": float(div) if np.isfinite(div) else np.nan,
                        "starter": bool(is_starter),
                        "p": float(p_true[i]),
                        "x_move": float(x_move[i]),
                        "x_form": float(x_form[i]),
                    }
                )
    return pd.DataFrame(rows)


def test_renormalize_and_plugin_odds():
    race_id = np.array(["R1", "R1", "R1", "R2", "R2"])
    raw_ln = np.array([-0.5, -1.2, -2.0, -0.3, -1.5])
    q_hat = wfp.renormalize_shares(raw_ln, race_id)
    assert np.isclose(q_hat[:3].sum(), 1.0)
    assert np.isclose(q_hat[3:].sum(), 1.0)

    o_plug = wfp.plugin_odds(q_hat, payout_rate=0.80)
    # Must be on JRA 0.1 display grid, >= 1.0, and <= payout_rate / q_hat
    assert np.all(o_plug >= 1.0)
    assert np.allclose(o_plug * 10.0, np.round(o_plug * 10.0))
    assert np.all(o_plug <= 0.80 / q_hat + 1e-9)


def test_lognormal_jensen_sign_and_empirical_kappa_reproduction():
    """Closed-form lognormal expectation of exp(-Y) for Y ~ N(mu, sigma^2) equals
    exp(-mu + sigma^2 / 2) >= exp(-mu), while empirical kappa_b reproduces exact mean realized
    payout on synthetic data with 0.1-step truncation and winner drift."""
    rng = np.random.default_rng(42)
    mu = np.array([-1.0, -2.0, -3.5])
    sigma = np.array([0.0, 0.2, 0.45])
    payout_rate = 0.80

    expected_inv_q = wfp.lognormal_expected_inv_share(mu, sigma)
    exact = np.exp(-mu + 0.5 * sigma**2)
    assert np.allclose(expected_inv_q, exact)
    assert np.all(expected_inv_q >= np.exp(-mu))

    # Monte Carlo confirmation for non-zero sigma
    samples = rng.normal(mu[2], sigma[2], size=200_000)
    mc_mean = float(np.mean(np.exp(-samples)))
    assert abs(mc_mean - exact[2]) / exact[2] < 0.01

    o_lognorm = wfp.lognormal_expected_odds(mu, sigma, payout_rate=payout_rate)
    assert np.allclose(o_lognorm, np.minimum(9999.9, payout_rate * exact))

    # Synthetic data with 0.1-step truncation and adverse winner drift (-8% in band 0, -15% band 1)
    n_band = 500
    o_plug = np.concatenate(
        [
            rng.uniform(2.0, 4.5, size=n_band),
            rng.uniform(10.0, 25.0, size=n_band),
        ]
    )
    o_plug = np.floor(o_plug * 10.0) / 10.0
    drift = np.concatenate([np.full(n_band, 0.92), np.full(n_band, 0.85)])
    o_final = np.maximum(1.0, np.floor(o_plug * drift * 10.0) / 10.0)
    won = np.ones(2 * n_band, dtype=bool)
    edges = (5.0,)

    # Fit with prior_weight=0.0 (unshrunk band mean) -> reproduces exact mean realized ratio
    cal = wfp.fit_band_calibration(
        ln_q_hat=np.log(payout_rate / o_plug),
        ln_final_share=np.log(payout_rate / o_final),
        o_plug=o_plug,
        final_odds=o_final,
        won=won,
        edges=edges,
        prior_weight=0.0,
    )
    kappa = wfp.apply_band_values(o_plug, cal.kappa_by_band, cal.kappa_global, edges=edges)
    # Check mean(kappa_b * o_plug) matches exact mean(o_final) within each band
    # Note: kappa_b = E[O_final / O_plug | won, b], so E[O_final / O_plug] == kappa_b exactly.
    ratio = o_final / o_plug
    assert np.isclose(cal.kappa_by_band[0], ratio[:n_band].mean(), rtol=1e-12)
    assert np.isclose(cal.kappa_by_band[1], ratio[n_band:].mean(), rtol=1e-12)
    # Calibrated expected payout matches realized mean within ~0.2%
    assert abs((kappa[:n_band] * o_plug[:n_band]).mean() - o_final[:n_band].mean()) < 0.01
    assert abs((kappa[n_band:] * o_plug[n_band:]).mean() - o_final[n_band:].mean()) < 0.05
    # Verify winner drift makes kappa < 1 while lognormal Jensen factor exp(+sigma^2/2) > 1
    assert cal.kappa_by_band[0] < 1.0
    assert cal.kappa_by_band[1] < 1.0


def test_strictly_earlier_folds_only_for_sigma_and_kappa():
    """Mutating outcomes and final shares in quarter k and later MUST NOT change sigma_b, kappa_b,
    or EV in quarter k."""
    df = _synth_frame(
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        races_per_quarter=25,
        runners_per_race=5,
        seed=7,
    )
    df["quarter"] = wfp.quarter_labels(df["race_date"])
    df["ln_q_hat"] = np.log(
        wfp.renormalize_shares(df["ln_share_d"] + 0.2 * df["x_move"], df["race_id"])
    )
    df["o_plug"] = wfp.plugin_odds(np.exp(df["ln_q_hat"]), payout_rate=0.80)

    cal_orig = wfp.calibrate_oof_quarters(df, edges=(3.0, 8.0), prior_weight=5.0)

    # Perturb everything in 2021Q2 and 2021Q3 massively
    df_mut = df.copy()
    later = df_mut["quarter"] >= "2021Q2"
    df_mut.loc[later, "final_odds"] = df_mut.loc[later, "final_odds"] * 3.5
    df_mut.loc[later, "ln_final_share"] = df_mut.loc[later, "ln_final_share"] - 1.5
    df_mut.loc[later, "won"] = ~df_mut.loc[later, "won"]
    cal_mut = wfp.calibrate_oof_quarters(df_mut, edges=(3.0, 8.0), prior_weight=5.0)

    # Burn-in quarter 2021Q1 has NaN calibration (no earlier OOF folds)
    q1 = df["quarter"] == "2021Q1"
    assert cal_orig.loc[q1, "sigma_b"].isna().all()
    assert cal_orig.loc[q1, "kappa_b"].isna().all()

    # 2021Q2 must be bit-identical despite mutating 2021Q2 and 2021Q3
    q2 = df["quarter"] == "2021Q2"
    assert cal_orig.loc[q2, "sigma_b"].notna().all()
    assert cal_orig.loc[q2, "kappa_b"].notna().all()
    assert np.array_equal(
        cal_orig.loc[q2, "sigma_b"].to_numpy(), cal_mut.loc[q2, "sigma_b"].to_numpy()
    )
    assert np.array_equal(
        cal_orig.loc[q2, "kappa_b"].to_numpy(), cal_mut.loc[q2, "kappa_b"].to_numpy()
    )
    assert np.array_equal(cal_orig.loc[q2, "ev"].to_numpy(), cal_mut.loc[q2, "ev"].to_numpy())


def test_ev_selection_and_settlement_refunds_and_dead_heats():
    """EV >= 1 selects bets; settles winners at win_dividend, dead heats at each co-winner's own
    dividend, non-starters refunded, missing winner dividend raises ValueError."""
    frame = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R1", "R2", "R2"],
            "horse_id": ["A", "B", "C", "D", "E"],
            "meeting_id": ["M1", "M1", "M1", "M1", "M1"],
            "starter": [True, True, False, True, True],
            "won": [True, True, False, False, True],
            "win_dividend": [240.0, 180.0, np.nan, np.nan, 450.0],
        }
    )
    ev = np.array([1.05, 1.00, 1.20, 0.99, np.nan])
    st = wfp.stakes_from_ev(ev)
    assert np.array_equal(st, np.array([100.0, 100.0, 100.0, 0.0, 0.0]))
    got = wfp.receipts(frame, st)
    # Dead-heat winners pay 240 and 180, scratched C -> 100 refund, D/E no bet
    assert np.array_equal(got, np.array([240.0, 180.0, 100.0, 0.0, 0.0]))

    # Missing dividend on backed winner raises ValueError
    bad = frame.copy()
    bad.loc[0, "win_dividend"] = np.nan
    with pytest.raises(ValueError, match="without a dividend"):
        wfp.receipts(bad, st)


def test_coverage_and_pit_diagnostics():
    rng = np.random.default_rng(123)
    n = 10_000
    sigma = np.full(n, 0.25)
    z = rng.normal(0.0, 1.0, size=n)
    ln_q_hat = np.full(n, -2.0)
    ln_final = ln_q_hat + sigma * z
    diag = wfp.coverage_and_pit(
        quarter=np.array(["2021Q2"] * (n // 2) + ["2021Q3"] * (n // 2)),
        ln_final_share=ln_final,
        ln_q_hat=ln_q_hat,
        sigma_b=sigma,
    )
    all_row = diag[diag["period"] == "all"].iloc[0]
    assert abs(all_row["cov_50"] - 0.50) < 0.02
    assert abs(all_row["cov_80"] - 0.80) < 0.02
    assert abs(all_row["cov_95"] - 0.95) < 0.015
    assert abs(all_row["pit_mean"] - 0.50) < 0.015
    assert abs(all_row["pit_sd"] - math.sqrt(1.0 / 12.0)) < 0.015


def test_score_study_end_to_end_and_worker_determinism(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    frame_bet = _synth_frame(seed=101)
    frame_t3 = _synth_frame(seed=102)
    frames = {"BET": frame_bet, "T-3": frame_t3}

    spec = wfp.build_spec(
        decisions=("BET", "T-3"),
        features=("x_move", "x_form"),
        late_features=(),
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        embargo_days=1,
        penalty_grid=(1.0, 100.0),
        late_factor=10.0,
        rounds_grid=(10, 20),
        gbm_params={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 10, "seed": 1330},
        inner_splits=2,
        odds_edges=(3.0, 8.0),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1330},
        null_seeds=(1, 2),
        payout_rate=0.80,
        win_model_ref={"family_id": "japan-gbm-blend-pl-v1", "member": "blend_best"},
    )
    # Must omit _win fits
    assert spec["share_models"] == ["ridge", "gbm"]
    assert spec["variants"] == ["board_at_d", "ridge_calibrated", "gbm_calibrated"]

    reg = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(wfp.SpecNotFrozen):
        wfp.score_study(frames, spec=spec, registry=reg, git_sha="deadbeef")

    spec_hash = reg.freeze_family(wfp.FAMILY_ID, spec)
    res1 = wfp.score_study(frames, spec=spec, registry=reg, git_sha="deadbeef", workers=1)

    # Check exported parquets exist for every scored quarter and variant at BET and T-3
    for dec in ("BET", "T-3"):
        for q in ("2021Q2", "2021Q3"):
            for variant in ("ridge_calibrated", "gbm_calibrated"):
                p = (
                    wfp.model_dir(dec)
                    / f"{wfp.FAMILY_ID}-{spec_hash[:16]}"
                    / q
                    / f"{variant}.parquet"
                )
                assert p.is_file(), f"missing export {p}"
                df_exp = pd.read_parquet(p)
                for col in (
                    "race_id",
                    "horse_id",
                    "o_plug",
                    "kappa_b",
                    "sigma_b",
                    "ev",
                    "sd_ticket",
                ):
                    assert col in df_exp.columns

    # Coverage/PIT table populated for both decisions and both share models
    assert set(res1.coverage["decision"]) == {"BET", "T-3"}
    assert set(res1.coverage["model"]) == {"ridge", "gbm"}

    # Money returns populated for frozen variants + diagnostics
    assert set(res1.returns["variant"]).issuperset(
        {
            "board_at_d",
            "ridge_calibrated",
            "gbm_calibrated",
            "ridge_plugin",
            "gbm_plugin",
            "ridge_lognorm",
            "gbm_lognorm",
        }
    )

    # Worker parallelism produces identical predictions
    reg2 = Registry(tmp_path / "registry2.jsonl", holdout_log=tmp_path / "holdout2.jsonl")
    reg2.freeze_family(wfp.FAMILY_ID, spec)
    res2 = wfp.score_study(frames, spec=spec, registry=reg2, git_sha="deadbeef", workers=2)
    p1 = res1.predictions.sort_values(["decision", "model", "race_id", "horse_id"]).reset_index(
        drop=True
    )
    p2 = res2.predictions.sort_values(["decision", "model", "race_id", "horse_id"]).reset_index(
        drop=True
    )
    assert np.allclose(p1["ev"].to_numpy(), p2["ev"].to_numpy(), equal_nan=True)

    # Registry records must include overall development fold, leaderboard metadata, and omit NaN
    # 0-bet quarters so rows_from_registry can classify them cleanly.
    from horsetrack.core.eval.leaderboard import rows_from_registry

    records = [r for r in reg.records() if r.family_id == wfp.FAMILY_ID]
    assert len(records) == 6
    for rec in records:
        assert "leaderboard" in rec.params
        folds = {m.fold for m in rec.metrics}
        assert "development" in folds
        for m in rec.metrics:
            assert math.isfinite(m.value)
            assert m.n > 0
    lb_rows = [r for r in rows_from_registry(reg) if r.family_id == wfp.FAMILY_ID]
    assert len(lb_rows) == 6
    assert all(r.status != "unmeasured" for r in lb_rows)


def test_study_spec_d21_no_hardcoded_member_and_per_decision_fills():
    from horsetrack.countries.japan.studies import win_forecast_price_run as wfpr

    spec = wfpr.study_spec()
    assert spec["win_model_ref"] == {"family_id": "japan-gbm-blend-pl-v1", "member": "chosen"}
    assert "BET" in spec["fills"] and "T-3" in spec["fills"]
    assert isinstance(spec["fills"]["BET"], dict) and isinstance(spec["fills"]["T-3"], dict)
    # Per-decision fills helper picks the matching decision mapping
    assert wfp._fills_for_decision(spec, "BET") == spec["fills"]["BET"]
    assert wfp._fills_for_decision(spec, "T-3") == spec["fills"]["T-3"]


def test_resolve_chosen_win_member_dynamic(tmp_path: Path):
    from horsetrack.countries.japan.studies import gbm_blend_pl as gbp
    from horsetrack.countries.japan.studies import win_forecast_price_run as wfpr

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    up_spec = {
        "family_id": "japan-gbm-blend-pl-v1",
        "primary_decision": "BET",
        "members": [{"name": "m_a"}, {"name": "m_b"}],
        "selection": {"rule": "best_gain_positive_lo", "tie_order": ["m_a", "m_b"]},
    }
    up_hash = reg.freeze_family("japan-gbm-blend-pl-v1", up_spec)
    comp_dir = tmp_path / "reports" / "gbm-blend-pl"
    comp_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "member": "m_a",
                "decision": "BET",
                "reference": gbp.ANCHOR,
                "metric": "win_ll",
                "period": "all",
                "races": 100,
                "meetings": 10,
                "gain": 0.002,
                "lo": 0.001,
                "hi": 0.003,
            },
            {
                "member": "m_b",
                "decision": "BET",
                "reference": gbp.ANCHOR,
                "metric": "win_ll",
                "period": "all",
                "races": 100,
                "meetings": 10,
                "gain": 0.008,
                "lo": 0.006,
                "hi": 0.010,
            },
        ]
    ).to_parquet(comp_dir / f"japan-gbm-blend-pl-v1-{up_hash[:16]}-comparison.parquet", index=False)

    assert (
        wfpr.resolve_chosen_win_member(
            "japan-gbm-blend-pl-v1", registry=reg, reports_root=tmp_path / "reports"
        )
        == "m_b"
    )


def test_family_id_bumped_to_v2():
    assert wfp.FAMILY_ID == "japan-win-forecast-price-v2"


def test_store_builds_handles_multi_decision_spec(tmp_path: Path, monkeypatch):
    import json

    from horsetrack.countries.japan.features.store import store_dir
    from horsetrack.countries.japan.studies import win_forecast_price_run as wfpr

    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    for dec in ("BET", "T-3"):
        m_path = store_dir() / "market" / dec / "manifest.json"
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps({"years": {"2021": {"sha256": "abc123"}}}), encoding="utf-8")
    spec = wfpr.study_spec()
    builds = wfpr._store_builds(spec)
    assert "store_market_BET" in builds
    assert "store_market_T-3" in builds
    assert "frame_runs" in builds
    assert "frame_y_price" in builds


def test_runner_defers_lightgbm_import():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "class BlockLgb:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'lightgbm' or name.startswith('lightgbm.'):\n"
        "            raise ImportError('blocked lightgbm for CLI importability test')\n"
        "sys.meta_path.insert(0, BlockLgb())\n"
        "import horsetrack.countries.japan.studies.win_forecast_price_run\n"
        "import horsetrack.cli\n"
        "assert 'lightgbm' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_resolve_win_predictions_pins_hash_and_checks_scored_quarters(tmp_path: Path):
    import os

    from horsetrack.countries.japan.studies import win_forecast_price_run as wfpr

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    up_hash = reg.freeze_family("japan-gbm-blend-pl-v1", {"family_id": "japan-gbm-blend-pl-v1"})
    model_root = tmp_path / "models" / "gbm_softmax"

    pinned_dir = model_root / "BET" / f"japan-gbm-blend-pl-v1-{up_hash[:16]}"
    newer_dir = model_root / "BET" / "japan-gbm-blend-pl-v1-ffffffffffffffff"
    foreign_dir = model_root / "BET" / "japan-gbm-challenger-v2-aaaaaaaaaaaaaaaa"

    for d, p_val in ((pinned_dir, 0.25), (newer_dir, 0.99), (foreign_dir, 0.50)):
        q_dir = d / "2021Q2"
        q_dir.mkdir(parents=True)
        pd.DataFrame({"race_id": ["r1"], "horse_id": ["h1"], "p": [p_val]}).to_parquet(
            q_dir / "blend_best-predictions.parquet", index=False
        )
    # Give newer_dir a newer mtime to confirm pinning beats mtime ordering.
    os.utime(pinned_dir, (1_700_000_000, 1_700_000_000))
    os.utime(newer_dir, (1_800_000_000, 1_800_000_000))

    # Burn-in 2021Q1 absent is allowed; scored 2021Q2 comes from pinned_dir (p == 0.25).
    out = wfpr.resolve_win_predictions(
        "BET",
        model_root=model_root,
        family_id="japan-gbm-blend-pl-v1",
        member="blend_best",
        quarters=["2021Q1", "2021Q2"],
        registry=reg,
    )
    assert out["p"].tolist() == [0.25]

    # Missing scored quarter 2021Q3 must raise FileNotFoundError rather than silent NaN.
    with pytest.raises(FileNotFoundError, match="2021Q3"):
        wfpr.resolve_win_predictions(
            "BET",
            model_root=model_root,
            family_id="japan-gbm-blend-pl-v1",
            member="blend_best",
            quarters=["2021Q1", "2021Q2", "2021Q3"],
            registry=reg,
        )

    # Unrelated family must NOT be picked as a fallback when requested family is missing.
    with pytest.raises(FileNotFoundError):
        wfpr.resolve_win_predictions(
            "BET",
            model_root=model_root,
            family_id="japan-missing-family-v1",
            member="blend_best",
            quarters=["2021Q1", "2021Q2"],
        )


def test_run_study_records_failed_entries_on_exception(tmp_path: Path):
    from horsetrack.countries.japan.studies import win_forecast_price_run as wfpr

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    spec = wfpr.study_spec()

    def _boom(_spec):
        raise RuntimeError("boom during load")

    with pytest.raises(RuntimeError, match="boom during load"):
        wfpr.run_study(out_dir=tmp_path / "reports", registry=reg, spec=spec, load=_boom)

    failed = [r for r in reg.records() if r.family_id == wfp.FAMILY_ID]
    assert len(failed) == 6
    assert all(r.status == "failed" for r in failed)
    assert all("leaderboard" in r.params for r in failed)
    assert all("boom during load" in str(r.notes.get("error", "")) for r in failed)

    # Unfrozen upstream family must raise FileNotFoundError instead of falling back
    model_root = tmp_path / "models" / "gbm_softmax"
    (model_root / "BET" / "japan-gbm-blend-pl-v1-ffffffffffffffff").mkdir(parents=True)
    reg_empty = Registry(tmp_path / "reg_empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        wfpr.resolve_win_predictions(
            "BET",
            model_root=model_root,
            family_id="japan-gbm-blend-pl-v1",
            member="cand_a",
            quarters=["2021Q2"],
            registry=reg_empty,
        )
