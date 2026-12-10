"""Tests for #1359: Per-pool OOF EV post-calibration and cross-fitted DML confidence attribution."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import ev_calibration_dml as ecd
from horsetrack.countries.japan.studies import ev_calibration_dml_run as ecdr
from horsetrack.countries.japan.studies import multipool_router as mr


def _synth_candidates_and_dml(
    *,
    quarters: tuple[str, ...] = ("2021Q3", "2021Q4", "2022Q1"),
    races_per_quarter: int = 16,
    seed: int = 1359,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Synthetic `{decision: candidates_df}` across the 4 locked pools (`WIN`, `PLACE`,
    `BRACKET_QUINELLA`, `QUINELLA`, where `QUINELLA` has raw EV over-optimism while WAKU
    and `PLACE` are calibrated) plus synthetic runner-level feature frames containing
    one pure noisy proxy of market `ln_q` and one genuine orthogonal alpha concept."""
    rng = np.random.default_rng(seed)
    prev_q = {"2021Q3": "2021Q2", "2021Q4": "2021Q3", "2022Q1": "2021Q4"}
    cand_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}
    runner_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        tq = prev_q[q]
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 4 % 80))
            venue = "TOK" if r % 2 == 0 else "KYO"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            n_run = 8
            # True non-market orthogonal signal z_alpha (independent of market crowd bias)
            z_alpha = rng.normal(0.0, 1.0, size=n_run)
            z_alpha -= z_alpha.mean()
            crowd_logit = rng.normal(0.0, 0.9, size=n_run)
            q_mkt = np.exp(crowd_logit)
            q_mkt /= q_mkt.sum()
            ln_q = np.log(q_mkt)

            # True win/place generating abilities combine ln_q + 0.55 * z_alpha
            true_u = ln_q + 0.55 * z_alpha
            true_p = np.exp(true_u - true_u.max())
            true_p /= true_p.sum()
            order = rng.choice(n_run, size=3, replace=False, p=true_p)
            fin_pos = np.full(n_run, 6, dtype=int)
            fin_pos[order[0]] = 1
            fin_pos[order[1]] = 2
            fin_pos[order[2]] = 3

            for dec in ("T-3", "BET"):
                for h in range(n_run):
                    hid = f"jra:{race_id}:h{h + 1}"
                    row_r = {
                        "race_id": race_id,
                        "horse_id": hid,
                        "race_date": pd.Timestamp(r_date),
                        "quarter": q,
                        "meeting_id": meeting_id,
                        "ln_q": float(ln_q[h]),
                        "q_d": float(q_mkt[h]),
                        "finish_pos": int(fin_pos[h]),
                        "u": float(true_u[h]),
                        # Pure noisy proxy of ln_q (zero orthogonal alpha)
                        "proxy_mkt_1": float(
                            1.8 * ln_q[h] + 0.3 * (ln_q[h] ** 2) + rng.normal(0.0, 0.25)
                        ),
                        "proxy_mkt_2": float(-0.9 * ln_q[h] + rng.normal(0.0, 0.30)),
                        # Genuine non-market orthogonal alpha
                        "true_alpha_1": float(z_alpha[h] + rng.normal(0.0, 0.25)),
                        "true_alpha_2": float(0.7 * z_alpha[h] + rng.normal(0.0, 0.35)),
                        # Pure zero-signal noise concept
                        "noise_1": float(rng.normal(0.0, 1.0)),
                    }
                    runner_rows[dec].append(row_r)

                # Build candidates across the 4 locked pools
                for pool, rate, inflate, base_pool in (
                    ("WIN", 0.80, 1.0, np.nan),
                    ("PLACE", 0.80, 1.0, np.nan),
                    ("BRACKET_QUINELLA", 0.775, 1.0, 14_000_000.0),
                    (
                        "QUINELLA",
                        0.775,
                        1.32,
                        np.nan,
                    ),  # QUINELLA intentionally over-optimistic raw EV
                ):
                    for i in range(6):
                        h_a = i % n_run
                        h_b = (i + 1) % n_run
                        if pool in ("WIN", "PLACE"):
                            t_key = f"jra:{race_id}:h{h_a + 1}"
                            h_ids = t_key
                            p_true = (
                                float(true_p[h_a])
                                if pool == "WIN"
                                else float(min(0.85, 2.7 * true_p[h_a]))
                            )
                            q_c = float(q_mkt[h_a])
                            hit = (
                                bool(fin_pos[h_a] == 1)
                                if pool == "WIN"
                                else bool(fin_pos[h_a] <= 3)
                            )
                        else:
                            t_key = f"{i + 1},{i + 2}"
                            h_ids = f"jra:{race_id}:h{h_a + 1}|jra:{race_id}:h{h_b + 1}"
                            p_ab = true_p[h_a] * true_p[h_b] / max(
                                1.0 - true_p[h_a], 1e-6
                            ) + true_p[h_b] * true_p[h_a] / max(1.0 - true_p[h_b], 1e-6)
                            q_ab = q_mkt[h_a] * q_mkt[h_b] / max(1.0 - q_mkt[h_a], 1e-6) + q_mkt[
                                h_b
                            ] * q_mkt[h_a] / max(1.0 - q_mkt[h_b], 1e-6)
                            p_true = float(min(0.75, p_ab))
                            q_c = float(max(0.005, q_ab))
                            hit = bool(fin_pos[h_a] <= 2 and fin_pos[h_b] <= 2)

                        o_d = max(1.2, float(np.floor((rate / max(q_c, 0.01)) * 10.0) / 10.0))
                        div = float(np.floor(o_d * 100.0 / 10.0) * 10.0) if hit else np.nan
                        ev_raw = float(p_true * o_d * inflate)
                        sd_d = float(np.sqrt(max(p_true * (1.0 - p_true), 1e-4)) * o_d)
                        cand_rows[dec].append(
                            {
                                "race_id": race_id,
                                "race_date": pd.Timestamp(r_date),
                                "quarter": q,
                                "train_end_quarter": tq,
                                "meeting_id": meeting_id,
                                "pool": pool,
                                "ticket_key": t_key,
                                "horse_ids": h_ids,
                                "q_pool_d": q_c,
                                "ev": ev_raw,
                                "sd_ticket": sd_d,
                                "pool_yen": base_pool,
                                "v_hat": base_pool,
                                "hit": hit,
                                "dividend": div,
                                "starter": True,
                                "refunded": False,
                                "is_jump": False,
                                "floor_bound": False,
                            }
                        )

    return (
        {d: pd.DataFrame(rows) for d, rows in cand_rows.items()},
        {d: pd.DataFrame(rows) for d, rows in runner_rows.items()},
    )


def test_monotone_eb_pav_calibrator_properties_and_strict_prior_quarter_causality() -> None:
    """#1359 test 1: Monotone PAV + empirical-Bayes post-calibrator is non-decreasing in raw EV,
    bounded under thin extreme tail samples, and bit-invariant for quarter k when quarters >= k
    are perturbed."""
    cands, _ = _synth_candidates_and_dml()
    bet = cands["BET"].copy()

    # Extreme thin-sample outlier in 2021Q3: 1 lucky hit at EV_raw = 3.5 paying 200x (20,000 yen)
    thin_idx = bet[bet["quarter"] == "2021Q3"].index[0]
    bet.loc[thin_idx, "pool"] = "WIN"
    bet.loc[thin_idx, "ev"] = 3.50
    bet.loc[thin_idx, "hit"] = True
    bet.loc[thin_idx, "dividend"] = 20_000.0

    cal_q4 = ecd.fit_pool_ev_calibrator_oof(bet, quarter="2021Q4", pool="WIN", prior_weight=100.0)
    grid = np.linspace(0.30, 4.00, 200)
    mapped = cal_q4.predict(grid)

    # Strictly non-decreasing across entire domain
    assert np.all(np.diff(mapped) >= -1e-12)
    # Bounded under thin tail sample (never extrapolates near 200x; capped <= MAX_EV_CAL)
    assert np.all(np.isfinite(mapped))
    assert float(mapped.max()) <= ecd.MAX_EV_CAL
    assert float(mapped.min()) >= ecd.MIN_EV_CAL

    # Perturb all rows in quarters >= 2021Q4; fitted calibrator for 2021Q4 must be bit-identical
    bet_pert = bet.copy()
    future = bet_pert["quarter"] >= "2021Q4"
    bet_pert.loc[future, "ev"] = 4.99
    bet_pert.loc[future, "hit"] = True
    bet_pert.loc[future, "dividend"] = 99_990.0

    cal_q4_pert = ecd.fit_pool_ev_calibrator_oof(
        bet_pert, quarter="2021Q4", pool="WIN", prior_weight=100.0
    )
    np.testing.assert_array_equal(cal_q4.predict(grid), cal_q4_pert.predict(grid))


def test_neyman_orthogonal_dml_recovers_zero_on_market_proxy_and_positive_on_true_alpha() -> None:
    """#1359 test 2: Chronological cross-fitted Neyman-orthogonal DML recovers zero orthogonal
    effect (within meeting-clustered SE) on a pure noisy proxy of market `ln_q`, while recovering
    strongly positive orthogonal signal on true non-market alpha, using strictly prior folds."""
    _, runners_by_d = _synth_candidates_and_dml(
        quarters=("2021Q3", "2021Q4", "2022Q1"), races_per_quarter=45, seed=2026
    )
    df = runners_by_d["BET"]
    concept_cols = {
        "market_proxy": ["proxy_mkt_1", "proxy_mkt_2"],
        "true_alpha": ["true_alpha_1", "true_alpha_2"],
        "pure_noise": ["noise_1"],
    }

    fit_q1 = ecd.fit_cross_fitted_dml_oof(
        df,
        quarter="2022Q1",
        concept_columns=concept_cols,
        embargo_days=7,
    )
    attr = fit_q1.attribution.set_index("concept")

    # Market proxy has zero true effect net of ln_q (|t| < 2.5)
    assert abs(float(attr.loc["market_proxy", "t_stat"])) < 2.5
    # True non-market alpha is strongly detected (theta > 0, t_stat > 3.5, partial_r2 > 0)
    assert float(attr.loc["true_alpha", "theta"]) > 0.0
    assert float(attr.loc["true_alpha", "t_stat"]) > 3.5
    assert float(attr.loc["true_alpha", "partial_r2"]) > 0.0

    # Strictly prior folds (< 2022Q1): corrupting 2022Q1 outcomes/features cannot alter fit_q1
    df_pert = df.copy()
    m_q1 = df_pert["quarter"] >= "2022Q1"
    df_pert.loc[m_q1, "finish_pos"] = 1
    df_pert.loc[m_q1, "proxy_mkt_1"] = 999.0
    fit_q1_pert = ecd.fit_cross_fitted_dml_oof(
        df_pert,
        quarter="2022Q1",
        concept_columns=concept_cols,
        embargo_days=7,
    )
    pd.testing.assert_frame_equal(fit_q1.attribution, fit_q1_pert.attribution)

    # Scored runner confidence on 2021Q4 correlates positively with true_alpha_1 and not future Q1
    q4_rows = df[df["quarter"] == "2021Q4"].reset_index(drop=True)
    conf_q4 = fit_q1.score_runners(q4_rows)
    assert len(conf_q4) == len(q4_rows)
    assert float(np.corrcoef(conf_q4, q4_rows["true_alpha_1"].to_numpy(float))[0, 1]) > 0.50

    # Adding pre-decision scratched/unpriced spine rows (`ln_q = NaN`) must return NaN on those
    # rows and leave every priced runner's `conf_dml` bit-identical
    scr_row = q4_rows.iloc[[0]].copy()
    scr_row["horse_id"] = "jra:scratched_pre_d"
    scr_row["ln_q"] = np.nan
    scr_row["q_d"] = np.nan
    scr_row["true_alpha_1"] = np.nan
    q4_with_scr = pd.concat([q4_rows, scr_row], ignore_index=True)
    conf_with_scr = fit_q1.score_runners(q4_with_scr)
    assert np.isnan(conf_with_scr[-1])
    np.testing.assert_allclose(conf_q4, conf_with_scr[:-1], rtol=0.0, atol=1e-12)


def test_score_study_exports_spa_stepm_leaderboard_and_runner_governance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1359 test 3: SpecNotFrozen, causal exported post-calibrated candidate parquets, SPA & StepM,
    leaderboard BLOCK_FIELDS + n_meetings contract, failed-to-scored family_size parity, and
    CI-safe execution with HORSETRACK_DATA_DIR unset."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands, runners = _synth_candidates_and_dml()
    concept_cols = {
        "market_proxy": ["proxy_mkt_1", "proxy_mkt_2"],
        "true_alpha": ["true_alpha_1", "true_alpha_2"],
        "pure_noise": ["noise_1"],
    }
    spec = ecdr.study_spec(
        quarters=("2021Q3", "2021Q4", "2022Q1"),
        concept_columns=concept_cols,
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1359},
    )
    assert set(spec["pools"]) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(ecd.SpecNotFrozen):
        ecd.score_study(
            cands,
            runners,
            spec=spec,
            registry=reg,
            git_sha="deadbeef",
            export_root=tmp_path / "exp",
        )

    def _fail(_s):
        raise RuntimeError("calibration load error")

    with pytest.raises(RuntimeError, match="calibration load error"):
        ecdr.run_study(out_dir=tmp_path / "out", registry=reg, spec=spec, load=_fail)
    expected_n = len(ecd.all_variant_specs(pools=spec["pools"], margins=spec["margins"]))
    assert reg.family_size(ecd.FAMILY_ID) == expected_n

    outcome = ecdr.run_study(
        out_dir=tmp_path / "out",
        registry=reg,
        spec=spec,
        load=lambda _s: (cands, runners),
    )
    assert outcome.report_path.is_file()
    assert reg.family_size(ecd.FAMILY_ID) == expected_n

    # Verify causal post-calibrated candidate parquets were exported for scored quarters
    stem = f"{ecd.FAMILY_ID}-{outcome.spec_hash[:16]}"
    exp_q4 = pd.read_parquet(
        outcome.export_root / "BET" / stem / "2021Q4" / "calibrated-candidates.parquet"
    )
    mr.verify_causal_inputs(exp_q4)
    assert {"ev_raw", "ev_cal", "sd_ticket", "conf_dml", "horse_ids"}.issubset(exp_q4.columns)
    assert "dividend" not in exp_q4.columns and "hit" not in exp_q4.columns

    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == ecd.FAMILY_ID]
    assert len(lb_rows) == expected_n
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )
