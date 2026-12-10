"""Tests for #1368: Dual-stage full-store ordering ensemble with intraday bias and pair synergy."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import dual_stage_order as dso
from horsetrack.countries.japan.studies import dual_stage_order_run as dsor


def _make_intraday_card() -> pd.DataFrame:
    """Synthetic single-day 2-venue card testing 30-minute causal track-bias boundaries."""
    rows: list[dict] = []
    # TOK turf races at 10:00 (600m), 10:25 (625m), 10:40 (640m), 11:30 (690m)
    # Plus TOK dirt race at 11:00 (660m) and NAK turf race at 11:30 (690m)
    schedule = [
        ("r1_tok_turf", "TOK", "turf", 1, 600.0, 0),  # inside speed wins -> strong rail+front bias
        (
            "r2_tok_turf",
            "TOK",
            "turf",
            2,
            625.0,
            0,
        ),  # at T-3 (622m), r1 (600+30=630 > 622) NOT eligible!
        (
            "r3_tok_turf",
            "TOK",
            "turf",
            3,
            640.0,
            0,
        ),  # at T-3 (637m), r1 (630 <= 637) IS eligible, r2 (655) NOT!
        ("r4_tok_dirt", "TOK", "dirt", 4, 660.0, 5),  # dirt: must NOT inherit turf bias!
        (
            "r5_tok_turf",
            "TOK",
            "turf",
            5,
            690.0,
            1,
        ),  # at T-3 (687m), r1 (630) & r2 (655) eligible; r3 (670 <= 687) eligible!
        ("r6_nak_turf", "NAK", "turf", 1, 690.0, 5),  # NAK: must NOT inherit TOK bias!
    ]
    for rid, venue, surf, rno, post_m, winner_idx in schedule:
        n_run = 6
        q_base = np.full(n_run, 1.0 / n_run)
        for i in range(n_run):
            draw_rel = i / float(n_run - 1)  # i=0 is rail (0.0), i=5 is wide (1.0)
            early = 0.90 if i <= 1 else (0.50 if i <= 3 else 0.15)
            if i == winner_idx:
                fin = 1.0
            elif i == (winner_idx + 1) % n_run:
                fin = 2.0
            else:
                fin = float(i + 3)
            rows.append(
                {
                    "race_id": rid,
                    "horse_id": f"{rid}_h{i}",
                    "race_date": pd.Timestamp("2025-05-10"),
                    "venue": venue,
                    "surface": surf,
                    "race_no": rno,
                    "post_minutes": post_m,
                    "draw": i + 1,
                    "field_size": n_run,
                    "draw_rel": draw_rel,
                    "style_early_pct": early,
                    "q": float(q_base[i]),
                    "won": fin == 1.0,
                    "finish": fin,
                }
            )
    return pd.DataFrame(rows)


def _make_synth_study_frames(
    *,
    quarters: tuple[str, ...] = ("2021Q1", "2021Q2", "2021Q3"),
    races_per_quarter: int = 14,
    n_runners: int = 6,
    seed: int = 1368,
) -> dict[str, pd.DataFrame]:
    """Synthetic multi-quarter development frames (`BET` and `T-3`) with genuine Stage-1,
    Stage-2 grinder, intraday rail bias, and front-runner duel penalties."""
    rng = np.random.default_rng(seed)
    frames: dict[str, list[dict]] = {"BET": [], "T-3": []}

    # Include a warm-up historical year (2020) before 2021Q1 so outer fold 2021Q1 has training rows
    all_periods = ("2020Q3", "2020Q4", *quarters)
    for p_idx, q_label in enumerate(all_periods):
        start_d = pd.Period(q_label, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            day = start_d + timedelta(days=int((r // 4) * 14))
            venue = "TOK" if (r % 2 == 0) else "NAK"
            surf = "turf" if (r % 3 != 0) else "dirt"
            rno = (r % 4) * 3 + 1  # 1, 4, 7, 10 -> spaced > 90 mins apart on same day!
            post_m = 580.0 + rno * 35.0
            rid = f"jra:{day.isoformat()}:{venue}:{p_idx}_{r:02d}"
            meeting_id = f"{day.isoformat()}:{venue}"
            rc = ("DEBUT", "MAIDEN", "C1", "L", "G3")[r % 5]
            wt = "handicap" if (r % 4 == 3) else "set"
            is_fem_race = r % 3 == 1

            raw_mkt = rng.normal(0.0, 0.7, size=n_runners)
            q_mkt = np.exp(raw_mkt - np.max(raw_mkt))
            q_mkt = q_mkt / q_mkt.sum()
            odds_d = np.maximum(1.1, np.floor((0.80 / q_mkt) * 10.0) / 10.0)
            q_norm = (1.0 / odds_d) / np.sum(1.0 / odds_d)

            feat_speed = rng.uniform(0.05, 0.95, size=n_runners)
            feat_grind = rng.normal(0.0, 1.0, size=n_runners)
            feat_idm = rng.normal(0.0, 1.0, size=n_runners)
            draw_rel = np.linspace(0.0, 1.0, n_runners)
            brackets = np.minimum(8, np.arange(1, n_runners + 1))
            is_deb = np.full(n_runners, 1.0 if rc == "DEBUT" else 0.0)
            c_starts = np.where(
                is_deb > 0.5, 0.0, rng.integers(1, 12, size=n_runners).astype(float)
            )
            sire_deb = rng.normal(0.0, 1.0, size=n_runners)

            # True data-generating process:
            # Stage 1 favors speed + idm + rail; Stage 2 favors feat_grind & penalizes dual speed
            u1_true = (
                np.log(q_norm)
                + 0.45 * feat_idm
                + 0.35 * (feat_speed - 0.5)
                + 0.30 * (0.5 - draw_rel)
                + 0.25 * is_deb * sire_deb
            )
            p1_true = np.exp(u1_true - np.max(u1_true))
            p1_true /= p1_true.sum()
            w_idx = int(rng.choice(n_runners, p=p1_true))

            rem = [idx for idx in range(n_runners) if idx != w_idx]
            duel_pen = np.array(
                [
                    -0.9 * max(0.0, feat_speed[w_idx] - 0.5) * max(0.0, feat_speed[j] - 0.5)
                    for j in rem
                ]
            )
            u2_rem = np.log(q_norm[rem]) + 0.55 * feat_grind[rem] + duel_pen
            p2_rem = np.exp(u2_rem - np.max(u2_rem))
            p2_rem /= p2_rem.sum()
            s2_idx = int(rem[int(rng.choice(len(rem), p=p2_rem))])

            rem3 = [idx for idx in rem if idx != s2_idx]
            u3_rem = np.log(q_norm[rem3]) + 0.45 * feat_grind[rem3]
            p3_rem = np.exp(u3_rem - np.max(u3_rem))
            p3_rem /= p3_rem.sum()
            s3_idx = int(rem3[int(rng.choice(len(rem3), p=p3_rem))])

            fin_arr = np.full(n_runners, 5.0)
            fin_arr[w_idx] = 1.0
            fin_arr[s2_idx] = 2.0
            fin_arr[s3_idx] = 3.0
            other_pos = 4.0
            for idx in range(n_runners):
                if idx not in (w_idx, s2_idx, s3_idx):
                    fin_arr[idx] = other_pos
                    other_pos += 1.0

            win_div = float(np.floor(odds_d[w_idx] * 100.0 / 10.0) * 10.0)
            for dec in ("BET", "T-3"):
                for i in range(n_runners):
                    frames[dec].append(
                        {
                            "race_id": rid,
                            "horse_id": f"h_{p_idx}_{r}_{i}",
                            "horse_no": i + 1,
                            "bracket": int(brackets[i]),
                            "draw": i + 1,
                            "race_date": pd.Timestamp(day),
                            "venue": venue,
                            "meeting_id": meeting_id,
                            "surface": surf,
                            "race_no": rno,
                            "post_minutes": post_m,
                            "race_class": rc,
                            "weight_type": wt,
                            "field_size": n_runners,
                            "sex": "F" if is_fem_race else ("F" if i % 3 == 0 else "M"),
                            "trainer_code": f"tr_{i % 4}",
                            "starter": True,
                            "won": bool(i == w_idx),
                            "finish": float(fin_arr[i]),
                            "odds_d": float(odds_d[i]),
                            "final_odds": float(odds_d[i]),
                            "q": float(q_norm[i]),
                            "win_dividend": win_div if i == w_idx else 0.0,
                            # Core store feature columns
                            "jrdb_kyi_idm": float(feat_idm[i]),
                            "jrdb_joa_ls_index": float(feat_grind[i]),
                            "form_finish_pct_decayed": float(0.5 + 0.2 * feat_grind[i]),
                            "style_early_pct": float(feat_speed[i]),
                            "draw_rel": float(draw_rel[i]),
                            "is_debut": float(is_deb[i]),
                            "career_starts": float(c_starts[i]),
                            "sire_debut_ae": float(sire_deb[i]),
                            "win_velocity_5m": float(rng.normal(0.0, 0.02)),
                        }
                    )
    return {dec: pd.DataFrame(rows) for dec, rows in frames.items()}


def test_intraday_track_bias_strict_30min_venue_and_surface_causality() -> None:
    """Earlier races must satisfy `post_earlier + 30.0 <= decision_min(r)` on the exact same
    `(race_date, venue, surface)`; simultaneous/recent (< 30m), later, other-surface, and
    other-venue races must never leak."""
    card = _make_intraday_card()
    bias_t3 = dso.compute_intraday_track_bias(card, decision="T-3")

    assert len(bias_t3) == len(card)
    for col in (
        "intraday_draw_bias",
        "intraday_front_bias",
        "intraday_draw_ae",
        "intraday_front_ae",
    ):
        assert col in bias_t3.columns
        assert np.all(np.isfinite(bias_t3[col].to_numpy(float)))

    by_race = bias_t3.assign(race_id=card["race_id"]).groupby("race_id", sort=False).first()
    # R1 (first race of day) and R2 (only 22 mins after R1 post at T-3!) must see 0 prior races
    assert float(by_race.loc["r1_tok_turf", "intraday_prior_races"]) == 0.0
    assert float(by_race.loc["r1_tok_turf", "intraday_draw_bias"]) == 0.0
    assert float(by_race.loc["r2_tok_turf", "intraday_prior_races"]) == 0.0
    assert float(by_race.loc["r2_tok_turf", "intraday_draw_bias"]) == 0.0

    # R3 (post 640 -> T-3 at 637 >= 600 + 30) sees R1 (inside speed winner -> rail+front bias)
    assert float(by_race.loc["r3_tok_turf", "intraday_prior_races"]) == 1.0
    assert float(by_race.loc["r3_tok_turf", "intraday_draw_bias"]) > 0.0
    assert float(by_race.loc["r3_tok_turf", "intraday_front_bias"]) > 0.0

    # R4 (TOK dirt) and R6 (NAK turf) must see 0 prior races (strict surface & venue isolation)
    assert float(by_race.loc["r4_tok_dirt", "intraday_prior_races"]) == 0.0
    assert float(by_race.loc["r4_tok_dirt", "intraday_draw_bias"]) == 0.0
    assert float(by_race.loc["r6_nak_turf", "intraday_prior_races"]) == 0.0
    assert float(by_race.loc["r6_nak_turf", "intraday_draw_bias"]) == 0.0

    # Perturbing R5's future winner must not change R1..R3's bias by a single bit
    card_mut = card.copy()
    m_r5 = card_mut["race_id"] == "r5_tok_turf"
    card_mut.loc[m_r5, "won"] = False
    card_mut.loc[m_r5, "finish"] = 6.0
    card_mut.loc[card_mut.index[m_r5][-1], "won"] = True
    card_mut.loc[card_mut.index[m_r5][-1], "finish"] = 1.0
    bias_mut = dso.compute_intraday_track_bias(card_mut, decision="T-3")
    early_mask = card["race_id"].isin(["r1_tok_turf", "r2_tok_turf", "r3_tok_turf"]).to_numpy()
    np.testing.assert_allclose(
        bias_t3.loc[early_mask, "intraday_draw_ae"].to_numpy(float),
        bias_mut.loc[early_mask, "intraday_draw_ae"].to_numpy(float),
        rtol=0.0,
        atol=1e-15,
    )


def test_simplex_blend_oof_and_dual_stage_synergy_probability_axioms() -> None:
    """3-family simplex weights must lie in Delta^3, stay invariant to `>= q` perturbations,
    normalize all runner/pair probabilities cleanly, and penalize two-leader pace duels."""
    rng = np.random.default_rng(42)
    rows: list[dict] = []
    for q_name in ("2021Q1", "2021Q2", "2021Q3"):
        for r in range(25):
            rid = f"{q_name}_r{r}"
            ln_q = rng.normal(-1.8, 0.5, size=5)
            ln_q -= np.log(np.sum(np.exp(ln_q)))
            sig1 = rng.normal(0.0, 0.8, size=5)
            sig2 = rng.normal(0.0, 0.8, size=5)
            noise3 = rng.normal(0.0, 0.8, size=5)
            u_true = ln_q + 0.6 * sig1 + 0.4 * sig2
            p_true = np.exp(u_true - np.max(u_true))
            p_true /= p_true.sum()
            w_i = int(rng.choice(5, p=p_true))
            for i in range(5):
                rows.append(
                    {
                        "quarter": q_name,
                        "race_id": rid,
                        "won": i == w_i,
                        "ln_q": float(ln_q[i]),
                        "f_0": float(sig1[i] - sig1.mean()),
                        "f_1": float(sig2[i] - sig2.mean()),
                        "f_2": float(noise3[i] - noise3.mean()),
                    }
                )
    oof = pd.DataFrame(rows)
    w_q3, b_q3 = dso.fit_simplex_blend_oof(oof, "2021Q3", margin_cols=("f_0", "f_1", "f_2"))
    assert w_q3.shape == (3,)
    assert np.all(w_q3 >= -1e-12)
    assert float(np.sum(w_q3)) == pytest.approx(1.0, abs=1e-9)
    assert b_q3 > 0.0
    assert float(w_q3[0] + w_q3[1]) > float(w_q3[2])

    # Strict `< quarter` invariance: corrupting 2021Q3 outcomes cannot change 2021Q3 weights
    oof_mut = oof.copy()
    m3 = oof_mut["quarter"] == "2021Q3"
    oof_mut.loc[m3, "won"] = ~oof_mut.loc[m3, "won"]
    w_mut, b_mut = dso.fit_simplex_blend_oof(oof_mut, "2021Q3", margin_cols=("f_0", "f_1", "f_2"))
    np.testing.assert_allclose(w_q3, w_mut, rtol=0.0, atol=1e-12)
    assert b_q3 == pytest.approx(b_mut, abs=1e-12)

    # Test dual-stage + pairwise synergy probability axioms & pace-duel penalty
    # Runners 0 & 1 are both front-runners (early=0.95); Runner 2 is a stalker/closer (early=0.15)
    # Give Runners 0, 1, 2 identical u_1 and identical u_2: with negative duel theta_0 < 0,
    # pair {0, 2} (speed + stalker) must beat {0, 1} (two leaders) in top-2 probability!
    u1 = np.array([0.5, 0.5, 0.5, -0.5, -1.0])
    u2 = np.array([0.4, 0.4, 0.4, -0.4, -0.8])
    u3 = u2.copy()
    race_df = pd.DataFrame(
        {
            "race_id": ["r_pace"] * 5,
            "horse_id": ["h0", "h1", "h2", "h3", "h4"],
            "horse_no": [1, 2, 3, 4, 5],
            "bracket": [1, 2, 3, 4, 5],
            "style_early_pct": [0.95, 0.95, 0.15, 0.40, 0.30],
            "draw_rel": [0.25, 0.25, 0.25, 0.75, 1.00],
            "intraday_draw_bias": [0.0] * 5,
            "trainer_code": ["t0", "t1", "t2", "t3", "t4"],
        }
    )
    # theta_psi: [both_early_duel=-1.2, lone_speed_x_stalker=+0.4, 0, 0, 0, 0]
    theta_psi = np.array([-1.2, 0.4, 0.0, 0.0, 0.0, 0.0], dtype=float)
    runner_p, pair_p = dso.dual_stage_race_probabilities(
        race_df, u1=u1, u2=u2, u3=u3, theta_psi=theta_psi
    )

    assert float(runner_p["p_1"].sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(runner_p["p_top2"].sum()) == pytest.approx(2.0, abs=1e-12)
    assert float(runner_p["p_top3"].sum()) == pytest.approx(3.0, abs=1e-12)
    assert float(pair_p["p_top2"].sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(pair_p["p_top3"].sum()) == pytest.approx(3.0, abs=1e-12)

    p_pair_map = {
        (str(row["horse_id_i"]), str(row["horse_id_j"])): float(row["p_top2"])
        for _, row in pair_p.iterrows()
    }
    assert p_pair_map[("h0", "h2")] > p_pair_map[("h0", "h1")]

    # Marginal consistency: runner i's p_top2 equals sum of pair p_top2 over all pairs containing i
    for hid, p2_i in zip(runner_p["horse_id"], runner_p["p_top2"], strict=True):
        s_pairs = sum(
            val for (hi, hj), val in p_pair_map.items() if hi == str(hid) or hj == str(hid)
        )
        assert float(p2_i) == pytest.approx(s_pairs, abs=1e-12)


def test_end_to_end_score_and_run_study_synthetic_with_empty_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end synthetic `score_study` & `run_study` must run with `HORSETRACK_DATA_DIR=""`,
    enforce `SpecNotFrozen`, refuse in-repo output directories, export `#1307`-compatible
    `-top3.parquet` / `-pairs.parquet` / `-stages.json` schemas, and verify the registry."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    ext_data = tmp_path / "external_data"
    reg = Registry(
        ext_data / "registry" / "japan.jsonl",
        holdout_log=ext_data / "holdout.jsonl",
    )

    frames = _make_synth_study_frames(
        quarters=("2021Q1", "2021Q2", "2021Q3"), races_per_quarter=12, n_runners=6
    )
    feature_cols = [
        "jrdb_kyi_idm",
        "jrdb_joa_ls_index",
        "form_finish_pct_decayed",
        "style_early_pct",
        "draw_rel",
        "is_debut",
        "career_starts",
        "sire_debut_ae",
        "win_velocity_5m",
    ]
    spec = dso.build_spec(
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        decisions=("BET", "T-3"),
        features_by_decision={"BET": feature_cols, "T-3": feature_cols},
        late_features=("win_velocity_5m",),
        rounds_grid=(0, 10, 20),
        ridge_grid=(10.0, 100.0),
        bootstrap={"n_boot": 80, "level": 0.95, "seed": 1368},
    )

    # Unfrozen registry must raise SpecNotFrozen
    with pytest.raises(dso.SpecNotFrozen):
        dso.score_study(
            frames,
            spec=spec,
            registry=reg,
            git_sha="deadbeef",
            export_root=ext_data / "models" / "dual_stage_order",
            workers=1,
        )

    # Refuses writing licensed reports inside the repository tree
    in_repo_dir = env.repo_root() / "tmp_illegal_1368_out"
    with pytest.raises(LicensedOutputInRepo):
        dsor.run_study(
            out_dir=in_repo_dir,
            registry=reg,
            spec_override=spec,
            load=lambda _s, _c=None: frames,
            export_root=ext_data / "models" / "dual_stage_order",
            workers=1,
        )

    out_dir = ext_data / "reports" / "dual-stage-order"
    export_root = ext_data / "models" / "dual_stage_order"
    outcome = dsor.run_study(
        out_dir=out_dir,
        registry=reg,
        spec_override=spec,
        load=lambda _s, _c=None: frames,
        export_root=export_root,
        workers=1,
    )
    assert outcome.report_path.is_file()
    assert len(outcome.spec_hash) == 64
    reg.verify()

    # Check `#1307`-compatible + enriched exports on scored quarters (2021Q2, 2021Q3)
    for dec in ("BET", "T-3"):
        fam_dir = export_root / dec / f"{dso.FAMILY_ID}-{outcome.spec_hash[:16]}"
        assert fam_dir.is_dir()
        for q in ("2021Q2", "2021Q3"):
            q_dir = fam_dir / q
            top3_p = q_dir / "order_dual_stage_synergy-top3.parquet"
            pairs_p = q_dir / "order_dual_stage_synergy-pairs.parquet"
            stages_p = q_dir / "order_dual_stage_synergy-stages.json"
            assert top3_p.is_file()
            assert pairs_p.is_file()
            assert stages_p.is_file()
            t_df = pd.read_parquet(top3_p)
            p_df = pd.read_parquet(pairs_p)
            assert {
                "race_id",
                "horse_id",
                "u",
                "u_1",
                "u_2",
                "p_1",
                "p_top2",
                "p_top3",
                "agree_score",
            }.issubset(t_df.columns)
            assert {"race_id", "horse_id_i", "horse_id_j", "p_top2", "p_top3", "psi_pair"}.issubset(
                p_df.columns
            )
            # Zero outcome leakage in exported model files
            for forbidden in ("won", "finish", "win_dividend", "hit", "dividend"):
                assert forbidden not in t_df.columns
                assert forbidden not in p_df.columns

    chosen = dsor.resolve_chosen_dual_stage_ordering(
        registry=reg,
        reports_root=ext_data / "reports",
    )
    assert chosen in dso.ORDERINGS


def test_regime_g2_ordering_pair_missing_sentinels_and_decision_lag_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for Round-1 review findings:
    1. `build_regime_context_features` orders `G3 < G2 < G1` and flags `G2` in `is_graded_g1_g3`.
    2. `_pair_feature_tensor` masks missing bracket (`<= 0`) and trainer (`""`/`"nan"`/`"None"`)
       sentinels instead of equating unrelated missing runners.
    3. `compute_intraday_track_bias` strictly subtracts `DECISION_LAG_MINUTES[decision]`
       (`post=632.0` after `r1=600.0`: `632 - 3.0 = 629 < 630` at `T-3` -> 0 prior races, whereas
       `632 - 1.1 = 630.9 >= 630` at `BET` -> 1 prior race).
    4. `score_study` scores `order_blend_3fam_discounted` and records `status="failed"` for
       `order_dual_stage_*` when `gbm_cofinish_depth4` fails.
    """
    classes = ["DEBUT", "MAIDEN", "C1", "C2", "C3", "OP", "L", "G3", "G2", "G1"]
    reg_df = pd.DataFrame(
        {
            "race_id": [f"r_{c}" for c in classes],
            "race_class": classes,
            "weight_type": ["set"] * 10,
            "sex": ["M"] * 10,
            "race_no": [11] * 10,
            "field_size": [14] * 10,
        }
    )
    ctx = dso.build_regime_context_features(reg_df)
    by_cls = ctx.assign(rc=reg_df["race_class"]).set_index("rc")
    assert float(by_cls.loc["OP", "fine_class_code"]) < float(by_cls.loc["G3", "fine_class_code"])
    assert float(by_cls.loc["G3", "fine_class_code"]) < float(by_cls.loc["G2", "fine_class_code"])
    assert float(by_cls.loc["G2", "fine_class_code"]) < float(by_cls.loc["G1", "fine_class_code"])
    for g_cls in ("G1", "G2", "G3"):
        assert float(by_cls.loc[g_cls, "is_graded_g1_g3"]) == 1.0
    for ng_cls in ("DEBUT", "MAIDEN", "C1", "OP", "L"):
        assert float(by_cls.loc[ng_cls, "is_graded_g1_g3"]) == 0.0

    # Missing sentinels on bracket (-1, 0) and trainer ("", "nan", "None") must never match
    z_miss = dso._pair_feature_tensor(
        early=np.array([0.5, 0.5, 0.5, 0.5]),
        draw_rel=np.array([0.2, 0.4, 0.6, 0.8]),
        draw_bias=np.zeros(4),
        bracket=np.array([-1, -1, 0, 0], dtype=int),
        trainer=np.array(["", "", "nan", "nan"], dtype=object),
    )
    assert float(z_miss[0, 1, 4]) == 0.0
    assert float(z_miss[2, 3, 4]) == 0.0
    assert float(z_miss[0, 1, 5]) == 0.0
    assert float(z_miss[2, 3, 5]) == 0.0

    z_valid = dso._pair_feature_tensor(
        early=np.array([0.5, 0.5]),
        draw_rel=np.array([0.2, 0.4]),
        draw_bias=np.zeros(2),
        bracket=np.array([3, 3], dtype=int),
        trainer=np.array(["TR01", "TR01"], dtype=object),
    )
    assert float(z_valid[0, 1, 4]) == 1.0
    assert float(z_valid[0, 1, 5]) == 1.0

    # Exact decision-lag boundary at post_minutes = 632.0 after r1 at 600.0
    card = _make_intraday_card()
    r_lag = card[card["race_id"] == "r2_tok_turf"].copy()
    r_lag["race_id"] = "r_lag_632"
    r_lag["horse_id"] = [f"r_lag_632_h{i}" for i in range(len(r_lag))]
    r_lag["post_minutes"] = 632.0
    card_edge = pd.concat([card, r_lag], ignore_index=True)
    b_t3 = (
        dso.compute_intraday_track_bias(card_edge, decision="T-3")
        .assign(race_id=card_edge["race_id"])
        .groupby("race_id", sort=False)
        .first()
    )
    b_bet = (
        dso.compute_intraday_track_bias(card_edge, decision="BET")
        .assign(race_id=card_edge["race_id"])
        .groupby("race_id", sort=False)
        .first()
    )
    assert float(b_t3.loc["r_lag_632", "intraday_prior_races"]) == 0.0
    assert float(b_bet.loc["r_lag_632", "intraday_prior_races"]) == 1.0

    # Partial failure of `gbm_cofinish_depth4` still scores `order_blend_3fam_discounted` and
    # emits `status="failed"` records for `order_dual_stage_plain` and `order_dual_stage_synergy`
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    ext = tmp_path / "ext_fail"
    reg = Registry(ext / "registry" / "japan.jsonl", holdout_log=ext / "holdout.jsonl")
    frames = _make_synth_study_frames(
        quarters=("2021Q1", "2021Q2", "2021Q3"), races_per_quarter=8, n_runners=5
    )
    fcols = ["jrdb_kyi_idm", "jrdb_joa_ls_index", "style_early_pct", "draw_rel", "is_debut"]
    spec = dso.build_spec(
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        decisions=("BET",),
        features_by_decision={"BET": fcols},
        rounds_grid=(0, 10),
        ridge_grid=(50.0,),
        bootstrap={"n_boot": 40, "level": 0.95, "seed": 1368},
    )
    reg.freeze_family(dso.FAMILY_ID, spec)
    orig_fit = dso.fit_job

    def _fail_cofinish(job_k: str, *args: object, **kwargs: object) -> dict:
        if job_k == dso.GBM_COFINISH_DEPTH4:
            raise RuntimeError("simulated cofinish failure")
        return orig_fit(job_k, *args, **kwargs)

    monkeypatch.setattr(dso, "fit_job", _fail_cofinish)
    dso.score_study(
        {"BET": frames["BET"]},
        spec=spec,
        registry=reg,
        git_sha="deadbeef",
        export_root=ext / "models",
        workers=1,
    )
    recs = {r.variant: r.status for r in reg.records(family_id=dso.FAMILY_ID)}
    assert recs[f"{dso.ORDER_BLEND_DISCOUNTED}:BET"] == "scored"
    assert recs[f"{dso.ORDER_DUAL_PLAIN}:BET"] == "failed"
    assert recs[f"{dso.ORDER_DUAL_SYNERGY}:BET"] == "failed"
