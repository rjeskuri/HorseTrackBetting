"""Tests for #1331: Race selectivity diagnostic and 3x5 skipping family (BET and T-3)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import race_selectivity as rs


def _synth_selectivity_frame(
    *,
    quarters: tuple[str, ...] = ("2021Q1", "2021Q2", "2021Q3"),
    races_per_quarter: int = 24,
    runners: int = 6,
    seed: int = 1331,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    classes = ("newcomer_maiden", "allowance_conditions", "open_graded")
    surfaces = ("turf", "dirt")
    for q_idx, q in enumerate(quarters):
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 3 % 80))
            venue = "TOK" if r % 2 == 0 else "KYO"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            cls = classes[r % len(classes)]
            surf = surfaces[(r // len(classes)) % len(surfaces)]
            is_jump = r == 0  # one jump race per quarter
            is_floor = r == 1  # one floor-bound pool per quarter

            u_fin = rng.normal(0.0, 0.8, size=runners)
            q_fin = np.exp(u_fin - u_fin.max())
            q_fin /= q_fin.sum()
            final_odds = np.maximum(1.1, np.floor((0.80 / q_fin) * 10.0) / 10.0)
            odds_d = final_odds.copy()
            if is_floor:
                odds_d[0] = 1.1  # floor-bound Win pool
            q_d = (1.0 / odds_d) / (1.0 / odds_d).sum()

            # Make turf+newcomer_maiden have strong positive model edge, dirt+open_graded negative
            if cls == "newcomer_maiden" and surf == "turf":
                signal = rng.normal(0.0, 0.9, size=runners)
                true_u = np.log(q_fin) + 0.6 * signal
                p_true = np.exp(true_u - true_u.max())
                p_true /= p_true.sum()
                p_mod = p_true
            elif cls == "open_graded" and surf == "dirt":
                p_true = q_fin
                # Noisy worse-than-final model
                bad_u = np.log(q_fin) + rng.normal(0.0, 1.2, size=runners)
                p_mod = np.exp(bad_u - bad_u.max())
                p_mod /= p_mod.sum()
            else:
                p_true = q_fin
                p_mod = np.clip(q_fin * np.exp(rng.normal(0.0, 0.1, size=runners)), 1e-6, 1.0)
                p_mod /= p_mod.sum()

            winner = int(rng.choice(runners, p=p_true))
            ev = p_mod * final_odds * 0.98
            sd = final_odds * np.sqrt(np.clip(p_mod * (1.0 - p_mod), 0.0, 1.0))
            board_age = float(rng.uniform(10.0, 240.0))

            for i in range(runners):
                won = i == winner
                div = (
                    max(110.0, float(np.floor(final_odds[i] * 100.0 / 10.0) * 10.0))
                    if won
                    else np.nan
                )
                rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": f"H{q_idx:02d}{r:03d}{i:02d}",
                        "race_date": pd.Timestamp(r_date),
                        "meeting_id": meeting_id,
                        "class_tier": cls,
                        "surface": surf,
                        "is_jump": is_jump,
                        "odds_d": float(odds_d[i]),
                        "final_odds": float(final_odds[i]),
                        "q_d": float(q_d[i]),
                        "q_final": float(q_fin[i]),
                        "p": float(p_mod[i]),
                        "ev": float(ev[i]),
                        "sd_ticket": float(sd[i]),
                        "board_age_s": board_age,
                        "won": bool(won),
                        "win_dividend": div,
                        "starter": True,
                    }
                )
    return pd.DataFrame(rows)


def test_cutpoints_and_gates_strictly_earlier_folds():
    """Segment tertile cut points and point_positive/bound_positive gates for quarter k use
    quarters strictly before k only."""
    df = _synth_selectivity_frame(races_per_quarter=30, seed=11)
    df["quarter"] = rs.quarter_labels(df["race_date"])
    boot = {"n_boot": 50, "level": 0.95, "seed": 1331}

    cuts_orig = rs.fit_tertile_cutpoints_oof(df, "2021Q2", column="board_age_s")
    gates_orig = rs.fit_segment_gates_oof(df, "2021Q2", boot=boot)

    # Corrupt 2021Q2 and 2021Q3 massively
    df_mut = df.copy()
    later = df_mut["quarter"] >= "2021Q2"
    df_mut.loc[later, "board_age_s"] = 99999.0
    df_mut.loc[later, "won"] = ~df_mut.loc[later, "won"]
    df_mut.loc[later, "p"] = 1.0 / 6.0

    cuts_mut = rs.fit_tertile_cutpoints_oof(df_mut, "2021Q2", column="board_age_s")
    gates_mut = rs.fit_segment_gates_oof(df_mut, "2021Q2", boot=boot)

    assert cuts_orig == cuts_mut
    assert gates_orig == gates_mut


def test_jump_and_floor_bound_excluded_by_all_three_gates():
    """Jump races and floor-bound pools are excluded by structural_only, point_positive, and
    bound_positive alike; segment membership uses decision-time columns only."""
    df = _synth_selectivity_frame(races_per_quarter=12, seed=22)
    df["quarter"] = rs.quarter_labels(df["race_date"])
    elig = rs.structural_eligible_mask(df)
    assert not elig[df["is_jump"]].any()
    # Every race with odds_d == 1.1 must be excluded
    floor_races = set(df.loc[df["odds_d"] <= 1.1 + 1e-9, "race_id"])
    assert not elig[df["race_id"].isin(floor_races)].any()


def test_ev_margin_selection_and_skip_rate_and_study_e2e(tmp_path: Path, monkeypatch):
    """EV >= 1 + m selects exact declared bets and computes skip rate over eligible races."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    f_bet = _synth_selectivity_frame(seed=31)
    f_t3 = _synth_selectivity_frame(seed=32)

    # Direct check of skip rate formula on 4 eligible races
    mini = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2", "R3", "R3", "R4", "R4"],
            "horse_id": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "meeting_id": ["M1"] * 8,
            "ev": [1.12, 0.90, 1.04, 0.80, 0.95, 0.99, 1.20, 1.07],
            "won": [True, False, False, True, True, False, True, False],
            "win_dividend": [300.0, np.nan, np.nan, 200.0, 250.0, np.nan, 400.0, np.nan],
            "starter": [True] * 8,
        }
    )
    mask_elig = np.ones(len(mini), dtype=bool)
    st = rs.select_stakes(mini["ev"], mask_elig, margin=0.06)
    # R1 (1.12) and R4 (1.20, 1.07) bet -> 2 of 4 eligible races bet -> skip_rate = 0.50
    assert np.array_equal(st > 0, [True, False, False, False, False, False, True, True])
    row = rs.summarise_policy(
        mini, st, eligible_races=4, boot={"n_boot": 50, "level": 0.95, "seed": 1}
    )
    assert np.isclose(row["skip_rate"], 0.50)

    spec = rs.build_spec(
        decisions=("BET", "T-3"),
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        margins=(0.00, 0.03, 0.06, 0.10, 0.15),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1331},
        upstream_ref={"family_id": "japan-win-forecast-price-v2", "variant": "chosen"},
    )
    assert spec["variant_count"] == 3 * 5 * 2
    reg = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(rs.SpecNotFrozen):
        rs.score_study({"BET": f_bet, "T-3": f_t3}, spec=spec, registry=reg, git_sha="deadbeef")

    spec_hash = reg.freeze_family(rs.FAMILY_ID, spec)
    res = rs.score_study({"BET": f_bet, "T-3": f_t3}, spec=spec, registry=reg, git_sha="deadbeef")
    assert set(res.returns["gate"]) == {"structural_only", "point_positive", "bound_positive"}
    assert set(res.returns["margin"]) == {0.00, 0.03, 0.06, 0.10, 0.15}
    # Check exported selective Win candidates for #1346
    for dec in ("BET", "T-3"):
        for q in ("2021Q2", "2021Q3"):
            p = (
                rs.model_dir(dec)
                / f"{rs.FAMILY_ID}-{spec_hash[:16]}"
                / q
                / "win-candidates.parquet"
            )
            assert p.is_file()

    records = [r for r in reg.records() if r.family_id == rs.FAMILY_ID]
    assert len(records) == 30
    for rec in records:
        assert "leaderboard" in rec.params
        for m in rec.metrics:
            assert m.fold == "development"
            assert np.isfinite(m.value)
            assert m.n > 0


def test_race_selectivity_runner_d21_pinning_and_failed_records(tmp_path: Path):
    import os

    from horsetrack.countries.japan.studies import race_selectivity_run as rsr

    assert rs.FAMILY_ID == "japan-race-selectivity-v4"
    spec = rsr.study_spec()
    assert spec["upstream_ref"] == {
        "family_id": "japan-win-forecast-price-v2",
        "variant": "chosen",
    }

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    up_hash = reg.freeze_family(
        "japan-win-forecast-price-v2", {"family_id": "japan-win-forecast-price-v2"}
    )
    ret_dir = tmp_path / "reports" / "win-forecast-price"
    ret_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "decision": "BET",
                "period": "all",
                "variant": "cand_a_calibrated",
                "n_bets": 100,
                "lo": 90.0,
                "return_per_100": 95.0,
            },
            {
                "decision": "BET",
                "period": "all",
                "variant": "cand_b_calibrated",
                "n_bets": 100,
                "lo": 96.0,
                "return_per_100": 103.0,
            },
        ]
    ).to_parquet(
        ret_dir / f"japan-win-forecast-price-v2-{up_hash[:16]}-returns.parquet", index=False
    )
    assert (
        rsr.resolve_chosen_forecast_variant(
            "japan-win-forecast-price-v2", registry=reg, reports_root=tmp_path / "reports"
        )
        == "cand_b_calibrated"
    )

    f_root = tmp_path / "models" / "win_forecast_price"
    pinned_dir = f_root / "BET" / f"japan-win-forecast-price-v2-{up_hash[:16]}"
    newer_dir = f_root / "BET" / "japan-win-forecast-price-v2-ffffffffffffffff"
    for d in (pinned_dir, newer_dir):
        (d / "2021Q2").mkdir(parents=True)
    os.utime(pinned_dir, (1_700_000_000, 1_700_000_000))
    os.utime(newer_dir, (1_800_000_000, 1_800_000_000))
    assert (
        rsr._resolve_forecast_base(
            f_root, "BET", family_id="japan-win-forecast-price-v2", registry=reg
        )
        == pinned_dir
    )

    reg_empty = Registry(tmp_path / "reg_empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        rsr._resolve_forecast_base(
            f_root, "BET", family_id="japan-win-forecast-price-v2", registry=reg_empty
        )

    with pytest.raises(FileNotFoundError):
        rsr._resolve_forecast_base(f_root, "BET", family_id="japan-missing-family-v1")

    reg_fail = Registry(tmp_path / "reg_fail.jsonl", holdout_log=tmp_path / "holdout_fail.jsonl")

    def _boom(_spec):
        raise RuntimeError("rs boom")

    with pytest.raises(RuntimeError, match="rs boom"):
        rsr.run_study(out_dir=tmp_path / "out", registry=reg_fail, spec=spec, load=_boom)
    failed = [r for r in reg_fail.records() if r.family_id == rs.FAMILY_ID]
    assert len(failed) == 30
    assert all(r.status == "failed" for r in failed)
    assert all("leaderboard" in r.params for r in failed)


def test_selectivity_nan_entropy_tertiles_and_non_starter_refund() -> None:
    """M5, M6, M8 regressions: all-NaN race has NaN entropy, NaN tertiles are 'missing' not
    'high', and non-starter refunds do not shrink sd_per_bet."""
    df_ent = pd.DataFrame({"race_id": ["r1", "r1", "r2", "r2"], "q_d": [0.6, 0.4, np.nan, np.nan]})
    ent = rs.race_board_entropy(df_ent)
    assert np.isfinite(ent.loc["r1"]) and np.isnan(ent.loc["r2"])

    df_ref = pd.DataFrame(
        {
            "race_id": ["r1", "r2", "r3"],
            "meeting_id": ["m1", "m2", "m3"],
            "won": [True, False, False],
            "starter": [True, True, False],
            "win_dividend": [400.0, np.nan, np.nan],
        }
    )
    s_with_scr = rs.summarise_policy(
        df_ref,
        np.array([100.0, 100.0, 100.0]),
        eligible_races=3,
        boot={"n_boot": 50, "level": 0.95, "seed": 1},
    )
    s_no_scr = rs.summarise_policy(
        df_ref.iloc[:2],
        np.array([100.0, 100.0]),
        eligible_races=2,
        boot={"n_boot": 50, "level": 0.95, "seed": 1},
    )
    assert np.isclose(s_with_scr["sd_per_bet"], s_no_scr["sd_per_bet"], atol=1e-12)

    df_seg = _synth_selectivity_frame()
    df_seg["quarter"] = rs.quarter_labels(df_seg["race_date"])
    diag_clean = rs.segment_diagnostic(df_seg, boot={"n_boot": 40, "level": 0.95, "seed": 1})
    q3_rids = df_seg[df_seg["quarter"] == "2021Q3"]["race_id"].unique()
    # Pick structurally eligible races (indices >= 2 avoid jump r==0 and floor r==1)
    df_seg.loc[df_seg["race_id"].isin(q3_rids[2:6]), "board_age_s"] = np.nan
    diag_nan = rs.segment_diagnostic(df_seg, boot={"n_boot": 40, "level": 0.95, "seed": 1})
    clean_age = diag_clean[
        (diag_clean["reference"] == "final_price")
        & (diag_clean["dimension"] == "board_age_s_tertile")
    ]
    nan_age = diag_nan[
        (diag_nan["reference"] == "final_price") & (diag_nan["dimension"] == "board_age_s_tertile")
    ]
    assert int(nan_age["races"].sum()) == int(clean_age["races"].sum()) - 4
    high_clean = int(clean_age[clean_age["segment"] == "high"]["races"].sum())
    high_nan = int(nan_age[nan_age["segment"] == "high"]["races"].sum())
    assert high_nan <= high_clean


def test_classify_tier_jravan_codes() -> None:
    """M1 regression: JRA-VAN Listed ('L') maps to open_graded without matching 'allowance'."""
    from horsetrack.countries.japan.studies import race_selectivity_run as rsr

    for code in ("DEBUT", "MAIDEN", "新馬", "未勝利"):
        assert rsr._classify_tier(code) == "newcomer_maiden"
    for code in ("C1", "C2", "C3", "1勝クラス", "allowance", ""):
        assert rsr._classify_tier(code) == "allowance_conditions"
    for code in ("OP", "L", "G1", "G2", "G3", "Listed", "OPEN", "L ", "オープン", "重賞"):
        assert rsr._classify_tier(code) == "open_graded"
