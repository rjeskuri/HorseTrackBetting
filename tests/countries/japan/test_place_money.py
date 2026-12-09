"""Tests for #1343: Place money test priced by JRA's co-placer dividend rule (BET and T-3)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import Registry
from horsetrack.core.pricing import stake_back_share_dividend
from horsetrack.countries.japan.models import nowcast as nc
from horsetrack.countries.japan.studies import place_money as plm


def _synth_place_money_frame(
    *,
    quarters: tuple[str, ...] = ("2021Q1", "2021Q2", "2021Q3"),
    races_per_quarter: int = 18,
    n_runners: int = 8,
    seed: int = 1343,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    rate = 0.80
    for q_idx, q in enumerate(quarters):
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 4 % 80))
            venue = "TOK" if r % 2 == 0 else "KYO"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            is_jump = r == 0
            # Make every 3rd race a heavy-favourite race
            if r % 3 == 1:
                u_mkt = np.array([1.9, 0.2, 0.0, -0.2, -0.5, -0.8, -1.1, -1.4])
            else:
                u_mkt = rng.normal(0.0, 0.7, size=n_runners)
            win_share = np.exp(u_mkt - u_mkt.max())
            win_share /= win_share.sum()
            place_share = np.exp(0.85 * u_mkt)
            place_share /= place_share.sum()

            lo_raw, hi_raw = nc.stake_back_odds(place_share, places=3, rate=rate)
            lo = np.maximum(1.1, np.floor(lo_raw[0] * 10.0) / 10.0)
            hi = np.maximum(lo, np.floor(hi_raw[0] * 10.0) / 10.0)
            if r == 1:
                lo[0] = 1.1  # floor-bound pool

            # Model u slightly diverges from market (creates vulnerable-fav overlay)
            u_mod = u_mkt + rng.normal(0.0, 0.35, size=n_runners)
            p_win_mod = np.exp(u_mod - u_mod.max())
            p_win_mod /= p_win_mod.sum()
            perm = rng.choice(n_runners, size=n_runners, replace=False, p=p_win_mod)
            top3 = set(int(x) for x in perm[:3])
            placers = sorted(top3)
            divs = np.full(n_runners, np.nan)
            for idx in placers:
                co = [float(place_share[j]) for j in placers if j != idx]
                divs[idx] = stake_back_share_dividend(
                    float(place_share[idx]),
                    co,
                    rate=rate,
                    unit=100.0,
                    dividend_step=10.0,
                    min_dividend=110.0,
                )

            p_place = plm.top_k_from_u(u_mod, k=3)
            for i in range(n_runners):
                rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": f"H{q_idx:02d}{r:03d}{i:02d}",
                        "race_date": pd.Timestamp(r_date),
                        "meeting_id": meeting_id,
                        "k_places": 3,
                        "place_lo_d": float(lo[i]),
                        "place_hi_d": float(hi[i]),
                        "win_share_d": float(win_share[i]),
                        "u": float(u_mod[i]),
                        "p_place": float(p_place[i]),
                        "placed": i in top3,
                        "place_dividend": float(divs[i]),
                        "starter": True,
                        "is_jump": is_jump,
                    }
                )
    return pd.DataFrame(rows)


def test_implied_share_recovery_and_coplacer_dividend_rises_when_fav_drops():
    """Implied-share recovery from exact [lo, hi] Place bounds recovers generating shares,
    sum_S P(S | h places) * div_board(h, S) matches a hand-computed 3-placer case, and rises
    when a heavy favourite's model probability drops."""
    # 5 runners, K=3, well above the 1.1 floor
    true_shares = np.array([0.36, 0.24, 0.18, 0.13, 0.09], dtype=float)
    assert np.isclose(true_shares.sum(), 1.0)
    rate = 0.80

    lo_raw, hi_raw = nc.stake_back_odds(true_shares, places=3, rate=rate)
    recovered = plm.recover_place_shares(lo_raw[0], hi_raw[0], places=3, rate=rate)
    assert np.allclose(recovered, true_shares, atol=1e-5)

    # Hand-computed expected dividend for runner h=2 (share=0.18) across all 6 co-placer pairs S
    # among {0, 1, 3, 4} under model u_strong_fav vs u_weak_fav
    u_strong_fav = np.array([2.4, 0.6, 0.2, -0.4, -0.8])  # horse 0 very likely to place
    u_weak_fav = np.array([-1.5, 0.6, 0.2, -0.4, -0.8])  # horse 0 vulnerable -> longshots place

    exp_strong, _sd_s = plm.expected_place_dividend_race(
        recovered, u=u_strong_fav, k_places=3, gammas=(1.0, 1.0), rate=rate
    )
    exp_weak, _sd_w = plm.expected_place_dividend_race(
        recovered, u=u_weak_fav, k_places=3, gammas=(1.0, 1.0), rate=rate
    )
    # Runner 2's expected Place dividend MUST rise when heavy favourite 0 is vulnerable
    assert exp_weak[2] > exp_strong[2]

    # Exact manual check for runner 2 under u_strong_fav
    cond_pairs = plm.coplacer_probs_given_runner(u_strong_fav, h=2, k_places=3, gammas=(1.0, 1.0))
    manual = 0.0
    for (a, b), prob in cond_pairs.items():
        div = (
            stake_back_share_dividend(
                float(recovered[2]),
                [float(recovered[a]), float(recovered[b])],
                rate=rate,
                unit=100.0,
                dividend_step=10.0,
                min_dividend=110.0,
            )
            / 100.0
        )
        manual += prob * div
    assert np.isclose(exp_strong[2], manual, atol=1e-6)


def test_floor_bound_jump_exclusion_and_refund_deadheat_settlement():
    """Floor-bound pools and jump races are excluded; refunds and dead heats settle per JRA."""
    df = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2", "R3", "R3"],
            "horse_id": ["A", "B", "C", "D", "E", "F"],
            "meeting_id": ["M1"] * 6,
            "is_jump": [True, True, False, False, False, False],
            "place_lo_d": [1.5, 2.0, 1.1, 3.0, 1.6, 2.4],
            "starter": [True, True, True, True, True, False],
            "placed": [True, False, True, False, True, False],
            "place_dividend": [180.0, np.nan, 110.0, np.nan, 210.0, np.nan],
        }
    )
    elig = plm.eligible_place_mask(df)
    # R1 jump excluded, R2 floor-bound (1.1) excluded, R3 kept
    assert np.array_equal(elig, [False, False, False, False, True, True])

    # Settlement on R3: E placed -> 210, F scratched -> 100 refund; dead-heat 3rd place pays both
    got = plm.place_receipts(df.iloc[4:], np.array([100.0, 100.0]))
    assert np.array_equal(got, [210.0, 100.0])

    dh_df = pd.DataFrame(
        {
            "starter": [True, True, True, True, True],
            "placed": [True, True, True, True, False],  # 4 paid placers via 3rd-place dead heat
            "place_dividend": [130.0, 210.0, 180.0, 290.0, np.nan],
        }
    )
    got_dh = plm.place_receipts(dh_df, np.full(5, 100.0))
    assert np.array_equal(got_dh, [130.0, 210.0, 180.0, 290.0, 0.0])


def test_calibration_strictly_earlier_folds_and_study_e2e(tmp_path: Path, monkeypatch):
    """Calibration parameters at quarter k use folds strictly before k only."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    f_bet = _synth_place_money_frame(seed=41)
    f_t3 = _synth_place_money_frame(seed=42)

    df = f_bet.copy()
    df["quarter"] = plm.quarter_labels(df["race_date"])
    df["expected_div_struct"] = df["place_lo_d"] * 1.15
    k_orig = plm.calibrate_place_kappa_oof(df, edges=(1.5, 3.0), prior_weight=5.0)

    df_mut = df.copy()
    later = df_mut["quarter"] >= "2021Q2"
    df_mut.loc[later, "place_dividend"] = 9990.0
    df_mut.loc[later, "placed"] = ~df_mut.loc[later, "placed"]
    k_mut = plm.calibrate_place_kappa_oof(df_mut, edges=(1.5, 3.0), prior_weight=5.0)
    assert np.all(np.isnan(k_orig[df["quarter"] == "2021Q1"]))
    assert np.array_equal(k_orig[df["quarter"] == "2021Q2"], k_mut[df["quarter"] == "2021Q2"])

    spec = plm.build_spec(
        decisions=("BET", "T-3"),
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        margins=(0.00, 0.02, 0.05, 0.08, 0.12),
        odds_edges=(1.5, 2.5, 4.5),
        heavy_fav_share=0.35,
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1343},
        upstream_ref={
            "place_family": "japan-place-model-v1",
            "ordering_family": "japan-gbm-blend-pl-v1",
        },
    )
    reg = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(plm.SpecNotFrozen):
        plm.score_study({"BET": f_bet, "T-3": f_t3}, spec=spec, registry=reg, git_sha="deadbeef")

    spec_hash = reg.freeze_family(plm.FAMILY_ID, spec)
    res = plm.score_study({"BET": f_bet, "T-3": f_t3}, spec=spec, registry=reg, git_sha="deadbeef")
    assert set(res.returns["variant"]) == {"all_races", "heavy_fav_overlay"}
    assert set(res.returns["margin"]) == {0.00, 0.02, 0.05, 0.08, 0.12}
    for dec in ("BET", "T-3"):
        for q in ("2021Q2", "2021Q3"):
            p = plm.model_dir(dec) / f"{plm.FAMILY_ID}-{spec_hash[:16]}" / q / "place-ev.parquet"
            assert p.is_file()
            exp_df = pd.read_parquet(p)
            for col in ("race_id", "horse_id", "ev", "sd_ticket"):
                assert col in exp_df.columns

    records = [r for r in reg.records() if r.family_id == plm.FAMILY_ID]
    assert len(records) == 20
    for rec in records:
        assert "leaderboard" in rec.params
        for m in rec.metrics:
            assert m.fold == "development"
            assert np.isfinite(m.value)
            assert m.n > 0


def test_place_money_runner_d21_pinning_and_failed_records(tmp_path: Path):
    import os

    from horsetrack.countries.japan.studies import place_money_run as pmr

    assert plm.FAMILY_ID == "japan-place-money-v2"
    spec = pmr.study_spec()
    assert spec["upstream_ref"] == {
        "place_family": "japan-place-model-v3",
        "place_member": "chosen",
        "ordering_family": "japan-gbm-blend-pl-v1",
        "ordering": "chosen",
    }

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    p_hash = reg.freeze_family("japan-place-model-v3", {"family_id": "japan-place-model-v3"})
    o_hash = reg.freeze_family("japan-gbm-blend-pl-v1", {"family_id": "japan-gbm-blend-pl-v1"})

    p_comp = tmp_path / "reports" / "place-model"
    p_comp.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "decision": "BET",
                "period": "all",
                "reference": "q_place",
                "member": "member_a",
                "gain": 0.005,
                "lo": 0.002,
            },
            {
                "decision": "BET",
                "period": "all",
                "reference": "q_place",
                "member": "member_b",
                "gain": 0.015,
                "lo": 0.010,
            },
        ]
    ).to_parquet(p_comp / f"japan-place-model-v3-{p_hash[:16]}-comparison.parquet", index=False)
    assert (
        pmr.resolve_chosen_place_member(
            "japan-place-model-v3", registry=reg, reports_root=tmp_path / "reports"
        )
        == "member_b"
    )

    o_comp = tmp_path / "reports" / "gbm-blend-pl"
    o_comp.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "decision": "BET",
                "period": "all",
                "metric": "top3_ll",
                "reference": "anchor",
                "member": "ord_a",
                "gain": 0.01,
            },
            {
                "decision": "BET",
                "period": "all",
                "metric": "top3_ll",
                "reference": "anchor",
                "member": "ord_b",
                "gain": 0.04,
            },
        ]
    ).to_parquet(o_comp / f"japan-gbm-blend-pl-v1-{o_hash[:16]}-comparison.parquet", index=False)
    assert (
        pmr.resolve_chosen_ordering(
            "japan-gbm-blend-pl-v1", registry=reg, reports_root=tmp_path / "reports"
        )
        == "ord_b"
    )

    p_root = tmp_path / "models" / "place_model"
    pinned = p_root / "BET" / f"japan-place-model-v3-{p_hash[:16]}"
    newer = p_root / "BET" / "japan-place-model-v3-ffffffffffffffff"
    for d in (pinned, newer):
        d.mkdir(parents=True)
    os.utime(pinned, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    assert (
        pmr._resolve_export_dir(p_root, "BET", family_id="japan-place-model-v3", registry=reg)
        == pinned
    )
    reg_empty = Registry(tmp_path / "reg_empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        pmr._resolve_export_dir(p_root, "BET", family_id="japan-place-model-v3", registry=reg_empty)
    with pytest.raises(FileNotFoundError):
        pmr._resolve_export_dir(p_root, "BET", family_id="japan-missing-family-v1")

    reg_fail = Registry(tmp_path / "reg_fail.jsonl", holdout_log=tmp_path / "holdout_fail.jsonl")

    def _boom(_spec):
        raise RuntimeError("pm boom")

    with pytest.raises(RuntimeError, match="pm boom"):
        pmr.run_study(out_dir=tmp_path / "out", registry=reg_fail, spec=spec, load=_boom)
    failed = [r for r in reg_fail.records() if r.family_id == plm.FAMILY_ID]
    assert len(failed) == 20
    assert all(r.status == "failed" for r in failed)
    assert all("leaderboard" in r.params for r in failed)


def test_place_money_scratched_runner_does_not_drop_race(tmp_path: Path, monkeypatch):
    """H1 regression: one scratched/unpriced runner in a race must not wipe out active starters."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    f_bet = _synth_place_money_frame(seed=71)
    # Scratch one runner (NaN place_lo_d) in the first race of 2021Q2
    q2_race = f_bet.loc[pd.to_datetime(f_bet["race_date"]).dt.month == 5, "race_id"].iloc[0]
    first_idx = f_bet.index[f_bet["race_id"] == q2_race][0]
    f_bet.loc[first_idx, "place_lo_d"] = np.nan
    f_bet.loc[first_idx, "starter"] = False
    spec = plm.build_spec(
        decisions=("BET",),
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        margins=(0.00, 0.05),
        odds_edges=(1.5, 3.0),
        heavy_fav_share=0.35,
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1343},
        upstream_ref={
            "place_family": "japan-place-model-v3",
            "ordering_family": "japan-gbm-blend-pl-v1",
        },
    )
    reg = Registry(tmp_path / "reg_scr.jsonl", holdout_log=tmp_path / "h_scr.jsonl")
    reg.freeze_family(plm.FAMILY_ID, spec)
    res = plm.score_study({"BET": f_bet}, spec=spec, registry=reg, git_sha="deadbeef")
    r_rows = res.predictions[res.predictions["race_id"] == q2_race]
    assert len(r_rows) > 0
    assert int(r_rows["expected_div_struct"].notna().sum()) >= 7
