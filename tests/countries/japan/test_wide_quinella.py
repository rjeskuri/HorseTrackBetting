"""Tests for #1344: Wide and Quinella pool-blended pair probabilities and co-placer pricing."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.pricing import stake_back_share_dividend
from horsetrack.countries.japan.models import nowcast as nc
from horsetrack.countries.japan.studies import wide_quinella as wq
from horsetrack.countries.japan.studies import wide_quinella_run as wqr


def _synth_pair_frame(
    *,
    pool: str,
    quarters: tuple[str, ...] = ("2021Q1", "2021Q2", "2021Q3"),
    races_per_quarter: int = 16,
    n_runners: int = 6,
    seed: int = 1344,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic pair frame + runner-order frame (`u`, `gammas`) for Quinella or Wide."""
    rng = np.random.default_rng(seed)
    pair_rows: list[dict] = []
    runner_rows: list[dict] = []
    rate = wq.POOL_RATES[pool]

    for q_idx, q in enumerate(quarters):
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 5 % 80))
            venue = "TOK" if r % 2 == 0 else "KYO"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            u = rng.normal(0.0, 0.8, size=n_runners)
            p1 = np.exp(u - u.max())
            p1 /= p1.sum()
            pace = rng.normal(0.0, 1.0, size=n_runners)

            # Sample finishing order without replacement from u
            perm = rng.choice(n_runners, size=n_runners, replace=False, p=p1)
            top2 = set(int(x) for x in perm[:2])
            top3 = set(int(x) for x in perm[:3])

            horse_ids = [f"H{q_idx:02d}{r:03d}{i:02d}" for i in range(n_runners)]
            for i in range(n_runners):
                runner_rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_ids[i],
                        "horse_no": i + 1,
                        "u": float(u[i]),
                        "pace_style": float(pace[i]),
                    }
                )

            # True PL pair probs from u
            pair_probs = wq.pl_pair_probs_race(u, gammas=(1.0, 1.0))

            # Build true pair money shares and board odds
            combos: list[tuple[int, int]] = []
            combo_strs: list[str] = []
            raw_shares: list[float] = []
            for i in range(n_runners):
                for j in range(i + 1, n_runners):
                    combos.append((i, j))
                    combo_strs.append(f"{i + 1},{j + 1}")
                    base_p = pair_probs[(i, j)][0 if pool == wq.QUINELLA else 1]
                    raw_shares.append(float(base_p * np.exp(rng.normal(0.0, 0.15))))
            shares = np.array(raw_shares, dtype=float)
            shares /= shares.sum()

            if pool == wq.QUINELLA:
                lo_arr = np.maximum(1.1, np.floor((rate / shares) * 10.0) / 10.0)
                hi_arr = lo_arr.copy()
                final_lo = np.maximum(1.1, np.floor((lo_arr * 0.96) * 10.0) / 10.0)
            else:
                lo_raw, hi_raw = nc.wide_odds(shares, combo_strs, rate)
                lo_arr = np.maximum(1.1, np.floor(lo_raw * 10.0) / 10.0)
                hi_arr = np.maximum(lo_arr, np.floor(hi_raw * 10.0) / 10.0)
                final_lo = np.maximum(1.1, np.floor((lo_arr * 0.97) * 10.0) / 10.0)

            # Realized winning pairs & dividends
            t3_list = sorted(top3)
            winning_wide_pairs = [
                (t3_list[0], t3_list[1]),
                (t3_list[0], t3_list[2]),
                (t3_list[1], t3_list[2]),
            ]
            share_map = {combos[k]: float(shares[k]) for k in range(len(combos))}

            for k, (i, j) in enumerate(combos):
                if pool == wq.QUINELLA:
                    hit = (i in top2) and (j in top2)
                    div = (
                        max(110.0, float(np.floor(final_lo[k] * 100.0 / 10.0) * 10.0))
                        if hit
                        else np.nan
                    )
                    p_ord = pair_probs[(i, j)][0]
                else:
                    hit = (i in top3) and (j in top3)
                    if hit:
                        co = [share_map[p] for p in winning_wide_pairs if p != (i, j)]
                        div = stake_back_share_dividend(
                            share_map[(i, j)],
                            co,
                            rate=rate,
                            unit=100.0,
                            dividend_step=10.0,
                            min_dividend=110.0,
                        )
                    else:
                        div = np.nan
                    p_ord = pair_probs[(i, j)][1]

                pair_rows.append(
                    {
                        "race_id": race_id,
                        "race_date": pd.Timestamp(r_date),
                        "meeting_id": meeting_id,
                        "horse_id_i": horse_ids[i],
                        "horse_id_j": horse_ids[j],
                        "horse_no_i": i + 1,
                        "horse_no_j": j + 1,
                        "odds_lo_d": float(lo_arr[k]),
                        "odds_hi_d": float(hi_arr[k]),
                        "final_odds_lo": float(final_lo[k]),
                        "p_order": float(p_ord),
                        "pace_compat": float(-abs(pace[i] - pace[j])),
                        "hit": bool(hit),
                        "dividend": float(div),
                        "starter_pair": True,
                        "is_jump": False,
                        "n_runners": n_runners,
                    }
                )
    return pd.DataFrame(pair_rows), pd.DataFrame(runner_rows)


def test_pair_probabilities_sum_to_1_quinella_and_3_wide():
    """Quinella pair probabilities sum to 1; Wide pair probabilities sum to paid-pair count (3)."""
    race_id = np.array(["R1"] * 10 + ["R2"] * 6)
    rng = np.random.default_rng(1)
    q_pool_qn = rng.uniform(0.02, 0.30, size=16)
    p_ord_qn = rng.uniform(0.02, 0.30, size=16)
    p_qn = wq.blend_pair_probabilities(
        q_pool_qn, p_ord_qn, race_id, alpha=0.6, target_sum=np.ones(16)
    )
    assert np.isclose(p_qn[:10].sum(), 1.0, atol=1e-10)
    assert np.isclose(p_qn[10:].sum(), 1.0, atol=1e-10)
    assert np.all((p_qn > 0.0) & (p_qn < 1.0))

    # Wide with 3 paid pairs in each race (6 runners -> 15 pairs, 5 runners -> 10 pairs)
    race_w = np.array(["W1"] * 15 + ["W2"] * 10)
    lo_w = rng.uniform(2.0, 25.0, size=25)
    q_wide = wq.anchor_q_pool(lo_w, race_w, pool=wq.WIDE, paid_pairs=np.full(25, 3.0))
    assert np.isclose(q_wide[:15].sum(), 3.0, atol=1e-10)
    assert np.isclose(q_wide[15:].sum(), 3.0, atol=1e-10)

    p_ord_w = rng.uniform(0.05, 0.60, size=25)
    p_wide = wq.blend_pair_probabilities(
        q_wide, p_ord_w, race_w, alpha=0.5, target_sum=np.full(25, 3.0)
    )
    assert np.isclose(p_wide[:15].sum(), 3.0, atol=1e-10)
    assert np.isclose(p_wide[15:].sum(), 3.0, atol=1e-10)
    assert np.all((p_wide > 0.0) & (p_wide < 1.0))


def test_alpha_and_dividend_calibration_strictly_earlier_folds():
    """Alpha and dividend calibration factors for quarter k use folds strictly before k only."""
    df, runners = _synth_pair_frame(pool=wq.QUINELLA, races_per_quarter=20, seed=11)
    df["quarter"] = wq.quarter_labels(df["race_date"])
    df["q_pool"] = wq.anchor_q_pool(
        df["odds_lo_d"], df["race_id"], pool=wq.QUINELLA, paid_pairs=np.ones(len(df))
    )

    alpha_orig = wq.fit_pool_blend_alpha(df, "2021Q2", target_sum=np.ones(len(df)))
    assert 0.0 <= alpha_orig <= 1.0

    # Corrupt 2021Q2 and 2021Q3 hits and dividends massively
    df_mut = df.copy()
    later = df_mut["quarter"] >= "2021Q2"
    df_mut.loc[later, "hit"] = ~df_mut.loc[later, "hit"]
    df_mut.loc[later, "dividend"] = 99990.0
    alpha_mut = wq.fit_pool_blend_alpha(df_mut, "2021Q2", target_sum=np.ones(len(df_mut)))
    assert alpha_orig == alpha_mut

    # Check dividend calibration kappa_b strictly earlier folds only
    df["expected_odds_struct"] = df["odds_lo_d"]
    df_mut["expected_odds_struct"] = df_mut["odds_lo_d"]
    k_orig = wq.calibrate_pair_kappa_oof(df, edges=(5.0, 15.0), prior_weight=5.0)
    k_mut = wq.calibrate_pair_kappa_oof(df_mut, edges=(5.0, 15.0), prior_weight=5.0)
    q1 = df["quarter"] == "2021Q1"
    q2 = df["quarter"] == "2021Q2"
    assert np.all(np.isnan(k_orig[q1]))
    assert np.array_equal(k_orig[q2], k_mut[q2])


def test_wide_implied_share_coplacer_dividend_matches_hand_computed_and_responds_to_third():
    """Wide implied-share co-placer dividend matches a hand-computed 3-placer case and responds
    to third-placer probabilities."""
    # 5 runners (1..5) -> 10 pairs with realistic shares well above the 1.1 floor
    combos = ["1,2", "1,3", "1,4", "1,5", "2,3", "2,4", "2,5", "3,4", "3,5", "4,5"]
    true_shares = np.array(
        [0.16, 0.20, 0.03, 0.05, 0.18, 0.02, 0.06, 0.12, 0.10, 0.08], dtype=float
    )
    assert np.isclose(true_shares.sum(), 1.0)
    rate = 0.775

    # Exact untruncated JRA Wide [lo, hi] bounds for these shares
    lo, hi = nc.wide_odds(true_shares, combos, rate)
    recovered = wq.recover_wide_pair_shares(lo, hi, combos, rate=rate)
    assert np.allclose(recovered, true_shares, atol=1e-6)

    # Hand-computed dividend for pair (1, 2) [s=0.16] across the three possible 3rd placers:
    # 3rd=3: co=(0.20, 0.18) -> lost=0.46 -> 0.775*(1+0.46/0.48)=1.518 -> 150 yen (1.5)
    # 3rd=4: co=(0.03, 0.02) -> lost=0.79 -> 0.775*(1+0.79/0.48)=2.050 -> 200 yen (2.0)
    # 3rd=5: co=(0.05, 0.06) -> lost=0.73 -> 0.775*(1+0.73/0.48)=1.954 -> 190 yen (1.9)
    d_with_3 = (
        stake_back_share_dividend(
            0.16, [0.20, 0.18], rate=rate, unit=100.0, dividend_step=10.0, min_dividend=110.0
        )
        / 100.0
    )
    d_with_4 = (
        stake_back_share_dividend(
            0.16, [0.03, 0.02], rate=rate, unit=100.0, dividend_step=10.0, min_dividend=110.0
        )
        / 100.0
    )
    d_with_5 = (
        stake_back_share_dividend(
            0.16, [0.05, 0.06], rate=rate, unit=100.0, dividend_step=10.0, min_dividend=110.0
        )
        / 100.0
    )
    assert d_with_4 > d_with_5 > d_with_3

    u_fav3 = np.array([2.0, 1.5, 1.8, -2.5, -2.5])  # horse 3 strongly favored as 3rd placer
    u_fav4 = np.array([2.0, 1.5, -2.5, 1.8, -2.5])  # outsider 4 strongly favored as 3rd placer

    exp_a, _sd_a = wq.wide_expected_dividend_race(
        recovered, combos, u=u_fav3, gammas=(1.0, 1.0), rate=rate
    )
    exp_b, _sd_b = wq.wide_expected_dividend_race(
        recovered, combos, u=u_fav4, gammas=(1.0, 1.0), rate=rate
    )
    # Pair (1, 2) is index 0: expected dividend is higher when outsider 4 is likely 3rd placer
    assert exp_b[0] > exp_a[0]
    # Exact weighted average check against hand-computed d_with_3, d_with_4, d_with_5
    p3_cond = wq.third_placer_probs_given_pair(u_fav3, i=0, j=1, gammas=(1.0, 1.0))
    expected_manual = p3_cond[2] * d_with_3 + p3_cond[3] * d_with_4 + p3_cond[4] * d_with_5
    assert np.isclose(exp_a[0], expected_manual, atol=1e-6)


def test_wide_quinella_score_study_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    qn_bet, r_bet = _synth_pair_frame(pool=wq.QUINELLA, seed=301)
    wd_bet, _ = _synth_pair_frame(pool=wq.WIDE, seed=301)
    qn_t3, r_t3 = _synth_pair_frame(pool=wq.QUINELLA, seed=302)
    wd_t3, _ = _synth_pair_frame(pool=wq.WIDE, seed=302)

    data = {
        "BET": {wq.QUINELLA: qn_bet, wq.WIDE: wd_bet, "runners": r_bet},
        "T-3": {wq.QUINELLA: qn_t3, wq.WIDE: wd_t3, "runners": r_t3},
    }
    spec = wq.build_spec(
        decisions=("BET", "T-3"),
        pools=(wq.QUINELLA, wq.WIDE),
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        margins=(0.00, 0.04, 0.08, 0.12, 0.18),
        odds_edges=(3.0, 8.0, 20.0),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1344},
        ordering_ref={"family_id": "japan-gbm-blend-pl-v1", "ordering": "pl_gbm_discounted"},
    )
    reg = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(wq.SpecNotFrozen):
        wq.score_study(data, spec=spec, registry=reg, git_sha="deadbeef")

    spec_hash = reg.freeze_family(wq.FAMILY_ID, spec)
    res = wq.score_study(data, spec=spec, registry=reg, git_sha="deadbeef")

    # Exported OOF parquets exist with (p_pair, ev, sd_ticket) for both pools and decisions
    for dec in ("BET", "T-3"):
        for q in ("2021Q2", "2021Q3"):
            for pool in (wq.QUINELLA, wq.WIDE):
                p = (
                    wq.model_dir(dec)
                    / f"{wq.FAMILY_ID}-{spec_hash[:16]}"
                    / q
                    / f"{pool.lower()}-pairs.parquet"
                )
                assert p.is_file(), f"missing export {p}"
                df_exp = pd.read_parquet(p)
                for col in ("race_id", "horse_id_i", "horse_id_j", "p_pair", "ev", "sd_ticket"):
                    assert col in df_exp.columns
                sums = df_exp.groupby("race_id")["p_pair"].sum()
                target = 1.0 if pool == wq.QUINELLA else 3.0
                assert np.allclose(sums.to_numpy(), target, atol=1e-9)

    assert set(res.comparison["pool"]) == {wq.QUINELLA, wq.WIDE}
    assert set(res.returns["margin"]) == {0.00, 0.04, 0.08, 0.12, 0.18}
    assert "skip_rate" in res.returns.columns
    assert "bets_for_5pct_power" in res.returns.columns
    assert "n_meetings" in res.returns.columns

    # Registry records must include leaderboard metadata and omit non-finite 0-bet rows.
    records = [r for r in reg.records() if r.family_id == wq.FAMILY_ID]
    assert len(records) == 40
    for rec in records:
        assert "leaderboard" in rec.params
        for m in rec.metrics:
            assert m.fold == "development"
            assert np.isfinite(m.value)
            assert m.n > 0


def test_wide_quinella_runner_d21_pinning_and_failed_records(tmp_path: Path):
    import json
    import os

    from horsetrack.countries.japan.studies import wide_quinella_run as wqr

    assert wq.FAMILY_ID == "japan-wide-quinella-v3"
    spec = wqr.study_spec()
    assert spec["ordering_ref"] == {"family_id": "japan-gbm-blend-pl-v1", "ordering": "chosen"}

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    up_hash = reg.freeze_family("japan-gbm-blend-pl-v1", {"family_id": "japan-gbm-blend-pl-v1"})
    comp_dir = tmp_path / "reports" / "gbm-blend-pl"
    comp_dir.mkdir(parents=True)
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
    ).to_parquet(comp_dir / f"japan-gbm-blend-pl-v1-{up_hash[:16]}-comparison.parquet", index=False)
    assert (
        wqr.resolve_chosen_ordering(
            "japan-gbm-blend-pl-v1", registry=reg, reports_root=tmp_path / "reports"
        )
        == "ord_b"
    )

    model_root = tmp_path / "models" / "gbm_softmax"
    pinned_dir = model_root / "BET" / f"japan-gbm-blend-pl-v1-{up_hash[:16]}"
    newer_dir = model_root / "BET" / "japan-gbm-blend-pl-v1-ffffffffffffffff"
    for d, val in ((pinned_dir, 0.12), (newer_dir, 0.88)):
        q_dir = d / "2021Q2"
        q_dir.mkdir(parents=True)
        pd.DataFrame(
            {"race_id": ["r1"], "horse_id_i": ["h1"], "horse_id_j": ["h2"], "p_top2": [val]}
        ).to_parquet(q_dir / "ord_b-pairs.parquet", index=False)
        pd.DataFrame({"race_id": ["r1"], "horse_id": ["h1"], "u": [val]}).to_parquet(
            q_dir / "ord_b-top3.parquet", index=False
        )
        (q_dir / "ord_b-stages.json").write_text(json.dumps({"gammas": [0.9, 0.8]}), "utf-8")
    os.utime(pinned_dir, (1_700_000_000, 1_700_000_000))
    os.utime(newer_dir, (1_800_000_000, 1_800_000_000))

    pairs, runners = wqr._load_ordering(
        "BET",
        model_root=model_root,
        family_id="japan-gbm-blend-pl-v1",
        ordering="ord_b",
        quarters=["2021Q2"],
        registry=reg,
    )
    assert pairs["p_top2"].tolist() == [0.12]
    assert runners["gamma_2"].tolist() == [0.9]

    with pytest.raises(FileNotFoundError, match="2021Q3"):
        wqr._load_ordering(
            "BET",
            model_root=model_root,
            family_id="japan-gbm-blend-pl-v1",
            ordering="ord_b",
            quarters=["2021Q2", "2021Q3"],
            registry=reg,
        )

    reg_fail = Registry(tmp_path / "reg_fail.jsonl", holdout_log=tmp_path / "holdout_fail.jsonl")

    def _boom(_spec):
        raise RuntimeError("wq boom")

    with pytest.raises(RuntimeError, match="wq boom"):
        wqr.run_study(out_dir=tmp_path / "out", registry=reg_fail, spec=spec, load=_boom)
    failed = [r for r in reg_fail.records() if r.family_id == wq.FAMILY_ID]
    assert len(failed) == 40
    assert all(r.status == "failed" for r in failed)
    assert all("leaderboard" in r.params for r in failed)

    # M5: unfrozen family with registry must raise FileNotFoundError instead of falling back
    reg_empty = Registry(tmp_path / "reg_empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        wqr._resolve_ordering_base("BET", model_root, "japan-gbm-blend-pl-v1", registry=reg_empty)


def test_wide_expected_dividend_scratched_runner_alignment() -> None:
    """H1 regression: when horse_no 2 is scratched and absent from Wide combinations, u must map
    to active horse_nos [1, 3, 4, 5] exactly with no phantom zero-share third placer."""
    combos = ["1,3", "1,4", "1,5", "3,4", "3,5", "4,5"]
    shares = np.array([0.28, 0.22, 0.14, 0.16, 0.12, 0.08], dtype=float)
    u_full = np.array([1.2, 3.5, 0.4, -0.3, -1.1], dtype=float)  # horse 2 has huge u=3.5
    hnos_full = [1, 2, 3, 4, 5]
    u_active = np.array([1.2, 0.4, -0.3, -1.1], dtype=float)
    hnos_active = [1, 3, 4, 5]

    ed_full, sd_full = wq.wide_expected_dividend_race(
        shares, combos, u=u_full, horse_nos=hnos_full, gammas=(0.9, 0.8)
    )
    ed_act, sd_act = wq.wide_expected_dividend_race(
        shares, combos, u=u_active, horse_nos=hnos_active, gammas=(0.9, 0.8)
    )
    np.testing.assert_allclose(ed_full, ed_act, atol=1e-12)
    np.testing.assert_allclose(sd_full, sd_act, atol=1e-12)


def test_post_race_d5_uniform_final_board_and_settlement_rules() -> None:
    """H2 & L2 regression: D5 baseline uses closing odds uniformly without selective dividend
    substitution, dead heats & non-starter refunds settle cleanly, and jump/floor pools drop."""
    df_d5 = pd.DataFrame(
        {
            "race_id": ["r1", "r1", "r1", "r1", "r2", "r2"],
            "final_odds_lo": [2.0, 4.0, 5.0, 8.0, np.nan, np.nan],
            "dividend": [600.0, 400.0, 500.0, np.nan, np.nan, np.nan],
            "hit": [True, True, True, False, False, False],
        }
    )
    df_d5_no_div = df_d5.assign(dividend=np.nan)
    paid = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    q1 = wq._post_race_d5_pair_probs(df_d5, pool=wq.WIDE, paid_pairs=paid)
    q2 = wq._post_race_d5_pair_probs(df_d5_no_div, pool=wq.WIDE, paid_pairs=paid)
    np.testing.assert_allclose(q1[:4], q2[:4], atol=1e-12)
    assert np.all(np.isnan(q1[4:]))

    # Non-starter refund & paid hit settlement
    settle_df = pd.DataFrame(
        {
            "starter_pair": [True, True, False],
            "hit": [True, False, False],
            "dividend": [540.0, np.nan, np.nan],
        }
    )
    got = wq._pair_receipts(settle_df, np.array([100.0, 100.0, 100.0]))
    np.testing.assert_allclose(got, [540.0, 0.0, 100.0])

    # Jump-race and floor-bound pool exclusion
    filt_df = pd.DataFrame(
        {
            "race_id": ["ok", "ok", "jump", "jump", "floor", "floor"],
            "is_jump": [False, False, True, True, False, False],
            "odds_lo_d": [2.5, 4.0, 2.5, 4.0, 1.1, 8.0],
        }
    )
    kept = wq._filter_eligible_pairs(filt_df)
    assert kept["race_id"].tolist() == ["ok", "ok"]


def test_failed_plus_scored_preserves_family_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2 regression: failed records + scored retry keep family_size == 40 (no double-count)."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    spec = wq.build_spec(
        decisions=("BET",),
        pools=(wq.QUINELLA,),
        quarters=("2021Q2", "2021Q3"),
        margins=(0.0, 0.10),
        odds_edges=(3.0, 8.0),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1},
        ordering_ref={"family_id": "japan-gbm-blend-pl-v1", "ordering": "chosen"},
    )
    reg.freeze_family(wq.FAMILY_ID, spec)
    reg.append_many(wqr._failed_records("boom", "abc123", {}, spec))
    assert reg.family_size(wq.FAMILY_ID) == 4  # 1 dec * 1 pool * 2 variants * 2 margins
    # Append matching scored records with identical record_params
    scored = [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=wq.FAMILY_ID,
            variant=f"{wq.QUINELLA}:{v}:m{m:.2f}:BET",
            ticket=wq.TICKET,
            git_sha="abc123",
            data_builds={},
            sources=wqr.SOURCES,
            fold_scheme="expanding_quarterly:2021Q3-2021Q3",
            components={"model": "wide_quinella", "pool": wq.QUINELLA, "variant": v},
            params=wq.record_params(spec, decision="BET", pool=wq.QUINELLA, variant=v, margin=m),
            metrics=(FoldMetric("development", "return_per_100", 101.0, 95.0, 107.0, 50),),
            status="scored",
        )
        for v in wq.VARIANTS
        for m in (0.0, 0.10)
    ]
    reg.append_many(scored)
    assert reg.family_size(wq.FAMILY_ID) == 4
