"""Tests for #1342: Dedicated Place model with exact per-race sum-to-K_r normalization."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import Registry
from horsetrack.core.pricing import stake_back_share_dividend
from horsetrack.countries.japan.studies import place_model as pm


def _synth_place_frame(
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
    seed: int = 1342,
) -> pd.DataFrame:
    """Synthetic multi-quarter Place frame containing 8+ runner races (K=3), 5-7 runner races
    (K=2), and <=4 runner races (excluded), with Place odds, final Place dividends, and #1307
    Plackett-Luce P(top K_r)."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    field_sizes = (10, 9, 8, 6, 5, 4)
    for q_idx, q in enumerate(quarters):
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            n = field_sizes[r % len(field_sizes)]
            k_places = 3 if n >= 8 else (2 if n >= 5 else 0)
            r_date = start + timedelta(days=int(r * 4 % 80))
            venue = "TOK" if r % 2 == 0 else "HSN"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            x_closer = rng.normal(0.0, 1.0, size=n)
            x_form = rng.normal(0.0, 1.0, size=n)
            base_strength = rng.normal(0.0, 0.7, size=n)
            win_share = np.exp(base_strength - base_strength.max())
            win_share /= win_share.sum()

            # True Place money share slightly differs from win share
            place_share = np.exp(base_strength * 0.8 + rng.normal(0.0, 0.1, size=n))
            place_share /= place_share.sum()
            order = np.argsort(-place_share)
            place_lo = np.empty(n)
            place_hi = np.empty(n)
            for i in range(n):
                if k_places > 0:
                    others = place_share[order[order != i]]
                    place_lo[i] = (
                        stake_back_share_dividend(
                            float(place_share[i]),
                            others[: k_places - 1].tolist(),
                            rate=0.80,
                            unit=100.0,
                            dividend_step=10.0,
                            min_dividend=110.0,
                        )
                        / 100.0
                    )
                    place_hi[i] = (
                        stake_back_share_dividend(
                            float(place_share[i]),
                            others[-(k_places - 1) :].tolist(),
                            rate=0.80,
                            unit=100.0,
                            dividend_step=10.0,
                            min_dividend=110.0,
                        )
                        / 100.0
                    )
                else:
                    place_lo[i] = np.nan
                    place_hi[i] = np.nan

            # Sample finishing order without replacement from true strengths + x_closer signal
            true_w = np.exp(base_strength + 0.35 * x_closer + 0.15 * x_form)
            true_w /= true_w.sum()
            perm = rng.choice(n, size=n, replace=False, p=true_w)
            finish_pos = np.empty(n, dtype=int)
            finish_pos[perm] = np.arange(1, n + 1)
            placed = (finish_pos <= k_places) if k_places > 0 else np.zeros(n, dtype=bool)

            # Compute exact JRA final Place dividends for placers via stake_back_share_dividend
            placers = np.flatnonzero(placed)
            div = np.full(n, np.nan)
            if k_places > 0 and len(placers) == k_places:
                for idx in placers:
                    co = [float(place_share[j]) for j in placers if j != idx]
                    div[idx] = stake_back_share_dividend(
                        float(place_share[idx]),
                        co,
                        rate=0.80,
                        unit=100.0,
                        dividend_step=10.0,
                        min_dividend=110.0,
                    )

            # Synthetic #1307 PL top-k probabilities summing to k_places
            if k_places > 0:
                p_pl = pm.solve_race_sum_constraint(
                    np.log(np.clip(win_share, 1e-6, 1.0)), target_sum=float(k_places)
                )
            else:
                p_pl = np.full(n, np.nan)

            inv_lo = np.where(np.isfinite(place_lo) & (place_lo > 0), 1.0 / place_lo, np.nan)
            ln_place_share = (
                np.log(inv_lo / np.nansum(inv_lo))
                if np.isfinite(inv_lo).any()
                else np.full(n, np.nan)
            )

            for i in range(n):
                rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": f"H{q_idx:02d}{r:03d}{i:02d}",
                        "race_date": pd.Timestamp(r_date),
                        "meeting_id": meeting_id,
                        "place_lo_d": float(place_lo[i]),
                        "place_hi_d": float(place_hi[i]),
                        "place_ln_share_d": float(ln_place_share[i]),
                        "final_place_lo": float(place_lo[i]),
                        "place_dividend": float(div[i]),
                        "finish_pos": int(finish_pos[i]),
                        "placed": bool(placed[i]),
                        "starter": True,
                        "pl_p_top2": float(p_pl[i]) if k_places == 2 else np.nan,
                        "pl_p_top3": float(p_pl[i]) if k_places == 3 else np.nan,
                        "x_closer": float(x_closer[i]),
                        "x_form": float(x_form[i]),
                    }
                )
    return pd.DataFrame(rows)


def test_q_place_and_sum_to_k_r_preserves_order():
    """q_place from proportional lo de-vig and every normalized member sum to K_r (3 at 8+, 2 at
    5-7, excluded at <=4) in every race while preserving within-race rank order."""
    # Race A: 8 runners (K=3), Race B: 6 runners (K=2), Race C: 4 runners (excluded)
    race_id = np.array(["A"] * 8 + ["B"] * 6 + ["C"] * 4)
    lo = np.array(
        [1.4, 1.8, 2.2, 3.0, 4.5, 6.0, 9.0, 15.0]
        + [1.3, 2.0, 2.8, 4.0, 7.0, 12.0]
        + [1.5, 2.0, 3.0, 5.0]
    )
    q_place, k_arr = pm.anchor_q_place(lo, race_id)

    # Race A (8 runners): sum == 3, strictly in (0, 1), reverse-monotone with lo
    qa = q_place[:8]
    assert np.all(k_arr[:8] == 3)
    assert np.isclose(qa.sum(), 3.0, atol=1e-10)
    assert np.all((qa > 0.0) & (qa < 1.0))
    assert np.all(np.diff(qa) < 0.0)

    # Race B (6 runners): sum == 2, strictly in (0, 1), reverse-monotone with lo
    qb = q_place[8:14]
    assert np.all(k_arr[8:14] == 2)
    assert np.isclose(qb.sum(), 2.0, atol=1e-10)
    assert np.all((qb > 0.0) & (qb < 1.0))
    assert np.all(np.diff(qb) < 0.0)

    # Race C (4 runners): excluded -> K=0, q_place NaN
    qc = q_place[14:]
    assert np.all(k_arr[14:] == 0)
    assert np.all(np.isnan(qc))

    # Extreme odds-on favorite case where raw K * share > 1: still sums to K and stays in (0, 1)
    lo_heavy = np.array([1.1, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 20.0])
    q_heavy, _ = pm.anchor_q_place(lo_heavy, np.array(["H"] * 8))
    assert np.isclose(q_heavy.sum(), 3.0, atol=1e-10)
    assert np.all((q_heavy > 0.0) & (q_heavy < 1.0))
    assert np.all(np.diff(q_heavy) <= 0.0)

    # Per-race intercept shift c_r solving sum sigma(c_r + m_i) = K_r
    margins = np.array([2.5, 1.2, 0.4, -0.1, -0.7, -1.5, -2.2, -3.4])
    p_norm = pm.solve_race_sum_constraint(margins, target_sum=3.0)
    assert np.isclose(p_norm.sum(), 3.0, atol=1e-11)
    assert np.all((p_norm > 0.0) & (p_norm < 1.0))
    assert np.array_equal(np.argsort(-margins), np.argsort(-p_norm))


def test_post_race_d5_payout_rule_baseline_reproduces_hand_computed_dividend():
    """The payout-rule post-race baseline recovers exact pool shares from final dividends and
    reproduces a hand-computed JRA Place dividend."""
    # Hand-computed 8-runner race (K=3), rate=0.80, unit=100, step=10, min=110
    # Suppose 3 placers hold exact shares s = [0.30, 0.15, 0.05] -> sum=0.50, losers L=0.50
    # Exact gross payouts:
    #   i=0: 0.80 * (1 + 0.50 / (3 * 0.30)) = 0.80 * (1 + 0.5555556) = 1.24444 -> 120 yen
    #   i=1: 0.80 * (1 + 0.50 / (3 * 0.15)) = 0.80 * (1 + 1.1111111) = 1.68889 -> 160 yen
    #   i=2: 0.80 * (1 + 0.50 / (3 * 0.05)) = 0.80 * (1 + 3.3333333) = 3.46667 -> 340 yen
    true_shares = [0.30, 0.15, 0.05]
    divs = [
        stake_back_share_dividend(
            true_shares[i],
            [true_shares[j] for j in range(3) if j != i],
            rate=0.80,
            unit=100.0,
            dividend_step=10.0,
            min_dividend=110.0,
        )
        for i in range(3)
    ]
    assert divs == [120.0, 160.0, 340.0]

    # Exact untruncated dividend test: recovers exact shares to machine precision
    untrunc_divs = [100.0 * 0.80 * (1.0 + 0.50 / (3.0 * s)) for s in true_shares]
    rec_exact = pm.recover_placer_shares_from_dividends(
        np.array(untrunc_divs), rate=0.80, unit=100.0
    )
    assert np.allclose(rec_exact, true_shares, atol=1e-12)

    # Truncated JRA dividends with half-step detruncation (+5 yen) reproduce hand-computed dividends
    rec_jra = pm.recover_placer_shares_from_dividends(
        np.array(divs), rate=0.80, unit=100.0, detruncate_yen=5.0
    )
    reproduced = [
        stake_back_share_dividend(
            float(rec_jra[i]),
            [float(rec_jra[j]) for j in range(3) if j != i],
            rate=0.80,
            unit=100.0,
            dividend_step=10.0,
            min_dividend=110.0,
        )
        for i in range(3)
    ]
    assert reproduced == divs

    # Full-race post-race D5 baseline sums to K_r and stays in (0, 1)
    all_lo = np.array([1.2, 1.6, 3.4, 2.2, 3.0, 4.5, 8.0, 14.0])
    all_div = np.array([120.0, 160.0, 340.0, np.nan, np.nan, np.nan, np.nan, np.nan])
    placed = np.array([True, True, True, False, False, False, False, False])
    q_post = pm.post_race_place_baseline(
        final_place_lo=all_lo,
        place_dividend=all_div,
        placed=placed,
        race_id=np.array(["R1"] * 8),
        rate=0.80,
    )
    assert np.isclose(q_post.sum(), 3.0, atol=1e-10)
    assert np.all((q_post > 0.0) & (q_post < 1.0))


def test_place_predictions_and_blend_weight_strictly_earlier_folds():
    """P(placed) and blend weight for quarter k come from fits on earlier folds only."""
    df = _synth_place_frame(
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        races_per_quarter=24,
        seed=99,
    )
    df = df[df["place_lo_d"].notna()].copy()
    df["quarter"] = pm.quarter_labels(df["race_date"])
    q_place, k_arr = pm.anchor_q_place(df["place_lo_d"], df["race_id"])
    df["q_place"] = q_place
    df["k_places"] = k_arr
    df = df[df["k_places"] > 0].reset_index(drop=True)

    # Synthetic OOF probabilities for two base models
    df["p_gbm"] = pm.normalize_by_race(
        pm.logit(df["q_place"]) + 0.3 * df["x_closer"], df["race_id"], df["k_places"]
    )
    df["p_pl"] = np.where(df["k_places"] == 3, df["pl_p_top3"], df["pl_p_top2"])

    w_q2_orig = pm.fit_place_blend_weight(df, "2021Q2")
    assert 0.0 <= w_q2_orig <= 1.0

    # Corrupt all outcomes in 2021Q2 and 2021Q3 -> w for 2021Q2 must be bit-identical
    df_mut = df.copy()
    df_mut.loc[df_mut["quarter"] >= "2021Q2", "placed"] = ~df_mut.loc[
        df_mut["quarter"] >= "2021Q2", "placed"
    ]
    w_q2_mut = pm.fit_place_blend_weight(df_mut, "2021Q2")
    assert w_q2_orig == w_q2_mut


def test_place_score_study_end_to_end_and_workers(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    frames = {
        "BET": _synth_place_frame(seed=201),
        "T-3": _synth_place_frame(seed=202),
    }
    spec = pm.build_spec(
        decisions=("BET", "T-3"),
        features=("x_closer", "x_form"),
        late_features=(),
        quarters=("2021Q1", "2021Q2", "2021Q3"),
        embargo_days=1,
        ridge_grid=(1.0, 100.0),
        late_grid=(10.0, 100.0),
        rounds_grid=(10, 20),
        gbm_params={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 10, "seed": 1342},
        inner_splits=2,
        odds_edges=(1.5, 2.5, 4.5),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1342},
        payout_rate=0.80,
        pl_ordering_ref={"family_id": "japan-gbm-blend-pl-v1", "ordering": "best_pl"},
    )
    reg = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(pm.SpecNotFrozen):
        pm.score_study(frames, spec=spec, registry=reg, git_sha="deadbeef")

    spec_hash = reg.freeze_family(pm.FAMILY_ID, spec)
    res1 = pm.score_study(frames, spec=spec, registry=reg, git_sha="deadbeef", workers=1)

    # Every normalized member sums to K_r in every race in exported parquets
    for dec in ("BET", "T-3"):
        for q in ("2021Q2", "2021Q3"):
            for member in pm.MEMBERS:
                p = (
                    pm.model_dir(dec)
                    / f"{pm.FAMILY_ID}-{spec_hash[:16]}"
                    / q
                    / f"{member}-predictions.parquet"
                )
                assert p.is_file(), f"missing export {p}"
                df_exp = pd.read_parquet(p)
                sums = df_exp.groupby("race_id")["p_place"].sum()
                ks = df_exp.groupby("race_id")["k_places"].first()
                assert np.allclose(sums.to_numpy(), ks.to_numpy(), atol=1e-9)

    # Paired comparison includes all 3 references: q_place, post_race_d5, pl_top_k
    assert set(res1.comparison["reference"]) == {"q_place", "post_race_d5", "pl_top_k"}
    assert set(res1.comparison["decision"]) == {"BET", "T-3"}
    assert "brier_gain" in res1.comparison.columns

    # Parallel workers produce identical predictions
    reg2 = Registry(tmp_path / "registry2.jsonl", holdout_log=tmp_path / "holdout2.jsonl")
    reg2.freeze_family(pm.FAMILY_ID, spec)
    res2 = pm.score_study(frames, spec=spec, registry=reg2, git_sha="deadbeef", workers=2)
    p1 = res1.predictions.sort_values(["decision", "race_id", "horse_id"]).reset_index(drop=True)
    p2 = res2.predictions.sort_values(["decision", "race_id", "horse_id"]).reset_index(drop=True)
    for m in pm.MEMBERS:
        assert np.allclose(p1[f"p_{m}"].to_numpy(), p2[f"p_{m}"].to_numpy(), equal_nan=True)

    # Registry records must include overall development fold and omit non-finite 0-race rows.
    records = [r for r in reg.records() if r.family_id == pm.FAMILY_ID]
    assert len(records) == 8
    for rec in records:
        folds = {m.fold for m in rec.metrics}
        assert "development" in folds


def test_place_runner_d21_lazy_lgb_pinning_and_failed_records(tmp_path: Path, monkeypatch):
    import json
    import os
    import subprocess
    import sys

    from horsetrack.countries.japan.features.store import store_dir
    from horsetrack.countries.japan.studies import place_model_run as pmr

    assert pm.FAMILY_ID == "japan-place-model-v3"

    # D21: spec must not hardcode an upstream ordering name.
    spec = pmr.study_spec()
    assert spec["pl_ordering_ref"] == {"family_id": "japan-gbm-blend-pl-v1", "ordering": "chosen"}

    # _store_builds works across multi-decision spec.
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    for dec in ("BET", "T-3"):
        m_path = store_dir() / "market" / dec / "manifest.json"
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps({"years": {"2021": {"sha256": "abc"}}}), encoding="utf-8")
    builds = pmr._store_builds(spec)
    assert "store_market_BET" in builds and "store_market_T-3" in builds

    # Lazy LightGBM import: importing place_model_run must not import lightgbm.
    code = (
        "import sys\n"
        "class BlockLgb:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'lightgbm' or name.startswith('lightgbm.'):\n"
        "            raise ImportError('blocked')\n"
        "sys.meta_path.insert(0, BlockLgb())\n"
        "import horsetrack.countries.japan.studies.place_model\n"
        "import horsetrack.countries.japan.studies.place_model_run\n"
        "import horsetrack.cli\n"
        "assert 'lightgbm' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Dynamic upstream ordering lookup + pinned hash resolution.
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
                "gain": 0.03,
            },
        ]
    ).to_parquet(comp_dir / f"japan-gbm-blend-pl-v1-{up_hash[:16]}-comparison.parquet", index=False)
    assert (
        pmr.resolve_chosen_pl_ordering(
            "japan-gbm-blend-pl-v1", registry=reg, reports_root=tmp_path / "reports"
        )
        == "ord_b"
    )

    model_root = tmp_path / "models" / "gbm_softmax"
    pinned_dir = model_root / "BET" / f"japan-gbm-blend-pl-v1-{up_hash[:16]}"
    newer_dir = model_root / "BET" / "japan-gbm-blend-pl-v1-ffffffffffffffff"
    for d, val in ((pinned_dir, 0.2), (newer_dir, 0.9)):
        q_dir = d / "2021Q2"
        q_dir.mkdir(parents=True)
        pd.DataFrame(
            {"race_id": ["r1"], "horse_id": ["h1"], "p_top2": [val], "p_top3": [val + 0.05]}
        ).to_parquet(q_dir / "ord_b-top3.parquet", index=False)
    os.utime(pinned_dir, (1_700_000_000, 1_700_000_000))
    os.utime(newer_dir, (1_800_000_000, 1_800_000_000))
    loaded = pmr.resolve_pl_top3(
        "BET",
        model_root=model_root,
        family_id="japan-gbm-blend-pl-v1",
        ordering="ord_b",
        quarters=["2021Q2"],
        registry=reg,
    )
    assert loaded["pl_p_top2"].tolist() == [0.2]

    with pytest.raises(FileNotFoundError, match="2021Q3"):
        pmr.resolve_pl_top3(
            "BET",
            model_root=model_root,
            family_id="japan-gbm-blend-pl-v1",
            ordering="ord_b",
            quarters=["2021Q2", "2021Q3"],
            registry=reg,
        )

    # Failed run_study must append status="failed" records.
    reg_fail = Registry(tmp_path / "reg_fail.jsonl", holdout_log=tmp_path / "holdout_fail.jsonl")

    def _boom(_spec):
        raise RuntimeError("place boom")

    with pytest.raises(RuntimeError, match="place boom"):
        pmr.run_study(out_dir=tmp_path / "out", registry=reg_fail, spec=spec, load=_boom)
    failed = [r for r in reg_fail.records() if r.family_id == pm.FAMILY_ID]
    assert len(failed) == 8
    assert all(r.status == "failed" for r in failed)

    # H3: unfrozen upstream family must raise FileNotFoundError
    reg_empty = Registry(tmp_path / "reg_empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        pmr.resolve_pl_top3(
            "BET",
            model_root=model_root,
            family_id="japan-gbm-blend-pl-v1",
            ordering="ord_b",
            quarters=["2021Q2"],
            registry=reg_empty,
        )


def test_place_h1_h2_m2_m4_regressions():
    """Regressions for H1 (uniform closing-board D5), H2 (unclamped q_place from ln_share),
    M2 (scratched non-starters filtered), and M4 (partial-NaN race returns NaN loss)."""
    # H1: post_race_place_baseline does not selectively penalize placers with realized dividends
    all_lo = np.array([1.2, 1.6, 3.4, 2.2, 3.0, 4.5, 8.0, 14.0])
    all_div = np.array([190.0, 280.0, 620.0, np.nan, np.nan, np.nan, np.nan, np.nan])
    placed = np.array([True, True, True, False, False, False, False, False])
    q_a = pm.post_race_place_baseline(
        final_place_lo=all_lo, place_dividend=all_div, placed=placed, race_id=np.array(["R1"] * 8)
    )
    q_b = pm.post_race_place_baseline(
        final_place_lo=all_lo,
        place_dividend=np.full(8, np.nan),
        placed=np.zeros(8, dtype=bool),
        race_id=np.array(["R1"] * 8),
    )
    np.testing.assert_allclose(q_a, q_b, atol=1e-12)

    # H2 + M2: _prepare_frame uses unclamped place_ln_share_d (even if place_lo_d is clamped at 1.1)
    # and drops non-starters before computing q_place and k_places
    ln_raw = np.log(np.array([0.30, 0.14, 0.12, 0.11, 0.10, 0.09, 0.08, 0.06, 0.05]))
    q_exp, _ = pm.anchor_q_place_from_ln_share(ln_raw[:8], np.array(["R1"] * 8))
    assert q_exp[0] > 0.78  # heavy favorite above 0.80 / 1.1 = 0.7273
    df = pd.DataFrame(
        {
            "race_id": ["R1"] * 9,
            "horse_id": [f"H{i}" for i in range(9)],
            "race_date": pd.Timestamp("2021-06-01"),
            "place_ln_share_d": ln_raw,
            "place_lo_d": np.maximum(1.1, 0.80 / np.append(q_exp, 0.15)),
            "final_place_lo": np.array([1.1, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]),
            "place_dividend": np.array([110.0, 210.0, 260.0] + [np.nan] * 6),
            "placed": [True, True, True] + [False] * 6,
            "starter": [True] * 8 + [False],
            "pl_p_top3": [0.8, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.2, 0.1],
            "pl_p_top2": [0.6, 0.35, 0.25, 0.2, 0.18, 0.15, 0.14, 0.13, 0.05],
        }
    )
    prep = pm._prepare_frame(df, payout_rate=0.80)
    assert len(prep) == 8  # non-starter dropped
    np.testing.assert_allclose(prep["q_place"].to_numpy(), q_exp, atol=1e-10)

    # M4: partial-NaN race produces NaN loss for the entire race
    loss_df = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2"],
            "placed": [True, False, True, False],
            "p": [0.6, np.nan, 0.7, 0.3],
        }
    )
    ll, brier = pm._race_loss_series(loss_df, "p")
    assert np.isnan(ll.loc["R1"]) and np.isnan(brier.loc["R1"])
    assert np.isfinite(ll.loc["R2"]) and np.isfinite(brier.loc["R2"])
