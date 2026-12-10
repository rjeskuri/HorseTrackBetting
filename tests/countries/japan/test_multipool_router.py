"""Tests for #1346: Unified C6 multi-pool EV router across Win, Place, Wide and Quinella."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import multipool_router as mr


def _synth_candidates(
    *,
    quarters: tuple[str, ...] = ("2021Q2", "2021Q3"),
    races_per_quarter: int = 16,
    seed: int = 1346,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 5 % 80))
            venue = "TOK" if r % 2 == 0 else "HSN"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            # Four candidate tickets per race across WIN, PLACE, WIDE, QUINELLA
            specs = [
                ("WIN", "H1", "", 1.14, 6.5, 0.18, 650.0),
                ("PLACE", "H1", "", 1.12, 1.1, 0.55, 200.0),
                ("WIDE", "H1", "H2", 1.10, 1.8, 0.35, 320.0),
                ("QUINELLA", "H2", "H3", 1.07, 4.2, 0.14, 780.0),
            ]
            for pool, h1, h2, base_ev, sd, hit_p, div_val in specs:
                ev = float(base_ev + rng.normal(0.0, 0.08))
                hit = bool(rng.random() < hit_p)
                rows.append(
                    {
                        "race_id": race_id,
                        "race_date": pd.Timestamp(r_date),
                        "quarter": q,
                        "meeting_id": meeting_id,
                        "pool": pool,
                        "horse_id_i": f"{race_id}:{h1}",
                        "horse_id_j": f"{race_id}:{h2}" if h2 else "",
                        "ev": ev,
                        "sd_ticket": float(sd),
                        "hit": hit,
                        "dividend": float(div_val) if hit else np.nan,
                        "starter": True,
                        "is_jump": False,
                        "floor_bound": False,
                        "train_end_quarter": "2021Q1" if q == "2021Q2" else "2021Q2",
                    }
                )
    return pd.DataFrame(rows)


def test_no_negative_ev_covers_ever_bought():
    """No ticket with EV < 1 + m is ever bought under any router variant."""
    df = pd.DataFrame(
        {
            "race_id": ["R1"] * 4,
            "pool": ["WIN", "PLACE", "WIDE", "QUINELLA"],
            "horse_id_i": ["H1", "H1", "H1", "H2"],
            "horse_id_j": ["", "", "H2", "H3"],
            "ev": [1.04, 0.96, 1.01, 0.88],
            "sd_ticket": [5.0, 1.0, 1.5, 4.0],
        }
    )
    for variant in mr.ALLOCATORS:
        picked = mr.route_race(df, variant=variant, margin=0.05)
        assert picked.empty
    for variant in mr.ALLOCATORS:
        picked = mr.route_race(df, variant=variant, margin=0.02)
        assert (picked["ev"] >= 1.02).all()


def test_best_sharpe_single_prefers_lower_variance_over_equal_ev_longshot():
    """best_sharpe_single prefers a lower-variance Place/Wide ticket over an equal-EV high-odds
    longshot Win ticket."""
    df = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R1"],
            "pool": ["WIN", "PLACE", "WIDE"],
            "horse_id_i": ["H9", "H2", "H2"],
            "horse_id_j": ["", "", "H3"],
            "ev": [1.15, 1.15, 1.14],
            "sd_ticket": [12.0, 1.2, 2.0],
        }
    )
    picked_sharpe = mr.route_race(df, variant=mr.BEST_SHARPE_SINGLE, margin=0.05)
    assert len(picked_sharpe) == 1
    assert picked_sharpe.iloc[0]["pool"] == "PLACE"

    # best_ev_single picks highest raw EV (ties broken consistently)
    df2 = df.copy()
    df2.loc[0, "ev"] = 1.16
    picked_ev = mr.route_race(df2, variant=mr.BEST_EV_SINGLE, margin=0.05)
    assert len(picked_ev) == 1
    assert picked_ev.iloc[0]["pool"] == "WIN"
    # Even at 1.16 vs 1.15, Sharpe ratio (0.15/1.2 = 0.125) beats (0.16/12 = 0.0133)
    picked_sharpe2 = mr.route_race(df2, variant=mr.BEST_SHARPE_SINGLE, margin=0.05)
    assert picked_sharpe2.iloc[0]["pool"] == "PLACE"


def test_capped_multi_enforces_max_2_tickets_and_max_1_per_pool_per_anchor():
    """capped_multi enforces max 2 tickets/race, max 1 ticket per pool per anchor horse, and max
    2 tickets total involving the same horse when one horse triggers Win + Place + Wide."""
    df = pd.DataFrame(
        {
            "race_id": ["R1"] * 5,
            "pool": ["PLACE", "WIDE", "WIDE", "WIN", "QUINELLA"],
            "horse_id_i": ["H1", "H1", "H1", "H1", "H2"],
            "horse_id_j": ["", "H2", "H3", "", "H3"],
            "ev": [1.20, 1.18, 1.16, 1.15, 1.12],
            "sd_ticket": [1.0, 1.5, 1.6, 5.0, 3.0],
        }
    )
    picked = mr.route_race(df, variant=mr.CAPPED_MULTI, margin=0.05)
    assert len(picked) == 2
    # Top Sharpe is PLACE(H1) [0.20], second is WIDE(H1,H2) [0.12]; second WIDE(H1,H3) would both
    # exceed max 2 tickets/race AND duplicate (WIDE, H1)
    assert list(picked["pool"]) == ["PLACE", "WIDE"]

    # Also test when max_per_race=3 is passed explicitly: duplicate (WIDE, H1) is still blocked
    # and H1 cannot exceed 2 tickets total!
    picked3 = mr.route_race(df, variant=mr.CAPPED_MULTI, margin=0.05, max_tickets_per_race=3)
    # PLACE(H1), WIDE(H1,H2) -> H1 already at 2 tickets, so WIDE(H1,H3) & WIN(H1) blocked,
    # allowing QUINELLA(H2,H3) as 3rd ticket
    assert len(picked3) == 3
    assert list(picked3["pool"]) == ["PLACE", "WIDE", "QUINELLA"]


def test_causality_guard_and_router_study_e2e(tmp_path: Path, monkeypatch):
    """Inputs at quarter k must come from folds strictly before k only; study scores BET & T-3."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    f_bet = _synth_candidates(seed=51)
    f_t3 = _synth_candidates(seed=52)

    # Leaky candidate with train_end_quarter >= quarter MUST raise ValueError
    leaky = f_bet.copy()
    leaky.loc[0, "train_end_quarter"] = leaky.loc[0, "quarter"]
    with pytest.raises(ValueError, match="strictly before"):
        mr.verify_causal_inputs(leaky)

    spec = mr.build_spec(
        decisions=("BET", "T-3"),
        quarters=("2021Q2", "2021Q3"),
        margins=(0.02, 0.05, 0.08, 0.12),
        bootstrap={"n_boot": 50, "level": 0.95, "seed": 1346},
        live_stake_yen=1000.0,
        live_day_cap_yen=30000.0,
    )
    reg = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(mr.SpecNotFrozen):
        mr.score_study({"BET": f_bet, "T-3": f_t3}, spec=spec, registry=reg, git_sha="deadbeef")

    spec_hash = reg.freeze_family(mr.FAMILY_ID, spec)
    res = mr.score_study({"BET": f_bet, "T-3": f_t3}, spec=spec, registry=reg, git_sha="deadbeef")
    assert set(res.returns["allocator"]) == set(mr.ALLOCATORS)
    assert set(res.returns["margin"]) == {0.02, 0.05, 0.08, 0.12}
    assert "max_daily_drawdown_yen" in res.returns.columns
    assert "skip_rate" in res.returns.columns
    assert "pool_share_win" in res.returns.columns

    # Live decision specification JSON exported
    live_spec_path = mr.live_spec_path(spec_hash)
    assert live_spec_path.is_file()

    records = [r for r in reg.records() if r.family_id == mr.FAMILY_ID]
    assert len(records) == 40
    for rec in records:
        assert "leaderboard" in rec.params
        for m in rec.metrics:
            assert m.fold == "development"
            assert np.isfinite(m.value)
            assert m.n > 0


def test_multipool_router_runner_d21_pinning_and_failed_records(tmp_path: Path):
    import os

    from horsetrack.countries.japan.studies import multipool_router_run as mrr

    assert mr.FAMILY_ID == "japan-multipool-router-v3"
    spec = mrr.study_spec()
    assert spec["upstream_ref"] == {
        "win_family": "japan-race-selectivity-v4",
        "win_gate": "chosen",
        "place_family": "japan-place-money-v3",
        "pair_family": "japan-wide-quinella-v3",
    }

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    w_hash = reg.freeze_family(
        "japan-race-selectivity-v4", {"family_id": "japan-race-selectivity-v4"}
    )
    ret_dir = tmp_path / "reports" / "race-selectivity"
    ret_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "decision": "BET",
                "period": "all",
                "gate": "sparse_gate",
                "n_bets": 3,
                "n_meetings": 2,
                "lo": 140.0,
                "return_per_100": 150.0,
            },
            {
                "decision": "BET",
                "period": "all",
                "gate": "gate_a",
                "n_bets": 100,
                "n_meetings": 50,
                "lo": 95.0,
                "return_per_100": 104.0,
            },
            {
                "decision": "BET",
                "period": "all",
                "gate": "gate_b",
                "n_bets": 100,
                "n_meetings": 50,
                "lo": 91.0,
                "return_per_100": 98.0,
            },
        ]
    ).to_parquet(ret_dir / f"japan-race-selectivity-v4-{w_hash[:16]}-returns.parquet", index=False)
    assert (
        mrr.resolve_chosen_win_gate(
            "japan-race-selectivity-v4", registry=reg, reports_root=tmp_path / "reports"
        )
        == "gate_a"
    )

    root = tmp_path / "models" / "race_selectivity"
    pinned = root / "BET" / f"japan-race-selectivity-v4-{w_hash[:16]}"
    newer = root / "BET" / "japan-race-selectivity-v4-ffffffffffffffff"
    for d in (pinned, newer):
        d.mkdir(parents=True)
    os.utime(pinned, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    assert (
        mrr._resolve_export_dir(root, "BET", family_id="japan-race-selectivity-v4", registry=reg)
        == pinned
    )
    reg_empty = Registry(tmp_path / "reg_empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        mrr._resolve_export_dir(
            root, "BET", family_id="japan-race-selectivity-v4", registry=reg_empty
        )
    with pytest.raises(FileNotFoundError):
        mrr._resolve_export_dir(root, "BET", family_id="japan-missing-family-v1")

    reg_fail = Registry(tmp_path / "reg_fail.jsonl", holdout_log=tmp_path / "holdout_fail.jsonl")

    def _boom(_spec):
        raise RuntimeError("mr boom")

    with pytest.raises(RuntimeError, match="mr boom"):
        mrr.run_study(out_dir=tmp_path / "out", registry=reg_fail, spec=spec, load=_boom)
    failed = [r for r in reg_fail.records() if r.family_id == mr.FAMILY_ID]
    assert len(failed) == 40
    assert all(r.status == "failed" for r in failed)
    assert all("leaderboard" in r.params for r in failed)


def test_router_nan_horse_id_j_and_refund_settlement() -> None:
    """M1 & M2 regressions: NaN horse_id_j must not collapse exposure caps across single-horse
    pools, and refunded/non-starter tickets settle at stake."""
    race = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "pool": ["WIN", "WIN"],
            "horse_id_i": ["H1", "H2"],
            "horse_id_j": [np.nan, np.nan],
            "ev": [1.15, 1.12],
            "sd_ticket": [2.0, 2.0],
            "starter": [True, True],
            "hit": [True, False],
            "dividend": [420.0, np.nan],
        }
    )
    picked = mr.route_race(race, variant=mr.CAPPED_MULTI, margin=0.05, max_tickets_per_race=2)
    assert len(picked) == 2

    ref_df = pd.DataFrame(
        {
            "starter": [True, False, True],
            "refunded": [False, False, True],
            "hit": [True, False, False],
            "dividend": [500.0, np.nan, np.nan],
        }
    )
    got = mr.settle_tickets(ref_df, stake=100.0)
    np.testing.assert_allclose(got, [500.0, 100.0, 100.0])


def test_router_pair_tie_break_and_fail_closed_causal_guard() -> None:
    """R2 M1 & M2 regressions: pair ties break deterministically on horse_id_j regardless of input
    row order, and verify_causal_inputs fails closed when train_end_quarter/quarter is absent."""
    tied = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "pool": ["WIDE", "WIDE"],
            "horse_id_i": ["H1", "H1"],
            "horse_id_j": ["H3", "H2"],
            "ev": [1.15, 1.15],
            "sd_ticket": [2.0, 2.0],
        }
    )
    p1 = mr.route_race(tied, variant=mr.BEST_SHARPE_SINGLE, margin=0.02)
    p2 = mr.route_race(tied.iloc[::-1], variant=mr.BEST_SHARPE_SINGLE, margin=0.02)
    assert p1["horse_id_j"].iloc[0] == "H2"
    assert p2["horse_id_j"].iloc[0] == "H2"

    with pytest.raises(ValueError, match="train_end_quarter"):
        mr.verify_causal_inputs(pd.DataFrame({"race_id": ["R1"], "quarter": ["2021Q4"]}))
