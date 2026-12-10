"""Tests for #1358: T-3 vs BET adverse-selection, late-flow gate and Bracket Quinella OOF export."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import frame_dir
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer
from horsetrack.countries.japan.studies import late_flow_timing as lft
from horsetrack.countries.japan.studies import late_flow_timing_run as lftr
from horsetrack.countries.japan.studies import multipool_router as mr


def _synth_late_flow_candidates(
    *,
    quarters: tuple[str, ...] = ("2021Q3", "2021Q4", "2022Q1"),
    races_per_quarter: int = 12,
    seed: int = 1358,
) -> dict[str, pd.DataFrame]:
    """Synthetic `{decision: candidates_df}` across the 4 locked pools (`WIN`, `PLACE`,
    `BRACKET_QUINELLA`, `QUINELLA`) with genuine `T-3 -> BET` adverse selection."""
    rng = np.random.default_rng(seed)
    rows_by_d: dict[str, list[dict]] = {"T-3": [], "BET": []}
    prev_q = {"2021Q3": "2021Q2", "2021Q4": "2021Q3", "2022Q1": "2021Q4"}

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        tq = prev_q[q]
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 5 % 80))
            venue = "TOK" if r % 2 == 0 else "NAK"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            for pool, base_rate, base_pool in (
                ("WIN", 0.80, 90_000_000.0),
                ("PLACE", 0.80, 55_000_000.0),
                ("BRACKET_QUINELLA", 0.775, 12_000_000.0),
                ("QUINELLA", 0.775, 45_000_000.0),
            ):
                n_cand = 6
                true_p = rng.dirichlet(np.ones(n_cand) * 1.4)
                if pool == "PLACE":
                    true_p = np.clip(true_p * 2.6, 0.05, 0.85)
                winner_idx = int(rng.choice(n_cand, p=true_p / true_p.sum()))

                # T-3 market shares have noise; BET incorporates smart flow toward true_p
                q_t3 = true_p * np.exp(rng.normal(0.0, 0.28, size=n_cand))
                q_t3 /= q_t3.sum()
                q_bet = 0.65 * true_p + 0.35 * q_t3
                q_bet /= q_bet.sum()

                p_hat_t3 = np.clip(true_p * np.exp(rng.normal(0.0, 0.10, size=n_cand)), 0.01, 0.90)
                p_hat_bet = np.clip(
                    0.5 * p_hat_t3 + 0.5 * q_bet * (true_p / true_p.sum()), 0.01, 0.90
                )

                for i in range(n_cand):
                    t_key = (
                        f"h{i + 1}"
                        if pool in ("WIN", "PLACE")
                        else f"{(i % 6) + 1},{((i + 1) % 7) + 2}"
                    )
                    h_ids = (
                        f"jra:h{i + 1}"
                        if pool in ("WIN", "PLACE")
                        else f"jra:h{i + 1}|jra:h{((i + 1) % n_cand) + 1}"
                    )
                    hit = i == winner_idx
                    final_o = max(1.2, float(np.floor((base_rate / q_bet[i]) * 10.0) / 10.0))
                    div = float(np.floor(final_o * 100.0 / 10.0) * 10.0) if hit else np.nan

                    for dec, q_d, p_d in (("T-3", q_t3, p_hat_t3), ("BET", q_bet, p_hat_bet)):
                        o_d = max(1.2, float(np.floor((base_rate / q_d[i]) * 10.0) / 10.0))
                        o_eff = (
                            float(
                                ee.after_stake_odds(
                                    base_pool,
                                    o_d,
                                    stake=1000.0,
                                    n_combinations=1,
                                    payout_rate=0.775,
                                )
                            )
                            if pool == "BRACKET_QUINELLA"
                            else o_d
                        )
                        ev_d = float(p_d[i] * o_eff)
                        sd_d = float(np.sqrt(max(p_d[i] * (1.0 - p_d[i]), 1e-6)) * o_eff)
                        rows_by_d[dec].append(
                            {
                                "race_id": race_id,
                                "race_date": pd.Timestamp(r_date),
                                "quarter": q,
                                "train_end_quarter": tq,
                                "meeting_id": meeting_id,
                                "pool": pool,
                                "ticket_key": t_key,
                                "horse_ids": h_ids,
                                "q_pool_d": float(q_d[i]),
                                "ev": ev_d,
                                "sd_ticket": sd_d,
                                "pool_yen": base_pool,
                                "hit": hit,
                                "dividend": div,
                                "starter": True,
                                "refunded": False,
                                "is_jump": False,
                                "floor_bound": False,
                            }
                        )
    return {d: pd.DataFrame(rows) for d, rows in rows_by_d.items()}


def test_t3_invariance_to_bet_prices_and_strict_prior_quarter_flow_cutpoints() -> None:
    """#1358 test 1: T-3 selection is bit-invariant to BET prices/shares (`delta_ln_q` never leaks
    backward into T-3), and prior-quarter adverse-flow cutpoints depend strictly on `< quarter`."""
    cands = _synth_late_flow_candidates()
    aligned = lft.attach_late_flow_moves(cands["T-3"], cands["BET"])
    cut_q4 = lft.fit_adverse_flow_cutpoints(aligned["BET"], "2021Q4", veto_quantile=0.25)

    # Perturb BET shares, EVs and outcomes in 2021Q4 & 2022Q1 wildly
    bet_pert = cands["BET"].copy()
    late = bet_pert["quarter"].isin(["2021Q4", "2022Q1"])
    bet_pert.loc[late, "q_pool_d"] = 0.0001
    bet_pert.loc[late, "ev"] = 9.99
    bet_pert.loc[late, "hit"] = ~bet_pert.loc[late, "hit"]
    bet_pert.loc[late, "dividend"] = np.where(bet_pert.loc[late, "hit"], 50000.0, np.nan)

    aligned_pert = lft.attach_late_flow_moves(cands["T-3"], bet_pert)
    assert (
        lft.fit_adverse_flow_cutpoints(aligned_pert["BET"], "2021Q4", veto_quantile=0.25) == cut_q4
    )

    # T-3 selected tickets must be bit-identical even when all BET rows are corrupted
    t3_orig = lft.select_policy_tickets(
        aligned,
        policy=lft.T3_COMMIT,
        pool="BRACKET_QUINELLA",
        margin=0.10,
        scored_quarters=("2021Q4", "2022Q1"),
    )
    t3_pert = lft.select_policy_tickets(
        aligned_pert,
        policy=lft.T3_COMMIT,
        pool="BRACKET_QUINELLA",
        margin=0.10,
        scored_quarters=("2021Q4", "2022Q1"),
    )
    pd.testing.assert_frame_equal(t3_orig, t3_pert)

    # Disallowed high-variance / drag pools must be refused fail-closed
    bad = {d: df.copy() for d, df in cands.items()}
    bad["BET"].loc[bad["BET"].index[0], "pool"] = "WIDE"
    with pytest.raises(ValueError, match="locked pools"):
        lft.validate_locked_pools(bad["BET"])


def test_bracket_quinella_oof_export_causality_and_capacity_settlement(tmp_path: Path) -> None:
    """#1358 test 2: exported OOF Bracket Quinella candidates satisfy `train_end_quarter < quarter`,
    carry pipe-separated active `horse_ids` and ¥1,000 capacity-adjusted EV, and settle with
    ¥1,000 own-stake dilution."""
    # Synthetic raw WAKU frame across 2021Q2 (burn-in), 2021Q3, 2021Q4
    rng = np.random.default_rng(99)
    rows: list[dict] = []
    for q in ("2021Q2", "2021Q3", "2021Q4"):
        r_dt = pd.Period(q, freq="Q").start_time.date()
        for r in range(6):
            rid = f"jra:{r_dt.isoformat()}:TOK:{r + 1:02d}"
            p_raw = rng.dirichlet(np.ones(6))
            win_idx = int(rng.integers(0, 6))
            for idx in range(6):
                b1, b2 = idx + 1, idx + 2
                o_d = max(1.3, float(np.floor((0.775 / p_raw[idx]) * 10.0) / 10.0))
                rows.append(
                    {
                        "race_id": rid,
                        "race_date": pd.Timestamp(r_dt),
                        "quarter": q,
                        "meeting_id": f"{r_dt.isoformat()}:TOK",
                        "class_tier": "allowance_conditions",
                        "pool": "BRACKET_QUINELLA",
                        "combination": f"{b1},{b2}",
                        "horse_ids": f"jra:{rid}:h{b1}|jra:{rid}:h{b2}",
                        "odds_d": o_d,
                        "final_odds": o_d,
                        "p_order": float(p_raw[idx]),
                        "pool_yen": 11_000_000.0,
                        "hit": idx == win_idx,
                        "dividend": float(np.floor(o_d * 100.0 / 10.0) * 10.0)
                        if idx == win_idx
                        else np.nan,
                        "starter": True,
                        "refunded": False,
                        "is_jump": False,
                    }
                )
    waku_df = pd.DataFrame(rows)
    out_root = tmp_path / "models" / "bracket_quinella"
    written = lft.export_bracket_quinella_oof(
        {"BET": waku_df, "T-3": waku_df},
        quarters=("2021Q2", "2021Q3", "2021Q4"),
        export_quarters=("2021Q3", "2021Q4"),
        export_root=out_root,
        stem="japan-late-flow-timing-v1-0000000000000000",
    )
    assert len(written) == 4  # 2 decisions x 2 exported quarters
    q3_df = pd.read_parquet(
        out_root
        / "T-3"
        / "japan-late-flow-timing-v1-0000000000000000"
        / "2021Q3"
        / "bracket-candidates.parquet"
    )
    mr.verify_causal_inputs(q3_df)
    assert (q3_df["train_end_quarter"] == "2021Q2").all()
    assert (q3_df["horse_ids"].str.contains(r"\|")).all()
    assert np.all(q3_df["expected_odds_cap1000"] <= q3_df["expected_odds_pre"])

    # Settlement applies ¥1,000 own-stake dilution to BRACKET_QUINELLA dividends only
    t_df = pd.DataFrame(
        {
            "race_id": ["R1", "R2"],
            "pool": ["BRACKET_QUINELLA", "PLACE"],
            "starter": [True, True],
            "refunded": [False, False],
            "hit": [True, True],
            "dividend": [5000.0, 450.0],
            "pool_yen": [10_000_000.0, 50_000_000.0],
        }
    )
    rec = lft.settle_locked_tickets(t_df, stake=100.0)
    assert rec[0] < 5000.0 and rec[0] % 10.0 == 0.0
    assert rec[1] == 450.0

    # Missing pool_yen & v_hat on a winning BRACKET_QUINELLA ticket must fail closed
    bad_waku = t_df.drop(columns=["pool_yen"])
    with pytest.raises(ValueError, match="pool_yen"):
        lft.settle_locked_tickets(bad_waku, stake=100.0)


def test_waku_holdout_pruning_bracket_memberships_and_pre_t3_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1358 test 2b: WAKU boards skip locked holdout row groups unread (D14), active bracket
    `horse_ids` come strictly from decision-time #1307 strengths without post-decision scratch
    leakage, and `_attach_pre_t3_velocity` reads `<store_dir>/market/T-3/<YYYY>.parquet`."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))

    # 1. Synthetic 2-row-group WAKU parquet: RG 0 = dev (2026-11-21), RG 1 = holdout (2026-12-13)
    waku_dir = tmp_path / "processed" / "teamnave" / "teamnave_odds" / "WAKU"
    waku_dir.mkdir(parents=True, exist_ok=True)
    waku_path = waku_dir / "2026.parquet"
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("race_date", pa.date32()),
            ("seq", pa.int32()),
            ("stamp_label", pa.string()),
            ("stamp_utc", pa.timestamp("us", tz="UTC")),
            ("combination", pa.string()),
            ("odds", pa.float64()),
            ("scratched", pa.bool_()),
            ("is_holdout_day", pa.bool_()),
        ]
    )
    rg_dev = pa.Table.from_pydict(
        {
            "race_id": ["jra:2026-11-21:TOK:01"],
            "race_date": [date(2026, 11, 21)],
            "seq": [1],
            "stamp_label": ["05:00"],
            "stamp_utc": [pd.Timestamp("2026-11-21T01:00:00Z")],
            "combination": ["1-2"],
            "odds": [4.5],
            "scratched": [False],
            "is_holdout_day": [False],
        },
        schema=schema,
    )
    rg_hold = pa.Table.from_pydict(
        {
            "race_id": ["jra:2026-12-13:NAK:11"],
            "race_date": [date(2026, 12, 13)],
            "seq": [1],
            "stamp_label": ["05:00"],
            "stamp_utc": [pd.Timestamp("2026-12-13T06:00:00Z")],
            "combination": ["1-2"],
            "odds": [3.2],
            "scratched": [False],
            "is_holdout_day": [True],
        },
        schema=schema,
    )
    with pq.ParquetWriter(waku_path, schema) as writer:
        writer.write_table(rg_dev)
        writer.write_table(rg_hold)

    read_rgs: list[int] = []
    orig_read_rg = pq.ParquetFile.read_row_group

    def _spy_read_rg(self, i: int, *args, **kwargs):
        read_rgs.append(int(i))
        return orig_read_rg(self, i, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _spy_read_rg)
    yb = eer._load_tn_exotic_boards_year(
        ee.BRACKET_QUINELLA,
        2026,
        {
            "jra:2026-11-21:TOK:01": pd.Timestamp("2026-11-21T01:10:00Z"),
            "jra:2026-12-13:NAK:11": pd.Timestamp("2026-12-13T06:10:00Z"),
        },
        dev_days={date(2026, 11, 21), date(2026, 12, 13)},
        decisions=("T-3", "BET"),
        lag=BoardLag(lag_s=10, post_close_min=1),
    )
    assert 1 not in read_rgs  # Holdout row group 1 never read
    assert "jra:2026-11-21:TOK:01" in yb.picked_races["T-3"]

    # 2. _attach_decision_bracket_horse_ids uses decision-time #1307 u (no post-decision scratch)
    runs_dir = frame_dir() / "long" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "race_id": ["jra:2026-11-21:TOK:01"] * 3,
            "horse_id": ["jra:h1", "jra:h2", "jra:h3"],
            "race_date": [date(2026, 11, 21)] * 3,
            "bracket": [1, 1, 2],
            "is_scratched": [False, True, False],  # h2 scratched AFTER T-3; must NOT leak into T-3!
        }
    ).to_parquet(runs_dir / "2026.parquet", index=False)

    pl_dir = (
        tmp_path
        / "features"
        / "japan"
        / "models"
        / "gbm_softmax"
        / "T-3"
        / "japan-gbm-blend-pl-v1-1111111111111111"
        / "2026Q4"
    )
    pl_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "race_id": ["jra:2026-11-21:TOK:01"] * 3,
            "horse_id": ["jra:h1", "jra:h2", "jra:h3"],
            "u": [0.5, 0.2, -0.1],
        }
    ).to_parquet(pl_dir / "ord_a-top3.parquet", index=False)

    reg_pl = Registry(tmp_path / "pl_reg.jsonl", holdout_log=tmp_path / "pl_hold.jsonl")
    monkeypatch.setattr(reg_pl, "frozen_spec_hash", lambda _fam: "1111111111111111" * 4)
    w_in = pd.DataFrame(
        {
            "race_id": ["jra:2026-11-21:TOK:01", "jra:2026-11-21:TOK:01"],
            "combination": ["1,1", "1,2"],
        }
    )
    w_hids = lftr._attach_decision_bracket_horse_ids(
        w_in,
        decision="T-3",
        quarters=("2026Q4",),
        model_root=tmp_path / "features" / "japan" / "models" / "gbm_softmax",
        pl_family_id="japan-gbm-blend-pl-v1",
        pl_ordering="ord_a",
        registry=reg_pl,
    )
    assert w_hids["horse_ids"].tolist() == ["jra:h1|jra:h2", "jra:h1|jra:h2|jra:h3"]

    # 3. _attach_pre_t3_velocity reads `<store_dir>/market/T-3/<YYYY>.parquet`
    mkt_dir = store_dir() / "market" / "T-3"
    mkt_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "race_id": ["jra:2026-11-21:TOK:01", "jra:2026-11-21:TOK:01"],
            "horse_id": ["jra:h1", "jra:h2"],
            "race_date": [date(2026, 11, 21), date(2026, 11, 21)],
            "win_ln_share_t3": [-1.20, -1.80],
            "win_ln_share_t10": [-1.30, -1.60],
            "win_velocity_10m": [0.01, -0.02],
        }
    ).to_parquet(mkt_dir / "2026.parquet", index=False)
    t3_sample = pd.DataFrame(
        {
            "race_id": ["jra:2026-11-21:TOK:01"],
            "horse_ids": ["jra:h1|jra:h2"],
        }
    )
    t3_with_vel = lftr._attach_pre_t3_velocity(t3_sample, ("2026Q4",))
    assert np.isclose(float(t3_with_vel["delta_ln_q_pre_t3"].iloc[0]), -0.05)


def test_score_study_spa_stepm_leaderboard_and_runner_governance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1358 test 3: SpecNotFrozen, SPA & StepM across all 42 timing variants, leaderboard
    BLOCK_FIELDS + n_meetings contract, failed-to-scored family_size == 42 parity, and CI-safe
    execution with HORSETRACK_DATA_DIR unset."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands = _synth_late_flow_candidates()
    spec = lftr.study_spec(
        quarters=("2021Q3", "2021Q4", "2022Q1"),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1358},
    )
    assert set(spec["pools"]) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}

    # Verify natural_two_pass can stack 1 T-3 ticket + 1 BET ticket in the same race
    aligned = lft.attach_late_flow_moves(cands["T-3"], cands["BET"])
    two_pass = lft.select_policy_tickets(
        aligned,
        policy=lft.NATURAL_TWO_PASS,
        pool=lft.MULTIPOOL,
        margin=0.05,
        scored_quarters=("2021Q4", "2022Q1"),
    )
    assert len(two_pass) > int(two_pass["race_id"].nunique())

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(lft.SpecNotFrozen):
        lft.score_study(cands, spec=spec, registry=reg, git_sha="deadbeef")

    def _fail(_s):
        raise RuntimeError("timing load error")

    with pytest.raises(RuntimeError, match="timing load error"):
        lftr.run_study(out_dir=tmp_path / "out", registry=reg, spec=spec, load=_fail)
    assert reg.family_size(lft.FAMILY_ID) == 42

    outcome = lftr.run_study(
        out_dir=tmp_path / "out",
        registry=reg,
        spec=spec,
        load=lambda _s: cands,
    )
    assert outcome.report_path.is_file()
    assert reg.family_size(lft.FAMILY_ID) == 42

    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == lft.FAMILY_ID]
    assert len(lb_rows) == 42
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )
