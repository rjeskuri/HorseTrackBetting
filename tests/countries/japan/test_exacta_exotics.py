"""Tests for #1345: Exacta, Trio and Bracket Quinella pool-blended ordering & capacity study."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.research import exacta_impact
from horsetrack.countries.japan.studies import exacta_exotics as ee
from horsetrack.countries.japan.studies import exacta_exotics_run as eer


def _jra_brackets(n_runners: int) -> np.ndarray:
    """Standard JRA 8-bracket assignment for `n_runners` (1..18)."""
    if n_runners <= 8:
        return np.arange(1, n_runners + 1, dtype=int)
    base = np.ones(8, dtype=int)
    extra = n_runners - 8
    for k in range(extra):
        base[7 - (k % 8)] += 1
    out: list[int] = []
    for b_idx, count in enumerate(base, start=1):
        out.extend([b_idx] * int(count))
    return np.array(out, dtype=int)


def _synth_exotics_data(
    *,
    quarters: tuple[str, ...] = ("2021Q2", "2021Q3", "2021Q4"),
    races_per_quarter: int = 10,
    n_runners: int = 10,
    seed: int = 1345,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Synthetic `{decision: {pool: combo_df}}` across FORECAST, TRIO and BRACKET_QUINELLA."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, list[dict]]] = {d: {p: [] for p in ee.POOLS} for d in ("BET", "T-3")}
    brackets = _jra_brackets(n_runners)
    horse_nos = np.arange(1, n_runners + 1, dtype=int)
    classes = ("newcomer_maiden", "allowance_conditions", "open_graded")

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 6 % 80))
            venue = "TOK" if r % 2 == 0 else "KYO"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"
            cls = classes[r % len(classes)]

            u = rng.normal(0.0, 0.75, size=n_runners)
            p1 = np.exp(u - u.max())
            p1 /= p1.sum()
            perm = rng.choice(n_runners, size=n_runners, replace=False, p=p1)
            i1, i2, i3 = int(perm[0]), int(perm[1]), int(perm[2])

            ex_map = ee.pl_exacta_probs_race(u, horse_nos, gammas=(0.82, 0.68))
            tr_map = ee.pl_trio_probs_race(u, horse_nos, gammas=(0.82, 0.68))
            wk_map = ee.pl_bracket_probs_race(u, brackets, gammas=(0.82, 0.68))

            win_ex = f"{horse_nos[i1]},{horse_nos[i2]}"
            win_tr = ",".join(str(x) for x in sorted((horse_nos[i1], horse_nos[i2], horse_nos[i3])))
            b1, b2 = sorted((int(brackets[i1]), int(brackets[i2])))
            win_wk = f"{b1},{b2}"

            for pool, p_map, win_c, base_pool_yen in (
                (ee.FORECAST, ex_map, win_ex, 28_000_000.0),
                (ee.TRIO, tr_map, win_tr, 95_000_000.0),
                (ee.BRACKET_QUINELLA, wk_map, win_wk, 14_000_000.0),
            ):
                rate = ee.POOL_RATES[pool]
                pool_yen = base_pool_yen * float(np.exp(rng.normal(0.0, 0.2)))
                combos = sorted(p_map.keys())
                true_p = np.array([p_map[c] for c in combos], dtype=float)
                mkt_s = true_p * np.exp(rng.normal(0.0, 0.25, size=len(combos)))
                mkt_s /= mkt_s.sum()
                final_odds = np.maximum(1.2, np.floor((rate / mkt_s) * 10.0) / 10.0)
                # Omit LAST-ODDS on one race per quarter to exercise uniform D5 NaN handling
                has_last = r != (races_per_quarter - 1)
                for dec, noise_sd in (("BET", 0.12), ("T-3", 0.18)):
                    d_s = mkt_s * np.exp(rng.normal(0.0, noise_sd, size=len(combos)))
                    d_s /= d_s.sum()
                    odds_d = np.maximum(1.2, np.floor((rate / d_s) * 10.0) / 10.0)
                    for idx_c, c_str in enumerate(combos):
                        hit = c_str == win_c
                        div = (
                            float(np.floor(final_odds[idx_c] * 100.0 / 10.0) * 10.0)
                            if hit
                            else np.nan
                        )
                        out[dec][pool].append(
                            {
                                "race_id": race_id,
                                "race_date": pd.Timestamp(r_date),
                                "quarter": q,
                                "meeting_id": meeting_id,
                                "class_tier": cls,
                                "pool": pool,
                                "combination": c_str,
                                "odds_d": float(odds_d[idx_c]),
                                "final_odds": float(final_odds[idx_c]) if has_last else np.nan,
                                "p_order": float(true_p[idx_c]),
                                "pool_yen": pool_yen,
                                "hit": hit,
                                "dividend": div,
                                "starter": True,
                                "refunded": False,
                                "is_jump": False,
                            }
                        )
    return {d: {p: pd.DataFrame(rows) for p, rows in by_p.items()} for d, by_p in out.items()}


def test_ordering_probabilities_sum_to_one_across_exotic_pools() -> None:
    """#1345 required test 1: Exacta ordered pairs, Trio unordered triples and Bracket Quinella
    bracket pairs each sum to 1.0 across valid combinations."""
    rng = np.random.default_rng(42)
    u12 = rng.normal(0.0, 0.9, size=12)
    nos12 = np.arange(1, 13, dtype=int)
    brk12 = _jra_brackets(12)

    ex = ee.pl_exacta_probs_race(u12, nos12, gammas=(0.81, 0.67))
    assert len(ex) == 12 * 11
    assert np.isclose(sum(ex.values()), 1.0, atol=1e-12)
    assert all(p > 0.0 for p in ex.values())
    # Asymmetric whenever u[0] != u[1] and gamma_2 != 1
    assert not np.isclose(ex["1,2"], ex["2,1"])

    tr = ee.pl_trio_probs_race(u12, nos12, gammas=(0.81, 0.67))
    assert len(tr) == (12 * 11 * 10) // 6
    assert np.isclose(sum(tr.values()), 1.0, atol=1e-12)
    assert all(p > 0.0 for p in tr.values())

    wk = ee.pl_bracket_probs_race(u12, brk12, gammas=(0.81, 0.67))
    assert np.isclose(sum(wk.values()), 1.0, atol=1e-12)
    # Single-horse brackets (1..4 in a 12-runner field) cannot form same-bracket (b,b)
    for b_single in (1, 2, 3, 4):
        assert f"{b_single},{b_single}" not in wk
    # Multi-horse brackets (5..8 in a 12-runner field) must have positive (b,b) probability
    for b_multi in (5, 6, 7, 8):
        assert wk[f"{b_multi},{b_multi}"] > 0.0

    # Bracket Quinella is not sold when starters < 9
    assert ee.pl_bracket_probs_race(u12[:8], _jra_brackets(8), gammas=(0.81, 0.67)) == {}


def test_capacity_stake_impact_strictly_reduces_odds_and_dividend() -> None:
    """#1345 required test 2: positive own stake strictly lowers post-impact odds/dividend below
    pre-stake odds, matching `exacta_impact.own_impact`, and drops monotonically with stake."""
    pool_yen = 18_000_000.0
    pre_odds = np.array([4.5, 25.0, 180.0, 950.0])

    no_imp = ee.after_stake_odds(pool_yen, pre_odds, stake=0.0, n_combinations=1, payout_rate=0.75)
    np.testing.assert_allclose(no_imp, pre_odds)

    imp_100 = ee.after_stake_odds(
        pool_yen, pre_odds, stake=100.0, n_combinations=1, payout_rate=0.75, floor_grid=False
    )
    imp_1000 = ee.after_stake_odds(
        pool_yen, pre_odds, stake=1000.0, n_combinations=1, payout_rate=0.75, floor_grid=False
    )
    imp_multi = ee.after_stake_odds(
        pool_yen, pre_odds, stake=1000.0, n_combinations=3, payout_rate=0.75, floor_grid=False
    )

    assert np.all(imp_100 < pre_odds)
    assert np.all(imp_1000 < imp_100)
    # Check exact agreement with `exacta_impact.own_impact`
    for idx, o in enumerate(pre_odds):
        rel = exacta_impact.own_impact(
            pool_yen, float(o), stake=1000.0, n_combinations=1, takeout=0.25
        )
        assert rel < 0.0
        assert np.isclose(imp_1000[idx], o * (1.0 + rel), rtol=1e-12)
        rel3 = exacta_impact.own_impact(
            pool_yen, float(o), stake=1000.0, n_combinations=3, takeout=0.25
        )
        assert np.isclose(imp_multi[idx], o * (1.0 + rel3), rtol=1e-12)

    # Realized dividend adjustment respects 10-yen floor and 110-yen Plus-10 minimum
    adj_div = ee.adjust_realized_dividend(
        np.array([25000.0, 110.0]),
        np.array([pool_yen, pool_yen]),
        stake=1000.0,
        n_combinations=np.array([1, 1]),
        payout_rate=0.75,
    )
    assert adj_div[0] < 25000.0 and adj_div[0] % 10.0 == 0.0
    assert adj_div[1] == 110.0


def test_oof_alpha_kappa_and_pool_depth_strictly_prior_quarters() -> None:
    """#1345 required test 3: blend alpha, drift kappa_b and conservative pool depth V_hat for
    quarter k use strictly earlier quarters `< k` only."""
    data = _synth_exotics_data()
    df = data["BET"][ee.FORECAST].copy()
    df["q_pool"] = ee.anchor_q_single_winner(df["odds_d"], df["race_id"])

    a_q3 = ee.fit_exotic_blend_alpha(df, "2021Q3")
    v_q3 = ee.fit_pool_depth_oof(df, "2021Q3", quantile=0.25)

    # Perturb 2021Q3 and 2021Q4 heavily — 2021Q3 fits must not move by a single bit
    df_pert = df.copy()
    late = df_pert["quarter"].isin(["2021Q3", "2021Q4"])
    df_pert.loc[late, "hit"] = ~df_pert.loc[late, "hit"]
    df_pert.loc[late, "pool_yen"] = 999_999_999.0
    df_pert.loc[late, "dividend"] = np.where(df_pert.loc[late, "hit"], 99990.0, np.nan)

    assert ee.fit_exotic_blend_alpha(df_pert, "2021Q3") == a_q3
    assert ee.fit_pool_depth_oof(df_pert, "2021Q3", quantile=0.25) == v_q3

    df["p_blend"] = ee.blend_single_winner_probs(
        df["q_pool"], df["p_order"], df["race_id"], alpha=a_q3
    )
    df_pert["p_blend"] = df["p_blend"]
    k_orig = ee.calibrate_exotic_kappa_oof(df, edges=ee.EXACTA_ODDS_EDGES)
    k_pert = ee.calibrate_exotic_kappa_oof(df_pert, edges=ee.EXACTA_ODDS_EDGES)
    q2_mask = (df["quarter"] == "2021Q2").to_numpy()
    q3_mask = (df["quarter"] == "2021Q3").to_numpy()
    assert np.all(np.isnan(k_orig[q2_mask]))
    np.testing.assert_allclose(k_orig[q3_mask], k_pert[q3_mask])


def test_refund_non_starter_and_uniform_d5_baseline() -> None:
    """Adversarial checks: closing D5 baseline is NaN when LAST-ODDS is absent (no fallback to
    odds_d), and refunded tickets settle at stake without shrinking sd_per_bet."""
    df = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2"],
            "odds_d": [2.0, 2.0, 3.0, 1.5],
            "final_odds": [2.2, 1.8, np.nan, np.nan],
        }
    )
    d5 = ee.post_race_d5_probs(df)
    assert np.isclose(d5[:2].sum(), 1.0)
    assert np.all(np.isnan(d5[2:]))

    bets = pd.DataFrame(
        {
            "race_id": ["R1", "R2", "R3"],
            "meeting_id": ["M1", "M2", "M3"],
            "starter": [True, True, False],
            "refunded": [False, False, True],
            "hit": [True, False, False],
            "dividend": [600.0, np.nan, np.nan],
            "pool_yen": [20_000_000.0, 20_000_000.0, 20_000_000.0],
        }
    )
    s_with_ref = ee.summarise_exotic_bets(
        bets,
        np.array([100.0, 100.0, 100.0]),
        capacity_stake=100.0,
        payout_rate=0.75,
        total_races=3,
        boot={"n_boot": 40, "level": 0.95, "seed": 1},
    )
    s_clean = ee.summarise_exotic_bets(
        bets.iloc[:2],
        np.array([100.0, 100.0]),
        capacity_stake=100.0,
        payout_rate=0.75,
        total_races=2,
        boot={"n_boot": 40, "level": 0.95, "seed": 1},
    )
    assert s_with_ref["n_refunds"] == 1
    assert np.isclose(s_with_ref["sd_per_bet"], s_clean["sd_per_bet"], atol=1e-12)

    # Co-ticket refund in the same race must NOT count toward own-stake dilution of live winner
    co_bets = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "meeting_id": ["M1", "M1"],
            "starter": [True, False],
            "refunded": [False, True],
            "hit": [True, False],
            "dividend": [4500.0, np.nan],
            "pool_yen": [15_000_000.0, 15_000_000.0],
        }
    )
    rec_co = ee.exotic_receipts(
        co_bets,
        np.array([100.0, 100.0]),
        n_selected=np.array([2, 2]),
        capacity_stake=1000.0,
        payout_rate=0.75,
    )
    rec_single = ee.exotic_receipts(
        co_bets.iloc[:1],
        np.array([100.0]),
        n_selected=np.array([1]),
        capacity_stake=1000.0,
        payout_rate=0.75,
    )
    assert rec_co[0] == rec_single[0]
    assert rec_co[1] == 100.0

    # Active winning ticket with missing dividend must fail closed with ValueError
    bad_win = co_bets.iloc[:1].copy()
    bad_win["dividend"] = np.nan
    with pytest.raises(ValueError, match="without a positive dividend"):
        ee.exotic_receipts(bad_win, np.array([100.0]), capacity_stake=100.0, payout_rate=0.75)

    # Mass-conserving blend when zero-vote live combinations have q_pool = NaN
    qp_thin = np.array([0.6, 0.4, np.nan, np.nan])
    po_thin = np.array([0.45, 0.35, 0.12, 0.08])
    rids_thin = np.array(["R1", "R1", "R1", "R1"])
    bl_half = ee.blend_single_winner_probs(qp_thin, po_thin, rids_thin, alpha=0.5)
    bl_zero = ee.blend_single_winner_probs(qp_thin, po_thin, rids_thin, alpha=0.0)
    assert np.isclose(bl_half.sum(), 1.0, atol=1e-12)
    assert np.isclose(bl_half[:2].sum(), 0.80, atol=1e-12)
    np.testing.assert_allclose(bl_zero, po_thin, atol=1e-12)

    # Single floor-clamped 1.1 combination disqualifies the race
    fl_df = pd.DataFrame(
        {
            "race_id": ["R_OK", "R_OK", "R_FL", "R_FL"],
            "odds_d": [1.5, 3.2, 1.1, 4.8],
            "is_jump": [False, False, False, False],
        }
    )
    np.testing.assert_array_equal(ee._eligible_race_mask(fl_df), [True, True, False, False])


def test_score_study_spa_stepm_and_runner_governance(tmp_path: Path) -> None:
    """End-to-end synthetic `score_study` + `run_study`: SpecNotFrozen, SPA & StepM snooping tests,
    strict unfrozen upstream rejection, D21-clean spec, and `_failed_records` family_size parity."""
    data = _synth_exotics_data()
    spec = eer.study_spec(
        quarters=("2021Q2", "2021Q3", "2021Q4"),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1345},
    )
    assert spec["pl_ordering_ref"]["ordering"] == "chosen"

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(ee.SpecNotFrozen):
        ee.score_study(data, spec=spec, registry=reg, git_sha="deadbeef")

    # Failed attempt first -> then scored run on same registry must keep family_size == 96
    def _boom(_spec):
        raise RuntimeError("exotic load failure")

    with pytest.raises(RuntimeError, match="exotic load failure"):
        eer.run_study(out_dir=tmp_path / "out", registry=reg, spec=spec, load=_boom)
    failed = [r for r in reg.records() if r.family_id == ee.FAMILY_ID]
    assert len(failed) == 96
    assert all("leaderboard" in r.params for r in failed)

    outcome = eer.run_study(
        out_dir=tmp_path / "out",
        registry=reg,
        spec=spec,
        load=lambda _s: data,
    )
    assert outcome.report_path.is_file()
    assert reg.family_size(ee.FAMILY_ID) == 96
    scored = [r for r in reg.records() if r.family_id == ee.FAMILY_ID and r.status == "scored"]
    assert len(scored) == 96

    # Leaderboard contract: all 96 variants parse cleanly with kind="model" and n_meetings
    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == ee.FAMILY_ID]
    assert len(lb_rows) == 96
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )

    # Jump races in burn-in must not contaminate flat-race OOF pool depth or blend alpha
    data_with_jump = {d: {p: df.copy() for p, df in by_p.items()} for d, by_p in data.items()}
    jump_rows = data_with_jump["BET"][ee.FORECAST].iloc[:20].copy()
    jump_rows["race_id"] = "jra:2021-04-10:NAK:99"
    jump_rows["is_jump"] = True
    jump_rows["pool_yen"] = 100_000.0
    data_with_jump["BET"][ee.FORECAST] = pd.concat(
        [data_with_jump["BET"][ee.FORECAST], jump_rows], ignore_index=True
    )
    reg_j = Registry(tmp_path / "reg_j.jsonl", holdout_log=tmp_path / "holdout_j.jsonl")
    eer.run_study(
        out_dir=tmp_path / "out_j", registry=reg_j, spec=spec, load=lambda _s: data_with_jump
    )
    stem = f"{ee.FAMILY_ID}-{outcome.spec_hash[:16]}"
    d_base = pd.read_parquet(tmp_path / "out" / "exacta-exotics" / f"{stem}-depths.parquet")
    d_jump = pd.read_parquet(tmp_path / "out_j" / "exacta-exotics" / f"{stem}-depths.parquet")
    pd.testing.assert_frame_equal(d_base, d_jump)

    # Unfrozen upstream must fail closed (no mtime/glob fallback)
    m_root = tmp_path / "models" / "gbm_softmax"
    p_dir = m_root / "BET" / "japan-gbm-blend-pl-v1-1111111111111111"
    n_dir = m_root / "BET" / "japan-gbm-blend-pl-v1-ffffffffffffffff"
    for d in (p_dir, n_dir):
        d.mkdir(parents=True)
    os.utime(p_dir, (1_700_000_000, 1_700_000_000))
    os.utime(n_dir, (1_800_000_000, 1_800_000_000))
    reg_empty = Registry(tmp_path / "empty.jsonl", holdout_log=tmp_path / "h_empty.jsonl")
    with pytest.raises(FileNotFoundError, match="not frozen"):
        eer._resolve_ordering_base("BET", m_root, "japan-gbm-blend-pl-v1", registry=reg_empty)


def test_tn_exotic_loader_skips_holdout_row_groups_and_keeps_zero_vote_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D14 & H3: holdout-day row groups are skipped via Parquet footer statistics without reading
    a single byte, same-minute higher-seq scratches are recorded, and zero-vote T-3 combinations
    keep their closing LAST-ODDS price."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path))
    tn_dir = tmp_path / "processed" / "teamnave" / "teamnave_odds" / "UMATAN"
    tn_dir.mkdir(parents=True)
    pq_path = tn_dir / "2024.parquet"

    dev_day = date(2024, 5, 4)
    hold_day = date(2024, 5, 5)
    post_ts = datetime(2024, 5, 4, 6, 30, tzinfo=timezone.utc)
    t_snap = datetime(2024, 5, 4, 6, 20, tzinfo=timezone.utc)  # T-10m -> avail at T-8m30s

    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("race_date", pa.date32()),
            ("kind", pa.string()),
            ("seq", pa.int32()),
            ("stamp_label", pa.string()),
            ("stamp_utc", pa.timestamp("us", tz="UTC")),
            ("combination", pa.string()),
            ("odds", pa.float64()),
            ("odds_hi", pa.float64()),
            ("scratched", pa.bool_()),
            ("is_holdout_day", pa.bool_()),
        ]
    )
    rg_dev = pa.Table.from_pydict(
        {
            "race_id": ["jra:2024-05-04:TOK:11"] * 7,
            "race_date": [dev_day] * 7,
            "kind": ["UMATAN"] * 7,
            "seq": [1, 1, 1, 2, 3, 3, 3],
            "stamp_label": ["202405041520"] * 4 + ["LAST-ODDS"] * 3,
            "stamp_utc": [t_snap] * 4 + [None] * 3,
            "combination": ["1,2", "2,1", "1,3", "1,3", "1,2", "2,1", "1,3"],
            # seq=1: "2,1" has 0 votes (odds=None); seq=2 (same min): "1,3" scratches
            "odds": [3.5, None, 12.0, None, 3.2, 18.4, None],
            "odds_hi": [None] * 7,
            "scratched": [False, False, False, True, False, False, True],
            "is_holdout_day": [False] * 7,
        },
        schema=schema,
    )
    rg_hold = pa.Table.from_pydict(
        {
            "race_id": ["jra:2024-05-05:TOK:11"],
            "race_date": [hold_day],
            "kind": ["UMATAN"],
            "seq": [1],
            "stamp_label": ["202405051520"],
            "stamp_utc": [datetime(2024, 5, 5, 6, 20, tzinfo=timezone.utc)],
            "combination": ["1,2"],
            "odds": [2.5],
            "odds_hi": [None],
            "scratched": [False],
            "is_holdout_day": [False],  # even if build flag were stale, call-time check blocks it
        },
        schema=schema,
    )
    with pq.ParquetWriter(pq_path, schema) as writer:
        writer.write_table(rg_dev)
        writer.write_table(rg_hold)

    monkeypatch.setattr(eer, "is_holdout_day", lambda _c, d: d == hold_day)
    read_rgs: list[int] = []
    orig_pf = pq.ParquetFile

    class _SpyParquetFile:
        def __init__(self, path: Path) -> None:
            self._pf = orig_pf(path)
            self.schema_arrow = self._pf.schema_arrow
            self.metadata = self._pf.metadata
            self.num_row_groups = self._pf.num_row_groups

        def read_row_group(self, i: int, columns: list[str] | None = None) -> pa.Table:
            read_rgs.append(i)
            return self._pf.read_row_group(i, columns=columns)

    monkeypatch.setattr(eer.pq, "ParquetFile", _SpyParquetFile)
    lag = BoardLag(lag_s=90, post_close_min=3)
    yb = eer._load_tn_exotic_boards_year(
        ee.FORECAST,
        2024,
        {"jra:2024-05-04:TOK:11": pd.Timestamp(post_ts)},
        dev_days={dev_day, hold_day},
        decisions=("T-3",),
        lag=lag,
    )
    # Row group 1 (holdout day) was NEVER opened in either Pass 1 or Pass 2
    assert 1 not in read_rgs
    assert read_rgs == [0, 0]
    assert "jra:2024-05-04:TOK:11" in yb.picked_races["T-3"]
    # "1,3" scratched at seq=2 in the same minute -> excluded from priced_d & in scratched_d
    assert set(yb.priced_d["T-3"]["combination"]) == {"1,2"}
    assert set(yb.scratched_d["T-3"]["combination"]) == {"1,3"}
    # Zero-vote "2,1" at T-3 still has its closing LAST-ODDS price in final_odds
    assert set(yb.final_odds["combination"]) == {"1,2", "2,1"}
