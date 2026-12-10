"""Tests for #1364: Conviction tiers, sub-regime OOF gating, and within-pool Sigma_race dutching."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import subregime_dutching as sd
from horsetrack.countries.japan.studies import subregime_dutching_run as sdr


def _synth_subregime_inputs(
    *,
    quarters: tuple[str, ...] = ("2021Q4", "2022Q1", "2022Q2"),
    races_per_quarter: int = 12,
    seed: int = 1364,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Synthetic `{decision: raw_candidates}` and `{decision: runner_ordering_cards}`."""
    rng = np.random.default_rng(seed)
    prev_q = {"2021Q4": "2021Q3", "2022Q1": "2021Q4", "2022Q2": "2022Q1"}
    cand_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}
    ord_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}

    classes = ("DEBUT", "MAIDEN", "MAIDEN", "C1", "G2")
    surfaces = ("turf", "dirt")

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        tq = prev_q[q]
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 5 % 80))
            venue = "TOK" if r % 2 == 0 else "NAK"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            rc = classes[r % len(classes)]
            surf = surfaces[(r // 2) % 2]
            if rc == "DEBUT":
                deb_share = 1.0
            elif rc == "MAIDEN" and r % 3 == 1:
                deb_share = 0.25
            else:
                deb_share = 0.0
            sub_reg = sd.classify_sub_regime(rc, surf, deb_share)
            c_tier = (
                "newcomer_maiden"
                if rc in ("DEBUT", "MAIDEN")
                else ("open_graded" if rc == "G2" else "allowance_conditions")
            )

            n_run = 9
            u_true = np.array([1.3, 0.9, 0.8, 0.2, -0.1, -0.4, -0.7, -0.9, -1.1], dtype=float)
            p_true = np.exp(u_true - u_true.max())
            p_true /= p_true.sum()
            top3 = rng.choice(n_run, size=3, replace=False, p=p_true)
            fin = np.full(n_run, 6, dtype=int)
            fin[top3[0]], fin[top3[1]], fin[top3[2]] = 1, 2, 3
            brks = [1, 2, 3, 4, 5, 6, 7, 8, 8]

            for dec in ("T-3", "BET"):
                for i in range(n_run):
                    ord_rows[dec].append(
                        {
                            "race_id": race_id,
                            "horse_id": f"jra:{race_id}:h{i + 1}",
                            "horse_no": i + 1,
                            "bracket": brks[i],
                            "u": float(u_true[i]),
                            "gamma_2": 0.82,
                            "gamma_3": 0.69,
                        }
                    )

                # Two WIN overlays (h2, h3), one WAKU (2,3), one PLACE (h2), one QUINELLA (2,3)
                is_mdn_qn_drag = c_tier == "newcomer_maiden"
                specs = [
                    (
                        "WIN",
                        f"jra:{race_id}:h2",
                        f"jra:{race_id}:h2",
                        bool(fin[1] == 1),
                        6.4,
                        3.6,
                        1.13,
                        1.15,
                        0.45,
                        -0.02 if dec == "T-3" else 0.02,
                        220_000_000.0,
                    ),
                    (
                        "WIN",
                        f"jra:{race_id}:h3",
                        f"jra:{race_id}:h3",
                        bool(fin[2] == 1),
                        7.2,
                        3.9,
                        1.11,
                        0.95,
                        0.38,
                        -0.015 if dec == "T-3" else 0.015,
                        220_000_000.0,
                    ),
                    (
                        "BRACKET_QUINELLA",
                        "2,3",
                        f"jra:{race_id}:h2|jra:{race_id}:h3",
                        bool({brks[top3[0]], brks[top3[1]]} == {2, 3}),
                        8.5,
                        4.8,
                        1.12,
                        1.05,
                        0.40,
                        -0.02 if dec == "T-3" else 0.02,
                        14_000_000.0,
                    ),
                    (
                        "PLACE",
                        f"jra:{race_id}:h2",
                        f"jra:{race_id}:h2",
                        bool(fin[1] <= 3),
                        2.2,
                        1.8,
                        1.09,
                        0.80,
                        0.30,
                        0.02,
                        180_000_000.0,
                    ),
                    (
                        "QUINELLA",
                        "2,3",
                        f"jra:{race_id}:h2|jra:{race_id}:h3",
                        False if is_mdn_qn_drag else bool({top3[0], top3[1]} == {1, 2}),
                        9.5,
                        5.8,
                        1.08,
                        -0.35 if r % 4 == 0 else 0.70,
                        -0.10 if r % 4 == 0 else 0.25,
                        0.02,
                        65_000_000.0,
                    ),
                ]
                for (
                    pool,
                    tk,
                    h_ids,
                    hit,
                    o_d,
                    sd_t,
                    ev_c,
                    c_dml,
                    ag_sc,
                    d_lnq,
                    v_pool,
                ) in specs:
                    cand_rows[dec].append(
                        {
                            "race_id": race_id,
                            "race_date": pd.Timestamp(r_date),
                            "quarter": q,
                            "train_end_quarter": tq,
                            "meeting_id": meeting_id,
                            "class_tier": c_tier,
                            "surface": surf,
                            "sub_regime": sub_reg,
                            "pool": pool,
                            "ticket_key": tk,
                            "horse_ids": h_ids,
                            "q_pool_d": 0.14,
                            "odds_eff_d": o_d,
                            "v_hat_pool": v_pool,
                            "pool_yen": v_pool * 1.1,
                            "ev_raw": ev_c + 0.03,
                            "ev_cal": ev_c,
                            "sd_ticket": sd_t,
                            "conf_dml": c_dml,
                            "agree_score": ag_sc,
                            "delta_ln_q": d_lnq,
                            "hit": hit,
                            "dividend": float(np.floor(o_d * 100.0 / 10.0) * 10.0)
                            if hit
                            else np.nan,
                            "starter": True,
                            "refunded": False,
                            "is_jump": False,
                            "floor_bound": False,
                        }
                    )

    return (
        {d: pd.DataFrame(rows) for d, rows in cand_rows.items()},
        {d: pd.DataFrame(rows) for d, rows in ord_rows.items()},
    )


def test_subregime_classifier_and_prior_quarter_oof_invariance() -> None:
    """#1364 test 1: Fine sub-regime classifier separates DEBUT, MAIDEN with debuts, experienced
    MAIDEN, C1, and G2 by surface, and `enrich_candidates_oof` is strictly invariant on `< k`
    when test-quarter (`>= k`) outcomes are altered."""
    assert sd.classify_sub_regime("DEBUT", "turf", 1.0) == "newcomer_0start:turf"
    assert sd.classify_sub_regime("新馬", "ダート", 1.0) == "newcomer_0start:dirt"
    assert sd.classify_sub_regime("MAIDEN", "dirt", 0.15) == "maiden_high_debut:dirt"
    assert sd.classify_sub_regime("MAIDEN", "turf", 0.0) == "maiden_experienced:turf"
    assert sd.classify_sub_regime("C1", "turf", 0.0) == "allowance_conditions:turf"
    assert sd.classify_sub_regime("G1", "turf", 0.0) == "open_graded:turf"

    cands, _ = _synth_subregime_inputs()
    qs = ("2021Q4", "2022Q1", "2022Q2")
    enr_orig = sd.enrich_candidates_oof(cands["BET"], decision="BET", quarters=qs)

    # Wildly mutate 2022Q2 outcomes: 2021Q4 and 2022Q1 enriched columns must be byte-identical
    mut = cands["BET"].copy()
    q2_mask = mut["quarter"] == "2022Q2"
    mut.loc[q2_mask, "hit"] = True
    mut.loc[q2_mask, "dividend"] = 9500.0
    enr_mut = sd.enrich_candidates_oof(mut, decision="BET", quarters=qs)

    early_orig = enr_orig[enr_orig["quarter"].isin(("2021Q4", "2022Q1"))].drop(
        columns=["hit", "dividend"], errors="ignore"
    )
    early_mut = enr_mut[enr_mut["quarter"].isin(("2021Q4", "2022Q1"))].drop(
        columns=["hit", "dividend"], errors="ignore"
    )
    pd.testing.assert_frame_equal(early_orig, early_mut)

    # Negative-DML rows always receive TIER_NEG_DML; positive-DML rows span low/medium/high
    assert set(enr_orig.loc[enr_orig["conf_dml"] <= 0.0, "conviction_tier"]) <= {sd.TIER_NEG_DML}
    assert set(enr_orig.loc[enr_orig["conf_dml"] > 0.0, "conviction_tier"]) <= {
        sd.TIER_LOW,
        sd.TIER_MEDIUM,
        sd.TIER_HIGH,
    }

    # Single-ticket prior dilution invariance: adding unpicked losing WAKU/WIN rows to a prior race
    # must never alter WAKU single-ticket dilution (`n_combinations == 1`) or WIN dividends.
    waku_one = cands["T-3"][
        (cands["T-3"]["pool"] == "BRACKET_QUINELLA") & cands["T-3"]["hit"]
    ].head(1)
    assert not waku_one.empty
    filler = waku_one.copy()
    filler["ticket_key"] = "7,8"
    filler["hit"] = False
    filler["dividend"] = np.nan
    s_alone = sd.settle_dutching_tickets(waku_one, stake=100.0, single_ticket_prior=True)
    s_with_unpicked = sd.settle_dutching_tickets(
        pd.concat([waku_one, filler, filler], ignore_index=True),
        stake=100.0,
        single_ticket_prior=True,
    )
    assert float(s_alone[0]) == float(s_with_unpicked[0])

    # Symmetric WIN dividend parity: dutching 2 WIN tickets in one race never double-floors the
    # winning runner's JRA dividend below its single-ticket payout.
    win_hit = cands["T-3"][(cands["T-3"]["pool"] == "WIN") & cands["T-3"]["hit"]].head(1)
    assert not win_hit.empty
    win_lose = win_hit.copy()
    win_lose["ticket_key"] = "jra:other_horse"
    win_lose["hit"] = False
    win_lose["dividend"] = np.nan
    pay_1 = sd.settle_dutching_tickets(win_hit, stake=100.0)
    pay_2 = sd.settle_dutching_tickets(
        pd.concat([win_hit, win_lose], ignore_index=True), stake=100.0
    )
    assert float(pay_2[0]) == float(pay_1[0])


def test_within_pool_win_dutching_negative_covariance_vs_max1() -> None:
    """#1364 test 2: Two mutually-exclusive WIN tickets in one race have negative payoff covariance
    (`cov_01 < 0`), allowing `dutch_win3_other1` and `dutch_all_up_to3` to dutch >= 2 WIN overlays
    while `max1_per_pool` selects at most 1 WIN ticket and `oof_proven_cells` drops <= 100 cells."""
    cands, ords = _synth_subregime_inputs()
    qs = ("2021Q4", "2022Q1", "2022Q2")
    enr = {d: sd.enrich_candidates_oof(df, decision=d, quarters=qs) for d, df in cands.items()}
    ord_lookup = cp.precompute_race_ordering_lookup(ords)

    sample_rid = str(enr["T-3"]["race_id"].iloc[0])
    win_pair = enr["T-3"][
        (enr["T-3"]["race_id"] == sample_rid) & (enr["T-3"]["pool"] == "WIN")
    ].reset_index(drop=True)
    assert len(win_pair) == 2
    card = ord_lookup["T-3"][sample_rid]
    cov, corr = cp.ticket_covariance_race(
        win_pair[["pool", "ticket_key", "sd_ticket"]],
        u=card.u,
        gammas=card.gammas,
        horse_ids=card.horse_ids,
        horse_nos=card.horse_nos,
        brackets=card.brackets,
        k_places=card.k_places,
    )
    assert float(cov[0, 1]) < 0.0
    assert float(corr[0, 1]) < 0.0

    sel_max1 = sd.route_subregime_dutching(
        enr,
        ord_lookup,
        cell_gate=sd.ALL_FLAT,
        pool_mode=sd.MAX1_PER_POOL,
        margin=0.03,
        scored_quarters=qs,
    )
    win_counts_max1 = sel_max1[sel_max1["pool"] == "WIN"].groupby("race_id").size()
    assert int(win_counts_max1.max()) == 1

    sel_dutch = sd.route_subregime_dutching(
        enr,
        ord_lookup,
        cell_gate=sd.ALL_FLAT,
        pool_mode=sd.DUTCH_WIN3_OTHER1,
        margin=0.03,
        scored_quarters=qs,
    )
    win_counts_dutch = sel_dutch[sel_dutch["pool"] == "WIN"].groupby("race_id").size()
    assert int(win_counts_dutch.max()) >= 2
    assert int(win_counts_dutch.max()) <= 3

    # oof_proven_cells drops cells whose cell_shrunk_ret_oof <= 100.0
    sel_proven = sd.route_subregime_dutching(
        enr,
        ord_lookup,
        cell_gate=sd.OOF_PROVEN_CELLS,
        pool_mode=sd.DUTCH_WIN3_OTHER1,
        margin=0.03,
        scored_quarters=qs,
    )
    assert not sel_proven.empty
    assert bool((sel_proven["cell_shrunk_ret_oof"].to_numpy(float) > 100.0).all())


def test_causal_two_pass_invariance_locked_pools_and_export_hygiene(tmp_path: Path) -> None:
    """#1364 test 3: Perturbing BET candidates or BET ordering cards never alters T-3 commitments,
    WIDE/TRIO/FORECAST fail closed, and exported parquets carry zero outcome columns."""
    cands, ords = _synth_subregime_inputs()
    qs = ("2021Q4", "2022Q1", "2022Q2")
    enr = {d: sd.enrich_candidates_oof(df, decision=d, quarters=qs) for d, df in cands.items()}
    ord_lookup = cp.precompute_race_ordering_lookup(ords)

    enr_pert = {"T-3": enr["T-3"].copy(), "BET": enr["BET"].copy()}
    enr_pert["BET"]["ev_post"] = 1.75
    enr_pert["BET"]["conf_dml"] = 4.0
    enr_pert["BET"]["cell_shrunk_ret_oof"] = 145.0
    ords_pert = {"T-3": ords["T-3"].copy(), "BET": ords["BET"].copy()}
    ords_pert["BET"]["u"] = -ords_pert["BET"]["u"] + 2.5
    ord_lookup_pert = cp.precompute_race_ordering_lookup(ords_pert)

    for p_mode in sd.POOL_MODES:
        orig = sd.route_subregime_dutching(
            enr,
            ord_lookup,
            cell_gate=sd.OOF_PROVEN_CELLS,
            pool_mode=p_mode,
            margin=0.03,
            scored_quarters=qs,
        )
        pert = sd.route_subregime_dutching(
            enr_pert,
            ord_lookup_pert,
            cell_gate=sd.OOF_PROVEN_CELLS,
            pool_mode=p_mode,
            margin=0.03,
            scored_quarters=qs,
        )
        t3_orig = orig[orig["pass_horizon"] == "T-3"].reset_index(drop=True)
        t3_pert = pert[pert["pass_horizon"] == "T-3"].reset_index(drop=True)
        assert not t3_orig.empty
        pd.testing.assert_frame_equal(t3_orig, t3_pert)

    for banned in ("WIDE", "TRIO", "FORECAST"):
        bad = {"T-3": enr["T-3"].copy(), "BET": enr["BET"].copy()}
        bad["BET"].loc[bad["BET"].index[0], "pool"] = banned
        with pytest.raises(ValueError, match="locked pools"):
            sd.route_subregime_dutching(
                bad,
                ord_lookup,
                cell_gate=sd.ALL_FLAT,
                pool_mode=sd.MAX1_PER_POOL,
                margin=0.03,
                scored_quarters=qs,
            )

    written = sd.export_enriched_oof(
        enr,
        quarters=qs,
        export_root=tmp_path / "export",
        stem="japan-subregime-dutching-v1-test",
    )
    assert len(written) == 2 * len(qs)
    sample_df = pd.read_parquet(written[0])
    assert tuple(sample_df.columns) == sd.EXPORT_COLUMNS
    forbidden = {"hit", "dividend", "received", "starter", "refunded", "pool_yen", "finish_pos"}
    assert forbidden.isdisjoint(set(sample_df.columns))
    cp.mr.verify_causal_inputs(sample_df)

    repo_inside = Path(sd.__file__).resolve().parent / "_forbidden_export"
    with pytest.raises(paths.DataDirInsideRepo):
        sd.export_enriched_oof(
            enr,
            quarters=qs,
            export_root=repo_inside,
            stem="japan-subregime-dutching-v1-test",
        )


def test_score_study_spa_stepm_leaderboard_and_ci_no_datadir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1364 test 4: SpecNotFrozen, SPA/StepM across all 12 rules, failed-to-scored family_size ==
    12 parity, leaderboard contract, and CI-safe execution with HORSETRACK_DATA_DIR unset."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands, ords = _synth_subregime_inputs()
    spec = sdr.study_spec(
        quarters=("2021Q4", "2022Q1", "2022Q2"),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1364},
    )
    assert set(spec["pools"]) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(sd.SpecNotFrozen):
        sd.score_study(cands, ords, spec=spec, registry=reg, git_sha="deadbeef")

    def _fail(_s):
        raise RuntimeError("subregime load error")

    with pytest.raises(RuntimeError, match="subregime load error"):
        sdr.run_study(out_dir=tmp_path / "out", registry=reg, spec=spec, load=_fail)
    assert reg.family_size(sd.FAMILY_ID) == 12

    outcome = sdr.run_study(
        out_dir=tmp_path / "out",
        registry=reg,
        spec=spec,
        load=lambda _s: (cands, ords),
    )
    assert outcome.report_path.is_file()
    assert outcome.export_root.is_dir()
    assert reg.family_size(sd.FAMILY_ID) == 12

    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == sd.FAMILY_ID]
    assert len(lb_rows) == 12
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )
