"""Tests for #1360: Multi-pool combination & confidence-stacking router with exact Sigma_race."""

from __future__ import annotations

import itertools
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import combination_playbook as cp
from horsetrack.countries.japan.studies import combination_playbook_run as cpr


def _brute_force_top3_covariance(
    u: np.ndarray,
    gammas: tuple[float, float],
    horse_ids: list[str],
    horse_nos: np.ndarray,
    brackets: np.ndarray,
    k_places: int,
    tickets: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force enumeration over all N*(N-1)*(N-2) ordered top-3 permutations."""
    n = len(u)
    p1 = np.exp(u - u.max())
    p1 /= p1.sum()
    ln_p = np.log(p1)
    w2 = np.exp(gammas[0] * (ln_p - ln_p.max()))
    w3 = np.exp(gammas[1] * (ln_p - ln_p.max()))

    states: list[tuple[int, int, int]] = []
    probs: list[float] = []
    for i1, i2, i3 in itertools.permutations(range(n), 3):
        p_i1 = float(p1[i1])
        denom2 = float(sum(w2[j] for j in range(n) if j != i1))
        p_i2 = float(w2[i2]) / denom2
        denom3 = float(sum(w3[k] for k in range(n) if k not in (i1, i2)))
        p_i3 = float(w3[i3]) / denom3
        states.append((i1, i2, i3))
        probs.append(p_i1 * p_i2 * p_i3)
    pi = np.asarray(probs, dtype=float)
    assert np.isclose(pi.sum(), 1.0, atol=1e-12)

    hid_to_idx = {h: idx for idx, h in enumerate(horse_ids)}
    m = len(tickets)
    hit_mat = np.zeros((m, len(states)), dtype=float)
    for t_i, row in enumerate(tickets.itertuples(index=False)):
        pool = str(row.pool)
        t_key = str(row.ticket_key)
        for s_i, (i1, i2, i3) in enumerate(states):
            if pool == "WIN":
                hit_mat[t_i, s_i] = 1.0 if i1 == hid_to_idx[t_key] else 0.0
            elif pool == "PLACE":
                top_set = (i1, i2, i3) if k_places == 3 else (i1, i2)
                hit_mat[t_i, s_i] = 1.0 if hid_to_idx[t_key] in top_set else 0.0
            elif pool == "BRACKET_QUINELLA":
                b1, b2 = sorted(int(x) for x in t_key.split(","))
                sb = sorted((int(brackets[i1]), int(brackets[i2])))
                hit_mat[t_i, s_i] = 1.0 if (sb[0] == b1 and sb[1] == b2) else 0.0
            elif pool == "QUINELLA":
                h1, h2 = sorted(int(x) for x in t_key.split(","))
                sh = sorted((int(horse_nos[i1]), int(horse_nos[i2])))
                hit_mat[t_i, s_i] = 1.0 if (sh[0] == h1 and sh[1] == h2) else 0.0

    p_hit = hit_mat @ pi
    sd_arr = tickets["sd_ticket"].to_numpy(dtype=float)
    c_mult = np.where(
        (p_hit > 0.0) & (p_hit < 1.0),
        sd_arr / np.sqrt(np.maximum(p_hit * (1.0 - p_hit), 1e-18)),
        0.0,
    )
    pay_mat = hit_mat * c_mult[:, None]
    mean_pay = pay_mat @ pi
    centered = pay_mat - mean_pay[:, None]
    cov = (centered * pi[None, :]) @ centered.T
    d_sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = d_sd[:, None] * d_sd[None, :]
    corr = np.divide(cov, denom, out=np.eye(m), where=denom > 0.0)
    np.fill_diagonal(corr, 1.0)
    return cov, corr


def test_exact_sigma_race_psd_permutation_parity_and_horse_in_bracket_overlap() -> None:
    """#1360 test 1: Exact Sigma_race covariance matrix across WIN, PLACE, BRACKET_QUINELLA, and
    QUINELLA is PSD, matches brute-force top-3 permutation enumeration to 1e-12, and yields
    positive correlation when a WIN/PLACE horse sits inside a BRACKET_QUINELLA bracket."""
    u = np.array([1.1, 0.8, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4], dtype=float)
    gammas = (0.82, 0.68)
    hids = [f"jra:h{i + 1}" for i in range(9)]
    hnos = np.arange(1, 10, dtype=int)
    brks = np.array([1, 2, 3, 4, 5, 6, 7, 8, 8], dtype=int)

    tickets = pd.DataFrame(
        {
            "pool": ["WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA", "WIN"],
            # h8 is in bracket 8; h1 is in bracket 1; quinella 1,8 pairs h1 & h8
            "ticket_key": ["jra:h8", "jra:h8", "1,8", "1,8", "jra:h3"],
            "sd_ticket": [4.5, 1.9, 5.2, 6.0, 3.8],
        }
    )

    cov, corr = cp.ticket_covariance_race(
        tickets,
        u=u,
        gammas=gammas,
        horse_ids=hids,
        horse_nos=hnos,
        brackets=brks,
        k_places=3,
    )
    bf_cov, bf_corr = _brute_force_top3_covariance(
        u, gammas, hids, hnos, brks, k_places=3, tickets=tickets
    )

    np.testing.assert_allclose(cov, bf_cov, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(corr, bf_corr, rtol=0.0, atol=1e-12)

    # Symmetry & Positive Semi-Definiteness
    np.testing.assert_allclose(cov, cov.T, rtol=0.0, atol=1e-12)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(eigvals.min()) >= -1e-12

    # Horse h8 (bracket 8) WIN and PLACE both correlate positively with BRACKET_QUINELLA "1,8",
    # whereas WIN on h3 (bracket 3, disjoint from 1 and 8) correlates negatively with "1,8"
    assert float(corr[0, 2]) > 0.15  # WIN(h8) vs WAKU(1,8) > 0
    assert float(corr[1, 2]) > 0.15  # PLACE(h8) vs WAKU(1,8) > 0
    assert float(corr[2, 3]) > 0.40  # WAKU(1,8) vs QUINELLA(1,8) strongly positive
    assert float(corr[4, 2]) < 0.0  # WIN(h3) vs WAKU(1,8) mutually exclusive (< 0)


def _synth_playbook_inputs(
    *,
    quarters: tuple[str, ...] = ("2021Q4", "2022Q1"),
    races_per_quarter: int = 16,
    seed: int = 1360,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Synthetic `{decision: calibrated_candidates}` and `{decision: runner_ordering_cards}`."""
    rng = np.random.default_rng(seed)
    prev_q = {"2021Q4": "2021Q3", "2022Q1": "2021Q4"}
    cand_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}
    ord_rows: dict[str, list[dict]] = {"T-3": [], "BET": []}

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        tq = prev_q[q]
        for r in range(races_per_quarter):
            r_date = start + timedelta(days=int(r * 4 % 80))
            venue = "TOK" if r % 2 == 0 else "NAK"
            race_id = f"jra:{r_date.isoformat()}:{venue}:{r + 1:02d}"
            meeting_id = f"{r_date.isoformat()}:{venue}"

            n_run = 9
            u_true = rng.normal(0.0, 0.8, size=n_run)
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
                            "gamma_2": 0.81,
                            "gamma_3": 0.68,
                            "k_places": 3,
                        }
                    )

                # Candidate WIN on h1, PLACE on h2, WAKU on 1,2, QUINELLA on 1,2
                specs = [
                    (
                        "WIN",
                        f"jra:{race_id}:h1",
                        f"jra:{race_id}:h1",
                        bool(fin[0] == 1),
                        float(max(1.5, np.floor(0.80 / p_true[0] * 10) / 10)),
                        4.2,
                        1.14 if r % 2 == 0 else 1.01,
                        1.20,
                    ),
                    (
                        "BRACKET_QUINELLA",
                        "1,2",
                        f"jra:{race_id}:h1|jra:{race_id}:h2",
                        bool({brks[top3[0]], brks[top3[1]]} == {1, 2}),
                        6.8,
                        4.8,
                        1.15 if r % 3 != 2 else 1.02,
                        1.10,
                    ),
                    (
                        "PLACE",
                        f"jra:{race_id}:h3",
                        f"jra:{race_id}:h3",
                        bool(fin[2] <= 3),
                        2.1,
                        1.9,
                        1.13 if r % 2 == 0 else 1.06,
                        0.85,
                    ),
                    (
                        "QUINELLA",
                        "1,2",
                        f"jra:{race_id}:h1|jra:{race_id}:h2",
                        bool({top3[0], top3[1]} == {0, 1}),
                        7.5,
                        5.6,
                        1.10 if r % 4 == 0 else 0.96,
                        0.60,
                    ),
                ]
                for pool, tk, h_ids, hit, o_d, sd_t, ev_c, c_dml in specs:
                    cand_rows[dec].append(
                        {
                            "race_id": race_id,
                            "race_date": pd.Timestamp(r_date),
                            "quarter": q,
                            "train_end_quarter": tq,
                            "meeting_id": meeting_id,
                            "class_tier": "allowance_conditions",
                            "pool": pool,
                            "ticket_key": tk,
                            "horse_ids": h_ids,
                            "q_pool_d": 0.15,
                            "ev_raw": ev_c + 0.03,
                            "ev_cal": ev_c,
                            "sd_ticket": sd_t,
                            "conf_dml": c_dml,
                            "delta_ln_q": 0.01,
                            "pool_yen": 14_000_000.0 if pool == "BRACKET_QUINELLA" else np.nan,
                            "v_hat": 12_000_000.0 if pool == "BRACKET_QUINELLA" else np.nan,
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


def test_causal_two_pass_invariance_and_locked_pool_rejection() -> None:
    """#1360 test 2: Perturbing BET candidates or BET ordering cards never alters T-3 ticket
    commitments in any two-pass router, and WIDE/TRIO/FORECAST rows are rejected fail-closed."""
    cands, ords = _synth_playbook_inputs()
    cov_cache = cp.precompute_race_ordering_lookup(ords)

    # Perturb all BET EVs, conf_dml, and runner strengths u wildly
    cands_pert = {"T-3": cands["T-3"].copy(), "BET": cands["BET"].copy()}
    cands_pert["BET"]["ev_cal"] = 1.65
    cands_pert["BET"]["conf_dml"] = 4.5
    ords_pert = {"T-3": ords["T-3"].copy(), "BET": ords["BET"].copy()}
    ords_pert["BET"]["u"] = -ords_pert["BET"]["u"] + 3.0
    cov_cache_pert = cp.precompute_race_ordering_lookup(ords_pert)

    for mode in (cp.EITHER_OR_BEST1, cp.TWO_PASS_UNCORRELATED, cp.TWO_PASS_CONFIDENCE_STACK):
        sel_orig = cp.route_playbook_tickets(
            cands, cov_cache, mode=mode, margin=0.08, scored_quarters=("2021Q4", "2022Q1")
        )
        sel_pert = cp.route_playbook_tickets(
            cands_pert,
            cov_cache_pert,
            mode=mode,
            margin=0.08,
            scored_quarters=("2021Q4", "2022Q1"),
        )
        t3_orig = sel_orig[sel_orig["pass_horizon"] == "T-3"].reset_index(drop=True)
        t3_pert = sel_pert[sel_pert["pass_horizon"] == "T-3"].reset_index(drop=True)
        assert not t3_orig.empty
        pd.testing.assert_frame_equal(t3_orig, t3_pert)

    for banned in ("WIDE", "TRIO", "FORECAST"):
        bad = {"T-3": cands["T-3"].copy(), "BET": cands["BET"].copy()}
        bad["BET"].loc[bad["BET"].index[0], "pool"] = banned
        with pytest.raises(ValueError, match="locked pools"):
            cp.route_playbook_tickets(
                bad,
                cov_cache,
                mode=cp.TWO_PASS_CONFIDENCE_STACK,
                margin=0.04,
                scored_quarters=("2021Q4",),
            )


def test_confidence_stacking_multi_pool_combinations_vs_either_or_single() -> None:
    """#1360 test 3: `two_pass_confidence_stack` fires multi-pool combinations (`WIN +
    BRACKET_QUINELLA`, `PLACE + BRACKET_QUINELLA`, `WIN + PLACE + BRACKET_QUINELLA`) when
    candidates clear `EV_cal`, `conf_dml > 0`, and marginal covariance utility, while
    `either_or_best1` enforces `<= 1` ticket/race."""
    cands, ords = _synth_playbook_inputs()
    cov_cache = cp.precompute_race_ordering_lookup(ords)

    single = cp.route_playbook_tickets(
        cands,
        cov_cache,
        mode=cp.EITHER_OR_BEST1,
        margin=0.04,
        scored_quarters=("2021Q4", "2022Q1"),
    )
    assert int(single.groupby("race_id").size().max()) == 1

    stacked = cp.route_playbook_tickets(
        cands,
        cov_cache,
        mode=cp.TWO_PASS_CONFIDENCE_STACK,
        margin=0.04,
        scored_quarters=("2021Q4", "2022Q1"),
    )
    per_race_counts = stacked.groupby("race_id").size()
    assert int(per_race_counts.max()) >= 2
    assert int(per_race_counts.max()) <= 3

    combos = {
        "+".join(sorted(grp["pool"].astype(str).tolist())) for _, grp in stacked.groupby("race_id")
    }
    assert any("+" in c and "BRACKET_QUINELLA" in c for c in combos)


def test_score_study_spa_stepm_leaderboard_and_runner_governance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1360 test 4: SpecNotFrozen, SPA/StepM across all 12 compact combination rules,
    combination_mix breakdown, leaderboard BLOCK_FIELDS + n_meetings contract, failed-to-scored
    family_size == 12 parity, and CI-safe execution with HORSETRACK_DATA_DIR unset."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands, ords = _synth_playbook_inputs()
    spec = cpr.study_spec(
        quarters=("2021Q4", "2022Q1"),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1360},
    )
    assert set(spec["pools"]) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}

    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(cp.SpecNotFrozen):
        cp.score_study(cands, ords, spec=spec, registry=reg, git_sha="deadbeef")

    def _fail(_s):
        raise RuntimeError("playbook load error")

    with pytest.raises(RuntimeError, match="playbook load error"):
        cpr.run_study(out_dir=tmp_path / "out", registry=reg, spec=spec, load=_fail)
    assert reg.family_size(cp.FAMILY_ID) == 12

    outcome = cpr.run_study(
        out_dir=tmp_path / "out",
        registry=reg,
        spec=spec,
        load=lambda _s: (cands, ords),
    )
    assert outcome.report_path.is_file()
    assert outcome.live_spec_path.is_file()
    assert reg.family_size(cp.FAMILY_ID) == 12

    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == cp.FAMILY_ID]
    assert len(lb_rows) == 12
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )

    # Verify _write_live_bundle writes PAV calibrators, inherits base files, and refuses repo paths
    prior_b = tmp_path / "models" / "live" / "2026-11-30" / "BET"
    prior_b.mkdir(parents=True, exist_ok=True)
    (prior_b / "win_meta.json").write_text('{"ok": true}\n', encoding="utf-8")
    b_dir = cpr._write_live_bundle(
        base_models=tmp_path / "models",
        live_spec={
            "pools": list(cp.LOCKED_POOLS),
            "recommended": {"mode": cp.TWO_PASS_CONFIDENCE_STACK},
        },
        candidates_by_decision=cands,
        git_sha="deadbeef",
    )
    assert (b_dir / "manifest.json").is_file()
    assert (b_dir / "BET" / "ev_calibrators.json").is_file()
    assert (b_dir / "BET" / "win_meta.json").is_file()

    repo_inside = Path(cp.__file__).resolve().parent / "_forbidden_bundle"
    with pytest.raises(paths.DataDirInsideRepo):
        cpr._write_live_bundle(
            base_models=repo_inside,
            live_spec={"pools": list(cp.LOCKED_POOLS)},
            candidates_by_decision=cands,
            git_sha="deadbeef",
        )
