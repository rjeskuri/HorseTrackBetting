"""Tests for #1370: Continuous 2D odds-band and fine-regime Empirical-Bayes EV meta-calibrator."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app as cli_app
from horsetrack.core import env, paths
from horsetrack.core.eval import leaderboard
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.studies import multipool_router as mr
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc
from horsetrack.countries.japan.studies import regime_meta_calibrator_run as rmcr

FORBIDDEN_OUTCOME_COLUMNS = frozenset(
    {
        "hit",
        "dividend",
        "received",
        "starter",
        "refunded",
        "pool_yen",
        "finish_pos",
        "final_odds",
        "ln_q_final",
        "won",
    }
)

_PREV_Q = {
    "2021Q3": "2021Q2",
    "2021Q4": "2021Q3",
    "2022Q1": "2021Q4",
    "2022Q2": "2022Q1",
}


def _make_row(
    *,
    race_id: str,
    race_date: pd.Timestamp,
    quarter: str,
    meeting_id: str,
    pool: str,
    ticket_key: str,
    horse_ids: str,
    odds_eff_d: float,
    ev_raw: float,
    hit: bool,
    dividend: float | None = None,
    conf_dml: float = 0.85,
    sub_regime: str = "allowance_conditions:turf",
    fine_class: str = "C1",
    weight_type: str = "set",
    is_filly_only: float = 0.0,
    rno_band: str = "R05_R08",
    venue_tier: str = "major4",
    field_band: str = "mid_12_14",
    flow_align: float = 0.02,
    agree_score: float = 0.35,
    payout_rate_race: float | None = None,
    intraday_draw_ae: float = 1.0,
    intraday_front_ae: float = 1.0,
    kappa_pair_oof: float = 0.0,
    sigma_drift: float = 0.04,
    v_hat_pool: float = 180_000_000.0,
    pool_yen: float = 200_000_000.0,
) -> dict[str, Any]:
    rate = (
        float(payout_rate_race)
        if payout_rate_race is not None
        else (0.80 if pool in ("WIN", "PLACE") else 0.775)
    )
    q_d = float(np.clip(rate / max(odds_eff_d, 1.1), 1e-4, 0.95))
    p_est = float(np.clip(ev_raw / max(odds_eff_d, 1.1), 1e-4, 0.95))
    sd_t = float(np.sqrt(max(p_est * (1.0 - p_est), 1e-4)) * odds_eff_d)
    div_val = (
        float(dividend)
        if dividend is not None
        else (float(np.floor(odds_eff_d * 100.0 / 10.0) * 10.0) if hit else np.nan)
    )
    return {
        "race_id": race_id,
        "race_date": race_date,
        "quarter": quarter,
        "train_end_quarter": _PREV_Q[quarter],
        "meeting_id": meeting_id,
        "pool": pool,
        "ticket_key": ticket_key,
        "horse_ids": horse_ids,
        "q_pool_d": q_d,
        "odds_eff_d": float(odds_eff_d),
        "v_hat_pool": float(v_hat_pool),
        "ev_raw": float(ev_raw),
        "sd_ticket": sd_t,
        "conf_dml": float(conf_dml),
        "sub_regime": sub_regime,
        "fine_class": fine_class,
        "weight_type": weight_type,
        "is_filly_only": float(is_filly_only),
        "rno_band": rno_band,
        "venue_tier": venue_tier,
        "field_band": field_band,
        "flow_align": float(flow_align),
        "agree_score": float(agree_score),
        "payout_rate_race": rate,
        "intraday_draw_ae": float(intraday_draw_ae),
        "intraday_front_ae": float(intraday_front_ae),
        "kappa_pair_oof": float(kappa_pair_oof),
        "sigma_drift": float(sigma_drift),
        "pool_yen": float(pool_yen),
        "hit": bool(hit),
        "dividend": div_val,
        "starter": True,
        "refunded": False,
        "is_jump": False,
        "floor_bound": False,
    }


def _synth_win_rescue_frame() -> pd.DataFrame:
    """Synthetic `WIN` frame where `< 6x` overlays have smooth rising positive true return (~1.16
    at EV_raw=1.10 to ~1.36 at EV_raw=1.30), while `>= 30x` longshots flood upper EV_raw bins with
    0.40 realized return so 1D step-PAV crushes `< 6x` below 1.03."""
    rows: list[dict[str, Any]] = []
    seq = 0

    for q in ("2021Q3", "2021Q4"):
        start = pd.Period(q, freq="Q").start_time.date()
        # < 6x WIN overlays (odds=4.0, dividend=400): exact stratified returns rising with EV_raw
        lt6_specs = (
            (0.80, 50, 10),  # 10/50 * 4.0 = 0.80
            (0.95, 50, 12),  # 12/50 * 4.0 = 0.96
            (1.10, 50, 15),  # 15/50 * 4.0 = 1.20
            (1.20, 50, 16),  # 16/50 * 4.0 = 1.28
            (1.30, 50, 17),  # 17/50 * 4.0 = 1.36
            (1.45, 50, 18),  # 18/50 * 4.0 = 1.44
        )
        for ev_val, n_rows, n_hits in lt6_specs:
            for i in range(n_rows):
                seq += 1
                day = start + timedelta(days=seq % 75)
                rid = f"jra:{day.isoformat()}:TOK:{seq:04d}"
                rows.append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=f"{day.isoformat()}:TOK",
                        pool="WIN",
                        ticket_key=f"h_{seq}",
                        horse_ids=f"h_{seq}",
                        odds_eff_d=4.0,
                        ev_raw=ev_val,
                        hit=(i < n_hits),
                        dividend=400.0 if i < n_hits else np.nan,
                    )
                )

        # 6_15x WIN (odds=10.0, dividend=1000)
        for ev_val, n_rows, n_hits in ((0.85, 40, 3), (1.05, 40, 4), (1.25, 40, 5)):
            for i in range(n_rows):
                seq += 1
                day = start + timedelta(days=seq % 75)
                rid = f"jra:{day.isoformat()}:KYO:{seq:04d}"
                rows.append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=f"{day.isoformat()}:KYO",
                        pool="WIN",
                        ticket_key=f"h_{seq}",
                        horse_ids=f"h_{seq}",
                        odds_eff_d=10.0,
                        ev_raw=ev_val,
                        hit=(i < n_hits),
                        dividend=1000.0 if i < n_hits else np.nan,
                    )
                )

        # 15_30x WIN (odds=20.0, dividend=2000)
        for ev_val, n_rows, n_hits in ((0.90, 40, 1), (1.15, 40, 2)):
            for i in range(n_rows):
                seq += 1
                day = start + timedelta(days=seq % 75)
                rid = f"jra:{day.isoformat()}:NAK:{seq:04d}"
                rows.append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=f"{day.isoformat()}:NAK",
                        pool="WIN",
                        ticket_key=f"h_{seq}",
                        horse_ids=f"h_{seq}",
                        odds_eff_d=20.0,
                        ev_raw=ev_val,
                        hit=(i < n_hits),
                        dividend=2000.0 if i < n_hits else np.nan,
                    )
                )

        # >= 30x WIN longshots (odds=40.0, dividend=4000): 2/200 hits -> 0.40 realized return
        for ev_val in (1.05, 1.15, 1.25, 1.35, 1.45):
            for i in range(200):
                seq += 1
                day = start + timedelta(days=seq % 75)
                rid = f"jra:{day.isoformat()}:HSN:{seq:04d}"
                rows.append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=f"{day.isoformat()}:HSN",
                        pool="WIN",
                        ticket_key=f"h_{seq}",
                        horse_ids=f"h_{seq}",
                        odds_eff_d=40.0,
                        ev_raw=ev_val,
                        hit=(i < 2),
                        dividend=4000.0 if i < 2 else np.nan,
                    )
                )

    # Test quarter 2022Q1 probe rows
    q_te = "2022Q1"
    te_day = pd.Timestamp("2022-01-15")
    for ev_probe in (0.85, 1.00, 1.10, 1.20, 1.30, 1.45):
        rows.append(
            _make_row(
                race_id=f"probe:lt6x:{ev_probe:.2f}",
                race_date=te_day,
                quarter=q_te,
                meeting_id="2022-01-15:TOK",
                pool="WIN",
                ticket_key=f"probe_lt6x_{ev_probe:.2f}",
                horse_ids=f"probe_lt6x_{ev_probe:.2f}",
                odds_eff_d=4.0,
                ev_raw=ev_probe,
                hit=False,
            )
        )
    for ev_probe in (1.10, 1.25, 1.40):
        rows.append(
            _make_row(
                race_id=f"probe:ge30x:{ev_probe:.2f}",
                race_date=te_day,
                quarter=q_te,
                meeting_id="2022-01-15:TOK",
                pool="WIN",
                ticket_key=f"probe_ge30x_{ev_probe:.2f}",
                horse_ids=f"probe_ge30x_{ev_probe:.2f}",
                odds_eff_d=40.0,
                ev_raw=ev_probe,
                hit=False,
            )
        )
    for idx_b, o_val in enumerate((5.9, 6.0, 14.9, 15.0, 29.9, 30.0)):
        rows.append(
            _make_row(
                race_id=f"probe:band:{idx_b}",
                race_date=te_day,
                quarter=q_te,
                meeting_id="2022-01-15:TOK",
                pool="WIN",
                ticket_key=f"probe_band_{idx_b}",
                horse_ids=f"probe_band_{idx_b}",
                odds_eff_d=o_val,
                ev_raw=1.10,
                hit=False,
            )
        )
    return pd.DataFrame(rows)


def _synth_fine_regime_frame() -> pd.DataFrame:
    """Synthetic multi-quarter frame isolating fine-regime EB fixed effects (`handicap`, `G1_G3`,
    `is_filly_only`, `OP_L`, `R12`), sparse vs dense cell uncertainty, `sigma_drift` uncertainty,
    and strict `< k` causality."""
    rows: list[dict[str, Any]] = []
    seq = 0
    ev_cycle = (0.90, 1.05, 1.20)

    def _add_cell(
        q: str,
        n_rows: int,
        n_hits: int,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        nonlocal seq
        start = pd.Period(q, freq="Q").start_time.date()
        ov = overrides or {}
        for i in range(n_rows):
            seq += 1
            day = start + timedelta(days=seq % 75)
            rid = f"jra:{day.isoformat()}:TOK:{seq:04d}"
            ev_v = ev_cycle[i % len(ev_cycle)]
            sig_v = 0.02 + 0.06 * (i % 4)
            kwargs: dict[str, Any] = {
                "race_id": rid,
                "race_date": pd.Timestamp(day),
                "quarter": q,
                "meeting_id": f"{day.isoformat()}:TOK",
                "pool": "WIN",
                "ticket_key": f"h_{seq}",
                "horse_ids": f"h_{seq}",
                "odds_eff_d": 4.0,
                "ev_raw": ev_v,
                "hit": (i < n_hits),
                "dividend": 400.0 if i < n_hits else np.nan,
                "sigma_drift": sig_v,
            }
            kwargs.update(ov)
            rows.append(_make_row(**kwargs))

    for q in ("2021Q3", "2021Q4"):
        # Dense neutral cell (~1.04 realized return)
        _add_cell(q, 150, 39)
        # Bleeding Handicap cell (0.50 realized return)
        _add_cell(q, 80, 10, overrides={"weight_type": "handicap"})
        # Bleeding G1_G3 cell (0.55 realized return)
        _add_cell(q, 80, 11, overrides={"fine_class": "G1_G3", "sub_regime": "open_graded:turf"})
        # Lifted filly-only cell (1.30 realized return)
        _add_cell(q, 80, 26, overrides={"is_filly_only": 1.0})
        # Lifted OP_L cell (1.30 realized return)
        _add_cell(q, 80, 26, overrides={"fine_class": "OP_L", "sub_regime": "open_graded:turf"})
        # Lifted R12 cell (1.30 realized return)
        _add_cell(q, 80, 26, overrides={"rno_band": "R12"})
        # Sparse regime cell (only 2 rows per prior quarter = 4 total)
        _add_cell(
            q,
            2,
            1,
            overrides={
                "fine_class": "G2",
                "weight_type": "allowance",
                "rno_band": "R01_R04",
                "venue_tier": "chukyo",
                "field_band": "small_le11",
                "sub_regime": "open_graded:dirt",
            },
        )

    # Test quarter 2022Q1 probe rows at identical EV_raw=1.05 and odds_eff_d=4.0
    te_day = pd.Timestamp("2022-01-22")
    probes: list[tuple[str, dict[str, Any]]] = [
        ("neutral", {"sigma_drift": 0.02}),
        ("handicap", {"weight_type": "handicap", "sigma_drift": 0.02}),
        ("g1_g3", {"fine_class": "G1_G3", "sub_regime": "open_graded:turf", "sigma_drift": 0.02}),
        ("filly_only", {"is_filly_only": 1.0, "sigma_drift": 0.02}),
        ("op_l", {"fine_class": "OP_L", "sub_regime": "open_graded:turf", "sigma_drift": 0.02}),
        ("r12", {"rno_band": "R12", "sigma_drift": 0.02}),
        (
            "sparse",
            {
                "fine_class": "G2",
                "weight_type": "allowance",
                "rno_band": "R01_R04",
                "venue_tier": "chukyo",
                "field_band": "small_le11",
                "sub_regime": "open_graded:dirt",
                "sigma_drift": 0.02,
            },
        ),
        ("high_drift", {"sigma_drift": 0.35}),
    ]
    for name, ov in probes:
        kwargs = {
            "race_id": f"probe:{name}",
            "race_date": te_day,
            "quarter": "2022Q1",
            "meeting_id": "2022-01-22:TOK",
            "pool": "WIN",
            "ticket_key": f"probe_{name}",
            "horse_ids": f"probe_{name}",
            "odds_eff_d": 4.0,
            "ev_raw": 1.05,
            "hit": False,
        }
        kwargs.update(ov)
        rows.append(_make_row(**kwargs))

    # Future quarter 2022Q2 rows (for >= k causality perturbation test)
    _add_cell("2022Q2", 24, 6)
    return pd.DataFrame(rows)


def _synth_study_candidates(
    *,
    quarters: tuple[str, ...] = ("2021Q3", "2021Q4", "2022Q1"),
    races_per_quarter: int = 18,
    waku_pool_yen_q1: float = 500_000_000.0,
    seed: int = 1370,
) -> dict[str, pd.DataFrame]:
    """Synthetic multi-quarter `{T-3, BET}` candidates across all 4 locked pools with:
    - profitable `< 6x` and `6_15x` `WIN` overlays + polluted `>= 30x` `WIN` longshots
    - bleeding `handicap` and `G1_G3` cells
    - marginal overlays with elevated `sigma_drift` distinguishing `kappa_lcb` 0.0 vs 0.5 vs 1.0
    - negative `conf_dml` traps (must be blocked by `conf_dml > 0`)
    - winning `BRACKET_QUINELLA` tickets with configurable `pool_yen` for capacity-dilution checks.
    """
    rng = np.random.default_rng(seed)
    by_dec: dict[str, list[dict[str, Any]]] = {"T-3": [], "BET": []}

    for q in quarters:
        start = pd.Period(q, freq="Q").start_time.date()
        for r in range(races_per_quarter):
            day = start + timedelta(days=int(r * 4 % 76))
            venue = ("TOK", "KYO", "NAK", "HSN")[r % 4]
            rid = f"jra:{day.isoformat()}:{venue}:{r + 1:02d}"
            mid = f"{day.isoformat()}:{venue}"
            is_hcap = (r % 6) == 1
            is_g1g3 = (r % 6) == 2
            wt = "handicap" if is_hcap else ("allowance" if r % 5 == 0 else "set")
            fc = "G1_G3" if is_g1g3 else ("OP_L" if r % 6 == 3 else "C1")
            sr = "open_graded:turf" if fc in ("G1_G3", "OP_L") else "allowance_conditions:turf"
            is_fem = 1.0 if r % 4 == 0 else 0.0
            rno_b = "R12" if r % 6 == 4 else "R05_R08"
            ven_t = "major4"
            fld_b = "large_15_18" if r % 3 == 0 else "mid_12_14"

            for dec in ("T-3", "BET"):
                # 1. WIN < 6x overlay (neutral: 3.6/3 = 1.20; bleeds on handicap/G1_G3)
                win_lt6_hit = False if (is_hcap or is_g1g3) else (r % 3 == 0)
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="WIN",
                        ticket_key=f"h1_{r}",
                        horse_ids=f"jra:{rid}:h1",
                        odds_eff_d=3.6,
                        ev_raw=1.22 if not (is_hcap or is_g1g3) else 1.15,
                        hit=win_lt6_hit,
                        dividend=360.0 if win_lt6_hit else np.nan,
                        conf_dml=0.90,
                        sub_regime=sr,
                        fine_class=fc,
                        weight_type=wt,
                        is_filly_only=is_fem,
                        rno_band=rno_b,
                        venue_tier=ven_t,
                        field_band=fld_b,
                        sigma_drift=0.03,
                    )
                )
                # 2. Marginal WIN < 6x overlay with large sigma_drift (gated out as kappa rises)
                marg_hit = r % 4 == 1
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="WIN",
                        ticket_key=f"h2_{r}",
                        horse_ids=f"jra:{rid}:h2",
                        odds_eff_d=4.0,
                        ev_raw=1.04,
                        hit=marg_hit,
                        dividend=400.0 if marg_hit else np.nan,
                        conf_dml=0.55,
                        sub_regime="allowance_conditions:turf",
                        fine_class="C1",
                        weight_type="set",
                        sigma_drift=0.28,
                    )
                )
                # 3. WIN 6_15x overlay (odds=8.0, neutral hit on r%6==0 -> 8.0/6 = 1.33)
                win_mid_hit = False if (is_hcap or is_g1g3) else (r % 6 == 0)
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="WIN",
                        ticket_key=f"h3_{r}",
                        horse_ids=f"jra:{rid}:h3",
                        odds_eff_d=8.0,
                        ev_raw=1.18,
                        hit=win_mid_hit,
                        dividend=800.0 if win_mid_hit else np.nan,
                        conf_dml=0.75,
                        sub_regime=sr,
                        fine_class=fc,
                        weight_type=wt,
                        sigma_drift=0.05,
                    )
                )
                # 4. WIN negative-DML trap (high EV_raw, conf_dml < 0 -> must NEVER be selected)
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="WIN",
                        ticket_key=f"h_negdml_{r}",
                        horse_ids=f"jra:{rid}:h_negdml",
                        odds_eff_d=3.6,
                        ev_raw=1.35,
                        hit=False,
                        conf_dml=-0.60,
                        sigma_drift=0.02,
                    )
                )
                # 5. Polluting WIN >= 30x longshots (6 per race, 0%–2% hit rate -> crushes 1D PAV)
                for j in range(6):
                    ls_hit = (r == 0) and (j == 0)
                    by_dec[dec].append(
                        _make_row(
                            race_id=rid,
                            race_date=pd.Timestamp(day),
                            quarter=q,
                            meeting_id=mid,
                            pool="WIN",
                            ticket_key=f"h_ls_{r}_{j}",
                            horse_ids=f"jra:{rid}:h_ls_{j}",
                            odds_eff_d=42.0,
                            ev_raw=1.12 + 0.06 * j,
                            hit=ls_hit,
                            dividend=4200.0 if ls_hit else np.nan,
                            conf_dml=0.65,
                            sub_regime=sr,
                            fine_class=fc,
                            weight_type=wt,
                            sigma_drift=0.20,
                        )
                    )
                # 6. BRACKET_QUINELLA (WAKU) overlay with explicit pool_yen for ¥1,000 dilution
                waku_hit = False if (is_hcap or is_g1g3) else (r % 5 == 0)
                waku_py = waku_pool_yen_q1 if q == "2022Q1" else 14_000_000.0
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="BRACKET_QUINELLA",
                        ticket_key="1,2",
                        horse_ids=f"jra:{rid}:h1|jra:{rid}:h2",
                        odds_eff_d=6.4,
                        ev_raw=1.20,
                        hit=waku_hit,
                        dividend=640.0 if waku_hit else np.nan,
                        conf_dml=0.80,
                        sub_regime=sr,
                        fine_class=fc,
                        weight_type=wt,
                        payout_rate_race=0.80 if r % 9 == 0 else 0.775,
                        kappa_pair_oof=0.05,
                        sigma_drift=0.06,
                        v_hat_pool=12_000_000.0,
                        pool_yen=waku_py,
                    )
                )
                # 7. PLACE overlay (odds=2.2, hit on r%2==0 -> 1.10)
                pl_hit = r % 2 == 0
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="PLACE",
                        ticket_key=f"h1_{r}",
                        horse_ids=f"jra:{rid}:h1",
                        odds_eff_d=2.2,
                        ev_raw=1.14,
                        hit=pl_hit,
                        dividend=220.0 if pl_hit else np.nan,
                        conf_dml=0.70,
                        sub_regime=sr,
                        fine_class=fc,
                        weight_type=wt,
                        sigma_drift=0.03,
                        v_hat_pool=150_000_000.0,
                        pool_yen=160_000_000.0,
                    )
                )
                # 8. QUINELLA overlay (odds=8.5, hit on r%7==0 -> 1.21)
                qn_hit = False if (is_hcap or is_g1g3) else (r % 7 == 0)
                by_dec[dec].append(
                    _make_row(
                        race_id=rid,
                        race_date=pd.Timestamp(day),
                        quarter=q,
                        meeting_id=mid,
                        pool="QUINELLA",
                        ticket_key="1,2",
                        horse_ids=f"jra:{rid}:h1|jra:{rid}:h2",
                        odds_eff_d=8.5,
                        ev_raw=1.15 + float(rng.uniform(-0.02, 0.02)),
                        hit=qn_hit,
                        dividend=850.0 if qn_hit else np.nan,
                        conf_dml=0.65,
                        sub_regime=sr,
                        fine_class=fc,
                        weight_type=wt,
                        kappa_pair_oof=0.03,
                        sigma_drift=0.08,
                        v_hat_pool=60_000_000.0,
                        pool_yen=65_000_000.0,
                    )
                )

    return {dec: pd.DataFrame(rows) for dec, rows in by_dec.items()}


def test_win_rescue_and_continuous_2d_upper_tail_slope() -> None:
    """#1370 test 1: 1D step-PAV crushes `< 6x` `WIN` overlays below 1.03 when `>= 30x` longshots
    flood upper EV_raw bins, whereas all three 2D continuous architectures rescue `< 6x` `WIN`
    above 1.05 with strictly positive continuous upper-tail slope and shrink `>= 30x` below 1.0."""
    df = _synth_win_rescue_frame()
    qs = ("2021Q3", "2021Q4", "2022Q1")

    pav_out = rmc.fit_regime_meta_calibrator_oof(
        df, decision="T-3", quarters=qs, architecture="step_pav_1d_baseline"
    )
    pav_q1 = pav_out[pav_out["quarter"] == "2022Q1"].set_index("ticket_key")

    # Verify odds_band boundary classification on (5.9, 6.0, 14.9, 15.0, 29.9, 30.0)
    expected_bands = ("lt6x", "6_15x", "6_15x", "15_30x", "15_30x", "ge30x")
    got_bands = tuple(str(pav_q1.loc[f"probe_band_{i}", "odds_band"]) for i in range(6))
    assert got_bands == expected_bands

    # 1D step-PAV baseline crushes < 6x WIN overlays below 1.03 due to >= 30x longshot pollution
    for ev_lbl in ("1.10", "1.20", "1.30"):
        assert float(pav_q1.loc[f"probe_lt6x_{ev_lbl}", "ev_meta_post"]) < 1.03

    # Continuous 2D architectures rescue < 6x WIN > 1.05, keep positive upper-tail slope,
    # stay monotone across the EV_raw grid, and shrink >= 30x below 1.0
    ev_grid_labels = ("0.85", "1.00", "1.10", "1.20", "1.30", "1.45")
    for arch in ("cont_2d_odds", "cont_2d_fine_regime", "cont_2d_full_0ab"):
        out = rmc.fit_regime_meta_calibrator_oof(df, decision="T-3", quarters=qs, architecture=arch)
        q1 = out[out["quarter"] == "2022Q1"].set_index("ticket_key")

        grid_vals = np.array(
            [float(q1.loc[f"probe_lt6x_{lbl}", "ev_meta_post"]) for lbl in ev_grid_labels],
            dtype=float,
        )
        assert np.all(np.isfinite(grid_vals))
        assert np.all(np.diff(grid_vals) >= -1e-9), f"{arch} violated monotonicity: {grid_vals}"

        ev_110 = float(q1.loc["probe_lt6x_1.10", "ev_meta_post"])
        ev_130 = float(q1.loc["probe_lt6x_1.30", "ev_meta_post"])
        assert ev_110 > 1.05, f"{arch} failed to rescue < 6x WIN at EV_raw=1.10: {ev_110}"
        assert ev_130 > 1.05, f"{arch} failed to rescue < 6x WIN at EV_raw=1.30: {ev_130}"
        assert ev_130 > ev_110 + 0.01, (
            f"{arch} lost positive upper-tail slope: ev(1.30)={ev_130} <= ev(1.10)={ev_110}"
        )

        for ls_lbl in ("1.10", "1.25", "1.40"):
            ls_val = float(q1.loc[f"probe_ge30x_{ls_lbl}", "ev_meta_post"])
            assert ls_val < 1.0, f"{arch} failed to shrink >= 30x longshot below 1.0: {ls_val}"


def test_fine_regime_shrinkage_posterior_se_and_strict_prior_causality() -> None:
    """#1370 test 2: Fine-regime EB fixed effects shrink Handicap/G1_G3 below 1.0 and lift
    filly_only/OP_L/R12; analytical ridge posterior SE widens on sparse cells and larger
    sigma_drift; perturbing quarters >= k causes zero change in quarter k across all architectures.
    """
    df = _synth_fine_regime_frame()
    qs = ("2021Q3", "2021Q4", "2022Q1", "2022Q2")

    # Negative control: cont_2d_odds has no fine-regime fixed effects, so Handicap == neutral
    odds_only = rmc.fit_regime_meta_calibrator_oof(
        df, decision="T-3", quarters=qs, architecture="cont_2d_odds"
    )
    odds_q1 = odds_only[odds_only["quarter"] == "2022Q1"].set_index("ticket_key")
    assert float(odds_q1.loc["probe_handicap", "ev_meta_post"]) == pytest.approx(
        float(odds_q1.loc["probe_neutral", "ev_meta_post"]), abs=1e-12
    )

    # Fine-regime shrinkage + analytical posterior SE checks
    for arch in ("cont_2d_fine_regime", "cont_2d_full_0ab"):
        enr = rmc.fit_regime_meta_calibrator_oof(df, decision="T-3", quarters=qs, architecture=arch)
        q1 = enr[enr["quarter"] == "2022Q1"].set_index("ticket_key")

        neutral_ev = float(q1.loc["probe_neutral", "ev_meta_post"])
        hcap_ev = float(q1.loc["probe_handicap", "ev_meta_post"])
        g1g3_ev = float(q1.loc["probe_g1_g3", "ev_meta_post"])
        filly_ev = float(q1.loc["probe_filly_only", "ev_meta_post"])
        opl_ev = float(q1.loc["probe_op_l", "ev_meta_post"])
        r12_ev = float(q1.loc["probe_r12", "ev_meta_post"])

        assert hcap_ev < 1.0 and hcap_ev < neutral_ev
        assert g1g3_ev < 1.0 and g1g3_ev < neutral_ev
        assert filly_ev > neutral_ev
        assert opl_ev > neutral_ev
        assert r12_ev > neutral_ev

        # Analytical ridge posterior SE: strictly positive, finite, and wider on sparse cell
        se_vals = q1["se_meta_est"].to_numpy(dtype=float)
        assert np.all(np.isfinite(se_vals)) and np.all(se_vals > 0.0)
        se_dense = float(q1.loc["probe_neutral", "se_meta_est"])
        se_sparse = float(q1.loc["probe_sparse", "se_meta_est"])
        assert se_sparse > se_dense, (
            f"{arch} sparse SE ({se_sparse}) must strictly exceed dense SE ({se_dense})"
        )

        if arch == "cont_2d_full_0ab":
            se_high_drift = float(q1.loc["probe_high_drift", "se_meta_est"])
            assert se_high_drift > se_dense, (
                f"high sigma_drift SE ({se_high_drift}) must strictly exceed low-drift ({se_dense})"
            )

    # Strict < k causality across ALL 4 architectures: wildly perturbing outcomes in >= 2022Q1
    # must leave ev_meta_post and se_meta_est in 2022Q1 bit-identical
    df_pert = df.copy()
    future = df_pert["quarter"] >= "2022Q1"
    df_pert.loc[future, "hit"] = True
    df_pert.loc[future, "dividend"] = 99_990.0
    df_pert.loc[future, "pool_yen"] = 500_000.0
    df_pert.loc[future, "starter"] = False
    df_pert.loc[future, "refunded"] = True

    for arch in rmc.ARCHITECTURES:
        clean = rmc.fit_regime_meta_calibrator_oof(
            df, decision="T-3", quarters=qs, architecture=arch
        )
        pert = rmc.fit_regime_meta_calibrator_oof(
            df_pert, decision="T-3", quarters=qs, architecture=arch
        )
        m_clean = clean["quarter"] == "2022Q1"
        m_pert = pert["quarter"] == "2022Q1"
        np.testing.assert_array_equal(
            clean.loc[m_clean, "ev_meta_post"].to_numpy(dtype=float),
            pert.loc[m_pert, "ev_meta_post"].to_numpy(dtype=float),
        )
        np.testing.assert_array_equal(
            clean.loc[m_clean, "se_meta_est"].to_numpy(dtype=float),
            pert.loc[m_pert, "se_meta_est"].to_numpy(dtype=float),
        )


def test_locked_pools_causal_exports_and_repo_boundary_guards(tmp_path: Path) -> None:
    """#1370 test 3: Constants contract, locked 4-pool guard (WIDE/TRIO/FORECAST fail closed),
    zero-outcome causal parquet exports at `<export_root>/<decision>/<quarter>.parquet`, and
    `paths.DataDirInsideRepo` guard."""
    assert rmc.TICKET == 1370
    assert rmc.FAMILY_ID == "japan-regime-meta-calibrator-v1"
    assert rmc.HYPOTHESIS_ID == "E1370"
    assert rmc.LOCKED_POOLS == ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")
    assert rmc.ODDS_BANDS == ("lt6x", "6_15x", "15_30x", "ge30x")
    assert rmc.ARCHITECTURES == (
        "step_pav_1d_baseline",
        "cont_2d_odds",
        "cont_2d_fine_regime",
        "cont_2d_full_0ab",
    )
    assert rmc.DEFAULT_KAPPA_LCB == (0.0, 0.5, 1.0)
    assert FORBIDDEN_OUTCOME_COLUMNS.isdisjoint(set(rmc.EXPORT_COLUMNS))

    cands = _synth_study_candidates(races_per_quarter=8)
    qs = ("2021Q3", "2021Q4", "2022Q1")

    # Reject WIDE, TRIO, FORECAST with ValueError
    for banned in ("WIDE", "TRIO", "FORECAST"):
        bad_df = cands["BET"].copy()
        bad_df.loc[bad_df.index[0], "pool"] = banned
        with pytest.raises(ValueError, match="locked pools"):
            rmc.fit_regime_meta_calibrator_oof(
                bad_df, decision="BET", quarters=qs, architecture="cont_2d_full_0ab"
            )

    enriched = {
        dec: rmc.fit_regime_meta_calibrator_oof(
            cands[dec], decision=dec, quarters=qs, architecture="cont_2d_full_0ab"
        )
        for dec in ("T-3", "BET")
    }

    # export_enriched_oof also rejects banned pools
    bad_enr = {"T-3": enriched["T-3"].copy(), "BET": enriched["BET"].copy()}
    bad_enr["BET"].loc[bad_enr["BET"].index[0], "pool"] = "TRIO"
    with pytest.raises(ValueError, match="locked pools"):
        rmc.export_enriched_oof(
            bad_enr, quarters=("2021Q4", "2022Q1"), export_root=tmp_path / "bad_exp"
        )

    # Valid causal export outside repo
    exp_root = tmp_path / "ext_export"
    written = rmc.export_enriched_oof(enriched, quarters=("2021Q4", "2022Q1"), export_root=exp_root)
    assert len(written) == 4
    for dec in ("T-3", "BET"):
        for q in ("2021Q4", "2022Q1"):
            pq_path = exp_root / dec / f"{q}.parquet"
            assert pq_path.is_file()
            exp_df = pd.read_parquet(pq_path)
            assert tuple(exp_df.columns) == tuple(rmc.EXPORT_COLUMNS)
            assert FORBIDDEN_OUTCOME_COLUMNS.isdisjoint(set(exp_df.columns))
            mr.verify_causal_inputs(exp_df)

    # Refuse export paths inside the repository
    repo_inside = env.repo_root() / "_forbidden_export_1370"
    with pytest.raises(paths.DataDirInsideRepo):
        rmc.export_enriched_oof(enriched, quarters=("2021Q4", "2022Q1"), export_root=repo_inside)


def test_score_study_lcb_gate_dilution_diagnostics_run_study_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1370 test 4: SpecNotFrozen, unified LCB + conf_dml gate, ¥1,000 WAKU capacity dilution,
    WIN rescue & bleed-reduction diagnostics, SPA/StepM (FWER=0.05) across 12 variants,
    LicensedOutputInRepo guard, failed-to-scored family_size == 12 parity, reg.verify(),
    leaderboard rows, CLI registration, and CI-safe execution with HORSETRACK_DATA_DIR unset."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", "")
    cands_deep = _synth_study_candidates(waku_pool_yen_q1=500_000_000.0)
    spec = rmcr.study_spec(
        quarters=("2021Q3", "2021Q4", "2022Q1"),
        bootstrap={"n_boot": 60, "level": 0.95, "seed": 1370},
    )
    assert set(spec["pools"]) == set(rmc.LOCKED_POOLS)
    assert len(spec["variants"]) == 12
    assert spec["inference"]["family"]["stepm_fwer"] == pytest.approx(0.05)
    assert spec["scored_quarters"] == ["2021Q4", "2022Q1"]

    # 1. SpecNotFrozen before freeze_family
    reg_unfrozen = Registry(tmp_path / "unfrozen.jsonl", holdout_log=tmp_path / "h0.jsonl")
    with pytest.raises(rmc.SpecNotFrozen):
        rmc.score_study(cands_deep, spec=spec, registry=reg_unfrozen, git_sha="deadbeef")

    # 2. Direct score_study checks on a frozen registry
    reg_deep = Registry(tmp_path / "deep.jsonl", holdout_log=tmp_path / "h_deep.jsonl")
    reg_deep.freeze_family(rmc.FAMILY_ID, spec)
    res_deep = rmc.score_study(cands_deep, spec=spec, registry=reg_deep, git_sha="deadbeef")

    assert res_deep.variant_count == 12
    assert len(res_deep.returns) == 12
    assert res_deep.spa.family_size == 12
    assert res_deep.spa.n_rules == 12
    assert 0.0 <= float(res_deep.spa.pvalue) <= 1.0
    assert res_deep.stepm.family_size == 12
    assert isinstance(res_deep.stepm.superior, list)

    # Verify unified LCB gate (ev_meta_post - kappa * se_meta_est > 1.0 and conf_dml > 0)
    assert len(res_deep.selected_by_variant) == 12
    for row in res_deep.returns.itertuples(index=False):
        picked = res_deep.selected_by_variant[str(row.variant)]
        assert len(picked) == int(row.n_bets)
        if not picked.empty:
            assert set(picked["pool"].astype(str)).issubset(set(rmc.LOCKED_POOLS))
            assert bool((picked["conf_dml"].to_numpy(dtype=float) > 0.0).all())
            r_lcb = picked["ev_meta_post"].to_numpy(dtype=float) - float(row.kappa_lcb) * picked[
                "se_meta_est"
            ].to_numpy(dtype=float)
            assert bool((r_lcb > 1.0 - 1e-12).all())

    # Monotone bet counts across kappa_lcb (0.0 >= 0.5 >= 1.0), strictly tighter on full_0ab
    for arch in rmc.ARCHITECTURES:
        sub_a = res_deep.returns[res_deep.returns["architecture"] == arch].set_index("kappa_lcb")
        n0 = int(sub_a.loc[0.0, "n_bets"])
        n05 = int(sub_a.loc[0.5, "n_bets"])
        n1 = int(sub_a.loc[1.0, "n_bets"])
        assert n0 >= n05 >= n1
    full_sub = res_deep.returns[res_deep.returns["architecture"] == "cont_2d_full_0ab"].set_index(
        "kappa_lcb"
    )
    assert int(full_sub.loc[0.0, "n_bets"]) > int(full_sub.loc[1.0, "n_bets"])

    # WIN rescue diagnostics: cont_2d_full_0ab rescues WIN lt6x participation vs 1D PAV
    wr_diag = res_deep.win_rescue_diagnostics
    assert not wr_diag.empty
    assert {"lt6x", "6_15x"}.issubset(set(wr_diag["odds_band"].astype(str)))
    lt6_pav = wr_diag[
        (wr_diag["architecture"] == "step_pav_1d_baseline") & (wr_diag["odds_band"] == "lt6x")
    ]["n_bets"].sum()
    lt6_full = wr_diag[
        (wr_diag["architecture"] == "cont_2d_full_0ab") & (wr_diag["odds_band"] == "lt6x")
    ]["n_bets"].sum()
    assert int(lt6_full) > int(lt6_pav)

    # Bleed reduction diagnostics: covers ge30x, handicap, G1_G3 and reduces handicap/G1_G3 bets
    bl_diag = res_deep.bleed_reduction_diagnostics
    assert not bl_diag.empty
    assert {"ge30x", "handicap", "G1_G3"}.issubset(set(bl_diag["cell"].astype(str)))
    for cell_name in ("handicap", "G1_G3"):
        n_odds = int(
            bl_diag[(bl_diag["architecture"] == "cont_2d_odds") & (bl_diag["cell"] == cell_name)][
                "n_bets"
            ].sum()
        )
        n_full = int(
            bl_diag[
                (bl_diag["architecture"] == "cont_2d_full_0ab") & (bl_diag["cell"] == cell_name)
            ]["n_bets"].sum()
        )
        assert n_full < n_odds, (
            f"cont_2d_full_0ab ({n_full}) should cut {cell_name} bleed bets vs cont_2d_odds "
            f"({n_odds})"
        )

    # ¥1,000 capacity dilution on BRACKET_QUINELLA: thinner pool_yen in 2022Q1 yields identical
    # selected tickets (strict < k causality) and strictly lower realized return_per_100
    cands_thin = _synth_study_candidates(waku_pool_yen_q1=120_000.0)
    reg_thin = Registry(tmp_path / "thin.jsonl", holdout_log=tmp_path / "h_thin.jsonl")
    reg_thin.freeze_family(rmc.FAMILY_ID, spec)
    res_thin = rmc.score_study(cands_thin, spec=spec, registry=reg_thin, git_sha="deadbeef")

    deep_full0 = res_deep.returns[
        (res_deep.returns["architecture"] == "cont_2d_full_0ab")
        & (res_deep.returns["kappa_lcb"] == 0.0)
    ].iloc[0]
    thin_full0 = res_thin.returns[
        (res_thin.returns["architecture"] == "cont_2d_full_0ab")
        & (res_thin.returns["kappa_lcb"] == 0.0)
    ].iloc[0]
    assert int(deep_full0["n_bets"]) == int(thin_full0["n_bets"])
    assert float(thin_full0["return_per_100"]) < float(deep_full0["return_per_100"])

    # 3. End-to-end run_study: LicensedOutputInRepo guard, failed-to-scored parity, exports,
    # reg.verify(), and 12 valid leaderboard rows
    reg = Registry(tmp_path / "reg.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    with pytest.raises(LicensedOutputInRepo):
        rmcr.run_study(
            out_dir=env.repo_root() / "_illegal_report_1370",
            export_root=tmp_path / "exp_bad",
            registry=reg,
            spec=spec,
            load=lambda _s: cands_deep,
        )

    def _fail(_s: dict[str, Any]) -> dict[str, pd.DataFrame]:
        raise RuntimeError("meta-calibrator load error")

    with pytest.raises(RuntimeError, match="meta-calibrator load error"):
        rmcr.run_study(
            out_dir=tmp_path / "out",
            export_root=tmp_path / "exp",
            registry=reg,
            spec=spec,
            load=_fail,
        )
    assert reg.family_size(rmc.FAMILY_ID) == 12

    outcome = rmcr.run_study(
        out_dir=tmp_path / "out",
        export_root=tmp_path / "exp",
        registry=reg,
        spec=spec,
        load=lambda _s: cands_deep,
    )
    assert outcome.report_path.is_file()
    assert outcome.export_root.is_dir()
    reg.verify()
    assert reg.family_size(rmc.FAMILY_ID) == 12

    for dec in ("T-3", "BET"):
        for q in spec["scored_quarters"]:
            pq_path = outcome.export_root / dec / f"{q}.parquet"
            assert pq_path.is_file()
            exp_df = pd.read_parquet(pq_path)
            assert tuple(exp_df.columns) == tuple(rmc.EXPORT_COLUMNS)
            assert FORBIDDEN_OUTCOME_COLUMNS.isdisjoint(set(exp_df.columns))
            mr.verify_causal_inputs(exp_df)

    lb_rows = [r for r in leaderboard.rows_from_registry(reg) if r.family_id == rmc.FAMILY_ID]
    assert len(lb_rows) == 12
    assert all(r.note is None for r in lb_rows)
    assert all(r.kind == "model" for r in lb_rows)
    assert all(
        r.return_per_100 is None or (r.n_meetings is not None and r.n_meetings > 0) for r in lb_rows
    )

    # 4. CLI command registration
    cli_res = CliRunner().invoke(cli_app, ["japan", "regime-meta-calibrator", "--help"])
    assert cli_res.exit_code == 0


def test_dual_stage_0a_top3_and_pairs_loader_and_oof_pair_blend(tmp_path: Path) -> None:
    """Verify `_load_optional_dual_stage_signals` prefers `order_dual_stage_synergy-top3.parquet`
    over alphabetically earlier `blend_3fam-predictions.parquet`, aggregates pair `p_top2` for both
    `QUINELLA` and `BRACKET_QUINELLA`, and `_fit_pair_blend_alpha_oof` fits strictly on `< q`."""
    q_dir = (
        tmp_path
        / "dual_stage_order"
        / "T-3"
        / "japan-dual-stage-order-v1-ed09be2e8d7e1a79"
        / "2024Q2"
    )
    q_dir.mkdir(parents=True, exist_ok=True)
    rid = "jra:2024-04-06:TOK:01"
    # Alphabetically earlier file lacking `agree_score` / `intraday_*`
    pd.DataFrame(
        {
            "race_id": [rid, rid],
            "horse_id": ["h1", "h2"],
            "p": [0.10, 0.20],
            "f": [0.05, 0.15],
            "u": [0.1, 0.2],
        }
    ).to_parquet(q_dir / "blend_3fam-predictions.parquet", index=False)
    # Full 0a synergy top-3 export
    pd.DataFrame(
        {
            "race_id": [rid, rid],
            "horse_id": ["h1", "h2"],
            "u": [1.1, 0.7],
            "u_1": [1.2, 0.8],
            "u_2": [0.9, 0.6],
            "p_1": [0.42, 0.28],
            "p_top2": [0.68, 0.52],
            "p_top3": [0.81, 0.69],
            "agree_score": [0.35, 0.18],
            "intraday_draw_ae": [1.14, 0.92],
            "intraday_front_ae": [1.08, 0.96],
        }
    ).to_parquet(q_dir / "order_dual_stage_synergy-top3.parquet", index=False)
    pd.DataFrame(
        {
            "race_id": [rid],
            "horse_id_i": ["h1"],
            "horse_id_j": ["h2"],
            "horse_no_i": [2],
            "horse_no_j": [1],
            "p_top2": [0.24],
            "p_top3": [0.48],
            "psi_pair": [0.12],
        }
    ).to_parquet(q_dir / "order_dual_stage_synergy-pairs.parquet", index=False)

    runs_all = pd.DataFrame(
        {
            "race_id": [rid, rid],
            "horse_id": ["h1", "h2"],
            "horse_no": [2, 1],
            "bracket": [2, 1],
        }
    )
    u_map, p1_map, ag_map, draw_map, front_map, pair_p2_map = (
        rmcr._load_optional_dual_stage_signals(
            tmp_path, "T-3", ["2024Q2"], {rid}, runs_all=runs_all
        )
    )
    assert u_map[(rid, "h1")] == pytest.approx(1.2)
    assert p1_map[(rid, "h1")] == pytest.approx(0.42)
    assert ag_map[(rid, "h1")] == pytest.approx(0.35)
    assert draw_map[(rid, "h1")] == pytest.approx(1.14)
    assert front_map[(rid, "h1")] == pytest.approx(1.08)
    assert pair_p2_map[(rid, "QUINELLA", "1,2")] == pytest.approx(0.24)
    assert pair_p2_map[(rid, "BRACKET_QUINELLA", "1,2")] == pytest.approx(0.24)

    # Strict `< q` invariance of `_fit_pair_blend_alpha_oof`
    rows = []
    for qi, q_name in enumerate(("2024Q1", "2024Q2")):
        for ri in range(20):
            r_k = f"r_{qi}_{ri}"
            rows.append(
                {
                    "race_id": r_k,
                    "quarter": q_name,
                    "q_pool_d": 0.25,
                    "p_order_0a": 0.65,
                    "hit": True,
                    "starter": True,
                    "refunded": False,
                }
            )
            rows.append(
                {
                    "race_id": r_k,
                    "quarter": q_name,
                    "q_pool_d": 0.75,
                    "p_order_0a": 0.35,
                    "hit": False,
                    "starter": True,
                    "refunded": False,
                }
            )
    df_p1 = pd.DataFrame(rows)
    df_p2 = df_p1.copy()
    # Flip hits in test quarter 2024Q2: predictions on 2024Q2 must remain bit-identical
    q2_m = df_p2["quarter"] == "2024Q2"
    df_p2.loc[q2_m, "hit"] = ~df_p2.loc[q2_m, "hit"]
    b1 = rmcr._fit_pair_blend_alpha_oof(df_p1, ["2024Q1", "2024Q2"])
    b2 = rmcr._fit_pair_blend_alpha_oof(df_p2, ["2024Q1", "2024Q2"])
    np.testing.assert_allclose(b1[q2_m.to_numpy()], b2[q2_m.to_numpy()], rtol=0.0, atol=1e-12)
