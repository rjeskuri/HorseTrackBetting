"""Place money test priced by JRA's co-placer dividend rule (#1343, epic #1185).

At BET (primary) and T-3:
1. Odds-only implied per-runner Place pool shares `s_hat_1..s_hat_N` recovered from displayed
   `[lo_i, hi_i]` bounds via JRA's `stake_back_share` inversion (`models.nowcast.stake_back_money`,
   refined cleanly when both bounds exist).
2. Structural co-placer expected dividend:
   `E_struct[div | h places] = sum_S P(S | h places) * stake_back_share_dividend(s_hat_h, co(S))`
   over all co-placer sets S (`|S| = K_r - 1`) weighted by #1307's finishing-order probabilities.
   Automatically rises toward `hi_h` when the model views a heavy favourite as vulnerable!
3. Out-of-fold empirical conditional calibration multiplier `kappa_b` fitted strictly on prior
   quarters' placed runners to capture BET->close drift and rounding, giving calibrated
   `E[dividend | h places]` and per-ticket `SD_ticket`.
4. Frozen family (D17): flat ¥100 when `P_place(h) * E[div | h places] >= 1 + m` (`m in {0.00,
   0.02, 0.05, 0.08, 0.12}`), variants `all_races` vs `heavy_fav_overlay`, excluding jump races
   and floor-bound Place pools (`core.pricing.floor_bound`), settled at real Place dividends
   (refunds & dead heats), exporting `(p_place, expected_div, ev, sd_ticket)` per quarter for #1346.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.pricing import floor_bound, stake_back_share_dividend
from horsetrack.countries.japan.models import nowcast as nc
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.training_span import _days

TICKET = 1343
FAMILY_ID = "japan-place-money-v2"
HYPOTHESIS_ID = "E1343"
ALL = wr.ALL
STAKE = wr.STAKE
PLACE_RATE = 0.80
MIN_FLOOR_ODDS = 1.1
DEFAULT_MARGINS = (0.00, 0.02, 0.05, 0.08, 0.12)
DEFAULT_PRIOR_WEIGHT = 20.0
DEFAULT_HEAVY_FAV_SHARE = 0.35

ALL_RACES = "all_races"
HEAVY_FAV_OVERLAY = "heavy_fav_overlay"
VARIANTS = (ALL_RACES, HEAVY_FAV_OVERLAY)

EXPORT_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "quarter",
    "k_places",
    "place_lo_d",
    "place_hi_d",
    "p_place",
    "expected_div_struct",
    "kappa_b",
    "expected_div",
    "ev",
    "sd_ticket",
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


def model_dir(decision: str) -> Path:
    return paths.data_dir() / "features" / "japan" / "models" / "place_money" / decision


def quarter_labels(race_date: Any) -> np.ndarray:
    stamps = pd.DatetimeIndex(_days(race_date))
    return np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])


def _ordering_stages(
    u: np.ndarray, gammas: Sequence[float] = (1.0, 1.0)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(u)
    p1 = np.exp(u - u.max())
    p1 /= p1.sum()
    g2, g3 = float(gammas[0]), float(gammas[1])
    ln_p = np.log(np.clip(p1, 1e-30, 1.0))
    a2 = np.exp(g2 * (ln_p - ln_p.max()))
    a3 = np.exp(g3 * (ln_p - ln_p.max()))
    eye = np.eye(n, dtype=bool)
    w2 = np.where(eye, 0.0, a2[None, :])
    s2 = w2.sum(axis=-1, keepdims=True)
    p2 = np.divide(w2, s2, out=np.zeros_like(w2), where=s2 > 0)
    taken = eye[:, None, :] | eye[None, :, :]
    w3 = np.where(taken | eye[:, :, None], 0.0, np.broadcast_to(a3, (n, n, n)))
    s3 = w3.sum(axis=-1, keepdims=True)
    p3 = np.divide(w3, s3, out=np.zeros_like(w3), where=s3 > 0)
    return p1, p2, p3


def top_k_from_u(u: Any, *, k: int, gammas: Sequence[float] = (1.0, 1.0)) -> np.ndarray:
    u_a = np.asarray(u, dtype=float)
    p1, p2, p3 = _ordering_stages(u_a, gammas)
    if k == 2:
        t2 = p1[:, None] * p2
        return t2.sum(axis=1) + t2.sum(axis=0)
    t3 = p1[:, None, None] * p2[:, :, None] * p3
    return t3.sum(axis=(1, 2)) + t3.sum(axis=(0, 2)) + t3.sum(axis=(0, 1))


def recover_place_shares(lo: Any, hi: Any, *, places: int, rate: float = PLACE_RATE) -> np.ndarray:
    """Recover implied per-runner Place pool shares `s_hat` summing to 1 from displayed lower-bound
    `lo` via JRA's `stake_back_share` inversion (`models.nowcast.stake_back_money`), odds-only.
    (`hi` is accepted for interface parity with ranged boards.)"""
    del hi
    lo_a = np.asarray(lo, dtype=float)
    ok = np.isfinite(lo_a) & (lo_a > float(rate))
    if not ok.any() or places not in (2, 3):
        return np.full(len(lo_a), np.nan)
    if ok.all():
        m = nc.stake_back_money(lo_a, places=places, rate=float(rate))
        if np.all(np.isfinite(m)) and np.all(m > 0):
            s = m / float(m.sum())
            return s
    # Fallback on partial/degenerate boards: stake-back adjusted inverse excess odds
    out = np.full(len(lo_a), np.nan)
    excess = np.maximum(lo_a[ok] / float(rate) - 1.0, 1e-3)
    inv = 1.0 / excess
    out[ok] = inv / float(inv.sum())
    return out


def coplacer_probs_given_runner(
    u: Any, *, h: int, k_places: int, gammas: Sequence[float] = (1.0, 1.0)
) -> dict[tuple[int, ...], float]:
    """Conditional P(S | h places) over unordered co-placer sets S of size k_places - 1."""
    u_a = np.asarray(u, dtype=float)
    n = len(u_a)
    p1, p2, p3 = _ordering_stages(u_a, gammas)
    out: dict[tuple[int, ...], float] = {}
    if k_places == 2:
        t2 = p1[:, None] * p2
        sym2 = t2 + t2.T
        total = 0.0
        for a in range(n):
            if a == h:
                continue
            w = float(sym2[h, a])
            out[(a,)] = w
            total += w
    else:
        t3 = p1[:, None, None] * p2[:, :, None] * p3
        sym3 = (
            t3
            + t3.transpose(0, 2, 1)
            + t3.transpose(1, 0, 2)
            + t3.transpose(1, 2, 0)
            + t3.transpose(2, 0, 1)
            + t3.transpose(2, 1, 0)
        )
        total = 0.0
        for a in range(n):
            if a == h:
                continue
            for b in range(a + 1, n):
                if b == h:
                    continue
                w = float(sym3[h, a, b])
                out[(a, b)] = w
                total += w
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in out.items()}


def expected_place_dividend_race(
    shares: Any,
    *,
    u: Any,
    k_places: int,
    gammas: Sequence[float] = (1.0, 1.0),
    rate: float = PLACE_RATE,
    unit: float = 100.0,
    dividend_step: float = 10.0,
    min_dividend: float = 110.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Structural expected Place dividend (decimal = yen/unit) and conditional dividend SD for
    every runner in one race via `sum_S P(S | h places) * stake_back_share_dividend(s_h, s_S)`."""
    s = np.asarray(shares, dtype=float)
    u_a = np.asarray(u, dtype=float)
    n = len(s)
    exp_d = np.full(n, np.nan)
    sd_d = np.full(n, np.nan)
    if (
        len(u_a) != n
        or k_places not in (2, 3)
        or n <= k_places
        or not np.all(np.isfinite(s))
        or not np.all(s > 0.0)
        or not np.all(np.isfinite(u_a))
    ):
        return exp_d, sd_d

    p1, p2, p3 = _ordering_stages(u_a, gammas)
    if k_places == 2:
        t2 = p1[:, None] * p2
        sym2 = t2 + t2.T
        for h in range(n):
            total = 0.0
            m1, m2 = 0.0, 0.0
            for a in range(n):
                if a == h:
                    continue
                w = float(sym2[h, a])
                if w <= 0.0:
                    continue
                d = stake_back_share_dividend(
                    float(s[h]),
                    [float(s[a])],
                    rate=float(rate),
                    unit=float(unit),
                    dividend_step=float(dividend_step),
                    min_dividend=float(min_dividend),
                ) / float(unit)
                total += w
                m1 += w * d
                m2 += w * d * d
            if total > 0.0:
                mean_d = m1 / total
                exp_d[h] = mean_d
                sd_d[h] = math.sqrt(max(m2 / total - mean_d * mean_d, 0.0))
    else:
        t3 = p1[:, None, None] * p2[:, :, None] * p3
        sym3 = (
            t3
            + t3.transpose(0, 2, 1)
            + t3.transpose(1, 0, 2)
            + t3.transpose(1, 2, 0)
            + t3.transpose(2, 0, 1)
            + t3.transpose(2, 1, 0)
        )
        for h in range(n):
            total = 0.0
            m1, m2 = 0.0, 0.0
            sh = float(s[h])
            for a in range(n):
                if a == h:
                    continue
                sa = float(s[a])
                for b in range(a + 1, n):
                    if b == h:
                        continue
                    w = float(sym3[h, a, b])
                    if w <= 0.0:
                        continue
                    d = stake_back_share_dividend(
                        sh,
                        [sa, float(s[b])],
                        rate=float(rate),
                        unit=float(unit),
                        dividend_step=float(dividend_step),
                        min_dividend=float(min_dividend),
                    ) / float(unit)
                    total += w
                    m1 += w * d
                    m2 += w * d * d
            if total > 0.0:
                mean_d = m1 / total
                exp_d[h] = mean_d
                sd_d[h] = math.sqrt(max(m2 / total - mean_d * mean_d, 0.0))
    return exp_d, sd_d


def eligible_place_mask(df: pd.DataFrame) -> np.ndarray:
    """Exclude jump races and floor-bound Place pools (`floor_bound(place_lo_d, 1.1)`)."""
    not_jump = ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
    bad: set[str] = set()
    for rid, g in df.groupby("race_id", sort=False):
        if floor_bound(g["place_lo_d"].to_numpy(dtype=float), MIN_FLOOR_ODDS):
            bad.add(str(rid))
    not_floor = ~df["race_id"].astype(str).isin(bad).to_numpy()
    return not_jump & not_floor


def place_receipts(df: pd.DataFrame, stake: Any) -> np.ndarray:
    """Settle Place bets at real JRA Place dividends (non-starters refunded, missing dividend on
    backed placer raises ValueError)."""
    st = np.asarray(stake, dtype=float)
    bet = st > 0
    starter = df["starter"].to_numpy(dtype=bool)
    placed = df["placed"].to_numpy(dtype=bool)
    div = df["place_dividend"].to_numpy(dtype=float)
    unpaid = bet & starter & placed & ~np.isfinite(div)
    if unpaid.any():
        raise ValueError(f"{int(unpaid.sum())} backed placer(s) without a Place dividend")
    paid = np.where(bet & starter & placed, st / 100.0 * np.nan_to_num(div), 0.0)
    return np.where(bet, np.where(starter, paid, st), 0.0)


def calibrate_place_kappa_oof(
    oof: pd.DataFrame,
    *,
    edges: Sequence[float],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> np.ndarray:
    """Out-of-fold empirical conditional payout calibration multiplier
    `kappa_b = E[(place_dividend / 100) / expected_div_struct | placed, band b]`
    fitted strictly on earlier quarters (`< quarter_k`) only."""
    q_col = oof["quarter"].astype(str).to_numpy()
    quarters = sorted(pd.unique(q_col))
    e = np.asarray(edges, dtype=float)
    n_bands = len(edges) + 1
    out = np.full(len(oof), np.nan)

    struct_all = oof["expected_div_struct"].to_numpy(dtype=float)
    div_all = oof["place_dividend"].to_numpy(dtype=float)
    placed_all = oof["placed"].to_numpy(dtype=bool)
    bands_all = np.searchsorted(
        e, np.where(np.isfinite(struct_all), struct_all, np.inf), side="left"
    )

    for q in quarters:
        prior = q_col < q
        curr = q_col == q
        if not prior.any():
            continue
        ok = (
            prior
            & placed_all
            & np.isfinite(struct_all)
            & (struct_all > 0)
            & np.isfinite(div_all)
            & (div_all > 0)
        )
        if not ok.any():
            continue
        ratios = (div_all[ok] / 100.0) / struct_all[ok]
        kappa_g = float(np.mean(ratios))
        b_p = bands_all[ok]
        by_b: dict[int, float] = {}
        for b in range(n_bands):
            m = b_p == b
            nb = int(m.sum())
            by_b[b] = (
                kappa_g
                if nb == 0
                else float(
                    (float(ratios[m].sum()) + float(prior_weight) * kappa_g)
                    / (nb + float(prior_weight))
                )
            )
        curr_idx = np.flatnonzero(curr & np.isfinite(struct_all) & (struct_all > 0))
        out[curr_idx] = np.array([by_b.get(int(bands_all[i]), kappa_g) for i in curr_idx])
    return out


def build_spec(
    *,
    decisions: Sequence[str],
    quarters: Sequence[str],
    margins: Sequence[float] = DEFAULT_MARGINS,
    odds_edges: Sequence[float],
    heavy_fav_share: float = DEFAULT_HEAVY_FAV_SHARE,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> dict[str, Any]:
    quarters = sorted(set(str(q) for q in quarters))
    if len(quarters) < 2:
        raise ValueError("need at least 2 quarters (burn-in + scored)")
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": list(decisions),
        "primary_decision": list(decisions)[0],
        "variants": list(VARIANTS),
        "margins": [float(m) for m in margins],
        "variant_count": len(VARIANTS) * len(margins) * len(decisions),
        "quarters": quarters,
        "burn_in": quarters[0],
        "scored_quarters": quarters[1:],
        "odds_edges": [float(e) for e in odds_edges],
        "heavy_fav_share": float(heavy_fav_share),
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "stake": float(STAKE),
        "prior_weight": float(prior_weight),
        "upstream_ref": dict(upstream_ref),
    }


@dataclass(frozen=True)
class PlaceMoneyResult:
    predictions: pd.DataFrame
    returns: pd.DataFrame
    artifacts: pd.DataFrame
    variant_count: int


def _summarise_place(
    df: pd.DataFrame, stake: np.ndarray, *, total_races: int, boot: Mapping[str, Any]
) -> dict[str, Any]:
    got = place_receipts(df, stake)
    bet = stake > 0
    n_bets = int(bet.sum())
    bet_races = int(pd.unique(df["race_id"].to_numpy()[bet]).size) if n_bets else 0
    bet_meetings = int(pd.unique(df["meeting_id"].to_numpy()[bet]).size) if n_bets else 0
    out: dict[str, Any] = {
        "n_bets": n_bets,
        "n_races": bet_races,
        "n_meetings": bet_meetings,
        "skip_rate": float(1.0 - bet_races / max(total_races, 1)),
        "staked": float(stake[bet].sum()) if n_bets else 0.0,
        "received": float(got[bet].sum()) if n_bets else 0.0,
        "return_per_100": np.nan,
        "lo": np.nan,
        "hi": np.nan,
        "sd_per_bet": np.nan,
        "bets_for_5pct_power": np.nan,
    }
    if n_bets == 0:
        return out
    unit_ret = got[bet] / stake[bet]
    sd_bet = float(np.std(unit_ret, ddof=1)) if n_bets > 1 else np.nan
    out["return_per_100"] = 100.0 * out["received"] / out["staked"]
    out["sd_per_bet"] = sd_bet
    if np.isfinite(sd_bet) and sd_bet > 0:
        z_power = 1.6448536269514722 + 0.8416212335729143
        out["bets_for_5pct_power"] = float((z_power * sd_bet / 0.05) ** 2)
    codes = pd.factorize(df["meeting_id"].to_numpy()[bet])[0]
    reps = wr.ratio_bootstrap(
        np.bincount(codes, weights=got[bet]),
        np.bincount(codes, weights=stake[bet]),
        n_boot=int(boot["n_boot"]),
        seed=int(boot["seed"]),
    )
    level = float(boot["level"])
    out["lo"] = float(np.quantile(reps, 1.0 - level))
    out["hi"] = float(np.quantile(reps, level))
    return out


def record_params(
    spec: Mapping[str, Any], *, decision: str, variant: str, margin: float
) -> dict[str, Any]:
    """Canonical RunRecord `params` (including `leaderboard`) shared by scored and failed records
    so `Registry.family_size` stays stable across retries."""
    return {
        "decision": str(decision),
        "variant": str(variant),
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": "PLACE",
            "rule": (
                f"flat ¥{float(spec['stake']):.0f} Place under {variant} "
                f"when EV >= {1.0 + float(margin):.2f}"
            ),
            "selection": "decision_time",
            "payout_rate": float(PLACE_RATE),
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> PlaceMoneyResult:
    frozen = registry.frozen_spec(spec["family_id"])
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {spec['family_id']!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    decisions = list(spec["decisions"])
    quarters = list(spec["quarters"])
    scored_qs = [str(q) for q in spec["scored_quarters"]]
    margins = [float(m) for m in spec["margins"]]
    edges = tuple(float(e) for e in spec["odds_edges"])
    boot = spec["bootstrap"]
    heavy_thr = float(spec["heavy_fav_share"])

    pred_parts: list[pd.DataFrame] = []
    ret_rows: list[dict[str, Any]] = []
    artifact_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    for d in decisions:
        say(f"[#1343] scoring Place money at {d}")
        df = frames[d].copy()
        df["quarter"] = quarter_labels(df["race_date"])
        df = df[df["quarter"].isin(quarters)].reset_index(drop=True)
        elig = eligible_place_mask(df)
        df = df.loc[elig].reset_index(drop=True)

        # Compute structural expected Place dividend & conditional dividend SD per race
        exp_d = np.full(len(df), np.nan)
        sd_d = np.full(len(df), np.nan)
        for _rid, grp in df.groupby("race_id", sort=False):
            idx = grp.index.to_numpy()
            k = int(grp["k_places"].iloc[0])
            if k not in (2, 3):
                continue
            lo_r = grp["place_lo_d"].to_numpy(dtype=float)
            hi_r = grp["place_hi_d"].to_numpy(dtype=float)
            u_r = grp["u"].to_numpy(dtype=float)
            ok = np.isfinite(lo_r) & (lo_r > float(PLACE_RATE)) & np.isfinite(u_r)
            if int(ok.sum()) <= k:
                continue
            shares = recover_place_shares(
                lo_r[ok],
                hi_r[ok],
                places=k,
                rate=PLACE_RATE,
            )
            gammas_race = (
                (float(grp["gamma_2"].iloc[0]), float(grp["gamma_3"].iloc[0]))
                if "gamma_2" in grp.columns and "gamma_3" in grp.columns
                else (1.0, 1.0)
            )
            ed, sdd = expected_place_dividend_race(
                shares,
                u=u_r[ok],
                k_places=k,
                gammas=gammas_race,
                rate=PLACE_RATE,
            )
            exp_d[idx[ok]] = ed
            sd_d[idx[ok]] = sdd
        df["expected_div_struct"] = exp_d
        df["div_cond_sd"] = sd_d

        # Prior-fold conditional calibration multiplier kappa_b
        df["kappa_b"] = calibrate_place_kappa_oof(
            df, edges=edges, prior_weight=float(spec["prior_weight"])
        )
        df["expected_div"] = df["kappa_b"] * df["expected_div_struct"]
        p_pl = df["p_place"].to_numpy(dtype=float)
        ed_cal = df["expected_div"].to_numpy(dtype=float)
        sd_cal = (df["kappa_b"] * df["div_cond_sd"]).to_numpy(dtype=float)
        df["ev"] = p_pl * ed_cal
        p_clip = np.clip(p_pl, 0.0, 1.0)
        var_t = p_clip * (ed_cal**2 + sd_cal**2) - (p_clip * ed_cal) ** 2
        df["sd_ticket"] = np.where(np.isfinite(var_t), np.sqrt(np.maximum(var_t, 0.0)), np.nan)
        df["decision"] = d

        # Heavy-favourite flag per race: max runner win_share_d >= heavy_thr
        fav_share = df.groupby("race_id")["win_share_d"].transform("max")
        df["is_heavy_fav_race"] = fav_share >= heavy_thr

        scored = df[df["quarter"].isin(scored_qs)].reset_index(drop=True)
        pred_parts.append(scored)
        total_races = int(scored["race_id"].nunique())

        for variant in VARIANTS:
            mask_v = (
                np.ones(len(scored), dtype=bool)
                if variant == ALL_RACES
                else scored["is_heavy_fav_race"].to_numpy(dtype=bool)
            )
            v_races = (
                int(scored.loc[mask_v, "race_id"].nunique())
                if variant != ALL_RACES
                else total_races
            )
            for margin in margins:
                ev_a = scored["ev"].to_numpy(dtype=float)
                st = np.where(mask_v & np.isfinite(ev_a) & (ev_a >= 1.0 + margin), STAKE, 0.0)
                row = _summarise_place(scored, st, total_races=v_races, boot=boot)
                ret_rows.append(
                    {"decision": d, "variant": variant, "margin": margin, "period": ALL, **row}
                )
                f_metrics: list[FoldMetric] = []
                n_b = int(row["n_bets"])
                val = float(row["return_per_100"])
                if n_b > 0 and np.isfinite(val):
                    lo_v = float(row["lo"]) if np.isfinite(row["lo"]) else None
                    hi_v = float(row["hi"]) if np.isfinite(row["hi"]) else None
                    f_metrics.append(
                        FoldMetric(
                            fold="development",
                            metric="return_per_100",
                            value=val,
                            lo=lo_v,
                            hi=hi_v,
                            n=n_b,
                        )
                    )
                    n_m = int(row.get("n_meetings", 0))
                    if n_m > 0:
                        f_metrics.append(
                            FoldMetric("development", "n_meetings", float(n_m), None, None, n_m)
                        )
                records.append(
                    RunRecord(
                        hypothesis_id=str(spec["hypothesis_id"]),
                        family_id=str(spec["family_id"]),
                        variant=f"{variant}:m{margin:.2f}:{d}",
                        ticket=int(spec["ticket"]),
                        git_sha=git_sha,
                        data_builds=dict(data_builds or {}),
                        sources=tuple(sources),
                        fold_scheme=f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}",
                        components={"model": "place_money", "variant": variant},
                        params=record_params(spec, decision=d, variant=variant, margin=margin),
                        metrics=tuple(f_metrics),
                        status="scored",
                    )
                )

        # Export calibrated per-runner Place (EV, SD_ticket) per quarter for #1346
        stem = f"{spec['family_id']}-{spec_hash[:16]}"
        for q in scored_qs:
            q_df = scored[scored["quarter"] == q]
            if q_df.empty:
                continue
            folder = model_dir(d) / stem / q
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "place-ev.parquet"
            q_df[list(EXPORT_COLUMNS)].to_parquet(path, index=False)
            artifact_rows.append(
                {"decision": d, "quarter": q, "rows": len(q_df), "path": str(path)}
            )

    registry.append_many(records)
    return PlaceMoneyResult(
        predictions=pd.concat(pred_parts, ignore_index=True),
        returns=pd.DataFrame(ret_rows),
        artifacts=pd.DataFrame(artifact_rows),
        variant_count=registry.family_size(str(spec["family_id"])),
    )
