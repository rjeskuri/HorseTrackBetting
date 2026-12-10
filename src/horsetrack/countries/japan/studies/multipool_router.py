"""Unified C6 multi-pool EV router across Win, Place, Wide and Quinella (#1346, epic #1185).

At BET (primary) and T-3 (race-day operational horizon):
- Every candidate ticket is valued in one calibrated currency (`ev`, `sd_ticket`) from #1330/#1331
  (Win), #1343 (Place), and #1344 (Wide & Quinella). Jump races and floor-bound pools are excluded;
  no negative-EV cover legs are ever bought (`ev >= 1 + m` required on every ticket).
- Allocation & variance-control variants (frozen family, D17):
  1. `win_only`: Win candidates only (reference).
  2. `best_ev_single`: at most 1 ticket/race, highest calibrated `EV` clearing `1 + m`.
  3. `best_sharpe_single`: at most 1 ticket/race, highest flat-stake edge-to-SD ratio
     `(EV - 1) / SD_ticket` clearing `1 + m`.
  4. `capped_multi`: up to 2 tickets/race ranked by `(EV - 1) / SD_ticket`, subject to correlated
     exposure caps: at most 1 ticket per pool per anchor horse, and at most 2 tickets total
     involving any horse in a race.
  5. `capped_multi_ev`: raw-EV comparator of `capped_multi` under the identical exposure caps.
- Flat stakes per ticket only (D19: no Kelly; no fixed daily cap unless explicitly configured;
  research scoring uncapped at ¥100 flat stake).
- Exports live-ready decision specification JSON for Saturday race-day scoring.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1346
FAMILY_ID = "japan-multipool-router-v3"
HYPOTHESIS_ID = "E1346"
ALL = wr.ALL
STAKE = wr.STAKE
POOLS = ("WIN", "PLACE", "WIDE", "QUINELLA")
DEFAULT_MARGINS = (0.02, 0.05, 0.08, 0.12)

WIN_ONLY = "win_only"
BEST_EV_SINGLE = "best_ev_single"
BEST_SHARPE_SINGLE = "best_sharpe_single"
CAPPED_MULTI = "capped_multi"
CAPPED_MULTI_EV = "capped_multi_ev"
ALLOCATORS = (
    WIN_ONLY,
    BEST_EV_SINGLE,
    BEST_SHARPE_SINGLE,
    CAPPED_MULTI,
    CAPPED_MULTI_EV,
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


def live_spec_path(spec_hash: str, *, family_id: str = FAMILY_ID) -> Path:
    return (
        paths.data_dir()
        / "features"
        / "japan"
        / "models"
        / "multipool_router"
        / f"{family_id}-{spec_hash[:16]}-live-spec.json"
    )


def verify_causal_inputs(candidates: pd.DataFrame) -> None:
    """Verify every candidate row's upstream calibration/fit quarter is strictly before its scored
    quarter (`train_end_quarter < quarter`, non-empty). Fails closed if either column is absent."""
    missing = [c for c in ("train_end_quarter", "quarter") if c not in candidates.columns]
    if missing:
        raise ValueError(f"verify_causal_inputs requires columns {missing} (fail-closed)")
    tq = candidates["train_end_quarter"].fillna("").astype(str).str.strip()
    q = candidates["quarter"].fillna("").astype(str).str.strip()
    bad = (tq == "") | (q == "") | (tq >= q)
    if bad.any():
        first = candidates.loc[bad, ["race_id", "pool", "quarter", "train_end_quarter"]].iloc[0]
        raise ValueError(
            f"non-causal input: train_end_quarter must be strictly before quarter ({dict(first)})"
        )


def _horses_in_row(row: pd.Series) -> tuple[str, ...]:
    out: list[str] = []
    for key in ("horse_id_i", "horse_id_j"):
        val = row.get(key)
        if val is None or pd.isna(val):
            continue
        text = str(val).strip()
        if text:
            out.append(text)
    return tuple(out)


def route_race(
    race_df: pd.DataFrame,
    *,
    variant: str,
    margin: float,
    max_tickets_per_race: int = 2,
    max_per_horse: int = 2,
) -> pd.DataFrame:
    """Select flat-stake tickets for one race under `variant` and EV threshold `1 + margin`.
    Zero negative-EV covers are ever selected."""
    if float(margin) < 0.0:
        raise ValueError(f"margin must be >= 0 (no negative-EV covers), got {margin}")
    if variant not in ALLOCATORS:
        raise ValueError(f"unknown router variant: {variant!r}")
    if race_df.empty:
        return race_df.iloc[:0].copy()
    sub = race_df.reset_index(drop=True).copy()
    if "is_jump" in sub.columns:
        sub = sub[~sub["is_jump"].fillna(False).to_numpy(dtype=bool)]
    if "floor_bound" in sub.columns:
        sub = sub[~sub["floor_bound"].fillna(False).to_numpy(dtype=bool)]
    if variant == WIN_ONLY:
        sub = sub[sub["pool"].astype(str) == "WIN"]

    ev = sub["ev"].to_numpy(dtype=float)
    sd = sub["sd_ticket"].to_numpy(dtype=float)
    ok = np.isfinite(ev) & (ev >= 1.0 + float(margin)) & np.isfinite(sd) & (sd > 0.0)
    sub = sub.loc[ok].reset_index(drop=True).copy()
    if sub.empty:
        return sub

    sub["_sharpe"] = (sub["ev"] - 1.0) / sub["sd_ticket"]
    sub["_h_i"] = sub["horse_id_i"].astype(object).fillna("").astype(str)
    sub["_h_j"] = (
        sub["horse_id_j"].astype(object).fillna("").astype(str)
        if "horse_id_j" in sub.columns
        else ""
    )
    tmp_cols = ["_sharpe", "_h_i", "_h_j"]

    if variant in (WIN_ONLY, BEST_EV_SINGLE):
        sub = sub.sort_values(
            ["ev", "_sharpe", "pool", "_h_i", "_h_j"],
            ascending=[False, False, True, True, True],
            kind="mergesort",
        )
        return sub.iloc[:1].drop(columns=tmp_cols)

    if variant == BEST_SHARPE_SINGLE:
        sub = sub.sort_values(
            ["_sharpe", "ev", "pool", "_h_i", "_h_j"],
            ascending=[False, False, True, True, True],
            kind="mergesort",
        )
        return sub.iloc[:1].drop(columns=tmp_cols)

    key_cols = (
        ["_sharpe", "ev", "pool", "_h_i", "_h_j"]
        if variant == CAPPED_MULTI
        else ["ev", "_sharpe", "pool", "_h_i", "_h_j"]
    )
    sub = sub.sort_values(key_cols, ascending=[False, False, True, True, True], kind="mergesort")
    picked_pos: list[int] = []
    pool_horse_used: set[tuple[str, str]] = set()
    horse_counts: dict[str, int] = {}
    for pos, (_, row) in enumerate(sub.iterrows()):
        if len(picked_pos) >= int(max_tickets_per_race):
            break
        pool = str(row["pool"])
        horses = _horses_in_row(row)
        if any((pool, h) in pool_horse_used for h in horses):
            continue
        if any(horse_counts.get(h, 0) >= int(max_per_horse) for h in horses):
            continue
        picked_pos.append(pos)
        for h in horses:
            pool_horse_used.add((pool, h))
            horse_counts[h] = horse_counts.get(h, 0) + 1
    return sub.iloc[picked_pos].drop(columns=tmp_cols)


def settle_tickets(tickets: pd.DataFrame, *, stake: float = STAKE) -> np.ndarray:
    """Settle routed multi-pool tickets at real JRA dividends (refunds on non-starters or JRA
    combination/pool refunds)."""
    if tickets.empty:
        return np.zeros(0, dtype=float)
    starter = tickets["starter"].to_numpy(dtype=bool)
    refunded = (
        tickets["refunded"].fillna(False).to_numpy(dtype=bool)
        if "refunded" in tickets.columns
        else np.zeros(len(tickets), dtype=bool)
    )
    active = starter & (~refunded)
    hit = tickets["hit"].to_numpy(dtype=bool)
    div = tickets["dividend"].to_numpy(dtype=float)
    unpaid = active & hit & ~np.isfinite(div)
    if unpaid.any():
        raise ValueError(f"{int(unpaid.sum())} backed winning ticket(s) without a dividend")
    paid = np.where(active & hit, float(stake) / 100.0 * np.nan_to_num(div), 0.0)
    return np.where(active, paid, float(stake))


def _max_drawdown(pnl_series: pd.Series) -> float:
    if pnl_series.empty:
        return 0.0
    cum = pnl_series.cumsum().to_numpy(dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = peak - cum
    return float(np.max(dd)) if len(dd) else 0.0


def build_spec(
    *,
    decisions: Sequence[str],
    quarters: Sequence[str],
    margins: Sequence[float] = DEFAULT_MARGINS,
    bootstrap: Mapping[str, Any],
    live_stake_yen: float = 1000.0,
    live_day_cap_yen: float | None = None,
    max_tickets_per_race: int = 2,
    max_per_horse: int = 2,
) -> dict[str, Any]:
    return {
        "ticket": TICKET,
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "decisions": list(decisions),
        "primary_decision": list(decisions)[0],
        "allocators": list(ALLOCATORS),
        "pools": list(POOLS),
        "margins": [float(m) for m in margins],
        "variant_count": len(ALLOCATORS) * len(margins) * len(decisions),
        "quarters": sorted(set(str(q) for q in quarters)),
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "stake": float(STAKE),
        "live_stake_yen": float(live_stake_yen),
        "live_day_cap_yen": None if live_day_cap_yen is None else float(live_day_cap_yen),
        "max_tickets_per_race": int(max_tickets_per_race),
        "max_per_horse": int(max_per_horse),
    }


@dataclass(frozen=True)
class RouterStudyResult:
    returns: pd.DataFrame
    quarterly: pd.DataFrame
    live_spec: dict[str, Any]
    live_spec_file: Path
    variant_count: int


def _summarise_routed(
    picked: pd.DataFrame, *, total_races: int, boot: Mapping[str, Any]
) -> dict[str, Any]:
    n_bets = len(picked)
    n_races = int(picked["race_id"].nunique()) if n_bets else 0
    n_meetings = int(picked["meeting_id"].nunique()) if n_bets else 0
    pool_shares = {f"pool_share_{p.lower()}": 0.0 for p in POOLS}
    out: dict[str, Any] = {
        "n_bets": n_bets,
        "n_races": n_races,
        "n_meetings": n_meetings,
        "skip_rate": float(1.0 - n_races / max(total_races, 1)),
        "staked": float(n_bets * STAKE),
        "received": 0.0,
        "return_per_100": np.nan,
        "lo": np.nan,
        "hi": np.nan,
        "sd_per_bet": np.nan,
        "bets_for_5pct_power": np.nan,
        "max_daily_drawdown_yen": 0.0,
        "max_quarterly_drawdown_yen": 0.0,
        **pool_shares,
    }
    if n_bets == 0:
        return out
    got = settle_tickets(picked, stake=STAKE)
    st = np.full(n_bets, STAKE, dtype=float)
    out["received"] = float(got.sum())
    out["return_per_100"] = 100.0 * out["received"] / out["staked"]
    unit_ret = got / st
    sd_bet = float(np.std(unit_ret, ddof=1)) if n_bets > 1 else np.nan
    out["sd_per_bet"] = sd_bet
    if np.isfinite(sd_bet) and sd_bet > 0:
        z_power = 1.6448536269514722 + 0.8416212335729143
        out["bets_for_5pct_power"] = float((z_power * sd_bet / 0.05) ** 2)

    m_ids = picked["meeting_id"].fillna("unknown").astype(str).to_numpy()
    codes = pd.factorize(m_ids)[0]
    reps = wr.ratio_bootstrap(
        np.bincount(codes, weights=got),
        np.bincount(codes, weights=st),
        n_boot=int(boot["n_boot"]),
        seed=int(boot["seed"]),
    )
    level = float(boot["level"])
    out["lo"] = float(np.quantile(reps, 1.0 - level))
    out["hi"] = float(np.quantile(reps, level))

    # Daily & quarterly drawdown diagnostics (in ¥ at flat STAKE)
    pnl = pd.Series(got - st)
    days = pd.to_datetime(picked["race_date"]).dt.strftime("%Y-%m-%d").reset_index(drop=True)
    qs = picked["quarter"].astype(str).reset_index(drop=True)
    out["max_daily_drawdown_yen"] = _max_drawdown(pnl.groupby(days, sort=True).sum())
    out["max_quarterly_drawdown_yen"] = _max_drawdown(pnl.groupby(qs, sort=True).sum())

    # Stake share by pool
    counts = picked["pool"].value_counts()
    for p in POOLS:
        out[f"pool_share_{p.lower()}"] = float(counts.get(p, 0) / n_bets)
    return out


def record_params(
    spec: Mapping[str, Any], *, decision: str, allocator: str, margin: float
) -> dict[str, Any]:
    """Canonical RunRecord `params` (including `leaderboard`) shared by scored and failed records
    so `Registry.family_size` stays stable across retries."""
    return {
        "decision": str(decision),
        "allocator": str(allocator),
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": "MULTIPOOL",
            "rule": (
                f"flat ¥{float(spec['stake']):.0f} {allocator} when EV >= {1.0 + float(margin):.2f}"
            ),
            "selection": "decision_time",
            "payout_rate": 0.78,
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def score_study(
    candidates_by_decision: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    extra_provenance: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> RouterStudyResult:
    frozen = registry.frozen_spec(spec["family_id"])
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {spec['family_id']!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    decisions = list(spec["decisions"])
    quarters = list(spec["quarters"])
    margins = [float(m) for m in spec["margins"]]
    boot = spec["bootstrap"]
    max_per_race = int(spec["max_tickets_per_race"])
    max_per_horse = int(spec["max_per_horse"])

    ret_rows: list[dict[str, Any]] = []
    q_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    for d in decisions:
        say(f"[#1346] routing multi-pool candidates at {d}")
        df = candidates_by_decision[d].copy()
        verify_causal_inputs(df)
        df = df[df["quarter"].astype(str).isin(quarters)].reset_index(drop=True)
        total_races = int(df["race_id"].nunique())
        race_groups = [g for _, g in df.groupby("race_id", sort=False)]

        for alloc in ALLOCATORS:
            for margin in margins:
                picked_parts = [
                    route_race(
                        g,
                        variant=alloc,
                        margin=margin,
                        max_tickets_per_race=max_per_race,
                        max_per_horse=max_per_horse,
                    )
                    for g in race_groups
                ]
                picked = (
                    pd.concat([p for p in picked_parts if not p.empty], ignore_index=True)
                    if any(not p.empty for p in picked_parts)
                    else df.iloc[:0].copy()
                )
                row = _summarise_routed(picked, total_races=total_races, boot=boot)
                ret_rows.append(
                    {"decision": d, "allocator": alloc, "margin": margin, "period": ALL, **row}
                )
                for q in quarters:
                    q_total = int(df.loc[df["quarter"].astype(str) == q, "race_id"].nunique())
                    q_pick = picked[picked["quarter"].astype(str) == q]
                    q_row = _summarise_routed(q_pick, total_races=q_total, boot=boot)
                    q_rows.append(
                        {"decision": d, "allocator": alloc, "margin": margin, "quarter": q, **q_row}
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
                        variant=f"{alloc}:m{margin:.2f}:{d}",
                        ticket=int(spec["ticket"]),
                        git_sha=git_sha,
                        data_builds=dict(data_builds or {}),
                        sources=tuple(sources),
                        fold_scheme=f"expanding_quarterly:{quarters[0]}-{quarters[-1]}",
                        components={"model": "multipool_router", "allocator": alloc},
                        params=record_params(spec, decision=d, allocator=alloc, margin=margin),
                        metrics=tuple(f_metrics),
                        status="scored",
                    )
                )

    ret_df = pd.DataFrame(ret_rows)

    # Pick highest primary-decision lower-bound allocator x margin for live-ready spec export
    prim = ret_df[ret_df["decision"] == spec["primary_decision"]].copy()
    min_m = 10
    prim_valid = prim[(prim["n_bets"] > 0) & (prim["n_meetings"] >= min_m)].sort_values(
        ["lo", "return_per_100", "allocator", "margin"],
        ascending=[False, False, True, True],
        kind="mergesort",
    )
    if prim_valid.empty:
        prim_valid = prim[prim["n_bets"] > 0].sort_values(
            ["lo", "return_per_100", "allocator", "margin"],
            ascending=[False, False, True, True],
            kind="mergesort",
        )
    if not prim_valid.empty:
        best = prim_valid.iloc[0]
        chosen = {"allocator": str(best["allocator"]), "margin": float(best["margin"])}
    else:
        chosen = {"allocator": BEST_SHARPE_SINGLE, "margin": float(margins[0])}

    fam_id = str(spec["family_id"])
    prov = dict(data_builds or {})
    if extra_provenance:
        prov.update({str(k): str(v) for k, v in extra_provenance.items()})
    live_spec = {
        "family_id": fam_id,
        "spec_hash": spec_hash,
        "primary_decision": spec["primary_decision"],
        "operational_decisions": list(decisions),
        "recommended": chosen,
        "pools": list(POOLS),
        "live_stake_yen": float(spec["live_stake_yen"]),
        "live_day_cap_yen": (
            None if spec.get("live_day_cap_yen") is None else float(spec["live_day_cap_yen"])
        ),
        "max_tickets_per_race": max_per_race,
        "max_per_horse": max_per_horse,
        "exclusions": ["jump_races", "floor_bound_pools", "negative_ev_covers"],
        "upstream_provenance": prov,
    }
    out_path = live_spec_path(spec_hash, family_id=fam_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        out_path, json.dumps(live_spec, indent=2, sort_keys=True) + "\n", sources=tuple(sources)
    )
    registry.append_many(records)

    return RouterStudyResult(
        returns=ret_df,
        quarterly=pd.DataFrame(q_rows),
        live_spec=live_spec,
        live_spec_file=out_path,
        variant_count=registry.family_size(str(spec["family_id"])),
    )
