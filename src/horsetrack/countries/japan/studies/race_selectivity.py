"""Race selectivity diagnostic and 3x5 skipping family (#1331, epic #1185).

1. Pre-registered segment diagnostic (no betting): slices out-of-fold winner log-loss gain against
   final price (and board at d) over coarse segments known at decision time:
   - class_tier (`newcomer_maiden`, `allowance_conditions`, `open_graded`)
   - surface (`turf`, `dirt`; jump races excluded from betting)
   - board entropy tertile (cut points fitted on prior quarters `< k` only)
   - board age tertile (cut points fitted on prior quarters `< k` only)
2. Frozen 3x5 skipping family (D17) at BET (primary) and T-3, flat ¥100 when EV >= 1 + m:
   - Gates: `structural_only`, `point_positive`, `bound_positive`
   - Margins: `m in {0.00, 0.03, 0.06, 0.10, 0.15}`
3. Exports selective Win candidates per quarter at BET and T-3 for #1346.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.pricing import floor_bound
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.training_span import _days

TICKET = 1331
FAMILY_ID = "japan-race-selectivity-v3"
HYPOTHESIS_ID = "E1331"
ALL = wr.ALL
STAKE = wr.STAKE
MIN_FLOOR_ODDS = 1.1

STRUCTURAL_ONLY = "structural_only"
POINT_POSITIVE = "point_positive"
BOUND_POSITIVE = "bound_positive"
GATES = (STRUCTURAL_ONLY, POINT_POSITIVE, BOUND_POSITIVE)
DEFAULT_MARGINS = (0.00, 0.03, 0.06, 0.10, 0.15)

EXPORT_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "quarter",
    "class_tier",
    "surface",
    "odds_d",
    "p",
    "ev",
    "sd_ticket",
    "eligible_structural",
    "eligible_point_positive",
    "eligible_bound_positive",
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


def model_dir(decision: str) -> Path:
    return paths.data_dir() / "features" / "japan" / "models" / "race_selectivity" / decision


def quarter_labels(race_date: Any) -> np.ndarray:
    stamps = pd.DatetimeIndex(_days(race_date))
    return np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])


def race_board_entropy(df: pd.DataFrame) -> pd.Series:
    """Shannon entropy -sum q_d ln q_d per race from decision-time shares (NaN for races with no
    finite positive share)."""
    raw_q = df["q_d"].to_numpy(dtype=float)
    ok = np.isfinite(raw_q) & (raw_q > 0.0)
    q = np.where(ok, np.clip(raw_q, 1e-12, 1.0), np.nan)
    ent = np.where(ok, -q * np.log(q), np.nan)
    return pd.Series(ent, index=df.index).groupby(df["race_id"]).sum(min_count=1)


def structural_eligible_mask(df: pd.DataFrame) -> np.ndarray:
    """Exclude jump races and floor-bound Win pools (`floor_bound(odds_d, 1.1)`)."""
    not_jump = ~df["is_jump"].fillna(False).to_numpy(dtype=bool)
    bad_races: set[str] = set()
    for rid, g in df.groupby("race_id", sort=False):
        if floor_bound(g["odds_d"].to_numpy(dtype=float), MIN_FLOOR_ODDS):
            bad_races.add(str(rid))
    not_floor = ~df["race_id"].astype(str).isin(bad_races).to_numpy()
    return not_jump & not_floor


def fit_tertile_cutpoints_oof(
    df: pd.DataFrame, quarter: str, *, column: str
) -> tuple[float, float]:
    """Fit race-level 1/3 and 2/3 tertile cutpoints strictly on quarters `< quarter`."""
    prior = df[df["quarter"].astype(str) < str(quarter)]
    if prior.empty:
        raise ValueError(f"no earlier rows before {quarter}")
    vals = prior.groupby("race_id", sort=False)[column].first().dropna().to_numpy(dtype=float)
    if len(vals) < 3:
        raise ValueError(f"too few prior races for tertiles before {quarter}")
    q1, q2 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
    return float(q1), float(q2)


def _winner_gain_by_race(df: pd.DataFrame, ref_col: str) -> pd.Series:
    """Per-race winner log-loss gain = loss(ref_col) - loss(p) (positive: model beats ref)."""
    won = df["won"].to_numpy(dtype=bool)
    raw_p = df["p"].to_numpy(dtype=float)
    raw_r = df[ref_col].to_numpy(dtype=float)
    ok = np.isfinite(raw_p) & (raw_p > 0.0) & np.isfinite(raw_r) & (raw_r > 0.0)
    p = np.where(ok, np.clip(raw_p, 1e-12, 1.0), np.nan)
    r = np.where(ok, np.clip(raw_r, 1e-12, 1.0), np.nan)
    gain = np.where(ok, -np.log(r) - (-np.log(p)), np.nan)[won]
    w_rids = df["race_id"].to_numpy()[won]
    return pd.Series(gain).groupby(w_rids, sort=False).mean()


def fit_segment_gates_oof(
    df: pd.DataFrame, quarter: str, *, boot: Mapping[str, Any]
) -> dict[tuple[str, str], tuple[bool, bool]]:
    """For each `(class_tier, surface)` segment, compute strictly on quarters `< quarter` whether:
    - `point_positive`: mean OOF gain vs `q_final` > 0
    - `bound_positive`: meeting-bootstrap lower bound vs `q_final` > 0."""
    prior = df[(df["quarter"].astype(str) < str(quarter)) & structural_eligible_mask(df)]
    if prior.empty:
        raise ValueError(f"no earlier eligible rows before {quarter}")
    gain_r = _winner_gain_by_race(prior, "q_final")
    meta = prior.groupby("race_id", sort=False).agg(
        class_tier=("class_tier", "first"),
        surface=("surface", "first"),
        meeting_id=("meeting_id", "first"),
    )
    meta = meta.reindex(gain_r.index)
    out: dict[tuple[str, str], tuple[bool, bool]] = {}
    for (cls, surf), g_idx in meta.groupby(["class_tier", "surface"], sort=True).groups.items():
        sub_g = gain_r.loc[g_idx].dropna()
        m_sub = meta["meeting_id"].reindex(sub_g.index)
        if len(sub_g) < 2 or int(m_sub.nunique()) < 2:
            out[(str(cls), str(surf))] = (False, False)
            continue
        pt_pos = float(sub_g.mean()) > 0.0
        iv = paired_bootstrap(
            sub_g,
            m_sub,
            n_boot=int(boot["n_boot"]),
            level=float(boot["level"]),
            seed=int(boot["seed"]),
        )
        bd_pos = bool(np.isfinite(iv.lo) and iv.lo > 0.0)
        out[(str(cls), str(surf))] = (pt_pos, bd_pos)
    return out


def select_stakes(ev: Any, eligible: Any, *, margin: float) -> np.ndarray:
    ev_a = np.asarray(ev, dtype=float)
    elig_a = np.asarray(eligible, dtype=bool)
    ok = elig_a & np.isfinite(ev_a) & (ev_a >= 1.0 + float(margin))
    return np.where(ok, STAKE, 0.0)


def summarise_policy(
    df: pd.DataFrame,
    stake: np.ndarray,
    *,
    eligible_races: int,
    boot: Mapping[str, Any],
) -> dict[str, Any]:
    s = wr.summarise(
        df,
        stake,
        n_boot=int(boot["n_boot"]),
        level=float(boot["level"]),
        seed=int(boot["seed"]),
    )
    got = wr.receipts(df, stake)
    starter = (
        df["starter"].to_numpy(dtype=bool) if "starter" in df.columns else np.ones(len(df), bool)
    )
    settled = (stake > 0) & starter
    n_settled = int(settled.sum())
    sd_bet = float(np.std(got[settled] / stake[settled], ddof=1)) if n_settled > 1 else np.nan
    z_power = 1.6448536269514722 + 0.8416212335729143
    power = (
        float((z_power * sd_bet / 0.05) ** 2) if (np.isfinite(sd_bet) and sd_bet > 0) else np.nan
    )
    skip_rate = 1.0 - (int(s["n_races"]) / max(int(eligible_races), 1))
    return {
        **s,
        "eligible_races": int(eligible_races),
        "skip_rate": float(skip_rate),
        "sd_per_bet": sd_bet,
        "bets_for_5pct_power": power,
    }


def segment_diagnostic(df: pd.DataFrame, *, boot: Mapping[str, Any]) -> pd.DataFrame:
    """Pre-registered segment diagnostic (no betting) on `df` against `q_final` and `q_d`."""
    elig = df[structural_eligible_mask(df)].copy()
    ent = race_board_entropy(elig)
    elig["board_entropy"] = elig["race_id"].map(ent)
    # Assign OOF tertiles for board_entropy and board_age_s on quarters > first
    quarters = sorted(pd.unique(elig["quarter"].astype(str)))
    for col in ("board_entropy", "board_age_s"):
        t_col = f"{col}_tertile"
        elig[t_col] = "burn_in"
        for q in quarters[1:]:
            try:
                c1, c2 = fit_tertile_cutpoints_oof(elig, q, column=col)
            except ValueError:
                continue
            m = elig["quarter"].astype(str) == q
            v = elig.loc[m, col].to_numpy(dtype=float)
            elig.loc[m, t_col] = np.where(
                ~np.isfinite(v),
                "missing",
                np.where(v <= c1, "low", np.where(v <= c2, "mid", "high")),
            )

    scored = elig[elig["quarter"].astype(str) > quarters[0]] if len(quarters) > 1 else elig
    meta = scored.groupby("race_id", sort=False).agg(
        class_tier=("class_tier", "first"),
        surface=("surface", "first"),
        board_entropy_tertile=("board_entropy_tertile", "first"),
        board_age_s_tertile=("board_age_s_tertile", "first"),
        meeting_id=("meeting_id", "first"),
    )
    meta["class_x_surface"] = meta["class_tier"].astype(str) + ":" + meta["surface"].astype(str)

    rows: list[dict[str, Any]] = []
    for ref_name, ref_col in (("final_price", "q_final"), ("board_at_d", "q_d")):
        gain_r = _winner_gain_by_race(scored, ref_col)
        for dim in (
            "class_tier",
            "surface",
            "class_x_surface",
            "board_entropy_tertile",
            "board_age_s_tertile",
        ):
            for seg_val, idx in meta.groupby(dim, sort=True).groups.items():
                if str(seg_val) in ("missing", "burn_in"):
                    continue
                sub_g = gain_r.reindex(idx).dropna()
                m_sub = meta["meeting_id"].reindex(sub_g.index)
                if len(sub_g) < 2 or int(m_sub.nunique()) < 2:
                    continue
                iv = paired_bootstrap(
                    sub_g,
                    m_sub,
                    n_boot=int(boot["n_boot"]),
                    level=float(boot["level"]),
                    seed=int(boot["seed"]),
                )
                rows.append(
                    {
                        "reference": ref_name,
                        "dimension": dim,
                        "segment": str(seg_val),
                        "races": len(sub_g),
                        "meetings": int(meta["meeting_id"].reindex(sub_g.index).nunique()),
                        "gain": float(sub_g.mean()),
                        "lo": iv.lo,
                        "hi": iv.hi,
                    }
                )
    return pd.DataFrame(rows)


def record_params(
    spec: Mapping[str, Any], *, decision: str, gate: str, margin: float
) -> dict[str, Any]:
    """Canonical RunRecord `params` (including `leaderboard`) shared by scored and failed records
    so `Registry.family_size` stays stable across retries."""
    return {
        "decision": str(decision),
        "gate": str(gate),
        "margin": float(margin),
        "leaderboard": {
            "kind": "model",
            "pool": "WIN",
            "rule": (
                f"flat ¥{float(spec['stake']):.0f} Win under {gate} "
                f"when EV >= {1.0 + float(margin):.2f}"
            ),
            "selection": "decision_time",
            "payout_rate": 0.80,
            "ci_level": float(spec["bootstrap"]["level"]),
            "n_unit": "bets",
        },
    }


def build_spec(
    *,
    decisions: Sequence[str],
    quarters: Sequence[str],
    margins: Sequence[float] = DEFAULT_MARGINS,
    bootstrap: Mapping[str, Any],
    upstream_ref: Mapping[str, Any],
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
        "gates": list(GATES),
        "margins": [float(m) for m in margins],
        "variant_count": len(GATES) * len(margins) * len(decisions),
        "quarters": quarters,
        "burn_in": quarters[0],
        "scored_quarters": quarters[1:],
        "bootstrap": {
            "n_boot": int(bootstrap["n_boot"]),
            "level": float(bootstrap["level"]),
            "seed": int(bootstrap["seed"]),
        },
        "stake": float(STAKE),
        "upstream_ref": dict(upstream_ref),
    }


@dataclass(frozen=True)
class SelectivityResult:
    diagnostics: pd.DataFrame
    returns: pd.DataFrame
    gates_by_quarter: pd.DataFrame
    artifacts: pd.DataFrame
    variant_count: int


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: Mapping[str, Any],
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> SelectivityResult:
    frozen = registry.frozen_spec(spec["family_id"])
    spec_hash = _spec_hash(dict(spec))
    if frozen is None or _spec_hash(frozen) != spec_hash:
        raise SpecNotFrozen(f"family {spec['family_id']!r} is not frozen with this spec")

    say = log or (lambda _m: None)
    decisions = list(spec["decisions"])
    quarters = list(spec["quarters"])
    scored_qs = [str(q) for q in spec["scored_quarters"]]
    margins = [float(m) for m in spec["margins"]]
    boot = spec["bootstrap"]

    diag_parts: list[pd.DataFrame] = []
    ret_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    artifact_rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []

    for d in decisions:
        say(f"[#1331] scoring {d}")
        df = frames[d].copy()
        df["quarter"] = quarter_labels(df["race_date"])
        df = df[df["quarter"].isin(quarters)].reset_index(drop=True)

        diag = segment_diagnostic(df, boot=boot)
        diag.insert(0, "decision", d)
        diag_parts.append(diag)

        struct_mask = structural_eligible_mask(df)
        pt_mask = np.zeros(len(df), dtype=bool)
        bd_mask = np.zeros(len(df), dtype=bool)

        for q in scored_qs:
            gates = fit_segment_gates_oof(df, q, boot=boot)
            for (cls, surf), (pt_ok, bd_ok) in sorted(gates.items()):
                gate_rows.append(
                    {
                        "decision": d,
                        "quarter": q,
                        "class_tier": cls,
                        "surface": surf,
                        "point_positive": pt_ok,
                        "bound_positive": bd_ok,
                    }
                )
            q_idx = np.flatnonzero((df["quarter"] == q).to_numpy() & struct_mask)
            for idx in q_idx:
                key = (str(df["class_tier"].iloc[idx]), str(df["surface"].iloc[idx]))
                pt_ok, bd_ok = gates.get(key, (False, False))
                pt_mask[idx] = pt_ok
                bd_mask[idx] = bd_ok

        df["eligible_structural"] = struct_mask
        df["eligible_point_positive"] = pt_mask
        df["eligible_bound_positive"] = bd_mask

        scored = df[df["quarter"].isin(scored_qs)].reset_index(drop=True)
        elig_races_total = int(scored.loc[scored["eligible_structural"], "race_id"].nunique())
        gate_cols = {
            STRUCTURAL_ONLY: "eligible_structural",
            POINT_POSITIVE: "eligible_point_positive",
            BOUND_POSITIVE: "eligible_bound_positive",
        }

        for gate, col in gate_cols.items():
            for margin in margins:
                st = select_stakes(scored["ev"], scored[col], margin=margin)
                row = summarise_policy(scored, st, eligible_races=elig_races_total, boot=boot)
                ret_rows.append(
                    {"decision": d, "gate": gate, "margin": margin, "period": ALL, **row}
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
                        variant=f"{gate}:m{margin:.2f}:{d}",
                        ticket=int(spec["ticket"]),
                        git_sha=git_sha,
                        data_builds=dict(data_builds or {}),
                        sources=tuple(sources),
                        fold_scheme=f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}",
                        components={"model": "race_selectivity", "gate": gate},
                        params=record_params(spec, decision=d, gate=gate, margin=margin),
                        metrics=tuple(f_metrics),
                        status="scored",
                    )
                )

        # Export selective Win candidates per quarter for #1346
        stem = f"{spec['family_id']}-{spec_hash[:16]}"
        for q in scored_qs:
            q_df = scored[scored["quarter"] == q]
            if q_df.empty:
                continue
            folder = model_dir(d) / stem / q
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "win-candidates.parquet"
            q_df[list(EXPORT_COLUMNS)].to_parquet(path, index=False)
            artifact_rows.append(
                {"decision": d, "quarter": q, "rows": len(q_df), "path": str(path)}
            )

    registry.append_many(records)
    return SelectivityResult(
        diagnostics=pd.concat(diag_parts, ignore_index=True),
        returns=pd.DataFrame(ret_rows),
        gates_by_quarter=pd.DataFrame(gate_rows),
        artifacts=pd.DataFrame(artifact_rows),
        variant_count=registry.family_size(str(spec["family_id"])),
    )
