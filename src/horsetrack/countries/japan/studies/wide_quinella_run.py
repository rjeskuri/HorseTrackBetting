"""Real feature-store & pair-board runner and CLI for #1344 (Wide and Quinella at BET and T-3).

Reads:
- #1307 exported `-pairs.parquet` (`p_top2`, `p_top3`), `-top3.parquet` (`u`), and `-stages.json`
- Quinella pair boards from `frame/pairs/pairs_board/<year>.parquet` (rule 2 checkpoints `t3`/`t2`)
  and Team-Nave `UMAFUKU` late boards (post-2020-09-26 BET)
- Wide pair boards from `processed/teamnave/teamnave_odds/WIDE/<year>.parquet` (Team-Nave era)
- Realized dividends from `frame/runners/y_price/<year>.parquet` (`y_div_quinella_*`,
  `y_div_quinella_place_*`) and `long/runs` (`venue`, `is_scratched`, `finish_pos`, `horse_no`)
- Jump-race indicator from `frame/races/card` / `race_extra` so jump races are excluded.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.board.snapshot import LOGGER_LAG_FILE, load_board_lag
from horsetrack.countries.japan.features.store import decision_offset
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import wide_quinella as wq
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1344
PAIR_ODDS_EDGES = (3.0, 5.0, 8.0, 15.0, 30.0, 60.0)


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


def resolve_chosen_ordering(
    family_id: str,
    *,
    registry: Registry,
    reports_root: Path | None = None,
) -> str:
    """Resolve #1307's best top-3 ordering dynamically at runtime from its private comparison table
    (no chosen ordering name hardcoded in public code or frozen specs)."""
    upstream_hash = registry.frozen_spec_hash(family_id)
    if upstream_hash is None:
        raise FileNotFoundError(f"upstream family {family_id!r} is not frozen in the registry")
    root = paths.reports_dir() if reports_root is None else Path(reports_root)
    stem = f"{family_id}-{upstream_hash[:16]}"
    comp_path = root / "gbm-blend-pl" / f"{stem}-comparison.parquet"
    if not comp_path.is_file():
        raise FileNotFoundError(f"missing private comparison table: {comp_path}")
    table = pd.read_parquet(comp_path)
    sub = table[(table["decision"] == "BET") & (table["period"] == "all")]
    if "metric" in sub.columns:
        sub = sub[sub["metric"] == "top3_ll"]
    if "reference" in sub.columns:
        sub = sub[sub["reference"] == "anchor"]
    sub = sub[np.isfinite(sub["gain"].to_numpy(dtype=float))]
    if sub.empty:
        raise ValueError(f"no top3_ll ordering rows found in {comp_path}")
    best = sub.sort_values(["gain", "member"], ascending=[False, True]).iloc[0]
    return str(best["member"])


def _frame_builds(spec: Mapping[str, Any]) -> dict[str, str]:
    sub_spec = {
        "decisions": list(spec["decisions"]),
        "quarters": list(spec["quarters"]),
        "families": {},
    }
    return wrr.store_builds(sub_spec)


def study_spec(
    *,
    ordering_family_id: str = "japan-gbm-blend-pl-v1",
    ordering_name: str | None = None,
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    return wq.build_spec(
        decisions=decisions,
        pools=wq.POOLS,
        quarters=wrr.scored_quarters()[1:],
        margins=wq.DEFAULT_MARGINS,
        odds_edges=PAIR_ODDS_EDGES,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        ordering_ref={"family_id": ordering_family_id, "ordering": ordering_name or "chosen"},
    ) | {"sources": list(SOURCES)}


def _resolve_ordering_base(
    decision: str,
    model_root: Path,
    family_id: str,
    *,
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> Path:
    dec_dir = model_root / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing #1307 ordering dir: {dec_dir}")
    pinned = upstream_hash
    if pinned is None and registry is not None:
        pinned = registry.frozen_spec_hash(family_id)
    if pinned is not None:
        base = dec_dir / f"{family_id}-{pinned[:16]}"
        if not base.is_dir():
            raise FileNotFoundError(f"missing pinned #1307 ordering dir: {base}")
        return base
    candidates = sorted(
        (p for p in dec_dir.iterdir() if p.is_dir() and p.name.startswith(f"{family_id}-")),
        key=lambda p: p.name,
    )
    if not candidates:
        raise FileNotFoundError(f"no #1307 ordering dir matching {family_id}-* under {dec_dir}")
    return candidates[-1]


def _load_ordering(
    decision: str,
    *,
    model_root: Path,
    family_id: str,
    ordering: str,
    quarters: list[str],
    registry: Registry | None = None,
    upstream_hash: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = _resolve_ordering_base(
        decision, model_root, family_id, registry=registry, upstream_hash=upstream_hash
    )
    pair_parts, runner_parts = [], []
    for q in quarters:
        pf = base / q / f"{ordering}-pairs.parquet"
        tf = base / q / f"{ordering}-top3.parquet"
        sf = base / q / f"{ordering}-stages.json"
        if not pf.is_file() or not tf.is_file():
            raise FileNotFoundError(
                f"missing quarter {q} #1307 ordering exports for {ordering}: {pf}"
            )
        pair_parts.append(pd.read_parquet(pf))
        t_df = pd.read_parquet(tf, columns=["race_id", "horse_id", "u"])
        if sf.is_file():
            st = json.loads(sf.read_text("utf-8"))
            g2, g3 = st.get("gammas", [1.0, 1.0])
            t_df["gamma_2"] = float(g2)
            t_df["gamma_3"] = float(g3)
        runner_parts.append(t_df)
    if not pair_parts or not runner_parts:
        raise FileNotFoundError(f"no #1307 ordering exports found under {base} for {ordering}")
    pairs = pd.concat(pair_parts, ignore_index=True)
    runners = pd.concat(runner_parts, ignore_index=True)
    for col in ("race_id", "horse_id_i", "horse_id_j"):
        pairs[col] = pairs[col].astype(str)
    for col in ("race_id", "horse_id"):
        runners[col] = runners[col].astype(str)
    return pairs, runners


def _parse_div_map(y_price_race: pd.DataFrame, pool_lower: str) -> dict[tuple[str, str], float]:
    """Map (race_id, 'a,b') -> realized dividend yen from y_price parallel lists."""
    c_col = f"y_div_{pool_lower}_combinations"
    y_col = f"y_div_{pool_lower}_yen"
    r_col = f"y_div_{pool_lower}_refund"
    out: dict[tuple[str, str], float] = {}
    for rid, combos, yens, refs in zip(
        y_price_race["race_id"],
        y_price_race[c_col],
        y_price_race[y_col],
        y_price_race[r_col],
        strict=True,
    ):
        if combos is None or yens is None:
            continue
        if isinstance(combos, float) or isinstance(yens, float):
            continue
        combos_list = list(combos)
        yens_list = list(yens)
        refs_list = (
            [False] * len(combos_list) if refs is None or isinstance(refs, float) else list(refs)
        )
        for c, y, is_ref in zip(combos_list, yens_list, refs_list, strict=True):
            if bool(is_ref) or y is None or (isinstance(y, float) and np.isnan(y)) or not c:
                continue
            parts = str(c).replace("-", ",").split(",")
            if len(parts) != 2:
                continue
            try:
                a, b = sorted((int(parts[0]), int(parts[1])))
            except ValueError:
                continue
            out[(str(rid), f"{a},{b}")] = float(y)
    return out


def _latest_tn_pair_board(
    kind: str,
    year: int,
    race_post: Mapping[str, pd.Timestamp],
    *,
    decision: str,
    lag_s: float,
) -> pd.DataFrame:
    """Read latest priced Team-Nave pair board (`WIDE` or `UMAFUKU`) available by decision time
    for each race in `race_post`."""
    path = paths.processed_dir("teamnave") / "teamnave_odds" / kind / f"{year:04d}.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["race_id", "pair", "odds_lo_d", "odds_hi_d"])
    rids = list(race_post.keys())
    if not rids:
        return pd.DataFrame(columns=["race_id", "pair", "odds_lo_d", "odds_hi_d"])
    offset_s = decision_offset(decision).total_seconds()
    table = pq.read_table(
        path,
        columns=["race_id", "seq", "stamp_utc", "combination", "odds", "odds_hi", "scratched"],
        filters=[("race_id", "in", rids)],
    )
    if table.num_rows == 0:
        return pd.DataFrame(columns=["race_id", "pair", "odds_lo_d", "odds_hi_d"])
    df = table.to_pandas()
    df = df[df["stamp_utc"].notna() & (~df["scratched"].fillna(False))].copy()
    if df.empty:
        return pd.DataFrame(columns=["race_id", "pair", "odds_lo_d", "odds_hi_d"])

    post_s = df["race_id"].map(race_post)
    df = df[post_s.notna()].copy()
    cutoff = pd.to_datetime(post_s[post_s.notna()], utc=True) - pd.to_timedelta(
        offset_s + lag_s, unit="s"
    )
    stamp = pd.to_datetime(df["stamp_utc"], utc=True)
    df = df[stamp <= cutoff].copy()
    if df.empty:
        return pd.DataFrame(columns=["race_id", "pair", "odds_lo_d", "odds_hi_d"])

    # Keep highest stamp_utc then highest seq per race that has at least one finite price
    df["priced"] = np.isfinite(pd.to_numeric(df["odds"], errors="coerce"))
    priced_keys = df.loc[df["priced"], ["race_id", "stamp_utc", "seq"]].drop_duplicates()
    if priced_keys.empty:
        return pd.DataFrame(columns=["race_id", "pair", "odds_lo_d", "odds_hi_d"])
    latest = (
        priced_keys.sort_values(["race_id", "stamp_utc", "seq"])
        .groupby("race_id", as_index=False)
        .tail(1)
    )
    df = df.merge(latest, on=["race_id", "stamp_utc", "seq"], how="inner")
    # Normalize pair string 'a,b' with a < b
    pairs = []
    for c in df["combination"].astype(str):
        parts = c.replace("-", ",").split(",")
        if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
            a, b = sorted((int(parts[0]), int(parts[1])))
            pairs.append(f"{a},{b}")
        else:
            pairs.append("")
    df["pair"] = pairs
    df = df[df["pair"] != ""].drop_duplicates(subset=["race_id", "pair"], keep="last")
    return pd.DataFrame(
        {
            "race_id": df["race_id"].astype(str).to_numpy(),
            "pair": df["pair"].astype(str).to_numpy(),
            "odds_lo_d": pd.to_numeric(df["odds"], errors="coerce").to_numpy(float),
            "odds_hi_d": pd.to_numeric(df["odds_hi"], errors="coerce").to_numpy(float),
        }
    )


def _load_decision_data(
    spec: Mapping[str, Any],
    decision: str,
    *,
    model_root: Path,
    family_id: str,
    ordering: str,
    registry: Registry | None = None,
) -> dict[str, pd.DataFrame]:
    quarters = list(spec["quarters"])
    pl_pairs, pl_runners = _load_ordering(
        decision,
        model_root=model_root,
        family_id=family_id,
        ordering=ordering,
        quarters=quarters,
        registry=registry,
    )
    years = sorted({int(q[:4]) for q in quarters})
    lag_path = paths.reports_dir() / LOGGER_LAG_FILE
    qn_lag = load_board_lag(lag_path, pool="QUINELLA").lag_s if lag_path.is_file() else 0.0
    wd_lag = load_board_lag(lag_path, pool="QUINELLA_PLACE").lag_s if lag_path.is_file() else 0.0

    # Load runs + card (post_utc, jump flag) + y_price dividends across scored years
    run_parts, yp_parts, post_map, jump_set = [], [], {}, set()
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "race_date", "venue", "horse_no", "finish_pos", "is_scratched"],
            development_filter(COUNTRY, start, end),
        )
        run_parts.append(runs)
        races = runs["race_id"].astype(str).unique().tolist()
        spine = wrr._read(
            frame_dir() / "runners" / "spine" / f"{year}.parquet",
            ["race_id", "post_utc"],
            ds.field("race_id").isin(races),
        ).drop_duplicates("race_id")
        for rid, pt in zip(spine["race_id"].astype(str), spine["post_utc"], strict=True):
            if pd.notna(pt):
                post_map[rid] = pd.Timestamp(pt)

        card_path = frame_dir() / "runners" / "card" / f"{year}.parquet"
        if card_path.is_file():
            schema_cols = pq.read_schema(card_path).names
            surf_col = next((c for c in ("surface", "track_type") if c in schema_cols), None)
            if surf_col:
                card = (
                    pq.read_table(
                        card_path, columns=["race_id", surf_col], filters=[("race_id", "in", races)]
                    )
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                for rid, val in zip(card["race_id"].astype(str), card[surf_col], strict=True):
                    if str(val).lower() in ("jump", "obstacle", "steeplechase", "障害"):
                        jump_set.add(rid)

        yp = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [
                "race_id",
                "y_div_quinella_combinations",
                "y_div_quinella_yen",
                "y_div_quinella_refund",
                "y_div_quinella_place_combinations",
                "y_div_quinella_place_yen",
                "y_div_quinella_place_refund",
            ],
            ds.field("race_id").isin(races),
        ).drop_duplicates("race_id")
        yp_parts.append(yp)

    runs_all = pd.concat(run_parts, ignore_index=True)
    runs_all["race_id"] = runs_all["race_id"].astype(str)
    runs_all["horse_id"] = runs_all["horse_id"].astype(str)
    yp_all = pd.concat(yp_parts, ignore_index=True)
    qn_divs = _parse_div_map(yp_all, "quinella")
    wd_divs = _parse_div_map(yp_all, "quinella_place")

    # Attach horse_no, starter, finish_pos to pl_runners
    runners = pl_runners.merge(
        runs_all[
            ["race_id", "horse_id", "race_date", "venue", "horse_no", "finish_pos", "is_scratched"]
        ],
        on=["race_id", "horse_id"],
        how="inner",
    )
    runners["horse_no"] = pd.to_numeric(runners["horse_no"], errors="coerce")
    runners = runners[runners["horse_no"].notna()].copy()
    runners["horse_no"] = runners["horse_no"].astype(int)

    # Build base pair table with horse_no_i, horse_no_j, pair string, race metadata
    hno_map = runners.set_index(["race_id", "horse_id"])["horse_no"]
    scr_map = runners.set_index(["race_id", "horse_id"])["is_scratched"].fillna(False)
    fin_map = runners.set_index(["race_id", "horse_id"])["finish_pos"]
    race_meta = runners.groupby("race_id", as_index=False).agg(
        race_date=("race_date", "first"), venue=("venue", "first"), n_runners=("horse_id", "count")
    )
    race_meta["meeting_id"] = (
        pd.to_datetime(race_meta["race_date"]).dt.strftime("%Y-%m-%d")
        + ":"
        + race_meta["venue"].astype(str)
    )
    race_meta["is_jump"] = race_meta["race_id"].isin(jump_set)

    base = pl_pairs.merge(race_meta, on="race_id", how="inner")
    idx_i = pd.MultiIndex.from_arrays([base["race_id"], base["horse_id_i"]])
    idx_j = pd.MultiIndex.from_arrays([base["race_id"], base["horse_id_j"]])
    base["horse_no_i"] = hno_map.reindex(idx_i).to_numpy(dtype=float)
    base["horse_no_j"] = hno_map.reindex(idx_j).to_numpy(dtype=float)
    base = base[base["horse_no_i"].notna() & base["horse_no_j"].notna()].copy()
    base["horse_no_i"] = base["horse_no_i"].astype(int)
    base["horse_no_j"] = base["horse_no_j"].astype(int)
    a_no = np.minimum(base["horse_no_i"], base["horse_no_j"])
    b_no = np.maximum(base["horse_no_i"], base["horse_no_j"])
    base["pair"] = [f"{a},{b}" for a, b in zip(a_no, b_no, strict=True)]
    base["starter_pair"] = (~scr_map.reindex(idx_i).fillna(False).to_numpy(bool)) & (
        ~scr_map.reindex(idx_j).fillna(False).to_numpy(bool)
    )
    fi = pd.to_numeric(fin_map.reindex(idx_i), errors="coerce").to_numpy(float)
    fj = pd.to_numeric(fin_map.reindex(idx_j), errors="coerce").to_numpy(float)
    # Exact JRA dead-heat settlement rules:
    # - Quinella: one runner 1st and the other 1st or 2nd (two tied for 2nd do NOT win).
    # - Wide: both in top 3, excluding two runners tied for 3rd place.
    base["hit_qn"] = ((fi == 1) & (fj >= 1) & (fj <= 2)) | ((fj == 1) & (fi >= 1) & (fi <= 2))
    base["hit_wd"] = (fi >= 1) & (fi <= 3) & (fj >= 1) & (fj <= 3) & ~((fi == 3) & (fj == 3))

    # Load Team-Nave UMAFUKU & WIDE boards + JRA-VAN pairs_board fallback for Quinella
    qn_boards, wd_boards = [], []
    for year in years:
        y_races = set(base.loc[pd.to_datetime(base["race_date"]).dt.year == year, "race_id"])
        y_posts = {r: post_map[r] for r in y_races if r in post_map}
        qn_b = _latest_tn_pair_board("UMAFUKU", year, y_posts, decision=decision, lag_s=qn_lag)
        # Fallback to JRA-VAN pairs_board for races without Team-Nave UMAFUKU
        pb_path = frame_dir() / "pairs" / "pairs_board" / f"{year}.parquet"
        if pb_path.is_file():
            cp = "t3" if decision == "T-3" else "t2"
            pb = pq.read_table(
                pb_path,
                columns=["race_id", "pool", "pair", "checkpoint", "odds", "y_final_odds"],
                filters=[("pool", "==", "QUINELLA"), ("checkpoint", "==", cp)],
            ).to_pandas()
            pb = pb[pb["race_id"].isin(y_races)].copy()
            pb_d = pd.DataFrame(
                {
                    "race_id": pb["race_id"].astype(str),
                    "pair": pb["pair"].astype(str),
                    "odds_lo_d": pd.to_numeric(pb["odds"], errors="coerce"),
                    "odds_hi_d": pd.to_numeric(pb["odds"], errors="coerce"),
                    "final_odds_lo": pd.to_numeric(pb["y_final_odds"], errors="coerce"),
                }
            )
            if not qn_b.empty:
                merged_qn = pb_d.merge(
                    qn_b, on=["race_id", "pair"], how="outer", suffixes=("_jv", "")
                )
                merged_qn["odds_lo_d"] = merged_qn["odds_lo_d"].fillna(merged_qn["odds_lo_d_jv"])
                merged_qn["odds_hi_d"] = merged_qn["odds_hi_d"].fillna(merged_qn["odds_hi_d_jv"])
                merged_qn["final_odds_lo"] = merged_qn["final_odds_lo"].fillna(
                    merged_qn["odds_lo_d"]
                )
                qn_b = merged_qn[["race_id", "pair", "odds_lo_d", "odds_hi_d", "final_odds_lo"]]
            else:
                qn_b = pb_d
        else:
            qn_b["final_odds_lo"] = qn_b["odds_lo_d"]
        qn_boards.append(qn_b)

        wd_b = _latest_tn_pair_board("WIDE", year, y_posts, decision=decision, lag_s=wd_lag)
        wd_b["final_odds_lo"] = wd_b["odds_lo_d"]
        wd_boards.append(wd_b)

    qn_df = base.merge(pd.concat(qn_boards, ignore_index=True), on=["race_id", "pair"], how="inner")
    qn_df["p_order"] = qn_df["p_top2"].to_numpy(dtype=float)
    qn_df["hit"] = qn_df["hit_qn"].to_numpy(dtype=bool)
    qn_df["dividend"] = [
        qn_divs.get((r, p), np.nan) for r, p in zip(qn_df["race_id"], qn_df["pair"], strict=True)
    ]

    wd_df = base.merge(pd.concat(wd_boards, ignore_index=True), on=["race_id", "pair"], how="inner")
    wd_df["p_order"] = wd_df["p_top3"].to_numpy(dtype=float)
    wd_df["hit"] = wd_df["hit_wd"].to_numpy(dtype=bool)
    wd_df["dividend"] = [
        wd_divs.get((r, p), np.nan) for r, p in zip(wd_df["race_id"], wd_df["pair"], strict=True)
    ]
    return {wq.QUINELLA: qn_df, wq.WIDE: wd_df, "runners": runners}


def render_report(
    result: wq.WideQuinellaResult,
    spec: Mapping[str, Any],
    counts: Mapping[str, Any],
    about: Mapping[str, str],
) -> str:
    overall_c = result.comparison[result.comparison["period"] == wq.ALL]
    lines = [
        f"# Wide and Quinella pair-pool study (Japan, #{wq.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Pool-blended pair "
        "probabilities combine #1307's finishing-order backbone with each pool's own board at "
        "BET and T-3; Wide expected dividends are priced structurally via JRA stake-back-share "
        "implied shares summed over third-placer probabilities + prior-fold kappa calibration. "
        "Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Paired pair log loss gain (all scored quarters)",
        "",
        markdown_table(overall_c),
        "",
        "## Money rows across EV margin grid (all scored quarters, flat ¥100)",
        "",
        markdown_table(result.returns),
        "",
        "## Data",
        "",
        markdown_table([{"decision": d, **v} for d, v in counts.items()]),
        "",
        "## Blend alpha fits by quarter",
        "",
        markdown_table(result.fits),
        "",
        "## Exported OOF pair tables",
        "",
        markdown_table(result.artifacts),
    ]
    return "\n".join(lines) + "\n"


def _failed_records(
    error: str, git_sha: str, builds: dict[str, str], spec: Mapping[str, Any]
) -> list[RunRecord]:
    scored_qs = list(spec.get("scored_quarters") or spec["quarters"][1:])
    fold_scheme = (
        f"expanding_quarterly:{scored_qs[0]}-{scored_qs[-1]}"
        if scored_qs
        else "expanding_quarterly"
    )
    return [
        RunRecord(
            hypothesis_id=str(spec["hypothesis_id"]),
            family_id=str(spec["family_id"]),
            variant=f"{pool}:{variant}:m{float(margin):.2f}:{d}",
            ticket=int(spec["ticket"]),
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=fold_scheme,
            components={"model": "wide_quinella", "pool": pool, "variant": variant},
            params={"decision": d, "pool": pool, "variant": variant, "margin": float(margin)},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for d in spec["decisions"]
        for pool in spec["pools"]
        for variant in wq.VARIANTS
        for margin in spec["margins"]
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    ordering_model_dir: Path | None = None,
    ordering_family_id: str = "japan-gbm-blend-pl-v1",
    ordering_name: str | None = None,
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, dict[str, pd.DataFrame]]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = (
        study_spec(ordering_family_id=ordering_family_id, ordering_name=ordering_name)
        if spec is None
        else spec
    )
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(wq.FAMILY_ID, spec)
    say = log or (lambda _m: None)
    builds: dict[str, str] = {}
    try:
        if load is None:
            resolved_ordering = (
                ordering_name
                if ordering_name is not None
                else resolve_chosen_ordering(ordering_family_id, registry=registry)
            )
            builds = _frame_builds(spec)
            model_root = (
                paths.data_dir() / "features" / "japan" / "models" / "gbm_softmax"
                if ordering_model_dir is None
                else Path(ordering_model_dir)
            )
            data = {
                d: _load_decision_data(
                    spec,
                    d,
                    model_root=model_root,
                    family_id=ordering_family_id,
                    ordering=resolved_ordering,
                    registry=registry,
                )
                for d in spec["decisions"]
            }
        else:
            data = load(spec)
        counts = {
            d: {
                "quinella_rows": len(data[d][wq.QUINELLA]),
                "wide_rows": len(data[d][wq.WIDE]),
            }
            for d in spec["decisions"]
        }
        say(f"pair frames: {json.dumps(counts, sort_keys=True)}")
        result = wq.score_study(
            data,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
        )
    except Exception as exc:
        registry.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec))
        raise
    about = {
        "family": f"`{wq.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": wq.HYPOTHESIS_ID,
        "ordering": f"`{spec['ordering_ref']}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "wide-quinella"
    stem = f"{wq.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, counts, about), sources=SOURCES
    )
    for name in ("comparison", "returns", "fits", "artifacts"):
        getattr(result, name).to_parquet(folder / f"{stem}-{name}.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def wide_quinella_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    ordering_model_dir: Annotated[
        Path | None,
        typer.Option("--ordering-model-dir", help="Root dir of exported #1307 ordering parquets."),
    ] = None,
    ordering_family_id: Annotated[
        str, typer.Option("--ordering-family-id", help="Upstream #1307 family id.")
    ] = "japan-gbm-blend-pl-v1",
    ordering_name: Annotated[
        str | None,
        typer.Option(
            "--ordering-name",
            help=(
                "Optional upstream #1307 ordering; defaults to the best top-3 ordering at runtime."
            ),
        ),
    ] = None,
) -> None:
    """Run #1344: Wide and Quinella pair-pool study at BET and T-3."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        ordering_model_dir=ordering_model_dir,
        ordering_family_id=ordering_family_id,
        ordering_name=ordering_name,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": wq.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
