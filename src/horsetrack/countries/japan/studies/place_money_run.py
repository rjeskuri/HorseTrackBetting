"""Real runner and CLI for #1343 (Place money test priced by JRA's co-placer dividend rule)."""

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
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import place_money as plm
from horsetrack.countries.japan.studies import win_return_run as wrr
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")
DECISIONS = ("BET", "T-3")
BOOTSTRAP_SEED = 1343
PLACE_ODDS_EDGES = (1.3, 1.8, 2.5, 3.5, 5.0, 8.0)


@dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path


def study_spec(
    *,
    place_member: str = "blend_place_gbm_pl",
    pl_ordering: str = "order_chosen_discounted",
    decisions: tuple[str, ...] = DECISIONS,
) -> dict[str, Any]:
    return plm.build_spec(
        decisions=decisions,
        quarters=wrr.scored_quarters()[2:],
        margins=plm.DEFAULT_MARGINS,
        odds_edges=PLACE_ODDS_EDGES,
        heavy_fav_share=plm.DEFAULT_HEAVY_FAV_SHARE,
        bootstrap=wrr.bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        upstream_ref={
            "place_family": "japan-place-model-v1",
            "place_member": place_member,
            "ordering_family": "japan-gbm-blend-pl-v1",
            "ordering": pl_ordering,
        },
    ) | {"sources": list(SOURCES)}


def _newest_subdir(root: Path, decision: str, *, family_id: str | None = None) -> Path:
    dec_dir = root / decision
    if not dec_dir.is_dir():
        raise FileNotFoundError(f"missing export dir: {dec_dir}")
    subs: list[Path] = []
    if family_id:
        subs = sorted(
            (p for p in dec_dir.iterdir() if p.is_dir() and p.name.startswith(f"{family_id}-")),
            key=lambda p: p.stat().st_mtime,
        )
    if not subs:
        subs = sorted(
            (p for p in dec_dir.iterdir() if p.is_dir() and not p.name.startswith("20")),
            key=lambda p: p.stat().st_mtime,
        )
    return subs[-1] if subs else dec_dir


def _load_decision_frame(
    spec: Mapping[str, Any],
    decision: str,
    *,
    place_root: Path,
    place_member: str,
    ordering_root: Path,
    pl_ordering: str,
) -> pd.DataFrame:
    p_base = _newest_subdir(place_root, decision, family_id=spec["upstream_ref"]["place_family"])
    o_base = _newest_subdir(
        ordering_root, decision, family_id=spec["upstream_ref"]["ordering_family"]
    )
    p_parts, o_parts = [], []
    for q in spec["quarters"]:
        pf = p_base / q / f"{place_member}-predictions.parquet"
        of = o_base / q / f"{pl_ordering}-top3.parquet"
        sf = o_base / q / f"{pl_ordering}-stages.json"
        if pf.is_file():
            p_parts.append(pd.read_parquet(pf))
        if of.is_file():
            odf = pd.read_parquet(of, columns=["race_id", "horse_id", "u"])
            g2, g3 = 1.0, 1.0
            if sf.is_file():
                meta = json.loads(sf.read_text(encoding="utf-8"))
                gammas = meta.get("gammas") or meta.get("gamma") or {}
                if isinstance(gammas, Mapping):
                    g2 = float(gammas.get("2", gammas.get("stage2", 1.0)))
                    g3 = float(gammas.get("3", gammas.get("stage3", 1.0)))
                elif isinstance(gammas, (list, tuple)) and len(gammas) >= 2:
                    g2, g3 = float(gammas[0]), float(gammas[1])
            odf["gamma_2"] = g2
            odf["gamma_3"] = g3
            o_parts.append(odf)
    if not p_parts or not o_parts:
        raise FileNotFoundError(f"missing #1342 or #1307 exports for {decision}")
    df = pd.concat(p_parts, ignore_index=True)
    ord_df = pd.concat(o_parts, ignore_index=True)
    for t in (df, ord_df):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)
    df = df.merge(ord_df, on=list(KEYS), how="inner", validate="one_to_one")

    # Attach displayed Place [lo, hi] from tn_late_t<k> / board_t<k>, Win share, dividends, jump
    years = sorted({int(q[:4]) for q in spec["quarters"]})
    cp = "t3" if decision == "T-3" else "t2"
    run_parts, yp_parts, b_parts, card_parts = [], [], [], []
    for year in years:
        start, end = date(year, 1, 1), date(year, 12, 31)
        runs = wrr._read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            [*KEYS, "venue", "finish_pos", "is_scratched"],
            development_filter(COUNTRY, start, end),
        )
        run_parts.append(runs)
        races = runs["race_id"].astype(str).unique().tolist()
        yp = wrr._read(
            frame_dir() / "runners" / "y_price" / f"{year}.parquet",
            [*KEYS, "y_place_dividend"],
            ds.field("race_id").isin(races),
        )
        yp_parts.append(yp)

        # Prefer tn_late_t<k> (Team-Nave), fall back to board_t<k> (JRA-VAN)
        tn_path = frame_dir() / "runners" / f"tn_late_{cp}" / f"{year}.parquet"
        jv_path = frame_dir() / "runners" / f"board_{cp}" / f"{year}.parquet"
        b_df = None
        if tn_path.is_file():
            b_df = (
                pq.read_table(
                    tn_path,
                    columns=[
                        *KEYS,
                        f"tn_late_{cp}_win_odds",
                        f"tn_late_{cp}_place_lo",
                        f"tn_late_{cp}_place_hi",
                    ],
                    filters=[("race_id", "in", races)],
                )
                .to_pandas()
                .rename(
                    columns={
                        f"tn_late_{cp}_win_odds": "win_odds_b",
                        f"tn_late_{cp}_place_lo": "pl_lo_b",
                        f"tn_late_{cp}_place_hi": "pl_hi_b",
                    }
                )
            )
        if jv_path.is_file():
            jv = (
                pq.read_table(
                    jv_path,
                    columns=[
                        *KEYS,
                        f"board_{cp}_win_odds",
                        f"board_{cp}_place_lo",
                        f"board_{cp}_place_hi",
                    ],
                    filters=[("race_id", "in", races)],
                )
                .to_pandas()
                .rename(
                    columns={
                        f"board_{cp}_win_odds": "win_odds_jv",
                        f"board_{cp}_place_lo": "pl_lo_jv",
                        f"board_{cp}_place_hi": "pl_hi_jv",
                    }
                )
            )
            if b_df is not None:
                b_df = b_df.merge(jv, on=list(KEYS), how="outer")
                b_df["win_odds_b"] = b_df["win_odds_b"].fillna(b_df["win_odds_jv"])
                b_df["pl_lo_b"] = b_df["pl_lo_b"].fillna(b_df["pl_lo_jv"])
                b_df["pl_hi_b"] = b_df["pl_hi_b"].fillna(b_df["pl_hi_jv"])
                b_df = b_df[[*KEYS, "win_odds_b", "pl_lo_b", "pl_hi_b"]]
            else:
                b_df = jv.rename(
                    columns={
                        "win_odds_jv": "win_odds_b",
                        "pl_lo_jv": "pl_lo_b",
                        "pl_hi_jv": "pl_hi_b",
                    }
                )
        if b_df is not None:
            b_parts.append(b_df)

        card_path = frame_dir() / "runners" / "card" / f"{year}.parquet"
        if card_path.is_file():
            names = pq.read_schema(card_path).names
            surf_col = next((c for c in ("surface", "track_type") if c in names), None)
            if surf_col:
                card = (
                    pq.read_table(
                        card_path, columns=["race_id", surf_col], filters=[("race_id", "in", races)]
                    )
                    .to_pandas()
                    .drop_duplicates("race_id")
                )
                card = card.rename(columns={surf_col: "surface_raw"})
                card_parts.append(card)

    runs_all = pd.concat(run_parts, ignore_index=True)
    yp_all = pd.concat(yp_parts, ignore_index=True)
    for t in (runs_all, yp_all):
        t["race_id"] = t["race_id"].astype(str)
        t["horse_id"] = t["horse_id"].astype(str)
    df = df.merge(runs_all, on=list(KEYS), how="left", validate="one_to_one")
    df = df.merge(yp_all, on=list(KEYS), how="left", validate="one_to_one")
    if b_parts:
        b_all = pd.concat(b_parts, ignore_index=True)
        b_all["race_id"] = b_all["race_id"].astype(str)
        b_all["horse_id"] = b_all["horse_id"].astype(str)
        df = df.merge(b_all, on=list(KEYS), how="left", validate="one_to_one")
        df["place_lo_d"] = pd.to_numeric(df["pl_lo_b"], errors="coerce").fillna(df["place_lo_d"])
        df["place_hi_d"] = pd.to_numeric(df["pl_hi_b"], errors="coerce")
        win_o = pd.to_numeric(df["win_odds_b"], errors="coerce")
        inv_w = np.where(win_o > 0, 1.0 / win_o, 0.0)
        df["win_share_d"] = inv_w / df.groupby("race_id")["win_odds_b"].transform(
            lambda s: np.nansum(1.0 / s[s > 0])
        )
    else:
        df["place_hi_d"] = np.nan
        df["win_share_d"] = df["q_place"] / df["k_places"]

    if card_parts:
        c_all = pd.concat(card_parts, ignore_index=True).drop_duplicates("race_id")
        c_all["race_id"] = c_all["race_id"].astype(str)
        df = df.merge(c_all, on="race_id", how="left")
        df["is_jump"] = (
            df["surface_raw"]
            .astype(str)
            .str.lower()
            .isin(["jump", "obstacle", "steeplechase", "障害"])
        )
    else:
        df["is_jump"] = False

    df["meeting_id"] = (
        pd.to_datetime(df["race_date"]).dt.strftime("%Y-%m-%d") + ":" + df["venue"].astype(str)
    )
    finish = pd.to_numeric(df["finish_pos"], errors="coerce").to_numpy(float)
    df["placed"] = np.isfinite(finish) & (finish >= 1) & (finish <= df["k_places"].to_numpy(int))
    df["place_dividend"] = pd.to_numeric(df["y_place_dividend"], errors="coerce")
    df["starter"] = ~df["is_scratched"].fillna(False).to_numpy(dtype=bool)
    return df


def render_report(
    result: plm.PlaceMoneyResult, spec: Mapping[str, Any], about: Mapping[str, str]
) -> str:
    lines = [
        f"# Place money test priced by JRA co-placer dividend rule (Japan, #{plm.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Implied Place shares are "
        "recovered odds-only from `[lo, hi]`, combined with #1307 finishing-order co-placer "
        "probabilities via `core.pricing.stake_back_share_dividend`, and drift-calibrated strictly "
        "on prior folds. Jump races and floor-bound pools are excluded. Nothing is adopted.",
        "",
        *(f"- {k}: {v}" for k, v in about.items()),
        "",
        f"Frozen counted variants: {result.variant_count}.",
        "",
        "## Place money rows (flat ¥100 when EV >= 1 + m)",
        "",
        markdown_table(result.returns),
        "",
        "## Exported calibrated Place (EV, SD_ticket) tables",
        "",
        markdown_table(result.artifacts),
    ]
    return "\n".join(lines) + "\n"


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    place_model_dir: Path | None = None,
    place_member: str = "blend_place_gbm_pl",
    ordering_model_dir: Path | None = None,
    pl_ordering: str = "order_chosen_discounted",
    spec: dict[str, Any] | None = None,
    load: Callable[[dict[str, Any]], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec(place_member=place_member, pl_ordering=pl_ordering) if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(plm.FAMILY_ID, spec)
    if load is None:
        p_root = (
            paths.data_dir() / "features" / "japan" / "models" / "place_model"
            if place_model_dir is None
            else Path(place_model_dir)
        )
        o_root = (
            paths.data_dir() / "features" / "japan" / "models" / "gbm_softmax"
            if ordering_model_dir is None
            else Path(ordering_model_dir)
        )
        frames = {
            d: _load_decision_frame(
                spec,
                d,
                place_root=p_root,
                place_member=place_member,
                ordering_root=o_root,
                pl_ordering=pl_ordering,
            )
            for d in spec["decisions"]
        }
    else:
        frames = load(spec)
    result = plm.score_study(
        frames, spec=spec, registry=registry, git_sha=git_sha, sources=SOURCES, log=log
    )
    about = {
        "family": f"`{plm.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": plm.HYPOTHESIS_ID,
        "upstream": f"`{spec['upstream_ref']}`",
        "git": git_sha,
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "place-money"
    stem = f"{plm.FAMILY_ID}-{spec_hash[:16]}"
    report = write_report(
        folder / f"{stem}.md", render_report(result, spec, about), sources=SOURCES
    )
    for name in ("returns", "artifacts"):
        getattr(result, name).to_parquet(folder / f"{stem}-{name}.parquet", index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report)


def place_money_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
    place_model_dir: Annotated[
        Path | None, typer.Option("--place-model-dir", help="Root dir of #1342 Place exports.")
    ] = None,
    place_member: Annotated[
        str, typer.Option("--place-member", help="#1342 winning Place member.")
    ] = "blend_place_gbm_pl",
    ordering_model_dir: Annotated[
        Path | None,
        typer.Option("--ordering-model-dir", help="Root dir of #1307 ordering exports."),
    ] = None,
    pl_ordering: Annotated[
        str, typer.Option("--pl-ordering", help="#1307 ordering name.")
    ] = "order_chosen_discounted",
) -> None:
    """Run #1343: Place money test priced by JRA's co-placer dividend rule at BET and T-3."""
    outcome = run_study(
        out_dir=out,
        registry=default_registry(COUNTRY),
        place_model_dir=place_model_dir,
        place_member=place_member,
        ordering_model_dir=ordering_model_dir,
        pl_ordering=pl_ordering,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    typer.echo(
        json.dumps(
            {
                "family_id": plm.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
            },
            indent=2,
        )
    )
