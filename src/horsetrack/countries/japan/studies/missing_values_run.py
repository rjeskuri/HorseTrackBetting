"""The real run of the missing-value study on the feature store (#1215; feature-spec 1.2 step 7).

`studies.missing_values` holds the machinery; this module feeds it the store and records the run.

- `study_spec()`: `missing_values.build_spec` with this run's frozen choices: the wave-1 families
  `FAMILIES` (a pre-registered handful of each concept's numeric features), their menus `MENU`
  (simplest first; neutral only for market, whose moves, velocities and log gaps have the natural
  neutral 0), `missing_values.DEV_QUARTERS`, the decision T-10, `PENALTY_GRID`, `INNER_SPLITS`,
  D9's embargo (`config/folds.yaml`) and D7's bootstrap (`config/scoring.yaml`) with
  `BOOTSTRAP_SEED`, plus the data rules under "data".
- `load_eligible(spec, counts)` -> (frame, dropped), and `load_frame(spec, counts)`, its frame
  only: per year from 2003 to the last quarter's, the store files of market, jrdb and form at the
  decision (`<store>/<concept>/<decision>/<YYYY>.parquet`, column-scoped, holdout days dropped in
  the scan) and the frame's runs for the outcome (`finish_pos`, `venue`, through
  `holdout.development_filter`). The as-of market q is the market concept's Win share at the
  decision (`win_ln_share_t10` at T-10: models read only the store, spec 3), renormalised over the
  race's runners holding one. Races are kept or dropped by `drop_ineligible`; `counts` gets the
  totals ("races_under_two_shares" (a), "races_without_winner" (b)).
- `drop_ineligible(frame, share)` -> (kept, dropped): the study's race eligibility, the owner's
  decision of 2026-12-07 (#1292; feature-spec 1.2). A runner is a row when it holds a share at the
  decision; a race is dropped (a) "under_two_prices" when fewer than two of its runners hold one
  (none at all included), checked first, or (b) "winner_unpriced" when two or more do and no winner
  is among them (a race with no winner at all included). (b) depends on the result and is known to
  bias returns upward (52 of 80,409 races in #1240); it is kept knowingly. `dropped` has one row
  per dropped race (race_id, quarter "YYYYQn", reason), for later studies (#1294, #1278) too.
- `dropped_by_quarter(dropped)` / `render_dropped(dropped)`: the count per quarter and reason, and
  the report section every missing-value study report carries (this run's, wave 2's, T-3's).
- `run_study(...)`: refuses an `out_dir` inside the repository, freezes the spec with
  `registry.freeze_family` before `load(spec)` is called, scores (`missing_values.score_study`, one
  record per family x variant x quarter, marked with the licensed sources) and writes the private
  report through `write_report` under `out_dir`. A failure after the freeze appends a failed
  record per family and re-raises. The holdout is never opened.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.store import MINUTES, development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")  # the store's market, jrdb and form inputs (D21)
DECISION = "T-10"
FIRST_YEAR = 2003  # the store's first built year: the expanding training starts here
FAMILIES = {
    "market": [
        "win_phase_open_morning",
        "win_phase_morning_t60",
        "win_phase_t60_t20",
        "win_phase_t20_t10",
        "win_velocity_10m",
        "xp_place_lo_gap_d",
        "xp_quinella_gap_d",
        "xp_wide_gap_d",
    ],
    "jrdb": [
        "jrdb_kyi_idm",
        "jrdb_kyi_total_index",
        "jrdb_kyi_jockey_index",
        "jrdb_kyi_info_index",
        "jrdb_kyi_training_index",
        "jrdb_kyi_ten_index",
        "jrdb_base_odds_log_ratio",
        "jrdb_idm_rank_gap",
    ],
    "form": [
        "last1_finish_pct",
        "last1_ln_odds",
        "last1_figure",
        "form_finish_pct_decayed",
        "form_figure_decayed",
        "form_vs_market_decayed",
        "figure_trend",
        "style_early_pct",
    ],
}
_FLAGGED = ["fold_mean", "median", "race_mean"]
MENU = {
    "market": [*_FLAGGED, "neutral", "native_nan"],
    "jrdb": [*_FLAGGED, "native_nan"],
    "form": [*_FLAGGED, "native_nan"],
}
NEUTRAL = {"market": dict.fromkeys(FAMILIES["market"], 0.0)}
PENALTY_GRID = (1.0, 100.0, 10000.0)
INNER_SPLITS = 2
BOOTSTRAP_SEED = 1215
Q_BANDS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 1.0)
RUN_COLUMNS = ("race_id", "horse_id", "race_date", "venue", "finish_pos")
DATA_RULES = {
    "store": "feature store <concept>/<decision>/<YYYY>.parquet, development days only",
    "q": "exp(win_ln_share_t<minutes>) of the market concept, renormalised over the race's "
    "runners holding one",
    "rows": "runners with a Win share at the decision; races with at least two such runners "
    "and a winner among them",
    "won": "frame long/runs finish_pos == 1 (dead heats co-win)",
    "meeting": "race_date x venue",
    "years": f"{FIRST_YEAR} to the last development quarter's year",
}


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def bootstrap_settings() -> dict:
    """D7's bootstrap from config/scoring.yaml, with this study's fixed seed."""
    boot = load_country_yaml(COUNTRY, "scoring")["bootstrap"]
    if boot["cluster_unit"] != "meeting" or boot["sided"] != "one-sided":
        raise ValueError(f"this study implements meeting clusters, one-sided; scoring.yaml: {boot}")
    return {"n_boot": int(boot["n_boot"]), "level": float(boot["level"]), "seed": BOOTSTRAP_SEED}


def study_spec() -> dict:
    spec = ms.build_spec(
        families=FAMILIES,
        menu=MENU,
        neutral=NEUTRAL,
        quarters=ms.DEV_QUARTERS,
        decision=DECISION,
        penalty_grid=PENALTY_GRID,
        inner_splits=INNER_SPLITS,
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        bootstrap=bootstrap_settings(),
    )
    return spec | {"sources": list(SOURCES), "data": dict(DATA_RULES)}


# ---------------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------------


def _q_feature(decision: str) -> str:
    return f"win_ln_share_t{MINUTES[decision]}"


def _years(spec: dict) -> list[int]:
    return list(range(FIRST_YEAR, max(int(q[:4]) for q in spec["quarters"]) + 1))


def _read(path: Path, columns: list[str], keep) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    return pq.read_table(path, columns=columns, filters=keep).to_pandas()


def store_builds(spec: dict) -> dict[str, str]:
    """Each concept's build identity at the decision and the runs table's: hashes over the
    manifests and build records of the years read."""
    years = [str(y) for y in _years(spec)]
    builds = {}
    for concept in ("market", *spec["families"]):
        manifest = store_dir() / concept / spec["decision"] / "manifest.json"
        if not manifest.is_file():
            continue
        entries = json.loads(manifest.read_text("utf-8")).get("years", {})
        digest = hashlib.sha256(
            json.dumps({y: entries.get(y, {}).get("sha256") for y in years}).encode()
        ).hexdigest()[:16]
        builds[f"store_{concept}"] = f"{concept}/{spec['decision']}/{years[0]}-{years[-1]}@{digest}"
    digest = hashlib.sha256()
    for y in years:
        record = frame_dir() / "_build" / f"runs-{y}.json"
        digest.update(record.read_bytes() if record.is_file() else b"no record")
    builds["frame_runs"] = f"long/runs/{years[0]}-{years[-1]}@{digest.hexdigest()[:16]}"
    return dict(sorted(builds.items()))


UNDER_TWO_PRICES = "under_two_prices"  # (a): fewer than two runners priced at the decision
WINNER_UNPRICED = "winner_unpriced"  # (b): two or more priced, no winner among them
DROP_REASONS = (UNDER_TWO_PRICES, WINNER_UNPRICED)


def drop_ineligible(frame: pd.DataFrame, share: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The owner's eligibility rule of 2026-12-07 (module docstring): `frame` has one row per
    runner with race_id, race_date, won and `share` (non-finite: no price at the decision).
    Returns the priced rows of the kept races (columns unchanged) and one row per dropped race
    (race_id, quarter, reason), (a) checked before (b)."""
    priced = np.isfinite(frame[share].to_numpy(dtype=float))
    won = frame["won"].fillna(False).to_numpy(dtype=bool)
    per_race = (
        pd.DataFrame(
            {
                "race_id": frame["race_id"].to_numpy(),
                "race_date": pd.to_datetime(frame["race_date"]).to_numpy(),
                "priced": priced,
                "priced_winner": priced & won,
            }
        )
        .groupby("race_id", sort=False)
        .agg(
            race_date=("race_date", "first"),
            priced=("priced", "sum"),
            priced_winner=("priced_winner", "any"),
        )
    )
    reason = np.where(
        per_race["priced"].to_numpy() < 2,
        UNDER_TWO_PRICES,
        np.where(per_race["priced_winner"].to_numpy(dtype=bool), "", WINNER_UNPRICED),
    )
    out = reason != ""
    dropped = pd.DataFrame(
        {
            "race_id": per_race.index[out].to_numpy(),
            "quarter": per_race["race_date"][out].dt.to_period("Q").astype(str).to_numpy(),
            "reason": reason[out],
        },
        columns=["race_id", "quarter", "reason"],
    )
    dropped = dropped.sort_values(["quarter", "reason", "race_id"], kind="stable")
    kept = frame[priced & ~frame["race_id"].isin(dropped["race_id"]).to_numpy()]
    return kept, dropped.reset_index(drop=True)


def dropped_by_quarter(dropped: pd.DataFrame) -> pd.DataFrame:
    """The dropped races per quarter, one column per reason (zeros included)."""
    table = (
        pd.crosstab(dropped["quarter"], dropped["reason"])
        .reindex(columns=list(DROP_REASONS), fill_value=0)
        .sort_index()
    )
    return table.rename_axis(index="quarter", columns=None).reset_index()


def render_dropped(dropped: pd.DataFrame | None) -> list[str]:
    """The report section listing the dropped races by reason per quarter, then race by race."""
    lines = [
        "## Dropped races by reason and quarter",
        "",
        "The owner's eligibility rule (2026-12-07, #1292; feature-spec 1.2): a race is dropped "
        f"when (a) `{UNDER_TWO_PRICES}`: fewer than two runners hold a Win share at the "
        f"decision, or (b) `{WINNER_UNPRICED}`: two or more do and no winner is among them. "
        "(b) depends on the result and biases returns upward; it is kept knowingly.",
        "",
    ]
    if dropped is None:
        return [*lines, "Handed frame: its dropped races are the caller's and not listed here.", ""]
    return [
        *lines,
        markdown_table(dropped_by_quarter(dropped)),
        "",
        "### The dropped races",
        "",
        markdown_table(dropped),
        "",
    ]


def load_frame(spec: dict, counts: dict | None = None) -> pd.DataFrame:
    """The study frame from the store (module docstring); `counts` (if given) gets what was kept."""
    return load_eligible(spec, counts)[0]


def load_eligible(spec: dict, counts: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The study frame and its dropped races (`drop_ineligible`) from the store (module
    docstring); `counts` (if given) gets what was kept."""
    decision = spec["decision"]
    q_col = _q_feature(decision)
    families = spec["families"]
    parts = []
    for year in _years(spec):
        keep = development_days(date(year, 1, 1), date(year, 12, 31))
        base = store_dir()
        frame = _read(
            base / "market" / decision / f"{year}.parquet",
            [*KEYS, "race_date", q_col, *families.get("market", [])],
            keep,
        )
        for concept, columns in families.items():
            if concept == "market":
                continue
            other = _read(base / concept / decision / f"{year}.parquet", [*KEYS, *columns], keep)
            frame = frame.merge(other, on=list(KEYS), how="left", validate="one_to_one")
        runs = _read(
            frame_dir() / "long" / "runs" / f"{year}.parquet",
            list(RUN_COLUMNS),
            development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
        ).drop(columns="race_date")
        frame = frame.merge(runs, on=list(KEYS), how="left", validate="one_to_one")
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    tally = {"store_rows": len(frame), "store_races": int(frame["race_id"].nunique())}

    tally["rows_without_share"] = int((~np.isfinite(frame[q_col].to_numpy(dtype=float))).sum())
    frame["won"] = (pd.to_numeric(frame["finish_pos"], errors="coerce") == 1).to_numpy()
    frame, dropped = drop_ineligible(frame, q_col)
    frame = frame.copy()
    tally["races_under_two_shares"] = int((dropped["reason"] == UNDER_TWO_PRICES).sum())
    tally["races_without_winner"] = int((dropped["reason"] == WINNER_UNPRICED).sum())
    share = np.exp(frame[q_col].to_numpy(dtype=float))
    codes = pd.factorize(frame["race_id"].to_numpy())[0]
    frame["q"] = share / np.bincount(codes, weights=share)[codes]
    frame["race_date"] = pd.to_datetime(frame["race_date"])
    frame["meeting_id"] = (
        frame["race_date"].dt.strftime("%Y-%m-%d") + ":" + frame["venue"].astype(str)
    )
    columns = [c for cols in families.values() for c in cols]
    frame = frame.sort_values(["race_date", "race_id", "horse_id"], kind="stable")
    frame = frame[["race_id", "race_date", "meeting_id", "won", "q", *columns]].reset_index(
        drop=True
    )
    frame[columns] = frame[columns].astype(float)
    tally |= {
        "model_rows": len(frame),
        "model_races": int(frame["race_id"].nunique()),
        "first_day": str(frame["race_date"].min().date()),
        "last_day": str(frame["race_date"].max().date()),
    }
    if counts is not None:
        counts.update(tally)
    return frame, dropped


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def coverage(frame: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """The coverage panel per family by year and by market band."""
    frame = frame.assign(
        year=pd.to_datetime(frame["race_date"]).dt.year,
        q_band=pd.cut(frame["q"], list(Q_BANDS)).astype(str),
    )
    panels = []
    for family, columns in spec["families"].items():
        for by in ("year", "q_band"):
            panel = ms.coverage_panel(frame, columns, by=by).rename(columns={by: "group"})
            panels.append(panel.assign(family=family, by=by))
    out = pd.concat(panels, ignore_index=True)
    return out[["family", "by", *[c for c in out.columns if c not in ("family", "by")]]]


def calibration(result: ms.StudyResult) -> pd.DataFrame:
    """Mean p against the observed win rate per family x variant x band of the variant's own p
    (Q_BANDS), over each family's pooled out-of-sample predictions."""
    tables = []
    for family, pred in result.predictions.items():
        variants = [c.removeprefix("p_") for c in pred.columns if c.startswith("p_")]
        tables.append(ms.calibration_by_band(pred, variants, Q_BANDS).assign(family=family))
    if not tables:
        return pd.DataFrame(columns=["family", "variant", "p_band", "n", "mean_p", "win_rate"])
    out = pd.concat(tables, ignore_index=True)
    return out[["family", *[c for c in out.columns if c != "family"]]]


def render_report(
    result: ms.StudyResult,
    panel: pd.DataFrame,
    counts: dict,
    about: dict,
    *,
    ticket: int = ms.TICKET,
    dropped: pd.DataFrame | None = None,
) -> str:
    """The private report; `dropped` (from `load_eligible`; None for a handed frame) is listed
    in its dropped-races section."""
    table = result.table
    overall = table[table["period"] == "all"]
    by_quarter = table[(table["period"] != "all") & (table["subset"] == "all")]
    lines = [
        f"# Missing-value study, fill per family (Japan, #{ticket})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Gains are per-race winner "
        "log loss of the market (p = q at the decision) minus the variant's (positive: the "
        "variant is better), with the one-sided meeting-bootstrap bounds (D7).",
        "",
        "## Chosen fill per family",
        "",
        markdown_table([{"family": f, "fill": v} for f, v in result.chosen.items()]),
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        "## Data",
        "",
        markdown_table([counts]),
        "",
        *render_dropped(dropped),
        "## Paired gains over the market, all scored quarters",
        "",
        markdown_table(overall),
        "",
        "## Paired gains by quarter (all races)",
        "",
        markdown_table(by_quarter),
        "",
        "## Calibration by band (pooled out-of-sample; band of the variant's own p)",
        "",
        markdown_table(calibration(result)),
        "",
        "## Coverage panel",
        "",
        markdown_table(panel),
        "",
        "## Fits (ridge picked, inner-CV loss, coefficients)",
        "",
        markdown_table(result.fits),
        "",
        "## Failed family-quarters",
        "",
        markdown_table([{"family_quarter": k, "error": v} for k, v in result.failures.items()]),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    chosen: dict[str, str]
    failed: int


def _failed_records(error: str, git_sha: str, builds: dict[str, str], spec: dict) -> list:
    """One failed record per staged family, under the spec's family, hypothesis and ticket."""
    return [
        RunRecord(
            hypothesis_id=spec["hypothesis_id"],
            family_id=spec["family_id"],
            variant=f"{family}:none",
            ticket=spec["ticket"],
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=ms.fold_scheme(spec),
            components={"model": "condlogit"},
            params={"family": family, "stage": "run"},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
        for family in spec["families"]
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], pd.DataFrame] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Freeze, read, score, record, report (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(ms.FAMILY_ID, spec)  # before any store file is opened

    builds: dict[str, str] = {}
    counts: dict = {}
    dropped = None
    try:
        if load is None:
            builds = store_builds(spec)
            frame, dropped = load_eligible(spec, counts)
        else:
            frame = load(spec)
            counts = {"model_rows": len(frame), "model_races": int(frame["race_id"].nunique())}
        if log is not None:
            log(f"frame: {counts.get('model_rows')} rows, {counts.get('model_races')} races")
        result = ms.score_study(
            frame,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
        )
        panel = coverage(frame, spec)
    except Exception as exc:
        registry.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec))
        raise
    about = {
        "family": f"`{ms.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": ms.HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frame",
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report = write_report(
        out_dir / "missing-values" / f"{ms.FAMILY_ID}-{spec_hash[:16]}.md",
        render_report(result, panel, counts, about, dropped=dropped),
        sources=SOURCES,
    )
    return RunOutcome(
        spec_hash=spec_hash,
        report_path=report,
        chosen=dict(result.chosen),
        failed=len(result.failures),
    )
