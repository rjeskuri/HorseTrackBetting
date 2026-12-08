"""The real run of the final-odds forecast study on the feature store (#1293).

`studies.final_odds` holds the machinery; this module feeds it the store and records the run.

- `study_spec(decision="BET")`: `final_odds.build_spec` with the run's frozen choices: every feature
  of the feature registry not after d at the decision (`study_features`; the whole store: every
  concept, the market concept's levels, ranks, moves, phases, late tier and cross-pool features up
  to d), each with its concept's declared fill at the decision (`Concept.fill_at`); the late
  features, the market features carrying `Reason.SOURCE_NOT_YET_EXISTING` (recent-only from
  2020-09-26); `final_odds.study_quarters(DATA_END)` (2021Q1 to 2026Q3); D9's embargo
  (`config/folds.yaml`); `PENALTY_GRID`, `LATE_FACTOR`, `ROUNDS_GRID`, `GBM_PARAMS`, `INNER_SPLITS`
  and D7's bootstrap with `BOOTSTRAP_SEED`, plus the sources and the data rules. Each decision is
  its own family; BET (post - 66 s) is the benchmark.
- `load_frame(spec, counts)` -> (frame, dropped): per year from 2003 to the last quarter's end, the
  store files of every concept at the decision (`<store>/<concept>/<decision>/<YYYY>.parquet`,
  column-scoped, holdout days dropped in the scan; numeric features as float32, codes as
  categoricals), the frame's runs (`finish_pos`, `venue`, through `holdout.development_filter`) and
  y_price's `y_final_win_odds` for those rows' races. ln_final_share (`final_odds.ln_final_share`
  over the race's runners), ln_share_d (`final_odds.ln_share_at_d`), won (finish_pos 1, dead heats
  co-win) and the meeting (race_date x venue); races kept or dropped by
  `missing_values_run.drop_ineligible` on ln_share_d (#1292's rule).
- `run_study(...)`: refuses an `out_dir` inside the repository, freezes the spec with
  `registry.freeze_family` before `load(spec)` is called, scores (`final_odds.score_study`, one
  record per variant x quarter, marked with the licensed sources), writes the private report through
  `write_report` under `out_dir` and exports every fold (`final_odds.export_folds`). A failure after
  the freeze appends a failed record per variant and re-raises. The holdout is never opened.

`python -m horsetrack.countries.japan.studies.final_odds_run --decision BET` runs it on the
country's registry.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.registry import Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features import registry as features
from horsetrack.countries.japan.features.store import development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.models import final_odds as fm
from horsetrack.countries.japan.studies import final_odds as fs
from horsetrack.countries.japan.studies.missing_values_run import (
    UNDER_TWO_PRICES,
    WINNER_UNPRICED,
    bootstrap_settings,
    drop_ineligible,
    render_dropped,
)
from horsetrack.countries.japan.studies.speed_run import markdown_table

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")  # the store's inputs and the final prices (D21)
FIRST_YEAR = 2003  # the store's first built year: the expanding training starts here
DATA_END = date(2026, 11, 27)  # the last day before the holdout's start (2026-11-28)
PENALTY_GRID = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
LATE_FACTOR = 10.0  # the late tier's penalty multiple; untuned: no early inner split holds it
ROUNDS_GRID = (25, 50, 100, 200)
GBM_PARAMS = {
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.5,
    "lambda_l2": 10.0,
    "max_bin": 63,
    "seed": 1293,
}
INNER_SPLITS = 2
BOOTSTRAP_SEED = 1293
LEVELS = {
    "BET": ("win_ln_share_t5", "win_phase_t5_d", "win_ln_share_t2"),
    "T-3": ("win_ln_share_t3",),
    "T-10": ("win_ln_share_t10",),
}
RUN_COLUMNS = ("race_id", "horse_id", "race_date", "venue", "finish_pos")
DATA_RULES = {
    "store": "feature store <concept>/<decision>/<YYYY>.parquet, development days only, "
    "2003 to the last quarter's end",
    "ln_share_d": "models.final_odds.ln_share_at_d on the market concept",
    "ln_final_share": "ln of (1/O) / sum (1/O) over the race's runners priced at the close, "
    "O = frame y_price y_final_win_odds",
    "rows": "runners with a share at d; races with at least two such runners and a winner among "
    "them (missing_values_run.drop_ineligible, #1292)",
    "won": "frame long/runs finish_pos == 1 (dead heats co-win)",
    "meeting": "race_date x venue",
}


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def study_features(decision: str, registry: features.Registry | None = None) -> list[str]:
    """Every registered feature, in concept order, that needs no board after d."""
    registry = features.default_registry() if registry is None else registry
    return [
        f.name
        for c in registry.concepts()
        for f in registry.concept(c).features
        if not fm.after_d(f.name, decision)
    ]


def study_spec(decision: str = "BET") -> dict:
    registry = features.default_registry()
    names = study_features(decision, registry)
    market = {f.name: f for f in registry.concept("market").features}
    late = [
        n
        for n in names
        if n in market and features.Reason.SOURCE_NOT_YET_EXISTING in market[n].reasons
    ]
    fills = {}
    for n in names:
        fill = registry.concept(registry.feature(n).concept).fill_at(decision)
        fills[n] = (fill or features.Fill.FOLD_MEAN).value
    spec = fs.build_spec(
        decision=decision,
        features=names,
        late_features=late,
        quarters=fs.study_quarters(DATA_END),
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        penalty_grid=PENALTY_GRID,
        late_factor=LATE_FACTOR,
        rounds_grid=ROUNDS_GRID,
        gbm_params=GBM_PARAMS,
        inner_splits=INNER_SPLITS,
        bootstrap=bootstrap_settings() | {"seed": BOOTSTRAP_SEED},
        fills=fills,
    )
    return spec | {"sources": list(SOURCES), "data": dict(DATA_RULES)}


# ---------------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------------


def _last_day(spec: dict) -> date:
    return pd.Period(max(spec["quarters"]), freq="Q").end_time.date()


def _years(spec: dict) -> list[int]:
    return list(range(FIRST_YEAR, _last_day(spec).year + 1))


def _concepts(spec: dict) -> dict[str, list[str]]:
    registry = features.default_registry()
    by: dict[str, list[str]] = {"market": []}
    for name in spec["features"]:
        by.setdefault(registry.feature(name).concept, []).append(name)
    by["market"] += [c for c in LEVELS[spec["decision"]] if c not in by["market"]]
    return by


def store_builds(spec: dict) -> dict[str, str]:
    """Each concept's build identity at the decision, the runs' and y_price's: hashes over the
    manifests and build records of the years read."""
    years = [str(y) for y in _years(spec)]
    builds = {}
    for concept in _concepts(spec):
        manifest = store_dir() / concept / spec["decision"] / "manifest.json"
        if not manifest.is_file():
            continue
        entries = json.loads(manifest.read_text("utf-8")).get("years", {})
        digest = hashlib.sha256(
            json.dumps({y: entries.get(y, {}).get("sha256") for y in years}).encode()
        ).hexdigest()[:16]
        builds[f"store_{concept}"] = f"{concept}/{spec['decision']}/{years[0]}-{years[-1]}@{digest}"
    for block, folder in (("runs", "long/runs"), ("y_price", "runners/y_price")):
        digest = hashlib.sha256()
        for y in years:
            record = frame_dir() / "_build" / f"{block}-{y}.json"
            digest.update(record.read_bytes() if record.is_file() else b"no record")
        builds[f"frame_{block}"] = f"{folder}/{years[0]}-{years[-1]}@{digest.hexdigest()[:16]}"
    return dict(sorted(builds.items()))


def _read(path: Path, columns: list[str], keep) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    return pq.read_table(path, columns=columns, filters=keep).to_pandas(ignore_metadata=True)


def _year(spec: dict, year: int, by: dict[str, list[str]]) -> pd.DataFrame:
    """One year's rows: the store's columns at the decision, the outcome and the meeting."""
    decision, base = spec["decision"], store_dir()
    start, end = date(year, 1, 1), min(date(year, 12, 31), _last_day(spec))
    keep = development_days(start, end)
    frame = _read(
        base / "market" / decision / f"{year}.parquet", [*KEYS, "race_date", *by["market"]], keep
    )
    for concept, columns in by.items():
        if concept == "market" or not columns:
            continue
        other = _read(base / concept / decision / f"{year}.parquet", [*KEYS, *columns], keep)
        if (
            len(other) == len(frame)
            and (other[list(KEYS)].to_numpy() == frame[list(KEYS)].to_numpy()).all()
        ):
            frame = pd.concat([frame, other[columns]], axis=1)
        else:
            frame = frame.merge(other, on=list(KEYS), how="left", validate="one_to_one")
    runs = _read(
        frame_dir() / "long" / "runs" / f"{year}.parquet",
        list(RUN_COLUMNS),
        development_filter(COUNTRY, start, end),
    ).drop(columns="race_date")
    races = frame["race_id"].astype(str).unique().tolist()  # y_price has no race_date
    prices = _read(
        frame_dir() / "runners" / "y_price" / f"{year}.parquet",
        [*KEYS, "y_final_win_odds"],
        ds.field("race_id").isin(races),
    )
    frame = frame.merge(runs, on=list(KEYS), how="left", validate="one_to_one")
    frame = frame.merge(prices, on=list(KEYS), how="left", validate="one_to_one")
    out = pd.DataFrame(
        {
            "race_id": frame["race_id"].astype(str).to_numpy(),
            "horse_id": frame["horse_id"].astype(str).to_numpy(),
            "race_date": pd.to_datetime(frame["race_date"]).to_numpy(),
            "meeting_id": (
                pd.to_datetime(frame["race_date"]).dt.strftime("%Y-%m-%d")
                + ":"
                + frame["venue"].astype(str)
            ).to_numpy(),
            "won": (pd.to_numeric(frame["finish_pos"], errors="coerce") == 1).to_numpy(),
            "ln_share_d": fm.ln_share_at_d(frame, decision),
            "ln_final_share": fm.ln_final_share(frame["y_final_win_odds"], frame["race_id"]),
        }
    )
    values = {}
    for name in spec["features"]:
        column = frame[name]
        if pd.api.types.is_numeric_dtype(column.dtype):
            values[name] = column.to_numpy(dtype=np.float32, na_value=np.nan)
        else:
            values[name] = column.astype("category")
    return pd.concat([out, pd.DataFrame(values)], axis=1)


def load_frame(spec: dict, counts: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The study frame and its dropped races from the store (module docstring); `counts` (if
    given) gets what was read and kept."""
    by = _concepts(spec)
    parts = [_year(spec, year, by) for year in _years(spec)]
    for name in spec["features"]:
        if isinstance(parts[0][name].dtype, pd.CategoricalDtype):
            levels = sorted({str(v) for p in parts for v in p[name].cat.categories})
            for p in parts:
                p[name] = p[name].cat.set_categories(levels)
    frame = pd.concat(parts, ignore_index=True)
    del parts
    tally = {"store_rows": len(frame), "store_races": int(frame["race_id"].nunique())}
    tally["rows_without_share_d"] = int((~np.isfinite(frame["ln_share_d"].to_numpy())).sum())
    frame, dropped = drop_ineligible(frame, "ln_share_d")
    frame = frame.sort_values(["race_date", "race_id", "horse_id"], kind="stable")
    frame = frame.reset_index(drop=True)
    y = frame["ln_final_share"].to_numpy()
    tally |= {
        "races_under_two_shares": int((dropped["reason"] == UNDER_TWO_PRICES).sum()),
        "races_without_winner": int((dropped["reason"] == WINNER_UNPRICED).sum()),
        "model_rows": len(frame),
        "model_races": int(frame["race_id"].nunique()),
        "rows_without_final_price": int((~np.isfinite(y)).sum()),
        "winners": int(frame["won"].sum()),
        "first_day": str(frame["race_date"].min().date()),
        "last_day": str(frame["race_date"].max().date()),
    }
    if counts is not None:
        counts.update(tally)
    return frame, dropped


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def render_report(
    result: fs.StudyResult,
    spec: dict,
    counts: dict,
    about: dict,
    *,
    dropped: pd.DataFrame | None = None,
) -> str:
    """The private report."""
    table = result.table
    fits = [{k: v for k, v in f.items() if k not in ("top",)} for f in result.fits]
    tops = [
        {"variant": f["variant"], "quarter": f["quarter"], "top": f["top"]} for f in result.fits
    ]
    lines = [
        f"# Final-odds forecast vs the random walk at {spec['decision']} (Japan, #{fs.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Gains are per runner "
        "(share variants: squared error of the ln final share, the random walk's minus the "
        "variant's) or per winner (_win variants: the Gaussian log score of the winner's ln final "
        "share, the variant's minus the random walk's); positive beats the random walk. Bounds "
        "are the one-sided meeting-bootstrap bounds (D7).",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        "## Data",
        "",
        markdown_table([counts]),
        "",
        *render_dropped(dropped),
        "## Gains over the random walk, all scored quarters",
        "",
        markdown_table(table[table["period"] == "all"]),
        "",
        "## Gains over the random walk by quarter",
        "",
        markdown_table(table[table["period"] != "all"]),
        "",
        "## Fits (grid choice, inner-CV loss, sigma)",
        "",
        markdown_table(fits),
        "",
        "## Largest weights per fit (ridge: |standardised coefficient| summed per feature; gbm: "
        "split gain)",
        "",
        markdown_table(tops),
        "",
        "## Failed quarters",
        "",
        markdown_table([{"quarter": k, "error": v} for k, v in result.failures.items()]),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    export_paths: list[Path]
    failed: int


def _failed_records(error: str, git_sha: str, builds: dict, spec: dict, run: str) -> list:
    """One failed record per variant (the null included) under the spec's family."""
    return [
        RunRecord(
            hypothesis_id=spec["hypothesis_id"],
            family_id=spec["family_id"],
            variant=v,
            ticket=spec["ticket"],
            git_sha=git_sha,
            data_builds=dict(builds),
            sources=SOURCES,
            fold_scheme=fs.fold_scheme(spec),
            components=fs._components(v),
            params={"variant": v, "stage": "run", "decision": spec["decision"]},
            metrics=(),
            status="failed",
            notes={"error": error, "run": run},
        )
        for v in (fs.NULL, *fs.VARIANTS)
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], pd.DataFrame] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Freeze, read, score, record, report, export (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    git_sha = _git_sha()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    spec_hash = registry.freeze_family(spec["family_id"], spec)  # before any store file is opened

    builds: dict[str, str] = {}
    counts: dict = {}
    dropped = None
    try:
        if load is None:
            builds = store_builds(spec)
            frame, dropped = load_frame(spec, counts)
        else:
            frame = load(spec)
            counts = {"model_rows": len(frame), "model_races": int(frame["race_id"].nunique())}
        if log is not None:
            log(f"frame: {counts.get('model_rows')} rows, {counts.get('model_races')} races")
        result = fs.score_study(
            frame,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
            run=started,
        )
        del frame
        about = {
            "family": f"`{spec['family_id']}`, spec sha256 `{spec_hash}`",
            "hypothesis": spec["hypothesis_id"],
            "git": git_sha,
            "store": ", ".join(builds.values()) or "handed frame",
            "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
            "run started (UTC)": started,
        }
        report = write_report(
            out_dir / "final-odds" / f"{spec['family_id']}-{spec_hash[:16]}.md",
            render_report(result, spec, counts, about, dropped=dropped),
            sources=SOURCES,
        )
        exported = fs.export_folds(result.predictions, decision=spec["decision"], sources=SOURCES)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        registry.append_many(_failed_records(error, git_sha, builds, spec, started))
        raise
    return RunOutcome(
        spec_hash=spec_hash, report_path=report, export_paths=exported, failed=len(result.failures)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m horsetrack.countries.japan.studies.final_odds_run"
    )
    parser.add_argument("--decision", choices=tuple(fs.FAMILY_IDS), default="BET")
    parser.add_argument("--out", type=Path, default=None, help="report directory, outside the repo")
    args = parser.parse_args(argv)

    def log(text: str) -> None:
        print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} {text}", flush=True)

    outcome = run_study(
        out_dir=args.out,
        registry=default_registry(COUNTRY),
        spec=study_spec(args.decision),
        log=log,
    )
    print(json.dumps(dataclasses.asdict(outcome), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
