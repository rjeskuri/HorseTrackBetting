"""The final-odds forecast study (#1293): each variant scored against the random walk per quarter.

The forecast is `models.final_odds.fit_residual`; this module folds, scores, records and exports.

- `study_quarters(last_day)`: the return study's (#1294) fold rule, every complete quarter
  ("YYYYQn") from 2021Q1 (the late tier defined) whose last day is on or before `last_day`.
- `outer_folds(race_date, *, quarters, embargo_days)`: one fold per quarter, its rows to test and
  every row on or before `train_end` (the quarter's first day - embargo_days) to train, expanding.
- `build_spec(...)`: the pre-registered spec, plain JSON, one family per decision (`FAMILY_IDS`;
  BET's is `FAMILY_ID`); a decision other than T-10, T-3, BET, a feature after d, a stray late
  feature or an empty grid is a ValueError.
- `score_study(frame, *, spec, registry, git_sha, ...)`: refused (`SpecNotFrozen`) unless the
  registry holds exactly `spec` frozen; per quarter every variant (`VARIANTS`: ridge and GBM
  residuals on the share target, the same on the conditional-on-winning target) is fitted on the
  fold's training rows, its forecast ln share is ln_share_d + the predicted residual, and one record
  per variant and the null (`NULL`, the random walk) is appended; a quarter that cannot be fitted
  is recorded failed and the others are scored.
- `quarter_table(pred, *, n_boot, level, seed)`: per variant x period ("all", then each quarter)
  the mean per-row gain over the random walk and its meeting-clustered one-sided bounds (D7):
  share variants, per runner with a final price, (y - ln_share_d)^2 - (y - forecast)^2; _win
  variants, per winner (each co-winner of a dead heat), log_score(y; forecast, sigma) -
  log_score(y; ln_share_d, sigma_random_walk_win), y the ln final share. Positive: the variant
  beats the random walk.
- `export_folds(pred, *, decision, sources, out_dir=None)` / `load_fold(decision, quarter)`: one
  parquet per quarter (`EXPORT_COLUMNS`, no outcome) at
  `$HORSETRACK_DATA_DIR/features/japan/models/final_odds/<decision>/<quarter>.parquet`, #1294's
  betting price; a licensed forecast is never written inside the repository.

The real run on the feature store is `studies.final_odds_run`.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm.basic import LightGBMError

from horsetrack.core import env, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, is_withheld
from horsetrack.countries.japan.models import final_odds as fm
from horsetrack.countries.japan.studies.training_span import _days

FAMILY_ID = "japan-final-odds-forecast-bet-v1"
FAMILY_IDS = {
    "BET": FAMILY_ID,
    "T-3": "japan-final-odds-forecast-t3-v1",
    "T-10": "japan-final-odds-forecast-t10-v1",
}
HYPOTHESIS_ID = "E1293"
TICKET = 1293
NULL = "random_walk"
VARIANTS = ("ridge", "gbm", "ridge_win", "gbm_win")
SHARE_VARIANTS = ("ridge", "gbm")
WIN_VARIANTS = ("ridge_win", "gbm_win")
FIRST_QUARTER = "2021Q1"
EXPORT_SUBDIR = Path("features") / "japan" / "models" / "final_odds"  # under the data dir
EXPORT_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "quarter",
    "train_end",
    "ln_share_d",
    *(f"forecast_{v}" for v in VARIANTS),
    *(f"sigma_{v}" for v in WIN_VARIANTS),
    "sigma_random_walk_win",
)
MODEL = (
    "residual on the random walk, y = ln q_final - ln q_d (models.final_odds): ridge, a linear "
    "ridge with an unpenalised intercept on the declared fills (spec fills; fold mean by default) "
    "plus missing flags, value columns standardised on their present training values, flags and "
    "one-hot levels centred only, the late features and every column built from them at the "
    "penalty times late_factor; gbm, LightGBM L2 regression on the raw features with native NaN "
    "and native categoricals, no monotone constraint (no feature has an established monotone "
    "relation to the residual), gbm_params, the rounds from rounds_grid; each grid value chosen by "
    "the pooled inner chronological CV squared error on the fold's training rows, then refitted on "
    "them; the _win variants fit the winners only (E[ln q_final | the runner wins]) and predict "
    "every runner; sigma: the root mean squared training error of the refit, as the random walk's "
    "sigma is the root mean square of y over the fold's training winners"
)
METRIC = (
    "share variants: per runner with a final price, (y - ln q_d)^2 - (y - forecast)^2; _win "
    "variants: per winner (dead heats: each co-winner), the Gaussian log score of y under the "
    "variant's forecast and sigma minus under ln q_d and the random walk's sigma; y the ln final "
    "share; positive beats the random walk; mean and meeting-clustered one-sided bounds (D7)"
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


# ---------------------------------------------------------------------------------------------
# Quarters and folds
# ---------------------------------------------------------------------------------------------


def study_quarters(last_day: date) -> list[str]:
    """Every complete quarter from 2021Q1 whose last day is on or before `last_day`."""
    out, period = [], pd.Period(FIRST_QUARTER, freq="Q")
    while period.end_time.date() <= last_day:
        out.append(str(period))
        period += 1
    return out


def _quarter_start(label: str) -> date:
    return pd.Period(label, freq="Q").start_time.date()


@dataclass(frozen=True, eq=False)
class OuterFold:
    quarter: str
    test_idx: np.ndarray
    train_idx: np.ndarray
    train_end: date


def outer_folds(race_date: Any, *, quarters: Sequence[str], embargo_days: int) -> list[OuterFold]:
    """One fold per quarter: its rows to test, every row on or before its train_end to train."""
    day = _days(race_date)
    stamps = pd.DatetimeIndex(day)
    label = np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])
    folds = []
    for q in quarters:
        end = _quarter_start(q) - timedelta(days=int(embargo_days))
        folds.append(
            OuterFold(
                quarter=q,
                test_idx=np.flatnonzero(label == q),
                train_idx=np.flatnonzero(day <= np.datetime64(end, "D")),
                train_end=end,
            )
        )
    return folds


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def build_spec(
    *,
    decision: str,
    features: Sequence[str],
    late_features: Sequence[str],
    quarters: Sequence[str],
    embargo_days: int,
    penalty_grid: Sequence[float],
    late_factor: float,
    rounds_grid: Sequence[int],
    gbm_params: Mapping[str, Any],
    inner_splits: int,
    bootstrap: Mapping[str, Any],
    fills: Mapping[str, str] | None = None,
) -> dict:
    """The pre-registered spec, plain JSON (module docstring). `fills` maps a feature to its
    declared fill (`features.registry.Fill` value); a feature without one takes the fold mean."""
    if decision not in FAMILY_IDS:
        raise ValueError(f"decision must be one of {tuple(FAMILY_IDS)}, got {decision!r}")
    features = list(features)
    if len(set(features)) != len(features):
        raise ValueError("a feature is listed twice")
    after = [f for f in features if fm.after_d(f, decision)]
    if after:
        raise ValueError(f"features after d at {decision}: {after}")
    stray = sorted(set(late_features) - set(features))
    if stray:
        raise ValueError(f"late features {stray} are not features")
    if not penalty_grid or any(not float(r) > 0 for r in penalty_grid):
        raise ValueError(f"the penalty grid must hold positive ridges, got {penalty_grid!r}")
    if not rounds_grid or any(int(r) < 1 for r in rounds_grid):
        raise ValueError(f"the rounds grid must hold counts of at least 1, got {rounds_grid!r}")
    if not float(late_factor) > 0 or int(inner_splits) < 1:
        raise ValueError("late_factor must be positive and inner_splits at least 1")
    spec = {
        "family_id": FAMILY_IDS[decision],
        "hypothesis_id": HYPOTHESIS_ID,
        "ticket": TICKET,
        "variants": list(VARIANTS),
        "null": NULL,
        "model": MODEL,
        "metric": METRIC,
        "decision": decision,
        "features": features,
        "late_features": list(late_features),
        "fills": dict(fills or {}),
        "quarters": list(quarters),
        "embargo_days": int(embargo_days),
        "penalty_grid": [float(r) for r in penalty_grid],
        "late_factor": float(late_factor),
        "rounds_grid": [int(r) for r in rounds_grid],
        "gbm_params": dict(gbm_params),
        "inner_splits": int(inner_splits),
        "bootstrap": dict(bootstrap),
    }
    return json.loads(json.dumps(spec))


def require_frozen(registry: Registry, spec: dict) -> None:
    """`SpecNotFrozen` unless the registry holds exactly `spec` frozen under its family_id."""
    family_id = spec.get("family_id")
    if family_id is None or registry.frozen_spec(family_id) != spec:
        raise SpecNotFrozen(f"freeze {family_id} with this spec before scoring")


def fold_scheme(spec: dict) -> str:
    folds = {"quarters": spec["quarters"], "embargo_days": spec["embargo_days"]}
    return "quarters:" + json.dumps(folds, sort_keys=True)


# ---------------------------------------------------------------------------------------------
# The metric
# ---------------------------------------------------------------------------------------------


def _gains(pred: pd.DataFrame, variant: str) -> tuple[str, np.ndarray, np.ndarray]:
    """The variant's metric, its per-row gain over the random walk and the rows it scores."""
    y = pred["ln_final_share"].to_numpy(dtype=float)
    d = pred["ln_share_d"].to_numpy(dtype=float)
    f = pred[f"forecast_{variant}"].to_numpy(dtype=float)
    if variant in SHARE_VARIANTS:
        scored = np.isfinite(y)
        with np.errstate(invalid="ignore"):
            return "sq_error", (y - d) ** 2 - (y - f) ** 2, scored
    scored = pred["won"].to_numpy(dtype=bool) & np.isfinite(y)
    sigma = pred[f"sigma_{variant}"].to_numpy(dtype=float)
    sigma_rw = pred["sigma_random_walk_win"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        gain = fm.log_score(y, f, sigma) - fm.log_score(y, d, sigma_rw)
    return "log_score", gain, scored


def quarter_table(pred: pd.DataFrame, *, n_boot: int, level: float, seed: int) -> pd.DataFrame:
    """Per variant x period the mean gain over the random walk and its bounds (module doc)."""
    quarter = pred["quarter"].astype(str).to_numpy()
    meeting = pred["meeting_id"].to_numpy()
    periods = ["all", *sorted(set(quarter))]
    rows = []
    for v in VARIANTS:
        metric, gain, scored = _gains(pred, v)
        for period in periods:
            keep = scored & (True if period == "all" else quarter == period)
            row = {"variant": v, "period": period, "metric": metric, "n": int(keep.sum())}
            row["meetings"] = len(set(meeting[keep]))
            if keep.any():
                g, m = gain[keep], meeting[keep]
                iv = paired_bootstrap(
                    pd.Series(g), pd.Series(m), n_boot=n_boot, level=level, seed=seed
                )
                row |= {"gain": float(g.mean()), "lo": iv.lo, "hi": iv.hi}
            else:
                row |= {"gain": np.nan, "lo": np.nan, "hi": np.nan}
            rows.append(row)
    columns = ["variant", "period", "metric", "n", "meetings", "gain", "lo", "hi"]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class StudyResult:
    predictions: pd.DataFrame
    table: pd.DataFrame
    fits: list[dict] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)


_FAILURES = (ValueError, RuntimeError, np.linalg.LinAlgError, LightGBMError)


def _take(frame: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    """The rows `idx` of `frame`, a slice (no copy) when they are contiguous."""
    if len(idx) and idx[-1] - idx[0] + 1 == len(idx):
        return frame.iloc[int(idx[0]) : int(idx[-1]) + 1]
    return frame.iloc[idx]


def _components(variant: str) -> dict[str, str]:
    if variant == NULL:
        return {"model": NULL, "target": "share"}
    model, _, target = variant.partition("_")
    return {"model": "lightgbm" if model == "gbm" else model, "target": target or "share"}


def _fit_variant(
    variant: str, train: pd.DataFrame, test: pd.DataFrame, spec: dict
) -> fm.ResidualFit:
    model, _, target = variant.partition("_")
    common = dict(
        features=spec["features"],
        inner_splits=spec["inner_splits"],
        embargo_days=spec["embargo_days"],
        target=target or "share",
        fills=spec.get("fills") or None,
    )
    if model == "ridge":
        return fm.fit_residual(
            "ridge",
            train,
            test,
            grid=spec["penalty_grid"],
            late_features=spec["late_features"],
            late_factor=spec["late_factor"],
            **common,
        )
    return fm.fit_residual(
        "gbm", train, test, grid=spec["rounds_grid"], params=spec["gbm_params"], **common
    )


def _random_walk_sigma(train: pd.DataFrame) -> float:
    y = train["ln_final_share"].to_numpy(dtype=float) - train["ln_share_d"].to_numpy(dtype=float)
    keep = train["won"].fillna(False).to_numpy(dtype=bool) & np.isfinite(y)
    if not keep.any():
        raise ValueError("no training winner with a finite residual")
    return float(np.sqrt(np.mean(y[keep] ** 2)))


def _null_metrics(pred: pd.DataFrame, quarter: str) -> tuple[FoldMetric, ...]:
    y = pred["ln_final_share"].to_numpy(dtype=float)
    d = pred["ln_share_d"].to_numpy(dtype=float)
    out = []
    share = np.isfinite(y) & np.isfinite(d)
    if share.any():
        sq = float(np.mean((y[share] - d[share]) ** 2))
        out.append(FoldMetric(quarter, "sq_error", sq, None, None, int(share.sum())))
    win = share & pred["won"].to_numpy(dtype=bool)
    if win.any():
        sigma = pred["sigma_random_walk_win"].to_numpy(dtype=float)[win]
        score = float(np.mean(fm.log_score(y[win], d[win], sigma)))
        out.append(FoldMetric(quarter, "log_score_win", score, None, None, int(win.sum())))
    return tuple(out)


def score_study(
    frame: pd.DataFrame,
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    run: str | None = None,
) -> StudyResult:
    """Fit and score every variant per quarter and append one record per variant (the null
    included) x quarter (module docstring). `run` (e.g. the run's start time) goes into every
    record's notes, so a rerun of the same code is another run, not a repeated one."""
    require_frozen(registry, spec)
    boot = {k: spec["bootstrap"][k] for k in ("n_boot", "level", "seed")}
    every = (NULL, *VARIANTS)

    def record(variant, quarter, *, metrics=(), status="scored", notes=None) -> RunRecord:
        notes = {**(notes or {}), **({"run": run} if run else {})}
        return RunRecord(
            hypothesis_id=spec["hypothesis_id"],
            family_id=spec["family_id"],
            variant=variant,
            ticket=spec["ticket"],
            git_sha=git_sha,
            data_builds=dict(data_builds or {}),
            sources=tuple(sources),
            fold_scheme=fold_scheme(spec),
            components=_components(variant),
            params={"variant": variant, "quarter": quarter, "decision": spec["decision"]},
            metrics=tuple(metrics),
            status=status,
            notes=notes or None,
        )

    folds = outer_folds(
        frame["race_date"], quarters=spec["quarters"], embargo_days=spec["embargo_days"]
    )
    parts, fits, failures = [], [], {}
    for fold in folds:
        q = fold.quarter
        results, errors, sigma_rw = {}, {}, np.nan
        if not len(fold.test_idx) or not len(fold.train_idx):
            errors = dict.fromkeys(every, "no test or no training row")
        else:
            train, test = _take(frame, fold.train_idx), _take(frame, fold.test_idx)
            try:
                sigma_rw = _random_walk_sigma(train)
            except _FAILURES as exc:
                errors[NULL] = f"{type(exc).__name__}: {exc}"
            for v in VARIANTS:
                if errors:
                    break
                try:
                    results[v] = _fit_variant(v, train, test, spec)
                except _FAILURES as exc:
                    errors[v] = f"{type(exc).__name__}: {exc}"
                if log is not None:
                    log(f"{q} {v}: {errors.get(v) or 'fitted'}")
        if errors:
            failures[q] = "; ".join(f"{v}: {e}" for v, e in errors.items())
            registry.append_many(
                record(
                    v,
                    q,
                    status="failed",
                    notes={"error": errors.get(v, "another variant failed: quarter not scored")},
                )
                for v in every
            )
            if log is not None:
                log(f"{q}: failed {failures[q]}")
            continue
        d = test["ln_share_d"].to_numpy(dtype=float)
        pred = pd.DataFrame(
            {
                "race_id": test["race_id"].to_numpy(),
                "horse_id": test["horse_id"].to_numpy(),
                "race_date": pd.to_datetime(test["race_date"]).to_numpy(),
                "meeting_id": test["meeting_id"].to_numpy(),
                "quarter": q,
                "train_end": pd.Timestamp(fold.train_end),
                "won": test["won"].fillna(False).to_numpy(dtype=bool),
                "ln_share_d": d,
                "ln_final_share": test["ln_final_share"].to_numpy(dtype=float),
            }
        )
        for v in VARIANTS:
            pred[f"forecast_{v}"] = d + results[v].residual
        for v in WIN_VARIANTS:
            pred[f"sigma_{v}"] = results[v].sigma
        pred["sigma_random_walk_win"] = sigma_rw
        parts.append(pred)
        table = quarter_table(pred, **boot).set_index(["variant", "period"])
        size = {"train_rows": str(len(train)), "test_rows": str(len(test))}
        records = [
            record(
                NULL,
                q,
                metrics=_null_metrics(pred, q),
                notes={**size, "sigma_random_walk_win": repr(sigma_rw)},
            )
        ]
        for v in VARIANTS:
            fit, row = results[v], table.loc[(v, q)]
            notes = {
                **size,
                "fit_rows": str(fit.n_fit),
                "choice": repr(fit.choice),
                "cv_loss": json.dumps({repr(k): x for k, x in fit.cv_loss.items()}),
                "sigma": repr(fit.sigma),
                "top": json.dumps([[k, x] for k, x in fit.top]),
            }
            fits.append({"variant": v, "quarter": q, **notes})
            if int(row["n"]) == 0:
                records.append(record(v, q, status="failed", notes={**notes, "error": "no row"}))
                continue
            metric = FoldMetric(
                fold=q,
                metric="gain_vs_random_walk",
                value=float(row["gain"]),
                lo=float(row["lo"]),
                hi=float(row["hi"]),
                n=int(row["n"]),
            )
            records.append(record(v, q, metrics=(metric,), notes=notes))
        registry.append_many(records)
        if log is not None:
            gains = ", ".join(f"{v} {table.loc[(v, q), 'gain']:+.5f}" for v in VARIANTS)
            log(f"{q}: scored ({gains})")
    if not parts:
        raise RuntimeError(f"no quarter was scored: {failures}")
    predictions = pd.concat(parts, ignore_index=True)
    table = quarter_table(predictions, **boot)
    return StudyResult(predictions=predictions, table=table, fits=fits, failures=failures)


# ---------------------------------------------------------------------------------------------
# The export
# ---------------------------------------------------------------------------------------------


def _export_dir(out_dir: Path | str | None) -> Path:
    if out_dir is None:
        return paths.outside_repo(paths.data_dir() / EXPORT_SUBDIR, what="the forecast export")
    return Path(out_dir)


def export_folds(
    pred: pd.DataFrame,
    *,
    decision: str,
    sources: tuple[str, ...],
    out_dir: Path | str | None = None,
) -> list[Path]:
    """One parquet per quarter of `pred` at `<out_dir>/<decision>/<quarter>.parquet` (module
    docstring); refused before anything is written when a source is withheld and the folder is
    inside the repository."""
    if decision not in FAMILY_IDS:
        raise ValueError(f"decision must be one of {tuple(FAMILY_IDS)}, got {decision!r}")
    folder = _export_dir(out_dir) / decision
    if is_withheld(sources) and is_inside(folder, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{folder} is inside the repository and the forecast is built on a licensed source "
            f"({', '.join(sources)}); export it under $HORSETRACK_DATA_DIR"
        )
    written = []
    for quarter in sorted(pred["quarter"].astype(str).unique()):
        rows = pred[pred["quarter"].astype(str) == quarter]
        rows = rows.loc[:, list(EXPORT_COLUMNS)].reset_index(drop=True)
        target = folder / f"{quarter}.parquet"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:12]}.tmp")
        try:
            rows.to_parquet(tmp, index=False)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        written.append(target)
    return written


def load_fold(decision: str, quarter: str, *, out_dir: Path | str | None = None) -> pd.DataFrame:
    """One exported quarter's forecasts."""
    return pd.read_parquet(_export_dir(out_dir) / decision / f"{quarter}.parquet")
