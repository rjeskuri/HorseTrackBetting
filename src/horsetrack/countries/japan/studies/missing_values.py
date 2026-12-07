"""The missing-value study: the fill per feature family, chosen by test (#1215; feature-spec 1.2).

Every family's features keep NaN in the store; this study compares a short menu of fills
(`features.registry.Fill`) per family by the paired per-race winner log loss against the as-of
market, on pre-registered development quarters, every fill fitted inside the folds.

- `fit_fill(train, columns, method, *, neutral=None)` -> `FittedFill`: the fill's statistic from
  `train` only; `transform(frame)` returns the columns filled plus a flag column per column
  (`c + FLAG_SUFFIX`, true where the value was missing), NATIVE_NAN leaving values and NaN as they
  are and adding no flag. RACE_MEAN takes the present mean of the runner's race in the frame being
  transformed, the training median when the whole race misses. A training column without any
  value gives the statistic 0 (the flag then carries all there is).
- `coverage_panel`: missingness per group and feature, whole-race vs partial-field absence.
- `outer_folds`: one fold per development quarter, expanding training rows ending `embargo_days`
  before the quarter's first day.
- The model of every variant is the within-race conditional logit u = ln q + f(x), ln q an offset
  at coefficient 1 (spec 1.3): "market" p = q; "calibration" adds b * ln q; "flags" the family's
  missingness flags; each menu fill the family's filled values plus their flags (NATIVE_NAN: the
  values only, a missing value contributing zero after centring, no flag). The columns are
  standardised on the training rows; the ridge is the frozen grid value with the lowest pooled
  inner chronological CV loss (`training_span.inner_folds`), every transform (fill, standardiser)
  refitted inside each inner split; the chosen pipeline is refitted on the outer training rows.
- `race_losses`, `paired_table`, `choose_fill`: per-race winner log loss (dead heats averaged), the
  paired meeting-clustered gains over the market by period and missing subset
  (`core.eval.bootstrap.paired_bootstrap`), and the choice: the first fill of the family's menu
  (simplest first) the best fill does not clearly beat.
- `build_spec`, `score_study`: the pre-registered spec and the scored study, refused
  (`SpecNotFrozen`) unless the registry holds exactly that spec frozen under its own family_id
  (wave 1's identity by default; #1240 runs under its own); one registry record per family x
  variant x quarter, failures included, carrying the spec's family, hypothesis and ticket.
  `score_study(..., families=...)` scores only those of the spec's families (#1272 at T-3).

The real run on the feature store is `studies.missing_values_run`; wave 2 (#1240) is
`studies.missing_values_wave2`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.studies.training_span import (
    _codes,
    _days,
    _softmax_by_race,
    _winner_loss,
    inner_folds,
)

FAMILY_ID = "japan-missing-values-v1"
HYPOTHESIS_ID = "E1215"
TICKET = 1215
FLAG_SUFFIX = "__missing"
BASELINES = ("market", "calibration", "flags")
DECISIONS = ("T-10", "T-3")
SUBSETS = ("all", "with_missing", "without_missing")
# Pre-registered: before the 2014-06-07 reform, around it, before and after Team-Nave's start
# (2020-09-26) and the recent years; all before the holdout (2026-11-28).
DEV_QUARTERS = (
    "2008Q2",
    "2011Q1",
    "2013Q3",
    "2014Q3",
    "2016Q2",
    "2018Q1",
    "2019Q3",
    "2020Q2",
    "2020Q4",
    "2022Q1",
    "2023Q3",
    "2025Q2",
    "2026Q2",
)
MODEL = (
    "within-race conditional logit, u = ln q + f(x), ln q an offset at coefficient 1; columns "
    "standardised on the training rows; native_nan: a missing value contributes 0 after "
    "centring, no flag (no tree model in this study)"
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


# ---------------------------------------------------------------------------------------------
# The fill menu
# ---------------------------------------------------------------------------------------------


def _fill(method: Any) -> Fill:
    try:
        return Fill(method)
    except ValueError:
        raise ValueError(f"{method!r} is not on the fill menu {[f.value for f in Fill]}") from None


def _statistic(values: pd.Series, how: str) -> float:
    present = values.to_numpy(dtype=float)
    present = present[np.isfinite(present)]
    if not len(present):
        return 0.0
    return float(present.mean() if how == "mean" else np.median(present))


@dataclass(frozen=True)
class FittedFill:
    method: Fill
    columns: tuple[str, ...]
    values: dict[str, float]  # the statistic or neutral per column (the fallback for RACE_MEAN)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The columns of `frame` filled, with their flags (none for NATIVE_NAN)."""
        out = pd.DataFrame(index=frame.index)
        for col in self.columns:
            x = frame[col].astype(float)
            missing = x.isna()
            if self.method is Fill.NATIVE_NAN:
                out[col] = x
                continue
            if self.method is Fill.RACE_MEAN:
                race = x.groupby(frame["race_id"].to_numpy()).transform("mean")
                filled = x.fillna(race).fillna(self.values[col])
            else:
                filled = x.fillna(self.values[col])
            out[col] = filled
            out[col + FLAG_SUFFIX] = missing.to_numpy()
        return out


def fit_fill(
    train: pd.DataFrame,
    columns: Sequence[str],
    method: Fill | str,
    *,
    neutral: Mapping[str, float] | None = None,
) -> FittedFill:
    """The fill `method` with its statistic fitted on `train`'s rows only."""
    method = _fill(method)
    columns = tuple(columns)
    if method is Fill.NEUTRAL:
        absent = [c for c in columns if c not in (neutral or {})]
        if absent:
            raise ValueError(f"the neutral fill needs a neutral value for {absent}")
        values = {c: float(neutral[c]) for c in columns}
    elif method is Fill.FOLD_MEAN:
        values = {c: _statistic(train[c], "mean") for c in columns}
    elif method in (Fill.MEDIAN, Fill.RACE_MEAN):
        values = {c: _statistic(train[c], "median") for c in columns}
    else:
        values = {}
    return FittedFill(method=method, columns=columns, values=values)


# ---------------------------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------------------------


def coverage_panel(frame: pd.DataFrame, columns: Sequence[str], *, by: str) -> pd.DataFrame:
    """Per value of `frame[by]` and feature: rows, missing, share, races, whole and partial."""
    rows = []
    race = frame["race_id"].to_numpy()
    for col in columns:
        missing = frame[col].isna().to_numpy()
        per_race = pd.DataFrame({"g": frame[by].to_numpy(), "race": race, "m": missing})
        races = per_race.groupby(["g", "race"], sort=True)["m"].agg(["all", "any"])
        for value, sub in per_race.groupby("g", sort=True):
            r = races.loc[value]
            n, m = len(sub), int(sub["m"].sum())
            rows.append(
                {
                    by: value,
                    "feature": col,
                    "rows": n,
                    "missing": m,
                    "missing_share": m / n if n else np.nan,
                    "races": len(r),
                    "whole_race": int(r["all"].sum()),
                    "partial_race": int((r["any"] & ~r["all"]).sum()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------------------------


def _quarter_start(label: str) -> np.datetime64:
    year, q = int(label[:4]), int(label[5])
    return np.datetime64(f"{year:04d}-{3 * (q - 1) + 1:02d}-01", "D")


def _quarter_label(days: np.ndarray) -> np.ndarray:
    stamps = pd.DatetimeIndex(days)
    return np.array([f"{y}Q{q}" for y, q in zip(stamps.year, stamps.quarter, strict=True)])


@dataclass(frozen=True, eq=False)
class OuterFold:
    quarter: str
    test_idx: np.ndarray
    train_idx: np.ndarray


def outer_folds(race_date: Any, *, quarters: Sequence[str], embargo_days: int) -> list[OuterFold]:
    """One fold per quarter: the quarter's rows to test, every row at least `embargo_days` before
    the quarter's first day to train (expanding)."""
    day = _days(race_date)
    label = _quarter_label(day)
    gap = np.timedelta64(int(embargo_days), "D")
    return [
        OuterFold(
            quarter=q,
            test_idx=np.flatnonzero(label == q),
            train_idx=np.flatnonzero(day <= _quarter_start(q) - gap),
        )
        for q in quarters
    ]


# ---------------------------------------------------------------------------------------------
# The variants' model
# ---------------------------------------------------------------------------------------------


def _ln_q(frame: pd.DataFrame) -> np.ndarray:
    return np.log(frame["q"].to_numpy(dtype=float))


def _design(
    variant: str,
    train: pd.DataFrame,
    other: pd.DataFrame,
    columns: Sequence[str],
    neutral: Mapping[str, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The variant's columns on `train` and `other`, every transform fitted on `train`."""
    if variant == "calibration":
        return _ln_q(train)[:, None], _ln_q(other)[:, None]
    if variant == "flags":
        a, b = (f[list(columns)].isna().to_numpy(dtype=float) for f in (train, other))
    else:
        fitted = fit_fill(train, columns, variant, neutral=neutral)
        a, b = (fitted.transform(f).to_numpy(dtype=float) for f in (train, other))
    with np.errstate(invalid="ignore"):
        center = np.array([np.nanmean(c) if np.isfinite(c).any() else 0.0 for c in a.T])
        scale = np.array([np.nanstd(c) if np.isfinite(c).any() else 0.0 for c in a.T])
    scale = np.where(scale > 0, scale, 1.0)
    return (
        np.nan_to_num((a - center) / scale, nan=0.0),
        np.nan_to_num((b - center) / scale, nan=0.0),
    )


Design = Callable[[pd.DataFrame, pd.DataFrame], tuple[np.ndarray, np.ndarray]]


def _fit_predict(
    design: Design, train: pd.DataFrame, test: pd.DataFrame, ridge: float
) -> tuple[np.ndarray, np.ndarray]:
    xa, xb = design(train, test)
    fit = fit_conditional_logit(
        xa,
        _codes(train["race_id"]),
        train["won"].to_numpy(dtype=bool),
        offset=_ln_q(train),
        ridge=ridge,
    )
    u = _ln_q(test) + xb @ fit.coef
    return _softmax_by_race(u, _codes(test["race_id"])), np.asarray(fit.coef, dtype=float)


@dataclass(frozen=True)
class VariantFit:
    p: np.ndarray
    ridge: float | None = None
    cv_loss: dict[float, float] = field(default_factory=dict)
    coef: tuple[float, ...] = ()


def fit_variant(
    variant: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    columns: Sequence[str],
    neutral: Mapping[str, float] | None,
    penalty_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
) -> VariantFit:
    """The variant's probabilities on `test`, its ridge picked by inner CV on `train` only."""
    if variant == "market":
        return VariantFit(p=test["q"].to_numpy(dtype=float))

    def design(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return _design(variant, a, b, columns, neutral)

    return fit_design(
        design,
        train,
        test,
        penalty_grid=penalty_grid,
        inner_splits=inner_splits,
        embargo_days=embargo_days,
    )


def fit_design(
    design: Design,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    penalty_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
) -> VariantFit:
    """The conditional logit at the market offset on `design(train, other)`'s columns (every
    transform fitted on its first frame): probabilities on `test`, the ridge picked by pooled
    inner chronological CV on `train` only, then refitted on all of `train`."""
    splits = inner_folds(train["race_date"], n_splits=inner_splits, embargo_days=embargo_days)
    cv_loss: dict[float, float] = {}
    for ridge in penalty_grid:
        total, races = 0.0, 0
        for inner_train, valid in splits:
            vframe = train.iloc[valid]
            try:
                p, _ = _fit_predict(design, train.iloc[inner_train], vframe, ridge)
            except (ValueError, RuntimeError):
                total, races = np.inf, 1
                break
            loss = _winner_loss(p, vframe["won"].to_numpy(), _codes(vframe["race_id"]))
            loss = loss[np.isfinite(loss)]
            total += float(loss.sum())
            races += len(loss)
        cv_loss[float(ridge)] = total / races if races else np.inf
    best = min(cv_loss, key=lambda r: cv_loss[r])
    if not np.isfinite(cv_loss[best]):
        raise RuntimeError("no ridge on the grid gave a finite inner-CV loss")
    p, coef = _fit_predict(design, train, test, best)
    return VariantFit(p=p, ridge=best, cv_loss=cv_loss, coef=tuple(float(c) for c in coef))


# ---------------------------------------------------------------------------------------------
# The metric and the choice
# ---------------------------------------------------------------------------------------------


def race_losses(pred: pd.DataFrame, variants: Sequence[str]) -> pd.DataFrame:
    """Per race with a winner: meeting_id, quarter, missing, ll_market and ll_<v> per variant."""
    for v in variants:
        p = pred[f"p_{v}"].to_numpy(dtype=float)
        if not (np.isfinite(p) & (p > 0)).all():
            raise ValueError(f"variant {v!r} has no finite probability for some runner")
    codes, races = pd.factorize(np.asarray(pred["race_id"], dtype=object))
    won = pred["won"].to_numpy(dtype=bool)
    first = pd.Series(np.arange(len(pred))).groupby(codes).first().to_numpy()
    out = pd.DataFrame(index=pd.Index(races, name="race_id"))
    out["meeting_id"] = pred["meeting_id"].to_numpy()[first]
    out["quarter"] = _quarter_label(_days(pred["race_date"])[first])
    missing = pred["missing"].to_numpy(dtype=bool)
    out["missing"] = np.bincount(codes, weights=missing.astype(float)) > 0
    out["ll_market"] = _winner_loss(pred["q"].to_numpy(dtype=float), won, codes)
    for v in variants:
        out[f"ll_{v}"] = _winner_loss(pred[f"p_{v}"].to_numpy(dtype=float), won, codes)
    return out[out["ll_market"].notna()]


def calibration_by_band(
    pred: pd.DataFrame, variants: Sequence[str], bands: Sequence[float]
) -> pd.DataFrame:
    """Per variant (the market's p = q first) and band of its own p: runners, mean p and the
    observed win rate (dead heats co-win). Reporting only; nothing is chosen from it."""
    won = pred["won"].to_numpy(dtype=float)
    rows = []
    for v, column in [("market", "q"), *((v, f"p_{v}") for v in variants)]:
        p = pred[column].to_numpy(dtype=float)
        band = pd.cut(p, list(bands), include_lowest=True)
        grouped = pd.DataFrame({"band": band, "p": p, "won": won}).groupby("band", observed=True)
        for label, g in grouped:
            rows.append(
                {
                    "variant": v,
                    "p_band": str(label),
                    "n": len(g),
                    "mean_p": float(g["p"].mean()),
                    "win_rate": float(g["won"].mean()),
                }
            )
    return pd.DataFrame(rows, columns=["variant", "p_band", "n", "mean_p", "win_rate"])


def paired_table(
    losses: pd.DataFrame, variants: Sequence[str], *, n_boot: int, level: float, seed: int
) -> pd.DataFrame:
    """One row per variant x period x missing subset: the mean per-race gain ll_market - ll_<v>
    and its meeting-clustered one-sided bounds."""
    periods = ["all", *sorted(losses["quarter"].unique())]
    has_missing = losses["missing"].to_numpy(dtype=bool)
    masks = {"all": np.ones(len(losses), bool), "with_missing": has_missing}
    masks["without_missing"] = ~has_missing
    rows = []
    for v in variants:
        gain_all = losses["ll_market"] - losses[f"ll_{v}"]
        for period in periods:
            in_period = (
                masks["all"] if period == "all" else (losses["quarter"] == period).to_numpy()
            )
            for subset in SUBSETS:
                keep = in_period & masks[subset]
                gain = gain_all[keep]
                row = {"variant": v, "period": period, "subset": subset, "races": int(keep.sum())}
                row["meetings"] = int(losses["meeting_id"][keep].nunique())
                if keep.any():
                    iv = paired_bootstrap(
                        gain, losses["meeting_id"][keep], n_boot=n_boot, level=level, seed=seed
                    )
                    row |= {"gain": float(gain.mean()), "lo": iv.lo, "hi": iv.hi}
                else:
                    row |= {"gain": np.nan, "lo": np.nan, "hi": np.nan}
                rows.append(row)
    return pd.DataFrame(rows)


def choose_fill(
    losses: pd.DataFrame, order: Sequence[str], *, n_boot: int, level: float, seed: int
) -> str:
    """The first variant of `order` (simplest first) that the best variant (lowest mean ll) does
    not clearly beat: paired, meeting-clustered, one-sided lower bound above 0."""
    order = list(order)
    best = min(order, key=lambda v: float(losses[f"ll_{v}"].mean()))
    for v in order:
        if v == best:
            return v
        diff = losses[f"ll_{v}"] - losses[f"ll_{best}"]
        iv = paired_bootstrap(diff, losses["meeting_id"], n_boot=n_boot, level=level, seed=seed)
        if not iv.lo > 0:
            return v
    return best


# ---------------------------------------------------------------------------------------------
# The spec and the study
# ---------------------------------------------------------------------------------------------


def build_spec(
    *,
    families: Mapping[str, Sequence[str]],
    menu: Mapping[str, Sequence[str]],
    neutral: Mapping[str, Mapping[str, float]],
    quarters: Sequence[str],
    decision: str,
    penalty_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
    bootstrap: Mapping[str, Any],
    family_id: str = FAMILY_ID,
    hypothesis_id: str = HYPOTHESIS_ID,
    ticket: int = TICKET,
) -> dict:
    """The pre-registered spec, plain JSON; a fill outside the menu, a neutral fill without a
    neutral value per column, or a decision other than T-10 / T-3 is a ValueError. The study's
    identity (family, hypothesis, ticket) defaults to wave 1's (#1215)."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}")
    if set(menu) != set(families):
        raise ValueError(f"the menu's families {sorted(menu)} differ from {sorted(families)}")
    for family, fills in menu.items():
        if not fills or len(set(fills)) != len(fills):
            raise ValueError(f"family {family!r}: the menu must list distinct fills")
        for f in fills:
            if _fill(f) is Fill.NEUTRAL:
                values = neutral.get(family) or {}
                absent = [c for c in families[family] if c not in values]
                if absent:
                    raise ValueError(f"family {family!r}: no neutral value for {absent}")
    if not penalty_grid or any(not float(r) > 0 for r in penalty_grid):
        raise ValueError(f"the penalty grid must hold positive ridges, got {penalty_grid!r}")
    spec = {
        "family_id": str(family_id),
        "ticket": int(ticket),
        "hypothesis_id": str(hypothesis_id),
        "model": MODEL,
        "baselines": list(BASELINES),
        "families": {k: list(v) for k, v in families.items()},
        "menu": {k: [_fill(f).value for f in v] for k, v in menu.items()},
        "neutral": {k: {c: float(x) for c, x in v.items()} for k, v in neutral.items()},
        "quarters": list(quarters),
        "decision": decision,
        "penalty_grid": [float(r) for r in penalty_grid],
        "inner_splits": int(inner_splits),
        "embargo_days": int(embargo_days),
        "bootstrap": dict(bootstrap),
        "choice": "the first fill of the menu (simplest first) the best fill does not clearly beat",
    }
    return json.loads(json.dumps(spec))


@dataclass(frozen=True, eq=False)
class StudyResult:
    losses: dict[str, pd.DataFrame]
    table: pd.DataFrame
    chosen: dict[str, str]
    fits: list[dict] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    predictions: dict[str, pd.DataFrame] = field(default_factory=dict)


def fold_scheme(spec: dict) -> str:
    """The records' fold scheme: the quarters and the embargo."""
    folds = {"quarters": spec["quarters"], "embargo_days": spec["embargo_days"]}
    return "quarters:" + json.dumps(folds, sort_keys=True)


def _boot(spec: dict) -> dict:
    b = spec["bootstrap"]
    return {"n_boot": int(b["n_boot"]), "level": float(b["level"]), "seed": int(b["seed"])}


def _record(
    family: str,
    variant: str,
    quarter: str,
    *,
    spec: dict,
    git_sha: str,
    fold_scheme: str,
    sources: tuple[str, ...],
    data_builds: Mapping[str, str] | None,
    metrics: tuple = (),
    status: str = "scored",
    notes: dict[str, str] | None = None,
) -> RunRecord:
    return RunRecord(
        hypothesis_id=spec["hypothesis_id"],
        family_id=spec["family_id"],
        variant=f"{family}:{variant}",
        ticket=spec["ticket"],
        git_sha=git_sha,
        data_builds=dict(data_builds or {}),
        sources=tuple(sources),
        fold_scheme=fold_scheme,
        components={"model": "condlogit", "fill": variant},
        params={"family": family, "variant": variant, "quarter": quarter},
        metrics=metrics,
        status=status,
        notes=notes,
    )


def require_frozen(registry: Registry, spec: dict) -> None:
    """`SpecNotFrozen` unless the registry holds exactly `spec` frozen under its family_id."""
    family_id = spec.get("family_id")
    if family_id is None or registry.frozen_spec(family_id) != spec:
        raise SpecNotFrozen(f"freeze {family_id} with this spec before scoring")


def score_study(
    frame: pd.DataFrame,
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    families: Sequence[str] | None = None,
) -> StudyResult:
    """Fit and score every family's variants per quarter and append one record per family x
    variant x quarter. Refused before anything is read unless `spec` is frozen under its own
    family_id; the records carry the spec's family, hypothesis and ticket. `families` (None: all)
    scores only those of the spec's families, a name outside them a ValueError.

    A family-quarter where any variant fails is recorded (the failing variants "failed" with the
    error, the others "failed" as not scored) and left out, so every variant keeps one race set."""
    require_frozen(registry, spec)
    scored = list(spec["families"]) if families is None else list(families)
    if not scored or set(scored) - set(spec["families"]):
        raise ValueError(f"families {scored} must be some of the spec's {list(spec['families'])}")
    boot = _boot(spec)
    keep = dict(
        spec=spec,
        git_sha=git_sha,
        fold_scheme=fold_scheme(spec),
        sources=sources,
        data_builds=data_builds,
    )
    folds = outer_folds(
        frame["race_date"], quarters=spec["quarters"], embargo_days=spec["embargo_days"]
    )
    losses, tables, chosen, fits, failures, predictions = {}, [], {}, [], {}, {}
    for family, columns in spec["families"].items():
        if family not in scored:
            continue
        variants = [*BASELINES, *spec["menu"][family]]
        neutral = spec["neutral"].get(family)
        parts = []
        for fold in folds:
            train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]
            results, errors = {}, {}
            if not len(test) or not len(train):
                errors = {v: "no test or no training row" for v in variants}
            else:
                for v in variants:
                    try:
                        results[v] = fit_variant(
                            v,
                            train,
                            test,
                            columns=columns,
                            neutral=neutral,
                            penalty_grid=spec["penalty_grid"],
                            inner_splits=spec["inner_splits"],
                            embargo_days=spec["embargo_days"],
                        )
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        errors[v] = f"{type(exc).__name__}: {exc}"
            label = f"{family}:{fold.quarter}"
            records = []
            if errors:
                failures[label] = "; ".join(f"{v}: {e}" for v, e in errors.items())
                for v in variants:
                    error = errors.get(v, "another variant failed: quarter not scored")
                    records.append(
                        _record(
                            family, v, fold.quarter, status="failed", notes={"error": error}, **keep
                        )
                    )
            else:
                pred = pd.DataFrame(
                    {
                        "race_id": test["race_id"].to_numpy(),
                        "race_date": test["race_date"].to_numpy(),
                        "meeting_id": test["meeting_id"].to_numpy(),
                        "won": test["won"].to_numpy(dtype=bool),
                        "q": test["q"].to_numpy(dtype=float),
                        "missing": test[list(columns)].isna().any(axis=1).to_numpy(),
                    },
                    index=test.index,
                )
                for v in variants[1:]:
                    pred[f"p_{v}"] = results[v].p
                parts.append(pred)
                quarter_losses = race_losses(pred, variants[1:])
                for v in variants:
                    fit = results[v]
                    gain = quarter_losses["ll_market"] - quarter_losses[f"ll_{v}"]
                    iv = paired_bootstrap(gain, quarter_losses["meeting_id"], **boot)
                    metric = FoldMetric(
                        fold=fold.quarter,
                        metric="gain_vs_market",
                        value=float(gain.mean()),
                        lo=iv.lo,
                        hi=iv.hi,
                        n=len(quarter_losses),
                    )
                    notes = {"train_rows": str(len(train)), "test_rows": str(len(test))}
                    if fit.ridge is not None:
                        notes["ridge"] = repr(fit.ridge)
                        notes["cv_loss"] = json.dumps({repr(k): x for k, x in fit.cv_loss.items()})
                        notes["coef"] = json.dumps(list(fit.coef))
                    records.append(
                        _record(family, v, fold.quarter, metrics=(metric,), notes=notes, **keep)
                    )
                    fits.append({"family": family, "variant": v, "quarter": fold.quarter, **notes})
            registry.append_many(records)
            if log is not None:
                log(f"{label}: {'failed ' + failures[label] if errors else 'scored'}")
        if not parts:
            raise RuntimeError(f"family {family!r}: no quarter was scored: {failures}")
        predictions[family] = pd.concat(parts)
        fam = race_losses(predictions[family], variants[1:])
        losses[family] = fam
        tables.append(paired_table(fam, variants[1:], **boot).assign(family=family))
        chosen[family] = choose_fill(fam, spec["menu"][family], **boot)
    table = pd.concat(tables, ignore_index=True)
    table = table[["family", *[c for c in table.columns if c != "family"]]]
    return StudyResult(
        losses=losses,
        table=table,
        chosen=chosen,
        fits=fits,
        failures=failures,
        predictions=predictions,
    )
