"""The training-span study on a basic conditional logit (#1216; docs/feature-spec.md 1.2-1.4).

Does training from 2003 with an `era x ln q` term, or from the takeout reform (2014-06-07) on,
predict the later races better? Both spans fit the same within-race conditional logit,
u = ln q + f(x), ln q (q the normalised 1/final Win odds over the field) an offset at coefficient
1, on the same quarterly walk-forward folds, and are scored on the same test races.

- `build_features(runs)`: the frozen `FEATURES`, each from the horse's strictly earlier race days
  in `runs` only: `debut` (no earlier row), `log_starts` (log1p earlier starts; 0 on a debut),
  `log_days_since` (log1p days since the last run), `last_finish_pct` ((finish - 1) / (finishers
  - 1) in the last run), `win_rate_shrunk` (earlier wins shrunk toward `PRIOR_WIN_RATE` with
  `PRIOR_STRENGTH` pseudo-starts) and `last_ln_q` (ln q in the last run). The history features are
  NaN on a debut (structurally undefined, feature-spec 1.2: `debut` is their flag) and where the
  last run had no finish or no priced field; NaN contributes zero in the fit.
- `plan_folds`, `inner_folds`: the outer walk-forward folds (`core.eval.folds.walk_forward`) with
  each span's training rows, and the inner chronological CV that picks the penalty.
- `fit_span` -> `SpanModel`: standardisation on the training rows (NaN ignored, then filled at the
  centre), `models.condlogit.fit_conditional_logit` with ln q as offset, the ridge the frozen grid
  value with the lowest pooled inner-validation winner log loss (each inner split standardised on
  its own training rows); from_2003 adds `era_x_ln_q` = era * ln q (era 1 before ERA_START).
- `race_losses`, `paired_table`, `verdict`, `return_table`: per-race winner log loss (dead heats
  averaged), the paired meeting-clustered gains by period (`core.eval.bootstrap.paired_bootstrap`),
  the verdict on (from_2003, from_2014, "all"), and the flat ¥100 rule p x O >= min_edge at the
  final price.
- `build_spec`, `score_study`: the pre-registered spec and the scored study, refused
  (`SpecNotFrozen`) unless the registry holds exactly that spec frozen; one registry record per
  fold x span, failures included.

The real run on the store is `studies.training_span_run`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import FoldScheme, walk_forward
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit

ERA_START = date(2014, 6, 7)
SPANS = ("from_2003", "from_2014")
SPAN_STARTS = {"from_2003": date(2003, 1, 1), "from_2014": ERA_START}
FAMILY_ID = "japan-training-span-v1"
HYPOTHESIS_ID = "E1216"
TICKET = 1216
ERA_COLUMN = "era_x_ln_q"
FEATURES = (
    "debut",
    "log_starts",
    "log_days_since",
    "last_finish_pct",
    "win_rate_shrunk",
    "last_ln_q",
)
PRIOR_WIN_RATE = 0.07  # about 1 / the mean JRA field size; a fixed constant, never fitted
PRIOR_STRENGTH = 5.0  # pseudo-starts at the prior rate
PAIRS = (("from_2003", "market"), ("from_2014", "market"), ("from_2003", "from_2014"))


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


# ---------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------


def _days(values: Any) -> np.ndarray:
    stamps = pd.DatetimeIndex(pd.to_datetime(pd.Series(values).to_numpy()))
    if stamps.tz is not None:
        stamps = stamps.tz_localize(None)
    return stamps.normalize().to_numpy().astype("datetime64[D]")


def _codes(race_id: Any) -> np.ndarray:
    return pd.factorize(np.asarray(race_id, dtype=object))[0]


def _market_q(win_odds: Any, codes: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.asarray(win_odds, dtype=float)
    return inv / np.bincount(codes, weights=inv)[codes]


def _softmax_by_race(u: np.ndarray, codes: np.ndarray) -> np.ndarray:
    top = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(top, codes, u)
    e = np.exp(u - top[codes])
    return e / np.bincount(codes, weights=e)[codes]


def _winner_loss(p: np.ndarray, won: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """-(1/k) sum ln p over each race's k winners, per race code; NaN for a race without one."""
    won = won.astype(bool)
    k = np.bincount(codes, weights=won.astype(float), minlength=codes.max() + 1)
    total = np.bincount(codes, weights=np.where(won, -np.log(p), 0.0), minlength=codes.max() + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k > 0, total / k, np.nan)


# ---------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------


def build_features(runs: pd.DataFrame) -> pd.DataFrame:
    """The `FEATURES` of every row of `runs` from the horse's strictly earlier race days."""
    day = _days(runs["race_date"])
    codes = _codes(runs["race_id"])
    finish = pd.to_numeric(runs["finish"], errors="coerce").to_numpy(dtype=float)
    finished = np.isfinite(finish)
    finishers = np.bincount(codes, weights=finished.astype(float))[codes]
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = np.where(finished & (finishers >= 2), (finish - 1.0) / (finishers - 1.0), np.nan)
    odds = pd.to_numeric(runs["win_odds"], errors="coerce").to_numpy(dtype=float)
    priced = np.isfinite(odds) & (odds > 0)
    inv = np.where(priced, 1.0 / np.where(priced, odds, 1.0), 0.0)
    n_priced = np.bincount(codes, weights=priced.astype(float))[codes]
    with np.errstate(invalid="ignore", divide="ignore"):
        ln_q = np.where(
            priced & (n_priced >= 2), np.log(inv / np.bincount(codes, weights=inv)[codes]), np.nan
        )

    rows = pd.DataFrame(
        {
            "horse": runs["horse_id"].to_numpy(),
            "day": day,
            "won": runs["won"].to_numpy(dtype=bool).astype(float),
            "pct": pct,
            "ln_q": ln_q,
        }
    )
    per_day = (
        rows.groupby(["horse", "day"], sort=True)
        .agg(
            starts=("won", "size"), wins=("won", "sum"), pct=("pct", "mean"), ln_q=("ln_q", "mean")
        )
        .reset_index()
    )
    by_horse = per_day.groupby("horse", sort=False)
    prior_starts = (by_horse["starts"].cumsum() - per_day["starts"]).to_numpy(dtype=float)
    prior_wins = (by_horse["wins"].cumsum() - per_day["wins"]).to_numpy(dtype=float)
    debut = prior_starts == 0
    gap = (per_day["day"] - by_horse["day"].shift(1)).dt.days.to_numpy(dtype=float)
    history = {
        "debut": debut.astype(float),
        "log_starts": np.log1p(prior_starts),
        "log_days_since": np.where(debut, np.nan, np.log1p(gap)),
        "last_finish_pct": np.where(debut, np.nan, by_horse["pct"].shift(1).to_numpy(dtype=float)),
        "win_rate_shrunk": np.where(
            debut,
            np.nan,
            (prior_wins + PRIOR_STRENGTH * PRIOR_WIN_RATE) / (prior_starts + PRIOR_STRENGTH),
        ),
        "last_ln_q": np.where(debut, np.nan, by_horse["ln_q"].shift(1).to_numpy(dtype=float)),
    }
    table = pd.DataFrame(history, index=pd.MultiIndex.from_frame(per_day[["horse", "day"]]))
    keys = pd.MultiIndex.from_arrays([rows["horse"], rows["day"]])
    out = table.reindex(keys)
    out.index = runs.index
    return out[list(FEATURES)].astype(float)


# ---------------------------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SpanFold:
    test_start: date
    test_idx: np.ndarray
    train_idx: dict[str, np.ndarray]


def plan_folds(race_date: pd.Series, *, scheme: FoldScheme, first_test: date) -> list[SpanFold]:
    """The walk-forward folds whose window starts on or after `first_test`, with each span's
    training rows (on or after its start) and one shared test set."""
    day = _days(race_date)
    out = []
    for fold in walk_forward(race_date, scheme=scheme):
        if fold.test_start < first_test:
            continue
        train = np.asarray(fold.train_idx)
        out.append(
            SpanFold(
                test_start=fold.test_start,
                test_idx=np.sort(np.asarray(fold.test_idx)),
                train_idx={
                    span: np.sort(train[day[train] >= np.datetime64(start, "D")])
                    for span, start in SPAN_STARTS.items()
                },
            )
        )
    return out


def inner_folds(
    race_date: pd.Series, *, n_splits: int, embargo_days: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The inner chronological CV: the race days cut into n_splits + 1 contiguous blocks of
    near-equal day counts; each of the last n_splits is a validation block trained on every row at
    least embargo_days before its first day."""
    if n_splits < 1:
        raise ValueError(f"n_splits must be at least 1, got {n_splits}")
    day = _days(race_date)
    unique = np.unique(day)
    if len(unique) < n_splits + 1:
        raise ValueError(f"{len(unique)} race days cannot make {n_splits} inner splits")
    blocks = np.array_split(unique, n_splits + 1)[1:]
    gap = np.timedelta64(embargo_days, "D")
    splits = []
    for block in blocks:
        lo, hi = block[0], block[-1]
        train = np.flatnonzero(day <= lo - gap)
        if len(train) == 0:
            raise ValueError(f"the inner block from {lo} has no training row before the embargo")
        splits.append((train, np.flatnonzero((day >= lo) & (day <= hi))))
    return splits


# ---------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SpanModel:
    span: str
    columns: tuple[str, ...]
    coefficients: dict[str, float]
    ridge: float
    cv_loss: dict[float, float]
    center: dict[str, float]
    scale: dict[str, float]
    features: tuple[str, ...] = field(default=())

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """One probability per row of `frame`, summing to 1 within each race."""
        codes = _codes(frame["race_id"])
        ln_q = np.log(_market_q(frame["win_odds"], codes))
        u = ln_q.copy()
        for name in self.features:
            x = frame[name].to_numpy(dtype=float)
            z = np.nan_to_num((x - self.center[name]) / self.scale[name], nan=0.0)
            u += self.coefficients[name] * self.scale[name] * z
        if ERA_COLUMN in self.coefficients:
            u += self.coefficients[ERA_COLUMN] * _era(frame["race_date"]) * ln_q
        return _softmax_by_race(u, codes)


def _era(race_date: Any) -> np.ndarray:
    return (_days(race_date) < np.datetime64(ERA_START, "D")).astype(float)


def _standardiser(frame: pd.DataFrame, features: Sequence[str]) -> tuple[dict, dict]:
    center, scale = {}, {}
    for name in features:
        x = frame[name].to_numpy(dtype=float)
        finite = x[np.isfinite(x)]
        mu = float(finite.mean()) if len(finite) else 0.0
        sd = float(finite.std()) if len(finite) else 0.0
        center[name], scale[name] = mu, (sd if sd > 0 else 1.0)
    return center, scale


def _fit_once(frame: pd.DataFrame, span: str, features: Sequence[str], ridge: float) -> SpanModel:
    center, scale = _standardiser(frame, features)
    codes = _codes(frame["race_id"])
    ln_q = np.log(_market_q(frame["win_odds"], codes))
    cols = [
        np.nan_to_num((frame[f].to_numpy(dtype=float) - center[f]) / scale[f], nan=0.0)
        for f in features
    ]
    names = list(features)
    if span == "from_2003":
        cols.append(_era(frame["race_date"]) * ln_q)
        names.append(ERA_COLUMN)
    X = np.column_stack(cols) if cols else np.zeros((len(frame), 0))
    fit = fit_conditional_logit(X, codes, frame["won"].to_numpy(), offset=ln_q, ridge=ridge)
    coefficients = {f: float(fit.coef[i] / scale[f]) for i, f in enumerate(features)}
    if span == "from_2003":
        coefficients[ERA_COLUMN] = float(fit.coef[-1])
    return SpanModel(
        span=span,
        columns=tuple(names),
        coefficients=coefficients,
        ridge=float(ridge),
        cv_loss={},
        center=center,
        scale=scale,
        features=tuple(features),
    )


def fit_span(
    train: pd.DataFrame,
    *,
    span: str,
    features: Sequence[str],
    ridge_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
) -> SpanModel:
    """The span's conditional logit, its ridge chosen by inner chronological CV on the grid."""
    if span not in SPANS:
        raise ValueError(f"span must be one of {SPANS}, got {span!r}")
    if not len(ridge_grid):
        raise ValueError("ridge_grid is empty")
    if span == "from_2014" and (_era(train["race_date"]) > 0).any():
        raise ValueError(f"from_2014 trains on races from {ERA_START} only; a row is earlier")
    features = tuple(features)
    splits = inner_folds(train["race_date"], n_splits=inner_splits, embargo_days=embargo_days)
    cv_loss: dict[float, float] = {}
    for ridge in ridge_grid:
        total, races = 0.0, 0
        for inner_train, valid in splits:
            vframe = train.iloc[valid]
            try:
                model = _fit_once(train.iloc[inner_train], span, features, ridge)
            except (ValueError, RuntimeError):
                total, races = np.inf, 1
                break
            codes = _codes(vframe["race_id"])
            loss = _winner_loss(model.predict(vframe), vframe["won"].to_numpy(), codes)
            loss = loss[np.isfinite(loss)]
            total += float(loss.sum())
            races += len(loss)
        cv_loss[ridge] = total / races if races else np.inf
    best = min(ridge_grid, key=lambda r: cv_loss[r])
    if not np.isfinite(cv_loss[best]):
        raise RuntimeError("no ridge on the grid gave a finite inner-CV loss")
    model = _fit_once(train, span, features, best)
    return dataclasses.replace(model, ridge=best, cv_loss=cv_loss)


# ---------------------------------------------------------------------------------------------
# The metric and the verdict
# ---------------------------------------------------------------------------------------------


def _quarter(stamp: pd.Timestamp) -> str:
    return f"{stamp.year}Q{stamp.quarter}"


def race_losses(pred: pd.DataFrame) -> pd.DataFrame:
    """Per race with a winner: meeting_id, quarter and the winner log loss of the market and of
    each span."""
    codes, races = pd.factorize(np.asarray(pred["race_id"], dtype=object))
    won = pred["won"].to_numpy(dtype=bool)
    out = pd.DataFrame(index=pd.Index(races, name="race_id"))
    first = (
        pd.DataFrame({"code": codes, "row": np.arange(len(pred))}).groupby("code")["row"].first()
    )
    out["meeting_id"] = pred["meeting_id"].to_numpy()[first.to_numpy()]
    dates = pd.to_datetime(pred["race_date"].to_numpy()[first.to_numpy()])
    out["quarter"] = [_quarter(d) for d in dates]
    for name, column in (("market", "q"), *((s, f"p_{s}") for s in SPANS)):
        out[f"ll_{name}"] = _winner_loss(pred[column].to_numpy(dtype=float), won, codes)
    return out[out["ll_market"].notna()]


def paired_table(losses: pd.DataFrame, *, n_boot: int, level: float, seed: int) -> pd.DataFrame:
    """One row per comparison and period: the mean per-race gain ll_baseline - ll_model and its
    meeting-clustered one-sided bounds."""
    periods = ["all", *sorted(losses["quarter"].unique())]
    rows = []
    for model, baseline in PAIRS:
        for period in periods:
            sub = losses if period == "all" else losses[losses["quarter"] == period]
            gain = sub[f"ll_{baseline}"] - sub[f"ll_{model}"]
            iv = paired_bootstrap(gain, sub["meeting_id"], n_boot=n_boot, level=level, seed=seed)
            rows.append(
                {
                    "model": model,
                    "baseline": baseline,
                    "period": period,
                    "races": len(sub),
                    "meetings": int(sub["meeting_id"].nunique()),
                    "gain": float(gain.mean()),
                    "lo": iv.lo,
                    "hi": iv.hi,
                }
            )
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame) -> str:
    """ "from_2003" when the long span's gain over the short one has lo > 0, "from_2014" when its
    hi < 0, else "no difference"."""
    row = table[
        (table["model"] == "from_2003")
        & (table["baseline"] == "from_2014")
        & (table["period"] == "all")
    ].iloc[0]
    if row["lo"] > 0:
        return "from_2003"
    if row["hi"] < 0:
        return "from_2014"
    return "no difference"


def return_table(
    pred: pd.DataFrame, *, min_edge: float, n_boot: int, level: float, seed: int
) -> pd.DataFrame:
    """Per span, the flat ¥100 on every runner with p x O >= min_edge, paid at the final price."""
    rows = []
    for span in SPANS:
        edge = pred[f"p_{span}"].to_numpy(dtype=float) * pred["win_odds"].to_numpy(dtype=float)
        bets = pred[edge >= min_edge]
        if len(bets) == 0:
            rows.append(
                {"model": span, "bets": 0, "return_per_100": np.nan, "lo": np.nan, "hi": np.nan}
            )
            continue
        paid = pd.Series(
            np.where(bets["won"].to_numpy(dtype=bool), 100.0 * bets["win_odds"], 0.0),
            index=bets.index,
        )
        iv = paired_bootstrap(paid, bets["meeting_id"], n_boot=n_boot, level=level, seed=seed)
        rows.append(
            {
                "model": span,
                "bets": len(bets),
                "return_per_100": float(paid.mean()),
                "lo": iv.lo,
                "hi": iv.hi,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# The spec and the study
# ---------------------------------------------------------------------------------------------


def _scheme_mapping(folds: FoldScheme | Mapping[str, Any]) -> dict:
    if isinstance(folds, FoldScheme):
        return dataclasses.asdict(folds)
    return dataclasses.asdict(FoldScheme.from_mapping(folds))


def build_spec(
    *,
    features: Sequence[str],
    folds: FoldScheme | Mapping[str, Any],
    first_test: date | str,
    ridge_grid: Sequence[float],
    inner_splits: int,
    bootstrap: Mapping[str, Any],
    min_edge: float,
) -> dict:
    """The pre-registered spec, plain JSON."""
    first = first_test if isinstance(first_test, str) else first_test.isoformat()
    spec = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "era_start": ERA_START.isoformat(),
        "spans": {span: start.isoformat() for span, start in SPAN_STARTS.items()},
        "model": "within-race conditional logit, u = ln q + f(x), ln q offset at 1",
        "features": list(features),
        "folds": _scheme_mapping(folds),
        "first_test": date.fromisoformat(first).isoformat(),
        "ridge_grid": [float(r) for r in ridge_grid],
        "inner_splits": int(inner_splits),
        "bootstrap": dict(bootstrap),
        "min_edge": float(min_edge),
    }
    return json.loads(json.dumps(spec))


@dataclass(frozen=True, eq=False)
class StudyResult:
    predictions: pd.DataFrame
    losses: pd.DataFrame
    table: pd.DataFrame
    returns: pd.DataFrame
    verdict: str
    failures: dict[str, str] = field(default_factory=dict)


def _boot(spec: dict) -> dict:
    b = spec["bootstrap"]
    return {"n_boot": int(b["n_boot"]), "level": float(b["level"]), "seed": int(b["seed"])}


def score_study(
    frame: pd.DataFrame,
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log=None,
) -> StudyResult:
    """Plan the folds, fit both spans per fold, score them on the fold's test races and append one
    registry record per fold x span. Refused before anything is read unless `spec` is frozen.

    A fold whose fit fails for either span is recorded (the failing span "failed", with the
    error in its notes) and left out of the paired scores, so both spans stay on one test set."""
    if registry.frozen_spec(FAMILY_ID) != spec:
        raise SpecNotFrozen(f"freeze {FAMILY_ID} with this spec before scoring")
    scheme = FoldScheme.from_mapping(spec["folds"])
    features = list(spec["features"])
    boot = _boot(spec)
    fold_scheme = "walk_forward:" + json.dumps(spec["folds"], sort_keys=True)
    folds = plan_folds(
        frame["race_date"], scheme=scheme, first_test=date.fromisoformat(spec["first_test"])
    )
    parts, failures = [], {}
    for fold in folds:
        label = fold.test_start.isoformat()
        test = frame.iloc[fold.test_idx]
        probs, errors, models = {}, {}, {}
        for span in SPANS:
            try:
                model = fit_span(
                    frame.iloc[fold.train_idx[span]],
                    span=span,
                    features=features,
                    ridge_grid=spec["ridge_grid"],
                    inner_splits=spec["inner_splits"],
                    embargo_days=scheme.embargo_days,
                )
                probs[span], models[span] = model.predict(test), model
            except (ValueError, RuntimeError) as exc:
                errors[span] = f"{type(exc).__name__}: {exc}"
        part = pd.DataFrame(
            {
                "race_id": test["race_id"],
                "race_date": test["race_date"],
                "meeting_id": test["meeting_id"],
                "won": test["won"].astype(bool),
                "win_odds": test["win_odds"].astype(float),
                "q": _market_q(test["win_odds"], _codes(test["race_id"])),
                "fold": label,
            },
            index=test.index,
        )
        records = []
        losses = None
        if not errors:
            for span in SPANS:
                part[f"p_{span}"] = probs[span]
            losses = race_losses(part)
            parts.append(part)
        else:
            failures[label] = "; ".join(f"{s}: {e}" for s, e in errors.items())
        for span in SPANS:
            notes, metrics, status = {"train_rows": str(len(fold.train_idx[span]))}, (), "scored"
            if span in errors:
                status, notes["error"] = "failed", errors[span]
            elif losses is None:
                status, notes["error"] = "failed", "the other span failed: fold not scored"
            if span in models:
                m = models[span]
                notes["ridge"] = repr(m.ridge)
                notes["coefficients"] = json.dumps(m.coefficients, sort_keys=True)
                notes["cv_loss"] = json.dumps({repr(k): v for k, v in m.cv_loss.items()})
            if losses is not None:
                gain = losses["ll_market"] - losses[f"ll_{span}"]
                iv = paired_bootstrap(gain, losses["meeting_id"], **boot)
                metrics = (
                    FoldMetric(
                        fold=label,
                        metric="gain_vs_market",
                        value=float(gain.mean()),
                        lo=iv.lo,
                        hi=iv.hi,
                        n=len(losses),
                    ),
                )
            records.append(
                RunRecord(
                    hypothesis_id=HYPOTHESIS_ID,
                    family_id=FAMILY_ID,
                    variant=span,
                    ticket=TICKET,
                    git_sha=git_sha,
                    data_builds=dict(data_builds or {}),
                    sources=tuple(sources),
                    fold_scheme=fold_scheme,
                    components={"model": "condlogit"},
                    params={"span": span, "fold": label},
                    metrics=metrics,
                    status=status,
                    notes=notes,
                )
            )
        registry.append_many(records)
        if log is not None:
            log(f"fold {label}: {'scored' if not errors else 'failed ' + failures[label]}")
    if not parts:
        raise RuntimeError(f"no fold was scored: {failures or 'no test window'}")
    predictions = pd.concat(parts)
    losses = race_losses(predictions)
    table = paired_table(losses, **boot)
    returns = return_table(predictions, min_edge=float(spec["min_edge"]), **boot)
    return StudyResult(
        predictions=predictions,
        losses=losses,
        table=table,
        returns=returns,
        verdict=verdict(table),
        failures=failures,
    )
