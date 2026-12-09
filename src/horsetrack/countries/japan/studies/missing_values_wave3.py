"""Wave 3 of the missing-value study: each family's marginal gain on the assembled policy (#1278).

The owner's decisions of 2026-12-07 (docs/feature-spec.md 1.2): from wave 3 on a concept declares
fold mean plus flag; the per-family fill menu runs only as a check (#1215's frozen choice rule,
which never changes a declared fill); a family is scored on top of the assembled policy of the
earlier waves plus a free coefficient on ln q, not against the bare market. Waves 1 and 2 (#1215,
#1240) stand as recorded.

- `build_spec(*, base, families, checked, menu, quarters, decision, penalty_grid, inner_splits,
  embargo_days, bootstrap)`: the pre-registered spec, plain JSON. `base` maps each base family to
  `{"columns", "fill"}` (plus `"neutral"` per column for a neutral fill); `families` (scored
  marginally, then jointly) and `checked` (the check only) map a family to its columns and
  declared fill; `menu` covers exactly families + checked. ValueError for a fill off the Fill
  enum, a neutral fill without a value per column, a family or column named twice, a menu not
  covering exactly families + checked, a declared fill off its menu, a decision other than T-10
  or T-3, a non-positive ridge.
- `study_spec()`: the real spec. Base: wave 1's and wave 2's families (`missing_values_run
  .FAMILIES`, `missing_values_wave2.FAMILIES`) with the fill each Concept declares at the
  decision, read when the spec is built. Families: `FAMILIES` (course_draw, going,
  field_relative; weather, #1283, scored by a later run of this protocol once it lands). Checked:
  `CHECKED` (jrdb_joa and debut, declared fold mean by #1287 with no study behind them). #1240's
  quarters, decision, penalty grid, inner splits, embargo, bootstrap and choice rule.
- The model everywhere is one within-race conditional logit at the market offset: the base holds
  b x ln q (ln q as a free column, so its coefficient is 1 + b) and every base family's columns
  with its declared fill; per quarter every transform and the ridge (inner CV on the frozen grid)
  are fitted on the outer training rows only (`missing_values.fit_design`).
- `score_marginal`: per family, base + the family (declared fill) against the base; `score_check`:
  per family of families + checked, each menu fill on the same base and the frozen rule's pick
  (reported, never applied); `score_joint`: base + every family against the base and the market.
  All refused (`missing_values.SpecNotFrozen`) unless the spec is frozen under `FAMILY_ID`; one
  registry record per scored unit, failures included. `Fits` shares the fitted models of one
  frame across the stages (the base is fitted once per quarter).
- `run_study(...)`: refuse an in-repo `out_dir`, freeze, read once (`missing_values_run
  .load_eligible`, the owner's eligibility rule of #1292), marginal, check, joint, the private
  report through `write_report`; a failure after the freeze is recorded and re-raised. The
  holdout is never opened.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import Fill, default_registry
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run
from horsetrack.countries.japan.studies import missing_values_wave2 as w2
from horsetrack.countries.japan.studies.speed_run import markdown_table

FAMILY_ID = "japan-missing-values-v3"
HYPOTHESIS_ID = "E1278"
TICKET = 1278
COUNTRY = "japan"
# A pre-registered handful of each wave-3 concept's features, a spread of its ideas (#1275-#1277).
FAMILIES = {
    "course_draw": [
        "draw_rel",
        "draw_rel_x_field_size",
        "draw_third_win_rate",
        "draw_third_ae",
        "draw_third_starts",
        "draw_style_win_rate",
        "draw_style_ae",
        "draw_style_starts",
    ],
    "going": [
        "horse_going_ae",
        "horse_going_starts",
        "going_off_x_horse_going_ae",
        "going_off_x_sire_ae",
        "doy_sin_x_age_months",
        "doy_cos_x_age_months",
        "doy_sin_x_sex_female",
        "doy_cos_x_sex_female",
    ],
    "field_relative": [
        "field_z_figure_decayed",
        "field_rank_figure_decayed",
        "field_z_finish_pct",
        "field_z_idm",
        "field_z_total_index",
        "field_z_jockey_ae",
        "field_z_trainer_ae",
        "class_x_figure_decayed",
    ],
}
# Declared fold mean by #1287 without a study: the check runs the frozen rule on them.
CHECKED = {
    "jrdb_joa": [
        "jrdb_joa_cid_score",
        "jrdb_joa_cid_training_score",
        "jrdb_joa_cid_stable_score",
        "jrdb_joa_ls_index",
        "jrdb_joa_base_odds_log_ratio",
        "jrdb_joa_ls_index_rank_gap",
        "jrdb_joa_cid_rank_gap",
    ],
    "debut": ["is_debut", "first_jra_run"],
}
MENU_FILLS = ("fold_mean", "median", "race_mean", "native_nan")
CHOICE = "the first fill of the menu (simplest first) the best fill does not clearly beat"
MODEL = (
    "within-race conditional logit at the market offset; the base holds ln q as a free column "
    "(b x ln q) and every base family's columns with its declared fill; a scored family adds its "
    "columns with its declared fill (the check: each menu fill); columns standardised on the "
    "training rows; per quarter every transform and the ridge (inner CV on the frozen grid) "
    "fitted on the outer training rows only"
)
STAGES = (
    "marginal: per family, base + family against the base, paired and meeting-clustered, per "
    "quarter and overall, with and without missing values; check: each menu fill on the same base "
    "under the frozen choice rule, reported and never applied; joint: base + every family against "
    "the base and against the bare market"
)
_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError)


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def _policy(kind: str, family: str, entry: Mapping[str, Any], seen: set[str]) -> dict:
    columns = [str(c) for c in entry["columns"]]
    if not columns or len(set(columns)) != len(columns):
        raise ValueError(f"{kind} family {family!r}: the columns must be distinct, non-empty")
    if seen & set(columns):
        raise ValueError(f"{kind} family {family!r}: {sorted(seen & set(columns))} taken")
    seen |= set(columns)
    fill = ms._fill(entry["fill"])
    out: dict[str, Any] = {"columns": columns, "fill": fill.value}
    if fill is Fill.NEUTRAL or entry.get("neutral"):
        values = entry.get("neutral") or {}
        absent = [c for c in columns if c not in values]
        if absent:
            raise ValueError(f"{kind} family {family!r}: no neutral value for {absent}")
        out["neutral"] = {c: float(values[c]) for c in columns}
    return out


def build_spec(
    *,
    base: Mapping[str, Mapping[str, Any]],
    families: Mapping[str, Mapping[str, Any]],
    checked: Mapping[str, Mapping[str, Any]],
    menu: Mapping[str, Sequence[str]],
    quarters: Sequence[str],
    decision: str,
    penalty_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
    bootstrap: Mapping[str, Any],
) -> dict:
    """Wave 3's pre-registered spec, plain JSON (module docstring)."""
    if decision not in ms.DECISIONS:
        raise ValueError(f"decision must be one of {ms.DECISIONS}, got {decision!r}")
    names = [*base, *families, *checked]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"families {twice} are named twice across base, families and checked")
    if set(menu) != {*families, *checked}:
        raise ValueError(f"the menu's families {sorted(menu)} must be families + checked")
    if not penalty_grid or any(not float(r) > 0 for r in penalty_grid):
        raise ValueError(f"the penalty grid must hold positive ridges, got {penalty_grid!r}")
    seen: set[str] = set()
    spec_base = {f: _policy("base", f, p, seen) for f, p in base.items()}
    scored = {f: _policy("scored", f, p, seen) for f, p in families.items()}
    check = {f: _policy("checked", f, p, seen) for f, p in checked.items()}
    spec_menu = {}
    for family, policy in {**scored, **check}.items():
        fills = [ms._fill(f) for f in menu[family]]
        if not fills or len(set(fills)) != len(fills):
            raise ValueError(f"family {family!r}: the menu must list distinct fills")
        if Fill.NEUTRAL in fills and "neutral" not in policy:
            raise ValueError(f"family {family!r}: a neutral fill on the menu needs its values")
        spec_menu[family] = [f.value for f in fills]
        if policy["fill"] not in spec_menu[family]:
            raise ValueError(f"family {family!r}: the declared {policy['fill']!r} is off its menu")
    spec = {
        "family_id": FAMILY_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "ticket": TICKET,
        "model": MODEL,
        "stages": STAGES,
        "base": spec_base,
        "families": scored,
        "checked": check,
        "menu": spec_menu,
        "quarters": list(quarters),
        "decision": decision,
        "penalty_grid": [float(r) for r in penalty_grid],
        "inner_splits": int(inner_splits),
        "embargo_days": int(embargo_days),
        "bootstrap": dict(bootstrap),
        "choice": CHOICE,
    }
    return json.loads(json.dumps(spec))


def base_policy(decision: str = run.DECISION) -> dict:
    """Wave 1's and wave 2's families with the fill each Concept declares at `decision`."""
    features = default_registry()
    neutral = {**run.NEUTRAL, **w2.NEUTRAL}
    out = {}
    for family, columns in {**run.FAMILIES, **w2.FAMILIES}.items():
        fill = features.concept(family).fill_at(decision)
        if not isinstance(fill, Fill):
            raise ValueError(f"base concept {family!r} declares no fill at {decision}")
        out[family] = {"columns": list(columns), "fill": fill.value}
        if fill is Fill.NEUTRAL:
            out[family]["neutral"] = dict(neutral[family])
    return out


def _declared(columns: Mapping[str, Sequence[str]], decision: str) -> dict:
    features = default_registry()
    out = {}
    for family, cols in columns.items():
        fill = features.concept(family).fill_at(decision)
        if not isinstance(fill, Fill):
            raise ValueError(f"concept {family!r} declares no fill at {decision}")
        out[family] = {"columns": list(cols), "fill": fill.value}
    return out


def study_spec() -> dict:
    decision = run.DECISION
    spec = build_spec(
        base=base_policy(decision),
        families=_declared(FAMILIES, decision),
        checked=_declared(CHECKED, decision),
        menu={family: list(MENU_FILLS) for family in [*FAMILIES, *CHECKED]},
        quarters=w2.scored_quarters(),
        decision=decision,
        penalty_grid=run.PENALTY_GRID,
        inner_splits=run.INNER_SPLITS,
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        bootstrap=run.bootstrap_settings(),
    )
    data = dict(run.DATA_RULES) | {
        "columns": "the base, scored and checked families' store columns, merged on the runner keys"
    }
    return spec | {"sources": list(run.SOURCES), "data": data}


def load_spec(spec: dict) -> dict:
    """`spec` with every family's columns (base, scored, checked) under "families", for the store
    read and the coverage panel."""
    every = {**spec["base"], **spec["families"], **spec["checked"]}
    return spec | {"families": {family: p["columns"] for family, p in every.items()}}


# ---------------------------------------------------------------------------------------------
# The fitted models
# ---------------------------------------------------------------------------------------------


def _key(policies: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(
        [[list(p["columns"]), p["fill"], p.get("neutral")] for p in policies], sort_keys=True
    )


class Fits:
    """The models of one frame under one spec, per quarter, each fitted once (the base shared by
    every stage). A model is the base's ln q column plus the given family policies."""

    def __init__(self, frame: pd.DataFrame, spec: dict):
        self.frame = frame
        self.spec = spec
        self.folds = ms.outer_folds(
            frame["race_date"], quarters=spec["quarters"], embargo_days=spec["embargo_days"]
        )
        self._done: dict[tuple[str, str], ms.VariantFit | Exception] = {}

    def fit(self, fold: ms.OuterFold, policies: Sequence[Mapping[str, Any]]) -> ms.VariantFit:
        key = (fold.quarter, _key(policies))
        if key not in self._done:
            try:
                self._done[key] = self._fit(fold, list(policies))
            except _ERRORS as exc:
                self._done[key] = exc
        done = self._done[key]
        if isinstance(done, Exception):
            raise done
        return done

    def _fit(self, fold: ms.OuterFold, policies: list[Mapping[str, Any]]) -> ms.VariantFit:
        train = self.frame.iloc[fold.train_idx]
        test = self.frame.iloc[fold.test_idx]
        if not len(test) or not len(train):
            raise ValueError("no test or no training row")

        def design(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            blocks = [ms._design("calibration", a, b, (), None)]
            blocks += [
                ms._design(p["fill"], a, b, p["columns"], p.get("neutral")) for p in policies
            ]
            return np.hstack([x for x, _ in blocks]), np.hstack([y for _, y in blocks])

        return ms.fit_design(
            design,
            train,
            test,
            penalty_grid=self.spec["penalty_grid"],
            inner_splits=self.spec["inner_splits"],
            embargo_days=self.spec["embargo_days"],
        )

    def base(self) -> list[dict]:
        return list(self.spec["base"].values())

    def predictions(
        self, fold: ms.OuterFold, columns: Sequence[str], p: Mapping[str, np.ndarray]
    ) -> pd.DataFrame:
        test = self.frame.iloc[fold.test_idx]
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
        for name, values in p.items():
            pred[f"p_{name}"] = values
        return pred


def _fits(frame: pd.DataFrame, spec: dict, fits: Fits | None) -> Fits:
    if fits is None:
        return Fits(frame, spec)
    if fits.frame is not frame or fits.spec != spec:
        raise ValueError("the shared fits belong to another frame or spec")
    return fits


def _gain_table(losses: pd.DataFrame, reference: str, model: str, boot: dict) -> pd.DataFrame:
    """Per period x subset the mean gain ll_<reference> - ll_<model> and its bounds."""
    paired = losses.assign(ll_market=losses[f"ll_{reference}"])
    return ms.paired_table(paired, [model], **boot).drop(columns="variant")


def _metric(losses: pd.DataFrame, quarter: str, name: str, reference: str, model: str, boot):
    gain = losses[f"ll_{reference}"] - losses[f"ll_{model}"]
    iv = paired_bootstrap(gain, losses["meeting_id"], **boot)
    return FoldMetric(
        fold=quarter,
        metric=name,
        value=float(gain.mean()),
        lo=iv.lo,
        hi=iv.hi,
        n=len(losses),
    )


def _fit_notes(train_rows: int, test_rows: int, **fits: ms.VariantFit) -> dict[str, str]:
    notes = {"train_rows": str(train_rows), "test_rows": str(test_rows)}
    for name, fit in fits.items():
        notes[f"{name}_ridge"] = repr(fit.ridge)
        notes[f"{name}_coef"] = json.dumps(list(fit.coef))
    return notes


@dataclasses.dataclass(frozen=True)
class _Keep:
    spec: dict
    git_sha: str
    sources: tuple[str, ...]
    data_builds: Mapping[str, str] | None

    def record(self, variant: str, components: dict, params: dict, **fields) -> RunRecord:
        return RunRecord(
            hypothesis_id=self.spec["hypothesis_id"],
            family_id=self.spec["family_id"],
            variant=variant,
            ticket=self.spec["ticket"],
            git_sha=self.git_sha,
            data_builds=dict(self.data_builds or {}),
            sources=tuple(self.sources),
            fold_scheme=ms.fold_scheme(self.spec),
            components={"model": "condlogit", **components},
            params=params,
            **fields,
        )


def _rows(fold: ms.OuterFold) -> tuple[int, int]:
    return len(fold.train_idx), len(fold.test_idx)


# ---------------------------------------------------------------------------------------------
# The marginal stage
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class MarginalResult:
    losses: dict[str, pd.DataFrame]
    table: pd.DataFrame
    fits: list[dict] = dataclasses.field(default_factory=list)
    failures: dict[str, str] = dataclasses.field(default_factory=dict)


def score_marginal(
    frame: pd.DataFrame,
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    fits: Fits | None = None,
) -> MarginalResult:
    """Per scored family, base + the family (declared fill) against the base, per quarter; one
    record per family x quarter (module docstring)."""
    ms.require_frozen(registry, spec)
    fits = _fits(frame, spec, fits)
    boot = ms._boot(spec)
    keep = _Keep(spec, git_sha, sources, data_builds)
    losses, tables, notes_out, failures = {}, [], [], {}
    for family, policy in spec["families"].items():
        parts = []
        for fold in fits.folds:
            components = {"fill": policy["fill"]}
            params = {"stage": "marginal", "family": family, "quarter": fold.quarter}
            variant = f"marginal:{family}"
            try:
                base = fits.fit(fold, fits.base())
                with_ = fits.fit(fold, [*fits.base(), policy])
            except _ERRORS as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures[f"{family}:{fold.quarter}"] = error
                record = keep.record(
                    variant, components, params, metrics=(), status="failed", notes={"error": error}
                )
            else:
                pred = fits.predictions(fold, policy["columns"], {"base": base.p, "with": with_.p})
                parts.append(pred)
                quarter = ms.race_losses(pred, ["base", "with"])
                metric = _metric(quarter, fold.quarter, "gain_vs_base", "base", "with", boot)
                notes = _fit_notes(*_rows(fold), base=base, with_family=with_)
                notes_out.append({"family": family, "quarter": fold.quarter, **notes})
                record = keep.record(
                    variant, components, params, metrics=(metric,), status="scored", notes=notes
                )
            registry.append_many([record])
            if log is not None:
                log(f"marginal:{family}:{fold.quarter}: {record.status}")
        if not parts:
            raise RuntimeError(f"marginal {family!r}: no quarter was scored: {failures}")
        fam = ms.race_losses(pd.concat(parts), ["base", "with"])
        losses[family] = fam[
            ["quarter", "meeting_id", "missing", "ll_market", "ll_base", "ll_with"]
        ]
        tables.append(_gain_table(fam, "base", "with", boot).assign(family=family))
    table = pd.concat(tables, ignore_index=True)
    table = table[["family", *[c for c in table.columns if c != "family"]]]
    return MarginalResult(losses=losses, table=table, fits=notes_out, failures=failures)


# ---------------------------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class CheckResult:
    losses: dict[str, pd.DataFrame]
    table: pd.DataFrame
    chosen: dict[str, str]
    declared: dict[str, str]
    failures: dict[str, str] = dataclasses.field(default_factory=dict)


def score_check(
    frame: pd.DataFrame,
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    fits: Fits | None = None,
) -> CheckResult:
    """Per family of families + checked, every menu fill on the same base and the frozen rule's
    pick, reported and never applied; one record per family x fill x quarter. A family-quarter
    where any fill fails is recorded failed for every fill and left out (one race set)."""
    ms.require_frozen(registry, spec)
    fits = _fits(frame, spec, fits)
    boot = ms._boot(spec)
    keep = _Keep(spec, git_sha, sources, data_builds)
    every = {**spec["families"], **spec["checked"]}
    losses, tables, chosen, failures = {}, [], {}, {}
    for family, declared in every.items():
        menu = spec["menu"][family]
        parts = []
        for fold in fits.folds:
            results, errors = {}, {}
            try:
                base = fits.fit(fold, fits.base())
            except _ERRORS as exc:
                errors = dict.fromkeys(menu, f"base: {type(exc).__name__}: {exc}")
            else:
                for fill in menu:
                    policy = {"columns": declared["columns"], "fill": fill}
                    if "neutral" in declared:
                        policy["neutral"] = declared["neutral"]
                    try:
                        results[fill] = fits.fit(fold, [*fits.base(), policy])
                    except _ERRORS as exc:
                        errors[fill] = f"{type(exc).__name__}: {exc}"
            records = []
            if errors:
                failures[f"{family}:{fold.quarter}"] = "; ".join(
                    f"{v}: {e}" for v, e in errors.items()
                )
                for fill in menu:
                    error = errors.get(fill, "another fill failed: quarter not scored")
                    records.append(
                        keep.record(
                            f"check:{family}:{fill}",
                            {"fill": fill},
                            {
                                "stage": "check",
                                "family": family,
                                "variant": fill,
                                "quarter": fold.quarter,
                            },
                            metrics=(),
                            status="failed",
                            notes={"error": error},
                        )
                    )
            else:
                p = {"base": base.p, **{fill: results[fill].p for fill in menu}}
                pred = fits.predictions(fold, declared["columns"], p)
                parts.append(pred)
                quarter = ms.race_losses(pred, ["base", *menu])
                for fill in menu:
                    metric = _metric(quarter, fold.quarter, "gain_vs_base", "base", fill, boot)
                    notes = _fit_notes(*_rows(fold), base=base, with_family=results[fill])
                    records.append(
                        keep.record(
                            f"check:{family}:{fill}",
                            {"fill": fill},
                            {
                                "stage": "check",
                                "family": family,
                                "variant": fill,
                                "quarter": fold.quarter,
                            },
                            metrics=(metric,),
                            status="scored",
                            notes=notes,
                        )
                    )
            registry.append_many(records)
            if log is not None:
                log(f"check:{family}:{fold.quarter}: {'failed' if errors else 'scored'}")
        if not parts:
            raise RuntimeError(f"check {family!r}: no quarter was scored: {failures}")
        fam = ms.race_losses(pd.concat(parts), ["base", *menu])
        losses[family] = fam
        chosen[family] = ms.choose_fill(fam, menu, **boot)
        for fill in menu:
            tables.append(_gain_table(fam, "base", fill, boot).assign(family=family, fill=fill))
    table = pd.concat(tables, ignore_index=True)
    table = table[["family", "fill", *[c for c in table.columns if c not in ("family", "fill")]]]
    return CheckResult(
        losses=losses,
        table=table,
        chosen=chosen,
        declared={family: p["fill"] for family, p in every.items()},
        failures=failures,
    )


# ---------------------------------------------------------------------------------------------
# The joint stage
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class JointResult:
    losses: pd.DataFrame
    table: pd.DataFrame
    fits: list[dict] = dataclasses.field(default_factory=list)
    failures: dict[str, str] = dataclasses.field(default_factory=dict)
    predictions: pd.DataFrame | None = None


def score_joint(
    frame: pd.DataFrame,
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    fits: Fits | None = None,
) -> JointResult:
    """Base + every scored family (declared fills) in one model per quarter, against the base and
    the bare market; one record per quarter. `missing`: any scored family's column missing."""
    ms.require_frozen(registry, spec)
    fits = _fits(frame, spec, fits)
    boot = ms._boot(spec)
    keep = _Keep(spec, git_sha, sources, data_builds)
    added = list(spec["families"].values())
    columns = [c for p in added for c in p["columns"]]
    fills = json.dumps({f: p["fill"] for f, p in spec["families"].items()}, sort_keys=True)
    parts, notes_out, failures = [], [], {}
    for fold in fits.folds:
        params = {"stage": "joint", "quarter": fold.quarter}
        try:
            base = fits.fit(fold, fits.base())
            joint = fits.fit(fold, [*fits.base(), *added])
        except _ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures[fold.quarter] = error
            record = keep.record(
                "joint",
                {"fill": fills},
                params,
                metrics=(),
                status="failed",
                notes={"error": error},
            )
        else:
            pred = fits.predictions(fold, columns, {"base": base.p, "joint": joint.p})
            parts.append(pred)
            quarter = ms.race_losses(pred, ["base", "joint"])
            metrics = (
                _metric(quarter, fold.quarter, "gain_vs_base", "base", "joint", boot),
                _metric(quarter, fold.quarter, "gain_vs_market", "market", "joint", boot),
            )
            notes = _fit_notes(*_rows(fold), base=base, joint=joint)
            notes_out.append({"quarter": fold.quarter, **notes})
            record = keep.record(
                "joint", {"fill": fills}, params, metrics=metrics, status="scored", notes=notes
            )
        registry.append_many([record])
        if log is not None:
            log(f"joint:{fold.quarter}: {record.status}")
    if not parts:
        raise RuntimeError(f"the joint stage scored no quarter: {failures}")
    predictions = pd.concat(parts)
    losses = ms.race_losses(predictions, ["base", "joint"])
    table = pd.concat(
        [
            _gain_table(losses, against, "joint", boot).assign(against=against)
            for against in ("base", "market")
        ],
        ignore_index=True,
    )
    table = table[["against", *[c for c in table.columns if c != "against"]]]
    return JointResult(
        losses=losses, table=table, fits=notes_out, failures=failures, predictions=predictions
    )


# ---------------------------------------------------------------------------------------------
# The report and the run
# ---------------------------------------------------------------------------------------------


def render_report(
    marginal: MarginalResult,
    check: CheckResult,
    joint: JointResult,
    panel: pd.DataFrame,
    counts: dict,
    about: dict,
    *,
    dropped: pd.DataFrame | None = None,
) -> str:
    """The private report (D21: built on JRA-VAN, JRDB and Team-Nave)."""
    m, c, j = marginal.table, check.table, joint.table
    verdict = [
        {
            "family": family,
            "declared": check.declared[family],
            "check_pick": check.chosen[family],
            "agrees": check.declared[family] == check.chosen[family],
        }
        for family in check.declared
    ]
    lines = [
        f"# Missing-value study wave 3, marginal gain on the assembled policy (Japan, #{TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Gains are per-race winner "
        "log loss of the reference minus the model's (positive: the model is better), with the "
        "one-sided meeting-bootstrap bounds (D7). The base is the conditional logit with b x ln q "
        "and the eight wave 1+2 families with their declared fills.",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        "## Data",
        "",
        markdown_table([counts]),
        "",
        *run.render_dropped(dropped),
        "## Marginal: each family over the base, all scored quarters",
        "",
        markdown_table(m[m["period"] == "all"]),
        "",
        "## Marginal by quarter (all races)",
        "",
        markdown_table(m[(m["period"] != "all") & (m["subset"] == "all")]),
        "",
        "## Check: the declared fill against the frozen rule's pick (never applied)",
        "",
        markdown_table(verdict),
        "",
        "### Check gains over the base, all scored quarters",
        "",
        markdown_table(c[c["period"] == "all"]),
        "",
        "### Check gains by quarter (all races)",
        "",
        markdown_table(c[(c["period"] != "all") & (c["subset"] == "all")]),
        "",
        "## Joint: base + every scored family, against the base and the market",
        "",
        markdown_table(j[j["period"] == "all"]),
        "",
        "### Joint by quarter (all races)",
        "",
        markdown_table(j[(j["period"] != "all") & (j["subset"] == "all")]),
        "",
        "### Calibration by band (pooled out-of-sample; band of each model's own p)",
        "",
        markdown_table(ms.calibration_by_band(joint.predictions, ["base", "joint"], run.Q_BANDS)),
        "",
        "## Coverage panel",
        "",
        markdown_table(panel),
        "",
        "## Fits (ridge picked, coefficients in policy column order: ln q first)",
        "",
        markdown_table(marginal.fits),
        "",
        markdown_table(joint.fits),
        "",
        "## Failures",
        "",
        markdown_table(
            [
                {"stage": stage, "unit": k, "error": v}
                for stage, failed in (
                    ("marginal", marginal.failures),
                    ("check", check.failures),
                    ("joint", joint.failures),
                )
                for k, v in failed.items()
            ]
        ),
    ]
    return "\n".join(lines) + "\n"


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    declared: dict[str, str]
    check: dict[str, str]
    failed: int


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], pd.DataFrame] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Freeze, read, marginal, check, joint, record, report (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    if spec.get("family_id") != FAMILY_ID:
        raise ValueError(f"wave 3 runs only a {FAMILY_ID} spec, got {spec.get('family_id')!r}")
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(FAMILY_ID, spec)  # before any store file is opened

    builds: dict[str, str] = {}
    counts: dict = {}
    dropped = None
    try:
        if load is None:
            wide = load_spec(spec)
            builds = run.store_builds(wide)
            frame, dropped = run.load_eligible(wide, counts)
        else:
            frame = load(spec)
            counts = {"model_rows": len(frame), "model_races": int(frame["race_id"].nunique())}
        if log is not None:
            log(f"frame: {counts.get('model_rows')} rows, {counts.get('model_races')} races")
        keep = dict(
            git_sha=git_sha,
            sources=run.SOURCES,
            data_builds=builds,
            log=log,
            fits=Fits(frame, spec),
        )
        marginal = score_marginal(frame, spec=spec, registry=registry, **keep)
        check = score_check(frame, spec=spec, registry=registry, **keep)
        joint = score_joint(frame, spec=spec, registry=registry, **keep)
        panel = run.coverage(frame, load_spec(spec))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        scored = spec | {"families": {**spec["families"], **spec["checked"]}}
        registry.append_many(run._failed_records(error, git_sha, builds, scored))
        raise
    about = {
        "family": f"`{FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frame",
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report = write_report(
        out_dir / "missing-values" / f"{FAMILY_ID}-{spec_hash[:16]}.md",
        render_report(marginal, check, joint, panel, counts, about, dropped=dropped),
        sources=run.SOURCES,
    )
    return RunOutcome(
        spec_hash=spec_hash,
        report_path=report,
        declared=dict(check.declared),
        check=dict(check.chosen),
        failed=len(marginal.failures) + len(check.failures) + len(joint.failures),
    )
