"""Wave 2 of the missing-value study: the #1215 protocol on the wave-2 families (#1240).

The families connections, workouts, body_weight, pedigree and attributes get their fill by the
test frozen in #1215 (`studies.missing_values`, feature-spec 1.2 steps 1-7): one family at a time
against the fixed base (stage 1, `missing_values.score_study`), then the assembled policy of all
eight families jointly (stage 2, `score_joint`). The store read and the report reuse
`studies.missing_values_run`.

- `build_spec(...)`: `missing_values.build_spec` of the staged families under this module's
  identity, plus `fixed` (each wave-1 family's columns and declared fill) and the joint procedure,
  so the joint stage is frozen with the rest.
- `study_spec()`: the real spec: `FAMILIES` (a pre-registered handful of each wave-2 concept's
  numeric features, a spread of its ideas), `MENU` (fold_mean, median, race_mean, native_nan: no
  wave-2 family has a natural neutral, see `NEUTRAL`), the development quarters from 2013Q1 on
  (the connections priors were tuned on rides before 2013-01-01, owner on #1236), and wave 1's
  decision, model, penalty grid, inner splits, embargo and bootstrap. The fixed part is wave 1's
  `missing_values_run.FAMILIES`, each with the fill its Concept declares.
- `score_joint(...)`: one within-race conditional logit at the market offset holding every
  family's columns (fixed families with their fill, staged ones with stage 1's choice), fitted per
  quarter on the outer training rows (ridge by inner CV); one record per quarter.
- `run_study(...)`: refuse an in-repo `out_dir`, freeze, read once, stage 1, stage 2 (it changes
  no fill), the private report through `write_report`; a failure after the freeze is recorded and
  re-raised. The holdout is never opened.

The rows are wave 1's (`missing_values_run.load_eligible`): the runners priced at the decision of
the races kept by `missing_values_run.drop_ineligible`, the owner's rule of 2026-12-07 (#1292),
which drops (a) races with fewer than two runners priced and (b) races whose winner had no price
(outcome dependent, a known upward bias, kept knowingly). The report lists the dropped races by
reason per quarter.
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
from horsetrack.countries.japan.studies.speed_run import markdown_table

FAMILY_ID = "japan-missing-values-v2"
HYPOTHESIS_ID = "E1240"
TICKET = 1240
COUNTRY = "japan"
# Owner (#1236): the connections priors were tuned on rides before this day, so no scored quarter
# starts before it.
FIRST_SCORED_DAY = "2013-01-01"
FAMILIES = {
    "connections": [
        "jockey_win",
        "jockey_ae",
        "jockey_surface_distance_ae",
        "trainer_win",
        "trainer_ae",
        "trainer_layoff_ae",
        "trainer_run_index_ae",
        "jockey_trainer_ae",
    ],
    "workouts": [
        "wk_n_28d",
        "wk_days_since_last",
        "wk_ff_vs_par_latest",
        "wk_ff_vs_par_best",
        "wk_ff_vs_par_trend",
        "wk_n_28d_vs_trainer",
        "wk_cyb_training_eval_1",
        "wk_cha_effort_all_out",
    ],
    "body_weight": [
        "body_wt_kg",
        "body_wt_change_kg",
        "body_wt_dev_kg",
        "body_wt_z",
        "first_weigh_in",
    ],
    "pedigree": [
        "sire_win_rate",
        "sire_ae",
        "dam_sire_ae",
        "sire_debut_ae",
        "sire_first3_ae",
        "dam_produce_ae",
        "breeder_ae",
        "sale_price_rel",
    ],
    "attributes": [
        "age_months",
        "sex_female",
        "career_starts",
        "career_class_reached",
        "career_win_prize_log",
        "owner_ae",
        "stable_size",
        "origin_nar_history",
    ],
}
# No natural neutral (spec 1.2): a wave-2 NaN is history absent, not published, not yet available
# or a source not yet existing; an observed absence already carries its 0 in the store (counts),
# and a 0 for an unobserved window would be synthesised.
NEUTRAL: dict[str, dict[str, float]] = {}
MENU = {family: ["fold_mean", "median", "race_mean", "native_nan"] for family in FAMILIES}
JOINT = (
    "one within-race conditional logit at the market offset holding every family's columns, "
    "the fixed families with their fixed fill and the staged ones with stage 1's choice; per "
    "quarter, every transform and the ridge (inner CV) fitted on the outer training rows only"
)


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def _fixed_policy(fixed: Mapping[str, Mapping[str, Any]], staged: Mapping[str, Sequence[str]]):
    both = sorted(set(fixed) & set(staged))
    if both:
        raise ValueError(f"families {both} are both fixed and staged")
    seen = {c for cols in staged.values() for c in cols}
    out = {}
    for family, policy in fixed.items():
        columns = [str(c) for c in policy["columns"]]
        if not columns or len(set(columns)) != len(columns):
            raise ValueError(f"fixed family {family!r}: the columns must be distinct, non-empty")
        if seen & set(columns):
            raise ValueError(f"fixed family {family!r}: {sorted(seen & set(columns))} taken")
        seen |= set(columns)
        fill = ms._fill(policy["fill"])
        entry: dict[str, Any] = {"columns": columns, "fill": fill.value}
        if fill is Fill.NEUTRAL:
            values = policy.get("neutral") or {}
            absent = [c for c in columns if c not in values]
            if absent:
                raise ValueError(f"fixed family {family!r}: no neutral value for {absent}")
            entry["neutral"] = {c: float(values[c]) for c in columns}
        out[family] = entry
    return out


def build_spec(
    *,
    fixed: Mapping[str, Mapping[str, Any]],
    families: Mapping[str, Sequence[str]],
    menu: Mapping[str, Sequence[str]],
    neutral: Mapping[str, Mapping[str, float]],
    quarters: Sequence[str],
    decision: str,
    penalty_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
    bootstrap: Mapping[str, Any],
) -> dict:
    """Wave 2's pre-registered spec, plain JSON (module docstring)."""
    spec = ms.build_spec(
        families=families,
        menu=menu,
        neutral=neutral,
        quarters=quarters,
        decision=decision,
        penalty_grid=penalty_grid,
        inner_splits=inner_splits,
        embargo_days=embargo_days,
        bootstrap=bootstrap,
        family_id=FAMILY_ID,
        hypothesis_id=HYPOTHESIS_ID,
        ticket=TICKET,
    )
    spec |= {"fixed": _fixed_policy(fixed, families), "joint": JOINT}
    return json.loads(json.dumps(spec))


def fixed_policy() -> dict:
    """Wave 1's families with the fill each Concept declares (#1215)."""
    features = default_registry()
    out = {}
    for family, columns in run.FAMILIES.items():
        fill = features.concept(family).fill
        if not isinstance(fill, Fill):
            raise ValueError(f"wave-1 concept {family!r} declares no fill")
        out[family] = {"columns": list(columns), "fill": fill.value}
        if fill is Fill.NEUTRAL:
            out[family]["neutral"] = dict(run.NEUTRAL[family])
    return out


def scored_quarters() -> list[str]:
    first = np.datetime64(FIRST_SCORED_DAY, "D")
    return [q for q in ms.DEV_QUARTERS if ms._quarter_start(q) >= first]


def study_spec() -> dict:
    spec = build_spec(
        fixed=fixed_policy(),
        families=FAMILIES,
        menu=MENU,
        neutral=NEUTRAL,
        quarters=scored_quarters(),
        decision=run.DECISION,
        penalty_grid=run.PENALTY_GRID,
        inner_splits=run.INNER_SPLITS,
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        bootstrap=run.bootstrap_settings(),
    )
    data = dict(run.DATA_RULES) | {
        "columns": "the fixed and the staged families' store columns, merged on the runner keys"
    }
    return spec | {"sources": list(run.SOURCES), "data": data}


def load_spec(spec: dict) -> dict:
    """`spec` with every family (fixed and staged) under "families", for the store read."""
    fixed = {family: policy["columns"] for family, policy in spec["fixed"].items()}
    return spec | {"families": fixed | spec["families"]}


# ---------------------------------------------------------------------------------------------
# The joint stage
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class JointResult:
    losses: pd.DataFrame
    table: pd.DataFrame
    policy: dict[str, dict]
    fits: list[dict] = dataclasses.field(default_factory=list)
    failures: dict[str, str] = dataclasses.field(default_factory=dict)
    predictions: pd.DataFrame | None = None


def joint_policy(
    spec: dict,
    chosen: Mapping[str, str],
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict]:
    """Every family's columns, fill and neutral: the fixed ones as frozen, the staged ones with
    `chosen` (each staged family, and only those, on its menu; else ValueError). `overrides`
    (#1272) replaces fixed families' {"fill", "neutral"} (a fixed family only; a neutral fill
    needs a value per column; else ValueError)."""
    staged = spec["families"]
    if set(chosen) != set(staged):
        raise ValueError(f"chosen {sorted(chosen)} must name exactly the staged {sorted(staged)}")
    overrides = dict(overrides or {})
    if set(overrides) - set(spec["fixed"]):
        raise ValueError(f"overrides {sorted(overrides)} must name fixed families only")
    policy = {}
    for family, p in spec["fixed"].items():
        fill, neutral = p["fill"], p.get("neutral")
        if family in overrides:
            fill = ms._fill(overrides[family]["fill"]).value
            neutral = overrides[family].get("neutral")
            if fill == Fill.NEUTRAL.value and set(p["columns"]) - set(neutral or {}):
                raise ValueError(f"fixed family {family!r}: no neutral value per column")
        policy[family] = {"columns": p["columns"], "fill": fill, "neutral": neutral}
    for family, fill in chosen.items():
        value = ms._fill(fill).value
        if value not in spec["menu"][family]:
            raise ValueError(f"family {family!r}: {value!r} is not on its menu")
        neutral = spec["neutral"].get(family)
        policy[family] = {"columns": staged[family], "fill": value, "neutral": neutral}
    return policy


def _joint_design(policy: Mapping[str, Mapping[str, Any]]) -> ms.Design:
    def design(train: pd.DataFrame, other: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        blocks = [
            ms._design(p["fill"], train, other, p["columns"], p["neutral"]) for p in policy.values()
        ]
        return np.hstack([a for a, _ in blocks]), np.hstack([b for _, b in blocks])

    return design


def _joint_record(spec: dict, quarter: str, policy: dict, keep: dict, **fields) -> RunRecord:
    fills = {family: p["fill"] for family, p in policy.items()}
    return RunRecord(
        hypothesis_id=spec["hypothesis_id"],
        family_id=spec["family_id"],
        variant="joint",
        ticket=spec["ticket"],
        git_sha=keep["git_sha"],
        data_builds=dict(keep["data_builds"] or {}),
        sources=tuple(keep["sources"]),
        fold_scheme=ms.fold_scheme(spec),
        components={"model": "condlogit", "fill": json.dumps(fills, sort_keys=True)},
        params={"stage": "joint", "quarter": quarter},
        **fields,
    )


def score_joint(
    frame: pd.DataFrame,
    *,
    spec: dict,
    chosen: Mapping[str, str],
    registry: Registry,
    git_sha: str,
    sources: tuple[str, ...] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> JointResult:
    """Stage 2: the assembled policy in one model per quarter (module docstring). Refused before
    any record unless `spec` is frozen and `chosen` is a staged fill per staged family;
    `overrides` as `joint_policy`'s."""
    ms.require_frozen(registry, spec)
    policy = joint_policy(spec, chosen, overrides)
    boot = ms._boot(spec)
    keep = {"git_sha": git_sha, "sources": sources, "data_builds": data_builds}
    columns = [c for p in policy.values() for c in p["columns"]]
    design = _joint_design(policy)
    folds = ms.outer_folds(
        frame["race_date"], quarters=spec["quarters"], embargo_days=spec["embargo_days"]
    )
    parts, fits, failures = [], [], {}
    for fold in folds:
        train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]
        error = None
        if not len(test) or not len(train):
            error = "no test or no training row"
        else:
            try:
                fit = ms.fit_design(
                    design,
                    train,
                    test,
                    penalty_grid=spec["penalty_grid"],
                    inner_splits=spec["inner_splits"],
                    embargo_days=spec["embargo_days"],
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        if error is not None:
            failures[fold.quarter] = error
            record = _joint_record(
                spec,
                fold.quarter,
                policy,
                keep,
                metrics=(),
                status="failed",
                notes={"error": error},
            )
        else:
            pred = pd.DataFrame(
                {
                    "race_id": test["race_id"].to_numpy(),
                    "race_date": test["race_date"].to_numpy(),
                    "meeting_id": test["meeting_id"].to_numpy(),
                    "won": test["won"].to_numpy(dtype=bool),
                    "q": test["q"].to_numpy(dtype=float),
                    "missing": test[columns].isna().any(axis=1).to_numpy(),
                    "p_joint": fit.p,
                },
                index=test.index,
            )
            parts.append(pred)
            quarter_losses = ms.race_losses(pred, ["joint"])
            gain = quarter_losses["ll_market"] - quarter_losses["ll_joint"]
            iv = paired_bootstrap(gain, quarter_losses["meeting_id"], **boot)
            metric = FoldMetric(
                fold=fold.quarter,
                metric="gain_vs_market",
                value=float(gain.mean()),
                lo=iv.lo,
                hi=iv.hi,
                n=len(quarter_losses),
            )
            notes = {
                "train_rows": str(len(train)),
                "test_rows": str(len(test)),
                "ridge": repr(fit.ridge),
                "cv_loss": json.dumps({repr(k): x for k, x in fit.cv_loss.items()}),
                "coef": json.dumps(list(fit.coef)),
            }
            record = _joint_record(
                spec, fold.quarter, policy, keep, metrics=(metric,), status="scored", notes=notes
            )
            fits.append({"quarter": fold.quarter, **notes})
        registry.append_many([record])
        if log is not None:
            log(f"joint:{fold.quarter}: {'failed ' + error if error else 'scored'}")
    if not parts:
        raise RuntimeError(f"the joint stage scored no quarter: {failures}")
    predictions = pd.concat(parts)
    losses = ms.race_losses(predictions, ["joint"])
    return JointResult(
        losses=losses,
        table=ms.paired_table(losses, ["joint"], **boot),
        policy=policy,
        fits=fits,
        failures=failures,
        predictions=predictions,
    )


# ---------------------------------------------------------------------------------------------
# The report and the run
# ---------------------------------------------------------------------------------------------


def render_report(
    result: ms.StudyResult,
    joint: JointResult,
    panel: pd.DataFrame,
    counts: dict,
    about: dict,
    *,
    ticket: int = TICKET,
    dropped: pd.DataFrame | None = None,
) -> str:
    stage_one = run.render_report(result, panel, counts, about, ticket=ticket, dropped=dropped)
    table = joint.table
    policy = [
        {
            "family": family,
            "stage": "staged" if family in result.chosen else "fixed",
            "fill": p["fill"],
            "columns": ", ".join(p["columns"]),
        }
        for family, p in joint.policy.items()
    ]
    pred = joint.predictions
    lines = [
        "",
        "## Stage 2: the assembled policy jointly",
        "",
        markdown_table(policy),
        "",
        "### Paired gains over the market, all scored quarters",
        "",
        markdown_table(table[table["period"] == "all"]),
        "",
        "### Paired gains by quarter (all races)",
        "",
        markdown_table(table[(table["period"] != "all") & (table["subset"] == "all")]),
        "",
        "### Calibration by band (pooled out-of-sample; band of the joint model's own p)",
        "",
        markdown_table(ms.calibration_by_band(pred, ["joint"], run.Q_BANDS)),
        "",
        "### Fits (ridge picked, inner-CV loss, coefficients in policy column order)",
        "",
        markdown_table(joint.fits),
        "",
        "### Failed quarters",
        "",
        markdown_table([{"quarter": k, "error": v} for k, v in joint.failures.items()]),
    ]
    return stage_one + "\n".join(lines) + "\n"


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], pd.DataFrame] | None = None,
    log: Callable[[str], None] | None = None,
) -> run.RunOutcome:
    """Freeze, read, stage 1, stage 2, record, report (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    if spec.get("family_id") != FAMILY_ID:
        raise ValueError(f"wave 2 runs only a {FAMILY_ID} spec, got {spec.get('family_id')!r}")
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
        keep = dict(git_sha=git_sha, sources=run.SOURCES, data_builds=builds, log=log)
        result = ms.score_study(frame, spec=spec, registry=registry, **keep)
        joint = score_joint(frame, spec=spec, chosen=result.chosen, registry=registry, **keep)
        panel = run.coverage(frame, spec)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        registry.append_many(run._failed_records(error, git_sha, builds, spec))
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
        render_report(result, joint, panel, counts, about, dropped=dropped),
        sources=run.SOURCES,
    )
    return run.RunOutcome(
        spec_hash=spec_hash,
        report_path=report,
        chosen=dict(result.chosen),
        failed=len(result.failures) + len(joint.failures),
    )
