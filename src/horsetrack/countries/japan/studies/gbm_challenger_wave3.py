"""The LightGBM challenger rerun with wave 3's concepts (#1338, epic #1185).

A later frozen version (`japan-gbm-challenger-v2`) of #1306's family (`studies.gbm_challenger`,
whose machinery this module reuses and whose v1 spec stays as it is): the same members on a store
with more families, paired against #1328's anchor (`japan-win-return-v3`) and against #1306's
chosen member, per the owner's decisions of 2026-12-09 on the ticket.

- `build_spec(anchor, previous, *, added, added_fills, configs, rounds_grid, native_nan)`: the
  pre-registered spec, plain JSON: `gbm_challenger.build_spec` on the anchor, with the anchor's
  families then `added` and its fills then `added_fills[d]`, #1306's family, hash and member
  names under `previous`, and this version's rules of comparison and export.
- `previous_predictions(spec, decision)`: #1306's out-of-fold p, read only from its export of the
  one member its frozen rule chose (the spec does not name it, D21).
- `score_study(frames, spec=, registry=, git_sha=)`: refused (`SpecNotFrozen`) unless the
  registry holds `spec`, the anchor and #1306's family frozen under the spec's hashes; otherwise
  `gbm_challenger.score_study`'s protocol with the comparison against both references (column
  `reference`: ANCHOR, PREVIOUS), the selection and the money row read off the ANCHOR rows, and
  every working member's folds (model JSON and p, f, u) exported under
  `model_dir(decision)/<family>-<spec hash[:16]>/<quarter>/`.

The real run on the feature store is `studies.gbm_challenger_wave3_run`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core.eval.registry import Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.studies import gbm_challenger as gc
from horsetrack.countries.japan.studies import win_return as wr

TICKET = 1338
FAMILY_ID = "japan-gbm-challenger-v2"
HYPOTHESIS_ID = "E1338"
ANCHOR_FAMILY = wr.FAMILY_ID  # #1328's anchor, japan-win-return-v3
PREVIOUS_FAMILY = gc.FAMILY_ID  # #1306's family, japan-gbm-challenger-v1
ANCHOR = "anchor"
PREVIOUS = "previous"
ALL = gc.ALL
KEYS = gc.KEYS

COMPARISON = (
    "paired per-race winner log loss of each member, on the same kept races at each decision, "
    "against two references: ANCHOR, the anchor's out-of-fold p (#1294's export of the frozen "
    "anchor, its main model), and PREVIOUS, the out-of-fold p of the member #1306's frozen rule "
    "chose (its export, the one member there); gain = the reference's -(1/k) sum ln p over a "
    "race's k winners minus the member's (positive: the member is better), per scored quarter and "
    "overall, one-sided bounds at the bootstrap level with whole meetings resampled (D7); "
    "calibration by odds band (odds_edges) for each member and both references, reporting only"
)
SELECTION = gc.SELECTION + " (the ANCHOR rows only)"
EXPORT = (
    "every working member's fold models (one JSON per quarter: fills, booster, offset, rounds) and "
    "its out-of-fold p, f, u per decision under model_dir(decision)/<family>-<spec hash[:16]>/"
    "<quarter>/, whether or not it wins"
)


class SpecNotFrozen(gc.SpecNotFrozen):
    """The registry does not hold this spec frozen, or the anchor or #1306's family frozen under
    the spec's hashes."""


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def _check_added(
    anchor: Mapping, added: Mapping[str, Sequence[str]], added_fills: Mapping[str, Mapping]
) -> tuple[dict, dict]:
    added = {str(k): [str(c) for c in v] for k, v in added.items()}
    taken = {c for columns in anchor["families"].values() for c in columns} | set(anchor["late"])
    seen: set[str] = set()
    for family, columns in added.items():
        if family in anchor["families"]:
            raise ValueError(f"the added family {family!r} is an anchor family")
        if not columns or len(set(columns)) != len(columns):
            raise ValueError(f"the added family {family!r} needs distinct columns: {columns}")
        clash = (set(columns) & taken) | (set(columns) & seen)
        if clash:
            raise ValueError(f"the added family {family!r} repeats columns {sorted(clash)}")
        seen |= set(columns)
    decisions = list(anchor["decisions"])
    if set(added_fills) != set(decisions):
        raise ValueError(f"added_fills must name each decision {decisions}: {sorted(added_fills)}")
    fills = {}
    for decision in decisions:
        given = {str(k): str(v) for k, v in added_fills[decision].items()}
        if set(given) != set(added):
            raise ValueError(
                f"added_fills[{decision!r}] must fill exactly {sorted(added)}: {sorted(given)}"
            )
        fills[decision] = {family: Fill(given[family]).value for family in added}
    return added, fills


def build_spec(
    anchor: Mapping[str, Any],
    previous: Mapping[str, Any],
    *,
    added: Mapping[str, Sequence[str]],
    added_fills: Mapping[str, Mapping[str, str]],
    configs: Mapping[str, Mapping[str, Any]],
    rounds_grid: Sequence[int],
    native_nan: str,
) -> dict:
    """The pre-registered spec, plain JSON (module docstring). An anchor not of
    `japan-win-return-v3`, a previous spec not of `japan-gbm-challenger-v1` or frozen against
    another anchor, an added family or column the anchor has, or an added fill missing at a
    decision is a ValueError, as are `gbm_challenger.build_spec`'s refusals."""
    if anchor.get("family_id") != ANCHOR_FAMILY:
        raise ValueError(f"the anchor must be {ANCHOR_FAMILY}, got {anchor.get('family_id')!r}")
    if previous.get("family_id") != PREVIOUS_FAMILY:
        raise ValueError(
            f"the previous family must be {PREVIOUS_FAMILY}, got {previous.get('family_id')!r}"
        )
    anchor_hash = _spec_hash(dict(anchor))
    if previous["anchor"]["spec_hash"] != anchor_hash:
        raise ValueError("the previous family was frozen against another anchor spec")
    added, fills = _check_added(anchor, added, added_fills)
    spec = gc.build_spec(anchor, configs=configs, rounds_grid=rounds_grid, native_nan=native_nan)
    spec |= {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "previous": {
            "family_id": previous["family_id"],
            "spec_hash": _spec_hash(dict(previous)),
            "members": gc.member_names(previous),
        },
        "comparison": COMPARISON,
        "selection": SELECTION,
        "export": EXPORT,
        "families": {**spec["families"], **added},
        "fills": {d: {**spec["fills"][d], **fills[d]} for d in anchor["decisions"]},
    }
    return json.loads(json.dumps(spec))


def require_frozen(registry: Registry, spec: Mapping) -> None:
    if spec.get("family_id") != FAMILY_ID or registry.frozen_spec(FAMILY_ID) != spec:
        raise SpecNotFrozen(f"freeze {FAMILY_ID} with this spec before scoring")
    for key, family in (("anchor", ANCHOR_FAMILY), ("previous", PREVIOUS_FAMILY)):
        named = spec[key]
        if named["family_id"] != family:
            raise SpecNotFrozen(f"the {key} must be {family}, the spec names {named['family_id']}")
        if registry.frozen_spec_hash(family) != named["spec_hash"]:
            raise SpecNotFrozen(f"{family} is not frozen with {named['spec_hash'][:16]}")


# ---------------------------------------------------------------------------------------------
# #1306's export
# ---------------------------------------------------------------------------------------------


def previous_root(spec: Mapping, decision: str) -> Path:
    previous = spec["previous"]
    return gc.model_dir(decision) / f"{previous['family_id']}-{previous['spec_hash'][:16]}"


def previous_predictions(spec: Mapping, decision: str) -> pd.DataFrame:
    """#1306's out-of-fold quarter, race_id, horse_id, p at `decision`, from the one member
    exported in each frozen quarter of its export (module docstring)."""
    root = previous_root(spec, decision)
    chosen = None
    parts = []
    for quarter in spec["quarters"]:
        folder = root / quarter
        found = [
            m
            for m in spec["previous"]["members"]
            if (folder / f"{m}-predictions.parquet").is_file()
        ]
        if not found:
            raise FileNotFoundError(f"#1306's {decision} export for {quarter} is missing: {folder}")
        if len(found) > 1 or (chosen is not None and found[0] != chosen):
            raise ValueError(
                f"#1306's {decision} export for {quarter} does not hold one chosen member: {found}"
            )
        chosen = found[0]
        path = folder / f"{chosen}-predictions.parquet"
        parts.append(
            pd.read_parquet(path, columns=["race_id", "horse_id", "p"]).assign(quarter=quarter)
        )
    out = pd.concat(parts, ignore_index=True)[["quarter", *KEYS, "p"]]
    if out.duplicated(KEYS).any():
        raise ValueError(f"#1306's {decision} export holds a runner twice")
    return out


# ---------------------------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------------------------


def _export(
    model: gc.ChallengerModel, rows: pd.DataFrame, pred: Mapping[str, np.ndarray], folder: Path
) -> tuple[Path, Path]:
    """`gbm_challenger._export` with the model stamped with this family."""
    state = model.state() | {"family_id": FAMILY_ID}
    text = json.dumps(state, indent=1, sort_keys=True, allow_nan=False)
    path = write_report(folder / f"{model.member}.json", text + "\n", sources=model.licensed)
    table = pd.DataFrame(
        {
            "race_id": rows["race_id"].to_numpy(),
            "horse_id": rows["horse_id"].to_numpy(),
            **{k: np.asarray(pred[k], dtype=float) for k in ("p", "f", "u")},
        }
    )
    out = folder / f"{model.member}-predictions.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return path, out


def _member_records(
    spec: Mapping, comparison: pd.DataFrame, scored: Mapping, keep: dict
) -> list[RunRecord]:
    """`gbm_challenger._member_records` on the ANCHOR rows, plus the PREVIOUS rows' gains."""
    anchor = comparison[comparison["reference"] == ANCHOR].drop(columns="reference")
    records = gc._member_records(spec, anchor, scored, keep)
    previous = comparison[comparison["reference"] == PREVIOUS]
    out = []
    for record in records:
        if record.status != "scored":
            out.append(record)
            continue
        mine = previous[
            (previous["member"] == record.params["member"])
            & (previous["decision"] == record.params["decision"])
        ]
        extra = [
            gc._metric(
                "development" if row.period == ALL else str(row.period),
                "ll_gain_vs_previous",
                row.gain,
                row.lo,
                row.hi,
                row.races,
            )
            for row in mine.itertuples()
        ]
        metrics = (*record.metrics, *(m for m in extra if m is not None))
        out.append(dataclasses.replace(record, metrics=metrics))
    return out


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> gc.ChallengerResult:
    """Score every member of the frozen `spec` against the anchor and #1306's chosen member on
    `frames` (one study frame per decision), export every working member's folds and record each
    member x decision, plus the money row when the chosen member wins (module docstring)."""
    require_frozen(registry, spec)
    absent = [d for d in spec["decisions"] if d not in frames]
    if absent:
        raise ValueError(f"no study frame for the decisions {absent}")
    say = log or (lambda message: None)
    builds = dict(data_builds or {})
    sources = tuple(sources)
    spec_hash = registry.frozen_spec_hash(FAMILY_ID) or ""
    edges = spec["odds_edges"]
    references = {
        d: {ANCHOR: gc.anchor_predictions(spec, d), PREVIOUS: previous_predictions(spec, d)}
        for d in spec["decisions"]
    }
    failures: dict[str, str] = {}
    fits: list[dict] = []
    scored: dict[str, gc._Scored] = {}
    pred_parts, comparison, calibration, artifacts = [], [], [], []
    for decision in spec["decisions"]:
        kept = gc._kept(frames[decision], spec, decision)
        scored[decision] = got = gc._score_decision(
            kept,
            decision,
            spec=spec,
            builds=builds,
            sources=sources,
            failures=failures,
            fits=fits,
            say=say,
            workers=workers,
        )
        del kept
        rows = got.rows
        for reference, table in references[decision].items():
            ref_p = gc._anchor_p(rows, table)
            base = {"member": reference, "decision": decision}
            calibration.append(gc.calibration_by_band(rows, ref_p, edges=edges).assign(**base))
        root = gc.model_dir(decision) / f"{FAMILY_ID}-{spec_hash[:16]}"
        label = rows["quarter"].to_numpy()
        for member, pred in got.pred.items():
            base = {"member": member, "decision": decision}
            pred_parts.append(
                pd.DataFrame(
                    {
                        **base,
                        "quarter": label,
                        "race_id": rows["race_id"].to_numpy(),
                        "horse_id": rows["horse_id"].to_numpy(),
                        **{k: pred[k] for k in ("p", "f", "u")},
                    }
                )
            )
            for reference, table in references[decision].items():
                paired = gc.paired_log_loss(rows, pred["p"], table, spec=spec)
                comparison.append(paired.assign(**base, reference=reference))
            calibration.append(gc.calibration_by_band(rows, pred["p"], edges=edges).assign(**base))
            for quarter, model in got.models[member].items():
                mask = label == quarter
                path, exported = _export(
                    model, rows[mask], {k: v[mask] for k, v in pred.items()}, root / quarter
                )
                artifacts.append(
                    {
                        "member": member,
                        "decision": decision,
                        "quarter": quarter,
                        "path": str(path),
                        "predictions_path": str(exported),
                        "train_end": model.train_end.isoformat(),
                    }
                )
        say(f"{decision}: {len(rows)} scored rows, {len(got.pred)} members scored and exported")
    head = ["member", "decision"]
    comparison_table = pd.DataFrame(
        columns=[*head, "reference", "period", "races", "meetings", "gain", "lo", "hi"]
    )
    if comparison:
        comparison_table = pd.concat(comparison, ignore_index=True)[comparison_table.columns]
    calibration_table = pd.concat(calibration, ignore_index=True)
    calibration_table = calibration_table[[*head, "band", "runners", "expected", "observed"]]
    selection = gc.select(comparison_table[comparison_table["reference"] == ANCHOR], spec)
    say(f"chosen: {selection.member}")

    keep = {"git_sha": git_sha, "sources": sources, "data_builds": builds}
    records = _member_records(spec, comparison_table, scored, keep)
    money = None
    if selection.wins:
        primary = scored[spec["primary_decision"]]
        money = gc.money_row(primary.rows, primary.pred[selection.member]["p"], spec=spec)
        records.append(gc.money_record(spec, selection.member, money, **keep))
    registry.append_many(records)
    predictions = (
        pd.concat(pred_parts, ignore_index=True)
        if pred_parts
        else pd.DataFrame(columns=[*head, "quarter", *KEYS, "p", "f", "u"])
    )
    return gc.ChallengerResult(
        predictions=predictions,
        comparison=comparison_table,
        calibration=calibration_table,
        fits=pd.DataFrame(fits),
        artifacts=pd.DataFrame(
            artifacts,
            columns=["member", "decision", "quarter", "path", "predictions_path", "train_end"],
        ),
        selection=selection,
        money=money,
        variant_count=registry.family_size(FAMILY_ID),
        failures=failures,
    )
