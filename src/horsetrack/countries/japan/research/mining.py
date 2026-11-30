"""The mining harness's discovery stage on the early years (#807; epic #790, owner's decision 4).

Discover on the early years, confirm walk-forward on the later ones; this module is the discovery
half. The input frame holds one row per race x horse x checkpoint: race_id, horse_id, race_date
(the local race day), meeting_id, checkpoint, won, ln_q_final, ln_q_proj, win_dividend (per ¥100,
null when the horse lost), era_pre_reform and the feature columns (float32 keeps it small).

`discover(frame, spec, *, registry, out_dir)`:

- refuses (ValueError, before any fit, record or file) a frame with a row after
  `spec.discovery_end` or on a holdout day (`core.eval.holdout.is_holdout_day`), a missing
  column or a missing won or era_pre_reform value, or a feature or checkpoint named twice; an
  `out_dir` inside the repository is `LicensedOutputInRepo`, also before any fit;
- freezes the spec on both families (`<family_id>-discovery`, `<family_id>-placebo-discovery`);
  a family frozen with another spec is `FamilyAlreadyFrozen`;
- per checkpoint (one at a time) and feature, fits the conditional logit (`models.condlogit`) of
  the standardised feature beside the offset ln_q_final, adding era_pre_reform x ln_q_final when
  any fitted row is pre-reform (D10 as amended), and takes the two-sided p of the feature's
  coefficient from its meeting-clustered sandwich standard error. A race where any runner lacks
  the feature is left out of that fit, so every fitted race keeps its whole field;
- screens every tested (feature, checkpoint) with Benjamini-Hochberg at `spec.fdr_q`
  (`core.eval.fdr`; a reported screen under D17, it adopts nothing);
- runs the same pipeline on the features shuffled within race (`shuffle_within_race`, seed
  `spec.seed`, on a copy): the placebo;
- appends one registry record per tested (feature, checkpoint) and family, a fit that fails
  being a `failed` record (the run goes on), so each family's `variant_count` is the number
  tested; and writes the private report through `write_report` (the frame is built from JRA-VAN
  boards): the table, the survivors and the best placebo statistic beside the best real one.

`MiningSpec.k_grid` belongs to the confirmation stage; discovery does not read it, nor
ln_q_proj and win_dividend.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core import env
from horsetrack.core.eval.fdr import benjamini_hochberg, shuffle_within_race
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _record_data,
    _sha256,
    _spec_hash,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit

COUNTRY = "japan"
SOURCES = ("jravan",)  # the input frame is built from JRA-VAN boards (D21)
FOLD = "discovery"
METHOD = (
    "conditional logit of the standardised feature beside the offset ln_q_final "
    "(+ era_pre_reform x ln_q_final when pre-reform rows are fitted); meeting-clustered "
    "sandwich p, two-sided; Benjamini-Hochberg over every tested (feature, checkpoint)"
)
PLACEBO = "shuffle_within_race of the features, per checkpoint"
REQUIRED = ("race_id", "race_date", "meeting_id", "checkpoint", "won", "ln_q_final")
ERA = "era_pre_reform"
_FIT_NAN = ("n_races", "n_rows", "coef", "se_cluster", "z", "p")  # NaN on a failed fit


@dataclass(frozen=True, kw_only=True)
class MiningSpec:
    """A mining family's discovery spec; `k_grid` is for the confirmation stage."""

    family_id: str
    ticket: int
    features: tuple[str, ...]
    checkpoints: tuple[int, ...] = (11, 6)
    discovery_end: date = date(2019, 12, 31)
    fdr_q: float = 0.10
    k_grid: tuple[float, ...] = (1.1, 1.25, 1.5, 2.0)
    seed: int


@dataclass(frozen=True)
class Survivor:
    """A (feature, checkpoint) the BH screen keeps; `sign` is its coefficient's, +1 or -1."""

    feature: str
    checkpoint: int
    sign: int


@dataclass(frozen=True)
class Discovery:
    """The real run's survivors, the number of (feature, checkpoint) tested, the placebo's
    survivor count and the table of every fit (real and placebo, failures included)."""

    survivors: list[Survivor]
    tested: int
    placebo_survivors: int
    table: pd.DataFrame


# --------------------------------------------------------------------------- refusals


def _as_day(value) -> date:
    if isinstance(value, datetime):  # pd.Timestamp included
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, np.datetime64) and not np.isnat(value):
        return pd.Timestamp(value).date()
    raise ValueError(f"race_date has a value that is not a race day: {value!r}")


def _refuse(frame: pd.DataFrame, spec: MiningSpec, out_dir: Path) -> None:
    """ValueError for a missing column, a row after discovery_end or a holdout day;
    LicensedOutputInRepo for an out_dir inside the repository. Nothing has been read or fitted."""
    missing = [c for c in (*REQUIRED, ERA, *spec.features) if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame lacks the columns {missing}")
    if not spec.features or not spec.checkpoints:
        raise ValueError("the spec names no feature or no checkpoint to test")
    if len(set(spec.features)) < len(spec.features):
        raise ValueError(f"the spec names a feature twice: {list(spec.features)}")
    if len(set(spec.checkpoints)) < len(spec.checkpoints):
        raise ValueError(f"the spec names a checkpoint twice: {list(spec.checkpoints)}")
    for column in ("won", ERA):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; every row needs it")
    days = sorted({_as_day(v) for v in pd.unique(frame["race_date"])})
    late = [d for d in days if d > spec.discovery_end]
    if late:
        raise ValueError(
            f"{len(late)} race days after discovery_end {spec.discovery_end} (first {late[0]}): "
            "the later years are the confirmation stage's"
        )
    held = [d for d in days if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{out_dir} is inside the repository and the report is built on {SOURCES}"
        )


# --------------------------------------------------------------------------- one fit


def _fit_one(sub: pd.DataFrame, feature: str) -> dict:
    """The fit of one feature on one checkpoint's rows; raises when no fit is possible."""
    x = sub[feature].to_numpy(dtype=float)
    race = sub["race_id"].to_numpy()
    codes = pd.factorize(race)[0]
    if len(codes) == 0:
        raise ValueError("no rows at this checkpoint")
    incomplete = np.bincount(codes, weights=~np.isfinite(x)) > 0
    keep = ~incomplete[codes]
    if not keep.any():
        raise ValueError(f"no race has {feature!r} for every runner")
    x = x[keep]
    std = x.std()
    if not (np.isfinite(std) and std > 0):
        raise ValueError(f"{feature!r} is constant on the fitted rows")
    columns = [(x - x.mean()) / std]
    ln_q = sub["ln_q_final"].to_numpy(dtype=float)[keep]
    pre = sub[ERA].to_numpy(dtype=bool)[keep]
    era_term = bool(pre.any())
    if era_term:
        columns.append(pre.astype(float) * ln_q)
    fit = fit_conditional_logit(
        np.column_stack(columns),
        race[keep],
        sub["won"].to_numpy(dtype=bool)[keep],
        offset=ln_q,
        cluster=sub["meeting_id"].to_numpy()[keep],
    )
    coef, se = float(fit.coef[0]), float(fit.se_cluster[0])
    if not (math.isfinite(se) and se > 0):
        raise ValueError(f"the clustered standard error is {se}")
    z = coef / se
    return {
        "n_races": int(fit.n_races),
        "n_rows": int(keep.sum()),
        "era_term": era_term,
        "coef": coef,
        "se_cluster": se,
        "z": z,
        "p": math.erfc(abs(z) / math.sqrt(2.0)),
    }


def _run(frame: pd.DataFrame, spec: MiningSpec, *, placebo: bool) -> pd.DataFrame:
    """One row per (feature, checkpoint), a failed fit included with its error, BH applied."""
    rows = []
    features = list(spec.features)
    for cp in spec.checkpoints:
        at = frame["checkpoint"].to_numpy() == cp
        sub = frame.loc[at, [*REQUIRED, ERA, *features]]
        if placebo:
            sub = shuffle_within_race(sub, features, seed=spec.seed)
        for feature in features:
            row = {"run": "placebo" if placebo else "real", "feature": feature, "checkpoint": cp}
            row |= dict.fromkeys(_FIT_NAN, math.nan) | {"era_term": False}
            try:
                row |= _fit_one(sub, feature) | {"status": "scored", "error": ""}
            except Exception as exc:  # any failed fit is a failed record; the run goes on
                row |= {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
        del sub
    table = pd.DataFrame(rows)
    table["bh_survivor"] = benjamini_hochberg(table["p"].to_numpy(dtype=float), spec.fdr_q)
    return table


# --------------------------------------------------------------------------- records, report


def _spec_dict(spec: MiningSpec, stage: str) -> dict:
    return {
        "ticket": spec.ticket,
        "stage": stage,
        "features": list(spec.features),
        "checkpoints": [int(c) for c in spec.checkpoints],
        "discovery_end": spec.discovery_end.isoformat(),
        "fdr_q": float(spec.fdr_q),
        "k_grid": [float(k) for k in spec.k_grid],
        "seed": int(spec.seed),
        "method": METHOD,
        **({"placebo": PLACEBO} if stage == "placebo-discovery" else {}),
    }


def _commit() -> str:
    try:
        return _git_sha()
    except RuntimeError:
        return "unknown"


def _records(table: pd.DataFrame, spec: MiningSpec, family: str, spec_hash: str, sha: str):
    placebo = family.endswith("-placebo-discovery")
    for row in table.itertuples(index=False):
        params = {
            "feature": str(row.feature),
            "checkpoint": int(row.checkpoint),
            "spec_hash": spec_hash,
        }
        if placebo:
            params["shuffle_seed"] = int(spec.seed)
        metrics: tuple[FoldMetric, ...] = ()
        notes = {"error": str(row.error)} if row.status == "failed" else None
        if row.status == "scored":
            n, coef = int(row.n_races), float(row.coef)
            half = 1.959963984540054 * float(row.se_cluster)
            metrics = (
                FoldMetric(FOLD, "coef_std", coef, coef - half, coef + half, n),
                FoldMetric(FOLD, "z_cluster", float(row.z), None, None, n),
                FoldMetric(FOLD, "p_cluster", float(row.p), None, None, n),
                FoldMetric(FOLD, "bh_survivor", float(bool(row.bh_survivor)), None, None, n),
            )
            notes = {"era_term": "yes" if row.era_term else "no"}
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=family,
            variant=f"{row.feature}@T-{int(row.checkpoint)}",
            ticket=spec.ticket,
            git_sha=sha,
            data_builds={},
            sources=SOURCES,
            fold_scheme=f"discovery:to-{spec.discovery_end.isoformat()}",
            components={"harness": "research/mining.py"},
            params=params,
            metrics=metrics,
            status=row.status,
            notes=notes,
        )


def _append_all(registry: Registry, records: Sequence[RunRecord]) -> list[str]:
    """Each record's id; a run the registry already holds unchanged is not appended again."""
    family = records[0].family_id if records else None
    held = registry.records(family) if family else []
    ids = []
    for record in records:
        ids.append(_run_key(record) if record in held else registry.append(record))
    return ids


def _run_key(record: RunRecord) -> str:
    """The id the registry gives the record (the sha256 of its canonical line)."""
    return _sha256(_canonical(_record_data(record)))


def _fmt(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _markdown(table: pd.DataFrame) -> list[str]:
    head = "| feature | T-k | status | races | era term | coef (std) | se (cluster) | z | p | BH |"
    lines = [head, "|" + "---|" * 10]
    for r in table.itertuples(index=False):
        era = ("yes" if r.era_term else "no") if r.status == "scored" else "-"
        lines.append(
            f"| {r.feature} | {int(r.checkpoint)} | {r.status} | {_fmt(r.n_races)} | {era} | "
            f"{_fmt(r.coef)} | {_fmt(r.se_cluster)} | {_fmt(r.z)} | {_fmt(r.p)} | "
            f"{'yes' if r.bh_survivor else 'no'} |"
        )
    return lines


def _best(table: pd.DataFrame) -> str:
    scored = table[table["status"] == "scored"]
    if scored.empty:
        return "none (no fit succeeded)"
    r = scored.loc[scored["p"].idxmin()]
    return f"{r['feature']} at T-{int(r['checkpoint'])}: z {_fmt(r['z'])}, p {_fmt(r['p'])}"


def _report(spec: MiningSpec, real: pd.DataFrame, placebo: pd.DataFrame, ids: list[str]) -> str:
    survivors = real[real["bh_survivor"]]
    lines = [
        f"# Mining discovery: {spec.family_id} (#{spec.ticket})",
        "",
        f"- method: {METHOD}",
        f"- placebo: {PLACEBO}, seed {spec.seed}",
        f"- discovery to {spec.discovery_end}, BH q {spec.fdr_q}, checkpoints "
        f"{', '.join(f'T-{c}' for c in spec.checkpoints)}",
        f"- tested: {len(real)} (feature, checkpoint), failed fits "
        f"{int((real['status'] == 'failed').sum())}; registry runs {len(ids)}",
        f"- survivors: {len(survivors)}; placebo survivors: {int(placebo['bh_survivor'].sum())}",
        f"- best real: {_best(real)}",
        f"- best placebo: {_best(placebo)}",
        "",
        "## Survivors",
        "",
    ]
    if survivors.empty:
        lines.append("None.")
    for r in survivors.itertuples(index=False):
        lines.append(f"- {r.feature} at T-{int(r.checkpoint)}, sign {'+' if r.coef > 0 else '-'}")
    lines += ["", "## Real", "", *_markdown(real), "", "## Placebo", "", *_markdown(placebo)]
    failed = pd.concat([real, placebo])
    failed = failed[failed["status"] == "failed"]
    if not failed.empty:
        lines += ["", "## Failed fits", ""]
        lines += [
            f"- {r.run} {r.feature} at T-{int(r.checkpoint)}: {r.error}"
            for r in failed.itertuples(index=False)
        ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the stage


def discover(
    frame: pd.DataFrame, spec: MiningSpec, *, registry: Registry, out_dir: Path | str
) -> Discovery:
    """The discovery stage of `spec` on `frame` (see the module docstring)."""
    out_dir = Path(out_dir)
    _refuse(frame, spec, out_dir)
    families = {stage: f"{spec.family_id}-{stage}" for stage in ("discovery", "placebo-discovery")}
    hashes = {}
    for stage, family in families.items():
        body = _spec_dict(spec, stage)
        registry.freeze_family(family, body)
        hashes[stage] = _spec_hash(body)

    real = _run(frame, spec, placebo=False)
    placebo = _run(frame, spec, placebo=True)

    sha = _commit()
    ids = []
    for stage, table in (("discovery", real), ("placebo-discovery", placebo)):
        records = list(_records(table, spec, families[stage], hashes[stage], sha))
        ids += _append_all(registry, records)

    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    path = out_dir / f"{spec.family_id}-discovery-{stamp}.md"
    write_report(path, _report(spec, real, placebo, ids), sources=SOURCES)

    kept = real[real["bh_survivor"]]
    survivors = [
        Survivor(str(r.feature), int(r.checkpoint), 1 if r.coef > 0 else -1)
        for r in kept.itertuples(index=False)
    ]
    table = pd.concat([real, placebo], ignore_index=True)
    return Discovery(
        survivors=survivors,
        tested=len(real),
        placebo_survivors=int(placebo["bh_survivor"].sum()),
        table=table,
    )
