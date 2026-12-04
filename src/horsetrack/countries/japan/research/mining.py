"""The mining harness's discovery stage on the early years (#807; epic #790, owner's decision 4).

Discover on the early years, confirm walk-forward on the later ones; this module is the discovery
half. The input frame holds one row per race x horse x checkpoint: race_id, horse_id, race_date
(the local race day), meeting_id, checkpoint, won, ln_q_final, ln_q_proj, win_dividend (per ¥100,
null when the horse lost), era_pre_reform, starter and the feature columns (float32 keeps it small).

#1067: a row at T-k is a decision row, a runner of the race's field as known at T-k (priced on the
T-k board, or a starter). `starter` (bool, never missing) is False for a runner on the T-k field
scratched after T-k: won False, ln_q_final and win_dividend null, its features and ln_q_proj as at
T-k. The fits' outcome is over the starters (won, ln_q_final on the starter rows; a race with a
late scratch stays in the fit on its starters), the predictions over every decision row, and a
bet on a late scratch is a refund (`win_bets`).

`discover(frame, spec, *, registry, out_dir)`:

- refuses (ValueError, before any fit, record or file) a frame with a row after
  `spec.discovery_end` or on a holdout day (`core.eval.holdout.is_holdout_day`), a missing
  column or a missing won, era_pre_reform or starter value, or a feature or checkpoint named
  twice; an `out_dir` inside the repository is `LicensedOutputInRepo`, also before any fit;
- freezes the spec on both families (`<family_id>-discovery`, `<family_id>-placebo-discovery`);
  a family frozen with another spec is `FamilyAlreadyFrozen`;
- per checkpoint (one at a time) and feature, fits the conditional logit (`models.condlogit`) of
  the standardised feature beside the offset ln_q_final on the starter rows (the placebo shuffles
  among them), adding era_pre_reform x ln_q_final when
  any fitted row is pre-reform (D10 as amended), and takes the two-sided p of the feature's
  coefficient from its meeting-clustered sandwich standard error. A race where any runner lacks
  the feature is left out of that fit, so every fitted race keeps its whole field; a feature that
  never varies within a fitted race (a race-level flag) is a failed fit, since the conditional
  likelihood cannot identify it (#824, #829);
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

The confirmation half (#808) confirms the survivors walk-forward on the later years.
`confirmation_spec(spec, discovery, *, n_boot)` is its pre-registered spec: the survivors with
their signs, the checkpoints, the k grid, the fold scheme of config/folds.yaml, the ridge (the
spec's `ridge`, #1042: `RIDGE` = 0, the unpenalised fit, unless a family fixes another; a
negative or non-finite ridge is refused with ValueError when the spec is built), the bootstrap
(D7's level from config/scoring.yaml, its replicates and seed) and the comparators (the crowd
alone and the placebo). The caller freezes it on `<family_id>-confirmation`. Discovery always
fits unpenalised, whatever the spec's ridge.
`confirm(frame, spec, discovery, *, registry, out_dir, n_boot)`:

- refuses, before any fit, record or file: a frame with a holdout day, a missing column (ln_q_proj,
  win_dividend, horse_id and starter included) or a missing won, era_pre_reform or starter value,
  a repeated
  (race_id, horse_id, checkpoint), no race day after `discovery_end`, or a k grid that is empty,
  repeats a k or holds one that is not positive (ValueError); an `out_dir` inside the repository
  (`LicensedOutputInRepo`); and `<family_id>-confirmation` not frozen with exactly this spec
  (`FamilyNotFrozen`; `confirm` never freezes);
- scores the `core.eval.folds.walk_forward` folds of the frame's race days whose test window starts
  after `discovery_end`. Per checkpoint (one at a time), run ("real" on the survivors' features,
  "placebo" on them shuffled within race with `spec.seed`) and fold, it fits u = ln_q_final +
  beta . x on the checkpoint's survivors (standardised on the training rows; era_pre_reform x
  ln_q_final when a fitted row is pre-reform) at the spec's ridge on the fold's training starters
  only, and predicts
  its test rows (every decision row) with ln_q_proj in place of ln_q_final, p the softmax of u
  within race. A race where a runner lacks a survivor's feature (or its price) is left out of that
  fit (a starter) or prediction (a decision row), as in discovery; a fold whose fit fails predicts
  nothing, and the run goes on;
- writes each member's out-of-fold rows to `features/japan/members/<member>.parquet` under the
  data directory, in `models.stacking.join_members`'s long format (race_id, horse_id, member,
  logp, p, member_fold, member_train_end); a member that predicts no race (no survivor at the
  checkpoint, a feature missing on every later race, every fit failed) has no file;
- per k, bets Win 100 yen on every horse with p / exp(ln_q_proj) >= k (`win_bets`), under the
  family's race-day cap (#1162: none for one frozen since, 30,000 yen for one frozen before;
  `betting.day_cap`, #1066: decided at post - checkpoint, ordered by the frame's post_utc, venue,
  race_no and horse_no when it has them; a bet on a runner scratched after the decision is placed
  then and counts against the day like any other), settled at
  win_dividend (a bet on a late scratch is a refund, its stake returned, counted in the table's
  n_refunds over the kept bets): the return per 100 yen of the kept bets with the meeting
  bootstrap of `core.eval.bootstrap` (D7), the uncapped return (a refund its stake there too),
  the days the cap bound and the bets it dropped beside it (descriptive, on the table and the
  record's params with `day_cap`), and the member's mean per-race log-loss gain over the final
  price (`core.eval.scoring.gain`, on the starters, p renormalised over them) as a diagnostic;
- appends one record per (run, checkpoint, k) to `<family_id>-confirmation` (a record with bets
  carries the metric n_refunds), a member that cannot predict being `failed` records at every k,
  and writes the private report through `write_report`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval import scoring
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.fdr import benjamini_hochberg, shuffle_within_race
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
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
from horsetrack.countries.japan.betting import day_cap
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
STARTER = "starter"  # #1067: False for a runner on the T-k field scratched after T-k
# #1067: the data build every walk-forward record on the decision rows names (a copy each time)
DECISION_ROWS_BUILD = {"decision_rows": "#1067"}
REQUIRED = ("race_id", "race_date", "meeting_id", "checkpoint", "won", "ln_q_final", STARTER)
ERA = "era_pre_reform"
_FIT_NAN = ("n_races", "n_rows", "coef", "se_cluster", "z", "p")  # NaN on a failed fit
RIDGE = 0.0  # the confirmation fit's default ridge precision: the unpenalised fit, as discovery's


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
    member: str | None = None  # the confirmation members' stem; None: `<family_id>-<run>`
    ridge: float = RIDGE  # the confirmation fit's ridge precision (#1042); discovery fits at 0

    def __post_init__(self) -> None:
        ridge = self.ridge
        if isinstance(ridge, bool) or not isinstance(ridge, (int, float)):
            raise ValueError(f"the ridge must be a number, got {ridge!r}")
        if not math.isfinite(ridge) or ridge < 0:
            raise ValueError(f"the ridge must be finite and not negative, got {ridge!r}")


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


def starters(rows: pd.DataFrame) -> np.ndarray:
    """Each row's `starter` flag as bools (#1067); every row a starter when the rows have no such
    column (a caller's own bets, #1045's)."""
    if STARTER not in rows.columns:
        return np.ones(len(rows), dtype=bool)
    return rows[STARTER].to_numpy(dtype=bool)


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
    for column in ("won", ERA, STARTER):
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
    # a feature constant within every race drops out of the conditional likelihood: no fit (#824)
    within = x - pd.Series(x).groupby(codes[keep]).transform("mean").to_numpy()
    if np.abs(within).max() <= 1e-9 * (np.abs(x).max() + 1.0):
        raise ValueError(
            f"{feature!r} is constant within every race: the conditional logit cannot identify it"
        )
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
        # the fit's outcome is over the starters (#1067): a late scratch's row leaves, its race
        # stays on its starters
        at = (frame["checkpoint"].to_numpy() == cp) & starters(frame)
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
        **({"member": spec.member} if spec.member is not None else {}),
    }


def _commit() -> str:
    try:
        return _git_sha()
    except RuntimeError:
        return "unknown"


def _records(
    table: pd.DataFrame,
    spec: MiningSpec,
    family: str,
    spec_hash: str,
    sha: str,
    sources: tuple[str, ...] = SOURCES,
):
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
            sources=sources,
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
    frame: pd.DataFrame,
    spec: MiningSpec,
    *,
    registry: Registry,
    out_dir: Path | str,
    sources: Sequence[str] = SOURCES,
) -> Discovery:
    """The discovery stage of `spec` on `frame` (see the module docstring); `sources` names the
    frame's sources on every record and the report (a family reading JRDB adds it, #823)."""
    out_dir = Path(out_dir)
    sources = tuple(sources)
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
        records = list(_records(table, spec, families[stage], hashes[stage], sha, sources))
        ids += _append_all(registry, records)

    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    path = out_dir / f"{spec.family_id}-discovery-{stamp}.md"
    write_report(path, _report(spec, real, placebo, ids), sources=sources)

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


# --------------------------------------------------------------------------- confirmation (#808)

CONFIRMATION = "confirmation"
RUNS = ("real", "placebo")
WALK_FORWARD = "walk_forward"  # the fold label of the pooled out-of-fold metrics
STAKE = 100.0  # yen on each Win bet
POOL = "WIN"
CONFIRM_REQUIRED = (
    "race_id",
    "horse_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "won",
    "ln_q_final",
    "ln_q_proj",
    "win_dividend",
    ERA,
    STARTER,
)
EXPORT = ("race_id", "horse_id", "member", "logp", "p", "member_fold", "member_train_end")
CONFIRM_METHOD = (
    "per walk_forward fold of config/folds.yaml whose test window starts after discovery_end: "
    "the conditional logit u = ln_q_final + beta . x on the checkpoint's survivors (standardised "
    "on the fold's training rows; + era_pre_reform x ln_q_final when pre-reform rows are fitted) "
    "fitted on the fold's training rows only, its test rows predicted with ln_q_proj in place of "
    "ln_q_final, p the softmax of u within race; a race lacking a survivor's feature is left out"
)
BETS = "Win 100 yen on every horse with p / exp(ln_q_proj) >= k, settled at win_dividend"
CONFIRM_PLACEBO = "the same pipeline on the survivors' features shuffled within race (seed)"
COMPARATORS = {
    "crowd": (
        "the crowd alone: the final price exp(ln_q_final) is the log-loss gain's baseline, and "
        "p = exp(ln_q_proj) bets at no k above 1"
    ),
    "placebo": CONFIRM_PLACEBO,
}


class FamilyNotFrozen(ValueError):
    """`<family_id>-confirmation` is not frozen with exactly the confirmation spec."""


@dataclass(frozen=True)
class Confirmation:
    """One row per (run, checkpoint, k): run, checkpoint, k, member, n_bets, n_refunds (#1067),
    return_per_100, ci_lo, ci_hi (NaN without a bet), log_loss_gain (NaN when the member could
    not predict), n_meetings, n_races, status, error and folds; the member files written, by
    member; the report."""

    table: pd.DataFrame
    members: dict[str, Path]
    report: Path


@dataclass(frozen=True)
class _Fold:
    """A scored walk-forward fold: its name, train_end, and its training and test race days."""

    name: str
    train_end: date
    train_days: np.ndarray
    test_days: np.ndarray


def _ci_level() -> float:
    return float(load_country_yaml(COUNTRY, "scoring")["bootstrap"]["level"])


def confirmation_spec(
    spec: MiningSpec, discovery: Discovery, *, n_boot: int = 1000, record: Mapping | None = None
) -> dict:
    """The confirmation stage's spec (plain JSON), to freeze on `<family_id>-confirmation`;
    `record` is its day-cap record (`day_cap.cap_record`), betting.yaml's research cap without."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    scheme = dataclasses.asdict(load_country_scheme(COUNTRY))
    return (
        _spec_dict(spec, CONFIRMATION)
        | {
            "method": CONFIRM_METHOD,
            "discovery_method": METHOD,
            "survivors": [
                {"feature": str(s.feature), "checkpoint": int(s.checkpoint), "sign": int(s.sign)}
                for s in discovery.survivors
            ],
            "discovery_tested": int(discovery.tested),
            "folds": scheme | {"scored": "walk_forward folds whose test window starts after it"},
            "ridge": float(spec.ridge),
            "bootstrap": {
                "unit": "meeting",
                "level": _ci_level(),
                "sided": "one-sided",
                "n_boot": n_boot,
                "seed": int(spec.seed),
            },
            "bets": BETS,
            "selection": "predicted_final@T-<checkpoint>",
            "comparators": dict(COMPARATORS),
        }
        | (day_cap.cap_record() if record is None else record)
    )


def frozen_confirmation(
    registry: Registry, spec: MiningSpec, discovery: Discovery, *, n_boot: int = 1000
) -> dict:
    """`confirmation_spec` with the cap record of the family's frozen body, so one frozen before
    #1162 is rebuilt as it was (a family not frozen: as frozen now): the frozen check's body."""
    record = day_cap.cap_record(registry.frozen_spec(f"{spec.family_id}-{CONFIRMATION}"))
    return confirmation_spec(spec, discovery, n_boot=n_boot, record=record)


def _refuse_confirmation(
    frame: pd.DataFrame, spec: MiningSpec, discovery: Discovery, out_dir: Path
) -> None:
    """`_refuse`'s checks for the confirmation stage's frame; nothing has been read or fitted."""
    features = list(dict.fromkeys(s.feature for s in discovery.survivors))
    missing = [c for c in (*CONFIRM_REQUIRED, *features) if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame lacks the columns {missing}")
    if not spec.checkpoints or len(set(spec.checkpoints)) < len(spec.checkpoints):
        raise ValueError(f"the spec's checkpoints are empty or repeat one: {spec.checkpoints}")
    ks = [float(k) for k in spec.k_grid]
    if not ks or len(set(ks)) < len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
        raise ValueError(f"the k grid must be distinct positive numbers, got {spec.k_grid}")
    for column in ("won", ERA, STARTER):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; every row needs it")
    if frame.duplicated(["race_id", "horse_id", "checkpoint"]).any():
        raise ValueError("the frame repeats a (race_id, horse_id, checkpoint)")
    days = sorted({_as_day(v) for v in pd.unique(frame["race_date"])})
    if not days or days[-1] <= spec.discovery_end:
        raise ValueError(
            f"no race day after discovery_end {spec.discovery_end}: nothing to confirm"
        )
    held = [d for d in days if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{out_dir} is inside the repository and the report is built on {SOURCES}"
        )


def _row_days(values: pd.Series) -> np.ndarray:
    """Each row's race day as datetime64[D]."""
    codes, uniques = pd.factorize(values)
    days = np.array([np.datetime64(_as_day(v), "D") for v in uniques], dtype="datetime64[D]")
    return days[codes]


def _scored_folds(days: np.ndarray, spec: MiningSpec) -> list[_Fold]:
    """The walk-forward folds (config/folds.yaml) of the race days whose test window starts after
    discovery_end, each with its training and test days."""
    unique = np.unique(days)
    folds = walk_forward(pd.Series(unique), scheme=load_country_scheme(COUNTRY))
    return [
        _Fold(f.test_start.isoformat(), f.train_end, unique[f.train_idx], unique[f.test_idx])
        for f in folds
        if f.test_start > spec.discovery_end
    ]


def _complete(codes: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Rows of the races whose every row is ok."""
    bad = np.bincount(codes, weights=~ok) > 0
    return ~bad[codes]


def _fit_rows(codes: np.ndarray, ok: np.ndarray, starter: np.ndarray) -> np.ndarray:
    """The starters of the races whose every starter is ok: a fit's rows (#1067). A runner
    scratched after T-k is no row of the fit and keeps no race out of it."""
    return starter & _complete(codes, ok | ~starter)


def _log_softmax(u: np.ndarray, race: np.ndarray) -> np.ndarray:
    codes = pd.factorize(race)[0]
    top = np.full(int(codes.max()) + 1, -np.inf)
    np.maximum.at(top, codes, u)
    shifted = u - top[codes]
    return shifted - np.log(np.bincount(codes, weights=np.exp(shifted)))[codes]


def _member_name(spec: MiningSpec, run: str, checkpoint: int) -> str:
    """`<family_id>-<run>-t<k>`; with `spec.member`, `<member>-t<k>` and `<member>-placebo-t<k>`."""
    if spec.member is None:
        return f"{spec.family_id}-{run}-t{int(checkpoint)}"
    return f"{spec.member}{'' if run == 'real' else f'-{run}'}-t{int(checkpoint)}"


def _fit_fold(
    x, race, won, ln_q, era, train, *, ridge: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The fold's fit on its training rows at the spec's ridge: the features' mean and std there,
    beta (per std) and the era term's coefficient (0 without pre-reform rows)."""
    xt = x[train]
    mean, std = xt.mean(axis=0), xt.std(axis=0)
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("a survivor's feature is constant on the fold's training rows")
    columns = [(xt - mean) / std]
    pre = era[train]
    era_term = bool(pre.any())
    if era_term:
        columns.append((pre * ln_q[train])[:, None])
    fit = fit_conditional_logit(
        np.hstack(columns), race[train], won[train], offset=ln_q[train], ridge=ridge
    )
    n = x.shape[1]
    return mean, std, fit.coef[:n], float(fit.coef[n]) if era_term else 0.0


def _member(
    sub: pd.DataFrame,
    features: list[str],
    days: np.ndarray,
    folds: list[_Fold],
    name: str,
    *,
    ridge: float,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """The member's out-of-fold rows (EXPORT), their positions in `sub` and one note per fold."""
    x = sub[features].to_numpy(dtype=float)
    race = sub["race_id"].to_numpy()
    codes = pd.factorize(race)[0]
    won = sub["won"].to_numpy(dtype=bool)
    era = sub[ERA].to_numpy(dtype=bool)
    ln_q = sub["ln_q_final"].to_numpy(dtype=float)
    ln_proj = sub["ln_q_proj"].to_numpy(dtype=float)
    has_x = np.isfinite(x).all(axis=1)
    fit_ok = _fit_rows(codes, has_x & np.isfinite(ln_q), starters(sub))
    predict_ok = _complete(codes, has_x & np.isfinite(ln_proj))  # every decision row
    parts, positions, notes = [], [], []
    for fold in folds:
        test = np.isin(days, fold.test_days) & predict_ok
        if not test.any():
            notes.append(f"{fold.name}: no race to predict")
            continue
        try:
            mean, std, beta, gamma = _fit_fold(
                x, race, won, ln_q, era, np.isin(days, fold.train_days) & fit_ok, ridge=ridge
            )
        except Exception as exc:  # a failed fit predicts nothing; the run goes on
            notes.append(f"{fold.name}: failed, {type(exc).__name__}: {exc}")
            continue
        u = ln_proj[test] * (1.0 + gamma * era[test]) + ((x[test] - mean) / std) @ beta
        logp = _log_softmax(u, race[test])
        at = np.flatnonzero(test)
        parts.append(
            pd.DataFrame(
                {
                    "race_id": race[test],
                    "horse_id": sub["horse_id"].to_numpy()[test],
                    "member": name,
                    "logp": logp,
                    "p": np.exp(logp),
                    "member_fold": fold.name,
                    "member_train_end": np.full(len(at), np.datetime64(fold.train_end, "ns")),
                }
            )
        )
        positions.append(at)
        notes.append(f"{fold.name}: {len(np.unique(codes[test]))} races")
    if not parts:
        raise ValueError(f"the member predicts no race ({'; '.join(notes) or 'no scored fold'})")
    return pd.concat(parts, ignore_index=True), np.concatenate(positions), notes


def win_payout(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(the return per 100 yen staked on each row, whether it is a refund): a runner scratched
    after the decision (`starter` False, #1067) returns the stake, 100; a winner its
    win_dividend; any other runner 0. Rows without a `starter` column are every one a starter."""
    refund = ~starters(rows)
    won = rows["won"].to_numpy(dtype=bool) & ~refund
    dividend = rows["win_dividend"].to_numpy(dtype=float)
    if (won & ~np.isfinite(dividend)).any():
        raise ValueError("a winning bet has no win_dividend")
    return np.where(refund, 100.0, np.where(won, dividend, 0.0)), refund


def win_bets(rows: pd.DataFrame, *, k: float) -> pd.DataFrame:
    """The rows with p / exp(ln_q_proj) >= k, each a Win bet of `STAKE` yen: `stake`, `payout`
    (`win_payout`'s return: the stake back on a runner scratched after the decision, its
    win_dividend per 100 yen when it won, else 0) and `refund`."""
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    bets = rows.loc[ratio >= k].reset_index(drop=True)
    paid, refund = win_payout(bets)
    return bets.assign(stake=STAKE, payout=paid * STAKE / 100.0, refund=refund)


def _gain(rows: pd.DataFrame) -> float:
    """The mean per-race log-loss gain of p over the final price, on the races priced in full.
    The outcome is over the starters (#1067): a runner scratched after the decision leaves its
    race, whose p is renormalised over the starters."""
    rows = rows.loc[starters(rows)]
    codes = pd.factorize(rows["race_id"])[0]
    rows = rows.loc[_complete(codes, np.isfinite(rows["ln_q_final"].to_numpy(dtype=float)))]
    p = rows["p"].to_numpy(dtype=float)
    race = pd.factorize(rows["race_id"])[0]
    p = pd.Series(p / np.bincount(race, weights=p)[race], index=rows.index)
    none = pd.Series(False, index=rows.index)
    final = pd.Series(np.exp(rows["ln_q_final"].to_numpy(dtype=float)), index=rows.index)
    member = scoring.per_race_log_loss(p, rows["won"], rows["race_id"], none)
    crowd = scoring.per_race_log_loss(final, rows["won"], rows["race_id"], none)
    return float(scoring.gain(member.per_race, crowd.per_race).per_race.mean())


_NO_BET = {"n_bets": 0, "n_refunds": 0, "n_meetings": 0} | dict.fromkeys(
    ("return_per_100", "ci_lo", "ci_hi"), math.nan
)
# the day cap's descriptive figures (#1066): the uncapped return, the days it bound, the drops
CAP_FIGURES = day_cap.FIGURES
NO_CAP = {"return_per_100_uncapped": math.nan, "cap_days_bound": 0, "cap_tickets_dropped": 0}
CAP_ORDER = ("race_date", *day_cap.SPINE)  # the columns the cap orders a day's bets by


def per_100(bets: pd.DataFrame) -> float:
    """100 x paid / staked over `bets` (stake, payout); NaN without a bet."""
    stake = float(bets["stake"].to_numpy(dtype=float).sum()) if len(bets) else 0.0
    return 100.0 * float(bets["payout"].to_numpy(dtype=float).sum()) / stake if stake else math.nan


def cap_figures(bets: pd.DataFrame, capped: day_cap.Capped) -> dict:
    """`CAP_FIGURES` of `bets` (uncapped) and their capped version, as plain values."""
    return {
        "return_per_100_uncapped": per_100(bets),
        "cap_days_bound": int(capped.days_bound),
        "cap_tickets_dropped": int(capped.tickets_dropped),
    }


def cap_params(row, *, cap_yen: int | None) -> dict:
    """A record's day-cap params: `day_cap`, the cap used (None without one), and `CAP_FIGURES`
    (None for a NaN)."""
    uncapped = float(row["return_per_100_uncapped"])
    return {
        "day_cap": None if cap_yen is None else int(cap_yen),
        "return_per_100_uncapped": uncapped if math.isfinite(uncapped) else None,
        "cap_days_bound": int(row["cap_days_bound"]),
        "cap_tickets_dropped": int(row["cap_tickets_dropped"]),
    }


def _settle(
    rows: pd.DataFrame,
    k: float,
    *,
    n_boot: int,
    level: float,
    seed: int,
    checkpoint: int | None = None,
    cap_yen: int | None = None,
) -> dict:
    """The bets at k: their number, refunds (#1067) and meetings, the return per 100 yen (a
    refund its stake returned) and its one-sided meeting-bootstrap bounds (D7). With
    `checkpoint`, the bets are first capped per race day at `cap_yen`, None: no cap
    (`betting.day_cap.cap_bets`, decided at post - checkpoint, the higher ratio first within a
    race; a bet on a runner scratched after the decision counts against the day like any other):
    the figures, n_refunds included, are the kept bets', beside `CAP_FIGURES`."""
    bets = win_bets(rows, k=k)
    cap = {}
    if checkpoint is not None:
        ratio = bets["p"].to_numpy(dtype=float) / np.exp(bets["ln_q_proj"].to_numpy(dtype=float))
        capped = day_cap.cap_bets(bets, checkpoint=checkpoint, ratio=ratio, cap_yen=cap_yen)
        cap = cap_figures(bets, capped)
        bets = capped.bets.reset_index(drop=True)
    if bets.empty:
        return dict(_NO_BET) | cap
    stake = bets["stake"].to_numpy(dtype=float)
    payout = bets["payout"].to_numpy(dtype=float)
    index = pd.RangeIndex(len(bets))
    interval = paired_bootstrap(
        pd.Series(100.0 * payout / stake, index=index),
        pd.Series(bets["meeting_id"].to_numpy(), index=index),
        n_boot=n_boot,
        level=level,
        seed=seed,
    )
    return {
        "n_bets": len(bets),
        "n_refunds": int(bets["refund"].sum()),
        "n_meetings": int(bets["meeting_id"].nunique()),
        "return_per_100": 100.0 * float(payout.sum()) / float(stake.sum()),
        "ci_lo": interval.lo,
        "ci_hi": interval.hi,
    } | cap


def _write_member(preds: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    preds.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def _confirm_rows(
    sub: pd.DataFrame,
    days: np.ndarray,
    features: list[str],
    folds: list[_Fold],
    spec: MiningSpec,
    run: str,
    checkpoint: int,
    *,
    members_dir: Path,
    n_boot: int,
    level: float,
    cap_yen: int | None,
) -> tuple[list[dict], Path | None]:
    """One run at one checkpoint: its table rows, one per k, and its member file (None when the
    member could not predict)."""
    name = _member_name(spec, run, checkpoint)
    base = {"run": run, "checkpoint": int(checkpoint), "member": name}
    failed = base | _NO_BET | NO_CAP | {"log_loss_gain": math.nan, "n_races": 0, "status": "failed"}
    if not features:
        reason = f"no survivors at T-{checkpoint}"
        return [failed | {"k": float(k), "error": reason, "folds": ""} for k in spec.k_grid], None
    try:
        data = shuffle_within_race(sub, features, seed=spec.seed) if run == "placebo" else sub
        preds, at, notes = _member(data, features, days, folds, name, ridge=float(spec.ridge))
        del data
    except Exception as exc:  # a member that cannot predict is failed at every k; the run goes on
        reason = f"{type(exc).__name__}: {exc}"
        return [failed | {"k": float(k), "error": reason, "folds": ""} for k in spec.k_grid], None
    path = _write_member(preds[list(EXPORT)], members_dir / f"{name}.parquet")
    picked = sub.iloc[at]
    rows = pd.DataFrame(
        {
            "race_id": preds["race_id"].to_numpy(),
            "horse_id": preds["horse_id"].to_numpy(),
            "meeting_id": picked["meeting_id"].to_numpy(),
            "p": preds["p"].to_numpy(dtype=float),
            "won": picked["won"].to_numpy(dtype=bool),
            "ln_q_final": picked["ln_q_final"].to_numpy(dtype=float),
            "ln_q_proj": picked["ln_q_proj"].to_numpy(dtype=float),
            "win_dividend": picked["win_dividend"].to_numpy(dtype=float),
            STARTER: starters(picked),
            **{c: picked[c].array for c in CAP_ORDER if c in picked.columns},
        }
    )
    scored = base | {"n_races": int(rows["race_id"].nunique()), "folds": "; ".join(notes)}
    try:
        gain = _gain(rows)
    except Exception:  # a diagnostic: NaN when the final price cannot score the races
        gain = math.nan
    out = []
    for k in spec.k_grid:
        row = scored | {"k": float(k), "log_loss_gain": gain}
        try:
            row |= _settle(
                rows,
                float(k),
                n_boot=n_boot,
                level=level,
                seed=spec.seed,
                checkpoint=checkpoint,
                cap_yen=cap_yen,
            )
            row |= {"status": "scored", "error": ""}
        except Exception as exc:  # a k that cannot be settled is a failed record
            error = f"{type(exc).__name__}: {exc}"
            row |= dict(_NO_BET) | NO_CAP | {"status": "failed", "error": error}
        out.append(row)
    return out, path


def _variant(row) -> str:
    return f"{row.run}@T-{int(row.checkpoint)}|k{float(row.k)!r}"


def refund_metric(fold: str, row) -> FoldMetric:
    """The metric n_refunds of a table row with bets (#1067): its bets on a runner scratched
    after the decision, each settled as its stake returned."""
    return FoldMetric(fold, "n_refunds", float(row.n_refunds), None, None, int(row.n_bets))


def _confirmation_records(
    table: pd.DataFrame,
    spec: MiningSpec,
    discovery: Discovery,
    *,
    family: str,
    spec_hash: str,
    sha: str,
    level: float,
    cap_yen: int | None,
    sources: tuple[str, ...] = SOURCES,
):
    for row in table.itertuples(index=False):
        cp = int(row.checkpoint)
        params = {
            "run": str(row.run),
            "checkpoint": cp,
            "k": float(row.k),
            "member": str(row.member),
            "selection": f"predicted_final@T-{cp}",
            "pool": POOL,
            "stake_yen": int(STAKE),
            "ci_level": level,
            "variants_searched": int(discovery.tested),
            "spec_hash": spec_hash,
        } | cap_params(row._asdict(), cap_yen=cap_yen)
        if row.run == "placebo":
            params["shuffle_seed"] = int(spec.seed)
        metrics: list[FoldMetric] = []
        notes = {"folds": str(row.folds)} if row.folds else {}
        if row.status == "failed":
            notes["error"] = str(row.error)
        if row.status == "scored":
            n_bets, n_races = int(row.n_bets), int(row.n_races)
            if math.isfinite(row.log_loss_gain):
                metrics.append(
                    FoldMetric(
                        WALK_FORWARD, "log_loss_gain", float(row.log_loss_gain), None, None, n_races
                    )
                )
            metrics.append(FoldMetric(WALK_FORWARD, "n_bets", float(n_bets), None, None, n_bets))
            if n_bets > 0:
                metrics += [
                    FoldMetric(
                        WALK_FORWARD,
                        "return_per_100",
                        float(row.return_per_100),
                        float(row.ci_lo),
                        float(row.ci_hi),
                        n_bets,
                    ),
                    FoldMetric(
                        WALK_FORWARD, "n_meetings", float(row.n_meetings), None, None, n_bets
                    ),
                    refund_metric(WALK_FORWARD, row),
                ]
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=family,
            variant=_variant(row),
            ticket=spec.ticket,
            git_sha=sha,
            data_builds=dict(DECISION_ROWS_BUILD),
            sources=sources,
            fold_scheme=f"walk_forward:after-{spec.discovery_end.isoformat()}",
            components={"harness": "research/mining.py", "stage": CONFIRMATION},
            params=params,
            metrics=tuple(metrics),
            status=str(row.status),
            notes=notes or None,
        )


def _confirmation_report(
    spec: MiningSpec,
    discovery: Discovery,
    table: pd.DataFrame,
    folds: list[_Fold],
    ids,
    cap_yen: int | None,
) -> str:
    survivors = ", ".join(
        f"{s.feature} at T-{s.checkpoint} ({'+' if s.sign > 0 else '-'})"
        for s in discovery.survivors
    )
    lines = [
        f"# Mining confirmation: {spec.family_id} (#{spec.ticket})",
        "",
        f"- method: {CONFIRM_METHOD}",
        f"- placebo: {CONFIRM_PLACEBO}, seed {spec.seed}",
        f"- bets: {BETS}; k grid {', '.join(f'{float(k):g}' for k in spec.k_grid)}",
        f"- survivors: {survivors or 'none'} (of {discovery.tested} tested in discovery)",
        f"- scored folds: {', '.join(f'{f.name} (trained to {f.train_end})' for f in folds)}",
        f"- registry runs: {len(ids)}, failed {int((table['status'] == 'failed').sum())}",
        f"- day cap: {day_cap.cap_text(cap_yen)}, as the family is frozen (D19); the bets and "
        "returns are the kept ones, the uncapped return descriptive",
        "",
        "| run | T-k | k | member | status | bets | refunds | return per ¥100 | lo | hi | "
        "LL gain | uncapped | days capped | dropped |",
        "|" + "---|" * 14,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.run} | {int(r.checkpoint)} | {float(r.k):g} | {r.member} | {r.status} | "
            f"{int(r.n_bets)} | {int(r.n_refunds)} | {_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} "
            f"| {_fmt(r.ci_hi)} | {_fmt(r.log_loss_gain)} | {_fmt(r.return_per_100_uncapped)} | "
            f"{int(r.cap_days_bound)} | {int(r.cap_tickets_dropped)} |"
        )
    members = table.drop_duplicates(["run", "checkpoint"])
    lines += ["", "## Members", ""]
    lines += [
        f"- {r.member}: {r.folds or '-'}" + (f"; {r.error}" if r.status == "failed" else "")
        for r in members.itertuples(index=False)
    ]
    return "\n".join(lines) + "\n"


def confirm(
    frame: pd.DataFrame,
    spec: MiningSpec,
    discovery: Discovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
    sources: Sequence[str] = SOURCES,
) -> Confirmation:
    """The confirmation stage of `spec` and `discovery` on `frame` (see the module docstring);
    `sources` as `discover`'s."""
    out_dir = Path(out_dir)
    sources = tuple(sources)
    _refuse_confirmation(frame, spec, discovery, out_dir)
    family = f"{spec.family_id}-{CONFIRMATION}"
    body = frozen_confirmation(registry, spec, discovery, n_boot=n_boot)
    spec_hash, cap_yen = _spec_hash(body), day_cap.frozen_cap(body)
    frozen = registry.frozen_spec_hash(family)
    if frozen != spec_hash:
        state = "not frozen" if frozen is None else f"frozen with another spec ({frozen})"
        raise FamilyNotFrozen(
            f"family {family!r} is {state}: freeze confirmation_spec(spec, discovery) on it first"
        )
    members_dir = paths.data_dir() / "features" / COUNTRY / "members"
    level = _ci_level()

    days = _row_days(frame["race_date"])
    folds = _scored_folds(days, spec)
    columns = list(dict.fromkeys((*CONFIRM_REQUIRED, *(s.feature for s in discovery.survivors))))
    columns += [c for c in day_cap.SPINE if c in frame.columns and c not in columns]
    rows: list[dict] = []
    members: dict[str, Path] = {}
    for cp in spec.checkpoints:
        features = list(dict.fromkeys(s.feature for s in discovery.survivors if s.checkpoint == cp))
        at = frame["checkpoint"].to_numpy() == cp
        sub = frame.loc[at, columns].reset_index(drop=True)
        for run in RUNS:
            made, path = _confirm_rows(
                sub,
                days[at],
                features,
                folds,
                spec,
                run,
                cp,
                members_dir=members_dir,
                n_boot=n_boot,
                level=level,
                cap_yen=cap_yen,
            )
            rows += made
            if path is not None:
                members[_member_name(spec, run, cp)] = path
        del sub
    order = ["run", "checkpoint", "k", "member", "n_bets", "n_refunds", "return_per_100", "ci_lo"]
    order += ["ci_hi", "log_loss_gain", "n_meetings", "n_races", "status", "error", "folds"]
    order += list(CAP_FIGURES)
    table = pd.DataFrame(rows, columns=order)

    records = list(
        _confirmation_records(
            table,
            spec,
            discovery,
            family=family,
            spec_hash=spec_hash,
            sha=_commit(),
            level=level,
            cap_yen=cap_yen,
            sources=sources,
        )
    )
    ids = _append_all(registry, records)
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{CONFIRMATION}-{stamp}.md",
        _confirmation_report(spec, discovery, table, folds, ids, cap_yen),
        sources=sources,
    )
    return Confirmation(table=table, members=members, report=report)
