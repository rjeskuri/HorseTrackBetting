"""The first members stacked in the C4 meta-model, provisional (#812; epic #790, owner's
decisions 2 and 6): the family `japan-ensemble-c4-v1` and its member `stack_c4_v1`.

The inputs are mining-harness members (`research/mining.py`'s export, `models.stacking`'s long
format: race_id, horse_id, member, logp, p, member_fold, member_train_end), named `<stem>-t<k>`
for each stem of `EnsembleSpec.members` and checkpoint k, and the harness frame (one row per
race x horse x checkpoint: race_id, horse_id, race_date, meeting_id, checkpoint, won, ln_q_final,
ln_q_proj, win_dividend, era_pre_reform).

`stack(member_files, *, frame, spec, registry, out_dir)`, per checkpoint:

- level 2: the frame's rows at T-k joined to the members' `<stem>-t<k>` predictions
  (`stacking.join_members`), the folds the walk-forward folds of config/folds.yaml on those rows;
- refuses before any freeze, record or file: a missing column, a repeated row, a holdout day, a
  bad k grid, an `out_dir` inside the repository (`LicensedOutputInRepo`), a member prediction a
  fold uses without provenance, in-sample for its row or trained past the train_end of the fold
  scoring it (`stacking.InvalidProvenance`, from `check_level2` over every fold), and a checkpoint
  where no fold's joined training window meets D9's minimum (`stacking.IneligibleFold`). The folds
  scored are the ones that meet it, each held to `check_level2` again;
- freezes `spec.family_id` with `spec_body(spec)` (members, input groups, grid, folds, bets);
- per grid point (ridge x quadratic, each its own variant, no inner split) fits the offset C4
  meta-model (`models.meta`: u = ln q + sum alpha_k(era) m_k, the era_pre_reform interaction
  when a fold's training rows hold both eras) on each fold's training rows at ln_q_final through
  `meta.oof_predictions`, and predicts its test rows at ln_q_proj;
- writes the first grid point's out-of-fold p as the member `stack_c4_v1` (members
  `stack_c4_v1-t<k>`, `features/japan/members/stack_c4_v1-t<k>.parquet`), itself a valid member;
- records, per grid point and k, the Win rows as the harness scores a member (`mining._settle`,
  `mining._gain`) in `spec.family_id`, and D16's diagnostic, the first grid point's gain minus
  the gain of the same stack without each member, in `<family_id>-loo`; every record is licensed
  (the members are built on JRA-VAN) and the report goes through `write_report`.

`fit_live(member_files, *, frame, spec, registry)` fits the first grid point on every development
row per checkpoint (the same refusals, one fold over every row), writes
`models/japan/v0/ensemble-<id>.json` (the coefficients per checkpoint and each member's live fit,
null while a member supplies none) and sets the pointer `current.json`'s "ensemble" entry
{members, fit, provisional}, its other entries untouched; `provisional` is true while the members
cover fewer than the four input groups of epic #790. One record per checkpoint in
`<family_id>-live`.

`horsetrack japan ensemble stack|fit-live` runs both on the real frame (#811's cached mining
frame) and the member files under the data directory. Nothing here places or sizes a bet.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.models import meta, stacking
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.studies.meta import D9_MIN_SEASONS

COUNTRY = "japan"
TICKET = 812
FAMILY = "japan-ensemble-c4-v1"
STACK = "stack_c4_v1"
SOURCES = mining.SOURCES  # the members are built on JRA-VAN boards (D21)
ERA = mining.ERA
INPUT_GROUPS = ("board", "form", "jrdb", "same-day")  # epic #790's four input groups
GROUPS = (("board_flow_v1", "board"), ("form_ae_v1", "form"))
REQUIRED = mining.CONFIRM_REQUIRED
EXPORT = mining.EXPORT
FOLD = mining.WALK_FORWARD
METHOD = (
    "per checkpoint, the frame's rows at T-k joined to the members <stem>-t<k> "
    "(models.stacking.join_members); per walk_forward fold of config/folds.yaml whose joined "
    "training window meets D9, the offset C4 meta-model (models.meta, form offset, members' logp, "
    "the era_pre_reform interaction when the training rows hold both eras, ridge on the member "
    "terms) fitted at ln_q_final on the training rows and its test rows predicted at ln_q_proj"
)
FOLD_POLICY = (
    "every fold's provenance checked; the folds whose joined training window meets D9 are scored, "
    "a checkpoint with none is refused"
)
LOO = "the first grid point's log-loss gain minus that of the same stack without the member"


@dataclass(frozen=True, kw_only=True)
class EnsembleSpec:
    """The stack's pre-registered spec; the first (ridge, quadratic) point is the member."""

    family_id: str = FAMILY
    ticket: int = TICKET
    members: tuple[str, ...] = ("board_flow_v1", "form_ae_v1")
    groups: tuple[tuple[str, str], ...] = GROUPS  # member stem -> input group
    checkpoints: tuple[int, ...] = (11, 6)
    k_grid: tuple[float, ...] = (1.1, 1.25, 1.5, 2.0)
    ridge: tuple[float, ...] = (1.0, 10.0, 100.0)
    quadratic: tuple[bool, ...] = (False, True)
    seed: int = TICKET
    n_boot: int = 1000

    def __post_init__(self) -> None:
        if not self.members or len(set(self.members)) != len(self.members):
            raise ValueError(f"members must be distinct and at least one, got {self.members}")
        groups = dict(self.groups)
        unknown = [m for m in self.members if groups.get(m) not in INPUT_GROUPS]
        if unknown:
            raise ValueError(f"members {unknown} have no input group among {INPUT_GROUPS}")
        if not self.checkpoints or len(set(self.checkpoints)) != len(self.checkpoints):
            raise ValueError(f"the checkpoints are empty or repeat one: {self.checkpoints}")
        ks = [float(k) for k in self.k_grid]
        if not ks or len(set(ks)) < len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
            raise ValueError(f"the k grid must be distinct positive numbers, got {self.k_grid}")
        ridges = [float(r) for r in self.ridge]
        if not ridges or not all(math.isfinite(r) and r >= 0 for r in ridges):
            raise ValueError(f"the ridge grid must be non-negative numbers, got {self.ridge}")
        if not self.quadratic or not all(isinstance(q, bool) for q in self.quadratic):
            raise ValueError(f"the quadratic grid must be bools, got {self.quadratic}")
        if len(set(self.grid())) != len(self.grid()):
            raise ValueError("the grid repeats a (ridge, quadratic) point")
        if isinstance(self.n_boot, bool) or not isinstance(self.n_boot, int) or self.n_boot < 1:
            raise ValueError(f"n_boot must be a positive integer, got {self.n_boot!r}")

    def grid(self) -> list[tuple[float, bool]]:
        """The (ridge, quadratic) points in order; the first is the exported member."""
        return [(float(r), bool(q)) for r in self.ridge for q in self.quadratic]

    def provisional(self) -> bool:
        """Fewer than the four input groups among the members."""
        groups = dict(self.groups)
        return len({groups[m] for m in self.members}) < len(INPUT_GROUPS)


def ensemble_spec(**overrides) -> EnsembleSpec:
    """The family's default spec; `overrides` replace its fields."""
    return EnsembleSpec(**overrides)


def spec_body(spec: EnsembleSpec) -> dict:
    """The spec as frozen on `spec.family_id` (plain JSON)."""
    groups = dict(spec.groups)
    return {
        "ticket": spec.ticket,
        "stage": "stack",
        "members": list(spec.members),
        "member_names": "<stem>-t<checkpoint>",
        "input_groups": {m: groups[m] for m in spec.members},
        "groups_needed": list(INPUT_GROUPS),
        "provisional": spec.provisional(),
        "checkpoints": [int(c) for c in spec.checkpoints],
        "k_grid": [float(k) for k in spec.k_grid],
        "grid": {"ridge": [float(r) for r in spec.ridge], "quadratic": list(spec.quadratic)},
        "exported": {"member": STACK, "ridge": spec.grid()[0][0], "quadratic": spec.grid()[0][1]},
        "model": {"form": "offset", "segment_cols": [ERA], "fit_price": "ln_q_final"},
        "predict_price": "ln_q_proj",
        "method": METHOD,
        "folds": dataclasses.asdict(load_country_scheme(COUNTRY))
        | {"policy": FOLD_POLICY, "d9_min_seasons": D9_MIN_SEASONS},
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "bets": mining.BETS,
        "diagnostic": LOO,
        "comparators": {"crowd": mining.COMPARATORS["crowd"]},
    }


@dataclass(frozen=True)
class StackResult:
    """One row per (grid point, checkpoint, k): ridge, quadratic, checkpoint, k, member, n_bets,
    return_per_100, ci_lo, ci_hi, log_loss_gain, n_meetings, n_races; the LOO table (checkpoint,
    left_out, gain, gain_without, gain_delta); the exported member files and the report."""

    table: pd.DataFrame
    loo: pd.DataFrame
    members: dict[str, Path]
    report: Path


# --------------------------------------------------------------------------- inputs


def _refuse(frame: pd.DataFrame, spec: EnsembleSpec, out_dir: Path | None) -> None:
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame lacks the columns {missing}")
    for column in ("won", ERA):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; every row needs it")
    if frame.duplicated(["race_id", "horse_id", "checkpoint"]).any():
        raise ValueError("the frame repeats a (race_id, horse_id, checkpoint)")
    days = sorted({mining._as_day(v) for v in pd.unique(frame["race_date"])})
    held = [d for d in days if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")
    if out_dir is not None and is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository and built on {SOURCES}")


def read_members(member_files: Sequence[Path | str], names: Sequence[str]) -> pd.DataFrame:
    """The rows of members `names` in the files, column-scoped to the export's columns that each
    file has (a missing provenance column stays missing for `join_members` to refuse)."""
    parts = []
    for path in member_files:
        have = set(pq.read_schema(path).names)
        if "member" not in have:
            raise ValueError(f"{path} has no member column: not a member file")
        columns = [c for c in EXPORT if c in have]
        parts.append(
            pd.read_parquet(path, columns=columns, filters=[("member", "in", list(names))])
        )
    if not parts:
        return pd.DataFrame(columns=list(EXPORT))
    out = pd.concat(parts, ignore_index=True)
    return out.assign(
        race_id=out["race_id"].astype(str),
        horse_id=out["horse_id"].astype(str),
        member=out["member"].astype(str),
    )


@dataclass(frozen=True, eq=False)
class _Level:
    checkpoint: int
    level2: stacking.Level2  # its folds the scored (D9-eligible) ones
    windows: list[stacking.FoldWindow]


def _level1(frame: pd.DataFrame, checkpoint: int) -> pd.DataFrame:
    rows = frame.loc[frame["checkpoint"].to_numpy() == checkpoint, list(REQUIRED)]
    return rows.assign(
        race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str)
    ).reset_index(drop=True)


def _stems(level2: stacking.Level2, spec: EnsembleSpec, checkpoint: int) -> pd.DataFrame:
    """The level-2 frame with each member's column named by its stem."""
    return level2.frame.rename(columns={f"{m}-t{checkpoint}": m for m in spec.members})


def _levels(member_files, frame: pd.DataFrame, spec: EnsembleSpec) -> list[_Level]:
    """Per checkpoint, the joined level 2 on the D9-eligible folds, after every check."""
    names = [f"{m}-t{cp}" for cp in spec.checkpoints for m in spec.members]
    preds = read_members(member_files, names)
    scheme = load_country_scheme(COUNTRY)
    out = []
    for cp in spec.checkpoints:
        level1 = _level1(frame, cp)
        folds = walk_forward(level1["race_date"], scheme=scheme) if len(level1) else []
        level2 = stacking.join_members(
            level1, folds, preds, members=[f"{m}-t{cp}" for m in spec.members]
        )
        stacking.check_level2(level2, min_seasons=0.0)  # provenance, on every fold
        windows = stacking.fold_windows(level2)
        kept = [f for f, w in zip(level2.folds, windows, strict=True) if w.eligible]
        if not kept:
            detail = "; ".join(f"{w.test_start} trains on {w.years:.2f} seasons" for w in windows)
            raise stacking.IneligibleFold(
                f"T-{cp}: no fold's joined training window meets D9's {D9_MIN_SEASONS} seasons "
                f"({detail or 'no fold at all'})"
            )
        level2 = dataclasses.replace(level2, folds=kept)
        out.append(_Level(cp, level2, stacking.check_level2(level2)))
    return out


# --------------------------------------------------------------------------- the stack


def _complete(race: np.ndarray, ok: np.ndarray) -> np.ndarray:
    return mining._complete(pd.factorize(race)[0], ok)


def _meta_spec(train: pd.DataFrame, members: Sequence[str], ridge: float, quadratic: bool):
    era = train[ERA].to_numpy(dtype=bool)
    both = bool(era.any() and not era.all())
    return meta.MetaSpec(
        list(members),
        quadratic=quadratic,
        segment_cols=[ERA] if both else [],
        form="offset",
        ridge=ridge,
    )


def _fit(train: pd.DataFrame, members: Sequence[str], ridge: float, quadratic: bool):
    """The offset meta-model on the training races priced in full at ln_q_final; with no member,
    None (the crowd alone)."""
    if not members:
        return None
    ok = _complete(train["race_id"].to_numpy(), np.isfinite(train["ln_q_final"].to_numpy(float)))
    rows = train.loc[ok]
    return meta.fit_meta(rows, _meta_spec(rows, members, ridge, quadratic))


@dataclass(frozen=True)
class _Failed:
    """A fold whose fit failed: it predicts nothing, and the run goes on."""

    error: str


def _predict(fit, test: pd.DataFrame) -> np.ndarray:
    """p per test row at ln_q_proj; NaN on a race not projected in full or a failed fit."""
    ln_proj = test["ln_q_proj"].to_numpy(dtype=float)
    race = test["race_id"].to_numpy()
    ok = _complete(race, np.isfinite(ln_proj))
    out = np.full(len(test), np.nan)
    if not ok.any() or isinstance(fit, _Failed):
        return out
    q = np.exp(ln_proj[ok])
    if fit is None:
        codes = pd.factorize(race[ok])[0]
        out[ok] = q / np.bincount(codes, weights=q)[codes]
    else:
        out[ok] = fit.predict(test.loc[ok], q)
    return out


def _oof(
    rows: pd.DataFrame, folds: list[Fold], members, ridge: float, quadratic: bool
) -> tuple[np.ndarray, list[str]]:
    """`meta.oof_predictions` of the stack over the folds, and one note per failed fold."""
    failed: list[str] = []

    def fit(train: pd.DataFrame):
        try:
            return _fit(train, members, ridge, quadratic)
        except Exception as exc:  # a failed fold predicts nothing; the run goes on
            failed.append(f"{type(exc).__name__}: {exc}")
            return _Failed(failed[-1])

    return meta.oof_predictions(rows, folds, fit, _predict).to_numpy(), failed


def _scored_rows(rows: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    keep = np.isfinite(p)
    out = rows.loc[keep, ["race_id", "horse_id", "meeting_id", "won", "ln_q_final", "ln_q_proj"]]
    return out.assign(
        p=p[keep], win_dividend=rows.loc[keep, "win_dividend"].to_numpy(float)
    ).reset_index(drop=True)


def _export(rows: pd.DataFrame, p: np.ndarray, level: _Level) -> pd.DataFrame:
    """The out-of-fold p in the member format, member_fold and member_train_end its stack fold's."""
    fold_name = np.full(len(rows), None, dtype=object)
    train_end = np.full(len(rows), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    for fold in level.level2.folds:
        test = np.asarray(fold.test_idx, dtype=int)
        fold_name[test] = fold.test_start.isoformat()
        train_end[test] = np.datetime64(fold.train_end, "ns")
    keep = np.isfinite(p)
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].to_numpy()[keep],
            "horse_id": rows["horse_id"].to_numpy()[keep],
            "member": f"{STACK}-t{level.checkpoint}",
            "logp": np.log(p[keep]),
            "p": p[keep],
            "member_fold": fold_name[keep],
            "member_train_end": train_end[keep],
        }
    )


def _row(base: dict, rows: pd.DataFrame, k: float, spec: EnsembleSpec, gain: float) -> dict:
    out = base | {"k": float(k), "log_loss_gain": gain}
    try:
        out |= mining._settle(rows, k, n_boot=spec.n_boot, level=mining._ci_level(), seed=spec.seed)
        return out | {"status": "scored", "error": ""}
    except Exception as exc:  # a k that cannot be settled is a failed record
        return out | dict(mining._NO_BET) | {"status": "failed", "error": f"{exc}"}


def _record(
    spec, family, variant, params, metrics, status, notes, sha, *, folds="walk_forward:d9-eligible"
) -> RunRecord:
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=family,
        variant=variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds={},
        sources=SOURCES,
        fold_scheme=folds,
        components={"harness": "research/ensemble.py", "model": "models/meta.py"},
        params=params,
        metrics=tuple(metrics),
        status=status,
        notes=notes or None,
    )


def _row_records(table: pd.DataFrame, spec: EnsembleSpec, spec_hash: str, sha: str):
    level, searched = mining._ci_level(), len(spec.grid())
    for r in table.itertuples(index=False):
        cp = int(r.checkpoint)
        params = {
            "run": "real",
            "checkpoint": cp,
            "k": float(r.k),
            "member": f"{STACK}-t{cp}",
            "ridge": float(r.ridge),
            "quadratic": bool(r.quadratic),
            "exported": bool(r.exported),
            "selection": f"predicted_final@T-{cp}",
            "pool": mining.POOL,
            "stake_yen": int(mining.STAKE),
            "ci_level": level,
            "variants_searched": searched,
            "spec_hash": spec_hash,
        }
        metrics: list[FoldMetric] = []
        if r.status == "scored":
            n_bets, n_races = int(r.n_bets), int(r.n_races)
            if math.isfinite(r.log_loss_gain):
                metrics.append(
                    FoldMetric(FOLD, "log_loss_gain", float(r.log_loss_gain), None, None, n_races)
                )
            metrics.append(FoldMetric(FOLD, "n_bets", float(n_bets), None, None, n_bets))
            if n_bets > 0:
                metrics.append(
                    FoldMetric(
                        FOLD,
                        "return_per_100",
                        float(r.return_per_100),
                        float(r.ci_lo),
                        float(r.ci_hi),
                        n_bets,
                    )
                )
                metrics.append(
                    FoldMetric(FOLD, "n_meetings", float(r.n_meetings), None, None, n_bets)
                )
        notes = {"folds": str(r.folds)} | ({"error": str(r.error)} if r.status == "failed" else {})
        variant = f"{STACK}@T-{cp}|ridge{float(r.ridge)!r}|quad{int(r.quadratic)}|k{float(r.k)!r}"
        yield _record(spec, spec.family_id, variant, params, metrics, str(r.status), notes, sha)


def _loo_records(loo: pd.DataFrame, spec: EnsembleSpec, spec_hash: str, sha: str):
    ridge, quadratic = spec.grid()[0]
    for r in loo.itertuples(index=False):
        cp = int(r.checkpoint)
        params = {
            "checkpoint": cp,
            "left_out": str(r.left_out),
            "member": f"{STACK}-t{cp}",
            "ridge": ridge,
            "quadratic": quadratic,
            "spec_hash": spec_hash,
        }
        metrics = []
        if math.isfinite(r.gain_delta):
            n = int(r.n_races)
            metrics = [
                FoldMetric(FOLD, "gain_delta", float(r.gain_delta), None, None, n),
                FoldMetric(FOLD, "gain_without", float(r.gain_without), None, None, n),
            ]
        status = "scored" if metrics else "failed"
        variant = f"{STACK}@T-{cp}|without-{r.left_out}"
        yield _record(spec, f"{spec.family_id}-loo", variant, params, metrics, status, None, sha)


def _gain(rows: pd.DataFrame) -> float:
    try:
        return mining._gain(rows)
    except Exception:  # a diagnostic: NaN when the final price cannot score the races
        return math.nan


def _fmt(value) -> str:
    return mining._fmt(value)


def _report(spec, table, loo, levels, ids) -> str:
    lines = [
        f"# Ensemble stack: {spec.family_id} (#{spec.ticket})",
        "",
        f"- method: {METHOD}",
        f"- members: {', '.join(spec.members)}; provisional: {spec.provisional()}",
        f"- bets: {mining.BETS}; k grid {', '.join(f'{float(k):g}' for k in spec.k_grid)}",
        f"- grid: {spec.grid()} (the first is the exported member {STACK})",
        f"- registry runs: {len(ids)}",
    ]
    for level in levels:
        folds = ", ".join(f"{w.test_start} ({w.years:.2f} seasons)" for w in level.windows)
        lines.append(f"- T-{level.checkpoint} scored folds: {folds}")
    lines += [
        "",
        "| ridge | quad | T-k | k | status | bets | return per ¥100 | lo | hi | LL gain |",
        "|" + "---|" * 10,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.ridge:g} | {r.quadratic} | {int(r.checkpoint)} | {float(r.k):g} | {r.status} | "
            f"{int(r.n_bets)} | {_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} | {_fmt(r.ci_hi)} | "
            f"{_fmt(r.log_loss_gain)} |"
        )
    lines += [
        "",
        "## Leave one member out (D16)",
        "",
        "| T-k | left out | gain | without | delta |",
    ]
    lines.append("|---|---|---|---|---|")
    for r in loo.itertuples(index=False):
        lines.append(
            f"| {int(r.checkpoint)} | {r.left_out} | {_fmt(r.gain)} | {_fmt(r.gain_without)} | "
            f"{_fmt(r.gain_delta)} |"
        )
    return "\n".join(lines) + "\n"


def _members_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "members"


def stack(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: EnsembleSpec,
    registry: Registry,
    out_dir: Path | str,
) -> StackResult:
    """The out-of-fold stack of `spec.members` (see the module docstring)."""
    out_dir = Path(out_dir)
    _refuse(frame, spec, out_dir)
    levels = _levels(member_files, frame, spec)
    body = spec_body(spec)
    spec_hash = registry.freeze_family(spec.family_id, body)

    rows_out: list[dict] = []
    loo_out: list[dict] = []
    written: dict[str, Path] = {}
    grid = spec.grid()
    for level in levels:
        cp = level.checkpoint
        data = _stems(level.level2, spec, cp)
        folds = level.level2.folds
        notes = "; ".join(f"{w.test_start} trained to {w.train_end}" for w in level.windows)
        full_gain = math.nan
        for i, (ridge, quadratic) in enumerate(grid):
            p, failed = _oof(data, folds, spec.members, ridge, quadratic)
            scored = _scored_rows(data, p)
            gain = _gain(scored)
            if i == 0:
                full_gain = gain
                name = f"{STACK}-t{cp}"
                written[name] = mining._write_member(
                    _export(data, p, level), _members_dir() / f"{name}.parquet"
                )
            base = {
                "ridge": ridge,
                "quadratic": quadratic,
                "exported": i == 0,
                "checkpoint": cp,
                "member": f"{STACK}-t{cp}",
                "n_races": int(scored["race_id"].nunique()),
                "folds": notes + "".join(f"; failed fold: {e}" for e in failed),
            }
            rows_out += [_row(base, scored, float(k), spec, gain) for k in spec.k_grid]
        ridge, quadratic = grid[0]
        for left_out in spec.members:
            rest = [m for m in spec.members if m != left_out]
            p, _ = _oof(data, folds, rest, ridge, quadratic)
            scored = _scored_rows(data, p)
            without = _gain(scored)
            loo_out.append(
                {
                    "checkpoint": cp,
                    "left_out": left_out,
                    "gain": full_gain,
                    "gain_without": without,
                    "gain_delta": full_gain - without,
                    "n_races": int(scored["race_id"].nunique()),
                }
            )
        del data
    order = ["ridge", "quadratic", "exported", "checkpoint", "k", "member", "n_bets"]
    order += ["return_per_100", "ci_lo", "ci_hi", "log_loss_gain", "n_meetings", "n_races"]
    order += ["status", "error", "folds"]
    table = pd.DataFrame(rows_out, columns=order)
    loo = pd.DataFrame(
        loo_out, columns=["checkpoint", "left_out", "gain", "gain_without", "gain_delta", "n_races"]
    )
    sha = mining._commit()
    records = list(_row_records(table, spec, spec_hash, sha))
    ids = mining._append_all(registry, records)
    ids += mining._append_all(registry, list(_loo_records(loo, spec, spec_hash, sha)))
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, table, loo, levels, ids),
        sources=SOURCES,
    )
    return StackResult(table=table, loo=loo, members=written, report=report)


# --------------------------------------------------------------------------- the live fit


def _all_rows_fold(level2: stacking.Level2) -> stacking.Level2:
    """Level 2 with one fold: every row trains, none is tested."""
    if level2.frame.empty:
        raise stacking.IneligibleFold("no development row carries every member: nothing to fit")
    last = pd.to_datetime(level2.frame["race_date"]).max().date()
    fold = Fold(
        train_idx=np.arange(len(level2.frame)),
        test_idx=np.array([], dtype=int),
        train_end=last,
        test_start=last + timedelta(days=1),
        test_end=last + timedelta(days=1),
    )
    return dataclasses.replace(level2, folds=[fold])


def _fit_dict(fit: meta.MetaFit, window: stacking.FoldWindow) -> dict:
    return {
        "spec": dataclasses.asdict(fit.spec),
        "coef": {k: float(v) for k, v in fit.coef.items()},
        "se": {k: float(v) for k, v in fit.se.items()},
        "loglik": float(fit.loglik),
        "n_races": int(fit.n_races),
        "train_from": None if window.train_from is None else window.train_from.isoformat(),
        "train_to": None if window.train_to is None else window.train_to.isoformat(),
    }


def pointer_path() -> Path:
    from horsetrack.countries.japan.models.v0.loader import current_pointer

    return current_pointer()


def fit_live(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: EnsembleSpec,
    registry: Registry,
) -> Path:
    """The first grid point fitted on every development row per checkpoint, its file and the
    pointer's "ensemble" entry (see the module docstring); returns the fit file."""
    _refuse(frame, spec, None)
    names = [f"{m}-t{cp}" for cp in spec.checkpoints for m in spec.members]
    preds = read_members(member_files, names)
    joined = []
    for cp in spec.checkpoints:
        level1 = _level1(frame, cp)
        level2 = stacking.join_members(
            level1, [], preds, members=[f"{m}-t{cp}" for m in spec.members]
        )
        level2 = _all_rows_fold(level2)
        joined.append((cp, level2, stacking.check_level2(level2)[0]))
    spec_hash = registry.freeze_family(spec.family_id, spec_body(spec))

    ridge, quadratic = spec.grid()[0]
    fits = {}
    for cp, level2, window in joined:
        fit = _fit(_stems(level2, spec, cp), spec.members, ridge, quadratic)
        fits[str(cp)] = _fit_dict(fit, window)
    body = {
        "model": "ensemble_c4",
        "family_id": spec.family_id,
        "spec_hash": spec_hash,
        "member": STACK,
        "members": list(spec.members),
        "input_groups": {m: dict(spec.groups)[m] for m in spec.members},
        "provisional": spec.provisional(),
        "ridge": ridge,
        "quadratic": quadratic,
        "predict_price": "ln_q_proj",
        "checkpoints": fits,
        "member_fits": dict.fromkeys(spec.members),  # no member supplies a live fit yet
    }
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    fit_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    body["fit_id"] = fit_id
    pointer = pointer_path()
    target = write_report(
        pointer.parent / f"ensemble-{fit_id}.json",
        json.dumps(body, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )
    current = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    if not isinstance(current, dict):
        raise ValueError(f"{pointer}: expected a JSON object naming the fit files")
    current["ensemble"] = {
        "members": list(spec.members),
        "fit": target.name,
        "provisional": spec.provisional(),
    }
    write_report(pointer, json.dumps(current, indent=2) + "\n", sources=())

    sha = mining._commit()
    records = []
    for cp, fit in fits.items():
        metrics = [FoldMetric("live", "n_races", float(fit["n_races"]), None, None, fit["n_races"])]
        metrics += [
            FoldMetric("live", f"coef:{name}", value, None, None, fit["n_races"])
            for name, value in fit["coef"].items()
        ]
        params = {
            "checkpoint": int(cp),
            "member": f"{STACK}-t{cp}",
            "ridge": ridge,
            "quadratic": quadratic,
            "train_to": fit["train_to"],
            "spec_hash": spec_hash,
        }
        records.append(
            _record(
                spec,
                f"{spec.family_id}-live",
                f"{STACK}@T-{cp}|live|to-{fit['train_to']}",
                params,
                metrics,
                "scored",
                {"fit": target.name, "provisional": str(spec.provisional()).lower()},
                sha,
                folds="live:every-development-row",
            )
        )
    mining._append_all(registry, records)
    return target


# --------------------------------------------------------------------------- the command


def _real_inputs(end: date | None):
    """#811's cached mining frame (the harness columns) and the members' files under the data
    directory, `<stem>*.parquet` per member stem."""
    from horsetrack.countries.japan.research import market_form_run

    frame, _ = market_form_run.load_frame(end=end or date.today())
    frame = frame.loc[:, list(REQUIRED)]
    spec = ensemble_spec()
    files = sorted({p for m in spec.members for p in _members_dir().glob(f"{m}*.parquet")})
    return frame, files, spec


ensemble_app = typer.Typer(
    no_args_is_help=True, help="#812: the first members stacked in the C4 meta-model."
)


@ensemble_app.command("stack")
def stack_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
) -> None:
    """Freeze the family, stack the members walk-forward, export stack_c4_v1, record the rows and
    the leave-one-out diagnostic (private report)."""
    from horsetrack.core.eval.registry import default_registry

    frame, files, spec = _real_inputs(date.fromisoformat(end) if end else None)
    result = stack(
        files,
        frame=frame,
        spec=spec,
        registry=default_registry(COUNTRY),
        out_dir=paths.reports_dir() / "ensemble",
    )
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    typer.echo(f"{len(result.table)} rows; report {result.report}")


@ensemble_app.command("fit-live")
def fit_live_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
) -> None:
    """Fit the stack on every development row and point current.json's "ensemble" entry at it."""
    from horsetrack.core.eval.registry import default_registry

    frame, files, spec = _real_inputs(date.fromisoformat(end) if end else None)
    path = fit_live(files, frame=frame, spec=spec, registry=default_registry(COUNTRY))
    typer.echo(f"ensemble fit {path} (provisional: {spec.provisional()})")
