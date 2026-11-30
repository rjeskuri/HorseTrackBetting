"""#474: form's band weight net of group intercepts and a group-split ln p_cal (#218 follow-up).

#218's meld (`studies.form_bands`) cannot tell a group's coefficient on form from a group-specific
reshaping of v0's favourite-longshot curve: b_g on a masked ln h also acts as a group intercept,
and every variant refits v0's market weight. This family holds both fixed. For one group set (B,
#218's five T-2 odds bands; R, its four favourite-rank groups, as `form_bands.assign_groups`
assigns them) the control and the form variants are

    control  u_i = sum_g 1[i in g] (c_g + a_g ln p_cal_i)
    F        u_i = control + sum_g 1[i in g] b_g ln h_i
    Z        u_i = control + sum_g 1[i in g] b_g (ln h_i - mean of ln h over i's race and group)

with P(i wins) = softmax of u within the race, fitted by unpenalised conditional-logit maximum
likelihood (`models.condlogit`). Every runner is in exactly one group, so only differences of the
c_g are identified: the first group's c is 0. Six variants: CB, FB, ZB and CR, FR, ZR. Each F/Z
variant's gain is measured against its own control (`CONTROL`) on their common races, beside the
gain of every variant over v0.

The data, the folds, the scoring, the meeting bootstrap and the family-test rule are #218's v3
(`form_bands.build_spec_v3`, `form_bands.read_rows`): walk-forward on #70's folds (fold k fitted
on the starters of folds < k up to folds[k].train_end), D6 winner log loss with scratched runners
removed and p_cal renormalised over the starters, D7's meeting bootstrap (one-sided 95% lower
bound, two-sided 95% interval). ln h is centred over the race's starters in the group (a lone
runner centres to 0). The family claim is Hansen's SPA and Romano-Wolf StepM at 5% family-wise
over the scored F/Z variants, each against its own control: the per-race loss of a rule is
ll_variant - ll_control against a zero benchmark, so the test's loss differential is the gain over
the control; the controls are the frozen spec's references.

A fold whose training rows give a group no winner has no finite c_g: the fit does not converge
and the variant is a failed record, as is a variant whose group holds no runner, and an F/Z
variant whose control did not score (it has no net gain). T-2 groups come from JRA-VAN, a
licensed source (D21): every record carries the source `jravan` and the report goes through
`write_report` under the data directory. Nothing is adopted here; adoption is by rank (owner,
2026-11-27).

CLI (the real run, on this machine's data directory):
`uv run python -m horsetrack.countries.japan.studies.form_bands_net [--out DIR]`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.folds import Fold, FoldScheme, load_country_scheme
from horsetrack.core.eval.holdout import _git_sha
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.core.eval.snooping import spa, stepm
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.studies import form_bands as fb
from horsetrack.countries.japan.studies.calibration import _markdown_table

COUNTRY = "japan"
TICKET = 474
HYPOTHESIS_ID = "E474"
FAMILY_ID = "japan-form-bands-net-t2-win"
BOOTSTRAP_SEED = fb.BOOTSTRAP_SEED
N_BOOT = fb.N_BOOT
FWE_LEVEL = fb.FWE_LEVEL
BLOCK_SIZE = fb.BLOCK_SIZE
MIN_MEETINGS = fb.MIN_MEETINGS
SOURCES = fb.SOURCES
VARIANTS = ("CB", "FB", "ZB", "CR", "FR", "ZR")
CONTROL = {"FB": "CB", "ZB": "CB", "FR": "CR", "ZR": "CR"}
FORM = tuple(CONTROL)
CONTROLS = ("CB", "CR")
GROUPS = {"B": tuple(f"band{j}" for j in range(1, 6)), "R": tuple(f"rank{j}" for j in range(1, 5))}


def groups_of(variant: str) -> tuple[str, ...]:
    """The group names of `variant`'s set."""
    if variant not in VARIANTS:
        raise ValueError(f"not a variant of the family: {variant!r}")
    return GROUPS[variant[1]]


def _form_of(variant: str) -> str | None:
    groups_of(variant)  # refuses a name outside the family
    return {"C": None, "F": "raw", "Z": "centred"}[variant[0]]


# --------------------------------------------------------------------------- the net design


@dataclass(frozen=True)
class NetFit:
    """Per group of the variant's set: the intercept `c` (the first group's 0), the slope `a` on
    ln p_cal and, for F/Z, the coefficient `b` on the form term; the races fitted; the standard
    errors by "c:<g>", "a:<g>" and "b:<g>"."""

    c: dict[str, float]
    a: dict[str, float]
    b: dict[str, float]
    n_races: int
    se: dict[str, float] = field(default_factory=dict)


def _group_index(rows: pd.DataFrame, variant: str) -> np.ndarray:
    """Each row's position in `groups_of(variant)`; a row in no group is a ValueError."""
    index = np.full(len(rows), -1)
    for j, g in enumerate(groups_of(variant)):
        index[fb._in_group(rows, g)] = j
    if (index < 0).any():
        raise ValueError(f"{variant}: {int((index < 0).sum())} row(s) in no group of the set")
    return index


def _form(rows: pd.DataFrame, variant: str, index: np.ndarray) -> np.ndarray | None:
    """The form term of `variant` over `rows`: ln h, or ln h centred within race and group."""
    form = _form_of(variant)
    if form is None:
        return None
    ln_h = np.log(rows["h"].to_numpy(dtype=float))
    if form == "raw":
        return ln_h
    keys = [rows["race_id"].to_numpy(), index]
    return ln_h - pd.Series(ln_h).groupby(keys).transform("mean").to_numpy()


def fit_net(rows: pd.DataFrame, variant: str) -> NetFit:
    """The unpenalised conditional-logit MLE of `variant`'s utility over `rows` (see the module
    doc). A group of the variant's set with no runner in `rows` is a ValueError; a fit without a
    finite maximum (a group with no winner) is the solver's RuntimeError."""
    groups = groups_of(variant)
    index = _group_index(rows, variant)
    empty = [g for j, g in enumerate(groups) if not (index == j).any()]
    if empty:
        raise ValueError(f"{variant}: no runner in group(s) {empty} to fit")
    inside = [index == j for j in range(len(groups))]
    ln_p = np.log(rows["p_cal"].to_numpy(dtype=float))
    cols = [m.astype(float) for m in inside[1:]] + [np.where(m, ln_p, 0.0) for m in inside]
    form = _form(rows, variant, index)
    if form is not None:
        cols += [np.where(m, form, 0.0) for m in inside]
    fit = fit_conditional_logit(
        np.column_stack(cols), rows["race_id"].to_numpy(), rows["won"].to_numpy(dtype=bool)
    )
    n = len(groups)
    coef, se = [float(x) for x in fit.coef], [float(x) for x in fit.se]
    c = {groups[0]: 0.0, **dict(zip(groups[1:], coef[: n - 1], strict=True))}
    a = dict(zip(groups, coef[n - 1 : 2 * n - 1], strict=True))
    b = dict(zip(groups, coef[2 * n - 1 :], strict=True)) if form is not None else {}
    names = [f"c:{g}" for g in groups[1:]] + [f"a:{g}" for g in groups]
    names += [f"b:{g}" for g in groups] if form is not None else []
    return NetFit(c=c, a=a, b=b, n_races=int(fit.n_races), se=dict(zip(names, se, strict=True)))


def score_races(rows: pd.DataFrame, variant: str, fit: NetFit) -> pd.DataFrame:
    """Per race with a winner: race_id, meeting_id, ll_v0, ll_variant and gain (D6, #69), as
    `form_bands.score_races`; the form term is centred over the race's starters in the group."""
    starters = rows[~rows["scratched"].fillna(False).to_numpy(dtype=bool)]
    codes, races = pd.factorize(starters["race_id"].to_numpy())
    n = len(races)
    p_cal = starters["p_cal"].to_numpy(dtype=float)
    p_cal = p_cal / np.bincount(codes, weights=p_cal, minlength=n)[codes]
    groups = groups_of(variant)
    index = _group_index(starters, variant)
    u = np.array([fit.c[g] for g in groups])[index]
    u = u + np.array([fit.a[g] for g in groups])[index] * np.log(p_cal)
    form = _form(starters, variant, index)
    if form is not None:
        u = u + np.array([fit.b[g] for g in groups])[index] * form
    top = pd.Series(u).groupby(codes).transform("max").to_numpy()
    e = np.exp(u - top)
    p = e / np.bincount(codes, weights=e, minlength=n)[codes]
    won = starters["won"].fillna(False).to_numpy(dtype=bool)
    winners = np.bincount(codes, weights=won, minlength=n)
    w = np.where(won, 1.0 / np.maximum(winners[codes], 1.0), 0.0)
    ll_v0 = np.bincount(codes, weights=w * -np.log(np.where(won, p_cal, 1.0)), minlength=n)
    ll_var = np.bincount(codes, weights=w * -np.log(np.where(won, p, 1.0)), minlength=n)
    meeting = starters["meeting_id"].groupby(codes).first().to_numpy()
    has = winners > 0
    out = pd.DataFrame(
        {
            "race_id": races[has],
            "meeting_id": meeting[has],
            "ll_v0": ll_v0[has],
            "ll_variant": ll_var[has],
        }
    )
    out["gain"] = out["ll_v0"] - out["ll_variant"]
    return out.sort_values("race_id", kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class NetRun:
    """The scored races (`score_races` plus `fold`), each scored fold's fit, and the drops."""

    per_race: pd.DataFrame
    fits: dict[int, NetFit]
    n_unpriced_dropped: int
    n_void_dropped: int


def walk_forward_net(rows: pd.DataFrame, folds: Sequence[Fold], variant: str) -> NetRun:
    """Fit fold k on the starters of folds < k up to folds[k].train_end and score fold k's races,
    as `form_bands.walk_forward_meld`; the earliest fold present only trains."""
    kept, n_unpriced, n_void = fb._kept(rows)
    starters = kept[~kept["scratched"].fillna(False).to_numpy(dtype=bool)]
    days = pd.to_datetime(starters["race_date"])
    parts, fits = [], {}
    for k in sorted(int(f) for f in kept["fold"].unique()):
        train = starters[
            (starters["fold"] < k).to_numpy()
            & (days <= pd.Timestamp(folds[k].train_end)).to_numpy()
        ]
        if train.empty:
            continue
        fits[k] = fit = fit_net(train, variant)
        parts.append(score_races(kept[kept["fold"] == k], variant, fit).assign(fold=k))
    columns = ["race_id", "meeting_id", "ll_v0", "ll_variant", "gain", "fold"]
    per_race = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    return NetRun(per_race[columns], fits, n_unpriced, n_void)


def versus_control(mine: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    """The per-race gain of a variant over its control on their common races: race_id,
    meeting_id, ll_control, ll_variant and gain = ll_control - ll_variant."""
    a, c = mine.set_index("race_id"), control.set_index("race_id")
    common = sorted(set(a.index) & set(c.index))
    out = pd.DataFrame(
        {
            "race_id": common,
            "meeting_id": a.loc[common, "meeting_id"].to_numpy(),
            "ll_control": c.loc[common, "ll_variant"].to_numpy(dtype=float),
            "ll_variant": a.loc[common, "ll_variant"].to_numpy(dtype=float),
        }
    )
    out["gain"] = out["ll_control"] - out["ll_variant"]
    return out


# --------------------------------------------------------------------------- the spec


_VARIANT_TEXT = {
    "C": "control: c_g + a_g ln p_cal per group",
    "F": "control plus b_g ln h per group",
    "Z": "control plus b_g (ln h centred over the race's starters in the group) per group",
}
_SET_TEXT = {"B": "the five T-2 odds bands", "R": "the four favourite-rank groups"}


def variant_text(variant: str) -> str:
    groups_of(variant)
    return f"{_VARIANT_TEXT[variant[0]]}, over {_SET_TEXT[variant[1]]}"


def build_spec(n_boot: int, data: Mapping | None = None) -> dict:
    """The pre-registration, frozen under FAMILY_ID before any run: #218's v3 data, groups,
    walk-forward, scoring and inference, with the net design and each F/Z variant measured
    against its own control."""
    v3 = fb.build_spec_v3(n_boot, None)
    family = {
        **v3["inference"]["family"],
        "rules": list(FORM),
        "benchmark": "each rule's own control (control_of): the rule's per-race loss is "
        "ll_variant - ll_control against a zero benchmark, so the loss differential is the gain "
        "over the control; the controls are references, not rules",
    }
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "follows": f"#218 ({fb.FAMILY_ID}): its gains could not tell a group's form weight from "
        "a group-specific reshaping of v0's favourite-longshot curve (b_g on a masked ln h acts "
        "as a group intercept; every variant refits the market weight)",
        "question": "net of a group intercept c_g and a group slope a_g on ln p_cal, does a "
        "group coefficient b_g on ln h (or on ln h centred within race and group) improve the "
        "winner log loss over the control, by T-2 odds band or favourite-rank group?",
        "null": "b_g = 0 in every group and no gain over the control (the starting point)",
        "design": "within race p ∝ exp(u); control u = sum_g 1[g] (c_g + a_g ln p_cal); F adds "
        "sum_g 1[g] b_g ln h; Z adds sum_g 1[g] b_g (ln h - mean of ln h over the race's "
        "starters in g), a lone runner 0; unpenalised conditional-logit MLE (models.condlogit); "
        "only differences of the c_g are identified (the first group's c is 0)",
        "inputs": v3["inputs"],
        "bands": v3["bands"],
        "rank_groups": v3["rank_groups"],
        "variants": {v: variant_text(v) for v in VARIANTS},
        "control_of": dict(CONTROL),
        "no_other": "no other group sets, form terms, penalties or features; any change is a new "
        "family",
        "walk_forward": v3["walk_forward"],
        "scoring": v3["scoring"],
        "gains": {
            "delta_ll_vs_v0": "every variant: ll_v0 - ll_variant per race",
            "delta_ll_vs_control": "each F/Z variant: ll_control - ll_variant per race on the "
            "races both score",
        },
        "inference": {"per_variant": v3["inference"]["per_variant"], "family": family},
        "rulings": [
            "ln h is centred over the race's starters in the group (a scratched row is out of "
            "the race and its group's mean); a lone runner in its group centres to 0",
            "the family test benchmarks each F/Z variant against its own control, not v0",
            "a variant whose group holds no runner, whose fit has no finite maximum (a group "
            "without a winner in a fold's training rows) or, for F/Z, whose control did not "
            "score is a failed record",
            "#218 v3's eligibility rules and drops (form_bands.read_rows) are kept as they are",
        ],
        "data": dict(data or {"rows": "as passed to run_family"}),
        "holdout": v3["holdout"],
        "approved": "pre-registered and frozen by Claude under the owner's 2026-11-27 reframe "
        "(D15 to D19), following #218's experiment report and the paired review of PR #473",
        "adoption": "by rank (owner, 2026-11-27); nothing is adopted here",
        "leaderboard": "each variant a member row (kind member), withheld (D21): a ΔLL, not a "
        "return per ¥100",
        "sources": list(SOURCES),
    }


# --------------------------------------------------------------------------- the run


def leaderboard_block(variant: str) -> dict:
    """The record's `params['leaderboard']` block (docs/specs/leaderboard.md)."""
    return {
        "kind": "member",
        "pool": "WIN",
        "rule": f"{variant}: {variant_text(variant)}",
        "selection": "look_ahead",  # v0's p_cal is the calibrated final Win price
        "payout_rate": None,
        "ci_level": 0.95,
        "n_unit": "races",
    }


def _coef_stats(groups: pd.DataFrame, run: NetRun, variant: str) -> dict:
    scored = set(run.per_race["race_id"])
    starters = groups[
        ~groups["scratched"].fillna(False).to_numpy(dtype=bool)
        & groups["race_id"].isin(scored).to_numpy()
    ]
    out = {}
    for g in groups_of(variant):
        inside = starters[fb._in_group(starters, g)]
        entry = {"runners": len(inside), "races": int(inside["race_id"].nunique())}
        for part in ("c", "a", "b"):
            values = [getattr(fit, part)[g] for fit in run.fits.values() if g in getattr(fit, part)]
            if values:
                entry[f"{part}_median"] = float(np.median(values))
                entry[f"{part}_min"] = float(min(values))
                entry[f"{part}_max"] = float(max(values))
        out[g] = entry
    return out


def _metrics(result: dict, run: NetRun, folds: Sequence[Fold]) -> tuple[FoldMetric, ...]:
    m = fb._metric
    out = [
        m("development", "delta_ll_vs_v0", result["gain"], result["n_races"], result["lower"]),
        m("development", "delta_ll_vs_v0_ci95", result["gain"], result["n_races"],
          *result["ci95"]),
    ]  # fmt: skip
    if "gain_vs_control" in result:
        n = result["n_races_vs_control"]
        out += [
            m("development", "delta_ll_vs_control", result["gain_vs_control"], n,
              result["lower_vs_control"]),
            m("development", "delta_ll_vs_control_ci95", result["gain_vs_control"], n,
              *result["ci95_vs_control"]),
        ]  # fmt: skip
    for g, s in result["groups"].items():
        for part in ("c", "a", "b"):
            if f"{part}_median" in s:
                out.append(m("development", f"{part}_median:{g}", s[f"{part}_median"],
                             s["runners"], s[f"{part}_min"], s[f"{part}_max"]))  # fmt: skip
    for k, fit in sorted(run.fits.items()):
        mine = run.per_race[run.per_race["fold"] == k]
        label = folds[k].test_start.isoformat()
        out.append(m(label, "delta_ll_vs_v0", mine["gain"].mean(), len(mine)))
        for part in ("c", "a", "b"):
            out += [m(label, f"{part}:{g}", v, fit.n_races) for g, v in getattr(fit, part).items()]
    return tuple(out)


def _family_tests(runs: dict[str, NetRun], rows: pd.DataFrame, registry, n_boot: int):
    """SPA and StepM over the scored F/Z variants, each against its own control on the races
    every one of them scores, and why they did not run (None when they did)."""
    names = [v for v in FORM if v in runs]
    if not names:
        return None, None, "no F/Z variant scored"
    vs = {v: versus_control(runs[v].per_race, runs[CONTROL[v]].per_race) for v in names}
    common = sorted(set.intersection(*(set(f["race_id"]) for f in vs.values())))
    frames = {v: f.set_index("race_id").loc[common] for v, f in vs.items()}
    first = frames[names[0]]
    meetings = first["meeting_id"].nunique()
    if meetings < MIN_MEETINGS:
        return None, None, f"{meetings} meeting(s) scored; the bootstrap needs {MIN_MEETINGS}"
    losses = pd.DataFrame({v: frames[v]["ll_variant"] - frames[v]["ll_control"] for v in names})
    benchmark = pd.Series(0.0, index=losses.index)
    day = rows.drop_duplicates("race_id").set_index("race_id")["race_date"]
    kwargs = dict(
        clusters=first["meeting_id"],
        order=pd.to_datetime(day.loc[first.index]),
        block_size=BLOCK_SIZE,
        n_boot=n_boot,
        seed=BOOTSTRAP_SEED,
        registry=registry,
        family_id=FAMILY_ID,
        reference_variants=CONTROLS,
    )
    s = spa(benchmark, losses, **kwargs)
    m = stepm(benchmark, losses, level=FWE_LEVEL, **kwargs)
    return (
        {"pvalue": s.pvalue, "pvalue_lower": s.pvalue_lower, "pvalue_upper": s.pvalue_upper,
         "n_rules": s.n_rules, "family_size": s.family_size, "n_meetings": s.n_clusters,
         "races": len(common)},
        {"superior": sorted(m.superior, key=VARIANTS.index), "family_size": m.family_size,
         "n_meetings": m.n_clusters},
        None,
    )  # fmt: skip


def _score_variant(variant, groups, folds, runs, n_boot) -> tuple[dict, NetRun]:
    if variant in CONTROL and CONTROL[variant] not in runs:
        raise ValueError(f"its control {CONTROL[variant]} did not score: no net gain to measure")
    run = walk_forward_net(groups, folds, variant)
    interval = fb.gain_interval(run.per_race, n_boot=n_boot, seed=BOOTSTRAP_SEED)
    result = {
        "status": "scored",
        "gain": interval.mean,
        "lower": interval.lower,
        "ci95": list(interval.ci95),
        "n_races": len(run.per_race),
        "n_meetings": interval.n_meetings,
    }
    if variant in CONTROL:
        vs = versus_control(run.per_race, runs[CONTROL[variant]].per_race)
        net = fb.gain_interval(vs, n_boot=n_boot, seed=BOOTSTRAP_SEED)
        result |= {
            "gain_vs_control": net.mean,
            "lower_vs_control": net.lower,
            "ci95_vs_control": list(net.ci95),
            "n_races_vs_control": len(vs),
        }
    result["groups"] = _coef_stats(groups, run, variant)
    return result, run


def run_family(
    rows: pd.DataFrame,
    folds: Sequence[Fold],
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = N_BOOT,
    data: Mapping | None = None,
    builds: Mapping[str, str] | None = None,
    scheme: FoldScheme | None = None,
    counts: Mapping[str, int] | None = None,
) -> dict:
    """Freeze the spec, score the six variants, record each, run SPA and StepM and write the
    report (see the module doc). Refuses holdout-day rows (ValueError) and an `out_dir` inside
    the repository before anything is written."""
    fb._refuse_holdout(rows)
    out_dir = paths.outside_repo(Path(out_dir), what="out_dir")
    spec = build_spec(n_boot, data)
    spec_hash = registry.freeze_family(FAMILY_ID, spec)

    groups = fb.assign_groups(rows)
    fold_scheme = "walk_forward:" + (
        json.dumps(dataclasses.asdict(scheme), sort_keys=True) if scheme else "folds passed in"
    )
    git_sha = _git_sha()
    variants, runs, records, errors, drops = {}, {}, [], {}, {}
    for variant in VARIANTS:
        try:
            result, run = _score_variant(variant, groups, folds, runs, n_boot)
            metrics = _metrics(result, run, folds)
            runs[variant] = run
            drops = {"unpriced_races": run.n_unpriced_dropped, "void_races": run.n_void_dropped}
        except Exception as exc:  # every failure is a record, never dropped
            result, metrics = {"status": "failed"}, ()
            errors[variant] = f"{type(exc).__name__}: {exc}"
        variants[variant] = result
        records.append(
            RunRecord(
                hypothesis_id=HYPOTHESIS_ID,
                family_id=FAMILY_ID,
                variant=variant,
                ticket=TICKET,
                git_sha=git_sha,
                data_builds=dict(builds or {}),
                sources=SOURCES,
                fold_scheme=fold_scheme,
                components={"design": spec["design"], "groups": spec["inputs"]["groups"]},
                params={
                    "groups": list(groups_of(variant)),
                    "form": _form_of(variant) or "none",
                    "control": CONTROL.get(variant),
                    "leaderboard": leaderboard_block(variant),
                },
                metrics=metrics,
                status=result["status"],
            )
        )
    existing = registry.records(FAMILY_ID)
    appended = [registry.append(r) for r in records if r not in existing]
    run_ids = [fb._run_id(r) for r in records]
    if not set(appended) <= set(run_ids):
        raise RuntimeError("an appended record id differs from the run's own record ids")
    view = fb._RunView(registry, records)
    spa_result, stepm_result, not_run = _family_tests(runs, rows, view, n_boot)

    result = {
        "family_id": FAMILY_ID,
        "spec_hash": spec_hash,
        "records_appended": len(appended),
        "records_reproduced": len(records) - len(appended),
        "run_ids": [run_id[:16] for run_id in run_ids],
        "family_size": registry.family_size(FAMILY_ID),
        "variants": variants,
        "errors": errors,
        "spa": spa_result,
        "stepm": stepm_result,
        "family_test_not_run": not_run,
        "counts": {**dict(counts or {}), **drops, "folds": len(folds)},
    }
    now = datetime.now(timezone.utc)
    about = {
        "family": f"`{FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "git": git_sha,
        "builds": ", ".join(f"{k}={v}" for k, v in (builds or {}).items()) or "-",
        "run ids (this run's records)": ", ".join(result["run_ids"]),
        "records appended / reproduced": f"{len(appended)} / {result['records_reproduced']}",
        "written (UTC)": now.isoformat(timespec="seconds"),
    }
    stem = fb._free_stem(
        out_dir, f"form-bands-net-{COUNTRY}-{spec_hash[:12]}-{now:%Y%m%dT%H%M%S%fZ}"
    )
    report = write_report(out_dir / f"{stem}.md", render_report(result, runs, folds, about),
                          sources=SOURCES)  # fmt: skip
    write_report(out_dir / f"{stem}.json", json.dumps(result, indent=2, default=str) + "\n",
                 sources=SOURCES)  # fmt: skip
    return {**result, "report_path": str(report), "registry_path": str(registry.path)}


# --------------------------------------------------------------------------- the report


def render_report(result: dict, runs: dict[str, NetRun], folds: Sequence[Fold], about) -> str:
    """Aggregate tables only, never a runner or race row."""
    variants = result["variants"]
    scored = [v for v in VARIANTS if variants[v]["status"] == "scored"]
    lines = [
        f"# Form net of group intercepts and a group-split ln p_cal ({COUNTRY}, #{TICKET})",
        "",
        "PRIVATE: built on JRA-VAN T-2 boards (D21). Never copy a figure into the repository.",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        f"- variants searched (registry family size): {result['family_size']}",
        "- development days only: holdout days are never read and the holdout is not opened",
        "- adoption: by rank (owner, 2026-11-27); nothing is adopted here",
        "",
        "## Data",
        "",
        _markdown_table([{"count": k, "n": v} for k, v in result["counts"].items()]),
        "",
        "## Gain of each F/Z variant over its control (nats per race, D7 bootstrap)",
        "",
        "The form term's gain with the group intercepts and the group slopes on ln p_cal held: "
        "the question of this family. Ranked by the one-sided 95% lower bound.",
        "",
    ]
    net = sorted((v for v in FORM if v in scored), key=lambda v: -variants[v]["lower_vs_control"])
    net_rows = [
        {"rank (by lower)": rank, "variant": v, "control": CONTROL[v],
         "ΔLL vs control": variants[v]["gain_vs_control"],
         "lower 95% one-sided": variants[v]["lower_vs_control"],
         "95% two-sided lo": variants[v]["ci95_vs_control"][0],
         "95% two-sided hi": variants[v]["ci95_vs_control"][1],
         "races": variants[v]["n_races_vs_control"]}
        for rank, v in enumerate(net, start=1)
    ]  # fmt: skip
    lines += [_markdown_table(net_rows) if net_rows else "_No F/Z variant scored._", ""]
    lines += ["## Gain of every variant over v0 (nats per race, D7 bootstrap)", ""]
    v0_rows = [
        {"rank (by lower)": rank, "variant": v, "ΔLL vs v0": variants[v]["gain"],
         "lower 95% one-sided": variants[v]["lower"], "95% two-sided lo": variants[v]["ci95"][0],
         "95% two-sided hi": variants[v]["ci95"][1], "races": variants[v]["n_races"],
         "meetings": variants[v]["n_meetings"]}
        for rank, v in enumerate(sorted(scored, key=lambda v: -variants[v]["lower"]), start=1)
    ]  # fmt: skip
    lines += [_markdown_table(v0_rows) if v0_rows else "_No variant scored._", ""]
    lines += ["## Group coefficients over the scored folds' fits (c relative to the first group)",
              ""]  # fmt: skip
    group_rows = [
        {"variant": v, "group": g, **s} for v in scored for g, s in variants[v]["groups"].items()
    ]
    lines += [_markdown_table(group_rows) if group_rows else "_None._", ""]
    n_rules = result["spa"]["n_rules"] if result["spa"] else 0
    lines += [f"## Family test over this run's {n_rules} scored F/Z variants, each against its "
              "own control", ""]  # fmt: skip
    if result["spa"] is None:
        lines.append(f"_Not run: {result['family_test_not_run']}._")
    else:
        lines += [
            _markdown_table([{"test": "SPA", **result["spa"]}]),
            "",
            f"StepM at {FWE_LEVEL:.0%} family-wise: superior "
            f"{', '.join(result['stepm']['superior']) or 'none'}.",
        ]
    lines += ["", "## Per fold", ""]
    fold_rows = []
    for v, run in runs.items():
        for k, fit in sorted(run.fits.items()):
            mine = run.per_race[run.per_race["fold"] == k]
            fold_rows.append(
                {"variant": v, "test start": folds[k].test_start.isoformat(),
                 "train end": folds[k].train_end.isoformat(), "races": len(mine),
                 "ΔLL vs v0": mine["gain"].mean(),
                 **{f"{part}:{g}": x for part in ("c", "a", "b")
                    for g, x in getattr(fit, part).items()}}
            )  # fmt: skip
    lines.append(_markdown_table(fold_rows) if fold_rows else "_None._")
    status = [
        {"variant": v, "status": variants[v]["status"], "error": result["errors"].get(v, "")}
        for v in VARIANTS
    ]
    lines += ["", "## Variants (one registry record each)", "", _markdown_table(status), ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- real data


def run_study(
    out_dir: Path | None = None,
    *,
    date_from: date = fb.DATE_FROM,
    date_to: date = fb.DATE_TO,
    n_boot: int = N_BOOT,
) -> dict:
    """The real run: freeze the spec before any row is read, build #218 v3's rows
    (`form_bands.read_rows`) and run the family."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    scheme = load_country_scheme(COUNTRY)
    data = fb.data_description_v3(date_from, date_to, scheme)
    registry = default_registry(COUNTRY)
    registry.freeze_family(FAMILY_ID, build_spec(n_boot, data))  # before any row is read
    rows, folds, counts, builds = fb.read_rows(date_from, date_to, scheme)
    return run_family(
        rows, folds, registry=registry, out_dir=out_dir, n_boot=n_boot, data=data,
        builds=builds, scheme=scheme, counts=counts,
    )  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m horsetrack.countries.japan.studies.form_bands_net"
    )
    parser.add_argument("--out", type=Path, default=None, help="report directory, outside the repo")
    args = parser.parse_args(argv)
    result = run_study(args.out)
    summary = {k: result[k] for k in ("family_id", "spec_hash", "records_appended", "run_ids",
                                      "family_size", "report_path", "registry_path")}  # fmt: skip
    summary["failed"] = sorted(v for v, r in result["variants"].items() if r["status"] != "scored")
    print(json.dumps(summary, indent=2))  # figures stay in the private report
    return 0


if __name__ == "__main__":
    sys.exit(main())
