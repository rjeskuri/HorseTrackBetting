"""Does board shape change where the stack's flag is useful (#1072, epic #1022; Astra's test 6):
the family `japan-board-shape-v1` on the refreshed v2 stack, flat races only (#1065).

Hypothesis: the stack's disagreement with the crowd is more useful under particular competitive
structures than within a narrowly chosen odds band. The null, the starting point: no context
variable changes the watch-and-confirm rule's return beyond rank, odds and field size.

The context variables (`VARIABLES`, fixed transformations, no cut-off) are read per race x
checkpoint off the DECISION board (`shape_features`: the runners priced there, q = exp(ln_q_proj)
normalised among them; the final price is never read): `fav_share` (max q), `entropy_norm`
(-sum q ln q / ln n) and `top2_gap` (the top share less the second). Each enters the offset C4
meta-model as one continuous `MetaSpec.segment_cols` column (`fit_candidate`), so every member's
coefficient is alpha_k(z) = alpha_k0 + alpha_kz z; with `adjusted=True` the fit also carries each
member's interaction with `CONTROLS` (the runner's rank, ln fair odds and the field size on the
same board), and the variable's effect is its `<member>:<variable>` coefficient after them.

`run(member_files, *, frame, spec, registry, out_dir)` refuses (`FamilyNotFrozen`) before it reads
anything unless `spec.family_id` is frozen with exactly `family_spec(spec)`; drops every holdout
day's rows (the holdout is never opened) and, flat only, every jump race; then, per checkpoint
(T-11, T-6) on the stack's members and D9-eligible walk-forward folds (`ensemble._levels`), fits
out of fold at ridge `spec.ridge` (fit at ln_q_final, predict at ln_q_proj):

- `incumbent`: the stack alone (#1045's frozen watch-confirm point, ridge 100, no quadratic);
- `candidate` per variable: the stack with the variable as its segment column;
- `placebo` per variable: the same with the variable permuted across races of the same
  checkpoint and `race_types` field band (`permute_within_field_band`, seed `spec.seed`);
- `c4`: one stack with every variable at once.

Every policy is #1045's watch and confirm on its own p, on the races every policy predicts at both
checkpoints (the common eligible set; each policy's own availability reported beside it): watched
at T-11 at p / q_proj >= k_w, k_w per stack fold walk-forward on the earlier folds' mean return
(`watch_confirm.walk_forward_k`, `k_grid`, `n_min`), bet Win ¥100 at T-6 when m =
ln_q_proj(T-6) - ln_q_proj(T-11) > `move_c`. The `selector` picks per fold, among the incumbent
and the candidates, the policy with the best mean return over the earlier folds' bets (at least
`n_min`; the incumbent when none qualifies) and bets it. Every variant is capped at the ¥30,000
race day before settlement (`betting.day_cap`), settled at win_dividend (a late scratch refunded),
with its meeting-bootstrap bounds, its return by year and by fold, its payout concentration (the
top `TOP_WINNERS` winners' share; the return without them a sensitivity only) and its gain over the
incumbent per ¥100 (paired by meeting). That is 2N + 3 variants, one licensed record each, params
"rule" (`RULES`) and, for a candidate or placebo, "variable", "adjusted_effect" and
"unadjusted_effect" (per member the `<member>:<variable>` coef, se and t of `fit_candidate` at
T-6 on the scored rows, with and without `CONTROLS`). The candidates' and the c4's out-of-fold p
are written as members `<stack>[_flat]_shape_<variable|c4>-t<k>` under `features/japan/members/`
(fold provenance on each row); the bet ledger under `reports/ledgers/`, the private report
through `write_report`. `leaderboard_backfill` reads each record as a watch-confirm record (one
Win row at T-6).

`horsetrack japan board-shape freeze|run` runs it on the v2 stack's members and frame
(`ensemble._real_inputs(v2=True)`), flat only. Nothing here places or sizes a bet.

`--protocol 2` (#1141, `shape_spec(protocol=2)`): the family `P2_FAMILY`, each policy's k_w and
the selector's pick for a stack fold read only from the earlier folds' rows on race days at or
before that fold's `Fold.train_end` (`level_train_ends`), at betting.yaml's stake under its day
cap; its fits read no selection, so it writes no members (v1's stand).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import ensemble, mining, nulls, race_types
from horsetrack.countries.japan.research import watch_confirm as wc
from horsetrack.countries.japan.research.member_filter import Gain, paired_gain

COUNTRY = "japan"
TICKET = 1072
FAMILY = "japan-board-shape-v1"
P2_FAMILY = "japan-board-shape-p2"  # #1141: the evaluation protocol v2's rerun
VARIABLES = ("fav_share", "entropy_norm", "top2_gap")
CONTROLS = ("board_rank", "board_ln_odds", "board_field_size")
RULES = {
    "candidate": "model",
    "placebo": "comparator",
    "incumbent": "rule",
    "selector": "rule",
    "c4": "model",
}
WATCH, CONFIRM = wc.WATCH, wc.CONFIRM
RIDGE = 100.0  # #1045's frozen point: ridge 100, no quadratic
MOVE_C = 0.02  # #1045's confirmation m > 0.02
TOP_WINNERS = 5
STEM = "_shape"
# #1148: what each protocol-2 selection step maximises (nulls.spec_body's scoring.objective)
P2_OBJECTIVE = (
    "every selection step maximises the return per 100 yen ('mean') of the earlier folds' "
    "uncapped Win bets on the common races (each at win_dividend, a runner scratched after the "
    "decision refunded, no day cap) under protocol.embargo's train_ends: each policy's k_w the k "
    "with the highest return of the bets at its T-11 p / q_proj >= k, among the ks of k_grid "
    "with at least n_min such bets (the first k on a tie; no k, so no bet in the fold, without "
    "one); the selector per stack fold the policy among the incumbent and the candidates with "
    "the highest return of its earlier folds' T-6 bets, among those with at least n_min (the "
    "first in that order on a tie; the incumbent when none qualifies); no lower bound, no "
    "half-life, no capped figure"
)
P2_DESCRIPTIVE = (
    "the placebos (rule placebo, the variable permuted within field band) carry no null; the "
    "incumbent, the candidates, the c4 and the selector carry both"
)
FOLD = mining.WALK_FORWARD
FOLD_SCHEME = "walk_forward:d9-eligible"
HYPOTHESIS = (
    "the v2 stack's watch-and-confirm flag returns more per 100 yen when the stack's member "
    "weights move with the decision board's shape (favourite's share, normalised entropy, top-two "
    "gap) than with fixed weights, beyond the runner's rank, odds and the field size and beyond "
    "the same variable permuted within field-size bands; the null, the starting point: no "
    "variable changes where the flag is useful"
)


class FamilyNotFrozen(ValueError):
    """The family is not frozen with exactly `family_spec(spec)`: nothing was read."""


# --------------------------------------------------------------------------- the variables


def _keys(rows: pd.DataFrame) -> list[str]:
    return ["race_id", "checkpoint"] if "checkpoint" in rows.columns else ["race_id"]


def shape_features(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per race x checkpoint: field_size and the `VARIABLES` of the decision board, over
    the runners with a finite ln_q_proj, q normalised among them (module docstring). Reads only
    race_id, checkpoint and ln_q_proj."""
    ln = rows["ln_q_proj"].to_numpy(dtype=float)
    ok = np.isfinite(ln)
    sub = pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str).to_numpy(dtype=object)[ok],
            "checkpoint": rows["checkpoint"].to_numpy(dtype=np.int64)[ok],
            "ln": ln[ok],
        }
    )
    keys = ["race_id", "checkpoint"]
    columns = [*keys, "field_size", *VARIABLES]
    if sub.empty:
        return pd.DataFrame(columns=columns)
    e = np.exp(sub["ln"] - sub.groupby(keys, sort=False)["ln"].transform("max"))
    sub["q"] = e / e.groupby([sub["race_id"], sub["checkpoint"]], sort=False).transform("sum")
    sub["qlnq"] = sub["q"] * np.log(sub["q"])
    sub = sub.sort_values([*keys, "q"], ascending=[True, True, False], kind="mergesort")
    second = sub.loc[sub.groupby(keys, sort=False).cumcount().to_numpy() == 1]
    out = sub.groupby(keys, sort=True).agg(
        field_size=("q", "size"), fav_share=("q", "max"), h=("qlnq", "sum")
    )
    n = out["field_size"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["entropy_norm"] = np.where(n > 1, -out["h"].to_numpy() / np.log(n), np.nan)
    out["top2_gap"] = out["fav_share"] - second.set_index(keys)["q"].reindex(out.index)
    out["field_size"] = out["field_size"].astype(np.int64)
    return out.reset_index()[columns]


def field_band(field_size) -> np.ndarray:
    """The `race_types` field band (config/race_types.yaml's `field_band`) of each field size."""
    rule = race_types.bands()["field_band"]
    return np.array(
        [race_types._band(race_types._number(n), rule) for n in np.asarray(field_size)],
        dtype=object,
    )


def permute_within_field_band(features: pd.DataFrame, *, variable: str, seed: int) -> pd.DataFrame:
    """The placebo: `features` with `variable` permuted across the races of the same checkpoint
    and field band (the races in sorted order, numpy default_rng(seed)); every other column
    unchanged."""
    out = features.copy()
    if out.empty:
        return out
    race = pd.factorize(out["race_id"].astype(str).to_numpy(dtype=object), sort=True)[0]
    cp = out["checkpoint"].to_numpy(dtype=np.int64) if "checkpoint" in out else np.zeros(len(out))
    group = pd.factorize(
        pd.Series(cp.astype(str)) + "|" + pd.Series(field_band(out["field_size"])), sort=True
    )[0]
    canon = np.lexsort((race, group))  # each group's rows in race order
    u = np.random.default_rng(seed).random(len(out))
    moved = canon[np.lexsort((u, group[canon]))]  # the same groups, each in the order of u
    values = out[variable].to_numpy().copy()
    new = values.copy()
    new[canon] = values[moved]
    out[variable] = new
    return out


def controls(rows: pd.DataFrame) -> pd.DataFrame:
    """`CONTROLS` per row from ln_q_proj, per race (x checkpoint) over its priced runners: the
    rank (1 the favourite, ties to the lower rank), -ln q (q normalised among them) and their
    number; NaN on an unpriced runner."""
    ln = rows["ln_q_proj"].to_numpy(dtype=float)
    ok = np.isfinite(ln)
    codes = rows.groupby(_keys(rows), sort=False).ngroup().to_numpy()
    by = pd.Series(np.where(ok, ln, np.nan)).groupby(codes)
    top = by.transform("max").to_numpy()
    with np.errstate(invalid="ignore"):
        e = np.where(ok, np.exp(ln - top), 0.0)
        lse = top + np.log(np.bincount(codes, weights=e)[codes])
    return pd.DataFrame(
        {
            CONTROLS[0]: by.rank(ascending=False, method="min").to_numpy(dtype=float),
            CONTROLS[1]: np.where(ok, lse - ln, np.nan),
            CONTROLS[2]: np.where(ok, by.transform("count").to_numpy(dtype=float), np.nan),
        },
        index=rows.index,
    )


# --------------------------------------------------------------------------- how a variable enters


def _fit(train: pd.DataFrame, members, variables, ridge: float, adjusted: bool = False):
    """The offset meta-model with `variables` (and `CONTROLS` when `adjusted`) as continuous
    segment columns, on the starters of the races whose every starter has a final price and the
    columns (ensemble._fit's rows, #1067); the era interaction only when both eras are present."""
    if adjusted:
        train = train.assign(**controls(train))
    columns = [*variables, *(CONTROLS if adjusted else ())]
    ok = np.isfinite(train["ln_q_final"].to_numpy(dtype=float))
    for column in columns:
        ok &= np.isfinite(train[column].to_numpy(dtype=float))
    rows = train.loc[
        mining._fit_rows(pd.factorize(train["race_id"].to_numpy())[0], ok, mining.starters(train))
    ]
    era = ensemble._meta_spec(rows, members, ridge, False).segment_cols
    spec = meta.MetaSpec(
        list(members), quadratic=False, segment_cols=[*columns, *era], form="offset", ridge=ridge
    )
    return meta.fit_meta(rows, spec)


def fit_candidate(
    train: pd.DataFrame, *, members: Sequence[str], variable: str, ridge: float, adjusted=False
) -> meta.MetaFit:
    """ONE offset meta-model with `variable` a continuous segment column (module docstring);
    `adjusted` adds each member's interaction with `CONTROLS`, derived from ln_q_proj."""
    return _fit(train, members, (variable,), float(ridge), adjusted=adjusted)


def _predict(fit, test: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """p per test row at ln_q_proj; NaN on a race not projected in full, a race missing a
    segment value, or a failed fit."""
    ok = np.isfinite(test["ln_q_proj"].to_numpy(dtype=float))
    for column in columns:
        ok &= np.isfinite(test[column].to_numpy(dtype=float))
    ok = ensemble._complete(test["race_id"].to_numpy(), ok)
    out = np.full(len(test), np.nan)
    if ok.any() and not isinstance(fit, ensemble._Failed):
        out[ok] = fit.predict(test.loc[ok], np.exp(test["ln_q_proj"].to_numpy(dtype=float)[ok]))
    return out


def _oof(data, folds, members, ridge: float, columns) -> tuple[np.ndarray, list[str]]:
    failed: list[str] = []

    def fit(train):
        try:
            return _fit(train, members, columns, ridge)
        except Exception as exc:  # a failed fold predicts nothing; the run goes on
            failed.append(f"{type(exc).__name__}: {exc}")
            return ensemble._Failed(failed[-1])

    def predict(model, test):
        return _predict(model, test, columns)

    return meta.oof_predictions(data, folds, fit, predict).to_numpy(), failed


# --------------------------------------------------------------------------- the spec


def _default_stack() -> ensemble.EnsembleSpec:
    return ensemble.flat_family(ensemble.ensemble_spec(**ensemble.V2))


@dataclass(frozen=True, kw_only=True)
class BoardShapeSpec:
    """The family's pre-registered spec: the incumbent's frozen point and rule, the variables."""

    family_id: str = FAMILY
    ticket: int = TICKET
    stack: ensemble.EnsembleSpec = field(default_factory=_default_stack)
    variables: tuple[str, ...] = VARIABLES
    ridge: float = RIDGE
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    move_c: float = MOVE_C
    seed: int = TICKET
    n_boot: int = 1000
    flat_only: bool = True  # #1065
    protocol: int = 1  # #1141: 2, the embargo in every selection and the played stake and cap
    stake_yen: float = mining.STAKE  # yen a bet (protocol 2: betting.yaml's flat_stake_yen)
    day_cap_yen: int = day_cap.CAP_YEN  # a race day's cap (protocol 2: betting.yaml's)
    null_seeds: tuple[int, ...] = nulls.NULL_SEEDS  # #1148: protocol 2's nulls, frozen there
    odds_edges: tuple[float, ...] = nulls.ODDS_EDGES  # the odds-matched null's Win bands

    def __post_init__(self) -> None:
        wc.check_protocol(self.protocol, self.stake_yen, self.day_cap_yen)
        wc.check_nulls(self)
        variables = tuple(self.variables)
        if (
            not variables
            or len(set(variables)) != len(variables)
            or set(variables) - set(VARIABLES)
        ):
            raise ValueError(f"variables must be distinct names of {VARIABLES}, got {variables}")
        object.__setattr__(self, "variables", variables)
        ks = tuple(float(k) for k in self.k_grid)
        if not ks or len(set(ks)) != len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
            raise ValueError(f"k_grid must be distinct positive numbers, got {self.k_grid}")
        object.__setattr__(self, "k_grid", ks)
        if not set(wc.CHECKPOINTS) <= set(self.stack.checkpoints):
            raise ValueError(f"the stack must hold T-11 and T-6, got {self.stack.checkpoints}")
        for name in ("n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not (math.isfinite(self.ridge) and self.ridge >= 0 and math.isfinite(self.move_c)):
            raise ValueError("ridge must be finite and non-negative, move_c finite")


def shape_spec(protocol: int = 1, **overrides) -> BoardShapeSpec:
    """The family's default spec; `overrides` replace its fields. `protocol` 2 (#1141): the
    family `P2_FAMILY` (ticket #1141) at the played stake and cap (`watch_confirm.played_stake`)."""
    if protocol == 2:
        played = wc.played_stake()
        overrides = {"family_id": P2_FAMILY, "ticket": wc.PROTOCOL_TICKET} | played | overrides
    return BoardShapeSpec(protocol=protocol, **overrides)


def _variants(spec: BoardShapeSpec) -> int:
    return 2 * len(spec.variables) + 3


def family_spec(spec: BoardShapeSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    body = _body(spec)
    if spec.protocol == 2:  # #1141; absent otherwise, so the protocol-1 spec is unchanged
        body["bets"] = (
            f"Win {int(spec.stake_yen)} yen settled at win_dividend, a late scratch refunded, "
            f"every bet scored uncapped (#1148); the {int(spec.day_cap_yen)} yen race-day cap "
            "(decided at T-6, a day's tickets by the T-6 ratio) gives the descriptive capped "
            "figures only"
        )
        body["rule"]["confirm"] = (
            f"Win {int(spec.stake_yen)} yen at T-6 when m = ln_q_proj(T-6) - ln_q_proj(T-11) > "
            f"{spec.move_c:g}"
        )
        body["members_written"] = (
            "none: the policies' fits read no selection step (the stack folds' own training "
            "windows), so their out-of-fold p are japan-board-shape-v1's members, left as written"
        )
        # #1148: the nulls, uncapped
        p2 = nulls.spec_body(spec, objective=P2_OBJECTIVE, descriptive=P2_DESCRIPTIVE, ledger=True)
        body |= wc.protocol_body(spec) | p2
    return body


def _body(spec: BoardShapeSpec) -> dict:
    stack = spec.stack
    run = _variants(spec)
    band = race_types.bands()["field_band"]
    flat = "_flat" if spec.flat_only else ""
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "stack": {
            "family_id": stack.family_id,
            "member": stack.stack,
            "spec_hash": _spec_hash(ensemble.spec_body(stack, flat_only=spec.flat_only)),
            "members": list(stack.members),
            "present": "the members with an export at every checkpoint (ensemble.present_members)",
            "method": ensemble.METHOD,
            "folds": ensemble.FOLD_POLICY,
            "ridge": spec.ridge,
            "quadratic": False,
        },
        "variables": {
            "names": list(spec.variables),
            "board": "the decision board at the checkpoint: the runners with a finite ln_q_proj, "
            "q = exp(ln_q_proj) normalised among them; the final price never read",
            "fav_share": "max q",
            "entropy_norm": "-sum q ln q / ln n, n the priced runners",
            "top2_gap": "the largest q less the second largest",
            "transform": "none (raw, fixed); no cut-off, no sweep",
        },
        "entry": "each variable a continuous MetaSpec.segment_cols column of the offset C4 "
        "meta-model: alpha_k(z) = alpha_k0 + alpha_kz z per member (and the era interaction when "
        "a fold's training rows hold both eras), fitted per fold at ln_q_final, predicted at "
        "ln_q_proj",
        "controls": {
            "names": list(CONTROLS),
            "definition": "per race on the same board: the runner's rank by q (1 the favourite), "
            "-ln q, the priced runners",
            "effect": "params adjusted_effect / unadjusted_effect: per member the "
            "<member>:<variable> coef, se and t of one fit at T-6 on the scored rows, with and "
            "without each member's interaction with the controls (descriptive)",
        },
        "placebo": "the variable permuted across the races of the same checkpoint and field band "
        f"(race_types field_band {band}), numpy default_rng(seed), races in sorted order",
        "rule": {
            "watch": "T-11 p / q_proj >= k_w, k_w per stack fold the k of k_grid with the best "
            "mean return over the earlier folds' watched bets (at least n_min; no bet without)",
            "confirm": f"Win 100 yen at T-6 when m = ln_q_proj(T-6) - ln_q_proj(T-11) > "
            f"{spec.move_c:g}",
            "races": "the races every policy predicts at both checkpoints (common eligible set); "
            "each policy's own availability reported",
        },
        "selector": "per stack fold the policy among the incumbent and the candidates with the "
        "best mean return over the earlier folds' bets (at least n_min), else the incumbent",
        "c4": "one stack with every variable as a segment column at once",
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "move_c": spec.move_c,
        "bets": f"Win {int(mining.STAKE)} yen settled at win_dividend, a late scratch refunded, "
        f"capped at the {day_cap.CAP_YEN} yen race day before settlement (decided at T-6, a "
        "day's tickets by the T-6 ratio)",
        "report": "meeting bootstrap; return by year and by fold; payout concentration (top "
        f"{TOP_WINNERS} winners' share, the return without them a sensitivity); gain over the "
        "incumbent per 100 yen paired by meeting",
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "members_written": f"features/japan/members/{stack.stack}{flat}{STEM}_<variable|c4>-t<k>"
        ".parquet, the candidates' and the c4's out-of-fold p with their stack fold",
        "selection": "predicted_final@T-6",
        "holdout": "is_holdout_day days are dropped before any read; LockedHoldout never opened",
        "flat_only": spec.flat_only,
        "variants": {"run": run, "exploratory": 0, "searched": run},
        "leaderboard": f"one Win row per variant '{spec.family_id}/<variant>', withheld (D21)",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: BoardShapeSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: BoardShapeSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan board-shape "
            "freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the policies


@dataclass(frozen=True)
class _Policy:
    name: str  # the variant
    rule: str
    variable: str | None
    columns: tuple[str, ...]  # the segment columns of its fit


SELECTOR = _Policy("selector@T-6", "selector", None, ())


def _policies(spec: BoardShapeSpec) -> list[_Policy]:
    out = [_Policy("incumbent@T-6", "incumbent", None, ())]
    out += [_Policy(f"candidate@T-6|{v}", "candidate", v, (v,)) for v in spec.variables]
    out += [_Policy(f"placebo@T-6|{v}", "placebo", v, (v,)) for v in spec.variables]
    return out + [_Policy("c4@T-6", "c4", None, spec.variables)]


_BASE = ("race_id", "horse_id", "meeting_id", "race_date", "checkpoint", "ln_q_proj", "won")
_BASE += ("win_dividend", mining.STARTER)


def _effect(rows, members, variable, ridge, adjusted) -> dict:
    """Per member the `<member>:<variable>` coef, se and t of `fit_candidate` (None if not
    finite), or the error."""
    try:
        fit = fit_candidate(
            rows, members=members, variable=variable, ridge=ridge, adjusted=adjusted
        )
    except Exception as exc:  # descriptive: a failed fit is noted, the run goes on
        return {"error": f"{type(exc).__name__}: {exc}"}
    out = {}
    for m in members:
        coef, se = float(fit.coef[f"{m}:{variable}"]), float(fit.se[f"{m}:{variable}"])
        t = coef / se if se > 0 else math.nan
        out[m] = {
            k: (v if math.isfinite(v) else None) for k, v in (("coef", coef), ("se", se), ("t", t))
        }
    return out


def _fold_names(level) -> np.ndarray:
    names = np.full(len(level.level2.frame), None, dtype=object)
    for fold in level.level2.folds:
        names[np.asarray(fold.test_idx, dtype=int)] = fold.test_start.isoformat()
    return names


def _member_path(spec: BoardShapeSpec, policy: _Policy, cp: int) -> tuple[str, Path]:
    stem = f"{spec.stack.stack}{'_flat' if spec.flat_only else ''}{STEM}_{policy.variable or 'c4'}"
    name = f"{stem}-t{cp}"
    return stem, ensemble._members_dir() / f"{name}.parquet"


def _fit_policies(levels, present, spec):
    """Per checkpoint the base rows (keys, outcomes, spine, member_fold), each policy's
    out-of-fold p, the failed folds, the members written and the effects at T-6."""
    policies = _policies(spec)
    base, p, failed, written, effects = {}, {x.name: {} for x in policies}, {}, {}, {}
    members = list(present.members)
    for level in levels:
        cp = level.checkpoint
        data = ensemble._stems(level.level2, present, cp)
        features = shape_features(data[["race_id", "checkpoint", "ln_q_proj"]])
        index = features.set_index("race_id")
        race = data["race_id"].astype(str)
        real = {v: race.map(index[v]).to_numpy(dtype=float) for v in spec.variables}
        fake = {
            v: race.map(
                permute_within_field_band(features, variable=v, seed=spec.seed).set_index(
                    "race_id"
                )[v]
            ).to_numpy(dtype=float)
            for v in spec.variables
        }
        for v in spec.variables:
            data[v] = real[v]
        scored = np.flatnonzero(pd.notna(_fold_names(level)))
        for policy in policies:
            if policy.rule == "placebo":
                data[policy.variable] = fake[policy.variable]
            pp, notes = _oof(data, level.level2.folds, members, spec.ridge, policy.columns)
            p[policy.name][cp] = pp
            failed[(policy.name, cp)] = notes
            # protocol 2 (#1141): the fits read no selection, so its p are v1's members on disk
            if policy.rule in ("candidate", "c4") and spec.protocol == 1:
                stem, path = _member_path(spec, policy, cp)
                export = ensemble._export(data, pp, level, stem)
                written[path.stem] = ensemble.write_export(
                    export, path, family_id=spec.family_id, flat_only=spec.flat_only
                )
            if cp == CONFIRM and policy.rule in ("candidate", "placebo"):
                rows = data.iloc[scored]
                effects[policy.name] = {
                    "controls": list(CONTROLS),
                    "adjusted": _effect(rows, members, policy.variable, spec.ridge, True),
                    "unadjusted": _effect(rows, members, policy.variable, spec.ridge, False),
                }
            if policy.rule == "placebo":
                data[policy.variable] = real[policy.variable]
        # the day cap's order and the decision board's Win price (#1148), when carried
        spine = [c for c in (*day_cap.SPINE, wc.WIN_ODDS) if c in data.columns]
        base[cp] = data[[*_BASE, *spine]].assign(member_fold=_fold_names(level))
        del data
    return base, p, failed, written, effects


# --------------------------------------------------------------------------- the rule


def _races(base: dict, p: dict) -> tuple[set[str], dict[str, int]]:
    """The common eligible races (every policy's p at both checkpoints) and each policy's own."""
    own = {}
    for name, by_cp in p.items():
        sets = [
            set(base[cp]["race_id"].astype(str).to_numpy()[np.isfinite(by_cp[cp])]) for cp in base
        ]
        own[name] = set.intersection(*sets) if sets else set()
    common = set.intersection(*own.values()) if own else set()
    return common, {name: len(races) for name, races in own.items()}


def _policy_rows(base, ps: dict[str, dict], races) -> pd.DataFrame:
    """The base rows at T-11 and T-6 of `races`, each policy's p (checkpoint -> per base row) as
    its column of `ps`."""
    parts = []
    for cp in wc.CHECKPOINTS:
        rows = base[cp]
        keep = rows["race_id"].astype(str).isin(races).to_numpy()
        parts.append(rows.loc[keep].assign(**{c: by_cp[cp][keep] for c, by_cp in ps.items()}))
    return pd.concat(parts, ignore_index=True)


def _policy_bets(base, p_by_cp, races, spec, train_ends=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """#1045's watch and confirm on the policy's p over `races`: the uncapped bets and the
    walk-forward k_w picks (with `train_ends`, #1141, each fold's under its embargo)."""
    return _watch_bets(_policy_rows(base, {"p": p_by_cp}, races), spec, train_ends)


def _watch_bets(rows, spec, train_ends=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`_policy_bets` on the policy's rows (its p at T-11 and T-6): the k_w picked here."""
    picks = wc.walk_forward_k(
        rows.loc[rows["checkpoint"].to_numpy() == WATCH],
        ks=spec.k_grid,
        n_min=spec.n_min,
        objective="mean",
        n_boot=spec.n_boot,
        seed=spec.seed,
        train_ends=train_ends,
    )
    both = wc._paired(rows)
    k_w = wc._fold_k(both["member_fold"], picks)
    confirmed = both.loc[wc._confirmed(both, k_w, spec.move_c, False)]
    return wc._bets(confirmed, spec.stake_yen), picks


def _placebo_null(base, p, common, spec, ends) -> dict | str:
    """#1148: the placebo_full null of every Win policy (the incumbent, the candidates, the c4 and
    the selector): per seed one `watch_confirm.placebo_full` permutation of the common races'
    runners moves every policy's residual at T-11 and T-6, each policy's k_w is picked anew on
    its permuted rows and the selector's policy per fold anew on their bets, settled uncapped
    (`nulls.placebo_full_runs`); its whole failure as a text."""
    names = [x.name for x in _policies(spec) if x.rule != "placebo"]
    contenders = [x.name for x in _policies(spec) if x.rule in ("incumbent", "candidate")]
    columns = {name: f"_p{i}" for i, name in enumerate(names)}
    rows = _policy_rows(base, {columns[name]: p[name] for name in names}, common)

    def policies(fake: pd.DataFrame):
        bets = {}
        for name in names:
            bets[name] = nulls.attempt(
                lambda name=name: _watch_bets(fake.assign(p=fake[columns[name]]), spec, ends)[0]
            )
            yield name, bets[name]
        if any(isinstance(bets[name], Exception) for name in contenders):
            yield SELECTOR.name, ValueError("a contender of the selector failed on this seed")
            return
        yield (
            SELECTOR.name,
            nulls.attempt(lambda: _selector(bets, contenders, spec, train_ends=ends)[0]),
        )

    try:
        return nulls.placebo_full_runs(
            rows, policies, seeds=spec.null_seeds, columns=tuple(columns.values())
        )
    except Exception as exc:  # every Win policy records it
        return f"{type(exc).__name__}: {exc}"


def level_train_ends(levels) -> dict[str, date]:
    """#1141: each stack fold's label -> its `Fold.train_end` over the levels (T-11 and T-6),
    the earlier where they differ."""
    out: dict[str, date] = {}
    for level in levels:
        for fold in level.level2.folds:
            label = fold.test_start.isoformat()
            out[label] = min(out.get(label, fold.train_end), fold.train_end)
    return out


def _selector(
    bets: dict[str, pd.DataFrame], names: Sequence[str], spec, *, train_ends=None
) -> tuple[pd.DataFrame, dict]:
    """Per fold the policy of `names` with the best mean return per 100 yen over the earlier
    folds' bets (at least n_min of them; the first of `names`, the incumbent, otherwise); with
    `train_ends` (#1141) only the bets on race days at or before the fold's train_end."""
    folds = sorted({str(f) for n in names for f in bets[n]["member_fold"].dropna()})
    picks, parts = {}, []
    for fold in folds:
        best, best_ret = names[0], -math.inf
        for name in names:
            b = bets[name]
            labels = b["member_fold"].astype(str).to_numpy(dtype=object)
            days = wc.race_days(b["race_date"]) if train_ends is not None else None
            earlier = b.loc[wc.readable(labels, days, fold, train_ends)]
            if len(earlier) >= spec.n_min:
                ret = mining.per_100(earlier)
                if math.isfinite(ret) and ret > best_ret:
                    best, best_ret = name, ret
        picks[fold] = best
        b = bets[best]
        parts.append(b.loc[b["member_fold"].astype(str).to_numpy() == fold])
    columns = bets[names[0]].columns
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    return out, picks


# --------------------------------------------------------------------------- scoring


def _by(kept: pd.DataFrame, labels: np.ndarray) -> dict[str, dict]:
    out = {}
    for label in sorted(set(labels)):
        sub = kept.loc[labels == label]
        out[str(label)] = {"n_bets": len(sub), "return_per_100": _num(mining.per_100(sub))}
    return out


def _concentration(kept: pd.DataFrame, stake: float = mining.STAKE) -> dict:
    paid = np.sort(kept["payout"].to_numpy(dtype=float))[::-1] if len(kept) else np.array([])
    total, top = float(paid.sum()), float(paid[:TOP_WINNERS].sum())
    rest = len(kept) - min(TOP_WINNERS, len(kept))
    return {
        "top_winners": TOP_WINNERS,
        "top_share": _num(top / total) if total > 0 else None,
        "return_per_100_without_top": _num(100.0 * (total - top) / (stake * rest))
        if rest
        else None,
    }


def _num(value) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _opt(value) -> float | None:
    return None if value is None else _num(value)


@dataclass
class _Scored:
    policy: _Policy
    summary: dict
    params: dict
    kept: pd.DataFrame
    gain: Gain = field(default_factory=lambda: Gain(None, None, None))
    error: str = ""


def _score(policy, bets, spec, level, ledger, params, pool=None) -> _Scored:
    """Settle one variant; protocol 2 (#1148): every bet scored and in the ledger, the capped
    figures descriptive (one the cap cannot order fails no variant, `nulls.descriptive_cap`), and
    with `pool` (the common races' T-6 runners) a Win policy's odds-matched null."""
    p2 = spec.protocol == 2
    try:
        capped = (nulls.descriptive_cap if p2 else day_cap.cap_bets)(
            bets,
            checkpoint=CONFIRM,
            ratio=bets["ratio_6"].to_numpy(float),
            cap_yen=spec.day_cap_yen,
        )
        if p2:
            kept = bets.reset_index(drop=True)
            summary = nulls.uncapped_summary(
                bets, capped, n_boot=spec.n_boot, level=level, seed=spec.seed
            )
            if pool is not None and policy.rule != "placebo":
                own = float(summary["return_per_100"])
                null = pool.entry(kept, seeds=spec.null_seeds, own=own)
                params = params | {"nulls": {"odds_matched": null}}
        else:
            kept = capped.bets.reset_index(drop=True)
            summary = wc._settle(kept, n_boot=spec.n_boot, level=level, seed=spec.seed)
            summary |= mining.cap_figures(bets, capped)
    except Exception as exc:  # a variant that cannot be settled is a failed record
        summary = dict(mining._NO_BET) | mining.NO_CAP | (nulls.NO_P2 if p2 else {})
        empty = pd.DataFrame(columns=["meeting_id", "stake", "payout"])
        return _Scored(policy, summary, params, empty, error=f"{type(exc).__name__}: {exc}")
    years = np.array([mining._as_day(d).year for d in kept["race_date"]], dtype=int)
    params = params | {
        "by_year": _by(kept, years),
        "by_fold": _by(kept, kept["member_fold"].astype(str).to_numpy(dtype=object)),
        "concentration": _concentration(kept, spec.stake_yen),
    }
    ledger.add(f"{spec.family_id}/{policy.name}", kept, CONFIRM, placebo=policy.rule == "placebo")
    return _Scored(policy, summary, params, kept)


def _gain(variant: pd.DataFrame, incumbent: pd.DataFrame, spec, level) -> Gain:
    """The variant's return per 100 yen less the incumbent's, paired by meeting (the union of
    both sides' meetings)."""
    sums = {}
    for side, bets in (("i", incumbent), ("v", variant)):
        if len(bets):
            sums[side] = bets.groupby(bets["meeting_id"].astype(str))[["stake", "payout"]].sum()
    if not sums:
        return Gain(None, None, None)
    meetings = sorted(set().union(*(s.index for s in sums.values())))
    get = {k: s.reindex(meetings, fill_value=0.0) for k, s in sums.items()}
    zero = pd.DataFrame(0.0, index=meetings, columns=["stake", "payout"])
    i, v = get.get("i", zero), get.get("v", zero)
    rows = zip(meetings, i["stake"], i["payout"], v["stake"], v["payout"], strict=True)
    return paired_gain(rows, seed=spec.seed, n_boot=spec.n_boot, level=level)


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class ShapeResult:
    """One row per variant (`table`), the members written, the report, the ledger, the stack's
    missing members and the run's counts."""

    table: pd.DataFrame
    members: dict[str, Path]
    report: Path
    ledger: Path
    missing: dict[str, str]
    counts: dict[str, int]


def run(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: BoardShapeSpec,
    registry: Registry,
    out_dir: Path | str,
) -> ShapeResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    if spec.flat_only and "surface" not in frame.columns:
        raise ValueError("flat_only needs the frame's surface column; it has none")
    ledger = wc._Ledger(
        paths.reports_dir() / "ledgers" / f"{spec.family_id}-{spec_hash[:12]}.parquet",
        spec.family_id,
    )
    try:
        return _run(member_files, frame, spec, registry, out_dir, spec_hash, ledger)
    except Exception as exc:
        ledger.discard()
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _run(member_files, frame, spec, registry, out_dir, spec_hash, ledger) -> ShapeResult:
    wc.check_win_odds(spec, frame)
    dev, held = wc._development(frame)
    dev, n_jumps = ensemble._flat(dev, spec.flat_only)
    present, missing, levels = wc._prepare(member_files, dev, spec.stack)
    del dev
    base, p, failed, written, effects = _fit_policies(levels, present, spec)
    common, available = _races(base, p)
    level = mining._ci_level()
    policies = _policies(spec)
    ends = level_train_ends(levels) if spec.protocol == 2 else None  # #1141
    bets, picks = {}, {}
    for policy in policies:
        bets[policy.name], picks[policy.name] = _policy_bets(
            base, p[policy.name], common, spec, ends
        )
    contenders = [x.name for x in policies if x.rule in ("incumbent", "candidate")]
    selector = SELECTOR
    bets[selector.name], chosen = _selector(bets, contenders, spec, train_ends=ends)
    pool, runs = None, None
    if spec.protocol == 2:  # #1148: the common races' T-6 runners, and the placebo_full null
        t6 = base[CONFIRM]
        pool = nulls.OddsPool(
            t6.loc[t6["race_id"].astype(str).isin(common).to_numpy()], spec.odds_edges
        )
        runs = _placebo_null(base, p, common, spec, ends)

    scored = []
    for policy in [*policies, selector]:
        params = {
            "description": _describe(policy, spec),
            "races_available": available.get(policy.name, len(common)),
            "races_common": len(common),
            "failed_folds": sum(len(failed.get((policy.name, cp), [])) for cp in wc.CHECKPOINTS),
        }
        if policy.variable is not None:
            params["variable"] = policy.variable
        if policy.name in picks:
            params["k_w_picks"] = wc._picks_param(picks[policy.name])
        if policy.rule == "selector":
            params["picks"] = chosen
        if policy.name in effects:
            params["adjusted_effect"] = effects[policy.name]["adjusted"]
            params["unadjusted_effect"] = effects[policy.name]["unadjusted"]
            params["controls"] = list(CONTROLS)
        scored.append(_score(policy, bets[policy.name], spec, level, ledger, params, pool))
    if runs is not None:
        for s in scored:
            if s.error or s.policy.rule == "placebo":
                continue
            own = {s.policy.name: (int(s.summary["n_bets"]), float(s.summary["return_per_100"]))}
            entry = nulls.placebo_entries(runs, own, spec.null_seeds)[s.policy.name]
            s.params["nulls"] = {"placebo_full": entry} | s.params.get("nulls", {})
    incumbent = scored[0].kept
    for s in scored[1:]:
        if not s.error:
            s.gain = _gain(s.kept, incumbent, spec, level)

    sha = mining._commit()
    sources = wc._sources(present)
    records = [_record(s, spec, spec_hash, sources, sha, level) for s in scored]
    ids = mining._append_all(registry, ensemble.noting_jumps(records, n_jumps))
    path = ledger.close()
    table = _table(scored)
    counts = {
        "holdout days dropped": held,
        **({} if n_jumps is None else {"jump races dropped (flat only)": n_jumps}),
        "members stacked": len(present.members),
        "members missing": len(missing),
        "common races": len(common),
        "members written": len(written),
        "variants": len(scored),
        "variants failed": int((table["status"] == "failed").sum()),
        "records": len(ids),
        "ledger rows": ledger.rows,
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, spec_hash, present, missing, levels, scored, table, counts, path),
        sources=sources,
    )
    return ShapeResult(table, written, report, path, missing, counts)


def _describe(policy: _Policy, spec: BoardShapeSpec) -> str:
    rule = (
        f"watch at T-11 p / q_proj >= the walk-forward k_w, Win ¥100 at T-6 when ln q_proj rose "
        f"by more than {spec.move_c:g} from T-11"
    )
    stack = f"{spec.stack.stack} (ridge {spec.ridge:g})"
    return {
        "incumbent": f"{stack}: {rule}",
        "candidate": f"{stack} with each member's weight linear in the decision board's "
        f"{policy.variable}: {rule}",
        "placebo": f"placebo: {stack} with {policy.variable} permuted within field-size band: "
        f"{rule}",
        "selector": f"per fold the best of the incumbent and the candidates on the earlier folds' "
        f"return: {rule}",
        "c4": f"{stack} with each member's weight linear in {', '.join(spec.variables)}: {rule}",
    }[policy.rule]


def _record(s: _Scored, spec, spec_hash, sources, sha, level) -> RunRecord:
    n = int(s.summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if n > 0 and math.isfinite(float(s.summary["return_per_100"])):
        metrics += [
            FoldMetric(
                FOLD,
                "return_per_100",
                float(s.summary["return_per_100"]),
                _num(s.summary["ci_lo"]),
                _num(s.summary["ci_hi"]),
                n,
            ),
            FoldMetric(FOLD, "n_meetings", float(s.summary["n_meetings"]), None, None, n),
            FoldMetric(FOLD, "n_refunds", float(s.summary["n_refunds"]), None, None, n),
        ]
    if s.gain.gain is not None and math.isfinite(s.gain.gain):
        metrics.append(
            FoldMetric(
                FOLD, "gain_vs_incumbent_per_100", s.gain.gain, _opt(s.gain.lo), _opt(s.gain.hi), n
            )
        )
    params = (
        {
            "rule": s.policy.rule,
            "checkpoint": CONFIRM,
            "kind": RULES[s.policy.rule],
            "selection": f"predicted_final@T-{CONFIRM}",
            "pool": mining.POOL,
            "stake_yen": int(spec.stake_yen),
            "ci_level": level,
            "stack": spec.stack.stack,
            "ridge": spec.ridge,
            "c": spec.move_c,
            "exploratory_variants": 0,
            "spec_hash": spec_hash,
        }
        | s.params
        | wc.cap_params(spec, s.summary, cap_yen=spec.day_cap_yen)
    )
    params["description"] = wc.stake_text(params["description"], spec.stake_yen)
    if spec.protocol == 2:
        params["protocol"] = 2
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=s.policy.name,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=sources,
        fold_scheme=FOLD_SCHEME,
        components={
            "harness": "research/board_shape.py",
            "rule": "research/watch_confirm.py",
            "stack": "research/ensemble.py",
            "model": "models/meta.py",
        },
        params=params,
        metrics=tuple(metrics),
        status="failed" if s.error else "scored",
        notes=nulls.record_notes(s.summary, s.error),
    )


def _failed(registry: Registry, spec: BoardShapeSpec, spec_hash: str, error: str) -> None:
    """One failed record for a run that broke after the freeze check."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    registry.append(
        RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant="run",
            ticket=spec.ticket,
            git_sha=mining._commit(),
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=wc._sources(spec.stack),
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/board_shape.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def _table(scored: Sequence[_Scored]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variant": s.policy.name,
                "rule": s.policy.rule,
                "status": "failed" if s.error else "scored",
                **s.summary,
                "gain": s.gain.gain,
                "gain_lo": s.gain.lo,
                "gain_hi": s.gain.hi,
                "races_available": s.params.get("races_available"),
                "error": s.error,
            }
            for s in scored
        ]
    )


# --------------------------------------------------------------------------- the report

_fmt = mining._fmt


def _report(spec, spec_hash, present, missing, levels, scored, table, counts, ledger) -> str:
    stack = spec.stack
    lines = [
        f"# Board shape: {spec.family_id} (#{spec.ticket})",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- stack: {stack.family_id} ({stack.stack}, ridge {spec.ridge:g}); members stacked: "
        f"{', '.join(present.members)}",
        *(f"- missing member {stem}: {reason}" for stem, reason in missing.items()),
        f"- spec hash: {spec_hash}; seed {spec.seed}; n_boot {spec.n_boot}",
        *(f"- {name}: {value}" for name, value in counts.items()),
        f"- ledger: {ledger}",
    ]
    for level in levels:
        folds = ", ".join(f"{w.test_start} ({w.years:.2f} seasons)" for w in level.windows)
        lines.append(f"- T-{level.checkpoint} scored folds: {folds}")
    p2 = spec.protocol == 2
    how = (
        f"every bet uncapped (protocol 2, #1148; capped: the {spec.day_cap_yen} yen race-day "
        "cap's return, descriptive)"
        if p2
        else f"capped at {day_cap.CAP_YEN} yen a race day"
    )
    lines += [
        "",
        "## Every variant (common eligible races)",
        "",
        f"Win ¥{int(spec.stake_yen):,} at win_dividend, {how}; one-sided meeting bootstrap "
        "bounds; the gain is the variant less the incumbent per ¥100, paired by meeting.",
        "",
        "| variant | status | own races | bets | meetings | return | lo | hi | "
        f"{'capped' if p2 else 'uncapped'} | gain | lo | hi | top-winner share | return w/o top |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    beside = "return_per_100_capped" if p2 else "return_per_100_uncapped"
    for s, r in zip(scored, table.itertuples(index=False), strict=True):
        c = s.params.get("concentration", {})
        lines.append(
            f"| {r.variant.replace('|', '/')} | {r.status} | {r.races_available} | "
            f"{int(r.n_bets)} | {int(r.n_meetings)} | {_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} | "
            f"{_fmt(r.ci_hi)} | {_fmt(getattr(r, beside))} | {_fmt(r.gain)} | "
            f"{_fmt(r.gain_lo)} | {_fmt(r.gain_hi)} | {_fmt(c.get('top_share'))} | "
            f"{_fmt(c.get('return_per_100_without_top'))} |"
        )
    lines += ["", "## Adjusted effects (T-6, scored rows; coef / t per member)", ""]
    for s in scored:
        if "adjusted_effect" not in s.params:
            continue
        lines.append(f"### {s.policy.name.replace('|', '/')}")
        for kind in ("unadjusted_effect", "adjusted_effect"):
            effect = s.params[kind]
            if "error" in effect:
                lines.append(f"- {kind}: {effect['error']}")
                continue
            cells = ", ".join(
                f"{m} {_fmt(e['coef'])} (t {_fmt(e['t'])})" for m, e in effect.items()
            )
            lines.append(f"- {kind}: {cells}")
        lines.append("")
    lines += ["## Stability by year and fold (return per ¥100, bets)", ""]
    for s in scored:
        for key in ("by_year", "by_fold"):
            cells = ", ".join(
                f"{k}: {_fmt(v['return_per_100'])} ({v['n_bets']})"
                for k, v in s.params.get(key, {}).items()
            )
            lines.append(f"- {s.policy.name.replace('|', '/')} {key}: {cells or '-'}")
    lines += ["", "## Walk-forward picks", ""]
    for s in scored:
        if "k_w_picks" in s.params:
            ks = ", ".join(f"{f}: {_fmt(k)}" for f, k in s.params["k_w_picks"].items())
            lines.append(f"- {s.policy.name.replace('|', '/')} k_w: {ks}")
        if "picks" in s.params:
            chosen = ", ".join(f"{f}: {v.replace('|', '/')}" for f, v in s.params["picks"].items())
            lines.append(f"- selector: {chosen}")
    if p2:  # #1148
        wins = [s for s in scored if not s.error and s.policy.rule != "placebo"]
        lines += nulls.report_lines((s.policy.name, s.summary, s.params.get("nulls")) for s in wins)
    failed = [s for s in scored if s.error]
    if failed:
        lines += ["", "## Failed variants", ""]
        lines += [f"- {s.policy.name.replace('|', '/')}: {s.error}" for s in failed]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the command

board_shape_app = typer.Typer(
    no_args_is_help=True,
    help="#1072: does board shape change where the stack's watch-and-confirm flag is useful.",
)


@board_shape_app.command("freeze")
def freeze_command(protocol: int = wc.PROTOCOL_OPTION) -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    spec = shape_spec(protocol)
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@board_shape_app.command("run")
def run_command(
    end: str = typer.Option(
        "", help="Last race day of the stack's frame (YYYY-MM-DD); default today."
    ),
    protocol: int = wc.PROTOCOL_OPTION,
) -> None:
    """Fit the incumbent, each variable's candidate and placebo and the combined C4 out of fold
    on flat races, score each with #1045's watch and confirm, record one run per variant and
    write the private report and bet ledger; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = shape_spec(protocol)
    try:
        spec_hash = _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    frame, files, _ = ensemble._real_inputs(date.fromisoformat(end) if end else None, v2=True)
    if protocol == 2:  # #1148: the null's board prices, the descriptive cap's spine
        frame = wc.board_odds_or_failed(
            frame, lambda error: _failed(registry, spec, spec_hash, error)
        )
    result = run(
        files,
        frame=frame,
        spec=spec,
        registry=registry,
        out_dir=paths.reports_dir() / "board-shape",
    )
    for stem, reason in result.missing.items():
        typer.echo(f"missing {stem}: {reason}")
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
    typer.echo(f"ledger {result.ledger}")
