"""Scratch and announcement absorption against the flag and the move, pre-registered (#1069;
epic #1022, Astra's test 2 under the epic's shared protocol): the family
`japan-absorption-interactions-v1` on the flat v2 stack (#1065, #1067).

The hypothesis: some profitable confirmations happen when the stack flags a runner whose price has
not fully absorbed a discrete event (a scratch, the body weight, the going). The events are
#829's (`absorption_mining.FEATURES`, from `absorption_features` and `scratch_times`), read at
the decision, T-6, only. r11 = p / exp(ln_q_proj) of the stack's p at T-11 and the move
m = ln_q_proj(T-6) - ln_q_proj(T-11), as #1045's (`watch_confirm._paired`).

`interaction_features(rows, events, *, pack)`: one row per runner on both boards with r11, m and,
per event e of `PACKS[pack]`, e, `e_missing` (1 when e is NaN at T-6 or the runner has no events
row), `e_x_r11`, `e_x_m` (NaN when e is missing: labelled, never filled) and the missing label's
own partners `e_missing_x_r11`, `e_missing_x_m`. `model_columns(pack)` are the partnered columns
only: a race-level event (late_scratch, field_8_to_7, going_change) or its label cancels in a
within-race conditional logit (#829), so it enters only through r11 or m.

`run(member_files, *, frame, events, spec, registry, out_dir)` refuses (`FamilyNotFrozen`) before
it reads anything unless `spec.family_id` is frozen with exactly `family_spec(spec)`; drops the
holdout days (never opening the holdout) and the jump races; fits the stack out of fold at #1045's
frozen point (ridge 100, no quadratic) through `watch_confirm._points`; and settles 2N + 3 = 9
variants, each Win ¥100 at T-6 under the ¥30,000 race-day cap (`betting.day_cap`, #1066):

- `incumbent`: #1045's frozen watch-confirm (r11 >= the fold's walk-forward k_w, mean objective,
  on `k_grid` with `n_min` bets; m > 0.02);
- `pack` x 3: per stack fold, a within-race conditional-logit stage (offset ln p of the stack at
  T-6, the pack's model columns, a missing interaction contributing 0, ridge `stage_ridge`) fitted
  on the earlier folds' starters up to the fold's train_end (its embargo); the bets are the
  incumbent's on the stage's folds whose stage p is at least the stack's (lift >= 0);
- `placebo` x 3: the pack with its events permuted jointly across runners within comparable board
  states (the stack fold x the r11 band x the m band), then the same stage and gate;
- `selector`: per fold, the pack with the best return per ¥100 over the earlier folds' bets (up
  to the fold's train_end) among those with at least `n_min`; no bet without one;
- `c4`: one combined stage over the three packs' out-of-fold log-lifts (the C4 offset form), fitted
  like a pack on the earlier folds where every pack is scored, and the same gate.

Every candidate is paired with the incumbent on the common races (the races the incumbent bet in
the folds the candidate is scored on; the rest are its abstentions), one meeting bootstrap for
both sides (`member_filter.paired_gain`): `gain_per_100`, the incremental value over the stack
with the existing absorption member. One licensed record per variant, the private report through
`write_report`, the bet ledger under `reports/ledgers/` and each pack's out-of-fold stage p as a
member `absorption_ix_<pack>_v1-t6` under `features/japan/members/`. `leaderboard_backfill` reads
the records as #1045's. `horsetrack japan absorption-interactions freeze|run`. Nothing here
places or sizes a bet.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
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
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.research import absorption_mining as am
from horsetrack.countries.japan.research import ensemble, mining
from horsetrack.countries.japan.research import watch_confirm as wc

COUNTRY = "japan"
TICKET = 1069
FAMILY = "japan-absorption-interactions-v1"
WATCH, DECISION = wc.WATCH, wc.CONFIRM
PACKS = {
    "scratch": ("late_scratch", "win_scratch_absorbed", "field_8_to_7"),
    "weight_going": ("win_weight_move", "going_change"),
    "both": tuple(am.FEATURES),
}
PARTNERS = ("r11", "m")
INCUMBENT_POINT = (100.0, False)  # #1045's frozen point (the shared protocol)
CONFIRM_C = 0.02
STAGE_RIDGE = 1.0
R11_EDGES = (1.0, 1.1, 1.2)
M_EDGES = (0.0, 0.02)
KINDS = {
    "incumbent": "rule",
    "pack": "rule",
    "placebo": "comparator",
    "selector": "rule",
    "c4": "rule",
}
MEMBER = "absorption_ix_{pack}_v1"
# the incumbent's rule was chosen after #1045's run and exploratory reads: counted as searched
INHERITED = wc.rule_variants(wc.watch_spec()) + wc.EXPLORED
RUN_VARIANTS = 2 * len(PACKS) + 3
HYPOTHESIS = (
    "among the v2 stack's confirmed T-11 flags, a runner whose price has not absorbed a scratch, "
    "the body weight or the going returns more at the final dividend: a within-race stage on the "
    "events interacted with r11 and the move, fitted on earlier folds, keeps confirmations that "
    "return more than the incumbent's on the same races, beyond its matched placebo; the null, "
    "the starting point: the interactions add nothing over the stack with board_absorption_v1"
)


class FamilyNotFrozen(ValueError):
    """The family is not frozen with exactly `family_spec(spec)`: nothing was read."""


# --------------------------------------------------------------------------- the features


def model_columns(pack: str) -> tuple[str, ...]:
    """The columns the pack's stage fits: each event and its missing label times r11 and m."""
    return tuple(
        f"{e}{label}_x_{p}" for e in PACKS[pack] for label in ("", "_missing") for p in PARTNERS
    )


def _decision_events(events: pd.DataFrame, keys: pd.DataFrame, names: Sequence[str]):
    """The events at T-6 on `keys`' runners (race_id, horse_id), in their order; NaN for a
    runner without an events row. A runner twice at T-6 is a ValueError."""
    at = events.loc[events["checkpoint"].to_numpy() == DECISION]
    table = pd.DataFrame(
        {
            "race_id": at["race_id"].astype(str).to_numpy(dtype=object),
            "horse_id": at["horse_id"].astype(str).to_numpy(dtype=object),
            **{e: pd.to_numeric(at[e], errors="coerce").to_numpy(dtype=float) for e in names},
        }
    )
    if table.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("the events hold a runner twice at T-6")
    left = pd.DataFrame(
        {c: keys[c].astype(str).to_numpy(dtype=object) for c in ("race_id", "horse_id")}
    )
    out = left.merge(table, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    return out.loc[:, list(names)].reset_index(drop=True)


def _interactions(base: pd.DataFrame, values: pd.DataFrame, pack: str) -> pd.DataFrame:
    """`base` (race_id, horse_id, r11, m) with each event of the pack, its label and partners."""
    out = {c: base[c].to_numpy() for c in ("race_id", "horse_id")}
    partner = {p: base[p].to_numpy(dtype=float) for p in PARTNERS}
    out |= partner
    for e in PACKS[pack]:
        v = values[e].to_numpy(dtype=float)
        missing = ~np.isfinite(v)
        v = np.where(missing, np.nan, v)
        out[e] = v
        out[f"{e}_missing"] = missing.astype(np.int64)
        for p in PARTNERS:
            out[f"{e}_x_{p}"] = v * partner[p]
            out[f"{e}_missing_x_{p}"] = missing * partner[p]
    return pd.DataFrame(out)


def _base(both: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": both["race_id"].to_numpy(),
            "horse_id": both["horse_id"].to_numpy(),
            "r11": both["ratio_11"].to_numpy(dtype=float),
            "m": both["m"].to_numpy(dtype=float),
        }
    )


def interaction_features(rows: pd.DataFrame, events: pd.DataFrame, *, pack: str) -> pd.DataFrame:
    """One row per runner of `rows` on both boards (module docstring); reads p and ln_q_proj at
    T-11 and T-6 and the events at T-6 only."""
    if pack not in PACKS:
        raise ValueError(f"no pack {pack!r}; the packs are {list(PACKS)}")
    base = _base(wc._paired(rows))
    return _interactions(base, _decision_events(events, base, PACKS[pack]), pack)


# --------------------------------------------------------------------------- the spec


@dataclass(frozen=True, kw_only=True)
class InteractionSpec:
    """The family's pre-registered choices (module docstring)."""

    family_id: str = FAMILY
    ticket: int = TICKET
    stack: ensemble.EnsembleSpec = field(
        default_factory=lambda: ensemble.flat_family(ensemble.ensemble_spec(**ensemble.V2))
    )
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    stage_ridge: float = STAGE_RIDGE
    r11_edges: tuple[float, ...] = R11_EDGES
    m_edges: tuple[float, ...] = M_EDGES
    n_boot: int = 1000
    seed: int = TICKET

    def __post_init__(self) -> None:
        ks = tuple(float(k) for k in self.k_grid)
        if not ks or len(set(ks)) != len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
            raise ValueError(f"k_grid must be distinct positive numbers, got {self.k_grid}")
        object.__setattr__(self, "k_grid", ks)
        for name in ("r11_edges", "m_edges"):
            edges = tuple(float(v) for v in getattr(self, name))
            if not all(math.isfinite(v) for v in edges) or list(edges) != sorted(set(edges)):
                raise ValueError(f"{name} must be increasing finite numbers, got {edges}")
            object.__setattr__(self, name, edges)
        if not (math.isfinite(self.stage_ridge) and self.stage_ridge > 0):
            raise ValueError(f"stage_ridge must be positive, got {self.stage_ridge!r}")
        for name in ("n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not {WATCH, DECISION} <= set(self.stack.checkpoints):
            raise ValueError(f"the stack must hold T-11 and T-6, got {self.stack.checkpoints}")
        if am.MEMBER not in self.stack.members:
            raise ValueError(f"the incumbent's stack must hold {am.MEMBER}")


def interaction_spec(**overrides) -> InteractionSpec:
    """The family's default spec; `overrides` replace its fields."""
    return InteractionSpec(**overrides)


def family_spec(spec: InteractionSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    stack = spec.stack
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "protocol": "epic #1022's shared protocol (Astra, 2026-12-01)",
        "stack": {
            "family_id": stack.family_id,
            "member": stack.stack,
            "spec_hash": _spec_hash(ensemble.spec_body(stack, flat_only=True)),
            "members": list(stack.members),
            "present": "the members with an export at every checkpoint "
            "(ensemble.present_members); a missing one is in the report",
            "point": {"ridge": INCUMBENT_POINT[0], "quadratic": INCUMBENT_POINT[1]},
            "method": ensemble.METHOD,
            "folds": ensemble.FOLD_POLICY,
        },
        "flat_only": True,
        "checkpoints": {"watch": WATCH, "decision": DECISION},
        "r11": "p / exp(ln_q_proj) of the stack's out-of-fold p at T-11",
        "move": "m = ln_q_proj(T-6) - ln_q_proj(T-11), on the runners on both boards",
        "events": {
            "source": "absorption_mining.absorption_features at T-6 (#829) on the capture panel "
            "and scratch_times, the going from the frame's card_going",
            "names": list(am.FEATURES),
            "race_level": ["late_scratch", "field_8_to_7", "going_change"],
        },
        "packs": {name: list(events) for name, events in PACKS.items()},
        "features": "per event e: e_x_r11 = e * r11, e_x_m = e * m (NaN when e is missing: NaN at "
        "T-6 or no events row), e_missing (1/0) and its partners e_missing_x_r11, e_missing_x_m; "
        "no raw event or label is fitted (a race-level value cancels within the race)",
        "stage": {
            "model": "conditional logit within each race, u = ln p_stack(T-6) + X b, X the pack's "
            "model columns with a missing interaction at 0 (its label's partners carry it)",
            "ridge": spec.stage_ridge,
            "fit": "per stack fold (member_fold, ISO order) on the earlier folds' starters on "
            "both boards with race_date <= the fold's train_end (the 7-day embargo), at won",
            "predict": "the fold's runners on both boards; lift = ln p_stage - ln p_stack, both "
            "normalised over the same runners; the first fold has no stage",
        },
        "rules": {
            "incumbent": f"#1045's watch-confirm: watched at T-11 when r11 >= the fold's k_w, "
            f"k_w = watch_confirm.walk_forward_k (objective mean) on k_grid with at least n_min "
            f"bets, Win at T-6 when m > {CONFIRM_C:g}",
            "pack": "the incumbent's bets in the folds the pack's stage predicts with lift >= 0",
            "placebo": "the pack with its events permuted jointly across runners within each "
            "stack fold x r11 band (r11_edges) x m band (m_edges), numpy default_rng(seed), the "
            "runners in (stratum, race_id, horse_id) order; the interactions recomputed with the "
            "runner's own r11 and m; the same stage and gate",
            "selector": "per fold, the pack with the best return per 100 yen over its bets "
            "before the fold (race_date <= the fold's train_end) among those with at least n_min "
            "of them, ties to the packs' order; its bets in the fold; none without one",
            "c4": "one combined stage, u = ln p_stack(T-6) + sum_j a_j lift_j over the three "
            "packs' out-of-fold lifts (the C4 offset form), ridge stage_ridge, fitted like a pack "
            "on the earlier folds where every pack is scored; the gate lift >= 0",
        },
        "comparison": "each candidate less the incumbent on the common races (the races the "
        "incumbent bet in the folds the candidate is scored on; the others its abstentions), "
        "uncapped, per 100 yen, one meeting bootstrap for both sides (member_filter.paired_gain): "
        "gain_per_100",
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "r11_edges": list(spec.r11_edges),
        "m_edges": list(spec.m_edges),
        "bets": f"Win {int(wc.STAKE)} yen at T-6 settled at win_dividend (a late scratch a "
        f"refund), capped at the {day_cap.CAP_YEN} yen race day before settlement, a race's "
        "tickets by the T-6 ratio",
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "members": f"each pack's out-of-fold stage p, {MEMBER}-t6 under features/japan/members/, "
        "member_fold the stack fold, member_train_end its train_end",
        "ledger": f"every bet, columns {list(wc.LEDGER_COLUMNS)}, at "
        "reports/ledgers/<family_id>-<spec_hash[:12]>.parquet under the data directory",
        "report": "the variants, by fold and year, payout concentration (the top 5 winners' share "
        "and the return without them, a sensitivity) and the stage coefficients, private",
        "holdout": "is_holdout_day days are dropped before any read; LockedHoldout never opened",
        "selection": "predicted_final@T-6",
        "variants": {
            "run": RUN_VARIANTS,
            "inherited": INHERITED,
            "searched": RUN_VARIANTS + INHERITED,
        },
        "leaderboard": f"one Win row per variant '{spec.family_id}/<variant>', withheld (D21); "
        "one descriptive row per pairing with the incumbent",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: InteractionSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: InteractionSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan "
            "absorption-interactions freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the stages


def _log_softmax(u: np.ndarray, race: np.ndarray) -> np.ndarray:
    return mining._log_softmax(u, race) if len(u) else u


@dataclass(frozen=True)
class _Board:
    """The paired runners with what the stages read: race codes, fold codes, days, ln p6."""

    both: pd.DataFrame
    race: np.ndarray
    fold: np.ndarray  # code into `folds`
    folds: list[str]
    days: np.ndarray  # datetime64[ns]
    train_end: dict[str, np.datetime64]
    ln_p6: np.ndarray  # the stack's T-6 p, log-normalised over the race's runners on both boards
    paid: np.ndarray  # return per 100 yen of a bet on the row

    def earlier(self, f: int) -> np.ndarray:
        return (self.fold < f) & (self.days <= self.train_end[self.folds[f]])


def _stage(board: _Board, X: np.ndarray, ridge: float) -> tuple[np.ndarray, dict, list[str]]:
    """Per fold, the within-race stage fitted on the earlier folds' starters (finite X) and its
    lift on the fold's rows (NaN where unfitted or X is not finite); its coefficients and
    failures per fold."""
    lift = np.full(len(X), np.nan)
    ok = np.isfinite(X).all(axis=1)
    starter = mining.starters(board.both)
    won = board.both["won"].to_numpy(dtype=bool)
    coefs, failed = {}, []
    for f, name in enumerate(board.folds):
        train = board.earlier(f) & ok & starter
        test = (board.fold == f) & ok
        if not train.any() or not test.any():
            continue
        try:
            fit = fit_conditional_logit(
                X[train], board.race[train], won[train], offset=board.ln_p6[train], ridge=ridge
            )
        except Exception as exc:  # a fold that cannot fit predicts nothing; the run goes on
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        coefs[name] = [float(c) for c in fit.coef]
        race = board.race[test]
        base = board.ln_p6[test]
        lift[test] = _log_softmax(base + X[test] @ fit.coef, race) - _log_softmax(base, race)
    return lift, coefs, failed


def _strata_permutation(board: _Board, spec: InteractionSpec) -> np.ndarray:
    """Row i takes the events of row out[i]: one permutation within each stack fold x r11 band x
    m band, the rows in (stratum, race_id, horse_id) order, numpy default_rng(seed)."""
    both = board.both
    r11 = np.searchsorted(spec.r11_edges, both["ratio_11"].to_numpy(dtype=float), side="right")
    m = np.searchsorted(spec.m_edges, both["m"].to_numpy(dtype=float), side="right")
    stratum = (board.fold * (len(spec.r11_edges) + 1) + r11) * (len(spec.m_edges) + 1) + m
    horse = pd.factorize(both["horse_id"].to_numpy(dtype=object), sort=True)[0]
    race = pd.factorize(both["race_id"].to_numpy(dtype=object), sort=True)[0]
    canon = np.lexsort((horse, race, stratum))
    u = np.random.default_rng(spec.seed).random(len(canon))
    moved = canon[np.lexsort((u, stratum[canon]))]
    out = np.arange(len(canon))
    out[canon] = moved
    return out


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class InteractionResult:
    """One row per variant, the report, the ledger, the members written, the stack's missing
    members and the run's counts."""

    table: pd.DataFrame
    report: Path
    ledger: Path
    members: dict[str, Path]
    missing: dict[str, str]
    counts: dict[str, int]


def run(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    events: pd.DataFrame,
    spec: InteractionSpec,
    registry: Registry,
    out_dir: Path | str,
) -> InteractionResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    if "surface" not in frame.columns:
        raise ValueError("the run is flat only and needs the frame's surface column; it has none")
    ledger = wc._Ledger(
        paths.reports_dir() / "ledgers" / f"{spec.family_id}-{spec_hash[:12]}.parquet",
        spec.family_id,
    )
    try:
        return _run(member_files, frame, events, spec, registry, out_dir, spec_hash, ledger)
    except Exception as exc:
        ledger.discard()
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _board(by_cp: dict) -> _Board:
    rows = pd.concat([by_cp[WATCH].rows, by_cp[DECISION].rows], ignore_index=True)
    both = wc._paired(rows)
    t6 = by_cp[DECISION].rows
    p6 = pd.DataFrame(
        {
            "race_id": t6["race_id"].astype(str).to_numpy(dtype=object),
            "horse_id": t6["horse_id"].astype(str).to_numpy(dtype=object),
            "p6": t6["p"].to_numpy(dtype=float),
        }
    )
    both = both.merge(p6, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    # each stack fold's train_end, the earlier of the two checkpoints' (the same folds at both)
    export = pd.concat([by_cp[cp].export for cp in (WATCH, DECISION)], ignore_index=True)
    ends = pd.to_datetime(export["member_train_end"]).to_numpy().astype("datetime64[ns]")
    by_fold = pd.Series(ends).groupby(export["member_fold"].astype(str).to_numpy()).min()
    train_end = {str(f): np.datetime64(v, "ns") for f, v in by_fold.items()}
    fold, folds = pd.factorize(both["member_fold"].astype(str).to_numpy(dtype=object), sort=True)
    race = pd.factorize(both["race_id"].to_numpy(dtype=object))[0]
    return _Board(
        both=both,
        race=race,
        fold=fold,
        folds=[str(f) for f in folds],
        days=pd.to_datetime(both["race_date"]).to_numpy().astype("datetime64[ns]"),
        train_end=train_end,
        ln_p6=_log_softmax(np.log(both["p6"].to_numpy(dtype=float)), race),
        paid=mining.win_payout(both)[0],
    )


@dataclass
class _Candidate:
    name: str
    rule: str
    pack: str | None
    bets: np.ndarray  # mask on the board's rows
    scored: np.ndarray  # mask: the rows of the folds the candidate is scored on
    lift: np.ndarray | None = None
    coefs: dict | None = None
    failed: list[str] | None = None
    picks: dict | None = None


def _gated(name, rule, pack, board, incumbent, lift, coefs, failed) -> _Candidate:
    scored = np.isin(board.fold, np.unique(board.fold[np.isfinite(lift)]))
    keep = incumbent & np.isfinite(lift) & (np.nan_to_num(lift, nan=-1.0) >= 0)
    return _Candidate(name, rule, pack, keep, scored, lift, coefs, failed)


def _pack_matrix(board: _Board, values: pd.DataFrame, pack: str) -> np.ndarray:
    table = _interactions(_base(board.both), values, pack)
    return np.nan_to_num(table.loc[:, list(model_columns(pack))].to_numpy(dtype=float), nan=0.0)


def _selector(board: _Board, packs: list[_Candidate], spec: InteractionSpec) -> _Candidate:
    bets = np.zeros(len(board.fold), dtype=bool)
    picks: dict[str, str | None] = {}
    for f, name in enumerate(board.folds):
        earlier, best, best_ret = board.earlier(f), None, -math.inf
        for c in packs:
            hit = c.bets & earlier
            if hit.sum() < spec.n_min:
                continue
            ret = float(board.paid[hit].mean())
            if ret > best_ret:
                best, best_ret = c, ret
        picks[name] = None if best is None else best.pack
        if best is not None:
            bets |= best.bets & (board.fold == f)
    scored = np.isin(board.fold, [f for f, n in enumerate(board.folds) if picks[n] is not None])
    return _Candidate("selector@T-6", "selector", None, bets, scored, picks=picks)


def _candidates(board, values, incumbent, spec) -> list[_Candidate]:
    packs, placebos = [], []
    shuffle = _strata_permutation(board, spec)
    for pack in PACKS:
        names = list(PACKS[pack])
        real = _stage(board, _pack_matrix(board, values, pack), spec.stage_ridge)
        packs.append(_gated(f"pack@T-6|{pack}", "pack", pack, board, incumbent, *real))
        moved = values.loc[:, names].iloc[shuffle].reset_index(drop=True)
        fake = _stage(board, _pack_matrix(board, moved, pack), spec.stage_ridge)
        placebos.append(_gated(f"placebo@T-6|{pack}", "placebo", pack, board, incumbent, *fake))
    lifts = np.column_stack([c.lift for c in packs])
    c4 = _gated("c4@T-6", "c4", None, board, incumbent, *_stage(board, lifts, spec.stage_ridge))
    return [*packs, *placebos, _selector(board, packs, spec), c4]


_DESCRIPTIONS = {
    "incumbent": "#1045's frozen watch-confirm on the stack (ridge 100): watch r11 >= the T-11 "
    "walk-forward k_w (mean), Win ¥100 at T-6 on the watched runners with m > 0.02",
    "pack": "the incumbent's bets kept where the {pack} pack's stage (its events x r11 and m, "
    "fitted on earlier folds) rates the runner at least the stack does at T-6",
    "placebo": "placebo: the {pack} pack's events permuted within fold x r11 band x m band, then "
    "the pack's stage and gate on the incumbent's bets",
    "selector": "the incumbent's bets kept by the pack with the best return on the earlier folds "
    "(nested walk-forward choice)",
    "c4": "the incumbent's bets kept where one combined stage over the three packs' lifts rates "
    "the runner at least the stack does at T-6",
}


def _run(member_files, frame, events, spec, registry, out_dir, spec_hash, ledger):
    dev, held = wc._development(frame)
    dev, n_jumps = ensemble._flat(dev, True)
    present, missing, levels = wc._prepare(member_files, dev, spec.stack)
    del dev
    ridge, quadratic = INCUMBENT_POINT
    by_cp = {
        p.checkpoint: p
        for p in wc._points(levels, present, ridge, quadratic, write=False, flat=True)
    }
    board = _board(by_cp)
    point_members = [by_cp[WATCH].member, by_cp[DECISION].member]
    picks = wc.walk_forward_k(
        by_cp[WATCH].rows,
        ks=spec.k_grid,
        n_min=spec.n_min,
        objective="mean",
        n_boot=spec.n_boot,
        seed=spec.seed,
    )
    del by_cp
    both = board.both
    incumbent = wc._confirmed(both, wc._fold_k(both["member_fold"], picks), CONFIRM_C, False)
    values = _decision_events(events, both, am.FEATURES)
    candidates = _candidates(board, values, incumbent, spec)

    # this family keeps the cap its frozen spec names, whatever research's is since (#1162)
    study = wc._Study(spec, ledger, mining._ci_level(), cap_yen=day_cap.CAP_YEN)
    base = {"members": point_members, "ridge": ridge, "quadratic": quadratic}
    inc_params = base | {"k_w": "walk_forward", "c": CONFIRM_C, "picks": wc._picks_param(picks)}
    kept = {}
    inc_bets = study.add(
        "incumbent@T-6|r100q0|kwwf|m>0.02",
        "incumbent",
        DECISION,
        inc_params | {"description": _DESCRIPTIONS["incumbent"]},
        lambda: wc._bets(both.loc[incumbent]),
        by="ratio_6",
    )
    kept["incumbent@T-6|r100q0|kwwf|m>0.02"] = inc_bets
    extra = {}
    for c in candidates:
        params = base | {
            "description": _DESCRIPTIONS[c.rule].format(pack=c.pack),
            "pairing": {
                "against": "incumbent",
                "rule": f"{c.name} less the incumbent on the races the incumbent bet in the "
                "folds it is scored on, per ¥100",
            },
            "scored_folds": [
                n for f, n in enumerate(board.folds) if c.scored[board.fold == f].any()
            ],
            "abstained_races": int(both.loc[incumbent & ~c.scored, "race_id"].nunique()),
        }
        if c.pack is not None:
            params |= {"pack": c.pack, "events": list(PACKS[c.pack])}
        if c.failed:
            params["failed_folds"] = c.failed
        if c.picks is not None:
            params["picks"] = c.picks
        bets = study.add(
            c.name, c.rule, DECISION, params, lambda c=c: wc._bets(both.loc[c.bets]), by="ratio_6"
        )
        study.pair(wc._bets(both.loc[incumbent & c.scored]), bets)
        kept[c.name] = bets
        extra[c.name] = {"abstained": params["abstained_races"]}

    written = _write_members(board, candidates[: len(PACKS)])
    sha = mining._commit()
    sources = wc._sources(present)
    records = list(_records(study, spec, spec_hash, sources, sha))
    ids = mining._append_all(registry, ensemble.noting_jumps(records, n_jumps))
    path = ledger.close()
    table = wc._table(study)
    counts = {
        "holdout days dropped": held,
        "jump races dropped (flat only)": int(n_jumps or 0),
        "members stacked": len(present.members),
        "members missing": len(missing),
        "stack folds": len(board.folds),
        "runners on both boards": len(both),
        "runners with no event known at T-6": int(values.isna().all(axis=1).sum()),
        "variants": len(study.variants),
        "records": len(ids),
        "ledger rows": ledger.rows,
        "members written": len(written),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    text = _report(spec, spec_hash, present, missing, table, kept, candidates, counts, path, extra)
    report = write_report(out_dir / f"{spec.family_id}-{stamp}.md", text, sources=sources)
    return InteractionResult(table, report, path, written, missing, counts)


def _write_members(board: _Board, packs: list[_Candidate]) -> dict[str, Path]:
    """Each pack's out-of-fold stage p at T-6 in the member format (module docstring)."""
    out = {}
    for c in packs:
        keep = np.isfinite(c.lift)
        if not keep.any():
            continue
        logp = board.ln_p6[keep] + c.lift[keep]
        labels = np.asarray(board.folds, dtype=object)[board.fold[keep]]
        name = f"{MEMBER.format(pack=c.pack)}-t{DECISION}"
        export = pd.DataFrame(
            {
                "race_id": board.both["race_id"].to_numpy()[keep],
                "horse_id": board.both["horse_id"].to_numpy()[keep],
                "member": name,
                "logp": logp,
                "p": np.exp(logp),
                "member_fold": labels,
                "member_train_end": np.array([board.train_end[f] for f in labels]),
            }
        )
        path = ensemble._members_dir() / f"{name}.parquet"
        out[name] = mining._write_member(export, path)
    return out


def _records(study, spec, spec_hash, sources, sha):
    for v in study.variants:
        s, n = v.summary, int(v.summary["n_bets"])
        metrics = [FoldMetric(mining.WALK_FORWARD, "n_bets", float(n), None, None, n)]
        if n > 0:
            metrics += [
                FoldMetric(
                    mining.WALK_FORWARD,
                    "return_per_100",
                    float(s["return_per_100"]),
                    float(s["ci_lo"]),
                    float(s["ci_hi"]),
                    n,
                ),
                FoldMetric(
                    mining.WALK_FORWARD, "n_meetings", float(s["n_meetings"]), None, None, n
                ),
                FoldMetric(mining.WALK_FORWARD, "n_refunds", float(s["n_refunds"]), None, None, n),
            ]
        if v.pairing is not None and v.pairing.gain is not None:
            g = v.pairing
            metrics.append(
                FoldMetric(
                    mining.WALK_FORWARD, "gain_per_100", float(g.gain), g.lo, g.hi, v.paired_races
                )
            )
        params = (
            {
                "rule": v.rule,
                "checkpoint": DECISION,
                "kind": KINDS[v.rule],
                "selection": f"predicted_final@T-{DECISION}",
                "pool": wc.POOL,
                "stake_yen": int(wc.STAKE),
                "ci_level": study.level,
                "stack": spec.stack.stack,
                "exploratory_variants": INHERITED,
                "spec_hash": spec_hash,
            }
            | v.params
            | mining.cap_params(v.summary, cap_yen=study.cap_yen)
        )
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant=v.variant,
            ticket=spec.ticket,
            git_sha=sha,
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=sources,
            fold_scheme=wc.FOLD_SCHEME,
            components={
                "harness": "research/absorption_interactions.py",
                "incumbent": "research/watch_confirm.py",
                "stack": "research/ensemble.py",
                "stage": "models/condlogit.py",
                "events": "research/absorption_mining.py",
            },
            params=params,
            metrics=tuple(metrics),
            status="failed" if v.error else "scored",
            notes={"error": v.error} if v.error else None,
        )


def _failed(registry: Registry, spec: InteractionSpec, spec_hash: str, error: str) -> None:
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
            fold_scheme=wc.FOLD_SCHEME,
            components={"harness": "research/absorption_interactions.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


# --------------------------------------------------------------------------- the report

_fmt = mining._fmt


def _per_100(bets: pd.DataFrame) -> float:
    stake = bets["stake"].to_numpy(dtype=float).sum() if len(bets) else 0.0
    return 100.0 * float(bets["payout"].to_numpy(dtype=float).sum()) / stake if stake else math.nan


def _report(spec, spec_hash, present, missing, table, kept, candidates, counts, ledger, extra):
    lines = [
        f"# Absorption interactions: {spec.family_id} (#{spec.ticket})",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- stack: {spec.stack.family_id} ({spec.stack.stack}) at ridge 100, no quadratic; "
        f"members stacked: {', '.join(present.members)}",
        *(f"- missing member {stem}: {reason}" for stem, reason in missing.items()),
        f"- spec hash: {spec_hash}; seed {spec.seed}; n_boot {spec.n_boot}",
        *(f"- {name}: {value}" for name, value in counts.items()),
        f"- variants searched: {RUN_VARIANTS} run + {INHERITED} inherited from #1045",
        f"- ledger: {ledger}",
        "",
        "## Every variant",
        "",
        "Return per ¥100 at win_dividend with its one-sided meeting-bootstrap bounds on the bets "
        f"the {day_cap.CAP_YEN} yen race-day cap kept; the gain is the candidate less the "
        "incumbent on the common races (uncapped), abstained the incumbent's races outside them.",
        "",
        "| variant | status | bets | meetings | return | lo | hi | gain | lo | hi | races | "
        "abstained | uncapped | days capped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples(index=False):
        abstained = extra.get(r.variant, {}).get("abstained", "-")
        lines.append(
            f"| {r.variant.replace('|', '/')} | {r.status} | {int(r.n_bets)} | "
            f"{int(r.n_meetings)} | {_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} | {_fmt(r.ci_hi)} | "
            f"{_fmt(r.gain)} | {_fmt(r.gain_lo)} | {_fmt(r.gain_hi)} | {int(r.paired_races)} | "
            f"{abstained} | {_fmt(r.return_per_100_uncapped)} | {int(r.cap_days_bound)} |"
        )
    lines += [
        "",
        "## Stability by fold and year (uncapped bets: bets, return per ¥100)",
        "",
        "| variant | period | bets | return |",
        "|---|---|---|---|",
    ]
    for variant, bets in kept.items():
        if bets.empty:
            continue
        years = pd.to_datetime(bets["race_date"]).dt.year.astype(str)
        for label, groups in (("fold", bets["member_fold"].astype(str)), ("year", years)):
            for key, sub in bets.groupby(groups.to_numpy(), sort=True):
                lines.append(
                    f"| {variant.replace('|', '/')} | {label} {key} | {len(sub)} | "
                    f"{_fmt(_per_100(sub))} |"
                )
    lines += [
        "",
        "## Payout concentration (uncapped; removing the top winners is a sensitivity only)",
        "",
        "| variant | winners | top-5 share | return without them |",
        "|---|---|---|---|",
    ]
    for variant, bets in kept.items():
        paid = bets["payout"].to_numpy(dtype=float) if len(bets) else np.array([])
        total = float(paid.sum())
        top = np.argsort(-paid, kind="stable")[:5]
        rest = bets.drop(index=bets.index[top]) if len(bets) else bets
        share = float(paid[top].sum()) / total if total > 0 else math.nan
        lines.append(
            f"| {variant.replace('|', '/')} | {int((paid > 0).sum())} | {_fmt(share)} | "
            f"{_fmt(_per_100(rest))} |"
        )
    lines += ["", "## Stages (coefficients per fold, in model_columns order)", ""]
    for c in candidates:
        if c.coefs is None:
            if c.picks is not None:
                picks = ", ".join(f"{f}: {p or 'none'}" for f, p in c.picks.items())
                lines.append(f"- {c.name} picks: {picks}")
            continue
        names = model_columns(c.pack) if c.pack else tuple(f"lift_{p}" for p in PACKS)
        lines.append(f"- {c.name.replace('|', '/')} ({', '.join(names)}):")
        lines += [f"  - {f}: {', '.join(_fmt(x) for x in coef)}" for f, coef in c.coefs.items()]
        lines += [f"  - failed {note}" for note in c.failed or []]
    failed = table.loc[table["status"] == "failed"]
    if len(failed):
        lines += ["", "## Failed variants", ""]
        lines += [f"- {r.variant.replace('|', '/')}: {r.error}" for r in failed.itertuples()]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the command


def real_events(years: Iterable[int]) -> pd.DataFrame:
    """#829's events at T-6 from the capture panel and the frame's going, a year at a time; a
    year before the frame's start (FRAME_START, the panel's first year) has no capture, so none
    of its runners has an event known (#811's mining frame reaches back before it)."""
    from horsetrack.countries.japan.frame.blocks.captures import load_captures
    from horsetrack.countries.japan.frame.load import load_frame
    from horsetrack.countries.japan.frame.spec import FRAME_START

    parts = []
    for year in sorted(y for y in set(years) if y >= FRAME_START.year):
        panel = load_captures([year], columns=list(am.PANEL_COLUMNS))
        going = am.going_table(load_frame([year], columns=list(am._GOING_FRAME_COLUMNS)))
        feats = am.absorption_features(
            panel, am.scratch_times(panel), checkpoint=DECISION, going=going
        )
        del panel
        parts.append(feats.loc[feats["horse_id"].notna()])
    if not parts:
        return pd.DataFrame(columns=[*am.KEYS, *am.FEATURES])
    return pd.concat(parts, ignore_index=True)


absorption_interactions_app = typer.Typer(
    no_args_is_help=True,
    help="#1069: scratch and announcement absorption against the flag and the move.",
)


@absorption_interactions_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    spec = interaction_spec()
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@absorption_interactions_app.command("run")
def run_command(
    end: str = typer.Option(
        "", help="Last race day of the stack's frame (YYYY-MM-DD); default today."
    ),
) -> None:
    """Refit the flat v2 stack out of fold, score the incumbent, the packs, their placebos, the
    selector and C4, record one run per variant and write the private report; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = interaction_spec()
    try:
        _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    frame, files, _ = ensemble._real_inputs(date.fromisoformat(end) if end else None, v2=True)
    years = {mining._as_day(v).year for v in pd.unique(frame["race_date"])}
    result = run(
        files,
        frame=frame,
        events=real_events(years),
        spec=spec,
        registry=registry,
        out_dir=paths.reports_dir() / "absorption-interactions",
    )
    for stem, reason in result.missing.items():
        typer.echo(f"missing {stem}: {reason}")
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
    typer.echo(f"ledger {result.ledger}")
