"""The stack's Win watch list, pre-registered (#1045; epic #1022): the family
`japan-watch-confirm-v1` on the v2 stack (`ensemble.V2`, `japan-ensemble-c4-v2`).

The owner asked (2026-12-01) for the k of the stack's Win rule p / q_proj >= k chosen rather
than fixed, and whether the stack's T-11 flags are better bet only when the money backs them by
T-6. A session's exploratory read the same day (development folds, no record) is on the frozen
spec as `exploratory_reads`, and its variants count in every row's variants searched.

`oof_grid(member_files, *, frame, spec, points)`: the stack's out-of-fold p at each (ridge,
quadratic) point of `ensemble.EnsembleSpec` and each checkpoint, through `ensemble._levels` and
`ensemble._oof` (the members present, the D9-eligible folds, the fit at ln_q_final, the
prediction at ln_q_proj), each point written privately in the member format as
`features/japan/members/<stack>_r<ridge>q<0|1>-t<k>.parquet`; the stack's own member is never
written. A frame with a holdout day is refused.

The rules read rows, one per race x horse x checkpoint with p, ln_q_proj, won and win_dividend;
the ratio is p / exp(ln_q_proj), the move m = ln_q_proj(T-6) - ln_q_proj(T-11). Every bet is Win
¥100 settled at win_dividend; a bet on a runner scratched after its decision (`starter` False, a
column the stack's frame carries since #1067; rows without it are every one a starter) is a
refund, its stake returned (`mining.win_payout`), counted in n_refunds:

- (a) `fixed_k`: every runner at ratio >= k, k on `WatchConfirmSpec.k_grid`, per point and T-k;
- (b) `walk_forward_mean` / `walk_forward_lower`: per stack fold, the k of the grid with the best
  return per ¥100 (or one-sided meeting-bootstrap lower bound) over the earlier folds' bets, among
  the ks with at least `n_min` of them (`walk_forward_k`; no bet without one, the first fold
  always), the picks on the record;
- (c) `rank`: each race's top ratio only, when it is at least its own walk-forward k (each
  objective);
- (d) `watch_confirm`: watched at T-11 (ratio >= k_w, k_w on `watch_k` or the walk-forward k of
  (b), mean, at T-11), decided at T-6: m > c (c on `move_c`), still flagged (T-6 ratio >= k_w) or
  both; each paired with watch-only on the races the watch bet (`member_filter.paired_gain`);
- (e) comparators: `crowd_move` (m > c on every runner, no model), `placebo` (p shuffled within
  race at T-11, then every (d) variant) and `t6_flags` (T-6 ratio >= k_w alone).

A rule reads only the rows at T-11 and T-6 and only p, ln_q_proj and the keys there; the outcome
columns settle. A protocol-1 family's race-day cap is its frozen body's `research_day_cap_yen`
(#1162: a family frozen since has none; one frozen before keeps 30,000 yen). A protocol-2 family
caps at its spec's `day_cap_yen`, as #1141 has it (its uncapped scoring is #1148's). Under a cap
every variant's bets are capped before settlement and the ledger (`betting.day_cap`, #1066):
decided at post - T-k (T-6 for the paired rules), a race's tickets by the higher ratio (T-6's for
the paired rules, the move for `crowd_move`); the scored figures are the kept bets', the uncapped
return, the days the cap bound and the bets dropped descriptive beside them (the table and the
record's params, with `day_cap`). A bet on a runner scratched after its decision counts against
the day cap at its decision time and is refunded at settlement (#1067). The walk-forward picks and
the pairing with watch-only read the uncapped bets. `why_t6` is the descriptive table behind "why
T-6 is not better", in the private report and never ranked.

`run(member_files, *, frame, spec, registry, out_dir)` refuses (`FamilyNotFrozen`) before it reads
anything unless `spec.family_id` is frozen with exactly `family_spec(spec)` (a protocol-1 body's
cap record the frozen body's own); drops every holdout
day's rows (the holdout is never opened); appends one licensed record per variant (a failure after
the freeze is a failed record); writes the private report through `write_report` and the bet
ledger (#1023's columns) under `$HORSETRACK_DATA_DIR/reports/ledgers/`. `leaderboard_backfill`
reads each record as one `predicted_final@T-<decision checkpoint>` Win row.

#1064: (e)'s `placebo` shuffles only the T-11 p, so its still-flagged variants select on the real
model's T-6 ratio (estimand: a randomised T-11 watch, then the real T-6 selection; relabelled so
on the leaderboard, never deleted). `placebo_full` permutes the residual ln(p / q_proj) within each
race with one permutation at T-11 and T-6, and `run_placebo` scores every (d) variant on it as its
own family `PLACEBO_FAMILY` (`placebo_family_spec`, `freeze_placebo`; refused unless frozen).

`horsetrack japan watch-confirm freeze|run [--placebo]` runs it on the v2 stack's members and
frame (`ensemble._real_inputs(v2=True)`, each race's card surface on it). Nothing here places or
sizes a bet.

#1065, flat only (owner 2026-12-01, "get jumps out of the ensemble"): `WatchConfirmSpec.flat_only`
drops every jump race (frame `surface` "jump") after the holdout days and before the stack is
joined, puts "flat_only": true on the frozen spec (the stack's hash then the flat body's) and the
jump races left out on every record's notes (`ensemble.JUMP_NOTE`), and writes its grid members
under their own stems (`<stack>_flat_r<ridge>q<0|1>-t<k>`, `FLAT_STEM`), never over #1045's.
Its placebo family (#1064) is `PLACEBO_FAMILY` + `ensemble.FLAT` on the same flat races
(`placebo_family_id`). Left False, both specs are #1045's and #1064's byte for byte (as frozen
before #1162, which adds only the cap record to one frozen since). The commands
are flat only by default (`flat_watch_spec`, `japan-watch-confirm-v1-flat` on
`japan-ensemble-c4-v2-flat`); `--no-flat-only` is #1045's family and #1064's placebo.

The evaluation protocol v2 (#1141, `--protocol 2`, `watch_spec(protocol=2)`): the families
`P2_FAMILY` (+ `-flat`) and `P2_PLACEBO_FAMILY` (+ `-flat`), every walk-forward k for a stack
fold read only from the earlier folds' rows on race days at or before that fold's train_end
(`walk_forward_k(train_ends=)`, `readable`; the train_ends from the grid point's exports'
`member_train_end`, `fold_train_ends`), and every bet at betting.yaml's flat stake under its day
cap (`played_stake`, read when the spec is made, frozen in it). The protocol-1 specs are unchanged
and their records stay. Under protocol 2 the capped figure is descriptive (#1148): a cap that
cannot order a race day it binds on fails no variant (`nulls.descriptive_cap`), and the
protocol-2 command joins each decision row's board price and the master frame's spine
(`board_odds_or_failed`: `with_board_odds`, `with_spine`).
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.research import ensemble, mining, nulls
from horsetrack.countries.japan.research.member_filter import Gain, paired_gain

COUNTRY = "japan"
TICKET = 1045
FAMILY = "japan-watch-confirm-v1"
FLAT_FAMILY = f"{FAMILY}{ensemble.FLAT}"  # #1065
FLAT_STEM = "_flat"  # #1065: a flat-only run's grid members, `<stack>_flat_r<ridge>q<0|1>-t<k>`
N_MIN = 150
WATCH, CONFIRM = 11, 6
CHECKPOINTS = (WATCH, CONFIRM)
STAKE = mining.STAKE
POOL = mining.POOL
FOLD = mining.WALK_FORWARD
FOLD_SCHEME = "walk_forward:d9-eligible"
K_GRID = tuple(round(1.0 + i / 100, 2) for i in range(31))
WATCH_K = (1.04, 1.06, 1.08, 1.10)
MOVE_C = (0.0, 0.02, 0.05)
OBJECTIVES = ("mean", "lower")
LEDGER_COLUMNS = (
    "family_id",
    "option_id",
    "race_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "pool",
    "combination",
    "stake",
    "paid",
    "placebo",
)
LEDGER_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("option_id", pa.string()),
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("meeting_id", pa.string()),
        ("checkpoint", pa.int64()),
        ("pool", pa.string()),
        ("combination", pa.string()),
        ("stake", pa.float64()),
        ("paid", pa.float64()),
        ("placebo", pa.bool_()),
    ]
)
RULE_KINDS = {
    "fixed_k": "rule",
    "walk_forward_mean": "rule",
    "walk_forward_lower": "rule",
    "rank": "rule",
    "watch_confirm": "rule",
    "crowd_move": "comparator",
    "placebo": "comparator",
    "t6_flags": "comparator",
    "placebo_full": "comparator",
}
# #1064: the full-model placebo's own family, the null of every (d) variant on the same grid.
PLACEBO_FAMILY = "japan-watch-confirm-placebo-v1"
PLACEBO_TICKET = 1064
# #1141, the evaluation protocol v2: the embargo in every selection step, the played stake and cap
PROTOCOL_TICKET = 1141
P2 = "-p2"  # a protocol-2 family's id: `<v1 id less its -v1>-p2`
P2_FAMILY = "japan-watch-confirm-p2"
P2_PLACEBO_FAMILY = "japan-watch-confirm-placebo-p2"
EMBARGO_TEXT = (
    "every selection step for a stack fold (a walk-forward k, a selector's pick, a half-life) "
    "reads only the earlier folds' rows on race days at or before that fold's train_end "
    "(core.eval.folds.Fold.train_end of the stack fold, its members' member_train_end; the "
    "earlier of T-11's and T-6's where they differ), never the fold label less the embargo"
)
PLACEBO_RULES = ("placebo", "placebo_full")
WIN_ODDS = "win_odds"  # #1148: each row's Win price on its checkpoint's board (protocol 2)
# #1148: what each protocol-2 selection step maximises (nulls.spec_body's scoring.objective)
_UNCAPPED_BETS = (
    "uncapped Win bets (each at win_dividend, a runner scratched after the decision refunded, "
    "no day cap) under protocol.embargo's train_ends"
)
_FIRST_K = (
    "among the ks of k_grid with at least n_min such bets (the first k on a tie; no k, so no "
    "bet in the fold, without one)"
)
P2_OBJECTIVE = (
    f"every selection step maximises a figure of the earlier folds' {_UNCAPPED_BETS}: "
    "walk_forward and rank, per checkpoint and objective, the k with the highest return per 100 "
    "yen ('mean') or its one-sided meeting-bootstrap lower bound ('lower': multinomial meeting "
    "weights at the bootstrap's level, n_boot and seed) of the bets at ratio >= k (rank: each "
    f"race's top runner only), {_FIRST_K}; watch_confirm's and t6_flags' walk-forward k_w the "
    "same at T-11 with 'mean', and the shuffled-p placebo's k_w the same on its shuffled T-11 "
    "rows; no selection step reads a capped figure"
)
P2_PLACEBO_OBJECTIVE = (
    "the one selection step, each fold's walk-forward k_w of the 'wf' variants, maximises the "
    "return per 100 yen ('mean') of the earlier folds' bets at the placebo_full's T-11 ratio >= "
    f"k, {_UNCAPPED_BETS}, {_FIRST_K}; no selection step reads a capped figure"
)
P2_DESCRIPTIVE = (
    "the within-race shuffled-p placebo (rule placebo) stays a descriptive row, no null; every "
    "other Win policy carries both"
)
_CURVE = "1.00 to 1.30 by 0.01"
# The session's read of 2026-12-01 (development folds, no holdout, no record), counted generously:
# every cell it could have looked at is a searched variant.
EXPLORATORY_READS = (
    {
        "read": "the Win rule p / q_proj >= k on the stack's out-of-fold p",
        "ridge": [1.0, 10.0, 100.0],
        "quadratic": [False],
        "checkpoints": [11, 6],
        "k": _CURVE,
        "variants": 3 * 2 * 31,
    },
    {
        "read": "k picked walk-forward by quarter",
        "ridge": [1.0, 10.0, 100.0],
        "quadratic": [False],
        "checkpoints": [11, 6],
        "variants": 3 * 2,
    },
    {
        "read": "the T-11 flags split by the sign of m = ln_q_proj(T-6) - ln_q_proj(T-11)",
        "ridge": [1.0, 10.0, 100.0],
        "quadratic": [False],
        "k": _CURVE,
        "sides": ["m > 0", "m < 0"],
        "variants": 3 * 31 * 2,
    },
    {
        "read": "every runner split by the sign of m (the crowd alone)",
        "sides": ["m > 0", "m < 0"],
        "variants": 2,
    },
)
EXPLORED = sum(int(r["variants"]) for r in EXPLORATORY_READS)
HYPOTHESIS = (
    "the v2 stack's Win rule returns more than its stake at the final dividends at some k chosen "
    "walk-forward, and a T-11 flag the crowd's money backs by T-6 returns more than the flag "
    "alone on the same races, beyond the crowd's move and a shuffled p; the null, the starting "
    "point: no rule beats the takeout and the confirmation adds nothing"
)


class FamilyNotFrozen(ValueError):
    """The family is not frozen with exactly its spec (`family_spec(spec)`, or
    `placebo_family_spec(spec)` for `PLACEBO_FAMILY`): nothing was read."""


# --------------------------------------------------------------------------- the spec


@dataclass(frozen=True, kw_only=True)
class WatchConfirmSpec:
    """The family's pre-registered grids; `points` defaults to the stack's grid."""

    family_id: str = FAMILY
    ticket: int = TICKET
    stack: ensemble.EnsembleSpec = field(
        default_factory=lambda: ensemble.ensemble_spec(**ensemble.V2)
    )
    points: tuple[tuple[float, bool], ...] | None = None
    k_grid: tuple[float, ...] = K_GRID
    n_min: int = N_MIN
    watch_k: tuple[float, ...] = WATCH_K
    move_c: tuple[float, ...] = MOVE_C
    seed: int = TICKET
    n_boot: int = 1000
    flat_only: bool = False  # #1065: every jump race left out
    protocol: int = 1  # #1141: 2, the embargo in every selection and the played stake and cap
    stake_yen: float = STAKE  # yen a bet (protocol 2: betting.yaml's flat_stake_yen)
    day_cap_yen: int = day_cap.CAP_YEN  # a race day's cap (protocol 2: betting.yaml's)
    null_seeds: tuple[int, ...] = nulls.NULL_SEEDS  # #1148: protocol 2's nulls, frozen there
    odds_edges: tuple[float, ...] = nulls.ODDS_EDGES  # the odds-matched null's Win bands

    def __post_init__(self) -> None:
        check_protocol(self.protocol, self.stake_yen, self.day_cap_yen)
        check_nulls(self)
        raw = self.stack.grid() if self.points is None else self.points
        points = tuple((float(r), bool(q)) for r, q in raw)
        if not points or len(set(points)) != len(points):
            raise ValueError(f"the points must be distinct and at least one, got {raw}")
        object.__setattr__(self, "points", points)
        for name in ("k_grid", "watch_k", "move_c"):
            values = tuple(float(v) for v in getattr(self, name))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be distinct numbers, at least one: {values}")
            if not all(math.isfinite(v) and (name == "move_c" or v > 0) for v in values):
                raise ValueError(f"{name} must be finite (and positive for a k): {values}")
            object.__setattr__(self, name, values)
        if not set(CHECKPOINTS) <= set(self.stack.checkpoints):
            raise ValueError(f"the stack must hold T-11 and T-6, got {self.stack.checkpoints}")
        for name in ("n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_protocol(protocol: int, stake_yen: float, cap_yen: int) -> None:
    """A spec's protocol (1 or 2) and its positive stake and cap."""
    if protocol not in (1, 2):
        raise ValueError(f"protocol must be 1 or 2, got {protocol!r}")
    for name, value in (("stake_yen", stake_yen), ("day_cap_yen", cap_yen)):
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be a positive number of yen, got {value!r}")


def check_nulls(spec) -> None:
    """#1148: a spec's null seeds (at least `nulls.MIN_SEEDS`, distinct, as ints) and its odds
    band edges (strictly increasing), set on the frozen dataclass; else ValueError."""
    object.__setattr__(spec, "null_seeds", nulls.check_seeds(spec.null_seeds))
    object.__setattr__(spec, "odds_edges", nulls.check_edges(spec.odds_edges))


def played_stake() -> dict[str, int]:
    """#1141: the stake and day cap as played, betting.yaml's `flat_stake_yen` and `day_cap_yen`
    (`bets.log.load_limits`, read at the call), as a spec's `stake_yen` and `day_cap_yen`."""
    from horsetrack.countries.japan.bets.log import load_limits

    limits = load_limits()
    if limits.flat_stake_yen is None:
        raise ValueError("betting.yaml has no flat_stake_yen: protocol 2 stakes the flat stake")
    return {"stake_yen": int(limits.flat_stake_yen), "day_cap_yen": int(limits.day_cap_yen)}


def protocol_body(spec) -> dict:
    """#1141: what a protocol-2 spec adds to its frozen body (absent from protocol 1's)."""
    return {
        "protocol": {
            "version": 2,
            "ticket": PROTOCOL_TICKET,
            "embargo": EMBARGO_TEXT,
            "stake": "every bet at stake_yen and scored uncapped, the figures under day_cap_yen "
            "per race day descriptive only (the owner, #1148, 2026-12-05), both read from "
            "countries/japan/config/betting.yaml (flat_stake_yen, day_cap_yen) when the spec is "
            "made; the protocol-1 records at 100 yen stay on the record",
        },
        "stake_yen": int(spec.stake_yen),
        "day_cap_yen": int(spec.day_cap_yen),
    }


def stake_text(text: str, stake_yen: float) -> str:
    """A rule's text with its 'Win ¥100' as the spec's stake (unchanged at 100 yen)."""
    return text.replace("Win ¥100 ", f"Win ¥{int(stake_yen):,} ")


def watch_spec(protocol: int = 1, **overrides) -> WatchConfirmSpec:
    """The family's default spec; `overrides` replace its fields. `protocol` 2 (#1141): the
    family `P2_FAMILY` (ticket #1141) at the played stake and cap (`played_stake`)."""
    if protocol == 2:
        overrides = {"family_id": P2_FAMILY, "ticket": PROTOCOL_TICKET} | played_stake() | overrides
    return WatchConfirmSpec(protocol=protocol, **overrides)


def flat_watch_spec(protocol: int = 1) -> WatchConfirmSpec:
    """#1065: the flat-only family `FLAT_FAMILY` on the v2 stack's flat family (protocol 2:
    `P2_FAMILY` + `-flat`)."""
    stack = ensemble.flat_family(ensemble.ensemble_spec(**ensemble.V2))
    family = FLAT_FAMILY if protocol == 1 else f"{P2_FAMILY}{ensemble.FLAT}"
    return watch_spec(protocol, family_id=family, stack=stack, flat_only=True)


def _confirms(spec: WatchConfirmSpec) -> list[tuple[str, float | None, bool]]:
    """(name, c, still flagged) of each confirmation: m > c, still flagged, and both."""
    out = [(f"m>{c:g}", c, False) for c in spec.move_c]
    out.append(("still", None, True))
    return out + [(f"still&m>{c:g}", c, True) for c in spec.move_c]


def _watch_ks(spec: WatchConfirmSpec) -> list[str]:
    return [f"{k:g}" for k in spec.watch_k] + ["wf"]


def rule_variants(spec: WatchConfirmSpec) -> int:
    """The number of rule, comparator and placebo variants a run records."""
    watched = len(_watch_ks(spec))
    per_point = (
        len(CHECKPOINTS) * len(spec.k_grid)
        + 2 * len(CHECKPOINTS) * len(OBJECTIVES)  # walk-forward and rank
        + 2 * watched * len(_confirms(spec))  # watch and confirm, and its placebo
        + watched  # T-6 flags alone
    )
    return len(spec.points) * per_point + len(spec.move_c)


def family_spec(spec: WatchConfirmSpec, record: Mapping | None = None) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read. A protocol-1 body
    holds `record`, its day-cap record (`day_cap.cap_record`), betting.yaml's research cap
    without; a protocol-2 body none (#1162)."""
    stack = spec.stack
    level = mining._ci_level()
    run = rule_variants(spec)
    grid_flat = FLAT_STEM if spec.flat_only else ""  # #1065: "" keeps #1045's text
    body = {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "stack": {
            "family_id": stack.family_id,
            "member": stack.stack,
            "spec_hash": _spec_hash(ensemble.spec_body(stack, flat_only=spec.flat_only)),
            "members": list(stack.members),
            "present": "the members with an export at every checkpoint "
            "(ensemble.present_members), as the stack itself; a missing one is in the report",
            "method": ensemble.METHOD,
            "folds": ensemble.FOLD_POLICY,
        },
        "points": [{"ridge": r, "quadratic": q} for r, q in spec.points],
        "grid_members": f"features/japan/members/{stack.stack}{grid_flat}_r<ridge>q<0|1>-t<k>"
        ".parquet, "
        "the member format, member_fold and member_train_end the stack fold's; the stack's own "
        "member is untouched",
        "checkpoints": {"watch": WATCH, "confirm": CONFIRM},
        "ratio": "p / exp(ln_q_proj) at the checkpoint",
        "move": "m = ln_q_proj(T-6) - ln_q_proj(T-11), on the runners at both",
        "rules": {
            "fixed_k": "Win on every runner at ratio >= k, per point and checkpoint",
            "walk_forward": "per stack fold (member_fold, ISO order) the k of k_grid with the best "
            "objective over the earlier folds' bets at ratio >= k, among the ks with at least "
            "n_min bets there; no bet in a fold without one (the first always); objective 'mean' "
            "the return per 100 yen, 'lower' its one-sided meeting-bootstrap lower bound "
            "(multinomial meeting weights, n_boot, seed, level); the picks on the record",
            "rank": "each race's top ratio (ties to the lower horse_id) when it is >= the fold's "
            "walk-forward k picked on those top runners, each objective",
            "watch_confirm": "watch at T-11 (ratio >= k_w), Win decided at T-6 on the watched "
            "runners that pass the confirmation; k_w each of watch_k or the T-11 walk-forward "
            "k (objective mean) of the same point",
            "confirm": [name for name, _, _ in _confirms(spec)],
            "pairing": "each watch_confirm and placebo variant less its watch-only (the same k_w, "
            "no confirmation) on the races the watch bet, one meeting bootstrap for both sides "
            "(member_filter.paired_gain)",
        },
        "comparators": {
            "crowd_move": "Win on every runner with m > c, no model, each c of move_c",
            "placebo": "p permuted among each race's runners at T-11 (numpy default_rng(seed), "
            "the races and runners in sorted order), then every watch_confirm variant, the "
            "walk-forward k_w picked on the shuffled p",
            "t6_flags": "Win on every runner on both boards with T-6 ratio >= k_w, each k_w",
        },
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "watch_k": list(spec.watch_k),
        "move_c": list(spec.move_c),
        "why_t6": "descriptive, not ranked: per point and k_w the share of the T-11 flags, the "
        "T-6 flags and every runner with m < 0, the T-6 flags by the sign of m and the Pearson "
        "correlation of the T-11 and T-6 ratios",
        "bets": f"Win {int(STAKE)} yen per bet settled at win_dividend",
        "bootstrap": {
            "unit": "meeting",
            "level": level,
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "selection": "predicted_final@T-<decision checkpoint>: T-11 or T-6 for (a) to (c), T-6 "
        "for watch_confirm, crowd_move, placebo and t6_flags",
        "ledger": f"every bet of every variant, columns {list(LEDGER_COLUMNS)} (#1023's), at "
        "reports/ledgers/<family_id>-<spec_hash[:12]>.parquet under the data directory",
        "holdout": "is_holdout_day days are dropped before any read; LockedHoldout never opened",
        "exploratory_reads": [dict(r) for r in EXPLORATORY_READS],
        "variants": {"run": run, "exploratory": EXPLORED, "searched": run + EXPLORED},
        "leaderboard": f"one Win row per variant '{spec.family_id}/<variant>', withheld (D21), "
        "variants searched the family's size plus the exploratory reads; one descriptive row "
        "per pairing '<variant>/vs-watch-only'",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }
    if spec.flat_only:  # #1065; absent otherwise, so #1045's spec is unchanged
        body["flat_only"] = True
    if spec.protocol == 1:  # #1162
        body |= day_cap.cap_record() if record is None else record
    if spec.protocol == 2:  # #1141; absent otherwise, so the protocol-1 specs are unchanged
        body["bets"] = f"Win {int(spec.stake_yen)} yen per bet settled at win_dividend"
        # #1148: the nulls, uncapped
        p2 = nulls.spec_body(spec, objective=P2_OBJECTIVE, descriptive=P2_DESCRIPTIVE, ledger=True)
        body |= protocol_body(spec) | p2
    return body


def freeze(registry: Registry, spec: WatchConfirmSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: WatchConfirmSpec, *, placebo: bool = False) -> str:
    family = placebo_family_id(spec) if placebo else spec.family_id
    record = day_cap.cap_record(registry.frozen_spec(family))  # #1162: the frozen body's own
    body = placebo_family_spec(spec, record) if placebo else family_spec(spec, record)
    held = registry.frozen_spec_hash(family)
    if held is None or held != _spec_hash(body):
        flag = (" --placebo" if placebo else "") + ("" if spec.flat_only else " --no-flat-only")
        raise FamilyNotFrozen(
            f"{family} is not frozen with this spec: run `horsetrack japan watch-confirm "
            f"freeze{flag}` first; nothing was read"
        )
    return held


def placebo_family_id(spec: WatchConfirmSpec) -> str:
    """The placebo family of `spec` (#1064): `PLACEBO_FAMILY`, or `PLACEBO_FAMILY` + `-flat` for
    a flat-only spec (#1065), never #1045's placebo; `P2_PLACEBO_FAMILY` for protocol 2."""
    base = PLACEBO_FAMILY if spec.protocol == 1 else P2_PLACEBO_FAMILY
    return f"{base}{ensemble.FLAT if spec.flat_only else ''}"


def placebo_variants(spec: WatchConfirmSpec) -> int:
    """#1045's watch-and-confirm variant count: points x (watch_k and the walk-forward k_w) x
    the confirmations."""
    return len(spec.points) * len(_watch_ks(spec)) * len(_confirms(spec))


def placebo_family_spec(spec: WatchConfirmSpec, record: Mapping | None = None) -> dict:
    """The plain-JSON spec of `PLACEBO_FAMILY` (#1064) for #1045's `spec`: `placebo_full` before
    every (d) variant on the same stack, points and grids, frozen before any scored read;
    `record` as `family_spec`'s, the family named by 'of' built with it too."""
    record = day_cap.cap_record() if record is None else record
    body = family_spec(spec, record)
    run = placebo_variants(spec)
    pid = placebo_family_id(spec)
    placebo = {
        "family_id": pid,
        "ticket": PLACEBO_TICKET,
        "hypothesis": "with the stack's residual against the crowd permuted within each race, "
        "one permutation at T-11 and T-6, no watch-and-confirm variant returns more than the "
        "real model's; the null each #1045 watch_confirm row is read against",
        "of": {"family_id": spec.family_id, "spec_hash": _spec_hash(body)},
        "stack": body["stack"],
        "points": body["points"],
        "grid_members": "the points refitted out of fold as in the family named by 'of', the "
        "grid member files read by neither and never rewritten",
        "checkpoints": body["checkpoints"],
        "ratio": body["ratio"],
        "move": body["move"],
        "placebo_full": "per race one permutation of its runners on both boards (numpy "
        "default_rng(seed), the races and runners in sorted order) moves the residual "
        "ln(p / q_proj) across them, the same permutation at T-11 and at T-6; each checkpoint's "
        "p is exp(ln_q_proj + the permuted residual), renormalised per race x checkpoint; a "
        "runner on one board only keeps its residual. The placebo's T-6 flag is another "
        "runner's, never the real model's",
        "rules": {
            "watch_confirm": body["rules"]["watch_confirm"] + ", on the placebo's p at both "
            "checkpoints; the walk-forward k_w picked on the placebo's T-11 rows",
            "confirm": body["rules"]["confirm"],
            "pairing": "each variant less the placebo's watch-only (the same k_w, no "
            "confirmation) on the races the watch bet (member_filter.paired_gain)",
        },
        "k_grid": body["k_grid"],
        "n_min": body["n_min"],
        "watch_k": body["watch_k"],
        "move_c": body["move_c"],
        "bets": body["bets"],
        "bootstrap": body["bootstrap"],
        "selection": "predicted_final@T-6",
        "ledger": f"every bet, columns {list(LEDGER_COLUMNS)}, placebo True, at "
        "reports/ledgers/<family_id>-<spec_hash[:12]>.parquet under the data directory",
        "holdout": body["holdout"],
        "variants": {"run": run, "exploratory": 0, "searched": run},
        "leaderboard": f"one comparator Win row per variant '{pid}/<variant>', "
        "withheld (D21); one descriptive row per pairing '<variant>/vs-watch-only'",
        "verdicts": body["verdicts"],
    }
    if spec.flat_only:  # #1065; absent otherwise, so #1064's spec is unchanged
        placebo["flat_only"] = True
    if spec.protocol == 1:  # #1162
        placebo |= record
    if spec.protocol == 2:  # #1141; absent otherwise
        placebo["ticket"] = PROTOCOL_TICKET
        placebo |= protocol_body(spec)
        # #1148: scored uncapped like the family it is the null of; its rows need no null
        p2 = nulls.spec_body(
            spec, objective=P2_PLACEBO_OBJECTIVE, descriptive=P2_DESCRIPTIVE, ledger=True
        )
        placebo |= {k: v for k, v in p2.items() if k != "nulls"}
    return placebo


def freeze_placebo(registry: Registry, spec: WatchConfirmSpec) -> str:
    """Freeze `placebo_family_spec(spec)` on `placebo_family_id(spec)`; returns the spec hash."""
    return registry.freeze_family(placebo_family_id(spec), placebo_family_spec(spec))


# --------------------------------------------------------------------------- the rules


def _ratio(rows: pd.DataFrame) -> np.ndarray:
    return rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))


def _paid(rows: pd.DataFrame) -> np.ndarray:
    """Each row's return per 100 yen staked (`mining.win_payout`): its win_dividend when it won,
    the stake back (100) on a runner scratched after the decision (`starter` False, #1067), else
    0."""
    return mining.win_payout(rows)[0]


def _bets(table: pd.DataFrame, stake: float = STAKE) -> pd.DataFrame:
    """`table`'s rows as Win bets of `stake` yen (`STAKE`, 100, unless a protocol-2 spec's), with
    stake, payout and refund (as mining.win_bets's)."""
    paid, refund = mining.win_payout(table)
    stake = float(stake)
    return table.assign(stake=stake, payout=paid * stake / 100.0, refund=refund).reset_index(
        drop=True
    )


_CARRIED = (
    "meeting_id",
    "race_date",
    "won",
    "win_dividend",
    "member_fold",
    mining.STARTER,
    *day_cap.SPINE,
)


def _keys(table: pd.DataFrame) -> dict[str, np.ndarray]:
    return {c: table[c].astype(str).to_numpy(dtype=object) for c in ("race_id", "horse_id")}


def _paired(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per runner on both boards: the T-11 row's keys and outcome columns, ratio_11,
    ratio_6 and m. Reads only the rows at T-11 and T-6, and p and ln_q_proj there."""
    checkpoint = rows["checkpoint"].to_numpy()
    t11, t6 = rows.loc[checkpoint == WATCH], rows.loc[checkpoint == CONFIRM]
    carry = [c for c in _CARRIED if c in rows.columns]
    left = pd.DataFrame(
        {
            **_keys(t11),
            **{c: t11[c].to_numpy() for c in carry},
            "ratio_11": _ratio(t11),
            "ln_11": t11["ln_q_proj"].to_numpy(dtype=float),
        }
    )
    right = pd.DataFrame(
        {**_keys(t6), "ratio_6": _ratio(t6), "ln_6": t6["ln_q_proj"].to_numpy(dtype=float)}
    )
    key = {"race_id": object, "horse_id": object}
    both = left.astype(key).merge(
        right.astype(key), on=["race_id", "horse_id"], how="inner", validate="one_to_one"
    )
    both["m"] = both["ln_6"].to_numpy(dtype=float) - both["ln_11"].to_numpy(dtype=float)
    return both.drop(columns=["ln_11", "ln_6"])


def _confirmed(both: pd.DataFrame, k_w, c: float | None, still: bool) -> np.ndarray:
    """The watched runners (ratio_11 >= k_w, a number or one per row, NaN never) that pass."""
    k = np.broadcast_to(np.asarray(k_w, dtype=float), (len(both),))
    keep = both["ratio_11"].to_numpy(dtype=float) >= k
    if c is not None:
        keep &= both["m"].to_numpy(dtype=float) > c
    if still:
        keep &= both["ratio_6"].to_numpy(dtype=float) >= k
    return keep


def watch_confirm_bets(
    rows: pd.DataFrame, *, k_w: float, c: float | None = None, still_flagged: bool = False
) -> pd.DataFrame:
    """Win bets on the runners watched at T-11 (ratio >= k_w) that at T-6 moved m > c (when `c`
    is set) and are still flagged (T-6 ratio >= k_w, when `still_flagged`); neither, the watch
    alone. Columns of the paired runners plus stake and payout."""
    both = _paired(rows)
    return _bets(both.loc[_confirmed(both, k_w, c, still_flagged)])


def crowd_move_bets(rows: pd.DataFrame, *, c: float) -> pd.DataFrame:
    """Win bets on every runner on both boards with m > c, whatever its p."""
    both = _paired(rows)
    return _bets(both.loc[both["m"].to_numpy(dtype=float) > c])


def shuffled_p(rows: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    """The rows with p at T-11 permuted among the runners of each race (the races and runners
    taken in sorted order, numpy default_rng(seed)); every other value unchanged."""
    out = rows.copy()
    at = np.flatnonzero(rows["checkpoint"].to_numpy() == WATCH)
    if not len(at):
        return out
    race = pd.factorize(rows["race_id"].astype(str).to_numpy()[at], sort=True)[0]
    horse = pd.factorize(rows["horse_id"].astype(str).to_numpy()[at], sort=True)[0]
    canon = np.lexsort((horse, race))
    u = np.random.default_rng(seed).random(len(at))
    moved = canon[np.lexsort((u, race[canon]))]
    p = rows["p"].to_numpy(dtype=float)
    new = p.copy()
    new[at[canon]] = p[at[moved]]
    out["p"] = new
    return out


def placebo_full(rows: pd.DataFrame, *, seed: int, columns: Sequence[str] = ("p",)) -> pd.DataFrame:
    """The full-model placebo (#1064): per race one permutation of its runners on both boards
    (the races and runners in sorted order, numpy default_rng(seed)) moves the residual
    ln(p / q_proj) across them, the same permutation at T-11 and T-6; each checkpoint's p is
    exp(ln_q_proj + the permuted residual) renormalised per race x checkpoint. A runner on one
    board only keeps its residual; rows of other checkpoints and every other column unchanged.
    #1148: each of `columns` is a p, every one moved by the same permutation (several policies'
    p on the same runners, one permutation per seed)."""
    out = rows.copy()
    cp = rows["checkpoint"].to_numpy()
    index = {
        c: pd.DataFrame(
            {
                "race_id": rows["race_id"].astype(str).to_numpy(dtype=object)[at],
                "horse_id": rows["horse_id"].astype(str).to_numpy(dtype=object)[at],
                f"i{c}": at,
            }
        )
        for c in CHECKPOINTS
        for at in [np.flatnonzero(cp == c)]
    }
    both = index[WATCH].merge(index[CONFIRM], on=["race_id", "horse_id"], validate="one_to_one")
    both = both.sort_values(["race_id", "horse_id"], ignore_index=True)
    race = pd.factorize(both["race_id"].to_numpy(dtype=object), sort=True)[0]
    u = np.random.default_rng(seed).random(len(both))
    source = np.lexsort((u, race))  # within each race's block, its runners in the order of u
    board = np.flatnonzero(np.isin(cp, CHECKPOINTS))
    ln_q = rows["ln_q_proj"].to_numpy(dtype=float)
    races = rows["race_id"].astype(str).to_numpy(dtype=object)[board]
    for column in columns:
        resid = np.log(rows[column].to_numpy(dtype=float)) - ln_q
        new = resid.copy()
        for c in CHECKPOINTS:
            at = both[f"i{c}"].to_numpy(dtype=np.int64)
            new[at] = resid[at[source]]
        table = pd.DataFrame({"race": races, "cp": cp[board], "ln_p": ln_q[board] + new[board]})
        groups = table.groupby(["race", "cp"], sort=False)["ln_p"]
        table["e"] = np.exp(table["ln_p"] - groups.transform("max"))
        total = table.groupby(["race", "cp"], sort=False)["e"].transform("sum")
        p = rows[column].to_numpy(dtype=float).copy()
        p[board] = (table["e"] / total).to_numpy(dtype=float)
        out[column] = p
    return out


def _why(both: pd.DataFrame, k: float) -> dict:
    m = both["m"].to_numpy(dtype=float)
    r11, r6 = both["ratio_11"].to_numpy(dtype=float), both["ratio_6"].to_numpy(dtype=float)
    falling, f11, f6 = m < 0, r11 >= k, r6 >= k

    def share(mask: np.ndarray) -> float:
        return float(falling[mask].mean()) if mask.any() else math.nan

    corr = float(np.corrcoef(r11, r6)[0, 1]) if len(both) > 1 else math.nan
    return {
        "k": float(k),
        "runners": len(both),
        "t11_flags": int(f11.sum()),
        "t6_flags": int(f6.sum()),
        "falling_share_t11_flags": share(f11),
        "falling_share_t6_flags": share(f6),
        "falling_share_all": share(np.ones(len(both), dtype=bool)),
        "t6_flags_rising": int((f6 & (m > 0)).sum()),
        "t6_flags_falling": int((f6 & falling).sum()),
        "ratio_corr": corr,
    }


def why_t6(rows: pd.DataFrame, *, k: float) -> dict:
    """The descriptive 'why T-6' figures at k (module docstring): the share of the T-11 flags, of
    the T-6 flags and of every runner with m < 0, the T-6 flags with m > 0 and m < 0, and the
    correlation of the T-11 and T-6 ratios over the runners at both."""
    return _why(_paired(rows), k)


def _lower_bounds(flags, paid, meetings, *, n_boot: int, level: float, seed: int) -> np.ndarray:
    """Per k (a column of `flags`), the one-sided meeting-bootstrap lower bound of the return
    per 100 yen of its bets: multinomial meeting weights shared by every k."""
    codes, uniques = pd.factorize(meetings)
    m = len(uniques)
    sums = np.column_stack(
        [np.bincount(codes, weights=paid * f, minlength=m) for f in flags.T.astype(float)]
    )
    counts = np.column_stack(
        [np.bincount(codes, weights=f, minlength=m) for f in flags.T.astype(float)]
    )
    w = np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), size=n_boot).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = (w @ sums) / (w @ counts)
    out = np.full(flags.shape[1], np.nan)
    for j in range(flags.shape[1]):
        finite = reps[:, j][np.isfinite(reps[:, j])]
        if finite.size:
            out[j] = float(np.quantile(finite, 1 - level))
    return out


def race_days(values) -> np.ndarray:
    """Each row's race day as datetime64[D]."""
    return mining._row_days(pd.Series(np.asarray(values, dtype=object)))


def readable(
    labels: np.ndarray, days: np.ndarray | None, fold: str, train_ends: Mapping | None
) -> np.ndarray:
    """#1141: the rows a selection step for `fold` may read: the earlier folds' (label < fold),
    and with `train_ends` (fold label -> its `core.eval.folds.Fold.train_end`) only those on race
    days at or before the fold's train_end. A fold `train_ends` does not name is a ValueError."""
    earlier = labels < fold
    if train_ends is None:
        return earlier
    if fold not in train_ends:
        raise ValueError(f"no train_end for the fold {fold}: the embargo cannot be applied")
    return earlier & (days <= np.datetime64(mining._as_day(train_ends[fold]), "D"))


def fold_train_ends(*exports: pd.DataFrame) -> dict[str, date]:
    """#1141: fold label -> its train_end from member exports (member_fold, member_train_end, the
    stack fold's `Fold.train_end`), the earliest where the exports differ (T-11's and T-6's)."""
    out: dict[str, date] = {}
    for export in exports:
        pairs = export[["member_fold", "member_train_end"]].dropna().drop_duplicates()
        for fold, end in zip(pairs["member_fold"], pairs["member_train_end"], strict=True):
            day = mining._as_day(pd.Timestamp(end))
            out[str(fold)] = min(out.get(str(fold), day), day)
    return out


def walk_forward_k(
    rows: pd.DataFrame,
    *,
    ks: Sequence[float],
    n_min: int = N_MIN,
    objective: str = "mean",
    n_boot: int = 1000,
    seed: int = TICKET,
    train_ends: Mapping[str, date] | None = None,
) -> pd.DataFrame:
    """Per fold (member_fold, in ISO order) the k of `ks` with the best objective over the
    earlier folds' bets at ratio >= k, among the ks with at least `n_min` bets there (the first
    of `ks` on a tie); NaN when none qualifies, the first fold always. Columns member_fold, k.
    With `train_ends` (#1141) a fold reads only the earlier folds' rows on race days at or before
    its own train_end (`readable`)."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    grid = np.asarray([float(k) for k in ks], dtype=float)
    labels = rows["member_fold"].astype(str).to_numpy(dtype=object)
    codes, folds = pd.factorize(labels, sort=True)
    days = race_days(rows["race_date"]) if train_ends is not None else None
    flags = _ratio(rows)[:, None] >= grid[None, :]
    paid = _paid(rows)
    meetings = rows["meeting_id"].astype(str).to_numpy(dtype=object) if len(rows) else None
    level = mining._ci_level()
    picks = np.full(len(folds), np.nan)
    for i in range(len(folds)):
        earlier = readable(labels, days, str(folds[i]), train_ends)
        n = flags[earlier].sum(axis=0)
        ok = np.flatnonzero(n >= max(int(n_min), 1))
        if not ok.size:
            continue
        if objective == "mean":
            score = (flags[earlier] * paid[earlier, None]).sum(axis=0) / np.maximum(n, 1)
        else:
            score = _lower_bounds(
                flags[earlier],
                paid[earlier],
                meetings[earlier],
                n_boot=n_boot,
                level=level,
                seed=seed,
            )
        best = None
        for j in ok:
            if math.isfinite(score[j]) and (best is None or score[j] > score[best]):
                best = j
        if best is not None:
            picks[i] = grid[best]
    return pd.DataFrame({"member_fold": pd.Series(list(folds), dtype=object), "k": picks})


def _fold_k(labels: pd.Series, picks: pd.DataFrame) -> np.ndarray:
    """Each row's k from its fold's pick (NaN without one)."""
    table = dict(zip(picks["member_fold"].astype(str), picks["k"].astype(float), strict=True))
    return np.array([table.get(f, math.nan) for f in labels.astype(str)], dtype=float)


def _picks_param(picks: pd.DataFrame) -> dict[str, float | None]:
    return {
        str(f): (None if not math.isfinite(k) else float(k))
        for f, k in zip(picks["member_fold"], picks["k"].astype(float), strict=True)
    }


def _top(rows: pd.DataFrame) -> pd.DataFrame:
    """Each race's runner with the highest ratio (ties to the lower horse_id)."""
    ranked = rows.assign(_ratio=_ratio(rows), _race=rows["race_id"].astype(str).to_numpy(object))
    ranked = ranked.assign(_horse=ranked["horse_id"].astype(str).to_numpy(object))
    ranked = ranked.sort_values(["_race", "_ratio", "_horse"], ascending=[True, False, True])
    top = ranked.drop_duplicates("_race")
    return top.drop(columns=["_ratio", "_race", "_horse"]).reset_index(drop=True)


# --------------------------------------------------------------------------- the grid of stacks


def _refuse_holdout(frame: pd.DataFrame) -> None:
    days = [mining._as_day(v) for v in pd.unique(frame["race_date"])]
    held = sorted(d for d in days if is_holdout_day(COUNTRY, d))
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")


def _development(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The frame without its holdout days' rows, and how many days were dropped."""
    values = pd.unique(frame["race_date"])
    held = [v for v in values if is_holdout_day(COUNTRY, mining._as_day(v))]
    if not held:
        return frame, 0
    return frame.loc[~frame["race_date"].isin(held).to_numpy()], len(held)


def _stem(stack: str, ridge: float, quadratic: bool, flat: bool = False) -> str:
    """The grid point's member stem; a flat-only run's (#1065) its own, `<stack>_flat_r..q..`."""
    return f"{stack}{FLAT_STEM if flat else ''}_{_label(ridge, quadratic)}"


def _label(ridge: float, quadratic: bool) -> str:
    return f"r{float(ridge):g}q{int(bool(quadratic))}"


@dataclass(frozen=True, eq=False)
class _GridPoint:
    """One point at one checkpoint: its scored rows (race_id, horse_id, meeting_id, race_date,
    checkpoint, ln_q_proj, won, win_dividend, starter, p, member_fold), its export and its
    diagnostics."""

    ridge: float
    quadratic: bool
    checkpoint: int
    member: str
    rows: pd.DataFrame
    export: pd.DataFrame
    path: Path
    gain: float
    failed: list[str]


_ROW_COLUMNS = (
    "race_id",
    "horse_id",
    "meeting_id",
    "race_date",
    "checkpoint",
    "ln_q_proj",
    "won",
    "win_dividend",
    mining.STARTER,
)


def _prepare(member_files, frame: pd.DataFrame, spec: ensemble.EnsembleSpec):
    """The stack on its members present (and the missing ones) and its level 2 per checkpoint."""
    _refuse_holdout(frame)
    present, missing = ensemble.present_members(member_files, spec)
    return present, missing, ensemble._levels(member_files, frame, present)


def _points(
    levels,
    spec: ensemble.EnsembleSpec,
    ridge: float,
    quadratic: bool,
    write=True,
    *,
    flat: bool = False,
):
    """The point's out-of-fold p at each checkpoint, each written as its own member (`write`;
    `flat`: under the flat-only stem, never over #1045's)."""
    stem = _stem(spec.stack, ridge, quadratic, flat)
    for level in levels:
        cp = level.checkpoint
        data = ensemble._stems(level.level2, spec, cp)
        p, failed = ensemble._oof(data, level.level2.folds, spec.members, ridge, quadratic)
        export = ensemble._export(data, p, level, stem)
        name = f"{stem}-t{cp}"
        path = ensemble._members_dir() / f"{name}.parquet"
        if write:
            path = mining._write_member(export, path)
        keep = np.isfinite(p)
        # the day cap's order (#1066) and the decision board's Win price (#1148), when carried
        spine = [c for c in (*day_cap.SPINE, WIN_ODDS) if c in data.columns]
        rows = data.loc[keep, [*_ROW_COLUMNS, *spine]].assign(
            p=p[keep], member_fold=export["member_fold"].astype(str).to_numpy(dtype=object)
        )
        gain = ensemble._gain(ensemble._scored_rows(data, p))
        yield _GridPoint(
            ridge, quadratic, cp, name, rows.reset_index(drop=True), export, path, gain, failed
        )
        del data


def oof_grid(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: ensemble.EnsembleSpec,
    points: Sequence[tuple[float, bool]],
) -> pd.DataFrame:
    """The stack's out-of-fold p per (ridge, quadratic) point and checkpoint (module docstring):
    one row per scored race x horse x checkpoint x point with race_id, horse_id, checkpoint,
    ridge, quadratic, member, p, member_fold and member_train_end; each point written privately
    as its own member."""
    present, _, levels = _prepare(member_files, frame, spec)
    parts = []
    for ridge, quadratic in points:
        for point in _points(levels, present, float(ridge), bool(quadratic)):
            export = point.export
            parts.append(
                export[
                    ["race_id", "horse_id", "member", "p", "member_fold", "member_train_end"]
                ].assign(checkpoint=point.checkpoint, ridge=point.ridge, quadratic=point.quadratic)
            )
    columns = ["race_id", "horse_id", "checkpoint", "ridge", "quadratic", "member", "p"]
    columns += ["member_fold", "member_train_end"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


# --------------------------------------------------------------------------- the ledger


def _refuse_repo(path: Path) -> None:
    if is_inside(path, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{path} is inside the repository and the ledger is built on {mining.SOURCES} (D21)"
        )


def write_ledger(ledger: pd.DataFrame, path: Path | str) -> Path:
    """Write the ledger (`LEDGER_COLUMNS`) as parquet at `path`, atomically; a path inside the
    repository is `LicensedOutputInRepo` and nothing is created."""
    path = Path(path)
    _refuse_repo(path)
    if tuple(ledger.columns) != LEDGER_COLUMNS:
        raise ValueError(
            f"the ledger's columns must be {LEDGER_COLUMNS}, got {list(ledger.columns)}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    ledger.reset_index(drop=True).to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


class _Ledger:
    """The run's ledger, written a batch at a time to a temporary file and moved into place."""

    def __init__(self, path: Path, family_id: str) -> None:
        _refuse_repo(path)
        self.path, self.family_id, self.rows = path, family_id, 0
        self._tmp = path.with_name(f".{path.name}.tmp")
        self._parts: list[pa.Table] = []
        self._held = 0
        self._writer: pq.ParquetWriter | None = None

    def add(self, option: str, bets: pd.DataFrame, checkpoint: int, placebo: bool) -> None:
        n = len(bets)
        if not n:
            return
        self._parts.append(
            pa.table(
                {
                    "family_id": pa.array([self.family_id] * n, pa.string()),
                    "option_id": pa.array([option] * n, pa.string()),
                    "race_id": pa.array(bets["race_id"].astype(str).tolist(), pa.string()),
                    "race_date": pa.array(mining._row_days(bets["race_date"]), pa.date32()),
                    "meeting_id": pa.array(bets["meeting_id"].astype(str).tolist(), pa.string()),
                    "checkpoint": pa.array(np.full(n, checkpoint, dtype=np.int64)),
                    "pool": pa.array([POOL] * n, pa.string()),
                    "combination": pa.array(bets["horse_id"].astype(str).tolist(), pa.string()),
                    "stake": pa.array(bets["stake"].to_numpy(dtype=float)),
                    "paid": pa.array(bets["payout"].to_numpy(dtype=float)),
                    "placebo": pa.array(np.full(n, placebo, dtype=bool)),
                },
                schema=LEDGER_SCHEMA,
            )
        )
        self._held += n
        self.rows += n
        if self._held >= 500_000:
            self._flush()

    def _flush(self) -> None:
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self._tmp, LEDGER_SCHEMA)
        if self._parts:
            self._writer.write_table(pa.concat_tables(self._parts))
        self._parts, self._held = [], 0

    def close(self) -> Path:
        self._flush()
        self._writer.close()
        self._tmp.replace(self.path)
        return self.path

    def discard(self) -> None:
        if self._writer is not None:
            self._writer.close()
        self._tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class WatchResult:
    """One row per variant (`table`), the 'why T-6' table, the grid members written, the report,
    the ledger, the stack's missing members and the run's counts."""

    table: pd.DataFrame
    why: pd.DataFrame
    members: dict[str, Path]
    report: Path
    ledger: Path
    missing: dict[str, str]
    counts: dict[str, int]


@dataclass
class _Variant:
    variant: str
    rule: str
    checkpoint: int
    params: dict
    summary: dict
    pairing: Gain | None = None
    paired_races: int = 0
    error: str = ""


def _settle(bets: pd.DataFrame, *, n_boot: int, level: float, seed: int) -> dict:
    """The bets' number, refunds and meetings, return per 100 yen and one-sided meeting-bootstrap
    bounds (mining._settle's, on any set of bets)."""
    if bets.empty:
        return dict(mining._NO_BET)
    stake = bets["stake"].to_numpy(dtype=float)
    payout = bets["payout"].to_numpy(dtype=float)
    index = pd.RangeIndex(len(bets))
    interval = paired_bootstrap(
        pd.Series(100.0 * payout / stake, index=index),
        pd.Series(bets["meeting_id"].astype(str).to_numpy(dtype=object), index=index),
        n_boot=n_boot,
        level=level,
        seed=seed,
    )
    refund = (
        bets["refund"].to_numpy(dtype=bool)
        if "refund" in bets.columns
        else np.zeros(len(bets), dtype=bool)
    )
    return {
        "n_bets": len(bets),
        "n_refunds": int(refund.sum()),
        "n_meetings": int(bets["meeting_id"].nunique()),
        "return_per_100": 100.0 * float(payout.sum()) / float(stake.sum()),
        "ci_lo": interval.lo,
        "ci_hi": interval.hi,
    }


def _pair(watch: pd.DataFrame, confirm: pd.DataFrame, spec, level: float) -> tuple[Gain, int]:
    """The confirmation's return less watch-only's on the races the watch bet."""
    if watch.empty:
        return Gain(None, None, None), 0
    sums = ["stake", "payout"]
    w = watch.assign(meeting_id=watch["meeting_id"].astype(str).to_numpy(object))
    c = confirm.assign(meeting_id=confirm["meeting_id"].astype(str).to_numpy(object))
    w = w.groupby("meeting_id", sort=True)[sums].sum()
    c = c.groupby("meeting_id")[sums].sum().reindex(w.index, fill_value=0.0)
    per_meeting = zip(w.index, w["stake"], w["payout"], c["stake"], c["payout"], strict=True)
    gain = paired_gain(per_meeting, seed=spec.seed, n_boot=spec.n_boot, level=level)
    return gain, int(watch["race_id"].nunique())


class _Study:
    """The variants of one run, each settled, its bets in the ledger."""

    def __init__(self, spec: WatchConfirmSpec, ledger: _Ledger, level: float) -> None:
        self.spec, self.ledger, self.level = spec, ledger, level
        self.variants: list[_Variant] = []
        # a spec of another family (absorption_interactions') has no cap of its own: the default
        self.cap_yen = getattr(spec, "day_cap_yen", day_cap.CAP_YEN)
        # #1148: protocol 2 scores every bet, the cap descriptive, and records the nulls
        self.uncapped = getattr(spec, "protocol", 1) == 2

    def add(
        self,
        variant: str,
        rule: str,
        checkpoint: int,
        params: dict,
        make,
        by: str = "p",
        pool: nulls.OddsPool | None = None,
    ) -> pd.DataFrame:
        """Settle `make()`'s bets as one variant, capped per race day first (decided at post -
        `checkpoint`, a race's tickets by the higher `by`: the ratio p / q_proj for "p", else that
        column); a failure is a failed variant (the run goes on). Returns the uncapped bets
        (empty on a failure), which the descriptive pairing reads. Protocol 2 (#1148): every
        bet scored and in the ledger, the capped figures descriptive (`nulls.uncapped_summary`;
        one the cap cannot order fails no variant, `nulls.descriptive_cap`), and with `pool` (the
        decision checkpoint's candidates) a Win policy's odds-matched null."""
        spec = self.spec
        try:
            bets = make()
            ratio = _ratio(bets) if by == "p" else bets[by].to_numpy(dtype=float)
            cap = nulls.descriptive_cap if self.uncapped else day_cap.cap_bets
            capped = cap(bets, checkpoint=checkpoint, ratio=ratio, cap_yen=self.cap_yen)
            if self.uncapped:
                kept = bets.reset_index(drop=True)
                summary = nulls.uncapped_summary(
                    bets, capped, n_boot=spec.n_boot, level=self.level, seed=spec.seed
                )
                if pool is not None and rule not in PLACEBO_RULES:
                    own = float(summary["return_per_100"])
                    null = pool.entry(kept, seeds=spec.null_seeds, own=own)
                    params = params | {"nulls": {"odds_matched": null}}
            else:
                kept = capped.bets.reset_index(drop=True)
                summary = _settle(kept, n_boot=spec.n_boot, level=self.level, seed=spec.seed)
                summary |= mining.cap_figures(bets, capped)
        except Exception as exc:  # a variant that cannot be settled is a failed record
            error = f"{type(exc).__name__}: {exc}"
            failed = dict(mining._NO_BET) | mining.NO_CAP | (nulls.NO_P2 if self.uncapped else {})
            self.variants.append(_Variant(variant, rule, checkpoint, params, failed, error=error))
            return pd.DataFrame(columns=["race_id", "meeting_id", "stake", "payout"])
        self.variants.append(_Variant(variant, rule, checkpoint, params, summary))
        option = f"{spec.family_id}/{variant}"
        self.ledger.add(option, kept, checkpoint, placebo=rule in PLACEBO_RULES)
        return bets

    def pair(self, watch: pd.DataFrame, bets: pd.DataFrame) -> None:
        last = self.variants[-1]
        if last.error:
            return
        last.pairing, last.paired_races = _pair(watch, bets, self.spec, self.level)


def _texts(member: str, cp: int, spec: WatchConfirmSpec) -> dict:
    wf = (
        f"each fold's walk-forward k (the k of {len(spec.k_grid)} with the best {{objective}} on "
        f"the earlier folds' bets, >= {spec.n_min} of them)"
    )
    return {
        "wf": wf,
        "objective": {"mean": "return per ¥100", "lower": "one-sided lower bound"},
        "base": f"{member}: Win ¥100 on",
        "cp": f"at T-{cp}",
    }


def _kw_text(kw: str) -> str:
    return "the T-11 walk-forward k (mean)" if kw == "wf" else kw


def _confirm_text(c: float | None, still: bool) -> str:
    parts = []
    if still:
        parts.append("still at T-6 ratio >= k_w")
    if c is not None:
        parts.append(f"whose ln q_proj rose by more than {c:g} from T-11")
    return " and ".join(parts)


_PREFIXES = {
    "placebo": "placebo: p shuffled within race at T-11; ",
    "placebo_full": "placebo_full: ln(p / q_proj) permuted within race, one permutation at T-11 "
    "and T-6; ",
}


@dataclass
class _Rule:
    """One variant to settle: its params, its bets (`make`), the column a race's tickets are
    ordered by under the day cap (`by`) and, for a confirmation, the watch-only bets it pairs
    with (`watch`)."""

    variant: str
    rule: str
    checkpoint: int
    params: dict
    make: Callable[[], pd.DataFrame]
    by: str = "p"
    watch: pd.DataFrame | None = None


def _add(study: _Study, rules: Iterable[_Rule], pools: Mapping | None = None) -> None:
    """Settle each rule as one variant of `study` (with its checkpoint's odds pool, #1148) and
    pair a confirmation with its watch-only."""
    for r in rules:
        pool = None if pools is None else pools.get(r.checkpoint)
        bets = study.add(r.variant, r.rule, r.checkpoint, r.params, r.make, by=r.by, pool=pool)
        if r.watch is not None:
            study.pair(r.watch, bets)


def _watch_rules(spec, rule, both, picks, kw, label, base, members) -> Iterator[_Rule]:
    """Every confirmation of one watch threshold `kw` (a number, or 'wf' the fold's pick in
    `picks`) on the paired runners `both`, each paired with its watch-only."""
    k_w = _fold_k(both["member_fold"], picks) if kw == "wf" else float(kw)
    stake = spec.stake_yen
    watch = _bets(both.loc[_confirmed(both, k_w, None, False)], stake)
    prefix = _PREFIXES.get(rule, "")
    for name, c, still in _confirms(spec):
        params = base | {
            "members": members,
            "k_w": "walk_forward" if kw == "wf" else float(kw),
            "c": c,
            "still_flagged": still,
            "description": f"{prefix}watch {members[0]} p / q_proj >= {_kw_text(kw)} "
            f"at T-11; at T-6 Win ¥100 on the watched runners "
            f"{_confirm_text(c, still)}",
            "pairing": {
                "against": f"watch-only, k_w {_kw_text(kw)}",
                "rule": f"{prefix}the confirmation ({name}) less watch-only (k_w "
                f"{_kw_text(kw)}) on the races the watch bet, per ¥100",
            },
        }
        if kw == "wf":
            params["picks"] = _picks_param(picks)
        yield _Rule(
            f"{rule}@T-6|{label}|kw{kw}|{name}",
            rule,
            CONFIRM,
            params,
            lambda both=both, k_w=k_w, c=c, still=still: _bets(
                both.loc[_confirmed(both, k_w, c, still)], stake
            ),
            by="ratio_6",
            watch=watch,
        )


def point_train_ends(spec: WatchConfirmSpec, by_cp: dict) -> dict[str, date] | None:
    """#1141: a protocol-2 spec's fold train_ends from the point's exports at T-11 and T-6
    (`fold_train_ends`); None under protocol 1 (every earlier fold's rows, as frozen)."""
    if spec.protocol == 1:
        return None
    return fold_train_ends(*(point.export for point in by_cp.values()))


def _point_rules(
    study: _Study, spec: WatchConfirmSpec, by_cp: dict[int, _GridPoint], pools=None
) -> tuple[list[dict], pd.DataFrame]:
    """Every rule of one grid point (with each checkpoint's odds pool, #1148); returns its 'why
    T-6' rows and its paired runners."""
    point = by_cp[WATCH]
    label = _label(point.ridge, point.quadratic)
    rows = {cp: gp.rows for cp, gp in by_cp.items()}
    names = {cp: gp.member for cp, gp in by_cp.items()}
    real = _paired(pd.concat([rows[WATCH], rows[CONFIRM]], ignore_index=True))
    ends = point_train_ends(spec, by_cp)
    _add(study, _rules(spec, rows, real, names, ends, label, _base(point)), pools)
    why = [{"point": label} | _why(real, float(kw)) for kw in _watch_ks(spec) if kw != "wf"]
    return why, real


def _base(point: _GridPoint) -> dict:
    return {"ridge": point.ridge, "quadratic": point.quadratic}


def _rules(spec, rows, both, names, ends, label, base, *, placebo=True) -> Iterator[_Rule]:
    """Every rule of one grid point on `rows` (checkpoint -> its scored rows with p, in the
    levels' order) and `both` (their `_paired` runners), every walk-forward pick made here from
    these rows: the real run's and each seed's `placebo_full` (#1148). `placebo` False leaves out
    the shuffled-p comparator (a descriptive row, no null)."""
    mean_picks: dict[int, pd.DataFrame] = {}
    stake = spec.stake_yen
    for cp, at in rows.items():
        words = _texts(names[cp], cp, spec)
        common = base | {"member": names[cp]}
        for k in spec.k_grid:
            yield _Rule(
                f"fixed_k@T-{cp}|{label}|k{k:g}",
                "fixed_k",
                cp,
                common
                | {
                    "k": k,
                    "description": f"{words['base']} every horse with "
                    f"p / exp(ln_q_proj) >= {k:g} {words['cp']}",
                },
                lambda at=at, k=k: _bets(at.loc[_ratio(at) >= k], stake),
            )
        top = _top(at)
        for objective in OBJECTIVES:
            wf = words["wf"].format(objective=words["objective"][objective])
            search = dict(
                ks=spec.k_grid,
                n_min=spec.n_min,
                objective=objective,
                n_boot=spec.n_boot,
                seed=spec.seed,
                train_ends=ends,
            )
            picks = walk_forward_k(at, **search)
            if objective == "mean":
                mean_picks[cp] = picks
            yield _Rule(
                f"walk_forward_{objective}@T-{cp}|{label}",
                f"walk_forward_{objective}",
                cp,
                common
                | {
                    "objective": objective,
                    "picks": _picks_param(picks),
                    "description": f"{words['base']} every horse with p / q_proj >= "
                    f"{wf} {words['cp']}",
                },
                lambda at=at, picks=picks: _bets(
                    at.loc[_ratio(at) >= _fold_k(at["member_fold"], picks)], stake
                ),
            )
            top_picks = walk_forward_k(top, **search)
            yield _Rule(
                f"rank_{objective}@T-{cp}|{label}",
                "rank",
                cp,
                common
                | {
                    "objective": objective,
                    "picks": _picks_param(top_picks),
                    "description": f"{words['base']} each race's top p / q_proj when it is "
                    f">= {wf.replace('bets', 'top runners')} {words['cp']}",
                },
                lambda top=top, picks=top_picks: _bets(
                    top.loc[_ratio(top) >= _fold_k(top["member_fold"], picks)], stake
                ),
            )

    members = [names[WATCH], names[CONFIRM]]
    sides = [("watch_confirm", both, mean_picks[WATCH])]
    if placebo:
        shuffled = shuffled_p(
            pd.concat([rows[WATCH], rows[CONFIRM]], ignore_index=True), seed=spec.seed
        )
        placebo_picks = walk_forward_k(
            shuffled.loc[shuffled["checkpoint"].to_numpy() == WATCH],
            ks=spec.k_grid,
            n_min=spec.n_min,
            objective="mean",
            n_boot=spec.n_boot,
            seed=spec.seed,
            train_ends=ends,
        )
        sides.append(("placebo", _paired(shuffled), placebo_picks))
        del shuffled
    for kw in _watch_ks(spec):
        for rule, paired, picks in sides:
            yield from _watch_rules(spec, rule, paired, picks, kw, label, base, members)
        k_w = _fold_k(both["member_fold"], mean_picks[WATCH]) if kw == "wf" else float(kw)
        yield _Rule(
            f"t6_flags@T-6|{label}|kw{kw}",
            "t6_flags",
            CONFIRM,
            base
            | {
                "members": members,
                "k_w": "walk_forward" if kw == "wf" else float(kw),
                "description": f"{names[CONFIRM]}: Win ¥100 on every horse on both boards with "
                f"T-6 p / q_proj >= {_kw_text(kw)} (no T-11 watch)",
            },
            lambda k_w=k_w: _bets(both.loc[both["ratio_6"].to_numpy(dtype=float) >= k_w], stake),
            by="ratio_6",
        )


def _crowd(spec: WatchConfirmSpec, both: pd.DataFrame) -> Iterator[_Rule]:
    """The crowd-move comparators on the paired runners `both` (no model)."""
    for c in spec.move_c:
        yield _Rule(
            f"crowd_move@T-6|m>{c:g}",
            "crowd_move",
            CONFIRM,
            {
                "c": c,
                "description": f"Win ¥100 on every runner whose ln q_proj rose by more "
                f"than {c:g} from T-11 to T-6 (no model)",
            },
            lambda c=c: _bets(both.loc[both["m"].to_numpy(dtype=float) > c], spec.stake_yen),
            by="m",  # no model: a race's tickets by the larger move
        )


def _placebo_null(spec, by_cp: dict[int, _GridPoint], *, crowd: bool) -> dict | str:
    """#1148: the placebo_full null of every Win policy of one grid point (`crowd`: and of the
    crowd rules, on its paired runners): per seed one `placebo_full` of the point's scored rows
    at T-11 and T-6, then `_rules` on them (every walk-forward k picked anew, under the same
    embargo), settled uncapped (`nulls.placebo_full_runs`); its whole failure as a text."""
    rows = {cp: gp.rows for cp, gp in by_cp.items()}
    names = {cp: gp.member for cp, gp in by_cp.items()}
    point = by_cp[WATCH]
    label, ends = _label(point.ridge, point.quadratic), point_train_ends(spec, by_cp)

    def policies(fake: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame | Exception]]:
        cp = fake["checkpoint"].to_numpy()
        on = {c: fake.loc[cp == c].reset_index(drop=True) for c in rows}
        both = _paired(fake)
        rules = _rules(spec, on, both, names, ends, label, _base(point), placebo=False)
        for r in itertools.chain(rules, _crowd(spec, both) if crowd else ()):
            yield r.variant, nulls.attempt(r.make)

    joined = pd.concat([rows[WATCH], rows[CONFIRM]], ignore_index=True)
    try:
        return nulls.placebo_full_runs(joined, policies, seeds=spec.null_seeds)
    except Exception as exc:  # every Win policy of the point records it
        return f"{type(exc).__name__}: {exc}"


def _attach(variants: Sequence[_Variant], runs: dict | str, seeds) -> None:
    """#1148: each scored Win policy's placebo_full entry beside its odds-matched one."""
    for v in variants:
        if v.error or v.rule in PLACEBO_RULES:
            continue
        own = {v.variant: (int(v.summary["n_bets"]), float(v.summary["return_per_100"]))}
        held = nulls.placebo_entries(runs, own, seeds)[v.variant]
        v.params["nulls"] = {"placebo_full": held} | v.params.get("nulls", {})


def _sources(spec: ensemble.EnsembleSpec) -> tuple[str, ...]:
    """JRA-VAN, and JRDB when a JRDB member is stacked (D21)."""
    groups = dict(spec.groups)
    jrdb = any(groups.get(m) == "jrdb" for m in spec.members)
    return (*mining.SOURCES, "jrdb") if jrdb else tuple(mining.SOURCES)


def _records(study, spec, spec_hash, sources, sha, explored=EXPLORED) -> Iterator[RunRecord]:
    level = study.level
    for v in study.variants:
        s, n = v.summary, int(v.summary["n_bets"])
        metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
        if n > 0:
            metrics += [
                FoldMetric(
                    FOLD,
                    "return_per_100",
                    float(s["return_per_100"]),
                    float(s["ci_lo"]),
                    float(s["ci_hi"]),
                    n,
                ),
                FoldMetric(FOLD, "n_meetings", float(s["n_meetings"]), None, None, n),
                FoldMetric(FOLD, "n_refunds", float(s["n_refunds"]), None, None, n),
            ]
        if v.pairing is not None and v.pairing.gain is not None:
            metrics.append(
                FoldMetric(
                    FOLD,
                    "gain_per_100",
                    float(v.pairing.gain),
                    v.pairing.lo,
                    v.pairing.hi,
                    v.paired_races,
                )
            )
        params = (
            {
                "rule": v.rule,
                "checkpoint": int(v.checkpoint),
                "kind": RULE_KINDS[v.rule],
                "selection": f"predicted_final@T-{int(v.checkpoint)}",
                "pool": POOL,
                "stake_yen": int(spec.stake_yen),
                "ci_level": level,
                "stack": spec.stack.stack,
                "exploratory_variants": explored,
                "spec_hash": spec_hash,
            }
            | v.params
            | cap_params(spec, v.summary, cap_yen=study.cap_yen)
        )
        if "description" in params:
            params["description"] = stake_text(params["description"], spec.stake_yen)
        if spec.protocol == 2:
            params["protocol"] = 2
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant=v.variant,
            ticket=spec.ticket,
            git_sha=sha,
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=sources,
            fold_scheme=FOLD_SCHEME,
            components={
                "harness": "research/watch_confirm.py",
                "stack": "research/ensemble.py",
                "model": "models/meta.py",
            },
            params=params,
            metrics=tuple(metrics),
            status="failed" if v.error else "scored",
            notes=nulls.record_notes(v.summary, v.error),
        )


def cap_params(spec, summary, *, cap_yen: int | None) -> dict:
    """A record's day-cap params: protocol 1's (`mining.cap_params` at `cap_yen`, the cap the run
    scored under, None without one (#1162), the capped headline's uncapped return beside it), or
    protocol 2's (`nulls.record_params`, #1148: the capped return descriptive beside the uncapped
    headline, cash and the bets +5% needs; `day_cap` the spec's)."""
    if spec.protocol == 2:
        return nulls.record_params(summary, spec.day_cap_yen)
    return mining.cap_params(summary, cap_yen=cap_yen)


def check_win_odds(spec, frame: pd.DataFrame) -> None:
    """#1148: a protocol-2 run bands its odds-matched null on each row's board Win price."""
    if spec.protocol == 2 and WIN_ODDS not in frame.columns:
        raise ValueError(
            f"protocol 2 needs the frame's {WIN_ODDS} (each checkpoint's board Win price) for "
            "the odds-matched null; the frame has none (with_board_odds)"
        )


def _failed(registry: Registry, spec: WatchConfirmSpec, spec_hash: str, error: str) -> None:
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
            sources=_sources(spec.stack),
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/watch_confirm.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def run(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: WatchConfirmSpec,
    registry: Registry,
    out_dir: Path | str,
) -> WatchResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    if spec.flat_only and "surface" not in frame.columns:
        raise ValueError("flat_only needs the frame's surface column; it has none")
    ledger = _Ledger(
        paths.reports_dir() / "ledgers" / f"{spec.family_id}-{spec_hash[:12]}.parquet",
        spec.family_id,
    )
    try:
        return _run(member_files, frame, spec, registry, out_dir, spec_hash, ledger)
    except Exception as exc:
        ledger.discard()
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _run(member_files, frame, spec, registry, out_dir, spec_hash, ledger) -> WatchResult:
    check_win_odds(spec, frame)
    dev, held = _development(frame)
    dev, n_jumps = ensemble._flat(dev, spec.flat_only)
    present, missing, levels = _prepare(member_files, dev, spec.stack)
    del dev
    study = _Study(spec, ledger, mining._ci_level())
    if spec.protocol == 1:  # #1162: the cap its frozen body means (None: no cap)
        study.cap_yen = day_cap.frozen_cap(registry.frozen_spec(spec.family_id))
    members: dict[str, Path] = {}
    diagnostics, why, crowd = [], [], None
    p2, pools, crowd_null = spec.protocol == 2, None, None
    for ridge, quadratic in spec.points:
        by_cp = {}
        for point in _points(levels, present, ridge, quadratic, flat=spec.flat_only):
            by_cp[point.checkpoint] = point
            members[point.member] = point.path
            diagnostics.append(
                {
                    "point": _label(ridge, quadratic),
                    "checkpoint": point.checkpoint,
                    "races": int(point.rows["race_id"].nunique()),
                    "runners": len(point.rows),
                    "folds": int(point.rows["member_fold"].nunique()),
                    "gain": point.gain,
                    "failed_folds": len(point.failed),
                }
            )
        start = len(study.variants)
        if p2:  # #1148: each checkpoint's candidates of the odds-matched null
            pools = {cp: nulls.OddsPool(gp.rows, spec.odds_edges) for cp, gp in by_cp.items()}
        point_why, both = _point_rules(study, spec, by_cp, pools)
        if p2:
            runs = _placebo_null(spec, by_cp, crowd=crowd is None)
            _attach(study.variants[start:], runs, spec.null_seeds)
            crowd_null = (runs, pools[CONFIRM]) if crowd is None else crowd_null
        why += point_why
        crowd = both if crowd is None else crowd
        del by_cp
    start = len(study.variants)
    _add(study, _crowd(spec, crowd), None if crowd_null is None else {CONFIRM: crowd_null[1]})
    if crowd_null is not None:
        _attach(study.variants[start:], crowd_null[0], spec.null_seeds)
    del crowd_null

    sha = mining._commit()
    records = list(_records(study, spec, spec_hash, _sources(present), sha))
    ids = mining._append_all(registry, ensemble.noting_jumps(records, n_jumps))
    path = ledger.close()
    table = _table(study)
    why_table = pd.DataFrame(why)
    counts = {
        "holdout days dropped": held,
        **({} if n_jumps is None else {"jump races dropped (flat only)": n_jumps}),
        "members stacked": len(present.members),
        "members missing": len(missing),
        "grid members written": len(members),
        "variants": len(study.variants),
        "variants measured": int((table["n_bets"] > 0).sum()),
        "variants failed": int((table["status"] == "failed").sum()),
        "exploratory variants": EXPLORED,
        "records": len(ids),
        "ledger rows": ledger.rows,
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(
            spec, spec_hash, present, missing, levels, table, why_table, diagnostics, counts, path
        )
        + _null_lines(study),
        sources=_sources(present),
    )
    return WatchResult(table, why_table, members, report, path, missing, counts)


def _null_lines(study: _Study) -> str:
    """#1148: the report's protocol-2 table of every scored Win policy (none under protocol 1)."""
    if not study.uncapped:
        return ""
    rows = [
        (v.variant, v.summary, v.params.get("nulls"))
        for v in study.variants
        if not v.error and v.rule not in PLACEBO_RULES
    ]
    return "\n".join(nulls.report_lines(rows)) + "\n"


def _table(study: _Study) -> pd.DataFrame:
    rows = []
    for v in study.variants:
        g = v.pairing or Gain(None, None, None)
        rows.append(
            {
                "variant": v.variant,
                "rule": v.rule,
                "checkpoint": v.checkpoint,
                "status": "failed" if v.error else "scored",
                **v.summary,
                "gain": g.gain,
                "gain_lo": g.lo,
                "gain_hi": g.hi,
                "paired_races": v.paired_races,
                "picks": v.params.get("picks"),
                "error": v.error,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the placebo (#1064)


def _placebo_spec(spec: WatchConfirmSpec) -> WatchConfirmSpec:
    """#1045's spec under the placebo family's id and ticket (its records, ledger and report)."""
    ticket = PLACEBO_TICKET if spec.protocol == 1 else PROTOCOL_TICKET
    return replace(spec, family_id=placebo_family_id(spec), ticket=ticket)


def run_placebo(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: WatchConfirmSpec,
    registry: Registry,
    out_dir: Path | str,
) -> WatchResult:
    """`PLACEBO_FAMILY`'s run for #1045's `spec` (#1064): refuses (`FamilyNotFrozen`) before it
    reads anything unless the family is frozen with exactly `placebo_family_spec(spec)`; drops
    the holdout days; refits each grid point out of fold (the grid member files untouched),
    applies `placebo_full` to its T-11 and T-6 rows (seed `spec.seed`) and then every (d)
    variant; one licensed record per variant, the private report and the bet ledger. A flat-only
    `spec` (#1065) runs `placebo_family_id(spec)` on its flat races, the jumps on the notes."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec, placebo=True)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    if spec.flat_only and "surface" not in frame.columns:
        raise ValueError("flat_only needs the frame's surface column; it has none")
    pspec = _placebo_spec(spec)
    ledger = _Ledger(
        paths.reports_dir() / "ledgers" / f"{pspec.family_id}-{spec_hash[:12]}.parquet",
        pspec.family_id,
    )
    try:
        return _run_placebo(member_files, frame, pspec, registry, out_dir, spec_hash, ledger)
    except Exception as exc:
        ledger.discard()
        _failed(registry, pspec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _run_placebo(member_files, frame, spec, registry, out_dir, spec_hash, ledger) -> WatchResult:
    dev, held = _development(frame)
    dev, n_jumps = ensemble._flat(dev, spec.flat_only)
    present, missing, levels = _prepare(member_files, dev, spec.stack)
    del dev
    study = _Study(spec, ledger, mining._ci_level())
    if spec.protocol == 1:  # #1162, as in `_run`
        study.cap_yen = day_cap.frozen_cap(registry.frozen_spec(spec.family_id))
    diagnostics = []
    for ridge, quadratic in spec.points:
        points = _points(levels, present, ridge, quadratic, write=False, flat=spec.flat_only)
        by_cp = {p.checkpoint: p for p in points}
        label = _label(ridge, quadratic)
        for cp, point in by_cp.items():
            diagnostics.append(
                {
                    "point": label,
                    "checkpoint": cp,
                    "races": int(point.rows["race_id"].nunique()),
                    "runners": len(point.rows),
                    "folds": int(point.rows["member_fold"].nunique()),
                    "gain": point.gain,
                    "failed_folds": len(point.failed),
                }
            )
        rows = pd.concat([by_cp[WATCH].rows, by_cp[CONFIRM].rows], ignore_index=True)
        fake = placebo_full(rows, seed=spec.seed)
        picks = walk_forward_k(
            fake.loc[fake["checkpoint"].to_numpy() == WATCH],
            ks=spec.k_grid,
            n_min=spec.n_min,
            objective="mean",
            n_boot=spec.n_boot,
            seed=spec.seed,
            train_ends=point_train_ends(spec, by_cp),
        )
        both = _paired(fake)
        members = [by_cp[WATCH].member, by_cp[CONFIRM].member]
        base = {"ridge": float(ridge), "quadratic": bool(quadratic)}
        for kw in _watch_ks(spec):
            _add(study, _watch_rules(spec, "placebo_full", both, picks, kw, label, base, members))
        del by_cp, rows, fake, both

    sha = mining._commit()
    sources = _sources(present)
    records = list(_records(study, spec, spec_hash, sources, sha, 0))
    ids = mining._append_all(registry, ensemble.noting_jumps(records, n_jumps))
    path = ledger.close()
    table = _table(study)
    counts = {
        "holdout days dropped": held,
        **({} if n_jumps is None else {"jump races dropped (flat only)": n_jumps}),
        "members stacked": len(present.members),
        "members missing": len(missing),
        "variants": len(study.variants),
        "variants measured": int((table["n_bets"] > 0).sum()),
        "variants failed": int((table["status"] == "failed").sum()),
        "records": len(ids),
        "ledger rows": ledger.rows,
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(
            spec,
            spec_hash,
            present,
            missing,
            levels,
            table,
            pd.DataFrame(),
            diagnostics,
            counts,
            path,
            explored=0,
        ),
        sources=sources,
    )
    return WatchResult(table, pd.DataFrame(), {}, report, path, missing, counts)


# --------------------------------------------------------------------------- the report


_fmt = mining._fmt


def _report(
    spec,
    spec_hash,
    present,
    missing,
    levels,
    table,
    why,
    diagnostics,
    counts,
    ledger,
    explored=EXPLORED,
):
    stack = spec.stack
    lines = [
        f"# Watch and confirm: {spec.family_id} (#{spec.ticket})",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- stack: {stack.family_id} ({stack.stack}); members stacked: "
        f"{', '.join(present.members)}",
        *(f"- missing member {stem}: {reason}" for stem, reason in missing.items()),
        f"- spec hash: {spec_hash}; seed {spec.seed}; n_boot {spec.n_boot}",
        *(f"- {name}: {value}" for name, value in counts.items()),
        f"- variants searched: {counts['variants']} run + {explored} exploratory",
        f"- ledger: {ledger}",
    ]
    for level in levels:
        folds = ", ".join(f"{w.test_start} ({w.years:.2f} seasons)" for w in level.windows)
        lines.append(f"- T-{level.checkpoint} scored folds: {folds}")
    lines += [
        "",
        "## Grid points (diagnostic: log-loss gain over the final price)",
        "",
        "| point | T-k | races | runners | folds | LL gain | failed folds |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in diagnostics:
        lines.append(
            f"| {d['point']} | {d['checkpoint']} | {d['races']} | {d['runners']} | {d['folds']} | "
            f"{_fmt(d['gain'])} | {d['failed_folds']} |"
        )
    p2 = getattr(spec, "protocol", 1) == 2
    scored = (
        f"every bet, uncapped (protocol 2, #1148; the return under the {spec.day_cap_yen} yen "
        "race-day cap, the days it bound and the tickets it dropped beside it, descriptive)"
        if p2
        else "the bets kept by the family's frozen race-day cap, if any (#1162: the records' "
        "day_cap; D19; the uncapped return, the days the cap bound and the tickets it dropped "
        "beside it, descriptive)"
    )
    lines += [
        "",
        "## Every variant",
        "",
        f"Return per ¥100 at win_dividend with its one-sided meeting-bootstrap bounds, on {scored}"
        "; the gain is the confirmation less watch-only on the races the watch bet, uncapped "
        "(descriptive).",
        "",
        "| variant | status | bets | meetings | return | lo | hi | gain | lo | hi | races | "
        f"{'capped' if p2 else 'uncapped'} | days capped | dropped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    beside = "return_per_100_capped" if p2 else "return_per_100_uncapped"
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.variant.replace('|', '/')} | {r.status} | {int(r.n_bets)} | "
            f"{int(r.n_meetings)} | {_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} | {_fmt(r.ci_hi)} | "
            f"{_fmt(r.gain)} | {_fmt(r.gain_lo)} | {_fmt(r.gain_hi)} | {int(r.paired_races)} | "
            f"{_fmt(getattr(r, beside))} | {nulls.count_text(r.cap_days_bound)} | "
            f"{nulls.count_text(r.cap_tickets_dropped)} |"
        )
    picked = table.loc[table["picks"].notna()]
    if len(picked):
        lines += ["", "## Walk-forward picks (k per stack fold; none is no bet)", ""]
        for r in picked.itertuples(index=False):
            picks = ", ".join(f"{f}: {_fmt(k)}" for f, k in r.picks.items())
            lines.append(f"- {r.variant.replace('|', '/')}: {picks}")
    failed = table.loc[table["status"] == "failed"]
    if len(failed):
        lines += ["", "## Failed variants", ""]
        lines += [f"- {r.variant.replace('|', '/')}: {r.error}" for r in failed.itertuples()]
    if why.empty:
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Why T-6 is not better (descriptive, not ranked)",
        "",
        "| point | k | runners | T-11 flags | falling share | T-6 flags | falling share | "
        "all falling | T-6 rising | T-6 falling | ratio corr |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for w in why.itertuples(index=False):
        lines.append(
            f"| {w.point} | {w.k:g} | {w.runners} | {w.t11_flags} | "
            f"{_fmt(w.falling_share_t11_flags)} | {w.t6_flags} | {_fmt(w.falling_share_t6_flags)} "
            f"| {_fmt(w.falling_share_all)} | {w.t6_flags_rising} | {w.t6_flags_falling} | "
            f"{_fmt(w.ratio_corr)} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the command


def _decisions(frame: pd.DataFrame) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Per checkpoint (T-11, T-6) its decision rows, those with a finite ln_q_proj on a race day,
    and each row's year (-1 without a race day)."""
    checkpoint = frame["checkpoint"].to_numpy()
    projected = np.isfinite(frame["ln_q_proj"].to_numpy(dtype=float, na_value=np.nan))
    codes, days = pd.factorize(frame["race_date"])
    years = np.array([*(mining._as_day(v).year for v in days), -1], dtype=int)[codes]
    return {cp: (checkpoint == cp) & projected & (codes >= 0) for cp in CHECKPOINTS}, years


def _join_block(
    frame: pd.DataFrame, at: np.ndarray, block: str, year: int, columns: Sequence[str], what: str
) -> pd.DataFrame:
    """`columns` of the master frame's `block` year `year` for the rows `at` of `frame` (indexed
    by `at`; null for a runner the block lacks), column-scoped. A block year that cannot be read
    or joined (a missing file, a missing column, a duplicate runner) raises a ValueError naming
    `what`, the block and the year."""
    from horsetrack.countries.japan.frame.spec import frame_dir

    path = frame_dir() / "runners" / block / f"{year}.parquet"
    keys = frame.iloc[at][["race_id", "horse_id"]].astype(str).reset_index(drop=True)
    try:
        part = pq.read_table(path, columns=["race_id", "horse_id", *columns]).to_pandas()
        part = part.astype({"race_id": str, "horse_id": str})
        part = part.loc[part["race_id"].isin(set(keys["race_id"]))]
        got = keys.merge(part, on=["race_id", "horse_id"], how="left", validate="many_to_one")
    except Exception as exc:
        raise ValueError(
            f"{what} from the {block} block, year {year} ({path}): {type(exc).__name__}: {exc}"
        ) from exc
    return got[list(columns)].set_axis(at)


def with_board_odds(frame: pd.DataFrame) -> pd.DataFrame:
    """#1148: `frame` given `WIN_ODDS` in place (no copy of the frame), each decision row's Win
    price on its checkpoint's board (the master frame's `board_t11` / `board_t6` blocks, the
    boards move_interaction's observed move reads), NaN for a runner its board lacks: the
    decision board, no price after it. A decision row is a T-11 or T-6 row with a finite
    ln_q_proj; every other row (another or a NaN checkpoint, the form history's rows without a
    projected price) gets NaN, and only the decision rows' years are read, column-scoped, a block
    and a year at a time. A block year that cannot be read or joined (a missing file, no price
    column, a duplicate runner) raises a ValueError naming the block and the year."""
    decisions, years = _decisions(frame)
    odds = np.full(len(frame), np.nan)
    for cp in CHECKPOINTS:
        name = f"board_t{cp}"
        for year in sorted(set(years[decisions[cp]].tolist())):
            at = np.flatnonzero(decisions[cp] & (years == year))
            got = _join_block(frame, at, name, year, [f"{name}_win_odds"], WIN_ODDS)
            odds[at] = got[f"{name}_win_odds"].to_numpy(dtype=float)
            del got
    frame[WIN_ODDS] = odds
    return frame


def with_spine(frame: pd.DataFrame) -> pd.DataFrame:
    """#1148: `frame` given the day cap's spine (`day_cap.SPINE`: post_utc, venue, race_no,
    horse_no) in place, each decision row's (as `with_board_odds`'s) from the master frame's
    `spine` block, null for a runner the block lacks and on every other row; only the decision
    rows' years are read, column-scoped, a year at a time. The cached mining frame holds no
    spine, so without it the descriptive day cap could not order a race day it binds on. A block
    year that cannot be read or joined (a missing file, no post_utc, a duplicate runner) raises a
    ValueError naming the spine block and the year."""
    decisions, years = _decisions(frame)
    decision = np.logical_or.reduce(list(decisions.values()))
    parts = []
    for year in sorted(set(years[decision].tolist())):
        at = np.flatnonzero(decision & (years == year))
        parts.append(_join_block(frame, at, "spine", year, day_cap.SPINE, "the day cap's spine"))
    held = pd.concat(parts) if parts else pd.DataFrame(columns=list(day_cap.SPINE))
    held = held.reindex(np.arange(len(frame)))
    for column in day_cap.SPINE:
        frame[column] = held[column].array
    return frame


def board_odds_or_failed(frame: pd.DataFrame, failed: Callable[[str], None]) -> pd.DataFrame:
    """#1148: a protocol-2 command's decision-row joins, `with_board_odds(frame)` (the
    odds-matched null's board prices) then `with_spine` (the descriptive day cap's order); a join
    that raises calls `failed` with the error (the family's failed record) and re-raises, so the
    run never starts and the command exits non-zero."""
    try:
        return with_spine(with_board_odds(frame))
    except Exception as exc:
        failed(f"{type(exc).__name__}: {exc}")
        raise


watch_confirm_app = typer.Typer(
    no_args_is_help=True,
    help="#1045: the stack's Win watch list, k walk-forward and a T-6 money confirmation.",
)


FLAT_OPTION = typer.Option(
    True,
    "--flat-only/--no-flat-only",
    help=f"#1065: {FLAT_FAMILY}, every jump race left out (default); --no-flat-only is #1045's "
    f"{FAMILY}.",
)
_PLACEBO_OPTION = typer.Option(
    False,
    "--placebo",
    help=f"The full-model placebo family {PLACEBO_FAMILY} (#1064) instead; flat only, "
    f"{PLACEBO_FAMILY}{ensemble.FLAT}.",
)
PROTOCOL_OPTION = typer.Option(
    1,
    "--protocol",
    min=1,
    max=2,
    help="1: the family as frozen; 2 (#1141): its rerun under the evaluation protocol v2 (the "
    "embargo in every selection step, betting.yaml's stake and day cap), a family of its own.",
)


@watch_confirm_app.command("freeze")
def freeze_command(
    placebo: bool = _PLACEBO_OPTION, flat_only: bool = FLAT_OPTION, protocol: int = PROTOCOL_OPTION
) -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = flat_watch_spec(protocol) if flat_only else watch_spec(protocol)
    if placebo:
        typer.echo(f"frozen {placebo_family_id(spec)} {freeze_placebo(registry, spec)}")
        return
    typer.echo(f"frozen {spec.family_id} {freeze(registry, spec)}")


@watch_confirm_app.command("run")
def run_command(
    end: str = typer.Option(
        "", help="Last race day of the stack's frame (YYYY-MM-DD); default today."
    ),
    placebo: bool = _PLACEBO_OPTION,
    flat_only: bool = FLAT_OPTION,
    protocol: int = PROTOCOL_OPTION,
) -> None:
    """Refit the v2 stack's grid out of fold, score every rule, comparator and placebo (or, with
    --placebo, every watch-and-confirm variant on the full-model placebo), record one run per
    variant and write the private report and bet ledger; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = flat_watch_spec(protocol) if flat_only else watch_spec(protocol)
    try:
        spec_hash = _check_frozen(registry, spec, placebo=placebo)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    frame, files, _ = ensemble._real_inputs(date.fromisoformat(end) if end else None, v2=True)
    if protocol == 2 and not placebo:  # #1148: the null's board prices, the cap's spine
        frame = board_odds_or_failed(frame, lambda error: _failed(registry, spec, spec_hash, error))
    result = (run_placebo if placebo else run)(
        files,
        frame=frame,
        spec=spec,
        registry=registry,
        out_dir=paths.reports_dir() / "watch-confirm",
    )
    for stem, reason in result.missing.items():
        typer.echo(f"missing {stem}: {reason}")
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
    typer.echo(f"ledger {result.ledger}")
